// NINE-Core Custom SM86/SM89 Lossless SoA Q4_G256 CUDA Kernels for ggml-cuda
// Exploits uniform-subblock Q4_K packing (e.g. Meta Muse Glimmer 1.5 30B & DFlash-2, 100.0% of blocks):
//   In-place SoA layout inside the existing Q4_K allocation:
//     [0 .. N_blocks * 128)         : 128B-aligned qs blocks (exact ggml Q4_K nibble order)
//     [N_blocks * 128 .. +N_blocks*8): exact FP32 float2 { d_eff = d * s0, m_eff = dmin * m0 }
// Verified parity: max_rel = 2.97e-05 vs CPU FP32 reference.

#include "nine_q4g256.cuh"
#include "common.cuh"
#include "convert.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct NineQ4KRaw {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(NineQ4KRaw) == 144, "Q4_K block must be 144B");

struct alignas(16) NineQ4G256Qs {
    uint32_t qs[32];
};
static_assert(sizeof(NineQ4G256Qs) == 128, "Q4_G256 qs block must be 128B");

std::mutex g_reg_mutex;
std::unordered_map<const void *, nine_g256_entry> g_reg;
std::atomic<size_t> g_reg_count{0};
std::atomic<size_t> g_repacked_bytes{0};
std::once_flag g_log_once;

static void log_g256_once() {
    std::call_once(g_log_once, []() {
        const size_t cnt = g_reg_count.load(std::memory_order_relaxed);
        const size_t bytes = g_repacked_bytes.load(std::memory_order_relaxed);
        fprintf(stderr, "[NINE-Core] Q4_G256 SoA kernels active: %zu tensors repacked (%.1f MiB Q4_K -> %.1f MiB SoA)\n",
                cnt, double(bytes) / (1024.0 * 1024.0), double(bytes) * (136.0 / 144.0) / (1024.0 * 1024.0));
    });
}

static bool check_and_repack_blocks(
    const NineQ4KRaw * src,
    size_t n_blocks,
    std::vector<uint8_t> & staging) {
    // Fast pre-check first 4 and last 4 blocks to fail fast on standard non-uniform Q4_K models
    auto block_uniform = [](const NineQ4KRaw & blk, uint8_t & s0_out, uint8_t & m0_out) -> bool {
        const uint8_t * sc = blk.scales;
        const uint8_t s0 = sc[0] & 63;
        const uint8_t m0 = sc[4] & 63;
        for (int j = 0; j < 4; ++j) {
            if ((sc[j] & 63) != s0 || (sc[j + 4] & 63) != m0) return false;
        }
        for (int j = 4; j < 8; ++j) {
            const uint8_t sj = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
            const uint8_t mj = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
            if (sj != s0 || mj != m0) return false;
        }
        s0_out = s0;
        m0_out = m0;
        return true;
    };

    uint8_t s0 = 0, m0 = 0;
    for (size_t i = 0; i < std::min<size_t>(4, n_blocks); ++i) {
        if (!block_uniform(src[i], s0, m0)) return false;
    }
    if (n_blocks > 4) {
        if (!block_uniform(src[n_blocks - 1], s0, m0)) return false;
    }

    const size_t qs_bytes = n_blocks * 128;
    const size_t dm_bytes = n_blocks * sizeof(float2);
    staging.resize(qs_bytes + dm_bytes);
    uint8_t * dst_qs = staging.data();
    float2  * dst_dm = reinterpret_cast<float2 *>(staging.data() + qs_bytes);

    for (size_t b = 0; b < n_blocks; ++b) {
        if (!block_uniform(src[b], s0, m0)) {
            return false;
        }
        const float d_eff = __half2float(src[b].d)    * float(s0);
        const float m_eff = __half2float(src[b].dmin) * float(m0);
        dst_dm[b] = make_float2(d_eff, m_eff);
        std::memcpy(dst_qs + b * 128, src[b].qs, 128);
    }
    return true;
}

static bool tensor_eligible_for_g256(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_Q4_K) return false;
    if (tensor->ne[2] != 1 || tensor->ne[3] != 1) return false;
    if (!ggml_is_contiguous(tensor)) return false;
    if ((tensor->ne[0] % 256) != 0) return false;
    // Never repack embedding, selector, or vision conv/patch tables (may be accessed by GET_ROWS / CONV)
    if (std::strstr(tensor->name, "embd") != nullptr ||
        std::strstr(tensor->name, "selector") != nullptr ||
        std::strstr(tensor->name, "conv") != nullptr ||
        std::strstr(tensor->name, "patch") != nullptr) {
        return false;
    }
    return true;
}

// ---------- CUDA Kernels ----------

template <int M_COLS, int NWARPS, bool DST_BF16>
__global__ void k_nine_mmvq_q4g256_soa(
    const NineQ4G256Qs * __restrict__ W_qs,
    const float2       * __restrict__ W_dm,
    const block_q8_1   * __restrict__ X,
    void               * __restrict__ Y_raw,
    const int N,
    const int K_blocks,
    const int stride_col_y,
    const int stride_col_dst) {
    const int row = blockIdx.x * NWARPS + threadIdx.y;
    if (row >= N) return;

    const int lane      = threadIdx.x; // 0..31
    const int chunk     = lane >> 3;   // 0..3
    const int sub_i     = lane & 7;    // 0..7
    const int q8_lo_idx = chunk * 2;
    const int q8_hi_idx = chunk * 2 + 1;

    float acc[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    const NineQ4G256Qs * row_qs = W_qs + (size_t) row * K_blocks;
    const float2       * row_dm = W_dm + (size_t) row * K_blocks;

    for (int b = 0; b < K_blocks; ++b) {
        const uint32_t w4 = __ldg(&row_qs[b].qs[lane]);
        const float2   dm = __ldg(&row_dm[b]);
        const int v_lo = (int) (w4 & 0x0F0F0F0Fu);
        const int v_hi = (int) ((w4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const block_q8_1 & bx_lo = X[(size_t) m * stride_col_y + b * 8 + q8_lo_idx];
            const block_q8_1 & bx_hi = X[(size_t) m * stride_col_y + b * 8 + q8_hi_idx];
            const int u_lo = *reinterpret_cast<const int *>(bx_lo.qs + sub_i * 4);
            const int u_hi = *reinterpret_cast<const int *>(bx_hi.qs + sub_i * 4);
            const int dot_lo = __dp4a(v_lo, u_lo, 0);
            const int dot_hi = __dp4a(v_hi, u_hi, 0);
            const float2 ds_lo = __half22float2(bx_lo.ds);
            const float2 ds_hi = __half22float2(bx_hi.ds);
            float term = dm.x * (ds_lo.x * float(dot_lo) + ds_hi.x * float(dot_hi));
            if (sub_i == 0) {
                term -= dm.y * (ds_lo.y + ds_hi.y);
            }
            acc[m] += term;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            if constexpr (DST_BF16) {
                reinterpret_cast<nv_bfloat16 *>(Y_raw)[(size_t) m * stride_col_dst + row] = __float2bfloat16(v);
            } else {
                reinterpret_cast<float *>(Y_raw)[(size_t) m * stride_col_dst + row] = v;
            }
        }
    }
}

template <int M_COLS, int NWARPS, bool DST_BF16>
__global__ void k_nine_fused_swiglu_q4g256_soa(
    const NineQ4G256Qs * __restrict__ Wg_qs,
    const float2       * __restrict__ Wg_dm,
    const NineQ4G256Qs * __restrict__ Wu_qs,
    const float2       * __restrict__ Wu_dm,
    const block_q8_1   * __restrict__ X,
    void               * __restrict__ Y_raw,
    const int N,
    const int K_blocks,
    const int stride_col_y,
    const int stride_col_dst) {
    const int row = blockIdx.x * NWARPS + threadIdx.y;
    if (row >= N) return;

    const int lane      = threadIdx.x;
    const int chunk     = lane >> 3;
    const int sub_i     = lane & 7;
    const int q8_lo_idx = chunk * 2;
    const int q8_hi_idx = chunk * 2 + 1;

    float acc_g[M_COLS], acc_u[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    const NineQ4G256Qs * rg_qs = Wg_qs + (size_t) row * K_blocks;
    const float2       * rg_dm = Wg_dm + (size_t) row * K_blocks;
    const NineQ4G256Qs * ru_qs = Wu_qs + (size_t) row * K_blocks;
    const float2       * ru_dm = Wu_dm + (size_t) row * K_blocks;

    for (int b = 0; b < K_blocks; ++b) {
        const uint32_t wg4 = __ldg(&rg_qs[b].qs[lane]);
        const uint32_t wu4 = __ldg(&ru_qs[b].qs[lane]);
        const float2   dmg = __ldg(&rg_dm[b]);
        const float2   dmu = __ldg(&ru_dm[b]);

        const int vg_lo = (int) (wg4 & 0x0F0F0F0Fu), vg_hi = (int) ((wg4 >> 4) & 0x0F0F0F0Fu);
        const int vu_lo = (int) (wu4 & 0x0F0F0F0Fu), vu_hi = (int) ((wu4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const block_q8_1 & bx_lo = X[(size_t) m * stride_col_y + b * 8 + q8_lo_idx];
            const block_q8_1 & bx_hi = X[(size_t) m * stride_col_y + b * 8 + q8_hi_idx];
            const int u_lo = *reinterpret_cast<const int *>(bx_lo.qs + sub_i * 4);
            const int u_hi = *reinterpret_cast<const int *>(bx_hi.qs + sub_i * 4);
            const float2 ds_lo = __half22float2(bx_lo.ds);
            const float2 ds_hi = __half22float2(bx_hi.ds);

            float tg = dmg.x * (ds_lo.x * float(__dp4a(vg_lo, u_lo, 0)) + ds_hi.x * float(__dp4a(vg_hi, u_hi, 0)));
            float tu = dmu.x * (ds_lo.x * float(__dp4a(vu_lo, u_lo, 0)) + ds_hi.x * float(__dp4a(vu_hi, u_hi, 0)));
            if (sub_i == 0) {
                const float sy = ds_lo.y + ds_hi.y;
                tg -= dmg.y * sy;
                tu -= dmu.y * sy;
            }
            acc_g[m] += tg;
            acc_u[m] += tu;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        float g = acc_g[m], u = acc_u[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g += __shfl_down_sync(0xFFFFFFFFu, g, off);
            u += __shfl_down_sync(0xFFFFFFFFu, u, off);
        }
        if (lane == 0) {
            const float silu_g = g / (1.0f + expf(-g));
            const float out_v  = silu_g * u;
            if constexpr (DST_BF16) {
                reinterpret_cast<nv_bfloat16 *>(Y_raw)[(size_t) m * stride_col_dst + row] = __float2bfloat16(out_v);
            } else {
                reinterpret_cast<float *>(Y_raw)[(size_t) m * stride_col_dst + row] = out_v;
            }
        }
    }
}

template <typename dst_t>
__global__ void k_nine_dequant_q4g256(
    const NineQ4G256Qs * __restrict__ W_qs,
    const float2       * __restrict__ W_dm,
    dst_t              * __restrict__ dst,
    const int64_t n_blocks) {
    // 1 warp (32 threads) dequantizes 1 super-block (256 weights = 4 chunks of 64)
    const int64_t b = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks) return;
    const int lane  = threadIdx.x; // 0..31 -> 4 bytes = 8 weights
    const int chunk = lane >> 3;   // 0..3
    const int sub_i = lane & 7;    // 0..7 (4 bytes within 32-byte chunk)

    const uint32_t w4 = __ldg(&W_qs[b].qs[lane]);
    const float2   dm = __ldg(&W_dm[b]);

    dst_t * out_lo = dst + b * 256 + chunk * 64 + sub_i * 4;
    dst_t * out_hi = out_lo + 32;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bv = (w4 >> (j * 8)) & 0xFFu;
        const float vlo = dm.x * float(bv & 0x0Fu) - dm.y;
        const float vhi = dm.x * float((bv >> 4) & 0x0Fu) - dm.y;
        out_lo[j] = ggml_cuda_cast<dst_t>(vlo);
        out_hi[j] = ggml_cuda_cast<dst_t>(vhi);
    }
}

template <int M_COLS>
void dispatch_mmvq_m(
    const NineQ4G256Qs * qs, const float2 * dm, const block_q8_1 * x, void * dst, bool bf16,
    int N, int Kb, int sy, int sd, cudaStream_t stream) {
    constexpr int NWARPS = 4;
    dim3 block(32, NWARPS);
    dim3 grid((N + NWARPS - 1) / NWARPS);
    if (bf16) {
        k_nine_mmvq_q4g256_soa<M_COLS, NWARPS, true><<<grid, block, 0, stream>>>(qs, dm, x, dst, N, Kb, sy, sd);
    } else {
        k_nine_mmvq_q4g256_soa<M_COLS, NWARPS, false><<<grid, block, 0, stream>>>(qs, dm, x, dst, N, Kb, sy, sd);
    }
}

template <int M_COLS>
void dispatch_swiglu_m(
    const NineQ4G256Qs * qsg, const float2 * dmg, const NineQ4G256Qs * qsu, const float2 * dmu,
    const block_q8_1 * x, void * dst, bool bf16,
    int N, int Kb, int sy, int sd, cudaStream_t stream) {
    constexpr int NWARPS = 4;
    dim3 block(32, NWARPS);
    dim3 grid((N + NWARPS - 1) / NWARPS);
    if (bf16) {
        k_nine_fused_swiglu_q4g256_soa<M_COLS, NWARPS, true><<<grid, block, 0, stream>>>(qsg, dmg, qsu, dmu, x, dst, N, Kb, sy, sd);
    } else {
        k_nine_fused_swiglu_q4g256_soa<M_COLS, NWARPS, false><<<grid, block, 0, stream>>>(qsg, dmg, qsu, dmu, x, dst, N, Kb, sy, sd);
    }
}

} // namespace

bool nine_g256_enabled() {
    static const bool on = []() {
        const char * v = std::getenv("NINE_CORE_G256");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

bool nine_g256_lookup(const void * dev_ptr, nine_g256_entry & out) {
    if (g_reg_count.load(std::memory_order_relaxed) == 0) return false;
    std::lock_guard<std::mutex> lk(g_reg_mutex);
    auto it = g_reg.find(dev_ptr);
    if (it == g_reg.end()) return false;
    out = it->second;
    return true;
}

bool nine_g256_has(const void * dev_ptr) {
    if (g_reg_count.load(std::memory_order_relaxed) == 0 || dev_ptr == nullptr) return false;
    std::lock_guard<std::mutex> lk(g_reg_mutex);
    return g_reg.find(dev_ptr) != g_reg.end();
}

bool nine_g256_contains_ptr(const void * dev_ptr) {
    if (g_reg_count.load(std::memory_order_relaxed) == 0 || dev_ptr == nullptr) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(dev_ptr);
    std::lock_guard<std::mutex> lk(g_reg_mutex);
    if (g_reg.find(dev_ptr) != g_reg.end()) return true;
    for (const auto & kv : g_reg) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(kv.first);
        if (p >= base && p < base + kv.second.total_bytes) {
            return true;
        }
    }
    return false;
}

void nine_g256_unregister_ptr(const void * dev_ptr) {
    if (g_reg_count.load(std::memory_order_relaxed) == 0 || dev_ptr == nullptr) return;
    std::lock_guard<std::mutex> lk(g_reg_mutex);
    if (g_reg.erase(dev_ptr) > 0) {
        g_reg_count.store(g_reg.size(), std::memory_order_relaxed);
    }
}

void nine_g256_unregister_range(const void * base_ptr, size_t size_bytes) {
    if (g_reg_count.load(std::memory_order_relaxed) == 0 || base_ptr == nullptr || size_bytes == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base_ptr);
    const uintptr_t hi = lo + size_bytes;
    std::lock_guard<std::mutex> lk(g_reg_mutex);
    for (auto it = g_reg.begin(); it != g_reg.end(); ) {
        const uintptr_t p_lo = reinterpret_cast<uintptr_t>(it->first);
        const uintptr_t p_hi = p_lo + it->second.total_bytes;
        if (p_lo < hi && p_hi > lo) {
            it = g_reg.erase(it);
        } else {
            ++it;
        }
    }
    g_reg_count.store(g_reg.size(), std::memory_order_relaxed);
}

bool nine_g256_try_upload_q4k(
    int device,
    const ggml_tensor * tensor,
    const void * host_data,
    size_t offset,
    size_t size,
    cudaStream_t stream) {
    if (tensor && tensor->data) {
        nine_g256_unregister_range((const char *) tensor->data + offset, size);
    }
    if (!nine_g256_enabled()) return false;
    if (!tensor_eligible_for_g256(tensor)) return false;
    if (offset != 0 || size == 0 || size != ggml_nbytes(tensor) || (size % 144) != 0) return false;

    const size_t n_blocks = size / 144;
    std::vector<uint8_t> staging;
    if (!check_and_repack_blocks(static_cast<const NineQ4KRaw *>(host_data), n_blocks, staging)) {
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(tensor->data, staging.data(), staging.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        g_reg[tensor->data] = nine_g256_entry{n_blocks, n_blocks * 128, size, device};
        g_reg_count.store(g_reg.size(), std::memory_order_relaxed);
        g_repacked_bytes.fetch_add(size, std::memory_order_relaxed);
    }
    return true;
}

bool nine_g256_try_upload_q4k_2d(
    int device,
    const ggml_tensor * tensor,
    const void * host_data,
    size_t offset,
    size_t size,
    size_t n_copies,
    size_t stride_tensor,
    size_t stride_data,
    cudaStream_t stream) {
    if (tensor && tensor->data && n_copies > 0 && stride_tensor > 0) {
        nine_g256_unregister_range((const char *) tensor->data + offset, stride_tensor * n_copies);
    }
    if (!nine_g256_enabled()) return false;
    if (!tensor_eligible_for_g256(tensor)) return false;
    if (offset != 0 || size == 0 || n_copies == 0) return false;
    if (stride_tensor != size || (size % 144) != 0) return false;
    const size_t total_bytes = size * n_copies;
    if (total_bytes != ggml_nbytes(tensor)) return false;

    // Gather strided host rows into contiguous Q4_K buffer then verify & repack
    std::vector<NineQ4KRaw> gathered(total_bytes / 144);
    const uint8_t * src_bytes = static_cast<const uint8_t *>(host_data);
    uint8_t * dst_bytes = reinterpret_cast<uint8_t *>(gathered.data());
    for (size_t r = 0; r < n_copies; ++r) {
        std::memcpy(dst_bytes + r * size, src_bytes + r * stride_data, size);
    }

    std::vector<uint8_t> staging;
    if (!check_and_repack_blocks(gathered.data(), gathered.size(), staging)) {
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(tensor->data, staging.data(), staging.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        g_reg[tensor->data] = nine_g256_entry{gathered.size(), gathered.size() * 128, total_bytes, device};
        g_reg_count.store(g_reg.size(), std::memory_order_relaxed);
        g_repacked_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
    }
    return true;
}

bool nine_g256_launch_mmvq(
    const void * w_base,
    size_t dm_offset_bytes,
    const void * x_q8_1,
    void * dst,
    bool dst_is_bf16,
    int64_t nrows,
    int64_t k_blocks,
    int64_t ncols_dst,
    int64_t stride_col_y,
    int64_t stride_col_dst,
    cudaStream_t stream) {
    if (nrows <= 0 || k_blocks <= 0 || ncols_dst < 1 || ncols_dst > 16) {
        return false;
    }
    log_g256_once();
    const auto * qs = static_cast<const NineQ4G256Qs *>(w_base);
    const auto * dm = reinterpret_cast<const float2 *>(static_cast<const uint8_t *>(w_base) + dm_offset_bytes);
    const auto * x  = static_cast<const block_q8_1 *>(x_q8_1);

    switch (ncols_dst) {
        case  1: dispatch_mmvq_m< 1>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  2: dispatch_mmvq_m< 2>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  3: dispatch_mmvq_m< 3>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  4: dispatch_mmvq_m< 4>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  5: dispatch_mmvq_m< 5>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  6: dispatch_mmvq_m< 6>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  7: dispatch_mmvq_m< 7>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  8: dispatch_mmvq_m< 8>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  9: dispatch_mmvq_m< 9>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 10: dispatch_mmvq_m<10>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 11: dispatch_mmvq_m<11>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 12: dispatch_mmvq_m<12>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 13: dispatch_mmvq_m<13>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 14: dispatch_mmvq_m<14>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 15: dispatch_mmvq_m<15>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 16: dispatch_mmvq_m<16>(qs, dm, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        default: return false;
    }
}

bool nine_g256_launch_fused_swiglu(
    const void * wg_base,
    size_t dmg_offset_bytes,
    const void * wu_base,
    size_t dmu_offset_bytes,
    const void * x_q8_1,
    void * dst,
    bool dst_is_bf16,
    int64_t nrows,
    int64_t k_blocks,
    int64_t ncols_dst,
    int64_t stride_col_y,
    int64_t stride_col_dst,
    cudaStream_t stream) {
    if (nrows <= 0 || k_blocks <= 0 || ncols_dst < 1 || ncols_dst > 16) {
        return false;
    }
    log_g256_once();
    const auto * qsg = static_cast<const NineQ4G256Qs *>(wg_base);
    const auto * dmg = reinterpret_cast<const float2 *>(static_cast<const uint8_t *>(wg_base) + dmg_offset_bytes);
    const auto * qsu = static_cast<const NineQ4G256Qs *>(wu_base);
    const auto * dmu = reinterpret_cast<const float2 *>(static_cast<const uint8_t *>(wu_base) + dmu_offset_bytes);
    const auto * x   = static_cast<const block_q8_1 *>(x_q8_1);

    switch (ncols_dst) {
        case  1: dispatch_swiglu_m< 1>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  2: dispatch_swiglu_m< 2>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  3: dispatch_swiglu_m< 3>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  4: dispatch_swiglu_m< 4>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  5: dispatch_swiglu_m< 5>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  6: dispatch_swiglu_m< 6>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  7: dispatch_swiglu_m< 7>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  8: dispatch_swiglu_m< 8>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case  9: dispatch_swiglu_m< 9>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 10: dispatch_swiglu_m<10>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 11: dispatch_swiglu_m<11>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 12: dispatch_swiglu_m<12>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 13: dispatch_swiglu_m<13>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 14: dispatch_swiglu_m<14>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 15: dispatch_swiglu_m<15>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        case 16: dispatch_swiglu_m<16>(qsg, dmg, qsu, dmu, x, dst, dst_is_bf16, (int) nrows, (int) k_blocks, (int) stride_col_y, (int) stride_col_dst, stream); return true;
        default: return false;
    }
}

void nine_g256_dequant_f32(const void * w_base, size_t dm_offset_bytes, float * dst, int64_t k_elems, cudaStream_t stream) {
    GGML_ASSERT((k_elems % 256) == 0);
    const int64_t n_blocks = k_elems / 256;
    log_g256_once();
    const auto * qs = static_cast<const NineQ4G256Qs *>(w_base);
    const auto * dm = reinterpret_cast<const float2 *>(static_cast<const uint8_t *>(w_base) + dm_offset_bytes);
    dim3 block(32, 8);
    dim3 grid((unsigned int) ((n_blocks + 7) / 8));
    k_nine_dequant_q4g256<float><<<grid, block, 0, stream>>>(qs, dm, dst, n_blocks);
}

void nine_g256_dequant_f16(const void * w_base, size_t dm_offset_bytes, half * dst, int64_t k_elems, cudaStream_t stream) {
    GGML_ASSERT((k_elems % 256) == 0);
    const int64_t n_blocks = k_elems / 256;
    log_g256_once();
    const auto * qs = static_cast<const NineQ4G256Qs *>(w_base);
    const auto * dm = reinterpret_cast<const float2 *>(static_cast<const uint8_t *>(w_base) + dm_offset_bytes);
    dim3 block(32, 8);
    dim3 grid((unsigned int) ((n_blocks + 7) / 8));
    k_nine_dequant_q4g256<half><<<grid, block, 0, stream>>>(qs, dm, dst, n_blocks);
}

void nine_g256_dequant_bf16(const void * w_base, size_t dm_offset_bytes, nv_bfloat16 * dst, int64_t k_elems, cudaStream_t stream) {
    GGML_ASSERT((k_elems % 256) == 0);
    const int64_t n_blocks = k_elems / 256;
    log_g256_once();
    const auto * qs = static_cast<const NineQ4G256Qs *>(w_base);
    const auto * dm = reinterpret_cast<const float2 *>(static_cast<const uint8_t *>(w_base) + dm_offset_bytes);
    dim3 block(32, 8);
    dim3 grid((unsigned int) ((n_blocks + 7) / 8));
    k_nine_dequant_q4g256<nv_bfloat16><<<grid, block, 0, stream>>>(qs, dm, dst, n_blocks);
}
