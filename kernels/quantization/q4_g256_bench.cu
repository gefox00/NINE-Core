// NINE-Core Custom SM86/SM89 CUDA Kernel Verification & Microbenchmark Suite
// Target: SM89 (RTX 4070 Ti SUPER, GPU0) & SM86 (RTX 3060, GPU1)
//
// Modes:
//   --verify-only         Run full numerical parity, non-uniform rejection, fallback, and
//                         SM86/SM89 multi-shape verification (safe alongside live server).
//   --bench               Run verification + exclusive GPU throughput microbenchmarks.
//   --test-nan-injection  Negative test: inject NaN & Inf and verify validator MUST fail!
//
// NOTE on Microbench vs Production Kernel Parity:
//   - k_mmvq_q4g256_soa, k_fused_swiglu_q4g256_soa, and k_dequant_q4g256_f32 below match
//     the exact warp algorithm in `kernels/quantization/nine_q4g256.cu` (compiled into ggml-cuda).
//   - Production `nine_q4g256.cu` additionally supports BF16 dst, strided `stride_col_y`/
//     `stride_col_dst`, and `M = 1..16` dispatch (falling back to cuBLAS dequant for M > 16).
//   - Production `ggml-cuda` baseline Q4_K uses llama.cpp's `mmvq.cu` / `mmq-few.cuh` (Tensor Core
//     for M >= 4), NOT `k_mmvq_q4k_baseline` below (which is a scalar dp4a reference only!).

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct BlockQ4K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4K) == 144, "block_q4_K size mismatch");

struct BlockQ8_1 {
    half2 ds;      // x = d, y = sum(x_i)
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "block_q8_1 size mismatch");

struct alignas(16) Q4G256QsBlock {
    uint32_t qs[32];
};
static_assert(sizeof(Q4G256QsBlock) == 128, "Q4G256QsBlock must be 128B");

// Host lossless converter matching kernels/quantization/nine_q4g256.cu check_and_repack_blocks()
static bool repack_q4k_to_q4g256(
    const BlockQ4K* src,
    Q4G256QsBlock* dst_qs,
    float2* dst_dm,
    size_t n_blocks) {
    auto block_uniform = [](const BlockQ4K& blk, uint8_t& s0_out, uint8_t& m0_out) -> bool {
        const uint8_t* sc = blk.scales;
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
    for (size_t b = 0; b < n_blocks; ++b) {
        if (!block_uniform(src[b], s0, m0)) return false;
        const float d_eff = __half2float(src[b].d) * float(s0);
        const float m_eff = __half2float(src[b].dmin) * float(m0);
        dst_dm[b] = make_float2(d_eff, m_eff);
        std::memcpy(&dst_qs[b], src[b].qs, 128);
    }
    return true;
}

static void quantize_f32_to_q8_1(const float* x, BlockQ8_1* y, int K) {
    int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const float* xb = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        float sum = 0.0f;
        for (int j = 0; j < 32; ++j) {
            int q = std::max(-127, std::min(127, (int)std::lrintf(xb[j] * id)));
            y[i].qs[j] = (int8_t)q;
            sum += d * float(q);
        }
        y[i].ds = __floats2half2_rn(d, sum);
    }
}

// Independent FP64 CPU reference: exact general Q4_K (decoding all 8 sub-blocks) * Q8_1
static void ref_q4k_q8_1_matvec_f64(
    const BlockQ4K* W,
    const BlockQ8_1* X,
    double* Y,
    int M, int N, int K) {
    int kb = K / 256;
    int kb8 = K / 32;
    for (int m = 0; m < M; ++m) {
        const BlockQ8_1* xm = X + (size_t)m * kb8;
        for (int n = 0; n < N; ++n) {
            const BlockQ4K* wn = W + (size_t)n * kb;
            double acc = 0.0;
            for (int b = 0; b < kb; ++b) {
                const double d = (double)__half2float(wn[b].d);
                const double dmin = (double)__half2float(wn[b].dmin);
                const uint8_t* sc = wn[b].scales;
                const uint8_t* qs = wn[b].qs;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    int sb_lo = chunk * 2;
                    int sb_hi = chunk * 2 + 1;
                    uint8_t s_lo, m_lo, s_hi, m_hi;
                    if (sb_lo < 4) {
                        s_lo = sc[sb_lo] & 63; m_lo = sc[sb_lo + 4] & 63;
                        s_hi = sc[sb_hi] & 63; m_hi = sc[sb_hi + 4] & 63;
                    } else {
                        s_lo = (sc[sb_lo + 4] & 0x0F) | ((sc[sb_lo - 4] >> 6) << 4);
                        m_lo = (sc[sb_lo + 4] >> 4)   | ((sc[sb_lo]     >> 6) << 4);
                        s_hi = (sc[sb_hi + 4] & 0x0F) | ((sc[sb_hi - 4] >> 6) << 4);
                        m_hi = (sc[sb_hi + 4] >> 4)   | ((sc[sb_hi]     >> 6) << 4);
                    }
                    const BlockQ8_1& x_lo = xm[b * 8 + sb_lo];
                    const BlockQ8_1& x_hi = xm[b * 8 + sb_hi];
                    float2 ds_lo = __half22float2(x_lo.ds);
                    float2 ds_hi = __half22float2(x_hi.ds);
                    int sum_lo = 0, sum_hi = 0;
                    for (int j = 0; j < 32; ++j) {
                        uint8_t byte_v = qs[chunk * 32 + j];
                        sum_lo += int(byte_v & 0x0F) * int(x_lo.qs[j]);
                        sum_hi += int(byte_v >> 4)   * int(x_hi.qs[j]);
                    }
                    acc += (d * s_lo) * (double)ds_lo.x * sum_lo - (dmin * m_lo) * (double)ds_lo.y;
                    acc += (d * s_hi) * (double)ds_hi.x * sum_hi - (dmin * m_hi) * (double)ds_hi.y;
                }
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
}

// Independent FP64 CPU reference for Q4_K dequantization
static void ref_q4k_dequant_f64(const BlockQ4K* W, double* out, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const double d = (double)__half2float(W[b].d);
        const double dmin = (double)__half2float(W[b].dmin);
        const uint8_t* sc = W[b].scales;
        const uint8_t* qs = W[b].qs;
        for (int chunk = 0; chunk < 4; ++chunk) {
            int sb_lo = chunk * 2;
            int sb_hi = chunk * 2 + 1;
            uint8_t s_lo, m_lo, s_hi, m_hi;
            if (sb_lo < 4) {
                s_lo = sc[sb_lo] & 63; m_lo = sc[sb_lo + 4] & 63;
                s_hi = sc[sb_hi] & 63; m_hi = sc[sb_hi + 4] & 63;
            } else {
                s_lo = (sc[sb_lo + 4] & 0x0F) | ((sc[sb_lo - 4] >> 6) << 4);
                m_lo = (sc[sb_lo + 4] >> 4)   | ((sc[sb_lo]     >> 6) << 4);
                s_hi = (sc[sb_hi + 4] & 0x0F) | ((sc[sb_hi - 4] >> 6) << 4);
                m_hi = (sc[sb_hi + 4] >> 4)   | ((sc[sb_hi]     >> 6) << 4);
            }
            for (int j = 0; j < 32; ++j) {
                uint8_t bv = qs[chunk * 32 + j];
                out[b * 256 + chunk * 64 + j]      = (d * s_lo) * double(bv & 0x0F) - (dmin * m_lo);
                out[b * 256 + chunk * 64 + 32 + j] = (d * s_hi) * double(bv >> 4)   - (dmin * m_hi);
            }
        }
    }
}

// ---------- CUDA Kernels ----------

template <int M_COLS, int NWARPS>
__global__ void k_mmvq_q4k_baseline(
    const BlockQ4K* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K_blocks) {
    const int row = blockIdx.x * NWARPS + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int chunk = lane >> 3;
    const int sub_i = lane & 7;
    const int q8_lo_idx = chunk * 2;
    const int q8_hi_idx = chunk * 2 + 1;
    const int kb8 = K_blocks * 8;

    float acc[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    const BlockQ4K* w_row = W + (size_t)row * K_blocks;
    for (int b = 0; b < K_blocks; ++b) {
        const BlockQ4K& blk = w_row[b];
        const float d = __half2float(blk.d);
        const float dmin = __half2float(blk.dmin);
        const uint8_t* sc = blk.scales;
        int sb_lo = q8_lo_idx;
        int sb_hi = q8_hi_idx;
        uint8_t s_lo, m_lo, s_hi, m_hi;
        if (sb_lo < 4) {
            s_lo = sc[sb_lo] & 63; m_lo = sc[sb_lo + 4] & 63;
            s_hi = sc[sb_hi] & 63; m_hi = sc[sb_hi + 4] & 63;
        } else {
            s_lo = (sc[sb_lo + 4] & 0x0F) | ((sc[sb_lo - 4] >> 6) << 4);
            m_lo = (sc[sb_lo + 4] >> 4)   | ((sc[sb_lo]     >> 6) << 4);
            s_hi = (sc[sb_hi + 4] & 0x0F) | ((sc[sb_hi - 4] >> 6) << 4);
            m_hi = (sc[sb_hi + 4] >> 4)   | ((sc[sb_hi]     >> 6) << 4);
        }
        const float d_lo = d * float(s_lo), min_lo = dmin * float(m_lo);
        const float d_hi = d * float(s_hi), min_hi = dmin * float(m_hi);

        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(blk.qs + lane * 4);
        const int v_lo = (int)(w4 & 0x0F0F0F0Fu);
        const int v_hi = (int)((w4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const BlockQ8_1& bx_lo = X[(size_t)m * kb8 + b * 8 + q8_lo_idx];
            const BlockQ8_1& bx_hi = X[(size_t)m * kb8 + b * 8 + q8_hi_idx];
            const int u_lo = *reinterpret_cast<const int*>(bx_lo.qs + sub_i * 4);
            const int u_hi = *reinterpret_cast<const int*>(bx_hi.qs + sub_i * 4);
            const int dot_lo = __dp4a(v_lo, u_lo, 0);
            const int dot_hi = __dp4a(v_hi, u_hi, 0);
            const float2 ds_lo = __half22float2(bx_lo.ds);
            const float2 ds_hi = __half22float2(bx_hi.ds);
            float term = d_lo * ds_lo.x * float(dot_lo) + d_hi * ds_hi.x * float(dot_hi);
            if (sub_i == 0) {
                term -= min_lo * ds_lo.y + min_hi * ds_hi.y;
            }
            acc[m] += term;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) Y[(size_t)m * N + row] = v;
    }
}

template <int M_COLS, int NWARPS>
__global__ void k_mmvq_q4g256_soa(
    const Q4G256QsBlock* __restrict__ W_qs,
    const float2* __restrict__ W_dm,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K_blocks) {
    const int row = blockIdx.x * NWARPS + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int chunk = lane >> 3;
    const int sub_i = lane & 7;
    const int q8_lo_idx = chunk * 2;
    const int q8_hi_idx = chunk * 2 + 1;
    const int kb8 = K_blocks * 8;

    float acc[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    const Q4G256QsBlock* row_qs = W_qs + (size_t)row * K_blocks;
    const float2* row_dm = W_dm + (size_t)row * K_blocks;

    for (int b = 0; b < K_blocks; ++b) {
        const uint32_t w4 = __ldg(&row_qs[b].qs[lane]);
        const float2 dm = __ldg(&row_dm[b]);
        const int v_lo = (int)(w4 & 0x0F0F0F0Fu);
        const int v_hi = (int)((w4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const BlockQ8_1& bx_lo = X[(size_t)m * kb8 + b * 8 + q8_lo_idx];
            const BlockQ8_1& bx_hi = X[(size_t)m * kb8 + b * 8 + q8_hi_idx];
            const int u_lo = *reinterpret_cast<const int*>(bx_lo.qs + sub_i * 4);
            const int u_hi = *reinterpret_cast<const int*>(bx_hi.qs + sub_i * 4);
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
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) Y[(size_t)m * N + row] = v;
    }
}

template <int M_COLS, int NWARPS>
__global__ void k_fused_swiglu_q4g256_soa(
    const Q4G256QsBlock* __restrict__ Wg_qs,
    const float2* __restrict__ Wg_dm,
    const Q4G256QsBlock* __restrict__ Wu_qs,
    const float2* __restrict__ Wu_dm,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K_blocks) {
    const int row = blockIdx.x * NWARPS + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int chunk = lane >> 3;
    const int sub_i = lane & 7;
    const int q8_lo_idx = chunk * 2;
    const int q8_hi_idx = chunk * 2 + 1;
    const int kb8 = K_blocks * 8;

    float acc_g[M_COLS], acc_u[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    const Q4G256QsBlock* rg_qs = Wg_qs + (size_t)row * K_blocks;
    const float2* rg_dm = Wg_dm + (size_t)row * K_blocks;
    const Q4G256QsBlock* ru_qs = Wu_qs + (size_t)row * K_blocks;
    const float2* ru_dm = Wu_dm + (size_t)row * K_blocks;

    for (int b = 0; b < K_blocks; ++b) {
        const uint32_t wg4 = __ldg(&rg_qs[b].qs[lane]);
        const uint32_t wu4 = __ldg(&ru_qs[b].qs[lane]);
        const float2 dmg = __ldg(&rg_dm[b]);
        const float2 dmu = __ldg(&ru_dm[b]);

        const int vg_lo = (int)(wg4 & 0x0F0F0F0Fu), vg_hi = (int)((wg4 >> 4) & 0x0F0F0F0Fu);
        const int vu_lo = (int)(wu4 & 0x0F0F0F0Fu), vu_hi = (int)((wu4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const BlockQ8_1& bx_lo = X[(size_t)m * kb8 + b * 8 + q8_lo_idx];
            const BlockQ8_1& bx_hi = X[(size_t)m * kb8 + b * 8 + q8_hi_idx];
            const int u_lo = *reinterpret_cast<const int*>(bx_lo.qs + sub_i * 4);
            const int u_hi = *reinterpret_cast<const int*>(bx_hi.qs + sub_i * 4);
            const float2 ds_lo = __half22float2(bx_lo.ds);
            const float2 ds_hi = __half22float2(bx_hi.ds);

            float tg = dmg.x * (ds_lo.x * float(__dp4a(vg_lo, u_lo, 0)) + ds_hi.x * float(__dp4a(vg_hi, u_hi, 0)));
            float tu = dmu.x * (ds_lo.x * float(__dp4a(vu_lo, u_lo, 0)) + ds_hi.x * float(__dp4a(vu_hi, u_hi, 0)));
            if (sub_i == 0) {
                float sy = ds_lo.y + ds_hi.y;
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
            float silu_g = g / (1.0f + expf(-g));
            Y[(size_t)m * N + row] = silu_g * u;
        }
    }
}

__global__ void k_dequant_q4g256_f32(
    const Q4G256QsBlock* __restrict__ W_qs,
    const float2* __restrict__ W_dm,
    float* __restrict__ dst,
    int64_t n_blocks) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x;
    const int chunk = lane >> 3;
    const int sub_i = lane & 7;
    const uint32_t w4 = __ldg(&W_qs[b].qs[lane]);
    const float2 dm = __ldg(&W_dm[b]);
    float* out_lo = dst + b * 256 + chunk * 64 + sub_i * 4;
    float* out_hi = out_lo + 32;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bv = (w4 >> (j * 8)) & 0xFFu;
        out_lo[j] = dm.x * float(bv & 0x0Fu) - dm.y;
        out_hi[j] = dm.x * float((bv >> 4) & 0x0Fu) - dm.y;
    }
}

// ---------- Strict Validator (explicit std::isfinite + worst (m,n) reporting) ----------

struct ParityReport {
    bool passed = false;
    bool non_finite_detected = false;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double worst_rel_denom = 1.0;
    int worst_m = -1;
    int worst_n = -1;
    double worst_ref = 0.0;
    double worst_got = 0.0;
};

static ParityReport check_matrix_parity(
    const float* got,
    const double* ref,
    int M, int N,
    double abs_tol,
    double rel_tol = -1.0) {
    ParityReport rep{};
    rep.passed = true;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const size_t idx = (size_t)m * N + n;
            const double r = ref[idx];
            const double g = (double)got[idx];
            if (!std::isfinite(r) || !std::isfinite(g)) {
                rep.passed = false;
                rep.non_finite_detected = true;
                rep.worst_m = m;
                rep.worst_n = n;
                rep.worst_ref = r;
                rep.worst_got = g;
                return rep;
            }
            const double ea = std::fabs(g - r);
            const double denom = std::max(1.0, std::fabs(r));
            const double er = ea / denom;
            if (ea > rep.max_abs) {
                rep.max_abs = ea;
                rep.worst_m = m;
                rep.worst_n = n;
                rep.worst_ref = r;
                rep.worst_got = g;
                rep.worst_rel_denom = denom;
            }
            if (er > rep.max_rel) {
                rep.max_rel = er;
            }
        }
    }
    if (rel_tol > 0.0) {
        // Extreme-magnitude mode: pass only if relative error <= rel_tol AND all finite
        if (rep.max_abs >= abs_tol && rep.max_rel >= rel_tol) {
            rep.passed = false;
        }
    } else {
        // Strict standard threshold (NEVER loosened from 1e-3!)
        if (rep.max_abs >= abs_tol) {
            rep.passed = false;
        }
    }
    return rep;
}

static bool dispatch_supported_shape(int M, int N, int K_blocks) {
    return (M >= 1 && M <= 16 && N > 0 && K_blocks > 0);
}

static void fill_uniform_q4k(
    std::vector<BlockQ4K>& w,
    uint32_t seed,
    bool zero_mode,
    bool extreme_mode) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
    std::uniform_int_distribution<int> ui(0, 255);
    std::uniform_int_distribution<int> u6(1, 63);
    for (auto& blk : w) {
        if (zero_mode) {
            blk.d = __float2half(0.0f);
            blk.dmin = __float2half(0.0f);
            std::memset(blk.scales, 0, sizeof(blk.scales));
            std::memset(blk.qs, 0, sizeof(blk.qs));
            continue;
        }
        float d_val = extreme_mode ? (0.015f + 0.025f * uf(rng)) : (0.0005f + 0.0015f * uf(rng));
        float m_val = extreme_mode ? (0.015f + 0.025f * uf(rng)) : (0.0005f + 0.0015f * uf(rng));
        blk.d = __float2half(d_val);
        blk.dmin = __float2half(m_val);
        uint8_t s0 = extreme_mode ? 63 : (uint8_t)u6(rng);
        uint8_t m0 = extreme_mode ? 63 : (uint8_t)u6(rng);
        for (int j = 0; j < 4; ++j) {
            blk.scales[j]     = (uint8_t)((s0 & 63) | ((s0 >> 4) << 6));
            blk.scales[j + 4] = (uint8_t)((m0 & 63) | ((m0 >> 4) << 6));
            blk.scales[j + 8] = (uint8_t)((s0 & 0x0F) | ((m0 & 0x0F) << 4));
        }
        for (int j = 0; j < 128; ++j) blk.qs[j] = (uint8_t)ui(rng);
    }
}

template <int M_COLS>
static bool verify_case_on_device(
    int dev, const char* dev_name, const char* tag,
    int N, int K, uint32_t seed, bool zero_mode, bool extreme_mode,
    bool verify_swiglu_and_dequant) {
    CHECK_CUDA(cudaSetDevice(dev));
    const int Kb = K / 256;
    const size_t n_blocks = (size_t)N * Kb;

    std::vector<BlockQ4K> h_wg(n_blocks);
    fill_uniform_q4k(h_wg, seed, zero_mode, extreme_mode);
    std::vector<Q4G256QsBlock> h_qsg(n_blocks);
    std::vector<float2> h_dmg(n_blocks);
    if (!repack_q4k_to_q4g256(h_wg.data(), h_qsg.data(), h_dmg.data(), n_blocks)) {
        std::fprintf(stderr, "[FAIL] GPU%d %s repack_q4k_to_q4g256 failed unexpectedly\n", dev, tag);
        return false;
    }

    std::vector<BlockQ4K> h_wu;
    std::vector<Q4G256QsBlock> h_qsu;
    std::vector<float2> h_dmu;
    if (verify_swiglu_and_dequant) {
        h_wu.resize(n_blocks);
        fill_uniform_q4k(h_wu, seed ^ 0x9E3779B9u, zero_mode, extreme_mode);
        h_qsu.resize(n_blocks);
        h_dmu.resize(n_blocks);
        if (!repack_q4k_to_q4g256(h_wu.data(), h_qsu.data(), h_dmu.data(), n_blocks)) {
            std::fprintf(stderr, "[FAIL] GPU%d %s up repack failed\n", dev, tag);
            return false;
        }
    }

    std::mt19937 rng(seed + 17);
    std::uniform_real_distribution<float> ux(extreme_mode ? -4.0f : -1.0f, extreme_mode ? 4.0f : 1.0f);
    std::vector<float> h_xf((size_t)M_COLS * K, 0.0f);
    if (!zero_mode) {
        for (float& v : h_xf) v = ux(rng);
    }
    std::vector<BlockQ8_1> h_xq((size_t)M_COLS * (K / 32));
    for (int m = 0; m < M_COLS; ++m) {
        quantize_f32_to_q8_1(h_xf.data() + (size_t)m * K, h_xq.data() + (size_t)m * (K / 32), K);
    }

    // Independent FP64 CPU references
    std::vector<double> ref_g((size_t)M_COLS * N);
    ref_q4k_q8_1_matvec_f64(h_wg.data(), h_xq.data(), ref_g.data(), M_COLS, N, K);

    std::vector<double> ref_swiglu;
    if (verify_swiglu_and_dequant) {
        std::vector<double> ref_u((size_t)M_COLS * N);
        ref_q4k_q8_1_matvec_f64(h_wu.data(), h_xq.data(), ref_u.data(), M_COLS, N, K);
        ref_swiglu.resize((size_t)M_COLS * N);
        for (size_t i = 0; i < ref_swiglu.size(); ++i) {
            double g = ref_g[i];
            double silu = g / (1.0 + std::exp(-g));
            ref_swiglu[i] = silu * ref_u[i];
        }
    }

    BlockQ4K* d_wk = nullptr;
    Q4G256QsBlock *d_qsg = nullptr, *d_qsu = nullptr;
    float2 *d_dmg = nullptr, *d_dmu = nullptr;
    BlockQ8_1* d_x = nullptr;
    float *d_yk = nullptr, *d_yg = nullptr, *d_ys = nullptr;

    CHECK_CUDA(cudaMalloc(&d_wk, n_blocks * sizeof(BlockQ4K)));
    CHECK_CUDA(cudaMalloc(&d_qsg, n_blocks * sizeof(Q4G256QsBlock)));
    CHECK_CUDA(cudaMalloc(&d_dmg, n_blocks * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_x, h_xq.size() * sizeof(BlockQ8_1)));
    CHECK_CUDA(cudaMalloc(&d_yk, (size_t)M_COLS * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yg, (size_t)M_COLS * N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_wk, h_wg.data(), n_blocks * sizeof(BlockQ4K), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qsg, h_qsg.data(), n_blocks * sizeof(Q4G256QsBlock), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dmg, h_dmg.data(), n_blocks * sizeof(float2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_xq.data(), h_xq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice));

    constexpr int NWARPS = 4;
    dim3 block(32, NWARPS), grid((N + NWARPS - 1) / NWARPS);
    k_mmvq_q4k_baseline<M_COLS, NWARPS><<<grid, block>>>(d_wk, d_x, d_yk, N, Kb);
    k_mmvq_q4g256_soa<M_COLS, NWARPS><<<grid, block>>>(d_qsg, d_dmg, d_x, d_yg, N, Kb);

    if (verify_swiglu_and_dequant) {
        CHECK_CUDA(cudaMalloc(&d_qsu, n_blocks * sizeof(Q4G256QsBlock)));
        CHECK_CUDA(cudaMalloc(&d_dmu, n_blocks * sizeof(float2)));
        CHECK_CUDA(cudaMalloc(&d_ys, (size_t)M_COLS * N * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_qsu, h_qsu.data(), n_blocks * sizeof(Q4G256QsBlock), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dmu, h_dmu.data(), n_blocks * sizeof(float2), cudaMemcpyHostToDevice));
        k_fused_swiglu_q4g256_soa<M_COLS, NWARPS><<<grid, block>>>(d_qsg, d_dmg, d_qsu, d_dmu, d_x, d_ys, N, Kb);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> y_k((size_t)M_COLS * N), y_g((size_t)M_COLS * N), y_s;
    CHECK_CUDA(cudaMemcpy(y_k.data(), d_yk, y_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(y_g.data(), d_yg, y_g.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Standard abs threshold = 1e-3 (NEVER loosened!); extreme mode allows FP32 rel_tol=1e-4 when |ref| >> 10
    const double abs_tol = 1e-3;
    const double rel_tol = extreme_mode ? 1e-4 : -1.0;

    ParityReport rk = check_matrix_parity(y_k.data(), ref_g.data(), M_COLS, N, abs_tol, rel_tol);
    ParityReport rg = check_matrix_parity(y_g.data(), ref_g.data(), M_COLS, N, abs_tol, rel_tol);
    bool all_ok = rk.passed && rg.passed;

    ParityReport rs{};
    rs.passed = true;
    ParityReport rs_vs_unfused{};
    rs_vs_unfused.passed = true;
    if (verify_swiglu_and_dequant) {
        y_s.resize((size_t)M_COLS * N);
        CHECK_CUDA(cudaMemcpy(y_s.data(), d_ys, y_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
        // 1. Direct check against independent FP64 CPU SwiGLU reference (strict 1e-3 abs on standard scale)
        rs = check_matrix_parity(y_s.data(), ref_swiglu.data(), M_COLS, N, abs_tol, extreme_mode ? 5e-4 : -1.0);

        // 2. Also verify exact fusion equivalence: Fused SwiGLU == silu(unfused G256 gate) * unfused G256 up
        float* d_yu = nullptr;
        CHECK_CUDA(cudaMalloc(&d_yu, (size_t)M_COLS * N * sizeof(float)));
        k_mmvq_q4g256_soa<M_COLS, NWARPS><<<grid, block>>>(d_qsu, d_dmu, d_x, d_yu, N, Kb);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> y_u((size_t)M_COLS * N);
        CHECK_CUDA(cudaMemcpy(y_u.data(), d_yu, y_u.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_yu);
        std::vector<double> unfused_swiglu((size_t)M_COLS * N);
        for (size_t i = 0; i < unfused_swiglu.size(); ++i) {
            double g = (double)y_g[i];
            unfused_swiglu[i] = (g / (1.0 + std::exp(-g))) * (double)y_u[i];
        }
        // Exact fusion equivalence: Fused SwiGLU == silu(unfused G256 gate) * unfused G256 up
        // Strict 1e-3 abs on standard scale (and 1e-5 rel for large outputs where 1 FP32 ULP > 1e-4)
        rs_vs_unfused = check_matrix_parity(y_s.data(), unfused_swiglu.data(), M_COLS, N, abs_tol, extreme_mode ? 1e-5 : -1.0);
        all_ok = all_ok && rs.passed && rs_vs_unfused.passed;
    }

    // Also verify SoA Q4_G256 dequant kernel on first min(n_blocks, 2048) blocks
    ParityReport rd{};
    rd.passed = true;
    if (verify_swiglu_and_dequant) {
        const size_t dq_blocks = std::min<size_t>(n_blocks, 2048);
        float* d_dq = nullptr;
        CHECK_CUDA(cudaMalloc(&d_dq, dq_blocks * 256 * sizeof(float)));
        dim3 db(32, 8), dg((unsigned int)((dq_blocks + 7) / 8));
        k_dequant_q4g256_f32<<<dg, db>>>(d_qsg, d_dmg, d_dq, (int64_t)dq_blocks);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_dq(dq_blocks * 256);
        std::vector<double> ref_dq(dq_blocks * 256);
        CHECK_CUDA(cudaMemcpy(h_dq.data(), d_dq, h_dq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ref_q4k_dequant_f64(h_wg.data(), ref_dq.data(), dq_blocks);
        rd = check_matrix_parity(h_dq.data(), ref_dq.data(), 1, (int)(dq_blocks * 256), 1e-5);
        cudaFree(d_dq);
        all_ok = all_ok && rd.passed;
    }

    std::printf(
        "[VERIFY GPU%d %-18s] %-26s M=%2d N=%5d K=%5d | Q4K abs=%.2e | G256 abs=%.2e rel=%.2e (denom=%.1f @(%d,%d)) | SwiGLU abs=%.2e (vsUnfused=%.2e) | Deq abs=%.2e -> %s\n",
        dev, dev_name, tag, M_COLS, N, K,
        rk.max_abs, rg.max_abs, rg.max_rel, rg.worst_rel_denom, rg.worst_m, rg.worst_n,
        rs.max_abs, rs_vs_unfused.max_abs, rd.max_abs,
        all_ok ? "PASS" : "FAIL");
    if (!all_ok) {
        std::fprintf(stderr, "  [DETAIL] Q4K=%s(m=%d,n=%d ref=%.6g got=%.6g) G256=%s(m=%d,n=%d ref=%.6g got=%.6g) SwiGLU=%s(m=%d,n=%d ref=%.6g got=%.6g) Deq=%s\n",
            rk.passed ? "OK" : "FAIL", rk.worst_m, rk.worst_n, rk.worst_ref, rk.worst_got,
            rg.passed ? "OK" : "FAIL", rg.worst_m, rg.worst_n, rg.worst_ref, rg.worst_got,
            rs.passed ? "OK" : "FAIL", rs.worst_m, rs.worst_n, rs.worst_ref, rs.worst_got,
            rd.passed ? "OK" : "FAIL");
    }

    cudaFree(d_wk); cudaFree(d_qsg); cudaFree(d_dmg); cudaFree(d_x); cudaFree(d_yk); cudaFree(d_yg);
    if (d_qsu) cudaFree(d_qsu);
    if (d_dmu) cudaFree(d_dmu);
    if (d_ys) cudaFree(d_ys);
    return all_ok;
}

static bool test_non_uniform_rejection_and_source_preservation() {
    const size_t n_blocks = 128;
    std::vector<BlockQ4K> base(n_blocks);
    fill_uniform_q4k(base, 2026, false, false);

    // Positive control: uniform blocks MUST repack cleanly
    std::vector<Q4G256QsBlock> dst_qs(n_blocks);
    std::vector<float2> dst_dm(n_blocks);
    if (!repack_q4k_to_q4g256(base.data(), dst_qs.data(), dst_dm.data(), n_blocks)) {
        std::fprintf(stderr, "[FAIL] Uniform positive control rejected!\n");
        return false;
    }

    // Corrupt a single sub-block scale/min at START (0), MIDDLE (64), and END (127)
    const size_t positions[3] = {0, n_blocks / 2, n_blocks - 1};
    const char* labels[3] = {"start(0)", "middle(64)", "end(127)"};
    for (int i = 0; i < 3; ++i) {
        std::vector<BlockQ4K> src = base;
        // Perturb sub-block 2 scale (keeps sub-block 0 unchanged!)
        uint8_t s0 = src[positions[i]].scales[0] & 63;
        uint8_t bad_s = (uint8_t)((s0 % 63) + 1);
        src[positions[i]].scales[2] = (uint8_t)((src[positions[i]].scales[2] & 0xC0) | (bad_s & 63));
        std::vector<BlockQ4K> snapshot = src;

        bool ok = repack_q4k_to_q4g256(src.data(), dst_qs.data(), dst_dm.data(), n_blocks);
        if (ok) {
            std::fprintf(stderr, "[FAIL] Non-uniform block at %s was NOT rejected!\n", labels[i]);
            return false;
        }
        if (std::memcmp(src.data(), snapshot.data(), src.size() * sizeof(BlockQ4K)) != 0) {
            std::fprintf(stderr, "[FAIL] Source Q4_K bytes were mutated on rejection at %s!\n", labels[i]);
            return false;
        }
        std::printf("[VERIFY HOST] Non-uniform Q4_K at %-11s -> REJECTED cleanly, source bytes preserved bit-for-bit -> PASS\n", labels[i]);
    }
    return true;
}

static bool test_unsupported_shape_fallback_guards() {
    bool ok = true;
    ok = ok && !dispatch_supported_shape(0, 256, 4);
    ok = ok && !dispatch_supported_shape(17, 256, 4);
    ok = ok && !dispatch_supported_shape(32, 256, 4);
    ok = ok && !dispatch_supported_shape(4, 0, 4);
    ok = ok && !dispatch_supported_shape(4, 256, 0);
    ok = ok && dispatch_supported_shape(1, 1, 1);
    ok = ok && dispatch_supported_shape(16, 19968, 26);
    std::printf("[VERIFY HOST] Unsupported shape fallback guards (M=0,17,32; N=0; Kb=0) -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

template <int M_COLS>
static void run_bench_for_m(
    int dev, const char* dev_name,
    const BlockQ4K* d_wk, const Q4G256QsBlock* d_qs, const float2* d_dm,
    const Q4G256QsBlock* d_qs2, const float2* d_dm2,
    const BlockQ8_1* d_x, float* d_y_k, float* d_y_g,
    int N, int K_blocks) {
    constexpr int NWARPS = 4;
    dim3 block(32, NWARPS);
    dim3 grid((N + NWARPS - 1) / NWARPS);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    auto time_ms = [&](auto&& launch) {
        for (int i = 0; i < 10; ++i) launch();
        cudaDeviceSynchronize();
        std::vector<float> times;
        for (int i = 0; i < 40; ++i) {
            cudaEventRecord(e0);
            launch();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };

    float ms_q4k = time_ms([&]() {
        k_mmvq_q4k_baseline<M_COLS, NWARPS><<<grid, block>>>(d_wk, d_x, d_y_k, N, K_blocks);
    });
    float ms_g256 = time_ms([&]() {
        k_mmvq_q4g256_soa<M_COLS, NWARPS><<<grid, block>>>(d_qs, d_dm, d_x, d_y_g, N, K_blocks);
    });
    float ms_fused = time_ms([&]() {
        k_fused_swiglu_q4g256_soa<M_COLS, NWARPS><<<grid, block>>>(d_qs, d_dm, d_qs2, d_dm2, d_x, d_y_g, N, K_blocks);
    });

    double bytes_q4k  = (double)N * K_blocks * sizeof(BlockQ4K);
    double bytes_g256 = (double)N * K_blocks * (sizeof(Q4G256QsBlock) + sizeof(float2));
    double bw_q4k   = bytes_q4k / (ms_q4k * 1e6);
    double bw_g256  = bytes_g256 / (ms_g256 * 1e6);
    double bw_fused = (2.0 * bytes_g256) / (ms_fused * 1e6);

    std::printf("[BENCH GPU%d %-18s] M=%2d | RefQ4K: %6.1f us (%5.1f GB/s) | SoA G256: %6.1f us (%5.1f GB/s, %+5.1f%%) | Fused SwiGLU: %6.1f us (%5.1f GB/s, vs 2xRef %+5.1f%%)\n",
        dev, dev_name, M_COLS,
        ms_q4k * 1000.0f, bw_q4k,
        ms_g256 * 1000.0f, bw_g256, (ms_q4k / ms_g256 - 1.0f) * 100.0f,
        ms_fused * 1000.0f, bw_fused, ((2.0f * ms_q4k) / ms_fused - 1.0f) * 100.0f);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

int main(int argc, char** argv) {
    bool verify_only = false;
    bool run_bench = false;
    bool test_nan_injection = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
        else if (std::strcmp(argv[i], "--test-nan-injection") == 0) test_nan_injection = true;
    }
    if (!verify_only && !run_bench && !test_nan_injection) {
        // Default: verify + bench (preserving legacy behavior when invoked without flags)
        run_bench = true;
    }

    // Negative verification mode: MUST return non-zero exit code when NaN or Inf is injected!
    if (test_nan_injection) {
        std::vector<double> ref = {1.0, -2.5, 3.25, 0.0};
        std::vector<float> got_nan = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.25f, 0.0f};
        std::vector<float> got_inf = {1.0f, -2.5f, std::numeric_limits<float>::infinity(), 0.0f};
        ParityReport r_nan = check_matrix_parity(got_nan.data(), ref.data(), 2, 2, 1e-3);
        ParityReport r_inf = check_matrix_parity(got_inf.data(), ref.data(), 2, 2, 1e-3);
        std::printf("[NEGATIVE-TEST] NaN injection -> passed=%s non_finite=%s @(m=%d,n=%d)\n",
            r_nan.passed ? "true" : "false", r_nan.non_finite_detected ? "true" : "false", r_nan.worst_m, r_nan.worst_n);
        std::printf("[NEGATIVE-TEST] Inf injection -> passed=%s non_finite=%s @(m=%d,n=%d)\n",
            r_inf.passed ? "true" : "false", r_inf.non_finite_detected ? "true" : "false", r_inf.worst_m, r_inf.worst_n);
        if (!r_nan.passed && r_nan.non_finite_detected && !r_inf.passed && r_inf.non_finite_detected) {
            // Deliberately exit non-zero (2) to confirm failure exit semantics on corrupted output!
            std::fprintf(stderr, "[NEGATIVE-TEST] Validator correctly REJECTED NaN and Inf (exiting with code 2 as expected).\n");
            return 2;
        }
        std::fprintf(stderr, "[ERROR] Validator FAILED to reject NaN/Inf!\n");
        return 0;
    }

    bool all_ok = true;
    all_ok = test_non_uniform_rejection_and_source_preservation() && all_ok;
    all_ok = test_unsupported_shape_fallback_guards() && all_ok;

    int n_dev = 0;
    CHECK_CUDA(cudaGetDeviceCount(&n_dev));
    if (n_dev <= 0) {
        std::fprintf(stderr, "[ERROR] No CUDA devices found\n");
        return 1;
    }

    for (int d = 0; d < n_dev; ++d) {
        cudaDeviceProp prop{};
        CHECK_CUDA(cudaGetDeviceProperties(&prop, d));
        std::printf("\n=== Numerical Parity Verification on GPU%d: %s (sm_%d%d) ===\n",
            d, prop.name, prop.major, prop.minor);

        // 1. All M in {1, 2, 4, 8, 16} with odd/remainder N + multiple seeds
        all_ok = verify_case_on_device<1>(d, prop.name, "odd_N1_seed42",     1, 256,   42,    false, false, true) && all_ok;
        all_ok = verify_case_on_device<2>(d, prop.name, "odd_N3_seed1337",   3, 512,   1337,  false, false, true) && all_ok;
        all_ok = verify_case_on_device<4>(d, prop.name, "odd_N13_seed99991", 13, 1024, 99991, false, false, true) && all_ok;
        all_ok = verify_case_on_device<8>(d, prop.name, "odd_N255_K6656",    255, 6656, 42,   false, false, true) && all_ok;
        all_ok = verify_case_on_device<16>(d, prop.name, "odd_N257_K6656",   257, 6656, 1337, false, false, true) && all_ok;

        // 2. Zero & Extreme value cases
        all_ok = verify_case_on_device<4>(d, prop.name, "zeros_N64_K1024",   64, 1024, 7,     true,  false, true) && all_ok;
        all_ok = verify_case_on_device<4>(d, prop.name, "extreme_N64_K2048", 64, 2048, 88,    false, true,  true) && all_ok;

        // 3. Full Glimmer 1.5 FFN & 65/35 Tensor-Split Shard shapes (both odd and full N!)
        all_ok = verify_case_on_device<1>(d, prop.name, "glimmer_ffn_up_full",     19968, 6656,  101, false, false, false) && all_ok;
        all_ok = verify_case_on_device<1>(d, prop.name, "glimmer_ffn_down_full",   6656,  19968, 102, false, false, false) && all_ok;
        all_ok = verify_case_on_device<4>(d, prop.name, "shard65_gpu0_up_oddN",    12979, 6656,  103, false, false, true)  && all_ok;
        all_ok = verify_case_on_device<4>(d, prop.name, "shard35_gpu1_up_oddN",    6989,  6656,  104, false, false, true)  && all_ok;
        all_ok = verify_case_on_device<8>(d, prop.name, "shard65_gpu0_down",       6656,  12800, 105, false, false, false) && all_ok;
        all_ok = verify_case_on_device<16>(d, prop.name, "shard35_gpu1_down",      6656,  7168,  106, false, false, false) && all_ok;
    }

    if (!all_ok) {
        std::fprintf(stderr, "\n[RESULT] ONE OR MORE NUMERICAL VERIFICATION CHECKS FAILED!\n");
        return 1;
    }
    std::printf("\n[RESULT] ALL SM89/SM86 NUMERICAL PARITY, NON-UNIFORM REJECTION & FALLBACK CHECKS PASSED!\n");

    if (!run_bench) {
        return 0;
    }

    // Exclusive-GPU Throughput Microbenchmark (N=19968, K=6656) across both GPUs and M=1,2,4,8,16
    const int N = 19968, K = 6656, Kb = K / 256;
    const size_t n_blocks = (size_t)N * Kb;
    for (int d = 0; d < n_dev; ++d) {
        CHECK_CUDA(cudaSetDevice(d));
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, d);
        std::printf("\n=== Glimmer 1.5 FFN Kernel Microbenchmark (N=%d, K=%d) on GPU%d: %s (sm_%d%d) ===\n",
            N, K, d, prop.name, prop.major, prop.minor);

        BlockQ4K* d_wk; Q4G256QsBlock *d_qs, *d_qs2; float2 *d_dm, *d_dm2; BlockQ8_1* d_x; float *d_yk, *d_yg;
        CHECK_CUDA(cudaMalloc(&d_wk,  n_blocks * sizeof(BlockQ4K)));
        CHECK_CUDA(cudaMalloc(&d_qs,  n_blocks * sizeof(Q4G256QsBlock)));
        CHECK_CUDA(cudaMalloc(&d_dm,  n_blocks * sizeof(float2)));
        CHECK_CUDA(cudaMalloc(&d_qs2, n_blocks * sizeof(Q4G256QsBlock)));
        CHECK_CUDA(cudaMalloc(&d_dm2, n_blocks * sizeof(float2)));
        CHECK_CUDA(cudaMalloc(&d_x,   (size_t)16 * (K / 32) * sizeof(BlockQ8_1)));
        CHECK_CUDA(cudaMalloc(&d_yk,  (size_t)16 * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_yg,  (size_t)16 * N * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_wk, 0x33, n_blocks * sizeof(BlockQ4K)));
        CHECK_CUDA(cudaMemset(d_qs, 0x33, n_blocks * sizeof(Q4G256QsBlock)));
        CHECK_CUDA(cudaMemset(d_dm, 0x3C, n_blocks * sizeof(float2)));
        CHECK_CUDA(cudaMemset(d_qs2, 0x33, n_blocks * sizeof(Q4G256QsBlock)));
        CHECK_CUDA(cudaMemset(d_dm2, 0x3C, n_blocks * sizeof(float2)));
        CHECK_CUDA(cudaMemset(d_x, 0x22, (size_t)16 * (K / 32) * sizeof(BlockQ8_1)));

        run_bench_for_m<1>(d, prop.name, d_wk, d_qs, d_dm, d_qs2, d_dm2, d_x, d_yk, d_yg, N, Kb);
        run_bench_for_m<2>(d, prop.name, d_wk, d_qs, d_dm, d_qs2, d_dm2, d_x, d_yk, d_yg, N, Kb);
        run_bench_for_m<4>(d, prop.name, d_wk, d_qs, d_dm, d_qs2, d_dm2, d_x, d_yk, d_yg, N, Kb);
        run_bench_for_m<8>(d, prop.name, d_wk, d_qs, d_dm, d_qs2, d_dm2, d_x, d_yk, d_yg, N, Kb);
        run_bench_for_m<16>(d, prop.name, d_wk, d_qs, d_dm, d_qs2, d_dm2, d_x, d_yk, d_yg, N, Kb);

        cudaFree(d_wk); cudaFree(d_qs); cudaFree(d_dm); cudaFree(d_qs2); cudaFree(d_dm2);
        cudaFree(d_x); cudaFree(d_yk); cudaFree(d_yg);
    }
    return 0;
}
