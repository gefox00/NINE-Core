// NINE-Core Hardware Profiler (nine-probe)
// Empirically profiles CPU topology (P-Core/E-Core/ISA/NUMA/RAM BW),
// per-GPU memory BW, H2D/D2H, P2P vs Pinned Host Staging across payload sizes,
// PCIe latency, kernel launch + CUDA Graph delta, FP16/BF16/INT8 GEMM,
// and Q4_K / Q4_G256 quantized GEMV bandwidth on SM86/SM89.
// Never assumes unverified hardware capabilities.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <windows.h>
#include <dxgi1_2.h>
#include <intrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_e), (int)_e); \
        return false; \
    } \
} while (0)

#define CUDA_CHECK_EXIT(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_e), (int)_e); \
        std::exit(1); \
    } \
} while (0)

namespace {

// ---------- Kernels ----------

__global__ void k_empty() {}

__global__ void k_stream_copy_f4(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

// Synthetic Q4_K-like (144 B / 256 weights) vs Q4_G256 (132 B / 256 weights) streaming GEMV kernel
// Measures realistic quantized weight-read + dp4a/FMA decode bandwidth on M=1, N=19968, K=6656 (Muse Glimmer FFN)
struct alignas(16) BlockQ4G256 {
    half scale;
    half offset;
    uint32_t qs[32]; // 128 bytes = 256 x 4-bit codes
}; // 132 bytes -> padded to 144 if aligned(16), so let's pack tightly with raw byte array!

struct BlockQ4G256Packed {
    half scale;
    half offset;
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4G256Packed) == 132, "Q4_G256 must be exactly 132 bytes");

struct BlockQ4KRaw {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4KRaw) == 144, "Q4_K must be exactly 144 bytes");

__global__ void k_gemv_q4g256_bench(
    const BlockQ4G256Packed* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K_blocks) {
    // 1 warp per output row
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const BlockQ4G256Packed* row = W + (size_t)warp_id * K_blocks;
    float acc = 0.0f;

    for (int b = 0; b < K_blocks; ++b) {
        const BlockQ4G256Packed& blk = row[b];
        float sc = __half2float(blk.scale);
        float off = __half2float(blk.offset);
        // Each lane handles 4 bytes = 8 weights
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(blk.qs + lane * 4);
        const float* xb = x + b * 256 + lane * 8;
        float local = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t byte_v = (packed >> (j * 8)) & 0xFFu;
            float q0 = float(byte_v & 0x0Fu);
            float q1 = float((byte_v >> 4) & 0x0Fu);
            local = fmaf((q0 + off) * sc, xb[j * 2 + 0], local);
            local = fmaf((q1 + off) * sc, xb[j * 2 + 1], local);
        }
        acc += local;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y[warp_id] = acc;
    }
}

__global__ void k_gemv_q4k_bench(
    const BlockQ4KRaw* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K_blocks) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const BlockQ4KRaw* row = W + (size_t)warp_id * K_blocks;
    float acc = 0.0f;

    for (int b = 0; b < K_blocks; ++b) {
        const BlockQ4KRaw& blk = row[b];
        float d = __half2float(blk.d);
        float dmin = __half2float(blk.dmin);
        int sb = lane >> 2; // 0..7 sub-block
        uint8_t sc_q, m_q;
        if (sb < 4) {
            sc_q = blk.scales[sb] & 63;
            m_q  = blk.scales[sb + 4] & 63;
        } else {
            sc_q = (blk.scales[sb + 4] & 0x0F) | ((blk.scales[sb - 4] >> 6) << 4);
            m_q  = (blk.scales[sb + 4] >> 4)   | ((blk.scales[sb]     >> 6) << 4);
        }
        float sc = d * float(sc_q);
        float mn = dmin * float(m_q);

        const uint32_t packed = *reinterpret_cast<const uint32_t*>(blk.qs + lane * 4);
        const float* xb = x + b * 256 + lane * 8;
        float local = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t byte_v = (packed >> (j * 8)) & 0xFFu;
            float q0 = float(byte_v & 0x0Fu);
            float q1 = float((byte_v >> 4) & 0x0Fu);
            local = fmaf(q0 * sc - mn, xb[j * 2 + 0], local);
            local = fmaf(q1 * sc - mn, xb[j * 2 + 1], local);
        }
        acc += local;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y[warp_id] = acc;
    }
}

// ---------- Helpers ----------

std::string json_escape(const std::string& s) {
    std::ostringstream o;
    for (char c : s) {
        switch (c) {
            case '"': o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\n': o << "\\n"; break;
            case '\r': o << "\\r"; break;
            case '\t': o << "\\t"; break;
            default: o << c; break;
        }
    }
    return o.str();
}

std::string format_uuid(const cudaUUID_t& u) {
    char buf[64];
    std::snprintf(buf, sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        (uint8_t)u.bytes[0], (uint8_t)u.bytes[1], (uint8_t)u.bytes[2], (uint8_t)u.bytes[3],
        (uint8_t)u.bytes[4], (uint8_t)u.bytes[5],
        (uint8_t)u.bytes[6], (uint8_t)u.bytes[7],
        (uint8_t)u.bytes[8], (uint8_t)u.bytes[9],
        (uint8_t)u.bytes[10], (uint8_t)u.bytes[11], (uint8_t)u.bytes[12],
        (uint8_t)u.bytes[13], (uint8_t)u.bytes[14], (uint8_t)u.bytes[15]);
    return std::string(buf);
}

std::string iso_timestamp() {
    std::time_t now = std::time(nullptr);
    std::tm tm_now{};
    localtime_s(&tm_now, &now);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm_now);
    return std::string(buf);
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---------- CPU Probe ----------

struct CpuProfile {
    std::string brand;
    int logical_cores = 0;
    std::vector<int> p_core_ids;
    std::vector<int> e_core_ids;
    uint64_t p_core_mask = 0;
    uint64_t e_core_mask = 0;
    int numa_nodes = 1;
    uint64_t total_ram_bytes = 0;
    uint64_t free_ram_bytes = 0;
    bool avx2 = false, fma = false, f16c = false, avx_vnni = false, avx512f = false, bmi2 = false;
    double mem_bw_all_cores_gbps = 0.0;
    double mem_bw_p_cores_gbps = 0.0;
};

double measure_cpu_mem_bw(const std::vector<int>& core_ids) {
    const size_t total_bytes = 512ULL * 1024 * 1024; // 512 MiB src + 512 MiB dst = 1 GiB traffic
    int n_threads = std::max(1, (int)core_ids.size());
    std::vector<uint8_t> src(total_bytes, 0x5A);
    std::vector<uint8_t> dst(total_bytes, 0x00);

    // Warmup touch
    std::memcpy(dst.data(), src.data(), total_bytes);

    std::vector<double> gbps_samples;
    for (int iter = 0; iter < 5; ++iter) {
        size_t chunk = total_bytes / n_threads;
        auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            int cpu_id = core_ids[t];
            size_t off = (size_t)t * chunk;
            size_t len = (t == n_threads - 1) ? (total_bytes - off) : chunk;
            threads.emplace_back([&, cpu_id, off, len]() {
                if (cpu_id >= 0 && cpu_id < 64) {
                    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)(1ULL << cpu_id));
                }
                std::memcpy(dst.data() + off, src.data() + off, len);
            });
        }
        for (auto& th : threads) th.join();
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        // Read + Write = 2 * total_bytes
        gbps_samples.push_back((2.0 * (double)total_bytes) / (sec * 1e9));
    }
    return median(gbps_samples);
}

CpuProfile probe_cpu() {
    CpuProfile c;
    int cpuInfo[4] = {};
    char brand[64] = {};
    __cpuid(cpuInfo, 0x80000002); std::memcpy(brand, cpuInfo, 16);
    __cpuid(cpuInfo, 0x80000003); std::memcpy(brand + 16, cpuInfo, 16);
    __cpuid(cpuInfo, 0x80000004); std::memcpy(brand + 32, cpuInfo, 16);
    c.brand = std::string(brand);
    while (!c.brand.empty() && c.brand.back() == ' ') c.brand.pop_back();

    __cpuid(cpuInfo, 1);
    c.fma  = (cpuInfo[2] & (1 << 12)) != 0;
    c.f16c = (cpuInfo[2] & (1 << 29)) != 0;

    int ext7_0[4] = {}, ext7_1[4] = {};
    __cpuidex(ext7_0, 7, 0);
    c.avx2    = (ext7_0[1] & (1 << 5)) != 0;
    c.bmi2    = (ext7_0[1] & (1 << 8)) != 0;
    c.avx512f = (ext7_0[1] & (1 << 16)) != 0;
    __cpuidex(ext7_1, 7, 1);
    c.avx_vnni = (ext7_1[0] & (1 << 4)) != 0;

    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    c.logical_cores = (int)si.dwNumberOfProcessors;

    ULONG highest_node = 0;
    if (GetNumaHighestNodeNumber(&highest_node)) {
        c.numa_nodes = (int)highest_node + 1;
    }

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        c.total_ram_bytes = ms.ullTotalPhys;
        c.free_ram_bytes  = ms.ullAvailPhys;
    }

    DWORD buf_len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buf_len);
    if (buf_len > 0) {
        std::vector<uint8_t> buf(buf_len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &buf_len)) {
            DWORD off = 0;
            while (off < buf_len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (info->Relationship == RelationProcessorCore) {
                    uint8_t eff = info->Processor.EfficiencyClass;
                    uint64_t mask = (uint64_t)info->Processor.GroupMask[0].Mask;
                    for (int bit = 0; bit < 64; ++bit) {
                        if ((mask >> bit) & 1ULL) {
                            if (eff >= 1) {
                                c.p_core_ids.push_back(bit);
                                c.p_core_mask |= (1ULL << bit);
                            } else {
                                c.e_core_ids.push_back(bit);
                                c.e_core_mask |= (1ULL << bit);
                            }
                        }
                    }
                }
                off += info->Size;
            }
        }
    }

    std::vector<int> all_ids;
    for (int i = 0; i < c.logical_cores; ++i) all_ids.push_back(i);
    c.mem_bw_all_cores_gbps = measure_cpu_mem_bw(all_ids);
    c.mem_bw_p_cores_gbps   = measure_cpu_mem_bw(c.p_core_ids.empty() ? all_ids : c.p_core_ids);
    return c;
}

// ---------- DXGI Shared Memory Probe ----------

struct DxgiAdapterInfo {
    std::string name;
    uint64_t dedicated_vram_bytes = 0;
    uint64_t shared_sysmem_bytes = 0;
};

std::vector<DxgiAdapterInfo> probe_dxgi() {
    std::vector<DxgiAdapterInfo> out;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
        return out;
    }
    for (UINT i = 0; ; ++i) {
        IDXGIAdapter1* adapter = nullptr;
        if (factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                char mb[256] = {};
                WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, mb, sizeof(mb), nullptr, nullptr);
                DxgiAdapterInfo info;
                info.name = mb;
                info.dedicated_vram_bytes = (uint64_t)desc.DedicatedVideoMemory;
                info.shared_sysmem_bytes  = (uint64_t)desc.SharedSystemMemory;
                out.push_back(info);
            }
        }
        adapter->Release();
    }
    factory->Release();
    return out;
}

// ---------- GPU Probe ----------

struct TransferPoint {
    size_t bytes = 0;
    double gbps = 0.0;
    double latency_us = 0.0;
};

struct GpuProfile {
    int index = 0;
    std::string name;
    std::string uuid;
    int cc_major = 0, cc_minor = 0;
    int sm_count = 0;
    int l2_cache_bytes = 0;
    int shared_mem_per_block = 0;
    int shared_mem_per_sm = 0;
    int pci_domain = 0, pci_bus = 0, pci_device = 0;
    int mem_bus_width_bits = 0;
    double theoretical_bw_gbps = 0.0;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_free_bytes = 0;
    uint64_t wddm_shared_sysmem_bytes = 0;
    bool tc_fp16 = false, tc_bf16 = false, tc_tf32 = false, tc_int8 = false, tc_fp8 = false;

    double measured_d2d_copy_gbps = 0.0;
    double measured_kernel_bw_gbps = 0.0;
    std::vector<TransferPoint> h2d_pinned;
    std::vector<TransferPoint> d2h_pinned;
    double h2d_pageable_64mb_gbps = 0.0;
    double d2h_pageable_64mb_gbps = 0.0;

    double kernel_launch_us = 0.0;
    double graph_launch_us = 0.0;
    double graph_speedup = 1.0;
    double sync_overhead_us = 0.0;

    double fp16_gemm_tflops = 0.0;
    double bf16_gemm_tflops = 0.0;
    double int8_gemm_tops = 0.0;
    double glimmer_ffn_fp16_tflops = 0.0;
    double glimmer_ffn_int8_tops = 0.0;

    double q4k_gemv_gbps = 0.0;
    double q4k_gemv_us = 0.0;
    double q4g256_gemv_gbps = 0.0;
    double q4g256_gemv_us = 0.0;
};

struct PeerLinkProfile {
    int src = 0;
    int dst = 1;
    bool can_access_peer = false;
    bool p2p_enabled = false;
    std::string recommended_transport;
    std::vector<TransferPoint> direct_or_default;
    std::vector<TransferPoint> pinned_staged;
};

double bench_cuda_event_ms(cudaStream_t stream, int warmup, int iters, const std::function<void()>& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        fn();
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        samples.push_back((double)ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return median(samples);
}

GpuProfile probe_gpu(int dev, const std::vector<DxgiAdapterInfo>& dxgi_list) {
    GpuProfile g;
    g.index = dev;
    CUDA_CHECK_EXIT(cudaSetDevice(dev));

    cudaDeviceProp prop{};
    CUDA_CHECK_EXIT(cudaGetDeviceProperties(&prop, dev));

    g.name = prop.name;
    g.uuid = format_uuid(prop.uuid);
    g.cc_major = prop.major;
    g.cc_minor = prop.minor;
    g.sm_count = prop.multiProcessorCount;
    g.l2_cache_bytes = prop.l2CacheSize;
    g.shared_mem_per_block = (int)prop.sharedMemPerBlock;
    g.shared_mem_per_sm = (int)prop.sharedMemPerMultiprocessor;
    g.pci_domain = prop.pciDomainID;
    g.pci_bus = prop.pciBusID;
    g.pci_device = prop.pciDeviceID;
    g.mem_bus_width_bits = prop.memoryBusWidth;

    int mem_clk_khz = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, dev);
    // DDR factor 2x * bus_width/8
    g.theoretical_bw_gbps = 2.0 * ((double)mem_clk_khz * 1e3) * ((double)prop.memoryBusWidth / 8.0) / 1e9;

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    g.vram_total_bytes = total_b;
    g.vram_free_bytes  = free_b;

    for (const auto& d : dxgi_list) {
        if (d.name.find(g.name) != std::string::npos || g.name.find(d.name) != std::string::npos) {
            g.wddm_shared_sysmem_bytes = d.shared_sysmem_bytes;
            break;
        }
    }

    int cc = g.cc_major * 10 + g.cc_minor;
    g.tc_fp16 = (cc >= 70);
    g.tc_bf16 = (cc >= 80);
    g.tc_tf32 = (cc >= 80);
    g.tc_int8 = (cc >= 75);
    g.tc_fp8  = (cc >= 89);

    cudaStream_t stream;
    CUDA_CHECK_EXIT(cudaStreamCreate(&stream));

    // 1. Device Memory Bandwidth (256 MiB src + 256 MiB dst = 512 MiB traffic)
    {
        const size_t bytes = 256ULL * 1024 * 1024;
        void *d_src = nullptr, *d_dst = nullptr;
        CUDA_CHECK_EXIT(cudaMalloc(&d_src, bytes));
        CUDA_CHECK_EXIT(cudaMalloc(&d_dst, bytes));
        CUDA_CHECK_EXIT(cudaMemsetAsync(d_src, 0x3C, bytes, stream));
        CUDA_CHECK_EXIT(cudaStreamSynchronize(stream));

        double d2d_ms = bench_cuda_event_ms(stream, 5, 15, [&]() {
            cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, stream);
        });
        g.measured_d2d_copy_gbps = (2.0 * (double)bytes) / (d2d_ms * 1e6);

        size_t n_f4 = bytes / sizeof(float4);
        int blocks = g.sm_count * 16;
        double k_ms = bench_cuda_event_ms(stream, 5, 15, [&]() {
            k_stream_copy_f4<<<blocks, 256, 0, stream>>>((const float4*)d_src, (float4*)d_dst, n_f4);
        });
        g.measured_kernel_bw_gbps = (2.0 * (double)bytes) / (k_ms * 1e6);

        cudaFree(d_src);
        cudaFree(d_dst);
    }

    // 2. H2D / D2H Pinned & Pageable
    {
        std::vector<size_t> sizes = { 16ULL*1024, 64ULL*1024, 256ULL*1024, 1024ULL*1024, 16ULL*1024*1024, 64ULL*1024*1024 };
        size_t max_sz = sizes.back();
        void* h_pin = nullptr;
        void* d_buf = nullptr;
        CUDA_CHECK_EXIT(cudaHostAlloc(&h_pin, max_sz, cudaHostAllocDefault));
        CUDA_CHECK_EXIT(cudaMalloc(&d_buf, max_sz));
        std::memset(h_pin, 0x2A, max_sz);

        for (size_t sz : sizes) {
            int iters = (sz <= 1024ULL*1024) ? 40 : 12;
            double h2d_ms = bench_cuda_event_ms(stream, 5, iters, [&]() {
                cudaMemcpyAsync(d_buf, h_pin, sz, cudaMemcpyHostToDevice, stream);
            });
            double d2h_ms = bench_cuda_event_ms(stream, 5, iters, [&]() {
                cudaMemcpyAsync(h_pin, d_buf, sz, cudaMemcpyDeviceToHost, stream);
            });
            g.h2d_pinned.push_back({sz, (double)sz / (h2d_ms * 1e6), h2d_ms * 1000.0});
            g.d2h_pinned.push_back({sz, (double)sz / (d2h_ms * 1e6), d2h_ms * 1000.0});
        }

        std::vector<uint8_t> h_page(max_sz, 0x11);
        double h2d_p_ms = bench_cuda_event_ms(stream, 3, 8, [&]() {
            cudaMemcpyAsync(d_buf, h_page.data(), max_sz, cudaMemcpyHostToDevice, stream);
        });
        double d2h_p_ms = bench_cuda_event_ms(stream, 3, 8, [&]() {
            cudaMemcpyAsync(h_page.data(), d_buf, max_sz, cudaMemcpyDeviceToHost, stream);
        });
        g.h2d_pageable_64mb_gbps = (double)max_sz / (h2d_p_ms * 1e6);
        g.d2h_pageable_64mb_gbps = (double)max_sz / (d2h_p_ms * 1e6);

        cudaFreeHost(h_pin);
        cudaFree(d_buf);
    }

    // 3. Kernel Launch Latency, CUDA Graph Replay & Sync Overhead
    {
        const int N_LAUNCH = 200;
        // Normal batch of launches
        for (int i = 0; i < 10; ++i) k_empty<<<1, 1, 0, stream>>>();
        cudaStreamSynchronize(stream);

        std::vector<double> norm_us, graph_us, sync_us;
        for (int r = 0; r < 10; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < N_LAUNCH; ++i) k_empty<<<1, 1, 0, stream>>>();
            cudaStreamSynchronize(stream);
            auto t1 = std::chrono::high_resolution_clock::now();
            norm_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / N_LAUNCH);
        }
        g.kernel_launch_us = median(norm_us);

        // CUDA Graph capture of N_LAUNCH empty kernels
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        for (int i = 0; i < N_LAUNCH; ++i) k_empty<<<1, 1, 0, stream>>>();
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
        cudaGraphLaunch(graph_exec, stream);
        cudaStreamSynchronize(stream);

        for (int r = 0; r < 10; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            cudaGraphLaunch(graph_exec, stream);
            cudaStreamSynchronize(stream);
            auto t1 = std::chrono::high_resolution_clock::now();
            graph_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / N_LAUNCH);
        }
        g.graph_launch_us = median(graph_us);
        g.graph_speedup = (g.graph_launch_us > 0.0) ? (g.kernel_launch_us / g.graph_launch_us) : 1.0;

        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);

        for (int r = 0; r < 30; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            k_empty<<<1, 1, 0, stream>>>();
            cudaStreamSynchronize(stream);
            auto t1 = std::chrono::high_resolution_clock::now();
            sync_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        g.sync_overhead_us = median(sync_us);
    }

    // 4. Tensor Core GEMM Benchmarks (FP16, BF16, INT8) via cuBLAS
    {
        cublasHandle_t cublas;
        cublasCreate(&cublas);
        cublasSetStream(cublas, stream);

        auto bench_gemm = [&](int M, int N, int K, cudaDataType_t Atype, cudaDataType_t Ctype, cublasComputeType_t comp) -> double {
            size_t szA = (size_t)M * K * (Atype == CUDA_R_8I ? 1 : 2);
            size_t szB = (size_t)K * N * (Atype == CUDA_R_8I ? 1 : 2);
            size_t szC = (size_t)M * N * (Ctype == CUDA_R_32I ? 4 : (Ctype == CUDA_R_32F ? 4 : 2));
            void *dA = nullptr, *dB = nullptr, *dC = nullptr;
            if (cudaMalloc(&dA, szA) != cudaSuccess || cudaMalloc(&dB, szB) != cudaSuccess || cudaMalloc(&dC, szC) != cudaSuccess) {
                cudaFree(dA); cudaFree(dB); cudaFree(dC);
                return 0.0;
            }
            cudaMemsetAsync(dA, 1, szA, stream);
            cudaMemsetAsync(dB, 1, szB, stream);
            cudaMemsetAsync(dC, 0, szC, stream);

            float alpha_f = 1.0f, beta_f = 0.0f;
            int32_t alpha_i = 1, beta_i = 0;
            const void* p_alpha = (comp == CUBLAS_COMPUTE_32I) ? (const void*)&alpha_i : (const void*)&alpha_f;
            const void* p_beta  = (comp == CUBLAS_COMPUTE_32I) ? (const void*)&beta_i  : (const void*)&beta_f;

            // Column-major cublas: C(N,M) = B^T(N,K) * A(K,M)
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, M, K,
                p_alpha,
                dB, Atype, K,
                dA, Atype, K,
                p_beta,
                dC, Ctype, N,
                comp, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                cudaFree(dA); cudaFree(dB); cudaFree(dC);
                return 0.0;
            }
            double ms = bench_cuda_event_ms(stream, 5, 15, [&]() {
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K,
                    p_alpha,
                    dB, Atype, K,
                    dA, Atype, K,
                    p_beta,
                    dC, Ctype, N,
                    comp, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            });
            cudaFree(dA); cudaFree(dB); cudaFree(dC);
            double ops = 2.0 * (double)M * (double)N * (double)K;
            return ops / (ms * 1e9); // TFLOPS / TOPS
        };

        g.fp16_gemm_tflops = bench_gemm(4096, 4096, 4096, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F);
        g.bf16_gemm_tflops = bench_gemm(4096, 4096, 4096, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F);
        g.int8_gemm_tops   = bench_gemm(4096, 4096, 4096, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I);

        // Muse Glimmer 1.5 FFN prefill shape: M=512, N=19968, K=6656
        g.glimmer_ffn_fp16_tflops = bench_gemm(512, 19968, 6656, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F);
        g.glimmer_ffn_int8_tops   = bench_gemm(512, 19968, 6656, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I);

        cublasDestroy(cublas);
    }

    // 5. Quantized GEMV Benchmark (Muse Glimmer FFN gate/up shape: N=19968, K=6656, M=1)
    {
        const int N = 19968;
        const int K = 6656;
        const int K_blocks = K / 256; // 26
        const size_t n_blocks_total = (size_t)N * K_blocks;

        BlockQ4KRaw* d_w_q4k = nullptr;
        BlockQ4G256Packed* d_w_g256 = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        CUDA_CHECK_EXIT(cudaMalloc(&d_w_q4k, n_blocks_total * sizeof(BlockQ4KRaw)));
        CUDA_CHECK_EXIT(cudaMalloc(&d_w_g256, n_blocks_total * sizeof(BlockQ4G256Packed)));
        CUDA_CHECK_EXIT(cudaMalloc(&d_x, K * sizeof(float)));
        CUDA_CHECK_EXIT(cudaMalloc(&d_y, N * sizeof(float)));
        CUDA_CHECK_EXIT(cudaMemsetAsync(d_w_q4k, 0x33, n_blocks_total * sizeof(BlockQ4KRaw), stream));
        CUDA_CHECK_EXIT(cudaMemsetAsync(d_w_g256, 0x33, n_blocks_total * sizeof(BlockQ4G256Packed), stream));
        CUDA_CHECK_EXIT(cudaMemsetAsync(d_x, 0x3C, K * sizeof(float), stream));

        const int warps_per_block = 4;
        const int threads = warps_per_block * 32;
        const int blocks = (N + warps_per_block - 1) / warps_per_block;

        double q4k_ms = bench_cuda_event_ms(stream, 10, 30, [&]() {
            k_gemv_q4k_bench<<<blocks, threads, 0, stream>>>(d_w_q4k, d_x, d_y, N, K_blocks);
        });
        g.q4k_gemv_us = q4k_ms * 1000.0;
        g.q4k_gemv_gbps = (double)(n_blocks_total * sizeof(BlockQ4KRaw)) / (q4k_ms * 1e6);

        double g256_ms = bench_cuda_event_ms(stream, 10, 30, [&]() {
            k_gemv_q4g256_bench<<<blocks, threads, 0, stream>>>(d_w_g256, d_x, d_y, N, K_blocks);
        });
        g.q4g256_gemv_us = g256_ms * 1000.0;
        g.q4g256_gemv_gbps = (double)(n_blocks_total * sizeof(BlockQ4G256Packed)) / (g256_ms * 1e6);

        cudaFree(d_w_q4k);
        cudaFree(d_w_g256);
        cudaFree(d_x);
        cudaFree(d_y);
    }

    cudaStreamDestroy(stream);
    return g;
}

PeerLinkProfile probe_peer_link(int src, int dst) {
    PeerLinkProfile p;
    p.src = src;
    p.dst = dst;

    int can_peer = 0;
    cudaDeviceCanAccessPeer(&can_peer, src, dst);
    p.can_access_peer = (can_peer != 0);

    if (p.can_access_peer) {
        cudaSetDevice(src);
        cudaError_t err = cudaDeviceEnablePeerAccess(dst, 0);
        if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled) {
            p.p2p_enabled = true;
            cudaGetLastError();
        }
    }

    std::vector<size_t> sizes = { 16ULL*1024, 32ULL*1024, 256ULL*1024, 1024ULL*1024, 16ULL*1024*1024, 64ULL*1024*1024 };
    size_t max_sz = sizes.back();

    void *d_src = nullptr, *d_dst = nullptr, *h_stage = nullptr;
    cudaStream_t s_src = nullptr, s_dst = nullptr;
    cudaEvent_t ev_xfer = nullptr;

    cudaSetDevice(src);
    CUDA_CHECK_EXIT(cudaMalloc(&d_src, max_sz));
    CUDA_CHECK_EXIT(cudaStreamCreate(&s_src));
    CUDA_CHECK_EXIT(cudaEventCreate(&ev_xfer));
    CUDA_CHECK_EXIT(cudaMemsetAsync(d_src, 0x55, max_sz, s_src));

    cudaSetDevice(dst);
    CUDA_CHECK_EXIT(cudaMalloc(&d_dst, max_sz));
    CUDA_CHECK_EXIT(cudaStreamCreate(&s_dst));
    CUDA_CHECK_EXIT(cudaHostAlloc(&h_stage, max_sz, cudaHostAllocDefault));

    cudaSetDevice(src);
    cudaStreamSynchronize(s_src);

    for (size_t sz : sizes) {
        int iters = (sz <= 1024ULL*1024) ? 30 : 10;

        // Path A: cudaMemcpyPeerAsync (runtime handles P2P or internal staging)
        std::vector<double> peer_ms;
        for (int i = 0; i < 3; ++i) {
            cudaMemcpyPeerAsync(d_dst, dst, d_src, src, sz, s_src);
        }
        cudaStreamSynchronize(s_src);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            cudaMemcpyPeerAsync(d_dst, dst, d_src, src, sz, s_src);
            cudaStreamSynchronize(s_src);
            auto t1 = std::chrono::high_resolution_clock::now();
            peer_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        double med_peer = median(peer_ms);
        p.direct_or_default.push_back({sz, (double)sz / (med_peer * 1e6), med_peer * 1000.0});

        // Path B: Explicit Pinned Host Staging (src -> pinned -> dst via event handoff)
        std::vector<double> stage_ms;
        auto run_staged = [&]() {
            cudaSetDevice(src);
            cudaMemcpyAsync(h_stage, d_src, sz, cudaMemcpyDeviceToHost, s_src);
            cudaEventRecord(ev_xfer, s_src);
            cudaSetDevice(dst);
            cudaStreamWaitEvent(s_dst, ev_xfer, 0);
            cudaMemcpyAsync(d_dst, h_stage, sz, cudaMemcpyHostToDevice, s_dst);
            cudaStreamSynchronize(s_dst);
        };
        for (int i = 0; i < 3; ++i) run_staged();
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            run_staged();
            auto t1 = std::chrono::high_resolution_clock::now();
            stage_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        double med_stage = median(stage_ms);
        p.pinned_staged.push_back({sz, (double)sz / (med_stage * 1e6), med_stage * 1000.0});
    }

    // Decide transport based on 256KB activation latency & 16MB throughput
    double peer_lat = p.direct_or_default[1].latency_us;
    double stage_lat = p.pinned_staged[1].latency_us;
    if (p.p2p_enabled && peer_lat <= stage_lat) {
        p.recommended_transport = "peer_direct";
    } else if (stage_lat < peer_lat) {
        p.recommended_transport = "pinned_host_staged";
    } else {
        p.recommended_transport = "cuda_memcpy_peer_default";
    }

    cudaFreeHost(h_stage);
    cudaSetDevice(dst);
    cudaFree(d_dst);
    cudaStreamDestroy(s_dst);
    cudaSetDevice(src);
    cudaEventDestroy(ev_xfer);
    cudaFree(d_src);
    cudaStreamDestroy(s_src);
    return p;
}

void write_transfer_array(std::ostringstream& o, const std::vector<TransferPoint>& pts, const std::string& indent) {
    o << "[\n";
    for (size_t i = 0; i < pts.size(); ++i) {
        o << indent << "  {\"bytes\": " << pts[i].bytes
          << ", \"gbps\": " << std::fixed << std::setprecision(3) << pts[i].gbps
          << ", \"latency_us\": " << std::setprecision(2) << pts[i].latency_us << "}"
          << (i + 1 < pts.size() ? "," : "") << "\n";
    }
    o << indent << "]";
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "profiles/hardware_profile.json";
    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--output") == 0 || std::strcmp(argv[i], "-o") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    int driver_ver = 0, runtime_ver = 0, dev_count = 0;
    cudaDriverGetVersion(&driver_ver);
    cudaRuntimeGetVersion(&runtime_ver);
    CUDA_CHECK_EXIT(cudaGetDeviceCount(&dev_count));

    std::printf("[nine-probe] Probing CPU, RAM, DXGI/WDDM, and %d CUDA GPU(s)...\n", dev_count);
    CpuProfile cpu = probe_cpu();
    auto dxgi = probe_dxgi();

    std::vector<GpuProfile> gpus;
    for (int d = 0; d < dev_count; ++d) {
        std::printf("[nine-probe] Profiling GPU %d...\n", d);
        gpus.push_back(probe_gpu(d, dxgi));
    }

    std::vector<PeerLinkProfile> links;
    for (int a = 0; a < dev_count; ++a) {
        for (int b = 0; b < dev_count; ++b) {
            if (a != b) {
                std::printf("[nine-probe] Profiling Link GPU %d -> GPU %d...\n", a, b);
                links.push_back(probe_peer_link(a, b));
            }
        }
    }

    std::ostringstream o;
    o << "{\n";
    o << "  \"schema_version\": \"nine_hw_profile_v1\",\n";
    o << "  \"timestamp\": \"" << iso_timestamp() << "\",\n";
    o << "  \"build_cuda_archs\": \"86;89\",\n";
    o << "  \"cuda_driver_version\": " << driver_ver << ",\n";
    o << "  \"cuda_runtime_version\": " << runtime_ver << ",\n";
    o << "  \"cpu\": {\n";
    o << "    \"brand\": \"" << json_escape(cpu.brand) << "\",\n";
    o << "    \"logical_cores\": " << cpu.logical_cores << ",\n";
    o << "    \"p_core_count\": " << cpu.p_core_ids.size() << ",\n";
    o << "    \"e_core_count\": " << cpu.e_core_ids.size() << ",\n";
    o << "    \"p_core_ids\": [";
    for (size_t i = 0; i < cpu.p_core_ids.size(); ++i) o << cpu.p_core_ids[i] << (i + 1 < cpu.p_core_ids.size() ? ", " : "");
    o << "],\n";
    o << "    \"e_core_ids\": [";
    for (size_t i = 0; i < cpu.e_core_ids.size(); ++i) o << cpu.e_core_ids[i] << (i + 1 < cpu.e_core_ids.size() ? ", " : "");
    o << "],\n";
    o << "    \"p_core_mask_hex\": \"0x" << std::hex << cpu.p_core_mask << std::dec << "\",\n";
    o << "    \"numa_nodes\": " << cpu.numa_nodes << ",\n";
    o << "    \"total_ram_gib\": " << std::fixed << std::setprecision(3) << ((double)cpu.total_ram_bytes / (1024.0*1024*1024)) << ",\n";
    o << "    \"free_ram_gib\": " << ((double)cpu.free_ram_bytes / (1024.0*1024*1024)) << ",\n";
    o << "    \"isa\": {\"avx2\": " << (cpu.avx2 ? "true" : "false")
      << ", \"fma\": " << (cpu.fma ? "true" : "false")
      << ", \"f16c\": " << (cpu.f16c ? "true" : "false")
      << ", \"avx_vnni\": " << (cpu.avx_vnni ? "true" : "false")
      << ", \"bmi2\": " << (cpu.bmi2 ? "true" : "false")
      << ", \"avx512f\": " << (cpu.avx512f ? "true" : "false") << "},\n";
    o << "    \"mem_bw_all_cores_gbps\": " << std::setprecision(2) << cpu.mem_bw_all_cores_gbps << ",\n";
    o << "    \"mem_bw_p_cores_gbps\": " << cpu.mem_bw_p_cores_gbps << "\n";
    o << "  },\n";

    o << "  \"gpus\": [\n";
    for (size_t i = 0; i < gpus.size(); ++i) {
        const auto& g = gpus[i];
        o << "    {\n";
        o << "      \"index\": " << g.index << ",\n";
        o << "      \"name\": \"" << json_escape(g.name) << "\",\n";
        o << "      \"uuid\": \"" << g.uuid << "\",\n";
        o << "      \"compute_capability\": \"" << g.cc_major << "." << g.cc_minor << "\",\n";
        o << "      \"sm_count\": " << g.sm_count << ",\n";
        o << "      \"l2_cache_mib\": " << std::setprecision(2) << ((double)g.l2_cache_bytes / (1024.0*1024)) << ",\n";
        o << "      \"shared_mem_per_block_kib\": " << ((double)g.shared_mem_per_block / 1024.0) << ",\n";
        o << "      \"shared_mem_per_sm_kib\": " << ((double)g.shared_mem_per_sm / 1024.0) << ",\n";
        o << "      \"pci_bus_id\": \"" << g.pci_domain << ":" << g.pci_bus << ":" << g.pci_device << "\",\n";
        o << "      \"mem_bus_width_bits\": " << g.mem_bus_width_bits << ",\n";
        o << "      \"vram_total_mib\": " << (g.vram_total_bytes / (1024ULL*1024)) << ",\n";
        o << "      \"vram_free_mib\": " << (g.vram_free_bytes / (1024ULL*1024)) << ",\n";
        o << "      \"wddm_shared_sysmem_mib\": " << (g.wddm_shared_sysmem_bytes / (1024ULL*1024)) << ",\n";
        o << "      \"tensor_cores\": {\"fp16\": " << (g.tc_fp16 ? "true" : "false")
          << ", \"bf16\": " << (g.tc_bf16 ? "true" : "false")
          << ", \"tf32\": " << (g.tc_tf32 ? "true" : "false")
          << ", \"int8\": " << (g.tc_int8 ? "true" : "false")
          << ", \"fp8\": " << (g.tc_fp8 ? "true" : "false") << "},\n";
        o << "      \"bandwidth\": {\n";
        o << "        \"theoretical_gbps\": " << std::setprecision(2) << g.theoretical_bw_gbps << ",\n";
        o << "        \"d2d_copy_gbps\": " << g.measured_d2d_copy_gbps << ",\n";
        o << "        \"stream_kernel_gbps\": " << g.measured_kernel_bw_gbps << ",\n";
        o << "        \"h2d_pageable_64mb_gbps\": " << g.h2d_pageable_64mb_gbps << ",\n";
        o << "        \"d2h_pageable_64mb_gbps\": " << g.d2h_pageable_64mb_gbps << ",\n";
        o << "        \"h2d_pinned\": "; write_transfer_array(o, g.h2d_pinned, "        "); o << ",\n";
        o << "        \"d2h_pinned\": "; write_transfer_array(o, g.d2h_pinned, "        "); o << "\n";
        o << "      },\n";
        o << "      \"latency\": {\n";
        o << "        \"kernel_launch_us\": " << std::setprecision(3) << g.kernel_launch_us << ",\n";
        o << "        \"cuda_graph_launch_us\": " << g.graph_launch_us << ",\n";
        o << "        \"cuda_graph_speedup\": " << std::setprecision(2) << g.graph_speedup << ",\n";
        o << "        \"cpu_gpu_sync_us\": " << std::setprecision(3) << g.sync_overhead_us << "\n";
        o << "      },\n";
        o << "      \"compute\": {\n";
        o << "        \"fp16_gemm_4096_tflops\": " << std::setprecision(2) << g.fp16_gemm_tflops << ",\n";
        o << "        \"bf16_gemm_4096_tflops\": " << g.bf16_gemm_tflops << ",\n";
        o << "        \"int8_gemm_4096_tops\": " << g.int8_gemm_tops << ",\n";
        o << "        \"glimmer_ffn_fp16_tflops\": " << g.glimmer_ffn_fp16_tflops << ",\n";
        o << "        \"glimmer_ffn_int8_tops\": " << g.glimmer_ffn_int8_tops << ",\n";
        o << "        \"glimmer_ffn_q4k_gemv_gbps\": " << g.q4k_gemv_gbps << ",\n";
        o << "        \"glimmer_ffn_q4k_gemv_us\": " << g.q4k_gemv_us << ",\n";
        o << "        \"glimmer_ffn_q4g256_gemv_gbps\": " << g.q4g256_gemv_gbps << ",\n";
        o << "        \"glimmer_ffn_q4g256_gemv_us\": " << g.q4g256_gemv_us << "\n";
        o << "      }\n";
        o << "    }" << (i + 1 < gpus.size() ? "," : "") << "\n";
    }
    o << "  ],\n";

    o << "  \"peer_links\": [\n";
    for (size_t i = 0; i < links.size(); ++i) {
        const auto& l = links[i];
        o << "    {\n";
        o << "      \"src\": " << l.src << ", \"dst\": " << l.dst << ",\n";
        o << "      \"can_access_peer\": " << (l.can_access_peer ? "true" : "false") << ",\n";
        o << "      \"p2p_enabled\": " << (l.p2p_enabled ? "true" : "false") << ",\n";
        o << "      \"recommended_transport\": \"" << l.recommended_transport << "\",\n";
        o << "      \"cuda_memcpy_peer\": "; write_transfer_array(o, l.direct_or_default, "      "); o << ",\n";
        o << "      \"pinned_host_staged\": "; write_transfer_array(o, l.pinned_staged, "      "); o << "\n";
        o << "    }" << (i + 1 < links.size() ? "," : "") << "\n";
    }
    o << "  ]\n";
    o << "}\n";

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::fprintf(stderr, "[nine-probe] Failed to write %s\n", out_path.c_str());
        return 1;
    }
    ofs << o.str();
    ofs.close();

    std::printf("\n=== NINE-Core Hardware Profile Summary ===\n");
    std::printf("CPU : %s (%zu P-Cores [mask=0x%llx], %zu E-Cores) | RAM BW: %.1f GB/s (all) / %.1f GB/s (P-cores)\n",
        cpu.brand.c_str(), cpu.p_core_ids.size(), (unsigned long long)cpu.p_core_mask,
        cpu.e_core_ids.size(), cpu.mem_bw_all_cores_gbps, cpu.mem_bw_p_cores_gbps);
    for (const auto& g : gpus) {
        std::printf("GPU%d: %s (sm_%d%d, %d SMs) | VRAM %llu/%llu MiB free | BW %.1f GB/s (theo %.1f) | FP16 %.1f TF | INT8 %.1f TOPS | Q4_K %.1f GB/s (%.0f us) | Q4_G256 %.1f GB/s (%.0f us) | Graph %.2fx\n",
            g.index, g.name.c_str(), g.cc_major, g.cc_minor, g.sm_count,
            (unsigned long long)(g.vram_free_bytes >> 20), (unsigned long long)(g.vram_total_bytes >> 20),
            g.measured_kernel_bw_gbps, g.theoretical_bw_gbps,
            g.fp16_gemm_tflops, g.int8_gemm_tops,
            g.q4k_gemv_gbps, g.q4k_gemv_us,
            g.q4g256_gemv_gbps, g.q4g256_gemv_us,
            g.graph_speedup);
    }
    for (const auto& l : links) {
        std::printf("Link %d->%d: P2P=%s | 32KB peer=%.1f us vs staged=%.1f us | 64MB peer=%.2f GB/s vs staged=%.2f GB/s | rec=%s\n",
            l.src, l.dst, l.can_access_peer ? "YES" : "NO",
            l.direct_or_default[1].latency_us, l.pinned_staged[1].latency_us,
            l.direct_or_default.back().gbps, l.pinned_staged.back().gbps,
            l.recommended_transport.c_str());
    }
    std::printf("Saved: %s\n", out_path.c_str());
    return 0;
}
