#pragma once

#include "ggml.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

struct nine_g256_entry {
    size_t n_blocks;
    size_t dm_offset_bytes;
    size_t total_bytes;
    int    device;
};

// Runtime toggle: NINE_CORE_G256=1 enables lossless SoA Q4_G256 repacking & custom SM86/SM89 kernels.
bool nine_g256_enabled();

// Registry operations (thread-safe host-side map)
bool nine_g256_lookup(const void * dev_ptr, nine_g256_entry & out);
bool nine_g256_has(const void * dev_ptr);
bool nine_g256_contains_ptr(const void * dev_ptr);
void nine_g256_unregister_ptr(const void * dev_ptr);
void nine_g256_unregister_range(const void * base_ptr, size_t size_bytes);

// Check uniform-subblock Q4_K and repack in-place during upload.
// Returns true if tensor was repacked and uploaded; false if caller should perform normal upload.
bool nine_g256_try_upload_q4k(
    int device,
    const ggml_tensor * tensor,
    const void * host_data,
    size_t offset,
    size_t size,
    cudaStream_t stream);

bool nine_g256_try_upload_q4k_2d(
    int device,
    const ggml_tensor * tensor,
    const void * host_data,
    size_t offset,
    size_t size,
    size_t n_copies,
    size_t stride_tensor,
    size_t stride_data,
    cudaStream_t stream);

// Custom SM86/SM89 SoA Q4_G256 MMVQ kernel launcher (M = 1..16)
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
    cudaStream_t stream);

// Custom SM86/SM89 Fused Gate + Up + SwiGLU SoA Q4_G256 kernel launcher (M = 1..16)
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
    cudaStream_t stream);

// Fast zero-scale-unpack SoA Q4_G256 dequantizer for cuBLAS Prefill GEMM
void nine_g256_dequant_f32(const void * w_base, size_t dm_offset_bytes, float * dst, int64_t k_elems, cudaStream_t stream);
void nine_g256_dequant_f16(const void * w_base, size_t dm_offset_bytes, half * dst, int64_t k_elems, cudaStream_t stream);
void nine_g256_dequant_bf16(const void * w_base, size_t dm_offset_bytes, nv_bfloat16 * dst, int64_t k_elems, cudaStream_t stream);
