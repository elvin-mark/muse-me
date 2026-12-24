#pragma once

#include "muse_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// Dedicated non-blocking stream so CUDA Graphs can capture and replay cleanly.
static cudaStream_t g_stream = nullptr;

// 40-byte 8-byte-aligned Q8_1 activation block (32 elements).
// Full FP32 `d` and `s = d * sum(qs)` avoid f16 underflow/overflow and keep `qs` 8-byte aligned.
struct alignas(8) BlockQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

static_assert(sizeof(BlockQ8_1) == MUSE_Q8_1_BLOCK_BYTES, "BlockQ8_1 size mismatch");

// Maximum shared memory budget for caching `BlockQ8_1` activations per threadblock.
// Fits comfortably inside the universal 48 KB shared memory limit on all CUDA GPUs.
constexpr size_t MAX_SMEM_Q8_1_BYTES = 32768;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_all(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_all_i32(int val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Alignment-safe 32-bit load from a 2-byte-aligned pointer (for 18B/34B GGML blocks).
__device__ __forceinline__ uint32_t load_u32_align2(const uint8_t *p) {
    uint16_t lo = __ldg(reinterpret_cast<const uint16_t *>(p));
    uint16_t hi = __ldg(reinterpret_cast<const uint16_t *>(p + 2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Warp-level quantization of 32 `float` values (`v`, one per lane) into `BlockQ8_1`.
__device__ __forceinline__ void warp_quantize_q8_1(float v, BlockQ8_1 *dst, int lane) {
    float amax = warp_reduce_max_all(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int sum_q = warp_reduce_sum_all_i32(q);
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->d = d;
        dst->s = d * static_cast<float>(sum_q);
    }
}

