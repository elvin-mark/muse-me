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

// ============================================================================
// Fast __dp4a 2-Row-Per-Warp Quantized Decode GEMV (`BlockQ8_1` in __shared__)
// ============================================================================

template <uint32_t DTYPE>
struct RowDotQ8_1Pair {
    __device__ __forceinline__ static void compute(
        float &acc0,
        float &acc1,
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row0,
        bool has_row1,
        int k,
        int lane
    );
};

// --- GGML Q4_K (144B / 256 elems, 16B aligned): 16 lanes/super-block, uint4 hdr + uint2 qs + 4x __dp4a ---
template <>
struct RowDotQ8_1Pair<MUSE_DTYPE_GGML_Q4_K> {
    __device__ __forceinline__ static float eval_block(
        const uint8_t *__restrict__ blk,
        int sub_lane,
        int chunk,
        int shift,
        bool add_min,
        int2 xlo,
        int2 xhi,
        float xd0,
        float xd1,
        float xs0,
        float xs1
    ) {
        uint4 hdr = __ldg(reinterpret_cast<const uint4 *>(blk));
        uint2 q8 = __ldg(reinterpret_cast<const uint2 *>(blk + 16 + sub_lane * 8));

        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&hdr.x);
        float2 dm = __half22float2(dm_h2);
        float d = dm.x;
        float dmin = dm.y;

        uint32_t s0, s1, m0, m1;
        if (chunk < 2) {
            s0 = (hdr.y >> shift) & 63u;
            s1 = (hdr.y >> (shift + 8)) & 63u;
            m0 = (hdr.z >> shift) & 63u;
            m1 = (hdr.z >> (shift + 8)) & 63u;
        } else {
            s0 = ((hdr.w >> shift) & 15u) | ((hdr.y >> (shift + 2)) & 0x30u);
            m0 = ((hdr.w >> (shift + 4)) & 15u) | ((hdr.z >> (shift + 2)) & 0x30u);
            s1 = ((hdr.w >> (shift + 8)) & 15u) | ((hdr.y >> (shift + 10)) & 0x30u);
            m1 = ((hdr.w >> (shift + 12)) & 15u) | ((hdr.z >> (shift + 10)) & 0x30u);
        }

        int dot_lo = __dp4a(static_cast<int>(q8.x & 0x0F0F0F0Fu), xlo.x, 0);
        dot_lo = __dp4a(static_cast<int>(q8.y & 0x0F0F0F0Fu), xlo.y, dot_lo);
        int dot_hi = __dp4a(static_cast<int>((q8.x >> 4) & 0x0F0F0F0Fu), xhi.x, 0);
        dot_hi = __dp4a(static_cast<int>((q8.y >> 4) & 0x0F0F0F0Fu), xhi.y, dot_hi);

        float res = fmaf(
            d * static_cast<float>(s0) * xd0,
            static_cast<float>(dot_lo),
            (d * static_cast<float>(s1) * xd1) * static_cast<float>(dot_hi)
        );
        if (add_min) {
            res = fmaf(-dmin, fmaf(static_cast<float>(m0), xs0, static_cast<float>(m1) * xs1), res);
        }
        return res;
    }

    __device__ __forceinline__ static void compute(
        float &acc0,
        float &acc1,
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row0,
        bool has_row1,
        int k,
        int lane
    ) {
        int nb = k >> 8;
        size_t row_bytes = static_cast<size_t>(nb) * 144;
        const uint8_t *__restrict__ w0 = reinterpret_cast<const uint8_t *>(w) + row0 * row_bytes;
        const uint8_t *__restrict__ w1 = w0 + row_bytes;

        int sb_off = lane >> 4;   // 0..1 (2 super-blocks per warp iteration)
        int sub_lane = lane & 15; // 0..15 (16 lanes per super-block, 8B = 16 weights/lane)
        int chunk = sub_lane >> 2;
        int off = (sub_lane & 3) * 8;
        int shift = (chunk & 1) * 16;
        bool add_min = ((sub_lane & 3) == 0);

        for (int b = sb_off; b < nb; b += 2) {
            const BlockQ8_1 &xb0 = x_q8[b * 8 + 2 * chunk];
            const BlockQ8_1 &xb1 = x_q8[b * 8 + 2 * chunk + 1];
            int2 xlo = *reinterpret_cast<const int2 *>(xb0.qs + off);
            int2 xhi = *reinterpret_cast<const int2 *>(xb1.qs + off);
            float xd0 = xb0.d, xd1 = xb1.d;
            float xs0 = xb0.s, xs1 = xb1.s;

            size_t boff = static_cast<size_t>(b) * 144;
            acc0 += eval_block(w0 + boff, sub_lane, chunk, shift, add_min, xlo, xhi, xd0, xd1, xs0, xs1);
            if (has_row1) {
                acc1 += eval_block(w1 + boff, sub_lane, chunk, shift, add_min, xlo, xhi, xd0, xd1, xs0, xs1);
            }
        }
    }
};

// --- GGML Q4_0 (18B / 32 elems, split-half, 2B aligned): 4 lanes/block -> 8 blocks/warp ---
template <>
struct RowDotQ8_1Pair<MUSE_DTYPE_GGML_Q4_0> {
    __device__ __forceinline__ static float eval_block(
        const uint8_t *__restrict__ blk,
        int sub,
        int xlo,
        int xhi,
        float xd,
        float xs
    ) {
        float scale = __half2float(__ldg(reinterpret_cast<const __half *>(blk)));
        uint32_t q4 = load_u32_align2(blk + 2 + sub * 4);
        int dot = __dp4a(static_cast<int>(q4 & 0x0F0F0F0Fu), xlo, 0);
        dot = __dp4a(static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu), xhi, dot);
        float val = xd * static_cast<float>(dot);
        if (sub == 0) val = fmaf(-8.0f, xs, val);
        return scale * val;
    }

    __device__ __forceinline__ static void compute(
        float &acc0,
        float &acc1,
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row0,
        bool has_row1,
        int k,
        int lane
    ) {
        int nb = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 18;
        const uint8_t *__restrict__ w0 = reinterpret_cast<const uint8_t *>(w) + row0 * row_bytes;
        const uint8_t *__restrict__ w1 = w0 + row_bytes;

        int b_off = lane >> 2; // 0..7
        int sub = lane & 3;    // 0..3 (4 bytes = 4 lo + 4 hi nibbles)

        for (int b = b_off; b < nb; b += 8) {
            const BlockQ8_1 &xb = x_q8[b];
            int xlo = *reinterpret_cast<const int *>(xb.qs + sub * 4);
            int xhi = *reinterpret_cast<const int *>(xb.qs + 16 + sub * 4);
            float xd = xb.d;
            float xs = xb.s;
            size_t boff = static_cast<size_t>(b) * 18;
            acc0 += eval_block(w0 + boff, sub, xlo, xhi, xd, xs);
            if (has_row1) {
                acc1 += eval_block(w1 + boff, sub, xlo, xhi, xd, xs);
            }
        }
    }
};

// --- Internal Q4_0 (20B / 32 elems, interleaved, 4B aligned): 4 lanes/block -> 8 blocks/warp ---
template <>
struct RowDotQ8_1Pair<MUSE_DTYPE_Q4_0> {
    __device__ __forceinline__ static float eval_block(
        const uint8_t *__restrict__ blk,
        int sub,
        int2 xv,
        float xd,
        float xs
    ) {
        float scale = __ldg(reinterpret_cast<const float *>(blk));
        uint32_t q4 = __ldg(reinterpret_cast<const uint32_t *>(blk + 4 + sub * 4));
        int w_a = static_cast<int>(
            (q4 & 0x0Fu)
            | (((q4 >> 4) & 0x0Fu) << 8)
            | (((q4 >> 8) & 0x0Fu) << 16)
            | (((q4 >> 12) & 0x0Fu) << 24)
        );
        int w_b = static_cast<int>(
            ((q4 >> 16) & 0x0Fu)
            | (((q4 >> 20) & 0x0Fu) << 8)
            | (((q4 >> 24) & 0x0Fu) << 16)
            | (((q4 >> 28) & 0x0Fu) << 24)
        );
        int dot = __dp4a(w_a, xv.x, 0);
        dot = __dp4a(w_b, xv.y, dot);
        float val = xd * static_cast<float>(dot);
        if (sub == 0) val = fmaf(-8.0f, xs, val);
        return scale * val;
    }

    __device__ __forceinline__ static void compute(
        float &acc0,
        float &acc1,
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row0,
        bool has_row1,
        int k,
        int lane
    ) {
        int nb = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 20;
        const uint8_t *__restrict__ w0 = reinterpret_cast<const uint8_t *>(w) + row0 * row_bytes;
        const uint8_t *__restrict__ w1 = w0 + row_bytes;

        int b_off = lane >> 2;
        int sub = lane & 3;

        for (int b = b_off; b < nb; b += 8) {
            const BlockQ8_1 &xb = x_q8[b];
            int2 xv = *reinterpret_cast<const int2 *>(xb.qs + sub * 8);
            float xd = xb.d;
            float xs = xb.s;
            size_t boff = static_cast<size_t>(b) * 20;
            acc0 += eval_block(w0 + boff, sub, xv, xd, xs);
            if (has_row1) {
                acc1 += eval_block(w1 + boff, sub, xv, xd, xs);
            }
        }
    }
};

// --- GGML Q8_0 (34B / 32 elems, 2B aligned): 4 lanes/block -> 8 blocks/warp ---
template <>
struct RowDotQ8_1Pair<MUSE_DTYPE_GGML_Q8_0> {
    __device__ __forceinline__ static float eval_block(
        const uint8_t *__restrict__ blk,
        int sub,
        int2 xv,
        float xd
    ) {
        float scale = __half2float(__ldg(reinterpret_cast<const __half *>(blk)));
        int w_a = static_cast<int>(load_u32_align2(blk + 2 + sub * 8));
        int w_b = static_cast<int>(load_u32_align2(blk + 6 + sub * 8));
        int dot = __dp4a(w_a, xv.x, 0);
        dot = __dp4a(w_b, xv.y, dot);
        return (scale * xd) * static_cast<float>(dot);
    }

    __device__ __forceinline__ static void compute(
        float &acc0,
        float &acc1,
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row0,
        bool has_row1,
        int k,
        int lane
    ) {
        int nb = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 34;
        const uint8_t *__restrict__ w0 = reinterpret_cast<const uint8_t *>(w) + row0 * row_bytes;
        const uint8_t *__restrict__ w1 = w0 + row_bytes;

        int b_off = lane >> 2;
        int sub = lane & 3;

        for (int b = b_off; b < nb; b += 8) {
            const BlockQ8_1 &xb = x_q8[b];
            int2 xv = *reinterpret_cast<const int2 *>(xb.qs + sub * 8);
            float xd = xb.d;
            size_t boff = static_cast<size_t>(b) * 34;
            acc0 += eval_block(w0 + boff, sub, xv, xd);
            if (has_row1) {
                acc1 += eval_block(w1 + boff, sub, xv, xd);
            }
        }
    }
};

// --- Internal Q8_0 (36B / 32 elems, 4B aligned): 4 lanes/block -> 8 blocks/warp ---
template <>
struct RowDotQ8_1Pair<MUSE_DTYPE_Q8_0> {
    __device__ __forceinline__ static float eval_block(
        const uint8_t *__restrict__ blk,
        int sub,
        int2 xv,
        float xd
    ) {
        float scale = __ldg(reinterpret_cast<const float *>(blk));
        int w_a = static_cast<int>(__ldg(reinterpret_cast<const uint32_t *>(blk + 4 + sub * 8)));
        int w_b = static_cast<int>(__ldg(reinterpret_cast<const uint32_t *>(blk + 8 + sub * 8)));
        int dot = __dp4a(w_a, xv.x, 0);
        dot = __dp4a(w_b, xv.y, dot);
        return (scale * xd) * static_cast<float>(dot);
    }

    __device__ __forceinline__ static void compute(
        float &acc0,
        float &acc1,
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row0,
        bool has_row1,
        int k,
        int lane
    ) {
        int nb = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 36;
        const uint8_t *__restrict__ w0 = reinterpret_cast<const uint8_t *>(w) + row0 * row_bytes;
        const uint8_t *__restrict__ w1 = w0 + row_bytes;

        int b_off = lane >> 2;
        int sub = lane & 3;

        for (int b = b_off; b < nb; b += 8) {
            const BlockQ8_1 &xb = x_q8[b];
            int2 xv = *reinterpret_cast<const int2 *>(xb.qs + sub * 8);
            float xd = xb.d;
            size_t boff = static_cast<size_t>(b) * 36;
            acc0 += eval_block(w0 + boff, sub, xv, xd);
            if (has_row1) {
                acc1 += eval_block(w1 + boff, sub, xv, xd);
            }
        }
    }
};

// Cooperative 64-bit load of `BlockQ8_1[nb]` into `__shared__` memory.
__device__ __forceinline__ const BlockQ8_1 *load_x_q8_shared(
    const BlockQ8_1 *__restrict__ d_x_q8,
    BlockQ8_1 *__restrict__ smem_x,
    int nb_q8,
    bool use_smem
) {
    if (!use_smem) return d_x_q8;
    int tid = threadIdx.y * 32 + threadIdx.x;
    int n_threads = blockDim.y * 32;
    int n_u64 = (nb_q8 * static_cast<int>(sizeof(BlockQ8_1))) >> 3;
    const uint64_t *__restrict__ src = reinterpret_cast<const uint64_t *>(d_x_q8);
    uint64_t *__restrict__ dst = reinterpret_cast<uint64_t *>(smem_x);
    for (int i = tid; i < n_u64; i += n_threads) {
        dst[i] = src[i];
    }
    __syncthreads();
    return smem_x;
}

// Single-output 2-row-per-warp __dp4a GEMV (16 rows/block, 8 warps/block).
template <uint32_t DTYPE>
__global__ void kernel_gemv_q8_1(
    float *__restrict__ out,
    const BlockQ8_1 *__restrict__ d_x_q8,
    const void *__restrict__ w,
    int n,
    int k,
    bool use_smem
) {
    extern __shared__ BlockQ8_1 smem_x[];
    const BlockQ8_1 *__restrict__ xptr = load_x_q8_shared(d_x_q8, smem_x, k >> 5, use_smem);

    int row0 = (blockIdx.x * static_cast<int>(blockDim.y) + threadIdx.y) * 2;
    if (row0 >= n) return;
    bool has_row1 = (row0 + 1 < n);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    RowDotQ8_1Pair<DTYPE>::compute(acc0, acc1, xptr, w, static_cast<size_t>(row0), has_row1, k, threadIdx.x);

    acc0 = warp_reduce_sum(acc0);
    if (has_row1) acc1 = warp_reduce_sum(acc1);
    if (threadIdx.x == 0) {
        out[row0] = acc0;
        if (has_row1) out[row0 + 1] = acc1;
    }
}

// Fused 2-output __dp4a GEMV (e.g. MLP gate + up) partitioned cleanly by threadblock.
template <uint32_t DTYPE>
__global__ void kernel_gemv_pair_q8_1(
    float *__restrict__ out0,
    float *__restrict__ out1,
    const BlockQ8_1 *__restrict__ d_x_q8,
    const void *__restrict__ w0,
    const void *__restrict__ w1,
    int n0,
    int n1,
    int blocks0,
    int k,
    bool use_smem
) {
    extern __shared__ BlockQ8_1 smem_x[];
    const BlockQ8_1 *__restrict__ xptr = load_x_q8_shared(d_x_q8, smem_x, k >> 5, use_smem);

    float *out;
    const void *w;
    int n;
    int local_blk;
    if (blockIdx.x < blocks0) {
        out = out0;
        w = w0;
        n = n0;
        local_blk = blockIdx.x;
    } else {
        out = out1;
        w = w1;
        n = n1;
        local_blk = blockIdx.x - blocks0;
    }

    int row0 = (local_blk * static_cast<int>(blockDim.y) + threadIdx.y) * 2;
    if (row0 >= n) return;
    bool has_row1 = (row0 + 1 < n);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    RowDotQ8_1Pair<DTYPE>::compute(acc0, acc1, xptr, w, static_cast<size_t>(row0), has_row1, k, threadIdx.x);

    acc0 = warp_reduce_sum(acc0);
    if (has_row1) acc1 = warp_reduce_sum(acc1);
    if (threadIdx.x == 0) {
        out[row0] = acc0;
        if (has_row1) out[row0 + 1] = acc1;
    }
}

// Fused 4-output __dp4a GEMV (q_proj + k_proj + v_proj + attn_gate) partitioned by threadblock.
template <uint32_t DTYPE>
__global__ void kernel_gemv_qkvg_q8_1(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    float *__restrict__ out_g,
    const BlockQ8_1 *__restrict__ d_x_q8,
    const void *__restrict__ wq,
    const void *__restrict__ wk,
    const void *__restrict__ wv,
    const void *__restrict__ wg,
    int n_q,
    int n_kv,
    int b_q,
    int b_kv,
    int k,
    bool use_smem
) {
    extern __shared__ BlockQ8_1 smem_x[];
    const BlockQ8_1 *__restrict__ xptr = load_x_q8_shared(d_x_q8, smem_x, k >> 5, use_smem);

    float *out;
    const void *w;
    int n;
    int local_blk;
    int b = blockIdx.x;
    if (b < b_q) {
        out = out_q; w = wq; n = n_q; local_blk = b;
    } else if (b < b_q + b_kv) {
        out = out_k; w = wk; n = n_kv; local_blk = b - b_q;
    } else if (b < b_q + 2 * b_kv) {
        out = out_v; w = wv; n = n_kv; local_blk = b - (b_q + b_kv);
    } else {
        out = out_g; w = wg; n = n_q; local_blk = b - (b_q + 2 * b_kv);
    }

    int row0 = (local_blk * static_cast<int>(blockDim.y) + threadIdx.y) * 2;
    if (row0 >= n) return;
    bool has_row1 = (row0 + 1 < n);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    RowDotQ8_1Pair<DTYPE>::compute(acc0, acc1, xptr, w, static_cast<size_t>(row0), has_row1, k, threadIdx.x);

    acc0 = warp_reduce_sum(acc0);
    if (has_row1) acc1 = warp_reduce_sum(acc1);
    if (threadIdx.x == 0) {
        out[row0] = acc0;
        if (has_row1) out[row0 + 1] = acc1;
    }
}

template <uint32_t DTYPE>
void launch_gemv_q8_1_typed(float *d_out, const BlockQ8_1 *d_x_q8, const void *d_w, int n, int k) {
    int nb_q8 = k >> 5;
    size_t req_smem = static_cast<size_t>(nb_q8) * sizeof(BlockQ8_1);
    bool use_smem = (req_smem <= MAX_SMEM_Q8_1_BYTES);
    size_t smem = use_smem ? req_smem : 0;
    dim3 block(32, 8);
    dim3 grid((n + 15) / 16);
    kernel_gemv_q8_1<DTYPE><<<grid, block, smem, g_stream>>>(d_out, d_x_q8, d_w, n, k, use_smem);
}

template <uint32_t DTYPE>
void launch_gemv_pair_q8_1_typed(
    float *d_out0, float *d_out1, const BlockQ8_1 *d_x_q8,
    const void *d_w0, const void *d_w1, int n0, int n1, int k
) {
    int nb_q8 = k >> 5;
    size_t req_smem = static_cast<size_t>(nb_q8) * sizeof(BlockQ8_1);
    bool use_smem = (req_smem <= MAX_SMEM_Q8_1_BYTES);
    size_t smem = use_smem ? req_smem : 0;
    int blocks0 = (n0 + 15) / 16;
    int blocks1 = (n1 + 15) / 16;
    dim3 block(32, 8);
    dim3 grid(blocks0 + blocks1);
    kernel_gemv_pair_q8_1<DTYPE><<<grid, block, smem, g_stream>>>(
        d_out0, d_out1, d_x_q8, d_w0, d_w1, n0, n1, blocks0, k, use_smem
    );
}

template <uint32_t DTYPE>
void launch_gemv_qkvg_q8_1_typed(
    float *d_q, float *d_k, float *d_v, float *d_g,
    const BlockQ8_1 *d_x_q8,
    const void *d_wq, const void *d_wk, const void *d_wv, const void *d_wg,
    int n_q, int n_kv, int k
) {
    int nb_q8 = k >> 5;
    size_t req_smem = static_cast<size_t>(nb_q8) * sizeof(BlockQ8_1);
    bool use_smem = (req_smem <= MAX_SMEM_Q8_1_BYTES);
    size_t smem = use_smem ? req_smem : 0;
    int b_q = (n_q + 15) / 16;
    int b_kv = (n_kv + 15) / 16;
    dim3 block(32, 8);
    dim3 grid(2 * b_q + 2 * b_kv);
    kernel_gemv_qkvg_q8_1<DTYPE><<<grid, block, smem, g_stream>>>(
        d_q, d_k, d_v, d_g, d_x_q8, d_wq, d_wk, d_wv, d_wg,
        n_q, n_kv, b_q, b_kv, k, use_smem
    );
}

// ============================================================================
// Templated FP32-Activation GEMM/GEMV (Prefill m > 1 & Dense F32/F16/BF16)
// ============================================================================

template <uint32_t DTYPE, int BM>
struct RowDot {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    );
};

template <int BM>
struct RowDot<MUSE_DTYPE_F32, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        const float *__restrict__ wr = reinterpret_cast<const float *>(w) + row * static_cast<size_t>(k);
        int tid = warp_id * 32 + lane;
        int stride = num_warps * 32;
        if ((k & 3) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15) == 0) {
            int k4 = k >> 2;
            const float4 *__restrict__ wr4 = reinterpret_cast<const float4 *>(wr);
            for (int i = tid; i < k4; i += stride) {
                float4 wv = __ldg(wr4 + i);
                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (t < m_active) {
                        const float *xt = x + static_cast<size_t>(t) * k;
                        float4 xv = reinterpret_cast<const float4 *>(xt)[i];
                        acc[t] = fmaf(xv.x, wv.x, acc[t]);
                        acc[t] = fmaf(xv.y, wv.y, acc[t]);
                        acc[t] = fmaf(xv.z, wv.z, acc[t]);
                        acc[t] = fmaf(xv.w, wv.w, acc[t]);
                    }
                }
            }
        } else {
            for (int i = tid; i < k; i += stride) {
                float wv = __ldg(wr + i);
                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (t < m_active) {
                        acc[t] = fmaf(x[static_cast<size_t>(t) * k + i], wv, acc[t]);
                    }
                }
            }
        }
    }
};

template <int BM>
struct RowDot<MUSE_DTYPE_BF16, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        const uint16_t *__restrict__ wr = reinterpret_cast<const uint16_t *>(w) + row * static_cast<size_t>(k);
        int tid = warp_id * 32 + lane;
        int stride = num_warps * 32;
        if ((k & 1) == 0 && (reinterpret_cast<uintptr_t>(wr) & 3) == 0) {
            int k2 = k >> 1;
            const uint32_t *__restrict__ wr2 = reinterpret_cast<const uint32_t *>(wr);
            for (int i = tid; i < k2; i += stride) {
                uint32_t pair = __ldg(wr2 + i);
                float w0 = __uint_as_float(pair << 16);
                float w1 = __uint_as_float(pair & 0xFFFF0000u);
                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (t < m_active) {
                        const float *xt = x + static_cast<size_t>(t) * k;
                        float2 xv = reinterpret_cast<const float2 *>(xt)[i];
                        acc[t] = fmaf(xv.x, w0, acc[t]);
                        acc[t] = fmaf(xv.y, w1, acc[t]);
                    }
                }
            }
        } else {
            for (int i = tid; i < k; i += stride) {
                float wv = bf16_u16_to_f32(__ldg(wr + i));
                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (t < m_active) {
                        acc[t] = fmaf(x[static_cast<size_t>(t) * k + i], wv, acc[t]);
                    }
                }
            }
        }
    }
};

template <int BM>
struct RowDot<MUSE_DTYPE_F16, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        const __half *__restrict__ wr = reinterpret_cast<const __half *>(w) + row * static_cast<size_t>(k);
        int tid = warp_id * 32 + lane;
        int stride = num_warps * 32;
        if ((k & 1) == 0 && (reinterpret_cast<uintptr_t>(wr) & 3) == 0) {
            int k2 = k >> 1;
            const __half2 *__restrict__ wr2 = reinterpret_cast<const __half2 *>(wr);
            for (int i = tid; i < k2; i += stride) {
                float2 wv = __half22float2(__ldg(wr2 + i));
                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (t < m_active) {
                        const float *xt = x + static_cast<size_t>(t) * k;
                        float2 xv = reinterpret_cast<const float2 *>(xt)[i];
                        acc[t] = fmaf(xv.x, wv.x, acc[t]);
                        acc[t] = fmaf(xv.y, wv.y, acc[t]);
                    }
                }
            }
        } else {
            for (int i = tid; i < k; i += stride) {
                float wv = __half2float(__ldg(wr + i));
                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (t < m_active) {
                        acc[t] = fmaf(x[static_cast<size_t>(t) * k + i], wv, acc[t]);
                    }
                }
            }
        }
    }
};

template <int BM>
struct RowDot<MUSE_DTYPE_Q8_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 5;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 36;
        int b_off = lane >> 3;
        int sub = lane & 7;
        int step = num_warps * 4;

        for (int b = warp_id * 4 + b_off; b < nb; b += step) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 36;
            float scale = __ldg(reinterpret_cast<const float *>(blk));
            uint32_t q4 = __ldg(reinterpret_cast<const uint32_t *>(blk + 4 + sub * 4));
            float w0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu));
            float w1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu));
            float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
            float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
            int x_idx = b * 32 + sub * 4;

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    float4 xv = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(t) * k + x_idx);
                    float dot = fmaf(xv.x, w0, fmaf(xv.y, w1, fmaf(xv.z, w2, xv.w * w3)));
                    acc[t] = fmaf(scale, dot, acc[t]);
                }
            }
        }
    }
};

template <int BM>
struct RowDot<MUSE_DTYPE_Q4_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 5;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 20;
        int b_off = lane >> 2;
        int sub = lane & 3;
        int step = num_warps * 8;

        for (int b = warp_id * 8 + b_off; b < nb; b += step) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 20;
            float scale = __ldg(reinterpret_cast<const float *>(blk));
            uint32_t q4 = __ldg(reinterpret_cast<const uint32_t *>(blk + 4 + sub * 4));
            float w0 = static_cast<float>(static_cast<int>(q4 & 0x0Fu) - 8);
            float w1 = static_cast<float>(static_cast<int>((q4 >> 4) & 0x0Fu) - 8);
            float w2 = static_cast<float>(static_cast<int>((q4 >> 8) & 0x0Fu) - 8);
            float w3 = static_cast<float>(static_cast<int>((q4 >> 12) & 0x0Fu) - 8);
            float w4 = static_cast<float>(static_cast<int>((q4 >> 16) & 0x0Fu) - 8);
            float w5 = static_cast<float>(static_cast<int>((q4 >> 20) & 0x0Fu) - 8);
            float w6 = static_cast<float>(static_cast<int>((q4 >> 24) & 0x0Fu) - 8);
            float w7 = static_cast<float>(static_cast<int>((q4 >> 28) & 0x0Fu) - 8);
            int x_idx = b * 32 + sub * 8;

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    const float *xt = x + static_cast<size_t>(t) * k + x_idx;
                    float4 xv0 = *reinterpret_cast<const float4 *>(xt);
                    float4 xv1 = *reinterpret_cast<const float4 *>(xt + 4);
                    float dot = fmaf(xv0.x, w0, fmaf(xv0.y, w1, fmaf(xv0.z, w2, xv0.w * w3)));
                    dot = fmaf(xv1.x, w4, fmaf(xv1.y, w5, fmaf(xv1.z, w6, fmaf(xv1.w, w7, dot))));
                    acc[t] = fmaf(scale, dot, acc[t]);
                }
            }
        }
    }
};

template <int BM>
struct RowDot<MUSE_DTYPE_GGML_Q8_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 5;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 34;
        int b_off = lane >> 4;
        int sub = lane & 15;
        int step = num_warps * 2;

        for (int b = warp_id * 2 + b_off; b < nb; b += step) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 34;
            float scale = __half2float(__ldg(reinterpret_cast<const __half *>(blk)));
            uint16_t q2 = __ldg(reinterpret_cast<const uint16_t *>(blk + 2 + sub * 2));
            float w0 = static_cast<float>(static_cast<int8_t>(q2 & 0xFFu));
            float w1 = static_cast<float>(static_cast<int8_t>(q2 >> 8));
            int x_idx = b * 32 + sub * 2;

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    float2 xv = *reinterpret_cast<const float2 *>(x + static_cast<size_t>(t) * k + x_idx);
                    acc[t] = fmaf(scale, fmaf(xv.x, w0, xv.y * w1), acc[t]);
                }
            }
        }
    }
};

template <int BM>
struct RowDot<MUSE_DTYPE_GGML_Q4_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 5;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 18;
        int b_off = lane >> 3;
        int sub = lane & 7;
        int step = num_warps * 4;

        for (int b = warp_id * 4 + b_off; b < nb; b += step) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 18;
            float scale = __half2float(__ldg(reinterpret_cast<const __half *>(blk)));
            uint16_t q2 = __ldg(reinterpret_cast<const uint16_t *>(blk + 2 + sub * 2));
            float lo0 = static_cast<float>(static_cast<int>(q2 & 0x0Fu) - 8);
            float hi0 = static_cast<float>(static_cast<int>((q2 >> 4) & 0x0Fu) - 8);
            float lo1 = static_cast<float>(static_cast<int>((q2 >> 8) & 0x0Fu) - 8);
            float hi1 = static_cast<float>(static_cast<int>((q2 >> 12) & 0x0Fu) - 8);
            int x_lo = b * 32 + sub * 2;
            int x_hi = x_lo + 16;

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    const float *xt = x + static_cast<size_t>(t) * k;
                    float2 xlo = *reinterpret_cast<const float2 *>(xt + x_lo);
                    float2 xhi = *reinterpret_cast<const float2 *>(xt + x_hi);
                    float dot = fmaf(xlo.x, lo0, fmaf(xlo.y, lo1, fmaf(xhi.x, hi0, xhi.y * hi1)));
                    acc[t] = fmaf(scale, dot, acc[t]);
                }
            }
        }
    }
};

template <int BM>
struct RowDot<MUSE_DTYPE_GGML_Q4_K, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *__restrict__ x,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 8;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 144;
        int chunk = lane >> 3;
        int sub = lane & 7;
        int shift = (chunk & 1) * 16;
        int x_off_lo = chunk * 64 + sub * 4;
        int x_off_hi = x_off_lo + 32;

        for (int b = warp_id; b < nb; b += num_warps) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 144;
            uint4 hdr = __ldg(reinterpret_cast<const uint4 *>(blk));
            uint32_t q4 = __ldg(reinterpret_cast<const uint32_t *>(blk + 16 + lane * 4));

            __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&hdr.x);
            float2 dm = __half22float2(dm_h2);
            uint32_t s0, s1, m0, m1;
            if (chunk < 2) {
                s0 = (hdr.y >> shift) & 63u;
                s1 = (hdr.y >> (shift + 8)) & 63u;
                m0 = (hdr.z >> shift) & 63u;
                m1 = (hdr.z >> (shift + 8)) & 63u;
            } else {
                s0 = ((hdr.w >> shift) & 15u) | ((hdr.y >> (shift + 2)) & 0x30u);
                m0 = ((hdr.w >> (shift + 4)) & 15u) | ((hdr.z >> (shift + 2)) & 0x30u);
                s1 = ((hdr.w >> (shift + 8)) & 15u) | ((hdr.y >> (shift + 10)) & 0x30u);
                m1 = ((hdr.w >> (shift + 12)) & 15u) | ((hdr.z >> (shift + 10)) & 0x30u);
            }
            float d1 = dm.x * static_cast<float>(s0);
            float min1 = dm.y * static_cast<float>(m0);
            float d2 = dm.x * static_cast<float>(s1);
            float min2 = dm.y * static_cast<float>(m1);

            float lo0 = static_cast<float>(q4 & 0x0Fu);
            float hi0 = static_cast<float>((q4 >> 4) & 0x0Fu);
            float lo1 = static_cast<float>((q4 >> 8) & 0x0Fu);
            float hi1 = static_cast<float>((q4 >> 12) & 0x0Fu);
            float lo2 = static_cast<float>((q4 >> 16) & 0x0Fu);
            float hi2 = static_cast<float>((q4 >> 20) & 0x0Fu);
            float lo3 = static_cast<float>((q4 >> 24) & 0x0Fu);
            float hi3 = static_cast<float>((q4 >> 28) & 0x0Fu);

            int base = b * 256;
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    const float *xt = x + static_cast<size_t>(t) * k + base;
                    float4 xlo = *reinterpret_cast<const float4 *>(xt + x_off_lo);
                    float4 xhi = *reinterpret_cast<const float4 *>(xt + x_off_hi);
                    float dot_lo = fmaf(xlo.x, lo0, fmaf(xlo.y, lo1, fmaf(xlo.z, lo2, xlo.w * lo3)));
                    float sum_lo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
                    float dot_hi = fmaf(xhi.x, hi0, fmaf(xhi.y, hi1, fmaf(xhi.z, hi2, xhi.w * hi3)));
                    float sum_hi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
                    acc[t] = fmaf(d1, dot_lo, acc[t]);
                    acc[t] = fmaf(-min1, sum_lo, acc[t]);
                    acc[t] = fmaf(d2, dot_hi, acc[t]);
                    acc[t] = fmaf(-min2, sum_hi, acc[t]);
                }
            }
        }
    }
};

template <uint32_t DTYPE, int BM>
__global__ void kernel_gemv_warp(
    float *__restrict__ out,
    const float *__restrict__ x,
    const void *__restrict__ w,
    const float *__restrict__ bias,
    int m,
    int n,
    int k
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int t_base = blockIdx.y * BM;
    if (row >= n || t_base >= m) return;

    int m_active = m - t_base;
    if (m_active > BM) m_active = BM;

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    RowDot<DTYPE, BM>::compute(
        acc, x + static_cast<size_t>(t_base) * k, w,
        static_cast<size_t>(row), k, m_active, threadIdx.x, 0, 1
    );

    float bval = bias ? bias[row] : 0.0f;
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (t < m_active) {
            float sum = warp_reduce_sum(acc[t]);
            if (threadIdx.x == 0) {
                out[static_cast<size_t>(t_base + t) * n + row] = sum + bval;
            }
        }
    }
}

template <uint32_t DTYPE, int BM>
__global__ void kernel_gemv_splitk(
    float *__restrict__ out,
    const float *__restrict__ x,
    const void *__restrict__ w,
    const float *__restrict__ bias,
    int m,
    int n,
    int k
) {
    int row = blockIdx.x;
    int t_base = blockIdx.y * BM;
    if (row >= n || t_base >= m) return;

    int m_active = m - t_base;
    if (m_active > BM) m_active = BM;

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    int lane = threadIdx.x;
    int wid = threadIdx.y;

    RowDot<DTYPE, BM>::compute(
        acc, x + static_cast<size_t>(t_base) * k, w,
        static_cast<size_t>(row), k, m_active, lane, wid, 4
    );

    __shared__ float smem[BM][4];
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (t < m_active) {
            float wsum = warp_reduce_sum(acc[t]);
            if (lane == 0) smem[t][wid] = wsum;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < m_active) {
        float bval = bias ? bias[row] : 0.0f;
        float total = (smem[lane][0] + smem[lane][1]) + (smem[lane][2] + smem[lane][3]);
        out[static_cast<size_t>(t_base + lane) * n + row] = total + bval;
    }
}

template <uint32_t DTYPE>
void launch_gemm_typed(
    float *d_out,
    const float *d_x,
    const void *d_w,
    const float *d_bias,
    int m,
    int n,
    int k
) {
    const bool use_splitk = (n <= 512 && k >= 512);
    if (m == 1) {
        if (use_splitk) {
            dim3 block(32, 4);
            dim3 grid(n, 1);
            kernel_gemv_splitk<DTYPE, 1><<<grid, block, 0, g_stream>>>(d_out, d_x, d_w, d_bias, 1, n, k);
        } else {
            dim3 block(32, 8);
            dim3 grid((n + 7) / 8, 1);
            kernel_gemv_warp<DTYPE, 1><<<grid, block, 0, g_stream>>>(d_out, d_x, d_w, d_bias, 1, n, k);
        }
    } else {
        constexpr int BM = 4;
        int grid_m = (m + BM - 1) / BM;
        if (use_splitk) {
            dim3 block(32, 4);
            dim3 grid(n, grid_m);
            kernel_gemv_splitk<DTYPE, BM><<<grid, block, 0, g_stream>>>(d_out, d_x, d_w, d_bias, m, n, k);
        } else {
            dim3 block(32, 8);
            dim3 grid((n + 7) / 8, grid_m);
            kernel_gemv_warp<DTYPE, BM><<<grid, block, 0, g_stream>>>(d_out, d_x, d_w, d_bias, m, n, k);
        }
    }
}

// ============================================================================
// Norm, Fused Producer+Q8_1, RoPE, QK-Norm+RoPE+KV-Store, GQA, Activations
// ============================================================================

__global__ void kernel_rmsnorm(
    float *out,
    const float *x,
    const float *w,
    int dim,
    float eps,
    int mode,
    float scale
) {
    int row = blockIdx.x;
    const float *xr = x + static_cast<size_t>(row) * dim;
    float *orow = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        sum_sq = fmaf(v, v, sum_sq);
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    if (mode == 0) {
        float s = inv_rms * scale;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) orow[i] = xr[i] * s;
    } else if (mode == 1) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) orow[i] = xr[i] * inv_rms * w[i];
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) orow[i] = xr[i] * inv_rms * (1.0f + w[i]);
    }
}

// Fused decode (rows == 1) RMSNorm + BlockQ8_1 quantization (1 block = 8 warps = 256 threads).
__global__ void kernel_rmsnorm_q8_1(
    float *__restrict__ out_f32,
    BlockQ8_1 *__restrict__ out_q8,
    const float *__restrict__ x,
    const float *__restrict__ w,
    int dim,
    float eps,
    int mode
) {
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x[i];
        sum_sq = fmaf(v, v, sum_sq);
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    float total = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    int nb = dim >> 5;
    for (int b = wid; b < nb; b += num_warps) {
        int idx = b * 32 + lane;
        float v = x[idx] * inv_rms;
        if (mode == 1) {
            v *= w[idx];
        } else if (mode == 2) {
            v *= (1.0f + w[idx]);
        }
        if (out_f32) out_f32[idx] = v;
        if (out_q8) warp_quantize_q8_1(v, out_q8 + b, lane);
    }
}

__global__ void kernel_rmsnorm_add(
    float *residual,
    const float *x,
    const float *w,
    int dim,
    float eps,
    int mode
) {
    int row = blockIdx.x;
    const float *xr = x + static_cast<size_t>(row) * dim;
    float *res = residual + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        sum_sq = fmaf(v, v, sum_sq);
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    if (mode == 1) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) res[i] += xr[i] * inv_rms * w[i];
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) res[i] += xr[i] * inv_rms * (1.0f + w[i]);
    }
}

__global__ void kernel_layernorm(
    float *out,
    const float *x,
    const float *w,
    const float *b,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    const float *xr = x + static_cast<size_t>(row) * dim;
    float *orow = out + static_cast<size_t>(row) * dim;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i];

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    float mean = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        mean = warp_reduce_sum(mean);
        if (lane == 0) smem[0] = mean / static_cast<float>(dim);
    }
    __syncthreads();
    float mu = smem[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = xr[i] - mu;
        var = fmaf(d, d, var);
    }
    var = warp_reduce_sum(var);
    if (lane == 0) smem[wid] = var;
    __syncthreads();
    float total_var = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total_var = warp_reduce_sum(total_var);
        if (lane == 0) smem[0] = rsqrtf(total_var / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        orow[i] = (xr[i] - mu) * inv_std * w[i] + b[i];
    }
}

__global__ void kernel_rope(
    float *vec,
    int seq_len,
    int num_heads,
    int head_dim,
    int start_pos,
    float theta,
    int interleaved
) {
    int half = head_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * half;
    if (idx >= total) return;

    int j = idx % half;
    int tmp = idx / half;
    int h = tmp % num_heads;
    int t = tmp / num_heads;

    int pos = start_pos + t;
    float inv_freq = powf(theta, -static_cast<float>(2 * j) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);

    float *vh = vec + (static_cast<size_t>(t) * num_heads + h) * head_dim;
    if (interleaved) {
        float x0 = vh[2 * j];
        float x1 = vh[2 * j + 1];
        vh[2 * j] = x0 * c - x1 * s;
        vh[2 * j + 1] = x1 * c + x0 * s;
    } else {
        float x0 = vh[j];
        float x1 = vh[j + half];
        vh[j] = x0 * c - x1 * s;
        vh[j + half] = x1 * c + x0 * s;
    }
}

// Fused decode (seq_len == 1): Q-norm + K-norm + FP32 RoPE + KV-cache store reading `*d_pos`.
// Grid: `num_heads + num_kv_heads` blocks, Block: 128 threads.
__global__ void kernel_qknorm_rope_kvstore_decode(
    float *__restrict__ d_q,
    float *__restrict__ d_k,
    const float *__restrict__ d_v,
    const float *__restrict__ d_wq_norm,
    const float *__restrict__ d_wk_norm,
    float *__restrict__ d_k_cache,
    float *__restrict__ d_v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float eps,
    float qk_scale,
    const int32_t *__restrict__ d_pos,
    float theta,
    int interleaved,
    int capacity,
    int is_sliding
) {
    int bid = blockIdx.x;
    bool is_q = (bid < num_heads);
    int h = is_q ? bid : (bid - num_heads);
    float *vh = is_q ? (d_q + h * head_dim) : (d_k + h * head_dim);
    const float *wnorm = is_q ? d_wq_norm : d_wk_norm;
    float scale_noscale = is_q ? qk_scale : 1.0f;

    // 1. RMSNorm per head
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = vh[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int num_warps = blockDim.x >> 5;
    float total = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    if (wnorm) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            vh[d] = vh[d] * inv_rms * wnorm[d];
        }
    } else {
        float s = inv_rms * scale_noscale;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            vh[d] *= s;
        }
    }
    __syncthreads();

    int pos = *d_pos;

    // 2. Optional RoPE (FP32 powf + __sincosf)
    if (theta > 0.0f) {
        int half = head_dim >> 1;
        for (int j = threadIdx.x; j < half; j += blockDim.x) {
            float inv_freq = powf(theta, -static_cast<float>(2 * j) / static_cast<float>(head_dim));
            float angle = static_cast<float>(pos) * inv_freq;
            float s, c;
            __sincosf(angle, &s, &c);
            if (interleaved) {
                float x0 = vh[2 * j];
                float x1 = vh[2 * j + 1];
                vh[2 * j] = x0 * c - x1 * s;
                vh[2 * j + 1] = x1 * c + x0 * s;
            } else {
                float x0 = vh[j];
                float x1 = vh[j + half];
                vh[j] = x0 * c - x1 * s;
                vh[j + half] = x1 * c + x0 * s;
            }
        }
        __syncthreads();
    }

    // 3. K-blocks store both K and V directly into the GPU KV cache slot for `pos`.
    if (!is_q) {
        int kv_dim = num_kv_heads * head_dim;
        int slot = is_sliding ? (pos % capacity) : pos;
        size_t dst_base = static_cast<size_t>(slot) * kv_dim + h * head_dim;
        const float *v_head = d_v + h * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            d_k_cache[dst_base + d] = vh[d];
            d_v_cache[dst_base + d] = v_head[d];
        }
    }
}

__global__ void kernel_kv_store(
    float *k_cache,
    float *v_cache,
    const float *k_in,
    const float *v_in,
    int t_start,
    int seq_len,
    int kv_dim,
    int start_pos,
    int capacity,
    int is_sliding
) {
    int t = t_start + blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= seq_len || d >= kv_dim) return;

    int pos = start_pos + t;
    int slot = is_sliding ? (pos % capacity) : pos;
    size_t dst_idx = static_cast<size_t>(slot) * kv_dim + d;
    size_t src_idx = static_cast<size_t>(t) * kv_dim + d;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

// Multi-warp (4 warps = 128 threads) FlashDecoding-style causal GQA attention (prefill & general).
__global__ void kernel_gqa_causal(
    float *out,
    const float *q,
    const float *k_cur,
    const float *v_cur,
    const float *k_cache,
    const float *v_cache,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int capacity,
    int sliding_window,
    int is_sliding,
    float scale
) {
    constexpr int NUM_WARPS = 4;
    int h = blockIdx.x;
    int t_q = blockIdx.y;
    if (h >= num_heads || t_q >= seq_len) return;

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int kv_h = h / (num_heads / num_kv_heads);
    int kv_dim = num_kv_heads * head_dim;

    const float *qh = q + (static_cast<size_t>(t_q) * num_heads + h) * head_dim;
    float *oh = out + (static_cast<size_t>(t_q) * num_heads + h) * head_dim;

    int q_pos = start_pos + t_q;
    int k_start = is_sliding ? max(0, q_pos - (sliding_window - 1)) : 0;

    extern __shared__ float smem[];
    float *warp_acc = smem;
    float *warp_m = smem + NUM_WARPS * head_dim;
    float *warp_l = warp_m + NUM_WARPS;

    float *my_acc = warp_acc + wid * head_dim;
    for (int d = lane; d < head_dim; d += 32) my_acc[d] = 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int pos = k_start + wid; pos <= q_pos; pos += NUM_WARPS) {
        const float *kt;
        const float *vt;
        if (pos >= start_pos) {
            size_t off = static_cast<size_t>(pos - start_pos) * kv_dim + kv_h * head_dim;
            kt = k_cur + off;
            vt = v_cur + off;
        } else {
            int slot = is_sliding ? (pos % capacity) : pos;
            size_t off = static_cast<size_t>(slot) * kv_dim + kv_h * head_dim;
            kt = k_cache + off;
            vt = v_cache + off;
        }

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], kt[d], dot);
        dot = warp_reduce_sum(dot);
        float s = __shfl_sync(0xFFFFFFFFu, dot * scale, 0);

        float m_new = (l_i > 0.0f) ? fmaxf(m_i, s) : s;
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(s - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int d = lane; d < head_dim; d += 32) {
            my_acc[d] = fmaf(my_acc[d], alpha, p * vt[d]);
        }
    }

    if (lane == 0) {
        warp_m[wid] = m_i;
        warp_l[wid] = l_i;
    }
    __syncthreads();

    float g_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        if (warp_l[w] > 0.0f) g_m = fmaxf(g_m, warp_m[w]);
    }
    float g_l = 0.0f;
    float w_scale[NUM_WARPS];
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        if (warp_l[w] > 0.0f) {
            w_scale[w] = expf(warp_m[w] - g_m);
            g_l += warp_l[w] * w_scale[w];
        } else {
            w_scale[w] = 0.0f;
        }
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            val = fmaf(warp_acc[w * head_dim + d], w_scale[w], val);
        }
        oh[d] = val * inv_l;
    }
}

// CUDA-Graph-friendly causal GQA decode (`seq_len == 1`) reading `q_pos = *d_pos`.
// Expects K/V for `q_pos` to already be stored in `k_cache`/`v_cache`.
__global__ void kernel_gqa_decode_dpos(
    float *__restrict__ out,
    const float *__restrict__ q,
    const float *__restrict__ k_cache,
    const float *__restrict__ v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int32_t *__restrict__ d_pos,
    int capacity,
    int sliding_window,
    int is_sliding,
    float scale
) {
    constexpr int NUM_WARPS = 4;
    int h = blockIdx.x;
    if (h >= num_heads) return;

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int kv_h = h / (num_heads / num_kv_heads);
    int kv_dim = num_kv_heads * head_dim;

    const float *qh = q + h * head_dim;
    float *oh = out + h * head_dim;

    int q_pos = *d_pos;
    int k_start = is_sliding ? max(0, q_pos - (sliding_window - 1)) : 0;

    extern __shared__ float smem[];
    float *warp_acc = smem;
    float *warp_m = smem + NUM_WARPS * head_dim;
    float *warp_l = warp_m + NUM_WARPS;

    float *my_acc = warp_acc + wid * head_dim;
    for (int d = lane; d < head_dim; d += 32) my_acc[d] = 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int pos = k_start + wid; pos <= q_pos; pos += NUM_WARPS) {
        int slot = is_sliding ? (pos % capacity) : pos;
        size_t off = static_cast<size_t>(slot) * kv_dim + kv_h * head_dim;
        const float *kt = k_cache + off;
        const float *vt = v_cache + off;

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], kt[d], dot);
        dot = warp_reduce_sum(dot);
        float s = __shfl_sync(0xFFFFFFFFu, dot * scale, 0);

        float m_new = (l_i > 0.0f) ? fmaxf(m_i, s) : s;
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(s - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int d = lane; d < head_dim; d += 32) {
            my_acc[d] = fmaf(my_acc[d], alpha, p * vt[d]);
        }
    }

    if (lane == 0) {
        warp_m[wid] = m_i;
        warp_l[wid] = l_i;
    }
    __syncthreads();

    float g_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        if (warp_l[w] > 0.0f) g_m = fmaxf(g_m, warp_m[w]);
    }
    float g_l = 0.0f;
    float w_scale[NUM_WARPS];
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        if (warp_l[w] > 0.0f) {
            w_scale[w] = expf(warp_m[w] - g_m);
            g_l += warp_l[w] * w_scale[w];
        } else {
            w_scale[w] = 0.0f;
        }
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            val = fmaf(warp_acc[w * head_dim + d], w_scale[w], val);
        }
        oh[d] = val * inv_l;
    }
}

__global__ void kernel_swiglu(float *gate, const float *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = gate[i];
        gate[i] = (v / (1.0f + expf(-v))) * up[i];
    }
}

__global__ void kernel_swiglu_q8_1(
    float *__restrict__ out_f32,
    BlockQ8_1 *__restrict__ out_q8,
    const float *__restrict__ gate,
    const float *__restrict__ up,
    int nb
) {
    int b = blockIdx.x * static_cast<int>(blockDim.y) + threadIdx.y;
    if (b >= nb) return;
    int lane = threadIdx.x;
    int idx = b * 32 + lane;
    float g = gate[idx];
    float v = (g / (1.0f + expf(-g))) * up[idx];
    if (out_f32) out_f32[idx] = v;
    if (out_q8) warp_quantize_q8_1(v, out_q8 + b, lane);
}

__global__ void kernel_exact_gelu(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    }
}

__global__ void kernel_sigmoid_gate(float *out, const float *gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
}

__global__ void kernel_sigmoid_gate_q8_1(
    float *__restrict__ out_f32,
    BlockQ8_1 *__restrict__ out_q8,
    const float *__restrict__ in,
    const float *__restrict__ gate,
    int nb
) {
    int b = blockIdx.x * static_cast<int>(blockDim.y) + threadIdx.y;
    if (b >= nb) return;
    int lane = threadIdx.x;
    int idx = b * 32 + lane;
    float v = in[idx] * (1.0f / (1.0f + expf(-gate[idx])));
    if (out_f32) out_f32[idx] = v;
    if (out_q8) warp_quantize_q8_1(v, out_q8 + b, lane);
}

__global__ void kernel_vec_add(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void kernel_vec_scale(float *dst, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= scale;
}

__global__ void kernel_logit_softcap(float *logits, int n, float output_multiplier, float softcap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (softcap > 0.0f) {
            logits[i] = softcap * tanhf(logits[i] * (output_multiplier / softcap));
        } else {
            logits[i] *= output_multiplier;
        }
    }
}

} // namespace

extern "C" {

int muse_cuda_init(int device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;
    if (!g_stream) {
        if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int muse_cuda_mem_info(size_t *free_bytes, size_t *total_bytes) {
    return cudaMemGetInfo(free_bytes, total_bytes) == cudaSuccess ? 0 : -1;
}

void *muse_cuda_malloc(size_t bytes) {
    void *ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

void muse_cuda_free(void *ptr) {
    if (ptr) cudaFree(ptr);
}

void *muse_cuda_host_alloc(size_t bytes) {
    void *ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess) return nullptr;
    return ptr;
}

void muse_cuda_host_free(void *ptr) {
    if (ptr) cudaFreeHost(ptr);
}

int muse_cuda_h2d_async(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream) == cudaSuccess ? 0 : -1;
}

int muse_cuda_d2h_async(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream) == cudaSuccess ? 0 : -1;
}

int muse_cuda_h2d(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
    return cudaStreamSynchronize(g_stream) == cudaSuccess ? 0 : -1;
}

int muse_cuda_d2h(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    return cudaStreamSynchronize(g_stream) == cudaSuccess ? 0 : -1;
}

int muse_cuda_d2d(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream) == cudaSuccess ? 0 : -1;
}

int muse_cuda_sync(void) {
    return cudaStreamSynchronize(g_stream) == cudaSuccess ? 0 : -1;
}

int muse_cuda_graph_begin(void) {
    return cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess ? 0 : -1;
}

void *muse_cuda_graph_end(void) {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(g_stream, &graph) != cudaSuccess || !graph) {
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
#else
    cudaError_t err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return nullptr;
    return reinterpret_cast<void *>(exec);
}

int muse_cuda_graph_launch(void *graph_exec) {
    if (!graph_exec) return -1;
    return cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_exec), g_stream) == cudaSuccess ? 0 : -1;
}

void muse_cuda_graph_destroy(void *graph_exec) {
    if (graph_exec) {
        cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(graph_exec));
    }
}

int muse_cuda_gemm(
    float *d_out, const float *d_x, const void *d_w, uint32_t w_dtype,
    const float *d_bias, int m, int n, int k
) {
    switch (w_dtype) {
        case MUSE_DTYPE_F32:
            launch_gemm_typed<MUSE_DTYPE_F32>(d_out, d_x, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_F16:
            launch_gemm_typed<MUSE_DTYPE_F16>(d_out, d_x, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_BF16:
            launch_gemm_typed<MUSE_DTYPE_BF16>(d_out, d_x, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_Q8_0:
            launch_gemm_typed<MUSE_DTYPE_Q8_0>(d_out, d_x, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_Q4_0:
            launch_gemm_typed<MUSE_DTYPE_Q4_0>(d_out, d_x, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_GGML_Q8_0:
            launch_gemm_typed<MUSE_DTYPE_GGML_Q8_0>(d_out, d_x, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_GGML_Q4_0:
            launch_gemm_typed<MUSE_DTYPE_GGML_Q4_0>(d_out, d_x, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_GGML_Q4_K:
            launch_gemm_typed<MUSE_DTYPE_GGML_Q4_K>(d_out, d_x, d_w, d_bias, m, n, k);
            break;
        default:
            return -1;
    }
    return 0;
}

int muse_cuda_gemv_q8_1(
    float *d_out, const void *d_x_q8, const void *d_w, uint32_t w_dtype, int n, int k
) {
    const BlockQ8_1 *xq = reinterpret_cast<const BlockQ8_1 *>(d_x_q8);
    switch (w_dtype) {
        case MUSE_DTYPE_Q8_0:
            launch_gemv_q8_1_typed<MUSE_DTYPE_Q8_0>(d_out, xq, d_w, n, k);
            break;
        case MUSE_DTYPE_Q4_0:
            launch_gemv_q8_1_typed<MUSE_DTYPE_Q4_0>(d_out, xq, d_w, n, k);
            break;
        case MUSE_DTYPE_GGML_Q8_0:
            launch_gemv_q8_1_typed<MUSE_DTYPE_GGML_Q8_0>(d_out, xq, d_w, n, k);
            break;
        case MUSE_DTYPE_GGML_Q4_0:
            launch_gemv_q8_1_typed<MUSE_DTYPE_GGML_Q4_0>(d_out, xq, d_w, n, k);
            break;
        case MUSE_DTYPE_GGML_Q4_K:
            launch_gemv_q8_1_typed<MUSE_DTYPE_GGML_Q4_K>(d_out, xq, d_w, n, k);
            break;
        default:
            return -1;
    }
    return 0;
}

int muse_cuda_gemv_pair_q8_1(
    float *d_out0, float *d_out1, const void *d_x_q8,
    const void *d_w0, const void *d_w1, uint32_t w_dtype, int n0, int n1, int k
) {
    const BlockQ8_1 *xq = reinterpret_cast<const BlockQ8_1 *>(d_x_q8);
    switch (w_dtype) {
        case MUSE_DTYPE_Q8_0:
            launch_gemv_pair_q8_1_typed<MUSE_DTYPE_Q8_0>(d_out0, d_out1, xq, d_w0, d_w1, n0, n1, k);
            break;
        case MUSE_DTYPE_Q4_0:
            launch_gemv_pair_q8_1_typed<MUSE_DTYPE_Q4_0>(d_out0, d_out1, xq, d_w0, d_w1, n0, n1, k);
            break;
        case MUSE_DTYPE_GGML_Q8_0:
            launch_gemv_pair_q8_1_typed<MUSE_DTYPE_GGML_Q8_0>(d_out0, d_out1, xq, d_w0, d_w1, n0, n1, k);
            break;
        case MUSE_DTYPE_GGML_Q4_0:
            launch_gemv_pair_q8_1_typed<MUSE_DTYPE_GGML_Q4_0>(d_out0, d_out1, xq, d_w0, d_w1, n0, n1, k);
            break;
        case MUSE_DTYPE_GGML_Q4_K:
            launch_gemv_pair_q8_1_typed<MUSE_DTYPE_GGML_Q4_K>(d_out0, d_out1, xq, d_w0, d_w1, n0, n1, k);
            break;
        default:
            return -1;
    }
    return 0;
}

int muse_cuda_gemv_qkvg_q8_1(
    float *d_q, float *d_k, float *d_v, float *d_g,
    const void *d_x_q8,
    const void *d_wq, const void *d_wk, const void *d_wv, const void *d_wg,
    uint32_t w_dtype, int n_q, int n_kv, int k
) {
    const BlockQ8_1 *xq = reinterpret_cast<const BlockQ8_1 *>(d_x_q8);
    switch (w_dtype) {
        case MUSE_DTYPE_Q8_0:
            launch_gemv_qkvg_q8_1_typed<MUSE_DTYPE_Q8_0>(d_q, d_k, d_v, d_g, xq, d_wq, d_wk, d_wv, d_wg, n_q, n_kv, k);
            break;
        case MUSE_DTYPE_Q4_0:
            launch_gemv_qkvg_q8_1_typed<MUSE_DTYPE_Q4_0>(d_q, d_k, d_v, d_g, xq, d_wq, d_wk, d_wv, d_wg, n_q, n_kv, k);
            break;
        case MUSE_DTYPE_GGML_Q8_0:
            launch_gemv_qkvg_q8_1_typed<MUSE_DTYPE_GGML_Q8_0>(d_q, d_k, d_v, d_g, xq, d_wq, d_wk, d_wv, d_wg, n_q, n_kv, k);
            break;
        case MUSE_DTYPE_GGML_Q4_0:
            launch_gemv_qkvg_q8_1_typed<MUSE_DTYPE_GGML_Q4_0>(d_q, d_k, d_v, d_g, xq, d_wq, d_wk, d_wv, d_wg, n_q, n_kv, k);
            break;
        case MUSE_DTYPE_GGML_Q4_K:
            launch_gemv_qkvg_q8_1_typed<MUSE_DTYPE_GGML_Q4_K>(d_q, d_k, d_v, d_g, xq, d_wq, d_wk, d_wv, d_wg, n_q, n_kv, k);
            break;
        default:
            return -1;
    }
    return 0;
}

int muse_cuda_rmsnorm(
    float *d_out, const float *d_x, const float *d_w,
    int rows, int dim, float eps, int mode, float scale
) {
    int threads = (dim <= 128) ? 128 : 256;
    kernel_rmsnorm<<<rows, threads, 0, g_stream>>>(d_out, d_x, d_w, dim, eps, mode, scale);
    return 0;
}

int muse_cuda_rmsnorm_q8_1(
    float *d_out_f32, void *d_out_q8, const float *d_x, const float *d_w,
    int dim, float eps, int mode
) {
    kernel_rmsnorm_q8_1<<<1, 256, 0, g_stream>>>(
        d_out_f32, reinterpret_cast<BlockQ8_1 *>(d_out_q8), d_x, d_w, dim, eps, mode
    );
    return 0;
}

int muse_cuda_rmsnorm_add(
    float *d_residual, const float *d_x, const float *d_w,
    int rows, int dim, float eps, int mode
) {
    int threads = (dim <= 128) ? 128 : 256;
    kernel_rmsnorm_add<<<rows, threads, 0, g_stream>>>(d_residual, d_x, d_w, dim, eps, mode);
    return 0;
}

int muse_cuda_layernorm(
    float *d_out, const float *d_x, const float *d_w, const float *d_b,
    int rows, int dim, float eps
) {
    kernel_layernorm<<<rows, 256, 0, g_stream>>>(d_out, d_x, d_w, d_b, dim, eps);
    return 0;
}

int muse_cuda_rope(
    float *d_vec, int seq_len, int num_heads, int head_dim,
    int start_pos, float theta, int interleaved
) {
    int total = seq_len * num_heads * (head_dim / 2);
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    kernel_rope<<<blocks, 256, 0, g_stream>>>(d_vec, seq_len, num_heads, head_dim, start_pos, theta, interleaved);
    return 0;
}

int muse_cuda_qknorm_rope_kvstore_decode(
    float *d_q, float *d_k, const float *d_v,
    const float *d_wq_norm, const float *d_wk_norm,
    float *d_k_cache, float *d_v_cache,
    int num_heads, int num_kv_heads, int head_dim,
    float eps, float qk_scale, const int32_t *d_pos,
    float theta, int interleaved, int capacity, int is_sliding
) {
    int grid = num_heads + num_kv_heads;
    kernel_qknorm_rope_kvstore_decode<<<grid, 128, 0, g_stream>>>(
        d_q, d_k, d_v, d_wq_norm, d_wk_norm, d_k_cache, d_v_cache,
        num_heads, num_kv_heads, head_dim, eps, qk_scale, d_pos,
        theta, interleaved, capacity, is_sliding
    );
    return 0;
}

int muse_cuda_kv_store(
    float *d_k_cache, float *d_v_cache, const float *d_k, const float *d_v,
    int seq_len, int kv_dim, int start_pos, int capacity, int is_sliding
) {
    if (seq_len <= 0 || kv_dim <= 0) return 0;
    int t_start = (is_sliding && seq_len > capacity) ? (seq_len - capacity) : 0;
    int rows = seq_len - t_start;
    dim3 block(256, 1);
    dim3 grid((kv_dim + 255) / 256, rows);
    kernel_kv_store<<<grid, block, 0, g_stream>>>(
        d_k_cache, d_v_cache, d_k, d_v, t_start, seq_len, kv_dim, start_pos, capacity, is_sliding
    );
    return 0;
}

int muse_cuda_gqa_causal(
    float *d_out, const float *d_q, const float *d_k, const float *d_v,
    const float *d_k_cache, const float *d_v_cache,
    int seq_len, int num_heads, int num_kv_heads, int head_dim,
    int start_pos, int capacity, int sliding_window, int is_sliding, float scale
) {
    if (seq_len <= 0 || num_heads <= 0) return 0;
    dim3 grid(num_heads, seq_len);
    size_t smem = (static_cast<size_t>(4 * head_dim) + 8) * sizeof(float);
    kernel_gqa_causal<<<grid, 128, smem, g_stream>>>(
        d_out, d_q, d_k, d_v, d_k_cache, d_v_cache,
        seq_len, num_heads, num_kv_heads, head_dim,
        start_pos, capacity, sliding_window, is_sliding, scale
    );
    return 0;
}

int muse_cuda_gqa_decode_dpos(
    float *d_out, const float *d_q, const float *d_k_cache, const float *d_v_cache,
    int num_heads, int num_kv_heads, int head_dim,
    const int32_t *d_pos, int capacity, int sliding_window, int is_sliding, float scale
) {
    if (num_heads <= 0) return 0;
    size_t smem = (static_cast<size_t>(4 * head_dim) + 8) * sizeof(float);
    kernel_gqa_decode_dpos<<<num_heads, 128, smem, g_stream>>>(
        d_out, d_q, d_k_cache, d_v_cache,
        num_heads, num_kv_heads, head_dim,
        d_pos, capacity, sliding_window, is_sliding, scale
    );
    return 0;
}

int muse_cuda_swiglu(float *d_gate, const float *d_up, int n) {
    int blocks = (n + 255) / 256;
    kernel_swiglu<<<blocks, 256, 0, g_stream>>>(d_gate, d_up, n);
    return 0;
}

int muse_cuda_swiglu_q8_1(
    float *d_out_f32, void *d_out_q8, const float *d_gate, const float *d_up, int n
) {
    int nb = n >> 5;
    dim3 block(32, 8);
    dim3 grid((nb + 7) / 8);
    kernel_swiglu_q8_1<<<grid, block, 0, g_stream>>>(
        d_out_f32, reinterpret_cast<BlockQ8_1 *>(d_out_q8), d_gate, d_up, nb
    );
    return 0;
}

int muse_cuda_exact_gelu(float *d_x, int n) {
    int blocks = (n + 255) / 256;
    kernel_exact_gelu<<<blocks, 256, 0, g_stream>>>(d_x, n);
    return 0;
}

int muse_cuda_sigmoid_gate(float *d_out, const float *d_gate, int n) {
    int blocks = (n + 255) / 256;
    kernel_sigmoid_gate<<<blocks, 256, 0, g_stream>>>(d_out, d_gate, n);
    return 0;
}

int muse_cuda_sigmoid_gate_q8_1(
    float *d_out_f32, void *d_out_q8, const float *d_in, const float *d_gate, int n
) {
    int nb = n >> 5;
    dim3 block(32, 8);
    dim3 grid((nb + 7) / 8);
    kernel_sigmoid_gate_q8_1<<<grid, block, 0, g_stream>>>(
        d_out_f32, reinterpret_cast<BlockQ8_1 *>(d_out_q8), d_in, d_gate, nb
    );
    return 0;
}

int muse_cuda_vec_add(float *d_dst, const float *d_src, int n) {
    int blocks = (n + 255) / 256;
    kernel_vec_add<<<blocks, 256, 0, g_stream>>>(d_dst, d_src, n);
    return 0;
}

int muse_cuda_vec_scale(float *d_dst, float scale, int n) {
    int blocks = (n + 255) / 256;
    kernel_vec_scale<<<blocks, 256, 0, g_stream>>>(d_dst, scale, n);
    return 0;
}

// Online-softmax bidirectional multi-head self-attention for vision segments.
// 1 warp (32 lanes) per (query_idx, head_idx), 4 warps per block.
__global__ void kernel_vision_attn(
    float *__restrict__ out,
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    int seg_start,
    int seg_len,
    int num_heads,
    int head_dim,
    float scale
) {
    int lane = threadIdx.x;       // 0..31
    int warp_id = threadIdx.y;    // 0..3
    int i = blockIdx.x * blockDim.y + warp_id;
    int h = blockIdx.y;
    if (i >= seg_len || h >= num_heads) return;

    const int dim = num_heads * head_dim;
    const int h_off = h * head_dim;
    const float *qi = q + static_cast<size_t>(seg_start + i) * dim + h_off;
    float *oi = out + static_cast<size_t>(seg_start + i) * dim + h_off;

    // Fast register path for head_dim <= 128 (ViT-G/14 uses head_dim = 96).
    float q_reg[4];
    float acc[4];
    int n_reg = 0;
    for (int d = lane; d < head_dim; d += 32) {
        if (n_reg < 4) {
            q_reg[n_reg] = qi[d];
            acc[n_reg] = 0.0f;
            n_reg++;
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int j = 0; j < seg_len; ++j) {
        const float *kj = k + static_cast<size_t>(seg_start + j) * dim + h_off;
        const float *vj = v + static_cast<size_t>(seg_start + j) * dim + h_off;
        float dot = 0.0f;
        int r = 0;
        for (int d = lane; d < head_dim; d += 32) {
            float qv = (r < 4) ? q_reg[r++] : qi[d];
            dot += qv * kj[d];
        }
        dot = warp_reduce_sum(dot) * scale;
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        r = 0;
        for (int d = lane; d < head_dim; d += 32) {
            if (r < 4) {
                acc[r] = acc[r] * alpha + p * vj[d];
                r++;
            }
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    int r = 0;
    for (int d = lane; d < head_dim; d += 32) {
        if (r < 4) {
            oi[d] = acc[r] * inv_l;
            r++;
        }
    }
}

int muse_cuda_logit_softcap(float *d_logits, int n, float output_multiplier, float softcap) {
    int blocks = (n + 255) / 256;
    kernel_logit_softcap<<<blocks, 256, 0, g_stream>>>(d_logits, n, output_multiplier, softcap);
    return 0;
}

int muse_cuda_vision_attention(
    float *d_out,
    const float *d_q,
    const float *d_k,
    const float *d_v,
    int seg_start,
    int seg_len,
    int num_heads,
    int head_dim,
    float scale
) {
    if (seg_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > 128) {
        return -1;
    }
    dim3 block(32, 4);
    dim3 grid((seg_len + 3) / 4, num_heads);
    kernel_vision_attn<<<grid, block, 0, g_stream>>>(
        d_out, d_q, d_k, d_v, seg_start, seg_len, num_heads, head_dim, scale
    );
    return 0;
}

// Online-softmax DFlash block-parallel GQA attention:
// Each block query attends to cached target context KV `[k_start, ctx_len)` plus
// all `block_size` block KV entries (non-causal when `is_causal == 0`).
__global__ void kernel_gqa_dflash(
    float *__restrict__ out,
    const float *__restrict__ q,
    const float *__restrict__ k_blk,
    const float *__restrict__ v_blk,
    const float *__restrict__ k_cache,
    const float *__restrict__ v_cache,
    int block_size,
    int ctx_len,
    int anchor_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int capacity,
    int sliding_window,
    int is_sliding,
    int is_causal,
    float scale
) {
    int lane = threadIdx.x;
    int t_q = blockIdx.x;
    int h = blockIdx.y;
    if (t_q >= block_size || h >= num_heads) return;

    int gqa_group = num_heads / num_kv_heads;
    int kv_h = h / gqa_group;
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    const float *qt = q + static_cast<size_t>(t_q) * q_dim + h * head_dim;
    float *ot = out + static_cast<size_t>(t_q) * q_dim + h * head_dim;

    float q_reg[4];
    float acc[4];
    int n_reg = 0;
    for (int d = lane; d < head_dim; d += 32) {
        if (n_reg < 4) {
            q_reg[n_reg] = qt[d];
            acc[n_reg] = 0.0f;
            n_reg++;
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    // 1. Attend to cached context KV entries in [k_start, ctx_len)
    int q_pos = anchor_pos + t_q;
    int k_start = 0;
    if (is_sliding && q_pos >= sliding_window) {
        k_start = q_pos - sliding_window + 1;
    }
    if (k_start > ctx_len) k_start = ctx_len;

    for (int pos = k_start; pos < ctx_len; ++pos) {
        int slot = is_sliding ? (pos % capacity) : pos;
        const float *kh = k_cache + static_cast<size_t>(slot) * kv_dim + kv_h * head_dim;
        const float *vh = v_cache + static_cast<size_t>(slot) * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        int r = 0;
        for (int d = lane; d < head_dim; d += 32) {
            float qv = (r < 4) ? q_reg[r++] : qt[d];
            dot += qv * kh[d];
        }
        dot = warp_reduce_sum(dot) * scale;
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        r = 0;
        for (int d = lane; d < head_dim; d += 32) {
            if (r < 4) {
                acc[r] = acc[r] * alpha + p * vh[d];
                r++;
            }
        }
    }

    // 2. Attend to block KV entries (bidirectional unless is_causal != 0)
    int blk_end = is_causal ? (t_q + 1) : block_size;
    for (int j = 0; j < blk_end; ++j) {
        const float *kh = k_blk + static_cast<size_t>(j) * kv_dim + kv_h * head_dim;
        const float *vh = v_blk + static_cast<size_t>(j) * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        int r = 0;
        for (int d = lane; d < head_dim; d += 32) {
            float qv = (r < 4) ? q_reg[r++] : qt[d];
            dot += qv * kh[d];
        }
        dot = warp_reduce_sum(dot) * scale;
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        r = 0;
        for (int d = lane; d < head_dim; d += 32) {
            if (r < 4) {
                acc[r] = acc[r] * alpha + p * vh[d];
                r++;
            }
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    int r = 0;
    for (int d = lane; d < head_dim; d += 32) {
        if (r < 4) {
            ot[d] = acc[r] * inv_l;
            r++;
        }
    }
}

__global__ void kernel_dflash_grouped_conv(
    float *__restrict__ out,
    const float *__restrict__ x,
    const float *__restrict__ base_kernel,
    const float *__restrict__ delta,
    int block_size,
    int hidden_size,
    int group_size,
    int kernel_size,
    int base_per_channel,
    int delta_offset,
    int delta_stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = block_size * hidden_size;
    if (idx >= total) return;

    int t = idx / hidden_size;
    int c = idx - t * hidden_size;
    int g = c / group_size;
    int num_groups = hidden_size / group_size;
    const float *d_row = delta + static_cast<size_t>(t) * delta_stride + delta_offset;

    float sum = 0.0f;
    for (int j = 0; j < kernel_size; ++j) {
        if (t >= j) {
            float b = base_per_channel
                ? base_kernel[static_cast<size_t>(j) * hidden_size + c]
                : base_kernel[static_cast<size_t>(g) * kernel_size + j];
            float d = base_per_channel
                ? d_row[static_cast<size_t>(j) * num_groups + g]
                : d_row[static_cast<size_t>(g) * kernel_size + j];
            float coeff = b + d;
            sum = fmaf(coeff, x[static_cast<size_t>(t - j) * hidden_size + c], sum);
        }
    }
    out[idx] = sum;
}

int muse_cuda_gqa_dflash(
    float *d_out,
    const float *d_q,
    const float *d_k_blk,
    const float *d_v_blk,
    const float *d_k_cache,
    const float *d_v_cache,
    int block_size,
    int ctx_len,
    int anchor_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int capacity,
    int sliding_window,
    int is_sliding,
    int is_causal,
    float scale
) {
    if (block_size <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 128) {
        return -1;
    }
    dim3 block(32, 1);
    dim3 grid(block_size, num_heads);
    kernel_gqa_dflash<<<grid, block, 0, g_stream>>>(
        d_out, d_q, d_k_blk, d_v_blk, d_k_cache, d_v_cache,
        block_size, ctx_len, anchor_pos, num_heads, num_kv_heads, head_dim,
        capacity, sliding_window, is_sliding, is_causal, scale
    );
    return 0;
}

int muse_cuda_dflash_grouped_conv(
    float *d_out,
    const float *d_x,
    const float *d_base_kernel,
    const float *d_delta,
    int block_size,
    int hidden_size,
    int group_size,
    int kernel_size,
    int base_per_channel,
    int delta_offset,
    int delta_stride
) {
    int total = block_size * hidden_size;
    if (total <= 0 || group_size <= 0 || kernel_size <= 0) {
        return -1;
    }
    int blocks = (total + 255) / 256;
    kernel_dflash_grouped_conv<<<blocks, 256, 0, g_stream>>>(
        d_out, d_x, d_base_kernel, d_delta,
        block_size, hidden_size, group_size, kernel_size,
        base_per_channel, delta_offset, delta_stride
    );
    return 0;
}

} // extern "C"
