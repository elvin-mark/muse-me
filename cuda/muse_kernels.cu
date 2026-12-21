#include "muse_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// ============================================================================
// Templated Coalesced Vectorized Row Dot Products (m == 1..BM)
// ============================================================================

template <uint32_t DTYPE, int BM>
struct RowDot {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    );
};

// --- F32 ---
template <int BM>
struct RowDot<MUSE_DTYPE_F32, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        const float *wr = reinterpret_cast<const float *>(w) + row * static_cast<size_t>(k);
        int tid = warp_id * 32 + lane;
        int stride = num_warps * 32;
        if ((k & 3) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15) == 0) {
            int k4 = k >> 2;
            const float4 *wr4 = reinterpret_cast<const float4 *>(wr);
            for (int i = tid; i < k4; i += stride) {
                float4 wv = wr4[i];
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
                float wv = wr[i];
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

// --- BF16 (portable across sm_75..sm_90+ via bit shift) ---
template <int BM>
struct RowDot<MUSE_DTYPE_BF16, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        const uint16_t *wr = reinterpret_cast<const uint16_t *>(w) + row * static_cast<size_t>(k);
        int tid = warp_id * 32 + lane;
        int stride = num_warps * 32;
        if ((k & 1) == 0 && (reinterpret_cast<uintptr_t>(wr) & 3) == 0) {
            int k2 = k >> 1;
            const uint32_t *wr2 = reinterpret_cast<const uint32_t *>(wr);
            for (int i = tid; i < k2; i += stride) {
                uint32_t pair = wr2[i];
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
                float wv = bf16_u16_to_f32(wr[i]);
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

// --- F16 ---
template <int BM>
struct RowDot<MUSE_DTYPE_F16, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        const __half *wr = reinterpret_cast<const __half *>(w) + row * static_cast<size_t>(k);
        int tid = warp_id * 32 + lane;
        int stride = num_warps * 32;
        if ((k & 1) == 0 && (reinterpret_cast<uintptr_t>(wr) & 3) == 0) {
            int k2 = k >> 1;
            const __half2 *wr2 = reinterpret_cast<const __half2 *>(wr);
            for (int i = tid; i < k2; i += stride) {
                float2 wv = __half22float2(wr2[i]);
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
                float wv = __half2float(wr[i]);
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

// --- Internal Q8_0 (36B / 32 elems, 4B aligned): 8 lanes/block -> 4 blocks/warp ---
template <int BM>
struct RowDot<MUSE_DTYPE_Q8_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 5;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 36;
        int b_off = lane >> 3; // 0..3
        int sub = lane & 7;    // 0..7 (4 elems per lane)
        int step = num_warps * 4;

        for (int b = warp_id * 4 + b_off; b < nb; b += step) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 36;
            float scale = *reinterpret_cast<const float *>(blk);
            uint32_t q4 = *reinterpret_cast<const uint32_t *>(blk + 4 + sub * 4);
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

// --- Internal Q4_0 (20B / 32 elems, interleaved, 4B aligned): 4 lanes/block -> 8 blocks/warp ---
template <int BM>
struct RowDot<MUSE_DTYPE_Q4_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 5;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 20;
        int b_off = lane >> 2; // 0..7
        int sub = lane & 3;    // 0..3 (4 bytes = 8 elems per lane)
        int step = num_warps * 8;

        for (int b = warp_id * 8 + b_off; b < nb; b += step) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 20;
            float scale = *reinterpret_cast<const float *>(blk);
            uint32_t q4 = *reinterpret_cast<const uint32_t *>(blk + 4 + sub * 4);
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

// --- GGML Q8_0 (34B / 32 elems, 2B aligned): 16 lanes/block -> 2 blocks/warp ---
template <int BM>
struct RowDot<MUSE_DTYPE_GGML_Q8_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 5;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 34;
        int b_off = lane >> 4; // 0..1
        int sub = lane & 15;   // 0..15 (2 elems per lane)
        int step = num_warps * 2;

        for (int b = warp_id * 2 + b_off; b < nb; b += step) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 34;
            float scale = __half2float(*reinterpret_cast<const __half *>(blk));
            uint16_t q2 = *reinterpret_cast<const uint16_t *>(blk + 2 + sub * 2);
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

// --- GGML Q4_0 (18B / 32 elems, split-half, 2B aligned): 8 lanes/block -> 4 blocks/warp ---
template <int BM>
struct RowDot<MUSE_DTYPE_GGML_Q4_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 5;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 18;
        int b_off = lane >> 3; // 0..3
        int sub = lane & 7;    // 0..7 (2 bytes = 2 lo + 2 hi nibbles per lane)
        int step = num_warps * 4;

        for (int b = warp_id * 4 + b_off; b < nb; b += step) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 18;
            float scale = __half2float(*reinterpret_cast<const __half *>(blk));
            uint16_t q2 = *reinterpret_cast<const uint16_t *>(blk + 2 + sub * 2);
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

// --- GGML Q4_K (144B / 256 elems, 16B aligned): 32 lanes/super-block -> 1 coalesced 128B qs load ---
template <int BM>
struct RowDot<MUSE_DTYPE_GGML_Q4_K, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const float *x,
        const void *w,
        size_t row,
        int k,
        int m_active,
        int lane,
        int warp_id,
        int num_warps
    ) {
        int nb = k >> 8;
        const uint8_t *wrow = reinterpret_cast<const uint8_t *>(w) + row * static_cast<size_t>(nb) * 144;
        int chunk = lane >> 3;       // 0..3 (8 lanes per 64-elem chunk)
        int sub = lane & 7;          // 0..7 (4 bytes = 4 lo + 4 hi nibbles)
        int j0 = 2 * chunk;          // low-nibble sub-block index (0, 2, 4, 6)
        int j1 = j0 + 1;             // high-nibble sub-block index (1, 3, 5, 7)
        int x_off_lo = chunk * 64 + sub * 4;
        int x_off_hi = x_off_lo + 32;

        for (int b = warp_id; b < nb; b += num_warps) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 144;
            // All 32 lanes issue 1 coalesced 128-byte load across `qs[128]`.
            uint32_t q4 = *reinterpret_cast<const uint32_t *>(blk + 16 + lane * 4);

            // Header (16 bytes) hits L1 broadcast across the warp.
            float d = __half2float(*reinterpret_cast<const __half *>(blk));
            float dmin = __half2float(*reinterpret_cast<const __half *>(blk + 2));
            const uint8_t *sc = blk + 4;

            uint8_t s0, m0, s1, m1;
            if (j0 < 4) {
                s0 = sc[j0] & 63u;
                m0 = sc[j0 + 4] & 63u;
                s1 = sc[j1] & 63u;
                m1 = sc[j1 + 4] & 63u;
            } else {
                s0 = (sc[j0 + 4] & 0x0Fu) | ((sc[j0 - 4] >> 6) << 4);
                m0 = (sc[j0 + 4] >> 4) | ((sc[j0] >> 6) << 4);
                s1 = (sc[j1 + 4] & 0x0Fu) | ((sc[j1 - 4] >> 6) << 4);
                m1 = (sc[j1 + 4] >> 4) | ((sc[j1] >> 6) << 4);
            }
            float d1 = d * static_cast<float>(s0);
            float min1 = dmin * static_cast<float>(m0);
            float d2 = d * static_cast<float>(s1);
            float min2 = dmin * static_cast<float>(m1);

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

// 1 warp per output row, 8 warps per block (for large N). Handles BM tokens simultaneously.
template <uint32_t DTYPE, int BM>
__global__ void kernel_gemv_warp(
    float *out,
    const float *x,
    const void *w,
    const float *bias,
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
        acc,
        x + static_cast<size_t>(t_base) * k,
        w,
        static_cast<size_t>(row),
        k,
        m_active,
        threadIdx.x,
        0,
        1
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

// 4 warps per output row (split-K across warps) for small N (`n <= 512`, e.g. k_proj / v_proj).
template <uint32_t DTYPE, int BM>
__global__ void kernel_gemv_splitk(
    float *out,
    const float *x,
    const void *w,
    const float *bias,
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
    int wid = threadIdx.y; // 0..3

    RowDot<DTYPE, BM>::compute(
        acc,
        x + static_cast<size_t>(t_base) * k,
        w,
        static_cast<size_t>(row),
        k,
        m_active,
        lane,
        wid,
        4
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
            kernel_gemv_splitk<DTYPE, 1><<<grid, block>>>(d_out, d_x, d_w, d_bias, 1, n, k);
        } else {
            dim3 block(32, 8);
            dim3 grid((n + 7) / 8, 1);
            kernel_gemv_warp<DTYPE, 1><<<grid, block>>>(d_out, d_x, d_w, d_bias, 1, n, k);
        }
    } else {
        constexpr int BM = 4;
        int grid_m = (m + BM - 1) / BM;
        if (use_splitk) {
            dim3 block(32, 4);
            dim3 grid(n, grid_m);
            kernel_gemv_splitk<DTYPE, BM><<<grid, block>>>(d_out, d_x, d_w, d_bias, m, n, k);
        } else {
            dim3 block(32, 8);
            dim3 grid((n + 7) / 8, grid_m);
            kernel_gemv_warp<DTYPE, BM><<<grid, block>>>(d_out, d_x, d_w, d_bias, m, n, k);
        }
    }
}

// ============================================================================
// Norm, RoPE, KV Cache, Causal GQA Attention, and Activation Kernels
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
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            orow[i] = xr[i] * s;
        }
    } else if (mode == 1) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            orow[i] = xr[i] * inv_rms * w[i];
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            orow[i] = xr[i] * inv_rms * (1.0f + w[i]);
        }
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
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            res[i] += xr[i] * inv_rms * w[i];
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            res[i] += xr[i] * inv_rms * (1.0f + w[i]);
        }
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
    double inv_freq = 1.0 / pow(
        static_cast<double>(theta),
        static_cast<double>(2 * j) / static_cast<double>(head_dim)
    );
    double angle = static_cast<double>(pos) * inv_freq;
    float c = static_cast<float>(cos(angle));
    float s = static_cast<float>(sin(angle));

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

// Multi-warp (4 warps = 128 threads) FlashDecoding-style causal GQA attention.
// One block per `(head, query_t)`. Supports both prefill and decode, full and sliding-window,
// reading `< start_pos` from KV cache and `>= start_pos` directly from `k_cur`/`v_cur`.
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

    // Shared memory layout:
    //   float warp_acc[NUM_WARPS * head_dim]
    //   float warp_m[NUM_WARPS]
    //   float warp_l[NUM_WARPS]
    extern __shared__ float smem[];
    float *warp_acc = smem;
    float *warp_m = smem + NUM_WARPS * head_dim;
    float *warp_l = warp_m + NUM_WARPS;

    float *my_acc = warp_acc + wid * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        my_acc[d] = 0.0f;
    }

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
        for (int d = lane; d < head_dim; d += 32) {
            dot = fmaf(qh[d], kt[d], dot);
        }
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

    // Merge all NUM_WARPS partial online-softmax accumulators.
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
    return cudaSetDevice(device_id) == cudaSuccess ? 0 : -1;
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

int muse_cuda_h2d(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

int muse_cuda_d2h(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
}

int muse_cuda_d2d(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess ? 0 : -1;
}

int muse_cuda_sync(void) {
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -1;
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
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_rmsnorm(
    float *d_out, const float *d_x, const float *d_w,
    int rows, int dim, float eps, int mode, float scale
) {
    int threads = (dim <= 128) ? 128 : 256;
    kernel_rmsnorm<<<rows, threads>>>(d_out, d_x, d_w, dim, eps, mode, scale);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_rmsnorm_add(
    float *d_residual, const float *d_x, const float *d_w,
    int rows, int dim, float eps, int mode
) {
    int threads = (dim <= 128) ? 128 : 256;
    kernel_rmsnorm_add<<<rows, threads>>>(d_residual, d_x, d_w, dim, eps, mode);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_layernorm(
    float *d_out, const float *d_x, const float *d_w, const float *d_b,
    int rows, int dim, float eps
) {
    int threads = 256;
    kernel_layernorm<<<rows, threads>>>(d_out, d_x, d_w, d_b, dim, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_rope(
    float *d_vec, int seq_len, int num_heads, int head_dim,
    int start_pos, float theta, int interleaved
) {
    int total = seq_len * num_heads * (head_dim / 2);
    if (total <= 0) return 0;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    kernel_rope<<<blocks, threads>>>(d_vec, seq_len, num_heads, head_dim, start_pos, theta, interleaved);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_kv_store(
    float *d_k_cache, float *d_v_cache, const float *d_k, const float *d_v,
    int seq_len, int kv_dim, int start_pos, int capacity, int is_sliding
) {
    if (seq_len <= 0 || kv_dim <= 0) return 0;
    int t_start = (is_sliding && seq_len > capacity) ? (seq_len - capacity) : 0;
    int rows = seq_len - t_start;
    int threads = 256;
    dim3 block(threads, 1);
    dim3 grid((kv_dim + threads - 1) / threads, rows);
    kernel_kv_store<<<grid, block>>>(
        d_k_cache, d_v_cache, d_k, d_v, t_start, seq_len, kv_dim, start_pos, capacity, is_sliding
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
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
    kernel_gqa_causal<<<grid, 128, smem>>>(
        d_out, d_q, d_k, d_v, d_k_cache, d_v_cache,
        seq_len, num_heads, num_kv_heads, head_dim,
        start_pos, capacity, sliding_window, is_sliding, scale
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_swiglu(float *d_gate, const float *d_up, int n) {
    int blocks = (n + 255) / 256;
    kernel_swiglu<<<blocks, 256>>>(d_gate, d_up, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_exact_gelu(float *d_x, int n) {
    int blocks = (n + 255) / 256;
    kernel_exact_gelu<<<blocks, 256>>>(d_x, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_sigmoid_gate(float *d_out, const float *d_gate, int n) {
    int blocks = (n + 255) / 256;
    kernel_sigmoid_gate<<<blocks, 256>>>(d_out, d_gate, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_vec_add(float *d_dst, const float *d_src, int n) {
    int blocks = (n + 255) / 256;
    kernel_vec_add<<<blocks, 256>>>(d_dst, d_src, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_vec_scale(float *d_dst, float scale, int n) {
    int blocks = (n + 255) / 256;
    kernel_vec_scale<<<blocks, 256>>>(d_dst, scale, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_logit_softcap(float *d_logits, int n, float output_multiplier, float softcap) {
    int blocks = (n + 255) / 256;
    kernel_logit_softcap<<<blocks, 256>>>(d_logits, n, output_multiplier, softcap);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
