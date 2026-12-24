#pragma once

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

