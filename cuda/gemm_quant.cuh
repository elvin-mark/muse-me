#pragma once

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
// Batched __dp4a Quantized GEMM (`M > 1`, single weight read for up to BM=16!)
// ============================================================================

__global__ void kernel_quantize_q8_1(
    BlockQ8_1 *__restrict__ out_q8,
    const float *__restrict__ x,
    int total_blocks
) {
    int b = blockIdx.x * static_cast<int>(blockDim.y) + threadIdx.y;
    if (b >= total_blocks) return;
    int lane = threadIdx.x;
    float v = x[static_cast<size_t>(b) * 32 + lane];
    warp_quantize_q8_1(v, out_q8 + b, lane);
}

template <uint32_t DTYPE, int BM>
struct RowDotQ8_1Batch {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane
    );
};

// --- Batched GGML Q4_K: loads & unpacks each 144B super-block ONCE across BM tokens ---
template <int BM>
struct RowDotQ8_1Batch<MUSE_DTYPE_GGML_Q4_K, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane
    ) {
        int nb = k >> 8;
        int nb_q8 = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 144;
        const uint8_t *__restrict__ wrow = reinterpret_cast<const uint8_t *>(w) + row * row_bytes;

        int sb_off = lane >> 4;
        int sub_lane = lane & 15;
        int chunk = sub_lane >> 2;
        int off = (sub_lane & 3) * 8;
        int shift = (chunk & 1) * 16;
        bool add_min = ((sub_lane & 3) == 0);

        for (int b = sb_off; b < nb; b += 2) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 144;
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

            float ds0 = d * static_cast<float>(s0);
            float ds1 = d * static_cast<float>(s1);
            float dm0 = -dmin * static_cast<float>(m0);
            float dm1 = -dmin * static_cast<float>(m1);

            int wlo_x = static_cast<int>(q8.x & 0x0F0F0F0Fu);
            int wlo_y = static_cast<int>(q8.y & 0x0F0F0F0Fu);
            int whi_x = static_cast<int>((q8.x >> 4) & 0x0F0F0F0Fu);
            int whi_y = static_cast<int>((q8.y >> 4) & 0x0F0F0F0Fu);

            int q8_base = b * 8 + 2 * chunk;

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    const BlockQ8_1 &xb0 = x_q8[static_cast<size_t>(t) * nb_q8 + q8_base];
                    const BlockQ8_1 &xb1 = x_q8[static_cast<size_t>(t) * nb_q8 + q8_base + 1];
                    int2 xlo = *reinterpret_cast<const int2 *>(xb0.qs + off);
                    int2 xhi = *reinterpret_cast<const int2 *>(xb1.qs + off);

                    int dot_lo = __dp4a(wlo_x, xlo.x, 0);
                    dot_lo = __dp4a(wlo_y, xlo.y, dot_lo);
                    int dot_hi = __dp4a(whi_x, xhi.x, 0);
                    dot_hi = __dp4a(whi_y, xhi.y, dot_hi);

                    float res = fmaf(
                        ds0 * xb0.d,
                        static_cast<float>(dot_lo),
                        (ds1 * xb1.d) * static_cast<float>(dot_hi)
                    );
                    if (add_min) {
                        res = fmaf(dm0, xb0.s, fmaf(dm1, xb1.s, res));
                    }
                    acc[t] += res;
                }
            }
        }
    }
};

// --- Batched GGML Q4_0 ---
template <int BM>
struct RowDotQ8_1Batch<MUSE_DTYPE_GGML_Q4_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane
    ) {
        int nb = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 18;
        const uint8_t *__restrict__ wrow = reinterpret_cast<const uint8_t *>(w) + row * row_bytes;
        int b_off = lane >> 2;
        int sub = lane & 3;

        for (int b = b_off; b < nb; b += 8) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 18;
            float scale = __half2float(__ldg(reinterpret_cast<const __half *>(blk)));
            uint32_t q4 = load_u32_align2(blk + 2 + sub * 4);
            int wlo = static_cast<int>(q4 & 0x0F0F0F0Fu);
            int whi = static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu);

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    const BlockQ8_1 &xb = x_q8[static_cast<size_t>(t) * nb + b];
                    int xlo = *reinterpret_cast<const int *>(xb.qs + sub * 4);
                    int xhi = *reinterpret_cast<const int *>(xb.qs + 16 + sub * 4);
                    int dot = __dp4a(wlo, xlo, 0);
                    dot = __dp4a(whi, xhi, dot);
                    float val = xb.d * static_cast<float>(dot);
                    if (sub == 0) val = fmaf(-8.0f, xb.s, val);
                    acc[t] = fmaf(scale, val, acc[t]);
                }
            }
        }
    }
};

// --- Batched Internal Q4_0 ---
template <int BM>
struct RowDotQ8_1Batch<MUSE_DTYPE_Q4_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane
    ) {
        int nb = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 20;
        const uint8_t *__restrict__ wrow = reinterpret_cast<const uint8_t *>(w) + row * row_bytes;
        int b_off = lane >> 2;
        int sub = lane & 3;

        for (int b = b_off; b < nb; b += 8) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 20;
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

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    const BlockQ8_1 &xb = x_q8[static_cast<size_t>(t) * nb + b];
                    int2 xv = *reinterpret_cast<const int2 *>(xb.qs + sub * 8);
                    int dot = __dp4a(w_a, xv.x, 0);
                    dot = __dp4a(w_b, xv.y, dot);
                    float val = xb.d * static_cast<float>(dot);
                    if (sub == 0) val = fmaf(-8.0f, xb.s, val);
                    acc[t] = fmaf(scale, val, acc[t]);
                }
            }
        }
    }
};

// --- Batched GGML Q8_0 ---
template <int BM>
struct RowDotQ8_1Batch<MUSE_DTYPE_GGML_Q8_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane
    ) {
        int nb = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 34;
        const uint8_t *__restrict__ wrow = reinterpret_cast<const uint8_t *>(w) + row * row_bytes;
        int b_off = lane >> 2;
        int sub = lane & 3;

        for (int b = b_off; b < nb; b += 8) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 34;
            float scale = __half2float(__ldg(reinterpret_cast<const __half *>(blk)));
            int w_a = static_cast<int>(load_u32_align2(blk + 2 + sub * 8));
            int w_b = static_cast<int>(load_u32_align2(blk + 6 + sub * 8));

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    const BlockQ8_1 &xb = x_q8[static_cast<size_t>(t) * nb + b];
                    int2 xv = *reinterpret_cast<const int2 *>(xb.qs + sub * 8);
                    int dot = __dp4a(w_a, xv.x, 0);
                    dot = __dp4a(w_b, xv.y, dot);
                    acc[t] = fmaf(scale * xb.d, static_cast<float>(dot), acc[t]);
                }
            }
        }
    }
};

// --- Batched Internal Q8_0 ---
template <int BM>
struct RowDotQ8_1Batch<MUSE_DTYPE_Q8_0, BM> {
    __device__ __forceinline__ static void compute(
        float (&acc)[BM],
        const BlockQ8_1 *__restrict__ x_q8,
        const void *__restrict__ w,
        size_t row,
        int k,
        int m_active,
        int lane
    ) {
        int nb = k >> 5;
        size_t row_bytes = static_cast<size_t>(nb) * 36;
        const uint8_t *__restrict__ wrow = reinterpret_cast<const uint8_t *>(w) + row * row_bytes;
        int b_off = lane >> 2;
        int sub = lane & 3;

        for (int b = b_off; b < nb; b += 8) {
            const uint8_t *blk = wrow + static_cast<size_t>(b) * 36;
            float scale = __ldg(reinterpret_cast<const float *>(blk));
            int w_a = static_cast<int>(__ldg(reinterpret_cast<const uint32_t *>(blk + 4 + sub * 8)));
            int w_b = static_cast<int>(__ldg(reinterpret_cast<const uint32_t *>(blk + 8 + sub * 8)));

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < m_active) {
                    const BlockQ8_1 &xb = x_q8[static_cast<size_t>(t) * nb + b];
                    int2 xv = *reinterpret_cast<const int2 *>(xb.qs + sub * 8);
                    int dot = __dp4a(w_a, xv.x, 0);
                    dot = __dp4a(w_b, xv.y, dot);
                    acc[t] = fmaf(scale * xb.d, static_cast<float>(dot), acc[t]);
                }
            }
        }
    }
};

// 1 warp = 1 output row × up to BM tokens (4 warps/block = 4 rows/block).
template <uint32_t DTYPE, int BM>
__global__ void kernel_gemm_q8_1(
    float *__restrict__ out,
    const BlockQ8_1 *__restrict__ d_x_q8,
    const void *__restrict__ w,
    const float *__restrict__ bias,
    int m,
    int n,
    int k
) {
    int row = blockIdx.x * static_cast<int>(blockDim.y) + threadIdx.y;
    if (row >= n) return;
    int m0 = blockIdx.y * BM;
    int m_active = m - m0;
    if (m_active > BM) m_active = BM;
    if (m_active <= 0) return;

    int nb_q8 = k >> 5;
    const BlockQ8_1 *x_tile = d_x_q8 + static_cast<size_t>(m0) * nb_q8;

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    RowDotQ8_1Batch<DTYPE, BM>::compute(acc, x_tile, w, static_cast<size_t>(row), k, m_active, threadIdx.x);

    float bval = bias ? bias[row] : 0.0f;
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (t < m_active) {
            float v = warp_reduce_sum(acc[t]);
            if (threadIdx.x == 0) {
                out[static_cast<size_t>(m0 + t) * n + row] = v + bval;
            }
        }
    }
}

template <uint32_t DTYPE>
static void launch_gemm_q8_1_typed(
    float *d_out,
    const BlockQ8_1 *d_x_q8,
    const void *d_w,
    const float *d_bias,
    int m,
    int n,
    int k
) {
    dim3 block(32, 4);
    int gx = (n + 3) / 4;
    if (m <= 4) {
        dim3 grid(gx, 1);
        kernel_gemm_q8_1<DTYPE, 4><<<grid, block, 0, g_stream>>>(d_out, d_x_q8, d_w, d_bias, m, n, k);
    } else if (m <= 8) {
        dim3 grid(gx, 1);
        kernel_gemm_q8_1<DTYPE, 8><<<grid, block, 0, g_stream>>>(d_out, d_x_q8, d_w, d_bias, m, n, k);
    } else {
        dim3 grid(gx, (m + 15) / 16);
        kernel_gemm_q8_1<DTYPE, 16><<<grid, block, 0, g_stream>>>(d_out, d_x_q8, d_w, d_bias, m, n, k);
    }
}

