#pragma once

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

