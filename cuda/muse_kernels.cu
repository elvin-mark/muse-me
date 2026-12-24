// Muse-Glimmer CUDA kernel library entry point.
// Kernel families are organized into modular headers compiled as a single translation unit.

#include "common.cuh"
#include "gemm_quant.cuh"
#include "gemm_dense.cuh"
#include "elementwise.cuh"
#include "attention.cuh"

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

int muse_cuda_quantize_q8_1(void *d_out_q8, const float *d_x, int m, int k) {
    int total_blocks = m * (k >> 5);
    dim3 block(32, 8);
    int grid = (total_blocks + 7) / 8;
    kernel_quantize_q8_1<<<grid, block, 0, g_stream>>>(
        reinterpret_cast<BlockQ8_1 *>(d_out_q8), d_x, total_blocks
    );
    return 0;
}

int muse_cuda_gemm_q8_1(
    float *d_out,
    const void *d_x_q8,
    const void *d_w,
    uint32_t w_dtype,
    const float *d_bias,
    int m,
    int n,
    int k
) {
    const BlockQ8_1 *xq = reinterpret_cast<const BlockQ8_1 *>(d_x_q8);
    switch (w_dtype) {
        case MUSE_DTYPE_Q8_0:
            launch_gemm_q8_1_typed<MUSE_DTYPE_Q8_0>(d_out, xq, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_Q4_0:
            launch_gemm_q8_1_typed<MUSE_DTYPE_Q4_0>(d_out, xq, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_GGML_Q8_0:
            launch_gemm_q8_1_typed<MUSE_DTYPE_GGML_Q8_0>(d_out, xq, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_GGML_Q4_0:
            launch_gemm_q8_1_typed<MUSE_DTYPE_GGML_Q4_0>(d_out, xq, d_w, d_bias, m, n, k);
            break;
        case MUSE_DTYPE_GGML_Q4_K:
            launch_gemm_q8_1_typed<MUSE_DTYPE_GGML_Q4_K>(d_out, xq, d_w, d_bias, m, n, k);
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

int muse_cuda_rmsnorm_q8_1_rows(
    float *d_out_f32, void *d_out_q8, const float *d_x, const float *d_w,
    int rows, int dim, float eps, int mode
) {
    kernel_rmsnorm_q8_1<<<rows, 256, 0, g_stream>>>(
        d_out_f32, reinterpret_cast<BlockQ8_1 *>(d_out_q8), d_x, d_w, dim, eps, mode
    );
    return 0;
}

int muse_cuda_argmax(uint32_t *d_out_ids, const float *d_logits, int rows, int vocab) {
    kernel_argmax_rows<<<rows, 256, 0, g_stream>>>(d_out_ids, d_logits, vocab);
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
