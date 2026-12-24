#ifndef MUSE_KERNELS_H
#define MUSE_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Matches Rust `DType` enum discriminants.
#define MUSE_DTYPE_F32       0
#define MUSE_DTYPE_F16       1
#define MUSE_DTYPE_BF16      2
#define MUSE_DTYPE_Q8_0      3
#define MUSE_DTYPE_Q4_0      4
#define MUSE_DTYPE_GGML_Q8_0 5
#define MUSE_DTYPE_GGML_Q4_0 6
#define MUSE_DTYPE_GGML_Q4_K 7

// Size in bytes of one device-side `BlockQ8_1` (32 elements: float d + float s + 32 x int8).
#define MUSE_Q8_1_BLOCK_BYTES 40

int muse_cuda_init(int device_id);
int muse_cuda_mem_info(size_t *free_bytes, size_t *total_bytes);
void *muse_cuda_malloc(size_t bytes);
void muse_cuda_free(void *ptr);
void *muse_cuda_host_alloc(size_t bytes);
void muse_cuda_host_free(void *ptr);
int muse_cuda_h2d(void *dst, const void *src, size_t bytes);
int muse_cuda_d2h(void *dst, const void *src, size_t bytes);
int muse_cuda_h2d_async(void *dst, const void *src, size_t bytes);
int muse_cuda_d2h_async(void *dst, const void *src, size_t bytes);
int muse_cuda_d2d(void *dst, const void *src, size_t bytes);
int muse_cuda_sync(void);

// CUDA Graph capture / replay on the engine's dedicated non-blocking stream.
int muse_cuda_graph_begin(void);
void *muse_cuda_graph_end(void);
int muse_cuda_graph_launch(void *graph_exec);
void muse_cuda_graph_destroy(void *graph_exec);

// General out[m, n] = x[m, k] * W[n, k]^T + bias[n] (prefill & dense decode).
int muse_cuda_gemm(
    float *d_out,
    const float *d_x,
    const void *d_w,
    uint32_t w_dtype,
    const float *d_bias,
    int m,
    int n,
    int k
);

// Fast __dp4a quantized decode GEMV (m == 1) consuming pre-quantized `BlockQ8_1` activations.
int muse_cuda_gemv_q8_1(
    float *d_out,
    const void *d_x_q8,
    const void *d_w,
    uint32_t w_dtype,
    int n,
    int k
);

// Fused 2-output __dp4a decode GEMV (e.g. MLP gate_proj + up_proj) sharing `d_x_q8`.
int muse_cuda_gemv_pair_q8_1(
    float *d_out0,
    float *d_out1,
    const void *d_x_q8,
    const void *d_w0,
    const void *d_w1,
    uint32_t w_dtype,
    int n0,
    int n1,
    int k
);

// Fused 4-output __dp4a decode GEMV (q_proj + k_proj + v_proj + attn_gate) sharing `d_x_q8`.
int muse_cuda_gemv_qkvg_q8_1(
    float *d_q,
    float *d_k,
    float *d_v,
    float *d_g,
    const void *d_x_q8,
    const void *d_wq,
    const void *d_wk,
    const void *d_wv,
    const void *d_wg,
    uint32_t w_dtype,
    int n_q,
    int n_kv,
    int k
);

// Quantize `m * k` FP32 activations into `m * (k / 32)` contiguous `BlockQ8_1` blocks.
int muse_cuda_quantize_q8_1(void *d_out_q8, const float *d_x, int m, int k);

// Batched __dp4a quantized GEMM (`m >= 1`, single weight read for up to `BM = 16` tokens).
int muse_cuda_gemm_q8_1(
    float *d_out,
    const void *d_x_q8,
    const void *d_w,
    uint32_t w_dtype,
    const float *d_bias,
    int m,
    int n,
    int k
);

// mode: 0 = weightless (multiplied by `scale`), 1 = standard (w * x), 2 = centered ((1 + w) * x)
int muse_cuda_rmsnorm(
    float *d_out,
    const float *d_x,
    const float *d_w,
    int rows,
    int dim,
    float eps,
    int mode,
    float scale
);

// Fused decode (rows == 1) RMSNorm + `BlockQ8_1` quantization (`d_out_f32` optional).
int muse_cuda_rmsnorm_q8_1(
    float *d_out_f32,
    void *d_out_q8,
    const float *d_x,
    const float *d_w,
    int dim,
    float eps,
    int mode
);

// Fused multi-row RMSNorm + `BlockQ8_1` quantization (`d_out_f32` optional).
int muse_cuda_rmsnorm_q8_1_rows(
    float *d_out_f32,
    void *d_out_q8,
    const float *d_x,
    const float *d_w,
    int rows,
    int dim,
    float eps,
    int mode
);

// Per-row GPU argmax: writes `d_out_ids[r] = argmax(d_logits[r, 0..vocab])` for `r in 0..rows`.
int muse_cuda_argmax(uint32_t *d_out_ids, const float *d_logits, int rows, int vocab);

// Fused post-norm + residual add: `d_residual[r, i] += rmsnorm(d_x[r, :], d_w, eps, mode)[i]`
int muse_cuda_rmsnorm_add(
    float *d_residual,
    const float *d_x,
    const float *d_w,
    int rows,
    int dim,
    float eps,
    int mode
);

int muse_cuda_layernorm(
    float *d_out,
    const float *d_x,
    const float *d_w,
    const float *d_b,
    int rows,
    int dim,
    float eps
);

// Rotary positional embedding supporting NeoX (`interleaved == 0`) and llama.cpp (`interleaved == 1`).
int muse_cuda_rope(
    float *d_vec,
    int seq_len,
    int num_heads,
    int head_dim,
    int start_pos,
    float theta,
    int interleaved
);

// Fused decode (seq_len == 1): Q-norm + K-norm + FP32 RoPE + KV-cache store reading `*d_pos`.
int muse_cuda_qknorm_rope_kvstore_decode(
    float *d_q,
    float *d_k,
    const float *d_v,
    const float *d_wq_norm,
    const float *d_wk_norm,
    float *d_k_cache,
    float *d_v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float eps,
    float qk_scale,
    const int32_t *d_pos,
    float theta,
    int interleaved,
    int capacity,
    int is_sliding
);

// Store `seq_len` new K/V rows into the layer's GPU KV cache (ring buffer if `is_sliding != 0`).
int muse_cuda_kv_store(
    float *d_k_cache,
    float *d_v_cache,
    const float *d_k,
    const float *d_v,
    int seq_len,
    int kv_dim,
    int start_pos,
    int capacity,
    int is_sliding
);

// Causal GQA attention for prefill (`seq_len >= 1`).
int muse_cuda_gqa_causal(
    float *d_out,
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_k_cache,
    const float *d_v_cache,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int capacity,
    int sliding_window,
    int is_sliding,
    float scale
);

// CUDA-Graph-friendly causal GQA decode (`seq_len == 1`) reading `q_pos = *d_pos`.
int muse_cuda_gqa_decode_dpos(
    float *d_out,
    const float *d_q,
    const float *d_k_cache,
    const float *d_v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int32_t *d_pos,
    int capacity,
    int sliding_window,
    int is_sliding,
    float scale
);

int muse_cuda_swiglu(float *d_gate, const float *d_up, int n);
int muse_cuda_swiglu_q8_1(float *d_out_f32, void *d_out_q8, const float *d_gate, const float *d_up, int n);
int muse_cuda_exact_gelu(float *d_x, int n);
int muse_cuda_sigmoid_gate(float *d_out, const float *d_gate, int n);
int muse_cuda_sigmoid_gate_q8_1(float *d_out_f32, void *d_out_q8, const float *d_in, const float *d_gate, int n);
int muse_cuda_vec_add(float *d_dst, const float *d_src, int n);
int muse_cuda_vec_scale(float *d_dst, float scale, int n);
int muse_cuda_logit_softcap(float *d_logits, int n, float output_multiplier, float softcap);

// Bidirectional multi-head self-attention for a contiguous vision segment [seg_start, seg_start + seg_len).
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
);

// DFlash / DFlash-2 block-parallel GQA attention over cached context KV + current block KV.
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
);

// DFlash-2 causal dynamic grouped depthwise convolution across `block_size` tokens.
// When `base_per_channel != 0`, `d_base_kernel` is `[kernel_size, hidden_size]`;
// otherwise it is `[num_groups, kernel_size]`.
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
);

#ifdef __cplusplus
}
#endif

#endif // MUSE_KERNELS_H
