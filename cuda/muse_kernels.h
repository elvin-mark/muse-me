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

int muse_cuda_init(int device_id);
void *muse_cuda_malloc(size_t bytes);
void muse_cuda_free(void *ptr);
int muse_cuda_h2d(void *dst, const void *src, size_t bytes);
int muse_cuda_d2h(void *dst, const void *src, size_t bytes);
int muse_cuda_sync(void);

// out[m, n] = x[m, k] * W[n, k]^T + bias[n] (bias may be NULL)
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

// mode: 0 = weightless, 1 = standard (w * x), 2 = centered ((1 + w) * x)
int muse_cuda_rmsnorm(
    float *d_out,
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

int muse_cuda_rope_neox(
    float *d_vec,
    int seq_len,
    int num_heads,
    int head_dim,
    int start_pos,
    float theta
);

int muse_cuda_gqa_step(
    float *d_out,
    const float *d_q,
    const float *d_k_cache,
    const float *d_v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int kv_len,
    float scale
);

int muse_cuda_swiglu(float *d_gate, const float *d_up, int n);
int muse_cuda_exact_gelu(float *d_x, int n);
int muse_cuda_sigmoid_gate(float *d_out, const float *d_gate, int n);
int muse_cuda_vec_add(float *d_dst, const float *d_src, int n);
int muse_cuda_vec_scale(float *d_dst, float scale, int n);
int muse_cuda_logit_softcap(float *d_logits, int n, float output_multiplier, float softcap);

#ifdef __cplusplus
}
#endif

#endif // MUSE_KERNELS_H
