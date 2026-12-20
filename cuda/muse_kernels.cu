#include "muse_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float load_weight(
    const void *w,
    uint32_t dtype,
    size_t row,
    int col,
    int k
) {
    if (dtype == MUSE_DTYPE_F32) {
        return reinterpret_cast<const float *>(w)[row * static_cast<size_t>(k) + col];
    } else if (dtype == MUSE_DTYPE_BF16) {
        return __bfloat162float(
            reinterpret_cast<const __nv_bfloat16 *>(w)[row * static_cast<size_t>(k) + col]
        );
    } else if (dtype == MUSE_DTYPE_F16) {
        return __half2float(
            reinterpret_cast<const __half *>(w)[row * static_cast<size_t>(k) + col]
        );
    } else if (dtype == MUSE_DTYPE_Q8_0) {
        size_t blocks_per_row = static_cast<size_t>(k >> 5);
        size_t blk_idx = row * blocks_per_row + static_cast<size_t>(col >> 5);
        const uint8_t *blk = reinterpret_cast<const uint8_t *>(w) + blk_idx * 36;
        float scale = *reinterpret_cast<const float *>(blk);
        int8_t q = static_cast<int8_t>(blk[4 + (col & 31)]);
        return scale * static_cast<float>(q);
    } else if (dtype == MUSE_DTYPE_Q4_0) {
        size_t blocks_per_row = static_cast<size_t>(k >> 5);
        size_t blk_idx = row * blocks_per_row + static_cast<size_t>(col >> 5);
        const uint8_t *blk = reinterpret_cast<const uint8_t *>(w) + blk_idx * 20;
        float scale = *reinterpret_cast<const float *>(blk);
        int in_blk = col & 31;
        uint8_t packed = blk[4 + (in_blk >> 1)];
        int nib = (in_blk & 1) ? static_cast<int>(packed >> 4) : static_cast<int>(packed & 0x0F);
        return scale * static_cast<float>(nib - 8);
    } else if (dtype == MUSE_DTYPE_GGML_Q8_0) {
        size_t blocks_per_row = static_cast<size_t>(k >> 5);
        size_t blk_idx = row * blocks_per_row + static_cast<size_t>(col >> 5);
        const uint8_t *blk = reinterpret_cast<const uint8_t *>(w) + blk_idx * 34;
        float scale = __half2float(*reinterpret_cast<const __half *>(blk));
        int8_t q = static_cast<int8_t>(blk[2 + (col & 31)]);
        return scale * static_cast<float>(q);
    } else if (dtype == MUSE_DTYPE_GGML_Q4_0) {
        size_t blocks_per_row = static_cast<size_t>(k >> 5);
        size_t blk_idx = row * blocks_per_row + static_cast<size_t>(col >> 5);
        const uint8_t *blk = reinterpret_cast<const uint8_t *>(w) + blk_idx * 18;
        float scale = __half2float(*reinterpret_cast<const __half *>(blk));
        int in_blk = col & 31;
        uint8_t packed = blk[2 + (in_blk & 15)];
        int nib = (in_blk < 16) ? static_cast<int>(packed & 0x0F) : static_cast<int>(packed >> 4);
        return scale * static_cast<float>(nib - 8);
    } else if (dtype == MUSE_DTYPE_GGML_Q4_K) {
        size_t blocks_per_row = static_cast<size_t>(k >> 8);
        size_t blk_idx = row * blocks_per_row + static_cast<size_t>(col >> 8);
        const uint8_t *blk = reinterpret_cast<const uint8_t *>(w) + blk_idx * 144;
        float d = __half2float(*reinterpret_cast<const __half *>(blk));
        float dmin = __half2float(*reinterpret_cast<const __half *>(blk + 2));
        const uint8_t *scales = blk + 4;
        const uint8_t *qs = blk + 16;
        int in_blk = col & 255;
        int chunk = in_blk >> 6;
        int rem = in_blk & 63;
        int j = (rem < 32) ? (2 * chunk) : (2 * chunk + 1);
        uint8_t sc = (j < 4) ? (scales[j] & 63) : ((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4));
        uint8_t m = (j < 4) ? (scales[j + 4] & 63) : ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
        uint8_t byte = qs[chunk * 32 + (rem & 31)];
        int nib = (rem < 32) ? static_cast<int>(byte & 0x0F) : static_cast<int>(byte >> 4);
        return d * static_cast<float>(sc) * static_cast<float>(nib) - dmin * static_cast<float>(m);
    }
    return 0.0f;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// One warp per output row for decode (m == 1) GEMV.
__global__ void kernel_gemv(
    float *out,
    const float *x,
    const void *w,
    uint32_t w_dtype,
    const float *bias,
    int n,
    int k
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;

    int lane = threadIdx.x;
    float acc = 0.0f;
    for (int i = lane; i < k; i += 32) {
        acc += x[i] * load_weight(w, w_dtype, static_cast<size_t>(row), i, k);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[row] = acc + (bias ? bias[row] : 0.0f);
    }
}

// Tiled GEMM for prefill (m > 1): out[m, n] = x[m, k] * W[n, k]^T + bias[n].
constexpr int TILE = 16;

__global__ void kernel_gemm_tiled(
    float *out,
    const float *x,
    const void *w,
    uint32_t w_dtype,
    const float *bias,
    int m,
    int n,
    int k
) {
    __shared__ float tile_x[TILE][TILE];
    __shared__ float tile_w[TILE][TILE];

    int row_m = blockIdx.y * TILE + threadIdx.y;
    int col_n = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    for (int t = 0; t < (k + TILE - 1) / TILE; ++t) {
        int kx = t * TILE + threadIdx.x;
        int kw = t * TILE + threadIdx.y;

        tile_x[threadIdx.y][threadIdx.x] =
            (row_m < m && kx < k) ? x[static_cast<size_t>(row_m) * k + kx] : 0.0f;
        tile_w[threadIdx.y][threadIdx.x] =
            (col_n < n && kw < k) ? load_weight(w, w_dtype, static_cast<size_t>(col_n), kw, k) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < TILE; ++i) {
            acc += tile_x[threadIdx.y][i] * tile_w[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row_m < m && col_n < n) {
        out[static_cast<size_t>(row_m) * n + col_n] = acc + (bias ? bias[col_n] : 0.0f);
    }
}

__global__ void kernel_rmsnorm(
    float *out,
    const float *x,
    const float *w,
    int dim,
    float eps,
    int mode
) {
    int row = blockIdx.x;
    const float *xr = x + static_cast<size_t>(row) * dim;
    float *orow = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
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
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i] * inv_rms;
        if (mode == 1) {
            v *= w[i];
        } else if (mode == 2) {
            v *= (1.0f + w[i]);
        }
        orow[i] = v;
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
        var += d * d;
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

__global__ void kernel_rope_neox(
    float *vec,
    int seq_len,
    int num_heads,
    int head_dim,
    int start_pos,
    float theta
) {
    int half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * half;
    if (idx >= total) return;

    int j = idx % half;
    int tmp = idx / half;
    int h = tmp % num_heads;
    int t = tmp / num_heads;

    int pos = start_pos + t;
    double inv_freq = 1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * j) / static_cast<double>(head_dim));
    double angle = static_cast<double>(pos) * inv_freq;
    float c = static_cast<float>(cos(angle));
    float s = static_cast<float>(sin(angle));

    float *vh = vec + (static_cast<size_t>(t) * num_heads + h) * head_dim;
    float x0 = vh[j];
    float x1 = vh[j + half];
    vh[j] = x0 * c - x1 * s;
    vh[j + half] = x1 * c + x0 * s;
}

// Online-softmax FlashAttention-style GQA decode kernel (one block per Q head).
__global__ void kernel_gqa_step(
    float *out,
    const float *q,
    const float *k_cache,
    const float *v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int kv_len,
    float scale
) {
    int h = blockIdx.x;
    if (h >= num_heads) return;
    int kv_h = h / (num_heads / num_kv_heads);
    int kv_dim = num_kv_heads * head_dim;

    const float *qh = q + h * head_dim;
    float *oh = out + h * head_dim;

    extern __shared__ float smem[];
    float *acc = smem; // [head_dim]

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        acc[d] = 0.0f;
    }
    __syncthreads();

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int t = 0; t < kv_len; ++t) {
        const float *kt = k_cache + static_cast<size_t>(t) * kv_dim + kv_h * head_dim;
        const float *vt = v_cache + static_cast<size_t>(t) * kv_dim + kv_h * head_dim;

        float dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dot += qh[d] * kt[d];
        }
        dot = warp_reduce_sum(dot);
        __shared__ float s_dot;
        if (threadIdx.x == 0) s_dot = dot * scale;
        __syncthreads();
        float s = s_dot;

        float m_new = fmaxf(m_i, s);
        float alpha = expf(m_i - m_new);
        float p = expf(s - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            acc[d] = acc[d] * alpha + p * vt[d];
        }
        __syncthreads();
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        oh[d] = acc[d] * inv_l;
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

void *muse_cuda_malloc(size_t bytes) {
    void *ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

void muse_cuda_free(void *ptr) {
    if (ptr) cudaFree(ptr);
}

int muse_cuda_h2d(void *dst, const void *src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

int muse_cuda_d2h(void *dst, const void *src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
}

int muse_cuda_sync(void) {
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -1;
}

int muse_cuda_gemm(
    float *d_out, const float *d_x, const void *d_w, uint32_t w_dtype,
    const float *d_bias, int m, int n, int k
) {
    if (m == 1) {
        dim3 block(32, 8);
        dim3 grid((n + 7) / 8);
        kernel_gemv<<<grid, block>>>(d_out, d_x, d_w, w_dtype, d_bias, n, k);
    } else {
        dim3 block(TILE, TILE);
        dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
        kernel_gemm_tiled<<<grid, block>>>(d_out, d_x, d_w, w_dtype, d_bias, m, n, k);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_rmsnorm(float *d_out, const float *d_x, const float *d_w, int rows, int dim, float eps, int mode) {
    int threads = 256;
    kernel_rmsnorm<<<rows, threads>>>(d_out, d_x, d_w, dim, eps, mode);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_layernorm(float *d_out, const float *d_x, const float *d_w, const float *d_b, int rows, int dim, float eps) {
    int threads = 256;
    kernel_layernorm<<<rows, threads>>>(d_out, d_x, d_w, d_b, dim, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_rope_neox(float *d_vec, int seq_len, int num_heads, int head_dim, int start_pos, float theta) {
    int total = seq_len * num_heads * (head_dim / 2);
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    kernel_rope_neox<<<blocks, threads>>>(d_vec, seq_len, num_heads, head_dim, start_pos, theta);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int muse_cuda_gqa_step(
    float *d_out, const float *d_q, const float *d_k_cache, const float *d_v_cache,
    int num_heads, int num_kv_heads, int head_dim, int kv_len, float scale
) {
    size_t smem = static_cast<size_t>(head_dim) * sizeof(float);
    kernel_gqa_step<<<num_heads, 32, smem>>>(
        d_out, d_q, d_k_cache, d_v_cache, num_heads, num_kv_heads, head_dim, kv_len, scale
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
