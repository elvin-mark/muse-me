#pragma once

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

// Fused multi-row RMSNorm + `BlockQ8_1` quantization (grid = rows, block = 8 warps = 256 threads).
__global__ void kernel_rmsnorm_q8_1(
    float *__restrict__ out_f32,
    BlockQ8_1 *__restrict__ out_q8,
    const float *__restrict__ x,
    const float *__restrict__ w,
    int dim,
    float eps,
    int mode
) {
    int row = blockIdx.x;
    const float *xr = x + static_cast<size_t>(row) * dim;
    float *orow = out_f32 ? (out_f32 + static_cast<size_t>(row) * dim) : nullptr;
    int nb = dim >> 5;
    BlockQ8_1 *oq8 = out_q8 ? (out_q8 + static_cast<size_t>(row) * nb) : nullptr;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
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
    for (int b = wid; b < nb; b += num_warps) {
        int idx = b * 32 + lane;
        float v = xr[idx] * inv_rms;
        if (mode == 1) {
            v *= w[idx];
        } else if (mode == 2) {
            v *= (1.0f + w[idx]);
        }
        if (orow) orow[idx] = v;
        if (oq8) warp_quantize_q8_1(v, oq8 + b, lane);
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

// Per-row GPU argmax: 1 block (256 threads = 8 warps) per row -> writes `out_ids[row]`.
__global__ void kernel_argmax_rows(
    uint32_t *__restrict__ out_ids,
    const float *__restrict__ logits,
    int vocab
) {
    int row = blockIdx.x;
    const float *r = logits + static_cast<size_t>(row) * vocab;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = r[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e30f;
        int idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_ids[row] = static_cast<uint32_t>(idx);
        }
    }
}

} // namespace

