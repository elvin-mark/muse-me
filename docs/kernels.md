# CPU SIMD & CUDA Compute Kernels

## CPU Backend (`src/kernels/cpu.rs`, `simd_x86.rs`, `simd_arm.rs`)

- **Runtime SIMD Dispatch**: Detects `AVX2 + FMA` and `F16C` on `x86_64`, `NEON` on `aarch64`, and falls back cleanly to portable scalar kernels elsewhere.
- **4-Row Unrolled Decode GEMV**: Autoregressive decoding (`m == 1`) is memory-bandwidth bound. For `F32` and `BF16` weights on `x86_64`, `gemv_4rows_*_avx2` loads each activation vector once and accumulates four output rows simultaneously using FMA instructions, cutting activation L1 traffic by 4x.
- **Zero-Copy On-the-Fly BF16/F16/Q8_0/Q4_0 Decoding**:
  - `BF16` weights widen in registers (`_mm256_cvtepu16_epi32` + `_mm256_slli_epi32(16)`).
  - `F16` weights use hardware `F16C` (`_mm256_cvtph_ps`).
  - `Q8_0` (`dot_q8_0_avx2`, `dot_ggml_q8_0_avx2`) widens 32 signed 8-bit weights per block directly into FMA accumulators (both `f32`-scale `.muse` and `f16`-scale GGML layouts).
  - `Q4_0` (`dot_q4_0_avx2`, `dot_ggml_q4_0_avx2`) unpacks 16 packed bytes into 32 signed 4-bit nibbles via SIMD and accumulates with FMA (supporting both interleaved `.muse` and split-half GGML layouts), plus `Q4_K` super-block decoding.
- **Persistent Thread Pool (`src/threadpool.rs`)**: Spawns worker threads once at model load and partitions output rows across threads with minimal synchronization overhead.
- **Zero-Allocation Hot Loop**: `DecoderScratch` and `KvCache` buffers are allocated once per `InferenceSession` and reused across all decode steps.
- **Precomputed RoPE Tables**: `cos`/`sin` tables are computed once per unique `rope_theta` at load time, avoiding `pow`/`sin`/`cos` during inference.

## CUDA Backend (`cuda/muse_kernels.cu`, `src/kernels/cuda.rs`)

Compiled conditionally with `--features cuda` via `build.rs` (`nvcc -O3 --use_fast_math -std=c++17`):

- **`kernel_gemv`**: Warp-per-row (`__shfl_down_sync` reduction) GEMV supporting `F32`, `F16`, and `BF16` weights.
- **`kernel_gemm_tiled`**: 16×16 shared-memory tiled GEMM for batched prefill (`m > 1`).
- **`kernel_rmsnorm` / `kernel_layernorm`**: Block-level warp-reduced norms supporting weightless, standard, and centered `(1 + w)` modes.
- **`kernel_rope_neox`**: Element-parallel NeoX rotary embedding kernel.
- **`kernel_gqa_step`**: Online-softmax FlashAttention-style GQA decode kernel (one block per Q head, shared-memory accumulator).
- **Fused Elementwise Kernels**: `kernel_swiglu`, `kernel_exact_gelu`, `kernel_sigmoid_gate`, `kernel_vec_add`, `kernel_vec_scale`, and `kernel_logit_softcap`.

### Building & Running on a CUDA Machine

```bash
# Default sm_80 (Ampere); override CUDA_ARCH for Ada (sm_89) or Hopper (sm_90)
CUDA_ARCH=sm_89 cargo build --release --features cuda

./target/release/muse-me run --model /path/to/model --device cuda:0 --prompt "Hello!"
```
