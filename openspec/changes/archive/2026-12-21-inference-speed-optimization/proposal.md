# Proposal: High-Throughput CPU & CUDA Inference Optimization

## Why

Real-world inference of `Muse-Glimmer-1.5-30B` Q4 checkpoints currently reaches ~0.5 tok/s on CPU and ~2.5 tok/s on CUDA GPUs, compared to ~30 tok/s in `llama.cpp` on the same hardware. Profiling the engine reveals structural bottlenecks on both backends:

1. **CUDA backend**:
   - `kernel_gemv` calls a runtime-branched scalar `load_weight()` one element at a time per thread, causing uncoalesced 1-byte loads and 32×–256× redundant scale/header decoding on `Q4_K`/`Q4_0`/`Q8_0`.
   - Only `muse_cuda_gemm` is invoked from Rust, resulting in 417 synchronous `H2D + launch + cudaDeviceSynchronize() + D2H` round-trips per token while all norms, QK-norm, RoPE, KV cache, GQA attention, SwiGLU, sigmoid gating, and logit softcapping run single-threaded on CPU.
   - When a model exceeds VRAM capacity, `CudaBackend::gemm` calls `st.weights.clear()`, thrashing the entire weight cache on every token.
   - `build.rs` hardcodes a single `sm_80` architecture unless overridden, and CLI timing conflates lazy VRAM upload + prefill with decode throughput.

2. **CPU backend**:
   - Quantized kernels (`Q4_K`, `Q4_0`, `Q8_0`, `GgmlQ4K`, `GgmlQ4_0`, `GgmlQ8_0`) widen weights to FP32 on every row instead of quantizing activations once (`Q8_0`/`Q8_K`) and using integer SIMD dot products (`maddubs`/`dpbusd` on x86_64, `vdotq_s32`/NEON on aarch64).
   - ARM64 (`aarch64`) has no quantized SIMD kernels at all and falls back to scalar loops.
   - 4-row unrolling only exists for `F32`/`BF16`, leaving quantized decode single-row and prefill re-dequantizing each weight row `m` times.
   - `ThreadPool::parallel_for` uses Mutex + Condvar (`futex`) wakeups on every GEMM (417×/token), non-GEMM decoder ops are single-threaded, layer tensor lookups re-allocate `String` keys on every token, and `mmap` omits `madvise` hints.

## What Changes

- **Portable, architecture-agnostic CUDA overhaul** (`cuda/muse_kernels.cu`, `cuda/muse_kernels.h`, `src/kernels/cuda.rs`, `build.rs`, `src/model/decoder.rs`, `src/model/mod.rs`):
  - Replace scalar `load_weight` GEMV with templated, coalesced, vectorized block-wise CUDA GEMV kernels for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `GgmlQ8_0`, `GgmlQ4_0`, and `GgmlQ4K` with warp-level header sharing and multi-warp split-K for small-`N` projections (`k_proj`, `v_proj`).
  - Add block-vectorized register-tiled prefill GEMM (`m > 1`) reusing unpacked weights across multiple tokens.
  - Wire up a **full GPU-resident decoder forward pass**: GPU-resident layer norms, fused RMSNorm+residual, QK-norm, NeoX & interleaved RoPE, GPU-resident hybrid sliding-window/full KV cache, causal GQA prefill & FlashDecoding-style decode kernels, sigmoid gate, SwiGLU, and logit softcap — eliminating all intermediate CPU↔GPU copies and `cudaDeviceSynchronize()` barriers (1 H2D + 1 D2H per token).
  - Replace `st.weights.clear()` thrashing with automatic VRAM-budgeted layer pre-uploading (`cudaMemGetInfo`) and clean hybrid CPU fallback for any layers that exceed VRAM, plus portable multi-architecture `nvcc` compilation in `build.rs`.
- **Portable CPU overhaul** (`src/tensor.rs`, `src/kernels/simd_x86.rs`, `src/kernels/simd_arm.rs`, `src/kernels/cpu.rs`, `src/threadpool.rs`, `src/mmap.rs`, `src/model/decoder.rs`, `src/model/sampler.rs`, `src/cli.rs`):
  - Add per-GEMV activation quantization (`BlockQ8_0Act` for Q8_0/Q4_0 and `BlockQ8KAct` with precomputed `bsums` for Q4_K) and fast `f16` lookup conversion.
  - Implement 4-row unrolled integer SIMD GEMV (`m == 1`) and 4-token × 4-row tiled prefill GEMM (`m > 1`) for all quantized formats across **x86_64 (`AVX2+FMA`, `AVX-512 VNNI`)** and **aarch64 (`NEON`, `NEON+dotprod`)**.
  - Upgrade `ThreadPool` to a hybrid atomic spin-wait + condvar barrier for sub-microsecond inter-GEMM dispatch with zero idle CPU burn.
  - Pre-resolve decoder layer weight handles at model load, parallelize CPU GQA heads / SwiGLU / sigmoid gate / logit softcap, add `madvise` (`MADV_HUGEPAGE`/`MADV_WILLNEED`) on Unix `mmap`, optimize top-k sampling before `exp()`, and report separate prefill vs. decode `tok/s` in CLI.
- **Verification**:
  - Add unit tests for all new quantized activation & SIMD kernels, spin-wait pool, and top-k sampler.
  - Extend `scripts/cross_verify.py` to also cross-verify standalone **`Q4_K` GGUF** end-to-end against official HuggingFace `transformers`, and run full cross-verification on synthetic/dummy models.

## Impact

- `cuda/muse_kernels.cu`, `cuda/muse_kernels.h`, `build.rs`, `src/kernels/cuda.rs`
- `src/tensor.rs`, `src/kernels/cpu.rs`, `src/kernels/simd_x86.rs`, `src/kernels/simd_arm.rs`, `src/kernels/mod.rs`
- `src/threadpool.rs`, `src/mmap.rs`, `src/model/decoder.rs`, `src/model/kv_cache.rs`, `src/model/mod.rs`, `src/model/sampler.rs`, `src/cli.rs`
- `scripts/cross_verify.py`, `docs/kernels.md`, `docs/architecture.md`, `README.md`
