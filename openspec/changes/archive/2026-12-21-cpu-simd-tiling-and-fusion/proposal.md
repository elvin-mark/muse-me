# Proposal: Portable CPU Quantized GEMM Tiling, F16C/Zero-LUT Scale Decode, & Projection Fusion

## Why

Benchmarking `Muse-Glimmer-1.5-30B Q4_K_M` on a 12-vCPU AVX-512 VNNI Xeon CPU (6 physical cores) showed `2.59 tok/s` prefill (17 tokens in 6.57s) and `1.49 tok/s` decode (15 tokens in 9.42s) — well below the machine's compute capability for prefill (~15–30+ tok/s) and DRAM bandwidth ceiling for decode (~2.5–3.5 tok/s). Profiling the CPU hot path revealed five portable bottlenecks affecting both x86_64 and aarch64:

1. **256 KB `f16_to_f32_fast` LUT thrashing**: Every `Q4_K` super-block (2 scales) and `Q8_0`/`Q4_0` block performs an `OnceLock` check and random lookup into a 256 KB table (8× larger than L1d cache), causing hundreds of millions of cache misses per token instead of using 1-instruction hardware `F16C` (`_mm_cvtph_ps`) on x86_64 or branchless zero-memory ALU decoding on other CPUs.
2. **No multi-token register tiling in quantized prefill**: `CpuBackend::gemm` loops `for t in 0..m` around 4-row GEMV, re-reading and re-unpacking 4 weight rows `m` separate times during prefill instead of unpacking each weight block once and dotting against a 4-token tile in registers.
3. **Suboptimal AVX-512 VNNI / AVX2 / NEON `Q4_K` & missing AVX-512 `Q8_0`/`Q4_0`**:
   - 4-row `Q4_K` reloads activation vectors 4× per super-block, runs expensive horizontal reductions (`_mm512_reduce_add_epi32` / `hsum256_epi32` / `vaddvq_s32`) on every super-block instead of accumulating vector floats and reducing once per row, and calls scalar `ggml_k4_scale_min` 32× per 4-row step.
   - `Q8_0` and `Q4_0` lack AVX-512 VNNI kernels (falling back to AVX2 on `lm_head` and `Q8_0` layers).
4. **Redundant activation quantization & thread-pool barriers**: Shared-input projections (`Q/K/V/Gate` and `MLP Gate/Up`) re-quantize the exact same `norm_x` 4× and 2× per layer (`260` wasted quantizations/token) with 8 separate `parallel_for` barriers per layer (`416` syncs/token), and `quantize_activations_q8_k` / `q8_0` are scalar.
5. **Static thread-pool partitioning**: Fixed per-thread row ranges stall all workers whenever a single cloud vCPU is preempted or when running on hybrid P+E cores.

## What Changes

- **Zero-LUT F16 Scale Decode & Fast `u32` `Q4_K` Scale Unpacking** (`src/tensor.rs`, `src/kernels/simd_x86.rs`, `src/kernels/simd_arm.rs`):
  - Replace the 256 KB `OnceLock` LUT in `f16_to_f32_fast` with fast branchless/inline ALU decoding (zero memory traffic), and use hardware `F16C` (`_mm_cvtph_ps`) directly in x86_64 SIMD kernels when `f16c` is available (decoding `(d, dmin)` together in 1 instruction for `Q4_K`).
  - Unpack all 8 `(scale, min)` 6-bit pairs of a `Q4_K` super-block via 3 `u32` bit-operations (`unpack_q4_k_scales_mins`).
- **SIMD Activation Quantization** (`src/tensor.rs`, `src/kernels/simd_x86.rs`, `src/kernels/simd_arm.rs`):
  - Add AVX2 and NEON fast paths for `quantize_activations_q8_0` and `quantize_activations_q8_k`.
- **High-IPC 4-Row GEMV & 4×4 Multi-Token Tiled Prefill GEMM** (`src/kernels/simd_x86.rs`, `src/kernels/simd_arm.rs`, `src/kernels/cpu.rs`):
  - Fuse 4-row `Q4_K` GEMV on AVX-512 VNNI, AVX2+FMA, and ARM64 NEON DotProd so activation loads are shared across all 4 rows, vector float accumulators defer horizontal reduction to once per row, and software prefetching keeps DRAM streams full.
  - Add AVX-512 VNNI 4-row GEMV and 4×4 tiled GEMM kernels for `Q8_0` and `Q4_0` (`.muse` and `GGML`) as well as `Q4_K`.
  - Add 4-row × 4-token (`gemm_4x4`) register-tiled prefill kernels for `Q4_K`, `Q8_0`, and `Q4_0` across AVX-512 VNNI, AVX2+FMA, and ARM64 NEON DotProd so prefill unpacks each weight block once per 4 tokens.
- **Dynamic Work-Stealing Chunking** (`src/threadpool.rs`):
  - Add `parallel_for_chunks(total, chunk_size, f)` backed by lock-free `AtomicUsize::fetch_add` (aligned to 4-row tiles) to eliminate straggler stalls on cloud VMs and hybrid P+E CPUs.
- **Fused Shared-Input Multi-Output Projections** (`src/kernels/cpu.rs`, `src/model/decoder.rs`):
  - Add `CpuBackend::gemm_multi` that quantizes a shared input `x` once into `Q8_K`/`Q8_0` (when needed) and dispatches all output matrices (`Q/K/V/Gate` or `MLP Gate/Up`) in a single dynamic work-stealing `parallel_for_chunks` call.

## Impact

- Zero new dependencies; 100% portable across x86_64 (AVX-512 VNNI, AVX2+FMA+F16C) and aarch64 (NEON, NEON+dotprod), with scalar fallback preserved.
- Expected CPU prefill throughput: **4–10× faster**; CPU decode throughput: **1.6–2.3× faster** (approaching DRAM bandwidth limit).
- Numerical outputs remain identical within quantized tolerance (`cos_sim > 0.995` and exact argmax parity against HuggingFace `transformers`).
