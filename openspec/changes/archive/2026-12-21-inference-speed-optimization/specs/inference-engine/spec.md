# Spec Delta

## MODIFIED Requirements

### Requirement: High-Performance CPU and CUDA Compute Backends
The engine MUST abstract compute kernels behind a backend interface providing:
1. A CPU backend with runtime SIMD dispatch (`AVX-512 VNNI`, `AVX2+FMA+F16C`, `NEON`/`NEON+dotprod`, scalar fallback), a low-latency hybrid spin-wait persistent thread pool, multi-row unrolled integer-SIMD quantized GEMV and tiled prefill GEMM, parallelized attention/activation kernels, precomputed RoPE tables, `madvise`-hinted memory mapping, and bounded KV caching for sliding-window layers.
2. A CUDA backend behind `--features cuda` with templated, coalesced vectorized `.cu` kernels for all dense and quantized weight formats, full GPU-resident decoder execution (norms, QK-norm, NeoX/interleaved RoPE, GPU-resident hybrid KV cache, causal GQA prefill/decode, sigmoid gating, SwiGLU, fused residual norms, logit softcap), automatic VRAM-budgeted layer offloading without cache thrashing, and portable multi-architecture `nvcc` builds.

#### Scenario: Full GPU-resident execution and VRAM-bounded hybrid fallback
- **WHEN** the engine runs on any supported CUDA GPU (Turing `sm_75` through Hopper `sm_90+`)
- **THEN** all layers that fit within available VRAM remain permanently resident and execute asynchronously on GPU with a single H2D input transfer and a single D2H logits transfer per step (zero per-GEMM synchronization), and any layers exceeding VRAM fall back cleanly to CPU without evicting cached GPU weights.

#### Scenario: Quantized integer-SIMD CPU execution across x86_64 and aarch64
- **WHEN** the engine executes quantized (`Q8_0`, `Q4_0`, `GgmlQ8_0`, `GgmlQ4_0`, `GgmlQ4K`) prefill and decode on x86_64 or aarch64 CPUs
- **THEN** activations are quantized once per GEMM/GEMV into integer blocks (`Q8_0`/`Q8_K`), processed via multi-row SIMD dot products, and produce outputs matching official HuggingFace `transformers` dequantized references with `cos_sim > 0.999` and exact argmax parity across prefill and multi-step decode (while `F32` and `BF16` models preserve `max_abs_err < 1e-4` and `< 3e-2` respectively).

## ADDED Requirements

### Requirement: End-to-End `Q4_K` GGUF Cross-Verification and Prefill/Decode Timing
The verification suite MUST cross-verify standalone `Q4_K` GGUF checkpoints (including llama.cpp pre-centered norms and interleaved RoPE) against official HuggingFace `transformers`, and the CLI `run` command MUST report prefill and decode throughput separately.

#### Scenario: Standalone `Q4_K` GGUF cross-verification
- **WHEN** `scripts/cross_verify.py` exports a synthetic Muse-Glimmer model with `Q4_K` super-blocks (`ggml_type = 12`) and evaluates prefill + multi-step decode
- **THEN** the engine's logits match HuggingFace `transformers` dequantized weights with `cos_sim > 0.999` and identical argmax tokens at every step.
