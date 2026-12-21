# Spec Delta

## MODIFIED Requirements

### Requirement: High-Performance CPU and CUDA Compute Backends
The engine MUST abstract compute kernels behind a backend interface providing:
1. A CPU backend with runtime SIMD dispatch (`AVX-512 VNNI`, `AVX2+FMA+F16C`, `NEON`/`NEON+dotprod`, scalar fallback), a low-latency hybrid spin-wait persistent thread pool, multi-row unrolled integer-SIMD quantized GEMV (`Q8_0`/`Q8_K` activation blocks) and tiled prefill GEMM, parallelized attention/activation kernels, precomputed RoPE tables, `madvise`-hinted memory mapping, and bounded KV caching for sliding-window layers.
2. A CUDA backend behind `--features cuda` with templated, coalesced vectorized `.cu` kernels for all dense and quantized weight formats—including device-side `Q8_1` activation quantization, `__shared__`-cached `__dp4a` multi-row quantized decode GEMV, fused producer/multi-output/QK-norm+RoPE+KV-store kernels, CUDA Graph capture/replay on a dedicated non-blocking stream with device-side position updates and pinned host staging, automatic VRAM-budgeted layer offloading without cache thrashing, and portable multi-architecture `nvcc` builds.

#### Scenario: Full GPU-resident execution with CUDA Graph replay and `__dp4a` GEMV
- **WHEN** the engine executes autoregressive decode (`seq_len == 1`) on any supported CUDA GPU (Turing `sm_75` through Hopper `sm_90+`)
- **THEN** quantized projections use fused `Q8_1` + `__dp4a` shared-memory kernels, the full VRAM-resident decode step is captured into a per-session CUDA Graph replayed with a single host launch per token (re-capturing transparently if a full-attention KV cache grows), and outputs match official HuggingFace `transformers` dequantized references with `cos_sim > 0.995` and exact argmax parity.
