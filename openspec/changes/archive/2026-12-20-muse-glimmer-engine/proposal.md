# Proposal: Muse-Glimmer-1.5-30B Rust Inference Engine

## Why

Running `meta-models/Muse-Glimmer-1.5-30B` efficiently across both CPU and GPU environments requires an engine tailored to its specific architectural primitives—hybrid `[Local, Local, Local, Global]` sliding/full attention, RoPE/NoPE per-layer schedules, decoupled head dimension, scaleless QK-norm with `qk_scale_factor`, sigmoid-gated attention, centered `1 + weight` RMSNorms, tanh logit softcapping, and its ViT-G/14 multimodal perception encoder—without the heavy runtime overhead and dependency bloat of general-purpose Python frameworks.

## What Changes

- Create a zero-dependency Rust crate (`muse-me`) implementing the complete Muse-Glimmer-1.5-30B inference engine.
- Implement native HuggingFace directory loading (`config.json`, single/sharded `*.safetensors`, `tokenizer.json`) via zero-copy `mmap`, supporting `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` weights.
- Implement a high-performance CPU compute backend with runtime SIMD dispatch (`AVX2+FMA`, `AVX-512`, `NEON`, scalar fallback), a persistent thread pool, cache-blocked GEMM/GEMV, and bounded sliding-window KV caching.
- Implement a CUDA GPU backend (`--features cuda`) with custom `.cu` kernels for GEMM/GEMV, GQA attention, norms, RoPE, activations, and vision ops, ready to compile and test in a GPU environment.
- Implement the complete multimodal pipeline: image/video preprocessing (smart resize, bilinear resize, temporal padding, patchification), ViT vision tower, pixel shuffle, vision adapter, projection, and `perception_emb_norm`.
- Implement a pure-Rust BPE tokenizer, sampling strategies (greedy, temperature, top-p, top-k, repetition penalty), CLI one-line inference, interactive REPL, and OpenAI-compatible HTTP/SSE server.
- Add a Python cross-verification test suite comparing our Rust engine against official HuggingFace `transformers.MuseGlimmerForConditionalGeneration` on a synthetic model across text, vision, image+text, video+text, and raw RGB preprocessing.
- Maintain comprehensive project documentation under `docs/` and `README.md`.

## Impact

- New standalone Rust project at repository root (`Cargo.toml`, `src/`, `cuda/`, `tests/`, `docs/`, `scripts/`).
- Leaves `minimal-ai-main/` untouched as reference material.
