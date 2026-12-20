# Technical Design: `muse-me`

## 1. Crate Structure & Zero-Dependency Philosophy

`muse-me` is a single Cargo package with a library (`src/lib.rs`) and binary (`src/main.rs`), using **zero external crates** in its default configuration:

```
muse-me/
├── Cargo.toml
├── build.rs                 # Optional nvcc compilation when --features cuda
├── cuda/
│   └── muse_kernels.cu      # CUDA C++ kernels for GEMM/GEMV, GQA, norms, RoPE, vision
├── docs/                    # Architecture, kernels, model format, CLI/API, verification docs
├── scripts/
│   └── cross_verify.py      # Cross-verification against official HF transformers
└── src/
    ├── lib.rs               # Public library API
    ├── main.rs              # CLI entrypoint (run, repl, serve, verify)
    ├── error.rs             # Structured Error & Result types
    ├── json.rs              # Pure-Rust RFC 8259 JSON parser & serializer
    ├── config.rs            # MuseGlimmerConfig (text + vision) parser
    ├── mmap.rs              # Zero-copy POSIX mmap wrapper (safe API)
    ├── safetensors.rs       # Single & sharded HuggingFace safetensors loader
    ├── tensor.rs            # DType (F32/F16/BF16/Q8_0/Q4_0), TensorView, conversions
    ├── threadpool.rs        # Persistent lock-free/condvar worker pool
    ├── kernels/
    │   ├── mod.rs           # Backend trait & dispatch
    │   ├── cpu.rs           # Multi-threaded CPU backend + SIMD dispatch
    │   ├── simd_x86.rs      # AVX2+FMA / AVX-512 intrinsics
    │   ├── simd_arm.rs      # AArch64 NEON intrinsics
    │   ├── scalar.rs        # Portable reference kernels
    │   └── cuda.rs          # CUDA FFI backend (#[cfg(feature = "cuda")])
    ├── model/
    │   ├── mod.rs           # MuseGlimmerModel top-level container
    │   ├── kv_cache.rs      # Hybrid sliding-window ring + full KV cache
    │   ├── decoder.rs       # Text transformer forward (prefill & decode)
    │   ├── vision.rs        # ViT-G/14 encoder, adapter, projection, preprocessing
    │   └── sampler.rs       # Greedy, temperature, top-k, top-p, repetition penalty
    ├── tokenizer.rs         # Pure-Rust BPE tokenizer (tokenizer.json + special tokens)
    ├── image.rs             # PPM/BMP/PNG/raw RGB loader + base64 decoder
    ├── cli.rs               # CLI argument parser, `run`, `repl`, `verify` commands
    └── server.rs            # Pure-Rust HTTP/1.1 + SSE OpenAI-compatible server
```

## 2. Numerical Accuracy & Architecture Mapping

All operations match `transformers.models.muse_glimmer.modeling_muse_glimmer`:
- **Embedding**: `embed_tokens` lookup followed by weightless RMSNorm (`rms_norm_eps`).
- **Norms**:
  - `input_layernorm`, `pre_feedforward_layernorm`: centered RMSNorm `(1 + w) * x / rms(x, rms_norm_eps)`.
  - `post_attention_layernorm`, `post_feedforward_layernorm`: centered RMSNorm `(1 + w) * x / rms(x, post_norm_eps)`.
  - `norm` (final): standard non-centered RMSNorm `w * x / rms(x, rms_norm_eps)`.
  - `q_norm`, `k_norm`, `perception_emb_norm`: weightless RMSNorm (`rms_norm_eps`), with `q` scaled by `qk_scale_factor`.
- **Attention**:
  - Decoupled `head_dim` (e.g., 128 on 30B: `q_dim = 32 * 128 = 4096 != hidden_size = 6656`).
  - GQA (`32 / 2` on 30B).
  - NeoX-style RoPE on local layers (`rope_theta > 0`), skipped on NoPE global layers (`rope_theta == 0`).
  - Sliding window (`sliding_window = 2048`) on `sliding_attention` layers, causal full attention on `full_attention` layers.
  - Sigmoid output gate: `attn_out *= sigmoid(gate_proj(norm_x))`.
- **Logits**: `softcap * tanh(logits * (output_multiplier / softcap))` when `final_logit_softcapping > 0`.
- **Vision Tower**:
  - Linear `patch_embedding` (no bias) + bilinear `position_embedding_table` interpolation (`align_corners=False`, zero padding) + `ln_pre`.
  - Window reordering (`vit_window = pos_emb_height`) and 2D axial RoPE on `(w + 1, h + 1)`.
  - `window_attention` (per window segment) and `full_attention` (per frame segment), LayerNorm, exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`).
  - Reverse window reordering -> `ln_post` -> `merge_size x merge_size` pixel shuffle (`dst[d * m^2 + sub] = src[d]`) -> 2-layer GELU `vision_adapter` -> `vision_projection` -> weightless `perception_emb_norm`.

## 3. Performance Optimizations

- **Zero-copy weights**: `mmap` keeps the ~60 GB BF16 weights out of heap allocations and lets the OS page cache manage resident memory.
- **CPU SIMD + Threading**:
  - Persistent worker pool avoids OS thread creation per layer.
  - Decode (`seq_len = 1`) uses parallel row-striped AVX2+FMA / AVX-512 / NEON GEMV with 4-row unrolling and direct F16/BF16/Q8_0/Q4_0 on-the-fly conversion to minimize memory bandwidth.
  - Prefill (`seq_len > 1`) uses cache-tiled GEMM across output rows and sequence chunks.
  - Precomputed RoPE `cos`/`sin` tables eliminate `pow`/`sin`/`cos` in the decode hot path.
  - Scratch arena buffers are allocated once per inference session and reused across tokens.
  - Sliding-window layers allocate ring-buffer KV storage of size `sliding_window`, bounding memory even for long contexts.
- **CUDA Backend (`--features cuda`)**:
  - Custom `.cu` kernels compiled via `nvcc` in `build.rs`: warp-reduced GEMV for decode, tiled GEMM for prefill, online-softmax GQA FlashAttention with sliding window, fused centered/standard/weightless RMSNorm, RoPE, SwiGLU, GELU, and logit softcap.
  - Device weight resident caching + device KV cache + pinned host transfer for logits only.

## 4. Cross-Verification Strategy

`scripts/cross_verify.py` constructs a deterministic synthetic `MuseGlimmerForConditionalGeneration` (matching 30B's decoupled `head_dim`, sliding+full layers, RoPE+NoPE, GQA, gated attention, softcapping, and multi-window vision tower), saves it via `model.save_pretrained()` (standard HF `config.json` + `model.safetensors`), and invokes `muse-me verify` to compare:
1. Text prefill (`len > sliding_window`) + multi-step autoregressive decode.
2. Vision encoder + adapter + projection on non-square multi-window images.
3. End-to-end multimodal Image + Text prefill + multi-step decode.
4. End-to-end multimodal Video (`grid_t = 2`) + Text prefill.
5. End-to-end raw RGB image & video preprocessing + vision encoding.
