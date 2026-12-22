# Architecture & Muse-Glimmer-1.5-30B Mapping

`muse-me` is structured as a zero-dependency Rust crate (`src/lib.rs` + `src/main.rs`) specialized for `meta-models/Muse-Glimmer-1.5-30B`. For the full mathematical specification of the model (equations, dimensions, RoPE/NoPE, ViT-G/14 vision pipeline, quantization math, and roofline analysis), see [Muse-Glimmer-1.5-30B Mathematical Architecture Reference](model_architecture.md).

## Module Overview

| Module | Responsibility |
| --- | --- |
| `src/mmap.rs` | Safe POSIX `mmap`/`munmap` wrapper for zero-copy weight access across multi-shard 30B checkpoints |
| `src/safetensors.rs` | Unified zero-copy loader for `.safetensors`, `.muse`, and `.gguf` shards |
| `src/gguf.rs` | Pure-Rust GGUF v2/v3 parser, llama.cpp tensor name mapper, and embedded config/tokenizer extractor |
| `src/muse_format.rs` | Compact 64-byte-aligned `.muse` binary checkpoint writer and `Q8_0`/`Q4_0` quantizer |
| `src/config.rs` | `MuseGlimmerConfig` (`text_config` + `vision_config`) parser with 30B defaults |
| `src/tensor.rs` | `DType` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`), `TensorView`, conversion and quantization helpers |
| `src/threadpool.rs` | Persistent condvar-synchronized worker thread pool (`parallel_for`) |
| `src/kernels/` | Compute backend abstraction (`cpu.rs`, `simd_x86.rs`, `simd_arm.rs`, `scalar.rs`, `cuda.rs`) |
| `src/model/kv_cache.rs` | Hybrid KV cache: bounded ring buffer (`sliding_window`) for local layers, dynamic buffer for global layers |
| `src/model/decoder.rs` | Muse-Glimmer language decoder prefill, decode, hidden-state tapping (`HiddenTap`), and multi-token verification |
| `src/model/dflash.rs` | DFlash / DFlash-2 block-diffusion drafter (`DFlash2DraftModel`), `DFlashGroupedConv`, and `CandidateSelector` |
| `src/model/vision.rs` | ViT-G/14 vision encoder, pixel shuffle, vision adapter, projection, and RGB image/video preprocessing |
| `src/model/sampler.rs` | Greedy, temperature, top-k, top-p (nucleus), and repetition penalty sampling |
| `src/tokenizer.rs` | Byte-level BPE tokenizer (`tokenizer.json`) + Muse-Glimmer chat template |
| `src/image.rs` | Zero-dependency PPM (`P6`/`P3`), 24/32-bit BMP, and Base64 decoder |
| `src/cli.rs` | `run`, `repl`, `serve`, and `verify` subcommands |
| `src/server.rs` | Multi-threaded HTTP/1.1 + SSE OpenAI-compatible API server |

## Language Model Forward Pass

For each token sequence (or pre-computed multimodal embeddings):

1. **Input Embedding**: `embed_tokens` lookup followed by weightless RMSNorm (`rms_norm_eps`).
2. **52 Transformer Layers** (repeating `[Local, Local, Local, Global]`):
   - Pre-attention centered RMSNorm: `(1 + w) * x / rms(x, rms_norm_eps)`
   - Projections: `q_proj` (`q_dim = 32 * 128 = 4096`), `k_proj` (`kv_dim = 2 * 128 = 256`), `v_proj` (`256`), `gate_proj` (`4096`)
   - Scaleless QK-Norm on per-head `Q` and `K` (`rms_norm_eps`), then `Q *= qk_scale_factor`
   - Optional NeoX RoPE (`theta = 500_000` on local layers; skipped on NoPE global layers where `layer_rope_theta[l] == 0`)
   - Hybrid KV cache update (`pos % sliding_window` for local layers; linear index for global layers)
   - Causal GQA attention (`16:1` ratio on 30B) with sliding window `2048` on local layers and full causal span on global layers
   - Sigmoid output gate: `attn_out *= sigmoid(attn_gate)`
   - Output projection `o_proj` -> post-attention centered RMSNorm (`post_norm_eps = 1e-8`) -> residual add
   - Pre-FFN centered RMSNorm (`rms_norm_eps`) -> SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`) -> post-FFN centered RMSNorm (`post_norm_eps`) -> residual add
3. **Output Head**:
   - Standard (non-centered) RMSNorm `norm.weight` on the last token
   - `lm_head.weight` projection (or tied `embed_tokens.weight`)
   - Logit scaling & Gemma-style softcapping: `softcap * tanh(logits * (output_multiplier / softcap))`

## Multimodal Perception Pipeline

1. **Preprocessing**: `smart_resize` to multiples of `patch_size * merge_size`, bilinear RGB resize + normalize `(v / 255 - 0.5) / 0.5`, temporal replication (`patch_temporal = 2`) for images or last-frame padding for odd-length videos, and 3D patchification `[T, H, W, pt, 3, ps, ps]`.
2. **Vision Tower (ViT-G/14)**:
   - Linear `patch_embedding` (no bias)
   - Bilinear `position_embedding_table` interpolation (`align_corners=False`, zero padding)
   - `ln_pre` -> window reordering (`vit_window = pos_emb_height`)
   - 2D axial vision RoPE on `(w + 1, h + 1)`
   - 50 Vision Transformer layers alternating `window_attention` and `full_attention` with LayerNorm and exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`)
   - Reverse window reordering -> `ln_post`
3. **Projector**:
   - `merge_size × merge_size` pixel shuffle (`dst[d * m^2 + sub] = src[d]`)
   - `vision_adapter`: `gelu(fc2(gelu(fc1(x))))`
   - `vision_projection` -> weightless `perception_emb_norm` (`text.rms_norm_eps`)
4. **Splicing**: Projected vision embeddings replace `<|patch|>` / `<|video|>` placeholders directly in the decoder input embedding sequence.

## DFlash / DFlash-2 Speculative Decoding

When `--draft-model` is provided, `MuseGlimmerModel` runs a lossless parallel draft-and-verify loop:

1. **Target Feature Tapping**: During prefill and target verification, post-layer residual hidden states at `target_layer_ids` (e.g., `[1, 13, 25, 37, 49]`) are captured into a token-major buffer `[N, M * H]`.
2. **Draft Block Proposal (`src/model/dflash.rs`)**:
   - Newly accepted target features are projected via `fc` + `hidden_norm` and injected into each draft layer's persistent KV cache (`k_proj`, `v_proj`, `k_norm`, RoPE).
   - The anchor token followed by `block_size - 1` `[MASK]` tokens is embedded (reusing target `embed_tokens` + weightless RMSNorm when not duplicated) and processed in one non-causal block-parallel forward pass across the 5 Qwen3-style draft layers (with optional DFlash-2 `DFlashGroupedConv` on attention and MLP outputs).
   - Final RMSNorm + shared/local `lm_head` + softcap produce unary draft logits for masked positions `1..block_size`; DFlash-2's low-rank bilinear `CandidateSelector` then selects a coherent candidate sequence over the top-`selector_top_k` tokens per slot.
3. **Target Verification & Sliding-Window KV Rollback**:
   - Before verifying the `block_size` tokens in a single batched target forward pass, overwritten sliding-window ring-buffer slots are snapshotted (`KvRollbackSnapshot` / `GpuKvRollbackSnapshot`).
   - Greedy decoding enforces exact token match; stochastic decoding (`temperature > 0`) applies exact Leviathan-style rejection sampling with residual distribution `norm(max(0, p - q))`.
   - Rejected positions are rolled back (restoring any snapshotted sliding-window ring slots), and only accepted tokens' tapped target features are queued into the drafter's context KV cache.
