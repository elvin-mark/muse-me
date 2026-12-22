# Cross-Verification Guide

Because the full 30B checkpoint (~60 GB in BF16) exceeds the memory of a typical workstation, `muse-me` includes a deterministic cross-verification suite (`scripts/cross_verify.py`) that validates exact numerical parity against official HuggingFace `transformers.MuseGlimmerForConditionalGeneration`.

## How It Works

1. Constructs a small synthetic `MuseGlimmerForConditionalGeneration` preserving every architectural feature of the 30B model:
   - Decoupled `head_dim` (`num_heads * head_dim != hidden_size`)
   - Hybrid `[sliding_attention, sliding_attention, sliding_attention, full_attention]` layers
   - Hybrid RoPE (`theta = 500,000`) + NoPE (`theta = 0`) layers
   - GQA (`4 / 2`), scaleless QK-norm + `qk_scale_factor`, sigmoid output gate
   - Centered `(1 + w)` pre/post-attention and pre/post-FFN RMSNorms (`rms_norm_eps` & `post_norm_eps`)
   - Final standard RMSNorm, `output_multiplier`, and `final_logit_softcapping`
   - Multi-window ViT vision tower (`window_attention` + `full_attention`), non-square bilinear positional embedding interpolation, 2D axial vision RoPE, pixel shuffle, vision adapter, projection, and `perception_emb_norm`
   - Randomized 1D norm weights and biases so centered vs. non-centered norms are strictly verified
2. Saves the model with `model.save_pretrained(..., safe_serialization=True)` in both **`F32`** and **`BF16`** precision.
3. Invokes `muse-me verify` across 6 suites:
   - **Suite 1**: Text prefill (`seq_len = 7 > sliding_window = 4`) + 4 autoregressive decode steps
   - **Suite 2**: Vision tower + adapter + projection on non-square multi-window patches (`grid_thw = [1, 6, 8]`)
   - **Suite 3**: Multimodal Image + Text prefill + 3 autoregressive decode steps
   - **Suite 4**: Multimodal Video (`grid_thw = [2, 4, 6]`) + Text prefill
   - **Suite 5**: End-to-end raw RGB image (`24×32`) and 3-frame video (`3 → 4` padded frames, `16×24`) preprocessing + vision encoding
   - **Suite 6**: End-to-end `muse-me run` CLI and `muse-me serve` OpenAI HTTP/SSE smoke test

## Running

```bash
python3 scripts/cross_verify.py
```

Expected tolerances:
- **F32**: `max_abs_err < 1e-4`, `cos_sim > 0.999999`, 100% argmax token match
- **BF16**: `max_abs_err < 3e-2`, `cos_sim > 0.999`, 100% argmax token match
- **Q8_0 (`.muse`)**: `max_abs_err < 1e-4` vs. dequantized HF (`cos_sim = 1.000000`), `cos_sim >= 0.998` vs. unquantized FP32
- **Q4_0 (`.muse`)**: `max_abs_err < 1e-4` vs. dequantized HF (`cos_sim = 1.000000`), `cos_sim >= 0.90` vs. unquantized FP32
- **Standalone GGUF v3 (`Q8_0` & `Q4_0`)**: `max_abs_err < 1e-4` vs. dequantized HF (`cos_sim = 1.000000`, 100% argmax match) with no external `config.json` or `tokenizer.json`
- **DFlash-2 Drafter (`HF F32`, `HF BF16`, `.muse Q8_0/Q4_0`, standalone `.gguf Q8_0/Q4_0`)**:
  - Draft-block logits match PyTorch `DFlash2DraftModel` reference (`max_abs_err < 1e-4` for F32, `cos_sim > 0.99999` across all quantized formats)
  - Exact `CandidateSelector` drafted token match across all 6 formats
  - 100% lossless token-for-token greedy speculative decoding parity against non-speculative target decoding (including across sliding-window ring-buffer wraparound boundaries)
