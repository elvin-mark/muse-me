# `muse-me`

A **zero-dependency** Rust inference engine optimized specifically for Meta's **`meta-models/Muse-Glimmer-1.5-30B`** multimodal language model (text + image + video), with high-performance **CPU (AVX2+FMA / F16C / NEON)** and **CUDA GPU (`--features cuda`)** backends, CLI one-line inference, interactive REPL, and an OpenAI-compatible HTTP/SSE server.

## Highlights

- **Zero external Rust crate dependencies** — pure Rust `std`, custom RFC 8259 JSON parser/serializer, zero-copy POSIX `mmap`, persistent worker thread pool, byte-level BPE tokenizer, PPM/BMP/Base64 image loader, and HTTP/1.1 + SSE server.
- **Direct HuggingFace, `.muse`, & GGUF v2/v3 loading** — load standard HuggingFace directories (`config.json` + `*.safetensors` + `tokenizer.json`), quantized `.muse` directories (`muse-me quantize --dtype q8_0|q4_0`), or standalone/directory **`.gguf` v2/v3** checkpoints (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K` with embedded config, embedded BPE tokenizer, and llama.cpp tensor name mapping).
- **Complete Muse-Glimmer-1.5-30B architecture** —
  - Language decoder: weightless embedding RMSNorm, centered `(1 + w)` pre/post-attention and pre/post-FFN RMSNorms (`rms_norm_eps` & `post_norm_eps`), decoupled `head_dim`, GQA (`32/2`), scaleless QK-norm + `qk_scale_factor`, per-layer NeoX RoPE / NoPE (`[Local, Local, Local, Global]`), bounded ring-buffer sliding-window KV cache, sigmoid output gate, SwiGLU MLP, final standard RMSNorm, `output_multiplier`, and tanh logit softcapping.
  - Multimodal perception pipeline: `smart_resize`, bilinear RGB resize/normalization, temporal frame padding, 3D patchification, ViT-G/14 encoder with bilinear positional embedding interpolation, 2D axial vision RoPE, alternating window/full attention, `merge_size × merge_size` pixel shuffle, 2-layer GELU vision adapter, vision projection, and weightless `perception_emb_norm`.
- **DFlash / DFlash-2 Speculative Decoding (`--draft-model`)** — native CPU & CUDA support for Meta's companion `DFlash2DraftModel` (`meta-models/Muse-Glimmer-1.5-30B-assistant`) across HuggingFace safetensors, `.muse` (`Q8_0`/`Q4_0`), and `.gguf` checkpoints, including multi-layer target feature tapping, persistent context KV injection, non-causal block-parallel GQA, causal dynamic grouped local convolutions (`DFlashGroupedConv`), low-rank bilinear `CandidateSelector`, and lossless verification with sliding-window KV rollback.
- **Cross-verified against official HuggingFace `transformers`** — numerical parity verified across text prefill/decode, vision tower, image+text, video+text, raw RGB preprocessing, and DFlash-2 drafting/speculative decoding in `F32`, `BF16`, `.muse` (`Q8_0`/`Q4_0`), and `.gguf` (`Q8_0`/`Q4_0`/`Q4_K`).

## Quick Start

### Build (CPU)

```bash
cargo build --release
```

### Build (CUDA GPU)

Requires `nvcc` (CUDA Toolkit). Automatically detects your GPU architecture via `nvidia-smi` (or builds a portable Turing/Ampere/Ada/Hopper fatbin); optionally override `CUDA_ARCH` and `CUDA_PATH` (default `/usr/local/cuda`):

```bash
cargo build --release --features cuda
```

### One-line CLI Inference

```bash
# Text-only
./target/release/muse-me run \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --prompt "Explain grouped-query attention in two sentences." \
  --max-tokens 128

# Speculative decoding with DFlash-2 drafter
./target/release/muse-me run \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --prompt "Explain grouped-query attention in two sentences." \
  --max-tokens 128

# Multimodal (Image + Text)
./target/release/muse-me run \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --image photo.ppm \
  --prompt "Describe what you see in this image."
```

### Interactive REPL

```bash
./target/release/muse-me repl --model /path/to/Muse-Glimmer-1.5-30B
```

Inside the REPL: `/image <path>`, `/reset`, `/help`, `/quit`.

### OpenAI-Compatible Server

```bash
./target/release/muse-me serve \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --host 0.0.0.0 \
  --port 8080
```

Query with any OpenAI client or `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'
```

## Cross-Verification & Dummy Model Generation

```bash
# Automated numerical parity suite against HuggingFace transformers
python3 scripts/cross_verify.py

# Generate a persistent dummy model (hf, bf16, muse-q8, muse-q4, gguf-q8, gguf-q4, or all)
# Add --with-drafter to also export a matching dummy DFlash-2 drafter
python3 scripts/make_dummy_model.py --out ./dummy-muse --format all --with-drafter
```

## Documentation

- [Muse-Glimmer-1.5-30B Mathematical Architecture Reference](docs/model_architecture.md)
- [Engine Architecture & Module Mapping](docs/architecture.md)
- [CPU SIMD & CUDA Compute Kernels](docs/kernels.md)
- [CLI, REPL & OpenAI HTTP API](docs/api_and_cli.md)
- [Cross-Verification Guide](docs/verification.md)
- [OpenSpec Specifications](openspec/specs/inference-engine/spec.md)
