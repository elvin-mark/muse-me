# inference-engine Specification

## Purpose

Define the functional, numerical, performance, and interface requirements for the `muse-me` Rust inference engine targeting `meta-models/Muse-Glimmer-1.5-30B` across CPU and GPU backends, including full multimodal vision/video support, CLI, REPL, and OpenAI-compatible HTTP serving.

## Requirements

### Requirement: Zero-Dependency Core Architecture and HuggingFace Model Loading
The inference engine MUST be implemented in Rust (2021 edition) with zero external crate dependencies in the default build, and MUST load standard HuggingFace Muse-Glimmer directories (`config.json`, single or sharded `*.safetensors`, `tokenizer.json`) via memory mapping.

#### Scenario: Load HuggingFace safetensors directory
- **WHEN** the engine is given a directory containing `config.json` and one or more `.safetensors` files (in `F32`, `F16`, or `BF16`)
- **THEN** it parses the text and vision configs, mmaps all safetensors shards, indexes tensors by name (supporting both `model.*` and unprefixed keys), and initializes the model without copying weights into heap memory.

### Requirement: Muse-Glimmer Language Model Forward Pass
The language model decoder MUST implement the exact `MuseGlimmerForConditionalGeneration` text architecture: weightless RMSNorm after token embeddings, centered `1 + weight` RMSNorm for pre/post-attention and pre/post-FFN (using `rms_norm_eps` and `post_norm_eps`), decoupled `head_dim`, GQA, scaleless QK-norm with `qk_scale_factor`, per-layer RoPE/NoPE (`layer_rope_theta`), per-layer sliding-window or full causal attention (`layer_types`), sigmoid output gating (`gate_proj`), SwiGLU MLP, final standard RMSNorm, LM head (tied or untied), `output_multiplier`, and `final_logit_softcapping`.

#### Scenario: Text prefill and autoregressive decode numerical parity
- **WHEN** a synthetic Muse-Glimmer model processes a prompt longer than `sliding_window` and runs multi-step autoregressive decoding
- **THEN** the logits at prefill and every decode step match official HuggingFace `transformers.MuseGlimmerForConditionalGeneration` within `max_abs_err < 1e-4` and produce identical argmax tokens.

### Requirement: Multimodal Vision Tower and Image/Video Pipeline
The engine MUST implement the full Muse-Glimmer perception pipeline: `smart_resize`, bilinear RGB resize/normalization (`(v / 255 - 0.5) / 0.5`), temporal frame replication/padding, 3D patchification, linear patch embedding, bilinear positional embedding interpolation (`align_corners=False`, zero padding), `ln_pre`, window reordering, 2D axial vision RoPE (`(w+1, h+1)`), alternating window/full bidirectional attention layers with exact GELU MLPs, reverse window reordering, `ln_post`, `merge_size x merge_size` pixel shuffle, 2-layer GELU vision adapter, vision projection, and weightless `perception_emb_norm`.

#### Scenario: Image and video multimodal parity
- **WHEN** synthetic image patches, video patches (`grid_t >= 2`), and raw RGB image/video frames are encoded and spliced into text embeddings
- **THEN** both the projected vision features and the resulting multimodal decoder logits match official HuggingFace `transformers` within `max_abs_err < 1e-4`.

### Requirement: High-Performance CPU and CUDA Compute Backends
The engine MUST abstract compute kernels behind a backend interface providing:
1. A CPU backend with runtime SIMD dispatch (`AVX-512 VNNI`, `AVX2+FMA+F16C`, `NEON`/`NEON+dotprod`, scalar fallback), a low-latency hybrid spin-wait persistent thread pool with lock-free dynamic work-stealing chunk scheduling (`parallel_for_chunks`), zero-LUT hardware-`F16C` / branchless `f16` scale decoding, SIMD-accelerated activation quantization, fused shared-input multi-output projections (`gemm_multi`), 4-row fused integer-SIMD quantized GEMV with deferred horizontal reductions (`Q8_0`/`Q8_K` activation blocks across `Q4_K`, `Q8_0`, `Q4_0`), 4×4 multi-token register-tiled quantized prefill GEMM, parallelized attention/activation kernels, precomputed RoPE tables, `madvise`-hinted memory mapping, and bounded KV caching for sliding-window layers.
2. A CUDA backend behind `--features cuda` with templated, coalesced vectorized `.cu` kernels for all dense and quantized weight formats—including device-side `Q8_1` activation quantization, `__shared__`-cached `__dp4a` multi-row quantized decode GEMV, fused producer/multi-output/QK-norm+RoPE+KV-store kernels, CUDA Graph capture/replay on a dedicated non-blocking stream with device-side position updates and pinned host staging, automatic VRAM-budgeted layer offloading without cache thrashing, and portable multi-architecture `nvcc` builds.

#### Scenario: CPU SIMD dispatch and CUDA feature gating
- **WHEN** built with default features on a CPU-only machine
- **THEN** it compiles cleanly with zero GPU toolchain dependencies and automatically dispatches to the fastest available CPU SIMD instruction set; when built with `--features cuda`, it compiles the CUDA kernels via `nvcc` and exposes `--device cuda`.

#### Scenario: Full GPU-resident execution with CUDA Graph replay and `__dp4a` GEMV
- **WHEN** the engine executes autoregressive decode (`seq_len == 1`) on any supported CUDA GPU (Turing `sm_75` through Hopper `sm_90+`)
- **THEN** quantized projections use fused `Q8_1` + `__dp4a` shared-memory kernels, the full VRAM-resident decode step is captured into a per-session CUDA Graph replayed with a single host launch per token (re-capturing transparently if a full-attention KV cache grows), any layers exceeding VRAM fall back cleanly to CPU without evicting cached GPU weights, and outputs match official HuggingFace `transformers` dequantized references with `cos_sim > 0.995` and exact argmax parity.

#### Scenario: Quantized integer-SIMD CPU execution across x86_64 and aarch64
- **WHEN** the engine executes quantized (`Q8_0`, `Q4_0`, `GgmlQ8_0`, `GgmlQ4_0`, `GgmlQ4K`) prefill and decode on x86_64 or aarch64 CPUs
- **THEN** activations are quantized once per GEMM/GEMV into integer blocks (`Q8_0`/`Q8_K`), processed via multi-row SIMD dot products, and produce outputs matching official HuggingFace `transformers` dequantized references with `cos_sim > 0.995` and exact argmax parity across prefill and multi-step decode (while `F32` and `BF16` models preserve `max_abs_err < 1e-4` and `< 3e-2` respectively).

### Requirement: CLI, Interactive REPL, and OpenAI-Compatible HTTP Server
The binary MUST provide:
- `run`: one-line CLI inference supporting text prompts, optional `--image` (PPM/BMP/PNG/raw RGB), sampling parameters, and streaming stdout output.
- `repl`: interactive multi-turn chat REPL with KV cache reuse and `/reset`, `/image`, `/help`, `/quit` commands.
- `serve`: HTTP/1.1 server exposing `GET /health`, `GET /v1/models`, `POST /v1/completions`, and `POST /v1/chat/completions` (both non-streaming JSON and streaming SSE, including base64/path `image_url` multimodal content parts).
- `verify`: machine-readable binary/JSON tensor verification subcommand for automated cross-verification against HuggingFace Transformers.

#### Scenario: OpenAI chat completions endpoint
- **WHEN** a client sends `POST /v1/chat/completions` with `messages` and optional `stream: true`
- **THEN** the server returns a valid OpenAI-formatted JSON response or `text/event-stream` SSE chunks ending with `data: [DONE]`.

### Requirement: Quantized `.muse` Checkpoint Format and Quantizer CLI
The engine MUST provide a `muse-me quantize` subcommand that converts a HuggingFace safetensors model directory into a zero-copy mmap-able `.muse` checkpoint with `Q8_0` or `Q4_0` block-quantized 2D weights while preserving 1D norms/biases in `F32`.

#### Scenario: Quantize a HuggingFace model to Q8_0 and Q4_0
- **WHEN** `muse-me quantize --input <HF_DIR> --output <OUT_DIR> --dtype q8_0` (or `q4_0`) is executed
- **THEN** it writes `model.muse` with 64-byte-aligned tensor payloads, copies `config.json` and `tokenizer.json`, and the resulting directory loads directly in `run`, `repl`, `serve`, and `verify`.

### Requirement: Accelerated Q8_0 and Q4_0 Compute Kernels
The CPU (`AVX2+FMA`, `NEON`, scalar) and CUDA (`--features cuda`) backends MUST support `Q8_0` and `Q4_0` weights directly in GEMM/GEMV without materializing full FP32 weight matrices.

#### Scenario: Quantized inference cross-verification against Transformers
- **WHEN** a synthetic Muse-Glimmer model is quantized to `Q8_0` and `Q4_0` and evaluated on text prefill/decode, vision encoding, and multimodal image+text tasks
- **THEN** `Q8_0` matches official HuggingFace `transformers` with high cosine similarity (`cos_sim > 0.999`) and exact argmax parity, and `Q4_0` matches with strong cosine similarity (`cos_sim > 0.98`).

### Requirement: Native GGUF v2/v3 Zero-Copy Model Loading
The engine MUST parse GGUF v2 and v3 files directly via `mmap` with zero external crates, supporting `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, and `Q4_K` tensors, llama.cpp tensor name mapping, embedded model configuration metadata, and embedded BPE tokenizer metadata.

#### Scenario: Run standalone GGUF checkpoint without external JSON files
- **WHEN** `muse-me` is given a standalone `.gguf` file containing llama.cpp-named `Q8_0`, `Q4_0`, or `Q4_K` weights, architecture metadata, and `tokenizer.ggml.*` vocabulary
- **THEN** it loads the model configuration, tokenizer, and memory-mapped weights directly and produces outputs matching official HuggingFace `transformers` dequantized weights with `cos_sim > 0.995` and exact argmax parity.

### Requirement: End-to-End `Q4_K` GGUF Cross-Verification and Prefill/Decode Timing
The verification suite MUST cross-verify standalone `Q4_K` GGUF checkpoints (including llama.cpp pre-centered norms and interleaved RoPE) against official HuggingFace `transformers`, and the CLI `run` command MUST report prefill and decode throughput separately.

#### Scenario: Standalone `Q4_K` GGUF cross-verification
- **WHEN** `scripts/cross_verify.py` exports a synthetic Muse-Glimmer model with `Q4_K` super-blocks (`ggml_type = 12`) and evaluates prefill + multi-step decode
- **THEN** the engine's logits match HuggingFace `transformers` dequantized weights with `cos_sim > 0.995` and identical argmax tokens at every step.

### Requirement: DFlash / DFlash-2 Speculative Decoding Drafter Support
The engine MUST support optional `DFlashDraftModel` and `DFlash2DraftModel` speculative decoding drafters across both CPU and CUDA (`--features cuda`) backends and across HuggingFace safetensors (`F32`/`BF16`/`F16`), quantized `.muse` (`Q8_0`/`Q4_0`), and standalone `.gguf` v2/v3 (`Q8_0`/`Q4_0`) checkpoints, exposed via `--draft-model <PATH>` and `--draft-tokens <N>` on `run`, `repl`, `serve`, and `verify`.

The drafter implementation MUST support multi-layer target hidden-state tapping at `target_layer_ids`, `fc` + `hidden_norm` context projection, persistent drafter context KV injection, non-causal block-parallel GQA attention with QK-norm/RoPE/sliding-window, DFlash-2 causal dynamic grouped local convolutions (`DFlashGroupedConv`), DFlash-2 low-rank bilinear candidate path selection (`CandidateSelector`), and lossless target verification (exact greedy parity and stochastic rejection sampling) with sliding-window ring-buffer KV rollback.

#### Scenario: DFlash-2 cross-validation and lossless speculative parity across all formats
- **WHEN** `scripts/cross_verify.py` evaluates a synthetic `DFlash2DraftModel` exported to HF `F32`, HF `BF16`, `.muse` `Q8_0`/`Q4_0`, and standalone `.gguf` v3 `Q8_0`/`Q4_0`
- **THEN** the draft-block logits match the PyTorch `DFlash2DraftModel` reference (`max_abs_err < 1e-4` for F32, `cos_sim > 0.998` across all quantized formats), `CandidateSelector` selects identical drafted token IDs, and speculative greedy decoding produces 100% token-for-token identical output to standard non-speculative target decoding (including across sliding-window wraparound boundaries).

### Requirement: Server KV Prefix Caching
The HTTP inference server (`muse-me serve`) SHALL maintain a thread-safe KV prefix cache across text-only `/v1/chat/completions` and `/v1/completions` requests so that shared system prompts and multi-turn conversation histories are not re-prefilled from token 0.

#### Scenario: Multi-turn chat reuses cached KV prefix
- **WHEN** a client sends turn 1 to `/v1/chat/completions` and then sends turn 2 whose tokenized prompt extends turn 1's cached token sequence
- **THEN** the server SHALL reuse the cached `InferenceSession` KV cache (on CPU or CUDA, including DFlash-2 drafter context KV when enabled), prefill only the newly appended suffix tokens, report `usage.prompt_tokens_details.cached_tokens > 0`, and produce greedy output identical to a cold prefill from token 0.

#### Scenario: Sliding-window safety on prefix divergence
- **WHEN** an incoming request diverges from the cached token sequence at position `reuse_len < cached_len`
- **THEN** the server SHALL truncate the cached KV state to `reuse_len` only if all sliding-window layers still retain `[reuse_len.saturating_sub(W - 1) .. reuse_len)` without ring-buffer overwrite (`cached_len <= W || cached_len - reuse_len <= 1`); otherwise it SHALL reset the session and prefill from position 0.

#### Scenario: Health and usage reporting
- **WHEN** a client queries `GET /health` or invokes `/v1/chat/completions` / `/v1/completions`
- **THEN** `GET /health` SHALL include `"prefix_cache": true`, and non-streaming usage payloads SHALL include `"prompt_tokens_details":{"cached_tokens":N}`.

### Requirement: Muse-Glimmer Recipient Channel Parsing, Reasoning Split, and ATEM Tool Calling
The engine MUST parse Muse-Glimmer-1.5 recipient channels (`to=self`, `to=commentary`, `to=user`, and `to=<tool_name>`) delimited by `<|message|>`, `<|eom|>`, and `<|eot|>` (stopping only on `<|eot|>`, never `<|eom|>`), and support OpenAI `tools`, `tool_choice`, `tool_calls`, and `role: "tool"` messages via Muse-Glimmer's ATEM XML protocol (`<atem:function_calls>`, `<atem:invoke>`, `<atem:parameter>`).

#### Scenario: OpenAI reasoning split and ATEM tool calling (streaming and non-streaming)
- **WHEN** a client sends `POST /v1/chat/completions` (with or without `stream: true`) including optional `tools`, `tool_choice`, or multi-turn `tool` messages
- **THEN** the chat template SHALL inject tool schemas and valid recipient names into the system block, render historical assistant `tool_calls` in ATEM XML, and parse generated `to=self` blocks into `reasoning_content`, `to=user`/`to=commentary` into `content`, and `to=<tool>` ATEM blocks into structured OpenAI `tool_calls` with `finish_reason: "tool_calls"` (falling back cleanly to plain `content` when no channel header is present).
