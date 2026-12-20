# Spec Delta

## ADDED Requirements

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
