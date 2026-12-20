# Spec Delta

## ADDED Requirements

### Requirement: Native GGUF v2/v3 Zero-Copy Model Loading
The engine MUST parse GGUF v2 and v3 files directly via `mmap` with zero external crates, supporting `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, and `Q4_K` tensors, llama.cpp tensor name mapping, embedded model configuration metadata, and embedded BPE tokenizer metadata.

#### Scenario: Run standalone GGUF checkpoint without external JSON files
- **WHEN** `muse-me` is given a standalone `.gguf` file containing llama.cpp-named `Q8_0` or `Q4_0` weights, architecture metadata, and `tokenizer.ggml.*` vocabulary
- **THEN** it loads the model configuration, tokenizer, and memory-mapped weights directly and produces outputs matching official HuggingFace `transformers` within `max_abs_err < 1e-4` against dequantized weights.
