# Tasks: Muse-Glimmer-1.5-30B Rust Inference Engine

## 1. OpenSpec & Project Scaffolding
- [x] 1.1 Initialize OpenSpec and author proposal, specification, design, and task list
- [x] 1.2 Scaffold Rust crate (`Cargo.toml`, `build.rs`, `src/lib.rs`, `src/error.rs`, `src/json.rs`)
- [x] 1.3 Implement zero-copy `mmap`, `TensorView` (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`), `safetensors` shard loader, and `config.rs`

## 2. Compute Backends & Kernels
- [x] 2.1 Implement persistent thread pool (`src/threadpool.rs`)
- [x] 2.2 Implement CPU SIMD kernels (`scalar.rs`, `simd_x86.rs`, `simd_arm.rs`, `cpu.rs`) for GEMM/GEMV, norms, activations, RoPE, GQA, and softmax
- [x] 2.3 Implement CUDA backend (`cuda/muse_kernels.cu`, `src/kernels/cuda.rs`, `build.rs` integration) behind `--features cuda`

## 3. Muse-Glimmer Model Implementation
- [x] 3.1 Implement hybrid KV cache (`src/model/kv_cache.rs`) with bounded sliding-window storage
- [x] 3.2 Implement Muse-Glimmer text decoder (`src/model/decoder.rs`) and sampler (`src/model/sampler.rs`)
- [x] 3.3 Implement Muse-Glimmer vision tower, adapter, projection, and image/video preprocessing (`src/model/vision.rs`, `src/image.rs`)

## 4. Tokenizer, CLI, REPL, and OpenAI Server
- [x] 4.1 Implement pure-Rust BPE tokenizer (`src/tokenizer.rs`) loading `tokenizer.json`
- [x] 4.2 Implement CLI (`run`, `repl`, `verify`) in `src/cli.rs` and `src/main.rs`
- [x] 4.3 Implement OpenAI-compatible HTTP/1.1 + SSE server (`src/server.rs`)

## 5. Cross-Verification & Documentation
- [x] 5.1 Write and run `scripts/cross_verify.py` verifying numerical parity against official HuggingFace `transformers`
- [x] 5.2 Write unit and integration tests (`cargo test`, `cargo clippy -- -D warnings`, `cargo fmt --check`)
- [x] 5.3 Write project documentation (`README.md`, `docs/architecture.md`, `docs/kernels.md`, `docs/api_and_cli.md`, `docs/verification.md`)
