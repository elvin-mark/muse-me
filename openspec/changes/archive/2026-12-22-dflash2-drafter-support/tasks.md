# Tasks: DFlash / DFlash-2 Speculative Decoding Drafter Support

- [x] 1.1 Add `DFlashConfig` JSON parser in `src/config.rs`, `dflash_config_from_gguf` and DFlash-2 tensor name mappings in `src/gguf.rs`, and `base_kernel` quantization guard in `src/muse_format.rs`
- [x] 1.2 Add `HiddenTap`, multi-token verification logits (`all_logits`), and lossless sliding-window KV rollback (`KvRollbackSnapshot` / `GpuKvRollbackSnapshot`) in `src/model/kv_cache.rs`, `src/model/decoder.rs`, and `src/kernels/cuda.rs`
- [x] 1.3 Implement `DFlash2DraftModel` (`DFlashDrafter`, `DFlashSession`, `DFlashKvCache`, `DFlashGroupedConv`, `CandidateSelector`) on CPU (`src/model/dflash.rs`) and CUDA (`cuda/muse_kernels.h`, `cuda/muse_kernels.cu`, `src/kernels/cuda.rs`)
- [x] 1.4 Wire speculative decoding loop (greedy + stochastic rejection sampling + telemetry) into `src/model/mod.rs` and expose `--draft-model` / `--draft-tokens` across `run`, `repl`, `serve`, and `verify` in `src/cli.rs` & `src/server.rs`
- [x] 1.5 Add Rust integration tests (`tests/integration_engine.rs`), dummy drafter export (`scripts/make_dummy_model.py`), and PyTorch cross-validation across HF F32/BF16, `.muse` Q8_0/Q4_0, and `.gguf` Q8_0/Q4_0 (`scripts/cross_verify.py`)
- [x] 1.6 Sync `openspec/specs/inference-engine/spec.md` and archive OpenSpec change
