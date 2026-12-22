# Proposal: DFlash / DFlash-2 Speculative Decoding Drafter Support

## Why

`Muse-Glimmer-1.5-30B` streams ~26.5B active parameters per autoregressive decode step, making single-token memory-bandwidth-bound decoding the primary latency bottleneck on consumer CPUs and GPUs. Meta ships a lightweight 5-layer companion block-diffusion drafter (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `DFlash2DraftModel`) that proposes up to 15 tokens per parallel forward pass for the 30B target model to verify in one batched forward pass, delivering lossless multi-x decode speedups.

## What Changes

- **DFlash / DFlash-2 Configuration & Format Loading** (`src/config.rs`, `src/gguf.rs`, `src/muse_format.rs`):
  - Parse `DFlashConfig` from HuggingFace `config.json` (`dflash_config.{block_size, mask_token_id, target_layer_ids, conv_kernel_size, conv_group_size, selector_rank, selector_top_k}`, `rope_parameters`, `sliding_window`, `layer_types`, `is_causal`).
  - Support loading DFlash-2 drafters from all three checkpoint formats: HuggingFace `safetensors` (`F32`/`BF16`/`F16`), quantized `.muse` (`Q8_0`/`Q4_0`, keeping `base_kernel` in `F32`), and standalone `.gguf` v2/v3 (`dflash.*` metadata and tensor name mapping).
- **Target Decoder Hooks & Lossless Sliding-Window KV Rollback** (`src/model/decoder.rs`, `src/model/kv_cache.rs`, `src/kernels/cuda.rs`):
  - Add `HiddenTap` and `forward_tokens_ext` / `forward_embeddings_ext` to capture post-layer hidden states at `target_layer_ids` and compute logits for all $B$ verified positions in a single pass.
  - Add `KvRollbackSnapshot` / `GpuKvRollbackSnapshot` (`snapshot_sliding_slots` + `rollback_to`) so rejected speculative tokens restore overwritten sliding-window ring-buffer slots without corrupting live context.
- **DFlash-2 Draft Model on CPU and CUDA** (`src/model/dflash.rs`, `cuda/muse_kernels.h`, `cuda/muse_kernels.cu`, `src/kernels/cuda.rs`):
  - Implement target context feature projection (`fc` + `hidden_norm`), persistent drafter context KV injection, anchor + `[MASK]` block embeddings (reusing target `embed_tokens` and `lm_head` when not duplicated), non-causal block-parallel GQA attention (`muse_cuda_gqa_dflash` on CUDA), DFlash-2 `DFlashGroupedConv` (`muse_cuda_dflash_grouped_conv` on CUDA), and DFlash-2 `CandidateSelector` (low-rank bilinear pairwise path selector over top-$k$ candidates).
- **Speculative Decoding Loop, CLI & Server** (`src/model/mod.rs`, `src/cli.rs`, `src/server.rs`):
  - Add lossless greedy verification and Leviathan-style stochastic rejection sampling with bonus-token emission, KV rollback, drafter context updates, and `SpecDecodeStats` telemetry.
  - Expose `--draft-model <PATH>` and `--draft-tokens <N>` on `run`, `repl`, `serve`, and `verify` (`dflash-draft` and `dflash-spec` modes), plus `"drafter"` status in `GET /health`.
- **Dummy Model Generation, Integration Tests & PyTorch Cross-Validation** (`tests/integration_engine.rs`, `scripts/cross_verify.py`, `scripts/make_dummy_model.py`):
  - Add Rust integration tests verifying lossless greedy parity across HF F32, `.muse` Q8_0, and `.muse` Q4_0 across sliding-window wraparound boundaries.
  - Add a pure-PyTorch `DFlash2DraftModel` reference and cross-validate draft logits, `CandidateSelector` outputs, and lossless greedy decoding across all 6 formats (`HF F32`, `HF BF16`, `.muse Q8_0/Q4_0`, standalone `.gguf Q8_0/Q4_0`).

## Impact

- `src/config.rs`, `src/gguf.rs`, `src/muse_format.rs`, `src/model/kv_cache.rs`, `src/model/decoder.rs`, `src/model/dflash.rs`, `src/model/mod.rs`, `src/kernels/cuda.rs`, `cuda/muse_kernels.h`, `cuda/muse_kernels.cu`, `src/cli.rs`, `src/server.rs`, `tests/integration_engine.rs`, `scripts/cross_verify.py`, `scripts/make_dummy_model.py`, `openspec/specs/inference-engine/spec.md`
