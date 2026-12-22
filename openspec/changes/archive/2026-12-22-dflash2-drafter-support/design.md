# Design: DFlash / DFlash-2 Speculative Decoding Drafter

## Architecture Overview

1. **Target Feature Tapping (`HiddenTap`)**:
   - During target prefill and speculative verification passes, post-layer residual hidden states $\mathbf{X}^{(l+1)} \in \mathbb{R}^{N \times H}$ are tapped at each $l \in \text{target\_layer\_ids}$ (e.g. `[1, 13, 25, 37, 49]`) and written directly in token-major concatenated layout $[N, M \cdot H]$.
   - Only accepted tokens' features are pushed into `DFlashSession::pending_ctx` and injected into the drafter's persistent context KV cache on the next draft step.

2. **DFlash-2 Forward Pass**:
   - Context projection: $\tilde{\mathbf{C}} = \text{RMSNorm}(\mathbf{F}\mathbf{W}_{\text{fc}}^\top;\, \mathbf{w}_{\text{hidden\_norm}},\, \varepsilon)$.
   - Block input: `[anchor_tok, MASK, ..., MASK]` embedded via target `embed_tokens` + weightless RMSNorm (or drafter-local `embed_tokens` if present).
   - Draft layers (`Qwen3`-style, `is_causal = false`):
     - Context KV injection: project newly accepted $\tilde{\mathbf{C}}_{\text{new}}$ through `k_proj`/`v_proj`, apply `k_norm` + RoPE at context positions, and store into persistent draft KV cache.
     - Block-parallel GQA: each block query attends to cached context keys in its sliding window plus all $B$ block keys bidirectionally (`kernel_gqa_dflash` on CUDA).
     - Optional `DFlashGroupedConv` on attention output and MLP output: causal $K$-tap dynamic grouped convolution (`base_kernel[g, j] + delta[t, g*K + j]`, `kernel_dflash_grouped_conv` on CUDA).
   - Final RMSNorm + shared/local `lm_head` + softcap on masked positions $1 \dots B - 1$.
   - Optional `CandidateSelector`: for each position $t \in [1, B - 1]$, retain top-$K$ unary candidates and pick $\arg\max_b \big(U_t(b) + \langle A(a) \odot H(h_t),\, B(b) \rangle\big)$ sequentially starting from $a = \text{anchor\_tok}$.

3. **Lossless Verification & Ring-Buffer Rollback**:
   - Before target verification of $B$ tokens (`B <= sliding_window` when sliding layers are present), snapshot the $B$ ring-buffer slots that will be overwritten (`KvRollbackSnapshot` / `GpuKvRollbackSnapshot`).
   - Run target `forward_tokens_ext` with `all_logits = true` and `HiddenTap`.
   - Accept matching draft tokens (greedy exact match, or Leviathan et al. rejection sampling with residual distribution $\text{norm}(\max(0, p - q))$ for `temperature > 0`), emit correction or bonus token, restore overwritten sliding slots in `[keep_pos, anchor_pos + B)`, and queue the `1 + n_accepted` accepted target hidden features for the drafter.
