# Muse-Glimmer-1.5-30B: Complete Architecture & Mathematical Reference

This document provides a complete, self-contained architectural and mathematical specification of Meta's **`Muse-Glimmer-1.5-30B`** (`MuseGlimmerForConditionalGeneration`) multimodal large language model as implemented and cross-verified in `muse-me`.

---

## Table of Contents

1. [High-Level Overview](#1-high-level-overview)
2. [Hyperparameters & Parameter Budget](#2-hyperparameters--parameter-budget)
   - [2.1 Language Decoder (`text_config`)](#21-language-decoder-text_config)
   - [2.2 Vision Tower & Projector (`vision_config`)](#22-vision-tower--projector-vision_config)
   - [2.3 Exact Parameter Breakdown](#23-exact-parameter-breakdown)
3. [Language Model Decoder: Mathematical Formulation](#3-language-model-decoder-mathematical-formulation)
   - [3.1 Normalization Primitives & Sandwich Norm](#31-normalization-primitives--sandwich-norm)
   - [3.2 Input Embedding & Multimodal Splicing](#32-input-embedding--multimodal-splicing)
   - [3.3 Deep Dive: Hybrid Attention Topology (Full Causal vs. Sliding Window & iRoPE/NoPE)](#33-deep-dive-hybrid-attention-topology-full-causal-vs-sliding-window--iropenope)
     - [3.3.1 Autoregressive Factorisation & Scaled Dot-Product Attention](#331-autoregressive-factorisation--scaled-dot-product-attention)
     - [3.3.2 Full Causal Attention (Global Layers) & Why NoPE Works](#332-full-causal-attention-global-layers--why-nope-works)
     - [3.3.3 Sliding-Window Attention (Local Layers) & Effective Receptive Field](#333-sliding-window-attention-local-layers--effective-receptive-field)
     - [3.3.4 Side-by-Side Comparison: Full Causal vs. Sliding Window](#334-side-by-side-comparison-full-causal-vs-sliding-window)
     - [3.3.5 Circular Ring-Buffer KV Cache & Long-Prefill Correctness](#335-circular-ring-buffer-kv-cache--long-prefill-correctness)
     - [3.3.6 The 3:1 Interleaved Schedule (Why 3 Local : 1 Global)](#336-the-31-interleaved-schedule-why-3-local--1-global)
   - [3.4 Decoder Layer $l$ Forward Pass (Step-by-Step Math)](#34-decoder-layer-l-forward-pass-step-by-step-math)
   - [3.5 Final Norm, LM Head, Logit Softcapping, & Sampling](#35-final-norm-lm-head-logit-softcapping--sampling)
   - [3.6 KV Cache Memory Footprint Analysis](#36-kv-cache-memory-footprint-analysis)
4. [Multimodal Perception Pipeline: Mathematical Formulation](#4-multimodal-perception-pipeline-mathematical-formulation)
   - [4.1 `smart_resize` & RGB Normalization](#41-smart_resize--rgb-normalization)
   - [4.2 Temporal Padding & 3D Patchification](#42-temporal-padding--3d-patchification)
   - [4.3 Linear Patch Embedding & Bilinear 2D Positional Interpolation](#43-linear-patch-embedding--bilinear-2d-positional-interpolation)
   - [4.4 Window Reordering, 2D Axial Vision RoPE, & Bidirectional Window vs. Full ViT Attention](#44-window-reordering-2d-axial-vision-rope--bidirectional-window-vs-full-vit-attention)
   - [4.5 Pixel Shuffle, Vision Adapter, Projection, & `perception_emb_norm`](#45-pixel-shuffle-vision-adapter-projection--perception_emb_norm)
5. [Quantization Formats & Integer-SIMD / CUDA Math](#5-quantization-formats--integer-simd--cuda-math)
   - [5.1 Weight Block Layouts](#51-weight-block-layouts)
   - [5.2 Quantized-Activation Integer Dot Products (CPU & CUDA `__dp4a`)](#52-quantized-activation-integer-dot-products-cpu--cuda-__dp4a)
6. [Compute & Memory Roofline Analysis (30B Q4)](#6-compute--memory-roofline-analysis-30b-q4)
7. [Tensor Name Mapping (HuggingFace ↔ `llama.cpp` GGUF)](#7-tensor-name-mapping-huggingface--llamacpp-gguf)

---

## 1. High-Level Overview

`Muse-Glimmer-1.5-30B` is a **native multimodal (text + image + video) autoregressive Transformer** composed of three tightly integrated subsystems:

1. **Perception Encoder (ViT-G/14, 50 layers, ~1.42B params)**: Converts variable-resolution images and multi-frame videos into 3D spatiotemporal patches, encodes them with bilinearly interpolated 2D positional embeddings, 2D axial RoPE, and alternating non-overlapping 2D window / full-frame bidirectional self-attention.
2. **Spatial-to-Language Connector (~0.12B params)**: Applies $2\times 2$ channel-major pixel shuffle (4× spatial token compression), a 2-layer exact-GELU adapter, a linear projection into the decoder's hidden width ($d = 6656$), and a weightless RMSNorm (`perception_emb_norm`) so visual tokens match the exact unit-RMS scale of text token embeddings.
3. **Hybrid Language Decoder (52 layers, ~27.85B params)**: A dense causal Transformer featuring weightless input normalization, centered $(1+\mathbf{w})$ pre- and post-normalization ("sandwich norm"), decoupled attention head dimensions ($d_q = 4096 \ne d = 6656$), 16:1 Grouped-Query Attention (GQA), scaleless QK-Norm with scale $\gamma_{qk} = 3.87$, a repeating **3 Local (Sliding-Window + RoPE) : 1 Global (Full-Causal + NoPE)** layer schedule, sigmoid attention output gating, SwiGLU MLPs, and Gemma-style $\tanh$ logit softcapping.

```mermaid
flowchart TD
    subgraph Vision["Multimodal Perception Pipeline (Images & Video)"]
        V0["RGB Image / Video Frames"] --> V1["smart_resize + Bilinear Resize + Normalize [-1, 1]"]
        V1 --> V2["Temporal Replication/Pad (p_t=2) + 3D Patchify (1176-dim)"]
        V2 --> V3["Linear Patch Embedding (1176 -> 1536) + Bilinear 2D Pos Emb"]
        V3 --> V4["ln_pre + Window Reorder (24x24)"]
        V4 --> V5["50x ViT Layers: LayerNorm, 2D Axial RoPE, Window/Full Attn, Exact GELU MLP"]
        V5 --> V6["Reverse Window Reorder + ln_post"]
        V6 --> V7["2x2 Pixel Shuffle (1536 -> 6144)"]
        V7 --> V8["Vision Adapter (2-layer GELU) + Vision Projection (6144 -> 6656)"]
        V8 --> V9["Weightless RMSNorm (perception_emb_norm)"]
    end

    subgraph Text["Language Model Decoder (52 Layers)"]
        T0["Token IDs (Vocab 202,048)"] --> T1["embed_tokens Lookup + Weightless RMSNorm"]
        T1 --> T2["Splice Visual Embeddings at patch/video Positions"]
        V9 --> T2
        T2 --> T3["52x Decoder Layers: [Local(SWA+RoPE) x3, Global(Full+NoPE) x1] x13"]
        T3 --> T4["Final Standard RMSNorm (norm.weight)"]
        T4 --> T5["LM Head (6656 -> 202,048)"]
        T5 --> T6["Scale (output_multiplier) + Tanh Softcap (c=20.0)"]
        T6 --> T7["Sampler (Repeat Penalty, Temp, Top-k, Top-p)"]
    end
```

---

## 2. Hyperparameters & Parameter Budget

### 2.1 Language Decoder (`text_config`)

| Symbol | Config Key | 30B Value | Description |
| --- | --- | ---: | --- |
| $V$ | `vocab_size` | `202,048` | Byte-level BPE vocabulary size |
| $d$ | `hidden_size` | `6,656` | Residual stream width |
| $d_{\text{ff}}$ | `intermediate_size` | `19,968` | SwiGLU MLP hidden width ($3.0 \times d$) |
| $L$ | `num_hidden_layers` | `52` | Transformer decoder blocks ($13 \times 4$) |
| $H_q$ | `num_attention_heads` | `32` | Query heads |
| $H_{kv}$ | `num_key_value_heads` | `2` | Key/Value heads (GQA ratio $g = H_q / H_{kv} = 16$) |
| $d_h$ | `head_dim` | `128` | Per-head dimension (decoupled: $H_q d_h = 4096 \ne d$) |
| $P_{\max}$ | `max_position_embeddings` | `131,072` | Maximum context length (128K tokens) |
| $W$ | `sliding_window` | `2,048` | Local sliding-window attention span |
| $\theta$ | `rope_theta` | `500,000.0` | RoPE base frequency on local layers (`0.0` = NoPE on global) |
| $\varepsilon_{\text{rms}}$ | `rms_norm_eps` | `1e-5` | Pre-norm, QK-norm, embedding norm, and final norm epsilon |
| $\varepsilon_{\text{post}}$ | `post_norm_eps` | `1e-8` | Post-attention and post-FFN norm epsilon |
| $\gamma_{qk}$ | `qk_scale_factor` | `3.87` | Post-QK-norm query scale multiplier |
| $\alpha_{\text{out}}$ | `output_multiplier` | `0.19611614` | Pre-softcap logit multiplier ($\approx 1/\sqrt{26}$) |
| $c_{\text{cap}}$ | `final_logit_softcapping` | `20.0` | Tanh logit softcapping bound |

### 2.2 Vision Tower & Projector (`vision_config`)

| Symbol | Config Key | 30B Value | Description |
| --- | --- | ---: | --- |
| $d_v$ | `vision.hidden_size` | `1,536` | Vision Transformer hidden width |
| $d_{\text{ff},v}$ | `vision.intermediate_size` | `6,144` | Vision MLP width ($4.0 \times d_v$) |
| $L_v$ | `vision.num_hidden_layers` | `50` | ViT-G/14 encoder blocks |
| $H_v$ | `vision.num_attention_heads` | `16` | Vision attention heads ($d_{h,v} = 1536/16 = 96$) |
| $p_s$ | `patch_size` | `14` | Spatial patch size ($14 \times 14$ px) |
| $p_t$ | `patch_temporal` | `2` | Temporal patch depth (2 frames per 3D patch) |
| $m$ | `merge_size` | `2` | Spatial pixel-shuffle factor ($2\times 2 \to 4\times$ compression) |
| $G_p$ | `pos_emb_height` / `width` | `24` | Base positional embedding table grid ($24 \times 24 = 576$ entries) |
| $\theta_v$ | `vision.rope_theta` | `10,000.0` | 2D axial vision RoPE base frequency |
| $\varepsilon_v$ | `layer_norm_eps` | `1e-5` | Vision LayerNorm epsilon |

### 2.3 Exact Parameter Breakdown

| Component | Weight Shape(s) | Params / Layer | Layers | Total Params |
| --- | --- | ---: | ---: | ---: |
| `embed_tokens` | $[202048, 6656]$ | — | 1 | `1,344.8M` |
| `q_proj`, `attn_gate` | $2 \times [4096, 6656]$ | `54.53M` | 52 | `2,835.4M` |
| `k_proj`, `v_proj` | $2 \times [256, 6656]$ | `3.41M` | 52 | `177.2M` |
| `o_proj` | $[6656, 4096]$ | `27.26M` | 52 | `1,417.7M` |
| `mlp.gate`, `mlp.up`, `mlp.down` | $3 \times [19968, 6656]$ | `398.72M` | 52 | `20,733.5M` |
| Decoder 1D norms | $4 \times [6656]$ (+ final) | `0.027M` | 52 | `1.4M` |
| `lm_head` (untied) | $[202048, 6656]$ | — | 1 | `1,344.8M` |
| **Language Decoder Subtotal** | | **`483.9M / layer`** | **52** | **`27.85B` (`26.51B` active/decode)** |
| ViT-G/14 Vision Tower | $d_v=1536, d_{\text{ff},v}=6144$ | `28.32M` | 50 | `1,418.7M` |
| Vision Adapter + Projection | $[6144, 6144] \times 2 + [6656, 6144]$ | — | 1 | `116.4M` |
| **Total Multimodal Model** | | | | **~`29.39B` (~30B class)** |

> Notice that during text autoregressive decode, `embed_tokens` only looks up **1 row** (`26 KB` in FP32), while **26.51B parameters** (`52 layers + lm_head`) are streamed from memory per generated token. Notice also that **78.2%** of active decode parameters live in the SwiGLU FFN (`20.73B / 26.51B`), whereas all attention weights combined account for just **16.7%** (`4.43B`).

---

## 3. Language Model Decoder: Mathematical Formulation

Let the input sequence of length $T$ have token IDs $(t_0, t_1, \dots, t_{T-1}) \in \{0, \dots, V-1\}^T$, starting at KV-cache position $p_0$ so token $i$ sits at logical position $p_i = p_0 + i$.

### 3.1 Normalization Primitives & Sandwich Norm

Muse-Glimmer uses three distinct variants of Root Mean Square Layer Normalization (RMSNorm) over a vector $\mathbf{x} \in \mathbb{R}^D$:

$$\text{rms}(\mathbf{x}; \varepsilon) = \sqrt{\frac{1}{D}\sum_{j=1}^{D} x_j^2 + \varepsilon}$$

1. **Weightless RMSNorm** (token embeddings, `perception_emb_norm`, scaleless QK-norm):
   $$\text{RMSNorm}_0(\mathbf{x}; \varepsilon) = \frac{\mathbf{x}}{\text{rms}(\mathbf{x}; \varepsilon)}$$
   Geometrically, this projects $\mathbf{x}$ onto the $(D-1)$-sphere of Euclidean radius $\sqrt{D}$ (since $\lVert \text{RMSNorm}_0(\mathbf{x}) \rVert_2 \approx \sqrt{D}$ when $\lVert\mathbf{x}\rVert_2^2 \gg D\varepsilon$).

2. **Centered $(1 + \mathbf{w})$ RMSNorm** (all 4 norms inside every decoder layer in HuggingFace checkpoints):
   $$\text{RMSNorm}_{1+}(\mathbf{x}; \mathbf{w}, \varepsilon) = \frac{\mathbf{x}}{\text{rms}(\mathbf{x}; \varepsilon)} \odot (\mathbf{1} + \mathbf{w})$$
   Initializing $\mathbf{w} = \mathbf{0}$ starts the norm at identity while allowing AdamW weight decay to shrink $\mathbf{w}$ toward $0$ (identity) instead of shrinking gains toward $0$ (signal collapse).
   *(Note: `llama.cpp`'s GGUF converter pre-bakes $\mathbf{w}_{\text{gguf}} = \mathbf{1} + \mathbf{w}_{\text{hf}}$, converting this into standard RMSNorm at runtime.)*

3. **Standard RMSNorm** (final output norm `norm.weight`, and pre-centered GGUF norms):
   $$\text{RMSNorm}(\mathbf{x}; \mathbf{w}, \varepsilon) = \frac{\mathbf{x}}{\text{rms}(\mathbf{x}; \varepsilon)} \odot \mathbf{w}$$

**Why "Sandwich Norm" (Pre-Norm + Post-Norm)?**
In a standard Pre-Norm Transformer ($\mathbf{x} \leftarrow \mathbf{x} + F(\text{Norm}(\mathbf{x}))$), each sublayer adds an unnormalized branch output to the residual stream. Over 52 layers (104 residual additions), residual norms and outlier channels can grow unchecked, destabilizing deep training and quantization. Muse-Glimmer wraps every Attention and FFN sublayer with **both** a pre-norm ($\varepsilon_{\text{rms}} = 10^{-5}$) and a post-norm ($\varepsilon_{\text{post}} = 10^{-8}$):

$$\mathbf{x} \leftarrow \mathbf{x} + \text{RMSNorm}_{1+}\!\Big(F\big(\text{RMSNorm}_{1+}(\mathbf{x};\; \mathbf{w}_{\text{pre}},\; \varepsilon_{\text{rms}})\big);\; \mathbf{w}_{\text{post}},\; \varepsilon_{\text{post}}\Big)$$

The tighter $\varepsilon_{\text{post}} = 10^{-8}$ ensures that even small-magnitude sublayer updates (such as gated attention outputs suppressed by $\sigma(\mathbf{G})$) are normalized accurately without being damped by $\varepsilon$.

---

### 3.2 Input Embedding & Multimodal Splicing

Each text token $t_i$ is looked up in $\mathbf{E} \in \mathbb{R}^{V \times d}$ and immediately normalized onto the $\sqrt{d}$-radius sphere via weightless RMSNorm:

$$\mathbf{x}_i^{(0)} = \text{RMSNorm}_0\!\left(\mathbf{E}[t_i];\; \varepsilon_{\text{rms}}\right) \in \mathbb{R}^d$$

When images or videos are present, their projected features (Section 4.5, also normalized by weightless RMSNorm) directly replace the `<|patch|>` (`200092`) or `<|video|>` (`200091`) placeholder positions before Layer 0.

---

### 3.3 Deep Dive: Hybrid Attention Topology (Full Causal vs. Sliding Window & iRoPE/NoPE)

One of the defining innovations of `Muse-Glimmer-1.5-30B` is how it combines **two different attention mechanisms** and **two different positional schemes** across its 52 layers:

$$\text{LayerType}(l) = \begin{cases} \text{Global (Full Causal Attention, NoPE: }\theta_l = 0\text{)} & \text{if } (L - 1 - l) \bmod 4 = 0 \\ \text{Local (Sliding Window } W=2048\text{, RoPE: }\theta_l = 500{,}000\text{)} & \text{otherwise} \end{cases}$$

For $L = 52$ ($l \in \{0, 1, \dots, 51\}$):
- **39 Local layers**: $l \in \{0,1,2,\; 4,5,6,\; 8,9,10,\; \dots,\; 48,49,50\}$
- **13 Global layers**: $l \in \{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51\}$

Below is the complete mathematical breakdown of both mechanisms, why each exists, and how they work together.

---

#### 3.3.1 Autoregressive Factorisation & Scaled Dot-Product Attention

An autoregressive language model models the joint probability of a token sequence $(t_0, t_1, \dots, t_{S-1})$ via the chain rule of probability:

$$P(t_0, t_1, \dots, t_{S-1}) = \prod_{p=0}^{S-1} P(t_p \mid t_0, t_1, \dots, t_{p-1})$$

To predict $t_{p+1}$ from position $p$ without leaking future information during parallel training or prompt prefill, token $p$ may **only** attend to tokens at positions $t \le p$.

In matrix form, for a single attention head over a sequence of length $S$ with queries $\hat{\mathbf{Q}} \in \mathbb{R}^{S \times d_h}$, keys $\hat{\mathbf{K}} \in \mathbb{R}^{S \times d_h}$, and values $\mathbf{V} \in \mathbb{R}^{S \times d_h}$:

$$\text{Attention}(\hat{\mathbf{Q}}, \hat{\mathbf{K}}, \mathbf{V};\, \mathbf{M}) = \text{softmax}\!\left(\frac{\hat{\mathbf{Q}}\hat{\mathbf{K}}^\top}{\sqrt{d_h}} + \mathbf{M}\right)\mathbf{V}$$

where $\mathbf{M} \in \{0, -\infty\}^{S \times S}$ is the additive attention mask. Entries with $M_{p,t} = -\infty$ map to $\exp(-\infty) = 0$ after softmax, zeroing out forbidden query–key pairs.

The **only structural difference** between Full Causal Attention and Sliding-Window Attention is the sparsity pattern of $\mathbf{M}$ (and the resulting KV cache lifetime).

---

#### 3.3.2 Full Causal Attention (Global Layers) & Why NoPE Works

On a **Global (Full Causal)** layer, query at position $p$ can attend to **every** past and current token $t \in \{0, 1, \dots, p\}$:

$$M^{\text{full}}_{p,t} = \begin{cases} 0 & \text{if } 0 \le t \le p \\ -\infty & \text{if } t > p \end{cases}$$

For an illustrative sequence of length $S = 6$, the allowed attention entries (`1` = visible / $M_{p,t}=0$, `.` = masked / $M_{p,t}=-\infty$) form a **dense lower-triangular matrix**:

```text
Full Causal Attention Mask (S = 6)
             Key position t
             0  1  2  3  4  5
Query p = 0 [ 1  .  .  .  .  . ]   sees [0..0] (1 token)
Query p = 1 [ 1  1  .  .  .  . ]   sees [0..1] (2 tokens)
Query p = 2 [ 1  1  1  .  .  . ]   sees [0..2] (3 tokens)
Query p = 3 [ 1  1  1  1  .  . ]   sees [0..3] (4 tokens)
Query p = 4 [ 1  1  1  1  1  . ]   sees [0..4] (5 tokens)
Query p = 5 [ 1  1  1  1  1  1 ]   sees [0..5] (6 tokens)
```

For a single query at position $p$, the attention score and weighted sum run from $t = 0$ to $t = p$:

$$s_{p,t}^{(h)} = \frac{\hat{\mathbf{q}}_{p,h}^\top \hat{\mathbf{k}}_{t,h'}}{\sqrt{d_h}}, \qquad \mathbf{a}_{p,h} = \sum_{t=0}^{p} \frac{\exp(s_{p,t}^{(h)} - m_p^{(h)})}{\sum_{\tau=0}^{p} \exp(s_{p,\tau}^{(h)} - m_p^{(h)})}\, \mathbf{v}_{t,h'}$$

**Computational & Memory Cost of Full Causal Attention:**
- **Prefill ($S$ tokens)**: Every row $p$ computes $p+1$ dot products, totaling $\frac{S(S+1)}{2} = \mathcal{O}(S^2)$ query–key pairs per head.
- **Autoregressive Decode (1 new token at position $p = S-1$)**: Must keep **all** $S$ previous $(\mathbf{k}_t, \mathbf{v}_t)$ vectors in memory and scan all $S$ entries: $\mathcal{O}(S)$ memory and $\mathcal{O}(S)$ bandwidth per token.

**Why Global Layers Use NoPE ($\theta_l = 0$, No Positional Encoding):**
On Global layers, Muse-Glimmer explicitly omits RoPE ($\hat{\mathbf{q}} = \tilde{\mathbf{q}},\, \hat{\mathbf{k}} = \tilde{\mathbf{k}}$). This is known as **iRoPE** (interleaved RoPE + NoPE) and solves a classic failure mode of long-context Transformers:
1. **Avoiding RoPE Extrapolation Decay**: RoPE rotates query–key pairs by angle $(p - t)\omega_j$. At very long distances ($p - t \sim 10^4\text{–}10^5$), low-frequency dimensions enter phase angles rarely or never seen during shorter training windows, causing dot products to lose semantic alignment ("needle-in-a-haystack" degradation). With NoPE, a global layer's attention score $\tilde{\mathbf{q}}_p^\top \tilde{\mathbf{k}}_t / \sqrt{d_h}$ is **strictly invariant to absolute distance $p - t$**—a key 100,000 tokens ago is retrieved with the exact same dot-product geometry as a key 10 tokens ago.
2. **Why NoPE Still Knows Order (Causal Symmetry Breaking)**: In *bidirectional* attention without positional encoding, the layer is permutation-equivariant (it cannot tell order). In *causal* attention, however, the lower-triangular mask itself breaks permutation symmetry: token $p$ aggregates a prefix of unique length $p + 1$, enabling the network to implicitly recover absolute and relative position (Kazemnejad et al., 2023). Moreover, in Muse-Glimmer, every Global NoPE layer is preceded by **3 Local RoPE layers** that have already stamped rich, high-resolution local positional structure into the residual stream $\mathbf{X}^{(l)}$.

---

#### 3.3.3 Sliding-Window Attention (Local Layers) & Effective Receptive Field

On a **Local (Sliding-Window)** layer with window size $W$ ($W = 2048$ in `Muse-Glimmer-1.5-30B`), query at position $p$ may only attend to the **most recent $W$ tokens** ending at $p$ (inclusive):

$$k_{\text{start}}(p) = \max(0,\; p - W + 1)$$

$$M^{\text{swa}}_{p,t} = \begin{cases} 0 & \text{if } \max(0,\; p - W + 1) \le t \le p \\ -\infty & \text{otherwise (either } t > p \text{ or } t \le p - W\text{)} \end{cases}$$

Equivalently, the number of visible keys for query $p$ is strictly capped at $\min(p + 1,\; W)$.

For an illustrative sequence of length $S = 6$ with window size $W = 3$, the allowed attention entries form a **banded lower-triangular matrix** of width $W$:

```text
Sliding-Window Attention Mask (S = 6, W = 3)
             Key position t
             0  1  2  3  4  5
Query p = 0 [ 1  .  .  .  .  . ]   sees [0..0] (1 token)
Query p = 1 [ 1  1  .  .  .  . ]   sees [0..1] (2 tokens)
Query p = 2 [ 1  1  1  .  .  . ]   sees [0..2] (3 tokens = W)
Query p = 3 [ .  1  1  1  .  . ]   sees [1..3] (3 tokens; t=0 evicted!)
Query p = 4 [ .  .  1  1  1  . ]   sees [2..4] (3 tokens; t=0,1 evicted!)
Query p = 5 [ .  .  .  1  1  1 ]   sees [3..5] (3 tokens; t=0,1,2 evicted!)
```

Notice how once $p \ge W$, the window "slides" forward by 1 token at every step: token $p$ enters the window while token $p - W$ leaves the window and is **never attended to again** by this layer.

**Effective Receptive Field Growth Across Stacked Local Layers:**
A common misconception is that stacking sliding-window layers restricts information flow to $W$ tokens. In reality, because layer $l$ reads hidden states produced by layer $l-1$ (which themselves summarized their own window of $W$ tokens), the **indirect receptive field** expands linearly with depth!

Let $R_k$ be the number of input tokens that can causally influence the representation at position $p$ after $k$ consecutive sliding-window layers of width $W$:
- After $k = 1$ local layer: position $p$ attends to $[p - (W - 1),\; p]$ $\implies R_1 = W$.
- After $k = 2$ local layers: position $p$ attends to position $p - (W - 1)$, which at layer 1 attended back to $p - 2(W - 1)$ $\implies R_2 = 2(W - 1) + 1 = 2W - 1$.
- By induction, after $k$ consecutive local layers:

$$R_k = k(W - 1) + 1$$

In `Muse-Glimmer-1.5-30B` ($W = 2048$), within each 4-layer macro-block:
- **Local Layer 1** ($l = 4m + 0$): direct receptive field = **$2{,}048$ tokens**
- **Local Layer 2** ($l = 4m + 1$): effective receptive field = **$4{,}095$ tokens**
- **Local Layer 3** ($l = 4m + 2$): effective receptive field = **$6{,}142$ tokens**
- **Global Layer** ($l = 4m + 3$): receptive field jumps to **full context $p + 1$** (up to **$131{,}072$ tokens**)

And because RoPE on local layers only ever computes relative distances $\Delta = p - t \in [0, W - 1] = [0, 2047]$, the local layers **never experience out-of-distribution relative distances**, even at 128K context!

---

#### 3.3.4 Side-by-Side Comparison: Full Causal vs. Sliding Window

| Property | Full Causal Attention (Global Layers) | Sliding-Window Attention (Local Layers) |
| --- | --- | --- |
| **Layer Indices ($L=52$)** | `3, 7, 11, …, 51` (**13 layers**, 25%) | `0,1,2, 4,5,6, …, 48,49,50` (**39 layers**, 75%) |
| **Visible Key Range at $p$** | $t \in [0,\; p]$ | $t \in [\max(0, p - W + 1),\; p]$ ($W = 2048$) |
| **Mask Matrix Shape** | Dense lower-triangular | Banded lower-triangular (bandwidth $W$) |
| **Positional Encoding** | **NoPE** ($\theta_l = 0$) | **RoPE** ($\theta_l = 500{,}000$) |
| **Max Relative Distance $\Delta$** | $S - 1$ (up to `131,071`) | $W - 1 = 2{,}047$ (bounded!) |
| **Prefill Compute (seq len $S$)** | $\mathcal{O}(S^2 \cdot H_q d_h)$ | $\mathcal{O}(S \cdot \min(S, W) \cdot H_q d_h)$ |
| **Decode Compute (1 token at $S$)** | $\mathcal{O}(S \cdot H_q d_h)$ | $\mathcal{O}(\min(S, W) \cdot H_q d_h) = \mathcal{O}(1)$ for $S \ge W$ |
| **KV Cache Memory per Layer** | $\mathcal{O}(S \cdot d_{kv})$ (grows linearly) | $\mathcal{O}(W \cdot d_{kv})$ (**constant 4.0 MB** in FP32) |
| **KV Storage Data Structure** | Dynamically growing linear array (`slot = t`) | Fixed-capacity circular ring buffer (`slot = t mod W`) |
| **Primary Cognitive Role** | Long-range retrieval, cross-document synthesis, needle-in-a-haystack | Fine-grained local syntax, code/math structure, local co-reference |

---

#### 3.3.5 Circular Ring-Buffer KV Cache & Long-Prefill Correctness

Because a Local layer at position $p$ never accesses any key or value with $t \le p - W$, its KV cache only ever needs $W$ physical slots. In `muse-me` (`src/model/kv_cache.rs` and `src/kernels/cuda.rs`), logical position $t$ maps to physical cache slot:

$$\text{slot}(t) = t \bmod W$$

**Worked Example ($W = 4$, logical positions $t = 0, 1, 2, 3, 4, 5$):**

| After Writing $t$ | Slot 0 | Slot 1 | Slot 2 | Slot 3 | Visible Logical Window $[k_{\text{start}}(t),\, t]$ | Slots Read |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| $t = 0$ | `KV[0]` | — | — | — | `[0, 0]` | `{0}` |
| $t = 1$ | `KV[0]` | `KV[1]` | — | — | `[0, 1]` | `{0, 1}` |
| $t = 2$ | `KV[0]` | `KV[1]` | `KV[2]` | — | `[0, 2]` | `{0, 1, 2}` |
| $t = 3$ | `KV[0]` | `KV[1]` | `KV[2]` | `KV[3]` | `[0, 3]` | `{0, 1, 2, 3}` |
| $t = 4$ | **`KV[4]`** *(evicts 0)* | `KV[1]` | `KV[2]` | `KV[3]` | `[1, 4]` | `{1, 2, 3, 0}` |
| $t = 5$ | `KV[4]` | **`KV[5]`** *(evicts 1)* | `KV[2]` | `KV[3]` | `[2, 5]` | `{2, 3, 0, 1}` |

Notice that for every $t \in [k_{\text{start}}(p),\; p]$, all $\min(p+1, W)$ positions have **distinct** residues modulo $W$, so no live key in the current window ever collides in the ring buffer.

**Important Implementation Subtlety — Long Prefill Chunks ($T > W$):**
Suppose a user sends a prompt of $T = 4096$ tokens on a local layer with $W = 2048$. If an engine naively wrote all $T$ tokens' K/V vectors into the ring buffer *before* running the attention loop, token $t = 2048$ would overwrite slot `0` (clobbering token `0`) **before** tokens $t \in [0, 2047]$ had computed their attention!

In `muse-me`, both backends preserve exact mathematical equivalence to an unbounded cache for arbitrary prompt lengths $T \gg W$ while using strictly $\mathcal{O}(W)$ KV memory:
- **CPU (`src/model/decoder.rs`)**: Executes a strictly causal **store-then-attend** loop per token $t \in \{0, \dots, T-1\}$: store `(K[q_pos], V[q_pos])` into `slot = q_pos % W` (evicting `q_pos - W`, which is now permanently outside the window for `q_pos` and all future tokens), then immediately compute GQA attention for `q_pos` over `k_start(l, q_pos)..=q_pos`.
- **CUDA (`cuda/muse_kernels.cu`)**: Runs `kernel_gqa_causal` across all $(h, t_q)$ pairs in parallel using online FlashDecoding softmax—reading positions `pos >= start_pos` directly from the un-evicted current chunk buffer (`k_cur`, `v_cur`) and `pos < start_pos` from the ring buffer—and then runs `muse_cuda_kv_store` starting at `t_start = max(0, seq_len - W)` so only the surviving tail is written with zero slot collisions.

---

#### 3.3.6 The 3:1 Interleaved Schedule (Why 3 Local : 1 Global)

```mermaid
flowchart LR
    In["Input Residual Stream X^(0)"] --> B0["Macro-Block 0: L0(Local) -> L1(Local) -> L2(Local) -> L3(Global)"]
    B0 --> B1["Macro-Block 1: L4(Local) -> L5(Local) -> L6(Local) -> L7(Global)"]
    B1 --> Dots["... Macro-Blocks 2 .. 11 ..."]
    Dots --> B12["Macro-Block 12: L48(Local) -> L49(Local) -> L50(Local) -> L51(Global)"]
    B12 --> Out["Final RMSNorm -> LM Head"]
```

Why is the schedule anchored from the end via $(L - 1 - l) \bmod 4 = 0$?
1. **Final-Layer Full Visibility**: Anchoring at $l = L - 1 = 51$ guarantees that the **last layer before `lm_head` is always Global**, so next-token prediction can directly attend to any fact anywhere in the 128K context immediately before emitting logits.
2. **75% KV Cache & Attention Bandwidth Savings**: At long contexts ($S \gg 2048$), 39 of 52 layers perform constant-cost attention over 2,048 tokens instead of $S$ tokens, reducing both KV memory and long-context attention traffic by nearly **4×**.
3. **Complementary Specialization**: Local RoPE layers build rich contextualized chunks up to ~6K tokens wide with sharp relative ordering, and every 4th layer a Global NoPE layer stitches those chunks together across the entire 128K window without RoPE phase distortion.

---

### 3.4 Decoder Layer $l$ Forward Pass (Step-by-Step Math)

Given input hidden state $\mathbf{X}^{(l)} \in \mathbb{R}^{T \times d}$ for a chunk of $T$ tokens (during prefill $T \ge 1$; during decode $T = 1$):

#### Step 1 — Pre-Attention Centered RMSNorm
$$\mathbf{U} = \text{RMSNorm}_{1+}\!\left(\mathbf{X}^{(l)};\; \mathbf{w}_{\text{in}}^{(l)},\; \varepsilon_{\text{rms}}\right) \in \mathbb{R}^{T \times d}$$

#### Step 2 — Decoupled Q, K, V, and Output Gate Projections (16:1 GQA)
Let $d_q = H_q d_h = 32 \times 128 = 4096$ and $d_{kv} = H_{kv} d_h = 2 \times 128 = 256$. Four bias-free linear projections are computed:

$$\mathbf{Q} = \mathbf{U}\mathbf{W}_Q^\top \in \mathbb{R}^{T \times d_q}, \quad \mathbf{K} = \mathbf{U}\mathbf{W}_K^\top \in \mathbb{R}^{T \times d_{kv}}, \quad \mathbf{V} = \mathbf{U}\mathbf{W}_V^\top \in \mathbb{R}^{T \times d_{kv}}, \quad \mathbf{G} = \mathbf{U}\mathbf{W}_G^\top \in \mathbb{R}^{T \times d_q}$$

Two architectural design choices stand out here:
- **Decoupled Attention Width ($d_q = 4096 < d = 6656$)**: Unlike classic Llama architectures where $H_q d_h = d$, Muse-Glimmer decouples the attention subspace from the residual stream width. Keeping $d$ wide ($6656$) gives high residual bandwidth and massive SwiGLU capacity ($d_{\text{ff}} = 19{,}968$), while keeping $d_q = 4096$ keeps attention projections and attention FLOPs lean.
- **16:1 Grouped-Query Attention (GQA)**: Standard Multi-Head Attention (MHA) uses $H_{kv} = H_q = 32$; Multi-Query Attention (MQA) uses $H_{kv} = 1$. Muse-Glimmer uses $H_{kv} = 2$, so each group of $g = H_q / H_{kv} = 16$ query heads shares a single Key head and Value head ($h' = \lfloor h / 16 \rfloor$). This shrinks KV cache size and KV memory bandwidth by **16×** relative to MHA while preserving multi-head query expressivity.

Reshape per token $i$ into heads: $\mathbf{q}_{i,h} \in \mathbb{R}^{d_h}$ ($h \in \{0,\dots,31\}$) and $\mathbf{k}_{i,h'}, \mathbf{v}_{i,h'} \in \mathbb{R}^{d_h}$ ($h' \in \{0, 1\}$).

#### Step 3 — Scaleless QK-Norm with $\gamma_{qk} = 3.87$
Each query and key head is independently RMS-normalized without learned per-element weights, and queries are multiplied by the scalar $\gamma_{qk} = 3.87$:

$$\tilde{\mathbf{q}}_{i,h} = \gamma_{qk} \cdot \text{RMSNorm}_0\!\left(\mathbf{q}_{i,h};\; \varepsilon_{\text{rms}}\right), \qquad \tilde{\mathbf{k}}_{i,h'} = \text{RMSNorm}_0\!\left(\mathbf{k}_{i,h'};\; \varepsilon_{\text{rms}}\right)$$

**Mathematical Rationale (Preventing Attention Logit Explosion):**
Without QK-Norm, the Euclidean norms $\lVert\mathbf{q}\rVert_2, \lVert\mathbf{k}\rVert_2$ can grow unboundedly during training, pushing softmax logits into saturation and causing training spikes ("attention entropy collapse"). After weightless RMSNorm:

$$\lVert \text{RMSNorm}_0(\mathbf{u}) \rVert_2 \le \sqrt{d_h}$$

Therefore, by Cauchy–Schwarz, the scaled attention logit is **strictly bounded** regardless of weight growth:

$$\left| s_{p,t}^{(h)} \right| = \left| \frac{\tilde{\mathbf{q}}_{p,h}^\top \tilde{\mathbf{k}}_{t,h'}}{\sqrt{d_h}} \right| \le \frac{\gamma_{qk} \sqrt{d_h} \cdot \sqrt{d_h}}{\sqrt{d_h}} = \gamma_{qk} \sqrt{d_h} \approx 3.87 \times 11.31 \approx 43.8$$

Why multiply by $\gamma_{qk} = 3.87$ instead of leaving $\gamma_{qk} = 1$? For two roughly orthogonal unit-RMS vectors, the cosine similarity is $\sim O(1/\sqrt{d_h})$, so dividing by $\sqrt{d_h}$ gives logits of magnitude $\sim 1$, which makes softmax too flat (high entropy) to focus sharply on a single key among thousands. Multiplying by $\gamma_{qk} = 3.87 \approx \sqrt{15}$ restores sharp, selective attention distributions while preserving the hard upper bound on logit magnitude.

*(In `llama.cpp` GGUF files, this is stored as explicit per-head vectors $\mathbf{w}_{qn} = \gamma_{qk}\mathbf{1}_{128}$ and $\mathbf{w}_{kn} = \mathbf{1}_{128}$.)*

#### Step 4 — Per-Layer Rotary Position Embedding (RoPE / NoPE)
If $\theta_l > 0$ (Local layers, $\theta_l = 500{,}000$), define inverse frequencies for $j \in \{0, \dots, d_h/2 - 1\}$:

$$\omega_j = \theta_l^{-\frac{2j}{d_h}}, \qquad \phi_{p,j} = p \cdot \omega_j$$

Define the $2 \times 2$ rotation matrix $\mathbf{R}(\phi) = \begin{bmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{bmatrix}$. Applying the block-diagonal rotation $\mathbf{R}_p$ to $\tilde{\mathbf{q}}_p$ and $\mathbf{R}_t$ to $\tilde{\mathbf{k}}_t$ satisfies the orthogonality identity $\mathbf{R}_p^\top \mathbf{R}_t = \mathbf{R}(\phi_t - \phi_p) = \mathbf{R}_{t - p}$, so the attention dot product depends **solely on relative displacement $(t - p)$**:

$$(\mathbf{R}_p \tilde{\mathbf{q}}_p)^\top (\mathbf{R}_t \tilde{\mathbf{k}}_t) = \tilde{\mathbf{q}}_p^\top (\mathbf{R}_p^\top \mathbf{R}_t) \tilde{\mathbf{k}}_t = \tilde{\mathbf{q}}_p^\top \mathbf{R}_{t - p} \tilde{\mathbf{k}}_t$$

Notice that $\mathbf{R}_p$ is orthogonal ($\lVert \mathbf{R}_p \mathbf{u} \rVert_2 = \lVert \mathbf{u} \rVert_2$), so RoPE preserves the QK-Norm sphere bound from Step 3.

Two coordinate pairing layouts exist in checkpoints:
- **HuggingFace NeoX (half-split) layout** rotates pairs $(j,\; j + d_h/2)$:
  $$\begin{bmatrix} \hat{u}_{j} \\ \hat{u}_{j + d_h/2} \end{bmatrix} = \begin{bmatrix} \cos\phi_{p,j} & -\sin\phi_{p,j} \\ \sin\phi_{p,j} & \cos\phi_{p,j} \end{bmatrix} \begin{bmatrix} \tilde{u}_{j} \\ \tilde{u}_{j + d_h/2} \end{bmatrix}$$

- **`llama.cpp` GGUF interleaved layout** (`LLAMA_ROPE_TYPE_NORM`): During conversion, `W_Q` and `W_K` rows are permuted by $\mathbf{P}$ mapping $(j, j + d_h/2) \mapsto (2j, 2j+1)$, and RoPE rotates adjacent pairs $(2j,\; 2j+1)$. Because $\mathbf{P}$ is an orthogonal permutation ($\mathbf{P}^\top\mathbf{P} = \mathbf{I}$) and $\mathbf{R}_{\text{int}} = \mathbf{P}\mathbf{R}_{\text{neox}}\mathbf{P}^\top$, the dot product is mathematically invariant:
  $$(\mathbf{R}_{\text{int}}\mathbf{P}\tilde{\mathbf{q}})^\top (\mathbf{R}_{\text{int}}\mathbf{P}\tilde{\mathbf{k}}) = (\mathbf{P}\mathbf{R}_{\text{neox}}\tilde{\mathbf{q}})^\top (\mathbf{P}\mathbf{R}_{\text{neox}}\tilde{\mathbf{k}}) = (\mathbf{R}_{\text{neox}}\tilde{\mathbf{q}})^\top (\mathbf{R}_{\text{neox}}\tilde{\mathbf{k}})$$

If $\theta_l = 0$ (Global layers), RoPE is skipped: $\hat{\mathbf{q}} = \tilde{\mathbf{q}}$ and $\hat{\mathbf{k}} = \tilde{\mathbf{k}}$ (NoPE).

#### Step 5 — Hybrid Causal Grouped-Query Attention (GQA) & KV Cache Update
Each query head $h \in \{0, \dots, 31\}$ maps to KV head $h' = \lfloor h / 16 \rfloor \in \{0, 1\}$.

For query at logical position $p = p_0 + i$:
1. Write $(\hat{\mathbf{k}}_{p, h'},\, \mathbf{v}_{p, h'})$ into the layer's KV cache at `slot = p mod W` (Local) or `slot = p` (Global).
2. Set the visible causal key start:
   $$k_{\text{start}}(l, p) = \begin{cases} \max(0,\; p - W + 1) & \text{if layer } l \text{ is Local} \\ 0 & \text{if layer } l \text{ is Global} \end{cases}$$
3. Compute numerically stable softmax attention over $t \in [k_{\text{start}}(l, p),\; p]$:
   $$s_{p, t}^{(h)} = \frac{\hat{\mathbf{q}}_{p, h}^\top \hat{\mathbf{k}}_{t, h'}}{\sqrt{d_h}}, \qquad m_p^{(h)} = \max_{t \in [k_{\text{start}},\, p]} s_{p, t}^{(h)}$$
   $$\alpha_{p, t}^{(h)} = \frac{\exp\!\left(s_{p, t}^{(h)} - m_p^{(h)}\right)}{\sum_{\tau = k_{\text{start}}}^{p} \exp\!\left(s_{p, \tau}^{(h)} - m_p^{(h)}\right)}, \qquad \mathbf{a}_{p, h} = \sum_{t = k_{\text{start}}}^{p} \alpha_{p, t}^{(h)}\, \mathbf{v}_{t, h'} \in \mathbb{R}^{d_h}$$
4. Concatenate all $H_q = 32$ heads:
   $$\mathbf{A}_p = [\mathbf{a}_{p,0} \,\|\, \dots \,\|\, \mathbf{a}_{p, 31}] \in \mathbb{R}^{d_q} \qquad (d_q = 4096)$$

#### Step 6 — Sigmoid Attention Output Gate & Output Projection
Before projecting back into the $d = 6656$ residual stream, the attention output is modulated elementwise by $\sigma(\mathbf{G}_p)$:

$$\tilde{\mathbf{A}}_p = \mathbf{A}_p \odot \sigma(\mathbf{G}_p) = \mathbf{A}_p \odot \frac{1}{1 + e^{-\mathbf{G}_p}} \in \mathbb{R}^{d_q}$$

$$\mathbf{O}_p = \tilde{\mathbf{A}}_p \mathbf{W}_O^\top \in \mathbb{R}^{d}$$

**Why Gate Attention Outputs?** Softmax weights always sum to $1$ ($\sum_t \alpha_{p,t} = 1$), forcing an attention head to output *some* convex combination of values even when no past token is relevant—which normally forces models to dump excess probability mass onto early "attention sink" tokens (e.g., `<bos>`). Adding a learned, input-dependent sigmoid gate $\sigma(\mathbf{G}_p) \in (0, 1)^{d_q}$ lets every channel smoothly attenuate or zero out irrelevant attention outputs without needing attention sinks.

#### Step 7 — Post-Attention Centered RMSNorm & Residual Add
Using the tighter post-norm epsilon $\varepsilon_{\text{post}} = 10^{-8}$:

$$\mathbf{H}^{(l)} = \mathbf{X}^{(l)} + \text{RMSNorm}_{1+}\!\left(\mathbf{O};\; \mathbf{w}_{\text{post-attn}}^{(l)},\; \varepsilon_{\text{post}}\right)$$

#### Step 8 — Pre-FFN Norm, SwiGLU MLP, & Post-FFN Residual
$$\mathbf{Z} = \text{RMSNorm}_{1+}\!\left(\mathbf{H}^{(l)};\; \mathbf{w}_{\text{pre-ffn}}^{(l)},\; \varepsilon_{\text{rms}}\right) \in \mathbb{R}^{T \times d}$$

$$\text{SwiGLU}(\mathbf{Z}) = \Big(\text{SiLU}(\mathbf{Z}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{Z}\mathbf{W}_{\text{up}}^\top)\Big) \mathbf{W}_{\text{down}}^\top, \qquad \text{SiLU}(u) = \frac{u}{1 + e^{-u}}$$

$$\mathbf{X}^{(l+1)} = \mathbf{H}^{(l)} + \text{RMSNorm}_{1+}\!\left(\text{SwiGLU}(\mathbf{Z});\; \mathbf{w}_{\text{post-ffn}}^{(l)},\; \varepsilon_{\text{post}}\right)$$

Here $\mathbf{W}_{\text{gate}}, \mathbf{W}_{\text{up}} \in \mathbb{R}^{19968 \times 6656}$ and $\mathbf{W}_{\text{down}} \in \mathbb{R}^{6656 \times 19968}$ (expansion ratio $d_{\text{ff}} / d = 3.0$).

---

### 3.5 Final Norm, LM Head, Logit Softcapping, & Sampling

#### 3.5.1 Final Norm, Projection, and Logit Softcapping
After layer $L - 1 = 51$ (always a Global layer), the last token hidden state $\mathbf{x}_{T-1}^{(L)} \in \mathbb{R}^d$ passes through a **standard (non-centered)** RMSNorm and the untied LM head $\mathbf{W}_{\text{lm}} \in \mathbb{R}^{V \times d}$:

$$\mathbf{z}_{\text{raw}} = \text{RMSNorm}\!\left(\mathbf{x}_{T-1}^{(L)};\; \mathbf{w}_{\text{final}},\; \varepsilon_{\text{rms}}\right) \mathbf{W}_{\text{lm}}^\top \in \mathbb{R}^V$$

Logits are then scaled by $\alpha_{\text{out}} = 0.19611614 \approx 1/\sqrt{26}$ and smoothly bounded to $(-c_{\text{cap}}, +c_{\text{cap}})$ via Gemma-style $\tanh$ softcapping ($c_{\text{cap}} = 20.0$):

$$\mathbf{z} = c_{\text{cap}} \cdot \tanh\!\left(\frac{\alpha_{\text{out}}}{c_{\text{cap}}}\, \mathbf{z}_{\text{raw}}\right)$$

For small logits ($|\alpha_{\text{out}} z_{\text{raw}}| \ll c_{\text{cap}}$), $\tanh(u) \approx u$ so $\mathbf{z} \approx \alpha_{\text{out}} \mathbf{z}_{\text{raw}}$, while extreme logits saturate smoothly toward $\pm 20.0$, preventing cross-entropy loss spikes and overconfident probability collapse.

#### 3.5.2 Autoregressive Token Sampling
From the softcapped logit vector $\mathbf{z} \in \mathbb{R}^V$, `muse-me` (`src/model/sampler.rs`) selects the next token $t_{\text{next}}$ via:

1. **Sign-Aware Repetition Penalty** ($\rho > 1$ over the last $N_{\text{rep}}$ generated tokens $\mathcal{R}$):
   $$z_v \leftarrow \begin{cases} z_v / \rho & \text{if } v \in \mathcal{R} \text{ and } z_v > 0 \\ z_v \cdot \rho & \text{if } v \in \mathcal{R} \text{ and } z_v \le 0 \\ z_v & \text{otherwise} \end{cases}$$
   (Dividing positive logits and multiplying negative logits guarantees that repeated tokens always move *downward* in probability regardless of sign.)
2. **Greedy Decoding** ($\tau \le 10^{-6}$): $t_{\text{next}} = \arg\max_v z_v$.
3. **Temperature + Top-$k$ + Top-$p$ (Nucleus) Sampling** ($\tau > 0$):
   - Scale $\tilde{z}_v = z_v / \tau$ and retain the top $k$ logits $\mathcal{K}$ *before* exponentiation (avoiding $202{,}048$ `exp()` calls per token).
   - Compute softmax probabilities $p_v = \frac{\exp(\tilde{z}_v - m)}{\sum_{u \in \mathcal{K}} \exp(\tilde{z}_u - m)}$ sorted descending $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(k)}$.
   - Keep the smallest prefix $\mathcal{P} = \{(1), \dots, (r)\}$ whose cumulative probability reaches $\sum_{j=1}^{r} p_{(j)} \ge p_{\text{top}}$, renormalize over $\mathcal{P}$, and sample via deterministic `xorshift64*`.

---

### 3.6 KV Cache Memory Footprint Analysis

Thanks to 16:1 GQA ($H_{kv} = 2 \implies d_{kv} = 256$) and 39/52 layers capped by the $W = 2048$ ring buffer, the KV cache stays remarkably compact even at 128K context. In FP32 (`4 bytes/elem`, storing both $\mathbf{K}$ and $\mathbf{V}$):

$$\text{KV}_{\text{local}} = 39 \times \min(S, 2048) \times 256 \times 2 \times 4\text{ B} \le \mathbf{156\text{ MB}} \quad (\text{constant for all } S \ge 2048)$$

$$\text{KV}_{\text{global}}(S) = 13 \times S \times 256 \times 2 \times 4\text{ B} = 26{,}624 \cdot S\text{ bytes} \approx \mathbf{25.4\text{ KB / token}}$$

Compare this to a hypothetical 52-layer full-attention MHA ($H_{kv} = 32$) model at 128K context, which would require **213 GB** of FP32 KV cache—**61× larger**!

| Context Length $S$ | Local KV (39 layers, Ring Buffer) | Global KV (13 layers, Linear) | Total FP32 KV Cache |
| ---: | ---: | ---: | ---: |
| 2,048 | 156 MB | 52 MB | **208 MB** |
| 8,192 | 156 MB | 208 MB | **364 MB** |
| 32,768 | 156 MB | 832 MB | **988 MB** |
| 131,072 (128K) | 156 MB | 3,328 MB | **3.48 GB** |

---

## 4. Multimodal Perception Pipeline: Mathematical Formulation

### 4.1 `smart_resize` & RGB Normalization

Given an input image of size $(H_{\text{in}}, W_{\text{in}})$, define the unit patch stride $U = p_s \cdot m = 14 \times 2 = 28$ pixels and maximum merged token budget $N_{\max}$ (`4096` for images, `256` per frame for video).

1. Compute ideal grid units $h_0 = H_{\text{in}} / U$, $w_0 = W_{\text{in}} / U$, aspect ratio $r = w_0 / h_0$.
2. If $h_0 w_0 > N_{\max}$, scale down preserving aspect ratio:
   $$h_0 \leftarrow \sqrt{N_{\max} / r}, \qquad w_0 \leftarrow h_0 \cdot r$$
3. Choose $(h^*, w^*) \in \{\lfloor h_0 \rfloor, \lceil h_0 \rceil\} \times \{\lfloor w_0 \rfloor, \lceil w_0 \rceil\}$ with $h^*, w^* \ge 1$ and $h^* w^* \le N_{\max}$ minimizing aspect distortion $\left|\frac{h^*}{w^*} - \frac{H_{\text{in}}}{W_{\text{in}}}\right|$. Target pixel dimensions are $(H, W) = (h^* U,\; w^* U)$.
4. Resize bilinearly with PyTorch `align_corners=False` coordinate mapping:
   $$y_{\text{src}} = (y + 0.5)\frac{H_{\text{in}}}{H} - 0.5, \qquad x_{\text{src}} = (x + 0.5)\frac{W_{\text{in}}}{W} - 0.5$$
   and normalize each 8-bit RGB channel $I \in [0, 255]$ to $[-1, 1]$:
   $$\tilde{I} = \frac{I / 255.0 - 0.5}{0.5} = \frac{2 I}{255.0} - 1.0$$

### 4.2 Temporal Padding & 3D Patchification

- **Images ($F = 1$)**: Replicated $p_t = 2$ times along time so $g_t = 1$.
- **Videos ($F \ge 1$)**: If $F \bmod p_t \ne 0$, the last frame is repeated $(p_t - (F \bmod p_t)) \bmod p_t$ times so $F_{\text{eff}} = g_t \cdot p_t$.

With spatial patch grid $(g_h, g_w) = (H / p_s,\; W / p_s)$, the normalized tensor $[g_t, p_t, 3, g_h, p_s, g_w, p_s]$ is permuted to $[g_t, g_h, g_w, p_t, 3, p_s, p_s]$ and flattened into $N_p = g_t g_h g_w$ patch vectors:

$$\mathbf{p}_k \in \mathbb{R}^{p_t \cdot 3 \cdot p_s^2} = \mathbb{R}^{1176}$$

### 4.3 Linear Patch Embedding & Bilinear 2D Positional Interpolation

1. **Patch projection** (no bias):
   $$\mathbf{v}_k^{(0)} = \mathbf{p}_k \mathbf{W}_{\text{pe}}^\top \in \mathbb{R}^{d_v} \qquad (d_v = 1536)$$
2. **2D Positional Embedding Interpolation**: Given the learned table $\mathbf{P} \in \mathbb{R}^{G_p \times G_p \times d_v}$ ($G_p = 24$), for every patch at spatial coordinate $(r, c) \in [0, g_h) \times [0, g_w)$:
   $$u_h = (r + 0.5)\frac{G_p}{g_h} - 0.5, \qquad u_w = (c + 0.5)\frac{G_p}{g_w} - 0.5$$
   Bilinear weights over the 4 neighbors $(a, b) \in \{\lfloor u_h \rfloor, \lfloor u_h \rfloor + 1\} \times \{\lfloor u_w \rfloor, \lfloor u_w \rfloor + 1\}$ are:
   $$w_{a,b} = \max(0, 1 - |u_h - a|) \cdot \max(0, 1 - |u_w - b|) \cdot \mathbb{I}[0 \le a, b < G_p]$$
   (zero padding for out-of-bounds indices, matching `F.grid_sample(..., padding_mode="zeros", align_corners=False)`):
   $$\mathbf{v}_{t,r,c} \leftarrow \mathbf{v}_{t,r,c}^{(0)} + \sum_{a,b} w_{a,b}\, \mathbf{P}[a, b]$$
3. **Pre-encoder LayerNorm** (note that the ViT uses standard mean-centered LayerNorm with bias, unlike the decoder's RMSNorm):
   $$\text{LayerNorm}(\mathbf{v}; \mathbf{w}, \mathbf{b}, \varepsilon_v) = \frac{\mathbf{v} - \mu}{\sqrt{\sigma^2 + \varepsilon_v}} \odot \mathbf{w} + \mathbf{b}$$

### 4.4 Window Reordering, 2D Axial Vision RoPE, & Bidirectional Window vs. Full ViT Attention

Unlike the language decoder—which uses **causal 1D sliding-window** attention—the 50-layer ViT-G/14 encoder uses **bidirectional** attention alternating between **non-overlapping 2D spatial windows** and **full-frame attention**:

$$\text{VisionLayerType}(l) = \begin{cases} \text{Full Attention (all patches in the temporal slice)} & \text{if } (l + 1) \bmod 4 = 0 \text{ or } l = L_v - 1 \\ \text{Window Attention (non-overlapping } 24\times 24 \text{ spatial tiles)} & \text{otherwise} \end{cases}$$

For $L_v = 50$ ($l \in \{0, \dots, 49\}$):
- **37 Window layers**: Patches are partitioned into disjoint $G_p \times G_p = 24 \times 24$ spatial tiles (up to 576 patches per window) via permutation `window_index`. Every patch attends bidirectionally to all patches inside its own tile (`M_ij = 0` iff `window(i) == window(j)`), giving $\mathcal{O}(N_p \cdot 576)$ complexity instead of $\mathcal{O}(N_p^2)$ for high-resolution images (up to $16{,}384$ raw patches).
- **13 Full layers** ($l \in \{3, 7, 11, \dots, 47, 49\}$): Every patch attends bidirectionally across the entire spatial grid within its temporal slice, enabling global scene understanding across tile boundaries.

**2D Axial Vision RoPE:**
For each patch with original spatial coordinate $(r, c)$, 2D axial vision RoPE uses **1-indexed** coordinates $(x_0, x_1) = (c + 1,\; r + 1)$ split equally across the head dimension ($d_{\text{spatial}} = d_{h,v}/2 = 48$, quarter $q = d_{\text{spatial}}/2 = 24$):

$$\omega_j^{(v)} = \theta_v^{-\frac{2j}{d_{\text{spatial}}}}, \qquad j \in \{0, \dots, q-1\}, \quad \theta_v = 10{,}000$$

$$\boldsymbol{\alpha}(r, c) = \big[\, x_0\omega_0^{(v)},\dots,x_0\omega_{q-1}^{(v)},\;\; x_1\omega_0^{(v)},\dots,x_1\omega_{q-1}^{(v)} \,\big] \in \mathbb{R}^{d_{h,v}/2}$$

Angles are duplicated across both halves (`[cos_x, cos_y, cos_x, cos_y]`) and applied via half-split rotation to $\mathbf{Q}_v, \mathbf{K}_v$ in **every** vision layer (both window and full). Because the first half of each head rotates by horizontal coordinate $c+1$ and the second half by vertical coordinate $r+1$, the resulting dot product encodes 2D relative displacement $(\Delta c,\; \Delta r)$.

**ViT-G/14 Layer Forward Pass ($l \in \{0, \dots, 49\}$):**
Each vision block applies bidirectional multi-head self-attention (with separate `q_proj`, `k_proj`, `v_proj`, and output `proj` linear layers, each with optional bias) followed by a standard 2-layer **exact GELU** MLP:

$$\mathbf{h}' = \mathbf{h} + \text{MHA}_{\text{bidir}}\!\big(\text{LayerNorm}_1(\mathbf{h})\big)$$

$$\mathbf{h}'' = \mathbf{h}' + \mathbf{W}_{2}\;\text{GELU}_{\text{exact}}\!\big(\mathbf{W}_{1}\,\text{LayerNorm}_2(\mathbf{h}') + \mathbf{b}_1\big) + \mathbf{b}_2$$

$$\text{GELU}_{\text{exact}}(u) = \frac{1}{2}\,u\!\left(1 + \text{erf}\!\left(\frac{u}{\sqrt{2}}\right)\right)$$

After layer 49, patches are un-permuted back to raster order `[t, r, c]` and normalized by `ln_post`.

### 4.5 Pixel Shuffle, Vision Adapter, Projection, & `perception_emb_norm`

1. **$m \times m$ Channel-Major Pixel Shuffle** ($m = 2$, $m^2 = 4$):
   Each $2 \times 2$ block of adjacent patches at $(2b_r + i_r,\; 2b_c + i_c)$ with sub-index $s = i_r m + i_c \in \{0,1,2,3\}$ is merged into a single vector $\mathbf{y} \in \mathbb{R}^{d_v m^2} = \mathbb{R}^{6144}$ via channel-major interleaving:
   $$y[d \cdot m^2 + s] = h_{2b_r + i_r,\; 2b_c + i_c}[d], \qquad d \in \{0, \dots, d_v - 1\}$$
   This reduces the visual token count fed into the decoder by $4\times$ ($N_{\text{merged}} = N_p / 4$, max `4096` tokens per image).

2. **2-Layer Vision Adapter** (bias-free, exact GELU after **both** layers):
   $$\mathbf{z}_{\text{ad}} = \text{GELU}_{\text{exact}}\!\Big(\text{GELU}_{\text{exact}}\!\big(\mathbf{y}\mathbf{W}_{\text{fc1}}^\top\big)\mathbf{W}_{\text{fc2}}^\top\Big) \in \mathbb{R}^{6144}$$

3. **Vision Projection & `perception_emb_norm`**:
   $$\mathbf{e}_{\text{vis}} = \text{RMSNorm}_0\!\left(\mathbf{z}_{\text{ad}}\mathbf{W}_{\text{proj}}^\top;\; \varepsilon_{\text{rms}}\right) \in \mathbb{R}^{6656}$$

Because both text tokens (`embed_tokens` + weightless RMSNorm) and visual tokens (`vision_projection` + weightless RMSNorm) terminate with identical unit-RMS normalization, the decoder receives a scale-matched multimodal stream.

---

## 5. Quantization Formats & Integer-SIMD / CUDA Math

### 5.1 Weight Block Layouts

| Format | Block Size | Bytes / Block | Effective Bits/Param | Reconstruction Formula |
| --- | ---: | ---: | ---: | --- |
| `F32` | 1 | 4 | 32.00 | $w_i$ |
| `F16` / `BF16` | 1 | 2 | 16.00 | $\text{cast}_{\text{f32}}(w_i)$ |
| `.muse Q8_0` | 32 | 36 | 9.00 | $d_{\text{f32}} \cdot q_i,\; q_i \in [-127, 127]$ |
| `GGML Q8_0` | 32 | 34 | 8.50 | $d_{\text{f16}} \cdot q_i,\; q_i \in [-128, 127]$ |
| `.muse Q4_0` | 32 | 20 | 5.00 | $d_{\text{f32}} \cdot (n_i - 8),\; n_i \in [0, 15]$ (interleaved nibbles) |
| `GGML Q4_0` | 32 | 18 | 4.50 | $d_{\text{f16}} \cdot (n_i - 8),\; n_i \in [0, 15]$ (split-half nibbles) |
| `GGML Q4_K` | 256 | 144 | 4.50 | $d_{\text{f16}} \cdot sc_j \cdot n_i - d_{\min,\text{f16}} \cdot m_j$ ($j = \lfloor i/32 \rfloor$) |

For `GGML Q4_K` (144 bytes per 256-element super-block):
- Bytes `0..2`: `f16` super-block scale $d$; bytes `2..4`: `f16` super-block min $d_{\min}$.
- Bytes `4..16`: 12 bytes encoding eight 6-bit sub-block scales $sc_j \in [0, 63]$ and eight 6-bit sub-block mins $m_j \in [0, 63]$ for sub-blocks $j \in \{0,\dots,7\}$.
- Bytes `16..144`: 128 bytes organized as 4 chunks of 32 bytes; in chunk $c \in \{0,1,2,3\}$, low nibbles belong to sub-block $2c$ and high nibbles belong to sub-block $2c + 1$.

### 5.2 Quantized-Activation Integer Dot Products (CPU & CUDA `__dp4a`)

Rather than dequantizing every weight nibble to FP32 on every row, `muse-me` quantizes the input activation vector $\mathbf{x} \in \mathbb{R}^k$ **once per GEMV** into signed 8-bit blocks ($q_i \in [-127, 127]$ with scale $d_x = \max_i |x_i| / 127$ and precomputed block sum $s_q = \sum q_i$ or $s_x = d_x \sum q_i$):

- **Symmetric 4-bit (`Q4_0` / `GGML Q4_0`)**:
  $$\sum_{i=0}^{31} d_w (n_i - 8)\, x_i \approx d_w \left( d_x \sum_{i=0}^{31} n_i q_i - 8 s_x \right)$$
  Because $n_i \in [0, 15]$ has top bit 0, the integer dot product $\sum n_i q_i$ executes directly in hardware unsigned×signed / signed×signed 8-bit instructions:
  - **x86_64 AVX2**: `_mm256_maddubs_epi16` + `_mm256_madd_epi16`
  - **x86_64 AVX-512 VNNI**: `_mm512_dpbusd_epi32` (64 MACs/instruction)
  - **ARM64 NEON**: `vdotq_s32` (`dotprod`, 16 MACs/instruction)
  - **CUDA**: `__dp4a` (4 MACs/instruction, zero `I2F` conversions on weights)

- **Asymmetric Super-Block 4-bit (`GGML Q4_K`)**:
  $$\sum_{j=0}^{7} \sum_{i=0}^{31} (d \cdot sc_j \cdot n_{j,i} - d_{\min} \cdot m_j)\, x_{j,i} \approx \sum_{j=0}^{7} \left( d \cdot sc_j \cdot d_{x,j} \sum_{i=0}^{31} n_{j,i} q_{j,i} - d_{\min} \cdot m_j \cdot s_{x,j} \right)$$
  Precomputing $s_{x,j}$ once per GEMV eliminates all per-row activation summation and cuts instruction count by ~4–8×.

---

## 6. Compute & Memory Roofline Analysis (30B Q4)

For a single autoregressive decode step ($T = 1$, short context $S \ll 10^4$):

- **FLOPs per token**: $\approx 2 \times 26.51 \times 10^9 = \mathbf{53.0\text{ GFLOPs}}$
- **Weights read per token (`Q4_K_M`)**: $\approx \mathbf{15.0\text{–}16.5\text{ GB}}$
- **Arithmetic intensity**:
  $$\text{AI}_{\text{decode}} = \frac{53.0\text{ GFLOPs}}{15.5\text{ GB}} \approx \mathbf{3.4\text{ FLOPs / byte}}$$

Modern GPUs have compute-to-bandwidth ridge points of **50–150+ FLOPs/byte**, so single-batch decode ($T = 1$) is strictly **memory-bandwidth bound**, with an absolute hardware ceiling of:

$$\text{tok/s}_{\max} = \frac{\text{Memory Bandwidth (GB/s)}}{\text{Active Model Size (GB)}}$$

| Hardware | Peak Memory Bandwidth | Theoretical Ceiling (15.5 GB) | Realistic Practical Peak (~80%) |
| --- | ---: | ---: | ---: |
| Laptop/VM CPU (DDR4/DDR5, 2–8 cores) | 30–60 GB/s | 1.9–3.9 tok/s | 1.5–3.2 tok/s |
| Apple M3/M4 Pro / Max | 150–400 GB/s | 9.7–25.8 tok/s | 7.5–21 tok/s |
| NVIDIA L4 (24 GB GDDR6) | 300 GB/s | 19.3 tok/s | 15–16.5 tok/s |
| NVIDIA T4 (16 GB GDDR6) | 320 GB/s | 20.6 tok/s *(tight VRAM)* | partial offload |
| NVIDIA RTX 4090 (24 GB GDDR6X) | 1,008 GB/s | 65.0 tok/s | 48–55 tok/s |
| NVIDIA A100 (40/80 GB HBM2e) | 1,555–2,039 GB/s | 100–131 tok/s | 65–95 tok/s |
| NVIDIA H100 (80 GB HBM3) | 3,350 GB/s | 216 tok/s | 130–170 tok/s |

By contrast, during prompt **prefill** ($T \gg 1$), each weight byte is reused across $T$ tokens ($\text{AI}_{\text{prefill}} \approx 3.4 \cdot T$), shifting execution from bandwidth-bound to compute-bound.

---

## 7. Tensor Name Mapping (HuggingFace ↔ `llama.cpp` GGUF)

| Canonical / HuggingFace Key (`model.language_model.*`) | `llama.cpp` GGUF Key | Shape (30B) |
| --- | --- | --- |
| `embed_tokens.weight` | `token_embd.weight` | `[202048, 6656]` |
| `layers.{l}.input_layernorm.weight` | `blk.{l}.attn_norm.weight` | `[6656]` *(+1 baked in GGUF)* |
| `layers.{l}.self_attn.q_proj.weight` | `blk.{l}.attn_q.weight` | `[4096, 6656]` *(interleaved in GGUF)* |
| `layers.{l}.self_attn.k_proj.weight` | `blk.{l}.attn_k.weight` | `[256, 6656]` *(interleaved in GGUF)* |
| `layers.{l}.self_attn.v_proj.weight` | `blk.{l}.attn_v.weight` | `[256, 6656]` |
| `layers.{l}.self_attn.gate_proj.weight` | `blk.{l}.attn_gate.weight` | `[4096, 6656]` |
| `layers.{l}.self_attn.q_norm.weight` *(optional)* | `blk.{l}.attn_q_norm.weight` | `[128]` *($\gamma_{qk} = 3.87$)* |
| `layers.{l}.self_attn.k_norm.weight` *(optional)* | `blk.{l}.attn_k_norm.weight` | `[128]` *($1.0$)* |
| `layers.{l}.self_attn.o_proj.weight` | `blk.{l}.attn_output.weight` | `[6656, 4096]` |
| `layers.{l}.post_attention_layernorm.weight` | `blk.{l}.post_attention_norm.weight` | `[6656]` *(+1 baked in GGUF)* |
| `layers.{l}.pre_feedforward_layernorm.weight` | `blk.{l}.ffn_norm.weight` | `[6656]` *(+1 baked in GGUF)* |
| `layers.{l}.mlp.gate_proj.weight` | `blk.{l}.ffn_gate.weight` | `[19968, 6656]` |
| `layers.{l}.mlp.up_proj.weight` | `blk.{l}.ffn_up.weight` | `[19968, 6656]` |
| `layers.{l}.mlp.down_proj.weight` | `blk.{l}.ffn_down.weight` | `[6656, 19968]` |
| `layers.{l}.post_feedforward_layernorm.weight` | `blk.{l}.post_ffw_norm.weight` | `[6656]` *(+1 baked in GGUF)* |
| `norm.weight` | `output_norm.weight` | `[6656]` |
| `lm_head.weight` | `output.weight` | `[202048, 6656]` |
| `model.vision_tower.patch_embedder.patch_embedding.weight` | `v.patch_embd.weight` | `[1536, 1176]` |
| `model.vision_tower.patch_embedder.position_embedding_table.weight` | `v.position_embd.weight` | `[576, 1536]` |
| `model.vision_tower.layers.{l}.*` | `v.blk.{l}.*` | ViT-G/14 (`50` layers) |
| `model.vision_adapter.fc1.weight` / `fc2.weight` | `mm.0.weight` / `mm.2.weight` | `[6144, 6144]` |
| `model.vision_projection.weight` | `mm.proj.weight` | `[6656, 6144]` |
