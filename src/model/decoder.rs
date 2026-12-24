//! Muse-Glimmer-1.5-30B language model decoder forward pass.
//!
//! Implements the exact `MuseGlimmerForConditionalGeneration` text architecture:
//! - Weightless RMSNorm on token embeddings
//! - Centered `(1 + w)` RMSNorm for pre/post-attention and pre/post-FFN
//! - Decoupled `head_dim`, GQA, scaleless QK-norm with `qk_scale_factor`
//! - Per-layer NeoX RoPE / NoPE (`layer_rope_theta`)
//! - Per-layer sliding-window or full causal attention (`layer_types`)
//! - Sigmoid output gate (`gate_proj`)
//! - SwiGLU MLP
//! - Final standard RMSNorm, LM head (tied or untied), `output_multiplier`, and tanh softcap

use crate::model::config::TextConfig;
use crate::core::error::{Error, Result};
use crate::kernels::cpu::MultiGemmOut;
use crate::kernels::cuda::{GpuForwardOutcome, GpuKvCache, LayerUploadSpec};
use crate::kernels::{scalar, Backend};
use crate::model::kv_cache::KvCache;
use crate::formats::safetensors::{SafetensorsStore, TensorHandle};
use crate::core::tensor::TensorView;

/// Pre-materialized 1D norm weights for a single decoder layer (tiny memory footprint).
pub struct DecoderLayerNorms {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub pre_feedforward_layernorm: Vec<f32>,
    pub post_feedforward_layernorm: Vec<f32>,
    /// Optional explicit per-head Q/K norm weights (present in llama.cpp GGUFs).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
}

/// Pre-resolved O(1) tensor handles for a single decoder layer (zero string formatting in hot loop).
struct DecoderLayerHandles {
    wq: TensorHandle,
    wk: TensorHandle,
    wv: TensorHandle,
    wg: TensorHandle,
    wo: TensorHandle,
    w_mg: TensorHandle,
    w_mu: TensorHandle,
    w_md: TensorHandle,
}

/// Precomputed `cos`/`sin` NeoX RoPE table for a given `theta`.
struct RopeCache {
    theta: f32,
    head_dim: usize,
    max_pos: usize,
    cos: Vec<f32>, // [max_pos, head_dim / 2]
    sin: Vec<f32>, // [max_pos, head_dim / 2]
}

impl RopeCache {
    fn new(theta: f32, head_dim: usize, max_pos: usize) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; max_pos * half];
        let mut sin = vec![0.0f32; max_pos * half];
        let inv_freqs: Vec<f64> = (0..half)
            .map(|j| 1.0 / (theta as f64).powf((2 * j) as f64 / head_dim as f64))
            .collect();
        for pos in 0..max_pos {
            let p = pos as f64;
            let row = pos * half;
            for j in 0..half {
                let angle = p * inv_freqs[j];
                cos[row + j] = angle.cos() as f32;
                sin[row + j] = angle.sin() as f32;
            }
        }
        Self {
            theta,
            head_dim,
            max_pos,
            cos,
            sin,
        }
    }

    #[inline]
    fn apply(&self, vec: &mut [f32], num_heads: usize, pos: usize, interleaved: bool) {
        let half = self.head_dim / 2;
        if pos < self.max_pos {
            let crow = &self.cos[pos * half..(pos + 1) * half];
            let srow = &self.sin[pos * half..(pos + 1) * half];
            if interleaved {
                for h in 0..num_heads {
                    let vh = &mut vec[h * self.head_dim..(h + 1) * self.head_dim];
                    for j in 0..half {
                        let x0 = vh[2 * j];
                        let x1 = vh[2 * j + 1];
                        let c = crow[j];
                        let s = srow[j];
                        vh[2 * j] = x0 * c - x1 * s;
                        vh[2 * j + 1] = x1 * c + x0 * s;
                    }
                }
            } else {
                for h in 0..num_heads {
                    let vh = &mut vec[h * self.head_dim..(h + 1) * self.head_dim];
                    for j in 0..half {
                        let x0 = vh[j];
                        let x1 = vh[j + half];
                        let c = crow[j];
                        let s = srow[j];
                        vh[j] = x0 * c - x1 * s;
                        vh[j + half] = x1 * c + x0 * s;
                    }
                }
            }
        } else {
            apply_rope_dynamic(vec, num_heads, self.head_dim, pos, self.theta, interleaved);
        }
    }
}

fn apply_rope_dynamic(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
    interleaved: bool,
) {
    let half = head_dim / 2;
    let p = pos as f64;
    for h in 0..num_heads {
        let vh = &mut vec[h * head_dim..(h + 1) * head_dim];
        for j in 0..half {
            let inv_freq = 1.0 / (theta as f64).powf((2 * j) as f64 / head_dim as f64);
            let angle = p * inv_freq;
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            if interleaved {
                let x0 = vh[2 * j];
                let x1 = vh[2 * j + 1];
                vh[2 * j] = x0 * c - x1 * s;
                vh[2 * j + 1] = x1 * c + x0 * s;
            } else {
                let x0 = vh[j];
                let x1 = vh[j + half];
                vh[j] = x0 * c - x1 * s;
                vh[j + half] = x1 * c + x0 * s;
            }
        }
    }
}

/// Optional hidden-state tap for speculative drafters (e.g., DFlash / DFlash-2).
pub struct HiddenTap<'a> {
    /// 0-based target layer indices whose post-layer hidden states are captured.
    pub layer_ids: &'a [usize],
    /// Output buffer of shape `[seq_len, layer_ids.len() * hidden_size]` (token-major).
    pub out: &'a mut Vec<f32>,
}

/// Reusable scratch buffers to avoid heap allocations during decode steps.
pub struct DecoderScratch {
    pub x: Vec<f32>,
    pub norm_x: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_gate: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub mlp_gate: Vec<f32>,
    pub mlp_up: Vec<f32>,
    pub mlp_down: Vec<f32>,
    pub scores: Vec<f32>,
}

impl DecoderScratch {
    pub fn new() -> Self {
        Self {
            x: Vec::new(),
            norm_x: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn_gate: Vec::new(),
            attn_out: Vec::new(),
            proj_out: Vec::new(),
            mlp_gate: Vec::new(),
            mlp_up: Vec::new(),
            mlp_down: Vec::new(),
            scores: Vec::new(),
        }
    }

    fn ensure(&mut self, cfg: &TextConfig, seq_len: usize, max_kv_len: usize) {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        self.x.resize(seq_len * h, 0.0);
        self.norm_x.resize(seq_len * h, 0.0);
        self.q.resize(seq_len * q_dim, 0.0);
        self.k.resize(seq_len * kv_dim, 0.0);
        self.v.resize(seq_len * kv_dim, 0.0);
        self.attn_gate.resize(seq_len * q_dim, 0.0);
        self.attn_out.resize(seq_len * q_dim, 0.0);
        self.proj_out.resize(seq_len * h, 0.0);
        self.mlp_gate.resize(seq_len * inter, 0.0);
        self.mlp_up.resize(seq_len * inter, 0.0);
        self.mlp_down.resize(seq_len * h, 0.0);
        self.scores
            .resize(cfg.num_attention_heads * max_kv_len.max(1), 0.0);
    }
}

impl Default for DecoderScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Loaded Muse-Glimmer language decoder state (norm caches, pre-resolved weight handles, RoPE tables).
pub struct TextDecoder {
    pub layer_norms: Vec<DecoderLayerNorms>,
    pub final_norm: Vec<f32>,
    embed_handle: TensorHandle,
    lm_head_handle: TensorHandle,
    layer_handles: Vec<DecoderLayerHandles>,
    rope_caches: Vec<RopeCache>,
}

impl TextDecoder {
    /// Validate required weights and pre-materialize 1D norm vectors, handles & RoPE tables.
    pub fn load(cfg: &TextConfig, store: &SafetensorsStore) -> Result<Self> {
        let embed_handle = resolve_text_handle(store, "embed_tokens.weight")?;
        let lm_head_handle = store
            .resolve_any(&[
                "lm_head.weight",
                "model.language_model.lm_head.weight",
                "language_model.lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "language_model.embed_tokens.weight",
                "embed_tokens.weight",
            ])
            .ok_or_else(|| Error::Model("missing lm_head.weight / embed_tokens.weight".into()))?;

        let mut layer_norms = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_handles = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let input_layernorm =
                get_text_tensor(store, &format!("layers.{l}.input_layernorm.weight"))?.to_f32_vec();
            let post_attention_layernorm = get_text_tensor(
                store,
                &format!("layers.{l}.post_attention_layernorm.weight"),
            )?
            .to_f32_vec();
            let pre_feedforward_layernorm = get_text_tensor(
                store,
                &format!("layers.{l}.pre_feedforward_layernorm.weight"),
            )?
            .to_f32_vec();
            let post_feedforward_layernorm = get_text_tensor(
                store,
                &format!("layers.{l}.post_feedforward_layernorm.weight"),
            )?
            .to_f32_vec();
            let q_norm = try_text_tensor(store, &format!("layers.{l}.self_attn.q_norm.weight"))
                .map(|t| t.to_f32_vec());
            let k_norm = try_text_tensor(store, &format!("layers.{l}.self_attn.k_norm.weight"))
                .map(|t| t.to_f32_vec());

            layer_norms.push(DecoderLayerNorms {
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                q_norm,
                k_norm,
            });
            layer_handles.push(DecoderLayerHandles {
                wq: resolve_text_handle(store, &format!("layers.{l}.self_attn.q_proj.weight"))?,
                wk: resolve_text_handle(store, &format!("layers.{l}.self_attn.k_proj.weight"))?,
                wv: resolve_text_handle(store, &format!("layers.{l}.self_attn.v_proj.weight"))?,
                wg: resolve_text_handle(store, &format!("layers.{l}.self_attn.gate_proj.weight"))?,
                wo: resolve_text_handle(store, &format!("layers.{l}.self_attn.o_proj.weight"))?,
                w_mg: resolve_text_handle(store, &format!("layers.{l}.mlp.gate_proj.weight"))?,
                w_mu: resolve_text_handle(store, &format!("layers.{l}.mlp.up_proj.weight"))?,
                w_md: resolve_text_handle(store, &format!("layers.{l}.mlp.down_proj.weight"))?,
            });
        }
        let final_norm = get_text_tensor(store, "norm.weight")?.to_f32_vec();

        // Precompute RoPE tables for each unique positive theta (up to 4096 positions initially).
        let table_len = cfg.max_position_embeddings.clamp(64, 4096);
        let mut rope_caches: Vec<RopeCache> = Vec::new();
        for &theta in &cfg.layer_rope_theta {
            if theta > 0.0 && !rope_caches.iter().any(|c| (c.theta - theta).abs() < 1e-3) {
                rope_caches.push(RopeCache::new(theta, cfg.head_dim, table_len));
            }
        }

        Ok(Self {
            layer_norms,
            final_norm,
            embed_handle,
            lm_head_handle,
            layer_handles,
            rope_caches,
        })
    }

    /// Pre-upload as many whole decoder layers (and `lm_head`) as fit into CUDA VRAM.
    /// Returns the number of GPU-resident layers (0 on CPU).
    pub fn prepare_cuda(
        &self,
        cfg: &TextConfig,
        store: &SafetensorsStore,
        backend: &Backend,
    ) -> Result<usize> {
        let Some(ref cuda) = backend.cuda else {
            return Ok(0);
        };
        let specs: Vec<LayerUploadSpec<'_>> = self
            .layer_norms
            .iter()
            .zip(self.layer_handles.iter())
            .map(|(n, h)| LayerUploadSpec {
                input_ln: &n.input_layernorm,
                post_attn_ln: &n.post_attention_layernorm,
                pre_ffn_ln: &n.pre_feedforward_layernorm,
                post_ffn_ln: &n.post_feedforward_layernorm,
                q_norm: n.q_norm.as_deref(),
                k_norm: n.k_norm.as_deref(),
                wq: store.view(h.wq),
                wk: store.view(h.wk),
                wv: store.view(h.wv),
                wg: store.view(h.wg),
                wo: store.view(h.wo),
                w_mg: store.view(h.w_mg),
                w_mu: store.view(h.w_mu),
                w_md: store.view(h.w_md),
            })
            .collect();
        let lm_head = store.view(self.lm_head_handle);
        cuda.prepare_decoder(cfg, &specs, &self.final_norm, &lm_head)
    }

    /// Embed `tokens` into `out[tokens.len(), hidden_size]` with weightless RMSNorm.
    pub fn embed_tokens(
        &self,
        cfg: &TextConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        tokens: &[u32],
        out: &mut [f32],
    ) -> Result<()> {
        let wte = store.view(self.embed_handle);
        backend.embedding_lookup(out, tokens, &wte, cfg.hidden_size);
        scalar::rmsnorm_noscale_inplace(out, tokens.len(), cfg.hidden_size, cfg.rms_norm_eps);
        Ok(())
    }

    /// Run forward pass for token IDs starting at `start_pos`, writing last-token logits.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens(
        &self,
        cfg: &TextConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        kv: &mut KvCache,
        gpu_kv: Option<&mut GpuKvCache>,
        scratch: &mut DecoderScratch,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        self.forward_tokens_ext(
            cfg, store, backend, kv, gpu_kv, scratch, tokens, start_pos, out_logits, false, None,
        )
    }

    /// Extended forward pass for token IDs with optional all-position logits and hidden-state tap.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_ext(
        &self,
        cfg: &TextConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        kv: &mut KvCache,
        gpu_kv: Option<&mut GpuKvCache>,
        scratch: &mut DecoderScratch,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
        all_logits: bool,
        tap: Option<&mut HiddenTap<'_>>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::Model("empty token sequence".into()));
        }
        let seq_len = tokens.len();
        scratch.ensure(cfg, seq_len, start_pos + seq_len);
        self.embed_tokens(cfg, store, backend, tokens, &mut scratch.x)?;
        self.forward_hidden(
            cfg, store, backend, kv, gpu_kv, scratch, seq_len, start_pos, out_logits, all_logits,
            tap, None,
        )
    }

    /// Greedy speculative verification forward pass: computes per-position argmax token IDs
    /// directly on GPU (avoiding multi-MB logits D2H copies), falling back to CPU argmax on CPU
    /// or partial GPU offload.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_verify_greedy(
        &self,
        cfg: &TextConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        kv: &mut KvCache,
        gpu_kv: Option<&mut GpuKvCache>,
        scratch: &mut DecoderScratch,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
        out_argmax: &mut [u32],
        tap: Option<&mut HiddenTap<'_>>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::Model("empty token sequence".into()));
        }
        let seq_len = tokens.len();
        scratch.ensure(cfg, seq_len, start_pos + seq_len);
        self.embed_tokens(cfg, store, backend, tokens, &mut scratch.x)?;
        self.forward_hidden(
            cfg,
            store,
            backend,
            kv,
            gpu_kv,
            scratch,
            seq_len,
            start_pos,
            out_logits,
            true,
            tap,
            Some(out_argmax),
        )
    }

    /// Run forward pass for pre-computed input embeddings `[seq_len, hidden_size]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeddings(
        &self,
        cfg: &TextConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        kv: &mut KvCache,
        gpu_kv: Option<&mut GpuKvCache>,
        scratch: &mut DecoderScratch,
        embeddings: &[f32],
        seq_len: usize,
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        self.forward_embeddings_ext(
            cfg, store, backend, kv, gpu_kv, scratch, embeddings, seq_len, start_pos, out_logits,
            false, None,
        )
    }

    /// Extended forward pass for pre-computed embeddings with optional all-position logits and hidden-state tap.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeddings_ext(
        &self,
        cfg: &TextConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        kv: &mut KvCache,
        gpu_kv: Option<&mut GpuKvCache>,
        scratch: &mut DecoderScratch,
        embeddings: &[f32],
        seq_len: usize,
        start_pos: usize,
        out_logits: &mut [f32],
        all_logits: bool,
        tap: Option<&mut HiddenTap<'_>>,
    ) -> Result<()> {
        if seq_len == 0 || embeddings.len() != seq_len * cfg.hidden_size {
            return Err(Error::Model("invalid input embeddings shape".into()));
        }
        scratch.ensure(cfg, seq_len, start_pos + seq_len);
        scratch.x.copy_from_slice(embeddings);
        self.forward_hidden(
            cfg, store, backend, kv, gpu_kv, scratch, seq_len, start_pos, out_logits, all_logits,
            tap, None,
        )
    }

    /// Expose the resolved `lm_head` tensor handle (for drafters sharing the target LM head).
    #[inline]
    pub fn lm_head_handle(&self) -> TensorHandle {
        self.lm_head_handle
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hidden(
        &self,
        cfg: &TextConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        kv: &mut KvCache,
        gpu_kv: Option<&mut GpuKvCache>,
        scratch: &mut DecoderScratch,
        seq_len: usize,
        start_pos: usize,
        out_logits: &mut [f32],
        all_logits: bool,
        mut tap: Option<&mut HiddenTap<'_>>,
        mut out_argmax: Option<&mut [u32]>,
    ) -> Result<()> {
        let h = cfg.hidden_size;
        if let Some(ref mut t) = tap {
            t.out.resize(seq_len * t.layer_ids.len() * h, 0.0);
        }

        let mut start_layer = 0usize;
        if let (Some(ref cuda), Some(gkv)) = (&backend.cuda, gpu_kv) {
            let outcome = match tap.as_deref_mut() {
                Some(t) => cuda.forward_decoder_ext(
                    cfg,
                    gkv,
                    &mut scratch.x,
                    seq_len,
                    start_pos,
                    out_logits,
                    all_logits,
                    Some((t.layer_ids, t.out.as_mut_slice())),
                    out_argmax.as_deref_mut(),
                )?,
                None => cuda.forward_decoder_ext(
                    cfg,
                    gkv,
                    &mut scratch.x,
                    seq_len,
                    start_pos,
                    out_logits,
                    all_logits,
                    None,
                    out_argmax.as_deref_mut(),
                )?,
            };
            match outcome {
                GpuForwardOutcome::Complete => {
                    kv.set_current_pos(start_pos + seq_len);
                    return Ok(());
                }
                GpuForwardOutcome::ContinueOnCpuFromLayer(next_l) => {
                    start_layer = next_l;
                }
            }
        }

        let cpu = &backend.cpu;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;

        for l in start_layer..cfg.num_hidden_layers {
            let norms = &self.layer_norms[l];
            let handles = &self.layer_handles[l];

            // 1. Pre-attention RMSNorm (centered `1 + w` for HF, standard `w` for pre-centered GGUF)
            apply_layer_rmsnorm(
                &mut scratch.norm_x,
                &scratch.x,
                &norms.input_layernorm,
                seq_len,
                h,
                cfg.rms_norm_eps,
                cfg.norms_precentered,
            );

            // 2. Q, K, V, Gate projections fused (quantize `norm_x` once + 1 work-stealing dispatch)
            let wq = store.view(handles.wq);
            let wk = store.view(handles.wk);
            let wv = store.view(handles.wv);
            let wg = store.view(handles.wg);
            let mut qkvg_outs = [
                MultiGemmOut {
                    out: &mut scratch.q,
                    w: wq,
                    n: q_dim,
                },
                MultiGemmOut {
                    out: &mut scratch.k,
                    w: wk,
                    n: kv_dim,
                },
                MultiGemmOut {
                    out: &mut scratch.v,
                    w: wv,
                    n: kv_dim,
                },
                MultiGemmOut {
                    out: &mut scratch.attn_gate,
                    w: wg,
                    n: q_dim,
                },
            ];
            cpu.gemm_multi(&scratch.norm_x, &mut qkvg_outs, seq_len, h);

            // 3. QK-Norm
            if let Some(ref wqn) = norms.q_norm {
                rmsnorm_inplace(
                    &mut scratch.q,
                    wqn,
                    seq_len * cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            } else {
                scalar::rmsnorm_noscale_inplace(
                    &mut scratch.q,
                    seq_len * cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
                scalar::vec_scale_inplace(&mut scratch.q, cfg.qk_scale_factor);
            }
            if let Some(ref wkn) = norms.k_norm {
                rmsnorm_inplace(
                    &mut scratch.k,
                    wkn,
                    seq_len * cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            } else {
                scalar::rmsnorm_noscale_inplace(
                    &mut scratch.k,
                    seq_len * cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            }

            // 4. Optional RoPE (NeoX for HF, interleaved for llama.cpp GGUF; skipped on NoPE layers)
            let theta = cfg.layer_rope_theta[l];
            if theta > 0.0 {
                let cache = self
                    .rope_caches
                    .iter()
                    .find(|c| (c.theta - theta).abs() < 1e-3);
                for t in 0..seq_len {
                    let pos = start_pos + t;
                    let qt = &mut scratch.q[t * q_dim..(t + 1) * q_dim];
                    let kt = &mut scratch.k[t * kv_dim..(t + 1) * kv_dim];
                    if let Some(rc) = cache {
                        rc.apply(qt, cfg.num_attention_heads, pos, cfg.rope_interleaved);
                        rc.apply(kt, cfg.num_key_value_heads, pos, cfg.rope_interleaved);
                    } else {
                        apply_rope_dynamic(
                            qt,
                            cfg.num_attention_heads,
                            cfg.head_dim,
                            pos,
                            theta,
                            cfg.rope_interleaved,
                        );
                        apply_rope_dynamic(
                            kt,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos,
                            theta,
                            cfg.rope_interleaved,
                        );
                    }
                }
            }

            // 5 & 6. Store K, V into layer KV cache and run parallel causal GQA attention per token
            let n_heads = cfg.num_attention_heads;
            let head_dim = cfg.head_dim;
            let score_stride = (start_pos + seq_len).max(1);
            for t in 0..seq_len {
                let q_pos = start_pos + t;
                kv.store(
                    l,
                    q_pos,
                    &scratch.k[t * kv_dim..(t + 1) * kv_dim],
                    &scratch.v[t * kv_dim..(t + 1) * kv_dim],
                );
                let k_start = kv.k_start(l, q_pos);
                let kv_len = q_pos - k_start + 1;
                let qt = &scratch.q[t * q_dim..(t + 1) * q_dim];
                let out_t = &mut scratch.attn_out[t * q_dim..(t + 1) * q_dim];

                if n_heads >= 4 && kv_len >= 16 && cpu.pool.num_threads() > 1 {
                    let out_ptr = SyncPtr(out_t.as_mut_ptr());
                    let scores_ptr = SyncPtr(scratch.scores.as_mut_ptr());
                    let kv_ref: &KvCache = kv;
                    cpu.pool.parallel_for(n_heads, |h_start, h_end| {
                        for head in h_start..h_end {
                            let kv_head = head / gqa_group;
                            let qh = &qt[head * head_dim..(head + 1) * head_dim];
                            let scores = unsafe {
                                std::slice::from_raw_parts_mut(
                                    scores_ptr.add(head * score_stride),
                                    kv_len,
                                )
                            };
                            for (i, s) in scores.iter_mut().enumerate() {
                                let k_row = kv_ref.k_at(l, k_start + i);
                                let kh = &k_row[kv_head * head_dim..(kv_head + 1) * head_dim];
                                *s = cpu.dot_f32(qh, kh) * attn_scale;
                            }
                            scalar::softmax_inplace(scores);

                            let oh = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out_ptr.add(head * head_dim),
                                    head_dim,
                                )
                            };
                            oh.fill(0.0);
                            for (i, &p) in scores.iter().enumerate() {
                                let v_row = kv_ref.v_at(l, k_start + i);
                                let vh = &v_row[kv_head * head_dim..(kv_head + 1) * head_dim];
                                cpu.axpy_f32(oh, vh, p);
                            }
                        }
                    });
                } else {
                    for head in 0..n_heads {
                        let kv_head = head / gqa_group;
                        let qh = &qt[head * head_dim..(head + 1) * head_dim];
                        let scores = &mut scratch.scores[..kv_len];
                        for (i, s) in scores.iter_mut().enumerate() {
                            let k_row = kv.k_at(l, k_start + i);
                            let kh = &k_row[kv_head * head_dim..(kv_head + 1) * head_dim];
                            *s = cpu.dot_f32(qh, kh) * attn_scale;
                        }
                        scalar::softmax_inplace(scores);

                        let oh = &mut out_t[head * head_dim..(head + 1) * head_dim];
                        oh.fill(0.0);
                        for (i, &p) in scores.iter().enumerate() {
                            let v_row = kv.v_at(l, k_start + i);
                            let vh = &v_row[kv_head * head_dim..(kv_head + 1) * head_dim];
                            cpu.axpy_f32(oh, vh, p);
                        }
                    }
                }
            }

            // 7. Sigmoid output gate (parallelized for large vectors)
            parallel_sigmoid_gate(cpu, &mut scratch.attn_out, &scratch.attn_gate);

            // 8. Output projection
            let wo = store.view(handles.wo);
            cpu.gemm(
                &mut scratch.proj_out,
                &scratch.attn_out,
                &wo,
                None,
                seq_len,
                h,
                q_dim,
            );

            // 9. Post-attention RMSNorm (post_norm_eps) + residual
            apply_layer_rmsnorm(
                &mut scratch.norm_x,
                &scratch.proj_out,
                &norms.post_attention_layernorm,
                seq_len,
                h,
                cfg.post_norm_eps,
                cfg.norms_precentered,
            );
            scalar::vec_add_inplace(&mut scratch.x, &scratch.norm_x);

            // 10. Pre-FFN RMSNorm (rms_norm_eps)
            apply_layer_rmsnorm(
                &mut scratch.norm_x,
                &scratch.x,
                &norms.pre_feedforward_layernorm,
                seq_len,
                h,
                cfg.rms_norm_eps,
                cfg.norms_precentered,
            );

            // 11. SwiGLU MLP (fused Gate + Up projection sharing `norm_x`)
            let w_mg = store.view(handles.w_mg);
            let w_mu = store.view(handles.w_mu);
            let w_md = store.view(handles.w_md);
            let mut mlp_outs = [
                MultiGemmOut {
                    out: &mut scratch.mlp_gate,
                    w: w_mg,
                    n: inter,
                },
                MultiGemmOut {
                    out: &mut scratch.mlp_up,
                    w: w_mu,
                    n: inter,
                },
            ];
            cpu.gemm_multi(&scratch.norm_x, &mut mlp_outs, seq_len, h);
            parallel_swiglu(cpu, &mut scratch.mlp_gate, &scratch.mlp_up);
            cpu.gemm(
                &mut scratch.mlp_down,
                &scratch.mlp_gate,
                &w_md,
                None,
                seq_len,
                h,
                inter,
            );

            // 12. Post-FFN RMSNorm (post_norm_eps) + residual
            apply_layer_rmsnorm(
                &mut scratch.norm_x,
                &scratch.mlp_down,
                &norms.post_feedforward_layernorm,
                seq_len,
                h,
                cfg.post_norm_eps,
                cfg.norms_precentered,
            );
            scalar::vec_add_inplace(&mut scratch.x, &scratch.norm_x);

            // Capture tapped hidden states for speculative drafter if requested.
            if let Some(ref mut t) = tap {
                let n_taps = t.layer_ids.len();
                let stride = n_taps * h;
                for (slot, &tid) in t.layer_ids.iter().enumerate() {
                    if tid == l {
                        for tok in 0..seq_len {
                            let dst = tok * stride + slot * h;
                            let src = tok * h;
                            t.out[dst..dst + h].copy_from_slice(&scratch.x[src..src + h]);
                        }
                    }
                }
            }
        }

        kv.set_current_pos(start_pos + seq_len);

        let w_lm = store.view(self.lm_head_handle);
        if all_logits {
            // Final standard RMSNorm + LM head + softcap for ALL `seq_len` positions
            scalar::rmsnorm(
                &mut scratch.norm_x[..seq_len * h],
                &scratch.x[..seq_len * h],
                &self.final_norm,
                seq_len,
                h,
                cfg.rms_norm_eps,
            );
            let total_logits = seq_len * cfg.vocab_size;
            cpu.gemm(
                &mut out_logits[..total_logits],
                &scratch.norm_x[..seq_len * h],
                &w_lm,
                None,
                seq_len,
                cfg.vocab_size,
                h,
            );
            parallel_logit_softcap(
                cpu,
                &mut out_logits[..total_logits],
                cfg.output_multiplier,
                cfg.final_logit_softcapping,
            );
            if let Some(argmax_out) = out_argmax {
                let vocab = cfg.vocab_size;
                for (pos, dst) in argmax_out.iter_mut().take(seq_len).enumerate() {
                    let row = &out_logits[pos * vocab..(pos + 1) * vocab];
                    let mut best_i = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    for (i, &v) in row.iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_i = i;
                        }
                    }
                    *dst = best_i as u32;
                }
            }
        } else {
            // Final standard (non-centered) RMSNorm on last token
            let last_x = &scratch.x[(seq_len - 1) * h..seq_len * h];
            let last_norm = &mut scratch.norm_x[..h];
            scalar::rmsnorm(last_norm, last_x, &self.final_norm, 1, h, cfg.rms_norm_eps);

            // LM head (or tied embed_tokens.weight)
            cpu.gemm(
                &mut out_logits[..cfg.vocab_size],
                last_norm,
                &w_lm,
                None,
                1,
                cfg.vocab_size,
                h,
            );

            // Pre-scale by output_multiplier and apply Gemma-style tanh softcap (parallelized)
            parallel_logit_softcap(
                cpu,
                &mut out_logits[..cfg.vocab_size],
                cfg.output_multiplier,
                cfg.final_logit_softcapping,
            );
        }
        Ok(())
    }
}

fn parallel_swiglu(cpu: &crate::kernels::cpu::CpuBackend, gate: &mut [f32], up: &[f32]) {
    let n = gate.len();
    if n < 4096 || cpu.pool.num_threads() <= 1 {
        scalar::swiglu_inplace(gate, up);
        return;
    }
    let gp = SyncPtr(gate.as_mut_ptr());
    cpu.pool.parallel_for(n, |start, end| {
        let g = unsafe { std::slice::from_raw_parts_mut(gp.add(start), end - start) };
        scalar::swiglu_inplace(g, &up[start..end]);
    });
}

fn parallel_sigmoid_gate(cpu: &crate::kernels::cpu::CpuBackend, out: &mut [f32], gate: &[f32]) {
    let n = out.len();
    if n < 4096 || cpu.pool.num_threads() <= 1 {
        scalar::sigmoid_gate_inplace(out, gate);
        return;
    }
    let op = SyncPtr(out.as_mut_ptr());
    cpu.pool.parallel_for(n, |start, end| {
        let o = unsafe { std::slice::from_raw_parts_mut(op.add(start), end - start) };
        scalar::sigmoid_gate_inplace(o, &gate[start..end]);
    });
}

fn parallel_logit_softcap(
    cpu: &crate::kernels::cpu::CpuBackend,
    logits: &mut [f32],
    output_multiplier: f32,
    softcap: f32,
) {
    let n = logits.len();
    if n < 4096 || cpu.pool.num_threads() <= 1 {
        scalar::logit_softcap_inplace(logits, output_multiplier, softcap);
        return;
    }
    let lp = SyncPtr(logits.as_mut_ptr());
    cpu.pool.parallel_for(n, |start, end| {
        let slice = unsafe { std::slice::from_raw_parts_mut(lp.add(start), end - start) };
        scalar::logit_softcap_inplace(slice, output_multiplier, softcap);
    });
}

fn apply_layer_rmsnorm(
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
    precentered: bool,
) {
    if precentered {
        scalar::rmsnorm(out, x, weight, rows, dim, eps);
    } else {
        scalar::rmsnorm_1p(out, x, weight, rows, dim, eps);
    }
}

fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], rows: usize, dim: usize, eps: f32) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let sum_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv_rms = 1.0f32 / ((sum_sq / dim as f64) as f32 + eps).sqrt();
        for i in 0..dim {
            row[i] = row[i] * inv_rms * weight[i];
        }
    }
}

#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);

// SAFETY: Callers guarantee disjoint index ranges per worker thread.
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

impl SyncPtr {
    #[inline]
    unsafe fn add(self, offset: usize) -> *mut f32 {
        self.0.add(offset)
    }
}

fn resolve_text_handle(store: &SafetensorsStore, suffix: &str) -> Result<TensorHandle> {
    let c1 = format!("model.language_model.{suffix}");
    let c2 = format!("language_model.{suffix}");
    let c3 = format!("model.{suffix}");
    store
        .resolve_any(&[c1.as_str(), c2.as_str(), c3.as_str(), suffix])
        .ok_or_else(|| Error::Model(format!("missing text weight tensor '{suffix}'")))
}

pub fn try_text_tensor<'a>(store: &'a SafetensorsStore, suffix: &str) -> Option<TensorView<'a>> {
    let c1 = format!("model.language_model.{suffix}");
    let c2 = format!("language_model.{suffix}");
    let c3 = format!("model.{suffix}");
    store.get_any(&[c1.as_str(), c2.as_str(), c3.as_str(), suffix])
}

pub fn get_text_tensor<'a>(store: &'a SafetensorsStore, suffix: &str) -> Result<TensorView<'a>> {
    try_text_tensor(store, suffix)
        .ok_or_else(|| Error::Model(format!("missing text weight tensor '{suffix}'")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_and_neox_rope_preserve_dot_product_under_permutation() {
        let head_dim = 8;
        let half = head_dim / 2;
        let rc = RopeCache::new(500_000.0, head_dim, 16);

        let q_neox_orig = [0.2f32, -0.5, 0.8, 0.1, -0.3, 0.7, -0.4, 0.6];
        let k_neox_orig = [-0.1f32, 0.9, -0.2, 0.4, 0.5, -0.6, 0.3, -0.8];

        let permute = |v: &[f32; 8]| -> [f32; 8] {
            let mut out = [0.0f32; 8];
            for j in 0..half {
                out[2 * j] = v[j];
                out[2 * j + 1] = v[j + half];
            }
            out
        };

        let mut q_neox = q_neox_orig;
        let mut k_neox = k_neox_orig;
        rc.apply(&mut q_neox, 1, 7, false);
        rc.apply(&mut k_neox, 1, 3, false);

        let mut q_int = permute(&q_neox_orig);
        let mut k_int = permute(&k_neox_orig);
        rc.apply(&mut q_int, 1, 7, true);
        rc.apply(&mut k_int, 1, 3, true);

        let dot_neox: f32 = q_neox.iter().zip(k_neox.iter()).map(|(a, b)| a * b).sum();
        let dot_int: f32 = q_int.iter().zip(k_int.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (dot_neox - dot_int).abs() < 1e-6,
            "dot_neox={dot_neox}, dot_int={dot_int}"
        );
    }
}
