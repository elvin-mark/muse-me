//! DFlash / DFlash-2 block-diffusion speculative decoding draft model (`DFlash2DraftModel`).
//!
//! Supports:
//! - HuggingFace `.safetensors` directories, `.muse` quantized directories, and `.gguf` files
//! - Both CPU (SIMD + threadpool) and CUDA GPU (`--features cuda`) execution
//! - Multi-layer target hidden-state fusion (`fc` + `hidden_norm`) and persistent context KV injection
//! - Non-causal block-parallel GQA attention with optional QK-norm, NeoX/interleaved RoPE, and sliding window
//! - DFlash-2 `DFlashGroupedConv` (causal dynamic grouped local convolutions) on attention & MLP outputs
//! - DFlash-2 `CandidateSelector` (low-rank bilinear pairwise path selector over top-k candidates)

use std::path::Path;

use crate::model::config::{DFlashConfig, TextConfig, TextLayerType};
use crate::core::error::{Error, Result};
use crate::kernels::cpu::MultiGemmOut;
use crate::kernels::cuda::{DFlashConvUploadSpec, DFlashLayerUploadSpec, GpuDFlashKvCache};
use crate::kernels::{scalar, Backend};
use crate::model::decoder::TextDecoder;
use crate::formats::safetensors::{SafetensorsStore, TensorHandle};
use crate::core::tensor::{decode_to_f32, TensorView};

/// Precomputed NeoX/interleaved RoPE cache for the drafter.
struct DraftRopeCache {
    theta: f32,
    head_dim: usize,
    max_pos: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl DraftRopeCache {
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
            let p = pos as f64;
            for h in 0..num_heads {
                let vh = &mut vec[h * self.head_dim..(h + 1) * self.head_dim];
                for j in 0..half {
                    let inv_freq =
                        1.0 / (self.theta as f64).powf((2 * j) as f64 / self.head_dim as f64);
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
    }
}

/// Optional DFlash-2 grouped dynamic local convolution weights for one sublayer.
struct DraftConvWeights {
    /// Materialized base kernel (`[2, K, H]` for pre+post per-channel, or `[G, K]` for single per-group).
    base_kernel: Vec<f32>,
    /// Handle to `[2 * G * K, H]` (pre+post) or `[G * K, H]` (single) dynamic delta projection.
    kernel_proj: TensorHandle,
    /// True when `kernel_proj` produces `[2 * G * K]` (pre-sublayer + post-sublayer).
    is_pre_post: bool,
    /// True when `base_kernel` is per-channel (`[2, K, H]` or `[K, H]`) instead of per-group (`[G, K]`).
    base_per_channel: bool,
}

struct DraftLayerWeights {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wq: TensorHandle,
    wk: TensorHandle,
    wv: TensorHandle,
    wo: TensorHandle,
    w_mg: TensorHandle,
    w_mu: TensorHandle,
    w_md: TensorHandle,
    attn_conv: Option<DraftConvWeights>,
    mlp_conv: Option<DraftConvWeights>,
}

/// Optional DFlash-2 low-rank bilinear `CandidateSelector` weights.
struct CandidateSelectorWeights {
    /// `[selector_rank, hidden_size]`
    hidden_proj: TensorHandle,
    /// `[vocab_size, selector_rank]`
    pred_codebook: TensorHandle,
    /// `[vocab_size, selector_rank]`
    succ_codebook: TensorHandle,
}

/// Per-layer context KV cache for the drafter (stores only accepted target context tokens).
struct DraftLayerKv {
    is_sliding: bool,
    capacity: usize,
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl DraftLayerKv {
    fn new(is_sliding: bool, initial_cap: usize, kv_dim: usize) -> Self {
        Self {
            is_sliding,
            capacity: initial_cap,
            kv_dim,
            k: vec![0.0f32; initial_cap * kv_dim],
            v: vec![0.0f32; initial_cap * kv_dim],
        }
    }

    fn ensure_pos(&mut self, pos: usize) {
        if self.is_sliding {
            return;
        }
        if pos >= self.capacity {
            let new_cap = (pos + 1).next_power_of_two().max(self.capacity * 2);
            self.k.resize(new_cap * self.kv_dim, 0.0);
            self.v.resize(new_cap * self.kv_dim, 0.0);
            self.capacity = new_cap;
        }
    }

    #[inline]
    fn slot(&self, pos: usize) -> usize {
        if self.is_sliding {
            pos % self.capacity
        } else {
            pos
        }
    }

    #[inline]
    fn store(&mut self, pos: usize, k_row: &[f32], v_row: &[f32]) {
        self.ensure_pos(pos);
        let s = self.slot(pos);
        let off = s * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k_row);
        self.v[off..off + self.kv_dim].copy_from_slice(v_row);
    }

    #[inline]
    fn k_at(&self, pos: usize) -> &[f32] {
        let s = self.slot(pos);
        let off = s * self.kv_dim;
        &self.k[off..off + self.kv_dim]
    }

    #[inline]
    fn v_at(&self, pos: usize) -> &[f32] {
        let s = self.slot(pos);
        let off = s * self.kv_dim;
        &self.v[off..off + self.kv_dim]
    }
}

/// CPU-side persistent context KV cache for a DFlash / DFlash-2 drafter.
pub struct DFlashKvCache {
    layers: Vec<DraftLayerKv>,
    sliding_window: usize,
    ctx_len: usize,
}

impl DFlashKvCache {
    pub fn new(cfg: &DFlashConfig, initial_full_cap: usize) -> Self {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let full_cap = initial_full_cap
            .max(64)
            .min(cfg.max_position_embeddings.max(64));
        let layers = cfg
            .layer_types
            .iter()
            .map(|&lt| match lt {
                TextLayerType::SlidingAttention => {
                    DraftLayerKv::new(true, cfg.sliding_window.max(1), kv_dim)
                }
                TextLayerType::FullAttention => DraftLayerKv::new(false, full_cap, kv_dim),
            })
            .collect();
        Self {
            layers,
            sliding_window: cfg.sliding_window.max(1),
            ctx_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    #[inline]
    fn k_start(&self, layer: usize, q_pos: usize) -> usize {
        if self.layers[layer].is_sliding {
            q_pos.saturating_sub(self.sliding_window - 1)
        } else {
            0
        }
    }
}

/// Reusable scratch buffers for CPU DFlash drafting and candidate selection.
pub struct DFlashScratch {
    block_embeds: Vec<f32>,
    ctx_proj: Vec<f32>,
    ctx_k: Vec<f32>,
    ctx_v: Vec<f32>,
    x: Vec<f32>,
    norm_x: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    conv_delta: Vec<f32>,
    conv_out: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    scores: Vec<f32>,
    final_hidden: Vec<f32>,
    pub draft_logits: Vec<f32>,
    sel_gate: Vec<f32>,
    sel_pred: Vec<f32>,
    sel_succ: Vec<f32>,
}

impl DFlashScratch {
    pub fn new() -> Self {
        Self {
            block_embeds: Vec::new(),
            ctx_proj: Vec::new(),
            ctx_k: Vec::new(),
            ctx_v: Vec::new(),
            x: Vec::new(),
            norm_x: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn_out: Vec::new(),
            proj_out: Vec::new(),
            conv_delta: Vec::new(),
            conv_out: Vec::new(),
            mlp_gate: Vec::new(),
            mlp_up: Vec::new(),
            mlp_down: Vec::new(),
            scores: Vec::new(),
            final_hidden: Vec::new(),
            draft_logits: Vec::new(),
            sel_gate: Vec::new(),
            sel_pred: Vec::new(),
            sel_succ: Vec::new(),
        }
    }

    fn ensure(&mut self, cfg: &DFlashConfig, block_size: usize, n_new_ctx: usize, max_kv: usize) {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let n_groups = (h / cfg.conv_group_size.max(1)).max(1);
        let conv_delta_dim = 2 * n_groups * cfg.conv_kernel_size.max(1);

        self.block_embeds.resize(block_size * h, 0.0);
        if n_new_ctx > 0 {
            self.ctx_proj.resize(n_new_ctx * h, 0.0);
            self.ctx_k.resize(n_new_ctx * kv_dim, 0.0);
            self.ctx_v.resize(n_new_ctx * kv_dim, 0.0);
        }
        self.x.resize(block_size * h, 0.0);
        self.norm_x.resize(block_size * h, 0.0);
        self.q.resize(block_size * q_dim, 0.0);
        self.k.resize(block_size * kv_dim, 0.0);
        self.v.resize(block_size * kv_dim, 0.0);
        self.attn_out.resize(block_size * q_dim, 0.0);
        self.proj_out.resize(block_size * h, 0.0);
        self.conv_delta.resize(block_size * conv_delta_dim, 0.0);
        self.conv_out.resize(block_size * h, 0.0);
        self.mlp_gate.resize(block_size * inter, 0.0);
        self.mlp_up.resize(block_size * inter, 0.0);
        self.mlp_down.resize(block_size * h, 0.0);
        self.scores.resize(max_kv.max(1), 0.0);
        self.final_hidden.resize(block_size * h, 0.0);
        self.draft_logits
            .resize(block_size.saturating_sub(1).max(1) * cfg.vocab_size, 0.0);
        let r = cfg.selector_rank.max(1);
        self.sel_gate.resize(block_size * r, 0.0);
        self.sel_pred.resize(r, 0.0);
        self.sel_succ.resize(r, 0.0);
    }
}

impl Default for DFlashScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-session mutable state for the DFlash / DFlash-2 drafter.
pub struct DFlashSession {
    pub kv: DFlashKvCache,
    pub gpu_kv: Option<GpuDFlashKvCache>,
    pub scratch: DFlashScratch,
    /// Queued newly-accepted target hidden features `[pending_ctx_len, M * H]` to inject on next draft.
    pub pending_ctx: Vec<f32>,
    pub pending_ctx_len: usize,
    pub pending_ctx_start_pos: usize,
}

impl DFlashSession {
    pub fn new(drafter: &DFlashDrafter, backend: &Backend, initial_full_cap: usize) -> Self {
        let gpu_kv = backend
            .cuda
            .as_ref()
            .filter(|c| c.has_dflash())
            .and_then(|_| GpuDFlashKvCache::new(&drafter.config, initial_full_cap).ok());
        Self {
            kv: DFlashKvCache::new(&drafter.config, initial_full_cap),
            gpu_kv,
            scratch: DFlashScratch::new(),
            pending_ctx: Vec::new(),
            pending_ctx_len: 0,
            pending_ctx_start_pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        if let Some(ref mut gkv) = self.gpu_kv {
            gkv.reset();
        }
        self.pending_ctx.clear();
        self.pending_ctx_len = 0;
        self.pending_ctx_start_pos = 0;
    }

    /// Queue accepted target hidden features `[n_tokens, M * H]` starting at `start_pos`.
    pub fn push_context_features(&mut self, features: &[f32], n_tokens: usize, start_pos: usize) {
        if n_tokens == 0 {
            return;
        }
        if self.pending_ctx_len == 0 {
            self.pending_ctx_start_pos = start_pos;
            self.pending_ctx.clear();
        }
        self.pending_ctx.extend_from_slice(features);
        self.pending_ctx_len += n_tokens;
    }

    /// Truncate the drafter's cached context KV and pending features to `new_pos`.
    /// Returns `false` if sliding-window wrap-around prevents a lossless truncation.
    pub fn truncate_to(&mut self, new_pos: usize, feat_stride: usize) -> bool {
        if self.pending_ctx_len > 0 {
            if new_pos <= self.pending_ctx_start_pos {
                self.pending_ctx.clear();
                self.pending_ctx_len = 0;
                self.pending_ctx_start_pos = 0;
            } else if new_pos < self.pending_ctx_start_pos + self.pending_ctx_len {
                let keep = new_pos - self.pending_ctx_start_pos;
                self.pending_ctx.truncate(keep * feat_stride);
                self.pending_ctx_len = keep;
            }
        }
        if new_pos < self.kv.ctx_len {
            let w = self.kv.sliding_window.max(1);
            if self.kv.ctx_len > w && self.kv.ctx_len - new_pos > 1 {
                return false;
            }
            self.kv.ctx_len = new_pos;
            if let Some(ref mut gkv) = self.gpu_kv {
                gkv.truncate_to(new_pos);
            }
        }
        let total = if self.pending_ctx_len > 0 {
            self.pending_ctx_start_pos + self.pending_ctx_len
        } else {
            self.kv.ctx_len
        };
        total == new_pos
    }
}

/// Loaded DFlash / DFlash-2 draft model ready to pair with `MuseGlimmerModel`.
pub struct DFlashDrafter {
    pub config: DFlashConfig,
    pub store: SafetensorsStore,
    fc_handle: TensorHandle,
    hidden_norm: Vec<f32>,
    layers: Vec<DraftLayerWeights>,
    final_norm: Vec<f32>,
    /// Optional drafter-local `embed_tokens` (falls back to target model when `None`).
    embed_handle: Option<TensorHandle>,
    /// Optional drafter-local `lm_head` (falls back to target model when `None`).
    lm_head_handle: Option<TensorHandle>,
    selector: Option<CandidateSelectorWeights>,
    rope_cache: DraftRopeCache,
    /// Optional override for number of speculative draft tokens (`<= block_size - 1`).
    pub max_draft_tokens: usize,
}

impl DFlashDrafter {
    /// Load a DFlash / DFlash-2 drafter checkpoint from a HuggingFace directory, `.muse` directory,
    /// or `.gguf` file/directory and optionally pre-upload weights to CUDA.
    pub fn load(
        path: &Path,
        target_cfg: &TextConfig,
        target_store: &SafetensorsStore,
        target_decoder: &TextDecoder,
        backend: &Backend,
        max_draft_tokens: Option<usize>,
    ) -> Result<Self> {
        let store = SafetensorsStore::open(path)?;
        let base_dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(Path::new("."))
        };
        let cfg_file = base_dir.join("config.json");
        let config = if cfg_file.is_file() {
            DFlashConfig::from_path(&cfg_file)?
        } else if !store.gguf_meta().is_empty() {
            crate::formats::gguf::dflash_config_from_gguf(store.gguf_meta())?
        } else {
            return Err(Error::Config(format!(
                "no config.json found in drafter '{}' and no GGUF metadata available",
                base_dir.display()
            )));
        };

        if config.hidden_size != target_cfg.hidden_size {
            return Err(Error::Config(format!(
                "drafter hidden_size ({}) != target hidden_size ({})",
                config.hidden_size, target_cfg.hidden_size
            )));
        }
        if config.vocab_size != target_cfg.vocab_size {
            return Err(Error::Config(format!(
                "drafter vocab_size ({}) != target vocab_size ({})",
                config.vocab_size, target_cfg.vocab_size
            )));
        }
        for &tid in &config.target_layer_ids {
            if tid >= target_cfg.num_hidden_layers {
                return Err(Error::Config(format!(
                    "drafter target_layer_id {tid} >= target num_hidden_layers ({})",
                    target_cfg.num_hidden_layers
                )));
            }
        }

        let fc_handle = resolve_draft_handle(&store, "fc.weight")?;
        let hidden_norm = try_draft_tensor(&store, "hidden_norm.weight")
            .or_else(|| try_draft_tensor(&store, "enc.output_norm.weight"))
            .ok_or_else(|| {
                Error::Model("missing drafter weight tensor 'hidden_norm.weight'".into())
            })?
            .to_f32_vec();
        let final_norm = get_draft_tensor(&store, "norm.weight")?.to_f32_vec();
        let embed_handle = try_resolve_draft_handle(&store, "embed_tokens.weight");
        let lm_head_handle = try_resolve_draft_handle(&store, "lm_head.weight");

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let input_layernorm =
                get_draft_tensor(&store, &format!("layers.{l}.input_layernorm.weight"))?
                    .to_f32_vec();
            let post_attention_layernorm =
                try_draft_tensor(&store, &format!("layers.{l}.post_attention_layernorm.weight"))
                    .or_else(|| {
                        try_draft_tensor(
                            &store,
                            &format!("layers.{l}.pre_feedforward_layernorm.weight"),
                        )
                    })
                    .ok_or_else(|| {
                        Error::Model(format!(
                            "missing drafter layers.{l}.post_attention_layernorm.weight"
                        ))
                    })?
                    .to_f32_vec();
            let q_norm = try_draft_tensor(&store, &format!("layers.{l}.self_attn.q_norm.weight"))
                .map(|t| t.to_f32_vec());
            let k_norm = try_draft_tensor(&store, &format!("layers.{l}.self_attn.k_norm.weight"))
                .map(|t| t.to_f32_vec());

            let wq = resolve_draft_handle(&store, &format!("layers.{l}.self_attn.q_proj.weight"))?;
            let wk = resolve_draft_handle(&store, &format!("layers.{l}.self_attn.k_proj.weight"))?;
            let wv = resolve_draft_handle(&store, &format!("layers.{l}.self_attn.v_proj.weight"))?;
            let wo = resolve_draft_handle(&store, &format!("layers.{l}.self_attn.o_proj.weight"))?;
            let w_mg = resolve_draft_handle(&store, &format!("layers.{l}.mlp.gate_proj.weight"))?;
            let w_mu = resolve_draft_handle(&store, &format!("layers.{l}.mlp.up_proj.weight"))?;
            let w_md = resolve_draft_handle(&store, &format!("layers.{l}.mlp.down_proj.weight"))?;

            let attn_conv = load_optional_conv(&store, l, "attn_conv", &config)?;
            let mlp_conv = load_optional_conv(&store, l, "mlp_conv", &config)?;

            layers.push(DraftLayerWeights {
                input_layernorm,
                post_attention_layernorm,
                q_norm,
                k_norm,
                wq,
                wk,
                wv,
                wo,
                w_mg,
                w_mu,
                w_md,
                attn_conv,
                mlp_conv,
            });
        }

        let selector = load_optional_selector(&store)?;
        let rope_cache = DraftRopeCache::new(config.rope_theta, config.head_dim, 4096);
        let default_draft = config.block_size.saturating_sub(1).max(1);
        let eff_draft = max_draft_tokens
            .map(|n| n.clamp(1, default_draft))
            .unwrap_or(default_draft);

        let drafter = Self {
            config,
            store,
            fc_handle,
            hidden_norm,
            layers,
            final_norm,
            embed_handle,
            lm_head_handle,
            selector,
            rope_cache,
            max_draft_tokens: eff_draft,
        };

        // Pre-upload drafter weights to CUDA if CUDA backend is active.
        if let Some(ref cuda) = backend.cuda {
            let fc_view = drafter.store.view(drafter.fc_handle);
            let own_lm = drafter.lm_head_handle.map(|h| drafter.store.view(h));
            let target_lm = target_store.view(target_decoder.lm_head_handle());
            let specs: Vec<DFlashLayerUploadSpec<'_>> = drafter
                .layers
                .iter()
                .map(|l| DFlashLayerUploadSpec {
                    input_ln: &l.input_layernorm,
                    post_attn_ln: &l.post_attention_layernorm,
                    q_norm: l.q_norm.as_deref(),
                    k_norm: l.k_norm.as_deref(),
                    wq: drafter.store.view(l.wq),
                    wk: drafter.store.view(l.wk),
                    wv: drafter.store.view(l.wv),
                    wo: drafter.store.view(l.wo),
                    w_mg: drafter.store.view(l.w_mg),
                    w_mu: drafter.store.view(l.w_mu),
                    w_md: drafter.store.view(l.w_md),
                    attn_conv: l.attn_conv.as_ref().map(|c| DFlashConvUploadSpec {
                        base_kernel: &c.base_kernel,
                        kernel_proj: drafter.store.view(c.kernel_proj),
                        is_pre_post: c.is_pre_post,
                        base_per_channel: c.base_per_channel,
                    }),
                    mlp_conv: l.mlp_conv.as_ref().map(|c| DFlashConvUploadSpec {
                        base_kernel: &c.base_kernel,
                        kernel_proj: drafter.store.view(c.kernel_proj),
                        is_pre_post: c.is_pre_post,
                        base_per_channel: c.base_per_channel,
                    }),
                })
                .collect();
            let _ = cuda.prepare_dflash(
                fc_view,
                &drafter.hidden_norm,
                &specs,
                &drafter.final_norm,
                own_lm,
                target_lm,
            )?;
        }

        Ok(drafter)
    }

    /// Whether DFlash-2 `DFlashGroupedConv` weights are loaded.
    pub fn has_conv(&self) -> bool {
        self.layers
            .iter()
            .any(|l| l.attn_conv.is_some() || l.mlp_conv.is_some())
    }

    /// Whether DFlash-2 `CandidateSelector` weights are loaded.
    pub fn has_candidate_selector(&self) -> bool {
        self.selector.is_some()
    }

    /// Effective block size (`1 + num_draft_tokens`).
    pub fn effective_block_size(&self, remaining_budget: usize) -> usize {
        let n_draft = self.max_draft_tokens.min(remaining_budget.max(1));
        (n_draft + 1).min(self.config.block_size)
    }

    /// Run one parallel DFlash / DFlash-2 block forward pass and select `block_size - 1` draft tokens.
    ///
    /// Returns the drafted token IDs (excluding the anchor token); draft logits for positions
    /// `1..block_size` remain accessible in `session.scratch.draft_logits`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &self,
        session: &mut DFlashSession,
        target_cfg: &TextConfig,
        target_store: &SafetensorsStore,
        target_decoder: &TextDecoder,
        backend: &Backend,
        anchor_token: u32,
        anchor_pos: usize,
        block_size: usize,
    ) -> Result<Vec<u32>> {
        if block_size < 2 || block_size > self.config.block_size {
            return Err(Error::Model(format!(
                "invalid draft block_size {block_size} (expected 2..={})",
                self.config.block_size
            )));
        }

        let n_new_ctx = session.pending_ctx_len;
        let ctx_start_pos = session.pending_ctx_start_pos;
        let max_kv = (ctx_start_pos + n_new_ctx).max(session.kv.ctx_len) + block_size;
        session
            .scratch
            .ensure(&self.config, block_size, n_new_ctx, max_kv);

        // Build block token IDs: [anchor_token, MASK, MASK, ..., MASK]
        let mut block_tokens = vec![self.config.mask_token_id; block_size];
        block_tokens[0] = anchor_token;

        // Embed block tokens using raw `embed_tokens` rows (drafter's own if present, else target's).
        // Matches llama.cpp `dflash.cpp`: DFlash/DFlash-2 does NOT apply Muse-Glimmer's weightless RMSNorm
        // to the noise block embeddings.
        let h = self.config.hidden_size;
        let _ = target_cfg;
        let emb = if let Some(eh) = self.embed_handle {
            self.store.view(eh)
        } else {
            target_store
                .get_any(&[
                    "model.language_model.embed_tokens.weight",
                    "language_model.embed_tokens.weight",
                    "model.embed_tokens.weight",
                    "embed_tokens.weight",
                ])
                .ok_or_else(|| Error::Model("missing target embed_tokens.weight".into()))?
        };
        for (t, &tid) in block_tokens.iter().enumerate() {
            let id = tid as usize;
            if id >= self.config.vocab_size {
                return Err(Error::Model(format!(
                    "draft token id {id} out of range (vocab_size={})",
                    self.config.vocab_size
                )));
            }
            let src = emb.row_bytes(id, h);
            let dst = &mut session.scratch.block_embeds[t * h..(t + 1) * h];
            decode_to_f32(src, emb.dtype, dst);
        }

        // Matches llama.cpp `dflash.cpp`: only apply logit_scale / final_logit_softcapping when
        // explicitly configured on the draft model itself (never inherit target's scale/softcap,
        // which would shrink unary logits ~5x relative to the CandidateSelector bilinear score).
        let output_multiplier = self.config.output_multiplier.unwrap_or(1.0);
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let n_pred = block_size - 1;
        let total_logits = n_pred * self.config.vocab_size;

        let mut ran_gpu = false;
        if let (Some(ref cuda), Some(ref mut gkv)) = (&backend.cuda, &mut session.gpu_kv) {
            ran_gpu = cuda.forward_dflash(
                &self.config,
                gkv,
                &session.pending_ctx,
                n_new_ctx,
                ctx_start_pos,
                &session.scratch.block_embeds[..block_size * h],
                block_size,
                anchor_pos,
                output_multiplier,
                softcap,
                &mut session.scratch.final_hidden[..block_size * h],
                &mut session.scratch.draft_logits[..total_logits],
            )?;
            if ran_gpu && n_new_ctx > 0 {
                session.kv.ctx_len = ctx_start_pos + n_new_ctx;
            }
        }

        if !ran_gpu {
            self.forward_cpu(
                &mut session.kv,
                &mut session.scratch,
                &session.pending_ctx,
                n_new_ctx,
                ctx_start_pos,
                block_size,
                anchor_pos,
                target_store,
                target_decoder,
                backend,
                output_multiplier,
                softcap,
            )?;
        }

        // Pending context features have now been injected into the drafter's KV cache.
        session.pending_ctx.clear();
        session.pending_ctx_len = 0;

        // Select `block_size - 1` draft tokens via CandidateSelector (DFlash-2) or greedy argmax.
        let drafted = self.select_tokens(
            &mut session.scratch,
            backend,
            anchor_token,
            block_size,
        );
        Ok(drafted)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_cpu(
        &self,
        kv: &mut DFlashKvCache,
        scratch: &mut DFlashScratch,
        new_ctx_features: &[f32],
        n_new_ctx: usize,
        ctx_start_pos: usize,
        block_size: usize,
        anchor_pos: usize,
        target_store: &SafetensorsStore,
        target_decoder: &TextDecoder,
        backend: &Backend,
        output_multiplier: f32,
        softcap: f32,
    ) -> Result<()> {
        let cfg = &self.config;
        let cpu = &backend.cpu;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let fc_in = cfg.target_layer_ids.len() * h;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;
        let n_groups = (h / cfg.conv_group_size.max(1)).max(1);
        let conv_delta_dim = n_groups * cfg.conv_kernel_size.max(1);

        // 1. Project newly accepted target context hidden features: fc -> hidden_norm
        if n_new_ctx > 0 {
            let w_fc = self.store.view(self.fc_handle);
            cpu.gemm(
                &mut scratch.ctx_proj[..n_new_ctx * h],
                &new_ctx_features[..n_new_ctx * fc_in],
                &w_fc,
                None,
                n_new_ctx,
                h,
                fc_in,
            );
            rmsnorm_inplace(
                &mut scratch.ctx_proj[..n_new_ctx * h],
                &self.hidden_norm,
                n_new_ctx,
                h,
                cfg.rms_norm_eps,
            );
        }
        let ctx_len = if n_new_ctx > 0 {
            ctx_start_pos + n_new_ctx
        } else {
            kv.ctx_len
        };

        scratch.x[..block_size * h].copy_from_slice(&scratch.block_embeds[..block_size * h]);

        // 2. Run draft transformer layers
        for (l, layer) in self.layers.iter().enumerate() {
            let wk = self.store.view(layer.wk);
            let wv = self.store.view(layer.wv);

            // Inject new context K/V into this layer's persistent KV cache
            if n_new_ctx > 0 {
                let mut ctx_kv_outs = [
                    MultiGemmOut {
                        out: &mut scratch.ctx_k[..n_new_ctx * kv_dim],
                        w: wk,
                        n: kv_dim,
                    },
                    MultiGemmOut {
                        out: &mut scratch.ctx_v[..n_new_ctx * kv_dim],
                        w: wv,
                        n: kv_dim,
                    },
                ];
                cpu.gemm_multi(
                    &scratch.ctx_proj[..n_new_ctx * h],
                    &mut ctx_kv_outs,
                    n_new_ctx,
                    h,
                );
                if let Some(ref wkn) = layer.k_norm {
                    rmsnorm_inplace(
                        &mut scratch.ctx_k[..n_new_ctx * kv_dim],
                        wkn,
                        n_new_ctx * cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                    );
                }
                if cfg.rope_theta > 0.0 {
                    for t in 0..n_new_ctx {
                        let pos = ctx_start_pos + t;
                        let kt = &mut scratch.ctx_k[t * kv_dim..(t + 1) * kv_dim];
                        self.rope_cache.apply(
                            kt,
                            cfg.num_key_value_heads,
                            pos,
                            cfg.rope_interleaved,
                        );
                    }
                }
                for t in 0..n_new_ctx {
                    let pos = ctx_start_pos + t;
                    kv.layers[l].store(
                        pos,
                        &scratch.ctx_k[t * kv_dim..(t + 1) * kv_dim],
                        &scratch.ctx_v[t * kv_dim..(t + 1) * kv_dim],
                    );
                }
            }

            // Pre-attention standard RMSNorm + optional DFlash-2 pre-attention grouped conv
            scalar::rmsnorm(
                &mut scratch.norm_x[..block_size * h],
                &scratch.x[..block_size * h],
                &layer.input_layernorm,
                block_size,
                h,
                cfg.rms_norm_eps,
            );
            let attn_in: &[f32] = if let Some(ref conv) = layer.attn_conv {
                if conv.is_pre_post {
                    let stride = 2 * conv_delta_dim;
                    let w_cp = self.store.view(conv.kernel_proj);
                    cpu.gemm(
                        &mut scratch.conv_delta[..block_size * stride],
                        &scratch.norm_x[..block_size * h],
                        &w_cp,
                        None,
                        block_size,
                        stride,
                        h,
                    );
                    apply_grouped_conv_cpu(
                        &mut scratch.conv_out[..block_size * h],
                        &scratch.norm_x[..block_size * h],
                        &conv.base_kernel,
                        &scratch.conv_delta[..block_size * stride],
                        block_size,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        conv.base_per_channel,
                        0,
                        stride,
                    );
                    &scratch.conv_out[..block_size * h]
                } else {
                    &scratch.norm_x[..block_size * h]
                }
            } else {
                &scratch.norm_x[..block_size * h]
            };

            // Q, K, V projections for current block
            let wq = self.store.view(layer.wq);
            let mut qkv_outs = [
                MultiGemmOut {
                    out: &mut scratch.q[..block_size * q_dim],
                    w: wq,
                    n: q_dim,
                },
                MultiGemmOut {
                    out: &mut scratch.k[..block_size * kv_dim],
                    w: wk,
                    n: kv_dim,
                },
                MultiGemmOut {
                    out: &mut scratch.v[..block_size * kv_dim],
                    w: wv,
                    n: kv_dim,
                },
            ];
            cpu.gemm_multi(attn_in, &mut qkv_outs, block_size, h);

            // Optional QK-norm (Qwen3-style)
            if let Some(ref wqn) = layer.q_norm {
                rmsnorm_inplace(
                    &mut scratch.q[..block_size * q_dim],
                    wqn,
                    block_size * cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            }
            if let Some(ref wkn) = layer.k_norm {
                rmsnorm_inplace(
                    &mut scratch.k[..block_size * kv_dim],
                    wkn,
                    block_size * cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            }

            // RoPE at logical positions [anchor_pos .. anchor_pos + block_size)
            if cfg.rope_theta > 0.0 {
                for t in 0..block_size {
                    let pos = anchor_pos + t;
                    let qt = &mut scratch.q[t * q_dim..(t + 1) * q_dim];
                    let kt = &mut scratch.k[t * kv_dim..(t + 1) * kv_dim];
                    self.rope_cache
                        .apply(qt, cfg.num_attention_heads, pos, cfg.rope_interleaved);
                    self.rope_cache.apply(
                        kt,
                        cfg.num_key_value_heads,
                        pos,
                        cfg.rope_interleaved,
                    );
                }
            }

            // Non-causal (block-parallel) GQA attention over cached context + current block
            for t in 0..block_size {
                let q_pos = anchor_pos + t;
                let k_start = kv.k_start(l, q_pos).min(ctx_len);
                let n_ctx = ctx_len - k_start;
                let blk_end = if cfg.is_causal { t + 1 } else { block_size };
                let total_kv = n_ctx + blk_end;
                let qt = &scratch.q[t * q_dim..(t + 1) * q_dim];
                let out_t = &mut scratch.attn_out[t * q_dim..(t + 1) * q_dim];

                for head in 0..cfg.num_attention_heads {
                    let kv_head = head / gqa_group;
                    let qh = &qt[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                    let scores = &mut scratch.scores[..total_kv];

                    for (i, s) in scores.iter_mut().enumerate().take(n_ctx) {
                        let k_row = kv.layers[l].k_at(k_start + i);
                        let kh = &k_row[kv_head * cfg.head_dim..(kv_head + 1) * cfg.head_dim];
                        *s = cpu.dot_f32(qh, kh) * attn_scale;
                    }
                    for j in 0..blk_end {
                        let k_row = &scratch.k[j * kv_dim..(j + 1) * kv_dim];
                        let kh = &k_row[kv_head * cfg.head_dim..(kv_head + 1) * cfg.head_dim];
                        scores[n_ctx + j] = cpu.dot_f32(qh, kh) * attn_scale;
                    }
                    scalar::softmax_inplace(scores);

                    let oh = &mut out_t[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                    oh.fill(0.0);
                    for (i, &p) in scores.iter().enumerate().take(n_ctx) {
                        let v_row = kv.layers[l].v_at(k_start + i);
                        let vh = &v_row[kv_head * cfg.head_dim..(kv_head + 1) * cfg.head_dim];
                        cpu.axpy_f32(oh, vh, p);
                    }
                    for j in 0..blk_end {
                        let v_row = &scratch.v[j * kv_dim..(j + 1) * kv_dim];
                        let vh = &v_row[kv_head * cfg.head_dim..(kv_head + 1) * cfg.head_dim];
                        cpu.axpy_f32(oh, vh, scores[n_ctx + j]);
                    }
                }
            }

            // Output projection
            let wo = self.store.view(layer.wo);
            cpu.gemm(
                &mut scratch.proj_out[..block_size * h],
                &scratch.attn_out[..block_size * q_dim],
                &wo,
                None,
                block_size,
                h,
                q_dim,
            );

            // Optional DFlash-2 post-attention grouped local convolution + residual add
            if let Some(ref conv) = layer.attn_conv {
                if conv.is_pre_post {
                    let stride = 2 * conv_delta_dim;
                    let base_post_off = if conv.base_per_channel {
                        cfg.conv_kernel_size * h
                    } else {
                        conv_delta_dim
                    };
                    apply_grouped_conv_cpu(
                        &mut scratch.conv_out[..block_size * h],
                        &scratch.proj_out[..block_size * h],
                        &conv.base_kernel[base_post_off..],
                        &scratch.conv_delta[..block_size * stride],
                        block_size,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        conv.base_per_channel,
                        conv_delta_dim,
                        stride,
                    );
                } else {
                    let w_cp = self.store.view(conv.kernel_proj);
                    cpu.gemm(
                        &mut scratch.conv_delta[..block_size * conv_delta_dim],
                        &scratch.proj_out[..block_size * h],
                        &w_cp,
                        None,
                        block_size,
                        conv_delta_dim,
                        h,
                    );
                    apply_grouped_conv_cpu(
                        &mut scratch.conv_out[..block_size * h],
                        &scratch.proj_out[..block_size * h],
                        &conv.base_kernel,
                        &scratch.conv_delta[..block_size * conv_delta_dim],
                        block_size,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        conv.base_per_channel,
                        0,
                        conv_delta_dim,
                    );
                }
                scalar::vec_add_inplace(
                    &mut scratch.x[..block_size * h],
                    &scratch.conv_out[..block_size * h],
                );
            } else {
                scalar::vec_add_inplace(
                    &mut scratch.x[..block_size * h],
                    &scratch.proj_out[..block_size * h],
                );
            }

            // Pre-MLP standard RMSNorm + optional DFlash-2 pre-MLP grouped conv + SwiGLU MLP
            scalar::rmsnorm(
                &mut scratch.norm_x[..block_size * h],
                &scratch.x[..block_size * h],
                &layer.post_attention_layernorm,
                block_size,
                h,
                cfg.rms_norm_eps,
            );
            let mlp_in: &[f32] = if let Some(ref conv) = layer.mlp_conv {
                if conv.is_pre_post {
                    let stride = 2 * conv_delta_dim;
                    let w_cp = self.store.view(conv.kernel_proj);
                    cpu.gemm(
                        &mut scratch.conv_delta[..block_size * stride],
                        &scratch.norm_x[..block_size * h],
                        &w_cp,
                        None,
                        block_size,
                        stride,
                        h,
                    );
                    apply_grouped_conv_cpu(
                        &mut scratch.conv_out[..block_size * h],
                        &scratch.norm_x[..block_size * h],
                        &conv.base_kernel,
                        &scratch.conv_delta[..block_size * stride],
                        block_size,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        conv.base_per_channel,
                        0,
                        stride,
                    );
                    &scratch.conv_out[..block_size * h]
                } else {
                    &scratch.norm_x[..block_size * h]
                }
            } else {
                &scratch.norm_x[..block_size * h]
            };
            let w_mg = self.store.view(layer.w_mg);
            let w_mu = self.store.view(layer.w_mu);
            let w_md = self.store.view(layer.w_md);
            let mut mlp_outs = [
                MultiGemmOut {
                    out: &mut scratch.mlp_gate[..block_size * inter],
                    w: w_mg,
                    n: inter,
                },
                MultiGemmOut {
                    out: &mut scratch.mlp_up[..block_size * inter],
                    w: w_mu,
                    n: inter,
                },
            ];
            cpu.gemm_multi(mlp_in, &mut mlp_outs, block_size, h);
            scalar::swiglu_inplace(
                &mut scratch.mlp_gate[..block_size * inter],
                &scratch.mlp_up[..block_size * inter],
            );
            cpu.gemm(
                &mut scratch.mlp_down[..block_size * h],
                &scratch.mlp_gate[..block_size * inter],
                &w_md,
                None,
                block_size,
                h,
                inter,
            );

            // Optional DFlash-2 post-MLP grouped local convolution + residual add
            if let Some(ref conv) = layer.mlp_conv {
                if conv.is_pre_post {
                    let stride = 2 * conv_delta_dim;
                    let base_post_off = if conv.base_per_channel {
                        cfg.conv_kernel_size * h
                    } else {
                        conv_delta_dim
                    };
                    apply_grouped_conv_cpu(
                        &mut scratch.conv_out[..block_size * h],
                        &scratch.mlp_down[..block_size * h],
                        &conv.base_kernel[base_post_off..],
                        &scratch.conv_delta[..block_size * stride],
                        block_size,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        conv.base_per_channel,
                        conv_delta_dim,
                        stride,
                    );
                } else {
                    let w_cp = self.store.view(conv.kernel_proj);
                    cpu.gemm(
                        &mut scratch.conv_delta[..block_size * conv_delta_dim],
                        &scratch.mlp_down[..block_size * h],
                        &w_cp,
                        None,
                        block_size,
                        conv_delta_dim,
                        h,
                    );
                    apply_grouped_conv_cpu(
                        &mut scratch.conv_out[..block_size * h],
                        &scratch.mlp_down[..block_size * h],
                        &conv.base_kernel,
                        &scratch.conv_delta[..block_size * conv_delta_dim],
                        block_size,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        conv.base_per_channel,
                        0,
                        conv_delta_dim,
                    );
                }
                scalar::vec_add_inplace(
                    &mut scratch.x[..block_size * h],
                    &scratch.conv_out[..block_size * h],
                );
            } else {
                scalar::vec_add_inplace(
                    &mut scratch.x[..block_size * h],
                    &scratch.mlp_down[..block_size * h],
                );
            }
        }

        kv.ctx_len = ctx_len;

        // 3. Final RMSNorm across all `block_size` tokens
        scalar::rmsnorm(
            &mut scratch.final_hidden[..block_size * h],
            &scratch.x[..block_size * h],
            &self.final_norm,
            block_size,
            h,
            cfg.rms_norm_eps,
        );

        // 4. LM head on masked positions `1..block_size` + optional softcap
        let n_pred = block_size - 1;
        let w_lm = match self.lm_head_handle {
            Some(lh) => self.store.view(lh),
            None => target_store.view(target_decoder.lm_head_handle()),
        };
        let total_logits = n_pred * cfg.vocab_size;
        cpu.gemm(
            &mut scratch.draft_logits[..total_logits],
            &scratch.final_hidden[h..block_size * h],
            &w_lm,
            None,
            n_pred,
            cfg.vocab_size,
            h,
        );
        scalar::logit_softcap_inplace(
            &mut scratch.draft_logits[..total_logits],
            output_multiplier,
            softcap,
        );
        Ok(())
    }

    /// Select `block_size - 1` draft tokens from `scratch.draft_logits` using DFlash-2's
    /// low-rank bilinear `CandidateSelector` (when present) or greedy argmax.
    fn select_tokens(
        &self,
        scratch: &mut DFlashScratch,
        backend: &Backend,
        anchor_token: u32,
        block_size: usize,
    ) -> Vec<u32> {
        let n_pred = block_size - 1;
        let vocab = self.config.vocab_size;
        let h = self.config.hidden_size;

        let Some(ref sel) = self.selector else {
            let mut out = Vec::with_capacity(n_pred);
            for t in 0..n_pred {
                let row = &scratch.draft_logits[t * vocab..(t + 1) * vocab];
                let mut best_id = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (i, &v) in row.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_id = i;
                    }
                }
                out.push(best_id as u32);
            }
            return out;
        };

        let rank = self.config.selector_rank;
        let top_k = self.config.selector_top_k.clamp(1, vocab);
        let w_hp = self.store.view(sel.hidden_proj);
        backend.cpu.gemm(
            &mut scratch.sel_gate[..n_pred * rank],
            &scratch.final_hidden[h..block_size * h],
            &w_hp,
            None,
            n_pred,
            rank,
            h,
        );

        let pred_cb = self.store.view(sel.pred_codebook);
        let succ_cb = self.store.view(sel.succ_codebook);

        let mut out = Vec::with_capacity(n_pred);
        let mut prev_tok = anchor_token as usize;
        let mut cands: Vec<(usize, f32)> = Vec::with_capacity(top_k + 1);

        for t in 0..n_pred {
            let logits = &scratch.draft_logits[t * vocab..(t + 1) * vocab];
            // Collect top-k candidate indices & unary logits
            cands.clear();
            for (idx, &val) in logits.iter().enumerate() {
                if cands.len() < top_k {
                    cands.push((idx, val));
                    if cands.len() == top_k {
                        cands.sort_unstable_by(|a, b| {
                            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                        });
                    }
                } else if val > cands[top_k - 1].1 {
                    cands[top_k - 1] = (idx, val);
                    let mut j = top_k - 1;
                    while j > 0 && cands[j].1 > cands[j - 1].1 {
                        cands.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            if cands.len() < top_k {
                cands.sort_unstable_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
            }

            // q = predecessor_codebook[prev_tok] * hidden_projection(h_t)
            let pred_row = pred_cb.row_bytes(prev_tok.min(vocab - 1), rank);
            decode_to_f32(pred_row, pred_cb.dtype, &mut scratch.sel_pred[..rank]);
            let gate = &scratch.sel_gate[t * rank..(t + 1) * rank];
            for i in 0..rank {
                scratch.sel_pred[i] *= gate[i];
            }

            // Score_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>
            let mut best_id = cands[0].0;
            let mut best_score = f32::NEG_INFINITY;
            for &(cand_id, unary) in &cands {
                let succ_row = succ_cb.row_bytes(cand_id, rank);
                decode_to_f32(succ_row, succ_cb.dtype, &mut scratch.sel_succ[..rank]);
                let pair = backend
                    .cpu
                    .dot_f32(&scratch.sel_pred[..rank], &scratch.sel_succ[..rank]);
                let score = unary + pair;
                if score > best_score {
                    best_score = score;
                    best_id = cand_id;
                }
            }
            out.push(best_id as u32);
            prev_tok = best_id;
        }
        out
    }
}

/// Causal dynamic grouped depthwise convolution:
/// `out[t, c] = sum_{j=0..K-1, t>=j} (base[j, c] + delta[t, delta_offset + g*K + j]) * x[t - j, c]`
/// (when `base_per_channel == true`, `base_kernel` is `[K, H]`; otherwise `[G, K]`).
#[allow(clippy::too_many_arguments)]
fn apply_grouped_conv_cpu(
    out: &mut [f32],
    x: &[f32],
    base_kernel: &[f32],
    delta: &[f32],
    block_size: usize,
    hidden_size: usize,
    group_size: usize,
    kernel_size: usize,
    base_per_channel: bool,
    delta_offset: usize,
    delta_stride: usize,
) {
    let n_groups = (hidden_size / group_size.max(1)).max(1);
    for t in 0..block_size {
        let d_row = &delta[t * delta_stride + delta_offset..];
        let out_row = &mut out[t * hidden_size..(t + 1) * hidden_size];
        for g in 0..n_groups {
            let c_start = g * group_size;
            let c_end = (c_start + group_size).min(hidden_size);
            let d_off = g * kernel_size;
            for c in c_start..c_end {
                let mut sum = 0.0f32;
                for j in 0..kernel_size {
                    if t >= j {
                        let (b, d) = if base_per_channel {
                            (base_kernel[j * hidden_size + c], d_row[j * n_groups + g])
                        } else {
                            (base_kernel[d_off + j], d_row[d_off + j])
                        };
                        let coeff = b + d;
                        sum += coeff * x[(t - j) * hidden_size + c];
                    }
                }
                out_row[c] = sum;
            }
        }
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

fn try_resolve_draft_handle(store: &SafetensorsStore, suffix: &str) -> Option<TensorHandle> {
    let c1 = format!("model.{suffix}");
    let c2 = format!("dflash.{suffix}");
    store.resolve_any(&[c1.as_str(), c2.as_str(), suffix])
}

fn resolve_draft_handle(store: &SafetensorsStore, suffix: &str) -> Result<TensorHandle> {
    try_resolve_draft_handle(store, suffix)
        .ok_or_else(|| Error::Model(format!("missing drafter weight tensor '{suffix}'")))
}

fn try_draft_tensor<'a>(store: &'a SafetensorsStore, suffix: &str) -> Option<TensorView<'a>> {
    let c1 = format!("model.{suffix}");
    let c2 = format!("dflash.{suffix}");
    store.get_any(&[c1.as_str(), c2.as_str(), suffix])
}

fn get_draft_tensor<'a>(store: &'a SafetensorsStore, suffix: &str) -> Result<TensorView<'a>> {
    try_draft_tensor(store, suffix)
        .ok_or_else(|| Error::Model(format!("missing drafter weight tensor '{suffix}'")))
}

fn load_optional_conv(
    store: &SafetensorsStore,
    layer: usize,
    conv_name: &str,
    cfg: &DFlashConfig,
) -> Result<Option<DraftConvWeights>> {
    let alt_name = if conv_name == "attn_conv" {
        "attention_conv"
    } else {
        "ffn_conv"
    };
    let bk_view = try_draft_tensor(store, &format!("layers.{layer}.{conv_name}.base_kernel"))
        .or_else(|| try_draft_tensor(store, &format!("layers.{layer}.{alt_name}.base_kernel")))
        .or_else(|| try_draft_tensor(store, &format!("layers.{layer}.{conv_name}_base")))
        .or_else(|| try_draft_tensor(store, &format!("layers.{layer}.{alt_name}_base")));
    let Some(bk_view) = bk_view else {
        return Ok(None);
    };
    let proj = try_resolve_draft_handle(
        store,
        &format!("layers.{layer}.{conv_name}.kernel_projection.weight"),
    )
    .or_else(|| {
        try_resolve_draft_handle(
            store,
            &format!("layers.{layer}.{alt_name}.kernel_projection.weight"),
        )
    })
    .or_else(|| {
        try_resolve_draft_handle(store, &format!("layers.{layer}.{conv_name}_proj.weight"))
    })
    .or_else(|| {
        try_resolve_draft_handle(store, &format!("layers.{layer}.{alt_name}_proj.weight"))
    })
    .ok_or_else(|| {
        Error::Model(format!(
            "found drafter layers.{layer}.{conv_name} base_kernel but missing kernel_projection.weight"
        ))
    })?;

    let base_kernel = bk_view.to_f32_vec();
    let proj_shape = store.view(proj).shape;
    let n_groups = (cfg.hidden_size / cfg.conv_group_size.max(1)).max(1);
    let single_delta = n_groups * cfg.conv_kernel_size.max(1);
    let is_pre_post = proj_shape.first().copied().unwrap_or(0) == 2 * single_delta;
    let per_ch_single = cfg.conv_kernel_size.max(1) * cfg.hidden_size;
    let base_per_channel =
        base_kernel.len() == per_ch_single || base_kernel.len() == 2 * per_ch_single;

    Ok(Some(DraftConvWeights {
        base_kernel,
        kernel_proj: proj,
        is_pre_post,
        base_per_channel,
    }))
}

fn load_optional_selector(store: &SafetensorsStore) -> Result<Option<CandidateSelectorWeights>> {
    let Some(hidden_proj) =
        try_resolve_draft_handle(store, "candidate_selector.hidden_projection.weight")
            .or_else(|| try_resolve_draft_handle(store, "selector_hidden.weight"))
    else {
        return Ok(None);
    };
    let pred_codebook =
        try_resolve_draft_handle(store, "candidate_selector.predecessor_codebook")
            .or_else(|| try_resolve_draft_handle(store, "selector_predecessor.weight"))
            .ok_or_else(|| {
                Error::Model(
                    "missing drafter weight tensor 'candidate_selector.predecessor_codebook'".into(),
                )
            })?;
    let succ_codebook =
        try_resolve_draft_handle(store, "candidate_selector.successor_codebook")
            .or_else(|| try_resolve_draft_handle(store, "selector_successor.weight"))
            .ok_or_else(|| {
                Error::Model(
                    "missing drafter weight tensor 'candidate_selector.successor_codebook'".into(),
                )
            })?;
    Ok(Some(CandidateSelectorWeights {
        hidden_proj,
        pred_codebook,
        succ_codebook,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_conv_identity_and_two_tap_mixing() {
        // 2 tokens, hidden=4, group_size=2 (2 groups), kernel_size=2
        let x = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let base_kernel = [1.0f32, 0.0, 1.0, 0.0]; // identity
        let delta_zero = [0.0f32; 8];
        let mut out = [0.0f32; 8];
        apply_grouped_conv_cpu(&mut out, &x, &base_kernel, &delta_zero, 2, 4, 2, 2, false, 0, 4);
        assert_eq!(out, x);

        // Non-zero second tap on group 0 (+0.5) and group 1 (-0.25) at t=1
        let delta = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, -0.25];
        apply_grouped_conv_cpu(&mut out, &x, &base_kernel, &delta, 2, 4, 2, 2, false, 0, 4);
        assert_eq!(&out[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert!((out[4] - 10.5).abs() < 1e-6);
        assert!((out[5] - 21.0).abs() < 1e-6);
        assert!((out[6] - 29.25).abs() < 1e-6);
        assert!((out[7] - 39.0).abs() < 1e-6);

        // Pre+post per-channel base_kernel `[K, H]` with `[2, K, G]` delta (delta_offset=4, delta_stride=8)
        let base_ch = [1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let delta_pp = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // t=0: pre(K=2,G=2) + post(K=2,G=2)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -0.25, // t=1: post j=0:[0,0], j=1:[0.5,-0.25]
        ];
        apply_grouped_conv_cpu(&mut out, &x, &base_ch, &delta_pp, 2, 4, 2, 2, true, 4, 8);
        assert_eq!(&out[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert!((out[4] - 10.5).abs() < 1e-6);
        assert!((out[5] - 21.0).abs() < 1e-6);
        assert!((out[6] - 29.25).abs() < 1e-6);
        assert!((out[7] - 39.0).abs() < 1e-6);
    }
}
