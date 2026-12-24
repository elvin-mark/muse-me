//! VRAM-resident DFlash / DFlash-2 speculative drafter execution on CUDA.

use crate::core::error::Result;
#[cfg(feature = "cuda")]
use crate::core::error::Error;
use crate::core::tensor::TensorView;
use crate::model::config::DFlashConfig;

use super::kv_cache::GpuDFlashKvCache;
use super::CudaBackend;
#[cfg(feature = "cuda")]
use super::ffi;
#[cfg(feature = "cuda")]
use super::memory::{is_q8_1_quantized, CudaBuf, GpuWeight};
#[cfg(feature = "cuda")]
use super::Q8_1_BLOCK_BYTES;

/// Borrowed host views of one DFlash-2 grouped dynamic convolution for GPU upload.
pub struct DFlashConvUploadSpec<'a> {
    pub base_kernel: &'a [f32],
    pub kernel_proj: TensorView<'a>,
    /// True when `kernel_proj` produces `[2 * G * K]` (pre-sublayer + post-sublayer).
    pub is_pre_post: bool,
    /// True when `base_kernel` is per-channel (`[2, K, H]` or `[K, H]`) instead of per-group (`[G, K]`).
    pub base_per_channel: bool,
}

/// Borrowed host views of one DFlash-2 draft layer for GPU pre-upload.
pub struct DFlashLayerUploadSpec<'a> {
    pub input_ln: &'a [f32],
    pub post_attn_ln: &'a [f32],
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub wq: TensorView<'a>,
    pub wk: TensorView<'a>,
    pub wv: TensorView<'a>,
    pub wo: TensorView<'a>,
    pub w_mg: TensorView<'a>,
    pub w_mu: TensorView<'a>,
    pub w_md: TensorView<'a>,
    pub attn_conv: Option<DFlashConvUploadSpec<'a>>,
    pub mlp_conv: Option<DFlashConvUploadSpec<'a>>,
}


#[cfg(feature = "cuda")]
pub(super) struct GpuDFlashConv {
    base_kernel: CudaBuf,
    kernel_proj: GpuWeight,
    is_pre_post: bool,
    base_per_channel: bool,
}

#[cfg(feature = "cuda")]
pub(super) struct GpuDFlashLayer {
    input_ln: CudaBuf,
    post_attn_ln: CudaBuf,
    q_norm: Option<CudaBuf>,
    k_norm: Option<CudaBuf>,
    wq: GpuWeight,
    wk: GpuWeight,
    wv: GpuWeight,
    wo: GpuWeight,
    w_mg: GpuWeight,
    w_mu: GpuWeight,
    w_md: GpuWeight,
    attn_conv: Option<GpuDFlashConv>,
    mlp_conv: Option<GpuDFlashConv>,
}

#[cfg(feature = "cuda")]
pub(super) struct GpuDFlashScratch {
    d_ctx_raw: CudaBuf,
    d_ctx_proj: CudaBuf,
    d_ctx_k: CudaBuf,
    d_ctx_v: CudaBuf,
    d_x: CudaBuf,
    d_norm_x: CudaBuf,
    d_q8_act: CudaBuf,
    d_q: CudaBuf,
    d_k: CudaBuf,
    d_v: CudaBuf,
    d_attn_out: CudaBuf,
    d_proj_out: CudaBuf,
    d_conv_delta: CudaBuf,
    d_conv_out: CudaBuf,
    d_mlp_gate: CudaBuf,
    d_mlp_up: CudaBuf,
    d_mlp_down: CudaBuf,
    d_logits: CudaBuf,
}

#[cfg(feature = "cuda")]
impl GpuDFlashScratch {
    fn new() -> Result<Self> {
        Ok(Self {
            d_ctx_raw: CudaBuf::alloc(4)?,
            d_ctx_proj: CudaBuf::alloc(4)?,
            d_ctx_k: CudaBuf::alloc(4)?,
            d_ctx_v: CudaBuf::alloc(4)?,
            d_x: CudaBuf::alloc(4)?,
            d_norm_x: CudaBuf::alloc(4)?,
            d_q8_act: CudaBuf::alloc(Q8_1_BLOCK_BYTES)?,
            d_q: CudaBuf::alloc(4)?,
            d_k: CudaBuf::alloc(4)?,
            d_v: CudaBuf::alloc(4)?,
            d_attn_out: CudaBuf::alloc(4)?,
            d_proj_out: CudaBuf::alloc(4)?,
            d_conv_delta: CudaBuf::alloc(4)?,
            d_conv_out: CudaBuf::alloc(4)?,
            d_mlp_gate: CudaBuf::alloc(4)?,
            d_mlp_up: CudaBuf::alloc(4)?,
            d_mlp_down: CudaBuf::alloc(4)?,
            d_logits: CudaBuf::alloc(4)?,
        })
    }

    fn ensure(&mut self, cfg: &DFlashConfig, block_size: usize, n_new_ctx: usize) -> Result<()> {
        let f32_b = std::mem::size_of::<f32>();
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let fc_in = cfg.target_layer_ids.len() * h;
        let n_groups = (h / cfg.conv_group_size.max(1)).max(1);
        let conv_delta_dim = 2 * n_groups * cfg.conv_kernel_size.max(1);

        if n_new_ctx > 0 {
            self.d_ctx_raw.ensure(n_new_ctx * fc_in * f32_b)?;
            self.d_ctx_proj.ensure(n_new_ctx * h * f32_b)?;
            self.d_ctx_k.ensure(n_new_ctx * kv_dim * f32_b)?;
            self.d_ctx_v.ensure(n_new_ctx * kv_dim * f32_b)?;
        }
        self.d_x.ensure(block_size * h * f32_b)?;
        self.d_norm_x.ensure(block_size * h * f32_b)?;
        let max_q8_elems = fc_in.max(h).max(q_dim).max(inter);
        let max_rows = block_size.max(n_new_ctx).max(1);
        self.d_q8_act
            .ensure(max_rows * max_q8_elems.div_ceil(32) * Q8_1_BLOCK_BYTES)?;
        self.d_q.ensure(block_size * q_dim * f32_b)?;
        self.d_k.ensure(block_size * kv_dim * f32_b)?;
        self.d_v.ensure(block_size * kv_dim * f32_b)?;
        self.d_attn_out.ensure(block_size * q_dim * f32_b)?;
        self.d_proj_out.ensure(block_size * h * f32_b)?;
        self.d_conv_delta.ensure(block_size * conv_delta_dim * f32_b)?;
        self.d_conv_out.ensure(block_size * h * f32_b)?;
        self.d_mlp_gate.ensure(block_size * inter * f32_b)?;
        self.d_mlp_up.ensure(block_size * inter * f32_b)?;
        self.d_mlp_down.ensure(block_size * h * f32_b)?;
        let n_pred = block_size.saturating_sub(1).max(1);
        self.d_logits.ensure(n_pred * cfg.vocab_size * f32_b)?;
        Ok(())
    }
}

#[cfg(feature = "cuda")]
pub(super) struct GpuDFlashPlan {
    fc: GpuWeight,
    hidden_norm: CudaBuf,
    layers: Vec<GpuDFlashLayer>,
    final_norm: CudaBuf,
    /// Own `lm_head` if drafter has a dedicated one; `None` reuses `decoder.lm_head` in VRAM.
    lm_head: Option<GpuWeight>,
    scratch: GpuDFlashScratch,
}


impl CudaBackend {
    /// Pre-upload a DFlash / DFlash-2 draft model into VRAM if free memory suffices.
    /// Pass `lm_head = None` to reuse the target decoder's already-uploaded `lm_head` in VRAM.
    /// Returns `true` if the drafter was offloaded to GPU.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_dflash(
        &self,
        fc: TensorView<'_>,
        hidden_norm: &[f32],
        layers: &[DFlashLayerUploadSpec<'_>],
        final_norm: &[f32],
        lm_head: Option<TensorView<'_>>,
        fallback_lm_head: TensorView<'_>,
    ) -> Result<bool> {
        let mut st = self.state.lock().expect("CUDA state mutex poisoned");
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        let rc = unsafe { ffi::muse_cuda_mem_info(&mut free_bytes, &mut total_bytes) };
        if rc != 0 {
            return Err(Error::Cuda("cudaMemGetInfo failed".into()));
        }
        let can_reuse_target_lm = lm_head.is_none()
            && st
                .decoder
                .as_ref()
                .is_some_and(|d| d.lm_head.is_some());
        let lm_upload_view = if can_reuse_target_lm {
            None
        } else {
            Some(lm_head.unwrap_or(fallback_lm_head))
        };
        let reserve = 64 * 1024 * 1024usize;
        let needed: usize = fc.data.len()
            + std::mem::size_of_val(hidden_norm)
            + std::mem::size_of_val(final_norm)
            + lm_upload_view.map_or(0, |v| v.data.len())
            + layers
                .iter()
                .map(|l| {
                    l.wq.data.len()
                        + l.wk.data.len()
                        + l.wv.data.len()
                        + l.wo.data.len()
                        + l.w_mg.data.len()
                        + l.w_mu.data.len()
                        + l.w_md.data.len()
                        + l.attn_conv
                            .as_ref()
                            .map_or(0, |c| c.kernel_proj.data.len() + std::mem::size_of_val(c.base_kernel))
                        + l.mlp_conv
                            .as_ref()
                            .map_or(0, |c| c.kernel_proj.data.len() + std::mem::size_of_val(c.base_kernel))
                })
                .sum::<usize>();
        if free_bytes < needed.saturating_add(reserve) {
            return Ok(false);
        }

        let upload_conv = |opt: &Option<DFlashConvUploadSpec<'_>>| -> Result<Option<GpuDFlashConv>> {
            match opt {
                Some(c) => Ok(Some(GpuDFlashConv {
                    base_kernel: CudaBuf::from_f32(c.base_kernel)?,
                    kernel_proj: GpuWeight::upload(&c.kernel_proj)?,
                    is_pre_post: c.is_pre_post,
                    base_per_channel: c.base_per_channel,
                })),
                None => Ok(None),
            }
        };

        let mut gpu_layers = Vec::with_capacity(layers.len());
        for spec in layers {
            let q_norm = match spec.q_norm {
                Some(v) => Some(CudaBuf::from_f32(v)?),
                None => None,
            };
            let k_norm = match spec.k_norm {
                Some(v) => Some(CudaBuf::from_f32(v)?),
                None => None,
            };
            gpu_layers.push(GpuDFlashLayer {
                input_ln: CudaBuf::from_f32(spec.input_ln)?,
                post_attn_ln: CudaBuf::from_f32(spec.post_attn_ln)?,
                q_norm,
                k_norm,
                wq: GpuWeight::upload(&spec.wq)?,
                wk: GpuWeight::upload(&spec.wk)?,
                wv: GpuWeight::upload(&spec.wv)?,
                wo: GpuWeight::upload(&spec.wo)?,
                w_mg: GpuWeight::upload(&spec.w_mg)?,
                w_mu: GpuWeight::upload(&spec.w_mu)?,
                w_md: GpuWeight::upload(&spec.w_md)?,
                attn_conv: upload_conv(&spec.attn_conv)?,
                mlp_conv: upload_conv(&spec.mlp_conv)?,
            });
        }

        let gpu_lm = match lm_upload_view {
            Some(v) => Some(GpuWeight::upload(&v)?),
            None => None,
        };
        st.dflash = Some(GpuDFlashPlan {
            fc: GpuWeight::upload(&fc)?,
            hidden_norm: CudaBuf::from_f32(hidden_norm)?,
            layers: gpu_layers,
            final_norm: CudaBuf::from_f32(final_norm)?,
            lm_head: gpu_lm,
            scratch: GpuDFlashScratch::new()?,
        });
        Ok(true)
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_dflash(
        &self,
        _fc: TensorView<'_>,
        _hidden_norm: &[f32],
        _layers: &[DFlashLayerUploadSpec<'_>],
        _final_norm: &[f32],
        _lm_head: Option<TensorView<'_>>,
        _fallback_lm_head: TensorView<'_>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Returns `true` if a DFlash drafter is loaded in VRAM on this CUDA backend.
    pub fn has_dflash(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.state
                .lock()
                .expect("CUDA state mutex poisoned")
                .dflash
                .is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Run a complete DFlash / DFlash-2 draft block pass on GPU.
    /// Returns `Ok(true)` if executed on GPU, or `Ok(false)` if drafter is not offloaded.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dflash(
        &self,
        cfg: &DFlashConfig,
        gpu_kv: &mut GpuDFlashKvCache,
        new_ctx_features: &[f32],
        n_new_ctx: usize,
        ctx_start_pos: usize,
        block_embeds: &[f32],
        block_size: usize,
        anchor_pos: usize,
        output_multiplier: f32,
        softcap: f32,
        out_hidden: &mut [f32],
        out_logits: &mut [f32],
    ) -> Result<bool> {
        let mut st = self.state.lock().expect("CUDA state mutex poisoned");
        let shared_lm = st
            .decoder
            .as_ref()
            .and_then(|d| d.lm_head.as_ref())
            .map(|w| (w.buf.as_ptr(), w.dtype));
        let plan = match st.dflash.as_mut() {
            Some(p) => p,
            None => return Ok(false),
        };
        let (lm_ptr, lm_dtype) = match plan.lm_head.as_ref() {
            Some(w) => (w.buf.as_ptr(), w.dtype),
            None => match shared_lm {
                Some(pair) => pair,
                None => return Ok(false),
            },
        };

        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let fc_in = cfg.target_layer_ids.len() * h;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let interleaved = if cfg.rope_interleaved { 1 } else { 0 };
        let is_causal = if cfg.is_causal { 1 } else { 0 };
        let n_groups = (h / cfg.conv_group_size.max(1)).max(1);
        let conv_delta_dim = n_groups * cfg.conv_kernel_size.max(1);

        plan.scratch.ensure(cfg, block_size, n_new_ctx)?;
        if n_new_ctx > 0 {
            let new_ctx_end = ctx_start_pos + n_new_ctx;
            for kv_l in &mut gpu_kv.layers {
                kv_l.ensure_pos(new_ctx_end, ctx_start_pos)?;
            }
            plan.scratch
                .d_ctx_raw
                .copy_f32_from_host(&new_ctx_features[..n_new_ctx * fc_in])?;
            unsafe {
                if is_q8_1_quantized(plan.fc.dtype, fc_in) {
                    ffi::muse_cuda_quantize_q8_1(
                        plan.scratch.d_q8_act.as_ptr(),
                        plan.scratch.d_ctx_raw.as_f32_ptr(),
                        n_new_ctx as i32,
                        fc_in as i32,
                    );
                    ffi::muse_cuda_gemm_q8_1(
                        plan.scratch.d_ctx_proj.as_f32_ptr(),
                        plan.scratch.d_q8_act.as_ptr(),
                        plan.fc.buf.as_ptr(),
                        plan.fc.dtype as u32,
                        std::ptr::null(),
                        n_new_ctx as i32,
                        h as i32,
                        fc_in as i32,
                    );
                } else {
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_ctx_proj.as_f32_ptr(),
                        plan.scratch.d_ctx_raw.as_f32_ptr(),
                        plan.fc.buf.as_ptr(),
                        plan.fc.dtype as u32,
                        std::ptr::null(),
                        n_new_ctx as i32,
                        h as i32,
                        fc_in as i32,
                    );
                }
                ffi::muse_cuda_rmsnorm(
                    plan.scratch.d_ctx_proj.as_f32_ptr(),
                    plan.scratch.d_ctx_proj.as_f32_ptr(),
                    plan.hidden_norm.as_f32_ptr(),
                    n_new_ctx as i32,
                    h as i32,
                    cfg.rms_norm_eps,
                    1,
                    1.0,
                );
            }
        }

        let ctx_len = if n_new_ctx > 0 {
            ctx_start_pos + n_new_ctx
        } else {
            gpu_kv.ctx_len
        };

        plan.scratch
            .d_x
            .copy_f32_from_host(&block_embeds[..block_size * h])?;

        for (l, gl) in plan.layers.iter().enumerate() {
            let kv_l = &gpu_kv.layers[l];
            let is_sliding = if kv_l.is_sliding { 1 } else { 0 };
            unsafe {
                // Inject new target context KV into layer's draft KV cache
                if n_new_ctx > 0 {
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_ctx_k.as_f32_ptr(),
                        plan.scratch.d_ctx_proj.as_f32_ptr(),
                        gl.wk.buf.as_ptr(),
                        gl.wk.dtype as u32,
                        std::ptr::null(),
                        n_new_ctx as i32,
                        kv_dim as i32,
                        h as i32,
                    );
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_ctx_v.as_f32_ptr(),
                        plan.scratch.d_ctx_proj.as_f32_ptr(),
                        gl.wv.buf.as_ptr(),
                        gl.wv.dtype as u32,
                        std::ptr::null(),
                        n_new_ctx as i32,
                        kv_dim as i32,
                        h as i32,
                    );
                    if let Some(ref wkn) = gl.k_norm {
                        ffi::muse_cuda_rmsnorm(
                            plan.scratch.d_ctx_k.as_f32_ptr(),
                            plan.scratch.d_ctx_k.as_f32_ptr(),
                            wkn.as_f32_ptr(),
                            (n_new_ctx * cfg.num_key_value_heads) as i32,
                            cfg.head_dim as i32,
                            cfg.rms_norm_eps,
                            1,
                            1.0,
                        );
                    }
                    if cfg.rope_theta > 0.0 {
                        ffi::muse_cuda_rope(
                            plan.scratch.d_ctx_k.as_f32_ptr(),
                            n_new_ctx as i32,
                            cfg.num_key_value_heads as i32,
                            cfg.head_dim as i32,
                            ctx_start_pos as i32,
                            cfg.rope_theta,
                            interleaved,
                        );
                    }
                    ffi::muse_cuda_kv_store(
                        kv_l.k.as_f32_ptr(),
                        kv_l.v.as_f32_ptr(),
                        plan.scratch.d_ctx_k.as_f32_ptr(),
                        plan.scratch.d_ctx_v.as_f32_ptr(),
                        n_new_ctx as i32,
                        kv_dim as i32,
                        ctx_start_pos as i32,
                        kv_l.capacity as i32,
                        is_sliding,
                    );
                }

                // 1. Pre-attention RMSNorm (standard Qwen3 RMSNorm, mode=1)
                ffi::muse_cuda_rmsnorm(
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    plan.scratch.d_x.as_f32_ptr(),
                    gl.input_ln.as_f32_ptr(),
                    block_size as i32,
                    h as i32,
                    cfg.rms_norm_eps,
                    1,
                    1.0,
                );
                // 1b. Optional DFlash-2 pre-attention grouped local conv
                let attn_in_ptr = if let Some(ref conv) = gl.attn_conv {
                    if conv.is_pre_post {
                        let stride = 2 * conv_delta_dim;
                        ffi::muse_cuda_gemm(
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            conv.kernel_proj.buf.as_ptr(),
                            conv.kernel_proj.dtype as u32,
                            std::ptr::null(),
                            block_size as i32,
                            stride as i32,
                            h as i32,
                        );
                        ffi::muse_cuda_dflash_grouped_conv(
                            plan.scratch.d_conv_out.as_f32_ptr(),
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            conv.base_kernel.as_f32_ptr(),
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            block_size as i32,
                            h as i32,
                            cfg.conv_group_size as i32,
                            cfg.conv_kernel_size as i32,
                            if conv.base_per_channel { 1 } else { 0 },
                            0,
                            stride as i32,
                        );
                        plan.scratch.d_conv_out.as_f32_ptr()
                    } else {
                        plan.scratch.d_norm_x.as_f32_ptr()
                    }
                } else {
                    plan.scratch.d_norm_x.as_f32_ptr()
                };
                // 2. Q, K, V projections for current block (batched __dp4a when quantized)
                let q_q8 = is_q8_1_quantized(gl.wq.dtype, h);
                let k_q8 = is_q8_1_quantized(gl.wk.dtype, h);
                let v_q8 = is_q8_1_quantized(gl.wv.dtype, h);
                if q_q8 || k_q8 || v_q8 {
                    ffi::muse_cuda_quantize_q8_1(
                        plan.scratch.d_q8_act.as_ptr(),
                        attn_in_ptr,
                        block_size as i32,
                        h as i32,
                    );
                }
                for (dst, w, out_n, use_q8) in [
                    (plan.scratch.d_q.as_f32_ptr(), &gl.wq, q_dim, q_q8),
                    (plan.scratch.d_k.as_f32_ptr(), &gl.wk, kv_dim, k_q8),
                    (plan.scratch.d_v.as_f32_ptr(), &gl.wv, kv_dim, v_q8),
                ] {
                    if use_q8 {
                        ffi::muse_cuda_gemm_q8_1(
                            dst,
                            plan.scratch.d_q8_act.as_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            block_size as i32,
                            out_n as i32,
                            h as i32,
                        );
                    } else {
                        ffi::muse_cuda_gemm(
                            dst,
                            attn_in_ptr,
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            block_size as i32,
                            out_n as i32,
                            h as i32,
                        );
                    }
                }
                // 3. Optional QK-norm
                if let Some(ref wqn) = gl.q_norm {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_q.as_f32_ptr(),
                        plan.scratch.d_q.as_f32_ptr(),
                        wqn.as_f32_ptr(),
                        (block_size * cfg.num_attention_heads) as i32,
                        cfg.head_dim as i32,
                        cfg.rms_norm_eps,
                        1,
                        1.0,
                    );
                }
                if let Some(ref wkn) = gl.k_norm {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_k.as_f32_ptr(),
                        plan.scratch.d_k.as_f32_ptr(),
                        wkn.as_f32_ptr(),
                        (block_size * cfg.num_key_value_heads) as i32,
                        cfg.head_dim as i32,
                        cfg.rms_norm_eps,
                        1,
                        1.0,
                    );
                }
                // 4. RoPE at [anchor_pos .. anchor_pos + block_size)
                if cfg.rope_theta > 0.0 {
                    ffi::muse_cuda_rope(
                        plan.scratch.d_q.as_f32_ptr(),
                        block_size as i32,
                        cfg.num_attention_heads as i32,
                        cfg.head_dim as i32,
                        anchor_pos as i32,
                        cfg.rope_theta,
                        interleaved,
                    );
                    ffi::muse_cuda_rope(
                        plan.scratch.d_k.as_f32_ptr(),
                        block_size as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        anchor_pos as i32,
                        cfg.rope_theta,
                        interleaved,
                    );
                }
                // 5. Block-parallel GQA attention over cached context + current block
                ffi::muse_cuda_gqa_dflash(
                    plan.scratch.d_attn_out.as_f32_ptr(),
                    plan.scratch.d_q.as_f32_ptr(),
                    plan.scratch.d_k.as_f32_ptr(),
                    plan.scratch.d_v.as_f32_ptr(),
                    kv_l.k.as_f32_ptr(),
                    kv_l.v.as_f32_ptr(),
                    block_size as i32,
                    ctx_len as i32,
                    anchor_pos as i32,
                    cfg.num_attention_heads as i32,
                    cfg.num_key_value_heads as i32,
                    cfg.head_dim as i32,
                    kv_l.capacity as i32,
                    cfg.sliding_window as i32,
                    is_sliding,
                    is_causal,
                    attn_scale,
                );
                // 6. Output projection
                ffi::muse_cuda_gemm(
                    plan.scratch.d_proj_out.as_f32_ptr(),
                    plan.scratch.d_attn_out.as_f32_ptr(),
                    gl.wo.buf.as_ptr(),
                    gl.wo.dtype as u32,
                    std::ptr::null(),
                    block_size as i32,
                    h as i32,
                    q_dim as i32,
                );
                // 7. Optional DFlash-2 post-attention grouped local conv + residual add
                if let Some(ref conv) = gl.attn_conv {
                    let bpc = if conv.base_per_channel { 1 } else { 0 };
                    if conv.is_pre_post {
                        let base_post_off = if conv.base_per_channel {
                            cfg.conv_kernel_size * h
                        } else {
                            conv_delta_dim
                        };
                        ffi::muse_cuda_dflash_grouped_conv(
                            plan.scratch.d_conv_out.as_f32_ptr(),
                            plan.scratch.d_proj_out.as_f32_ptr(),
                            conv.base_kernel.as_f32_ptr().add(base_post_off),
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            block_size as i32,
                            h as i32,
                            cfg.conv_group_size as i32,
                            cfg.conv_kernel_size as i32,
                            bpc,
                            conv_delta_dim as i32,
                            (2 * conv_delta_dim) as i32,
                        );
                    } else {
                        ffi::muse_cuda_gemm(
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            plan.scratch.d_proj_out.as_f32_ptr(),
                            conv.kernel_proj.buf.as_ptr(),
                            conv.kernel_proj.dtype as u32,
                            std::ptr::null(),
                            block_size as i32,
                            conv_delta_dim as i32,
                            h as i32,
                        );
                        ffi::muse_cuda_dflash_grouped_conv(
                            plan.scratch.d_conv_out.as_f32_ptr(),
                            plan.scratch.d_proj_out.as_f32_ptr(),
                            conv.base_kernel.as_f32_ptr(),
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            block_size as i32,
                            h as i32,
                            cfg.conv_group_size as i32,
                            cfg.conv_kernel_size as i32,
                            bpc,
                            0,
                            conv_delta_dim as i32,
                        );
                    }
                    ffi::muse_cuda_vec_add(
                        plan.scratch.d_x.as_f32_ptr(),
                        plan.scratch.d_conv_out.as_f32_ptr(),
                        (block_size * h) as i32,
                    );
                } else {
                    ffi::muse_cuda_vec_add(
                        plan.scratch.d_x.as_f32_ptr(),
                        plan.scratch.d_proj_out.as_f32_ptr(),
                        (block_size * h) as i32,
                    );
                }
                // 8. Pre-MLP RMSNorm + optional pre-MLP conv + SwiGLU MLP
                ffi::muse_cuda_rmsnorm(
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    plan.scratch.d_x.as_f32_ptr(),
                    gl.post_attn_ln.as_f32_ptr(),
                    block_size as i32,
                    h as i32,
                    cfg.rms_norm_eps,
                    1,
                    1.0,
                );
                let mlp_in_ptr = if let Some(ref conv) = gl.mlp_conv {
                    if conv.is_pre_post {
                        let stride = 2 * conv_delta_dim;
                        ffi::muse_cuda_gemm(
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            conv.kernel_proj.buf.as_ptr(),
                            conv.kernel_proj.dtype as u32,
                            std::ptr::null(),
                            block_size as i32,
                            stride as i32,
                            h as i32,
                        );
                        ffi::muse_cuda_dflash_grouped_conv(
                            plan.scratch.d_conv_out.as_f32_ptr(),
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            conv.base_kernel.as_f32_ptr(),
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            block_size as i32,
                            h as i32,
                            cfg.conv_group_size as i32,
                            cfg.conv_kernel_size as i32,
                            if conv.base_per_channel { 1 } else { 0 },
                            0,
                            stride as i32,
                        );
                        plan.scratch.d_conv_out.as_f32_ptr()
                    } else {
                        plan.scratch.d_norm_x.as_f32_ptr()
                    }
                } else {
                    plan.scratch.d_norm_x.as_f32_ptr()
                };
                let mg_q8 = is_q8_1_quantized(gl.w_mg.dtype, h);
                let mu_q8 = is_q8_1_quantized(gl.w_mu.dtype, h);
                if mg_q8 || mu_q8 {
                    ffi::muse_cuda_quantize_q8_1(
                        plan.scratch.d_q8_act.as_ptr(),
                        mlp_in_ptr,
                        block_size as i32,
                        h as i32,
                    );
                }
                for (dst, w, use_q8) in [
                    (plan.scratch.d_mlp_gate.as_f32_ptr(), &gl.w_mg, mg_q8),
                    (plan.scratch.d_mlp_up.as_f32_ptr(), &gl.w_mu, mu_q8),
                ] {
                    if use_q8 {
                        ffi::muse_cuda_gemm_q8_1(
                            dst,
                            plan.scratch.d_q8_act.as_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            block_size as i32,
                            inter as i32,
                            h as i32,
                        );
                    } else {
                        ffi::muse_cuda_gemm(
                            dst,
                            mlp_in_ptr,
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            block_size as i32,
                            inter as i32,
                            h as i32,
                        );
                    }
                }
                if is_q8_1_quantized(gl.w_md.dtype, inter) {
                    ffi::muse_cuda_swiglu_q8_1(
                        std::ptr::null_mut(),
                        plan.scratch.d_q8_act.as_ptr(),
                        plan.scratch.d_mlp_gate.as_f32_ptr(),
                        plan.scratch.d_mlp_up.as_f32_ptr(),
                        (block_size * inter) as i32,
                    );
                    ffi::muse_cuda_gemm_q8_1(
                        plan.scratch.d_mlp_down.as_f32_ptr(),
                        plan.scratch.d_q8_act.as_ptr(),
                        gl.w_md.buf.as_ptr(),
                        gl.w_md.dtype as u32,
                        std::ptr::null(),
                        block_size as i32,
                        h as i32,
                        inter as i32,
                    );
                } else {
                    ffi::muse_cuda_swiglu(
                        plan.scratch.d_mlp_gate.as_f32_ptr(),
                        plan.scratch.d_mlp_up.as_f32_ptr(),
                        (block_size * inter) as i32,
                    );
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_mlp_down.as_f32_ptr(),
                        plan.scratch.d_mlp_gate.as_f32_ptr(),
                        gl.w_md.buf.as_ptr(),
                        gl.w_md.dtype as u32,
                        std::ptr::null(),
                        block_size as i32,
                        h as i32,
                        inter as i32,
                    );
                }
                // 9. Optional DFlash-2 post-MLP grouped local conv + residual add
                if let Some(ref conv) = gl.mlp_conv {
                    let bpc = if conv.base_per_channel { 1 } else { 0 };
                    if conv.is_pre_post {
                        let base_post_off = if conv.base_per_channel {
                            cfg.conv_kernel_size * h
                        } else {
                            conv_delta_dim
                        };
                        ffi::muse_cuda_dflash_grouped_conv(
                            plan.scratch.d_conv_out.as_f32_ptr(),
                            plan.scratch.d_mlp_down.as_f32_ptr(),
                            conv.base_kernel.as_f32_ptr().add(base_post_off),
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            block_size as i32,
                            h as i32,
                            cfg.conv_group_size as i32,
                            cfg.conv_kernel_size as i32,
                            bpc,
                            conv_delta_dim as i32,
                            (2 * conv_delta_dim) as i32,
                        );
                    } else {
                        ffi::muse_cuda_gemm(
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            plan.scratch.d_mlp_down.as_f32_ptr(),
                            conv.kernel_proj.buf.as_ptr(),
                            conv.kernel_proj.dtype as u32,
                            std::ptr::null(),
                            block_size as i32,
                            conv_delta_dim as i32,
                            h as i32,
                        );
                        ffi::muse_cuda_dflash_grouped_conv(
                            plan.scratch.d_conv_out.as_f32_ptr(),
                            plan.scratch.d_mlp_down.as_f32_ptr(),
                            conv.base_kernel.as_f32_ptr(),
                            plan.scratch.d_conv_delta.as_f32_ptr(),
                            block_size as i32,
                            h as i32,
                            cfg.conv_group_size as i32,
                            cfg.conv_kernel_size as i32,
                            bpc,
                            0,
                            conv_delta_dim as i32,
                        );
                    }
                    ffi::muse_cuda_vec_add(
                        plan.scratch.d_x.as_f32_ptr(),
                        plan.scratch.d_conv_out.as_f32_ptr(),
                        (block_size * h) as i32,
                    );
                } else {
                    ffi::muse_cuda_vec_add(
                        plan.scratch.d_x.as_f32_ptr(),
                        plan.scratch.d_mlp_down.as_f32_ptr(),
                        (block_size * h) as i32,
                    );
                }
            }
        }

        gpu_kv.ctx_len = ctx_len;

        // Final RMSNorm over all `block_size` positions -> copy to `out_hidden`
        // LM head over positions `1..block_size` -> softcap -> copy to `out_logits`
        let n_pred = block_size - 1;
        let total_logits = n_pred * cfg.vocab_size;
        unsafe {
            ffi::muse_cuda_rmsnorm(
                plan.scratch.d_norm_x.as_f32_ptr(),
                plan.scratch.d_x.as_f32_ptr(),
                plan.final_norm.as_f32_ptr(),
                block_size as i32,
                h as i32,
                cfg.rms_norm_eps,
                1,
                1.0,
            );
            let pred_hidden = plan.scratch.d_norm_x.as_f32_ptr().add(h);
            if is_q8_1_quantized(lm_dtype, h) {
                ffi::muse_cuda_quantize_q8_1(
                    plan.scratch.d_q8_act.as_ptr(),
                    pred_hidden,
                    n_pred as i32,
                    h as i32,
                );
                ffi::muse_cuda_gemm_q8_1(
                    plan.scratch.d_logits.as_f32_ptr(),
                    plan.scratch.d_q8_act.as_ptr(),
                    lm_ptr,
                    lm_dtype as u32,
                    std::ptr::null(),
                    n_pred as i32,
                    cfg.vocab_size as i32,
                    h as i32,
                );
            } else {
                ffi::muse_cuda_gemm(
                    plan.scratch.d_logits.as_f32_ptr(),
                    pred_hidden,
                    lm_ptr,
                    lm_dtype as u32,
                    std::ptr::null(),
                    n_pred as i32,
                    cfg.vocab_size as i32,
                    h as i32,
                );
            }
            ffi::muse_cuda_logit_softcap(
                plan.scratch.d_logits.as_f32_ptr(),
                total_logits as i32,
                output_multiplier,
                softcap,
            );
        }
        plan.scratch
            .d_norm_x
            .copy_f32_to_host(&mut out_hidden[..block_size * h])?;
        plan.scratch
            .d_logits
            .copy_f32_to_host(&mut out_logits[..total_logits])?;
        Ok(true)
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dflash(
        &self,
        _cfg: &DFlashConfig,
        _gpu_kv: &mut GpuDFlashKvCache,
        _new_ctx_features: &[f32],
        _n_new_ctx: usize,
        _ctx_start_pos: usize,
        _block_embeds: &[f32],
        _block_size: usize,
        _anchor_pos: usize,
        _output_multiplier: f32,
        _softcap: f32,
        _out_hidden: &mut [f32],
        _out_logits: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }

}
