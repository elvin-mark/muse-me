//! VRAM-resident Muse-Glimmer decoder layer plan, scratch workspace, and CUDA Graph decode.

use crate::core::error::Result;
#[cfg(feature = "cuda")]
use crate::core::error::Error;
#[cfg(not(feature = "cuda"))]
use crate::core::tensor::DType;
use crate::core::tensor::TensorView;
use crate::model::config::TextConfig;

use super::kv_cache::GpuKvCache;
use super::CudaBackend;
#[cfg(feature = "cuda")]
use super::ffi;
#[cfg(feature = "cuda")]
use super::memory::{is_q8_1_quantized, CudaBuf, CudaGraphExec, GpuWeight, PinnedBuf};
#[cfg(feature = "cuda")]
use super::Q8_1_BLOCK_BYTES;

/// GPU-resident weights and norms for a single Muse-Glimmer decoder layer.
#[cfg(feature = "cuda")]
pub(super) struct GpuDecoderLayer {
    input_ln: CudaBuf,
    post_attn_ln: CudaBuf,
    pre_ffn_ln: CudaBuf,
    post_ffn_ln: CudaBuf,
    q_norm: Option<CudaBuf>,
    k_norm: Option<CudaBuf>,
    wq: GpuWeight,
    wk: GpuWeight,
    wv: GpuWeight,
    wg: GpuWeight,
    wo: GpuWeight,
    w_mg: GpuWeight,
    w_mu: GpuWeight,
    w_md: GpuWeight,
}

/// Persistent GPU scratch buffers & pinned host staging for zero-allocation decoder passes.
#[cfg(feature = "cuda")]
pub(super) struct GpuDecoderScratch {
    d_x: CudaBuf,
    d_norm_x: CudaBuf,
    d_q8_act: CudaBuf,
    d_pos: CudaBuf,
    d_q: CudaBuf,
    d_k: CudaBuf,
    d_v: CudaBuf,
    d_attn_gate: CudaBuf,
    d_attn_out: CudaBuf,
    d_proj_out: CudaBuf,
    d_mlp_gate: CudaBuf,
    d_mlp_up: CudaBuf,
    d_mlp_down: CudaBuf,
    d_logits: CudaBuf,
    d_argmax: CudaBuf,
    d_tap: CudaBuf,
    h_x: PinnedBuf,
    h_pos: PinnedBuf,
    h_logits: PinnedBuf,
    generation: u64,
}

#[cfg(feature = "cuda")]
impl GpuDecoderScratch {
    fn new() -> Result<Self> {
        Ok(Self {
            d_x: CudaBuf::alloc(4)?,
            d_norm_x: CudaBuf::alloc(4)?,
            d_q8_act: CudaBuf::alloc(Q8_1_BLOCK_BYTES)?,
            d_pos: CudaBuf::alloc(4)?,
            d_q: CudaBuf::alloc(4)?,
            d_k: CudaBuf::alloc(4)?,
            d_v: CudaBuf::alloc(4)?,
            d_attn_gate: CudaBuf::alloc(4)?,
            d_attn_out: CudaBuf::alloc(4)?,
            d_proj_out: CudaBuf::alloc(4)?,
            d_mlp_gate: CudaBuf::alloc(4)?,
            d_mlp_up: CudaBuf::alloc(4)?,
            d_mlp_down: CudaBuf::alloc(4)?,
            d_logits: CudaBuf::alloc(4)?,
            d_argmax: CudaBuf::alloc(64)?,
            d_tap: CudaBuf::alloc(4)?,
            h_x: PinnedBuf::alloc(4096)?,
            h_pos: PinnedBuf::alloc(4)?,
            h_logits: PinnedBuf::alloc(4096)?,
            generation: 1,
        })
    }

    fn ensure(&mut self, cfg: &TextConfig, seq_len: usize, logits_rows: usize) -> Result<()> {
        let f32_b = std::mem::size_of::<f32>();
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let max_q8_elems = h.max(q_dim).max(inter);
        let q8_bytes = seq_len * max_q8_elems.div_ceil(32) * Q8_1_BLOCK_BYTES;
        let logits_elems = logits_rows.max(1) * cfg.vocab_size;

        let mut realloc = false;
        realloc |= self.d_x.ensure(seq_len * h * f32_b)?;
        realloc |= self.d_norm_x.ensure(seq_len * h * f32_b)?;
        realloc |= self.d_q8_act.ensure(q8_bytes)?;
        realloc |= self.d_q.ensure(seq_len * q_dim * f32_b)?;
        realloc |= self.d_k.ensure(seq_len * kv_dim * f32_b)?;
        realloc |= self.d_v.ensure(seq_len * kv_dim * f32_b)?;
        realloc |= self.d_attn_gate.ensure(seq_len * q_dim * f32_b)?;
        realloc |= self.d_attn_out.ensure(seq_len * q_dim * f32_b)?;
        realloc |= self.d_proj_out.ensure(seq_len * h * f32_b)?;
        realloc |= self.d_mlp_gate.ensure(seq_len * inter * f32_b)?;
        realloc |= self.d_mlp_up.ensure(seq_len * inter * f32_b)?;
        realloc |= self.d_mlp_down.ensure(seq_len * h * f32_b)?;
        realloc |= self.d_logits.ensure(logits_elems * f32_b)?;
        realloc |= self.d_argmax.ensure(logits_rows.max(1) * std::mem::size_of::<u32>())?;
        if realloc {
            self.generation += 1;
        }
        self.h_x.ensure(seq_len * h * f32_b)?;
        self.h_logits.ensure(logits_elems * f32_b)?;
        Ok(())
    }
}


/// Outcome of a GPU-resident decoder pass.
pub enum GpuForwardOutcome {
    /// All layers, final norm, LM head, and softcap completed on GPU; `out_logits` populated.
    Complete,
    /// Layers `0..next_layer` completed on GPU and hidden states were copied to `scratch.x`.
    /// Caller should finish `next_layer..num_hidden_layers` and LM head on CPU.
    ContinueOnCpuFromLayer(usize),
}

/// Borrowed host views of one layer's weights & 1D norms for GPU pre-upload.
pub struct LayerUploadSpec<'a> {
    pub input_ln: &'a [f32],
    pub post_attn_ln: &'a [f32],
    pub pre_ffn_ln: &'a [f32],
    pub post_ffn_ln: &'a [f32],
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub wq: TensorView<'a>,
    pub wk: TensorView<'a>,
    pub wv: TensorView<'a>,
    pub wg: TensorView<'a>,
    pub wo: TensorView<'a>,
    pub w_mg: TensorView<'a>,
    pub w_mu: TensorView<'a>,
    pub w_md: TensorView<'a>,
}

#[cfg(feature = "cuda")]
pub(super) struct GpuDecoderPlan {
    pub(super) layers: Vec<GpuDecoderLayer>,
    pub(super) final_norm: Option<CudaBuf>,
    pub(super) lm_head: Option<GpuWeight>,
    pub(super) scratch: GpuDecoderScratch,
    pub(super) total_layers: usize,
}


impl CudaBackend {

    /// Return `(gpu_layers, total_layers, lm_head_on_gpu)` if decoder weights were pre-uploaded.
    #[cfg(feature = "cuda")]
    pub fn decoder_offload_summary(&self) -> Option<(usize, usize, bool)> {
        let st = self.state.lock().expect("CUDA state mutex poisoned");
        st.decoder
            .as_ref()
            .map(|d| (d.layers.len(), d.total_layers, d.lm_head.is_some()))
    }

    #[cfg(not(feature = "cuda"))]
    pub fn decoder_offload_summary(&self) -> Option<(usize, usize, bool)> {
        None
    }

    /// Pre-upload as many whole decoder layers (and `lm_head`) as fit cleanly in available VRAM,
    /// reserving headroom for KV cache and activation workspaces to prevent cache thrashing.
    #[cfg(feature = "cuda")]
    pub fn prepare_decoder(
        &self,
        cfg: &TextConfig,
        layers: &[LayerUploadSpec<'_>],
        final_norm: &[f32],
        lm_head: &TensorView<'_>,
    ) -> Result<usize> {
        let mut st = self.state.lock().expect("CUDA state mutex poisoned");
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        let rc = unsafe { ffi::muse_cuda_mem_info(&mut free_bytes, &mut total_bytes) };
        if rc != 0 {
            return Err(Error::Cuda("cudaMemGetInfo failed".into()));
        }

        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let est_kv = cfg.num_hidden_layers * cfg.sliding_window.min(2048) * kv_dim * 8;
        let est_scratch = (cfg.hidden_size * 4
            + cfg.num_attention_heads * cfg.head_dim * 3
            + cfg.intermediate_size * 2
            + cfg.vocab_size)
            * 4
            * 4;
        let reserve = (est_kv + est_scratch + 128 * 1024 * 1024).min(total_bytes / 4);
        let mut budget = free_bytes.saturating_sub(reserve);

        let mut gpu_layers = Vec::with_capacity(layers.len());
        for spec in layers {
            let layer_bytes = spec.wq.data.len()
                + spec.wk.data.len()
                + spec.wv.data.len()
                + spec.wg.data.len()
                + spec.wo.data.len()
                + spec.w_mg.data.len()
                + spec.w_mu.data.len()
                + spec.w_md.data.len()
                + (spec.input_ln.len()
                    + spec.post_attn_ln.len()
                    + spec.pre_ffn_ln.len()
                    + spec.post_ffn_ln.len())
                    * 4
                + spec.q_norm.map_or(0, std::mem::size_of_val)
                + spec.k_norm.map_or(0, std::mem::size_of_val);

            if layer_bytes > budget {
                break;
            }
            let uploaded = (|| -> Result<GpuDecoderLayer> {
                Ok(GpuDecoderLayer {
                    input_ln: CudaBuf::from_f32(spec.input_ln)?,
                    post_attn_ln: CudaBuf::from_f32(spec.post_attn_ln)?,
                    pre_ffn_ln: CudaBuf::from_f32(spec.pre_ffn_ln)?,
                    post_ffn_ln: CudaBuf::from_f32(spec.post_ffn_ln)?,
                    q_norm: spec.q_norm.map(CudaBuf::from_f32).transpose()?,
                    k_norm: spec.k_norm.map(CudaBuf::from_f32).transpose()?,
                    wq: GpuWeight::upload(&spec.wq)?,
                    wk: GpuWeight::upload(&spec.wk)?,
                    wv: GpuWeight::upload(&spec.wv)?,
                    wg: GpuWeight::upload(&spec.wg)?,
                    wo: GpuWeight::upload(&spec.wo)?,
                    w_mg: GpuWeight::upload(&spec.w_mg)?,
                    w_mu: GpuWeight::upload(&spec.w_mu)?,
                    w_md: GpuWeight::upload(&spec.w_md)?,
                })
            })();
            match uploaded {
                Ok(gl) => {
                    budget = budget.saturating_sub(layer_bytes);
                    gpu_layers.push(gl);
                }
                Err(_) => break,
            }
        }

        let mut gpu_final_norm = None;
        let mut gpu_lm_head = None;
        if gpu_layers.len() == layers.len()
            && lm_head.data.len() + std::mem::size_of_val(final_norm) <= budget
        {
            if let (Ok(fn_buf), Ok(lm_w)) =
                (CudaBuf::from_f32(final_norm), GpuWeight::upload(lm_head))
            {
                gpu_final_norm = Some(fn_buf);
                gpu_lm_head = Some(lm_w);
            }
        }

        let n_gpu = gpu_layers.len();
        let scratch = GpuDecoderScratch::new()?;
        st.decoder = Some(GpuDecoderPlan {
            layers: gpu_layers,
            final_norm: gpu_final_norm,
            lm_head: gpu_lm_head,
            scratch,
            total_layers: layers.len(),
        });
        Ok(n_gpu)
    }

    #[cfg(not(feature = "cuda"))]
    pub fn prepare_decoder(
        &self,
        _cfg: &TextConfig,
        _layers: &[LayerUploadSpec<'_>],
        _final_norm: &[f32],
        _lm_head: &TensorView<'_>,
    ) -> Result<usize> {
        let _ = DType::F32;
        Ok(0)
    }

    /// Run all VRAM-resident decoder layers (and optionally final norm + LM head + softcap)
    /// asynchronously on GPU.
    ///
    /// - For decode (`seq_len == 1`), uses fused `BlockQ8_1` + `__dp4a` kernels and captures/replays
    ///   a per-session CUDA Graph (single host launch per token).
    /// - For prefill (`seq_len > 1`), uses register-tiled `BM = 4` GEMM on the dedicated stream.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decoder(
        &self,
        cfg: &TextConfig,
        gpu_kv: &mut GpuKvCache,
        host_x: &mut [f32],
        seq_len: usize,
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<GpuForwardOutcome> {
        self.forward_decoder_ext(
            cfg, gpu_kv, host_x, seq_len, start_pos, out_logits, false, None, None,
        )
    }

    /// Extended GPU-resident decoder pass supporting all-position logits, GPU argmax, and intermediate hidden-state tapping.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decoder_ext(
        &self,
        cfg: &TextConfig,
        gpu_kv: &mut GpuKvCache,
        host_x: &mut [f32],
        seq_len: usize,
        start_pos: usize,
        out_logits: &mut [f32],
        all_logits: bool,
        mut tap: Option<(&[usize], &mut [f32])>,
        out_argmax: Option<&mut [u32]>,
    ) -> Result<GpuForwardOutcome> {
        let mut st = self.state.lock().expect("CUDA state mutex poisoned");
        let plan = match st.decoder.as_mut() {
            Some(p) if !p.layers.is_empty() => p,
            _ => return Ok(GpuForwardOutcome::ContinueOnCpuFromLayer(0)),
        };

        let n_gpu = plan.layers.len();
        let h = cfg.hidden_size;
        let full_gpu_lm =
            n_gpu == cfg.num_hidden_layers && plan.final_norm.is_some() && plan.lm_head.is_some();
        let logits_rows = if all_logits { seq_len } else { 1 };

        // Ensure scratch & KV buffers BEFORE any graph capture or kernel launch.
        plan.scratch.ensure(cfg, seq_len, logits_rows)?;
        let mut kv_reallocated = false;
        for kv_l in gpu_kv.layers.iter_mut().take(n_gpu) {
            kv_reallocated |= kv_l.ensure_pos(start_pos + seq_len, start_pos)?;
        }
        if kv_reallocated || gpu_kv.captured_scratch_gen != plan.scratch.generation {
            gpu_kv.decode_graph = None;
        }

        if seq_len == 1 && tap.is_none() {
            // Capture decode CUDA Graph once on an idle stream (re-captures only if KV/scratch grew).
            if gpu_kv.decode_graph.is_none() {
                let _ = unsafe { ffi::muse_cuda_sync() };
                let begin_rc = unsafe { ffi::muse_cuda_graph_begin() };
                if begin_rc == 0 {
                    let enqueue_res = enqueue_decode_step(cfg, plan, gpu_kv, full_gpu_lm);
                    let exec_ptr = unsafe { ffi::muse_cuda_graph_end() };
                    enqueue_res?;
                    if !exec_ptr.is_null() {
                        gpu_kv.decode_graph = Some(CudaGraphExec { ptr: exec_ptr });
                        gpu_kv.captured_scratch_gen = plan.scratch.generation;
                    }
                }
            }

            // Async pinned H2D for hidden state `[h]` + device-side position `d_pos`.
            let x_bytes = h * std::mem::size_of::<f32>();
            plan.scratch.h_x.as_f32_slice_mut(h).copy_from_slice(&host_x[..h]);
            unsafe {
                *(plan.scratch.h_pos.as_ptr() as *mut i32) = start_pos as i32;
                if ffi::muse_cuda_h2d_async(
                    plan.scratch.d_x.as_ptr(),
                    plan.scratch.h_x.as_ptr(),
                    x_bytes,
                ) != 0
                    || ffi::muse_cuda_h2d_async(
                        plan.scratch.d_pos.as_ptr(),
                        plan.scratch.h_pos.as_ptr(),
                        std::mem::size_of::<i32>(),
                    ) != 0
                {
                    return Err(Error::Cuda("async H2D copy failed".into()));
                }
            }

            if let Some(ref graph) = gpu_kv.decode_graph {
                let rc = unsafe { ffi::muse_cuda_graph_launch(graph.ptr) };
                if rc != 0 {
                    return Err(Error::Cuda("cudaGraphLaunch failed".into()));
                }
            } else {
                // Fallback if capture was unavailable on this driver/environment.
                enqueue_decode_step(cfg, plan, gpu_kv, full_gpu_lm)?;
            }

            // Single pinned async D2H + stream sync.
            if full_gpu_lm {
                let l_bytes = cfg.vocab_size * std::mem::size_of::<f32>();
                unsafe {
                    if ffi::muse_cuda_d2h_async(
                        plan.scratch.h_logits.as_ptr(),
                        plan.scratch.d_logits.as_ptr(),
                        l_bytes,
                    ) != 0
                        || ffi::muse_cuda_sync() != 0
                    {
                        return Err(Error::Cuda("async D2H logits / sync failed".into()));
                    }
                }
                out_logits[..cfg.vocab_size]
                    .copy_from_slice(plan.scratch.h_logits.as_f32_slice(cfg.vocab_size));
                return Ok(GpuForwardOutcome::Complete);
            } else {
                unsafe {
                    if ffi::muse_cuda_d2h_async(
                        plan.scratch.h_x.as_ptr(),
                        plan.scratch.d_x.as_ptr(),
                        x_bytes,
                    ) != 0
                        || ffi::muse_cuda_sync() != 0
                    {
                        return Err(Error::Cuda("async D2H hidden / sync failed".into()));
                    }
                }
                host_x[..h].copy_from_slice(plan.scratch.h_x.as_f32_slice(h));
                return Ok(GpuForwardOutcome::ContinueOnCpuFromLayer(n_gpu));
            }
        }

        // Prefill / speculative-verify path (`seq_len > 1`):
        // Uses fused multi-row `BlockQ8_1` producers + single-weight-read `__dp4a` GEMM (`BM <= 16`),
        // async GPU D2D tap staging (eliminating mid-pass syncs), and optional GPU argmax D2H.
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let norm_mode = if cfg.norms_precentered { 1 } else { 2 };
        let interleaved = if cfg.rope_interleaved { 1 } else { 0 };

        let n_taps = tap.as_ref().map_or(0, |(ids, _)| ids.len());
        if n_taps > 0 {
            plan.scratch
                .d_tap
                .ensure(n_taps * seq_len * h * std::mem::size_of::<f32>())?;
        }

        plan.scratch.d_x.copy_f32_from_host(&host_x[..seq_len * h])?;

        for (l, gl) in plan.layers.iter().enumerate() {
            let kv_l = &gpu_kv.layers[l];
            let is_sliding = if kv_l.is_sliding { 1 } else { 0 };
            let q_q8 = is_q8_1_quantized(gl.wq.dtype, h);
            let k_q8 = is_q8_1_quantized(gl.wk.dtype, h);
            let v_q8 = is_q8_1_quantized(gl.wv.dtype, h);
            let g_q8 = is_q8_1_quantized(gl.wg.dtype, h);
            let any_qkvg_q8 = q_q8 || k_q8 || v_q8 || g_q8;
            let any_qkvg_f32 = !(q_q8 && k_q8 && v_q8 && g_q8);
            unsafe {
                if any_qkvg_q8 {
                    let f32_dst = if any_qkvg_f32 {
                        plan.scratch.d_norm_x.as_f32_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    ffi::muse_cuda_rmsnorm_q8_1_rows(
                        f32_dst,
                        plan.scratch.d_q8_act.as_ptr(),
                        plan.scratch.d_x.as_f32_ptr(),
                        gl.input_ln.as_f32_ptr(),
                        seq_len as i32,
                        h as i32,
                        cfg.rms_norm_eps,
                        norm_mode,
                    );
                } else {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        plan.scratch.d_x.as_f32_ptr(),
                        gl.input_ln.as_f32_ptr(),
                        seq_len as i32,
                        h as i32,
                        cfg.rms_norm_eps,
                        norm_mode,
                        1.0,
                    );
                }

                for (dst, w, out_n, use_q8) in [
                    (plan.scratch.d_q.as_f32_ptr(), &gl.wq, q_dim, q_q8),
                    (plan.scratch.d_k.as_f32_ptr(), &gl.wk, kv_dim, k_q8),
                    (plan.scratch.d_v.as_f32_ptr(), &gl.wv, kv_dim, v_q8),
                    (plan.scratch.d_attn_gate.as_f32_ptr(), &gl.wg, q_dim, g_q8),
                ] {
                    if use_q8 {
                        ffi::muse_cuda_gemm_q8_1(
                            dst,
                            plan.scratch.d_q8_act.as_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            seq_len as i32,
                            out_n as i32,
                            h as i32,
                        );
                    } else {
                        ffi::muse_cuda_gemm(
                            dst,
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            seq_len as i32,
                            out_n as i32,
                            h as i32,
                        );
                    }
                }

                if let Some(ref wqn) = gl.q_norm {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_q.as_f32_ptr(),
                        plan.scratch.d_q.as_f32_ptr(),
                        wqn.as_f32_ptr(),
                        (seq_len * cfg.num_attention_heads) as i32,
                        cfg.head_dim as i32,
                        cfg.rms_norm_eps,
                        1,
                        1.0,
                    );
                } else {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_q.as_f32_ptr(),
                        plan.scratch.d_q.as_f32_ptr(),
                        std::ptr::null(),
                        (seq_len * cfg.num_attention_heads) as i32,
                        cfg.head_dim as i32,
                        cfg.rms_norm_eps,
                        0,
                        cfg.qk_scale_factor,
                    );
                }

                if let Some(ref wkn) = gl.k_norm {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_k.as_f32_ptr(),
                        plan.scratch.d_k.as_f32_ptr(),
                        wkn.as_f32_ptr(),
                        (seq_len * cfg.num_key_value_heads) as i32,
                        cfg.head_dim as i32,
                        cfg.rms_norm_eps,
                        1,
                        1.0,
                    );
                } else {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_k.as_f32_ptr(),
                        plan.scratch.d_k.as_f32_ptr(),
                        std::ptr::null(),
                        (seq_len * cfg.num_key_value_heads) as i32,
                        cfg.head_dim as i32,
                        cfg.rms_norm_eps,
                        0,
                        1.0,
                    );
                }

                let theta = cfg.layer_rope_theta[l];
                if theta > 0.0 {
                    ffi::muse_cuda_rope(
                        plan.scratch.d_q.as_f32_ptr(),
                        seq_len as i32,
                        cfg.num_attention_heads as i32,
                        cfg.head_dim as i32,
                        start_pos as i32,
                        theta,
                        interleaved,
                    );
                    ffi::muse_cuda_rope(
                        plan.scratch.d_k.as_f32_ptr(),
                        seq_len as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        start_pos as i32,
                        theta,
                        interleaved,
                    );
                }

                ffi::muse_cuda_gqa_causal(
                    plan.scratch.d_attn_out.as_f32_ptr(),
                    plan.scratch.d_q.as_f32_ptr(),
                    plan.scratch.d_k.as_f32_ptr(),
                    plan.scratch.d_v.as_f32_ptr(),
                    kv_l.k.as_f32_ptr(),
                    kv_l.v.as_f32_ptr(),
                    seq_len as i32,
                    cfg.num_attention_heads as i32,
                    cfg.num_key_value_heads as i32,
                    cfg.head_dim as i32,
                    start_pos as i32,
                    kv_l.capacity as i32,
                    cfg.sliding_window as i32,
                    is_sliding,
                    attn_scale,
                );
                ffi::muse_cuda_kv_store(
                    kv_l.k.as_f32_ptr(),
                    kv_l.v.as_f32_ptr(),
                    plan.scratch.d_k.as_f32_ptr(),
                    plan.scratch.d_v.as_f32_ptr(),
                    seq_len as i32,
                    kv_dim as i32,
                    start_pos as i32,
                    kv_l.capacity as i32,
                    is_sliding,
                );
                if is_q8_1_quantized(gl.wo.dtype, q_dim) {
                    ffi::muse_cuda_sigmoid_gate_q8_1(
                        std::ptr::null_mut(),
                        plan.scratch.d_q8_act.as_ptr(),
                        plan.scratch.d_attn_out.as_f32_ptr(),
                        plan.scratch.d_attn_gate.as_f32_ptr(),
                        (seq_len * q_dim) as i32,
                    );
                    ffi::muse_cuda_gemm_q8_1(
                        plan.scratch.d_proj_out.as_f32_ptr(),
                        plan.scratch.d_q8_act.as_ptr(),
                        gl.wo.buf.as_ptr(),
                        gl.wo.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        h as i32,
                        q_dim as i32,
                    );
                } else {
                    ffi::muse_cuda_sigmoid_gate(
                        plan.scratch.d_attn_out.as_f32_ptr(),
                        plan.scratch.d_attn_gate.as_f32_ptr(),
                        (seq_len * q_dim) as i32,
                    );
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_proj_out.as_f32_ptr(),
                        plan.scratch.d_attn_out.as_f32_ptr(),
                        gl.wo.buf.as_ptr(),
                        gl.wo.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        h as i32,
                        q_dim as i32,
                    );
                }
                ffi::muse_cuda_rmsnorm_add(
                    plan.scratch.d_x.as_f32_ptr(),
                    plan.scratch.d_proj_out.as_f32_ptr(),
                    gl.post_attn_ln.as_f32_ptr(),
                    seq_len as i32,
                    h as i32,
                    cfg.post_norm_eps,
                    norm_mode,
                );
                let mg_q8 = is_q8_1_quantized(gl.w_mg.dtype, h);
                let mu_q8 = is_q8_1_quantized(gl.w_mu.dtype, h);
                if mg_q8 || mu_q8 {
                    let f32_dst = if !(mg_q8 && mu_q8) {
                        plan.scratch.d_norm_x.as_f32_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    ffi::muse_cuda_rmsnorm_q8_1_rows(
                        f32_dst,
                        plan.scratch.d_q8_act.as_ptr(),
                        plan.scratch.d_x.as_f32_ptr(),
                        gl.pre_ffn_ln.as_f32_ptr(),
                        seq_len as i32,
                        h as i32,
                        cfg.rms_norm_eps,
                        norm_mode,
                    );
                } else {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        plan.scratch.d_x.as_f32_ptr(),
                        gl.pre_ffn_ln.as_f32_ptr(),
                        seq_len as i32,
                        h as i32,
                        cfg.rms_norm_eps,
                        norm_mode,
                        1.0,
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
                            seq_len as i32,
                            inter as i32,
                            h as i32,
                        );
                    } else {
                        ffi::muse_cuda_gemm(
                            dst,
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            seq_len as i32,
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
                        (seq_len * inter) as i32,
                    );
                    ffi::muse_cuda_gemm_q8_1(
                        plan.scratch.d_mlp_down.as_f32_ptr(),
                        plan.scratch.d_q8_act.as_ptr(),
                        gl.w_md.buf.as_ptr(),
                        gl.w_md.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        h as i32,
                        inter as i32,
                    );
                } else {
                    ffi::muse_cuda_swiglu(
                        plan.scratch.d_mlp_gate.as_f32_ptr(),
                        plan.scratch.d_mlp_up.as_f32_ptr(),
                        (seq_len * inter) as i32,
                    );
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_mlp_down.as_f32_ptr(),
                        plan.scratch.d_mlp_gate.as_f32_ptr(),
                        gl.w_md.buf.as_ptr(),
                        gl.w_md.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        h as i32,
                        inter as i32,
                    );
                }
                ffi::muse_cuda_rmsnorm_add(
                    plan.scratch.d_x.as_f32_ptr(),
                    plan.scratch.d_mlp_down.as_f32_ptr(),
                    gl.post_ffn_ln.as_f32_ptr(),
                    seq_len as i32,
                    h as i32,
                    cfg.post_norm_eps,
                    norm_mode,
                );
            }

            // Stage tapped hidden states via async D2D (zero mid-pass host sync!).
            if let Some((layer_ids, _)) = tap.as_ref() {
                for (slot, &tid) in layer_ids.iter().enumerate() {
                    if tid == l {
                        let bytes = seq_len * h * std::mem::size_of::<f32>();
                        let rc = unsafe {
                            ffi::muse_cuda_d2d(
                                plan.scratch.d_tap.as_f32_ptr().add(slot * seq_len * h)
                                    as *mut std::ffi::c_void,
                                plan.scratch.d_x.as_ptr(),
                                bytes,
                            )
                        };
                        if rc != 0 {
                            return Err(Error::Cuda("cudaMemcpyAsync D2D (tap) failed".into()));
                        }
                    }
                }
            }
        }

        // Single D2H copy for all staged hidden-state taps (only if any layer was tapped on GPU).
        if let Some((layer_ids, ref mut tap_out)) = tap {
            if !layer_ids.is_empty() {
                let mut tmp = vec![0.0f32; layer_ids.len() * seq_len * h];
                plan.scratch.d_tap.copy_f32_to_host(&mut tmp)?;
                let stride = layer_ids.len() * h;
                for (slot, &tid) in layer_ids.iter().enumerate() {
                    if tid < n_gpu {
                        let slot_base = slot * seq_len * h;
                        for tok in 0..seq_len {
                            let dst = tok * stride + slot * h;
                            let src = slot_base + tok * h;
                            tap_out[dst..dst + h].copy_from_slice(&tmp[src..src + h]);
                        }
                    }
                }
            }
        }

        if full_gpu_lm {
            let final_norm = plan.final_norm.as_ref().unwrap();
            let lm_head = plan.lm_head.as_ref().unwrap();
            if all_logits {
                let total_logits = seq_len * cfg.vocab_size;
                unsafe {
                    if is_q8_1_quantized(lm_head.dtype, h) {
                        ffi::muse_cuda_rmsnorm_q8_1_rows(
                            std::ptr::null_mut(),
                            plan.scratch.d_q8_act.as_ptr(),
                            plan.scratch.d_x.as_f32_ptr(),
                            final_norm.as_f32_ptr(),
                            seq_len as i32,
                            h as i32,
                            cfg.rms_norm_eps,
                            1,
                        );
                        ffi::muse_cuda_gemm_q8_1(
                            plan.scratch.d_logits.as_f32_ptr(),
                            plan.scratch.d_q8_act.as_ptr(),
                            lm_head.buf.as_ptr(),
                            lm_head.dtype as u32,
                            std::ptr::null(),
                            seq_len as i32,
                            cfg.vocab_size as i32,
                            h as i32,
                        );
                    } else {
                        ffi::muse_cuda_rmsnorm(
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            plan.scratch.d_x.as_f32_ptr(),
                            final_norm.as_f32_ptr(),
                            seq_len as i32,
                            h as i32,
                            cfg.rms_norm_eps,
                            1,
                            1.0,
                        );
                        ffi::muse_cuda_gemm(
                            plan.scratch.d_logits.as_f32_ptr(),
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            lm_head.buf.as_ptr(),
                            lm_head.dtype as u32,
                            std::ptr::null(),
                            seq_len as i32,
                            cfg.vocab_size as i32,
                            h as i32,
                        );
                    }
                    ffi::muse_cuda_logit_softcap(
                        plan.scratch.d_logits.as_f32_ptr(),
                        total_logits as i32,
                        cfg.output_multiplier,
                        cfg.final_logit_softcapping,
                    );
                }
                if let Some(argmax_out) = out_argmax {
                    unsafe {
                        ffi::muse_cuda_argmax(
                            plan.scratch.d_argmax.as_ptr() as *mut u32,
                            plan.scratch.d_logits.as_f32_ptr(),
                            seq_len as i32,
                            cfg.vocab_size as i32,
                        );
                    }
                    let argmax_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            argmax_out.as_mut_ptr() as *mut u8,
                            seq_len * std::mem::size_of::<u32>(),
                        )
                    };
                    plan.scratch.d_argmax.copy_to_host(argmax_bytes)?;
                } else {
                    plan.scratch
                        .d_logits
                        .copy_f32_to_host(&mut out_logits[..total_logits])?;
                }
                return Ok(GpuForwardOutcome::Complete);
            }
            unsafe {
                let last_x = plan.scratch.d_x.as_f32_ptr().add((seq_len - 1) * h);
                if is_q8_1_quantized(lm_head.dtype, h) {
                    ffi::muse_cuda_rmsnorm_q8_1(
                        std::ptr::null_mut(),
                        plan.scratch.d_q8_act.as_ptr(),
                        last_x,
                        final_norm.as_f32_ptr(),
                        h as i32,
                        cfg.rms_norm_eps,
                        1,
                    );
                    ffi::muse_cuda_gemv_q8_1(
                        plan.scratch.d_logits.as_f32_ptr(),
                        plan.scratch.d_q8_act.as_ptr(),
                        lm_head.buf.as_ptr(),
                        lm_head.dtype as u32,
                        cfg.vocab_size as i32,
                        h as i32,
                    );
                } else {
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        last_x,
                        final_norm.as_f32_ptr(),
                        1,
                        h as i32,
                        cfg.rms_norm_eps,
                        1,
                        1.0,
                    );
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_logits.as_f32_ptr(),
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        lm_head.buf.as_ptr(),
                        lm_head.dtype as u32,
                        std::ptr::null(),
                        1,
                        cfg.vocab_size as i32,
                        h as i32,
                    );
                }
                ffi::muse_cuda_logit_softcap(
                    plan.scratch.d_logits.as_f32_ptr(),
                    cfg.vocab_size as i32,
                    cfg.output_multiplier,
                    cfg.final_logit_softcapping,
                );
            }
            plan.scratch
                .d_logits
                .copy_f32_to_host(&mut out_logits[..cfg.vocab_size])?;
            return Ok(GpuForwardOutcome::Complete);
        }

        plan.scratch
            .d_x
            .copy_f32_to_host(&mut host_x[..seq_len * h])?;
        Ok(GpuForwardOutcome::ContinueOnCpuFromLayer(n_gpu))
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decoder(
        &self,
        _cfg: &TextConfig,
        _gpu_kv: &mut GpuKvCache,
        _host_x: &mut [f32],
        _seq_len: usize,
        _start_pos: usize,
        _out_logits: &mut [f32],
    ) -> Result<GpuForwardOutcome> {
        Ok(GpuForwardOutcome::ContinueOnCpuFromLayer(0))
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decoder_ext(
        &self,
        _cfg: &TextConfig,
        _gpu_kv: &mut GpuKvCache,
        _host_x: &mut [f32],
        _seq_len: usize,
        _start_pos: usize,
        _out_logits: &mut [f32],
        _all_logits: bool,
        _tap: Option<(&[usize], &mut [f32])>,
        _out_argmax: Option<&mut [u32]>,
    ) -> Result<GpuForwardOutcome> {
        Ok(GpuForwardOutcome::ContinueOnCpuFromLayer(0))
    }

}

/// Enqueue the entire fused `seq_len == 1` decode step (12 kernels/layer + final LM head).
/// All position-dependent ops read `*d_pos` so the sequence is 100% CUDA Graph capturable.
#[cfg(feature = "cuda")]
fn enqueue_decode_step(
    cfg: &TextConfig,
    plan: &GpuDecoderPlan,
    gpu_kv: &GpuKvCache,
    full_gpu_lm: bool,
) -> Result<()> {
    let h = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let norm_mode = if cfg.norms_precentered { 1 } else { 2 };
    let interleaved = if cfg.rope_interleaved { 1 } else { 0 };
    let d_pos = plan.scratch.d_pos.as_ptr() as *const i32;

    for (l, gl) in plan.layers.iter().enumerate() {
        let kv_l = &gpu_kv.layers[l];
        let is_sliding = if kv_l.is_sliding { 1 } else { 0 };
        let q_q8 = is_q8_1_quantized(gl.wq.dtype, h);
        let k_q8 = is_q8_1_quantized(gl.wk.dtype, h);
        let v_q8 = is_q8_1_quantized(gl.wv.dtype, h);
        let g_q8 = is_q8_1_quantized(gl.wg.dtype, h);
        let any_attn_q8 = q_q8 || k_q8 || v_q8 || g_q8;
        let any_attn_f32 = !(q_q8 && k_q8 && v_q8 && g_q8);
        let fused_qkvg = q_q8
            && gl.wq.dtype == gl.wk.dtype
            && gl.wq.dtype == gl.wv.dtype
            && gl.wq.dtype == gl.wg.dtype;

        unsafe {
            // 1. Pre-attention RMSNorm (+ fused BlockQ8_1 quantization)
            if any_attn_q8 {
                let out_f32 = if any_attn_f32 {
                    plan.scratch.d_norm_x.as_f32_ptr()
                } else {
                    std::ptr::null_mut()
                };
                ffi::muse_cuda_rmsnorm_q8_1(
                    out_f32,
                    plan.scratch.d_q8_act.as_ptr(),
                    plan.scratch.d_x.as_f32_ptr(),
                    gl.input_ln.as_f32_ptr(),
                    h as i32,
                    cfg.rms_norm_eps,
                    norm_mode,
                );
            } else {
                ffi::muse_cuda_rmsnorm(
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    plan.scratch.d_x.as_f32_ptr(),
                    gl.input_ln.as_f32_ptr(),
                    1,
                    h as i32,
                    cfg.rms_norm_eps,
                    norm_mode,
                    1.0,
                );
            }

            // 2. Q, K, V, Gate projections (1 fused launch when all 4 share quantized dtype)
            if fused_qkvg {
                ffi::muse_cuda_gemv_qkvg_q8_1(
                    plan.scratch.d_q.as_f32_ptr(),
                    plan.scratch.d_k.as_f32_ptr(),
                    plan.scratch.d_v.as_f32_ptr(),
                    plan.scratch.d_attn_gate.as_f32_ptr(),
                    plan.scratch.d_q8_act.as_ptr(),
                    gl.wq.buf.as_ptr(),
                    gl.wk.buf.as_ptr(),
                    gl.wv.buf.as_ptr(),
                    gl.wg.buf.as_ptr(),
                    gl.wq.dtype as u32,
                    q_dim as i32,
                    kv_dim as i32,
                    h as i32,
                );
            } else {
                for (out_buf, w, n_out, use_q8) in [
                    (&plan.scratch.d_q, &gl.wq, q_dim, q_q8),
                    (&plan.scratch.d_k, &gl.wk, kv_dim, k_q8),
                    (&plan.scratch.d_v, &gl.wv, kv_dim, v_q8),
                    (&plan.scratch.d_attn_gate, &gl.wg, q_dim, g_q8),
                ] {
                    if use_q8 {
                        ffi::muse_cuda_gemv_q8_1(
                            out_buf.as_f32_ptr(),
                            plan.scratch.d_q8_act.as_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            n_out as i32,
                            h as i32,
                        );
                    } else {
                        ffi::muse_cuda_gemm(
                            out_buf.as_f32_ptr(),
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            1,
                            n_out as i32,
                            h as i32,
                        );
                    }
                }
            }

            // 3+4+5. Fused QK-Norm + FP32 RoPE + KV-cache store (5 kernels -> 1 launch)
            let wqn_ptr = gl
                .q_norm
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_f32_ptr() as *const f32);
            let wkn_ptr = gl
                .k_norm
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_f32_ptr() as *const f32);
            ffi::muse_cuda_qknorm_rope_kvstore_decode(
                plan.scratch.d_q.as_f32_ptr(),
                plan.scratch.d_k.as_f32_ptr(),
                plan.scratch.d_v.as_f32_ptr(),
                wqn_ptr,
                wkn_ptr,
                kv_l.k.as_f32_ptr(),
                kv_l.v.as_f32_ptr(),
                cfg.num_attention_heads as i32,
                cfg.num_key_value_heads as i32,
                cfg.head_dim as i32,
                cfg.rms_norm_eps,
                cfg.qk_scale_factor,
                d_pos,
                cfg.layer_rope_theta[l],
                interleaved,
                kv_l.capacity as i32,
                is_sliding,
            );

            // 6. Causal GQA decode reading `*d_pos`
            ffi::muse_cuda_gqa_decode_dpos(
                plan.scratch.d_attn_out.as_f32_ptr(),
                plan.scratch.d_q.as_f32_ptr(),
                kv_l.k.as_f32_ptr(),
                kv_l.v.as_f32_ptr(),
                cfg.num_attention_heads as i32,
                cfg.num_key_value_heads as i32,
                cfg.head_dim as i32,
                d_pos,
                kv_l.capacity as i32,
                cfg.sliding_window as i32,
                is_sliding,
                attn_scale,
            );

            // 7+8. Sigmoid output gate (+ fused Q8_1) & Output projection
            if is_q8_1_quantized(gl.wo.dtype, q_dim) {
                ffi::muse_cuda_sigmoid_gate_q8_1(
                    std::ptr::null_mut(),
                    plan.scratch.d_q8_act.as_ptr(),
                    plan.scratch.d_attn_out.as_f32_ptr(),
                    plan.scratch.d_attn_gate.as_f32_ptr(),
                    q_dim as i32,
                );
                ffi::muse_cuda_gemv_q8_1(
                    plan.scratch.d_proj_out.as_f32_ptr(),
                    plan.scratch.d_q8_act.as_ptr(),
                    gl.wo.buf.as_ptr(),
                    gl.wo.dtype as u32,
                    h as i32,
                    q_dim as i32,
                );
            } else {
                ffi::muse_cuda_sigmoid_gate(
                    plan.scratch.d_attn_out.as_f32_ptr(),
                    plan.scratch.d_attn_gate.as_f32_ptr(),
                    q_dim as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_proj_out.as_f32_ptr(),
                    plan.scratch.d_attn_out.as_f32_ptr(),
                    gl.wo.buf.as_ptr(),
                    gl.wo.dtype as u32,
                    std::ptr::null(),
                    1,
                    h as i32,
                    q_dim as i32,
                );
            }

            // 9. Fused Post-attention RMSNorm + residual add
            ffi::muse_cuda_rmsnorm_add(
                plan.scratch.d_x.as_f32_ptr(),
                plan.scratch.d_proj_out.as_f32_ptr(),
                gl.post_attn_ln.as_f32_ptr(),
                1,
                h as i32,
                cfg.post_norm_eps,
                norm_mode,
            );

            // 10+11a. Pre-FFN RMSNorm (+ fused Q8_1) & MLP Gate + Up projections
            let mg_q8 = is_q8_1_quantized(gl.w_mg.dtype, h);
            let mu_q8 = is_q8_1_quantized(gl.w_mu.dtype, h);
            if mg_q8 || mu_q8 {
                let out_f32 = if mg_q8 && mu_q8 {
                    std::ptr::null_mut()
                } else {
                    plan.scratch.d_norm_x.as_f32_ptr()
                };
                ffi::muse_cuda_rmsnorm_q8_1(
                    out_f32,
                    plan.scratch.d_q8_act.as_ptr(),
                    plan.scratch.d_x.as_f32_ptr(),
                    gl.pre_ffn_ln.as_f32_ptr(),
                    h as i32,
                    cfg.rms_norm_eps,
                    norm_mode,
                );
            } else {
                ffi::muse_cuda_rmsnorm(
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    plan.scratch.d_x.as_f32_ptr(),
                    gl.pre_ffn_ln.as_f32_ptr(),
                    1,
                    h as i32,
                    cfg.rms_norm_eps,
                    norm_mode,
                    1.0,
                );
            }

            if mg_q8 && gl.w_mg.dtype == gl.w_mu.dtype {
                ffi::muse_cuda_gemv_pair_q8_1(
                    plan.scratch.d_mlp_gate.as_f32_ptr(),
                    plan.scratch.d_mlp_up.as_f32_ptr(),
                    plan.scratch.d_q8_act.as_ptr(),
                    gl.w_mg.buf.as_ptr(),
                    gl.w_mu.buf.as_ptr(),
                    gl.w_mg.dtype as u32,
                    inter as i32,
                    inter as i32,
                    h as i32,
                );
            } else {
                for (out_buf, w, use_q8) in [
                    (&plan.scratch.d_mlp_gate, &gl.w_mg, mg_q8),
                    (&plan.scratch.d_mlp_up, &gl.w_mu, mu_q8),
                ] {
                    if use_q8 {
                        ffi::muse_cuda_gemv_q8_1(
                            out_buf.as_f32_ptr(),
                            plan.scratch.d_q8_act.as_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            inter as i32,
                            h as i32,
                        );
                    } else {
                        ffi::muse_cuda_gemm(
                            out_buf.as_f32_ptr(),
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            w.buf.as_ptr(),
                            w.dtype as u32,
                            std::ptr::null(),
                            1,
                            inter as i32,
                            h as i32,
                        );
                    }
                }
            }

            // 11b. SwiGLU (+ fused Q8_1) & MLP Down projection
            if is_q8_1_quantized(gl.w_md.dtype, inter) {
                ffi::muse_cuda_swiglu_q8_1(
                    std::ptr::null_mut(),
                    plan.scratch.d_q8_act.as_ptr(),
                    plan.scratch.d_mlp_gate.as_f32_ptr(),
                    plan.scratch.d_mlp_up.as_f32_ptr(),
                    inter as i32,
                );
                ffi::muse_cuda_gemv_q8_1(
                    plan.scratch.d_mlp_down.as_f32_ptr(),
                    plan.scratch.d_q8_act.as_ptr(),
                    gl.w_md.buf.as_ptr(),
                    gl.w_md.dtype as u32,
                    h as i32,
                    inter as i32,
                );
            } else {
                ffi::muse_cuda_swiglu(
                    plan.scratch.d_mlp_gate.as_f32_ptr(),
                    plan.scratch.d_mlp_up.as_f32_ptr(),
                    inter as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_mlp_down.as_f32_ptr(),
                    plan.scratch.d_mlp_gate.as_f32_ptr(),
                    gl.w_md.buf.as_ptr(),
                    gl.w_md.dtype as u32,
                    std::ptr::null(),
                    1,
                    h as i32,
                    inter as i32,
                );
            }

            // 12. Fused Post-FFN RMSNorm + residual add
            ffi::muse_cuda_rmsnorm_add(
                plan.scratch.d_x.as_f32_ptr(),
                plan.scratch.d_mlp_down.as_f32_ptr(),
                gl.post_ffn_ln.as_f32_ptr(),
                1,
                h as i32,
                cfg.post_norm_eps,
                norm_mode,
            );
        }
    }

    if full_gpu_lm {
        let final_norm = plan.final_norm.as_ref().unwrap();
        let lm_head = plan.lm_head.as_ref().unwrap();
        unsafe {
            if is_q8_1_quantized(lm_head.dtype, h) {
                ffi::muse_cuda_rmsnorm_q8_1(
                    std::ptr::null_mut(),
                    plan.scratch.d_q8_act.as_ptr(),
                    plan.scratch.d_x.as_f32_ptr(),
                    final_norm.as_f32_ptr(),
                    h as i32,
                    cfg.rms_norm_eps,
                    1,
                );
                ffi::muse_cuda_gemv_q8_1(
                    plan.scratch.d_logits.as_f32_ptr(),
                    plan.scratch.d_q8_act.as_ptr(),
                    lm_head.buf.as_ptr(),
                    lm_head.dtype as u32,
                    cfg.vocab_size as i32,
                    h as i32,
                );
            } else {
                ffi::muse_cuda_rmsnorm(
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    plan.scratch.d_x.as_f32_ptr(),
                    final_norm.as_f32_ptr(),
                    1,
                    h as i32,
                    cfg.rms_norm_eps,
                    1,
                    1.0,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_logits.as_f32_ptr(),
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    lm_head.buf.as_ptr(),
                    lm_head.dtype as u32,
                    std::ptr::null(),
                    1,
                    cfg.vocab_size as i32,
                    h as i32,
                );
            }
            ffi::muse_cuda_logit_softcap(
                plan.scratch.d_logits.as_f32_ptr(),
                cfg.vocab_size as i32,
                cfg.output_multiplier,
                cfg.final_logit_softcapping,
            );
        }
    }
    Ok(())
}
