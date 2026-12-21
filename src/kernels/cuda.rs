//! Safe Rust wrapper around the optional CUDA C++ kernel library (`--features cuda`).
//!
//! Supports both standalone GEMM calls (for vision tower / fallback) and a full
//! GPU-resident decoder pipeline with VRAM-budgeted layer pre-upload, persistent
//! GPU KV cache, and zero intermediate host transfers or synchronization barriers.

use crate::config::{TextConfig, TextLayerType};
use crate::error::{Error, Result};
use crate::tensor::{DType, TensorView};

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub fn muse_cuda_init(device_id: i32) -> i32;
        pub fn muse_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
        pub fn muse_cuda_malloc(bytes: usize) -> *mut c_void;
        pub fn muse_cuda_free(ptr: *mut c_void);
        pub fn muse_cuda_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_sync() -> i32;
        pub fn muse_cuda_gemm(
            d_out: *mut f32,
            d_x: *const f32,
            d_w: *const c_void,
            w_dtype: u32,
            d_bias: *const f32,
            m: i32,
            n: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_rmsnorm(
            d_out: *mut f32,
            d_x: *const f32,
            d_w: *const f32,
            rows: i32,
            dim: i32,
            eps: f32,
            mode: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_rmsnorm_add(
            d_residual: *mut f32,
            d_x: *const f32,
            d_w: *const f32,
            rows: i32,
            dim: i32,
            eps: f32,
            mode: i32,
        ) -> i32;
        pub fn muse_cuda_rope(
            d_vec: *mut f32,
            seq_len: i32,
            num_heads: i32,
            head_dim: i32,
            start_pos: i32,
            theta: f32,
            interleaved: i32,
        ) -> i32;
        pub fn muse_cuda_kv_store(
            d_k_cache: *mut f32,
            d_v_cache: *mut f32,
            d_k: *const f32,
            d_v: *const f32,
            seq_len: i32,
            kv_dim: i32,
            start_pos: i32,
            capacity: i32,
            is_sliding: i32,
        ) -> i32;
        pub fn muse_cuda_gqa_causal(
            d_out: *mut f32,
            d_q: *const f32,
            d_k: *const f32,
            d_v: *const f32,
            d_k_cache: *const f32,
            d_v_cache: *const f32,
            seq_len: i32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            start_pos: i32,
            capacity: i32,
            sliding_window: i32,
            is_sliding: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_swiglu(d_gate: *mut f32, d_up: *const f32, n: i32) -> i32;
        pub fn muse_cuda_sigmoid_gate(d_out: *mut f32, d_gate: *const f32, n: i32) -> i32;
        pub fn muse_cuda_logit_softcap(
            d_logits: *mut f32,
            n: i32,
            output_multiplier: f32,
            softcap: f32,
        ) -> i32;
    }
}

/// Safe RAII handle for a CUDA device buffer.
#[cfg(feature = "cuda")]
pub struct CudaBuf {
    ptr: *mut std::ffi::c_void,
    bytes: usize,
}

#[cfg(feature = "cuda")]
// SAFETY: CUDA device pointers are valid across threads in the same CUDA context.
unsafe impl Send for CudaBuf {}

#[cfg(feature = "cuda")]
impl CudaBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let cap = bytes.max(1);
        let ptr = unsafe { ffi::muse_cuda_malloc(cap) };
        if ptr.is_null() {
            return Err(Error::Cuda(format!("cudaMalloc({cap}) failed")));
        }
        Ok(Self { ptr, bytes: cap })
    }

    pub fn from_bytes(src: &[u8]) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.copy_from_host(src)?;
        Ok(buf)
    }

    pub fn from_f32(src: &[f32]) -> Result<Self> {
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        Self::from_bytes(bytes)
    }

    pub fn ensure(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            *self = Self::alloc(bytes)?;
        }
        Ok(())
    }

    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<()> {
        if src.len() > self.bytes {
            return Err(Error::Cuda("H2D copy exceeds device buffer size".into()));
        }
        let rc = unsafe { ffi::muse_cuda_h2d(self.ptr, src.as_ptr() as *const _, src.len()) };
        if rc != 0 {
            return Err(Error::Cuda("cudaMemcpy H2D failed".into()));
        }
        Ok(())
    }

    pub fn copy_f32_from_host(&mut self, src: &[f32]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        self.copy_from_host(bytes)
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.bytes {
            return Err(Error::Cuda("D2H copy exceeds device buffer size".into()));
        }
        let rc = unsafe { ffi::muse_cuda_d2h(dst.as_mut_ptr() as *mut _, self.ptr, dst.len()) };
        if rc != 0 {
            return Err(Error::Cuda("cudaMemcpy D2H failed".into()));
        }
        Ok(())
    }

    pub fn copy_f32_to_host(&self, dst: &mut [f32]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(dst),
            )
        };
        self.copy_to_host(bytes)
    }

    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    pub fn as_f32_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::muse_cuda_free(self.ptr) };
        }
    }
}

/// GPU-resident weight matrix with its quantized/dense `DType`.
#[cfg(feature = "cuda")]
struct GpuWeight {
    buf: CudaBuf,
    dtype: DType,
}

#[cfg(feature = "cuda")]
impl GpuWeight {
    fn upload(view: &TensorView<'_>) -> Result<Self> {
        Ok(Self {
            buf: CudaBuf::from_bytes(view.data)?,
            dtype: view.dtype,
        })
    }
}

/// GPU-resident weights and norms for a single Muse-Glimmer decoder layer.
#[cfg(feature = "cuda")]
struct GpuDecoderLayer {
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

/// Persistent GPU scratch buffers for zero-allocation GPU-resident decoder passes.
#[cfg(feature = "cuda")]
struct GpuDecoderScratch {
    d_x: CudaBuf,
    d_norm_x: CudaBuf,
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
}

#[cfg(feature = "cuda")]
impl GpuDecoderScratch {
    fn new() -> Result<Self> {
        Ok(Self {
            d_x: CudaBuf::alloc(4)?,
            d_norm_x: CudaBuf::alloc(4)?,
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
        })
    }

    fn ensure(&mut self, cfg: &TextConfig, seq_len: usize) -> Result<()> {
        let f32_b = std::mem::size_of::<f32>();
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        self.d_x.ensure(seq_len * h * f32_b)?;
        self.d_norm_x.ensure(seq_len * h * f32_b)?;
        self.d_q.ensure(seq_len * q_dim * f32_b)?;
        self.d_k.ensure(seq_len * kv_dim * f32_b)?;
        self.d_v.ensure(seq_len * kv_dim * f32_b)?;
        self.d_attn_gate.ensure(seq_len * q_dim * f32_b)?;
        self.d_attn_out.ensure(seq_len * q_dim * f32_b)?;
        self.d_proj_out.ensure(seq_len * h * f32_b)?;
        self.d_mlp_gate.ensure(seq_len * inter * f32_b)?;
        self.d_mlp_up.ensure(seq_len * inter * f32_b)?;
        self.d_mlp_down.ensure(seq_len * h * f32_b)?;
        self.d_logits.ensure(cfg.vocab_size * f32_b)?;
        Ok(())
    }
}

/// GPU-resident hybrid KV cache (per-session) mirroring `KvCache` layout in VRAM.
#[cfg(feature = "cuda")]
struct GpuLayerKv {
    is_sliding: bool,
    capacity: usize,
    kv_dim: usize,
    k: CudaBuf,
    v: CudaBuf,
}

#[cfg(feature = "cuda")]
impl GpuLayerKv {
    fn new(is_sliding: bool, cap: usize, kv_dim: usize) -> Result<Self> {
        let bytes = cap * kv_dim * std::mem::size_of::<f32>();
        Ok(Self {
            is_sliding,
            capacity: cap,
            kv_dim,
            k: CudaBuf::alloc(bytes)?,
            v: CudaBuf::alloc(bytes)?,
        })
    }

    fn ensure_pos(&mut self, needed_len: usize, copy_prefix: usize) -> Result<()> {
        if self.is_sliding || needed_len <= self.capacity {
            return Ok(());
        }
        let new_cap = needed_len.next_power_of_two().max(self.capacity * 2);
        let new_bytes = new_cap * self.kv_dim * std::mem::size_of::<f32>();
        let new_k = CudaBuf::alloc(new_bytes)?;
        let new_v = CudaBuf::alloc(new_bytes)?;
        let copy_bytes = copy_prefix.min(self.capacity) * self.kv_dim * std::mem::size_of::<f32>();
        if copy_bytes > 0 {
            let rc1 = unsafe { ffi::muse_cuda_d2d(new_k.as_ptr(), self.k.as_ptr(), copy_bytes) };
            let rc2 = unsafe { ffi::muse_cuda_d2d(new_v.as_ptr(), self.v.as_ptr(), copy_bytes) };
            if rc1 != 0 || rc2 != 0 {
                return Err(Error::Cuda("cudaMemcpy D2D growing GPU KV cache failed".into()));
            }
        }
        self.k = new_k;
        self.v = new_v;
        self.capacity = new_cap;
        Ok(())
    }
}

/// Per-session GPU KV cache handle (opaque on non-CUDA builds).
pub struct GpuKvCache {
    #[cfg(feature = "cuda")]
    layers: Vec<GpuLayerKv>,
}

impl GpuKvCache {
    /// Allocate a GPU KV cache for `n_gpu_layers` layers.
    #[cfg(feature = "cuda")]
    pub fn new(cfg: &TextConfig, n_gpu_layers: usize, initial_full_cap: usize) -> Result<Self> {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let full_cap = initial_full_cap
            .max(64)
            .min(cfg.max_position_embeddings.max(64));
        let mut layers = Vec::with_capacity(n_gpu_layers);
        for &lt in cfg.layer_types.iter().take(n_gpu_layers) {
            match lt {
                TextLayerType::SlidingAttention => {
                    layers.push(GpuLayerKv::new(true, cfg.sliding_window.max(1), kv_dim)?);
                }
                TextLayerType::FullAttention => {
                    layers.push(GpuLayerKv::new(false, full_cap, kv_dim)?);
                }
            }
        }
        Ok(Self { layers })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn new(_cfg: &TextConfig, _n_gpu_layers: usize, _initial_full_cap: usize) -> Result<Self> {
        let _ = TextLayerType::FullAttention;
        Ok(Self {})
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
struct GpuDecoderPlan {
    layers: Vec<GpuDecoderLayer>,
    final_norm: Option<CudaBuf>,
    lm_head: Option<GpuWeight>,
    scratch: GpuDecoderScratch,
    total_layers: usize,
}

#[cfg(feature = "cuda")]
struct CudaState {
    weights: HashMap<(usize, usize), CudaBuf>,
    d_x: CudaBuf,
    d_out: CudaBuf,
    d_bias: CudaBuf,
    decoder: Option<GpuDecoderPlan>,
}

/// CUDA GPU compute context with VRAM-resident decoder execution & weight caching.
pub struct CudaBackend {
    pub device_id: usize,
    #[cfg(feature = "cuda")]
    state: Mutex<CudaState>,
}

impl CudaBackend {
    #[cfg(feature = "cuda")]
    pub fn new(device_id: usize) -> Result<Self> {
        let rc = unsafe { ffi::muse_cuda_init(device_id as i32) };
        if rc != 0 {
            return Err(Error::Cuda(format!("cudaSetDevice({device_id}) failed")));
        }
        let state = CudaState {
            weights: HashMap::new(),
            d_x: CudaBuf::alloc(4 * 1024 * 1024)?,
            d_out: CudaBuf::alloc(4 * 1024 * 1024)?,
            d_bias: CudaBuf::alloc(64 * 1024)?,
            decoder: None,
        };
        Ok(Self {
            device_id,
            state: Mutex::new(state),
        })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn new(_device_id: usize) -> Result<Self> {
        Err(Error::Cuda(
            "CUDA support is not compiled in; rebuild with `cargo build --release --features cuda`"
                .into(),
        ))
    }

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

        // Reserve headroom for KV cache, activation scratch, and CUDA runtime overhead.
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let est_kv = cfg.num_hidden_layers * cfg.sliding_window.min(2048) * kv_dim * 8;
        let est_scratch = (cfg.hidden_size * 4
            + cfg.num_attention_heads * cfg.head_dim * 3
            + cfg.intermediate_size * 2
            + cfg.vocab_size)
            * 4
            * 4; // room for moderate prefill batch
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

        // Upload final_norm + lm_head only when all decoder layers fit in VRAM.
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
    /// asynchronously on GPU with a single H2D input copy and a single D2H output copy.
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
        let mut st = self.state.lock().expect("CUDA state mutex poisoned");
        let plan = match st.decoder.as_mut() {
            Some(p) if !p.layers.is_empty() => p,
            _ => return Ok(GpuForwardOutcome::ContinueOnCpuFromLayer(0)),
        };

        let n_gpu = plan.layers.len();
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let norm_mode = if cfg.norms_precentered { 1 } else { 2 };
        let interleaved = if cfg.rope_interleaved { 1 } else { 0 };

        plan.scratch.ensure(cfg, seq_len)?;

        // Single H2D transfer for input hidden states `[seq_len, h]`.
        plan.scratch.d_x.copy_f32_from_host(&host_x[..seq_len * h])?;

        let check = |rc: i32, name: &str| -> Result<()> {
            if rc != 0 {
                Err(Error::Cuda(format!("{name} failed")))
            } else {
                Ok(())
            }
        };

        for (l, gl) in plan.layers.iter().enumerate() {
            let kv_l = &mut gpu_kv.layers[l];
            kv_l.ensure_pos(start_pos + seq_len, start_pos)?;
            let is_sliding = if kv_l.is_sliding { 1 } else { 0 };

            unsafe {
                // 1. Pre-attention RMSNorm
                check(
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        plan.scratch.d_x.as_f32_ptr(),
                        gl.input_ln.as_f32_ptr(),
                        seq_len as i32,
                        h as i32,
                        cfg.rms_norm_eps,
                        norm_mode,
                        1.0,
                    ),
                    "muse_cuda_rmsnorm(input_ln)",
                )?;

                // 2. Q, K, V, Gate projections
                check(
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_q.as_f32_ptr(),
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        gl.wq.buf.as_ptr(),
                        gl.wq.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        q_dim as i32,
                        h as i32,
                    ),
                    "muse_cuda_gemm(q_proj)",
                )?;
                check(
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_k.as_f32_ptr(),
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        gl.wk.buf.as_ptr(),
                        gl.wk.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        kv_dim as i32,
                        h as i32,
                    ),
                    "muse_cuda_gemm(k_proj)",
                )?;
                check(
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_v.as_f32_ptr(),
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        gl.wv.buf.as_ptr(),
                        gl.wv.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        kv_dim as i32,
                        h as i32,
                    ),
                    "muse_cuda_gemm(v_proj)",
                )?;
                check(
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_attn_gate.as_f32_ptr(),
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        gl.wg.buf.as_ptr(),
                        gl.wg.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        q_dim as i32,
                        h as i32,
                    ),
                    "muse_cuda_gemm(attn_gate)",
                )?;

                // 3. QK-Norm
                if let Some(ref wqn) = gl.q_norm {
                    check(
                        ffi::muse_cuda_rmsnorm(
                            plan.scratch.d_q.as_f32_ptr(),
                            plan.scratch.d_q.as_f32_ptr(),
                            wqn.as_f32_ptr(),
                            (seq_len * cfg.num_attention_heads) as i32,
                            cfg.head_dim as i32,
                            cfg.rms_norm_eps,
                            1,
                            1.0,
                        ),
                        "muse_cuda_rmsnorm(q_norm)",
                    )?;
                } else {
                    check(
                        ffi::muse_cuda_rmsnorm(
                            plan.scratch.d_q.as_f32_ptr(),
                            plan.scratch.d_q.as_f32_ptr(),
                            std::ptr::null(),
                            (seq_len * cfg.num_attention_heads) as i32,
                            cfg.head_dim as i32,
                            cfg.rms_norm_eps,
                            0,
                            cfg.qk_scale_factor,
                        ),
                        "muse_cuda_rmsnorm(q_noscale)",
                    )?;
                }

                if let Some(ref wkn) = gl.k_norm {
                    check(
                        ffi::muse_cuda_rmsnorm(
                            plan.scratch.d_k.as_f32_ptr(),
                            plan.scratch.d_k.as_f32_ptr(),
                            wkn.as_f32_ptr(),
                            (seq_len * cfg.num_key_value_heads) as i32,
                            cfg.head_dim as i32,
                            cfg.rms_norm_eps,
                            1,
                            1.0,
                        ),
                        "muse_cuda_rmsnorm(k_norm)",
                    )?;
                } else {
                    check(
                        ffi::muse_cuda_rmsnorm(
                            plan.scratch.d_k.as_f32_ptr(),
                            plan.scratch.d_k.as_f32_ptr(),
                            std::ptr::null(),
                            (seq_len * cfg.num_key_value_heads) as i32,
                            cfg.head_dim as i32,
                            cfg.rms_norm_eps,
                            0,
                            1.0,
                        ),
                        "muse_cuda_rmsnorm(k_noscale)",
                    )?;
                }

                // 4. Optional RoPE
                let theta = cfg.layer_rope_theta[l];
                if theta > 0.0 {
                    check(
                        ffi::muse_cuda_rope(
                            plan.scratch.d_q.as_f32_ptr(),
                            seq_len as i32,
                            cfg.num_attention_heads as i32,
                            cfg.head_dim as i32,
                            start_pos as i32,
                            theta,
                            interleaved,
                        ),
                        "muse_cuda_rope(q)",
                    )?;
                    check(
                        ffi::muse_cuda_rope(
                            plan.scratch.d_k.as_f32_ptr(),
                            seq_len as i32,
                            cfg.num_key_value_heads as i32,
                            cfg.head_dim as i32,
                            start_pos as i32,
                            theta,
                            interleaved,
                        ),
                        "muse_cuda_rope(k)",
                    )?;
                }

                // 5. Causal GQA attention (reads `< start_pos` from cache, `>= start_pos` from d_k/d_v)
                check(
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
                    ),
                    "muse_cuda_gqa_causal",
                )?;

                // 6. Store new K/V batch into GPU KV cache
                check(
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
                    ),
                    "muse_cuda_kv_store",
                )?;

                // 7. Sigmoid output gate
                check(
                    ffi::muse_cuda_sigmoid_gate(
                        plan.scratch.d_attn_out.as_f32_ptr(),
                        plan.scratch.d_attn_gate.as_f32_ptr(),
                        (seq_len * q_dim) as i32,
                    ),
                    "muse_cuda_sigmoid_gate",
                )?;

                // 8. Output projection
                check(
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_proj_out.as_f32_ptr(),
                        plan.scratch.d_attn_out.as_f32_ptr(),
                        gl.wo.buf.as_ptr(),
                        gl.wo.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        h as i32,
                        q_dim as i32,
                    ),
                    "muse_cuda_gemm(o_proj)",
                )?;

                // 9. Fused Post-attention RMSNorm + residual add
                check(
                    ffi::muse_cuda_rmsnorm_add(
                        plan.scratch.d_x.as_f32_ptr(),
                        plan.scratch.d_proj_out.as_f32_ptr(),
                        gl.post_attn_ln.as_f32_ptr(),
                        seq_len as i32,
                        h as i32,
                        cfg.post_norm_eps,
                        norm_mode,
                    ),
                    "muse_cuda_rmsnorm_add(post_attn)",
                )?;

                // 10. Pre-FFN RMSNorm
                check(
                    ffi::muse_cuda_rmsnorm(
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        plan.scratch.d_x.as_f32_ptr(),
                        gl.pre_ffn_ln.as_f32_ptr(),
                        seq_len as i32,
                        h as i32,
                        cfg.rms_norm_eps,
                        norm_mode,
                        1.0,
                    ),
                    "muse_cuda_rmsnorm(pre_ffn)",
                )?;

                // 11. SwiGLU MLP
                check(
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_mlp_gate.as_f32_ptr(),
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        gl.w_mg.buf.as_ptr(),
                        gl.w_mg.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        inter as i32,
                        h as i32,
                    ),
                    "muse_cuda_gemm(mlp_gate)",
                )?;
                check(
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_mlp_up.as_f32_ptr(),
                        plan.scratch.d_norm_x.as_f32_ptr(),
                        gl.w_mu.buf.as_ptr(),
                        gl.w_mu.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        inter as i32,
                        h as i32,
                    ),
                    "muse_cuda_gemm(mlp_up)",
                )?;
                check(
                    ffi::muse_cuda_swiglu(
                        plan.scratch.d_mlp_gate.as_f32_ptr(),
                        plan.scratch.d_mlp_up.as_f32_ptr(),
                        (seq_len * inter) as i32,
                    ),
                    "muse_cuda_swiglu",
                )?;
                check(
                    ffi::muse_cuda_gemm(
                        plan.scratch.d_mlp_down.as_f32_ptr(),
                        plan.scratch.d_mlp_gate.as_f32_ptr(),
                        gl.w_md.buf.as_ptr(),
                        gl.w_md.dtype as u32,
                        std::ptr::null(),
                        seq_len as i32,
                        h as i32,
                        inter as i32,
                    ),
                    "muse_cuda_gemm(mlp_down)",
                )?;

                // 12. Fused Post-FFN RMSNorm + residual add
                check(
                    ffi::muse_cuda_rmsnorm_add(
                        plan.scratch.d_x.as_f32_ptr(),
                        plan.scratch.d_mlp_down.as_f32_ptr(),
                        gl.post_ffn_ln.as_f32_ptr(),
                        seq_len as i32,
                        h as i32,
                        cfg.post_norm_eps,
                        norm_mode,
                    ),
                    "muse_cuda_rmsnorm_add(post_ffn)",
                )?;
            }
        }

        // If all layers + LM head are GPU-resident, finish entirely on GPU and D2H logits once.
        if n_gpu == cfg.num_hidden_layers {
            if let (Some(ref final_norm), Some(ref lm_head)) = (&plan.final_norm, &plan.lm_head) {
                unsafe {
                    let last_x = plan.scratch.d_x.as_f32_ptr().add((seq_len - 1) * h);
                    check(
                        ffi::muse_cuda_rmsnorm(
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            last_x,
                            final_norm.as_f32_ptr(),
                            1,
                            h as i32,
                            cfg.rms_norm_eps,
                            1,
                            1.0,
                        ),
                        "muse_cuda_rmsnorm(final)",
                    )?;
                    check(
                        ffi::muse_cuda_gemm(
                            plan.scratch.d_logits.as_f32_ptr(),
                            plan.scratch.d_norm_x.as_f32_ptr(),
                            lm_head.buf.as_ptr(),
                            lm_head.dtype as u32,
                            std::ptr::null(),
                            1,
                            cfg.vocab_size as i32,
                            h as i32,
                        ),
                        "muse_cuda_gemm(lm_head)",
                    )?;
                    check(
                        ffi::muse_cuda_logit_softcap(
                            plan.scratch.d_logits.as_f32_ptr(),
                            cfg.vocab_size as i32,
                            cfg.output_multiplier,
                            cfg.final_logit_softcapping,
                        ),
                        "muse_cuda_logit_softcap",
                    )?;
                }
                // Single D2H copy (implicitly synchronizes the stream).
                plan.scratch
                    .d_logits
                    .copy_f32_to_host(&mut out_logits[..cfg.vocab_size])?;
                return Ok(GpuForwardOutcome::Complete);
            }
        }

        // Partial offload: copy hidden states back once and let CPU finish remaining layers/LM head.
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

    /// Execute standalone `out[m, n] = x[m, k] * W[n, k]^T + bias[n]` on CUDA (e.g., vision tower).
    /// Never wipes cached VRAM weights on OOM; streams transiently and syncs before freeing.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        out: &mut [f32],
        x: &[f32],
        w: &TensorView<'_>,
        bias: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let mut st = self.state.lock().expect("CUDA state mutex poisoned");

        let x_bytes_len = std::mem::size_of_val(x);
        let out_bytes_len = std::mem::size_of_val(out);
        st.d_x.ensure(x_bytes_len)?;
        st.d_out.ensure(out_bytes_len)?;

        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x_bytes_len) };
        st.d_x.copy_from_host(x_bytes)?;

        let d_bias_ptr = if let Some(b) = bias {
            let b_len = std::mem::size_of_val(b);
            st.d_bias.ensure(b_len)?;
            let b_bytes = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, b_len) };
            st.d_bias.copy_from_host(b_bytes)?;
            st.d_bias.as_ptr() as *const f32
        } else {
            std::ptr::null()
        };

        let key = (w.data.as_ptr() as usize, w.data.len());
        let mut temp_w: Option<CudaBuf> = None;
        let d_w_ptr = if let Some(buf) = st.weights.get(&key) {
            buf.as_ptr()
        } else {
            match CudaBuf::from_bytes(w.data) {
                Ok(buf) => {
                    let ptr = buf.as_ptr();
                    st.weights.insert(key, buf);
                    ptr
                }
                Err(_) => {
                    // VRAM tight: do not evict cached weights; attempt transient upload only.
                    let buf = CudaBuf::from_bytes(w.data)?;
                    let ptr = buf.as_ptr();
                    temp_w = Some(buf);
                    ptr
                }
            }
        };

        let rc = unsafe {
            ffi::muse_cuda_gemm(
                st.d_out.as_ptr() as *mut f32,
                st.d_x.as_ptr() as *const f32,
                d_w_ptr,
                w.dtype as u32,
                d_bias_ptr,
                m as i32,
                n as i32,
                k as i32,
            )
        };
        if rc != 0 {
            let _ = unsafe { ffi::muse_cuda_sync() };
            drop(temp_w);
            return Err(Error::Cuda("muse_cuda_gemm kernel launch failed".into()));
        }
        let sync_rc = unsafe { ffi::muse_cuda_sync() };
        drop(temp_w);
        if sync_rc != 0 {
            return Err(Error::Cuda("cudaDeviceSynchronize failed".into()));
        }

        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out_bytes_len) };
        st.d_out.copy_to_host(out_bytes)?;
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        _out: &mut [f32],
        _x: &[f32],
        _w: &TensorView<'_>,
        _bias: Option<&[f32]>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Result<()> {
        Err(Error::Cuda("CUDA feature not enabled".into()))
    }
}
