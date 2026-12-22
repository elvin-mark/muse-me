//! Safe Rust wrapper around the optional CUDA C++ kernel library (`--features cuda`).
//!
//! Features:
//! - Dedicated non-blocking CUDA stream & pinned host staging buffers (`cudaHostAlloc`)
//! - Device-side `BlockQ8_1` + `__shared__`-cached `__dp4a` 2-row-per-warp quantized decode GEMV
//! - Fused producer (`rmsnorm_q8_1`, `sigmoid_gate_q8_1`, `swiglu_q8_1`), multi-output
//!   (`Q+K+V+Gate`, `MLP gate+up`), and `QK-norm + FP32 RoPE + KV-store` kernels
//! - Per-session CUDA Graph capture & single-launch replay for decode (`seq_len == 1`)
//! - Automatic VRAM-budgeted layer pre-upload (`cudaMemGetInfo`) with clean CPU tail fallback

use crate::config::{DFlashConfig, TextConfig, TextLayerType};
use crate::error::{Error, Result};
use crate::tensor::{DType, TensorView};

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

#[cfg(feature = "cuda")]
const Q8_1_BLOCK_BYTES: usize = 40;

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub fn muse_cuda_init(device_id: i32) -> i32;
        pub fn muse_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
        pub fn muse_cuda_malloc(bytes: usize) -> *mut c_void;
        pub fn muse_cuda_free(ptr: *mut c_void);
        pub fn muse_cuda_host_alloc(bytes: usize) -> *mut c_void;
        pub fn muse_cuda_host_free(ptr: *mut c_void);
        pub fn muse_cuda_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_sync() -> i32;

        pub fn muse_cuda_graph_begin() -> i32;
        pub fn muse_cuda_graph_end() -> *mut c_void;
        pub fn muse_cuda_graph_launch(graph_exec: *mut c_void) -> i32;
        pub fn muse_cuda_graph_destroy(graph_exec: *mut c_void);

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
        pub fn muse_cuda_gemv_q8_1(
            d_out: *mut f32,
            d_x_q8: *const c_void,
            d_w: *const c_void,
            w_dtype: u32,
            n: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_gemv_pair_q8_1(
            d_out0: *mut f32,
            d_out1: *mut f32,
            d_x_q8: *const c_void,
            d_w0: *const c_void,
            d_w1: *const c_void,
            w_dtype: u32,
            n0: i32,
            n1: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_gemv_qkvg_q8_1(
            d_q: *mut f32,
            d_k: *mut f32,
            d_v: *mut f32,
            d_g: *mut f32,
            d_x_q8: *const c_void,
            d_wq: *const c_void,
            d_wk: *const c_void,
            d_wv: *const c_void,
            d_wg: *const c_void,
            w_dtype: u32,
            n_q: i32,
            n_kv: i32,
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
        pub fn muse_cuda_rmsnorm_q8_1(
            d_out_f32: *mut f32,
            d_out_q8: *mut c_void,
            d_x: *const f32,
            d_w: *const f32,
            dim: i32,
            eps: f32,
            mode: i32,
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
        pub fn muse_cuda_qknorm_rope_kvstore_decode(
            d_q: *mut f32,
            d_k: *mut f32,
            d_v: *const f32,
            d_wq_norm: *const f32,
            d_wk_norm: *const f32,
            d_k_cache: *mut f32,
            d_v_cache: *mut f32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            eps: f32,
            qk_scale: f32,
            d_pos: *const i32,
            theta: f32,
            interleaved: i32,
            capacity: i32,
            is_sliding: i32,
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
        pub fn muse_cuda_gqa_decode_dpos(
            d_out: *mut f32,
            d_q: *const f32,
            d_k_cache: *const f32,
            d_v_cache: *const f32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            d_pos: *const i32,
            capacity: i32,
            sliding_window: i32,
            is_sliding: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_swiglu(d_gate: *mut f32, d_up: *const f32, n: i32) -> i32;
        pub fn muse_cuda_swiglu_q8_1(
            d_out_f32: *mut f32,
            d_out_q8: *mut c_void,
            d_gate: *const f32,
            d_up: *const f32,
            n: i32,
        ) -> i32;
        pub fn muse_cuda_sigmoid_gate(d_out: *mut f32, d_gate: *const f32, n: i32) -> i32;
        pub fn muse_cuda_sigmoid_gate_q8_1(
            d_out_f32: *mut f32,
            d_out_q8: *mut c_void,
            d_in: *const f32,
            d_gate: *const f32,
            n: i32,
        ) -> i32;
        pub fn muse_cuda_logit_softcap(
            d_logits: *mut f32,
            n: i32,
            output_multiplier: f32,
            softcap: f32,
        ) -> i32;
        pub fn muse_cuda_vision_attention(
            d_out: *mut f32,
            d_q: *const f32,
            d_k: *const f32,
            d_v: *const f32,
            seg_start: i32,
            seg_len: i32,
            num_heads: i32,
            head_dim: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_vec_add(d_dst: *mut f32, d_src: *const f32, n: i32) -> i32;
        pub fn muse_cuda_gqa_dflash(
            d_out: *mut f32,
            d_q: *const f32,
            d_k_blk: *const f32,
            d_v_blk: *const f32,
            d_k_cache: *const f32,
            d_v_cache: *const f32,
            block_size: i32,
            ctx_len: i32,
            anchor_pos: i32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            capacity: i32,
            sliding_window: i32,
            is_sliding: i32,
            is_causal: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_dflash_grouped_conv(
            d_out: *mut f32,
            d_x: *const f32,
            d_base_kernel: *const f32,
            d_delta: *const f32,
            block_size: i32,
            hidden_size: i32,
            group_size: i32,
            kernel_size: i32,
            base_per_channel: i32,
            delta_offset: i32,
            delta_stride: i32,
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

    /// Grow buffer if needed; returns `true` when reallocated.
    pub fn ensure(&mut self, bytes: usize) -> Result<bool> {
        if bytes > self.bytes {
            *self = Self::alloc(bytes)?;
            return Ok(true);
        }
        Ok(false)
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

/// Safe RAII handle for page-locked (pinned) host staging memory.
#[cfg(feature = "cuda")]
struct PinnedBuf {
    ptr: *mut std::ffi::c_void,
    bytes: usize,
}

#[cfg(feature = "cuda")]
unsafe impl Send for PinnedBuf {}

#[cfg(feature = "cuda")]
impl PinnedBuf {
    fn alloc(bytes: usize) -> Result<Self> {
        let cap = bytes.max(4);
        let ptr = unsafe { ffi::muse_cuda_host_alloc(cap) };
        if ptr.is_null() {
            return Err(Error::Cuda(format!("cudaHostAlloc({cap}) failed")));
        }
        Ok(Self { ptr, bytes: cap })
    }

    fn ensure(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            *self = Self::alloc(bytes)?;
        }
        Ok(())
    }

    fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    fn as_f32_slice(&self, len: usize) -> &[f32] {
        debug_assert!(len * std::mem::size_of::<f32>() <= self.bytes);
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, len) }
    }

    fn as_f32_slice_mut(&mut self, len: usize) -> &mut [f32] {
        debug_assert!(len * std::mem::size_of::<f32>() <= self.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, len) }
    }
}

#[cfg(feature = "cuda")]
impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::muse_cuda_host_free(self.ptr) };
        }
    }
}

/// Safe RAII handle for an instantiated `cudaGraphExec_t`.
#[cfg(feature = "cuda")]
struct CudaGraphExec {
    ptr: *mut std::ffi::c_void,
}

#[cfg(feature = "cuda")]
unsafe impl Send for CudaGraphExec {}

#[cfg(feature = "cuda")]
impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::muse_cuda_graph_destroy(self.ptr) };
        }
    }
}

#[cfg(feature = "cuda")]
#[inline]
fn is_q8_1_quantized(dtype: DType, k: usize) -> bool {
    match dtype {
        DType::Q8_0 | DType::Q4_0 | DType::GgmlQ8_0 | DType::GgmlQ4_0 => k.is_multiple_of(32),
        DType::GgmlQ4K => k.is_multiple_of(256),
        DType::F32 | DType::F16 | DType::BF16 => false,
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

/// Persistent GPU scratch buffers & pinned host staging for zero-allocation decoder passes.
#[cfg(feature = "cuda")]
struct GpuDecoderScratch {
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
        let q8_bytes = max_q8_elems.div_ceil(32) * Q8_1_BLOCK_BYTES;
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
        if realloc {
            self.generation += 1;
        }
        self.h_x.ensure(seq_len * h * f32_b)?;
        self.h_logits.ensure(logits_elems * f32_b)?;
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

    /// Grow full-attention KV buffers if needed; returns `true` if device pointers changed.
    fn ensure_pos(&mut self, needed_len: usize, copy_prefix: usize) -> Result<bool> {
        if self.is_sliding || needed_len <= self.capacity {
            return Ok(false);
        }
        let new_cap = needed_len.next_power_of_two().max(self.capacity * 2);
        let new_bytes = new_cap * self.kv_dim * std::mem::size_of::<f32>();
        let new_k = CudaBuf::alloc(new_bytes)?;
        let new_v = CudaBuf::alloc(new_bytes)?;
        let copy_bytes = copy_prefix.min(self.capacity) * self.kv_dim * std::mem::size_of::<f32>();
        if copy_bytes > 0 {
            let rc1 = unsafe { ffi::muse_cuda_d2d(new_k.as_ptr(), self.k.as_ptr(), copy_bytes) };
            let rc2 = unsafe { ffi::muse_cuda_d2d(new_v.as_ptr(), self.v.as_ptr(), copy_bytes) };
            let sync = unsafe { ffi::muse_cuda_sync() };
            if rc1 != 0 || rc2 != 0 || sync != 0 {
                return Err(Error::Cuda("cudaMemcpy D2D growing GPU KV cache failed".into()));
            }
        }
        self.k = new_k;
        self.v = new_v;
        self.capacity = new_cap;
        Ok(true)
    }
}

/// Snapshot of overwritten GPU sliding-window ring-buffer slots for lossless rollback.
pub struct GpuKvRollbackSnapshot {
    #[cfg(feature = "cuda")]
    start_pos: usize,
    #[cfg(feature = "cuda")]
    count: usize,
    #[cfg(feature = "cuda")]
    saved: Vec<(usize, Vec<f32>, Vec<f32>)>,
}

/// Per-session GPU KV cache & cached decode CUDA Graph handle (opaque on non-CUDA builds).
pub struct GpuKvCache {
    #[cfg(feature = "cuda")]
    layers: Vec<GpuLayerKv>,
    #[cfg(feature = "cuda")]
    sliding_window: usize,
    #[cfg(feature = "cuda")]
    decode_graph: Option<CudaGraphExec>,
    #[cfg(feature = "cuda")]
    captured_scratch_gen: u64,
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
        Ok(Self {
            layers,
            sliding_window: cfg.sliding_window.max(1),
            decode_graph: None,
            captured_scratch_gen: 0,
        })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn new(_cfg: &TextConfig, _n_gpu_layers: usize, _initial_full_cap: usize) -> Result<Self> {
        let _ = TextLayerType::FullAttention;
        Ok(Self {})
    }

    /// Snapshot GPU sliding-window slots that will be overwritten by writing `count` tokens at `start_pos`.
    #[cfg(feature = "cuda")]
    pub fn snapshot_sliding_slots(
        &self,
        start_pos: usize,
        count: usize,
    ) -> Result<GpuKvRollbackSnapshot> {
        let mut saved = Vec::new();
        if count == 0 || start_pos + count <= self.sliding_window {
            return Ok(GpuKvRollbackSnapshot {
                start_pos,
                count,
                saved,
            });
        }
        let f32_b = std::mem::size_of::<f32>();
        for (l, kv_l) in self.layers.iter().enumerate() {
            if !kv_l.is_sliding {
                continue;
            }
            let kv_dim = kv_l.kv_dim;
            let row_bytes = kv_dim * f32_b;
            let mut k_buf = vec![0.0f32; count * kv_dim];
            let mut v_buf = vec![0.0f32; count * kv_dim];
            for j in 0..count {
                let s = (start_pos + j) % kv_l.capacity;
                let off_bytes = s * row_bytes;
                let dst = j * kv_dim;
                unsafe {
                    let k_src = (kv_l.k.as_ptr() as *const u8).add(off_bytes) as *const std::ffi::c_void;
                    let v_src = (kv_l.v.as_ptr() as *const u8).add(off_bytes) as *const std::ffi::c_void;
                    if ffi::muse_cuda_d2h(k_buf[dst..].as_mut_ptr() as *mut std::ffi::c_void, k_src, row_bytes) != 0
                        || ffi::muse_cuda_d2h(v_buf[dst..].as_mut_ptr() as *mut std::ffi::c_void, v_src, row_bytes) != 0
                    {
                        return Err(Error::Cuda("D2H snapshot of GPU sliding KV failed".into()));
                    }
                }
            }
            saved.push((l, k_buf, v_buf));
        }
        Ok(GpuKvRollbackSnapshot {
            start_pos,
            count,
            saved,
        })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn snapshot_sliding_slots(
        &self,
        _start_pos: usize,
        _count: usize,
    ) -> Result<GpuKvRollbackSnapshot> {
        Ok(GpuKvRollbackSnapshot {})
    }

    /// Restore overwritten GPU sliding-window slots for rejected tokens in `[new_pos, start_pos + count)`.
    #[cfg(feature = "cuda")]
    pub fn rollback_to(
        &mut self,
        new_pos: usize,
        snapshot: &GpuKvRollbackSnapshot,
    ) -> Result<()> {
        if new_pos < snapshot.start_pos + snapshot.count {
            let keep = new_pos.saturating_sub(snapshot.start_pos);
            let f32_b = std::mem::size_of::<f32>();
            for (l, k_buf, v_buf) in &snapshot.saved {
                let kv_l = &self.layers[*l];
                let kv_dim = kv_l.kv_dim;
                let row_bytes = kv_dim * f32_b;
                for j in keep..snapshot.count {
                    let s = (snapshot.start_pos + j) % kv_l.capacity;
                    let off_bytes = s * row_bytes;
                    let src = j * kv_dim;
                    unsafe {
                        let k_dst = (kv_l.k.as_ptr() as *mut u8).add(off_bytes) as *mut std::ffi::c_void;
                        let v_dst = (kv_l.v.as_ptr() as *mut u8).add(off_bytes) as *mut std::ffi::c_void;
                        if ffi::muse_cuda_h2d(k_dst, k_buf[src..].as_ptr() as *const std::ffi::c_void, row_bytes) != 0
                            || ffi::muse_cuda_h2d(v_dst, v_buf[src..].as_ptr() as *const std::ffi::c_void, row_bytes) != 0
                        {
                            return Err(Error::Cuda("H2D restore of GPU sliding KV failed".into()));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub fn rollback_to(
        &mut self,
        _new_pos: usize,
        _snapshot: &GpuKvRollbackSnapshot,
    ) -> Result<()> {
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
struct GpuDecoderPlan {
    layers: Vec<GpuDecoderLayer>,
    final_norm: Option<CudaBuf>,
    lm_head: Option<GpuWeight>,
    scratch: GpuDecoderScratch,
    total_layers: usize,
}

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

/// Per-session GPU KV cache for a DFlash / DFlash-2 drafter (opaque on non-CUDA builds).
pub struct GpuDFlashKvCache {
    #[cfg(feature = "cuda")]
    layers: Vec<GpuLayerKv>,
    #[cfg(feature = "cuda")]
    ctx_len: usize,
}

impl GpuDFlashKvCache {
    #[cfg(feature = "cuda")]
    pub fn new(cfg: &DFlashConfig, initial_full_cap: usize) -> Result<Self> {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let full_cap = initial_full_cap
            .max(64)
            .min(cfg.max_position_embeddings.max(64));
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for &lt in &cfg.layer_types {
            match lt {
                TextLayerType::SlidingAttention => {
                    layers.push(GpuLayerKv::new(true, cfg.sliding_window.max(1), kv_dim)?);
                }
                TextLayerType::FullAttention => {
                    layers.push(GpuLayerKv::new(false, full_cap, kv_dim)?);
                }
            }
        }
        Ok(Self { layers, ctx_len: 0 })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn new(_cfg: &DFlashConfig, _initial_full_cap: usize) -> Result<Self> {
        Ok(Self {})
    }

    pub fn reset(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.ctx_len = 0;
        }
    }

    pub fn truncate_to(&mut self, new_ctx_len: usize) {
        #[cfg(feature = "cuda")]
        {
            self.ctx_len = self.ctx_len.min(new_ctx_len);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = new_ctx_len;
        }
    }
}

#[cfg(feature = "cuda")]
struct GpuDFlashConv {
    base_kernel: CudaBuf,
    kernel_proj: GpuWeight,
    is_pre_post: bool,
    base_per_channel: bool,
}

#[cfg(feature = "cuda")]
struct GpuDFlashLayer {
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
struct GpuDFlashScratch {
    d_ctx_raw: CudaBuf,
    d_ctx_proj: CudaBuf,
    d_ctx_k: CudaBuf,
    d_ctx_v: CudaBuf,
    d_x: CudaBuf,
    d_norm_x: CudaBuf,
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
struct GpuDFlashPlan {
    fc: GpuWeight,
    hidden_norm: CudaBuf,
    layers: Vec<GpuDFlashLayer>,
    final_norm: CudaBuf,
    /// Own `lm_head` if drafter has a dedicated one; `None` reuses `decoder.lm_head` in VRAM.
    lm_head: Option<GpuWeight>,
    scratch: GpuDFlashScratch,
}

#[cfg(feature = "cuda")]
struct CudaState {
    weights: HashMap<(usize, usize), CudaBuf>,
    d_x: CudaBuf,
    d_out: CudaBuf,
    d_bias: CudaBuf,
    d_vq: CudaBuf,
    d_vk: CudaBuf,
    d_vv: CudaBuf,
    d_vout: CudaBuf,
    decoder: Option<GpuDecoderPlan>,
    dflash: Option<GpuDFlashPlan>,
}

/// CUDA GPU compute context with VRAM-resident decoder execution, `__dp4a` GEMV, and CUDA Graphs.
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
            d_vq: CudaBuf::alloc(1)?,
            d_vk: CudaBuf::alloc(1)?,
            d_vv: CudaBuf::alloc(1)?,
            d_vout: CudaBuf::alloc(1)?,
            decoder: None,
            dflash: None,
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
            cfg, gpu_kv, host_x, seq_len, start_pos, out_logits, false, None,
        )
    }

    /// Extended GPU-resident decoder pass supporting all-position logits and intermediate hidden-state tapping.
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

        // Prefill path (`seq_len > 1`): single H2D, async stream execution, single D2H.
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let norm_mode = if cfg.norms_precentered { 1 } else { 2 };
        let interleaved = if cfg.rope_interleaved { 1 } else { 0 };

        plan.scratch.d_x.copy_f32_from_host(&host_x[..seq_len * h])?;

        for (l, gl) in plan.layers.iter().enumerate() {
            let kv_l = &gpu_kv.layers[l];
            let is_sliding = if kv_l.is_sliding { 1 } else { 0 };
            unsafe {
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
                ffi::muse_cuda_gemm(
                    plan.scratch.d_q.as_f32_ptr(),
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    gl.wq.buf.as_ptr(),
                    gl.wq.dtype as u32,
                    std::ptr::null(),
                    seq_len as i32,
                    q_dim as i32,
                    h as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_k.as_f32_ptr(),
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    gl.wk.buf.as_ptr(),
                    gl.wk.dtype as u32,
                    std::ptr::null(),
                    seq_len as i32,
                    kv_dim as i32,
                    h as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_v.as_f32_ptr(),
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    gl.wv.buf.as_ptr(),
                    gl.wv.dtype as u32,
                    std::ptr::null(),
                    seq_len as i32,
                    kv_dim as i32,
                    h as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_attn_gate.as_f32_ptr(),
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    gl.wg.buf.as_ptr(),
                    gl.wg.dtype as u32,
                    std::ptr::null(),
                    seq_len as i32,
                    q_dim as i32,
                    h as i32,
                );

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
                ffi::muse_cuda_rmsnorm_add(
                    plan.scratch.d_x.as_f32_ptr(),
                    plan.scratch.d_proj_out.as_f32_ptr(),
                    gl.post_attn_ln.as_f32_ptr(),
                    seq_len as i32,
                    h as i32,
                    cfg.post_norm_eps,
                    norm_mode,
                );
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
                ffi::muse_cuda_gemm(
                    plan.scratch.d_mlp_gate.as_f32_ptr(),
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    gl.w_mg.buf.as_ptr(),
                    gl.w_mg.dtype as u32,
                    std::ptr::null(),
                    seq_len as i32,
                    inter as i32,
                    h as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_mlp_up.as_f32_ptr(),
                    plan.scratch.d_norm_x.as_f32_ptr(),
                    gl.w_mu.buf.as_ptr(),
                    gl.w_mu.dtype as u32,
                    std::ptr::null(),
                    seq_len as i32,
                    inter as i32,
                    h as i32,
                );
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

            // Capture tapped hidden states from GPU if requested for this layer.
            if let Some((layer_ids, ref mut tap_out)) = tap {
                if layer_ids.contains(&l) {
                    let mut tmp = vec![0.0f32; seq_len * h];
                    plan.scratch.d_x.copy_f32_to_host(&mut tmp)?;
                    let n_taps = layer_ids.len();
                    let stride = n_taps * h;
                    for (slot, &tid) in layer_ids.iter().enumerate() {
                        if tid == l {
                            for tok in 0..seq_len {
                                let dst = tok * stride + slot * h;
                                let src = tok * h;
                                tap_out[dst..dst + h].copy_from_slice(&tmp[src..src + h]);
                            }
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
                    ffi::muse_cuda_logit_softcap(
                        plan.scratch.d_logits.as_f32_ptr(),
                        total_logits as i32,
                        cfg.output_multiplier,
                        cfg.final_logit_softcapping,
                    );
                }
                plan.scratch
                    .d_logits
                    .copy_f32_to_host(&mut out_logits[..total_logits])?;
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
    ) -> Result<GpuForwardOutcome> {
        Ok(GpuForwardOutcome::ContinueOnCpuFromLayer(0))
    }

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
            .map(|w| (w.buf.as_ptr(), w.dtype as u32));
        let plan = match st.dflash.as_mut() {
            Some(p) => p,
            None => return Ok(false),
        };
        let (lm_ptr, lm_dtype) = match plan.lm_head.as_ref() {
            Some(w) => (w.buf.as_ptr(), w.dtype as u32),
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
                // 2. Q, K, V projections for current block
                ffi::muse_cuda_gemm(
                    plan.scratch.d_q.as_f32_ptr(),
                    attn_in_ptr,
                    gl.wq.buf.as_ptr(),
                    gl.wq.dtype as u32,
                    std::ptr::null(),
                    block_size as i32,
                    q_dim as i32,
                    h as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_k.as_f32_ptr(),
                    attn_in_ptr,
                    gl.wk.buf.as_ptr(),
                    gl.wk.dtype as u32,
                    std::ptr::null(),
                    block_size as i32,
                    kv_dim as i32,
                    h as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_v.as_f32_ptr(),
                    attn_in_ptr,
                    gl.wv.buf.as_ptr(),
                    gl.wv.dtype as u32,
                    std::ptr::null(),
                    block_size as i32,
                    kv_dim as i32,
                    h as i32,
                );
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
                ffi::muse_cuda_gemm(
                    plan.scratch.d_mlp_gate.as_f32_ptr(),
                    mlp_in_ptr,
                    gl.w_mg.buf.as_ptr(),
                    gl.w_mg.dtype as u32,
                    std::ptr::null(),
                    block_size as i32,
                    inter as i32,
                    h as i32,
                );
                ffi::muse_cuda_gemm(
                    plan.scratch.d_mlp_up.as_f32_ptr(),
                    mlp_in_ptr,
                    gl.w_mu.buf.as_ptr(),
                    gl.w_mu.dtype as u32,
                    std::ptr::null(),
                    block_size as i32,
                    inter as i32,
                    h as i32,
                );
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
            ffi::muse_cuda_gemm(
                plan.scratch.d_logits.as_f32_ptr(),
                pred_hidden,
                lm_ptr,
                lm_dtype,
                std::ptr::null(),
                n_pred as i32,
                cfg.vocab_size as i32,
                h as i32,
            );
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

    /// Execute standalone `out[m, n] = x[m, k] * W[n, k]^T + bias[n]` on CUDA (e.g., vision tower).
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
                    let buf = CudaBuf::from_bytes(w.data)?;
                    let ptr = buf.as_ptr();
                    temp_w = Some(buf);
                    ptr
                }
            }
        };

        let rc = unsafe {
            ffi::muse_cuda_gemm(
                st.d_out.as_f32_ptr(),
                st.d_x.as_f32_ptr(),
                d_w_ptr,
                w.dtype as u32,
                d_bias_ptr,
                m as i32,
                n as i32,
                k as i32,
            )
        };
        let sync_rc = unsafe { ffi::muse_cuda_sync() };
        drop(temp_w);
        if rc != 0 || sync_rc != 0 {
            return Err(Error::Cuda("muse_cuda_gemm execution failed".into()));
        }

        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out_bytes_len) };
        st.d_out.copy_to_host(out_bytes)?;
        Ok(())
    }

    /// Execute bidirectional multi-head self-attention across all segments `cu_seqlens` on CUDA.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn vision_attention(
        &self,
        out: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        cu_seqlens: &[usize],
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 128 {
            return Err(Error::Cuda("vision_attention head_dim > 128".into()));
        }
        let mut st = self.state.lock().expect("CUDA state mutex poisoned");
        let nbytes = std::mem::size_of_val(q);
        st.d_vq.ensure(nbytes)?;
        st.d_vk.ensure(nbytes)?;
        st.d_vv.ensure(nbytes)?;
        st.d_vout.ensure(nbytes)?;

        let q_bytes = unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, nbytes) };
        let k_bytes = unsafe { std::slice::from_raw_parts(k.as_ptr() as *const u8, nbytes) };
        let v_bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, nbytes) };
        st.d_vq.copy_from_host(q_bytes)?;
        st.d_vk.copy_from_host(k_bytes)?;
        st.d_vv.copy_from_host(v_bytes)?;

        for seg in cu_seqlens.windows(2) {
            let seg_start = seg[0];
            let seg_len = seg[1] - seg_start;
            if seg_len == 0 {
                continue;
            }
            let rc = unsafe {
                ffi::muse_cuda_vision_attention(
                    st.d_vout.as_f32_ptr(),
                    st.d_vq.as_f32_ptr(),
                    st.d_vk.as_f32_ptr(),
                    st.d_vv.as_f32_ptr(),
                    seg_start as i32,
                    seg_len as i32,
                    num_heads as i32,
                    head_dim as i32,
                    scale,
                )
            };
            if rc != 0 {
                return Err(Error::Cuda("muse_cuda_vision_attention launch failed".into()));
            }
        }
        let sync_rc = unsafe { ffi::muse_cuda_sync() };
        if sync_rc != 0 {
            return Err(Error::Cuda("muse_cuda_vision_attention sync failed".into()));
        }
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, nbytes) };
        st.d_vout.copy_to_host(out_bytes)?;
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn vision_attention(
        &self,
        _out: &mut [f32],
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _cu_seqlens: &[usize],
        _num_heads: usize,
        _head_dim: usize,
        _scale: f32,
    ) -> Result<()> {
        Err(Error::Cuda("CUDA feature not enabled".into()))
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
