//! Per-session GPU KV caches (target hybrid cache + DFlash context cache) and rollback snapshots.

use crate::core::error::Result;
#[cfg(feature = "cuda")]
use crate::core::error::Error;
use crate::model::config::{DFlashConfig, TextConfig, TextLayerType};

#[cfg(feature = "cuda")]
use super::ffi;
#[cfg(feature = "cuda")]
use super::memory::{CudaBuf, CudaGraphExec};

/// GPU-resident hybrid KV cache (per-session) mirroring `KvCache` layout in VRAM.
#[cfg(feature = "cuda")]
pub(super) struct GpuLayerKv {
    pub(super) is_sliding: bool,
    pub(super) capacity: usize,
    pub(super) kv_dim: usize,
    pub(super) k: CudaBuf,
    pub(super) v: CudaBuf,
}

#[cfg(feature = "cuda")]
impl GpuLayerKv {
    pub(super) fn new(is_sliding: bool, cap: usize, kv_dim: usize) -> Result<Self> {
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
    pub(super) fn ensure_pos(&mut self, needed_len: usize, copy_prefix: usize) -> Result<bool> {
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
    pub(super) layers: Vec<GpuLayerKv>,
    #[cfg(feature = "cuda")]
    pub(super) sliding_window: usize,
    #[cfg(feature = "cuda")]
    pub(super) decode_graph: Option<CudaGraphExec>,
    #[cfg(feature = "cuda")]
    pub(super) captured_scratch_gen: u64,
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


/// Per-session GPU KV cache for a DFlash / DFlash-2 drafter (opaque on non-CUDA builds).
pub struct GpuDFlashKvCache {
    #[cfg(feature = "cuda")]
    pub(super) layers: Vec<GpuLayerKv>,
    #[cfg(feature = "cuda")]
    pub(super) ctx_len: usize,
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

