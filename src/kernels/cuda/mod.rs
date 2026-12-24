//! Safe Rust wrapper around the optional CUDA C++ kernel library (`--features cuda`).
//!
//! Submodules:
//! - `ffi`: raw `extern "C"` declarations for `cuda/muse_kernels.cu`
//! - `memory`: RAII `CudaBuf`, `PinnedBuf`, `CudaGraphExec`, `GpuWeight`
//! - `kv_cache`: `GpuKvCache`, `GpuKvRollbackSnapshot`, `GpuDFlashKvCache`
//! - `decoder`: VRAM-resident Muse-Glimmer decoder plan & CUDA Graph decode
//! - `dflash`: VRAM-resident DFlash / DFlash-2 speculative drafter

mod decoder;
mod dflash;
#[cfg(feature = "cuda")]
mod ffi;
mod kv_cache;
mod memory;

pub use decoder::{GpuForwardOutcome, LayerUploadSpec};
pub use dflash::{DFlashConvUploadSpec, DFlashLayerUploadSpec};
pub use kv_cache::{GpuDFlashKvCache, GpuKvCache, GpuKvRollbackSnapshot};
#[cfg(feature = "cuda")]
pub use memory::CudaBuf;

use crate::core::error::{Error, Result};
use crate::core::tensor::TensorView;
#[cfg(feature = "cuda")]
use crate::core::tensor::DType;

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

#[cfg(feature = "cuda")]
use decoder::GpuDecoderPlan;
#[cfg(feature = "cuda")]
use dflash::GpuDFlashPlan;

#[cfg(feature = "cuda")]
pub(super) const Q8_1_BLOCK_BYTES: usize = 40;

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

