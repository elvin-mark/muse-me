//! Safe Rust wrapper around the optional CUDA C++ kernel library (`--features cuda`).
//!
//! Caches weight matrices in GPU VRAM on first use (keyed by immutable mmap pointer)
//! so subsequent tokens run directly from VRAM with zero PCIe weight transfers.

use crate::error::{Error, Result};
use crate::tensor::TensorView;

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub fn muse_cuda_init(device_id: i32) -> i32;
        pub fn muse_cuda_malloc(bytes: usize) -> *mut c_void;
        pub fn muse_cuda_free(ptr: *mut c_void);
        pub fn muse_cuda_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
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

    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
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

#[cfg(feature = "cuda")]
struct CudaState {
    weights: HashMap<(usize, usize), CudaBuf>,
    d_x: CudaBuf,
    d_out: CudaBuf,
    d_bias: CudaBuf,
}

/// CUDA GPU compute context with VRAM-resident weight caching.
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

    /// Execute `out[m, n] = x[m, k] * W[n, k]^T + bias[n]` on CUDA with VRAM weight caching.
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
            match CudaBuf::alloc(w.data.len()) {
                Ok(mut buf) => {
                    buf.copy_from_host(w.data)?;
                    let ptr = buf.as_ptr();
                    st.weights.insert(key, buf);
                    ptr
                }
                Err(_) => {
                    // VRAM full: evict cache and stream this tensor transiently
                    st.weights.clear();
                    let mut buf = CudaBuf::alloc(w.data.len())?;
                    buf.copy_from_host(w.data)?;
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
        drop(temp_w);
        if rc != 0 {
            return Err(Error::Cuda("muse_cuda_gemm kernel launch failed".into()));
        }
        let sync_rc = unsafe { ffi::muse_cuda_sync() };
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
