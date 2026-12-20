//! Safe Rust wrapper around the optional CUDA C++ kernel library (`--features cuda`).

use crate::error::{Error, Result};
use crate::tensor::TensorView;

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
impl CudaBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let ptr = unsafe { ffi::muse_cuda_malloc(bytes.max(1)) };
        if ptr.is_null() {
            return Err(Error::Cuda(format!("cudaMalloc({bytes}) failed")));
        }
        Ok(Self { ptr, bytes })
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

/// CUDA GPU compute context.
pub struct CudaBackend {
    pub device_id: usize,
}

impl CudaBackend {
    #[cfg(feature = "cuda")]
    pub fn new(device_id: usize) -> Result<Self> {
        let rc = unsafe { ffi::muse_cuda_init(device_id as i32) };
        if rc != 0 {
            return Err(Error::Cuda(format!("cudaSetDevice({device_id}) failed")));
        }
        Ok(Self { device_id })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn new(_device_id: usize) -> Result<Self> {
        Err(Error::Cuda(
            "CUDA support is not compiled in; rebuild with `cargo build --release --features cuda`"
                .into(),
        ))
    }

    /// Execute `out[m, n] = x[m, k] * W[n, k]^T + bias[n]` on CUDA.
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
        let mut d_x = CudaBuf::alloc(std::mem::size_of_val(x))?;
        let mut d_w = CudaBuf::alloc(w.data.len())?;
        let d_out = CudaBuf::alloc(std::mem::size_of_val(out))?;

        let x_bytes = unsafe {
            std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x))
        };
        d_x.copy_from_host(x_bytes)?;
        d_w.copy_from_host(w.data)?;

        let d_bias = if let Some(b) = bias {
            let mut buf = CudaBuf::alloc(std::mem::size_of_val(b))?;
            let b_bytes = unsafe {
                std::slice::from_raw_parts(b.as_ptr() as *const u8, std::mem::size_of_val(b))
            };
            buf.copy_from_host(b_bytes)?;
            Some(buf)
        } else {
            None
        };

        let rc = unsafe {
            ffi::muse_cuda_gemm(
                d_out.as_ptr() as *mut f32,
                d_x.as_ptr() as *const f32,
                d_w.as_ptr(),
                w.dtype as u32,
                d_bias
                    .as_ref()
                    .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32),
                m as i32,
                n as i32,
                k as i32,
            )
        };
        if rc != 0 {
            return Err(Error::Cuda("muse_cuda_gemm kernel launch failed".into()));
        }
        let sync_rc = unsafe { ffi::muse_cuda_sync() };
        if sync_rc != 0 {
            return Err(Error::Cuda("cudaDeviceSynchronize failed".into()));
        }

        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, std::mem::size_of_val(out))
        };
        d_out.copy_to_host(out_bytes)?;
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
