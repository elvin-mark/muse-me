//! RAII wrappers for CUDA device memory, pinned host buffers, CUDA Graphs, and GPU weights.

#[cfg(feature = "cuda")]
use crate::core::error::{Error, Result};
#[cfg(feature = "cuda")]
use crate::core::tensor::{DType, TensorView};

#[cfg(feature = "cuda")]
use super::ffi;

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
pub(super) struct PinnedBuf {
    ptr: *mut std::ffi::c_void,
    bytes: usize,
}

#[cfg(feature = "cuda")]
unsafe impl Send for PinnedBuf {}

#[cfg(feature = "cuda")]
impl PinnedBuf {
    pub(super) fn alloc(bytes: usize) -> Result<Self> {
        let cap = bytes.max(4);
        let ptr = unsafe { ffi::muse_cuda_host_alloc(cap) };
        if ptr.is_null() {
            return Err(Error::Cuda(format!("cudaHostAlloc({cap}) failed")));
        }
        Ok(Self { ptr, bytes: cap })
    }

    pub(super) fn ensure(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            *self = Self::alloc(bytes)?;
        }
        Ok(())
    }

    pub(super) fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    pub(super) fn as_f32_slice(&self, len: usize) -> &[f32] {
        debug_assert!(len * std::mem::size_of::<f32>() <= self.bytes);
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, len) }
    }

    pub(super) fn as_f32_slice_mut(&mut self, len: usize) -> &mut [f32] {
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
pub(super) struct CudaGraphExec {
    pub(super) ptr: *mut std::ffi::c_void,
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
pub(super) fn is_q8_1_quantized(dtype: DType, k: usize) -> bool {
    match dtype {
        DType::Q8_0 | DType::Q4_0 | DType::GgmlQ8_0 | DType::GgmlQ4_0 => k.is_multiple_of(32),
        DType::GgmlQ4K => k.is_multiple_of(256),
        DType::F32 | DType::F16 | DType::BF16 => false,
    }
}

/// GPU-resident weight matrix with its quantized/dense `DType`.
#[cfg(feature = "cuda")]
pub(super) struct GpuWeight {
    pub(super) buf: CudaBuf,
    pub(super) dtype: DType,
}

#[cfg(feature = "cuda")]
impl GpuWeight {
    pub(super) fn upload(view: &TensorView<'_>) -> Result<Self> {
        Ok(Self {
            buf: CudaBuf::from_bytes(view.data)?,
            dtype: view.dtype,
        })
    }
}

