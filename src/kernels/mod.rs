//! Compute backend abstraction dispatching between CPU (SIMD + ThreadPool) and CUDA.

pub mod cpu;
pub mod cuda;
pub mod scalar;
pub mod simd_arm;
pub mod simd_x86;

use crate::core::error::Result;
use crate::kernels::cpu::{CpuBackend, SimdLevel};
use crate::kernels::cuda::CudaBackend;
use crate::core::tensor::TensorView;

/// Target execution device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda(usize),
}

/// Active compute backend.
pub struct Backend {
    pub device: Device,
    pub cpu: CpuBackend,
    pub cuda: Option<CudaBackend>,
}

impl Backend {
    /// Create a backend for the requested device and CPU thread count.
    pub fn new(device: Device, num_threads: usize) -> Result<Self> {
        let cpu = CpuBackend::new(num_threads);
        let cuda = match device {
            Device::Cpu => None,
            Device::Cuda(id) => Some(CudaBackend::new(id)?),
        };
        Ok(Self { device, cpu, cuda })
    }

    /// Return a human-readable summary of the active backend (e.g., `CPU (AVX2+FMA, 16 threads)`).
    pub fn describe(&self) -> String {
        match self.device {
            Device::Cpu => {
                let simd_name = match self.cpu.simd {
                    SimdLevel::Avx512Vnni => {
                        if self.cpu.has_f16c {
                            "AVX-512 VNNI+F16C"
                        } else {
                            "AVX-512 VNNI"
                        }
                    }
                    SimdLevel::Avx2Fma => {
                        if self.cpu.has_f16c {
                            "AVX2+FMA+F16C"
                        } else {
                            "AVX2+FMA"
                        }
                    }
                    SimdLevel::NeonDotProd => "NEON+dotprod",
                    SimdLevel::Neon => "NEON",
                    SimdLevel::Scalar => "Scalar",
                };
                format!("CPU ({simd_name}, {} threads)", self.cpu.pool.num_threads())
            }
            Device::Cuda(id) => {
                if let Some((gpu_l, tot_l, lm_gpu)) =
                    self.cuda.as_ref().and_then(CudaBackend::decoder_offload_summary)
                {
                    let lm_s = if lm_gpu { "+lm_head" } else { "cpu lm_head" };
                    format!("CUDA (device {id}, {gpu_l}/{tot_l} layers {lm_s} in VRAM)")
                } else {
                    format!("CUDA (device {id})")
                }
            }
        }
    }

    /// Matrix multiplication `out[m, n] = x[m, k] * W[n, k]^T + bias[n]`.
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
        if let Some(ref cuda) = self.cuda {
            cuda.gemm(out, x, w, bias, m, n, k)
        } else {
            self.cpu.gemm(out, x, w, bias, m, n, k);
            Ok(())
        }
    }

    #[inline]
    pub fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        self.cpu.dot_f32(a, b)
    }

    #[inline]
    pub fn axpy_f32(&self, dst: &mut [f32], src: &[f32], scale: f32) {
        self.cpu.axpy_f32(dst, src, scale);
    }

    #[inline]
    pub fn embedding_lookup(
        &self,
        out: &mut [f32],
        tokens: &[u32],
        wte: &TensorView<'_>,
        hidden_dim: usize,
    ) {
        self.cpu.embedding_lookup(out, tokens, wte, hidden_dim);
    }
}
