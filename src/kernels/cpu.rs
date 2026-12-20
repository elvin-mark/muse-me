//! Multi-threaded CPU compute backend with runtime SIMD dispatch.

use crate::kernels::scalar;
use crate::tensor::{decode_to_f32, DType, TensorView};
use crate::threadpool::ThreadPool;

/// Detected CPU SIMD instruction set level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    Avx2Fma,
    Neon,
    Scalar,
}

/// CPU compute backend owning a persistent thread pool and SIMD feature flags.
pub struct CpuBackend {
    pub pool: ThreadPool,
    pub simd: SimdLevel,
    pub has_f16c: bool,
}

impl CpuBackend {
    /// Initialize the CPU backend with `num_threads` (0 = auto-detect).
    pub fn new(num_threads: usize) -> Self {
        let (simd, has_f16c) = detect_simd();
        Self {
            pool: ThreadPool::new(num_threads),
            simd,
            has_f16c,
        }
    }

    /// Dot product between two `f32` slices.
    #[inline]
    pub fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.simd == SimdLevel::Avx2Fma {
            // SAFETY: CPU feature detected at startup.
            return unsafe { crate::kernels::simd_x86::dot_f32_avx2(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.simd == SimdLevel::Neon {
            return unsafe { crate::kernels::simd_arm::dot_f32_neon(a, b) };
        }
        scalar::dot_f32_scalar(a, b)
    }

    /// Fused `dst[i] += scale * src[i]`.
    #[inline]
    pub fn axpy_f32(&self, dst: &mut [f32], src: &[f32], scale: f32) {
        #[cfg(target_arch = "x86_64")]
        if self.simd == SimdLevel::Avx2Fma {
            // SAFETY: CPU feature detected at startup.
            unsafe { crate::kernels::simd_x86::axpy_f32_avx2(dst, src, scale) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if self.simd == SimdLevel::Neon {
            unsafe { crate::kernels::simd_arm::axpy_f32_neon(dst, src, scale) };
            return;
        }
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += scale * s;
        }
    }

    /// Compute `out[m, n] = x[m, k] * W[n, k]^T + bias[n]`.
    ///
    /// Uses 4-row unrolled SIMD GEMV for `m == 1` (decode hot path) and
    /// parallel output-row striping across the thread pool.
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
    ) {
        debug_assert_eq!(out.len(), m * n);
        debug_assert_eq!(x.len(), m * k);
        let row_stride = w.dtype.row_bytes(k);
        let w_data = w.data;
        let dtype = w.dtype;
        let simd = self.simd;
        let has_f16c = self.has_f16c;

        if m == 1 {
            // Decode hot path: parallelize across output rows `n` with 4-row unrolling.
            let out_ptr = SyncMutPtr(out.as_mut_ptr());
            self.pool.parallel_for(n, |start, end| {
                let mut r = start;
                #[cfg(target_arch = "x86_64")]
                if simd == SimdLevel::Avx2Fma
                    && dtype == DType::F32
                    && (w_data.as_ptr() as usize).is_multiple_of(4)
                {
                    while r + 4 <= end {
                        unsafe {
                            let base = w_data.as_ptr();
                            let vals = crate::kernels::simd_x86::gemv_4rows_f32_avx2(
                                x,
                                base.add(r * row_stride) as *const f32,
                                base.add((r + 1) * row_stride) as *const f32,
                                base.add((r + 2) * row_stride) as *const f32,
                                base.add((r + 3) * row_stride) as *const f32,
                            );
                            for j in 0..4 {
                                let b = bias.map_or(0.0, |bv| bv[r + j]);
                                *out_ptr.add(r + j) = vals[j] + b;
                            }
                        }
                        r += 4;
                    }
                } else if simd == SimdLevel::Avx2Fma && dtype == DType::BF16 {
                    while r + 4 <= end {
                        unsafe {
                            let base = w_data.as_ptr();
                            let vals = crate::kernels::simd_x86::gemv_4rows_bf16_avx2(
                                x,
                                base.add(r * row_stride),
                                base.add((r + 1) * row_stride),
                                base.add((r + 2) * row_stride),
                                base.add((r + 3) * row_stride),
                            );
                            for j in 0..4 {
                                let b = bias.map_or(0.0, |bv| bv[r + j]);
                                *out_ptr.add(r + j) = vals[j] + b;
                            }
                        }
                        r += 4;
                    }
                }

                while r < end {
                    let row_b = &w_data[r * row_stride..(r + 1) * row_stride];
                    let v = dot_row(x, row_b, dtype, simd, has_f16c);
                    let b = bias.map_or(0.0, |bv| bv[r]);
                    // SAFETY: `r` is in the exclusive disjoint range `start..end`.
                    unsafe {
                        *out_ptr.add(r) = v + b;
                    }
                    r += 1;
                }
            });
            return;
        }

        // Prefill path (m > 1): parallelize across `n` so each thread reads its
        // own slice of weight rows once across all `m` tokens (better cache reuse).
        let out_ptr = SyncMutPtr(out.as_mut_ptr());
        self.pool.parallel_for(n, |start, end| {
            for r in start..end {
                let row_b = &w_data[r * row_stride..(r + 1) * row_stride];
                let b = bias.map_or(0.0, |bv| bv[r]);
                for t in 0..m {
                    let xt = &x[t * k..(t + 1) * k];
                    let v = dot_row(xt, row_b, dtype, simd, has_f16c);
                    // SAFETY: For fixed `r` in disjoint `start..end`, `t * n + r` is unique.
                    unsafe {
                        *out_ptr.add(t * n + r) = v + b;
                    }
                }
            }
        });
    }

    /// Look up token embeddings into `out[seq_len, hidden_dim]`.
    pub fn embedding_lookup(
        &self,
        out: &mut [f32],
        tokens: &[u32],
        wte: &TensorView<'_>,
        hidden_dim: usize,
    ) {
        let row_stride = wte.dtype.row_bytes(hidden_dim);
        for (t, &tok) in tokens.iter().enumerate() {
            let row_idx = tok as usize;
            let src = &wte.data[row_idx * row_stride..(row_idx + 1) * row_stride];
            decode_to_f32(
                src,
                wte.dtype,
                &mut out[t * hidden_dim..(t + 1) * hidden_dim],
            );
        }
    }
}

#[inline]
fn dot_row(x: &[f32], w_bytes: &[u8], dtype: DType, simd: SimdLevel, has_f16c: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        crate::kernels::simd_x86::dot_bytes_x86(
            x,
            w_bytes,
            dtype,
            simd == SimdLevel::Avx2Fma,
            has_f16c,
        )
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = has_f16c;
        if simd == SimdLevel::Neon && dtype == DType::F32 && (w_bytes.as_ptr() as usize) % 4 == 0 {
            let wf = unsafe { std::slice::from_raw_parts(w_bytes.as_ptr() as *const f32, x.len()) };
            return unsafe { crate::kernels::simd_arm::dot_f32_neon(x, wf) };
        }
        scalar::dot_f32_bytes_scalar(x, w_bytes, dtype)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (simd, has_f16c);
        scalar::dot_f32_bytes_scalar(x, w_bytes, dtype)
    }
}

fn detect_simd() -> (SimdLevel, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        let f16c = std::is_x86_feature_detected!("f16c");
        if avx2 {
            (SimdLevel::Avx2Fma, f16c)
        } else {
            (SimdLevel::Scalar, f16c)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        (SimdLevel::Neon, false)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        (SimdLevel::Scalar, false)
    }
}

/// Wrapper allowing raw mutable pointer sharing across disjoint parallel ranges.
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);

// SAFETY: Callers guarantee disjoint index ranges per worker thread.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

impl SyncMutPtr {
    #[inline]
    unsafe fn add(self, offset: usize) -> *mut f32 {
        self.0.add(offset)
    }
}
