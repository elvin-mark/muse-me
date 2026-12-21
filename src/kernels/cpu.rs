//! Multi-threaded CPU compute backend with runtime SIMD dispatch,
//! pre-quantized integer-SIMD GEMV/GEMM, and 4-row unrolling.

use std::cell::RefCell;

use crate::kernels::scalar;
use crate::tensor::{
    decode_to_f32, quantize_activations_q8_0, quantize_activations_q8_k, BlockQ8KAct, BlockQ8_0Act,
    DType, TensorView,
};
use crate::threadpool::ThreadPool;

/// Detected CPU SIMD instruction set level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    Avx512Vnni,
    Avx2Fma,
    NeonDotProd,
    Neon,
    Scalar,
}

thread_local! {
    static Q8_0_SCRATCH: RefCell<Vec<BlockQ8_0Act>> = const { RefCell::new(Vec::new()) };
    static Q8_K_SCRATCH: RefCell<Vec<BlockQ8KAct>> = const { RefCell::new(Vec::new()) };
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
        if matches!(self.simd, SimdLevel::Avx2Fma | SimdLevel::Avx512Vnni) {
            // SAFETY: CPU feature detected at startup.
            return unsafe { crate::kernels::simd_x86::dot_f32_avx2(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        if matches!(self.simd, SimdLevel::Neon | SimdLevel::NeonDotProd) {
            return unsafe { crate::kernels::simd_arm::dot_f32_neon(a, b) };
        }
        scalar::dot_f32_scalar(a, b)
    }

    /// Fused `dst[i] += scale * src[i]`.
    #[inline]
    pub fn axpy_f32(&self, dst: &mut [f32], src: &[f32], scale: f32) {
        #[cfg(target_arch = "x86_64")]
        if matches!(self.simd, SimdLevel::Avx2Fma | SimdLevel::Avx512Vnni) {
            // SAFETY: CPU feature detected at startup.
            unsafe { crate::kernels::simd_x86::axpy_f32_avx2(dst, src, scale) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if matches!(self.simd, SimdLevel::Neon | SimdLevel::NeonDotProd) {
            unsafe { crate::kernels::simd_arm::axpy_f32_neon(dst, src, scale) };
            return;
        }
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += scale * s;
        }
    }

    /// Compute `out[m, n] = x[m, k] * W[n, k]^T + bias[n]`.
    ///
    /// For quantized weight formats (`Q8_0`, `Q4_0`, `GgmlQ8_0`, `GgmlQ4_0`, `GgmlQ4K`),
    /// quantizes `x` once into `Q8_0`/`Q8_K` blocks and executes 4-row unrolled integer-SIMD
    /// dot products across the thread pool.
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

        // Quantized fast path: quantize `x[m, k]` once into Q8_0 or Q8_K activation blocks.
        match dtype {
            DType::Q8_0 | DType::Q4_0 | DType::GgmlQ8_0 | DType::GgmlQ4_0
                if k.is_multiple_of(32) =>
            {
                let blocks_per_row = k / 32;
                let total_blocks = m * blocks_per_row;
                Q8_0_SCRATCH.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    buf.resize(total_blocks, BlockQ8_0Act::default());
                    if m >= 8 && self.pool.num_threads() > 1 {
                        let buf_ptr = SyncMutPtr(buf.as_mut_ptr());
                        self.pool.parallel_for(m, |t_start, t_end| {
                            for t in t_start..t_end {
                                let src = &x[t * k..(t + 1) * k];
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        buf_ptr.add(t * blocks_per_row),
                                        blocks_per_row,
                                    )
                                };
                                quantize_activations_q8_0(src, dst);
                            }
                        });
                    } else {
                        for t in 0..m {
                            quantize_activations_q8_0(
                                &x[t * k..(t + 1) * k],
                                &mut buf[t * blocks_per_row..(t + 1) * blocks_per_row],
                            );
                        }
                    }

                    let xq = &buf[..total_blocks];
                    let out_ptr = SyncMutPtr(out.as_mut_ptr());
                    self.pool.parallel_for(n, |start, end| {
                        let base = w_data.as_ptr();
                        let mut r = start;
                        while r + 4 <= end {
                            let w0 = unsafe { base.add(r * row_stride) };
                            let w1 = unsafe { base.add((r + 1) * row_stride) };
                            let w2 = unsafe { base.add((r + 2) * row_stride) };
                            let w3 = unsafe { base.add((r + 3) * row_stride) };
                            for t in 0..m {
                                let xt = &xq[t * blocks_per_row..(t + 1) * blocks_per_row];
                                let vals = gemv_4rows_q8_0_act(xt, w0, w1, w2, w3, dtype, simd);
                                for j in 0..4 {
                                    let b = bias.map_or(0.0, |bv| bv[r + j]);
                                    unsafe {
                                        *out_ptr.add(t * n + r + j) = vals[j] + b;
                                    }
                                }
                            }
                            r += 4;
                        }
                        while r < end {
                            let row_b = &w_data[r * row_stride..(r + 1) * row_stride];
                            let b = bias.map_or(0.0, |bv| bv[r]);
                            for t in 0..m {
                                let xt = &xq[t * blocks_per_row..(t + 1) * blocks_per_row];
                                let v = dot_q8_0_act(xt, row_b, dtype, simd);
                                unsafe {
                                    *out_ptr.add(t * n + r) = v + b;
                                }
                            }
                            r += 1;
                        }
                    });
                });
                return;
            }
            DType::GgmlQ4K if k.is_multiple_of(256) => {
                let blocks_per_row = k / 256;
                let total_blocks = m * blocks_per_row;
                Q8_K_SCRATCH.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    buf.resize(total_blocks, BlockQ8KAct::default());
                    if m >= 8 && self.pool.num_threads() > 1 {
                        let buf_ptr = SyncMutPtr(buf.as_mut_ptr());
                        self.pool.parallel_for(m, |t_start, t_end| {
                            for t in t_start..t_end {
                                let src = &x[t * k..(t + 1) * k];
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        buf_ptr.add(t * blocks_per_row),
                                        blocks_per_row,
                                    )
                                };
                                quantize_activations_q8_k(src, dst);
                            }
                        });
                    } else {
                        for t in 0..m {
                            quantize_activations_q8_k(
                                &x[t * k..(t + 1) * k],
                                &mut buf[t * blocks_per_row..(t + 1) * blocks_per_row],
                            );
                        }
                    }

                    let xq = &buf[..total_blocks];
                    let out_ptr = SyncMutPtr(out.as_mut_ptr());
                    self.pool.parallel_for(n, |start, end| {
                        let base = w_data.as_ptr();
                        let mut r = start;
                        while r + 4 <= end {
                            let w0 = unsafe { base.add(r * row_stride) };
                            let w1 = unsafe { base.add((r + 1) * row_stride) };
                            let w2 = unsafe { base.add((r + 2) * row_stride) };
                            let w3 = unsafe { base.add((r + 3) * row_stride) };
                            for t in 0..m {
                                let xt = &xq[t * blocks_per_row..(t + 1) * blocks_per_row];
                                let vals = gemv_4rows_q4_k_act(xt, w0, w1, w2, w3, simd);
                                for j in 0..4 {
                                    let b = bias.map_or(0.0, |bv| bv[r + j]);
                                    unsafe {
                                        *out_ptr.add(t * n + r + j) = vals[j] + b;
                                    }
                                }
                            }
                            r += 4;
                        }
                        while r < end {
                            let row_b = &w_data[r * row_stride..(r + 1) * row_stride];
                            let b = bias.map_or(0.0, |bv| bv[r]);
                            for t in 0..m {
                                let xt = &xq[t * blocks_per_row..(t + 1) * blocks_per_row];
                                let v = dot_q4_k_act(xt, row_b, simd);
                                unsafe {
                                    *out_ptr.add(t * n + r) = v + b;
                                }
                            }
                            r += 1;
                        }
                    });
                });
                return;
            }
            _ => {}
        }

        // Dense path (`F32`, `BF16`, `F16`) with 4-row SIMD unrolling across x86_64 & aarch64.
        let out_ptr = SyncMutPtr(out.as_mut_ptr());
        self.pool.parallel_for(n, |start, end| {
            let mut r = start;
            #[cfg(target_arch = "x86_64")]
            if matches!(simd, SimdLevel::Avx2Fma | SimdLevel::Avx512Vnni) {
                if dtype == DType::F32 && (w_data.as_ptr() as usize).is_multiple_of(4) {
                    while r + 4 <= end {
                        let base = w_data.as_ptr();
                        for t in 0..m {
                            let xt = &x[t * k..(t + 1) * k];
                            let vals = unsafe {
                                crate::kernels::simd_x86::gemv_4rows_f32_avx2(
                                    xt,
                                    base.add(r * row_stride) as *const f32,
                                    base.add((r + 1) * row_stride) as *const f32,
                                    base.add((r + 2) * row_stride) as *const f32,
                                    base.add((r + 3) * row_stride) as *const f32,
                                )
                            };
                            for j in 0..4 {
                                let b = bias.map_or(0.0, |bv| bv[r + j]);
                                unsafe {
                                    *out_ptr.add(t * n + r + j) = vals[j] + b;
                                }
                            }
                        }
                        r += 4;
                    }
                } else if dtype == DType::BF16 {
                    while r + 4 <= end {
                        let base = w_data.as_ptr();
                        for t in 0..m {
                            let xt = &x[t * k..(t + 1) * k];
                            let vals = unsafe {
                                crate::kernels::simd_x86::gemv_4rows_bf16_avx2(
                                    xt,
                                    base.add(r * row_stride),
                                    base.add((r + 1) * row_stride),
                                    base.add((r + 2) * row_stride),
                                    base.add((r + 3) * row_stride),
                                )
                            };
                            for j in 0..4 {
                                let b = bias.map_or(0.0, |bv| bv[r + j]);
                                unsafe {
                                    *out_ptr.add(t * n + r + j) = vals[j] + b;
                                }
                            }
                        }
                        r += 4;
                    }
                } else if dtype == DType::F16 && has_f16c {
                    while r + 4 <= end {
                        let base = w_data.as_ptr();
                        for t in 0..m {
                            let xt = &x[t * k..(t + 1) * k];
                            let vals = unsafe {
                                crate::kernels::simd_x86::gemv_4rows_f16_avx2(
                                    xt,
                                    base.add(r * row_stride),
                                    base.add((r + 1) * row_stride),
                                    base.add((r + 2) * row_stride),
                                    base.add((r + 3) * row_stride),
                                )
                            };
                            for j in 0..4 {
                                let b = bias.map_or(0.0, |bv| bv[r + j]);
                                unsafe {
                                    *out_ptr.add(t * n + r + j) = vals[j] + b;
                                }
                            }
                        }
                        r += 4;
                    }
                }
            }

            #[cfg(target_arch = "aarch64")]
            if matches!(simd, SimdLevel::Neon | SimdLevel::NeonDotProd) {
                if dtype == DType::F32 && (w_data.as_ptr() as usize).is_multiple_of(4) {
                    while r + 4 <= end {
                        let base = w_data.as_ptr();
                        for t in 0..m {
                            let xt = &x[t * k..(t + 1) * k];
                            let vals = unsafe {
                                crate::kernels::simd_arm::gemv_4rows_f32_neon(
                                    xt,
                                    base.add(r * row_stride) as *const f32,
                                    base.add((r + 1) * row_stride) as *const f32,
                                    base.add((r + 2) * row_stride) as *const f32,
                                    base.add((r + 3) * row_stride) as *const f32,
                                )
                            };
                            for j in 0..4 {
                                let b = bias.map_or(0.0, |bv| bv[r + j]);
                                unsafe {
                                    *out_ptr.add(t * n + r + j) = vals[j] + b;
                                }
                            }
                        }
                        r += 4;
                    }
                } else if dtype == DType::BF16 {
                    while r + 4 <= end {
                        let base = w_data.as_ptr();
                        for t in 0..m {
                            let xt = &x[t * k..(t + 1) * k];
                            let vals = unsafe {
                                crate::kernels::simd_arm::gemv_4rows_bf16_neon(
                                    xt,
                                    base.add(r * row_stride),
                                    base.add((r + 1) * row_stride),
                                    base.add((r + 2) * row_stride),
                                    base.add((r + 3) * row_stride),
                                )
                            };
                            for j in 0..4 {
                                let b = bias.map_or(0.0, |bv| bv[r + j]);
                                unsafe {
                                    *out_ptr.add(t * n + r + j) = vals[j] + b;
                                }
                            }
                        }
                        r += 4;
                    }
                }
            }

            while r < end {
                let row_b = &w_data[r * row_stride..(r + 1) * row_stride];
                let b = bias.map_or(0.0, |bv| bv[r]);
                for t in 0..m {
                    let xt = &x[t * k..(t + 1) * k];
                    let v = dot_row_dense(xt, row_b, dtype, simd, has_f16c);
                    unsafe {
                        *out_ptr.add(t * n + r) = v + b;
                    }
                }
                r += 1;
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
fn gemv_4rows_q8_0_act(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
    dtype: DType,
    simd: SimdLevel,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if matches!(simd, SimdLevel::Avx2Fma | SimdLevel::Avx512Vnni) {
        return unsafe {
            match dtype {
                DType::Q8_0 => {
                    crate::kernels::simd_x86::gemv_4rows_q8_0_q8_0_avx2::<false>(x, w0, w1, w2, w3)
                }
                DType::GgmlQ8_0 => {
                    crate::kernels::simd_x86::gemv_4rows_q8_0_q8_0_avx2::<true>(x, w0, w1, w2, w3)
                }
                DType::Q4_0 => {
                    crate::kernels::simd_x86::gemv_4rows_q4_0_q8_0_avx2::<false>(x, w0, w1, w2, w3)
                }
                DType::GgmlQ4_0 => {
                    crate::kernels::simd_x86::gemv_4rows_q4_0_q8_0_avx2::<true>(x, w0, w1, w2, w3)
                }
                _ => unreachable!(),
            }
        };
    }

    #[cfg(target_arch = "aarch64")]
    match simd {
        SimdLevel::NeonDotProd => {
            return unsafe {
                match dtype {
                    DType::Q8_0 => crate::kernels::simd_arm::gemv_4rows_q8_0_q8_0_dotprod::<false>(
                        x, w0, w1, w2, w3,
                    ),
                    DType::GgmlQ8_0 => {
                        crate::kernels::simd_arm::gemv_4rows_q8_0_q8_0_dotprod::<true>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    DType::Q4_0 => crate::kernels::simd_arm::gemv_4rows_q4_0_q8_0_dotprod::<false>(
                        x, w0, w1, w2, w3,
                    ),
                    DType::GgmlQ4_0 => {
                        crate::kernels::simd_arm::gemv_4rows_q4_0_q8_0_dotprod::<true>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    _ => unreachable!(),
                }
            };
        }
        SimdLevel::Neon => {
            return unsafe {
                match dtype {
                    DType::Q8_0 => crate::kernels::simd_arm::gemv_4rows_q8_0_q8_0_neon::<false>(
                        x, w0, w1, w2, w3,
                    ),
                    DType::GgmlQ8_0 => crate::kernels::simd_arm::gemv_4rows_q8_0_q8_0_neon::<true>(
                        x, w0, w1, w2, w3,
                    ),
                    DType::Q4_0 => crate::kernels::simd_arm::gemv_4rows_q4_0_q8_0_neon::<false>(
                        x, w0, w1, w2, w3,
                    ),
                    DType::GgmlQ4_0 => crate::kernels::simd_arm::gemv_4rows_q4_0_q8_0_neon::<true>(
                        x, w0, w1, w2, w3,
                    ),
                    _ => unreachable!(),
                }
            };
        }
        _ => {}
    }

    let _ = simd;
    let row_bytes = dtype.row_bytes(x.len() * 32);
    let r0 = unsafe { std::slice::from_raw_parts(w0, row_bytes) };
    let r1 = unsafe { std::slice::from_raw_parts(w1, row_bytes) };
    let r2 = unsafe { std::slice::from_raw_parts(w2, row_bytes) };
    let r3 = unsafe { std::slice::from_raw_parts(w3, row_bytes) };
    [
        dot_q8_0_act_scalar(x, r0, dtype),
        dot_q8_0_act_scalar(x, r1, dtype),
        dot_q8_0_act_scalar(x, r2, dtype),
        dot_q8_0_act_scalar(x, r3, dtype),
    ]
}

#[inline]
fn dot_q8_0_act(x: &[BlockQ8_0Act], w_bytes: &[u8], dtype: DType, simd: SimdLevel) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if matches!(simd, SimdLevel::Avx2Fma | SimdLevel::Avx512Vnni) {
        return unsafe {
            match dtype {
                DType::Q8_0 => crate::kernels::simd_x86::dot_q8_0_q8_0_avx2::<false>(x, w_bytes),
                DType::GgmlQ8_0 => crate::kernels::simd_x86::dot_q8_0_q8_0_avx2::<true>(x, w_bytes),
                DType::Q4_0 => crate::kernels::simd_x86::dot_q4_0_q8_0_avx2::<false>(x, w_bytes),
                DType::GgmlQ4_0 => crate::kernels::simd_x86::dot_q4_0_q8_0_avx2::<true>(x, w_bytes),
                _ => unreachable!(),
            }
        };
    }

    #[cfg(target_arch = "aarch64")]
    if simd == SimdLevel::NeonDotProd {
        return unsafe {
            match dtype {
                DType::Q8_0 => crate::kernels::simd_arm::dot_q8_0_q8_0_dotprod::<false>(x, w_bytes),
                DType::GgmlQ8_0 => {
                    crate::kernels::simd_arm::dot_q8_0_q8_0_dotprod::<true>(x, w_bytes)
                }
                DType::Q4_0 => crate::kernels::simd_arm::dot_q4_0_q8_0_dotprod::<false>(x, w_bytes),
                DType::GgmlQ4_0 => {
                    crate::kernels::simd_arm::dot_q4_0_q8_0_dotprod::<true>(x, w_bytes)
                }
                _ => unreachable!(),
            }
        };
    }

    let _ = simd;
    dot_q8_0_act_scalar(x, w_bytes, dtype)
}

#[inline]
fn dot_q8_0_act_scalar(x: &[BlockQ8_0Act], w_bytes: &[u8], dtype: DType) -> f32 {
    match dtype {
        DType::Q8_0 => scalar::dot_q8_0_q8_0_scalar::<false>(x, w_bytes),
        DType::GgmlQ8_0 => scalar::dot_q8_0_q8_0_scalar::<true>(x, w_bytes),
        DType::Q4_0 => scalar::dot_q4_0_q8_0_scalar::<false>(x, w_bytes),
        DType::GgmlQ4_0 => scalar::dot_q4_0_q8_0_scalar::<true>(x, w_bytes),
        _ => unreachable!(),
    }
}

#[inline]
fn gemv_4rows_q4_k_act(
    x: &[BlockQ8KAct],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
    simd: SimdLevel,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    match simd {
        SimdLevel::Avx512Vnni => {
            return unsafe {
                crate::kernels::simd_x86::gemv_4rows_ggml_q4_k_q8_k_avx512vnni(x, w0, w1, w2, w3)
            };
        }
        SimdLevel::Avx2Fma => {
            return unsafe {
                crate::kernels::simd_x86::gemv_4rows_ggml_q4_k_q8_k_avx2(x, w0, w1, w2, w3)
            };
        }
        _ => {}
    }

    #[cfg(target_arch = "aarch64")]
    match simd {
        SimdLevel::NeonDotProd => {
            return unsafe {
                crate::kernels::simd_arm::gemv_4rows_ggml_q4_k_q8_k_dotprod(x, w0, w1, w2, w3)
            };
        }
        SimdLevel::Neon => {
            return unsafe {
                crate::kernels::simd_arm::gemv_4rows_ggml_q4_k_q8_k_neon(x, w0, w1, w2, w3)
            };
        }
        _ => {}
    }

    let _ = simd;
    let row_bytes = x.len() * 144;
    let r0 = unsafe { std::slice::from_raw_parts(w0, row_bytes) };
    let r1 = unsafe { std::slice::from_raw_parts(w1, row_bytes) };
    let r2 = unsafe { std::slice::from_raw_parts(w2, row_bytes) };
    let r3 = unsafe { std::slice::from_raw_parts(w3, row_bytes) };
    [
        scalar::dot_ggml_q4_k_q8_k_scalar(x, r0),
        scalar::dot_ggml_q4_k_q8_k_scalar(x, r1),
        scalar::dot_ggml_q4_k_q8_k_scalar(x, r2),
        scalar::dot_ggml_q4_k_q8_k_scalar(x, r3),
    ]
}

#[inline]
fn dot_q4_k_act(x: &[BlockQ8KAct], w_bytes: &[u8], simd: SimdLevel) -> f32 {
    #[cfg(target_arch = "x86_64")]
    match simd {
        SimdLevel::Avx512Vnni => {
            return unsafe {
                crate::kernels::simd_x86::dot_ggml_q4_k_q8_k_avx512vnni(x, w_bytes)
            };
        }
        SimdLevel::Avx2Fma => {
            return unsafe { crate::kernels::simd_x86::dot_ggml_q4_k_q8_k_avx2(x, w_bytes) };
        }
        _ => {}
    }

    #[cfg(target_arch = "aarch64")]
    if simd == SimdLevel::NeonDotProd {
        return unsafe { crate::kernels::simd_arm::dot_ggml_q4_k_q8_k_dotprod(x, w_bytes) };
    }

    let _ = simd;
    scalar::dot_ggml_q4_k_q8_k_scalar(x, w_bytes)
}

#[inline]
fn dot_row_dense(x: &[f32], w_bytes: &[u8], dtype: DType, simd: SimdLevel, has_f16c: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        crate::kernels::simd_x86::dot_bytes_x86(
            x,
            w_bytes,
            dtype,
            matches!(simd, SimdLevel::Avx2Fma | SimdLevel::Avx512Vnni),
            has_f16c,
        )
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = has_f16c;
        if matches!(simd, SimdLevel::Neon | SimdLevel::NeonDotProd) {
            if dtype == DType::F32 && (w_bytes.as_ptr() as usize).is_multiple_of(4) {
                let wf =
                    unsafe { std::slice::from_raw_parts(w_bytes.as_ptr() as *const f32, x.len()) };
                return unsafe { crate::kernels::simd_arm::dot_f32_neon(x, wf) };
            }
            if dtype == DType::BF16 {
                return unsafe { crate::kernels::simd_arm::dot_bf16_neon(x, w_bytes) };
            }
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
        let f16c = std::is_x86_feature_detected!("f16c");
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            (SimdLevel::Avx512Vnni, f16c)
        } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            (SimdLevel::Avx2Fma, f16c)
        } else {
            (SimdLevel::Scalar, f16c)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            (SimdLevel::NeonDotProd, false)
        } else {
            (SimdLevel::Neon, false)
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        (SimdLevel::Scalar, false)
    }
}

/// Wrapper allowing raw mutable pointer sharing across disjoint parallel ranges.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);

// SAFETY: Callers guarantee disjoint index ranges per worker thread.
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline]
    unsafe fn add(self, offset: usize) -> *mut T {
        self.0.add(offset)
    }
}
