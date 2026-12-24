//! Multi-threaded CPU compute backend with runtime SIMD dispatch,
//! SIMD activation quantization, pre-quantized integer-SIMD 4-row GEMV & 4×4 tiled prefill GEMM,
//! fused multi-output projections, and lock-free dynamic work-stealing chunk scheduling.

use std::cell::RefCell;

use crate::kernels::scalar;
use crate::core::tensor::{
    decode_to_f32, quantize_activations_q8_0, quantize_activations_q8_k, BlockQ8KAct, BlockQ8_0Act,
    DType, TensorView,
};
use crate::core::threadpool::ThreadPool;

/// Detected CPU SIMD instruction set level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    Avx512Vnni,
    Avx2Fma,
    NeonDotProd,
    Neon,
    Scalar,
}

/// One output projection sharing the same input matrix `x[m, k]` in `CpuBackend::gemm_multi`.
pub struct MultiGemmOut<'a> {
    pub out: &'a mut [f32],
    pub w: TensorView<'a>,
    pub n: usize,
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
    /// quantizes `x` once into `Q8_0`/`Q8_K` blocks via SIMD and executes 4-row GEMV (`m == 1`)
    /// or 4×4 multi-token register-tiled GEMM (`m >= 4`) across dynamic work-stealing chunks.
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
        let dtype = w.dtype;
        let simd = self.simd;
        let has_f16c = self.has_f16c;
        let chunk = gemm_chunk_rows(n, self.pool.num_threads());

        match dtype {
            DType::Q8_0 | DType::Q4_0 | DType::GgmlQ8_0 | DType::GgmlQ4_0
                if k.is_multiple_of(32) =>
            {
                let blocks_per_row = k / 32;
                let total_blocks = m * blocks_per_row;
                Q8_0_SCRATCH.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    buf.resize(total_blocks, BlockQ8_0Act::default());
                    self.quantize_q8_0_matrix(x, &mut buf[..total_blocks], m, k);
                    let xq = &buf[..total_blocks];
                    let out_ptr = SyncMutPtr(out.as_mut_ptr());
                    self.pool.parallel_for_chunks(n, chunk, |start, end| {
                        eval_q8_0_rows(
                            out_ptr, xq, w, bias, m, n, k, start, end, simd,
                        );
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
                    self.quantize_q8_k_matrix(x, &mut buf[..total_blocks], m, k);
                    let xq = &buf[..total_blocks];
                    let out_ptr = SyncMutPtr(out.as_mut_ptr());
                    self.pool.parallel_for_chunks(n, chunk, |start, end| {
                        eval_q4_k_rows(
                            out_ptr, xq, w, bias, m, n, k, start, end, simd,
                        );
                    });
                });
                return;
            }
            _ => {}
        }

        let out_ptr = SyncMutPtr(out.as_mut_ptr());
        self.pool.parallel_for_chunks(n, chunk, |start, end| {
            eval_dense_rows(out_ptr, x, w, bias, m, n, k, start, end, simd, has_f16c);
        });
    }

    /// Compute multiple bias-free projections sharing the exact same input `x[m, k]`
    /// (e.g. `Q/K/V/Gate` or `MLP Gate/Up`) with single activation quantization and a single
    /// dynamic work-stealing `parallel_for_chunks` dispatch.
    pub fn gemm_multi(&self, x: &[f32], outs: &mut [MultiGemmOut<'_>], m: usize, k: usize) {
        if outs.is_empty() {
            return;
        }
        if outs.len() == 1 {
            let n = outs[0].n;
            let w = outs[0].w;
            self.gemm(outs[0].out, x, &w, None, m, n, k);
            return;
        }

        let need_q8_0 = k.is_multiple_of(32)
            && outs.iter().any(|o| {
                matches!(
                    o.w.dtype,
                    DType::Q8_0 | DType::Q4_0 | DType::GgmlQ8_0 | DType::GgmlQ4_0
                )
            });
        let need_q8_k =
            k.is_multiple_of(256) && outs.iter().any(|o| o.w.dtype == DType::GgmlQ4K);

        let simd = self.simd;
        let has_f16c = self.has_f16c;

        // Build compact metadata table (at most 4 matrices in decoder: Q/K/V/G or Gate/Up).
        let mut total_n = 0usize;
        let mut meta: Vec<(usize, usize, SyncMutPtr<f32>, TensorView<'_>)> =
            Vec::with_capacity(outs.len());
        for o in outs.iter_mut() {
            debug_assert_eq!(o.out.len(), m * o.n);
            let start_global = total_n;
            total_n += o.n;
            meta.push((start_global, o.n, SyncMutPtr(o.out.as_mut_ptr()), o.w));
        }

        let chunk = gemm_chunk_rows(total_n, self.pool.num_threads());

        Q8_0_SCRATCH.with(|c8| {
            Q8_K_SCRATCH.with(|ck| {
                let mut b8 = c8.borrow_mut();
                let mut bk = ck.borrow_mut();

                let xq8: &[BlockQ8_0Act] = if need_q8_0 {
                    let tot = m * (k / 32);
                    b8.resize(tot, BlockQ8_0Act::default());
                    self.quantize_q8_0_matrix(x, &mut b8[..tot], m, k);
                    &b8[..tot]
                } else {
                    &[]
                };
                let xqk: &[BlockQ8KAct] = if need_q8_k {
                    let tot = m * (k / 256);
                    bk.resize(tot, BlockQ8KAct::default());
                    self.quantize_q8_k_matrix(x, &mut bk[..tot], m, k);
                    &bk[..tot]
                } else {
                    &[]
                };

                self.pool.parallel_for_chunks(total_n, chunk, |g_start, g_end| {
                    for &(m_off, m_n, out_ptr, ref w) in &meta {
                        let m_end = m_off + m_n;
                        if g_end <= m_off || g_start >= m_end {
                            continue;
                        }
                        let loc_start = g_start.saturating_sub(m_off);
                        let loc_end = (g_end - m_off).min(m_n);
                        match w.dtype {
                            DType::Q8_0
                            | DType::Q4_0
                            | DType::GgmlQ8_0
                            | DType::GgmlQ4_0
                                if !xq8.is_empty() =>
                            {
                                eval_q8_0_rows(
                                    out_ptr, xq8, w, None, m, m_n, k, loc_start, loc_end, simd,
                                );
                            }
                            DType::GgmlQ4K if !xqk.is_empty() => {
                                eval_q4_k_rows(
                                    out_ptr, xqk, w, None, m, m_n, k, loc_start, loc_end, simd,
                                );
                            }
                            _ => {
                                eval_dense_rows(
                                    out_ptr, x, w, None, m, m_n, k, loc_start, loc_end, simd,
                                    has_f16c,
                                );
                            }
                        }
                    }
                });
            });
        });
    }

    fn quantize_q8_0_matrix(&self, x: &[f32], dst: &mut [BlockQ8_0Act], m: usize, k: usize) {
        let blocks_per_row = k / 32;
        let simd = self.simd;
        if m >= 4 && self.pool.num_threads() > 1 {
            let dst_ptr = SyncMutPtr(dst.as_mut_ptr());
            self.pool.parallel_for(m, |t_start, t_end| {
                for t in t_start..t_end {
                    let src = &x[t * k..(t + 1) * k];
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(
                            dst_ptr.add(t * blocks_per_row),
                            blocks_per_row,
                        )
                    };
                    quantize_row_q8_0_fast(src, out, simd);
                }
            });
        } else {
            for t in 0..m {
                quantize_row_q8_0_fast(
                    &x[t * k..(t + 1) * k],
                    &mut dst[t * blocks_per_row..(t + 1) * blocks_per_row],
                    simd,
                );
            }
        }
    }

    fn quantize_q8_k_matrix(&self, x: &[f32], dst: &mut [BlockQ8KAct], m: usize, k: usize) {
        let blocks_per_row = k / 256;
        let simd = self.simd;
        if m >= 4 && self.pool.num_threads() > 1 {
            let dst_ptr = SyncMutPtr(dst.as_mut_ptr());
            self.pool.parallel_for(m, |t_start, t_end| {
                for t in t_start..t_end {
                    let src = &x[t * k..(t + 1) * k];
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(
                            dst_ptr.add(t * blocks_per_row),
                            blocks_per_row,
                        )
                    };
                    quantize_row_q8_k_fast(src, out, simd);
                }
            });
        } else {
            for t in 0..m {
                quantize_row_q8_k_fast(
                    &x[t * k..(t + 1) * k],
                    &mut dst[t * blocks_per_row..(t + 1) * blocks_per_row],
                    simd,
                );
            }
        }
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

/// Choose a dynamic work-stealing chunk size (always a multiple of 4 rows for 4-row tiles).
#[inline]
fn gemm_chunk_rows(total_rows: usize, num_threads: usize) -> usize {
    let target_chunks = (num_threads.max(1) * 8).max(16);
    let raw = total_rows.div_ceil(target_chunks);
    let aligned = raw.div_ceil(4) * 4;
    aligned.clamp(16, 64)
}

#[inline]
fn quantize_row_q8_0_fast(src: &[f32], dst: &mut [BlockQ8_0Act], simd: SimdLevel) {
    #[cfg(target_arch = "x86_64")]
    if matches!(simd, SimdLevel::Avx2Fma | SimdLevel::Avx512Vnni) {
        unsafe { crate::kernels::simd_x86::quantize_activations_q8_0_avx2(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(simd, SimdLevel::Neon | SimdLevel::NeonDotProd) {
        unsafe { crate::kernels::simd_arm::quantize_activations_q8_0_neon(src, dst) };
        return;
    }
    let _ = simd;
    quantize_activations_q8_0(src, dst);
}

#[inline]
fn quantize_row_q8_k_fast(src: &[f32], dst: &mut [BlockQ8KAct], simd: SimdLevel) {
    #[cfg(target_arch = "x86_64")]
    if matches!(simd, SimdLevel::Avx2Fma | SimdLevel::Avx512Vnni) {
        unsafe { crate::kernels::simd_x86::quantize_activations_q8_k_avx2(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(simd, SimdLevel::Neon | SimdLevel::NeonDotProd) {
        unsafe { crate::kernels::simd_arm::quantize_activations_q8_k_neon(src, dst) };
        return;
    }
    let _ = simd;
    quantize_activations_q8_k(src, dst);
}

#[allow(clippy::too_many_arguments)]
fn eval_q8_0_rows(
    out_ptr: SyncMutPtr<f32>,
    xq: &[BlockQ8_0Act],
    w: &TensorView<'_>,
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    start: usize,
    end: usize,
    simd: SimdLevel,
) {
    let blocks_per_row = k / 32;
    let dtype = w.dtype;
    let row_stride = dtype.row_bytes(k);
    let w_data = w.data;
    let base = w_data.as_ptr();
    let mut r = start;

    while r + 4 <= end {
        let w_rows = unsafe {
            [
                base.add(r * row_stride),
                base.add((r + 1) * row_stride),
                base.add((r + 2) * row_stride),
                base.add((r + 3) * row_stride),
            ]
        };
        let mut t = 0usize;
        while t + 4 <= m {
            let x_tile = [
                &xq[t * blocks_per_row..(t + 1) * blocks_per_row],
                &xq[(t + 1) * blocks_per_row..(t + 2) * blocks_per_row],
                &xq[(t + 2) * blocks_per_row..(t + 3) * blocks_per_row],
                &xq[(t + 3) * blocks_per_row..(t + 4) * blocks_per_row],
            ];
            let vals = gemm_4x4_q8_0_act(x_tile, w_rows, dtype, simd);
            for (dt, row_vals) in vals.iter().enumerate() {
                let row_off = (t + dt) * n + r;
                for (j, &v) in row_vals.iter().enumerate() {
                    let b = bias.map_or(0.0, |bv| bv[r + j]);
                    unsafe {
                        *out_ptr.add(row_off + j) = v + b;
                    }
                }
            }
            t += 4;
        }
        while t < m {
            let xt = &xq[t * blocks_per_row..(t + 1) * blocks_per_row];
            let vals = gemv_4rows_q8_0_act(
                xt, w_rows[0], w_rows[1], w_rows[2], w_rows[3], dtype, simd,
            );
            for (j, &v) in vals.iter().enumerate() {
                let b = bias.map_or(0.0, |bv| bv[r + j]);
                unsafe {
                    *out_ptr.add(t * n + r + j) = v + b;
                }
            }
            t += 1;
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
}

#[allow(clippy::too_many_arguments)]
fn eval_q4_k_rows(
    out_ptr: SyncMutPtr<f32>,
    xq: &[BlockQ8KAct],
    w: &TensorView<'_>,
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    start: usize,
    end: usize,
    simd: SimdLevel,
) {
    let blocks_per_row = k / 256;
    let row_stride = DType::GgmlQ4K.row_bytes(k);
    let w_data = w.data;
    let base = w_data.as_ptr();
    let mut r = start;

    while r + 4 <= end {
        let w_rows = unsafe {
            [
                base.add(r * row_stride),
                base.add((r + 1) * row_stride),
                base.add((r + 2) * row_stride),
                base.add((r + 3) * row_stride),
            ]
        };
        let mut t = 0usize;
        while t + 4 <= m {
            let x_tile = [
                &xq[t * blocks_per_row..(t + 1) * blocks_per_row],
                &xq[(t + 1) * blocks_per_row..(t + 2) * blocks_per_row],
                &xq[(t + 2) * blocks_per_row..(t + 3) * blocks_per_row],
                &xq[(t + 3) * blocks_per_row..(t + 4) * blocks_per_row],
            ];
            let vals = gemm_4x4_q4_k_act(x_tile, w_rows, simd);
            for (dt, row_vals) in vals.iter().enumerate() {
                let row_off = (t + dt) * n + r;
                for (j, &v) in row_vals.iter().enumerate() {
                    let b = bias.map_or(0.0, |bv| bv[r + j]);
                    unsafe {
                        *out_ptr.add(row_off + j) = v + b;
                    }
                }
            }
            t += 4;
        }
        while t < m {
            let xt = &xq[t * blocks_per_row..(t + 1) * blocks_per_row];
            let vals = gemv_4rows_q4_k_act(xt, w_rows[0], w_rows[1], w_rows[2], w_rows[3], simd);
            for (j, &v) in vals.iter().enumerate() {
                let b = bias.map_or(0.0, |bv| bv[r + j]);
                unsafe {
                    *out_ptr.add(t * n + r + j) = v + b;
                }
            }
            t += 1;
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
}

#[allow(clippy::too_many_arguments)]
fn eval_dense_rows(
    out_ptr: SyncMutPtr<f32>,
    x: &[f32],
    w: &TensorView<'_>,
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    start: usize,
    end: usize,
    simd: SimdLevel,
    has_f16c: bool,
) {
    let dtype = w.dtype;
    let row_stride = dtype.row_bytes(k);
    let w_data = w.data;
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
                    for (j, &v) in vals.iter().enumerate() {
                        let b = bias.map_or(0.0, |bv| bv[r + j]);
                        unsafe {
                            *out_ptr.add(t * n + r + j) = v + b;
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
                    for (j, &v) in vals.iter().enumerate() {
                        let b = bias.map_or(0.0, |bv| bv[r + j]);
                        unsafe {
                            *out_ptr.add(t * n + r + j) = v + b;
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
                    for (j, &v) in vals.iter().enumerate() {
                        let b = bias.map_or(0.0, |bv| bv[r + j]);
                        unsafe {
                            *out_ptr.add(t * n + r + j) = v + b;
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
                    for (j, &v) in vals.iter().enumerate() {
                        let b = bias.map_or(0.0, |bv| bv[r + j]);
                        unsafe {
                            *out_ptr.add(t * n + r + j) = v + b;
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
                    for (j, &v) in vals.iter().enumerate() {
                        let b = bias.map_or(0.0, |bv| bv[r + j]);
                        unsafe {
                            *out_ptr.add(t * n + r + j) = v + b;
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
    match simd {
        SimdLevel::Avx512Vnni => {
            return unsafe {
                match dtype {
                    DType::Q8_0 => {
                        crate::kernels::simd_x86::gemv_4rows_q8_0_q8_0_avx512vnni::<false>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    DType::GgmlQ8_0 => {
                        crate::kernels::simd_x86::gemv_4rows_q8_0_q8_0_avx512vnni::<true>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    DType::Q4_0 => {
                        crate::kernels::simd_x86::gemv_4rows_q4_0_q8_0_avx512vnni::<false>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    DType::GgmlQ4_0 => {
                        crate::kernels::simd_x86::gemv_4rows_q4_0_q8_0_avx512vnni::<true>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    _ => unreachable!(),
                }
            };
        }
        SimdLevel::Avx2Fma => {
            return unsafe {
                match dtype {
                    DType::Q8_0 => {
                        crate::kernels::simd_x86::gemv_4rows_q8_0_q8_0_avx2::<false>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    DType::GgmlQ8_0 => {
                        crate::kernels::simd_x86::gemv_4rows_q8_0_q8_0_avx2::<true>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    DType::Q4_0 => {
                        crate::kernels::simd_x86::gemv_4rows_q4_0_q8_0_avx2::<false>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    DType::GgmlQ4_0 => {
                        crate::kernels::simd_x86::gemv_4rows_q4_0_q8_0_avx2::<true>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    _ => unreachable!(),
                }
            };
        }
        _ => {}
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
                    DType::GgmlQ8_0 => {
                        crate::kernels::simd_arm::gemv_4rows_q8_0_q8_0_neon::<true>(
                            x, w0, w1, w2, w3,
                        )
                    }
                    DType::Q4_0 => crate::kernels::simd_arm::gemv_4rows_q4_0_q8_0_neon::<false>(
                        x, w0, w1, w2, w3,
                    ),
                    DType::GgmlQ4_0 => {
                        crate::kernels::simd_arm::gemv_4rows_q4_0_q8_0_neon::<true>(
                            x, w0, w1, w2, w3,
                        )
                    }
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
fn gemm_4x4_q8_0_act(
    x_rows: [&[BlockQ8_0Act]; 4],
    w_rows: [*const u8; 4],
    dtype: DType,
    simd: SimdLevel,
) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    match simd {
        SimdLevel::Avx512Vnni => {
            return unsafe {
                match dtype {
                    DType::Q8_0 => {
                        crate::kernels::simd_x86::gemm_4x4_q8_0_q8_0_avx512vnni::<false>(
                            x_rows, w_rows,
                        )
                    }
                    DType::GgmlQ8_0 => {
                        crate::kernels::simd_x86::gemm_4x4_q8_0_q8_0_avx512vnni::<true>(
                            x_rows, w_rows,
                        )
                    }
                    DType::Q4_0 => {
                        crate::kernels::simd_x86::gemm_4x4_q4_0_q8_0_avx512vnni::<false>(
                            x_rows, w_rows,
                        )
                    }
                    DType::GgmlQ4_0 => {
                        crate::kernels::simd_x86::gemm_4x4_q4_0_q8_0_avx512vnni::<true>(
                            x_rows, w_rows,
                        )
                    }
                    _ => unreachable!(),
                }
            };
        }
        SimdLevel::Avx2Fma => {
            return unsafe {
                match dtype {
                    DType::Q8_0 => {
                        crate::kernels::simd_x86::gemm_4x4_q8_0_q8_0_avx2::<false>(x_rows, w_rows)
                    }
                    DType::GgmlQ8_0 => {
                        crate::kernels::simd_x86::gemm_4x4_q8_0_q8_0_avx2::<true>(x_rows, w_rows)
                    }
                    DType::Q4_0 => {
                        crate::kernels::simd_x86::gemm_4x4_q4_0_q8_0_avx2::<false>(x_rows, w_rows)
                    }
                    DType::GgmlQ4_0 => {
                        crate::kernels::simd_x86::gemm_4x4_q4_0_q8_0_avx2::<true>(x_rows, w_rows)
                    }
                    _ => unreachable!(),
                }
            };
        }
        _ => {}
    }

    #[cfg(target_arch = "aarch64")]
    if simd == SimdLevel::NeonDotProd {
        return unsafe {
            match dtype {
                DType::Q8_0 => {
                    crate::kernels::simd_arm::gemm_4x4_q8_0_q8_0_dotprod::<false>(x_rows, w_rows)
                }
                DType::GgmlQ8_0 => {
                    crate::kernels::simd_arm::gemm_4x4_q8_0_q8_0_dotprod::<true>(x_rows, w_rows)
                }
                DType::Q4_0 => {
                    crate::kernels::simd_arm::gemm_4x4_q4_0_q8_0_dotprod::<false>(x_rows, w_rows)
                }
                DType::GgmlQ4_0 => {
                    crate::kernels::simd_arm::gemm_4x4_q4_0_q8_0_dotprod::<true>(x_rows, w_rows)
                }
                _ => unreachable!(),
            }
        };
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        out[t] = gemv_4rows_q8_0_act(
            x_rows[t], w_rows[0], w_rows[1], w_rows[2], w_rows[3], dtype, simd,
        );
    }
    out
}

#[inline]
fn dot_q8_0_act(x: &[BlockQ8_0Act], w_bytes: &[u8], dtype: DType, simd: SimdLevel) -> f32 {
    #[cfg(target_arch = "x86_64")]
    match simd {
        SimdLevel::Avx512Vnni => {
            return unsafe {
                match dtype {
                    DType::Q8_0 => {
                        crate::kernels::simd_x86::dot_q8_0_q8_0_avx512vnni::<false>(x, w_bytes)
                    }
                    DType::GgmlQ8_0 => {
                        crate::kernels::simd_x86::dot_q8_0_q8_0_avx512vnni::<true>(x, w_bytes)
                    }
                    DType::Q4_0 => {
                        crate::kernels::simd_x86::dot_q4_0_q8_0_avx512vnni::<false>(x, w_bytes)
                    }
                    DType::GgmlQ4_0 => {
                        crate::kernels::simd_x86::dot_q4_0_q8_0_avx512vnni::<true>(x, w_bytes)
                    }
                    _ => unreachable!(),
                }
            };
        }
        SimdLevel::Avx2Fma => {
            return unsafe {
                match dtype {
                    DType::Q8_0 => {
                        crate::kernels::simd_x86::dot_q8_0_q8_0_avx2::<false>(x, w_bytes)
                    }
                    DType::GgmlQ8_0 => {
                        crate::kernels::simd_x86::dot_q8_0_q8_0_avx2::<true>(x, w_bytes)
                    }
                    DType::Q4_0 => {
                        crate::kernels::simd_x86::dot_q4_0_q8_0_avx2::<false>(x, w_bytes)
                    }
                    DType::GgmlQ4_0 => {
                        crate::kernels::simd_x86::dot_q4_0_q8_0_avx2::<true>(x, w_bytes)
                    }
                    _ => unreachable!(),
                }
            };
        }
        _ => {}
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
fn gemm_4x4_q4_k_act(
    x_rows: [&[BlockQ8KAct]; 4],
    w_rows: [*const u8; 4],
    simd: SimdLevel,
) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    match simd {
        SimdLevel::Avx512Vnni => {
            return unsafe {
                crate::kernels::simd_x86::gemm_4x4_ggml_q4_k_q8_k_avx512vnni(x_rows, w_rows)
            };
        }
        SimdLevel::Avx2Fma => {
            return unsafe {
                crate::kernels::simd_x86::gemm_4x4_ggml_q4_k_q8_k_avx2(x_rows, w_rows)
            };
        }
        _ => {}
    }

    #[cfg(target_arch = "aarch64")]
    if simd == SimdLevel::NeonDotProd {
        return unsafe {
            crate::kernels::simd_arm::gemm_4x4_ggml_q4_k_q8_k_dotprod(x_rows, w_rows)
        };
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        out[t] = gemv_4rows_q4_k_act(
            x_rows[t], w_rows[0], w_rows[1], w_rows[2], w_rows[3], simd,
        );
    }
    out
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
    if let Ok(val) = std::env::var("MUSE_SIMD") {
        let v = val.trim().to_ascii_lowercase();
        if v == "scalar" || v == "none" || v == "0" {
            return (SimdLevel::Scalar, false);
        }
        #[cfg(target_arch = "aarch64")]
        if v == "neon" {
            return (SimdLevel::Neon, false);
        }
        #[cfg(target_arch = "x86_64")]
        if v == "avx2" && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return (SimdLevel::Avx2Fma, std::is_x86_feature_detected!("f16c"));
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let f16c = std::is_x86_feature_detected!("f16c");
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && f16c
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
