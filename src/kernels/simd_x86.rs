//! x86_64 AVX2+FMA / F16C / AVX-512 SIMD kernels with runtime CPU feature dispatch.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::kernels::scalar;
use crate::tensor::DType;

/// Horizontal sum of an `__m256` vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// AVX2+FMA dot product between two `f32` slices.
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(ap.add(i));
        let vb0 = _mm256_loadu_ps(bp.add(i));
        let va1 = _mm256_loadu_ps(ap.add(i + 8));
        let vb1 = _mm256_loadu_ps(bp.add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(ap.add(i));
        let vb = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

/// AVX2+FMA dot product between `f32` activation slice and raw `BF16` weight bytes.
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features are available and `w_bytes.len() >= x.len() * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_bf16_avx2(x: &[f32], w_bytes: &[u8]) -> f32 {
    let n = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let wp = w_bytes.as_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        let b0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
        let b1 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
        let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
        let x0 = _mm256_loadu_ps(xp.add(i));
        let x1 = _mm256_loadu_ps(xp.add(i + 8));
        acc0 = _mm256_fmadd_ps(x0, w0, acc0);
        acc1 = _mm256_fmadd_ps(x1, w1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let b0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
        let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        let x0 = _mm256_loadu_ps(xp.add(i));
        acc0 = _mm256_fmadd_ps(x0, w0, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
        sum += *xp.add(i) * f32::from_bits((bits as u32) << 16);
        i += 1;
    }
    sum
}

/// AVX2+FMA+F16C dot product between `f32` activation slice and raw `F16` weight bytes.
///
/// # Safety
/// Caller must verify `avx2`, `fma`, and `f16c` CPU features are available and `w_bytes.len() >= x.len() * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f16_avx2(x: &[f32], w_bytes: &[u8]) -> f32 {
    let n = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let wp = w_bytes.as_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        let h0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
        let h1 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
        let w0 = _mm256_cvtph_ps(h0);
        let w1 = _mm256_cvtph_ps(h1);
        let x0 = _mm256_loadu_ps(xp.add(i));
        let x1 = _mm256_loadu_ps(xp.add(i + 8));
        acc0 = _mm256_fmadd_ps(x0, w0, acc0);
        acc1 = _mm256_fmadd_ps(x1, w1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let h0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
        let w0 = _mm256_cvtph_ps(h0);
        let x0 = _mm256_loadu_ps(xp.add(i));
        acc0 = _mm256_fmadd_ps(x0, w0, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
        sum += *xp.add(i) * crate::tensor::f16_to_f32(bits);
        i += 1;
    }
    sum
}

/// AVX2+FMA 4-row unrolled GEMV for `F32` weights (reuses activation loads across 4 rows).
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features and that each `w0..w3` points to `x.len()` readable `f32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_4rows_f32_avx2(
    x: &[f32],
    w0: *const f32,
    w1: *const f32,
    w2: *const f32,
    w3: *const f32,
) -> [f32; 4] {
    let n = x.len();
    let xp = x.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx = _mm256_loadu_ps(xp.add(i));
        a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0.add(i)), a0);
        a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w1.add(i)), a1);
        a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w2.add(i)), a2);
        a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w3.add(i)), a3);
        i += 8;
    }
    let mut s0 = hsum256_ps(a0);
    let mut s1 = hsum256_ps(a1);
    let mut s2 = hsum256_ps(a2);
    let mut s3 = hsum256_ps(a3);
    while i < n {
        let xv = *xp.add(i);
        s0 += xv * *w0.add(i);
        s1 += xv * *w1.add(i);
        s2 += xv * *w2.add(i);
        s3 += xv * *w3.add(i);
        i += 1;
    }
    [s0, s1, s2, s3]
}

/// AVX2+FMA 4-row unrolled GEMV for `BF16` weights.
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features and that each `w0..w3` points to `x.len() * 2` readable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_4rows_bf16_avx2(
    x: &[f32],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let n = x.len();
    let xp = x.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx = _mm256_loadu_ps(xp.add(i));
        let off = i * 2;
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w0.add(off) as *const __m128i)),
            16,
        ));
        let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w1.add(off) as *const __m128i)),
            16,
        ));
        let f2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w2.add(off) as *const __m128i)),
            16,
        ));
        let f3 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w3.add(off) as *const __m128i)),
            16,
        ));
        a0 = _mm256_fmadd_ps(vx, f0, a0);
        a1 = _mm256_fmadd_ps(vx, f1, a1);
        a2 = _mm256_fmadd_ps(vx, f2, a2);
        a3 = _mm256_fmadd_ps(vx, f3, a3);
        i += 8;
    }
    let mut s0 = hsum256_ps(a0);
    let mut s1 = hsum256_ps(a1);
    let mut s2 = hsum256_ps(a2);
    let mut s3 = hsum256_ps(a3);
    while i < n {
        let xv = *xp.add(i);
        let off = i * 2;
        s0 += xv
            * f32::from_bits((u16::from_le_bytes([*w0.add(off), *w0.add(off + 1)]) as u32) << 16);
        s1 += xv
            * f32::from_bits((u16::from_le_bytes([*w1.add(off), *w1.add(off + 1)]) as u32) << 16);
        s2 += xv
            * f32::from_bits((u16::from_le_bytes([*w2.add(off), *w2.add(off + 1)]) as u32) << 16);
        s3 += xv
            * f32::from_bits((u16::from_le_bytes([*w3.add(off), *w3.add(off + 1)]) as u32) << 16);
        i += 1;
    }
    [s0, s1, s2, s3]
}

/// AVX2+FMA dot product between `f32` activation slice and raw `Q8_0` weight blocks.
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features are available, `x.len() % 32 == 0`,
/// and `w_bytes.len() >= (x.len() / 32) * 36`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_avx2(x: &[f32], w_bytes: &[u8]) -> f32 {
    let n_blocks = x.len() / 32;
    let xp = x.as_ptr();
    let wp = w_bytes.as_ptr();
    let mut total = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let blk = wp.add(b * 36);
        let scale = f32::from_le_bytes([*blk, *blk.add(1), *blk.add(2), *blk.add(3)]);
        let qp = blk.add(4);
        let xbase = xp.add(b * 32);

        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qp as *const __m128i)));
        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            qp.add(8) as *const __m128i
        )));
        let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            qp.add(16) as *const __m128i
        )));
        let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            qp.add(24) as *const __m128i
        )));

        let mut acc = _mm256_mul_ps(_mm256_loadu_ps(xbase), q0);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(8)), q1, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(16)), q2, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(24)), q3, acc);

        total = _mm256_fmadd_ps(_mm256_set1_ps(scale), acc, total);
    }
    hsum256_ps(total)
}

/// AVX2+FMA dot product between `f32` activation slice and raw `Q4_0` weight blocks.
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features are available, `x.len() % 32 == 0`,
/// and `w_bytes.len() >= (x.len() / 32) * 20`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_0_avx2(x: &[f32], w_bytes: &[u8]) -> f32 {
    let n_blocks = x.len() / 32;
    let xp = x.as_ptr();
    let wp = w_bytes.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let mut total = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let blk = wp.add(b * 20);
        let scale = f32::from_le_bytes([*blk, *blk.add(1), *blk.add(2), *blk.add(3)]);
        let packed = _mm_loadu_si128(blk.add(4) as *const __m128i);
        let lo = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), eight);
        let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), eight);
        let bytes_0_15 = _mm_unpacklo_epi8(lo, hi);
        let bytes_16_31 = _mm_unpackhi_epi8(lo, hi);

        let xbase = xp.add(b * 32);
        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes_0_15));
        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes_0_15, 8)));
        let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes_16_31));
        let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes_16_31, 8)));

        let mut acc = _mm256_mul_ps(_mm256_loadu_ps(xbase), q0);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(8)), q1, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(16)), q2, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(24)), q3, acc);

        total = _mm256_fmadd_ps(_mm256_set1_ps(scale), acc, total);
    }
    hsum256_ps(total)
}

/// AVX2+FMA dot product between `f32` activation slice and GGML `Q8_0` weight blocks (34B / 32 elems).
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features are available, `x.len() % 32 == 0`,
/// and `w_bytes.len() >= (x.len() / 32) * 34`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_ggml_q8_0_avx2(x: &[f32], w_bytes: &[u8]) -> f32 {
    let n_blocks = x.len() / 32;
    let xp = x.as_ptr();
    let wp = w_bytes.as_ptr();
    let mut total = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let blk = wp.add(b * 34);
        let scale = crate::tensor::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qp = blk.add(2);
        let xbase = xp.add(b * 32);

        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qp as *const __m128i)));
        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            qp.add(8) as *const __m128i
        )));
        let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            qp.add(16) as *const __m128i
        )));
        let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            qp.add(24) as *const __m128i
        )));

        let mut acc = _mm256_mul_ps(_mm256_loadu_ps(xbase), q0);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(8)), q1, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(16)), q2, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(24)), q3, acc);

        total = _mm256_fmadd_ps(_mm256_set1_ps(scale), acc, total);
    }
    hsum256_ps(total)
}

/// AVX2+FMA dot product between `f32` activation slice and GGML `Q4_0` weight blocks (18B / 32 elems).
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features are available, `x.len() % 32 == 0`,
/// and `w_bytes.len() >= (x.len() / 32) * 18`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_ggml_q4_0_avx2(x: &[f32], w_bytes: &[u8]) -> f32 {
    let n_blocks = x.len() / 32;
    let xp = x.as_ptr();
    let wp = w_bytes.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let mut total = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let blk = wp.add(b * 18);
        let scale = crate::tensor::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let packed = _mm_loadu_si128(blk.add(2) as *const __m128i);
        // GGML Q4_0 split-half layout: low nibbles are elems 0..16, high nibbles are elems 16..32
        let lo = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), eight);
        let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), eight);

        let xbase = xp.add(b * 32);
        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));

        let mut acc = _mm256_mul_ps(_mm256_loadu_ps(xbase), q0);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(8)), q1, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(16)), q2, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xbase.add(24)), q3, acc);

        total = _mm256_fmadd_ps(_mm256_set1_ps(scale), acc, total);
    }
    hsum256_ps(total)
}

/// AVX2+FMA dot product between `f32` activation slice and GGML `Q4_K` super-blocks (144B / 256 elems).
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features are available, `x.len() % 256 == 0`,
/// and `w_bytes.len() >= (x.len() / 256) * 144`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_ggml_q4_k_avx2(x: &[f32], w_bytes: &[u8]) -> f32 {
    let n_blocks = x.len() / 256;
    let xp = x.as_ptr();
    let wp = w_bytes.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);
    let mut total = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let blk = wp.add(b * 144);
        let d = crate::tensor::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let dmin = crate::tensor::f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qs = blk.add(16);
        let xblk = xp.add(b * 256);

        for c in 0..4 {
            let (sc0, m0) = crate::tensor::ggml_k4_scale_min(2 * c, scales);
            let (sc1, m1) = crate::tensor::ggml_k4_scale_min(2 * c + 1, scales);
            let vd1 = _mm256_set1_ps(d * sc0 as f32);
            let vmin1 = _mm256_set1_ps(dmin * m0 as f32);
            let vd2 = _mm256_set1_ps(d * sc1 as f32);
            let vmin2 = _mm256_set1_ps(dmin * m1 as f32);

            let qptr = qs.add(c * 32);
            let q_lo_16 = _mm_loadu_si128(qptr as *const __m128i);
            let q_hi_16 = _mm_loadu_si128(qptr.add(16) as *const __m128i);

            let lo0 = _mm_and_si128(q_lo_16, mask_lo);
            let lo1 = _mm_and_si128(q_hi_16, mask_lo);
            let hi0 = _mm_and_si128(_mm_srli_epi16(q_lo_16, 4), mask_lo);
            let hi1 = _mm_and_si128(_mm_srli_epi16(q_hi_16, 4), mask_lo);

            let xc = xblk.add(c * 64);
            // First 32 elements (low nibbles)
            let x0 = _mm256_loadu_ps(xc);
            let x1 = _mm256_loadu_ps(xc.add(8));
            let x2 = _mm256_loadu_ps(xc.add(16));
            let x3 = _mm256_loadu_ps(xc.add(24));
            let mut acc0 = _mm256_mul_ps(x0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)));
            acc0 = _mm256_fmadd_ps(
                x1,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))),
                acc0,
            );
            acc0 = _mm256_fmadd_ps(x2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), acc0);
            acc0 = _mm256_fmadd_ps(
                x3,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))),
                acc0,
            );
            let xsum0 = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            total = _mm256_fmadd_ps(vd1, acc0, total);
            total = _mm256_fnmadd_ps(vmin1, xsum0, total);

            // Second 32 elements (high nibbles)
            let x4 = _mm256_loadu_ps(xc.add(32));
            let x5 = _mm256_loadu_ps(xc.add(40));
            let x6 = _mm256_loadu_ps(xc.add(48));
            let x7 = _mm256_loadu_ps(xc.add(56));
            let mut acc1 = _mm256_mul_ps(x4, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)));
            acc1 = _mm256_fmadd_ps(
                x5,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))),
                acc1,
            );
            acc1 = _mm256_fmadd_ps(x6, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), acc1);
            acc1 = _mm256_fmadd_ps(
                x7,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))),
                acc1,
            );
            let xsum1 = _mm256_add_ps(_mm256_add_ps(x4, x5), _mm256_add_ps(x6, x7));
            total = _mm256_fmadd_ps(vd2, acc1, total);
            total = _mm256_fnmadd_ps(vmin2, xsum1, total);
        }
    }
    hsum256_ps(total)
}

/// Dispatch helper for x86_64 dot product against raw weight bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn dot_bytes_x86(
    x: &[f32],
    w_bytes: &[u8],
    dtype: DType,
    has_avx2: bool,
    has_f16c: bool,
) -> f32 {
    if has_avx2 {
        match dtype {
            DType::F32 => {
                // SAFETY: `has_avx2` verified AVX2+FMA; `w_bytes` is at least `x.len()*4` bytes.
                unsafe {
                    if (w_bytes.as_ptr() as usize).is_multiple_of(4) {
                        let wf =
                            std::slice::from_raw_parts(w_bytes.as_ptr() as *const f32, x.len());
                        return dot_f32_avx2(x, wf);
                    }
                }
            }
            DType::BF16 => {
                // SAFETY: `has_avx2` verified AVX2+FMA.
                return unsafe { dot_bf16_avx2(x, w_bytes) };
            }
            DType::F16 if has_f16c => {
                // SAFETY: `has_avx2 && has_f16c` verified AVX2+FMA+F16C.
                return unsafe { dot_f16_avx2(x, w_bytes) };
            }
            DType::Q8_0 if x.len().is_multiple_of(32) => {
                // SAFETY: `has_avx2` verified AVX2+FMA and `x.len() % 32 == 0`.
                return unsafe { dot_q8_0_avx2(x, w_bytes) };
            }
            DType::Q4_0 if x.len().is_multiple_of(32) => {
                // SAFETY: `has_avx2` verified AVX2+FMA and `x.len() % 32 == 0`.
                return unsafe { dot_q4_0_avx2(x, w_bytes) };
            }
            DType::GgmlQ8_0 if x.len().is_multiple_of(32) => {
                // SAFETY: `has_avx2` verified AVX2+FMA and `x.len() % 32 == 0`.
                return unsafe { dot_ggml_q8_0_avx2(x, w_bytes) };
            }
            DType::GgmlQ4_0 if x.len().is_multiple_of(32) => {
                // SAFETY: `has_avx2` verified AVX2+FMA and `x.len() % 32 == 0`.
                return unsafe { dot_ggml_q4_0_avx2(x, w_bytes) };
            }
            DType::GgmlQ4K if x.len().is_multiple_of(256) => {
                // SAFETY: `has_avx2` verified AVX2+FMA and `x.len() % 256 == 0`.
                return unsafe { dot_ggml_q4_k_avx2(x, w_bytes) };
            }
            _ => {}
        }
    }
    scalar::dot_f32_bytes_scalar(x, w_bytes, dtype)
}

/// AVX2+FMA fused `dst[i] += scale * src[i]` (used in attention V accumulation).
///
/// # Safety
/// Caller must verify `avx2` and `fma` CPU features are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(dp.add(i));
        let vr = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, vr, vd));
        i += 8;
    }
    while i < n {
        *dp.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::tensor::{quantize_row_q4_0, quantize_row_q8_0};

    #[test]
    fn avx2_q8_and_q4_match_scalar() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let x: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.03).collect();
        let w: Vec<f32> = (0..128)
            .map(|i| (((i * 7) % 128) as f32 - 64.0) * 0.02)
            .collect();

        let mut q8 = vec![0u8; DType::Q8_0.row_bytes(128)];
        quantize_row_q8_0(&w, &mut q8);
        let s8 = scalar::dot_f32_bytes_scalar(&x, &q8, DType::Q8_0);
        let v8 = unsafe { dot_q8_0_avx2(&x, &q8) };
        assert!(
            (s8 - v8).abs() < 1e-5,
            "q8 mismatch: scalar={s8}, avx2={v8}"
        );

        let mut q4 = vec![0u8; DType::Q4_0.row_bytes(128)];
        quantize_row_q4_0(&w, &mut q4);
        let s4 = scalar::dot_f32_bytes_scalar(&x, &q4, DType::Q4_0);
        let v4 = unsafe { dot_q4_0_avx2(&x, &q4) };
        assert!(
            (s4 - v4).abs() < 1e-5,
            "q4 mismatch: scalar={s4}, avx2={v4}"
        );

        // F32 and BF16 AVX2 vs scalar
        let sf32 = scalar::dot_f32_scalar(&x, &w);
        let vf32 = unsafe { dot_f32_avx2(&x, &w) };
        assert!((sf32 - vf32).abs() < 1e-5);

        let mut bf16_bytes = Vec::with_capacity(w.len() * 2);
        for &val in &w {
            bf16_bytes.extend_from_slice(&crate::tensor::f32_to_bf16(val).to_le_bytes());
        }
        let sbf = scalar::dot_f32_bytes_scalar(&x, &bf16_bytes, DType::BF16);
        let vbf = unsafe { dot_bf16_avx2(&x, &bf16_bytes) };
        assert!((sbf - vbf).abs() < 1e-5);

        // GGML Q8_0 (34B) & GGML Q4_0 (18B) AVX2 vs scalar
        let mut gq8 = vec![0u8; 34];
        gq8[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
        for i in 0..32 {
            gq8[2 + i] = ((i as i8) - 16) as u8;
        }
        let sgq8 = scalar::dot_f32_bytes_scalar(&x[..32], &gq8, DType::GgmlQ8_0);
        let vgq8 = unsafe { dot_ggml_q8_0_avx2(&x[..32], &gq8) };
        assert!((sgq8 - vgq8).abs() < 1e-5);

        let mut gq4 = vec![0u8; 18];
        gq4[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for i in 0..16 {
            gq4[2 + i] = ((i as u8) & 0x0F) | (((15 - i as u8) & 0x0F) << 4);
        }
        let sgq4 = scalar::dot_f32_bytes_scalar(&x[..32], &gq4, DType::GgmlQ4_0);
        let vgq4 = unsafe { dot_ggml_q4_0_avx2(&x[..32], &gq4) };
        assert!((sgq4 - vgq4).abs() < 1e-5);

        // GGML Q4_K (144B / 256 elems) AVX2 vs scalar
        let x256: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.02).collect();
        let mut q4k = vec![0u8; 144];
        q4k[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        q4k[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
        for (i, b) in q4k[4..16].iter_mut().enumerate() {
            *b = ((i * 19 + 5) & 0xFF) as u8;
        }
        for (i, b) in q4k[16..144].iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let s4k = scalar::dot_f32_bytes_scalar(&x256, &q4k, DType::GgmlQ4K);
        let v4k = unsafe { dot_ggml_q4_k_avx2(&x256, &q4k) };
        assert!(
            (s4k - v4k).abs() < 1e-3,
            "q4_k mismatch: scalar={s4k}, avx2={v4k}"
        );
    }
}
