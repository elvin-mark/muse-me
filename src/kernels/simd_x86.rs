//! x86_64 AVX2+FMA / F16C / AVX-512 VNNI SIMD kernels with runtime CPU feature dispatch.
#![allow(clippy::missing_safety_doc)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::kernels::scalar;
#[cfg(target_arch = "x86_64")]
use crate::tensor::{f16_to_f32_fast, ggml_k4_scale_min, BlockQ8KAct, BlockQ8_0Act, DType};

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

/// Horizontal sum of 8 `i32` lanes in an `__m256i` vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0x01);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_scale_x86<const GGML: bool>(blk: *const u8) -> f32 {
    if GGML {
        f16_to_f32_fast(u16::from_le_bytes([*blk, *blk.add(1)]))
    } else {
        f32::from_le_bytes([*blk, *blk.add(1), *blk.add(2), *blk.add(3)])
    }
}

/// AVX2+FMA dot product between two `f32` slices.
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
        sum += *xp.add(i) * f16_to_f32_fast(bits);
        i += 1;
    }
    sum
}

/// AVX2+FMA 4-row unrolled GEMV for `F32` weights.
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

/// AVX2+FMA+F16C 4-row unrolled GEMV for `F16` weights.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_4rows_f16_avx2(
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
        a0 = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128(w0.add(off) as *const __m128i)), a0);
        a1 = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128(w1.add(off) as *const __m128i)), a1);
        a2 = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128(w2.add(off) as *const __m128i)), a2);
        a3 = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128(w3.add(off) as *const __m128i)), a3);
        i += 8;
    }
    let mut s0 = hsum256_ps(a0);
    let mut s1 = hsum256_ps(a1);
    let mut s2 = hsum256_ps(a2);
    let mut s3 = hsum256_ps(a3);
    while i < n {
        let xv = *xp.add(i);
        let off = i * 2;
        s0 += xv * f16_to_f32_fast(u16::from_le_bytes([*w0.add(off), *w0.add(off + 1)]));
        s1 += xv * f16_to_f32_fast(u16::from_le_bytes([*w1.add(off), *w1.add(off + 1)]));
        s2 += xv * f16_to_f32_fast(u16::from_le_bytes([*w2.add(off), *w2.add(off + 1)]));
        s3 += xv * f16_to_f32_fast(u16::from_le_bytes([*w3.add(off), *w3.add(off + 1)]));
        i += 1;
    }
    [s0, s1, s2, s3]
}

// ============================================================================
// Integer-SIMD Quantized-Activation Kernels (Q8_0 / Q8_K × Q8_0 / Q4_0 / Q4_K)
// ============================================================================

/// Signed×signed 32-byte `i8` dot product via `_mm256_sign_epi8` + `_mm256_maddubs_epi16`.
/// Overflow-free because `xb` is clamped to `[-127, 127]` (`128 * 127 * 2 = 32512 < 32767`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mul_sum_i8_pairs_avx2(w: __m256i, x: __m256i, ones: __m256i) -> __m256i {
    let aw = _mm256_sign_epi8(w, w);
    let sx = _mm256_sign_epi8(x, w);
    let p16 = _mm256_maddubs_epi16(aw, sx);
    _mm256_madd_epi16(p16, ones)
}

/// Unsigned (`0..=15`) × signed (`-127..=127`) 32-byte dot product via `_mm256_maddubs_epi16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mul_sum_u4_i8_avx2(u4: __m256i, x: __m256i, ones: __m256i) -> __m256i {
    let p16 = _mm256_maddubs_epi16(u4, x);
    _mm256_madd_epi16(p16, ones)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_q4_0_u8_avx2<const GGML: bool>(ptr: *const u8, mask_lo: __m128i) -> __m256i {
    let packed = _mm_loadu_si128(ptr as *const __m128i);
    let lo = _mm_and_si128(packed, mask_lo);
    let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
    if GGML {
        _mm256_set_m128i(hi, lo)
    } else {
        let b0 = _mm_unpacklo_epi8(lo, hi);
        let b1 = _mm_unpackhi_epi8(lo, hi);
        _mm256_set_m128i(b1, b0)
    }
}

/// AVX2+FMA integer-SIMD dot product: `BlockQ8_0Act` against `.muse` or GGML `Q8_0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_q8_0_avx2<const GGML: bool>(x: &[BlockQ8_0Act], w_bytes: &[u8]) -> f32 {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let wp = w_bytes.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();

    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * blk_bytes);
        let d = _mm256_set1_ps(load_scale_x86::<GGML>(blk) * xb.scale);
        let vw = _mm256_loadu_si256(blk.add(q_off) as *const __m256i);
        let vx = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let q = _mm256_cvtepi32_ps(mul_sum_i8_pairs_avx2(vw, vx, ones));
        acc = _mm256_fmadd_ps(d, q, acc);
    }
    hsum256_ps(acc)
}

/// AVX2+FMA 4-row unrolled GEMV: `BlockQ8_0Act` against `.muse` or GGML `Q8_0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_4rows_q8_0_q8_0_avx2<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();

    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let vx = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let xs = xb.scale;

        let b0 = w0.add(off);
        a0 = _mm256_fmadd_ps(
            _mm256_set1_ps(load_scale_x86::<GGML>(b0) * xs),
            _mm256_cvtepi32_ps(mul_sum_i8_pairs_avx2(
                _mm256_loadu_si256(b0.add(q_off) as *const __m256i),
                vx,
                ones,
            )),
            a0,
        );

        let b1 = w1.add(off);
        a1 = _mm256_fmadd_ps(
            _mm256_set1_ps(load_scale_x86::<GGML>(b1) * xs),
            _mm256_cvtepi32_ps(mul_sum_i8_pairs_avx2(
                _mm256_loadu_si256(b1.add(q_off) as *const __m256i),
                vx,
                ones,
            )),
            a1,
        );

        let b2 = w2.add(off);
        a2 = _mm256_fmadd_ps(
            _mm256_set1_ps(load_scale_x86::<GGML>(b2) * xs),
            _mm256_cvtepi32_ps(mul_sum_i8_pairs_avx2(
                _mm256_loadu_si256(b2.add(q_off) as *const __m256i),
                vx,
                ones,
            )),
            a2,
        );

        let b3 = w3.add(off);
        a3 = _mm256_fmadd_ps(
            _mm256_set1_ps(load_scale_x86::<GGML>(b3) * xs),
            _mm256_cvtepi32_ps(mul_sum_i8_pairs_avx2(
                _mm256_loadu_si256(b3.add(q_off) as *const __m256i),
                vx,
                ones,
            )),
            a3,
        );
    }
    [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)]
}

/// AVX2+FMA integer-SIMD dot product: `BlockQ8_0Act` against `.muse` or GGML `Q4_0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_0_q8_0_avx2<const GGML: bool>(x: &[BlockQ8_0Act], w_bytes: &[u8]) -> f32 {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let wp = w_bytes.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let mut bias_acc = 0.0f32;

    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * blk_bytes);
        let d = load_scale_x86::<GGML>(blk) * xb.scale;
        let vw = unpack_q4_0_u8_avx2::<GGML>(blk.add(q_off), mask_lo);
        let vx = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let q = _mm256_cvtepi32_ps(mul_sum_u4_i8_avx2(vw, vx, ones));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), q, acc);
        bias_acc -= d * (8 * xb.sum_q) as f32;
    }
    hsum256_ps(acc) + bias_acc
}

/// AVX2+FMA 4-row unrolled GEMV: `BlockQ8_0Act` against `.muse` or GGML `Q4_0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_4rows_q4_0_q8_0_avx2<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let mask_lo = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0_acc = 0.0f32;
    let mut b1_acc = 0.0f32;
    let mut b2_acc = 0.0f32;
    let mut b3_acc = 0.0f32;

    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let vx = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let xs = xb.scale;
        let bias = (8 * xb.sum_q) as f32;

        let p0 = w0.add(off);
        let d0 = load_scale_x86::<GGML>(p0) * xs;
        a0 = _mm256_fmadd_ps(
            _mm256_set1_ps(d0),
            _mm256_cvtepi32_ps(mul_sum_u4_i8_avx2(
                unpack_q4_0_u8_avx2::<GGML>(p0.add(q_off), mask_lo),
                vx,
                ones,
            )),
            a0,
        );
        b0_acc -= d0 * bias;

        let p1 = w1.add(off);
        let d1 = load_scale_x86::<GGML>(p1) * xs;
        a1 = _mm256_fmadd_ps(
            _mm256_set1_ps(d1),
            _mm256_cvtepi32_ps(mul_sum_u4_i8_avx2(
                unpack_q4_0_u8_avx2::<GGML>(p1.add(q_off), mask_lo),
                vx,
                ones,
            )),
            a1,
        );
        b1_acc -= d1 * bias;

        let p2 = w2.add(off);
        let d2 = load_scale_x86::<GGML>(p2) * xs;
        a2 = _mm256_fmadd_ps(
            _mm256_set1_ps(d2),
            _mm256_cvtepi32_ps(mul_sum_u4_i8_avx2(
                unpack_q4_0_u8_avx2::<GGML>(p2.add(q_off), mask_lo),
                vx,
                ones,
            )),
            a2,
        );
        b2_acc -= d2 * bias;

        let p3 = w3.add(off);
        let d3 = load_scale_x86::<GGML>(p3) * xs;
        a3 = _mm256_fmadd_ps(
            _mm256_set1_ps(d3),
            _mm256_cvtepi32_ps(mul_sum_u4_i8_avx2(
                unpack_q4_0_u8_avx2::<GGML>(p3.add(q_off), mask_lo),
                vx,
                ones,
            )),
            a3,
        );
        b3_acc -= d3 * bias;
    }
    [
        hsum256_ps(a0) + b0_acc,
        hsum256_ps(a1) + b1_acc,
        hsum256_ps(a2) + b2_acc,
        hsum256_ps(a3) + b3_acc,
    ]
}

/// Evaluate one GGML `Q4_K` super-block (144B) against `BlockQ8KAct` via AVX2 integer SIMD.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn q4_k_superblock_avx2(
    blk: *const u8,
    xb: &BlockQ8KAct,
    mask_lo: __m256i,
    ones: __m256i,
) -> f32 {
    let d = f16_to_f32_fast(u16::from_le_bytes([*blk, *blk.add(1)]));
    let dmin = f16_to_f32_fast(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
    let scales = std::slice::from_raw_parts(blk.add(4), 12);
    let qs = blk.add(16);
    let xp = xb.qs.as_ptr();

    let mut acc_i32 = _mm256_setzero_si256();
    let mut sum_min = 0i32;

    for c in 0..4 {
        let (sc0, m0) = ggml_k4_scale_min(2 * c, scales);
        let (sc1, m1) = ggml_k4_scale_min(2 * c + 1, scales);
        sum_min += m0 as i32 * xb.bsums[2 * c] as i32 + m1 as i32 * xb.bsums[2 * c + 1] as i32;

        let q32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
        let lo32 = _mm256_and_si256(q32, mask_lo);
        let hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);

        let xc = xp.add(c * 64);
        let qx0 = _mm256_loadu_si256(xc as *const __m256i);
        let qx1 = _mm256_loadu_si256(xc.add(32) as *const __m256i);

        let p0 = mul_sum_u4_i8_avx2(lo32, qx0, ones);
        let p1 = mul_sum_u4_i8_avx2(hi32, qx1, ones);

        acc_i32 = _mm256_add_epi32(acc_i32, _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc0 as i32)));
        acc_i32 = _mm256_add_epi32(acc_i32, _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc1 as i32)));
    }
    let sum_pos = hsum256_epi32(acc_i32);
    xb.scale * (d * sum_pos as f32 - dmin * sum_min as f32)
}

/// AVX2+FMA integer-SIMD dot product: `BlockQ8KAct` against GGML `Q4_K`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_ggml_q4_k_q8_k_avx2(x: &[BlockQ8KAct], w_bytes: &[u8]) -> f32 {
    let wp = w_bytes.as_ptr();
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut sum = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        sum += q4_k_superblock_avx2(wp.add(b * 144), xb, mask_lo, ones);
    }
    sum
}

/// AVX2+FMA 4-row unrolled GEMV: `BlockQ8KAct` against GGML `Q4_K`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_4rows_ggml_q4_k_q8_k_avx2(
    x: &[BlockQ8KAct],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let off = b * 144;
        s0 += q4_k_superblock_avx2(w0.add(off), xb, mask_lo, ones);
        s1 += q4_k_superblock_avx2(w1.add(off), xb, mask_lo, ones);
        s2 += q4_k_superblock_avx2(w2.add(off), xb, mask_lo, ones);
        s3 += q4_k_superblock_avx2(w3.add(off), xb, mask_lo, ones);
    }
    [s0, s1, s2, s3]
}

/// AVX-512 VNNI super-block dot product for GGML `Q4_K` using `_mm512_dpbusd_epi32` (64 MACs/inst).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn q4_k_superblock_avx512vnni(blk: *const u8, xb: &BlockQ8KAct, mask_lo: __m256i) -> f32 {
    let d = f16_to_f32_fast(u16::from_le_bytes([*blk, *blk.add(1)]));
    let dmin = f16_to_f32_fast(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
    let scales = std::slice::from_raw_parts(blk.add(4), 12);
    let qs = blk.add(16);
    let xp = xb.qs.as_ptr();

    let mut acc512 = _mm512_setzero_si512();
    let zero512 = _mm512_setzero_si512();
    let mut sum_min = 0i32;

    for c in 0..4 {
        let (sc0, m0) = ggml_k4_scale_min(2 * c, scales);
        let (sc1, m1) = ggml_k4_scale_min(2 * c + 1, scales);
        sum_min += m0 as i32 * xb.bsums[2 * c] as i32 + m1 as i32 * xb.bsums[2 * c + 1] as i32;

        let q32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
        let lo32 = _mm256_and_si256(q32, mask_lo);
        let hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);
        let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32);
        let x512 = _mm512_loadu_si512(xp.add(c * 64) as *const __m512i);
        let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
        let sc512 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi32(sc0 as i32)),
            _mm256_set1_epi32(sc1 as i32),
        );
        acc512 = _mm512_add_epi32(acc512, _mm512_mullo_epi32(prod, sc512));
    }
    let sum_pos = _mm512_reduce_add_epi32(acc512);
    xb.scale * (d * sum_pos as f32 - dmin * sum_min as f32)
}

/// AVX-512 VNNI dot product: `BlockQ8KAct` against GGML `Q4_K`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn dot_ggml_q4_k_q8_k_avx512vnni(x: &[BlockQ8KAct], w_bytes: &[u8]) -> f32 {
    let wp = w_bytes.as_ptr();
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut sum = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        sum += q4_k_superblock_avx512vnni(wp.add(b * 144), xb, mask_lo);
    }
    sum
}

/// AVX-512 VNNI 4-row unrolled GEMV: `BlockQ8KAct` against GGML `Q4_K`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_4rows_ggml_q4_k_q8_k_avx512vnni(
    x: &[BlockQ8KAct],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let off = b * 144;
        s0 += q4_k_superblock_avx512vnni(w0.add(off), xb, mask_lo);
        s1 += q4_k_superblock_avx512vnni(w1.add(off), xb, mask_lo);
        s2 += q4_k_superblock_avx512vnni(w2.add(off), xb, mask_lo);
        s3 += q4_k_superblock_avx512vnni(w3.add(off), xb, mask_lo);
    }
    [s0, s1, s2, s3]
}

/// Dispatch helper for x86_64 dense dot product against raw weight bytes.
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
            DType::F32 => unsafe {
                if (w_bytes.as_ptr() as usize).is_multiple_of(4) {
                    let wf = std::slice::from_raw_parts(w_bytes.as_ptr() as *const f32, x.len());
                    return dot_f32_avx2(x, wf);
                }
            },
            DType::BF16 => return unsafe { dot_bf16_avx2(x, w_bytes) },
            DType::F16 if has_f16c => return unsafe { dot_f16_avx2(x, w_bytes) },
            _ => {}
        }
    }
    scalar::dot_f32_bytes_scalar(x, w_bytes, dtype)
}

/// AVX2+FMA fused `dst[i] += scale * src[i]` (used in attention V accumulation).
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
    use crate::tensor::{
        quantize_activations_q8_0, quantize_activations_q8_k, quantize_row_q4_0, quantize_row_q8_0,
    };

    #[test]
    fn avx2_and_vnni_quantized_match_scalar() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.025).collect();
        let w: Vec<f32> = (0..256)
            .map(|i| (((i * 7) % 256) as f32 - 128.0) * 0.02)
            .collect();

        let mut xq8 = vec![BlockQ8_0Act::default(); 8];
        quantize_activations_q8_0(&x, &mut xq8);
        let mut xqk = vec![BlockQ8KAct::default(); 1];
        quantize_activations_q8_k(&x, &mut xqk);

        let mut q8 = vec![0u8; DType::Q8_0.row_bytes(256)];
        quantize_row_q8_0(&w, &mut q8);
        let s8 = scalar::dot_q8_0_q8_0_scalar::<false>(&xq8, &q8);
        let v8 = unsafe { dot_q8_0_q8_0_avx2::<false>(&xq8, &q8) };
        assert!((s8 - v8).abs() < 1e-4, "q8: {s8} vs {v8}");

        let mut q4 = vec![0u8; DType::Q4_0.row_bytes(256)];
        quantize_row_q4_0(&w, &mut q4);
        let s4 = scalar::dot_q4_0_q8_0_scalar::<false>(&xq8, &q4);
        let v4 = unsafe { dot_q4_0_q8_0_avx2::<false>(&xq8, &q4) };
        assert!((s4 - v4).abs() < 1e-4, "q4: {s4} vs {v4}");

        let mut q4k = vec![0u8; 144];
        q4k[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q4k[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        for (i, b) in q4k[4..16].iter_mut().enumerate() {
            *b = ((i * 19 + 5) & 0xFF) as u8;
        }
        for (i, b) in q4k[16..144].iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let s4k = scalar::dot_ggml_q4_k_q8_k_scalar(&xqk, &q4k);
        let v4k = unsafe { dot_ggml_q4_k_q8_k_avx2(&xqk, &q4k) };
        assert!((s4k - v4k).abs() < 1e-3, "q4k: {s4k} vs {v4k}");

        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            let v512 = unsafe { dot_ggml_q4_k_q8_k_avx512vnni(&xqk, &q4k) };
            assert!((s4k - v512).abs() < 1e-3, "q4k avx512vnni: {s4k} vs {v512}");
        }
    }
}
