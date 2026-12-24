//! AVX2 + FMA + F16C dense and integer-SIMD quantized kernels (`x86_64`).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::core::tensor::{f16_to_f32_fast, unpack_q4_k_scales_mins, BlockQ8KAct, BlockQ8_0Act};
#[cfg(target_arch = "x86_64")]
use super::{dot8_u8_i16, hsum256_ps, load_scale_x86};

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
// Integer-SIMD Quantized-Activation Kernels (AVX2+FMA)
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
pub(super) unsafe fn unpack_q4_0_u8_avx2<const GGML: bool>(ptr: *const u8, mask_lo: __m128i) -> __m256i {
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

/// AVX2+FMA 4-row × 4-token tiled prefill GEMM: unpacks each `Q8_0` block once for 4 tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_4x4_q8_0_q8_0_avx2<const GGML: bool>(
    x_rows: [&[BlockQ8_0Act]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let ones = _mm256_set1_epi16(1);
    let nb = x_rows[0].len();
    let mut acc = [[_mm256_setzero_ps(); 4]; 4];

    for b in 0..nb {
        let off = b * blk_bytes;
        let vx = [
            _mm256_loadu_si256(x_rows[0][b].qs.as_ptr() as *const __m256i),
            _mm256_loadu_si256(x_rows[1][b].qs.as_ptr() as *const __m256i),
            _mm256_loadu_si256(x_rows[2][b].qs.as_ptr() as *const __m256i),
            _mm256_loadu_si256(x_rows[3][b].qs.as_ptr() as *const __m256i),
        ];
        let xs = [
            x_rows[0][b].scale,
            x_rows[1][b].scale,
            x_rows[2][b].scale,
            x_rows[3][b].scale,
        ];
        for r in 0..4 {
            let blk = w_rows[r].add(off);
            let dw = load_scale_x86::<GGML>(blk);
            let vw = _mm256_loadu_si256(blk.add(q_off) as *const __m256i);
            let aw = _mm256_sign_epi8(vw, vw);
            for t in 0..4 {
                let sx = _mm256_sign_epi8(vx[t], vw);
                let q = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
                acc[t][r] = _mm256_fmadd_ps(_mm256_set1_ps(dw * xs[t]), q, acc[t][r]);
            }
        }
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = hsum256_ps(acc[t][r]);
        }
    }
    out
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

/// AVX2+FMA 4-row × 4-token tiled prefill GEMM: unpacks each `Q4_0` block once for 4 tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_4x4_q4_0_q8_0_avx2<const GGML: bool>(
    x_rows: [&[BlockQ8_0Act]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let mask_lo = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let nb = x_rows[0].len();
    let mut acc = [[_mm256_setzero_ps(); 4]; 4];
    let mut bacc = [[0.0f32; 4]; 4];

    for b in 0..nb {
        let off = b * blk_bytes;
        let vx = [
            _mm256_loadu_si256(x_rows[0][b].qs.as_ptr() as *const __m256i),
            _mm256_loadu_si256(x_rows[1][b].qs.as_ptr() as *const __m256i),
            _mm256_loadu_si256(x_rows[2][b].qs.as_ptr() as *const __m256i),
            _mm256_loadu_si256(x_rows[3][b].qs.as_ptr() as *const __m256i),
        ];
        let xs = [
            x_rows[0][b].scale,
            x_rows[1][b].scale,
            x_rows[2][b].scale,
            x_rows[3][b].scale,
        ];
        let xbias = [
            (8 * x_rows[0][b].sum_q) as f32,
            (8 * x_rows[1][b].sum_q) as f32,
            (8 * x_rows[2][b].sum_q) as f32,
            (8 * x_rows[3][b].sum_q) as f32,
        ];
        for r in 0..4 {
            let blk = w_rows[r].add(off);
            let dw = load_scale_x86::<GGML>(blk);
            let vw = unpack_q4_0_u8_avx2::<GGML>(blk.add(q_off), mask_lo);
            for t in 0..4 {
                let d = dw * xs[t];
                let q = _mm256_cvtepi32_ps(mul_sum_u4_i8_avx2(vw, vx[t], ones));
                acc[t][r] = _mm256_fmadd_ps(_mm256_set1_ps(d), q, acc[t][r]);
                bacc[t][r] -= d * xbias[t];
            }
        }
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = hsum256_ps(acc[t][r]) + bacc[t][r];
        }
    }
    out
}

/// AVX2+FMA integer-SIMD dot product: `BlockQ8KAct` against GGML `Q4_K` with deferred horizontal reduction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_ggml_q4_k_q8_k_avx2(x: &[BlockQ8KAct], w_bytes: &[u8]) -> f32 {
    let wp = w_bytes.as_ptr();
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut facc = _mm256_setzero_ps();
    let mut bacc = 0.0f32;

    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * 144);
        let d = f16_to_f32_fast((blk as *const u16).read_unaligned().to_le());
        let dmin = f16_to_f32_fast((blk.add(2) as *const u16).read_unaligned().to_le());
        let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
        let sum_min = dot8_u8_i16(&mn, &xb.bsums);
        bacc -= (xb.scale * dmin) * sum_min as f32;

        let qs = blk.add(16);
        let xp = xb.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for c in 0..4 {
            let q32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
            let lo32 = _mm256_and_si256(q32, mask_lo);
            let hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);
            let xc = xp.add(c * 64);
            let p0 = mul_sum_u4_i8_avx2(lo32, _mm256_loadu_si256(xc as *const __m256i), ones);
            let p1 = mul_sum_u4_i8_avx2(hi32, _mm256_loadu_si256(xc.add(32) as *const __m256i), ones);
            acc_i32 = _mm256_add_epi32(
                acc_i32,
                _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc[2 * c] as i32)),
            );
            acc_i32 = _mm256_add_epi32(
                acc_i32,
                _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc[2 * c + 1] as i32)),
            );
        }
        facc = _mm256_fmadd_ps(
            _mm256_set1_ps(xb.scale * d),
            _mm256_cvtepi32_ps(acc_i32),
            facc,
        );
    }
    hsum256_ps(facc) + bacc
}

/// AVX2+FMA fused 4-row GEMV: loads `BlockQ8KAct` once across all 4 rows and defers reduction.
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
    let rows = [w0, w1, w2, w3];
    let nb = x.len();
    let mut facc = [_mm256_setzero_ps(); 4];
    let mut bacc = [0.0f32; 4];

    for (b, xb) in x.iter().enumerate() {
        let off = b * 144;
        if b + 2 < nb {
            let pf_off = (b + 2) * 144;
            for &wp in &rows {
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off + 64) as *const i8);
            }
        }
        let xp = xb.qs.as_ptr();
        let xq = [
            _mm256_loadu_si256(xp as *const __m256i),
            _mm256_loadu_si256(xp.add(32) as *const __m256i),
            _mm256_loadu_si256(xp.add(64) as *const __m256i),
            _mm256_loadu_si256(xp.add(96) as *const __m256i),
            _mm256_loadu_si256(xp.add(128) as *const __m256i),
            _mm256_loadu_si256(xp.add(160) as *const __m256i),
            _mm256_loadu_si256(xp.add(192) as *const __m256i),
            _mm256_loadu_si256(xp.add(224) as *const __m256i),
        ];

        for r in 0..4 {
            let blk = rows[r].add(off);
            let d = f16_to_f32_fast((blk as *const u16).read_unaligned().to_le());
            let dmin = f16_to_f32_fast((blk.add(2) as *const u16).read_unaligned().to_le());
            let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
            bacc[r] -= (xb.scale * dmin) * dot8_u8_i16(&mn, &xb.bsums) as f32;

            let qs = blk.add(16);
            let mut acc_i32 = _mm256_setzero_si256();
            for c in 0..4 {
                let q32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
                let lo32 = _mm256_and_si256(q32, mask_lo);
                let hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);
                let p0 = mul_sum_u4_i8_avx2(lo32, xq[2 * c], ones);
                let p1 = mul_sum_u4_i8_avx2(hi32, xq[2 * c + 1], ones);
                acc_i32 = _mm256_add_epi32(
                    acc_i32,
                    _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc[2 * c] as i32)),
                );
                acc_i32 = _mm256_add_epi32(
                    acc_i32,
                    _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc[2 * c + 1] as i32)),
                );
            }
            facc[r] = _mm256_fmadd_ps(
                _mm256_set1_ps(xb.scale * d),
                _mm256_cvtepi32_ps(acc_i32),
                facc[r],
            );
        }
    }
    [
        hsum256_ps(facc[0]) + bacc[0],
        hsum256_ps(facc[1]) + bacc[1],
        hsum256_ps(facc[2]) + bacc[2],
        hsum256_ps(facc[3]) + bacc[3],
    ]
}

/// AVX2+FMA 4-row × 4-token register-tiled prefill GEMM: unpacks each `Q4_K` super-block once for 4 tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_4x4_ggml_q4_k_q8_k_avx2(
    x_rows: [&[BlockQ8KAct]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let nb = x_rows[0].len();
    let mut facc = [[_mm256_setzero_ps(); 4]; 4];
    let mut bacc = [[0.0f32; 4]; 4];

    for b in 0..nb {
        let off = b * 144;
        if b + 2 < nb {
            let pf_off = (b + 2) * 144;
            for &wp in &w_rows {
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off + 64) as *const i8);
            }
        }
        let xb0 = &x_rows[0][b];
        let xb1 = &x_rows[1][b];
        let xb2 = &x_rows[2][b];
        let xb3 = &x_rows[3][b];
        let xbs = [xb0, xb1, xb2, xb3];

        for r in 0..4 {
            let blk = w_rows[r].add(off);
            let d = f16_to_f32_fast((blk as *const u16).read_unaligned().to_le());
            let dmin = f16_to_f32_fast((blk.add(2) as *const u16).read_unaligned().to_le());
            let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
            for t in 0..4 {
                bacc[t][r] -= (xbs[t].scale * dmin) * dot8_u8_i16(&mn, &xbs[t].bsums) as f32;
            }

            let qs = blk.add(16);
            let mut acc_i32 = [_mm256_setzero_si256(); 4];
            for c in 0..4 {
                let q32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
                let lo32 = _mm256_and_si256(q32, mask_lo);
                let hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);
                let vsc0 = _mm256_set1_epi32(sc[2 * c] as i32);
                let vsc1 = _mm256_set1_epi32(sc[2 * c + 1] as i32);
                let x_off = c * 64;
                for t in 0..4 {
                    let xc = xbs[t].qs.as_ptr().add(x_off);
                    let p0 = mul_sum_u4_i8_avx2(lo32, _mm256_loadu_si256(xc as *const __m256i), ones);
                    let p1 = mul_sum_u4_i8_avx2(
                        hi32,
                        _mm256_loadu_si256(xc.add(32) as *const __m256i),
                        ones,
                    );
                    acc_i32[t] = _mm256_add_epi32(acc_i32[t], _mm256_mullo_epi32(p0, vsc0));
                    acc_i32[t] = _mm256_add_epi32(acc_i32[t], _mm256_mullo_epi32(p1, vsc1));
                }
            }
            for t in 0..4 {
                facc[t][r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(xbs[t].scale * d),
                    _mm256_cvtepi32_ps(acc_i32[t]),
                    facc[t][r],
                );
            }
        }
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = hsum256_ps(facc[t][r]) + bacc[t][r];
        }
    }
    out
}

// ============================================================================
// AVX-512 VNNI + F16C Kernels (`Q4_K`, `Q8_0`, `Q4_0` — 64 MACs/instruction)
// ============================================================================

