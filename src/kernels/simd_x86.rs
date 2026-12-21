//! x86_64 AVX2+FMA / F16C / AVX-512 VNNI SIMD kernels with runtime CPU feature dispatch.
//!
//! Includes fused 4-row quantized GEMV with deferred horizontal reductions, 4×4 multi-token
//! register-tiled quantized prefill GEMM, hardware F16C scale decoding, and AVX2 activation
//! quantization.
#![allow(clippy::missing_safety_doc, clippy::needless_range_loop)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::kernels::scalar;
#[cfg(target_arch = "x86_64")]
use crate::tensor::{
    f16_to_f32_fast, unpack_q4_k_scales_mins, BlockQ8KAct, BlockQ8_0Act, DType,
};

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

/// Horizontal max of an `__m256` vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehdup_ps(m128);
    let m2 = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, m2);
    _mm_cvtss_f32(_mm_max_ss(m2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_scale_x86<const GGML: bool>(blk: *const u8) -> f32 {
    if GGML {
        f16_to_f32_fast((blk as *const u16).read_unaligned().to_le())
    } else {
        f32::from_bits((blk as *const u32).read_unaligned().to_le())
    }
}

/// Hardware F16C single `f16` load -> `f32` (1 register instruction, zero memory LUT).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn load_scale_f16c<const GGML: bool>(blk: *const u8) -> f32 {
    if GGML {
        let h = (blk as *const u16).read_unaligned().to_le() as i32;
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)))
    } else {
        f32::from_bits((blk as *const u32).read_unaligned().to_le())
    }
}

/// Hardware F16C paired `(d, dmin)` load from bytes `0..4` of a GGML `Q4_K` super-block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn load_f16_pair_f16c(blk: *const u8) -> (f32, f32) {
    let pair = (blk as *const i32).read_unaligned();
    let f = _mm_cvtph_ps(_mm_cvtsi32_si128(pair));
    let d = _mm_cvtss_f32(f);
    let dmin = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(f, f));
    (d, dmin)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn dot8_u8_i16(mn: &[u8; 8], bsums: &[i16; 8]) -> i32 {
    (mn[0] as i32 * bsums[0] as i32 + mn[1] as i32 * bsums[1] as i32)
        + (mn[2] as i32 * bsums[2] as i32 + mn[3] as i32 * bsums[3] as i32)
        + (mn[4] as i32 * bsums[4] as i32 + mn[5] as i32 * bsums[5] as i32)
        + (mn[6] as i32 * bsums[6] as i32 + mn[7] as i32 * bsums[7] as i32)
}

// ============================================================================
// AVX2 Activation Quantization (`Q8_0` and `Q8_K`)
// ============================================================================

/// AVX2-accelerated quantization of 32-element blocks into `BlockQ8_0Act`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn quantize_activations_q8_0_avx2(src: &[f32], dst: &mut [BlockQ8_0Act]) {
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(dst.len(), src.len() / 32);
    let sign_mask = _mm256_set1_ps(-0.0);
    let vmin = _mm256_set1_ps(-127.0);
    let vmax = _mm256_set1_ps(127.0);
    let ones = _mm256_set1_epi16(1);
    let sp = src.as_ptr();

    for (b, out) in dst.iter_mut().enumerate() {
        let p = sp.add(b * 32);
        let x0 = _mm256_loadu_ps(p);
        let x1 = _mm256_loadu_ps(p.add(8));
        let x2 = _mm256_loadu_ps(p.add(16));
        let x3 = _mm256_loadu_ps(p.add(24));

        let m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1));
        let m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3));
        let amax = hmax256_ps(_mm256_max_ps(m01, m23));
        let scale = amax / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let vinv = _mm256_set1_ps(inv_scale);

        let q0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(x0, vinv))));
        let q1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(x1, vinv))));
        let q2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(x2, vinv))));
        let q3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(x3, vinv))));

        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
        let bytes = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
        _mm256_storeu_si256(out.qs.as_mut_ptr() as *mut __m256i, bytes);

        let sum16 = _mm256_add_epi16(p01, p23);
        out.sum_q = hsum256_epi32(_mm256_madd_epi16(sum16, ones));
        out.scale = scale;
    }
}

/// AVX2-accelerated quantization of 256-element super-blocks into `BlockQ8KAct`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn quantize_activations_q8_k_avx2(src: &[f32], dst: &mut [BlockQ8KAct]) {
    debug_assert_eq!(src.len() % 256, 0);
    debug_assert_eq!(dst.len(), src.len() / 256);
    let sign_mask = _mm256_set1_ps(-0.0);
    let vmin = _mm256_set1_ps(-127.0);
    let vmax = _mm256_set1_ps(127.0);
    let ones = _mm256_set1_epi16(1);
    let sp = src.as_ptr();

    for (b, out) in dst.iter_mut().enumerate() {
        let base = sp.add(b * 256);
        let mut mv0 = _mm256_setzero_ps();
        let mut mv1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i < 256 {
            mv0 = _mm256_max_ps(mv0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(base.add(i))));
            mv1 = _mm256_max_ps(
                mv1,
                _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(base.add(i + 8))),
            );
            i += 16;
        }
        let amax = hmax256_ps(_mm256_max_ps(mv0, mv1));
        let scale = amax / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let vinv = _mm256_set1_ps(inv_scale);

        for sb in 0..8 {
            let p = base.add(sb * 32);
            let q0 = _mm256_cvtps_epi32(_mm256_min_ps(
                vmax,
                _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(p), vinv)),
            ));
            let q1 = _mm256_cvtps_epi32(_mm256_min_ps(
                vmax,
                _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(p.add(8)), vinv)),
            ));
            let q2 = _mm256_cvtps_epi32(_mm256_min_ps(
                vmax,
                _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(p.add(16)), vinv)),
            ));
            let q3 = _mm256_cvtps_epi32(_mm256_min_ps(
                vmax,
                _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(p.add(24)), vinv)),
            ));

            let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
            let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
            let bytes = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
            _mm256_storeu_si256(out.qs.as_mut_ptr().add(sb * 32) as *mut __m256i, bytes);

            let sum16 = _mm256_add_epi16(p01, p23);
            out.bsums[sb] = hsum256_epi32(_mm256_madd_epi16(sum16, ones)) as i16;
        }
        out.scale = scale;
    }
}

// ============================================================================
// Dense Floating-Point Kernels (`F32`, `BF16`, `F16`)
// ============================================================================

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

/// AVX-512 VNNI + F16C dot product: `BlockQ8KAct` against GGML `Q4_K` with deferred reduction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn dot_ggml_q4_k_q8_k_avx512vnni(x: &[BlockQ8KAct], w_bytes: &[u8]) -> f32 {
    let wp = w_bytes.as_ptr();
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut facc = _mm512_setzero_ps();
    let mut bacc = 0.0f32;

    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * 144);
        let (d, dmin) = load_f16_pair_f16c(blk);
        let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
        bacc -= (xb.scale * dmin) * dot8_u8_i16(&mn, &xb.bsums) as f32;

        let qs = blk.add(16);
        let xp = xb.qs.as_ptr();
        let mut acc_i32 = zero512;
        for c in 0..4 {
            let q32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
            let lo32 = _mm256_and_si256(q32, mask_lo);
            let hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);
            let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32);
            let x512 = _mm512_loadu_si512(xp.add(c * 64) as *const __m512i);
            let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
            let sc512 = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * c] as i32)),
                _mm256_set1_epi32(sc[2 * c + 1] as i32),
            );
            acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(prod, sc512));
        }
        facc = _mm512_fmadd_ps(
            _mm512_set1_ps(xb.scale * d),
            _mm512_cvtepi32_ps(acc_i32),
            facc,
        );
    }
    _mm512_reduce_add_ps(facc) + bacc
}

/// AVX-512 VNNI + F16C fused 4-row GEMV for GGML `Q4_K`:
/// loads `x512[0..4]` once per super-block, decodes `(d, dmin)` via 1 F16C instruction,
/// unpacks scales via 3 `u32` bit-ops, and defers `_mm512_reduce_add_ps` to once per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn gemv_4rows_ggml_q4_k_q8_k_avx512vnni(
    x: &[BlockQ8KAct],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let rows = [w0, w1, w2, w3];
    let nb = x.len();
    let mut facc = [_mm512_setzero_ps(); 4];
    let mut bacc = [0.0f32; 4];

    for (b, xb) in x.iter().enumerate() {
        let off = b * 144;
        if b + 2 < nb {
            let pf_off = (b + 2) * 144;
            for &wp in &rows {
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off + 64) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off + 128) as *const i8);
            }
        }
        let xp = xb.qs.as_ptr();
        let x512 = [
            _mm512_loadu_si512(xp as *const __m512i),
            _mm512_loadu_si512(xp.add(64) as *const __m512i),
            _mm512_loadu_si512(xp.add(128) as *const __m512i),
            _mm512_loadu_si512(xp.add(192) as *const __m512i),
        ];

        for r in 0..4 {
            let blk = rows[r].add(off);
            let (d, dmin) = load_f16_pair_f16c(blk);
            let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
            bacc[r] -= (xb.scale * dmin) * dot8_u8_i16(&mn, &xb.bsums) as f32;

            let qs = blk.add(16);
            let mut acc_i32 = zero512;
            for c in 0..4 {
                let q32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
                let lo32 = _mm256_and_si256(q32, mask_lo);
                let hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);
                let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32);
                let prod = _mm512_dpbusd_epi32(zero512, w512, x512[c]);
                let sc512 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * c] as i32)),
                    _mm256_set1_epi32(sc[2 * c + 1] as i32),
                );
                acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(prod, sc512));
            }
            facc[r] = _mm512_fmadd_ps(
                _mm512_set1_ps(xb.scale * d),
                _mm512_cvtepi32_ps(acc_i32),
                facc[r],
            );
        }
    }

    [
        _mm512_reduce_add_ps(facc[0]) + bacc[0],
        _mm512_reduce_add_ps(facc[1]) + bacc[1],
        _mm512_reduce_add_ps(facc[2]) + bacc[2],
        _mm512_reduce_add_ps(facc[3]) + bacc[3],
    ]
}

/// AVX-512 VNNI + F16C 4-row × 4-token register-tiled prefill GEMM for GGML `Q4_K`:
/// unpacks each 144B weight super-block ONCE into ZMM registers and dots against 4 tokens in parallel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn gemm_4x4_ggml_q4_k_q8_k_avx512vnni(
    x_rows: [&[BlockQ8KAct]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let nb = x_rows[0].len();
    let mut facc = [[_mm512_setzero_ps(); 4]; 4];
    let mut bacc = [[0.0f32; 4]; 4];

    for b in 0..nb {
        let off = b * 144;
        if b + 2 < nb {
            let pf_off = (b + 2) * 144;
            for &wp in &w_rows {
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off + 64) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off + 128) as *const i8);
            }
        }
        let xbs = [&x_rows[0][b], &x_rows[1][b], &x_rows[2][b], &x_rows[3][b]];

        for r in 0..4 {
            let blk = w_rows[r].add(off);
            let (d, dmin) = load_f16_pair_f16c(blk);
            let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
            for t in 0..4 {
                bacc[t][r] -= (xbs[t].scale * dmin) * dot8_u8_i16(&mn, &xbs[t].bsums) as f32;
            }

            let qs = blk.add(16);
            let mut acc_i32 = [zero512; 4];
            for c in 0..4 {
                let q32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
                let lo32 = _mm256_and_si256(q32, mask_lo);
                let hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);
                let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32);
                let sc512 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * c] as i32)),
                    _mm256_set1_epi32(sc[2 * c + 1] as i32),
                );
                let x_off = c * 64;
                for t in 0..4 {
                    let x512 = _mm512_loadu_si512(xbs[t].qs.as_ptr().add(x_off) as *const __m512i);
                    let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
                    acc_i32[t] = _mm512_add_epi32(acc_i32[t], _mm512_mullo_epi32(prod, sc512));
                }
            }
            for t in 0..4 {
                facc[t][r] = _mm512_fmadd_ps(
                    _mm512_set1_ps(xbs[t].scale * d),
                    _mm512_cvtepi32_ps(acc_i32[t]),
                    facc[t][r],
                );
            }
        }
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = _mm512_reduce_add_ps(facc[t][r]) + bacc[t][r];
        }
    }
    out
}

/// Helper: combine two 256-bit `f32` scales into one 512-bit vector `[s0 x 8, s1 x 8]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
unsafe fn splat_pair_ps512(s0: f32, s1: f32) -> __m512 {
    let i0 = _mm256_castps_si256(_mm256_set1_ps(s0));
    let i1 = _mm256_castps_si256(_mm256_set1_ps(s1));
    _mm512_castsi512_ps(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(i0), i1))
}

/// AVX-512 VNNI + F16C dot product for `.muse` or GGML `Q8_0` (2 blocks = 64 elems/instruction).
///
/// Uses `u8_w = (w as u8) ^ 0x80 == w + 128` with `_mm512_dpbusd_epi32` and subtracts
/// `128 * xb.sum_q` using the precomputed block sum in `BlockQ8_0Act`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn dot_q8_0_q8_0_avx512vnni<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w_bytes: &[u8],
) -> f32 {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let wp = w_bytes.as_ptr();
    let nb = x.len();
    let zero512 = _mm512_setzero_si512();
    let bias128 = _mm512_set1_epi8(-128i8);
    let mut facc = _mm512_setzero_ps();
    let mut bacc = 0.0f32;
    let mut b = 0usize;

    while b + 2 <= nb {
        let xb0 = &x[b];
        let xb1 = &x[b + 1];
        let x512 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i)),
            _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i),
        );
        let p0 = wp.add(b * blk_bytes);
        let p1 = p0.add(blk_bytes);
        let d0 = load_scale_f16c::<GGML>(p0) * xb0.scale;
        let d1 = load_scale_f16c::<GGML>(p1) * xb1.scale;
        let w512 = _mm512_xor_si512(
            _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(p0.add(q_off) as *const __m256i)),
                _mm256_loadu_si256(p1.add(q_off) as *const __m256i),
            ),
            bias128,
        );
        let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
        facc = _mm512_fmadd_ps(splat_pair_ps512(d0, d1), _mm512_cvtepi32_ps(prod), facc);
        bacc -= d0 * (128 * xb0.sum_q) as f32 + d1 * (128 * xb1.sum_q) as f32;
        b += 2;
    }
    let mut sum = _mm512_reduce_add_ps(facc) + bacc;
    if b < nb {
        sum += dot_q8_0_q8_0_avx2::<GGML>(&x[b..], &w_bytes[b * blk_bytes..]);
    }
    sum
}

/// AVX-512 VNNI + F16C 4-row GEMV for `.muse` or GGML `Q8_0` (2 blocks = 64 elems/instruction).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn gemv_4rows_q8_0_q8_0_avx512vnni<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let rows = [w0, w1, w2, w3];
    let nb = x.len();
    let zero512 = _mm512_setzero_si512();
    let bias128 = _mm512_set1_epi8(-128i8);
    let mut facc = [_mm512_setzero_ps(); 4];
    let mut bacc = [0.0f32; 4];
    let mut b = 0usize;

    while b + 2 <= nb {
        let off = b * blk_bytes;
        if b + 6 <= nb {
            let pf_off = (b + 4) * blk_bytes;
            for &wp in &rows {
                _mm_prefetch::<_MM_HINT_T0>(wp.add(pf_off) as *const i8);
            }
        }
        let xb0 = &x[b];
        let xb1 = &x[b + 1];
        let x512 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i)),
            _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i),
        );
        let bias0 = (128 * xb0.sum_q) as f32;
        let bias1 = (128 * xb1.sum_q) as f32;

        for r in 0..4 {
            let p0 = rows[r].add(off);
            let p1 = p0.add(blk_bytes);
            let d0 = load_scale_f16c::<GGML>(p0) * xb0.scale;
            let d1 = load_scale_f16c::<GGML>(p1) * xb1.scale;
            let w512 = _mm512_xor_si512(
                _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_loadu_si256(p0.add(q_off) as *const __m256i)),
                    _mm256_loadu_si256(p1.add(q_off) as *const __m256i),
                ),
                bias128,
            );
            let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
            facc[r] = _mm512_fmadd_ps(splat_pair_ps512(d0, d1), _mm512_cvtepi32_ps(prod), facc[r]);
            bacc[r] -= d0 * bias0 + d1 * bias1;
        }
        b += 2;
    }

    let mut out = [
        _mm512_reduce_add_ps(facc[0]) + bacc[0],
        _mm512_reduce_add_ps(facc[1]) + bacc[1],
        _mm512_reduce_add_ps(facc[2]) + bacc[2],
        _mm512_reduce_add_ps(facc[3]) + bacc[3],
    ];
    if b < nb {
        let rem = gemv_4rows_q8_0_q8_0_avx2::<GGML>(
            &x[b..],
            w0.add(b * blk_bytes),
            w1.add(b * blk_bytes),
            w2.add(b * blk_bytes),
            w3.add(b * blk_bytes),
        );
        for r in 0..4 {
            out[r] += rem[r];
        }
    }
    out
}

/// AVX-512 VNNI + F16C 4-row × 4-token tiled prefill GEMM for `.muse` or GGML `Q8_0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn gemm_4x4_q8_0_q8_0_avx512vnni<const GGML: bool>(
    x_rows: [&[BlockQ8_0Act]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let nb = x_rows[0].len();
    let zero512 = _mm512_setzero_si512();
    let bias128 = _mm512_set1_epi8(-128i8);
    let mut facc = [[_mm512_setzero_ps(); 4]; 4];
    let mut bacc = [[0.0f32; 4]; 4];
    let mut b = 0usize;

    while b + 2 <= nb {
        let off = b * blk_bytes;
        let mut x512 = [zero512; 4];
        let mut xs0 = [0.0f32; 4];
        let mut xs1 = [0.0f32; 4];
        let mut xb0_sum = [0.0f32; 4];
        let mut xb1_sum = [0.0f32; 4];
        for t in 0..4 {
            let a = &x_rows[t][b];
            let c = &x_rows[t][b + 1];
            x512[t] = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(a.qs.as_ptr() as *const __m256i)),
                _mm256_loadu_si256(c.qs.as_ptr() as *const __m256i),
            );
            xs0[t] = a.scale;
            xs1[t] = c.scale;
            xb0_sum[t] = (128 * a.sum_q) as f32;
            xb1_sum[t] = (128 * c.sum_q) as f32;
        }

        for r in 0..4 {
            let p0 = w_rows[r].add(off);
            let p1 = p0.add(blk_bytes);
            let dw0 = load_scale_f16c::<GGML>(p0);
            let dw1 = load_scale_f16c::<GGML>(p1);
            let w512 = _mm512_xor_si512(
                _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_loadu_si256(p0.add(q_off) as *const __m256i)),
                    _mm256_loadu_si256(p1.add(q_off) as *const __m256i),
                ),
                bias128,
            );
            for t in 0..4 {
                let d0 = dw0 * xs0[t];
                let d1 = dw1 * xs1[t];
                let prod = _mm512_dpbusd_epi32(zero512, w512, x512[t]);
                facc[t][r] = _mm512_fmadd_ps(
                    splat_pair_ps512(d0, d1),
                    _mm512_cvtepi32_ps(prod),
                    facc[t][r],
                );
                bacc[t][r] -= d0 * xb0_sum[t] + d1 * xb1_sum[t];
            }
        }
        b += 2;
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = _mm512_reduce_add_ps(facc[t][r]) + bacc[t][r];
        }
    }
    if b < nb {
        let rem = gemm_4x4_q8_0_q8_0_avx2::<GGML>(
            [&x_rows[0][b..], &x_rows[1][b..], &x_rows[2][b..], &x_rows[3][b..]],
            [
                w_rows[0].add(b * blk_bytes),
                w_rows[1].add(b * blk_bytes),
                w_rows[2].add(b * blk_bytes),
                w_rows[3].add(b * blk_bytes),
            ],
        );
        for t in 0..4 {
            for r in 0..4 {
                out[t][r] += rem[t][r];
            }
        }
    }
    out
}

/// AVX-512 VNNI + F16C dot product for `.muse` or GGML `Q4_0` (2 blocks = 64 elems/instruction).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn dot_q4_0_q8_0_avx512vnni<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w_bytes: &[u8],
) -> f32 {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let wp = w_bytes.as_ptr();
    let nb = x.len();
    let mask_lo = _mm_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut facc = _mm512_setzero_ps();
    let mut bacc = 0.0f32;
    let mut b = 0usize;

    while b + 2 <= nb {
        let xb0 = &x[b];
        let xb1 = &x[b + 1];
        let x512 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i)),
            _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i),
        );
        let p0 = wp.add(b * blk_bytes);
        let p1 = p0.add(blk_bytes);
        let d0 = load_scale_f16c::<GGML>(p0) * xb0.scale;
        let d1 = load_scale_f16c::<GGML>(p1) * xb1.scale;
        let w512 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(unpack_q4_0_u8_avx2::<GGML>(p0.add(q_off), mask_lo)),
            unpack_q4_0_u8_avx2::<GGML>(p1.add(q_off), mask_lo),
        );
        let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
        facc = _mm512_fmadd_ps(splat_pair_ps512(d0, d1), _mm512_cvtepi32_ps(prod), facc);
        bacc -= d0 * (8 * xb0.sum_q) as f32 + d1 * (8 * xb1.sum_q) as f32;
        b += 2;
    }
    let mut sum = _mm512_reduce_add_ps(facc) + bacc;
    if b < nb {
        sum += dot_q4_0_q8_0_avx2::<GGML>(&x[b..], &w_bytes[b * blk_bytes..]);
    }
    sum
}

/// AVX-512 VNNI + F16C 4-row GEMV for `.muse` or GGML `Q4_0` (2 blocks = 64 elems/instruction).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn gemv_4rows_q4_0_q8_0_avx512vnni<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let rows = [w0, w1, w2, w3];
    let nb = x.len();
    let mask_lo = _mm_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut facc = [_mm512_setzero_ps(); 4];
    let mut bacc = [0.0f32; 4];
    let mut b = 0usize;

    while b + 2 <= nb {
        let off = b * blk_bytes;
        let xb0 = &x[b];
        let xb1 = &x[b + 1];
        let x512 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i)),
            _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i),
        );
        let bias0 = (8 * xb0.sum_q) as f32;
        let bias1 = (8 * xb1.sum_q) as f32;

        for r in 0..4 {
            let p0 = rows[r].add(off);
            let p1 = p0.add(blk_bytes);
            let d0 = load_scale_f16c::<GGML>(p0) * xb0.scale;
            let d1 = load_scale_f16c::<GGML>(p1) * xb1.scale;
            let w512 = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(unpack_q4_0_u8_avx2::<GGML>(p0.add(q_off), mask_lo)),
                unpack_q4_0_u8_avx2::<GGML>(p1.add(q_off), mask_lo),
            );
            let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
            facc[r] = _mm512_fmadd_ps(splat_pair_ps512(d0, d1), _mm512_cvtepi32_ps(prod), facc[r]);
            bacc[r] -= d0 * bias0 + d1 * bias1;
        }
        b += 2;
    }

    let mut out = [
        _mm512_reduce_add_ps(facc[0]) + bacc[0],
        _mm512_reduce_add_ps(facc[1]) + bacc[1],
        _mm512_reduce_add_ps(facc[2]) + bacc[2],
        _mm512_reduce_add_ps(facc[3]) + bacc[3],
    ];
    if b < nb {
        let rem = gemv_4rows_q4_0_q8_0_avx2::<GGML>(
            &x[b..],
            w0.add(b * blk_bytes),
            w1.add(b * blk_bytes),
            w2.add(b * blk_bytes),
            w3.add(b * blk_bytes),
        );
        for r in 0..4 {
            out[r] += rem[r];
        }
    }
    out
}

/// AVX-512 VNNI + F16C 4-row × 4-token tiled prefill GEMM for `.muse` or GGML `Q4_0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
pub unsafe fn gemm_4x4_q4_0_q8_0_avx512vnni<const GGML: bool>(
    x_rows: [&[BlockQ8_0Act]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let nb = x_rows[0].len();
    let mask_lo = _mm_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut facc = [[_mm512_setzero_ps(); 4]; 4];
    let mut bacc = [[0.0f32; 4]; 4];
    let mut b = 0usize;

    while b + 2 <= nb {
        let off = b * blk_bytes;
        let mut x512 = [zero512; 4];
        let mut xs0 = [0.0f32; 4];
        let mut xs1 = [0.0f32; 4];
        let mut xb0_sum = [0.0f32; 4];
        let mut xb1_sum = [0.0f32; 4];
        for t in 0..4 {
            let a = &x_rows[t][b];
            let c = &x_rows[t][b + 1];
            x512[t] = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(a.qs.as_ptr() as *const __m256i)),
                _mm256_loadu_si256(c.qs.as_ptr() as *const __m256i),
            );
            xs0[t] = a.scale;
            xs1[t] = c.scale;
            xb0_sum[t] = (8 * a.sum_q) as f32;
            xb1_sum[t] = (8 * c.sum_q) as f32;
        }

        for r in 0..4 {
            let p0 = w_rows[r].add(off);
            let p1 = p0.add(blk_bytes);
            let dw0 = load_scale_f16c::<GGML>(p0);
            let dw1 = load_scale_f16c::<GGML>(p1);
            let w512 = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(unpack_q4_0_u8_avx2::<GGML>(p0.add(q_off), mask_lo)),
                unpack_q4_0_u8_avx2::<GGML>(p1.add(q_off), mask_lo),
            );
            for t in 0..4 {
                let d0 = dw0 * xs0[t];
                let d1 = dw1 * xs1[t];
                let prod = _mm512_dpbusd_epi32(zero512, w512, x512[t]);
                facc[t][r] = _mm512_fmadd_ps(
                    splat_pair_ps512(d0, d1),
                    _mm512_cvtepi32_ps(prod),
                    facc[t][r],
                );
                bacc[t][r] -= d0 * xb0_sum[t] + d1 * xb1_sum[t];
            }
        }
        b += 2;
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = _mm512_reduce_add_ps(facc[t][r]) + bacc[t][r];
        }
    }
    if b < nb {
        let rem = gemm_4x4_q4_0_q8_0_avx2::<GGML>(
            [&x_rows[0][b..], &x_rows[1][b..], &x_rows[2][b..], &x_rows[3][b..]],
            [
                w_rows[0].add(b * blk_bytes),
                w_rows[1].add(b * blk_bytes),
                w_rows[2].add(b * blk_bytes),
                w_rows[3].add(b * blk_bytes),
            ],
        );
        for t in 0..4 {
            for r in 0..4 {
                out[t][r] += rem[t][r];
            }
        }
    }
    out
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
        let mut xq8_avx = vec![BlockQ8_0Act::default(); 8];
        unsafe { quantize_activations_q8_0_avx2(&x, &mut xq8_avx) };
        for (a, b) in xq8.iter().zip(xq8_avx.iter()) {
            assert!((a.scale - b.scale).abs() < 1e-6);
            for i in 0..32 {
                assert!((a.qs[i] as i32 - b.qs[i] as i32).abs() <= 1);
            }
        }

        let mut xqk = vec![BlockQ8KAct::default(); 1];
        quantize_activations_q8_k(&x, &mut xqk);
        let mut xqk_avx = vec![BlockQ8KAct::default(); 1];
        unsafe { quantize_activations_q8_k_avx2(&x, &mut xqk_avx) };
        assert!((xqk[0].scale - xqk_avx[0].scale).abs() < 1e-6);
        for i in 0..256 {
            assert!((xqk[0].qs[i] as i32 - xqk_avx[0].qs[i] as i32).abs() <= 1);
        }

        let mut q8 = vec![0u8; DType::Q8_0.row_bytes(256)];
        quantize_row_q8_0(&w, &mut q8);
        let s8 = scalar::dot_q8_0_q8_0_scalar::<false>(&xq8, &q8);
        let v8 = unsafe { dot_q8_0_q8_0_avx2::<false>(&xq8, &q8) };
        assert!((s8 - v8).abs() < 1e-4, "q8: {s8} vs {v8}");
        let m8 = unsafe {
            gemm_4x4_q8_0_q8_0_avx2::<false>(
                [&xq8, &xq8, &xq8, &xq8],
                [q8.as_ptr(); 4],
            )
        };
        assert!((s8 - m8[2][3]).abs() < 1e-4);

        let mut q4 = vec![0u8; DType::Q4_0.row_bytes(256)];
        quantize_row_q4_0(&w, &mut q4);
        let s4 = scalar::dot_q4_0_q8_0_scalar::<false>(&xq8, &q4);
        let v4 = unsafe { dot_q4_0_q8_0_avx2::<false>(&xq8, &q4) };
        assert!((s4 - v4).abs() < 1e-4, "q4: {s4} vs {v4}");
        let m4 = unsafe {
            gemm_4x4_q4_0_q8_0_avx2::<false>(
                [&xq8, &xq8, &xq8, &xq8],
                [q4.as_ptr(); 4],
            )
        };
        assert!((s4 - m4[1][2]).abs() < 1e-4);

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
        let tol4k = 1e-5 * s4k.abs().max(1.0);
        let v4k = unsafe { dot_ggml_q4_k_q8_k_avx2(&xqk, &q4k) };
        assert!((s4k - v4k).abs() <= tol4k, "q4k: {s4k} vs {v4k}");
        let m4k = unsafe {
            gemm_4x4_ggml_q4_k_q8_k_avx2([&xqk, &xqk, &xqk, &xqk], [q4k.as_ptr(); 4])
        };
        assert!((s4k - m4k[3][1]).abs() <= tol4k);

        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("f16c")
        {
            let v512 = unsafe { dot_ggml_q4_k_q8_k_avx512vnni(&xqk, &q4k) };
            assert!((s4k - v512).abs() <= tol4k, "q4k avx512vnni: {s4k} vs {v512}");
            let g512 = unsafe {
                gemv_4rows_ggml_q4_k_q8_k_avx512vnni(
                    &xqk,
                    q4k.as_ptr(),
                    q4k.as_ptr(),
                    q4k.as_ptr(),
                    q4k.as_ptr(),
                )
            };
            assert!((s4k - g512[3]).abs() <= tol4k);
            let m512 = unsafe {
                gemm_4x4_ggml_q4_k_q8_k_avx512vnni([&xqk, &xqk, &xqk, &xqk], [q4k.as_ptr(); 4])
            };
            assert!((s4k - m512[2][1]).abs() <= tol4k);

            let v8_512 = unsafe { dot_q8_0_q8_0_avx512vnni::<false>(&xq8, &q8) };
            assert!((s8 - v8_512).abs() < 1e-4, "q8 avx512vnni: {s8} vs {v8_512}");
            let m8_512 = unsafe {
                gemm_4x4_q8_0_q8_0_avx512vnni::<false>([&xq8, &xq8, &xq8, &xq8], [q8.as_ptr(); 4])
            };
            assert!((s8 - m8_512[3][2]).abs() < 1e-4);

            let v4_512 = unsafe { dot_q4_0_q8_0_avx512vnni::<false>(&xq8, &q4) };
            assert!((s4 - v4_512).abs() < 1e-4, "q4 avx512vnni: {s4} vs {v4_512}");
            let m4_512 = unsafe {
                gemm_4x4_q4_0_q8_0_avx512vnni::<false>([&xq8, &xq8, &xq8, &xq8], [q4.as_ptr(); 4])
            };
            assert!((s4 - m4_512[1][3]).abs() < 1e-4);
        }
    }
}
