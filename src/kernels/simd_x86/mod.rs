//! x86_64 AVX2+FMA / F16C / AVX-512 VNNI SIMD kernels with runtime CPU feature dispatch.
//!
//! Includes fused 4-row quantized GEMV with deferred horizontal reductions, 4×4 multi-token
//! register-tiled quantized prefill GEMM, hardware F16C scale decoding, and AVX2 activation
//! quantization.
#![allow(clippy::missing_safety_doc, clippy::needless_range_loop)]

mod avx2;
mod avx512;

#[cfg(target_arch = "x86_64")]
pub use avx2::*;
#[cfg(target_arch = "x86_64")]
pub use avx512::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::kernels::scalar;
#[cfg(target_arch = "x86_64")]
use crate::core::tensor::{f16_to_f32_fast, BlockQ8KAct, BlockQ8_0Act, DType};

/// Horizontal sum of an `__m256` vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum256_ps(v: __m256) -> f32 {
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
pub(super) unsafe fn load_scale_x86<const GGML: bool>(blk: *const u8) -> f32 {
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
pub(super) unsafe fn load_scale_f16c<const GGML: bool>(blk: *const u8) -> f32 {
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
pub(super) unsafe fn load_f16_pair_f16c(blk: *const u8) -> (f32, f32) {
    let pair = (blk as *const i32).read_unaligned();
    let f = _mm_cvtph_ps(_mm_cvtsi32_si128(pair));
    let d = _mm_cvtss_f32(f);
    let dmin = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(f, f));
    (d, dmin)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn dot8_u8_i16(mn: &[u8; 8], bsums: &[i16; 8]) -> i32 {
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
/// Dispatch helper for x86_64 dense dot product against raw weight bytes.
#[cfg(target_arch = "x86_64")]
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
    use crate::core::tensor::{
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
