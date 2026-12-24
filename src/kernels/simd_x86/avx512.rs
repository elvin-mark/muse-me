//! AVX-512 VNNI (`_mm512_dpbusd_epi32`) quantized kernels (`x86_64`).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::core::tensor::{unpack_q4_k_scales_mins, BlockQ8KAct, BlockQ8_0Act};
#[cfg(target_arch = "x86_64")]
use super::avx2::{
    dot_q4_0_q8_0_avx2, dot_q8_0_q8_0_avx2, gemm_4x4_q4_0_q8_0_avx2, gemm_4x4_q8_0_q8_0_avx2,
    gemv_4rows_q4_0_q8_0_avx2, gemv_4rows_q8_0_q8_0_avx2, unpack_q4_0_u8_avx2,
};
#[cfg(target_arch = "x86_64")]
use super::{dot8_u8_i16, load_f16_pair_f16c, load_scale_f16c};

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

