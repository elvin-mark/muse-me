//! AArch64 NEON + optional `dotprod` SIMD kernels with runtime CPU feature dispatch.
//!
//! Includes fused 4-row quantized GEMV with deferred horizontal reductions, 4×4 multi-token
//! register-tiled quantized prefill GEMM, fast `u32` `Q4_K` scale unpacking, and NEON
//! activation quantization.
#![allow(clippy::missing_safety_doc, clippy::needless_range_loop)]

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
use crate::core::tensor::{f16_to_f32_fast, unpack_q4_k_scales_mins, BlockQ8KAct, BlockQ8_0Act};

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot8_u8_i16(mn: &[u8; 8], bsums: &[i16; 8]) -> i32 {
    (mn[0] as i32 * bsums[0] as i32 + mn[1] as i32 * bsums[1] as i32)
        + (mn[2] as i32 * bsums[2] as i32 + mn[3] as i32 * bsums[3] as i32)
        + (mn[4] as i32 * bsums[4] as i32 + mn[5] as i32 * bsums[5] as i32)
        + (mn[6] as i32 * bsums[6] as i32 + mn[7] as i32 * bsums[7] as i32)
}

// ============================================================================
// NEON Activation Quantization (`Q8_0` and `Q8_K`)
// ============================================================================

/// Quantize 32 `f32` values into 32 `i8` bytes and return their exact `i32` sum.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn quantize_32_neon(p: *const f32, dst: *mut i8, vinv: float32x4_t) -> i32 {
    let vmin = vdupq_n_f32(-127.0);
    let vmax = vdupq_n_f32(127.0);

    let q0 = vcvtnq_s32_f32(vminq_f32(vmax, vmaxq_f32(vmin, vmulq_f32(vld1q_f32(p), vinv))));
    let q1 = vcvtnq_s32_f32(vminq_f32(
        vmax,
        vmaxq_f32(vmin, vmulq_f32(vld1q_f32(p.add(4)), vinv)),
    ));
    let q2 = vcvtnq_s32_f32(vminq_f32(
        vmax,
        vmaxq_f32(vmin, vmulq_f32(vld1q_f32(p.add(8)), vinv)),
    ));
    let q3 = vcvtnq_s32_f32(vminq_f32(
        vmax,
        vmaxq_f32(vmin, vmulq_f32(vld1q_f32(p.add(12)), vinv)),
    ));
    let q4 = vcvtnq_s32_f32(vminq_f32(
        vmax,
        vmaxq_f32(vmin, vmulq_f32(vld1q_f32(p.add(16)), vinv)),
    ));
    let q5 = vcvtnq_s32_f32(vminq_f32(
        vmax,
        vmaxq_f32(vmin, vmulq_f32(vld1q_f32(p.add(20)), vinv)),
    ));
    let q6 = vcvtnq_s32_f32(vminq_f32(
        vmax,
        vmaxq_f32(vmin, vmulq_f32(vld1q_f32(p.add(24)), vinv)),
    ));
    let q7 = vcvtnq_s32_f32(vminq_f32(
        vmax,
        vmaxq_f32(vmin, vmulq_f32(vld1q_f32(p.add(28)), vinv)),
    ));

    let s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
    let s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
    let s45 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
    let s67 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));

    let b0 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
    let b1 = vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67));
    vst1q_s8(dst, b0);
    vst1q_s8(dst.add(16), b1);

    let sum16 = vaddq_s16(vaddq_s16(s01, s23), vaddq_s16(s45, s67));
    vaddlvq_s16(sum16)
}

/// NEON-accelerated quantization of 32-element blocks into `BlockQ8_0Act`.
#[cfg(target_arch = "aarch64")]
pub unsafe fn quantize_activations_q8_0_neon(src: &[f32], dst: &mut [BlockQ8_0Act]) {
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(dst.len(), src.len() / 32);
    let sp = src.as_ptr();
    for (b, out) in dst.iter_mut().enumerate() {
        let p = sp.add(b * 32);
        let mut m0 = vabsq_f32(vld1q_f32(p));
        let mut m1 = vabsq_f32(vld1q_f32(p.add(4)));
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(p.add(8))));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(p.add(12))));
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(p.add(16))));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(p.add(20))));
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(p.add(24))));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(p.add(28))));
        let amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        let scale = amax / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        out.sum_q = quantize_32_neon(p, out.qs.as_mut_ptr(), vdupq_n_f32(inv_scale));
        out.scale = scale;
    }
}

/// NEON-accelerated quantization of 256-element super-blocks into `BlockQ8KAct`.
#[cfg(target_arch = "aarch64")]
pub unsafe fn quantize_activations_q8_k_neon(src: &[f32], dst: &mut [BlockQ8KAct]) {
    debug_assert_eq!(src.len() % 256, 0);
    debug_assert_eq!(dst.len(), src.len() / 256);
    let sp = src.as_ptr();
    for (b, out) in dst.iter_mut().enumerate() {
        let base = sp.add(b * 256);
        let mut m0 = vdupq_n_f32(0.0);
        let mut m1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i < 256 {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(base.add(i))));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(base.add(i + 4))));
            i += 8;
        }
        let amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        let scale = amax / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let vinv = vdupq_n_f32(inv_scale);
        for sb in 0..8 {
            out.bsums[sb] =
                quantize_32_neon(base.add(sb * 32), out.qs.as_mut_ptr().add(sb * 32), vinv) as i16;
        }
        out.scale = scale;
    }
}

// ============================================================================
// Dense Floating-Point Kernels (`F32`, `BF16`)
// ============================================================================

/// NEON dot product between two `f32` slices.
#[cfg(target_arch = "aarch64")]
pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        i += 8;
    }
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

/// NEON 4-row unrolled GEMV for `F32` weights.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_4rows_f32_neon(
    x: &[f32],
    w0: *const f32,
    w1: *const f32,
    w2: *const f32,
    w3: *const f32,
) -> [f32; 4] {
    let n = x.len();
    let xp = x.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let vx = vld1q_f32(xp.add(i));
        a0 = vfmaq_f32(a0, vx, vld1q_f32(w0.add(i)));
        a1 = vfmaq_f32(a1, vx, vld1q_f32(w1.add(i)));
        a2 = vfmaq_f32(a2, vx, vld1q_f32(w2.add(i)));
        a3 = vfmaq_f32(a3, vx, vld1q_f32(w3.add(i)));
        i += 4;
    }
    let mut s0 = vaddvq_f32(a0);
    let mut s1 = vaddvq_f32(a1);
    let mut s2 = vaddvq_f32(a2);
    let mut s3 = vaddvq_f32(a3);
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

/// NEON dot product between `f32` activation slice and raw `BF16` weight bytes.
#[cfg(target_arch = "aarch64")]
pub unsafe fn dot_bf16_neon(x: &[f32], w_bytes: &[u8]) -> f32 {
    let n = x.len();
    let xp = x.as_ptr();
    let wp = w_bytes.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let b = vld1q_u16(wp.add(i * 2) as *const u16);
        let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(b)));
        let w1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(b)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(xp.add(i)), w0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(xp.add(i + 4)), w1);
        i += 8;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
        sum += *xp.add(i) * f32::from_bits((bits as u32) << 16);
        i += 1;
    }
    sum
}

/// NEON 4-row unrolled GEMV for `BF16` weights.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_4rows_bf16_neon(
    x: &[f32],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let n = x.len();
    let xp = x.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx0 = vld1q_f32(xp.add(i));
        let vx1 = vld1q_f32(xp.add(i + 4));
        let off = i * 2;

        let b0 = vld1q_u16(w0.add(off) as *const u16);
        a0 = vfmaq_f32(a0, vx0, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(b0))));
        a0 = vfmaq_f32(a0, vx1, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(b0))));

        let b1 = vld1q_u16(w1.add(off) as *const u16);
        a1 = vfmaq_f32(a1, vx0, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(b1))));
        a1 = vfmaq_f32(a1, vx1, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(b1))));

        let b2 = vld1q_u16(w2.add(off) as *const u16);
        a2 = vfmaq_f32(a2, vx0, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(b2))));
        a2 = vfmaq_f32(a2, vx1, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(b2))));

        let b3 = vld1q_u16(w3.add(off) as *const u16);
        a3 = vfmaq_f32(a3, vx0, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(b3))));
        a3 = vfmaq_f32(a3, vx1, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(b3))));
        i += 8;
    }
    let mut s0 = vaddvq_f32(a0);
    let mut s1 = vaddvq_f32(a1);
    let mut s2 = vaddvq_f32(a2);
    let mut s3 = vaddvq_f32(a3);
    while i < n {
        let xv = *xp.add(i);
        let off = i * 2;
        s0 += xv * f32::from_bits((u16::from_le_bytes([*w0.add(off), *w0.add(off + 1)]) as u32) << 16);
        s1 += xv * f32::from_bits((u16::from_le_bytes([*w1.add(off), *w1.add(off + 1)]) as u32) << 16);
        s2 += xv * f32::from_bits((u16::from_le_bytes([*w2.add(off), *w2.add(off + 1)]) as u32) << 16);
        s3 += xv * f32::from_bits((u16::from_le_bytes([*w3.add(off), *w3.add(off + 1)]) as u32) << 16);
        i += 1;
    }
    [s0, s1, s2, s3]
}

// ============================================================================
// Integer-SIMD Quantized-Activation Kernels (NEON & ARMv8.2 `dotprod`)
// ============================================================================

/// Baseline NEON 32-element signed `i8` dot product (returns 4-lane `int32x4_t` partial sum).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot32_i8_vec_neon_base(
    a0: int8x16_t,
    a1: int8x16_t,
    b0: int8x16_t,
    b1: int8x16_t,
) -> int32x4_t {
    let p0 = vmlal_s8(
        vmull_s8(vget_low_s8(a0), vget_low_s8(b0)),
        vget_high_s8(a0),
        vget_high_s8(b0),
    );
    let p1 = vmlal_s8(
        vmull_s8(vget_low_s8(a1), vget_low_s8(b1)),
        vget_high_s8(a1),
        vget_high_s8(b1),
    );
    vpadalq_s16(vpaddlq_s16(p0), p1)
}

/// ARMv8.2 `dotprod` 32-element signed `i8` dot product (returns 4-lane `int32x4_t` partial sum).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn dot32_i8_vec_dotprod(
    a0: int8x16_t,
    a1: int8x16_t,
    b0: int8x16_t,
    b1: int8x16_t,
) -> int32x4_t {
    let acc = vdotq_s32(vdupq_n_s32(0), a0, b0);
    vdotq_s32(acc, a1, b1)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_scale<const GGML: bool>(blk: *const u8) -> f32 {
    if GGML {
        f16_to_f32_fast((blk as *const u16).read_unaligned().to_le())
    } else {
        f32::from_bits((blk as *const u32).read_unaligned().to_le())
    }
}

/// NEON `dotprod` dot product: `BlockQ8_0Act` against `.muse` `Q8_0` (36B) or GGML `Q8_0` (34B).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn dot_q8_0_q8_0_dotprod<const GGML: bool>(x: &[BlockQ8_0Act], w_bytes: &[u8]) -> f32 {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let wp = w_bytes.as_ptr();
    let mut facc = vdupq_n_f32(0.0);
    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * blk_bytes);
        let dw = load_scale::<GGML>(blk) * xb.scale;
        let qp = blk.add(q_off) as *const i8;
        let xp = xb.qs.as_ptr();
        let iv = dot32_i8_vec_dotprod(
            vld1q_s8(qp),
            vld1q_s8(qp.add(16)),
            vld1q_s8(xp),
            vld1q_s8(xp.add(16)),
        );
        facc = vfmaq_f32(facc, vdupq_n_f32(dw), vcvtq_f32_s32(iv));
    }
    vaddvq_f32(facc)
}

/// NEON `dotprod` 4-row GEMV with deferred horizontal reduction: `BlockQ8_0Act` against `Q8_0`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemv_4rows_q8_0_q8_0_dotprod<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let rows = [w0, w1, w2, w3];
    let mut facc = [vdupq_n_f32(0.0); 4];
    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));
        let xs = xb.scale;

        for r in 0..4 {
            let blk = rows[r].add(off);
            let q = blk.add(q_off) as *const i8;
            let iv = dot32_i8_vec_dotprod(vld1q_s8(q), vld1q_s8(q.add(16)), x0, x1);
            facc[r] = vfmaq_f32(
                facc[r],
                vdupq_n_f32(load_scale::<GGML>(blk) * xs),
                vcvtq_f32_s32(iv),
            );
        }
    }
    [
        vaddvq_f32(facc[0]),
        vaddvq_f32(facc[1]),
        vaddvq_f32(facc[2]),
        vaddvq_f32(facc[3]),
    ]
}

/// NEON `dotprod` 4-row × 4-token tiled prefill GEMM: loads each `Q8_0` block once for 4 tokens.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemm_4x4_q8_0_q8_0_dotprod<const GGML: bool>(
    x_rows: [&[BlockQ8_0Act]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let nb = x_rows[0].len();
    let mut facc = [[vdupq_n_f32(0.0); 4]; 4];

    for b in 0..nb {
        let off = b * blk_bytes;
        let x0 = [
            vld1q_s8(x_rows[0][b].qs.as_ptr()),
            vld1q_s8(x_rows[1][b].qs.as_ptr()),
            vld1q_s8(x_rows[2][b].qs.as_ptr()),
            vld1q_s8(x_rows[3][b].qs.as_ptr()),
        ];
        let x1 = [
            vld1q_s8(x_rows[0][b].qs.as_ptr().add(16)),
            vld1q_s8(x_rows[1][b].qs.as_ptr().add(16)),
            vld1q_s8(x_rows[2][b].qs.as_ptr().add(16)),
            vld1q_s8(x_rows[3][b].qs.as_ptr().add(16)),
        ];
        let xs = [
            x_rows[0][b].scale,
            x_rows[1][b].scale,
            x_rows[2][b].scale,
            x_rows[3][b].scale,
        ];
        for r in 0..4 {
            let blk = w_rows[r].add(off);
            let dw = load_scale::<GGML>(blk);
            let q = blk.add(q_off) as *const i8;
            let w0 = vld1q_s8(q);
            let w1 = vld1q_s8(q.add(16));
            for t in 0..4 {
                let iv = dot32_i8_vec_dotprod(w0, w1, x0[t], x1[t]);
                facc[t][r] = vfmaq_f32(facc[t][r], vdupq_n_f32(dw * xs[t]), vcvtq_f32_s32(iv));
            }
        }
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = vaddvq_f32(facc[t][r]);
        }
    }
    out
}

/// Baseline NEON 4-row GEMV: `BlockQ8_0Act` against `.muse` or GGML `Q8_0`.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_4rows_q8_0_q8_0_neon<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let rows = [w0, w1, w2, w3];
    let mut facc = [vdupq_n_f32(0.0); 4];
    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));
        let xs = xb.scale;

        for r in 0..4 {
            let blk = rows[r].add(off);
            let q = blk.add(q_off) as *const i8;
            let iv = dot32_i8_vec_neon_base(vld1q_s8(q), vld1q_s8(q.add(16)), x0, x1);
            facc[r] = vfmaq_f32(
                facc[r],
                vdupq_n_f32(load_scale::<GGML>(blk) * xs),
                vcvtq_f32_s32(iv),
            );
        }
    }
    [
        vaddvq_f32(facc[0]),
        vaddvq_f32(facc[1]),
        vaddvq_f32(facc[2]),
        vaddvq_f32(facc[3]),
    ]
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn unpack_q4_0_neon<const GGML: bool>(
    packed_ptr: *const u8,
    mask_lo: uint8x16_t,
) -> (int8x16_t, int8x16_t) {
    let packed = vld1q_u8(packed_ptr);
    let lo = vandq_u8(packed, mask_lo);
    let hi = vshrq_n_u8::<4>(packed);
    if GGML {
        (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi))
    } else {
        let b0 = vzip1q_u8(lo, hi);
        let b1 = vzip2q_u8(lo, hi);
        (vreinterpretq_s8_u8(b0), vreinterpretq_s8_u8(b1))
    }
}

/// NEON `dotprod` dot product: `BlockQ8_0Act` against `.muse` `Q4_0` (20B) or GGML `Q4_0` (18B).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn dot_q4_0_q8_0_dotprod<const GGML: bool>(x: &[BlockQ8_0Act], w_bytes: &[u8]) -> f32 {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let wp = w_bytes.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let mut facc = vdupq_n_f32(0.0);
    let mut bacc = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * blk_bytes);
        let d = load_scale::<GGML>(blk) * xb.scale;
        let (q0, q1) = unpack_q4_0_neon::<GGML>(blk.add(q_off), mask_lo);
        let xp = xb.qs.as_ptr();
        let iv = dot32_i8_vec_dotprod(q0, q1, vld1q_s8(xp), vld1q_s8(xp.add(16)));
        facc = vfmaq_f32(facc, vdupq_n_f32(d), vcvtq_f32_s32(iv));
        bacc -= d * (8 * xb.sum_q) as f32;
    }
    vaddvq_f32(facc) + bacc
}

/// NEON `dotprod` 4-row GEMV with deferred horizontal reduction: `BlockQ8_0Act` against `Q4_0`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemv_4rows_q4_0_q8_0_dotprod<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let mask_lo = vdupq_n_u8(0x0F);
    let rows = [w0, w1, w2, w3];
    let mut facc = [vdupq_n_f32(0.0); 4];
    let mut bacc = [0.0f32; 4];
    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));
        let xs = xb.scale;
        let bias = (8 * xb.sum_q) as f32;

        for r in 0..4 {
            let blk = rows[r].add(off);
            let d = load_scale::<GGML>(blk) * xs;
            let (pa, pb) = unpack_q4_0_neon::<GGML>(blk.add(q_off), mask_lo);
            let iv = dot32_i8_vec_dotprod(pa, pb, x0, x1);
            facc[r] = vfmaq_f32(facc[r], vdupq_n_f32(d), vcvtq_f32_s32(iv));
            bacc[r] -= d * bias;
        }
    }
    [
        vaddvq_f32(facc[0]) + bacc[0],
        vaddvq_f32(facc[1]) + bacc[1],
        vaddvq_f32(facc[2]) + bacc[2],
        vaddvq_f32(facc[3]) + bacc[3],
    ]
}

/// NEON `dotprod` 4-row × 4-token tiled prefill GEMM: unpacks each `Q4_0` block once for 4 tokens.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemm_4x4_q4_0_q8_0_dotprod<const GGML: bool>(
    x_rows: [&[BlockQ8_0Act]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let mask_lo = vdupq_n_u8(0x0F);
    let nb = x_rows[0].len();
    let mut facc = [[vdupq_n_f32(0.0); 4]; 4];
    let mut bacc = [[0.0f32; 4]; 4];

    for b in 0..nb {
        let off = b * blk_bytes;
        let x0 = [
            vld1q_s8(x_rows[0][b].qs.as_ptr()),
            vld1q_s8(x_rows[1][b].qs.as_ptr()),
            vld1q_s8(x_rows[2][b].qs.as_ptr()),
            vld1q_s8(x_rows[3][b].qs.as_ptr()),
        ];
        let x1 = [
            vld1q_s8(x_rows[0][b].qs.as_ptr().add(16)),
            vld1q_s8(x_rows[1][b].qs.as_ptr().add(16)),
            vld1q_s8(x_rows[2][b].qs.as_ptr().add(16)),
            vld1q_s8(x_rows[3][b].qs.as_ptr().add(16)),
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
            let dw = load_scale::<GGML>(blk);
            let (pa, pb) = unpack_q4_0_neon::<GGML>(blk.add(q_off), mask_lo);
            for t in 0..4 {
                let d = dw * xs[t];
                let iv = dot32_i8_vec_dotprod(pa, pb, x0[t], x1[t]);
                facc[t][r] = vfmaq_f32(facc[t][r], vdupq_n_f32(d), vcvtq_f32_s32(iv));
                bacc[t][r] -= d * xbias[t];
            }
        }
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = vaddvq_f32(facc[t][r]) + bacc[t][r];
        }
    }
    out
}

/// Baseline NEON 4-row GEMV: `BlockQ8_0Act` against `.muse` or GGML `Q4_0`.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_4rows_q4_0_q8_0_neon<const GGML: bool>(
    x: &[BlockQ8_0Act],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let mask_lo = vdupq_n_u8(0x0F);
    let rows = [w0, w1, w2, w3];
    let mut facc = [vdupq_n_f32(0.0); 4];
    let mut bacc = [0.0f32; 4];
    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));
        let xs = xb.scale;
        let bias = (8 * xb.sum_q) as f32;

        for r in 0..4 {
            let blk = rows[r].add(off);
            let d = load_scale::<GGML>(blk) * xs;
            let (pa, pb) = unpack_q4_0_neon::<GGML>(blk.add(q_off), mask_lo);
            let iv = dot32_i8_vec_neon_base(pa, pb, x0, x1);
            facc[r] = vfmaq_f32(facc[r], vdupq_n_f32(d), vcvtq_f32_s32(iv));
            bacc[r] -= d * bias;
        }
    }
    [
        vaddvq_f32(facc[0]) + bacc[0],
        vaddvq_f32(facc[1]) + bacc[1],
        vaddvq_f32(facc[2]) + bacc[2],
        vaddvq_f32(facc[3]) + bacc[3],
    ]
}

/// NEON `dotprod` dot product: `BlockQ8KAct` against GGML `Q4_K` with deferred horizontal reduction.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn dot_ggml_q4_k_q8_k_dotprod(x: &[BlockQ8KAct], w_bytes: &[u8]) -> f32 {
    let wp = w_bytes.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let mut facc = vdupq_n_f32(0.0);
    let mut bacc = 0.0f32;

    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * 144);
        let d = f16_to_f32_fast((blk as *const u16).read_unaligned().to_le());
        let dmin = f16_to_f32_fast((blk.add(2) as *const u16).read_unaligned().to_le());
        let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
        bacc -= (xb.scale * dmin) * dot8_u8_i16(&mn, &xb.bsums) as f32;

        let qs = blk.add(16);
        let xp = xb.qs.as_ptr();
        let mut acc_i32 = vdupq_n_s32(0);
        for c in 0..4 {
            let qptr = qs.add(c * 32);
            let q_a = vld1q_u8(qptr);
            let q_b = vld1q_u8(qptr.add(16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(q_a, mask_lo));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(q_b, mask_lo));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_a));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_b));

            let xc = xp.add(c * 64);
            let dot0 = dot32_i8_vec_dotprod(lo0, lo1, vld1q_s8(xc), vld1q_s8(xc.add(16)));
            let dot1 = dot32_i8_vec_dotprod(hi0, hi1, vld1q_s8(xc.add(32)), vld1q_s8(xc.add(48)));
            acc_i32 = vmlaq_n_s32(acc_i32, dot0, sc[2 * c] as i32);
            acc_i32 = vmlaq_n_s32(acc_i32, dot1, sc[2 * c + 1] as i32);
        }
        facc = vfmaq_f32(facc, vdupq_n_f32(xb.scale * d), vcvtq_f32_s32(acc_i32));
    }
    vaddvq_f32(facc) + bacc
}

/// NEON `dotprod` fused 4-row GEMV: loads `BlockQ8KAct` once across 4 rows and defers reduction.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemv_4rows_ggml_q4_k_q8_k_dotprod(
    x: &[BlockQ8KAct],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let mask_lo = vdupq_n_u8(0x0F);
    let rows = [w0, w1, w2, w3];
    let mut facc = [vdupq_n_f32(0.0); 4];
    let mut bacc = [0.0f32; 4];

    for (b, xb) in x.iter().enumerate() {
        let off = b * 144;
        let xp = xb.qs.as_ptr();
        let xq = [
            vld1q_s8(xp),
            vld1q_s8(xp.add(16)),
            vld1q_s8(xp.add(32)),
            vld1q_s8(xp.add(48)),
            vld1q_s8(xp.add(64)),
            vld1q_s8(xp.add(80)),
            vld1q_s8(xp.add(96)),
            vld1q_s8(xp.add(112)),
            vld1q_s8(xp.add(128)),
            vld1q_s8(xp.add(144)),
            vld1q_s8(xp.add(160)),
            vld1q_s8(xp.add(176)),
            vld1q_s8(xp.add(192)),
            vld1q_s8(xp.add(208)),
            vld1q_s8(xp.add(224)),
            vld1q_s8(xp.add(240)),
        ];

        for r in 0..4 {
            let blk = rows[r].add(off);
            let d = f16_to_f32_fast((blk as *const u16).read_unaligned().to_le());
            let dmin = f16_to_f32_fast((blk.add(2) as *const u16).read_unaligned().to_le());
            let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
            bacc[r] -= (xb.scale * dmin) * dot8_u8_i16(&mn, &xb.bsums) as f32;

            let qs = blk.add(16);
            let mut acc_i32 = vdupq_n_s32(0);
            for c in 0..4 {
                let qptr = qs.add(c * 32);
                let q_a = vld1q_u8(qptr);
                let q_b = vld1q_u8(qptr.add(16));
                let lo0 = vreinterpretq_s8_u8(vandq_u8(q_a, mask_lo));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(q_b, mask_lo));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_a));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_b));

                let dot0 = dot32_i8_vec_dotprod(lo0, lo1, xq[4 * c], xq[4 * c + 1]);
                let dot1 = dot32_i8_vec_dotprod(hi0, hi1, xq[4 * c + 2], xq[4 * c + 3]);
                acc_i32 = vmlaq_n_s32(acc_i32, dot0, sc[2 * c] as i32);
                acc_i32 = vmlaq_n_s32(acc_i32, dot1, sc[2 * c + 1] as i32);
            }
            facc[r] = vfmaq_f32(facc[r], vdupq_n_f32(xb.scale * d), vcvtq_f32_s32(acc_i32));
        }
    }
    [
        vaddvq_f32(facc[0]) + bacc[0],
        vaddvq_f32(facc[1]) + bacc[1],
        vaddvq_f32(facc[2]) + bacc[2],
        vaddvq_f32(facc[3]) + bacc[3],
    ]
}

/// NEON `dotprod` 4-row × 4-token tiled prefill GEMM: unpacks each `Q4_K` super-block once for 4 tokens.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemm_4x4_ggml_q4_k_q8_k_dotprod(
    x_rows: [&[BlockQ8KAct]; 4],
    w_rows: [*const u8; 4],
) -> [[f32; 4]; 4] {
    let mask_lo = vdupq_n_u8(0x0F);
    let nb = x_rows[0].len();
    let mut facc = [[vdupq_n_f32(0.0); 4]; 4];
    let mut bacc = [[0.0f32; 4]; 4];

    for b in 0..nb {
        let off = b * 144;
        let xbs = [&x_rows[0][b], &x_rows[1][b], &x_rows[2][b], &x_rows[3][b]];

        for r in 0..4 {
            let blk = w_rows[r].add(off);
            let d = f16_to_f32_fast((blk as *const u16).read_unaligned().to_le());
            let dmin = f16_to_f32_fast((blk.add(2) as *const u16).read_unaligned().to_le());
            let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
            for t in 0..4 {
                bacc[t][r] -= (xbs[t].scale * dmin) * dot8_u8_i16(&mn, &xbs[t].bsums) as f32;
            }

            let qs = blk.add(16);
            let mut acc_i32 = [vdupq_n_s32(0); 4];
            for c in 0..4 {
                let qptr = qs.add(c * 32);
                let q_a = vld1q_u8(qptr);
                let q_b = vld1q_u8(qptr.add(16));
                let lo0 = vreinterpretq_s8_u8(vandq_u8(q_a, mask_lo));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(q_b, mask_lo));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_a));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_b));
                let sc0 = sc[2 * c] as i32;
                let sc1 = sc[2 * c + 1] as i32;
                let x_off = c * 64;
                for t in 0..4 {
                    let xc = xbs[t].qs.as_ptr().add(x_off);
                    let dot0 = dot32_i8_vec_dotprod(lo0, lo1, vld1q_s8(xc), vld1q_s8(xc.add(16)));
                    let dot1 =
                        dot32_i8_vec_dotprod(hi0, hi1, vld1q_s8(xc.add(32)), vld1q_s8(xc.add(48)));
                    acc_i32[t] = vmlaq_n_s32(acc_i32[t], dot0, sc0);
                    acc_i32[t] = vmlaq_n_s32(acc_i32[t], dot1, sc1);
                }
            }
            for t in 0..4 {
                facc[t][r] = vfmaq_f32(
                    facc[t][r],
                    vdupq_n_f32(xbs[t].scale * d),
                    vcvtq_f32_s32(acc_i32[t]),
                );
            }
        }
    }

    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        for r in 0..4 {
            out[t][r] = vaddvq_f32(facc[t][r]) + bacc[t][r];
        }
    }
    out
}

/// Baseline NEON 4-row GEMV: `BlockQ8KAct` against GGML `Q4_K` with deferred horizontal reduction.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_4rows_ggml_q4_k_q8_k_neon(
    x: &[BlockQ8KAct],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let mask_lo = vdupq_n_u8(0x0F);
    let rows = [w0, w1, w2, w3];
    let mut facc = [vdupq_n_f32(0.0); 4];
    let mut bacc = [0.0f32; 4];
    for (b, xb) in x.iter().enumerate() {
        let off = b * 144;
        let xp = xb.qs.as_ptr();
        for (ri, &wptr) in rows.iter().enumerate() {
            let blk = wptr.add(off);
            let d = f16_to_f32_fast((blk as *const u16).read_unaligned().to_le());
            let dmin = f16_to_f32_fast((blk.add(2) as *const u16).read_unaligned().to_le());
            let (sc, mn) = unpack_q4_k_scales_mins(blk.add(4));
            bacc[ri] -= (xb.scale * dmin) * dot8_u8_i16(&mn, &xb.bsums) as f32;

            let qs = blk.add(16);
            let mut acc_i32 = vdupq_n_s32(0);
            for c in 0..4 {
                let qptr = qs.add(c * 32);
                let q_a = vld1q_u8(qptr);
                let q_b = vld1q_u8(qptr.add(16));
                let lo0 = vreinterpretq_s8_u8(vandq_u8(q_a, mask_lo));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(q_b, mask_lo));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_a));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_b));
                let xc = xp.add(c * 64);
                let dot0 = dot32_i8_vec_neon_base(lo0, lo1, vld1q_s8(xc), vld1q_s8(xc.add(16)));
                let dot1 =
                    dot32_i8_vec_neon_base(hi0, hi1, vld1q_s8(xc.add(32)), vld1q_s8(xc.add(48)));
                acc_i32 = vmlaq_n_s32(acc_i32, dot0, sc[2 * c] as i32);
                acc_i32 = vmlaq_n_s32(acc_i32, dot1, sc[2 * c + 1] as i32);
            }
            facc[ri] = vfmaq_f32(facc[ri], vdupq_n_f32(xb.scale * d), vcvtq_f32_s32(acc_i32));
        }
    }
    [
        vaddvq_f32(facc[0]) + bacc[0],
        vaddvq_f32(facc[1]) + bacc[1],
        vaddvq_f32(facc[2]) + bacc[2],
        vaddvq_f32(facc[3]) + bacc[3],
    ]
}

/// NEON fused `dst[i] += scale * src[i]`.
#[cfg(target_arch = "aarch64")]
pub unsafe fn axpy_f32_neon(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = vdupq_n_f32(scale);
    let mut i = 0usize;
    while i + 4 <= n {
        let vd = vld1q_f32(dp.add(i));
        let vr = vld1q_f32(sp.add(i));
        vst1q_f32(dp.add(i), vfmaq_f32(vd, vs, vr));
        i += 4;
    }
    while i < n {
        *dp.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::kernels::scalar;
    use crate::core::tensor::{
        quantize_activations_q8_0, quantize_activations_q8_k, quantize_row_q4_0, quantize_row_q8_0,
        DType,
    };

    #[test]
    fn neon_quantized_kernels_match_scalar() {
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.025).collect();
        let w: Vec<f32> = (0..256)
            .map(|i| (((i * 13) % 256) as f32 - 128.0) * 0.015)
            .collect();

        // Activation quantizer parity
        let mut xq8 = vec![BlockQ8_0Act::default(); 8];
        quantize_activations_q8_0(&x, &mut xq8);
        let mut xq8_neon = vec![BlockQ8_0Act::default(); 8];
        unsafe { quantize_activations_q8_0_neon(&x, &mut xq8_neon) };
        for (a, b) in xq8.iter().zip(xq8_neon.iter()) {
            assert!((a.scale - b.scale).abs() < 1e-6);
            let mut sum = 0i32;
            for i in 0..32 {
                assert!((a.qs[i] as i32 - b.qs[i] as i32).abs() <= 1);
                sum += b.qs[i] as i32;
            }
            assert_eq!(b.sum_q, sum);
        }

        let mut xqk = vec![BlockQ8KAct::default(); 1];
        quantize_activations_q8_k(&x, &mut xqk);
        let mut xqk_neon = vec![BlockQ8KAct::default(); 1];
        unsafe { quantize_activations_q8_k_neon(&x, &mut xqk_neon) };
        assert!((xqk[0].scale - xqk_neon[0].scale).abs() < 1e-6);
        for sb in 0..8 {
            let mut sum = 0i32;
            for i in 0..32 {
                let idx = sb * 32 + i;
                assert!((xqk[0].qs[idx] as i32 - xqk_neon[0].qs[idx] as i32).abs() <= 1);
                sum += xqk_neon[0].qs[idx] as i32;
            }
            assert_eq!(xqk_neon[0].bsums[sb] as i32, sum);
        }

        // .muse Q8_0
        let mut q8 = vec![0u8; DType::Q8_0.row_bytes(256)];
        quantize_row_q8_0(&w, &mut q8);
        let ref_q8 = scalar::dot_q8_0_q8_0_scalar::<false>(&xq8, &q8);
        let v_base = unsafe {
            gemv_4rows_q8_0_q8_0_neon::<false>(
                &xq8,
                q8.as_ptr(),
                q8.as_ptr(),
                q8.as_ptr(),
                q8.as_ptr(),
            )[0]
        };
        assert!((ref_q8 - v_base).abs() < 1e-4, "q8 base: {ref_q8} vs {v_base}");
        if has_dotprod {
            let v_dp = unsafe { dot_q8_0_q8_0_dotprod::<false>(&xq8, &q8) };
            assert!((ref_q8 - v_dp).abs() < 1e-4, "q8 dp: {ref_q8} vs {v_dp}");
            let m_dp = unsafe {
                gemm_4x4_q8_0_q8_0_dotprod::<false>([&xq8, &xq8, &xq8, &xq8], [q8.as_ptr(); 4])
            };
            assert!((ref_q8 - m_dp[3][2]).abs() < 1e-4);
        }

        // .muse Q4_0
        let mut q4 = vec![0u8; DType::Q4_0.row_bytes(256)];
        quantize_row_q4_0(&w, &mut q4);
        let ref_q4 = scalar::dot_q4_0_q8_0_scalar::<false>(&xq8, &q4);
        let v4_base = unsafe {
            gemv_4rows_q4_0_q8_0_neon::<false>(
                &xq8,
                q4.as_ptr(),
                q4.as_ptr(),
                q4.as_ptr(),
                q4.as_ptr(),
            )[0]
        };
        assert!((ref_q4 - v4_base).abs() < 1e-4, "q4 base: {ref_q4} vs {v4_base}");
        if has_dotprod {
            let v4_dp = unsafe { dot_q4_0_q8_0_dotprod::<false>(&xq8, &q4) };
            assert!((ref_q4 - v4_dp).abs() < 1e-4, "q4 dp: {ref_q4} vs {v4_dp}");
            let m4_dp = unsafe {
                gemm_4x4_q4_0_q8_0_dotprod::<false>([&xq8, &xq8, &xq8, &xq8], [q4.as_ptr(); 4])
            };
            assert!((ref_q4 - m4_dp[2][1]).abs() < 1e-4);
        }

        // GGML Q4_K
        let mut q4k = vec![0u8; 144];
        q4k[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q4k[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        for (i, b) in q4k[4..16].iter_mut().enumerate() {
            *b = ((i * 19 + 5) & 0xFF) as u8;
        }
        for (i, b) in q4k[16..144].iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let ref_4k = scalar::dot_ggml_q4_k_q8_k_scalar(&xqk, &q4k);
        let v4k_base = unsafe {
            gemv_4rows_ggml_q4_k_q8_k_neon(
                &xqk,
                q4k.as_ptr(),
                q4k.as_ptr(),
                q4k.as_ptr(),
                q4k.as_ptr(),
            )[0]
        };
        assert!(
            (ref_4k - v4k_base).abs() <= 1e-5 * ref_4k.abs().max(1.0),
            "q4k base: {ref_4k} vs {v4k_base}"
        );
        if has_dotprod {
            let v4k_dp = unsafe { dot_ggml_q4_k_q8_k_dotprod(&xqk, &q4k) };
            assert!(
                (ref_4k - v4k_dp).abs() <= 1e-5 * ref_4k.abs().max(1.0),
                "q4k dp: {ref_4k} vs {v4k_dp}"
            );
            let g4k_dp = unsafe {
                gemv_4rows_ggml_q4_k_q8_k_dotprod(
                    &xqk,
                    q4k.as_ptr(),
                    q4k.as_ptr(),
                    q4k.as_ptr(),
                    q4k.as_ptr(),
                )
            };
            assert!((ref_4k - g4k_dp[2]).abs() <= 1e-5 * ref_4k.abs().max(1.0));
            let m4k_dp = unsafe {
                gemm_4x4_ggml_q4_k_q8_k_dotprod([&xqk, &xqk, &xqk, &xqk], [q4k.as_ptr(); 4])
            };
            assert!((ref_4k - m4k_dp[1][3]).abs() <= 1e-5 * ref_4k.abs().max(1.0));
        }

        // BF16 NEON vs scalar
        let mut bf = Vec::with_capacity(512);
        for &val in &w {
            bf.extend_from_slice(&crate::core::tensor::f32_to_bf16(val).to_le_bytes());
        }
        let sbf = scalar::dot_f32_bytes_scalar(&x, &bf, DType::BF16);
        let vbf = unsafe { dot_bf16_neon(&x, &bf) };
        assert!((sbf - vbf).abs() < 1e-4, "bf16: {sbf} vs {vbf}");
    }
}
