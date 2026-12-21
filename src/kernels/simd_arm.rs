//! AArch64 NEON + optional `dotprod` SIMD kernels with runtime CPU feature dispatch.
#![allow(clippy::missing_safety_doc)]

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
use crate::tensor::{f16_to_f32_fast, ggml_k4_scale_min, BlockQ8KAct, BlockQ8_0Act};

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

/// Baseline NEON 32-element signed `i8` dot product (overflow-free for `|a| <= 128, |b| <= 127`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot32_i8_neon_base(a0: int8x16_t, a1: int8x16_t, b0: int8x16_t, b1: int8x16_t) -> i32 {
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
    vaddvq_s32(vpadalq_s16(vpaddlq_s16(p0), p1))
}

/// ARMv8.2 `dotprod` 32-element signed `i8` dot product using `vdotq_s32`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn dot32_i8_dotprod(a0: int8x16_t, a1: int8x16_t, b0: int8x16_t, b1: int8x16_t) -> i32 {
    let acc = vdotq_s32(vdupq_n_s32(0), a0, b0);
    let acc = vdotq_s32(acc, a1, b1);
    vaddvq_s32(acc)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_scale<const GGML: bool>(blk: *const u8) -> f32 {
    if GGML {
        f16_to_f32_fast(u16::from_le_bytes([*blk, *blk.add(1)]))
    } else {
        f32::from_le_bytes([*blk, *blk.add(1), *blk.add(2), *blk.add(3)])
    }
}

/// NEON `dotprod` dot product: `BlockQ8_0Act` against `.muse` `Q8_0` (36B) or GGML `Q8_0` (34B).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn dot_q8_0_q8_0_dotprod<const GGML: bool>(x: &[BlockQ8_0Act], w_bytes: &[u8]) -> f32 {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let wp = w_bytes.as_ptr();
    let mut sum = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * blk_bytes);
        let dw = load_scale::<GGML>(blk);
        let qp = blk.add(q_off) as *const i8;
        let xp = xb.qs.as_ptr();
        let isum = dot32_i8_dotprod(
            vld1q_s8(qp),
            vld1q_s8(qp.add(16)),
            vld1q_s8(xp),
            vld1q_s8(xp.add(16)),
        );
        sum += (dw * xb.scale) * (isum as f32);
    }
    sum
}

/// NEON `dotprod` 4-row GEMV: `BlockQ8_0Act` against `.muse` or GGML `Q8_0`.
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
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));
        let xs = xb.scale;

        let b0 = w0.add(off);
        let q0 = b0.add(q_off) as *const i8;
        s0 += (load_scale::<GGML>(b0) * xs)
            * dot32_i8_dotprod(vld1q_s8(q0), vld1q_s8(q0.add(16)), x0, x1) as f32;

        let b1 = w1.add(off);
        let q1 = b1.add(q_off) as *const i8;
        s1 += (load_scale::<GGML>(b1) * xs)
            * dot32_i8_dotprod(vld1q_s8(q1), vld1q_s8(q1.add(16)), x0, x1) as f32;

        let b2 = w2.add(off);
        let q2 = b2.add(q_off) as *const i8;
        s2 += (load_scale::<GGML>(b2) * xs)
            * dot32_i8_dotprod(vld1q_s8(q2), vld1q_s8(q2.add(16)), x0, x1) as f32;

        let b3 = w3.add(off);
        let q3 = b3.add(q_off) as *const i8;
        s3 += (load_scale::<GGML>(b3) * xs)
            * dot32_i8_dotprod(vld1q_s8(q3), vld1q_s8(q3.add(16)), x0, x1) as f32;
    }
    [s0, s1, s2, s3]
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
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));
        let xs = xb.scale;

        let b0 = w0.add(off);
        let q0 = b0.add(q_off) as *const i8;
        s0 += (load_scale::<GGML>(b0) * xs)
            * dot32_i8_neon_base(vld1q_s8(q0), vld1q_s8(q0.add(16)), x0, x1) as f32;

        let b1 = w1.add(off);
        let q1 = b1.add(q_off) as *const i8;
        s1 += (load_scale::<GGML>(b1) * xs)
            * dot32_i8_neon_base(vld1q_s8(q1), vld1q_s8(q1.add(16)), x0, x1) as f32;

        let b2 = w2.add(off);
        let q2 = b2.add(q_off) as *const i8;
        s2 += (load_scale::<GGML>(b2) * xs)
            * dot32_i8_neon_base(vld1q_s8(q2), vld1q_s8(q2.add(16)), x0, x1) as f32;

        let b3 = w3.add(off);
        let q3 = b3.add(q_off) as *const i8;
        s3 += (load_scale::<GGML>(b3) * xs)
            * dot32_i8_neon_base(vld1q_s8(q3), vld1q_s8(q3.add(16)), x0, x1) as f32;
    }
    [s0, s1, s2, s3]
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
        // Split-half layout: elems 0..16 in low nibbles, 16..32 in high nibbles.
        // Nibbles are in 0..=15 so reinterpreting as i8 is exact.
        (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi))
    } else {
        // Interleaved layout: (lo[i], hi[i]) -> (2*i, 2*i+1)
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
    let mut sum = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let blk = wp.add(b * blk_bytes);
        let dw = load_scale::<GGML>(blk);
        let (q0, q1) = unpack_q4_0_neon::<GGML>(blk.add(q_off), mask_lo);
        let xp = xb.qs.as_ptr();
        let isum = dot32_i8_dotprod(q0, q1, vld1q_s8(xp), vld1q_s8(xp.add(16))) - 8 * xb.sum_q;
        sum += (dw * xb.scale) * (isum as f32);
    }
    sum
}

/// NEON `dotprod` 4-row GEMV: `BlockQ8_0Act` against `.muse` or GGML `Q4_0`.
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
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));
        let xs = xb.scale;
        let bias = 8 * xb.sum_q;

        let b0 = w0.add(off);
        let (p0a, p0b) = unpack_q4_0_neon::<GGML>(b0.add(q_off), mask_lo);
        s0 += (load_scale::<GGML>(b0) * xs) * (dot32_i8_dotprod(p0a, p0b, x0, x1) - bias) as f32;

        let b1 = w1.add(off);
        let (p1a, p1b) = unpack_q4_0_neon::<GGML>(b1.add(q_off), mask_lo);
        s1 += (load_scale::<GGML>(b1) * xs) * (dot32_i8_dotprod(p1a, p1b, x0, x1) - bias) as f32;

        let b2 = w2.add(off);
        let (p2a, p2b) = unpack_q4_0_neon::<GGML>(b2.add(q_off), mask_lo);
        s2 += (load_scale::<GGML>(b2) * xs) * (dot32_i8_dotprod(p2a, p2b, x0, x1) - bias) as f32;

        let b3 = w3.add(off);
        let (p3a, p3b) = unpack_q4_0_neon::<GGML>(b3.add(q_off), mask_lo);
        s3 += (load_scale::<GGML>(b3) * xs) * (dot32_i8_dotprod(p3a, p3b, x0, x1) - bias) as f32;
    }
    [s0, s1, s2, s3]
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
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let off = b * blk_bytes;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));
        let xs = xb.scale;
        let bias = 8 * xb.sum_q;

        let b0 = w0.add(off);
        let (p0a, p0b) = unpack_q4_0_neon::<GGML>(b0.add(q_off), mask_lo);
        s0 += (load_scale::<GGML>(b0) * xs) * (dot32_i8_neon_base(p0a, p0b, x0, x1) - bias) as f32;

        let b1 = w1.add(off);
        let (p1a, p1b) = unpack_q4_0_neon::<GGML>(b1.add(q_off), mask_lo);
        s1 += (load_scale::<GGML>(b1) * xs) * (dot32_i8_neon_base(p1a, p1b, x0, x1) - bias) as f32;

        let b2 = w2.add(off);
        let (p2a, p2b) = unpack_q4_0_neon::<GGML>(b2.add(q_off), mask_lo);
        s2 += (load_scale::<GGML>(b2) * xs) * (dot32_i8_neon_base(p2a, p2b, x0, x1) - bias) as f32;

        let b3 = w3.add(off);
        let (p3a, p3b) = unpack_q4_0_neon::<GGML>(b3.add(q_off), mask_lo);
        s3 += (load_scale::<GGML>(b3) * xs) * (dot32_i8_neon_base(p3a, p3b, x0, x1) - bias) as f32;
    }
    [s0, s1, s2, s3]
}

/// Helper: evaluate one GGML `Q4_K` super-block (144B) against a pre-loaded `BlockQ8KAct` using `dotprod`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn q4_k_superblock_dotprod(blk: *const u8, xb: &BlockQ8KAct, mask_lo: uint8x16_t) -> f32 {
    let d = f16_to_f32_fast(u16::from_le_bytes([*blk, *blk.add(1)]));
    let dmin = f16_to_f32_fast(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
    let scales = std::slice::from_raw_parts(blk.add(4), 12);
    let qs = blk.add(16);
    let xp = xb.qs.as_ptr();

    let mut sum_pos = 0i32;
    let mut sum_min = 0i32;
    for c in 0..4 {
        let (sc0, m0) = ggml_k4_scale_min(2 * c, scales);
        let (sc1, m1) = ggml_k4_scale_min(2 * c + 1, scales);
        sum_min += m0 as i32 * xb.bsums[2 * c] as i32 + m1 as i32 * xb.bsums[2 * c + 1] as i32;

        let qptr = qs.add(c * 32);
        let q_a = vld1q_u8(qptr);
        let q_b = vld1q_u8(qptr.add(16));
        let lo0 = vreinterpretq_s8_u8(vandq_u8(q_a, mask_lo));
        let lo1 = vreinterpretq_s8_u8(vandq_u8(q_b, mask_lo));
        let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_a));
        let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_b));

        let xc = xp.add(c * 64);
        let dot0 = dot32_i8_dotprod(lo0, lo1, vld1q_s8(xc), vld1q_s8(xc.add(16)));
        let dot1 = dot32_i8_dotprod(hi0, hi1, vld1q_s8(xc.add(32)), vld1q_s8(xc.add(48)));
        sum_pos += sc0 as i32 * dot0 + sc1 as i32 * dot1;
    }
    xb.scale * (d * sum_pos as f32 - dmin * sum_min as f32)
}

/// NEON `dotprod` dot product: `BlockQ8KAct` against GGML `Q4_K` (144B / 256 elems).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn dot_ggml_q4_k_q8_k_dotprod(x: &[BlockQ8KAct], w_bytes: &[u8]) -> f32 {
    let wp = w_bytes.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let mut sum = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        sum += q4_k_superblock_dotprod(wp.add(b * 144), xb, mask_lo);
    }
    sum
}

/// NEON `dotprod` 4-row GEMV: `BlockQ8KAct` against GGML `Q4_K`.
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
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let off = b * 144;
        s0 += q4_k_superblock_dotprod(w0.add(off), xb, mask_lo);
        s1 += q4_k_superblock_dotprod(w1.add(off), xb, mask_lo);
        s2 += q4_k_superblock_dotprod(w2.add(off), xb, mask_lo);
        s3 += q4_k_superblock_dotprod(w3.add(off), xb, mask_lo);
    }
    [s0, s1, s2, s3]
}

/// Baseline NEON 4-row GEMV: `BlockQ8KAct` against GGML `Q4_K`.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_4rows_ggml_q4_k_q8_k_neon(
    x: &[BlockQ8KAct],
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
) -> [f32; 4] {
    let mask_lo = vdupq_n_u8(0x0F);
    let mut s = [0.0f32; 4];
    let rows = [w0, w1, w2, w3];
    for (b, xb) in x.iter().enumerate() {
        let off = b * 144;
        let xp = xb.qs.as_ptr();
        for (ri, &wptr) in rows.iter().enumerate() {
            let blk = wptr.add(off);
            let d = f16_to_f32_fast(u16::from_le_bytes([*blk, *blk.add(1)]));
            let dmin = f16_to_f32_fast(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
            let scales = std::slice::from_raw_parts(blk.add(4), 12);
            let qs = blk.add(16);
            let mut sum_pos = 0i32;
            let mut sum_min = 0i32;
            for c in 0..4 {
                let (sc0, m0) = ggml_k4_scale_min(2 * c, scales);
                let (sc1, m1) = ggml_k4_scale_min(2 * c + 1, scales);
                sum_min +=
                    m0 as i32 * xb.bsums[2 * c] as i32 + m1 as i32 * xb.bsums[2 * c + 1] as i32;
                let qptr = qs.add(c * 32);
                let q_a = vld1q_u8(qptr);
                let q_b = vld1q_u8(qptr.add(16));
                let lo0 = vreinterpretq_s8_u8(vandq_u8(q_a, mask_lo));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(q_b, mask_lo));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_a));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q_b));
                let xc = xp.add(c * 64);
                let dot0 = dot32_i8_neon_base(lo0, lo1, vld1q_s8(xc), vld1q_s8(xc.add(16)));
                let dot1 = dot32_i8_neon_base(hi0, hi1, vld1q_s8(xc.add(32)), vld1q_s8(xc.add(48)));
                sum_pos += sc0 as i32 * dot0 + sc1 as i32 * dot1;
            }
            s[ri] += xb.scale * (d * sum_pos as f32 - dmin * sum_min as f32);
        }
    }
    s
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
    use crate::tensor::{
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

        let mut xq8 = vec![BlockQ8_0Act::default(); 8];
        quantize_activations_q8_0(&x, &mut xq8);
        let mut xqk = vec![BlockQ8KAct::default(); 1];
        quantize_activations_q8_k(&x, &mut xqk);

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
        assert!((ref_4k - v4k_base).abs() < 1e-3, "q4k base: {ref_4k} vs {v4k_base}");
        if has_dotprod {
            let v4k_dp = unsafe { dot_ggml_q4_k_q8_k_dotprod(&xqk, &q4k) };
            assert!((ref_4k - v4k_dp).abs() < 1e-3, "q4k dp: {ref_4k} vs {v4k_dp}");
        }

        // BF16 NEON vs scalar
        let mut bf = Vec::with_capacity(512);
        for &val in &w {
            bf.extend_from_slice(&crate::tensor::f32_to_bf16(val).to_le_bytes());
        }
        let sbf = scalar::dot_f32_bytes_scalar(&x, &bf, DType::BF16);
        let vbf = unsafe { dot_bf16_neon(&x, &bf) };
        assert!((sbf - vbf).abs() < 1e-4, "bf16: {sbf} vs {vbf}");
    }
}
