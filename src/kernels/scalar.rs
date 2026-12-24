//! Portable scalar compute kernels (also used as reference and fallback).

use crate::core::tensor::{
    bf16_to_f32, f16_to_f32, f16_to_f32_fast, ggml_k4_scale_min, BlockQ4_0, BlockQ8KAct,
    BlockQ8_0, BlockQ8_0Act, DType,
};

/// Accurate `erf(x)` via Abramowitz & Stegun 7.1.26 (max error < 1.5e-7, matches `libm::erff`).
#[inline(always)]
pub fn erff_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    (sign * y) as f32
}

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        sum0 += a[base] * b[base];
        sum1 += a[base + 1] * b[base + 1];
        sum2 += a[base + 2] * b[base + 2];
        sum3 += a[base + 3] * b[base + 3];
    }
    let mut sum = (sum0 + sum1) + (sum2 + sum3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
pub fn dot_f32_bytes_scalar(x: &[f32], w_bytes: &[u8], dtype: DType) -> f32 {
    let k = x.len();
    match dtype {
        DType::F32 => {
            let mut sum = 0.0f32;
            for (i, chunk) in w_bytes.as_chunks::<4>().0.iter().take(k).enumerate() {
                let w = f32::from_le_bytes(*chunk);
                sum += x[i] * w;
            }
            sum
        }
        DType::BF16 => {
            let mut sum = 0.0f32;
            for (i, chunk) in w_bytes.as_chunks::<2>().0.iter().take(k).enumerate() {
                let w = bf16_to_f32(u16::from_le_bytes(*chunk));
                sum += x[i] * w;
            }
            sum
        }
        DType::F16 => {
            let mut sum = 0.0f32;
            for (i, chunk) in w_bytes.as_chunks::<2>().0.iter().take(k).enumerate() {
                let w = f16_to_f32(u16::from_le_bytes(*chunk));
                sum += x[i] * w;
            }
            sum
        }
        DType::Q8_0 => {
            let bs = std::mem::size_of::<BlockQ8_0>();
            let mut sum = 0.0f32;
            for (b_idx, chunk) in w_bytes.chunks_exact(bs).enumerate() {
                let scale = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let base = b_idx * 32;
                let mut acc = 0.0f32;
                for i in 0..32 {
                    acc += x[base + i] * (chunk[4 + i] as i8) as f32;
                }
                sum += acc * scale;
            }
            sum
        }
        DType::Q4_0 => {
            let bs = std::mem::size_of::<BlockQ4_0>();
            let mut sum = 0.0f32;
            for (b_idx, chunk) in w_bytes.chunks_exact(bs).enumerate() {
                let scale = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let base = b_idx * 32;
                let mut acc = 0.0f32;
                for i in 0..16 {
                    let byte = chunk[4 + i];
                    let lo = (byte & 0x0F) as i32 - 8;
                    let hi = (byte >> 4) as i32 - 8;
                    acc += x[base + 2 * i] * lo as f32 + x[base + 2 * i + 1] * hi as f32;
                }
                sum += acc * scale;
            }
            sum
        }
        DType::GgmlQ8_0 => {
            let mut sum = 0.0f32;
            for (b_idx, chunk) in w_bytes.as_chunks::<34>().0.iter().enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let base = b_idx * 32;
                let mut acc = 0.0f32;
                for i in 0..32 {
                    acc += x[base + i] * (chunk[2 + i] as i8) as f32;
                }
                sum += acc * scale;
            }
            sum
        }
        DType::GgmlQ4_0 => {
            let mut sum = 0.0f32;
            for (b_idx, chunk) in w_bytes.as_chunks::<18>().0.iter().enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let base = b_idx * 32;
                let mut acc = 0.0f32;
                for i in 0..16 {
                    let byte = chunk[2 + i];
                    let lo = (byte & 0x0F) as i32 - 8;
                    let hi = (byte >> 4) as i32 - 8;
                    acc += x[base + i] * lo as f32 + x[base + 16 + i] * hi as f32;
                }
                sum += acc * scale;
            }
            sum
        }
        DType::GgmlQ4K => {
            let mut sum = 0.0f32;
            for (b_idx, chunk) in w_bytes.as_chunks::<144>().0.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
                let scales = &chunk[4..16];
                let qs = &chunk[16..144];
                let base = b_idx * 256;
                for c in 0..4 {
                    let (sc0, m0) = crate::core::tensor::ggml_k4_scale_min(2 * c, scales);
                    let (sc1, m1) = crate::core::tensor::ggml_k4_scale_min(2 * c + 1, scales);
                    let d1 = d * sc0 as f32;
                    let min1 = dmin * m0 as f32;
                    let d2 = d * sc1 as f32;
                    let min2 = dmin * m1 as f32;
                    let q = &qs[c * 32..(c + 1) * 32];
                    let off = base + c * 64;
                    let mut acc0 = 0.0f32;
                    let mut acc1 = 0.0f32;
                    let mut xsum0 = 0.0f32;
                    let mut xsum1 = 0.0f32;
                    for l in 0..32 {
                        let x0 = x[off + l];
                        let x1 = x[off + 32 + l];
                        acc0 += x0 * (q[l] & 0x0F) as f32;
                        acc1 += x1 * (q[l] >> 4) as f32;
                        xsum0 += x0;
                        xsum1 += x1;
                    }
                    sum += d1 * acc0 - min1 * xsum0 + d2 * acc1 - min2 * xsum1;
                }
            }
            sum
        }
    }
}

/// Scalar integer dot product: `BlockQ8_0Act` activations against `.muse` `Q8_0` (36B) or GGML `Q8_0` (34B).
#[inline]
pub fn dot_q8_0_q8_0_scalar<const GGML: bool>(x: &[BlockQ8_0Act], w_bytes: &[u8]) -> f32 {
    let blk_bytes = if GGML { 34 } else { 36 };
    let q_off = if GGML { 2 } else { 4 };
    let mut sum = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let blk = &w_bytes[b * blk_bytes..(b + 1) * blk_bytes];
        let dw = if GGML {
            f16_to_f32_fast(u16::from_le_bytes([blk[0], blk[1]]))
        } else {
            f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]])
        };
        let mut isum = 0i32;
        for i in 0..32 {
            isum += (blk[q_off + i] as i8) as i32 * xb.qs[i] as i32;
        }
        sum += (dw * xb.scale) * (isum as f32);
    }
    sum
}

/// Scalar integer dot product: `BlockQ8_0Act` activations against `.muse` `Q4_0` (20B, interleaved)
/// or GGML `Q4_0` (18B, split-half).
#[inline]
pub fn dot_q4_0_q8_0_scalar<const GGML: bool>(x: &[BlockQ8_0Act], w_bytes: &[u8]) -> f32 {
    let blk_bytes = if GGML { 18 } else { 20 };
    let q_off = if GGML { 2 } else { 4 };
    let mut sum = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let blk = &w_bytes[b * blk_bytes..(b + 1) * blk_bytes];
        let dw = if GGML {
            f16_to_f32_fast(u16::from_le_bytes([blk[0], blk[1]]))
        } else {
            f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]])
        };
        let mut isum = 0i32;
        if GGML {
            for i in 0..16 {
                let byte = blk[q_off + i];
                let lo = (byte & 0x0F) as i32;
                let hi = (byte >> 4) as i32;
                isum += lo * xb.qs[i] as i32 + hi * xb.qs[16 + i] as i32;
            }
        } else {
            for i in 0..16 {
                let byte = blk[q_off + i];
                let lo = (byte & 0x0F) as i32;
                let hi = (byte >> 4) as i32;
                isum += lo * xb.qs[2 * i] as i32 + hi * xb.qs[2 * i + 1] as i32;
            }
        }
        sum += (dw * xb.scale) * ((isum - 8 * xb.sum_q) as f32);
    }
    sum
}

/// Scalar integer dot product: `BlockQ8KAct` activations against GGML `Q4_K` (144B / 256 elems).
#[inline]
pub fn dot_ggml_q4_k_q8_k_scalar(x: &[BlockQ8KAct], w_bytes: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (b, xb) in x.iter().enumerate() {
        let blk = &w_bytes[b * 144..(b + 1) * 144];
        let d = f16_to_f32_fast(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32_fast(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let mut sum_pos = 0i32;
        let mut sum_min = 0i32;
        for c in 0..4 {
            let (sc0, m0) = ggml_k4_scale_min(2 * c, scales);
            let (sc1, m1) = ggml_k4_scale_min(2 * c + 1, scales);
            sum_min += m0 as i32 * xb.bsums[2 * c] as i32 + m1 as i32 * xb.bsums[2 * c + 1] as i32;

            let q = &qs[c * 32..(c + 1) * 32];
            let xoff = c * 64;
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for (l, &byte) in q.iter().enumerate() {
                dot0 += (byte & 0x0F) as i32 * xb.qs[xoff + l] as i32;
                dot1 += (byte >> 4) as i32 * xb.qs[xoff + 32 + l] as i32;
            }
            sum_pos += sc0 as i32 * dot0 + sc1 as i32 * dot1;
        }
        sum += xb.scale * (d * sum_pos as f32 - dmin * sum_min as f32);
    }
    sum
}

/// Weightless RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps)` per row.
pub fn rmsnorm_noscale(out: &mut [f32], x: &[f32], rows: usize, dim: usize, eps: f32) {
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let sum_sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv_rms = 1.0f32 / ((sum_sq / dim as f64) as f32 + eps).sqrt();
        for (dst, &src) in or.iter_mut().zip(xr.iter()) {
            *dst = src * inv_rms;
        }
    }
}

/// Weightless RMSNorm in-place.
pub fn rmsnorm_noscale_inplace(x: &mut [f32], rows: usize, dim: usize, eps: f32) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let sum_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv_rms = 1.0f32 / ((sum_sq / dim as f64) as f32 + eps).sqrt();
        for v in row.iter_mut() {
            *v *= inv_rms;
        }
    }
}

/// Centered RMSNorm (`(1 + w) * x / rms(x, eps)`), used for Muse-Glimmer layer norms.
pub fn rmsnorm_1p(out: &mut [f32], x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) {
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let sum_sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv_rms = 1.0f32 / ((sum_sq / dim as f64) as f32 + eps).sqrt();
        for i in 0..dim {
            or[i] = xr[i] * inv_rms * (1.0 + weight[i]);
        }
    }
}

/// Standard (non-centered) RMSNorm (`w * x / rms(x, eps)`), used for final model norm.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) {
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let sum_sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv_rms = 1.0f32 / ((sum_sq / dim as f64) as f32 + eps).sqrt();
        for i in 0..dim {
            or[i] = xr[i] * inv_rms * weight[i];
        }
    }
}

/// Standard LayerNorm `(x - mean) / sqrt(var + eps) * w + b`, used in vision tower.
pub fn layernorm(
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let mean: f64 = xr.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
        let var: f64 = xr
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / dim as f64;
        let inv_std = 1.0f32 / (var as f32 + eps).sqrt();
        let mean_f32 = mean as f32;
        for i in 0..dim {
            or[i] = (xr[i] - mean_f32) * inv_std * weight[i] + bias[i];
        }
    }
}

/// SwiGLU in-place: `gate[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let v = *g;
        *g = (v / (1.0 + (-v).exp())) * u;
    }
}

/// Exact GELU in-place: `0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn exact_gelu_inplace(x: &mut [f32]) {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        let val = *v;
        *v = 0.5 * val * (1.0 + erff_approx(val * INV_SQRT2));
    }
}

/// Sigmoid output gate: `out[i] *= 1 / (1 + exp(-gate[i]))`.
pub fn sigmoid_gate_inplace(out: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(out.len(), gate.len());
    for (o, &g) in out.iter_mut().zip(gate.iter()) {
        *o *= 1.0 / (1.0 + (-g).exp());
    }
}

/// Element-wise `dst[i] += src[i]`.
pub fn vec_add_inplace(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// Element-wise `dst[i] *= scale`.
pub fn vec_scale_inplace(dst: &mut [f32], scale: f32) {
    for d in dst.iter_mut() {
        *d *= scale;
    }
}

/// Numerically stable softmax in-place.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

/// Apply `output_multiplier` and optional Gemma-style tanh logit softcapping.
pub fn logit_softcap_inplace(logits: &mut [f32], output_multiplier: f32, softcap: f32) {
    if softcap > 0.0 {
        let inv_cap = output_multiplier / softcap;
        for v in logits.iter_mut() {
            *v = softcap * (*v * inv_cap).tanh();
        }
    } else if (output_multiplier - 1.0).abs() > f32::EPSILON {
        vec_scale_inplace(logits, output_multiplier);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_variants_behave_consistently() {
        let x = [1.0f32, -2.0, 3.0, -4.0];
        let w = [0.5f32, -0.25, 0.0, 1.0];
        let w_plus_1: Vec<f32> = w.iter().map(|&v| v + 1.0).collect();

        let mut out_1p = [0.0f32; 4];
        let mut out_std = [0.0f32; 4];
        rmsnorm_1p(&mut out_1p, &x, &w, 1, 4, 1e-5);
        rmsnorm(&mut out_std, &x, &w_plus_1, 1, 4, 1e-5);
        for (a, b) in out_1p.iter().zip(out_std.iter()) {
            assert!((a - b).abs() < 1e-6, "a={a}, b={b}");
        }

        let mut noscale = [0.0f32; 4];
        rmsnorm_noscale(&mut noscale, &x, 1, 4, 1e-5);
        let rms: f32 = (noscale.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4);
    }

    #[test]
    fn layernorm_zero_mean_unit_var() {
        let x = [2.0f32, 4.0, 6.0, 8.0];
        let w = [1.0f32; 4];
        let b = [0.0f32; 4];
        let mut out = [0.0f32; 4];
        layernorm(&mut out, &x, &w, &b, 1, 4, 1e-6);
        let mean: f32 = out.iter().sum::<f32>() / 4.0;
        let var: f32 = out.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5);
        assert!((var - 1.0).abs() < 1e-4);
    }

    #[test]
    fn activations_softmax_and_softcap() {
        let mut g = [0.0f32, 1.0, -1.0];
        let u = [2.0f32, 3.0, 4.0];
        swiglu_inplace(&mut g, &u);
        assert!(g[0].abs() < 1e-6);
        assert!((g[1] - (1.0 / (1.0 + (-1.0f32).exp())) * 3.0).abs() < 1e-6);

        let mut x = [0.0f32, 1.0, -1.0];
        exact_gelu_inplace(&mut x);
        assert!(x[0].abs() < 1e-6);
        assert!((x[1] - 0.8413447).abs() < 1e-5);
        assert!((x[2] - (-0.15865526)).abs() < 1e-5);

        let mut logits = [1.0f32, 2.0, 3.0];
        softmax_inplace(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(logits[2] > logits[1] && logits[1] > logits[0]);

        let mut cap = [100.0f32, -100.0, 0.0];
        logit_softcap_inplace(&mut cap, 0.2, 20.0);
        let expected = 20.0 * 1.0f32.tanh();
        assert!((cap[0] - expected).abs() < 1e-5);
        assert!((cap[1] + expected).abs() < 1e-5);
        assert!(cap[2].abs() < 1e-6);
    }
}
