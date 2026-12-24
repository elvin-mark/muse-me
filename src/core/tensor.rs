//! Tensor data types, views, and scalar/block conversion utilities.
//!
//! Supports zero-copy views over `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` buffers.

use crate::core::error::{Error, Result};

/// Supported tensor element / quantization formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    /// GGML Q8_0: 34 bytes per 32 elements (`f16` scale + 32 x `i8`).
    GgmlQ8_0 = 5,
    /// GGML Q4_0: 18 bytes per 32 elements (`f16` scale + 16 packed bytes, split-half nibbles).
    GgmlQ4_0 = 6,
    /// GGML Q4_K: 144 bytes per 256 elements (super-block with 6-bit sub-block scales & mins).
    GgmlQ4K = 7,
}

impl DType {
    /// Parse a safetensors or `.muse` dtype string.
    pub fn from_safetensors(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "Q8_0" => Ok(DType::Q8_0),
            "Q4_0" => Ok(DType::Q4_0),
            other => Err(Error::Safetensors(format!(
                "unsupported tensor dtype '{other}'"
            ))),
        }
    }

    /// Canonical uppercase dtype name for `.muse` headers.
    pub fn as_str(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::Q8_0 => "Q8_0",
            DType::Q4_0 => "Q4_0",
            DType::GgmlQ8_0 => "GGML_Q8_0",
            DType::GgmlQ4_0 => "GGML_Q4_0",
            DType::GgmlQ4K => "GGML_Q4_K",
        }
    }

    /// Bytes per scalar element for dense floating-point types.
    pub fn element_size(self) -> Option<usize> {
        match self {
            DType::F32 => Some(4),
            DType::F16 | DType::BF16 => Some(2),
            DType::Q8_0 | DType::Q4_0 | DType::GgmlQ8_0 | DType::GgmlQ4_0 | DType::GgmlQ4K => None,
        }
    }

    /// Number of bytes required to store a row of `cols` elements.
    pub fn row_bytes(self, cols: usize) -> usize {
        match self {
            DType::F32 => cols * 4,
            DType::F16 | DType::BF16 => cols * 2,
            DType::Q8_0 => (cols / 32) * std::mem::size_of::<BlockQ8_0>(),
            DType::Q4_0 => (cols / 32) * std::mem::size_of::<BlockQ4_0>(),
            DType::GgmlQ8_0 => (cols / 32) * 34,
            DType::GgmlQ4_0 => (cols / 32) * 18,
            DType::GgmlQ4K => (cols / 256) * 144,
        }
    }
}

/// 32-element symmetric int8 quantization block (36 bytes: f32 scale + 32 x i8).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub scale: f32,
    pub qs: [i8; 32],
}

/// 32-element symmetric int4 quantization block (20 bytes: f32 scale + 16 packed bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_0 {
    pub scale: f32,
    pub qs: [u8; 16],
}

/// Zero-copy borrowed view of a weight tensor backed by mmap or memory.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    pub data: &'a [u8],
    pub dtype: DType,
    pub shape: &'a [usize],
}

impl<'a> TensorView<'a> {
    /// Total number of logical elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Return raw bytes of row `row_idx` for a 2D matrix `[rows, cols]`.
    #[inline]
    pub fn row_bytes(&self, row_idx: usize, cols: usize) -> &'a [u8] {
        let stride = self.dtype.row_bytes(cols);
        let start = row_idx * stride;
        &self.data[start..start + stride]
    }

    /// Materialize the tensor as a contiguous `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let n = self.numel();
        let mut out = vec![0.0f32; n];
        decode_to_f32(self.data, self.dtype, &mut out);
        out
    }
}

/// Convert IEEE-754 binary16 bits to `f32`.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Fast zero-memory IEEE-754 binary16 to `f32` conversion (no 256 KB LUT cache pollution).
///
/// Handles the common normal-number path in 3 ALU instructions and falls back to
/// `f16_to_f32` only for zero/subnormal/Inf/NaN exponents.
#[inline(always)]
pub fn f16_to_f32_fast(h: u16) -> f32 {
    let exp = (h >> 10) & 0x1F;
    if exp != 0 && exp != 31 {
        let sign = ((h & 0x8000) as u32) << 16;
        let mant = (h & 0x03FF) as u32;
        return f32::from_bits(sign | (((exp as u32) + 112) << 23) | (mant << 13));
    }
    f16_to_f32(h)
}

/// Quantized 32-element activation block for integer-SIMD dot products against `Q8_0` / `Q4_0` weights.
///
/// Stores `sum_q = sum(qs[0..32])` so 4-bit symmetric weights `w = d_w * (nib - 8)` evaluate as
/// `d_w * scale * (dot(nib, qs) - 8 * sum_q)` using unsigned×signed SIMD instructions without `-8`.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8_0Act {
    pub scale: f32,
    pub sum_q: i32,
    pub qs: [i8; 32],
}

impl Default for BlockQ8_0Act {
    fn default() -> Self {
        Self {
            scale: 0.0,
            sum_q: 0,
            qs: [0; 32],
        }
    }
}

/// Quantized 256-element activation super-block for integer-SIMD dot products against GGML `Q4_K` weights.
///
/// Stores precomputed 32-element sub-block sums `bsums[0..8]` so the `dmin * m` bias term never
/// recomputes `sum(x)` per output row.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8KAct {
    pub scale: f32,
    pub bsums: [i16; 8],
    pub qs: [i8; 256],
}

impl Default for BlockQ8KAct {
    fn default() -> Self {
        Self {
            scale: 0.0,
            bsums: [0; 8],
            qs: [0; 256],
        }
    }
}

/// Quantize a contiguous `f32` row (`src.len() % 32 == 0`) into `BlockQ8_0Act` blocks.
pub fn quantize_activations_q8_0(src: &[f32], dst: &mut [BlockQ8_0Act]) {
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(dst.len(), src.len() / 32);
    for (chunk, out) in src.as_chunks::<32>().0.iter().zip(dst.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut sum_q = 0i32;
        for (dst_q, &v) in out.qs.iter_mut().zip(chunk.iter()) {
            let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
            *dst_q = q;
            sum_q += q as i32;
        }
        out.scale = scale;
        out.sum_q = sum_q;
    }
}

/// Quantize a contiguous `f32` row (`src.len() % 256 == 0`) into `BlockQ8KAct` super-blocks.
pub fn quantize_activations_q8_k(src: &[f32], dst: &mut [BlockQ8KAct]) {
    debug_assert_eq!(src.len() % 256, 0);
    debug_assert_eq!(dst.len(), src.len() / 256);
    for (chunk, out) in src.as_chunks::<256>().0.iter().zip(dst.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for sb in 0..8 {
            let base = sb * 32;
            let mut s = 0i32;
            for i in 0..32 {
                let q = (chunk[base + i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                out.qs[base + i] = q;
                s += q as i32;
            }
            out.bsums[sb] = s as i16;
        }
        out.scale = scale;
    }
}

/// Convert `bfloat16` bits to `f32`.
#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Convert `f32` to `bfloat16` (round-to-nearest-even).
#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Decode a dense or quantized byte slice into `out: &mut [f32]`.
pub fn decode_to_f32(src: &[u8], dtype: DType, out: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
        }
        DType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *dst = f16_to_f32(u16::from_le_bytes(*chunk));
            }
        }
        DType::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *dst = bf16_to_f32(u16::from_le_bytes(*chunk));
            }
        }
        DType::Q8_0 => {
            let block_size = std::mem::size_of::<BlockQ8_0>();
            for (b_idx, chunk) in src.chunks_exact(block_size).enumerate() {
                let scale = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let base = b_idx * 32;
                for i in 0..32 {
                    if base + i < out.len() {
                        out[base + i] = (chunk[4 + i] as i8) as f32 * scale;
                    }
                }
            }
        }
        DType::Q4_0 => {
            let block_size = std::mem::size_of::<BlockQ4_0>();
            for (b_idx, chunk) in src.chunks_exact(block_size).enumerate() {
                let scale = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let base = b_idx * 32;
                for i in 0..16 {
                    let byte = chunk[4 + i];
                    let lo = (byte & 0x0F) as i32 - 8;
                    let hi = (byte >> 4) as i32 - 8;
                    if base + 2 * i < out.len() {
                        out[base + 2 * i] = lo as f32 * scale;
                    }
                    if base + 2 * i + 1 < out.len() {
                        out[base + 2 * i + 1] = hi as f32 * scale;
                    }
                }
            }
        }
        DType::GgmlQ8_0 => {
            for (b_idx, chunk) in src.as_chunks::<34>().0.iter().enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let base = b_idx * 32;
                for i in 0..32 {
                    if base + i < out.len() {
                        out[base + i] = (chunk[2 + i] as i8) as f32 * scale;
                    }
                }
            }
        }
        DType::GgmlQ4_0 => {
            for (b_idx, chunk) in src.as_chunks::<18>().0.iter().enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let base = b_idx * 32;
                for i in 0..16 {
                    let byte = chunk[2 + i];
                    let lo = (byte & 0x0F) as i32 - 8;
                    let hi = (byte >> 4) as i32 - 8;
                    if base + i < out.len() {
                        out[base + i] = lo as f32 * scale;
                    }
                    if base + 16 + i < out.len() {
                        out[base + 16 + i] = hi as f32 * scale;
                    }
                }
            }
        }
        DType::GgmlQ4K => {
            for (b_idx, chunk) in src.as_chunks::<144>().0.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
                let scales = &chunk[4..16];
                let qs = &chunk[16..144];
                let base = b_idx * 256;
                for c in 0..4 {
                    let (sc0, m0) = ggml_k4_scale_min(2 * c, scales);
                    let (sc1, m1) = ggml_k4_scale_min(2 * c + 1, scales);
                    let d1 = d * sc0 as f32;
                    let min1 = dmin * m0 as f32;
                    let d2 = d * sc1 as f32;
                    let min2 = dmin * m1 as f32;
                    let q = &qs[c * 32..(c + 1) * 32];
                    let off = base + c * 64;
                    for l in 0..32 {
                        if off + l < out.len() {
                            out[off + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                        }
                        if off + 32 + l < out.len() {
                            out[off + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                        }
                    }
                }
            }
        }
    }
}

/// Unpack 6-bit scale and min for sub-block `j` (`0..8`) in a GGML `Q4_K` super-block.
#[inline]
pub fn ggml_k4_scale_min(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Branchless 32-bit unpack of all 8 `(scale, min)` 6-bit pairs from a 12-byte GGML `Q4_K` header.
///
/// # Safety
/// `scales_ptr` must be valid for reading 12 bytes.
#[inline(always)]
pub unsafe fn unpack_q4_k_scales_mins(scales_ptr: *const u8) -> ([u8; 8], [u8; 8]) {
    let u0 = (scales_ptr as *const u32).read_unaligned().to_le();
    let u1 = (scales_ptr.add(4) as *const u32).read_unaligned().to_le();
    let u2 = (scales_ptr.add(8) as *const u32).read_unaligned().to_le();

    let sc_lo = (u0 & 0x3F3F_3F3F).to_le_bytes();
    let m_lo = (u1 & 0x3F3F_3F3F).to_le_bytes();
    let sc_hi = ((u2 & 0x0F0F_0F0F) | ((u0 >> 2) & 0x3030_3030)).to_le_bytes();
    let m_hi = (((u2 >> 4) & 0x0F0F_0F0F) | ((u1 >> 2) & 0x3030_3030)).to_le_bytes();

    (
        [
            sc_lo[0], sc_lo[1], sc_lo[2], sc_lo[3], sc_hi[0], sc_hi[1], sc_hi[2], sc_hi[3],
        ],
        [
            m_lo[0], m_lo[1], m_lo[2], m_lo[3], m_hi[0], m_hi[1], m_hi[2], m_hi[3],
        ],
    )
}

/// Quantize a slice of `f32` (length multiple of 32) into `Q8_0` blocks.
pub fn quantize_row_q8_0(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 32, 0);
    let block_bytes = std::mem::size_of::<BlockQ8_0>();
    for (b_idx, chunk) in src.as_chunks::<32>().0.iter().enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let out_b = &mut dst[b_idx * block_bytes..(b_idx + 1) * block_bytes];
        out_b[0..4].copy_from_slice(&scale.to_le_bytes());
        for i in 0..32 {
            let q = (chunk[i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
            out_b[4 + i] = q as u8;
        }
    }
}

/// Quantize a slice of `f32` (length multiple of 32) into `Q4_0` blocks.
pub fn quantize_row_q4_0(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 32, 0);
    let block_bytes = std::mem::size_of::<BlockQ4_0>();
    for (b_idx, chunk) in src.as_chunks::<32>().0.iter().enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 7.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let out_b = &mut dst[b_idx * block_bytes..(b_idx + 1) * block_bytes];
        out_b[0..4].copy_from_slice(&scale.to_le_bytes());
        for i in 0..16 {
            let q0 = ((chunk[2 * i] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let q1 = ((chunk[2 * i + 1] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            out_b[4 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_and_f16_roundtrips() {
        for &v in &[0.0f32, 1.0, -1.5, 3.140625, -0.0009765625] {
            let bf = f32_to_bf16(v);
            let back = bf16_to_f32(bf);
            assert!((v - back).abs() < 1e-2, "v={v}, back={back}");
        }
        // 1.0 in f16 = 0x3C00, -2.0 = 0xC000
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        // Verify fast zero-LUT f16_to_f32_fast matches exact f16_to_f32 for all 65,536 bit patterns.
        for bits in 0u32..65536 {
            let h = bits as u16;
            let a = f16_to_f32(h);
            let b = f16_to_f32_fast(h);
            assert_eq!(a.to_bits(), b.to_bits(), "f16 mismatch at 0x{h:04x}");
        }
        // Verify fast u32 Q4_K scale/min unpack matches ggml_k4_scale_min.
        let scales: [u8; 12] = [
            0xE3, 0x9F, 0x4C, 0xD1, 0xA5, 0x72, 0xF8, 0x3B, 0x6D, 0xC4, 0x1E, 0x89,
        ];
        let (sc, mn) = unsafe { unpack_q4_k_scales_mins(scales.as_ptr()) };
        for j in 0..8 {
            assert_eq!((sc[j], mn[j]), ggml_k4_scale_min(j, &scales));
        }
    }

    #[test]
    fn q8_and_q4_quantize_roundtrip() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let mut q8 = vec![0u8; DType::Q8_0.row_bytes(64)];
        quantize_row_q8_0(&src, &mut q8);
        let mut dec = vec![0.0f32; 64];
        decode_to_f32(&q8, DType::Q8_0, &mut dec);
        for (a, b) in src.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 0.05);
        }
    }
}
