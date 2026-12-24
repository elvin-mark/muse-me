//! `.muse` quantized checkpoint writer and HuggingFace-to-`.muse` quantizer (`Q8_0` / `Q4_0`).
//!
//! Binary layout:
//! ```text
//! [0..8]       b"MUSEBIN1"
//! [8..16]      u64 LE: JSON header byte length (H)
//! [16..16+H]   UTF-8 JSON object mapping tensor name -> {dtype, shape, data_offsets}
//! [pad to 64B] zero padding so data_base is 64-byte aligned
//! [data_base..] 64-byte-aligned raw tensor payloads
//! ```

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::core::error::{Error, Result};
use crate::core::json::json_quote;
use crate::formats::safetensors::SafetensorsStore;
use crate::core::tensor::{decode_to_f32, quantize_row_q4_0, quantize_row_q8_0, DType};

/// 8-byte magic header for `.muse` quantized checkpoints.
pub const MUSE_MAGIC: &[u8; 8] = b"MUSEBIN1";

/// Summary statistics returned by `quantize_model_dir`.
#[derive(Debug, Clone)]
pub struct QuantizeStats {
    pub total_tensors: usize,
    pub quantized_tensors: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
}

/// Decide whether a tensor should be block-quantized or kept as `F32`.
fn should_quantize(name: &str, shape: &[usize]) -> bool {
    if shape.len() != 2 {
        return false;
    }
    let rows = shape[0];
    let cols = shape[1];
    if cols == 0 || !cols.is_multiple_of(32) || rows * cols < 1024 {
        return false;
    }
    if name.contains("position_embedding_table") || name.contains("base_kernel") {
        return false;
    }
    true
}

/// Quantize a HuggingFace safetensors directory into `out_dir/model.muse` using `target_dtype`
/// (`DType::Q8_0` or `DType::Q4_0`), copying `config.json` and `tokenizer.json` if present.
pub fn quantize_model_dir(
    input_dir: &Path,
    output_dir: &Path,
    target_dtype: DType,
) -> Result<QuantizeStats> {
    if !matches!(target_dtype, DType::Q8_0 | DType::Q4_0) {
        return Err(Error::InvalidArg(
            "quantize target dtype must be Q8_0 or Q4_0".into(),
        ));
    }

    fs::create_dir_all(output_dir)?;

    let store = SafetensorsStore::open(input_dir)?;
    let mut names = store.tensor_names();
    names.sort();

    struct PendingTensor {
        name: String,
        dtype: DType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
        offset: usize,
    }

    let mut pending = Vec::with_capacity(names.len());
    let mut input_bytes = 0u64;
    let mut quantized_tensors = 0usize;
    let mut cur_offset = 0usize;

    for name in names {
        let view = store
            .get(&name)
            .ok_or_else(|| Error::Safetensors(format!("missing tensor '{name}'")))?;
        input_bytes += view.data.len() as u64;

        // Align every tensor payload to 64 bytes for SIMD loads
        cur_offset = (cur_offset + 63) & !63;

        let (out_dtype, out_bytes) = if should_quantize(&name, view.shape) {
            quantized_tensors += 1;
            let rows = view.shape[0];
            let cols = view.shape[1];
            let row_out_bytes = target_dtype.row_bytes(cols);
            let mut buf = vec![0u8; rows * row_out_bytes];
            let mut row_f32 = vec![0.0f32; cols];
            for r in 0..rows {
                let src_row = view.row_bytes(r, cols);
                decode_to_f32(src_row, view.dtype, &mut row_f32);
                let dst_row = &mut buf[r * row_out_bytes..(r + 1) * row_out_bytes];
                match target_dtype {
                    DType::Q8_0 => quantize_row_q8_0(&row_f32, dst_row),
                    DType::Q4_0 => quantize_row_q4_0(&row_f32, dst_row),
                    _ => unreachable!(),
                }
            }
            (target_dtype, buf)
        } else {
            // Keep 1D norms/biases & special tables in F32 for maximum accuracy
            let f32_vals = view.to_f32_vec();
            let mut buf = Vec::with_capacity(f32_vals.len() * 4);
            for v in f32_vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            (DType::F32, buf)
        };

        let end = cur_offset + out_bytes.len();
        pending.push(PendingTensor {
            name,
            dtype: out_dtype,
            shape: view.shape.to_vec(),
            bytes: out_bytes,
            offset: cur_offset,
        });
        cur_offset = end;
    }

    // Build JSON header
    let mut header_json = String::from("{");
    for (idx, t) in pending.iter().enumerate() {
        if idx > 0 {
            header_json.push(',');
        }
        let shape_str = t
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let end = t.offset + t.bytes.len();
        header_json.push_str(&format!(
            "{}:{{\"dtype\":{},\"shape\":[{shape_str}],\"data_offsets\":[{},{}]}}",
            json_quote(&t.name),
            json_quote(t.dtype.as_str()),
            t.offset,
            end
        ));
    }
    header_json.push('}');

    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;
    let raw_end = 16 + header_bytes.len();
    let data_base = (raw_end + 63) & !63;
    let header_pad = data_base - raw_end;

    let out_path = output_dir.join("model.muse");
    let mut writer = BufWriter::new(File::create(&out_path)?);
    writer.write_all(MUSE_MAGIC)?;
    writer.write_all(&header_len.to_le_bytes())?;
    writer.write_all(header_bytes)?;
    if header_pad > 0 {
        writer.write_all(&vec![0u8; header_pad])?;
    }

    let mut written = 0usize;
    for t in &pending {
        if t.offset > written {
            writer.write_all(&vec![0u8; t.offset - written])?;
            written = t.offset;
        }
        writer.write_all(&t.bytes)?;
        written += t.bytes.len();
    }
    writer.flush()?;

    // Copy config.json and tokenizer files if present
    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        let src = input_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, output_dir.join(fname))?;
        }
    }

    let output_bytes = fs::metadata(&out_path)?.len();
    Ok(QuantizeStats {
        total_tensors: pending.len(),
        quantized_tensors,
        input_bytes,
        output_bytes,
    })
}
