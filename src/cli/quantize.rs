//! Offline `.muse` quantization subcommand (`muse-me quantize`).

use std::path::PathBuf;
use std::time::Instant;

use crate::core::error::{Error, Result};
use crate::core::tensor::DType;
use crate::formats::muse_format::quantize_model_dir;

use super::next_arg;

pub(super) fn cmd_quantize(args: &[String]) -> Result<()> {
    let mut input_dir: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;
    let mut dtype_str = "q8_0".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input_dir = Some(PathBuf::from(next_arg(args, &mut i, "--input")?)),
            "--output" | "-o" => {
                output_dir = Some(PathBuf::from(next_arg(args, &mut i, "--output")?));
            }
            "--dtype" | "-t" => dtype_str = next_arg(args, &mut i, "--dtype")?.to_string(),
            other => return Err(Error::InvalidArg(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let input_dir = input_dir.ok_or_else(|| Error::InvalidArg("--input is required".into()))?;
    let output_dir = output_dir.ok_or_else(|| Error::InvalidArg("--output is required".into()))?;
    let target_dtype = match dtype_str.to_ascii_lowercase().as_str() {
        "q8" | "q8_0" => DType::Q8_0,
        "q4" | "q4_0" => DType::Q4_0,
        other => {
            return Err(Error::InvalidArg(format!(
                "unsupported quantize dtype '{other}' (expected q8_0 or q4_0)"
            )))
        }
    };

    let t0 = Instant::now();
    let stats = quantize_model_dir(&input_dir, &output_dir, target_dtype)?;
    let ratio = if stats.output_bytes > 0 {
        stats.input_bytes as f64 / stats.output_bytes as f64
    } else {
        1.0
    };
    eprintln!(
        "Quantized {}/{} tensors to {} in {:.2}s ({:.2} MB -> {:.2} MB, {:.2}x compression)",
        stats.quantized_tensors,
        stats.total_tensors,
        target_dtype.as_str(),
        t0.elapsed().as_secs_f64(),
        stats.input_bytes as f64 / (1024.0 * 1024.0),
        stats.output_bytes as f64 / (1024.0 * 1024.0),
        ratio
    );
    Ok(())
}
