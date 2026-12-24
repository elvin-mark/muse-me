//! Machine-readable tensor verification subcommand (`muse-me verify`) used by `scripts/cross_verify.py`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::core::error::{Error, Result};
use crate::model::sampler::SamplingParams;

use super::{next_arg, ModelLoadArgs};

pub(super) fn cmd_verify(args: &[String]) -> Result<()> {
    let mut load = ModelLoadArgs::new(2);
    let mut mode = String::new();
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut tokens_csv: Option<String> = None;
    let mut decode_steps = 0usize;
    let mut grid_csv: Option<String> = None;
    let mut dims_csv: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        if load.try_parse_common(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--mode" => mode = next_arg(args, &mut i, "--mode")?.to_string(),
            "--input" => input_path = Some(PathBuf::from(next_arg(args, &mut i, "--input")?)),
            "--output" => output_path = Some(PathBuf::from(next_arg(args, &mut i, "--output")?)),
            "--tokens" => tokens_csv = Some(next_arg(args, &mut i, "--tokens")?.to_string()),
            "--decode-steps" => {
                decode_steps = next_arg(args, &mut i, "--decode-steps")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --decode-steps".into()))?;
            }
            "--grid" => grid_csv = Some(next_arg(args, &mut i, "--grid")?.to_string()),
            "--dims" => dims_csv = Some(next_arg(args, &mut i, "--dims")?.to_string()),
            other => return Err(Error::InvalidArg(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let output_path =
        output_path.ok_or_else(|| Error::InvalidArg("--output is required".into()))?;
    let model = load.load_model()?;

    match mode.as_str() {
        "text" => {
            let tokens = parse_u32_csv(
                tokens_csv
                    .as_deref()
                    .ok_or_else(|| Error::InvalidArg("--tokens required for text mode".into()))?,
            )?;
            let mut session = model.new_session(tokens.len() + decode_steps + 16);
            let mut all_logits = Vec::new();
            model.prefill_tokens(&mut session, &tokens, 0)?;
            all_logits.extend_from_slice(&session.logits);
            let mut next_tok = argmax(&session.logits);
            for _ in 0..decode_steps {
                let pos = session.kv.current_pos();
                model.decode_step(&mut session, next_tok, pos)?;
                all_logits.extend_from_slice(&session.logits);
                next_tok = argmax(&session.logits);
            }
            write_f32_bin(&output_path, &all_logits)?;
        }
        "vision" => {
            let in_path = input_path.ok_or_else(|| Error::InvalidArg("--input required".into()))?;
            let grid_vals = parse_usize_csv(
                grid_csv
                    .as_deref()
                    .ok_or_else(|| Error::InvalidArg("--grid t,h,w required".into()))?,
            )?;
            if grid_vals.len() != 3 {
                return Err(Error::InvalidArg("--grid must have 3 values: t,h,w".into()));
            }
            let pixels = read_f32_bin(&in_path)?;
            let (embeds, _) =
                model.encode_patches(&pixels, &[[grid_vals[0], grid_vals[1], grid_vals[2]]])?;
            write_f32_bin(&output_path, &embeds)?;
        }
        "prefill-embed" => {
            let in_path = input_path.ok_or_else(|| Error::InvalidArg("--input required".into()))?;
            let embeds = read_f32_bin(&in_path)?;
            let h = model.config.text.hidden_size;
            let seq_len = embeds.len() / h;
            let mut session = model.new_session(seq_len + decode_steps + 16);
            let mut all_logits = Vec::new();
            model.prefill_embeddings(&mut session, &embeds, seq_len, 0)?;
            all_logits.extend_from_slice(&session.logits);
            let mut next_tok = argmax(&session.logits);
            for _ in 0..decode_steps {
                let pos = session.kv.current_pos();
                model.decode_step(&mut session, next_tok, pos)?;
                all_logits.extend_from_slice(&session.logits);
                next_tok = argmax(&session.logits);
            }
            write_f32_bin(&output_path, &all_logits)?;
        }
        "rgb-image" => {
            let in_path = input_path.ok_or_else(|| Error::InvalidArg("--input required".into()))?;
            let dims = parse_usize_csv(
                dims_csv
                    .as_deref()
                    .ok_or_else(|| Error::InvalidArg("--dims w,h required".into()))?,
            )?;
            if dims.len() != 2 {
                return Err(Error::InvalidArg("--dims must be w,h".into()));
            }
            let rgb = fs::read(&in_path)?;
            let (embeds, _) = model.encode_image_rgb(&rgb, dims[0], dims[1])?;
            write_f32_bin(&output_path, &embeds)?;
        }
        "rgb-video" => {
            let in_path = input_path.ok_or_else(|| Error::InvalidArg("--input required".into()))?;
            let dims = parse_usize_csv(
                dims_csv
                    .as_deref()
                    .ok_or_else(|| Error::InvalidArg("--dims f,w,h required".into()))?,
            )?;
            if dims.len() != 3 {
                return Err(Error::InvalidArg("--dims must be f,w,h".into()));
            }
            let rgb = fs::read(&in_path)?;
            let (embeds, _, _) = model.encode_video_rgb(&rgb, dims[0], dims[1], dims[2])?;
            write_f32_bin(&output_path, &embeds)?;
        }
        "dflash-draft" => {
            let tokens = parse_u32_csv(
                tokens_csv
                    .as_deref()
                    .ok_or_else(|| Error::InvalidArg("--tokens required for dflash-draft".into()))?,
            )?;
            let drafter = model
                .drafter
                .as_ref()
                .ok_or_else(|| Error::InvalidArg("--draft-model required for dflash-draft".into()))?;
            let steps = decode_steps.max(1);
            let block_size = drafter.config.block_size;
            let n_pred = block_size - 1;
            let vocab = model.config.text.vocab_size;
            let mut session = model.new_session(tokens.len() + steps + block_size + 16);
            model.prefill_tokens(&mut session, &tokens, 0)?;
            let mut payload = Vec::with_capacity(steps * (n_pred * vocab + n_pred));
            for step in 0..steps {
                let anchor = argmax(&session.logits);
                let anchor_pos = session.kv.current_pos();
                let drafted = {
                    let ds = session.dflash.as_mut().unwrap();
                    drafter.draft_block(
                        ds,
                        &model.config.text,
                        &model.store,
                        &model.decoder,
                        &model.backend,
                        anchor,
                        anchor_pos,
                        block_size,
                    )?
                };
                payload.extend_from_slice(
                    &session.dflash.as_ref().unwrap().scratch.draft_logits[..n_pred * vocab],
                );
                for tid in drafted {
                    payload.push(tid as f32);
                }
                if step + 1 < steps {
                    model.decode_step(&mut session, anchor, anchor_pos)?;
                }
            }
            write_f32_bin(&output_path, &payload)?;
        }
        "dflash-spec" => {
            let tokens = parse_u32_csv(
                tokens_csv
                    .as_deref()
                    .ok_or_else(|| Error::InvalidArg("--tokens required for dflash-spec".into()))?,
            )?;
            let mut session = model.new_session(tokens.len() + decode_steps + 32);
            let params = SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            };
            let gen = model.generate_from_tokens(
                &mut session,
                &tokens,
                decode_steps.max(1),
                &params,
                &[],
                |_| true,
            )?;
            let out_f32: Vec<f32> = gen.into_iter().map(|t| t as f32).collect();
            write_f32_bin(&output_path, &out_f32)?;
        }
        other => return Err(Error::InvalidArg(format!("unknown verify mode '{other}'"))),
    }
    Ok(())
}

fn argmax(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

fn parse_u32_csv(s: &str) -> Result<Vec<u32>> {
    s.split(',')
        .map(|p| {
            p.trim()
                .parse::<u32>()
                .map_err(|_| Error::InvalidArg(format!("invalid integer '{p}'")))
        })
        .collect()
}

fn parse_usize_csv(s: &str) -> Result<Vec<usize>> {
    s.split(',')
        .map(|p| {
            p.trim()
                .parse::<usize>()
                .map_err(|_| Error::InvalidArg(format!("invalid integer '{p}'")))
        })
        .collect()
}

fn read_f32_bin(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::InvalidArg(
            "f32 binary length not multiple of 4".into(),
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}
