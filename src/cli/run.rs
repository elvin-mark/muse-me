//! One-line inference subcommand (`muse-me run`).

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use crate::chat::tokenizer::format_chat_template_with_options;
use crate::core::error::{Error, Result};
use crate::core::image::RgbImage;
use crate::model::sampler::SamplingParams;

use super::{next_arg, CliChannelPrinter, ModelLoadArgs};

pub(super) fn cmd_run(args: &[String]) -> Result<()> {
    let mut load = ModelLoadArgs::new(0);
    let mut prompt = String::new();
    let mut show_reasoning = true;
    let mut image_path: Option<PathBuf> = None;
    let mut max_tokens = 128usize;
    let mut raw = false;
    let mut params = SamplingParams::default();

    let mut i = 0;
    while i < args.len() {
        if load.try_parse_common(args, &mut i)? || load.try_parse_prompt(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--prompt" | "-p" => prompt = next_arg(args, &mut i, "--prompt")?.to_string(),
            "--hide-reasoning" => show_reasoning = false,
            "--image" | "-i" => {
                image_path = Some(PathBuf::from(next_arg(args, &mut i, "--image")?));
            }
            "--max-tokens" => {
                max_tokens = next_arg(args, &mut i, "--max-tokens")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --max-tokens".into()))?;
            }
            "--temperature" => {
                params.temperature = next_arg(args, &mut i, "--temperature")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --temperature".into()))?;
            }
            "--top-p" => {
                params.top_p = next_arg(args, &mut i, "--top-p")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --top-p".into()))?;
            }
            "--top-k" => {
                params.top_k = next_arg(args, &mut i, "--top-k")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --top-k".into()))?;
            }
            "--repeat-penalty" => {
                params.repeat_penalty = next_arg(args, &mut i, "--repeat-penalty")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --repeat-penalty".into()))?;
            }
            "--seed" => {
                params.seed = next_arg(args, &mut i, "--seed")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --seed".into()))?;
            }
            "--raw" => raw = true,
            other => return Err(Error::InvalidArg(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let system_prompt = load.resolve_system_prompt()?;
    let reasoning_effort = load.reasoning_effort;
    let t0 = Instant::now();
    let model = load.load_model()?;
    let tok = model
        .tokenizer
        .as_ref()
        .ok_or_else(|| Error::Tokenizer("tokenizer.json not found in model directory".into()))?;
    eprintln!(
        "Loaded model in {:.2}s on {} (vision: {}, drafter: {})",
        t0.elapsed().as_secs_f64(),
        model.backend.describe(),
        if model.vision.is_some() { "enabled" } else { "none" },
        match model.drafter.as_ref() {
            Some(d) => {
                let d_dev = if model.backend.cuda.as_ref().is_some_and(|c| c.has_dflash()) {
                    "gpu"
                } else {
                    "cpu"
                };
                format!(
                    "dflash2(block={}, draft={}, {})",
                    d.config.block_size, d.max_draft_tokens, d_dev
                )
            }
            None => "none".to_string(),
        }
    );

    let mut stop_tokens = Vec::new();
    if let Some(eot) = tok.token_to_id("<|eot|>") {
        stop_tokens.push(eot);
    }

    let mut session = model.new_session(1024);
    let mut first_token_at: Option<Instant> = None;
    let prompt_token_count: usize;
    let mut stdout = io::stdout();
    let mut utf8_dec = tok.streaming_decoder();
    let mut printer = if raw {
        None
    } else {
        Some(CliChannelPrinter::new(show_reasoning))
    };

    let (gen, gen_start) = if let Some(img_path) = image_path {
        let vis_t0 = Instant::now();
        let img = RgbImage::from_file(&img_path)?;
        let (mm_embeds, mm_tokens) = model.encode_image_rgb(&img.data, img.width, img.height)?;
        eprintln!(
            "[vision: {}x{} -> {} tokens in {:.2}s]",
            img.width,
            img.height,
            mm_tokens,
            vis_t0.elapsed().as_secs_f64()
        );
        let gen_start = Instant::now();
        let eff_prompt = if raw {
            prompt.clone()
        } else {
            let mut msgs = Vec::with_capacity(2);
            if let Some(ref sys) = system_prompt {
                msgs.push(("system".into(), sys.clone()));
            }
            msgs.push((
                "user".into(),
                format!("<|image_start|><|patch|><|image_end|>{prompt}"),
            ));
            format_chat_template_with_options(&msgs, true, reasoning_effort)
        };
        let (pre_s, suf_s) = eff_prompt
            .split_once("<|patch|>")
            .unwrap_or(("", eff_prompt.as_str()));
        let pre_ids = tok.encode(pre_s);
        let suf_ids = tok.encode(suf_s);
        prompt_token_count = pre_ids.len() + mm_tokens + suf_ids.len();
        let gen = model.generate_multimodal(
            &mut session,
            &pre_ids,
            &mm_embeds,
            mm_tokens,
            &suf_ids,
            max_tokens,
            &params,
            &stop_tokens,
            |tid| {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                let piece = utf8_dec.push(tid);
                if !piece.is_empty() {
                    if let Some(ref mut p) = printer {
                        p.push(&piece, &mut stdout);
                    } else {
                        let _ = write!(stdout, "{piece}");
                        let _ = stdout.flush();
                    }
                }
                true
            },
        )?;
        (gen, gen_start)
    } else {
        let gen_start = Instant::now();
        let eff_prompt = if raw {
            prompt.clone()
        } else {
            let mut msgs = Vec::with_capacity(2);
            if let Some(ref sys) = system_prompt {
                msgs.push(("system".into(), sys.clone()));
            }
            msgs.push(("user".into(), prompt));
            format_chat_template_with_options(&msgs, true, reasoning_effort)
        };
        let prompt_ids = tok.encode(&eff_prompt);
        prompt_token_count = prompt_ids.len();
        let gen = model.generate_from_tokens(
            &mut session,
            &prompt_ids,
            max_tokens,
            &params,
            &stop_tokens,
            |tid| {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                let piece = utf8_dec.push(tid);
                if !piece.is_empty() {
                    if let Some(ref mut p) = printer {
                        p.push(&piece, &mut stdout);
                    } else {
                        let _ = write!(stdout, "{piece}");
                        let _ = stdout.flush();
                    }
                }
                true
            },
        )?;
        (gen, gen_start)
    };
    let tail = utf8_dec.flush();
    if !tail.is_empty() {
        if let Some(ref mut p) = printer {
            p.push(&tail, &mut stdout);
        } else {
            let _ = write!(stdout, "{tail}");
            let _ = stdout.flush();
        }
    }
    if let Some(ref mut p) = printer {
        p.finish(&mut stdout);
    }
    println!();

    let total_dt = gen_start.elapsed().as_secs_f64();
    if let Some(t_first) = first_token_at {
        let prefill_dt = t_first.duration_since(gen_start).as_secs_f64();
        let decode_dt = t_first.elapsed().as_secs_f64();
        let decode_tokens = gen.len().saturating_sub(1);
        let prefill_tps = if prefill_dt > 0.0 {
            prompt_token_count as f64 / prefill_dt
        } else {
            0.0
        };
        let decode_tps = if decode_dt > 0.0 && decode_tokens > 0 {
            decode_tokens as f64 / decode_dt
        } else if total_dt > 0.0 {
            gen.len() as f64 / total_dt
        } else {
            0.0
        };
        eprintln!(
            "[prefill: {} tokens in {:.2}s ({:.2} tok/s) | decode: {} tokens in {:.2}s ({:.2} tok/s)]",
            prompt_token_count, prefill_dt, prefill_tps, gen.len(), decode_dt, decode_tps
        );
        if session.spec_stats.draft_steps > 0 {
            let s = &session.spec_stats;
            let rate = 100.0 * s.accepted_tokens as f64 / s.drafted_tokens.max(1) as f64;
            let mean_len = (s.accepted_tokens + s.draft_steps) as f64 / s.draft_steps as f64;
            eprintln!(
                "[dflash: {} steps, {}/{} accepted ({:.1}%), mean accepted+bonus={:.2} tok/step]",
                s.draft_steps, s.accepted_tokens, s.drafted_tokens, rate, mean_len
            );
        }
    } else {
        eprintln!("[generated 0 tokens in {:.2}s]", total_dt);
    }
    Ok(())
}
