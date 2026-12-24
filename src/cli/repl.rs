//! Interactive multi-turn REPL subcommand (`muse-me repl`).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use crate::chat::tokenizer::format_system_block;
use crate::core::error::{Error, Result};
use crate::core::image::RgbImage;
use crate::model::sampler::SamplingParams;

use super::{next_arg, CliChannelPrinter, ModelLoadArgs};

pub(super) fn cmd_repl(args: &[String]) -> Result<()> {
    let mut load = ModelLoadArgs::new(0);
    let mut show_reasoning = true;
    let mut max_tokens = 256usize;
    let mut params = SamplingParams {
        temperature: 0.7,
        ..SamplingParams::default()
    };

    let mut i = 0;
    while i < args.len() {
        if load.try_parse_common(args, &mut i)? || load.try_parse_prompt(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--hide-reasoning" => show_reasoning = false,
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
            other => return Err(Error::InvalidArg(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let mut system_prompt = load.resolve_system_prompt()?;
    let reasoning_effort = load.reasoning_effort;
    let model = load.load_model()?;
    let tok = model
        .tokenizer
        .as_ref()
        .ok_or_else(|| Error::Tokenizer("tokenizer.json not found in model directory".into()))?;

    let mut stop_tokens = Vec::new();
    if let Some(eot) = tok.token_to_id("<|eot|>") {
        stop_tokens.push(eot);
    }

    let mut session = model.new_session(2048);
    let mut pending_image: Option<RgbImage> = None;
    let mut first_turn = true;

    println!(
        "muse-me REPL ({}, vision: {}) — type /help for commands, /quit to exit",
        model.backend.describe(),
        if model.vision.is_some() { "enabled" } else { "none" }
    );

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("> ");
        stdout.flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/quit" || line == "/exit" {
            break;
        }
        if line == "/help" {
            println!("Commands:\n  /reset            Clear conversation KV cache\n  /system [TEXT]    Show, set, or clear (/system clear) the system prompt\n  /reasoning        Toggle displaying `to=self` reasoning blocks\n  /image <PATH>     Attach a PPM/BMP image to the next prompt\n  /quit             Exit REPL");
            continue;
        }
        if line == "/reasoning" {
            show_reasoning = !show_reasoning;
            println!(
                "[reasoning display: {}]",
                if show_reasoning { "shown" } else { "hidden" }
            );
            continue;
        }
        if line == "/system" {
            match system_prompt.as_deref() {
                Some(s) => println!("[system prompt: {s}]"),
                None => println!("[system prompt: none]"),
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("/system ") {
            let trimmed = rest.trim();
            if trimmed.is_empty() || trimmed == "clear" {
                system_prompt = None;
                println!("[system prompt cleared; KV cache reset]");
            } else {
                system_prompt = Some(trimmed.to_string());
                println!("[system prompt updated; KV cache reset]");
            }
            session.reset();
            pending_image = None;
            first_turn = true;
            continue;
        }
        if line == "/reset" {
            session.reset();
            pending_image = None;
            first_turn = true;
            println!("[KV cache reset]");
            continue;
        }
        if let Some(path) = line.strip_prefix("/image ") {
            match RgbImage::from_file(PathBuf::from(path.trim()).as_path()) {
                Ok(img) => {
                    println!("[attached image {}x{}]", img.width, img.height);
                    pending_image = Some(img);
                }
                Err(e) => eprintln!("failed to load image: {e}"),
            }
            continue;
        }

        let turn_prefix = if first_turn {
            first_turn = false;
            format!(
                "<|begin_of_text|>{}",
                format_system_block(system_prompt.as_deref(), reasoning_effort)
            )
        } else {
            "<|eot|>".to_string()
        };

        let mut utf8_dec = tok.streaming_decoder();
        let mut printer = CliChannelPrinter::new(show_reasoning);
        if let Some(img) = pending_image.take() {
            let (mm_embeds, mm_tokens) =
                model.encode_image_rgb(&img.data, img.width, img.height)?;
            let pre_s = format!("{turn_prefix}<|start|>user<|message|><|image_start|>");
            let suf_s = format!("<|image_end|>{line}<|eot|><|start|>assistant");
            let pre_ids = tok.encode(&pre_s);
            let suf_ids = tok.encode(&suf_s);
            model.generate_multimodal(
                &mut session,
                &pre_ids,
                &mm_embeds,
                mm_tokens,
                &suf_ids,
                max_tokens,
                &params,
                &stop_tokens,
                |tid| {
                    let piece = utf8_dec.push(tid);
                    if !piece.is_empty() {
                        printer.push(&piece, &mut stdout);
                    }
                    true
                },
            )?;
        } else {
            let turn_text = format!(
                "{turn_prefix}<|start|>user<|message|>{line}<|eot|><|start|>assistant"
            );
            let turn_ids = tok.encode(&turn_text);
            model.generate_from_tokens(
                &mut session,
                &turn_ids,
                max_tokens,
                &params,
                &stop_tokens,
                |tid| {
                    let piece = utf8_dec.push(tid);
                    if !piece.is_empty() {
                        printer.push(&piece, &mut stdout);
                    }
                    true
                },
            )?;
        }
        let tail = utf8_dec.flush();
        if !tail.is_empty() {
            printer.push(&tail, &mut stdout);
        }
        printer.finish(&mut stdout);
        println!();
    }
    Ok(())
}
