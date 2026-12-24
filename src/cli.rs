//! Command-line interface: one-line `run`, interactive `repl`, OpenAI `serve`, and `verify`.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use crate::error::{Error, Result};
use crate::image::RgbImage;
use crate::kernels::Device;
use crate::model::sampler::SamplingParams;
use crate::model::MuseGlimmerModel;
use crate::muse_format::quantize_model_dir;
use crate::protocol::{ChannelEvent, ChannelStreamParser};
use crate::server;
use crate::tensor::DType;
use crate::tokenizer::{format_chat_template_with_options, format_system_block, ReasoningEffort};

/// Entry point for CLI argument dispatch.
pub fn run_cli(args: &[String]) -> Result<()> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "run" => cmd_run(&args[1..]),
        "repl" => cmd_repl(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "quantize" => cmd_quantize(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        other => Err(Error::InvalidArg(format!(
            "unknown subcommand '{other}' (expected: run, repl, serve, quantize, verify)"
        ))),
    }
}

fn print_usage() {
    println!(
        "muse-me — Zero-dependency Rust inference engine for Meta Muse-Glimmer-1.5-30B\n\n\
         USAGE:\n\
           muse-me run      --model <DIR> --prompt <TEXT> [OPTIONS]\n\
           muse-me repl     --model <DIR> [OPTIONS]\n\
           muse-me serve    --model <DIR> [--host 127.0.0.1] [--port 8080] [OPTIONS]\n\
           muse-me quantize --input <HF_DIR> --output <OUT_DIR> --dtype <q8_0|q4_0>\n\
           muse-me verify   --model <DIR> --mode <MODE> [OPTIONS]\n\n\
         COMMON OPTIONS:\n\
           --model <DIR|FILE>     Path to model directory (safetensors/muse/gguf) or .gguf file\n\
           --mmproj <FILE>        Optional mmproj .gguf file for multimodal vision support\n\
           --draft-model <PATH>   Optional DFlash / DFlash-2 drafter (HF dir, .muse dir, or .gguf)\n\
           --draft-tokens <N>     Optional draft tokens per block (default: block_size - 1)\n\
           --device <cpu|cuda:N>  Execution device (default: cpu)\n\
           --threads <N>          CPU worker threads (default: auto)\n\
           --max-tokens <N>       Maximum new tokens to generate (default: 128)\n\
           --temperature <F>      Sampling temperature; 0 = greedy (default: 0.0)\n\
           --top-p <F>            Nucleus sampling top-p (default: 0.9)\n\
           --top-k <N>            Top-k sampling (default: 40)\n\
           --repeat-penalty <F>   Repetition penalty (default: 1.0)\n\
           --seed <N>             RNG seed (default: 42)\n\
           --image <PATH>         Optional PPM/BMP image for multimodal inference\n\
           --system <TEXT>        Optional system prompt (aliases: -s, --system-prompt)\n\
           --system-file <PATH>   Read system prompt from file (alias: --system-prompt-file)\n\
           --reasoning-effort <L> Reasoning effort: low, medium, high, xhigh (default: xhigh)\n\
           --hide-reasoning       Suppress `to=self` reasoning output in run/repl\n\
           --raw                  Do not wrap prompt in chat template or parse channels"
    );
}

fn parse_device(s: &str) -> Result<Device> {
    if s.eq_ignore_ascii_case("cpu") {
        Ok(Device::Cpu)
    } else if s.eq_ignore_ascii_case("cuda") {
        Ok(Device::Cuda(0))
    } else if let Some(rest) = s.strip_prefix("cuda:") {
        let id: usize = rest
            .parse()
            .map_err(|_| Error::InvalidArg(format!("invalid CUDA device id '{rest}'")))?;
        Ok(Device::Cuda(id))
    } else {
        Err(Error::InvalidArg(format!(
            "unknown device '{s}' (expected cpu or cuda[:id])"
        )))
    }
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| Error::InvalidArg(format!("missing value for {flag}")))
}

fn resolve_system_prompt(
    system: Option<String>,
    system_file: Option<PathBuf>,
) -> Result<Option<String>> {
    if let Some(path) = system_file {
        let content = std::fs::read_to_string(&path).map_err(|e| {
            Error::InvalidArg(format!(
                "failed to read --system-file '{}': {e}",
                path.display()
            ))
        })?;
        let trimmed = content.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            Ok(None)
        } else {
            Ok(Some(trimmed.to_string()))
        }
    } else {
        Ok(system.filter(|s| !s.is_empty()))
    }
}

/// Formats streaming Muse-Glimmer channel events cleanly for terminal output.
struct CliChannelPrinter {
    parser: ChannelStreamParser,
    show_reasoning: bool,
    in_reasoning: bool,
}

impl CliChannelPrinter {
    fn new(show_reasoning: bool) -> Self {
        Self {
            parser: ChannelStreamParser::new(),
            show_reasoning,
            in_reasoning: false,
        }
    }

    fn push(&mut self, piece: &str, out: &mut impl Write) {
        for ev in self.parser.push(piece) {
            self.write_event(ev, out);
        }
        let _ = out.flush();
    }

    fn finish(&mut self, out: &mut impl Write) {
        for ev in self.parser.finish() {
            self.write_event(ev, out);
        }
        if self.in_reasoning {
            let _ = write!(out, "\n[/thinking]");
            self.in_reasoning = false;
        }
        let _ = out.flush();
    }

    fn write_event(&mut self, ev: ChannelEvent, out: &mut impl Write) {
        match ev {
            ChannelEvent::Reasoning(s) => {
                if self.show_reasoning {
                    if !self.in_reasoning {
                        let _ = writeln!(out, "[thinking]");
                        self.in_reasoning = true;
                    }
                    let _ = write!(out, "{s}");
                }
            }
            ChannelEvent::Commentary(s) | ChannelEvent::Content(s) => {
                if self.in_reasoning {
                    let _ = write!(out, "\n[/thinking]\n");
                    self.in_reasoning = false;
                }
                let _ = write!(out, "{s}");
            }
            ChannelEvent::ToolCall(tc) => {
                if self.in_reasoning {
                    let _ = write!(out, "\n[/thinking]\n");
                    self.in_reasoning = false;
                }
                let _ = writeln!(out, "[tool_call: {}({})]", tc.name, tc.arguments);
            }
        }
    }
}

fn cmd_run(args: &[String]) -> Result<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut draft_model_path: Option<PathBuf> = None;
    let mut draft_tokens: Option<usize> = None;
    let mut prompt = String::new();
    let mut system_prompt: Option<String> = None;
    let mut system_file: Option<PathBuf> = None;
    let mut reasoning_effort = ReasoningEffort::default();
    let mut show_reasoning = true;
    let mut image_path: Option<PathBuf> = None;
    let mut device = Device::Cpu;
    let mut threads = 0usize;
    let mut max_tokens = 128usize;
    let mut raw = false;
    let mut params = SamplingParams::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_dir = Some(PathBuf::from(next_arg(args, &mut i, "--model")?)),
            "--mmproj" => mmproj_path = Some(PathBuf::from(next_arg(args, &mut i, "--mmproj")?)),
            "--draft-model" => {
                draft_model_path = Some(PathBuf::from(next_arg(args, &mut i, "--draft-model")?))
            }
            "--draft-tokens" => {
                draft_tokens = Some(
                    next_arg(args, &mut i, "--draft-tokens")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --draft-tokens".into()))?,
                );
            }
            "--prompt" | "-p" => prompt = next_arg(args, &mut i, "--prompt")?.to_string(),
            "--system" | "-s" | "--sys" | "--system-prompt" => {
                system_prompt = Some(next_arg(args, &mut i, "--system")?.to_string());
            }
            "--system-file" | "--sysf" | "--system-prompt-file" => {
                system_file = Some(PathBuf::from(next_arg(args, &mut i, "--system-file")?));
            }
            "--reasoning-effort" => {
                reasoning_effort =
                    ReasoningEffort::parse(next_arg(args, &mut i, "--reasoning-effort")?)?;
            }
            "--hide-reasoning" => show_reasoning = false,
            "--image" | "-i" => {
                image_path = Some(PathBuf::from(next_arg(args, &mut i, "--image")?))
            }
            "--device" => device = parse_device(next_arg(args, &mut i, "--device")?)?,
            "--threads" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --threads".into()))?;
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

    let model_dir = model_dir.ok_or_else(|| Error::InvalidArg("--model is required".into()))?;
    let system_prompt = resolve_system_prompt(system_prompt, system_file)?;
    let t0 = Instant::now();
    let model = MuseGlimmerModel::load_with_options(
        &model_dir,
        mmproj_path.as_deref(),
        draft_model_path.as_deref(),
        draft_tokens,
        device,
        threads,
    )?;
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
                let piece = tok.decode_token(tid);
                if let Some(ref mut p) = printer {
                    p.push(&piece, &mut stdout);
                } else {
                    let _ = write!(stdout, "{piece}");
                    let _ = stdout.flush();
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
                let piece = tok.decode_token(tid);
                if let Some(ref mut p) = printer {
                    p.push(&piece, &mut stdout);
                } else {
                    let _ = write!(stdout, "{piece}");
                    let _ = stdout.flush();
                }
                true
            },
        )?;
        (gen, gen_start)
    };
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

fn cmd_repl(args: &[String]) -> Result<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut draft_model_path: Option<PathBuf> = None;
    let mut draft_tokens: Option<usize> = None;
    let mut system_prompt: Option<String> = None;
    let mut system_file: Option<PathBuf> = None;
    let mut reasoning_effort = ReasoningEffort::default();
    let mut show_reasoning = true;
    let mut device = Device::Cpu;
    let mut threads = 0usize;
    let mut max_tokens = 256usize;
    let mut params = SamplingParams {
        temperature: 0.7,
        ..SamplingParams::default()
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_dir = Some(PathBuf::from(next_arg(args, &mut i, "--model")?)),
            "--mmproj" => mmproj_path = Some(PathBuf::from(next_arg(args, &mut i, "--mmproj")?)),
            "--draft-model" => {
                draft_model_path = Some(PathBuf::from(next_arg(args, &mut i, "--draft-model")?))
            }
            "--draft-tokens" => {
                draft_tokens = Some(
                    next_arg(args, &mut i, "--draft-tokens")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --draft-tokens".into()))?,
                );
            }
            "--system" | "-s" | "--sys" | "--system-prompt" => {
                system_prompt = Some(next_arg(args, &mut i, "--system")?.to_string());
            }
            "--system-file" | "--sysf" | "--system-prompt-file" => {
                system_file = Some(PathBuf::from(next_arg(args, &mut i, "--system-file")?));
            }
            "--reasoning-effort" => {
                reasoning_effort =
                    ReasoningEffort::parse(next_arg(args, &mut i, "--reasoning-effort")?)?;
            }
            "--hide-reasoning" => show_reasoning = false,
            "--device" => device = parse_device(next_arg(args, &mut i, "--device")?)?,
            "--threads" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --threads".into()))?;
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
            other => return Err(Error::InvalidArg(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| Error::InvalidArg("--model is required".into()))?;
    let mut system_prompt = resolve_system_prompt(system_prompt, system_file)?;
    let model = MuseGlimmerModel::load_with_options(
        &model_dir,
        mmproj_path.as_deref(),
        draft_model_path.as_deref(),
        draft_tokens,
        device,
        threads,
    )?;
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
                    printer.push(&tok.decode_token(tid), &mut stdout);
                    true
                },
            )?;
        } else {
            let turn_text = format!("{turn_prefix}<|start|>user<|message|>{line}<|eot|><|start|>assistant");
            let turn_ids = tok.encode(&turn_text);
            model.generate_from_tokens(
                &mut session,
                &turn_ids,
                max_tokens,
                &params,
                &stop_tokens,
                |tid| {
                    printer.push(&tok.decode_token(tid), &mut stdout);
                    true
                },
            )?;
        }
        printer.finish(&mut stdout);
        println!();
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut draft_model_path: Option<PathBuf> = None;
    let mut draft_tokens: Option<usize> = None;
    let mut system_prompt: Option<String> = None;
    let mut system_file: Option<PathBuf> = None;
    let mut reasoning_effort = ReasoningEffort::default();
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut model_name = "Muse-Glimmer-1.5-30B".to_string();
    let mut device = Device::Cpu;
    let mut threads = 0usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_dir = Some(PathBuf::from(next_arg(args, &mut i, "--model")?)),
            "--mmproj" => mmproj_path = Some(PathBuf::from(next_arg(args, &mut i, "--mmproj")?)),
            "--draft-model" => {
                draft_model_path = Some(PathBuf::from(next_arg(args, &mut i, "--draft-model")?))
            }
            "--draft-tokens" => {
                draft_tokens = Some(
                    next_arg(args, &mut i, "--draft-tokens")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --draft-tokens".into()))?,
                );
            }
            "--system" | "-s" | "--sys" | "--system-prompt" => {
                system_prompt = Some(next_arg(args, &mut i, "--system")?.to_string());
            }
            "--system-file" | "--sysf" | "--system-prompt-file" => {
                system_file = Some(PathBuf::from(next_arg(args, &mut i, "--system-file")?));
            }
            "--reasoning-effort" => {
                reasoning_effort =
                    ReasoningEffort::parse(next_arg(args, &mut i, "--reasoning-effort")?)?;
            }
            "--host" => host = next_arg(args, &mut i, "--host")?.to_string(),
            "--port" => {
                port = next_arg(args, &mut i, "--port")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --port".into()))?;
            }
            "--model-name" => model_name = next_arg(args, &mut i, "--model-name")?.to_string(),
            "--device" => device = parse_device(next_arg(args, &mut i, "--device")?)?,
            "--threads" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --threads".into()))?;
            }
            other => return Err(Error::InvalidArg(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| Error::InvalidArg("--model is required".into()))?;
    let system_prompt = resolve_system_prompt(system_prompt, system_file)?;
    let model = Arc::new(MuseGlimmerModel::load_with_options(
        &model_dir,
        mmproj_path.as_deref(),
        draft_model_path.as_deref(),
        draft_tokens,
        device,
        threads,
    )?);
    server::serve(model, model_name, &host, port, system_prompt, reasoning_effort)
}

fn cmd_quantize(args: &[String]) -> Result<()> {
    let mut input_dir: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;
    let mut dtype_str = "q8_0".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input_dir = Some(PathBuf::from(next_arg(args, &mut i, "--input")?)),
            "--output" | "-o" => {
                output_dir = Some(PathBuf::from(next_arg(args, &mut i, "--output")?))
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

/// Machine-readable tensor verification subcommand used by `scripts/cross_verify.py`.
fn cmd_verify(args: &[String]) -> Result<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut draft_model_path: Option<PathBuf> = None;
    let mut draft_tokens: Option<usize> = None;
    let mut mode = String::new();
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut tokens_csv: Option<String> = None;
    let mut decode_steps = 0usize;
    let mut grid_csv: Option<String> = None;
    let mut dims_csv: Option<String> = None;
    let mut device = Device::Cpu;
    let mut threads = 2usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_dir = Some(PathBuf::from(next_arg(args, &mut i, "--model")?)),
            "--mmproj" => mmproj_path = Some(PathBuf::from(next_arg(args, &mut i, "--mmproj")?)),
            "--draft-model" => {
                draft_model_path = Some(PathBuf::from(next_arg(args, &mut i, "--draft-model")?))
            }
            "--draft-tokens" => {
                draft_tokens = Some(
                    next_arg(args, &mut i, "--draft-tokens")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --draft-tokens".into()))?,
                );
            }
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
            "--device" => device = parse_device(next_arg(args, &mut i, "--device")?)?,
            "--threads" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --threads".into()))?;
            }
            other => return Err(Error::InvalidArg(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| Error::InvalidArg("--model is required".into()))?;
    let output_path =
        output_path.ok_or_else(|| Error::InvalidArg("--output is required".into()))?;
    let model = MuseGlimmerModel::load_with_options(
        &model_dir,
        mmproj_path.as_deref(),
        draft_model_path.as_deref(),
        draft_tokens,
        device,
        threads,
    )?;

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

fn read_f32_bin(path: &PathBuf) -> Result<Vec<f32>> {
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

fn write_f32_bin(path: &PathBuf, data: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}
