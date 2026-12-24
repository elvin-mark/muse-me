//! Command-line interface: `run`, `repl`, `serve`, `quantize`, and `verify`.

mod quantize;
mod repl;
mod run;
mod serve;
mod verify;

use std::io::Write;
use std::path::PathBuf;

use crate::chat::protocol::{ChannelEvent, ChannelStreamParser};
use crate::chat::tokenizer::ReasoningEffort;
use crate::core::error::{Error, Result};
use crate::kernels::Device;
use crate::model::MuseGlimmerModel;

/// Entry point for CLI argument dispatch.
pub fn run_cli(args: &[String]) -> Result<()> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "run" => run::cmd_run(&args[1..]),
        "repl" => repl::cmd_repl(&args[1..]),
        "serve" => serve::cmd_serve(&args[1..]),
        "quantize" => quantize::cmd_quantize(&args[1..]),
        "verify" => verify::cmd_verify(&args[1..]),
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

/// Shared model-loading and prompt-configuration flags across `run`, `repl`, `serve`, and `verify`.
pub(crate) struct ModelLoadArgs {
    pub model_dir: Option<PathBuf>,
    pub mmproj_path: Option<PathBuf>,
    pub draft_model_path: Option<PathBuf>,
    pub draft_tokens: Option<usize>,
    pub device: Device,
    pub threads: usize,
    pub system_prompt: Option<String>,
    pub system_file: Option<PathBuf>,
    pub reasoning_effort: ReasoningEffort,
}

impl ModelLoadArgs {
    pub fn new(default_threads: usize) -> Self {
        Self {
            model_dir: None,
            mmproj_path: None,
            draft_model_path: None,
            draft_tokens: None,
            device: Device::Cpu,
            threads: default_threads,
            system_prompt: None,
            system_file: None,
            reasoning_effort: ReasoningEffort::default(),
        }
    }

    /// Try to parse a shared model-loading flag at `args[*i]`. Returns `Ok(true)` if consumed.
    pub fn try_parse_common(&mut self, args: &[String], i: &mut usize) -> Result<bool> {
        match args[*i].as_str() {
            "--model" | "-m" => {
                self.model_dir = Some(PathBuf::from(next_arg(args, i, "--model")?));
            }
            "--mmproj" => {
                self.mmproj_path = Some(PathBuf::from(next_arg(args, i, "--mmproj")?));
            }
            "--draft-model" => {
                self.draft_model_path = Some(PathBuf::from(next_arg(args, i, "--draft-model")?));
            }
            "--draft-tokens" => {
                self.draft_tokens = Some(
                    next_arg(args, i, "--draft-tokens")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --draft-tokens".into()))?,
                );
            }
            "--device" => self.device = parse_device(next_arg(args, i, "--device")?)?,
            "--threads" => {
                self.threads = next_arg(args, i, "--threads")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --threads".into()))?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Try to parse shared chat prompt flags (`--system`, `--system-file`, `--reasoning-effort`).
    pub fn try_parse_prompt(&mut self, args: &[String], i: &mut usize) -> Result<bool> {
        match args[*i].as_str() {
            "--system" | "-s" | "--sys" | "--system-prompt" => {
                self.system_prompt = Some(next_arg(args, i, "--system")?.to_string());
            }
            "--system-file" | "--sysf" | "--system-prompt-file" => {
                self.system_file = Some(PathBuf::from(next_arg(args, i, "--system-file")?));
            }
            "--reasoning-effort" => {
                self.reasoning_effort =
                    ReasoningEffort::parse(next_arg(args, i, "--reasoning-effort")?)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn resolve_system_prompt(&mut self) -> Result<Option<String>> {
        resolve_system_prompt(self.system_prompt.take(), self.system_file.take())
    }

    pub fn load_model(&self) -> Result<MuseGlimmerModel> {
        let model_dir = self
            .model_dir
            .as_ref()
            .ok_or_else(|| Error::InvalidArg("--model is required".into()))?;
        MuseGlimmerModel::load_with_options(
            model_dir,
            self.mmproj_path.as_deref(),
            self.draft_model_path.as_deref(),
            self.draft_tokens,
            self.device,
            self.threads,
        )
    }
}

pub(crate) fn parse_device(s: &str) -> Result<Device> {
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

pub(crate) fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str> {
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
pub(crate) struct CliChannelPrinter {
    parser: ChannelStreamParser,
    show_reasoning: bool,
    in_reasoning: bool,
}

impl CliChannelPrinter {
    pub fn new(show_reasoning: bool) -> Self {
        Self {
            parser: ChannelStreamParser::new(),
            show_reasoning,
            in_reasoning: false,
        }
    }

    pub fn push(&mut self, piece: &str, out: &mut impl Write) {
        for ev in self.parser.push(piece) {
            self.write_event(ev, out);
        }
        let _ = out.flush();
    }

    pub fn finish(&mut self, out: &mut impl Write) {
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
