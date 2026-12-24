//! OpenAI HTTP server subcommand (`muse-me serve`).

use std::sync::Arc;

use crate::core::error::{Error, Result};
use crate::server;

use super::{next_arg, ModelLoadArgs};

pub(super) fn cmd_serve(args: &[String]) -> Result<()> {
    let mut load = ModelLoadArgs::new(0);
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut model_name = "Muse-Glimmer-1.5-30B".to_string();

    let mut i = 0;
    while i < args.len() {
        if load.try_parse_common(args, &mut i)? || load.try_parse_prompt(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--host" => host = next_arg(args, &mut i, "--host")?.to_string(),
            "--port" => {
                port = next_arg(args, &mut i, "--port")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --port".into()))?;
            }
            "--model-name" => model_name = next_arg(args, &mut i, "--model-name")?.to_string(),
            other => return Err(Error::InvalidArg(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let system_prompt = load.resolve_system_prompt()?;
    let reasoning_effort = load.reasoning_effort;
    let model = Arc::new(load.load_model()?);
    server::serve(model, model_name, &host, port, system_prompt, reasoning_effort)
}
