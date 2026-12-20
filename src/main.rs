use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(e) = muse_me::cli::run_cli(&args) {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
