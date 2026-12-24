//! Error types for the `muse-me` inference engine.

use std::fmt;
use std::io;

/// Convenient result alias for `muse-me`.
pub type Result<T> = std::result::Result<T, Error>;

/// Structured error type covering I/O, parsing, model loading, and inference failures.
#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Json(String),
    Config(String),
    Safetensors(String),
    Tensor(String),
    Tokenizer(String),
    Model(String),
    Image(String),
    Server(String),
    Cuda(String),
    InvalidArg(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Json(m) => write!(f, "JSON error: {m}"),
            Error::Config(m) => write!(f, "config error: {m}"),
            Error::Safetensors(m) => write!(f, "safetensors error: {m}"),
            Error::Tensor(m) => write!(f, "tensor error: {m}"),
            Error::Tokenizer(m) => write!(f, "tokenizer error: {m}"),
            Error::Model(m) => write!(f, "model error: {m}"),
            Error::Image(m) => write!(f, "image error: {m}"),
            Error::Server(m) => write!(f, "server error: {m}"),
            Error::Cuda(m) => write!(f, "CUDA error: {m}"),
            Error::InvalidArg(m) => write!(f, "invalid argument: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}
