//! `muse-me`: Zero-dependency Rust inference engine optimized for Meta's
//! `meta-models/Muse-Glimmer-1.5-30B` multimodal language model.

pub mod cli;
pub mod config;
pub mod error;
pub mod gguf;
pub mod image;
pub mod json;
pub mod kernels;
pub mod mmap;
pub mod model;
pub mod muse_format;
pub mod protocol;
pub mod safetensors;
pub mod server;
pub mod tensor;
pub mod threadpool;
pub mod tokenizer;
