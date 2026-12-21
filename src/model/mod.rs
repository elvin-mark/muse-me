//! High-level `MuseGlimmerModel` engine combining decoder, vision tower, KV cache, and generation.

pub mod decoder;
pub mod kv_cache;
pub mod sampler;
pub mod vision;

use std::path::Path;

use crate::config::MuseGlimmerConfig;
use crate::error::{Error, Result};
use crate::kernels::cuda::GpuKvCache;
use crate::kernels::{Backend, Device};
use crate::model::decoder::{DecoderScratch, TextDecoder};
use crate::model::kv_cache::KvCache;
use crate::model::sampler::{apply_repeat_penalty, sample_token, Rng, SamplingParams};
use crate::model::vision::VisionEncoder;
use crate::safetensors::SafetensorsStore;
use crate::tokenizer::Tokenizer;

/// Complete loaded Muse-Glimmer-1.5-30B inference engine.
pub struct MuseGlimmerModel {
    pub config: MuseGlimmerConfig,
    pub store: SafetensorsStore,
    pub backend: Backend,
    pub decoder: TextDecoder,
    pub vision: Option<VisionEncoder>,
    pub tokenizer: Option<Tokenizer>,
}

/// Per-session mutable state (KV cache + scratch workspace).
pub struct InferenceSession {
    pub kv: KvCache,
    pub gpu_kv: Option<GpuKvCache>,
    pub scratch: DecoderScratch,
    pub logits: Vec<f32>,
}

impl InferenceSession {
    pub fn new(model: &MuseGlimmerModel, initial_full_cap: usize) -> Self {
        let gpu_kv = model
            .backend
            .cuda
            .as_ref()
            .and_then(|c| c.decoder_offload_summary())
            .filter(|(n_gpu, _, _)| *n_gpu > 0)
            .and_then(|(n_gpu, _, _)| {
                GpuKvCache::new(&model.config.text, n_gpu, initial_full_cap).ok()
            });
        Self {
            kv: KvCache::new(&model.config.text, initial_full_cap),
            gpu_kv,
            scratch: DecoderScratch::new(),
            logits: vec![0.0f32; model.config.text.vocab_size],
        }
    }

    pub fn reset(&mut self) {
        self.kv.reset();
    }
}

impl MuseGlimmerModel {
    /// Load a Muse-Glimmer model from a HuggingFace directory (`*.safetensors`),
    /// quantized `.muse` directory, or standalone/directory `.gguf` file(s).
    pub fn load(model_path: &Path, device: Device, num_threads: usize) -> Result<Self> {
        Self::load_with_mmproj(model_path, None, device, num_threads)
    }

    /// Load a Muse-Glimmer model with an optional separate `mmproj` GGUF vision projector file.
    pub fn load_with_mmproj(
        model_path: &Path,
        mmproj_path: Option<&Path>,
        device: Device,
        num_threads: usize,
    ) -> Result<Self> {
        let extra: Vec<&Path> = mmproj_path.into_iter().collect();
        let store = SafetensorsStore::open_with_extra(model_path, &extra)?;
        let base_dir = if model_path.is_dir() {
            model_path
        } else {
            model_path.parent().unwrap_or(Path::new("."))
        };

        let cfg_file = base_dir.join("config.json");
        let config = if cfg_file.is_file() {
            MuseGlimmerConfig::from_path(&cfg_file)?
        } else if !store.gguf_meta().is_empty() {
            crate::gguf::config_from_gguf(store.gguf_meta())?
        } else {
            return Err(Error::Config(format!(
                "no config.json found in '{}' and no GGUF metadata available",
                base_dir.display()
            )));
        };

        let backend = Backend::new(device, num_threads)?;
        let decoder = TextDecoder::load(&config.text, &store)?;
        decoder.prepare_cuda(&config.text, &store, &backend)?;
        let vision = if let Some(ref vcfg) = config.vision {
            if store
                .get_any(&[
                    "model.vision_tower.patch_embedder.patch_embedding.weight",
                    "vision_tower.patch_embedder.patch_embedding.weight",
                    "vision.patch_embedder.patch_embedding.weight",
                ])
                .is_some()
            {
                Some(VisionEncoder::load(vcfg, &store)?)
            } else {
                None
            }
        } else {
            None
        };

        let tok_path = base_dir.join("tokenizer.json");
        let tokenizer = if tok_path.is_file() {
            Some(Tokenizer::from_file(&tok_path)?)
        } else if !store.gguf_meta().is_empty() {
            crate::gguf::tokenizer_from_gguf(store.gguf_meta())
        } else {
            None
        };

        Ok(Self {
            config,
            store,
            backend,
            decoder,
            vision,
            tokenizer,
        })
    }

    /// Create a fresh inference session with its own KV cache and scratch buffers.
    pub fn new_session(&self, initial_full_cap: usize) -> InferenceSession {
        InferenceSession::new(self, initial_full_cap)
    }

    /// Prefill a sequence of token IDs starting at `start_pos`.
    pub fn prefill_tokens<'a>(
        &self,
        session: &'a mut InferenceSession,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<&'a [f32]> {
        self.decoder.forward_tokens(
            &self.config.text,
            &self.store,
            &self.backend,
            &mut session.kv,
            session.gpu_kv.as_mut(),
            &mut session.scratch,
            tokens,
            start_pos,
            &mut session.logits,
        )?;
        Ok(&session.logits)
    }

    /// Decode a single token at `pos`.
    pub fn decode_step<'a>(
        &self,
        session: &'a mut InferenceSession,
        token: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        self.prefill_tokens(session, &[token], pos)
    }

    /// Prefill pre-computed embeddings `[seq_len, hidden_size]` starting at `start_pos`.
    pub fn prefill_embeddings<'a>(
        &self,
        session: &'a mut InferenceSession,
        embeddings: &[f32],
        seq_len: usize,
        start_pos: usize,
    ) -> Result<&'a [f32]> {
        self.decoder.forward_embeddings(
            &self.config.text,
            &self.store,
            &self.backend,
            &mut session.kv,
            session.gpu_kv.as_mut(),
            &mut session.scratch,
            embeddings,
            seq_len,
            start_pos,
            &mut session.logits,
        )?;
        Ok(&session.logits)
    }

    /// Encode pre-patchified vision inputs into text-space embeddings.
    pub fn encode_patches(
        &self,
        pixel_values: &[f32],
        grid_thw: &[[usize; 3]],
    ) -> Result<(Vec<f32>, usize)> {
        let vis = self
            .vision
            .as_ref()
            .ok_or_else(|| Error::Model("vision encoder not loaded".into()))?;
        vis.encode_patches(
            &self.config,
            &self.store,
            &self.backend,
            pixel_values,
            grid_thw,
        )
    }

    /// Encode an RGB image `[height, width, 3]` into text-space embeddings.
    pub fn encode_image_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let vis = self
            .vision
            .as_ref()
            .ok_or_else(|| Error::Model("vision encoder not loaded".into()))?;
        vis.encode_image_rgb(&self.config, &self.store, &self.backend, rgb, width, height)
    }

    /// Encode RGB video frames `[num_frames, height, width, 3]` into text-space embeddings.
    pub fn encode_video_rgb(
        &self,
        frames_rgb: &[u8],
        num_frames: usize,
        width: usize,
        height: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let vis = self
            .vision
            .as_ref()
            .ok_or_else(|| Error::Model("vision encoder not loaded".into()))?;
        vis.encode_video_rgb(
            &self.config,
            &self.store,
            &self.backend,
            frames_rgb,
            num_frames,
            width,
            height,
        )
    }

    /// Autoregressive text generation from token IDs, invoking `on_token` for each generated token.
    /// Returns the list of generated token IDs.
    pub fn generate_from_tokens<F>(
        &self,
        session: &mut InferenceSession,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        stop_tokens: &[u32],
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(Error::Model("prompt_tokens cannot be empty".into()));
        }
        let start_pos = session.kv.current_pos();
        self.prefill_tokens(session, prompt_tokens, start_pos)?;
        self.run_decode_loop(session, max_new_tokens, params, stop_tokens, &mut on_token)
    }

    /// Autoregressive multimodal generation: splices `mm_embeds` between `prefix_tokens` and `suffix_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_multimodal<F>(
        &self,
        session: &mut InferenceSession,
        prefix_tokens: &[u32],
        mm_embeds: &[f32],
        mm_tokens: usize,
        suffix_tokens: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        stop_tokens: &[u32],
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        let h = self.config.text.hidden_size;
        let total = prefix_tokens.len() + mm_tokens + suffix_tokens.len();
        let mut combined = vec![0.0f32; total * h];
        if !prefix_tokens.is_empty() {
            self.decoder.embed_tokens(
                &self.config.text,
                &self.store,
                &self.backend,
                prefix_tokens,
                &mut combined[..prefix_tokens.len() * h],
            )?;
        }
        let mm_start = prefix_tokens.len() * h;
        combined[mm_start..mm_start + mm_tokens * h].copy_from_slice(mm_embeds);
        if !suffix_tokens.is_empty() {
            let suf_start = (prefix_tokens.len() + mm_tokens) * h;
            self.decoder.embed_tokens(
                &self.config.text,
                &self.store,
                &self.backend,
                suffix_tokens,
                &mut combined[suf_start..],
            )?;
        }

        let start_pos = session.kv.current_pos();
        self.prefill_embeddings(session, &combined, total, start_pos)?;
        self.run_decode_loop(session, max_new_tokens, params, stop_tokens, &mut on_token)
    }

    fn run_decode_loop<F>(
        &self,
        session: &mut InferenceSession,
        max_new_tokens: usize,
        params: &SamplingParams,
        stop_tokens: &[u32],
        on_token: &mut F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        let mut rng = Rng::new(params.seed);
        let mut generated = Vec::with_capacity(max_new_tokens);
        let eos = self.config.text.eos_token_id;
        let max_pos = self.config.text.max_position_embeddings;

        for _ in 0..max_new_tokens {
            apply_repeat_penalty(
                &mut session.logits,
                &generated,
                params.repeat_penalty,
                params.repeat_last_n,
            );
            let next_tok = sample_token(&mut session.logits, params, &mut rng);
            if next_tok == eos || stop_tokens.contains(&next_tok) {
                break;
            }
            generated.push(next_tok);
            if !on_token(next_tok) {
                break;
            }
            let pos = session.kv.current_pos();
            if pos >= max_pos {
                break;
            }
            self.decode_step(session, next_tok, pos)?;
        }
        Ok(generated)
    }
}
