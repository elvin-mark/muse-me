//! High-level `MuseGlimmerModel` engine combining decoder, vision tower, KV cache, and generation.

pub mod config;
pub mod decoder;
pub mod dflash;
pub mod kv_cache;
pub mod sampler;
pub mod vision;

use std::path::Path;

use crate::model::config::MuseGlimmerConfig;
use crate::core::error::{Error, Result};
use crate::kernels::cuda::GpuKvCache;
use crate::kernels::{Backend, Device};
use crate::model::decoder::{DecoderScratch, HiddenTap, TextDecoder};
use crate::model::dflash::{DFlashDrafter, DFlashSession};
use crate::model::kv_cache::KvCache;
use crate::model::sampler::{apply_repeat_penalty, sample_token, Rng, SamplingParams};
use crate::model::vision::VisionEncoder;
use crate::formats::safetensors::SafetensorsStore;
use crate::chat::tokenizer::Tokenizer;

/// Cumulative speculative decoding telemetry for a session.
#[derive(Debug, Clone, Default)]
pub struct SpecDecodeStats {
    pub draft_steps: usize,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
}

/// Complete loaded Muse-Glimmer-1.5-30B inference engine.
pub struct MuseGlimmerModel {
    pub config: MuseGlimmerConfig,
    pub store: SafetensorsStore,
    pub backend: Backend,
    pub decoder: TextDecoder,
    pub vision: Option<VisionEncoder>,
    pub drafter: Option<DFlashDrafter>,
    pub tokenizer: Option<Tokenizer>,
}

/// Per-session mutable state (KV cache + scratch workspace + optional DFlash drafter state).
pub struct InferenceSession {
    pub kv: KvCache,
    pub gpu_kv: Option<GpuKvCache>,
    pub scratch: DecoderScratch,
    pub logits: Vec<f32>,
    pub dflash: Option<DFlashSession>,
    pub verify_logits: Vec<f32>,
    pub tap_buf: Vec<f32>,
    pub spec_stats: SpecDecodeStats,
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
        let dflash = model
            .drafter
            .as_ref()
            .map(|d| DFlashSession::new(d, &model.backend, initial_full_cap));
        Self {
            kv: KvCache::new(&model.config.text, initial_full_cap),
            gpu_kv,
            scratch: DecoderScratch::new(),
            logits: vec![0.0f32; model.config.text.vocab_size],
            dflash,
            verify_logits: Vec::new(),
            tap_buf: Vec::new(),
            spec_stats: SpecDecodeStats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        if let Some(ref mut ds) = self.dflash {
            ds.reset();
        }
        self.spec_stats = SpecDecodeStats::default();
    }

    /// Attempt a lossless truncation of this session's KV caches (target CPU/CUDA + optional DFlash)
    /// to logical position `new_pos`. Returns `false` if sliding-window ring-buffer wrap-around
    /// makes truncation unsafe (in which case the caller should call `reset()` and prefill from 0).
    pub fn truncate_to(
        &mut self,
        new_pos: usize,
        target_sw: usize,
        draft_feat_stride: usize,
    ) -> bool {
        let cur = self.kv.current_pos();
        if new_pos > cur {
            return false;
        }
        if new_pos < cur {
            let w = target_sw.max(1);
            if cur > w && cur - new_pos > 1 {
                return false;
            }
        }
        if let Some(ref mut ds) = self.dflash {
            if !ds.truncate_to(new_pos, draft_feat_stride) {
                return false;
            }
        }
        self.kv.set_current_pos(new_pos);
        self.spec_stats = SpecDecodeStats::default();
        true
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
        Self::load_with_options(model_path, mmproj_path, None, None, device, num_threads)
    }

    /// Load a Muse-Glimmer model with optional `mmproj` vision projector and optional DFlash / DFlash-2 drafter.
    pub fn load_with_options(
        model_path: &Path,
        mmproj_path: Option<&Path>,
        draft_model_path: Option<&Path>,
        draft_tokens: Option<usize>,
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
            crate::formats::gguf::config_from_gguf(store.gguf_meta())?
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

        let drafter = match draft_model_path {
            Some(dp) => Some(DFlashDrafter::load(
                dp,
                &config.text,
                &store,
                &decoder,
                &backend,
                draft_tokens,
            )?),
            None => None,
        };

        let tok_path = base_dir.join("tokenizer.json");
        let tokenizer = if tok_path.is_file() {
            Some(Tokenizer::from_file(&tok_path)?)
        } else if !store.gguf_meta().is_empty() {
            crate::formats::gguf::tokenizer_from_gguf(store.gguf_meta())
        } else {
            None
        };

        Ok(Self {
            config,
            store,
            backend,
            decoder,
            vision,
            drafter,
            tokenizer,
        })
    }

    /// Create a fresh inference session with its own KV cache and scratch buffers.
    pub fn new_session(&self, initial_full_cap: usize) -> InferenceSession {
        InferenceSession::new(self, initial_full_cap)
    }

    /// Prefill a sequence of token IDs starting at `start_pos`.
    ///
    /// Processes long prompts in 512-token chunks to bound peak GPU/CPU scratch memory
    /// while preserving exact causal attention & DFlash-2 feature tapping parity.
    pub fn prefill_tokens<'a>(
        &self,
        session: &'a mut InferenceSession,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<&'a [f32]> {
        const PREFILL_CHUNK: usize = 512;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let chunk = &tokens[offset..offset + chunk_len];
            let chunk_pos = start_pos + offset;
            if let (Some(ref drafter), Some(ref mut ds)) = (&self.drafter, &mut session.dflash) {
                let mut tap = HiddenTap {
                    layer_ids: &drafter.config.target_layer_ids,
                    out: &mut session.tap_buf,
                };
                self.decoder.forward_tokens_ext(
                    &self.config.text,
                    &self.store,
                    &self.backend,
                    &mut session.kv,
                    session.gpu_kv.as_mut(),
                    &mut session.scratch,
                    chunk,
                    chunk_pos,
                    &mut session.logits,
                    false,
                    Some(&mut tap),
                )?;
                ds.push_context_features(&session.tap_buf, chunk.len(), chunk_pos);
            } else {
                self.decoder.forward_tokens(
                    &self.config.text,
                    &self.store,
                    &self.backend,
                    &mut session.kv,
                    session.gpu_kv.as_mut(),
                    &mut session.scratch,
                    chunk,
                    chunk_pos,
                    &mut session.logits,
                )?;
            }
            offset += chunk_len;
        }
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
        if let (Some(ref drafter), Some(ref mut ds)) = (&self.drafter, &mut session.dflash) {
            let mut tap = HiddenTap {
                layer_ids: &drafter.config.target_layer_ids,
                out: &mut session.tap_buf,
            };
            self.decoder.forward_embeddings_ext(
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
                false,
                Some(&mut tap),
            )?;
            ds.push_context_features(&session.tap_buf, seq_len, start_pos);
        } else {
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
        }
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

    /// Autoregressive text generation from full `prompt_tokens` when positions `0..cached_prefix_len`
    /// are already populated in `session.kv`. Only prefills `prompt_tokens[cached_prefix_len..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_from_tokens_with_prefix<F>(
        &self,
        session: &mut InferenceSession,
        prompt_tokens: &[u32],
        cached_prefix_len: usize,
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
        if cached_prefix_len > prompt_tokens.len() || session.kv.current_pos() != cached_prefix_len
        {
            return Err(Error::Model(format!(
                "invalid cached_prefix_len {cached_prefix_len} (prompt_len={}, kv_pos={})",
                prompt_tokens.len(),
                session.kv.current_pos()
            )));
        }
        if cached_prefix_len < prompt_tokens.len() {
            self.prefill_tokens(
                session,
                &prompt_tokens[cached_prefix_len..],
                cached_prefix_len,
            )?;
        }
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
        if self.drafter.is_some() && session.dflash.is_some() && max_new_tokens > 1 {
            return self.run_speculative_decode_loop(
                session,
                max_new_tokens,
                params,
                stop_tokens,
                on_token,
            );
        }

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

    fn run_speculative_decode_loop<F>(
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
        let drafter = self
            .drafter
            .as_ref()
            .expect("drafter checked before speculative decode");
        let mut rng = Rng::new(params.seed);
        let mut generated = Vec::with_capacity(max_new_tokens);
        let eos = self.config.text.eos_token_id;
        let max_pos = self.config.text.max_position_embeddings;
        let vocab = self.config.text.vocab_size;
        let h = self.config.text.hidden_size;
        let feat_stride = drafter.config.target_layer_ids.len() * h;

        // 1. Sample initial anchor token from prefill logits
        apply_repeat_penalty(
            &mut session.logits,
            &generated,
            params.repeat_penalty,
            params.repeat_last_n,
        );
        let mut anchor_tok = sample_token(&mut session.logits, params, &mut rng);
        if anchor_tok == eos || stop_tokens.contains(&anchor_tok) {
            return Ok(generated);
        }
        generated.push(anchor_tok);
        if !on_token(anchor_tok) {
            return Ok(generated);
        }

        let mut verify_tokens = Vec::with_capacity(drafter.config.block_size);
        let mut p_probs = Vec::new();
        let mut q_probs = Vec::new();

        // 2. Parallel draft -> parallel target verify -> lossless accept/reject loop
        while generated.len() < max_new_tokens {
            let anchor_pos = session.kv.current_pos();
            if anchor_pos >= max_pos {
                break;
            }
            let remaining = max_new_tokens - generated.len();
            if remaining == 1 || anchor_pos + 2 > max_pos {
                // Only 1 token left in budget: plain single-token decode avoids extra draft work
                self.decode_step(session, anchor_tok, anchor_pos)?;
                apply_repeat_penalty(
                    &mut session.logits,
                    &generated,
                    params.repeat_penalty,
                    params.repeat_last_n,
                );
                let next_tok = sample_token(&mut session.logits, params, &mut rng);
                if next_tok != eos && !stop_tokens.contains(&next_tok) {
                    generated.push(next_tok);
                    let _ = on_token(next_tok);
                }
                break;
            }

            let max_ring_block = if self
                .config
                .text
                .layer_types
                .contains(&crate::model::config::TextLayerType::SlidingAttention)
            {
                self.config.text.sliding_window.max(2)
            } else {
                usize::MAX
            };
            let block_size = drafter
                .effective_block_size(remaining)
                .min(max_pos - anchor_pos)
                .min(max_ring_block);
            let n_draft = block_size - 1;

            // Draft `n_draft` tokens in parallel from anchor + pending target context
            let draft_tokens = {
                let ds = session.dflash.as_mut().expect("dflash session present");
                drafter.draft_block(
                    ds,
                    &self.config.text,
                    &self.store,
                    &self.decoder,
                    &self.backend,
                    anchor_tok,
                    anchor_pos,
                    block_size,
                )?
            };

            verify_tokens.clear();
            verify_tokens.push(anchor_tok);
            verify_tokens.extend_from_slice(&draft_tokens);

            // Snapshot sliding-window KV slots before speculative verify writes to them
            let cpu_snap = session.kv.snapshot_sliding_slots(anchor_pos, block_size);
            let gpu_snap = match session.gpu_kv.as_ref() {
                Some(gkv) => Some(gkv.snapshot_sliding_slots(anchor_pos, block_size)?),
                None => None,
            };

            // Verify all `block_size` tokens in a single target forward pass, capturing logits/argmax & taps.
            // On greedy decoding without repeat penalty, compute per-row argmax directly on GPU
            // to avoid transferring `block_size * vocab * 4B` (~12.8 MB) over PCIe every step.
            let use_gpu_argmax = params.temperature <= 1e-6
                && params.repeat_penalty <= 1.0
                && std::env::var_os("MUSE_DFLASH_DEBUG").is_none();
            let mut verify_argmax = vec![0u32; block_size];
            if use_gpu_argmax {
                if session.gpu_kv.is_none()
                    || self
                        .backend
                        .cuda
                        .as_ref()
                        .and_then(|c| c.decoder_offload_summary())
                        .is_none_or(|(n_gpu, total, has_lm)| n_gpu < total || !has_lm)
                {
                    session.verify_logits.resize(block_size * vocab, 0.0);
                }
                let mut tap = HiddenTap {
                    layer_ids: &drafter.config.target_layer_ids,
                    out: &mut session.tap_buf,
                };
                self.decoder.forward_tokens_verify_greedy(
                    &self.config.text,
                    &self.store,
                    &self.backend,
                    &mut session.kv,
                    session.gpu_kv.as_mut(),
                    &mut session.scratch,
                    &verify_tokens,
                    anchor_pos,
                    &mut session.verify_logits,
                    &mut verify_argmax,
                    Some(&mut tap),
                )?;
            } else {
                session.verify_logits.resize(block_size * vocab, 0.0);
                let mut tap = HiddenTap {
                    layer_ids: &drafter.config.target_layer_ids,
                    out: &mut session.tap_buf,
                };
                self.decoder.forward_tokens_ext(
                    &self.config.text,
                    &self.store,
                    &self.backend,
                    &mut session.kv,
                    session.gpu_kv.as_mut(),
                    &mut session.scratch,
                    &verify_tokens,
                    anchor_pos,
                    &mut session.verify_logits,
                    true,
                    Some(&mut tap),
                )?;
            }

            if session.spec_stats.draft_steps < 3 && std::env::var_os("MUSE_DFLASH_DEBUG").is_some() {
                let show = n_draft.min(6);
                let ds = session.dflash.as_ref().unwrap();
                let unary_top: Vec<u32> = (0..show)
                    .map(|k| {
                        let r = &ds.scratch.draft_logits[k * vocab..(k + 1) * vocab];
                        r.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map_or(0, |(idx, _)| idx as u32)
                    })
                    .collect();
                let target_top: Vec<u32> = (0..show)
                    .map(|k| {
                        let r = &session.verify_logits[k * vocab..(k + 1) * vocab];
                        r.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map_or(0, |(idx, _)| idx as u32)
                    })
                    .collect();
                eprintln!(
                    "[dflash-debug step={}] pos={} anchor={} unary={:?} selected={:?} target={:?}",
                    session.spec_stats.draft_steps,
                    anchor_pos,
                    anchor_tok,
                    unary_top,
                    &draft_tokens[..show],
                    target_top
                );
            }

            // Lossless verification
            let mut n_accepted = 0usize;
            let mut next_anchor: Option<u32> = None;
            let mut stopped = false;

            for (i, &cand) in draft_tokens.iter().enumerate() {
                let accepted = if use_gpu_argmax {
                    let target_tok = verify_argmax[i];
                    if target_tok == cand {
                        true
                    } else {
                        if target_tok == eos || stop_tokens.contains(&target_tok) {
                            stopped = true;
                        } else {
                            generated.push(target_tok);
                            if !on_token(target_tok) {
                                stopped = true;
                            } else {
                                next_anchor = Some(target_tok);
                            }
                        }
                        false
                    }
                } else {
                    let row = &mut session.verify_logits[i * vocab..(i + 1) * vocab];
                    apply_repeat_penalty(
                        row,
                        &generated,
                        params.repeat_penalty,
                        params.repeat_last_n,
                    );
                    if params.temperature <= 1e-6 {
                        let target_tok = sample_token(row, params, &mut rng);
                        if target_tok == cand {
                            true
                        } else {
                            if target_tok == eos || stop_tokens.contains(&target_tok) {
                                stopped = true;
                            } else {
                                generated.push(target_tok);
                                if !on_token(target_tok) {
                                    stopped = true;
                                } else {
                                    next_anchor = Some(target_tok);
                                }
                            }
                            false
                        }
                    } else {
                        // Exact speculative rejection sampling (Leviathan et al.)
                        compute_filtered_probs(row, params, &mut p_probs);
                        let draft_row = &session.dflash.as_ref().unwrap().scratch.draft_logits
                            [i * vocab..(i + 1) * vocab];
                        compute_temperature_probs(draft_row, params.temperature, &mut q_probs);
                        let p_c = p_probs[cand as usize];
                        let q_c = q_probs[cand as usize];
                        let accept_prob = if q_c <= 0.0 {
                            if p_c > 0.0 { 1.0 } else { 0.0 }
                        } else {
                            (p_c / q_c).min(1.0)
                        };
                        if rng.next_f32() < accept_prob {
                            true
                        } else {
                            let corr = sample_residual_distribution(&p_probs, &q_probs, &mut rng);
                            if corr == eos || stop_tokens.contains(&corr) {
                                stopped = true;
                            } else {
                                generated.push(corr);
                                if !on_token(corr) {
                                    stopped = true;
                                } else {
                                    next_anchor = Some(corr);
                                }
                            }
                            false
                        }
                    }
                };

                if accepted {
                    if cand == eos || stop_tokens.contains(&cand) {
                        stopped = true;
                        break;
                    }
                    generated.push(cand);
                    n_accepted += 1;
                    if !on_token(cand) || generated.len() >= max_new_tokens {
                        stopped = true;
                        break;
                    }
                } else {
                    break;
                }
            }

            // If all `n_draft` tokens were accepted, sample the bonus token from position `n_draft`
            if !stopped && n_accepted == n_draft && generated.len() < max_new_tokens {
                let bonus = if use_gpu_argmax {
                    verify_argmax[n_draft]
                } else {
                    let bonus_row =
                        &mut session.verify_logits[n_draft * vocab..(n_draft + 1) * vocab];
                    apply_repeat_penalty(
                        bonus_row,
                        &generated,
                        params.repeat_penalty,
                        params.repeat_last_n,
                    );
                    sample_token(bonus_row, params, &mut rng)
                };
                if bonus == eos || stop_tokens.contains(&bonus) {
                    stopped = true;
                } else {
                    generated.push(bonus);
                    if !on_token(bonus) {
                        stopped = true;
                    } else {
                        next_anchor = Some(bonus);
                    }
                }
            }

            // Roll back target KV cache to keep only `anchor_tok` + `n_accepted` accepted draft tokens
            let keep_len = 1 + n_accepted;
            let keep_pos = anchor_pos + keep_len;
            session.kv.rollback_to(keep_pos, &cpu_snap);
            if let (Some(gkv), Some(gsnap)) = (session.gpu_kv.as_mut(), gpu_snap.as_ref()) {
                gkv.rollback_to(keep_pos, gsnap)?;
            }

            // Push the accepted tokens' tapped target features into the drafter's pending context
            if let Some(ref mut ds) = session.dflash {
                ds.push_context_features(
                    &session.tap_buf[..keep_len * feat_stride],
                    keep_len,
                    anchor_pos,
                );
            }

            session.spec_stats.draft_steps += 1;
            session.spec_stats.drafted_tokens += n_draft;
            session.spec_stats.accepted_tokens += n_accepted;

            if stopped {
                break;
            }
            match next_anchor {
                Some(tok) => anchor_tok = tok,
                None => break,
            }
        }

        Ok(generated)
    }
}

fn compute_temperature_probs(logits: &[f32], temperature: f32, out: &mut Vec<f32>) {
    out.resize(logits.len(), 0.0);
    let inv_t = 1.0 / temperature.max(1e-6);
    let max_v = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for (dst, &v) in out.iter_mut().zip(logits.iter()) {
        let e = ((v - max_v) * inv_t).exp();
        *dst = e;
        sum += e as f64;
    }
    if sum > 0.0 {
        let inv_s = (1.0 / sum) as f32;
        for v in out.iter_mut() {
            *v *= inv_s;
        }
    }
}

fn compute_filtered_probs(logits: &[f32], params: &SamplingParams, out: &mut Vec<f32>) {
    let vocab = logits.len();
    out.clear();
    out.resize(vocab, 0.0);
    let inv_t = 1.0 / params.temperature.max(1e-6);
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if params.top_k > 0 && params.top_k < indexed.len() {
        let k = params.top_k;
        indexed.select_nth_unstable_by(k, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        indexed.truncate(k);
    }
    indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let max_l = indexed.first().map_or(0.0, |x| x.1);
    let mut sum = 0.0f64;
    for item in &mut indexed {
        item.1 = (item.1 - max_l).exp();
        sum += item.1 as f64;
    }
    if sum <= 0.0 {
        if let Some(&(id, _)) = indexed.first() {
            out[id] = 1.0;
        }
        return;
    }
    let inv_s = (1.0 / sum) as f32;
    let mut cum = 0.0f32;
    let mut kept_sum = 0.0f64;
    let mut keep_n = indexed.len();
    for (idx, item) in indexed.iter_mut().enumerate() {
        item.1 *= inv_s;
        cum += item.1;
        kept_sum += item.1 as f64;
        if params.top_p > 0.0 && params.top_p < 1.0 && cum >= params.top_p {
            keep_n = idx + 1;
            break;
        }
    }
    let renorm = (1.0 / kept_sum) as f32;
    for &(id, p) in &indexed[..keep_n] {
        out[id] = p * renorm;
    }
}

fn sample_residual_distribution(p: &[f32], q: &[f32], rng: &mut Rng) -> u32 {
    let mut sum = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        let d = (pi - qi).max(0.0);
        sum += d as f64;
    }
    if sum <= 0.0 {
        // Fallback: sample directly from p
        let r = rng.next_f32();
        let mut acc = 0.0f32;
        for (i, &pi) in p.iter().enumerate() {
            acc += pi;
            if r <= acc {
                return i as u32;
            }
        }
        return (p.len() - 1) as u32;
    }
    let target = (rng.next_f32() as f64) * sum;
    let mut acc = 0.0f64;
    for (i, (&pi, &qi)) in p.iter().zip(q.iter()).enumerate() {
        acc += (pi - qi).max(0.0) as f64;
        if target <= acc {
            return i as u32;
        }
    }
    (p.len() - 1) as u32
}
