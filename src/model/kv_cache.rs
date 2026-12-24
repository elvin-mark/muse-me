//! Hybrid KV cache with ring-buffer storage for sliding-window layers and
//! dynamically growing storage for full-attention layers.

use crate::model::config::{TextConfig, TextLayerType};

struct LayerCache {
    is_sliding: bool,
    capacity: usize,
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl LayerCache {
    fn new(is_sliding: bool, initial_cap: usize, kv_dim: usize) -> Self {
        Self {
            is_sliding,
            capacity: initial_cap,
            kv_dim,
            k: vec![0.0f32; initial_cap * kv_dim],
            v: vec![0.0f32; initial_cap * kv_dim],
        }
    }

    fn ensure_pos(&mut self, pos: usize) {
        if self.is_sliding {
            return;
        }
        if pos >= self.capacity {
            let new_cap = (pos + 1).next_power_of_two().max(self.capacity * 2);
            self.k.resize(new_cap * self.kv_dim, 0.0);
            self.v.resize(new_cap * self.kv_dim, 0.0);
            self.capacity = new_cap;
        }
    }

    #[inline]
    fn slot(&self, pos: usize) -> usize {
        if self.is_sliding {
            pos % self.capacity
        } else {
            pos
        }
    }

    #[inline]
    fn store(&mut self, pos: usize, k_row: &[f32], v_row: &[f32]) {
        self.ensure_pos(pos);
        let s = self.slot(pos);
        let off = s * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k_row);
        self.v[off..off + self.kv_dim].copy_from_slice(v_row);
    }

    #[inline]
    fn k_at(&self, pos: usize) -> &[f32] {
        let s = self.slot(pos);
        let off = s * self.kv_dim;
        &self.k[off..off + self.kv_dim]
    }

    #[inline]
    fn v_at(&self, pos: usize) -> &[f32] {
        let s = self.slot(pos);
        let off = s * self.kv_dim;
        &self.v[off..off + self.kv_dim]
    }
}

/// Snapshot of overwritten sliding-window ring-buffer slots for lossless speculative rollback.
pub struct KvRollbackSnapshot {
    start_pos: usize,
    count: usize,
    /// Per-layer `(layer_idx, saved_k, saved_v)` where each buffer has `count * kv_dim` floats.
    saved: Vec<(usize, Vec<f32>, Vec<f32>)>,
}

/// Multi-layer hybrid KV cache for Muse-Glimmer.
pub struct KvCache {
    layers: Vec<LayerCache>,
    sliding_window: usize,
    current_pos: usize,
}

impl KvCache {
    /// Allocate a KV cache sized for `cfg` with an initial full-layer capacity.
    pub fn new(cfg: &TextConfig, initial_full_cap: usize) -> Self {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let full_cap = initial_full_cap
            .max(64)
            .min(cfg.max_position_embeddings.max(64));
        let layers = cfg
            .layer_types
            .iter()
            .map(|&lt| match lt {
                TextLayerType::SlidingAttention => {
                    LayerCache::new(true, cfg.sliding_window.max(1), kv_dim)
                }
                TextLayerType::FullAttention => LayerCache::new(false, full_cap, kv_dim),
            })
            .collect();
        Self {
            layers,
            sliding_window: cfg.sliding_window.max(1),
            current_pos: 0,
        }
    }

    /// Reset logical sequence position to 0.
    pub fn reset(&mut self) {
        self.current_pos = 0;
    }

    /// Current logical sequence length stored in the cache.
    pub fn current_pos(&self) -> usize {
        self.current_pos
    }

    /// Advance logical sequence position.
    pub fn set_current_pos(&mut self, pos: usize) {
        self.current_pos = pos;
    }

    /// Store one `(K, V)` token row at `pos` for `layer`.
    #[inline]
    pub fn store(&mut self, layer: usize, pos: usize, k_row: &[f32], v_row: &[f32]) {
        self.layers[layer].store(pos, k_row, v_row);
    }

    /// Inclusive start position for causal attention at `q_pos` on `layer`.
    #[inline]
    pub fn k_start(&self, layer: usize, q_pos: usize) -> usize {
        if self.layers[layer].is_sliding {
            q_pos.saturating_sub(self.sliding_window - 1)
        } else {
            0
        }
    }

    /// Borrow cached K vector at logical position `pos`.
    #[inline]
    pub fn k_at(&self, layer: usize, pos: usize) -> &[f32] {
        self.layers[layer].k_at(pos)
    }

    /// Borrow cached V vector at logical position `pos`.
    #[inline]
    pub fn v_at(&self, layer: usize, pos: usize) -> &[f32] {
        self.layers[layer].v_at(pos)
    }

    /// Snapshot sliding-window ring-buffer slots that will be overwritten by writing `count`
    /// tokens starting at `start_pos`. Only captures data when wraparound actually occurs.
    pub fn snapshot_sliding_slots(&self, start_pos: usize, count: usize) -> KvRollbackSnapshot {
        let mut saved = Vec::new();
        if count == 0 || start_pos + count <= self.sliding_window {
            return KvRollbackSnapshot {
                start_pos,
                count,
                saved,
            };
        }
        for (l, lc) in self.layers.iter().enumerate() {
            if !lc.is_sliding {
                continue;
            }
            let kv_dim = lc.kv_dim;
            let mut k_buf = vec![0.0f32; count * kv_dim];
            let mut v_buf = vec![0.0f32; count * kv_dim];
            for j in 0..count {
                let s = lc.slot(start_pos + j);
                let src = s * kv_dim;
                let dst = j * kv_dim;
                k_buf[dst..dst + kv_dim].copy_from_slice(&lc.k[src..src + kv_dim]);
                v_buf[dst..dst + kv_dim].copy_from_slice(&lc.v[src..src + kv_dim]);
            }
            saved.push((l, k_buf, v_buf));
        }
        KvRollbackSnapshot {
            start_pos,
            count,
            saved,
        }
    }

    /// Roll back KV cache to `new_pos`, restoring any sliding-window ring slots that were
    /// overwritten by rejected speculative tokens in `[new_pos, start_pos + count)`.
    pub fn rollback_to(&mut self, new_pos: usize, snapshot: &KvRollbackSnapshot) {
        if new_pos < snapshot.start_pos + snapshot.count {
            let keep = new_pos.saturating_sub(snapshot.start_pos);
            for (l, k_buf, v_buf) in &snapshot.saved {
                let lc = &mut self.layers[*l];
                let kv_dim = lc.kv_dim;
                for j in keep..snapshot.count {
                    let s = lc.slot(snapshot.start_pos + j);
                    let dst = s * kv_dim;
                    let src = j * kv_dim;
                    lc.k[dst..dst + kv_dim].copy_from_slice(&k_buf[src..src + kv_dim]);
                    lc.v[dst..dst + kv_dim].copy_from_slice(&v_buf[src..src + kv_dim]);
                }
            }
        }
        self.current_pos = new_pos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> TextConfig {
        TextConfig {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-8,
            sliding_window: 3,
            qk_scale_factor: 1.0,
            output_multiplier: 1.0,
            final_logit_softcapping: 0.0,
            tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            default_rope_theta: 10000.0,
            layer_types: vec![
                TextLayerType::SlidingAttention,
                TextLayerType::FullAttention,
            ],
            layer_rope_theta: vec![10000.0, 0.0],
            norms_precentered: false,
            rope_interleaved: false,
        }
    }

    #[test]
    fn sliding_window_ring_buffer_and_full_cache_growth() {
        let cfg = test_cfg();
        let mut kv = KvCache::new(&cfg, 2);

        for pos in 0..6 {
            let k = [pos as f32; 4];
            let v = [(pos * 10) as f32; 4];
            kv.store(0, pos, &k, &v);
            kv.store(1, pos, &k, &v);
        }

        // Layer 0 (sliding_window=3): at q_pos=5, k_start=3 -> positions 3, 4, 5 intact
        assert_eq!(kv.k_start(0, 5), 3);
        assert_eq!(kv.k_at(0, 3), &[3.0; 4]);
        assert_eq!(kv.k_at(0, 4), &[4.0; 4]);
        assert_eq!(kv.k_at(0, 5), &[5.0; 4]);

        // Layer 1 (full_attention): all positions 0..=5 intact despite initial cap=2
        assert_eq!(kv.k_start(1, 5), 0);
        for pos in 0..6 {
            assert_eq!(kv.k_at(1, pos), &[pos as f32; 4]);
            assert_eq!(kv.v_at(1, pos), &[(pos * 10) as f32; 4]);
        }
    }
}
