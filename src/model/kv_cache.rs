//! Hybrid KV cache with ring-buffer storage for sliding-window layers and
//! dynamically growing storage for full-attention layers.

use crate::config::{TextConfig, TextLayerType};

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
}
