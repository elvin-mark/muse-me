//! Token sampling strategies: greedy, temperature, top-k, top-p (nucleus), and repetition penalty.

/// Autoregressive sampling parameters.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

/// Deterministic xorshift64* PRNG (zero external dependencies).
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Apply repetition penalty in-place for recently generated tokens.
pub fn apply_repeat_penalty(logits: &mut [f32], recent: &[u32], penalty: f32, last_n: usize) {
    if penalty <= 1.0 || recent.is_empty() {
        return;
    }
    let start = recent.len().saturating_sub(last_n);
    for &tid in &recent[start..] {
        let idx = tid as usize;
        if idx < logits.len() {
            if logits[idx] > 0.0 {
                logits[idx] /= penalty;
            } else {
                logits[idx] *= penalty;
            }
        }
    }
}

/// Sample the next token ID from `logits`.
pub fn sample_token(logits: &mut [f32], params: &SamplingParams, rng: &mut Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = logits[0];
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0 / params.temperature;
    let top_k = if params.top_k > 0 && params.top_k < logits.len() {
        params.top_k
    } else {
        logits.len()
    };

    // Select top-k candidates on raw logits BEFORE computing `exp()` to avoid
    // running 200k+ scalar `exp()` calls and multi-MB allocations every token.
    let mut candidates: Vec<(usize, f32)> = if top_k < logits.len() && top_k <= 256 {
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(top_k + 1);
        let mut min_val = f32::NEG_INFINITY;
        let mut min_pos = 0usize;
        for (i, &raw) in logits.iter().enumerate() {
            let v = raw * inv_t;
            if top.len() < top_k {
                top.push((i, v));
                if top.len() == top_k {
                    min_pos = 0;
                    min_val = top[0].1;
                    for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                        if tv < min_val {
                            min_val = tv;
                            min_pos = j;
                        }
                    }
                }
            } else if v > min_val {
                top[min_pos] = (i, v);
                min_pos = 0;
                min_val = top[0].1;
                for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                    if tv < min_val {
                        min_val = tv;
                        min_pos = j;
                    }
                }
            }
        }
        top
    } else {
        let mut all: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_t))
            .collect();
        if top_k < all.len() {
            all.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
            all.truncate(top_k);
        }
        all
    };

    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max_v = candidates[0].1;
    let mut total = 0.0f32;
    for (_, v) in candidates.iter_mut() {
        let p = (*v - max_v).exp();
        *v = p;
        total += p;
    }
    if total <= 0.0 {
        return candidates[0].0 as u32;
    }

    let top_p = params.top_p.clamp(1e-6, 1.0);
    let mut cum = 0.0f32;
    let mut cut = candidates.len();
    for (idx, (_, p)) in candidates.iter_mut().enumerate() {
        *p /= total;
        cum += *p;
        if cum >= top_p {
            cut = idx + 1;
            break;
        }
    }
    candidates.truncate(cut);

    let r = rng.next_f32() * cum;
    let mut acc = 0.0f32;
    for &(tok, p) in &candidates {
        acc += p;
        if r <= acc {
            return tok as u32;
        }
    }
    candidates.last().map_or(0, |&(t, _)| t as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_sampling_and_repeat_penalty() {
        let mut logits = [-2.0f32, 1.5, 4.0, 0.5];
        let mut rng = Rng::new(7);
        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        assert_eq!(sample_token(&mut logits.clone(), &greedy, &mut rng), 2);

        apply_repeat_penalty(&mut logits, &[0, 2], 2.0, 64);
        assert_eq!(logits[0], -4.0); // negative logit multiplied
        assert_eq!(logits[2], 2.0); // positive logit divided
    }

    #[test]
    fn nucleus_sampling_is_deterministic_for_seed() {
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 3,
            repeat_penalty: 1.0,
            repeat_last_n: 16,
            seed: 12345,
        };
        let mut l1 = [0.1f32, 1.2, 2.3, 1.8, -0.5];
        let mut l2 = l1;
        let t1 = sample_token(&mut l1, &params, &mut Rng::new(params.seed));
        let t2 = sample_token(&mut l2, &params, &mut Rng::new(params.seed));
        assert_eq!(t1, t2);
        assert!(t1 < 5);
    }
}
