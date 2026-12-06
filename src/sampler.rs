use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            seed: None,
        }
    }
}

pub struct Sampler {
    params: SamplingParams,
    rng_state: u64,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            let ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15);
            ns ^ 0xA076_1D64_78BD_642F
        });
        Self {
            params,
            rng_state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 1e-5
            && (self.params.repetition_penalty - 1.0).abs() < 1e-5
            && self.params.presence_penalty.abs() < 1e-5
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Compute the filtered, normalized target probability distribution `(token_id, prob)` (summing to 1.0).
    /// Returns `Err(argmax_id)` for greedy / zero-temperature shortcuts.
    fn build_filtered_probs(
        &self,
        logits: &[f32],
        gpu_argmax: u32,
        recent_tokens: &[u32],
    ) -> Result<Vec<(u32, f32)>, u32> {
        if self.is_greedy() {
            return Err(gpu_argmax);
        }

        let inv_temp = if self.params.temperature > 1e-5 {
            1.0 / self.params.temperature
        } else {
            1.0
        };
        let apply_rep =
            (self.params.repetition_penalty - 1.0).abs() >= 1e-5 && !recent_tokens.is_empty();
        let apply_pres = self.params.presence_penalty.abs() >= 1e-5 && !recent_tokens.is_empty();
        let apply_pen = apply_rep || apply_pres;

        let seen: Option<HashSet<u32>> = if apply_pen {
            Some(recent_tokens.iter().copied().collect())
        } else {
            None
        };
        let adjust = |raw: f32, id: u32| -> f32 {
            let mut v = raw;
            if let Some(ref set) = seen {
                if set.contains(&id) {
                    if apply_rep {
                        v = if v > 0.0 {
                            v / self.params.repetition_penalty
                        } else {
                            v * self.params.repetition_penalty
                        };
                    }
                    if apply_pres {
                        v -= self.params.presence_penalty;
                    }
                }
            }
            v
        };

        let k_limit = if self.params.top_k > 0 {
            self.params.top_k.min(logits.len())
        } else {
            256.min(logits.len())
        };

        let mut max_l = f32::NEG_INFINITY;
        let mut max_i = gpu_argmax as usize;
        if !apply_pen {
            max_l = logits[max_i];
        } else if self.params.repetition_penalty >= 1.0
            && self.params.presence_penalty >= 0.0
            && !seen.as_ref().unwrap().contains(&gpu_argmax)
        {
            // Non-boosting penalties cannot raise any other token above an unpenalized argmax!
            max_l = logits[max_i];
        } else {
            for (i, &val) in logits.iter().enumerate() {
                let v = adjust(val, i as u32);
                if v > max_l {
                    max_l = v;
                    max_i = i;
                }
            }
        }

        if self.params.temperature <= 1e-5 {
            return Err(max_i as u32);
        }

        let thresh = max_l - 16.0 * self.params.temperature;
        let can_skip_raw = !apply_pen
            || (self.params.repetition_penalty >= 1.0 && self.params.presence_penalty >= 0.0);
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(k_limit.max(64));
        for (i, &raw) in logits.iter().enumerate() {
            if can_skip_raw && raw < thresh {
                continue;
            }
            let v = if apply_pen { adjust(raw, i as u32) } else { raw };
            if v >= thresh {
                cands.push((i as u32, v));
            }
        }
        if cands.is_empty() {
            return Err(max_i as u32);
        }

        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if cands.len() > k_limit {
            cands.truncate(k_limit);
        }

        let top_val = cands[0].1;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
        let mut sum = 0.0f32;
        for &(id, v) in &cands {
            let p = ((v - top_val) * inv_temp).exp();
            probs.push((id, p));
            sum += p;
        }
        let inv_sum = 1.0 / sum.max(1e-30);
        for (_, p) in &mut probs {
            *p *= inv_sum;
        }

        if self.params.min_p > 0.0 {
            let p_cut = probs[0].1 * self.params.min_p;
            let keep = probs.iter().position(|&(_, p)| p < p_cut).unwrap_or(probs.len()).max(1);
            probs.truncate(keep);
        }

        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = probs.len();
            for (idx, &(_, p)) in probs.iter().enumerate() {
                cum += p;
                if cum >= self.params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        let total: f32 = probs.iter().map(|&(_, p)| p).sum();
        let inv_t = 1.0 / total.max(1e-30);
        for (_, p) in &mut probs {
            *p *= inv_t;
        }
        Ok(probs)
    }

    fn draw_from_probs(&mut self, probs: &[(u32, f32)]) -> u32 {
        let total: f32 = probs.iter().map(|&(_, p)| p).sum();
        let r = self.next_f32() * total;
        let mut acc = 0.0f32;
        for &(id, p) in probs {
            acc += p;
            if r <= acc {
                return id;
            }
        }
        probs[0].0
    }

    /// Sample next token from full vocab logits. If greedy with no repetition penalty, returns GPU argmax directly!
    pub fn sample(&mut self, logits: &[f32], gpu_argmax: u32, recent_tokens: &[u32]) -> u32 {
        match self.build_filtered_probs(logits, gpu_argmax, recent_tokens) {
            Err(id) => id,
            Ok(probs) => self.draw_from_probs(&probs),
        }
    }

    /// Exact lossless verification of a deterministic draft token `draft_tok` (q(draft_tok) = 1).
    /// - Greedy: accepts iff target argmax == draft_tok (100% bit-exact).
    /// - Sampling: Leviathan rejection sampling (accept with prob p(draft_tok); on reject, sample from residual
    ///   p'(x) = p(x) / (1 - p(draft_tok)) for x != draft_tok -> exact 100% identical target distribution!).
    pub fn verify_draft_token(
        &mut self,
        draft_tok: u32,
        logits: &[f32],
        gpu_argmax: u32,
        recent_tokens: &[u32],
    ) -> Result<(), u32> {
        match self.build_filtered_probs(logits, gpu_argmax, recent_tokens) {
            Err(best_id) => {
                if best_id == draft_tok {
                    Ok(())
                } else {
                    Err(best_id)
                }
            }
            Ok(mut probs) => {
                let p_draft = probs
                    .iter()
                    .find(|&&(id, _)| id == draft_tok)
                    .map(|&(_, p)| p)
                    .unwrap_or(0.0);
                if self.next_f32() < p_draft {
                    return Ok(());
                }
                probs.retain(|&(id, _)| id != draft_tok);
                if probs.is_empty() {
                    return Ok(());
                }
                Err(self.draw_from_probs(&probs))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presence_penalty_demotes_seen_tokens_without_affecting_unseen() {
        let mut logits = vec![0.0f32; 8];
        logits[2] = 5.0;
        logits[5] = 4.6;

        let mut no_pen = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            seed: Some(42),
        });
        assert_eq!(no_pen.sample(&logits, 2, &[2]), 2);

        let mut with_pen = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.8,
            seed: Some(42),
        });
        assert!(!with_pen.is_greedy());
        // Token 2 drops from 5.0 -> 4.2 (< 4.6), so unseen token 5 wins even when seen multiple times.
        assert_eq!(with_pen.sample(&logits, 2, &[2, 2, 2]), 5);
        // Unseen tokens are untouched.
        assert_eq!(with_pen.sample(&logits, 2, &[7]), 2);
    }
}
