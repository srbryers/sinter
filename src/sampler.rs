use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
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
            frequency_penalty: 0.0,
            seed: None,
        }
    }
}

pub struct Sampler {
    params: SamplingParams,
    rng_state: u64,
    seen_counts: HashMap<u32, u32>,
    seen_synced_len: usize,
    seen_first_tok: Option<u32>,
    seen_last_tok: Option<u32>,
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
            seen_counts: HashMap::new(),
            seen_synced_len: 0,
            seen_first_tok: None,
            seen_last_tok: None,
        }
    }

    /// Incrementally sync `self.seen_counts` with `recent_tokens` in O(1) amortized time
    /// when tokens are appended during decode, falling back to a clean rebuild if a
    /// caller passes a different slice.
    fn sync_seen(&mut self, recent_tokens: &[u32]) {
        let can_extend = recent_tokens.len() >= self.seen_synced_len
            && (self.seen_synced_len == 0
                || (recent_tokens.first().copied() == self.seen_first_tok
                    && recent_tokens[self.seen_synced_len - 1]
                        == self.seen_last_tok.unwrap_or(u32::MAX)));
        if !can_extend {
            self.seen_counts.clear();
            self.seen_synced_len = 0;
            self.seen_first_tok = None;
            self.seen_last_tok = None;
        }
        if recent_tokens.len() > self.seen_synced_len {
            for &tok in &recent_tokens[self.seen_synced_len..] {
                *self.seen_counts.entry(tok).or_insert(0) += 1;
            }
            self.seen_synced_len = recent_tokens.len();
            self.seen_first_tok = recent_tokens.first().copied();
            self.seen_last_tok = recent_tokens.last().copied();
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 1e-5
            && (self.params.repetition_penalty - 1.0).abs() < 1e-5
            && self.params.presence_penalty.abs() < 1e-5
            && self.params.frequency_penalty.abs() < 1e-5
    }

    /// True when the GPU top-256 penalized candidate extractor covers all post-penalty
    /// candidates needed by `Sampler::sample_from_cands` / `verify_from_cands` cleanly.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn can_use_gpu_topk(&self) -> bool {
        !self.is_greedy() && self.params.top_k <= 256
    }

    /// Extract active penalty parameters and `(token_id, seen_count)` entries for GPU execution,
    /// combining `recent_tokens` and optional speculative `extra_seen`.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn penalty_entries(
        &mut self,
        recent_tokens: &[u32],
        extra_seen: &[u32],
    ) -> (f32, f32, f32, Vec<(u32, u32)>) {
        let has_seen = !recent_tokens.is_empty() || !extra_seen.is_empty();
        let apply_rep = (self.params.repetition_penalty - 1.0).abs() >= 1e-5 && has_seen;
        let apply_pres = self.params.presence_penalty.abs() >= 1e-5 && has_seen;
        let apply_freq = self.params.frequency_penalty.abs() >= 1e-5 && has_seen;
        if !(apply_rep || apply_pres || apply_freq) {
            return (1.0, 0.0, 0.0, Vec::new());
        }
        self.sync_seen(recent_tokens);
        let rep = if apply_rep { self.params.repetition_penalty } else { 1.0 };
        let pres = if apply_pres { self.params.presence_penalty } else { 0.0 };
        let freq = if apply_freq { self.params.frequency_penalty } else { 0.0 };
        let mut entries: Vec<(u32, u32)> = Vec::with_capacity(self.seen_counts.len() + extra_seen.len());
        if extra_seen.is_empty() {
            for (&tok, &cnt) in &self.seen_counts {
                if cnt > 0 {
                    entries.push((tok, cnt));
                }
            }
        } else {
            for (&tok, &cnt) in &self.seen_counts {
                let mut ex = 0u32;
                for &et in extra_seen {
                    if et == tok {
                        ex += 1;
                    }
                }
                if cnt + ex > 0 {
                    entries.push((tok, cnt + ex));
                }
            }
            for (ei, &et) in extra_seen.iter().enumerate() {
                if !self.seen_counts.contains_key(&et) && !extra_seen[..ei].contains(&et) {
                    let ex = extra_seen[ei..].iter().filter(|&&t| t == et).count() as u32;
                    entries.push((et, ex));
                }
            }
        }
        (rep, pres, freq, entries)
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
    ///
    /// `extra_seen` allows speculative verification to account for draft tokens accepted within
    /// the current batch without cloning `recent_tokens` (staying O(1) even at 128K+ output tokens).
    fn build_filtered_probs_with_extra(
        &mut self,
        logits: &[f32],
        gpu_argmax: u32,
        recent_tokens: &[u32],
        extra_seen: &[u32],
    ) -> Result<Vec<(u32, f32)>, u32> {
        if self.is_greedy() {
            return Err(gpu_argmax);
        }

        let inv_temp = if self.params.temperature > 1e-5 {
            1.0 / self.params.temperature
        } else {
            1.0
        };
        let has_seen = !recent_tokens.is_empty() || !extra_seen.is_empty();
        let apply_rep = (self.params.repetition_penalty - 1.0).abs() >= 1e-5 && has_seen;
        let apply_pres = self.params.presence_penalty.abs() >= 1e-5 && has_seen;
        let apply_freq = self.params.frequency_penalty.abs() >= 1e-5 && has_seen;
        let apply_pen = apply_rep || apply_pres || apply_freq;
        if apply_pen {
            self.sync_seen(recent_tokens);
        }

        let rep = self.params.repetition_penalty;
        let pres = self.params.presence_penalty;
        let freq = self.params.frequency_penalty;
        let counts_ref = &self.seen_counts;
        let token_count = |id: u32| -> u32 {
            let base = counts_ref.get(&id).copied().unwrap_or(0);
            if extra_seen.is_empty() {
                base
            } else {
                let mut ex = 0u32;
                for &t in extra_seen {
                    if t == id {
                        ex += 1;
                    }
                }
                base + ex
            }
        };
        let adjust = |raw: f32, id: u32| -> f32 {
            let mut v = raw;
            if apply_pen {
                let c = token_count(id);
                if c > 0 {
                    if apply_rep {
                        v = if v > 0.0 { v / rep } else { v * rep };
                    }
                    if apply_pres {
                        v -= pres;
                    }
                    if apply_freq {
                        v -= freq * (c as f32);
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

        let non_boosting = !apply_pen || (rep >= 1.0 && pres >= 0.0 && freq >= 0.0);
        let max_i = gpu_argmax as usize;

        // Fast exact single-pass path when penalties cannot boost any token above its raw logit:
        // `adjust(logits[gpu_argmax], gpu_argmax)` is a guaranteed lower bound on the true
        // penalized maximum, so any token with `raw < lower_bound - 16*T` is strictly outside
        // the softmax support without ever probing `seen_counts`.
        if non_boosting {
            let argmax_adj = adjust(logits[max_i], gpu_argmax);
            if self.params.temperature <= 1e-5 {
                if !apply_pen || token_count(gpu_argmax) == 0 {
                    return Err(gpu_argmax);
                }
                let mut best_v = argmax_adj;
                let mut best_i = max_i;
                for (i, &raw) in logits.iter().enumerate() {
                    if raw <= best_v {
                        continue;
                    }
                    let v = adjust(raw, i as u32);
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                return Err(best_i as u32);
            }

            let safe_thresh = argmax_adj - 16.0 * self.params.temperature;
            let mut cands: Vec<(u32, f32)> = Vec::with_capacity(k_limit.max(64));
            let mut exact_max = f32::NEG_INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                if raw < safe_thresh {
                    continue;
                }
                let v = if apply_pen { adjust(raw, i as u32) } else { raw };
                if v > exact_max {
                    exact_max = v;
                }
                cands.push((i as u32, v));
            }
            if cands.is_empty() {
                return Err(gpu_argmax);
            }
            let exact_thresh = exact_max - 16.0 * self.params.temperature;
            cands.retain(|&(_, v)| v >= exact_thresh);
            return self.finalize_probs(cands, k_limit, inv_temp, gpu_argmax);
        }

        // General path (boosting penalties: rep < 1.0 or pres < 0.0).
        let mut max_l = f32::NEG_INFINITY;
        let mut best_i = max_i;
        for (i, &val) in logits.iter().enumerate() {
            let v = adjust(val, i as u32);
            if v > max_l {
                max_l = v;
                best_i = i;
            }
        }
        if self.params.temperature <= 1e-5 {
            return Err(best_i as u32);
        }
        let thresh = max_l - 16.0 * self.params.temperature;
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(k_limit.max(64));
        for (i, &raw) in logits.iter().enumerate() {
            let v = adjust(raw, i as u32);
            if v >= thresh {
                cands.push((i as u32, v));
            }
        }
        self.finalize_probs(cands, k_limit, inv_temp, best_i as u32)
    }

    fn finalize_probs(
        &self,
        mut cands: Vec<(u32, f32)>,
        k_limit: usize,
        inv_temp: f32,
        fallback_id: u32,
    ) -> Result<Vec<(u32, f32)>, u32> {
        if cands.is_empty() {
            return Err(fallback_id);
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
            let keep = probs
                .iter()
                .position(|&(_, p)| p < p_cut)
                .unwrap_or(probs.len())
                .max(1);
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
        self.sample_with_extra(logits, gpu_argmax, recent_tokens, &[])
    }

    /// Zero-allocation variant of `sample` that treats `recent_tokens ∪ extra_seen` as seen
    /// without cloning `recent_tokens`.
    pub fn sample_with_extra(
        &mut self,
        logits: &[f32],
        gpu_argmax: u32,
        recent_tokens: &[u32],
        extra_seen: &[u32],
    ) -> u32 {
        match self.build_filtered_probs_with_extra(logits, gpu_argmax, recent_tokens, extra_seen) {
            Err(id) => id,
            Ok(probs) => self.draw_from_probs(&probs),
        }
    }

    /// Exact lossless verification of a deterministic draft token `draft_tok` (q(draft_tok) = 1).
    /// - Greedy: accepts iff target argmax == draft_tok (100% bit-exact).
    /// - Sampling: Leviathan rejection sampling (accept with prob p(draft_tok); on reject, sample from residual
    ///   p'(x) = p(x) / (1 - p(draft_tok)) for x != draft_tok -> exact 100% identical target distribution!).
    #[allow(dead_code)]
    pub fn verify_draft_token(
        &mut self,
        draft_tok: u32,
        logits: &[f32],
        gpu_argmax: u32,
        recent_tokens: &[u32],
    ) -> Result<(), u32> {
        self.verify_draft_token_with_extra(draft_tok, logits, gpu_argmax, recent_tokens, &[])
    }

    /// Zero-allocation variant of `verify_draft_token` that treats `recent_tokens ∪ extra_seen`
    /// as seen without cloning `recent_tokens` on every speculative step.
    pub fn verify_draft_token_with_extra(
        &mut self,
        draft_tok: u32,
        logits: &[f32],
        gpu_argmax: u32,
        recent_tokens: &[u32],
        extra_seen: &[u32],
    ) -> Result<(), u32> {
        match self.build_filtered_probs_with_extra(logits, gpu_argmax, recent_tokens, extra_seen) {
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

    /// Build exact filtered probability distribution from GPU-extracted post-penalty top-256
    /// `(token_id, adjusted_logit)` candidates (matching `build_filtered_probs_with_extra`!).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn build_probs_from_cands(
        &self,
        mut cands: Vec<(u32, f32)>,
        gpu_argmax: u32,
    ) -> Result<Vec<(u32, f32)>, u32> {
        if self.is_greedy() {
            return Err(gpu_argmax);
        }
        if cands.is_empty() {
            return Err(gpu_argmax);
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let (best_id, best_v) = cands[0];
        if self.params.temperature <= 1e-5 {
            return Err(best_id);
        }
        let k_limit = if self.params.top_k > 0 {
            self.params.top_k.min(cands.len())
        } else {
            256.min(cands.len())
        };
        let inv_temp = 1.0 / self.params.temperature;
        let exact_thresh = best_v - 16.0 * self.params.temperature;
        cands.retain(|&(_, v)| v >= exact_thresh);
        self.finalize_probs(cands, k_limit, inv_temp, best_id)
    }

    /// Sample next token directly from GPU-extracted penalized top-256 `(token_id, adjusted_logit)`.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn sample_from_cands(&mut self, cands: Vec<(u32, f32)>, gpu_argmax: u32) -> u32 {
        match self.build_probs_from_cands(cands, gpu_argmax) {
            Err(id) => id,
            Ok(probs) => self.draw_from_probs(&probs),
        }
    }

    /// Exact lossless verification directly from GPU-extracted penalized top-256 candidates.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn verify_from_cands(
        &mut self,
        draft_tok: u32,
        cands: Vec<(u32, f32)>,
        gpu_argmax: u32,
    ) -> Result<(), u32> {
        match self.build_probs_from_cands(cands, gpu_argmax) {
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
            frequency_penalty: 0.0,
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
            frequency_penalty: 0.0,
            seed: Some(42),
        });
        assert!(!with_pen.is_greedy());
        // Token 2 drops from 5.0 -> 4.2 (< 4.6), so unseen token 5 wins even when seen multiple times.
        assert_eq!(with_pen.sample(&logits, 2, &[2, 2, 2]), 5);
        // Unseen tokens are untouched.
        assert_eq!(with_pen.sample(&logits, 2, &[7]), 2);
    }

    #[test]
    fn frequency_penalty_scales_linearly_with_token_count() {
        let mut logits = vec![0.0f32; 8];
        logits[2] = 6.0;
        logits[5] = 4.5;

        let mut freq = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.5,
            seed: Some(42),
        });
        assert!(!freq.is_greedy());
        // Seen 1x: 6.0 - 0.5 = 5.5 > 4.5 -> token 2 still wins
        assert_eq!(freq.sample(&logits, 2, &[2]), 2);
        // Seen 2x: 6.0 - 1.0 = 5.0 > 4.5 -> token 2 still wins
        assert_eq!(freq.sample(&logits, 2, &[2, 2]), 2);
        // Seen 4x: 6.0 - 2.0 = 4.0 < 4.5 -> token 5 wins!
        assert_eq!(freq.sample(&logits, 2, &[2, 2, 2, 2]), 5);
        // Speculative extra_seen counts add linearly to base counts (2 base + 2 extra = 4x -> token 5)
        assert_eq!(freq.sample_with_extra(&logits, 2, &[2, 2], &[2, 2]), 5);
    }

    /// Spock witness (`specs/sinter_sampler_and_tekken.spock`): verifies finite penalized
    /// probability normalization and incremental repetition penalty sync.
    #[test]
    fn fast_single_pass_penalized_probs_match_when_argmax_is_seen() {
        let mut logits = vec![-20.0f32; 64];
        logits[3] = 10.0; // seen argmax -> penalized down to 8.5
        logits[9] = 9.2; // unseen -> becomes new true max (9.2)
        logits[12] = 8.8; // unseen -> second highest

        let mut sampler = Sampler::new(SamplingParams {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
            seed: Some(7),
        });
        let probs = sampler
            .build_filtered_probs_with_extra(&logits, 3, &[3, 1, 2], &[])
            .expect("non-greedy probs");
        assert_eq!(probs[0].0, 9, "unseen token 9 must outrank seen argmax 3");
        assert_eq!(probs[1].0, 12);
        assert_eq!(probs[2].0, 3);
        let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-4, "probabilities must sum to 1: {sum}");
    }

    #[test]
    fn extra_seen_speculative_penalties_match_full_slice_reference() {
        let mut logits = vec![-12.0f32; 128];
        logits[5] = 9.5;
        logits[11] = 9.1;
        logits[17] = 8.9;
        logits[23] = 8.6;
        logits[42] = 8.2;
        logits[77] = -1.5;

        let configs = [
            // Non-boosting presence penalty (Qwen default)
            SamplingParams {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.05,
                repetition_penalty: 1.0,
                presence_penalty: 1.5,
                frequency_penalty: 0.0,
                seed: Some(12345),
            },
            // Combined repetition + presence + frequency penalty (non-boosting)
            SamplingParams {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                repetition_penalty: 1.15,
                presence_penalty: 1.2,
                frequency_penalty: 0.35,
                seed: Some(67890),
            },
            // Boosting negative presence penalty (general path)
            SamplingParams {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 16,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: -0.5,
                frequency_penalty: 0.0,
                seed: Some(11111),
            },
            // Greedy with explicit presence + frequency penalty
            SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 1.5,
                frequency_penalty: 0.25,
                seed: Some(22222),
            },
        ];

        for params in configs {
            let mut inc = Sampler::new(params.clone());
            let mut full_ref = Sampler::new(params.clone());

            // Also test empty base + non-empty extra_seen
            let mut base: Vec<u32> = Vec::new();
            let draft_batches: &[&[u32]] = &[
                &[5, 11, 17],
                &[17, 23, 42, 77],
                &[5, 42, 11, 99, 23],
            ];
            for &batch in draft_batches {
                let mut extra: Vec<u32> = Vec::new();
                let mut ref_recent = base.clone();
                for &dt in batch {
                    let p_inc = inc.build_filtered_probs_with_extra(&logits, 5, &base, &extra);
                    let p_ref = full_ref.build_filtered_probs_with_extra(&logits, 5, &ref_recent, &[]);
                    assert_eq!(p_inc, p_ref, "filtered probs mismatch for params={params:?}");

                    let r_inc = inc.verify_draft_token_with_extra(dt, &logits, 5, &base, &extra);
                    let r_ref = full_ref.verify_draft_token(dt, &logits, 5, &ref_recent);
                    assert_eq!(r_inc, r_ref, "verify_draft_token mismatch for params={params:?}");

                    extra.push(dt);
                    ref_recent.push(dt);
                }
                let s_inc = inc.sample_with_extra(&logits, 5, &base, &extra);
                let s_ref = full_ref.sample(&logits, 5, &ref_recent);
                assert_eq!(s_inc, s_ref, "bonus sample mismatch for params={params:?}");

                base.extend_from_slice(&extra);
                base.push(s_inc);
            }
            // Confirm `seen_set` stayed synced to `base` without rebuilding on `extra`
            assert_eq!(inc.seen_synced_len, base.len() - (draft_batches.last().unwrap().len() + 1));
            let _ = inc.sample(&logits, 5, &base);
            assert_eq!(inc.seen_synced_len, base.len());
        }
    }

    #[test]
    fn gpu_topk_candidates_sampling_and_verify_match_full_logits() {
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 20.0
        };
        let vocab = 2048usize;
        let logits: Vec<f32> = (0..vocab).map(|_| next_f()).collect();
        let mut recent: Vec<u32> = vec![12, 45, 45, 99, 512, 1024, 12];
        let extra: Vec<u32> = vec![45, 777];

        for &(rep, pres, freq) in &[
            (1.0f32, 0.0f32, 0.0f32),
            (1.15, 0.4, 0.2),
            (0.9, -0.3, 0.0),
        ] {
            for &temp in &[0.0f32, 0.7f32, 1.3f32] {
                let params = SamplingParams {
                    temperature: temp,
                    top_p: 0.9,
                    top_k: 40,
                    min_p: 0.05,
                    repetition_penalty: rep,
                    presence_penalty: pres,
                    frequency_penalty: freq,
                    seed: Some(99),
                };
                let mut ref_sampler = Sampler::new(params.clone());
                let mut cand_sampler = Sampler::new(params);
                if rep == 1.0 && pres == 0.0 && freq == 0.0 && temp == 0.0 {
                    assert!(!cand_sampler.can_use_gpu_topk());
                    continue;
                }
                assert!(cand_sampler.can_use_gpu_topk());

                // Simulate exact GPU penalized top-256 extraction
                let mut all_adj: Vec<(u32, f32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(i, &raw)| {
                        let id = i as u32;
                        let c = recent.iter().chain(extra.iter()).filter(|&&t| t == id).count();
                        let mut v = raw;
                        if c > 0 {
                            if (rep - 1.0).abs() >= 1e-5 {
                                v = if v > 0.0 { v / rep } else { v * rep };
                            }
                            v -= pres + freq * (c as f32);
                        }
                        (id, v)
                    })
                    .collect();
                all_adj.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let gpu_argmax = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                let top256 = all_adj[..256].to_vec();

                let ref_s = ref_sampler.sample_with_extra(&logits, gpu_argmax, &recent, &extra);
                let cand_s = cand_sampler.sample_from_cands(top256.clone(), gpu_argmax);
                assert_eq!(cand_s, ref_s);

                for &dtok in &[top256[0].0, top256[3].0, 1234u32] {
                    let rv = ref_sampler.verify_draft_token_with_extra(dtok, &logits, gpu_argmax, &recent, &extra);
                    let cv = cand_sampler.verify_from_cands(dtok, top256.clone(), gpu_argmax);
                    assert_eq!(cv, rv);
                }
            }
            recent.push(777);
        }
    }
}
