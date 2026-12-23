use std::collections::HashMap;

pub const MAX_SPEC_DRAFT: usize = 5;

/// Machine-checked ARM64 admission gate proved against `specs/sinter_kv_slot_gate.law` (UL-20).
///
/// Returns `1` iff committing `1 + accepted` tokens from a speculative round of width `draft_len`
/// at KV position `pos` stays strictly within `max_seq` without signed 64-bit overflow or
/// `accepted > draft_len`.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn sinter_law_spec_step_admitted(
    pos: i64,
    draft_len: i64,
    accepted: i64,
    max_seq: i64,
) -> i64 {
    if pos >= 0
        && max_seq > 0
        && pos < max_seq
        && draft_len >= 0
        && draft_len <= 16
        && accepted >= 0
        && accepted <= draft_len
        && accepted < max_seq.wrapping_sub(pos)
    {
        1
    } else {
        0
    }
}

/// Safe Rust wrapper around the ARM64-proved speculative KV-slot admission gate.
#[inline]
pub fn spec_step_admitted(pos: usize, draft_len: usize, accepted: usize, max_seq: usize) -> bool {
    let Ok(p) = i64::try_from(pos) else {
        return false;
    };
    let Ok(d) = i64::try_from(draft_len) else {
        return false;
    };
    let Ok(a) = i64::try_from(accepted) else {
        return false;
    };
    let Ok(m) = i64::try_from(max_seq) else {
        return false;
    };
    sinter_law_spec_step_admitted(p, d, a, m) == 1
}

const SESSION_CAP: usize = 65_536;

/// Cross-request rolling token history (Tier 2) so repeated model phrasing,
/// thinking tags, JSON/Markdown structures, and codebase idioms draft even on cold prompts.
pub struct SessionNgramBank {
    tokens: Vec<u32>,
    idx3: HashMap<(u32, u32, u32), usize>,
}

impl SessionNgramBank {
    pub fn new() -> Self {
        Self {
            tokens: Vec::with_capacity(4096),
            idx3: HashMap::with_capacity(4096),
        }
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.idx3.clear();
    }

    pub fn push_slice(&mut self, toks: &[u32]) {
        if toks.is_empty() {
            return;
        }
        if self.tokens.len() + toks.len() > SESSION_CAP {
            // Keep the most recent half and rebuild index cleanly (~0.5 ms once every 32K tokens)
            let keep = SESSION_CAP / 2;
            let start = self.tokens.len().saturating_sub(keep);
            self.tokens.drain(0..start);
            self.idx3.clear();
            if self.tokens.len() >= 3 {
                for i in 2..self.tokens.len() {
                    let key = (self.tokens[i - 2], self.tokens[i - 1], self.tokens[i]);
                    self.idx3.insert(key, i);
                }
            }
        }
        for &t in toks {
            let pos = self.tokens.len();
            self.tokens.push(t);
            if pos >= 2 {
                let key = (self.tokens[pos - 2], self.tokens[pos - 1], t);
                self.idx3.insert(key, pos);
            }
        }
    }

    /// Propose up to `max_k` continuation tokens from cross-request history (requires >= 4-gram match for high precision).
    pub fn propose(&self, tail: &[u32], max_k: usize, eos_ids: &[u32], out: &mut Vec<u32>) -> usize {
        out.clear();
        let n = tail.len();
        if n < 4 || max_k == 0 {
            return 0;
        }
        let key = (tail[n - 3], tail[n - 2], tail[n - 1]);
        let Some(&end_pos) = self.idx3.get(&key) else {
            return 0;
        };
        if end_pos < 3 || end_pos + 1 >= self.tokens.len() {
            return 0;
        }
        if self.tokens[end_pos - 3] != tail[n - 4] {
            return 0;
        }
        let want = max_k.min(3);
        let avail = (self.tokens.len() - (end_pos + 1)).min(want);
        for &t in &self.tokens[end_pos + 1..end_pos + 1 + avail] {
            if eos_ids.contains(&t) {
                break;
            }
            out.push(t);
        }
        out.len()
    }
}

/// Per-request O(1) N-gram drafter (Tier 1: current prompt + generated tokens,
/// backed by Tier 2 cross-request `SessionNgramBank`).
pub struct RequestDrafter {
    seq: Vec<u32>,
    idx3: HashMap<(u32, u32, u32), usize>,
    consecutive_zero_accepts: u32,
    skip_steps: u32,
}

impl RequestDrafter {
    pub fn new(prompt_tokens: &[u32]) -> Self {
        let cap = prompt_tokens.len() + 512;
        let mut d = Self {
            seq: Vec::with_capacity(cap),
            idx3: HashMap::with_capacity(cap),
            consecutive_zero_accepts: 0,
            skip_steps: 0,
        };
        for &t in prompt_tokens {
            d.push_token(t);
        }
        d
    }

    #[inline]
    pub fn push_token(&mut self, tok: u32) {
        let pos = self.seq.len();
        self.seq.push(tok);
        if pos >= 3 {
            let prev = pos - 1;
            self.idx3
                .insert((self.seq[prev - 2], self.seq[prev - 1], self.seq[prev]), prev);
        }
    }

    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        if accepted == 0 {
            self.consecutive_zero_accepts = self.consecutive_zero_accepts.saturating_add(1);
            if self.consecutive_zero_accepts >= 2 {
                self.skip_steps = 2;
            }
        } else {
            self.consecutive_zero_accepts = 0;
            self.skip_steps = 0;
        }
    }

    /// Propose up to `max_k` high-confidence draft tokens (`0..=MAX_SPEC_DRAFT`) to verify alongside `current_tok`.
    /// When `strict_4gram` is true (e.g. Official MTP is active), only override MTP on exact >=4-gram matches!
    pub fn propose(
        &mut self,
        session: &SessionNgramBank,
        max_k: usize,
        strict_4gram: bool,
        eos_ids: &[u32],
        out: &mut Vec<u32>,
    ) -> usize {
        out.clear();
        let max_k = max_k.min(MAX_SPEC_DRAFT);
        if max_k == 0 || self.seq.len() < 3 {
            return 0;
        }
        if self.skip_steps > 0 {
            self.skip_steps -= 1;
            return 0;
        }

        let n = self.seq.len();

        // 1. Tier 1: exact match in current prompt + generated output.
        //    When Official MTP is active (`strict_4gram`), require a >=6-gram match so short
        //    4-word English/math phrases never steal turns from MTP's 73-91% neural drafter!
        let k3 = (self.seq[n - 3], self.seq[n - 2], self.seq[n - 1]);
        if let Some(&end_pos) = self.idx3.get(&k3) {
            if end_pos + 1 < n {
                let four_match = n >= 4 && end_pos >= 3 && self.seq[end_pos - 3] == self.seq[n - 4];
                let six_match = four_match
                    && n >= 6
                    && end_pos >= 5
                    && self.seq[end_pos - 4] == self.seq[n - 5]
                    && self.seq[end_pos - 5] == self.seq[n - 6];
                if !strict_4gram || six_match {
                    let want = if four_match { max_k } else { max_k.min(3) };
                    let avail = (n - 1 - end_pos).min(want);
                    for &t in &self.seq[end_pos + 1..end_pos + 1 + avail] {
                        if eos_ids.contains(&t) {
                            break;
                        }
                        out.push(t);
                    }
                    if !out.is_empty() {
                        return out.len();
                    }
                }
            }
        }

        // 2. Tier 2: Cross-request session >= 4-gram match (only when MTP is inactive)
        if !strict_4gram {
            return session.propose(&self.seq, max_k, eos_ids, out);
        }
        0
    }
}

/// Multi-window (8, 4, 2) incremental prompt-lookup drafter with online Beta-Bernoulli
/// per-window acceptance estimation and match-extension confidence boosting.
/// Competes with DFlash2 via `Dflash2AdaptiveController::choose_lookup_k` so copy/edit/code
/// spans draft up to 7 tokens at ~0.0 ms GPU draft cost while fresh reasoning stays on DFlash2.
pub struct PromptLookup {
    seq: Vec<u32>,
    tables: [WindowTable; 3],
    estimates: [LookupEstimate; 3],
    indexed: usize,
    last_proposal: Vec<u32>,
    last_window: Option<usize>,
    last_match_len: usize,
}

#[derive(Clone, Copy, Default)]
struct LookupEstimate {
    hits: f64,
    misses: f64,
}

struct WindowTable {
    keys: Vec<u64>,
    ends: Vec<u32>, // end_pos + 1; 0 = empty
    size: usize,
}

impl WindowTable {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            ends: Vec::new(),
            size: 0,
        }
    }

    fn insert(&mut self, key: u64, end_pos: u32) {
        if (self.size + 1) * 2 > self.keys.len() {
            let old_keys = std::mem::take(&mut self.keys);
            let old_ends = std::mem::take(&mut self.ends);
            let cap = (old_keys.len() * 2).max(2048);
            self.keys = vec![0u64; cap];
            self.ends = vec![0u32; cap];
            self.size = 0;
            for i in 0..old_keys.len() {
                if old_ends[i] != 0 {
                    self.insert(old_keys[i], old_ends[i] - 1);
                }
            }
        }
        let mask = self.keys.len() - 1;
        let mut slot = (key as usize) & mask;
        loop {
            if self.ends[slot] == 0 {
                self.keys[slot] = key;
                self.ends[slot] = end_pos + 1;
                self.size += 1;
                return;
            }
            if self.keys[slot] == key {
                self.ends[slot] = end_pos + 1;
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn find(&self, key: u64) -> u32 {
        if self.keys.is_empty() {
            return 0;
        }
        let mask = self.keys.len() - 1;
        let mut slot = (key as usize) & mask;
        loop {
            let e = self.ends[slot];
            if e == 0 {
                return 0;
            }
            if self.keys[slot] == key {
                return e;
            }
            slot = (slot + 1) & mask;
        }
    }
}

#[inline]
fn window_hash(tokens: &[u32]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ (tokens.len() as u64);
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccdu64);
        h ^= h >> 32;
    }
    h
}

impl PromptLookup {
    pub const WINDOWS: [usize; 3] = [8, 4, 2];
    pub const MAX_DRAFTS: usize = 7;
    const DECAY: f64 = 0.90;
    const PRIOR_HITS: f64 = 1.0;
    const PRIOR_MISSES: f64 = 3.0;
    const MIN_PROB: f64 = 0.01;
    const MAX_PROB: f64 = 0.97;
    const CONFIDENT_PROB: f64 = 0.95;
    const MATCH_FLOOR: usize = 8;
    const MATCH_LIMIT: usize = 128;

    pub fn new(prompt_tokens: &[u32]) -> Self {
        let mut s = Self {
            seq: Vec::with_capacity(prompt_tokens.len() + 512),
            tables: [WindowTable::new(), WindowTable::new(), WindowTable::new()],
            estimates: [LookupEstimate::default(); 3],
            indexed: 0,
            last_proposal: Vec::with_capacity(Self::MAX_DRAFTS),
            last_window: None,
            last_match_len: 0,
        };
        s.seq.extend_from_slice(prompt_tokens);
        s
    }

    #[inline]
    pub fn push_token(&mut self, tok: u32) {
        self.seq.push(tok);
    }

    #[inline]
    pub fn push_slice(&mut self, toks: &[u32]) {
        self.seq.extend_from_slice(toks);
    }

    fn index_until(&mut self, end: usize) {
        if end <= self.indexed {
            return;
        }
        for pos in self.indexed..end {
            for (wi, &wlen) in Self::WINDOWS.iter().enumerate() {
                if pos + 1 < wlen {
                    continue;
                }
                let h = window_hash(&self.seq[pos + 1 - wlen..=pos]);
                self.tables[wi].insert(h, pos as u32);
            }
        }
        self.indexed = end;
    }

    /// Propose up to `max_k` (<= 7) continuation tokens after the latest matching suffix.
    /// Returns `(count, per_token_prob, is_confident)`.
    pub fn propose(&mut self, max_k: usize, eos_ids: &[u32], out: &mut Vec<u32>) -> (usize, f64, bool) {
        out.clear();
        self.last_proposal.clear();
        self.last_window = None;
        self.last_match_len = 0;

        let want = max_k.min(Self::MAX_DRAFTS);
        let len = self.seq.len();
        if want == 0 || len < 2 {
            return (0, 0.0, false);
        }

        // Index windows strictly before the current anchor (`len - 1`) so matches are strictly earlier.
        self.index_until(len - 1);

        for (wi, &wlen) in Self::WINDOWS.iter().enumerate() {
            if len < wlen + 1 {
                continue;
            }
            let suffix = &self.seq[len - wlen..len];
            let end1 = self.tables[wi].find(window_hash(suffix));
            if end1 == 0 {
                continue;
            }
            let end = (end1 - 1) as usize;
            if end + 1 < wlen || end + 1 >= len {
                continue;
            }
            if &self.seq[end + 1 - wlen..=end] != suffix {
                continue;
            }

            // Extend backward to detect long exact copied spans (e.g., code blocks / JSON).
            let mut match_len = wlen;
            while match_len < Self::MATCH_LIMIT
                && match_len <= end
                && self.seq[end - match_len] == self.seq[len - 1 - match_len]
            {
                match_len += 1;
            }

            let period = len - 1 - end;
            for j in 0..want {
                let src = end + 1 + j;
                let tok = if src < len {
                    self.seq[src]
                } else if period > 0 && j >= period {
                    out[j - period]
                } else {
                    break;
                };
                if eos_ids.contains(&tok) {
                    break;
                }
                out.push(tok);
            }
            if out.is_empty() {
                continue;
            }

            self.last_proposal.extend_from_slice(out);
            self.last_window = Some(wi);
            self.last_match_len = match_len;
            let prob = self.estimate_prob(wi, match_len);
            return (out.len(), prob, prob >= Self::CONFIDENT_PROB);
        }

        (0, 0.0, false)
    }

    #[inline]
    fn estimate_prob(&self, wi: usize, match_len: usize) -> f64 {
        let est = self.estimates[wi];
        let matched_bonus = match_len.saturating_sub(Self::MATCH_FLOOR) as f64;
        let num = est.hits + Self::PRIOR_HITS + matched_bonus;
        let den = est.hits + est.misses + Self::PRIOR_HITS + Self::PRIOR_MISSES + matched_bonus;
        (num / den).clamp(Self::MIN_PROB, Self::MAX_PROB)
    }

    /// Observe the tokens actually committed AFTER the anchor in the last round
    /// (whether verified from this proposal or from DFlash2!).
    pub fn observe(&mut self, committed_after_anchor: &[u32]) {
        let Some(wi) = self.last_window.take() else {
            return;
        };
        let limit = self.last_proposal.len().min(committed_after_anchor.len());
        if limit == 0 {
            return;
        }
        let mut hits = 0usize;
        while hits < limit && self.last_proposal[hits] == committed_after_anchor[hits] {
            hits += 1;
        }
        let est = &mut self.estimates[wi];
        est.hits = Self::DECAY * est.hits + (hits as f64);
        est.misses = Self::DECAY * est.misses + if hits < limit { 1.0 } else { 0.0 };
    }
}

/// Online-calibrated Bellman expected-throughput + backoff controller for CUDA DFlash2
/// speculative decoding.
///
/// On discrete NVIDIA GPUs, `B=1` runs a specialized cooperative megakernel while `B=2..=8`
/// runs CUDA-Graph batched verification (`T(B) / T(1) ~= 1.55x..2.52x` on L4). Verifying
/// low-confidence drafts at wide `B` or repeatedly paying `draft_ms` on low-confidence prose
/// streaks slows decoding below `B=1`. This controller:
/// 1. Tracks live EMA latencies for `verify_ms[1..=8]`, `draft_ms`, `commit_ms`, and `conf_cal`.
/// 2. Chooses optimal verify width `k in 0..=max_k` (`0` = fall back to `B=1`) using the exact
///    post-draft Bellman surplus `V(k) = E[tok(k)] - R_target * T_rem(k)`.
/// 3. Applies an exponential-capped draft cooldown (`skip_draft_rem <= 4`) after consecutive
///    low-confidence skips or zero-accept rounds, running pure `B=1` with zero draft overhead
///    (while still committing DFlash2 taps so the drafter KV cache stays lossless).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct CudaDflashController {
    verify_ms: [f64; 9],
    seen_b: [u16; 9],
    draft_ms: f64,
    commit_ms: f64,
    conf_cal: f64,
    spec_tok_per_ms: f64,
    consec_low: usize,
    skip_draft_rem: usize,
    max_draft_k: usize,
}

impl Default for CudaDflashController {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaDflashController {
    /// Seeded from measured NVIDIA L4 Qwen4-35B-A3B-4bit timings; live EMA adapts automatically
    /// to any GPU, model precision, or context length.
    pub fn new() -> Self {
        let verify_ms = [0.0, 11.0, 17.1, 18.7, 20.3, 22.2, 24.2, 26.0, 27.7];
        Self {
            verify_ms,
            seen_b: [0; 9],
            draft_ms: 2.6,
            commit_ms: 1.1,
            conf_cal: 0.92,
            spec_tok_per_ms: 1.0 / verify_ms[1],
            consec_low: 0,
            skip_draft_rem: 0,
            max_draft_k: 7,
        }
    }

    /// Seed initial latency curve from CUDA device name / SM count so the first few steps start
    /// near the hardware's actual curve before EMA locks in.
    pub fn for_cuda_device(name: &str, sm_count: i32) -> Self {
        let mut ctrl = Self::new();
        let upper = name.to_ascii_uppercase();
        let scale = if upper.contains("H200") || upper.contains("B200") || upper.contains("B100") {
            0.18
        } else if upper.contains("H100") || upper.contains("5090") {
            0.22
        } else if upper.contains("A100") || upper.contains("4090") || upper.contains("L40") {
            0.35
        } else if upper.contains("3090") || upper.contains("A10") || upper.contains("4080") {
            0.55
        } else if upper.contains("T4") {
            1.15
        } else if sm_count >= 120 {
            0.35
        } else if sm_count >= 80 {
            0.60
        } else {
            1.0
        };
        for v in &mut ctrl.verify_ms[1..] {
            *v *= scale;
        }
        ctrl.draft_ms *= scale;
        ctrl.commit_ms *= scale.sqrt();
        ctrl.spec_tok_per_ms = 1.0 / ctrl.verify_ms[1].max(0.5);
        ctrl
    }

    /// Reset per-request streak/cooldown and domain calibration while preserving learned GPU timing curves.
    pub fn reset_for_request(&mut self) {
        self.consec_low = 0;
        self.skip_draft_rem = 0;
        self.conf_cal = 0.94;
        self.spec_tok_per_ms = 1.0 / self.verify_ms[1].max(0.5);
    }

    /// Returns `true` if DFlash2 should run `draft_with_conf` on this step, or `false` if in
    /// low-confidence cooldown (caller runs pure `B=1` and still commits taps).
    pub fn should_draft(&mut self) -> bool {
        if self.skip_draft_rem > 0 {
            self.skip_draft_rem -= 1;
            return false;
        }
        true
    }

    /// Post-draft optimal verify width `k in 0..=max_k` (`0` = skip verify and run `B=1`).
    /// `confs` must already be truncated before any EOS token.
    ///
    /// Uses the exact post-draft Bellman surplus relative to `B=1` (`r_b1 = 1 / verify_ms[1]`):
    /// `V(k) = E[tok(k)] - r_b1 * T_rem(k)` vs `V(0) = 0`.
    /// Never uses N-gram/speculative `spec_tok_per_ms` as the hurdle, because falling back to `B=1`
    /// only earns `r_b1` on this step.
    pub fn choose_k(&self, confs: &[f32], max_k: usize) -> usize {
        let lim = max_k.min(confs.len()).min(self.max_draft_k);
        if lim == 0 {
            return 0;
        }
        let r_b1 = 1.0 / self.verify_ms[1].max(0.5);
        // Require a small +0.04 token (~0.45ms) margin over B=1 to avoid borderline thrashing.
        let mut best_k = 0usize;
        let mut best_v = 0.04f64;
        let mut p_cum = 1.0f64;
        let mut e_tok = 1.0f64;
        for k in 1..=lim {
            let p_i = (self.conf_cal * (confs[k - 1] as f64)).clamp(0.02, 0.995);
            p_cum *= p_i;
            e_tok += p_cum;
            let t_rem = (self.verify_ms[k + 1] + self.commit_ms).max(0.5);
            let v = e_tok - r_b1 * t_rem;
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        best_k
    }

    /// Record a `B=1` step. Set `drafted_and_skipped = true` when `draft_with_conf` ran and
    /// `choose_k` returned `0` (so consecutive low-confidence probes trigger a short cooldown).
    pub fn observe_b1(&mut self, step_b1_ms: f64, step_draft_ms: f64, drafted_and_skipped: bool) {
        if step_b1_ms > 0.3 && step_b1_ms < 500.0 {
            let alpha = if self.seen_b[1] == 0 && step_b1_ms > self.verify_ms[1] * 1.5 {
                0.08
            } else {
                0.20
            };
            self.verify_ms[1] = (1.0 - alpha) * self.verify_ms[1] + alpha * step_b1_ms;
            self.seen_b[1] = self.seen_b[1].saturating_add(1);
            // Keep verify_ms[2..=8] strictly above verify_ms[1]
            if self.verify_ms[2] < self.verify_ms[1] + 1.0 {
                self.verify_ms[2] = self.verify_ms[1] + 1.5;
            }
        }
        if drafted_and_skipped {
            if step_draft_ms > 0.05 && step_draft_ms < 200.0 {
                self.draft_ms = 0.85 * self.draft_ms + 0.15 * step_draft_ms;
            }
            let total = (step_b1_ms + step_draft_ms).max(0.5);
            self.spec_tok_per_ms = 0.90 * self.spec_tok_per_ms + 0.10 * (1.0 / total);
            self.consec_low = (self.consec_low + 1).min(3);
            if self.consec_low >= 2 {
                // Skip at most 2 tokens before re-probing so predictable phrases/code are caught quickly.
                self.skip_draft_rem = (self.consec_low - 1).min(2);
            }
        } else {
            let total = step_b1_ms.max(0.5);
            self.spec_tok_per_ms = 0.90 * self.spec_tok_per_ms + 0.10 * (1.0 / total);
        }
    }

    /// Record a completed DFlash2 speculative verify + commit round.
    pub fn observe_verify(
        &mut self,
        k_use: usize,
        n_acc: usize,
        confs: &[f32],
        step_draft_ms: f64,
        step_verify_ms: f64,
        step_commit_ms: f64,
    ) {
        self.update_verify_timing(k_use, step_verify_ms, step_commit_ms);
        if step_draft_ms > 0.05 && step_draft_ms < 200.0 {
            self.draft_ms = 0.80 * self.draft_ms + 0.20 * step_draft_ms;
        }
        let step_total = (step_draft_ms + step_verify_ms + step_commit_ms).max(0.5);
        let step_tps = (1.0 + n_acc as f64) / step_total;
        self.spec_tok_per_ms = 0.85 * self.spec_tok_per_ms + 0.15 * step_tps;

        // Online confidence calibration (same stable damped-ratio rule as Metal DFlash2)
        if k_use > 0 && confs.len() >= k_use {
            let mut p_cum = 1.0f64;
            let mut pred_acc = 0.0f64;
            for &c in &confs[..k_use] {
                p_cum *= (self.conf_cal * (c as f64)).clamp(0.02, 0.995);
                pred_acc += p_cum;
            }
            let ratio = ((n_acc as f64) + 0.25) / (pred_acc + 0.25);
            let target = (self.conf_cal * ratio.powf(0.25)).clamp(0.65, 1.15);
            self.conf_cal = 0.85 * self.conf_cal + 0.15 * target;
        }

        if n_acc == 0 {
            self.consec_low = (self.consec_low + 1).min(3);
            if self.consec_low >= 2 {
                self.skip_draft_rem = (self.consec_low - 1).min(2);
            }
        } else {
            self.consec_low = 0;
            self.skip_draft_rem = 0;
        }
    }

    /// Record an N-gram / PromptLookup speculative verify + commit round (0 draft cost).
    pub fn observe_lookup_verify(
        &mut self,
        k_use: usize,
        n_acc: usize,
        step_verify_ms: f64,
        step_commit_ms: f64,
    ) {
        self.update_verify_timing(k_use, step_verify_ms, step_commit_ms);
        let step_total = (step_verify_ms + step_commit_ms).max(0.5);
        let step_tps = (1.0 + n_acc as f64) / step_total;
        self.spec_tok_per_ms = 0.85 * self.spec_tok_per_ms + 0.15 * step_tps;
        if n_acc >= 1 {
            self.consec_low = 0;
            self.skip_draft_rem = 0;
        }
    }

    fn update_verify_timing(&mut self, k_use: usize, step_verify_ms: f64, step_commit_ms: f64) {
        let b = (k_use + 1).clamp(2, 8);
        if step_verify_ms > 0.5 && step_verify_ms < 500.0 {
            // Skip one-time CUDA Graph capture outlier spikes so they never distort the steady curve.
            if self.seen_b[b] == 0 && step_verify_ms > self.verify_ms[b] * 1.25 {
                self.seen_b[b] = 1;
            } else {
                self.verify_ms[b] = 0.75 * self.verify_ms[b] + 0.25 * step_verify_ms;
                self.seen_b[b] = self.seen_b[b].saturating_add(1);

                let min_gap = (self.verify_ms[1] * 0.06).clamp(0.25, 0.8);
                let fill_gap = (self.verify_ms[1] * 0.11).clamp(0.4, 1.3);
                for j in (b + 1)..=8 {
                    if self.verify_ms[j] < self.verify_ms[j - 1] + min_gap {
                        self.verify_ms[j] = self.verify_ms[j - 1] + fill_gap;
                    }
                }
                for j in (2..b).rev() {
                    if self.verify_ms[j] > self.verify_ms[j + 1] - min_gap {
                        self.verify_ms[j] = (self.verify_ms[j + 1] - fill_gap).max(self.verify_ms[1] + 1.0);
                    }
                }
            }
        }
        if step_commit_ms > 0.05 && step_commit_ms < 100.0 {
            self.commit_ms = 0.80 * self.commit_ms + 0.20 * step_commit_ms;
        }
    }

    pub fn conf_cal(&self) -> f64 {
        self.conf_cal
    }

    pub fn verify_ms_for(&self, b: usize) -> f64 {
        self.verify_ms[b.min(8)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_lookup_matches_long_spans_and_updates_confidence() {
        let mut prompt: Vec<u32> = (100..130).collect();
        // Repeat a 12-token code span at the end of prompt so lookup should be confident immediately
        prompt.extend_from_slice(&[105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116]);
        let mut lkp = PromptLookup::new(&prompt);
        let mut out = Vec::new();
        let (k, p, _conf) = lkp.propose(7, &[999], &mut out);
        assert_eq!(k, 7);
        assert_eq!(out, vec![117, 118, 119, 120, 121, 122, 123]);
        assert!(p > 0.60, "expected boosted probability for 12-tok match, got {p}");

        // Observe full 7/7 acceptance -> probability should climb rapidly
        lkp.observe(&out);
        lkp.push_slice(&out);
        let (k2, p2, _conf2) = lkp.propose(7, &[999], &mut out);
        assert_eq!(k2, 7);
        assert!(p2 > p && p2 > 0.85, "expected higher prob after 7/7 hit: p={p} -> p2={p2}");
        // After a second 7/7 hit, posterior climbs well above 0.90
        lkp.observe(&out);
        lkp.push_slice(&out);
        let (k3, p3, _) = lkp.propose(7, &[999], &mut out);
        assert!(k3 > 0 && p3 > p2 && p3 > 0.90, "expected p3 > 0.90, got {p3}");
    }

    #[test]
    fn prompt_lookup_periodic_repeat_and_eos_stop() {
        // Repeating pattern [10, 20, 30, 10, 20, 30]
        let mut lkp = PromptLookup::new(&[10, 20, 30, 10, 20, 30]);
        let mut out = Vec::new();
        let (k, _p, _) = lkp.propose(7, &[999], &mut out);
        assert_eq!(k, 7);
        assert_eq!(out, vec![10, 20, 30, 10, 20, 30, 10]);

        // EOS token inside continuation must stop proposal cleanly
        let mut lkp_eos = PromptLookup::new(&[1, 2, 3, 999, 4, 1, 2]);
        let (k_eos, _, _) = lkp_eos.propose(7, &[999], &mut out);
        assert_eq!(k_eos, 1);
        assert_eq!(out, vec![3]);
    }

    #[test]
    fn cuda_dflash_controller_selects_narrow_wide_and_b1_fallback() {
        let ctrl = CudaDflashController::new();

        // Medium-confidence prose: should pick narrow verify width (k=2..4, B=3..5), not B=8 and not B=1!
        let prose_med = [0.85f32, 0.72, 0.45, 0.25, 0.20, 0.18, 0.15];
        let k_med = ctrl.choose_k(&prose_med, 7);
        assert!(
            (2..=4).contains(&k_med),
            "expected narrow verify k in 2..=4 for medium-confidence prose, got {k_med}"
        );

        // High-confidence code: should pick full width k=6..7 (B=7..8)
        let code_hi = [0.97f32, 0.95, 0.93, 0.90, 0.88, 0.85, 0.82];
        let k_hi = ctrl.choose_k(&code_hi, 7);
        assert!(k_hi >= 6, "expected wide verify k>=6 for high-confidence code, got {k_hi}");

        // Low-confidence prose: should fall back to B=1 (k=0)
        let prose_lo = [0.52f32, 0.40, 0.30, 0.20, 0.15, 0.10, 0.10];
        let k_lo = ctrl.choose_k(&prose_lo, 7);
        assert_eq!(k_lo, 0, "expected B=1 fallback k=0 for low-confidence prose, got {k_lo}");
    }

    #[test]
    fn cuda_dflash_controller_cooldown_and_calibration() {
        let mut ctrl = CudaDflashController::new();
        assert!(ctrl.should_draft());
        // 1st low-confidence probe -> still probes next step
        ctrl.observe_b1(11.0, 2.6, true);
        assert!(ctrl.should_draft());
        // 2nd consecutive low-confidence probe -> skips 1 step
        ctrl.observe_b1(11.0, 2.6, true);
        assert!(!ctrl.should_draft());
        assert!(ctrl.should_draft());
        // 3rd consecutive miss -> skips 2 steps
        ctrl.observe_b1(11.0, 2.6, true);
        assert!(!ctrl.should_draft());
        assert!(!ctrl.should_draft());
        assert!(ctrl.should_draft());

        // Strong verify round immediately clears cooldown and raises calibration if over-delivering
        let c0 = ctrl.conf_cal();
        let confs = [0.80f32, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50];
        ctrl.observe_verify(4, 4, &confs, 2.5, 22.0, 1.1);
        assert!(ctrl.should_draft());
        assert!(ctrl.conf_cal() > c0, "expected conf_cal to rise after 4/4 accept: {c0} -> {}", ctrl.conf_cal());

        // First-time graph capture spike should be dampened rather than jumping verify_ms wildly
        let v4_before = ctrl.verify_ms_for(4);
        ctrl.observe_verify(3, 2, &confs, 2.5, 45.0, 1.1);
        let v4_after = ctrl.verify_ms_for(4);
        assert!(v4_after < v4_before + 3.0, "graph capture spike was not dampened: {v4_before} -> {v4_after}");

        // Device scaling + reset + lookup observation
        let mut h100 = CudaDflashController::for_cuda_device("NVIDIA H100 80GB HBM3", 132);
        assert!(h100.verify_ms_for(1) < 4.0);
        h100.observe_lookup_verify(4, 3, 5.5, 0.4);
        h100.reset_for_request();
        assert!(h100.should_draft());

        // Fast N-gram lookup rounds must NOT inflate choose_k's hurdle and reject profitable DFlash2 drafts
        let mut code_ctrl = CudaDflashController::new();
        for _ in 0..8 {
            code_ctrl.observe_lookup_verify(5, 5, 22.0, 1.1);
        }
        let code_med = [0.85f32, 0.78, 0.70, 0.50, 0.35, 0.25, 0.20];
        let k_after_ng = code_ctrl.choose_k(&code_med, 7);
        assert!(
            k_after_ng >= 3,
            "fast N-gram streak must not make choose_k reject profitable DFlash2 drafts, got k={k_after_ng}"
        );
    }

    #[test]
    fn spock_witness_speculative_decode() {
        // spock_witness binding for `specs/sinter_speculative_decode.spock`
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_speculative_decode.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        let prompt: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 10, 20, 30];
        let mut drafter = RequestDrafter::new(&prompt);
        let session = SessionNgramBank::new();
        let eos = [999u32];
        let mut out = Vec::new();
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;

        for round in 0..4usize {
            out.clear();
            let k = drafter.propose(&session, MAX_SPEC_DRAFT, false, &eos, &mut out);
            assert!(k <= MAX_SPEC_DRAFT && out.len() == k);
            assert!(!out.contains(&999), "EOS must stop draft proposal");
            let accepted = k.min(round);
            total_drafted += k;
            total_accepted += accepted;
            assert!(total_accepted <= total_drafted, "inv_accept_le_draft violated");
            drafter.record_outcome(k, accepted);
            drafter.push_token(40 + round as u32);
        }

        // Verify CudaDflashController never chooses draft width > max_k (`inv_draft_bounds`).
        let ctrl = CudaDflashController::new();
        let confs = [0.99f32; 16];
        for max_k in 1..=8 {
            let chosen = ctrl.choose_k(&confs, max_k);
            assert!(chosen <= max_k, "chosen {chosen} > max_k {max_k}");
        }
    }

    #[test]
    fn law_witness_sinter_kv_slot_gate() {
        // UL-20 executable trace witness for `specs/sinter_kv_slot_gate.law` + `docs/law/sinter_kv_slot_gate.json`.
        let trace_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("docs/law/sinter_kv_slot_gate.json");
        let raw = std::fs::read_to_string(&trace_path)
            .expect("missing docs/law/sinter_kv_slot_gate.json");
        let rows: Vec<serde_json::Value> =
            serde_json::from_str(&raw).expect("valid JSON array in sinter_kv_slot_gate.json");
        assert!(rows.len() >= 20, "expected >= 20 trace rows, got {}", rows.len());
        let mut saw_zero = false;
        let mut saw_one = false;
        for (idx, row) in rows.iter().enumerate() {
            let inputs = row["inputs"].as_array().expect("inputs array");
            assert_eq!(inputs.len(), 4, "row {idx} must have 4 inputs");
            let vals: Vec<i64> = inputs
                .iter()
                .map(|v| {
                    let s = v.as_str().expect("hex string");
                    u64::from_str_radix(s, 16).expect("valid 64-bit hex") as i64
                })
                .collect();
            let expected = u64::from_str_radix(
                row["result"].as_str().expect("result hex string"),
                16,
            )
            .expect("valid result hex") as i64;
            let actual = sinter_law_spec_step_admitted(vals[0], vals[1], vals[2], vals[3]);
            assert_eq!(
                actual, expected,
                "row {idx} mismatch for inputs={vals:?}: actual={actual} expected={expected}"
            );
            if actual == 0 {
                saw_zero = true;
            } else if actual == 1 {
                saw_one = true;
            }
        }
        assert!(saw_zero && saw_one, "trace must cover both 0 and 1 outcomes");
        assert!(spec_step_admitted(0, 5, 5, 6));
        assert!(!spec_step_admitted(0, 5, 5, 5));
        assert!(!spec_step_admitted(10, 4, 5, 100));
    }
}
