use std::collections::HashMap;

pub const MAX_SPEC_DRAFT: usize = 5;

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
}
