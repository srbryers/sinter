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
