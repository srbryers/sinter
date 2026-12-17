//! Native Mistral Tekken (v3–v15) byte-level BPE tokenizer loaded directly from `tekken.json`.
//!
//! Layout of Mistral `tekken.json`:
//! - `special_tokens`: `rank` in `0..num_special_tokens` (e.g. `0..1000`), mapped directly to token ID `rank`.
//! - `vocab`: byte-level BPE merges (`rank` in `0..vocab_len`), mapped to token ID `rank + num_special_tokens`.
//! - `config.pattern`: regex pre-tokenizer (Tiktoken/Tekken pattern).

use std::collections::HashMap;
use std::path::Path;

use base64::Engine as _;
use fancy_regex::Regex;
use serde::Deserialize;

#[derive(Deserialize)]
struct TekkenJson {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: usize,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

pub struct TekkenBpe {
    pattern: Regex,
    num_special: usize,
    #[allow(dead_code)]
    vocab_size: usize,
    /// Map raw byte piece -> BPE rank (0..vocab_len). Final token ID is `rank + num_special`.
    encoder: HashMap<Vec<u8>, u32>,
    /// Map BPE rank -> raw bytes (`decoder[rank]`).
    decoder: Vec<Vec<u8>>,
    /// Map special token string -> token ID (`0..num_special`).
    special_to_id: HashMap<String, u32>,
    /// Map special token ID -> (token_str, is_control).
    id_to_special: Vec<Option<(String, bool)>>,
    /// Sorted longest-first special token strings for fast splitting when `add_special == true`.
    special_sorted: Vec<(String, u32)>,
}

impl TekkenBpe {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let parsed: TekkenJson = serde_json::from_str(text)
            .map_err(|e| format!("Invalid tekken.json: {e}"))?;
        let num_special = parsed.config.default_num_special_tokens;
        let vocab_size = parsed.config.default_vocab_size;
        let max_bpe_tokens = vocab_size.saturating_sub(num_special);

        let pattern = Regex::new(&parsed.config.pattern)
            .map_err(|e| format!("Invalid tekken regex pattern: {e}"))?;

        let mut encoder = HashMap::with_capacity(parsed.vocab.len().min(max_bpe_tokens));
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); max_bpe_tokens];

        for entry in parsed.vocab {
            if entry.rank >= max_bpe_tokens {
                continue;
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(entry.token_bytes.as_bytes())
                .map_err(|e| format!("Invalid base64 in tekken vocab rank {}: {e}", entry.rank))?;
            encoder.insert(bytes.clone(), entry.rank as u32);
            decoder[entry.rank] = bytes;
        }

        let mut special_to_id = HashMap::with_capacity(parsed.special_tokens.len());
        let mut id_to_special: Vec<Option<(String, bool)>> = vec![None; num_special];
        let mut special_sorted: Vec<(String, u32)> = Vec::new();

        for sp in parsed.special_tokens {
            if sp.rank >= num_special {
                continue;
            }
            let id = sp.rank as u32;
            special_to_id.insert(sp.token_str.clone(), id);
            id_to_special[sp.rank] = Some((sp.token_str.clone(), sp.is_control));
            if !sp.token_str.starts_with("<SPECIAL_") {
                special_sorted.push((sp.token_str, id));
            }
        }
        special_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Self {
            pattern,
            num_special,
            vocab_size,
            encoder,
            decoder,
            special_to_id,
            id_to_special,
            special_sorted,
        })
    }

    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some(&id) = self.special_to_id.get(token) {
            return Some(id);
        }
        self.encoder
            .get(token.as_bytes())
            .map(|&rank| rank + self.num_special as u32)
    }

    /// Encode text into Tekken token IDs.
    /// When `parse_special` is true, known Mistral special tokens (`<s>`, `[INST]`, `[/INST]`,
    /// `[SYSTEM_PROMPT]`, `[MODEL_SETTINGS]`, `[THINK]`, `[/THINK]`, etc.) are emitted as their
    /// dedicated control/special IDs (`0..num_special`).
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, String> {
        if !parse_special {
            let mut out = Vec::new();
            self.encode_ordinary_into(text, &mut out);
            return Ok(out);
        }
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut plain_start = 0usize;

        while pos < bytes.len() {
            let b = bytes[pos];
            // Fast skip: every non-placeholder Mistral special token starts with '[' or '<'.
            if b == b'[' || b == b'<' {
                let tail = &text[pos..];
                let mut matched: Option<(usize, u32)> = None;
                for (sp_str, sp_id) in &self.special_sorted {
                    if tail.starts_with(sp_str.as_str()) {
                        matched = Some((sp_str.len(), *sp_id));
                        break;
                    }
                }
                if let Some((len, sp_id)) = matched {
                    if plain_start < pos {
                        self.encode_ordinary_into(&text[plain_start..pos], &mut out);
                    }
                    out.push(sp_id);
                    pos += len;
                    plain_start = pos;
                    continue;
                }
            }
            pos += 1;
        }
        if plain_start < bytes.len() {
            self.encode_ordinary_into(&text[plain_start..], &mut out);
        }
        Ok(out)
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        let mut start = 0usize;
        while start < text.len() {
            match self.pattern.find_from_pos(text, start) {
                Ok(Some(m)) => {
                    if m.start() > start {
                        self.bpe_encode_bytes(&text.as_bytes()[start..m.start()], out);
                    }
                    let piece = &text.as_bytes()[m.start()..m.end()];
                    if let Some(&rank) = self.encoder.get(piece) {
                        out.push(rank + self.num_special as u32);
                    } else {
                        self.bpe_encode_bytes(piece, out);
                    }
                    start = m.end().max(start + 1);
                }
                _ => {
                    self.bpe_encode_bytes(&text.as_bytes()[start..], out);
                    break;
                }
            }
        }
    }

    fn bpe_encode_bytes(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(rank + self.num_special as u32);
            }
            return;
        }
        // Standard Tiktoken/Tekken greedy lowest-rank pair merge.
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 1 < piece.len() {
                self.encoder.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), u32::MAX));

        while parts.len() > 2 {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for i in 0..parts.len() - 2 {
                if parts[i].1 < min_rank {
                    min_rank = parts[i].1;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge parts[min_idx] and parts[min_idx + 1] by removing boundary at min_idx + 1.
            parts.remove(min_idx + 1);
            // Update rank at min_idx (spanning parts[min_idx].0 .. parts[min_idx + 2].0).
            parts[min_idx].1 = if min_idx + 2 < parts.len() {
                let s = parts[min_idx].0;
                let e = parts[min_idx + 2].0;
                self.encoder.get(&piece[s..e]).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            // Update rank at min_idx - 1 if it exists.
            if min_idx > 0 {
                let s = parts[min_idx - 1].0;
                let e = parts[min_idx + 1].0;
                parts[min_idx - 1].1 = self.encoder.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            }
        }

        let offset = self.num_special as u32;
        for i in 0..parts.len() - 1 {
            let s = parts[i].0;
            let e = parts[i + 1].0;
            if let Some(&rank) = self.encoder.get(&piece[s..e]) {
                out.push(rank + offset);
            } else {
                for &b in &piece[s..e] {
                    if let Some(&rank) = self.encoder.get(&[b][..]) {
                        out.push(rank + offset);
                    }
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        let num_sp = self.num_special as u32;
        for &id in ids {
            if id < num_sp {
                if !skip_special_tokens {
                    if let Some((ref s, _)) = self.id_to_special[id as usize] {
                        bytes.extend_from_slice(s.as_bytes());
                    }
                }
            } else {
                let rank = (id - num_sp) as usize;
                if let Some(tok_bytes) = self.decoder.get(rank) {
                    bytes.extend_from_slice(tok_bytes);
                }
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tekken_real_vocab_roundtrip_and_special_tokens() {
        let path = Path::new(
            "/Volumes/Vault/models/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6/tekken.json",
        );
        if !path.exists() {
            return;
        }
        let tok = TekkenBpe::from_file(path).expect("load real tekken.json");
        assert_eq!(tok.vocab_size(), 262_144);
        assert_eq!(tok.token_to_id("<s>"), Some(1));
        assert_eq!(tok.token_to_id("</s>"), Some(2));
        assert_eq!(tok.token_to_id("[INST]"), Some(3));
        assert_eq!(tok.token_to_id("[/INST]"), Some(4));
        assert_eq!(tok.token_to_id("[THINK]"), Some(34));
        assert_eq!(tok.token_to_id("[/THINK]"), Some(35));
        assert_eq!(tok.token_to_id("[MODEL_SETTINGS]"), Some(36));
        assert_eq!(tok.token_to_id("[/MODEL_SETTINGS]"), Some(37));

        let prompt = "<s>[SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS][INST]What is 2 + 2?[/INST]";
        let ids = tok.encode(prompt, true).expect("encode");
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], 17);
        assert!(ids.contains(&3));
        assert!(ids.contains(&4));
        let decoded_full = tok.decode(&ids, false).expect("decode full");
        assert_eq!(decoded_full, prompt);
        let decoded_plain = tok.decode(&ids, true).expect("decode plain");
        assert_eq!(decoded_plain, "You are concise.{\"reasoning_effort\":\"low\"}What is 2 + 2?");
    }
}
