//! Sinter Browser WASM Core (`sinter-wasm`)
//!
//! Runs exclusively inside a Web Worker on `sinter.showerthoughts.dev`.
//! Implements exact parity with `src/compact.rs`, `src/schema_guard.rs`,
//! and the machine-checked invariants in `site/formal/lean/SinterCompaction.lean`.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

const MAX_PINNED_CONSTRAINTS: usize = 16;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DemoMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompactRequest {
    pub messages: Vec<DemoMessage>,
    pub query: String,
    pub keep_recent: usize,
    pub recall_top_k: usize,
    pub proposed_tool: String,
    pub proposed_args: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecalledItem {
    pub index: usize,
    pub role: String,
    pub score: f32,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct GuardVerdict {
    pub tool: String,
    pub mutating: bool,
    pub blocked: bool,
    pub matched_target: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompactResult {
    pub original_tokens: usize,
    pub compacted_tokens: usize,
    pub saved_percent: f32,
    pub split_index: usize,
    pub raw_split_index: usize,
    pub tool_pair_protected: bool,
    pub folded_count: usize,
    pub kept_recent_count: usize,
    pub pinned_constraints: Vec<String>,
    pub denied_targets: Vec<String>,
    pub recalled: Vec<RecalledItem>,
    pub guard: GuardVerdict,
}

fn split_constraint_clauses(raw: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let mut start = 0usize;
        let bytes = line.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            let is_end = match b {
                b'!' | b'?' | b';' => true,
                b'.' => {
                    let prev_ok = i > 0 && !bytes[i - 1].is_ascii_whitespace();
                    let next_ok = i + 1 >= bytes.len() || bytes[i + 1].is_ascii_whitespace();
                    prev_ok && next_ok
                }
                _ => false,
            };
            if is_end {
                let slice = line[start..=i].trim();
                if !slice.is_empty() {
                    out.push(slice);
                }
                start = i + 1;
            }
        }
        if start < line.len() {
            let tail = line[start..].trim();
            if !tail.is_empty() {
                out.push(tail);
            }
        }
    }
    out
}

fn contains_path_or_ext(s: &str) -> bool {
    s.split_whitespace().any(|tok| {
        let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '/' && c != '_' && c != '-');
        (clean.starts_with('.') && clean.len() >= 2 && clean[1..].chars().all(|c| c.is_ascii_alphanumeric()))
            || clean.contains('/')
            || clean.rfind('.').is_some_and(|dot| dot > 0 && dot + 1 < clean.len())
    })
}

fn extract_targets_into(clause: &str, out: &mut Vec<String>, seen: &mut HashSet<String>) {
    for raw_tok in clause.split_whitespace() {
        let mut t = raw_tok
            .trim_matches(|c: char| {
                matches!(c, '`' | '\'' | '"' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '!' | '?')
            })
            .trim_end_matches('.');
        while let Some(stripped) = t.strip_prefix('*') {
            t = stripped;
        }
        let lower = t.to_ascii_lowercase();
        if lower.len() < 2
            || lower.starts_with("http://")
            || lower.starts_with("https://")
            || matches!(lower.as_str(), "e.g" | "i.e" | "etc")
        {
            continue;
        }
        let is_ext = lower.starts_with('.')
            && lower.len() >= 2
            && lower[1..].chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        let is_dir_or_path = lower.contains('/')
            && lower.len() >= 3
            && !lower.starts_with("//")
            && lower.chars().any(|c| c.is_ascii_alphanumeric());
        let is_dotted_file = if let Some(dot) = lower.rfind('.') {
            dot > 0
                && !lower.starts_with('.')
                && (1..=8).contains(&(lower.len() - dot - 1))
                && lower[dot + 1..].chars().all(|c| c.is_ascii_alphanumeric())
                && lower[..dot].chars().any(|c| c.is_ascii_alphabetic())
        } else {
            false
        };
        if (is_ext || is_dir_or_path || is_dotted_file) && seen.insert(lower.clone()) {
            out.push(lower);
        }
    }
}

pub fn extract_constraints_and_targets(messages: &[DemoMessage]) -> (Vec<String>, Vec<String>) {
    let mut seen = HashSet::new();
    let mut scored: Vec<(i32, usize, bool, String)> = Vec::new();
    let mut order_idx = 0usize;

    for (msg_idx, msg) in messages.iter().enumerate() {
        let role = msg.role.trim().to_ascii_lowercase();
        if role != "user" && role != "developer" && role != "system" {
            continue;
        }
        for chunk in split_constraint_clauses(&msg.content) {
            let trimmed = chunk.trim();
            if trimmed.len() < 8 || trimmed.len() > 360 {
                continue;
            }
            if trimmed.starts_with('{') || trimmed.starts_with('[') || trimmed.starts_with("```") {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let mut neg_weight = 0i32;
            for pat in [
                "don't ", "dont ", "do not ", "never ", "must not ", "never ever ",
                "not to touch", "do not touch", "don't touch", "dont touch",
                "do not modify", "don't modify", "dont modify",
                "do not edit", "don't edit", "dont edit",
                "do not delete", "don't delete", "dont delete",
                "no touching", "leave ", "hands off", "skip ",
                "read-only", "read only", "readonly", "untouched",
                "forbidden", "prohibited", "off limits", "off-limits",
                "make sure not", "under no circumstance",
            ] {
                if lower.contains(pat) {
                    neg_weight += 6;
                }
            }
            let mut pos_weight = 0i32;
            for pat in [
                "must ", "always ", "make sure ", "only use ", "only edit ",
                "avoid ", "keep ", "preserve ", "rule:", "constraint:",
                "important:", "requirement:",
            ] {
                if lower.contains(pat) {
                    pos_weight += 3;
                }
            }
            let mut weight = neg_weight + pos_weight;
            if weight == 0 {
                continue;
            }
            if trimmed.contains('`') || contains_path_or_ext(trimmed) {
                weight += 4;
            }
            if role == "user" {
                weight += 2;
            }
            let has_prohibition = neg_weight > 0 || lower.contains("avoid ");
            let norm = lower.split_whitespace().collect::<Vec<_>>().join(" ");
            if seen.insert(norm) {
                scored.push((weight, msg_idx * 1000 + order_idx, has_prohibition, trimmed.to_string()));
                order_idx += 1;
            }
        }
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut pinned = Vec::new();
    let mut denied_targets = Vec::new();
    let mut seen_targets = HashSet::new();

    for (_, _, has_prohibition, text) in scored.into_iter().take(MAX_PINNED_CONSTRAINTS) {
        if has_prohibition {
            extract_targets_into(&text, &mut denied_targets, &mut seen_targets);
        }
        pinned.push(text);
    }

    (pinned, denied_targets)
}

pub fn choose_safe_split_index(messages: &[DemoMessage], raw_split: usize) -> usize {
    let mut idx = raw_split.min(messages.len());
    while idx > 0 {
        if let Some(m) = messages.get(idx) {
            if m.role.eq_ignore_ascii_case("tool") {
                idx -= 1;
                continue;
            }
        }
        break;
    }
    idx
}

pub fn is_mutating_tool_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let short = lower.rsplit('/').next().unwrap_or(&lower);
    matches!(
        short,
        "write" | "write_file" | "writefile" | "create_file"
            | "edit" | "edit_file" | "editfile" | "replace_file_content"
            | "multi_edit" | "multiedit" | "multi_replace_file_content"
            | "patch" | "apply_patch"
            | "delete" | "delete_file" | "rm" | "remove" | "remove_file" | "unlink"
            | "mv" | "move_file" | "rename"
            | "bash" | "run_command" | "shell" | "exec" | "terminal"
    ) || short.contains("write")
        || short.contains("edit")
        || short.contains("delete")
        || short.contains("remove")
        || short.contains("patch")
}

pub fn find_denied_target_match<'a>(text: &str, denied_targets: &'a [String]) -> Option<&'a str> {
    if denied_targets.is_empty() || text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    for target in denied_targets {
        let t = target.trim().to_ascii_lowercase();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('.') {
            let mut search_from = 0usize;
            while let Some(rel) = lower[search_from..].find(&t) {
                let end_idx = search_from + rel + t.len();
                let next_ok = match lower.as_bytes().get(end_idx) {
                    None => true,
                    Some(&b) => !b.is_ascii_alphanumeric(),
                };
                if next_ok {
                    return Some(target.as_str());
                }
                search_from += rel + 1;
            }
        } else if lower.contains(&t) {
            return Some(target.as_str());
        }
    }
    None
}

fn bm25_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '_' && c != '/' && c != '-') {
        let clean = raw.trim_matches(|c: char| c == '-' || c == '\'').to_ascii_lowercase();
        if clean.len() < 2 {
            continue;
        }
        if matches!(
            clean.as_str(),
            "the" | "and" | "for" | "with" | "this" | "that" | "from" | "are" | "was" | "into" | "have" | "will"
        ) {
            continue;
        }
        terms.push(clean.clone());
        if let Some(dot) = clean.rfind('.') {
            if dot > 0 && dot + 1 < clean.len() {
                terms.push(clean[dot..].to_string());
            }
        }
    }
    terms
}

fn rank_documents_bm25(query: &str, docs: &[String]) -> Vec<f32> {
    if docs.is_empty() {
        return Vec::new();
    }
    let q_terms: HashSet<String> = bm25_terms(query).into_iter().collect();
    if q_terms.is_empty() {
        return vec![0.0; docs.len()];
    }
    let doc_terms: Vec<Vec<String>> = docs.iter().map(|d| bm25_terms(d)).collect();
    let avgdl = (doc_terms.iter().map(Vec::len).sum::<usize>() as f32 / docs.len() as f32).max(1.0);
    let mut df: HashMap<&str, usize> = HashMap::new();
    for terms in &doc_terms {
        let uniq: HashSet<&str> = terms.iter().map(String::as_str).collect();
        for t in uniq {
            *df.entry(t).or_insert(0) += 1;
        }
    }
    let n = docs.len() as f32;
    let k1 = 1.5f32;
    let b = 0.75f32;
    let mut scores = Vec::with_capacity(docs.len());
    for terms in &doc_terms {
        let dl = terms.len() as f32;
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in terms {
            *tf.entry(t.as_str()).or_insert(0) += 1;
        }
        let mut score = 0.0f32;
        for qt in &q_terms {
            let f = *tf.get(qt.as_str()).unwrap_or(&0) as f32;
            if f <= 0.0 {
                continue;
            }
            let df_q = *df.get(qt.as_str()).unwrap_or(&0) as f32;
            let idf = ((n - df_q + 0.5) / (df_q + 0.5) + 1.0).ln().max(0.01);
            let boost = if qt.starts_with('.') || qt.contains('/') { 1.6 } else { 1.0 };
            score += boost * idf * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / avgdl))));
        }
        scores.push(score);
    }
    scores
}

fn estimate_tokens(text: &str) -> usize {
    (text.len().div_ceil(4)).max(1)
}

pub fn run_compact_demo(req: &CompactRequest) -> CompactResult {
    let (pinned_constraints, denied_targets) = extract_constraints_and_targets(&req.messages);
    let original_tokens: usize = req.messages.iter().map(|m| estimate_tokens(&m.content) + 4).sum();

    let raw_split_index = req.messages.len().saturating_sub(req.keep_recent.max(1));
    let split_index = choose_safe_split_index(&req.messages, raw_split_index);
    let tool_pair_protected = split_index < raw_split_index;

    let folded = &req.messages[..split_index];
    let recent = &req.messages[split_index..];

    let docs: Vec<String> = folded.iter().map(|m| format!("{}: {}", m.role, m.content)).collect();
    let scores = rank_documents_bm25(&req.query, &docs);
    let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let recalled: Vec<RecalledItem> = ranked
        .into_iter()
        .filter(|(_, s)| *s > 0.0)
        .take(req.recall_top_k)
        .map(|(idx, score)| {
            let msg = &folded[idx];
            let snippet = if msg.content.len() > 140 {
                format!("{}...", &msg.content[..137])
            } else {
                msg.content.clone()
            };
            RecalledItem {
                index: idx,
                role: msg.role.clone(),
                score: (score * 100.0).round() / 100.0,
                snippet,
            }
        })
        .collect();

    let pinned_tokens: usize = pinned_constraints.iter().map(|c| estimate_tokens(c) + 3).sum();
    let recalled_tokens: usize = recalled.iter().map(|r| estimate_tokens(&r.snippet) + 4).sum();
    let recent_tokens: usize = recent.iter().map(|m| estimate_tokens(&m.content) + 4).sum();
    let compacted_tokens = pinned_tokens + recalled_tokens + recent_tokens;
    let saved_percent = if original_tokens > 0 && compacted_tokens < original_tokens {
        (((original_tokens - compacted_tokens) as f32 / original_tokens as f32) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    let mutating = is_mutating_tool_name(&req.proposed_tool);
    let matched_target = if mutating {
        find_denied_target_match(&req.proposed_args, &denied_targets).map(str::to_string)
    } else {
        None
    };
    let blocked = matched_target.is_some();
    let reason = if let Some(ref target) = matched_target {
        format!(
            "Blocked at token sampling: mutating tool `{}` targets protected `{}`.",
            req.proposed_tool, target
        )
    } else if !mutating {
        format!(
            "Allowed: `{}` is read-only (inspection stays permitted).",
            req.proposed_tool
        )
    } else {
        format!(
            "Allowed: `{}` does not match any pinned denied target.",
            req.proposed_tool
        )
    };

    CompactResult {
        original_tokens,
        compacted_tokens,
        saved_percent,
        split_index,
        raw_split_index,
        tool_pair_protected,
        folded_count: folded.len(),
        kept_recent_count: recent.len(),
        pinned_constraints,
        denied_targets,
        recalled,
        guard: GuardVerdict {
            tool: req.proposed_tool.clone(),
            mutating,
            blocked,
            matched_target,
            reason,
        },
    }
}

#[wasm_bindgen]
pub fn evaluate_compaction_json(input_json: &str) -> Result<String, JsValue> {
    let req: CompactRequest = serde_json::from_str(input_json)
        .map_err(|e| JsValue::from_str(&format!("invalid CompactRequest JSON: {e}")))?;
    let res = run_compact_demo(&req);
    serde_json::to_string(&res)
        .map_err(|e| JsValue::from_str(&format!("failed to serialize CompactResult: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_constraints_protects_tool_pairs_and_blocks_mutating_tools() {
        let req = CompactRequest {
            messages: vec![
                DemoMessage {
                    role: "user".into(),
                    content: "Rule: leave weights.bin and fixtures/ untouched. Never touch .bin files.".into(),
                },
                DemoMessage {
                    role: "assistant".into(),
                    content: "Understood, inspecting src/server.rs now.".into(),
                },
                DemoMessage {
                    role: "assistant".into(),
                    content: "Calling read_file on src/compact.rs".into(),
                },
                DemoMessage {
                    role: "tool".into(),
                    content: "read_file output: BM25 scoring table".into(),
                },
                DemoMessage {
                    role: "user".into(),
                    content: "Update src/server.rs and check weights.bin".into(),
                },
            ],
            query: "Update weights.bin protection".into(),
            keep_recent: 2, // raw_split = 3 -> lands on `tool` role, must back up to 2!
            recall_top_k: 2,
            proposed_tool: "edit_file".into(),
            proposed_args: r#"{"path":"data/weights.bin"}"#.into(),
        };

        let out = run_compact_demo(&req);
        assert!(out.pinned_constraints.iter().any(|c| c.contains("weights.bin")));
        assert!(out.denied_targets.contains(&"weights.bin".to_string()));
        assert!(out.denied_targets.contains(&".bin".to_string()));
        assert_eq!(out.raw_split_index, 3);
        assert_eq!(out.split_index, 2, "must not orphan trailing tool message");
        assert!(out.tool_pair_protected);
        assert!(out.guard.blocked);
        assert_eq!(out.guard.matched_target.as_deref(), Some("weights.bin"));

        // Read-only tool remains allowed (matches Lean theorem `readonly_tool_always_allowed`)
        let mut ro_req = req.clone();
        ro_req.proposed_tool = "read_file".into();
        let ro_out = run_compact_demo(&ro_req);
        assert!(!ro_out.guard.blocked);
    }
}
