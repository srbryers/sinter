//! Stateless Ranked Recall Compaction and zero-decode `yes`/`no` relevance scoring
//! for Sinter (`POST /v1/score`, `POST /v1/compact`, and opt-in `--ranked-compaction`).
//!
//! Design boundary:
//! - Operates strictly on the prompt payload handed to Sinter (plus optional
//!   request-local prefix cache hits on the KV engine). No durable user databases,
//!   permissions, or cross-session agent state live here.
//! - Stage 1 (CPU, sub-millisecond): extracts and pins negative/invariant user rules
//!   (e.g. `"don't touch .bin"`) verbatim, folds older turns at coarse cache-friendly
//!   boundaries while keeping tool-call pairs intact, and ranks older slices using
//!   pure-Rust BM25 + identifier/path matching.
//! - Stage 2 (optional GPU judge): runs a single shared-prefix prefill pass per candidate
//!   on the loaded LLM, reading `logit("yes") - logit("no")` with zero generated tokens.

use std::collections::{BTreeSet, HashMap, HashSet};

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::tokenizer::{apply_chat_template, ChatFormat, ChatMessage, ChatTemplateOptions, QwenTokenizer};

/// Default relevance instruction used for binary `yes`/`no` GPU scoring.
pub const DEFAULT_SCORE_QUESTION: &str =
    "Does this Document contain context, facts, or rules/prohibitions relevant to handling or constraining the Request?";

const DEFAULT_KEEP_RECENT: usize = 8;
const DEFAULT_RECALL_TOP_K: usize = 6;
const DEFAULT_FOLD_STRIDE: usize = 8;
const MAX_SCORE_DOC_CHARS: usize = 12_000;
const MAX_PINNED_CONSTRAINTS: usize = 16;

/// Runtime configuration for opt-in transparent `--ranked-compaction`.
#[derive(Debug, Clone)]
pub struct RankedCompactionConfig {
    pub enabled: bool,
    pub use_gpu_judge: bool,
    pub compact_at_tokens: Option<usize>,
    pub keep_recent_messages: usize,
    pub recall_top_k: usize,
}

impl Default for RankedCompactionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            use_gpu_judge: false,
            compact_at_tokens: None,
            keep_recent_messages: DEFAULT_KEEP_RECENT,
            recall_top_k: DEFAULT_RECALL_TOP_K,
        }
    }
}

impl RankedCompactionConfig {
    /// Target token trigger threshold given engine `max_seq`.
    pub fn trigger_tokens(&self, max_seq: usize) -> usize {
        let safe_ceil = max_seq.saturating_sub(256).max(512.min(max_seq));
        match self.compact_at_tokens {
            Some(t) => t.clamp(256.min(max_seq), safe_ceil),
            None => ((max_seq * 85) / 100).clamp(256.min(max_seq), safe_ceil),
        }
    }

    /// Target compacted budget (leaving headroom for recent output tokens).
    pub fn target_tokens(&self, max_seq: usize) -> usize {
        let trig = self.trigger_tokens(max_seq);
        ((trig * 80) / 100).max(256.min(trig))
    }
}

/// Token IDs representing `"yes"` and `"no"` surface variants for next-token classification.
#[derive(Debug, Clone)]
pub struct YesNoTokenIds {
    pub yes_ids: Vec<u32>,
    pub no_ids: Vec<u32>,
}

impl YesNoTokenIds {
    pub fn from_tokenizer(tok: &QwenTokenizer) -> Result<Self, String> {
        let mut yes_ids = Vec::new();
        let mut no_ids = Vec::new();
        for s in ["yes", "Yes", "YES", " yes", " Yes", " YES"] {
            if let Ok(ids) = tok.encode_no_special(s) {
                if ids.len() == 1 && !yes_ids.contains(&ids[0]) {
                    yes_ids.push(ids[0]);
                }
            }
        }
        for s in ["no", "No", "NO", " no", " No", " NO"] {
            if let Ok(ids) = tok.encode_no_special(s) {
                if ids.len() == 1 && !no_ids.contains(&ids[0]) {
                    no_ids.push(ids[0]);
                }
            }
        }
        if yes_ids.is_empty() || no_ids.is_empty() {
            return Err("tokenizer lacks single-token yes/no entries for /v1/score".to_string());
        }
        Ok(Self { yes_ids, no_ids })
    }
}

/// Compute calibrated `P(yes | yes or no)` in `[0.0, 1.0]` from next-token logits.
pub fn score_yes_no_logits(logits: &[f32], yes_ids: &[u32], no_ids: &[u32]) -> f32 {
    fn logsumexp(logits: &[f32], ids: &[u32]) -> f64 {
        let mut max_v = f64::NEG_INFINITY;
        for &id in ids {
            if let Some(&v) = logits.get(id as usize) {
                if v.is_finite() {
                    max_v = max_v.max(v as f64);
                }
            }
        }
        if !max_v.is_finite() {
            return f64::NEG_INFINITY;
        }
        let mut sum = 0.0f64;
        for &id in ids {
            if let Some(&v) = logits.get(id as usize) {
                if v.is_finite() {
                    sum += ((v as f64) - max_v).exp();
                }
            }
        }
        max_v + sum.max(1e-12).ln()
    }

    let l_yes = logsumexp(logits, yes_ids);
    let l_no = logsumexp(logits, no_ids);
    if !l_yes.is_finite() && !l_no.is_finite() {
        return 0.5;
    }
    if !l_yes.is_finite() {
        return 0.0;
    }
    if !l_no.is_finite() {
        return 1.0;
    }
    let diff = (l_yes - l_no).clamp(-40.0, 40.0);
    (1.0 / (1.0 + (-diff).exp())) as f32
}

/// Tokenized scoring item sharing a common `(system + question + query)` token prefix.
#[derive(Debug, Clone)]
pub struct ScoreTokenCandidate {
    pub suffix_tokens: Vec<u32>,
}

/// Pre-tokenized batch for GPU single-pass relevance scoring.
#[derive(Debug, Clone)]
pub struct ScoreTokenBatch {
    pub shared_prefix: Vec<u32>,
    pub candidates: Vec<ScoreTokenCandidate>,
    pub total_prompt_tokens: usize,
}

/// HTTP payload item when callers pass structured `{id, text}` documents (matches Taura `JudgeItem`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ScoreDocumentInput {
    Text(String),
    Item {
        #[serde(default, alias = "item_id")]
        id: Option<String>,
        text: String,
    },
}

impl ScoreDocumentInput {
    pub fn into_pair(self, idx: usize) -> (String, String) {
        match self {
            ScoreDocumentInput::Text(t) => (idx.to_string(), t),
            ScoreDocumentInput::Item { id, text } => {
                (id.unwrap_or_else(|| idx.to_string()), text)
            }
        }
    }
}

/// Request body for `POST /v1/score`.
#[derive(Debug, Clone, Deserialize)]
pub struct ScoreHttpRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(alias = "request")]
    pub query: String,
    #[serde(default)]
    pub question: Option<String>,
    #[serde(default, alias = "items")]
    pub documents: Vec<ScoreDocumentInput>,
    #[serde(default)]
    pub top_n: Option<usize>,
}

/// Per-document score entry returned by `POST /v1/score`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreResultItem {
    pub index: usize,
    pub id: String,
    pub relevance_score: f32,
}

/// Response body for `POST /v1/score`.
#[derive(Debug, Clone, Serialize)]
pub struct ScoreHttpResponse {
    pub model: String,
    pub results: Vec<ScoreResultItem>,
    pub usage: ScoreUsageStats,
}

/// Usage metadata for `POST /v1/score`.
#[derive(Debug, Clone, Serialize)]
pub struct ScoreUsageStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub documents_scored: usize,
}

/// Internal job sent to either the Metal or CUDA GPU worker for zero-decode scoring.
pub struct ScoreJob {
    pub shared_prefix: Vec<u32>,
    pub candidates: Vec<ScoreTokenCandidate>,
    pub reply_tx: tokio::sync::oneshot::Sender<Result<(Vec<f32>, usize), String>>,
}

/// Request body for `POST /v1/compact`.
#[derive(Debug, Clone, Deserialize)]
pub struct CompactHttpRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub target_tokens: Option<usize>,
    #[serde(default)]
    pub keep_recent: Option<usize>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub use_judge: Option<bool>,
}

/// Statistics returned by `POST /v1/compact`.
#[derive(Debug, Clone, Serialize)]
pub struct CompactStats {
    pub original_tokens: usize,
    pub compacted_tokens: usize,
    pub folded_messages: usize,
    pub kept_recent_messages: usize,
    pub pinned_count: usize,
    pub recalled_count: usize,
    pub used_gpu_judge: bool,
}

/// Response body for `POST /v1/compact`.
#[derive(Debug, Clone, Serialize)]
pub struct CompactHttpResponse {
    pub model: String,
    pub compacted: bool,
    pub messages: Vec<ChatMessage>,
    pub pinned_constraints: Vec<String>,
    pub recalled_indices: Vec<usize>,
    pub stats: CompactStats,
}

/// Candidate split produced by Stage 1 so an optional GPU Stage 2 judge can rescore it.
#[derive(Debug, Clone)]
pub struct CompactionPlan {
    pub original_tokens: usize,
    pub target_tokens: usize,
    pub system_msgs: Vec<ChatMessage>,
    pub folded_indices: Vec<usize>,
    pub folded_docs: Vec<String>,
    pub bm25_scores: Vec<f32>,
    pub recent_msgs: Vec<ChatMessage>,
    pub pinned_constraints: Vec<String>,
    pub query: String,
    pub top_k: usize,
}

/// Final assembled compaction outcome.
#[derive(Debug, Clone)]
pub struct CompactionOutcome {
    pub compacted: bool,
    pub messages: Vec<ChatMessage>,
    pub pinned_constraints: Vec<String>,
    pub recalled_indices: Vec<usize>,
    pub stats: CompactStats,
}

/// Build tokenized prefix + per-document suffixes so Stage 2 shares KV state across all items.
pub fn build_score_token_batch(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    query: &str,
    question: Option<&str>,
    documents: Vec<(String, String)>,
) -> Result<ScoreTokenBatch, String> {
    if documents.is_empty() {
        return Err("documents must not be empty".to_string());
    }
    let q = question
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_SCORE_QUESTION);
    let tpl_opts = ChatTemplateOptions {
        enable_thinking: false,
        preserve_thinking: false,
        add_generation_prompt: true,
        continue_final_message: false,
    };
    let sys_msg = ChatMessage {
        role: "system".to_string(),
        content: Some(Value::String(
            "Decide whether the Document contains context, facts, or rules/prohibitions useful or relevant to answering or obeying the Request. Answer with one token: yes or no.".to_string(),
        )),
        reasoning_content: None,
        tool_calls: None,
        cache_control: None,
    };
    let clean_query = clip_chars(query.trim(), 2000);
    let sentinel = "__SINTER_SCORE_DOC_SENTINEL__";
    let user_prefix_msg = ChatMessage {
        role: "user".to_string(),
        content: Some(Value::String(format!(
            "Request:\n{clean_query}\n\nDocument:\n{sentinel}\n\nQuestion: {q} (yes or no):"
        ))),
        reasoning_content: None,
        tool_calls: None,
        cache_control: None,
    };
    let probe = apply_chat_template(chat_format, &[sys_msg.clone(), user_prefix_msg], None, &tpl_opts)?;
    let (prefix_str, suffix_str) = probe
        .split_once(sentinel)
        .ok_or_else(|| "chat template omitted score prompt body".to_string())?;

    let encode_fn = |s: &str| {
        if chat_format == ChatFormat::Llama3 {
            tok.encode_no_special(s)
        } else {
            tok.encode(s)
        }
    };

    let shared_prefix = encode_fn(prefix_str)?;
    let suffix_end_tokens = tok.encode_no_special(suffix_str)?;
    let mut candidates = Vec::with_capacity(documents.len());
    let mut total_prompt_tokens = 0usize;

    for (_id, doc) in documents {
        let clipped_doc = clip_chars(doc.trim(), MAX_SCORE_DOC_CHARS);
        let mut suf = tok.encode_no_special(&clipped_doc)?;
        suf.extend_from_slice(&suffix_end_tokens);
        if suf.is_empty() {
            suf = tok.encode_no_special(" ")?;
        }
        total_prompt_tokens += shared_prefix.len() + suf.len();
        candidates.push(ScoreTokenCandidate {
            suffix_tokens: suf,
        });
    }

    Ok(ScoreTokenBatch {
        shared_prefix,
        candidates,
        total_prompt_tokens,
    })
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    let mut it = s.chars();
    let clipped: String = it.by_ref().take(max_chars).collect();
    if it.next().is_some() {
        format!("{clipped}...")
    } else {
        clipped
    }
}

/// Render plain text for indexing/constraint extraction while skipping vision base64 URIs.
pub fn render_message_text(msg: &ChatMessage) -> String {
    let mut out = String::new();
    match &msg.content {
        Some(Value::String(s)) => out.push_str(s),
        Some(Value::Array(items)) => {
            for item in items {
                let t = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(t, "image_url" | "image" | "input_image") {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str("[image]");
                } else if let Some(txt) = item.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(txt);
                } else if let Some(s) = item.as_str() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(s);
                }
            }
        }
        Some(other) if !other.is_null() => out.push_str(&other.to_string()),
        _ => {}
    }
    if let Some(calls) = &msg.tool_calls {
        for call in calls {
            if let Some(f) = call.get("function") {
                let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = f
                    .get("arguments")
                    .map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))
                    .unwrap_or_default();
                if !name.is_empty() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&format!("tool:{name} {args}"));
                }
            }
        }
    }
    out
}

fn split_constraint_clauses(raw: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let is_break = if b == b'\n' || b == b';' {
            true
        } else if b == b'.' {
            // Break only at real sentence endings (never inside `.bin`, `Cargo.toml`, `v0.32.0`).
            i + 1 >= bytes.len() || bytes[i + 1].is_ascii_whitespace()
        } else {
            false
        };
        if is_break {
            out.push(&raw[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    if start < raw.len() {
        out.push(&raw[start..]);
    }
    out
}

/// Extract verbatim imperative/negative constraint sentences from messages before compaction.
pub fn extract_pinned_constraints(messages: &[ChatMessage]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut scored: Vec<(i32, usize, String)> = Vec::new();
    let mut order_idx = 0usize;

    for (msg_idx, msg) in messages.iter().enumerate() {
        let role = msg.role.trim().to_ascii_lowercase();
        // Prioritize user/developer/system instructions; skip noisy tool outputs unless explicit rule text.
        if role != "user" && role != "developer" && role != "system" {
            continue;
        }
        let raw = render_message_text(msg);
        for chunk in split_constraint_clauses(&raw) {
            let trimmed = chunk.trim();
            if trimmed.len() < 8 || trimmed.len() > 360 {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            // Skip code fences or JSON payloads
            if trimmed.starts_with('{') || trimmed.starts_with('[') || trimmed.starts_with("```") {
                continue;
            }
            let mut weight = 0i32;
            for pat in [
                "don't ", "dont ", "do not ", "never ", "must not ", "never ever ",
                "not to touch", "do not touch", "don't touch", "forbidden",
                "off limits", "off-limits", "make sure not", "under no circumstance",
            ] {
                if lower.contains(pat) {
                    weight += 6;
                }
            }
            for pat in [
                "must ", "always ", "make sure ", "only use ", "only edit ", "avoid ",
                "keep ", "preserve ", "rule:", "constraint:", "important:", "requirement:",
            ] {
                if lower.contains(pat) {
                    weight += 3;
                }
            }
            if weight == 0 {
                continue;
            }
            if trimmed.contains('`') || contains_path_or_ext(trimmed) {
                weight += 4;
            }
            if role == "user" {
                weight += 2;
            }
            // Prefer earlier foundational constraints subtly on ties
            let norm = lower.split_whitespace().collect::<Vec<_>>().join(" ");
            if seen.insert(norm) {
                scored.push((weight, msg_idx * 1000 + order_idx, trimmed.to_string()));
                order_idx += 1;
            }
        }
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(MAX_PINNED_CONSTRAINTS)
        .map(|(_, _, s)| s)
        .collect()
}

fn contains_path_or_ext(s: &str) -> bool {
    for tok in s.split_whitespace() {
        let t = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '_' && c != '-' && c != '/');
        if t.contains('/') && t.len() >= 3 {
            return true;
        }
        if let Some(dot) = t.rfind('.') {
            let ext = &t[dot + 1..];
            if (1..=6).contains(&ext.len()) && ext.chars().all(|c| c.is_ascii_alphanumeric()) {
                return true;
            }
        }
    }
    false
}

/// Tokenize text into normalized words plus exact path/identifier/extension terms for BM25.
fn bm25_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for raw in text.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '{' | '}' | '[' | ']' | '"' | '\'' | '<' | '>')) {
        let cleaned = raw.trim_matches(|c: char| matches!(c, ':' | '`' | '!' | '?'));
        if cleaned.len() < 2 {
            continue;
        }
        let lower = cleaned.to_ascii_lowercase();
        if is_stopword(&lower) {
            continue;
        }
        terms.push(lower.clone());

        // Boost exact `.ext` matches (e.g. `.bin`, `.rs`) and path/snake subtokens.
        if let Some(dot) = lower.rfind('.') {
            let ext = &lower[dot..];
            if ext.len() >= 2 && ext.len() <= 7 && ext[1..].chars().all(|c| c.is_ascii_alphanumeric()) {
                terms.push(ext.to_string());
            }
        }
        if lower.contains(['_', '/', '-', '.']) {
            for sub in lower.split(['_', '/', '-', '.']) {
                if sub.len() >= 2 && !is_stopword(sub) {
                    terms.push(sub.to_string());
                }
            }
        }
    }
    terms
}

fn is_stopword(s: &str) -> bool {
    matches!(
        s,
        "the" | "and" | "for" | "that" | "this" | "with" | "from" | "are" | "was" | "were"
            | "you" | "your" | "can" | "not" | "but" | "have" | "has" | "had" | "will"
            | "would" | "could" | "should" | "into" | "onto" | "about" | "just" | "then"
            | "than" | "what" | "when" | "where" | "which" | "while" | "there" | "their"
    )
}

/// Rank candidate documents against `query` using Okapi BM25 + identifier overlap.
pub fn rank_documents_bm25(query: &str, docs: &[String]) -> Vec<f32> {
    if docs.is_empty() {
        return Vec::new();
    }
    let q_terms = bm25_terms(query);
    if q_terms.is_empty() {
        return vec![0.0; docs.len()];
    }
    let q_unique: BTreeSet<String> = q_terms.into_iter().collect();

    let mut doc_tf: Vec<HashMap<String, usize>> = Vec::with_capacity(docs.len());
    let mut doc_lens: Vec<usize> = Vec::with_capacity(docs.len());
    let mut df: HashMap<String, usize> = HashMap::new();

    for doc in docs {
        let terms = bm25_terms(doc);
        doc_lens.push(terms.len().max(1));
        let mut tf: HashMap<String, usize> = HashMap::new();
        for t in terms {
            *tf.entry(t).or_insert(0) += 1;
        }
        for qt in &q_unique {
            if tf.contains_key(qt) {
                *df.entry(qt.clone()).or_insert(0) += 1;
            }
        }
        doc_tf.push(tf);
    }

    let n_docs = docs.len() as f64;
    let avg_dl = (doc_lens.iter().sum::<usize>() as f64 / n_docs).max(1.0);
    let k1 = 1.2f64;
    let b = 0.75f64;

    doc_tf
        .iter()
        .enumerate()
        .map(|(i, tf)| {
            let dl = doc_lens[i] as f64;
            let mut score = 0.0f64;
            for qt in &q_unique {
                let Some(&f) = tf.get(qt) else {
                    continue;
                };
                let n_qi = *df.get(qt).unwrap_or(&0) as f64;
                let idf = ((n_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0).ln().max(0.1);
                let ff = f as f64;
                let num = ff * (k1 + 1.0);
                let den = ff + k1 * (1.0 - b + b * (dl / avg_dl));
                let term_weight = if qt.starts_with('.') || qt.len() >= 6 {
                    1.35
                } else {
                    1.0
                };
                score += idf * (num / den) * term_weight;
            }
            score as f32
        })
        .collect()
}

/// Find the safe message split index dividing `(older folded turns)` from `(recent verbatim turns)`
/// without tearing an `assistant(tool_calls)` away from its `tool` response(s), and quantized
/// to coarse `DEFAULT_FOLD_STRIDE` boundaries so the prefix stays KV-cache-stable across turns.
fn choose_safe_split_index(
    messages: &[ChatMessage],
    sys_end: usize,
    keep_recent: usize,
) -> usize {
    let total = messages.len();
    if total <= sys_end + keep_recent.max(1) {
        return sys_end;
    }
    let raw_split = total - keep_recent.max(1);
    let folded_span = raw_split.saturating_sub(sys_end);
    // Coarse stride stabilizes the prefix for DEFAULT_FOLD_STRIDE consecutive turns.
    let aligned_span = (folded_span / DEFAULT_FOLD_STRIDE) * DEFAULT_FOLD_STRIDE;
    let mut split = if aligned_span >= 2 {
        sys_end + aligned_span
    } else {
        raw_split
    };

    // Never leave dangling `role == "tool"` messages at the start of `recent`.
    while split > sys_end
        && messages[split].role.trim().eq_ignore_ascii_case("tool")
    {
        split -= 1;
    }
    // If the last message before `split` was an assistant tool call whose outputs cross `split`, move back.
    if split > sys_end
        && messages[split - 1].tool_calls.as_ref().is_some_and(|c| !c.is_empty())
        && messages.get(split).is_some_and(|m| m.role.trim().eq_ignore_ascii_case("tool"))
    {
        split -= 1;
    }
    split
}

fn estimate_prompt_tokens(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
) -> usize {
    let tpl_opts = ChatTemplateOptions {
        enable_thinking: false,
        preserve_thinking: false,
        add_generation_prompt: true,
        continue_final_message: false,
    };
    if let Ok(rendered) = apply_chat_template(chat_format, messages, tools, &tpl_opts) {
        let ids = if chat_format == ChatFormat::Llama3 {
            tok.encode_no_special(&rendered)
        } else {
            tok.encode(&rendered)
        };
        if let Ok(t) = ids {
            return t.len();
        }
    }
    let bytes: usize = messages
        .iter()
        .map(|m| render_message_text(m).len() + 24)
        .sum();
    bytes.div_ceil(4)
}

/// Build a Stage-1 compaction plan (computing tokens, coarse fold split, pinned rules, and BM25 scores).
pub fn prepare_compaction_plan(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    query_override: Option<&str>,
    target_tokens: usize,
    keep_recent: usize,
    top_k: usize,
) -> Option<CompactionPlan> {
    let original_tokens = estimate_prompt_tokens(chat_format, tok, messages, tools);
    if original_tokens <= target_tokens {
        return None;
    }

    let sys_end = messages
        .iter()
        .take_while(|m| matches!(m.role.trim().to_ascii_lowercase().as_str(), "system" | "developer"))
        .count();

    let mut eff_keep = keep_recent.max(2).min(messages.len().saturating_sub(sys_end));
    let mut split_idx = choose_safe_split_index(messages, sys_end, eff_keep);
    if split_idx <= sys_end && messages.len() > sys_end + 2 {
        eff_keep = (messages.len() - sys_end) / 2;
        split_idx = choose_safe_split_index(messages, sys_end, eff_keep.max(2));
    }
    if split_idx <= sys_end {
        return None;
    }

    let system_msgs = messages[..sys_end].to_vec();
    let older = &messages[sys_end..split_idx];
    let recent_msgs = messages[split_idx..].to_vec();

    let query = query_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            recent_msgs
                .iter()
                .rev()
                .take(3)
                .map(render_message_text)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n")
        });

    let pinned_constraints = extract_pinned_constraints(&messages[..split_idx]);
    let folded_indices: Vec<usize> = (sys_end..split_idx).collect();
    let folded_docs: Vec<String> = older
        .iter()
        .enumerate()
        .map(|(k, m)| {
            let abs_idx = sys_end + k;
            let body = clip_chars(&render_message_text(m), 1800);
            format!("[turn {abs_idx} | {}]\n{body}", m.role)
        })
        .collect();
    let bm25_scores = rank_documents_bm25(&query, &folded_docs);

    Some(CompactionPlan {
        original_tokens,
        target_tokens,
        system_msgs,
        folded_indices,
        folded_docs,
        bm25_scores,
        recent_msgs,
        pinned_constraints,
        query,
        top_k: top_k.max(1),
    })
}

/// Complete compaction using either Stage 1 BM25 scores or optional Stage 2 GPU judge scores.
pub fn finalize_compaction_plan(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    tools: Option<&[Value]>,
    plan: CompactionPlan,
    gpu_scores: Option<&[f32]>,
) -> CompactionOutcome {
    let used_gpu_judge = gpu_scores.is_some();
    let mut ranked: Vec<(usize, f32)> = (0..plan.folded_indices.len())
        .map(|i| {
            let bm25 = plan.bm25_scores[i];
            let s = match gpu_scores.and_then(|g| g.get(i)) {
                Some(&p) => p * 10.0 + bm25.min(5.0) * 0.15,
                None => bm25,
            };
            (i, s)
        })
        .collect();
    // Sort best score first; tie-break by newest turn index.
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.0.cmp(&a.0))
    });

    // Build message layout:
    //   [system_msgs (cache_control breakpoint on idx 0)]
    //   [pinned_constraints (verbatim rules)]
    //   [recent_msgs[..last] (cache_control breakpoint on last-1)]
    //   [recalled_slices (dynamic tail BEFORE final active turn)]
    //   [recent_msgs[last] (current user/tool prompt)]
    let mut chosen_slots: Vec<usize> = ranked
        .into_iter()
        .filter(|(_, s)| *s > 0.05)
        .take(plan.top_k)
        .map(|(i, _)| i)
        .collect();
    // Present selected recalled excerpts in chronological turn order for natural reading.
    chosen_slots.sort_unstable();

    let mut out_msgs = Vec::new();
    for (idx, mut m) in plan.system_msgs.into_iter().enumerate() {
        if idx == 0 {
            m.cache_control = Some(json!({"type": "ephemeral"}));
        }
        out_msgs.push(m);
    }

    if !plan.pinned_constraints.is_empty() {
        let mut text = String::from(
            "[PINNED CONSTRAINTS - VERBATIM EARLIER INSTRUCTIONS (MUST OBEY)]\n",
        );
        for c in &plan.pinned_constraints {
            text.push_str("- ");
            text.push_str(c);
            text.push('\n');
        }
        out_msgs.push(ChatMessage {
            role: "system".to_string(),
            content: Some(Value::String(text)),
            reasoning_content: None,
            tool_calls: None,
            cache_control: Some(json!({"type": "ephemeral"})),
        });
    }

    let mut recent = plan.recent_msgs;
    // Shrink recent prefix if recent messages alone still exceed `target_tokens`.
    while recent.len() > 2
        && estimate_prompt_tokens(chat_format, tok, &recent, tools) > (plan.target_tokens * 85) / 100
    {
        recent.remove(0);
        while recent.len() > 2 && recent[0].role.trim().eq_ignore_ascii_case("tool") {
            recent.remove(0);
        }
    }

    // Find the tail split where dynamic `[RANKED RECALL]` should be injected without splitting
    // trailing `assistant(tool_calls)` -> `tool` pairs.
    let mut tail_split = recent.len().saturating_sub(1);
    while tail_split > 0 && recent[tail_split].role.trim().eq_ignore_ascii_case("tool") {
        tail_split -= 1;
    }
    if tail_split > 0
        && recent[tail_split - 1]
            .tool_calls
            .as_ref()
            .is_some_and(|c| !c.is_empty())
        && recent
            .get(tail_split)
            .is_some_and(|m| m.role.trim().eq_ignore_ascii_case("tool"))
    {
        tail_split -= 1;
    }

    let trailing_msgs: Vec<ChatMessage> = recent.split_off(tail_split);

    if !recent.is_empty() {
        let stable_end = recent.len() - 1;
        for (i, mut m) in recent.into_iter().enumerate() {
            if i == stable_end {
                m.cache_control = Some(json!({"type": "ephemeral"}));
            }
            out_msgs.push(m);
        }
    } else if let Some(last) = out_msgs.last_mut() {
        last.cache_control = Some(json!({"type": "ephemeral"}));
    }

    let mut recalled_indices = Vec::new();
    let mut recall_blocks = Vec::new();
    for slot in &chosen_slots {
        recalled_indices.push(plan.folded_indices[*slot]);
        recall_blocks.push(plan.folded_docs[*slot].clone());
    }

    // Add recalled slices AFTER the cache_control breakpoint so per-turn recall never busts KV cache.
    while !recall_blocks.is_empty() {
        let joined = format!(
            "[RANKED RECALL - RELEVANT EARLIER TURNS]\n{}",
            recall_blocks.join("\n---\n")
        );
        let mut trial = out_msgs.clone();
        trial.push(ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String(joined)),
            reasoning_content: None,
            tool_calls: None,
            cache_control: None,
        });
        trial.extend(trailing_msgs.iter().cloned());
        if estimate_prompt_tokens(chat_format, tok, &trial, tools) <= plan.target_tokens
            || recall_blocks.len() == 1
        {
            out_msgs = trial;
            break;
        }
        recall_blocks.pop();
        recalled_indices.pop();
    }
    if recall_blocks.is_empty() {
        out_msgs.extend(trailing_msgs);
    }

    let compacted_tokens = estimate_prompt_tokens(chat_format, tok, &out_msgs, tools);
    let stats = CompactStats {
        original_tokens: plan.original_tokens,
        compacted_tokens,
        folded_messages: plan.folded_indices.len(),
        kept_recent_messages: out_msgs
            .iter()
            .filter(|m| m.role != "system")
            .count(),
        pinned_count: plan.pinned_constraints.len(),
        recalled_count: recalled_indices.len(),
        used_gpu_judge,
    };

    CompactionOutcome {
        compacted: compacted_tokens < plan.original_tokens,
        messages: out_msgs,
        pinned_constraints: plan.pinned_constraints,
        recalled_indices,
        stats,
    }
}

/// One-shot Stage 1 compaction helper (no GPU judge).
pub fn compact_messages_stage1(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    query_override: Option<&str>,
    target_tokens: usize,
    keep_recent: usize,
    top_k: usize,
) -> CompactionOutcome {
    let Some(plan) = prepare_compaction_plan(
        chat_format,
        tok,
        messages,
        tools,
        query_override,
        target_tokens,
        keep_recent,
        top_k,
    ) else {
        let orig = estimate_prompt_tokens(chat_format, tok, messages, tools);
        return CompactionOutcome {
            compacted: false,
            messages: messages.to_vec(),
            pinned_constraints: Vec::new(),
            recalled_indices: Vec::new(),
            stats: CompactStats {
                original_tokens: orig,
                compacted_tokens: orig,
                folded_messages: 0,
                kept_recent_messages: messages.len(),
                pinned_count: 0,
                recalled_count: 0,
                used_gpu_judge: false,
            },
        };
    };
    finalize_compaction_plan(chat_format, tok, tools, plan, None)
}

/// Shared async helper executing `POST /v1/score` against either the Metal or CUDA GPU worker.
pub async fn execute_score_http<F>(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    default_model_id: &str,
    req: ScoreHttpRequest,
    send_score: F,
) -> (StatusCode, Value)
where
    F: FnOnce(ScoreJob) -> Result<(), String>,
{
    let model = req.model.unwrap_or_else(|| default_model_id.to_string());
    let docs: Vec<(String, String)> = req
        .documents
        .into_iter()
        .enumerate()
        .map(|(i, d)| d.into_pair(i))
        .collect();
    let n_docs = docs.len();
    match run_score_with_sender(
        chat_format,
        tok,
        &req.query,
        req.question.as_deref(),
        docs,
        send_score,
    )
    .await
    {
        Ok((mut results, prompt_tokens, cached_tokens)) => {
            results.sort_by(|a, b| {
                b.relevance_score
                    .partial_cmp(&a.relevance_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if let Some(top_n) = req.top_n {
                results.truncate(top_n);
            }
            (
                StatusCode::OK,
                serde_json::to_value(ScoreHttpResponse {
                    model,
                    results,
                    usage: ScoreUsageStats {
                        prompt_tokens,
                        cached_tokens,
                        documents_scored: n_docs,
                    },
                })
                .unwrap_or_else(|e| json!({"error": {"message": e.to_string()}})),
            )
        }
        Err((status, msg)) => (status, json!({"error": {"message": msg}})),
    }
}

async fn run_score_with_sender<F>(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    query: &str,
    question: Option<&str>,
    documents: Vec<(String, String)>,
    send_score: F,
) -> Result<(Vec<ScoreResultItem>, usize, usize), (StatusCode, String)>
where
    F: FnOnce(ScoreJob) -> Result<(), String>,
{
    let doc_meta: Vec<String> = documents.iter().map(|(id, _)| id.clone()).collect();
    let batch = build_score_token_batch(chat_format, tok, query, question, documents)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let prompt_tokens = batch.total_prompt_tokens;
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    send_score(ScoreJob {
        shared_prefix: batch.shared_prefix,
        candidates: batch.candidates,
        reply_tx,
    })
    .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))?;
    let (scores, cached_tokens) = reply_rx
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Score worker dropped reply".to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let results = doc_meta
        .into_iter()
        .zip(scores)
        .enumerate()
        .map(|(index, (id, relevance_score))| ScoreResultItem {
            index,
            id,
            relevance_score,
        })
        .collect();
    Ok((results, prompt_tokens, cached_tokens))
}

#[allow(clippy::too_many_arguments)]
async fn run_compact_with_sender<F>(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    query: Option<&str>,
    target_tokens: usize,
    keep_recent: usize,
    top_k: usize,
    use_judge: bool,
    send_score: F,
) -> Result<CompactionOutcome, (StatusCode, String)>
where
    F: FnOnce(ScoreJob) -> Result<(), String>,
{
    if !use_judge {
        return Ok(compact_messages_stage1(
            chat_format,
            tok,
            messages,
            tools,
            query,
            target_tokens,
            keep_recent,
            top_k,
        ));
    }
    let Some(plan) = prepare_compaction_plan(
        chat_format,
        tok,
        messages,
        tools,
        query,
        target_tokens,
        keep_recent,
        top_k,
    ) else {
        return Ok(compact_messages_stage1(
            chat_format,
            tok,
            messages,
            tools,
            query,
            target_tokens,
            keep_recent,
            top_k,
        ));
    };
    let docs: Vec<(String, String)> = plan
        .folded_docs
        .iter()
        .enumerate()
        .map(|(i, d)| (plan.folded_indices[i].to_string(), d.clone()))
        .collect();
    let (results, _, _) =
        run_score_with_sender(chat_format, tok, &plan.query, None, docs, send_score).await?;
    let gpu_scores: Vec<f32> = results.into_iter().map(|r| r.relevance_score).collect();
    Ok(finalize_compaction_plan(
        chat_format,
        tok,
        tools,
        plan,
        Some(&gpu_scores),
    ))
}

/// Shared async helper executing `POST /v1/compact` across Metal and CUDA servers.
#[allow(clippy::too_many_arguments)]
pub async fn execute_compact_http<F>(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    default_model_id: &str,
    max_seq: usize,
    cfg: &RankedCompactionConfig,
    req: CompactHttpRequest,
    send_score: F,
) -> (StatusCode, Value)
where
    F: FnOnce(ScoreJob) -> Result<(), String>,
{
    let model = req.model.unwrap_or_else(|| default_model_id.to_string());
    let target_tokens = req
        .target_tokens
        .unwrap_or_else(|| cfg.target_tokens(max_seq))
        .clamp(256, max_seq.saturating_sub(64).max(256));
    let keep_recent = req.keep_recent.unwrap_or(cfg.keep_recent_messages);
    let top_k = req.top_k.unwrap_or(cfg.recall_top_k);
    let use_judge = req.use_judge.unwrap_or(false);

    match run_compact_with_sender(
        chat_format,
        tok,
        &req.messages,
        req.tools.as_deref(),
        req.query.as_deref(),
        target_tokens,
        keep_recent,
        top_k,
        use_judge,
        send_score,
    )
    .await
    {
        Ok(outcome) => (
            StatusCode::OK,
            serde_json::to_value(CompactHttpResponse {
                model,
                compacted: outcome.compacted,
                messages: outcome.messages,
                pinned_constraints: outcome.pinned_constraints,
                recalled_indices: outcome.recalled_indices,
                stats: outcome.stats,
            })
            .unwrap_or_else(|e| json!({"error": {"message": e.to_string()}})),
        ),
        Err((status, msg)) => (status, json!({"error": {"message": msg}})),
    }
}

/// Shared transparent compaction hook invoked by chat/messages/responses endpoints when `--ranked-compaction` is enabled.
#[allow(clippy::too_many_arguments)]
pub async fn maybe_compact_messages<F>(
    cfg: &RankedCompactionConfig,
    max_seq: usize,
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &mut Vec<ChatMessage>,
    tools: Option<&[Value]>,
    send_score: F,
) -> Result<(), (StatusCode, String)>
where
    F: FnOnce(ScoreJob) -> Result<(), String>,
{
    if !cfg.enabled {
        return Ok(());
    }
    let trigger = cfg.trigger_tokens(max_seq);
    let approx_chars: usize = messages
        .iter()
        .map(|m| render_message_text(m).len() + 24)
        .sum();
    if approx_chars < trigger.saturating_mul(2) && messages.len() <= cfg.keep_recent_messages + 1 {
        return Ok(());
    }
    let target = cfg.target_tokens(max_seq);
    if prepare_compaction_plan(
        chat_format,
        tok,
        messages,
        tools,
        None,
        trigger,
        cfg.keep_recent_messages,
        cfg.recall_top_k,
    )
    .is_none()
    {
        return Ok(());
    }
    let outcome = run_compact_with_sender(
        chat_format,
        tok,
        messages,
        tools,
        None,
        target,
        cfg.keep_recent_messages,
        cfg.recall_top_k,
        cfg.use_gpu_judge,
        send_score,
    )
    .await?;
    if outcome.compacted {
        *messages = outcome.messages;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, text: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(Value::String(text.to_string())),
            reasoning_content: None,
            tool_calls: None,
            cache_control: None,
        }
    }

    #[test]
    fn pins_negative_constraints_and_paths() {
        let msgs = vec![
            msg("system", "You are a coding assistant."),
            msg("user", "Earlier rule: Do not touch .bin files under fixtures/.\nAlso check main.rs."),
            msg("assistant", "Got it, I will avoid touching fixtures/."),
            msg("user", "Run cargo test now."),
        ];
        let pinned = extract_pinned_constraints(&msgs);
        assert!(
            pinned.iter().any(|p| p.contains("Do not touch .bin")),
            "expected .bin rule to be pinned, got: {pinned:?}"
        );
    }

    #[test]
    fn bm25_prefers_matching_extension_and_identifiers() {
        let docs = vec![
            "[turn 1 | user]\nWe updated the CSS colors in web/styles.css.".to_string(),
            "[turn 2 | user]\nNever modify model_weights.bin or any .bin binary under data/.".to_string(),
            "[turn 3 | assistant]\nRunning unit tests for server HTTP headers.".to_string(),
        ];
        let scores = rank_documents_bm25("Can I delete old .bin files under data?", &docs);
        assert_eq!(scores.len(), 3);
        assert!(
            scores[1] > scores[0] && scores[1] > scores[2],
            "expected doc 1 (.bin + data/) to rank highest, got: {scores:?}"
        );
    }

    #[test]
    fn yes_no_logit_scoring_calibrates_prob() {
        let mut logits = vec![0.0f32; 16];
        logits[3] = 6.0; // "yes"
        logits[7] = 1.0; // "no"
        let p_yes = score_yes_no_logits(&logits, &[3], &[7]);
        assert!(p_yes > 0.99, "expected high prob for yes, got {p_yes}");

        logits[3] = 0.0;
        logits[7] = 5.0;
        let p_no = score_yes_no_logits(&logits, &[3], &[7]);
        assert!(p_no < 0.01, "expected low prob for no, got {p_no}");

        logits[3] = 2.5;
        logits[7] = 2.5;
        let p_tie = score_yes_no_logits(&logits, &[3], &[7]);
        assert!((p_tie - 0.5).abs() < 1e-5, "expected 0.5 on tie, got {p_tie}");
    }

    #[test]
    fn tool_call_pairs_stay_unbroken_when_folding() {
        let mut call_msg = msg("assistant", "Checking Cargo.toml");
        call_msg.tool_calls = Some(vec![json!({
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}
        })]);
        let msgs = vec![
            msg("system", "Helpful assistant."),
            msg("user", "Turn 1"),
            msg("assistant", "Ack 1"),
            msg("user", "Turn 2"),
            msg("assistant", "Ack 2"),
            call_msg,
            msg("tool", "name = \"sinter\""),
            msg("user", "Turn 3"),
            msg("assistant", "Ack 3"),
            msg("user", "Turn 4"),
            msg("assistant", "Ack 4"),
            msg("user", "Final ask"),
        ];
        // Index 6 is `tool`; keeping 6 recent messages would land right on index 6.
        let split = choose_safe_split_index(&msgs, 1, 6);
        assert_ne!(split, 6, "split must not orphan tool response from tool_calls");
    }

    fn make_offline_test_tokenizer(dir: &std::path::Path) -> QwenTokenizer {
        let mut vocab = serde_json::Map::new();
        let tokens = [
            "<unk>", "<|im_start|>", "<|im_end|>", " ", "\n", "yes", "Yes", "YES", "no", "No",
            "NO", "system", "user", "assistant", "Decide", "whether", "the", "Document", "contains",
            "context,", "facts,", "or", "rules/prohibitions", "useful", "relevant", "to",
            "answering", "obeying", "Request.", "Answer", "with", "one", "token:", "and",
            "Question:", "(yes", "no):", "Does", "this", "contain", "context", "facts",
            "handling", "constraining", "Request?", "Request:", "Document:", "Do", "not", "touch",
            ".bin", "files", "alpha", "beta", "gamma", "turn", "PINNED", "RANKED", "RECALL",
        ];
        for (idx, t) in tokens.iter().enumerate() {
            vocab.insert((*t).to_string(), json!(idx));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<unk>"
            }
        });
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
        QwenTokenizer::load(dir).expect("load offline WordLevel tokenizer")
    }

    #[test]
    fn offline_compaction_and_score_batch_preserve_rules_and_breakpoints() {
        let dir = std::env::temp_dir().join(format!("sinter_compact_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tok = make_offline_test_tokenizer(&dir);

        let yn = YesNoTokenIds::from_tokenizer(&tok).expect("yes/no ids present");
        assert!(!yn.yes_ids.is_empty() && !yn.no_ids.is_empty());

        let batch = build_score_token_batch(
            ChatFormat::QwenChatMl,
            &tok,
            "Can I remove alpha .bin?",
            None,
            vec![
                ("d1".into(), "Do not touch .bin files".into()),
                ("d2".into(), "alpha beta gamma".into()),
            ],
        )
        .expect("build score batch");
        assert!(!batch.shared_prefix.is_empty());
        assert_eq!(batch.candidates.len(), 2);

        let mut msgs = vec![msg("system", "You are a helpful coding assistant.")];
        msgs.push(msg("user", "Constraint: Do not touch .bin files under data/."));
        msgs.push(msg("assistant", "Understood, .bin files under data/ are off limits."));
        for i in 0..18 {
            msgs.push(msg(
                if i % 2 == 0 { "user" } else { "assistant" },
                &format!("turn {i} discussing alpha beta gamma cargo modules and filler words"),
            ));
        }
        msgs.push(msg("user", "Should we clean up old .bin artifacts in data/?"));

        let out = compact_messages_stage1(
            ChatFormat::QwenChatMl,
            &tok,
            &msgs,
            None,
            None,
            180,
            6,
            4,
        );
        assert!(out.compacted, "expected prompt compaction");
        assert!(
            out.stats.compacted_tokens < out.stats.original_tokens,
            "expected smaller token count: {:?}",
            out.stats
        );
        assert!(
            out.pinned_constraints.iter().any(|c| c.contains(".bin")),
            "expected .bin rule pinned: {:?}",
            out.pinned_constraints
        );
        assert!(
            out.recalled_indices.iter().any(|&i| i == 1 || i == 2),
            "expected .bin turn recalled from folded history: {:?}",
            out.recalled_indices
        );

        let recall_pos = out
            .messages
            .iter()
            .position(|m| render_message_text(m).contains("[RANKED RECALL"))
            .expect("ranked recall block present");
        assert!(recall_pos >= 2);
        assert!(
            out.messages[..recall_pos]
                .iter()
                .any(|m| m.cache_control.is_some()),
            "expected cache_control breakpoint ahead of RANKED RECALL tail"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
