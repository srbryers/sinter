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

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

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
/// Maximum folded candidates forwarded to Stage 2 GPU yes/no judge after Stage 1 shortlisting.
pub const MAX_GPU_RESCORE_CANDIDATES: usize = 12;
const COMPACT_CACHE_MAX_MSGS: usize = 2048;
const COMPACT_CACHE_MAX_PROMPTS: usize = 256;
const COMPACT_CACHE_MAX_EMBEDS: usize = 1024;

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

/// Internal job sent to a Dense GPU worker to extract L2-normalized hidden-state embeddings.
pub struct EmbedJob {
    pub inputs: Vec<Vec<u32>>,
    pub reply_tx: tokio::sync::oneshot::Sender<Result<Vec<Vec<f32>>, String>>,
}

/// Packed tree-masked batch (`prefix_len = 0`) allowing multiple independent sequences to be
/// embedded in a single GPU forward pass without cross-attention leakage.
pub struct PackedTreeEmbedBatch {
    pub tokens: Vec<u32>,
    pub rope_pos: Vec<u32>,
    pub kv_pos: Vec<u32>,
    pub branch_start: Vec<u32>,
    pub endpoints: Vec<(usize, usize)>,
}

/// Greedily pack embedding inputs `<= max_chunk` into isolated multi-branch batches (`prefix_len = 0`),
/// returning `(packed_batches, oversized_indices)` with zero duplicated engine packing logic.
pub fn pack_embed_batches(
    inputs: &[Vec<u32>],
    max_chunk: usize,
) -> (Vec<PackedTreeEmbedBatch>, Vec<usize>) {
    let cap = max_chunk.max(1);
    let mut batches = Vec::new();
    let mut oversized = Vec::new();
    let mut cur_toks = Vec::new();
    let mut cur_rope = Vec::new();
    let mut cur_kv = Vec::new();
    let mut cur_bstart = Vec::new();
    let mut cur_endpoints = Vec::new();

    for (orig_idx, seq) in inputs.iter().enumerate() {
        if seq.len() > cap {
            oversized.push(orig_idx);
            continue;
        }
        if !cur_toks.is_empty() && cur_toks.len() + seq.len() > cap {
            batches.push(PackedTreeEmbedBatch {
                tokens: std::mem::take(&mut cur_toks),
                rope_pos: std::mem::take(&mut cur_rope),
                kv_pos: std::mem::take(&mut cur_kv),
                branch_start: std::mem::take(&mut cur_bstart),
                endpoints: std::mem::take(&mut cur_endpoints),
            });
        }
        let branch_start = cur_toks.len() as u32;
        for (k, &tok) in seq.iter().enumerate() {
            let slot = cur_toks.len() as u32;
            cur_toks.push(tok);
            cur_rope.push(k as u32);
            cur_kv.push(slot);
            cur_bstart.push(branch_start);
        }
        cur_endpoints.push((orig_idx, cur_toks.len() - 1));
    }
    if !cur_toks.is_empty() {
        batches.push(PackedTreeEmbedBatch {
            tokens: cur_toks,
            rope_pos: cur_rope,
            kv_pos: cur_kv,
            branch_start: cur_bstart,
            endpoints: cur_endpoints,
        });
    }
    (batches, oversized)
}

/// Request routed to a dedicated `--judge-model` Dense sidecar worker (uses the sidecar's own tokenizer).
pub struct SidecarScoreJob {
    pub query: String,
    pub question: Option<String>,
    pub documents: Vec<(String, String)>,
    pub reply_tx: tokio::sync::oneshot::Sender<
        Result<(Vec<ScoreResultItem>, usize, usize), (StatusCode, String)>,
    >,
}

/// Commands accepted by a dedicated `--judge-model` / `--embed-model` Dense sidecar thread.
pub enum SidecarCmd {
    Score(SidecarScoreJob),
    Embed(EmbedJob),
}

/// Cloneable HTTP handle to a dedicated Dense sidecar worker thread.
#[derive(Clone)]
pub struct DenseSidecarClient {
    pub tx: std::sync::mpsc::Sender<SidecarCmd>,
    pub tokenizer: Arc<QwenTokenizer>,
    pub model_id: String,
}

impl DenseSidecarClient {
    pub fn send_embed(&self, job: EmbedJob) -> Result<(), String> {
        self.tx
            .send(SidecarCmd::Embed(job))
            .map_err(|_| "Embed sidecar worker stopped".to_string())
    }
}

/// Execute `POST /v1/score` against a dedicated Dense sidecar judge worker.
pub async fn execute_score_with_sidecar(
    sidecar: &DenseSidecarClient,
    req: ScoreHttpRequest,
) -> (StatusCode, Value) {
    let model = req.model.unwrap_or_else(|| sidecar.model_id.clone());
    let docs: Vec<(String, String)> = req
        .documents
        .into_iter()
        .enumerate()
        .map(|(i, d)| d.into_pair(i))
        .collect();
    let n_docs = docs.len();
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    if sidecar
        .tx
        .send(SidecarCmd::Score(SidecarScoreJob {
            query: req.query,
            question: req.question,
            documents: docs,
            reply_tx,
        }))
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            crate::output_contract::openai_error_body(
                "service_unavailable_error",
                "judge_sidecar_stopped",
                "Judge sidecar worker stopped",
            ),
        );
    }
    match reply_rx.await {
        Ok(Ok((mut results, prompt_tokens, cached_tokens))) => {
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
                .unwrap_or_else(|e| {
                    crate::output_contract::openai_error_body(
                        "server_error",
                        "serialization_failed",
                        e.to_string(),
                    )
                }),
            )
        }
        Ok(Err((status, msg))) => (
            status,
            crate::output_contract::openai_error_body_for_status(status, msg),
        ),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            crate::output_contract::openai_error_body(
                "server_error",
                "judge_sidecar_dropped_reply",
                "Judge sidecar worker dropped reply",
            ),
        ),
    }
}

/// Compute/fetch cached dense cosine similarities `[0.0, 1.0]` between `query` and each folded doc.
pub async fn compute_hybrid_embed_scores<F>(
    embed_model_id: &str,
    tok: &QwenTokenizer,
    query: &str,
    docs: &[String],
    send_embed: F,
) -> Option<Vec<f32>>
where
    F: FnOnce(EmbedJob) -> Result<(), String>,
{
    if docs.is_empty() || query.trim().is_empty() {
        return None;
    }
    let cache = CompactMemoryCache::global();
    let q_clip = clip_chars(query.trim(), 1500);
    let q_key = CompactMemoryCache::doc_embedding_key(embed_model_id, &q_clip);
    let mut cached_q = cache.get_embedding(q_key);
    let mut doc_embs: Vec<Option<Vec<f32>>> = docs
        .iter()
        .map(|d| cache.get_embedding(CompactMemoryCache::doc_embedding_key(embed_model_id, d)))
        .collect();

    let mut missing_texts: Vec<(Option<usize>, u64, String)> = Vec::new();
    if cached_q.is_none() {
        missing_texts.push((None, q_key, q_clip));
    }
    for (i, d) in docs.iter().enumerate() {
        if doc_embs[i].is_none() {
            let k = CompactMemoryCache::doc_embedding_key(embed_model_id, d);
            missing_texts.push((Some(i), k, d.clone()));
        }
    }

    if !missing_texts.is_empty() {
        let mut inputs = Vec::with_capacity(missing_texts.len());
        for (_, _, txt) in &missing_texts {
            match tok.encode(&clip_chars(txt, 2000)) {
                Ok(ids) if !ids.is_empty() => inputs.push(ids),
                _ => return None,
            }
        }
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        if send_embed(EmbedJob { inputs, reply_tx }).is_err() {
            return None;
        }
        let vecs = reply_rx.await.ok()?.ok()?;
        for ((slot, key, _), mut v) in missing_texts.into_iter().zip(vecs) {
            normalize_l2_in_place(&mut v);
            cache.insert_embedding(key, v.clone());
            match slot {
                None => cached_q = Some(v),
                Some(idx) => doc_embs[idx] = Some(v),
            }
        }
    }

    let qv = cached_q?;
    let scores = doc_embs
        .into_iter()
        .map(|opt| match opt {
            Some(dv) => ((cosine_similarity(&qv, &dv) + 1.0) * 0.5).clamp(0.0, 1.0),
            None => 0.0,
        })
        .collect();
    Some(scores)
}

/// OpenAI-compatible input payload for `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    SingleText(String),
    TextList(Vec<String>),
    TokenArray(Vec<u32>),
    TokenBatch(Vec<Vec<u32>>),
}

/// Request body for `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingHttpRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub dimensions: Option<usize>,
}

/// Single embedding vector record inside `POST /v1/embeddings` response.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingDatum {
    pub object: &'static str,
    pub index: usize,
    pub embedding: Vec<f32>,
}

/// Token count statistics returned by `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

/// Response body for `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingHttpResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingDatum>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

/// Normalize a dense embedding vector in-place to unit L2 length.
pub fn normalize_l2_in_place(v: &mut [f32]) {
    let mut sq = 0.0f64;
    for &x in v.iter() {
        if x.is_finite() {
            sq += (x as f64) * (x as f64);
        }
    }
    let norm = sq.sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x = if x.is_finite() { *x * inv } else { 0.0 };
        }
    } else {
        for x in v.iter_mut() {
            *x = 0.0;
        }
    }
}

/// Cosine similarity between two embedding vectors (`[-1.0, 1.0]`).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

#[derive(Default)]
struct CompactCacheInner {
    msg_tokens: HashMap<u64, usize>,
    prompt_tokens: HashMap<u64, usize>,
    embeddings: HashMap<u64, Vec<f32>>,
}

/// Bounded in-memory cache eliminating redundant per-turn tokenization and embedding passes
/// across compaction checks and shrink loops.
pub struct CompactMemoryCache {
    inner: Mutex<CompactCacheInner>,
}

impl CompactMemoryCache {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(CompactCacheInner::default()),
        }
    }

    pub fn global() -> &'static Self {
        static CACHE: OnceLock<CompactMemoryCache> = OnceLock::new();
        CACHE.get_or_init(CompactMemoryCache::new)
    }

    fn hash_str_slice(h: &mut DefaultHasher, s: &str) {
        s.len().hash(h);
        s.hash(h);
    }

    fn hash_message(h: &mut DefaultHasher, m: &ChatMessage) {
        Self::hash_str_slice(h, &m.role);
        match &m.content {
            Some(v) => v.to_string().hash(h),
            None => 0u8.hash(h),
        }
        if let Some(rc) = &m.reasoning_content {
            Self::hash_str_slice(h, rc);
        }
        if let Some(tc) = &m.tool_calls {
            tc.len().hash(h);
            for c in tc {
                c.to_string().hash(h);
            }
        }
    }

    fn prompt_key(
        chat_format: ChatFormat,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
    ) -> u64 {
        let mut h = DefaultHasher::new();
        format_tag(chat_format).hash(&mut h);
        messages.len().hash(&mut h);
        for m in messages {
            Self::hash_message(&mut h, m);
        }
        if let Some(ts) = tools {
            ts.len().hash(&mut h);
            for t in ts {
                t.to_string().hash(&mut h);
            }
        }
        h.finish()
    }

    fn message_key(chat_format: ChatFormat, msg: &ChatMessage) -> u64 {
        let mut h = DefaultHasher::new();
        format_tag(chat_format).hash(&mut h);
        Self::hash_message(&mut h, msg);
        h.finish()
    }

    pub fn doc_embedding_key(model_id: &str, text: &str) -> u64 {
        let mut h = DefaultHasher::new();
        Self::hash_str_slice(&mut h, model_id);
        Self::hash_str_slice(&mut h, text);
        h.finish()
    }

    pub fn cached_message_tokens(
        &self,
        chat_format: ChatFormat,
        tok: &QwenTokenizer,
        msg: &ChatMessage,
    ) -> usize {
        let key = Self::message_key(chat_format, msg);
        if let Ok(guard) = self.inner.lock() {
            if let Some(&n) = guard.msg_tokens.get(&key) {
                return n;
            }
        }
        let txt = render_message_text(msg);
        let tok_count = tok
            .encode_no_special(&txt)
            .map(|ids| ids.len() + 6)
            .unwrap_or_else(|_| txt.len().div_ceil(4) + 6);
        if let Ok(mut guard) = self.inner.lock() {
            if guard.msg_tokens.len() >= COMPACT_CACHE_MAX_MSGS {
                guard.msg_tokens.clear();
            }
            guard.msg_tokens.insert(key, tok_count);
        }
        tok_count
    }

    pub fn cached_prompt_tokens(
        &self,
        chat_format: ChatFormat,
        tok: &QwenTokenizer,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
    ) -> usize {
        let key = Self::prompt_key(chat_format, messages, tools);
        if let Ok(guard) = self.inner.lock() {
            if let Some(&n) = guard.prompt_tokens.get(&key) {
                return n;
            }
        }
        let exact = estimate_prompt_tokens(chat_format, tok, messages, tools);
        if let Ok(mut guard) = self.inner.lock() {
            if guard.prompt_tokens.len() >= COMPACT_CACHE_MAX_PROMPTS {
                guard.prompt_tokens.clear();
            }
            guard.prompt_tokens.insert(key, exact);
        }
        exact
    }

    pub fn get_embedding(&self, key: u64) -> Option<Vec<f32>> {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.embeddings.get(&key).cloned())
    }

    pub fn insert_embedding(&self, key: u64, emb: Vec<f32>) {
        if let Ok(mut guard) = self.inner.lock() {
            if guard.embeddings.len() >= COMPACT_CACHE_MAX_EMBEDS {
                guard.embeddings.clear();
            }
            guard.embeddings.insert(key, emb);
        }
    }
}

impl Default for CompactMemoryCache {
    fn default() -> Self {
        Self::new()
    }
}

fn format_tag(chat_format: ChatFormat) -> u8 {
    match chat_format {
        ChatFormat::QwenChatMl => 1,
        ChatFormat::Llama3 => 2,
        ChatFormat::Tulu => 3,
        ChatFormat::MistralTekken => 4,
        ChatFormat::Qwen4 => 5,
        ChatFormat::MuseGlimmer => 6,
    }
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub denied_targets: Vec<String>,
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
    pub denied_targets: Vec<String>,
    pub query: String,
    pub top_k: usize,
}

/// Final assembled compaction outcome.
#[derive(Debug, Clone)]
pub struct CompactionOutcome {
    pub compacted: bool,
    pub messages: Vec<ChatMessage>,
    pub pinned_constraints: Vec<String>,
    pub denied_targets: Vec<String>,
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
        reasoning_effort: None,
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
                    out.push_str("tool:");
                    out.push_str(name);
                    out.push(' ');
                    out.push_str(&args);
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

/// Extracted negative/invariant constraints paired with concrete off-limits file/dir targets.
#[derive(Debug, Clone, Default)]
pub struct ConstraintBundle {
    pub pinned: Vec<String>,
    pub denied_targets: Vec<String>,
}

/// Extract verbatim imperative/negative constraint sentences plus denied target tokens
/// (extensions like `.bin` or paths like `fixtures/`, `data/`) from messages before compaction.
pub fn extract_constraint_bundle(messages: &[ChatMessage]) -> ConstraintBundle {
    let mut seen = HashSet::new();
    let mut scored: Vec<(i32, usize, bool, String)> = Vec::new();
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
            let mut neg_weight = 0i32;
            for pat in [
                "don't ",
                "dont ",
                "do not ",
                "never ",
                "must not ",
                "never ever ",
                "not to touch",
                "do not touch",
                "don't touch",
                "dont touch",
                "do not modify",
                "don't modify",
                "dont modify",
                "do not edit",
                "don't edit",
                "dont edit",
                "do not delete",
                "don't delete",
                "dont delete",
                "no touching",
                "leave ",
                "hands off",
                "skip ",
                "read-only",
                "read only",
                "readonly",
                "untouched",
                "forbidden",
                "prohibited",
                "off limits",
                "off-limits",
                "make sure not",
                "under no circumstance",
            ] {
                if lower.contains(pat) {
                    neg_weight += 6;
                }
            }
            let mut pos_weight = 0i32;
            for pat in [
                "must ",
                "always ",
                "make sure ",
                "only use ",
                "only edit ",
                "avoid ",
                "keep ",
                "preserve ",
                "rule:",
                "constraint:",
                "important:",
                "requirement:",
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
                scored.push((
                    weight,
                    msg_idx * 1000 + order_idx,
                    has_prohibition,
                    trimmed.to_string(),
                ));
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

    ConstraintBundle {
        pinned,
        denied_targets,
    }
}

fn extract_targets_into(clause: &str, out: &mut Vec<String>, seen: &mut HashSet<String>) {
    for raw_tok in clause.split_whitespace() {
        let mut t = raw_tok
            .trim_matches(|c: char| matches!(c, '`' | '\'' | '"' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '!' | '?'))
            .trim_end_matches('.');
        // Preserve leading dot for extensions/dotfiles unless it's bare `.` or `..`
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
        if is_ext || is_dir_or_path || is_dotted_file {
            if seen.insert(lower.clone()) {
                out.push(lower);
            }
        }
    }
}

/// Extract verbatim imperative/negative constraint sentences from messages before compaction.
pub fn extract_pinned_constraints(messages: &[ChatMessage]) -> Vec<String> {
    extract_constraint_bundle(messages).pinned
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
pub fn choose_safe_split_index(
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
        reasoning_effort: None,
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

/// Build a Stage-1 compaction plan (computing cached tokens, coarse fold split, pinned rules, and BM25 scores).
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
    let cache = CompactMemoryCache::global();
    let original_tokens = cache.cached_prompt_tokens(chat_format, tok, messages, tools);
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

    let constraints = extract_constraint_bundle(&messages[..split_idx]);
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
        pinned_constraints: constraints.pinned,
        denied_targets: constraints.denied_targets,
        query,
        top_k: top_k.max(1),
    })
}

/// Rank folded candidate indices using Stage-1 signals (BM25 + optional dense cosine + optional QSA salience)
/// and return up to `max_candidates` indices for Stage-2 GPU yes/no rescoring.
pub fn shortlist_stage2_indices(
    bm25_scores: &[f32],
    embed_scores: Option<&[f32]>,
    salience_scores: Option<&[f32]>,
    max_candidates: usize,
) -> Vec<usize> {
    let n = bm25_scores.len();
    if n == 0 || max_candidates == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(usize, f32)> = (0..n)
        .map(|i| {
            let bm = bm25_scores[i].max(0.0);
            let em = embed_scores
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let sal = salience_scores
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            (i, bm + em * 6.0 + sal * 3.0)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.0.cmp(&a.0))
    });
    ranked.into_iter().take(max_candidates).map(|(i, _)| i).collect()
}

/// Complete compaction using Stage 1 BM25 scores or optional Stage 2 GPU judge scores.
pub fn finalize_compaction_plan(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    tools: Option<&[Value]>,
    plan: CompactionPlan,
    gpu_scores: Option<&[f32]>,
) -> CompactionOutcome {
    let sparse_gpu: Option<Vec<Option<f32>>> =
        gpu_scores.map(|g| g.iter().copied().map(Some).collect());
    finalize_compaction_plan_with_signals(
        chat_format,
        tok,
        tools,
        plan,
        sparse_gpu.as_deref(),
        None,
        None,
    )
}

/// Complete compaction combining BM25, optional embedding cosine similarity, optional QSA salience,
/// and optional sparse Stage-2 GPU judge scores.
pub fn finalize_compaction_plan_with_signals(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    tools: Option<&[Value]>,
    plan: CompactionPlan,
    gpu_scores: Option<&[Option<f32>]>,
    embed_scores: Option<&[f32]>,
    salience_scores: Option<&[f32]>,
) -> CompactionOutcome {
    let cache = CompactMemoryCache::global();
    let used_gpu_judge = gpu_scores.is_some_and(|g| g.iter().any(|x| x.is_some()));
    let mut ranked: Vec<(usize, f32)> = (0..plan.folded_indices.len())
        .map(|i| {
            let bm25 = plan.bm25_scores[i];
            let em = embed_scores
                .and_then(|e| e.get(i))
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let sal = salience_scores
                .and_then(|s| s.get(i))
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let prior = bm25 + em * 6.0 + sal * 3.0;
            let s = match gpu_scores.and_then(|g| g.get(i)).copied().flatten() {
                Some(p) => p * 10.0 + prior.min(8.0) * 0.15,
                None => prior,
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

    // O(N) cached token budgeting for shrinking `recent` without re-applying chat templates each iteration.
    let prefix_tokens_est: usize = out_msgs
        .iter()
        .map(|m| cache.cached_message_tokens(chat_format, tok, m))
        .sum();
    let mut recent = plan.recent_msgs;
    let mut recent_toks: Vec<usize> = recent
        .iter()
        .map(|m| cache.cached_message_tokens(chat_format, tok, m))
        .collect();
    let mut recent_sum: usize = recent_toks.iter().sum();
    let recent_budget = (plan.target_tokens * 85) / 100;
    while recent.len() > 2 && recent_sum > recent_budget {
        recent.remove(0);
        recent_sum = recent_sum.saturating_sub(recent_toks.remove(0));
        while recent.len() > 2 && recent[0].role.trim().eq_ignore_ascii_case("tool") {
            recent.remove(0);
            recent_sum = recent_sum.saturating_sub(recent_toks.remove(0));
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
    let trailing_tokens_est: usize = trailing_msgs
        .iter()
        .map(|m| cache.cached_message_tokens(chat_format, tok, m))
        .sum();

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
    let mut recall_block_toks = Vec::new();
    for slot in &chosen_slots {
        recalled_indices.push(plan.folded_indices[*slot]);
        let doc = &plan.folded_docs[*slot];
        let est = tok
            .encode_no_special(doc)
            .map(|ids| ids.len() + 2)
            .unwrap_or_else(|_| doc.len().div_ceil(4) + 2);
        recall_blocks.push(doc.clone());
        recall_block_toks.push(est);
    }

    // Trim recalled blocks with cached token counts first, then verify exact prompt count once.
    let stable_recent_tokens_est: usize = recent_sum.saturating_sub(trailing_tokens_est);
    let base_est = prefix_tokens_est + stable_recent_tokens_est + trailing_tokens_est + 12;
    let mut recall_sum: usize = recall_block_toks.iter().sum();
    while recall_blocks.len() > 1 && base_est + recall_sum > plan.target_tokens {
        recall_blocks.pop();
        recalled_indices.pop();
        recall_sum = recall_sum.saturating_sub(recall_block_toks.pop().unwrap_or(0));
    }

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
        if cache.cached_prompt_tokens(chat_format, tok, &trial, tools) <= plan.target_tokens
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

    let compacted_tokens = cache.cached_prompt_tokens(chat_format, tok, &out_msgs, tools);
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
        denied_targets: plan.denied_targets,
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
    let constraints = extract_constraint_bundle(messages);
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
        let orig = CompactMemoryCache::global()
            .cached_prompt_tokens(chat_format, tok, messages, tools);
        return CompactionOutcome {
            compacted: false,
            messages: messages.to_vec(),
            pinned_constraints: constraints.pinned,
            denied_targets: constraints.denied_targets,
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
                .unwrap_or_else(|e| {
                    crate::output_contract::openai_error_body(
                        "server_error",
                        "serialization_failed",
                        e.to_string(),
                    )
                }),
            )
        }
        Err((status, msg)) => (
            status,
            crate::output_contract::openai_error_body_for_status(status, msg),
        ),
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

/// Shared async helper executing `POST /v1/embeddings` against either a Dense Metal or CUDA worker.
pub async fn execute_embeddings_http<F>(
    tok: &QwenTokenizer,
    default_model_id: &str,
    req: EmbeddingHttpRequest,
    send_embed: F,
) -> (StatusCode, Value)
where
    F: FnOnce(EmbedJob) -> Result<(), String>,
{
    let model = req.model.unwrap_or_else(|| default_model_id.to_string());
    let inputs = match req.input {
        EmbeddingInput::SingleText(s) => vec![match tok.encode(&s) {
            Ok(ids) => ids,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    crate::output_contract::openai_error_body(
                        "invalid_request_error",
                        "tokenize_failed",
                        e,
                    ),
                );
            }
        }],
        EmbeddingInput::TextList(list) => {
            if list.is_empty() {
                return (
                    StatusCode::BAD_REQUEST,
                    crate::output_contract::openai_error_body(
                        "invalid_request_error",
                        "empty_input_list",
                        "input list must not be empty",
                    ),
                );
            }
            let mut out = Vec::with_capacity(list.len());
            for s in list {
                match tok.encode(&s) {
                    Ok(ids) => out.push(ids),
                    Err(e) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            crate::output_contract::openai_error_body(
                                "invalid_request_error",
                                "tokenize_failed",
                                e,
                            ),
                        );
                    }
                }
            }
            out
        }
        EmbeddingInput::TokenArray(ids) => vec![ids],
        EmbeddingInput::TokenBatch(batch) => {
            if batch.is_empty() {
                return (
                    StatusCode::BAD_REQUEST,
                    crate::output_contract::openai_error_body(
                        "invalid_request_error",
                        "empty_input_batch",
                        "input token batch must not be empty",
                    ),
                );
            }
            batch
        }
    };
    let prompt_tokens: usize = inputs.iter().map(|v| v.len()).sum();
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    if let Err(e) = send_embed(EmbedJob { inputs, reply_tx }) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            crate::output_contract::openai_error_body(
                "service_unavailable_error",
                "embedding_worker_unavailable",
                e,
            ),
        );
    }
    let vecs = match reply_rx.await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            return (
                StatusCode::BAD_REQUEST,
                crate::output_contract::openai_error_body(
                    "invalid_request_error",
                    "embedding_failed",
                    e,
                ),
            );
        }
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                crate::output_contract::openai_error_body(
                    "server_error",
                    "embedding_worker_dropped_reply",
                    "Embedding worker dropped reply",
                ),
            );
        }
    };
    let data = vecs
        .into_iter()
        .enumerate()
        .map(|(index, mut emb)| {
            if let Some(dim) = req.dimensions {
                if dim > 0 && dim < emb.len() {
                    emb.truncate(dim);
                    normalize_l2_in_place(&mut emb);
                }
            }
            EmbeddingDatum {
                object: "embedding",
                index,
                embedding: emb,
            }
        })
        .collect();
    (
        StatusCode::OK,
        serde_json::to_value(EmbeddingHttpResponse {
            object: "list",
            data,
            model,
            usage: EmbeddingUsage {
                prompt_tokens,
                total_tokens: prompt_tokens,
            },
        })
        .unwrap_or_else(|e| {
            crate::output_contract::openai_error_body(
                "server_error",
                "serialization_failed",
                e.to_string(),
            )
        }),
    )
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
    run_compact_with_signals(
        chat_format,
        tok,
        messages,
        tools,
        query,
        target_tokens,
        keep_recent,
        top_k,
        use_judge,
        None,
        None,
        Some(send_score),
    )
    .await
}

/// Async compaction supporting Stage-1 BM25, optional dense embedding cosine similarity
/// (via `--embed-model` sidecar or main Dense worker), optional QSA neural salience, and
/// Stage-2 GPU yes/no rescoring (shortlisted to top 12, routed to `--judge-model` sidecar if present).
#[allow(clippy::too_many_arguments)]
pub async fn run_compact_hybrid<FS, FE>(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    query: Option<&str>,
    target_tokens: usize,
    keep_recent: usize,
    top_k: usize,
    use_judge: bool,
    judge_sidecar: Option<&DenseSidecarClient>,
    embedder: Option<(&str, &QwenTokenizer, FE)>,
    precomputed_embed: Option<&[f32]>,
    salience_scores: Option<&[f32]>,
    send_score: Option<FS>,
) -> Result<CompactionOutcome, (StatusCode, String)>
where
    FS: FnOnce(ScoreJob) -> Result<(), String>,
    FE: FnOnce(EmbedJob) -> Result<(), String>,
{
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

    let computed_embed = match embedder {
        Some((emb_model_id, emb_tok, emb_fn)) => {
            compute_hybrid_embed_scores(emb_model_id, emb_tok, &plan.query, &plan.folded_docs, emb_fn)
                .await
        }
        None => None,
    };
    let eff_embed: Option<&[f32]> = computed_embed.as_deref().or(precomputed_embed);

    if !use_judge {
        return Ok(finalize_compaction_plan_with_signals(
            chat_format,
            tok,
            tools,
            plan,
            None,
            eff_embed,
            salience_scores,
        ));
    }

    let shortlist = shortlist_stage2_indices(
        &plan.bm25_scores,
        eff_embed,
        salience_scores,
        MAX_GPU_RESCORE_CANDIDATES,
    );
    let docs: Vec<(String, String)> = shortlist
        .iter()
        .map(|&slot| (plan.folded_indices[slot].to_string(), plan.folded_docs[slot].clone()))
        .collect();
    if docs.is_empty() {
        return Ok(finalize_compaction_plan_with_signals(
            chat_format,
            tok,
            tools,
            plan,
            None,
            eff_embed,
            salience_scores,
        ));
    }

    let results = if let Some(sidecar) = judge_sidecar {
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        sidecar
            .tx
            .send(SidecarCmd::Score(SidecarScoreJob {
                query: plan.query.clone(),
                question: None,
                documents: docs,
                reply_tx,
            }))
            .map_err(|_| {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Judge sidecar worker stopped".to_string(),
                )
            })?;
        let (res, _, _) = reply_rx
            .await
            .map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Judge sidecar worker dropped reply".to_string(),
                )
            })??;
        res
    } else if let Some(send_fn) = send_score {
        let (res, _, _) =
            run_score_with_sender(chat_format, tok, &plan.query, None, docs, send_fn).await?;
        res
    } else {
        return Ok(finalize_compaction_plan_with_signals(
            chat_format,
            tok,
            tools,
            plan,
            None,
            eff_embed,
            salience_scores,
        ));
    };

    let mut sparse_gpu = vec![None; plan.folded_docs.len()];
    for (local_i, r) in results.into_iter().enumerate() {
        if let Some(&slot) = shortlist.get(local_i) {
            sparse_gpu[slot] = Some(r.relevance_score);
        }
    }
    Ok(finalize_compaction_plan_with_signals(
        chat_format,
        tok,
        tools,
        plan,
        Some(&sparse_gpu),
        eff_embed,
        salience_scores,
    ))
}

#[allow(clippy::too_many_arguments)]
pub async fn run_compact_with_signals<F>(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    query: Option<&str>,
    target_tokens: usize,
    keep_recent: usize,
    top_k: usize,
    use_judge: bool,
    embed_scores: Option<&[f32]>,
    salience_scores: Option<&[f32]>,
    send_score: Option<F>,
) -> Result<CompactionOutcome, (StatusCode, String)>
where
    F: FnOnce(ScoreJob) -> Result<(), String>,
{
    run_compact_hybrid(
        chat_format,
        tok,
        messages,
        tools,
        query,
        target_tokens,
        keep_recent,
        top_k,
        use_judge,
        None,
        None::<(&str, &QwenTokenizer, fn(EmbedJob) -> Result<(), String>)>,
        embed_scores,
        salience_scores,
        send_score,
    )
    .await
}

/// Shared async helper executing `POST /v1/compact` across Metal and CUDA servers
/// (supporting optional `--judge-model` and `--embed-model` Dense sidecars).
#[allow(clippy::too_many_arguments)]
pub async fn execute_compact_hybrid_http<FS, FE>(
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    default_model_id: &str,
    max_seq: usize,
    cfg: &RankedCompactionConfig,
    req: CompactHttpRequest,
    judge_sidecar: Option<&DenseSidecarClient>,
    embedder: Option<(&str, &QwenTokenizer, FE)>,
    send_score: FS,
) -> (StatusCode, Value)
where
    FS: FnOnce(ScoreJob) -> Result<(), String>,
    FE: FnOnce(EmbedJob) -> Result<(), String>,
{
    let model = req.model.unwrap_or_else(|| default_model_id.to_string());
    let target_tokens = req
        .target_tokens
        .unwrap_or_else(|| cfg.target_tokens(max_seq))
        .clamp(256, max_seq.saturating_sub(64).max(256));
    let keep_recent = req.keep_recent.unwrap_or(cfg.keep_recent_messages);
    let top_k = req.top_k.unwrap_or(cfg.recall_top_k);
    let use_judge = req.use_judge.unwrap_or(judge_sidecar.is_some());

    match run_compact_hybrid(
        chat_format,
        tok,
        &req.messages,
        req.tools.as_deref(),
        req.query.as_deref(),
        target_tokens,
        keep_recent,
        top_k,
        use_judge,
        judge_sidecar,
        embedder,
        None,
        None,
        Some(send_score),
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
                denied_targets: outcome.denied_targets,
                recalled_indices: outcome.recalled_indices,
                stats: outcome.stats,
            })
            .unwrap_or_else(|e| {
                crate::output_contract::openai_error_body(
                    "server_error",
                    "serialization_failed",
                    e.to_string(),
                )
            }),
        ),
        Err((status, msg)) => (
            status,
            crate::output_contract::openai_error_body_for_status(status, msg),
        ),
    }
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
    execute_compact_hybrid_http(
        chat_format,
        tok,
        default_model_id,
        max_seq,
        cfg,
        req,
        None,
        None::<(&str, &QwenTokenizer, fn(EmbedJob) -> Result<(), String>)>,
        send_score,
    )
    .await
}

/// Transparent `--ranked-compaction` request hook using optional judge/embed sidecars and
/// returning extracted `denied_targets` for `ToolCallGuard`.
#[allow(clippy::too_many_arguments)]
pub async fn maybe_compact_messages_hybrid<FS, FE>(
    cfg: &RankedCompactionConfig,
    max_seq: usize,
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &mut Vec<ChatMessage>,
    tools: Option<&[Value]>,
    judge_sidecar: Option<&DenseSidecarClient>,
    embedder: Option<(&str, &QwenTokenizer, FE)>,
    salience_scores: Option<&[f32]>,
    send_score: FS,
) -> Result<Vec<String>, (StatusCode, String)>
where
    FS: FnOnce(ScoreJob) -> Result<(), String>,
    FE: FnOnce(EmbedJob) -> Result<(), String>,
{
    if !cfg.enabled {
        return Ok(Vec::new());
    }
    let trigger = cfg.trigger_tokens(max_seq);
    let approx_chars: usize = messages
        .iter()
        .map(|m| render_message_text(m).len() + 24)
        .sum();
    if approx_chars < trigger.saturating_mul(2) && messages.len() <= cfg.keep_recent_messages + 1 {
        return Ok(extract_constraint_bundle(messages).denied_targets);
    }
    let cache = CompactMemoryCache::global();
    let orig_tokens = cache.cached_prompt_tokens(chat_format, tok, messages, tools);
    if orig_tokens <= trigger {
        return Ok(extract_constraint_bundle(messages).denied_targets);
    }
    let target = cfg.target_tokens(max_seq);
    let outcome = run_compact_hybrid(
        chat_format,
        tok,
        messages,
        tools,
        None,
        target,
        cfg.keep_recent_messages,
        cfg.recall_top_k,
        cfg.use_gpu_judge || judge_sidecar.is_some(),
        judge_sidecar,
        embedder,
        None,
        salience_scores,
        Some(send_score),
    )
    .await?;
    if outcome.compacted {
        *messages = outcome.messages;
    }
    Ok(outcome.denied_targets)
}

/// Shared transparent compaction hook invoked by chat/messages/responses endpoints when
/// `--ranked-compaction` is enabled, returning normalized `denied_targets` for ToolCallGuard.
#[allow(clippy::too_many_arguments)]
pub async fn maybe_compact_messages_guarded<F>(
    cfg: &RankedCompactionConfig,
    max_seq: usize,
    chat_format: ChatFormat,
    tok: &QwenTokenizer,
    messages: &mut Vec<ChatMessage>,
    tools: Option<&[Value]>,
    embed_scores: Option<&[f32]>,
    salience_scores: Option<&[f32]>,
    send_score: F,
) -> Result<Vec<String>, (StatusCode, String)>
where
    F: FnOnce(ScoreJob) -> Result<(), String>,
{
    if !cfg.enabled {
        return Ok(Vec::new());
    }
    let trigger = cfg.trigger_tokens(max_seq);
    let approx_chars: usize = messages
        .iter()
        .map(|m| render_message_text(m).len() + 24)
        .sum();
    if approx_chars < trigger.saturating_mul(2) && messages.len() <= cfg.keep_recent_messages + 1 {
        return Ok(extract_constraint_bundle(messages).denied_targets);
    }
    let cache = CompactMemoryCache::global();
    let orig_tokens = cache.cached_prompt_tokens(chat_format, tok, messages, tools);
    if orig_tokens <= trigger {
        return Ok(extract_constraint_bundle(messages).denied_targets);
    }
    let target = cfg.target_tokens(max_seq);
    let outcome = run_compact_with_signals(
        chat_format,
        tok,
        messages,
        tools,
        None,
        target,
        cfg.keep_recent_messages,
        cfg.recall_top_k,
        cfg.use_gpu_judge,
        embed_scores,
        salience_scores,
        Some(send_score),
    )
    .await?;
    if outcome.compacted {
        *messages = outcome.messages;
    }
    Ok(outcome.denied_targets)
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
    maybe_compact_messages_guarded(
        cfg,
        max_seq,
        chat_format,
        tok,
        messages,
        tools,
        None,
        None,
        send_score,
    )
    .await
    .map(|_| ())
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

    #[test]
    fn natural_negative_constraints_extract_denied_targets_and_shortlist_caps_stage2() {
        let msgs = vec![
            msg(
                "user",
                "Please leave .bin artifacts in fixtures/ untouched, skip data/legacy.sqlite, and keep *.gguf read-only.",
            ),
            msg("assistant", "Understood."),
            msg("user", "Run clippy."),
        ];
        let bundle = extract_constraint_bundle(&msgs);
        assert!(!bundle.pinned.is_empty());
        assert!(bundle.denied_targets.contains(&".bin".to_string()), "{:?}", bundle.denied_targets);
        assert!(bundle.denied_targets.contains(&"fixtures/".to_string()), "{:?}", bundle.denied_targets);
        assert!(bundle.denied_targets.contains(&"data/legacy.sqlite".to_string()), "{:?}", bundle.denied_targets);
        assert!(bundle.denied_targets.contains(&".gguf".to_string()), "{:?}", bundle.denied_targets);

        let bm25: Vec<f32> = (0..32).map(|i| i as f32 * 0.1).collect();
        let shortlist = shortlist_stage2_indices(&bm25, None, None, MAX_GPU_RESCORE_CANDIDATES);
        assert_eq!(shortlist.len(), MAX_GPU_RESCORE_CANDIDATES);
        assert_eq!(shortlist[0], 31);
    }

    #[test]
    fn spock_witness_ranked_compaction() {
        // spock_witness binding for `specs/sinter_ranked_compaction.spock`
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_ranked_compaction.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        // Verify trigger > target budget monotonicity (`inv_topk_and_budget`).
        let cfg = RankedCompactionConfig::default();
        let trigger = cfg.trigger_tokens(32_768);
        let target = cfg.target_tokens(32_768);
        assert!(target > 0 && target < trigger && trigger <= 32_768);

        // Verify Yes/No judge scoring stays strictly in [0.0, 1.0] (`inv_salience_bounds`).
        let logits = [0.2f32, 4.5, -3.0, 1.0];
        let p = score_yes_no_logits(&logits, &[1], &[2]);
        assert!((0.0..=1.0).contains(&p) && p > 0.99);

        // Verify shortlist respects top-K cap and monotonic salience ordering.
        let bm25 = [0.1f32, 0.2, 0.3, 0.4];
        let salience = [0.0f32, 0.95, 0.1, 0.2];
        let ranked = shortlist_stage2_indices(&bm25, None, Some(&salience), 2);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0], 1, "high salience candidate must rank first");

        // Verify safe split never splits an assistant(tool_calls) -> tool pair (`inv_tool_pairs_intact`).
        let msgs = vec![
            msg("system", "Always preserve constraints."),
            msg("user", "Earlier context"),
            ChatMessage {
                role: "assistant".to_string(),
                content: None,
                reasoning_content: None,
                tool_calls: Some(vec![serde_json::json!({"function": {"name": "read", "arguments": "{}"}})]),
                cache_control: None,
            },
            msg("tool", "file contents"),
            msg("user", "Final question"),
        ];
        let split = choose_safe_split_index(&msgs, 1, 2);
        assert!(
            !msgs[split].role.eq_ignore_ascii_case("tool"),
            "split index {split} must not land on a dangling tool message"
        );
    }
}
