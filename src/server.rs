use std::collections::VecDeque;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::compact::{
    build_score_token_batch, choose_safe_split_index, execute_compact_hybrid_http,
    execute_embeddings_http, execute_score_http, execute_score_with_sidecar,
    maybe_compact_messages_hybrid, score_yes_no_logits, CompactHttpRequest, CompactMemoryCache,
    DenseSidecarClient, EmbedJob, EmbeddingHttpRequest, RankedCompactionConfig, ScoreHttpRequest,
    ScoreJob, ScoreResultItem, SidecarCmd, YesNoTokenIds,
};
use crate::config::{detect_model_family, ModelFamily};
use crate::dense::{DenseEngine, DENSE_MAX_BATCH_SLOTS, DENSE_MAX_SPEC_B};
use crate::e2ee::{
    EnclaveRuntime, PqSealedRequestEnvelope, PrivacyEnclaveConfig, seal_reply_envelope_with_receipt,
};
use crate::metal4::{detect_preferred_backend, Metal4Context, MetalBackend};
use crate::model::{Qwen36Engine, StateSnapshot, QWEN36_MAX_BATCH_SLOTS};
use crate::moe::{MoeEngine, MOE_MAX_BATCH_SLOTS, MOE_MAX_SPEC_B};
use crate::nemochonk::{NemoChonkEngine, NEMOCHONK_MAX_BATCH_SLOTS, NEMOCHONK_MAX_SPEC_B};
use crate::nemotron_h::{NemotronHEngine, NEMOTRON_H_MAX_BATCH_SLOTS, NEMOTRON_H_MAX_SPEC_B};
use crate::output_contract::{
    chat_stream_final_chunk, chat_stream_usage_chunk, chat_usage_json, extract_tool_param_types,
    openai_error_body, openai_error_for_status, openai_error_response, resolve_tool_finish_reason,
    responses_sse_error_payload, CompletionTimings, ParsedToolCall, ResponsesSseTranslator,
    SinterJson, StreamOptions, ToolCallStreamParser,
};
use crate::qwen4::{Qwen4Engine, Qwen4LoopOptions, QWEN4_MAX_BATCH_SLOTS, QWEN4_MAX_SPEC_B};
use crate::sampler::{Sampler, SamplingParams};
use crate::schema_guard::{JsonSchemaGuard, ToolCallGuard};
use crate::speculate::{PromptLookup, RequestDrafter, SessionNgramBank, MAX_SPEC_DRAFT};
use crate::tokenizer::{
    apply_chat_template, detect_chat_format, detect_thinking_default, ChatFormat, ChatMessage,
    ChatTemplateOptions, QwenTokenizer, StreamTextSplitter,
};

enum SinterEngine {
    Hybrid(Qwen36Engine),
    Qwen4(Qwen4Engine),
    StandardMoe(MoeEngine),
    Dense(DenseEngine),
    NemoChonk(NemoChonkEngine),
    NemotronH(NemotronHEngine),
}

impl SinterEngine {
    fn max_seq(&self) -> usize {
        match self {
            SinterEngine::Hybrid(e) => e.max_seq,
            SinterEngine::Qwen4(e) => e.max_seq,
            SinterEngine::StandardMoe(e) => e.max_seq,
            SinterEngine::Dense(e) => e.max_seq,
            SinterEngine::NemoChonk(e) => e.max_seq,
            SinterEngine::NemotronH(e) => e.max_seq,
        }
    }

    fn pos(&self) -> u32 {
        match self {
            SinterEngine::Hybrid(e) => e.pos,
            SinterEngine::Qwen4(e) => e.pos,
            SinterEngine::StandardMoe(e) => e.pos,
            SinterEngine::Dense(e) => e.pos,
            SinterEngine::NemoChonk(e) => e.pos,
            SinterEngine::NemotronH(e) => e.pos,
        }
    }

    fn eos_token_ids(&self) -> &[u32] {
        match self {
            SinterEngine::Hybrid(e) => &e.cfg.eos_token_ids,
            SinterEngine::Qwen4(e) => &e.cfg.eos_token_ids,
            SinterEngine::StandardMoe(e) => &e.cfg.eos_token_ids,
            SinterEngine::Dense(e) => &e.cfg.eos_token_ids,
            SinterEngine::NemoChonk(e) => &e.cfg.eos_token_ids,
            SinterEngine::NemotronH(e) => &e.cfg.eos_token_ids,
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            SinterEngine::Hybrid(e) => e.cfg.vocab_size,
            SinterEngine::Qwen4(e) => e.cfg.vocab_size,
            SinterEngine::StandardMoe(e) => e.cfg.vocab_size,
            SinterEngine::Dense(e) => e.cfg.vocab_size,
            SinterEngine::NemoChonk(e) => e.cfg.vocab_size,
            SinterEngine::NemotronH(e) => e.cfg.vocab_size,
        }
    }

    fn top_k(&self) -> usize {
        match self {
            SinterEngine::Hybrid(e) => e.cfg.top_k,
            SinterEngine::Qwen4(e) => e.cfg.top_k,
            SinterEngine::StandardMoe(e) => e.cfg.top_k,
            SinterEngine::Dense(_) => 8,
            SinterEngine::NemoChonk(e) => e.cfg.top_k,
            SinterEngine::NemotronH(e) => e.cfg.num_experts_per_tok,
        }
    }

    fn max_spec_draft(&self) -> usize {
        match self {
            SinterEngine::Hybrid(_) => MAX_SPEC_DRAFT,
            SinterEngine::Qwen4(_) => QWEN4_MAX_SPEC_B - 1,
            SinterEngine::StandardMoe(_) => MOE_MAX_SPEC_B - 1,
            SinterEngine::Dense(_) => DENSE_MAX_SPEC_B - 1,
            SinterEngine::NemoChonk(_) => NEMOCHONK_MAX_SPEC_B - 1,
            SinterEngine::NemotronH(_) => NEMOTRON_H_MAX_SPEC_B - 1,
        }
    }

    fn has_mtp(&self) -> bool {
        match self {
            SinterEngine::Hybrid(e) => e.mtp.is_some(),
            SinterEngine::Qwen4(e) => e.mtp.is_some() || e.dflash2.is_some(),
            SinterEngine::StandardMoe(_)
            | SinterEngine::Dense(_)
            | SinterEngine::NemoChonk(_)
            | SinterEngine::NemotronH(_) => false,
        }
    }

    fn is_gpu_wedged(&self) -> bool {
        match self {
            SinterEngine::Hybrid(e) => e.ctx.is_gpu_wedged(),
            SinterEngine::Qwen4(e) => e.ctx.is_gpu_wedged(),
            SinterEngine::StandardMoe(e) => e.ctx.is_gpu_wedged(),
            SinterEngine::Dense(e) => e.ctx.is_gpu_wedged(),
            SinterEngine::NemoChonk(e) => e.ctx.is_gpu_wedged(),
            SinterEngine::NemotronH(e) => e.ctx.is_gpu_wedged(),
        }
    }

    fn ensure_slot(&mut self, slot: usize) -> Result<(), String> {
        match self {
            SinterEngine::Hybrid(e) => e.ensure_slot(slot),
            SinterEngine::Qwen4(e) => e.ensure_slot(slot),
            SinterEngine::StandardMoe(e) => e.ensure_slot(slot),
            SinterEngine::Dense(e) => e.ensure_slot(slot),
            SinterEngine::NemoChonk(e) => e.ensure_slot(slot),
            SinterEngine::NemotronH(e) => e.ensure_slot(slot),
        }
    }

    fn slot_pos(&self, slot: usize) -> u32 {
        match self {
            SinterEngine::Hybrid(e) => e.slot_pos(slot),
            SinterEngine::Qwen4(e) => e.slot_pos(slot),
            SinterEngine::StandardMoe(e) => e.slot_pos(slot),
            SinterEngine::Dense(e) => e.slot_pos(slot),
            SinterEngine::NemoChonk(e) => e.slot_pos(slot),
            SinterEngine::NemotronH(e) => e.slot_pos(slot),
        }
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        match self {
            SinterEngine::Hybrid(e) => e.reset_slot(slot),
            SinterEngine::Qwen4(e) => e.reset_slot(slot),
            SinterEngine::StandardMoe(e) => {
                e.ensure_slot(slot)?;
                e.reset_slot(slot);
                Ok(())
            }
            SinterEngine::Dense(e) => {
                e.ensure_slot(slot)?;
                e.reset_slot(slot);
                Ok(())
            }
            SinterEngine::NemoChonk(e) => e.reset_slot(slot),
            SinterEngine::NemotronH(e) => e.reset_slot(slot),
        }
    }

    fn snapshot_slot(&mut self, slot: usize, tokens: Vec<u32>) -> Result<StateSnapshot, String> {
        match self {
            SinterEngine::Hybrid(e) => e.snapshot_slot(slot, tokens),
            SinterEngine::Qwen4(e) => e.snapshot_slot(slot, tokens),
            SinterEngine::StandardMoe(e) => Ok(e.snapshot_slot(slot, tokens)),
            SinterEngine::Dense(e) => Ok(e.snapshot_slot(slot, tokens)),
            SinterEngine::NemoChonk(e) => e.snapshot_slot(slot, tokens),
            SinterEngine::NemotronH(e) => e.snapshot_slot(slot, tokens),
        }
    }

    fn restore_slot(&mut self, slot: usize, snap: &StateSnapshot) -> Result<(), String> {
        match self {
            SinterEngine::Hybrid(e) => e.restore_slot(slot, snap),
            SinterEngine::Qwen4(e) => e.restore_slot(slot, snap),
            SinterEngine::StandardMoe(e) => e.restore_slot(slot, snap),
            SinterEngine::Dense(e) => e.restore_slot(slot, snap),
            SinterEngine::NemoChonk(e) => e.restore_slot(slot, snap),
            SinterEngine::NemotronH(e) => e.restore_slot(slot, snap),
        }
    }

    fn prefill_tokens_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        match self {
            SinterEngine::Hybrid(e) => e.prefill_tokens_slot(slot, tokens, compute_logits),
            SinterEngine::Qwen4(e) => e.prefill_tokens_slot(slot, tokens, compute_logits),
            SinterEngine::StandardMoe(e) => e.prefill_tokens_slot(slot, tokens, compute_logits),
            SinterEngine::Dense(e) => e.prefill_tokens_slot(slot, tokens, compute_logits),
            SinterEngine::NemoChonk(e) => e.prefill_tokens_slot(slot, tokens, compute_logits),
            SinterEngine::NemotronH(e) => e.prefill_tokens_slot(slot, tokens, compute_logits),
        }
    }

    fn step_decode_multi_slot(&mut self, active: &[(usize, u32)]) -> Result<Vec<(u32, f32)>, String> {
        match self {
            SinterEngine::Hybrid(e) => e.step_decode_multi_slot(active),
            SinterEngine::Qwen4(e) => e.step_decode_multi_slot(active),
            SinterEngine::StandardMoe(e) => e.step_decode_multi_slot(active),
            SinterEngine::Dense(e) => e.step_decode_multi_slot(active),
            SinterEngine::NemoChonk(e) => e.step_decode_multi_slot(active),
            SinterEngine::NemotronH(e) => e.step_decode_multi_slot(active),
        }
    }

    fn batch_logits_slice(&self, b_idx: usize) -> &[f32] {
        match self {
            SinterEngine::Hybrid(e) => e.batch_logits_slice(b_idx),
            SinterEngine::Qwen4(e) => e.batch_logits_slice(b_idx),
            SinterEngine::StandardMoe(e) => e.batch_logits_slice(b_idx),
            SinterEngine::Dense(e) => e.batch_logits_slice(b_idx),
            SinterEngine::NemoChonk(e) => e.batch_logits_slice(b_idx),
            SinterEngine::NemotronH(e) => e.batch_logits_slice(b_idx),
        }
    }

    fn step_decode(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        match self {
            SinterEngine::Hybrid(e) => e.step_decode(token_id),
            SinterEngine::Qwen4(e) => e.step_decode(token_id),
            SinterEngine::StandardMoe(e) => e.step_decode(token_id),
            SinterEngine::Dense(e) => e.step_decode(token_id),
            SinterEngine::NemoChonk(e) => e.step_decode(token_id),
            SinterEngine::NemotronH(e) => e.step_decode(token_id),
        }
    }

    fn logits_slice(&self) -> &[f32] {
        match self {
            SinterEngine::Hybrid(e) => e.logits_slice(),
            SinterEngine::Qwen4(e) => e.logits_slice(),
            SinterEngine::StandardMoe(e) => e.logits_slice(),
            SinterEngine::Dense(e) => e.logits_slice(),
            SinterEngine::NemoChonk(e) => e.logits_slice(),
            SinterEngine::NemotronH(e) => e.logits_slice(),
        }
    }

    fn spec_logits_slice(&self, b_idx: usize) -> &[f32] {
        match self {
            SinterEngine::Hybrid(e) => e.spec_logits_slice(b_idx),
            SinterEngine::Qwen4(e) => e.spec_logits_row(b_idx),
            SinterEngine::StandardMoe(e) => e.spec_logits_slice(b_idx),
            SinterEngine::Dense(e) => e.spec_logits_slice(b_idx),
            SinterEngine::NemoChonk(e) => e.spec_logits_slice(b_idx),
            SinterEngine::NemotronH(e) => e.spec_logits_slice(b_idx),
        }
    }

    fn verify_spec_tree(&mut self, batch: &[u32], tree_mode: u32) -> Result<Vec<(u32, f32)>, String> {
        match self {
            SinterEngine::Hybrid(e) => e.verify_spec_tree(batch, tree_mode),
            SinterEngine::Qwen4(e) => e
                .verify_spec_tree(batch, tree_mode)
                .map(|(ids, vals)| ids.into_iter().zip(vals).collect()),
            SinterEngine::StandardMoe(e) => e.verify_spec_batch(batch),
            SinterEngine::Dense(e) => e.verify_spec_batch(batch),
            SinterEngine::NemoChonk(e) => e.verify_spec_batch(batch),
            SinterEngine::NemotronH(e) => e.verify_spec_batch(batch),
        }
    }

    fn commit_spec_path(
        &mut self,
        batch_tokens: &[u32],
        tree_mode: u32,
        path_slots: &[usize],
        used_mtp: bool,
    ) -> Result<(), String> {
        match self {
            SinterEngine::Hybrid(e) => e.commit_spec_path(batch_tokens.len(), tree_mode, path_slots),
            SinterEngine::Qwen4(e) => e.commit_spec_path(batch_tokens, tree_mode, path_slots, used_mtp),
            SinterEngine::StandardMoe(e) => {
                e.commit_spec_batch(path_slots.len());
                Ok(())
            }
            SinterEngine::Dense(e) => {
                e.commit_spec_batch(path_slots.len());
                Ok(())
            }
            SinterEngine::NemoChonk(e) => {
                e.commit_spec_batch(path_slots.len());
                Ok(())
            }
            SinterEngine::NemotronH(e) => {
                e.commit_spec_batch(path_slots.len());
                Ok(())
            }
        }
    }
    fn disk_cache_sig(&self, model_id: &str) -> (String, usize) {
        match self {
            SinterEngine::Qwen4(e) => (
                format!(
                    "qwen4|{}|kv_int8={}|kv_q4={}|dflash={}|loop={}|max_seq={}|pg={}",
                    model_id,
                    e.kv_int8_enabled(),
                    e.kv_q4_enabled(),
                    e.dflash2.is_some(),
                    e.loop_depth(),
                    e.max_seq,
                    e.kv_page_bytes(),
                ),
                e.kv_page_bytes(),
            ),
            SinterEngine::Hybrid(e) => (
                format!(
                    "hybrid|{}|kv_int8={}|kv_q4={}|max_seq={}",
                    model_id, e.cfg.kv_int8, e.cfg.kv_q4, e.max_seq
                ),
                0,
            ),
            SinterEngine::StandardMoe(e) => (
                format!(
                    "stdmoe|{}|kv_int8={}|kv_q4={}|max_seq={}",
                    model_id, e.cfg.kv_int8, e.cfg.kv_q4, e.max_seq
                ),
                0,
            ),
            SinterEngine::Dense(e) => (
                format!(
                    "dense|{}|kv_int8={}|kv_q4={}|dflash={}|max_seq={}",
                    model_id, e.cfg.kv_int8, e.cfg.kv_q4, e.dflash2.is_some(), e.max_seq
                ),
                0,
            ),
            SinterEngine::NemoChonk(e) => (
                format!("nemochonk|{}|max_seq={}", model_id, e.max_seq),
                0,
            ),
            SinterEngine::NemotronH(e) => (
                format!("nemotron_h|{}|max_seq={}", model_id, e.max_seq),
                0,
            ),
        }
    }

    fn alloc_cow_kv_page_from_bytes(
        &mut self,
        bytes: &[u8],
    ) -> Result<crate::model::SharedKvPage, String> {
        match self {
            SinterEngine::Qwen4(e) => e.alloc_cow_kv_page_from_bytes(bytes),
            _ => Err("CoW KV page restore only supported on Qwen4".to_string()),
        }
    }
}

/// Wrapper allowing immutable `Arc<StateSnapshot>` to be persisted to disk on a dedicated
/// background I/O thread without blocking Metal prefill or decode.
/// SAFETY: `StateSnapshot` is immutable once created; `write_disk_file` only reads its slices
/// and Metal shared `MTLBuffer::contents()` bytes while the `Arc` keeps the buffers alive.
struct SendSnapshot(Arc<StateSnapshot>);
unsafe impl Send for SendSnapshot {}

struct DiskSaveJob {
    snap: SendSnapshot,
    path: PathBuf,
    sig: String,
    kv_page_bytes: usize,
}

struct DiskPrefixCache {
    dir: PathBuf,
    max_bytes: u64,
    tx: Option<std_mpsc::SyncSender<DiskSaveJob>>,
    in_flight: Arc<std::sync::Mutex<std::collections::HashSet<PathBuf>>>,
}

impl DiskPrefixCache {
    fn new(dir: PathBuf, max_gb: u64) -> Self {
        let max_bytes = max_gb.saturating_mul(1024 * 1024 * 1024);
        let in_flight = Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let tx = if max_bytes > 0 {
            let (tx, rx) = std_mpsc::sync_channel::<DiskSaveJob>(4);
            let bg_dir = dir.clone();
            let bg_in_flight = Arc::clone(&in_flight);
            let _ = std::thread::Builder::new()
                .name("sinter-prefix-save".into())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        if !job.path.exists() {
                            match job.snap.0.write_disk_file(&job.path, &job.sig, job.kv_page_bytes) {
                                Ok(written) => {
                                    eprintln!(
                                        "[sinter] Disk prefix cache saved {} tokens ({:.1} MB) -> {}",
                                        job.snap.0.tokens.len(),
                                        written as f64 / (1024.0 * 1024.0),
                                        job.path.display()
                                    );
                                    prune_disk_prefix_dir(&bg_dir, max_bytes);
                                }
                                Err(e) => {
                                    eprintln!("[sinter] Disk prefix cache write skipped: {e}");
                                }
                            }
                        }
                        if let Ok(mut guard) = bg_in_flight.lock() {
                            guard.remove(&job.path);
                        }
                    }
                });
            Some(tx)
        } else {
            None
        };
        Self {
            dir,
            max_bytes,
            tx,
            in_flight,
        }
    }

    fn path_for(&self, sig: &str, tokens: &[u32]) -> PathBuf {
        let key = crate::model::prefix_cache_key_hex(sig, tokens);
        self.dir.join(format!("{key}.spfx"))
    }

    /// Enqueue a non-blocking background write of `snap` so prefill TTFT never stalls on SSD I/O.
    fn save(&self, snap: Arc<StateSnapshot>, sig: &str, kv_page_bytes: usize) {
        if self.max_bytes == 0 || snap.tokens.len() < 64 {
            return;
        }
        let Some(tx) = &self.tx else {
            return;
        };
        let path = self.path_for(sig, &snap.tokens);
        if path.exists() {
            return;
        }
        {
            let Ok(mut guard) = self.in_flight.lock() else {
                return;
            };
            if !guard.insert(path.clone()) {
                return;
            }
        }
        let job = DiskSaveJob {
            snap: SendSnapshot(snap),
            path: path.clone(),
            sig: sig.to_string(),
            kv_page_bytes,
        };
        if tx.try_send(job).is_err() {
            if let Ok(mut guard) = self.in_flight.lock() {
                guard.remove(&path);
            }
        }
    }

    fn load(
        &self,
        eng: &mut SinterEngine,
        sig: &str,
        tokens: &[u32],
    ) -> Option<StateSnapshot> {
        if self.max_bytes == 0 || tokens.len() < 64 {
            return None;
        }
        let path = self.path_for(sig, tokens);
        if !path.exists() {
            return None;
        }
        let t0 = Instant::now();
        match StateSnapshot::read_disk_file(&path, sig, tokens, |bytes| {
            eng.alloc_cow_kv_page_from_bytes(bytes)
        }) {
            Ok(Some(snap)) => {
                eprintln!(
                    "[sinter] Disk prefix cache HIT {} tokens in {:.1} ms ({})",
                    snap.tokens.len(),
                    t0.elapsed().as_secs_f64() * 1000.0,
                    path.display()
                );
                Some(snap)
            }
            Ok(None) => None,
            Err(e) => {
                eprintln!(
                    "[sinter] Disk prefix cache entry invalid ({}): {e}",
                    path.display()
                );
                let _ = std::fs::remove_file(&path);
                None
            }
        }
    }

}

fn prune_disk_prefix_dir(dir: &std::path::Path, max_bytes: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(PathBuf, u64, std::time::SystemTime)> = Vec::new();
    let mut total: u64 = 0;
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()) != Some("spfx") {
            continue;
        }
        if let Ok(meta) = ent.metadata() {
            let len = meta.len();
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            total = total.saturating_add(len);
            entries.push((p, len, mtime));
        }
    }
    if total <= max_bytes {
        return;
    }
    entries.sort_by_key(|(_, _, mt)| *mt);
    for (p, len, _) in entries {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

const PREFIX_CACHE_SLOTS: usize = 16;
const SYS_PREFIX_CACHE_SLOTS: usize = 16;
const PERIODIC_PREFIX_CHECKPOINT_STRIDE: usize = 4096;

#[derive(Debug, Clone)]
pub struct AltModelSpec {
    pub model_id: String,
    pub model_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_dir: PathBuf,
    pub mtp_dir: Option<PathBuf>,
    pub mtp_explicit: bool,
    pub dflash_dir: Option<PathBuf>,
    pub dflash_full_head: bool,
    pub vision_dir: Option<PathBuf>,
    pub no_vision: bool,
    pub model_id: String,
    pub max_seq: usize,
    pub max_batch: usize,
    pub prefill_chunk: usize,
    pub idle_unload_secs: u64,
    pub lazy_load: bool,
    pub speculative: bool,
    pub moe_3bit: bool,
    pub moe_budget: u32,
    pub tgs_override: Option<usize>,
    pub ui_friendly: bool,
    pub kv_int8: bool,
    pub kv_q4: bool,
    pub qwen4_loop: Option<Qwen4LoopOptions>,
    pub default_system_prompt: Option<String>,
    pub default_presence_penalty: Option<f32>,
    pub default_frequency_penalty: Option<f32>,
    pub default_thinking_budget: Option<usize>,
    pub prefix_cache_dir: Option<PathBuf>,
    pub prefix_cache_max_gb: u64,
    pub device_profile: Option<crate::device::DeviceProfile>,
    pub ranked_compaction: RankedCompactionConfig,
    pub judge_model_dir: Option<PathBuf>,
    pub judge_model_id: Option<String>,
    pub embed_model_dir: Option<PathBuf>,
    pub embed_model_id: Option<String>,
    pub dictation_model_dir: Option<PathBuf>,
    pub dictation_model_id: Option<String>,
    pub dictation_lora_dir: Option<PathBuf>,
    pub media_backend: Option<crate::media::MediaBackendConfig>,
    pub alt_models: Vec<AltModelSpec>,
    pub privacy_enclave: PrivacyEnclaveConfig,
}

#[derive(Clone)]
struct RegisteredModel {
    idx: usize,
    model_id: String,
    model_dir: PathBuf,
    tokenizer: Arc<QwenTokenizer>,
    chat_format: ChatFormat,
    thinking_default: bool,
    #[allow(dead_code)]
    is_qwen_thinking_model: bool,
    vision_capable: bool,
    max_batch: usize,
}

fn match_registered_model_idx(models: &[RegisteredModel], req_model: Option<&str>) -> usize {
    let Some(raw) = req_model.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    let lower = raw.to_ascii_lowercase();
    let bare = lower.strip_prefix("sinter/").unwrap_or(&lower);
    // 1. Exact case-insensitive match on full id or repo name after '/'
    for m in models {
        let mid = m.model_id.to_ascii_lowercase();
        let mbare = mid.rsplit('/').next().unwrap_or(&mid);
        if lower == mid || bare == mid || bare == mbare {
            return m.idx;
        }
    }
    // 2. Friendly alias match (e.g. "mistral5-nano" / "nemochonk" -> NemoChonk-Nano, "muse-glimmer" -> Muse-Glimmer)
    let is_mistral5_alias = bare.contains("mistral5")
        || bare.contains("mistral-5")
        || bare.contains("nemochonk");
    if is_mistral5_alias {
        for m in models {
            let mid = m.model_id.to_ascii_lowercase();
            if mid.contains("nemochonk") || mid.contains("mistral5") || mid.contains("mistral-5") {
                return m.idx;
            }
        }
    }
    let is_muse_alias = bare.contains("muse-glimmer") || bare.contains("muse_glimmer");
    if is_muse_alias {
        for m in models {
            let mid = m.model_id.to_ascii_lowercase();
            if mid.contains("muse-glimmer") || mid.contains("muse_glimmer") {
                return m.idx;
            }
        }
    }
    // 3. Fallback to primary model (index 0) for OpenAI clients sending arbitrary model names
    0
}

const DEFAULT_FLAT_KV_SLOT_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB per flat-KV slot
const MIN_FLAT_KV_MAX_SEQ: usize = 16_384;

fn resolve_flat_kv_budget_bytes() -> usize {
    std::env::var("SINTER_FLAT_KV_MAX_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&b| b >= 256 * 1024 * 1024)
        .unwrap_or(DEFAULT_FLAT_KV_SLOT_BUDGET_BYTES)
}

/// Cap flat-KV engines (`Dense`, `StandardMoe`) so passing `--max-seq 1048576` for paged-KV
/// primary models (Qwen4) never allocates 25+ GB of zeroed flat KV buffers per slot on alt models
/// like Muse Glimmer 1.5 30B (52L × 2 × 264 MB = 27.5 GB at 1M vs <= 4 GB at ~155k).
fn bounded_flat_kv_max_seq(
    requested_max_seq: usize,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_int8: bool,
    kv_q4: bool,
    budget_bytes: usize,
) -> usize {
    if requested_max_seq <= MIN_FLAT_KV_MAX_SEQ || num_layers == 0 || num_kv_heads == 0 || head_dim == 0 {
        return requested_max_seq;
    }
    let bytes_per_head_tok = if kv_q4 {
        head_dim / 2 + head_dim / 8
    } else if kv_int8 {
        head_dim + 4
    } else {
        head_dim * 2
    };
    let bytes_per_tok = 2usize
        .saturating_mul(num_layers)
        .saturating_mul(num_kv_heads)
        .saturating_mul(bytes_per_head_tok);
    if bytes_per_tok == 0 {
        return requested_max_seq;
    }
    let raw_cap = budget_bytes / bytes_per_tok;
    // Align down to 4096-token pages (keeping at least MIN_FLAT_KV_MAX_SEQ).
    let aligned = (raw_cap / 4096) * 4096;
    let effective_cap = aligned.max(MIN_FLAT_KV_MAX_SEQ);
    requested_max_seq.min(effective_cap)
}

const ACTIVE_MODEL_NONE: usize = usize::MAX;

struct StatusMetrics {
    initializing: AtomicBool,
    load_failed: AtomicBool,
    loaded: AtomicBool,
    vision_loaded: AtomicBool,
    metal3_backend: AtomicBool,
    weight_bytes: AtomicU64,
    prefix_cache_entries: AtomicUsize,
    prefix_cache_bytes: AtomicU64,
    disk_prefix_cache_hits: AtomicU64,
    last_activity_epoch_ms: AtomicU64,
    requests_served: AtomicU64,
    active_requests: AtomicUsize,
    max_batch: usize,
    idle_unload_override_secs: AtomicU64,
    residency_pinned: AtomicBool,
    active_model_idx: AtomicUsize,
    media_warm: AtomicBool,
}

impl StatusMetrics {
    fn active_model_idx_opt(&self) -> Option<usize> {
        if !self.loaded.load(Ordering::Relaxed) {
            return None;
        }
        let idx = self.active_model_idx.load(Ordering::Relaxed);
        if idx == ACTIVE_MODEL_NONE {
            None
        } else {
            Some(idx)
        }
    }
}

/// Canonical `LoadModel` transition helper shared between the GPU worker loop and unit tests.
/// Ensures rollback safety: if loading the target model fails after unloading the previous model,
/// `loaded_model_idx`, `active_model_idx`, `loaded`, and `residency_pinned` remain strictly
/// consistent (`None` / `false`), never pointing to a nonexistent or unloaded model.
#[allow(clippy::too_many_arguments)]
fn execute_load_model_cmd<E, U, L>(
    eng_slot: &mut Option<E>,
    loaded_model_idx: &mut Option<usize>,
    target_idx: usize,
    pin_hot: Option<bool>,
    idle_override: Option<u64>,
    metrics: &StatusMetrics,
    mut unload_fn: U,
    mut load_fn: L,
) -> Result<(bool, u64), String>
where
    U: FnMut(&mut Option<E>, &mut Option<usize>),
    L: FnMut(&mut Option<E>, usize) -> Result<(), String>,
{
    if let Some(secs) = idle_override {
        metrics
            .idle_unload_override_secs
            .store(secs, Ordering::Relaxed);
    }
    let already_loaded = eng_slot.is_some() && *loaded_model_idx == Some(target_idx);
    let t0 = Instant::now();
    if already_loaded {
        if let Some(pin) = pin_hot {
            metrics.residency_pinned.store(pin, Ordering::Relaxed);
        }
        return Ok((true, 0u64));
    }
    if eng_slot.is_some() || loaded_model_idx.is_some() {
        unload_fn(eng_slot, loaded_model_idx);
    }
    *loaded_model_idx = None;
    metrics.loaded.store(false, Ordering::Relaxed);
    metrics
        .active_model_idx
        .store(ACTIVE_MODEL_NONE, Ordering::Relaxed);
    metrics.residency_pinned.store(false, Ordering::Relaxed);

    match load_fn(eng_slot, target_idx) {
        Ok(()) => {
            *loaded_model_idx = Some(target_idx);
            metrics
                .active_model_idx
                .store(target_idx, Ordering::Relaxed);
            metrics.loaded.store(true, Ordering::Relaxed);
            metrics.load_failed.store(false, Ordering::Release);
            if let Some(pin) = pin_hot {
                metrics.residency_pinned.store(pin, Ordering::Relaxed);
            }
            Ok((false, t0.elapsed().as_millis() as u64))
        }
        Err(e) => {
            *eng_slot = None;
            *loaded_model_idx = None;
            metrics
                .active_model_idx
                .store(ACTIVE_MODEL_NONE, Ordering::Relaxed);
            metrics.loaded.store(false, Ordering::Relaxed);
            metrics.residency_pinned.store(false, Ordering::Relaxed);
            Err(e)
        }
    }
}

/// Canonical `HoldGpu` handoff transition helper shared between the GPU worker loop and unit tests.
/// Clears `loaded_model_idx`, `active_model_idx`, `loaded`, and `residency_pinned` before notifying
/// the media caller, waits for GPU release (after media weights are unloaded), and cleanly restores
/// a hot-pinned model (or stays cleanly unloaded/unpinned if restore fails or model was not pinned).
fn execute_hold_gpu_cmd<E, U, N, W, L>(
    eng_slot: &mut Option<E>,
    loaded_model_idx: &mut Option<usize>,
    metrics: &StatusMetrics,
    mut unload_fn: U,
    notify_unloaded_fn: N,
    wait_release_fn: W,
    mut reload_fn: L,
) where
    U: FnMut(&mut Option<E>, &mut Option<usize>),
    N: FnOnce(),
    W: FnOnce(),
    L: FnMut(&mut Option<E>, usize) -> Result<(), String>,
{
    let prev_idx = *loaded_model_idx;
    let was_pinned = metrics.loaded.load(Ordering::Relaxed)
        && metrics.residency_pinned.load(Ordering::Relaxed);

    unload_fn(eng_slot, loaded_model_idx);
    *loaded_model_idx = None;
    metrics
        .active_model_idx
        .store(ACTIVE_MODEL_NONE, Ordering::Relaxed);
    metrics.loaded.store(false, Ordering::Relaxed);
    metrics.residency_pinned.store(false, Ordering::Relaxed);

    notify_unloaded_fn();
    wait_release_fn();

    if was_pinned {
        if let Some(idx) = prev_idx {
            match reload_fn(eng_slot, idx) {
                Ok(()) => {
                    *loaded_model_idx = Some(idx);
                    metrics.active_model_idx.store(idx, Ordering::Relaxed);
                    metrics.loaded.store(true, Ordering::Relaxed);
                    metrics.residency_pinned.store(true, Ordering::Relaxed);
                }
                Err(e) => {
                    eprintln!(
                        "[sinter/media] Failed restoring hot-pinned model idx={idx} after GPU handoff: {e}"
                    );
                    *eng_slot = None;
                    *loaded_model_idx = None;
                    metrics
                        .active_model_idx
                        .store(ACTIVE_MODEL_NONE, Ordering::Relaxed);
                    metrics.loaded.store(false, Ordering::Relaxed);
                    metrics.residency_pinned.store(false, Ordering::Relaxed);
                }
            }
        }
    }
}

#[derive(Clone)]
struct AppState {
    model_id: String,
    models: Arc<std::sync::RwLock<Vec<RegisteredModel>>>,
    no_vision: bool,
    cfg_max_batch: usize,
    chat_format: ChatFormat,
    thinking_default: bool,
    #[allow(dead_code)]
    is_qwen_thinking_model: bool,
    default_speculative: bool,
    default_system_prompt: Option<String>,
    default_presence_penalty: Option<f32>,
    default_frequency_penalty: Option<f32>,
    default_thinking_budget: Option<usize>,
    vision_capable: bool,
    prefill_chunk: usize,
    pub ui_friendly: bool,
    pub kv_int8: bool,
    pub kv_q4: bool,
    max_seq: usize,
    ranked_compaction: RankedCompactionConfig,
    main_is_dense: bool,
    judge_sidecar: Option<DenseSidecarClient>,
    embed_sidecar: Option<DenseSidecarClient>,
    dictation_sidecar: Option<DictationSidecarClient>,
    media_backend: Option<crate::media::MediaBackendConfig>,
    media_gpu_lock: Arc<tokio::sync::Mutex<()>>,
    active_media_job: crate::media::ActiveMediaJobSlot,
    media_models_cache: Arc<tokio::sync::RwLock<(Option<Instant>, crate::media::MediaCatalogSnapshot)>>,
    device_profile: Option<crate::device::DeviceProfile>,
    tokenizer: Arc<QwenTokenizer>,
    worker_tx: std_mpsc::Sender<WorkerCmd>,
    metrics: Arc<StatusMetrics>,
    enclave: Arc<EnclaveRuntime>,
}

impl AppState {
    fn resolve_model(&self, req_model: Option<&str>) -> RegisteredModel {
        let guard = self.models.read().unwrap_or_else(|e| e.into_inner());
        let idx = match_registered_model_idx(&guard, req_model);
        guard[idx].clone()
    }

    fn active_model_snapshot(&self) -> RegisteredModel {
        let guard = self.models.read().unwrap_or_else(|e| e.into_inner());
        let idx = self
            .metrics
            .active_model_idx_opt()
            .unwrap_or(0)
            .min(guard.len().saturating_sub(1));
        guard[idx].clone()
    }

    fn effective_idle_unload_secs(&self) -> u64 {
        self.metrics.idle_unload_override_secs.load(Ordering::Relaxed)
    }

    fn current_residency(&self) -> &'static str {
        if !self.metrics.loaded.load(Ordering::Relaxed) {
            "cold"
        } else if self.metrics.residency_pinned.load(Ordering::Relaxed) {
            "hot"
        } else {
            "warm"
        }
    }

    fn working_set_bytes(&self) -> u64 {
        self.device_profile
            .as_ref()
            .map(|d| (d.working_set_mb as u64) * 1024 * 1024)
            .unwrap_or(64_u64 * 1024 * 1024 * 1024)
    }

    fn ensure_registered_model(
        &self,
        model_id: &str,
        model_dir: &std::path::Path,
    ) -> Result<RegisteredModel, String> {
        {
            let guard = self.models.read().unwrap_or_else(|e| e.into_inner());
            for m in guard.iter() {
                if m.model_id.eq_ignore_ascii_case(model_id) || m.model_dir == model_dir {
                    return Ok(m.clone());
                }
            }
        }
        let tok = Arc::new(QwenTokenizer::load(model_dir)?);
        let cf = detect_chat_format(model_dir);
        let td = detect_thinking_default(model_dir, cf);
        let is_qwen = matches!(
            detect_model_family(model_dir),
            Ok(ModelFamily::Qwen4Moe(_) | ModelFamily::HybridMoe(_))
        );
        let vis = !self.no_vision
            && crate::vision::discover_qwen4_vision_path(model_dir).is_some();
        let mb = self.cfg_max_batch.clamp(1, max_supported_batch_for_dir(model_dir));
        let mut guard = self.models.write().unwrap_or_else(|e| e.into_inner());
        for m in guard.iter() {
            if m.model_id.eq_ignore_ascii_case(model_id) || m.model_dir == model_dir {
                return Ok(m.clone());
            }
        }
        let idx = guard.len();
        let entry = RegisteredModel {
            idx,
            model_id: model_id.to_string(),
            model_dir: model_dir.to_path_buf(),
            tokenizer: tok,
            chat_format: cf,
            thinking_default: td,
            is_qwen_thinking_model: is_qwen,
            vision_capable: vis,
            max_batch: mb,
        };
        eprintln!(
            "[sinter] Dynamically registered model #{idx}: {} ({})",
            entry.model_id,
            entry.model_dir.display()
        );
        guard.push(entry.clone());
        Ok(entry)
    }
}

struct GenerateJob {
    model_idx: usize,
    prompt_tokens: Vec<u32>,
    images: Vec<Vec<u8>>,
    cache_breakpoints: Vec<usize>,
    max_tokens: usize,
    sampling: SamplingParams,
    stop_sequences: Vec<String>,
    started_in_thinking: bool,
    thinking_budget: Option<usize>,
    speculative: bool,
    schema_guard: Option<JsonSchemaGuard>,
    tool_guard: Option<ToolCallGuard>,
    event_tx: mpsc::UnboundedSender<GenEvent>,
}

enum WorkerCmd {
    Generate(GenerateJob),
    Score(ScoreJob),
    Embed(EmbedJob),
    QsaSalience {
        spans: Vec<(usize, usize)>,
        reply_tx: oneshot::Sender<Option<Vec<f32>>>,
    },
    Unload(oneshot::Sender<u64>),
    HoldGpu {
        unloaded: oneshot::Sender<u64>,
        release: oneshot::Receiver<()>,
    },
    Warmup(oneshot::Sender<Result<(bool, u64), String>>),
    LoadModel {
        model_idx: usize,
        pin_hot: Option<bool>,
        idle_unload_secs: Option<u64>,
        reply_tx: oneshot::Sender<Result<(bool, u64), String>>,
    },
}

enum GenEvent {
    Delta {
        reasoning: String,
        content: String,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        cached_tokens: usize,
        cache_creation_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tok_s: f64,
        spec_drafted: usize,
        spec_accepted: usize,
    },
    Error(String),
}

fn emit_gen_event(tx: &mpsc::UnboundedSender<GenEvent>, event: GenEvent) -> bool {
    match tx.send(event) {
        Ok(()) => true,
        Err(mpsc::error::SendError(GenEvent::Error(msg))) => {
            eprintln!("[sinter] Inference error (client already disconnected): {msg}");
            false
        }
        Err(_) => false,
    }
}

fn emit_sse_event(tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, ev: Event) -> bool {
    tx.send(Ok(ev)).is_ok()
}

fn deliver_reply<T>(tx: oneshot::Sender<T>, val: T, label: &str) {
    if tx.send(val).is_err() {
        eprintln!("[sinter] Caller disconnected before receiving {label} reply");
    }
}

fn deliver_sync_ready(tx: &std_mpsc::SyncSender<Result<(), String>>, val: Result<(), String>) {
    if let Err(err) = tx.send(val) {
        eprintln!("[sinter] Sidecar readiness receiver dropped before delivery: {err:?}");
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn gen_req_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{n}", now_unix_ms())
}

/// Query macOS physical memory footprint (`ri_phys_footprint`) for this process via `proc_pid_rusage`.
pub fn current_phys_footprint_bytes() -> u64 {
    // RUSAGE_INFO_V4 = 4, struct rusage_info_v4 is 296 bytes; ri_phys_footprint is at byte offset 72 (u64).
    const RUSAGE_INFO_V4: i32 = 4;
    unsafe extern "C" {
        fn getpid() -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u8) -> i32;
    }
    let mut buf = [0u8; 512];
    let rc = unsafe { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, buf.as_mut_ptr()) };
    if rc == 0 {
        u64::from_ne_bytes(buf[72..80].try_into().unwrap_or([0; 8]))
    } else {
        0
    }
}

fn check_stop_suffix(text: &str, stops: &[String]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(s.as_str()) {
            earliest = Some(match earliest {
                Some(cur) => cur.min(pos),
                None => pos,
            });
        }
    }
    earliest
}

const INTERLEAVE_QUANTUM: usize = 16;
const INTERLEAVE_PREFILL_CHUNK: usize = 256;

struct ActiveSlot {
    slot_id: usize,
    job: GenerateJob,
    vision_hash: u64,
    prompt_len: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    max_gen: usize,
    apply_rep: bool,
    sampler: Sampler,
    generated_ids: Vec<u32>,
    think_tokens_used: usize,
    thinking_tokens_start: usize,
    content_tokens_start: usize,
    thinking_loop_detected: bool,
    has_non_empty_content: bool,
    splitter: StreamTextSplitter,
    content_line_tracker: ContentLineLoopTracker,
    full_content_so_far: String,
    schema_guard: Option<JsonSchemaGuard>,
    tool_guard: Option<ToolCallGuard>,
    drafter: RequestDrafter,
    prompt_lookup: PromptLookup,
    eco: crate::mtp::EcoSpecEstimator,
    df_ctrl: crate::qwen4::Dflash2AdaptiveController,
    tage_bank: crate::trellis_spec::TageSuffixBank,
    trellis_ctrl: crate::trellis_spec::BellmanTreeController,
    prefetched_df: Option<(u32, Vec<u32>, Vec<f32>, f64)>,
    mtp_vocab_limit: u32,
    /// Last emitted token (already sent to client, waiting to be fed into the next decode step).
    next_tok: u32,
    ttft_ms: f64,
    decode_t0: Instant,
    finish_reason: String,
    client_disconnected: bool,
    spec_drafted: usize,
    spec_accepted: usize,
    done: bool,
}

/// Alibaba Qwen team's recommended `presence_penalty` for Qwen4 / Qwen3.5 / Qwen3.6
/// at `temperature > 0.0` (both thinking and non-thinking chat) to prevent degenerate
/// repetition loops.
const QWEN_DEFAULT_PRESENCE_PENALTY: f32 = 1.5;

/// Conservative degenerate repetition-loop detector parameters:
/// - Short-period exact loops (`period = 1` x 16, `2..=3` x 12, `4..=11` x 8): catches `"……"`,
///   `"再见"`, and short phrase lock-ins quickly in both `<think>` and visible `content`.
/// - Inside `<think>` (all temperatures, including greedy `temp=0` coding-agent sessions):
///   also triggers on 5 consecutive identical blocks of `8..=15`, 4 consecutive identical blocks
///   of `16..=256`, or 16 consecutive templated/counter-incrementing blocks (`>= 80%` identical
///   token slots across `6..=64`). Forces a clean `</think>` close so the model emits an answer.
/// - Outside `<think>` (visible `content`, all temperatures):
///   triggers on exact loops (`1..=256`), 16 consecutive templated/counter-incrementing token or
///   digit-normalized line repeats (stops `"第1条：见官网 ... 第24000条：见官网"` on line 16),
///   2-template line alternation (`>= 24/28` non-empty lines), or low-entropy trigram collapse
///   (`<= 14` unique 3-grams over the trailing 192 content tokens, catching non-periodic
///   `"……再见……再见！……"` soup). Cleanly stops generation with `finish_reason: "length"`.
const SHORT_LOOP_P1_REPEATS: usize = 16;
const SHORT_LOOP_P2_3_REPEATS: usize = 12;
const SHORT_LOOP_P4_11_REPEATS: usize = 8;

const THINKING_LOOP_SHORT_MIN_BLOCK: usize = 8;
const THINKING_LOOP_SHORT_REPEATS: usize = 5;
const THINKING_LOOP_MIN_BLOCK: usize = 16;
const THINKING_LOOP_MAX_BLOCK: usize = 256;
const THINKING_LOOP_REPEATS: usize = 4;

const CONTENT_LOOP_MIN_BLOCK: usize = 12;
const CONTENT_LOOP_MAX_BLOCK: usize = 256;
const CONTENT_LOOP_REPEATS: usize = 5;

const TEMPLATED_LOOP_MIN_BLOCK: usize = 6;
const TEMPLATED_LOOP_MAX_BLOCK: usize = 64;
const TEMPLATED_LOOP_REPEATS: usize = 16;

const TRIGRAM_COLLAPSE_WINDOW: usize = 192;
const TRIGRAM_COLLAPSE_MAX_UNIQUE: usize = 14;

const LINE_TEMPLATE_CONSECUTIVE_LIMIT: usize = 16;
const LINE_TEMPLATE_WINDOW: usize = 28;
const LINE_TEMPLATE_TOP2_LIMIT: usize = 24;

/// Tracks completed non-empty lines of visible `content` after digit-normalization (`\d+` -> `#`)
/// to detect variable-length templated/counter-incrementing loops (e.g. 24,000 lines of
/// `"第XX条：见官网"`) and alternating 2-line collapse (`"……"` / `"再见"`).
#[derive(Default)]
struct ContentLineLoopTracker {
    partial: String,
    recent_hashes: VecDeque<u64>,
}

impl ContentLineLoopTracker {
    fn reset(&mut self) {
        self.partial.clear();
        self.recent_hashes.clear();
    }

    /// Normalize a completed line by trimming whitespace and collapsing contiguous ASCII or
    /// full-width digit runs (`0-9`, `０-９`) into `#`, returning `None` for blank or tiny
    /// single-character structural delimiters (e.g. `{`, `}`, `]`).
    fn normalize_line_hash(line: &str) -> Option<u64> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut norm = String::with_capacity(trimmed.len().min(256));
        let mut in_digits = false;
        let mut char_count = 0usize;
        for ch in trimmed.chars() {
            let is_digit = ch.is_ascii_digit() || ('０'..='９').contains(&ch);
            if is_digit {
                if !in_digits {
                    norm.push('#');
                    char_count += 1;
                    in_digits = true;
                }
            } else {
                in_digits = false;
                norm.push(ch);
                char_count += 1;
            }
            if char_count >= 256 {
                break;
            }
        }
        // Ignore single-character structural punctuation (`{`, `}`, `[`, `]`, `,`, `;`)
        // and pure markdown fence delimiters (` ``` `, `---`).
        if char_count < 2
            || norm.chars().all(|c| matches!(c, '`' | '-' | '=' | '*' | '_' | ' ' | '\t'))
        {
            return None;
        }
        // Deterministic 64-bit FNV-1a hash
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in norm.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Some(h)
    }

    /// Feed incremental visible `content` text; returns `true` when a degenerate line-template
    /// loop is detected.
    fn feed(&mut self, delta: &str) -> bool {
        let mut triggered = false;
        for ch in delta.chars() {
            if ch == '\n' {
                if let Some(h) = Self::normalize_line_hash(&self.partial) {
                    if self.recent_hashes.len() >= LINE_TEMPLATE_WINDOW {
                        self.recent_hashes.pop_front();
                    }
                    self.recent_hashes.push_back(h);
                    if self.is_looping() {
                        triggered = true;
                    }
                }
                self.partial.clear();
            } else if self.partial.len() < 512 {
                self.partial.push(ch);
            }
        }
        triggered
    }

    fn is_looping(&self) -> bool {
        let len = self.recent_hashes.len();
        if len >= LINE_TEMPLATE_CONSECUTIVE_LIMIT {
            let last = self.recent_hashes[len - 1];
            let mut consec = 1usize;
            for i in (0..len - 1).rev() {
                if self.recent_hashes[i] == last {
                    consec += 1;
                    if consec >= LINE_TEMPLATE_CONSECUTIVE_LIMIT {
                        return true;
                    }
                } else {
                    break;
                }
            }
        }
        if len >= LINE_TEMPLATE_WINDOW {
            let mut counts: Vec<(u64, usize)> = Vec::with_capacity(16);
            for &h in &self.recent_hashes {
                if let Some(entry) = counts.iter_mut().find(|(k, _)| *k == h) {
                    entry.1 += 1;
                } else {
                    counts.push((h, 1));
                }
            }
            counts.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            let top2 = counts.iter().take(2).map(|&(_, c)| c).sum::<usize>();
            if top2 >= LINE_TEMPLATE_TOP2_LIMIT {
                return true;
            }
        }
        false
    }
}

fn resolve_presence_penalty(
    req_presence: Option<f32>,
    req_repetition: Option<f32>,
    req_frequency: Option<f32>,
    server_default: Option<f32>,
    temperature: f32,
    _started_in_thinking: bool,
    #[allow(dead_code)]
    is_qwen_thinking_model: bool,
) -> f32 {
    if let Some(p) = req_presence {
        return p;
    }
    // Greedy (`temp <= 1e-5`) MUST stay 100% lossless exact parity unless the caller
    // explicitly passed `presence_penalty` in the request.
    if temperature <= 1e-5 {
        return 0.0;
    }
    if let Some(p) = server_default {
        return p;
    }
    if is_qwen_thinking_model && req_repetition.is_none() && req_frequency.is_none() {
        return QWEN_DEFAULT_PRESENCE_PENALTY;
    }
    0.0
}

fn resolve_frequency_penalty(
    req_frequency: Option<f32>,
    server_default: Option<f32>,
    temperature: f32,
) -> f32 {
    if let Some(f) = req_frequency {
        return f;
    }
    if temperature <= 1e-5 {
        return 0.0;
    }
    server_default.unwrap_or(0.0)
}

fn resolve_thinking_budget(
    req_top_level: Option<usize>,
    req_nested: Option<usize>,
    server_default: Option<usize>,
) -> Option<usize> {
    req_top_level.or(req_nested).or(server_default)
}

/// Map OpenAI `reasoning_effort` (`"none" | "minimal" | "low" | "medium" | "high" | "xhigh"`)
/// into `(enable_thinking_override, thinking_budget_override)`.
/// Explicit `enable_thinking` or `thinking_budget` in the request always takes precedence.
fn resolve_reasoning_effort(effort: Option<&str>) -> (Option<bool>, Option<usize>) {
    let Some(raw) = effort else {
        return (None, None);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" | "minimal" => (Some(false), Some(0)),
        "low" => (Some(true), Some(1024)),
        "medium" => (Some(true), Some(4096)),
        "high" | "xhigh" | "max" => (Some(true), None),
        _ => (None, None),
    }
}

/// Reserve room for `</think>` + a visible final answer so thinking never exhausts `max_tokens`
/// and returns an empty `content: ""`. Preserves explicit `Some(0)` and leaves non-thinking
/// turns untouched.
fn clamp_thinking_budget_for_max_tokens(
    budget: Option<usize>,
    max_tokens: usize,
    started_in_thinking: bool,
) -> Option<usize> {
    if !started_in_thinking {
        return budget;
    }
    if budget == Some(0) {
        return Some(0);
    }
    let reserve = (max_tokens / 4).clamp(16, 512);
    let max_safe = max_tokens.saturating_sub(reserve);
    match budget {
        Some(b) => Some(b.min(max_safe)),
        None => Some(max_safe),
    }
}

fn should_detect_thinking_loop(in_thinking: bool, _temperature: f32) -> bool {
    in_thinking
}

fn has_consecutive_identical_blocks(
    tokens: &[u32],
    min_block: usize,
    max_block: usize,
    repeats: usize,
) -> bool {
    let n = tokens.len();
    if repeats < 2 || n < min_block * repeats {
        return false;
    }
    let max_p = (n / repeats).min(max_block);
    let last = tokens[n - 1];
    'period: for p in min_block..=max_p {
        for r in 1..repeats {
            if tokens[n - 1 - r * p] != last {
                continue 'period;
            }
        }
        let tail = &tokens[n - p..n];
        let mut all_match = true;
        for r in 1..repeats {
            let blk = &tokens[n - (r + 1) * p..n - r * p];
            if blk != tail {
                all_match = false;
                break;
            }
        }
        if all_match {
            return true;
        }
    }
    false
}

fn has_short_period_loop(tokens: &[u32]) -> bool {
    has_consecutive_identical_blocks(tokens, 1, 1, SHORT_LOOP_P1_REPEATS)
        || has_consecutive_identical_blocks(tokens, 2, 3, SHORT_LOOP_P2_3_REPEATS)
        || has_consecutive_identical_blocks(tokens, 4, 11, SHORT_LOOP_P4_11_REPEATS)
}

/// Detect fixed-stride templated / counter-incrementing loops (e.g. `"第101条：见官网\n"`
/// repeated 16+ times where 1-2 counter tokens change per block while `>= 80%` of token
/// positions stay identical across consecutive blocks).
fn has_templated_periodic_blocks(
    tokens: &[u32],
    min_block: usize,
    max_block: usize,
    repeats: usize,
) -> bool {
    let n = tokens.len();
    if repeats < 4 || n < min_block * repeats {
        return false;
    }
    let max_p = (n / repeats).min(max_block);
    let last = tokens[n - 1];
    let prev1 = tokens[n - 2];
    'period: for p in min_block..=max_p {
        // Fast prefilter: at least one of the last 2 positions must match across >= repeats - 2 blocks
        let mut last_hits = 1usize;
        let mut prev_hits = 1usize;
        for r in 1..repeats {
            if tokens[n - 1 - r * p] == last {
                last_hits += 1;
            }
            if tokens[n - 2 - r * p] == prev1 {
                prev_hits += 1;
            }
        }
        if last_hits + 2 < repeats && prev_hits + 2 < repeats {
            continue 'period;
        }
        let base = n - repeats * p;
        let tail = &tokens[n - p..n];
        let mut stable_slots = 0usize;
        let min_stable = (p * 4 + 4) / 5; // >= 80% of slots match tail across >= repeats - 1 blocks
        let max_unstable = p - min_stable;
        let mut unstable = 0usize;
        for j in 0..p {
            let t_tok = tail[j];
            let mut matches = 1usize;
            for r in 0..(repeats - 1) {
                if tokens[base + r * p + j] == t_tok {
                    matches += 1;
                }
            }
            if matches + 1 >= repeats {
                stable_slots += 1;
            } else {
                unstable += 1;
                if unstable > max_unstable {
                    continue 'period;
                }
            }
        }
        if stable_slots >= min_stable {
            return true;
        }
    }
    false
}

/// Detect non-periodic low-entropy repetition collapse (e.g. jittered `"……再见……再见！……"`
/// where token periods vary but the trailing 192 tokens collapse to `<= 14` unique 3-grams).
fn has_trigram_collapse(tokens: &[u32]) -> bool {
    if tokens.len() < TRIGRAM_COLLAPSE_WINDOW {
        return false;
    }
    let win = &tokens[tokens.len() - TRIGRAM_COLLAPSE_WINDOW..];
    let mut seen: std::collections::HashSet<(u32, u32, u32)> =
        std::collections::HashSet::with_capacity(TRIGRAM_COLLAPSE_MAX_UNIQUE + 4);
    for w in win.windows(3) {
        seen.insert((w[0], w[1], w[2]));
        if seen.len() > TRIGRAM_COLLAPSE_MAX_UNIQUE {
            return false;
        }
    }
    true
}

fn detect_thinking_repetition_loop(think_tokens: &[u32]) -> bool {
    has_short_period_loop(think_tokens)
        || has_consecutive_identical_blocks(
            think_tokens,
            THINKING_LOOP_SHORT_MIN_BLOCK,
            THINKING_LOOP_MIN_BLOCK - 1,
            THINKING_LOOP_SHORT_REPEATS,
        )
        || has_consecutive_identical_blocks(
            think_tokens,
            THINKING_LOOP_MIN_BLOCK,
            THINKING_LOOP_MAX_BLOCK,
            THINKING_LOOP_REPEATS,
        )
        || has_templated_periodic_blocks(
            think_tokens,
            TEMPLATED_LOOP_MIN_BLOCK,
            TEMPLATED_LOOP_MAX_BLOCK,
            TEMPLATED_LOOP_REPEATS,
        )
}

fn detect_content_repetition_loop(content_tokens: &[u32]) -> bool {
    has_short_period_loop(content_tokens)
        || has_consecutive_identical_blocks(
            content_tokens,
            CONTENT_LOOP_MIN_BLOCK,
            CONTENT_LOOP_MAX_BLOCK,
            CONTENT_LOOP_REPEATS,
        )
        || has_templated_periodic_blocks(
            content_tokens,
            TEMPLATED_LOOP_MIN_BLOCK,
            TEMPLATED_LOOP_MAX_BLOCK,
            TEMPLATED_LOOP_REPEATS,
        )
        || has_trigram_collapse(content_tokens)
}

fn should_require_post_think_content(
    in_thinking: bool,
    has_non_empty_content: bool,
    started_in_thinking: bool,
    think_tokens_used: usize,
) -> bool {
    !in_thinking && !has_non_empty_content && (started_in_thinking || think_tokens_used > 0)
}

fn draft_prefix_len_while_thinking<F>(
    drafts: &[u32],
    think_end_id: Option<u32>,
    eos_ids: &[u32],
    think_tokens_used: usize,
    budget: Option<usize>,
    mut is_non_whitespace: F,
) -> usize
where
    F: FnMut(u32) -> bool,
{
    let mut used = think_tokens_used;
    let mut saw_end = false;
    let mut saw_post_think_content = false;
    for (idx, &dt) in drafts.iter().enumerate() {
        if !saw_end {
            if think_end_id == Some(dt) {
                saw_end = true;
                continue;
            }
            if budget.is_some_and(|b| used >= b) {
                return idx;
            }
            used += 1;
        } else {
            if eos_ids.contains(&dt) && !saw_post_think_content {
                return idx;
            }
            if !saw_post_think_content && is_non_whitespace(dt) {
                saw_post_think_content = true;
            }
        }
    }
    drafts.len()
}

#[cfg(test)]
fn draft_seq_allowed_while_thinking<F>(
    drafts: &[u32],
    think_end_id: Option<u32>,
    eos_ids: &[u32],
    think_tokens_used: usize,
    budget: Option<usize>,
    is_non_whitespace: F,
) -> bool
where
    F: FnMut(u32) -> bool,
{
    draft_prefix_len_while_thinking(
        drafts,
        think_end_id,
        eos_ids,
        think_tokens_used,
        budget,
        is_non_whitespace,
    ) == drafts.len()
}

impl ActiveSlot {
    fn thinking_budget_exhausted(&self) -> bool {
        self.splitter.in_thinking()
            && self
                .job
                .thinking_budget
                .is_some_and(|budget| self.think_tokens_used >= budget)
    }

    fn should_force_think_end(&self) -> bool {
        self.splitter.in_thinking()
            && (self.thinking_budget_exhausted() || self.thinking_loop_detected)
    }

    /// True right after `</think>` closes (whether naturally, via `thinking_budget`, or via
    /// thinking-loop escape) until the model emits at least one non-whitespace visible content
    /// token (preventing reflexive empty EOS completions immediately after thinking).
    fn needs_post_think_content(&self) -> bool {
        should_require_post_think_content(
            self.splitter.in_thinking(),
            self.has_non_empty_content,
            self.job.started_in_thinking,
            self.think_tokens_used,
        )
    }

    fn has_active_guard(&self) -> bool {
        if self.splitter.in_thinking() {
            return self.thinking_loop_detected
                || self
                    .job
                    .thinking_budget
                    .is_some_and(|budget| self.think_tokens_used + 8 >= budget);
        }
        self.needs_post_think_content()
            || self.schema_guard.as_ref().is_some_and(|g| !g.is_done())
            || self.tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call())
    }

    fn constrain_token(
        &self,
        tok: u32,
        logits: &[f32],
        tokenizer: &QwenTokenizer,
        eos_ids: &[u32],
    ) -> u32 {
        if self.splitter.in_thinking() {
            if self.should_force_think_end() {
                if let Some(end_id) = tokenizer.think_end_id() {
                    return end_id;
                }
            }
            return tok;
        }
        if self.needs_post_think_content() && eos_ids.contains(&tok) {
            let end_id = tokenizer.think_end_id();
            let mut best_id = tok;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in logits.iter().enumerate() {
                let id = idx as u32;
                if v > best_val && !eos_ids.contains(&id) && end_id != Some(id) {
                    best_val = v;
                    best_id = id;
                }
            }
            return best_id;
        }
        if let Some(ref g) = self.schema_guard {
            if !g.is_done() {
                return g.constrain_token(tok, logits, tokenizer, eos_ids);
            }
        }
        if let Some(ref tg) = self.tool_guard {
            if tg.is_inside_tool_call() {
                return tg.constrain_token(tok, logits, tokenizer, eos_ids);
            }
        }
        tok
    }

    fn accepted_draft_prefix_len(
        &self,
        drafts: &[u32],
        tokenizer: &QwenTokenizer,
        eos_ids: &[u32],
    ) -> usize {
        if self.splitter.in_thinking() {
            if self.thinking_loop_detected {
                return 0;
            }
            let tool_start = tokenizer.tool_call_start_id();
            let mut lim = draft_prefix_len_while_thinking(
                drafts,
                tokenizer.think_end_id(),
                eos_ids,
                self.think_tokens_used,
                self.job.thinking_budget,
                |dt| {
                    tokenizer
                        .decode(&[dt], true)
                        .is_ok_and(|p| p.chars().any(|c| !c.is_whitespace()))
                },
            );
            // If the draft emits `<tool_call>` inside thinking (omitting `</think>`), stop the
            // speculative prefix right after it so `tool_guard` takes over immediately.
            if self.tool_guard.is_some() {
                if let Some(ts) = tool_start {
                    if let Some(pos) = drafts[..lim].iter().position(|&dt| dt == ts) {
                        lim = pos + 1;
                    }
                }
            }
            return lim;
        }
        if self.needs_post_think_content() {
            return 0;
        }
        let mut limit = drafts.len();
        if let Some(ref g) = self.schema_guard {
            if !g.is_done() {
                let mut sim = g.clone();
                for (idx, &dt) in drafts[..limit].iter().enumerate() {
                    if let Ok(piece) = tokenizer.decode(&[dt], true) {
                        if !piece.is_empty() && !sim.try_feed(&piece) {
                            limit = idx;
                            break;
                        }
                    }
                }
            }
        }
        if let Some(ref tg) = self.tool_guard {
            if limit > 0 {
                let mut sim = tg.clone();
                for (idx, &dt) in drafts[..limit].iter().enumerate() {
                    if let Some(piece) = ToolCallGuard::decode_token_piece(tokenizer, dt) {
                        if sim.is_inside_tool_call() && !sim.can_accept_inside(&piece) {
                            limit = idx;
                            break;
                        }
                        sim.feed(&piece);
                    }
                }
            }
        }
        limit
    }

    /// Emit a single verified token; returns true if this request is now finished.
    fn emit_verified(&mut self, tok: u32, eos_ids: &[u32], tokenizer: &QwenTokenizer) -> bool {
        if eos_ids.contains(&tok) {
            self.finish_reason = "stop".to_string();
            self.done = true;
            return true;
        }

        self.generated_ids.push(tok);
        self.drafter.push_token(tok);
        self.prompt_lookup.push_token(tok);
        let was_in_thinking = self.splitter.in_thinking();
        if was_in_thinking {
            self.think_tokens_used += 1;
        }
        let (r_delta, mut c_delta) = self.splitter.push(tokenizer, tok);
        let mut hit_stop = false;
        let mut hit_loop_stop = false;
        let now_in_thinking = self.splitter.in_thinking();
        if !was_in_thinking && now_in_thinking {
            self.thinking_tokens_start = self.generated_ids.len();
            self.thinking_loop_detected = false;
        } else if was_in_thinking && !now_in_thinking {
            self.thinking_loop_detected = false;
            self.content_tokens_start = self.generated_ids.len();
            self.content_line_tracker.reset();
        } else if should_detect_thinking_loop(now_in_thinking, self.job.sampling.temperature)
            && !self.thinking_loop_detected
            && detect_thinking_repetition_loop(&self.generated_ids[self.thinking_tokens_start..])
        {
            self.thinking_loop_detected = true;
            eprintln!(
                "[sinter] Detected degenerate thinking repetition loop after {} thinking tokens; forcing </think>.",
                self.think_tokens_used
            );
        } else if !now_in_thinking
            && detect_content_repetition_loop(&self.generated_ids[self.content_tokens_start..])
        {
            let content_len = self.generated_ids.len().saturating_sub(self.content_tokens_start);
            eprintln!(
                "[sinter] Detected degenerate output repetition loop after {content_len} content tokens; stopping with finish_reason=length."
            );
            hit_loop_stop = true;
        }

        if !c_delta.is_empty() {
            if !c_delta.trim().is_empty() {
                self.has_non_empty_content = true;
            }
            if !hit_stop && !hit_loop_stop && !now_in_thinking && self.content_line_tracker.feed(&c_delta) {
                let content_len = self.generated_ids.len().saturating_sub(self.content_tokens_start);
                eprintln!(
                    "[sinter] Detected templated output line repetition loop after {content_len} content tokens; stopping with finish_reason=length."
                );
                hit_loop_stop = true;
            }
            if let Some(ref mut g) = self.schema_guard {
                g.feed(&c_delta);
                if g.is_done() {
                    hit_stop = true;
                }
            }
            if let Some(ref mut tg) = self.tool_guard {
                tg.feed(&c_delta);
            }
        }
        if !self.job.stop_sequences.is_empty() && !c_delta.is_empty() {
            let prev_len = self.full_content_so_far.len();
            self.full_content_so_far.push_str(&c_delta);
            if let Some(stop_pos) = check_stop_suffix(&self.full_content_so_far, &self.job.stop_sequences) {
                c_delta = if stop_pos > prev_len {
                    self.full_content_so_far[prev_len..stop_pos].to_string()
                } else {
                    String::new()
                };
                hit_stop = true;
            }
        }

        if !r_delta.is_empty() || !c_delta.is_empty() {
            if self
                .job
                .event_tx
                .send(GenEvent::Delta {
                    reasoning: r_delta,
                    content: c_delta,
                })
                .is_err()
            {
                self.client_disconnected = true;
                self.done = true;
                return true;
            }
        }

        if hit_stop {
            self.finish_reason = "stop".to_string();
            self.done = true;
            return true;
        }
        if hit_loop_stop {
            self.finish_reason = "length".to_string();
            self.done = true;
            return true;
        }
        if self.generated_ids.len() >= self.max_gen {
            self.done = true;
            return true;
        }
        false
    }

    fn processed_tokens(&self, current_pos: usize) -> Vec<u32> {
        let processed_gen = current_pos.saturating_sub(self.prompt_len);
        let mut all_toks = Vec::with_capacity(self.prompt_len + processed_gen);
        all_toks.extend_from_slice(&self.job.prompt_tokens);
        all_toks.extend_from_slice(&self.generated_ids[..processed_gen.min(self.generated_ids.len())]);
        all_toks
    }
}

fn push_prefix_snapshot(
    cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
    snap: impl Into<Arc<StateSnapshot>>,
    is_sys: bool,
    metrics: &StatusMetrics,
) {
    let snap = snap.into();
    let mut pinned = is_sys;
    if let Some(pos) = cache.iter().position(|(s, _)| s.tokens == snap.tokens) {
        pinned |= cache[pos].1;
        cache.remove(pos);
    }
    let cap = if pinned { SYS_PREFIX_CACHE_SLOTS } else { PREFIX_CACHE_SLOTS };
    while cache.iter().filter(|(_, p)| *p == pinned).count() >= cap {
        if let Some(pos) = cache.iter().position(|(_, p)| *p == pinned) {
            cache.remove(pos);
        } else {
            break;
        }
    }
    cache.push_back((snap, pinned));
    let total_b: usize = cache.iter().map(|(s, _)| s.approx_bytes()).sum();
    metrics.prefix_cache_entries.store(cache.len(), Ordering::Relaxed);
    metrics.prefix_cache_bytes.store(total_b as u64, Ordering::Relaxed);
}

fn finalize_active_slot(
    mut slot: ActiveSlot,
    eng: &mut SinterEngine,
    prefix_cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
    session_bank: &mut SessionNgramBank,
    metrics: &StatusMetrics,
    enclave: &EnclaveRuntime,
) {
    let slot_id = slot.slot_id;
    let enclave_mode = enclave.config.enabled;
    if !enclave_mode {
        session_bank.push_slice(&slot.job.prompt_tokens);
        session_bank.push_slice(&slot.generated_ids);
    }

    if !slot.client_disconnected {
        let (r_rem, c_rem) = slot.splitter.flush();
        if !r_rem.is_empty() || !c_rem.is_empty() {
            emit_gen_event(&slot.job.event_tx, GenEvent::Delta {
                reasoning: r_rem,
                content: c_rem,
            });
        }

        // Cache post-turn state from this request's GPU slot for fast multi-turn conversations
        // (disabled in --privacy-enclave mode so no tenant KV state persists across requests).
        if !enclave_mode && !slot.generated_ids.is_empty() {
            let cur_pos = eng.slot_pos(slot.slot_id) as usize;
            if cur_pos < eng.max_seq().saturating_sub(16) {
                let all_toks = slot.processed_tokens(cur_pos);
                if all_toks.len() == cur_pos && all_toks.len() >= 8 {
                    if let Ok(mut snap) = eng.snapshot_slot(slot.slot_id, all_toks) {
                        if slot.vision_hash != 0 {
                            snap.set_vision_hash(slot.vision_hash);
                        }
                        push_prefix_snapshot(prefix_cache, snap, false, metrics);
                    }
                }
            }
        }

        let decode_secs = slot.decode_t0.elapsed().as_secs_f64();
        let decode_tok_s = CompletionTimings::compute_decode_tok_s(slot.generated_ids.len(), decode_secs);

        emit_gen_event(&slot.job.event_tx, GenEvent::Done {
            finish_reason: slot.finish_reason,
            prompt_tokens: slot.prompt_len,
            cached_tokens: slot.cached_tokens,
            cache_creation_tokens: slot.cache_creation_tokens,
            completion_tokens: slot.generated_ids.len(),
            ttft_ms: slot.ttft_ms,
            decode_tok_s,
            spec_drafted: slot.spec_drafted,
            spec_accepted: slot.spec_accepted,
        });
    }

    if enclave_mode {
        if let Err(e) = enclave.slot_tracker.mark_released_dirty(slot_id) {
            eprintln!("[sinter-enclave] slot {slot_id} dirty mark error: {e}");
        }
        if let Err(e) = eng.reset_slot(slot_id) {
            eprintln!("[sinter-enclave] slot {slot_id} zeroize error: {e}");
        } else if let Err(e) = enclave.slot_tracker.mark_zeroized(slot_id) {
            eprintln!("[sinter-enclave] slot {slot_id} zeroize tracker error: {e}");
        }
    }

    metrics.requests_served.fetch_add(1, Ordering::Relaxed);
}

fn compute_vision_hash(images: &[Vec<u8>]) -> u64 {
    if images.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, &(images.len() as u64).to_le_bytes());
    for img in images {
        mix(&mut h, &(img.len() as u64).to_le_bytes());
        mix(&mut h, img);
    }
    h | 1
}

fn expand_prompt_with_cached_image_runs(
    raw_prompt: &[u32],
    snap_tokens: &[u32],
    image_token_id: u32,
    expected_images: usize,
) -> Option<Vec<u32>> {
    expand_prompt_with_cached_image_runs_wrapped(
        raw_prompt,
        snap_tokens,
        image_token_id,
        0,
        0,
        false,
        expected_images,
    )
}

fn expand_prompt_with_cached_image_runs_wrapped(
    raw_prompt: &[u32],
    snap_tokens: &[u32],
    image_token_id: u32,
    start_token_id: u32,
    end_token_id: u32,
    wrap_on_expand: bool,
    expected_images: usize,
) -> Option<Vec<u32>> {
    // Extract contiguous run lengths of `image_token_id` in `snap_tokens`
    let mut run_lens = Vec::with_capacity(expected_images);
    let mut i = 0usize;
    while i < snap_tokens.len() {
        if snap_tokens[i] == image_token_id {
            let start = i;
            while i < snap_tokens.len() && snap_tokens[i] == image_token_id {
                i += 1;
            }
            run_lens.push(i - start);
        } else {
            i += 1;
        }
    }
    if run_lens.len() != expected_images {
        return None;
    }
    let mut expanded = Vec::with_capacity(raw_prompt.len() + run_lens.iter().sum::<usize>() + expected_images * 2);
    let mut img_i = 0usize;
    for &t in raw_prompt {
        if t == image_token_id && img_i < run_lens.len() {
            if wrap_on_expand && start_token_id != 0 {
                expanded.push(start_token_id);
            }
            expanded.resize(expanded.len() + run_lens[img_i], image_token_id);
            if wrap_on_expand && end_token_id != 0 {
                expanded.push(end_token_id);
            }
            img_i += 1;
        } else {
            expanded.push(t);
        }
    }
    if img_i != expected_images || expanded.len() <= snap_tokens.len() || !expanded.starts_with(snap_tokens) {
        return None;
    }
    Some(expanded)
}

/// Maximum token slice fed per GPU prefill call when checking for client disconnect.
/// Matches Qwen4's native `B=1024` prefill tile size so uncancelled throughput is unchanged,
/// while allowing mid-prefill Stop/Steer interrupts to abort cleanly between ~0.55s chunks
/// and checkpoint already-prefilled KV pages into the prefix cache.
const INTERRUPTIBLE_PREFILL_CHUNK: usize = 1024;

#[cfg_attr(not(test), allow(dead_code))]
fn prefill_range_interruptible<F>(
    tokens: &[u32],
    start: usize,
    end: usize,
    is_cancelled: &dyn Fn() -> bool,
    run_chunk: F,
) -> Result<Option<usize>, String>
where
    F: FnMut(&[u32]) -> Result<(), String>,
{
    prefill_range_interruptible_with_chunk(
        tokens,
        start,
        end,
        INTERRUPTIBLE_PREFILL_CHUNK,
        is_cancelled,
        run_chunk,
    )
}

#[cfg_attr(not(test), allow(dead_code))]
fn prefill_range_interruptible_with_chunk<F>(
    tokens: &[u32],
    start: usize,
    end: usize,
    chunk_size: usize,
    is_cancelled: &dyn Fn() -> bool,
    mut run_chunk: F,
) -> Result<Option<usize>, String>
where
    F: FnMut(&[u32]) -> Result<(), String>,
{
    let step = chunk_size.clamp(64, INTERRUPTIBLE_PREFILL_CHUNK);
    let mut cur = start;
    while cur < end {
        if is_cancelled() {
            return Ok(Some(cur));
        }
        let next = (cur + step).min(end);
        run_chunk(&tokens[cur..next])?;
        cur = next;
    }
    Ok(None)
}

struct PendingPrefillSlot {
    slot_id: usize,
    job: GenerateJob,
    req_t0: Instant,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    cursor: usize,
    prompt_len: usize,
    disk_sig: String,
    kv_page_bytes: usize,
}

enum BeginPrefillOutcome {
    Active(ActiveSlot),
    Prefilling(PendingPrefillSlot),
    Done,
}

/// Compute the next chunk slice bounds `(next_end, reached_breakpoint, is_last_of_prompt)` for
/// interleaved chunked prefill, respecting explicit `cache_breakpoints`.
fn prefill_step_bounds(
    cursor: usize,
    prompt_len: usize,
    cache_breakpoints: &[usize],
    chunk_limit: usize,
) -> (usize, Option<usize>, bool) {
    let bp_hit = cache_breakpoints
        .iter()
        .copied()
        .find(|&bp| bp > cursor && bp < prompt_len.saturating_sub(1));
    let limit = bp_hit.unwrap_or(prompt_len);
    let next_end = (cursor + chunk_limit.max(1)).min(limit).min(prompt_len);
    let reached_bp = bp_hit.filter(|&bp| next_end == bp);
    let is_last = next_end == prompt_len;
    (next_end, reached_bp, is_last)
}

#[allow(clippy::too_many_arguments)]
fn begin_job_into_slot(
    slot_id: usize,
    job: GenerateJob,
    eng: &mut SinterEngine,
    prefix_cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
    disk_cache: Option<&DiskPrefixCache>,
    model_id: &str,
    session_bank: &mut SessionNgramBank,
    tokenizer: &QwenTokenizer,
    metrics: &StatusMetrics,
    prefill_chunk: usize,
    enclave: &EnclaveRuntime,
) -> BeginPrefillOutcome {
    if job.event_tx.is_closed() {
        return BeginPrefillOutcome::Done;
    }
    if !job.images.is_empty() {
        return match admit_job_into_slot(
            slot_id,
            job,
            eng,
            prefix_cache,
            disk_cache,
            model_id,
            session_bank,
            tokenizer,
            metrics,
            prefill_chunk,
            enclave,
        ) {
            Some(slot) => BeginPrefillOutcome::Active(slot),
            None => BeginPrefillOutcome::Done,
        };
    }

    let req_t0 = Instant::now();
    let prompt_len = job.prompt_tokens.len();
    if prompt_len == 0 {
        emit_gen_event(&job.event_tx, GenEvent::Error("Empty prompt".into()));
        return BeginPrefillOutcome::Done;
    }
    if prompt_len >= eng.max_seq() {
        emit_gen_event(&job.event_tx, GenEvent::Error(format!(
            "Prompt length {prompt_len} exceeds max_seq {}",
            eng.max_seq()
        )));
        return BeginPrefillOutcome::Done;
    }
    if let Err(e) = eng.ensure_slot(slot_id) {
        emit_gen_event(&job.event_tx, GenEvent::Error(e));
        return BeginPrefillOutcome::Done;
    }

    let mut best_idx: Option<usize> = None;
    let mut best_len = 0usize;
    for (idx, (snap, _)) in prefix_cache.iter().enumerate() {
        let exact_ok = snap.tokens.len() == prompt_len && snap.exact_logits().is_some();
        if snap.vision_hash() == 0
            && (snap.tokens.len() < prompt_len || exact_ok)
            && snap.tokens.len() > best_len
            && job.prompt_tokens.starts_with(&snap.tokens)
        {
            best_len = snap.tokens.len();
            best_idx = Some(idx);
        }
    }

    let (disk_sig, kv_page_bytes) = if disk_cache.is_some() {
        eng.disk_cache_sig(model_id)
    } else {
        (String::new(), 0)
    };
    let mut disk_hit: Option<StateSnapshot> = None;
    if let Some(dc) = disk_cache {
        for &bp in job.cache_breakpoints.iter().rev() {
            if bp > best_len && bp < prompt_len {
                if let Some(snap) = dc.load(eng, &disk_sig, &job.prompt_tokens[..bp]) {
                    disk_hit = Some(snap);
                    break;
                }
            }
        }
    }

    let mut exact_logits_opt: Option<(Vec<f32>, u32, f32)> = None;
    let cached_tokens = if let Some(snap) = disk_hit {
        let n = snap.tokens.len();
        let restore_res = eng.restore_slot(slot_id, &snap);
        push_prefix_snapshot(prefix_cache, snap, true, metrics);
        metrics.disk_prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
        if let Err(e) = restore_res {
            emit_gen_event(&job.event_tx, GenEvent::Error(e));
            return BeginPrefillOutcome::Done;
        }
        n
    } else if let Some(idx) = best_idx {
        let (snap, pinned) = prefix_cache.remove(idx).unwrap();
        let n = snap.tokens.len();
        if n == prompt_len {
            if let Some((logits, argmax_idx, argmax_val)) = snap.exact_logits() {
                exact_logits_opt = Some((logits.to_vec(), argmax_idx, argmax_val));
            }
        }
        let restore_res = eng.restore_slot(slot_id, &snap);
        prefix_cache.push_back((snap, pinned));
        if let Err(e) = restore_res {
            emit_gen_event(&job.event_tx, GenEvent::Error(e));
            return BeginPrefillOutcome::Done;
        }
        n
    } else {
        if let Err(e) = eng.reset_slot(slot_id) {
            emit_gen_event(&job.event_tx, GenEvent::Error(e));
            return BeginPrefillOutcome::Done;
        }
        0
    };

    if let Some((logits_vec, first_argmax, first_val)) = exact_logits_opt {
        return match finish_prefill_and_emit_first(
            slot_id,
            job,
            req_t0,
            0,
            prompt_len,
            cached_tokens,
            0,
            Some((logits_vec, first_argmax, first_val)),
            first_argmax,
            first_val,
            eng,
            prefix_cache,
            session_bank,
            tokenizer,
            metrics,
            enclave,
        ) {
            Some(slot) => BeginPrefillOutcome::Active(slot),
            None => BeginPrefillOutcome::Done,
        };
    }

    BeginPrefillOutcome::Prefilling(PendingPrefillSlot {
        slot_id,
        job,
        req_t0,
        cached_tokens,
        cache_creation_tokens: 0,
        cursor: cached_tokens,
        prompt_len,
        disk_sig,
        kv_page_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn step_pending_prefill_slot(
    mut p: PendingPrefillSlot,
    eng: &mut SinterEngine,
    prefix_cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
    disk_cache: Option<&DiskPrefixCache>,
    session_bank: &mut SessionNgramBank,
    tokenizer: &QwenTokenizer,
    metrics: &StatusMetrics,
    chunk_limit: usize,
    enclave: &EnclaveRuntime,
) -> BeginPrefillOutcome {
    if p.job.event_tx.is_closed() {
        if enclave.config.enabled {
            if let Err(e) = eng.reset_slot(p.slot_id) {
                eprintln!("[sinter-enclave] slot {} prefill-abort zeroize error: {e}", p.slot_id);
            } else if let Err(e) = enclave.slot_tracker.mark_zeroized(p.slot_id) {
                eprintln!("[sinter-enclave] slot {} tracker error: {e}", p.slot_id);
            }
        } else if p.cursor > p.cached_tokens && p.cursor >= 8 {
            if let Ok(snap) =
                eng.snapshot_slot(p.slot_id, p.job.prompt_tokens[..p.cursor].to_vec())
            {
                push_prefix_snapshot(prefix_cache, snap, false, metrics);
            }
        }
        return BeginPrefillOutcome::Done;
    }

    let step = chunk_limit.clamp(64, INTERRUPTIBLE_PREFILL_CHUNK);
    let (next_end, reached_bp, is_last) =
        prefill_step_bounds(p.cursor, p.prompt_len, &p.job.cache_breakpoints, step);

    let res = eng.prefill_tokens_slot(
        p.slot_id,
        &p.job.prompt_tokens[p.cursor..next_end],
        is_last,
    );
    match res {
        Ok((first_argmax, first_val)) => {
            if let Some(bp) = reached_bp {
                if let Ok(snap) = eng.snapshot_slot(p.slot_id, p.job.prompt_tokens[..bp].to_vec()) {
                    let snap = Arc::new(snap);
                    if let Some(dc) = disk_cache {
                        dc.save(Arc::clone(&snap), &p.disk_sig, p.kv_page_bytes);
                    }
                    push_prefix_snapshot(prefix_cache, snap, true, metrics);
                }
                p.cache_creation_tokens += bp - p.cursor;
            }
            p.cursor = next_end;
            if is_last {
                match finish_prefill_and_emit_first(
                    p.slot_id,
                    p.job,
                    p.req_t0,
                    0,
                    p.prompt_len,
                    p.cached_tokens,
                    p.cache_creation_tokens,
                    None,
                    first_argmax,
                    first_val,
                    eng,
                    prefix_cache,
                    session_bank,
                    tokenizer,
                    metrics,
                    enclave,
                ) {
                    Some(slot) => BeginPrefillOutcome::Active(slot),
                    None => BeginPrefillOutcome::Done,
                }
            } else {
                BeginPrefillOutcome::Prefilling(p)
            }
        }
        Err(e) => {
            emit_gen_event(&p.job.event_tx, GenEvent::Error(e));
            BeginPrefillOutcome::Done
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_job_into_slot(
    slot_id: usize,
    mut job: GenerateJob,
    eng: &mut SinterEngine,
    prefix_cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
    disk_cache: Option<&DiskPrefixCache>,
    model_id: &str,
    session_bank: &mut SessionNgramBank,
    tokenizer: &QwenTokenizer,
    metrics: &StatusMetrics,
    prefill_chunk: usize,
    enclave: &EnclaveRuntime,
) -> Option<ActiveSlot> {
    if job.event_tx.is_closed() {
        return None;
    }
    let req_t0 = Instant::now();
    let mut prompt_len = job.prompt_tokens.len();
    let vision_hash = compute_vision_hash(&job.images);

    if prompt_len == 0 {
        emit_gen_event(&job.event_tx, GenEvent::Error("Empty prompt".into()));
        return None;
    }
    if prompt_len >= eng.max_seq() {
        emit_gen_event(&job.event_tx, GenEvent::Error(format!(
            "Prompt length {prompt_len} exceeds max_seq {}",
            eng.max_seq()
        )));
        return None;
    }

    if let Err(e) = eng.ensure_slot(slot_id) {
        emit_gen_event(&job.event_tx, GenEvent::Error(e));
        return None;
    }

    let (cached_tokens, cache_creation_tokens, exact_logits_opt, prefill_res) =
        if !job.images.is_empty() {
        if slot_id != 0 {
            emit_gen_event(&job.event_tx, GenEvent::Error(
                "Internal error: multimodal request must run on slot 0".into(),
            ));
            return None;
        }
        match eng {
            SinterEngine::Dense(dense) => {
                let Some(vcfg) = dense.vision.as_ref().map(|v| v.cfg.clone()) else {
                    emit_gen_event(&job.event_tx, GenEvent::Error(
                        "Vision tower is not loaded for this Dense model (configure [llm.vision] in ~/.config/sinter/models/<spec>.toml or pass --vision <dir>).".into(),
                    ));
                    return None;
                };
                let image_token_id = vcfg.image_token_id;
                let vis_start_id = vcfg.vision_start_token_id;
                let vis_end_id = vcfg.vision_end_token_id;
                let wrap_on_expand = vcfg.wrap_on_expand;
                let vis_out_dim = vcfg.out_hidden_size;

                let mut best_mm: Option<(usize, Vec<u32>)> = None;
                let mut best_mm_len = 0usize;
                for (idx, (snap, _)) in prefix_cache.iter().enumerate() {
                    if snap.vision_hash() == vision_hash && snap.tokens.len() > best_mm_len {
                        if let Some(exp) = expand_prompt_with_cached_image_runs_wrapped(
                            &job.prompt_tokens,
                            &snap.tokens,
                            image_token_id,
                            vis_start_id,
                            vis_end_id,
                            wrap_on_expand,
                            job.images.len(),
                        ) {
                            best_mm_len = snap.tokens.len();
                            best_mm = Some((idx, exp));
                        }
                    }
                }

                if let Some((mm_idx, expanded_tokens)) = best_mm {
                    if expanded_tokens.len() >= dense.max_seq {
                        emit_gen_event(&job.event_tx, GenEvent::Error(format!(
                            "Multimodal prompt length {} exceeds max_seq {}",
                            expanded_tokens.len(),
                            dense.max_seq
                        )));
                        return None;
                    }
                    let Some((snap, pinned)) = prefix_cache.remove(mm_idx) else {
                        emit_gen_event(&job.event_tx, GenEvent::Error("Prefix cache lookup failed".into()));
                        return None;
                    };
                    let cached_n = snap.tokens.len();
                    let restore_res = dense.restore_slot(0, &snap);
                    prefix_cache.push_back((snap, pinned));
                    if let Err(e) = restore_res {
                        emit_gen_event(&job.event_tx, GenEvent::Error(e));
                        return None;
                    }
                    job.prompt_tokens = expanded_tokens;
                    prompt_len = job.prompt_tokens.len();
                    let suffix = &job.prompt_tokens[cached_n..];
                    let res = dense.prefill_tokens(suffix, true);
                    (cached_n, 0usize, None, res)
                } else {
                    let mut encoded_imgs: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(job.images.len());
                    for (idx, img_bytes) in job.images.iter().enumerate() {
                        match dense.encode_image_bytes(img_bytes, crate::vision::DEFAULT_VISION_MAX_PIXELS) {
                            Ok(enc) => encoded_imgs.push(enc),
                            Err(e) => {
                                if let Err(send_err) = job.event_tx.send(GenEvent::Error(format!(
                                    "Failed encoding image #{}: {e}",
                                    idx + 1
                                ))) {
                                    eprintln!("[sinter] failed to deliver vision error: {send_err}");
                                }
                                return None;
                            }
                        }
                    }

                    let mut expanded_tokens: Vec<u32> = Vec::with_capacity(job.prompt_tokens.len() + 512 * encoded_imgs.len());
                    let mut vis_spans: Vec<(usize, usize, usize)> = Vec::new();
                    let mut img_cursor = 0usize;

                    for &tok in &job.prompt_tokens {
                        if tok == image_token_id && img_cursor < encoded_imgs.len() {
                            let (mh, mw, _) = &encoded_imgs[img_cursor];
                            let n_merged = (*mh) * (*mw);
                            if wrap_on_expand && vis_start_id != 0 {
                                expanded_tokens.push(vis_start_id);
                            }
                            for patch_i in 0..n_merged {
                                vis_spans.push((expanded_tokens.len(), img_cursor, patch_i));
                                expanded_tokens.push(image_token_id);
                            }
                            if wrap_on_expand && vis_end_id != 0 {
                                expanded_tokens.push(vis_end_id);
                            }
                            img_cursor += 1;
                        } else {
                            expanded_tokens.push(tok);
                        }
                    }

                    if expanded_tokens.len() >= dense.max_seq {
                        emit_gen_event(&job.event_tx, GenEvent::Error(format!(
                            "Multimodal prompt length {} (with {} vision tokens) exceeds max_seq {}",
                            expanded_tokens.len(),
                            vis_spans.len(),
                            dense.max_seq
                        )));
                        return None;
                    }
                    let vis_refs: Vec<(usize, &[f32])> = vis_spans
                        .iter()
                        .map(|&(pos, img_i, patch_i)| {
                            let off = patch_i * vis_out_dim;
                            (pos, &encoded_imgs[img_i].2[off..off + vis_out_dim])
                        })
                        .collect();

                    job.prompt_tokens = expanded_tokens;
                    prompt_len = job.prompt_tokens.len();
                    dense.reset_slot(0);
                    let res = dense.prefill_tokens_multimodal(&job.prompt_tokens, &vis_refs, true);
                    (0usize, 0usize, None, res)
                }
            }
            SinterEngine::Qwen4(q4) => {
        if !q4.has_vision() {
            emit_gen_event(&job.event_tx, GenEvent::Error(
                "Vision tower is not loaded (pass --vision <path-or-repo> or cache unsloth/Qwen4-35B-A3B-MLX-4bit).".into(),
            ));
            return None;
        }
        let Some(ref q4_vis) = q4.vision else {
            emit_gen_event(&job.event_tx, GenEvent::Error("Vision tower is not loaded".into()));
            return None;
        };
        let image_token_id = q4_vis.cfg.image_token_id;
        let vis_out_dim = q4_vis.cfg.out_hidden_size;

        // Fast multi-turn multimodal prefix cache hit: if the same image set is already cached,
        // skip ViT encoding completely, restore KV/DeltaNet/QSA + M-RoPE delta, and prefill ONLY the new text suffix!
        let mut best_mm: Option<(usize, Vec<u32>)> = None;
        let mut best_mm_len = 0usize;
        for (idx, (snap, _)) in prefix_cache.iter().enumerate() {
            if snap.vision_hash() == vision_hash && snap.tokens.len() > best_mm_len {
                if let Some(exp) = expand_prompt_with_cached_image_runs(
                    &job.prompt_tokens,
                    &snap.tokens,
                    image_token_id,
                    job.images.len(),
                ) {
                    best_mm_len = snap.tokens.len();
                    best_mm = Some((idx, exp));
                }
            }
        }

        if let Some((mm_idx, expanded_tokens)) = best_mm {
            if expanded_tokens.len() >= q4.max_seq {
                emit_gen_event(&job.event_tx, GenEvent::Error(format!(
                    "Multimodal prompt length {} exceeds max_seq {}",
                    expanded_tokens.len(),
                    q4.max_seq
                )));
                return None;
            }
            let (snap, pinned) = prefix_cache.remove(mm_idx).unwrap();
            let cached_n = snap.tokens.len();
            let rope_delta = snap.rope_pos_delta();
            let restore_res = q4.restore_slot(0, &snap);
            prefix_cache.push_back((snap, pinned));
            if let Err(e) = restore_res {
                emit_gen_event(&job.event_tx, GenEvent::Error(e));
                return None;
            }
            job.prompt_tokens = expanded_tokens;
            prompt_len = job.prompt_tokens.len();
            let ckpt = job
                .prompt_tokens
                .iter()
                .rposition(|&t| t == crate::tokenizer::EOS_IM_END)
                .map(|p| p + 1)
                .filter(|&p| p > cached_n && p < prompt_len);
            let res = if let Some(bp) = ckpt {
                let mrope_a: Vec<[u32; 3]> = (cached_n..bp)
                    .map(|p| {
                        let rp = (p as i32 + rope_delta).max(0) as u32;
                        [rp, rp, rp]
                    })
                    .collect();
                match q4.prefill_tokens_multimodal(&job.prompt_tokens[cached_n..bp], &[], &mrope_a, rope_delta, false) {
                    Ok(_) => {
                        let mut snap = q4.snapshot_state(job.prompt_tokens[..bp].to_vec());
                        snap.set_vision_hash(vision_hash);
                        push_prefix_snapshot(prefix_cache, snap, false, metrics);
                        let mrope_b: Vec<[u32; 3]> = (bp..prompt_len)
                            .map(|p| {
                                let rp = (p as i32 + rope_delta).max(0) as u32;
                                [rp, rp, rp]
                            })
                            .collect();
                        q4.prefill_tokens_multimodal(&job.prompt_tokens[bp..], &[], &mrope_b, rope_delta, true)
                    }
                    Err(e) => Err(e),
                }
            } else {
                let suffix = &job.prompt_tokens[cached_n..];
                let suffix_mrope: Vec<[u32; 3]> = (cached_n..prompt_len)
                    .map(|p| {
                        let rp = (p as i32 + rope_delta).max(0) as u32;
                        [rp, rp, rp]
                    })
                    .collect();
                q4.prefill_tokens_multimodal(suffix, &[], &suffix_mrope, rope_delta, true)
            };
            (cached_n, 0usize, None, res)
        } else {
            let mut encoded_imgs: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(job.images.len());
            for (idx, img_bytes) in job.images.iter().enumerate() {
                match q4.encode_image_bytes(img_bytes, crate::vision::DEFAULT_VISION_MAX_PIXELS) {
                    Ok(enc) => encoded_imgs.push(enc),
                    Err(e) => {
                        let _ = job
                            .event_tx
                            .send(GenEvent::Error(format!("Failed encoding image #{}: {e}", idx + 1)));
                        return None;
                    }
                }
            }

            let mut expanded_tokens: Vec<u32> = Vec::with_capacity(job.prompt_tokens.len() + 512 * encoded_imgs.len());
            let mut mrope_pos: Vec<[u32; 3]> = Vec::with_capacity(job.prompt_tokens.len() + 512 * encoded_imgs.len());
            let mut vis_spans: Vec<(usize, usize, usize)> = Vec::new(); // (expanded_pos, img_idx, patch_idx)
            let mut mrope_cursor = 0u32;
            let mut img_cursor = 0usize;

            for &tok in &job.prompt_tokens {
                if tok == image_token_id && img_cursor < encoded_imgs.len() {
                    let (mh, mw, _) = &encoded_imgs[img_cursor];
                    let mh = *mh;
                    let mw = *mw;
                    let mut patch_i = 0usize;
                    for r in 0..mh {
                        for c in 0..mw {
                            vis_spans.push((expanded_tokens.len(), img_cursor, patch_i));
                            expanded_tokens.push(image_token_id);
                            mrope_pos.push([mrope_cursor, mrope_cursor + r as u32, mrope_cursor + c as u32]);
                            patch_i += 1;
                        }
                    }
                    mrope_cursor += mh.max(mw).max(1) as u32;
                    img_cursor += 1;
                } else {
                    expanded_tokens.push(tok);
                    mrope_pos.push([mrope_cursor, mrope_cursor, mrope_cursor]);
                    mrope_cursor += 1;
                }
            }

            if expanded_tokens.len() >= q4.max_seq {
                emit_gen_event(&job.event_tx, GenEvent::Error(format!(
                    "Multimodal prompt length {} (with {} vision tokens) exceeds max_seq {}",
                    expanded_tokens.len(),
                    vis_spans.len(),
                    q4.max_seq
                )));
                return None;
            }
            let rope_delta = (mrope_cursor as i32) - (expanded_tokens.len() as i32);
            let vis_refs: Vec<(usize, &[f32])> = vis_spans
                .iter()
                .map(|&(pos, img_i, patch_i)| {
                    let off = patch_i * vis_out_dim;
                    (pos, &encoded_imgs[img_i].2[off..off + vis_out_dim])
                })
                .collect();

            job.prompt_tokens = expanded_tokens;
            prompt_len = job.prompt_tokens.len();
            if let Err(e) = q4.reset_slot(0) {
                emit_gen_event(&job.event_tx, GenEvent::Error(e));
                return None;
            }
            // Checkpoint right after the last `<|im_end|>` (contains all images, before `<|im_start|>assistant\n<think>`)
            // so Turn 2+ immediately restores the cached image state without re-running the ViT!
            let ckpt = job
                .prompt_tokens
                .iter()
                .rposition(|&t| t == crate::tokenizer::EOS_IM_END)
                .map(|p| p + 1)
                .filter(|&p| p >= 8 && p < prompt_len && vis_spans.last().is_none_or(|&(vp, _, _)| vp < p));
            let res = if let Some(bp) = ckpt {
                let rope_delta_bp = (mrope_pos[bp - 1][0] as i32 + 1) - (bp as i32);
                match q4.prefill_tokens_multimodal(&job.prompt_tokens[..bp], &vis_refs, &mrope_pos[..bp], rope_delta_bp, false) {
                    Ok(_) => {
                        let mut snap = q4.snapshot_state(job.prompt_tokens[..bp].to_vec());
                        snap.set_vision_hash(vision_hash);
                        push_prefix_snapshot(prefix_cache, snap, false, metrics);
                        q4.prefill_tokens_multimodal(&job.prompt_tokens[bp..], &[], &mrope_pos[bp..], rope_delta, true)
                    }
                    Err(e) => Err(e),
                }
            } else {
                q4.prefill_tokens_multimodal(&job.prompt_tokens, &vis_refs, &mrope_pos, rope_delta, true)
            };
            (0usize, 0usize, None, res)
        }
            }
            _ => {
                emit_gen_event(&job.event_tx, GenEvent::Error(
                    "Vision image inputs are supported on Dense and Qwen4 models with a loaded vision tower ([llm.vision] in ModelSpec or vision_config in config.json).".into(),
                ));
                return None;
            }
        }
    } else {
        // 1. Find longest prefix match in RAM LRU cache (preferring < prompt_len,
        // or exact prompt_len when the snapshot carries stored post-prefill logits).
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, (snap, _)) in prefix_cache.iter().enumerate() {
            let exact_ok = snap.tokens.len() == prompt_len && snap.exact_logits().is_some();
            if snap.vision_hash() == 0
                && (snap.tokens.len() < prompt_len || exact_ok)
                && snap.tokens.len() > best_len
                && job.prompt_tokens.starts_with(&snap.tokens)
            {
                best_len = snap.tokens.len();
                best_idx = Some(idx);
            }
        }

        // 1b. Check persistent disk prefix cache for any explicit/system breakpoint longer than RAM hit!
        let (disk_sig, kv_page_bytes) = if disk_cache.is_some() {
            eng.disk_cache_sig(model_id)
        } else {
            (String::new(), 0)
        };
        let mut disk_hit: Option<StateSnapshot> = None;
        if let Some(dc) = disk_cache {
            for &bp in job.cache_breakpoints.iter().rev() {
                if bp > best_len && bp < prompt_len {
                    if let Some(snap) = dc.load(eng, &disk_sig, &job.prompt_tokens[..bp]) {
                        disk_hit = Some(snap);
                        break;
                    }
                }
            }
        }

        let mut exact_logits_opt: Option<(Vec<f32>, u32, f32)> = None;
        let cached_tokens = if let Some(snap) = disk_hit {
            let n = snap.tokens.len();
            let restore_res = eng.restore_slot(slot_id, &snap);
            push_prefix_snapshot(prefix_cache, snap, true, metrics);
            metrics.disk_prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            if let Err(e) = restore_res {
                emit_gen_event(&job.event_tx, GenEvent::Error(e));
                return None;
            }
            n
        } else if let Some(idx) = best_idx {
            let (snap, pinned) = prefix_cache.remove(idx).unwrap();
            let n = snap.tokens.len();
            if n == prompt_len {
                if let Some((logits, argmax_idx, argmax_val)) = snap.exact_logits() {
                    exact_logits_opt = Some((logits.to_vec(), argmax_idx, argmax_val));
                }
            }
            let restore_res = eng.restore_slot(slot_id, &snap);
            prefix_cache.push_back((snap, pinned));
            if let Err(e) = restore_res {
                emit_gen_event(&job.event_tx, GenEvent::Error(e));
                return None;
            }
            n
        } else {
            if let Err(e) = eng.reset_slot(slot_id) {
                emit_gen_event(&job.event_tx, GenEvent::Error(e));
                return None;
            }
            0
        };

        // 2. Prefill uncached suffix in interruptible 1024-token chunks; checkpoint each
        // explicit `cache_control` / system breakpoint, preserve partial prefill on cancel,
        // and checkpoint final prompt-1.
        let mut cursor = cached_tokens;
        let mut cache_creation_tokens = 0usize;
        let mut sys_err: Option<String> = None;
        let mut cancelled_at: Option<usize> = None;
        for &bp in &job.cache_breakpoints {
            if bp > cursor && bp < prompt_len - 1 {
                match prefill_range_interruptible_with_chunk(
                    &job.prompt_tokens,
                    cursor,
                    bp,
                    prefill_chunk,
                    &|| job.event_tx.is_closed(),
                    |chunk| eng.prefill_tokens_slot(slot_id, chunk, false).map(|_| ()),
                ) {
                    Ok(Some(aborted_pos)) => {
                        cancelled_at = Some(aborted_pos);
                        break;
                    }
                    Ok(None) => {
                        if let Ok(snap) = eng.snapshot_slot(slot_id, job.prompt_tokens[..bp].to_vec()) {
                            let snap = Arc::new(snap);
                            if let Some(dc) = disk_cache {
                                dc.save(Arc::clone(&snap), &disk_sig, kv_page_bytes);
                            }
                            push_prefix_snapshot(prefix_cache, snap, true, metrics);
                        }
                        cache_creation_tokens += bp - cursor;
                        cursor = bp;
                    }
                    Err(e) => {
                        sys_err = Some(e);
                        break;
                    }
                }
            }
        }

        if let Some(aborted_pos) = cancelled_at {
            if aborted_pos > cached_tokens && aborted_pos >= 8 {
                if let Ok(snap) =
                    eng.snapshot_slot(slot_id, job.prompt_tokens[..aborted_pos].to_vec())
                {
                    push_prefix_snapshot(prefix_cache, snap, false, metrics);
                }
            }
            return None;
        }

        let prefill_res = if let Some(e) = sys_err {
            Err(e)
        } else if let Some((_, argmax_idx, argmax_val)) = exact_logits_opt {
            Ok((argmax_idx, argmax_val))
        } else {
            let step = prefill_chunk.clamp(64, INTERRUPTIBLE_PREFILL_CHUNK);
            let mut cur = cursor;
            let mut last_res = Ok((0u32, 0.0f32));
            let mut aborted_pos: Option<usize> = None;
            while cur < prompt_len {
                if job.event_tx.is_closed() {
                    aborted_pos = Some(cur);
                    break;
                }
                let next = (cur + step).min(prompt_len);
                let is_last = next == prompt_len;
                match eng.prefill_tokens_slot(slot_id, &job.prompt_tokens[cur..next], is_last) {
                    Ok(r) => last_res = Ok(r),
                    Err(e) => {
                        last_res = Err(e);
                        break;
                    }
                }
                cur = next;
            }
            if let Some(apos) = aborted_pos {
                if apos > cached_tokens && apos >= 8 {
                    if let Ok(snap) =
                        eng.snapshot_slot(slot_id, job.prompt_tokens[..apos].to_vec())
                    {
                        push_prefix_snapshot(prefix_cache, snap, false, metrics);
                    }
                }
                return None;
            }
            last_res
        };
        (cached_tokens, cache_creation_tokens, exact_logits_opt, prefill_res)
    };

    let (first_argmax, first_val) = match prefill_res {
        Ok(r) => r,
        Err(e) => {
            emit_gen_event(&job.event_tx, GenEvent::Error(e));
            return None;
        }
    };

    finish_prefill_and_emit_first(
        slot_id,
        job,
        req_t0,
        vision_hash,
        prompt_len,
        cached_tokens,
        cache_creation_tokens,
        exact_logits_opt,
        first_argmax,
        first_val,
        eng,
        prefix_cache,
        session_bank,
        tokenizer,
        metrics,
        enclave,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_prefill_and_emit_first(
    slot_id: usize,
    mut job: GenerateJob,
    req_t0: Instant,
    vision_hash: u64,
    prompt_len: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    exact_logits_opt: Option<(Vec<f32>, u32, f32)>,
    first_argmax: u32,
    first_val: f32,
    eng: &mut SinterEngine,
    prefix_cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
    session_bank: &mut SessionNgramBank,
    tokenizer: &QwenTokenizer,
    metrics: &StatusMetrics,
    enclave: &EnclaveRuntime,
) -> Option<ActiveSlot> {

    let eos_ids = eng.eos_token_ids().to_vec();
    let mut mtp_vocab_limit = crate::mtp::choose_mtp_vocab_limit(&job.prompt_tokens, eng.vocab_size());
    match &mut *eng {
        SinterEngine::Hybrid(hyb) if slot_id == 0 => {
            mtp_vocab_limit = hyb.prepare_mtp_dvocab(&job.prompt_tokens, mtp_vocab_limit);
        }
        SinterEngine::Qwen4(q4) => {
            if slot_id == 0 {
                let _ = q4.prepare_mtp_dvocab(&job.prompt_tokens, &eos_ids);
            }
            let _ = q4.prepare_dflash2_vocab_slot(slot_id, &job.prompt_tokens, &eos_ids);
        }
        SinterEngine::Dense(de) if slot_id == 0 => {
            de.prepare_dflash2_vocab(&job.prompt_tokens, &eos_ids);
        }
        _ => {}
    }

    let mut sampler = Sampler::new(job.sampling.clone());
    let prefill_logits: &[f32] = if let Some((ref v, _, _)) = exact_logits_opt {
        v.as_slice()
    } else {
        eng.logits_slice()
    };
    let mut next_tok = sampler.sample(prefill_logits, first_argmax, &[]);
    let schema_guard = job.schema_guard.take();
    let tool_guard = job.tool_guard.take();
    if job.started_in_thinking && job.thinking_budget == Some(0) {
        if let Some(tid) = tokenizer.think_end_id() {
            next_tok = tid;
        }
    } else if !job.started_in_thinking {
        if let Some(ref g) = schema_guard {
            next_tok = g.constrain_token(next_tok, prefill_logits, tokenizer, &eos_ids);
        }
    }
    let ttft_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
    let decode_t0 = Instant::now();
    let max_gen = job.max_tokens.min(eng.max_seq().saturating_sub(prompt_len));
    let apply_rep = (job.sampling.repetition_penalty - 1.0).abs() >= 1e-5
        || job.sampling.presence_penalty.abs() >= 1e-5
        || job.sampling.frequency_penalty.abs() >= 1e-5;
    let started_in_thinking = job.started_in_thinking;
    let has_tools = tool_guard.is_some();
    let drafter = RequestDrafter::new(&job.prompt_tokens);
    let prompt_lookup = PromptLookup::new(&job.prompt_tokens);
    let mut tage_bank = crate::trellis_spec::TageSuffixBank::default();
    tage_bank.observe(&job.prompt_tokens);
    tage_bank.observe(&[next_tok]);

    let mut slot = ActiveSlot {
        slot_id,
        job,
        vision_hash,
        prompt_len,
        cached_tokens,
        cache_creation_tokens,
        max_gen,
        apply_rep,
        sampler,
        generated_ids: Vec::with_capacity(max_gen.min(4096)),
        think_tokens_used: 0,
        thinking_tokens_start: 0,
        content_tokens_start: 0,
        thinking_loop_detected: false,
        has_non_empty_content: false,
        splitter: StreamTextSplitter::new_with_tools(started_in_thinking, has_tools),
        content_line_tracker: ContentLineLoopTracker::default(),
        full_content_so_far: String::new(),
        schema_guard,
        tool_guard,
        drafter,
        prompt_lookup,
        eco: crate::mtp::EcoSpecEstimator::new(eng.top_k()),
        df_ctrl: match eng {
            SinterEngine::Qwen4(q4) => {
                crate::qwen4::Dflash2AdaptiveController::for_device(&q4.ctx.profile)
            }
            _ => crate::qwen4::Dflash2AdaptiveController::new(),
        },
        tage_bank,
        trellis_ctrl: crate::trellis_spec::BellmanTreeController::default(),
        prefetched_df: None,
        mtp_vocab_limit,
        next_tok,
        ttft_ms,
        decode_t0,
        finish_reason: "length".to_string(),
        client_disconnected: false,
        spec_drafted: 0,
        spec_accepted: 0,
        done: false,
    };

    if max_gen == 0 {
        slot.done = true;
        finalize_active_slot(slot, eng, prefix_cache, session_bank, metrics, enclave);
        return None;
    }

    // Immediately stream token 0 so concurrent requests achieve instant TTFT!
    let done_on_first = slot.emit_verified(next_tok, &eos_ids, tokenizer);

    // Move full-prompt prefix snapshot OFF the TTFT critical path: execute AFTER token 0 is on the wire.
    if !enclave.config.enabled
        && exact_logits_opt.is_none()
        && vision_hash == 0
        && prompt_len >= 8
        && prompt_len.saturating_sub(cached_tokens) >= 2
        && !slot.client_disconnected
    {
        if let Ok(mut snap) = eng.snapshot_slot(slot_id, slot.job.prompt_tokens.clone()) {
            snap.set_exact_logits(eng.logits_slice().to_vec(), first_argmax, first_val);
            push_prefix_snapshot(prefix_cache, snap, false, metrics);
        }
    }

    if done_on_first {
        finalize_active_slot(slot, eng, prefix_cache, session_bank, metrics, enclave);
        return None;
    }

    Some(slot)
}

#[allow(clippy::too_many_arguments)]
fn step_single_slot_quantum(
    slot: &mut ActiveSlot,
    eng: &mut SinterEngine,
    session_bank: &SessionNgramBank,
    tokenizer: &QwenTokenizer,
    quantum_tokens: usize,
    allow_mtp: bool,
    ui_friendly: bool,
) {
    if slot.done || slot.generated_ids.len() >= slot.max_gen {
        slot.done = true;
        return;
    }
    let eos_ids = eng.eos_token_ids().to_vec();
    let remaining_total = slot.max_gen.saturating_sub(slot.generated_ids.len());
    let eff_quantum = if ui_friendly { quantum_tokens.min(4) } else { quantum_tokens };
    let budget = remaining_total.min(eff_quantum);
    if budget == 0 {
        slot.done = true;
        return;
    }

    // Sinter Trellis-Tree Speculative Decoding for Dense + DFlash2 (Muse Glimmer 1.5, lossless temp=0!)
    if let SinterEngine::Dense(dense_eng) = eng {
        if slot.slot_id == 0
            && dense_eng.dflash2.is_some()
            && slot.job.speculative
            && slot.job.sampling.temperature <= 0.0
            && !slot.apply_rep
            && slot.job.thinking_budget.is_none()
            && slot.schema_guard.is_none()
            && slot.tool_guard.is_none()
        {
            let target_len = (slot.generated_ids.len() + budget).min(slot.max_gen);
            while !slot.done && slot.generated_ids.len() < target_len {
                if slot.job.event_tx.is_closed() {
                    slot.client_disconnected = true;
                    slot.done = true;
                    break;
                }
                let rem = target_len.saturating_sub(slot.generated_ids.len());
                let seq_room = dense_eng.max_seq.saturating_sub(dense_eng.pos as usize);
                let max_b = rem.min(seq_room).min(crate::trellis_spec::TRELLIS_MAX_NODES);
                if max_b == 0 {
                    slot.done = true;
                    break;
                }
                let tage_hit = slot.tage_bank.try_fast_bypass(max_b.saturating_sub(1));
                if tage_hit.is_none() && (max_b <= 1 || slot.trellis_ctrl.should_run_b1_cooldown()) {
                    let tb = Instant::now();
                    match dense_eng.step_decode(slot.next_tok) {
                        Ok((nxt, _)) => {
                            let b1_ms = tb.elapsed().as_secs_f64() as f32 * 1000.0;
                            slot.trellis_ctrl.observe_b1_step(b1_ms, false);
                            slot.tage_bank.observe(&[nxt]);
                            dense_eng.observe_dflash2_tokens(&[nxt]);
                            if slot.emit_verified(nxt, &eos_ids, tokenizer) {
                                break;
                            }
                            slot.next_tok = nxt;
                            continue;
                        }
                        Err(e) => {
                            emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                            slot.client_disconnected = true;
                            slot.done = true;
                            break;
                        }
                    }
                }

                let t_d = Instant::now();
                let pos = dense_eng.pos;
                let full_plan = if let Some((tage_draft, tage_confs)) = tage_hit {
                    crate::trellis_spec::TreeVerifyPlan::linear(slot.next_tok, &tage_draft, &tage_confs, true)
                } else {
                    let draft_res = {
                        let df = dense_eng.dflash2.as_mut().expect("dflash2");
                        df.draft_trellis(
                            &mut dense_eng.ctx,
                            slot.next_tok,
                            pos,
                            Some(crate::dflash2::DEFAULT_DFLASH2_VOCAB_LIMIT),
                        )
                    };
                    match draft_res {
                        Ok((top16_idx, trellis, _, _)) => {
                            let d1 = dense_eng.dflash2.as_ref().expect("dflash2").cfg.block_size - 1;
                            let splice = slot.tage_bank.tree_splice_hint(d1);
                            let splice_ref = splice.as_ref().map(|(v, p)| (v.as_slice(), *p));
                            crate::trellis_spec::build_optimal_trellis_tree(
                                slot.next_tok,
                                d1,
                                &top16_idx,
                                &trellis,
                                max_b,
                                slot.trellis_ctrl.cal_scale,
                                splice_ref,
                            )
                        }
                        Err(e) => {
                            emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                            slot.client_disconnected = true;
                            slot.done = true;
                            break;
                        }
                    }
                };
                let draft_ms = t_d.elapsed().as_secs_f64() as f32 * 1000.0;
                let b_opt = slot.trellis_ctrl.choose_optimal_budget(&full_plan).min(max_b);
                if b_opt <= 1 {
                    let tb = Instant::now();
                    match dense_eng.step_decode(slot.next_tok) {
                        Ok((nxt, _)) => {
                            let b1_ms = tb.elapsed().as_secs_f64() as f32 * 1000.0;
                            slot.trellis_ctrl.observe_b1_step(b1_ms, true);
                            slot.tage_bank.observe(&[nxt]);
                            dense_eng.observe_dflash2_tokens(&[nxt]);
                            if slot.emit_verified(nxt, &eos_ids, tokenizer) {
                                break;
                            }
                            slot.next_tok = nxt;
                            continue;
                        }
                        Err(e) => {
                            emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                            slot.client_disconnected = true;
                            slot.done = true;
                            break;
                        }
                    }
                }
                let plan = crate::trellis_spec::BellmanTreeController::truncate_plan(&full_plan, b_opt);
                let t_v = Instant::now();
                let ver = match dense_eng.verify_spec_tree(&plan) {
                    Ok(v) => v,
                    Err(e) => {
                        emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                        slot.client_disconnected = true;
                        slot.done = true;
                        break;
                    }
                };
                let argmax: Vec<u32> = ver.iter().map(|&(id, _)| id).collect();
                let outcome = crate::trellis_spec::walk_verified_tree_path(&plan, &argmax);
                if let Err(e) = dense_eng.commit_spec_tree(&outcome) {
                    emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                    slot.client_disconnected = true;
                    slot.done = true;
                    break;
                }
                let verify_ms = t_v.elapsed().as_secs_f64() as f32 * 1000.0;
                slot.trellis_ctrl.observe_round(&plan, &outcome, draft_ms, verify_ms);
                slot.tage_bank.observe(&outcome.emitted_tokens);
                dense_eng.observe_dflash2_tokens(&outcome.emitted_tokens);
                slot.spec_drafted += plan.tokens.len().saturating_sub(1);
                slot.spec_accepted += outcome.emitted_tokens.len().saturating_sub(1);

                let mut stopped = false;
                for &t in &outcome.emitted_tokens {
                    if slot.emit_verified(t, &eos_ids, tokenizer) {
                        stopped = true;
                        break;
                    }
                    slot.next_tok = t;
                }
                if stopped {
                    break;
                }
            }
            return;
        }
    }

    // Fast GPU-resident greedy burst for Dense (slot 0, non-DFlash2) and StandardMoe!
    let use_burst = !ui_friendly
        && match eng {
            SinterEngine::Dense(de) => slot.slot_id == 0 && de.dflash2.is_none(),
            SinterEngine::StandardMoe(_) => true,
            _ => false,
        }
        && slot.job.sampling.temperature <= 0.0
        && !slot.apply_rep
        && slot.job.thinking_budget.is_none()
        && slot.schema_guard.is_none()
        && slot.tool_guard.is_none();

    if use_burst {
        match eng {
            SinterEngine::Dense(dense_eng) => {
                let pos_before = dense_eng.pos;
                let gen_before = slot.generated_ids.len();
                let mut stopped = false;
                if let Err(e) = dense_eng.step_decode_greedy_burst(slot.next_tok, budget, &eos_ids, |tok| {
                    if stopped {
                        return false;
                    }
                    if slot.emit_verified(tok, &eos_ids, tokenizer) {
                        stopped = true;
                        return false;
                    }
                    true
                }) {
                    emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                    slot.client_disconnected = true;
                    slot.done = true;
                    return;
                }
                let kept = slot.generated_ids.len().saturating_sub(gen_before) as u32;
                let target_pos = pos_before + kept;
                if dense_eng.pos > target_pos {
                    dense_eng.pos = target_pos;
                }
                if !slot.done {
                    if let Some(&last) = slot.generated_ids.last() {
                        slot.next_tok = last;
                    }
                }
                return;
            }
            SinterEngine::StandardMoe(moe_eng) => {
                let pos_before = moe_eng.pos;
                let gen_before = slot.generated_ids.len();
                let mut stopped = false;
                if let Err(e) = moe_eng.step_persistent_burst(slot.next_tok, budget, &eos_ids, |tok| {
                    if stopped {
                        return false;
                    }
                    if slot.emit_verified(tok, &eos_ids, tokenizer) {
                        stopped = true;
                        return false;
                    }
                    true
                }) {
                    emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                    slot.client_disconnected = true;
                    slot.done = true;
                    return;
                }
                let kept = slot.generated_ids.len().saturating_sub(gen_before) as u32;
                let target_pos = pos_before + kept;
                if moe_eng.pos > target_pos {
                    moe_eng.truncate_to(target_pos);
                }
                if !slot.done {
                    if let Some(&last) = slot.generated_ids.last() {
                        slot.next_tok = last;
                    }
                }
                return;
            }
            _ => {}
        }
    }

    let mut draft_buf: Vec<u32> = Vec::with_capacity(MAX_SPEC_DRAFT);
    let mut batch_buf: Vec<u32> = Vec::with_capacity(MAX_SPEC_DRAFT + 1);
    let target_len = (slot.generated_ids.len() + budget).min(slot.max_gen);

    while !slot.done && slot.generated_ids.len() < target_len {
        if slot.job.event_tx.is_closed() {
            slot.client_disconnected = true;
            slot.done = true;
            break;
        }
        let remaining = target_len.saturating_sub(slot.generated_ids.len());
        let seq_room = eng.max_seq().saturating_sub(eng.pos() as usize + 1);
        let max_k = if slot.job.speculative {
            remaining.saturating_sub(1).min(seq_room).min(eng.max_spec_draft())
        } else {
            0
        };

        let mut used_mtp = false;
        let mut used_dflash_lookup = false;
        let mut mtp_aborted = false;
        let mut tree_mode = 0u32;
        let mut df_step_meta: Option<(f64, Vec<f32>)> = None;
        draft_buf.clear();

        let q4_has_dflash2 =
            matches!(eng, SinterEngine::Qwen4(q4) if q4.dflash2_slot_synced(slot.slot_id));
        let disable_lookup = std::env::var("SINTER_NO_PROMPT_LOOKUP").ok().as_deref() == Some("1");
        let plan = if max_k > 0 {
            let k_ng = if allow_mtp && q4_has_dflash2 {
                if disable_lookup {
                    0
                } else {
                    // Cost-model Prompt Lookup vs DFlash2 arbitration (0 ms draft cost on high-confidence matches!)
                    let (lkp_k, lkp_prob, lkp_conf) =
                        slot.prompt_lookup.propose(max_k, &eos_ids, &mut draft_buf);
                    if let Some(ku) = slot.df_ctrl.choose_lookup_k(lkp_prob, lkp_k, lkp_conf) {
                        draft_buf.truncate(ku);
                        used_dflash_lookup = true;
                        slot.prefetched_df = None;
                        ku
                    } else {
                        draft_buf.clear();
                        0
                    }
                }
            } else {
                slot.drafter.propose(
                    session_bank,
                    max_k,
                    allow_mtp && eng.has_mtp(),
                    &eos_ids,
                    &mut draft_buf,
                )
            };
            if k_ng > 0 {
                crate::mtp::SpecPlan::Linear(k_ng)
            } else if allow_mtp {
                if let SinterEngine::Hybrid(hyb) = eng {
                    if hyb.mtp.is_some() {
                        let td = Instant::now();
                        let ask_k = max_k.min(4);
                        match hyb.mtp_draft_top2_with_early_stop(
                            slot.next_tok,
                            ask_k,
                            slot.mtp_vocab_limit,
                            0.16,
                            0.66,
                        ) {
                            Ok(cands) if !cands.is_empty() => {
                                let d_ms = td.elapsed().as_secs_f64() * 1000.0;
                                let p = crate::mtp::pick_optimal_spec_plan(
                                    &cands,
                                    d_ms.min(2.8),
                                    max_k,
                                    slot.eco.scale(),
                                );
                                match p {
                                    crate::mtp::SpecPlan::Abort => {
                                        mtp_aborted = true;
                                    }
                                    crate::mtp::SpecPlan::Linear(k) => {
                                        draft_buf.clear();
                                        for c in &cands[..k] {
                                            draft_buf.push(c.tok1);
                                        }
                                        used_mtp = true;
                                    }
                                    crate::mtp::SpecPlan::RootSplit(d1a, d2a, d1b) => {
                                        draft_buf.clear();
                                        draft_buf.extend_from_slice(&[d1a, d2a, d1b]);
                                        tree_mode = 1;
                                        used_mtp = true;
                                    }
                                    crate::mtp::SpecPlan::Depth1Split(d1a, d2a, d2b) => {
                                        draft_buf.clear();
                                        draft_buf.extend_from_slice(&[d1a, d2a, d2b]);
                                        tree_mode = 2;
                                        used_mtp = true;
                                    }
                                }
                                p
                            }
                            Ok(_) => crate::mtp::SpecPlan::Abort,
                            Err(e) => {
                                emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                                slot.client_disconnected = true;
                                slot.done = true;
                                break;
                            }
                        }
                    } else {
                        crate::mtp::SpecPlan::Abort
                    }
                } else if let SinterEngine::Qwen4(q4) = eng {
                    if q4.dflash2_slot_synced(slot.slot_id) {
                        let prefetched = slot
                            .prefetched_df
                            .take()
                            .filter(|(anch, _, _, _)| *anch == slot.next_tok);
                        if let Some((_, drafts, confs, d_ms)) = prefetched {
                            if !drafts.is_empty() {
                                let k_lim = max_k.min(drafts.len());
                                let k_use = slot.df_ctrl.choose_k(&confs[..k_lim], k_lim);
                                draft_buf.clear();
                                draft_buf.extend_from_slice(&drafts[..k_use]);
                                df_step_meta = Some((d_ms, confs[..k_use].to_vec()));
                                crate::mtp::SpecPlan::Linear(k_use)
                            } else {
                                crate::mtp::SpecPlan::Abort
                            }
                        } else {
                            let td_df = Instant::now();
                            match q4.dflash2_draft_with_conf(slot.next_tok, Some(slot.mtp_vocab_limit)) {
                                Ok((drafts, confs)) if !drafts.is_empty() => {
                                    let d_ms = td_df.elapsed().as_secs_f64() * 1000.0;
                                    let k_lim = max_k.min(drafts.len());
                                    let k_use = slot.df_ctrl.choose_k(&confs[..k_lim], k_lim);
                                    draft_buf.clear();
                                    draft_buf.extend_from_slice(&drafts[..k_use]);
                                    df_step_meta = Some((d_ms, confs[..k_use].to_vec()));
                                    crate::mtp::SpecPlan::Linear(k_use)
                                }
                                Ok(_) => crate::mtp::SpecPlan::Abort,
                                Err(e) => {
                                    emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                                    slot.client_disconnected = true;
                                    slot.done = true;
                                    break;
                                }
                            }
                        }
                    } else if q4.mtp.is_some() {
                        let td = Instant::now();
                        let ask_k = max_k.min(4);
                        const Q4_MIN_CONT: [f32; 5] = [0.22, 0.16, 0.14, 0.12, 0.10];
                        match q4.mtp_draft_chain(slot.next_tok, ask_k, &Q4_MIN_CONT) {
                            Ok(cands) if !cands.is_empty() => {
                                let d_ms = td.elapsed().as_secs_f64() * 1000.0;
                                let plan = q4.pick_spec_plan(&cands, d_ms, max_k);
                                match plan {
                                    crate::mtp::SpecPlan::Abort => {
                                        mtp_aborted = true;
                                    }
                                    crate::mtp::SpecPlan::Linear(k_m) => {
                                        draft_buf.clear();
                                        for c in &cands[..k_m] {
                                            draft_buf.push(c.tok1);
                                        }
                                        used_mtp = true;
                                    }
                                    crate::mtp::SpecPlan::RootSplit(d1a, d2a, d1b) => {
                                        draft_buf.clear();
                                        draft_buf.extend_from_slice(&[d1a, d2a, d1b]);
                                        tree_mode = 1;
                                        used_mtp = true;
                                    }
                                    crate::mtp::SpecPlan::Depth1Split(d1a, d2a, d2b) => {
                                        draft_buf.clear();
                                        draft_buf.extend_from_slice(&[d1a, d2a, d2b]);
                                        tree_mode = 2;
                                        used_mtp = true;
                                    }
                                }
                                plan
                            }
                            Ok(_) => {
                                mtp_aborted = true;
                                crate::mtp::SpecPlan::Abort
                            }
                            Err(e) => {
                                emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                                slot.client_disconnected = true;
                                slot.done = true;
                                break;
                            }
                        }
                    } else {
                        crate::mtp::SpecPlan::Abort
                    }
                } else {
                    crate::mtp::SpecPlan::Abort
                }
            } else {
                crate::mtp::SpecPlan::Abort
            }
        } else {
            crate::mtp::SpecPlan::Abort
        };

        if (slot.has_active_guard() || slot.tool_guard.is_some() || slot.splitter.in_thinking())
            && plan != crate::mtp::SpecPlan::Abort
        {
            let valid_len = slot.accepted_draft_prefix_len(&draft_buf, tokenizer, &eos_ids);
            if valid_len == 0 {
                if used_mtp {
                    mtp_aborted = true;
                    used_mtp = false;
                }
                draft_buf.clear();
            } else if valid_len < draft_buf.len() {
                // Keep all valid leading draft tokens instead of discarding the whole speculative batch.
                if tree_mode != 0 {
                    tree_mode = 0;
                }
                draft_buf.truncate(valid_len);
            }
        }

        if plan == crate::mtp::SpecPlan::Abort || draft_buf.is_empty() {
            let step_res = match &mut *eng {
                SinterEngine::Hybrid(hyb) if mtp_aborted => hyb.step_decode_after_mtp_abort(slot.next_tok),
                SinterEngine::Qwen4(q4) if mtp_aborted => q4.step_decode_inner(slot.next_tok, false),
                other => other.step_decode(slot.next_tok),
            };
            match step_res {
                Ok((argmax_id, _)) => {
                    let mut new_tok = slot.sampler.sample(eng.logits_slice(), argmax_id, &slot.generated_ids);
                    if slot.has_active_guard() {
                        new_tok = slot.constrain_token(new_tok, eng.logits_slice(), tokenizer, &eos_ids);
                    }
                    if slot.emit_verified(new_tok, &eos_ids, tokenizer) {
                        break;
                    }
                    slot.next_tok = new_tok;
                }
                Err(e) => {
                    emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                    slot.client_disconnected = true;
                    slot.done = true;
                    break;
                }
            }
            continue;
        }

        let k = draft_buf.len();
        batch_buf.clear();
        batch_buf.push(slot.next_tok);
        batch_buf.extend_from_slice(&draft_buf[..k]);

        let tv_spec = Instant::now();
        let argmaxes = match eng.verify_spec_tree(&batch_buf, tree_mode) {
            Ok(v) => v,
            Err(e) => {
                emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                slot.client_disconnected = true;
                slot.done = true;
                break;
            }
        };
        let verify_ms_step = tv_spec.elapsed().as_secs_f64() * 1000.0;
        if let SinterEngine::Hybrid(hyb) = eng {
            slot.eco.observe(batch_buf.len(), hyb.last_avg_unique_switch_experts());
        }

        let mut path_slots = Vec::with_capacity(6);
        path_slots.push(0usize);
        let mut accepted_toks = Vec::with_capacity(QWEN4_MAX_SPEC_B);
        let mut next_after_batch: u32;
        let base_recent: &[u32] = if slot.apply_rep {
            slot.generated_ids.as_slice()
        } else {
            &[]
        };

        if tree_mode == 0 {
            let mut correction_tok = 0u32;
            let mut matched_all = true;
            for i in 0..k {
                let extra: &[u32] = if slot.apply_rep { accepted_toks.as_slice() } else { &[] };
                match slot.sampler.verify_draft_token_with_extra(
                    draft_buf[i],
                    eng.spec_logits_slice(i),
                    argmaxes[i].0,
                    base_recent,
                    extra,
                ) {
                    Ok(()) => {
                        path_slots.push(i + 1);
                        accepted_toks.push(draft_buf[i]);
                    }
                    Err(correction) => {
                        correction_tok = correction;
                        matched_all = false;
                        break;
                    }
                }
            }
            if matched_all {
                let extra: &[u32] = if slot.apply_rep { accepted_toks.as_slice() } else { &[] };
                next_after_batch = slot.sampler.sample_with_extra(
                    eng.spec_logits_slice(k),
                    argmaxes[k].0,
                    base_recent,
                    extra,
                );
            } else {
                next_after_batch = correction_tok;
            }
        } else if tree_mode == 1 {
            match slot.sampler.verify_draft_token_with_extra(
                draft_buf[0],
                eng.spec_logits_slice(0),
                argmaxes[0].0,
                base_recent,
                &[],
            ) {
                Ok(()) => {
                    path_slots.push(1);
                    accepted_toks.push(draft_buf[0]);
                    let e1: &[u32] = if slot.apply_rep { accepted_toks.as_slice() } else { &[] };
                    match slot.sampler.verify_draft_token_with_extra(
                        draft_buf[1],
                        eng.spec_logits_slice(1),
                        argmaxes[1].0,
                        base_recent,
                        e1,
                    ) {
                        Ok(()) => {
                            path_slots.push(2);
                            accepted_toks.push(draft_buf[1]);
                            let e2: &[u32] = if slot.apply_rep { accepted_toks.as_slice() } else { &[] };
                            next_after_batch = slot.sampler.sample_with_extra(
                                eng.spec_logits_slice(2),
                                argmaxes[2].0,
                                base_recent,
                                e2,
                            );
                        }
                        Err(c1) => {
                            next_after_batch = c1;
                        }
                    }
                }
                Err(c0) if c0 == draft_buf[2] => {
                    path_slots.push(3);
                    accepted_toks.push(draft_buf[2]);
                    let e3: &[u32] = if slot.apply_rep { accepted_toks.as_slice() } else { &[] };
                    next_after_batch = slot.sampler.sample_with_extra(
                        eng.spec_logits_slice(3),
                        argmaxes[3].0,
                        base_recent,
                        e3,
                    );
                }
                Err(c0) => {
                    next_after_batch = c0;
                }
            }
        } else {
            match slot.sampler.verify_draft_token_with_extra(
                draft_buf[0],
                eng.spec_logits_slice(0),
                argmaxes[0].0,
                base_recent,
                &[],
            ) {
                Ok(()) => {
                    path_slots.push(1);
                    accepted_toks.push(draft_buf[0]);
                    let e1: &[u32] = if slot.apply_rep { accepted_toks.as_slice() } else { &[] };
                    match slot.sampler.verify_draft_token_with_extra(
                        draft_buf[1],
                        eng.spec_logits_slice(1),
                        argmaxes[1].0,
                        base_recent,
                        e1,
                    ) {
                        Ok(()) => {
                            path_slots.push(2);
                            accepted_toks.push(draft_buf[1]);
                            let e2: &[u32] = if slot.apply_rep { accepted_toks.as_slice() } else { &[] };
                            next_after_batch = slot.sampler.sample_with_extra(
                                eng.spec_logits_slice(2),
                                argmaxes[2].0,
                                base_recent,
                                e2,
                            );
                        }
                        Err(c1) if c1 == draft_buf[2] => {
                            path_slots.push(3);
                            accepted_toks.push(draft_buf[2]);
                            let e3: &[u32] = if slot.apply_rep { accepted_toks.as_slice() } else { &[] };
                            next_after_batch = slot.sampler.sample_with_extra(
                                eng.spec_logits_slice(3),
                                argmaxes[3].0,
                                base_recent,
                                e3,
                            );
                        }
                        Err(c1) => {
                            next_after_batch = c1;
                        }
                    }
                }
                Err(c0) => {
                    next_after_batch = c0;
                }
            }
        }

        let accepted_drafts = accepted_toks.len();
        let eff_k = if tree_mode == 0 { k } else { 2 };
        // Enforce ARM64-proved speculative KV-slot admission invariant (`specs/sinter_kv_slot_gate.law`).
        let mut step_emitted = Vec::with_capacity(accepted_toks.len() + 1);
        if crate::speculate::spec_step_admitted(eng.pos() as usize, eff_k, accepted_drafts, eng.max_seq()) {
            step_emitted.extend_from_slice(&accepted_toks);
        } else {
            let safe_n = accepted_drafts
                .min(eff_k)
                .min(eng.max_seq().saturating_sub(eng.pos() as usize).saturating_sub(1));
            step_emitted.extend_from_slice(&accepted_toks[..safe_n]);
        }
        step_emitted.push(next_after_batch);

        slot.spec_drafted += eff_k;
        slot.spec_accepted += accepted_drafts;
        if !used_mtp {
            slot.drafter.record_outcome(k, accepted_drafts);
        }

        // Stream verified tokens to client immediately before GPU commit!
        let mut stopped_mid_batch = false;
        for &t in &accepted_toks {
            if slot.emit_verified(t, &eos_ids, tokenizer) {
                stopped_mid_batch = true;
                break;
            }
        }
        if !stopped_mid_batch && slot.has_active_guard() {
            let bonus_slot_idx = *path_slots.last().unwrap_or(&0);
            next_after_batch = slot.constrain_token(
                next_after_batch,
                eng.spec_logits_slice(bonus_slot_idx),
                tokenizer,
                &eos_ids,
            );
            if let Some(last) = step_emitted.last_mut() {
                *last = next_after_batch;
            }
        }
        let stopped_on_bonus = if !stopped_mid_batch {
            slot.emit_verified(next_after_batch, &eos_ids, tokenizer)
        } else {
            true
        };
        slot.prompt_lookup.observe(&step_emitted);
        if let SinterEngine::Qwen4(q4) = eng {
            q4.observe_dflash2_tokens_slot(0, &step_emitted);
        }
        if !stopped_mid_batch && !stopped_on_bonus {
            slot.next_tok = next_after_batch;
        }

        let can_fuse_next_df = !stopped_mid_batch
            && !stopped_on_bonus
            && !used_dflash_lookup
            && allow_mtp
            && !slot.done
            && !slot.thinking_loop_detected
            && slot.generated_ids.len() + 1 < slot.max_gen
            && matches!(eng, SinterEngine::Qwen4(q4) if q4.dflash2_slot_synced(0));

        let tc_spec = Instant::now();
        if can_fuse_next_df {
            if let SinterEngine::Qwen4(q4) = eng {
                match q4.commit_spec_path_and_draft_dflash2(
                    &batch_buf,
                    tree_mode,
                    &path_slots,
                    next_after_batch,
                    Some(slot.mtp_vocab_limit),
                ) {
                    Ok((next_drafts, next_confs)) => {
                        let fused_ms = tc_spec.elapsed().as_secs_f64() * 1000.0;
                        let est_c = fused_ms.min(0.55);
                        let est_d = (fused_ms - est_c).max(0.1);
                        if let Some((d_ms, confs)) = df_step_meta {
                            slot.df_ctrl.observe(k, accepted_drafts, &confs, d_ms, verify_ms_step, est_c);
                        } else if used_dflash_lookup {
                            slot.df_ctrl.observe_lookup(k, verify_ms_step, est_c);
                        }
                        slot.prefetched_df =
                            Some((next_after_batch, next_drafts, next_confs, est_d));
                    }
                    Err(e) => {
                        emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                        slot.client_disconnected = true;
                        slot.done = true;
                        break;
                    }
                }
            }
        } else {
            if let Err(e) = eng.commit_spec_path(&batch_buf, tree_mode, &path_slots, used_mtp) {
                emit_gen_event(&slot.job.event_tx, GenEvent::Error(e));
                slot.client_disconnected = true;
                slot.done = true;
                break;
            }
            let commit_ms_step = tc_spec.elapsed().as_secs_f64() * 1000.0;
            if let Some((d_ms, confs)) = df_step_meta {
                slot.df_ctrl.observe(k, accepted_drafts, &confs, d_ms, verify_ms_step, commit_ms_step);
            } else if used_dflash_lookup {
                slot.df_ctrl.observe_lookup(k, verify_ms_step, commit_ms_step);
            }
            if let SinterEngine::Hybrid(hyb) = eng {
                hyb.mtp_record_spec_path(&batch_buf, &path_slots, used_mtp);
            }
        }
        if stopped_mid_batch || stopped_on_bonus {
            break;
        }
        if ui_friendly {
            std::thread::sleep(Duration::from_micros(1500));
        }
    }
}

fn spawn_gpu_worker(
    cfg: ServerConfig,
    models: Arc<std::sync::RwLock<Vec<RegisteredModel>>>,
    metrics: Arc<StatusMetrics>,
    enclave: Arc<EnclaveRuntime>,
) -> std_mpsc::Sender<WorkerCmd> {
    let (tx, rx) = std_mpsc::channel::<WorkerCmd>();

    std::thread::Builder::new()
        .name("sinter-gpu-worker".into())
        .spawn(move || {
            let mut engine: Option<SinterEngine> = None;
            let mut loaded_model_idx: Option<usize> = None;
            let mut prefix_cache: VecDeque<(Arc<StateSnapshot>, bool)> =
                VecDeque::with_capacity(PREFIX_CACHE_SLOTS + SYS_PREFIX_CACHE_SLOTS);
            let disk_cache = if cfg.privacy_enclave.allow_disk_prefix_cache() {
                cfg.prefix_cache_dir
                    .clone()
                    .map(|dir| DiskPrefixCache::new(dir, cfg.prefix_cache_max_gb))
            } else {
                None
            };
            let mut session_bank = SessionNgramBank::new();
            let mut last_active = Instant::now();

            let load_model = |eng_slot: &mut Option<SinterEngine>,
                              target_idx: usize,
                              metrics: &StatusMetrics|
             -> Result<(), String> {
                if eng_slot.is_some() {
                    return Ok(());
                }
                if let Some(ref media_cfg) = cfg.media_backend {
                    if metrics.media_warm.swap(false, Ordering::AcqRel) {
                        crate::media::unload_media_models_blocking(media_cfg);
                    }
                }
                let reg = {
                    let guard = models.read().unwrap_or_else(|e| e.into_inner());
                    guard
                        .get(target_idx)
                        .cloned()
                        .ok_or_else(|| format!("unknown model_idx {target_idx}"))?
                };
                let is_primary = target_idx == 0;
                objc2::rc::autoreleasepool(|_| {
                    let mode_label = if cfg.moe_3bit { "3-bit MoE (opt-in)" } else { "4-bit lossless" };
                    eprintln!(
                        "[sinter] Loading {} ({mode_label}) from {} ...",
                        reg.model_id,
                        reg.model_dir.display()
                    );
                    let t0 = Instant::now();
                    let (wrapped, wbytes, dev_name, backend, gpu_cores, ptgs, mtgs) = match detect_model_family(&reg.model_dir)? {
                        ModelFamily::HybridMoe(_) => {
                            let mut eng = Qwen36Engine::load_with_kv_mode(&reg.model_dir, cfg.max_seq, cfg.moe_3bit, cfg.kv_int8, cfg.kv_q4)?;
                            eprintln!("[sinter] Model config: {}", eng.cfg.summary_line());
                            eng.moe_budget = cfg.moe_budget;
                            if let Some(tgs) = cfg.tgs_override {
                                let clamped = (tgs & !1).max(16);
                                eng.ctx.persistent_tgs = clamped;
                                eng.ctx.mtp_persistent_tgs = clamped.saturating_sub(4).max(16);
                            } else if cfg.ui_friendly {
                                let (ut, um) = crate::device::ui_friendly_persistent_tgs(
                                    eng.ctx.persistent_tgs,
                                    eng.ctx.mtp_persistent_tgs,
                                );
                                eng.ctx.persistent_tgs = ut;
                                eng.ctx.mtp_persistent_tgs = um;
                            }
                            if is_primary {
                                if let Some(mtp_dir) = &cfg.mtp_dir {
                                    match eng.load_mtp(mtp_dir) {
                                        Ok(()) => {
                                            let m = eng.mtp.as_ref().unwrap();
                                            eprintln!(
                                                "[sinter] Loaded official MTP draft head: {:.1} MB in {:.2}s",
                                                m.weights.total_weight_bytes as f64 / 1e6,
                                                m.weights.load_seconds
                                            );
                                        }
                                        Err(e) if !cfg.mtp_explicit => {
                                            eprintln!("[sinter] Skipping auto-discovered MTP draft head: {e}");
                                        }
                                        Err(e) => return Err(e),
                                    }
                                }
                            }
                            let wb = eng.total_weight_bytes();
                            let dev = eng.ctx.summary().name;
                            let bk = eng.ctx.backend;
                            let gc = eng.ctx.gpu_cores;
                            let pt = eng.ctx.persistent_tgs;
                            let mt = eng.ctx.mtp_persistent_tgs;
                            (SinterEngine::Hybrid(eng), wb, dev, bk, gc, pt, mt)
                        }
                        ModelFamily::Qwen4Moe(mut q4cfg) => {
                            q4cfg.kv_int8 = cfg.kv_int8 && !cfg.kv_q4;
                            q4cfg.kv_q4 = cfg.kv_q4;
                            let ctx = Metal4Context::new()?;
                            let mut eng = Qwen4Engine::new_with_loop(
                                ctx,
                                &reg.model_dir,
                                q4cfg,
                                cfg.max_seq,
                                if is_primary { cfg.qwen4_loop.as_ref() } else { None },
                            )?;
                            eng.prefill_chunk =
                                cfg.prefill_chunk.clamp(128, crate::qwen4::QWEN4_PREFILL_CHUNK);
                            eng.prefill_layers_per_cb = if cfg.ui_friendly { 4 } else { usize::MAX };
                            eng.ui_friendly = cfg.ui_friendly;
                            eprintln!("[sinter] Model config: {}", eng.cfg.summary_line());
                            if let Some(tgs) = cfg.tgs_override {
                                eng.ctx.persistent_tgs = (tgs & !3).max(16);
                            } else if cfg.ui_friendly {
                                let (ut, um) = crate::device::ui_friendly_persistent_tgs(
                                    eng.ctx.persistent_tgs,
                                    eng.ctx.mtp_persistent_tgs,
                                );
                                eng.ctx.persistent_tgs = (ut & !3).max(16);
                                eng.ctx.mtp_persistent_tgs = um;
                            }
                            if is_primary {
                                if let Some(df_dir) = &cfg.dflash_dir {
                                    eng.attach_dflash2(df_dir)?;
                                    if cfg.dflash_full_head {
                                        eng.set_dflash2_full_head(true);
                                    }
                                    let df = eng.dflash2.as_ref().unwrap();
                                    eprintln!(
                                        "[sinter] Loaded DFlash2 block-diffusion drafter: {:.1} MB in {:.2}s (block={}, W={}, head={})",
                                        df.total_weight_bytes as f64 / 1e6,
                                        df.load_seconds,
                                        df.cfg.block_size,
                                        df.cfg.sliding_window,
                                        if df.full_head { "full-248k" } else { "65k+512supp" },
                                    );
                                } else if let Some(mtp_dir) = &cfg.mtp_dir {
                                    match eng.attach_mtp(mtp_dir) {
                                        Ok(()) => {
                                            let m = eng.mtp.as_ref().unwrap();
                                            eprintln!(
                                                "[sinter] Loaded official Qwen4 MTP draft head: {:.1} MB in {:.2}s",
                                                m.weights.total_weight_bytes as f64 / 1e6,
                                                m.weights.load_seconds
                                            );
                                        }
                                        Err(e) if !cfg.mtp_explicit => {
                                            eprintln!("[sinter] Skipping auto-discovered MTP draft head: {e}");
                                        }
                                        Err(e) => return Err(e),
                                    }
                                }
                                if !cfg.no_vision {
                                    if let Some(ref vpath) = cfg.vision_dir {
                                        eng.attach_vision(vpath)?;
                                    } else if let Some(vpath) = crate::vision::discover_qwen4_vision_path(&reg.model_dir) {
                                        if let Err(e) = eng.attach_vision(&vpath) {
                                            eprintln!(
                                                "[sinter] Skipping auto-discovered Qwen4 Vision tower {}: {e}",
                                                vpath.display()
                                            );
                                        }
                                    }
                                }
                            }
                            if cfg.speculative {
                                if let Some(df_dir) = crate::dflash2::Dflash2State::discover_dense_dflash2_dir(
                                    &reg.model_dir,
                                    eng.cfg.hidden_size,
                                    cfg.dflash_dir.as_deref(),
                                ) {
                                    match eng.attach_dflash2(&df_dir) {
                                        Ok(()) => {
                                            if cfg.dflash_full_head {
                                                eng.set_dflash2_full_head(true);
                                            }
                                            eprintln!(
                                                "[sinter] Dense Trellis-Tree DFlash2 enabled from {}",
                                                df_dir.display()
                                            );
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "[sinter] Skipping Dense DFlash2 drafter {}: {e}",
                                                df_dir.display()
                                            );
                                        }
                                    }
                                }
                            }
                            let vis_ok = eng.has_vision();
                            let wb = eng.total_weight_bytes()
                                + eng.vision.as_ref().map(|v| v.total_weight_bytes as u64).unwrap_or(0)
                                + eng.dflash2.as_ref().map(|d| d.total_weight_bytes as u64).unwrap_or(0);
                            let dev = eng.ctx.summary().name;
                            let bk = eng.ctx.backend;
                            let gc = eng.ctx.gpu_cores;
                            let pt = eng.ctx.persistent_tgs;
                            let mt = if eng.mtp.is_some() { eng.ctx.mtp_persistent_tgs } else { 0 };
                            metrics.vision_loaded.store(vis_ok, Ordering::Relaxed);
                            (SinterEngine::Qwen4(eng), wb, dev, bk, gc, pt, mt)
                        }
                        ModelFamily::StandardMoe(mcfg) => {
                            let moe_max_seq = bounded_flat_kv_max_seq(
                                cfg.max_seq,
                                mcfg.num_layers,
                                mcfg.num_key_value_heads,
                                mcfg.head_dim,
                                cfg.kv_int8 && !cfg.kv_q4,
                                cfg.kv_q4,
                                resolve_flat_kv_budget_bytes(),
                            );
                            if moe_max_seq < cfg.max_seq {
                                eprintln!(
                                    "[sinter] Capped StandardMoe flat KV max_seq {} -> {} (<= {:.2} GB/slot budget)",
                                    cfg.max_seq,
                                    moe_max_seq,
                                    resolve_flat_kv_budget_bytes() as f64 / 1e9,
                                );
                            }
                            let mut eng = MoeEngine::load_with_kv_mode(&reg.model_dir, moe_max_seq, cfg.kv_int8, cfg.kv_q4)?;
                            eprintln!("[sinter] Model config: {}", eng.cfg.summary_line());
                            if let Some(tgs) = cfg.tgs_override {
                                eng.ctx.persistent_tgs = (tgs & !1).max(16);
                            } else if cfg.ui_friendly {
                                let (ut, _) = crate::device::ui_friendly_persistent_tgs(
                                    eng.ctx.persistent_tgs,
                                    eng.ctx.mtp_persistent_tgs,
                                );
                                eng.ctx.persistent_tgs = ut;
                            }
                            let wb = eng.total_weight_bytes();
                            let dev = eng.ctx.summary().name;
                            let bk = eng.ctx.backend;
                            let gc = eng.ctx.gpu_cores;
                            let pt = eng.ctx.persistent_tgs;
                            (SinterEngine::StandardMoe(eng), wb, dev, bk, gc, pt, 0)
                        }
                        ModelFamily::Dense(dcfg) => {
                            let dense_max_seq = bounded_flat_kv_max_seq(
                                cfg.max_seq,
                                dcfg.num_layers,
                                dcfg.num_key_value_heads,
                                dcfg.head_dim,
                                cfg.kv_int8 && !cfg.kv_q4,
                                cfg.kv_q4,
                                resolve_flat_kv_budget_bytes(),
                            );
                            if dense_max_seq < cfg.max_seq {
                                eprintln!(
                                    "[sinter] Capped Dense flat KV max_seq {} -> {} (<= {:.2} GB/slot budget)",
                                    cfg.max_seq,
                                    dense_max_seq,
                                    resolve_flat_kv_budget_bytes() as f64 / 1e9,
                                );
                            }
                            let mut eng = DenseEngine::load_with_kv_mode(&reg.model_dir, dense_max_seq, cfg.kv_int8, cfg.kv_q4)?;
                            eprintln!("[sinter] Model config: {}", eng.cfg.summary_line());
                            if let Some(tgs) = cfg.tgs_override {
                                eng.ctx.persistent_tgs = (tgs & !1).max(16);
                            } else if cfg.ui_friendly {
                                let (ut, _) = crate::device::ui_friendly_persistent_tgs(
                                    eng.ctx.persistent_tgs,
                                    eng.ctx.mtp_persistent_tgs,
                                );
                                eng.ctx.persistent_tgs = ut;
                            }
                            if !cfg.no_vision {
                                let llm_spec = crate::model_spec::lookup_llm_spec_for_dir(&reg.model_dir);
                                let vis_spec = llm_spec.as_ref().and_then(|s| s.vision.as_ref());
                                if let Some(ref vpath) = cfg.vision_dir {
                                    if let Err(e) = eng.attach_vision_with_spec(vpath, vis_spec) {
                                        eprintln!("[sinter] Skipping Dense vision tower {}: {e}", vpath.display());
                                    }
                                } else if let Some(vpath) = crate::vision::discover_vision_path(&reg.model_dir, vis_spec) {
                                    if let Err(e) = eng.attach_vision_with_spec(&vpath, vis_spec) {
                                        eprintln!("[sinter] Skipping auto-discovered Dense vision tower {}: {e}", vpath.display());
                                    }
                                }
                            }
                            if cfg.speculative {
                                if let Some(df_dir) = crate::dflash2::Dflash2State::discover_dense_dflash2_dir(
                                    &reg.model_dir,
                                    eng.cfg.hidden_size,
                                    cfg.dflash_dir.as_deref(),
                                ) {
                                    match eng.attach_dflash2(&df_dir) {
                                        Ok(()) => {
                                            if cfg.dflash_full_head {
                                                eng.set_dflash2_full_head(true);
                                            }
                                            eprintln!(
                                                "[sinter] Dense Trellis-Tree DFlash2 enabled from {}",
                                                df_dir.display()
                                            );
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "[sinter] Skipping Dense DFlash2 drafter {}: {e}",
                                                df_dir.display()
                                            );
                                        }
                                    }
                                }
                            }
                            let vis_ok = eng.has_vision();
                            let wb = eng.total_weight_bytes()
                                + eng.vision.as_ref().map(|v| v.total_weight_bytes as u64).unwrap_or(0)
                                + eng.dflash2.as_ref().map(|d| d.total_weight_bytes as u64).unwrap_or(0);
                            let dev = eng.ctx.summary().name;
                            let bk = eng.ctx.backend;
                            let gc = eng.ctx.gpu_cores;
                            let pt = eng.ctx.persistent_tgs;
                            metrics.vision_loaded.store(vis_ok, Ordering::Relaxed);
                            (SinterEngine::Dense(eng), wb, dev, bk, gc, pt, 0)
                        }
                        ModelFamily::NemoChonk(_) => {
                            // Cap flat KV + indexer cache to 32k tokens (~335 MB/slot) so NemoChonk
                            // stays ~58.4 GB even when the primary Qwen4 server sets --max-seq 1048576.
                            let nc_max_seq = cfg.max_seq.min(32_768);
                            let mut eng = NemoChonkEngine::load(&reg.model_dir, nc_max_seq)?;
                            eng.prefill_chunk = cfg
                                .prefill_chunk
                                .clamp(64, crate::nemochonk::NEMOCHONK_PREFILL_CHUNK);
                            eprintln!("[sinter] Model config: {}", eng.cfg.summary());
                            let wb = eng.total_weight_bytes;
                            let dev = eng.ctx.summary().name;
                            let bk = eng.ctx.backend;
                            let gc = eng.ctx.gpu_cores;
                            let pt = eng.ctx.persistent_tgs;
                            metrics.vision_loaded.store(false, Ordering::Relaxed);
                            (SinterEngine::NemoChonk(eng), wb, dev, bk, gc, pt, 0)
                        }
                        ModelFamily::NemotronH(_) => {
                            // Only 6 GQA attention layers (2 KV heads) -> 6 KB/token; 64k context is ~384 MB/slot.
                            let nh_max_seq = cfg.max_seq.min(65_536);
                            let eng = NemotronHEngine::load(&reg.model_dir, nh_max_seq)?;
                            eprintln!(
                                "[sinter] Model config: nemotron_h ({}L: {}M + {}*, H={}, E={} top-{}, max_seq={})",
                                eng.cfg.num_hidden_layers,
                                eng.cfg.num_mamba_layers,
                                eng.cfg.num_attn_layers,
                                eng.cfg.hidden_size,
                                eng.cfg.n_routed_experts,
                                eng.cfg.num_experts_per_tok,
                                nh_max_seq,
                            );
                            let wb = eng.total_weight_bytes;
                            let dev = eng.ctx.summary().name;
                            let bk = eng.ctx.backend;
                            let gc = eng.ctx.gpu_cores;
                            let pt = eng.ctx.persistent_tgs;
                            metrics.vision_loaded.store(false, Ordering::Relaxed);
                            (SinterEngine::NemotronH(eng), wb, dev, bk, gc, pt, 0)
                        }
                    };
                    metrics.active_model_idx.store(target_idx, Ordering::Relaxed);
                    metrics.metal3_backend.store(backend.is_metal3(), Ordering::Relaxed);
                    eprintln!(
                        "[sinter] Ready: {:.3} GB weights loaded in {:.2}s on {} | Backend: {} ({} GPU cores, {}/{} TGs, moe_budget={}, phys {:.2} GB)",
                        wbytes as f64 / 1e9,
                        t0.elapsed().as_secs_f64(),
                        dev_name,
                        backend.display_label(),
                        gpu_cores,
                        ptgs,
                        mtgs,
                        cfg.moe_budget,
                        current_phys_footprint_bytes() as f64 / 1e9
                    );
                    metrics.weight_bytes.store(wbytes, Ordering::Relaxed);
                    metrics.loaded.store(true, Ordering::Relaxed);
                    *eng_slot = Some(wrapped);
                    Ok(())
                })
            };

            let unload_model = |eng_slot: &mut Option<SinterEngine>,
                                loaded_idx: &mut Option<usize>,
                                cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
                                bank: &mut SessionNgramBank,
                                metrics: &StatusMetrics| {
                if eng_slot.is_some() || !cache.is_empty() || loaded_idx.is_some() {
                    let before = current_phys_footprint_bytes();
                    objc2::rc::autoreleasepool(|_| {
                        *eng_slot = None;
                        cache.clear();
                        cache.shrink_to_fit();
                        bank.clear();
                    });
                    unsafe extern "C" {
                        fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
                    }
                    unsafe {
                        let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
                    }
                    // Metal 4 releases shared/private MTLBuffer backing pages asynchronously after
                    // residency teardown; poll briefly (up to ~1.2s) with libmalloc purges until
                    // `ri_phys_footprint` finishes dropping and stabilizes so hot-swaps never stack
                    // a 58 GB model on top of 25+ GB of still-reclaiming previous weights.
                    let mut prev_fp = current_phys_footprint_bytes();
                    for step in 0..6 {
                        std::thread::sleep(std::time::Duration::from_millis(200));
                        unsafe {
                            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
                        }
                        let cur_fp = current_phys_footprint_bytes();
                        let dropped = prev_fp.saturating_sub(cur_fp);
                        // Stop early once memory dropped meaningfully and stabilized (< 64 MB delta).
                        if step >= 1 && dropped < 64 * 1024 * 1024 && cur_fp < before.saturating_sub(before / 3) {
                            break;
                        }
                        prev_fp = cur_fp;
                    }
                    *loaded_idx = None;
                    metrics.loaded.store(false, Ordering::Relaxed);
                    metrics
                        .active_model_idx
                        .store(ACTIVE_MODEL_NONE, Ordering::Relaxed);
                    metrics.residency_pinned.store(false, Ordering::Relaxed);
                    metrics.vision_loaded.store(false, Ordering::Relaxed);
                    metrics.weight_bytes.store(0, Ordering::Relaxed);
                    metrics.prefix_cache_entries.store(0, Ordering::Relaxed);
                    metrics.prefix_cache_bytes.store(0, Ordering::Relaxed);
                    let after = current_phys_footprint_bytes();
                    eprintln!(
                        "[sinter] Unloaded model & cache (phys footprint {:.2} GB -> {:.3} GB)",
                        before as f64 / 1e9,
                        after as f64 / 1e9
                    );
                }
            };

            let max_supported = max_supported_batch_for_dir(&cfg.model_dir);
            let max_batch = cfg.max_batch.clamp(1, max_supported);
            let mut active: Vec<ActiveSlot> = Vec::with_capacity(max_batch);
            let mut prefilling: VecDeque<PendingPrefillSlot> = VecDeque::with_capacity(max_batch);
            let mut pending_jobs: VecDeque<GenerateJob> = VecDeque::new();
            let mut pending_scores: VecDeque<ScoreJob> = VecDeque::new();
            let mut pending_embeds: VecDeque<EmbedJob> = VecDeque::new();
            let mut pending_unloads: Vec<oneshot::Sender<u64>> = Vec::new();
            let mut pending_gpu_holds: VecDeque<(oneshot::Sender<u64>, oneshot::Receiver<()>)> = VecDeque::new();
            let mut pending_warmups: Vec<oneshot::Sender<Result<(bool, u64), String>>> = Vec::new();
            let mut pending_loads: VecDeque<(usize, Option<bool>, Option<u64>, oneshot::Sender<Result<(bool, u64), String>>)> = VecDeque::new();
            let mut rx_disconnected = false;

            let pick_free_slot = |active: &[ActiveSlot],
                                  prefilling: &VecDeque<PendingPrefillSlot>,
                                  max_batch: usize|
             -> Option<usize> {
                (0..max_batch).find(|&sid| {
                    !active.iter().any(|s| s.slot_id == sid)
                        && !prefilling.iter().any(|p| p.slot_id == sid)
                })
            };

            if !cfg.lazy_load {
                match load_model(&mut engine, 0, &metrics) {
                    Ok(()) => {
                        loaded_model_idx = Some(0);
                    }
                    Err(e) => {
                        eprintln!("[sinter] Initial model load failed: {e}");
                        loaded_model_idx = None;
                        metrics
                            .active_model_idx
                            .store(ACTIVE_MODEL_NONE, Ordering::Relaxed);
                        metrics.loaded.store(false, Ordering::Relaxed);
                        metrics.residency_pinned.store(false, Ordering::Relaxed);
                        metrics.load_failed.store(true, Ordering::Release);
                    }
                }
                metrics.initializing.store(false, Ordering::Release);
            } else {
                eprintln!("[sinter] Started in lazy mode (0 GB RAM held until first request).");
            }

            loop {
                // 1. Wait for work when idle, or drain incoming requests without blocking when active.
                if active.is_empty()
                    && prefilling.is_empty()
                    && pending_jobs.is_empty()
                    && pending_scores.is_empty()
                    && pending_embeds.is_empty()
                {
                    if !pending_unloads.is_empty() {
                        unload_model(
                            &mut engine,
                            &mut loaded_model_idx,
                            &mut prefix_cache,
                            &mut session_bank,
                            &metrics,
                        );
                        let rss = current_phys_footprint_bytes();
                        for reply in pending_unloads.drain(..) {
                            deliver_reply(reply, rss, "control");
                        }
                    }
                    if let Some((target_idx, pin_hot, idle_override, reply)) = pending_loads.pop_front() {
                        let res = execute_load_model_cmd(
                            &mut engine,
                            &mut loaded_model_idx,
                            target_idx,
                            pin_hot,
                            idle_override,
                            &metrics,
                            |eng_slot, lidx| {
                                unload_model(
                                    eng_slot,
                                    lidx,
                                    &mut prefix_cache,
                                    &mut session_bank,
                                    &metrics,
                                );
                            },
                            |eng_slot, idx| load_model(eng_slot, idx, &metrics),
                        );
                        last_active = Instant::now();
                        metrics
                            .last_activity_epoch_ms
                            .store(now_unix_ms(), Ordering::Relaxed);
                        deliver_reply(reply, res, "load_model");
                        continue;
                    }
                    if let Some((unloaded_tx, release_rx)) = pending_gpu_holds.pop_front() {
                        execute_hold_gpu_cmd(
                            &mut engine,
                            &mut loaded_model_idx,
                            &metrics,
                            |eng_slot, lidx| {
                                unload_model(
                                    eng_slot,
                                    lidx,
                                    &mut prefix_cache,
                                    &mut session_bank,
                                    &metrics,
                                );
                            },
                            || {
                                let rss = current_phys_footprint_bytes();
                                deliver_reply(unloaded_tx, rss, "media_handoff");
                            },
                            || {
                                if release_rx.blocking_recv().is_err() {
                                    // Media handler dropped guard (completed or aborted); resume worker.
                                }
                            },
                            |eng_slot, idx| load_model(eng_slot, idx, &metrics),
                        );
                        continue;
                    }
                    if !pending_warmups.is_empty() {
                        let target = loaded_model_idx.unwrap_or(0);
                        let res = execute_load_model_cmd(
                            &mut engine,
                            &mut loaded_model_idx,
                            target,
                            None,
                            None,
                            &metrics,
                            |eng_slot, lidx| {
                                unload_model(
                                    eng_slot,
                                    lidx,
                                    &mut prefix_cache,
                                    &mut session_bank,
                                    &metrics,
                                );
                            },
                            |eng_slot, idx| load_model(eng_slot, idx, &metrics),
                        );
                        last_active = Instant::now();
                        metrics
                            .last_activity_epoch_ms
                            .store(now_unix_ms(), Ordering::Relaxed);
                        for reply in pending_warmups.drain(..) {
                            deliver_reply(reply, res.clone(), "control");
                        }
                    }
                    if rx_disconnected {
                        unload_model(
                            &mut engine,
                            &mut loaded_model_idx,
                            &mut prefix_cache,
                            &mut session_bank,
                            &metrics,
                        );
                        break;
                    }
                    let poll = Duration::from_secs(2);
                    match rx.recv_timeout(poll) {
                        Ok(WorkerCmd::Unload(reply)) => {
                            unload_model(
                                &mut engine,
                                &mut loaded_model_idx,
                                &mut prefix_cache,
                                &mut session_bank,
                                &metrics,
                            );
                            deliver_reply(reply, current_phys_footprint_bytes(), "control");
                            continue;
                        }
                        Ok(WorkerCmd::LoadModel {
                            model_idx,
                            pin_hot,
                            idle_unload_secs,
                            reply_tx,
                        }) => {
                            let res = execute_load_model_cmd(
                                &mut engine,
                                &mut loaded_model_idx,
                                model_idx,
                                pin_hot,
                                idle_unload_secs,
                                &metrics,
                                |eng_slot, lidx| {
                                    unload_model(
                                        eng_slot,
                                        lidx,
                                        &mut prefix_cache,
                                        &mut session_bank,
                                        &metrics,
                                    );
                                },
                                |eng_slot, idx| load_model(eng_slot, idx, &metrics),
                            );
                            last_active = Instant::now();
                            metrics
                                .last_activity_epoch_ms
                                .store(now_unix_ms(), Ordering::Relaxed);
                            deliver_reply(reply_tx, res, "load_model");
                            continue;
                        }
                        Ok(WorkerCmd::HoldGpu { unloaded, release }) => {
                            execute_hold_gpu_cmd(
                                &mut engine,
                                &mut loaded_model_idx,
                                &metrics,
                                |eng_slot, lidx| {
                                    unload_model(
                                        eng_slot,
                                        lidx,
                                        &mut prefix_cache,
                                        &mut session_bank,
                                        &metrics,
                                    );
                                },
                                || {
                                    deliver_reply(
                                        unloaded,
                                        current_phys_footprint_bytes(),
                                        "media_handoff",
                                    );
                                },
                                || {
                                    if release.blocking_recv().is_err() {
                                        // Media handler dropped guard; resume worker.
                                    }
                                },
                                |eng_slot, idx| load_model(eng_slot, idx, &metrics),
                            );
                            continue;
                        }
                        Ok(WorkerCmd::Warmup(reply)) => {
                            let target = loaded_model_idx.unwrap_or(0);
                            let res = execute_load_model_cmd(
                                &mut engine,
                                &mut loaded_model_idx,
                                target,
                                None,
                                None,
                                &metrics,
                                |eng_slot, lidx| {
                                    unload_model(
                                        eng_slot,
                                        lidx,
                                        &mut prefix_cache,
                                        &mut session_bank,
                                        &metrics,
                                    );
                                },
                                |eng_slot, idx| load_model(eng_slot, idx, &metrics),
                            );
                            last_active = Instant::now();
                            metrics
                                .last_activity_epoch_ms
                                .store(now_unix_ms(), Ordering::Relaxed);
                            deliver_reply(reply, res, "control");
                            continue;
                        }
                        Ok(WorkerCmd::Generate(job)) => {
                            pending_jobs.push_back(job);
                        }
                        Ok(WorkerCmd::Score(sjob)) => {
                            pending_scores.push_back(sjob);
                        }
                        Ok(WorkerCmd::Embed(ejob)) => {
                            pending_embeds.push_back(ejob);
                        }
                        Ok(WorkerCmd::QsaSalience { spans, reply_tx }) => {
                            let res = match engine.as_ref() {
                                Some(SinterEngine::Qwen4(q4)) => q4.extract_qsa_salience(&spans),
                                _ => None,
                            };
                            deliver_reply(reply_tx, res, "salience");
                            continue;
                        }
                        Err(std_mpsc::RecvTimeoutError::Timeout) => {
                            let effective_idle = metrics.idle_unload_override_secs.load(Ordering::Relaxed);
                            let pinned = metrics.residency_pinned.load(Ordering::Relaxed);
                            if !pinned
                                && effective_idle > 0
                                && engine.is_some()
                                && last_active.elapsed() >= Duration::from_secs(effective_idle)
                            {
                                eprintln!(
                                    "[sinter] Idle for {}s >= {}s threshold; releasing GPU weights.",
                                    last_active.elapsed().as_secs(),
                                    effective_idle
                                );
                                unload_model(
                                    &mut engine,
                                    &mut loaded_model_idx,
                                    &mut prefix_cache,
                                    &mut session_bank,
                                    &metrics,
                                );
                            }
                            continue;
                        }
                        Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                            unload_model(
                                &mut engine,
                                &mut loaded_model_idx,
                                &mut prefix_cache,
                                &mut session_bank,
                                &metrics,
                            );
                            break;
                        }
                    }
                }

                // Drain any additional queued commands non-blockingly so concurrent arrivals batch immediately.
                loop {
                    match rx.try_recv() {
                        Ok(WorkerCmd::Generate(job)) => pending_jobs.push_back(job),
                        Ok(WorkerCmd::Score(sjob)) => pending_scores.push_back(sjob),
                        Ok(WorkerCmd::Embed(ejob)) => pending_embeds.push_back(ejob),
                        Ok(WorkerCmd::QsaSalience { spans, reply_tx }) => {
                            let res = match engine.as_ref() {
                                Some(SinterEngine::Qwen4(q4)) => q4.extract_qsa_salience(&spans),
                                _ => None,
                            };
                            deliver_reply(reply_tx, res, "salience");
                        }
                        Ok(WorkerCmd::Unload(reply)) => pending_unloads.push(reply),
                        Ok(WorkerCmd::HoldGpu { unloaded, release }) => {
                            pending_gpu_holds.push_back((unloaded, release));
                        }
                        Ok(WorkerCmd::Warmup(reply)) => {
                            if engine.is_some() {
                                deliver_reply(reply, Ok((true, 0u64)), "control");
                            } else {
                                pending_warmups.push(reply);
                            }
                        }
                        Ok(WorkerCmd::LoadModel {
                            model_idx,
                            pin_hot,
                            idle_unload_secs,
                            reply_tx,
                        }) => {
                            pending_loads.push_back((model_idx, pin_hot, idle_unload_secs, reply_tx));
                        }
                        Err(std_mpsc::TryRecvError::Empty) => break,
                        Err(std_mpsc::TryRecvError::Disconnected) => {
                            rx_disconnected = true;
                            break;
                        }
                    }
                }

                // 2. Run one continuous-batching step inside a Metal autorelease pool.
                objc2::rc::autoreleasepool(|_| {
                    last_active = Instant::now();
                    metrics.last_activity_epoch_ms.store(now_unix_ms(), Ordering::Relaxed);

                    // Execute queued `/v1/score` jobs on any free slot without interrupting active decode slots.
                    while !pending_scores.is_empty() {
                        if active.iter().any(|s| !s.job.images.is_empty())
                            || prefilling.iter().any(|p| !p.job.images.is_empty())
                        {
                            break;
                        }
                        let Some(slot_id) = pick_free_slot(&active, &prefilling, max_batch) else {
                            break;
                        };
                        let spare_slot = (0..max_batch.max(2).min(QWEN4_MAX_BATCH_SLOTS)).find(|&sid| {
                            sid != slot_id
                                && !active.iter().any(|s| s.slot_id == sid)
                                && !prefilling.iter().any(|p| p.slot_id == sid)
                        });
                        let Some(sjob) = pending_scores.pop_front() else {
                            break;
                        };
                        let score_idx = loaded_model_idx.unwrap_or(0);
                        if let Err(e) = load_model(&mut engine, score_idx, &metrics) {
                            deliver_reply(sjob.reply_tx, Err(e), "score");
                            continue;
                        }
                        loaded_model_idx = Some(score_idx);
                        let eng = engine.as_mut().unwrap();
                        let score_tok = {
                            let guard = models.read().unwrap_or_else(|e| e.into_inner());
                            guard[score_idx].tokenizer.clone()
                        };
                        let res = execute_metal_score_job(
                            slot_id,
                            spare_slot,
                            &sjob,
                            eng,
                            &mut prefix_cache,
                            &score_tok,
                            &metrics,
                        );
                        deliver_reply(sjob.reply_tx, res, "score");
                    }

                    // Execute queued `/v1/embeddings` jobs on Dense engines when no active decode uses slot 0.
                    while !pending_embeds.is_empty()
                        && active.is_empty()
                        && prefilling.is_empty()
                    {
                        let Some(ejob) = pending_embeds.pop_front() else {
                            break;
                        };
                        let embed_idx = loaded_model_idx.unwrap_or(0);
                        if let Err(e) = load_model(&mut engine, embed_idx, &metrics) {
                            deliver_reply(ejob.reply_tx, Err(e), "embed");
                            continue;
                        }
                        loaded_model_idx = Some(embed_idx);
                        let eng = engine.as_mut().unwrap();
                        let res = match eng {
                            SinterEngine::Dense(de) => de.embed_tokens_batch(&ejob.inputs),
                            _ => Err(
                                "Embeddings require a Dense model or `--embed-model <repo>` sidecar"
                                    .to_string(),
                            ),
                        };
                        deliver_reply(ejob.reply_tx, res, "embed");
                    }

                    // Admit waiting requests up to `max_batch` (multimodal image requests run solo on slot 0,
                    // and requests targeting a different registered model wait for active slots to drain before hot-swapping).
                    while active.len() + prefilling.len() < max_batch {
                        let cur_idx = loaded_model_idx.unwrap_or(0);
                        let cur_max_batch = {
                            let guard = models.read().unwrap_or_else(|e| e.into_inner());
                            guard[cur_idx].max_batch.min(max_batch)
                        };
                        if active.len() + prefilling.len() >= cur_max_batch {
                            break;
                        }
                        if active.iter().any(|s| !s.job.images.is_empty())
                            || prefilling.iter().any(|p| !p.job.images.is_empty())
                        {
                            break;
                        }
                        if (!active.is_empty() || !prefilling.is_empty())
                            && pending_jobs.front().is_some_and(|j| !j.images.is_empty() || loaded_model_idx != Some(j.model_idx))
                        {
                            break;
                        }
                        let Some(job) = pending_jobs.pop_front() else {
                            break;
                        };
                        if job.event_tx.is_closed() {
                            continue;
                        }
                        if loaded_model_idx != Some(job.model_idx) {
                            if let Some(prev_idx) = loaded_model_idx {
                                let guard = models.read().unwrap_or_else(|e| e.into_inner());
                                eprintln!(
                                    "[sinter] Switching active model: {} -> {}",
                                    guard[prev_idx].model_id,
                                    guard[job.model_idx].model_id
                                );
                            }
                            unload_model(
                                &mut engine,
                                &mut loaded_model_idx,
                                &mut prefix_cache,
                                &mut session_bank,
                                &metrics,
                            );
                        }
                        if let Err(e) = load_model(&mut engine, job.model_idx, &metrics) {
                            loaded_model_idx = None;
                            metrics
                                .active_model_idx
                                .store(ACTIVE_MODEL_NONE, Ordering::Relaxed);
                            metrics.loaded.store(false, Ordering::Relaxed);
                            metrics.residency_pinned.store(false, Ordering::Relaxed);
                            emit_gen_event(&job.event_tx, GenEvent::Error(e));
                            continue;
                        }
                        loaded_model_idx = Some(job.model_idx);
                        let active_reg = {
                            let guard = models.read().unwrap_or_else(|e| e.into_inner());
                            guard[job.model_idx].clone()
                        };
                        let slot_cap = active_reg.max_batch.min(max_batch);
                        let Some(slot_id) = pick_free_slot(&active, &prefilling, slot_cap) else {
                            pending_jobs.push_front(job);
                            break;
                        };
                        let eng = engine.as_mut().unwrap();
                        match begin_job_into_slot(
                            slot_id,
                            job,
                            eng,
                            &mut prefix_cache,
                            disk_cache.as_ref(),
                            &active_reg.model_id,
                            &mut session_bank,
                            &active_reg.tokenizer,
                            &metrics,
                            cfg.prefill_chunk,
                            &enclave,
                        ) {
                            BeginPrefillOutcome::Active(slot) => {
                                let is_mm = !slot.job.images.is_empty();
                                active.push(slot);
                                if is_mm {
                                    break;
                                }
                            }
                            BeginPrefillOutcome::Prefilling(p) => {
                                prefilling.push_back(p);
                            }
                            BeginPrefillOutcome::Done => {}
                        }
                    }

                    // Drop any active or prefilling slot whose client already disconnected.
                    let mut pi = 0usize;
                    while pi < prefilling.len() {
                        if prefilling[pi].job.event_tx.is_closed() {
                            let p = prefilling.remove(pi).unwrap();
                            if p.cursor > p.cached_tokens && p.cursor >= 8 {
                                if let Some(eng) = engine.as_mut() {
                                    if let Ok(snap) = eng.snapshot_slot(
                                        p.slot_id,
                                        p.job.prompt_tokens[..p.cursor].to_vec(),
                                    ) {
                                        push_prefix_snapshot(
                                            &mut prefix_cache,
                                            snap,
                                            false,
                                            &metrics,
                                        );
                                    }
                                }
                            }
                        } else {
                            pi += 1;
                        }
                    }
                    let mut di = 0usize;
                    while di < active.len() {
                        if active[di].job.event_tx.is_closed() {
                            let mut finished = active.remove(di);
                            finished.client_disconnected = true;
                            finished.done = true;
                            if let Some(eng) = engine.as_mut() {
                                finalize_active_slot(
                                    finished,
                                    eng,
                                    &mut prefix_cache,
                                    &mut session_bank,
                                    &metrics,
                                    &enclave,
                                );
                            }
                        } else {
                            di += 1;
                        }
                    }

                    metrics
                        .active_requests
                        .store(active.len() + prefilling.len(), Ordering::Relaxed);
                    if active.is_empty() && prefilling.is_empty() {
                        return;
                    }

                    let eng = engine.as_mut().unwrap();
                    let active_tok_idx = loaded_model_idx.unwrap_or(0);
                    let tokenizer_arc = {
                        let guard = models.read().unwrap_or_else(|e| e.into_inner());
                        guard[active_tok_idx].tokenizer.clone()
                    };
                    let tokenizer = &tokenizer_arc;
                    let eos_ids = eng.eos_token_ids().to_vec();

                    if !active.is_empty() {
                        let solo_quantum = if prefilling.is_empty() {
                            INTERLEAVE_QUANTUM
                        } else {
                            (INTERLEAVE_QUANTUM / 2).max(4)
                        };

                    // 3. Advance active requests!
                    //    - Solo request on slot 0: zero-overhead solo fast path (Adaptive DFlash2 / MTP / N-gram / GPU greedy burst)
                    //    - 1..=4 concurrent Qwen4 streams with DFlash2: single-pass Multi-Slot Batched DFlash2 (`B <= 8` verify in 1 weight read!)
                    //    - 5..=8 concurrent streams (or non-DFlash2 models): true single-pass GPU-batched multi-slot decode
                    let use_multi_dflash2 = match eng {
                        SinterEngine::Qwen4(q4) => {
                            q4.supports_multi_slot_dflash2()
                                && ((active.len() >= 2 && active.len() <= 3)
                                    || (active.len() == 1 && active[0].slot_id != 0))
                                && active.iter().all(|s| q4.dflash2_slot_synced(s.slot_id))
                                && !active.iter().any(|s| s.has_active_guard())
                        }
                        _ => false,
                    };
                    if use_multi_dflash2 {
                        let SinterEngine::Qwen4(q4) = eng else { unreachable!() };
                        let n_streams = active.len();
                        // Split the B=8 verify budget across active streams (max 4 tokens/stream in tree_mode=3):
                        // S=1 (non-zero slot): [4], S=2: [4, 4], S=3: [3, 3, 2], S=4: [2, 2, 2, 2]
                        let budgets: [usize; 4] = match n_streams {
                            1 => [4, 0, 0, 0],
                            2 => [4, 4, 0, 0],
                            3 => [3, 3, 2, 0],
                            _ => [2, 2, 2, 2],
                        };
                        let mut group_toks: Vec<Vec<u32>> = Vec::with_capacity(n_streams);
                        let mut draft_err: Option<String> = None;
                        for (si, slot) in active.iter_mut().enumerate() {
                            let rem = slot.job.max_tokens.saturating_sub(slot.generated_ids.len());
                            let max_g = budgets[si].min(rem.max(1));
                            let mut toks = Vec::with_capacity(max_g);
                            toks.push(slot.next_tok);
                            let want_draft = max_g.saturating_sub(1);
                            if want_draft > 0 {
                                let mut lkp_tmp = Vec::with_capacity(want_draft);
                                let (lk_k, lk_p, lk_c) =
                                    slot.prompt_lookup.propose(want_draft, &eos_ids, &mut lkp_tmp);
                                if let Some(ku) = slot.df_ctrl.choose_lookup_k(lk_p, lk_k, lk_c) {
                                    let k_raw = ku.min(want_draft);
                                    let k_safe = slot.accepted_draft_prefix_len(
                                        &lkp_tmp[..k_raw],
                                        &tokenizer,
                                        &eos_ids,
                                    );
                                    toks.extend_from_slice(&lkp_tmp[..k_safe]);
                                } else {
                                    match q4.dflash2_draft_slot(
                                        slot.slot_id,
                                        slot.next_tok,
                                        Some(slot.mtp_vocab_limit),
                                    ) {
                                        Ok((drafts, confs)) if !drafts.is_empty() => {
                                            let k_lim = want_draft.min(drafts.len());
                                            // Use confidence-gated width (at least 1 draft when budget >= 2)
                                            let k_use = slot
                                                .df_ctrl
                                                .choose_k(&confs[..k_lim], k_lim)
                                                .clamp(1, k_lim);
                                            let k_safe = slot.accepted_draft_prefix_len(
                                                &drafts[..k_use],
                                                &tokenizer,
                                                &eos_ids,
                                            );
                                            toks.extend_from_slice(&drafts[..k_safe]);
                                        }
                                        Ok(_) => {}
                                        Err(e) => {
                                            draft_err = Some(e);
                                            break;
                                        }
                                    }
                                }
                            }
                            group_toks.push(toks);
                        }
                        if let Some(e) = draft_err {
                            for slot in active.iter_mut() {
                                emit_gen_event(&slot.job.event_tx, GenEvent::Error(e.clone()));
                                slot.client_disconnected = true;
                                slot.done = true;
                            }
                        } else {
                            let group_refs: Vec<(usize, &[u32])> = active
                                .iter()
                                .enumerate()
                                .map(|(si, s)| (s.slot_id, group_toks[si].as_slice()))
                                .collect();
                            match q4.verify_multi_slot_spec(&group_refs) {
                                Ok(argmaxes) => {
                                    let mut commits: Vec<(usize, usize, Vec<u32>)> =
                                        Vec::with_capacity(n_streams);
                                    let mut g_start = 0usize;
                                    for (si, slot) in active.iter_mut().enumerate() {
                                        let toks = &group_toks[si];
                                        let k_draft = toks.len() - 1;
                                        let base_recent: &[u32] = if slot.apply_rep {
                                            slot.generated_ids.as_slice()
                                        } else {
                                            &[]
                                        };
                                        let mut accepted_in = Vec::with_capacity(toks.len());
                                        accepted_in.push(toks[0]);
                                        let mut emit_list = Vec::with_capacity(toks.len());
                                        let mut matched_all = true;
                                        let mut bonus_or_corr = 0u32;
                                        let mut bonus_bi = g_start + k_draft;
                                        for j in 0..k_draft {
                                            let bi = g_start + j;
                                            let extra: &[u32] = if slot.apply_rep {
                                                emit_list.as_slice()
                                            } else {
                                                &[]
                                            };
                                            match slot.sampler.verify_draft_token_with_extra(
                                                toks[j + 1],
                                                q4.batch_logits_slice(bi),
                                                argmaxes[bi].0,
                                                base_recent,
                                                extra,
                                            ) {
                                                Ok(()) => {
                                                    accepted_in.push(toks[j + 1]);
                                                    emit_list.push(toks[j + 1]);
                                                }
                                                Err(correction) => {
                                                    bonus_or_corr = correction;
                                                    bonus_bi = bi;
                                                    matched_all = false;
                                                    break;
                                                }
                                            }
                                        }
                                        if matched_all {
                                            let bi = g_start + k_draft;
                                            let extra: &[u32] = if slot.apply_rep {
                                                emit_list.as_slice()
                                            } else {
                                                &[]
                                            };
                                            bonus_or_corr = slot.sampler.sample_with_extra(
                                                q4.batch_logits_slice(bi),
                                                argmaxes[bi].0,
                                                base_recent,
                                                extra,
                                            );
                                            bonus_bi = bi;
                                        }
                                        let mut stopped_mid = false;
                                        for &em in &emit_list {
                                            if slot.emit_verified(em, &eos_ids, &tokenizer) {
                                                stopped_mid = true;
                                                break;
                                            }
                                        }
                                        if !stopped_mid && slot.has_active_guard() {
                                            bonus_or_corr = slot.constrain_token(
                                                bonus_or_corr,
                                                q4.batch_logits_slice(bonus_bi),
                                                &tokenizer,
                                                &eos_ids,
                                            );
                                        }
                                        emit_list.push(bonus_or_corr);
                                        slot.prompt_lookup.observe(&emit_list);
                                        q4.observe_dflash2_tokens_slot(slot.slot_id, &emit_list);
                                        commits.push((slot.slot_id, g_start, accepted_in));
                                        if !stopped_mid
                                            && !slot.emit_verified(bonus_or_corr, &eos_ids, &tokenizer)
                                        {
                                            slot.next_tok = bonus_or_corr;
                                        }
                                        g_start += toks.len();
                                    }
                                    let commit_refs: Vec<(usize, usize, &[u32])> = commits
                                        .iter()
                                        .map(|(sl, gs, acc)| (*sl, *gs, acc.as_slice()))
                                        .collect();
                                    if let Err(e) = q4.commit_multi_slot_spec(&commit_refs) {
                                        for slot in active.iter_mut() {
                                            emit_gen_event(&slot.job.event_tx, GenEvent::Error(e.clone()));
                                            slot.client_disconnected = true;
                                            slot.done = true;
                                        }
                                    }
                                }
                                Err(e) => {
                                    for slot in active.iter_mut() {
                                        emit_gen_event(&slot.job.event_tx, GenEvent::Error(e.clone()));
                                        slot.client_disconnected = true;
                                        slot.done = true;
                                    }
                                }
                            }
                        }
                    } else if active.len() >= 2 || active[0].slot_id != 0 {
                        let pairs: Vec<(usize, u32)> =
                            active.iter().map(|s| (s.slot_id, s.next_tok)).collect();
                        match eng.step_decode_multi_slot(&pairs) {
                            Ok(results) => {
                                for (bi, slot) in active.iter_mut().enumerate() {
                                    let (argmax_id, _) = results[bi];
                                    let logits = eng.batch_logits_slice(bi);
                                    let mut new_tok =
                                        slot.sampler.sample(logits, argmax_id, &slot.generated_ids);
                                    if slot.has_active_guard() {
                                        new_tok = slot.constrain_token(new_tok, logits, &tokenizer, &eos_ids);
                                    }
                                    if !slot.emit_verified(new_tok, &eos_ids, &tokenizer) {
                                        slot.next_tok = new_tok;
                                    }
                                }
                            }
                            Err(e) => {
                                for slot in active.iter_mut() {
                                    emit_gen_event(&slot.job.event_tx, GenEvent::Error(e.clone()));
                                    slot.client_disconnected = true;
                                    slot.done = true;
                                }
                            }
                        }
                    } else {
                        step_single_slot_quantum(
                            &mut active[0],
                            eng,
                            &session_bank,
                            &tokenizer,
                            solo_quantum,
                            true,
                            cfg.ui_friendly,
                        );
                    }
                    if cfg.ui_friendly && active.len() >= 2 {
                        std::thread::sleep(Duration::from_micros(1500));
                    }
                    } // end if !active.is_empty()

                    // 3b. Interleave ONE prefill chunk per tick (smaller chunks when active decodes
                    //     are streaming so concurrent decode streams never stall for seconds!).
                    if let Some(p) = prefilling.pop_front() {
                        let chunk_limit = if active.is_empty() {
                            cfg.prefill_chunk
                        } else {
                            INTERLEAVE_PREFILL_CHUNK.min(cfg.prefill_chunk)
                        };
                        match step_pending_prefill_slot(
                            p,
                            eng,
                            &mut prefix_cache,
                            disk_cache.as_ref(),
                            &mut session_bank,
                            &tokenizer,
                            &metrics,
                            chunk_limit,
                            &enclave,
                        ) {
                            BeginPrefillOutcome::Active(slot) => active.push(slot),
                            BeginPrefillOutcome::Prefilling(p) => prefilling.push_back(p),
                            BeginPrefillOutcome::Done => {}
                        }
                    }

                    // 4. Retire finished slots immediately so waiting requests enter on the next tick.
                    let mut i = 0usize;
                    while i < active.len() {
                        if active[i].done {
                            let finished = active.remove(i);
                            finalize_active_slot(
                                finished,
                                eng,
                                &mut prefix_cache,
                                &mut session_bank,
                                &metrics,
                                &enclave,
                            );
                        } else {
                            i += 1;
                        }
                    }

                    // 4b. Self-heal wedged Metal 4 queues: if any step timed out on `MTLSharedEvent`,
                    // fail remaining in-flight slots cleanly and unload the wedged engine immediately
                    // so the next request constructs a fresh healthy `Metal4Context` automatically.
                    if engine.as_ref().is_some_and(|e| e.is_gpu_wedged()) {
                        let wedge_msg = "Timed out waiting on MTLSharedEvent: resetting wedged Metal GPU context; please retry".to_string();
                        eprintln!("[sinter] Metal GPU queue wedged after MTLSharedEvent timeout — unloading engine to recreate fresh Metal context");
                        for slot in active.drain(..) {
                            emit_gen_event(&slot.job.event_tx, GenEvent::Error(wedge_msg.clone()));
                        }
                        for p in prefilling.drain(..) {
                            emit_gen_event(&p.job.event_tx, GenEvent::Error(wedge_msg.clone()));
                        }
                        unload_model(
                            &mut engine,
                            &mut loaded_model_idx,
                            &mut prefix_cache,
                            &mut session_bank,
                            &metrics,
                        );
                    }

                    metrics
                        .active_requests
                        .store(active.len() + prefilling.len(), Ordering::Relaxed);
                    last_active = Instant::now();
                    metrics.last_activity_epoch_ms.store(now_unix_ms(), Ordering::Relaxed);
                });
            }
        })
        .expect("Failed to spawn sinter GPU worker thread");

    tx
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopParam {
    One(String),
    Many(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::One(s) => vec![s],
            StopParam::Many(v) => v,
        }
    }
}

#[derive(Debug, Deserialize, Default)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
    #[serde(default)]
    thinking_budget: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    speculative: Option<bool>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    repo_grounding: Option<crate::schema_guard::RepoGroundingConstraints>,
    #[serde(default)]
    continue_final_message: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    speculative: Option<bool>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    engine: &'static str,
    model: String,
    loaded: bool,
    vision: bool,
    weight_bytes: u64,
    phys_footprint_bytes: u64,
    prefix_cache_entries: usize,
    prefix_cache_bytes: u64,
    disk_prefix_cache_hits: u64,
    idle_unload_secs: u64,
    idle_secs: u64,
    requests_served: u64,
    active_requests: usize,
    max_batch: usize,
    privacy_enclave: bool,
    slots_zeroized_total: u64,
    dictation_model: Option<String>,
    dictation_loaded: bool,
    dictation_weight_bytes: u64,
    dictation_lora_loaded: bool,
}

async fn handle_health(State(st): State<AppState>) -> (StatusCode, Json<HealthResponse>) {
    let last_ms = st.metrics.last_activity_epoch_ms.load(Ordering::Relaxed);
    let now_ms = now_unix_ms();
    let idle_secs = if last_ms == 0 {
        0
    } else {
        now_ms.saturating_sub(last_ms) / 1000
    };
    let initializing = st.metrics.initializing.load(Ordering::Acquire);
    let load_failed = st.metrics.load_failed.load(Ordering::Acquire);
    let (code, status) = if initializing {
        (StatusCode::SERVICE_UNAVAILABLE, "loading")
    } else if load_failed {
        (StatusCode::SERVICE_UNAVAILABLE, "error")
    } else {
        (StatusCode::OK, "ok")
    };
    let engine_tag = if st.metrics.metal3_backend.load(Ordering::Relaxed) {
        "sinter-metal3"
    } else {
        "sinter-metal4"
    };
    let active_reg = st.active_model_snapshot();
    (
        code,
        Json(HealthResponse {
            status,
            engine: engine_tag,
            model: active_reg.model_id,
            loaded: st.metrics.loaded.load(Ordering::Relaxed),
            vision: st.metrics.vision_loaded.load(Ordering::Relaxed),
            weight_bytes: st.metrics.weight_bytes.load(Ordering::Relaxed),
            phys_footprint_bytes: current_phys_footprint_bytes(),
            prefix_cache_entries: st.metrics.prefix_cache_entries.load(Ordering::Relaxed),
            prefix_cache_bytes: st.metrics.prefix_cache_bytes.load(Ordering::Relaxed),
            disk_prefix_cache_hits: st.metrics.disk_prefix_cache_hits.load(Ordering::Relaxed),
            idle_unload_secs: st.effective_idle_unload_secs(),
            idle_secs,
            requests_served: st.metrics.requests_served.load(Ordering::Relaxed),
            active_requests: st.metrics.active_requests.load(Ordering::Relaxed),
            max_batch: st.metrics.max_batch,
            privacy_enclave: st.enclave.config.enabled,
            slots_zeroized_total: st.enclave.slot_tracker.zeroized_total(),
            dictation_model: st.dictation_sidecar.as_ref().map(|d| d.model_id.clone()),
            dictation_loaded: st.dictation_sidecar.is_some(),
            dictation_weight_bytes: st.dictation_sidecar.as_ref().map(|d| d.weight_bytes).unwrap_or(0),
            dictation_lora_loaded: st.dictation_sidecar.as_ref().map(|d| d.lora_loaded).unwrap_or(false),
        }),
    )
}

#[derive(Deserialize)]
struct AttestationQuery {
    #[serde(default)]
    nonce: String,
}

async fn handle_attestation(
    State(st): State<AppState>,
    Query(q): Query<AttestationQuery>,
) -> Response {
    match st.enclave.identity.build_attestation_document(
        &st.enclave.config,
        &q.nonce,
        st.metrics.max_batch,
        st.enclave.slot_tracker.zeroized_total(),
    ) {
        Ok(doc) => (StatusCode::OK, Json(doc)).into_response(),
        Err(err) => openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_attestation_nonce", err),
    }
}

async fn handle_e2ee_chat_completions(
    State(st): State<AppState>,
    SinterJson(env): SinterJson<PqSealedRequestEnvelope>,
) -> Response {
    let (mut plaintext, reply_key) = match st.enclave.identity.open_request_envelope(&env) {
        Ok(pair) => pair,
        Err(err) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "pq_envelope_open_failed",
                err,
            );
        }
    };
    let mut req: ChatCompletionRequest = match serde_json::from_slice(&plaintext) {
        Ok(r) => r,
        Err(e) => {
            zeroize::Zeroize::zeroize(&mut plaintext);
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_decrypted_chat_request",
                format!("invalid chat request JSON inside PQ envelope: {e}"),
            );
        }
    };
    zeroize::Zeroize::zeroize(&mut plaintext);
    // Single encrypted envelope response prevents token-by-token size/timing side-channels over blind relay.
    req.stream = false;
    let fallback_model = req.model.clone().unwrap_or_default();
    let enclave = Arc::clone(&st.enclave);
    let inner_resp = handle_chat_completions(State(st), SinterJson(req)).await;
    let status = inner_resp.status();
    let body_bytes = match axum::body::to_bytes(inner_resp.into_body(), 32 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "e2ee_reply_read_failed",
                format!("failed reading inner completion body: {e}"),
            );
        }
    };
    let aad_bytes = env
        .aad_b64
        .as_deref()
        .and_then(|s| base64::Engine::decode(&base64::engine::general_purpose::STANDARD, s.trim()).ok())
        .unwrap_or_default();
    match seal_reply_envelope_with_receipt(
        &enclave.identity,
        &reply_key,
        &body_bytes,
        &aad_bytes,
        env.padded.unwrap_or(true),
        &fallback_model,
    ) {
        Ok(sealed) => (status, Json(sealed)).into_response(),
        Err(err) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "e2ee_reply_seal_failed",
            err,
        ),
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn build_models_response(
    model_id: &str,
    max_batch: usize,
    loaded: bool,
    vision: bool,
    metal_backend: MetalBackend,
) -> Value {
    build_models_response_with_device(
        model_id,
        max_batch,
        loaded,
        vision,
        metal_backend,
        None,
        INTERRUPTIBLE_PREFILL_CHUNK,
        false,
        false,
        false,
        crate::config::model_effort_capabilities(true),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_models_response_with_device(
    model_id: &str,
    max_batch: usize,
    loaded: bool,
    vision: bool,
    metal_backend: MetalBackend,
    device: Option<&crate::device::DeviceProfile>,
    prefill_chunk: usize,
    kv_int8: bool,
    kv_q4: bool,
    ui_friendly: bool,
    effort_caps: crate::config::ModelEffortCapabilities,
) -> Value {
    let mut sinter_meta = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "metal_backend": metal_backend.as_str(),
        "max_batch": max_batch,
        "loaded": loaded,
        "ui_friendly": ui_friendly,
        "supports_vision": vision,
        "supports_thinking_budget": effort_caps.supports_thinking_budget,
        "supports_reasoning_effort": effort_caps.supports_reasoning_effort,
        "supported_efforts": effort_caps.supported_efforts,
        "default_effort": effort_caps.default_effort,
        "supports_responses_api": true,
        "supports_score": true,
        "supports_compact": true
    });
    if let (Some(profile), Some(obj)) = (device, sinter_meta.as_object_mut()) {
        obj.insert(
            "device".to_string(),
            profile.to_models_json(prefill_chunk, kv_int8, kv_q4),
        );
    }
    json!({
        "object": "list",
        "data": [{
            "id": model_id,
            "object": "model",
            "created": now_unix_secs(),
            "owned_by": "sinter",
            "sinter": sinter_meta
        }]
    })
}

#[allow(clippy::too_many_arguments)]
fn build_registered_model_entry(
    model_id: &str,
    metal_backend: MetalBackend,
    max_batch: usize,
    loaded: bool,
    pinned: bool,
    vision_capable: bool,
    effort_caps: crate::config::ModelEffortCapabilities,
) -> Value {
    json!({
        "id": model_id,
        "object": "model",
        "created": now_unix_secs(),
        "owned_by": "sinter",
        "sinter": {
            "version": env!("CARGO_PKG_VERSION"),
            "metal_backend": metal_backend.as_str(),
            "max_batch": max_batch,
            "loaded": loaded,
            "pinned": pinned,
            "residency": if pinned { "hot" } else if loaded { "warm" } else { "cold" },
            "supports_vision": vision_capable,
            "supports_thinking_budget": effort_caps.supports_thinking_budget,
            "supports_reasoning_effort": effort_caps.supports_reasoning_effort,
            "supported_efforts": effort_caps.supported_efforts,
            "default_effort": effort_caps.default_effort,
            "supports_responses_api": true,
            "hot_swap": true
        }
    })
}

async fn resolve_media_catalog_cached(st: &AppState) -> crate::media::MediaCatalogSnapshot {
    let Some(ref cfg) = st.media_backend else {
        return crate::media::MediaCatalogSnapshot::default();
    };
    {
        let guard = st.media_models_cache.read().await;
        if let Some(ts) = guard.0 {
            if ts.elapsed() < Duration::from_secs(10) {
                return guard.1.clone();
            }
        }
    }
    let snapshot = crate::media::discover_media_catalog(cfg).await;
    let mut guard = st.media_models_cache.write().await;
    *guard = (Some(Instant::now()), snapshot.clone());
    snapshot
}

async fn handle_media_models(State(st): State<AppState>) -> Json<Value> {
    let snapshot = resolve_media_catalog_cached(&st).await;
    let recipes = crate::recipes::recipe_catalog_entries();
    Json(json!({
        "object": "list",
        "supports_media_handoff": st.media_backend.is_some(),
        "data": snapshot.models,
        "loras": snapshot.loras,
        "controlnets": snapshot.controlnets,
        "recipes": recipes,
    }))
}

async fn handle_media_controlnets(State(st): State<AppState>) -> Json<Value> {
    let snapshot = resolve_media_catalog_cached(&st).await;
    Json(json!({
        "object": "list",
        "supports_media_handoff": st.media_backend.is_some(),
        "data": snapshot.controlnets,
    }))
}

async fn handle_media_recipes() -> Json<Value> {
    let recipes = crate::recipes::recipe_catalog_entries();
    let local_paths: Vec<String> = crate::recipes::default_local_recipe_paths()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect();
    Json(json!({
        "object": "list",
        "data": recipes,
        "local_paths": local_paths,
    }))
}

async fn handle_models(State(st): State<AppState>) -> Json<Value> {
    let max_batch = st.metrics.max_batch;
    let loaded = st.metrics.loaded.load(Ordering::Relaxed);
    let vision = st.metrics.vision_loaded.load(Ordering::Relaxed) || (!loaded && st.vision_capable);
    let metal_backend = if st.metrics.metal3_backend.load(Ordering::Relaxed) {
        MetalBackend::Metal3
    } else {
        MetalBackend::Metal4
    };
    let primary_effort_caps = crate::config::model_effort_capabilities_with_budget(
        st.thinking_default,
        st.default_thinking_budget,
    );
    let mut body = build_models_response_with_device(
        &st.model_id,
        max_batch,
        loaded,
        vision,
        metal_backend,
        st.device_profile.as_ref(),
        st.prefill_chunk,
        st.kv_int8,
        st.kv_q4,
        st.ui_friendly,
        primary_effort_caps,
    );
    if st.media_backend.is_some() {
        let media_catalog = resolve_media_catalog_cached(&st).await;
        if let Some(sinter_obj) = body.pointer_mut("/data/0/sinter").and_then(Value::as_object_mut) {
            sinter_obj.insert("supports_media_handoff".to_string(), Value::Bool(true));
            sinter_obj.insert("media_models".to_string(), json!(media_catalog.models));
            sinter_obj.insert("media_loras".to_string(), json!(media_catalog.loras));
            sinter_obj.insert(
                "media_controlnets".to_string(),
                json!(media_catalog.controlnets),
            );
            sinter_obj.insert(
                "media_recipes".to_string(),
                json!(crate::recipes::recipe_catalog_entries()),
            );
        }
    }
    let registered_snapshot: Vec<RegisteredModel> = {
        let guard = st.models.read().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    let active_idx = st.metrics.active_model_idx_opt();
    if let Some(sinter_obj) = body.pointer_mut("/data/0/sinter").and_then(Value::as_object_mut) {
        sinter_obj.insert("loaded".to_string(), Value::Bool(loaded && active_idx == Some(0)));
        sinter_obj.insert("residency".to_string(), json!(if loaded && active_idx == Some(0) { st.current_residency() } else { "cold" }));
        sinter_obj.insert("pinned".to_string(), Value::Bool(loaded && active_idx == Some(0) && st.metrics.residency_pinned.load(Ordering::Relaxed)));
    }
    if registered_snapshot.len() > 1 {
        if let Some(arr) = body.get_mut("data").and_then(Value::as_array_mut) {
            for m in registered_snapshot.iter().skip(1) {
                let m_loaded = loaded && active_idx == Some(m.idx);
                let m_pinned = m_loaded && st.metrics.residency_pinned.load(Ordering::Relaxed);
                let m_effort_caps = crate::config::model_effort_capabilities_with_budget(
                    m.thinking_default,
                    st.default_thinking_budget,
                );
                arr.push(build_registered_model_entry(
                    &m.model_id,
                    metal_backend,
                    m.max_batch,
                    m_loaded,
                    m_pinned,
                    m.vision_capable,
                    m_effort_caps,
                ));
            }
        }
    }
    if let Some(ref ds) = st.dictation_sidecar {
        if let Some(arr) = body.get_mut("data").and_then(Value::as_array_mut) {
            arr.push(json!({
                "id": ds.model_id,
                "object": "model",
                "created": 0,
                "owned_by": "sinter",
                "sinter": {
                    "role": "dictation",
                    "architecture": "qwen3_asr",
                    "dictation_loaded": true,
                    "dictation_weight_bytes": ds.weight_bytes,
                    "dictation_lora_loaded": ds.lora_loaded,
                    "residency": "pinned",
                    "pinned": true,
                    "endpoints": ["/v1/audio/transcriptions", "/v1/audio/stream"]
                }
            }));
        }
    }
    Json(body)
}

#[derive(Debug, Deserialize)]
struct ModelLoadRequest {
    model: String,
    #[serde(default)]
    residency: Option<String>,
    #[serde(default)]
    pin: Option<bool>,
    #[serde(default)]
    idle_unload_secs: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ModelResidencyRequest {
    #[serde(default)]
    model: Option<String>,
    residency: String,
    #[serde(default)]
    idle_unload_secs: Option<u64>,
}

fn build_catalog_overlay(st: &AppState) -> crate::catalog::ActiveResidencyOverlay {
    let guard = st.models.read().unwrap_or_else(|e| e.into_inner());
    let active_model_id = st
        .metrics
        .active_model_idx_opt()
        .and_then(|i| guard.get(i))
        .map(|m| m.model_id.clone());
    let mut registered_ids = std::collections::HashSet::new();
    let mut registered_dirs = std::collections::HashMap::new();
    for m in guard.iter() {
        let lower = m.model_id.to_ascii_lowercase();
        registered_ids.insert(lower.clone());
        registered_dirs.insert(lower, m.model_dir.display().to_string());
    }
    crate::catalog::ActiveResidencyOverlay {
        active_model_id,
        loaded: st.metrics.loaded.load(Ordering::Relaxed),
        pinned: st.metrics.residency_pinned.load(Ordering::Relaxed),
        registered_ids,
        registered_dirs,
        default_thinking_budget: st.default_thinking_budget,
    }
}

async fn handle_models_catalog(State(st): State<AppState>) -> Json<Value> {
    let overlay = build_catalog_overlay(&st);
    let (models, scan_roots) = tokio::task::spawn_blocking(move || {
        crate::catalog::scan_local_catalog(&overlay, &[])
    })
    .await
    .unwrap_or_else(|_| (Vec::new(), Vec::new()));

    let active_reg = st.active_model_snapshot();
    let loaded = st.metrics.loaded.load(Ordering::Relaxed);
    let pinned = loaded && st.metrics.residency_pinned.load(Ordering::Relaxed);
    let working_set_bytes = st.working_set_bytes();
    let physical_ram_bytes = st
        .device_profile
        .as_ref()
        .map(|d| (d.physical_ram_gb as u64) * 1024 * 1024 * 1024)
        .unwrap_or(working_set_bytes);
    let current_footprint_bytes = current_phys_footprint_bytes();
    let active_weight_bytes = st.metrics.weight_bytes.load(Ordering::Relaxed);
    let available_headroom_bytes = working_set_bytes.saturating_sub(active_weight_bytes);
    let last_ms = st.metrics.last_activity_epoch_ms.load(Ordering::Relaxed);
    let idle_secs = if last_ms == 0 {
        0
    } else {
        now_unix_ms().saturating_sub(last_ms) / 1000
    };
    let media_catalog = if st.media_backend.is_some() {
        resolve_media_catalog_cached(&st).await
    } else {
        crate::media::MediaCatalogSnapshot::default()
    };

    Json(json!({
        "ok": true,
        "current_backend": crate::config::current_backend_name(),
        "supported_architectures": crate::config::supported_architectures_json(),
        "active_model_id": active_reg.model_id,
        "loaded": loaded,
        "pinned": pinned,
        "residency": st.current_residency(),
        "idle_unload_secs": st.effective_idle_unload_secs(),
        "idle_secs": idle_secs,
        "memory": {
            "physical_ram_bytes": physical_ram_bytes,
            "working_set_bytes": working_set_bytes,
            "current_footprint_bytes": current_footprint_bytes,
            "active_weight_bytes": active_weight_bytes,
            "available_headroom_bytes": available_headroom_bytes,
        },
        "models": models,
        "media_models": media_catalog.models,
        "media_loras": media_catalog.loras,
        "media_controlnets": media_catalog.controlnets,
        "media_recipes": crate::recipes::recipe_catalog_entries(),
        "model_specs": crate::model_spec::specs_catalog_json(),
        "scan_roots": scan_roots,
    }))
}

async fn resolve_or_register_chat_model(
    st: &AppState,
    req_model: Option<&str>,
) -> Result<RegisteredModel, Response> {
    let Some(raw) = req_model.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(st.resolve_model(None));
    };
    let lower = raw.to_ascii_lowercase();
    let bare = lower.strip_prefix("sinter/").unwrap_or(&lower);
    let already = {
        let guard = st.models.read().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .find(|m| {
                let mid = m.model_id.to_ascii_lowercase();
                let mbare = mid.rsplit('/').next().unwrap_or(&mid);
                mid == lower || mid == bare || mbare == bare
            })
            .cloned()
    };
    if let Some(reg) = already {
        return Ok(reg);
    }
    // Check friendly aliases for already-registered models first
    if bare.contains("mistral5")
        || bare.contains("mistral-5")
        || bare.contains("nemochonk")
        || bare.contains("qwen4")
        || bare.contains("muse-glimmer")
        || bare.contains("muse_glimmer")
    {
        let idx = {
            let guard = st.models.read().unwrap_or_else(|e| e.into_inner());
            match_registered_model_idx(&guard, Some(raw))
        };
        let guard = st.models.read().unwrap_or_else(|e| e.into_inner());
        let candidate = &guard[idx];
        let mid = candidate.model_id.to_ascii_lowercase();
        let matched_alias = ((bare.contains("mistral5") || bare.contains("mistral-5") || bare.contains("nemochonk"))
            && (mid.contains("nemochonk") || mid.contains("mistral5")))
            || (bare.contains("qwen4") && mid.contains("qwen4"))
            || ((bare.contains("muse-glimmer") || bare.contains("muse_glimmer"))
                && (mid.contains("muse-glimmer") || mid.contains("muse_glimmer")));
        if matched_alias {
            return Ok(candidate.clone());
        }
    }

    // Auto-discover & register from local catalog when the requested model matches a discovered local LLM!
    let overlay = build_catalog_overlay(st);
    let q_owned = raw.to_string();
    let found = tokio::task::spawn_blocking(move || {
        let (models, _) = crate::catalog::scan_local_catalog(&overlay, &[]);
        let q_lower = q_owned.to_ascii_lowercase();
        let q_bare = q_lower.strip_prefix("sinter/").unwrap_or(&q_lower);
        models.into_iter().find(|m| {
            let mid = m.id.to_ascii_lowercase();
            let mbare = mid.rsplit('/').next().unwrap_or(&mid);
            mid == q_lower || mid == q_bare || mbare == q_bare || m.path == q_owned
        })
    })
    .await
    .ok()
    .flatten();

    if let Some(entry) = found {
        if !entry.sinter_loadable {
            let code = entry
                .unsupported_reason
                .as_deref()
                .unwrap_or("unsupported_model_type");
            return Err(openai_error_response(
                StatusCode::BAD_REQUEST,
                "unsupported_model_type",
                code,
                format!(
                    "Model '{}' ({}) is not loadable on Sinter ({}): {}",
                    entry.id,
                    entry.engine_family,
                    crate::config::current_backend_name(),
                    entry.unsupported_reason.as_deref().unwrap_or("unsupported_architecture"),
                ),
            ));
        }
        let working_set = st.working_set_bytes();
        if entry.estimated_gpu_bytes > working_set {
            return Err(openai_error_response(
                StatusCode::CONFLICT,
                "memory_budget_exceeded",
                "memory_budget_exceeded",
                format!(
                    "Model '{}' needs ~{:.1} GB, exceeding this machine's {:.1} GB GPU working set.",
                    entry.id,
                    entry.estimated_gpu_bytes as f64 / 1_073_741_824.0,
                    working_set as f64 / 1_073_741_824.0,
                ),
            ));
        }
        let model_dir = PathBuf::from(&entry.path);
        return st.ensure_registered_model(&entry.id, &model_dir).map_err(|e| {
            openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "model_register_failed",
                "model_register_failed",
                format!("Failed to register discovered model '{}': {e}", entry.id),
            )
        });
    }

    // Preserve OpenAI-compatible fallback for generic model strings like "default" or "local"
    Ok(st.resolve_model(req_model))
}

async fn resolve_and_load_catalog_model(
    st: &AppState,
    raw_model: &str,
    pin_hot: Option<bool>,
    idle_unload_secs: Option<u64>,
) -> Response {
    let query = raw_model.trim();
    if query.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": {
                    "type": "invalid_request_error",
                    "code": "model_required",
                    "message": "Field 'model' is required."
                }
            })),
        )
            .into_response();
    }

    // 1. Check already-registered models first
    let existing = {
        let guard = st.models.read().unwrap_or_else(|e| e.into_inner());
        let lower = query.to_ascii_lowercase();
        let bare = lower.strip_prefix("sinter/").unwrap_or(&lower);
        guard
            .iter()
            .find(|m| {
                let mid = m.model_id.to_ascii_lowercase();
                let mbare = mid.rsplit('/').next().unwrap_or(&mid);
                mid == lower || mid == bare || mbare == bare || m.model_dir.display().to_string() == query
            })
            .cloned()
    };

    let target_reg = if let Some(reg) = existing {
        reg
    } else {
        // 2. Discover from local catalog and enforce working-set memory budget
        let overlay = build_catalog_overlay(st);
        let q_owned = query.to_string();
        let found = tokio::task::spawn_blocking(move || {
            let (models, _) = crate::catalog::scan_local_catalog(&overlay, &[]);
            let lower = q_owned.to_ascii_lowercase();
            let bare = lower.strip_prefix("sinter/").unwrap_or(&lower);
            models.into_iter().find(|m| {
                let mid = m.id.to_ascii_lowercase();
                let mbare = mid.rsplit('/').next().unwrap_or(&mid);
                mid == lower || mid == bare || mbare == bare || m.path == q_owned
            })
        })
        .await
        .ok()
        .flatten();

        let Some(entry) = found else {
            let detail = format!("No local model or checkpoint matched '{query}'.");
            return (
                StatusCode::NOT_FOUND,
                Json(json!({
                    "ok": false,
                    "error": {
                        "type": "not_found_error",
                        "code": "model_not_found_in_catalog",
                        "message": detail
                    },
                    "detail": detail
                })),
            )
                .into_response();
        };

        if !entry.sinter_loadable {
            let detail = format!(
                "'{}' is a {} checkpoint ({}), not a direct Sinter Metal 4 LLM.",
                entry.id, entry.kind, entry.engine_family
            );
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": {
                        "type": "unsupported_model_type",
                        "code": "model_not_sinter_loadable",
                        "message": detail
                    },
                    "kind": entry.kind,
                    "engine_family": entry.engine_family,
                    "path": entry.path,
                    "detail": detail
                })),
            )
                .into_response();
        }

        let working_set = st.working_set_bytes();
        if entry.estimated_gpu_bytes > working_set {
            let detail = format!(
                "'{}' needs ~{:.1} GB, which exceeds this Mac's {:.1} GB GPU working set.",
                entry.id,
                entry.estimated_gpu_bytes as f64 / 1_073_741_824.0,
                working_set as f64 / 1_073_741_824.0
            );
            return (
                StatusCode::CONFLICT,
                Json(json!({
                    "ok": false,
                    "error": {
                        "type": "memory_budget_exceeded",
                        "code": "memory_budget_exceeded",
                        "message": detail
                    },
                    "estimated_gpu_bytes": entry.estimated_gpu_bytes,
                    "working_set_bytes": working_set,
                    "detail": detail
                })),
            )
                .into_response();
        }

        let model_dir = PathBuf::from(&entry.path);
        match st.ensure_registered_model(&entry.id, &model_dir) {
            Ok(reg) => reg,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "ok": false,
                        "error": {
                            "type": "server_error",
                            "code": "model_register_failed",
                            "message": e
                        },
                        "detail": e
                    })),
                )
                    .into_response();
            }
        }
    };

    let (reply_tx, reply_rx) = oneshot::channel();
    if st
        .worker_tx
        .send(WorkerCmd::LoadModel {
            model_idx: target_reg.idx,
            pin_hot,
            idle_unload_secs,
            reply_tx,
        })
        .is_err()
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "error": {
                    "type": "service_unavailable_error",
                    "code": "gpu_worker_unavailable",
                    "message": "GPU worker unavailable"
                }
            })),
        )
            .into_response();
    }

    match reply_rx.await {
        Ok(Ok((already_loaded, elapsed_ms))) => Json(json!({
            "ok": true,
            "model_id": target_reg.model_id,
            "loaded": true,
            "already_loaded": already_loaded,
            "elapsed_ms": elapsed_ms,
            "pinned": st.metrics.residency_pinned.load(Ordering::Relaxed),
            "residency": st.current_residency(),
            "idle_unload_secs": st.effective_idle_unload_secs(),
            "weight_bytes": st.metrics.weight_bytes.load(Ordering::Relaxed),
            "phys_footprint_bytes": current_phys_footprint_bytes(),
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "error": {
                    "type": "server_error",
                    "code": "model_load_failed",
                    "message": e
                },
                "detail": e
            })),
        )
            .into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "error": {
                    "type": "server_error",
                    "code": "model_load_cancelled",
                    "message": "Model load cancelled"
                }
            })),
        )
            .into_response(),
    }
}

async fn handle_models_load(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<ModelLoadRequest>,
) -> Response {
    let residency_lower = req
        .residency
        .as_deref()
        .unwrap_or("warm")
        .trim()
        .to_ascii_lowercase();
    let pin_hot = match req.pin {
        Some(p) => Some(p),
        None => match residency_lower.as_str() {
            "hot" => Some(true),
            "warm" => Some(false),
            _ => Some(false),
        },
    };
    resolve_and_load_catalog_model(&st, &req.model, pin_hot, req.idle_unload_secs).await
}

async fn handle_models_residency(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<ModelResidencyRequest>,
) -> Response {
    let mode = req.residency.trim().to_ascii_lowercase();
    match mode.as_str() {
        "cold" | "unload" => {
            let (reply_tx, reply_rx) = oneshot::channel();
            if st.worker_tx.send(WorkerCmd::Unload(reply_tx)).is_err() {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "ok": false,
                        "error": {
                            "type": "service_unavailable_error",
                            "code": "gpu_worker_unavailable",
                            "message": "GPU worker unavailable"
                        }
                    })),
                )
                    .into_response();
            }
            match reply_rx.await {
                Ok(rss) => Json(json!({
                    "ok": true,
                    "model_id": st.active_model_snapshot().model_id,
                    "loaded": false,
                    "pinned": false,
                    "residency": "cold",
                    "phys_footprint_bytes": rss,
                }))
                .into_response(),
                Err(_) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "ok": false,
                        "error": {
                            "type": "server_error",
                            "code": "unload_failed",
                            "message": "Unload failed"
                        }
                    })),
                )
                    .into_response(),
            }
        }
        "hot" => {
            let target = req
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| st.active_model_snapshot().model_id);
            resolve_and_load_catalog_model(&st, &target, Some(true), req.idle_unload_secs).await
        }
        "warm" => {
            let target = req
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| st.active_model_snapshot().model_id);
            let idle = req.idle_unload_secs.or_else(|| {
                let cur = st.effective_idle_unload_secs();
                if cur > 0 { Some(cur) } else { Some(1800) }
            });
            resolve_and_load_catalog_model(&st, &target, Some(false), idle).await
        }
        _ => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_residency",
                    "message": "residency must be one of 'hot', 'warm', or 'cold'."
                },
                "detail": "residency must be one of 'hot', 'warm', or 'cold'."
            })),
        )
            .into_response(),
    }
}

async fn handle_warmup(State(st): State<AppState>) -> Response {
    if st.metrics.loaded.load(Ordering::Relaxed) {
        return Json(json!({
            "status": "loaded",
            "loaded": true,
            "already_warm": true,
            "elapsed_ms": 0,
            "supports_vision": st.metrics.vision_loaded.load(Ordering::Relaxed),
        }))
        .into_response();
    }
    let (reply_tx, reply_rx) = oneshot::channel();
    if st.worker_tx.send(WorkerCmd::Warmup(reply_tx)).is_err() {
        return openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "service_unavailable_error",
            "gpu_worker_unavailable",
            "GPU worker unavailable",
        );
    }
    match reply_rx.await {
        Ok(Ok((already_warm, elapsed_ms))) => Json(json!({
            "status": "loaded",
            "loaded": true,
            "already_warm": already_warm,
            "elapsed_ms": elapsed_ms,
            "supports_vision": st.metrics.vision_loaded.load(Ordering::Relaxed),
        }))
        .into_response(),
        Ok(Err(e)) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "warmup_failed",
            e,
        ),
        Err(_) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "warmup_failed",
            "Warmup failed",
        ),
    }
}

async fn handle_unload(State(st): State<AppState>) -> Response {
    let media_unloaded = if let Some(ref media_cfg) = st.media_backend {
        let released =
            crate::media::cancel_active_and_unload_media(media_cfg, &st.active_media_job).await;
        st.metrics.media_warm.store(false, Ordering::Release);
        released
    } else {
        false
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    if st.worker_tx.send(WorkerCmd::Unload(reply_tx)).is_err() {
        return openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "service_unavailable_error",
            "gpu_worker_unavailable",
            "GPU worker unavailable",
        );
    }
    match reply_rx.await {
        Ok(rss) => Json(json!({
            "status": "unloaded",
            "loaded": false,
            "media_unloaded": media_unloaded,
            "phys_footprint_bytes": rss
        }))
        .into_response(),
        Err(_) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "unload_failed",
            "Unload failed",
        ),
    }
}

struct GpuHoldGuard {
    release_tx: Option<oneshot::Sender<()>>,
}

impl Drop for GpuHoldGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.release_tx.take() {
            if tx.send(()).is_err() {
                eprintln!("[sinter/media] GPU worker receiver dropped before handoff release");
            }
        }
    }
}

async fn acquire_gpu_handoff(st: &AppState) -> Result<(GpuHoldGuard, u64), Response> {
    let (unloaded_tx, unloaded_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    if st
        .worker_tx
        .send(WorkerCmd::HoldGpu {
            unloaded: unloaded_tx,
            release: release_rx,
        })
        .is_err()
    {
        return Err(openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "service_unavailable_error",
            "gpu_worker_unavailable",
            "GPU worker unavailable",
        ));
    }
    let guard = GpuHoldGuard {
        release_tx: Some(release_tx),
    };
    match unloaded_rx.await {
        Ok(rss) => Ok((guard, rss)),
        Err(_) => Err(openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "gpu_handoff_unload_failed",
            "GPU handoff unload failed",
        )),
    }
}

const IMAGE_CORESIDE_HEADROOM_BYTES: u64 = 10 * 1024 * 1024 * 1024; // 10 GiB KV/activation/OS safety margin

fn estimate_image_model_gpu_bytes(model: Option<&str>, recipe: Option<&str>) -> u64 {
    let hint = model
        .or(recipe)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if hint.contains("sd15") {
        8 * 1024 * 1024 * 1024
    } else if hint.contains("klein") || hint.contains("sdxl") {
        16 * 1024 * 1024 * 1024
    } else {
        // Conservative peak estimate covering FP16 Flux / Krea2 (~24.5 GiB DiT + 4.1 GiB Qwen3VL +
        // VAE + Metal graph scratch -> ~38-52 GiB RSS) and Qwen-Image 2.1.
        38 * 1024 * 1024 * 1024
    }
}

/// Decide whether still-image generation can safely co-reside alongside Sinter's loaded LLM
/// without triggering a GPU handoff. Requires >= 64 GiB unified RAM AND that
/// `active_llm_bytes + estimated_image_bytes + safety_headroom <= working_set_bytes`.
fn can_coreside_image_generation(
    phys_ram_gb: u64,
    working_set_bytes: u64,
    active_llm_bytes: u64,
    estimated_image_bytes: u64,
) -> bool {
    if phys_ram_gb < 64 || working_set_bytes == 0 {
        return false;
    }
    let needed = active_llm_bytes
        .saturating_add(estimated_image_bytes)
        .saturating_add(IMAGE_CORESIDE_HEADROOM_BYTES);
    needed <= working_set_bytes
}

/// Run a media job inside a cancellation-safe background task that owns the serialized
/// `media_lock` and optional `GpuHoldGuard`.
///
/// - If the HTTP client disconnects mid-flight (Axum drops this future on Stop/timeout),
///   the task immediately cancels the active `sd-server` job (`POST /sdcpp/v1/jobs/{id}/cancel`)
///   and unloads `sd-server` weights before releasing `GpuHoldGuard` and `media_lock`.
/// - On normal completion, if `unload_on_success` is true (video jobs or when a hot-pinned LLM
///   is about to reload immediately), `sd-server` weights are released before releasing the GPU;
///   otherwise `sd-server` stays warm for fast back-to-back image generations until either its
///   own `--weight-residency-ttl` expires, Sinter reloads an LLM, or `/v1/unload` / `SIGTERM` runs.
async fn run_cancel_safe_gpu_held_job<T, J, JFut, U, UFut>(
    media_lock: tokio::sync::OwnedMutexGuard<()>,
    hold_guard: Option<GpuHoldGuard>,
    unload_on_success: bool,
    job: J,
    cancel_and_unload: U,
) -> Result<T, String>
where
    T: Send + 'static,
    J: FnOnce() -> JFut + Send + 'static,
    JFut: std::future::Future<Output = Result<T, String>> + Send + 'static,
    U: FnOnce(bool) -> UFut + Send + 'static,
    UFut: std::future::Future<Output = ()> + Send + 'static,
{
    let (cancel_tx, cancel_rx) = oneshot::channel::<()>();
    let (res_tx, res_rx) = oneshot::channel::<Result<T, String>>();
    tokio::spawn(async move {
        let _media_lock = media_lock;
        let _hold_guard = hold_guard;
        let (cancelled, outcome) = tokio::select! {
            biased;
            _ = cancel_rx => {
                eprintln!("[sinter/media] Media request cancelled mid-flight; cancelling sd-server job and unloading weights");
                (true, None)
            }
            res = job() => (false, Some(res)),
        };
        if cancelled || unload_on_success {
            cancel_and_unload(cancelled).await;
        }
        drop(_hold_guard);
        drop(_media_lock);
        if let Some(res) = outcome {
            if res_tx.send(res).is_err() {
                eprintln!("[sinter/media] HTTP client disconnected before receiving media response");
            }
        }
    });
    let _cancel_on_drop = cancel_tx;
    match res_rx.await {
        Ok(res) => res,
        Err(_) => Err("Media generation task terminated unexpectedly".to_string()),
    }
}

async fn handle_images_generations(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<crate::media::ImageGenRequest>,
) -> Response {
    let Some(ref media_cfg) = st.media_backend else {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            "media_backend_not_configured",
            "Media backend not configured (start sinter with --media-url http://127.0.0.1:8091)",
        );
    };
    let media_lock = Arc::clone(&st.media_gpu_lock).lock_owned().await;
    // Co-reside still-image generation ONLY on >= 64 GiB hosts where Sinter's actual physical
    // footprint (weights + KV cache + vision/drafter) + estimated image model + safety headroom
    // fit inside the Metal working-set budget.
    let phys_ram_gb = crate::device::detect_physical_ram_gb(0);
    let working_set_bytes = st.working_set_bytes();
    let active_llm_bytes = if st.metrics.loaded.load(Ordering::Relaxed) {
        current_phys_footprint_bytes().max(st.metrics.weight_bytes.load(Ordering::Relaxed))
    } else {
        0
    };
    let llm_was_pinned = st.metrics.residency_pinned.load(Ordering::Relaxed);
    let est_img_bytes =
        estimate_image_model_gpu_bytes(req.model.as_deref(), req.recipe.as_deref());
    let hold_guard = if can_coreside_image_generation(
        phys_ram_gb,
        working_set_bytes,
        active_llm_bytes,
        est_img_bytes,
    ) {
        eprintln!(
            "[sinter/media] Running image generation co-resident (ram={} GiB, working_set={:.1} GiB, sinter_phys={:.1} GiB, est_img={:.1} GiB)",
            phys_ram_gb,
            working_set_bytes as f64 / 1_073_741_824.0,
            active_llm_bytes as f64 / 1_073_741_824.0,
            est_img_bytes as f64 / 1_073_741_824.0,
        );
        None
    } else {
        let (guard, unloaded_rss) = match acquire_gpu_handoff(&st).await {
            Ok(v) => v,
            Err(resp) => return resp,
        };
        eprintln!(
            "[sinter/media] Handed GPU to {} for image generation (sinter phys={:.2} GB, working_set={:.1} GiB, prev_llm_phys={:.1} GiB, est_img={:.1} GiB)",
            media_cfg.base_url,
            unloaded_rss as f64 / 1e9,
            working_set_bytes as f64 / 1_073_741_824.0,
            active_llm_bytes as f64 / 1_073_741_824.0,
            est_img_bytes as f64 / 1_073_741_824.0,
        );
        Some(guard)
    };
    // Mark sd-server warm so the next LLM load knows to release sd-server first if needed.
    st.metrics.media_warm.store(true, Ordering::Release);
    // Keep sd-server warm for back-to-back image gens unless a hot-pinned LLM will immediately
    // reload on GpuHoldGuard drop (in which case we must release sd-server before reloading it).
    let unload_on_success = hold_guard.is_some() && llm_was_pinned;
    let job_cfg = media_cfg.clone();
    let unload_cfg = media_cfg.clone();
    let job_slot = Arc::clone(&st.active_media_job);
    let unload_slot = Arc::clone(&st.active_media_job);
    let unload_metrics = Arc::clone(&st.metrics);
    let res = run_cancel_safe_gpu_held_job(
        media_lock,
        hold_guard,
        unload_on_success,
        move || async move { crate::media::run_image_generation(&job_cfg, req, Some(job_slot)).await },
        move |cancelled| async move {
            if cancelled {
                crate::media::cancel_active_and_unload_media(&unload_cfg, &unload_slot).await;
            } else {
                crate::media::unload_media_models(&unload_cfg).await;
            }
            unload_metrics.media_warm.store(false, Ordering::Release);
        },
    )
    .await;
    match res {
        Ok(val) => Json(val).into_response(),
        Err(e) => openai_error_response(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            "image_generation_failed",
            e,
        ),
    }
}

async fn handle_videos_generations(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<crate::media::VideoGenRequest>,
) -> Response {
    let Some(ref media_cfg) = st.media_backend else {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            "media_backend_not_configured",
            "Media backend not configured (start sinter with --media-url http://127.0.0.1:8091)",
        );
    };
    let media_lock = Arc::clone(&st.media_gpu_lock).lock_owned().await;
    let (hold_guard, unloaded_rss) = match acquire_gpu_handoff(&st).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    eprintln!(
        "[sinter/media] Handed GPU to {} for video generation (sinter phys={:.2} GB)",
        media_cfg.base_url,
        unloaded_rss as f64 / 1e9
    );
    st.metrics.media_warm.store(true, Ordering::Release);
    let job_cfg = media_cfg.clone();
    let unload_cfg = media_cfg.clone();
    let job_slot = Arc::clone(&st.active_media_job);
    let unload_slot = Arc::clone(&st.active_media_job);
    let unload_metrics = Arc::clone(&st.metrics);
    let res = run_cancel_safe_gpu_held_job(
        media_lock,
        Some(hold_guard),
        true,
        move || async move { crate::media::run_video_generation(&job_cfg, req, Some(job_slot)).await },
        move |cancelled| async move {
            if cancelled {
                crate::media::cancel_active_and_unload_media(&unload_cfg, &unload_slot).await;
            } else {
                crate::media::unload_media_models(&unload_cfg).await;
            }
            unload_metrics.media_warm.store(false, Ordering::Release);
        },
    )
    .await;
    match res {
        Ok(val) => Json(val).into_response(),
        Err(e) => openai_error_response(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            "video_generation_failed",
            e,
        ),
    }
}

fn spawn_metal_dense_sidecar(
    model_dir: PathBuf,
    model_id: String,
    max_seq: usize,
) -> Result<DenseSidecarClient, String> {
    let tok = Arc::new(QwenTokenizer::load(&model_dir)?);
    let chat_format = detect_chat_format(&model_dir);
    let yn_opt = YesNoTokenIds::from_tokenizer(&tok).ok();
    let (tx, rx) = std_mpsc::channel::<SidecarCmd>();
    let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<(), String>>(1);
    let thread_tok = Arc::clone(&tok);
    let thread_dir = model_dir.clone();
    std::thread::Builder::new()
        .name("sinter-metal-sidecar".into())
        .spawn(move || {
            let mut engine = match DenseEngine::load(&thread_dir, max_seq.min(8192)) {
                Ok(e) => {
                    deliver_sync_ready(&ready_tx, Ok(()));
                    e
                }
                Err(e) => {
                    deliver_sync_ready(&ready_tx, Err(e));
                    return;
                }
            };
            while let Ok(cmd) = rx.recv() {
                objc2::rc::autoreleasepool(|_| match cmd {
                    SidecarCmd::Score(sjob) => {
                        let Some(ref yn) = yn_opt else {
                            deliver_reply(sjob.reply_tx, Err((
                                StatusCode::BAD_REQUEST,
                                "Sidecar tokenizer lacks single-token yes/no IDs".to_string(),
                            )), "score");
                            return;
                        };
                        let doc_ids: Vec<String> =
                            sjob.documents.iter().map(|(id, _)| id.clone()).collect();
                        let batch = match build_score_token_batch(
                            chat_format,
                            &thread_tok,
                            &sjob.query,
                            sjob.question.as_deref(),
                            sjob.documents,
                        ) {
                            Ok(b) => b,
                            Err(e) => {
                                deliver_reply(sjob.reply_tx, Err((StatusCode::BAD_REQUEST, e)), "score");
                                return;
                            }
                        };
                        let suffix_refs: Vec<&[u32]> = batch
                            .candidates
                            .iter()
                            .map(|c| c.suffix_tokens.as_slice())
                            .collect();
                        let res = engine
                            .score_tree_candidates(
                                &batch.shared_prefix,
                                &suffix_refs,
                                &yn.yes_ids,
                                &yn.no_ids,
                            )
                            .map(|(scores, cached)| {
                                let items = doc_ids
                                    .into_iter()
                                    .zip(scores)
                                    .enumerate()
                                    .map(|(index, (id, relevance_score))| ScoreResultItem {
                                        index,
                                        id,
                                        relevance_score,
                                    })
                                    .collect();
                                (items, batch.total_prompt_tokens, cached)
                            })
                            .map_err(|e| (StatusCode::BAD_REQUEST, e));
                        deliver_reply(sjob.reply_tx, res, "score");
                    }
                    SidecarCmd::Embed(ejob) => {
                        deliver_reply(ejob.reply_tx, engine.embed_tokens_batch(&ejob.inputs), "embed");
                    }
                });
            }
        })
        .map_err(|e| format!("Failed spawning Dense sidecar thread: {e}"))?;
    match ready_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err("Dense sidecar thread exited during initialization".to_string()),
    }
    eprintln!(
        "[sinter] Loaded Dense sidecar `{model_id}` from {}",
        model_dir.display()
    );
    Ok(DenseSidecarClient {
        tx,
        tokenizer: tok,
        model_id,
    })
}

// ============================================================================
// Resident Qwen3-ASR Dictation Sidecar (<1.5 GB) & OpenAI Audio Endpoints
// ============================================================================

struct DictationJob {
    samples: Vec<f32>,
    req: crate::qwen3_asr::TranscriptionRequest,
    delta_tx: Option<mpsc::UnboundedSender<String>>,
    reply_tx: oneshot::Sender<Result<crate::qwen3_asr::TranscriptionResult, String>>,
}

struct DictationStreamSession {
    samples: Vec<f32>,
    last_decoded_samples: usize,
    chunk_count: usize,
    last_raw_text: String,
    last_language: String,
    mode: crate::qwen3_asr::DictationMode,
    explicit_mode: bool,
    space_vocab: Vec<String>,
    prompt: Option<String>,
    language: Option<String>,
    updated_at: Instant,
}

#[derive(Clone)]
struct DictationSidecarClient {
    tx: std_mpsc::Sender<DictationJob>,
    model_id: String,
    weight_bytes: u64,
    lora_loaded: bool,
    streams: Arc<tokio::sync::Mutex<std::collections::HashMap<String, DictationStreamSession>>>,
}

fn spawn_metal_dictation_sidecar(
    model_dir: PathBuf,
    model_id: String,
    lora_dir: Option<PathBuf>,
) -> Result<DictationSidecarClient, String> {
    let (tx, rx) = std_mpsc::channel::<DictationJob>();
    let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<(u64, bool), String>>(1);
    let thread_dir = model_dir.clone();
    let thread_lora = lora_dir.clone();
    std::thread::Builder::new()
        .name("sinter-dictation-sidecar".into())
        .spawn(move || {
            let mut engine = match crate::qwen3_asr::Qwen3AsrEngine::load(
                &thread_dir,
                thread_lora.as_deref(),
                crate::qwen3_asr::DEFAULT_DICTATION_MAX_SEQ,
            ) {
                Ok(e) => {
                    if ready_tx.send(Ok((e.total_weight_bytes(), e.lora_loaded))).is_err() {
                        eprintln!("[sinter/dictation] ready_tx closed before reporting initialization");
                    }
                    e
                }
                Err(e) => {
                    if ready_tx.send(Err(e)).is_err() {
                        eprintln!("[sinter/dictation] ready_tx closed before reporting load error");
                    }
                    return;
                }
            };
            while let Ok(job) = rx.recv() {
                objc2::rc::autoreleasepool(|_| {
                    let delta_tx = job.delta_tx;
                    let mut forward_delta = |chunk: &str| {
                        if let Some(ref dtx) = delta_tx {
                            if dtx.send(chunk.to_string()).is_err() {
                                eprintln!("[sinter/dictation] SSE delta receiver closed mid-stream");
                            }
                        }
                    };
                    let res = engine.transcribe_pcm16k(
                        &job.samples,
                        &job.req,
                        if delta_tx.is_some() {
                            Some(&mut forward_delta)
                        } else {
                            None
                        },
                    );
                    deliver_reply(job.reply_tx, res, "dictation");
                });
            }
        })
        .map_err(|e| format!("Failed spawning Qwen3-ASR dictation sidecar thread: {e}"))?;

    let (weight_bytes, lora_loaded) = match ready_rx.recv() {
        Ok(Ok(info)) => info,
        Ok(Err(e)) => return Err(e),
        Err(_) => {
            return Err("Qwen3-ASR dictation sidecar thread exited during initialization".to_string())
        }
    };
    eprintln!(
        "[sinter] Loaded Qwen3-ASR dictation sidecar `{model_id}` ({:.1} MB weights, lora={lora_loaded}) from {}",
        weight_bytes as f64 / 1e6,
        model_dir.display()
    );
    Ok(DictationSidecarClient {
        tx,
        model_id,
        weight_bytes,
        lora_loaded,
        streams: Arc::new(tokio::sync::Mutex::new(std::collections::HashMap::new())),
    })
}

#[derive(Debug, Default)]
struct ParsedTranscriptionHttp {
    audio_bytes: Vec<u8>,
    format_hint: Option<String>,
    sample_rate: Option<u32>,
    channels: Option<u16>,
    prompt: Option<String>,
    language: Option<String>,
    response_format: String,
    mode: crate::qwen3_asr::DictationMode,
    explicit_mode: bool,
    space_vocab: Vec<String>,
    stream: bool,
    max_new_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct JsonTranscriptionPayload {
    audio_base64: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    channels: Option<u16>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    space_vocab: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_new_tokens: Option<usize>,
}

fn parse_space_vocab_field(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[') {
        if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
            return arr
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    trimmed
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';') {
        let p = part.trim();
        if let Some(rest) = p
            .strip_prefix("boundary=")
            .or_else(|| p.strip_prefix("BOUNDARY="))
        {
            let b = rest.trim().trim_matches('"').trim();
            if !b.is_empty() {
                return Some(b.to_string());
            }
        }
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_multipart_transcription(
    content_type: &str,
    body: &[u8],
) -> Result<ParsedTranscriptionHttp, String> {
    let boundary = extract_multipart_boundary(content_type)
        .ok_or("Missing `boundary` parameter in multipart/form-data Content-Type header")?;
    let delim = format!("--{boundary}").into_bytes();
    let mut out = ParsedTranscriptionHttp {
        response_format: "json".to_string(),
        ..Default::default()
    };

    let mut pos = find_subslice(body, &delim)
        .ok_or("Multipart body missing initial boundary")?;

    while pos < body.len() {
        pos += delim.len();
        if body.get(pos..pos + 2) == Some(b"--") {
            break;
        }
        if body.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        } else if body.get(pos..pos + 1) == Some(b"\n") {
            pos += 1;
        }
        let next_pos = match find_subslice(&body[pos..], &delim) {
            Some(rel) => pos + rel,
            None => break,
        };
        let mut part = &body[pos..next_pos];
        if part.ends_with(b"\r\n") {
            part = &part[..part.len() - 2];
        } else if part.ends_with(b"\n") {
            part = &part[..part.len() - 1];
        }
        let (hdr_bytes, val_bytes) = if let Some(h_end) = find_subslice(part, b"\r\n\r\n") {
            (&part[..h_end], &part[h_end + 4..])
        } else if let Some(h_end) = find_subslice(part, b"\n\n") {
            (&part[..h_end], &part[h_end + 2..])
        } else {
            pos = next_pos;
            continue;
        };
        let hdr_str = String::from_utf8_lossy(hdr_bytes);
        let mut field_name: Option<String> = None;
        let mut filename: Option<String> = None;
        for line in hdr_str.lines() {
            if line.to_ascii_lowercase().starts_with("content-disposition:") {
                for seg in line.split(';') {
                    let s = seg.trim();
                    if let Some(v) = s.strip_prefix("name=") {
                        field_name = Some(v.trim_matches('"').to_string());
                    } else if let Some(v) = s.strip_prefix("filename=") {
                        filename = Some(v.trim_matches('"').to_string());
                    }
                }
            }
        }
        match field_name.as_deref() {
            Some("file") | Some("audio") => {
                out.audio_bytes = val_bytes.to_vec();
                if out.format_hint.is_none() {
                    if let Some(fname) = filename {
                        if let Some(ext) = std::path::Path::new(&fname)
                            .extension()
                            .and_then(|e| e.to_str())
                        {
                            out.format_hint = Some(ext.to_ascii_lowercase());
                        }
                    }
                }
            }
            Some("prompt") => {
                let v = String::from_utf8_lossy(val_bytes).trim().to_string();
                if !v.is_empty() {
                    out.prompt = Some(v);
                }
            }
            Some("language") => {
                let v = String::from_utf8_lossy(val_bytes).trim().to_string();
                if !v.is_empty() {
                    out.language = Some(v);
                }
            }
            Some("response_format") => {
                let v = String::from_utf8_lossy(val_bytes).trim().to_ascii_lowercase();
                if !v.is_empty() {
                    out.response_format = v;
                }
            }
            Some("mode") => {
                let v = String::from_utf8_lossy(val_bytes).trim().to_string();
                if !v.is_empty() {
                    out.mode = crate::qwen3_asr::DictationMode::parse(Some(&v));
                    out.explicit_mode = true;
                }
            }
            Some("space_vocab") => {
                let v = String::from_utf8_lossy(val_bytes);
                out.space_vocab.extend(parse_space_vocab_field(&v));
            }
            Some("stream") => {
                let v = String::from_utf8_lossy(val_bytes).trim().to_ascii_lowercase();
                out.stream = matches!(v.as_str(), "true" | "1" | "yes");
            }
            Some("format") => {
                let v = String::from_utf8_lossy(val_bytes).trim().to_ascii_lowercase();
                if !v.is_empty() {
                    out.format_hint = Some(v);
                }
            }
            Some("sample_rate") => {
                if let Ok(sr) = String::from_utf8_lossy(val_bytes).trim().parse::<u32>() {
                    out.sample_rate = Some(sr);
                }
            }
            Some("channels") => {
                if let Ok(ch) = String::from_utf8_lossy(val_bytes).trim().parse::<u16>() {
                    out.channels = Some(ch);
                }
            }
            Some("max_new_tokens") => {
                if let Ok(n) = String::from_utf8_lossy(val_bytes).trim().parse::<usize>() {
                    out.max_new_tokens = Some(n);
                }
            }
            _ => {}
        }
        pos = next_pos;
    }

    if out.audio_bytes.is_empty() {
        return Err("Multipart request missing non-empty `file` audio part".to_string());
    }
    Ok(out)
}

fn parse_transcription_http_request(
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<ParsedTranscriptionHttp, String> {
    let ct = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let ct_lower = ct.to_ascii_lowercase();
    if ct_lower.starts_with("multipart/form-data") {
        return parse_multipart_transcription(ct, body);
    }
    let payload: JsonTranscriptionPayload = serde_json::from_slice(body)
        .map_err(|e| format!("Invalid JSON transcription payload: {e}"))?;
    let b64_clean = payload
        .audio_base64
        .trim()
        .split_once(',')
        .map(|(_, rest)| rest)
        .unwrap_or(payload.audio_base64.trim());
    let audio_bytes = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        b64_clean,
    )
    .map_err(|e| format!("Invalid base64 in `audio_base64`: {e}"))?;
    let explicit_mode = payload
        .mode
        .as_deref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    Ok(ParsedTranscriptionHttp {
        audio_bytes,
        format_hint: payload.format,
        sample_rate: payload.sample_rate,
        channels: payload.channels,
        prompt: payload.prompt,
        language: payload.language,
        response_format: payload
            .response_format
            .unwrap_or_else(|| "json".to_string())
            .to_ascii_lowercase(),
        mode: crate::qwen3_asr::DictationMode::parse(payload.mode.as_deref()),
        explicit_mode,
        space_vocab: payload.space_vocab,
        stream: payload.stream,
        max_new_tokens: payload.max_new_tokens,
    })
}

fn format_transcription_response(
    res: &crate::qwen3_asr::TranscriptionResult,
    response_format: &str,
    model_id: &str,
) -> Response {
    match response_format {
        "text" => (StatusCode::OK, res.text.clone()).into_response(),
        "srt" => {
            let secs = res.duration_secs.max(0.1);
            let h = (secs as u32) / 3600;
            let m = ((secs as u32) % 3600) / 60;
            let s = (secs as u32) % 60;
            let ms = ((secs - secs.floor()) * 1000.0).round() as u32;
            let body = format!("1\n00:00:00,000 --> {h:02}:{m:02}:{s:02},{ms:03}\n{}\n", res.text);
            (StatusCode::OK, body).into_response()
        }
        "vtt" => {
            let secs = res.duration_secs.max(0.1);
            let h = (secs as u32) / 3600;
            let m = ((secs as u32) % 3600) / 60;
            let s = (secs as u32) % 60;
            let ms = ((secs - secs.floor()) * 1000.0).round() as u32;
            let body = format!("WEBVTT\n\n00:00:00.000 --> {h:02}:{m:02}:{s:02}.{ms:03}\n{}\n", res.text);
            (StatusCode::OK, body).into_response()
        }
        "verbose_json" => (
            StatusCode::OK,
            Json(json!({
                "task": "transcribe",
                "language": res.language,
                "duration": res.duration_secs,
                "text": res.text,
                "model": model_id,
                "sinter": {
                    "audio_tokens": res.audio_tokens,
                    "generated_tokens": res.generated_tokens,
                    "audio_encode_ms": res.audio_encode_ms,
                    "prefill_ms": res.prefill_ms,
                    "decode_ms": res.decode_ms,
                    "total_ms": res.total_ms,
                }
            })),
        )
            .into_response(),
        _ => (
            StatusCode::OK,
            Json(json!({
                "text": res.text,
                "language": res.language,
                "duration": res.duration_secs,
                "latency_ms": res.total_ms,
            })),
        )
            .into_response(),
    }
}

async fn handle_audio_transcriptions(
    State(st): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(ref sidecar) = st.dictation_sidecar else {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "dictation_sidecar_not_configured",
            "Audio transcription requires `--dictation-model <repo_or_path>` sidecar (e.g. Qwen/Qwen3-ASR-0.6B)".to_string(),
        );
    };
    let parsed = match parse_transcription_http_request(&headers, &body) {
        Ok(p) => p,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_audio_request",
                e,
            );
        }
    };
    let decoded = match crate::audio::decode_audio_bytes(
        &parsed.audio_bytes,
        parsed.format_hint.as_deref(),
        parsed.sample_rate,
        parsed.channels,
    ) {
        Ok(d) => d,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "audio_decode_failed",
                e,
            );
        }
    };

    let req = crate::qwen3_asr::TranscriptionRequest {
        prompt: parsed.prompt,
        language: parsed.language,
        mode: parsed.mode,
        explicit_mode: parsed.explicit_mode,
        space_vocab: parsed.space_vocab,
        max_new_tokens: parsed.max_new_tokens,
        prefix_text: None,
    };

    if parsed.stream {
        let (delta_tx, mut delta_rx) = mpsc::unbounded_channel::<String>();
        let (reply_tx, reply_rx) = oneshot::channel();
        if sidecar
            .tx
            .send(DictationJob {
                samples: decoded.samples,
                req,
                delta_tx: Some(delta_tx),
                reply_tx,
            })
            .is_err()
        {
            return openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "dictation_sidecar_unavailable",
                "Dictation sidecar worker channel closed".to_string(),
            );
        }
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            while let Some(delta) = delta_rx.recv().await {
                let ev = json!({
                    "type": "transcript.text.delta",
                    "delta": delta,
                });
                if sse_tx
                    .send(Ok(Event::default().data(ev.to_string())))
                    .is_err()
                {
                    return;
                }
            }
            match reply_rx.await {
                Ok(Ok(res)) => {
                    let done = json!({
                        "type": "transcript.text.done",
                        "text": res.text,
                        "language": res.language,
                        "duration": res.duration_secs,
                        "latency_ms": res.total_ms,
                    });
                    if sse_tx
                        .send(Ok(Event::default().data(done.to_string())))
                        .is_err()
                    {
                        return;
                    }
                }
                Ok(Err(err)) => {
                    let ev = json!({
                        "type": "error",
                        "error": { "message": err, "type": "server_error" }
                    });
                    if sse_tx
                        .send(Ok(Event::default().data(ev.to_string())))
                        .is_err()
                    {
                        return;
                    }
                }
                Err(_) => {
                    let ev = json!({
                        "type": "error",
                        "error": { "message": "Dictation worker cancelled", "type": "server_error" }
                    });
                    if sse_tx
                        .send(Ok(Event::default().data(ev.to_string())))
                        .is_err()
                    {
                        return;
                    }
                }
            }
            if sse_tx.send(Ok(Event::default().data("[DONE]"))).is_err() {
                eprintln!("[sinter/dictation] SSE client disconnected before [DONE]");
            }
        });
        return Sse::new(UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if sidecar
        .tx
        .send(DictationJob {
            samples: decoded.samples,
            req,
            delta_tx: None,
            reply_tx,
        })
        .is_err()
    {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "dictation_sidecar_unavailable",
            "Dictation sidecar worker channel closed".to_string(),
        );
    }

    match reply_rx.await {
        Ok(Ok(res)) => {
            format_transcription_response(&res, &parsed.response_format, &sidecar.model_id)
        }
        Ok(Err(e)) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "transcription_failed",
            e,
        ),
        Err(_) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "dictation_worker_dropped",
            "Dictation sidecar worker dropped response channel".to_string(),
        ),
    }
}

#[derive(Debug, Default, Deserialize)]
struct AudioStreamQuery {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    channels: Option<u16>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    space_vocab: Option<String>,
    #[serde(default)]
    r#final: Option<bool>,
    #[serde(default)]
    reset: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct AudioStreamJsonPayload {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    audio_base64: Option<String>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    channels: Option<u16>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    space_vocab: Option<Vec<String>>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    r#final: bool,
    #[serde(default)]
    reset: bool,
    #[serde(default)]
    decode_now: Option<bool>,
}

/// Chunked streaming clause endpoint (`POST /v1/audio/stream`) for Mahi's `AVAudioEngine` + VAD.
///
/// Accepts either JSON (`audio_base64` + `session_id` + `final`) or raw binary PCM
/// (`Content-Type: audio/pcm` / `application/octet-stream` with query params) so 20 ms+ PCM frames
/// can be pushed incrementally and decoded with Qwen3-ASR streaming prefix rollback.
async fn handle_audio_stream(
    State(st): State<AppState>,
    Query(q): Query<AudioStreamQuery>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(ref sidecar) = st.dictation_sidecar else {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "dictation_sidecar_not_configured",
            "Streaming dictation requires `--dictation-model <repo_or_path>` sidecar".to_string(),
        );
    };

    let ct = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (
        session_id,
        chunk_samples,
        mode_opt,
        vocab_opt,
        prompt_opt,
        lang_opt,
        is_final,
        reset,
        decode_now,
    ) = if ct.starts_with("application/json") {
        let p: AudioStreamJsonPayload = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_audio_stream_json",
                    format!("Invalid /v1/audio/stream JSON: {e}"),
                );
            }
        };
        let samples = if let Some(ref b64) = p.audio_base64 {
            let clean = b64
                .trim()
                .split_once(',')
                .map(|(_, rest)| rest)
                .unwrap_or(b64.trim());
            if clean.is_empty() {
                Vec::new()
            } else {
                let raw = match base64::Engine::decode(
                    &base64::engine::general_purpose::STANDARD,
                    clean,
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        return openai_error_response(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "invalid_base64_audio",
                            format!("Invalid base64 audio chunk: {e}"),
                        );
                    }
                };
                match crate::audio::decode_audio_bytes(
                    &raw,
                    p.format.as_deref().or(Some("pcm_s16le")),
                    p.sample_rate.or(Some(crate::audio::QWEN3_ASR_SAMPLE_RATE)),
                    p.channels.or(Some(1)),
                ) {
                    Ok(d) => d.samples,
                    Err(e) => {
                        return openai_error_response(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "audio_decode_failed",
                            e,
                        );
                    }
                }
            }
        } else {
            Vec::new()
        };
        (
            p.session_id
                .or(q.session_id)
                .unwrap_or_else(|| format!("asr-{}", now_unix_ms())),
            samples,
            p.mode.or(q.mode),
            p.space_vocab
                .or_else(|| q.space_vocab.as_deref().map(parse_space_vocab_field)),
            p.prompt.or(q.prompt),
            p.language.or(q.language),
            p.r#final || q.r#final.unwrap_or(false),
            p.reset || q.reset.unwrap_or(false),
            p.decode_now,
        )
    } else {
        let samples = if body.is_empty() {
            Vec::new()
        } else {
            match crate::audio::decode_audio_bytes(
                &body,
                q.format.as_deref().or(Some("pcm_s16le")),
                q.sample_rate.or(Some(crate::audio::QWEN3_ASR_SAMPLE_RATE)),
                q.channels.or(Some(1)),
            ) {
                Ok(d) => d.samples,
                Err(e) => {
                    return openai_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "audio_decode_failed",
                        e,
                    );
                }
            }
        };
        (
            q.session_id
                .unwrap_or_else(|| format!("asr-{}", now_unix_ms())),
            samples,
            q.mode,
            q.space_vocab.as_deref().map(parse_space_vocab_field),
            q.prompt,
            q.language,
            q.r#final.unwrap_or(false),
            q.reset.unwrap_or(false),
            None,
        )
    };

    // Cap per-session accumulated audio at 60 s (960,000 samples = ~3.8 MB) and prune stale sessions (>5m).
    const MAX_STREAM_SAMPLES: usize = 16_000 * 60;
    const MIN_INCREMENTAL_STEP_SAMPLES: usize = 16_000 / 2; // 500 ms default cadence

    let (should_decode, snap_samples, req, prev_text) = {
        let mut guard = sidecar.streams.lock().await;
        let now = Instant::now();
        guard.retain(|_, s| now.duration_since(s.updated_at) < Duration::from_secs(300));
        if reset {
            guard.remove(&session_id);
        }
        let sess = guard.entry(session_id.clone()).or_insert_with(|| DictationStreamSession {
            samples: Vec::new(),
            last_decoded_samples: 0,
            chunk_count: 0,
            last_raw_text: String::new(),
            last_language: String::new(),
            mode: crate::qwen3_asr::DictationMode::Verbatim,
            explicit_mode: false,
            space_vocab: Vec::new(),
            prompt: None,
            language: None,
            updated_at: now,
        });
        sess.updated_at = now;
        if let Some(ref m) = mode_opt {
            sess.mode = crate::qwen3_asr::DictationMode::parse(Some(m));
            sess.explicit_mode = true;
        }
        if let Some(v) = vocab_opt {
            sess.space_vocab = v;
        }
        if let Some(p) = prompt_opt {
            sess.prompt = Some(p);
        }
        if let Some(l) = lang_opt {
            sess.language = Some(l);
        }
        if !chunk_samples.is_empty() {
            let room = MAX_STREAM_SAMPLES.saturating_sub(sess.samples.len());
            let take = chunk_samples.len().min(room);
            sess.samples.extend_from_slice(&chunk_samples[..take]);
        }

        let new_samples = sess.samples.len().saturating_sub(sess.last_decoded_samples);
        let trigger = is_final
            || decode_now.unwrap_or(false)
            || new_samples >= MIN_INCREMENTAL_STEP_SAMPLES;

        // Prefix rollback strategy matching Qwen3-ASR streaming (`unfixed_chunk_num=2`, rollback last 3 words)
        let prefix_text = if sess.chunk_count >= 2 && !sess.last_raw_text.is_empty() {
            let words: Vec<&str> = sess.last_raw_text.split_whitespace().collect();
            if words.len() > 3 {
                Some(format!("{} ", words[..words.len() - 3].join(" ")))
            } else {
                None
            }
        } else {
            None
        };

        let effective_language = sess.language.clone().or_else(|| {
            if prefix_text.is_some() && !sess.last_language.is_empty() {
                Some(sess.last_language.clone())
            } else {
                None
            }
        });
        let req = crate::qwen3_asr::TranscriptionRequest {
            prompt: sess.prompt.clone(),
            language: effective_language,
            mode: sess.mode,
            explicit_mode: sess.explicit_mode,
            space_vocab: sess.space_vocab.clone(),
            max_new_tokens: None,
            prefix_text,
        };
        let prev = sess.last_raw_text.clone();
        let snap = if trigger {
            sess.samples.clone()
        } else {
            Vec::new()
        };
        (trigger, snap, req, prev)
    };

    if !should_decode || snap_samples.is_empty() {
        if is_final {
            let mut guard = sidecar.streams.lock().await;
            let removed = guard.remove(&session_id);
            let (text, lang, dur) = removed
                .map(|s| {
                    let dur = s.samples.len() as f32 / 16_000.0;
                    (s.last_raw_text, s.last_language, dur)
                })
                .unwrap_or_default();
            return (
                StatusCode::OK,
                Json(json!({
                    "session_id": session_id,
                    "text": text,
                    "delta": "",
                    "language": lang,
                    "is_final": true,
                    "duration_secs": dur,
                    "latency_ms": 0.0,
                })),
            )
                .into_response();
        }
        return (
            StatusCode::OK,
            Json(json!({
                "session_id": session_id,
                "text": prev_text,
                "delta": "",
                "is_final": false,
                "buffered": true,
            })),
        )
            .into_response();
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if sidecar
        .tx
        .send(DictationJob {
            samples: snap_samples.clone(),
            req,
            delta_tx: None,
            reply_tx,
        })
        .is_err()
    {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "dictation_sidecar_unavailable",
            "Dictation sidecar worker channel closed".to_string(),
        );
    }

    match reply_rx.await {
        Ok(Ok(res)) => {
            let delta = if res.text.starts_with(&prev_text) {
                res.text[prev_text.len()..].to_string()
            } else {
                res.text.clone()
            };
            {
                let mut guard = sidecar.streams.lock().await;
                if is_final {
                    guard.remove(&session_id);
                } else if let Some(sess) = guard.get_mut(&session_id) {
                    sess.last_decoded_samples = snap_samples.len();
                    sess.chunk_count += 1;
                    sess.last_raw_text = res.text.clone();
                    sess.last_language = res.language.clone();
                }
            }
            (
                StatusCode::OK,
                Json(json!({
                    "session_id": session_id,
                    "text": res.text,
                    "delta": delta,
                    "language": res.language,
                    "is_final": is_final,
                    "duration_secs": res.duration_secs,
                    "latency_ms": res.total_ms,
                })),
            )
                .into_response()
        }
        Ok(Err(e)) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "stream_transcription_failed",
            e,
        ),
        Err(_) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "dictation_worker_dropped",
            "Dictation sidecar worker dropped response channel".to_string(),
        ),
    }
}

fn load_prefix_into_metal_slot(
    target_slot: usize,
    shared_prefix: &[u32],
    eng: &mut SinterEngine,
    prefix_cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
    metrics: &StatusMetrics,
) -> Result<(Option<Arc<StateSnapshot>>, usize), String> {
    let prefix_len = shared_prefix.len();
    if prefix_len == 0 {
        eng.reset_slot(target_slot)?;
        return Ok((None, 0));
    }
    let mut best_idx: Option<usize> = None;
    let mut best_len = 0usize;
    for (idx, (snap, _)) in prefix_cache.iter().enumerate() {
        if snap.vision_hash() == 0
            && snap.tokens.len() <= prefix_len
            && snap.tokens.len() > best_len
            && shared_prefix.starts_with(&snap.tokens)
        {
            best_len = snap.tokens.len();
            best_idx = Some(idx);
        }
    }
    if let Some(idx) = best_idx {
        let (snap, pinned) = prefix_cache.remove(idx).unwrap();
        if best_len == prefix_len {
            eng.restore_slot(target_slot, &snap)?;
            prefix_cache.push_back((Arc::clone(&snap), pinned));
            return Ok((Some(snap), prefix_len));
        }
        eng.restore_slot(target_slot, &snap)?;
        prefix_cache.push_back((snap, pinned));
        eng.prefill_tokens_slot(target_slot, &shared_prefix[best_len..], false)?;
        let snap_full = Arc::new(eng.snapshot_slot(target_slot, shared_prefix.to_vec())?);
        if prefix_len >= 64 {
            push_prefix_snapshot(prefix_cache, Arc::clone(&snap_full), false, metrics);
        }
        return Ok((Some(snap_full), best_len));
    }
    eng.reset_slot(target_slot)?;
    eng.prefill_tokens_slot(target_slot, shared_prefix, false)?;
    let snap_full = Arc::new(eng.snapshot_slot(target_slot, shared_prefix.to_vec())?);
    if prefix_len >= 64 {
        push_prefix_snapshot(prefix_cache, Arc::clone(&snap_full), false, metrics);
    }
    Ok((Some(snap_full), 0))
}

fn execute_metal_score_job(
    slot_id: usize,
    spare_slot: Option<usize>,
    job: &ScoreJob,
    eng: &mut SinterEngine,
    prefix_cache: &mut VecDeque<(Arc<StateSnapshot>, bool)>,
    tokenizer: &QwenTokenizer,
    metrics: &StatusMetrics,
) -> Result<(Vec<f32>, usize), String> {
    let yn = YesNoTokenIds::from_tokenizer(tokenizer)?;
    eng.ensure_slot(slot_id)?;

    let prefix_len = job.shared_prefix.len();
    if prefix_len >= eng.max_seq() {
        return Err(format!(
            "Score query prefix length {prefix_len} exceeds max_seq {}",
            eng.max_seq()
        ));
    }
    for (idx, c) in job.candidates.iter().enumerate() {
        let tot = prefix_len + c.suffix_tokens.len();
        if tot >= eng.max_seq() || c.suffix_tokens.is_empty() {
            return Err(format!(
                "Score candidate {idx} length {tot} invalid for max_seq {}",
                eng.max_seq()
            ));
        }
    }

    // Fast path 1: Dense models score ALL candidates in packed tree-masked batch + subset Yes/No head.
    if matches!(eng, SinterEngine::Dense(_)) {
        let (_snap, base_cached) =
            load_prefix_into_metal_slot(slot_id, &job.shared_prefix, eng, prefix_cache, metrics)?;
        let suffix_refs: Vec<&[u32]> = job
            .candidates
            .iter()
            .map(|c| c.suffix_tokens.as_slice())
            .collect();
        let SinterEngine::Dense(de) = eng else {
            unreachable!();
        };
        let scores = de.score_tree_candidates_slot(
            slot_id,
            prefix_len,
            &suffix_refs,
            &yn.yes_ids,
            &yn.no_ids,
        )?;
        let extra_cached = prefix_len * job.candidates.len().saturating_sub(1);
        return Ok((scores, base_cached + extra_cached));
    }

    // Fast path 2: Qwen4 models with a spare slot clone the prefix GPU->GPU via Metal blit
    // instead of round-tripping 63 MB DeltaNet state through CPU RAM per candidate.
    if matches!(eng, SinterEngine::Qwen4(_)) {
        if let Some(ws) = spare_slot {
            if ws != slot_id {
                eng.ensure_slot(ws)?;
                let (_snap, mut cached_tokens) =
                    load_prefix_into_metal_slot(ws, &job.shared_prefix, eng, prefix_cache, metrics)?;
                let SinterEngine::Qwen4(q4) = eng else {
                    unreachable!();
                };
                let mut scores = Vec::with_capacity(job.candidates.len());
                for (idx, cand) in job.candidates.iter().enumerate() {
                    q4.copy_slot_gpu(ws, slot_id)?;
                    if idx > 0 {
                        cached_tokens += prefix_len;
                    }
                    q4.prefill_tokens_slot(slot_id, &cand.suffix_tokens, true)?;
                    scores.push(score_yes_no_logits(
                        q4.logits_slice(),
                        &yn.yes_ids,
                        &yn.no_ids,
                    ));
                }
                return Ok((scores, cached_tokens));
            }
        }
    }

    // Standard fallback for Hybrid / StandardMoe (or Qwen4 with all slots busy)
    let (prefix_snap, mut cached_tokens) =
        load_prefix_into_metal_slot(slot_id, &job.shared_prefix, eng, prefix_cache, metrics)?;
    let mut scores = Vec::with_capacity(job.candidates.len());
    for (idx, cand) in job.candidates.iter().enumerate() {
        if let Some(ref snap) = prefix_snap {
            eng.restore_slot(slot_id, snap)?;
            if idx > 0 {
                cached_tokens += prefix_len;
            }
        } else {
            eng.reset_slot(slot_id)?;
        }
        eng.prefill_tokens_slot(slot_id, &cand.suffix_tokens, true)?;
        let prob = score_yes_no_logits(eng.logits_slice(), &yn.yes_ids, &yn.no_ids);
        scores.push(prob);
    }

    Ok((scores, cached_tokens))
}

async fn maybe_compact_request_messages(
    st: &AppState,
    messages: &mut Vec<ChatMessage>,
    tools: Option<&[Value]>,
) -> Result<Vec<String>, (StatusCode, String)> {
    let embed_info = st.embed_sidecar.as_ref().map(|es| {
        (
            es.model_id.as_str(),
            es.tokenizer.as_ref(),
            es.tx.clone(),
        )
    });

    let salience_scores = if st.ranked_compaction.enabled
        && !st.main_is_dense
        && messages.len() > st.ranked_compaction.keep_recent_messages + 1
    {
        let sys_end = messages
            .iter()
            .take_while(|m| {
                matches!(
                    m.role.trim().to_ascii_lowercase().as_str(),
                    "system" | "developer"
                )
            })
            .count();
        let eff_keep = st
            .ranked_compaction
            .keep_recent_messages
            .max(2)
            .min(messages.len().saturating_sub(sys_end));
        let split_idx = choose_safe_split_index(messages, sys_end, eff_keep);
        if split_idx > sys_end {
            let cache = CompactMemoryCache::global();
            let mut cursor = 0usize;
            let mut folded_spans = Vec::with_capacity(split_idx - sys_end);
            for (idx, m) in messages[..split_idx].iter().enumerate() {
                let len = cache.cached_message_tokens(st.chat_format, &st.tokenizer, m);
                if idx >= sys_end {
                    folded_spans.push((cursor, cursor + len));
                }
                cursor += len;
            }
            let (tx, rx) = oneshot::channel();
            if st
                .worker_tx
                .send(WorkerCmd::QsaSalience {
                    spans: folded_spans,
                    reply_tx: tx,
                })
                .is_ok()
            {
                rx.await.ok().flatten()
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    maybe_compact_messages_hybrid(
        &st.ranked_compaction,
        st.max_seq,
        st.chat_format,
        &st.tokenizer,
        messages,
        tools,
        st.judge_sidecar.as_ref(),
        embed_info.as_ref().map(|(id, tok, tx)| {
            (
                *id,
                *tok,
                |ejob| {
                    tx.send(SidecarCmd::Embed(ejob))
                        .map_err(|_| "Embed sidecar worker unavailable".to_string())
                },
            )
        }),
        salience_scores.as_deref(),
        |sjob| {
            st.worker_tx
                .send(WorkerCmd::Score(sjob))
                .map_err(|_| "GPU worker unavailable".to_string())
        },
    )
    .await
}

async fn handle_score(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<ScoreHttpRequest>,
) -> Response {
    let explicit_main = req
        .model
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case(&st.model_id));
    let (status, body) = if let (Some(sidecar), false) = (&st.judge_sidecar, explicit_main) {
        execute_score_with_sidecar(sidecar, req).await
    } else {
        execute_score_http(st.chat_format, &st.tokenizer, &st.model_id, req, |sjob| {
            st.worker_tx
                .send(WorkerCmd::Score(sjob))
                .map_err(|_| "GPU worker unavailable".to_string())
        })
        .await
    };
    (status, Json(body)).into_response()
}

async fn handle_compact(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<CompactHttpRequest>,
) -> Response {
    let embed_info = st.embed_sidecar.as_ref().map(|es| {
        (
            es.model_id.as_str(),
            es.tokenizer.as_ref(),
            es.tx.clone(),
        )
    });

    let (status, body) = execute_compact_hybrid_http(
        st.chat_format,
        &st.tokenizer,
        &st.model_id,
        st.max_seq,
        &st.ranked_compaction,
        req,
        st.judge_sidecar.as_ref(),
        embed_info.as_ref().map(|(id, tok, tx)| {
            (
                *id,
                *tok,
                |ejob| {
                    tx.send(SidecarCmd::Embed(ejob))
                        .map_err(|_| "Embed sidecar worker unavailable".to_string())
                },
            )
        }),
        |sjob| {
            st.worker_tx
                .send(WorkerCmd::Score(sjob))
                .map_err(|_| "GPU worker unavailable".to_string())
        },
    )
    .await;
    (status, Json(body)).into_response()
}

async fn handle_embeddings(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<EmbeddingHttpRequest>,
) -> Response {
    let explicit_main = req
        .model
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case(&st.model_id));
    let (status, body) = if let (Some(es), false) = (&st.embed_sidecar, explicit_main) {
        execute_embeddings_http(&es.tokenizer, &es.model_id, req, |ejob| es.send_embed(ejob))
            .await
    } else {
        execute_embeddings_http(&st.tokenizer, &st.model_id, req, |ejob| {
            st.worker_tx
                .send(WorkerCmd::Embed(ejob))
                .map_err(|_| "GPU worker unavailable".to_string())
        })
        .await
    };
    (status, Json(body)).into_response()
}

async fn handle_chat_completions(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<ChatCompletionRequest>,
) -> Response {
    let reg = match resolve_or_register_chat_model(&st, req.model.as_deref()).await {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let effort_str = req.reasoning_effort.as_deref().or_else(|| {
        req.reasoning
            .as_ref()
            .and_then(|r| r.get("effort"))
            .and_then(|v| v.as_str())
    });
    let (effort_enable_thinking, effort_budget) = resolve_reasoning_effort(effort_str);
    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking)
        .or(req.enable_thinking)
        .or(effort_enable_thinking)
        .unwrap_or(reg.thinking_default);
    let preserve_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.preserve_thinking)
        .unwrap_or(false);

    let mut messages = req.messages.clone();
    if let Some(ref sys) = st.default_system_prompt {
        if !messages.first().is_some_and(|m| {
            matches!(
                m.role.trim().to_ascii_lowercase().as_str(),
                "system" | "developer"
            )
        }) {
            messages.insert(
                0,
                ChatMessage {
                    role: "system".to_string(),
                    content: Some(Value::String(sys.clone())),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: None,
                },
            );
        }
    }
    let denied_targets =
        match maybe_compact_request_messages(&st, &mut messages, req.tools.as_deref()).await {
            Ok(d) => d,
            Err((status, msg)) => {
                return openai_error_for_status(status, msg);
            }
        };
    let last_is_assistant = messages.last().is_some_and(|m| m.role == "assistant");
    let continue_final_message = req.continue_final_message.unwrap_or(last_is_assistant);

    let tpl_opts = ChatTemplateOptions {
        enable_thinking,
        preserve_thinking,
        add_generation_prompt: !continue_final_message,
        continue_final_message,
        reasoning_effort: effort_str.map(|s| s.to_string()),
    };

    let images = match crate::tokenizer::extract_message_images(&messages) {
        Ok(imgs) => imgs,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_image_input",
                e,
            );
        }
    };
    let spec_img_ph = crate::model_spec::lookup_llm_spec_for_dir(&reg.model_dir)
        .and_then(|s| s.vision)
        .and_then(|v| v.image_placeholder);
    let formatted = match crate::tokenizer::apply_chat_template_with_image_placeholder(
        reg.chat_format,
        &messages,
        req.tools.as_deref(),
        &tpl_opts,
        spec_img_ph.as_deref(),
    ) {
        Ok(s) => s,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "chat_template_failed",
                e,
            );
        }
    };
    let prompt_tokens = match if reg.chat_format == ChatFormat::Llama3 {
        reg.tokenizer.encode_no_special(&formatted)
    } else {
        reg.tokenizer.encode(&formatted)
    } {
        Ok(ids) => ids,
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "tokenize_failed",
                e,
            );
        }
    };
    let started_in_thinking = if !matches!(
        reg.chat_format,
        ChatFormat::QwenChatMl | ChatFormat::Qwen4 | ChatFormat::MistralTekken | ChatFormat::MuseGlimmer
    ) {
        false
    } else if continue_final_message && last_is_assistant {
        let last_txt = messages
            .last()
            .and_then(|m| m.content.as_ref())
            .and_then(|v| v.as_str())
            .unwrap_or("");
        (last_txt.contains("<think>") && !last_txt.contains("</think>"))
            || (last_txt.contains("[THINK]") && !last_txt.contains("[/THINK]"))
    } else {
        enable_thinking
    };

    // Identify reusable prefix cache breakpoints:
    //  1) Every explicit `cache_control` marker (message-level or intra-message content block,
    //     e.g. Mahi's stable prefix ahead of per-turn ranked recall slices).
    //  2) Automatic system-prompt boundary when message 0 is `system` (>= 64 tokens).
    let cache_breakpoints = compute_cache_breakpoints(
        reg.chat_format,
        &reg.tokenizer,
        &messages,
        req.tools.as_deref(),
        &prompt_tokens,
        enable_thinking,
        preserve_thinking,
        effort_str,
    );

    let model_name = req.model.unwrap_or_else(|| reg.model_id.clone());
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(2048);
    let thinking_budget = clamp_thinking_budget_for_max_tokens(
        resolve_thinking_budget(
            req.thinking_budget,
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.thinking_budget)
                .or(effort_budget),
            st.default_thinking_budget,
        ),
        max_tokens,
        started_in_thinking,
    );
    let temperature = req.temperature.unwrap_or(0.7);
    let presence_penalty = resolve_presence_penalty(
        req.presence_penalty,
        req.repetition_penalty,
        req.frequency_penalty,
        st.default_presence_penalty,
        temperature,
        started_in_thinking,
        reg.is_qwen_thinking_model,
    );
    let frequency_penalty = resolve_frequency_penalty(
        req.frequency_penalty,
        st.default_frequency_penalty,
        temperature,
    );
    let sampling = SamplingParams {
        temperature,
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(20),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        presence_penalty,
        frequency_penalty,
        seed: req.seed,
    };
    let stop_sequences = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let include_usage = req.stream_options.as_ref().map(|o| o.include_usage).unwrap_or(false);

    let schema_guard = req
        .response_format
        .as_ref()
        .and_then(JsonSchemaGuard::from_response_format);
    let tool_guard = req
        .tools
        .as_deref()
        .and_then(ToolCallGuard::from_tools)
        .map(|g| {
            g.with_denied_targets(denied_targets)
                .with_repo_grounding(req.repo_grounding.clone())
        });

    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let tool_param_types = req
        .tools
        .as_deref()
        .map(extract_tool_param_types)
        .unwrap_or_default();

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let job = GenerateJob {
        model_idx: reg.idx,
        prompt_tokens,
        images,
        cache_breakpoints,
        max_tokens,
        sampling,
        stop_sequences,
        started_in_thinking,
        thinking_budget,
        speculative: req.speculative.unwrap_or(st.default_speculative),
        schema_guard,
        tool_guard,
        event_tx: ev_tx,
    };
    if st.worker_tx.send(WorkerCmd::Generate(job)).is_err() {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            "gpu_worker_stopped",
            "GPU worker stopped",
        );
    }

    let req_id = gen_req_id("chatcmpl");
    let created = now_unix_secs();

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut tc_parser = if has_tools {
                Some(ToolCallStreamParser::new(&req_id, tool_param_types))
            } else {
                None
            };
            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => break,
                    maybe_ev = ev_rx.recv() => match maybe_ev {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    GenEvent::Delta { reasoning, content } => {
                        let (emit_content, emit_calls) = if let Some(parser) = tc_parser.as_mut() {
                            if content.is_empty() {
                                (String::new(), Vec::new())
                            } else {
                                parser.push(&content)
                            }
                        } else {
                            (content, Vec::new())
                        };

                        if !reasoning.is_empty() || !emit_content.is_empty() {
                            let mut delta = serde_json::Map::new();
                            delta.insert("role".into(), json!("assistant"));
                            if !reasoning.is_empty() {
                                delta.insert("reasoning_content".into(), json!(reasoning));
                            }
                            if !emit_content.is_empty() {
                                delta.insert("content".into(), json!(emit_content));
                            }
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "system_fingerprint": "sinter-metal4-m3ultra",
                                "choices": [{
                                    "index": 0,
                                    "delta": Value::Object(delta),
                                    "finish_reason": Value::Null
                                }]
                            });
                            if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                break;
                            }
                        }

                        for tc in emit_calls {
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "system_fingerprint": "sinter-metal4-m3ultra",
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [{
                                            "index": tc.index,
                                            "id": tc.id,
                                            "type": "function",
                                            "function": {
                                                "name": tc.name,
                                                "arguments": tc.arguments
                                            }
                                        }]
                                    },
                                    "finish_reason": Value::Null
                                }]
                            });
                            if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                break;
                            }
                        }
                    }
                    GenEvent::Done {
                        mut finish_reason,
                        prompt_tokens,
                        cached_tokens,
                        cache_creation_tokens: _,
                        completion_tokens,
                        ttft_ms,
                        decode_tok_s,
                        spec_drafted,
                        spec_accepted,
                    } => {
                        if let Some(parser) = tc_parser.as_mut() {
                            let (tail_content, tail_calls) = parser.finish();
                            if !tail_content.is_empty() {
                                let chunk = json!({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "system_fingerprint": "sinter-metal4-m3ultra",
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "content": tail_content
                                        },
                                        "finish_reason": Value::Null
                                    }]
                                });
                                emit_sse_event(&sse_tx, Event::default().data(chunk.to_string()));
                            }
                            for tc in tail_calls {
                                let chunk = json!({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "system_fingerprint": "sinter-metal4-m3ultra",
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "tool_calls": [{
                                                "index": tc.index,
                                                "id": tc.id,
                                                "type": "function",
                                                "function": {
                                                    "name": tc.name,
                                                    "arguments": tc.arguments
                                                }
                                            }]
                                        },
                                        "finish_reason": Value::Null
                                    }]
                                });
                                emit_sse_event(&sse_tx, Event::default().data(chunk.to_string()));
                            }
                            finish_reason = resolve_tool_finish_reason(&finish_reason, parser);
                        }
                        let timings = CompletionTimings::new(
                            ttft_ms,
                            decode_tok_s,
                            spec_drafted,
                            spec_accepted,
                        );
                        let final_chunk = chat_stream_final_chunk(
                            &req_id,
                            created,
                            &model_name,
                            Some("sinter-metal4-m3ultra"),
                            &finish_reason,
                            timings,
                        );
                        emit_sse_event(&sse_tx, Event::default().data(final_chunk.to_string()));

                        if include_usage {
                            let usage_chunk = chat_stream_usage_chunk(
                                &req_id,
                                created,
                                &model_name,
                                prompt_tokens,
                                completion_tokens,
                                cached_tokens,
                            );
                            emit_sse_event(&sse_tx, Event::default().data(usage_chunk.to_string()));
                        }
                        emit_sse_event(&sse_tx, Event::default().data("[DONE]"));
                        break;
                    }
                    GenEvent::Error(msg) => {
                        let err_chunk = openai_error_body("server_error", "inference_error", msg);
                        emit_sse_event(&sse_tx, Event::default().data(err_chunk.to_string()));
                        emit_sse_event(&sse_tx, Event::default().data("[DONE]"));
                        break;
                    }
                }
            }
        });

        return Sse::new(UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keepalive"))
            .into_response();
    }

    // Non-streaming accumulation
    let mut full_reasoning = String::new();
    let mut full_content = String::new();
    let mut finish_reason = "stop".to_string();
    let mut p_toks = 0usize;
    let mut c_cached = 0usize;
    let mut c_toks = 0usize;
    let mut ttft_ms = 0.0f64;
    let mut decode_tok_s = 0.0f64;
    let mut s_drafted = 0usize;
    let mut s_accepted = 0usize;

    while let Some(ev) = ev_rx.recv().await {
        match ev {
            GenEvent::Delta { reasoning, content } => {
                full_reasoning.push_str(&reasoning);
                full_content.push_str(&content);
            }
            GenEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                cache_creation_tokens: _,
                completion_tokens,
                ttft_ms: t,
                decode_tok_s: d,
                spec_drafted: sd,
                spec_accepted: sa,
            } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                c_cached = cached_tokens;
                c_toks = completion_tokens;
                ttft_ms = t;
                decode_tok_s = d;
                s_drafted = sd;
                s_accepted = sa;
            }
            GenEvent::Error(msg) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "inference_error",
                    msg,
                );
            }
        }
    }

    let mut msg_obj = serde_json::Map::new();
    msg_obj.insert("role".into(), json!("assistant"));
    if has_tools {
        let mut parser = ToolCallStreamParser::new(&req_id, tool_param_types);
        let (mut clean, mut calls) = parser.push(&full_content);
        let (tail_c, tail_tc) = parser.finish();
        clean.push_str(&tail_c);
        calls.extend(tail_tc);
        if !calls.is_empty() {
            if clean.trim().is_empty() {
                msg_obj.insert("content".into(), Value::Null);
            } else {
                msg_obj.insert("content".into(), json!(clean.trim()));
            }
            let tc_json: Vec<Value> = calls
                .into_iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments
                        }
                    })
                })
                .collect();
            msg_obj.insert("tool_calls".into(), Value::Array(tc_json));
        } else {
            msg_obj.insert("content".into(), json!(clean));
        }
        finish_reason = resolve_tool_finish_reason(&finish_reason, &parser);
    } else {
        msg_obj.insert("content".into(), json!(full_content));
    }
    if !full_reasoning.is_empty() {
        msg_obj.insert("reasoning_content".into(), json!(full_reasoning));
    }

    let timings = CompletionTimings::new(ttft_ms, decode_tok_s, s_drafted, s_accepted);
    Json(json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "system_fingerprint": "sinter-metal4-m3ultra",
        "choices": [{
            "index": 0,
            "finish_reason": finish_reason,
            "message": Value::Object(msg_obj)
        }],
        "usage": chat_usage_json(p_toks, c_toks, c_cached),
        "timings": timings.to_json()
    }))
    .into_response()
}

async fn handle_completions(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<CompletionRequest>,
) -> Response {
    let prompt_tokens = match st.tokenizer.encode(&req.prompt) {
        Ok(ids) => ids,
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "tokenize_failed",
                e,
            );
        }
    };

    let model_name = req.model.unwrap_or_else(|| st.model_id.clone());
    let max_tokens = req.max_tokens.unwrap_or(512);
    let temperature = req.temperature.unwrap_or(0.7);
    let presence_penalty = resolve_presence_penalty(
        req.presence_penalty,
        req.repetition_penalty,
        req.frequency_penalty,
        st.default_presence_penalty,
        temperature,
        false,
        false,
    );
    let frequency_penalty = resolve_frequency_penalty(
        req.frequency_penalty,
        st.default_frequency_penalty,
        temperature,
    );
    let sampling = SamplingParams {
        temperature,
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(20),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        presence_penalty,
        frequency_penalty,
        seed: req.seed,
    };
    let stop_sequences = req.stop.map(|s| s.into_vec()).unwrap_or_default();

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let job = GenerateJob {
        model_idx: st.resolve_model(Some(&model_name)).idx,
        prompt_tokens,
        images: Vec::new(),
        cache_breakpoints: Vec::new(),
        max_tokens,
        sampling,
        stop_sequences,
        started_in_thinking: false,
        thinking_budget: None,
        speculative: req.speculative.unwrap_or(st.default_speculative),
        schema_guard: None,
        tool_guard: None,
        event_tx: ev_tx,
    };
    if st.worker_tx.send(WorkerCmd::Generate(job)).is_err() {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            "gpu_worker_stopped",
            "GPU worker stopped",
        );
    }

    let req_id = gen_req_id("cmpl");
    let created = now_unix_secs();

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => break,
                    maybe_ev = ev_rx.recv() => match maybe_ev {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    GenEvent::Delta { content, .. } => {
                        let chunk = json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "text": content,
                                "finish_reason": Value::Null
                            }]
                        });
                        if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                            break;
                        }
                    }
                    GenEvent::Done { finish_reason, .. } => {
                        let chunk = json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "text": "",
                                "finish_reason": finish_reason
                            }]
                        });
                        emit_sse_event(&sse_tx, Event::default().data(chunk.to_string()));
                        emit_sse_event(&sse_tx, Event::default().data("[DONE]"));
                        break;
                    }
                    GenEvent::Error(msg) => {
                        emit_sse_event(
                            &sse_tx,
                            Event::default()
                                .data(openai_error_body("server_error", "inference_error", msg).to_string()),
                        );
                        emit_sse_event(&sse_tx, Event::default().data("[DONE]"));
                        break;
                    }
                }
            }
        });
        return Sse::new(UnboundedReceiverStream::new(sse_rx)).into_response();
    }

    let mut full_text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut p_toks = 0usize;
    let mut c_cached = 0usize;
    let mut c_toks = 0usize;
    let mut ttft_ms = 0.0f64;
    let mut decode_tok_s = 0.0f64;

    while let Some(ev) = ev_rx.recv().await {
        match ev {
            GenEvent::Delta { content, .. } => full_text.push_str(&content),
            GenEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                ttft_ms: t,
                decode_tok_s: d,
                ..
            } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                c_cached = cached_tokens;
                c_toks = completion_tokens;
                ttft_ms = t;
                decode_tok_s = d;
            }
            GenEvent::Error(msg) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "inference_error",
                    msg,
                );
            }
        }
    }

    Json(json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "text": full_text,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": p_toks + c_toks,
            "prompt_tokens_details": {
                "cached_tokens": c_cached
            }
        },
        "timings": {
            "ttft_ms": ttft_ms,
            "decode_tok_s": decode_tok_s
        }
    }))
    .into_response()
}

pub fn max_supported_batch_for_dir(model_dir: &std::path::Path) -> usize {
    match detect_model_family(model_dir) {
        Ok(ModelFamily::Qwen4Moe(_)) => QWEN4_MAX_BATCH_SLOTS,
        Ok(ModelFamily::StandardMoe(_)) => MOE_MAX_BATCH_SLOTS,
        Ok(ModelFamily::Dense(_)) => DENSE_MAX_BATCH_SLOTS,
        Ok(ModelFamily::NemoChonk(_)) => NEMOCHONK_MAX_BATCH_SLOTS,
        Ok(ModelFamily::NemotronH(_)) => NEMOTRON_H_MAX_BATCH_SLOTS,
        Ok(ModelFamily::HybridMoe(_)) => QWEN36_MAX_BATCH_SLOTS,
        Err(_) => QWEN36_MAX_BATCH_SLOTS,
    }
}

pub fn run_server(cfg: ServerConfig) -> Result<(), String> {
    let tokenizer = Arc::new(QwenTokenizer::load(&cfg.model_dir)?);
    let chat_format = detect_chat_format(&cfg.model_dir);
    let thinking_default = detect_thinking_default(&cfg.model_dir, chat_format);
    let is_qwen_thinking_model = matches!(
        detect_model_family(&cfg.model_dir),
        Ok(ModelFamily::Qwen4Moe(_) | ModelFamily::HybridMoe(_))
    );
    let lazy_load = cfg.lazy_load;
    let max_batch = cfg.max_batch.clamp(1, max_supported_batch_for_dir(&cfg.model_dir));
    let preferred_backend = detect_preferred_backend();
    let metrics = Arc::new(StatusMetrics {
        initializing: AtomicBool::new(!lazy_load),
        load_failed: AtomicBool::new(false),
        loaded: AtomicBool::new(false),
        vision_loaded: AtomicBool::new(false),
        metal3_backend: AtomicBool::new(preferred_backend.is_metal3()),
        weight_bytes: AtomicU64::new(0),
        prefix_cache_entries: AtomicUsize::new(0),
        prefix_cache_bytes: AtomicU64::new(0),
        disk_prefix_cache_hits: AtomicU64::new(0),
        last_activity_epoch_ms: AtomicU64::new(now_unix_ms()),
        requests_served: AtomicU64::new(0),
        active_requests: AtomicUsize::new(0),
        max_batch,
        idle_unload_override_secs: AtomicU64::new(cfg.idle_unload_secs),
        residency_pinned: AtomicBool::new(false),
        active_model_idx: AtomicUsize::new(ACTIVE_MODEL_NONE),
        media_warm: AtomicBool::new(false),
    });

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let model_id = cfg.model_id.clone();
    let idle_secs = cfg.idle_unload_secs;
    let default_speculative = cfg.speculative;
    let default_system_prompt = cfg.default_system_prompt.clone();
    let default_presence_penalty = cfg.default_presence_penalty;
    let default_frequency_penalty = cfg.default_frequency_penalty;
    let default_thinking_budget = cfg.default_thinking_budget;
    let vision_capable = !cfg.no_vision
        && (cfg.vision_dir.is_some()
            || crate::vision::discover_qwen4_vision_path(&cfg.model_dir).is_some());
    let prefill_chunk = cfg.prefill_chunk.clamp(128, INTERRUPTIBLE_PREFILL_CHUNK);
    let ui_friendly = cfg.ui_friendly;
    let kv_int8 = cfg.kv_int8;
    let kv_q4 = cfg.kv_q4;
    let max_seq = cfg.max_seq;
    let ranked_compaction = cfg.ranked_compaction.clone();
    let main_is_dense = matches!(detect_model_family(&cfg.model_dir), Ok(ModelFamily::Dense(_)));
    let judge_sidecar = if let Some(ref jdir) = cfg.judge_model_dir {
        let jid = cfg
            .judge_model_id
            .clone()
            .unwrap_or_else(|| jdir.display().to_string());
        Some(spawn_metal_dense_sidecar(jdir.clone(), jid, max_seq)?)
    } else {
        None
    };
    let embed_sidecar = match (&cfg.embed_model_dir, &cfg.judge_model_dir, &judge_sidecar) {
        (Some(edir), Some(jdir), Some(jclient)) if edir == jdir => Some(jclient.clone()),
        (Some(edir), _, _) => {
            let eid = cfg
                .embed_model_id
                .clone()
                .unwrap_or_else(|| edir.display().to_string());
            Some(spawn_metal_dense_sidecar(edir.clone(), eid, max_seq)?)
        }
        (None, _, _) => None,
    };
    let dictation_sidecar = if let Some(ref ddir) = cfg.dictation_model_dir {
        let did = cfg
            .dictation_model_id
            .clone()
            .unwrap_or_else(|| ddir.display().to_string());
        Some(spawn_metal_dictation_sidecar(
            ddir.clone(),
            did,
            cfg.dictation_lora_dir.clone(),
        )?)
    } else {
        None
    };
    let device_profile = cfg.device_profile.clone();
    let media_backend = cfg.media_backend.clone();
    let mut models_vec: Vec<RegisteredModel> = Vec::with_capacity(1 + cfg.alt_models.len());
    models_vec.push(RegisteredModel {
        idx: 0,
        model_id: cfg.model_id.clone(),
        model_dir: cfg.model_dir.clone(),
        tokenizer: tokenizer.clone(),
        chat_format,
        thinking_default,
        is_qwen_thinking_model,
        vision_capable,
        max_batch,
    });
    for alt in &cfg.alt_models {
        let alt_tok = Arc::new(QwenTokenizer::load(&alt.model_dir)?);
        let alt_cf = detect_chat_format(&alt.model_dir);
        let alt_td = detect_thinking_default(&alt.model_dir, alt_cf);
        let alt_qwen = matches!(
            detect_model_family(&alt.model_dir),
            Ok(ModelFamily::Qwen4Moe(_) | ModelFamily::HybridMoe(_))
        );
        let alt_vis = !cfg.no_vision
            && crate::vision::discover_qwen4_vision_path(&alt.model_dir).is_some();
        let alt_mb = cfg.max_batch.clamp(1, max_supported_batch_for_dir(&alt.model_dir));
        let idx = models_vec.len();
        eprintln!(
            "[sinter] Registered alt model #{idx}: {} ({})",
            alt.model_id,
            alt.model_dir.display()
        );
        models_vec.push(RegisteredModel {
            idx,
            model_id: alt.model_id.clone(),
            model_dir: alt.model_dir.clone(),
            tokenizer: alt_tok,
            chat_format: alt_cf,
            thinking_default: alt_td,
            is_qwen_thinking_model: alt_qwen,
            vision_capable: alt_vis,
            max_batch: alt_mb,
        });
    }
    let no_vision = cfg.no_vision;
    let cfg_max_batch = cfg.max_batch;
    let enclave = Arc::new(EnclaveRuntime::new(cfg.privacy_enclave.clone(), cfg_max_batch));
    let models = Arc::new(std::sync::RwLock::new(models_vec));
    let worker_tx = spawn_gpu_worker(cfg, models.clone(), metrics.clone(), enclave.clone());

    let active_media_job = crate::media::new_active_media_job_slot();
    let shutdown_media_backend = media_backend.clone();
    let shutdown_active_media_job = Arc::clone(&active_media_job);
    let state = AppState {
        model_id: model_id.clone(),
        models,
        no_vision,
        cfg_max_batch,
        chat_format,
        thinking_default,
        is_qwen_thinking_model,
        default_speculative,
        default_system_prompt,
        default_presence_penalty,
        default_frequency_penalty,
        default_thinking_budget,
        vision_capable,
        prefill_chunk,
        ui_friendly,
        kv_int8,
        kv_q4,
        max_seq,
        ranked_compaction,
        main_is_dense,
        judge_sidecar,
        embed_sidecar,
        dictation_sidecar,
        media_backend,
        media_gpu_lock: Arc::new(tokio::sync::Mutex::new(())),
        active_media_job,
        media_models_cache: Arc::new(tokio::sync::RwLock::new((None, crate::media::MediaCatalogSnapshot::default()))),
        device_profile,
        tokenizer,
        worker_tx,
        metrics,
        enclave,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed creating tokio runtime: {e}"))?;

    rt.block_on(async move {
        let app = Router::new()
            .route("/health", get(handle_health))
            .route("/v1/attestation", get(handle_attestation))
            .route("/v1/e2ee/chat/completions", post(handle_e2ee_chat_completions))
            .route("/v1/models", get(handle_models))
            .route("/v1/models/catalog", get(handle_models_catalog))
            .route("/v1/models/load", post(handle_models_load))
            .route("/v1/models/residency", post(handle_models_residency))
            .route("/v1/warmup", post(handle_warmup))
            .route("/v1/unload", post(handle_unload))
            .route("/v1/chat/completions", post(handle_chat_completions))
            .route("/v1/completions", post(handle_completions))
            .route("/v1/responses", post(handle_openai_responses))
            .route("/v1/messages", post(handle_anthropic_messages))
            .route("/v1/messages/count_tokens", post(handle_anthropic_count_tokens))
            .route("/v1/score", post(handle_score))
            .route("/v1/compact", post(handle_compact))
            .route("/v1/embeddings", post(handle_embeddings))
            .route("/v1/audio/transcriptions", post(handle_audio_transcriptions))
            .route("/v1/audio/stream", post(handle_audio_stream))
            .route("/v1/images/generations", post(handle_images_generations))
            .route("/v1/videos/generations", post(handle_videos_generations))
            .route("/v1/media/models", get(handle_media_models))
            .route("/v1/media/controlnets", get(handle_media_controlnets))
            .route("/v1/media/recipes", get(handle_media_recipes))
            .layer(axum::extract::DefaultBodyLimit::max(32 * 1024 * 1024))
            .with_state(state);

        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .map_err(|e| format!("Failed to bind {bind_addr}: {e}"))?;

        if lazy_load {
            eprintln!(
                "[sinter] Listening on http://{bind_addr} | model={model_id} | Backend: {} | lazy mode | idle_unload={}s",
                preferred_backend.display_label(),
                idle_secs
            );
        } else {
            eprintln!(
                "[sinter] Listening on http://{bind_addr} | model={model_id} | Backend: {} | loading weights (/health returns 503 until ready) | idle_unload={}s",
                preferred_backend.display_label(),
                idle_secs
            );
        }

        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                #[cfg(unix)]
                {
                    let mut sigterm =
                        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                            .ok();
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {
                            eprintln!("[sinter] Received SIGINT; shutting down cleanly...");
                        }
                        _ = async {
                            if let Some(ref mut s) = sigterm {
                                let _ = s.recv().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => {
                            eprintln!("[sinter] Received SIGTERM; shutting down cleanly...");
                        }
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = tokio::signal::ctrl_c().await;
                    eprintln!("[sinter] Shutting down cleanly...");
                }
                if let Some(ref media_cfg) = shutdown_media_backend {
                    let _ = crate::media::cancel_active_and_unload_media(
                        media_cfg,
                        &shutdown_active_media_job,
                    )
                    .await;
                }
            })
            .await
            .map_err(|e| format!("HTTP server error: {e}"))
    })
}

// ============================================================================
// OpenAI Tool-Call Streaming & Batch Parser (Qwen XML + JSON <tool_call>)
// ============================================================================

#[cfg(test)]
mod tool_call_tests {
    use super::*;
    use crate::output_contract::ToolParamTypes;

    #[test]
    fn parses_qwen_xml_tool_calls_streaming_char_by_char() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "zip": {"type": "string"}
                    }
                }
            }
        })];
        let ptypes = extract_tool_param_types(&tools);
        let input = "\n<tool_call>\n<function=get_weather>\n<parameter=city>\nSan Francisco\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=zip>\n94107\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n5\n</parameter>\n</function>\n</tool_call>\n";

        let mut parser = ToolCallStreamParser::new("chatcmpl-abc123", ptypes);
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in input.chars() {
            let s = ch.to_string();
            let (c, tcs) = parser.push(&s);
            content.push_str(&c);
            calls.extend(tcs);
        }
        let (tc, tcs) = parser.finish();
        content.push_str(&tc);
        calls.extend(tcs);

        assert!(content.is_empty(), "expected no stray content, got {content:?}");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].name, "get_weather");
        let a0: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(a0["city"], json!("San Francisco"));
        assert_eq!(a0["days"], json!(3));
        assert_eq!(a0["zip"], json!("94107"));
        assert_eq!(calls[1].index, 1);
        let a1: Value = serde_json::from_str(&calls[1].arguments).unwrap();
        assert_eq!(a1["city"], json!("Tokyo"));
        assert_eq!(a1["days"], json!(5));
    }

    #[test]
    fn parses_legacy_json_tool_call_and_preserves_prefix_prose() {
        let input = "Let me check that for you.\n<tool_call>\n{\"name\":\"search\",\"arguments\":{\"q\":\"metal 4\",\"limit\":5}}\n</tool_call>";
        let mut parser = ToolCallStreamParser::new("chatcmpl-xyz", ToolParamTypes::new());
        let (mut content, mut calls) = parser.push(input);
        let (tc, tcs) = parser.finish();
        content.push_str(&tc);
        calls.extend(tcs);

        assert_eq!(content.trim(), "Let me check that for you.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        let a: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(a["q"], json!("metal 4"));
        assert_eq!(a["limit"], json!(5));
    }

    #[test]
    fn parses_bare_function_when_special_tool_call_tokens_stripped() {
        let input = "I'll check Tokyo.\n\n\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n";
        let mut parser = ToolCallStreamParser::new("chatcmpl-bare", ToolParamTypes::new());
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in input.chars() {
            let s = ch.to_string();
            let (c, tcs) = parser.push(&s);
            content.push_str(&c);
            calls.extend(tcs);
        }
        let (tc, tcs) = parser.finish();
        content.push_str(&tc);
        calls.extend(tcs);

        assert_eq!(content.trim(), "I'll check Tokyo.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let a: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(a["city"], json!("Tokyo"));
        assert_eq!(a["unit"], json!("celsius"));
    }

    #[test]
    fn unescapes_xml_entities_in_qwen_tool_call_params() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string"},
                        "replacement": {"type": "string"}
                    }
                }
            }
        })];
        let ptypes = extract_tool_param_types(&tools);
        let input = "<tool_call>\n<function=edit_file>\n<parameter=target>\nasync fn handle_models(State(st): State&lt;AppState&gt;) -&gt; Json&lt;Value&gt; {\n</parameter>\n<parameter=replacement>\nif a && b &amp;&amp; c { let raw = \"&amp;lt;\"; }\n</parameter>\n</function>\n</tool_call>";
        let mut parser = ToolCallStreamParser::new("chatcmpl-xml-ent", ptypes);
        let (_, mut calls) = parser.push(input);
        let (_, more) = parser.finish();
        calls.extend(more);

        assert_eq!(calls.len(), 1);
        let a: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(
            a["target"],
            json!("async fn handle_models(State(st): State<AppState>) -> Json<Value> {")
        );
        assert_eq!(
            a["replacement"],
            json!("if a && b && c { let raw = \"&lt;\"; }")
        );
    }

    #[test]
    fn preserves_plain_text_with_partial_angle_brackets() {
        let input = "Compare x < y and <tool_name> without calling any tool.";
        let mut parser = ToolCallStreamParser::new("chatcmpl-plain", ToolParamTypes::new());
        let mut content = String::new();
        let mut calls = Vec::new();
        for chunk in ["Compare x < y and ", "<tool", "_name> without calling any tool."] {
            let (c, tcs) = parser.push(chunk);
            content.push_str(&c);
            calls.extend(tcs);
        }
        let (tc, tcs) = parser.finish();
        content.push_str(&tc);
        calls.extend(tcs);

        assert_eq!(content, input);
        assert!(calls.is_empty());
    }

    #[test]
    fn recovers_tool_call_truncated_before_closing_function_tag_at_eos() {
        let input = "<tool_call>\n<function=Bash>\n<parameter=command>git status</parameter>\n<parameter=description>Check repo status</parameter>\n";
        let mut parser = ToolCallStreamParser::new("chatcmpl-trunc", ToolParamTypes::new());
        let (c1, mut calls) = parser.push(input);
        let (c2, more) = parser.finish();
        calls.extend(more);
        assert!(c1.trim().is_empty() && c2.trim().is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "Bash");
        let a: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(a["command"], json!("git status"));
        assert_eq!(a["description"], json!("Check repo status"));
        assert!(!parser.had_unclosed_tool_call());
        assert_eq!(resolve_tool_finish_reason("stop", &parser), "tool_calls");
    }

    #[test]
    fn marks_unclosed_mid_parameter_tool_call_as_length_instead_of_executing_partial_write() {
        // Reproduces Issue #4 Case B: Write call truncated inside `<parameter=content>` after
        // `<parameter=file_path>` already closed. Must NOT execute a half-written file, and must
        // report `finish_reason: "length"` (Anthropic `"max_tokens"`) so agent clients retry.
        let input = "<tool_call>\n<function=Write>\n<parameter=file_path>\nindex.html\n</parameter>\n<parameter=content>\n<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<body>half written";
        let mut parser = ToolCallStreamParser::new("chatcmpl-mid", ToolParamTypes::new());
        let (c1, mut calls) = parser.push(input);
        let (c2, more) = parser.finish();
        calls.extend(more);
        assert!(calls.is_empty(), "must not execute truncated mid-parameter tool call");
        assert!(parser.had_unclosed_tool_call());
        assert!(format!("{c1}{c2}").contains("<tool_call>"));
        let fr = resolve_tool_finish_reason("stop", &parser);
        assert_eq!(fr, "length");
        assert_eq!(anthropic_stop_reason(&fr, false), "max_tokens");
    }
}

// ============================================================================
// Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`)
//   Direct Claude Code & Anthropic SDK compatibility with streaming thinking,
//   text, and tool_use content blocks.
// ============================================================================

fn has_non_null_cache_control(v: &Value) -> bool {
    v.get("cache_control").is_some_and(|cc| !cc.is_null())
}

fn encode_for_format(
    chat_format: ChatFormat,
    tokenizer: &QwenTokenizer,
    text: &str,
) -> Option<Vec<u32>> {
    if chat_format == ChatFormat::Llama3 {
        tokenizer.encode_no_special(text).ok()
    } else {
        tokenizer.encode(text).ok()
    }
}

/// Insert periodic DeltaNet/KV prefix checkpoints every `stride` tokens along long prompts
/// (`prompt_len >= stride + stride/2`), skipping points within `min_gap` tokens of an existing
/// semantic breakpoint and leaving at least `tail_guard` tokens before `prompt_len`.
fn append_periodic_cache_breakpoints(
    breakpoints: &mut Vec<usize>,
    prompt_len: usize,
    stride: usize,
) {
    if stride == 0 || prompt_len < stride + stride / 2 {
        return;
    }
    let min_gap = stride / 4;
    let tail_guard = 512usize.min(stride / 2);
    let max_bp = prompt_len.saturating_sub(tail_guard);
    let mut pos = stride;
    while pos <= max_bp && breakpoints.len() < 12 {
        let too_close = breakpoints
            .iter()
            .any(|&existing| existing.abs_diff(pos) < min_gap);
        if !too_close {
            breakpoints.push(pos);
        }
        pos = pos.saturating_add(stride);
    }
    breakpoints.sort_unstable();
    breakpoints.dedup();
}

/// Resolve all prefix-cache token breakpoints from explicit `cache_control` markers
/// (message-level or intra-message content parts), automatic semantic boundaries
/// (`system`+`tools`, leading workspace-context user turn, and penultimate turn),
/// plus periodic 4K checkpoints for long DeltaNet/KV transcripts.
fn compute_cache_breakpoints(
    chat_format: ChatFormat,
    tokenizer: &QwenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    prompt_tokens: &[u32],
    enable_thinking: bool,
    preserve_thinking: bool,
    reasoning_effort: Option<&str>,
) -> Vec<usize> {
    let mut breakpoints = Vec::new();
    let prefix_opts = ChatTemplateOptions {
        enable_thinking,
        preserve_thinking,
        add_generation_prompt: false,
        continue_final_message: false,
        reasoning_effort: reasoning_effort.map(|s| s.to_string()),
    };

    let mut push_lcp_prefix = |slice: &[ChatMessage], min_toks: usize| {
        if let Ok(fmt) = apply_chat_template(chat_format, slice, tools, &prefix_opts) {
            if let Some(toks) = encode_for_format(chat_format, tokenizer, &fmt) {
                let lcp = prompt_tokens
                    .iter()
                    .zip(toks.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if lcp >= min_toks && lcp + 2 <= prompt_tokens.len() {
                    breakpoints.push(lcp);
                }
            }
        }
    };

    let has_leading_system = messages.first().is_some_and(|m| {
        matches!(
            m.role.trim().to_ascii_lowercase().as_str(),
            "system" | "developer"
        )
    });

    // 1. Default reusable system+tools breakpoint (>= 64 tokens)
    if has_leading_system && messages.len() >= 2 {
        push_lcp_prefix(&messages[..1], 64);
    }

    // 2. Leading workspace-context turn boundary (system + first user turn when multi-turn, >= 128 tokens)
    if has_leading_system
        && messages.len() >= 3
        && messages[1].role.trim().eq_ignore_ascii_case("user")
    {
        push_lcp_prefix(&messages[..2], 128);
    }

    // 3. Explicit `cache_control` breakpoints (both intra-message content parts & full messages, max 4)
    let mut explicit_seen = 0usize;
    for (idx, msg) in messages.iter().enumerate() {
        if explicit_seen >= 4 {
            break;
        }
        let mut msg_had_part_bp = false;
        if let Some(Value::Array(parts)) = &msg.content {
            for (p_idx, part) in parts.iter().enumerate() {
                if explicit_seen >= 4 {
                    break;
                }
                if has_non_null_cache_control(part) {
                    explicit_seen += 1;
                    msg_had_part_bp = true;
                    if p_idx + 1 == parts.len() {
                        push_lcp_prefix(&messages[..=idx], 16);
                    } else {
                        let mut sub: Vec<ChatMessage> = messages[..idx].to_vec();
                        let mut partial = msg.clone();
                        partial.content = Some(Value::Array(parts[..=p_idx].to_vec()));
                        sub.push(partial);
                        push_lcp_prefix(&sub, 16);
                    }
                }
            }
        }
        if !msg_had_part_bp && msg.cache_control.as_ref().is_some_and(|cc| !cc.is_null()) {
            explicit_seen += 1;
            push_lcp_prefix(&messages[..=idx], 16);
        }
    }

    // 4. Penultimate turn boundary for multi-turn OpenAI / Responses loops & append-only compaction forks
    if messages.len() >= 3 {
        push_lcp_prefix(&messages[..messages.len() - 1], 256);
    }

    breakpoints.sort_unstable();
    breakpoints.dedup();
    // Coalesce closely-spaced semantic breakpoints (e.g. 3-12 tokens apart between system,
    // short first user turn, and penultimate turn) so prefill does not repeat 60-260 MB
    // KV/DeltaNet snapshots back-to-back within a single turn.
    let mut coalesced: Vec<usize> = Vec::with_capacity(breakpoints.len());
    for bp in breakpoints {
        if let Some(&prev) = coalesced.last() {
            if bp.saturating_sub(prev) < 128 {
                continue;
            }
        }
        coalesced.push(bp);
    }
    let mut breakpoints = coalesced;

    // 5. Periodic 4K checkpoints along long transcripts so Qwen4/HybridMoE DeltaNet states are jumpable
    append_periodic_cache_breakpoints(
        &mut breakpoints,
        prompt_tokens.len(),
        PERIODIC_PREFIX_CHECKPOINT_STRIDE,
    );
    breakpoints
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    cache_control: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesRequest {
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessage>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    speculative: Option<bool>,
}

fn extract_anthropic_text_blocks(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(s.to_string());
                } else if item.get("type").and_then(|t| t.as_str()) == Some("text") {
                    if let Some(t) = item.get("text").and_then(|t| t.as_str()) {
                        parts.push(t.to_string());
                    }
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn convert_anthropic_tools(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .filter_map(|t| {
            let name = t.get("name").and_then(|v| v.as_str())?;
            let desc = t.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let params = t
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            Some(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": params
                }
            }))
        })
        .collect()
}

fn convert_anthropic_messages(system: Option<&Value>, msgs: &[AnthropicMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(msgs.len() + 1);
    if let Some(sys) = system {
        if let Value::Array(arr) = sys {
            let has_cc = arr.iter().any(has_non_null_cache_control);
            if has_cc {
                let mut parts: Vec<Value> = Vec::new();
                for item in arr {
                    let txt = if let Some(s) = item.as_str() {
                        Some(s.to_string())
                    } else if item.get("type").and_then(|t| t.as_str()) == Some("text") {
                        item.get("text").and_then(|t| t.as_str()).map(|s| s.to_string())
                    } else {
                        None
                    };
                    if let Some(mut t) = txt {
                        if !parts.is_empty() {
                            t.insert(0, '\n');
                        }
                        let mut obj = serde_json::Map::new();
                        obj.insert("type".to_string(), json!("text"));
                        obj.insert("text".to_string(), json!(t));
                        if let Some(cc) = item.get("cache_control").filter(|v| !v.is_null()) {
                            obj.insert("cache_control".to_string(), cc.clone());
                        }
                        parts.push(Value::Object(obj));
                    }
                }
                if !parts.is_empty() {
                    out.push(ChatMessage {
                        role: "system".to_string(),
                        content: Some(Value::Array(parts)),
                        reasoning_content: None,
                        tool_calls: None,
                        cache_control: None,
                    });
                }
            } else {
                let sys_text = extract_anthropic_text_blocks(sys);
                if !sys_text.is_empty() {
                    out.push(ChatMessage {
                        role: "system".to_string(),
                        content: Some(Value::String(sys_text)),
                        reasoning_content: None,
                        tool_calls: None,
                        cache_control: None,
                    });
                }
            }
        } else {
            let sys_text = extract_anthropic_text_blocks(sys);
            if !sys_text.is_empty() {
                out.push(ChatMessage {
                    role: "system".to_string(),
                    content: Some(Value::String(sys_text)),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: sys.get("cache_control").filter(|v| !v.is_null()).cloned(),
                });
            }
        }
    }

    for m in msgs {
        let msg_cc = m.cache_control.as_ref().filter(|v| !v.is_null()).cloned();
        match m.role.as_str() {
            "assistant" => {
                let mut text_parts = Vec::new();
                let mut thinking_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut block_cc = msg_cc;
                match &m.content {
                    Value::String(s) => text_parts.push(s.clone()),
                    Value::Array(blocks) => {
                        for b in blocks {
                            if let Some(cc) = b.get("cache_control").filter(|v| !v.is_null()) {
                                block_cc = Some(cc.clone());
                            }
                            match b.get("type").and_then(|t| t.as_str()) {
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        text_parts.push(t.to_string());
                                    }
                                }
                                Some("thinking") => {
                                    if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                                        thinking_parts.push(t.to_string());
                                    }
                                }
                                Some("tool_use") => {
                                    let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("toolu_0");
                                    let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                    let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                    let args = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                                    tool_calls.push(json!({
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": args
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
                let content_str = text_parts.join("");
                let thinking_str = thinking_parts.join("\n");
                out.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: if content_str.is_empty() {
                        None
                    } else {
                        Some(Value::String(content_str))
                    },
                    reasoning_content: if thinking_str.is_empty() {
                        None
                    } else {
                        Some(thinking_str)
                    },
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                    cache_control: block_cc,
                });
            }
            "user" => match &m.content {
                Value::String(s) => out.push(ChatMessage {
                    role: "user".to_string(),
                    content: Some(Value::String(s.clone())),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: msg_cc,
                }),
                Value::Array(blocks) => {
                    let mut user_parts: Vec<(Value, Option<Value>)> = Vec::new();
                    let flush_user_parts = |parts: &mut Vec<(Value, Option<Value>)>,
                                            out: &mut Vec<ChatMessage>,
                                            fallback_cc: Option<Value>| {
                        if parts.is_empty() {
                            return;
                        }
                        let any_image = parts.iter().any(|(v, _)| {
                            v.get("type").and_then(|t| t.as_str()) == Some("image")
                        });
                        let any_part_cc = parts.iter().any(|(_, cc)| cc.is_some());
                        if any_image || (any_part_cc && parts.len() > 1) {
                            let mut seen_text = false;
                            let arr: Vec<Value> = parts
                                .drain(..)
                                .map(|(mut v, cc)| {
                                    if v.get("type").and_then(|t| t.as_str()) == Some("text") {
                                        if seen_text {
                                            if let Some(s) = v.get("text").and_then(|t| t.as_str()) {
                                                v["text"] = json!(format!("\n{s}"));
                                            }
                                        }
                                        seen_text = true;
                                    }
                                    if let Some(c) = cc {
                                        if let Some(obj) = v.as_object_mut() {
                                            obj.insert("cache_control".to_string(), c);
                                        }
                                    }
                                    v
                                })
                                .collect();
                            out.push(ChatMessage {
                                role: "user".to_string(),
                                content: Some(Value::Array(arr)),
                                reasoning_content: None,
                                tool_calls: None,
                                cache_control: fallback_cc,
                            });
                        } else {
                            let last_cc = parts.iter().rev().find_map(|(_, cc)| cc.clone()).or(fallback_cc);
                            let joined: String = parts
                                .drain(..)
                                .filter_map(|(v, _)| v.get("text").and_then(|t| t.as_str()).map(|s| s.to_string()))
                                .collect::<Vec<_>>()
                                .join("\n");
                            out.push(ChatMessage {
                                role: "user".to_string(),
                                content: Some(Value::String(joined)),
                                reasoning_content: None,
                                tool_calls: None,
                                cache_control: last_cc,
                            });
                        }
                    };

                    for b in blocks {
                        let b_cc = b.get("cache_control").filter(|v| !v.is_null()).cloned();
                        match b.get("type").and_then(|t| t.as_str()) {
                            Some("tool_result") => {
                                flush_user_parts(&mut user_parts, &mut out, None);
                                let res_text = b
                                    .get("content")
                                    .map(extract_anthropic_text_blocks)
                                    .unwrap_or_default();
                                out.push(ChatMessage {
                                    role: "tool".to_string(),
                                    content: Some(Value::String(res_text)),
                                    reasoning_content: None,
                                    tool_calls: None,
                                    cache_control: b_cc,
                                });
                            }
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    user_parts.push((json!({"type": "text", "text": t}), b_cc));
                                }
                            }
                            Some("image") => {
                                user_parts.push((b.clone(), b_cc));
                            }
                            _ => {}
                        }
                    }
                    flush_user_parts(&mut user_parts, &mut out, msg_cc);
                }
                _ => {}
            },
            other => {
                let text = extract_anthropic_text_blocks(&m.content);
                out.push(ChatMessage {
                    role: other.to_string(),
                    content: Some(Value::String(text)),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: msg_cc,
                });
            }
        }
    }
    out
}

fn anthropic_enable_thinking(thinking: Option<&Value>, default_val: bool) -> bool {
    match thinking.and_then(|v| v.get("type")).and_then(|t| t.as_str()) {
        Some("enabled") | Some("adaptive") => true,
        Some("disabled") => false,
        _ => default_val,
    }
}

fn anthropic_stop_reason(finish_reason: &str, had_tool_calls: bool) -> &'static str {
    if had_tool_calls && finish_reason == "stop" {
        "tool_use"
    } else if finish_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

async fn handle_anthropic_count_tokens(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<AnthropicMessagesRequest>,
) -> Response {
    let enable_thinking = anthropic_enable_thinking(req.thinking.as_ref(), st.thinking_default);
    let mut chat_msgs = convert_anthropic_messages(req.system.as_ref(), &req.messages);
    if let Some(ref sys) = st.default_system_prompt {
        if !chat_msgs.first().is_some_and(|m| m.role == "system") {
            chat_msgs.insert(
                0,
                ChatMessage {
                    role: "system".to_string(),
                    content: Some(Value::String(sys.clone())),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: None,
                },
            );
        }
    }
    let openai_tools = req.tools.as_deref().map(convert_anthropic_tools);
    let _denied_targets =
        match maybe_compact_request_messages(&st, &mut chat_msgs, openai_tools.as_deref()).await {
            Ok(d) => d,
            Err((status, msg)) => {
                return (
                    status,
                    Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": msg}})),
                )
                    .into_response();
            }
        };
    let continue_final_message = chat_msgs.last().is_some_and(|m| m.role == "assistant");
    let tpl_opts = ChatTemplateOptions {
        enable_thinking,
        preserve_thinking: false,
        add_generation_prompt: !continue_final_message,
        continue_final_message,
        reasoning_effort: None,
    };
    let formatted = match apply_chat_template(st.chat_format, &chat_msgs, openai_tools.as_deref(), &tpl_opts) {
        Ok(s) => s,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": e}})),
            )
                .into_response();
        }
    };
    let tokens = match if st.chat_format == ChatFormat::Llama3 {
        st.tokenizer.encode_no_special(&formatted)
    } else {
        st.tokenizer.encode(&formatted)
    } {
        Ok(ids) => ids,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"type": "error", "error": {"type": "api_error", "message": e}})),
            )
                .into_response();
        }
    };
    Json(json!({"input_tokens": tokens.len()})).into_response()
}

async fn handle_anthropic_messages(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<AnthropicMessagesRequest>,
) -> Response {
    let enable_thinking = anthropic_enable_thinking(req.thinking.as_ref(), st.thinking_default);
    let mut chat_msgs = convert_anthropic_messages(req.system.as_ref(), &req.messages);
    if let Some(ref sys) = st.default_system_prompt {
        if !chat_msgs.first().is_some_and(|m| m.role == "system") {
            chat_msgs.insert(
                0,
                ChatMessage {
                    role: "system".to_string(),
                    content: Some(Value::String(sys.clone())),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: None,
                },
            );
        }
    }
    let openai_tools = req.tools.as_deref().map(convert_anthropic_tools);
    let denied_targets =
        match maybe_compact_request_messages(&st, &mut chat_msgs, openai_tools.as_deref()).await {
            Ok(d) => d,
            Err((status, msg)) => {
                return (
                    status,
                    Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": msg}})),
                )
                    .into_response();
            }
        };
    let has_tools = openai_tools.as_ref().is_some_and(|t| !t.is_empty());
    let tool_param_types = openai_tools
        .as_deref()
        .map(extract_tool_param_types)
        .unwrap_or_default();

    let last_is_assistant = chat_msgs.last().is_some_and(|m| m.role == "assistant");
    let tpl_opts = ChatTemplateOptions {
        enable_thinking,
        preserve_thinking: false,
        add_generation_prompt: !last_is_assistant,
        continue_final_message: last_is_assistant,
        reasoning_effort: None,
    };
    let images = match crate::tokenizer::extract_message_images(&chat_msgs) {
        Ok(imgs) => imgs,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": e}})),
            )
                .into_response();
        }
    };
    let reg = st.resolve_model(req.model.as_deref());
    let formatted = match apply_chat_template(reg.chat_format, &chat_msgs, openai_tools.as_deref(), &tpl_opts) {
        Ok(s) => s,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": e}})),
            )
                .into_response();
        }
    };
    let prompt_tokens = match if reg.chat_format == ChatFormat::Llama3 {
        reg.tokenizer.encode_no_special(&formatted)
    } else {
        reg.tokenizer.encode(&formatted)
    } {
        Ok(ids) => ids,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"type": "error", "error": {"type": "api_error", "message": e}})),
            )
                .into_response();
        }
    };
    let input_tok_count = prompt_tokens.len();
    let started_in_thinking = if !matches!(
        reg.chat_format,
        ChatFormat::QwenChatMl | ChatFormat::Qwen4 | ChatFormat::MistralTekken | ChatFormat::MuseGlimmer
    ) {
        false
    } else if last_is_assistant {
        let last_txt = chat_msgs
            .last()
            .and_then(|m| m.content.as_ref())
            .and_then(|v| v.as_str())
            .unwrap_or("");
        (last_txt.contains("<think>") && !last_txt.contains("</think>"))
            || (last_txt.contains("[THINK]") && !last_txt.contains("[/THINK]"))
    } else {
        enable_thinking
    };

    let cache_breakpoints = compute_cache_breakpoints(
        reg.chat_format,
        &reg.tokenizer,
        &chat_msgs,
        openai_tools.as_deref(),
        &prompt_tokens,
        enable_thinking,
        false,
        None,
    );

    let model_name = req.model.unwrap_or_else(|| reg.model_id.clone());
    let max_tokens = req.max_tokens.unwrap_or(4096);
    let thinking_budget = clamp_thinking_budget_for_max_tokens(
        resolve_thinking_budget(
            req.thinking
                .as_ref()
                .and_then(|t| t.get("budget_tokens"))
                .and_then(|b| b.as_u64())
                .map(|b| b as usize),
            None,
            st.default_thinking_budget,
        ),
        max_tokens,
        started_in_thinking,
    );
    let temperature = req.temperature.unwrap_or(0.7);
    let presence_penalty = resolve_presence_penalty(
        None,
        None,
        None,
        st.default_presence_penalty,
        temperature,
        started_in_thinking,
        reg.is_qwen_thinking_model,
    );
    let frequency_penalty = resolve_frequency_penalty(
        None,
        st.default_frequency_penalty,
        temperature,
    );
    let sampling = SamplingParams {
        temperature,
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(20),
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty,
        frequency_penalty,
        seed: None,
    };
    let stop_sequences = req.stop_sequences.unwrap_or_default();

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let job = GenerateJob {
        model_idx: reg.idx,
        prompt_tokens,
        images,
        cache_breakpoints,
        max_tokens,
        sampling,
        stop_sequences,
        started_in_thinking,
        thinking_budget,
        speculative: req.speculative.unwrap_or(st.default_speculative),
        schema_guard: None,
        tool_guard: openai_tools
            .as_deref()
            .and_then(ToolCallGuard::from_tools)
            .map(|g| g.with_denied_targets(denied_targets)),
        event_tx: ev_tx,
    };
    if st.worker_tx.send(WorkerCmd::Generate(job)).is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"type": "error", "error": {"type": "overloaded_error", "message": "GPU worker stopped"}})),
        )
            .into_response();
    }

    let msg_id = gen_req_id("msg").replace("msg-", "msg_");

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let send_ev = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, name: &str, data: Value| -> bool {
                tx.send(Ok(Event::default().event(name).data(data.to_string()))).is_ok()
            };

            let start_ev = json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model_name,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": input_tok_count,
                        "output_tokens": 0
                    }
                }
            });
            if !send_ev(&sse_tx, "message_start", start_ev) {
                return;
            }

            let mut tc_parser = if has_tools {
                Some(ToolCallStreamParser::new(&msg_id, tool_param_types))
            } else {
                None
            };
            let mut active_block: Option<(usize, &'static str)> = None;
            let mut next_block_idx = 0usize;

            let close_block = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                               active: &mut Option<(usize, &'static str)>| {
                if let Some((idx, _)) = active.take() {
                    let _ = send_ev(tx, "content_block_stop", json!({"type": "content_block_stop", "index": idx}));
                }
            };

            let emit_tool_block = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                                   active: &mut Option<(usize, &'static str)>,
                                   next_idx: &mut usize,
                                   tc: ParsedToolCall|
             -> bool {
                close_block(tx, active);
                let idx = *next_idx;
                *next_idx += 1;
                let toolu_id = tc.id.replacen("call_", "toolu_", 1);
                if !send_ev(
                    tx,
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": toolu_id,
                            "name": tc.name,
                            "input": {}
                        }
                    }),
                ) {
                    return false;
                }
                if !send_ev(
                    tx,
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": tc.arguments
                        }
                    }),
                ) {
                    return false;
                }
                send_ev(tx, "content_block_stop", json!({"type": "content_block_stop", "index": idx}))
            };

            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => break,
                    maybe_ev = ev_rx.recv() => match maybe_ev {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    GenEvent::Delta { reasoning, content } => {
                        if !reasoning.is_empty() {
                            if active_block.map(|(_, k)| k) != Some("thinking") {
                                close_block(&sse_tx, &mut active_block);
                                let idx = next_block_idx;
                                next_block_idx += 1;
                                active_block = Some((idx, "thinking"));
                                if !send_ev(
                                    &sse_tx,
                                    "content_block_start",
                                    json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "thinking", "thinking": ""}
                                    }),
                                ) {
                                    break;
                                }
                            }
                            let idx = active_block.unwrap().0;
                            if !send_ev(
                                &sse_tx,
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "thinking_delta", "thinking": reasoning}
                                }),
                            ) {
                                break;
                            }
                        }

                        let (emit_text, emit_calls) = if let Some(parser) = tc_parser.as_mut() {
                            if content.is_empty() {
                                (String::new(), Vec::new())
                            } else {
                                parser.push(&content)
                            }
                        } else {
                            (content, Vec::new())
                        };

                        if !emit_text.is_empty() {
                            if active_block.map(|(_, k)| k) != Some("text") {
                                close_block(&sse_tx, &mut active_block);
                                let idx = next_block_idx;
                                next_block_idx += 1;
                                active_block = Some((idx, "text"));
                                if !send_ev(
                                    &sse_tx,
                                    "content_block_start",
                                    json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "text", "text": ""}
                                    }),
                                ) {
                                    break;
                                }
                            }
                            let idx = active_block.unwrap().0;
                            if !send_ev(
                                &sse_tx,
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "text_delta", "text": emit_text}
                                }),
                            ) {
                                break;
                            }
                        }

                        for tc in emit_calls {
                            if !emit_tool_block(&sse_tx, &mut active_block, &mut next_block_idx, tc) {
                                return;
                            }
                        }
                    }
                    GenEvent::Done {
                        mut finish_reason,
                        cached_tokens,
                        cache_creation_tokens,
                        completion_tokens,
                        ..
                    } => {
                        let mut had_tools = false;
                        if let Some(parser) = tc_parser.as_mut() {
                            let (tail_text, tail_calls) = parser.finish();
                            if !tail_text.is_empty() {
                                if active_block.map(|(_, k)| k) != Some("text") {
                                    close_block(&sse_tx, &mut active_block);
                                    let idx = next_block_idx;
                                    next_block_idx += 1;
                                    active_block = Some((idx, "text"));
                                    let _ = send_ev(
                                        &sse_tx,
                                        "content_block_start",
                                        json!({
                                            "type": "content_block_start",
                                            "index": idx,
                                            "content_block": {"type": "text", "text": ""}
                                        }),
                                    );
                                }
                                let idx = active_block.unwrap().0;
                                let _ = send_ev(
                                    &sse_tx,
                                    "content_block_delta",
                                    json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": {"type": "text_delta", "text": tail_text}
                                    }),
                                );
                            }
                            for tc in tail_calls {
                                let _ = emit_tool_block(&sse_tx, &mut active_block, &mut next_block_idx, tc);
                            }
                            had_tools = parser.emitted_tool_calls() > 0;
                            if parser.had_unclosed_tool_call() {
                                finish_reason = "length".to_string();
                            }
                        }
                        close_block(&sse_tx, &mut active_block);
                        let stop_reason = anthropic_stop_reason(&finish_reason, had_tools);
                        let _ = send_ev(
                            &sse_tx,
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": {
                                    "stop_reason": stop_reason,
                                    "stop_sequence": Value::Null
                                },
                                "usage": {
                                    "output_tokens": completion_tokens,
                                    "cache_creation_input_tokens": cache_creation_tokens,
                                    "cache_read_input_tokens": cached_tokens
                                }
                            }),
                        );
                        let _ = send_ev(&sse_tx, "message_stop", json!({"type": "message_stop"}));
                        break;
                    }
                    GenEvent::Error(msg) => {
                        let _ = send_ev(
                            &sse_tx,
                            "error",
                            json!({"type": "error", "error": {"type": "api_error", "message": msg}}),
                        );
                        break;
                    }
                }
            }
        });

        return Sse::new(UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("ping"))
            .into_response();
    }

    // Non-streaming accumulation
    let mut full_reasoning = String::new();
    let mut full_content = String::new();
    let mut finish_reason = "stop".to_string();
    let mut p_toks = input_tok_count;
    let mut c_cached = 0usize;
    let mut c_created = 0usize;
    let mut c_toks = 0usize;

    while let Some(ev) = ev_rx.recv().await {
        match ev {
            GenEvent::Delta { reasoning, content } => {
                full_reasoning.push_str(&reasoning);
                full_content.push_str(&content);
            }
            GenEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                cache_creation_tokens,
                completion_tokens,
                ..
            } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                c_cached = cached_tokens;
                c_created = cache_creation_tokens;
                c_toks = completion_tokens;
            }
            GenEvent::Error(msg) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"type": "error", "error": {"type": "api_error", "message": msg}})),
                )
                    .into_response();
            }
        }
    }

    let mut content_blocks = Vec::new();
    if !full_reasoning.is_empty() {
        content_blocks.push(json!({"type": "thinking", "thinking": full_reasoning}));
    }

    let mut had_tools = false;
    if has_tools {
        let mut parser = ToolCallStreamParser::new(&msg_id, tool_param_types);
        let (mut clean, mut calls) = parser.push(&full_content);
        let (tail_c, tail_tc) = parser.finish();
        clean.push_str(&tail_c);
        calls.extend(tail_tc);
        if !clean.trim().is_empty() {
            content_blocks.push(json!({"type": "text", "text": clean.trim()}));
        }
        had_tools = !calls.is_empty();
        if parser.had_unclosed_tool_call() {
            finish_reason = "length".to_string();
        }
        for tc in calls {
            let input_val = serde_json::from_str::<Value>(&tc.arguments).unwrap_or_else(|_| json!({}));
            content_blocks.push(json!({
                "type": "tool_use",
                "id": tc.id.replacen("call_", "toolu_", 1),
                "name": tc.name,
                "input": input_val
            }));
        }
    } else if !full_content.is_empty() || content_blocks.is_empty() {
        content_blocks.push(json!({"type": "text", "text": full_content}));
    }

    let stop_reason = anthropic_stop_reason(&finish_reason, had_tools);
    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": p_toks,
            "output_tokens": c_toks,
            "cache_creation_input_tokens": c_created,
            "cache_read_input_tokens": c_cached
        }
    }))
    .into_response()
}

// ============================================================================
// OpenAI Responses API (`POST /v1/responses`)
// ============================================================================

#[derive(Debug, Deserialize)]
struct OpenAiResponsesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Value,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    text: Option<Value>,
    #[serde(default)]
    speculative: Option<bool>,
}

/// Normalize Responses-style flat function tools (`{type: "function", name, description, parameters}`)
/// and ChatCompletions-style nested tools (`{type: "function", function: {...}}`) into canonical
/// OpenAI ChatCompletions tool descriptors for Sinter's template & ToolCallGuard.
fn normalize_responses_tools(tools: Option<&[Value]>) -> Option<Vec<Value>> {
    let list = tools?;
    if list.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        if t.get("function").is_some() {
            out.push(t.clone());
            continue;
        }
        let ttype = t.get("type").and_then(|v| v.as_str()).unwrap_or("function");
        if ttype != "function" {
            continue;
        }
        let Some(name) = t.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut func = serde_json::Map::new();
        func.insert("name".into(), json!(name));
        if let Some(desc) = t.get("description") {
            func.insert("description".into(), desc.clone());
        }
        if let Some(params) = t.get("parameters") {
            func.insert("parameters".into(), params.clone());
        }
        if let Some(strict) = t.get("strict") {
            func.insert("strict".into(), strict.clone());
        }
        out.push(json!({"type": "function", "function": Value::Object(func)}));
    }
    if out.is_empty() { None } else { Some(out) }
}

fn convert_responses_content_parts(val: &Value) -> Option<Value> {
    match val {
        Value::Null => None,
        Value::String(s) => Some(Value::String(s.clone())),
        Value::Array(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                if let Some(s) = item.as_str() {
                    parts.push(json!({"type": "text", "text": s}));
                    continue;
                }
                let ptype = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match ptype {
                    "input_text" | "output_text" | "text" => {
                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            parts.push(json!({"type": "text", "text": t}));
                        }
                    }
                    "input_image" | "image_url" => {
                        let url = item
                            .get("image_url")
                            .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                            .or_else(|| item.get("url").and_then(|u| u.as_str()));
                        if let Some(u) = url {
                            parts.push(json!({"type": "image_url", "image_url": {"url": u}}));
                        }
                    }
                    _ => {
                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            parts.push(json!({"type": "text", "text": t}));
                        }
                    }
                }
            }
            if parts.is_empty() {
                None
            } else if parts.len() == 1 && parts[0].get("type").and_then(|v| v.as_str()) == Some("text") {
                Some(Value::String(
                    parts[0].get("text").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                ))
            } else {
                Some(Value::Array(parts))
            }
        }
        other => Some(Value::String(other.to_string())),
    }
}

/// Convert OpenAI Responses API `instructions` + `input` into canonical `Vec<ChatMessage>`.
fn convert_responses_input_to_messages(
    instructions: Option<&str>,
    input: &Value,
    default_system_prompt: Option<&str>,
) -> Result<Vec<ChatMessage>, String> {
    let mut msgs: Vec<ChatMessage> = Vec::new();
    let sys_text = instructions
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| default_system_prompt.map(str::trim).filter(|s| !s.is_empty()));
    if let Some(sys) = sys_text {
        msgs.push(ChatMessage {
            role: "system".into(),
            content: Some(Value::String(sys.to_string())),
            reasoning_content: None,
            tool_calls: None,
            cache_control: None,
        });
    }

    let push_item = |item: &Value, out: &mut Vec<ChatMessage>| {
        if let Some(s) = item.as_str() {
            out.push(ChatMessage {
                role: "user".into(),
                content: Some(Value::String(s.to_string())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            });
            return;
        }
        let itype = item.get("type").and_then(|v| v.as_str()).unwrap_or("message");
        match itype {
            "function_call" => {
                let id = item
                    .get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("call_0");
                let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = match item.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                    None => "{}".into(),
                };
                let tc = json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": args}
                });
                if let Some(last) = out.last_mut() {
                    if last.role == "assistant" {
                        last.tool_calls.get_or_insert_with(Vec::new).push(tc);
                        return;
                    }
                }
                out.push(ChatMessage {
                    role: "assistant".into(),
                    content: Some(Value::String(String::new())),
                    reasoning_content: None,
                    tool_calls: Some(vec![tc]),
                    cache_control: None,
                });
            }
            "function_call_output" => {
                let output_str = match item.get("output") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_default(),
                    None => String::new(),
                };
                out.push(ChatMessage {
                    role: "tool".into(),
                    content: Some(Value::String(output_str)),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: None,
                });
            }
            "reasoning" => {
                let summary_text: String = item
                    .get("summary")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default();
                if !summary_text.is_empty() {
                    out.push(ChatMessage {
                        role: "assistant".into(),
                        content: Some(Value::String(String::new())),
                        reasoning_content: Some(summary_text),
                        tool_calls: None,
                        cache_control: None,
                    });
                }
            }
            _ => {
                let role = item
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content = item
                    .get("content")
                    .and_then(convert_responses_content_parts);
                out.push(ChatMessage {
                    role,
                    content,
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: item.get("cache_control").cloned(),
                });
            }
        }
    };

    match input {
        Value::Null => {}
        Value::String(s) => {
            msgs.push(ChatMessage {
                role: "user".into(),
                content: Some(Value::String(s.clone())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            });
        }
        Value::Array(items) => {
            for item in items {
                push_item(item, &mut msgs);
            }
        }
        Value::Object(_) => {
            push_item(input, &mut msgs);
        }
        other => {
            msgs.push(ChatMessage {
                role: "user".into(),
                content: Some(Value::String(other.to_string())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            });
        }
    }

    if msgs.is_empty() {
        return Err("Responses request `input` cannot be empty.".into());
    }
    Ok(msgs)
}

/// Convert Responses API `text.format` (`{type: "json_schema", name, schema}` or `{type: "json_object"}`)
/// into the `response_format` JSON shape accepted by `JsonSchemaGuard::from_response_format`.
fn extract_responses_response_format(text_cfg: Option<&Value>) -> Option<Value> {
    let fmt = text_cfg?.get("format")?;
    let ftype = fmt.get("type").and_then(|v| v.as_str())?;
    match ftype {
        "json_object" => Some(json!({"type": "json_object"})),
        "json_schema" => {
            let schema = fmt.get("schema")?;
            Some(json!({
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("name").and_then(|v| v.as_str()).unwrap_or("response"),
                    "schema": schema
                }
            }))
        }
        _ => None,
    }
}

async fn handle_openai_responses(
    State(st): State<AppState>,
    SinterJson(req): SinterJson<OpenAiResponsesRequest>,
) -> Response {
    let mut messages = match convert_responses_input_to_messages(
        req.instructions.as_deref(),
        &req.input,
        st.default_system_prompt.as_deref(),
    ) {
        Ok(m) => m,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_input",
                e,
            );
        }
    };

    let effort_str = req.reasoning_effort.as_deref().or_else(|| {
        req.reasoning
            .as_ref()
            .and_then(|r| r.get("effort"))
            .and_then(|v| v.as_str())
    });
    let (effort_enable_thinking, effort_budget) = resolve_reasoning_effort(effort_str);
    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking)
        .or(req.enable_thinking)
        .or(effort_enable_thinking)
        .unwrap_or(st.thinking_default);
    let preserve_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.preserve_thinking)
        .unwrap_or(false);

    let openai_tools = normalize_responses_tools(req.tools.as_deref());
    let denied_targets =
        match maybe_compact_request_messages(&st, &mut messages, openai_tools.as_deref()).await {
            Ok(d) => d,
            Err((status, msg)) => {
                return openai_error_for_status(status, msg);
            }
        };
    let tpl_opts = ChatTemplateOptions {
        enable_thinking,
        preserve_thinking,
        add_generation_prompt: true,
        continue_final_message: false,
        reasoning_effort: effort_str.map(|s| s.to_string()),
    };

    let images = match crate::tokenizer::extract_message_images(&messages) {
        Ok(imgs) => imgs,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_image_input",
                e,
            );
        }
    };
    let reg = st.resolve_model(req.model.as_deref());
    let formatted = match apply_chat_template(
        reg.chat_format,
        &messages,
        openai_tools.as_deref(),
        &tpl_opts,
    ) {
        Ok(s) => s,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "chat_template_failed",
                e,
            );
        }
    };
    let prompt_tokens = match if reg.chat_format == ChatFormat::Llama3 {
        reg.tokenizer.encode_no_special(&formatted)
    } else {
        reg.tokenizer.encode(&formatted)
    } {
        Ok(ids) => ids,
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "tokenize_failed",
                e,
            );
        }
    };

    let started_in_thinking = matches!(
        reg.chat_format,
        ChatFormat::QwenChatMl | ChatFormat::Qwen4 | ChatFormat::MistralTekken | ChatFormat::MuseGlimmer
    ) && enable_thinking;
    let cache_breakpoints = compute_cache_breakpoints(
        reg.chat_format,
        &reg.tokenizer,
        &messages,
        openai_tools.as_deref(),
        &prompt_tokens,
        enable_thinking,
        preserve_thinking,
        effort_str,
    );

    let model_name = req.model.unwrap_or_else(|| reg.model_id.clone());
    let max_tokens = req.max_output_tokens.or(req.max_tokens).unwrap_or(2048);
    let thinking_budget = clamp_thinking_budget_for_max_tokens(
        resolve_thinking_budget(
            req.thinking_budget,
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.thinking_budget)
                .or(effort_budget),
            st.default_thinking_budget,
        ),
        max_tokens,
        started_in_thinking,
    );
    let temperature = req.temperature.unwrap_or(0.7);
    let presence_penalty = resolve_presence_penalty(
        req.presence_penalty,
        req.repetition_penalty,
        req.frequency_penalty,
        st.default_presence_penalty,
        temperature,
        started_in_thinking,
        reg.is_qwen_thinking_model,
    );
    let frequency_penalty = resolve_frequency_penalty(
        req.frequency_penalty,
        st.default_frequency_penalty,
        temperature,
    );
    let sampling = SamplingParams {
        temperature,
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(20),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        presence_penalty,
        frequency_penalty,
        seed: req.seed,
    };
    let stop_sequences = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let response_format = extract_responses_response_format(req.text.as_ref());
    let schema_guard = response_format
        .as_ref()
        .and_then(JsonSchemaGuard::from_response_format);
    let tool_guard = openai_tools
        .as_deref()
        .and_then(ToolCallGuard::from_tools)
        .map(|g| g.with_denied_targets(denied_targets));
    let has_tools = openai_tools.as_ref().is_some_and(|t| !t.is_empty());
    let tool_param_types = openai_tools
        .as_deref()
        .map(extract_tool_param_types)
        .unwrap_or_default();

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let job = GenerateJob {
        model_idx: reg.idx,
        prompt_tokens,
        images,
        cache_breakpoints,
        max_tokens,
        sampling,
        stop_sequences,
        started_in_thinking,
        thinking_budget,
        speculative: req.speculative.unwrap_or(st.default_speculative),
        schema_guard,
        tool_guard,
        event_tx: ev_tx,
    };
    if st.worker_tx.send(WorkerCmd::Generate(job)).is_err() {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            "gpu_worker_stopped",
            "GPU worker stopped",
        );
    }

    let resp_id = gen_req_id("resp").replace("resp-", "resp_");
    let msg_item_id = gen_req_id("msg").replace("msg-", "msg_");
    let rs_item_id = gen_req_id("rs").replace("rs-", "rs_");
    let created_at = now_unix_secs();

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let send_ev = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                           name: &str,
                           data: Value|
             -> bool {
                tx.send(Ok(Event::default().event(name).data(data.to_string())))
                    .is_ok()
            };

            let base_resp = |status: &str, output: Value, usage: Option<Value>| -> Value {
                let mut m = serde_json::Map::new();
                m.insert("id".into(), json!(resp_id));
                m.insert("object".into(), json!("response"));
                m.insert("created_at".into(), json!(created_at));
                m.insert("status".into(), json!(status));
                m.insert("model".into(), json!(model_name));
                m.insert("output".into(), output);
                if let Some(u) = usage {
                    m.insert("usage".into(), u);
                }
                Value::Object(m)
            };

            if !send_ev(
                &sse_tx,
                "response.created",
                json!({"type": "response.created", "response": base_resp("in_progress", json!([]), None)}),
            ) {
                return;
            }
            if !send_ev(
                &sse_tx,
                "response.in_progress",
                json!({"type": "response.in_progress", "response": base_resp("in_progress", json!([]), None)}),
            ) {
                return;
            }

            let mut tc_parser = if has_tools {
                Some(ToolCallStreamParser::new(&resp_id, tool_param_types))
            } else {
                None
            };
            let mut translator = ResponsesSseTranslator::new(&resp_id, msg_item_id, rs_item_id);

            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => break,
                    maybe_ev = ev_rx.recv() => match maybe_ev {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    GenEvent::Delta { reasoning, content } => {
                        let mut disconnected = false;
                        for (ev_name, payload) in translator.emit_reasoning_delta(&reasoning) {
                            if !send_ev(&sse_tx, ev_name, payload) {
                                disconnected = true;
                                break;
                            }
                        }
                        if disconnected {
                            break;
                        }
                        let (emit_content, emit_calls) = if let Some(parser) = tc_parser.as_mut() {
                            if content.is_empty() {
                                (String::new(), Vec::new())
                            } else {
                                parser.push(&content)
                            }
                        } else {
                            (content, Vec::new())
                        };
                        for (ev_name, payload) in translator.emit_text_delta(&emit_content) {
                            if !send_ev(&sse_tx, ev_name, payload) {
                                disconnected = true;
                                break;
                            }
                        }
                        if disconnected {
                            break;
                        }
                        for tc in emit_calls {
                            for (ev_name, payload) in translator.emit_function_call(tc) {
                                if !send_ev(&sse_tx, ev_name, payload) {
                                    disconnected = true;
                                    break;
                                }
                            }
                            if disconnected {
                                break;
                            }
                        }
                        if disconnected {
                            break;
                        }
                    }
                    GenEvent::Done {
                        mut finish_reason,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        ..
                    } => {
                        if let Some(mut parser) = tc_parser.take() {
                            let (tail_text, tail_calls) = parser.finish();
                            if parser.had_unclosed_tool_call() {
                                finish_reason = "length".to_string();
                            }
                            for (ev_name, payload) in translator.emit_text_delta(&tail_text) {
                                if !send_ev(&sse_tx, ev_name, payload) {
                                    break;
                                }
                            }
                            for tc in tail_calls {
                                for (ev_name, payload) in translator.emit_function_call(tc) {
                                    if !send_ev(&sse_tx, ev_name, payload) {
                                        break;
                                    }
                                }
                            }
                        }

                        for (ev_name, payload) in translator.close_open_message() {
                            if !send_ev(&sse_tx, ev_name, payload) {
                                break;
                            }
                        }

                        let final_output = translator.final_output_items();
                        let status = if finish_reason == "length" { "incomplete" } else { "completed" };
                        let usage = json!({
                            "input_tokens": prompt_tokens,
                            "input_tokens_details": {"cached_tokens": cached_tokens},
                            "output_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens
                        });
                        let mut final_resp = base_resp(status, Value::Array(final_output), Some(usage));
                        if let Some(obj) = final_resp.as_object_mut() {
                            obj.insert("output_text".into(), json!(translator.full_text));
                        }
                        let ev_name = if finish_reason == "length" {
                            "response.incomplete"
                        } else {
                            "response.completed"
                        };
                        let _ = send_ev(
                            &sse_tx,
                            ev_name,
                            json!({"type": ev_name, "response": final_resp}),
                        );
                        break;
                    }
                    GenEvent::Error(msg) => {
                        let _ = send_ev(
                            &sse_tx,
                            "error",
                            responses_sse_error_payload("server_error", "inference_error", msg),
                        );
                        break;
                    }
                }
            }
        });

        let stream = UnboundedReceiverStream::new(sse_rx);
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming Responses API
    let mut full_reasoning = String::new();
    let mut full_content = String::new();
    let mut finish_reason = "stop".to_string();
    let mut p_toks = 0usize;
    let mut c_cached = 0usize;
    let mut c_toks = 0usize;

    while let Some(ev) = ev_rx.recv().await {
        match ev {
            GenEvent::Delta { reasoning, content } => {
                full_reasoning.push_str(&reasoning);
                full_content.push_str(&content);
            }
            GenEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                ..
            } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                c_cached = cached_tokens;
                c_toks = completion_tokens;
            }
            GenEvent::Error(msg) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "inference_error",
                    msg,
                );
            }
        }
    }

    let (clean_text, parsed_calls) = if has_tools {
        let mut parser = ToolCallStreamParser::new(&resp_id, tool_param_types);
        let (mut txt, mut calls) = parser.push(&full_content);
        let (tail_txt, tail_calls) = parser.finish();
        if parser.had_unclosed_tool_call() {
            finish_reason = "length".to_string();
        }
        txt.push_str(&tail_txt);
        calls.extend(tail_calls);
        (txt, calls)
    } else {
        (full_content, Vec::new())
    };

    let mut output = Vec::new();
    if !full_reasoning.is_empty() {
        output.push(json!({
            "id": rs_item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": full_reasoning}]
        }));
    }
    if !clean_text.is_empty() || parsed_calls.is_empty() {
        output.push(json!({
            "id": msg_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": clean_text, "annotations": []}]
        }));
    }
    for tc in &parsed_calls {
        output.push(json!({
            "id": format!("fc_{}_{}", resp_id, tc.index),
            "type": "function_call",
            "status": "completed",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments
        }));
    }

    let status = if finish_reason == "length" { "incomplete" } else { "completed" };
    Json(json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model_name,
        "output": output,
        "output_text": clean_text,
        "usage": {
            "input_tokens": p_toks,
            "input_tokens_details": {"cached_tokens": c_cached},
            "output_tokens": c_toks,
            "total_tokens": p_toks + c_toks
        }
    }))
    .into_response()
}

#[cfg(test)]
mod openai_responses_tests {
    use super::*;

    #[test]
    fn maps_reasoning_effort_levels_cleanly() {
        assert_eq!(resolve_reasoning_effort(None), (None, None));
        assert_eq!(resolve_reasoning_effort(Some("none")), (Some(false), Some(0)));
        assert_eq!(resolve_reasoning_effort(Some("minimal")), (Some(false), Some(0)));
        assert_eq!(resolve_reasoning_effort(Some("low")), (Some(true), Some(1024)));
        assert_eq!(resolve_reasoning_effort(Some("MEDIUM")), (Some(true), Some(4096)));
        assert_eq!(resolve_reasoning_effort(Some("high")), (Some(true), None));
        assert_eq!(resolve_reasoning_effort(Some("xhigh")), (Some(true), None));
    }

    #[test]
    fn converts_responses_input_tools_and_schema_format() {
        let input = json!([
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Check Paris weather"}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "21C sunny"},
            {"type": "message", "role": "user", "content": "Give 1-line JSON"}
        ]);
        let msgs = convert_responses_input_to_messages(Some("Be brief."), &input, None).unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].tool_calls.as_ref().unwrap().len(), 1);
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[4].role, "user");

        let flat_tools = vec![json!({
            "type": "function",
            "name": "get_weather",
            "description": "Fetch weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        })];
        let norm_tools = normalize_responses_tools(Some(&flat_tools)).unwrap();
        assert_eq!(norm_tools[0]["function"]["name"], "get_weather");

        let text_cfg = json!({
            "format": {
                "type": "json_schema",
                "name": "weather",
                "schema": {"type": "object", "properties": {"temp": {"type": "integer"}}, "required": ["temp"]}
            }
        });
        let rf = extract_responses_response_format(Some(&text_cfg)).unwrap();
        assert!(JsonSchemaGuard::from_response_format(&rf).is_some());
    }
}

#[cfg(test)]
mod anthropic_api_tests {
    use super::*;

    #[test]
    fn converts_anthropic_system_tools_and_tool_result_turn() {
        let sys = json!([{"type": "text", "text": "You are concise."}]);
        let msgs = vec![
            AnthropicMessage {
                role: "user".to_string(),
                content: json!("Check weather in Paris"),
                cache_control: None,
            },
            AnthropicMessage {
                role: "assistant".to_string(),
                content: json!([
                    {"type": "thinking", "thinking": "Need weather tool."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
                ]),
                cache_control: None,
            },
            AnthropicMessage {
                role: "user".to_string(),
                content: json!([
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "21C sunny"}]},
                    {"type": "text", "text": "Summarize in 1 line."}
                ]),
                cache_control: None,
            },
        ];
        let conv = convert_anthropic_messages(Some(&sys), &msgs);
        assert_eq!(conv.len(), 5);
        assert_eq!(conv[0].role, "system");
        assert_eq!(conv[1].role, "user");
        assert_eq!(conv[2].role, "assistant");
        assert_eq!(conv[2].reasoning_content.as_deref(), Some("Need weather tool."));
        assert_eq!(conv[2].tool_calls.as_ref().unwrap().len(), 1);
        assert_eq!(conv[3].role, "tool");
        assert_eq!(conv[4].role, "user");

        let tools = convert_anthropic_tools(&[json!({
            "name": "get_weather",
            "description": "Weather lookup",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
        })]);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], json!("get_weather"));
    }

    #[test]
    fn preserves_ranked_recall_cache_control_breakpoints() {
        let sys = json!([
            {"type": "text", "text": "Static brief and rules.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Dynamic date header."}
        ]);
        let msgs = vec![
            AnthropicMessage {
                role: "user".to_string(),
                content: json!([
                    {"type": "text", "text": "Compacted state and recent turns.", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "Per-turn recalled slices and current query."}
                ]),
                cache_control: None,
            },
        ];
        let conv = convert_anthropic_messages(Some(&sys), &msgs);
        assert_eq!(conv.len(), 2);
        let sys_arr = conv[0].content.as_ref().unwrap().as_array().expect("system preserves array");
        assert_eq!(sys_arr.len(), 2);
        assert!(has_non_null_cache_control(&sys_arr[0]));
        assert!(!has_non_null_cache_control(&sys_arr[1]));
        let user_arr = conv[1].content.as_ref().unwrap().as_array().expect("user preserves array");
        assert_eq!(user_arr.len(), 2);
        assert!(has_non_null_cache_control(&user_arr[0]));
        assert!(!has_non_null_cache_control(&user_arr[1]));
    }

    #[test]
    fn parses_thinking_budget_and_presence_penalty_fields() {
        let req_top: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "presence_penalty": 0.5,
            "thinking_budget": 1024
        }))
        .expect("top-level chat request");
        assert_eq!(req_top.presence_penalty, Some(0.5));
        assert_eq!(req_top.thinking_budget, Some(1024));

        let req_kwargs: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {
                "enable_thinking": true,
                "thinking_budget": 256
            }
        }))
        .expect("chat_template_kwargs request");
        assert_eq!(req_kwargs.thinking_budget, None);
        assert_eq!(
            req_kwargs
                .chat_template_kwargs
                .as_ref()
                .and_then(|v| v.thinking_budget),
            Some(256)
        );
    }
}

#[cfg(test)]
mod models_api_tests {
    use super::*;

    #[test]
    fn build_models_response_includes_openai_and_sinter_fields() {
        let resp = build_models_response("test-model", 8, true, false, MetalBackend::Metal4);

        assert_eq!(resp["object"], json!("list"));
        let data = resp["data"].as_array().expect("data array");
        assert_eq!(data.len(), 1);

        let model = &data[0];
        assert_eq!(model["id"], json!("test-model"));
        assert_eq!(model["object"], json!("model"));
        assert_eq!(model["owned_by"], json!("sinter"));
        assert!(model["created"].as_u64().is_some());

        let sinter = &model["sinter"];
        assert_eq!(sinter["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(sinter["metal_backend"], json!("metal4"));
        assert_eq!(sinter["max_batch"], json!(8));
        assert_eq!(sinter["loaded"], json!(true));
        assert_eq!(sinter["supports_vision"], json!(false));
        assert_eq!(sinter["supports_thinking_budget"], json!(true));
        assert_eq!(sinter["supports_reasoning_effort"], json!(true));
        assert_eq!(sinter["supported_efforts"], json!(["none", "low", "medium", "high"]));
        assert_eq!(sinter["default_effort"], json!("high"));

        let resp_m3 = build_models_response("test-model", 4, false, false, MetalBackend::Metal3);
        assert_eq!(resp_m3["data"][0]["sinter"]["metal_backend"], json!("metal3"));
    }

    #[test]
    fn models_endpoint_reflects_per_model_thinking_and_non_thinking_effort_caps() {
        // Non-thinking primary model (e.g. Llama 3 / Qwen3-Coder)
        let non_think = build_models_response_with_device(
            "mlx-community/Llama-3.2-1B-Instruct-4bit",
            4,
            true,
            false,
            MetalBackend::Metal4,
            None,
            INTERRUPTIBLE_PREFILL_CHUNK,
            false,
            false,
            false,
            crate::config::model_effort_capabilities_with_budget(false, None),
        );
        let s0 = &non_think["data"][0]["sinter"];
        assert_eq!(s0["supports_reasoning_effort"], json!(false));
        assert_eq!(s0["supports_thinking_budget"], json!(false));
        assert_eq!(s0["supported_efforts"], json!([]));
        assert_eq!(s0["default_effort"], Value::Null);

        // Registered secondary thinking model with --thinking-budget 4096
        let alt_think = build_registered_model_entry(
            "unsloth/Qwen4-35B-A3B-MLX-4bit",
            MetalBackend::Metal4,
            8,
            false,
            false,
            true,
            crate::config::model_effort_capabilities_with_budget(true, Some(4096)),
        );
        let s1 = &alt_think["sinter"];
        assert_eq!(s1["supports_reasoning_effort"], json!(true));
        assert_eq!(s1["supports_thinking_budget"], json!(true));
        assert_eq!(s1["supported_efforts"], json!(["none", "low", "medium", "high"]));
        assert_eq!(s1["default_effort"], json!("medium"));

        // Registered secondary non-thinking model (Qwen3-Coder)
        let alt_coder = build_registered_model_entry(
            "lmstudio-community/Qwen3-Coder-Next-MLX-6bit",
            MetalBackend::Metal4,
            4,
            false,
            false,
            false,
            crate::config::model_effort_capabilities_with_budget(false, Some(4096)),
        );
        let s2 = &alt_coder["sinter"];
        assert_eq!(s2["supports_reasoning_effort"], json!(false));
        assert_eq!(s2["supports_thinking_budget"], json!(false));
        assert_eq!(s2["supported_efforts"], json!([]));
        assert_eq!(s2["default_effort"], Value::Null);
    }

    #[test]
    fn post_think_guard_blocks_eos_after_natural_and_budget_think_close() {
        // Still inside <think> -> post-think guard inactive
        assert!(!should_require_post_think_content(true, false, true, 12));
        // Natural </think> close well below budget -> post-think guard MUST activate
        assert!(should_require_post_think_content(false, false, true, 12));
        // Non-thinking prompt -> post-think guard stays inactive
        assert!(!should_require_post_think_content(false, false, false, 0));
        // Once non-whitespace visible content arrives -> post-think guard deactivates
        assert!(!should_require_post_think_content(false, true, true, 12));

        // Speculative draft batches crossing </think> into EOS with only whitespace must be rejected
        const THINK_END: u32 = 151668;
        const EOS: u32 = 151645;
        const NL: u32 = 198;
        const TEXT: u32 = 42;
        assert!(!draft_seq_allowed_while_thinking(
            &[10, THINK_END, NL, EOS],
            Some(THINK_END),
            &[EOS],
            12,
            Some(1024),
            |dt| dt == TEXT,
        ));
        // Speculative draft crossing </think> into real non-whitespace content then EOS is allowed
        assert!(draft_seq_allowed_while_thinking(
            &[10, THINK_END, NL, TEXT, EOS],
            Some(THINK_END),
            &[EOS],
            12,
            Some(1024),
            |dt| dt == TEXT,
        ));
        // Speculative draft exceeding thinking_budget without closing </think> is rejected
        assert!(!draft_seq_allowed_while_thinking(
            &[10, 11, 12],
            Some(THINK_END),
            &[EOS],
            1022,
            Some(1024),
            |dt| dt == TEXT,
        ));
    }

    #[test]
    fn chunked_prefill_stops_on_disconnect_and_preserves_progress() {
        let tokens: Vec<u32> = (0..3500).collect();
        let chunks_run = AtomicUsize::new(0);
        let cancelled = prefill_range_interruptible(
            &tokens,
            0,
            tokens.len(),
            &|| chunks_run.load(Ordering::Relaxed) >= 2,
            |chunk| {
                assert!(chunk.len() <= INTERRUPTIBLE_PREFILL_CHUNK);
                chunks_run.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )
        .expect("interruptible prefill ok");
        assert_eq!(chunks_run.load(Ordering::Relaxed), 2);
        assert_eq!(cancelled, Some(2048));
    }

    #[test]
    fn sse_select_exits_immediately_when_client_drops() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<u32>();
            let (sse_tx, sse_rx) = mpsc::unbounded_channel::<u32>();
            let task = tokio::spawn(async move {
                loop {
                    let _ev = tokio::select! {
                        biased;
                        _ = sse_tx.closed() => break,
                        maybe_ev = ev_rx.recv() => match maybe_ev {
                            Some(ev) => ev,
                            None => break,
                        }
                    };
                }
            });
            // Simulate client dropping the HTTP connection before any token arrives
            let t0 = Instant::now();
            drop(sse_rx);
            task.await.unwrap();
            assert!(ev_tx.is_closed(), "ev_rx must be dropped immediately on client disconnect");
            assert!(
                t0.elapsed() < Duration::from_millis(100),
                "disconnect propagation took {:?}",
                t0.elapsed()
            );
        });
    }

    #[test]
    fn qwen_thinking_presence_penalty_default_and_greedy_parity() {
        // Qwen4 / Qwen3.5 / Qwen3.6 in both thinking and non-thinking chat at temp > 0 -> auto 1.5
        assert_eq!(
            resolve_presence_penalty(None, None, None, None, 0.7, true, true),
            QWEN_DEFAULT_PRESENCE_PENALTY
        );
        assert_eq!(
            resolve_presence_penalty(None, None, None, None, 0.7, false, true),
            QWEN_DEFAULT_PRESENCE_PENALTY
        );
        // Greedy temp=0 MUST stay strictly 0.0 even in thinking mode or with server --presence-penalty
        assert_eq!(resolve_presence_penalty(None, None, None, None, 0.0, true, true), 0.0);
        assert_eq!(resolve_presence_penalty(None, None, None, Some(1.5), 0.0, true, true), 0.0);
        assert_eq!(resolve_presence_penalty(None, None, None, Some(1.5), 1e-6, true, true), 0.0);
        // Explicit request presence_penalty=0.0 overrides auto-1.5 and server default
        assert_eq!(resolve_presence_penalty(Some(0.0), None, None, None, 0.7, true, true), 0.0);
        assert_eq!(resolve_presence_penalty(Some(0.0), None, None, Some(1.5), 0.7, true, true), 0.0);
        // Explicit request presence_penalty at temp=0 is honored when explicitly requested
        assert_eq!(resolve_presence_penalty(Some(1.2), None, None, None, 0.0, true, true), 1.2);
        // Explicit request repetition_penalty or frequency_penalty disables auto presence_penalty (no double penalty)
        assert_eq!(resolve_presence_penalty(None, Some(1.05), None, None, 0.7, true, true), 0.0);
        assert_eq!(resolve_presence_penalty(None, None, Some(0.4), None, 0.7, true, true), 0.0);
        // Server --presence-penalty 0.0 disables auto-1.5; explicit server value (e.g. 0.8) applies
        assert_eq!(resolve_presence_penalty(None, None, None, Some(0.0), 0.7, true, true), 0.0);
        assert_eq!(resolve_presence_penalty(None, None, None, Some(0.8), 0.7, true, true), 0.8);
        // Non-Qwen models stay 0.0 unless server default is set
        assert_eq!(resolve_presence_penalty(None, None, None, None, 0.7, true, false), 0.0);
        assert_eq!(resolve_presence_penalty(None, None, None, Some(0.6), 0.7, false, false), 0.6);
        // Frequency penalty resolution & greedy parity
        assert_eq!(resolve_frequency_penalty(None, Some(0.5), 0.7), 0.5);
        assert_eq!(resolve_frequency_penalty(None, Some(0.5), 0.0), 0.0);
        assert_eq!(resolve_frequency_penalty(Some(0.3), Some(0.5), 0.0), 0.3);
    }

    #[test]
    fn thinking_budget_server_default_respects_request_precedence() {
        assert_eq!(resolve_thinking_budget(None, None, Some(4096)), Some(4096));
        assert_eq!(resolve_thinking_budget(None, Some(1024), Some(4096)), Some(1024));
        assert_eq!(resolve_thinking_budget(Some(512), Some(1024), Some(4096)), Some(512));
        assert_eq!(resolve_thinking_budget(Some(0), None, Some(4096)), Some(0));
        assert_eq!(resolve_thinking_budget(None, None, None), None);
    }

    #[test]
    fn thinking_budget_clamps_safely_below_max_tokens() {
        // Explicit budget larger than max_tokens is clamped so </think> + answer always fit
        assert_eq!(clamp_thinking_budget_for_max_tokens(Some(4096), 512, true), Some(384));
        assert_eq!(clamp_thinking_budget_for_max_tokens(Some(100), 512, true), Some(100));
        // Unset budget in thinking mode auto-reserves answer headroom
        assert_eq!(clamp_thinking_budget_for_max_tokens(None, 256, true), Some(192));
        assert_eq!(clamp_thinking_budget_for_max_tokens(None, 1024, true), Some(768));
        assert_eq!(clamp_thinking_budget_for_max_tokens(None, 2048, true), Some(1536));
        assert_eq!(clamp_thinking_budget_for_max_tokens(None, 16, true), Some(0));
        // Explicit Some(0) stays 0; non-thinking mode stays untouched
        assert_eq!(clamp_thinking_budget_for_max_tokens(Some(0), 512, true), Some(0));
        assert_eq!(clamp_thinking_budget_for_max_tokens(None, 512, false), None);
        assert_eq!(clamp_thinking_budget_for_max_tokens(Some(256), 512, false), Some(256));
    }

    #[test]
    fn thinking_loop_detector_positive_and_zero_false_positives() {
        // Gate check: active inside <think> at all temperatures (including greedy temp=0 coding agents)
        assert!(should_detect_thinking_loop(true, 0.7));
        assert!(should_detect_thinking_loop(true, 0.0));
        assert!(should_detect_thinking_loop(true, 1e-6));
        assert!(!should_detect_thinking_loop(false, 0.7));

        // Positive: 4 consecutive identical blocks of length 16, 32, 64, 96, and 192 after a normal prefix
        for blk_len in [16usize, 32, 64, 96, 192] {
            let mut toks: Vec<u32> = (1000..1047).collect();
            let block: Vec<u32> = (0..blk_len).map(|i| 5000 + i as u32).collect();
            for rep in 0..3 {
                toks.extend_from_slice(&block);
                assert!(
                    !detect_thinking_repetition_loop(&toks),
                    "must NOT trigger on only {} repeats (len={blk_len})",
                    rep + 1
                );
            }
            toks.extend_from_slice(&block);
            assert!(
                detect_thinking_repetition_loop(&toks),
                "must trigger on 4 consecutive identical blocks (len={blk_len})"
            );
        }

        // Positive: shorter 10-token sentence repeated 5x consecutively inside <think>
        let mut short_sent: Vec<u32> = (100..120).collect();
        let sent10: Vec<u32> = (300..310).collect();
        for _ in 0..4 {
            short_sent.extend_from_slice(&sent10);
        }
        assert!(!detect_thinking_repetition_loop(&short_sent));
        short_sent.extend_from_slice(&sent10);
        assert!(detect_thinking_repetition_loop(&short_sent));

        // Positive: shorter degenerate cycle (e.g. 6-token mantra repeated 12x = 72 tokens)
        let mut short_cycle: Vec<u32> = (100..140).collect();
        let mantra = [42u32, 43, 44, 45, 46, 47];
        for _ in 0..12 {
            short_cycle.extend_from_slice(&mantra);
        }
        assert!(detect_thinking_repetition_loop(&short_cycle));

        // Positive: visible content repetition loop (5 consecutive identical 18-token sentences)
        let mut content_loop: Vec<u32> = (200..250).collect();
        let sentence: Vec<u32> = (8000..8018).collect();
        for _ in 0..4 {
            content_loop.extend_from_slice(&sentence);
            assert!(!detect_content_repetition_loop(&content_loop));
        }
        content_loop.extend_from_slice(&sentence);
        assert!(detect_content_repetition_loop(&content_loop));

        // Zero false positives: normal prose / code / math derivations with repeated structure
        // but changing step numbers, indices, or variables (e.g., Step 1..Step 8).
        let mut numbered_steps = Vec::new();
        for step in 1u32..=12 {
            numbered_steps.extend_from_slice(&[
                10, 20, step, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170,
            ]);
        }
        assert!(!detect_thinking_repetition_loop(&numbered_steps));
        assert!(!detect_content_repetition_loop(&numbered_steps));

        // Zero false positives: non-consecutive repeated 24-token blocks separated by new reasoning
        let mut spaced = Vec::new();
        let blk24: Vec<u32> = (700..724).collect();
        for sep in 0u32..6 {
            spaced.extend_from_slice(&blk24);
            spaced.push(9000 + sep);
        }
        assert!(!detect_thinking_repetition_loop(&spaced));
        assert!(!detect_content_repetition_loop(&spaced));

        // Short-period exact loop boundary: 15 identical single tokens do not trigger; 16 do (e.g. "……" x 16)
        assert!(!detect_thinking_repetition_loop(&vec![7u32; 15]));
        assert!(detect_thinking_repetition_loop(&vec![7u32; 16]));
        assert!(!detect_content_repetition_loop(&vec![7u32; 15]));
        assert!(detect_content_repetition_loop(&vec![7u32; 16]));

        // Positive: short 2-token phrase ("再见\n") repeated 12x triggers immediately
        let mut bye_loop = vec![100u32, 101, 102];
        for _ in 0..11 {
            bye_loop.extend_from_slice(&[500, 501]);
        }
        assert!(!detect_content_repetition_loop(&bye_loop));
        bye_loop.extend_from_slice(&[500, 501]);
        assert!(detect_content_repetition_loop(&bye_loop));

        // Positive: fixed-width templated counter-incrementing loop (16x) catches "第101条：见官网" spam
        let mut templated_toks = Vec::new();
        for step in 100u32..116 {
            templated_toks.extend_from_slice(&[10, 20, step, 30, 40, 50, 60, 70]);
        }
        assert!(detect_content_repetition_loop(&templated_toks));
        assert!(detect_thinking_repetition_loop(&templated_toks));

        // Positive: non-periodic low-entropy trigram collapse ("……再见……再见！……" jittered soup)
        let mut soup = Vec::new();
        let pattern = [801u32, 802, 801, 801, 802, 803, 801, 802, 804, 801, 802, 801, 803];
        while soup.len() < TRIGRAM_COLLAPSE_WINDOW {
            soup.extend_from_slice(&pattern);
        }
        assert!(detect_content_repetition_loop(&soup));

        // Positive: variable-width digit-normalized line template loop ("第1条：见官网" .. "第16条：见官网")
        let mut line_tracker = ContentLineLoopTracker::default();
        for i in 1..=15 {
            assert!(
                !line_tracker.feed(&format!("第{i}条款：见官网\n")),
                "must not fire before 16 consecutive template lines (at line {i})"
            );
        }
        assert!(
            line_tracker.feed("第16条款：见官网\n"),
            "must stop 24,000-line templated clause spam cleanly at line 16"
        );

        // Positive: alternating 2-template lines ("……" and "再见" filling >= 24/28 lines)
        let mut alt_tracker = ContentLineLoopTracker::default();
        let mut fired = false;
        for i in 0..28 {
            let line = if i % 2 == 0 { "……\n" } else { "再见\n" };
            if alt_tracker.feed(line) {
                fired = true;
                break;
            }
        }
        assert!(fired, "must catch alternating ellipsis/goodbye collapse");

        // Zero false positives: normal 30-line Markdown table & distinct numbered list
        let mut ok_tracker = ContentLineLoopTracker::default();
        let verbs = ["Build", "Verify", "Optimize", "Document", "Benchmark", "Refactor"];
        let nouns = ["kernel", "router", "cache", "sampler", "tokenizer", "server", "cli"];
        for i in 1..=30 {
            let v = verbs[i % verbs.len()];
            let n = nouns[i % nouns.len()];
            assert!(!ok_tracker.feed(&format!("{i}. {v} the {n} subsystem for milestone {i}\n")));
        }
        let mut table_tracker = ContentLineLoopTracker::default();
        for i in 1..=30 {
            let name = format!("model_{}_{}", (b'a' + (i % 26) as u8) as char, i);
            assert!(!table_tracker.feed(&format!("| {name} | {i}.5 tok/s | PASS |\n")));
        }
    }

    #[test]
    fn adaptive_prefill_chunk_respects_smaller_laptop_chunk_size() {
        let tokens: Vec<u32> = (0..700).collect();
        let mut sizes = Vec::new();
        let res = prefill_range_interruptible_with_chunk(
            &tokens,
            0,
            tokens.len(),
            256,
            &|| false,
            |chunk| {
                sizes.push(chunk.len());
                Ok(())
            },
        )
        .expect("adaptive prefill ok");
        assert_eq!(res, None);
        assert_eq!(sizes, vec![256, 256, 188]);
    }

    #[test]
    fn chunked_prefill_step_bounds_interleaving_and_breakpoints() {
        // Without breakpoints: advances by interleave chunk size (256) and marks only the tail chunk `is_last`.
        let mut cursor = 0usize;
        let mut steps = Vec::new();
        while cursor < 700 {
            let (next_end, hit_bp, is_last) = prefill_step_bounds(cursor, 700, &[], INTERLEAVE_PREFILL_CHUNK);
            steps.push((cursor, next_end, hit_bp, is_last));
            cursor = next_end;
        }
        assert_eq!(
            steps,
            vec![
                (0, 256, None, false),
                (256, 512, None, false),
                (512, 700, None, true),
            ]
        );

        // With explicit cache_control breakpoint inside the chunk window: stops cleanly at breakpoint first.
        let bps = [300usize];
        assert_eq!(prefill_step_bounds(0, 700, &bps, 256), (256, None, false));
        assert_eq!(prefill_step_bounds(256, 700, &bps, 256), (300, Some(300), false));
        assert_eq!(prefill_step_bounds(300, 700, &bps, 256), (556, None, false));
        assert_eq!(prefill_step_bounds(556, 700, &bps, 256), (700, None, true));

        // Breakpoint at prompt_len - 1 is ignored (must stop at or before prompt_len - 2).
        assert_eq!(prefill_step_bounds(500, 700, &[699], 256), (700, None, true));
    }

    #[test]
    fn models_response_embeds_device_profile_when_present() {
        let prof = crate::device::DeviceProfile::from_hardware(
            "Apple M3 Pro",
            18,
            36,
            24_576,
            true,
            true,
            false,
            true,
        );
        let resp = build_models_response_with_device(
            "qwen4-test",
            1,
            true,
            true,
            MetalBackend::Metal4,
            Some(&prof),
            512,
            false,
            true,
            true,
            crate::config::model_effort_capabilities(true),
        );
        assert_eq!(resp["data"][0]["sinter"]["ui_friendly"], true);
        let dev = &resp["data"][0]["sinter"]["device"];
        assert_eq!(dev["name"], "Apple M3 Pro");
        assert_eq!(dev["tier"], "pro");
        assert_eq!(dev["gpu_cores"], 18);
        assert_eq!(dev["prefill_chunk"], 512);
        assert_eq!(dev["kv_int8"], false);
        assert_eq!(dev["kv_q4"], true);
        assert_eq!(dev["kv_mode"], "q4");
    }

    #[test]
    fn periodic_prefix_checkpoints_space_4k_steps_around_semantic_breakpoints() {
        // Short prompt (< 6144) adds no periodic checkpoints
        let mut short_bps = vec![512, 1800];
        append_periodic_cache_breakpoints(&mut short_bps, 5000, 4096);
        assert_eq!(short_bps, vec![512, 1800]);

        // 15K prompt with semantic breakpoints at 600 and 4200 skips 4096 (too close to 4200)
        // and inserts 8192 and 12288 cleanly.
        let mut long_bps = vec![600, 4200];
        append_periodic_cache_breakpoints(&mut long_bps, 15_000, 4096);
        assert_eq!(long_bps, vec![600, 4200, 8192, 12_288]);
    }

    #[test]
    fn spock_witness_server_batch_and_slots() {
        // Code-binding witness for `specs/sinter_server_batch_and_slots.spock`
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_server_batch_and_slots.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        // Verify chunked prefill cursor monotonically respects prompt & breakpoint bounds (`inv_seq_bounds`).
        let mut cursor = 0usize;
        let prompt_len = 2048usize;
        let bps = [512usize, 1024usize];
        while cursor < prompt_len {
            let (next_end, _hit_bp, is_last) =
                prefill_step_bounds(cursor, prompt_len, &bps, 384);
            assert!(next_end > cursor && next_end <= prompt_len);
            cursor = next_end;
            assert_eq!(is_last, cursor == prompt_len);
        }

        // Verify `emit_gen_event` and `deliver_reply` handle disconnected clients cleanly without panicking.
        let (tx, rx) = mpsc::unbounded_channel::<GenEvent>();
        assert!(emit_gen_event(
            &tx,
            GenEvent::Delta {
                reasoning: String::new(),
                content: "ok".into()
            }
        ));
        drop(rx);
        assert!(!emit_gen_event(&tx, GenEvent::Error("client dropped".into())));

        let (otx, orx) = oneshot::channel::<u64>();
        drop(orx);
        deliver_reply(otx, 42, "spock_witness");
    }

    #[test]
    fn spock_witness_prefix_cache_lifecycle() {
        // Code-binding witness for `specs/sinter_prefix_cache_lifecycle.spock`
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_prefix_cache_lifecycle.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        // Verify RAM LRU eviction keeps pinned & unpinned prefix slots within their hard caps (`inv_ram_quota_bounded`).
        let metrics = StatusMetrics {
            initializing: AtomicBool::new(false),
            load_failed: AtomicBool::new(false),
            loaded: AtomicBool::new(true),
            vision_loaded: AtomicBool::new(false),
            metal3_backend: AtomicBool::new(false),
            weight_bytes: AtomicU64::new(0),
            prefix_cache_entries: AtomicUsize::new(0),
            prefix_cache_bytes: AtomicU64::new(0),
            disk_prefix_cache_hits: AtomicU64::new(0),
            last_activity_epoch_ms: AtomicU64::new(0),
            requests_served: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            max_batch: 2,
            idle_unload_override_secs: AtomicU64::new(0),
            residency_pinned: AtomicBool::new(false),
            active_model_idx: AtomicUsize::new(0),
            media_warm: AtomicBool::new(false),
        };
        let mut cache: VecDeque<(Arc<StateSnapshot>, bool)> = VecDeque::new();
        for i in 0..(PREFIX_CACHE_SLOTS + 6) {
            let snap = StateSnapshot::new_qwen4(
                vec![i as u32; 8],
                8,
                vec![],
                vec![],
                vec![],
                vec![],
                None,
            );
            push_prefix_snapshot(&mut cache, snap, false, &metrics);
            assert!(cache.iter().filter(|(_, p)| !*p).count() <= PREFIX_CACHE_SLOTS);
        }
        for i in 0..(SYS_PREFIX_CACHE_SLOTS + 4) {
            let snap = StateSnapshot::new_qwen4(
                vec![1000 + i as u32; 8],
                8,
                vec![],
                vec![],
                vec![],
                vec![],
                None,
            );
            push_prefix_snapshot(&mut cache, snap, true, &metrics);
            assert!(cache.iter().filter(|(_, p)| *p).count() <= SYS_PREFIX_CACHE_SLOTS);
        }
        assert_eq!(cache.len(), PREFIX_CACHE_SLOTS + SYS_PREFIX_CACHE_SLOTS);

        // Verify disk prefix cache pruning enforces `max_bytes` quota (`inv_disk_quota_bounded`).
        let dir = std::env::temp_dir().join(format!(
            "sinter_spock_prefix_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        for idx in 0..4u8 {
            let f = dir.join(format!("entry_{idx}.spfx"));
            std::fs::write(&f, vec![idx; 64]).expect("write test spfx");
        }
        prune_disk_prefix_dir(&dir, 128);
        let remaining_bytes: u64 = std::fs::read_dir(&dir)
            .expect("read dir")
            .flatten()
            .filter_map(|e| e.metadata().ok().map(|m| m.len()))
            .sum();
        assert!(remaining_bytes <= 128, "expected <= 128 bytes after prune, got {remaining_bytes}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metal_error_and_timings_contract_uses_structured_json_envelope() {
        use axum::http::header::CONTENT_TYPE;

        // Verify media & chat error responses use canonical `{"error":{"type","code","message"}}`
        let media_err = openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            "media_backend_not_configured",
            "Media backend not configured (start sinter with --media-url http://127.0.0.1:8091)",
        );
        assert_eq!(media_err.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            media_err
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/json")
        );

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let body = rt
            .block_on(axum::body::to_bytes(media_err.into_body(), usize::MAX))
            .unwrap();
        let parsed: Value = serde_json::from_slice(&body).unwrap();
        assert!(parsed["error"].is_object());
        assert_eq!(parsed["error"]["type"], json!("service_unavailable_error"));
        assert_eq!(parsed["error"]["code"], json!("media_backend_not_configured"));
        assert!(parsed["error"]["message"].as_str().unwrap().contains("--media-url"));

        // Verify Metal streaming final chunk emits exact `timings` keys and omits `usage` until requested
        let timings = CompletionTimings::new(12.5, 185.0, 20, 15);
        let final_chunk = chat_stream_final_chunk(
            "chatcmpl-test",
            1_700_000_000,
            "qwen4",
            Some("sinter-metal4-m3ultra"),
            "stop",
            timings,
        );
        assert_eq!(final_chunk["timings"]["ttft_ms"], json!(12.5));
        assert_eq!(final_chunk["timings"]["decode_tok_s"], json!(185.0));
        assert_eq!(final_chunk["timings"]["spec_drafted"], json!(20));
        assert_eq!(final_chunk["timings"]["spec_accepted"], json!(15));
        assert!(final_chunk.get("usage").is_none());

        // Verify SSE error payload is structured JSON object
        let sse_err = openai_error_body("server_error", "inference_error", "kv limit");
        assert_eq!(sse_err["error"]["type"], json!("server_error"));
        assert_eq!(sse_err["error"]["code"], json!("inference_error"));
        assert_eq!(sse_err["error"]["message"], json!("kv limit"));
    }

    #[test]
    fn video_generation_cancel_mid_poll_unloads_media_before_releasing_gpu() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let media_lock_arc = Arc::new(tokio::sync::Mutex::new(()));
            let media_lock = Arc::clone(&media_lock_arc).lock_owned().await;
            let (release_tx, mut release_rx) = oneshot::channel::<()>();
            let hold_guard = GpuHoldGuard {
                release_tx: Some(release_tx),
            };

            let (job_entered_tx, job_entered_rx) = oneshot::channel::<()>();
            let (unload_started_tx, unload_started_rx) = oneshot::channel::<()>();
            let (allow_unload_finish_tx, allow_unload_finish_rx) = oneshot::channel::<()>();
            let unload_completed = Arc::new(AtomicBool::new(false));
            let unload_completed_bg = Arc::clone(&unload_completed);

            // Spawn the caller task simulating `handle_videos_generations`
            let caller = tokio::spawn(async move {
                run_cancel_safe_gpu_held_job(
                    media_lock,
                    Some(hold_guard),
                    true,
                    move || async move {
                        let _ = job_entered_tx.send(());
                        // Simulate long-running `poll_sdcpp_job` waiting for video frames.
                        std::future::pending::<Result<Value, String>>().await
                    },
                    move |cancelled| async move {
                        assert!(cancelled, "disconnect must pass cancelled=true to cancel+unload hook");
                        let _ = unload_started_tx.send(());
                        let _ = allow_unload_finish_rx.await;
                        unload_completed_bg.store(true, Ordering::SeqCst);
                    },
                )
                .await
            });

            // Wait until video poll is actively in-flight, then simulate HTTP client disconnect!
            job_entered_rx.await.expect("video job entered");
            caller.abort();
            let _ = caller.await;

            // Cancel MUST trigger `unload_media_models` while STILL holding Sinter's GPU worker!
            tokio::time::timeout(Duration::from_secs(2), unload_started_rx)
                .await
                .expect("unload started timeout")
                .expect("unload started signal");

            assert!(
                !unload_completed.load(Ordering::SeqCst),
                "unload should still be in progress"
            );
            assert!(
                matches!(release_rx.try_recv(), Err(oneshot::error::TryRecvError::Empty)),
                "GPU worker MUST NOT be released while media weights are still unloading"
            );
            assert!(
                media_lock_arc.try_lock().is_err(),
                "media_gpu_lock MUST remain held until media unload completes"
            );

            // Allow `unload_media_models` to finish -> GPU worker + lock release strictly AFTER.
            allow_unload_finish_tx.send(()).unwrap();
            tokio::time::timeout(Duration::from_secs(2), release_rx)
                .await
                .expect("gpu release timeout")
                .expect("gpu release signal");
            assert!(
                unload_completed.load(Ordering::SeqCst),
                "unload MUST finish before GPU release"
            );
        });
    }

    #[test]
    fn load_model_failure_after_unload_and_hold_gpu_maintain_strict_residency_consistency() {
        let make_metrics = || StatusMetrics {
            initializing: AtomicBool::new(false),
            load_failed: AtomicBool::new(false),
            loaded: AtomicBool::new(false),
            vision_loaded: AtomicBool::new(false),
            metal3_backend: AtomicBool::new(false),
            weight_bytes: AtomicU64::new(0),
            prefix_cache_entries: AtomicUsize::new(0),
            prefix_cache_bytes: AtomicU64::new(0),
            disk_prefix_cache_hits: AtomicU64::new(0),
            last_activity_epoch_ms: AtomicU64::new(0),
            requests_served: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            max_batch: 2,
            idle_unload_override_secs: AtomicU64::new(0),
            residency_pinned: AtomicBool::new(false),
            active_model_idx: AtomicUsize::new(ACTIVE_MODEL_NONE),
            media_warm: AtomicBool::new(false),
        };

        let metrics = make_metrics();
        let mut engine: Option<usize> = None;
        let mut loaded_idx: Option<usize> = None;

        // 1. Load model 0 pinned hot -> consistent loaded/pinned/active state.
        let r0 = execute_load_model_cmd(
            &mut engine,
            &mut loaded_idx,
            0,
            Some(true),
            Some(600),
            &metrics,
            |e, l| {
                *e = None;
                *l = None;
            },
            |e, idx| {
                *e = Some(idx);
                Ok(())
            },
        );
        assert!(r0.is_ok());
        assert_eq!(engine, Some(0));
        assert_eq!(loaded_idx, Some(0));
        assert!(metrics.loaded.load(Ordering::Relaxed));
        assert_eq!(metrics.active_model_idx_opt(), Some(0));
        assert!(metrics.residency_pinned.load(Ordering::Relaxed));

        // 2. Switch to model 1 with pin_hot=true where load fails AFTER unloading model 0:
        //    loaded_idx, active_model_idx, loaded, and residency_pinned MUST all roll back cleanly.
        let r1 = execute_load_model_cmd(
            &mut engine,
            &mut loaded_idx,
            1,
            Some(true),
            None,
            &metrics,
            |e, l| {
                *e = None;
                *l = None;
            },
            |_e, _idx| Err("corrupt safetensors header".to_string()),
        );
        assert!(r1.is_err());
        assert_eq!(engine, None);
        assert_eq!(loaded_idx, None);
        assert!(!metrics.loaded.load(Ordering::Relaxed));
        assert_eq!(metrics.active_model_idx_opt(), None);
        assert!(!metrics.residency_pinned.load(Ordering::Relaxed));

        // 3. Reload model 0 pinned hot, then exercise HoldGpu:
        //    pin & active_model_idx MUST be cleared during handoff and restored cleanly afterward.
        execute_load_model_cmd(
            &mut engine,
            &mut loaded_idx,
            0,
            Some(true),
            None,
            &metrics,
            |e, l| {
                *e = None;
                *l = None;
            },
            |e, idx| {
                *e = Some(idx);
                Ok(())
            },
        )
        .unwrap();

        let mut saw_unloaded_during_hold = false;
        execute_hold_gpu_cmd(
            &mut engine,
            &mut loaded_idx,
            &metrics,
            |e, l| {
                *e = None;
                *l = None;
            },
            || {
                assert!(!metrics.loaded.load(Ordering::Relaxed));
                assert_eq!(metrics.active_model_idx_opt(), None);
                assert!(!metrics.residency_pinned.load(Ordering::Relaxed));
                saw_unloaded_during_hold = true;
            },
            || {},
            |e, idx| {
                *e = Some(idx);
                Ok(())
            },
        );
        assert!(saw_unloaded_during_hold);
        assert_eq!(engine, Some(0));
        assert_eq!(loaded_idx, Some(0));
        assert!(metrics.loaded.load(Ordering::Relaxed));
        assert_eq!(metrics.active_model_idx_opt(), Some(0));
        assert!(metrics.residency_pinned.load(Ordering::Relaxed));

        // 4. HoldGpu where hot-pin restore fails -> stays cleanly unloaded and unpinned!
        execute_hold_gpu_cmd(
            &mut engine,
            &mut loaded_idx,
            &metrics,
            |e, l| {
                *e = None;
                *l = None;
            },
            || {},
            || {},
            |_e, _idx| Err("OOM during reload".to_string()),
        );
        assert_eq!(engine, None);
        assert_eq!(loaded_idx, None);
        assert!(!metrics.loaded.load(Ordering::Relaxed));
        assert_eq!(metrics.active_model_idx_opt(), None);
        assert!(!metrics.residency_pinned.load(Ordering::Relaxed));
    }

    #[test]
    fn image_coresidency_checks_working_set_budget_on_high_memory_hosts() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // 32 GiB host: never co-resides even if working set is large
        assert!(!can_coreside_image_generation(32, 24 * GIB, 8 * GIB, 12 * GIB));
        // 64 GiB host with 48 GiB Metal working set + 28 GiB Qwen4 + 16 GiB Klein + 10 GiB headroom = 54 GiB > 48 GiB -> MUST hand off!
        assert!(!can_coreside_image_generation(64, 48 * GIB, 28 * GIB, 16 * GIB));
        // 96 GiB host with 78 GiB Metal working set + 55 GiB active Sinter phys + 38 GiB Flux/Krea2 + 10 GiB headroom = 103 GiB > 78 GiB -> MUST hand off!
        assert!(!can_coreside_image_generation(96, 78 * GIB, 55 * GIB, 38 * GIB));
        // 96 GiB host with 78 GiB Metal working set + 28 GiB Qwen4 + 16 GiB Klein + 10 GiB headroom = 54 GiB <= 78 GiB -> safe to co-reside!
        assert!(can_coreside_image_generation(96, 78 * GIB, 28 * GIB, 16 * GIB));
        // 64 GiB host with 48 GiB working set + cold (0 GiB) LLM + 16 GiB image + 10 GiB headroom = 26 GiB <= 48 GiB -> safe!
        assert!(can_coreside_image_generation(64, 48 * GIB, 0, 16 * GIB));
        // Budget estimation differentiates smaller flux3-klein/sdxl vs heavy FP16 Flux/Krea2/Qwen-Image models.
        assert!(
            estimate_image_model_gpu_bytes(Some("flux3-klein"), None)
                < estimate_image_model_gpu_bytes(Some("krea2-raw"), None)
        );
        assert!(
            estimate_image_model_gpu_bytes(Some("flux3-klein"), None)
                < estimate_image_model_gpu_bytes(Some("qwen-image-2.1"), None)
        );
    }

    #[test]
    fn image_job_keeps_sd_server_warm_on_success_but_cancels_and_unloads_on_drop() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let media_lock_arc = Arc::new(tokio::sync::Mutex::new(()));
            let unloaded = Arc::new(AtomicBool::new(false));
            let unloaded_cb = Arc::clone(&unloaded);
            let media_lock = Arc::clone(&media_lock_arc).lock_owned().await;
            let res = run_cancel_safe_gpu_held_job(
                media_lock,
                None,
                false,
                move || async move { Ok::<_, String>(json!({"ok": true})) },
                move |_cancelled| async move {
                    unloaded_cb.store(true, Ordering::SeqCst);
                },
            )
            .await;
            assert!(res.is_ok());
            assert!(
                !unloaded.load(Ordering::SeqCst),
                "successful image gen with unload_on_success=false must keep sd-server warm"
            );
        });
    }

    #[test]
    fn bounded_flat_kv_max_seq_caps_muse_glimmer_1m_to_budget() {
        // Muse Glimmer 1.5 30B: 52 layers, 2 KV heads, hd=128, KV-int8 -> 27,456 B/tok.
        // At 1M tokens that would allocate 28.8 GB per slot; 4 GiB budget caps it to 155,648 tokens (~4.0 GB).
        let capped = bounded_flat_kv_max_seq(
            1_048_576,
            52,
            2,
            128,
            true,
            false,
            DEFAULT_FLAT_KV_SLOT_BUDGET_BYTES,
        );
        assert_eq!(capped, 155_648);
        let bytes = 2 * 52 * 2 * (128 + 4) * capped;
        assert!(bytes <= DEFAULT_FLAT_KV_SLOT_BUDGET_BYTES);
        assert!(capped >= 131_072);

        // Small requested max_seq is preserved verbatim.
        assert_eq!(
            bounded_flat_kv_max_seq(
                32_768,
                52,
                2,
                128,
                true,
                false,
                DEFAULT_FLAT_KV_SLOT_BUDGET_BYTES
            ),
            32_768
        );
        // Q4 KV allows roughly 2x more sequence length than int8 within the same byte budget.
        let capped_q4 = bounded_flat_kv_max_seq(
            1_048_576,
            52,
            2,
            128,
            false,
            true,
            DEFAULT_FLAT_KV_SLOT_BUDGET_BYTES,
        );
        assert!(capped_q4 > capped);
        // FP16 KV uses ~2x bytes/tok vs int8 and caps proportionally lower.
        let capped_fp16 = bounded_flat_kv_max_seq(
            1_048_576,
            52,
            2,
            128,
            false,
            false,
            DEFAULT_FLAT_KV_SLOT_BUDGET_BYTES,
        );
        assert!(capped_fp16 < capped && capped_fp16 >= MIN_FLAT_KV_MAX_SEQ);
        // Zero-dimension defensive guard returns requested_max_seq unchanged.
        assert_eq!(
            bounded_flat_kv_max_seq(
                65_536,
                0,
                2,
                128,
                true,
                false,
                DEFAULT_FLAT_KV_SLOT_BUDGET_BYTES
            ),
            65_536
        );
        // Never drops below MIN_FLAT_KV_MAX_SEQ even for huge-layer models.
        assert_eq!(
            bounded_flat_kv_max_seq(1_048_576, 128, 16, 128, false, false, 256 * 1024 * 1024),
            MIN_FLAT_KV_MAX_SEQ
        );
    }

    #[test]
    fn audio_transcriptions_multipart_and_json_parsers_handle_dictation_fields() {
        let wav = crate::audio::encode_wav_pcm16(&vec![0.0f32; 1600], 16_000);
        let boundary = "----SinterTestBoundary7MA4YWxkTrZu0gW";
        let mut mp = Vec::new();
        mp.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
        );
        mp.extend_from_slice(&wav);
        mp.extend_from_slice(format!("\r\n--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(
            b"Content-Disposition: form-data; name=\"mode\"\r\n\r\ndictate",
        );
        mp.extend_from_slice(format!("\r\n--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(
            b"Content-Disposition: form-data; name=\"space_vocab\"\r\n\r\n[\"Sinter\", \"Mahi\", \"Taura\"]",
        );
        mp.extend_from_slice(format!("\r\n--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(
            b"Content-Disposition: form-data; name=\"language\"\r\n\r\nen",
        );
        mp.extend_from_slice(format!("\r\n--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(
            b"Content-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json",
        );
        mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let mut hdrs = HeaderMap::new();
        hdrs.insert(
            axum::http::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}")
                .parse()
                .unwrap(),
        );
        let parsed = parse_transcription_http_request(&hdrs, &Bytes::from(mp))
            .expect("parse multipart transcription");
        assert_eq!(parsed.audio_bytes, wav);
        assert_eq!(parsed.format_hint.as_deref(), Some("wav"));
        assert_eq!(parsed.mode, crate::qwen3_asr::DictationMode::Dictate);
        assert!(parsed.explicit_mode);
        assert_eq!(parsed.space_vocab, vec!["Sinter", "Mahi", "Taura"]);
        assert_eq!(parsed.language.as_deref(), Some("en"));
        assert_eq!(parsed.response_format, "verbose_json");

        // JSON base64 payload path
        let b64 = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &wav);
        let jbody = serde_json::to_vec(&json!({
            "audio_base64": b64,
            "format": "wav",
            "mode": "verbatim",
            "space_vocab": ["Spock", "Tipu"],
            "stream": true
        }))
        .unwrap();
        let mut jhdrs = HeaderMap::new();
        jhdrs.insert(
            axum::http::header::CONTENT_TYPE,
            "application/json".parse().unwrap(),
        );
        let jparsed = parse_transcription_http_request(&jhdrs, &Bytes::from(jbody))
            .expect("parse json transcription");
        assert_eq!(jparsed.audio_bytes, wav);
        assert_eq!(jparsed.mode, crate::qwen3_asr::DictationMode::Verbatim);
        assert!(jparsed.explicit_mode);
        assert_eq!(jparsed.space_vocab, vec!["Spock", "Tipu"]);
        assert!(jparsed.stream);
    }
}
