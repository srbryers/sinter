//! Native CUDA HTTP/SSE inference server for Sinter on Linux/NVIDIA GPUs.
//!
//! Features:
//! - Dedicated continuous-batching GPU worker (`--max-batch 1..=4`, single-pass multi-slot decode)
//! - Solo-stream lossless speculative decoding:
//!     - Zero-VRAM `PromptLookup` + `SessionNgramBank` (always on)
//!     - Optional CUDA DFlash2 block-diffusion drafter (`--dflash <repo-or-dir>`)
//! - Automatic multi-turn KV/DeltaNet/DFlash2 RAM prefix caching (`cached_tokens`)
//! - Three native API surfaces:
//!     - OpenAI `/v1/chat/completions` (streaming SSE + non-streaming, live tool calls, reasoning)
//!     - Anthropic `/v1/messages` + `/v1/messages/count_tokens` (Claude Code compatible)
//!     - OpenAI `/v1/responses` (Codex CLI / OpenCode compatible)

#![cfg(not(target_os = "macos"))]

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::compact::{
    build_score_token_batch, execute_compact_hybrid_http, execute_embeddings_http,
    execute_score_http, execute_score_with_sidecar, maybe_compact_messages_hybrid,
    score_yes_no_logits, CompactHttpRequest, DenseSidecarClient, EmbedJob, EmbeddingHttpRequest,
    RankedCompactionConfig, ScoreHttpRequest, ScoreJob, ScoreResultItem, SidecarCmd,
    YesNoTokenIds,
};

use crate::config::{ModelFamily, detect_model_family};
use crate::cuda::CudaDeviceSummary;
use crate::cuda_dense::{CudaKvSnapshot, DenseCudaEngine};
use crate::cuda_dflash2::{Dflash2CudaSnapshot, Dflash2CudaState};
use crate::cuda_qwen4::{QWEN4_CUDA_MAX_SLOTS, QWEN4_CUDA_MAX_SPEC_B, Qwen4CudaEngine, Qwen4CudaSnapshot};
use crate::output_contract::{
    chat_stream_final_chunk, chat_stream_usage_chunk, chat_usage_json, openai_error_body,
    openai_error_for_status, openai_error_response, responses_sse_error_payload,
    CompletionTimings, StreamOptions,
};
use crate::sampler::{Sampler, SamplingParams};
use crate::schema_guard::ToolCallGuard;
use crate::speculate::{CudaDflashController, RequestDrafter, SessionNgramBank};
use crate::tokenizer::{
    ChatFormat, ChatMessage, ChatTemplateOptions, QwenTokenizer, StreamTextSplitter,
    apply_chat_template, detect_chat_format, detect_thinking_default,
};

const MAX_RAM_PREFIX_SLOTS: usize = 16;
static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

enum CudaEngine {
    Dense(DenseCudaEngine),
    Qwen4(Qwen4CudaEngine),
}

enum CudaPrefixSnap {
    Dense(CudaKvSnapshot),
    Qwen4(Qwen4CudaSnapshot, Option<Dflash2CudaSnapshot>),
}

impl CudaEngine {
    fn load(model_path: &std::path::Path, max_seq: usize) -> Result<Self, String> {
        match detect_model_family(model_path)? {
            ModelFamily::Dense(_) => Ok(Self::Dense(DenseCudaEngine::load(model_path, max_seq)?)),
            ModelFamily::Qwen4Moe(_) => Ok(Self::Qwen4(Qwen4CudaEngine::load(model_path, max_seq)?)),
            other => Err(format!(
                "CUDA backend supports Dense (Qwen3/Qwen2/Llama3/Mistral) and Qwen4 MoE; got `{:?}`",
                other
            )),
        }
    }

    fn device_summary(&self) -> &CudaDeviceSummary {
        match self {
            Self::Dense(e) => &e.ctx.summary,
            Self::Qwen4(e) => &e.ctx.summary,
        }
    }

    fn max_seq(&self) -> usize {
        match self {
            Self::Dense(e) => e.max_seq,
            Self::Qwen4(e) => e.max_seq,
        }
    }

    fn eos_ids(&self) -> &[u32] {
        match self {
            Self::Dense(e) => &e.cfg.eos_token_ids,
            Self::Qwen4(e) => &e.cfg.eos_token_ids,
        }
    }

    fn is_qwen4(&self) -> bool {
        matches!(self, Self::Qwen4(_))
    }

    fn is_eos(&self, tok: u32) -> bool {
        match self {
            Self::Dense(e) => e.cfg.is_eos(tok),
            Self::Qwen4(e) => e.cfg.is_eos(tok),
        }
    }

    fn read_logits(&self) -> Result<Vec<f32>, String> {
        match self {
            Self::Dense(e) => e.read_logits(),
            Self::Qwen4(e) => e.read_logits(),
        }
    }
}

enum CudaStreamEvent {
    Delta { content: String, reasoning: String },
    Done(CudaGenOutput),
    Error(String),
}

fn emit_cuda_event(tx: &mpsc::UnboundedSender<CudaStreamEvent>, event: CudaStreamEvent) -> bool {
    match tx.send(event) {
        Ok(()) => true,
        Err(mpsc::error::SendError(CudaStreamEvent::Error(msg))) => {
            eprintln!("[sinter-cuda] Inference error (client already disconnected): {msg}");
            false
        }
        Err(_) => false,
    }
}

fn emit_cuda_sse(tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, ev: Event) -> bool {
    tx.send(Ok(ev)).is_ok()
}

fn deliver_cuda_reply<T>(tx: tokio::sync::oneshot::Sender<T>, val: T, label: &str) {
    if tx.send(val).is_err() {
        eprintln!("[sinter-cuda] Caller disconnected before receiving {label} reply");
    }
}

struct CudaGenJob {
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    enable_thinking: bool,
    has_tools: bool,
    tools: Option<Vec<Value>>,
    denied_targets: Vec<String>,
    sampling: SamplingParams,
    event_tx: mpsc::UnboundedSender<CudaStreamEvent>,
}

enum CudaWorkerCmd {
    Generate(CudaGenJob),
    Score(ScoreJob),
    Embed(EmbedJob),
}

struct CudaServerState {
    model_id: String,
    device: CudaDeviceSummary,
    is_qwen4: bool,
    main_is_dense: bool,
    max_seq: usize,
    max_batch: usize,
    dflash_enabled: bool,
    ranked_compaction: RankedCompactionConfig,
    judge_sidecar: Option<DenseSidecarClient>,
    embed_sidecar: Option<DenseSidecarClient>,
    tokenizer: Arc<QwenTokenizer>,
    chat_format: ChatFormat,
    default_thinking: bool,
    job_tx: std_mpsc::Sender<CudaWorkerCmd>,
}

const INTERLEAVE_CUDA_PREFILL_CHUNK: usize = 256;
const IDLE_CUDA_PREFILL_CHUNK: usize = 1024;

struct ActiveCudaSlot {
    slot_id: usize,
    prompt_len: usize,
    cached_tokens: usize,
    max_tokens: usize,
    pos: usize,
    next_tok: u32,
    pending_prompt_snapshot: bool,
    generated: usize,
    generated_ids: Vec<u32>,
    all_tokens: Vec<u32>,
    full_content: String,
    full_reasoning: String,
    splitter: StreamTextSplitter,
    sampler: Sampler,
    tool_guard: Option<ToolCallGuard>,
    drafter: RequestDrafter,
    prefetched_df: Option<(u32, usize, Vec<u32>, Vec<f32>)>,
    ttft_ms: f64,
    decode_t0: Instant,
    spec_drafted: usize,
    spec_accepted: usize,
    event_tx: mpsc::UnboundedSender<CudaStreamEvent>,
    cancelled: bool,
}

fn push_prefix_cache(cache: &mut VecDeque<CudaPrefixSnap>, snap: CudaPrefixSnap) {
    if cache.len() >= MAX_RAM_PREFIX_SLOTS {
        cache.pop_front();
    }
    cache.push_back(snap);
}

fn restore_best_slot(
    eng: &mut CudaEngine,
    dflash: &mut Option<Dflash2CudaState>,
    slot_id: usize,
    cache: &VecDeque<CudaPrefixSnap>,
    prompt_tokens: &[u32],
) -> Result<(usize, bool), String> {
    let prompt_len = prompt_tokens.len();
    match eng {
        CudaEngine::Dense(e) => {
            let mut best: Option<(usize, &CudaKvSnapshot)> = None;
            for item in cache.iter() {
                if let CudaPrefixSnap::Dense(snap) = item {
                    let lcp = common_prefix_len(&snap.tokens, prompt_tokens).min(prompt_len.saturating_sub(1));
                    if lcp >= 64 && best.map(|(b, _)| lcp > b).unwrap_or(true) {
                        best = Some((lcp, snap));
                    }
                }
            }
            if let Some((lcp, snap)) = best {
                e.restore_kv_prefix(snap, lcp)?;
                Ok((lcp, false))
            } else {
                Ok((0, false))
            }
        }
        CudaEngine::Qwen4(q4) => {
            let mut best: Option<(usize, &Qwen4CudaSnapshot, Option<&Dflash2CudaSnapshot>)> = None;
            for item in cache.iter() {
                if let CudaPrefixSnap::Qwen4(snap, df_snap) = item {
                    let n = snap.tokens.len();
                    if n >= 64 && n < prompt_len && prompt_tokens[..n] == snap.tokens[..] {
                        if best.map(|(b, _, _)| n > b).unwrap_or(true) {
                            best = Some((n, snap, df_snap.as_ref()));
                        }
                    }
                }
            }
            if let Some((n, snap, df_snap)) = best {
                q4.restore_slot(slot_id, snap)?;
                let mut df_ok = false;
                if slot_id == 0 {
                    if let (Some(df), Some(ds)) = (dflash.as_mut(), df_snap) {
                        df.restore(ds)?;
                        df_ok = true;
                    }
                }
                Ok((n, df_ok))
            } else {
                q4.reset_slot(slot_id)?;
                let mut df_ok = false;
                if slot_id == 0 {
                    if let Some(df) = dflash.as_mut() {
                        df.reset()?;
                        df_ok = true;
                    }
                }
                Ok((0, df_ok))
            }
        }
    }
}

struct PendingCudaPrefill {
    slot_id: usize,
    job: CudaGenJob,
    cached_len: usize,
    cur_pos: usize,
    prompt_len: usize,
    boundary_opt: Option<usize>,
    df_valid_slot0: bool,
    tool_guard: Option<ToolCallGuard>,
    req_t0: Instant,
}

enum CudaBeginPrefillOutcome {
    Active(ActiveCudaSlot),
    Prefilling(PendingCudaPrefill),
    Done,
}

fn cuda_prefill_step_bounds(
    cur_pos: usize,
    prompt_len: usize,
    boundary_opt: Option<usize>,
    chunk_limit: usize,
) -> (usize, bool, bool) {
    let bp = boundary_opt.filter(|&b| b > cur_pos && b < prompt_len);
    let limit = bp.unwrap_or(prompt_len);
    let next_end = (cur_pos + chunk_limit.max(1)).min(limit).min(prompt_len);
    let hit_boundary = bp.is_some_and(|b| next_end == b);
    let is_last = next_end == prompt_len;
    (next_end, hit_boundary, is_last)
}

#[allow(clippy::too_many_arguments)]
fn begin_cuda_job_into_slot(
    eng: &mut CudaEngine,
    dflash: &mut Option<Dflash2CudaState>,
    df_valid_slot0: &mut bool,
    prefix_cache: &mut VecDeque<CudaPrefixSnap>,
    tokenizer: &QwenTokenizer,
    slot_id: usize,
    job: CudaGenJob,
) -> CudaBeginPrefillOutcome {
    let req_t0 = Instant::now();
    let prompt_len = job.prompt_tokens.len();
    if job.event_tx.is_closed() {
        return CudaBeginPrefillOutcome::Done;
    }
    if prompt_len == 0 || prompt_len >= eng.max_seq() {
        emit_cuda_event(&job.event_tx, CudaStreamEvent::Error(format!(
            "Prompt length {} exceeds max_seq {}",
            prompt_len,
            eng.max_seq()
        )));
        return CudaBeginPrefillOutcome::Done;
    }

    let eos_ids = eng.eos_ids().to_vec();
    let tool_guard = job
        .tools
        .as_deref()
        .and_then(ToolCallGuard::from_tools)
        .map(|g| g.with_denied_targets(job.denied_targets.clone()));
    let (cached_len, df_restored_ok) =
        match restore_best_slot(eng, dflash, slot_id, prefix_cache, &job.prompt_tokens) {
            Ok(v) => v,
            Err(e) => {
                emit_cuda_event(&job.event_tx, CudaStreamEvent::Error(e));
                return CudaBeginPrefillOutcome::Done;
            }
        };

    let mut slot_df_valid = false;
    if slot_id == 0 {
        slot_df_valid = df_restored_ok && dflash.is_some();
        *df_valid_slot0 = slot_df_valid;
        if let Some(df) = dflash.as_mut() {
            if slot_df_valid {
                df.prepare_vocab(&job.prompt_tokens, &eos_ids);
            }
        }
    }

    let boundary_opt = match eng {
        CudaEngine::Qwen4(_) => tokenizer.token_to_id("<|im_end|>").and_then(|im_end| {
            job.prompt_tokens[..prompt_len.saturating_sub(1)]
                .iter()
                .rposition(|&t| t == im_end)
                .map(|last_end| last_end + 1)
                .filter(|&b| b > cached_len && b >= 64)
        }),
        CudaEngine::Dense(_) => None,
    };

    CudaBeginPrefillOutcome::Prefilling(PendingCudaPrefill {
        slot_id,
        job,
        cached_len,
        cur_pos: cached_len,
        prompt_len,
        boundary_opt,
        df_valid_slot0: slot_df_valid,
        tool_guard,
        req_t0,
    })
}

fn finish_cuda_prefill_slot(
    p: PendingCudaPrefill,
    first_argmax: u32,
    eng: &mut CudaEngine,
    tokenizer: &QwenTokenizer,
    eos_ids: &[u32],
) -> Option<ActiveCudaSlot> {
    let mut sampler = Sampler::new(p.job.sampling);
    let inside_tool = p.tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call());
    let next_tok = if sampler.is_greedy() && !inside_tool {
        first_argmax
    } else if !inside_tool && sampler.can_use_gpu_topk() {
        match eng {
            CudaEngine::Qwen4(q4) => {
                let (rep, pres, freq, pen_entries) = sampler.penalty_entries(&[], &[]);
                match q4.read_logits_topk256(&pen_entries, rep, pres, freq) {
                    Ok(cands) => sampler.sample_from_cands(cands, first_argmax),
                    Err(err) => {
                        emit_cuda_event(&p.job.event_tx, CudaStreamEvent::Error(err));
                        return None;
                    }
                }
            }
            CudaEngine::Dense(e) => match e.read_logits() {
                Ok(logits) => sampler.sample(&logits, first_argmax, &[]),
                Err(err) => {
                    emit_cuda_event(&p.job.event_tx, CudaStreamEvent::Error(err));
                    return None;
                }
            },
        }
    } else {
        match eng.read_logits() {
            Ok(logits) => {
                let mut tok = sampler.sample(&logits, first_argmax, &[]);
                if let Some(ref tg) = p.tool_guard {
                    if tg.is_inside_tool_call() {
                        tok = tg.constrain_token(tok, &logits, tokenizer, eos_ids);
                    }
                }
                tok
            }
            Err(err) => {
                emit_cuda_event(&p.job.event_tx, CudaStreamEvent::Error(err));
                return None;
            }
        }
    };

    let ttft_ms = p.req_t0.elapsed().as_secs_f64() * 1000.0;
    let decode_t0 = Instant::now();
    let drafter = RequestDrafter::new(&p.job.prompt_tokens);
    let all_tokens = p.job.prompt_tokens;
    Some(ActiveCudaSlot {
        slot_id: p.slot_id,
        prompt_len: p.prompt_len,
        cached_tokens: p.cached_len,
        max_tokens: p.job.max_tokens,
        pos: p.prompt_len,
        next_tok,
        pending_prompt_snapshot: p.prompt_len >= 128,
        generated: 0,
        generated_ids: Vec::with_capacity(p.job.max_tokens.min(1024)),
        all_tokens,
        full_content: String::new(),
        full_reasoning: String::new(),
        splitter: StreamTextSplitter::new_with_tools(p.job.enable_thinking, p.job.has_tools),
        sampler,
        tool_guard: p.tool_guard,
        drafter,
        prefetched_df: None,
        ttft_ms,
        decode_t0,
        spec_drafted: 0,
        spec_accepted: 0,
        event_tx: p.job.event_tx,
        cancelled: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn step_cuda_pending_prefill(
    mut p: PendingCudaPrefill,
    eng: &mut CudaEngine,
    dflash: &mut Option<Dflash2CudaState>,
    prefix_cache: &mut VecDeque<CudaPrefixSnap>,
    tokenizer: &QwenTokenizer,
    eos_ids: &[u32],
    chunk_limit: usize,
) -> CudaBeginPrefillOutcome {
    if p.job.event_tx.is_closed() {
        return CudaBeginPrefillOutcome::Done;
    }

    let (next_end, hit_boundary, is_last) =
        cuda_prefill_step_bounds(p.cur_pos, p.prompt_len, p.boundary_opt, chunk_limit);
    let slice = &p.job.prompt_tokens[p.cur_pos..next_end];
    let step_res = match eng {
        CudaEngine::Dense(e) => e.forward_tokens(slice, p.cur_pos, is_last),
        CudaEngine::Qwen4(q4) => {
            let use_df_taps = p.slot_id == 0 && p.df_valid_slot0 && dflash.is_some();
            if use_df_taps {
                q4.set_df_tap_layers(dflash.as_ref().map(|d| d.cfg.tap_layers_u32()));
                let df_ref = dflash.as_mut().unwrap();
                q4.forward_tokens_with_taps(slice, p.cur_pos, is_last, |ctx, taps, nr, p0| {
                    df_ref.commit_taps(ctx, taps, 0, nr, p0 as u32)
                })
            } else {
                q4.set_df_tap_layers(None);
                q4.forward_tokens_slot(p.slot_id, slice, p.cur_pos, is_last)
            }
        }
    };

    match step_res {
        Ok(argmax) => {
            p.cur_pos = next_end;
            if hit_boundary {
                p.boundary_opt = None;
                if let CudaEngine::Qwen4(q4) = eng {
                    if let Ok(snap) = q4.snapshot_slot(p.slot_id, &p.job.prompt_tokens[..next_end]) {
                        let df_snap = if p.slot_id == 0 && p.df_valid_slot0 {
                            dflash.as_ref().and_then(|d| d.snapshot().ok())
                        } else {
                            None
                        };
                        push_prefix_cache(prefix_cache, CudaPrefixSnap::Qwen4(snap, df_snap));
                    }
                }
            }
            if is_last {
                match finish_cuda_prefill_slot(p, argmax, eng, tokenizer, eos_ids) {
                    Some(slot) => CudaBeginPrefillOutcome::Active(slot),
                    None => CudaBeginPrefillOutcome::Done,
                }
            } else {
                CudaBeginPrefillOutcome::Prefilling(p)
            }
        }
        Err(err) => {
            emit_cuda_event(&p.job.event_tx, CudaStreamEvent::Error(err));
            CudaBeginPrefillOutcome::Done
        }
    }
}

fn emit_token_for_slot(
    slot: &mut ActiveCudaSlot,
    tok: u32,
    tokenizer: &QwenTokenizer,
    eos_ids: &[u32],
    max_seq: usize,
) -> Option<String> {
    if eos_ids.contains(&tok) {
        return Some("stop".to_string());
    }
    slot.generated += 1;
    slot.generated_ids.push(tok);
    slot.all_tokens.push(tok);
    slot.drafter.push_token(tok);
    let (rc, cc) = slot.splitter.push(tokenizer, tok);
    if !cc.is_empty() {
        if let Some(ref mut tg) = slot.tool_guard {
            tg.feed(&cc);
        }
        slot.full_content.push_str(&cc);
    }
    if !rc.is_empty() {
        slot.full_reasoning.push_str(&rc);
    }
    if !cc.is_empty() || !rc.is_empty() {
        if slot.event_tx.send(CudaStreamEvent::Delta { content: cc, reasoning: rc }).is_err() {
            slot.cancelled = true;
            return Some("stop".to_string());
        }
    }
    if slot.generated >= slot.max_tokens || slot.pos >= max_seq {
        return Some("length".to_string());
    }
    None
}

fn finish_slot(
    slot: &mut ActiveCudaSlot,
    finish_reason: String,
    eng: &mut CudaEngine,
    dflash: &Option<Dflash2CudaState>,
    df_valid_slot0: bool,
    prefix_cache: &mut VecDeque<CudaPrefixSnap>,
    session_ngrams: &mut SessionNgramBank,
) {
    let (rc_tail, cc_tail) = slot.splitter.flush();
    if !cc_tail.is_empty() {
        slot.full_content.push_str(&cc_tail);
    }
    if !rc_tail.is_empty() {
        slot.full_reasoning.push_str(&rc_tail);
    }
    if (!cc_tail.is_empty() || !rc_tail.is_empty()) && !slot.cancelled {
        emit_cuda_event(&slot.event_tx, CudaStreamEvent::Delta { content: cc_tail, reasoning: rc_tail });
    }
    if !slot.generated_ids.is_empty() {
        session_ngrams.push_slice(&slot.generated_ids);
    }
    if !slot.cancelled && slot.all_tokens.len() >= 128 && slot.all_tokens.len() < eng.max_seq() {
        match eng {
            CudaEngine::Dense(e) => {
                if let Ok(snap) = e.snapshot_kv(&slot.all_tokens) {
                    push_prefix_cache(prefix_cache, CudaPrefixSnap::Dense(snap));
                }
            }
            CudaEngine::Qwen4(q4) => {
                if let Ok(snap) = q4.snapshot_slot(slot.slot_id, &slot.all_tokens) {
                    let df_snap = if slot.slot_id == 0 && df_valid_slot0 {
                        dflash.as_ref().and_then(|d| d.snapshot().ok())
                    } else {
                        None
                    };
                    push_prefix_cache(prefix_cache, CudaPrefixSnap::Qwen4(snap, df_snap));
                }
            }
        }
    }
    if !slot.cancelled {
        let decode_secs = slot.decode_t0.elapsed().as_secs_f64();
        let decode_tok_s = CompletionTimings::compute_decode_tok_s(slot.generated, decode_secs);
        let timings = CompletionTimings::new(
            slot.ttft_ms,
            decode_tok_s,
            slot.spec_drafted,
            slot.spec_accepted,
        );
        emit_cuda_event(&slot.event_tx, CudaStreamEvent::Done(CudaGenOutput {
            content: std::mem::take(&mut slot.full_content),
            reasoning: std::mem::take(&mut slot.full_reasoning),
            finish_reason,
            prompt_tokens: slot.prompt_len,
            cached_tokens: slot.cached_tokens,
            completion_tokens: slot.generated,
            timings,
        }));
    }
}

fn execute_cuda_score_job(
    slot_id: usize,
    job: &ScoreJob,
    eng: &mut CudaEngine,
    df_valid_slot0: &mut bool,
    prefix_cache: &mut VecDeque<CudaPrefixSnap>,
    tokenizer: &QwenTokenizer,
) -> Result<(Vec<f32>, usize), String> {
    let yn = YesNoTokenIds::from_tokenizer(tokenizer)?;
    let prefix_len = job.shared_prefix.len();
    let max_seq = eng.max_seq();
    if prefix_len >= max_seq {
        return Err(format!(
            "Score query prefix length {prefix_len} exceeds max_seq {max_seq}"
        ));
    }
    for (idx, c) in job.candidates.iter().enumerate() {
        let tot = prefix_len + c.suffix_tokens.len();
        if tot >= max_seq || c.suffix_tokens.is_empty() {
            return Err(format!(
                "Score candidate {idx} length {tot} invalid for max_seq {max_seq}"
            ));
        }
    }

    let mut cached_tokens = 0usize;
    match eng {
        CudaEngine::Dense(de) => {
            if prefix_len > 0 {
                let _ = de.forward_tokens(&job.shared_prefix, 0, false)?;
            }
            let suffix_refs: Vec<&[u32]> = job
                .candidates
                .iter()
                .map(|c| c.suffix_tokens.as_slice())
                .collect();
            let scores = de.score_tree_candidates_loaded(
                prefix_len,
                &suffix_refs,
                &yn.yes_ids,
                &yn.no_ids,
            )?;
            let shared_saved = prefix_len * job.candidates.len().saturating_sub(1);
            Ok((scores, shared_saved))
        }
        CudaEngine::Qwen4(q4) => {
            q4.set_df_tap_layers(None);
            if slot_id == 0 {
                *df_valid_slot0 = false;
            }
            let prefix_snap = if prefix_len > 0 {
                let mut best: Option<(usize, Qwen4CudaSnapshot)> = None;
                for item in prefix_cache.iter() {
                    if let CudaPrefixSnap::Qwen4(snap, _) = item {
                        let n = snap.tokens.len();
                        if n <= prefix_len && n > best.as_ref().map(|(b, _)| *b).unwrap_or(0) && job.shared_prefix.starts_with(&snap.tokens) {
                            best = Some((n, snap.clone()));
                        }
                    }
                }
                if let Some((n, snap)) = best {
                    q4.restore_slot(slot_id, &snap)?;
                    cached_tokens = n;
                    if n == prefix_len {
                        Some(snap)
                    } else {
                        q4.forward_tokens_slot(slot_id, &job.shared_prefix[n..], n, false)?;
                        let full = q4.snapshot_slot(slot_id, &job.shared_prefix)?;
                        if prefix_len >= 64 {
                            push_prefix_cache(prefix_cache, CudaPrefixSnap::Qwen4(full.clone(), None));
                        }
                        Some(full)
                    }
                } else {
                    q4.reset_slot(slot_id)?;
                    q4.forward_tokens_slot(slot_id, &job.shared_prefix, 0, false)?;
                    let full = q4.snapshot_slot(slot_id, &job.shared_prefix)?;
                    if prefix_len >= 64 {
                        push_prefix_cache(prefix_cache, CudaPrefixSnap::Qwen4(full.clone(), None));
                    }
                    Some(full)
                }
            } else {
                None
            };

            let mut scores = Vec::with_capacity(job.candidates.len());
            for (idx, cand) in job.candidates.iter().enumerate() {
                if let Some(ref snap) = prefix_snap {
                    if idx > 0 || cached_tokens == prefix_len {
                        q4.restore_slot(slot_id, snap)?;
                    }
                    if idx > 0 {
                        cached_tokens += prefix_len;
                    }
                } else {
                    q4.reset_slot(slot_id)?;
                }
                q4.forward_tokens_slot(slot_id, &cand.suffix_tokens, prefix_len, true)?;
                let logits = q4.read_logits()?;
                scores.push(score_yes_no_logits(&logits, &yn.yes_ids, &yn.no_ids));
            }
            Ok((scores, cached_tokens))
        }
    }
}

fn run_cuda_gpu_worker(
    mut eng: CudaEngine,
    mut dflash: Option<Dflash2CudaState>,
    tokenizer: Arc<QwenTokenizer>,
    max_batch: usize,
    job_rx: std_mpsc::Receiver<CudaWorkerCmd>,
) {
    let mut prefix_cache: VecDeque<CudaPrefixSnap> = VecDeque::new();
    let mut session_ngrams = SessionNgramBank::new();
    let mut active: Vec<ActiveCudaSlot> = Vec::with_capacity(max_batch);
    let mut prefilling: VecDeque<PendingCudaPrefill> = VecDeque::with_capacity(max_batch);
    let mut pending_scores: VecDeque<ScoreJob> = VecDeque::new();
    let mut pending_embeds: VecDeque<EmbedJob> = VecDeque::new();
    let mut df_valid_slot0 = false;
    let mut df_ctrl = match &mut eng {
        CudaEngine::Qwen4(q4) => {
            let taps = dflash.as_ref().map(|d| d.cfg.tap_layers_u32());
            if let Err(e) = q4.warmup_spec_graphs(taps) {
                eprintln!("[sinter-cuda] warning: spec graph warmup skipped: {e}");
            }
            CudaDflashController::for_cuda_device(&q4.ctx.summary.name, q4.ctx.summary.sm_count)
        }
        CudaEngine::Dense(_) => CudaDflashController::new(),
    };
    let mut draft_buf: Vec<u32> = Vec::with_capacity(QWEN4_CUDA_MAX_SPEC_B);
    let mut df_confs_buf: Vec<f32> = Vec::with_capacity(QWEN4_CUDA_MAX_SPEC_B);
    let eos_ids = eng.eos_ids().to_vec();
    let max_seq = eng.max_seq();

    loop {
        // Run any queued `/v1/score` jobs whenever a slot is free.
        while !pending_scores.is_empty() && active.len() + prefilling.len() < max_batch {
            let free_slot = (0..max_batch)
                .rev()
                .find(|&s| {
                    !active.iter().any(|a| a.slot_id == s)
                        && !prefilling.iter().any(|p| p.slot_id == s)
                })
                .unwrap_or(0);
            let sjob = pending_scores.pop_front().unwrap();
            let res = execute_cuda_score_job(
                free_slot,
                &sjob,
                &mut eng,
                &mut df_valid_slot0,
                &mut prefix_cache,
                &tokenizer,
            );
            deliver_cuda_reply(sjob.reply_tx, res, "score");
        }

        // Run any queued `/v1/embeddings` jobs when idle on Dense models.
        while !pending_embeds.is_empty() && active.is_empty() && prefilling.is_empty() {
            let ejob = pending_embeds.pop_front().unwrap();
            let res = match &mut eng {
                CudaEngine::Dense(de) => de.embed_tokens_batch(&ejob.inputs),
                CudaEngine::Qwen4(_) => Err(
                    "Embeddings require a Dense model or `--embed-model <repo>` sidecar".to_string(),
                ),
            };
            deliver_cuda_reply(ejob.reply_tx, res, "embed");
        }

        // 1. If completely idle, block until at least one job arrives.
        if active.is_empty()
            && prefilling.is_empty()
            && pending_scores.is_empty()
            && pending_embeds.is_empty()
        {
            let Ok(cmd) = job_rx.recv() else { break };
            match cmd {
                CudaWorkerCmd::Score(sjob) => {
                    pending_scores.push_back(sjob);
                    continue;
                }
                CudaWorkerCmd::Embed(ejob) => {
                    pending_embeds.push_back(ejob);
                    continue;
                }
                CudaWorkerCmd::Generate(job) => match begin_cuda_job_into_slot(
                    &mut eng,
                    &mut dflash,
                    &mut df_valid_slot0,
                    &mut prefix_cache,
                    &tokenizer,
                    0,
                    job,
                ) {
                    CudaBeginPrefillOutcome::Active(slot) => {
                        df_ctrl.reset_for_request();
                        active.push(slot);
                    }
                    CudaBeginPrefillOutcome::Prefilling(p) => {
                        df_ctrl.reset_for_request();
                        prefilling.push_back(p);
                    }
                    CudaBeginPrefillOutcome::Done => {}
                },
            }
        }

        // 2. Admit additional waiting jobs up to `max_batch` (continuous batching!)
        while active.len() + prefilling.len() < max_batch {
            match job_rx.try_recv() {
                Ok(CudaWorkerCmd::Score(sjob)) => {
                    pending_scores.push_back(sjob);
                }
                Ok(CudaWorkerCmd::Embed(ejob)) => {
                    pending_embeds.push_back(ejob);
                }
                Ok(CudaWorkerCmd::Generate(job)) => {
                    let free_slot = (0..max_batch)
                        .find(|&s| {
                            !active.iter().any(|a| a.slot_id == s)
                                && !prefilling.iter().any(|p| p.slot_id == s)
                        })
                        .unwrap_or(0);
                    match begin_cuda_job_into_slot(
                        &mut eng,
                        &mut dflash,
                        &mut df_valid_slot0,
                        &mut prefix_cache,
                        &tokenizer,
                        free_slot,
                        job,
                    ) {
                        CudaBeginPrefillOutcome::Active(slot) => {
                            if free_slot == 0 {
                                df_ctrl.reset_for_request();
                            }
                            active.push(slot);
                        }
                        CudaBeginPrefillOutcome::Prefilling(p) => {
                            if free_slot == 0 {
                                df_ctrl.reset_for_request();
                            }
                            prefilling.push_back(p);
                        }
                        CudaBeginPrefillOutcome::Done => {}
                    }
                }
                Err(std_mpsc::TryRecvError::Empty) => break,
                Err(std_mpsc::TryRecvError::Disconnected) => {
                    if active.is_empty() && prefilling.is_empty() {
                        return;
                    }
                    break;
                }
            }
        }

        prefilling.retain(|p| !p.job.event_tx.is_closed());
        if active.is_empty() && prefilling.is_empty() {
            continue;
        }

        // 3. Check immediate EOS/completion on newly admitted slots before stepping
        let mut i = 0;
        while i < active.len() {
            if active[i].event_tx.is_closed() {
                active[i].cancelled = true;
                active.swap_remove(i);
                continue;
            }
            if active[i].generated == 0 && eos_ids.contains(&active[i].next_tok) {
                let mut done = active.swap_remove(i);
                finish_slot(&mut done, "stop".into(), &mut eng, &dflash, df_valid_slot0, &mut prefix_cache, &mut session_ngrams);
                continue;
            }
            i += 1;
        }
        if active.is_empty() && prefilling.is_empty() {
            continue;
        }

        // 4. Execute ONE GPU decode step when active streams exist, then interleave ONE prefill chunk.
        if !active.is_empty() {
        match &mut eng {
            CudaEngine::Dense(de) => {
                let slot = &mut active[0];
                let tok = slot.next_tok;
                if let Some(reason) = emit_token_for_slot(slot, tok, &tokenizer, &eos_ids, max_seq) {
                    let mut done = active.remove(0);
                    finish_slot(&mut done, reason, &mut eng, &dflash, false, &mut prefix_cache, &mut session_ngrams);
                    continue;
                }
                if slot.pending_prompt_snapshot {
                    slot.pending_prompt_snapshot = false;
                    if let Ok(snap) = de.snapshot_kv(&slot.all_tokens[..slot.prompt_len]) {
                        push_prefix_cache(&mut prefix_cache, CudaPrefixSnap::Dense(snap));
                    }
                }
                match de.forward_tokens(&[tok], slot.pos, true) {
                    Ok(argmax) => {
                        slot.pos += 1;
                        let need_guard = slot.tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call());
                        slot.next_tok = if slot.sampler.is_greedy() && !need_guard {
                            argmax
                        } else {
                            match de.read_logits() {
                                Ok(logits) => {
                                    let mut nt = slot.sampler.sample(&logits, argmax, &slot.generated_ids);
                                    if let Some(ref tg) = slot.tool_guard {
                                        if tg.is_inside_tool_call() {
                                            nt = tg.constrain_token(nt, &logits, &tokenizer, &eos_ids);
                                        }
                                    }
                                    nt
                                }
                                Err(e) => {
                                    let done = active.remove(0);
                                    emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                                    continue;
                                }
                            }
                        };
                    }
                    Err(e) => {
                        let done = active.remove(0);
                        emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                    }
                }
            }

            CudaEngine::Qwen4(q4) if active.len() == 1 && active[0].slot_id == 0 => {
                let slot = &mut active[0];
                let cur_tok = slot.next_tok;

                // Emit current token first so TTFT is immediate and `drafter` has `cur_tok` in its tail!
                if let Some(reason) = emit_token_for_slot(slot, cur_tok, &tokenizer, &eos_ids, max_seq) {
                    let mut done = active.remove(0);
                    finish_slot(&mut done, reason, &mut eng, &dflash, df_valid_slot0, &mut prefix_cache, &mut session_ngrams);
                    continue;
                }
                if slot.pending_prompt_snapshot {
                    slot.pending_prompt_snapshot = false;
                    if let Ok(snap) = q4.snapshot_slot(slot.slot_id, &slot.all_tokens[..slot.prompt_len]) {
                        let df_snap = if df_valid_slot0 {
                            dflash.as_ref().and_then(|d| d.snapshot().ok())
                        } else {
                            None
                        };
                        push_prefix_cache(&mut prefix_cache, CudaPrefixSnap::Qwen4(snap, df_snap));
                    }
                }

                let rem_tokens = slot.max_tokens.saturating_sub(slot.generated);
                let rem_seq = max_seq.saturating_sub(slot.pos + 1);
                let max_draft = (QWEN4_CUDA_MAX_SPEC_B - 1).min(rem_tokens.saturating_sub(1)).min(rem_seq);
                let need_guard = slot.tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call());

                let mut used_ngram = false;
                let mut used_dflash = false;
                let mut step_draft_ms = 0.0f64;
                draft_buf.clear();
                df_confs_buf.clear();
                if max_draft > 0 && !need_guard {
                    let use_df = dflash.is_some() && df_valid_slot0;
                    let n_ng = slot.drafter.propose(&session_ngrams, max_draft, use_df, &eos_ids, &mut draft_buf);
                    if n_ng > 0 {
                        slot.prefetched_df = None;
                        used_ngram = true;
                    } else if use_df {
                        let df_res = if let Some((_ptok, _ppos, df_toks, confs)) = slot
                            .prefetched_df
                            .take()
                            .filter(|&(ptok, ppos, _, _)| ptok == cur_tok && ppos == slot.pos)
                        {
                            Ok((df_toks, confs))
                        } else if df_ctrl.should_draft() {
                            dflash.as_mut().unwrap().draft_with_conf(&q4.ctx, cur_tok, slot.pos as u32, None)
                        } else {
                            Ok((Vec::new(), Vec::new()))
                        };
                        if let Ok((df_toks, confs)) = df_res {
                            if !df_toks.is_empty() {
                                used_dflash = true;
                                step_draft_ms = dflash.as_ref().map(|d| d.last_draft_ms).unwrap_or(0.0);
                                let mut eff_k = 0usize;
                                while eff_k < max_draft.min(df_toks.len()) && !eos_ids.contains(&df_toks[eff_k]) {
                                    eff_k += 1;
                                }
                                let k_use = df_ctrl.choose_k(&confs[..eff_k], eff_k);
                                if k_use > 0 {
                                    draft_buf.extend_from_slice(&df_toks[..k_use]);
                                    df_confs_buf.extend_from_slice(&confs[..k_use]);
                                }
                            }
                        }
                    }
                }

                if !draft_buf.is_empty() {
                    let k_use = draft_buf.len();
                    let mut cand = Vec::with_capacity(1 + k_use);
                    cand.push(cur_tok);
                    cand.extend_from_slice(&draft_buf);
                    let use_df = dflash.is_some() && df_valid_slot0;
                    q4.set_df_tap_layers(if use_df { dflash.as_ref().map(|d| d.cfg.tap_layers_u32()) } else { None });

                    let t_ver = Instant::now();
                    let argmaxes = match q4.verify_spec_linear(&cand, slot.pos) {
                        Ok(v) => v,
                        Err(e) => {
                            let done = active.remove(0);
                            emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                            continue;
                        }
                    };
                    let step_verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;

                    // Lossless verification across draft_buf[0..draft_buf.len()]
                    let mut accepted_extra: Vec<u32> = Vec::with_capacity(draft_buf.len());
                    let mut next_after: Option<u32> = None;
                    let mut read_err: Option<String> = None;
                    let is_greedy = slot.sampler.is_greedy();
                    let use_gpu_topk = !is_greedy && slot.sampler.can_use_gpu_topk();
                    let mut gpu_cands = if use_gpu_topk {
                        let (rep, pres, freq, pen_entries) =
                            slot.sampler.penalty_entries(&slot.generated_ids, &[]);
                        match q4.read_batch_logits_topk256(
                            1 + k_use,
                            &pen_entries,
                            rep,
                            pres,
                            freq,
                            &draft_buf,
                        ) {
                            Ok(c) => Some(c),
                            Err(e) => {
                                let done = active.remove(0);
                                emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                                continue;
                            }
                        }
                    } else {
                        None
                    };

                    for (di, &dtok) in draft_buf.iter().enumerate() {
                        if is_greedy {
                            if argmaxes[di] == dtok {
                                accepted_extra.push(dtok);
                            } else {
                                next_after = Some(argmaxes[di]);
                                break;
                            }
                        } else if let Some(ref mut cands) = gpu_cands {
                            let row_cands = std::mem::take(&mut cands[di]);
                            match slot.sampler.verify_from_cands(dtok, row_cands, argmaxes[di]) {
                                Ok(()) => accepted_extra.push(dtok),
                                Err(corr) => {
                                    next_after = Some(corr);
                                    break;
                                }
                            }
                        } else {
                            let logits = match q4.read_batch_logits_row(di) {
                                Ok(l) => l,
                                Err(e) => {
                                    read_err = Some(e);
                                    break;
                                }
                            };
                            match slot.sampler.verify_draft_token_with_extra(
                                dtok,
                                &logits,
                                argmaxes[di],
                                &slot.generated_ids,
                                &accepted_extra,
                            ) {
                                Ok(()) => accepted_extra.push(dtok),
                                Err(corr) => {
                                    next_after = Some(corr);
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(e) = read_err {
                        let done = active.remove(0);
                        emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                        continue;
                    }

                    let n_acc_draft = accepted_extra.len();
                    slot.spec_drafted += k_use;
                    slot.spec_accepted += n_acc_draft;
                    if used_ngram {
                        slot.drafter.record_outcome(draft_buf.len(), n_acc_draft);
                    }
                    let bonus_row = n_acc_draft; // row index in `cand` that predicts token AFTER `cand[n_acc_draft]`
                    let final_next = if let Some(corr) = next_after {
                        corr
                    } else if is_greedy {
                        argmaxes[bonus_row]
                    } else if let Some(ref mut cands) = gpu_cands {
                        let row_cands = std::mem::take(&mut cands[bonus_row]);
                        slot.sampler.sample_from_cands(row_cands, argmaxes[bonus_row])
                    } else {
                        match q4.read_batch_logits_row(bonus_row) {
                            Ok(logits) => slot.sampler.sample_with_extra(
                                &logits,
                                argmaxes[bonus_row],
                                &slot.generated_ids,
                                &accepted_extra,
                            ),
                            Err(e) => {
                                let done = active.remove(0);
                                emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                                continue;
                            }
                        }
                    };

                    // Fused single-sync speculative round:
                    //   1) enqueue `commit_spec_linear_async` + `df.commit_taps_async` onto CUDA stream
                    //   2) emit accepted tokens on CPU while GPU executes commits
                    //   3) enqueue next round's `df.draft_with_conf` on the SAME stream -> 1 sync total!
                    let t_com = Instant::now();
                    let n_commit = 1 + n_acc_draft;
                    let old_pos = slot.pos;
                    if let Err(e) = q4.commit_spec_linear_async(&cand[..n_commit], old_pos) {
                        let done = active.remove(0);
                        emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                        continue;
                    }
                    if use_df {
                        let df = dflash.as_mut().unwrap();
                        if let Err(e) = df.commit_taps_async(&q4.ctx, q4.df_taps_buf(), 0, n_commit, old_pos as u32) {
                            let done = active.remove(0);
                            emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                            continue;
                        }
                        df.observe_tokens(&cand[..n_commit]);
                    }
                    slot.pos += n_commit;

                    // Emit all accepted draft tokens on CPU concurrently while GPU commits!
                    let mut finished_reason: Option<String> = None;
                    for &atok in &accepted_extra {
                        if let Some(reason) = emit_token_for_slot(slot, atok, &tokenizer, &eos_ids, max_seq) {
                            finished_reason = Some(reason);
                            break;
                        }
                    }
                    if let Some(reason) = finished_reason {
                        let _ = q4.ctx.synchronize();
                        let mut done = active.remove(0);
                        finish_slot(&mut done, reason, &mut eng, &dflash, df_valid_slot0, &mut prefix_cache, &mut session_ngrams);
                        continue;
                    }
                    slot.next_tok = final_next;

                    let next_needs_guard = slot.tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call());
                    let next_can_draft = use_df
                        && !next_needs_guard
                        && !eos_ids.contains(&final_next)
                        && slot.generated + 1 < slot.max_tokens
                        && slot.pos + 1 < max_seq;
                    if used_dflash {
                        df_ctrl.observe_verify(k_use, n_acc_draft, &df_confs_buf, step_draft_ms, step_verify_ms, 0.0);
                    } else if used_ngram {
                        df_ctrl.observe_lookup_verify(k_use, n_acc_draft, step_verify_ms, 0.0);
                    }

                    if next_can_draft && df_ctrl.should_draft() {
                        let df = dflash.as_mut().unwrap();
                        if let Ok((df_toks, confs)) = df.draft_with_conf(&q4.ctx, final_next, slot.pos as u32, None) {
                            slot.prefetched_df = Some((final_next, slot.pos, df_toks, confs));
                        }
                    } else if let Err(e) = q4.ctx.synchronize() {
                        let done = active.remove(0);
                        emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                        continue;
                    }
                    let _ = t_com.elapsed();
                } else {
                    // Fast B=1 persistent cooperative megakernel!
                    let use_df = dflash.is_some() && df_valid_slot0;
                    q4.set_df_tap_layers(if use_df { dflash.as_ref().map(|d| d.cfg.tap_layers_u32()) } else { None });
                    let t_b1 = Instant::now();
                    match q4.forward_token(cur_tok, slot.pos, true) {
                        Ok(argmax) => {
                            let step_b1_ms = t_b1.elapsed().as_secs_f64() * 1000.0;
                            let old_pos = slot.pos;
                            if use_df {
                                let df = dflash.as_mut().unwrap();
                                if let Err(e) = df.commit_taps_async(&q4.ctx, q4.df_taps_buf(), 0, 1, old_pos as u32) {
                                    let done = active.remove(0);
                                    emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                                    continue;
                                }
                                df.observe_tokens(&[cur_tok]);
                            }
                            slot.pos += 1;
                            let need_g = slot.tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call());
                            slot.next_tok = if slot.sampler.is_greedy() && !need_g {
                                argmax
                            } else if !need_g && slot.sampler.can_use_gpu_topk() {
                                let (rep, pres, freq, pen_entries) =
                                    slot.sampler.penalty_entries(&slot.generated_ids, &[]);
                                match q4.read_logits_topk256(&pen_entries, rep, pres, freq) {
                                    Ok(cands) => slot.sampler.sample_from_cands(cands, argmax),
                                    Err(e) => {
                                        let done = active.remove(0);
                                        emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                                        continue;
                                    }
                                }
                            } else {
                                match q4.read_logits() {
                                    Ok(logits) => {
                                        let mut nt = slot.sampler.sample(&logits, argmax, &slot.generated_ids);
                                        if let Some(ref tg) = slot.tool_guard {
                                            if tg.is_inside_tool_call() {
                                                nt = tg.constrain_token(nt, &logits, &tokenizer, &eos_ids);
                                            }
                                        }
                                        nt
                                    }
                                    Err(e) => {
                                        let done = active.remove(0);
                                        emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                                        continue;
                                    }
                                }
                            };
                            if use_df {
                                df_ctrl.observe_b1(step_b1_ms, step_draft_ms, used_dflash);
                                let nt = slot.next_tok;
                                if !need_g
                                    && !eos_ids.contains(&nt)
                                    && slot.generated + 1 < slot.max_tokens
                                    && slot.pos + 1 < max_seq
                                    && df_ctrl.should_draft()
                                {
                                    let df = dflash.as_mut().unwrap();
                                    if let Ok((df_toks, confs)) = df.draft_with_conf(&q4.ctx, nt, slot.pos as u32, None) {
                                        slot.prefetched_df = Some((nt, slot.pos, df_toks, confs));
                                    }
                                } else if let Err(e) = q4.ctx.synchronize() {
                                    let done = active.remove(0);
                                    emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                                    continue;
                                }
                            }
                        }
                        Err(e) => {
                            let done = active.remove(0);
                            emit_cuda_event(&done.event_tx, CudaStreamEvent::Error(e));
                        }
                    }
                }
            }

            CudaEngine::Qwen4(q4) => {
                // Multi-Slot Single-Pass Batched Decode across 1..=4 concurrent streams!
                // First emit current token for every active slot; finish any that hit EOS / max_tokens.
                let mut step_indices: Vec<usize> = Vec::with_capacity(active.len());
                let mut step_pairs: Vec<(usize, u32)> = Vec::with_capacity(active.len());
                let mut finished_indices: Vec<(usize, String)> = Vec::new();

                for (idx, slot) in active.iter_mut().enumerate() {
                    let tok = slot.next_tok;
                    if let Some(reason) = emit_token_for_slot(slot, tok, &tokenizer, &eos_ids, max_seq) {
                        finished_indices.push((idx, reason));
                    } else {
                        if slot.slot_id == 0 {
                            df_valid_slot0 = false;
                        }
                        step_indices.push(idx);
                        step_pairs.push((slot.slot_id, tok));
                    }
                }

                for &idx in &step_indices {
                    let slot = &mut active[idx];
                    if slot.pending_prompt_snapshot {
                        slot.pending_prompt_snapshot = false;
                        if let Ok(snap) = q4.snapshot_slot(slot.slot_id, &slot.all_tokens[..slot.prompt_len]) {
                            let df_snap = if slot.slot_id == 0 && df_valid_slot0 {
                                dflash.as_ref().and_then(|d| d.snapshot().ok())
                            } else {
                                None
                            };
                            push_prefix_cache(&mut prefix_cache, CudaPrefixSnap::Qwen4(snap, df_snap));
                        }
                    }
                }

                if !step_pairs.is_empty() {
                    match q4.step_decode_multi_slot(&step_pairs) {
                        Ok(argmaxes) => {
                            for (bi, &idx) in step_indices.iter().enumerate() {
                                let slot = &mut active[idx];
                                slot.pos += 1;
                                let argmax = argmaxes[bi];
                                let need_g = slot.tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call());
                                slot.next_tok = if slot.sampler.is_greedy() && !need_g {
                                    argmax
                                } else if !need_g && slot.sampler.can_use_gpu_topk() {
                                    let (rep, pres, freq, pen_entries) =
                                        slot.sampler.penalty_entries(&slot.generated_ids, &[]);
                                    match q4.read_batch_logits_row_topk256(bi, &pen_entries, rep, pres, freq) {
                                        Ok(cands) => slot.sampler.sample_from_cands(cands, argmax),
                                        Err(e) => {
                                            emit_cuda_event(&slot.event_tx, CudaStreamEvent::Error(e));
                                            slot.cancelled = true;
                                            finished_indices.push((idx, "stop".into()));
                                            0
                                        }
                                    }
                                } else {
                                    match q4.read_batch_logits_row(bi) {
                                        Ok(logits) => {
                                            let mut nt = slot.sampler.sample(&logits, argmax, &slot.generated_ids);
                                            if let Some(ref tg) = slot.tool_guard {
                                                if tg.is_inside_tool_call() {
                                                    nt = tg.constrain_token(nt, &logits, &tokenizer, &eos_ids);
                                                }
                                            }
                                            nt
                                        }
                                        Err(e) => {
                                            emit_cuda_event(&slot.event_tx, CudaStreamEvent::Error(e));
                                            slot.cancelled = true;
                                            finished_indices.push((idx, "stop".into()));
                                            0
                                        }
                                    }
                                };
                            }
                        }
                        Err(e) => {
                            for slot in active.drain(..) {
                                emit_cuda_event(&slot.event_tx, CudaStreamEvent::Error(e.clone()));
                            }
                            continue;
                        }
                    }
                }

                if !finished_indices.is_empty() {
                    finished_indices.sort_by(|a, b| b.0.cmp(&a.0));
                    finished_indices.dedup_by_key(|x| x.0);
                    for (idx, reason) in finished_indices {
                        let mut done = active.swap_remove(idx);
                        finish_slot(&mut done, reason, &mut eng, &dflash, df_valid_slot0, &mut prefix_cache, &mut session_ngrams);
                    }
                }
            }
        }
        } // end if !active.is_empty()

        // 5. Interleave ONE chunk of prefill progress per tick (256 tokens while decoding, 1024 when idle).
        if let Some(p) = prefilling.pop_front() {
            let chunk_limit = if active.is_empty() {
                IDLE_CUDA_PREFILL_CHUNK
            } else {
                INTERLEAVE_CUDA_PREFILL_CHUNK
            };
            match step_cuda_pending_prefill(
                p,
                &mut eng,
                &mut dflash,
                &mut prefix_cache,
                &tokenizer,
                &eos_ids,
                chunk_limit,
            ) {
                CudaBeginPrefillOutcome::Active(slot) => active.push(slot),
                CudaBeginPrefillOutcome::Prefilling(p) => prefilling.push_back(p),
                CudaBeginPrefillOutcome::Done => {}
            }
        }
    }
}

// ============================================================================
// Request / Response Types & HTTP Handlers
// ============================================================================
#[derive(Debug, Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMsg {
    role: String,
    content: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMsg>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    thinking: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAiResponsesReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    input: Value,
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
    stream: Option<bool>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn next_req_uid(prefix: &str) -> String {
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{seq}", unix_secs())
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn resolve_enable_thinking(reasoning_effort: Option<&str>, kw: Option<&Value>, default_thinking: bool) -> bool {
    if let Some(eff) = reasoning_effort {
        let low = eff.trim().to_ascii_lowercase();
        if low == "none" || low == "off" || low == "disabled" || low == "minimal" {
            return false;
        }
        if low == "low" || low == "medium" || low == "high" || low == "xhigh" || low == "max" {
            return true;
        }
    }
    if let Some(kw) = kw {
        if let Some(b) = kw.get("enable_thinking").and_then(|v| v.as_bool()) {
            return b;
        }
    }
    default_thinking
}

fn anthropic_enable_thinking(thinking: Option<&Value>, default_val: bool) -> bool {
    match thinking.and_then(|v| v.get("type")).and_then(|t| t.as_str()) {
        Some("enabled") | Some("adaptive") => true,
        Some("disabled") => false,
        _ => default_val,
    }
}

fn extract_anthropic_text_blocks(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for b in arr {
                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() { out.push('\n'); }
                    out.push_str(t);
                } else if let Some(s) = b.as_str() {
                    if !out.is_empty() { out.push('\n'); }
                    out.push_str(s);
                }
            }
            out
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

fn convert_anthropic_messages(system: Option<&Value>, messages: &[AnthropicMsg]) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(sys) = system {
        let s = extract_anthropic_text_blocks(sys);
        if !s.is_empty() {
            out.push(ChatMessage {
                role: "system".into(),
                content: Some(Value::String(s)),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            });
        }
    }
    for m in messages {
        match m.role.as_str() {
            "assistant" => match &m.content {
                Value::String(s) => out.push(ChatMessage {
                    role: "assistant".into(),
                    content: Some(Value::String(s.clone())),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: None,
                }),
                Value::Array(blocks) => {
                    let mut text = String::new();
                    let mut reasoning = String::new();
                    let mut tcs = Vec::new();
                    for b in blocks {
                        match b.get("type").and_then(|v| v.as_str()) {
                            Some("thinking") => {
                                if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                                    reasoning.push_str(t);
                                }
                            }
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    text.push_str(t);
                                }
                            }
                            Some("tool_use") => {
                                let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("call_0");
                                let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                let args_str = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                                tcs.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": { "name": name, "arguments": args_str }
                                }));
                            }
                            _ => {}
                        }
                    }
                    out.push(ChatMessage {
                        role: "assistant".into(),
                        content: if text.is_empty() { None } else { Some(Value::String(text)) },
                        reasoning_content: if reasoning.is_empty() { None } else { Some(reasoning) },
                        tool_calls: if tcs.is_empty() { None } else { Some(tcs) },
                        cache_control: None,
                    });
                }
                _ => {}
            },
            "user" => match &m.content {
                Value::String(s) => out.push(ChatMessage {
                    role: "user".into(),
                    content: Some(Value::String(s.clone())),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: None,
                }),
                Value::Array(blocks) => {
                    let mut user_text = String::new();
                    for b in blocks {
                        match b.get("type").and_then(|v| v.as_str()) {
                            Some("tool_result") => {
                                if !user_text.is_empty() {
                                    out.push(ChatMessage {
                                        role: "user".into(),
                                        content: Some(Value::String(std::mem::take(&mut user_text))),
                                        reasoning_content: None,
                                        tool_calls: None,
                                        cache_control: None,
                                    });
                                }
                                let res_text = b.get("content").map(extract_anthropic_text_blocks).unwrap_or_default();
                                out.push(ChatMessage {
                                    role: "tool".into(),
                                    content: Some(Value::String(res_text)),
                                    reasoning_content: None,
                                    tool_calls: None,
                                    cache_control: None,
                                });
                            }
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    if !user_text.is_empty() { user_text.push('\n'); }
                                    user_text.push_str(t);
                                }
                            }
                            _ => {}
                        }
                    }
                    if !user_text.is_empty() {
                        out.push(ChatMessage {
                            role: "user".into(),
                            content: Some(Value::String(user_text)),
                            reasoning_content: None,
                            tool_calls: None,
                            cache_control: None,
                        });
                    }
                }
                _ => {}
            },
            other => {
                let text = extract_anthropic_text_blocks(&m.content);
                out.push(ChatMessage {
                    role: other.into(),
                    content: Some(Value::String(text)),
                    reasoning_content: None,
                    tool_calls: None,
                    cache_control: None,
                });
            }
        }
    }
    out
}

fn convert_responses_tools(tools: Option<&[Value]>) -> Option<Vec<Value>> {
    let tools = tools?;
    let mut out = Vec::new();
    for t in tools {
        if t.get("function").is_some() {
            out.push(t.clone());
        } else if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
            let desc = t.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let params = t
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            out.push(json!({
                "type": "function",
                "function": { "name": name, "description": desc, "parameters": params }
            }));
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn convert_responses_input(instructions: Option<&str>, input: &Value) -> Result<Vec<ChatMessage>, String> {
    let mut msgs = Vec::new();
    if let Some(inst) = instructions {
        if !inst.trim().is_empty() {
            msgs.push(ChatMessage {
                role: "system".into(),
                content: Some(Value::String(inst.to_string())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            });
        }
    }
    let push_item = |item: &Value, msgs: &mut Vec<ChatMessage>| {
        if let Some(s) = item.as_str() {
            msgs.push(ChatMessage {
                role: "user".into(),
                content: Some(Value::String(s.to_string())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            });
            return;
        }
        let item_type = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if item_type == "function_call" {
            let call_id = item.get("call_id").or_else(|| item.get("id")).and_then(|v| v.as_str()).unwrap_or("call_0");
            let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = item.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: None,
                reasoning_content: None,
                tool_calls: Some(vec![json!({
                    "id": call_id,
                    "type": "function",
                    "function": { "name": name, "arguments": args }
                })]),
                cache_control: None,
            });
            return;
        }
        if item_type == "function_call_output" {
            let out_s = item.get("output").map(|v| match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            }).unwrap_or_default();
            msgs.push(ChatMessage {
                role: "tool".into(),
                content: Some(Value::String(out_s)),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            });
            return;
        }
        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let role_norm = if role == "developer" { "system" } else { role };
        let text = item.get("content").map(extract_anthropic_text_blocks).unwrap_or_default();
        msgs.push(ChatMessage {
            role: role_norm.to_string(),
            content: Some(Value::String(text)),
            reasoning_content: None,
            tool_calls: None,
            cache_control: None,
        });
    };
    match input {
        Value::String(s) => push_item(&Value::String(s.clone()), &mut msgs),
        Value::Array(arr) => {
            for it in arr {
                push_item(it, &mut msgs);
            }
        }
        Value::Object(_) => push_item(input, &mut msgs),
        other => push_item(&Value::String(other.to_string()), &mut msgs),
    }
    if msgs.is_empty() {
        return Err("Responses request `input` cannot be empty.".into());
    }
    Ok(msgs)
}

async fn handle_health(State(st): State<Arc<CudaServerState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "backend": "cuda",
        "version": env!("CARGO_PKG_VERSION"),
        "max_batch": st.max_batch,
        "dflash2": st.dflash_enabled,
    }))
}

async fn handle_models(State(st): State<Arc<CudaServerState>>) -> Json<Value> {
    let dev = &st.device;
    let effort_caps = crate::config::model_effort_capabilities_binary(st.default_thinking);
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "sinter",
            "sinter": {
                "version": env!("CARGO_PKG_VERSION"),
                "metal_backend": "cuda",
                "loaded": true,
                "max_batch": st.max_batch,
                "dflash2": st.dflash_enabled,
                "supports_thinking_budget": effort_caps.supports_thinking_budget,
                "supports_reasoning_effort": effort_caps.supports_reasoning_effort,
                "supported_efforts": effort_caps.supported_efforts,
                "default_effort": effort_caps.default_effort,
                "supports_score": true,
                "supports_compact": true,
                "device": {
                    "name": dev.name,
                    "compute_cap": format!("sm_{}{}", dev.compute_major, dev.compute_minor),
                    "sm_count": dev.sm_count,
                    "total_vram_mb": dev.total_vram_mb,
                    "kv_mode": "fp16",
                    "cooperative_launch": dev.supports_cooperative_launch,
                }
            }
        }]
    }))
}

fn submit_cuda_job(
    st: &CudaServerState,
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    enable_thinking: bool,
    tools: Option<Vec<Value>>,
    denied_targets: Vec<String>,
    sampling: SamplingParams,
) -> Result<mpsc::UnboundedReceiver<CudaStreamEvent>, String> {
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let has_tools = tools.as_ref().is_some_and(|t| !t.is_empty());
    st.job_tx
        .send(CudaWorkerCmd::Generate(CudaGenJob {
            prompt_tokens,
            max_tokens,
            enable_thinking,
            has_tools,
            tools,
            denied_targets,
            sampling,
            event_tx,
        }))
        .map_err(|_| "CUDA GPU worker thread is no longer running".to_string())?;
    Ok(event_rx)
}

async fn maybe_compact_cuda_messages(
    st: &CudaServerState,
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
                        .map_err(|_| "Embed sidecar stopped".to_string())
                },
            )
        }),
        None,
        |sjob| {
            st.job_tx
                .send(CudaWorkerCmd::Score(sjob))
                .map_err(|_| "CUDA GPU worker stopped".to_string())
        },
    )
    .await
}

async fn handle_cuda_score(
    State(st): State<Arc<CudaServerState>>,
    Json(req): Json<ScoreHttpRequest>,
) -> Response {
    let explicit_main = req
        .model
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case(&st.model_id));
    let (status, body) = if let (Some(sidecar), false) = (&st.judge_sidecar, explicit_main) {
        execute_score_with_sidecar(sidecar, req).await
    } else {
        execute_score_http(st.chat_format, &st.tokenizer, &st.model_id, req, |sjob| {
            st.job_tx
                .send(CudaWorkerCmd::Score(sjob))
                .map_err(|_| "CUDA GPU worker stopped".to_string())
        })
        .await
    };
    (status, Json(body)).into_response()
}

async fn handle_cuda_compact(
    State(st): State<Arc<CudaServerState>>,
    Json(req): Json<CompactHttpRequest>,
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
                        .map_err(|_| "Embed sidecar stopped".to_string())
                },
            )
        }),
        |sjob| {
            st.job_tx
                .send(CudaWorkerCmd::Score(sjob))
                .map_err(|_| "CUDA GPU worker stopped".to_string())
        },
    )
    .await;
    (status, Json(body)).into_response()
}

async fn handle_cuda_embeddings(
    State(st): State<Arc<CudaServerState>>,
    Json(req): Json<EmbeddingHttpRequest>,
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
            st.job_tx
                .send(CudaWorkerCmd::Embed(ejob))
                .map_err(|_| "CUDA GPU worker stopped".to_string())
        })
        .await
    };
    (status, Json(body)).into_response()
}

async fn collect_cuda_job(mut rx: mpsc::UnboundedReceiver<CudaStreamEvent>) -> Result<CudaGenOutput, String> {
    while let Some(ev) = rx.recv().await {
        match ev {
            CudaStreamEvent::Delta { .. } => {}
            CudaStreamEvent::Done(out) => return Ok(out),
            CudaStreamEvent::Error(e) => return Err(e),
        }
    }
    Err("CUDA generation stream closed unexpectedly".into())
}

// ----------------------------------------------------------------------------
// 1. OpenAI `/v1/chat/completions`
// ----------------------------------------------------------------------------
async fn handle_chat_completions(
    State(st): State<Arc<CudaServerState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let enable_thinking = resolve_enable_thinking(
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
        st.default_thinking,
    );
    let tpl_opts = ChatTemplateOptions {
        add_generation_prompt: true,
        enable_thinking,
        preserve_thinking: false,
        continue_final_message: false,
    };
    let mut req_messages = req.messages.clone();
    let denied_targets =
        match maybe_compact_cuda_messages(&st, &mut req_messages, req.tools.as_deref()).await {
            Ok(d) => d,
            Err((status, msg)) => {
                return openai_error_for_status(status, msg);
            }
        };
    let prompt_text = match apply_chat_template(
        st.chat_format,
        &req_messages,
        req.tools.as_deref(),
        &tpl_opts,
    ) {
        Ok(s) => s,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "chat_template_failed",
                format!("chat template failed: {e}"),
            );
        }
    };
    let prompt_tokens = match st.tokenizer.encode(&prompt_text) {
        Ok(t) if !t.is_empty() => t,
        Ok(_) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "empty_prompt",
                "empty prompt",
            );
        }
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "tokenize_failed",
                format!("tokenize failed: {e}"),
            );
        }
    };

    let max_tokens = req.max_tokens.unwrap_or(512).clamp(1, 8192);
    let temp = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    let top_k = req.top_k.unwrap_or(40);
    let pres_pen = req.presence_penalty.unwrap_or_else(|| {
        if st.is_qwen4 && temp > 0.0 { 1.5 } else { 0.0 }
    });
    let freq_pen = req.frequency_penalty.unwrap_or(0.0);
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().map(|o| o.include_usage).unwrap_or(false);
    let model_name = req.model.clone().unwrap_or_else(|| st.model_id.clone());
    let req_id = next_req_uid("chatcmpl-cuda");
    let tools_vec = req.tools.clone();
    let tool_param_types = tools_vec.as_deref().map(extract_cuda_tool_param_types).unwrap_or_default();

    let mut ev_rx = match submit_cuda_job(
        &st,
        prompt_tokens,
        max_tokens,
        enable_thinking,
        tools_vec.clone(),
        denied_targets,
        SamplingParams {
            temperature: temp,
            top_p,
            top_k,
            min_p: 0.0,
            presence_penalty: pres_pen,
            frequency_penalty: freq_pen,
            repetition_penalty: 1.0,
            seed: None,
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inference_dispatch_failed",
                e,
            );
        }
    };

    if !is_stream {
        return match collect_cuda_job(ev_rx).await {
            Ok(gen_out) => {
                let mut finish_reason = gen_out.finish_reason;
                let mut msg = serde_json::Map::new();
                msg.insert("role".into(), json!("assistant"));
                if tools_vec.is_some() {
                    let (clean, calls, had_unclosed) =
                        parse_cuda_tool_calls(&req_id, &gen_out.content, &tool_param_types);
                    if had_unclosed {
                        finish_reason = "length".to_string();
                    }
                    if !calls.is_empty() {
                        if clean.trim().is_empty() {
                            msg.insert("content".into(), Value::Null);
                        } else {
                            msg.insert("content".into(), json!(clean.trim()));
                        }
                        let tc_json: Vec<Value> = calls
                            .into_iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments }
                                })
                            })
                            .collect();
                        msg.insert("tool_calls".into(), Value::Array(tc_json));
                        if finish_reason == "stop" {
                            finish_reason = "tool_calls".to_string();
                        }
                    } else {
                        msg.insert("content".into(), json!(clean));
                    }
                } else {
                    msg.insert("content".into(), json!(gen_out.content));
                }
                if !gen_out.reasoning.is_empty() {
                    msg.insert("reasoning_content".into(), json!(gen_out.reasoning));
                }
                Json(json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": unix_secs(),
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": Value::Object(msg),
                        "finish_reason": finish_reason
                    }],
                    "usage": chat_usage_json(
                        gen_out.prompt_tokens,
                        gen_out.completion_tokens,
                        gen_out.cached_tokens,
                    ),
                    "timings": gen_out.timings.to_json()
                }))
                .into_response()
            }
            Err(e) => openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inference_error",
                e,
            ),
        };
    }

    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let has_tools = tools_vec.as_ref().is_some_and(|t| !t.is_empty());
    let created = unix_secs();

    tokio::spawn(async move {
        let mut tc_parser = if has_tools {
            Some(CudaToolCallStreamParser::new(&req_id, tool_param_types))
        } else {
            None
        };
        let send_content = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, content: &str, reasoning: &str| {
            let mut delta = serde_json::Map::new();
            if !content.is_empty() { delta.insert("content".into(), json!(content)); }
            if !reasoning.is_empty() { delta.insert("reasoning_content".into(), json!(reasoning)); }
            if delta.is_empty() { return; }
            let chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{ "index": 0, "delta": Value::Object(delta), "finish_reason": Value::Null }]
            });
            emit_cuda_sse(tx, Event::default().data(chunk.to_string()));
        };
        let send_tool = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, tc: &CudaParsedToolCall| {
            let chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [{
                            "index": tc.index,
                            "id": tc.id,
                            "type": "function",
                            "function": { "name": tc.name, "arguments": tc.arguments }
                        }]
                    },
                    "finish_reason": Value::Null
                }]
            });
            emit_cuda_sse(tx, Event::default().data(chunk.to_string()));
        };

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                CudaStreamEvent::Delta { content, reasoning } => {
                    if let Some(ref mut parser) = tc_parser {
                        if !reasoning.is_empty() { send_content(&tx, "", &reasoning); }
                        if !content.is_empty() {
                            let (c_out, tcs) = parser.push(&content);
                            if !c_out.is_empty() { send_content(&tx, &c_out, ""); }
                            for tc in &tcs { send_tool(&tx, tc); }
                        }
                    } else {
                        send_content(&tx, &content, &reasoning);
                    }
                }
                CudaStreamEvent::Done(gen_out) => {
                    let mut finish_reason = gen_out.finish_reason;
                    if let Some(ref mut parser) = tc_parser {
                        let (tail_c, tail_tcs) = parser.finish();
                        if !tail_c.is_empty() { send_content(&tx, &tail_c, ""); }
                        for tc in &tail_tcs { send_tool(&tx, tc); }
                        if parser.had_unclosed {
                            finish_reason = "length".to_string();
                        } else if parser.emitted_calls > 0 && finish_reason == "stop" {
                            finish_reason = "tool_calls".to_string();
                        }
                    }
                    let final_chunk = chat_stream_final_chunk(
                        &req_id,
                        created,
                        &model_name,
                        None,
                        &finish_reason,
                        gen_out.timings,
                    );
                    emit_cuda_sse(&tx, Event::default().data(final_chunk.to_string()));
                    if include_usage {
                        let usage_chunk = chat_stream_usage_chunk(
                            &req_id,
                            created,
                            &model_name,
                            gen_out.prompt_tokens,
                            gen_out.completion_tokens,
                            gen_out.cached_tokens,
                        );
                        emit_cuda_sse(&tx, Event::default().data(usage_chunk.to_string()));
                    }
                    emit_cuda_sse(&tx, Event::default().data("[DONE]"));
                    break;
                }
                CudaStreamEvent::Error(e) => {
                    emit_cuda_sse(
                        &tx,
                        Event::default()
                            .data(openai_error_body("server_error", "inference_error", e).to_string()),
                    );
                    emit_cuda_sse(&tx, Event::default().data("[DONE]"));
                    break;
                }
            }
        }
    });

    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ----------------------------------------------------------------------------
// 2. Anthropic `/v1/messages` + `/v1/messages/count_tokens` (Claude Code!)
// ----------------------------------------------------------------------------
async fn handle_anthropic_count_tokens(
    State(st): State<Arc<CudaServerState>>,
    Json(req): Json<AnthropicMessagesReq>,
) -> Response {
    let enable_thinking = anthropic_enable_thinking(req.thinking.as_ref(), st.default_thinking);
    let mut chat_msgs = convert_anthropic_messages(req.system.as_ref(), &req.messages);
    let openai_tools = req.tools.as_deref().map(convert_anthropic_tools);
    let _denied_targets =
        match maybe_compact_cuda_messages(&st, &mut chat_msgs, openai_tools.as_deref()).await {
            Ok(d) => d,
            Err((status, msg)) => {
                return (
                    status,
                    Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": msg}})),
                )
                    .into_response();
            }
        };
    let continue_final = chat_msgs.last().is_some_and(|m| m.role == "assistant");
    let tpl_opts = ChatTemplateOptions {
        enable_thinking,
        preserve_thinking: false,
        add_generation_prompt: !continue_final,
        continue_final_message: continue_final,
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
    let tokens = match st.tokenizer.encode(&formatted) {
        Ok(t) => t,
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

fn anthropic_stop_reason(finish_reason: &str, had_tool_calls: bool) -> &'static str {
    if had_tool_calls && finish_reason == "stop" {
        "tool_use"
    } else if finish_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

async fn handle_anthropic_messages(
    State(st): State<Arc<CudaServerState>>,
    Json(req): Json<AnthropicMessagesReq>,
) -> Response {
    let enable_thinking = anthropic_enable_thinking(req.thinking.as_ref(), st.default_thinking);
    let mut chat_msgs = convert_anthropic_messages(req.system.as_ref(), &req.messages);
    let openai_tools = req.tools.as_deref().map(convert_anthropic_tools);
    let denied_targets =
        match maybe_compact_cuda_messages(&st, &mut chat_msgs, openai_tools.as_deref()).await {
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
        .map(extract_cuda_tool_param_types)
        .unwrap_or_default();
    let continue_final = chat_msgs.last().is_some_and(|m| m.role == "assistant");
    let tpl_opts = ChatTemplateOptions {
        enable_thinking,
        preserve_thinking: false,
        add_generation_prompt: !continue_final,
        continue_final_message: continue_final,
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
    let prompt_tokens = match st.tokenizer.encode(&formatted) {
        Ok(t) if !t.is_empty() => t,
        Ok(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "empty prompt"}})),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"type": "error", "error": {"type": "api_error", "message": e}})),
            )
                .into_response();
        }
    };

    let prompt_len = prompt_tokens.len();
    let max_tokens = req.max_tokens.unwrap_or(4096).clamp(1, 8192);
    let temp = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    let top_k = req.top_k.unwrap_or(40);
    let pres_pen = if st.is_qwen4 && temp > 0.0 { 1.5 } else { 0.0 };
    let is_stream = req.stream.unwrap_or(false);
    let model_name = req.model.clone().unwrap_or_else(|| st.model_id.clone());
    let msg_id = next_req_uid("msg_cuda");

    let mut ev_rx = match submit_cuda_job(
        &st,
        prompt_tokens,
        max_tokens,
        enable_thinking,
        openai_tools,
        denied_targets,
        SamplingParams {
            temperature: temp,
            top_p,
            top_k,
            min_p: 0.0,
            presence_penalty: pres_pen,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"type": "error", "error": {"type": "api_error", "message": e}})),
            )
                .into_response();
        }
    };

    if !is_stream {
        return match collect_cuda_job(ev_rx).await {
            Ok(gen_out) => {
                let mut finish_reason = gen_out.finish_reason;
                let mut content_blocks: Vec<Value> = Vec::new();
                if !gen_out.reasoning.is_empty() {
                    content_blocks.push(json!({"type": "thinking", "thinking": gen_out.reasoning}));
                }
                let mut had_tools = false;
                if has_tools {
                    let (clean, calls, had_unclosed) =
                        parse_cuda_tool_calls(&msg_id, &gen_out.content, &tool_param_types);
                    if had_unclosed {
                        finish_reason = "length".to_string();
                    }
                    if !clean.is_empty() {
                        content_blocks.push(json!({"type": "text", "text": clean}));
                    }
                    for tc in calls {
                        had_tools = true;
                        let input_val: Value = serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
                        content_blocks.push(json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": input_val
                        }));
                    }
                } else if !gen_out.content.is_empty() {
                    content_blocks.push(json!({"type": "text", "text": gen_out.content}));
                }
                if content_blocks.is_empty() {
                    content_blocks.push(json!({"type": "text", "text": ""}));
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
                        "input_tokens": gen_out.prompt_tokens.saturating_sub(gen_out.cached_tokens),
                        "cache_read_input_tokens": gen_out.cached_tokens,
                        "output_tokens": gen_out.completion_tokens
                    }
                }))
                .into_response()
            }
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"type": "error", "error": {"type": "api_error", "message": e}})),
            )
                .into_response(),
        };
    }

    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let send_ev = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, name: &str, payload: Value| {
            emit_cuda_sse(tx, Event::default().event(name).data(payload.to_string()));
        };

        send_ev(
            &tx,
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": { "input_tokens": prompt_len, "output_tokens": 0 }
                }
            }),
        );

        let mut tc_parser = if has_tools {
            Some(CudaToolCallStreamParser::new(&msg_id, tool_param_types))
        } else {
            None
        };
        let mut block_idx = 0usize;
        let mut open_kind: Option<&'static str> = None; // "thinking" | "text"

        let close_open = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, open_kind: &mut Option<&'static str>, block_idx: &mut usize| {
            if open_kind.take().is_some() {
                send_ev(tx, "content_block_stop", json!({"type": "content_block_stop", "index": *block_idx}));
                *block_idx += 1;
            }
        };
        let emit_thinking = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, open_kind: &mut Option<&'static str>, block_idx: &mut usize, s: &str| {
            if s.is_empty() { return; }
            if *open_kind != Some("thinking") {
                close_open(tx, open_kind, block_idx);
                send_ev(tx, "content_block_start", json!({
                    "type": "content_block_start",
                    "index": *block_idx,
                    "content_block": { "type": "thinking", "thinking": "" }
                }));
                *open_kind = Some("thinking");
            }
            send_ev(tx, "content_block_delta", json!({
                "type": "content_block_delta",
                "index": *block_idx,
                "delta": { "type": "thinking_delta", "thinking": s }
            }));
        };
        let emit_text = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, open_kind: &mut Option<&'static str>, block_idx: &mut usize, s: &str| {
            if s.is_empty() { return; }
            if *open_kind != Some("text") {
                close_open(tx, open_kind, block_idx);
                send_ev(tx, "content_block_start", json!({
                    "type": "content_block_start",
                    "index": *block_idx,
                    "content_block": { "type": "text", "text": "" }
                }));
                *open_kind = Some("text");
            }
            send_ev(tx, "content_block_delta", json!({
                "type": "content_block_delta",
                "index": *block_idx,
                "delta": { "type": "text_delta", "text": s }
            }));
        };
        let emit_tool_use = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, open_kind: &mut Option<&'static str>, block_idx: &mut usize, tc: &CudaParsedToolCall| {
            close_open(tx, open_kind, block_idx);
            let idx = *block_idx;
            send_ev(tx, "content_block_start", json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": { "type": "tool_use", "id": tc.id, "name": tc.name, "input": {} }
            }));
            send_ev(tx, "content_block_delta", json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": { "type": "input_json_delta", "partial_json": tc.arguments }
            }));
            send_ev(tx, "content_block_stop", json!({
                "type": "content_block_stop",
                "index": idx
            }));
            *block_idx += 1;
        };

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                CudaStreamEvent::Delta { content, reasoning } => {
                    if !reasoning.is_empty() {
                        emit_thinking(&tx, &mut open_kind, &mut block_idx, &reasoning);
                    }
                    if let Some(ref mut parser) = tc_parser {
                        if !content.is_empty() {
                            let (c_out, tcs) = parser.push(&content);
                            if !c_out.is_empty() { emit_text(&tx, &mut open_kind, &mut block_idx, &c_out); }
                            for tc in &tcs { emit_tool_use(&tx, &mut open_kind, &mut block_idx, tc); }
                        }
                    } else if !content.is_empty() {
                        emit_text(&tx, &mut open_kind, &mut block_idx, &content);
                    }
                }
                CudaStreamEvent::Done(gen_out) => {
                    let mut finish_reason = gen_out.finish_reason;
                    let mut had_tools = false;
                    if let Some(ref mut parser) = tc_parser {
                        let (tail_c, tail_tcs) = parser.finish();
                        if !tail_c.is_empty() { emit_text(&tx, &mut open_kind, &mut block_idx, &tail_c); }
                        for tc in &tail_tcs { emit_tool_use(&tx, &mut open_kind, &mut block_idx, tc); }
                        if parser.had_unclosed {
                            finish_reason = "length".to_string();
                        }
                        had_tools = parser.emitted_calls > 0;
                    }
                    close_open(&tx, &mut open_kind, &mut block_idx);
                    let stop_reason = anthropic_stop_reason(&finish_reason, had_tools);
                    send_ev(
                        &tx,
                        "message_delta",
                        json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                            "usage": {
                                "input_tokens": gen_out.prompt_tokens.saturating_sub(gen_out.cached_tokens),
                                "cache_read_input_tokens": gen_out.cached_tokens,
                                "output_tokens": gen_out.completion_tokens
                            }
                        }),
                    );
                    send_ev(&tx, "message_stop", json!({"type": "message_stop"}));
                    break;
                }
                CudaStreamEvent::Error(e) => {
                    send_ev(&tx, "error", json!({"type": "error", "error": {"type": "api_error", "message": e}}));
                    break;
                }
            }
        }
    });

    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ----------------------------------------------------------------------------
// 3. OpenAI `/v1/responses` (Codex CLI / OpenCode!)
// ----------------------------------------------------------------------------
async fn handle_openai_responses(
    State(st): State<Arc<CudaServerState>>,
    Json(req): Json<OpenAiResponsesReq>,
) -> Response {
    let mut messages = match convert_responses_input(req.instructions.as_deref(), &req.input) {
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
    let eff = req.reasoning_effort.as_deref().or_else(|| {
        req.reasoning.as_ref().and_then(|r| r.get("effort")).and_then(|v| v.as_str())
    });
    let enable_thinking = resolve_enable_thinking(eff, None, st.default_thinking);
    let openai_tools = convert_responses_tools(req.tools.as_deref());
    let denied_targets =
        match maybe_compact_cuda_messages(&st, &mut messages, openai_tools.as_deref()).await {
            Ok(d) => d,
            Err((status, msg)) => {
                return openai_error_for_status(status, msg);
            }
        };
    let has_tools = openai_tools.as_ref().is_some_and(|t| !t.is_empty());
    let tool_param_types = openai_tools
        .as_deref()
        .map(extract_cuda_tool_param_types)
        .unwrap_or_default();

    let tpl_opts = ChatTemplateOptions {
        add_generation_prompt: true,
        enable_thinking,
        preserve_thinking: false,
        continue_final_message: false,
    };
    let formatted = match apply_chat_template(st.chat_format, &messages, openai_tools.as_deref(), &tpl_opts) {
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
    let prompt_tokens = match st.tokenizer.encode(&formatted) {
        Ok(t) if !t.is_empty() => t,
        Ok(_) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "empty_prompt",
                "empty prompt",
            );
        }
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "tokenize_failed",
                e,
            );
        }
    };

    let max_tokens = req.max_output_tokens.or(req.max_tokens).unwrap_or(2048).clamp(1, 8192);
    let temp = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    let pres_pen = if st.is_qwen4 && temp > 0.0 { 1.5 } else { 0.0 };
    let is_stream = req.stream.unwrap_or(false);
    let model_name = req.model.clone().unwrap_or_else(|| st.model_id.clone());
    let resp_id = next_req_uid("resp_cuda");
    let created = unix_secs();

    let mut ev_rx = match submit_cuda_job(
        &st,
        prompt_tokens,
        max_tokens,
        enable_thinking,
        openai_tools,
        denied_targets,
        SamplingParams {
            temperature: temp,
            top_p,
            top_k: 40,
            min_p: 0.0,
            presence_penalty: pres_pen,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inference_dispatch_failed",
                e,
            );
        }
    };

    fn build_resp_obj(
        resp_id: &str,
        created: u64,
        model_name: &str,
        status: &str,
        incomplete: bool,
        output: Vec<Value>,
        output_text: &str,
        gen_out: &CudaGenOutput,
    ) -> Value {
        json!({
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": status,
            "incomplete_details": if incomplete { json!({"reason": "max_output_tokens"}) } else { Value::Null },
            "model": model_name,
            "output": output,
            "output_text": output_text,
            "usage": {
                "input_tokens": gen_out.prompt_tokens,
                "input_tokens_details": { "cached_tokens": gen_out.cached_tokens },
                "output_tokens": gen_out.completion_tokens,
                "total_tokens": gen_out.prompt_tokens + gen_out.completion_tokens
            }
        })
    }

    if !is_stream {
        return match collect_cuda_job(ev_rx).await {
            Ok(gen_out) => {
                let mut finish_reason = gen_out.finish_reason.clone();
                let mut output_items: Vec<Value> = Vec::new();
                let (clean_text, calls) = if has_tools {
                    let (c, tcs, unclosed) = parse_cuda_tool_calls(&resp_id, &gen_out.content, &tool_param_types);
                    if unclosed { finish_reason = "length".into(); }
                    (c, tcs)
                } else {
                    (gen_out.content.clone(), Vec::new())
                };
                if !clean_text.is_empty() || calls.is_empty() {
                    output_items.push(json!({
                        "type": "message",
                        "id": format!("msg_{resp_id}"),
                        "status": "completed",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": clean_text, "annotations": [] }]
                    }));
                }
                for tc in calls {
                    output_items.push(json!({
                        "type": "function_call",
                        "id": format!("fc_{}", tc.id),
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "status": "completed"
                    }));
                }
                let incomplete = finish_reason == "length";
                let status = if incomplete { "incomplete" } else { "completed" };
                Json(build_resp_obj(&resp_id, created, &model_name, status, incomplete, output_items, &clean_text, &gen_out)).into_response()
            }
            Err(e) => openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inference_error",
                e,
            ),
        };
    }

    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let send_ev = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, name: &str, payload: Value| {
            emit_cuda_sse(tx, Event::default().event(name).data(payload.to_string()));
        };
        let msg_item_id = format!("msg_{resp_id}");
        send_ev(
            &tx,
            "response.created",
            json!({
                "type": "response.created",
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": "in_progress",
                    "model": model_name,
                    "output": []
                }
            }),
        );

        let mut tc_parser = if has_tools {
            Some(CudaToolCallStreamParser::new(&resp_id, tool_param_types))
        } else {
            None
        };
        let mut full_text = String::new();
        let mut emitted_tcs: Vec<CudaParsedToolCall> = Vec::new();
        let mut msg_started = false;

        let ensure_msg = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, started: &mut bool| {
            if !*started {
                *started = true;
                send_ev(tx, "response.output_item.added", json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "message",
                        "id": msg_item_id,
                        "status": "in_progress",
                        "role": "assistant",
                        "content": []
                    }
                }));
            }
        };

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                CudaStreamEvent::Delta { content, .. } => {
                    if let Some(ref mut parser) = tc_parser {
                        if !content.is_empty() {
                            let (c_out, tcs) = parser.push(&content);
                            if !c_out.is_empty() {
                                ensure_msg(&tx, &mut msg_started);
                                full_text.push_str(&c_out);
                                send_ev(&tx, "response.output_text.delta", json!({
                                    "type": "response.output_text.delta",
                                    "item_id": msg_item_id,
                                    "output_index": 0,
                                    "content_index": 0,
                                    "delta": c_out
                                }));
                            }
                            for tc in tcs {
                                let out_idx = emitted_tcs.len() + usize::from(msg_started);
                                send_ev(&tx, "response.output_item.done", json!({
                                    "type": "response.output_item.done",
                                    "output_index": out_idx,
                                    "item": {
                                        "type": "function_call",
                                        "id": format!("fc_{}", tc.id),
                                        "call_id": tc.id,
                                        "name": tc.name,
                                        "arguments": tc.arguments,
                                        "status": "completed"
                                    }
                                }));
                                emitted_tcs.push(tc);
                            }
                        }
                    } else if !content.is_empty() {
                        ensure_msg(&tx, &mut msg_started);
                        full_text.push_str(&content);
                        send_ev(&tx, "response.output_text.delta", json!({
                            "type": "response.output_text.delta",
                            "item_id": msg_item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": content
                        }));
                    }
                }
                CudaStreamEvent::Done(gen_out) => {
                    let mut finish_reason = gen_out.finish_reason.clone();
                    if let Some(ref mut parser) = tc_parser {
                        let (tail_c, tail_tcs) = parser.finish();
                        if !tail_c.is_empty() {
                            ensure_msg(&tx, &mut msg_started);
                            full_text.push_str(&tail_c);
                            send_ev(&tx, "response.output_text.delta", json!({
                                "type": "response.output_text.delta",
                                "item_id": msg_item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": tail_c
                            }));
                        }
                        for tc in tail_tcs {
                            let out_idx = emitted_tcs.len() + usize::from(msg_started);
                            send_ev(&tx, "response.output_item.done", json!({
                                "type": "response.output_item.done",
                                "output_index": out_idx,
                                "item": {
                                    "type": "function_call",
                                    "id": format!("fc_{}", tc.id),
                                    "call_id": tc.id,
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                    "status": "completed"
                                }
                            }));
                            emitted_tcs.push(tc);
                        }
                        if parser.had_unclosed {
                            finish_reason = "length".into();
                        }
                    }

                    let mut output_items: Vec<Value> = Vec::new();
                    if msg_started || emitted_tcs.is_empty() {
                        let msg_item = json!({
                            "type": "message",
                            "id": msg_item_id,
                            "status": "completed",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": full_text, "annotations": [] }]
                        });
                        send_ev(&tx, "response.output_item.done", json!({
                            "type": "response.output_item.done",
                            "output_index": 0,
                            "item": msg_item
                        }));
                        output_items.push(msg_item);
                    }
                    for tc in &emitted_tcs {
                        output_items.push(json!({
                            "type": "function_call",
                            "id": format!("fc_{}", tc.id),
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "status": "completed"
                        }));
                    }
                    let incomplete = finish_reason == "length";
                    let status = if incomplete { "incomplete" } else { "completed" };
                    let ev_name = if incomplete { "response.incomplete" } else { "response.completed" };
                    send_ev(&tx, ev_name, json!({
                        "type": ev_name,
                        "response": build_resp_obj(&resp_id, created, &model_name, status, incomplete, output_items, &full_text, &gen_out)
                    }));
                    break;
                }
                CudaStreamEvent::Error(e) => {
                    send_ev(
                        &tx,
                        "error",
                        responses_sse_error_payload("server_error", "inference_error", e),
                    );
                    break;
                }
            }
        }
    });

    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ============================================================================
// Tool-Call Parsing & Live Streaming Parser
// ============================================================================
struct CudaGenOutput {
    content: String,
    reasoning: String,
    finish_reason: String,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    timings: CompletionTimings,
}

struct CudaParsedToolCall {
    index: usize,
    id: String,
    name: String,
    arguments: String,
}

type CudaToolParamTypes = HashMap<String, HashMap<String, String>>;

fn extract_cuda_tool_param_types(tools: &[Value]) -> CudaToolParamTypes {
    let mut map = HashMap::new();
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else { continue };
        let mut pmap = HashMap::new();
        if let Some(props) = f.pointer("/parameters/properties").and_then(|v| v.as_object()) {
            for (k, v) in props {
                if let Some(ty) = v.get("type").and_then(|t| t.as_str()) {
                    pmap.insert(k.clone(), ty.to_string());
                }
            }
        }
        map.insert(name.to_string(), pmap);
    }
    map
}

fn parse_cuda_tool_body(body: &str, ptypes: &CudaToolParamTypes) -> Option<(String, String)> {
    let trimmed = body.trim();
    if let Some(after_fn) = trimmed.strip_prefix("<function=") {
        let gt = after_fn.find('>')?;
        let name = after_fn[..gt].trim().to_string();
        if name.is_empty() { return None; }
        let mut cursor = &after_fn[gt + 1..];
        let mut args = serde_json::Map::new();
        let schema_map = ptypes.get(&name);
        while let Some(ps) = cursor.find("<parameter=") {
            if cursor[..ps].contains("</function>") { break; }
            let ap = &cursor[ps + "<parameter=".len()..];
            let pgt = ap.find('>')?;
            let pname = ap[..pgt].trim().to_string();
            let vrest = &ap[pgt + 1..];
            let (raw_v, next_c) = if let Some(pe) = vrest.find("</parameter>") {
                (&vrest[..pe], &vrest[pe + "</parameter>".len()..])
            } else {
                (vrest, "")
            };
            let v_clean = raw_v.strip_prefix('\n').unwrap_or(raw_v);
            let v_clean = v_clean.strip_suffix('\n').unwrap_or(v_clean);
            let stype = schema_map.and_then(|m| m.get(&pname)).map(|s| s.as_str());
            let jv = match stype {
                Some("integer") => v_clean.trim().parse::<i64>().map(Value::from).unwrap_or_else(|_| json!(v_clean)),
                Some("number") => v_clean.trim().parse::<f64>().ok().and_then(serde_json::Number::from_f64).map(Value::Number).unwrap_or_else(|| json!(v_clean)),
                Some("boolean") => match v_clean.trim() {
                    "true" => json!(true),
                    "false" => json!(false),
                    _ => json!(v_clean),
                },
                Some("object") | Some("array") => serde_json::from_str::<Value>(v_clean.trim()).unwrap_or_else(|_| json!(v_clean)),
                _ => json!(v_clean),
            };
            if !pname.is_empty() { args.insert(pname, jv); }
            cursor = next_c;
        }
        let args_json = serde_json::to_string(&Value::Object(args)).ok()?;
        return Some((name, args_json));
    }
    if trimmed.starts_with('{') {
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
            let name = obj.get("name").and_then(|v| v.as_str())?.trim().to_string();
            let args_json = match obj.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(v) => serde_json::to_string(v).ok()?,
                None => "{}".to_string(),
            };
            return Some((name, args_json));
        }
    }
    None
}

struct CudaToolCallStreamParser {
    pending: String,
    in_call: bool,
    emitted_calls: usize,
    had_unclosed: bool,
    prefix: String,
    ptypes: CudaToolParamTypes,
}

impl CudaToolCallStreamParser {
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";

    fn new(req_id: &str, ptypes: CudaToolParamTypes) -> Self {
        Self {
            pending: String::new(),
            in_call: false,
            emitted_calls: 0,
            had_unclosed: false,
            prefix: req_id.chars().filter(|c| c.is_ascii_alphanumeric()).take(12).collect(),
            ptypes,
        }
    }

    fn push(&mut self, chunk: &str) -> (String, Vec<CudaParsedToolCall>) {
        self.pending.push_str(chunk);
        let mut out_c = String::new();
        let mut out_tc = Vec::new();
        loop {
            if !self.in_call {
                if let Some(pos) = self.pending.find(Self::OPEN) {
                    out_c.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos + Self::OPEN.len());
                    self.in_call = true;
                } else {
                    let max_hold = self.pending.len().min(Self::OPEN.len() - 1);
                    let mut hold = 0usize;
                    for l in (1..=max_hold).rev() {
                        if self.pending.is_char_boundary(self.pending.len() - l)
                            && self.pending.ends_with(&Self::OPEN[..l])
                        {
                            hold = l;
                            break;
                        }
                    }
                    let safe = self.pending.len() - hold;
                    if safe > 0 {
                        out_c.push_str(&self.pending[..safe]);
                        self.pending.drain(..safe);
                    }
                    break;
                }
            } else if let Some(end) = self.pending.find(Self::CLOSE) {
                let body = self.pending[..end].to_string();
                self.pending.drain(..end + Self::CLOSE.len());
                self.in_call = false;
                if let Some((name, arguments)) = parse_cuda_tool_body(&body, &self.ptypes) {
                    let idx = self.emitted_calls;
                    self.emitted_calls += 1;
                    out_tc.push(CudaParsedToolCall {
                        index: idx,
                        id: format!("call_{}_{}", self.prefix, idx),
                        name,
                        arguments,
                    });
                } else {
                    out_c.push_str(Self::OPEN);
                    out_c.push_str(&body);
                    out_c.push_str(Self::CLOSE);
                }
            } else {
                break;
            }
        }
        (out_c, out_tc)
    }

    fn finish(&mut self) -> (String, Vec<CudaParsedToolCall>) {
        let mut out_c = String::new();
        let mut out_tc = Vec::new();
        if self.in_call {
            self.in_call = false;
            let body = std::mem::take(&mut self.pending);
            let all_params_closed = match body.rfind("</parameter>") {
                Some(lc) => !body[lc + "</parameter>".len()..].contains("<parameter="),
                None => false,
            };
            if body.contains("</function>") || all_params_closed {
                if let Some((name, arguments)) = parse_cuda_tool_body(&body, &self.ptypes) {
                    let idx = self.emitted_calls;
                    self.emitted_calls += 1;
                    out_tc.push(CudaParsedToolCall {
                        index: idx,
                        id: format!("call_{}_{}", self.prefix, idx),
                        name,
                        arguments,
                    });
                    return (out_c, out_tc);
                }
            }
            self.had_unclosed = true;
            out_c.push_str(Self::OPEN);
            out_c.push_str(&body);
        } else if !self.pending.is_empty() {
            out_c.push_str(&std::mem::take(&mut self.pending));
        }
        (out_c, out_tc)
    }
}

fn parse_cuda_tool_calls(
    req_id: &str,
    raw: &str,
    ptypes: &CudaToolParamTypes,
) -> (String, Vec<CudaParsedToolCall>, bool) {
    let prefix: String = req_id.chars().filter(|c| c.is_ascii_alphanumeric()).take(12).collect();
    let mut clean = String::new();
    let mut calls = Vec::new();
    let mut had_unclosed = false;
    let mut rest = raw;
    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            let body = &after[..end];
            if let Some((name, arguments)) = parse_cuda_tool_body(body, ptypes) {
                let idx = calls.len();
                calls.push(CudaParsedToolCall {
                    index: idx,
                    id: format!("call_{prefix}_{idx}"),
                    name,
                    arguments,
                });
            } else {
                clean.push_str("<tool_call>");
                clean.push_str(body);
                clean.push_str("</tool_call>");
            }
            rest = &after[end + "</tool_call>".len()..];
        } else {
            let all_params_closed = match after.rfind("</parameter>") {
                Some(lc) => !after[lc + "</parameter>".len()..].contains("<parameter="),
                None => false,
            };
            if after.contains("</function>") || all_params_closed {
                if let Some((name, arguments)) = parse_cuda_tool_body(after, ptypes) {
                    let idx = calls.len();
                    calls.push(CudaParsedToolCall {
                        index: idx,
                        id: format!("call_{prefix}_{idx}"),
                        name,
                        arguments,
                    });
                    rest = "";
                    break;
                }
            }
            had_unclosed = true;
            clean.push_str("<tool_call>");
            clean.push_str(after);
            rest = "";
            break;
        }
    }
    clean.push_str(rest);
    (clean, calls, had_unclosed)
}

// ============================================================================
// Server Entrypoint & Benchmarks
// ============================================================================
fn spawn_cuda_dense_sidecar(
    model_dir: PathBuf,
    model_id: String,
    max_seq: usize,
) -> Result<DenseSidecarClient, String> {
    let tok = Arc::new(QwenTokenizer::load(&model_dir)?);
    let chat_format = detect_chat_format(&model_dir);
    let mut engine = DenseCudaEngine::load(&model_dir, max_seq.min(8192))?;
    let yn_opt = YesNoTokenIds::from_tokenizer(&tok).ok();
    let (tx, rx) = std_mpsc::channel::<SidecarCmd>();
    let thread_tok = Arc::clone(&tok);
    std::thread::Builder::new()
        .name("sinter-cuda-sidecar".into())
        .spawn(move || {
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    SidecarCmd::Score(sjob) => {
                        let Some(ref yn) = yn_opt else {
                            deliver_cuda_reply(sjob.reply_tx, Err((
                                StatusCode::BAD_REQUEST,
                                "Sidecar tokenizer lacks single-token yes/no IDs".to_string(),
                            )), "score");
                            continue;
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
                                deliver_cuda_reply(sjob.reply_tx, Err((StatusCode::BAD_REQUEST, e)), "score");
                                continue;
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
                        deliver_cuda_reply(sjob.reply_tx, res, "score");
                    }
                    SidecarCmd::Embed(ejob) => {
                        deliver_cuda_reply(ejob.reply_tx, engine.embed_tokens_batch(&ejob.inputs), "embed");
                    }
                }
            }
        })
        .map_err(|e| format!("spawn CUDA sidecar thread: {e}"))?;
    eprintln!(
        "[sinter-cuda] Loaded Dense sidecar `{model_id}` from {}",
        model_dir.display()
    );
    Ok(DenseSidecarClient {
        tx,
        tokenizer: tok,
        model_id,
    })
}

pub fn run_cuda_server(
    model_path: PathBuf,
    model_id: String,
    host: String,
    port: u16,
    max_seq: usize,
    dflash_path: Option<PathBuf>,
    max_batch_opt: Option<usize>,
    ranked_compaction: RankedCompactionConfig,
    judge_model_dir: Option<PathBuf>,
    judge_model_id: Option<String>,
    embed_model_dir: Option<PathBuf>,
    embed_model_id: Option<String>,
) -> Result<(), String> {
    let tokenizer = Arc::new(QwenTokenizer::load(&model_path)?);
    let chat_format = detect_chat_format(&model_path);
    let default_thinking = detect_thinking_default(&model_path, chat_format);
    let mut engine = CudaEngine::load(&model_path, max_seq)?;
    let device = engine.device_summary().clone();
    let is_qwen4 = engine.is_qwen4();
    let main_is_dense = !is_qwen4;

    let dflash = match (&mut engine, dflash_path) {
        (CudaEngine::Qwen4(q4), Some(df_dir)) => {
            let df = Dflash2CudaState::load(
                &q4.ctx,
                &df_dir,
                &q4.cfg,
                q4.embed_q4_ptrs(),
                q4.lm_head_q4_ptrs(),
            )?;
            q4.set_df_tap_layers(Some(df.cfg.tap_layers_u32()));
            Some(df)
        }
        (_, Some(_)) => {
            eprintln!("[sinter-cuda] Ignoring --dflash (only supported on Qwen4 MoE)");
            None
        }
        _ => None,
    };
    let dflash_enabled = dflash.is_some();

    let max_batch = if is_qwen4 {
        let default_b = if device.total_vram_mb >= 18_000 { QWEN4_CUDA_MAX_SLOTS } else { 1 };
        max_batch_opt.unwrap_or(default_b).clamp(1, QWEN4_CUDA_MAX_SLOTS)
    } else {
        1
    };

    let judge_sidecar = if let Some(ref jdir) = judge_model_dir {
        let jid = judge_model_id
            .clone()
            .unwrap_or_else(|| jdir.display().to_string());
        Some(spawn_cuda_dense_sidecar(jdir.clone(), jid, max_seq)?)
    } else {
        None
    };
    let embed_sidecar = match (&embed_model_dir, &judge_model_dir, &judge_sidecar) {
        (Some(edir), Some(jdir), Some(jclient)) if edir == jdir => Some(jclient.clone()),
        (Some(edir), _, _) => {
            let eid = embed_model_id
                .clone()
                .unwrap_or_else(|| edir.display().to_string());
            Some(spawn_cuda_dense_sidecar(edir.clone(), eid, max_seq)?)
        }
        (None, _, _) => None,
    };

    let (job_tx, job_rx) = std_mpsc::channel::<CudaWorkerCmd>();
    let worker_tok = Arc::clone(&tokenizer);
    std::thread::Builder::new()
        .name("sinter-cuda-gpu".into())
        .spawn(move || run_cuda_gpu_worker(engine, dflash, worker_tok, max_batch, job_rx))
        .map_err(|e| format!("spawn GPU worker: {e}"))?;

    let state = Arc::new(CudaServerState {
        model_id: model_id.clone(),
        device: device.clone(),
        is_qwen4,
        main_is_dense,
        max_seq,
        max_batch,
        dflash_enabled,
        ranked_compaction,
        judge_sidecar,
        embed_sidecar,
        tokenizer,
        chat_format,
        default_thinking,
        job_tx,
    });

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime: {e}"))?;

    rt.block_on(async move {
        let app = Router::new()
            .route("/health", get(handle_health))
            .route("/v1/models", get(handle_models))
            .route("/v1/chat/completions", post(handle_chat_completions))
            .route("/v1/messages", post(handle_anthropic_messages))
            .route("/v1/messages/count_tokens", post(handle_anthropic_count_tokens))
            .route("/v1/responses", post(handle_openai_responses))
            .route("/v1/score", post(handle_cuda_score))
            .route("/v1/compact", post(handle_cuda_compact))
            .route("/v1/embeddings", post(handle_cuda_embeddings))
            .with_state(state);

        let addr = format!("{host}:{port}");
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .map_err(|e| format!("bind {addr}: {e}"))?;
        eprintln!(
            "[sinter-cuda] Listening on http://{addr} | model={model_id} | GPU={} | max_seq={max_seq} | max_batch={max_batch} | dflash2={dflash_enabled}",
            device.name
        );
        axum::serve(listener, app)
            .await
            .map_err(|e| format!("serve error: {e}"))
    })
}

pub fn run_cuda_bench_dense(model_path: PathBuf, max_seq: usize) -> Result<(), String> {
    let (vec_ms, vec_gbps) = crate::cuda_dense::bench_vectorized_q4_smem()?;
    println!(
        "Vectorized Q4 Matvec (14336x4096, uint4+smem): {:.3} ms ({:.1} GB/s)",
        vec_ms, vec_gbps
    );

    let tok = QwenTokenizer::load(&model_path)?;
    let chat_format = detect_chat_format(&model_path);
    let mut eng = DenseCudaEngine::load(&model_path, max_seq)?;

    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: Some(json!("Explain in 3 concise bullet points why persistent GPU megakernels reduce inference latency.")),
        tool_calls: None,
        reasoning_content: None,
        cache_control: None,
    }];
    let prompt_str = apply_chat_template(
        chat_format,
        &msgs,
        None,
        &ChatTemplateOptions {
            add_generation_prompt: true,
            enable_thinking: false,
            preserve_thinking: false,
            continue_final_message: false,
        },
    )?;
    let prompt_ids = tok.encode(&prompt_str)?;

    let _ = eng.forward_tokens(&prompt_ids[..1], 0, true)?;

    let t_pre = Instant::now();
    let mut next = eng.forward_tokens(&prompt_ids, 0, true)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_s = prompt_ids.len() as f64 / (prefill_ms / 1000.0);

    let mut out_ids = Vec::with_capacity(128);
    let t_dec = Instant::now();
    let mut pos = prompt_ids.len();
    for _ in 0..128 {
        if eng.cfg.is_eos(next) { break; }
        out_ids.push(next);
        next = eng.forward_tokens(&[next], pos, true)?;
        pos += 1;
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = out_ids.len() as f64 / (decode_ms / 1000.0);
    let text = tok.decode(&out_ids, true)?;

    println!("\n=== Sinter CUDA Dense Persistent Megakernel Benchmark ===");
    println!("  GPU:          {} (sm_{}{}, {} SMs)", eng.ctx.summary.name, eng.ctx.summary.compute_major, eng.ctx.summary.compute_minor, eng.ctx.summary.sm_count);
    println!("  Weights VRAM: {:.2} GB", eng.weight_bytes as f64 / 1e9);
    println!("  Prefill:      {} tok in {:.1} ms ({:.1} tok/s)", prompt_ids.len(), prefill_ms, prefill_tok_s);
    println!("  Decode:       {} tok in {:.1} ms ({:.1} tok/s, {:.2} ms/tok)", out_ids.len(), decode_ms, decode_tok_s, decode_ms / out_ids.len().max(1) as f64);
    println!("  Sample out:\n{}", text.trim());
    Ok(())
}

pub fn run_cuda_bench_qwen4(
    model_path: Option<PathBuf>,
    dflash_path: Option<PathBuf>,
    max_seq: usize,
) -> Result<(), String> {
    crate::cuda_qwen4::verify_qwen4_cuda_parity()?;
    println!("[PASS] Qwen4 CUDA synthetic parity (B=1 + WMMA prefill + spec verify/partial-commit + multi-slot S=2)");
    crate::cuda_dflash2::verify_dflash2_cuda_parity()?;
    println!("[PASS] DFlash2 CUDA synthetic parity (conv2 + Q8 GEMM + bilinear candidate selector)");

    let Some(path) = model_path else {
        return Ok(());
    };

    let tok = QwenTokenizer::load(&path)?;
    let chat_format = detect_chat_format(&path);
    let mut eng = Qwen4CudaEngine::load(&path, max_seq)?;

    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: Some(json!("Explain in 3 concise bullet points why persistent GPU megakernels reduce MoE inference latency.")),
        tool_calls: None,
        reasoning_content: None,
        cache_control: None,
    }];
    let prompt_str = apply_chat_template(
        chat_format,
        &msgs,
        None,
        &ChatTemplateOptions {
            add_generation_prompt: true,
            enable_thinking: false,
            preserve_thinking: false,
            continue_final_message: false,
        },
    )?;
    let prompt_ids = tok.encode(&prompt_str)?;

    // Warmup
    let _ = eng.forward_tokens(&prompt_ids[..1], 0, true)?;

    // 1. Baseline B=1 decode
    let t_pre = Instant::now();
    let mut next = eng.forward_tokens(&prompt_ids, 0, true)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_s = prompt_ids.len() as f64 / (prefill_ms / 1000.0);

    let mut base_ids = Vec::with_capacity(128);
    let t_dec = Instant::now();
    let mut pos = prompt_ids.len();
    for _ in 0..128 {
        if eng.cfg.is_eos(next) { break; }
        base_ids.push(next);
        next = eng.forward_token(next, pos, true)?;
        pos += 1;
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = base_ids.len() as f64 / (decode_ms / 1000.0);
    let text = tok.decode(&base_ids, true)?;

    println!("\n=== Sinter CUDA Qwen4-35B-A3B Phase 4 Benchmark ===");
    println!("  GPU:          {} (sm_{}{}, {} SMs, {} MB VRAM)", eng.ctx.summary.name, eng.ctx.summary.compute_major, eng.ctx.summary.compute_minor, eng.ctx.summary.sm_count, eng.ctx.summary.total_vram_mb);
    println!("  Weights VRAM: {:.2} GB (PLE mmap on host = 0 GB VRAM)", eng.weight_bytes as f64 / 1e9);
    println!("  Prefill:      {} tok in {:.1} ms ({:.1} tok/s)", prompt_ids.len(), prefill_ms, prefill_tok_s);
    println!("  Baseline B=1: {} tok in {:.1} ms ({:.1} tok/s, {:.2} ms/tok)", base_ids.len(), decode_ms, decode_tok_s, decode_ms / base_ids.len().max(1) as f64);

    // 2. DFlash2 Speculative Decode benchmark + greedy token-for-token parity check!
    if let Some(df_dir) = dflash_path {
        let mut df = Dflash2CudaState::load(
            &eng.ctx,
            &df_dir,
            &eng.cfg,
            eng.embed_q4_ptrs(),
            eng.lm_head_q4_ptrs(),
        )?;
        eng.set_df_tap_layers(Some(df.cfg.tap_layers_u32()));
        eng.warmup_spec_graphs(Some(df.cfg.tap_layers_u32()))?;
        df.reset()?;
        df.prepare_vocab(&prompt_ids, &eng.cfg.eos_token_ids);

        // 2a. Prose prompt (adaptive Bellman verify-width + cooldown DFlash2 + greedy exact match!)
        let mut df_ctrl = CudaDflashController::for_cuda_device(&eng.ctx.summary.name, eng.ctx.summary.sm_count);
        let mut cur_tok = eng.forward_tokens_with_taps(
            &prompt_ids,
            0,
            true,
            |ctx, taps, nr, p0| df.commit_taps(ctx, taps, 0, nr, p0 as u32),
        )?;
        let mut spec_ids = Vec::with_capacity(128);
        let mut sp_pos = prompt_ids.len();
        let mut verify_rounds = 0usize;
        let mut verify_b_sum = 0usize;
        let mut probe_b1_rounds = 0usize;
        let mut skip_b1_rounds = 0usize;
        let mut draft_calls = 0usize;
        let mut total_draft_ms = 0.0f64;
        let mut total_verify_ms = 0.0f64;
        let mut total_commit_ms = 0.0f64;

        let t_spec = Instant::now();
        while spec_ids.len() < 128 {
            if eng.cfg.is_eos(cur_tok) { break; }
            spec_ids.push(cur_tok);
            let rem = 128usize.saturating_sub(spec_ids.len());
            if rem == 0 { break; }
            let max_d = (QWEN4_CUDA_MAX_SPEC_B - 1).min(rem);
            if !df_ctrl.should_draft() {
                let tb1 = Instant::now();
                let next_b1 = eng.forward_token(cur_tok, sp_pos, true)?;
                df.commit_taps(&eng.ctx, eng.df_taps_buf(), 0, 1, sp_pos as u32)?;
                df.observe_tokens(&[cur_tok]);
                df_ctrl.observe_b1(tb1.elapsed().as_secs_f64() * 1000.0, 0.0, false);
                sp_pos += 1;
                skip_b1_rounds += 1;
                cur_tok = next_b1;
                continue;
            }
            let (drafts, confs) = df.draft_with_conf(&eng.ctx, cur_tok, sp_pos as u32, None)?;
            let step_draft_ms = df.last_draft_ms;
            total_draft_ms += step_draft_ms;
            draft_calls += 1;
            let mut eff_k = 0usize;
            while eff_k < max_d.min(drafts.len()) && !eng.cfg.is_eos(drafts[eff_k]) {
                eff_k += 1;
            }
            let k_use = df_ctrl.choose_k(&confs[..eff_k], eff_k);
            if k_use == 0 {
                let tb1 = Instant::now();
                let next_b1 = eng.forward_token(cur_tok, sp_pos, true)?;
                df.commit_taps(&eng.ctx, eng.df_taps_buf(), 0, 1, sp_pos as u32)?;
                df.observe_tokens(&[cur_tok]);
                df_ctrl.observe_b1(tb1.elapsed().as_secs_f64() * 1000.0, step_draft_ms, true);
                sp_pos += 1;
                probe_b1_rounds += 1;
                cur_tok = next_b1;
                continue;
            }
            let mut cand = Vec::with_capacity(1 + k_use);
            cand.push(cur_tok);
            cand.extend_from_slice(&drafts[..k_use]);
            let tv = Instant::now();
            let argm = eng.verify_spec_linear(&cand, sp_pos)?;
            let step_verify_ms = tv.elapsed().as_secs_f64() * 1000.0;
            total_verify_ms += step_verify_ms;
            verify_rounds += 1;
            verify_b_sum += cand.len();

            let mut n_acc = 0usize;
            let mut next_after = None;
            for (di, &dt) in cand[1..].iter().enumerate() {
                if argm[di] == dt {
                    n_acc += 1;
                } else {
                    next_after = Some(argm[di]);
                    break;
                }
            }
            let final_next = next_after.unwrap_or(argm[n_acc]);
            let tc = Instant::now();
            let n_commit = 1 + n_acc;
            eng.commit_spec_linear(&cand[..n_commit], sp_pos)?;
            df.commit_taps(&eng.ctx, eng.df_taps_buf(), 0, n_commit, sp_pos as u32)?;
            df.observe_tokens(&cand[..n_commit]);
            let step_commit_ms = tc.elapsed().as_secs_f64() * 1000.0;
            total_commit_ms += step_commit_ms;
            df_ctrl.observe_verify(k_use, n_acc, &confs[..k_use], step_draft_ms, step_verify_ms, step_commit_ms);
            sp_pos += n_commit;

            for &atok in &cand[1..n_commit] {
                if eng.cfg.is_eos(atok) || spec_ids.len() >= 128 { break; }
                spec_ids.push(atok);
            }
            cur_tok = final_next;
        }
        let spec_ms = t_spec.elapsed().as_secs_f64() * 1000.0;
        let spec_tok_s = spec_ids.len() as f64 / (spec_ms / 1000.0);
        let b1_rounds = probe_b1_rounds + skip_b1_rounds;
        let al = spec_ids.len() as f64 / (verify_rounds + b1_rounds).max(1) as f64;
        let avg_b = verify_b_sum as f64 / verify_rounds.max(1) as f64;
        let exact_match = spec_ids == base_ids;
        let first_diff = spec_ids.iter().zip(base_ids.iter()).position(|(a, b)| a != b);
        println!(
            "  DFlash2 Prose: {} tok in {:.1} ms ({:.1} tok/s, {:.2}x vs B=1) | AL={:.2} (verify={verify_rounds} avgB={avg_b:.2} probe_b1={probe_b1_rounds} skip_b1={skip_b1_rounds}) | draft={:.2}ms verify={:.2}ms commit={:.2}ms cal={:.2} | greedy_exact={exact_match} (first_diff={first_diff:?})",
            spec_ids.len(), spec_ms, spec_tok_s, spec_tok_s / decode_tok_s.max(1e-6),
            al,
            total_draft_ms / draft_calls.max(1) as f64,
            total_verify_ms / verify_rounds.max(1) as f64,
            total_commit_ms / verify_rounds.max(1) as f64,
            df_ctrl.conf_cal(),
        );

        // 2b. Coding/Refactoring prompt (DFlash2 + PromptLookup hybrid!)
        df_ctrl.reset_for_request();
        let code_msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(json!("Refactor this Rust function to add `max_retries: usize` and return `Result<String, String>` while keeping the exact struct and field names:\n```rust\npub struct HttpConfig {\n    pub endpoint_url: String,\n    pub timeout_ms: u64,\n    pub auth_bearer_token: Option<String>,\n    pub user_agent: String,\n}\n\npub fn build_request_headers(cfg: &HttpConfig) -> Vec<(String, String)> {\n    let mut headers = Vec::new();\n    headers.push((\"User-Agent\".to_string(), cfg.user_agent.clone()));\n    headers.push((\"Accept\".to_string(), \"application/json\".to_string()));\n    if let Some(ref token) = cfg.auth_bearer_token {\n        headers.push((\"Authorization\".to_string(), format!(\"Bearer {token}\")));\n    }\n    headers\n}\n```")),
            tool_calls: None,
            reasoning_content: None,
            cache_control: None,
        }];
        let code_prompt = apply_chat_template(
            chat_format,
            &code_msgs,
            None,
            &ChatTemplateOptions {
                add_generation_prompt: true,
                enable_thinking: false,
                preserve_thinking: false,
                continue_final_message: false,
            },
        )?;
        let code_ids = tok.encode(&code_prompt)?;
        df.reset()?;
        df.prepare_vocab(&code_ids, &eng.cfg.eos_token_ids);
        let mut c_tok = eng.forward_tokens_with_taps(
            &code_ids,
            0,
            true,
            |ctx, taps, nr, p0| df.commit_taps(ctx, taps, 0, nr, p0 as u32),
        )?;
        let mut c_out = Vec::with_capacity(192);
        let mut c_pos = code_ids.len();
        let mut c_drafter = RequestDrafter::new(&code_ids);
        let c_sess = SessionNgramBank::new();
        let mut c_dbuf = Vec::with_capacity(8);
        let mut c_confs = Vec::with_capacity(8);
        let mut c_rounds = 0usize;
        let mut c_ng_rounds = 0usize;
        let mut c_df_rounds = 0usize;
        let mut c_probe_b1 = 0usize;
        let mut c_skip_b1 = 0usize;
        let mut c_ver_b_sum = 0usize;
        let mut c_ver_ms = 0.0f64;
        let t_code = Instant::now();
        while c_out.len() < 192 {
            if eng.cfg.is_eos(c_tok) { break; }
            c_out.push(c_tok);
            c_drafter.push_token(c_tok);
            let rem = 192usize.saturating_sub(c_out.len());
            if rem == 0 { break; }
            let max_d = (QWEN4_CUDA_MAX_SPEC_B - 1).min(rem);
            c_dbuf.clear();
            c_confs.clear();
            let mut used_df = false;
            let mut step_df_ms = 0.0f64;
            let n_ng = c_drafter.propose(&c_sess, max_d, true, &eng.cfg.eos_token_ids, &mut c_dbuf);
            if n_ng == 0 && df_ctrl.should_draft() {
                let (drafts, confs) = df.draft_with_conf(&eng.ctx, c_tok, c_pos as u32, None)?;
                used_df = true;
                step_df_ms = df.last_draft_ms;
                let mut eff_k = 0usize;
                while eff_k < max_d.min(drafts.len()) && !eng.cfg.is_eos(drafts[eff_k]) {
                    eff_k += 1;
                }
                let k_use = df_ctrl.choose_k(&confs[..eff_k], eff_k);
                if k_use > 0 {
                    c_dbuf.extend_from_slice(&drafts[..k_use]);
                    c_confs.extend_from_slice(&confs[..k_use]);
                }
            }
            if c_dbuf.is_empty() {
                let tb1 = Instant::now();
                let nxt = eng.forward_token(c_tok, c_pos, true)?;
                df.commit_taps(&eng.ctx, eng.df_taps_buf(), 0, 1, c_pos as u32)?;
                df.observe_tokens(&[c_tok]);
                df_ctrl.observe_b1(tb1.elapsed().as_secs_f64() * 1000.0, step_df_ms, used_df);
                if used_df { c_probe_b1 += 1; } else { c_skip_b1 += 1; }
                c_pos += 1;
                c_rounds += 1;
                c_tok = nxt;
                continue;
            }
            let k_use = c_dbuf.len();
            let mut cand = Vec::with_capacity(1 + k_use);
            cand.push(c_tok);
            cand.extend_from_slice(&c_dbuf);
            let tv = Instant::now();
            let argm = eng.verify_spec_linear(&cand, c_pos)?;
            let step_ver_ms = tv.elapsed().as_secs_f64() * 1000.0;
            c_ver_ms += step_ver_ms;
            c_ver_b_sum += cand.len();
            if used_df { c_df_rounds += 1; } else { c_ng_rounds += 1; }
            c_rounds += 1;
            let mut n_acc = 0usize;
            let mut next_after = None;
            for (di, &dt) in cand[1..].iter().enumerate() {
                if argm[di] == dt { n_acc += 1; } else { next_after = Some(argm[di]); break; }
            }
            if n_ng > 0 {
                c_drafter.record_outcome(k_use, n_acc);
            }
            let final_next = next_after.unwrap_or(argm[n_acc]);
            let tc = Instant::now();
            let n_commit = 1 + n_acc;
            eng.commit_spec_linear(&cand[..n_commit], c_pos)?;
            df.commit_taps(&eng.ctx, eng.df_taps_buf(), 0, n_commit, c_pos as u32)?;
            df.observe_tokens(&cand[..n_commit]);
            let step_com_ms = tc.elapsed().as_secs_f64() * 1000.0;
            if used_df {
                df_ctrl.observe_verify(k_use, n_acc, &c_confs, step_df_ms, step_ver_ms, step_com_ms);
            } else {
                df_ctrl.observe_lookup_verify(k_use, n_acc, step_ver_ms, step_com_ms);
            }
            c_pos += n_commit;
            for &atok in &cand[1..n_commit] {
                if eng.cfg.is_eos(atok) || c_out.len() >= 192 { break; }
                c_out.push(atok);
                c_drafter.push_token(atok);
            }
            c_tok = final_next;
        }
        let code_ms = t_code.elapsed().as_secs_f64() * 1000.0;
        let code_tok_s = c_out.len() as f64 / (code_ms / 1000.0);
        let c_ver_tot = (c_ng_rounds + c_df_rounds).max(1);
        println!(
            "  DFlash2+Ngram Code: {} tok in {:.1} ms ({:.1} tok/s, {:.2}x vs B=1) | AL={:.2} (ng={c_ng_rounds} df={c_df_rounds} avgB={:.2} probe_b1={c_probe_b1} skip_b1={c_skip_b1}) | verify={:.2}ms cal={:.2}",
            c_out.len(), code_ms, code_tok_s, code_tok_s / decode_tok_s.max(1e-6),
            c_out.len() as f64 / c_rounds.max(1) as f64,
            c_ver_b_sum as f64 / c_ver_tot as f64,
            c_ver_ms / c_ver_tot as f64,
            df_ctrl.conf_cal(),
        );
        eng.set_df_tap_layers(None);
    }

    // 3. Multi-Slot Single-Pass Batched Decode benchmark (B=2 and B=4)!
    for batch_n in [2usize, 4usize] {
        let mut toks = Vec::with_capacity(batch_n);
        for s in 0..batch_n {
            eng.ensure_slot(s)?;
            eng.reset_slot(s)?;
            let t0 = eng.forward_tokens_slot(s, &prompt_ids, 0, true)?;
            toks.push(t0);
        }
        let steps = 64usize;
        let t_ms = Instant::now();
        for _ in 0..steps {
            let pairs: Vec<(usize, u32)> = (0..batch_n).map(|s| (s, toks[s])).collect();
            toks = eng.step_decode_multi_slot(&pairs)?;
        }
        let ms = t_ms.elapsed().as_secs_f64() * 1000.0;
        let agg = (steps * batch_n) as f64 / (ms / 1000.0);
        let per_u = steps as f64 / (ms / 1000.0);
        println!(
            "  Multi-Slot B={batch_n}: {} steps ({} tok) in {:.1} ms | {:.1} tok/s aggregate ({:.1} tok/s/user, {:.2} ms/step)",
            steps, steps * batch_n, ms, agg, per_u, ms / steps as f64
        );
    }

    // 4. Long-prompt Tensor Core WMMA prefill benchmark (2,560 tokens -> QSA > 2048!)
    let long_len = 2560usize.min(max_seq.saturating_sub(16));
    if long_len >= 512 {
        let mut long_ids = Vec::with_capacity(long_len);
        while long_ids.len() < long_len {
            long_ids.extend_from_slice(&prompt_ids);
        }
        long_ids.truncate(long_len);
        let t_long = Instant::now();
        let _ = eng.forward_tokens(&long_ids, 0, true)?;
        let long_ms = t_long.elapsed().as_secs_f64() * 1000.0;
        let long_tok_s = long_len as f64 / (long_ms / 1000.0);
        println!(
            "  Long Prefill: {} tok in {:.1} ms ({:.1} tok/s, QSA={})",
            long_len, long_ms, long_tok_s, long_len > eng.cfg.indexer_budget
        );
    }
    println!("  Sample out:\n{}", text.trim());
    Ok(())
}

#[cfg(test)]
mod cuda_effort_tests {
    use super::*;

    #[test]
    fn cuda_resolve_enable_thinking_handles_all_effort_aliases() {
        assert!(!resolve_enable_thinking(Some("none"), None, true));
        assert!(!resolve_enable_thinking(Some("minimal"), None, true));
        assert!(!resolve_enable_thinking(Some("off"), None, true));
        assert!(resolve_enable_thinking(Some("low"), None, false));
        assert!(resolve_enable_thinking(Some("medium"), None, false));
        assert!(resolve_enable_thinking(Some("high"), None, false));
        assert!(resolve_enable_thinking(Some("xhigh"), None, false));
        assert!(!resolve_enable_thinking(None, None, false));
        assert!(resolve_enable_thinking(None, None, true));
    }

    #[test]
    fn cuda_binary_effort_capabilities_match_runtime_behavior() {
        let thinking = crate::config::model_effort_capabilities_binary(true);
        assert!(thinking.supports_reasoning_effort);
        assert!(!thinking.supports_thinking_budget);
        assert_eq!(thinking.supported_efforts, &["none", "high"]);
        assert_eq!(thinking.default_effort, Some("high"));

        let non_thinking = crate::config::model_effort_capabilities_binary(false);
        assert!(!non_thinking.supports_reasoning_effort);
        assert!(!non_thinking.supports_thinking_budget);
        assert!(non_thinking.supported_efforts.is_empty());
        assert_eq!(non_thinking.default_effort, None);
    }

    #[test]
    fn cuda_chat_req_parses_stream_options_and_timings_contract() {
        let req_default: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        }))
        .unwrap();
        assert!(!req_default.stream_options.map(|o| o.include_usage).unwrap_or(false));

        let req_usage: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": { "include_usage": true }
        }))
        .unwrap();
        assert!(req_usage.stream_options.map(|o| o.include_usage).unwrap_or(false));

        let timings = CompletionTimings::new(15.5, 110.0, 4, 3);
        let chunk = chat_stream_final_chunk("chatcmpl-cuda-1", 1, "qwen4", None, "stop", timings);
        assert_eq!(chunk["timings"]["ttft_ms"], json!(15.5));
        assert_eq!(chunk["timings"]["decode_tok_s"], json!(110.0));
        assert_eq!(chunk["timings"]["spec_drafted"], json!(4));
        assert_eq!(chunk["timings"]["spec_accepted"], json!(3));
        assert!(chunk.get("usage").is_none());
    }
}
