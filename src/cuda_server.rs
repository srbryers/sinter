//! OpenAI-compatible HTTP/SSE server for Sinter CUDA on Linux/NVIDIA GPUs.
//!
//! Serves `/v1/models`, `/v1/chat/completions` (streaming SSE & non-streaming, with
//! automatic multi-turn prefix cache reuse and `prompt_tokens_details.cached_tokens`),
//! and `/health` using the exact same `axum`, `tokenizer`, and `sampler` stack as macOS.

#![cfg(not(target_os = "macos"))]

use std::collections::VecDeque;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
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

use crate::config::{ModelFamily, detect_model_family};
use crate::cuda::CudaDeviceSummary;
use crate::cuda_dense::{CudaKvSnapshot, DenseCudaEngine};
use crate::cuda_qwen4::{Qwen4CudaEngine, Qwen4CudaSnapshot};
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::{
    ChatFormat, ChatMessage, ChatTemplateOptions, QwenTokenizer, StreamTextSplitter,
    apply_chat_template, detect_chat_format, detect_thinking_default,
};

const MAX_RAM_PREFIX_SLOTS: usize = 16;

enum CudaEngine {
    Dense(DenseCudaEngine),
    Qwen4(Qwen4CudaEngine),
}

enum CudaPrefixSnap {
    Dense(CudaKvSnapshot),
    Qwen4(Qwen4CudaSnapshot),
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

    fn is_eos(&self, tok: u32) -> bool {
        match self {
            Self::Dense(e) => e.cfg.is_eos(tok),
            Self::Qwen4(e) => e.cfg.is_eos(tok),
        }
    }

    fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize, compute_logits: bool) -> Result<u32, String> {
        match self {
            Self::Dense(e) => e.forward_tokens(tokens, start_pos, compute_logits),
            Self::Qwen4(e) => e.forward_tokens(tokens, start_pos, compute_logits),
        }
    }

    fn read_logits(&self) -> Result<Vec<f32>, String> {
        match self {
            Self::Dense(e) => e.read_logits(),
            Self::Qwen4(e) => e.read_logits(),
        }
    }

    fn snapshot(&self, tokens: &[u32]) -> Result<CudaPrefixSnap, String> {
        match self {
            Self::Dense(e) => Ok(CudaPrefixSnap::Dense(e.snapshot_kv(tokens)?)),
            Self::Qwen4(e) => Ok(CudaPrefixSnap::Qwen4(e.snapshot_state(tokens)?)),
        }
    }

    fn restore_best(&mut self, cache: &VecDeque<CudaPrefixSnap>, prompt_tokens: &[u32]) -> Result<usize, String> {
        let prompt_len = prompt_tokens.len();
        match self {
            Self::Dense(e) => {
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
                    Ok(lcp)
                } else {
                    Ok(0)
                }
            }
            Self::Qwen4(e) => {
                // Recurrent DeltaNet + PLE requires exact prefix boundary match (`snap.tokens` is a strict prefix)
                let mut best: Option<(usize, &Qwen4CudaSnapshot)> = None;
                for item in cache.iter() {
                    if let CudaPrefixSnap::Qwen4(snap) = item {
                        let n = snap.tokens.len();
                        if n >= 64 && n < prompt_len && prompt_tokens[..n] == snap.tokens[..] {
                            if best.map(|(b, _)| n > b).unwrap_or(true) {
                                best = Some((n, snap));
                            }
                        }
                    }
                }
                if let Some((n, snap)) = best {
                    e.restore_state(snap)?;
                    Ok(n)
                } else {
                    Ok(0)
                }
            }
        }
    }
}

struct CudaServerState {
    model_id: String,
    engine: Mutex<CudaEngine>,
    tokenizer: QwenTokenizer,
    chat_format: ChatFormat,
    default_thinking: bool,
    prefix_cache: Mutex<VecDeque<CudaPrefixSnap>>,
}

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
    stream: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn resolve_enable_thinking(req: &ChatCompletionReq, default_thinking: bool) -> bool {
    if let Some(ref eff) = req.reasoning_effort {
        let low = eff.trim().to_ascii_lowercase();
        if low == "none" || low == "off" || low == "disabled" {
            return false;
        }
        if low == "low" || low == "medium" || low == "high" {
            return true;
        }
    }
    if let Some(ref kw) = req.chat_template_kwargs {
        if let Some(b) = kw.get("enable_thinking").and_then(|v| v.as_bool()) {
            return b;
        }
    }
    default_thinking
}

async fn handle_health() -> Json<Value> {
    Json(json!({ "status": "ok", "backend": "cuda", "version": env!("CARGO_PKG_VERSION") }))
}

async fn handle_models(State(st): State<Arc<CudaServerState>>) -> Json<Value> {
    let eng = st.engine.lock().unwrap();
    let dev = eng.device_summary();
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
                "max_batch": 1,
                "supports_reasoning_effort": true,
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

async fn handle_chat_completions(
    State(st): State<Arc<CudaServerState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let enable_thinking = resolve_enable_thinking(&req, st.default_thinking);
    let tpl_opts = ChatTemplateOptions {
        add_generation_prompt: true,
        enable_thinking,
        preserve_thinking: false,
        continue_final_message: false,
    };
    let prompt_text = match apply_chat_template(
        st.chat_format,
        &req.messages,
        req.tools.as_deref(),
        &tpl_opts,
    ) {
        Ok(s) => s,
        Err(e) => return (StatusCode::BAD_REQUEST, format!("chat template failed: {e}")).into_response(),
    };
    let prompt_tokens = match st.tokenizer.encode(&prompt_text) {
        Ok(t) if !t.is_empty() => t,
        Ok(_) => return (StatusCode::BAD_REQUEST, "empty prompt").into_response(),
        Err(e) => return (StatusCode::BAD_REQUEST, format!("tokenize failed: {e}")).into_response(),
    };

    let max_tokens = req.max_tokens.unwrap_or(512).clamp(1, 8192);
    let temp = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    let top_k = req.top_k.unwrap_or(40);
    let pres_pen = req.presence_penalty.unwrap_or(0.0);
    let is_stream = req.stream.unwrap_or(false);
    let model_name = req.model.clone().unwrap_or_else(|| st.model_id.clone());
    let req_id = format!("chatcmpl-cuda-{}", unix_secs());

    if !is_stream {
        let st_bg = st.clone();
        let res = tokio::task::spawn_blocking(move || {
            run_generation_sync(
                &st_bg,
                &prompt_tokens,
                max_tokens,
                enable_thinking,
                req.tools.is_some(),
                SamplingParams {
                    temperature: temp,
                    top_p,
                    top_k,
                    min_p: 0.0,
                    presence_penalty: pres_pen,
                    repetition_penalty: 1.0,
                    seed: None,
                },
                None,
            )
        })
        .await;

        return match res {
            Ok(Ok((content, reasoning, prompt_toks, cached_toks, comp_toks))) => {
                let mut msg = json!({
                    "role": "assistant",
                    "content": content,
                });
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = json!(reasoning);
                }
                Json(json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": unix_secs(),
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                        "prompt_tokens_details": { "cached_tokens": cached_toks }
                    }
                }))
                .into_response()
            }
            Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
            Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        };
    }

    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let st_bg = st.clone();
    let has_tools = req.tools.is_some();
    let model_clone = model_name.clone();
    let req_id_clone = req_id.clone();

    tokio::task::spawn_blocking(move || {
        let created = unix_secs();
        let mut emit = |content: &str, reasoning: &str| {
            let mut delta = serde_json::Map::new();
            if !content.is_empty() {
                delta.insert("content".to_string(), json!(content));
            }
            if !reasoning.is_empty() {
                delta.insert("reasoning_content".to_string(), json!(reasoning));
            }
            if delta.is_empty() {
                return;
            }
            let chunk = json!({
                "id": req_id_clone,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_clone,
                "choices": [{
                    "index": 0,
                    "delta": Value::Object(delta),
                    "finish_reason": Value::Null
                }]
            });
            let _ = tx.send(Ok(Event::default().data(chunk.to_string())));
        };

        match run_generation_sync(
            &st_bg,
            &prompt_tokens,
            max_tokens,
            enable_thinking,
            has_tools,
            SamplingParams {
                temperature: temp,
                top_p,
                top_k,
                min_p: 0.0,
                presence_penalty: pres_pen,
                repetition_penalty: 1.0,
                seed: None,
            },
            Some(&mut emit),
        ) {
            Ok((_, _, prompt_toks, cached_toks, comp_toks)) => {
                let done_chunk = json!({
                    "id": req_id_clone,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_clone,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                        "prompt_tokens_details": { "cached_tokens": cached_toks }
                    }
                });
                let _ = tx.send(Ok(Event::default().data(done_chunk.to_string())));
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
            }
            Err(e) => {
                let err_chunk = json!({ "error": { "message": e } });
                let _ = tx.send(Ok(Event::default().data(err_chunk.to_string())));
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
            }
        }
    });

    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn run_generation_sync(
    st: &CudaServerState,
    prompt_tokens: &[u32],
    max_tokens: usize,
    enable_thinking: bool,
    has_tools: bool,
    sampling: SamplingParams,
    mut on_delta: Option<&mut dyn FnMut(&str, &str)>,
) -> Result<(String, String, usize, usize, usize), String> {
    let mut eng = st.engine.lock().unwrap();
    let prompt_len = prompt_tokens.len();

    // Match longest cached prefix in RAM (arbitrary prefix for Dense; exact boundary for hybrid Qwen4)
    let cached_len = {
        let cache = st.prefix_cache.lock().unwrap();
        eng.restore_best(&cache, prompt_tokens)?
    };

    // For hybrid recurrent models (Qwen4), snapshot at the last `<|im_end|>` message boundary
    // BEFORE `<|im_start|>assistant\n<think>...` so Turn 2+ matches cleanly even when thinking tags differ.
    let mut cur_pos = cached_len;
    if matches!(*eng, CudaEngine::Qwen4(_)) {
        if let Some(im_end) = st.tokenizer.token_to_id("<|im_end|>") {
            if let Some(last_end) = prompt_tokens[..prompt_len.saturating_sub(1)]
                .iter()
                .rposition(|&t| t == im_end)
            {
                let boundary = last_end + 1;
                if boundary > cur_pos && boundary >= 64 {
                    let _ = eng.forward_tokens(&prompt_tokens[cur_pos..boundary], cur_pos, false)?;
                    if let Ok(snap) = eng.snapshot(&prompt_tokens[..boundary]) {
                        let mut cache = st.prefix_cache.lock().unwrap();
                        if cache.len() >= MAX_RAM_PREFIX_SLOTS {
                            cache.pop_front();
                        }
                        cache.push_back(snap);
                    }
                    cur_pos = boundary;
                }
            }
        }
    }

    // Prefill uncached suffix (computing logits on final prompt token)
    let suffix = &prompt_tokens[cur_pos..];
    let first_argmax = eng.forward_tokens(suffix, cur_pos, true)?;

    // Save prefix snapshot of the full prompt (for identical re-runs or Dense partial-prefix matches)
    if prompt_len >= 128 {
        if let Ok(snap) = eng.snapshot(&prompt_tokens[..prompt_len]) {
            let mut cache = st.prefix_cache.lock().unwrap();
            if cache.len() >= MAX_RAM_PREFIX_SLOTS {
                cache.pop_front();
            }
            cache.push_back(snap);
        }
    }

    let mut splitter = StreamTextSplitter::new_with_tools(enable_thinking, has_tools);
    let mut full_content = String::new();
    let mut full_reasoning = String::new();
    let mut sampler = Sampler::new(sampling);
    let mut generated_ids: Vec<u32> = Vec::with_capacity(max_tokens);

    let mut next_tok = if sampler.is_greedy() {
        first_argmax
    } else {
        let logits = eng.read_logits()?;
        sampler.sample(&logits, first_argmax, &generated_ids)
    };

    let mut generated = 0usize;
    let mut pos = prompt_len;
    let mut all_tokens = prompt_tokens.to_vec();

    while generated < max_tokens {
        if eng.is_eos(next_tok) {
            break;
        }
        generated += 1;
        generated_ids.push(next_tok);
        all_tokens.push(next_tok);
        let (rc, cc) = splitter.push(&st.tokenizer, next_tok);
        if !cc.is_empty() {
            full_content.push_str(&cc);
        }
        if !rc.is_empty() {
            full_reasoning.push_str(&rc);
        }
        if let Some(ref mut cb) = on_delta {
            if !cc.is_empty() || !rc.is_empty() {
                cb(&cc, &rc);
            }
        }
        if generated >= max_tokens || pos + 1 >= eng.max_seq() {
            break;
        }
        let argmax = eng.forward_tokens(&[next_tok], pos, true)?;
        pos += 1;
        next_tok = if sampler.is_greedy() {
            argmax
        } else {
            let logits = eng.read_logits()?;
            sampler.sample(&logits, argmax, &generated_ids)
        };
    }

    let (rc_tail, cc_tail) = splitter.flush();
    if !cc_tail.is_empty() {
        full_content.push_str(&cc_tail);
    }
    if !rc_tail.is_empty() {
        full_reasoning.push_str(&rc_tail);
    }
    if let Some(ref mut cb) = on_delta {
        if !cc_tail.is_empty() || !rc_tail.is_empty() {
            cb(&cc_tail, &rc_tail);
        }
    }

    // Cache full turn (prompt + assistant reply) so Turn 2+ gets an immediate prefix hit!
    if all_tokens.len() >= 128 && all_tokens.len() < eng.max_seq() {
        if let Ok(snap) = eng.snapshot(&all_tokens) {
            let mut cache = st.prefix_cache.lock().unwrap();
            if cache.len() >= MAX_RAM_PREFIX_SLOTS {
                cache.pop_front();
            }
            cache.push_back(snap);
        }
    }

    Ok((full_content, full_reasoning, prompt_len, cached_len, generated))
}

pub fn run_cuda_server(
    model_path: PathBuf,
    model_id: String,
    host: String,
    port: u16,
    max_seq: usize,
) -> Result<(), String> {
    let tokenizer = QwenTokenizer::load(&model_path)?;
    let chat_format = detect_chat_format(&model_path);
    let default_thinking = detect_thinking_default(&model_path, chat_format);
    let engine = CudaEngine::load(&model_path, max_seq)?;
    let dev_name = engine.device_summary().name.clone();

    let state = Arc::new(CudaServerState {
        model_id: model_id.clone(),
        engine: Mutex::new(engine),
        tokenizer,
        chat_format,
        default_thinking,
        prefix_cache: Mutex::new(VecDeque::new()),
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
            .with_state(state);

        let addr = format!("{host}:{port}");
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .map_err(|e| format!("bind {addr}: {e}"))?;
        eprintln!(
            "[sinter-cuda] Listening on http://{addr} | model={model_id} | GPU={dev_name} | max_seq={max_seq}"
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

    // Warmup 1 token
    let _ = eng.forward_tokens(&prompt_ids[..1], 0, true)?;

    let t_pre = Instant::now();
    let mut next = eng.forward_tokens(&prompt_ids, 0, true)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_s = prompt_ids.len() as f64 / (prefill_ms / 1000.0);

    let mut out_ids = Vec::with_capacity(128);
    let t_dec = Instant::now();
    let mut pos = prompt_ids.len();
    for _ in 0..128 {
        if eng.cfg.is_eos(next) {
            break;
        }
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

pub fn run_cuda_bench_qwen4(model_path: Option<PathBuf>, max_seq: usize) -> Result<(), String> {
    crate::cuda_qwen4::verify_qwen4_cuda_parity()?;
    println!("[PASS] Qwen4 CUDA synthetic parity (HCx4 + PLE + DeltaNet + Full GQA + 32E MoE + LM Head)");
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

    // Warmup 1 token + reset
    let _ = eng.forward_tokens(&prompt_ids[..1], 0, true)?;

    let t_pre = Instant::now();
    let mut next = eng.forward_tokens(&prompt_ids, 0, true)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_s = prompt_ids.len() as f64 / (prefill_ms / 1000.0);

    let mut out_ids = Vec::with_capacity(128);
    let t_dec = Instant::now();
    let mut pos = prompt_ids.len();
    for _ in 0..128 {
        if eng.cfg.is_eos(next) {
            break;
        }
        out_ids.push(next);
        next = eng.forward_token(next, pos, true)?;
        pos += 1;
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = out_ids.len() as f64 / (decode_ms / 1000.0);
    let text = tok.decode(&out_ids, true)?;

    println!("\n=== Sinter CUDA Qwen4-35B-A3B Persistent Megakernel Benchmark ===");
    println!("  GPU:          {} (sm_{}{}, {} SMs)", eng.ctx.summary.name, eng.ctx.summary.compute_major, eng.ctx.summary.compute_minor, eng.ctx.summary.sm_count);
    println!("  Weights VRAM: {:.2} GB (PLE mmap on host = 0 GB VRAM)", eng.weight_bytes as f64 / 1e9);
    println!("  Prefill:      {} tok in {:.1} ms ({:.1} tok/s)", prompt_ids.len(), prefill_ms, prefill_tok_s);
    println!("  Decode:       {} tok in {:.1} ms ({:.1} tok/s, {:.2} ms/tok)", out_ids.len(), decode_ms, decode_tok_s, decode_ms / out_ids.len().max(1) as f64);
    println!("  Sample out:\n{}", text.trim());
    Ok(())
}
