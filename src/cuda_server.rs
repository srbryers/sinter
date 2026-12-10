//! OpenAI-compatible HTTP/SSE server for Sinter CUDA on Linux/NVIDIA GPUs.
//!
//! Serves `/v1/models`, `/v1/chat/completions` (streaming SSE & non-streaming, with
//! automatic multi-turn prefix cache reuse and `prompt_tokens_details.cached_tokens`),
//! and `/health` using the exact same `axum`, `tokenizer`, and `sampler` stack as macOS.

#![cfg(not(target_os = "macos"))]

use std::collections::{HashMap, VecDeque};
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
use crate::schema_guard::ToolCallGuard;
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
    frequency_penalty: Option<f32>,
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
    let is_qwen4 = st.engine.lock().unwrap().is_qwen4();
    let pres_pen = req.presence_penalty.unwrap_or_else(|| {
        if is_qwen4 && temp > 0.0 { 1.5 } else { 0.0 }
    });
    let freq_pen = req.frequency_penalty.unwrap_or(0.0);
    let is_stream = req.stream.unwrap_or(false);
    let model_name = req.model.clone().unwrap_or_else(|| st.model_id.clone());
    let req_id = format!("chatcmpl-cuda-{}", unix_secs());
    let tools_vec = req.tools.clone();
    let tool_param_types = tools_vec.as_deref().map(extract_cuda_tool_param_types).unwrap_or_default();

    if !is_stream {
        let st_bg = st.clone();
        let tools_for_guard = tools_vec.clone();
        let res = tokio::task::spawn_blocking(move || {
            run_generation_sync(
                &st_bg,
                &prompt_tokens,
                max_tokens,
                enable_thinking,
                tools_for_guard.as_deref(),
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
                None,
            )
        })
        .await;

        return match res {
            Ok(Ok(gen_out)) => {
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
                    "usage": {
                        "prompt_tokens": gen_out.prompt_tokens,
                        "completion_tokens": gen_out.completion_tokens,
                        "total_tokens": gen_out.prompt_tokens + gen_out.completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": gen_out.cached_tokens }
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
    let tools_for_guard = tools_vec.clone();
    let has_tools = tools_vec.is_some();
    let model_clone = model_name.clone();
    let req_id_clone = req_id.clone();

    tokio::task::spawn_blocking(move || {
        let created = unix_secs();
        let mut tc_parser = if has_tools {
            Some(CudaToolCallStreamParser::new(&req_id_clone, tool_param_types))
        } else {
            None
        };
        let send_content_delta = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, content: &str, reasoning: &str| {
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
        let send_tool_delta = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, tc: &CudaParsedToolCall| {
            let tc_chunk = json!({
                "id": req_id_clone,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_clone,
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
            let _ = tx.send(Ok(Event::default().data(tc_chunk.to_string())));
        };
        let mut emit = |content: &str, reasoning: &str| {
            if let Some(ref mut parser) = tc_parser {
                if !reasoning.is_empty() {
                    send_content_delta(&tx, "", reasoning);
                }
                if !content.is_empty() {
                    let (c_out, tcs) = parser.push(content);
                    if !c_out.is_empty() {
                        send_content_delta(&tx, &c_out, "");
                    }
                    for tc in &tcs {
                        send_tool_delta(&tx, tc);
                    }
                }
            } else {
                send_content_delta(&tx, content, reasoning);
            }
        };

        match run_generation_sync(
            &st_bg,
            &prompt_tokens,
            max_tokens,
            enable_thinking,
            tools_for_guard.as_deref(),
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
            Some(&mut emit),
        ) {
            Ok(gen_out) => {
                let mut finish_reason = gen_out.finish_reason;
                if let Some(ref mut parser) = tc_parser {
                    let (tail_c, tail_tcs) = parser.finish();
                    if !tail_c.is_empty() {
                        send_content_delta(&tx, &tail_c, "");
                    }
                    for tc in &tail_tcs {
                        send_tool_delta(&tx, tc);
                    }
                    if parser.had_unclosed {
                        finish_reason = "length".to_string();
                    } else if parser.emitted_calls > 0 && finish_reason == "stop" {
                        finish_reason = "tool_calls".to_string();
                    }
                }
                let done_chunk = json!({
                    "id": req_id_clone,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_clone,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": gen_out.prompt_tokens,
                        "completion_tokens": gen_out.completion_tokens,
                        "total_tokens": gen_out.prompt_tokens + gen_out.completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": gen_out.cached_tokens }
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

struct CudaGenOutput {
    content: String,
    reasoning: String,
    finish_reason: String,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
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
            prefix: req_id.trim_start_matches("chatcmpl-").chars().take(12).collect(),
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
    let prefix: String = req_id.trim_start_matches("chatcmpl-").chars().take(12).collect();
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

fn run_generation_sync(
    st: &CudaServerState,
    prompt_tokens: &[u32],
    max_tokens: usize,
    enable_thinking: bool,
    tools: Option<&[Value]>,
    sampling: SamplingParams,
    mut on_delta: Option<&mut dyn FnMut(&str, &str)>,
) -> Result<CudaGenOutput, String> {
    let mut eng = st.engine.lock().unwrap();
    let prompt_len = prompt_tokens.len();
    let eos_ids = eng.eos_ids().to_vec();
    let mut tool_guard = tools.and_then(ToolCallGuard::from_tools);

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

    let mut splitter = StreamTextSplitter::new_with_tools(enable_thinking, tools.is_some());
    let mut full_content = String::new();
    let mut full_reasoning = String::new();
    let mut sampler = Sampler::new(sampling);
    let mut generated_ids: Vec<u32> = Vec::with_capacity(max_tokens);

    let mut next_tok = if sampler.is_greedy() && !tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call()) {
        first_argmax
    } else {
        let logits = eng.read_logits()?;
        let mut tok = sampler.sample(&logits, first_argmax, &generated_ids);
        if let Some(ref tg) = tool_guard {
            if tg.is_inside_tool_call() {
                tok = tg.constrain_token(tok, &logits, &st.tokenizer, &eos_ids);
            }
        }
        tok
    };

    let mut generated = 0usize;
    let mut pos = prompt_len;
    let mut all_tokens = prompt_tokens.to_vec();
    let mut finish_reason = "length".to_string();

    while generated < max_tokens {
        if eng.is_eos(next_tok) {
            finish_reason = "stop".to_string();
            break;
        }
        generated += 1;
        generated_ids.push(next_tok);
        all_tokens.push(next_tok);
        let (rc, cc) = splitter.push(&st.tokenizer, next_tok);
        if !cc.is_empty() {
            if let Some(ref mut tg) = tool_guard {
                tg.feed(&cc);
            }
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
            finish_reason = "length".to_string();
            break;
        }
        let argmax = eng.forward_tokens(&[next_tok], pos, true)?;
        pos += 1;
        let need_guard = tool_guard.as_ref().is_some_and(|g| g.is_inside_tool_call());
        next_tok = if sampler.is_greedy() && !need_guard {
            argmax
        } else {
            let logits = eng.read_logits()?;
            let mut tok = sampler.sample(&logits, argmax, &generated_ids);
            if let Some(ref tg) = tool_guard {
                if tg.is_inside_tool_call() {
                    tok = tg.constrain_token(tok, &logits, &st.tokenizer, &eos_ids);
                }
            }
            tok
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

    Ok(CudaGenOutput {
        content: full_content,
        reasoning: full_reasoning,
        finish_reason,
        prompt_tokens: prompt_len,
        cached_tokens: cached_len,
        completion_tokens: generated,
    })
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

    // Long-prompt Tensor Core WMMA prefill benchmark (2,560 tokens -> also exercises QSA > 2048!)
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
            long_len,
            long_ms,
            long_tok_s,
            long_len > eng.cfg.indexer_budget
        );
    }
    println!("  Sample out:\n{}", text.trim());
    Ok(())
}
