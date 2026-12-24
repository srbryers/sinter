//! Shared OpenAI-compatible output contract across Metal 4 (`src/server.rs`) and CUDA
//! (`src/cuda_server.rs`) backends.
//!
//! Formally verified by `specs/sinter_output_contract.spock` (`output_contract_bounded`,
//! `output_contract_liveness`, `unbounded_sinter_output_contract_proof`, and 4 negative
//! bug models: `bug_cuda_drops_timings`, `bug_plain_text_error_leak`,
//! `bug_splitter_eats_code_literal_think`, `bug_media_string_error_envelope`).

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

/// Custom Axum JSON extractor that maps malformed JSON, missing `Content-Type: application/json`,
/// and schema/type deserialization errors into Sinter's canonical structured JSON error envelope:
/// `{"error": {"type": "invalid_request_error", "code": "invalid_json", "message": "..."}}`
/// with `Content-Type: application/json` and the appropriate 4xx status code (`400`/`415`/`422`).
///
/// Formally verified by `specs/sinter_sse_protocol_translators.spock`
/// (`sse_translators_bounded`, `unbounded_sse_translators_proof`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SinterJson<T>(pub T);

impl<S, T> FromRequest<S> for SinterJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(SinterJson(value)),
            Err(rejection) => Err(map_json_rejection(rejection)),
        }
    }
}

/// Convert an Axum `JsonRejection` into the canonical OpenAI-compatible JSON error envelope.
pub fn map_json_rejection(rejection: JsonRejection) -> Response {
    let status = rejection.status();
    let message = rejection.body_text();
    openai_error_response(status, "invalid_request_error", "invalid_json", message)
}

/// Shared `stream_options` request parameter for `/v1/chat/completions` on both Metal 4 and CUDA.
#[derive(Debug, Clone, Copy, Deserialize, Default, PartialEq, Eq)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// Canonical top-level `"timings"` object emitted by both Metal 4 and CUDA `/v1/chat/completions`
/// (both streaming final chunks and non-streaming responses).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CompletionTimings {
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
}

impl CompletionTimings {
    pub fn new(ttft_ms: f64, decode_tok_s: f64, spec_drafted: usize, spec_accepted: usize) -> Self {
        Self {
            ttft_ms: sanitize_non_negative_f64(ttft_ms),
            decode_tok_s: sanitize_non_negative_f64(decode_tok_s),
            spec_drafted,
            spec_accepted,
        }
    }

    pub fn compute_decode_tok_s(completion_tokens: usize, decode_secs: f64) -> f64 {
        if completion_tokens > 1 && decode_secs.is_finite() && decode_secs > 1e-6 {
            (completion_tokens - 1) as f64 / decode_secs
        } else {
            0.0
        }
    }

    pub fn to_json(self) -> Value {
        json!({
            "ttft_ms": self.ttft_ms,
            "decode_tok_s": self.decode_tok_s,
            "spec_drafted": self.spec_drafted,
            "spec_accepted": self.spec_accepted,
        })
    }
}

fn sanitize_non_negative_f64(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 { v } else { 0.0 }
}

/// Canonical OpenAI-compatible `"usage"` object for `/v1/chat/completions`.
pub fn chat_usage_json(
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens
        }
    })
}

/// Canonical OpenAI streaming final chunk (with `finish_reason` and top-level `timings`)
/// emitted before the optional `usage` chunk and `[DONE]` sentinel on both Metal 4 and CUDA.
pub fn chat_stream_final_chunk(
    req_id: &str,
    created: u64,
    model_name: &str,
    system_fingerprint: Option<&str>,
    finish_reason: &str,
    timings: CompletionTimings,
) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("id".into(), json!(req_id));
    obj.insert("object".into(), json!("chat.completion.chunk"));
    obj.insert("created".into(), json!(created));
    obj.insert("model".into(), json!(model_name));
    if let Some(fp) = system_fingerprint {
        obj.insert("system_fingerprint".into(), json!(fp));
    }
    obj.insert(
        "choices".into(),
        json!([{
            "index": 0,
            "delta": {"role": "assistant"},
            "finish_reason": finish_reason
        }]),
    );
    obj.insert("timings".into(), timings.to_json());
    Value::Object(obj)
}

/// Canonical OpenAI streaming trailing `usage` chunk emitted ONLY when
/// `stream_options.include_usage` is `true`.
pub fn chat_stream_usage_chunk(
    req_id: &str,
    created: u64,
    model_name: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [],
        "usage": chat_usage_json(prompt_tokens, completion_tokens, cached_tokens),
    })
}

/// Map an HTTP `StatusCode` to a canonical OpenAI `(type, code)` pair.
pub fn error_type_and_code_for_status(status: StatusCode) -> (&'static str, &'static str) {
    match status {
        StatusCode::BAD_REQUEST => ("invalid_request_error", "invalid_request"),
        StatusCode::UNAUTHORIZED => ("authentication_error", "unauthorized"),
        StatusCode::FORBIDDEN => ("permission_error", "forbidden"),
        StatusCode::NOT_FOUND => ("not_found_error", "not_found"),
        StatusCode::CONFLICT => ("conflict_error", "conflict"),
        StatusCode::TOO_MANY_REQUESTS => ("rate_limit_error", "rate_limit_exceeded"),
        StatusCode::BAD_GATEWAY => ("upstream_error", "bad_gateway"),
        StatusCode::SERVICE_UNAVAILABLE => ("service_unavailable_error", "service_unavailable"),
        _ if status.is_client_error() => ("invalid_request_error", "invalid_request"),
        _ => ("server_error", "internal_error"),
    }
}

/// Canonical OpenAI-compatible JSON error envelope:
/// `{"error": {"type": "...", "code": "...", "message": "..."}}`.
pub fn openai_error_body(error_type: &str, code: &str, message: impl Into<String>) -> Value {
    json!({
        "error": {
            "type": error_type,
            "code": code,
            "message": message.into(),
        }
    })
}

/// Canonical OpenAI-compatible JSON error body derived from an HTTP `StatusCode`.
pub fn openai_error_body_for_status(status: StatusCode, message: impl Into<String>) -> Value {
    let (error_type, code) = error_type_and_code_for_status(status);
    openai_error_body(error_type, code, message)
}

/// Canonical OpenAI-compatible HTTP JSON error response (`Content-Type: application/json`).
pub fn openai_error_response(
    status: StatusCode,
    error_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Response {
    (status, Json(openai_error_body(error_type, code, message))).into_response()
}

/// Canonical OpenAI-compatible HTTP JSON error response derived from an HTTP `StatusCode`.
pub fn openai_error_for_status(status: StatusCode, message: impl Into<String>) -> Response {
    let (error_type, code) = error_type_and_code_for_status(status);
    openai_error_response(status, error_type, code, message)
}

/// Canonical Responses API SSE error event payload preserving top-level `"type": "error"`
/// alongside the structured `"error": {"type", "code", "message"}` object.
pub fn responses_sse_error_payload(
    error_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Value {
    json!({
        "type": "error",
        "error": {
            "type": error_type,
            "code": code,
            "message": message.into(),
        }
    })
}

// ============================================================================
// Unified Metal 4 & CUDA Tool-Call Parser (Qwen XML, Bare <function=...>, JSON)
// Formally verified by `specs/sinter_schema_and_tool_guards.spock`.
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

pub type ToolParamTypes = HashMap<String, HashMap<String, String>>;

pub fn extract_tool_param_types(tools: &[Value]) -> ToolParamTypes {
    let mut out = ToolParamTypes::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut pmap = HashMap::new();
        if let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (pname, pdef) in props {
                if let Some(ty) = pdef.get("type").and_then(|t| t.as_str()) {
                    pmap.insert(pname.clone(), ty.to_ascii_lowercase());
                }
            }
        }
        out.insert(name.to_string(), pmap);
    }
    out
}

fn strip_single_outer_newlines(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

/// Single-pass XML entity decoder for Qwen XML `<parameter=...>` payloads.
/// Qwen4 frequently encodes `<` / `>` / `&` as `&lt;` / `&gt;` / `&amp;` inside
/// XML parameter bodies (e.g. Rust generics `State<AppState>` or shell `<<'EOF'`).
/// Leaves raw `&` (such as `a && b`) untouched and avoids double-unescaping `&amp;lt;`.
fn unescape_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(rem) = after.strip_prefix("&lt;") {
            out.push('<');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&gt;") {
            out.push('>');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&quot;") {
            out.push('"');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&apos;") {
            out.push('\'');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&amp;") {
            out.push('&');
            rest = rem;
        } else {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

fn coerce_param_value(raw: &str, schema_type: Option<&str>) -> Value {
    let stripped = strip_single_outer_newlines(raw);
    let val = unescape_xml_entities(stripped);
    match schema_type {
        Some("string") => Value::String(val),
        Some("integer") | Some("number") | Some("boolean") | Some("array") | Some("object")
        | Some("null") => {
            serde_json::from_str::<Value>(val.trim()).unwrap_or_else(|_| Value::String(val))
        }
        _ => {
            let trimmed = val.trim();
            if trimmed == "true"
                || trimmed == "false"
                || trimmed == "null"
                || trimmed.starts_with('{')
                || trimmed.starts_with('[')
                || trimmed.parse::<i64>().is_ok()
                || trimmed.parse::<f64>().is_ok()
            {
                serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| Value::String(val))
            } else {
                Value::String(val)
            }
        }
    }
}

pub fn parse_tool_call_body(body: &str, param_types: &ToolParamTypes) -> Option<(String, String)> {
    let trimmed = body.trim();
    // Meta Muse Glimmer `<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>`
    if let Some(inv_start) = trimmed.find("<atem:invoke") {
        let after_inv = &trimmed[inv_start + "<atem:invoke".len()..];
        let gt_idx = after_inv.find('>')?;
        let header = &after_inv[..gt_idx];
        let name_key = "name=\"";
        let nk_idx = header.find(name_key)?;
        let after_nk = &header[nk_idx + name_key.len()..];
        let end_q = after_nk.find('"')?;
        let name = unescape_xml_entities(after_nk[..end_q].trim());
        if name.is_empty() {
            return None;
        }
        let rest = &after_inv[gt_idx + 1..];
        let params_region = rest.find("</atem:invoke>").map(|i| &rest[..i]).unwrap_or(rest);
        let schema_map = param_types.get(&name);
        let mut args_map = serde_json::Map::new();
        let mut cursor = params_region;
        while let Some(p_start) = cursor.find("<atem:parameter") {
            let after_p = &cursor[p_start + "<atem:parameter".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let p_hdr = &after_p[..p_gt];
            let Some(pk_idx) = p_hdr.find("name=\"") else {
                cursor = &after_p[p_gt + 1..];
                continue;
            };
            let after_pk = &p_hdr[pk_idx + "name=\"".len()..];
            let Some(p_end_q) = after_pk.find('"') else {
                cursor = &after_p[p_gt + 1..];
                continue;
            };
            let pname = unescape_xml_entities(after_pk[..p_end_q].trim());
            let val_rest = &after_p[p_gt + 1..];
            let (raw_val, next_cursor) = if let Some(p_end) = val_rest.find("</atem:parameter>") {
                (&val_rest[..p_end], &val_rest[p_end + "</atem:parameter>".len()..])
            } else {
                (val_rest, "")
            };
            if !pname.is_empty() {
                let stype = schema_map.and_then(|m| m.get(&pname)).map(|s| s.as_str());
                let val = unescape_xml_entities(raw_val);
                let parsed = match stype {
                    Some("string") => Value::String(val),
                    Some("integer" | "number" | "boolean" | "array" | "object" | "null") => {
                        serde_json::from_str::<Value>(val.trim()).unwrap_or_else(|_| Value::String(val))
                    }
                    _ => {
                        let t = val.trim();
                        if t == "true"
                            || t == "false"
                            || t == "null"
                            || t.starts_with('{')
                            || t.starts_with('[')
                            || t.parse::<i64>().is_ok()
                            || t.parse::<f64>().is_ok()
                        {
                            serde_json::from_str::<Value>(t).unwrap_or_else(|_| Value::String(val))
                        } else {
                            Value::String(val)
                        }
                    }
                };
                args_map.insert(pname, parsed);
            }
            cursor = next_cursor;
        }
        let args_json = serde_json::to_string(&Value::Object(args_map)).ok()?;
        return Some((name, args_json));
    }

    if let Some(fn_start) = trimmed.find("<function=") {
        let after_fn = &trimmed[fn_start + "<function=".len()..];
        let gt_idx = after_fn.find('>')?;
        let name = after_fn[..gt_idx].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let rest = &after_fn[gt_idx + 1..];
        let params_region = rest.find("</function>").map(|i| &rest[..i]).unwrap_or(rest);

        let schema_map = param_types.get(&name);
        let mut args_map = serde_json::Map::new();
        let mut cursor = params_region;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let pname = after_p[..p_gt].trim().to_string();
            let val_rest = &after_p[p_gt + 1..];
            let (raw_val, next_cursor) = if let Some(p_end) = val_rest.find("</parameter>") {
                (&val_rest[..p_end], &val_rest[p_end + "</parameter>".len()..])
            } else {
                (val_rest, "")
            };
            if !pname.is_empty() {
                let stype = schema_map.and_then(|m| m.get(&pname)).map(|s| s.as_str());
                args_map.insert(pname, coerce_param_value(raw_val, stype));
            }
            cursor = next_cursor;
        }
        let args_json = serde_json::to_string(&Value::Object(args_map)).ok()?;
        return Some((name, args_json));
    }

    // Legacy Qwen2.5/Qwen3 JSON inside <tool_call>{"name": ..., "arguments": ...}</tool_call>
    if trimmed.starts_with('{') {
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
            let name = obj.get("name").and_then(|v| v.as_str())?.trim().to_string();
            if name.is_empty() {
                return None;
            }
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

fn longest_tag_prefix_suffix(s: &str, tag: &str) -> usize {
    let max_len = s.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if s.is_char_boundary(s.len() - len) && s.ends_with(&tag[..len]) {
            return len;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenCallKind {
    ToolCall,
    BareFunction,
    AtemCalls,
}

/// Unified streaming tool-call parser shared across Metal 4 (`src/server.rs`) and CUDA
/// (`src/cuda_server.rs`). Recognizes both `<tool_call>...</tool_call>` wrappers AND bare
/// `<function=...>...</function>` blocks (e.g. when special tokens are stripped), preventing
/// bare XML tool-call leaks into visible prose on either backend.
pub struct ToolCallStreamParser {
    pending: String,
    in_call: Option<OpenCallKind>,
    emitted_non_ws_content: bool,
    had_unclosed_tool_call: bool,
    next_index: usize,
    call_prefix: String,
    param_types: ToolParamTypes,
}

impl ToolCallStreamParser {
    const OPEN_TAG: &'static str = "<tool_call>";
    const CLOSE_TAG: &'static str = "</tool_call>";
    const FN_OPEN_TAG: &'static str = "<function=";
    const FN_CLOSE_TAG: &'static str = "</function>";
    const ATEM_OPEN_TAG: &'static str = "<atem:function_calls>";
    const ATEM_CLOSE_TAG: &'static str = "</atem:function_calls>";

    pub fn new(req_id: &str, param_types: ToolParamTypes) -> Self {
        let short = req_id.trim_start_matches("chatcmpl-");
        Self {
            pending: String::new(),
            in_call: None,
            emitted_non_ws_content: false,
            had_unclosed_tool_call: false,
            next_index: 0,
            call_prefix: short.chars().take(12).collect(),
            param_types,
        }
    }

    pub fn emitted_tool_calls(&self) -> usize {
        self.next_index
    }

    pub fn had_unclosed_tool_call(&self) -> bool {
        self.had_unclosed_tool_call
    }

    fn find_next_open(s: &str) -> Option<(usize, OpenCallKind)> {
        let mut best: Option<(usize, OpenCallKind)> = None;
        for (pos, kind) in [
            (s.find(Self::OPEN_TAG), OpenCallKind::ToolCall),
            (s.find(Self::FN_OPEN_TAG), OpenCallKind::BareFunction),
            (s.find(Self::ATEM_OPEN_TAG), OpenCallKind::AtemCalls),
        ] {
            if let Some(p) = pos {
                if best.is_none_or(|(bp, _)| p < bp) {
                    best = Some((p, kind));
                }
            }
        }
        best
    }

    pub fn push(&mut self, chunk: &str) -> (String, Vec<ParsedToolCall>) {
        self.pending.push_str(chunk);
        let mut emit_content = String::new();
        let mut emit_calls = Vec::new();

        loop {
            match self.in_call {
                None => {
                    if let Some((start, kind)) = Self::find_next_open(&self.pending) {
                        let before = &self.pending[..start];
                        if self.emitted_non_ws_content || !before.trim().is_empty() {
                            let piece = before.trim_end_matches(['\n', '\r']);
                            if !piece.is_empty() {
                                emit_content.push_str(piece);
                                if !piece.trim().is_empty() {
                                    self.emitted_non_ws_content = true;
                                }
                            }
                        }
                        match kind {
                            OpenCallKind::ToolCall => {
                                self.pending.drain(..start + Self::OPEN_TAG.len());
                            }
                            OpenCallKind::BareFunction => {
                                self.pending.drain(..start);
                            }
                            OpenCallKind::AtemCalls => {
                                self.pending.drain(..start + Self::ATEM_OPEN_TAG.len());
                            }
                        }
                        self.in_call = Some(kind);
                    } else {
                        let hold = longest_tag_prefix_suffix(&self.pending, Self::OPEN_TAG)
                            .max(longest_tag_prefix_suffix(&self.pending, Self::FN_OPEN_TAG))
                            .max(longest_tag_prefix_suffix(&self.pending, Self::ATEM_OPEN_TAG));
                        let safe_end = self.pending.len() - hold;
                        if safe_end > 0 {
                            let safe = &self.pending[..safe_end];
                            if self.next_index > 0
                                && !self.emitted_non_ws_content
                                && safe.trim().is_empty()
                            {
                                self.pending.drain(..safe_end);
                            } else if !self.emitted_non_ws_content
                                && self.next_index == 0
                                && safe.trim().is_empty()
                            {
                                break;
                            } else {
                                emit_content.push_str(safe);
                                if !safe.trim().is_empty() {
                                    self.emitted_non_ws_content = true;
                                }
                                self.pending.drain(..safe_end);
                            }
                        }
                        break;
                    }
                }
                Some(OpenCallKind::ToolCall) => {
                    if let Some(end) = self.pending.find(Self::CLOSE_TAG) {
                        let body = self.pending[..end].to_string();
                        self.pending.drain(..end + Self::CLOSE_TAG.len());
                        self.in_call = None;
                        if let Some((name, arguments)) =
                            parse_tool_call_body(&body, &self.param_types)
                        {
                            let idx = self.next_index;
                            self.next_index += 1;
                            emit_calls.push(ParsedToolCall {
                                index: idx,
                                id: format!("call_{}_{}", self.call_prefix, idx),
                                name,
                                arguments,
                            });
                        } else {
                            emit_content.push_str(Self::OPEN_TAG);
                            emit_content.push_str(&body);
                            emit_content.push_str(Self::CLOSE_TAG);
                            self.emitted_non_ws_content = true;
                        }
                    } else {
                        break;
                    }
                }
                Some(OpenCallKind::BareFunction) => {
                    if let Some(end) = self.pending.find(Self::FN_CLOSE_TAG) {
                        let body = self.pending[..end + Self::FN_CLOSE_TAG.len()].to_string();
                        self.pending.drain(..end + Self::FN_CLOSE_TAG.len());
                        self.in_call = None;
                        if let Some((name, arguments)) =
                            parse_tool_call_body(&body, &self.param_types)
                        {
                            let idx = self.next_index;
                            self.next_index += 1;
                            emit_calls.push(ParsedToolCall {
                                index: idx,
                                id: format!("call_{}_{}", self.call_prefix, idx),
                                name,
                                arguments,
                            });
                        } else {
                            emit_content.push_str(&body);
                            self.emitted_non_ws_content = true;
                        }
                    } else {
                        break;
                    }
                }
                Some(OpenCallKind::AtemCalls) => {
                    if let Some(end) = self.pending.find(Self::ATEM_CLOSE_TAG) {
                        let body = self.pending[..end].to_string();
                        self.pending.drain(..end + Self::ATEM_CLOSE_TAG.len());
                        self.in_call = None;
                        if let Some((name, arguments)) =
                            parse_tool_call_body(&body, &self.param_types)
                        {
                            let idx = self.next_index;
                            self.next_index += 1;
                            emit_calls.push(ParsedToolCall {
                                index: idx,
                                id: format!("call_{}_{}", self.call_prefix, idx),
                                name,
                                arguments,
                            });
                        } else {
                            emit_content.push_str(Self::ATEM_OPEN_TAG);
                            emit_content.push_str(&body);
                            emit_content.push_str(Self::ATEM_CLOSE_TAG);
                            self.emitted_non_ws_content = true;
                        }
                    } else {
                        break;
                    }
                }
            }
        }

        (emit_content, emit_calls)
    }

    pub fn finish(&mut self) -> (String, Vec<ParsedToolCall>) {
        let mut emit_content = String::new();
        let mut emit_calls = Vec::new();
        if let Some(kind) = self.in_call.take() {
            let body = std::mem::take(&mut self.pending);
            // Recover an EOS-truncated tool call ONLY if `</function>` closed or all
            // `<parameter=...>` tags closed (no unclosed `<parameter=` after the final
            // `</parameter>`). Never silently execute a half-written parameter value.
            let all_params_closed = match body.rfind("</parameter>") {
                Some(last_close) => {
                    !body[last_close + "</parameter>".len()..].contains("<parameter=")
                }
                None => match body.rfind("</atem:parameter>") {
                    Some(last_close) => {
                        !body[last_close + "</atem:parameter>".len()..].contains("<atem:parameter")
                    }
                    None => false,
                },
            };
            if body.contains(Self::FN_CLOSE_TAG) || body.contains("</atem:invoke>") || all_params_closed {
                if let Some((name, arguments)) = parse_tool_call_body(&body, &self.param_types) {
                    let idx = self.next_index;
                    self.next_index += 1;
                    emit_calls.push(ParsedToolCall {
                        index: idx,
                        id: format!("call_{}_{}", self.call_prefix, idx),
                        name,
                        arguments,
                    });
                    return (emit_content, emit_calls);
                }
            }
            self.had_unclosed_tool_call = true;
            if kind == OpenCallKind::ToolCall {
                emit_content.push_str(Self::OPEN_TAG);
            } else if kind == OpenCallKind::AtemCalls {
                emit_content.push_str(Self::ATEM_OPEN_TAG);
            }
            emit_content.push_str(&body);
        } else if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            if self.next_index == 0 || !tail.trim().is_empty() {
                emit_content.push_str(&tail);
            }
        }
        (emit_content, emit_calls)
    }
}

pub fn resolve_tool_finish_reason(finish_reason: &str, parser: &ToolCallStreamParser) -> String {
    if parser.had_unclosed_tool_call() {
        "length".to_string()
    } else if parser.emitted_tool_calls() > 0 && finish_reason == "stop" {
        "tool_calls".to_string()
    } else {
        finish_reason.to_string()
    }
}

/// Non-streaming batch convenience wrapper backed by the exact same `ToolCallStreamParser`
/// state machine so Metal 4 and CUDA non-streaming and streaming outputs stay 100% identical.
#[allow(dead_code)]
pub fn parse_tool_calls_full(
    req_id: &str,
    raw: &str,
    param_types: &ToolParamTypes,
) -> (String, Vec<ParsedToolCall>, bool) {
    let mut parser = ToolCallStreamParser::new(req_id, param_types.clone());
    let (mut content, mut calls) = parser.push(raw);
    let (tail_content, tail_calls) = parser.finish();
    content.push_str(&tail_content);
    calls.extend(tail_calls);
    (content, calls, parser.had_unclosed_tool_call())
}

// ============================================================================
// Unified OpenAI `/v1/responses` SSE Protocol Translator (Metal 4 & CUDA)
// Formally verified by `specs/sinter_sse_protocol_translators.spock`.
// ============================================================================

/// Canonical OpenAI `/v1/responses` SSE block-lifecycle translator shared by Metal 4
/// (`src/server.rs`) and CUDA (`src/cuda_server.rs`).
///
/// Guarantees that both live deltas AND `Done` tail-flushes emit strict ordered block lifecycles:
/// - Text message: `response.output_item.added` -> `response.content_part.added` ->
///   `response.output_text.delta`* -> `response.output_text.done` -> `response.content_part.done`
///   -> `response.output_item.done`.
/// - Function call: `response.output_item.added` -> `response.function_call_arguments.delta` ->
///   `response.function_call_arguments.done` -> `response.output_item.done`.
pub struct ResponsesSseTranslator {
    resp_id: String,
    msg_item_id: String,
    rs_item_id: String,
    next_output_index: usize,
    msg_output_index: Option<usize>,
    msg_closed: bool,
    pub full_reasoning: String,
    pub full_text: String,
    pub emitted_calls: Vec<ParsedToolCall>,
}

impl ResponsesSseTranslator {
    pub fn new(
        resp_id: impl Into<String>,
        msg_item_id: impl Into<String>,
        rs_item_id: impl Into<String>,
    ) -> Self {
        Self {
            resp_id: resp_id.into(),
            msg_item_id: msg_item_id.into(),
            rs_item_id: rs_item_id.into(),
            next_output_index: 0,
            msg_output_index: None,
            msg_closed: false,
            full_reasoning: String::new(),
            full_text: String::new(),
            emitted_calls: Vec::new(),
        }
    }

    pub fn emit_reasoning_delta(&mut self, reasoning: &str) -> Vec<(&'static str, Value)> {
        if reasoning.is_empty() {
            return Vec::new();
        }
        self.full_reasoning.push_str(reasoning);
        vec![(
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": self.rs_item_id,
                "output_index": 0,
                "summary_index": 0,
                "delta": reasoning
            }),
        )]
    }

    /// Emit visible output text (used identically for live deltas AND `Done` tail-flushes).
    /// Always emits `response.output_item.added` + `response.content_part.added` before the
    /// first `response.output_text.delta`.
    pub fn emit_text_delta(&mut self, text: &str) -> Vec<(&'static str, Value)> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut events = Vec::with_capacity(3);
        let idx = match self.msg_output_index {
            Some(i) => i,
            None => {
                let i = self.next_output_index;
                self.next_output_index += 1;
                self.msg_output_index = Some(i);
                events.push((
                    "response.output_item.added",
                    json!({
                        "type": "response.output_item.added",
                        "output_index": i,
                        "item": {
                            "id": self.msg_item_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": []
                        }
                    }),
                ));
                events.push((
                    "response.content_part.added",
                    json!({
                        "type": "response.content_part.added",
                        "item_id": self.msg_item_id,
                        "output_index": i,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []}
                    }),
                ));
                i
            }
        };
        self.full_text.push_str(text);
        events.push((
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": self.msg_item_id,
                "output_index": idx,
                "content_index": 0,
                "delta": text
            }),
        ));
        events
    }

    /// Emit a completed function call item (used identically for live deltas AND `Done`
    /// tail-flushes). Always emits `response.output_item.added` ->
    /// `response.function_call_arguments.delta` -> `response.function_call_arguments.done` ->
    /// `response.output_item.done`.
    pub fn emit_function_call(&mut self, tc: ParsedToolCall) -> Vec<(&'static str, Value)> {
        let fc_idx = self.next_output_index;
        self.next_output_index += 1;
        let fc_id = format!("fc_{}_{}", self.resp_id, tc.index);
        let events = vec![
            (
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": fc_idx,
                    "item": {
                        "id": fc_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": ""
                    }
                }),
            ),
            (
                "response.function_call_arguments.delta",
                json!({
                    "type": "response.function_call_arguments.delta",
                    "item_id": fc_id,
                    "output_index": fc_idx,
                    "delta": tc.arguments
                }),
            ),
            (
                "response.function_call_arguments.done",
                json!({
                    "type": "response.function_call_arguments.done",
                    "item_id": fc_id,
                    "output_index": fc_idx,
                    "arguments": tc.arguments
                }),
            ),
            (
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": fc_idx,
                    "item": {
                        "id": fc_id,
                        "type": "function_call",
                        "status": "completed",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments
                    }
                }),
            ),
        ];
        self.emitted_calls.push(tc);
        events
    }

    /// Close an open assistant message item cleanly before `response.completed`/`response.incomplete`.
    pub fn close_open_message(&mut self) -> Vec<(&'static str, Value)> {
        let Some(idx) = self.msg_output_index else {
            return Vec::new();
        };
        if self.msg_closed {
            return Vec::new();
        }
        self.msg_closed = true;
        vec![
            (
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": self.msg_item_id,
                    "output_index": idx,
                    "content_index": 0,
                    "text": self.full_text
                }),
            ),
            (
                "response.content_part.done",
                json!({
                    "type": "response.content_part.done",
                    "item_id": self.msg_item_id,
                    "output_index": idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": self.full_text, "annotations": []}
                }),
            ),
            (
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": idx,
                    "item": {
                        "id": self.msg_item_id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": self.full_text, "annotations": []}]
                    }
                }),
            ),
        ]
    }

    /// Build the canonical `output` array for the terminal `response.completed`/`response.incomplete` event.
    pub fn final_output_items(&self) -> Vec<Value> {
        let mut final_output = Vec::new();
        if !self.full_reasoning.is_empty() {
            final_output.push(json!({
                "id": self.rs_item_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": self.full_reasoning}]
            }));
        }
        if !self.full_text.is_empty() || self.emitted_calls.is_empty() {
            final_output.push(json!({
                "id": self.msg_item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": self.full_text, "annotations": []}]
            }));
        }
        for tc in &self.emitted_calls {
            final_output.push(json!({
                "id": format!("fc_{}_{}", self.resp_id, tc.index),
                "type": "function_call",
                "status": "completed",
                "call_id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments
            }));
        }
        final_output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::StreamTextSplitter;
    use axum::http::header::CONTENT_TYPE;

    #[test]
    fn completion_timings_serialization_and_sanitization_match_contract() {
        let t = CompletionTimings::new(42.5, 118.25, 12, 9);
        let j = t.to_json();
        assert_eq!(j["ttft_ms"], json!(42.5));
        assert_eq!(j["decode_tok_s"], json!(118.25));
        assert_eq!(j["spec_drafted"], json!(12));
        assert_eq!(j["spec_accepted"], json!(9));
        assert_eq!(j.as_object().unwrap().len(), 4);

        // Non-finite or negative timings never serialize as null/NaN.
        let sanitized = CompletionTimings::new(f64::NAN, -5.0, 0, 0);
        assert_eq!(sanitized.ttft_ms, 0.0);
        assert_eq!(sanitized.decode_tok_s, 0.0);
        assert_eq!(CompletionTimings::compute_decode_tok_s(1, 0.5), 0.0);
        assert_eq!(CompletionTimings::compute_decode_tok_s(11, 0.5), 20.0);
    }

    #[test]
    fn stream_final_and_usage_chunks_enforce_timings_and_include_usage_parity() {
        let timings = CompletionTimings::new(18.0, 95.0, 8, 6);
        let metal_final = chat_stream_final_chunk(
            "chatcmpl-1",
            1_700_000_000,
            "qwen4",
            Some("sinter-metal4-m3ultra"),
            "stop",
            timings,
        );
        let cuda_final = chat_stream_final_chunk(
            "chatcmpl-cuda-1",
            1_700_000_000,
            "qwen4",
            None,
            "stop",
            timings,
        );
        assert_eq!(metal_final["timings"], cuda_final["timings"]);
        assert!(metal_final.get("usage").is_none());
        assert!(cuda_final.get("usage").is_none());
        assert_eq!(cuda_final["choices"][0]["finish_reason"], json!("stop"));

        let usage = chat_stream_usage_chunk("chatcmpl-cuda-1", 1_700_000_000, "qwen4", 120, 40, 64);
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], json!(120));
        assert_eq!(usage["usage"]["completion_tokens"], json!(40));
        assert_eq!(usage["usage"]["total_tokens"], json!(160));
        assert_eq!(
            usage["usage"]["prompt_tokens_details"]["cached_tokens"],
            json!(64)
        );

        // Default StreamOptions has include_usage = false; explicit true is honored.
        let default_opts: StreamOptions = serde_json::from_str("{}").unwrap();
        assert!(!default_opts.include_usage);
        let enabled_opts: StreamOptions =
            serde_json::from_str(r#"{"include_usage":true}"#).unwrap();
        assert!(enabled_opts.include_usage);
    }

    #[test]
    fn structured_error_response_sets_json_content_type_and_canonical_fields() {
        let resp = openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "chat_template_failed",
            "chat template failed: missing role",
        );
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            resp.headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/json")
        );

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let bytes = rt
            .block_on(axum::body::to_bytes(resp.into_body(), usize::MAX))
            .unwrap();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["error"]["type"], json!("invalid_request_error"));
        assert_eq!(parsed["error"]["code"], json!("chat_template_failed"));
        assert_eq!(
            parsed["error"]["message"],
            json!("chat template failed: missing role")
        );

        let sse_err = responses_sse_error_payload("server_error", "inference_error", "boom");
        assert_eq!(sse_err["type"], json!("error"));
        assert_eq!(sse_err["error"]["type"], json!("server_error"));
        assert_eq!(sse_err["error"]["code"], json!("inference_error"));
        assert_eq!(sse_err["error"]["message"], json!("boom"));
    }

    #[test]
    fn spock_witness_sinter_output_contract() {
        // Code-binding witness for `specs/sinter_output_contract.spock`
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_output_contract.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        // 1. backend_timings_parity: Metal & CUDA share identical `timings` schema
        let timings = CompletionTimings::new(25.0, 140.0, 16, 12);
        let metal_chunk = chat_stream_final_chunk(
            "chatcmpl-m",
            100,
            "model",
            Some("sinter-metal4"),
            "stop",
            timings,
        );
        let cuda_chunk = chat_stream_final_chunk("chatcmpl-c", 100, "model", None, "stop", timings);
        for key in ["ttft_ms", "decode_tok_s", "spec_drafted", "spec_accepted"] {
            assert!(metal_chunk["timings"].get(key).is_some(), "missing {key}");
            assert_eq!(metal_chunk["timings"][key], cuda_chunk["timings"][key]);
        }

        // 2. structured_error_envelope: every status maps to {error:{type,code,message}}
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::CONFLICT,
            StatusCode::BAD_GATEWAY,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::INTERNAL_SERVER_ERROR,
        ] {
            let body = openai_error_body_for_status(status, "failure detail");
            let err = body["error"]
                .as_object()
                .expect("error must be JSON object");
            assert!(
                err.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
            );
            assert!(
                err.get("code")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
            );
            assert_eq!(
                err.get("message").and_then(Value::as_str),
                Some("failure detail")
            );
        }

        // 3. code_literal_think_preserved: inline & fenced `<think>` stay in visible content
        let mut sp = StreamTextSplitter::new_with_tools(false, false);
        let input =
            "Inline `<think>` and:\n```xml\n<think>keep</think>\n```\n<think>hidden</think>\nDone";
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in input.chars() {
            let (r, c) = sp.route_delta(&ch.to_string());
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (rf, cf) = sp.flush();
        reasoning.push_str(&rf);
        content.push_str(&cf);
        assert_eq!(reasoning, "hidden");
        assert_eq!(
            content,
            "Inline `<think>` and:\n```xml\n<think>keep</think>\n```\nDone"
        );
    }

    #[test]
    fn sinter_json_extractor_returns_structured_json_error_on_malformed_and_missing_fields() {
        use axum::Router;
        use axum::routing::post;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        #[derive(Deserialize)]
        struct DummyImageReq {
            #[allow(dead_code)]
            prompt: String,
        }

        #[derive(Deserialize)]
        struct DummyChatReq {
            #[allow(dead_code)]
            messages: Vec<Value>,
        }

        async fn img_handler(SinterJson(_req): SinterJson<DummyImageReq>) -> Response {
            (StatusCode::OK, Json(json!({"ok": true}))).into_response()
        }

        async fn chat_handler(SinterJson(_req): SinterJson<DummyChatReq>) -> Response {
            (StatusCode::OK, Json(json!({"ok": true}))).into_response()
        }

        let app = Router::new()
            .route("/v1/images/generations", post(img_handler))
            .route("/v1/chat/completions", post(chat_handler));

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });

            async fn send_raw(addr: std::net::SocketAddr, raw: &str) -> (u16, String, Value) {
                let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
                stream.write_all(raw.as_bytes()).await.unwrap();
                stream.flush().await.unwrap();
                let mut buf = Vec::new();
                stream.read_to_end(&mut buf).await.unwrap();
                let resp = String::from_utf8(buf).unwrap();
                let (head, body) = resp.split_once("\r\n\r\n").expect("HTTP response split");
                let status: u16 = head
                    .lines()
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .parse()
                    .unwrap();
                let content_type = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.eq_ignore_ascii_case("content-type") {
                            Some(v.trim().to_string())
                        } else {
                            None
                        }
                    })
                    .unwrap_or_default();
                let parsed: Value = serde_json::from_str(body)
                    .unwrap_or_else(|e| panic!("response body was not JSON ({e}): {body:?}"));
                (status, content_type, parsed)
            }

            // 1. `{}` to /v1/images/generations -> 422 JSON envelope with code == "invalid_json"
            let req1 = concat!(
                "POST /v1/images/generations HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Content-Type: application/json\r\n",
                "Content-Length: 2\r\n",
                "Connection: close\r\n\r\n",
                "{}"
            );
            let (st1, ct1, body1) = send_raw(addr, req1).await;
            assert_eq!(st1, 422);
            assert_eq!(ct1, "application/json");
            assert_eq!(body1["error"]["type"], json!("invalid_request_error"));
            assert_eq!(body1["error"]["code"], json!("invalid_json"));
            assert!(
                body1["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("prompt"))
            );

            // 2. Malformed JSON syntax to /v1/chat/completions -> 400 JSON envelope
            let bad = "{broken";
            let req2 = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                bad.len(),
                bad
            );
            let (st2, ct2, body2) = send_raw(addr, &req2).await;
            assert_eq!(st2, 400);
            assert_eq!(ct2, "application/json");
            assert_eq!(body2["error"]["type"], json!("invalid_request_error"));
            assert_eq!(body2["error"]["code"], json!("invalid_json"));
            assert!(
                body2["error"]["message"]
                    .as_str()
                    .is_some_and(|m| !m.is_empty())
            );

            // 3. Missing application/json Content-Type -> 415 JSON envelope
            let req3 = concat!(
                "POST /v1/chat/completions HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Content-Type: text/plain\r\n",
                "Content-Length: 2\r\n",
                "Connection: close\r\n\r\n",
                "{}"
            );
            let (st3, ct3, body3) = send_raw(addr, req3).await;
            assert_eq!(st3, 415);
            assert_eq!(ct3, "application/json");
            assert_eq!(body3["error"]["type"], json!("invalid_request_error"));
            assert_eq!(body3["error"]["code"], json!("invalid_json"));

            server.abort();
        });
    }

    #[test]
    fn responses_sse_translator_enforces_strict_ordering_on_tail_flushed_text_and_tool_calls() {
        // Code-binding witness for `specs/sinter_sse_protocol_translators.spock`
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_sse_protocol_translators.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        // Case A: Text buffered until `Done` tail-flush (e.g. `<tool` prefix that never became a tag)
        let mut parser_a = ToolCallStreamParser::new("resp_tail_text", ToolParamTypes::new());
        let (live_c, live_tc) = parser_a.push("<too");
        assert!(live_c.is_empty() && live_tc.is_empty());
        let (tail_c, tail_tc) = parser_a.finish();
        assert_eq!(tail_c, "<too");
        assert!(tail_tc.is_empty());

        let mut tr_a = ResponsesSseTranslator::new("resp_a", "msg_a", "rs_a");
        let mut seq_a: Vec<&'static str> = Vec::new();
        for (ev, _) in tr_a.emit_text_delta(&tail_c) {
            seq_a.push(ev);
        }
        for (ev, _) in tr_a.close_open_message() {
            seq_a.push(ev);
        }
        assert_eq!(
            seq_a,
            vec![
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
            ]
        );

        // Case B: Tool call recovered only on `Done` tail-flush (EOS before `</tool_call>`)
        let mut parser_b = ToolCallStreamParser::new("resp_tail_call", ToolParamTypes::new());
        let (live_c2, live_tc2) = parser_b.push(
            "<tool_call>\n<function=search>\n<parameter=q>sinter</parameter>\n</function>\n",
        );
        assert!(live_c2.is_empty() && live_tc2.is_empty());
        let (tail_c2, tail_tc2) = parser_b.finish();
        assert!(tail_c2.is_empty());
        assert_eq!(tail_tc2.len(), 1);

        let mut tr_b = ResponsesSseTranslator::new("resp_b", "msg_b", "rs_b");
        let mut seq_b: Vec<(&'static str, u64)> = Vec::new();
        for tc in tail_tc2 {
            for (ev, payload) in tr_b.emit_function_call(tc) {
                seq_b.push((ev, payload["output_index"].as_u64().unwrap()));
            }
        }
        assert_eq!(
            seq_b,
            vec![
                ("response.output_item.added", 0),
                ("response.function_call_arguments.delta", 0),
                ("response.function_call_arguments.done", 0),
                ("response.output_item.done", 0),
            ]
        );

        // Case C: Live text + live tool call + tail-flushed tool call have unique monotonic output_index
        let mut tr_c = ResponsesSseTranslator::new("resp_c", "msg_c", "rs_c");
        let evs1 = tr_c.emit_text_delta("Checking...");
        assert_eq!(evs1[0].1["output_index"], json!(0));
        assert_eq!(evs1[1].0, "response.content_part.added");
        assert_eq!(evs1[2].0, "response.output_text.delta");

        let evs2 = tr_c.emit_function_call(ParsedToolCall {
            index: 0,
            id: "call_0".into(),
            name: "read".into(),
            arguments: r#"{"path":"a"}"#.into(),
        });
        assert!(evs2.iter().all(|(_, p)| p["output_index"] == json!(1)));

        let evs3 = tr_c.emit_function_call(ParsedToolCall {
            index: 1,
            id: "call_1".into(),
            name: "write".into(),
            arguments: r#"{"path":"b"}"#.into(),
        });
        assert!(evs3.iter().all(|(_, p)| p["output_index"] == json!(2)));

        let close_evs = tr_c.close_open_message();
        assert_eq!(close_evs.len(), 3);
        assert!(close_evs.iter().all(|(_, p)| p["output_index"] == json!(0)));
    }

    #[test]
    fn unified_tool_call_stream_parser_handles_wrapped_and_bare_function_across_chunk_splits() {
        // Code-binding witness for `specs/sinter_schema_and_tool_guards.spock`
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_schema_and_tool_guards.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        })];
        let ptypes = extract_tool_param_types(&tools);
        let inputs = [
            "Checking.\n<tool_call>\n<function=lookup>\n<parameter=city>Auckland</parameter>\n<parameter=days>3</parameter>\n</function>\n</tool_call>",
            "Checking.\n<function=lookup>\n<parameter=city>Auckland</parameter>\n<parameter=days>3</parameter>\n</function>\n",
        ];

        for input in inputs {
            let (batch_c, batch_calls, batch_unclosed) =
                parse_tool_calls_full("chatcmpl-parity", input, &ptypes);
            assert!(!batch_unclosed);
            assert_eq!(batch_c.trim(), "Checking.");
            assert!(!batch_c.contains("<function="), "bare XML leaked: {batch_c:?}");
            assert_eq!(batch_calls.len(), 1);
            assert_eq!(batch_calls[0].name, "lookup");
            let args: Value = serde_json::from_str(&batch_calls[0].arguments).unwrap();
            assert_eq!(args["city"], json!("Auckland"));
            assert_eq!(args["days"], json!(3));

            // Verify 1-char, 2-char, and 5-char streaming chunk splits produce identical results.
            for step in [1usize, 2, 5] {
                let mut parser = ToolCallStreamParser::new("chatcmpl-parity", ptypes.clone());
                let mut streamed_c = String::new();
                let mut streamed_calls = Vec::new();
                let chars: Vec<char> = input.chars().collect();
                for chunk in chars.chunks(step) {
                    let s: String = chunk.iter().collect();
                    let (c, tcs) = parser.push(&s);
                    streamed_c.push_str(&c);
                    streamed_calls.extend(tcs);
                }
                let (tc, tcs) = parser.finish();
                streamed_c.push_str(&tc);
                streamed_calls.extend(tcs);

                assert_eq!(streamed_c.trim(), batch_c.trim());
                assert_eq!(streamed_calls, batch_calls);
                assert!(!streamed_c.contains("<function="));
                assert_eq!(resolve_tool_finish_reason("stop", &parser), "tool_calls");
            }
        }
    }

    #[test]
    fn parses_muse_glimmer_atem_function_calls_streaming_and_batch() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        })];
        let ptypes = extract_tool_param_types(&tools);
        let input = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Tokyo</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let (batch_c, batch_calls, unclosed) =
            parse_tool_calls_full("chatcmpl-atem", input, &ptypes);
        assert!(!unclosed);
        assert!(batch_c.trim().is_empty());
        assert_eq!(batch_calls.len(), 1);
        assert_eq!(batch_calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&batch_calls[0].arguments).unwrap();
        assert_eq!(args["city"], json!("Tokyo"));
        assert_eq!(args["days"], json!(3));

        let mut parser = ToolCallStreamParser::new("chatcmpl-atem", ptypes);
        let mut streamed_c = String::new();
        let mut streamed_calls = Vec::new();
        for ch in input.chars() {
            let s = ch.to_string();
            let (c, tcs) = parser.push(&s);
            streamed_c.push_str(&c);
            streamed_calls.extend(tcs);
        }
        let (tc, tcs) = parser.finish();
        streamed_c.push_str(&tc);
        streamed_calls.extend(tcs);
        assert!(streamed_c.trim().is_empty());
        assert_eq!(streamed_calls, batch_calls);
        assert_eq!(resolve_tool_finish_reason("stop", &parser), "tool_calls");
    }
}
