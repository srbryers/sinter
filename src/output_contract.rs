//! Shared OpenAI-compatible output contract across Metal 4 (`src/server.rs`) and CUDA
//! (`src/cuda_server.rs`) backends.
//!
//! Formally verified by `specs/sinter_output_contract.spock` (`output_contract_bounded`,
//! `output_contract_liveness`, `unbounded_sinter_output_contract_proof`, and 4 negative
//! bug models: `bug_cuda_drops_timings`, `bug_plain_text_error_leak`,
//! `bug_splitter_eats_code_literal_think`, `bug_media_string_error_envelope`).

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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
}
