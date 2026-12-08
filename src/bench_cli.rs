//! Live OpenAI-compatible self-benchmarking CLI (`sinter bench`).
//!
//! Measures the workloads that actually govern coding-agent responsiveness:
//! 1. Cold agentic prefill (~4K tokens + tool schemas, unique run nonce)
//! 2. Multi-turn automatic prefix cache hit (Turn 2 & Turn 3, zero manual cache flags)
//! 3. Structured JSON decode throughput (`tg128`)
//! 4. Concurrent multi-client streaming batch throughput (`B=4` / `B=8` / custom)
//!
//! Implemented over `tokio::net::TcpStream` with zero extra crate dependencies so
//! TTFT is measured to the millisecond directly on the first SSE content delta.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

#[derive(Debug, Clone)]
pub struct BenchCliOptions {
    pub base_url: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub max_tokens: usize,
    pub prompt_tokens: usize,
    pub concurrencies: Vec<usize>,
    pub enable_thinking: bool,
    pub output_json: bool,
    pub output_markdown: bool,
    pub out_path: Option<String>,
}

impl Default for BenchCliOptions {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8089".to_string(),
            model: None,
            api_key: None,
            max_tokens: 128,
            prompt_tokens: 4096,
            concurrencies: vec![4],
            enable_thinking: false,
            output_json: false,
            output_markdown: false,
            out_path: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHttpUrl {
    pub host: String,
    pub port: u16,
    pub base_path: String,
}

pub fn parse_http_base_url(raw: &str) -> Result<ParsedHttpUrl, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported by `sinter bench` (got `{raw}`)"))?;
    let (host_port, path_raw) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (host, port) = if let Some(colon) = host_port.rfind(':') {
        let h = &host_port[..colon];
        let p = host_port[colon + 1..]
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL `{raw}`"))?;
        (h.to_string(), p)
    } else {
        (host_port.to_string(), 80)
    };
    if host.is_empty() {
        return Err(format!("missing host in URL `{raw}`"));
    }
    let clean_path = path_raw.trim_end_matches('/').trim_end_matches("/v1").to_string();
    Ok(ParsedHttpUrl {
        host,
        port,
        base_path: clean_path,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnBenchResult {
    pub name: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub wall_ms: f64,
    pub ttft_speedup_vs_cold: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConcurrencyBenchResult {
    pub concurrency: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub total_completion_tokens: usize,
    pub wall_ms: f64,
    pub aggregate_tok_s: f64,
    pub avg_client_tok_s: f64,
    pub p50_ttft_ms: f64,
    pub p95_ttft_ms: f64,
    pub avg_cache_hit_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LiveBenchReport {
    pub sinter_cli_version: String,
    pub server_url: String,
    pub model_id: String,
    pub server_version: Option<String>,
    pub device_name: Option<String>,
    pub metal_backend: Option<String>,
    pub kv_mode: Option<String>,
    pub warmup_ms: f64,
    pub turns: Vec<TurnBenchResult>,
    pub json_decode: TurnBenchResult,
    pub concurrency_runs: Vec<ConcurrencyBenchResult>,
}

#[derive(Debug, Default, Clone)]
struct StreamMetrics {
    text: String,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    delta_chunks: usize,
    ttft_ms: f64,
    wall_ms: f64,
}

#[derive(Debug, Default, Clone)]
struct ParsedSseLine {
    delta_text: String,
    prompt_tokens: Option<usize>,
    cached_tokens: Option<usize>,
    completion_tokens: Option<usize>,
    done: bool,
}

fn parse_sse_data_line(line: &str) -> Option<ParsedSseLine> {
    let trimmed = line.trim();
    let payload = trimmed.strip_prefix("data:")?.trim();
    if payload.is_empty() {
        return None;
    }
    if payload == "[DONE]" {
        return Some(ParsedSseLine {
            done: true,
            ..Default::default()
        });
    }
    let val: Value = serde_json::from_str(payload).ok()?;
    let mut out = ParsedSseLine::default();
    if let Some(choice) = val.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) {
        if let Some(delta) = choice.get("delta") {
            if let Some(s) = delta.get("content").and_then(|v| v.as_str()) {
                out.delta_text.push_str(s);
            }
            if let Some(s) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                out.delta_text.push_str(s);
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(f) = tc.get("function") {
                        if let Some(name) = f.get("name").and_then(|v| v.as_str()) {
                            out.delta_text.push_str(name);
                        }
                        if let Some(args) = f.get("arguments").and_then(|v| v.as_str()) {
                            out.delta_text.push_str(args);
                        }
                    }
                }
            }
        }
    }
    if let Some(usage) = val.get("usage").and_then(|u| u.as_object()) {
        if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
            out.prompt_tokens = Some(pt as usize);
        }
        if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
            out.completion_tokens = Some(ct as usize);
        }
        let cached = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|v| v.as_u64())
            .or_else(|| usage.get("cached_tokens").and_then(|v| v.as_u64()))
            .or_else(|| usage.get("cache_read_input_tokens").and_then(|v| v.as_u64()));
        if let Some(c) = cached {
            out.cached_tokens = Some(c as usize);
        }
    }
    Some(out)
}

async fn http_get_json(url: &ParsedHttpUrl, path: &str, api_key: Option<&str>) -> Result<Value, String> {
    let addr = format!("{}:{}", url.host, url.port);
    let mut stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(&addr))
        .await
        .map_err(|_| format!("timed out connecting to {addr}"))?
        .map_err(|e| format!("failed to connect to {addr}: {e}"))?;

    let full_path = format!("{}{}", url.base_path, path);
    let mut req = format!(
        "GET {full_path} HTTP/1.1\r\nHost: {addr}\r\nAccept: application/json\r\nConnection: close\r\n"
    );
    if let Some(k) = api_key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("write GET failed: {e}"))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .await
        .map_err(|e| format!("read GET failed: {e}"))?;
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing headers)".to_string())?;
    let header_str = String::from_utf8_lossy(&raw[..sep]);
    let status_line = header_str.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(format!("GET {full_path} returned `{status_line}`"));
    }
    let is_chunked = header_str
        .lines()
        .any(|l| l.to_ascii_lowercase().contains("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body_bytes = if is_chunked {
        decode_chunked_body(&raw[sep + 4..])?
    } else {
        raw[sep + 4..].to_vec()
    };
    serde_json::from_slice(&body_bytes).map_err(|e| format!("invalid JSON from {full_path}: {e}"))
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let crlf = raw[pos..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "malformed chunked header".to_string())?;
        let size_line = std::str::from_utf8(&raw[pos..pos + crlf])
            .map_err(|_| "invalid utf8 in chunk size".to_string())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_line, 16)
            .map_err(|_| format!("invalid hex chunk size `{size_line}`"))?;
        pos += crlf + 2;
        if size == 0 {
            break;
        }
        if pos + size > raw.len() {
            return Err("truncated chunked body".to_string());
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size;
        if pos + 2 <= raw.len() && &raw[pos..pos + 2] == b"\r\n" {
            pos += 2;
        }
    }
    Ok(out)
}

async fn post_chat_stream(
    url: &ParsedHttpUrl,
    api_key: Option<&str>,
    body: &Value,
) -> Result<StreamMetrics, String> {
    let addr = format!("{}:{}", url.host, url.port);
    let body_bytes = serde_json::to_vec(body).map_err(|e| format!("serialize request: {e}"))?;
    let mut stream = tokio::time::timeout(Duration::from_secs(15), TcpStream::connect(&addr))
        .await
        .map_err(|_| format!("timed out connecting to {addr}"))?
        .map_err(|e| format!("failed to connect to {addr}: {e}"))?;
    let _ = stream.set_nodelay(true);

    let full_path = format!("{}/v1/chat/completions", url.base_path);
    let mut req = format!(
        "POST {full_path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n",
        body_bytes.len()
    );
    if let Some(k) = api_key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    req.push_str("\r\n");

    let start = Instant::now();
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("write headers: {e}"))?;
    stream
        .write_all(&body_bytes)
        .await
        .map_err(|e| format!("write body: {e}"))?;
    stream.flush().await.map_err(|e| format!("flush: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .await
        .map_err(|e| format!("read status: {e}"))?;
    if !status_line.contains(" 200 ") {
        let mut err_body = String::new();
        let _ = reader.read_to_string(&mut err_body).await;
        return Err(format!(
            "POST {full_path} returned `{}`: {}",
            status_line.trim(),
            err_body.chars().take(240).collect::<String>()
        ));
    }

    let mut is_chunked = false;
    loop {
        let mut h = String::new();
        let n = reader
            .read_line(&mut h)
            .await
            .map_err(|e| format!("read header: {e}"))?;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        let low = h.to_ascii_lowercase();
        if low.starts_with("transfer-encoding:") && low.contains("chunked") {
            is_chunked = true;
        }
    }

    let mut metrics = StreamMetrics::default();
    let mut first_token_ms: Option<f64> = None;
    let mut sse_buf = String::new();

    let mut handle_line = |line: &str| -> bool {
        if let Some(parsed) = parse_sse_data_line(line) {
            if !parsed.delta_text.is_empty() {
                if first_token_ms.is_none() {
                    first_token_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                }
                metrics.delta_chunks += 1;
                metrics.text.push_str(&parsed.delta_text);
            }
            if let Some(pt) = parsed.prompt_tokens {
                metrics.prompt_tokens = pt;
            }
            if let Some(ct) = parsed.completion_tokens {
                metrics.completion_tokens = ct;
            }
            if let Some(cached) = parsed.cached_tokens {
                metrics.cached_tokens = cached;
            }
            if parsed.done {
                return true;
            }
        }
        false
    };

    if is_chunked {
        loop {
            let mut size_line = String::new();
            let n = reader
                .read_line(&mut size_line)
                .await
                .map_err(|e| format!("read chunk size: {e}"))?;
            if n == 0 {
                break;
            }
            let size_hex = size_line.split(';').next().unwrap_or("").trim();
            if size_hex.is_empty() {
                continue;
            }
            let chunk_len = usize::from_str_radix(size_hex, 16)
                .map_err(|_| format!("invalid chunk size `{size_hex}`"))?;
            if chunk_len == 0 {
                break;
            }
            let mut chunk = vec![0u8; chunk_len];
            reader
                .read_exact(&mut chunk)
                .await
                .map_err(|e| format!("read chunk payload: {e}"))?;
            // Consume trailing CRLF after chunk payload
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf).await;
            sse_buf.push_str(&String::from_utf8_lossy(&chunk));
            let mut saw_done = false;
            while let Some(nl) = sse_buf.find('\n') {
                let line = sse_buf[..nl].to_string();
                sse_buf.drain(..=nl);
                if handle_line(&line) {
                    saw_done = true;
                }
            }
            if saw_done {
                break;
            }
        }
    } else {
        loop {
            let mut line = String::new();
            let n = reader
                .read_line(&mut line)
                .await
                .map_err(|e| format!("read SSE line: {e}"))?;
            if n == 0 {
                break;
            }
            if handle_line(&line) {
                break;
            }
        }
    }

    metrics.wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    metrics.ttft_ms = first_token_ms.unwrap_or(metrics.wall_ms);
    if metrics.completion_tokens == 0 {
        metrics.completion_tokens = metrics.delta_chunks.max(1);
    }
    Ok(metrics)
}

fn build_agentic_tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line range from a file inside the workspace.",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search workspace files using ripgrep.",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string" },
                        "glob": { "type": "string" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Apply a targeted text replacement in a workspace file.",
                "parameters": {
                    "type": "object",
                    "required": ["path", "target", "replacement"],
                    "properties": {
                        "path": { "type": "string" },
                        "target": { "type": "string" },
                        "replacement": { "type": "string" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a shell command in the workspace and return stdout/stderr.",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": { "type": "string" },
                        "timeout_ms": { "type": "integer" }
                    }
                }
            }
        }
    ])
}

/// Builds a realistic coding-agent system prompt + workspace snapshot sized roughly
/// to `target_tokens` (~3.7 chars/token), tagged with `run_nonce` so Turn 1 is guaranteed cold.
pub fn build_agentic_system_prompt(target_tokens: usize, run_nonce: &str) -> String {
    let target_chars = target_tokens.saturating_mul(15) / 4; // ~3.75 chars/token
    let mut out = format!(
        "You are a concise, precise systems engineer assisting with a Rust and TypeScript repository.\n\
         Session nonce: {run_nonce}\n\
         Rules:\n\
         - Answer directly in plain text unless JSON is explicitly requested.\n\
         - Cite exact module names, line offsets, and concrete numbers from the repository context below.\n\
         - Never invent APIs or files not listed in the snapshot.\n\n\
         ## Repository Context Snapshot\n"
    );
    let mut module_idx = 0usize;
    while out.len() < target_chars {
        module_idx += 1;
        out.push_str(&format!(
            "\n### src/module_{module_idx:03}.rs\n\
             ```rust\n\
             pub struct PipelineStage{module_idx:03} {{\n\
                 pub id: u32,\n\
                 pub max_batch: usize,\n\
                 pub cache_slots: usize,\n\
                 pub kv_quant_bits: u8,\n\
             }}\n\
             impl PipelineStage{module_idx:03} {{\n\
                 pub fn estimate_working_set_kb(&self, seq_len: usize) -> usize {{\n\
                     let per_tok = (self.kv_quant_bits as usize * 64) / 8;\n\
                     seq_len.saturating_mul(per_tok).saturating_mul(self.max_batch) / 1024\n\
                 }}\n\
                 pub fn checkpoint_stride(&self) -> usize {{ 4096 + ({module_idx} % 16) * 64 }}\n\
             }}\n\
             ```\n"
        ));
    }
    out
}

fn build_chat_body(
    model: &str,
    messages: Value,
    tools: Option<Value>,
    max_tokens: usize,
    enable_thinking: bool,
) -> Value {
    let mut obj = json!({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true },
        "chat_template_kwargs": { "enable_thinking": enable_thinking },
        "reasoning_effort": if enable_thinking { "medium" } else { "none" }
    });
    if let Some(t) = tools {
        obj["tools"] = t;
    }
    obj
}

fn metrics_to_turn_result(
    name: &str,
    m: &StreamMetrics,
    cold_ttft_ms: Option<f64>,
) -> TurnBenchResult {
    let decode_ms = (m.wall_ms - m.ttft_ms).max(1.0);
    let decode_tokens = m.completion_tokens.saturating_sub(1).max(1);
    let decode_tok_s = decode_tokens as f64 / (decode_ms / 1000.0);
    let uncached_prompt = m.prompt_tokens.saturating_sub(m.cached_tokens).max(1);
    let prefill_tok_s = if m.ttft_ms > 0.5 {
        uncached_prompt as f64 / (m.ttft_ms / 1000.0)
    } else {
        0.0
    };
    let cache_hit_pct = if m.prompt_tokens > 0 {
        (m.cached_tokens as f64 / m.prompt_tokens as f64) * 100.0
    } else {
        0.0
    };
    let speedup = cold_ttft_ms.map(|cold| if m.ttft_ms > 0.1 { cold / m.ttft_ms } else { 0.0 });
    TurnBenchResult {
        name: name.to_string(),
        prompt_tokens: m.prompt_tokens,
        cached_tokens: m.cached_tokens,
        cache_hit_pct,
        completion_tokens: m.completion_tokens,
        ttft_ms: m.ttft_ms,
        prefill_tok_s,
        decode_tok_s,
        wall_ms: m.wall_ms,
        ttft_speedup_vs_cold: speedup,
    }
}

pub fn percentile_f64(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (sorted.len() - 1) as f64 * p.clamp(0.0, 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
    }
}

pub fn format_markdown_report(r: &LiveBenchReport) -> String {
    let mut s = String::new();
    let chip = r.device_name.as_deref().unwrap_or("Unknown device");
    let srv_ver = r.server_version.as_deref().unwrap_or("unknown");
    s.push_str(&format!(
        "### Live Agentic Benchmark (`{}` on `{}`)\n\n",
        r.model_id, chip
    ));
    s.push_str(&format!(
        "- Server: `{}` (version `{}`, backend `{}`, KV `{}`)\n\n",
        r.server_url,
        srv_ver,
        r.metal_backend.as_deref().unwrap_or("n/a"),
        r.kv_mode.as_deref().unwrap_or("n/a"),
    ));
    s.push_str("| Workload | Prompt tok | Cached tok | Cache hit | TTFT (ms) | TTFT Speedup | Decode (tok/s) |\n");
    s.push_str("|---|---:|---:|---:|---:|---:|---:|\n");
    for t in &r.turns {
        let sp = t
            .ttft_speedup_vs_cold
            .map(|v| format!("{v:.1}x"))
            .unwrap_or_else(|| "1.0x".to_string());
        s.push_str(&format!(
            "| {} | {} | {} | {:.1}% | {:.1} | {} | {:.1} |\n",
            t.name, t.prompt_tokens, t.cached_tokens, t.cache_hit_pct, t.ttft_ms, sp, t.decode_tok_s
        ));
    }
    s.push_str(&format!(
        "| {} | {} | {} | {:.1}% | {:.1} | — | {:.1} |\n",
        r.json_decode.name,
        r.json_decode.prompt_tokens,
        r.json_decode.cached_tokens,
        r.json_decode.cache_hit_pct,
        r.json_decode.ttft_ms,
        r.json_decode.decode_tok_s
    ));
    if !r.concurrency_runs.is_empty() {
        s.push_str("\n| Concurrency | Success | Aggregate tok/s | Avg Client tok/s | p50 TTFT (ms) | p95 TTFT (ms) | Avg Cache Hit |\n");
        s.push_str("|---:|---:|---:|---:|---:|---:|---:|\n");
        for c in &r.concurrency_runs {
            s.push_str(&format!(
                "| B={} | {}/{} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1}% |\n",
                c.concurrency,
                c.succeeded,
                c.concurrency,
                c.aggregate_tok_s,
                c.avg_client_tok_s,
                c.p50_ttft_ms,
                c.p95_ttft_ms,
                c.avg_cache_hit_pct
            ));
        }
    }
    s
}

pub fn run_bench_cli(opts: BenchCliOptions) -> Result<(), String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to start tokio runtime: {e}"))?;
    rt.block_on(run_bench_async(opts))
}

async fn run_bench_async(opts: BenchCliOptions) -> Result<(), String> {
    let parsed_url = parse_http_base_url(&opts.base_url)?;
    let models_json = http_get_json(&parsed_url, "/v1/models", opts.api_key.as_deref()).await?;
    let first_model = models_json
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|a| a.first());

    let model_id = opts
        .model
        .clone()
        .or_else(|| first_model.and_then(|m| m.get("id")).and_then(|v| v.as_str()).map(|s| s.to_string()))
        .ok_or_else(|| "could not discover a model id from /v1/models; pass --model <id>".to_string())?;

    let sinter_meta = first_model.and_then(|m| m.get("sinter"));
    let server_version = sinter_meta
        .and_then(|s| s.get("version"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let device_name = sinter_meta
        .and_then(|s| s.get("device"))
        .and_then(|d| d.get("name"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| {
            #[cfg(target_os = "macos")]
            {
                crate::metal4::probe_device_profile().ok().map(|p| p.name)
            }
            #[cfg(not(target_os = "macos"))]
            {
                crate::cuda::CudaContext::new(0).ok().map(|c| c.summary.name.clone())
            }
        });
    let metal_backend = sinter_meta
        .and_then(|s| s.get("metal_backend"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let kv_mode = sinter_meta
        .and_then(|s| s.get("device"))
        .and_then(|d| d.get("kv_mode"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    if !opts.output_json && !opts.output_markdown {
        eprintln!(
            "sinter bench {} -> {} (model: {}, device: {})",
            env!("CARGO_PKG_VERSION"),
            opts.base_url,
            model_id,
            device_name.as_deref().unwrap_or("unknown")
        );
    }

    // Warmup ping (absorbs --lazy weight load before timed workloads)
    let warm_t0 = Instant::now();
    let warm_body = build_chat_body(
        &model_id,
        json!([{"role": "user", "content": "Say ok."}]),
        None,
        4,
        false,
    );
    let _ = post_chat_stream(&parsed_url, opts.api_key.as_deref(), &warm_body).await?;
    let warmup_ms = warm_t0.elapsed().as_secs_f64() * 1000.0;

    let nonce = format!(
        "bench-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let sys_prompt = build_agentic_system_prompt(opts.prompt_tokens, &nonce);
    let tools = build_agentic_tools();

    // Workload 1: Cold Turn 1 (~4K prompt + tools)
    let turn1_msgs = json!([
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Summarize how PipelineStage001 computes estimate_working_set_kb and checkpoint_stride in 4 concise bullet points."}
    ]);
    let t1_m = post_chat_stream(
        &parsed_url,
        opts.api_key.as_deref(),
        &build_chat_body(&model_id, turn1_msgs, Some(tools.clone()), opts.max_tokens, opts.enable_thinking),
    )
    .await?;
    let t1 = metrics_to_turn_result("Agentic Turn 1 (cold)", &t1_m, None);

    // Workload 2: Warm Turn 2 (automatic prefix reuse, zero manual cache_control)
    let turn2_msgs = json!([
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Summarize how PipelineStage001 computes estimate_working_set_kb and checkpoint_stride in 4 concise bullet points."},
        {"role": "assistant", "content": t1_m.text},
        {"role": "user", "content": "Now compare PipelineStage005 and PipelineStage010 checkpoint_stride values and show the exact formula result for each."}
    ]);
    let t2_m = post_chat_stream(
        &parsed_url,
        opts.api_key.as_deref(),
        &build_chat_body(&model_id, turn2_msgs, Some(tools.clone()), opts.max_tokens, opts.enable_thinking),
    )
    .await?;
    let t2 = metrics_to_turn_result("Agentic Turn 2 (auto cache)", &t2_m, Some(t1.ttft_ms));

    // Workload 3: Warm Turn 3 (deeper multi-turn + structured JSON answer)
    let turn3_msgs = json!([
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Summarize how PipelineStage001 computes estimate_working_set_kb and checkpoint_stride in 4 concise bullet points."},
        {"role": "assistant", "content": t1_m.text},
        {"role": "user", "content": "Now compare PipelineStage005 and PipelineStage010 checkpoint_stride values and show the exact formula result for each."},
        {"role": "assistant", "content": t2_m.text},
        {"role": "user", "content": "Output a compact JSON array of objects for stages 1 through 6 with keys stage, stride, and kv_bits_int8."}
    ]);
    let t3_m = post_chat_stream(
        &parsed_url,
        opts.api_key.as_deref(),
        &build_chat_body(&model_id, turn3_msgs, Some(tools.clone()), opts.max_tokens, opts.enable_thinking),
    )
    .await?;
    let t3 = metrics_to_turn_result("Agentic Turn 3 (auto cache + JSON)", &t3_m, Some(t1.ttft_ms));

    // Workload 4: Short-prompt structured JSON decode (peak speculative decode throughput)
    let json_msgs = json!([
        {"role": "user", "content": "Return ONLY a valid JSON array of 10 objects, each with fields id (1..10), service, region, port (8001..8010), and status (\"healthy\"). No markdown fences."}
    ]);
    let json_m = post_chat_stream(
        &parsed_url,
        opts.api_key.as_deref(),
        &build_chat_body(&model_id, json_msgs, None, opts.max_tokens, opts.enable_thinking),
    )
    .await?;
    let json_decode = metrics_to_turn_result("Structured JSON Decode", &json_m, None);

    // Workload 5: Concurrent multi-client streaming batch (shared agentic prefix)
    let mut concurrency_runs = Vec::new();
    for &c in &opts.concurrencies {
        if c == 0 {
            continue;
        }
        let batch_start = Instant::now();
        let mut handles = Vec::with_capacity(c);
        for slot in 0..c {
            let url_c = parsed_url.clone();
            let key_c = opts.api_key.clone();
            let model_c = model_id.clone();
            let sys_c = sys_prompt.clone();
            let tools_c = tools.clone();
            let max_tok = opts.max_tokens;
            let think = opts.enable_thinking;
            handles.push(tokio::spawn(async move {
                let stage_num = (slot + 1) * 2;
                let msgs = json!([
                    {"role": "system", "content": sys_c},
                    {"role": "user", "content": format!(
                        "Client #{}: Do NOT call any tools; answer directly from the Repository Context Snapshot above. \
                         Write a valid JSON object for PipelineStage{stage_num:03} with keys stage, struct_name, fields (array), \
                         checkpoint_stride_formula, working_set_kb_at_4k, and a 3-sentence engineering explanation.",
                        slot + 1
                    )}
                ]);
                let body = build_chat_body(&model_c, msgs, Some(tools_c), max_tok, think);
                post_chat_stream(&url_c, key_c.as_deref(), &body).await
            }));
        }
        let mut succeeded = 0usize;
        let mut failed = 0usize;
        let mut total_comp = 0usize;
        let mut ttfts = Vec::with_capacity(c);
        let mut client_tok_s_sum = 0.0f64;
        let mut hit_pct_sum = 0.0f64;

        for h in handles {
            match h.await {
                Ok(Ok(m)) if !m.text.trim().is_empty() => {
                    succeeded += 1;
                    total_comp += m.completion_tokens;
                    ttfts.push(m.ttft_ms);
                    let dec_ms = (m.wall_ms - m.ttft_ms).max(1.0);
                    client_tok_s_sum += m.completion_tokens.saturating_sub(1).max(1) as f64 / (dec_ms / 1000.0);
                    if m.prompt_tokens > 0 {
                        hit_pct_sum += (m.cached_tokens as f64 / m.prompt_tokens as f64) * 100.0;
                    }
                }
                _ => {
                    failed += 1;
                }
            }
        }
        let wall_ms = batch_start.elapsed().as_secs_f64() * 1000.0;
        let aggregate_tok_s = if wall_ms > 0.5 {
            total_comp as f64 / (wall_ms / 1000.0)
        } else {
            0.0
        };
        concurrency_runs.push(ConcurrencyBenchResult {
            concurrency: c,
            succeeded,
            failed,
            total_completion_tokens: total_comp,
            wall_ms,
            aggregate_tok_s,
            avg_client_tok_s: if succeeded > 0 { client_tok_s_sum / succeeded as f64 } else { 0.0 },
            p50_ttft_ms: percentile_f64(&ttfts, 0.50),
            p95_ttft_ms: percentile_f64(&ttfts, 0.95),
            avg_cache_hit_pct: if succeeded > 0 { hit_pct_sum / succeeded as f64 } else { 0.0 },
        });
    }

    let report = LiveBenchReport {
        sinter_cli_version: env!("CARGO_PKG_VERSION").to_string(),
        server_url: opts.base_url,
        model_id,
        server_version,
        device_name,
        metal_backend,
        kv_mode,
        warmup_ms,
        turns: vec![t1, t2, t3],
        json_decode,
        concurrency_runs,
    };

    if let Some(ref out_path) = opts.out_path {
        let json_str = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize report: {e}"))?;
        std::fs::write(out_path, json_str)
            .map_err(|e| format!("failed to write `{out_path}`: {e}"))?;
    }

    if opts.output_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| format!("serialize: {e}"))?
        );
    } else if opts.output_markdown {
        print!("{}", format_markdown_report(&report));
    } else {
        println!();
        print!("{}", format_markdown_report(&report));
        println!("Warmup ping: {:.1} ms", report.warmup_ms);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_http_base_url_handles_ports_and_v1_suffix() {
        let a = parse_http_base_url("http://127.0.0.1:8089").unwrap();
        assert_eq!(a.host, "127.0.0.1");
        assert_eq!(a.port, 8089);
        assert_eq!(a.base_path, "");

        let b = parse_http_base_url("http://localhost:8000/v1/").unwrap();
        assert_eq!(b.host, "localhost");
        assert_eq!(b.port, 8000);
        assert_eq!(b.base_path, "");

        assert!(parse_http_base_url("https://example.com").is_err());
    }

    #[test]
    fn decode_chunked_body_reassembles_split_hex_frames() {
        let raw = b"5\r\nhello\r\n7;ext=1\r\n, world\r\n0\r\n\r\n";
        let decoded = decode_chunked_body(raw).unwrap();
        assert_eq!(decoded, b"hello, world");
    }

    #[test]
    fn parse_sse_data_line_extracts_delta_and_cached_usage() {
        let d = parse_sse_data_line(
            r#"data: {"choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":4200,"completion_tokens":64,"prompt_tokens_details":{"cached_tokens":4150}}}"#,
        )
        .unwrap();
        assert_eq!(d.delta_text, "hi");
        assert_eq!(d.prompt_tokens, Some(4200));
        assert_eq!(d.cached_tokens, Some(4150));
        assert_eq!(d.completion_tokens, Some(64));
        assert!(!d.done);

        let done = parse_sse_data_line("data: [DONE]").unwrap();
        assert!(done.done);

        let tc = parse_sse_data_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"read_file","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#,
        )
        .unwrap();
        assert!(tc.delta_text.contains("read_file"));
        assert!(tc.delta_text.contains("a.rs"));
    }

    #[test]
    fn agentic_prompt_and_markdown_report_format_cleanly() {
        let p = build_agentic_system_prompt(2048, "nonce-42");
        assert!(p.contains("nonce-42"));
        assert!(p.len() >= 2048 * 3);
        assert_eq!(percentile_f64(&[10.0, 50.0, 20.0, 90.0], 0.50), 35.0);
        assert!((percentile_f64(&[10.0, 50.0, 20.0, 90.0], 0.95) - 84.0).abs() < 1e-6);

        let report = LiveBenchReport {
            sinter_cli_version: "0.30.0".to_string(),
            server_url: "http://127.0.0.1:8089".to_string(),
            model_id: "unsloth/Qwen4-35B-A3B-MLX-4bit".to_string(),
            server_version: Some("0.30.0".to_string()),
            device_name: Some("Apple M3 Ultra".to_string()),
            metal_backend: Some("metal4".to_string()),
            kv_mode: Some("int8".to_string()),
            warmup_ms: 120.0,
            turns: vec![TurnBenchResult {
                name: "Agentic Turn 1 (cold)".to_string(),
                prompt_tokens: 4100,
                cached_tokens: 0,
                cache_hit_pct: 0.0,
                completion_tokens: 128,
                ttft_ms: 2100.0,
                prefill_tok_s: 1952.0,
                decode_tok_s: 112.0,
                wall_ms: 3200.0,
                ttft_speedup_vs_cold: None,
            }],
            json_decode: TurnBenchResult {
                name: "Structured JSON Decode".to_string(),
                prompt_tokens: 55,
                cached_tokens: 0,
                cache_hit_pct: 0.0,
                completion_tokens: 128,
                ttft_ms: 48.0,
                prefill_tok_s: 1145.0,
                decode_tok_s: 215.0,
                wall_ms: 640.0,
                ttft_speedup_vs_cold: None,
            },
            concurrency_runs: vec![ConcurrencyBenchResult {
                concurrency: 4,
                succeeded: 4,
                failed: 0,
                total_completion_tokens: 512,
                wall_ms: 2400.0,
                aggregate_tok_s: 213.3,
                avg_client_tok_s: 54.0,
                p50_ttft_ms: 145.0,
                p95_ttft_ms: 190.0,
                avg_cache_hit_pct: 96.5,
            }],
        };
        let md = format_markdown_report(&report);
        assert!(md.contains("Apple M3 Ultra"));
        assert!(md.contains("Agentic Turn 1 (cold)"));
        assert!(md.contains("B=4"));
        assert!(md.contains("4/4"));
    }
}
