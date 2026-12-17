//! Native media-backend orchestration for Sinter (`POST /v1/images/generations`,
//! `POST /v1/videos/generations`).
//!
//! Coordinates single-GPU memory handoff with `sd-server` (`/sdcpp/v1/img_gen`,
//! `/sdcpp/v1/vid_gen`, `/sdcpp/v1/jobs/{id}`), maps friendly model names
//! (`flux3-klein`, `qwen-image-2.1`, `ltx-2.5`) to `sd-server` recipes/components,
//! and atomically saves generated media under `media_out_dir`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[derive(Debug, Clone)]
pub struct MediaBackendConfig {
    pub base_url: String,
    pub out_dir: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MediaModelInfo {
    pub id: String,
    pub label: String,
    pub kind: String,
    pub speed_hint: String,
    pub description: String,
    pub installed: bool,
}

#[derive(Debug, Deserialize)]
pub struct ImageGenRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub cfg_scale: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub cache_mode: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub ref_images: Option<Vec<String>>,
    #[serde(default)]
    pub model_override: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct VideoGenRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default, alias = "video_frames")]
    pub frames: Option<u32>,
    #[serde(default)]
    pub fps: Option<u32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub cfg_scale: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub init_image: Option<String>,
    #[serde(default)]
    pub output_format: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub model_override: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedUrl {
    host: String,
    port: u16,
    base_path: String,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, String> {
    let stripped = url
        .trim()
        .strip_prefix("http://")
        .ok_or_else(|| format!("Media backend URL must start with http:// (got `{url}`)"))?;
    let (host_port, base_path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], stripped[idx..].trim_end_matches('/').to_string()),
        None => (stripped, String::new()),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => {
            let port_num = p
                .parse::<u16>()
                .map_err(|_| format!("Invalid port in media URL `{url}`"))?;
            (h.to_string(), port_num)
        }
        None => (host_port.to_string(), 80),
    };
    if host.is_empty() {
        return Err(format!("Empty host in media URL `{url}`"));
    }
    Ok(ParsedUrl {
        host,
        port,
        base_path,
    })
}

pub fn parse_size_str(size: &str) -> Result<(u32, u32), String> {
    let (ws, hs) = size
        .trim()
        .split_once('x')
        .or_else(|| size.trim().split_once('X'))
        .ok_or_else(|| format!("Invalid size `{size}` (expected WxH, e.g. 1024x1024)"))?;
    let w = ws
        .parse::<u32>()
        .map_err(|_| format!("Invalid width in size `{size}`"))?;
    let h = hs
        .parse::<u32>()
        .map_err(|_| format!("Invalid height in size `{size}`"))?;
    if w < 64 || h < 64 || w > 4096 || h > 4096 {
        return Err(format!("Dimensions {w}x{h} out of supported range 64..=4096"));
    }
    Ok((w, h))
}

struct ImagePreset {
    canonical_name: &'static str,
    model_block: Value,
    default_steps: u32,
    default_cfg: f32,
    default_method: &'static str,
    default_cache_mode: &'static str,
}

fn resolve_image_preset(model_name: Option<&str>) -> Result<ImagePreset, String> {
    let key = model_name.unwrap_or("flux3-klein").trim().to_ascii_lowercase();
    match key.as_str() {
        "" | "flux3" | "flux3-klein" | "flux-3-klein" | "flux3-image-klein" => Ok(ImagePreset {
            canonical_name: "flux3-klein",
            model_block: json!({
                "recipe": "flux3-klein",
                "models": {
                    "diffusion_model": "diffusion_models/flux3-image-klein-Q8_0.gguf",
                    "llm": "text_encoders/Qwen3VL-4B-Instruct-Q8_0.gguf",
                    "vae": "vae/flux2_ae.safetensors"
                }
            }),
            default_steps: 16,
            default_cfg: 1.0,
            default_method: "euler",
            default_cache_mode: "taylorseer",
        }),
        "qwen-image-2.1" | "qwen-image-21" | "qwen-image" | "qwen2.1" => Ok(ImagePreset {
            canonical_name: "qwen-image-2.1",
            model_block: json!({
                "recipe": "qwen-image-21",
                "models": {
                    "diffusion_model": "diffusion_models/qwen_image_2.1-Q8_0.gguf",
                    "llm": "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf",
                    "llm_vision": "text_encoders/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
                    "vae": "vae/qwen_image_2.1_vae_bf16.safetensors"
                }
            }),
            default_steps: 20,
            default_cfg: 4.0,
            default_method: "euler",
            default_cache_mode: "taylorseer",
        }),
        other => Err(format!(
            "Unsupported image model `{other}` (supported: `flux3-klein`, `qwen-image-2.1`, or pass `model_override`)"
        )),
    }
}

struct VideoPreset {
    canonical_name: &'static str,
    model_block: Value,
    default_width: u32,
    default_height: u32,
    default_frames: u32,
    default_fps: u32,
    default_steps: u32,
    default_cfg: f32,
}

fn resolve_video_preset(model_name: Option<&str>) -> Result<VideoPreset, String> {
    let key = model_name.unwrap_or("ltx-2.5").trim().to_ascii_lowercase();
    match key.as_str() {
        "" | "ltx-2.5" | "ltx25" | "ltx25-distilled" | "ltx-2.5-distilled" => Ok(VideoPreset {
            canonical_name: "ltx-2.5",
            model_block: json!({
                "recipe": "ltx25-dev",
                "models": {
                    "diffusion_model": "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
                    "llm": "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                    "vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
                    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors"
                }
            }),
            default_width: 768,
            default_height: 512,
            default_frames: 49,
            default_fps: 24,
            default_steps: 8,
            default_cfg: 1.0,
        }),
        other => Err(format!(
            "Unsupported video model `{other}` (supported: `ltx-2.5`, or pass `model_override`)"
        )),
    }
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err("Malformed chunked HTTP response: missing chunk size CRLF".to_string());
        };
        let line = std::str::from_utf8(&raw[pos..pos + rel_crlf])
            .map_err(|_| "Malformed chunked HTTP size line".to_string())?;
        let hex_len = line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_len, 16)
            .map_err(|_| format!("Invalid chunk size `{hex_len}`"))?;
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            break;
        }
        if pos + chunk_len > raw.len() {
            return Err("Truncated chunked HTTP response body".to_string());
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if pos + 2 <= raw.len() && &raw[pos..pos + 2] == b"\r\n" {
            pos += 2;
        }
    }
    Ok(out)
}

async fn http_json_request(
    base_url: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
    timeout_secs: u64,
) -> Result<(u16, Value), String> {
    let parsed = parse_http_url(base_url)?;
    let addr = format!("{}:{}", parsed.host, parsed.port);
    let full_path = format!("{}{}", parsed.base_path, path);

    let payload = match body {
        Some(v) => serde_json::to_vec(v).map_err(|e| format!("JSON serialize error: {e}"))?,
        None => Vec::new(),
    };

    let mut req_buf = Vec::with_capacity(256 + payload.len());
    req_buf.extend_from_slice(format!("{method} {full_path} HTTP/1.1\r\n").as_bytes());
    req_buf.extend_from_slice(format!("Host: {}:{}\r\n", parsed.host, parsed.port).as_bytes());
    req_buf.extend_from_slice(b"Connection: close\r\n");
    if body.is_some() {
        req_buf.extend_from_slice(b"Content-Type: application/json\r\n");
        req_buf.extend_from_slice(format!("Content-Length: {}\r\n", payload.len()).as_bytes());
    }
    req_buf.extend_from_slice(b"\r\n");
    req_buf.extend_from_slice(&payload);

    let fut = async {
        let mut stream = TcpStream::connect(&addr)
            .await
            .map_err(|e| format!("Failed connecting to media backend {addr}: {e}"))?;
        stream
            .write_all(&req_buf)
            .await
            .map_err(|e| format!("Failed writing request to {addr}: {e}"))?;
        stream
            .flush()
            .await
            .map_err(|e| format!("Failed flushing request to {addr}: {e}"))?;

        let mut resp_bytes = Vec::new();
        stream
            .read_to_end(&mut resp_bytes)
            .await
            .map_err(|e| format!("Failed reading response from {addr}: {e}"))?;
        Ok::<Vec<u8>, String>(resp_bytes)
    };

    let resp_bytes = tokio::time::timeout(Duration::from_secs(timeout_secs), fut)
        .await
        .map_err(|_| format!("Media backend request to {full_path} timed out after {timeout_secs}s"))??;

    let Some(hdr_end) = resp_bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("Malformed HTTP response from media backend (no header terminator)".to_string());
    };
    let hdr_str = std::str::from_utf8(&resp_bytes[..hdr_end])
        .map_err(|_| "Non-UTF8 HTTP response headers from media backend".to_string())?;
    let mut lines = hdr_str.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| "Empty HTTP status line from media backend".to_string())?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Invalid HTTP status line `{status_line}`"))?;

    let is_chunked = lines.any(|l| {
        let low = l.to_ascii_lowercase();
        low.starts_with("transfer-encoding:") && low.contains("chunked")
    });

    let raw_body = &resp_bytes[hdr_end + 4..];
    let body_bytes = if is_chunked {
        decode_chunked_body(raw_body)?
    } else {
        raw_body.to_vec()
    };

    let json_val: Value = serde_json::from_slice(&body_bytes).unwrap_or_else(|_| {
        json!({
            "raw": String::from_utf8_lossy(&body_bytes).chars().take(500).collect::<String>()
        })
    });
    Ok((status_code, json_val))
}

fn save_bytes_atomically(dir: &Path, filename: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("Failed creating media output dir {}: {e}", dir.display()))?;
    let final_path = dir.join(filename);
    let tmp_path = dir.join(format!(".{filename}.tmp"));
    let write_res = (|| -> Result<(), String> {
        let mut f = File::create(&tmp_path)
            .map_err(|e| format!("Failed creating temp file {}: {e}", tmp_path.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("Failed writing media bytes to {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("Failed syncing media file {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &final_path).map_err(|e| {
            format!(
                "Failed renaming {} -> {}: {e}",
                tmp_path.display(),
                final_path.display()
            )
        })
    })();
    if let Err(err) = write_res {
        if tmp_path.exists() {
            if let Err(rm_err) = fs::remove_file(&tmp_path) {
                eprintln!(
                    "[sinter/media] Failed removing temp file {}: {rm_err}",
                    tmp_path.display()
                );
            }
        }
        return Err(err);
    }
    Ok(final_path)
}

fn unix_ms_now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

async fn poll_sdcpp_job(base_url: &str, job_id: &str, max_wait_secs: u64) -> Result<Value, String> {
    let deadline = Instant::now() + Duration::from_secs(max_wait_secs);
    let job_path = format!("/sdcpp/v1/jobs/{job_id}");
    loop {
        if Instant::now() >= deadline {
            return Err(format!(
                "Media job `{job_id}` exceeded timeout of {max_wait_secs}s"
            ));
        }
        let (st, val) = http_json_request(base_url, "GET", &job_path, None, 30).await?;
        if st != 200 {
            return Err(format!("Polling `{job_path}` failed with HTTP {st}: {val}"));
        }
        let status = val.get("status").and_then(|v| v.as_str()).unwrap_or("");
        match status {
            "completed" => return Ok(val),
            "failed" | "cancelled" => {
                let err_msg = val
                    .get("error")
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unknown error".to_string());
                return Err(format!("Media job `{job_id}` {status}: {err_msg}"));
            }
            _ => {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
    }
}

pub async fn run_image_generation(
    cfg: &MediaBackendConfig,
    req: ImageGenRequest,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let (width, height) = match (req.width, req.height, req.size.as_deref()) {
        (Some(w), Some(h), _) => (w, h),
        (_, _, Some(sz)) => parse_size_str(sz)?,
        (Some(w), None, None) => (w, w),
        (None, Some(h), None) => (h, h),
        (None, None, None) => (1024, 1024),
    };

    let (model_name, model_block, default_steps, default_cfg, default_method, default_cache) =
        if let Some(ov) = req.model_override {
            (
                req.model.clone().unwrap_or_else(|| "custom".to_string()),
                ov,
                16u32,
                1.0f32,
                "euler",
                "disabled",
            )
        } else {
            let p = resolve_image_preset(req.model.as_deref())?;
            (
                p.canonical_name.to_string(),
                p.model_block,
                p.default_steps,
                p.default_cfg,
                p.default_method,
                p.default_cache_mode,
            )
        };

    let steps = req.steps.unwrap_or(default_steps);
    let cfg_scale = req.cfg_scale.unwrap_or(default_cfg);
    let seed = req.seed.unwrap_or(-1);
    let cache_mode = req
        .cache_mode
        .unwrap_or_else(|| default_cache.to_string());

    let mut payload = json!({
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt.unwrap_or_default(),
        "width": width,
        "height": height,
        "seed": seed,
        "batch_count": 1,
        "model": model_block,
        "sample_params": {
            "sample_method": default_method,
            "sample_steps": steps,
            "guidance": {
                "txt_cfg": cfg_scale
            }
        },
        "cache_mode": cache_mode,
        "output_format": "png",
        "preview": "none"
    });
    if let Some(refs) = req.ref_images {
        if !refs.is_empty() {
            payload["ref_images"] = json!(refs);
        }
    }

    let (st, submit_val) =
        http_json_request(&cfg.base_url, "POST", "/sdcpp/v1/img_gen", Some(&payload), 60).await?;
    if st != 200 && st != 202 {
        return Err(format!(
            "sd-server /sdcpp/v1/img_gen rejected request (HTTP {st}): {submit_val}"
        ));
    }
    let job_id = submit_val
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("sd-server did not return a job id: {submit_val}"))?;

    let done = poll_sdcpp_job(&cfg.base_url, job_id, 900).await?;
    let b64 = done
        .pointer("/result/images/0/b64_json")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("Missing image b64_json in completed job `{job_id}`"))?;
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("Failed decoding PNG base64 from job `{job_id}`: {e}"))?;

    let ts = unix_ms_now();
    let safe_model: String = model_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' })
        .collect();
    let filename = format!("{ts}-{safe_model}.png");
    let saved_path = save_bytes_atomically(&cfg.out_dir, &filename, &png_bytes)?;

    let include_b64 = req.response_format.as_deref() != Some("path");
    let mut item = json!({
        "file_path": saved_path.display().to_string(),
        "width": width,
        "height": height,
        "bytes": png_bytes.len(),
        "revised_prompt": req.prompt
    });
    if include_b64 {
        item["b64_json"] = Value::String(b64.to_string());
    }

    Ok(json!({
        "created": (ts / 1000) as u64,
        "model": model_name,
        "job_id": job_id,
        "timing_ms": t0.elapsed().as_millis() as u64,
        "data": [item]
    }))
}

pub async fn run_video_generation(
    cfg: &MediaBackendConfig,
    req: VideoGenRequest,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let (model_name, model_block, dw, dh, df, dfps, dsteps, dcfg) =
        if let Some(ov) = req.model_override {
            (
                req.model.clone().unwrap_or_else(|| "custom".to_string()),
                ov,
                768u32,
                512u32,
                49u32,
                24u32,
                8u32,
                1.0f32,
            )
        } else {
            let p = resolve_video_preset(req.model.as_deref())?;
            (
                p.canonical_name.to_string(),
                p.model_block,
                p.default_width,
                p.default_height,
                p.default_frames,
                p.default_fps,
                p.default_steps,
                p.default_cfg,
            )
        };

    let width = req.width.unwrap_or(dw);
    let height = req.height.unwrap_or(dh);
    let frames = req.frames.unwrap_or(df);
    let fps = req.fps.unwrap_or(dfps);
    let steps = req.steps.unwrap_or(dsteps);
    let cfg_scale = req.cfg_scale.unwrap_or(dcfg);
    let seed = req.seed.unwrap_or(-1);
    let out_fmt = req
        .output_format
        .unwrap_or_else(|| "avi".to_string())
        .to_ascii_lowercase();

    let mut payload = json!({
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt.unwrap_or_default(),
        "width": width,
        "height": height,
        "video_frames": frames,
        "fps": fps,
        "seed": seed,
        "model": model_block,
        "sample_params": {
            "sample_method": "euler",
            "sample_steps": steps,
            "guidance": {
                "txt_cfg": cfg_scale
            }
        },
        "output_format": out_fmt,
        "preview": "none"
    });
    if let Some(init) = req.init_image {
        payload["init_image"] = Value::String(init);
    }

    let (st, submit_val) =
        http_json_request(&cfg.base_url, "POST", "/sdcpp/v1/vid_gen", Some(&payload), 60).await?;
    if st != 200 && st != 202 {
        return Err(format!(
            "sd-server /sdcpp/v1/vid_gen rejected request (HTTP {st}): {submit_val}"
        ));
    }
    let job_id = submit_val
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("sd-server did not return a job id: {submit_val}"))?;

    let done = poll_sdcpp_job(&cfg.base_url, job_id, 1800).await?;
    let b64 = done
        .pointer("/result/b64_json")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("Missing video b64_json in completed job `{job_id}`"))?;
    let video_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("Failed decoding video base64 from job `{job_id}`: {e}"))?;

    let ext = done
        .pointer("/result/output_format")
        .and_then(|v| v.as_str())
        .unwrap_or(&out_fmt);
    let actual_fps = done
        .pointer("/result/fps")
        .and_then(|v| v.as_u64())
        .unwrap_or(fps as u64);
    let actual_frames = done
        .pointer("/result/frame_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(frames as u64);

    let ts = unix_ms_now();
    let safe_model: String = model_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' })
        .collect();
    let filename = format!("{ts}-{safe_model}.{ext}");
    let saved_path = save_bytes_atomically(&cfg.out_dir, &filename, &video_bytes)?;

    let include_b64 = req.response_format.as_deref() == Some("b64_json");
    let mut item = json!({
        "file_path": saved_path.display().to_string(),
        "width": width,
        "height": height,
        "fps": actual_fps,
        "frames": actual_frames,
        "frame_count": actual_frames,
        "output_format": ext,
        "bytes": video_bytes.len()
    });
    if include_b64 {
        item["b64_json"] = Value::String(b64.to_string());
    }

    Ok(json!({
        "created": (ts / 1000) as u64,
        "model": model_name,
        "job_id": job_id,
        "timing_ms": t0.elapsed().as_millis() as u64,
        "data": [item]
    }))
}

pub async fn unload_media_models(cfg: &MediaBackendConfig) {
    match http_json_request(&cfg.base_url, "POST", "/sdcpp/v1/models/unload", None, 10).await {
        Ok((200, _)) => {
            eprintln!("[sinter/media] Released heavy media weights on {}", cfg.base_url);
        }
        Ok((st, val)) => {
            eprintln!(
                "[sinter/media] Media weight release returned HTTP {st}: {val}"
            );
        }
        Err(err) => {
            eprintln!("[sinter/media] Media weight release skipped: {err}");
        }
    }
}

pub fn media_models_from_sd_files(files_val: Option<&Value>) -> Vec<MediaModelInfo> {
    let mut file_ids: Vec<String> = Vec::new();
    if let Some(arr) = files_val
        .and_then(|v| v.get("files"))
        .and_then(|v| v.as_array())
    {
        for entry in arr {
            if let Some(id) = entry.get("id").and_then(|v| v.as_str()) {
                file_ids.push(id.to_ascii_lowercase());
            }
        }
    }
    let has_file = |needle: &str| {
        let lower = needle.to_ascii_lowercase();
        file_ids.iter().any(|id| id.contains(&lower))
    };

    let mut models = vec![
        MediaModelInfo {
            id: "flux3-klein".to_string(),
            label: "FLUX.3 Klein".to_string(),
            kind: "image".to_string(),
            speed_hint: "~20-30s".to_string(),
            description: "Fast photoreal & stylized images (Q8 + TaylorSeer)".to_string(),
            installed: has_file("flux3-image-klein"),
        },
        MediaModelInfo {
            id: "qwen-image-2.1".to_string(),
            label: "Qwen-Image 2.1".to_string(),
            kind: "image".to_string(),
            speed_hint: "~3 min".to_string(),
            description: "High-precision typography, posters & dense layouts (Q8)".to_string(),
            installed: has_file("qwen_image_2.1"),
        },
        MediaModelInfo {
            id: "ltx-2.5".to_string(),
            label: "LTX-2.5 Distilled".to_string(),
            kind: "video".to_string(),
            speed_hint: "~1-2 min".to_string(),
            description: "24fps video with synchronized 48kHz stereo audio (INT8)".to_string(),
            installed: has_file("ltx-2.5"),
        },
    ];

    // Surface any additional diffusion_models dropped into sd-server's model directory.
    if let Some(arr) = files_val
        .and_then(|v| v.get("files"))
        .and_then(|v| v.as_array())
    {
        for entry in arr {
            let category = entry.get("category").and_then(|v| v.as_str()).unwrap_or("");
            if category != "diffusion_models" {
                continue;
            }
            let Some(name) = entry.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            if lower.contains("flux3-image-klein")
                || lower.contains("qwen_image_2.1")
                || lower.contains("ltx-2.5")
            {
                continue;
            }
            let stem = name
                .trim_end_matches(".gguf")
                .trim_end_matches(".safetensors");
            let kind = if lower.contains("video") || lower.contains("wan") || lower.contains("ltx") {
                "video"
            } else {
                "image"
            };
            models.push(MediaModelInfo {
                id: stem.to_string(),
                label: stem.to_string(),
                kind: kind.to_string(),
                speed_hint: "local".to_string(),
                description: format!("Installed in sd-server ({name})"),
                installed: true,
            });
        }
    }

    models
}

pub async fn discover_media_models(cfg: &MediaBackendConfig) -> Vec<MediaModelInfo> {
    match http_json_request(&cfg.base_url, "GET", "/sdcpp/v1/model-files", None, 1).await {
        Ok((200, val)) => media_models_from_sd_files(Some(&val)),
        _ => media_models_from_sd_files(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_http_url_and_size() {
        let p = parse_http_url("http://127.0.0.1:8091/").expect("parse url");
        assert_eq!(p.host, "127.0.0.1");
        assert_eq!(p.port, 8091);
        assert_eq!(p.base_path, "");
        assert!(parse_http_url("https://example.com").is_err());

        assert_eq!(parse_size_str("1024x768").expect("size"), (1024, 768));
        assert!(parse_size_str("32x32").is_err());
    }

    #[test]
    fn test_presets_and_chunked_decode() {
        let p1 = resolve_image_preset(Some("flux3-klein")).expect("flux3");
        assert_eq!(p1.canonical_name, "flux3-klein");
        assert_eq!(p1.default_steps, 16);

        let p2 = resolve_image_preset(Some("qwen-image-2.1")).expect("qwen-image");
        assert_eq!(p2.canonical_name, "qwen-image-2.1");
        assert_eq!(p2.default_cfg, 4.0);

        let v1 = resolve_video_preset(Some("ltx-2.5")).expect("ltx25");
        assert_eq!(v1.canonical_name, "ltx-2.5");
        assert_eq!(v1.default_steps, 8);

        let chunked = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(decode_chunked_body(chunked).expect("chunked"), b"hello world");
    }

    #[test]
    fn test_atomic_save() {
        let dir = std::env::temp_dir().join(format!("sinter-media-test-{}", unix_ms_now()));
        let saved = save_bytes_atomically(&dir, "probe.bin", b"abc123").expect("save");
        assert_eq!(fs::read(&saved).expect("read"), b"abc123");
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
