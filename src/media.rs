//! Native media-backend orchestration for Sinter (`POST /v1/images/generations`,
//! `POST /v1/videos/generations`).
//!
//! Coordinates single-GPU memory handoff with `sd-server` (`/sdcpp/v1/img_gen`,
//! `/sdcpp/v1/vid_gen`, `/sdcpp/v1/jobs/{id}`), maps friendly model names
//! (`flux3-klein`, `qwen-image-2.1`, `ltx-2.5`) to `sd-server` recipes/components,
//! and atomically saves generated media under `media_out_dir`.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// Tracks the currently running `sd-server` job id so client disconnects, `/v1/unload`,
/// and `SIGTERM`/`SIGINT` shutdown can cancel in-flight diffusion jobs cleanly instead of
/// leaving orphaned GPU work running.
pub type ActiveMediaJobSlot = Arc<tokio::sync::Mutex<Option<String>>>;

pub fn new_active_media_job_slot() -> ActiveMediaJobSlot {
    Arc::new(tokio::sync::Mutex::new(None))
}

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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_size: Option<String>,
    #[serde(default = "default_true")]
    pub runnable: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_components: Vec<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MediaLoraInfo {
    pub id: String,
    pub name: String,
    pub path: String,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compatible_with: Vec<String>,
    #[serde(default)]
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MediaControlNetInfo {
    pub id: String,
    pub name: String,
    pub path: String,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compatible_with: Vec<String>,
    #[serde(default)]
    pub is_union: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_control_types: Vec<String>,
    #[serde(default)]
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct MediaCatalogSnapshot {
    pub models: Vec<MediaModelInfo>,
    pub loras: Vec<MediaLoraInfo>,
    pub controlnets: Vec<MediaControlNetInfo>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LoraRequest {
    #[serde(default, alias = "name", alias = "id")]
    pub path: String,
    #[serde(default = "default_lora_multiplier", alias = "weight")]
    pub multiplier: f32,
    #[serde(default)]
    pub is_high_noise: bool,
}

fn default_lora_multiplier() -> f32 {
    1.0
}

#[derive(Debug, Default, Deserialize)]
pub struct ImageGenRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub recipe: Option<String>,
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
    #[serde(default, alias = "sample_method")]
    pub sampler: Option<String>,
    #[serde(default)]
    pub scheduler: Option<String>,
    #[serde(default)]
    pub clip_skip: Option<i32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub cache_mode: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub init_image: Option<String>,
    #[serde(default)]
    pub strength: Option<f32>,
    #[serde(default)]
    pub ref_images: Option<Vec<String>>,
    #[serde(default, alias = "lora")]
    pub loras: Option<Vec<LoraRequest>>,
    #[serde(default)]
    pub force_lora_compat: bool,
    #[serde(default, alias = "controlnet")]
    pub control_net: Option<String>,
    #[serde(default)]
    pub control_image: Option<String>,
    #[serde(default)]
    pub control_strength: Option<f32>,
    #[serde(default)]
    pub control_type: Option<String>,
    #[serde(default)]
    pub canny_preprocess: Option<bool>,
    #[serde(default)]
    pub force_control_net_compat: bool,
    #[serde(default)]
    pub model_override: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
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
    #[serde(default, alias = "sample_method")]
    pub sampler: Option<String>,
    #[serde(default)]
    pub scheduler: Option<String>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub init_image: Option<String>,
    #[serde(default)]
    pub output_format: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default, alias = "lora")]
    pub loras: Option<Vec<LoraRequest>>,
    #[serde(default)]
    pub force_lora_compat: bool,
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
    canonical_name: String,
    architecture: String,
    model_block: Value,
    default_width: u32,
    default_height: u32,
    default_steps: u32,
    default_cfg: f32,
    default_method: &'static str,
    default_cache_mode: &'static str,
}

fn normalize_lookup_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("sd/")
        .unwrap_or(trimmed)
        .strip_prefix("checkpoints/")
        .or_else(|| trimmed.strip_prefix("sd/checkpoints/"))
        .or_else(|| trimmed.strip_prefix("diffusion_models/"))
        .or_else(|| trimmed.strip_prefix("sd/diffusion_models/"))
        .or_else(|| trimmed.strip_prefix("loras/"))
        .or_else(|| trimmed.strip_prefix("sd/loras/"))
        .or_else(|| trimmed.strip_prefix("controlnet/"))
        .or_else(|| trimmed.strip_prefix("sd/controlnet/"))
        .unwrap_or(trimmed);
    let no_ext = stripped
        .strip_suffix(".safetensors")
        .or_else(|| stripped.strip_suffix(".gguf"))
        .or_else(|| stripped.strip_suffix(".ckpt"))
        .or_else(|| stripped.strip_suffix(".pt"))
        .unwrap_or(stripped);
    no_ext.to_ascii_lowercase()
}

pub const CONTROLNET_UNION_BASE_TYPES: &[&str] = &[
    "openpose", "depth", "scribble", "canny", "normal", "segment",
];
pub const CONTROLNET_UNION_PROMAX_TYPES: &[&str] = &[
    "openpose", "depth", "scribble", "canny", "normal", "segment", "tile", "repaint",
];

/// Normalize a ControlNet condition type (for SDXL ControlNet Union / ProMax) to
/// `sd-server`'s canonical string, accepting common aliases matching `sd-cli`.
pub fn normalize_control_type(raw: &str) -> Result<String, String> {
    let key = raw.trim().to_ascii_lowercase();
    let canonical = match key.as_str() {
        "openpose" | "pose" => "openpose",
        "depth" => "depth",
        "scribble" | "hed" | "softedge" | "lineart" | "sketch" => "scribble",
        "canny" | "edge" | "edges" => "canny",
        "normal" => "normal",
        "segment" | "seg" | "segmentation" => "segment",
        "tile" => "tile",
        "repaint" | "inpaint" | "outpaint" => "repaint",
        other => {
            return Err(format!(
                "Unsupported control_type `{other}`. Valid types: {}",
                CONTROLNET_UNION_PROMAX_TYPES.join(", ")
            ));
        }
    };
    Ok(canonical.to_string())
}

/// Fast header-only probe (<1 ms) for ControlNet safetensors/GGUF files.
/// Returns `(architecture, is_union, supported_control_types)`.
pub fn probe_controlnet_metadata(path: &Path) -> (String, bool, Vec<String>) {
    let fname_lower = path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if fname_lower.ends_with(".safetensors") {
        if let Ok(hdr) = read_safetensors_header(path) {
            if let Some(obj) = hdr.as_object() {
                let mut is_union = false;
                let mut union_types_count: u64 = 0;
                let mut has_sdxl_cue = false;
                let mut has_sd15_cue = false;
                let mut attn2_ctx_dim: Option<u64> = None;

                for (k, v) in obj {
                    if k == "__metadata__" {
                        continue;
                    }
                    if k.contains("task_embedding") {
                        is_union = true;
                        has_sdxl_cue = true;
                        if let Some(shape) = v.get("shape").and_then(Value::as_array) {
                            if let Some(n) = shape.first().and_then(Value::as_u64) {
                                union_types_count = union_types_count.max(n);
                            }
                        }
                    }
                    if k.contains("control_add_embedding.linear_1") && k.ends_with(".weight") {
                        is_union = true;
                        has_sdxl_cue = true;
                        if let Some(shape) = v.get("shape").and_then(Value::as_array) {
                            if let Some(in_dim) = shape.get(1).and_then(Value::as_u64) {
                                if in_dim >= 256 {
                                    union_types_count = union_types_count.max(in_dim / 256);
                                }
                            }
                        }
                    }
                    if k.contains("label_emb") || k.contains("add_embedding") || k.contains("transformer_blocks.2") {
                        has_sdxl_cue = true;
                    }
                    if k.contains("down_blocks.0.attentions") || k.contains("input_blocks.1.1") {
                        has_sd15_cue = true;
                    }
                    if attn2_ctx_dim.is_none()
                        && k.contains("attn2")
                        && k.contains("to_k")
                        && k.ends_with(".weight")
                    {
                        if let Some(shape) = v.get("shape").and_then(Value::as_array) {
                            if let Some(dim) = shape.get(1).and_then(Value::as_u64) {
                                if dim == 2048 || dim == 768 || dim == 1024 {
                                    attn2_ctx_dim = Some(dim);
                                }
                            }
                        }
                    }
                }

                let arch = if attn2_ctx_dim == Some(2048) || (has_sdxl_cue && attn2_ctx_dim != Some(768)) {
                    "sdxl".to_string()
                } else if attn2_ctx_dim == Some(768) || has_sd15_cue {
                    "sd15".to_string()
                } else {
                    probe_sd_architecture(path)
                };

                let supported = if is_union {
                    let list = if union_types_count >= 8 || fname_lower.contains("promax") {
                        CONTROLNET_UNION_PROMAX_TYPES
                    } else {
                        CONTROLNET_UNION_BASE_TYPES
                    };
                    list.iter().map(|s| (*s).to_string()).collect()
                } else {
                    Vec::new()
                };
                if arch != "unknown" || is_union {
                    return (arch, is_union, supported);
                }
            }
        }
    }

    let is_union = fname_lower.contains("union") || fname_lower.contains("promax");
    let arch = if is_union || fname_lower.contains("sdxl") || fname_lower.contains("_xl") || fname_lower.contains("-xl") {
        "sdxl".to_string()
    } else if fname_lower.contains("sd15")
        || fname_lower.contains("sd1.5")
        || fname_lower.contains("control_v11")
    {
        "sd15".to_string()
    } else {
        probe_sd_architecture(path)
    };
    let supported = if is_union {
        let list = if fname_lower.contains("promax") {
            CONTROLNET_UNION_PROMAX_TYPES
        } else {
            CONTROLNET_UNION_BASE_TYPES
        };
        list.iter().map(|s| (*s).to_string()).collect()
    } else {
        Vec::new()
    };
    (arch, is_union, supported)
}

fn read_safetensors_header(path: &Path) -> Result<Value, String> {
    use std::io::Read;
    let mut file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("header length read failed: {e}"))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0 || hdr_len > 16 * 1024 * 1024 {
        return Err("header length out of bounds".to_string());
    }
    let read_cap = (hdr_len as usize).min(8 * 1024 * 1024);
    let mut hdr_buf = vec![0u8; read_cap];
    file.read_exact(&mut hdr_buf)
        .map_err(|e| format!("header read failed: {e}"))?;
    serde_json::from_slice(&hdr_buf).map_err(|e| format!("header json parse failed: {e}"))
}

/// Fast header-only probe (<1 ms, reads only safetensors JSON header up to 8 MiB,
/// zero tensor weight I/O) to determine base diffusion architecture (`sdxl`, `sd15`,
/// `wan14b`, `minimax_h3`, `flux3_klein`, `qwen_image`, `ltx25`, `kera2`, `dit_3072`).
pub fn probe_sd_architecture(path: &Path) -> String {
    let fname_lower = path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if fname_lower.contains("flux3") || fname_lower.contains("flux-3") {
        return "flux3_klein".to_string();
    }
    if fname_lower.contains("qwen_image") || fname_lower.contains("qwen-image") {
        return "qwen_image".to_string();
    }
    if fname_lower.contains("ltx-2.5") || fname_lower.contains("ltx25") {
        return "ltx25".to_string();
    }

    if fname_lower.ends_with(".safetensors") {
        if let Ok(arch) = probe_safetensors_header_arch(path) {
            if arch != "unknown" {
                return arch;
            }
        }
    }

    if fname_lower.contains("wan2_2") || fname_lower.contains("wan2.2") || fname_lower.contains("wan22") {
        return "wan22".to_string();
    }
    if fname_lower.contains("wan2_1") || fname_lower.contains("wan2.1") || fname_lower.contains("wan21") || fname_lower.starts_with("wan_") {
        return "wan14b".to_string();
    }
    if fname_lower.contains("minimax") || fname_lower.contains("mmh3") || fname_lower.contains("10eros") {
        return "minimax_h3".to_string();
    }
    if fname_lower.contains("sdxl") {
        return "sdxl".to_string();
    }
    if fname_lower.contains("sd15") || fname_lower.contains("sd1.5") {
        return "sd15".to_string();
    }
    "unknown".to_string()
}

fn probe_safetensors_header_arch(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("header length read failed: {e}"))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0 || hdr_len > 16 * 1024 * 1024 {
        return Err("header length out of bounds".to_string());
    }
    let read_cap = (hdr_len as usize).min(8 * 1024 * 1024);
    let mut hdr_buf = vec![0u8; read_cap];
    file.read_exact(&mut hdr_buf)
        .map_err(|e| format!("header read failed: {e}"))?;
    let hdr: Value =
        serde_json::from_slice(&hdr_buf).map_err(|e| format!("header json parse failed: {e}"))?;
    let Some(obj) = hdr.as_object() else {
        return Ok("unknown".to_string());
    };

    if let Some(meta) = obj.get("__metadata__").and_then(Value::as_object) {
        let meta_joined: String = meta
            .values()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        if meta_joined.contains("minimax_h3") || meta_joined.contains("mid_m3") {
            return Ok("minimax_h3".to_string());
        }
    }

    let mut has_cond2 = false;
    let mut has_cond1 = false;
    let mut has_tb2 = false;
    let mut has_db0_attn = false;
    let mut has_wan_cross = false;
    let mut has_minimax_qkv = false;
    let mut has_kera_wk = false;
    let mut has_dit_ffn_3072 = false;
    let mut attn2_ctx_dim: Option<u64> = None;

    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        if k.contains("conditioner.embedders.1") || k.contains("lora_te2") {
            has_cond2 = true;
        }
        if k.contains("cond_stage_model") || k.starts_with("lora_te_") {
            has_cond1 = true;
        }
        if k.contains("transformer_blocks.2") || k.contains("transformer_blocks_2") {
            has_tb2 = true;
        }
        if k.contains("down_blocks_0_attentions") || k.contains("down_blocks.0.attentions") {
            has_db0_attn = true;
        }
        if k.contains("audio_patch_proj") || k.contains("attn.qkv_proj") || k.contains("attn_qkv_proj") {
            has_minimax_qkv = true;
        }
        if k.contains("attn.wk.") || k.contains("attn_wk.") {
            has_kera_wk = true;
        }
        if k.contains("proj_ffn_down") {
            has_dit_ffn_3072 = true;
        }
        if (k.contains("cross_attn.k.") || k.contains("cross_attn_k."))
            && shape_contains_dim(v, 5120)
        {
            has_wan_cross = true;
        }
        if attn2_ctx_dim.is_none()
            && k.contains("attn2")
            && k.contains("to_k")
            && k.ends_with(".weight")
        {
            if let Some(shape) = v.get("shape").and_then(Value::as_array) {
                if shape.len() == 2 {
                    if let Some(dim) = shape[1].as_u64() {
                        if dim == 2048 || dim == 768 || dim == 1024 {
                            attn2_ctx_dim = Some(dim);
                        }
                    }
                }
            }
        }
    }

    if has_wan_cross {
        return Ok("wan14b".to_string());
    }
    if has_minimax_qkv {
        return Ok("minimax_h3".to_string());
    }
    if has_cond2 || attn2_ctx_dim == Some(2048) || (has_tb2 && !has_db0_attn) {
        return Ok("sdxl".to_string());
    }
    if has_cond1 || attn2_ctx_dim == Some(768) || has_db0_attn {
        return Ok("sd15".to_string());
    }
    if has_kera_wk {
        return Ok("kera2".to_string());
    }
    if has_dit_ffn_3072 {
        return Ok("dit_3072".to_string());
    }
    Ok("unknown".to_string())
}

fn shape_contains_dim(v: &Value, expected: u64) -> bool {
    v.get("shape")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().any(|d| d.as_u64() == Some(expected)))
        .unwrap_or(false)
}

pub fn lora_compatible_architectures(lora_arch: &str) -> Vec<String> {
    match lora_arch {
        "sdxl" => vec!["sdxl".to_string()],
        "sd15" => vec!["sd15".to_string()],
        "wan14b" => vec!["wan14b".to_string(), "wan21".to_string(), "wan22".to_string()],
        "minimax_h3" => vec!["minimax_h3".to_string()],
        "flux3_klein" => vec!["flux3_klein".to_string()],
        "qwen_image" => vec!["qwen_image".to_string()],
        "ltx25" => vec!["ltx25".to_string()],
        other if other != "unknown" => vec![other.to_string()],
        _ => vec![],
    }
}

pub fn is_lora_compatible_with_model(lora_arch: &str, model_arch: &str) -> bool {
    if lora_arch == "unknown" || model_arch == "unknown" || model_arch == "custom" {
        return true;
    }
    lora_compatible_architectures(lora_arch)
        .iter()
        .any(|a| a == model_arch)
}

pub fn is_controlnet_compatible_with_model(cn_arch: &str, model_arch: &str) -> bool {
    if cn_arch == "unknown" || model_arch == "unknown" || model_arch == "custom" {
        return true;
    }
    cn_arch == model_arch
}

/// Decode a base64 / data-URL / local-file control image, optionally apply built-in
/// Canny edge detection (3-channel RGB PNG), and return a base64 payload for `sd-server`.
pub fn resolve_control_image_payload(raw: &str, run_canny: bool) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("control_image is empty".to_string());
    }

    let is_data_url = trimmed.starts_with("data:");
    let file_candidate = !is_data_url && trimmed.len() <= 1024 && !trimmed.contains('\n');
    let raw_bytes: Option<Vec<u8>> = if file_candidate && Path::new(trimmed).is_file() {
        Some(
            fs::read(trimmed)
                .map_err(|e| format!("Failed reading control_image file `{trimmed}`: {e}"))?,
        )
    } else if run_canny {
        let b64_part = if let Some(idx) = trimmed.find("base64,") {
            &trimmed[idx + "base64,".len()..]
        } else {
            trimmed
        };
        let cleaned: String = b64_part.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&cleaned)
            .map_err(|e| format!("Failed decoding control_image base64 for canny_preprocess: {e}"))?;
        Some(bytes)
    } else {
        None
    };

    if run_canny {
        let bytes = raw_bytes.ok_or_else(|| "Missing control_image bytes for Canny".to_string())?;
        let png = canny_preprocess_png(&bytes)?;
        return Ok(base64::engine::general_purpose::STANDARD.encode(&png));
    }

    if let Some(bytes) = raw_bytes {
        Ok(base64::engine::general_purpose::STANDARD.encode(&bytes))
    } else {
        Ok(trimmed.to_string())
    }
}

/// Pure-Rust Canny edge detector producing a 3-channel RGB PNG (white edges on black)
/// suitable for SD 1.5 / SDXL / FLUX Canny ControlNets without external Python preprocessors.
pub fn canny_preprocess_png(img_bytes: &[u8]) -> Result<Vec<u8>, String> {
    use image::{ImageBuffer, ImageFormat, Rgb};
    use std::io::Cursor;

    let decoded = image::load_from_memory(img_bytes)
        .map_err(|e| format!("Failed to decode control_image for Canny preprocessing: {e}"))?;
    let gray = decoded.to_luma8();
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    if w < 3 || h < 3 {
        return Err(format!("control_image too small for Canny preprocessing ({w}x{h})"));
    }

    // 1. 5x5 Gaussian blur (sigma ~1.4)
    const KERNEL: [[f32; 5]; 5] = [
        [2.0, 4.0, 5.0, 4.0, 2.0],
        [4.0, 9.0, 12.0, 9.0, 4.0],
        [5.0, 12.0, 15.0, 12.0, 5.0],
        [4.0, 9.0, 12.0, 9.0, 4.0],
        [2.0, 4.0, 5.0, 4.0, 2.0],
    ];
    let mut blur = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for ky in 0..5usize {
                let sy = (y as isize + ky as isize - 2).clamp(0, (h - 1) as isize) as usize;
                for kx in 0..5usize {
                    let sx = (x as isize + kx as isize - 2).clamp(0, (w - 1) as isize) as usize;
                    acc += gray.get_pixel(sx as u32, sy as u32).0[0] as f32 * KERNEL[ky][kx];
                }
            }
            blur[y * w + x] = acc / 159.0;
        }
    }

    // 2. Sobel gradients + orientation
    let mut mag = vec![0.0f32; w * h];
    let mut dir = vec![0u8; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let p = |xx: usize, yy: usize| blur[yy * w + xx];
            let gx = -p(x - 1, y - 1) + p(x + 1, y - 1) - 2.0 * p(x - 1, y) + 2.0 * p(x + 1, y)
                - p(x - 1, y + 1)
                + p(x + 1, y + 1);
            let gy = -p(x - 1, y - 1) - 2.0 * p(x, y - 1) - p(x + 1, y - 1) + p(x - 1, y + 1)
                + 2.0 * p(x, y + 1)
                + p(x + 1, y + 1);
            let m = (gx * gx + gy * gy).sqrt();
            mag[y * w + x] = m;
            let mut angle = gy.atan2(gx).to_degrees();
            if angle < 0.0 {
                angle += 180.0;
            }
            dir[y * w + x] = if !(22.5..157.5).contains(&angle) {
                0
            } else if angle < 67.5 {
                1
            } else if angle < 112.5 {
                2
            } else {
                3
            };
        }
    }

    // 3. Non-maximum suppression
    let mut nms = vec![0.0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            let m = mag[idx];
            let (n1, n2) = match dir[idx] {
                0 => (mag[idx - 1], mag[idx + 1]),
                1 => (mag[(y - 1) * w + (x + 1)], mag[(y + 1) * w + (x - 1)]),
                2 => (mag[(y - 1) * w + x], mag[(y + 1) * w + x]),
                _ => (mag[(y - 1) * w + (x - 1)], mag[(y + 1) * w + (x + 1)]),
            };
            if m >= n1 && m >= n2 {
                nms[idx] = m;
            }
        }
    }

    // 4. Double-threshold hysteresis (classic OpenCV-like 100 / 200 scale on 0..255 luma)
    const LOW_T: f32 = 50.0;
    const HIGH_T: f32 = 120.0;
    let mut state = vec![0u8; w * h]; // 0=none, 1=weak, 2=strong
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..w * h {
        if nms[i] >= HIGH_T {
            state[i] = 2;
            stack.push(i);
        } else if nms[i] >= LOW_T {
            state[i] = 1;
        }
    }
    while let Some(idx) = stack.pop() {
        let y = idx / w;
        let x = idx % w;
        if y == 0 || y + 1 >= h || x == 0 || x + 1 >= w {
            continue;
        }
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                if dy == 0 && dx == 0 {
                    continue;
                }
                let ni = ((y as isize + dy) as usize) * w + ((x as isize + dx) as usize);
                if state[ni] == 1 {
                    state[ni] = 2;
                    stack.push(ni);
                }
            }
        }
    }

    let mut out_img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let v = if state[y * w + x] == 2 { 255u8 } else { 0u8 };
            out_img.put_pixel(x as u32, y as u32, Rgb([v, v, v]));
        }
    }
    let mut png_buf = Cursor::new(Vec::new());
    out_img
        .write_to(&mut png_buf, ImageFormat::Png)
        .map_err(|e| format!("Failed encoding Canny PNG: {e}"))?;
    Ok(png_buf.into_inner())
}

fn resolve_control_net_from_catalog(
    requested: &str,
    model_arch: &str,
    force_compat: bool,
    catalog_controlnets: &[MediaControlNetInfo],
) -> Result<MediaControlNetInfo, String> {
    let raw = requested.trim();
    let want_raw = raw.to_ascii_lowercase();
    let want_norm = normalize_lookup_key(raw);

    let Some(matched) = catalog_controlnets.iter().find(|cn| {
        cn.path.to_ascii_lowercase() == want_raw
            || cn.name.to_ascii_lowercase() == want_raw
            || cn.id.to_ascii_lowercase() == want_raw
            || format!("controlnet/{}", cn.name).to_ascii_lowercase() == want_raw
            || format!("sd/{}", cn.path).to_ascii_lowercase() == want_raw
            || normalize_lookup_key(&cn.path) == want_norm
            || normalize_lookup_key(&cn.name) == want_norm
    }) else {
        let available: Vec<String> = catalog_controlnets
            .iter()
            .map(|c| format!("{} ({})", c.id, c.architecture))
            .collect();
        return Err(format!(
            "ControlNet `{raw}` not found in sd-server (place ControlNet weights in /Volumes/Vault/models/sd/controlnet/). Installed ControlNets: {}",
            if available.is_empty() {
                "none".to_string()
            } else {
                available.join(", ")
            }
        ));
    };

    if !force_compat && !is_controlnet_compatible_with_model(&matched.architecture, model_arch) {
        let compat: Vec<String> = catalog_controlnets
            .iter()
            .filter(|c| is_controlnet_compatible_with_model(&c.architecture, model_arch))
            .map(|c| c.id.clone())
            .collect();
        return Err(format!(
            "ControlNet `{}` is built for `{}` and is incompatible with `{}` target model. Compatible ControlNets for `{}`: {}",
            matched.id,
            matched.architecture,
            model_arch,
            model_arch,
            if compat.is_empty() {
                "none installed".to_string()
            } else {
                compat.join(", ")
            }
        ));
    }

    Ok(matched.clone())
}

/// Upgrade an SDXL or SD 1.5 `model_block` to its ControlNet recipe and attach the
/// resolved `control_net` model slot.
fn apply_controlnet_to_model_block(
    model_block: &mut Value,
    model_arch: &str,
    cn_path: &str,
    has_model_override: bool,
) -> Result<(), String> {
    if has_model_override {
        if let Some(models) = model_block.get_mut("models").and_then(Value::as_object_mut) {
            models
                .entry("control_net".to_string())
                .or_insert_with(|| Value::String(cn_path.to_string()));
        }
        return Ok(());
    }

    let recipe = model_block
        .get("recipe")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let new_recipe = match (recipe.as_str(), model_arch) {
        ("sdxl-checkpoint" | "sdxl-controlnet", _) | (_, "sdxl") => "sdxl-controlnet",
        ("sd1-checkpoint" | "sd1-controlnet", _) | (_, "sd15") => "sd1-controlnet",
        _ => {
            return Err(format!(
                "ControlNet weights (`{cn_path}`) cannot be attached to `{recipe}` (architecture `{model_arch}`). Separate ControlNet weights are supported on SDXL and SD 1.5 checkpoints (or pass `model_override`)."
            ));
        }
    };

    model_block["recipe"] = Value::String(new_recipe.to_string());
    if !model_block.get("models").is_some_and(Value::is_object) {
        model_block["models"] = json!({});
    }
    if let Some(models) = model_block.get_mut("models").and_then(Value::as_object_mut) {
        models.insert("control_net".to_string(), Value::String(cn_path.to_string()));
    }
    Ok(())
}

fn resolve_image_preset(model_name: Option<&str>) -> Result<ImagePreset, String> {
    let key = model_name.unwrap_or("flux3-klein").trim().to_ascii_lowercase();
    match key.as_str() {
        "" | "auto" | "flux3" | "flux3-klein" | "flux-3-klein" | "flux3-image-klein"
        | "flux3-image-klein-q8_0" => Ok(ImagePreset {
            canonical_name: "flux3-klein".to_string(),
            architecture: "flux3_klein".to_string(),
            model_block: json!({
                "recipe": "flux3-klein",
                "models": {
                    "diffusion_model": "diffusion_models/flux3-image-klein-Q8_0.gguf",
                    "llm": "text_encoders/Qwen3VL-4B-Instruct-Q8_0.gguf",
                    "vae": "vae/flux2_ae.safetensors"
                }
            }),
            default_width: 1024,
            default_height: 1024,
            default_steps: 16,
            default_cfg: 1.0,
            default_method: "euler",
            default_cache_mode: "taylorseer",
        }),
        "qwen-image-2.1" | "qwen-image-21" | "qwen-image" | "qwen2.1"
        | "qwen_image_2.1-q8_0" => Ok(ImagePreset {
            canonical_name: "qwen-image-2.1".to_string(),
            architecture: "qwen_image".to_string(),
            model_block: json!({
                "recipe": "qwen-image-21",
                "models": {
                    "diffusion_model": "diffusion_models/qwen_image_2.1-Q8_0.gguf",
                    "llm": "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf",
                    "llm_vision": "text_encoders/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
                    "vae": "vae/qwen_image_2.1_vae_bf16.safetensors"
                }
            }),
            default_width: 1024,
            default_height: 1024,
            default_steps: 20,
            default_cfg: 4.0,
            default_method: "euler",
            default_cache_mode: "taylorseer",
        }),
        other => Err(format!(
            "Unsupported image model `{other}` (not a built-in preset or runnable sd-server checkpoint)"
        )),
    }
}

/// Detect Krea 2 Turbo / distilled variants (explicit `turbo` or INT8+ConvRot builds
/// per `stable-diffusion.cpp/docs/models/krea2.md`: 8 steps, CFG 1.0) vs Krea 2 Raw
/// (`krea2-raw`: 20 steps, CFG 3.5).
fn is_krea2_turbo_model(stem: &str) -> bool {
    let lower = stem.to_ascii_lowercase();
    lower.contains("turbo") || (lower.contains("int8") && lower.contains("convrot"))
}

fn find_krea2_llm_id(files_val: &Value) -> Option<String> {
    find_sd_file_id(files_val, "text_encoders", "qwen3vl-4b")
        .or_else(|| find_sd_file_id(files_val, "text_encoders", "qwen3-vl-4b"))
        .or_else(|| find_sd_file_id(files_val, "text_encoders", "qwen3_vl_4b"))
}

fn probe_sd_tensor_keys(path: &Path) -> Vec<String> {
    use std::io::Read;
    let fname_lower = path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if !fname_lower.ends_with(".safetensors") {
        return Vec::new();
    }
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    let mut len_buf = [0u8; 8];
    if file.read_exact(&mut len_buf).is_err() {
        return Vec::new();
    }
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0 || hdr_len > 16 * 1024 * 1024 {
        return Vec::new();
    }
    let read_cap = (hdr_len as usize).min(8 * 1024 * 1024);
    let mut hdr_buf = vec![0u8; read_cap];
    if file.read_exact(&mut hdr_buf).is_err() {
        return Vec::new();
    }
    let Ok(hdr) = serde_json::from_slice::<Value>(&hdr_buf) else {
        return Vec::new();
    };
    let Some(obj) = hdr.as_object() else {
        return Vec::new();
    };
    obj.keys()
        .filter(|k| k.as_str() != "__metadata__")
        .cloned()
        .collect()
}

fn leak_static_str(s: &str, fallback: &'static str) -> &'static str {
    match s.trim().to_ascii_lowercase().as_str() {
        "euler" => "euler",
        "euler_a" => "euler_a",
        "heun" => "heun",
        "dpm2" => "dpm2",
        "dpm++2s_a" => "dpm++2s_a",
        "dpm++2m" => "dpm++2m",
        "dpm++2mv2" => "dpm++2mv2",
        "lcm" => "lcm",
        "taylorseer" => "taylorseer",
        "easycache" => "easycache",
        "disabled" | "" => "disabled",
        _ => fallback,
    }
}

fn resolve_image_checkpoint_from_files(
    requested: &str,
    files_val: &Value,
) -> Option<Result<ImagePreset, String>> {
    let want = normalize_lookup_key(requested);
    let want_raw = requested.trim().to_ascii_lowercase();
    let arr = files_val.get("files")?.as_array()?;
    let user_specs = crate::model_spec::load_user_specs();

    for entry in arr {
        let category = entry.get("category").and_then(Value::as_str).unwrap_or("");
        if category != "checkpoints" && category != "diffusion_models" {
            continue;
        }
        let id = entry.get("id").and_then(Value::as_str).unwrap_or("");
        let name = entry.get("name").and_then(Value::as_str).unwrap_or("");
        let path_str = entry.get("path").and_then(Value::as_str).unwrap_or("");

        let id_norm = normalize_lookup_key(id);
        let name_norm = normalize_lookup_key(name);
        if id.to_ascii_lowercase() != want_raw
            && format!("sd/{id}").to_ascii_lowercase() != want_raw
            && name.to_ascii_lowercase() != want_raw
            && id_norm != want
            && name_norm != want
        {
            continue;
        }

        let arch = probe_sd_architecture(Path::new(path_str));
        let stem = name
            .trim_end_matches(".safetensors")
            .trim_end_matches(".gguf")
            .trim_end_matches(".ckpt")
            .to_string();

        // User-defined diffusion ModelSpecs take precedence (can add brand-new architectures or override built-ins).
        if !user_specs.is_empty() {
            let tensor_keys = probe_sd_tensor_keys(Path::new(path_str));
            if let Some(plan) = crate::model_spec::resolve_diffusion_spec_for_file(
                &user_specs,
                Some("image"),
                id,
                name,
                category,
                &arch,
                &tensor_keys,
                Some(files_val),
            ) {
                if !plan.runnable {
                    return Some(Err(format!(
                        "Model `{stem}` matched user ModelSpec `{}` (`{}`), but is missing required components: {}",
                        plan.spec_name,
                        plan.sd_recipe,
                        plan.missing_components.join("; ")
                    )));
                }
                return Some(Ok(ImagePreset {
                    canonical_name: stem,
                    architecture: plan.architecture,
                    model_block: plan.model_block,
                    default_width: plan.defaults.width,
                    default_height: plan.defaults.height,
                    default_steps: plan.defaults.steps,
                    default_cfg: plan.defaults.cfg_scale,
                    default_method: leak_static_str(&plan.defaults.sampler, "euler"),
                    default_cache_mode: leak_static_str(&plan.defaults.cache_mode, "disabled"),
                }));
            }
        }

        if arch == "flux3_klein" {
            return Some(resolve_image_preset(Some("flux3-klein")));
        }
        if arch == "qwen_image" {
            return Some(resolve_image_preset(Some("qwen-image-2.1")));
        }

        if arch == "kera2" {
            if category != "diffusion_models" {
                return Some(Err(format!(
                    "Krea 2 model `{stem}` is in `{category}/`, but sd-server requires Krea 2 diffusion models in `diffusion_models/`. Move `{name}` into `diffusion_models/`."
                )));
            }
            let Some(llm_id) = find_krea2_llm_id(files_val) else {
                return Some(Err(format!(
                    "Krea 2 model `{stem}` requires a Qwen3-VL 4B text encoder in `text_encoders/` (e.g. Qwen3VL-4B-Instruct-Q8_0.gguf)."
                )));
            };
            let Some(vae_id) = find_sd_file_id(files_val, "vae", "wan") else {
                return Some(Err(format!(
                    "Krea 2 model `{stem}` requires the Wan 2.1 VAE (`wan_2.1_vae.safetensors`) in `vae/`."
                )));
            };
            let is_turbo = is_krea2_turbo_model(&stem);
            let recipe = if is_turbo { "krea2-turbo" } else { "krea2-raw" };
            return Some(Ok(ImagePreset {
                canonical_name: stem,
                architecture: "kera2".to_string(),
                model_block: json!({
                    "recipe": recipe,
                    "models": {
                        "diffusion_model": id,
                        "llm": llm_id,
                        "vae": vae_id,
                    }
                }),
                default_width: 1024,
                default_height: 1024,
                default_steps: if is_turbo { 8 } else { 20 },
                default_cfg: if is_turbo { 1.0 } else { 3.5 },
                default_method: "euler",
                default_cache_mode: "disabled",
            }));
        }

        if category == "checkpoints" && arch == "sdxl" {
            return Some(Ok(ImagePreset {
                canonical_name: stem,
                architecture: "sdxl".to_string(),
                model_block: json!({
                    "recipe": "sdxl-checkpoint",
                    "models": {
                        "model": id
                    }
                }),
                default_width: 1024,
                default_height: 1024,
                default_steps: 20,
                default_cfg: 5.0,
                default_method: "euler",
                default_cache_mode: "disabled",
            }));
        }

        if category == "checkpoints" && arch == "sd15" {
            return Some(Ok(ImagePreset {
                canonical_name: stem,
                architecture: "sd15".to_string(),
                model_block: json!({
                    "recipe": "sd1-checkpoint",
                    "models": {
                        "model": id
                    }
                }),
                default_width: 512,
                default_height: 512,
                default_steps: 20,
                default_cfg: 7.5,
                default_method: "euler_a",
                default_cache_mode: "disabled",
            }));
        }

        if arch == "wan14b" || arch == "wan21" || arch == "wan22" || arch == "ltx25" {
            return Some(Err(format!(
                "Model `{stem}` ({arch}) is a video model — use `generate_video` instead of `generate_image`"
            )));
        }

        return Some(Err(format!(
            "Checkpoint `{stem}` (detected architecture `{arch}`) does not have an active sd-server image recipe yet. Runnable image models right now: flux3-klein, qwen-image-2.1, and any installed SDXL, SD 1.5, or Krea2 checkpoint."
        )));
    }
    None
}

struct VideoPreset {
    canonical_name: String,
    architecture: String,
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
        "" | "auto" | "ltx-2.5" | "ltx25" | "ltx25-distilled" | "ltx-2.5-distilled"
        | "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot" => Ok(VideoPreset {
            canonical_name: "ltx-2.5".to_string(),
            architecture: "ltx25".to_string(),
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
            "Unsupported video model `{other}` (supported: `ltx-2.5`, Wan 2.1/2.2 when companion files are installed, or pass `model_override`)"
        )),
    }
}

fn find_sd_file_id(files_val: &Value, category: &str, needle: &str) -> Option<String> {
    let needle_lower = needle.to_ascii_lowercase();
    files_val
        .get("files")?
        .as_array()?
        .iter()
        .find_map(|entry| {
            let cat = entry.get("category").and_then(Value::as_str)?;
            let id = entry.get("id").and_then(Value::as_str)?;
            if cat == category && id.to_ascii_lowercase().contains(&needle_lower) {
                Some(id.to_string())
            } else {
                None
            }
        })
}

fn resolve_video_checkpoint_from_files(
    requested: &str,
    files_val: &Value,
) -> Option<Result<VideoPreset, String>> {
    let want = normalize_lookup_key(requested);
    let want_raw = requested.trim().to_ascii_lowercase();
    let arr = files_val.get("files")?.as_array()?;
    let user_specs = crate::model_spec::load_user_specs();

    for entry in arr {
        let category = entry.get("category").and_then(Value::as_str).unwrap_or("");
        if category != "checkpoints" && category != "diffusion_models" {
            continue;
        }
        let id = entry.get("id").and_then(Value::as_str).unwrap_or("");
        let name = entry.get("name").and_then(Value::as_str).unwrap_or("");
        let path_str = entry.get("path").and_then(Value::as_str).unwrap_or("");

        let id_norm = normalize_lookup_key(id);
        let name_norm = normalize_lookup_key(name);
        if id.to_ascii_lowercase() != want_raw
            && format!("sd/{id}").to_ascii_lowercase() != want_raw
            && name.to_ascii_lowercase() != want_raw
            && id_norm != want
            && name_norm != want
        {
            continue;
        }

        let arch = probe_sd_architecture(Path::new(path_str));
        let stem = name
            .trim_end_matches(".safetensors")
            .trim_end_matches(".gguf")
            .trim_end_matches(".ckpt")
            .to_string();

        if !user_specs.is_empty() {
            let tensor_keys = probe_sd_tensor_keys(Path::new(path_str));
            if let Some(plan) = crate::model_spec::resolve_diffusion_spec_for_file(
                &user_specs,
                Some("video"),
                id,
                name,
                category,
                &arch,
                &tensor_keys,
                Some(files_val),
            ) {
                if !plan.runnable {
                    return Some(Err(format!(
                        "Video model `{stem}` matched user ModelSpec `{}` (`{}`), but is missing required components: {}",
                        plan.spec_name,
                        plan.sd_recipe,
                        plan.missing_components.join("; ")
                    )));
                }
                return Some(Ok(VideoPreset {
                    canonical_name: stem,
                    architecture: plan.architecture,
                    model_block: plan.model_block,
                    default_width: plan.defaults.width,
                    default_height: plan.defaults.height,
                    default_frames: plan.defaults.frames.max(1),
                    default_fps: plan.defaults.fps.max(1),
                    default_steps: plan.defaults.steps,
                    default_cfg: plan.defaults.cfg_scale,
                }));
            }
        }

        if arch == "ltx25" {
            return Some(resolve_video_preset(Some("ltx-2.5")));
        }

        if arch == "wan14b" || arch == "wan21" || arch == "wan22" {
            let mut missing: Vec<String> = Vec::new();
            if category != "diffusion_models" {
                missing.push(format!("move `{name}` into `diffusion_models/`"));
            }
            let t5 = find_sd_file_id(files_val, "text_encoders", "umt5")
                .or_else(|| find_sd_file_id(files_val, "text_encoders", "t5xxl"));
            if t5.is_none() {
                missing.push("UMT5-XXL text encoder in `text_encoders/`".to_string());
            }
            let wan_vae = find_sd_file_id(files_val, "vae", "wan");
            if wan_vae.is_none() {
                missing.push("Wan 2.1 VAE in `vae/`".to_string());
            }
            if !missing.is_empty() {
                return Some(Err(format!(
                    "Wan video model `{stem}` is installed on disk, but cannot run in sd-server yet — missing: {}",
                    missing.join("; ")
                )));
            }
            let mut models = json!({
                "diffusion_model": id,
                "t5xxl": t5.unwrap_or_default(),
            });
            if let Some(v) = wan_vae {
                models["vae"] = Value::String(v);
            }
            return Some(Ok(VideoPreset {
                canonical_name: stem,
                architecture: arch,
                model_block: json!({
                    "recipe": "wan21-i2v",
                    "models": models
                }),
                default_width: 832,
                default_height: 480,
                default_frames: 33,
                default_fps: 16,
                default_steps: 20,
                default_cfg: 5.0,
            }));
        }

        return Some(Err(format!(
            "Model `{stem}` (architecture `{arch}`) is not a runnable video recipe in sd-server yet (use `ltx-2.5` or pass `model_override`)."
        )));
    }
    None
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

async fn fetch_sd_model_files(cfg: &MediaBackendConfig, refresh_first: bool) -> Result<Value, String> {
    if refresh_first {
        let _ = http_json_request(&cfg.base_url, "POST", "/sdcpp/v1/models/refresh", None, 10).await;
    }
    let (st, val) = http_json_request(&cfg.base_url, "GET", "/sdcpp/v1/model-files", None, 10).await?;
    if st != 200 {
        return Err(format!("sd-server /sdcpp/v1/model-files failed with HTTP {st}: {val}"));
    }
    Ok(val)
}

async fn fetch_sd_loras(cfg: &MediaBackendConfig) -> Result<Value, String> {
    let (st, val) = http_json_request(&cfg.base_url, "GET", "/sdapi/v1/loras", None, 10).await?;
    if st != 200 {
        return Err(format!("sd-server /sdapi/v1/loras failed with HTTP {st}: {val}"));
    }
    Ok(val)
}

fn resolve_loras_from_catalog(
    requested: &[LoraRequest],
    model_arch: &str,
    force_compat: bool,
    catalog_loras: &[MediaLoraInfo],
) -> Result<Vec<Value>, String> {
    let mut resolved = Vec::with_capacity(requested.len());
    for req_lora in requested {
        let raw = req_lora.path.trim();
        if raw.is_empty() {
            continue;
        }
        let want_raw = raw.to_ascii_lowercase();
        let want_norm = normalize_lookup_key(raw);

        let Some(matched) = catalog_loras.iter().find(|l| {
            l.path.to_ascii_lowercase() == want_raw
                || l.name.to_ascii_lowercase() == want_raw
                || l.id.to_ascii_lowercase() == want_raw
                || format!("loras/{}", l.path).to_ascii_lowercase() == want_raw
                || format!("sd/loras/{}", l.path).to_ascii_lowercase() == want_raw
                || normalize_lookup_key(&l.path) == want_norm
                || normalize_lookup_key(&l.name) == want_norm
        }) else {
            let available: Vec<String> = catalog_loras
                .iter()
                .map(|l| format!("{} ({})", l.id, l.architecture))
                .collect();
            return Err(format!(
                "LoRA `{raw}` not found in sd-server. Installed LoRAs: {}",
                if available.is_empty() {
                    "none".to_string()
                } else {
                    available.join(", ")
                }
            ));
        };

        if !force_compat && !is_lora_compatible_with_model(&matched.architecture, model_arch) {
            let compat: Vec<String> = catalog_loras
                .iter()
                .filter(|l| is_lora_compatible_with_model(&l.architecture, model_arch))
                .map(|l| l.id.clone())
                .collect();
            return Err(format!(
                "LoRA `{}` is built for `{}` and is incompatible with `{}` target model. Compatible LoRAs for `{}`: {}",
                matched.id,
                matched.architecture,
                model_arch,
                model_arch,
                if compat.is_empty() {
                    "none installed".to_string()
                } else {
                    compat.join(", ")
                }
            ));
        }

        let mult = if req_lora.multiplier.is_finite() {
            req_lora.multiplier.clamp(-5.0, 5.0)
        } else {
            1.0
        };
        resolved.push(json!({
            "path": matched.path,
            "multiplier": mult,
            "is_high_noise": req_lora.is_high_noise
        }));
    }
    Ok(resolved)
}

pub async fn run_image_generation(
    cfg: &MediaBackendConfig,
    mut req: ImageGenRequest,
    active_job: Option<ActiveMediaJobSlot>,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let applied_recipe = crate::recipes::resolve_and_apply_recipe(&mut req)?;
    let mut cached_files: Option<Value> = None;

    let mut preset = if let Some(ov) = req.model_override.clone() {
        ImagePreset {
            canonical_name: req.model.clone().unwrap_or_else(|| "custom".to_string()),
            architecture: "custom".to_string(),
            model_block: ov,
            default_width: 1024,
            default_height: 1024,
            default_steps: 16,
            default_cfg: 1.0,
            default_method: "euler",
            default_cache_mode: "disabled",
        }
    } else {
        match resolve_image_preset(req.model.as_deref()) {
            Ok(p) => p,
            Err(preset_err) => {
                let requested = req.model.as_deref().unwrap_or("").trim();
                if requested.is_empty() {
                    return Err(preset_err);
                }
                let mut files = fetch_sd_model_files(cfg, false).await?;
                let first_try = resolve_image_checkpoint_from_files(requested, &files);
                let resolved = match first_try {
                    Some(res) => res,
                    None => {
                        files = fetch_sd_model_files(cfg, true).await?;
                        resolve_image_checkpoint_from_files(requested, &files)
                            .unwrap_or_else(|| Err(preset_err))
                    }
                };
                cached_files = Some(files);
                resolved?
            }
        }
    };

    let (width, height) = match (req.width, req.height, req.size.as_deref()) {
        (Some(w), Some(h), _) => (w, h),
        (_, _, Some(sz)) => parse_size_str(sz)?,
        (Some(w), None, None) => (w, w),
        (None, Some(h), None) => (h, h),
        (None, None, None) => (preset.default_width, preset.default_height),
    };

    let steps = req.steps.unwrap_or(preset.default_steps);
    let cfg_scale = req.cfg_scale.unwrap_or(preset.default_cfg);
    let method = req
        .sampler
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(preset.default_method);
    let seed = req.seed.unwrap_or(-1);
    let cache_mode = req
        .cache_mode
        .unwrap_or_else(|| preset.default_cache_mode.to_string());

    let resolved_loras = if let Some(ref req_loras) = req.loras {
        if req_loras.is_empty() {
            Vec::new()
        } else {
            let files_val = match cached_files {
                Some(ref v) => Some(v.clone()),
                None => fetch_sd_model_files(cfg, false).await.ok(),
            };
            let loras_val = fetch_sd_loras(cfg).await.ok();
            let catalog_loras = media_loras_from_sd(files_val.as_ref(), loras_val.as_ref());
            match resolve_loras_from_catalog(
                req_loras,
                &preset.architecture,
                req.force_lora_compat,
                &catalog_loras,
            ) {
                Ok(v) => v,
                Err(_) => {
                    let refreshed_files = fetch_sd_model_files(cfg, true).await.ok();
                    let refreshed_loras = fetch_sd_loras(cfg).await.ok();
                    let refreshed_catalog =
                        media_loras_from_sd(refreshed_files.as_ref(), refreshed_loras.as_ref());
                    resolve_loras_from_catalog(
                        req_loras,
                        &preset.architecture,
                        req.force_lora_compat,
                        &refreshed_catalog,
                    )?
                }
            }
        }
    } else {
        Vec::new()
    };

    let requested_cn = req
        .control_net
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let requested_ctrl_img = req
        .control_image
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let run_canny = req.canny_preprocess.unwrap_or(false);
    let mut normalized_ctrl_type = match req
        .control_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw_ty) => Some(normalize_control_type(raw_ty)?),
        None => None,
    };

    let mut applied_controlnet: Option<MediaControlNetInfo> = None;
    if let Some(ref cn_name) = requested_cn {
        if requested_ctrl_img.is_none() {
            return Err(format!(
                "ControlNet `{cn_name}` requires `control_image` (base64, data URL, or local image path)"
            ));
        }
        let files_val = match cached_files {
            Some(ref v) => Some(v.clone()),
            None => fetch_sd_model_files(cfg, false).await.ok(),
        };
        let catalog_cns = media_controlnets_from_sd(files_val.as_ref());
        let matched_cn = match resolve_control_net_from_catalog(
            cn_name,
            &preset.architecture,
            req.force_control_net_compat,
            &catalog_cns,
        ) {
            Ok(cn) => cn,
            Err(_) => {
                let refreshed = fetch_sd_model_files(cfg, true).await.ok();
                let refreshed_cns = media_controlnets_from_sd(refreshed.as_ref());
                resolve_control_net_from_catalog(
                    cn_name,
                    &preset.architecture,
                    req.force_control_net_compat,
                    &refreshed_cns,
                )?
            }
        };

        if matched_cn.is_union {
            if normalized_ctrl_type.is_none() && run_canny {
                normalized_ctrl_type = Some("canny".to_string());
            }
            let Some(ref ct) = normalized_ctrl_type else {
                return Err(format!(
                    "ControlNet `{}` is an SDXL ControlNet Union model and requires `control_type` (supported: {})",
                    matched_cn.id,
                    matched_cn.supported_control_types.join(", ")
                ));
            };
            if !matched_cn.supported_control_types.is_empty()
                && !matched_cn.supported_control_types.iter().any(|t| t == ct)
            {
                return Err(format!(
                    "control_type `{ct}` is not supported by ControlNet `{}` (supported: {})",
                    matched_cn.id,
                    matched_cn.supported_control_types.join(", ")
                ));
            }
        }

        apply_controlnet_to_model_block(
            &mut preset.model_block,
            &preset.architecture,
            &matched_cn.path,
            req.model_override.is_some(),
        )?;
        applied_controlnet = Some(matched_cn);
    }

    let resolved_control_image = match requested_ctrl_img {
        Some(ref raw_img) => Some(resolve_control_image_payload(raw_img, run_canny)?),
        None => None,
    };
    let control_strength = req
        .control_strength
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 2.0))
        .unwrap_or(0.9);

    let mut sample_params = json!({
        "sample_method": method,
        "sample_steps": steps,
        "guidance": {
            "txt_cfg": cfg_scale
        }
    });
    if let Some(sched) = req.scheduler.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        sample_params["scheduler"] = Value::String(sched.to_string());
    }

    let mut payload = json!({
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt.unwrap_or_default(),
        "width": width,
        "height": height,
        "seed": seed,
        "batch_count": 1,
        "model": preset.model_block,
        "sample_params": sample_params,
        "cache_mode": cache_mode,
        "output_format": "png",
        "preview": "none"
    });
    if !resolved_loras.is_empty() {
        payload["lora"] = Value::Array(resolved_loras.clone());
    }
    if let Some(cs) = req.clip_skip {
        if (1..=12).contains(&cs) {
            payload["clip_skip"] = json!(cs);
        }
    }
    if let Some(init) = req.init_image {
        if !init.trim().is_empty() {
            payload["init_image"] = Value::String(init);
            if let Some(str_val) = req.strength {
                if str_val.is_finite() && str_val > 0.0 && str_val <= 1.0 {
                    payload["strength"] = json!(str_val);
                }
            }
        }
    }
    if let Some(refs) = req.ref_images {
        if !refs.is_empty() {
            payload["ref_images"] = json!(refs);
        }
    }
    if let Some(ref ctrl_b64) = resolved_control_image {
        payload["control_image"] = Value::String(ctrl_b64.clone());
        payload["control_strength"] = json!(control_strength);
        if let Some(ref ct) = normalized_ctrl_type {
            payload["control_type"] = Value::String(ct.clone());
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
    if let Some(ref slot) = active_job {
        *slot.lock().await = Some(job_id.to_string());
    }

    let done_res = poll_sdcpp_job(&cfg.base_url, job_id, 900).await;
    if let Some(ref slot) = active_job {
        let mut guard = slot.lock().await;
        if guard.as_deref() == Some(job_id) {
            *guard = None;
        }
    }
    let done = done_res?;
    let b64 = done
        .pointer("/result/images/0/b64_json")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("Missing image b64_json in completed job `{job_id}`"))?;
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("Failed decoding PNG base64 from job `{job_id}`: {e}"))?;

    let ts = unix_ms_now();
    let model_name = preset.canonical_name;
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

    let mut resp = json!({
        "created": (ts / 1000) as u64,
        "model": model_name,
        "architecture": preset.architecture,
        "loras": resolved_loras,
        "job_id": job_id,
        "timing_ms": t0.elapsed().as_millis() as u64,
        "data": [item]
    });
    if let Some(recipe_name) = applied_recipe {
        resp["recipe"] = Value::String(recipe_name);
    }
    if let Some(cn) = applied_controlnet {
        resp["control_net"] = json!({
            "id": cn.id,
            "path": cn.path,
            "architecture": cn.architecture,
            "strength": control_strength,
            "control_type": normalized_ctrl_type,
            "canny_preprocess": run_canny,
        });
    } else if resolved_control_image.is_some() {
        resp["control_net"] = json!({
            "strength": control_strength,
            "control_type": normalized_ctrl_type,
            "canny_preprocess": run_canny,
        });
    }
    Ok(resp)
}

pub async fn run_video_generation(
    cfg: &MediaBackendConfig,
    req: VideoGenRequest,
    active_job: Option<ActiveMediaJobSlot>,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let mut cached_files: Option<Value> = None;

    let preset = if let Some(ov) = req.model_override {
        VideoPreset {
            canonical_name: req.model.clone().unwrap_or_else(|| "custom".to_string()),
            architecture: "custom".to_string(),
            model_block: ov,
            default_width: 768,
            default_height: 512,
            default_frames: 49,
            default_fps: 24,
            default_steps: 8,
            default_cfg: 1.0,
        }
    } else {
        match resolve_video_preset(req.model.as_deref()) {
            Ok(p) => p,
            Err(preset_err) => {
                let requested = req.model.as_deref().unwrap_or("").trim();
                if requested.is_empty() {
                    return Err(preset_err);
                }
                let mut files = fetch_sd_model_files(cfg, false).await?;
                let first_try = resolve_video_checkpoint_from_files(requested, &files);
                let resolved = match first_try {
                    Some(res) => res,
                    None => {
                        files = fetch_sd_model_files(cfg, true).await?;
                        resolve_video_checkpoint_from_files(requested, &files)
                            .unwrap_or_else(|| Err(preset_err))
                    }
                };
                cached_files = Some(files);
                resolved?
            }
        }
    };

    let width = req.width.unwrap_or(preset.default_width);
    let height = req.height.unwrap_or(preset.default_height);
    let frames = req.frames.unwrap_or(preset.default_frames);
    let fps = req.fps.unwrap_or(preset.default_fps);
    let steps = req.steps.unwrap_or(preset.default_steps);
    let cfg_scale = req.cfg_scale.unwrap_or(preset.default_cfg);
    let method = req
        .sampler
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("euler");
    let seed = req.seed.unwrap_or(-1);
    let out_fmt = req
        .output_format
        .unwrap_or_else(|| "avi".to_string())
        .to_ascii_lowercase();

    let resolved_loras = if let Some(ref req_loras) = req.loras {
        if req_loras.is_empty() {
            Vec::new()
        } else {
            let files_val = match cached_files {
                Some(ref v) => Some(v.clone()),
                None => fetch_sd_model_files(cfg, false).await.ok(),
            };
            let loras_val = fetch_sd_loras(cfg).await.ok();
            let catalog_loras = media_loras_from_sd(files_val.as_ref(), loras_val.as_ref());
            match resolve_loras_from_catalog(
                req_loras,
                &preset.architecture,
                req.force_lora_compat,
                &catalog_loras,
            ) {
                Ok(v) => v,
                Err(_) => {
                    let refreshed_files = fetch_sd_model_files(cfg, true).await.ok();
                    let refreshed_loras = fetch_sd_loras(cfg).await.ok();
                    let refreshed_catalog =
                        media_loras_from_sd(refreshed_files.as_ref(), refreshed_loras.as_ref());
                    resolve_loras_from_catalog(
                        req_loras,
                        &preset.architecture,
                        req.force_lora_compat,
                        &refreshed_catalog,
                    )?
                }
            }
        }
    } else {
        Vec::new()
    };

    let mut sample_params = json!({
        "sample_method": method,
        "sample_steps": steps,
        "guidance": {
            "txt_cfg": cfg_scale
        }
    });
    if let Some(sched) = req.scheduler.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        sample_params["scheduler"] = Value::String(sched.to_string());
    }

    let mut payload = json!({
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt.unwrap_or_default(),
        "width": width,
        "height": height,
        "video_frames": frames,
        "fps": fps,
        "seed": seed,
        "model": preset.model_block,
        "sample_params": sample_params,
        "output_format": out_fmt,
        "preview": "none"
    });
    if !resolved_loras.is_empty() {
        payload["lora"] = Value::Array(resolved_loras.clone());
    }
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
    if let Some(ref slot) = active_job {
        *slot.lock().await = Some(job_id.to_string());
    }

    let done_res = poll_sdcpp_job(&cfg.base_url, job_id, 1800).await;
    if let Some(ref slot) = active_job {
        let mut guard = slot.lock().await;
        if guard.as_deref() == Some(job_id) {
            *guard = None;
        }
    }
    let done = done_res?;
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
    let model_name = preset.canonical_name;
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
        "architecture": preset.architecture,
        "loras": resolved_loras,
        "job_id": job_id,
        "timing_ms": t0.elapsed().as_millis() as u64,
        "data": [item]
    }))
}

pub async fn cancel_media_job(cfg: &MediaBackendConfig, job_id: &str) -> bool {
    let cancel_path = format!("/sdcpp/v1/jobs/{job_id}/cancel");
    match http_json_request(&cfg.base_url, "POST", &cancel_path, None, 10).await {
        Ok((200, _)) => {
            eprintln!("[sinter/media] Requested cancellation for sd-server job `{job_id}`");
        }
        Ok((404, _)) => return true,
        Ok((st, val)) => {
            eprintln!(
                "[sinter/media] Cancel for job `{job_id}` returned HTTP {st}: {val}"
            );
            return false;
        }
        Err(err) => {
            eprintln!("[sinter/media] Cancel for job `{job_id}` failed: {err}");
            return false;
        }
    }
    // Wait briefly for sd-server to hit its next step/DGL cancellation checkpoint so a
    // subsequent `/sdcpp/v1/models/unload` does not immediately fail with HTTP 409 busy.
    let job_path = format!("/sdcpp/v1/jobs/{job_id}");
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if let Ok((200, val)) = http_json_request(&cfg.base_url, "GET", &job_path, None, 5).await {
            let status = val.get("status").and_then(|v| v.as_str()).unwrap_or("");
            if matches!(status, "cancelled" | "completed" | "failed") {
                eprintln!("[sinter/media] Media job `{job_id}` reached terminal state `{status}`");
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    false
}

pub async fn cancel_active_and_unload_media(
    cfg: &MediaBackendConfig,
    active_job: &ActiveMediaJobSlot,
) -> bool {
    let job_id = active_job.lock().await.take();
    if let Some(ref id) = job_id {
        let _ = cancel_media_job(cfg, id).await;
    }
    unload_media_models_with_retry(cfg, 4).await
}

pub async fn unload_media_models(cfg: &MediaBackendConfig) {
    let _ = unload_media_models_with_retry(cfg, 2).await;
}

pub async fn unload_media_models_with_retry(cfg: &MediaBackendConfig, max_attempts: usize) -> bool {
    let attempts = max_attempts.max(1);
    for attempt in 0..attempts {
        match http_json_request(&cfg.base_url, "POST", "/sdcpp/v1/models/unload", None, 10).await {
            Ok((200, _)) => {
                eprintln!("[sinter/media] Released heavy media weights on {}", cfg.base_url);
                return true;
            }
            Ok((409, val)) if attempt + 1 < attempts => {
                eprintln!(
                    "[sinter/media] sd-server busy during unload (attempt {}/{}): {val}",
                    attempt + 1,
                    attempts
                );
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            Ok((st, val)) => {
                eprintln!(
                    "[sinter/media] Media weight release returned HTTP {st}: {val}"
                );
                return false;
            }
            Err(err) => {
                eprintln!("[sinter/media] Media weight release skipped: {err}");
                return false;
            }
        }
    }
    false
}

/// Synchronous, short-timeout unload helper safe to call from Sinter's dedicated GPU worker
/// thread immediately before loading LLM weights when `sd-server` is holding warm models.
pub fn unload_media_models_blocking(cfg: &MediaBackendConfig) -> bool {
    let parsed = match parse_http_url(&cfg.base_url) {
        Ok(p) => p,
        Err(_) => return false,
    };
    let addr = format!("{}:{}", parsed.host, parsed.port);
    let sock_addr = match std::net::ToSocketAddrs::to_socket_addrs(&addr)
        .ok()
        .and_then(|mut it| it.next())
    {
        Some(a) => a,
        None => return false,
    };
    let mut stream = match std::net::TcpStream::connect_timeout(&sock_addr, Duration::from_secs(2)) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(8)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    let path = format!("{}/sdcpp/v1/models/unload", parsed.base_path);
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        parsed.host, parsed.port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    let n = stream.read(&mut buf).unwrap_or(0);
    let status_line = String::from_utf8_lossy(&buf[..n]);
    let ok = status_line.starts_with("HTTP/1.1 200") || status_line.starts_with("HTTP/1.0 200");
    if ok {
        eprintln!(
            "[sinter/media] Released warm media weights on {} before loading LLM",
            cfg.base_url
        );
    }
    ok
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
            architecture: Some("flux3_klein".to_string()),
            recipe: Some("flux3-klein".to_string()),
            default_size: Some("1024x1024".to_string()),
            runnable: has_file("flux3-image-klein"),
            missing_components: Vec::new(),
        },
        MediaModelInfo {
            id: "qwen-image-2.1".to_string(),
            label: "Qwen-Image 2.1".to_string(),
            kind: "image".to_string(),
            speed_hint: "~3 min".to_string(),
            description: "High-precision typography, posters & dense layouts (Q8)".to_string(),
            installed: has_file("qwen_image_2.1"),
            architecture: Some("qwen_image".to_string()),
            recipe: Some("qwen-image-21".to_string()),
            default_size: Some("1024x1024".to_string()),
            runnable: has_file("qwen_image_2.1"),
            missing_components: Vec::new(),
        },
        MediaModelInfo {
            id: "ltx-2.5".to_string(),
            label: "LTX-2.5 Distilled".to_string(),
            kind: "video".to_string(),
            speed_hint: "~1-2 min".to_string(),
            description: "24fps video with synchronized 48kHz stereo audio (INT8)".to_string(),
            installed: has_file("ltx-2.5"),
            architecture: Some("ltx25".to_string()),
            recipe: Some("ltx25-dev".to_string()),
            default_size: Some("768x512".to_string()),
            runnable: has_file("ltx-2.5"),
            missing_components: Vec::new(),
        },
    ];

    let has_t5 = files_val
        .and_then(|v| {
            find_sd_file_id(v, "text_encoders", "umt5")
                .or_else(|| find_sd_file_id(v, "text_encoders", "t5xxl"))
        })
        .is_some();
    let has_wan_vae = files_val
        .and_then(|v| find_sd_file_id(v, "vae", "wan"))
        .is_some();
    let has_krea2_llm = files_val.and_then(find_krea2_llm_id).is_some();
    let user_specs = crate::model_spec::load_user_specs();

    // Surface all additional checkpoints and diffusion_models discovered by sd-server.
    if let Some(arr) = files_val
        .and_then(|v| v.get("files"))
        .and_then(|v| v.as_array())
    {
        for entry in arr {
            let category = entry.get("category").and_then(|v| v.as_str()).unwrap_or("");
            if category != "diffusion_models" && category != "checkpoints" {
                continue;
            }
            let Some(name) = entry.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let id = entry.get("id").and_then(|v| v.as_str()).unwrap_or(name);
            let lower = name.to_ascii_lowercase();
            if lower.contains("flux3-image-klein")
                || lower.contains("qwen_image_2.1")
                || lower.contains("ltx-2.5")
            {
                continue;
            }
            let stem = name
                .trim_end_matches(".gguf")
                .trim_end_matches(".safetensors")
                .trim_end_matches(".ckpt");
            let path_str = entry.get("path").and_then(Value::as_str).unwrap_or("");
            let arch = probe_sd_architecture(Path::new(path_str));

            if !user_specs.is_empty() {
                let tensor_keys = probe_sd_tensor_keys(Path::new(path_str));
                if let Some(plan) = crate::model_spec::resolve_diffusion_spec_for_file(
                    &user_specs,
                    None,
                    id,
                    name,
                    category,
                    &arch,
                    &tensor_keys,
                    files_val,
                ) {
                    let speed = if plan.defaults.speed_hint.trim().is_empty() {
                        "~15-30s".to_string()
                    } else {
                        plan.defaults.speed_hint.clone()
                    };
                    let desc = if plan.runnable {
                        format!(
                            "User ModelSpec `{}` ({name}) — recipe `{}`",
                            plan.spec_name, plan.sd_recipe
                        )
                    } else {
                        format!(
                            "User ModelSpec `{}` ({name}) — missing companion files",
                            plan.spec_name
                        )
                    };
                    models.push(MediaModelInfo {
                        id: stem.to_string(),
                        label: stem.to_string(),
                        kind: plan.media_kind,
                        speed_hint: speed,
                        description: desc,
                        installed: true,
                        architecture: Some(plan.architecture),
                        recipe: Some(plan.sd_recipe),
                        default_size: Some(format!(
                            "{}x{}",
                            plan.defaults.width, plan.defaults.height
                        )),
                        runnable: plan.runnable,
                        missing_components: plan.missing_components,
                    });
                    continue;
                }
            }

            let (kind, recipe, default_size, speed_hint, description, runnable, missing) =
                match arch.as_str() {
                    "sdxl" if category == "checkpoints" => (
                        "image",
                        Some("sdxl-checkpoint".to_string()),
                        Some("1024x1024".to_string()),
                        "~15-25s",
                        format!("SDXL checkpoint ({name}) — supports SDXL LoRAs"),
                        true,
                        Vec::new(),
                    ),
                    "sd15" if category == "checkpoints" => (
                        "image",
                        Some("sd1-checkpoint".to_string()),
                        Some("512x512".to_string()),
                        "~5-10s",
                        format!("SD 1.5 checkpoint ({name}) — supports SD 1.5 LoRAs"),
                        true,
                        Vec::new(),
                    ),
                    "kera2" => {
                        let mut m = Vec::new();
                        if category != "diffusion_models" {
                            m.push(format!("move `{name}` into diffusion_models/"));
                        }
                        if !has_krea2_llm {
                            m.push("Qwen3-VL 4B text encoder in text_encoders/".to_string());
                        }
                        if !has_wan_vae {
                            m.push("Wan 2.1 VAE (wan_2.1_vae.safetensors) in vae/".to_string());
                        }
                        let ok = m.is_empty();
                        let krea2_recipe = if is_krea2_turbo_model(stem) {
                            "krea2-turbo"
                        } else {
                            "krea2-raw"
                        };
                        (
                            "image",
                            Some(krea2_recipe.to_string()),
                            Some("1024x1024".to_string()),
                            "~15-25s",
                            if ok {
                                format!("Krea 2 model ({name}) — supports Krea 2 LoRAs")
                            } else {
                                format!("Krea 2 model ({name}) — missing companion files")
                            },
                            ok,
                            m,
                        )
                    }
                    "wan14b" | "wan21" | "wan22" => {
                        let mut m = Vec::new();
                        if category != "diffusion_models" {
                            m.push(format!("move `{name}` into diffusion_models/"));
                        }
                        if !has_t5 {
                            m.push("UMT5-XXL text encoder in text_encoders/".to_string());
                        }
                        if !has_wan_vae {
                            m.push("Wan 2.1 VAE in vae/".to_string());
                        }
                        let ok = m.is_empty();
                        (
                            "video",
                            Some("wan21-i2v".to_string()),
                            Some("832x480".to_string()),
                            "~2-4 min",
                            if ok {
                                format!("Wan video model ({name}) — supports Wan 14B LoRAs")
                            } else {
                                format!("Wan video model ({name}) — missing companion files")
                            },
                            ok,
                            m,
                        )
                    }
                    "minimax_h3" => (
                        "video",
                        None,
                        None,
                        "unsupported",
                        format!("Minimax H3 checkpoint ({name}) — no sd-server recipe yet"),
                        false,
                        vec!["sd-server recipe for Minimax H3".to_string()],
                    ),
                    _ => {
                        let k = if lower.contains("video") || lower.contains("wan") || lower.contains("ltx") {
                            "video"
                        } else {
                            "image"
                        };
                        (
                            k,
                            None,
                            None,
                            "local",
                            format!("Installed in sd-server ({name})"),
                            false,
                            vec!["unknown sd-server recipe".to_string()],
                        )
                    }
                };

            models.push(MediaModelInfo {
                id: stem.to_string(),
                label: stem.to_string(),
                kind: kind.to_string(),
                speed_hint: speed_hint.to_string(),
                description,
                installed: true,
                architecture: Some(arch),
                recipe,
                default_size,
                runnable,
                missing_components: missing,
            });
        }
    }

    models
}

pub fn media_loras_from_sd(
    files_val: Option<&Value>,
    loras_val: Option<&Value>,
) -> Vec<MediaLoraInfo> {
    let mut path_lookup: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    if let Some(arr) = files_val
        .and_then(|v| v.get("files"))
        .and_then(Value::as_array)
    {
        for entry in arr {
            if entry.get("category").and_then(Value::as_str) != Some("loras") {
                continue;
            }
            if let (Some(name), Some(full_path)) = (
                entry.get("name").and_then(Value::as_str),
                entry.get("path").and_then(Value::as_str),
            ) {
                path_lookup.insert(name.to_ascii_lowercase(), full_path.to_string());
            }
        }
    }

    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();

    if let Some(arr) = loras_val.and_then(Value::as_array) {
        for entry in arr {
            let Some(rel_path) = entry.get("path").and_then(Value::as_str) else {
                continue;
            };
            let name = entry
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(rel_path)
                .to_string();
            let id = normalize_lookup_key(rel_path);
            if !seen.insert(id.clone()) {
                continue;
            }
            let fname_key = Path::new(rel_path)
                .file_name()
                .map(|s| s.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_else(|| rel_path.to_ascii_lowercase());
            let disk_path = path_lookup.get(&fname_key);
            let (arch, size_bytes) = if let Some(dp) = disk_path {
                let p = Path::new(dp);
                let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                (probe_sd_architecture(p), sz)
            } else {
                (probe_sd_architecture(Path::new(rel_path)), 0)
            };
            let compatible_with = lora_compatible_architectures(&arch);
            out.push(MediaLoraInfo {
                id: name.clone(),
                name,
                path: rel_path.to_string(),
                architecture: arch,
                compatible_with,
                size_bytes,
            });
        }
    } else if let Some(arr) = files_val
        .and_then(|v| v.get("files"))
        .and_then(Value::as_array)
    {
        for entry in arr {
            if entry.get("category").and_then(Value::as_str) != Some("loras") {
                continue;
            }
            let Some(name) = entry.get("name").and_then(Value::as_str) else {
                continue;
            };
            let stem = name
                .trim_end_matches(".safetensors")
                .trim_end_matches(".gguf")
                .to_string();
            if !seen.insert(stem.to_ascii_lowercase()) {
                continue;
            }
            let full_path = entry.get("path").and_then(Value::as_str).unwrap_or(name);
            let p = Path::new(full_path);
            let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let arch = probe_sd_architecture(p);
            let compatible_with = lora_compatible_architectures(&arch);
            out.push(MediaLoraInfo {
                id: stem.clone(),
                name: stem,
                path: name.to_string(),
                architecture: arch,
                compatible_with,
                size_bytes: sz,
            });
        }
    }

    out.sort_by(|a, b| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()));
    out
}

pub fn media_controlnets_from_sd(files_val: Option<&Value>) -> Vec<MediaControlNetInfo> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let Some(arr) = files_val
        .and_then(|v| v.get("files"))
        .and_then(Value::as_array)
    else {
        return out;
    };

    for entry in arr {
        if entry.get("category").and_then(Value::as_str) != Some("controlnet") {
            continue;
        }
        let Some(name) = entry.get("name").and_then(Value::as_str) else {
            continue;
        };
        let file_id = entry
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("controlnet/{name}"));
        let stem = name
            .trim_end_matches(".safetensors")
            .trim_end_matches(".gguf")
            .trim_end_matches(".ckpt")
            .trim_end_matches(".pt")
            .to_string();
        if !seen.insert(stem.to_ascii_lowercase()) {
            continue;
        }
        let disk_path = entry.get("path").and_then(Value::as_str).unwrap_or(name);
        let p = Path::new(disk_path);
        let size_bytes = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        let (arch, is_union, supported_control_types) = probe_controlnet_metadata(p);
        let compatible_with = match arch.as_str() {
            "sdxl" => vec!["sdxl".to_string()],
            "sd15" => vec!["sd15".to_string()],
            other if other != "unknown" => vec![other.to_string()],
            _ => Vec::new(),
        };
        out.push(MediaControlNetInfo {
            id: stem.clone(),
            name: stem,
            path: file_id,
            architecture: arch,
            compatible_with,
            is_union,
            supported_control_types,
            size_bytes,
        });
    }

    out.sort_by(|a, b| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()));
    out
}

pub async fn discover_media_catalog(cfg: &MediaBackendConfig) -> MediaCatalogSnapshot {
    // Refresh sd-server's directory index (fast ~5ms scan, cached for 10s by server.rs)
    // so newly added checkpoints, LoRAs, and ControlNets appear automatically without restarting sd-server.
    let _ = http_json_request(&cfg.base_url, "POST", "/sdcpp/v1/models/refresh", None, 2).await;
    let files_val = match http_json_request(&cfg.base_url, "GET", "/sdcpp/v1/model-files", None, 2).await {
        Ok((200, val)) => Some(val),
        _ => None,
    };
    let loras_val = match http_json_request(&cfg.base_url, "GET", "/sdapi/v1/loras", None, 2).await {
        Ok((200, val)) => Some(val),
        _ => None,
    };
    let models = media_models_from_sd_files(files_val.as_ref());
    let loras = media_loras_from_sd(files_val.as_ref(), loras_val.as_ref());
    let controlnets = media_controlnets_from_sd(files_val.as_ref());
    MediaCatalogSnapshot {
        models,
        loras,
        controlnets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kera2_turbo_model_detection() {
        assert!(is_krea2_turbo_model("example_krea2_int8_convrot"));
        assert!(is_krea2_turbo_model("some_model_int8_convrot"));
        assert!(is_krea2_turbo_model("krea2_turbo_fp16"));
        assert!(!is_krea2_turbo_model("example_krea2_fp16"));
        assert!(!is_krea2_turbo_model("example_sdxl_ckpt"));
    }

    #[test]
    fn kera2_model_resolves_to_krea2_turbo_recipe_with_companions() {
        let dir = std::env::temp_dir().join(format!("sinter-kera2-test-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("diffusion_models")).unwrap();
        let ckpt = write_fake_safetensors(
            &dir.join("diffusion_models"),
            "example_krea2_int8_convrot.safetensors",
            &json!({
                "attn.wk.weight": { "shape": [1] },
                "double_stream_blocks.0.attn.to_q_k.weight": { "shape": [1] }
            }),
        );
        let files = json!({"files": [
            {
                "id": "diffusion_models/example_krea2_int8_convrot.safetensors",
                "name": "example_krea2_int8_convrot.safetensors",
                "kind": "diffusion_model",
                "category": "diffusion_models",
                "path": ckpt.to_str().unwrap()
            },
            {
                "id": "text_encoders/Qwen3VL-4B-Instruct-Q8_0.gguf",
                "name": "Qwen3VL-4B-Instruct-Q8_0.gguf",
                "category": "text_encoders",
                "path": "/tmp/qwen3vl-4b.gguf"
            },
            {
                "id": "vae/wan_2.1_vae.safetensors",
                "name": "wan_2.1_vae.safetensors",
                "category": "vae",
                "path": "/tmp/wan_2.1_vae.safetensors"
            }
        ]});
        let preset = resolve_image_checkpoint_from_files("example_krea2_int8_convrot", &files)
            .expect("kera2 model should resolve")
            .expect("kera2 model should succeed");
        assert_eq!(preset.architecture, "kera2");
        assert_eq!(preset.model_block["recipe"].as_str().unwrap(), "krea2-turbo");
        assert_eq!(
            preset.model_block["models"]["diffusion_model"].as_str().unwrap(),
            "diffusion_models/example_krea2_int8_convrot.safetensors"
        );
        assert_eq!(
            preset.model_block["models"]["llm"].as_str().unwrap(),
            "text_encoders/Qwen3VL-4B-Instruct-Q8_0.gguf"
        );
        assert_eq!(
            preset.model_block["models"]["vae"].as_str().unwrap(),
            "vae/wan_2.1_vae.safetensors"
        );
        assert_eq!(preset.default_steps, 8);
        assert_eq!(preset.default_cfg, 1.0);
        assert_eq!(preset.default_method, "euler");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn non_convrot_kera2_model_uses_krea2_raw_recipe() {
        let dir = std::env::temp_dir().join(format!("sinter-kera2-plain-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("diffusion_models")).unwrap();
        let ckpt = write_fake_safetensors(
            &dir.join("diffusion_models"),
            "example_krea2_fp16.safetensors",
            &json!({
                "attn.wk.weight": { "shape": [1] },
                "double_stream_blocks.0.attn.to_q_k.weight": { "shape": [1] }
            }),
        );
        let files = json!({"files": [
            {
                "id": "diffusion_models/example_krea2_fp16.safetensors",
                "name": "example_krea2_fp16.safetensors",
                "category": "diffusion_models",
                "path": ckpt.to_str().unwrap()
            },
            {
                "id": "text_encoders/Qwen3VL-4B-Instruct-Q8_0.gguf",
                "name": "Qwen3VL-4B-Instruct-Q8_0.gguf",
                "category": "text_encoders",
                "path": "/tmp/qwen3vl-4b.gguf"
            },
            {
                "id": "vae/wan_2.1_vae.safetensors",
                "name": "wan_2.1_vae.safetensors",
                "category": "vae",
                "path": "/tmp/wan_2.1_vae.safetensors"
            }
        ]});
        let preset = resolve_image_checkpoint_from_files("example_krea2_fp16", &files)
            .expect("kera2 model should resolve")
            .expect("kera2 model should succeed");
        assert_eq!(preset.architecture, "kera2");
        assert_eq!(preset.model_block["recipe"].as_str().unwrap(), "krea2-raw");
        assert_eq!(preset.default_steps, 20);
        assert_eq!(preset.default_cfg, 3.5);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn kera2_checkpoints_surface_as_runnable_in_media_models_from_sd_files() {
        let dir = std::env::temp_dir().join(format!("sinter-kera2-disc-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("diffusion_models")).unwrap();
        let header = json!({
            "attn.wk.weight": { "shape": [1] },
            "double_stream_blocks.0.attn.to_q_k.weight": { "shape": [1] }
        });
        let plain_ckpt = write_fake_safetensors(
            &dir.join("diffusion_models"),
            "example_krea2_fp16.safetensors",
            &header,
        );
        let convrot_ckpt = write_fake_safetensors(
            &dir.join("diffusion_models"),
            "example_krea2_int8_convrot.safetensors",
            &header,
        );
        let files = json!({
            "files": [
                {
                    "id": "diffusion_models/example_krea2_fp16.safetensors",
                    "name": "example_krea2_fp16.safetensors",
                    "category": "diffusion_models",
                    "path": plain_ckpt.to_str().unwrap(),
                },
                {
                    "id": "diffusion_models/example_krea2_int8_convrot.safetensors",
                    "name": "example_krea2_int8_convrot.safetensors",
                    "category": "diffusion_models",
                    "path": convrot_ckpt.to_str().unwrap(),
                },
                {
                    "id": "text_encoders/Qwen3VL-4B-Instruct-Q8_0.gguf",
                    "name": "Qwen3VL-4B-Instruct-Q8_0.gguf",
                    "category": "text_encoders",
                    "path": "/tmp/qwen3vl-4b.gguf",
                },
                {
                    "id": "vae/wan_2.1_vae.safetensors",
                    "name": "wan_2.1_vae.safetensors",
                    "category": "vae",
                    "path": "/tmp/wan_2.1_vae.safetensors",
                }
            ]
        });

        let models = media_models_from_sd_files(Some(&files));
        let plain = models
            .iter()
            .find(|m| m.id == "example_krea2_fp16")
            .expect("plain kera2 model must be discovered");
        assert_eq!(plain.kind, "image");
        assert_eq!(plain.architecture.as_deref(), Some("kera2"));
        assert_eq!(plain.recipe.as_deref(), Some("krea2-raw"));
        assert_eq!(plain.default_size.as_deref(), Some("1024x1024"));
        assert!(plain.runnable);
        assert!(plain.missing_components.is_empty());

        let convrot = models
            .iter()
            .find(|m| m.id == "example_krea2_int8_convrot")
            .expect("convrot kera2 model must be discovered");
        assert_eq!(convrot.kind, "image");
        assert_eq!(convrot.architecture.as_deref(), Some("kera2"));
        assert_eq!(convrot.recipe.as_deref(), Some("krea2-turbo"));
        assert!(convrot.runnable);
        assert!(convrot.missing_components.is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }

    fn write_fake_safetensors(dir: &Path, name: &str, header: &Value) -> PathBuf {
        let p = dir.join(name);
        let bytes = serde_json::to_vec(header).expect("json");
        let mut raw = Vec::with_capacity(8 + bytes.len());
        raw.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&bytes);
        fs::write(&p, raw).expect("write fake safetensors");
        p
    }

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
    fn test_safetensors_arch_detection_and_dynamic_checkpoint_resolution() {
        let dir = std::env::temp_dir().join(format!("sinter-arch-test-{}", unix_ms_now()));
        fs::create_dir_all(&dir).expect("mkdir");

        let sdxl_ckpt = write_fake_safetensors(
            &dir,
            "CustomRealism.safetensors",
            &json!({
                "conditioner.embedders.1.model.transformer.weight": {"dtype": "F16", "shape": [1280, 1280], "data_offsets": [0, 0]},
                "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": {"dtype": "F16", "shape": [640, 2048], "data_offsets": [0, 0]}
            }),
        );
        let sd15_ckpt = write_fake_safetensors(
            &dir,
            "FilmV7.safetensors",
            &json!({
                "cond_stage_model.transformer.text_model.embeddings.position_ids": {"dtype": "I64", "shape": [1, 77], "data_offsets": [0, 0]},
                "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight": {"dtype": "F16", "shape": [320, 768], "data_offsets": [0, 0]}
            }),
        );
        let sdxl_lora = write_fake_safetensors(
            &dir,
            "detail_slider.safetensors",
            &json!({
                "lora_unet_down_blocks_2_attentions_0_transformer_blocks_2_attn1_to_k.lora_down.weight": {"dtype": "F16", "shape": [4, 1280], "data_offsets": [0, 0]}
            }),
        );
        let wan_lora = write_fake_safetensors(
            &dir,
            "camera_pan.safetensors",
            &json!({
                "diffusion_model.blocks.0.cross_attn.k.lora_A.weight": {"dtype": "F16", "shape": [32, 5120], "data_offsets": [0, 0]}
            }),
        );

        assert_eq!(probe_sd_architecture(&sdxl_ckpt), "sdxl");
        assert_eq!(probe_sd_architecture(&sd15_ckpt), "sd15");
        assert_eq!(probe_sd_architecture(&sdxl_lora), "sdxl");
        assert_eq!(probe_sd_architecture(&wan_lora), "wan14b");

        let files_val = json!({
            "files": [
                {"category": "checkpoints", "id": "checkpoints/CustomRealism.safetensors", "name": "CustomRealism.safetensors", "path": sdxl_ckpt.display().to_string()},
                {"category": "checkpoints", "id": "checkpoints/FilmV7.safetensors", "name": "FilmV7.safetensors", "path": sd15_ckpt.display().to_string()},
                {"category": "loras", "id": "loras/detail_slider.safetensors", "name": "detail_slider.safetensors", "path": sdxl_lora.display().to_string()},
                {"category": "loras", "id": "loras/camera_pan.safetensors", "name": "camera_pan.safetensors", "path": wan_lora.display().to_string()}
            ]
        });

        let resolved_sdxl = resolve_image_checkpoint_from_files("CustomRealism", &files_val)
            .expect("matched")
            .expect("ok sdxl");
        assert_eq!(resolved_sdxl.architecture, "sdxl");
        assert_eq!(resolved_sdxl.model_block["recipe"], "sdxl-checkpoint");
        assert_eq!(resolved_sdxl.default_width, 1024);

        let resolved_sd15 = resolve_image_checkpoint_from_files("sd/checkpoints/FilmV7.safetensors", &files_val)
            .expect("matched")
            .expect("ok sd15");
        assert_eq!(resolved_sd15.architecture, "sd15");
        assert_eq!(resolved_sd15.model_block["recipe"], "sd1-checkpoint");
        assert_eq!(resolved_sd15.default_width, 512);

        let catalog_loras = media_loras_from_sd(Some(&files_val), None);
        assert_eq!(catalog_loras.len(), 2);

        let ok_loras = resolve_loras_from_catalog(
            &[LoraRequest { path: "detail_slider".to_string(), multiplier: 0.75, is_high_noise: false }],
            "sdxl",
            false,
            &catalog_loras,
        )
        .expect("compatible sdxl lora");
        assert_eq!(ok_loras[0]["path"], "detail_slider.safetensors");
        assert_eq!(ok_loras[0]["multiplier"], 0.75);

        let bad_lora = resolve_loras_from_catalog(
            &[LoraRequest { path: "camera_pan".to_string(), multiplier: 1.0, is_high_noise: false }],
            "sdxl",
            false,
            &catalog_loras,
        );
        assert!(bad_lora.is_err(), "wan14b lora must be rejected on sdxl checkpoint");

        fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn test_atomic_save() {
        let dir = std::env::temp_dir().join(format!("sinter-media-test-{}", unix_ms_now()));
        let saved = save_bytes_atomically(&dir, "probe.bin", b"abc123").expect("save");
        assert_eq!(fs::read(&saved).expect("read"), b"abc123");
        fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn test_controlnet_probing_resolution_recipe_upgrade_and_canny_preprocess() {
        let dir = std::env::temp_dir().join(format!("sinter-cn-test-{}", unix_ms_now()));
        fs::create_dir_all(&dir).expect("mkdir");

        let sdxl_union_promax = write_fake_safetensors(
            &dir,
            "controlnet-union-sdxl-1.0-promax.safetensors",
            &json!({
                "task_embedding": {"dtype": "F16", "shape": [8, 320], "data_offsets": [0, 0]},
                "control_add_embedding.linear_1.weight": {"dtype": "F16", "shape": [1280, 2048], "data_offsets": [0, 0]},
                "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight": {"dtype": "F16", "shape": [640, 2048], "data_offsets": [0, 0]}
            }),
        );
        let sdxl_union_std = write_fake_safetensors(
            &dir,
            "controlnet-union-sdxl-1.0.safetensors",
            &json!({
                "task_embedding": {"dtype": "F16", "shape": [6, 320], "data_offsets": [0, 0]},
                "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight": {"dtype": "F16", "shape": [640, 2048], "data_offsets": [0, 0]}
            }),
        );
        let sd15_canny = write_fake_safetensors(
            &dir,
            "control_v11p_sd15_canny.safetensors",
            &json!({
                "control_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight": {"dtype": "F16", "shape": [320, 768], "data_offsets": [0, 0]}
            }),
        );

        let (a_pm, u_pm, t_pm) = probe_controlnet_metadata(&sdxl_union_promax);
        assert_eq!(a_pm, "sdxl");
        assert!(u_pm);
        assert_eq!(t_pm.len(), 8);
        assert!(t_pm.iter().any(|t| t == "tile"));
        assert!(t_pm.iter().any(|t| t == "repaint"));

        let (a_std, u_std, t_std) = probe_controlnet_metadata(&sdxl_union_std);
        assert_eq!(a_std, "sdxl");
        assert!(u_std);
        assert_eq!(t_std.len(), 6);
        assert!(!t_std.iter().any(|t| t == "tile"));

        let (a_15, u_15, t_15) = probe_controlnet_metadata(&sd15_canny);
        assert_eq!(a_15, "sd15");
        assert!(!u_15);
        assert!(t_15.is_empty());

        let files_val = json!({
            "files": [
                {"category": "controlnet", "id": "controlnet/controlnet-union-sdxl-1.0-promax.safetensors", "name": "controlnet-union-sdxl-1.0-promax.safetensors", "path": sdxl_union_promax.display().to_string()},
                {"category": "controlnet", "id": "controlnet/control_v11p_sd15_canny.safetensors", "name": "control_v11p_sd15_canny.safetensors", "path": sd15_canny.display().to_string()}
            ]
        });
        let catalog = media_controlnets_from_sd(Some(&files_val));
        assert_eq!(catalog.len(), 2);

        let matched = resolve_control_net_from_catalog("controlnet-union-sdxl-1.0-promax", "sdxl", false, &catalog)
            .expect("sdxl union matches sdxl");
        assert_eq!(matched.path, "controlnet/controlnet-union-sdxl-1.0-promax.safetensors");

        assert!(
            resolve_control_net_from_catalog("control_v11p_sd15_canny", "sdxl", false, &catalog).is_err(),
            "sd15 controlnet must be rejected on sdxl without force_control_net_compat"
        );
        assert!(
            resolve_control_net_from_catalog("control_v11p_sd15_canny", "sdxl", true, &catalog).is_ok(),
            "force_control_net_compat allows override"
        );

        // Control type normalization + aliases
        assert_eq!(normalize_control_type("pose").unwrap(), "openpose");
        assert_eq!(normalize_control_type("SEG").unwrap(), "segment");
        assert_eq!(normalize_control_type("inpaint").unwrap(), "repaint");
        assert_eq!(normalize_control_type("edges").unwrap(), "canny");
        assert!(normalize_control_type("nonsense").is_err());

        // Automatic recipe upgrade: sdxl-checkpoint -> sdxl-controlnet, sd1-checkpoint -> sd1-controlnet
        let mut sdxl_block = json!({"recipe": "sdxl-checkpoint", "models": {"model": "checkpoints/sdxl_base_1.0.safetensors"}});
        apply_controlnet_to_model_block(&mut sdxl_block, "sdxl", &matched.path, false).unwrap();
        assert_eq!(sdxl_block["recipe"], "sdxl-controlnet");
        assert_eq!(sdxl_block["models"]["control_net"], matched.path);

        let mut sd1_block = json!({"recipe": "sd1-checkpoint", "models": {"model": "checkpoints/majicmix7.safetensors"}});
        apply_controlnet_to_model_block(&mut sd1_block, "sd15", "controlnet/control_v11p_sd15_canny.safetensors", false).unwrap();
        assert_eq!(sd1_block["recipe"], "sd1-controlnet");
        assert_eq!(sd1_block["models"]["control_net"], "controlnet/control_v11p_sd15_canny.safetensors");

        let mut flux_block = json!({"recipe": "flux3-klein", "models": {}});
        assert!(apply_controlnet_to_model_block(&mut flux_block, "flux3_klein", &matched.path, false).is_err());

        // Built-in Canny preprocessor on a 32x32 black/white step-edge PNG
        let mut src_img = image::RgbImage::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                let c = if x >= 16 { 255u8 } else { 0u8 };
                src_img.put_pixel(x, y, image::Rgb([c, c, c]));
            }
        }
        let img_path = dir.join("step.png");
        src_img.save(&img_path).expect("save png");
        let b64_edges = resolve_control_image_payload(&img_path.display().to_string(), true).expect("canny");
        let edge_bytes = base64::engine::general_purpose::STANDARD.decode(&b64_edges).expect("b64");
        let edge_img = image::load_from_memory(&edge_bytes).expect("decode edges").to_rgb8();
        assert_eq!(edge_img.dimensions(), (32, 32));
        let edge_pixels = edge_img.pixels().filter(|p| p.0[0] == 255).count();
        assert!(edge_pixels >= 16, "expected strong vertical edge pixels, got {edge_pixels}");
        assert_eq!(edge_img.get_pixel(2, 16).0, [0, 0, 0], "flat region stays black");
        assert_eq!(edge_img.get_pixel(29, 16).0, [0, 0, 0], "flat white region stays black");

        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
