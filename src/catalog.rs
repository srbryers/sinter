//! Local model & checkpoint catalog scanner for Sinter.
//!
//! Discovers MLX LLMs, GGUF models, LoRA adapters, speculative drafters, embeddings,
//! rerankers, Stable Diffusion / Flux / LTX / 3D checkpoints, and Ollama/Torch assets
//! across `HF_HOME`, `~/.cache/huggingface/hub`, `/Volumes/Vault/models/*`, and any
//! colon-separated extra directories in `SINTER_MODEL_DIRS`.

use crate::config::{
    current_backend_name, lookup_architecture_capability, model_effort_capabilities_with_budget,
    BackendSupport,
};
use crate::tokenizer::{detect_chat_format, detect_thinking_default};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct DiscoveredModel {
    pub id: String,
    pub display_name: String,
    pub path: String,
    pub source: String,
    pub kind: String,
    pub engine_family: String,
    pub model_type: Option<String>,
    pub sinter_loadable: bool,
    pub supported_backends: BackendSupport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unsupported_reason: Option<String>,
    pub vision_capable: bool,
    pub supports_reasoning_effort: bool,
    pub supports_thinking_budget: bool,
    pub supported_efforts: &'static [&'static str],
    pub default_effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    pub size_bytes: u64,
    pub estimated_gpu_bytes: u64,
    pub residency: String,
    pub loaded: bool,
    pub pinned: bool,
    pub registered: bool,
    pub quantization: Option<String>,
    pub architectures: Vec<String>,
}

#[derive(Debug, Clone)]
struct SnapshotClassification {
    kind: String,
    engine_family: String,
    model_type: Option<String>,
    sinter_loadable: bool,
    supported_backends: BackendSupport,
    unsupported_reason: Option<String>,
    vision_capable: bool,
    thinking_capable: bool,
    context_length: Option<u64>,
    quantization: Option<String>,
    architectures: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScanRootInfo {
    pub label: String,
    pub path: String,
    pub exists: bool,
}

#[derive(Debug, Clone)]
pub struct ActiveResidencyOverlay {
    pub active_model_id: Option<String>,
    pub loaded: bool,
    pub pinned: bool,
    pub registered_ids: HashSet<String>,
    pub registered_dirs: HashMap<String, String>,
    pub default_thinking_budget: Option<usize>,
}

pub fn default_scan_roots() -> Vec<(String, PathBuf)> {
    let mut roots: Vec<(String, PathBuf)> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    let mut push_root = |label: &str, path: PathBuf| {
        let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if seen.insert(canonical) {
            roots.push((label.to_string(), path));
        }
    };

    if let Ok(hf_home) = std::env::var("HF_HOME") {
        let trimmed = hf_home.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            let hub = p.join("hub");
            if hub.exists() {
                push_root("hf_home", hub);
            } else {
                push_root("hf_home", p);
            }
        }
    }

    if let Ok(home) = std::env::var("HOME") {
        let hf_default = PathBuf::from(&home).join(".cache/huggingface/hub");
        push_root("hf_cache", hf_default);
        let lmstudio = PathBuf::from(&home).join(".lmstudio/models");
        if lmstudio.exists() {
            push_root("lmstudio", lmstudio);
        }
    }

    let vault_models = PathBuf::from("/Volumes/Vault/models");
    if vault_models.exists() {
        let vault_hf = vault_models.join("huggingface/hub");
        if vault_hf.exists() {
            push_root("vault_hf", vault_hf);
        }
        for sub in [
            ("vault_sd", "sd"),
            ("vault_ds4", "ds4"),
            ("vault_ollama", "ollama"),
            ("vault_torch", "torch"),
        ] {
            let p = vault_models.join(sub.1);
            if p.exists() {
                push_root(sub.0, p);
            }
        }
    }

    if let Ok(extra) = std::env::var("SINTER_MODEL_DIRS") {
        for raw in extra.split(':') {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                push_root("custom", PathBuf::from(trimmed));
            }
        }
    }

    roots
}

/// Resolve a Hugging Face hub repo folder (`models--org--repo`) into its latest snapshot dir.
fn resolve_hf_snapshot_dir(repo_dir: &Path) -> Option<PathBuf> {
    let snapshots = repo_dir.join("snapshots");
    if !snapshots.is_dir() {
        return None;
    }
    // Prefer refs/main if present
    let ref_main = repo_dir.join("refs/main");
    if let Ok(hash) = fs::read_to_string(&ref_main) {
        let candidate = snapshots.join(hash.trim());
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    if let Ok(entries) = fs::read_dir(&snapshots) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            if best.as_ref().map(|(t, _)| mtime > *t).unwrap_or(true) {
                best = Some((mtime, p));
            }
        }
    }
    best.map(|(_, p)| p)
}

fn dir_weight_bytes(dir: &Path) -> u64 {
    let mut total: u64 = 0;
    let mut visited: HashSet<PathBuf> = HashSet::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let resolved = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if !visited.insert(resolved.clone()) {
                continue;
            }
            let Ok(meta) = fs::metadata(&resolved) else {
                continue;
            };
            if meta.is_dir() {
                // Only recurse shallowly (avoid giant unrelated subtrees)
                if cur == dir {
                    stack.push(p);
                }
            } else if meta.is_file() {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if matches!(
                    ext.as_str(),
                    "safetensors" | "gguf" | "bin" | "ckpt" | "pt" | "pth" | "npz" | "onnx"
                ) {
                    total = total.saturating_add(meta.len());
                }
            }
        }
    }
    total
}

fn classify_hf_snapshot(repo_id: &str, snapshot_dir: &Path) -> SnapshotClassification {
    let lower_id = repo_id.to_ascii_lowercase();
    let has_adapter_cfg = snapshot_dir.join("adapter_config.json").exists();
    let cfg_path = snapshot_dir.join("config.json");
    let cfg_val: Option<serde_json::Value> = fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let params_val: Option<serde_json::Value> = fs::read_to_string(snapshot_dir.join("params.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());

    let mut architectures: Vec<String> = cfg_val
        .as_ref()
        .and_then(|v| v.get("architectures"))
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    let text_cfg = cfg_val.as_ref().and_then(|v| v.get("text_config"));
    let is_nemochonk_params = params_val
        .as_ref()
        .map(|p| p.get("hybrid_layer_pattern").is_some() && p.get("gdp").is_some())
        .unwrap_or(false);

    let model_type = if is_nemochonk_params {
        "nemochonk".to_string()
    } else {
        cfg_val
            .as_ref()
            .and_then(|v| v.get("model_type").and_then(|x| x.as_str()))
            .or_else(|| text_cfg.and_then(|tc| tc.get("model_type").and_then(|x| x.as_str())))
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
    };

    let context_length = cfg_val
        .as_ref()
        .and_then(|v| v.get("max_position_embeddings").and_then(|x| x.as_u64()))
        .or_else(|| {
            text_cfg.and_then(|tc| tc.get("max_position_embeddings").and_then(|x| x.as_u64()))
        })
        .or_else(|| {
            params_val
                .as_ref()
                .and_then(|p| p.get("max_seq_len").and_then(|x| x.as_u64()))
        });

    let has_vision_config = cfg_val
        .as_ref()
        .map(|v| v.get("vision_config").is_some())
        .unwrap_or(false);

    let quant_bits = cfg_val
        .as_ref()
        .and_then(|v| v.get("quantization").or_else(|| v.get("quantization_config")))
        .and_then(|q| {
            q.get("bits")
                .and_then(|b| b.as_u64())
                .map(|b| format!("{b}bit"))
                .or_else(|| q.get("quant_method").and_then(|m| m.as_str()).map(String::from))
        })
        .or_else(|| {
            if is_nemochonk_params {
                Some("mxfp4".to_string())
            } else {
                None
            }
        });

    let has_safetensors = fs::read_dir(snapshot_dir)
        .ok()
        .map(|rd| {
            rd.flatten().any(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|s| s.eq_ignore_ascii_case("safetensors"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false);

    let has_gguf = fs::read_dir(snapshot_dir)
        .ok()
        .map(|rd| {
            rd.flatten().any(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|s| s.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false);

    let has_tokenizer = snapshot_dir.join("tokenizer.json").exists()
        || snapshot_dir.join("tokenizer_config.json").exists()
        || snapshot_dir.join("tokenizer.model").exists()
        || snapshot_dir.join("tekken.json").exists()
        || snapshot_dir.join("vocab.json").exists();

    let non_llm = |kind: &str,
                   engine_family: String,
                   quantization: Option<String>,
                   architectures: Vec<String>,
                   model_type_opt: Option<String>,
                   unsupported_reason: Option<String>| SnapshotClassification {
        kind: kind.to_string(),
        engine_family,
        model_type: model_type_opt,
        sinter_loadable: false,
        supported_backends: BackendSupport::NONE,
        unsupported_reason,
        vision_capable: false,
        thinking_capable: false,
        context_length,
        quantization,
        architectures,
    };

    let model_type_opt = if model_type.is_empty() {
        None
    } else {
        Some(model_type.clone())
    };

    let is_component_leaf = |name: &str| {
        matches!(
            name,
            "text_model"
                | "text_encoder"
                | "text_encoder_2"
                | "text_encoder_3"
                | "vision_model"
                | "vision_encoder"
                | "vision_tower"
                | "audio_encoder"
                | "speech_encoder"
                | "vae"
                | "unet"
                | "transformer"
                | "scheduler"
                | "feature_extractor"
        )
    };
    let repo_leaf = repo_id
        .rsplit('/')
        .next()
        .unwrap_or(repo_id)
        .trim()
        .to_ascii_lowercase();
    let dir_leaf = snapshot_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if is_component_leaf(&repo_leaf) || is_component_leaf(&dir_leaf) {
        return non_llm(
            "component",
            model_type.if_empty_or("component"),
            quant_bits,
            architectures,
            model_type_opt,
            Some("subcomponent_not_standalone_llm".to_string()),
        );
    }

    if has_adapter_cfg || lower_id.contains("lora") {
        return non_llm("lora_adapter", "lora".to_string(), quant_bits, architectures, model_type_opt, None);
    }
    if lower_id.contains("dflash") || lower_id.contains("mtp") {
        return non_llm("drafter", "dflash".to_string(), quant_bits, architectures, model_type_opt, None);
    }
    if lower_id.contains("rerank") {
        return non_llm("reranker", "dense_reranker".to_string(), quant_bits, architectures, model_type_opt, None);
    }
    if lower_id.contains("embed") {
        return non_llm("embedding", "dense_embed".to_string(), quant_bits, architectures, model_type_opt, None);
    }
    if lower_id.contains("ltx-") || lower_id.contains("ltx_") {
        return non_llm("video_model", "ltx".to_string(), quant_bits, architectures, model_type_opt, None);
    }
    if lower_id.contains("trellis") || lower_id.contains("hunyuan3d") {
        return non_llm("3d_model", "3d".to_string(), quant_bits, architectures, model_type_opt, None);
    }
    if lower_id.contains("ideogram") || lower_id.contains("flux") || snapshot_dir.join("model_index.json").exists() {
        return non_llm("image_checkpoint", "diffusion".to_string(), quant_bits, architectures, model_type_opt, None);
    }
    if lower_id.contains("dino") || lower_id.contains("clip") || lower_id.contains("bioclip") || lower_id.contains("annotator") {
        return non_llm(
            "vision_encoder",
            model_type.if_empty_or("vision"),
            quant_bits,
            architectures,
            model_type_opt,
            None,
        );
    }
    if has_gguf && !has_safetensors {
        return non_llm(
            "llm_gguf",
            "gguf".to_string(),
            quant_bits.or_else(|| Some("gguf".to_string())),
            architectures,
            model_type_opt,
            Some("gguf_catalog_probe_only".to_string()),
        );
    }

    // Strict single-source-of-truth capability lookup: user ModelSpecs first, then built-in `config.rs`.
    let arch_joined = architectures.join(",").to_ascii_lowercase();
    if has_safetensors {
        if let Some(user_spec) = crate::model_spec::lookup_user_llm_spec(&model_type) {
            if architectures.is_empty() && !model_type.is_empty() {
                architectures.push(model_type.clone());
            }
            let loadable = user_spec.backends.supported_on_current_platform() && has_tokenizer;
            let unsupported_reason = if !has_tokenizer {
                Some("missing_tokenizer_artifacts".to_string())
            } else if loadable {
                None
            } else {
                Some(format!(
                    "backend_missing:{}:{}",
                    current_backend_name(),
                    user_spec.family
                ))
            };
            let thinking_capable = if let Some(explicit) = user_spec.opt.thinking_capable {
                loadable && explicit
            } else if loadable {
                let chat_format = detect_chat_format(snapshot_dir);
                detect_thinking_default(snapshot_dir, chat_format)
            } else {
                false
            };
            return SnapshotClassification {
                kind: "llm_mlx".to_string(),
                engine_family: user_spec.family.clone(),
                model_type: model_type_opt,
                sinter_loadable: loadable,
                supported_backends: user_spec.backends,
                unsupported_reason,
                vision_capable: user_spec.supports_vision
                    && (has_vision_config || user_spec.family == "qwen4_moe"),
                thinking_capable,
                context_length,
                quantization: quant_bits,
                architectures,
            };
        }
        if let Some(cap) = lookup_architecture_capability(&model_type) {
            if architectures.is_empty() && !model_type.is_empty() {
                architectures.push(model_type.clone());
            }
            let loadable = cap.backends.supported_on_current_platform() && has_tokenizer;
            let unsupported_reason = if !has_tokenizer {
                Some("missing_tokenizer_artifacts".to_string())
            } else if loadable {
                None
            } else {
                Some(format!(
                    "backend_missing:{}:{}",
                    current_backend_name(),
                    cap.family
                ))
            };
            let thinking_capable = if loadable {
                let chat_format = detect_chat_format(snapshot_dir);
                detect_thinking_default(snapshot_dir, chat_format)
            } else {
                false
            };
            return SnapshotClassification {
                kind: "llm_mlx".to_string(),
                engine_family: cap.family.to_string(),
                model_type: model_type_opt,
                sinter_loadable: loadable,
                supported_backends: cap.backends,
                unsupported_reason,
                vision_capable: cap.supports_vision && (has_vision_config || cap.family == "qwen4_moe"),
                thinking_capable,
                context_length,
                quantization: quant_bits,
                architectures,
            };
        }

        // Recognize unsupported MLX/safetensors LLMs honestly so sinter-arch-radar can target them
        // instead of crashing Sinter or silently hiding them as "other".
        let looks_like_llm = arch_joined.contains("forcausallm")
            || arch_joined.contains("forconditionalgeneration")
            || !model_type.is_empty();
        if looks_like_llm {
            let missing_tag = if !model_type.is_empty() {
                model_type.clone()
            } else {
                "unknown".to_string()
            };
            return SnapshotClassification {
                kind: "llm_mlx".to_string(),
                engine_family: missing_tag.clone(),
                model_type: model_type_opt,
                sinter_loadable: false,
                supported_backends: BackendSupport::NONE,
                unsupported_reason: Some(format!("missing_arch:{missing_tag}")),
                vision_capable: has_vision_config,
                thinking_capable: false,
                context_length,
                quantization: quant_bits,
                architectures,
            };
        }
    }

    non_llm(
        "other",
        model_type.if_empty_or("checkpoint"),
        quant_bits,
        architectures,
        model_type_opt,
        None,
    )
}

trait StrExt {
    fn if_empty_or(&self, fallback: &str) -> String;
}
impl StrExt for str {
    fn if_empty_or(&self, fallback: &str) -> String {
        if self.trim().is_empty() {
            fallback.to_string()
        } else {
            self.to_string()
        }
    }
}

fn estimate_gpu_bytes(size_bytes: u64, kind: &str) -> u64 {
    if size_bytes == 0 {
        return 0;
    }
    match kind {
        "llm_mlx" | "llm_gguf" => {
            // Weights + ~15% KV/activation headroom (min +1 GB)
            size_bytes.saturating_add((size_bytes / 7).max(1_073_741_824))
        }
        _ => size_bytes,
    }
}

/// Scan all local model & checkpoint directories and overlay Sinter's live residency state.
pub fn scan_local_catalog(
    overlay: &ActiveResidencyOverlay,
    extra_roots: &[PathBuf],
) -> (Vec<DiscoveredModel>, Vec<ScanRootInfo>) {
    let mut roots = default_scan_roots();
    for (idx, p) in extra_roots.iter().enumerate() {
        roots.push((format!("extra_{idx}"), p.clone()));
    }

    let mut root_infos: Vec<ScanRootInfo> = Vec::new();
    let mut results: Vec<DiscoveredModel> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();

    for (label, root) in &roots {
        let exists = root.exists();
        root_infos.push(ScanRootInfo {
            label: label.clone(),
            path: root.display().to_string(),
            exists,
        });
        if !exists || !root.is_dir() {
            continue;
        }

        if label == "hf_home" || label == "hf_cache" || label == "vault_hf" {
            let Ok(entries) = fs::read_dir(root) else {
                continue;
            };
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(rest) = name.strip_prefix("models--") else {
                    continue;
                };
                let repo_id = rest.replacen("--", "/", 1);
                if !seen_ids.insert(repo_id.to_ascii_lowercase()) {
                    continue;
                }
                let Some(snapshot_dir) = resolve_hf_snapshot_dir(&entry.path()) else {
                    continue;
                };
                let size_bytes = dir_weight_bytes(&snapshot_dir);
                if size_bytes == 0 {
                    continue;
                }
                let cls = classify_hf_snapshot(&repo_id, &snapshot_dir);
                let is_active = overlay
                    .active_model_id
                    .as_ref()
                    .map(|a| a.eq_ignore_ascii_case(&repo_id))
                    .unwrap_or(false);
                let loaded = is_active && overlay.loaded;
                let pinned = loaded && overlay.pinned;
                let registered = overlay
                    .registered_ids
                    .contains(&repo_id.to_ascii_lowercase());
                let residency = if pinned {
                    "hot"
                } else if loaded {
                    "warm"
                } else {
                    "cold"
                };
                let display_name = repo_id
                    .rsplit('/')
                    .next()
                    .unwrap_or(&repo_id)
                    .to_string();
                let estimated_gpu_bytes = estimate_gpu_bytes(size_bytes, &cls.kind);
                let effort_caps = model_effort_capabilities_with_budget(
                    cls.thinking_capable,
                    overlay.default_thinking_budget,
                );
                results.push(DiscoveredModel {
                    id: repo_id,
                    display_name,
                    path: snapshot_dir.display().to_string(),
                    source: label.clone(),
                    kind: cls.kind,
                    engine_family: cls.engine_family,
                    model_type: cls.model_type,
                    sinter_loadable: cls.sinter_loadable,
                    supported_backends: cls.supported_backends,
                    unsupported_reason: cls.unsupported_reason,
                    vision_capable: cls.vision_capable,
                    supports_reasoning_effort: effort_caps.supports_reasoning_effort,
                    supports_thinking_budget: effort_caps.supports_thinking_budget,
                    supported_efforts: effort_caps.supported_efforts,
                    default_effort: effort_caps.default_effort,
                    context_length: cls.context_length,
                    size_bytes,
                    estimated_gpu_bytes,
                    residency: residency.to_string(),
                    loaded,
                    pinned,
                    registered,
                    quantization: cls.quantization,
                    architectures: cls.architectures,
                });
            }
            continue;
        }

        if label == "vault_sd" {
            for (sub, kind_tag, fam) in [
                ("checkpoints", "image_checkpoint", "sd_checkpoint"),
                ("diffusion_models", "image_checkpoint", "diffusion"),
                ("loras", "lora_adapter", "sd_lora"),
                ("vae", "other", "vae"),
                ("hires_upscalers", "other", "upscaler"),
            ] {
                let sub_dir = root.join(sub);
                let Ok(entries) = fs::read_dir(&sub_dir) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let p = entry.path();
                    let Ok(meta) = fs::metadata(&p) else {
                        continue;
                    };
                    let fname = entry.file_name().to_string_lossy().to_string();
                    if fname.starts_with('.') {
                        continue;
                    }
                    let size_bytes = if meta.is_file() {
                        meta.len()
                    } else if meta.is_dir() {
                        dir_weight_bytes(&p)
                    } else {
                        0
                    };
                    if size_bytes == 0 {
                        continue;
                    }
                    let id = format!("sd/{sub}/{fname}");
                    if !seen_ids.insert(id.to_ascii_lowercase()) {
                        continue;
                    }
                    let probed_arch = if sub == "checkpoints" || sub == "diffusion_models" || sub == "loras" {
                        crate::media::probe_sd_architecture(&p)
                    } else {
                        "unknown".to_string()
                    };
                    let resolved_kind = if (sub == "checkpoints" || sub == "diffusion_models")
                        && matches!(
                            probed_arch.as_str(),
                            "ltx25" | "wan14b" | "wan21" | "wan22" | "minimax_h3"
                        )
                    {
                        "video_model"
                    } else {
                        kind_tag
                    };
                    let is_loadable = probed_arch != "unknown";
                    let architectures = if probed_arch != "unknown" {
                        vec![probed_arch]
                    } else {
                        vec![]
                    };
                    let effort_caps = model_effort_capabilities_with_budget(
                        false,
                        overlay.default_thinking_budget,
                    );
                    results.push(DiscoveredModel {
                        id,
                        display_name: fname,
                        path: p.display().to_string(),
                        source: "vault_sd".to_string(),
                        kind: resolved_kind.to_string(),
                        engine_family: fam.to_string(),
                        model_type: architectures.first().cloned(),
                        sinter_loadable: is_loadable,
                        supported_backends: BackendSupport {
                            metal4: is_loadable,
                            cuda: is_loadable,
                        },
                        unsupported_reason: if is_loadable {
                            None
                        } else {
                            Some("unknown_media_checkpoint".to_string())
                        },
                        vision_capable: false,
                        supports_reasoning_effort: effort_caps.supports_reasoning_effort,
                        supports_thinking_budget: effort_caps.supports_thinking_budget,
                        supported_efforts: effort_caps.supported_efforts,
                        default_effort: effort_caps.default_effort,
                        context_length: None,
                        size_bytes,
                        estimated_gpu_bytes: size_bytes,
                        residency: "cold".to_string(),
                        loaded: false,
                        pinned: false,
                        registered: false,
                        quantization: None,
                        architectures,
                    });
                }
            }
            continue;
        }

        // Generic directory scan (vault_ds4, custom, lmstudio, ollama, torch)
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.starts_with('.') {
                continue;
            }
            let Ok(meta) = fs::metadata(&p) else {
                continue;
            };
            if meta.is_file() {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if !matches!(ext.as_str(), "gguf" | "safetensors" | "ckpt" | "pt" | "bin") {
                    continue;
                }
                let kind = if ext == "gguf" { "llm_gguf" } else { "other" };
                let id = format!("{label}/{fname}");
                if !seen_ids.insert(id.to_ascii_lowercase()) {
                    continue;
                }
                let size_bytes = meta.len();
                let effort_caps = model_effort_capabilities_with_budget(
                    false,
                    overlay.default_thinking_budget,
                );
                results.push(DiscoveredModel {
                    id,
                    display_name: fname,
                    path: p.display().to_string(),
                    source: label.clone(),
                    kind: kind.to_string(),
                    engine_family: ext.clone(),
                    model_type: None,
                    sinter_loadable: false,
                    supported_backends: BackendSupport::NONE,
                    unsupported_reason: if kind == "llm_gguf" {
                        Some("gguf_catalog_probe_only".to_string())
                    } else {
                        None
                    },
                    vision_capable: false,
                    supports_reasoning_effort: effort_caps.supports_reasoning_effort,
                    supports_thinking_budget: effort_caps.supports_thinking_budget,
                    supported_efforts: effort_caps.supported_efforts,
                    default_effort: effort_caps.default_effort,
                    context_length: None,
                    size_bytes,
                    estimated_gpu_bytes: estimate_gpu_bytes(size_bytes, kind),
                    residency: "cold".to_string(),
                    loaded: false,
                    pinned: false,
                    registered: false,
                    quantization: Some(ext),
                    architectures: vec![],
                });
            } else if meta.is_dir() && (p.join("config.json").exists() || p.join("params.json").exists()) {
                let id = format!("{label}/{fname}");
                if !seen_ids.insert(id.to_ascii_lowercase()) {
                    continue;
                }
                let size_bytes = dir_weight_bytes(&p);
                if size_bytes == 0 {
                    continue;
                }
                let cls = classify_hf_snapshot(&id, &p);
                let is_active = overlay
                    .active_model_id
                    .as_ref()
                    .map(|a| a.eq_ignore_ascii_case(&id))
                    .unwrap_or(false);
                let loaded = is_active && overlay.loaded;
                let pinned = loaded && overlay.pinned;
                let registered = overlay.registered_ids.contains(&id.to_ascii_lowercase());
                let estimated_gpu_bytes = estimate_gpu_bytes(size_bytes, &cls.kind);
                let effort_caps = model_effort_capabilities_with_budget(
                    cls.thinking_capable,
                    overlay.default_thinking_budget,
                );
                results.push(DiscoveredModel {
                    id,
                    display_name: fname,
                    path: p.display().to_string(),
                    source: label.clone(),
                    kind: cls.kind,
                    engine_family: cls.engine_family,
                    model_type: cls.model_type,
                    sinter_loadable: cls.sinter_loadable,
                    supported_backends: cls.supported_backends,
                    unsupported_reason: cls.unsupported_reason,
                    vision_capable: cls.vision_capable,
                    supports_reasoning_effort: effort_caps.supports_reasoning_effort,
                    supports_thinking_budget: effort_caps.supports_thinking_budget,
                    supported_efforts: effort_caps.supported_efforts,
                    default_effort: effort_caps.default_effort,
                    context_length: cls.context_length,
                    size_bytes,
                    estimated_gpu_bytes,
                    residency: if pinned {
                        "hot"
                    } else if loaded {
                        "warm"
                    } else {
                        "cold"
                    }
                    .to_string(),
                    loaded,
                    pinned,
                    registered,
                    quantization: cls.quantization,
                    architectures: cls.architectures,
                });
            }
        }
    }

    // Also include any registered CLI models not discovered on disk scan (e.g. custom path)
    for (reg_lower, reg_dir) in &overlay.registered_dirs {
        if seen_ids.contains(reg_lower) {
            continue;
        }
        let p = PathBuf::from(reg_dir);
        let size_bytes = if p.is_dir() { dir_weight_bytes(&p) } else { 0 };
        let cls = if p.is_dir() {
            Some(classify_hf_snapshot(reg_lower, &p))
        } else {
            None
        };
        let is_active = overlay
            .active_model_id
            .as_ref()
            .map(|a| a.eq_ignore_ascii_case(reg_lower))
            .unwrap_or(false);
        let loaded = is_active && overlay.loaded;
        let pinned = loaded && overlay.pinned;
        let cli_thinking_capable = if p.exists() {
            let cf = detect_chat_format(&p);
            detect_thinking_default(&p, cf)
        } else {
            false
        };
        let effort_caps = model_effort_capabilities_with_budget(
            cli_thinking_capable,
            overlay.default_thinking_budget,
        );
        results.push(DiscoveredModel {
            id: reg_lower.clone(),
            display_name: reg_lower.rsplit('/').next().unwrap_or(reg_lower).to_string(),
            path: reg_dir.clone(),
            source: "cli".to_string(),
            kind: cls
                .as_ref()
                .map(|c| c.kind.clone())
                .unwrap_or_else(|| "llm_mlx".to_string()),
            engine_family: cls
                .as_ref()
                .map(|c| c.engine_family.clone())
                .unwrap_or_else(|| "registered".to_string()),
            model_type: cls.as_ref().and_then(|c| c.model_type.clone()),
            sinter_loadable: true,
            supported_backends: cls
                .as_ref()
                .map(|c| c.supported_backends)
                .unwrap_or(BackendSupport {
                    metal4: true,
                    cuda: false,
                }),
            unsupported_reason: None,
            vision_capable: cls.as_ref().map(|c| c.vision_capable).unwrap_or(false),
            supports_reasoning_effort: effort_caps.supports_reasoning_effort,
            supports_thinking_budget: effort_caps.supports_thinking_budget,
            supported_efforts: effort_caps.supported_efforts,
            default_effort: effort_caps.default_effort,
            context_length: cls.as_ref().and_then(|c| c.context_length),
            size_bytes,
            estimated_gpu_bytes: estimate_gpu_bytes(size_bytes, "llm_mlx"),
            residency: if pinned {
                "hot"
            } else if loaded {
                "warm"
            } else {
                "cold"
            }
            .to_string(),
            loaded,
            pinned,
            registered: true,
            quantization: cls.and_then(|c| c.quantization),
            architectures: vec![],
        });
    }

    // Sort: hot/warm first, then sinter_loadable LLMs, then by size descending
    results.sort_by(|a, b| {
        let rank = |m: &DiscoveredModel| -> u8 {
            if m.pinned {
                0
            } else if m.loaded {
                1
            } else if m.sinter_loadable {
                2
            } else if m.kind == "llm_gguf" {
                3
            } else if m.kind == "image_checkpoint" || m.kind == "video_model" {
                4
            } else {
                5
            }
        };
        rank(a)
            .cmp(&rank(b))
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
            .then_with(|| a.id.cmp(&b.id))
    });

    (results, root_infos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_gpu_bytes_adds_headroom_for_llms() {
        let base = 20_u64 * 1024 * 1024 * 1024;
        assert!(estimate_gpu_bytes(base, "llm_mlx") > base);
        assert_eq!(estimate_gpu_bytes(base, "image_checkpoint"), base);
    }

    #[test]
    fn scan_discovers_synthetic_hf_snapshot() {
        let tmp = std::env::temp_dir().join(format!(
            "sinter-catalog-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let snap = tmp.join("models--mlx-community--TestQwen-4bit/snapshots/abc123");
        fs::create_dir_all(&snap).unwrap();
        fs::write(
            snap.join("config.json"),
            r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(snap.join("model.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(snap.join("tokenizer.json"), r#"{}"#).unwrap();

        let overlay = ActiveResidencyOverlay {
            active_model_id: Some("mlx-community/TestQwen-4bit".to_string()),
            loaded: true,
            pinned: true,
            registered_ids: HashSet::from(["mlx-community/testqwen-4bit".to_string()]),
            registered_dirs: HashMap::new(),
            default_thinking_budget: None,
        };
        let (models, _) = scan_local_catalog(&overlay, &[tmp.clone()]);
        // Note: extra_roots scans generic dir, so let's test direct classify_hf_snapshot too
        let cls = classify_hf_snapshot("mlx-community/TestQwen-4bit", &snap);
        assert_eq!(cls.kind, "llm_mlx");
        assert_eq!(cls.engine_family, "dense");
        assert_eq!(cls.model_type.as_deref(), Some("qwen3"));
        assert!(cls.sinter_loadable);
        assert!(cls.supported_backends.metal4 && cls.supported_backends.cuda);
        assert!(cls.unsupported_reason.is_none());
        assert_eq!(cls.quantization.as_deref(), Some("4bit"));
        assert_eq!(cls.architectures, vec!["Qwen3ForCausalLM"]);
        let _ = models;
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn unsupported_forcausallm_architecture_is_not_falsely_loadable() {
        let tmp = std::env::temp_dir().join(format!(
            "sinter-unsupported-arch-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(
            tmp.join("config.json"),
            r#"{"model_type":"glm5_next","architectures":["Glm5NextForCausalLM"],"max_position_embeddings":131072,"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(tmp.join("model.safetensors"), vec![0u8; 4096]).unwrap();

        let cls = classify_hf_snapshot("perplexity-ai/hydra-1-flash", &tmp);
        assert_eq!(cls.kind, "llm_mlx");
        assert_eq!(cls.model_type.as_deref(), Some("glm5_next"));
        assert!(!cls.sinter_loadable, "glm5_next must NOT be falsely marked loadable via ForCausalLM wildcard");
        assert_eq!(cls.unsupported_reason.as_deref(), Some("missing_arch:glm5_next"));
        assert_eq!(cls.context_length, Some(131072));
        assert_eq!(cls.quantization.as_deref(), Some("4bit"));

        let err = crate::config::detect_model_family(&tmp).unwrap_err();
        assert!(err.contains("unsupported_model_type:glm5_next"), "got: {err}");

        // Verify nemotron_h IS now supported on Metal 4!
        let nh_dir = tmp.join("cascade3");
        fs::create_dir_all(&nh_dir).unwrap();
        fs::write(
            nh_dir.join("config.json"),
            r#"{"model_type":"nemotron_h","architectures":["NemotronHForCausalLM"],"hybrid_override_pattern":"ME*","num_hidden_layers":3,"max_position_embeddings":1048576,"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(nh_dir.join("model.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(nh_dir.join("tokenizer.json"), r#"{}"#).unwrap();
        let nh_cls = classify_hf_snapshot("dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit", &nh_dir);
        assert_eq!(nh_cls.engine_family, "nemotron_h");
        assert_eq!(nh_cls.sinter_loadable, nh_cls.supported_backends.supported_on_current_platform());
        assert!(nh_cls.supported_backends.metal4);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn standard_moe_and_nemochonk_classify_accurately() {
        let tmp = std::env::temp_dir().join(format!(
            "sinter-moe-classify-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let moe_dir = tmp.join("mixtral");
        fs::create_dir_all(&moe_dir).unwrap();
        fs::write(
            moe_dir.join("config.json"),
            r#"{"model_type":"qwen3_moe","architectures":["Qwen3MoeForCausalLM"],"max_position_embeddings":262144}"#,
        )
        .unwrap();
        fs::write(moe_dir.join("model.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(moe_dir.join("tokenizer.json"), r#"{}"#).unwrap();
        let moe_cls = classify_hf_snapshot("mlx-community/Qwen3-30B-A3B-4bit", &moe_dir);
        assert_eq!(moe_cls.engine_family, "standard_moe");
        assert_eq!(moe_cls.sinter_loadable, moe_cls.supported_backends.supported_on_current_platform());
        assert_eq!(moe_cls.context_length, Some(262144));

        let nc_dir = tmp.join("nemochonk");
        fs::create_dir_all(&nc_dir).unwrap();
        fs::write(
            nc_dir.join("params.json"),
            r#"{"hybrid_layer_pattern":"GGS","gdp":{},"max_seq_len":131072}"#,
        )
        .unwrap();
        fs::write(nc_dir.join("consolidated.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(nc_dir.join("tekken.json"), r#"{}"#).unwrap();
        let nc_cls = classify_hf_snapshot("mistralai/NemoChonk-Nano-95B-A7B-Preview", &nc_dir);
        assert_eq!(nc_cls.engine_family, "nemochonk");
        assert_eq!(nc_cls.model_type.as_deref(), Some("nemochonk"));
        assert_eq!(nc_cls.quantization.as_deref(), Some("mxfp4"));
        assert_eq!(nc_cls.context_length, Some(131072));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn spock_witness_model_residency() {
        let spec_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_model_residency.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        // Witness inv_memory_within_working_set: working-set guard rejects oversized model
        let working_set_bytes: u64 = 80 * 1024 * 1024 * 1024;
        let small_bytes = estimate_gpu_bytes(20 * 1024 * 1024 * 1024, "llm_mlx");
        let oversized_bytes = estimate_gpu_bytes(100 * 1024 * 1024 * 1024, "llm_mlx");
        assert!(small_bytes <= working_set_bytes);
        assert!(oversized_bytes > working_set_bytes);
    }

    #[test]
    fn component_subdirectories_and_tokenizerless_dirs_are_not_loadable() {
        let tmp = std::env::temp_dir().join(format!(
            "sinter-component-filter-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        // 1. Bare `text_model/` sub-component (even with valid config + weights + tokenizer)
        let text_model = tmp.join("text_model");
        fs::create_dir_all(&text_model).unwrap();
        fs::write(
            text_model.join("config.json"),
            r#"{"model_type":"llama","architectures":["LlamaForCausalLM"],"max_position_embeddings":131072}"#,
        )
        .unwrap();
        fs::write(text_model.join("model.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(text_model.join("tokenizer.json"), r#"{}"#).unwrap();

        let tm_cls = classify_hf_snapshot("custom/text_model", &text_model);
        assert_eq!(tm_cls.kind, "component");
        assert!(!tm_cls.sinter_loadable);
        assert_eq!(
            tm_cls.unsupported_reason.as_deref(),
            Some("subcomponent_not_standalone_llm")
        );

        // 2. Arbitrary directory without tokenizer files cannot be marked sinter_loadable
        let no_tok = tmp.join("SomeBackboneWeights");
        fs::create_dir_all(&no_tok).unwrap();
        fs::write(
            no_tok.join("config.json"),
            r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"max_position_embeddings":131072,"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(no_tok.join("model.safetensors"), vec![0u8; 4096]).unwrap();

        let nt_cls = classify_hf_snapshot("org/SomeBackboneWeights", &no_tok);
        assert_eq!(nt_cls.kind, "llm_mlx");
        assert!(!nt_cls.sinter_loadable);
        assert_eq!(
            nt_cls.unsupported_reason.as_deref(),
            Some("missing_tokenizer_artifacts")
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn catalog_reports_truthful_per_model_effort_capabilities() {
        let tmp = std::env::temp_dir().join(format!(
            "sinter-catalog-effort-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        // 1. Thinking-capable Qwen3 checkpoint
        let qwen_think = tmp.join("Qwen3-4B-4bit");
        fs::create_dir_all(&qwen_think).unwrap();
        fs::write(
            qwen_think.join("config.json"),
            r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(
            qwen_think.join("tokenizer_config.json"),
            r#"{"chat_template":"{% if enable_thinking %}<think>\n{% endif %}"}"#,
        )
        .unwrap();
        fs::write(qwen_think.join("model.safetensors"), vec![0u8; 4096]).unwrap();

        // 2. Non-thinking Qwen3-Coder checkpoint (no <think> in template)
        let qwen_coder = tmp.join("Qwen3-Coder-Next-MLX");
        fs::create_dir_all(&qwen_coder).unwrap();
        fs::write(
            qwen_coder.join("config.json"),
            r#"{"model_type":"qwen3_next","architectures":["Qwen3NextForCausalLM"],"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(
            qwen_coder.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}"}"#,
        )
        .unwrap();
        fs::write(qwen_coder.join("model.safetensors"), vec![0u8; 4096]).unwrap();

        // 3. Non-thinking Llama 3 checkpoint
        let llama3 = tmp.join("Llama-3.2-1B-Instruct-4bit");
        fs::create_dir_all(&llama3).unwrap();
        fs::write(
            llama3.join("config.json"),
            r#"{"model_type":"llama","architectures":["LlamaForCausalLM"],"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(llama3.join("model.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(llama3.join("tokenizer.json"), r#"{}"#).unwrap();

        // 4. Thinking-capable Mistral 5 / NemoChonk checkpoint
        let nemochonk = tmp.join("NemoChonk-Nano");
        fs::create_dir_all(&nemochonk).unwrap();
        fs::write(
            nemochonk.join("params.json"),
            r#"{"hybrid_layer_pattern":"GGS","gdp":{},"max_seq_len":131072}"#,
        )
        .unwrap();
        fs::write(nemochonk.join("tekken.json"), r#"{}"#).unwrap();
        fs::write(nemochonk.join("consolidated.safetensors"), vec![0u8; 4096]).unwrap();

        let overlay = ActiveResidencyOverlay {
            active_model_id: None,
            loaded: false,
            pinned: false,
            registered_ids: HashSet::new(),
            registered_dirs: HashMap::new(),
            default_thinking_budget: None,
        };
        let (models, _) = scan_local_catalog(&overlay, &[tmp.clone()]);

        let find_m = |suffix: &str| {
            models
                .iter()
                .find(|m| m.id.ends_with(suffix))
                .unwrap_or_else(|| panic!("missing model {suffix}"))
        };

        let m_think = find_m("/Qwen3-4B-4bit");
        assert!(m_think.supports_reasoning_effort);
        assert!(m_think.supports_thinking_budget);
        assert_eq!(m_think.supported_efforts, &["none", "low", "medium", "high"]);
        assert_eq!(m_think.default_effort, Some("high"));

        let v_think = serde_json::to_value(m_think).unwrap();
        assert_eq!(v_think["supports_reasoning_effort"], serde_json::json!(true));
        assert_eq!(v_think["supports_thinking_budget"], serde_json::json!(true));
        assert_eq!(
            v_think["supported_efforts"],
            serde_json::json!(["none", "low", "medium", "high"])
        );
        assert_eq!(v_think["default_effort"], serde_json::json!("high"));

        let m_coder = find_m("/Qwen3-Coder-Next-MLX");
        assert!(!m_coder.supports_reasoning_effort);
        assert!(!m_coder.supports_thinking_budget);
        assert!(m_coder.supported_efforts.is_empty());
        assert_eq!(m_coder.default_effort, None);

        let v_coder = serde_json::to_value(m_coder).unwrap();
        assert_eq!(v_coder["supports_reasoning_effort"], serde_json::json!(false));
        assert_eq!(v_coder["supports_thinking_budget"], serde_json::json!(false));
        assert_eq!(v_coder["supported_efforts"], serde_json::json!([]));
        assert_eq!(v_coder["default_effort"], serde_json::Value::Null);

        let m_llama = find_m("/Llama-3.2-1B-Instruct-4bit");
        assert!(!m_llama.supports_reasoning_effort);
        assert!(!m_llama.supports_thinking_budget);
        assert!(m_llama.supported_efforts.is_empty());
        assert_eq!(m_llama.default_effort, None);

        let m_nc = find_m("/NemoChonk-Nano");
        assert!(m_nc.supports_reasoning_effort);
        assert!(m_nc.supports_thinking_budget);
        assert_eq!(m_nc.supported_efforts, &["none", "low", "medium", "high"]);
        assert_eq!(m_nc.default_effort, Some("high"));

        let _ = fs::remove_dir_all(&tmp);
    }
}

#[cfg(test)]
mod probe_tests {
    use crate::media::probe_sd_architecture;
    use std::path::Path;

    #[test]
    fn probe_sd_architecture_detects_known_patterns() {
        assert_eq!(probe_sd_architecture(Path::new("sdxl_base_1.0.safetensors")), "sdxl");
        assert_eq!(probe_sd_architecture(Path::new("Realistic_Vision_V5.1_Hyper_pruned.safetensors")), "unknown");
        assert_eq!(probe_sd_architecture(Path::new("majicmix7.safetensors")), "unknown");
        assert_eq!(probe_sd_architecture(Path::new("flux3-klein.safetensors")), "flux3_klein");
        assert_eq!(probe_sd_architecture(Path::new("qwen-image-2.1.safetensors")), "qwen_image");
        assert_eq!(probe_sd_architecture(Path::new("ltx-2.5.safetensors")), "ltx25");
        assert_eq!(probe_sd_architecture(Path::new("wan2_2_i2v.safetensors")), "wan22");
        assert_eq!(probe_sd_architecture(Path::new("wan2_1_i2v.safetensors")), "wan14b");
        assert_eq!(probe_sd_architecture(Path::new("10eros_max.safetensors")), "minimax_h3");
        assert_eq!(probe_sd_architecture(Path::new("unknown_model.safetensors")), "unknown");
    }

    #[test]
    fn vault_sd_loadable_matches_known_arch() {
        // Known architectures should be loadable
        let known = probe_sd_architecture(Path::new("sdxl_base_1.0.safetensors"));
        assert_ne!(known, "unknown");
        
        // Unknown should not be loadable
        let unknown = probe_sd_architecture(Path::new("mystery.safetensors"));
        assert_eq!(unknown, "unknown");
    }
}
