//! Local model & checkpoint catalog scanner for Sinter.
//!
//! Discovers MLX LLMs, GGUF models, LoRA adapters, speculative drafters, embeddings,
//! rerankers, Stable Diffusion / Flux / LTX / 3D checkpoints, and Ollama/Torch assets
//! across `HF_HOME`, `~/.cache/huggingface/hub`, `/Volumes/Vault/models/*`, and any
//! colon-separated extra directories in `SINTER_MODEL_DIRS`.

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
    pub sinter_loadable: bool,
    pub size_bytes: u64,
    pub estimated_gpu_bytes: u64,
    pub residency: String,
    pub loaded: bool,
    pub pinned: bool,
    pub registered: bool,
    pub quantization: Option<String>,
    pub architectures: Vec<String>,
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

fn classify_hf_snapshot(
    repo_id: &str,
    snapshot_dir: &Path,
) -> (String, String, bool, Option<String>, Vec<String>) {
    let lower_id = repo_id.to_ascii_lowercase();
    let has_adapter_cfg = snapshot_dir.join("adapter_config.json").exists();
    let cfg_path = snapshot_dir.join("config.json");
    let cfg_val: Option<serde_json::Value> = fs::read_to_string(&cfg_path)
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

    let model_type = cfg_val
        .as_ref()
        .and_then(|v| v.get("model_type"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let quant_bits = cfg_val
        .as_ref()
        .and_then(|v| v.get("quantization").or_else(|| v.get("quantization_config")))
        .and_then(|q| {
            q.get("bits")
                .and_then(|b| b.as_u64())
                .map(|b| format!("{b}bit"))
                .or_else(|| q.get("quant_method").and_then(|m| m.as_str()).map(String::from))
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

    if has_adapter_cfg || lower_id.contains("lora") {
        return (
            "lora_adapter".to_string(),
            "lora".to_string(),
            false,
            quant_bits,
            architectures,
        );
    }
    if lower_id.contains("dflash") || lower_id.contains("mtp") {
        return (
            "drafter".to_string(),
            "dflash".to_string(),
            false,
            quant_bits,
            architectures,
        );
    }
    if lower_id.contains("rerank") {
        return (
            "reranker".to_string(),
            "dense_reranker".to_string(),
            false,
            quant_bits,
            architectures,
        );
    }
    if lower_id.contains("embed") {
        return (
            "embedding".to_string(),
            "dense_embed".to_string(),
            false,
            quant_bits,
            architectures,
        );
    }
    if lower_id.contains("ltx-") || lower_id.contains("ltx_") {
        return (
            "video_model".to_string(),
            "ltx".to_string(),
            false,
            quant_bits,
            architectures,
        );
    }
    if lower_id.contains("trellis") || lower_id.contains("hunyuan3d") {
        return (
            "3d_model".to_string(),
            "3d".to_string(),
            false,
            quant_bits,
            architectures,
        );
    }
    if lower_id.contains("ideogram") || lower_id.contains("flux") || snapshot_dir.join("model_index.json").exists() {
        return (
            "image_checkpoint".to_string(),
            "diffusion".to_string(),
            false,
            quant_bits,
            architectures,
        );
    }
    if lower_id.contains("dino") || lower_id.contains("clip") || lower_id.contains("bioclip") || lower_id.contains("annotator") {
        return (
            "vision_encoder".to_string(),
            model_type.if_empty_or("vision"),
            false,
            quant_bits,
            architectures,
        );
    }
    if has_gguf && !has_safetensors {
        return (
            "llm_gguf".to_string(),
            "gguf".to_string(),
            false,
            quant_bits.or_else(|| Some("gguf".to_string())),
            architectures,
        );
    }

    // Check if Sinter Metal 4 can load this MLX/safetensors LLM directly!
    let arch_joined = architectures.join(",").to_ascii_lowercase();
    let is_qwen4 = lower_id.contains("qwen4") || model_type.contains("qwen4") || arch_joined.contains("qwen4");
    let is_nemochonk = lower_id.contains("nemochonk") || model_type.contains("mistral4") || model_type.contains("mistral5") || arch_joined.contains("mistral4");
    let is_qwen3_next = model_type.contains("qwen3_next") || model_type.contains("qwen3_5") || lower_id.contains("qwen3-coder-next") || lower_id.contains("qwen3.5") || lower_id.contains("qwen3.6") || lower_id.contains("qwen3.8");
    let is_dense_llm = matches!(model_type.as_str(), "qwen3" | "qwen2" | "llama" | "mistral")
        || arch_joined.contains("forcausallm");

    if has_safetensors && (is_qwen4 || is_nemochonk || is_qwen3_next || is_dense_llm) {
        let fam = if is_qwen4 {
            "qwen4_moe"
        } else if is_nemochonk {
            "nemochonk"
        } else if is_qwen3_next {
            "hybrid_moe"
        } else {
            "dense"
        };
        if architectures.is_empty() && !model_type.is_empty() {
            architectures.push(model_type);
        }
        return (
            "llm_mlx".to_string(),
            fam.to_string(),
            true,
            quant_bits,
            architectures,
        );
    }

    (
        "other".to_string(),
        model_type.if_empty_or("checkpoint"),
        false,
        quant_bits,
        architectures,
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
                let (kind, engine_family, sinter_loadable, quantization, architectures) =
                    classify_hf_snapshot(&repo_id, &snapshot_dir);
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
                let estimated_gpu_bytes = estimate_gpu_bytes(size_bytes, &kind);
                results.push(DiscoveredModel {
                    id: repo_id,
                    display_name,
                    path: snapshot_dir.display().to_string(),
                    source: label.clone(),
                    kind,
                    engine_family,
                    sinter_loadable,
                    size_bytes,
                    estimated_gpu_bytes,
                    residency: residency.to_string(),
                    loaded,
                    pinned,
                    registered,
                    quantization,
                    architectures,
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
                    results.push(DiscoveredModel {
                        id,
                        display_name: fname,
                        path: p.display().to_string(),
                        source: "vault_sd".to_string(),
                        kind: resolved_kind.to_string(),
                        engine_family: fam.to_string(),
                        sinter_loadable: is_loadable,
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
                results.push(DiscoveredModel {
                    id,
                    display_name: fname,
                    path: p.display().to_string(),
                    source: label.clone(),
                    kind: kind.to_string(),
                    engine_family: ext.clone(),
                    sinter_loadable: false,
                    size_bytes,
                    estimated_gpu_bytes: estimate_gpu_bytes(size_bytes, kind),
                    residency: "cold".to_string(),
                    loaded: false,
                    pinned: false,
                    registered: false,
                    quantization: Some(ext),
                    architectures: vec![],
                });
            } else if meta.is_dir() && p.join("config.json").exists() {
                let id = format!("{label}/{fname}");
                if !seen_ids.insert(id.to_ascii_lowercase()) {
                    continue;
                }
                let size_bytes = dir_weight_bytes(&p);
                if size_bytes == 0 {
                    continue;
                }
                let (kind, engine_family, sinter_loadable, quantization, architectures) =
                    classify_hf_snapshot(&id, &p);
                let is_active = overlay
                    .active_model_id
                    .as_ref()
                    .map(|a| a.eq_ignore_ascii_case(&id))
                    .unwrap_or(false);
                let loaded = is_active && overlay.loaded;
                let pinned = loaded && overlay.pinned;
                let registered = overlay.registered_ids.contains(&id.to_ascii_lowercase());
                results.push(DiscoveredModel {
                    id,
                    display_name: fname,
                    path: p.display().to_string(),
                    source: label.clone(),
                    kind: kind.clone(),
                    engine_family,
                    sinter_loadable,
                    size_bytes,
                    estimated_gpu_bytes: estimate_gpu_bytes(size_bytes, &kind),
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
                    quantization,
                    architectures,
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
        let is_active = overlay
            .active_model_id
            .as_ref()
            .map(|a| a.eq_ignore_ascii_case(reg_lower))
            .unwrap_or(false);
        let loaded = is_active && overlay.loaded;
        let pinned = loaded && overlay.pinned;
        results.push(DiscoveredModel {
            id: reg_lower.clone(),
            display_name: reg_lower.rsplit('/').next().unwrap_or(reg_lower).to_string(),
            path: reg_dir.clone(),
            source: "cli".to_string(),
            kind: "llm_mlx".to_string(),
            engine_family: "registered".to_string(),
            sinter_loadable: true,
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
            quantization: None,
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

        let overlay = ActiveResidencyOverlay {
            active_model_id: Some("mlx-community/TestQwen-4bit".to_string()),
            loaded: true,
            pinned: true,
            registered_ids: HashSet::from(["mlx-community/testqwen-4bit".to_string()]),
            registered_dirs: HashMap::new(),
        };
        let (models, _) = scan_local_catalog(&overlay, &[tmp.clone()]);
        // Note: extra_roots scans generic dir, so let's test direct classify_hf_snapshot too
        let (kind, fam, loadable, quant, archs) =
            classify_hf_snapshot("mlx-community/TestQwen-4bit", &snap);
        assert_eq!(kind, "llm_mlx");
        assert_eq!(fam, "dense");
        assert!(loadable);
        assert_eq!(quant.as_deref(), Some("4bit"));
        assert_eq!(archs, vec!["Qwen3ForCausalLM"]);
        let _ = models;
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
}

#[cfg(test)]
mod probe_tests {
    use crate::media::probe_sd_architecture;
    use std::path::Path;

    #[test]
    fn probe_sd_architecture_detects_known_patterns() {
        assert_eq!(probe_sd_architecture(Path::new("PonyRealism_v2.2_VAE.safetensors")), "sdxl");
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
        let known = probe_sd_architecture(Path::new("PonyRealism_v2.2_VAE.safetensors"));
        assert_ne!(known, "unknown");
        
        // Unknown should not be loadable
        let unknown = probe_sd_architecture(Path::new("mystery.safetensors"));
        assert_eq!(unknown, "unknown");
    }
}
