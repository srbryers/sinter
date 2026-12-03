use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::Value;

/// Return the Hugging Face Hub cache directory (`$HF_HOME/hub` or `$HOME/.cache/huggingface/hub`).
pub fn hf_hub_dir() -> Option<PathBuf> {
    std::env::var_os("HF_HOME")
        .map(|h| PathBuf::from(h).join("hub"))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })
}

fn dir_has_weights(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    if dir.join("model.safetensors").is_file() || dir.join("model.safetensors.index.json").is_file() {
        return true;
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            if entry
                .path()
                .extension()
                .and_then(|e| e.to_str())
                == Some("safetensors")
            {
                return true;
            }
        }
    }
    false
}

/// Locate a complete local Hugging Face snapshot containing both `config.json` and `.safetensors` weights.
pub fn find_cached_snapshot(repo_id: &str) -> Option<PathBuf> {
    let hub_dir = hf_hub_dir()?;
    let repo_dir = hub_dir.join(format!("models--{}", repo_id.replace('/', "--")));
    let snapshots_dir = repo_dir.join("snapshots");

    if let Ok(rev) = std::fs::read_to_string(repo_dir.join("refs/main")) {
        let cand = snapshots_dir.join(rev.trim());
        if dir_has_weights(&cand) {
            return Some(cand);
        }
    }

    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    if let Ok(rd) = std::fs::read_dir(&snapshots_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() && dir_has_weights(&p) {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                if best.as_ref().map(|(t, _)| mtime > *t).unwrap_or(true) {
                    best = Some((mtime, p));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Returns true when `spec` looks like a Hugging Face repo ID (`org/repo`) rather than a filesystem path.
pub fn looks_like_repo_id(spec: &str) -> bool {
    if spec.starts_with('/') || spec.starts_with('.') || spec.starts_with('~') {
        return false;
    }
    if Path::new(spec).exists() {
        return false;
    }
    let parts: Vec<&str> = spec.split('/').collect();
    parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty()
}

fn should_download_file(name: &str) -> bool {
    if name.contains('/') {
        return false;
    }
    name.ends_with(".safetensors")
        || name == "model.safetensors.index.json"
        || name == "config.json"
        || name == "tokenizer.json"
        || name == "tokenizer_config.json"
        || name == "generation_config.json"
        || name == "chat_template.jinja"
        || name == "special_tokens_map.json"
        || name == "vocab.json"
        || name == "merges.txt"
}

fn try_cli_download(cli: &str, repo_id: &str) -> bool {
    let status = Command::new(cli)
        .args(["download", repo_id])
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status();
    matches!(status, Ok(s) if s.success())
}

/// Download a Hugging Face repo into the standard HF Hub cache (`$HF_HOME/hub` or `~/.cache/huggingface/hub`).
/// Uses `hf` / `huggingface-cli` when installed, or falls back to macOS built-in `curl` with resumable transfers.
pub fn ensure_hf_repo(repo_id: &str) -> Result<PathBuf, String> {
    if let Some(cached) = find_cached_snapshot(repo_id) {
        return Ok(cached);
    }

    eprintln!("[sinter] Downloading `{repo_id}` from Hugging Face ...");

    // 1. Prefer native `hf` / `huggingface-cli` if available (fast Xet/LFS + shared cache)
    for cli in ["hf", "huggingface-cli"] {
        if Command::new(cli)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
        {
            if try_cli_download(cli, repo_id) {
                if let Some(p) = find_cached_snapshot(repo_id) {
                    return Ok(p);
                }
            }
        }
    }

    // 2. Zero-dependency fallback via macOS `/usr/bin/curl` + Hugging Face Hub REST API
    let hub_dir = hf_hub_dir().ok_or("Could not determine $HOME or $HF_HOME for model cache")?;
    let api_url = format!("https://huggingface.co/api/models/{repo_id}?revision=main");
    let mut meta_cmd = Command::new("curl");
    meta_cmd.args(["-fsSL", &api_url]);
    if let Ok(tok) = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN")) {
        if !tok.is_empty() {
            meta_cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
        }
    }
    let meta_out = meta_cmd
        .output()
        .map_err(|e| format!("Failed to run curl for {api_url}: {e}"))?;
    if !meta_out.status.success() {
        return Err(format!(
            "Hugging Face API request failed for `{repo_id}` (status {}). Check repo name or set HF_TOKEN.",
            meta_out.status
        ));
    }

    let meta: Value = serde_json::from_slice(&meta_out.stdout)
        .map_err(|e| format!("Invalid Hugging Face API JSON for `{repo_id}`: {e}"))?;
    let sha = meta["sha"]
        .as_str()
        .ok_or_else(|| format!("Hugging Face metadata missing `sha` for `{repo_id}`"))?;
    let siblings = meta["siblings"]
        .as_array()
        .ok_or_else(|| format!("Hugging Face metadata missing `siblings` for `{repo_id}`"))?;

    let files: Vec<String> = siblings
        .iter()
        .filter_map(|s| s["rfilename"].as_str())
        .filter(|name| should_download_file(name))
        .map(|s| s.to_string())
        .collect();
    if files.is_empty() {
        return Err(format!("No downloadable model files found in `{repo_id}`"));
    }

    let repo_dir = hub_dir.join(format!("models--{}", repo_id.replace('/', "--")));
    let snap_dir = repo_dir.join("snapshots").join(sha);
    let refs_dir = repo_dir.join("refs");
    std::fs::create_dir_all(&snap_dir)
        .map_err(|e| format!("Failed creating {}: {e}", snap_dir.display()))?;
    std::fs::create_dir_all(&refs_dir)
        .map_err(|e| format!("Failed creating {}: {e}", refs_dir.display()))?;

    let hf_tok = std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .filter(|s| !s.is_empty());

    let total = files.len();
    for (idx, fname) in files.iter().enumerate() {
        let dst = snap_dir.join(fname);
        let url = format!("https://huggingface.co/{repo_id}/resolve/{sha}/{fname}");
        eprintln!("[sinter] ({}/{}) Downloading {fname} ...", idx + 1, total);
        let mut cmd = Command::new("curl");
        cmd.args(["-fL", "-C", "-", "--progress-bar", "-o"]);
        cmd.arg(&dst);
        if let Some(ref tok) = hf_tok {
            cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
        }
        cmd.arg(&url);
        let st = cmd
            .status()
            .map_err(|e| format!("Failed to run curl for {fname}: {e}"))?;
        if !st.success() {
            return Err(format!("Download failed for {url} (exit {st})"));
        }
    }

    std::fs::write(refs_dir.join("main"), sha)
        .map_err(|e| format!("Failed writing refs/main: {e}"))?;

    if !dir_has_weights(&snap_dir) {
        return Err(format!(
            "Downloaded `{repo_id}` to {} but no .safetensors weights were found",
            snap_dir.display()
        ));
    }
    eprintln!("[sinter] Ready in cache: {}", snap_dir.display());
    Ok(snap_dir)
}

/// Resolve a model argument that may be a local directory OR a Hugging Face repo ID (`org/repo`),
/// downloading automatically if a repo ID is not yet cached.
pub fn resolve_or_download_model(spec: &str) -> Result<PathBuf, String> {
    let as_path = PathBuf::from(spec);
    if as_path.is_dir() {
        return Ok(as_path);
    }
    if looks_like_repo_id(spec) {
        return ensure_hf_repo(spec);
    }
    Err(format!(
        "Model path `{spec}` does not exist and is not a Hugging Face repo ID (`org/repo`)."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_id_detection() {
        assert!(looks_like_repo_id("mlx-community/Qwen3.6-35B-A3B-4bit"));
        assert!(looks_like_repo_id("lmstudio-community/Qwen3-Coder-Next-MLX-4bit"));
        assert!(!looks_like_repo_id("/Users/example/models/qwen"));
        assert!(!looks_like_repo_id("./local-model"));
        assert!(!looks_like_repo_id("~/models/qwen"));
        assert!(!looks_like_repo_id("single-segment"));
        assert!(!looks_like_repo_id("a/b/c"));
    }
}
