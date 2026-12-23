use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{json, Value};

/// Default Hugging Face repository containing the official Qwen4-35B-A3B MTP draft weights (`mtp.*`).
pub const DEFAULT_QWEN4_MTP_REPO: &str = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp";

/// Return the Hugging Face Hub cache directory (`$HF_HOME/hub` or `$HOME/.cache/huggingface/hub`).
pub fn hf_hub_dir() -> Option<PathBuf> {
    std::env::var_os("HF_HOME")
        .map(|h| PathBuf::from(h).join("hub"))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })
}

fn dir_has_weights(dir: &Path) -> bool {
    if !dir.join("config.json").is_file()
        && !dir.join("params.json").is_file()
        && !dir.join("adapter_config.json").is_file()
    {
        return false;
    }
    if dir.join("model.safetensors").is_file()
        || dir.join("model.safetensors.index.json").is_file()
        || dir.join("consolidated.safetensors.index.json").is_file()
    {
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
        || name == "consolidated.safetensors.index.json"
        || name == "config.json"
        || name == "params.json"
        || name == "adapter_config.json"
        || name == "tokenizer.json"
        || name == "tekken.json"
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

/// Compute the sibling temporary `.part` path for an atomic download destination.
fn atomic_part_path(dst: &Path) -> Result<PathBuf, String> {
    let fname = dst
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("Invalid download destination path `{}`", dst.display()))?;
    let mut part = dst.to_path_buf();
    part.set_file_name(format!("{fname}.part"));
    Ok(part)
}

/// Remove a temporary `.part` file if present, logging any unexpected removal error.
fn cleanup_part_file(part: &Path) {
    if part.exists() {
        if let Err(e) = std::fs::remove_file(part) {
            eprintln!(
                "[sinter] Warning: failed removing temporary download file {}: {e}",
                part.display()
            );
        }
    }
}

/// Atomically download a file into `dst` by writing to a sibling `<dst>.part`, verifying the
/// fetcher succeeds AND produces a non-empty file, and atomically renaming `<dst>.part` -> `dst`.
/// On any failure (fetcher error, non-empty check failure, or rename failure), `<dst>.part` is
/// removed and `dst` is never created or corrupted.
fn download_file_atomic<F>(dst: &Path, fetch_to_part: F) -> Result<(), String>
where
    F: FnOnce(&Path) -> Result<(), String>,
{
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
    }
    let part = atomic_part_path(dst)?;
    if let Err(err) = fetch_to_part(&part) {
        cleanup_part_file(&part);
        return Err(err);
    }
    let meta = match std::fs::metadata(&part) {
        Ok(m) => m,
        Err(e) => {
            cleanup_part_file(&part);
            return Err(format!(
                "Downloaded temp file {} is missing after transfer: {e}",
                part.display()
            ));
        }
    };
    if meta.len() == 0 {
        cleanup_part_file(&part);
        return Err(format!(
            "Downloaded file for {} was empty (0 bytes); refusing to finalize",
            dst.display()
        ));
    }
    if let Err(e) = std::fs::rename(&part, dst) {
        cleanup_part_file(&part);
        return Err(format!(
            "Failed atomically finalizing {} -> {}: {e}",
            part.display(),
            dst.display()
        ));
    }
    Ok(())
}

fn download_file_atomic_with_curl(
    url: &str,
    dst: &Path,
    hf_tok: Option<&str>,
) -> Result<(), String> {
    download_file_atomic(dst, |part| {
        let mut cmd = Command::new("curl");
        cmd.args(["-fSL", "--progress-bar", "-o"]).arg(part);
        if let Some(tok) = hf_tok {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                cmd.args(["-H", &format!("Authorization: Bearer {trimmed}")]);
            }
        }
        cmd.arg(url);
        let st = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|e| format!("Failed to run curl for {url}: {e}"))?;
        if !st.success() {
            return Err(format!("Download failed for {url} (exit {st})"));
        }
        Ok(())
    })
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
        if dst.is_file() && std::fs::metadata(&dst).map(|m| m.len() > 0).unwrap_or(false) {
            continue;
        }
        let url = format!("https://huggingface.co/{repo_id}/resolve/{sha}/{fname}");
        eprintln!("[sinter] ({}/{}) Downloading {fname} ...", idx + 1, total);
        download_file_atomic_with_curl(&url, &dst, hf_tok.as_deref())?;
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

/// Download a single GGUF file from a Hugging Face repo (`org/repo:filename.gguf`) into `$HF_HOME/hub`.
pub fn ensure_hf_gguf(repo_id: &str, filename: &str) -> Result<PathBuf, String> {
    let hub_dir = hf_hub_dir().ok_or("Could not determine HF cache directory ($HOME / $HF_HOME)")?;
    let snap_dir = hub_dir
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots")
        .join("gguf");
    std::fs::create_dir_all(&snap_dir)
        .map_err(|e| format!("Failed creating {}: {e}", snap_dir.display()))?;
    let safe_name = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("Invalid GGUF filename `{filename}`"))?;
    let dst = snap_dir.join(safe_name);
    if dst.is_file() && std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0) > 1024 {
        return Ok(dst);
    }
    let url = format!("https://huggingface.co/{repo_id}/resolve/main/{filename}");
    eprintln!("[sinter] Downloading GGUF {repo_id}:{filename} -> {} ...", dst.display());
    let hf_tok = std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .filter(|s| !s.trim().is_empty());
    download_file_atomic_with_curl(&url, &dst, hf_tok.as_deref())?;
    Ok(dst)
}

/// Resolve a model argument that may be a local directory, a local `.gguf` file,
/// a Hugging Face GGUF spec (`org/repo:file.gguf`), OR a Hugging Face repo ID (`org/repo`),
/// downloading automatically if not yet cached.
pub fn resolve_or_download_model(spec: &str) -> Result<PathBuf, String> {
    let as_path = PathBuf::from(spec);
    if as_path.is_dir() || crate::gguf::is_gguf_file(&as_path) {
        return Ok(as_path);
    }
    if let Some((repo, file)) = spec.split_once(':') {
        if looks_like_repo_id(repo) && file.to_ascii_lowercase().ends_with(".gguf") {
            return ensure_hf_gguf(repo, file);
        }
    }
    if looks_like_repo_id(spec) {
        return ensure_hf_repo(spec);
    }
    Err(format!(
        "Model path `{spec}` does not exist and is not a Hugging Face repo ID (`org/repo` or `org/repo:file.gguf`)."
    ))
}

// ============================================================================
// Pure-Rust Qwen4 MTP HTTP Range Extractor (484 MB instead of 22 GB!)
// ============================================================================

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        // NaN or Inf
        let nan_bit = if (bits & 0x007F_FFFF) != 0 { 1u32 } else { 0u32 };
        return ((bits >> 16) | nan_bit) as u16;
    }
    // Round-to-nearest-even
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | (0xFF << 23) | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[derive(Clone)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn read_floats_from_tensor(t: &RawTensor) -> Result<Vec<f32>, String> {
    match t.dtype.as_str() {
        "BF16" => Ok(t
            .data
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        "F16" => Ok(t
            .data
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        "F32" => Ok(t
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        other => Err(format!("Unsupported float dtype `{other}`")),
    }
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

/// Affine-dequantize an MLX quantized tensor `(U32 weight, BF16/F16 scales, BF16/F16 biases)` to `f32`.
fn affine_dequantize(
    w_t: &RawTensor,
    s_t: &RawTensor,
    b_t: &RawTensor,
    bits: usize,
    group_size: usize,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    if w_t.dtype != "U32" {
        return Err(format!("Expected U32 quantized weight, got {}", w_t.dtype));
    }
    if bits != 4 && bits != 8 {
        return Err(format!("Unsupported affine bit-width {bits}"));
    }
    let scales = read_floats_from_tensor(s_t)?;
    let biases = read_floats_from_tensor(b_t)?;
    let w_cols = *w_t.shape.last().ok_or("Empty weight shape")?;
    let s_cols = *s_t.shape.last().ok_or("Empty scales shape")?;
    let n_per_word = 32 / bits;
    let k = w_cols * n_per_word;
    if s_cols * group_size != k {
        return Err(format!(
            "Quant geometry mismatch: w_cols={w_cols} bits={bits} -> K={k}, but s_cols={s_cols} gs={group_size}"
        ));
    }
    let rows: usize = w_t.shape[..w_t.shape.len() - 1].iter().product::<usize>().max(1);
    let words_per_group = group_size / n_per_word;
    let mask = (1u32 << bits) - 1;

    let mut out = vec![0.0f32; rows * k];
    for r in 0..rows {
        let row_w_byte = r * w_cols * 4;
        let row_s_off = r * s_cols;
        let row_out = r * k;
        for g in 0..s_cols {
            let sc = scales[row_s_off + g];
            let bi = biases[row_s_off + g];
            let g_out = row_out + g * group_size;
            let g_w_byte = row_w_byte + g * words_per_group * 4;
            for wi in 0..words_per_group {
                let off = g_w_byte + wi * 4;
                let word = u32::from_le_bytes([
                    w_t.data[off],
                    w_t.data[off + 1],
                    w_t.data[off + 2],
                    w_t.data[off + 3],
                ]);
                let base = g_out + wi * n_per_word;
                for slot in 0..n_per_word {
                    let q = ((word >> (slot * bits)) & mask) as f32;
                    out[base + slot] = q.mul_add(sc, bi);
                }
            }
        }
    }
    let mut out_shape = w_t.shape.clone();
    let last = out_shape
        .last_mut()
        .ok_or_else(|| "Empty weight tensor shape in affine_dequantize".to_string())?;
    *last = k;
    Ok((out_shape, out))
}

/// Affine-quantize an `f32` matrix (`shape = [..., K]`, `K % 64 == 0`) to MLX uniform `4-bit, group_size=64`.
fn affine_quantize_q4_g64(shape: &[usize], vals: &[f32]) -> Result<(RawTensor, RawTensor, RawTensor), String> {
    let k = *shape.last().ok_or("Empty shape")?;
    if k % 64 != 0 {
        return Err(format!("K={k} is not a multiple of 64"));
    }
    let rows: usize = shape[..shape.len() - 1].iter().product::<usize>().max(1);
    let groups = k / 64;
    let w_cols = k / 8;

    let mut w_bytes = Vec::with_capacity(rows * w_cols * 4);
    let mut s_bytes = Vec::with_capacity(rows * groups * 2);
    let mut b_bytes = Vec::with_capacity(rows * groups * 2);

    for r in 0..rows {
        let row = &vals[r * k..(r + 1) * k];
        for g in 0..groups {
            let grp = &row[g * 64..(g + 1) * 64];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &x in grp {
                if x < mn {
                    mn = x;
                }
                if x > mx {
                    mx = x;
                }
            }
            let scale_f = if mx > mn { (mx - mn) / 15.0 } else { 0.0 };
            // Store BF16 scale & bias, then quantize using the exact BF16 values that metal will read!
            let sc_bf = f32_to_bf16(scale_f);
            let bi_bf = f32_to_bf16(mn);
            let sc = bf16_to_f32(sc_bf);
            let bi = bf16_to_f32(bi_bf);
            s_bytes.extend_from_slice(&sc_bf.to_le_bytes());
            b_bytes.extend_from_slice(&bi_bf.to_le_bytes());

            let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for wi in 0..8 {
                let mut word = 0u32;
                for slot in 0..8 {
                    let x = grp[wi * 8 + slot];
                    let q = if inv_sc > 0.0 {
                        ((x - bi) * inv_sc).round().clamp(0.0, 15.0) as u32
                    } else {
                        0u32
                    };
                    word |= q << (slot * 4);
                }
                w_bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
    }

    let mut w_shape = shape.to_vec();
    let w_last = w_shape
        .last_mut()
        .ok_or_else(|| "Empty shape in affine_quantize_q4_g64".to_string())?;
    *w_last = w_cols;
    let mut s_shape = shape.to_vec();
    let s_last = s_shape
        .last_mut()
        .ok_or_else(|| "Empty shape in affine_quantize_q4_g64".to_string())?;
    *s_last = groups;

    Ok((
        RawTensor { dtype: "U32".to_string(), shape: w_shape, data: w_bytes },
        RawTensor { dtype: "BF16".to_string(), shape: s_shape.clone(), data: s_bytes },
        RawTensor { dtype: "BF16".to_string(), shape: s_shape, data: b_bytes },
    ))
}

fn qwen4_mtp_k_for_prefix(prefix: &str, w_cols: usize, s_cols: usize) -> usize {
    match prefix {
        "mtp.fc_embedding"
        | "mtp.fc_hidden"
        | "mtp.layers.0.self_attn.q_proj"
        | "mtp.layers.0.self_attn.k_proj"
        | "mtp.layers.0.self_attn.v_proj"
        | "mtp.layers.0.self_attn.indexer.index_qk_proj"
        | "mtp.layers.0.mlp.shared_expert.gate_proj"
        | "mtp.layers.0.mlp.shared_expert.up_proj"
        | "mtp.layers.0.mlp.shared_expert_gate"
        | "mtp.layers.0.mlp.switch_mlp.gate_proj"
        | "mtp.layers.0.mlp.switch_mlp.up_proj" => 2048,
        "mtp.hyper_connection_mixer.input_mix_weight_down"
        | "mtp.layers.0.attn_hyper_connection.input_mix_weight_down"
        | "mtp.layers.0.attn_hyper_connection.block_inject_weight"
        | "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down"
        | "mtp.layers.0.mlp_hyper_connection.block_inject_weight" => 8192,
        "mtp.hyper_connection_mixer.input_mix_weight_up"
        | "mtp.layers.0.attn_hyper_connection.input_mix_weight_up"
        | "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up" => 256,
        "mtp.layers.0.self_attn.o_proj" => 4096,
        "mtp.layers.0.mlp.shared_expert.down_proj"
        | "mtp.layers.0.mlp.switch_mlp.down_proj" => 512,
        _ => {
            // Fallback: assume group_size=64 if consistent
            if w_cols == s_cols * 8 || w_cols == s_cols * 16 {
                s_cols * 64
            } else {
                w_cols * 8
            }
        }
    }
}

fn curl_fetch_bytes(url: &str, range: Option<(u64, u64)>, hf_tok: Option<&str>) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new("curl");
    cmd.args(["-fsSL"]);
    if let Some((start, end_incl)) = range {
        cmd.args(["-H", &format!("Range: bytes={start}-{end_incl}")]);
    }
    if let Some(tok) = hf_tok {
        cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
    }
    cmd.arg(url);
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to run curl for {url}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("curl failed for {url} ({}): {}", out.status, stderr.trim()));
    }
    Ok(out.stdout)
}

fn write_safetensors_atomic(path: &Path, tensors: &BTreeMap<String, RawTensor>) -> Result<(), String> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, t) in tensors {
        let end = offset + t.data.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header))
        .map_err(|e| format!("serialize safetensors header: {e}"))?;

    let tmp_path = path.with_extension("safetensors.tmp");
    let mut f = std::fs::File::create(&tmp_path)
        .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .map_err(|e| format!("write header len: {e}"))?;
    f.write_all(&header_bytes)
        .map_err(|e| format!("write header: {e}"))?;
    for t in tensors.values() {
        f.write_all(&t.data)
            .map_err(|e| format!("write tensor data: {e}"))?;
    }
    f.sync_all().map_err(|e| format!("fsync {}: {e}", tmp_path.display()))?;
    drop(f);
    std::fs::rename(&tmp_path, path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), path.display()))?;
    Ok(())
}

fn qwen4_mtp_cache_dir(repo_id: &str) -> Option<PathBuf> {
    let hub = hf_hub_dir()?;
    Some(hub.join("sinter-cache").join(format!("qwen4-mtp--{}", repo_id.replace('/', "--"))))
}

/// Return the cached extracted Qwen4 4-bit MTP directory for `repo_id` if already prepared.
pub fn find_cached_qwen4_mtp(repo_id: &str) -> Option<PathBuf> {
    let dir = qwen4_mtp_cache_dir(repo_id)?;
    if dir.join("model.safetensors").is_file() {
        Some(dir)
    } else {
        None
    }
}

/// Extract and cache ONLY the ~484 MB Qwen4 MTP draft head (`mtp.*`) from a Hugging Face repo
/// (such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) via HTTP Range requests, folding GemmaRMSNorm
/// `1 + w`, merging `block_inject_weight`, and normalizing non-4-bit projections to uniform 4-bit `gs=64`.
/// Requires zero Python or MLX dependencies and skips downloading the ~20 GB base weights.
pub fn ensure_qwen4_mtp_repo(repo_id: &str) -> Result<PathBuf, String> {
    if let Some(cached) = find_cached_qwen4_mtp(repo_id) {
        return Ok(cached);
    }
    let out_dir = qwen4_mtp_cache_dir(repo_id)
        .ok_or("Could not determine $HOME or $HF_HOME for Qwen4 MTP cache")?;
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Failed creating {}: {e}", out_dir.display()))?;

    let hf_tok = std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .filter(|s| !s.is_empty());

    eprintln!("[sinter] Extracting Qwen4 MTP head (~484 MB) from `{repo_id}` via HTTP Range ...");
    let idx_url = format!("https://huggingface.co/{repo_id}/raw/main/model.safetensors.index.json");
    let idx_bytes = curl_fetch_bytes(&idx_url, None, hf_tok.as_deref())?;
    let idx_json: Value = serde_json::from_slice(&idx_bytes)
        .map_err(|e| format!("Invalid model.safetensors.index.json for `{repo_id}`: {e}"))?;
    let weight_map = idx_json["weight_map"]
        .as_object()
        .ok_or("model.safetensors.index.json missing weight_map")?;

    let mut shard_keys: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (k, v) in weight_map {
        if k.starts_with("mtp.") {
            if let Some(sh) = v.as_str() {
                shard_keys.entry(sh.to_string()).or_default().push(k.clone());
            }
        }
    }
    if shard_keys.is_empty() {
        return Err(format!("No `mtp.*` tensors found in `{repo_id}`"));
    }

    let mut raw_tensors: HashMap<String, RawTensor> = HashMap::new();

    for (sh, keys) in &shard_keys {
        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{sh}");
        let len_bytes = curl_fetch_bytes(&url, Some((0, 7)), hf_tok.as_deref())?;
        if len_bytes.len() != 8 {
            return Err(format!("Short safetensors header length read for {sh}"));
        }
        let hlen_arr: [u8; 8] = len_bytes
            .as_slice()
            .try_into()
            .map_err(|_| format!("Short safetensors header length read for {sh}"))?;
        let hlen = u64::from_le_bytes(hlen_arr);
        let hdr_bytes = curl_fetch_bytes(&url, Some((8, 8 + hlen - 1)), hf_tok.as_deref())?;
        let hdr: Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| format!("Invalid safetensors header JSON for {sh}: {e}"))?;

        let mut items: Vec<(u64, u64, String, String, Vec<usize>)> = Vec::with_capacity(keys.len());
        for k in keys {
            let meta = hdr
                .get(k)
                .ok_or_else(|| format!("Tensor `{k}` missing from header of {sh}"))?;
            let offs = meta["data_offsets"]
                .as_array()
                .ok_or_else(|| format!("Tensor `{k}` missing data_offsets"))?;
            let s = offs[0].as_u64().ok_or("bad offset start")?;
            let e = offs[1].as_u64().ok_or("bad offset end")?;
            let dtype = meta["dtype"].as_str().ok_or("bad dtype")?.to_string();
            let shape: Vec<usize> = meta["shape"]
                .as_array()
                .ok_or("bad shape")?
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect();
            items.push((s, e, k.clone(), dtype, shape));
        }
        items.sort_by_key(|it| it.0);

        // Coalesce ranges separated by <= 2 MB into contiguous HTTP Range fetches
        let mut groups: Vec<(u64, u64, Vec<(u64, u64, String, String, Vec<usize>)>)> = Vec::new();
        for it in items {
            if let Some(last) = groups.last_mut() {
                if it.0 <= last.1 + 2 * 1024 * 1024 {
                    if it.1 > last.1 {
                        last.1 = it.1;
                    }
                    last.2.push(it);
                    continue;
                }
            }
            let (s, e) = (it.0, it.1);
            groups.push((s, e, vec![it]));
        }

        let data_base = 8 + hlen;
        for (s0, e0, group_items) in groups {
            eprintln!(
                "[sinter]   Fetching {sh} ({:.1} MB, {} tensors) ...",
                (e0 - s0) as f64 / 1e6,
                group_items.len()
            );
            let buf = curl_fetch_bytes(&url, Some((data_base + s0, data_base + e0 - 1)), hf_tok.as_deref())?;
            if buf.len() as u64 != e0 - s0 {
                return Err(format!(
                    "Short HTTP Range read for {sh}: got {} bytes, expected {}",
                    buf.len(),
                    e0 - s0
                ));
            }
            for (s, e, k, dtype, shape) in group_items {
                let lo = (s - s0) as usize;
                let hi = (e - s0) as usize;
                raw_tensors.insert(k, RawTensor { dtype, shape, data: buf[lo..hi].to_vec() });
            }
        }
    }

    // 1. Fold `1 + w` into all 7 GemmaRMSNorm weights (unfolded in oQ4e-mtp!) -> BF16
    const FOLD_SUFFIXES: [&str; 7] = [
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "hc_norm.weight",
        "q_norm.weight",
        "k_norm.weight",
        "q_layernorm.weight",
        "k_layernorm.weight",
    ];
    let fold_keys: Vec<String> = raw_tensors
        .keys()
        .filter(|k| FOLD_SUFFIXES.iter().any(|suf| k.ends_with(suf)))
        .cloned()
        .collect();
    for k in fold_keys {
        let Some(t) = raw_tensors.get(&k) else {
            continue;
        };
        let mut vals = read_floats_from_tensor(t)?;
        for v in &mut vals {
            *v += 1.0;
        }
        let shape = t.shape.clone();
        raw_tensors.insert(
            k,
            RawTensor { dtype: "BF16".to_string(), shape, data: f32_to_bf16_bytes(&vals) },
        );
    }

    // 2. Merge block_inject_weight (4 rows) onto input_mix_weight_down (256 rows -> 260 rows)
    for hc_base in [
        "mtp.layers.0.attn_hyper_connection",
        "mtp.layers.0.mlp_hyper_connection",
    ] {
        let dn_p = format!("{hc_base}.input_mix_weight_down");
        let bi_p = format!("{hc_base}.block_inject_weight");
        if !raw_tensors.contains_key(&format!("{bi_p}.weight")) {
            continue;
        }
        let deq_prefix = |p: &str, map: &HashMap<String, RawTensor>| -> Result<(Vec<usize>, Vec<f32>), String> {
            let w = map.get(&format!("{p}.weight")).ok_or_else(|| format!("missing {p}.weight"))?;
            let s = map.get(&format!("{p}.scales")).ok_or_else(|| format!("missing {p}.scales"))?;
            let b = map.get(&format!("{p}.biases")).ok_or_else(|| format!("missing {p}.biases"))?;
            let w_cols = *w
                .shape
                .last()
                .ok_or_else(|| format!("empty shape for {p}.weight"))?;
            let s_cols = *s
                .shape
                .last()
                .ok_or_else(|| format!("empty shape for {p}.scales"))?;
            let k = qwen4_mtp_k_for_prefix(p, w_cols, s_cols);
            let bits = (w_cols * 32) / k;
            let gs = k / s_cols;
            affine_dequantize(w, s, b, bits, gs)
        };
        let (dn_shape, mut merged) = deq_prefix(&dn_p, &raw_tensors)?;
        let (bi_shape, bi_vals) = deq_prefix(&bi_p, &raw_tensors)?;
        merged.extend_from_slice(&bi_vals);
        let merged_shape = vec![dn_shape[0] + bi_shape[0], dn_shape[1]];
        let (qw, qs, qb) = affine_quantize_q4_g64(&merged_shape, &merged)?;
        raw_tensors.insert(format!("{dn_p}.weight"), qw);
        raw_tensors.insert(format!("{dn_p}.scales"), qs);
        raw_tensors.insert(format!("{dn_p}.biases"), qb);
        for suf in ["weight", "scales", "biases"] {
            raw_tensors.remove(&format!("{bi_p}.{suf}"));
        }
    }

    // 3. Re-quantize any remaining non-(bits=4, gs=64) quantized projections to uniform 4-bit gs=64
    let q_prefixes: Vec<String> = raw_tensors
        .keys()
        .filter_map(|k| k.strip_suffix(".scales").map(|s| s.to_string()))
        .collect();
    for p in q_prefixes {
        let w = raw_tensors.get(&format!("{p}.weight")).ok_or_else(|| format!("missing {p}.weight"))?;
        let s = raw_tensors.get(&format!("{p}.scales")).ok_or_else(|| format!("missing {p}.scales"))?;
        let w_cols = *w
            .shape
            .last()
            .ok_or_else(|| format!("empty shape for {p}.weight"))?;
        let s_cols = *s
            .shape
            .last()
            .ok_or_else(|| format!("empty shape for {p}.scales"))?;
        let k = qwen4_mtp_k_for_prefix(&p, w_cols, s_cols);
        let bits = (w_cols * 32) / k;
        let gs = k / s_cols;
        if bits == 4 && gs == 64 && s.dtype == "BF16" {
            continue;
        }
        let b = raw_tensors.get(&format!("{p}.biases")).ok_or_else(|| format!("missing {p}.biases"))?;
        let (shape, vals) = affine_dequantize(w, s, b, bits, gs)?;
        let (qw, qs, qb) = affine_quantize_q4_g64(&shape, &vals)?;
        raw_tensors.insert(format!("{p}.weight"), qw);
        raw_tensors.insert(format!("{p}.scales"), qs);
        raw_tensors.insert(format!("{p}.biases"), qb);
    }

    let ordered: BTreeMap<String, RawTensor> = raw_tensors.into_iter().collect();
    let out_file = out_dir.join("model.safetensors");
    write_safetensors_atomic(&out_file, &ordered)?;
    let size_mb = std::fs::metadata(&out_file).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
    eprintln!(
        "[sinter] Cached Qwen4 MTP head: {} ({:.1} MB, {} tensors)",
        out_file.display(),
        size_mb,
        ordered.len()
    );
    Ok(out_dir)
}

/// Resolve a Qwen4 `--mtp` spec that may be a local directory OR a Hugging Face repo ID (`org/repo`).
/// For repo IDs, extracts ONLY the ~484 MB MTP head via HTTP Range requests into the local cache.
pub fn resolve_or_download_qwen4_mtp(spec: &str) -> Result<PathBuf, String> {
    let as_path = PathBuf::from(spec);
    if as_path.is_dir() {
        return Ok(as_path);
    }
    if looks_like_repo_id(spec) {
        return ensure_qwen4_mtp_repo(spec);
    }
    Err(format!(
        "Qwen4 MTP path `{spec}` does not exist and is not a Hugging Face repo ID (`org/repo`)."
    ))
}

/// Download (or return cached) ~24 MB Qwen4 recurrent-depth loop adapter (`mlx/default_t{depth}` or `loop/`).
pub fn ensure_qwen4_loop_adapter_repo(repo_id: &str, depth: usize) -> Result<PathBuf, String> {
    let depth = depth.clamp(2, 3);
    let hub_dir = hf_hub_dir().ok_or("Could not determine HF Hub cache directory")?;
    let out_dir = hub_dir
        .join("sinter-cache")
        .join(format!("loop--{}--t{depth}", repo_id.replace('/', "--")));
    let json_dst = out_dir.join("loop_adapter_mlx.json");
    let sf_dst = out_dir.join("loop_adapter_mlx.safetensors");
    if json_dst.is_file() && sf_dst.is_file() {
        return Ok(out_dir);
    }
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("create loop cache dir {}: {e}", out_dir.display()))?;

    let token = std::env::var("HF_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty());

    let fetch = |remote_rel: &str, dst: &Path| -> Result<(), String> {
        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{remote_rel}");
        let tmp = dst.with_extension("tmp");
        let mut cmd = Command::new("curl");
        cmd.args(["-fsSL", "--retry", "3", "-o"]);
        cmd.arg(&tmp);
        if let Some(ref tok) = token {
            cmd.arg("-H");
            cmd.arg(format!("Authorization: Bearer {tok}"));
        }
        cmd.arg(&url);
        let status = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|e| format!("spawn curl for {url}: {e}"))?;
        if !status.success() {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("curl failed ({status}) for {url}"));
        }
        std::fs::rename(&tmp, dst)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), dst.display()))?;
        Ok(())
    };

    // Prefer full Open-Channel v4 `mlx/default_t{depth}/` bundle (includes *_tanh + delta_rms_match),
    // falling back to `sushi/default_t{depth}/` and root `loop/` if absent.
    let prefixes = [
        format!("mlx/default_t{depth}"),
        format!("sushi/default_t{depth}"),
        "loop".to_string(),
    ];
    let mut last_err = String::new();
    for pfx in &prefixes {
        eprintln!("[sinter] Downloading Qwen4 loop adapter `{repo_id}/{pfx}` (~24 MB) ...");
        match fetch(&format!("{pfx}/loop_adapter_mlx.json"), &json_dst)
            .and_then(|_| fetch(&format!("{pfx}/loop_adapter_mlx.safetensors"), &sf_dst))
        {
            Ok(()) => {
                let mb = std::fs::metadata(&sf_dst)
                    .map(|m| m.len() as f64 / 1e6)
                    .unwrap_or(0.0);
                eprintln!(
                    "[sinter] Cached Qwen4 loop adapter: {} ({:.1} MB)",
                    out_dir.display(),
                    mb
                );
                return Ok(out_dir);
            }
            Err(e) => {
                last_err = e;
            }
        }
    }
    Err(format!(
        "Could not download loop_adapter_mlx.{{json,safetensors}} from `{repo_id}`: {last_err}"
    ))
}

/// Resolve a `--loop-adapter` spec that may be a local directory, local safetensors file, or HF repo ID.
pub fn resolve_or_download_qwen4_loop_adapter(spec: &str, depth: usize) -> Result<PathBuf, String> {
    let as_path = PathBuf::from(spec);
    if as_path.is_file() {
        return as_path
            .parent()
            .map(|p| p.to_path_buf())
            .ok_or_else(|| format!("Invalid loop adapter file path `{spec}`"));
    }
    if as_path.is_dir() {
        if as_path.join("loop_adapter_mlx.safetensors").is_file() {
            return Ok(as_path);
        }
        for sub in [
            format!("mlx/default_t{depth}"),
            format!("sushi/default_t{depth}"),
            "loop".to_string(),
        ] {
            let cand = as_path.join(&sub);
            if cand.join("loop_adapter_mlx.safetensors").is_file() {
                return Ok(cand);
            }
        }
        return Err(format!(
            "Directory `{spec}` does not contain `loop_adapter_mlx.safetensors`."
        ));
    }
    if looks_like_repo_id(spec) {
        return ensure_qwen4_loop_adapter_repo(spec, depth);
    }
    Err(format!(
        "Loop adapter path `{spec}` does not exist and is not a Hugging Face repo ID (`org/repo`)."
    ))
}

const GITHUB_RELEASE_REPO: &str = "srbryers/sinter";

pub fn parse_semver_tuple(tag: &str) -> Option<(u64, u64, u64)> {
    let clean = tag.trim().trim_start_matches('v');
    let core = clean.split('-').next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    Some((major, minor, patch))
}

pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_semver_tuple(current), parse_semver_tuple(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => current.trim().trim_start_matches('v') != candidate.trim().trim_start_matches('v'),
    }
}

/// Extract the lowercase 64-hex SHA-256 digest for `filename` from a `SHA256SUMS` or `.sha256` file.
pub fn parse_sha256sums_for_file(text: &str, filename: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let hash = parts.next()?;
        let name = parts
            .next()?
            .trim_start_matches('*')
            .trim_start_matches("./");
        if name == filename && hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn fetch_latest_release_tag() -> Result<String, String> {
    let url = format!("https://api.github.com/repos/{GITHUB_RELEASE_REPO}/releases/latest");
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: sinter-updater",
            &url,
        ])
        .output()
        .map_err(|e| format!("failed to run curl for release metadata: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "GitHub release check failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let val: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("invalid GitHub release JSON: {e}"))?;
    val.get("tag_name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| "GitHub release JSON missing `tag_name`".to_string())
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let out = Command::new("sha256sum")
        .arg(path)
        .output()
        .or_else(|_| Command::new("shasum").args(["-a", "256"]).arg(path).output())
        .map_err(|e| format!("failed to run sha256sum/shasum: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "sha256 checksum failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let hash = stdout
        .split_whitespace()
        .next()
        .ok_or_else(|| "unexpected empty sha256 output".to_string())?;
    Ok(hash.to_ascii_lowercase())
}

pub fn release_archive_name(tag: &str) -> Result<String, String> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Ok(format!("sinter-{tag}-aarch64-apple-darwin.tar.gz"))
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Ok(format!("sinter-{tag}-x86_64-unknown-linux-gnu.tar.gz"))
    } else {
        Err(format!(
            "prebuilt sinter binaries are published for macOS arm64 and Linux x86_64 (current target: {}-{})",
            std::env::consts::OS,
            std::env::consts::ARCH
        ))
    }
}

/// Check for and optionally install a newer signed Sinter binary from GitHub Releases,
/// verifying `SHA256SUMS` before replacing the current executable atomically.
pub fn self_update(requested_tag: Option<&str>, check_only: bool) -> Result<String, String> {
    let current = env!("CARGO_PKG_VERSION");
    let tag = match requested_tag {
        Some(t) => {
            if t.starts_with('v') {
                t.to_string()
            } else {
                format!("v{t}")
            }
        }
        None => fetch_latest_release_tag()?,
    };

    if requested_tag.is_none() && !is_newer_version(current, &tag) {
        return Ok(format!("sinter v{current} is already up to date (latest: {tag})."));
    }
    if check_only {
        return Ok(format!(
            "Update available: sinter v{current} -> {tag} (run `sinter update` to install)."
        ));
    }

    let archive = release_archive_name(&tag)?;
    let base_url = format!("https://github.com/{GITHUB_RELEASE_REPO}/releases/download/{tag}");
    let tmp_dir = std::env::temp_dir().join(format!("sinter-update-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("create temp update dir {}: {e}", tmp_dir.display()))?;

    let cleanup = |dir: &Path| {
        let _ = std::fs::remove_dir_all(dir);
    };

    let archive_path = tmp_dir.join(&archive);
    let dl_status = Command::new("curl")
        .args(["-fsSL", &format!("{base_url}/{archive}"), "-o"])
        .arg(&archive_path)
        .status()
        .map_err(|e| {
            cleanup(&tmp_dir);
            format!("failed to download {archive}: {e}")
        })?;
    if !dl_status.success() {
        cleanup(&tmp_dir);
        return Err(format!("Failed to download {base_url}/{archive}"));
    }

    // Prefer SHA256SUMS, falling back to <archive>.sha256 for pre-v0.29.0 releases.
    let sums_text = {
        let try_fetch = |file: &str| -> Option<String> {
            let out = Command::new("curl")
                .args(["-fsSL", &format!("{base_url}/{file}")])
                .output()
                .ok()?;
            if out.status.success() {
                String::from_utf8(out.stdout).ok()
            } else {
                None
            }
        };
        try_fetch("SHA256SUMS")
            .or_else(|| try_fetch(&format!("{archive}.sha256")))
            .ok_or_else(|| {
                cleanup(&tmp_dir);
                format!("Failed to download SHA256SUMS or {archive}.sha256 for {tag}")
            })?
    };

    let expected_sha = parse_sha256sums_for_file(&sums_text, &archive).ok_or_else(|| {
        cleanup(&tmp_dir);
        format!("Checksum manifest for {tag} did not contain an entry for {archive}")
    })?;
    let actual_sha = sha256_file_hex(&archive_path).map_err(|e| {
        cleanup(&tmp_dir);
        e
    })?;
    if actual_sha != expected_sha {
        cleanup(&tmp_dir);
        return Err(format!(
            "SHA-256 mismatch for {archive}: expected {expected_sha}, got {actual_sha}"
        ));
    }

    let tar_status = Command::new("tar")
        .arg("-xzf")
        .arg(&archive_path)
        .arg("-C")
        .arg(&tmp_dir)
        .status()
        .map_err(|e| {
            cleanup(&tmp_dir);
            format!("failed to extract {archive}: {e}")
        })?;
    if !tar_status.success() {
        cleanup(&tmp_dir);
        return Err(format!("tar extraction failed for {archive}"));
    }

    let extracted_bin = tmp_dir.join("sinter");
    if !extracted_bin.is_file() {
        cleanup(&tmp_dir);
        return Err(format!("Extracted archive {archive} did not contain `sinter` binary"));
    }

    // Preserve real Developer ID signatures from signed releases; only sign ad-hoc if
    // the extracted binary has no valid macOS signature.
    #[cfg(target_os = "macos")]
    {
        let already_signed = Command::new("codesign")
            .args(["--verify", "--strict"])
            .arg(&extracted_bin)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !already_signed {
            let _ = Command::new("codesign")
                .args(["--force", "--sign", "-"])
                .arg(&extracted_bin)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    let exe_path = std::env::current_exe().map_err(|e| {
        cleanup(&tmp_dir);
        format!("failed to locate current sinter binary: {e}")
    })?;
    let exe_dir = exe_path.parent().ok_or_else(|| {
        cleanup(&tmp_dir);
        "current executable has no parent directory".to_string()
    })?;
    let staged_path = exe_dir.join(format!(".sinter-update-{}.tmp", std::process::id()));
    std::fs::copy(&extracted_bin, &staged_path).map_err(|e| {
        cleanup(&tmp_dir);
        format!(
            "failed to stage updated binary into {} (if installed via Homebrew, run `brew upgrade sinter`): {e}",
            exe_dir.display()
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&staged_path, std::fs::Permissions::from_mode(0o755));
    }
    std::fs::rename(&staged_path, &exe_path).map_err(|e| {
        let _ = std::fs::remove_file(&staged_path);
        cleanup(&tmp_dir);
        format!("failed to replace {}: {e}", exe_path.display())
    })?;
    cleanup(&tmp_dir);

    Ok(format!(
        "Updated sinter v{current} -> {tag} at {} (SHA-256 verified: {}).",
        exe_path.display(),
        &actual_sha[..12]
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

    #[test]
    fn self_update_semver_and_sha256sums_parsing() {
        assert!(is_newer_version("0.28.2", "v0.29.0"));
        assert!(is_newer_version("0.28.2", "0.28.3"));
        assert!(!is_newer_version("0.29.0", "v0.29.0"));
        assert!(!is_newer_version("0.29.0", "v0.28.2"));

        let manifest = "\
# Release checksums
c122048f7fa3649dd83a4eb1935f5e9e2dcd69e1fec4d65f57c26c13fa1de99a  sinter-v0.28.2-aarch64-apple-darwin.tar.gz
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA *./sinter-v0.29.0-aarch64-apple-darwin.tar.gz
";
        assert_eq!(
            parse_sha256sums_for_file(manifest, "sinter-v0.28.2-aarch64-apple-darwin.tar.gz")
                .as_deref(),
            Some("c122048f7fa3649dd83a4eb1935f5e9e2dcd69e1fec4d65f57c26c13fa1de99a")
        );
        assert_eq!(
            parse_sha256sums_for_file(manifest, "sinter-v0.29.0-aarch64-apple-darwin.tar.gz")
                .as_deref(),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        assert!(parse_sha256sums_for_file(manifest, "other.tar.gz").is_none());
    }

    #[test]
    fn qwen4_mtp_affine_quant_roundtrip_and_safetensors_write() {
        // Test 2 rows x 128 cols (2 groups of 64 per row)
        let mut src = Vec::with_capacity(2 * 128);
        for i in 0..256usize {
            src.push(((i as f32) * 0.03125 - 4.0).sin() * 2.5);
        }
        let (qw, qs, qb) = affine_quantize_q4_g64(&[2, 128], &src).expect("quantize");
        assert_eq!(qw.shape, vec![2, 16]);
        assert_eq!(qs.shape, vec![2, 2]);
        assert_eq!(qb.shape, vec![2, 2]);

        let (deq_shape, deq) = affine_dequantize(&qw, &qs, &qb, 4, 64).expect("dequantize");
        assert_eq!(deq_shape, vec![2, 128]);
        let max_err = src
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // 4-bit quantization of range ~5.0 has step ~0.33, max err <= 0.20
        assert!(max_err < 0.22, "max_err too large: {max_err}");

        // Verify atomic safetensors write produces a valid header + payload
        let tmp = std::env::temp_dir().join(format!("sinter-mtp-test-{}.safetensors", std::process::id()));
        let mut map = BTreeMap::new();
        map.insert("t.weight".to_string(), qw);
        map.insert("t.scales".to_string(), qs);
        map.insert("t.biases".to_string(), qb);
        write_safetensors_atomic(&tmp, &map).expect("write_safetensors_atomic");
        let raw = std::fs::read(&tmp).expect("read back");
        let _ = std::fs::remove_file(&tmp);
        let hlen = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let hdr: Value = serde_json::from_slice(&raw[8..8 + hlen]).expect("parse header");
        assert_eq!(hdr["t.weight"]["dtype"], "U32");
        assert_eq!(hdr["t.scales"]["dtype"], "BF16");
        let payload_len = raw.len() - 8 - hlen;
        assert_eq!(payload_len, hdr["t.weight"]["data_offsets"][1].as_u64().unwrap() as usize);
    }

    #[test]
    fn atomic_part_download_leaves_no_corrupt_final_file_on_failure_or_empty_payload() {
        let base = std::env::temp_dir().join(format!(
            "sinter-atomic-dl-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();

        // 1. Failed mid-transfer download writes partial garbage to .part then returns Err:
        //    must clean up .part and NEVER create final .safetensors file.
        let fail_dst = base.join("model-00001-of-00002.safetensors");
        let fail_part = atomic_part_path(&fail_dst).unwrap();
        let err = download_file_atomic(&fail_dst, |part| {
            assert_eq!(part, fail_part.as_path());
            std::fs::write(part, b"truncated-corrupt-bytes").unwrap();
            Err("simulated curl exit 18".to_string())
        })
        .unwrap_err();
        assert!(err.contains("simulated curl exit 18"));
        assert!(!fail_dst.exists(), "failed download must not leave corrupt final file");
        assert!(!fail_part.exists(), "failed download must remove .part file");

        // 2. Zero-byte payload (exit 0 with empty file) must be rejected and cleaned up.
        let empty_dst = base.join("empty.safetensors");
        let empty_part = atomic_part_path(&empty_dst).unwrap();
        let err = download_file_atomic(&empty_dst, |part| {
            std::fs::write(part, b"").unwrap();
            Ok(())
        })
        .unwrap_err();
        assert!(err.contains("empty"));
        assert!(!empty_dst.exists(), "empty download must not finalize");
        assert!(!empty_part.exists(), "empty .part must be removed");

        // 3. Successful non-empty transfer atomically renames .part -> final destination.
        let ok_dst = base.join("nested").join("weights.safetensors");
        let ok_part = atomic_part_path(&ok_dst).unwrap();
        download_file_atomic(&ok_dst, |part| {
            assert_eq!(part, ok_part.as_path());
            assert!(!ok_dst.exists(), "final path must not exist before atomic rename");
            std::fs::write(part, b"valid-safetensors-payload").unwrap();
            Ok(())
        })
        .expect("successful atomic download");
        assert!(!ok_part.exists(), ".part should be moved away on success");
        assert_eq!(std::fs::read(&ok_dst).unwrap(), b"valid-safetensors-payload");

        let _ = std::fs::remove_dir_all(&base);
    }
}
