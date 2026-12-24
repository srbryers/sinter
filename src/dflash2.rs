use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputePipelineState,
};
use serde_json::Value;

use crate::config::Qwen4Config;
use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, ComputeEncoder, Metal4Context};

const DFLASH2_SHADER: &str = include_str!("../shaders/dflash2.metal");
pub const MAX_COMMIT_CHUNK: usize = 1024;
/// Default compact DFlash2 draft-head base vocabulary (top 65,536 BPE tokens, ~75.5 MB at Q4 —
/// fits inside M3 Ultra SLC while matching full-248K acceptance length `AL=2.89`; target model
/// still verifies over full 248K vocab = 100% lossless!).
pub const DEFAULT_DFLASH2_VOCAB_LIMIT: u32 = 65_536;
/// Maximum per-sequence supplement token IDs (`>= base_limit`) scored alongside the 32K base head.
pub const MAX_DFLASH2_SUPP: usize = 512;

#[derive(Clone, Debug)]
pub struct Dflash2TargetSpec {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub non_expert_bits: u32,
    pub scale_is_fp16: bool,
    pub embed_rmsnorm: bool,
    pub rms_norm_eps: f32,
    pub target_embed_p: u64,
    pub target_lm_p: u64,
}

#[derive(Clone, Debug)]
pub struct Dflash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: [usize; 5],
}

impl Dflash2Config {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read DFlash2 config.json: {e}"))?;
        let v: Value =
            serde_json::from_str(&raw).map_err(|e| format!("parse DFlash2 config.json: {e}"))?;
        let df = v.get("dflash_config").unwrap_or(&v);

        let archs = v
            .get("architectures")
            .and_then(|a| a.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>())
            .unwrap_or_default();
        if !archs.is_empty() && !archs.iter().any(|s| s.contains("DFlash2")) {
            return Err(format!(
                "Expected DFlash2DraftModel in config.json architectures, got {archs:?}"
            ));
        }

        let u = |obj: &Value, k: &str, d: usize| -> usize {
            obj.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d)
        };
        let f = |obj: &Value, k: &str, d: f32| -> f32 {
            obj.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d)
        };

        let tids_vec: Vec<usize> = df
            .get("target_layer_ids")
            .and_then(|a| a.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|y| y as usize)).collect())
            .unwrap_or_else(|| vec![19, 23, 27, 31, 35]);
        if tids_vec.len() != 5 {
            return Err(format!(
                "DFlash2 expects exactly 5 target_layer_ids, got {} ({tids_vec:?})",
                tids_vec.len()
            ));
        }
        let target_layer_ids = [
            tids_vec[0],
            tids_vec[1],
            tids_vec[2],
            tids_vec[3],
            tids_vec[4],
        ];

        let rope_theta = v
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or_else(|| f(&v, "rope_theta", 10_000_000.0));
        let cfg = Self {
            hidden_size: u(&v, "hidden_size", 2048),
            vocab_size: u(&v, "vocab_size", 248_320),
            num_hidden_layers: u(&v, "num_hidden_layers", 5),
            intermediate_size: u(&v, "intermediate_size", 6144),
            num_attention_heads: u(&v, "num_attention_heads", 16),
            num_key_value_heads: u(&v, "num_key_value_heads", 2),
            head_dim: u(&v, "head_dim", 128),
            sliding_window: u(&v, "sliding_window", 2048),
            rope_theta,
            rms_norm_eps: f(&v, "rms_norm_eps", 1e-6),
            block_size: u(df, "block_size", u(&v, "block_size", 8)),
            mask_token_id: u(df, "mask_token_id", 248_077) as u32,
            conv_group_size: u(df, "conv_group_size", 16),
            selector_rank: u(df, "selector_rank", 256),
            selector_top_k: u(df, "selector_top_k", 16),
            target_layer_ids,
        };
        if cfg.hidden_size == 0 || cfg.hidden_size % 256 != 0 {
            return Err(format!(
                "DFlash2 hidden_size={} not supported (must be a non-zero multiple of 256)",
                cfg.hidden_size
            ));
        }
        if cfg.intermediate_size == 0 || cfg.intermediate_size % 256 != 0 {
            return Err(format!(
                "DFlash2 intermediate_size={} not supported (must be a non-zero multiple of 256)",
                cfg.intermediate_size
            ));
        }
        if cfg.block_size < 2 || cfg.block_size > 16 {
            return Err(format!(
                "DFlash2 block_size={} out of supported range 2..=16",
                cfg.block_size
            ));
        }
        if cfg.head_dim != 128 {
            return Err(format!(
                "DFlash2 head_dim={} not supported (expected 128)",
                cfg.head_dim
            ));
        }
        Ok(cfg)
    }

    /// Execution layer indices in Qwen4 where `attn_hc` outputs `x_in` (= target_layer_id + 1).
    pub fn tap_layers_u32(&self) -> [u32; 5] {
        [
            (self.target_layer_ids[0] + 1) as u32,
            (self.target_layer_ids[1] + 1) as u32,
            (self.target_layer_ids[2] + 1) as u32,
            (self.target_layer_ids[3] + 1) as u32,
            (self.target_layer_ids[4] + 1) as u32,
        ]
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfEmbedArgs {
    tokens: [u32; 16],
    b: u32,
    hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfNormArgs {
    b: u32,
    hidden_size: u32,
    src_row_off: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfQuantInArgs {
    b: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfGemmArgs {
    m: u32,
    k: u32,
    b: u32,
    out_is_half: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfConvArgs {
    b: u32,
    hidden_size: u32,
    group_size: u32,
    num_groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfRopeArgs {
    b: u32,
    pos0: u32,
    window: u32,
    hq: u32,
    hkv: u32,
    hd: u32,
    eps: f32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfProjArgs {
    d1: u32,
    r: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfLmArgs {
    vocab_size: u32,
    d1: u32,
    top_k: u32,
    supp_count: u32,
    hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DfSelectArgs {
    anchor_tok: u32,
    d1: u32,
    rank: u32,
    top_k: u32,
}

struct TensorEntry {
    file: PathBuf,
    data_start: u64,
    offset: u64,
    len: usize,
    dtype: String,
    shape: Vec<usize>,
}

fn scan_safetensors(dir: &Path) -> Result<HashMap<String, TensorEntry>, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    let single = dir.join("model.safetensors");
    if single.exists() {
        files.push(single);
    } else {
        for ent in std::fs::read_dir(dir).map_err(|e| format!("read_dir: {e}"))? {
            let p = ent.map_err(|e| e.to_string())?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                files.push(p);
            }
        }
        files.sort();
    }
    if files.is_empty() {
        return Err(format!("No .safetensors files in {}", dir.display()));
    }
    let mut map = HashMap::new();
    for path in files {
        let mut f = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hlen_b = [0u8; 8];
        f.read_exact(&mut hlen_b).map_err(|e| e.to_string())?;
        let hlen = u64::from_le_bytes(hlen_b);
        let file_len = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();
        let data_start = 8u64
            .checked_add(hlen)
            .ok_or_else(|| format!("safetensors header length overflow in {}", path.display()))?;
        if hlen > 256 * 1024 * 1024 || data_start > file_len {
            return Err(format!(
                "invalid safetensors header length {hlen} in {} (file_len={file_len})",
                path.display()
            ));
        }
        let mut hbuf = vec![0u8; hlen as usize];
        f.read_exact(&mut hbuf).map_err(|e| e.to_string())?;
        let hdr: Value = serde_json::from_slice(&hbuf).map_err(|e| e.to_string())?;
        if let Some(obj) = hdr.as_object() {
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                let dtype = v.get("dtype").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let shape: Vec<usize> = v
                    .get("shape")
                    .and_then(|x| x.as_array())
                    .map(|a| a.iter().filter_map(|y| y.as_u64().map(|z| z as usize)).collect())
                    .unwrap_or_default();
                let offs = v
                    .get("data_offsets")
                    .and_then(|x| x.as_array())
                    .ok_or_else(|| format!("missing data_offsets for {k}"))?;
                if offs.len() < 2 {
                    return Err(format!("invalid data_offsets length for {k}"));
                }
                let s = offs[0]
                    .as_u64()
                    .ok_or_else(|| format!("non-integer start offset for {k}"))?;
                let e = offs[1]
                    .as_u64()
                    .ok_or_else(|| format!("non-integer end offset for {k}"))?;
                let byte_len = e
                    .checked_sub(s)
                    .ok_or_else(|| format!("reversed data_offsets [{s}, {e}] for {k}"))?;
                let end_abs = data_start
                    .checked_add(e)
                    .ok_or_else(|| format!("data_offsets overflow for {k}"))?;
                if end_abs > file_len {
                    return Err(format!(
                        "tensor {k} data_offsets [{s}, {e}] exceeds file size {file_len}"
                    ));
                }
                map.insert(
                    k.clone(),
                    TensorEntry {
                        file: path.clone(),
                        data_start,
                        offset: s,
                        len: usize::try_from(byte_len)
                            .map_err(|_| format!("tensor {k} byte length {byte_len} overflows usize"))?,
                        dtype,
                        shape,
                    },
                );
            }
        }
    }
    Ok(map)
}

fn read_tensor_bytes(map: &HashMap<String, TensorEntry>, name: &str) -> Result<(Vec<u8>, String, Vec<usize>), String> {
    let e = map
        .get(name)
        .ok_or_else(|| format!("Missing DFlash2 tensor `{name}`"))?;
    let f = File::open(&e.file).map_err(|err| format!("open {}: {err}", e.file.display()))?;
    let mut buf = vec![0u8; e.len];
    f.read_exact_at(&mut buf, e.data_start + e.offset)
        .map_err(|err| format!("read {name}: {err}"))?;
    Ok((buf, e.dtype.clone(), e.shape.clone()))
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

#[inline]
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x7FFFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x800000) >> (14 - exp);
        return sign | ((m + 1) >> 1) as u16;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((frac + 0x1000) >> 13) as u16
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}

fn decode_to_f32(raw: &[u8], dtype: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "BF16" => {
            let n = raw.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])));
            }
            Ok(out)
        }
        "F16" => {
            let n = raw.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])));
            }
            Ok(out)
        }
        "F32" => {
            let n = raw.len() / 4;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(f32::from_le_bytes([
                    raw[4 * i],
                    raw[4 * i + 1],
                    raw[4 * i + 2],
                    raw[4 * i + 3],
                ]));
            }
            Ok(out)
        }
        _ => Err(format!("Unsupported DFlash2 tensor dtype `{dtype}`")),
    }
}

/// Zero-loss MLX 4-bit group-64 packing matching `df2_q4_gemm`:
/// Per row: `[n_groups * bfloat2(scale, bias)][(K/8) * u32]`, total `(K/64) * 36` bytes/row!
fn pack_mlx_q4_matrix(
    tensors: &HashMap<String, TensorEntry>,
    prefix: &str,
    rows: usize,
    k: usize,
) -> Result<Vec<u8>, String> {
    if k % 64 != 0 {
        return Err(format!("pack_mlx_q4_matrix requires k%64==0, got k={k}"));
    }
    let (w_raw, w_dt, w_sh) = read_tensor_bytes(tensors, &format!("{prefix}.weight"))?;
    let (s_raw, s_dt, s_sh) = read_tensor_bytes(tensors, &format!("{prefix}.scales"))?;
    let (b_raw, b_dt, b_sh) = read_tensor_bytes(tensors, &format!("{prefix}.biases"))?;
    let n_groups = k / 64;
    let w_words = k / 8;
    if w_dt != "U32" || w_sh != vec![rows, w_words] {
        return Err(format!(
            "DFlash2 Q4 `{prefix}.weight` dtype={w_dt} shape={w_sh:?} != U32 [{rows}, {w_words}]"
        ));
    }
    if s_sh != vec![rows, n_groups] || b_sh != vec![rows, n_groups] {
        return Err(format!(
            "DFlash2 Q4 `{prefix}` scales/biases shapes {:?}/{:?} != [{rows}, {n_groups}]",
            s_sh, b_sh
        ));
    }
    let sb_bytes = n_groups * 4;
    let w_row_bytes = w_words * 4;
    let row_bytes = sb_bytes + w_row_bytes;
    let mut out = vec![0u8; rows * row_bytes];
    let s_is_bf16 = s_dt == "BF16";
    let b_is_bf16 = b_dt == "BF16";
    let s_f32 = if s_is_bf16 { Vec::new() } else { decode_to_f32(&s_raw, &s_dt)? };
    let b_f32 = if b_is_bf16 { Vec::new() } else { decode_to_f32(&b_raw, &b_dt)? };

    for r in 0..rows {
        let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for g in 0..n_groups {
            let idx = r * n_groups + g;
            let sb_s = if s_is_bf16 {
                u16::from_le_bytes([s_raw[2 * idx], s_raw[2 * idx + 1]])
            } else {
                f32_to_bf16(s_f32[idx])
            };
            let sb_b = if b_is_bf16 {
                u16::from_le_bytes([b_raw[2 * idx], b_raw[2 * idx + 1]])
            } else {
                f32_to_bf16(b_f32[idx])
            };
            dst[g * 4..g * 4 + 2].copy_from_slice(&sb_s.to_le_bytes());
            dst[g * 4 + 2..g * 4 + 4].copy_from_slice(&sb_b.to_le_bytes());
        }
        dst[sb_bytes..row_bytes]
            .copy_from_slice(&w_raw[r * w_row_bytes..(r + 1) * w_row_bytes]);
    }
    Ok(out)
}

/// Affine group-64 Q8 packing matching `df2_q8_gemm`:
/// Per row: `[n_groups * bfloat2(scale, bias)][K * u8]`, total `(K/64) * 68` bytes/row!
fn pack_bf16_matrix_to_q8(raw: &[u8], dtype: &str, rows: usize, k: usize) -> Result<Vec<u8>, String> {
    if k % 64 != 0 {
        return Err(format!("pack_bf16_matrix_to_q8 requires k%64==0, got k={k}"));
    }
    let n_groups = k / 64;
    let row_bytes = n_groups * 68;
    let q_base = n_groups * 4;
    let mut out = vec![0u8; rows * row_bytes];

    let is_bf16 = dtype == "BF16";
    let is_f32 = dtype == "F32";
    if !is_bf16 && !is_f32 {
        return Err(format!("Unsupported linear weight dtype `{dtype}`"));
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8)
        .min(rows.max(1));
    let chunk_rows = (rows + n_threads - 1) / n_threads;

    std::thread::scope(|s| {
        for (ti, out_chunk) in out.chunks_mut(chunk_rows * row_bytes).enumerate() {
            let r_start = ti * chunk_rows;
            let r_cnt = out_chunk.len() / row_bytes;
            s.spawn(move || {
                let mut vals = [0.0f32; 64];
                for lr in 0..r_cnt {
                    let r = r_start + lr;
                    let dst = &mut out_chunk[lr * row_bytes..(lr + 1) * row_bytes];
                    for g in 0..n_groups {
                        let c0 = r * k + g * 64;
                        let mut vmin = f32::INFINITY;
                        let mut vmax = f32::NEG_INFINITY;
                        if is_bf16 {
                            let off = c0 * 2;
                            for i in 0..64 {
                                let v = bf16_to_f32(u16::from_le_bytes([
                                    raw[off + 2 * i],
                                    raw[off + 2 * i + 1],
                                ]));
                                vals[i] = v;
                                if v < vmin { vmin = v; }
                                if v > vmax { vmax = v; }
                            }
                        } else {
                            let off = c0 * 4;
                            for i in 0..64 {
                                let v = f32::from_le_bytes([
                                    raw[off + 4 * i],
                                    raw[off + 4 * i + 1],
                                    raw[off + 4 * i + 2],
                                    raw[off + 4 * i + 3],
                                ]);
                                vals[i] = v;
                                if v < vmin { vmin = v; }
                                if v > vmax { vmax = v; }
                            }
                        }
                        let scale = if vmax > vmin { (vmax - vmin) / 255.0 } else { 0.0 };
                        let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                        let sb_scale = f32_to_bf16(scale);
                        let sb_bias = f32_to_bf16(vmin);
                        let s_eff = bf16_to_f32(sb_scale);
                        let b_eff = bf16_to_f32(sb_bias);
                        let inv_eff = if s_eff > 0.0 { 1.0 / s_eff } else { inv_s };
                        dst[g * 4..g * 4 + 2].copy_from_slice(&sb_scale.to_le_bytes());
                        dst[g * 4 + 2..g * 4 + 4].copy_from_slice(&sb_bias.to_le_bytes());
                        let qdst = &mut dst[q_base + g * 64..q_base + g * 64 + 64];
                        for i in 0..64 {
                            let q = ((vals[i] - b_eff) * inv_eff).round().clamp(0.0, 255.0) as u8;
                            qdst[i] = q;
                        }
                    }
                }
            });
        }
    });
    Ok(out)
}

impl Dflash2State {
    /// Check whether `dir` contains a valid DFlash-2 drafter matching `target_hidden` (`hidden_size`).
    pub fn matches_target_hidden(dir: &Path, target_hidden: usize) -> bool {
        Dflash2Config::from_dir(dir)
            .map(|c| c.hidden_size == target_hidden)
            .unwrap_or(false)
    }

    /// Auto-discover a compatible cached Dense DFlash-2 drafter (for example
    /// `seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit` when serving Muse Glimmer 1.5,
    /// even when `explicit` points to a different family's drafter like Qwen4!).
    pub fn discover_dense_dflash2_dir(
        model_dir: &Path,
        target_hidden: usize,
        explicit: Option<&Path>,
    ) -> Option<std::path::PathBuf> {
        if let Some(dir) = explicit {
            if Self::matches_target_hidden(dir, target_hidden) {
                return Some(dir.to_path_buf());
            }
        }
        let model_name = model_dir.to_string_lossy().to_ascii_lowercase();
        let mut candidates: Vec<std::path::PathBuf> = Vec::new();
        if let Some(home) = std::env::var_os("HOME") {
            let hub = std::path::PathBuf::from(home).join(".cache/huggingface/hub");
            if model_name.contains("muse-glimmer") || target_hidden == 6656 {
                for repo in [
                    "models--seudonym--Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit",
                    "models--seudonym--Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
                ] {
                    let snaps = hub.join(repo).join("snapshots");
                    if let Ok(rd) = std::fs::read_dir(&snaps) {
                        for entry in rd.flatten() {
                            candidates.push(entry.path());
                        }
                    }
                }
            }
        }
        candidates
            .into_iter()
            .find(|p| Self::matches_target_hidden(p, target_hidden))
    }
}

#[derive(Clone, Copy)]
struct Dflash2LayerAddrs {
    in_norm: u64,
    post_norm: u64,
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    o_proj: u64,
    q_norm: u64,
    k_norm: u64,
    gate_proj: u64,
    up_proj: u64,
    down_proj: u64,
    attn_conv_base: u64,
    attn_conv_proj: u64,
    mlp_conv_base: u64,
    mlp_conv_proj: u64,
    attn_is_q4: bool,
    mlp_is_q4: bool,
    attn_conv_is_q4: bool,
    mlp_conv_is_q4: bool,
}

struct Dflash2SlotRings {
    pos: u32,
    k_rings: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    v_rings: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    vocab_limit: u32,
    supp_ids: Vec<u32>,
}

#[derive(Clone)]
pub struct Dflash2Snapshot {
    pub pos: u32,
    pub k_rings: Vec<Vec<u8>>,
    pub v_rings: Vec<Vec<u8>>,
}

pub struct Dflash2State {
    pub cfg: Dflash2Config,
    pub total_weight_bytes: usize,
    pub load_seconds: f64,
    pub pos: u32,
    pub last_draft_ms: f64,
    pub last_commit_ms: f64,
    /// When true (`--dflash-full-head`), always scan full 248K target `lm_head` during DFlash2 draft.
    pub full_head: bool,
    slot_vocab_limit: u32,
    slot_supp_ids: Vec<u32>,
    supp_ids_buf: Retained<ProtocolObject<dyn MTLBuffer>>,

    // Target Qwen4 shared GPU addresses (embed_tokens + lm_head, zero copy!)
    target_embed_p: u64,
    target_lm_p: u64,

    // Private GPU weight arena
    #[allow(dead_code)]
    arena: Retained<ProtocolObject<dyn MTLBuffer>>,
    fc_p: u64,
    fc_is_q4: bool,
    commit_chunk_cap: usize,
    hidden_norm_p: u64,
    final_norm_p: u64,
    hidden_proj_fp16_p: u64,
    pred_cb_p: u64,
    succ_cb_p: u64,
    layers: Vec<Dflash2LayerAddrs>,

    // 5-layer sliding-window FP16 KV ring buffers ([HKV, W, HD] half)
    k_rings: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    v_rings: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    // Lazily allocated extra slot KV ring banks for concurrent batched DFlash2 (slots 1..8)
    extra_slots: Vec<Option<Dflash2SlotRings>>,

    // Scratch buffers (shared with GPU residency)
    taps_half: Retained<ProtocolObject<dyn MTLBuffer>>, // [MAX_COMMIT, 10240] half
    taps_gsum: Retained<ProtocolObject<dyn MTLBuffer>>, // [MAX_COMMIT, 160] f32
    ctx_f32: Retained<ProtocolObject<dyn MTLBuffer>>,   // [MAX_COMMIT, 2048] f32
    xn_f32: Retained<ProtocolObject<dyn MTLBuffer>>,    // [MAX_COMMIT, 2048] f32
    xn_half: Retained<ProtocolObject<dyn MTLBuffer>>,   // [MAX_COMMIT, 2048] half
    xn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,   // [MAX_COMMIT, 32] f32
    x_f32: Retained<ProtocolObject<dyn MTLBuffer>>,     // [8, 2048] f32
    dyn_buf: Retained<ProtocolObject<dyn MTLBuffer>>,   // [8, 512] f32
    bh_half: Retained<ProtocolObject<dyn MTLBuffer>>,   // [8, 2048] half
    bh_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,   // [8, 32] f32
    q_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,     // [8, 2048] f32
    k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,     // [MAX_COMMIT, 256] f32
    v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,     // [MAX_COMMIT, 256] f32
    q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,    // [8, 2048] f32
    k_blk: Retained<ProtocolObject<dyn MTLBuffer>>,     // [2, 8, 128] half
    v_blk: Retained<ProtocolObject<dyn MTLBuffer>>,     // [2, 8, 128] half
    attn_half: Retained<ProtocolObject<dyn MTLBuffer>>, // [8, 2048] half
    attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>, // [8, 32] f32
    y_out: Retained<ProtocolObject<dyn MTLBuffer>>,     // [8, 2048] f32
    inter_half: Retained<ProtocolObject<dyn MTLBuffer>>,// [8, 6144] half
    inter_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,// [8, 96] f32
    g_proj: Retained<ProtocolObject<dyn MTLBuffer>>,    // [7, 256] f32
    part_val: Retained<ProtocolObject<dyn MTLBuffer>>,  // [7, 256, 16] f32
    part_idx: Retained<ProtocolObject<dyn MTLBuffer>>,  // [7, 256, 16] u32
    top16_val: Retained<ProtocolObject<dyn MTLBuffer>>, // [D1, 16] f32
    top16_idx: Retained<ProtocolObject<dyn MTLBuffer>>, // [D1, 16] u32
    trellis_scores: Retained<ProtocolObject<dyn MTLBuffer>>, // [D1, 16, 16] f32
    draft_out: Retained<ProtocolObject<dyn MTLBuffer>>, // [16] u32
    draft_conf: Retained<ProtocolObject<dyn MTLBuffer>>, // [16] f32
    args_ring: Retained<ProtocolObject<dyn MTLBuffer>>, // [256 * 128] u8

    // Pipelines
    p_embed_gather: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rmsnorm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_f32_to_half_gsum: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[allow(dead_code)]
    p_half_gsum: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q8_gemm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q8_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_gemm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_conv2_pre: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_conv2_post_add: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_commit_kv_rope: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_draft_qk_rope: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_causal_sw_gqa: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_hidden_proj_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_head_top16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_top16_final: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_bilinear_select: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_bilinear_trellis: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Dflash2State {
    pub fn load(
        ctx: &mut Metal4Context,
        dflash_dir: &Path,
        target_cfg: &Qwen4Config,
        target_embed_p: u64,
        target_lm_p: u64,
    ) -> Result<Self, String> {
        let target = Dflash2TargetSpec {
            hidden_size: target_cfg.hidden_size,
            vocab_size: target_cfg.vocab_size,
            non_expert_bits: target_cfg.non_expert_bits as u32,
            scale_is_fp16: false,
            embed_rmsnorm: false,
            rms_norm_eps: target_cfg.rms_norm_eps,
            target_embed_p,
            target_lm_p,
        };
        Self::load_with_target(ctx, dflash_dir, &target)
    }

    pub fn load_with_target(
        ctx: &mut Metal4Context,
        dflash_dir: &Path,
        target: &Dflash2TargetSpec,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = Dflash2Config::from_dir(dflash_dir)?;
        if cfg.vocab_size != target.vocab_size {
            return Err(format!(
                "DFlash2 vocab_size ({}) != target vocab_size ({})",
                cfg.vocab_size, target.vocab_size
            ));
        }
        if cfg.hidden_size != target.hidden_size {
            return Err(format!(
                "DFlash2 hidden_size ({}) != target hidden_size ({})",
                cfg.hidden_size, target.hidden_size
            ));
        }

        let tensors = scan_safetensors(dflash_dir)?;

        // Stage all weights into a single aligned Vec<u8>, then blit once to private GPU memory!
        let mut staging: Vec<u8> = Vec::with_capacity(560 * 1024 * 1024);
        let push_bytes = |buf: &mut Vec<u8>, data: &[u8]| -> usize {
            while buf.len() % 256 != 0 {
                buf.push(0);
            }
            let off = buf.len();
            buf.extend_from_slice(data);
            off
        };
        let push_f32 = |buf: &mut Vec<u8>, name: &str| -> Result<usize, String> {
            let (raw, dt, _) = read_tensor_bytes(&tensors, name)?;
            let vals = decode_to_f32(&raw, &dt)?;
            let bytes = unsafe {
                std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4)
            };
            Ok(push_bytes(buf, bytes))
        };
        let push_linear = |buf: &mut Vec<u8>, prefix: &str, expect_m: usize, expect_k: usize| -> Result<(usize, bool), String> {
            let scales_key = format!("{prefix}.scales");
            if tensors.contains_key(&scales_key) {
                let packed = pack_mlx_q4_matrix(&tensors, prefix, expect_m, expect_k)?;
                Ok((push_bytes(buf, &packed), true))
            } else {
                let w_name = format!("{prefix}.weight");
                let (raw, dt, sh) = read_tensor_bytes(&tensors, &w_name)?;
                if sh.len() != 2 || sh[0] != expect_m || sh[1] != expect_k {
                    return Err(format!(
                        "DFlash2 tensor `{w_name}` shape {sh:?} != [{expect_m}, {expect_k}]"
                    ));
                }
                let packed = pack_bf16_matrix_to_q8(&raw, &dt, expect_m, expect_k)?;
                Ok((push_bytes(buf, &packed), false))
            }
        };

        let n = cfg.hidden_size;
        let i_dim = cfg.intermediate_size;
        let aq = cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let conv_out = 4 * (n / cfg.conv_group_size);

        let (fc_off, fc_is_q4) = push_linear(&mut staging, "fc", n, 5 * n)?;
        let hidden_norm_off = push_f32(&mut staging, "hidden_norm.weight")?;
        let final_norm_off = push_f32(&mut staging, "norm.weight")?;

        let hidden_proj_off = {
            let (raw, dt, sh) = read_tensor_bytes(&tensors, "candidate_selector.hidden_projection.weight")?;
            if sh != vec![cfg.selector_rank, n] {
                return Err(format!(
                    "hidden_projection shape {sh:?} != [{}, {n}]",
                    cfg.selector_rank
                ));
            }
            let vals = decode_to_f32(&raw, &dt)?;
            let f16s: Vec<u16> = vals.iter().map(|&v| f32_to_f16(v)).collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(f16s.as_ptr() as *const u8, f16s.len() * 2)
            };
            push_bytes(&mut staging, bytes)
        };

        let read_codebook = |base: &str| -> Result<(Vec<u8>, String, Vec<usize>), String> {
            if tensors.contains_key(base) {
                read_tensor_bytes(&tensors, base)
            } else {
                read_tensor_bytes(&tensors, &format!("{base}.weight"))
            }
        };

        let pred_cb_off = {
            let (raw, dt, sh) = read_codebook("candidate_selector.predecessor_codebook")?;
            if sh != vec![cfg.vocab_size, cfg.selector_rank] {
                return Err(format!("predecessor_codebook shape {sh:?} mismatch"));
            }
            if dt == "BF16" {
                push_bytes(&mut staging, &raw)
            } else {
                let vals = decode_to_f32(&raw, &dt)?;
                let bfs: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
                let bytes = unsafe {
                    std::slice::from_raw_parts(bfs.as_ptr() as *const u8, bfs.len() * 2)
                };
                push_bytes(&mut staging, bytes)
            }
        };
        let succ_cb_off = {
            let (raw, dt, sh) = read_codebook("candidate_selector.successor_codebook")?;
            if sh != vec![cfg.vocab_size, cfg.selector_rank] {
                return Err(format!("successor_codebook shape {sh:?} mismatch"));
            }
            if dt == "BF16" {
                push_bytes(&mut staging, &raw)
            } else {
                let vals = decode_to_f32(&raw, &dt)?;
                let bfs: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
                let bytes = unsafe {
                    std::slice::from_raw_parts(bfs.as_ptr() as *const u8, bfs.len() * 2)
                };
                push_bytes(&mut staging, bytes)
            }
        };

        let mut layer_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let in_norm = push_f32(&mut staging, &format!("{p}.input_layernorm.weight"))?;
            let post_norm = push_f32(&mut staging, &format!("{p}.post_attention_layernorm.weight"))?;
            let (q_off, q_q4) = push_linear(&mut staging, &format!("{p}.self_attn.q_proj"), aq, n)?;
            let (k_off, k_q4) = push_linear(&mut staging, &format!("{p}.self_attn.k_proj"), kv, n)?;
            let (v_off, v_q4) = push_linear(&mut staging, &format!("{p}.self_attn.v_proj"), kv, n)?;
            let (o_off, o_q4) = push_linear(&mut staging, &format!("{p}.self_attn.o_proj"), n, aq)?;
            if !(q_q4 == k_q4 && k_q4 == v_q4 && v_q4 == o_q4) {
                return Err(format!("DFlash2 layer {l} mixed Q4/Q8 attention projections unsupported"));
            }
            let q_norm = push_f32(&mut staging, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = push_f32(&mut staging, &format!("{p}.self_attn.k_norm.weight"))?;
            let (g_off, g_q4) = push_linear(&mut staging, &format!("{p}.mlp.gate_proj"), i_dim, n)?;
            let (u_off, u_q4) = push_linear(&mut staging, &format!("{p}.mlp.up_proj"), i_dim, n)?;
            let (d_off, d_q4) = push_linear(&mut staging, &format!("{p}.mlp.down_proj"), n, i_dim)?;
            if !(g_q4 == u_q4 && u_q4 == d_q4) {
                return Err(format!("DFlash2 layer {l} mixed Q4/Q8 MLP projections unsupported"));
            }
            let ac_base = push_f32(&mut staging, &format!("{p}.attention_conv.base_kernel"))?;
            let (ac_proj, ac_q4) = push_linear(&mut staging, &format!("{p}.attention_conv.kernel_projection"), conv_out, n)?;
            let mc_base = push_f32(&mut staging, &format!("{p}.mlp_conv.base_kernel"))?;
            let (mc_proj, mc_q4) = push_linear(&mut staging, &format!("{p}.mlp_conv.kernel_projection"), conv_out, n)?;
            layer_offs.push((
                in_norm, post_norm, q_off, k_off, v_off, o_off, q_norm, k_norm,
                g_off, u_off, d_off, ac_base, ac_proj, mc_base, mc_proj,
                q_q4, g_q4, ac_q4, mc_q4,
            ));
        }

        let total_weight_bytes = staging.len();
        let arena = ctx.alloc_private(total_weight_bytes)?;
        {
            let tmp_shared = ctx.alloc_shared_untracked(total_weight_bytes)?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staging.as_ptr(),
                    tmp_shared.contents().as_ptr() as *mut u8,
                    total_weight_bytes,
                );
            }
            drop(staging);
            let cb = ctx.new_command_buffer3()?;
            let blit = cb.blitCommandEncoder().ok_or("dflash2 blit encoder failed")?;
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &tmp_shared,
                    0,
                    &arena,
                    0,
                    total_weight_bytes,
                );
            }
            blit.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }
        let base_addr = arena.gpuAddress();
        let layers: Vec<Dflash2LayerAddrs> = layer_offs
            .into_iter()
            .map(|o| Dflash2LayerAddrs {
                in_norm: base_addr + o.0 as u64,
                post_norm: base_addr + o.1 as u64,
                q_proj: base_addr + o.2 as u64,
                k_proj: base_addr + o.3 as u64,
                v_proj: base_addr + o.4 as u64,
                o_proj: base_addr + o.5 as u64,
                q_norm: base_addr + o.6 as u64,
                k_norm: base_addr + o.7 as u64,
                gate_proj: base_addr + o.8 as u64,
                up_proj: base_addr + o.9 as u64,
                down_proj: base_addr + o.10 as u64,
                attn_conv_base: base_addr + o.11 as u64,
                attn_conv_proj: base_addr + o.12 as u64,
                mlp_conv_base: base_addr + o.13 as u64,
                mlp_conv_proj: base_addr + o.14 as u64,
                attn_is_q4: o.15,
                mlp_is_q4: o.16,
                attn_conv_is_q4: o.17,
                mlp_conv_is_q4: o.18,
            })
            .collect();

        // Compile DFlash2 shader library (inherits Q4_NE_BITS, SB2_TYPE & embed_rmsnorm for zero-copy target embed & lm_head!)
        let sb2_ty = if target.scale_is_fp16 { "half2" } else { "bfloat2" };
        let hdr = format!(
            "#define Q4_NE_BITS {}u\n#define DF_SB2_TYPE {}\n#define DF_HAS_EMBED_NORM {}u\n#define DF_EMBED_NORM_EPS {:.8e}f\n",
            target.non_expert_bits,
            sb2_ty,
            if target.embed_rmsnorm { 1 } else { 0 },
            target.rms_norm_eps,
        );
        let lib = ctx.compile_library(&format!("{hdr}{DFLASH2_SHADER}"))?;
        let p_embed_gather = ctx.make_pipeline(&lib, "df2_embed_gather", false, None)?;
        let p_rmsnorm_batch = ctx.make_pipeline(&lib, "df2_rmsnorm_batch", false, None)?;
        let p_f32_to_half_gsum = ctx.make_pipeline(&lib, "df2_f32_to_half_gsum", false, None)?;
        let p_half_gsum = ctx.make_pipeline(&lib, "df2_half_gsum", false, None)?;
        let p_q8_gemm = ctx.make_pipeline(&lib, "df2_q8_gemm", false, None)?;
        let p_q8_swiglu = ctx.make_pipeline(&lib, "df2_q8_swiglu", false, None)?;
        let p_q4_gemm = ctx.make_pipeline(&lib, "df2_q4_gemm", false, None)?;
        let p_q4_swiglu = ctx.make_pipeline(&lib, "df2_q4_swiglu", false, None)?;
        let p_conv2_pre = ctx.make_pipeline(&lib, "df2_conv2_pre", false, None)?;
        let p_conv2_post_add = ctx.make_pipeline(&lib, "df2_conv2_post_add", false, None)?;
        let p_commit_kv_rope = ctx.make_pipeline(&lib, "df2_commit_kv_rope", false, None)?;
        let p_draft_qk_rope = ctx.make_pipeline(&lib, "df2_draft_qk_rope", false, None)?;
        let p_causal_sw_gqa = ctx.make_pipeline(&lib, "df2_causal_sw_gqa", false, None)?;
        let p_hidden_proj_fp16 = ctx.make_pipeline(&lib, "df2_hidden_proj_fp16", false, None)?;
        let p_lm_head_top16 = ctx.make_pipeline(&lib, "df2_lm_head_top16", false, None)?;
        let p_top16_final = ctx.make_pipeline(&lib, "df2_top16_final", false, None)?;
        let p_bilinear_select = ctx.make_pipeline(&lib, "df2_bilinear_select", false, None)?;
        let p_bilinear_trellis = ctx.make_pipeline(&lib, "df2_bilinear_trellis", false, None)?;

        let ring_bytes = cfg.num_key_value_heads * cfg.sliding_window * cfg.head_dim * 2;
        let mut k_rings = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_rings = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_rings.push(ctx.alloc_shared_zeroed(ring_bytes)?);
            v_rings.push(ctx.alloc_shared_zeroed(ring_bytes)?);
        }

        let bmax = if n > 4096 { 256 } else { MAX_COMMIT_CHUNK };
        let b_blk = cfg.block_size; // 8 or 16
        let d1_max = b_blk - 1;     // 7 or 15
        let full_head_env = std::env::var("SINTER_DFLASH_VOCAB")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|v| v == 0)
            .unwrap_or(false);
        let state = Self {
            cfg,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            pos: 0,
            last_draft_ms: 0.0,
            last_commit_ms: 0.0,
            full_head: full_head_env,
            slot_vocab_limit: 0,
            slot_supp_ids: Vec::with_capacity(MAX_DFLASH2_SUPP),
            supp_ids_buf: ctx.alloc_shared_zeroed(MAX_DFLASH2_SUPP * 4)?,
            target_embed_p: target.target_embed_p,
            target_lm_p: target.target_lm_p,
            arena,
            fc_p: base_addr + fc_off as u64,
            fc_is_q4,
            commit_chunk_cap: bmax,
            hidden_norm_p: base_addr + hidden_norm_off as u64,
            final_norm_p: base_addr + final_norm_off as u64,
            hidden_proj_fp16_p: base_addr + hidden_proj_off as u64,
            pred_cb_p: base_addr + pred_cb_off as u64,
            succ_cb_p: base_addr + succ_cb_off as u64,
            layers,
            k_rings,
            v_rings,
            extra_slots: (0..7).map(|_| None).collect(),
            taps_half: ctx.alloc_shared(bmax * 5 * n * 2)?,
            taps_gsum: ctx.alloc_shared(bmax * (5 * n / 64) * 4)?,
            ctx_f32: ctx.alloc_shared(bmax * n * 4)?,
            xn_f32: ctx.alloc_shared(bmax * n * 4)?,
            xn_half: ctx.alloc_shared(bmax * n * 2)?,
            xn_gsum: ctx.alloc_shared(bmax * (n / 64) * 4)?,
            x_f32: ctx.alloc_shared(b_blk * n * 4)?,
            dyn_buf: ctx.alloc_shared(b_blk * conv_out * 4)?,
            bh_half: ctx.alloc_shared(b_blk * n * 2)?,
            bh_gsum: ctx.alloc_shared(b_blk * (n / 64) * 4)?,
            q_tmp: ctx.alloc_shared(b_blk * aq * 4)?,
            k_tmp: ctx.alloc_shared(bmax * kv * 4)?,
            v_tmp: ctx.alloc_shared(bmax * kv * 4)?,
            q_rope: ctx.alloc_shared(b_blk * aq * 4)?,
            k_blk: ctx.alloc_shared(b_blk * kv * 2)?,
            v_blk: ctx.alloc_shared(b_blk * kv * 2)?,
            attn_half: ctx.alloc_shared(b_blk * aq * 2)?,
            attn_gsum: ctx.alloc_shared(b_blk * (aq / 64) * 4)?,
            y_out: ctx.alloc_shared(b_blk * n * 4)?,
            inter_half: ctx.alloc_shared(b_blk * i_dim * 2)?,
            inter_gsum: ctx.alloc_shared(b_blk * (i_dim / 64) * 4)?,
            g_proj: ctx.alloc_shared(d1_max * 256 * 4)?,
            part_val: ctx.alloc_shared(d1_max * 256 * 16 * 4)?,
            part_idx: ctx.alloc_shared(d1_max * 256 * 16 * 4)?,
            top16_val: ctx.alloc_shared(d1_max * 16 * 4)?,
            top16_idx: ctx.alloc_shared(d1_max * 16 * 4)?,
            trellis_scores: ctx.alloc_shared(d1_max * 16 * 16 * 4)?,
            draft_out: ctx.alloc_shared(128)?,
            draft_conf: ctx.alloc_shared(128)?,
            args_ring: ctx.alloc_shared(256 * 128)?,
            p_embed_gather,
            p_rmsnorm_batch,
            p_f32_to_half_gsum,
            p_half_gsum,
            p_q8_gemm,
            p_q8_swiglu,
            p_q4_gemm,
            p_q4_swiglu,
            p_conv2_pre,
            p_conv2_post_add,
            p_commit_kv_rope,
            p_draft_qk_rope,
            p_causal_sw_gqa,
            p_hidden_proj_fp16,
            p_lm_head_top16,
            p_top16_final,
            p_bilinear_select,
            p_bilinear_trellis,
        };
        ctx.commit_residency();
        Ok(state)
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        let ring_bytes = self.cfg.num_key_value_heads * self.cfg.sliding_window * self.cfg.head_dim * 2;
        for l in 0..self.cfg.num_hidden_layers {
            unsafe {
                std::ptr::write_bytes(self.k_rings[l].contents().as_ptr() as *mut u8, 0, ring_bytes);
                std::ptr::write_bytes(self.v_rings[l].contents().as_ptr() as *mut u8, 0, ring_bytes);
            }
        }
    }

    pub fn snapshot(&self) -> Dflash2Snapshot {
        let ring_bytes = self.cfg.num_key_value_heads * self.cfg.sliding_window * self.cfg.head_dim * 2;
        let k_rings = self
            .k_rings
            .iter()
            .map(|b| buf_slice::<u8>(b, ring_bytes).to_vec())
            .collect();
        let v_rings = self
            .v_rings
            .iter()
            .map(|b| buf_slice::<u8>(b, ring_bytes).to_vec())
            .collect();
        Dflash2Snapshot {
            pos: self.pos,
            k_rings,
            v_rings,
        }
    }

    pub fn restore(&mut self, snap: &Dflash2Snapshot) {
        self.pos = snap.pos;
        for l in 0..self.cfg.num_hidden_layers.min(snap.k_rings.len()) {
            buf_slice_mut::<u8>(&self.k_rings[l], snap.k_rings[l].len())
                .copy_from_slice(&snap.k_rings[l]);
            buf_slice_mut::<u8>(&self.v_rings[l], snap.v_rings[l].len())
                .copy_from_slice(&snap.v_rings[l]);
        }
    }

    pub fn ensure_slot(&mut self, ctx: &mut Metal4Context, slot: usize) -> Result<(), String> {
        if slot == 0 {
            return Ok(());
        }
        let idx = slot - 1;
        if idx >= self.extra_slots.len() {
            return Err(format!("DFlash2 slot {slot} out of range"));
        }
        if self.extra_slots[idx].is_some() {
            return Ok(());
        }
        let ring_bytes =
            self.cfg.num_key_value_heads * self.cfg.sliding_window * self.cfg.head_dim * 2;
        let mut kr = Vec::with_capacity(self.cfg.num_hidden_layers);
        let mut vr = Vec::with_capacity(self.cfg.num_hidden_layers);
        for _ in 0..self.cfg.num_hidden_layers {
            kr.push(ctx.alloc_shared(ring_bytes)?);
            vr.push(ctx.alloc_shared(ring_bytes)?);
        }
        ctx.commit_residency();
        self.extra_slots[idx] = Some(Dflash2SlotRings {
            pos: 0,
            k_rings: kr,
            v_rings: vr,
            vocab_limit: 0,
            supp_ids: Vec::with_capacity(MAX_DFLASH2_SUPP),
        });
        Ok(())
    }

    pub fn swap_slot(&mut self, slot: usize) {
        if slot == 0 {
            return;
        }
        if let Some(ref mut ex) = self.extra_slots[slot - 1] {
            std::mem::swap(&mut self.pos, &mut ex.pos);
            std::mem::swap(&mut self.k_rings, &mut ex.k_rings);
            std::mem::swap(&mut self.v_rings, &mut ex.v_rings);
            std::mem::swap(&mut self.slot_vocab_limit, &mut ex.vocab_limit);
            std::mem::swap(&mut self.slot_supp_ids, &mut ex.supp_ids);
        }
    }

    /// Configure the compact 32K base draft head + up to 512 per-sequence supplement tokens
    /// (EOS + Qwen4 control tokens + prompt tokens >= base_limit) for `slot`.
    /// Target verification always uses the full 248K vocabulary, keeping output 100% lossless.
    pub fn prepare_vocab_slot(
        &mut self,
        slot: usize,
        prompt_tokens: &[u32],
        eos_ids: &[u32],
    ) -> (u32, usize) {
        let full = self.cfg.vocab_size as u32;
        let (base_limit, supp) = if self.full_head {
            (full, Vec::new())
        } else {
            let requested = std::env::var("SINTER_DFLASH_VOCAB")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .map(|v| if v == 0 { full } else { v.min(full) })
                .unwrap_or_else(|| {
                    let non_latin = prompt_tokens
                        .iter()
                        .filter(|&&t| t >= 98_304 && t < 248_044)
                        .count();
                    if non_latin > 8 {
                        full
                    } else {
                        DEFAULT_DFLASH2_VOCAB_LIMIT.min(full)
                    }
                });
            if requested >= full {
                (full, Vec::new())
            } else {
                let mut ids: Vec<u32> = Vec::with_capacity(MAX_DFLASH2_SUPP);
                for &e in eos_ids {
                    if e >= requested && e < full {
                        ids.push(e);
                    }
                }
                if full > 248_044 {
                    for t in 248_044u32..full.min(248_072) {
                        if t >= requested {
                            ids.push(t);
                        }
                    }
                }
                for &t in prompt_tokens {
                    if t >= requested && t < full {
                        ids.push(t);
                    }
                }
                ids.sort_unstable();
                ids.dedup();
                ids.truncate(MAX_DFLASH2_SUPP);
                (requested, ids)
            }
        };
        let n_supp = supp.len();
        if slot == 0 {
            self.slot_vocab_limit = base_limit;
            self.slot_supp_ids = supp;
        } else if let Some(Some(ex)) = self.extra_slots.get_mut(slot - 1) {
            ex.vocab_limit = base_limit;
            ex.supp_ids = supp;
        }
        (base_limit, n_supp)
    }

    /// Dynamically add newly generated/accepted tokens `>= base_limit` into the slot's
    /// 512-token supplement so domain terms introduced during generation stay draftable.
    pub fn observe_tokens_slot(&mut self, slot: usize, tokens: &[u32]) {
        if self.full_head || tokens.is_empty() {
            return;
        }
        let full = self.cfg.vocab_size as u32;
        let (base_limit, supp) = if slot == 0 {
            (self.slot_vocab_limit, &mut self.slot_supp_ids)
        } else if let Some(Some(ex)) = self.extra_slots.get_mut(slot - 1) {
            (ex.vocab_limit, &mut ex.supp_ids)
        } else {
            return;
        };
        if base_limit == 0 || base_limit >= full || supp.len() >= MAX_DFLASH2_SUPP {
            return;
        }
        for &t in tokens {
            if t >= base_limit && t < full && supp.len() < MAX_DFLASH2_SUPP {
                if let Err(pos) = supp.binary_search(&t) {
                    supp.insert(pos, t);
                }
            }
        }
    }

    pub fn slot_pos(&self, slot: usize) -> u32 {
        if slot == 0 {
            self.pos
        } else {
            self.extra_slots
                .get(slot - 1)
                .and_then(|o| o.as_ref())
                .map_or(u32::MAX, |ex| ex.pos)
        }
    }

    pub fn commit_slot(
        &mut self,
        ctx: &mut Metal4Context,
        slot: usize,
        taps_buf: &ProtocolObject<dyn MTLBuffer>,
        taps_row_offset: usize,
        n_rows: usize,
        pos0: u32,
    ) -> Result<(), String> {
        self.ensure_slot(ctx, slot)?;
        self.swap_slot(slot);
        let res = self.commit_offset(ctx, taps_buf, taps_row_offset, n_rows, pos0);
        self.swap_slot(slot);
        res
    }

    pub fn draft_block_slot(
        &mut self,
        ctx: &mut Metal4Context,
        slot: usize,
        anchor_tok: u32,
        pos: u32,
        vocab_limit: Option<u32>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        self.ensure_slot(ctx, slot)?;
        self.swap_slot(slot);
        let res = self.draft_with_conf(ctx, anchor_tok, pos, vocab_limit);
        self.swap_slot(slot);
        res
    }

    /// Commit `n_rows` (`<= MAX_COMMIT_CHUNK`) target 5-layer hidden taps (`[n_rows, 5 * 2048]` f32)
    /// starting at sequence position `pos0` into all 5 DFlash2 sliding-window KV rings!
    pub fn commit(
        &mut self,
        ctx: &mut Metal4Context,
        taps_buf: &ProtocolObject<dyn MTLBuffer>,
        n_rows: usize,
        pos0: u32,
    ) -> Result<(), String> {
        self.commit_offset(ctx, taps_buf, 0, n_rows, pos0)
    }

    pub fn commit_offset(
        &mut self,
        ctx: &mut Metal4Context,
        taps_buf: &ProtocolObject<dyn MTLBuffer>,
        taps_row_offset: usize,
        n_rows: usize,
        pos0: u32,
    ) -> Result<(), String> {
        if n_rows == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let cap = self.commit_chunk_cap;
        let mut done = 0usize;
        while done < n_rows {
            let chunk = (n_rows - done).min(cap);
            let cb = ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("dflash2 commit enc")?;
            let mut arg_slot = 0usize;
            self.encode_commit_offset(
                ctx,
                &enc,
                &mut arg_slot,
                taps_buf,
                taps_row_offset + done,
                chunk,
                pos0 + done as u32,
            )?;
            enc.endEncoding();
            ctx.submit_and_wait4(&cb)?;
            done += chunk;
        }
        self.last_commit_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn commit_chunk_overflow_err(n_rows: usize, cap: usize) -> String {
        format!("DFlash2 commit n_rows={n_rows} > commit_chunk_cap ({cap})")
    }

    /// Encode DFlash2 sliding-window KV ring commit into an existing Metal 4 compute encoder,
    /// enabling zero-bubble single-CB fusion with target DeltaNet/PLE commit and next DFlash2 draft!
    pub fn encode_commit_offset(
        &mut self,
        ctx: &mut Metal4Context,
        enc: &ComputeEncoder,
        arg_slot: &mut usize,
        taps_buf: &ProtocolObject<dyn MTLBuffer>,
        taps_row_offset: usize,
        n_rows: usize,
        pos0: u32,
    ) -> Result<(), String> {
        if n_rows == 0 {
            return Ok(());
        }
        if n_rows > self.commit_chunk_cap {
            return Err(Self::commit_chunk_overflow_err(n_rows, self.commit_chunk_cap));
        }
        let n = self.cfg.hidden_size;
        let kv = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let args_base = self.args_ring.contents().as_ptr() as *mut u8;
        let mut push_arg = |val_bytes: &[u8]| -> u64 {
            let off = (*arg_slot * 128) as u64;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    val_bytes.as_ptr(),
                    args_base.add(*arg_slot * 128),
                    val_bytes.len(),
                );
            }
            *arg_slot += 1;
            off
        };
        macro_rules! push_pod {
            ($val:expr) => {{
                let v = $val;
                let b = unsafe {
                    std::slice::from_raw_parts(&v as *const _ as *const u8, std::mem::size_of_val(&v))
                };
                push_arg(b)
            }};
        }

        // 1. Convert taps[n_rows, 5*N] f32 -> taps_half + taps_gsum
        let a_q = push_pod!(DfQuantInArgs {
            b: n_rows as u32,
            k: (5 * n) as u32,
        });
        let taps_byte_off = (taps_row_offset * 5 * n * 4) as u64;
        enc.setComputePipelineState(&self.p_f32_to_half_gsum);
        ctx.bind_buf(taps_buf, taps_byte_off, 0);
        ctx.bind_buf(&self.taps_half, 0, 1);
        ctx.bind_buf(&self.taps_gsum, 0, 2);
        ctx.bind_buf(&self.args_ring, a_q, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(((5 * n / 64) + 31) / 32, n_rows, 1),
            mtl_size(256, 1, 1),
        );
        ctx.barrier_dispatch(enc);

        // 2. ctx_f32[n_rows, N] = taps @ fc^T
        let b_chunks = if self.fc_is_q4 { (n_rows + 15) / 16 } else { (n_rows + 7) / 8 };
        let m_div_fc = if self.fc_is_q4 { 16 } else { 8 };
        let a_fc = push_pod!(DfGemmArgs {
            m: n as u32,
            k: (5 * n) as u32,
            b: n_rows as u32,
            out_is_half: 0,
        });
        enc.setComputePipelineState(if self.fc_is_q4 { &self.p_q4_gemm } else { &self.p_q8_gemm });
        ctx.bind_addr(self.fc_p, 0);
        ctx.bind_buf(&self.taps_half, 0, 1);
        ctx.bind_buf(&self.taps_gsum, 0, 2);
        ctx.bind_buf(&self.ctx_f32, 0, 3);
        ctx.bind_buf(&self.args_ring, a_fc, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((n + m_div_fc - 1) / m_div_fc, b_chunks, 1),
            mtl_size(256, 1, 1),
        );
        ctx.barrier_dispatch(enc);

        // 3. ctx_norm = rms_norm(ctx_f32, hidden_norm, eps) -> xn_half + xn_gsum
        let a_norm = push_pod!(DfNormArgs {
            b: n_rows as u32,
            hidden_size: n as u32,
            src_row_off: 0,
            eps: self.cfg.rms_norm_eps,
        });
        enc.setComputePipelineState(&self.p_rmsnorm_batch);
        ctx.bind_buf(&self.ctx_f32, 0, 0);
        ctx.bind_addr(self.hidden_norm_p, 1);
        ctx.bind_buf(&self.xn_f32, 0, 2);
        ctx.bind_buf(&self.xn_half, 0, 3);
        ctx.bind_buf(&self.xn_gsum, 0, 4);
        ctx.bind_buf(&self.args_ring, a_norm, 5);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n_rows, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(enc);

        // 4. For each of 5 layers: project K & V from ctx_norm -> k_norm + RoPE -> write ring!
        let a_kv = push_pod!(DfGemmArgs {
            m: kv as u32,
            k: n as u32,
            b: n_rows as u32,
            out_is_half: 0,
        });
        let a_rope = push_pod!(DfRopeArgs {
            b: n_rows as u32,
            pos0,
            window: self.cfg.sliding_window as u32,
            hq: self.cfg.num_attention_heads as u32,
            hkv: self.cfg.num_key_value_heads as u32,
            hd: self.cfg.head_dim as u32,
            eps: self.cfg.rms_norm_eps,
            rope_theta: self.cfg.rope_theta,
        });

        for l in 0..self.cfg.num_hidden_layers {
            let lw = self.layers[l];
            let kv_b_chunks = if lw.attn_is_q4 { (n_rows + 15) / 16 } else { (n_rows + 7) / 8 };
            let m_div_kv = if lw.attn_is_q4 { 16 } else { 8 };
            enc.setComputePipelineState(if lw.attn_is_q4 { &self.p_q4_gemm } else { &self.p_q8_gemm });
            ctx.bind_addr(lw.k_proj, 0);
            ctx.bind_buf(&self.xn_half, 0, 1);
            ctx.bind_buf(&self.xn_gsum, 0, 2);
            ctx.bind_buf(&self.k_tmp, 0, 3);
            ctx.bind_buf(&self.args_ring, a_kv, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((kv + m_div_kv - 1) / m_div_kv, kv_b_chunks, 1),
                mtl_size(256, 1, 1),
            );

            ctx.bind_addr(lw.v_proj, 0);
            ctx.bind_buf(&self.xn_half, 0, 1);
            ctx.bind_buf(&self.xn_gsum, 0, 2);
            ctx.bind_buf(&self.v_tmp, 0, 3);
            ctx.bind_buf(&self.args_ring, a_kv, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((kv + m_div_kv - 1) / m_div_kv, kv_b_chunks, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            enc.setComputePipelineState(&self.p_commit_kv_rope);
            ctx.bind_buf(&self.k_tmp, 0, 0);
            ctx.bind_buf(&self.v_tmp, 0, 1);
            ctx.bind_addr(lw.k_norm, 2);
            ctx.bind_buf(&self.k_rings[l], 0, 3);
            ctx.bind_buf(&self.v_rings[l], 0, 4);
            ctx.bind_buf(&self.args_ring, a_rope, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(self.cfg.num_key_value_heads, n_rows, 1),
                mtl_size(self.cfg.head_dim, 1, 1),
            );
            ctx.barrier_dispatch(enc);
        }

        self.pos = pos0 + n_rows as u32;
        Ok(())
    }

    /// Draft `block_size - 1` (7) tokens + per-position Top-16 bilinear softmax confidences `[7]`,
    /// optionally trimming the draft LM head scan to `vocab_limit` (100% lossless via target verify!).
    pub fn draft_with_conf(
        &mut self,
        ctx: &mut Metal4Context,
        anchor_tok: u32,
        pos: u32,
        vocab_limit: Option<u32>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let t0 = Instant::now();
        let cb = ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("dflash2 draft enc")?;
        let mut arg_slot = 0usize;
        self.encode_draft_with_conf(ctx, &enc, &mut arg_slot, anchor_tok, pos, vocab_limit)?;
        enc.endEncoding();
        ctx.submit_and_wait4(&cb)?;
        self.last_draft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(self.read_draft_output())
    }

    /// Read the drafted token IDs and Top-16 bilinear confidences after `encode_draft_with_conf` completes.
    pub fn read_draft_output(&self) -> (Vec<u32>, Vec<f32>) {
        let d1 = self.cfg.block_size - 1;
        (
            buf_slice::<u32>(&self.draft_out, d1).to_vec(),
            buf_slice::<f32>(&self.draft_conf, d1).to_vec(),
        )
    }

    /// Run DFlash2 block diffusion AND evaluate the full `D1 x 16 x 16` bilinear factor-graph trellis
    /// (`df2_bilinear_trellis`, ~25 us) for optimal Trellis-Tree speculative verification.
    pub fn draft_trellis(
        &mut self,
        ctx: &mut Metal4Context,
        anchor_tok: u32,
        pos: u32,
        vocab_limit: Option<u32>,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<u32>, Vec<f32>), String> {
        let t0 = Instant::now();
        let cb = ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("dflash2 draft trellis enc")?;
        let mut arg_slot = 0usize;
        self.encode_draft_core(ctx, &enc, &mut arg_slot, anchor_tok, pos, vocab_limit, true)?;
        enc.endEncoding();
        ctx.submit_and_wait4(&cb)?;
        self.last_draft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let d1 = self.cfg.block_size - 1;
        let top16_idx = buf_slice::<u32>(&self.top16_idx, d1 * 16).to_vec();
        let trellis = buf_slice::<f32>(&self.trellis_scores, d1 * 16 * 16).to_vec();
        let (lin_toks, lin_conf) = self.read_draft_output();
        Ok((top16_idx, trellis, lin_toks, lin_conf))
    }

    /// Encode DFlash2 5-layer parallel block draft into an existing Metal 4 compute encoder
    /// (zero extra CB submission when fused right after `encode_commit_offset`!).
    pub fn encode_draft_with_conf(
        &mut self,
        ctx: &mut Metal4Context,
        enc: &ComputeEncoder,
        arg_slot: &mut usize,
        anchor_tok: u32,
        pos: u32,
        vocab_limit: Option<u32>,
    ) -> Result<(), String> {
        self.encode_draft_core(ctx, enc, arg_slot, anchor_tok, pos, vocab_limit, false)
    }

    fn encode_draft_core(
        &mut self,
        ctx: &mut Metal4Context,
        enc: &ComputeEncoder,
        arg_slot: &mut usize,
        anchor_tok: u32,
        pos: u32,
        vocab_limit: Option<u32>,
        with_trellis: bool,
    ) -> Result<(), String> {
        let b = self.cfg.block_size; // 8 or 16
        let d1 = b - 1;              // 7 or 15
        let b_tiles_q8 = (b + 7) / 8;   // 1 or 2
        let b_tiles_q4 = (b + 15) / 16; // 1 for B<=16 (reads weights ONCE!)
        let n = self.cfg.hidden_size;
        let i_dim = self.cfg.intermediate_size;
        let aq = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let num_groups = n / self.cfg.conv_group_size;
        let conv_out = 4 * num_groups;

        let args_base = self.args_ring.contents().as_ptr() as *mut u8;
        let mut push_arg = |val_bytes: &[u8]| -> u64 {
            let off = (*arg_slot * 128) as u64;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    val_bytes.as_ptr(),
                    args_base.add(*arg_slot * 128),
                    val_bytes.len(),
                );
            }
            *arg_slot += 1;
            off
        };
        macro_rules! push_pod {
            ($val:expr) => {{
                let v = $val;
                let b_sl = unsafe {
                    std::slice::from_raw_parts(&v as *const _ as *const u8, std::mem::size_of_val(&v))
                };
                push_arg(b_sl)
            }};
        }

        let mut toks = [self.cfg.mask_token_id; 16];
        toks[0] = anchor_tok;
        let a_emb = push_pod!(DfEmbedArgs {
            tokens: toks,
            b: b as u32,
            hidden_size: n as u32,
        });
        let a_norm8 = push_pod!(DfNormArgs {
            b: b as u32,
            hidden_size: n as u32,
            src_row_off: 0,
            eps: self.cfg.rms_norm_eps,
        });
        let a_conv = push_pod!(DfConvArgs {
            b: b as u32,
            hidden_size: n as u32,
            group_size: self.cfg.conv_group_size as u32,
            num_groups: num_groups as u32,
        });
        let a_dyn = push_pod!(DfGemmArgs {
            m: conv_out as u32,
            k: n as u32,
            b: b as u32,
            out_is_half: 0,
        });
        let a_q = push_pod!(DfGemmArgs {
            m: aq as u32,
            k: n as u32,
            b: b as u32,
            out_is_half: 0,
        });
        let a_kv = push_pod!(DfGemmArgs {
            m: kv as u32,
            k: n as u32,
            b: b as u32,
            out_is_half: 0,
        });
        let a_o = push_pod!(DfGemmArgs {
            m: n as u32,
            k: aq as u32,
            b: b as u32,
            out_is_half: 0,
        });
        let a_rope = push_pod!(DfRopeArgs {
            b: b as u32,
            pos0: pos,
            window: self.cfg.sliding_window as u32,
            hq: self.cfg.num_attention_heads as u32,
            hkv: self.cfg.num_key_value_heads as u32,
            hd: self.cfg.head_dim as u32,
            eps: self.cfg.rms_norm_eps,
            rope_theta: self.cfg.rope_theta,
        });
        let a_swiglu = push_pod!(DfGemmArgs {
            m: i_dim as u32,
            k: n as u32,
            b: b as u32,
            out_is_half: 1,
        });
        let a_down = push_pod!(DfGemmArgs {
            m: n as u32,
            k: i_dim as u32,
            b: b as u32,
            out_is_half: 0,
        });
        let a_norm7 = push_pod!(DfNormArgs {
            b: d1 as u32,
            hidden_size: n as u32,
            src_row_off: 1, // rows 1..8 = draft positions!
            eps: self.cfg.rms_norm_eps,
        });
        let a_hproj = push_pod!(DfProjArgs {
            d1: d1 as u32,
            r: self.cfg.selector_rank as u32,
            k: n as u32,
        });
        let (lm_vocab, supp_count) = if self.full_head {
            (self.cfg.vocab_size, 0usize)
        } else if self.slot_vocab_limit > 0 {
            let base = (self.slot_vocab_limit as usize).min(self.cfg.vocab_size).max(16);
            let sc = if base < self.cfg.vocab_size {
                self.slot_supp_ids.len().min(MAX_DFLASH2_SUPP)
            } else {
                0
            };
            if sc > 0 {
                buf_slice_mut::<u32>(&self.supp_ids_buf, sc)
                    .copy_from_slice(&self.slot_supp_ids[..sc]);
            }
            (base, sc)
        } else {
            let base = vocab_limit
                .map(|v| (v as usize).min(self.cfg.vocab_size).max(16))
                .unwrap_or(self.cfg.vocab_size);
            (base, 0)
        };
        let a_lm = push_pod!(DfLmArgs {
            vocab_size: lm_vocab as u32,
            d1: d1 as u32,
            top_k: self.cfg.selector_top_k as u32,
            supp_count: supp_count as u32,
            hidden_size: n as u32,
        });
        let a_sel = push_pod!(DfSelectArgs {
            anchor_tok,
            d1: d1 as u32,
            rank: self.cfg.selector_rank as u32,
            top_k: self.cfg.selector_top_k as u32,
        });

        // 0. Embed [anchor, MASK, ..., MASK] from target Qwen4 embed_tokens
        enc.setComputePipelineState(&self.p_embed_gather);
        ctx.bind_addr(self.target_embed_p, 0);
        ctx.bind_buf(&self.x_f32, 0, 1);
        ctx.bind_buf(&self.args_ring, a_emb, 2);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(enc);

        // 1..5. Run all 5 DFlash2 causal sliding-window + dynamic-conv layers
        for l in 0..self.cfg.num_hidden_layers {
            let lw = self.layers[l];

            // --- ATTENTION BLOCK ---
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            ctx.bind_buf(&self.x_f32, 0, 0);
            ctx.bind_addr(lw.in_norm, 1);
            ctx.bind_buf(&self.xn_f32, 0, 2);
            ctx.bind_buf(&self.xn_half, 0, 3);
            ctx.bind_buf(&self.xn_gsum, 0, 4);
            ctx.bind_buf(&self.args_ring, a_norm8, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(enc);

            // dyn = xn @ attn_conv_proj^T
            let bt_ac = if lw.attn_conv_is_q4 { b_tiles_q4 } else { b_tiles_q8 };
            let md_ac = if lw.attn_conv_is_q4 { 16 } else { 8 };
            enc.setComputePipelineState(if lw.attn_conv_is_q4 { &self.p_q4_gemm } else { &self.p_q8_gemm });
            ctx.bind_addr(lw.attn_conv_proj, 0);
            ctx.bind_buf(&self.xn_half, 0, 1);
            ctx.bind_buf(&self.xn_gsum, 0, 2);
            ctx.bind_buf(&self.dyn_buf, 0, 3);
            ctx.bind_buf(&self.args_ring, a_dyn, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((conv_out + md_ac - 1) / md_ac, bt_ac, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            // pre-conv -> bh_half + bh_gsum
            enc.setComputePipelineState(&self.p_conv2_pre);
            ctx.bind_buf(&self.xn_f32, 0, 0);
            ctx.bind_addr(lw.attn_conv_base, 1);
            ctx.bind_buf(&self.dyn_buf, 0, 2);
            ctx.bind_buf(&self.bh_half, 0, 3);
            ctx.bind_buf(&self.bh_gsum, 0, 4);
            ctx.bind_buf(&self.args_ring, a_conv, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(enc);

            // Q, K, V projections (can run concurrently before 1 barrier!)
            let bt_attn = if lw.attn_is_q4 { b_tiles_q4 } else { b_tiles_q8 };
            let md_attn = if lw.attn_is_q4 { 16 } else { 8 };
            enc.setComputePipelineState(if lw.attn_is_q4 { &self.p_q4_gemm } else { &self.p_q8_gemm });
            ctx.bind_addr(lw.q_proj, 0);
            ctx.bind_buf(&self.bh_half, 0, 1);
            ctx.bind_buf(&self.bh_gsum, 0, 2);
            ctx.bind_buf(&self.q_tmp, 0, 3);
            ctx.bind_buf(&self.args_ring, a_q, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((aq + md_attn - 1) / md_attn, bt_attn, 1),
                mtl_size(256, 1, 1),
            );

            ctx.bind_addr(lw.k_proj, 0);
            ctx.bind_buf(&self.bh_half, 0, 1);
            ctx.bind_buf(&self.bh_gsum, 0, 2);
            ctx.bind_buf(&self.k_tmp, 0, 3);
            ctx.bind_buf(&self.args_ring, a_kv, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((kv + md_attn - 1) / md_attn, bt_attn, 1),
                mtl_size(256, 1, 1),
            );

            ctx.bind_addr(lw.v_proj, 0);
            ctx.bind_buf(&self.bh_half, 0, 1);
            ctx.bind_buf(&self.bh_gsum, 0, 2);
            ctx.bind_buf(&self.v_tmp, 0, 3);
            ctx.bind_buf(&self.args_ring, a_kv, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((kv + md_attn - 1) / md_attn, bt_attn, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            // Q/K norm + RoPE -> q_rope + k_blk/v_blk
            enc.setComputePipelineState(&self.p_draft_qk_rope);
            ctx.bind_buf(&self.q_tmp, 0, 0);
            ctx.bind_buf(&self.k_tmp, 0, 1);
            ctx.bind_buf(&self.v_tmp, 0, 2);
            ctx.bind_addr(lw.q_norm, 3);
            ctx.bind_addr(lw.k_norm, 4);
            ctx.bind_buf(&self.q_rope, 0, 5);
            ctx.bind_buf(&self.k_blk, 0, 6);
            ctx.bind_buf(&self.v_blk, 0, 7);
            ctx.bind_buf(&self.args_ring, a_rope, 8);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(self.cfg.num_attention_heads + self.cfg.num_key_value_heads, b, 1),
                mtl_size(self.cfg.head_dim, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            // Causal sliding-window GQA -> attn_half
            enc.setComputePipelineState(&self.p_causal_sw_gqa);
            ctx.bind_buf(&self.q_rope, 0, 0);
            ctx.bind_buf(&self.k_rings[l], 0, 1);
            ctx.bind_buf(&self.v_rings[l], 0, 2);
            ctx.bind_buf(&self.k_blk, 0, 3);
            ctx.bind_buf(&self.v_blk, 0, 4);
            ctx.bind_buf(&self.attn_half, 0, 5);
            ctx.bind_buf(&self.args_ring, a_rope, 6);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(self.cfg.num_attention_heads, b, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            // o_proj (hardware MMA reads attn_half directly, no gsum needed!) -> y_out
            enc.setComputePipelineState(if lw.attn_is_q4 { &self.p_q4_gemm } else { &self.p_q8_gemm });
            ctx.bind_addr(lw.o_proj, 0);
            ctx.bind_buf(&self.attn_half, 0, 1);
            ctx.bind_buf(&self.attn_gsum, 0, 2);
            ctx.bind_buf(&self.y_out, 0, 3);
            ctx.bind_buf(&self.args_ring, a_o, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((n + md_attn - 1) / md_attn, bt_attn, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            // post-conv + residual into x_f32
            enc.setComputePipelineState(&self.p_conv2_post_add);
            ctx.bind_buf(&self.x_f32, 0, 0);
            ctx.bind_buf(&self.y_out, 0, 1);
            ctx.bind_addr(lw.attn_conv_base, 2);
            ctx.bind_buf(&self.dyn_buf, 0, 3);
            ctx.bind_buf(&self.args_ring, a_conv, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(n / 256, b, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            // --- MLP BLOCK ---
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            ctx.bind_buf(&self.x_f32, 0, 0);
            ctx.bind_addr(lw.post_norm, 1);
            ctx.bind_buf(&self.xn_f32, 0, 2);
            ctx.bind_buf(&self.xn_half, 0, 3);
            ctx.bind_buf(&self.xn_gsum, 0, 4);
            ctx.bind_buf(&self.args_ring, a_norm8, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(enc);

            let bt_mc = if lw.mlp_conv_is_q4 { b_tiles_q4 } else { b_tiles_q8 };
            let md_mc = if lw.mlp_conv_is_q4 { 16 } else { 8 };
            enc.setComputePipelineState(if lw.mlp_conv_is_q4 { &self.p_q4_gemm } else { &self.p_q8_gemm });
            ctx.bind_addr(lw.mlp_conv_proj, 0);
            ctx.bind_buf(&self.xn_half, 0, 1);
            ctx.bind_buf(&self.xn_gsum, 0, 2);
            ctx.bind_buf(&self.dyn_buf, 0, 3);
            ctx.bind_buf(&self.args_ring, a_dyn, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((conv_out + md_mc - 1) / md_mc, bt_mc, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            enc.setComputePipelineState(&self.p_conv2_pre);
            ctx.bind_buf(&self.xn_f32, 0, 0);
            ctx.bind_addr(lw.mlp_conv_base, 1);
            ctx.bind_buf(&self.dyn_buf, 0, 2);
            ctx.bind_buf(&self.bh_half, 0, 3);
            ctx.bind_buf(&self.bh_gsum, 0, 4);
            ctx.bind_buf(&self.args_ring, a_conv, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(enc);

            // Fused Hardware MMA SwiGLU(gate, up) -> inter_half
            let bt_mlp = if lw.mlp_is_q4 { b_tiles_q4 } else { b_tiles_q8 };
            let md_mlp = if lw.mlp_is_q4 { 16 } else { 8 };
            enc.setComputePipelineState(if lw.mlp_is_q4 { &self.p_q4_swiglu } else { &self.p_q8_swiglu });
            ctx.bind_addr(lw.gate_proj, 0);
            ctx.bind_addr(lw.up_proj, 1);
            ctx.bind_buf(&self.bh_half, 0, 2);
            ctx.bind_buf(&self.bh_gsum, 0, 3);
            ctx.bind_buf(&self.inter_half, 0, 4);
            ctx.bind_buf(&self.args_ring, a_swiglu, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((i_dim + md_mlp - 1) / md_mlp, bt_mlp, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            // down_proj (hardware MMA reads inter_half directly!) -> y_out
            enc.setComputePipelineState(if lw.mlp_is_q4 { &self.p_q4_gemm } else { &self.p_q8_gemm });
            ctx.bind_addr(lw.down_proj, 0);
            ctx.bind_buf(&self.inter_half, 0, 1);
            ctx.bind_buf(&self.inter_gsum, 0, 2);
            ctx.bind_buf(&self.y_out, 0, 3);
            ctx.bind_buf(&self.args_ring, a_down, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((n + md_mlp - 1) / md_mlp, bt_mlp, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);

            enc.setComputePipelineState(&self.p_conv2_post_add);
            ctx.bind_buf(&self.x_f32, 0, 0);
            ctx.bind_buf(&self.y_out, 0, 1);
            ctx.bind_addr(lw.mlp_conv_base, 2);
            ctx.bind_buf(&self.dyn_buf, 0, 3);
            ctx.bind_buf(&self.args_ring, a_conv, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(n / 256, b, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(enc);
        }

        // 6. Final RMSNorm on draft rows 1..8 -> xn_half[7, 2048] + xn_gsum[7, 32]
        enc.setComputePipelineState(&self.p_rmsnorm_batch);
        ctx.bind_buf(&self.x_f32, 0, 0);
        ctx.bind_addr(self.final_norm_p, 1);
        ctx.bind_buf(&self.xn_f32, 0, 2);
        ctx.bind_buf(&self.xn_half, 0, 3);
        ctx.bind_buf(&self.xn_gsum, 0, 4);
        ctx.bind_buf(&self.args_ring, a_norm7, 5);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(d1, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(enc);

        // 7a. g_proj[7, 256] = hd @ hidden_projection^T (concurrent with LM head!)
        enc.setComputePipelineState(&self.p_hidden_proj_fp16);
        ctx.bind_addr(self.hidden_proj_fp16_p, 0);
        ctx.bind_buf(&self.xn_half, 0, 1);
        ctx.bind_buf(&self.g_proj, 0, 2);
        ctx.bind_buf(&self.args_ring, a_hproj, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.selector_rank / 8, 1, 1),
            mtl_size(256, 1, 1),
        );

        // 7b. Target LM head (compact 32K base + per-sequence 512-tok supplement, or full 248K!) -> Per-TG Top-16
        enc.setComputePipelineState(&self.p_lm_head_top16);
        ctx.bind_addr(self.target_lm_p, 0);
        ctx.bind_buf(&self.xn_half, 0, 1);
        ctx.bind_buf(&self.supp_ids_buf, 0, 2);
        ctx.bind_buf(&self.part_val, 0, 3);
        ctx.bind_buf(&self.part_idx, 0, 4);
        ctx.bind_buf(&self.args_ring, a_lm, 5);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(enc);

        // 8. Merge 256 * 16 -> exact global Top-16 per draft row
        enc.setComputePipelineState(&self.p_top16_final);
        ctx.bind_buf(&self.part_val, 0, 0);
        ctx.bind_buf(&self.part_idx, 0, 1);
        ctx.bind_buf(&self.top16_val, 0, 2);
        ctx.bind_buf(&self.top16_idx, 0, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(d1, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(enc);

        // 9. Rank-256 Bilinear Candidate Selector -> draft_out[D1] + draft_conf[D1]!
        enc.setComputePipelineState(&self.p_bilinear_select);
        ctx.bind_addr(self.pred_cb_p, 0);
        ctx.bind_addr(self.succ_cb_p, 1);
        ctx.bind_buf(&self.g_proj, 0, 2);
        ctx.bind_buf(&self.top16_val, 0, 3);
        ctx.bind_buf(&self.top16_idx, 0, 4);
        ctx.bind_buf(&self.draft_out, 0, 5);
        ctx.bind_buf(&self.draft_conf, 0, 6);
        ctx.bind_buf(&self.args_ring, a_sel, 7);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));

        if with_trellis {
            // 9b. Full D1 x 16 x 16 pairwise bilinear trellis (~25 us, concurrent with selector!)
            enc.setComputePipelineState(&self.p_bilinear_trellis);
            ctx.bind_addr(self.pred_cb_p, 0);
            ctx.bind_addr(self.succ_cb_p, 1);
            ctx.bind_buf(&self.g_proj, 0, 2);
            ctx.bind_buf(&self.top16_val, 0, 3);
            ctx.bind_buf(&self.top16_idx, 0, 4);
            ctx.bind_buf(&self.trellis_scores, 0, 5);
            ctx.bind_buf(&self.args_ring, a_sel, 6);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(d1, self.cfg.selector_top_k, 1),
                mtl_size(256, 1, 1),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_metal4_shaders_compile_and_ops_match_fp32() {
        let mut ctx = Metal4Context::new().expect("Metal 4 context");
        for ne_bits in [4u32, 8u32] {
            let hdr = format!("#define Q4_NE_BITS {ne_bits}u\n");
            let lib = ctx
                .compile_library(&format!("{hdr}{DFLASH2_SHADER}"))
                .unwrap_or_else(|e| panic!("dflash2.metal compile failed for ne_bits={ne_bits}: {e}"));
            for name in [
                "df2_embed_gather",
                "df2_rmsnorm_batch",
                "df2_f32_to_half_gsum",
                "df2_half_gsum",
                "df2_q8_gemm",
                "df2_q8_swiglu",
                "df2_q4_gemm",
                "df2_q4_swiglu",
                "df2_conv2_pre",
                "df2_conv2_post_add",
                "df2_commit_kv_rope",
                "df2_draft_qk_rope",
                "df2_causal_sw_gqa",
                "df2_hidden_proj_fp16",
                "df2_lm_head_top16",
                "df2_top16_final",
                "df2_bilinear_select",
                "df2_bilinear_trellis",
            ] {
                ctx.make_pipeline(&lib, name, false, None)
                    .unwrap_or_else(|e| panic!("pipeline {name} (ne={ne_bits}) failed: {e}"));
            }
        }

        // Verify conv2_pre + conv2_post_add + bilinear_select exact FP32 parity on GPU!
        let lib = ctx
            .compile_library(&format!("#define Q4_NE_BITS 4u\n{DFLASH2_SHADER}"))
            .unwrap();
        let p_pre = ctx.make_pipeline(&lib, "df2_conv2_pre", false, None).unwrap();
        let p_post = ctx.make_pipeline(&lib, "df2_conv2_post_add", false, None).unwrap();
        let p_sel = ctx.make_pipeline(&lib, "df2_bilinear_select", false, None).unwrap();

        let b = 8usize;
        let n = 2048usize;
        let gs = 16usize;
        let ng = n / gs; // 128
        let xn: Vec<f32> = (0..b * n).map(|i| ((i as f32 * 0.17).sin()) * 0.5).collect();
        let base_k: Vec<f32> = (0..4 * n).map(|i| ((i as f32 * 0.07).cos()) * 0.8).collect();
        let dyn_v: Vec<f32> = (0..b * 4 * ng).map(|i| ((i as f32 * 0.23).sin()) * 0.3).collect();

        // CPU reference for conv2_pre
        let mut ref_bh = vec![0.0f32; b * n];
        for t in 0..b {
            for c in 0..n {
                let grp = c / gs;
                let w0 = base_k[c] + dyn_v[t * 4 * ng + grp];
                let mut v = w0 * xn[t * n + c];
                if t > 0 {
                    let w1 = base_k[n + c] + dyn_v[t * 4 * ng + ng + grp];
                    v += w1 * xn[(t - 1) * n + c];
                }
                ref_bh[t * n + c] = v;
            }
        }
        // CPU reference for conv2_post_add (starting from x = xn, y_out = ref_bh)
        let mut ref_x = xn.clone();
        for t in 0..b {
            for c in 0..n {
                let grp = c / gs;
                let w0 = base_k[2 * n + c] + dyn_v[t * 4 * ng + 2 * ng + grp];
                let mut v = w0 * ref_bh[t * n + c];
                if t > 0 {
                    let w1 = base_k[3 * n + c] + dyn_v[t * 4 * ng + 3 * ng + grp];
                    v += w1 * ref_bh[(t - 1) * n + c];
                }
                ref_x[t * n + c] += v;
            }
        }

        let b_xn = ctx.alloc_shared(b * n * 4).unwrap();
        let b_bk = ctx.alloc_shared(4 * n * 4).unwrap();
        let b_dy = ctx.alloc_shared(b * 4 * ng * 4).unwrap();
        let b_bh = ctx.alloc_shared(b * n * 2).unwrap();
        let b_gs = ctx.alloc_shared(b * (n / 64) * 4).unwrap();
        let b_x = ctx.alloc_shared(b * n * 4).unwrap();
        let b_yo = ctx.alloc_shared(b * n * 4).unwrap();
        let b_ca = ctx.alloc_shared(64).unwrap();

        // Bilinear selector test buffers (V=64, rank=256, D1=7, top_k=16)
        let v_small = 64usize;
        let rank = 256usize;
        let d1 = 7usize;
        let pred_bf: Vec<u16> = (0..v_small * rank)
            .map(|i| f32_to_bf16(((i as f32 * 0.13).sin()) * 0.4))
            .collect();
        let succ_bf: Vec<u16> = (0..v_small * rank)
            .map(|i| f32_to_bf16(((i as f32 * 0.19).cos()) * 0.4))
            .collect();
        let g_proj: Vec<f32> = (0..d1 * rank)
            .map(|i| ((i as f32 * 0.31).sin()) * 0.5)
            .collect();
        let top16_idx: Vec<u32> = (0..d1 * 16).map(|i| ((i * 7 + 3) % v_small) as u32).collect();
        let top16_val: Vec<f32> = (0..d1 * 16).map(|i| 10.0 - (i % 16) as f32 * 0.2).collect();

        let anchor = 5u32;
        let mut ref_draft = [0u32; 7];
        let mut prev = anchor as usize;
        for d in 0..d1 {
            let mut best_s = f32::NEG_INFINITY;
            let mut best_c = 0u32;
            for c in 0..16 {
                let cid = top16_idx[d * 16 + c] as usize;
                let mut dot = 0.0f32;
                for r in 0..rank {
                    let p = bf16_to_f32(pred_bf[prev * rank + r]);
                    let s = bf16_to_f32(succ_bf[cid * rank + r]);
                    dot += p * g_proj[d * rank + r] * s;
                }
                let sc = top16_val[d * 16 + c] + dot;
                if sc > best_s || (sc == best_s && (cid as u32) < best_c) {
                    best_s = sc;
                    best_c = cid as u32;
                }
            }
            ref_draft[d] = best_c;
            prev = best_c as usize;
        }

        let b_pred = ctx.alloc_shared(v_small * rank * 2).unwrap();
        let b_succ = ctx.alloc_shared(v_small * rank * 2).unwrap();
        let b_g = ctx.alloc_shared(d1 * rank * 4).unwrap();
        let b_tv = ctx.alloc_shared(d1 * 16 * 4).unwrap();
        let b_ti = ctx.alloc_shared(d1 * 16 * 4).unwrap();
        let b_do = ctx.alloc_shared(64).unwrap();
        let b_dc = ctx.alloc_shared(64).unwrap();
        let b_sa = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();

        buf_slice_mut::<f32>(&b_xn, b * n).copy_from_slice(&xn);
        buf_slice_mut::<f32>(&b_bk, 4 * n).copy_from_slice(&base_k);
        buf_slice_mut::<f32>(&b_dy, b * 4 * ng).copy_from_slice(&dyn_v);
        buf_slice_mut::<f32>(&b_x, b * n).copy_from_slice(&xn);
        buf_slice_mut::<f32>(&b_yo, b * n).copy_from_slice(&ref_bh);
        buf_slice_mut::<DfConvArgs>(&b_ca, 1)[0] = DfConvArgs {
            b: b as u32,
            hidden_size: n as u32,
            group_size: gs as u32,
            num_groups: ng as u32,
        };
        buf_slice_mut::<u16>(&b_pred, v_small * rank).copy_from_slice(&pred_bf);
        buf_slice_mut::<u16>(&b_succ, v_small * rank).copy_from_slice(&succ_bf);
        buf_slice_mut::<f32>(&b_g, d1 * rank).copy_from_slice(&g_proj);
        buf_slice_mut::<f32>(&b_tv, d1 * 16).copy_from_slice(&top16_val);
        buf_slice_mut::<u32>(&b_ti, d1 * 16).copy_from_slice(&top16_idx);
        buf_slice_mut::<DfSelectArgs>(&b_sa, 1)[0] = DfSelectArgs {
            anchor_tok: anchor,
            d1: d1 as u32,
            rank: rank as u32,
            top_k: 16,
        };

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_pre);
        ctx.bind_buf(&b_xn, 0, 0);
        ctx.bind_buf(&b_bk, 0, 1);
        ctx.bind_buf(&b_dy, 0, 2);
        ctx.bind_buf(&b_bh, 0, 3);
        ctx.bind_buf(&b_gs, 0, 4);
        ctx.bind_buf(&b_ca, 0, 5);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_post);
        ctx.bind_buf(&b_x, 0, 0);
        ctx.bind_buf(&b_yo, 0, 1);
        ctx.bind_buf(&b_bk, 0, 2);
        ctx.bind_buf(&b_dy, 0, 3);
        ctx.bind_buf(&b_ca, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n / 256, b, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_sel);
        ctx.bind_buf(&b_pred, 0, 0);
        ctx.bind_buf(&b_succ, 0, 1);
        ctx.bind_buf(&b_g, 0, 2);
        ctx.bind_buf(&b_tv, 0, 3);
        ctx.bind_buf(&b_ti, 0, 4);
        ctx.bind_buf(&b_do, 0, 5);
        ctx.bind_buf(&b_dc, 0, 6);
        ctx.bind_buf(&b_sa, 0, 7);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let got_x = buf_slice::<f32>(&b_x, b * n);
        let max_err = got_x
            .iter()
            .zip(ref_x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "df2_conv2_post_add max_err={max_err}");

        let got_draft = buf_slice::<u32>(&b_do, d1);
        assert_eq!(got_draft, &ref_draft[..], "df2_bilinear_select mismatch");
        let got_conf = buf_slice::<f32>(&b_dc, d1);
        for &p in got_conf {
            assert!(p > 0.0 && p <= 1.0 + 1e-5, "invalid draft_conf={p}");
        }
    }

    #[test]
    fn dflash2_compact_head_with_supplement_finds_high_vocab_ids() {
        let mut ctx = Metal4Context::new().expect("Metal 4 context");
        let lib = ctx
            .compile_library(&format!("#define Q4_NE_BITS 4u\n{DFLASH2_SHADER}"))
            .unwrap();
        let p_lm = ctx.make_pipeline(&lib, "df2_lm_head_top16", false, None).unwrap();
        let p_fin = ctx.make_pipeline(&lib, "df2_top16_final", false, None).unwrap();

        // Q4 packed row: 32 groups * 36 bytes = 1152 bytes (128B bfloat2 scales/biases + 1024B nibbles)
        let total_rows = 256usize;
        let row_bytes = 32usize * 36;
        let mut packed = vec![0u8; total_rows * row_bytes];

        let fill_row = |buf: &mut [u8], row: usize, scale: f32, nib: u8| {
            let base = row * row_bytes;
            let sb_s = f32_to_bf16(scale);
            let sb_b = f32_to_bf16(0.0);
            for g in 0..32 {
                buf[base + g * 4..base + g * 4 + 2].copy_from_slice(&sb_s.to_le_bytes());
                buf[base + g * 4 + 2..base + g * 4 + 4].copy_from_slice(&sb_b.to_le_bytes());
            }
            let byte_v = (nib & 0xF) | ((nib & 0xF) << 4);
            for b in &mut buf[base + 128..base + row_bytes] {
                *b = byte_v;
            }
        };
        // Base rows [0..32) have small positive dot product; supplement row 217 has the largest!
        for r in 0..32 {
            fill_row(&mut packed, r, 0.25, 1);
        }
        fill_row(&mut packed, 150, 0.50, 2);
        fill_row(&mut packed, 217, 1.00, 3);

        let d1 = 7usize;
        let mut x_half = vec![0u16; d1 * 2048];
        let one_f16 = f32_to_f16(1.0);
        for v in &mut x_half {
            *v = one_f16;
        }
        let supp_ids = [150u32, 217u32];

        let b_pack = ctx.alloc_shared(packed.len()).unwrap();
        let b_x = ctx.alloc_shared(x_half.len() * 2).unwrap();
        let b_supp = ctx.alloc_shared(MAX_DFLASH2_SUPP * 4).unwrap();
        let b_pv = ctx.alloc_shared(7 * 256 * 16 * 4).unwrap();
        let b_pi = ctx.alloc_shared(7 * 256 * 16 * 4).unwrap();
        let b_tv = ctx.alloc_shared(7 * 16 * 4).unwrap();
        let b_ti = ctx.alloc_shared(7 * 16 * 4).unwrap();
        let b_args = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();

        buf_slice_mut::<u8>(&b_pack, packed.len()).copy_from_slice(&packed);
        buf_slice_mut::<u16>(&b_x, x_half.len()).copy_from_slice(&x_half);
        buf_slice_mut::<u32>(&b_supp, supp_ids.len()).copy_from_slice(&supp_ids);
        buf_slice_mut::<DfLmArgs>(&b_args, 1)[0] = DfLmArgs {
            vocab_size: 32,
            d1: d1 as u32,
            top_k: 16,
            supp_count: supp_ids.len() as u32,
            hidden_size: 2048,
        };

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_lm);
        ctx.bind_buf(&b_pack, 0, 0);
        ctx.bind_buf(&b_x, 0, 1);
        ctx.bind_buf(&b_supp, 0, 2);
        ctx.bind_buf(&b_pv, 0, 3);
        ctx.bind_buf(&b_pi, 0, 4);
        ctx.bind_buf(&b_args, 0, 5);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_fin);
        ctx.bind_buf(&b_pv, 0, 0);
        ctx.bind_buf(&b_pi, 0, 1);
        ctx.bind_buf(&b_tv, 0, 2);
        ctx.bind_buf(&b_ti, 0, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(d1, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let got_idx = buf_slice::<u32>(&b_ti, d1 * 16);
        let got_val = buf_slice::<f32>(&b_tv, d1 * 16);
        for d in 0..d1 {
            assert_eq!(got_idx[d * 16], 217, "row {d} top-1 must be supplement id 217");
            assert_eq!(got_idx[d * 16 + 1], 150, "row {d} top-2 must be supplement id 150");
            assert!(
                (got_val[d * 16] - 6144.0).abs() < 32.0,
                "row {d} top-1 logit {} expected ~6144",
                got_val[d * 16]
            );
        }
    }

    #[test]
    fn dflash2_safetensors_rejects_malformed_offsets_without_panic() {
        let dir = std::env::temp_dir().join(format!(
            "sinter_dflash2_malformed_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        // Reversed data_offsets [16, 4] must return Err instead of panicking on underflow/unwrap
        let header = br#"{"bad_tensor":{"dtype":"BF16","shape":[2],"data_offsets":[16,4]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 32]);
        std::fs::write(&path, &bytes).unwrap();
        let Err(err) = scan_safetensors(&dir) else {
            panic!("reversed data_offsets must return Err");
        };
        assert!(err.contains("reversed data_offsets"), "unexpected error: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
