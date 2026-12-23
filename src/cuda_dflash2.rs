//! Native CUDA DFlash2 Block-Diffusion Speculative Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`).
//! Zero-copy reuse of target Qwen4 Q4 `embed_tokens` and `lm_head`, Q8 packed draft weights (~284 MB),
//! 5-layer causal sliding-window GQA (W=2048) + 2-tap grouped dynamic convolutions + Rank-256 bilinear selector.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::Value;

use crate::config::Qwen4Config;
use crate::cuda::{CudaBuffer, CudaContext, CudaFunction, CudaGraphExec, CudaModule};

const DFLASH2_CU_SRC: &str = include_str!("../shaders/dflash2.cu");
const MAX_COMMIT_CHUNK: usize = 128;
pub const DEFAULT_DFLASH2_VOCAB_LIMIT: u32 = 65_536;
pub const MAX_DFLASH2_SUPP: usize = 512;

#[derive(Clone, Debug)]
pub struct Dflash2CudaConfig {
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

impl Dflash2CudaConfig {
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

        let cfg = Self {
            hidden_size: u(&v, "hidden_size", 2048),
            vocab_size: u(&v, "vocab_size", 248_320),
            num_hidden_layers: u(&v, "num_hidden_layers", 5),
            intermediate_size: u(&v, "intermediate_size", 6144),
            num_attention_heads: u(&v, "num_attention_heads", 16),
            num_key_value_heads: u(&v, "num_key_value_heads", 2),
            head_dim: u(&v, "head_dim", 128),
            sliding_window: u(&v, "sliding_window", 2048),
            rope_theta: f(&v, "rope_theta", 10_000_000.0),
            rms_norm_eps: f(&v, "rms_norm_eps", 1e-6),
            block_size: u(df, "block_size", u(&v, "block_size", 8)),
            mask_token_id: u(df, "mask_token_id", 248_077) as u32,
            conv_group_size: u(df, "conv_group_size", 16),
            selector_rank: u(df, "selector_rank", 256),
            selector_top_k: u(df, "selector_top_k", 16),
            target_layer_ids,
        };
        if cfg.hidden_size % 256 != 0 {
            return Err(format!("DFlash2 hidden_size={} must be divisible by 256", cfg.hidden_size));
        }
        if cfg.block_size < 2 || cfg.block_size > 8 {
            return Err(format!("DFlash2 block_size={} out of 2..=8", cfg.block_size));
        }
        if cfg.head_dim != 128 {
            return Err(format!("DFlash2 head_dim={} not supported (expected 128)", cfg.head_dim));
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
#[derive(Clone, Copy, Default)]
struct DfDraftDynArgs {
    anchor_tok: u32,
    mask_tok: u32,
    pos0: u32,
    base_vocab: u32,
    supp_count: u32,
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
        let file_len = f
            .metadata()
            .map_err(|e| format!("metadata {}: {e}", path.display()))?
            .len();
        if file_len < 8 {
            return Err(format!("truncated safetensors header in {}", path.display()));
        }
        let mut hlen_b = [0u8; 8];
        f.read_exact(&mut hlen_b).map_err(|e| e.to_string())?;
        let hlen = u64::from_le_bytes(hlen_b);
        let data_start = 8u64
            .checked_add(hlen)
            .ok_or_else(|| format!("safetensors header length overflow in {}", path.display()))?;
        if data_start > file_len || hlen > 64 * 1024 * 1024 {
            return Err(format!(
                "invalid safetensors header length {hlen} (file_len={file_len}) in {}",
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
                if offs.len() != 2 {
                    return Err(format!("invalid data_offsets length for {k} in {}", path.display()));
                }
                let s = offs[0]
                    .as_u64()
                    .ok_or_else(|| format!("non-integer start offset for {k} in {}", path.display()))?;
                let e = offs[1]
                    .as_u64()
                    .ok_or_else(|| format!("non-integer end offset for {k} in {}", path.display()))?;
                let span = e
                    .checked_sub(s)
                    .ok_or_else(|| format!("reversed data_offsets [{s}, {e}] for {k} in {}", path.display()))?;
                let end_abs = data_start
                    .checked_add(e)
                    .ok_or_else(|| format!("offset overflow for {k} in {}", path.display()))?;
                if end_abs > file_len {
                    return Err(format!(
                        "tensor {k} range [{s}, {e}] exceeds file_len={file_len} in {}",
                        path.display()
                    ));
                }
                let len = usize::try_from(span)
                    .map_err(|_| format!("tensor {k} byte length overflows usize in {}", path.display()))?;
                map.insert(
                    k.clone(),
                    TensorEntry {
                        file: path.clone(),
                        data_start,
                        offset: s,
                        len,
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
    let e = map.get(name).ok_or_else(|| format!("Missing DFlash2 tensor `{name}`"))?;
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

/// Affine group-64 Q8 packing matching `df2_q8_gemm`:
/// Per row: `[n_groups * u32(bf16 scale | bf16 bias << 16)][K * u8]`, total `(K/64) * 68` bytes/row!
fn pack_matrix_to_q8(raw: &[u8], dtype: &str, rows: usize, k: usize) -> Result<Vec<u8>, String> {
    if k % 64 != 0 {
        return Err(format!("pack_matrix_to_q8 requires k%64==0, got k={k}"));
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
                            qdst[i] = ((vals[i] - b_eff) * inv_eff).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            });
        }
    });
    Ok(out)
}

#[derive(Clone, Copy)]
struct Dflash2LayerPtrs {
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
}

#[derive(Clone)]
pub struct Dflash2CudaSnapshot {
    pub pos: u32,
    pub k_rings: Vec<Vec<u8>>,
    pub v_rings: Vec<Vec<u8>>,
}

pub struct Dflash2CudaState {
    pub cfg: Dflash2CudaConfig,
    pub total_weight_bytes: usize,
    pub load_seconds: f64,
    pub pos: u32,
    pub last_draft_ms: f64,
    pub last_commit_ms: f64,
    pub full_head: bool,
    slot_vocab_limit: u32,
    slot_supp_ids: Vec<u32>,
    supp_ids_buf: CudaBuffer,

    // Target Qwen4 shared GPU Q4 pointers (zero-copy!)
    target_embed_w: u64,
    target_embed_sb: u64,
    target_lm_w: u64,
    target_lm_sb: u64,

    // Single contiguous VRAM arena for all DFlash2 weights
    _arena: CudaBuffer,
    fc_p: u64,
    hidden_norm_p: u64,
    final_norm_p: u64,
    hidden_proj_fp16_p: u64,
    pred_cb_p: u64,
    succ_cb_p: u64,
    layers: Vec<Dflash2LayerPtrs>,

    // 5-layer sliding-window FP16 KV rings
    k_rings: Vec<CudaBuffer>,
    v_rings: Vec<CudaBuffer>,

    // Scratch buffers
    taps_half: CudaBuffer,
    ctx_f32: CudaBuffer,
    xn_f32: CudaBuffer,
    xn_half: CudaBuffer,
    x_f32: CudaBuffer,
    dyn_buf: CudaBuffer,
    bh_half: CudaBuffer,
    q_tmp: CudaBuffer,
    k_tmp: CudaBuffer,
    v_tmp: CudaBuffer,
    q_rope: CudaBuffer,
    k_blk: CudaBuffer,
    v_blk: CudaBuffer,
    attn_half: CudaBuffer,
    y_out: CudaBuffer,
    inter_half: CudaBuffer,
    g_proj: CudaBuffer,
    part_val: CudaBuffer,
    part_idx: CudaBuffer,
    top16_val: CudaBuffer,
    top16_idx: CudaBuffer,
    draft_out: CudaBuffer,
    draft_conf: CudaBuffer,
    dyn_args_dev: CudaBuffer,
    draft_graph: Option<CudaGraphExec>,
    supp_dirty: bool,

    // Compiled CUDA module & kernels
    _module: CudaModule,
    f_embed_gather: CudaFunction,
    f_rmsnorm_batch: CudaFunction,
    f_f32_to_half: CudaFunction,
    f_q8_gemm: CudaFunction,
    f_q8_swiglu: CudaFunction,
    f_conv2_pre: CudaFunction,
    f_conv2_post_add: CudaFunction,
    f_commit_kv_rope: CudaFunction,
    f_draft_qk_rope: CudaFunction,
    f_causal_sw_gqa: CudaFunction,
    f_hidden_proj_fp16: CudaFunction,
    f_lm_head_top16: CudaFunction,
    f_lm_head_top16_mma: CudaFunction,
    f_top16_final: CudaFunction,
    f_bilinear_select: CudaFunction,
    use_lm_mma: bool,
}

impl Dflash2CudaState {
    pub fn load(
        ctx: &CudaContext,
        dflash_dir: &Path,
        target_cfg: &Qwen4Config,
        target_embed_q4: (u64, u64),
        target_lm_q4: (u64, u64),
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        ctx.make_current()?;
        let cfg = Dflash2CudaConfig::from_dir(dflash_dir)?;
        if cfg.vocab_size != target_cfg.vocab_size {
            return Err(format!(
                "DFlash2 vocab_size ({}) != target Qwen4 vocab_size ({})",
                cfg.vocab_size, target_cfg.vocab_size
            ));
        }

        let tensors = scan_safetensors(dflash_dir)?;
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
        let push_q8 = |buf: &mut Vec<u8>, name: &str, expect_m: usize, expect_k: usize| -> Result<usize, String> {
            let (raw, dt, sh) = read_tensor_bytes(&tensors, name)?;
            if sh.len() != 2 || sh[0] != expect_m || sh[1] != expect_k {
                return Err(format!("DFlash2 tensor `{name}` shape {sh:?} != [{expect_m}, {expect_k}]"));
            }
            let packed = pack_matrix_to_q8(&raw, &dt, expect_m, expect_k)?;
            Ok(push_bytes(buf, &packed))
        };

        let n = cfg.hidden_size;
        let i_dim = cfg.intermediate_size;
        let aq = cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let conv_out = 4 * (n / cfg.conv_group_size);

        let fc_off = push_q8(&mut staging, "fc.weight", n, 5 * n)?;
        let hidden_norm_off = push_f32(&mut staging, "hidden_norm.weight")?;
        let final_norm_off = push_f32(&mut staging, "norm.weight")?;

        let hidden_proj_off = {
            let (raw, dt, sh) = read_tensor_bytes(&tensors, "candidate_selector.hidden_projection.weight")?;
            if sh != vec![cfg.selector_rank, n] {
                return Err(format!("hidden_projection shape {sh:?} != [{}, {n}]", cfg.selector_rank));
            }
            let vals = decode_to_f32(&raw, &dt)?;
            let f16s: Vec<u16> = vals.iter().map(|&v| f32_to_f16(v)).collect();
            let bytes = unsafe { std::slice::from_raw_parts(f16s.as_ptr() as *const u8, f16s.len() * 2) };
            push_bytes(&mut staging, bytes)
        };
        let pred_cb_off = {
            let (raw, dt, sh) = read_tensor_bytes(&tensors, "candidate_selector.predecessor_codebook")?;
            if sh != vec![cfg.vocab_size, cfg.selector_rank] {
                return Err(format!("predecessor_codebook shape {sh:?} mismatch"));
            }
            if dt == "BF16" {
                push_bytes(&mut staging, &raw)
            } else {
                let vals = decode_to_f32(&raw, &dt)?;
                let bfs: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
                let bytes = unsafe { std::slice::from_raw_parts(bfs.as_ptr() as *const u8, bfs.len() * 2) };
                push_bytes(&mut staging, bytes)
            }
        };
        let succ_cb_off = {
            let (raw, dt, sh) = read_tensor_bytes(&tensors, "candidate_selector.successor_codebook")?;
            if sh != vec![cfg.vocab_size, cfg.selector_rank] {
                return Err(format!("successor_codebook shape {sh:?} mismatch"));
            }
            if dt == "BF16" {
                push_bytes(&mut staging, &raw)
            } else {
                let vals = decode_to_f32(&raw, &dt)?;
                let bfs: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
                let bytes = unsafe { std::slice::from_raw_parts(bfs.as_ptr() as *const u8, bfs.len() * 2) };
                push_bytes(&mut staging, bytes)
            }
        };

        let mut layer_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            layer_offs.push((
                push_f32(&mut staging, &format!("{p}.input_layernorm.weight"))?,
                push_f32(&mut staging, &format!("{p}.post_attention_layernorm.weight"))?,
                push_q8(&mut staging, &format!("{p}.self_attn.q_proj.weight"), aq, n)?,
                push_q8(&mut staging, &format!("{p}.self_attn.k_proj.weight"), kv, n)?,
                push_q8(&mut staging, &format!("{p}.self_attn.v_proj.weight"), kv, n)?,
                push_q8(&mut staging, &format!("{p}.self_attn.o_proj.weight"), n, aq)?,
                push_f32(&mut staging, &format!("{p}.self_attn.q_norm.weight"))?,
                push_f32(&mut staging, &format!("{p}.self_attn.k_norm.weight"))?,
                push_q8(&mut staging, &format!("{p}.mlp.gate_proj.weight"), i_dim, n)?,
                push_q8(&mut staging, &format!("{p}.mlp.up_proj.weight"), i_dim, n)?,
                push_q8(&mut staging, &format!("{p}.mlp.down_proj.weight"), n, i_dim)?,
                push_f32(&mut staging, &format!("{p}.attention_conv.base_kernel"))?,
                push_q8(&mut staging, &format!("{p}.attention_conv.kernel_projection.weight"), conv_out, n)?,
                push_f32(&mut staging, &format!("{p}.mlp_conv.base_kernel"))?,
                push_q8(&mut staging, &format!("{p}.mlp_conv.kernel_projection.weight"), conv_out, n)?,
            ));
        }

        let total_weight_bytes = staging.len();
        let arena = ctx.alloc_from_slice(&staging)?;
        drop(staging);
        let base_addr = arena.ptr;
        let layers: Vec<Dflash2LayerPtrs> = layer_offs
            .into_iter()
            .map(|o| Dflash2LayerPtrs {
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
            })
            .collect();

        let module = ctx.compile_cu("dflash2.cu", DFLASH2_CU_SRC, &[])?;
        let f_embed_gather = module.function("df2_embed_gather")?;
        let f_rmsnorm_batch = module.function("df2_rmsnorm_batch")?;
        let f_f32_to_half = module.function("df2_f32_to_half")?;
        let f_q8_gemm = module.function("df2_q8_gemm")?;
        let f_q8_swiglu = module.function("df2_q8_swiglu")?;
        let f_conv2_pre = module.function("df2_conv2_pre")?;
        let f_conv2_post_add = module.function("df2_conv2_post_add")?;
        let f_commit_kv_rope = module.function("df2_commit_kv_rope")?;
        let f_draft_qk_rope = module.function("df2_draft_qk_rope")?;
        let f_causal_sw_gqa = module.function("df2_causal_sw_gqa")?;
        let f_hidden_proj_fp16 = module.function("df2_hidden_proj_fp16")?;
        let f_lm_head_top16 = module.function("df2_lm_head_top16")?;
        let f_lm_head_top16_mma = module.function("df2_lm_head_top16_mma")?;
        let f_top16_final = module.function("df2_top16_final")?;
        let f_bilinear_select = module.function("df2_bilinear_select")?;
        let use_lm_mma = ctx.summary.compute_major >= 8;

        let ring_bytes = cfg.num_key_value_heads * cfg.sliding_window * cfg.head_dim * 2;
        let mut k_rings = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_rings = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_rings.push(ctx.alloc_zeros(ring_bytes)?);
            v_rings.push(ctx.alloc_zeros(ring_bytes)?);
        }

        let bmax = MAX_COMMIT_CHUNK;
        let full_head_env = std::env::var("SINTER_DFLASH_VOCAB")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|v| v == 0)
            .unwrap_or(false);

        let load_seconds = t0.elapsed().as_secs_f64();
        eprintln!(
            "[sinter-cuda] Loaded DFlash2 ({}L, H={}, W={}, B={}, taps={:?}) | {:.1} MB VRAM in {:.2}s",
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.sliding_window,
            cfg.block_size,
            cfg.target_layer_ids,
            total_weight_bytes as f64 / (1024.0 * 1024.0),
            load_seconds,
        );

        Ok(Self {
            cfg,
            total_weight_bytes,
            load_seconds,
            pos: 0,
            last_draft_ms: 0.0,
            last_commit_ms: 0.0,
            full_head: full_head_env,
            slot_vocab_limit: 0,
            slot_supp_ids: Vec::with_capacity(MAX_DFLASH2_SUPP),
            supp_ids_buf: ctx.alloc_zeros(MAX_DFLASH2_SUPP * 4)?,
            target_embed_w: target_embed_q4.0,
            target_embed_sb: target_embed_q4.1,
            target_lm_w: target_lm_q4.0,
            target_lm_sb: target_lm_q4.1,
            _arena: arena,
            fc_p: base_addr + fc_off as u64,
            hidden_norm_p: base_addr + hidden_norm_off as u64,
            final_norm_p: base_addr + final_norm_off as u64,
            hidden_proj_fp16_p: base_addr + hidden_proj_off as u64,
            pred_cb_p: base_addr + pred_cb_off as u64,
            succ_cb_p: base_addr + succ_cb_off as u64,
            layers,
            k_rings,
            v_rings,
            taps_half: ctx.alloc_zeros(bmax * 5 * n * 2)?,
            ctx_f32: ctx.alloc_zeros(bmax * n * 4)?,
            xn_f32: ctx.alloc_zeros(bmax * n * 4)?,
            xn_half: ctx.alloc_zeros(bmax * n * 2)?,
            x_f32: ctx.alloc_zeros(8 * n * 4)?,
            dyn_buf: ctx.alloc_zeros(8 * conv_out * 4)?,
            bh_half: ctx.alloc_zeros(8 * n * 2)?,
            q_tmp: ctx.alloc_zeros(8 * aq * 4)?,
            k_tmp: ctx.alloc_zeros(bmax * kv * 4)?,
            v_tmp: ctx.alloc_zeros(bmax * kv * 4)?,
            q_rope: ctx.alloc_zeros(8 * aq * 4)?,
            k_blk: ctx.alloc_zeros(8 * kv * 2)?,
            v_blk: ctx.alloc_zeros(8 * kv * 2)?,
            attn_half: ctx.alloc_zeros(8 * aq * 2)?,
            y_out: ctx.alloc_zeros(8 * n * 4)?,
            inter_half: ctx.alloc_zeros(8 * i_dim * 2)?,
            g_proj: ctx.alloc_zeros(7 * 256 * 4)?,
            part_val: ctx.alloc_zeros(7 * 256 * 16 * 4)?,
            part_idx: ctx.alloc_zeros(7 * 256 * 16 * 4)?,
            top16_val: ctx.alloc_zeros(7 * 16 * 4)?,
            top16_idx: ctx.alloc_zeros(7 * 16 * 4)?,
            draft_out: ctx.alloc_zeros(64)?,
            draft_conf: ctx.alloc_zeros(64)?,
            dyn_args_dev: ctx.alloc_zeros(std::mem::size_of::<DfDraftDynArgs>())?,
            draft_graph: None,
            supp_dirty: true,
            _module: module,
            f_embed_gather,
            f_rmsnorm_batch,
            f_f32_to_half,
            f_q8_gemm,
            f_q8_swiglu,
            f_conv2_pre,
            f_conv2_post_add,
            f_commit_kv_rope,
            f_draft_qk_rope,
            f_causal_sw_gqa,
            f_hidden_proj_fp16,
            f_lm_head_top16,
            f_lm_head_top16_mma,
            f_top16_final,
            f_bilinear_select,
            use_lm_mma,
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.pos = 0;
        let ring_bytes = self.cfg.num_key_value_heads * self.cfg.sliding_window * self.cfg.head_dim * 2;
        let z = vec![0u8; ring_bytes];
        for l in 0..self.cfg.num_hidden_layers {
            self.k_rings[l].copy_from_slice(&z)?;
            self.v_rings[l].copy_from_slice(&z)?;
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Result<Dflash2CudaSnapshot, String> {
        let ring_bytes = self.cfg.num_key_value_heads * self.cfg.sliding_window * self.cfg.head_dim * 2;
        let mut k_rings = Vec::with_capacity(self.cfg.num_hidden_layers);
        let mut v_rings = Vec::with_capacity(self.cfg.num_hidden_layers);
        for l in 0..self.cfg.num_hidden_layers {
            k_rings.push(self.k_rings[l].copy_to_vec::<u8>(ring_bytes)?);
            v_rings.push(self.v_rings[l].copy_to_vec::<u8>(ring_bytes)?);
        }
        Ok(Dflash2CudaSnapshot { pos: self.pos, k_rings, v_rings })
    }

    pub fn restore(&mut self, snap: &Dflash2CudaSnapshot) -> Result<(), String> {
        self.pos = snap.pos;
        for l in 0..self.cfg.num_hidden_layers.min(snap.k_rings.len()) {
            self.k_rings[l].copy_from_slice(&snap.k_rings[l])?;
            self.v_rings[l].copy_from_slice(&snap.v_rings[l])?;
        }
        Ok(())
    }

    pub fn prepare_vocab(&mut self, prompt_tokens: &[u32], eos_ids: &[u32]) -> (u32, usize) {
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
                    if non_latin > 8 { full } else { DEFAULT_DFLASH2_VOCAB_LIMIT.min(full) }
                });
            if requested >= full {
                (full, Vec::new())
            } else {
                let mut ids: Vec<u32> = Vec::with_capacity(MAX_DFLASH2_SUPP);
                for &e in eos_ids {
                    if e >= requested && e < full { ids.push(e); }
                }
                if full > 248_044 {
                    for t in 248_044u32..full.min(248_072) {
                        if t >= requested { ids.push(t); }
                    }
                }
                for &t in prompt_tokens {
                    if t >= requested && t < full { ids.push(t); }
                }
                ids.sort_unstable();
                ids.dedup();
                ids.truncate(MAX_DFLASH2_SUPP);
                (requested, ids)
            }
        };
        let n_supp = supp.len();
        self.slot_vocab_limit = base_limit;
        self.slot_supp_ids = supp;
        self.supp_dirty = true;
        (base_limit, n_supp)
    }

    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        if self.full_head || tokens.is_empty() {
            return;
        }
        let full = self.cfg.vocab_size as u32;
        if self.slot_vocab_limit == 0 || self.slot_vocab_limit >= full || self.slot_supp_ids.len() >= MAX_DFLASH2_SUPP {
            return;
        }
        for &t in tokens {
            if t >= self.slot_vocab_limit && t < full && self.slot_supp_ids.len() < MAX_DFLASH2_SUPP {
                if let Err(pos) = self.slot_supp_ids.binary_search(&t) {
                    self.slot_supp_ids.insert(pos, t);
                    self.supp_dirty = true;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_q8_gemm(
        &self,
        ctx: &CudaContext,
        w_ptr: u64,
        x_half_ptr: u64,
        out_ptr: u64,
        m: u32,
        k: u32,
        b: u32,
        out_is_half: u32,
    ) -> Result<(), String> {
        let mut wp = w_ptr;
        let mut xp = x_half_ptr;
        let mut op = out_ptr;
        let mut mm = m;
        let mut kk = k;
        let mut bb = b;
        let mut oih = out_is_half;
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut oih as *mut _ as *mut c_void,
        ];
        unsafe {
            self.f_q8_gemm.launch(ctx, ((m + 7) / 8, (b + 7) / 8, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Commit `n_rows` target 5-layer hidden taps (`[n_rows, 5 * H]` f32) into all 5 DFlash2 KV rings.
    pub fn commit_taps(
        &mut self,
        ctx: &CudaContext,
        taps_buf: &CudaBuffer,
        taps_row_offset: usize,
        n_rows: usize,
        pos0: u32,
    ) -> Result<(), String> {
        self.commit_taps_inner(ctx, taps_buf, taps_row_offset, n_rows, pos0, true)
    }

    /// Enqueue DFlash2 tap commit on the current CUDA stream without calling `ctx.synchronize()`.
    pub fn commit_taps_async(
        &mut self,
        ctx: &CudaContext,
        taps_buf: &CudaBuffer,
        taps_row_offset: usize,
        n_rows: usize,
        pos0: u32,
    ) -> Result<(), String> {
        self.commit_taps_inner(ctx, taps_buf, taps_row_offset, n_rows, pos0, false)
    }

    fn commit_taps_inner(
        &mut self,
        ctx: &CudaContext,
        taps_buf: &CudaBuffer,
        taps_row_offset: usize,
        n_rows: usize,
        pos0: u32,
        sync: bool,
    ) -> Result<(), String> {
        if n_rows == 0 {
            return Ok(());
        }
        ctx.make_current()?;
        let t0 = Instant::now();
        let n = self.cfg.hidden_size;
        let kv = self.cfg.num_key_value_heads * self.cfg.head_dim;

        let mut done = 0usize;
        while done < n_rows {
            let chunk = (n_rows - done).min(MAX_COMMIT_CHUNK);
            let cur_pos = pos0 + done as u32;
            let mut taps_p = taps_buf.ptr + ((taps_row_offset + done) * 5 * n * 4) as u64;
            let mut th_p = self.taps_half.ptr;
            let mut b_u = chunk as u32;
            let mut k5_u = (5 * n) as u32;
            let mut p_c = [
                &mut taps_p as *mut _ as *mut c_void,
                &mut th_p as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut k5_u as *mut _ as *mut c_void,
            ];
            unsafe { self.f_f32_to_half.launch(ctx, ((k5_u + 255) / 256, b_u, 1), (256, 1, 1), 0, &mut p_c)?; }

            // ctx_f32 = taps @ fc^T
            self.launch_q8_gemm(ctx, self.fc_p, self.taps_half.ptr, self.ctx_f32.ptr, n as u32, (5 * n) as u32, b_u, 0)?;

            // RMSNorm -> xn_half
            let mut cf_p = self.ctx_f32.ptr;
            let mut hn_p = self.hidden_norm_p;
            let mut xnf_p = self.xn_f32.ptr;
            let mut xnh_p = self.xn_half.ptr;
            let mut h_u = n as u32;
            let mut ro_u = 0u32;
            let mut eps = self.cfg.rms_norm_eps;
            let mut p_n = [
                &mut cf_p as *mut _ as *mut c_void,
                &mut hn_p as *mut _ as *mut c_void,
                &mut xnf_p as *mut _ as *mut c_void,
                &mut xnh_p as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut ro_u as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { self.f_rmsnorm_batch.launch(ctx, (b_u, 1, 1), (256, 1, 1), 0, &mut p_n)?; }

            // 5 layers: K, V projections + RoPE -> sliding-window rings
            for l in 0..self.cfg.num_hidden_layers {
                let lw = self.layers[l];
                self.launch_q8_gemm(ctx, lw.k_proj, self.xn_half.ptr, self.k_tmp.ptr, kv as u32, n as u32, b_u, 0)?;
                self.launch_q8_gemm(ctx, lw.v_proj, self.xn_half.ptr, self.v_tmp.ptr, kv as u32, n as u32, b_u, 0)?;

                let mut kt_p = self.k_tmp.ptr;
                let mut vt_p = self.v_tmp.ptr;
                let mut kn_p = lw.k_norm;
                let mut kr_p = self.k_rings[l].ptr;
                let mut vr_p = self.v_rings[l].ptr;
                let mut p0_u = cur_pos;
                let mut win_u = self.cfg.sliding_window as u32;
                let mut hkv_u = self.cfg.num_key_value_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut theta = self.cfg.rope_theta;
                let mut p_r = [
                    &mut kt_p as *mut _ as *mut c_void,
                    &mut vt_p as *mut _ as *mut c_void,
                    &mut kn_p as *mut _ as *mut c_void,
                    &mut kr_p as *mut _ as *mut c_void,
                    &mut vr_p as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut p0_u as *mut _ as *mut c_void,
                    &mut win_u as *mut _ as *mut c_void,
                    &mut hkv_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut theta as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.f_commit_kv_rope.launch(ctx, (hkv_u, b_u, 1), (hd_u, 1, 1), 0, &mut p_r)?;
                }
            }
            done += chunk;
        }

        if sync {
            ctx.synchronize()?;
        }
        self.pos = pos0 + n_rows as u32;
        self.last_commit_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn encode_draft_kernels(&self, ctx: &CudaContext) -> Result<(), String> {
        let b = self.cfg.block_size as u32;
        let d1 = (self.cfg.block_size - 1) as u32;
        let n = self.cfg.hidden_size as u32;
        let i_dim = self.cfg.intermediate_size as u32;
        let aq = (self.cfg.num_attention_heads * self.cfg.head_dim) as u32;
        let kv = (self.cfg.num_key_value_heads * self.cfg.head_dim) as u32;
        let gs = self.cfg.conv_group_size as u32;
        let ng = n / gs;
        let conv_out = 4 * ng;
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;

        // 0. Embed [anchor, MASK, ..., MASK] from target Qwen4 Q4 embed_tokens
        {
            let mut ew = self.target_embed_w;
            let mut esb = self.target_embed_sb;
            let mut xf = self.x_f32.ptr;
            let mut dyn_p = self.dyn_args_dev.ptr;
            let mut bb = b;
            let mut hh = n;
            let mut p_e = [
                &mut ew as *mut _ as *mut c_void,
                &mut esb as *mut _ as *mut c_void,
                &mut xf as *mut _ as *mut c_void,
                &mut dyn_p as *mut _ as *mut c_void,
                &mut bb as *mut _ as *mut c_void,
                &mut hh as *mut _ as *mut c_void,
            ];
            unsafe { self.f_embed_gather.launch(ctx, (b, 1, 1), (256, 1, 1), 0, &mut p_e)?; }
        }

        // 1..5. Run all 5 DFlash2 layers
        for l in 0..self.cfg.num_hidden_layers {
            let lw = self.layers[l];

            // --- ATTENTION BLOCK ---
            {
                let mut xf = self.x_f32.ptr;
                let mut nw = lw.in_norm;
                let mut xnf = self.xn_f32.ptr;
                let mut xnh = self.xn_half.ptr;
                let mut bb = b;
                let mut hh = n;
                let mut ro = 0u32;
                let mut ep = eps;
                let mut p_n = [
                    &mut xf as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut xnf as *mut _ as *mut c_void,
                    &mut xnh as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                    &mut ro as *mut _ as *mut c_void,
                    &mut ep as *mut _ as *mut c_void,
                ];
                unsafe { self.f_rmsnorm_batch.launch(ctx, (b, 1, 1), (256, 1, 1), 0, &mut p_n)?; }
            }
            self.launch_q8_gemm(ctx, lw.attn_conv_proj, self.xn_half.ptr, self.dyn_buf.ptr, conv_out, n, b, 0)?;
            {
                let mut xnf = self.xn_f32.ptr;
                let mut bk = lw.attn_conv_base;
                let mut dy = self.dyn_buf.ptr;
                let mut bh = self.bh_half.ptr;
                let mut bb = b;
                let mut hh = n;
                let mut gsu = gs;
                let mut ngu = ng;
                let mut p_pre = [
                    &mut xnf as *mut _ as *mut c_void,
                    &mut bk as *mut _ as *mut c_void,
                    &mut dy as *mut _ as *mut c_void,
                    &mut bh as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                    &mut gsu as *mut _ as *mut c_void,
                    &mut ngu as *mut _ as *mut c_void,
                ];
                unsafe { self.f_conv2_pre.launch(ctx, ((n + 255) / 256, b, 1), (256, 1, 1), 0, &mut p_pre)?; }
            }

            self.launch_q8_gemm(ctx, lw.q_proj, self.bh_half.ptr, self.q_tmp.ptr, aq, n, b, 0)?;
            self.launch_q8_gemm(ctx, lw.k_proj, self.bh_half.ptr, self.k_tmp.ptr, kv, n, b, 0)?;
            self.launch_q8_gemm(ctx, lw.v_proj, self.bh_half.ptr, self.v_tmp.ptr, kv, n, b, 0)?;

            {
                let mut qt = self.q_tmp.ptr;
                let mut kt = self.k_tmp.ptr;
                let mut vt = self.v_tmp.ptr;
                let mut qn = lw.q_norm;
                let mut kn = lw.k_norm;
                let mut qr = self.q_rope.ptr;
                let mut kb = self.k_blk.ptr;
                let mut vb = self.v_blk.ptr;
                let mut dyn_p = self.dyn_args_dev.ptr;
                let mut bb = b;
                let mut hq = self.cfg.num_attention_heads as u32;
                let mut hkv = self.cfg.num_key_value_heads as u32;
                let mut hd = self.cfg.head_dim as u32;
                let mut ep = eps;
                let mut th = theta;
                let mut p_rk = [
                    &mut qt as *mut _ as *mut c_void,
                    &mut kt as *mut _ as *mut c_void,
                    &mut vt as *mut _ as *mut c_void,
                    &mut qn as *mut _ as *mut c_void,
                    &mut kn as *mut _ as *mut c_void,
                    &mut qr as *mut _ as *mut c_void,
                    &mut kb as *mut _ as *mut c_void,
                    &mut vb as *mut _ as *mut c_void,
                    &mut dyn_p as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut hq as *mut _ as *mut c_void,
                    &mut hkv as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut ep as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                ];
                unsafe { self.f_draft_qk_rope.launch(ctx, (hq + hkv, b, 1), (hd, 1, 1), 0, &mut p_rk)?; }
            }

            {
                let mut qr = self.q_rope.ptr;
                let mut kr = self.k_rings[l].ptr;
                let mut vr = self.v_rings[l].ptr;
                let mut kb = self.k_blk.ptr;
                let mut vb = self.v_blk.ptr;
                let mut ao = self.attn_half.ptr;
                let mut dyn_p = self.dyn_args_dev.ptr;
                let mut bb = b;
                let mut win = self.cfg.sliding_window as u32;
                let mut hq = self.cfg.num_attention_heads as u32;
                let mut hkv = self.cfg.num_key_value_heads as u32;
                let mut hd = self.cfg.head_dim as u32;
                let mut p_gqa = [
                    &mut qr as *mut _ as *mut c_void,
                    &mut kr as *mut _ as *mut c_void,
                    &mut vr as *mut _ as *mut c_void,
                    &mut kb as *mut _ as *mut c_void,
                    &mut vb as *mut _ as *mut c_void,
                    &mut ao as *mut _ as *mut c_void,
                    &mut dyn_p as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut win as *mut _ as *mut c_void,
                    &mut hq as *mut _ as *mut c_void,
                    &mut hkv as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                ];
                unsafe { self.f_causal_sw_gqa.launch(ctx, (hq, b, 1), (256, 1, 1), 0, &mut p_gqa)?; }
            }

            self.launch_q8_gemm(ctx, lw.o_proj, self.attn_half.ptr, self.y_out.ptr, n, aq, b, 0)?;

            {
                let mut xf = self.x_f32.ptr;
                let mut yo = self.y_out.ptr;
                let mut bk = lw.attn_conv_base;
                let mut dy = self.dyn_buf.ptr;
                let mut bb = b;
                let mut hh = n;
                let mut gsu = gs;
                let mut ngu = ng;
                let mut p_post = [
                    &mut xf as *mut _ as *mut c_void,
                    &mut yo as *mut _ as *mut c_void,
                    &mut bk as *mut _ as *mut c_void,
                    &mut dy as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                    &mut gsu as *mut _ as *mut c_void,
                    &mut ngu as *mut _ as *mut c_void,
                ];
                unsafe { self.f_conv2_post_add.launch(ctx, ((n + 255) / 256, b, 1), (256, 1, 1), 0, &mut p_post)?; }
            }

            // --- MLP BLOCK ---
            {
                let mut xf = self.x_f32.ptr;
                let mut nw = lw.post_norm;
                let mut xnf = self.xn_f32.ptr;
                let mut xnh = self.xn_half.ptr;
                let mut bb = b;
                let mut hh = n;
                let mut ro = 0u32;
                let mut ep = eps;
                let mut p_n = [
                    &mut xf as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut xnf as *mut _ as *mut c_void,
                    &mut xnh as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                    &mut ro as *mut _ as *mut c_void,
                    &mut ep as *mut _ as *mut c_void,
                ];
                unsafe { self.f_rmsnorm_batch.launch(ctx, (b, 1, 1), (256, 1, 1), 0, &mut p_n)?; }
            }
            self.launch_q8_gemm(ctx, lw.mlp_conv_proj, self.xn_half.ptr, self.dyn_buf.ptr, conv_out, n, b, 0)?;
            {
                let mut xnf = self.xn_f32.ptr;
                let mut bk = lw.mlp_conv_base;
                let mut dy = self.dyn_buf.ptr;
                let mut bh = self.bh_half.ptr;
                let mut bb = b;
                let mut hh = n;
                let mut gsu = gs;
                let mut ngu = ng;
                let mut p_pre = [
                    &mut xnf as *mut _ as *mut c_void,
                    &mut bk as *mut _ as *mut c_void,
                    &mut dy as *mut _ as *mut c_void,
                    &mut bh as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                    &mut gsu as *mut _ as *mut c_void,
                    &mut ngu as *mut _ as *mut c_void,
                ];
                unsafe { self.f_conv2_pre.launch(ctx, ((n + 255) / 256, b, 1), (256, 1, 1), 0, &mut p_pre)?; }
            }
            {
                let mut gp = lw.gate_proj;
                let mut up = lw.up_proj;
                let mut bh = self.bh_half.ptr;
                let mut ih = self.inter_half.ptr;
                let mut mm = i_dim;
                let mut kk = n;
                let mut bb = b;
                let mut p_sw = [
                    &mut gp as *mut _ as *mut c_void,
                    &mut up as *mut _ as *mut c_void,
                    &mut bh as *mut _ as *mut c_void,
                    &mut ih as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                    &mut kk as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                ];
                unsafe { self.f_q8_swiglu.launch(ctx, ((i_dim + 7) / 8, 1, 1), (256, 1, 1), 0, &mut p_sw)?; }
            }
            self.launch_q8_gemm(ctx, lw.down_proj, self.inter_half.ptr, self.y_out.ptr, n, i_dim, b, 0)?;
            {
                let mut xf = self.x_f32.ptr;
                let mut yo = self.y_out.ptr;
                let mut bk = lw.mlp_conv_base;
                let mut dy = self.dyn_buf.ptr;
                let mut bb = b;
                let mut hh = n;
                let mut gsu = gs;
                let mut ngu = ng;
                let mut p_post = [
                    &mut xf as *mut _ as *mut c_void,
                    &mut yo as *mut _ as *mut c_void,
                    &mut bk as *mut _ as *mut c_void,
                    &mut dy as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                    &mut gsu as *mut _ as *mut c_void,
                    &mut ngu as *mut _ as *mut c_void,
                ];
                unsafe { self.f_conv2_post_add.launch(ctx, ((n + 255) / 256, b, 1), (256, 1, 1), 0, &mut p_post)?; }
            }
        }

        // 6. Final RMSNorm on draft rows 1..B -> xn_half[D1, H]
        {
            let mut xf = self.x_f32.ptr;
            let mut fnw = self.final_norm_p;
            let mut xnf = self.xn_f32.ptr;
            let mut xnh = self.xn_half.ptr;
            let mut bb = d1;
            let mut hh = n;
            let mut ro = 1u32;
            let mut ep = eps;
            let mut p_n = [
                &mut xf as *mut _ as *mut c_void,
                &mut fnw as *mut _ as *mut c_void,
                &mut xnf as *mut _ as *mut c_void,
                &mut xnh as *mut _ as *mut c_void,
                &mut bb as *mut _ as *mut c_void,
                &mut hh as *mut _ as *mut c_void,
                &mut ro as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
            ];
            unsafe { self.f_rmsnorm_batch.launch(ctx, (d1, 1, 1), (256, 1, 1), 0, &mut p_n)?; }
        }

        // 7a. g_proj[D1, R] = xn_half @ hidden_projection^T
        {
            let mut wp = self.hidden_proj_fp16_p;
            let mut xnh = self.xn_half.ptr;
            let mut gp = self.g_proj.ptr;
            let mut d1_u = d1;
            let mut r_u = self.cfg.selector_rank as u32;
            let mut k_u = n;
            let mut p_hp = [
                &mut wp as *mut _ as *mut c_void,
                &mut xnh as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut d1_u as *mut _ as *mut c_void,
                &mut r_u as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
            ];
            unsafe { self.f_hidden_proj_fp16.launch(ctx, ((r_u + 7) / 8, 1, 1), (256, 1, 1), 0, &mut p_hp)?; }
        }

        // 7b. Target Q4 LM head -> per-block Top-16
        {
            let mut lw = self.target_lm_w;
            let mut lsb = self.target_lm_sb;
            let mut xnh = self.xn_half.ptr;
            let mut sp = self.supp_ids_buf.ptr;
            let mut pv = self.part_val.ptr;
            let mut pi = self.part_idx.ptr;
            let mut dyn_p = self.dyn_args_dev.ptr;
            let mut d1_u = d1;
            let mut k_u = n;
            let mut p_lm = [
                &mut lw as *mut _ as *mut c_void,
                &mut lsb as *mut _ as *mut c_void,
                &mut xnh as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut dyn_p as *mut _ as *mut c_void,
                &mut d1_u as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
            ];
            if self.use_lm_mma {
                unsafe { self.f_lm_head_top16_mma.launch(ctx, (256, 1, 1), (64, 1, 1), 0, &mut p_lm)?; }
            } else {
                unsafe { self.f_lm_head_top16.launch(ctx, (256, 1, 1), (256, 1, 1), 0, &mut p_lm)?; }
            }
        }

        // 8. Global Top-16 merge
        {
            let mut pv = self.part_val.ptr;
            let mut pi = self.part_idx.ptr;
            let mut tv = self.top16_val.ptr;
            let mut ti = self.top16_idx.ptr;
            let mut p_f = [
                &mut pv as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut tv as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
            ];
            unsafe { self.f_top16_final.launch(ctx, (d1, 1, 1), (256, 1, 1), 0, &mut p_f)?; }
        }

        // 9. Rank-256 Bilinear Candidate Selector
        {
            let mut pcb = self.pred_cb_p;
            let mut scb = self.succ_cb_p;
            let mut gp = self.g_proj.ptr;
            let mut tv = self.top16_val.ptr;
            let mut ti = self.top16_idx.ptr;
            let mut do_p = self.draft_out.ptr;
            let mut dc_p = self.draft_conf.ptr;
            let mut dyn_p = self.dyn_args_dev.ptr;
            let mut d1_u = d1;
            let mut r_u = self.cfg.selector_rank as u32;
            let mut tk_u = self.cfg.selector_top_k as u32;
            let mut p_sel = [
                &mut pcb as *mut _ as *mut c_void,
                &mut scb as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut tv as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
                &mut do_p as *mut _ as *mut c_void,
                &mut dc_p as *mut _ as *mut c_void,
                &mut dyn_p as *mut _ as *mut c_void,
                &mut d1_u as *mut _ as *mut c_void,
                &mut r_u as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
            ];
            unsafe { self.f_bilinear_select.launch(ctx, (1, 1, 1), (256, 1, 1), 0, &mut p_sel)?; }
        }
        Ok(())
    }

    /// Draft `block_size - 1` (7) tokens + Top-16 bilinear softmax confidences `[7]`
    /// using a single replayed CUDA Graph across all 5 DFlash2 layers + Top-16 LM head + selector!
    pub fn draft_with_conf(
        &mut self,
        ctx: &CudaContext,
        anchor_tok: u32,
        pos: u32,
        vocab_limit: Option<u32>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        ctx.make_current()?;
        let t0 = Instant::now();
        let d1 = self.cfg.block_size - 1;

        let (lm_vocab, supp_count) = if self.full_head {
            (self.cfg.vocab_size, 0usize)
        } else if self.slot_vocab_limit > 0 {
            let base = (self.slot_vocab_limit as usize).min(self.cfg.vocab_size).max(16);
            let sc = if base < self.cfg.vocab_size { self.slot_supp_ids.len().min(MAX_DFLASH2_SUPP) } else { 0 };
            if sc > 0 && self.supp_dirty {
                self.supp_ids_buf.copy_from_slice(&self.slot_supp_ids[..sc])?;
                self.supp_dirty = false;
            }
            (base, sc)
        } else {
            let base = vocab_limit
                .map(|v| (v as usize).min(self.cfg.vocab_size).max(16))
                .unwrap_or(self.cfg.vocab_size);
            (base, 0)
        };

        let dyn_args = DfDraftDynArgs {
            anchor_tok,
            mask_tok: self.cfg.mask_token_id,
            pos0: pos,
            base_vocab: lm_vocab as u32,
            supp_count: supp_count as u32,
        };
        self.dyn_args_dev.copy_from_slice(&[dyn_args])?;

        if self.draft_graph.is_none() {
            let g = ctx.capture_graph(|| self.encode_draft_kernels(ctx))?;
            self.draft_graph = Some(g);
        }
        let graph = self
            .draft_graph
            .as_ref()
            .ok_or_else(|| "CUDA DFlash2 draft graph missing after capture".to_string())?;
        ctx.launch_graph(graph)?;
        ctx.synchronize()?;
        self.last_draft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let toks = self.draft_out.copy_to_vec::<u32>(d1)?;
        let confs = self.draft_conf.copy_to_vec::<f32>(d1)?;
        Ok((toks, confs))
    }
}

/// Synthetic CUDA DFlash2 kernel parity verification (compiles `dflash2.cu` via NVRTC and checks
/// Q8 GEMM, 2-tap dynamic conv pre/post, and Rank-256 bilinear candidate selector against CPU FP32!).
pub fn verify_dflash2_cuda_parity() -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    let module = ctx.compile_cu("dflash2_parity.cu", DFLASH2_CU_SRC, &[])?;
    let f_pre = module.function("df2_conv2_pre")?;
    let f_post = module.function("df2_conv2_post_add")?;
    let f_gemm = module.function("df2_q8_gemm")?;
    let f_sel = module.function("df2_bilinear_select")?;

    // 1. Dynamic 2-tap grouped conv pre + post parity
    let b = 8usize;
    let n = 2048usize;
    let gs = 16usize;
    let ng = n / gs;
    let xn: Vec<f32> = (0..b * n).map(|i| (i as f32 * 0.17).sin() * 0.5).collect();
    let base_k: Vec<f32> = (0..4 * n).map(|i| (i as f32 * 0.07).cos() * 0.8).collect();
    let dyn_v: Vec<f32> = (0..b * 4 * ng).map(|i| (i as f32 * 0.23).sin() * 0.3).collect();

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

    let b_xn = ctx.alloc_from_slice(&xn)?;
    let b_bk = ctx.alloc_from_slice(&base_k)?;
    let b_dy = ctx.alloc_from_slice(&dyn_v)?;
    let b_bh_h = ctx.alloc_zeros(b * n * 2)?;
    let b_bh_f = ctx.alloc_from_slice(&ref_bh)?;
    let b_x_out = ctx.alloc_from_slice(&xn)?;
    {
        let mut p_xn = b_xn.ptr;
        let mut p_bk = b_bk.ptr;
        let mut p_dy = b_dy.ptr;
        let mut p_bh = b_bh_h.ptr;
        let mut bu = b as u32;
        let mut nu = n as u32;
        let mut gsu = gs as u32;
        let mut ngu = ng as u32;
        let mut params = [
            &mut p_xn as *mut _ as *mut c_void,
            &mut p_bk as *mut _ as *mut c_void,
            &mut p_dy as *mut _ as *mut c_void,
            &mut p_bh as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut gsu as *mut _ as *mut c_void,
            &mut ngu as *mut _ as *mut c_void,
        ];
        unsafe { f_pre.launch(&ctx, ((nu + 255) / 256, bu, 1), (256, 1, 1), 0, &mut params)?; }
    }
    {
        let mut p_xo = b_x_out.ptr;
        let mut p_yo = b_bh_f.ptr;
        let mut p_bk = b_bk.ptr;
        let mut p_dy = b_dy.ptr;
        let mut bu = b as u32;
        let mut nu = n as u32;
        let mut gsu = gs as u32;
        let mut ngu = ng as u32;
        let mut params = [
            &mut p_xo as *mut _ as *mut c_void,
            &mut p_yo as *mut _ as *mut c_void,
            &mut p_bk as *mut _ as *mut c_void,
            &mut p_dy as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut gsu as *mut _ as *mut c_void,
            &mut ngu as *mut _ as *mut c_void,
        ];
        unsafe { f_post.launch(&ctx, ((nu + 255) / 256, bu, 1), (256, 1, 1), 0, &mut params)?; }
    }
    ctx.synchronize()?;
    let gpu_x: Vec<f32> = b_x_out.copy_to_vec(b * n)?;
    let max_conv_err = ref_x.iter().zip(gpu_x.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    if max_conv_err > 1e-4 {
        return Err(format!("DFlash2 CUDA conv2_post parity failed: max_err={max_conv_err:.4e}"));
    }

    // 2. Q8 GEMM parity (M=64, K=512, B=8) using pseudo-random weights & exact dequantized Q8 reference!
    let (m, k) = (64usize, 512usize);
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 33) as i32 as f32) / (i32::MAX as f32)) * 0.4
    };
    let w_f32: Vec<f32> = (0..m * k).map(|_| next_f()).collect();
    let w_bytes = unsafe { std::slice::from_raw_parts(w_f32.as_ptr() as *const u8, w_f32.len() * 4) };
    let w_q8 = pack_matrix_to_q8(w_bytes, "F32", m, k)?;
    let x_f32: Vec<f32> = (0..b * k).map(|_| next_f()).collect();
    let x_h16: Vec<u16> = x_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let mut ref_y = vec![0.0f32; b * m];
    for bi in 0..b {
        for r in 0..m {
            let mut s = 0.0f32;
            for c in 0..k {
                s += w_f32[r * k + c] * x_f32[bi * k + c];
            }
            ref_y[bi * m + r] = s;
        }
    }
    let b_wq8 = ctx.alloc_from_slice(&w_q8)?;
    let b_xh = ctx.alloc_from_slice(&x_h16)?;
    let b_yo = ctx.alloc_zeros(b * m * 4)?;
    {
        let mut wp = b_wq8.ptr;
        let mut xp = b_xh.ptr;
        let mut op = b_yo.ptr;
        let mut mm = m as u32;
        let mut kk = k as u32;
        let mut bb = b as u32;
        let mut oih = 0u32;
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut oih as *mut _ as *mut c_void,
        ];
        unsafe { f_gemm.launch(&ctx, ((mm + 7) / 8, (bb + 7) / 8, 1), (256, 1, 1), 0, &mut params)?; }
    }
    ctx.synchronize()?;
    let gpu_y: Vec<f32> = b_yo.copy_to_vec(b * m)?;
    let max_gemm_err = ref_y.iter().zip(gpu_y.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    let dot: f64 = ref_y.iter().zip(gpu_y.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
    let na: f64 = ref_y.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = gpu_y.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    let cos = dot / (na * nb).max(1e-12);
    if cos < 0.9995 || max_gemm_err > 5e-2 {
        return Err(format!("DFlash2 CUDA Q8 GEMM parity failed: cos={cos:.6} max_err={max_gemm_err:.4e}"));
    }

    // 3. Bilinear selector parity (V=64, rank=256, D1=7, top_k=16)
    let (v_sz, rank, d1, top_k) = (64usize, 256usize, 7usize, 16usize);
    let pred_cb: Vec<u16> = (0..v_sz * rank).map(|i| f32_to_bf16((i as f32 * 0.11).sin() * 0.3)).collect();
    let succ_cb: Vec<u16> = (0..v_sz * rank).map(|i| f32_to_bf16((i as f32 * 0.17).cos() * 0.3)).collect();
    let g_proj: Vec<f32> = (0..d1 * rank).map(|i| (i as f32 * 0.05).sin() * 0.4).collect();
    let top16_val: Vec<f32> = (0..d1 * top_k).map(|i| 2.0 - (i % top_k) as f32 * 0.1).collect();
    let top16_idx: Vec<u32> = (0..d1 * top_k).map(|i| ((i * 7 + 3) % v_sz) as u32).collect();
    let anchor = 5u32;

    let mut ref_draft = vec![0u32; d1];
    let mut prev = anchor as usize;
    for d in 0..d1 {
        let mut best_sc = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        for c in 0..top_k {
            let cid = top16_idx[d * top_k + c] as usize;
            let mut dp = 0.0f32;
            for r in 0..rank {
                dp += bf16_to_f32(pred_cb[prev * rank + r]) * g_proj[d * rank + r] * bf16_to_f32(succ_cb[cid * rank + r]);
            }
            let sc = top16_val[d * top_k + c] + dp;
            if sc > best_sc || (sc == best_sc && (cid as u32) < best_id) {
                best_sc = sc;
                best_id = cid as u32;
            }
        }
        ref_draft[d] = best_id;
        prev = best_id as usize;
    }
    let b_pcb = ctx.alloc_from_slice(&pred_cb)?;
    let b_scb = ctx.alloc_from_slice(&succ_cb)?;
    let b_gp = ctx.alloc_from_slice(&g_proj)?;
    let b_tv = ctx.alloc_from_slice(&top16_val)?;
    let b_ti = ctx.alloc_from_slice(&top16_idx)?;
    let b_do = ctx.alloc_zeros(64)?;
    let b_dc = ctx.alloc_zeros(64)?;
    let b_dyn = ctx.alloc_from_slice(&[DfDraftDynArgs {
        anchor_tok: anchor,
        mask_tok: 0,
        pos0: 0,
        base_vocab: v_sz as u32,
        supp_count: 0,
    }])?;
    {
        let mut pcb = b_pcb.ptr;
        let mut scb = b_scb.ptr;
        let mut gp = b_gp.ptr;
        let mut tv = b_tv.ptr;
        let mut ti = b_ti.ptr;
        let mut do_p = b_do.ptr;
        let mut dc_p = b_dc.ptr;
        let mut dyn_p = b_dyn.ptr;
        let mut d1_u = d1 as u32;
        let mut r_u = rank as u32;
        let mut tk_u = top_k as u32;
        let mut params = [
            &mut pcb as *mut _ as *mut c_void,
            &mut scb as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut tv as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut do_p as *mut _ as *mut c_void,
            &mut dc_p as *mut _ as *mut c_void,
            &mut dyn_p as *mut _ as *mut c_void,
            &mut d1_u as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut tk_u as *mut _ as *mut c_void,
        ];
        unsafe { f_sel.launch(&ctx, (1, 1, 1), (256, 1, 1), 0, &mut params)?; }
    }
    ctx.synchronize()?;
    let gpu_draft: Vec<u32> = b_do.copy_to_vec(d1)?;
    if gpu_draft != ref_draft {
        return Err(format!("DFlash2 CUDA bilinear_select mismatch: gpu={gpu_draft:?} ref={ref_draft:?}"));
    }

    // 4. Target Q4 LM head Top-16 parity (base_vocab + supplemental vocab IDs, MMA on sm_80+)
    let f_lm_mma = module.function("df2_lm_head_top16_mma")?;
    let f_lm_fp32 = module.function("df2_lm_head_top16")?;
    let f_top16 = module.function("df2_top16_final")?;
    let (v_full, base_v, supp_v, k_lm, d1_lm) = (96usize, 80usize, 8usize, 256usize, 7usize);
    let supp_ids_host: Vec<u32> = (0..supp_v).map(|i| (base_v + i * 2) as u32).collect();
    let w_words = v_full * (k_lm / 8);
    let sb_words = v_full * (k_lm / 64);
    let mut lm_w = vec![0u32; w_words];
    for r in 0..v_full {
        for w in 0..(k_lm / 8) {
            let mut pk = 0u32;
            for j in 0..8 {
                let nib = ((r * 13 + w * 7 + j * 5 + 1) % 16) as u32;
                pk |= nib << (j * 4);
            }
            lm_w[r * (k_lm / 8) + w] = pk;
        }
    }
    let mut lm_sb = vec![0u32; sb_words];
    for r in 0..v_full {
        for g in 0..(k_lm / 64) {
            let sc = f32_to_bf16(0.05 + ((r + g) % 5) as f32 * 0.015) as u32;
            let bi = f32_to_bf16(-0.35 + ((r * 3 + g) % 7) as f32 * 0.04) as u32;
            lm_sb[r * (k_lm / 64) + g] = sc | (bi << 16);
        }
    }
    let x_lm_f32: Vec<f32> = (0..d1_lm * k_lm).map(|i| ((i as f32 * 0.07).sin()) * 0.6).collect();
    let x_lm_h: Vec<u16> = x_lm_f32.iter().map(|&v| f32_to_f16(v)).collect();

    // CPU reference Top-16 for each draft row across base_v + supp_ids_host
    let mut eval_ids: Vec<u32> = (0..base_v as u32).collect();
    eval_ids.extend_from_slice(&supp_ids_host);
    let mut ref_top1_id = vec![0u32; d1_lm];
    let mut ref_top1_val = vec![0.0f32; d1_lm];
    for d in 0..d1_lm {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        for &rid in &eval_ids {
            let r = rid as usize;
            let mut acc = 0.0f32;
            for g in 0..(k_lm / 64) {
                let sb = lm_sb[r * (k_lm / 64) + g];
                let sc = bf16_to_f32((sb & 0xffff) as u16);
                let bi = bf16_to_f32((sb >> 16) as u16);
                for j in 0..64 {
                    let k = g * 64 + j;
                    let word = lm_w[r * (k_lm / 8) + (k / 8)];
                    let nib = ((word >> ((k % 8) * 4)) & 0xF) as f32;
                    acc += (nib * sc + bi) * x_lm_f32[d * k_lm + k];
                }
            }
            if acc > best_v {
                best_v = acc;
                best_id = rid;
            }
        }
        ref_top1_id[d] = best_id;
        ref_top1_val[d] = best_v;
    }

    let b_lmw = ctx.alloc_from_slice(&lm_w)?;
    let b_lmsb = ctx.alloc_from_slice(&lm_sb)?;
    let b_lmx = ctx.alloc_from_slice(&x_lm_h)?;
    let b_supp = ctx.alloc_from_slice(&supp_ids_host)?;
    let b_pv = ctx.alloc_zeros(7 * 256 * 16 * 4)?;
    let b_pi = ctx.alloc_zeros(7 * 256 * 16 * 4)?;
    let b_tv2 = ctx.alloc_zeros(7 * 16 * 4)?;
    let b_ti2 = ctx.alloc_zeros(7 * 16 * 4)?;
    let b_dyn2 = ctx.alloc_from_slice(&[DfDraftDynArgs {
        anchor_tok: 0,
        mask_tok: 0,
        pos0: 0,
        base_vocab: base_v as u32,
        supp_count: supp_v as u32,
    }])?;
    {
        let mut lw = b_lmw.ptr;
        let mut lsb = b_lmsb.ptr;
        let mut lx = b_lmx.ptr;
        let mut sp = b_supp.ptr;
        let mut pv = b_pv.ptr;
        let mut pi = b_pi.ptr;
        let mut dy = b_dyn2.ptr;
        let mut d1_u = d1_lm as u32;
        let mut k_u = k_lm as u32;
        let mut p_lm = [
            &mut lw as *mut _ as *mut c_void,
            &mut lsb as *mut _ as *mut c_void,
            &mut lx as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut dy as *mut _ as *mut c_void,
            &mut d1_u as *mut _ as *mut c_void,
            &mut k_u as *mut _ as *mut c_void,
        ];
        if ctx.summary.compute_major >= 8 {
            unsafe { f_lm_mma.launch(&ctx, (256, 1, 1), (64, 1, 1), 0, &mut p_lm)?; }
        } else {
            unsafe { f_lm_fp32.launch(&ctx, (256, 1, 1), (256, 1, 1), 0, &mut p_lm)?; }
        }
    }
    {
        let mut pv = b_pv.ptr;
        let mut pi = b_pi.ptr;
        let mut tv = b_tv2.ptr;
        let mut ti = b_ti2.ptr;
        let mut p_f = [
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut tv as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
        ];
        unsafe { f_top16.launch(&ctx, (d1_lm as u32, 1, 1), (256, 1, 1), 0, &mut p_f)?; }
    }
    ctx.synchronize()?;
    let gpu_tval: Vec<f32> = b_tv2.copy_to_vec(d1_lm * 16)?;
    let gpu_tidx: Vec<u32> = b_ti2.copy_to_vec(d1_lm * 16)?;
    let mut max_lm_err = 0.0f32;
    for d in 0..d1_lm {
        let g_id = gpu_tidx[d * 16];
        let g_val = gpu_tval[d * 16];
        let err = (g_val - ref_top1_val[d]).abs();
        max_lm_err = max_lm_err.max(err);
        if g_id != ref_top1_id[d] || err > 2e-2 {
            return Err(format!(
                "DFlash2 CUDA lm_head_top16_mma mismatch at row {d}: gpu=({g_id}, {g_val:.4}) ref=({}, {:.4})",
                ref_top1_id[d], ref_top1_val[d]
            ));
        }
    }

    eprintln!(
        "[sinter-cuda] DFlash2 CUDA parity PASSED (conv2 max_err={max_conv_err:.2e}, q8_gemm cos={cos:.6}, bilinear_select exact 7/7, lm_head_top16_mma max_err={max_lm_err:.2e} exact 7/7)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spock witness (`specs/sinter_cuda_kernels_and_dflash2.spock`): verifies DFlash2
    /// safetensors header and `data_offsets` bounds validation rejects malformed/OOB inputs.
    #[test]
    fn cuda_dflash2_safetensors_rejects_malformed_and_oob_offsets() {
        let dir = std::env::temp_dir().join(format!("sinter-dflash2-bounds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);
        let write_st = |hdr: &str, payload: &[u8]| {
            let p = dir.join("model.safetensors");
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            bytes.extend_from_slice(hdr.as_bytes());
            bytes.extend_from_slice(payload);
            std::fs::write(&p, bytes).expect("write test safetensors");
        };

        write_st(
            r#"{"draft.w":{"dtype":"F16","shape":[2],"data_offsets":[16,4]}}"#,
            &[0u8; 32],
        );
        assert!(scan_safetensors(&dir).is_err(), "reversed offsets must fail closed");

        write_st(
            r#"{"draft.w":{"dtype":"F16","shape":[2],"data_offsets":[0,9999]}}"#,
            &[0u8; 8],
        );
        assert!(scan_safetensors(&dir).is_err(), "OOB offsets must fail closed");

        write_st(
            r#"{"draft.w":{"dtype":"F16","shape":[2],"data_offsets":["bad",4]}}"#,
            &[0u8; 8],
        );
        assert!(scan_safetensors(&dir).is_err(), "non-integer offsets must fail closed");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
