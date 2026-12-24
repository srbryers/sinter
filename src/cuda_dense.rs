//! Dense CUDA Persistent Megakernel Engine (Qwen3, Qwen2, Llama 3, Mistral).
//!
//! Loads either 4-bit MLX safetensors directories OR single-file GGUF checkpoints directly
//! into NVIDIA VRAM (packed as 128-bit coalesced `uint4` Q4 + interleaved `half2(scale, bias)`
//! with group size 64), compiles model-specialized `shaders/dense.cu` via NVRTC, and runs
//! all transformer layers + final norm + LM head inside a single Cooperative Groups GPU launch.

#![cfg(not(target_os = "macos"))]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::Value;

use crate::config::{DenseConfig, ModelFamily, detect_model_family};
use crate::cuda::{CudaBuffer, CudaContext, CudaFunction, CudaModule};
use crate::gguf::{GgufFile, f16_to_f32, f32_to_f16, ggml_row_bytes, resolve_gguf_file};

const DENSE_CU_SRC: &str = include_str!("../shaders/dense.cu");
const MAX_ATTN_SPLITS: usize = 8;
const PREFILL_CHUNK: usize = 128;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q4Mat {
    w_u4: u64,
    sb: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DenseLayerDesc {
    input_norm: u64,
    post_norm: u64,
    q_proj: Q4Mat,
    k_proj: Q4Mat,
    v_proj: Q4Mat,
    q_bias: u64,
    k_bias: u64,
    v_bias: u64,
    q_norm: u64,
    k_norm: u64,
    o_proj: Q4Mat,
    gate_proj: Q4Mat,
    up_proj: Q4Mat,
    down_proj: Q4Mat,
    k_cache: u64,
    v_cache: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DenseModelDesc {
    layers: u64,
    embed_q4: Q4Mat,
    embed_f16: u64,
    final_norm: u64,
    lm_head_q4: Q4Mat,
    lm_head_f16: u64,
    rope_cos: u64,
    rope_sin: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DenseScratch {
    x_cur: u64,
    x_norm: u64,
    q_buf: u64,
    k_buf: u64,
    v_buf: u64,
    attn_out: u64,
    ffn_act: u64,
    logits: u64,
    part_max_val: u64,
    part_max_idx: u64,
    out_token: u64,
    split_m: u64,
    split_l: u64,
    split_o: u64,
}

#[derive(Clone)]
pub struct CudaKvSnapshot {
    pub tokens: Vec<u32>,
    pub k_layers: Vec<Vec<u16>>,
    pub v_layers: Vec<Vec<u16>>,
}

struct SafeTensorMeta {
    file_path: PathBuf,
    data_start: u64,
    dtype: String,
    shape: Vec<usize>,
    offsets: (usize, usize),
}

struct SafeTensorsReader {
    tensors: HashMap<String, SafeTensorMeta>,
}

impl SafeTensorsReader {
    fn open(dir: &Path) -> Result<Self, String> {
        let mut files = Vec::new();
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("read {}: {e}", index_path.display()))?;
            let val: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {e}", index_path.display()))?;
            let mut seen = std::collections::BTreeSet::new();
            if let Some(map) = val.get("weight_map").and_then(|v| v.as_object()) {
                for v in map.values() {
                    if let Some(f) = v.as_str() {
                        seen.insert(f.to_string());
                    }
                }
            }
            for f in seen {
                files.push(dir.join(f));
            }
        } else {
            let single = dir.join("model.safetensors");
            if single.exists() {
                files.push(single);
            } else {
                for entry in std::fs::read_dir(dir).map_err(|e| format!("read_dir: {e}"))? {
                    let p = entry.map_err(|e| e.to_string())?.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                        files.push(p);
                    }
                }
                files.sort();
            }
        }
        if files.is_empty() {
            return Err(format!("no .safetensors files found in {}", dir.display()));
        }

        let mut tensors = HashMap::new();
        for path in files {
            let mut f = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            let mut hdr_bytes = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
            let hdr: Value = serde_json::from_slice(&hdr_bytes).map_err(|e| e.to_string())?;
            let data_start = 8 + hdr_len as u64;
            if let Some(obj) = hdr.as_object() {
                for (name, info) in obj {
                    if name == "__metadata__" {
                        continue;
                    }
                    let dtype = info.get("dtype").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let shape: Vec<usize> = info
                        .get("shape")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                        .unwrap_or_default();
                    let offs = info.get("data_offsets").and_then(|v| v.as_array());
                    if let Some(arr) = offs {
                        if arr.len() == 2 {
                            let s = arr[0].as_u64().unwrap_or(0) as usize;
                            let e = arr[1].as_u64().unwrap_or(0) as usize;
                            tensors.insert(
                                name.clone(),
                                SafeTensorMeta {
                                    file_path: path.clone(),
                                    data_start,
                                    dtype,
                                    shape,
                                    offsets: (s, e),
                                },
                            );
                        }
                    }
                }
            }
        }
        Ok(Self { tensors })
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_raw(&self, name: &str) -> Result<(&SafeTensorMeta, Vec<u8>), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing safetensors tensor `{name}`"))?;
        let f = File::open(&meta.file_path).map_err(|e| e.to_string())?;
        let len = meta.offsets.1 - meta.offsets.0;
        let mut buf = vec![0u8; len];
        f.read_exact_at(&mut buf, meta.data_start + meta.offsets.0 as u64)
            .map_err(|e| format!("read tensor `{name}`: {e}"))?;
        Ok((meta, buf))
    }

    fn read_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let (meta, raw) = self.read_raw(name)?;
        match meta.dtype.as_str() {
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect()),
            other => Err(format!("unsupported float dtype `{other}` for `{name}`")),
        }
    }

    fn read_f16_bits(&self, name: &str) -> Result<Vec<u16>, String> {
        let (meta, raw) = self.read_raw(name)?;
        match meta.dtype.as_str() {
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f32_to_f16(f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)))
                .collect()),
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32_to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect()),
            other => Err(format!("unsupported dtype `{other}` for f16 `{name}`")),
        }
    }

    fn read_mlx_q4(&self, prefix: &str) -> Result<(Vec<u32>, Vec<u32>), String> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");
        let (w_meta, w_raw) = self.read_raw(&w_name)?;
        if w_meta.dtype != "U32" {
            return Err(format!("expected U32 MLX Q4 weight for `{w_name}`, got `{}`", w_meta.dtype));
        }
        let w_u32: Vec<u32> = w_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let scales = self.read_f16_bits(&s_name)?;
        let biases = self.read_f16_bits(&b_name)?;
        if scales.len() != biases.len() {
            return Err(format!("scales/biases length mismatch for `{prefix}`"));
        }
        // Pack half2(scale, bias) into u32 (low 16 = scale, high 16 = bias)
        let sb: Vec<u32> = scales
            .iter()
            .zip(biases.iter())
            .map(|(&s, &b)| (s as u32) | ((b as u32) << 16))
            .collect();
        Ok((w_u32, sb))
    }
}

/// Quantize a row-major `[rows, cols]` f32 matrix into our 4-bit MLX affine layout (group=64):
/// `(w_u32 [rows * cols/8], sb_half2_u32 [rows * cols/64])`.
fn quantize_f32_to_q4_g64(rows: usize, cols: usize, data: &[f32]) -> (Vec<u32>, Vec<u32>) {
    assert_eq!(cols % 64, 0, "cols must be a multiple of 64");
    let groups = cols / 64;
    let words_per_row = cols / 8;
    let mut w_u32 = vec![0u32; rows * words_per_row];
    let mut sb = vec![0u32; rows * groups];

    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        for g in 0..groups {
            let grp = &row[g * 64..(g + 1) * 64];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in grp {
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            let scale = if (mx - mn) > 1e-8 { (mx - mn) / 15.0 } else { 1e-6 };
            let inv_s = 1.0 / scale;
            let s16 = f32_to_f16(scale);
            let b16 = f32_to_f16(mn);
            sb[r * groups + g] = (s16 as u32) | ((b16 as u32) << 16);
            let s_rt = f16_to_f32(s16).max(1e-7);
            let b_rt = f16_to_f32(b16);
            let inv_rt = 1.0 / s_rt;

            for wi in 0..8 {
                let mut packed = 0u32;
                for nib in 0..8 {
                    let v = grp[wi * 8 + nib];
                    let q = ((v - b_rt) * inv_rt).round().clamp(0.0, 15.0) as u32;
                    packed |= q << (nib * 4);
                }
                w_u32[r * words_per_row + g * 8 + wi] = packed;
            }
            let _ = inv_s;
        }
    }
    (w_u32, sb)
}

fn deinterleave_gguf_rows(rows: usize, cols: usize, head_dim: usize, data: &mut [f32]) {
    let heads = rows / head_dim;
    let half = head_dim / 2;
    let mut tmp = vec![0.0f32; head_dim * cols];
    for h in 0..heads {
        let base = h * head_dim * cols;
        for j in 0..half {
            let src_even = base + (2 * j) * cols;
            let src_odd = base + (2 * j + 1) * cols;
            tmp[j * cols..(j + 1) * cols].copy_from_slice(&data[src_even..src_even + cols]);
            tmp[(half + j) * cols..(half + j + 1) * cols].copy_from_slice(&data[src_odd..src_odd + cols]);
        }
        data[base..base + head_dim * cols].copy_from_slice(&tmp);
    }
}

fn build_rope_tables(cfg: &DenseConfig, max_seq: usize) -> (Vec<f32>, Vec<f32>) {
    let rotary_dim = ((cfg.head_dim as f64 * cfg.partial_rotary_factor).round() as usize)
        .min(cfg.head_dim)
        & !1usize;
    let half = rotary_dim / 2;
    let mut inv_freq = vec![0.0f64; half];
    for i in 0..half {
        let mut f = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / rotary_dim as f64);
        if let Some(ref l3) = cfg.llama3_rope {
            let wavelen = 2.0 * std::f64::consts::PI / f;
            let low_wavelen = l3.original_max_position_embeddings / l3.low_freq_factor;
            let high_wavelen = l3.original_max_position_embeddings / l3.high_freq_factor;
            if wavelen > low_wavelen {
                f /= l3.factor;
            } else if wavelen >= high_wavelen {
                let smooth = (l3.original_max_position_embeddings / wavelen - l3.low_freq_factor)
                    / (l3.high_freq_factor - l3.low_freq_factor);
                f = (1.0 - smooth) * f / l3.factor + smooth * f;
            }
        }
        inv_freq[i] = f;
    }
    let mut cos_t = vec![0.0f32; max_seq * half];
    let mut sin_t = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        for i in 0..half {
            let angle = pos as f64 * inv_freq[i];
            cos_t[pos * half + i] = angle.cos() as f32;
            sin_t[pos * half + i] = angle.sin() as f32;
        }
    }
    (cos_t, sin_t)
}

pub struct DenseCudaEngine {
    pub ctx: CudaContext,
    pub cfg: DenseConfig,
    pub max_seq: usize,
    pub weight_bytes: usize,
    pub num_coop_blocks: u32,
    pub smem_bytes: u32,
    _module: CudaModule,
    fn_forward: CudaFunction,
    fn_prefill_embed: CudaFunction,
    fn_prefill_rmsnorm: CudaFunction,
    fn_prefill_q4_gemm: CudaFunction,
    fn_prefill_qk_rope: CudaFunction,
    fn_prefill_attn: CudaFunction,
    fn_prefill_swiglu: CudaFunction,
    fn_lm_head: CudaFunction,
    fn_prefill_qk_rope_tree: CudaFunction,
    fn_prefill_attn_tree: CudaFunction,
    fn_lm_subset_batch: CudaFunction,
    _weight_bufs: Vec<CudaBuffer>,
    k_caches: Vec<CudaBuffer>,
    v_caches: Vec<CudaBuffer>,
    layer_descs: Vec<DenseLayerDesc>,
    _layers_desc_buf: CudaBuffer,
    model_desc: DenseModelDesc,
    scratch: DenseScratch,
    _scratch_bufs: Vec<CudaBuffer>,
    // Batched prefill scratch buffers ([PREFILL_CHUNK, ...])
    pf_x_cur: CudaBuffer,
    pf_x_norm: CudaBuffer,
    pf_q: CudaBuffer,
    pf_k: CudaBuffer,
    pf_v: CudaBuffer,
    pf_attn_out: CudaBuffer,
    pf_gate: CudaBuffer,
    pf_up: CudaBuffer,
    tok_id_buf: CudaBuffer,
    logits_buf: CudaBuffer,
    out_tok_buf: CudaBuffer,
    pf_tree_rope_pos: CudaBuffer,
    pf_tree_kv_pos: CudaBuffer,
    pf_tree_branch_start: CudaBuffer,
    pf_subset_tok_idx: CudaBuffer,
    pf_subset_vocab_ids: CudaBuffer,
    pf_subset_logits: CudaBuffer,
}

impl DenseCudaEngine {
    pub fn load(model_path: &Path, max_seq: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let family = detect_model_family(model_path)?;
        let cfg = match family {
            ModelFamily::Dense(c) => c,
            other => {
                return Err(format!(
                    "CUDA Phase 1 currently supports Dense models (Qwen3/Qwen2/Llama3/Mistral); got `{:?}`",
                    other
                ));
            }
        };
        let ctx = CudaContext::new(0)?;
        let max_seq = max_seq.max(256);

        let rotary_dim = ((cfg.head_dim as f64 * cfg.partial_rotary_factor).round() as usize)
            .min(cfg.head_dim)
            & !1usize;
        let rotary_half = rotary_dim / 2;
        let gqa_ratio = cfg.num_attention_heads / cfg.num_key_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        // Shared memory sizing: stride-33 FP32 padded smem uses (K/32)*33 floats (zero bank conflicts, zero FP16 overflow).
        let pad_slots = |k: usize| (k / 32) * 33;
        let attn_smem_floats = cfg.head_dim + 16 + 8 * cfg.head_dim;
        let smem_vec_cap = cfg
            .hidden_size
            .max(pad_slots(cfg.hidden_size))
            .max(pad_slots(q_dim))
            .max(attn_smem_floats)
            .max(if cfg.intermediate_size <= 10_240 { pad_slots(cfg.intermediate_size) } else { 0 });
        let smem_bytes = ((32 + smem_vec_cap) * 4) as u32;

        let header = format!(
            "#define HIDDEN_SIZE {}U\n\
             #define INTER_SIZE {}U\n\
             #define NUM_LAYERS {}U\n\
             #define NUM_Q_HEADS {}U\n\
             #define NUM_KV_HEADS {}U\n\
             #define HEAD_DIM {}U\n\
             #define GQA_RATIO {}U\n\
             #define ROTARY_HALF {}U\n\
             #define VOCAB_SIZE {}U\n\
             #define RMS_EPS {:.9e}f\n\
             #define SMEM_VEC_CAP {}U\n\
             #define MAX_ATTN_SPLITS {}U\n\
             #define DENSE_FFN_ACT {}\n\
             #define DENSE_RMS_UNIT_OFFSET {}\n\
             #define DENSE_HAS_ATTN_SOFTCAP {}\n\
             #define DENSE_ATTN_SOFTCAP {:.6}f\n\
             #define DENSE_HAS_FINAL_SOFTCAP {}\n\
             #define DENSE_FINAL_SOFTCAP {:.6}f\n",
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            gqa_ratio,
            rotary_half,
            cfg.vocab_size,
            cfg.rms_norm_eps,
            smem_vec_cap,
            MAX_ATTN_SPLITS,
            cfg.shader_spec.activation.macro_id(),
            if cfg.shader_spec.rms_norm_unit_offset { 1 } else { 0 },
            if cfg.shader_spec.attn_logit_softcap > 0.0 { 1 } else { 0 },
            cfg.shader_spec.attn_logit_softcap,
            if cfg.shader_spec.final_logit_softcap > 0.0 { 1 } else { 0 },
            cfg.shader_spec.final_logit_softcap,
        );
        let full_src = format!("{header}\n{DENSE_CU_SRC}");
        let module = ctx.compile_cu("dense.cu", &full_src, &[])?;
        let fn_forward = module.function("dense_forward_persistent")?;
        let fn_prefill_embed = module.function("prefill_embed_batch")?;
        let fn_prefill_rmsnorm = module.function("prefill_rmsnorm_batch")?;
        let fn_prefill_q4_gemm = module.function("prefill_q4_gemm_batch")?;
        let fn_prefill_qk_rope = module.function("prefill_qk_norm_rope_kv_batch")?;
        let fn_prefill_attn = module.function("prefill_gqa_causal_attn_batch")?;
        let fn_prefill_swiglu = module.function("prefill_swiglu_batch")?;
        let fn_lm_head = module.function("dense_lm_head_cooperative")?;
        let fn_prefill_qk_rope_tree = module.function("prefill_qk_norm_rope_kv_tree")?;
        let fn_prefill_attn_tree = module.function("prefill_gqa_causal_attn_tree")?;
        let fn_lm_subset_batch = module.function("dense_lm_subset_batch")?;

        let max_blk_per_sm = fn_forward.max_active_blocks_per_sm(256, smem_bytes as usize)?;
        let num_coop_blocks = (ctx.summary.sm_count as u32 * max_blk_per_sm).min(216).max(1);

        let mut weight_bufs: Vec<CudaBuffer> = Vec::new();
        let mut weight_bytes = 0usize;

        let push_f32 = |ctx: &CudaContext, bufs: &mut Vec<CudaBuffer>, total: &mut usize, data: &[f32]| -> Result<u64, String> {
            let b = ctx.alloc_from_slice(data)?;
            let ptr = b.ptr;
            *total += b.len_bytes;
            bufs.push(b);
            Ok(ptr)
        };
        let push_u16 = |ctx: &CudaContext, bufs: &mut Vec<CudaBuffer>, total: &mut usize, data: &[u16]| -> Result<u64, String> {
            let b = ctx.alloc_from_slice(data)?;
            let ptr = b.ptr;
            *total += b.len_bytes;
            bufs.push(b);
            Ok(ptr)
        };
        let push_q4 = |ctx: &CudaContext, bufs: &mut Vec<CudaBuffer>, total: &mut usize, w: &[u32], sb: &[u32]| -> Result<Q4Mat, String> {
            let bw = ctx.alloc_from_slice(w)?;
            let bs = ctx.alloc_from_slice(sb)?;
            let mat = Q4Mat { w_u4: bw.ptr, sb: bs.ptr };
            *total += bw.len_bytes + bs.len_bytes;
            bufs.push(bw);
            bufs.push(bs);
            Ok(mat)
        };

        // Precompute RoPE cos/sin tables
        let (rope_cos, rope_sin) = build_rope_tables(&cfg, max_seq);
        let rope_cos_ptr = push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &rope_cos)?;
        let rope_sin_ptr = push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &rope_sin)?;

        // Allocate FP16 KV caches per layer
        let kv_layer_elems = max_seq * kv_dim;
        let mut k_caches = Vec::with_capacity(cfg.num_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            k_caches.push(ctx.alloc_zeros(kv_layer_elems * 2)?);
            v_caches.push(ctx.alloc_zeros(kv_layer_elems * 2)?);
        }

        let mut layer_descs = Vec::with_capacity(cfg.num_layers);
        let (embed_q4, embed_f16, final_norm_ptr, lm_head_q4, lm_head_f16);

        if let Some(gguf_path) = resolve_gguf_file(model_path) {
            let gf = GgufFile::open(&gguf_path)?;
            let file = File::open(&gguf_path).map_err(|e| format!("open gguf: {e}"))?;
            let interleave = gf.uses_interleaved_rope();

            let load_gguf_q4 = |name: &str, rows: usize, cols: usize, deinterleave_hd: Option<usize>, bufs: &mut Vec<CudaBuffer>, total: &mut usize| -> Result<Q4Mat, String> {
                let (info, raw) = gf.read_tensor_bytes(&file, name)?;
                let rb = ggml_row_bytes(info.ggml_type, cols)?;
                let mut f32_mat = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    crate::gguf::dequant_row_f32(
                        info.ggml_type,
                        &raw[r * rb..(r + 1) * rb],
                        &mut f32_mat[r * cols..(r + 1) * cols],
                    )?;
                }
                if let Some(hd) = deinterleave_hd {
                    deinterleave_gguf_rows(rows, cols, hd, &mut f32_mat);
                }
                let (w_u32, sb) = quantize_f32_to_q4_g64(rows, cols, &f32_mat);
                push_q4(&ctx, bufs, total, &w_u32, &sb)
            };

            let emb = load_gguf_q4("token_embd.weight", cfg.vocab_size, cfg.hidden_size, None, &mut weight_bufs, &mut weight_bytes)?;
            embed_q4 = emb;
            embed_f16 = 0;
            let fn_w = gf.read_1d_f32(&file, "output_norm.weight", cfg.hidden_size)?;
            final_norm_ptr = push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &fn_w)?;
            lm_head_q4 = if gf.tensors.contains_key("output.weight") {
                load_gguf_q4("output.weight", cfg.vocab_size, cfg.hidden_size, None, &mut weight_bufs, &mut weight_bytes)?
            } else {
                emb
            };
            lm_head_f16 = 0;

            for l in 0..cfg.num_layers {
                let in_norm = gf.read_1d_f32(&file, &format!("blk.{l}.attn_norm.weight"), cfg.hidden_size)?;
                let post_norm = gf.read_1d_f32(&file, &format!("blk.{l}.ffn_norm.weight"), cfg.hidden_size)?;
                let q_proj = load_gguf_q4(&format!("blk.{l}.attn_q.weight"), q_dim, cfg.hidden_size, interleave.then_some(cfg.head_dim), &mut weight_bufs, &mut weight_bytes)?;
                let k_proj = load_gguf_q4(&format!("blk.{l}.attn_k.weight"), kv_dim, cfg.hidden_size, interleave.then_some(cfg.head_dim), &mut weight_bufs, &mut weight_bytes)?;
                let v_proj = load_gguf_q4(&format!("blk.{l}.attn_v.weight"), kv_dim, cfg.hidden_size, None, &mut weight_bufs, &mut weight_bytes)?;
                let o_proj = load_gguf_q4(&format!("blk.{l}.attn_output.weight"), cfg.hidden_size, q_dim, None, &mut weight_bufs, &mut weight_bytes)?;
                let gate_proj = load_gguf_q4(&format!("blk.{l}.ffn_gate.weight"), cfg.intermediate_size, cfg.hidden_size, None, &mut weight_bufs, &mut weight_bytes)?;
                let up_proj = load_gguf_q4(&format!("blk.{l}.ffn_up.weight"), cfg.intermediate_size, cfg.hidden_size, None, &mut weight_bufs, &mut weight_bytes)?;
                let down_proj = load_gguf_q4(&format!("blk.{l}.ffn_down.weight"), cfg.hidden_size, cfg.intermediate_size, None, &mut weight_bufs, &mut weight_bytes)?;

                let q_bias = if gf.tensors.contains_key(&format!("blk.{l}.attn_q.bias")) {
                    let b = gf.read_1d_f32(&file, &format!("blk.{l}.attn_q.bias"), q_dim)?;
                    push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &b)?
                } else { 0 };
                let k_bias = if gf.tensors.contains_key(&format!("blk.{l}.attn_k.bias")) {
                    let b = gf.read_1d_f32(&file, &format!("blk.{l}.attn_k.bias"), kv_dim)?;
                    push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &b)?
                } else { 0 };
                let v_bias = if gf.tensors.contains_key(&format!("blk.{l}.attn_v.bias")) {
                    let b = gf.read_1d_f32(&file, &format!("blk.{l}.attn_v.bias"), kv_dim)?;
                    push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &b)?
                } else { 0 };
                let q_norm = if gf.tensors.contains_key(&format!("blk.{l}.attn_q_norm.weight")) {
                    let b = gf.read_1d_f32(&file, &format!("blk.{l}.attn_q_norm.weight"), cfg.head_dim)?;
                    push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &b)?
                } else { 0 };
                let k_norm = if gf.tensors.contains_key(&format!("blk.{l}.attn_k_norm.weight")) {
                    let b = gf.read_1d_f32(&file, &format!("blk.{l}.attn_k_norm.weight"), cfg.head_dim)?;
                    push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &b)?
                } else { 0 };

                layer_descs.push(DenseLayerDesc {
                    input_norm: push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &in_norm)?,
                    post_norm: push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &post_norm)?,
                    q_proj,
                    k_proj,
                    v_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    o_proj,
                    gate_proj,
                    up_proj,
                    down_proj,
                    k_cache: k_caches[l].ptr,
                    v_cache: v_caches[l].ptr,
                });
            }
        } else {
            let st = SafeTensorsReader::open(model_path)?;
            if cfg.quant_bits != 4 || cfg.quant_group_size != 64 {
                return Err(format!(
                    "MLX CUDA Dense currently expects 4-bit group_size=64 (got bits={} group={})",
                    cfg.quant_bits, cfg.quant_group_size
                ));
            }
            let load_st_q4 = |prefix: &str, bufs: &mut Vec<CudaBuffer>, total: &mut usize| -> Result<Q4Mat, String> {
                let (w, sb) = st.read_mlx_q4(prefix)?;
                push_q4(&ctx, bufs, total, &w, &sb)
            };

            let wn = &cfg.weight_names;
            let embed_scales = format!("{}.scales", wn.embed_tokens);
            let embed_weight = format!("{}.weight", wn.embed_tokens);
            if st.has(&embed_scales) {
                embed_q4 = load_st_q4(&wn.embed_tokens, &mut weight_bufs, &mut weight_bytes)?;
                embed_f16 = 0;
            } else {
                let f16_e = st.read_f16_bits(&embed_weight)?;
                embed_f16 = push_u16(&ctx, &mut weight_bufs, &mut weight_bytes, &f16_e)?;
                embed_q4 = Q4Mat::default();
            }
            let fn_w = st.read_f32(&wn.final_norm)?;
            final_norm_ptr = push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &fn_w)?;
            let lm_scales = format!("{}.scales", wn.lm_head);
            let lm_weight = format!("{}.weight", wn.lm_head);
            if st.has(&lm_scales) {
                lm_head_q4 = load_st_q4(&wn.lm_head, &mut weight_bufs, &mut weight_bytes)?;
                lm_head_f16 = 0;
            } else if st.has(&lm_weight) {
                let f16_l = st.read_f16_bits(&lm_weight)?;
                lm_head_f16 = push_u16(&ctx, &mut weight_bufs, &mut weight_bytes, &f16_l)?;
                lm_head_q4 = Q4Mat::default();
            } else {
                lm_head_q4 = embed_q4;
                lm_head_f16 = embed_f16;
            }

            let mlp_pfx = wn.dense_mlp_prefix();
            for l in 0..cfg.num_layers {
                let p = wn.layer_prefix(l);
                let ap = format!("{p}.{}", wn.attn_prefix);
                let mp = format!("{p}.{mlp_pfx}");
                let in_norm = st.read_f32(&format!("{p}.{}", wn.input_layernorm))?;
                let post_norm = st.read_f32(&format!("{p}.{}", wn.post_attention_layernorm))?;
                let q_proj = load_st_q4(&format!("{ap}.{}", wn.q_proj), &mut weight_bufs, &mut weight_bytes)?;
                let k_proj = load_st_q4(&format!("{ap}.{}", wn.k_proj), &mut weight_bufs, &mut weight_bytes)?;
                let v_proj = load_st_q4(&format!("{ap}.{}", wn.v_proj), &mut weight_bufs, &mut weight_bytes)?;
                let o_proj = load_st_q4(&format!("{ap}.{}", wn.o_proj), &mut weight_bufs, &mut weight_bytes)?;
                let gate_proj = load_st_q4(&format!("{mp}.{}", wn.gate_proj), &mut weight_bufs, &mut weight_bytes)?;
                let up_proj = load_st_q4(&format!("{mp}.{}", wn.up_proj), &mut weight_bufs, &mut weight_bytes)?;
                let down_proj = load_st_q4(&format!("{mp}.{}", wn.down_proj), &mut weight_bufs, &mut weight_bytes)?;

                let opt_f32 = |name: &str, bufs: &mut Vec<CudaBuffer>, total: &mut usize| -> Result<u64, String> {
                    if st.has(name) {
                        let v = st.read_f32(name)?;
                        push_f32(&ctx, bufs, total, &v)
                    } else {
                        Ok(0)
                    }
                };
                let q_bias = opt_f32(&format!("{ap}.{}.bias", wn.q_proj), &mut weight_bufs, &mut weight_bytes)?;
                let k_bias = opt_f32(&format!("{ap}.{}.bias", wn.k_proj), &mut weight_bufs, &mut weight_bytes)?;
                let v_bias = opt_f32(&format!("{ap}.{}.bias", wn.v_proj), &mut weight_bufs, &mut weight_bytes)?;
                let q_norm = opt_f32(&format!("{ap}.{}", wn.q_norm), &mut weight_bufs, &mut weight_bytes)?;
                let k_norm = opt_f32(&format!("{ap}.{}", wn.k_norm), &mut weight_bufs, &mut weight_bytes)?;

                layer_descs.push(DenseLayerDesc {
                    input_norm: push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &in_norm)?,
                    post_norm: push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &post_norm)?,
                    q_proj,
                    k_proj,
                    v_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    o_proj,
                    gate_proj,
                    up_proj,
                    down_proj,
                    k_cache: k_caches[l].ptr,
                    v_cache: v_caches[l].ptr,
                });
            }
        }

        let layers_desc_buf = ctx.alloc_from_slice(&layer_descs)?;
        let model_desc = DenseModelDesc {
            layers: layers_desc_buf.ptr,
            embed_q4,
            embed_f16,
            final_norm: final_norm_ptr,
            lm_head_q4,
            lm_head_f16,
            rope_cos: rope_cos_ptr,
            rope_sin: rope_sin_ptr,
        };

        let mut scratch_bufs = Vec::new();
        let mut alloc_sc = |bytes: usize| -> Result<u64, String> {
            let b = ctx.alloc_zeros(bytes)?;
            let p = b.ptr;
            scratch_bufs.push(b);
            Ok(p)
        };
        let x_cur = alloc_sc(cfg.hidden_size * 4)?;
        let x_norm = alloc_sc(cfg.hidden_size * 4)?;
        let q_buf = alloc_sc(q_dim * 4)?;
        let k_buf = alloc_sc(kv_dim * 4)?;
        let v_buf = alloc_sc(kv_dim * 4)?;
        let attn_out = alloc_sc(q_dim * 4)?;
        let ffn_act = alloc_sc(cfg.intermediate_size * 4)?;
        let part_max_val = alloc_sc(num_coop_blocks as usize * 4)?;
        let part_max_idx = alloc_sc(num_coop_blocks as usize * 4)?;
        let split_m = alloc_sc(cfg.num_attention_heads * MAX_ATTN_SPLITS * 4)?;
        let split_l = alloc_sc(cfg.num_attention_heads * MAX_ATTN_SPLITS * 4)?;
        let split_o = alloc_sc(cfg.num_attention_heads * MAX_ATTN_SPLITS * cfg.head_dim * 4)?;

        let pf_x_cur = ctx.alloc_zeros(PREFILL_CHUNK * cfg.hidden_size * 4)?;
        let pf_x_norm = ctx.alloc_zeros(PREFILL_CHUNK * cfg.hidden_size * 4)?;
        let pf_q = ctx.alloc_zeros(PREFILL_CHUNK * q_dim * 4)?;
        let pf_k = ctx.alloc_zeros(PREFILL_CHUNK * kv_dim * 4)?;
        let pf_v = ctx.alloc_zeros(PREFILL_CHUNK * kv_dim * 4)?;
        let pf_attn_out = ctx.alloc_zeros(PREFILL_CHUNK * q_dim * 4)?;
        let pf_gate = ctx.alloc_zeros(PREFILL_CHUNK * cfg.intermediate_size * 4)?;
        let pf_up = ctx.alloc_zeros(PREFILL_CHUNK * cfg.intermediate_size * 4)?;

        let logits_buf = ctx.alloc_zeros(cfg.vocab_size * 4)?;
        let out_tok_buf = ctx.alloc_zeros(4)?;
        let tok_id_buf = ctx.alloc_zeros(max_seq * 4)?;
        let pf_tree_rope_pos = ctx.alloc_zeros(PREFILL_CHUNK * 4)?;
        let pf_tree_kv_pos = ctx.alloc_zeros(PREFILL_CHUNK * 4)?;
        let pf_tree_branch_start = ctx.alloc_zeros(PREFILL_CHUNK * 4)?;
        let pf_subset_tok_idx = ctx.alloc_zeros(PREFILL_CHUNK * 4)?;
        let pf_subset_vocab_ids = ctx.alloc_zeros(256 * 4)?;
        let pf_subset_logits = ctx.alloc_zeros(PREFILL_CHUNK * 256 * 4)?;

        let scratch = DenseScratch {
            x_cur,
            x_norm,
            q_buf,
            k_buf,
            v_buf,
            attn_out,
            ffn_act,
            logits: logits_buf.ptr,
            part_max_val,
            part_max_idx,
            out_token: out_tok_buf.ptr,
            split_m,
            split_l,
            split_o,
        };

        eprintln!(
            "[sinter-cuda] Loaded {} ({}L, H={}, I={}, Q={}/KV={}, D={}, V={}) | {:.2} GB VRAM in {:.2}s | {} coop blocks ({} KB smem)",
            cfg.model_type,
            cfg.num_layers,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.vocab_size,
            weight_bytes as f64 / 1e9,
            t0.elapsed().as_secs_f64(),
            num_coop_blocks,
            smem_bytes / 1024
        );

        Ok(Self {
            ctx,
            cfg,
            max_seq,
            weight_bytes,
            num_coop_blocks,
            smem_bytes,
            _module: module,
            fn_forward,
            fn_prefill_embed,
            fn_prefill_rmsnorm,
            fn_prefill_q4_gemm,
            fn_prefill_qk_rope,
            fn_prefill_attn,
            fn_prefill_swiglu,
            fn_lm_head,
            fn_prefill_qk_rope_tree,
            fn_prefill_attn_tree,
            fn_lm_subset_batch,
            _weight_bufs: weight_bufs,
            k_caches,
            v_caches,
            layer_descs,
            _layers_desc_buf: layers_desc_buf,
            model_desc,
            scratch,
            _scratch_bufs: scratch_bufs,
            pf_x_cur,
            pf_x_norm,
            pf_q,
            pf_k,
            pf_v,
            pf_attn_out,
            pf_gate,
            pf_up,
            tok_id_buf,
            logits_buf,
            out_tok_buf,
            pf_tree_rope_pos,
            pf_tree_kv_pos,
            pf_tree_branch_start,
            pf_subset_tok_idx,
            pf_subset_vocab_ids,
            pf_subset_logits,
        })
    }

    fn forward_prefill_batched(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
    ) -> Result<u32, String> {
        self.forward_prefill_core(tokens, start_pos, if compute_logits { 1 } else { 0 }, None)
    }

    fn forward_prefill_core(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        head_mode: u32,
        tree_cfg: Option<(usize, &[u32], &[u32], &[u32], &[u32], &[u32])>,
    ) -> Result<u32, String> {
        self.ctx.make_current()?;
        let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as u32;
        let h_dim = self.cfg.hidden_size as u32;
        let inter_dim = self.cfg.intermediate_size as u32;
        let num_heads_total = (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32;
        let gqa_ratio = (self.cfg.num_attention_heads / self.cfg.num_key_value_heads) as u32;
        let attn_smem_bytes = (2 * 32 * self.cfg.head_dim * 2) as u32;

        let launch_q4 = |ctx: &CudaContext,
                         func: CudaFunction,
                         mat: Q4Mat,
                         x_ptr: u64,
                         bias_ptr: u64,
                         y_ptr: u64,
                         t_len: u32,
                         m: u32,
                         k: u32,
                         add_res: u32|
         -> Result<(), String> {
            let (mut pw, mut psb, mut px, mut pb, mut py) = (mat.w_u4, mat.sb, x_ptr, bias_ptr, y_ptr);
            let (mut nt, mut pm, mut pk, mut ar) = (t_len, m, k, add_res);
            let mut params = [
                &mut pw as *mut _ as *mut c_void,
                &mut psb as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut ar as *mut _ as *mut c_void,
            ];
            let gx = (m + 63) / 64;
            let gy = (t_len + 63) / 64;
            unsafe { func.launch(ctx, (gx, gy, 1), (256, 1, 1), 0, &mut params) }
        };

        let mut offset = 0usize;
        let mut last_chunk_len = 0usize;
        let tree_prefix_len = tree_cfg.as_ref().map(|t| t.0).unwrap_or(start_pos) as u32;
        if let Some((_, rope_pos, kv_pos, branch_start, tok_idx, vocab_ids)) = &tree_cfg {
            if tokens.len() > PREFILL_CHUNK {
                return Err(format!("CUDA tree chunk len {} exceeds PREFILL_CHUNK={PREFILL_CHUNK}", tokens.len()));
            }
            self.pf_tree_rope_pos.copy_from_slice(rope_pos)?;
            self.pf_tree_kv_pos.copy_from_slice(kv_pos)?;
            self.pf_tree_branch_start.copy_from_slice(branch_start)?;
            if !tok_idx.is_empty() && !vocab_ids.is_empty() {
                self.pf_subset_tok_idx.copy_from_slice(tok_idx)?;
                self.pf_subset_vocab_ids.copy_from_slice(vocab_ids)?;
            }
        }
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let chunk_toks = &tokens[offset..offset + chunk_len];
            let chunk_pos = (start_pos + offset) as u32;
            let t_u32 = chunk_len as u32;
            last_chunk_len = chunk_len;

            self.tok_id_buf.copy_from_slice(chunk_toks)?;

            // 0. Batched embeddings -> pf_x_cur[T, H]
            {
                let mut model = self.model_desc;
                let mut pt = self.tok_id_buf.ptr;
                let mut px = self.pf_x_cur.ptr;
                let mut nt = t_u32;
                let mut params = [
                    &mut model as *mut _ as *mut c_void,
                    &mut pt as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut nt as *mut _ as *mut c_void,
                ];
                unsafe { self.fn_prefill_embed.launch(&self.ctx, (t_u32, 1, 1), (256, 1, 1), 0, &mut params)? };
            }

            // Layers 0..NUM_LAYERS
            for l in 0..self.cfg.num_layers {
                let ld = self.layer_descs[l];

                // 1. Input RMSNorm
                {
                    let (mut px_in, mut pw, mut px_out, mut nt) = (self.pf_x_cur.ptr, ld.input_norm, self.pf_x_norm.ptr, t_u32);
                    let mut params = [
                        &mut px_in as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut px_out as *mut _ as *mut c_void,
                        &mut nt as *mut _ as *mut c_void,
                    ];
                    unsafe { self.fn_prefill_rmsnorm.launch(&self.ctx, (t_u32, 1, 1), (256, 1, 1), 0, &mut params)? };
                }

                // 2. Q, K, V batched Q4 GEMMs (8x HBM weight reuse)
                launch_q4(&self.ctx, self.fn_prefill_q4_gemm, ld.q_proj, self.pf_x_norm.ptr, ld.q_bias, self.pf_q.ptr, t_u32, q_dim, h_dim, 0)?;
                launch_q4(&self.ctx, self.fn_prefill_q4_gemm, ld.k_proj, self.pf_x_norm.ptr, ld.k_bias, self.pf_k.ptr, t_u32, kv_dim, h_dim, 0)?;
                launch_q4(&self.ctx, self.fn_prefill_q4_gemm, ld.v_proj, self.pf_x_norm.ptr, ld.v_bias, self.pf_v.ptr, t_u32, kv_dim, h_dim, 0)?;

                // 3. Q/K norm + RoPE + KV cache write
                if tree_cfg.is_some() {
                    let mut ld_c = ld;
                    let mut model = self.model_desc;
                    let (mut pq, mut pk, mut pv, mut nt, mut prp, mut pkv) = (
                        self.pf_q.ptr,
                        self.pf_k.ptr,
                        self.pf_v.ptr,
                        t_u32,
                        self.pf_tree_rope_pos.ptr,
                        self.pf_tree_kv_pos.ptr,
                    );
                    let mut params = [
                        &mut ld_c as *mut _ as *mut c_void,
                        &mut model as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void,
                        &mut nt as *mut _ as *mut c_void,
                        &mut prp as *mut _ as *mut c_void,
                        &mut pkv as *mut _ as *mut c_void,
                    ];
                    unsafe { self.fn_prefill_qk_rope_tree.launch(&self.ctx, (num_heads_total, t_u32, 1), (32, 1, 1), 0, &mut params)? };
                } else {
                    let mut ld_c = ld;
                    let mut model = self.model_desc;
                    let (mut pq, mut pk, mut pv, mut nt, mut sp) = (self.pf_q.ptr, self.pf_k.ptr, self.pf_v.ptr, t_u32, chunk_pos);
                    let mut params = [
                        &mut ld_c as *mut _ as *mut c_void,
                        &mut model as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void,
                        &mut nt as *mut _ as *mut c_void,
                        &mut sp as *mut _ as *mut c_void,
                    ];
                    unsafe { self.fn_prefill_qk_rope.launch(&self.ctx, (num_heads_total, t_u32, 1), (32, 1, 1), 0, &mut params)? };
                }

                // 4. Causal / Tree GQA attention
                if tree_cfg.is_some() {
                    let mut ld_c = ld;
                    let (mut pq, mut po, mut nt, mut plen, mut pkv, mut pbs) = (
                        self.pf_q.ptr,
                        self.pf_attn_out.ptr,
                        t_u32,
                        tree_prefix_len,
                        self.pf_tree_kv_pos.ptr,
                        self.pf_tree_branch_start.ptr,
                    );
                    let mut params = [
                        &mut ld_c as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut nt as *mut _ as *mut c_void,
                        &mut plen as *mut _ as *mut c_void,
                        &mut pkv as *mut _ as *mut c_void,
                        &mut pbs as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.fn_prefill_attn_tree.launch(
                            &self.ctx,
                            (
                                self.cfg.num_key_value_heads as u32,
                                (t_u32 * gqa_ratio + 15) / 16,
                                1,
                            ),
                            (256, 1, 1),
                            attn_smem_bytes,
                            &mut params,
                        )?;
                    }
                } else {
                    let mut ld_c = ld;
                    let (mut pq, mut po, mut nt, mut sp) = (self.pf_q.ptr, self.pf_attn_out.ptr, t_u32, chunk_pos);
                    let mut params = [
                        &mut ld_c as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut nt as *mut _ as *mut c_void,
                        &mut sp as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.fn_prefill_attn.launch(
                            &self.ctx,
                            (
                                self.cfg.num_key_value_heads as u32,
                                (t_u32 * gqa_ratio + 15) / 16,
                                1,
                            ),
                            (256, 1, 1),
                            attn_smem_bytes,
                            &mut params,
                        )?;
                    }
                }

                // 5. O projection + residual add into pf_x_cur
                launch_q4(&self.ctx, self.fn_prefill_q4_gemm, ld.o_proj, self.pf_attn_out.ptr, 0, self.pf_x_cur.ptr, t_u32, h_dim, q_dim, 1)?;

                // 6. Post-attention RMSNorm
                {
                    let (mut px_in, mut pw, mut px_out, mut nt) = (self.pf_x_cur.ptr, ld.post_norm, self.pf_x_norm.ptr, t_u32);
                    let mut params = [
                        &mut px_in as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut px_out as *mut _ as *mut c_void,
                        &mut nt as *mut _ as *mut c_void,
                    ];
                    unsafe { self.fn_prefill_rmsnorm.launch(&self.ctx, (t_u32, 1, 1), (256, 1, 1), 0, &mut params)? };
                }

                // 7. Gate + Up + SwiGLU
                launch_q4(&self.ctx, self.fn_prefill_q4_gemm, ld.gate_proj, self.pf_x_norm.ptr, 0, self.pf_gate.ptr, t_u32, inter_dim, h_dim, 0)?;
                launch_q4(&self.ctx, self.fn_prefill_q4_gemm, ld.up_proj, self.pf_x_norm.ptr, 0, self.pf_up.ptr, t_u32, inter_dim, h_dim, 0)?;
                {
                    let total_e = t_u32 * inter_dim;
                    let (mut pg, mut pu, mut te) = (self.pf_gate.ptr, self.pf_up.ptr, total_e);
                    let mut params = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut te as *mut _ as *mut c_void,
                    ];
                    unsafe { self.fn_prefill_swiglu.launch(&self.ctx, ((total_e + 255) / 256, 1, 1), (256, 1, 1), 0, &mut params)? };
                }

                // 8. Down projection + residual add into pf_x_cur
                launch_q4(&self.ctx, self.fn_prefill_q4_gemm, ld.down_proj, self.pf_gate.ptr, 0, self.pf_x_cur.ptr, t_u32, h_dim, inter_dim, 1)?;
            }

            offset += chunk_len;
        }

        if head_mode == 1 {
            let last_hidden_ptr = self.pf_x_cur.ptr + ((last_chunk_len - 1) * self.cfg.hidden_size * 4) as u64;
            let mut model = self.model_desc;
            let mut sc = self.scratch;
            let mut px = last_hidden_ptr;
            let mut params = [
                &mut model as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
            ];
            unsafe {
                self.fn_lm_head.launch_cooperative(
                    &self.ctx,
                    (self.num_coop_blocks, 1, 1),
                    (256, 1, 1),
                    self.smem_bytes,
                    &mut params,
                )?;
            }
            self.ctx.synchronize()?;
            let out: Vec<u32> = self.out_tok_buf.copy_to_vec(1)?;
            Ok(out[0])
        } else if head_mode == 3 {
            // Final RMSNorm over last chunk into pf_x_norm (raw FP32 embeddings); skip LM head.
            let (mut px_in, mut pw, mut px_out, mut nt) = (
                self.pf_x_cur.ptr,
                self.model_desc.final_norm,
                self.pf_x_norm.ptr,
                last_chunk_len as u32,
            );
            let mut params = [
                &mut px_in as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut px_out as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
            ];
            unsafe { self.fn_prefill_rmsnorm.launch(&self.ctx, (last_chunk_len as u32, 1, 1), (256, 1, 1), 0, &mut params)? };
            self.ctx.synchronize()?;
            Ok(0)
        } else if head_mode == 4 {
            if let Some((_, _, _, _, tok_idx, vocab_ids)) = &tree_cfg {
                if !tok_idx.is_empty() && !vocab_ids.is_empty() {
                    let (mut px_in, mut pw, mut px_out, mut nt) = (
                        self.pf_x_cur.ptr,
                        self.model_desc.final_norm,
                        self.pf_x_norm.ptr,
                        last_chunk_len as u32,
                    );
                    let mut norm_params = [
                        &mut px_in as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut px_out as *mut _ as *mut c_void,
                        &mut nt as *mut _ as *mut c_void,
                    ];
                    unsafe { self.fn_prefill_rmsnorm.launch(&self.ctx, (last_chunk_len as u32, 1, 1), (256, 1, 1), 0, &mut norm_params)? };

                    let mut model = self.model_desc;
                    let (mut pxn, mut ptidx, mut pvids, mut pout, mut mc, mut kv) = (
                        self.pf_x_norm.ptr,
                        self.pf_subset_tok_idx.ptr,
                        self.pf_subset_vocab_ids.ptr,
                        self.pf_subset_logits.ptr,
                        tok_idx.len() as u32,
                        vocab_ids.len() as u32,
                    );
                    let mut sub_params = [
                        &mut model as *mut _ as *mut c_void,
                        &mut pxn as *mut _ as *mut c_void,
                        &mut ptidx as *mut _ as *mut c_void,
                        &mut pvids as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut mc as *mut _ as *mut c_void,
                        &mut kv as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.fn_lm_subset_batch.launch(
                            &self.ctx,
                            (tok_idx.len() as u32, 1, 1),
                            (256, 1, 1),
                            self.smem_bytes,
                            &mut sub_params,
                        )?;
                    }
                }
            }
            self.ctx.synchronize()?;
            Ok(0)
        } else {
            self.ctx.synchronize()?;
            Ok(0)
        }
    }

    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
    ) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("forward_tokens called with empty slice".to_string());
        }
        if start_pos + tokens.len() > self.max_seq {
            return Err(format!(
                "sequence length {} exceeds max_seq {}",
                start_pos + tokens.len(),
                self.max_seq
            ));
        }
        // Use batched multi-token GEMM prefill for prompts >= 4 tokens;
        // single-token decode (and tiny suffixes) stays on the single-launch cooperative megakernel!
        if tokens.len() >= 4 {
            return self.forward_prefill_batched(tokens, start_pos, compute_logits);
        }
        self.ctx.make_current()?;
        self.tok_id_buf.copy_from_slice(tokens)?;
        let mut model = self.model_desc;
        let mut sc = self.scratch;
        let mut p_toks = self.tok_id_buf.ptr;
        let mut n_toks = tokens.len() as u32;
        let mut s_pos = start_pos as u32;
        let mut comp_l = if compute_logits { 1u32 } else { 0u32 };
        let mut params = [
            &mut model as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut p_toks as *mut _ as *mut c_void,
            &mut n_toks as *mut _ as *mut c_void,
            &mut s_pos as *mut _ as *mut c_void,
            &mut comp_l as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_forward.launch_cooperative(
                &self.ctx,
                (self.num_coop_blocks, 1, 1),
                (256, 1, 1),
                self.smem_bytes,
                &mut params,
            )?;
        }
        self.ctx.synchronize()?;
        if compute_logits {
            let out: Vec<u32> = self.out_tok_buf.copy_to_vec(1)?;
            Ok(out[0])
        } else {
            Ok(0)
        }
    }

    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
        self.logits_buf.copy_to_vec(self.cfg.vocab_size)
    }

    pub fn snapshot_kv(&self, tokens: &[u32]) -> Result<CudaKvSnapshot, String> {
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let elems = tokens.len() * kv_dim;
        let mut k_layers = Vec::with_capacity(self.cfg.num_layers);
        let mut v_layers = Vec::with_capacity(self.cfg.num_layers);
        for l in 0..self.cfg.num_layers {
            k_layers.push(self.k_caches[l].copy_to_vec::<u16>(elems)?);
            v_layers.push(self.v_caches[l].copy_to_vec::<u16>(elems)?);
        }
        Ok(CudaKvSnapshot {
            tokens: tokens.to_vec(),
            k_layers,
            v_layers,
        })
    }

    pub fn restore_kv_prefix(&self, snap: &CudaKvSnapshot, prefix_len: usize) -> Result<(), String> {
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let elems = prefix_len.min(snap.tokens.len()) * kv_dim;
        for l in 0..self.cfg.num_layers {
            self.k_caches[l].copy_from_slice(&snap.k_layers[l][..elems])?;
            self.v_caches[l].copy_from_slice(&snap.v_layers[l][..elems])?;
        }
        Ok(())
    }

    /// Deterministically scrubs every K/V cache VRAM buffer via `cuMemsetD8Async` and syncs the stream.
    /// Enforces zero cross-tenant activation leakage in `--privacy-enclave` mode.
    pub fn zeroize_kv_cache(&mut self) -> Result<(), String> {
        self.ctx.make_current()?;
        for l in 0..self.cfg.num_layers {
            self.ctx.zero_buffer_async(&self.k_caches[l])?;
            self.ctx.zero_buffer_async(&self.v_caches[l])?;
        }
        self.ctx.synchronize()
    }

    /// Compute an L2-normalized last-token hidden-state embedding without running `lm_head`.
    pub fn embed_tokens(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("embed_tokens called with empty token slice".to_string());
        }
        if tokens.len() > self.max_seq {
            return Err(format!(
                "embed_tokens length {} exceeds max_seq {}",
                tokens.len(),
                self.max_seq
            ));
        }
        self.forward_prefill_core(tokens, 0, 3, None)?;
        let last_chunk_len = ((tokens.len() - 1) % PREFILL_CHUNK) + 1;
        let h = self.cfg.hidden_size;
        let all: Vec<f32> = self.pf_x_norm.copy_to_vec(last_chunk_len * h)?;
        let mut out = all[(last_chunk_len - 1) * h..last_chunk_len * h].to_vec();
        crate::compact::normalize_l2_in_place(&mut out);
        Ok(out)
    }

    /// Extract L2-normalized embeddings for multiple token sequences in packed multi-branch batches
    /// (`prefix_len = 0` tree mask), amortizing weight reads across all short inputs in one dispatch.
    pub fn embed_tokens_batch(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, String> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        for (i, seq) in inputs.iter().enumerate() {
            if seq.is_empty() {
                return Err(format!("embed_tokens_batch input {i} must not be empty"));
            }
            if seq.len() > self.max_seq {
                return Err(format!(
                    "embed_tokens_batch input {i} len {} exceeds max_seq {}",
                    seq.len(),
                    self.max_seq
                ));
            }
        }
        let pack_cap = self.max_seq.min(PREFILL_CHUNK);
        let (batches, oversized) = crate::compact::pack_embed_batches(inputs, pack_cap);
        let h = self.cfg.hidden_size;
        let mut results = vec![Vec::new(); inputs.len()];

        for batch in batches {
            if batch.endpoints.len() == 1 {
                let (orig_idx, _) = batch.endpoints[0];
                results[orig_idx] = self.embed_tokens(&inputs[orig_idx])?;
                continue;
            }
            self.forward_prefill_core(
                &batch.tokens,
                0,
                3,
                Some((
                    0,
                    &batch.rope_pos,
                    &batch.kv_pos,
                    &batch.branch_start,
                    &[],
                    &[],
                )),
            )?;
            let all: Vec<f32> = self.pf_x_norm.copy_to_vec(batch.tokens.len() * h)?;
            for (orig_idx, end_tok) in batch.endpoints {
                let mut v = all[end_tok * h..(end_tok + 1) * h].to_vec();
                crate::compact::normalize_l2_in_place(&mut v);
                results[orig_idx] = v;
            }
        }
        for idx in oversized {
            results[idx] = self.embed_tokens(&inputs[idx])?;
        }
        Ok(results)
    }

    /// Score multiple candidate suffixes sharing an already-loaded `[0..prefix_len)` KV prefix
    /// using packed tree-masked attention and a subset `yes/no` LM head.
    pub fn score_tree_candidates_loaded(
        &mut self,
        prefix_len: usize,
        suffixes: &[&[u32]],
        yes_ids: &[u32],
        no_ids: &[u32],
    ) -> Result<Vec<f32>, String> {
        if suffixes.is_empty() {
            return Ok(Vec::new());
        }
        if yes_ids.is_empty() || no_ids.is_empty() {
            return Err("yes_ids and no_ids must be non-empty".to_string());
        }
        let vocab_subset: Vec<u32> = yes_ids.iter().chain(no_ids.iter()).copied().collect();
        let k_vocab = vocab_subset.len();
        if k_vocab > 256 {
            return Err(format!("vocab subset {k_vocab} exceeds max 256"));
        }
        let local_yes: Vec<u32> = (0..yes_ids.len() as u32).collect();
        let local_no: Vec<u32> = (yes_ids.len() as u32..k_vocab as u32).collect();
        let pack_cap = self.max_seq.saturating_sub(prefix_len).min(PREFILL_CHUNK);
        if pack_cap == 0 {
            return Err(format!(
                "No remaining KV capacity after prefix_len={prefix_len} (max_seq={})",
                self.max_seq
            ));
        }

        let mut scores = vec![0.0f32; suffixes.len()];
        let mut i = 0usize;
        while i < suffixes.len() {
            if suffixes[i].is_empty() {
                return Err(format!("Score suffix {i} must not be empty"));
            }
            if suffixes[i].len() > pack_cap {
                let cand = suffixes[i];
                if prefix_len + cand.len() > self.max_seq {
                    return Err(format!(
                        "Score candidate {i} total len {} exceeds max_seq {}",
                        prefix_len + cand.len(),
                        self.max_seq
                    ));
                }
                let chunks: Vec<&[u32]> = cand.chunks(PREFILL_CHUNK).collect();
                let mut offset = 0usize;
                for (ci, chunk) in chunks.iter().enumerate() {
                    let is_last = ci + 1 == chunks.len();
                    let mut rope_pos = Vec::with_capacity(chunk.len());
                    let mut kv_pos = Vec::with_capacity(chunk.len());
                    let mut branch_start = Vec::with_capacity(chunk.len());
                    for k in 0..chunk.len() {
                        let p = (prefix_len + offset + k) as u32;
                        rope_pos.push(p);
                        kv_pos.push(p);
                        branch_start.push(prefix_len as u32);
                    }
                    let tok_idx = if is_last {
                        vec![(chunk.len() - 1) as u32]
                    } else {
                        Vec::new()
                    };
                    self.forward_prefill_core(
                        chunk,
                        prefix_len + offset,
                        if is_last { 4 } else { 0 },
                        Some((
                            prefix_len,
                            &rope_pos,
                            &kv_pos,
                            &branch_start,
                            &tok_idx,
                            &vocab_subset,
                        )),
                    )?;
                    offset += chunk.len();
                }
                let sub_logits: Vec<f32> = self.pf_subset_logits.copy_to_vec(k_vocab)?;
                scores[i] = crate::compact::score_yes_no_logits(&sub_logits, &local_yes, &local_no);
                i += 1;
                continue;
            }

            let mut pack_toks: Vec<u32> = Vec::with_capacity(pack_cap);
            let mut rope_pos: Vec<u32> = Vec::with_capacity(pack_cap);
            let mut kv_pos: Vec<u32> = Vec::with_capacity(pack_cap);
            let mut branch_start: Vec<u32> = Vec::with_capacity(pack_cap);
            let mut tok_idx: Vec<u32> = Vec::new();
            let mut pack_cand_indices: Vec<usize> = Vec::new();

            while i < suffixes.len()
                && !suffixes[i].is_empty()
                && pack_toks.len() + suffixes[i].len() <= pack_cap
            {
                let cand = suffixes[i];
                let b_kv_start = (prefix_len + pack_toks.len()) as u32;
                for (k, &tok) in cand.iter().enumerate() {
                    let kv_slot = (prefix_len + pack_toks.len()) as u32;
                    pack_toks.push(tok);
                    rope_pos.push((prefix_len + k) as u32);
                    kv_pos.push(kv_slot);
                    branch_start.push(b_kv_start);
                }
                tok_idx.push((pack_toks.len() - 1) as u32);
                pack_cand_indices.push(i);
                i += 1;
            }

            self.forward_prefill_core(
                &pack_toks,
                prefix_len,
                4,
                Some((
                    prefix_len,
                    &rope_pos,
                    &kv_pos,
                    &branch_start,
                    &tok_idx,
                    &vocab_subset,
                )),
            )?;
            let n_packed = pack_cand_indices.len();
            let sub_logits: Vec<f32> = self.pf_subset_logits.copy_to_vec(n_packed * k_vocab)?;
            for (local_m, &orig_idx) in pack_cand_indices.iter().enumerate() {
                let slice = &sub_logits[local_m * k_vocab..(local_m + 1) * k_vocab];
                scores[orig_idx] =
                    crate::compact::score_yes_no_logits(slice, &local_yes, &local_no);
            }
        }
        Ok(scores)
    }

    /// Freshly prefill `prefix_tokens` (if non-empty) and score all candidates in a packed tree pass.
    pub fn score_tree_candidates(
        &mut self,
        prefix_tokens: &[u32],
        suffixes: &[&[u32]],
        yes_ids: &[u32],
        no_ids: &[u32],
    ) -> Result<(Vec<f32>, usize), String> {
        if !prefix_tokens.is_empty() {
            self.forward_tokens(prefix_tokens, 0, false)?;
        }
        let scores =
            self.score_tree_candidates_loaded(prefix_tokens.len(), suffixes, yes_ids, no_ids)?;
        Ok((scores, 0))
    }
}

/// Benchmarks our vectorized `uint4` + shared-`x` Q4 matvec directly against A100 HBM ceiling.
pub fn bench_vectorized_q4_smem() -> Result<(f64, f64), String> {
    let ctx = CudaContext::new(0)?;
    let header = "\
        #define HIDDEN_SIZE 4096U\n\
        #define INTER_SIZE 14336U\n\
        #define NUM_LAYERS 1U\n\
        #define NUM_Q_HEADS 32U\n\
        #define NUM_KV_HEADS 8U\n\
        #define HEAD_DIM 128U\n\
        #define GQA_RATIO 4U\n\
        #define ROTARY_HALF 64U\n\
        #define VOCAB_SIZE 1024U\n\
        #define RMS_EPS 1e-6f\n\
        #define SMEM_VEC_CAP 4096U\n\
        #define MAX_ATTN_SPLITS 8U\n";
    let full = format!("{header}\n{DENSE_CU_SRC}");
    let module = ctx.compile_cu("dense_bench_q4.cu", &full, &[])?;
    let func = module.function("bench_q4_vec_smem")?;

    let m: u32 = 14336;
    let k: u32 = 4096;
    let u4_per_row = (k / 32) as usize;
    let groups = (k / 64) as usize;
    let d_w = ctx.alloc_zeros(m as usize * u4_per_row * 16)?;
    let d_sb = ctx.alloc_zeros(m as usize * groups * 4)?;
    let d_x = ctx.alloc_zeros(k as usize * 4)?;
    let d_y = ctx.alloc_zeros(m as usize * 4)?;

    let mut pw = d_w.ptr;
    let mut psb = d_sb.ptr;
    let mut px = d_x.ptr;
    let mut py = d_y.ptr;
    let mut pm = m;
    let mut pk = k;
    let mut params = [
        &mut pw as *mut _ as *mut c_void,
        &mut psb as *mut _ as *mut c_void,
        &mut px as *mut _ as *mut c_void,
        &mut py as *mut _ as *mut c_void,
        &mut pm as *mut _ as *mut c_void,
        &mut pk as *mut _ as *mut c_void,
    ];
    // Exact CPU FP32 parity check on M=64, K=512 before timing
    {
        let pm: u32 = 64;
        let pk: u32 = 512;
        let p_words = (pk / 8) as usize;
        let p_grps = (pk / 64) as usize;
        let mut h_w = vec![0u32; pm as usize * p_words];
        let mut h_sb = vec![0u32; pm as usize * p_grps];
        let mut seed: u32 = 0x51a7_beef;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed };
        for v in &mut h_w { *v = next(); }
        for v in &mut h_sb {
            let s16 = f32_to_f16(0.01 + ((next() & 255) as f32 / 255.0) * 0.05);
            let b16 = f32_to_f16(-0.2 + ((next() & 255) as f32 / 255.0) * 0.4);
            *v = (s16 as u32) | ((b16 as u32) << 16);
        }
        let h_x: Vec<f32> = (0..pk).map(|i| ((i as f32 * 0.17).sin()) * 2.5).collect();
        let mut cpu_y = vec![0.0f32; pm as usize];
        for r in 0..pm as usize {
            let mut sum = 0.0f32;
            for g in 0..p_grps {
                let sbv = h_sb[r * p_grps + g];
                let s = f16_to_f32((sbv & 0xffff) as u16);
                let b = f16_to_f32((sbv >> 16) as u16);
                for wi in 0..8 {
                    let w = h_w[r * p_words + g * 8 + wi];
                    for nib in 0..8 {
                        let q = ((w >> (nib * 4)) & 0xf) as f32;
                        sum += (q * s + b) * h_x[g * 64 + wi * 8 + nib];
                    }
                }
            }
            cpu_y[r] = sum;
        }
        let dw = ctx.alloc_from_slice(&h_w)?;
        let dsb = ctx.alloc_from_slice(&h_sb)?;
        let dx = ctx.alloc_from_slice(&h_x)?;
        let dy = ctx.alloc_zeros(pm as usize * 4)?;
        let (mut pw, mut psb, mut px, mut py, mut lm, mut lk) = (dw.ptr, dsb.ptr, dx.ptr, dy.ptr, pm, pk);
        let mut params = [
            &mut pw as *mut _ as *mut c_void,
            &mut psb as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut lm as *mut _ as *mut c_void,
            &mut lk as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(&ctx, ((pm + 7) / 8, 1, 1), (256, 1, 1), (pk / 32) * 33 * 4, &mut params)? };
        ctx.synchronize()?;
        let gpu_y: Vec<f32> = dy.copy_to_vec(pm as usize)?;
        let max_err = cpu_y.iter().zip(gpu_y.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        if max_err > 1e-3 {
            return Err(format!("q4_row_dot_smem_fp32 parity failed: max_err={max_err:.4e} (cpu[0]={} gpu[0]={})", cpu_y[0], gpu_y[0]));
        }

        // Also verify Tensor Core WMMA prefill_q4_gemm_batch on non-aligned T=70, M=130, K=512
        let fn_wmma = module.function("prefill_q4_gemm_batch")?;
        let wt: u32 = 70;
        let wm: u32 = 130;
        let wk: u32 = 512;
        let ww = (wk / 8) as usize;
        let wg = (wk / 64) as usize;
        let mut h_ww = vec![0u32; wm as usize * ww];
        let mut h_wsb = vec![0u32; wm as usize * wg];
        for v in &mut h_ww { *v = next(); }
        for v in &mut h_wsb {
            let s16 = f32_to_f16(0.01 + ((next() & 255) as f32 / 255.0) * 0.04);
            let b16 = f32_to_f16(-0.15 + ((next() & 255) as f32 / 255.0) * 0.3);
            *v = (s16 as u32) | ((b16 as u32) << 16);
        }
        let h_wx: Vec<f32> = (0..(wt as usize * wk as usize))
            .map(|i| ((i as f32 * 0.07).cos()) * 1.5)
            .collect();
        let mut cpu_wy = vec![0.0f32; wt as usize * wm as usize];
        for ti in 0..wt as usize {
            for r in 0..wm as usize {
                let mut sum = 0.0f32;
                for g in 0..wg {
                    let sbv = h_wsb[r * wg + g];
                    let s = f16_to_f32((sbv & 0xffff) as u16);
                    let b = f16_to_f32((sbv >> 16) as u16);
                    for wi in 0..8 {
                        let w = h_ww[r * ww + g * 8 + wi];
                        for nib in 0..8 {
                            let q = ((w >> (nib * 4)) & 0xf) as f32;
                            sum += (q * s + b) * h_wx[ti * wk as usize + g * 64 + wi * 8 + nib];
                        }
                    }
                }
                cpu_wy[ti * wm as usize + r] = sum;
            }
        }
        let d_ww = ctx.alloc_from_slice(&h_ww)?;
        let d_wsb = ctx.alloc_from_slice(&h_wsb)?;
        let d_wx = ctx.alloc_from_slice(&h_wx)?;
        let d_wy = ctx.alloc_zeros(wt as usize * wm as usize * 4)?;
        let (mut pw2, mut psb2, mut px2, mut pb2, mut py2) = (d_ww.ptr, d_wsb.ptr, d_wx.ptr, 0u64, d_wy.ptr);
        let (mut lwt, mut lwm, mut lwk, mut lar) = (wt, wm, wk, 0u32);
        let mut wparams = [
            &mut pw2 as *mut _ as *mut c_void,
            &mut psb2 as *mut _ as *mut c_void,
            &mut px2 as *mut _ as *mut c_void,
            &mut pb2 as *mut _ as *mut c_void,
            &mut py2 as *mut _ as *mut c_void,
            &mut lwt as *mut _ as *mut c_void,
            &mut lwm as *mut _ as *mut c_void,
            &mut lwk as *mut _ as *mut c_void,
            &mut lar as *mut _ as *mut c_void,
        ];
        unsafe { fn_wmma.launch(&ctx, ((wm + 63) / 64, (wt + 63) / 64, 1), (256, 1, 1), 0, &mut wparams)? };
        ctx.synchronize()?;
        let gpu_wy: Vec<f32> = d_wy.copy_to_vec(wt as usize * wm as usize)?;
        let wmax_err = cpu_wy.iter().zip(gpu_wy.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        if wmax_err > 5e-2 {
            return Err(format!("WMMA prefill_q4_gemm_batch parity failed: max_err={wmax_err:.4e} (cpu[0]={} gpu[0]={})", cpu_wy[0], gpu_wy[0]));
        }
        eprintln!("[sinter-cuda] WMMA Tensor Core Q4 GEMM parity PASS (T={wt}, M={wm}, K={wk}, max_err={wmax_err:.4e})");
    }

    let grid = ((m + 7) / 8, 1, 1);
    let smem = (k / 32) * 33 * 4;
    unsafe { func.launch(&ctx, grid, (256, 1, 1), smem, &mut params)? };
    ctx.synchronize()?;
    let iters = 30;
    let ms = ctx.time_gpu_ms(|| {
        for _ in 0..iters {
            unsafe { func.launch(&ctx, grid, (256, 1, 1), smem, &mut params)? };
        }
        Ok(())
    })?;
    let per_ms = ms / iters as f64;
    let total_bytes = (m as f64 * u4_per_row as f64 * 16.0) + (m as f64 * groups as f64 * 4.0);
    let gbps = (total_bytes / 1e9) / (per_ms / 1000.0);
    Ok((per_ms, gbps))
}
