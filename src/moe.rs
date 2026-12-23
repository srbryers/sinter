use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputePipelineState};
use serde_json::Value;

use crate::config::StandardMoeConfig;
use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, DecodeCommandSlot, Metal4Context};
use crate::model::StateSnapshot;
use crate::weights::QWeight;

const PACK_SHADER: &str = include_str!("../shaders/pack.metal");
const MOE_SHADER: &str = include_str!("../shaders/moe.metal");

pub const MOE_PREFILL_CHUNK: usize = 128;
pub const MOE_MAX_SPEC_B: usize = 4;
pub const MOE_BURST_CHUNK: usize = 32;
pub const MOE_MAX_BATCH_SLOTS: usize = 8;
const MOE_MULTI_SLOT_META_STRIDE: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeMultiSlotMeta {
    k_caches: [u64; MOE_MAX_BATCH_SLOTS],
    v_caches: [u64; MOE_MAX_BATCH_SLOTS],
    slot_pos: [u32; MOE_MAX_BATCH_SLOTS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackQ4Args {
    total_rows: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GridBarrier {
    count: u32,
    _pad0: [u32; 31],
    epoch: u32,
    _pad1: [u32; 31],
}

impl GridBarrier {
    const ZERO: Self = Self {
        count: 0,
        _pad0: [0; 31],
        epoch: 0,
        _pad1: [0; 31],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeLayerDesc {
    input_layernorm: u64,
    post_attention_layernorm: u64,
    q_p: u64,
    k_p: u64,
    v_p: u64,
    q_bias: u64,
    k_bias: u64,
    v_bias: u64,
    q_norm: u64,
    k_norm: u64,
    k_cache: u64,
    v_cache: u64,
    o_p: u64,
    router_w: u64,
    sw_gate_up_p: u64,
    sw_down_p: u64,
    sh_gate_up_p: u64,
    sh_down_p: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeScratchDesc {
    hidden: u64,
    x_raw: u64,
    x_scaled: u64,
    x_gsum: u64,
    q_tmp: u64,
    k_tmp: u64,
    v_tmp: u64,
    attn_scaled: u64,
    attn_gsum: u64,
    router_logits: u64,
    top_ids: u64,
    top_weights: u64,
    shared_gate: u64,
    inter: u64,
    inter_scaled: u64,
    inter_gsum: u64,
    final_scaled: u64,
    final_gsum: u64,
    embed_p: u64,
    final_norm_w: u64,
    lm_p: u64,
    logits: u64,
    part_val: u64,
    part_idx: u64,
    out_id: u64,
    out_val: u64,
    burst_tokens: u64,
    burst_count: u64,
    burst_next_tok: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeRunArgs {
    token_id: u32,
    pos: u32,
    max_seq: u32,
    num_layers: u32,
    eps: f32,
    stage_mask: u32,
    vocab_size: u32,
    num_steps: u32,
    eos0: u32,
    eos1: u32,
    eos2: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeLmArgs {
    vocab_size: u32,
    b: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeBatchArgs {
    b: u32,
    start_pos: u32,
    max_seq: u32,
    m: u32,
    k: u32,
    add_residual: u32,
    has_bias: u32,
    eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct MoeLayerWeights {
    pub input_layernorm: u64,
    pub post_attention_layernorm: u64,
    pub q_proj: QWeight,
    pub k_proj: QWeight,
    pub v_proj: QWeight,
    pub q_bias: u64,
    pub k_bias: u64,
    pub v_bias: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub o_proj: QWeight,
    pub router_w: u64,
    pub sw_gate_up: QWeight,
    pub sw_down: QWeight,
    pub sh_gate_up: u64,
    pub sh_down: u64,
}

pub struct MoeWeights {
    #[allow(dead_code)]
    private_arenas: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub total_weight_bytes: u64,
    pub load_seconds: f64,
    pub is_f16: bool,
    pub has_qk_norm: bool,
    pub qk_norm_full: bool,
    pub has_qkv_bias: bool,
    pub has_shared_expert: bool,
    pub has_shared_gate: bool,
    pub embed_tokens: QWeight,
    pub layers: Vec<MoeLayerWeights>,
    pub final_norm: u64,
    pub lm_head: QWeight,
}

struct TensorEntry {
    gpu_addr: u64,
    cpu_ptr: *const u8,
    dtype: String,
    shape: Vec<usize>,
    byte_len: usize,
}

struct RawQ4 {
    w: u64,
    s: u64,
    b: u64,
    total_rows: usize,
    m: u32,
    k: u32,
}

#[allow(dead_code)]
enum PackJob {
    Q4 {
        w: u64,
        s: u64,
        b: u64,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    Q4GateUp {
        gw: u64,
        gs: u64,
        gb: u64,
        uw: u64,
        us: u64,
        ub: u64,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    RawCopy {
        src: u64,
        dst_off: usize,
        count_u32: u32,
    },
}

fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn packed_q4_bytes(total_rows: usize, k: usize) -> usize {
    total_rows * (k / 64) * 36
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = 127i32 - 14;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            f32::from_bits(sign | ((e as u32) << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (frac << 13))
    }
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let round = (m >> (shift - 1)) & 1;
        return sign | (((m >> shift) + round) as u16);
    }
    let round = (frac >> 12) & 1;
    let mant = (frac >> 13) + round;
    if mant >= 0x400 {
        sign | (((new_exp as u16) + 1) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | (mant as u16)
    }
}

fn read_sb_val(ptr: *const u8, idx: usize, dtype: &str) -> f32 {
    let raw = unsafe { *(ptr as *const u16).add(idx) };
    if dtype == "F16" {
        f16_to_f32(raw)
    } else {
        bf16_to_f32(raw)
    }
}

struct ArenaPlanner {
    size: usize,
    jobs: Vec<PackJob>,
}

impl ArenaPlanner {
    fn new() -> Self {
        Self {
            size: 0,
            jobs: Vec::with_capacity(128),
        }
    }

    fn reserve(&mut self, bytes: usize) -> usize {
        let off = align256(self.size);
        self.size = off + bytes;
        off
    }

    fn plan_raw_addr(&mut self, gpu_addr: u64, byte_len: usize) -> usize {
        assert_eq!(byte_len % 4, 0, "expected 4-byte aligned raw tensor");
        let off = self.reserve(byte_len);
        self.jobs.push(PackJob::RawCopy {
            src: gpu_addr,
            dst_off: off,
            count_u32: (byte_len / 4) as u32,
        });
        off
    }

    fn plan_raw(&mut self, entry: &TensorEntry) -> usize {
        self.plan_raw_addr(entry.gpu_addr, entry.byte_len)
    }

    fn plan_q4(&mut self, raw: RawQ4) -> (usize, u32, u32) {
        let bytes = packed_q4_bytes(raw.total_rows, raw.k as usize);
        let off = self.reserve(bytes);
        self.jobs.push(PackJob::Q4 {
            w: raw.w,
            s: raw.s,
            b: raw.b,
            dst_off: off,
            total_rows: raw.total_rows as u32,
            k: raw.k,
        });
        (off, raw.m, raw.k)
    }

    fn plan_q4_gate_up(&mut self, gate: RawQ4, up: RawQ4) -> (usize, u32, u32) {
        assert_eq!(gate.total_rows, up.total_rows);
        assert_eq!(gate.k, up.k);
        let bytes = packed_q4_bytes(gate.total_rows, gate.k as usize) * 2;
        let off = self.reserve(bytes);
        self.jobs.push(PackJob::Q4GateUp {
            gw: gate.w,
            gs: gate.s,
            gb: gate.b,
            uw: up.w,
            us: up.s,
            ub: up.b,
            dst_off: off,
            total_rows: gate.total_rows as u32,
            k: gate.k,
        });
        (off, gate.m, gate.k)
    }
}

fn require_tensor<'a>(
    map: &'a HashMap<String, TensorEntry>,
    name: &str,
    expected_dtype: &str,
    expected_shape: &[usize],
) -> Result<&'a TensorEntry, String> {
    let t = map.get(name).ok_or_else(|| format!("Missing tensor: {name}"))?;
    if t.dtype != expected_dtype {
        return Err(format!(
            "Tensor {name} dtype mismatch: expected {expected_dtype}, got {}",
            t.dtype
        ));
    }
    if t.shape != expected_shape {
        return Err(format!(
            "Tensor {name} shape mismatch: expected {expected_shape:?}, got {:?}",
            t.shape
        ));
    }
    Ok(t)
}

fn find_q4(
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    sb_dtype: &str,
    m: usize,
    k: usize,
) -> Result<RawQ4, String> {
    let w = require_tensor(map, &format!("{prefix}.weight"), "U32", &[m, k / 8])?;
    let s = require_tensor(map, &format!("{prefix}.scales"), sb_dtype, &[m, k / 64])?;
    let b = require_tensor(map, &format!("{prefix}.biases"), sb_dtype, &[m, k / 64])?;
    Ok(RawQ4 {
        w: w.gpu_addr,
        s: s.gpu_addr,
        b: b.gpu_addr,
        total_rows: m,
        m: m as u32,
        k: k as u32,
    })
}

fn find_q4_3d(
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    sb_dtype: &str,
    e: usize,
    m: usize,
    k: usize,
) -> Result<RawQ4, String> {
    let w = require_tensor(map, &format!("{prefix}.weight"), "U32", &[e, m, k / 8])?;
    let s = require_tensor(map, &format!("{prefix}.scales"), sb_dtype, &[e, m, k / 64])?;
    let b = require_tensor(map, &format!("{prefix}.biases"), sb_dtype, &[e, m, k / 64])?;
    Ok(RawQ4 {
        w: w.gpu_addr,
        s: s.gpu_addr,
        b: b.gpu_addr,
        total_rows: e * m,
        m: m as u32,
        k: k as u32,
    })
}

/// Convert any router weight tensor (raw BF16/F16, Q8, or Q4) into contiguous FP16 `[rows, k]`.
fn convert_router_to_f16(
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    rows: usize,
    k: usize,
    dst: &mut [u16],
) -> Result<(), String> {
    let w_name = format!("{prefix}.weight");
    let w = map
        .get(&w_name)
        .ok_or_else(|| format!("Missing MoE router tensor: {w_name}"))?;
    assert_eq!(dst.len(), rows * k);

    if w.dtype == "F16" || w.dtype == "BF16" {
        if w.shape != [rows, k] {
            return Err(format!("Router {w_name} shape mismatch: expected [{rows}, {k}], got {:?}", w.shape));
        }
        if w.dtype == "F16" {
            let src = unsafe { std::slice::from_raw_parts(w.cpu_ptr as *const u16, rows * k) };
            dst.copy_from_slice(src);
        } else {
            let src = unsafe { std::slice::from_raw_parts(w.cpu_ptr as *const u16, rows * k) };
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                *d = f32_to_f16(bf16_to_f32(b));
            }
        }
        return Ok(());
    }

    if w.dtype == "F32" {
        if w.shape != [rows, k] {
            return Err(format!("Router {w_name} shape mismatch: expected [{rows}, {k}], got {:?}", w.shape));
        }
        let src = unsafe { std::slice::from_raw_parts(w.cpu_ptr as *const f32, rows * k) };
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = f32_to_f16(v);
        }
        return Ok(());
    }

    if w.dtype == "U32" {
        let s = map
            .get(&format!("{prefix}.scales"))
            .ok_or_else(|| format!("Missing router scales: {prefix}.scales"))?;
        let b = map
            .get(&format!("{prefix}.biases"))
            .ok_or_else(|| format!("Missing router biases: {prefix}.biases"))?;
        let groups = k / 64;
        if w.shape == [rows, k / 4] {
            // Q8 quantized router (4 bytes per U32 word = 4 uint8 weights)
            let w_u32 = unsafe { std::slice::from_raw_parts(w.cpu_ptr as *const u32, rows * (k / 4)) };
            for r in 0..rows {
                for g in 0..groups {
                    let sc = read_sb_val(s.cpu_ptr, r * groups + g, &s.dtype);
                    let bi = read_sb_val(b.cpu_ptr, r * groups + g, &b.dtype);
                    let w_base = r * (k / 4) + g * 16;
                    let d_base = r * k + g * 64;
                    for wi in 0..16 {
                        let word = w_u32[w_base + wi];
                        for byte_i in 0..4 {
                            let q = ((word >> (byte_i * 8)) & 0xFF) as f32;
                            dst[d_base + wi * 4 + byte_i] = f32_to_f16(q * sc + bi);
                        }
                    }
                }
            }
            return Ok(());
        } else if w.shape == [rows, k / 8] {
            // Q4 quantized router (8 nibbles per U32 word)
            let w_u32 = unsafe { std::slice::from_raw_parts(w.cpu_ptr as *const u32, rows * (k / 8)) };
            for r in 0..rows {
                for g in 0..groups {
                    let sc = read_sb_val(s.cpu_ptr, r * groups + g, &s.dtype);
                    let bi = read_sb_val(b.cpu_ptr, r * groups + g, &b.dtype);
                    let w_base = r * (k / 8) + g * 8;
                    let d_base = r * k + g * 64;
                    for wi in 0..8 {
                        let word = w_u32[w_base + wi];
                        for nib in 0..8 {
                            let q = ((word >> (nib * 4)) & 0xF) as f32;
                            dst[d_base + wi * 8 + nib] = f32_to_f16(q * sc + bi);
                        }
                    }
                }
            }
            return Ok(());
        }
    }

    Err(format!(
        "Unsupported router tensor {w_name}: dtype={} shape={:?}",
        w.dtype, w.shape
    ))
}

impl MoeWeights {
    pub fn load(ctx: &mut Metal4Context, model_dir: &Path, cfg: &StandardMoeConfig) -> Result<Self, String> {
        let t0 = Instant::now();
        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_files: Vec<String> = if index_path.is_file() {
            let index_text = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("Failed reading {}: {e}", index_path.display()))?;
            let index_json: Value = serde_json::from_str(&index_text)
                .map_err(|e| format!("Invalid index JSON: {e}"))?;
            let weight_map = index_json["weight_map"]
                .as_object()
                .ok_or("Missing weight_map in model.safetensors.index.json")?;
            let mut set = BTreeSet::new();
            for v in weight_map.values() {
                if let Some(s) = v.as_str() {
                    set.insert(s.to_string());
                }
            }
            set.into_iter().collect()
        } else if model_dir.join("model.safetensors").is_file() {
            vec!["model.safetensors".to_string()]
        } else {
            return Err(format!("No safetensors weights found in {}", model_dir.display()));
        };

        struct TensorLoc {
            shard_idx: usize,
            file_offset: u64,
            byte_len: usize,
            dtype: String,
            shape: Vec<usize>,
        }
        struct SendPtr(*mut u8);
        unsafe impl Send for SendPtr {}

        let mut shard_paths: Vec<std::path::PathBuf> = Vec::with_capacity(shard_files.len());
        let mut tensor_locs: HashMap<String, TensorLoc> = HashMap::with_capacity(2048);

        for fname in &shard_files {
            let shard_idx = shard_paths.len();
            let path = model_dir.join(fname);
            let mut file = File::open(&path)
                .map_err(|e| format!("Failed opening {}: {e}", path.display()))?;
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)
                .map_err(|e| format!("Header len read failed for {fname}: {e}"))?;
            let header_len = u64::from_le_bytes(len_buf) as usize;
            let mut hdr_bytes = vec![0u8; header_len];
            file.read_exact(&mut hdr_bytes)
                .map_err(|e| format!("Header read failed for {fname}: {e}"))?;
            let data_start = 8u64 + header_len as u64;
            let hdr: Value = serde_json::from_slice(&hdr_bytes)
                .map_err(|e| format!("Header JSON parse failed for {fname}: {e}"))?;
            let obj = hdr.as_object().ok_or("Safetensors header is not an object")?;

            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = meta["dtype"].as_str().ok_or("Missing dtype")?.to_string();
                let shape: Vec<usize> = meta["shape"]
                    .as_array()
                    .ok_or("Missing shape")?
                    .iter()
                    .map(|x| x.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offs = meta["data_offsets"].as_array().ok_or("Missing data_offsets")?;
                let start = offs[0].as_u64().unwrap_or(0);
                let end = offs[1].as_u64().unwrap_or(0);
                tensor_locs.insert(
                    name.clone(),
                    TensorLoc {
                        shard_idx,
                        file_offset: data_start + start,
                        byte_len: (end - start) as usize,
                        dtype,
                        shape,
                    },
                );
            }
            shard_paths.push(path);
        }

        let wn = &cfg.weight_names;
        let norm_loc = tensor_locs
            .get(wn.final_norm.as_str())
            .ok_or_else(|| format!("Missing `{}` in MoE checkpoint", wn.final_norm))?;
        let sb_dtype = norm_loc.dtype.clone();
        if sb_dtype != "BF16" && sb_dtype != "F16" {
            return Err(format!("Unsupported scale/norm dtype `{sb_dtype}` (expected BF16 or F16)"));
        }
        let is_f16 = sb_dtype == "F16";

        let l0 = wn.layer_prefix(0);
        let has_qk_norm = tensor_locs.contains_key(&format!("{l0}.{}.{}", wn.attn_prefix, wn.q_norm))
            && tensor_locs.contains_key(&format!("{l0}.{}.{}", wn.attn_prefix, wn.k_norm));
        let has_qkv_bias = tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.q_proj))
            || tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.k_proj))
            || tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.v_proj));

        let mlp_key = if let Some(explicit) = wn.mlp_prefix.as_deref() {
            explicit
        } else if tensor_locs.contains_key(&format!("{l0}.block_sparse_mlp.{}.weight", wn.router_gate)) {
            "block_sparse_mlp"
        } else {
            "mlp"
        };
        let has_shared_expert = cfg.shared_expert_intermediate_size > 0
            && tensor_locs.contains_key(&format!("{l0}.{mlp_key}.{}.{}.weight", wn.shared_expert_prefix, wn.gate_proj));
        let has_shared_gate = has_shared_expert
            && tensor_locs.contains_key(&format!("{l0}.{mlp_key}.{}.weight", wn.shared_expert_gate));

        let pack_lib = ctx.compile_library(PACK_SHADER)?;
        let p_pack_q4 = ctx.make_pipeline(&pack_lib, "pack_q4_rows", false, None)?;
        let p_pack_gu = ctx.make_pipeline(&pack_lib, "pack_q4_gate_up_rows", false, None)?;
        let p_copy_u32 = ctx.make_pipeline(&pack_lib, "copy_raw_u32", false, None)?;

        let stage_batch = |ctx: &Metal4Context,
                           names: &[String]|
         -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, HashMap<String, TensorEntry>), String> {
            let mut per_shard: HashMap<usize, Vec<(u64, usize, usize)>> = HashMap::new();
            let mut layout: Vec<(&String, &TensorLoc, usize)> = Vec::with_capacity(names.len());
            let mut cur_off = 0usize;
            for name in names {
                if let Some(loc) = tensor_locs.get(name) {
                    let dst_off = align64(cur_off);
                    per_shard
                        .entry(loc.shard_idx)
                        .or_default()
                        .push((loc.file_offset, dst_off, loc.byte_len));
                    layout.push((name, loc, dst_off));
                    cur_off = dst_off + loc.byte_len;
                }
            }
            let staging_bytes = align64(cur_off).max(64);
            let buf = ctx.alloc_shared_untracked(staging_bytes)?;
            let base_gpu = buf.gpuAddress();
            let base_ptr = buf.contents().as_ptr() as *mut u8;

            let mut shard_tasks: Vec<(&std::path::PathBuf, Vec<(u64, usize, usize)>, SendPtr)> =
                Vec::with_capacity(per_shard.len());
            for (shard_idx, mut jobs) in per_shard {
                jobs.sort_by_key(|x| x.0);
                shard_tasks.push((&shard_paths[shard_idx], jobs, SendPtr(base_ptr)));
            }

            let load_err: Result<(), String> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(shard_tasks.len());
                for (path, jobs, ptr) in shard_tasks {
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        let ptr = ptr;
                        let file = File::open(path)
                            .map_err(|e| format!("Failed opening {}: {e}", path.display()))?;
                        let base = ptr.0;
                        for (file_off, dst_off, len) in jobs {
                            let slice = unsafe { std::slice::from_raw_parts_mut(base.add(dst_off), len) };
                            file.read_exact_at(slice, file_off)
                                .map_err(|e| format!("pread failed on {} @ {file_off}: {e}", path.display()))?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| "MoE shard loader thread panicked".to_string())??;
                }
                Ok(())
            });
            load_err?;

            let mut tensor_map = HashMap::with_capacity(layout.len() * 2);
            for (name, loc, dst_off) in layout {
                tensor_map.insert(
                    name.clone(),
                    TensorEntry {
                        gpu_addr: base_gpu + dst_off as u64,
                        cpu_ptr: unsafe { base_ptr.add(dst_off) },
                        dtype: loc.dtype.clone(),
                        shape: loc.shape.clone(),
                        byte_len: loc.byte_len,
                    },
                );
            }
            Ok((buf, tensor_map))
        };

        let execute_pack_arena = |ctx: &mut Metal4Context,
                                  planner: &ArenaPlanner,
                                  staging_bufs: &[&Retained<ProtocolObject<dyn MTLBuffer>>]|
         -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, u64, u64), String> {
            let alloc_sz = align256(planner.size).max(256);
            let priv_buf = ctx.alloc_private(alloc_sz)?;
            let priv_addr = priv_buf.gpuAddress();

            let staging_rs = ctx.new_residency_set(staging_bufs.len() + 2)?;
            for b in staging_bufs {
                staging_rs.add_buffer(b);
            }
            let args_buf = ctx.alloc_shared_untracked((planner.jobs.len() * 16).max(256))?;
            staging_rs.add_buffer(&args_buf);
            staging_rs.commit();
            staging_rs.request_residency();
            ctx.commit_residency();

            {
                let args_ptr = args_buf.contents().as_ptr() as *mut u8;
                let cb = ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
                let enc = cb.computeCommandEncoder().ok_or("MoE pack encoder failed")?;

                for (idx, job) in planner.jobs.iter().enumerate() {
                    let arg_off = (idx * 16) as u64;
                    match *job {
                        PackJob::Q4 { w, s, b, dst_off, total_rows, k } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) = PackQ4Args { total_rows, k };
                            }
                            enc.setComputePipelineState(&p_pack_q4);
                            ctx.bind_addr(w, 0);
                            ctx.bind_addr(s, 1);
                            ctx.bind_addr(b, 2);
                            ctx.bind_addr(priv_addr + dst_off as u64, 3);
                            ctx.bind_addr(args_buf.gpuAddress() + arg_off, 4);
                            enc.setArgumentTable(Some(&ctx.arg_table));
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size((total_rows as usize + 7) / 8, 1, 1),
                                mtl_size(256, 1, 1),
                            );
                        }
                        PackJob::Q4GateUp { gw, gs, gb, uw, us, ub, dst_off, total_rows, k } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) = PackQ4Args { total_rows, k };
                            }
                            enc.setComputePipelineState(&p_pack_gu);
                            ctx.bind_addr(gw, 0);
                            ctx.bind_addr(gs, 1);
                            ctx.bind_addr(gb, 2);
                            ctx.bind_addr(uw, 3);
                            ctx.bind_addr(us, 4);
                            ctx.bind_addr(ub, 5);
                            ctx.bind_addr(priv_addr + dst_off as u64, 6);
                            ctx.bind_addr(args_buf.gpuAddress() + arg_off, 7);
                            enc.setArgumentTable(Some(&ctx.arg_table));
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size((total_rows as usize + 7) / 8, 1, 1),
                                mtl_size(256, 1, 1),
                            );
                        }
                        PackJob::RawCopy { src, dst_off, count_u32 } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut u32) = count_u32;
                            }
                            enc.setComputePipelineState(&p_copy_u32);
                            ctx.bind_addr(src, 0);
                            ctx.bind_addr(priv_addr + dst_off as u64, 1);
                            ctx.bind_addr(args_buf.gpuAddress() + arg_off, 2);
                            enc.setArgumentTable(Some(&ctx.arg_table));
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size((count_u32 as usize + 255) / 256, 1, 1),
                                mtl_size(256, 1, 1),
                            );
                        }
                    }
                }
                enc.endEncoding();
                ctx.submit_and_wait4(&cb)?;
            }

            staging_rs.remove_all();
            staging_rs.commit();
            drop(args_buf);
            drop(staging_rs);
            Ok((priv_buf, priv_addr, alloc_sz as u64))
        };

        let h = cfg.hidden_size;
        let i_dim = cfg.moe_intermediate_size;
        let sh_dim = cfg.shared_expert_intermediate_size;
        let num_exp = cfg.num_experts;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim;
        let v = cfg.vocab_size;

        let layers_per_arena = 4usize;
        let mut private_arenas = Vec::with_capacity(1 + (cfg.num_layers + layers_per_arena - 1) / layers_per_arena);
        let mut total_weight_bytes = 0u64;

        // Pass 0: embed_tokens, final_norm, lm_head
        let layer_prefix_dot = format!("{}.", wn.layers_prefix);
        let (embed_tokens, final_norm, lm_head) = {
            let top_names: Vec<String> = tensor_locs
                .keys()
                .filter(|k| !k.starts_with(&layer_prefix_dot))
                .cloned()
                .collect();
            let (stage_buf, tensor_map) = stage_batch(ctx, &top_names)?;
            let mut planner = ArenaPlanner::new();
            let embed_ref = planner.plan_q4(find_q4(&tensor_map, &wn.embed_tokens, &sb_dtype, v, h)?);
            let final_norm_off = planner.plan_raw(require_tensor(&tensor_map, &wn.final_norm, &sb_dtype, &[h])?);
            let lm_head_w_key = format!("{}.weight", wn.lm_head);
            let lm_head_ref = if !cfg.tie_word_embeddings && tensor_map.contains_key(&lm_head_w_key) {
                planner.plan_q4(find_q4(&tensor_map, &wn.lm_head, &sb_dtype, v, h)?)
            } else {
                embed_ref
            };
            let (priv_buf, base_addr, sz) = execute_pack_arena(ctx, &planner, &[&stage_buf])?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stage_buf);
            let resolve_q4 = |(off, m, k): (usize, u32, u32)| QWeight {
                packed: base_addr + off as u64,
                m,
                k,
            };
            (resolve_q4(embed_ref), base_addr + final_norm_off as u64, resolve_q4(lm_head_ref))
        };

        struct LayerPlan {
            in_ln: usize,
            post_ln: usize,
            q: (usize, u32, u32),
            k: (usize, u32, u32),
            v: (usize, u32, u32),
            q_bias: Option<usize>,
            k_bias: Option<usize>,
            v_bias: Option<usize>,
            q_norm: Option<usize>,
            k_norm: Option<usize>,
            o: (usize, u32, u32),
            router: usize,
            sw_gu: (usize, u32, u32),
            sw_dn: (usize, u32, u32),
            sh_gu: Option<usize>,
            sh_dn: Option<usize>,
        }

        // Pass 1..N: stream 4 layers at a time
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let router_rows = num_exp + if has_shared_gate { 1 } else { 0 };
        let router_bytes_per_layer = align64(router_rows * h * 2);

        for chunk_start in (0..cfg.num_layers).step_by(layers_per_arena) {
            let chunk_end = (chunk_start + layers_per_arena).min(cfg.num_layers);
            let chunk_len = chunk_end - chunk_start;
            let prefixes: Vec<String> = (chunk_start..chunk_end)
                .map(|l| format!("{}.", wn.layer_prefix(l)))
                .collect();
            let batch_names: Vec<String> = tensor_locs
                .keys()
                .filter(|k| prefixes.iter().any(|pfx| k.starts_with(pfx)))
                .cloned()
                .collect();
            let (stage_buf, tensor_map) = stage_batch(ctx, &batch_names)?;

            // Allocate a temporary staging buffer for converted FP16 routers (+ optional stacked per-expert weights)
            let router_stage = ctx.alloc_shared_untracked((router_bytes_per_layer * chunk_len).max(256))?;
            let router_base_ptr = router_stage.contents().as_ptr() as *mut u8;
            let router_base_gpu = router_stage.gpuAddress();

            // Check if experts are stored individually (`experts.0.*`) instead of stacked `switch_mlp.*`
            let sample_mp = format!("{}.{mlp_key}", wn.layer_prefix(chunk_start));
            let needs_stack = !tensor_map.contains_key(&format!("{sample_mp}.switch_mlp.gate_proj.weight"))
                && !tensor_map.contains_key(&format!("{sample_mp}.switch_mlp.w1.weight"));
            let mut stack_buf_opt: Option<Retained<ProtocolObject<dyn MTLBuffer>>> = None;
            let mut stack_off = 0usize;
            if needs_stack {
                let per_e_gu_w = (i_dim * (h / 8)) * 4;
                let per_e_gu_sb = (i_dim * (h / 64)) * 2;
                let per_e_dn_w = (h * (i_dim / 8)) * 4;
                let per_e_dn_sb = (h * (i_dim / 64)) * 2;
                let per_layer_stack = 2 * (align64(num_exp * per_e_gu_w) + 2 * align64(num_exp * per_e_gu_sb))
                    + align64(num_exp * per_e_dn_w)
                    + 2 * align64(num_exp * per_e_dn_sb)
                    + 4096;
                stack_buf_opt = Some(ctx.alloc_shared_untracked(per_layer_stack * chunk_len)?);
            }

            let mut planner = ArenaPlanner::new();
            let mut layer_plans = Vec::with_capacity(chunk_len);

            for (local_idx, l) in (chunk_start..chunk_end).enumerate() {
                let lp = wn.layer_prefix(l);
                let ap = format!("{lp}.{}", wn.attn_prefix);
                let in_ln = planner.plan_raw(require_tensor(&tensor_map, &format!("{lp}.{}", wn.input_layernorm), &sb_dtype, &[h])?);
                let post_ln = planner.plan_raw(require_tensor(&tensor_map, &format!("{lp}.{}", wn.post_attention_layernorm), &sb_dtype, &[h])?);
                let q = planner.plan_q4(find_q4(&tensor_map, &format!("{ap}.{}", wn.q_proj), &sb_dtype, q_dim, h)?);
                let k = planner.plan_q4(find_q4(&tensor_map, &format!("{ap}.{}", wn.k_proj), &sb_dtype, kv_dim, h)?);
                let vp = planner.plan_q4(find_q4(&tensor_map, &format!("{ap}.{}", wn.v_proj), &sb_dtype, kv_dim, h)?);
                let o = planner.plan_q4(find_q4(&tensor_map, &format!("{ap}.{}", wn.o_proj), &sb_dtype, h, q_dim)?);

                let q_bias = tensor_map.get(&format!("{ap}.{}.bias", wn.q_proj)).map(|t| planner.plan_raw(t));
                let k_bias = tensor_map.get(&format!("{ap}.{}.bias", wn.k_proj)).map(|t| planner.plan_raw(t));
                let v_bias = tensor_map.get(&format!("{ap}.{}.bias", wn.v_proj)).map(|t| planner.plan_raw(t));
                let q_norm = if has_qk_norm {
                    Some(planner.plan_raw(require_tensor(&tensor_map, &format!("{ap}.{}", wn.q_norm), &sb_dtype, &[hd])?))
                } else {
                    None
                };
                let k_norm = if has_qk_norm {
                    Some(planner.plan_raw(require_tensor(&tensor_map, &format!("{ap}.{}", wn.k_norm), &sb_dtype, &[hd])?))
                } else {
                    None
                };

                // Convert router (+ optional shared_expert_gate) into unified FP16
                let mp = format!("{lp}.{mlp_key}");
                let r_off = local_idx * router_bytes_per_layer;
                let r_slice = unsafe {
                    std::slice::from_raw_parts_mut(router_base_ptr.add(r_off) as *mut u16, router_rows * h)
                };
                convert_router_to_f16(&tensor_map, &format!("{mp}.{}", wn.router_gate), num_exp, h, &mut r_slice[..num_exp * h])?;
                if has_shared_gate {
                    convert_router_to_f16(
                        &tensor_map,
                        &format!("{mp}.{}", wn.shared_expert_gate),
                        1,
                        h,
                        &mut r_slice[num_exp * h..(num_exp + 1) * h],
                    )?;
                }
                let router = planner.plan_raw_addr(router_base_gpu + r_off as u64, router_rows * h * 2);

                // Resolve routed experts (stacked switch_mlp or per-expert experts.{e})
                let (raw_sw_g, raw_sw_u, raw_sw_d) = if tensor_map.contains_key(&format!("{mp}.switch_mlp.gate_proj.weight")) {
                    (
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.gate_proj"), &sb_dtype, num_exp, i_dim, h)?,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.up_proj"), &sb_dtype, num_exp, i_dim, h)?,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.down_proj"), &sb_dtype, num_exp, h, i_dim)?,
                    )
                } else if tensor_map.contains_key(&format!("{mp}.switch_mlp.w1.weight")) {
                    (
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.w1"), &sb_dtype, num_exp, i_dim, h)?,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.w3"), &sb_dtype, num_exp, i_dim, h)?,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.w2"), &sb_dtype, num_exp, h, i_dim)?,
                    )
                } else {
                    let sbuf = stack_buf_opt.as_ref().ok_or("Missing expert stack buffer")?;
                    let sb_ptr = sbuf.contents().as_ptr() as *mut u8;
                    let sb_gpu = sbuf.gpuAddress();
                    let use_w123 = tensor_map.contains_key(&format!("{mp}.experts.0.w1.weight"));
                    let (gn, un, dn) = if use_w123 { ("w1", "w3", "w2") } else { ("gate_proj", "up_proj", "down_proj") };
                    let mut stack_proj = |proj: &str, m: usize, k: usize| -> Result<RawQ4, String> {
                        let w_bytes = m * (k / 8) * 4;
                        let sb_bytes = m * (k / 64) * 2;
                        let w_off = align64(stack_off);
                        stack_off = w_off + num_exp * w_bytes;
                        let s_off = align64(stack_off);
                        stack_off = s_off + num_exp * sb_bytes;
                        let b_off = align64(stack_off);
                        stack_off = b_off + num_exp * sb_bytes;
                        for e in 0..num_exp {
                            let ep = format!("{mp}.experts.{e}.{proj}");
                            let tw = require_tensor(&tensor_map, &format!("{ep}.weight"), "U32", &[m, k / 8])?;
                            let ts = require_tensor(&tensor_map, &format!("{ep}.scales"), &sb_dtype, &[m, k / 64])?;
                            let tb = require_tensor(&tensor_map, &format!("{ep}.biases"), &sb_dtype, &[m, k / 64])?;
                            unsafe {
                                std::ptr::copy_nonoverlapping(tw.cpu_ptr, sb_ptr.add(w_off + e * w_bytes), w_bytes);
                                std::ptr::copy_nonoverlapping(ts.cpu_ptr, sb_ptr.add(s_off + e * sb_bytes), sb_bytes);
                                std::ptr::copy_nonoverlapping(tb.cpu_ptr, sb_ptr.add(b_off + e * sb_bytes), sb_bytes);
                            }
                        }
                        Ok(RawQ4 {
                            w: sb_gpu + w_off as u64,
                            s: sb_gpu + s_off as u64,
                            b: sb_gpu + b_off as u64,
                            total_rows: num_exp * m,
                            m: m as u32,
                            k: k as u32,
                        })
                    };
                    (
                        stack_proj(gn, i_dim, h)?,
                        stack_proj(un, i_dim, h)?,
                        stack_proj(dn, h, i_dim)?,
                    )
                };

                let sw_gu = planner.plan_q4_gate_up(raw_sw_g, raw_sw_u);
                let sw_dn = planner.plan_q4(raw_sw_d);

                let (sh_gu, sh_dn) = if has_shared_expert {
                    let g = find_q4(&tensor_map, &format!("{mp}.{}.{}", wn.shared_expert_prefix, wn.gate_proj), &sb_dtype, sh_dim, h)?;
                    let u = find_q4(&tensor_map, &format!("{mp}.{}.{}", wn.shared_expert_prefix, wn.up_proj), &sb_dtype, sh_dim, h)?;
                    let d = find_q4(&tensor_map, &format!("{mp}.{}.{}", wn.shared_expert_prefix, wn.down_proj), &sb_dtype, h, sh_dim)?;
                    (Some(planner.plan_q4_gate_up(g, u).0), Some(planner.plan_q4(d).0))
                } else {
                    (None, None)
                };

                layer_plans.push(LayerPlan {
                    in_ln,
                    post_ln,
                    q,
                    k,
                    v: vp,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    o,
                    router,
                    sw_gu,
                    sw_dn,
                    sh_gu,
                    sh_dn,
                });
            }

            let mut bufs: Vec<&Retained<ProtocolObject<dyn MTLBuffer>>> = vec![&stage_buf, &router_stage];
            if let Some(ref sb) = stack_buf_opt {
                bufs.push(sb);
            }
            let (priv_buf, base_addr, sz) = execute_pack_arena(ctx, &planner, &bufs)?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stack_buf_opt);
            drop(router_stage);
            drop(stage_buf);

            let resolve_addr = |off: usize| base_addr + off as u64;
            let resolve_opt = |opt: Option<usize>| opt.map(resolve_addr).unwrap_or(0);
            let resolve_q4 = |(off, m, k): (usize, u32, u32)| QWeight {
                packed: base_addr + off as u64,
                m,
                k,
            };

            for p in layer_plans {
                layers.push(MoeLayerWeights {
                    input_layernorm: resolve_addr(p.in_ln),
                    post_attention_layernorm: resolve_addr(p.post_ln),
                    q_proj: resolve_q4(p.q),
                    k_proj: resolve_q4(p.k),
                    v_proj: resolve_q4(p.v),
                    q_bias: resolve_opt(p.q_bias),
                    k_bias: resolve_opt(p.k_bias),
                    v_bias: resolve_opt(p.v_bias),
                    q_norm: resolve_opt(p.q_norm),
                    k_norm: resolve_opt(p.k_norm),
                    o_proj: resolve_q4(p.o),
                    router_w: resolve_addr(p.router),
                    sw_gate_up: resolve_q4(p.sw_gu),
                    sw_down: resolve_q4(p.sw_dn),
                    sh_gate_up: resolve_opt(p.sh_gu),
                    sh_down: resolve_opt(p.sh_dn),
                });
            }
        }

        Ok(Self {
            private_arenas,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            is_f16,
            has_qk_norm,
            qk_norm_full: false,
            has_qkv_bias,
            has_shared_expert,
            has_shared_gate,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Load a Standard MoE GGUF (`qwen3moe`, `qwen2moe`, `mixtral`, `olmoe`, `phimoe`)
    /// directly into sinter's packed Q4 BF16 `StorageModePrivate` GPU arenas + FP16 routers.
    pub fn load_gguf(ctx: &mut Metal4Context, gguf_path: &Path, cfg: &StandardMoeConfig) -> Result<Self, String> {
        use crate::gguf::{
            dequant_row_f32, f32_to_bf16 as g_f32_to_bf16, f32_to_f16 as g_f32_to_f16,
            ggml_row_bytes, ggml_type_name, interleaved_rope_src_row, quantize_row_to_packed_q4_bf16, quantize_row_to_packed_q8_bf16,
            GgufFile,
        };

        let t0 = Instant::now();
        let gf = GgufFile::open(gguf_path)?;
        let file = File::open(gguf_path)
            .map_err(|e| format!("Failed opening MoE GGUF {}: {e}", gguf_path.display()))?;

        let h = cfg.hidden_size;
        let i_dim = cfg.moe_intermediate_size;
        let sh_dim = cfg.shared_expert_intermediate_size;
        let num_exp = cfg.num_experts;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim;
        let v = cfg.vocab_size;
        let unpermute_rope = gf.uses_interleaved_rope();

        let has_qk_norm = gf.tensors.contains_key("blk.0.attn_q_norm.weight");
        let qk_norm_full = gf
            .tensors
            .get("blk.0.attn_q_norm.weight")
            .is_some_and(|t| t.dims.iter().copied().product::<usize>() == q_dim && q_dim != hd);
        let q_norm_len = if qk_norm_full { q_dim } else { hd };
        let k_norm_len = if qk_norm_full { kv_dim } else { hd };
        let has_qkv_bias = gf.tensors.contains_key("blk.0.attn_q.bias");
        let has_shared_expert = sh_dim > 0 && gf.tensors.contains_key("blk.0.ffn_gate_shexp.weight");
        let has_shared_gate = has_shared_expert && gf.tensors.contains_key("blk.0.ffn_gate_inp_shexp.weight");
        let router_rows = num_exp + if has_shared_gate { 1 } else { 0 };

        let sample_type = gf
            .tensors
            .get("blk.0.ffn_gate_exps.weight")
            .or_else(|| gf.tensors.get("blk.0.ffn_gate.0.weight"))
            .map(|t| ggml_type_name(t.ggml_type))
            .unwrap_or("GGUF");
        eprintln!(
            "[sinter] Loading MoE GGUF v{} ({}, {}, E={} top-{}) from {} -> packed Metal 4 Q{} ...",
            gf.version,
            gf.arch(),
            sample_type,
            num_exp,
            cfg.top_k,
            gguf_path.display(),
            cfg.quant_bits
        );

        let pack_lib = ctx.compile_library(PACK_SHADER)?;
        let p_copy_u32 = ctx.make_pipeline(&pack_lib, "copy_raw_u32", false, None)?;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 16);

        let copy_stage_to_private = |ctx: &mut Metal4Context,
                                     stage_buf: &Retained<ProtocolObject<dyn MTLBuffer>>,
                                     total_bytes: usize|
         -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, u64, u64), String> {
            let alloc_sz = align256(total_bytes.max(256));
            let priv_buf = ctx.alloc_private(alloc_sz)?;
            let priv_addr = priv_buf.gpuAddress();
            let args_buf = ctx.alloc_shared_untracked(256)?;
            unsafe {
                *(args_buf.contents().as_ptr() as *mut u32) = (alloc_sz / 4) as u32;
            }
            let staging_rs = ctx.new_residency_set(4)?;
            staging_rs.add_buffer(stage_buf);
            staging_rs.add_buffer(&args_buf);
            staging_rs.commit();
            staging_rs.request_residency();
            ctx.commit_residency();

            let cb = ctx.new_command_buffer4()?;
            cb.use_residency_set(&staging_rs);
            let enc = cb.computeCommandEncoder().ok_or("moe gguf copy encoder failed")?;
            enc.setComputePipelineState(&p_copy_u32);
            ctx.bind_addr(stage_buf.gpuAddress(), 0);
            ctx.bind_addr(priv_addr, 1);
            ctx.bind_addr(args_buf.gpuAddress(), 2);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((alloc_sz / 4 + 255) / 256, 1, 1),
                mtl_size(256, 1, 1),
            );
            enc.endEncoding();
            ctx.submit_and_wait4(&cb)?;

            staging_rs.remove_all();
            staging_rs.commit();
            drop(args_buf);
            drop(staging_rs);
            Ok((priv_buf, priv_addr, alloc_sz as u64))
        };

        let write_1d_bf16 = |dst_slice: &mut [u8], name: &str, len: usize, unperm: bool| -> Result<(), String> {
            let vals = gf.read_1d_f32(&file, name, len)?;
            for i in 0..len {
                let src_i = if unperm { interleaved_rope_src_row(i, hd) } else { i };
                let bf = g_f32_to_bf16(vals[src_i]).to_le_bytes();
                dst_slice[i * 2] = bf[0];
                dst_slice[i * 2 + 1] = bf[1];
            }
            Ok(())
        };

        let write_router_f16 = |dst_slice: &mut [u8], l: usize| -> Result<(), String> {
            let (info, raw) = gf.read_tensor_bytes(&file, &format!("blk.{l}.ffn_gate_inp.weight"))?;
            let rb = ggml_row_bytes(info.ggml_type, h)?;
            let mut f32_row = vec![0.0f32; h];
            for r in 0..num_exp {
                dequant_row_f32(info.ggml_type, &raw[r * rb..(r + 1) * rb], &mut f32_row)?;
                let base = r * h * 2;
                for (c, &val) in f32_row.iter().enumerate() {
                    let hf = g_f32_to_f16(val).to_le_bytes();
                    dst_slice[base + c * 2] = hf[0];
                    dst_slice[base + c * 2 + 1] = hf[1];
                }
            }
            if has_shared_gate {
                let sh = gf.read_1d_f32(&file, &format!("blk.{l}.ffn_gate_inp_shexp.weight"), h)?;
                let base = num_exp * h * 2;
                for (c, &val) in sh.iter().enumerate() {
                    let hf = g_f32_to_f16(val).to_le_bytes();
                    dst_slice[base + c * 2] = hf[0];
                    dst_slice[base + c * 2 + 1] = hf[1];
                }
            }
            Ok(())
        };

        let write_rows_q4 = |dst_slice: &mut [u8], name: &str, total_rows: usize, k: usize, unperm: bool| -> Result<(), String> {
            let (info, raw) = gf.read_tensor_bytes(&file, name)?;
            let n_elems: usize = info.dims.iter().copied().product();
            if n_elems != total_rows * k || info.dims.first().copied() != Some(k) {
                return Err(format!(
                    "MoE GGUF tensor `{name}` shape mismatch: expected [{k}, ... ({total_rows} rows)], got {:?}",
                    info.dims
                ));
            }
            let raw_rb = ggml_row_bytes(info.ggml_type, k)?;
            let use_q8 = cfg.quant_bits == 8;
            let dst_rb = (k / 64) * if use_q8 { 68 } else { 36 };
            let ggml_type = info.ggml_type;
            let rows_per_t = total_rows.div_ceil(n_threads).max(1);
            std::thread::scope(|s| -> Result<(), String> {
                let mut handles = Vec::with_capacity(n_threads);
                let mut rem = dst_slice;
                let mut r0 = 0usize;
                while r0 < total_rows {
                    let r1 = (r0 + rows_per_t).min(total_rows);
                    let cnt = r1 - r0;
                    let (chunk, rest) = rem.split_at_mut(cnt * dst_rb);
                    rem = rest;
                    let raw_ref = &raw;
                    handles.push(s.spawn(move || -> Result<(), String> {
                        let mut f32_row = vec![0.0f32; k];
                        for lr in 0..cnt {
                            let dr = r0 + lr;
                            let sr = if unperm { interleaved_rope_src_row(dr, hd) } else { dr };
                            dequant_row_f32(ggml_type, &raw_ref[sr * raw_rb..(sr + 1) * raw_rb], &mut f32_row)?;
                            if use_q8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, &mut chunk[lr * dst_rb..(lr + 1) * dst_rb]);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, &mut chunk[lr * dst_rb..(lr + 1) * dst_rb]);
                            }
                        }
                        Ok(())
                    }));
                    r0 = r1;
                }
                for h_res in handles {
                    h_res.join().map_err(|_| format!("MoE GGUF pack panic on `{name}`"))??;
                }
                Ok(())
            })
        };

        let write_gate_up_rows_q4 = |dst_slice: &mut [u8], g_name: &str, u_name: &str, total_rows: usize, k: usize| -> Result<(), String> {
            let (g_info, g_raw) = gf.read_tensor_bytes(&file, g_name)?;
            let (u_info, u_raw) = gf.read_tensor_bytes(&file, u_name)?;
            let g_rb = ggml_row_bytes(g_info.ggml_type, k)?;
            let u_rb = ggml_row_bytes(u_info.ggml_type, k)?;
            let use_q8 = cfg.quant_bits == 8;
            let half_rb = (k / 64) * if use_q8 { 68 } else { 36 };
            let full_rb = half_rb * 2;
            let g_ty = g_info.ggml_type;
            let u_ty = u_info.ggml_type;
            let rows_per_t = total_rows.div_ceil(n_threads).max(1);
            std::thread::scope(|s| -> Result<(), String> {
                let mut handles = Vec::with_capacity(n_threads);
                let mut rem = dst_slice;
                let mut r0 = 0usize;
                while r0 < total_rows {
                    let r1 = (r0 + rows_per_t).min(total_rows);
                    let cnt = r1 - r0;
                    let (chunk, rest) = rem.split_at_mut(cnt * full_rb);
                    rem = rest;
                    let g_ref = &g_raw;
                    let u_ref = &u_raw;
                    handles.push(s.spawn(move || -> Result<(), String> {
                        let mut f32_row = vec![0.0f32; k];
                        for lr in 0..cnt {
                            let r = r0 + lr;
                            let out = &mut chunk[lr * full_rb..(lr + 1) * full_rb];
                            dequant_row_f32(g_ty, &g_ref[r * g_rb..(r + 1) * g_rb], &mut f32_row)?;
                            if use_q8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, &mut out[..half_rb]);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, &mut out[..half_rb]);
                            }
                            dequant_row_f32(u_ty, &u_ref[r * u_rb..(r + 1) * u_rb], &mut f32_row)?;
                            if use_q8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, &mut out[half_rb..]);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, &mut out[half_rb..]);
                            }
                        }
                        Ok(())
                    }));
                    r0 = r1;
                }
                for h_res in handles {
                    h_res.join().map_err(|_| format!("MoE GGUF gate_up panic on `{g_name}`"))??;
                }
                Ok(())
            })
        };

        let group_bytes = if cfg.quant_bits == 8 { 68usize } else { 36usize };
        let packed_q_bytes = |rows: usize, k: usize| -> usize { rows * (k / 64) * group_bytes };
        let layers_per_arena = 2usize; // 2 MoE layers/arena keeps peak staging RAM low on 30B–128E MoEs
        let mut private_arenas = Vec::with_capacity(1 + cfg.num_layers.div_ceil(layers_per_arena));
        let mut total_weight_bytes = 0u64;

        // Pass 0: embed_tokens, output_norm, lm_head
        let (embed_tokens, final_norm, lm_head) = {
            let mut cur = 0usize;
            let mut reserve = |bytes: usize| -> usize {
                let off = align256(cur);
                cur = off + bytes;
                off
            };
            let embed_bytes = packed_q_bytes(v, h);
            let embed_off = reserve(embed_bytes);
            let fn_bytes = h * 2;
            let fn_off = reserve(fn_bytes);
            let has_out = !cfg.tie_word_embeddings && gf.tensors.contains_key("output.weight");
            let lm_off = if has_out { reserve(embed_bytes) } else { embed_off };
            let total_sz = align256(cur);

            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let sb = unsafe { std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz) };
            write_rows_q4(&mut sb[embed_off..embed_off + embed_bytes], "token_embd.weight", v, h, false)?;
            write_1d_bf16(&mut sb[fn_off..fn_off + fn_bytes], "output_norm.weight", h, false)?;
            if has_out {
                write_rows_q4(&mut sb[lm_off..lm_off + embed_bytes], "output.weight", v, h, false)?;
            }
            let (priv_buf, base_addr, sz) = copy_stage_to_private(ctx, &stage_buf, total_sz)?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stage_buf);

            (
                QWeight { packed: base_addr + embed_off as u64, m: v as u32, k: h as u32 },
                base_addr + fn_off as u64,
                QWeight { packed: base_addr + lm_off as u64, m: v as u32, k: h as u32 },
            )
        };

        struct MoeGgufLayerOffs {
            in_ln: usize,
            post_ln: usize,
            q: usize,
            k: usize,
            v: usize,
            q_bias: Option<usize>,
            k_bias: Option<usize>,
            v_bias: Option<usize>,
            q_norm: Option<usize>,
            k_norm: Option<usize>,
            o: usize,
            router: usize,
            sw_gu: usize,
            sw_dn: usize,
            sh_gu: Option<usize>,
            sh_dn: Option<usize>,
        }

        let q_bytes = packed_q_bytes(q_dim, h);
        let kv_bytes = packed_q_bytes(kv_dim, h);
        let o_bytes = packed_q_bytes(h, q_dim);
        let router_bytes = router_rows * h * 2;
        let sw_gu_bytes = packed_q_bytes(num_exp * i_dim, h) * 2;
        let sw_dn_bytes = packed_q_bytes(num_exp * h, i_dim);
        let sh_gu_bytes = packed_q_bytes(sh_dim, h) * 2;
        let sh_dn_bytes = packed_q_bytes(h, sh_dim);
        let h_bf16 = h * 2;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for chunk_start in (0..cfg.num_layers).step_by(layers_per_arena) {
            let chunk_end = (chunk_start + layers_per_arena).min(cfg.num_layers);
            let mut cur = 0usize;
            let mut reserve = |bytes: usize| -> usize {
                let off = align256(cur);
                cur = off + bytes;
                off
            };
            let mut offs = Vec::with_capacity(chunk_end - chunk_start);
            for l in chunk_start..chunk_end {
                let in_ln = reserve(h_bf16);
                let post_ln = reserve(h_bf16);
                let q = reserve(q_bytes);
                let k = reserve(kv_bytes);
                let vp = reserve(kv_bytes);
                let o = reserve(o_bytes);
                let q_bias = gf.tensors.contains_key(&format!("blk.{l}.attn_q.bias")).then(|| reserve(q_dim * 2));
                let k_bias = gf.tensors.contains_key(&format!("blk.{l}.attn_k.bias")).then(|| reserve(kv_dim * 2));
                let v_bias = gf.tensors.contains_key(&format!("blk.{l}.attn_v.bias")).then(|| reserve(kv_dim * 2));
                let q_norm = has_qk_norm.then(|| reserve(q_norm_len * 2));
                let k_norm = has_qk_norm.then(|| reserve(k_norm_len * 2));
                let router = reserve(router_bytes);
                let sw_gu = reserve(sw_gu_bytes);
                let sw_dn = reserve(sw_dn_bytes);
                let sh_gu = has_shared_expert.then(|| reserve(sh_gu_bytes));
                let sh_dn = has_shared_expert.then(|| reserve(sh_dn_bytes));
                offs.push(MoeGgufLayerOffs {
                    in_ln, post_ln, q, k, v: vp, q_bias, k_bias, v_bias, q_norm, k_norm, o,
                    router, sw_gu, sw_dn, sh_gu, sh_dn,
                });
            }

            let total_sz = align256(cur);
            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let sb = unsafe { std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz) };

            for (idx, l) in (chunk_start..chunk_end).enumerate() {
                let o = &offs[idx];
                write_1d_bf16(&mut sb[o.in_ln..o.in_ln + h_bf16], &format!("blk.{l}.attn_norm.weight"), h, false)?;
                let post_name = if gf.tensors.contains_key(&format!("blk.{l}.ffn_norm.weight")) {
                    format!("blk.{l}.ffn_norm.weight")
                } else {
                    format!("blk.{l}.post_attention_norm.weight")
                };
                write_1d_bf16(&mut sb[o.post_ln..o.post_ln + h_bf16], &post_name, h, false)?;
                write_rows_q4(&mut sb[o.q..o.q + q_bytes], &format!("blk.{l}.attn_q.weight"), q_dim, h, unpermute_rope)?;
                write_rows_q4(&mut sb[o.k..o.k + kv_bytes], &format!("blk.{l}.attn_k.weight"), kv_dim, h, unpermute_rope)?;
                write_rows_q4(&mut sb[o.v..o.v + kv_bytes], &format!("blk.{l}.attn_v.weight"), kv_dim, h, false)?;
                write_rows_q4(&mut sb[o.o..o.o + o_bytes], &format!("blk.{l}.attn_output.weight"), h, q_dim, false)?;
                if let Some(off) = o.q_bias {
                    write_1d_bf16(&mut sb[off..off + q_dim * 2], &format!("blk.{l}.attn_q.bias"), q_dim, unpermute_rope)?;
                }
                if let Some(off) = o.k_bias {
                    write_1d_bf16(&mut sb[off..off + kv_dim * 2], &format!("blk.{l}.attn_k.bias"), kv_dim, unpermute_rope)?;
                }
                if let Some(off) = o.v_bias {
                    write_1d_bf16(&mut sb[off..off + kv_dim * 2], &format!("blk.{l}.attn_v.bias"), kv_dim, false)?;
                }
                if let Some(off) = o.q_norm {
                    write_1d_bf16(&mut sb[off..off + q_norm_len * 2], &format!("blk.{l}.attn_q_norm.weight"), q_norm_len, false)?;
                }
                if let Some(off) = o.k_norm {
                    write_1d_bf16(&mut sb[off..off + k_norm_len * 2], &format!("blk.{l}.attn_k_norm.weight"), k_norm_len, false)?;
                }
                write_router_f16(&mut sb[o.router..o.router + router_bytes], l)?;

                if gf.tensors.contains_key(&format!("blk.{l}.ffn_gate_exps.weight")) {
                    write_gate_up_rows_q4(
                        &mut sb[o.sw_gu..o.sw_gu + sw_gu_bytes],
                        &format!("blk.{l}.ffn_gate_exps.weight"),
                        &format!("blk.{l}.ffn_up_exps.weight"),
                        num_exp * i_dim,
                        h,
                    )?;
                    write_rows_q4(
                        &mut sb[o.sw_dn..o.sw_dn + sw_dn_bytes],
                        &format!("blk.{l}.ffn_down_exps.weight"),
                        num_exp * h,
                        i_dim,
                        false,
                    )?;
                } else {
                    // Legacy per-expert GGUF layout: blk.{l}.ffn_gate.{e}.weight, ffn_up.{e}.weight, ffn_down.{e}.weight
                    let per_e_gu = packed_q_bytes(i_dim, h) * 2;
                    let per_e_dn = packed_q_bytes(h, i_dim);
                    for e in 0..num_exp {
                        write_gate_up_rows_q4(
                            &mut sb[o.sw_gu + e * per_e_gu..o.sw_gu + (e + 1) * per_e_gu],
                            &format!("blk.{l}.ffn_gate.{e}.weight"),
                            &format!("blk.{l}.ffn_up.{e}.weight"),
                            i_dim,
                            h,
                        )?;
                        write_rows_q4(
                            &mut sb[o.sw_dn + e * per_e_dn..o.sw_dn + (e + 1) * per_e_dn],
                            &format!("blk.{l}.ffn_down.{e}.weight"),
                            h,
                            i_dim,
                            false,
                        )?;
                    }
                }
                if let (Some(sh_gu_off), Some(sh_dn_off)) = (o.sh_gu, o.sh_dn) {
                    write_gate_up_rows_q4(
                        &mut sb[sh_gu_off..sh_gu_off + sh_gu_bytes],
                        &format!("blk.{l}.ffn_gate_shexp.weight"),
                        &format!("blk.{l}.ffn_up_shexp.weight"),
                        sh_dim,
                        h,
                    )?;
                    write_rows_q4(
                        &mut sb[sh_dn_off..sh_dn_off + sh_dn_bytes],
                        &format!("blk.{l}.ffn_down_shexp.weight"),
                        h,
                        sh_dim,
                        false,
                    )?;
                }
            }

            let (priv_buf, base_addr, sz) = copy_stage_to_private(ctx, &stage_buf, total_sz)?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stage_buf);

            let r_addr = |off: usize| base_addr + off as u64;
            for o in offs {
                layers.push(MoeLayerWeights {
                    input_layernorm: r_addr(o.in_ln),
                    post_attention_layernorm: r_addr(o.post_ln),
                    q_proj: QWeight { packed: r_addr(o.q), m: q_dim as u32, k: h as u32 },
                    k_proj: QWeight { packed: r_addr(o.k), m: kv_dim as u32, k: h as u32 },
                    v_proj: QWeight { packed: r_addr(o.v), m: kv_dim as u32, k: h as u32 },
                    q_bias: o.q_bias.map(r_addr).unwrap_or(0),
                    k_bias: o.k_bias.map(r_addr).unwrap_or(0),
                    v_bias: o.v_bias.map(r_addr).unwrap_or(0),
                    q_norm: o.q_norm.map(r_addr).unwrap_or(0),
                    k_norm: o.k_norm.map(r_addr).unwrap_or(0),
                    o_proj: QWeight { packed: r_addr(o.o), m: h as u32, k: q_dim as u32 },
                    router_w: r_addr(o.router),
                    sw_gate_up: QWeight { packed: r_addr(o.sw_gu), m: i_dim as u32, k: h as u32 },
                    sw_down: QWeight { packed: r_addr(o.sw_dn), m: h as u32, k: i_dim as u32 },
                    sh_gate_up: o.sh_gu.map(r_addr).unwrap_or(0),
                    sh_down: o.sh_dn.map(r_addr).unwrap_or(0),
                });
            }
        }

        Ok(Self {
            private_arenas,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            is_f16: false,
            has_qk_norm,
            qk_norm_full,
            has_qkv_bias,
            has_shared_expert,
            has_shared_gate,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }
}

struct MoeKvCache {
    k_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
    v_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
}

pub struct MoeEngine {
    pub ctx: Metal4Context,
    pub cfg: StandardMoeConfig,
    pub weights: MoeWeights,
    pub max_seq: usize,
    pub pos: u32,

    p_persistent: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_embed_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rmsnorm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_gemm_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_matmul: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_attn_prep_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gqa_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_attn_prep_multi_slot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gqa_multi_slot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_router_topk_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gate_up_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_prescale_inter: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_down_reduce_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_b1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_part: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_final: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    kv_caches: Vec<MoeKvCache>,
    extra_kv_slots: Vec<Option<Vec<MoeKvCache>>>,
    extra_slot_pos: [u32; MOE_MAX_BATCH_SLOTS],

    #[allow(dead_code)]
    hidden: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    x_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    x_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    x_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    q_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    attn_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    top_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    top_weights: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    shared_gate: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    inter_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    inter_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    final_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    final_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_part_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_part_idx: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_id: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    burst_tokens: Retained<ProtocolObject<dyn MTLBuffer>>,
    burst_count: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    burst_next_tok: Retained<ProtocolObject<dyn MTLBuffer>>,
    grid_bar: Retained<ProtocolObject<dyn MTLBuffer>>,
    persist_layers: Retained<ProtocolObject<dyn MTLBuffer>>,
    persist_scratch: Retained<ProtocolObject<dyn MTLBuffer>>,
    run_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    lm_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    dummy_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    decode_slot: DecodeCommandSlot,
    decode_tgs: usize,

    // Batched prefill / spec scratch
    b_token_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_hidden: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_x_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_x_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_x_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_q_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_attn_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_top_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_top_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_sh_gate: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_inter_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_inter_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_base: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_q: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_k: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_v: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_o: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_attn: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_multi_slot_meta: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Drop for MoeEngine {
    fn drop(&mut self) {
        self.ctx.reset_residency();
    }
}

impl MoeEngine {
    pub fn load(model_dir: &Path, max_seq: usize) -> Result<Self, String> {
        Self::load_with_kv_int8(model_dir, max_seq, false)
    }

    pub fn load_with_kv_int8(model_dir: &Path, max_seq: usize, kv_int8: bool) -> Result<Self, String> {
        Self::load_with_kv_mode(model_dir, max_seq, kv_int8, false)
    }

    pub fn load_with_kv_mode(model_dir: &Path, max_seq: usize, kv_int8: bool, kv_q4: bool) -> Result<Self, String> {
        let mut ctx = Metal4Context::new()?;
        let (mut cfg, weights) = if let Some(gguf_path) = crate::gguf::resolve_gguf_file(model_dir) {
            let gf = crate::gguf::GgufFile::open(&gguf_path)?;
            let cfg = gf.to_standard_moe_config()?;
            let weights = MoeWeights::load_gguf(&mut ctx, &gguf_path, &cfg)?;
            (cfg, weights)
        } else {
            let cfg = StandardMoeConfig::from_dir(model_dir)?;
            let weights = MoeWeights::load(&mut ctx, model_dir, &cfg)?;
            (cfg, weights)
        };
        if kv_q4 {
            cfg.kv_q4 = true;
            cfg.kv_int8 = false;
        } else if kv_int8 {
            cfg.kv_int8 = true;
            cfg.kv_q4 = false;
        }

        let hdr = cfg.shader_header(
            weights.is_f16,
            weights.has_qk_norm,
            weights.qk_norm_full,
            weights.has_qkv_bias,
            weights.has_shared_expert,
            weights.has_shared_gate,
        );
        let src = format!("{hdr}{MOE_SHADER}");
        let lib = ctx.compile_library(&src)?;

        let p_persistent = ctx.make_pipeline(&lib, "moe_persistent_decode", true, None)?;
        let p_embed_batch = ctx.make_pipeline(&lib, "moe_embed_batch", false, None)?;
        let p_rmsnorm_batch = ctx.make_pipeline(&lib, "moe_rmsnorm_batch", false, None)?;
        let p_q4_gemm_mma = ctx.make_pipeline(&lib, "moe_q4_gemm_mma", false, None)?;
        let p_q4_matmul = ctx.make_pipeline(&lib, "moe_q4_matmul_batch", false, None)?;
        let p_attn_prep_batch = ctx.make_pipeline(&lib, "moe_attn_prep_batch", false, None)?;
        let p_gqa_batch = ctx.make_pipeline(&lib, "moe_gqa_batch", false, None)?;
        let p_attn_prep_multi_slot = ctx.make_pipeline(&lib, "moe_attn_prep_multi_slot", false, None)?;
        let p_gqa_multi_slot = ctx.make_pipeline(&lib, "moe_gqa_multi_slot", false, None)?;
        let p_router_topk_batch = ctx.make_pipeline(&lib, "moe_router_topk_batch", false, None)?;
        let p_gate_up_batch = ctx.make_pipeline(&lib, "moe_gate_up_batch", false, None)?;
        let p_prescale_inter = ctx.make_pipeline(&lib, "moe_prescale_inter_batch", false, None)?;
        let p_down_reduce_batch = ctx.make_pipeline(&lib, "moe_down_reduce_batch", false, None)?;
        let p_lm_b1 = ctx.make_pipeline(&lib, "moe_lm_head_b1", false, None)?;
        let p_lm_batch = ctx.make_pipeline(&lib, "moe_lm_head_batch", false, None)?;
        let p_argmax_part = ctx.make_pipeline(&lib, "moe_argmax_part_b", false, None)?;
        let p_argmax_final = ctx.make_pipeline(&lib, "moe_argmax_final_b", false, None)?;

        let h = cfg.hidden_size;
        let i_dim = cfg.moe_intermediate_size;
        let sh_dim = if weights.has_shared_expert { cfg.shared_expert_intermediate_size } else { 0 };
        let total_inter = cfg.top_k * i_dim + sh_dim;
        let total_inter_g = cfg.top_k * (i_dim / 64) + (sh_dim / 64);
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v = cfg.vocab_size;
        let c = MOE_PREFILL_CHUNK;
        let sb = MOE_MAX_SPEC_B.max(MOE_MAX_BATCH_SLOTS);
        let kv_bytes = if cfg.kv_q4 {
            cfg.num_key_value_heads * max_seq * (cfg.head_dim / 2 + cfg.head_dim / 8)
        } else if cfg.kv_int8 {
            cfg.num_key_value_heads * max_seq * (cfg.head_dim + 4)
        } else {
            cfg.num_key_value_heads * max_seq * cfg.head_dim * 2
        };

        let mut kv_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            kv_caches.push(MoeKvCache {
                k_cache: ctx.alloc_shared_zeroed(kv_bytes)?,
                v_cache: ctx.alloc_shared_zeroed(kv_bytes)?,
            });
        }

        let hidden = ctx.alloc_shared_zeroed(h * 4)?;
        let x_raw = ctx.alloc_shared_zeroed(h * 4)?;
        let x_scaled = ctx.alloc_shared_zeroed(h * 4)?;
        let x_gsum = ctx.alloc_shared_zeroed((h / 64) * 4)?;
        let q_tmp = ctx.alloc_shared_zeroed(q_dim * 4)?;
        let k_tmp = ctx.alloc_shared_zeroed(kv_dim * 4)?;
        let v_tmp = ctx.alloc_shared_zeroed(kv_dim * 4)?;
        let attn_scaled = ctx.alloc_shared_zeroed(q_dim * 4)?;
        let attn_gsum = ctx.alloc_shared_zeroed((q_dim / 64) * 4)?;
        let router_logits = ctx.alloc_shared_zeroed((cfg.num_experts + 1) * 4)?;
        let top_ids = ctx.alloc_shared_zeroed((cfg.top_k * 4).max(64))?;
        let top_weights = ctx.alloc_shared_zeroed((cfg.top_k * 4).max(64))?;
        let shared_gate = ctx.alloc_shared_zeroed(64)?;
        let inter = ctx.alloc_shared_zeroed(total_inter * 4)?;
        let inter_scaled = ctx.alloc_shared_zeroed(total_inter * 4)?;
        let inter_gsum = ctx.alloc_shared_zeroed((total_inter_g * 4).max(64))?;
        let final_scaled = ctx.alloc_shared_zeroed(h * 4)?;
        let final_gsum = ctx.alloc_shared_zeroed((h / 64) * 4)?;
        let logits = ctx.alloc_shared_zeroed(v * 4)?;
        let argmax_part_val = ctx.alloc_shared_zeroed(sb * 1024 * 4)?;
        let argmax_part_idx = ctx.alloc_shared_zeroed(sb * 1024 * 4)?;
        let argmax_id = ctx.alloc_shared_zeroed((sb * 4).max(64))?;
        let argmax_val = ctx.alloc_shared_zeroed((sb * 4).max(64))?;
        let burst_tokens = ctx.alloc_shared_zeroed((MOE_BURST_CHUNK * 4).max(256))?;
        let burst_count = ctx.alloc_shared_zeroed(64)?;
        let burst_next_tok = ctx.alloc_shared_zeroed(64)?;
        let grid_bar = ctx.alloc_shared_zeroed(std::mem::size_of::<GridBarrier>().max(256))?;
        let persist_layers = ctx.alloc_shared_zeroed(cfg.num_layers * std::mem::size_of::<MoeLayerDesc>())?;
        let persist_scratch = ctx.alloc_shared_zeroed(std::mem::size_of::<MoeScratchDesc>().max(256))?;
        let run_args = ctx.alloc_shared_zeroed(64)?;
        let lm_args = ctx.alloc_shared_zeroed(64)?;
        let dummy_buf = ctx.alloc_shared_zeroed(256)?;

        {
            let pl = buf_slice_mut::<MoeLayerDesc>(&persist_layers, cfg.num_layers);
            for l in 0..cfg.num_layers {
                let lw = &weights.layers[l];
                let kv = &kv_caches[l];
                pl[l] = MoeLayerDesc {
                    input_layernorm: lw.input_layernorm,
                    post_attention_layernorm: lw.post_attention_layernorm,
                    q_p: lw.q_proj.packed,
                    k_p: lw.k_proj.packed,
                    v_p: lw.v_proj.packed,
                    q_bias: lw.q_bias,
                    k_bias: lw.k_bias,
                    v_bias: lw.v_bias,
                    q_norm: lw.q_norm,
                    k_norm: lw.k_norm,
                    k_cache: kv.k_cache.gpuAddress(),
                    v_cache: kv.v_cache.gpuAddress(),
                    o_p: lw.o_proj.packed,
                    router_w: lw.router_w,
                    sw_gate_up_p: lw.sw_gate_up.packed,
                    sw_down_p: lw.sw_down.packed,
                    sh_gate_up_p: lw.sh_gate_up,
                    sh_down_p: lw.sh_down,
                };
            }
            buf_slice_mut::<MoeScratchDesc>(&persist_scratch, 1)[0] = MoeScratchDesc {
                hidden: hidden.gpuAddress(),
                x_raw: x_raw.gpuAddress(),
                x_scaled: x_scaled.gpuAddress(),
                x_gsum: x_gsum.gpuAddress(),
                q_tmp: q_tmp.gpuAddress(),
                k_tmp: k_tmp.gpuAddress(),
                v_tmp: v_tmp.gpuAddress(),
                attn_scaled: attn_scaled.gpuAddress(),
                attn_gsum: attn_gsum.gpuAddress(),
                router_logits: router_logits.gpuAddress(),
                top_ids: top_ids.gpuAddress(),
                top_weights: top_weights.gpuAddress(),
                shared_gate: shared_gate.gpuAddress(),
                inter: inter.gpuAddress(),
                inter_scaled: inter_scaled.gpuAddress(),
                inter_gsum: inter_gsum.gpuAddress(),
                final_scaled: final_scaled.gpuAddress(),
                final_gsum: final_gsum.gpuAddress(),
                embed_p: weights.embed_tokens.packed,
                final_norm_w: weights.final_norm,
                lm_p: weights.lm_head.packed,
                logits: logits.gpuAddress(),
                part_val: argmax_part_val.gpuAddress(),
                part_idx: argmax_part_idx.gpuAddress(),
                out_id: argmax_id.gpuAddress(),
                out_val: argmax_val.gpuAddress(),
                burst_tokens: burst_tokens.gpuAddress(),
                burst_count: burst_count.gpuAddress(),
                burst_next_tok: burst_next_tok.gpuAddress(),
            };
        }

        let b_token_ids = ctx.alloc_shared_zeroed(c * 4)?;
        let b_hidden = ctx.alloc_shared_zeroed(c * h * 4)?;
        let b_x_raw = ctx.alloc_shared_zeroed(c * h * 4)?;
        let b_x_scaled = ctx.alloc_shared_zeroed(c * h * 4)?;
        let b_x_gsum = ctx.alloc_shared_zeroed(c * (h / 64) * 4)?;
        let b_q_tmp = ctx.alloc_shared_zeroed(c * q_dim * 4)?;
        let b_k_tmp = ctx.alloc_shared_zeroed(c * kv_dim * 4)?;
        let b_v_tmp = ctx.alloc_shared_zeroed(c * kv_dim * 4)?;
        let b_q_rope = ctx.alloc_shared_zeroed(c * q_dim * 4)?;
        let b_attn_scaled = ctx.alloc_shared_zeroed(c * q_dim * 4)?;
        let b_attn_gsum = ctx.alloc_shared_zeroed(c * (q_dim / 64) * 4)?;
        let b_top_ids = ctx.alloc_shared_zeroed(c * cfg.top_k * 4)?;
        let b_top_w = ctx.alloc_shared_zeroed(c * cfg.top_k * 4)?;
        let b_sh_gate = ctx.alloc_shared_zeroed(c * 4)?;
        let b_inter = ctx.alloc_shared_zeroed(c * total_inter * 4)?;
        let b_inter_scaled = ctx.alloc_shared_zeroed(c * total_inter * 4)?;
        let b_inter_gsum = ctx.alloc_shared_zeroed(c * total_inter_g * 4)?;
        let b_logits = ctx.alloc_shared_zeroed(sb * v * 4)?;
        let b_args_base = ctx.alloc_shared_zeroed(64)?;
        let b_args_raw = ctx.alloc_shared_zeroed(64)?;
        let b_args_q = ctx.alloc_shared_zeroed(64)?;
        let b_args_k = ctx.alloc_shared_zeroed(64)?;
        let b_args_v = ctx.alloc_shared_zeroed(64)?;
        let b_args_o = ctx.alloc_shared_zeroed(64)?;
        let b_args_attn = ctx.alloc_shared_zeroed(64)?;
        let b_multi_slot_meta = ctx.alloc_shared_zeroed(cfg.num_layers * MOE_MULTI_SLOT_META_STRIDE)?;

        ctx.commit_residency();

        let decode_tgs = ctx.persistent_tgs;
        let decode_slot = DecodeCommandSlot::new(&ctx, "MoE")?;

        Ok(Self {
            ctx,
            cfg,
            weights,
            max_seq,
            pos: 0,
            p_persistent,
            p_embed_batch,
            p_rmsnorm_batch,
            p_q4_gemm_mma,
            p_q4_matmul,
            p_attn_prep_batch,
            p_gqa_batch,
            p_attn_prep_multi_slot,
            p_gqa_multi_slot,
            p_router_topk_batch,
            p_gate_up_batch,
            p_prescale_inter,
            p_down_reduce_batch,
            p_lm_b1,
            p_lm_batch,
            p_argmax_part,
            p_argmax_final,
            kv_caches,
            extra_kv_slots: (0..MOE_MAX_BATCH_SLOTS - 1).map(|_| None).collect(),
            extra_slot_pos: [0; MOE_MAX_BATCH_SLOTS],
            hidden,
            x_raw,
            x_scaled,
            x_gsum,
            q_tmp,
            k_tmp,
            v_tmp,
            attn_scaled,
            attn_gsum,
            router_logits,
            top_ids,
            top_weights,
            shared_gate,
            inter,
            inter_scaled,
            inter_gsum,
            final_scaled,
            final_gsum,
            logits,
            argmax_part_val,
            argmax_part_idx,
            argmax_id,
            argmax_val,
            burst_tokens,
            burst_count,
            burst_next_tok,
            grid_bar,
            persist_layers,
            persist_scratch,
            run_args,
            lm_args,
            dummy_buf,
            decode_slot,
            decode_tgs,
            b_token_ids,
            b_hidden,
            b_x_raw,
            b_x_scaled,
            b_x_gsum,
            b_q_tmp,
            b_k_tmp,
            b_v_tmp,
            b_q_rope,
            b_attn_scaled,
            b_attn_gsum,
            b_top_ids,
            b_top_w,
            b_sh_gate,
            b_inter,
            b_inter_scaled,
            b_inter_gsum,
            b_logits,
            b_args_base,
            b_args_raw,
            b_args_q,
            b_args_k,
            b_args_v,
            b_args_o,
            b_args_attn,
            b_multi_slot_meta,
        })
    }

    pub fn reset_state(&mut self) {
        self.pos = 0;
    }

    pub fn truncate_to(&mut self, new_pos: u32) {
        self.pos = new_pos.min(self.max_seq as u32);
    }

    pub fn snapshot_state(&self, tokens: Vec<u32>) -> StateSnapshot {
        let kv_len = self.pos as usize;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let mut kv_k = Vec::with_capacity(self.cfg.num_layers);
        let mut kv_v = Vec::with_capacity(self.cfg.num_layers);
        if self.cfg.kv_q4 {
            let hd_b = hd / 2;
            let sc_b = hd / 8;
            let row_bytes = kv_len * hd_b;
            let sc_row_bytes = kv_len * sc_b;
            let sc_base = nkv * self.max_seq * hd_b;
            let buf_total = nkv * self.max_seq * (hd_b + sc_b);
            let snap_total = nkv * (row_bytes + sc_row_bytes);
            for kv in &self.kv_caches {
                let mut k_bytes = vec![0u8; snap_total];
                let mut v_bytes = vec![0u8; snap_total];
                if kv_len > 0 {
                    let k_src = buf_slice::<u8>(&kv.k_cache, buf_total);
                    let v_src = buf_slice::<u8>(&kv.v_cache, buf_total);
                    for h in 0..nkv {
                        let src_off = h * self.max_seq * hd_b;
                        let dst_off = h * row_bytes;
                        k_bytes[dst_off..dst_off + row_bytes].copy_from_slice(&k_src[src_off..src_off + row_bytes]);
                        v_bytes[dst_off..dst_off + row_bytes].copy_from_slice(&v_src[src_off..src_off + row_bytes]);
                        let sc_src = sc_base + h * self.max_seq * sc_b;
                        let sc_dst = nkv * row_bytes + h * sc_row_bytes;
                        k_bytes[sc_dst..sc_dst + sc_row_bytes].copy_from_slice(&k_src[sc_src..sc_src + sc_row_bytes]);
                        v_bytes[sc_dst..sc_dst + sc_row_bytes].copy_from_slice(&v_src[sc_src..sc_src + sc_row_bytes]);
                    }
                }
                kv_k.push(k_bytes);
                kv_v.push(v_bytes);
            }
        } else if self.cfg.kv_int8 {
            let row_bytes = kv_len * hd;
            let sc_row_bytes = kv_len * 4;
            let sc_base = nkv * self.max_seq * hd;
            let buf_total = nkv * self.max_seq * (hd + 4);
            let snap_total = nkv * (row_bytes + sc_row_bytes);
            for kv in &self.kv_caches {
                let mut k_bytes = vec![0u8; snap_total];
                let mut v_bytes = vec![0u8; snap_total];
                if kv_len > 0 {
                    let k_src = buf_slice::<u8>(&kv.k_cache, buf_total);
                    let v_src = buf_slice::<u8>(&kv.v_cache, buf_total);
                    for h in 0..nkv {
                        let src_off = h * self.max_seq * hd;
                        let dst_off = h * row_bytes;
                        k_bytes[dst_off..dst_off + row_bytes].copy_from_slice(&k_src[src_off..src_off + row_bytes]);
                        v_bytes[dst_off..dst_off + row_bytes].copy_from_slice(&v_src[src_off..src_off + row_bytes]);
                        let sc_src = sc_base + h * self.max_seq * 4;
                        let sc_dst = nkv * row_bytes + h * sc_row_bytes;
                        k_bytes[sc_dst..sc_dst + sc_row_bytes].copy_from_slice(&k_src[sc_src..sc_src + sc_row_bytes]);
                        v_bytes[sc_dst..sc_dst + sc_row_bytes].copy_from_slice(&v_src[sc_src..sc_src + sc_row_bytes]);
                    }
                }
                kv_k.push(k_bytes);
                kv_v.push(v_bytes);
            }
        } else {
            let row_bytes = kv_len * hd * 2;
            for kv in &self.kv_caches {
                let mut k_bytes = vec![0u8; nkv * row_bytes];
                let mut v_bytes = vec![0u8; nkv * row_bytes];
                if kv_len > 0 {
                    let k_src = buf_slice::<u8>(&kv.k_cache, nkv * self.max_seq * hd * 2);
                    let v_src = buf_slice::<u8>(&kv.v_cache, nkv * self.max_seq * hd * 2);
                    for h in 0..nkv {
                        let src_off = h * self.max_seq * hd * 2;
                        let dst_off = h * row_bytes;
                        k_bytes[dst_off..dst_off + row_bytes].copy_from_slice(&k_src[src_off..src_off + row_bytes]);
                        v_bytes[dst_off..dst_off + row_bytes].copy_from_slice(&v_src[src_off..src_off + row_bytes]);
                    }
                }
                kv_k.push(k_bytes);
                kv_v.push(v_bytes);
            }
        }
        StateSnapshot::new_dense(tokens, kv_len, kv_k, kv_v)
    }

    pub fn restore_state(&mut self, snap: &StateSnapshot) {
        let kv_len = snap.kv_len().min(self.max_seq);
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        if self.cfg.kv_q4 {
            let hd_b = hd / 2;
            let sc_b = hd / 8;
            let row_bytes = kv_len * hd_b;
            let sc_row_bytes = kv_len * sc_b;
            let sc_base = nkv * self.max_seq * hd_b;
            let buf_total = nkv * self.max_seq * (hd_b + sc_b);
            for (kv, (k_src, v_src)) in self.kv_caches.iter().zip(snap.kv_slices()) {
                if kv_len > 0 {
                    let k_dst = buf_slice_mut::<u8>(&kv.k_cache, buf_total);
                    let v_dst = buf_slice_mut::<u8>(&kv.v_cache, buf_total);
                    for h in 0..nkv {
                        let src_off = h * row_bytes;
                        let dst_off = h * self.max_seq * hd_b;
                        k_dst[dst_off..dst_off + row_bytes].copy_from_slice(&k_src[src_off..src_off + row_bytes]);
                        v_dst[dst_off..dst_off + row_bytes].copy_from_slice(&v_src[src_off..src_off + row_bytes]);
                        let sc_src = nkv * row_bytes + h * sc_row_bytes;
                        let sc_dst = sc_base + h * self.max_seq * sc_b;
                        k_dst[sc_dst..sc_dst + sc_row_bytes].copy_from_slice(&k_src[sc_src..sc_src + sc_row_bytes]);
                        v_dst[sc_dst..sc_dst + sc_row_bytes].copy_from_slice(&v_src[sc_src..sc_src + sc_row_bytes]);
                    }
                }
            }
        } else if self.cfg.kv_int8 {
            let row_bytes = kv_len * hd;
            let sc_row_bytes = kv_len * 4;
            let sc_base = nkv * self.max_seq * hd;
            let buf_total = nkv * self.max_seq * (hd + 4);
            for (kv, (k_src, v_src)) in self.kv_caches.iter().zip(snap.kv_slices()) {
                if kv_len > 0 {
                    let k_dst = buf_slice_mut::<u8>(&kv.k_cache, buf_total);
                    let v_dst = buf_slice_mut::<u8>(&kv.v_cache, buf_total);
                    for h in 0..nkv {
                        let src_off = h * row_bytes;
                        let dst_off = h * self.max_seq * hd;
                        k_dst[dst_off..dst_off + row_bytes].copy_from_slice(&k_src[src_off..src_off + row_bytes]);
                        v_dst[dst_off..dst_off + row_bytes].copy_from_slice(&v_src[src_off..src_off + row_bytes]);
                        let sc_src = nkv * row_bytes + h * sc_row_bytes;
                        let sc_dst = sc_base + h * self.max_seq * 4;
                        k_dst[sc_dst..sc_dst + sc_row_bytes].copy_from_slice(&k_src[sc_src..sc_src + sc_row_bytes]);
                        v_dst[sc_dst..sc_dst + sc_row_bytes].copy_from_slice(&v_src[sc_src..sc_src + sc_row_bytes]);
                    }
                }
            }
        } else {
            let row_bytes = kv_len * hd * 2;
            for (kv, (k_src, v_src)) in self.kv_caches.iter().zip(snap.kv_slices()) {
                if kv_len > 0 {
                    let k_dst = buf_slice_mut::<u8>(&kv.k_cache, nkv * self.max_seq * hd * 2);
                    let v_dst = buf_slice_mut::<u8>(&kv.v_cache, nkv * self.max_seq * hd * 2);
                    for h in 0..nkv {
                        let src_off = h * row_bytes;
                        let dst_off = h * self.max_seq * hd * 2;
                        k_dst[dst_off..dst_off + row_bytes].copy_from_slice(&k_src[src_off..src_off + row_bytes]);
                        v_dst[dst_off..dst_off + row_bytes].copy_from_slice(&v_src[src_off..src_off + row_bytes]);
                    }
                }
            }
        }
        self.pos = kv_len as u32;
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.weights.total_weight_bytes
    }

    pub fn logits_slice(&self) -> &[f32] {
        buf_slice::<f32>(&self.logits, self.cfg.vocab_size)
    }

    pub fn spec_logits_slice(&self, b_idx: usize) -> &[f32] {
        let v = self.cfg.vocab_size;
        let max_b = MOE_MAX_SPEC_B.max(MOE_MAX_BATCH_SLOTS);
        let all = buf_slice::<f32>(&self.b_logits, max_b * v);
        &all[b_idx * v..(b_idx + 1) * v]
    }

    pub fn step_decode(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        self.run_persistent_step(token_id, true)
    }

    /// Run a prompt through the model and return the final unnormalized residual stream `[hidden_size]`.
    pub fn extract_last_hidden(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("extract_last_hidden requires at least 1 token".into());
        }
        self.reset_state();
        if tokens.len() > 1 {
            self.prefill_tokens(&tokens[..tokens.len() - 1], false)?;
        }
        let &last_tok = tokens
            .last()
            .ok_or_else(|| "extract_last_hidden requires at least 1 token".to_string())?;
        self.step_decode(last_tok)?;
        Ok(buf_slice::<f32>(&self.hidden, self.cfg.hidden_size).to_vec())
    }

    pub fn commit_spec_batch(&mut self, num_accept: usize) {
        self.pos += num_accept as u32;
    }

    fn run_persistent_step(&mut self, token_id: u32, write_logits: bool) -> Result<(u32, f32), String> {
        if (self.pos as usize) >= self.max_seq {
            return Err(format!("KV cache full (pos={} >= max_seq={})", self.pos, self.max_seq));
        }
        buf_slice_mut::<GridBarrier>(&self.grid_bar, 1)[0] = GridBarrier::ZERO;
        buf_slice_mut::<MoeRunArgs>(&self.run_args, 1)[0] = MoeRunArgs {
            token_id,
            pos: self.pos,
            max_seq: self.max_seq as u32,
            num_layers: self.cfg.num_layers as u32,
            eps: self.cfg.rms_norm_eps,
            stage_mask: if write_logits { 0x3FF } else { 0x1FF },
            vocab_size: self.cfg.vocab_size as u32,
            num_steps: 1,
            eos0: u32::MAX,
            eos1: u32::MAX,
            eos2: u32::MAX,
            pad0: 0,
        };

        let cb = self.decode_slot.begin(&self.ctx)?;
        let enc = cb.computeCommandEncoder().ok_or("MoE persistent encoder failed")?;
        enc.setComputePipelineState(&self.p_persistent);
        self.ctx.bind_buf(&self.persist_layers, 0, 0);
        self.ctx.bind_buf(&self.persist_scratch, 0, 1);
        self.ctx.bind_buf(&self.grid_bar, 0, 2);
        self.ctx.bind_buf(&self.run_args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(self.decode_tgs, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        let target = self.ctx.submit_async4(&cb);
        self.ctx.wait_event4_fast(target)?;

        self.pos += 1;
        Ok((
            buf_slice::<u32>(&self.argmax_id, 1)[0],
            buf_slice::<f32>(&self.argmax_val, 1)[0],
        ))
    }

    pub fn step_persistent_greedy(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        self.run_persistent_step(token_id, false)
    }

    #[allow(dead_code)]
    pub fn step_persistent_logits(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        self.run_persistent_step(token_id, true)
    }

    pub fn step_persistent_burst<F>(
        &mut self,
        first_token: u32,
        max_steps: usize,
        eos_ids: &[u32],
        mut on_token: F,
    ) -> Result<usize, String>
    where
        F: FnMut(u32) -> bool,
    {
        if max_steps == 0 {
            return Ok(0);
        }
        let eos0 = eos_ids.first().copied().unwrap_or(u32::MAX);
        let eos1 = eos_ids.get(1).copied().unwrap_or(u32::MAX);
        let eos2 = eos_ids.get(2).copied().unwrap_or(u32::MAX);

        let mut total_emitted = 0usize;
        let mut cur_tok = first_token;

        while total_emitted < max_steps {
            let avail = self.max_seq.saturating_sub(self.pos as usize);
            if avail == 0 {
                break;
            }
            let chunk = (max_steps - total_emitted).min(MOE_BURST_CHUNK).min(avail);
            buf_slice_mut::<GridBarrier>(&self.grid_bar, 1)[0] = GridBarrier::ZERO;
            buf_slice_mut::<u32>(&self.burst_count, 1)[0] = 0;
            buf_slice_mut::<MoeRunArgs>(&self.run_args, 1)[0] = MoeRunArgs {
                token_id: cur_tok,
                pos: self.pos,
                max_seq: self.max_seq as u32,
                num_layers: self.cfg.num_layers as u32,
                eps: self.cfg.rms_norm_eps,
                stage_mask: 0x1FF,
                vocab_size: self.cfg.vocab_size as u32,
                num_steps: chunk as u32,
                eos0,
                eos1,
                eos2,
                pad0: 0,
            };

            let cb = self.decode_slot.begin(&self.ctx)?;
            let enc = cb.computeCommandEncoder().ok_or("MoE burst encoder failed")?;
            enc.setComputePipelineState(&self.p_persistent);
            self.ctx.bind_buf(&self.persist_layers, 0, 0);
            self.ctx.bind_buf(&self.persist_scratch, 0, 1);
            self.ctx.bind_buf(&self.grid_bar, 0, 2);
            self.ctx.bind_buf(&self.run_args, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(self.decode_tgs, 1, 1), mtl_size(256, 1, 1));
            enc.endEncoding();

            let target = self.ctx.submit_async4(&cb);
            self.ctx.wait_event4_fast(target)?;

            let emitted = (buf_slice::<u32>(&self.burst_count, 1)[0] as usize).min(chunk);
            let toks = buf_slice::<u32>(&self.burst_tokens, emitted).to_vec();
            self.pos += emitted as u32;

            let mut stop = false;
            for tok in toks {
                total_emitted += 1;
                cur_tok = tok;
                if !on_token(tok) {
                    stop = true;
                    break;
                }
                if tok == eos0 || tok == eos1 || tok == eos2 {
                    stop = true;
                    break;
                }
            }
            if stop || emitted < chunk {
                break;
            }
        }
        Ok(total_emitted)
    }

    fn run_batch_forward(&mut self, tokens: &[u32], logits_mode: u32) -> Result<Vec<(u32, f32)>, String> {
        let b = tokens.len();
        if b == 0 || b > MOE_PREFILL_CHUNK {
            return Err(format!("MoE batch size {b} out of range 1..={MOE_PREFILL_CHUNK}"));
        }
        if logits_mode == 2 && b > MOE_MAX_SPEC_B {
            return Err(format!("MoE spec verify size {b} exceeds max {MOE_MAX_SPEC_B}"));
        }
        if (self.pos as usize) + b > self.max_seq {
            return Err(format!("Batch length {} exceeds max_seq={}", (self.pos as usize) + b, self.max_seq));
        }

        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let i_dim = self.cfg.moe_intermediate_size;
        let sh_dim = if self.weights.has_shared_expert { self.cfg.shared_expert_intermediate_size } else { 0 };
        let total_inter = self.cfg.top_k * i_dim + sh_dim;
        let use_mma = b > 4;
        let tgs_b = (b + 7) / 8;
        let tgs_b_mma = (b + 63) / 64;

        buf_slice_mut::<u32>(&self.b_token_ids, b).copy_from_slice(tokens);
        let mk = |m: usize, k: usize, add_res: u32, has_bias: u32| MoeBatchArgs {
            b: b as u32,
            start_pos: self.pos,
            max_seq: self.max_seq as u32,
            m: m as u32,
            k: k as u32,
            add_residual: add_res,
            has_bias,
            eps: self.cfg.rms_norm_eps,
        };
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_base, 1)[0] = mk(h, h, 0, 0);
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_raw, 1)[0] = mk(h, h, 1, 0);
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_q, 1)[0] = mk(q_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].q_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_k, 1)[0] = mk(kv_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].k_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_v, 1)[0] = mk(kv_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].v_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_o, 1)[0] = mk(h, q_dim, 1, 0);
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_attn, 1)[0] = mk(h, h, 0, if self.weights.has_qk_norm { 1 } else { 0 });

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("MoE batch encoder failed")?;

        // 0. Batched Embedding
        enc.setComputePipelineState(&self.p_embed_batch);
        self.ctx.bind_addr(self.weights.embed_tokens.packed, 0);
        self.ctx.bind_buf(&self.b_token_ids, 0, 1);
        self.ctx.bind_buf(&self.b_hidden, 0, 2);
        self.ctx.bind_buf(&self.b_args_base, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        let dummy_addr = self.dummy_buf.gpuAddress();
        let gqa_args = if use_mma { &self.b_args_raw } else { &self.b_args_base };

        for l in 0..self.cfg.num_layers {
            let lw = &self.weights.layers[l];
            let kv = &self.kv_caches[l];

            // 1. Input RMSNorm (produces b_x_raw + b_x_scaled + b_x_gsum)
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(lw.input_layernorm, 1);
            self.ctx.bind_buf(&self.b_x_raw, 0, 2);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 3);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 4);
            self.ctx.bind_buf(&self.b_args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            // 2. Q, K, V projections
            if use_mma {
                enc.setComputePipelineState(&self.p_q4_gemm_mma);
                self.ctx.bind_addr(lw.q_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_raw, 0, 1);
                self.ctx.bind_addr(if lw.q_bias != 0 { lw.q_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_q_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_q, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((q_dim + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));

                self.ctx.bind_addr(lw.k_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_raw, 0, 1);
                self.ctx.bind_addr(if lw.k_bias != 0 { lw.k_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_k_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_k, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));

                self.ctx.bind_addr(lw.v_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_raw, 0, 1);
                self.ctx.bind_addr(if lw.v_bias != 0 { lw.v_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_v_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_v, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));
            } else {
                enc.setComputePipelineState(&self.p_q4_matmul);
                self.ctx.bind_addr(lw.q_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
                self.ctx.bind_addr(if lw.q_bias != 0 { lw.q_bias } else { dummy_addr }, 3);
                self.ctx.bind_buf(&self.b_q_tmp, 0, 4);
                self.ctx.bind_buf(&self.b_args_q, 0, 5);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((q_dim + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));

                self.ctx.bind_addr(lw.k_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
                self.ctx.bind_addr(if lw.k_bias != 0 { lw.k_bias } else { dummy_addr }, 3);
                self.ctx.bind_buf(&self.b_k_tmp, 0, 4);
                self.ctx.bind_buf(&self.b_args_k, 0, 5);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));

                self.ctx.bind_addr(lw.v_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
                self.ctx.bind_addr(if lw.v_bias != 0 { lw.v_bias } else { dummy_addr }, 3);
                self.ctx.bind_buf(&self.b_v_tmp, 0, 4);
                self.ctx.bind_buf(&self.b_args_v, 0, 5);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));
            }
            self.ctx.barrier_dispatch(&enc);

            // 3. QK-Norm + RoPE + KV Cache write
            enc.setComputePipelineState(&self.p_attn_prep_batch);
            self.ctx.bind_buf(&self.b_q_tmp, 0, 0);
            self.ctx.bind_buf(&self.b_k_tmp, 0, 1);
            self.ctx.bind_buf(&self.b_v_tmp, 0, 2);
            self.ctx.bind_addr(if lw.q_norm != 0 { lw.q_norm } else { dummy_addr }, 3);
            self.ctx.bind_addr(if lw.k_norm != 0 { lw.k_norm } else { dummy_addr }, 4);
            self.ctx.bind_buf(&self.b_q_rope, 0, 5);
            self.ctx.bind_buf(&kv.k_cache, 0, 6);
            self.ctx.bind_buf(&kv.v_cache, 0, 7);
            self.ctx.bind_buf(&self.b_args_attn, 0, 8);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(self.cfg.num_attention_heads + self.cfg.num_key_value_heads, b, 1),
                mtl_size(256, 1, 1),
            );
            self.ctx.barrier_dispatch(&enc);

            // 4. Causal GQA
            enc.setComputePipelineState(&self.p_gqa_batch);
            self.ctx.bind_buf(&self.b_q_rope, 0, 0);
            self.ctx.bind_buf(&kv.k_cache, 0, 1);
            self.ctx.bind_buf(&kv.v_cache, 0, 2);
            self.ctx.bind_buf(&self.b_attn_scaled, 0, 3);
            self.ctx.bind_buf(&self.b_attn_gsum, 0, 4);
            self.ctx.bind_buf(gqa_args, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(self.cfg.num_attention_heads, b, 1),
                mtl_size(256, 1, 1),
            );
            self.ctx.barrier_dispatch(&enc);

            // 5. O-proj + residual
            if use_mma {
                enc.setComputePipelineState(&self.p_q4_gemm_mma);
                self.ctx.bind_addr(lw.o_proj.packed, 0);
                self.ctx.bind_buf(&self.b_attn_scaled, 0, 1);
                self.ctx.bind_addr(dummy_addr, 2);
                self.ctx.bind_buf(&self.b_hidden, 0, 3);
                self.ctx.bind_buf(&self.b_args_o, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));
            } else {
                enc.setComputePipelineState(&self.p_q4_matmul);
                self.ctx.bind_addr(lw.o_proj.packed, 0);
                self.ctx.bind_buf(&self.b_attn_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_attn_gsum, 0, 2);
                self.ctx.bind_addr(dummy_addr, 3);
                self.ctx.bind_buf(&self.b_hidden, 0, 4);
                self.ctx.bind_buf(&self.b_args_o, 0, 5);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));
            }
            self.ctx.barrier_dispatch(&enc);

            // 6. Post-attention RMSNorm
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(lw.post_attention_layernorm, 1);
            self.ctx.bind_buf(&self.b_x_raw, 0, 2);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 3);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 4);
            self.ctx.bind_buf(&self.b_args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            // 7. Batched Router + Softmax + Top-K
            enc.setComputePipelineState(&self.p_router_topk_batch);
            self.ctx.bind_addr(lw.router_w, 0);
            self.ctx.bind_buf(&self.b_x_raw, 0, 1);
            self.ctx.bind_buf(&self.b_top_ids, 0, 2);
            self.ctx.bind_buf(&self.b_top_w, 0, 3);
            self.ctx.bind_buf(&self.b_sh_gate, 0, 4);
            self.ctx.bind_buf(&self.b_args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            // 8. Batched MoE Gate+Up+SwiGLU
            enc.setComputePipelineState(&self.p_gate_up_batch);
            self.ctx.bind_addr(lw.sw_gate_up.packed, 0);
            self.ctx.bind_addr(if lw.sh_gate_up != 0 { lw.sh_gate_up } else { dummy_addr }, 1);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 3);
            self.ctx.bind_buf(&self.b_top_ids, 0, 4);
            self.ctx.bind_buf(&self.b_inter, 0, 5);
            self.ctx.bind_buf(&self.b_args_base, 0, 6);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((total_inter + 7) / 8, b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            // 9. Pre-scale inter -> MoE Down + Weighted Reduce + Residual
            enc.setComputePipelineState(&self.p_prescale_inter);
            self.ctx.bind_buf(&self.b_inter, 0, 0);
            self.ctx.bind_buf(&self.b_inter_scaled, 0, 1);
            self.ctx.bind_buf(&self.b_inter_gsum, 0, 2);
            self.ctx.bind_buf(&self.b_args_base, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_down_reduce_batch);
            self.ctx.bind_addr(lw.sw_down.packed, 0);
            self.ctx.bind_addr(if lw.sh_down != 0 { lw.sh_down } else { dummy_addr }, 1);
            self.ctx.bind_buf(&self.b_inter_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_inter_gsum, 0, 3);
            self.ctx.bind_buf(&self.b_top_ids, 0, 4);
            self.ctx.bind_buf(&self.b_top_w, 0, 5);
            self.ctx.bind_buf(&self.b_sh_gate, 0, 6);
            self.ctx.bind_buf(&self.b_hidden, 0, 7);
            self.ctx.bind_buf(&self.b_args_base, 0, 8);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 7) / 8, b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);
        }

        if logits_mode == 1 {
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(self.weights.final_norm, 1);
            self.ctx.bind_buf(&self.b_x_raw, 0, 2);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 3);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 4);
            self.ctx.bind_buf(&self.b_args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            buf_slice_mut::<MoeLmArgs>(&self.lm_args, 1)[0] = MoeLmArgs {
                vocab_size: self.cfg.vocab_size as u32,
                b: 1,
            };
            let last_x_off = ((b - 1) * h * 4) as u64;
            let last_g_off = ((b - 1) * (h / 64) * 4) as u64;
            enc.setComputePipelineState(&self.p_lm_b1);
            self.ctx.bind_addr(self.weights.lm_head.packed, 0);
            self.ctx.bind_buf(&self.b_x_scaled, last_x_off, 1);
            self.ctx.bind_buf(&self.b_x_gsum, last_g_off, 2);
            self.ctx.bind_buf(&self.logits, 0, 3);
            self.ctx.bind_buf(&self.lm_args, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((self.cfg.vocab_size + 7) / 8, 1, 1),
                mtl_size(256, 1, 1),
            );
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_argmax_part);
            self.ctx.bind_buf(&self.logits, 0, 0);
            self.ctx.bind_buf(&self.argmax_part_val, 0, 1);
            self.ctx.bind_buf(&self.argmax_part_idx, 0, 2);
            self.ctx.bind_buf(&self.lm_args, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_argmax_final);
            self.ctx.bind_buf(&self.argmax_part_val, 0, 0);
            self.ctx.bind_buf(&self.argmax_part_idx, 0, 1);
            self.ctx.bind_buf(&self.argmax_id, 0, 2);
            self.ctx.bind_buf(&self.argmax_val, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(32, 1, 1));
        } else if logits_mode == 2 {
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(self.weights.final_norm, 1);
            self.ctx.bind_buf(&self.b_x_raw, 0, 2);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 3);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 4);
            self.ctx.bind_buf(&self.b_args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            buf_slice_mut::<MoeLmArgs>(&self.lm_args, 1)[0] = MoeLmArgs {
                vocab_size: self.cfg.vocab_size as u32,
                b: b as u32,
            };
            enc.setComputePipelineState(&self.p_lm_batch);
            self.ctx.bind_addr(self.weights.lm_head.packed, 0);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
            self.ctx.bind_buf(&self.b_logits, 0, 3);
            self.ctx.bind_buf(&self.lm_args, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((self.cfg.vocab_size + 7) / 8, 1, 1),
                mtl_size(256, 1, 1),
            );
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_argmax_part);
            self.ctx.bind_buf(&self.b_logits, 0, 0);
            self.ctx.bind_buf(&self.argmax_part_val, 0, 1);
            self.ctx.bind_buf(&self.argmax_part_idx, 0, 2);
            self.ctx.bind_buf(&self.lm_args, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_argmax_final);
            self.ctx.bind_buf(&self.argmax_part_val, 0, 0);
            self.ctx.bind_buf(&self.argmax_part_idx, 0, 1);
            self.ctx.bind_buf(&self.argmax_id, 0, 2);
            self.ctx.bind_buf(&self.argmax_val, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(32, 1, 1));
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        if logits_mode != 2 {
            self.pos += b as u32;
        }

        if logits_mode == 1 {
            Ok(vec![(
                buf_slice::<u32>(&self.argmax_id, 1)[0],
                buf_slice::<f32>(&self.argmax_val, 1)[0],
            )])
        } else if logits_mode == 2 {
            let ids = buf_slice::<u32>(&self.argmax_id, b);
            let vals = buf_slice::<f32>(&self.argmax_val, b);
            Ok((0..b).map(|i| (ids[i], vals[i])).collect())
        } else {
            Ok(Vec::new())
        }
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32], need_logits: bool) -> Result<(u32, f32), String> {
        if tokens.is_empty() {
            return Ok((0, 0.0));
        }
        let mut idx = 0usize;
        let mut last = (0u32, 0.0f32);
        while idx < tokens.len() {
            let end = (idx + MOE_PREFILL_CHUNK).min(tokens.len());
            let is_last = end == tokens.len();
            let mode = if is_last && need_logits { 1 } else { 0 };
            let res = self.run_batch_forward(&tokens[idx..end], mode)?;
            if is_last && need_logits {
                last = res.first().copied().unwrap_or((0, 0.0));
            }
            idx = end;
        }
        Ok(last)
    }

    pub fn verify_spec_batch(&mut self, tokens: &[u32]) -> Result<Vec<(u32, f32)>, String> {
        self.run_batch_forward(tokens, 2)
    }

    pub fn ensure_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= MOE_MAX_BATCH_SLOTS {
            return Err(format!("MoE batch slot {slot} exceeds max {MOE_MAX_BATCH_SLOTS}"));
        }
        if slot == 0 {
            return Ok(());
        }
        let idx = slot - 1;
        if self.extra_kv_slots[idx].is_some() {
            return Ok(());
        }
        let kv_bytes = if self.cfg.kv_q4 {
            self.cfg.num_key_value_heads * self.max_seq * (self.cfg.head_dim / 2 + self.cfg.head_dim / 8)
        } else if self.cfg.kv_int8 {
            self.cfg.num_key_value_heads * self.max_seq * (self.cfg.head_dim + 4)
        } else {
            self.cfg.num_key_value_heads * self.max_seq * self.cfg.head_dim * 2
        };
        let mut caches = Vec::with_capacity(self.cfg.num_layers);
        for _ in 0..self.cfg.num_layers {
            caches.push(MoeKvCache {
                k_cache: self.ctx.alloc_shared_zeroed(kv_bytes)?,
                v_cache: self.ctx.alloc_shared_zeroed(kv_bytes)?,
            });
        }
        self.ctx.commit_residency();
        self.extra_kv_slots[idx] = Some(caches);
        self.extra_slot_pos[slot] = 0;
        Ok(())
    }

    pub fn slot_pos(&self, slot: usize) -> u32 {
        if slot == 0 { self.pos } else { self.extra_slot_pos[slot] }
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if slot == 0 { self.pos = 0; } else if slot < MOE_MAX_BATCH_SLOTS { self.extra_slot_pos[slot] = 0; }
    }

    fn swap_extra_slot(&mut self, slot: usize) {
        debug_assert!(slot > 0 && slot < MOE_MAX_BATCH_SLOTS);
        let extra = self.extra_kv_slots[slot - 1].as_mut().expect("extra MoE slot must be allocated");
        std::mem::swap(&mut self.kv_caches, extra);
        std::mem::swap(&mut self.pos, &mut self.extra_slot_pos[slot]);
    }

    pub fn snapshot_slot(&mut self, slot: usize, tokens: Vec<u32>) -> StateSnapshot {
        if slot == 0 { return self.snapshot_state(tokens); }
        self.swap_extra_slot(slot);
        let snap = self.snapshot_state(tokens);
        self.swap_extra_slot(slot);
        snap
    }

    pub fn restore_slot(&mut self, slot: usize, snap: &StateSnapshot) -> Result<(), String> {
        self.ensure_slot(slot)?;
        if slot == 0 { self.restore_state(snap); return Ok(()); }
        self.swap_extra_slot(slot);
        self.restore_state(snap);
        self.swap_extra_slot(slot);
        Ok(())
    }

    pub fn prefill_tokens_slot(&mut self, slot: usize, tokens: &[u32], need_logits: bool) -> Result<(u32, f32), String> {
        if tokens.is_empty() { return Ok((0, 0.0)); }
        self.ensure_slot(slot)?;
        if slot == 0 { return self.prefill_tokens(tokens, need_logits); }
        self.swap_extra_slot(slot);
        let res = self.prefill_tokens(tokens, need_logits);
        self.swap_extra_slot(slot);
        res
    }

    /// True single-pass GPU-batched continuous decode across `1..=4` independent Standard MoE sequences.
    /// Reads all attention projections, routers, shared experts, and LM head ONCE per step!
    pub fn step_decode_multi_slot(&mut self, active: &[(usize, u32)]) -> Result<Vec<(u32, f32)>, String> {
        let b = active.len();
        if b == 0 || b > MOE_MAX_BATCH_SLOTS {
            return Err(format!("MoE step_decode_multi_slot batch size {b} must be in 1..={MOE_MAX_BATCH_SLOTS}"));
        }
        for &(slot, _) in active {
            self.ensure_slot(slot)?;
            if (self.slot_pos(slot) as usize) >= self.max_seq {
                return Err(format!("MoE slot {slot} exceeded max_seq={}", self.max_seq));
            }
        }

        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let i_dim = self.cfg.moe_intermediate_size;
        let sh_dim = if self.weights.has_shared_expert { self.cfg.shared_expert_intermediate_size } else { 0 };
        let total_inter = self.cfg.top_k * i_dim + sh_dim;
        let tgs_b = (b + 7) / 8;

        {
            let tids = buf_slice_mut::<u32>(&self.b_token_ids, b);
            for (i, &(_, tok)) in active.iter().enumerate() {
                tids[i] = tok;
            }
        }

        let meta_base = self.b_multi_slot_meta.contents().as_ptr() as *mut u8;
        for l in 0..self.cfg.num_layers {
            let mut meta = MoeMultiSlotMeta {
                k_caches: [0; MOE_MAX_BATCH_SLOTS],
                v_caches: [0; MOE_MAX_BATCH_SLOTS],
                slot_pos: [0; MOE_MAX_BATCH_SLOTS],
            };
            for (bi, &(slot, _)) in active.iter().enumerate() {
                let kv = if slot == 0 {
                    &self.kv_caches[l]
                } else {
                    let extra = self
                        .extra_kv_slots
                        .get(slot - 1)
                        .and_then(|s| s.as_ref())
                        .ok_or_else(|| format!("unallocated MoE extra KV slot {slot}"))?;
                    &extra[l]
                };
                meta.k_caches[bi] = kv.k_cache.gpuAddress();
                meta.v_caches[bi] = kv.v_cache.gpuAddress();
                meta.slot_pos[bi] = self.slot_pos(slot);
            }
            unsafe {
                std::ptr::write(meta_base.add(l * MOE_MULTI_SLOT_META_STRIDE) as *mut MoeMultiSlotMeta, meta);
            }
        }

        let mk = |m: usize, k: usize, add_res: u32, has_bias: u32| MoeBatchArgs {
            b: b as u32,
            start_pos: 0,
            max_seq: self.max_seq as u32,
            m: m as u32,
            k: k as u32,
            add_residual: add_res,
            has_bias,
            eps: self.cfg.rms_norm_eps,
        };
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_base, 1)[0] = mk(h, h, 0, 0);
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_q, 1)[0] = mk(q_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].q_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_k, 1)[0] = mk(kv_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].k_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_v, 1)[0] = mk(kv_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].v_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_o, 1)[0] = mk(h, q_dim, 1, 0);
        buf_slice_mut::<MoeBatchArgs>(&self.b_args_attn, 1)[0] = mk(h, h, 0, if self.weights.has_qk_norm { 1 } else { 0 });

        let cb = self.decode_slot.begin(&self.ctx)?;
        let enc = cb.computeCommandEncoder().ok_or("MoE multi-slot encoder failed")?;

        enc.setComputePipelineState(&self.p_embed_batch);
        self.ctx.bind_addr(self.weights.embed_tokens.packed, 0);
        self.ctx.bind_buf(&self.b_token_ids, 0, 1);
        self.ctx.bind_buf(&self.b_hidden, 0, 2);
        self.ctx.bind_buf(&self.b_args_base, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        let dummy_addr = self.dummy_buf.gpuAddress();
        for l in 0..self.cfg.num_layers {
            let lw = &self.weights.layers[l];
            let meta_off = (l * MOE_MULTI_SLOT_META_STRIDE) as u64;

            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(lw.input_layernorm, 1);
            self.ctx.bind_buf(&self.b_x_raw, 0, 2);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 3);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 4);
            self.ctx.bind_buf(&self.b_args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_q4_matmul);
            self.ctx.bind_addr(lw.q_proj.packed, 0);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
            self.ctx.bind_addr(if lw.q_bias != 0 { lw.q_bias } else { dummy_addr }, 3);
            self.ctx.bind_buf(&self.b_q_tmp, 0, 4);
            self.ctx.bind_buf(&self.b_args_q, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((q_dim + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));

            self.ctx.bind_addr(lw.k_proj.packed, 0);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
            self.ctx.bind_addr(if lw.k_bias != 0 { lw.k_bias } else { dummy_addr }, 3);
            self.ctx.bind_buf(&self.b_k_tmp, 0, 4);
            self.ctx.bind_buf(&self.b_args_k, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));

            self.ctx.bind_addr(lw.v_proj.packed, 0);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
            self.ctx.bind_addr(if lw.v_bias != 0 { lw.v_bias } else { dummy_addr }, 3);
            self.ctx.bind_buf(&self.b_v_tmp, 0, 4);
            self.ctx.bind_buf(&self.b_args_v, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_attn_prep_multi_slot);
            self.ctx.bind_buf(&self.b_q_tmp, 0, 0);
            self.ctx.bind_buf(&self.b_k_tmp, 0, 1);
            self.ctx.bind_buf(&self.b_v_tmp, 0, 2);
            self.ctx.bind_addr(if lw.q_norm != 0 { lw.q_norm } else { dummy_addr }, 3);
            self.ctx.bind_addr(if lw.k_norm != 0 { lw.k_norm } else { dummy_addr }, 4);
            self.ctx.bind_buf(&self.b_q_rope, 0, 5);
            self.ctx.bind_buf(&self.b_multi_slot_meta, meta_off, 6);
            self.ctx.bind_buf(&self.b_args_attn, 0, 7);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(self.cfg.num_attention_heads + self.cfg.num_key_value_heads, b, 1),
                mtl_size(256, 1, 1),
            );
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_gqa_multi_slot);
            self.ctx.bind_buf(&self.b_q_rope, 0, 0);
            self.ctx.bind_buf(&self.b_multi_slot_meta, meta_off, 1);
            self.ctx.bind_buf(&self.b_attn_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_attn_gsum, 0, 3);
            self.ctx.bind_buf(&self.b_args_base, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(self.cfg.num_attention_heads, b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_q4_matmul);
            self.ctx.bind_addr(lw.o_proj.packed, 0);
            self.ctx.bind_buf(&self.b_attn_scaled, 0, 1);
            self.ctx.bind_buf(&self.b_attn_gsum, 0, 2);
            self.ctx.bind_addr(dummy_addr, 3);
            self.ctx.bind_buf(&self.b_hidden, 0, 4);
            self.ctx.bind_buf(&self.b_args_o, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(lw.post_attention_layernorm, 1);
            self.ctx.bind_buf(&self.b_x_raw, 0, 2);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 3);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 4);
            self.ctx.bind_buf(&self.b_args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_router_topk_batch);
            self.ctx.bind_addr(lw.router_w, 0);
            self.ctx.bind_buf(&self.b_x_raw, 0, 1);
            self.ctx.bind_buf(&self.b_top_ids, 0, 2);
            self.ctx.bind_buf(&self.b_top_w, 0, 3);
            self.ctx.bind_buf(&self.b_sh_gate, 0, 4);
            self.ctx.bind_buf(&self.b_args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_gate_up_batch);
            self.ctx.bind_addr(lw.sw_gate_up.packed, 0);
            self.ctx.bind_addr(if lw.sh_gate_up != 0 { lw.sh_gate_up } else { dummy_addr }, 1);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 3);
            self.ctx.bind_buf(&self.b_top_ids, 0, 4);
            self.ctx.bind_buf(&self.b_inter, 0, 5);
            self.ctx.bind_buf(&self.b_args_base, 0, 6);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((total_inter + 7) / 8, b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_prescale_inter);
            self.ctx.bind_buf(&self.b_inter, 0, 0);
            self.ctx.bind_buf(&self.b_inter_scaled, 0, 1);
            self.ctx.bind_buf(&self.b_inter_gsum, 0, 2);
            self.ctx.bind_buf(&self.b_args_base, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_down_reduce_batch);
            self.ctx.bind_addr(lw.sw_down.packed, 0);
            self.ctx.bind_addr(if lw.sh_down != 0 { lw.sh_down } else { dummy_addr }, 1);
            self.ctx.bind_buf(&self.b_inter_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_inter_gsum, 0, 3);
            self.ctx.bind_buf(&self.b_top_ids, 0, 4);
            self.ctx.bind_buf(&self.b_top_w, 0, 5);
            self.ctx.bind_buf(&self.b_sh_gate, 0, 6);
            self.ctx.bind_buf(&self.b_hidden, 0, 7);
            self.ctx.bind_buf(&self.b_args_base, 0, 8);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 7) / 8, b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);
        }

        enc.setComputePipelineState(&self.p_rmsnorm_batch);
        self.ctx.bind_buf(&self.b_hidden, 0, 0);
        self.ctx.bind_addr(self.weights.final_norm, 1);
        self.ctx.bind_buf(&self.b_x_raw, 0, 2);
        self.ctx.bind_buf(&self.b_x_scaled, 0, 3);
        self.ctx.bind_buf(&self.b_x_gsum, 0, 4);
        self.ctx.bind_buf(&self.b_args_base, 0, 5);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        buf_slice_mut::<MoeLmArgs>(&self.lm_args, 1)[0] = MoeLmArgs {
            vocab_size: self.cfg.vocab_size as u32,
            b: b as u32,
        };
        enc.setComputePipelineState(&self.p_lm_batch);
        self.ctx.bind_addr(self.weights.lm_head.packed, 0);
        self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
        self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
        self.ctx.bind_buf(&self.b_logits, 0, 3);
        self.ctx.bind_buf(&self.lm_args, 0, 4);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((self.cfg.vocab_size + 7) / 8, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.p_argmax_part);
        self.ctx.bind_buf(&self.b_logits, 0, 0);
        self.ctx.bind_buf(&self.argmax_part_val, 0, 1);
        self.ctx.bind_buf(&self.argmax_part_idx, 0, 2);
        self.ctx.bind_buf(&self.lm_args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, b, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.p_argmax_final);
        self.ctx.bind_buf(&self.argmax_part_val, 0, 0);
        self.ctx.bind_buf(&self.argmax_part_idx, 0, 1);
        self.ctx.bind_buf(&self.argmax_id, 0, 2);
        self.ctx.bind_buf(&self.argmax_val, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(32, 1, 1));

        enc.endEncoding();
        self.ctx.submit_and_wait4_fast(&cb)?;

        for &(slot, _) in active {
            if slot == 0 { self.pos += 1; } else { self.extra_slot_pos[slot] += 1; }
        }
        let ids = buf_slice::<u32>(&self.argmax_id, b);
        let vals = buf_slice::<f32>(&self.argmax_val, b);
        Ok((0..b).map(|i| (ids[i], vals[i])).collect())
    }

    pub fn batch_logits_slice(&self, b_idx: usize) -> &[f32] {
        self.spec_logits_slice(b_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    fn f32_to_bf16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    fn quantize_q4_matrix(mat: &[f32], rows: usize, k: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>, Vec<f32>) {
        let groups = k / 64;
        let mut w_u32 = vec![0u32; rows * (k / 8)];
        let mut scales = vec![0u16; rows * groups];
        let mut biases = vec![0u16; rows * groups];
        let mut deq = vec![0.0f32; rows * k];
        for r in 0..rows {
            for g in 0..groups {
                let slice = &mat[r * k + g * 64..r * k + (g + 1) * 64];
                let mn = slice.iter().cloned().fold(f32::INFINITY, f32::min);
                let mx = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sc_raw = ((mx - mn) / 15.0).max(1e-6);
                let sc_bf = f32_to_bf16(sc_raw);
                let bi_bf = f32_to_bf16(mn);
                let sc = bf16_to_f32(sc_bf);
                let bi = bf16_to_f32(bi_bf);
                scales[r * groups + g] = sc_bf;
                biases[r * groups + g] = bi_bf;
                for wi in 0..8 {
                    let mut word = 0u32;
                    for nib in 0..8 {
                        let idx = wi * 8 + nib;
                        let q = ((slice[idx] - bi) / sc).round().clamp(0.0, 15.0) as u32;
                        word |= q << (nib * 4);
                        deq[r * k + g * 64 + idx] = (q as f32) * sc + bi;
                    }
                    w_u32[r * (k / 8) + g * 8 + wi] = word;
                }
            }
        }
        (w_u32, scales, biases, deq)
    }

    #[test]
    fn standard_moe_compiles_real_world_architectures_and_matches_fp32_reference() {
        // 1. Verify Metal 4 shader compilation across 4 real-world StandardMoE geometries!
        let ctx = Metal4Context::new().expect("Metal4Context");
        let archs = [
            // Qwen3-30B-A3B
            ("qwen3_moe", 151936, 2048, 768, 0, 48, 32, 4, 128, 128, 8, true, true, false, false, false),
            // Qwen3-235B-A22B
            ("qwen3_moe", 151936, 4096, 1536, 0, 94, 64, 4, 128, 128, 8, true, true, false, false, false),
            // Mixtral-8x7B
            ("mixtral", 32000, 4096, 14336, 0, 32, 32, 8, 128, 8, 2, true, false, false, false, false),
            // Qwen2-57B-A14B (with shared expert + shared gate + QKV bias)
            ("qwen2_moe", 151936, 3584, 2560, 20480, 28, 28, 4, 128, 64, 8, false, false, true, true, true),
        ];
        for (mt, v, h, inter, sh, l, nh, nkv, hd, e, k, norm_top, qkn, qkvb, has_sh, has_shg) in archs {
            let cfg = StandardMoeConfig {
                model_type: mt.into(),
                vocab_size: v,
                hidden_size: h,
                moe_intermediate_size: inter,
                shared_expert_intermediate_size: sh,
                num_layers: l,
                num_attention_heads: nh,
                num_key_value_heads: nkv,
                head_dim: hd,
                num_experts: e,
                top_k: k,
                norm_topk_prob: norm_top,
                rope_theta: 1_000_000.0,
                partial_rotary_factor: 1.0,
                llama3_rope: None,
                rms_norm_eps: 1e-6,
                tie_word_embeddings: false,
                eos_token_ids: vec![2],
                quant_bits: 4,
                quant_group_size: 64,
                kv_int8: false,
                kv_q4: false,
                weight_names: Default::default(),
                shader_spec: Default::default(),
                opt_profile: Default::default(),
            };
            cfg.validate().expect("cfg.validate");
            let hdr = cfg.shader_header(false, qkn, false, qkvb, has_sh, has_shg);
            let src = format!("{hdr}{MOE_SHADER}");
            let lib = ctx.compile_library(&src).unwrap_or_else(|err| panic!("Compile failed for {mt} H={h}: {err}"));
            let _ = ctx.make_pipeline(&lib, "moe_persistent_decode", true, None).expect("persistent pipeline");
            let _ = ctx.make_pipeline(&lib, "moe_q4_gemm_mma", false, None).expect("mma pipeline");
        }

        // 2. Build a synthetic 2-layer 4-bit StandardMoE model and verify GPU vs independent Rust FP32 reference!
        let dir = std::env::temp_dir().join(format!("sinter_moe_ref_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (v, h, inter, sh_inter, layers, nh, nkv, hd, nexp, topk) = (64, 128, 64, 64, 2, 4, 2, 64, 8, 2);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let eps = 1e-6f32;
        let theta = 10000.0f64;

        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "model_type": "qwen3_moe",
                "vocab_size": v,
                "hidden_size": h,
                "moe_intermediate_size": inter,
                "shared_expert_intermediate_size": sh_inter,
                "num_hidden_layers": layers,
                "num_attention_heads": nh,
                "num_key_value_heads": nkv,
                "head_dim": hd,
                "num_experts": nexp,
                "num_experts_per_tok": topk,
                "norm_topk_prob": true,
                "rope_theta": theta,
                "rms_norm_eps": eps,
                "tie_word_embeddings": false,
                "eos_token_id": 2,
                "quantization": { "group_size": 64, "bits": 4 }
            }))
            .unwrap(),
        )
        .unwrap();

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        fn next_rand(seed: &mut u64, scale: f32) -> f32 {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        }
        fn gen_mat(seed: &mut u64, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
            (0..rows * cols).map(|_| next_rand(seed, scale)).collect()
        }
        fn gen_norm(seed: &mut u64, n: usize) -> Vec<f32> {
            (0..n).map(|_| 1.0 + next_rand(seed, 0.1)).collect()
        }

        let mut tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let push_bf16 = |tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: &str, shape: Vec<usize>, vals: &[f32]| -> Vec<f32> {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            let mut rounded = Vec::with_capacity(vals.len());
            for &x in vals {
                let b = f32_to_bf16(x);
                bytes.extend_from_slice(&b.to_le_bytes());
                rounded.push(bf16_to_f32(b));
            }
            tensors.push((name.to_string(), "BF16".into(), shape, bytes));
            rounded
        };
        let push_q4 = |tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, prefix: &str, rows: usize, cols: usize, vals: &[f32]| -> Vec<f32> {
            let (w, s, b, deq) = quantize_q4_matrix(vals, rows, cols);
            let mut wb = Vec::with_capacity(w.len() * 4);
            for x in w { wb.extend_from_slice(&x.to_le_bytes()); }
            let mut sb = Vec::with_capacity(s.len() * 2);
            for x in s { sb.extend_from_slice(&x.to_le_bytes()); }
            let mut bb = Vec::with_capacity(b.len() * 2);
            for x in b { bb.extend_from_slice(&x.to_le_bytes()); }
            tensors.push((format!("{prefix}.weight"), "U32".into(), vec![rows, cols / 8], wb));
            tensors.push((format!("{prefix}.scales"), "BF16".into(), vec![rows, cols / 64], sb));
            tensors.push((format!("{prefix}.biases"), "BF16".into(), vec![rows, cols / 64], bb));
            deq
        };
        let push_q4_3d = |tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, prefix: &str, e: usize, rows: usize, cols: usize, vals: &[f32]| -> Vec<f32> {
            let (w, s, b, deq) = quantize_q4_matrix(vals, e * rows, cols);
            let mut wb = Vec::with_capacity(w.len() * 4);
            for x in w { wb.extend_from_slice(&x.to_le_bytes()); }
            let mut sb = Vec::with_capacity(s.len() * 2);
            for x in s { sb.extend_from_slice(&x.to_le_bytes()); }
            let mut bb = Vec::with_capacity(b.len() * 2);
            for x in b { bb.extend_from_slice(&x.to_le_bytes()); }
            tensors.push((format!("{prefix}.weight"), "U32".into(), vec![e, rows, cols / 8], wb));
            tensors.push((format!("{prefix}.scales"), "BF16".into(), vec![e, rows, cols / 64], sb));
            tensors.push((format!("{prefix}.biases"), "BF16".into(), vec![e, rows, cols / 64], bb));
            deq
        };

        let embed_deq = push_q4(&mut tensors, "model.embed_tokens", v, h, &gen_mat(&mut seed, v, h, 0.5));
        let final_norm = push_bf16(&mut tensors, "model.norm.weight", vec![h], &gen_norm(&mut seed, h));
        let lm_deq = push_q4(&mut tensors, "lm_head", v, h, &gen_mat(&mut seed, v, h, 0.25));

        struct RefLayer {
            in_ln: Vec<f32>,
            post_ln: Vec<f32>,
            q: Vec<f32>,
            k: Vec<f32>,
            v: Vec<f32>,
            qn: Vec<f32>,
            kn: Vec<f32>,
            o: Vec<f32>,
            router: Vec<f32>,
            sh_gate: Vec<f32>,
            sw_g: Vec<f32>,
            sw_u: Vec<f32>,
            sw_d: Vec<f32>,
            sh_g: Vec<f32>,
            sh_u: Vec<f32>,
            sh_d: Vec<f32>,
        }
        let mut ref_layers = Vec::new();
        for l in 0..layers {
            let p = format!("model.layers.{l}");
            let in_ln = push_bf16(&mut tensors, &format!("{p}.input_layernorm.weight"), vec![h], &gen_norm(&mut seed, h));
            let post_ln = push_bf16(&mut tensors, &format!("{p}.post_attention_layernorm.weight"), vec![h], &gen_norm(&mut seed, h));
            let q = push_q4(&mut tensors, &format!("{p}.self_attn.q_proj"), q_dim, h, &gen_mat(&mut seed, q_dim, h, 0.15));
            let k = push_q4(&mut tensors, &format!("{p}.self_attn.k_proj"), kv_dim, h, &gen_mat(&mut seed, kv_dim, h, 0.15));
            let vv = push_q4(&mut tensors, &format!("{p}.self_attn.v_proj"), kv_dim, h, &gen_mat(&mut seed, kv_dim, h, 0.15));
            let qn = push_bf16(&mut tensors, &format!("{p}.self_attn.q_norm.weight"), vec![hd], &gen_norm(&mut seed, hd));
            let kn = push_bf16(&mut tensors, &format!("{p}.self_attn.k_norm.weight"), vec![hd], &gen_norm(&mut seed, hd));
            let o = push_q4(&mut tensors, &format!("{p}.self_attn.o_proj"), h, q_dim, &gen_mat(&mut seed, h, q_dim, 0.15));
            let router = push_bf16(&mut tensors, &format!("{p}.mlp.gate.weight"), vec![nexp, h], &gen_mat(&mut seed, nexp, h, 0.4));
            let sh_gate = push_bf16(&mut tensors, &format!("{p}.mlp.shared_expert_gate.weight"), vec![1, h], &gen_mat(&mut seed, 1, h, 0.3));
            let sw_g = push_q4_3d(&mut tensors, &format!("{p}.mlp.switch_mlp.gate_proj"), nexp, inter, h, &gen_mat(&mut seed, nexp * inter, h, 0.2));
            let sw_u = push_q4_3d(&mut tensors, &format!("{p}.mlp.switch_mlp.up_proj"), nexp, inter, h, &gen_mat(&mut seed, nexp * inter, h, 0.2));
            let sw_d = push_q4_3d(&mut tensors, &format!("{p}.mlp.switch_mlp.down_proj"), nexp, h, inter, &gen_mat(&mut seed, nexp * h, inter, 0.2));
            let sh_g = push_q4(&mut tensors, &format!("{p}.mlp.shared_expert.gate_proj"), sh_inter, h, &gen_mat(&mut seed, sh_inter, h, 0.2));
            let sh_u = push_q4(&mut tensors, &format!("{p}.mlp.shared_expert.up_proj"), sh_inter, h, &gen_mat(&mut seed, sh_inter, h, 0.2));
            let sh_d = push_q4(&mut tensors, &format!("{p}.mlp.shared_expert.down_proj"), h, sh_inter, &gen_mat(&mut seed, h, sh_inter, 0.2));
            ref_layers.push(RefLayer { in_ln, post_ln, q, k, v: vv, qn, kn, o, router, sh_gate, sw_g, sw_u, sw_d, sh_g, sh_u, sh_d });
        }

        // Write single safetensors file
        let mut hdr_map = serde_json::Map::new();
        let mut data_buf: Vec<u8> = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data_buf.len();
            data_buf.extend_from_slice(&bytes);
            let end = data_buf.len();
            hdr_map.insert(name, json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }));
        }
        let hdr_bytes = serde_json::to_vec(&Value::Object(hdr_map)).unwrap();
        let mut f = File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&data_buf).unwrap();
        drop(f);

        // Pure Rust FP32 reference forward pass over sequence [3, 17, 5, 42, 9, 11]
        let prompt = [3u32, 17, 5, 42, 9, 11];
        let rmsnorm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = (ms + eps).sqrt().recip();
            x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
        };
        let matvec = |w: &[f32], x: &[f32], m: usize, k: usize| -> Vec<f32> {
            (0..m).map(|r| (0..k).map(|c| w[r * k + c] * x[c]).sum::<f32>()).collect()
        };
        let apply_rope = |vec: &mut [f32], pos: usize| {
            let half = hd / 2;
            for i in 0..half {
                let inv = 1.0f64 / theta.powf((2 * i) as f64 / (hd as f64));
                let ang = (pos as f64 * inv) as f32;
                let (sn, cs) = ang.sin_cos();
                let v0 = vec[i];
                let v1 = vec[i + half];
                vec[i] = v0 * cs - v1 * sn;
                vec[i + half] = v1 * cs + v0 * sn;
            }
        };

        let mut k_hist: Vec<Vec<Vec<Vec<f32>>>> = vec![vec![Vec::new(); nkv]; layers];
        let mut v_hist: Vec<Vec<Vec<Vec<f32>>>> = vec![vec![Vec::new(); nkv]; layers];
        let mut ref_logits = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            let mut hid = embed_deq[(tok as usize) * h..(tok as usize + 1) * h].to_vec();
            for l in 0..layers {
                let rl = &ref_layers[l];
                let xn = rmsnorm(&hid, &rl.in_ln);
                let qv = matvec(&rl.q, &xn, q_dim, h);
                let kv = matvec(&rl.k, &xn, kv_dim, h);
                let vv = matvec(&rl.v, &xn, kv_dim, h);
                for kvh in 0..nkv {
                    let mut kh = rmsnorm(&kv[kvh * hd..(kvh + 1) * hd], &rl.kn);
                    apply_rope(&mut kh, pos);
                    k_hist[l][kvh].push(kh);
                    v_hist[l][kvh].push(vv[kvh * hd..(kvh + 1) * hd].to_vec());
                }
                let mut attn_out = vec![0.0f32; q_dim];
                let scale = (hd as f32).sqrt().recip();
                for hq in 0..nh {
                    let kvh = hq / (nh / nkv);
                    let mut qh = rmsnorm(&qv[hq * hd..(hq + 1) * hd], &rl.qn);
                    apply_rope(&mut qh, pos);
                    let scores: Vec<f32> = (0..=pos)
                        .map(|t| qh.iter().zip(k_hist[l][kvh][t].iter()).map(|(a, b)| a * b).sum::<f32>() * scale)
                        .collect();
                    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let se: f32 = exps.iter().sum();
                    for d in 0..hd {
                        attn_out[hq * hd + d] = (0..=pos).map(|t| (exps[t] / se) * v_hist[l][kvh][t][d]).sum();
                    }
                }
                let o_out = matvec(&rl.o, &attn_out, h, q_dim);
                for i in 0..h { hid[i] += o_out[i]; }

                let xn2 = rmsnorm(&hid, &rl.post_ln);
                let rlog = matvec(&rl.router, &xn2, nexp, h);
                let mx = rlog.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = rlog.iter().map(|s| (s - mx).exp()).collect();
                let se: f32 = exps.iter().sum();
                let mut probs: Vec<(usize, f32)> = exps.iter().enumerate().map(|(i, &e)| (i, e / se)).collect();
                probs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                probs.truncate(topk);
                let psum: f32 = probs.iter().map(|x| x.1).sum();
                let mut mlp_sum = vec![0.0f32; h];
                for &(eid, p) in &probs {
                    let w = p / psum;
                    let g = matvec(&rl.sw_g[eid * inter * h..(eid + 1) * inter * h], &xn2, inter, h);
                    let u = matvec(&rl.sw_u[eid * inter * h..(eid + 1) * inter * h], &xn2, inter, h);
                    let inter_v: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                    let dn = matvec(&rl.sw_d[eid * h * inter..(eid + 1) * h * inter], &inter_v, h, inter);
                    for i in 0..h { mlp_sum[i] += w * dn[i]; }
                }
                let sh_g_logit = matvec(&rl.sh_gate, &xn2, 1, h)[0];
                let sh_w = 1.0 / (1.0 + (-sh_g_logit).exp());
                let sg = matvec(&rl.sh_g, &xn2, sh_inter, h);
                let su = matvec(&rl.sh_u, &xn2, sh_inter, h);
                let s_inter: Vec<f32> = sg.iter().zip(su.iter()).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                let s_dn = matvec(&rl.sh_d, &s_inter, h, sh_inter);
                for i in 0..h { hid[i] += mlp_sum[i] + sh_w * s_dn[i]; }
            }
            let fn_out = rmsnorm(&hid, &final_norm);
            ref_logits = matvec(&lm_deq, &fn_out, v, h);
        }
        let ref_top = ref_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .unwrap()
            .0 as u32;

        // Run GPU MoeEngine: persistent B=1, MMA prefill (B=6 > 4), spec verify (B=4), and GPU burst!
        let mut eng = MoeEngine::load(&dir, 64).expect("MoeEngine::load");
        let mut last_step = (0u32, 0.0f32);
        for &tok in &prompt {
            last_step = eng.step_persistent_logits(tok).expect("step_persistent_logits");
        }
        let gpu_logits = eng.logits_slice().to_vec();
        let max_diff = gpu_logits
            .iter()
            .zip(ref_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(last_step.0, ref_top, "GPU persistent argmax mismatch vs FP32 reference (max_diff={max_diff})");
        assert!(max_diff < 1e-2, "GPU persistent logits diverged from FP32 reference: max_diff={max_diff}");

        // Generate 8 greedy tokens via persistent step, then compare against prefill(B=6 MMA) + burst + spec!
        let mut step_gen = vec![last_step.0];
        for _ in 0..7 {
            step_gen.push(eng.step_persistent_greedy(*step_gen.last().unwrap()).unwrap().0);
        }

        eng.reset_state();
        let pf_first = eng.prefill_tokens(&prompt, true).unwrap().0;
        let pf_logits = eng.logits_slice().to_vec();
        let pf_diff = pf_logits.iter().zip(ref_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(pf_first, ref_top, "GPU MMA prefill argmax mismatch vs FP32 reference (pf_diff={pf_diff})");
        assert!(pf_diff < 2e-2, "GPU MMA prefill logits diverged from FP32 reference: pf_diff={pf_diff}");

        let mut burst_gen = vec![pf_first];
        eng.step_persistent_burst(pf_first, 7, &[2], |t| {
            burst_gen.push(t);
            true
        })
        .unwrap();
        assert_eq!(burst_gen, step_gen, "GPU burst diverged from persistent step!");

        eng.reset_state();
        eng.prefill_tokens(&prompt, false).unwrap();
        let spec_res = eng.verify_spec_batch(&step_gen[..4]).unwrap();
        let spec_ids: Vec<u32> = spec_res.iter().map(|x| x.0).collect();
        assert_eq!(spec_ids, step_gen[1..5], "GPU spec verify diverged from persistent step!");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
