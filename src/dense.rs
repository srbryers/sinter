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

use crate::config::DenseConfig;
use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, DecodeCommandSlot, Metal4Context};
use crate::model::StateSnapshot;
use crate::weights::QWeight;

const PACK_SHADER: &str = include_str!("../shaders/pack.metal");
const DENSE_SHADER: &str = include_str!("../shaders/dense.metal");

pub const DENSE_PREFILL_CHUNK: usize = 128;
pub const DENSE_MAX_SPEC_B: usize = 16;
pub const DENSE_MAX_BATCH_SLOTS: usize = 8;
pub const DENSE_BURST_CHUNK: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseTapArgs {
    b: u32,
    tap_slot: u32,
    h: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseCompactKvArgs {
    prefix_len: u32,
    num_accept: u32,
    max_seq: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseMultiSlotMeta {
    k_caches: [u64; DENSE_MAX_BATCH_SLOTS],
    v_caches: [u64; DENSE_MAX_BATCH_SLOTS],
    slot_pos: [u32; DENSE_MAX_BATCH_SLOTS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseMultiSlotScratch {
    hidden: u64,
    x_scaled: u64,
    x_gsum: u64,
    q_tmp: u64,
    k_tmp: u64,
    v_tmp: u64,
    attn_scaled: u64,
    attn_gsum: u64,
    inter: u64,
    inter_scaled: u64,
    inter_gsum: u64,
    embed_p: u64,
    final_norm_w: u64,
    lm_p: u64,
    logits: u64,
    part_val: u64,
    part_idx: u64,
    out_id: u64,
    out_val: u64,
    attn_gate_tmp: u64,
    residual_tmp: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseMultiSlotRunArgs {
    token_ids: [u32; DENSE_MAX_BATCH_SLOTS],
    b: u32,
    max_seq: u32,
    num_layers: u32,
    vocab_size: u32,
    eps: f32,
    pad0: u32,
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
struct DenseLayerDesc {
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
    gate_up_p: u64,
    down_p: u64,
    pre_feedforward_layernorm: u64,
    post_feedforward_layernorm: u64,
    attn_gate_p: u64,
    sliding_window: u32,
    layer_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseScratchDesc {
    hidden: u64,
    x_scaled: u64,
    x_gsum: u64,
    q_tmp: u64,
    k_tmp: u64,
    v_tmp: u64,
    attn_scaled: u64,
    attn_gsum: u64,
    inter: u64,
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
    attn_gate_tmp: u64,
    residual_tmp: u64,
    df_taps: u64,
    df_tap_layers: [u32; 5],
    df_pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseRunArgs {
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
struct DenseLmArgs {
    vocab_size: u32,
    b: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseBatchArgs {
    b: u32,
    start_pos: u32,
    max_seq: u32,
    m: u32,
    k: u32,
    add_residual: u32,
    has_bias: u32,
    eps: f32,
    layer_flags: u32,
    sliding_window: u32,
}

struct DenseLayerWeights {
    input_layernorm: u64,
    post_attention_layernorm: u64,
    pre_feedforward_layernorm: u64,
    post_feedforward_layernorm: u64,
    q_proj: QWeight,
    k_proj: QWeight,
    v_proj: QWeight,
    attn_gate_proj: Option<QWeight>,
    q_bias: u64,
    k_bias: u64,
    v_bias: u64,
    q_norm: u64,
    k_norm: u64,
    o_proj: QWeight,
    gate_up: QWeight,
    down_proj: QWeight,
}

pub struct DenseWeights {
    #[allow(dead_code)]
    private_arenas: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub total_weight_bytes: u64,
    pub load_seconds: f64,
    pub is_f16: bool,
    pub has_qk_norm: bool,
    pub has_qkv_bias: bool,
    pub has_attn_gate: bool,
    pub has_sandwich_norm: bool,
    embed_tokens: QWeight,
    layers: Vec<DenseLayerWeights>,
    final_norm: u64,
    lm_head: QWeight,
}

struct TensorEntry {
    gpu_addr: u64,
    dtype: String,
    shape: Vec<usize>,
    byte_len: usize,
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

fn packed_q_bytes(total_rows: usize, k: usize, quant_bits: usize) -> usize {
    let group_bytes = if quant_bits == 8 { 68 } else { 36 };
    total_rows * (k / 64) * group_bytes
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
        arena: usize,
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
        arena: usize,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    RawCopy {
        src: u64,
        arena: usize,
        dst_off: usize,
        count_u32: u32,
    },
}

struct ArenaPlanner {
    sizes: Vec<usize>,
    jobs: Vec<PackJob>,
}

impl ArenaPlanner {
    fn new(num_arenas: usize) -> Self {
        Self {
            sizes: vec![0; num_arenas],
            jobs: Vec::with_capacity(512),
        }
    }

    fn reserve(&mut self, arena: usize, bytes: usize) -> usize {
        let off = align256(self.sizes[arena]);
        self.sizes[arena] = off + bytes;
        off
    }

    fn plan_raw(&mut self, arena: usize, entry: &TensorEntry) -> usize {
        assert_eq!(entry.byte_len % 4, 0, "expected 4-byte aligned raw tensor");
        let off = self.reserve(arena, entry.byte_len);
        self.jobs.push(PackJob::RawCopy {
            src: entry.gpu_addr,
            arena,
            dst_off: off,
            count_u32: (entry.byte_len / 4) as u32,
        });
        off
    }

    fn plan_q4(&mut self, arena: usize, raw: RawQ4) -> (usize, usize, u32, u32) {
        let bytes = packed_q4_bytes(raw.total_rows, raw.k as usize);
        let off = self.reserve(arena, bytes);
        self.jobs.push(PackJob::Q4 {
            w: raw.w,
            s: raw.s,
            b: raw.b,
            arena,
            dst_off: off,
            total_rows: raw.total_rows as u32,
            k: raw.k,
        });
        (arena, off, raw.m, raw.k)
    }

    fn plan_q4_gate_up(&mut self, arena: usize, gate: RawQ4, up: RawQ4) -> (usize, usize, u32, u32) {
        let bytes = packed_q4_bytes(gate.total_rows, gate.k as usize) * 2;
        let off = self.reserve(arena, bytes);
        self.jobs.push(PackJob::Q4GateUp {
            gw: gate.w,
            gs: gate.s,
            gb: gate.b,
            uw: up.w,
            us: up.s,
            ub: up.b,
            arena,
            dst_off: off,
            total_rows: gate.total_rows as u32,
            k: gate.k,
        });
        (arena, off, gate.m, gate.k)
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

impl DenseWeights {
    pub fn load(ctx: &mut Metal4Context, model_dir: &Path, cfg: &DenseConfig) -> Result<Self, String> {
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
        let mut tensor_locs: HashMap<String, TensorLoc> = HashMap::with_capacity(1024);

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

        let mut wn = cfg.weight_names.clone();
        if !tensor_locs.contains_key(wn.final_norm.as_str())
            && tensor_locs.contains_key(&format!("language_model.{}", wn.final_norm))
        {
            wn.embed_tokens = format!("language_model.{}", wn.embed_tokens);
            wn.lm_head = format!("language_model.{}", wn.lm_head);
            wn.final_norm = format!("language_model.{}", wn.final_norm);
            wn.layers_prefix = format!("language_model.{}", wn.layers_prefix);
        }
        let l0 = wn.layer_prefix(0);
        let q0_scales = format!("{l0}.{}.{}.scales", wn.attn_prefix, wn.q_proj);
        let embed_scales = format!("{}.scales", wn.embed_tokens);
        let sb_dtype = tensor_locs
            .get(&q0_scales)
            .or_else(|| tensor_locs.get(&embed_scales))
            .or_else(|| tensor_locs.get(wn.final_norm.as_str()))
            .ok_or_else(|| format!("Missing `{}` in dense checkpoint", wn.final_norm))?
            .dtype
            .clone();
        if sb_dtype != "BF16" && sb_dtype != "F16" {
            return Err(format!("Unsupported scale/norm dtype `{sb_dtype}` (expected BF16 or F16)"));
        }
        let is_f16 = sb_dtype == "F16";

        let has_qk_norm = tensor_locs.contains_key(&format!("{l0}.{}.{}", wn.attn_prefix, wn.q_norm))
            && tensor_locs.contains_key(&format!("{l0}.{}.{}", wn.attn_prefix, wn.k_norm));
        let has_qkv_bias = tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.q_proj))
            || tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.k_proj))
            || tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.v_proj));
        let has_attn_gate =
            tensor_locs.contains_key(&format!("{l0}.{}.{}.weight", wn.attn_prefix, wn.attn_gate_proj));
        let has_sandwich_norm = cfg.shader_spec.sandwich_norm
            || (tensor_locs.contains_key(&format!("{l0}.{}", wn.pre_feedforward_layernorm))
                && tensor_locs.contains_key(&format!("{l0}.{}", wn.post_feedforward_layernorm)));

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
                    h.join().map_err(|_| "Dense shard loader thread panicked".to_string())??;
                }
                Ok(())
            });
            load_err?;

            let mut tensor_map = HashMap::with_capacity(layout.len() * 2);
            for (name, loc, dst_off) in layout {
                let mut eff_dtype = loc.dtype.clone();
                // Mixed-precision MLX checkpoints (e.g. Muse Glimmer: F16 quant scales + BF16 norms):
                // convert 1D norm/bias tensors in-place in the shared staging buffer to match `sb_dtype`.
                if loc.shape.len() == 1 && eff_dtype != sb_dtype && (eff_dtype == "BF16" || eff_dtype == "F16") {
                    let count = loc.byte_len / 2;
                    let words = unsafe {
                        std::slice::from_raw_parts_mut(base_ptr.add(dst_off) as *mut u16, count)
                    };
                    if eff_dtype == "BF16" && sb_dtype == "F16" {
                        for w in words.iter_mut() {
                            let f = f32::from_bits((*w as u32) << 16);
                            *w = crate::gguf::f32_to_f16(f);
                        }
                    } else if eff_dtype == "F16" && sb_dtype == "BF16" {
                        for w in words.iter_mut() {
                            let f = crate::gguf::f16_to_f32(*w);
                            *w = crate::gguf::f32_to_bf16(f);
                        }
                    }
                    eff_dtype = sb_dtype.clone();
                }
                tensor_map.insert(
                    name.clone(),
                    TensorEntry {
                        gpu_addr: base_gpu + dst_off as u64,
                        dtype: eff_dtype,
                        shape: loc.shape.clone(),
                        byte_len: loc.byte_len,
                    },
                );
            }
            Ok((buf, tensor_map))
        };

        let execute_pack_arena = |ctx: &mut Metal4Context,
                                  planner: &ArenaPlanner,
                                  stage_buf: &Retained<ProtocolObject<dyn MTLBuffer>>|
         -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, u64, u64), String> {
            let alloc_sz = align256(planner.sizes[0]).max(256);
            let priv_buf = ctx.alloc_private(alloc_sz)?;
            let priv_addr = priv_buf.gpuAddress();

            let staging_rs = ctx.new_residency_set(4)?;
            staging_rs.add_buffer(stage_buf);
            let args_buf = ctx.alloc_shared_untracked((planner.jobs.len() * 16).max(256))?;
            staging_rs.add_buffer(&args_buf);
            staging_rs.commit();
            staging_rs.request_residency();
            ctx.commit_residency();

            {
                let args_ptr = args_buf.contents().as_ptr() as *mut u8;
                let cb = ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
                let enc = cb.computeCommandEncoder().ok_or("Dense pack encoder failed")?;

                for (idx, job) in planner.jobs.iter().enumerate() {
                    let arg_off = (idx * 16) as u64;
                    match *job {
                        PackJob::Q4 { w, s, b, dst_off, total_rows, k, .. } => {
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
                        PackJob::Q4GateUp { gw, gs, gb, uw, us, ub, dst_off, total_rows, k, .. } => {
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
                        PackJob::RawCopy { src, dst_off, count_u32, .. } => {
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
            staging_rs.end_residency();
            drop(args_buf);
            drop(staging_rs);
            Ok((priv_buf, priv_addr, alloc_sz as u64))
        };

        let h = cfg.hidden_size;
        let i_dim = cfg.intermediate_size;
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
            let mut planner = ArenaPlanner::new(1);
            let embed_ref = planner.plan_q4(0, find_q4(&tensor_map, &wn.embed_tokens, &sb_dtype, v, h)?);
            let final_norm_off = planner.plan_raw(0, require_tensor(&tensor_map, &wn.final_norm, &sb_dtype, &[h])?);
            let lm_head_w_key = format!("{}.weight", wn.lm_head);
            let lm_head_ref = if !cfg.tie_word_embeddings && tensor_map.contains_key(&lm_head_w_key) {
                planner.plan_q4(0, find_q4(&tensor_map, &wn.lm_head, &sb_dtype, v, h)?)
            } else {
                embed_ref
            };
            let (priv_buf, base_addr, sz) = execute_pack_arena(ctx, &planner, &stage_buf)?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stage_buf);
            let resolve_q4 = |(_, off, m, k): (usize, usize, u32, u32)| QWeight {
                packed: base_addr + off as u64,
                m,
                k,
            };
            (resolve_q4(embed_ref), base_addr + final_norm_off as u64, resolve_q4(lm_head_ref))
        };

        struct LayerPlan {
            in_ln: usize,
            post_ln: usize,
            pre_ffn_ln: Option<usize>,
            post_ffn_ln: Option<usize>,
            q: (usize, usize, u32, u32),
            k: (usize, usize, u32, u32),
            v: (usize, usize, u32, u32),
            attn_gate: Option<(usize, usize, u32, u32)>,
            q_bias: Option<usize>,
            k_bias: Option<usize>,
            v_bias: Option<usize>,
            q_norm: Option<usize>,
            k_norm: Option<usize>,
            o: (usize, usize, u32, u32),
            gu: (usize, usize, u32, u32),
            dn: (usize, usize, u32, u32),
        }

        // Pass 1..N: stream 4 layers at a time into private arenas (keeps peak load RAM low for 32B/70B!)
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for chunk_start in (0..cfg.num_layers).step_by(layers_per_arena) {
            let chunk_end = (chunk_start + layers_per_arena).min(cfg.num_layers);
            let prefixes: Vec<String> = (chunk_start..chunk_end)
                .map(|l| format!("{}.", wn.layer_prefix(l)))
                .collect();
            let batch_names: Vec<String> = tensor_locs
                .keys()
                .filter(|k| prefixes.iter().any(|pfx| k.starts_with(pfx)))
                .cloned()
                .collect();
            let (stage_buf, tensor_map) = stage_batch(ctx, &batch_names)?;

            let mut planner = ArenaPlanner::new(1);
            let mut layer_plans = Vec::with_capacity(chunk_end - chunk_start);
            let mlp_pfx = wn.dense_mlp_prefix();
            for l in chunk_start..chunk_end {
                let lp = wn.layer_prefix(l);
                let ap = format!("{lp}.{}", wn.attn_prefix);
                let mp = format!("{lp}.{mlp_pfx}");
                let in_ln = planner.plan_raw(0, require_tensor(&tensor_map, &format!("{lp}.{}", wn.input_layernorm), &sb_dtype, &[h])?);
                let post_ln = planner.plan_raw(0, require_tensor(&tensor_map, &format!("{lp}.{}", wn.post_attention_layernorm), &sb_dtype, &[h])?);
                let pre_ffn_ln = if has_sandwich_norm {
                    Some(planner.plan_raw(0, require_tensor(&tensor_map, &format!("{lp}.{}", wn.pre_feedforward_layernorm), &sb_dtype, &[h])?))
                } else {
                    None
                };
                let post_ffn_ln = if has_sandwich_norm {
                    Some(planner.plan_raw(0, require_tensor(&tensor_map, &format!("{lp}.{}", wn.post_feedforward_layernorm), &sb_dtype, &[h])?))
                } else {
                    None
                };
                let q = planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.{}", wn.q_proj), &sb_dtype, q_dim, h)?);
                let k = planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.{}", wn.k_proj), &sb_dtype, kv_dim, h)?);
                let vp = planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.{}", wn.v_proj), &sb_dtype, kv_dim, h)?);
                let attn_gate = if has_attn_gate {
                    Some(planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.{}", wn.attn_gate_proj), &sb_dtype, q_dim, h)?))
                } else {
                    None
                };
                let o = planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.{}", wn.o_proj), &sb_dtype, h, q_dim)?);

                let q_bias = tensor_map.get(&format!("{ap}.{}.bias", wn.q_proj)).map(|t| planner.plan_raw(0, t));
                let k_bias = tensor_map.get(&format!("{ap}.{}.bias", wn.k_proj)).map(|t| planner.plan_raw(0, t));
                let v_bias = tensor_map.get(&format!("{ap}.{}.bias", wn.v_proj)).map(|t| planner.plan_raw(0, t));
                let q_norm = if has_qk_norm {
                    Some(planner.plan_raw(0, require_tensor(&tensor_map, &format!("{ap}.{}", wn.q_norm), &sb_dtype, &[hd])?))
                } else {
                    None
                };
                let k_norm = if has_qk_norm {
                    Some(planner.plan_raw(0, require_tensor(&tensor_map, &format!("{ap}.{}", wn.k_norm), &sb_dtype, &[hd])?))
                } else {
                    None
                };

                let gu = planner.plan_q4_gate_up(
                    0,
                    find_q4(&tensor_map, &format!("{mp}.{}", wn.gate_proj), &sb_dtype, i_dim, h)?,
                    find_q4(&tensor_map, &format!("{mp}.{}", wn.up_proj), &sb_dtype, i_dim, h)?,
                );
                let dn = planner.plan_q4(0, find_q4(&tensor_map, &format!("{mp}.{}", wn.down_proj), &sb_dtype, h, i_dim)?);

                layer_plans.push(LayerPlan {
                    in_ln,
                    post_ln,
                    pre_ffn_ln,
                    post_ffn_ln,
                    q,
                    k,
                    v: vp,
                    attn_gate,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    o,
                    gu,
                    dn,
                });
            }

            let (priv_buf, base_addr, sz) = execute_pack_arena(ctx, &planner, &stage_buf)?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stage_buf);

            let resolve_addr = |off: usize| base_addr + off as u64;
            let resolve_opt = |opt: Option<usize>| opt.map(resolve_addr).unwrap_or(0);
            let resolve_q4 = |(_, off, m, k): (usize, usize, u32, u32)| QWeight {
                packed: base_addr + off as u64,
                m,
                k,
            };

            for p in layer_plans {
                layers.push(DenseLayerWeights {
                    input_layernorm: resolve_addr(p.in_ln),
                    post_attention_layernorm: resolve_addr(p.post_ln),
                    pre_feedforward_layernorm: resolve_opt(p.pre_ffn_ln),
                    post_feedforward_layernorm: resolve_opt(p.post_ffn_ln),
                    q_proj: resolve_q4(p.q),
                    k_proj: resolve_q4(p.k),
                    v_proj: resolve_q4(p.v),
                    attn_gate_proj: p.attn_gate.map(resolve_q4),
                    q_bias: resolve_opt(p.q_bias),
                    k_bias: resolve_opt(p.k_bias),
                    v_bias: resolve_opt(p.v_bias),
                    q_norm: resolve_opt(p.q_norm),
                    k_norm: resolve_opt(p.k_norm),
                    o_proj: resolve_q4(p.o),
                    gate_up: resolve_q4(p.gu),
                    down_proj: resolve_q4(p.dn),
                });
            }
        }

        Ok(Self {
            private_arenas,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            is_f16,
            has_qk_norm,
            has_qkv_bias,
            has_attn_gate,
            has_sandwich_norm,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Load a GGUF (`Q4_K_M`, `Q4_K_S`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q4_1`, `F16`, `BF16`, `F32`)
    /// checkpoint directly into sinter's packed Q4 BF16 `StorageModePrivate` GPU arenas.
    pub fn load_gguf(ctx: &mut Metal4Context, gguf_path: &Path, cfg: &DenseConfig) -> Result<Self, String> {
        use crate::gguf::{
            dequant_row_f32, f32_to_bf16, ggml_row_bytes, ggml_type_name,
            interleaved_rope_src_row, quantize_row_to_packed_q4_bf16,
            quantize_row_to_packed_q8_bf16, GgufFile,
        };

        let t0 = Instant::now();
        let gf = GgufFile::open(gguf_path)?;
        let file = File::open(gguf_path)
            .map_err(|e| format!("Failed opening GGUF {}: {e}", gguf_path.display()))?;

        let h = cfg.hidden_size;
        let i_dim = cfg.intermediate_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim;
        let v = cfg.vocab_size;
        let qbits = cfg.quant_bits;
        let group_bytes = if qbits == 8 { 68usize } else { 36usize };
        let unpermute_rope = gf.uses_interleaved_rope();
        let has_qk_norm = gf.tensors.contains_key("blk.0.attn_q_norm.weight");
        let has_qkv_bias = gf.tensors.contains_key("blk.0.attn_q.bias");

        let sample_type = gf
            .tensors
            .get("blk.0.attn_q.weight")
            .map(|t| ggml_type_name(t.ggml_type))
            .unwrap_or("GGUF");
        eprintln!(
            "[sinter] Loading GGUF v{} ({}, {}) from {} -> packed Metal 4 Q{} ...",
            gf.version,
            gf.arch(),
            sample_type,
            gguf_path.display(),
            qbits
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
            let enc = cb.computeCommandEncoder().ok_or("gguf copy encoder failed")?;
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
            staging_rs.end_residency();
            drop(args_buf);
            drop(staging_rs);
            Ok((priv_buf, priv_addr, alloc_sz as u64))
        };

        let write_1d_bf16 = |dst_slice: &mut [u8], name: &str, len: usize, unperm: bool| -> Result<(), String> {
            let vals = gf.read_1d_f32(&file, name, len)?;
            for i in 0..len {
                let src_i = if unperm {
                    interleaved_rope_src_row(i, hd)
                } else {
                    i
                };
                let bf = f32_to_bf16(vals[src_i]).to_le_bytes();
                dst_slice[i * 2] = bf[0];
                dst_slice[i * 2 + 1] = bf[1];
            }
            Ok(())
        };

        let write_2d_q4 = |dst_slice: &mut [u8], name: &str, m: usize, k: usize, unperm: bool| -> Result<(), String> {
            let (info, raw) = gf.read_tensor_bytes(&file, name)?;
            if info.dims.len() != 2 || info.dims[0] != k || info.dims[1] != m {
                return Err(format!(
                    "GGUF tensor `{name}` shape mismatch: expected [{k}, {m}], got {:?}",
                    info.dims
                ));
            }
            let raw_row_bytes = ggml_row_bytes(info.ggml_type, k)?;
            let dst_row_bytes = (k / 64) * group_bytes;
            let ggml_type = info.ggml_type;

            let rows_per_t = m.div_ceil(n_threads).max(1);
            std::thread::scope(|s| -> Result<(), String> {
                let mut handles = Vec::with_capacity(n_threads);
                let mut rem_dst = dst_slice;
                let mut r0 = 0usize;
                while r0 < m {
                    let r1 = (r0 + rows_per_t).min(m);
                    let count = r1 - r0;
                    let (chunk_dst, rest) = rem_dst.split_at_mut(count * dst_row_bytes);
                    rem_dst = rest;
                    let raw_ref = &raw;
                    handles.push(s.spawn(move || -> Result<(), String> {
                        let mut f32_row = vec![0.0f32; k];
                        for local_r in 0..count {
                            let dst_r = r0 + local_r;
                            let src_r = if unperm {
                                interleaved_rope_src_row(dst_r, hd)
                            } else {
                                dst_r
                            };
                            let src_bytes = &raw_ref[src_r * raw_row_bytes..(src_r + 1) * raw_row_bytes];
                            dequant_row_f32(ggml_type, src_bytes, &mut f32_row)?;
                            let out = &mut chunk_dst[local_r * dst_row_bytes..(local_r + 1) * dst_row_bytes];
                            if qbits == 8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, out);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, out);
                            }
                        }
                        Ok(())
                    }));
                    r0 = r1;
                }
                for h_res in handles {
                    h_res.join().map_err(|_| format!("GGUF pack thread panicked on `{name}`"))??;
                }
                Ok(())
            })
        };

        let write_gate_up_q4 = |dst_slice: &mut [u8], g_name: &str, u_name: &str, m: usize, k: usize| -> Result<(), String> {
            let (g_info, g_raw) = gf.read_tensor_bytes(&file, g_name)?;
            let (u_info, u_raw) = gf.read_tensor_bytes(&file, u_name)?;
            if g_info.dims != [k, m] || u_info.dims != [k, m] {
                return Err(format!(
                    "GGUF gate/up shape mismatch: expected [{k}, {m}], got {:?} / {:?}",
                    g_info.dims, u_info.dims
                ));
            }
            let g_rb = ggml_row_bytes(g_info.ggml_type, k)?;
            let u_rb = ggml_row_bytes(u_info.ggml_type, k)?;
            let half_dst_rb = (k / 64) * group_bytes;
            let full_dst_rb = half_dst_rb * 2;
            let g_type = g_info.ggml_type;
            let u_type = u_info.ggml_type;

            let rows_per_t = m.div_ceil(n_threads).max(1);
            std::thread::scope(|s| -> Result<(), String> {
                let mut handles = Vec::with_capacity(n_threads);
                let mut rem_dst = dst_slice;
                let mut r0 = 0usize;
                while r0 < m {
                    let r1 = (r0 + rows_per_t).min(m);
                    let count = r1 - r0;
                    let (chunk_dst, rest) = rem_dst.split_at_mut(count * full_dst_rb);
                    rem_dst = rest;
                    let g_ref = &g_raw;
                    let u_ref = &u_raw;
                    handles.push(s.spawn(move || -> Result<(), String> {
                        let mut f32_row = vec![0.0f32; k];
                        for local_r in 0..count {
                            let r = r0 + local_r;
                            let row_out = &mut chunk_dst[local_r * full_dst_rb..(local_r + 1) * full_dst_rb];
                            dequant_row_f32(g_type, &g_ref[r * g_rb..(r + 1) * g_rb], &mut f32_row)?;
                            if qbits == 8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, &mut row_out[..half_dst_rb]);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, &mut row_out[..half_dst_rb]);
                            }
                            dequant_row_f32(u_type, &u_ref[r * u_rb..(r + 1) * u_rb], &mut f32_row)?;
                            if qbits == 8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, &mut row_out[half_dst_rb..]);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, &mut row_out[half_dst_rb..]);
                            }
                        }
                        Ok(())
                    }));
                    r0 = r1;
                }
                for h_res in handles {
                    h_res.join().map_err(|_| format!("GGUF pack thread panicked on `{g_name}`"))??;
                }
                Ok(())
            })
        };

        let layers_per_arena = 4usize;
        let mut private_arenas = Vec::with_capacity(1 + cfg.num_layers.div_ceil(layers_per_arena));
        let mut total_weight_bytes = 0u64;

        // Pass 0: token_embd.weight, output_norm.weight, optional output.weight
        let (embed_tokens, final_norm, lm_head) = {
            let mut cur = 0usize;
            let mut reserve = |bytes: usize| -> usize {
                let off = align256(cur);
                cur = off + bytes;
                off
            };
            let embed_bytes = packed_q_bytes(v, h, qbits);
            let embed_off = reserve(embed_bytes);
            let fn_bytes = h * 2;
            let fn_off = reserve(fn_bytes);
            let has_output = !cfg.tie_word_embeddings && gf.tensors.contains_key("output.weight");
            let lm_off = if has_output { reserve(embed_bytes) } else { embed_off };
            let total_sz = align256(cur);

            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let stage_bytes = unsafe {
                std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz)
            };
            write_2d_q4(&mut stage_bytes[embed_off..embed_off + embed_bytes], "token_embd.weight", v, h, false)?;
            write_1d_bf16(&mut stage_bytes[fn_off..fn_off + fn_bytes], "output_norm.weight", h, false)?;
            if has_output {
                write_2d_q4(&mut stage_bytes[lm_off..lm_off + embed_bytes], "output.weight", v, h, false)?;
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

        // Pass 1..N: 4 layers per private arena
        struct GgufLayerOffsets {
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
            gu: usize,
            dn: usize,
        }

        let q_bytes = packed_q_bytes(q_dim, h, qbits);
        let kv_bytes = packed_q_bytes(kv_dim, h, qbits);
        let o_bytes = packed_q_bytes(h, q_dim, qbits);
        let gu_bytes = packed_q_bytes(i_dim, h, qbits) * 2;
        let dn_bytes = packed_q_bytes(h, i_dim, qbits);
        let h_bf16 = h * 2;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for chunk_start in (0..cfg.num_layers).step_by(layers_per_arena) {
            objc2::rc::autoreleasepool(|_| -> Result<(), String> {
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
                let q_norm = has_qk_norm.then(|| reserve(hd * 2));
                let k_norm = has_qk_norm.then(|| reserve(hd * 2));
                let gu = reserve(gu_bytes);
                let dn = reserve(dn_bytes);
                offs.push(GgufLayerOffsets {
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
                    gu,
                    dn,
                });
            }

            let total_sz = align256(cur);
            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let sb = unsafe {
                std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz)
            };
            for (idx, l) in (chunk_start..chunk_end).enumerate() {
                let o = &offs[idx];
                write_1d_bf16(&mut sb[o.in_ln..o.in_ln + h_bf16], &format!("blk.{l}.attn_norm.weight"), h, false)?;
                write_1d_bf16(&mut sb[o.post_ln..o.post_ln + h_bf16], &format!("blk.{l}.ffn_norm.weight"), h, false)?;
                write_2d_q4(&mut sb[o.q..o.q + q_bytes], &format!("blk.{l}.attn_q.weight"), q_dim, h, unpermute_rope)?;
                write_2d_q4(&mut sb[o.k..o.k + kv_bytes], &format!("blk.{l}.attn_k.weight"), kv_dim, h, unpermute_rope)?;
                write_2d_q4(&mut sb[o.v..o.v + kv_bytes], &format!("blk.{l}.attn_v.weight"), kv_dim, h, false)?;
                write_2d_q4(&mut sb[o.o..o.o + o_bytes], &format!("blk.{l}.attn_output.weight"), h, q_dim, false)?;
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
                    write_1d_bf16(&mut sb[off..off + hd * 2], &format!("blk.{l}.attn_q_norm.weight"), hd, false)?;
                }
                if let Some(off) = o.k_norm {
                    write_1d_bf16(&mut sb[off..off + hd * 2], &format!("blk.{l}.attn_k_norm.weight"), hd, false)?;
                }
                write_gate_up_q4(
                    &mut sb[o.gu..o.gu + gu_bytes],
                    &format!("blk.{l}.ffn_gate.weight"),
                    &format!("blk.{l}.ffn_up.weight"),
                    i_dim,
                    h,
                )?;
                write_2d_q4(&mut sb[o.dn..o.dn + dn_bytes], &format!("blk.{l}.ffn_down.weight"), h, i_dim, false)?;
            }

            let (priv_buf, base_addr, sz) = copy_stage_to_private(ctx, &stage_buf, total_sz)?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stage_buf);

            for o in offs {
                layers.push(DenseLayerWeights {
                    input_layernorm: base_addr + o.in_ln as u64,
                    post_attention_layernorm: base_addr + o.post_ln as u64,
                    pre_feedforward_layernorm: 0,
                    post_feedforward_layernorm: 0,
                    q_proj: QWeight { packed: base_addr + o.q as u64, m: q_dim as u32, k: h as u32 },
                    k_proj: QWeight { packed: base_addr + o.k as u64, m: kv_dim as u32, k: h as u32 },
                    v_proj: QWeight { packed: base_addr + o.v as u64, m: kv_dim as u32, k: h as u32 },
                    attn_gate_proj: None,
                    q_bias: o.q_bias.map(|off| base_addr + off as u64).unwrap_or(0),
                    k_bias: o.k_bias.map(|off| base_addr + off as u64).unwrap_or(0),
                    v_bias: o.v_bias.map(|off| base_addr + off as u64).unwrap_or(0),
                    q_norm: o.q_norm.map(|off| base_addr + off as u64).unwrap_or(0),
                    k_norm: o.k_norm.map(|off| base_addr + off as u64).unwrap_or(0),
                    o_proj: QWeight { packed: base_addr + o.o as u64, m: h as u32, k: q_dim as u32 },
                    gate_up: QWeight { packed: base_addr + o.gu as u64, m: i_dim as u32, k: h as u32 },
                    down_proj: QWeight { packed: base_addr + o.dn as u64, m: h as u32, k: i_dim as u32 },
                });
            }
            Ok(())
            })?;
        }

        Ok(Self {
            private_arenas,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            is_f16: false,
            has_qk_norm,
            has_qkv_bias,
            has_attn_gate: false,
            has_sandwich_norm: false,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Load an unquantized BF16/F16/F32 safetensors Dense checkpoint (such as the Qwen3 text
    /// decoder inside `Qwen/Qwen3-ASR-0.6B` / `1.7B` under `thinker.model.*`) and pack every 2D
    /// linear matrix on the fly into Sinter's native 4-bit BF16-scale format (`group_size=64`),
    /// optionally fusing a PEFT/MLX LoRA adapter in FP32 prior to quantization.
    ///
    /// If the checkpoint already contains MLX 4-bit `.scales`/`.biases` tensors (and no LoRA
    /// fusion is requested), delegates to `DenseWeights::load`.
    pub fn load_bf16_q4_with_lora(
        ctx: &mut Metal4Context,
        model_dir: &Path,
        cfg: &DenseConfig,
        lora: Option<&crate::lora::LoraAdapter>,
    ) -> Result<Self, String> {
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

        struct SfLoc {
            shard_idx: usize,
            file_offset: u64,
            byte_len: usize,
            dtype: String,
            shape: Vec<usize>,
        }

        let mut shard_paths: Vec<std::path::PathBuf> = Vec::with_capacity(shard_files.len());
        let mut tensor_locs: HashMap<String, SfLoc> = HashMap::with_capacity(1024);

        for fname in &shard_files {
            let shard_idx = shard_paths.len();
            let path = model_dir.join(fname);
            let (data_start, metas, _) = crate::lora::parse_safetensors_header(&path)?;
            for (name, m) in metas {
                tensor_locs.insert(
                    name,
                    SfLoc {
                        shard_idx,
                        file_offset: (data_start + m.start) as u64,
                        byte_len: m.end - m.start,
                        dtype: m.dtype,
                        shape: m.shape,
                    },
                );
            }
            shard_paths.push(path);
        }

        let wn = &cfg.weight_names;
        let l0 = wn.layer_prefix(0);
        let q0_scales = format!("{l0}.{}.{}.scales", wn.attn_prefix, wn.q_proj);
        if tensor_locs.contains_key(&q0_scales) && lora.is_none() {
            return Self::load(ctx, model_dir, cfg);
        }

        let has_qk_norm = tensor_locs.contains_key(&format!("{l0}.{}.{}", wn.attn_prefix, wn.q_norm))
            && tensor_locs.contains_key(&format!("{l0}.{}.{}", wn.attn_prefix, wn.k_norm));
        let has_qkv_bias = tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.q_proj))
            || tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.k_proj))
            || tensor_locs.contains_key(&format!("{l0}.{}.{}.bias", wn.attn_prefix, wn.v_proj));

        let pack_lib = ctx.compile_library(PACK_SHADER)?;
        let p_copy_u32 = ctx.make_pipeline(&pack_lib, "copy_raw_u32", false, None)?;

        let copy_stage_to_private = |ctx: &mut Metal4Context,
                                     stage_buf: &Retained<ProtocolObject<dyn MTLBuffer>>,
                                     total_sz: usize|
         -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, u64, u64), String> {
            let alloc_sz = align256(total_sz).max(256);
            let priv_buf = ctx.alloc_private(alloc_sz)?;
            let priv_addr = priv_buf.gpuAddress();

            let staging_rs = ctx.new_residency_set(4)?;
            staging_rs.add_buffer(stage_buf);
            let args_buf = ctx.alloc_shared_untracked(64)?;
            staging_rs.add_buffer(&args_buf);
            staging_rs.commit();
            staging_rs.request_residency();
            ctx.commit_residency();

            {
                let count_u32 = (alloc_sz / 4) as u32;
                unsafe {
                    *(args_buf.contents().as_ptr() as *mut u32) = count_u32;
                }
                let cb = ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
                let enc = cb.computeCommandEncoder().ok_or("Dense BF16->Q4 copy encoder failed")?;
                enc.setComputePipelineState(&p_copy_u32);
                ctx.bind_addr(stage_buf.gpuAddress(), 0);
                ctx.bind_addr(priv_addr, 1);
                ctx.bind_addr(args_buf.gpuAddress(), 2);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size((count_u32 as usize).div_ceil(256), 1, 1),
                    mtl_size(256, 1, 1),
                );
                enc.endEncoding();
                ctx.submit_and_wait4(&cb)?;
            }

            staging_rs.remove_all();
            staging_rs.commit();
            staging_rs.end_residency();
            drop(args_buf);
            drop(staging_rs);
            Ok((priv_buf, priv_addr, alloc_sz as u64))
        };

        let read_raw_tensor = |name: &str| -> Result<(Vec<u8>, String, Vec<usize>), String> {
            let loc = tensor_locs
                .get(name)
                .ok_or_else(|| format!("Missing tensor `{name}` in checkpoint"))?;
            let file = File::open(&shard_paths[loc.shard_idx])
                .map_err(|e| format!("Failed opening {}: {e}", shard_paths[loc.shard_idx].display()))?;
            let mut raw = vec![0u8; loc.byte_len];
            file.read_exact_at(&mut raw, loc.file_offset)
                .map_err(|e| format!("Failed reading tensor `{name}`: {e}"))?;
            Ok((raw, loc.dtype.clone(), loc.shape.clone()))
        };

        let decode_elem_f32 = |raw: &[u8], dtype: &str, idx: usize| -> f32 {
            match dtype {
                "BF16" => {
                    let b = u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
                    f32::from_bits((b as u32) << 16)
                }
                "F16" => {
                    let b = u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
                    crate::gguf::f16_to_f32(b)
                }
                "F32" => f32::from_le_bytes([
                    raw[idx * 4],
                    raw[idx * 4 + 1],
                    raw[idx * 4 + 2],
                    raw[idx * 4 + 3],
                ]),
                _ => 0.0,
            }
        };

        let write_1d_bf16 = |dst: &mut [u8], name: &str, len: usize| -> Result<(), String> {
            let (raw, dtype, shape) = read_raw_tensor(name)?;
            if shape != [len] {
                return Err(format!("Tensor `{name}` shape mismatch: expected [{len}], got {shape:?}"));
            }
            if dtype == "BF16" {
                dst[..len * 2].copy_from_slice(&raw[..len * 2]);
            } else {
                for i in 0..len {
                    let v = decode_elem_f32(&raw, &dtype, i);
                    let bf = crate::gguf::f32_to_bf16(v).to_le_bytes();
                    dst[i * 2] = bf[0];
                    dst[i * 2 + 1] = bf[1];
                }
            }
            Ok(())
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 16))
            .unwrap_or(8);

        let write_2d_q4 = |dst_slice: &mut [u8],
                           name: &str,
                           lora_prefix: &str,
                           m: usize,
                           k: usize|
         -> Result<bool, String> {
            let loc = tensor_locs
                .get(name)
                .ok_or_else(|| format!("Missing tensor `{name}` in checkpoint"))?;
            if loc.shape != [m, k] {
                return Err(format!(
                    "Tensor `{name}` shape mismatch: expected [{m}, {k}], got {:?}",
                    loc.shape
                ));
            }
            if k % 64 != 0 {
                return Err(format!("Tensor `{name}` K={k} not divisible by 64"));
            }
            let dtype = loc.dtype.as_str();
            let dst_row_bytes = (k / 64) * 36;
            let elem_bytes = if dtype == "F32" { 4 } else { 2 };
            let src_row_bytes = k * elem_bytes;
            let lora_hit = std::sync::atomic::AtomicBool::new(false);
            let file = File::open(&shard_paths[loc.shard_idx])
                .map_err(|e| format!("Failed opening {}: {e}", shard_paths[loc.shard_idx].display()))?;

            // Stream large 2D matrices (e.g. 622 MB BF16 embed_tokens) in bounded row stripes (~16 MB)
            // so load-time host heap stays tiny and never inflates `ri_phys_footprint`.
            let stripe_rows = ((16 * 1024 * 1024) / src_row_bytes.max(1)).clamp(64, m.max(1));
            let mut stripe_buf = vec![0u8; stripe_rows * src_row_bytes];
            let mut base_r = 0usize;
            while base_r < m {
                let s_cnt = (m - base_r).min(stripe_rows);
                let s_bytes = s_cnt * src_row_bytes;
                file.read_exact_at(
                    &mut stripe_buf[..s_bytes],
                    loc.file_offset + (base_r * src_row_bytes) as u64,
                )
                .map_err(|e| format!("Failed reading stripe of `{name}`: {e}"))?;
                let stripe_dst = &mut dst_slice[base_r * dst_row_bytes..(base_r + s_cnt) * dst_row_bytes];
                let rows_per_t = s_cnt.div_ceil(n_threads).max(1);
                std::thread::scope(|s| -> Result<(), String> {
                    let mut handles = Vec::with_capacity(n_threads);
                    let mut rem_dst = stripe_dst;
                    let mut lr0 = 0usize;
                    while lr0 < s_cnt {
                        let lr1 = (lr0 + rows_per_t).min(s_cnt);
                        let count = lr1 - lr0;
                        let (chunk_dst, rest) = rem_dst.split_at_mut(count * dst_row_bytes);
                        rem_dst = rest;
                        let raw_ref = &stripe_buf[..s_bytes];
                        let hit_ref = &lora_hit;
                        handles.push(s.spawn(move || {
                            let mut f32_row = vec![0.0f32; k];
                            for local_r in 0..count {
                                let sr = lr0 + local_r;
                                let r = base_r + sr;
                                let src = &raw_ref[sr * src_row_bytes..(sr + 1) * src_row_bytes];
                                for j in 0..k {
                                    f32_row[j] = decode_elem_f32(src, dtype, j);
                                }
                                if let Some(ad) = lora
                                    && ad.add_row_delta_f32(lora_prefix, r, k, &mut f32_row)
                                {
                                    hit_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                let out = &mut chunk_dst[local_r * dst_row_bytes..(local_r + 1) * dst_row_bytes];
                                crate::gguf::quantize_row_to_packed_q4_bf16(&f32_row, out);
                            }
                        }));
                        lr0 = lr1;
                    }
                    for h_res in handles {
                        h_res.join().map_err(|_| format!("BF16->Q4 pack thread panicked on `{name}`"))?;
                    }
                    Ok(())
                })?;
                base_r += s_cnt;
            }
            Ok(lora_hit.load(std::sync::atomic::Ordering::Relaxed))
        };

        let write_gate_up_q4 = |dst_slice: &mut [u8],
                                g_name: &str,
                                g_lora_pfx: &str,
                                u_name: &str,
                                u_lora_pfx: &str,
                                m: usize,
                                k: usize|
         -> Result<usize, String> {
            let (g_raw, g_dtype, g_shape) = read_raw_tensor(g_name)?;
            let (u_raw, u_dtype, u_shape) = read_raw_tensor(u_name)?;
            if g_shape != [m, k] || u_shape != [m, k] {
                return Err(format!(
                    "gate/up shape mismatch for `{g_name}`/`{u_name}`: expected [{m}, {k}], got {g_shape:?} / {u_shape:?}"
                ));
            }
            let half_dst_rb = (k / 64) * 36;
            let full_dst_rb = half_dst_rb * 2;
            let g_src_rb = k * if g_dtype == "F32" { 4 } else { 2 };
            let u_src_rb = k * if u_dtype == "F32" { 4 } else { 2 };
            let g_hit = std::sync::atomic::AtomicBool::new(false);
            let u_hit = std::sync::atomic::AtomicBool::new(false);

            let rows_per_t = m.div_ceil(n_threads).max(1);
            std::thread::scope(|s| -> Result<(), String> {
                let mut handles = Vec::with_capacity(n_threads);
                let mut rem_dst = dst_slice;
                let mut r0 = 0usize;
                while r0 < m {
                    let r1 = (r0 + rows_per_t).min(m);
                    let count = r1 - r0;
                    let (chunk_dst, rest) = rem_dst.split_at_mut(count * full_dst_rb);
                    rem_dst = rest;
                    let g_ref = &g_raw;
                    let u_ref = &u_raw;
                    let gd_ref = g_dtype.as_str();
                    let ud_ref = u_dtype.as_str();
                    let gh_ref = &g_hit;
                    let uh_ref = &u_hit;
                    handles.push(s.spawn(move || {
                        let mut f32_row = vec![0.0f32; k];
                        for local_r in 0..count {
                            let r = r0 + local_r;
                            let row_out = &mut chunk_dst[local_r * full_dst_rb..(local_r + 1) * full_dst_rb];
                            let g_src = &g_ref[r * g_src_rb..(r + 1) * g_src_rb];
                            for j in 0..k {
                                f32_row[j] = decode_elem_f32(g_src, gd_ref, j);
                            }
                            if let Some(ad) = lora {
                                if ad.add_row_delta_f32(g_lora_pfx, r, k, &mut f32_row) {
                                    gh_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            crate::gguf::quantize_row_to_packed_q4_bf16(&f32_row, &mut row_out[..half_dst_rb]);

                            let u_src = &u_ref[r * u_src_rb..(r + 1) * u_src_rb];
                            for j in 0..k {
                                f32_row[j] = decode_elem_f32(u_src, ud_ref, j);
                            }
                            if let Some(ad) = lora {
                                if ad.add_row_delta_f32(u_lora_pfx, r, k, &mut f32_row) {
                                    uh_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            crate::gguf::quantize_row_to_packed_q4_bf16(&f32_row, &mut row_out[half_dst_rb..]);
                        }
                    }));
                    r0 = r1;
                }
                for h_res in handles {
                    h_res.join().map_err(|_| format!("BF16->Q4 gate/up pack thread panicked on `{g_name}`"))?;
                }
                Ok(())
            })?;
            Ok(usize::from(g_hit.load(std::sync::atomic::Ordering::Relaxed))
                + usize::from(u_hit.load(std::sync::atomic::Ordering::Relaxed)))
        };

        let h = cfg.hidden_size;
        let i_dim = cfg.intermediate_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim;
        let v = cfg.vocab_size;

        let packed_q4_bytes = |m: usize, k: usize| -> usize { m * (k / 64) * 36 };

        let layers_per_arena = 4usize;
        let mut private_arenas = Vec::with_capacity(1 + cfg.num_layers.div_ceil(layers_per_arena));
        let mut total_weight_bytes = 0u64;
        let mut fused_lora_modules = 0usize;

        // Pass 0: embed_tokens, final_norm, optional untied lm_head
        // Wrap staging buffers in an inner autoreleasepool so transient upload memory
        // is reclaimed immediately instead of inflating `ri_phys_footprint`.
        let (embed_tokens, final_norm, lm_head) = objc2::rc::autoreleasepool(|_| -> Result<_, String> {
            let mut cur = 0usize;
            let mut reserve = |bytes: usize| -> usize {
                let off = align256(cur);
                cur = off + bytes;
                off
            };
            let embed_bytes = packed_q4_bytes(v, h);
            let embed_off = reserve(embed_bytes);
            let fn_bytes = h * 2;
            let fn_off = reserve(fn_bytes);
            let lm_key = format!("{}.weight", wn.lm_head);
            let has_lm = !cfg.tie_word_embeddings && tensor_locs.contains_key(&lm_key);
            let lm_off = if has_lm { reserve(embed_bytes) } else { embed_off };
            let total_sz = align256(cur);

            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let sb = unsafe {
                std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz)
            };
            let emb_key = format!("{}.weight", wn.embed_tokens);
            if write_2d_q4(&mut sb[embed_off..embed_off + embed_bytes], &emb_key, &wn.embed_tokens, v, h)? {
                fused_lora_modules += 1;
            }
            write_1d_bf16(&mut sb[fn_off..fn_off + fn_bytes], &wn.final_norm, h)?;
            if has_lm && write_2d_q4(&mut sb[lm_off..lm_off + embed_bytes], &lm_key, &wn.lm_head, v, h)? {
                fused_lora_modules += 1;
            }

            let (priv_buf, base_addr, sz) = copy_stage_to_private(ctx, &stage_buf, total_sz)?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stage_buf);

            Ok((
                QWeight { packed: base_addr + embed_off as u64, m: v as u32, k: h as u32 },
                base_addr + fn_off as u64,
                QWeight { packed: base_addr + lm_off as u64, m: v as u32, k: h as u32 },
            ))
        })?;

        struct SfLayerOffsets {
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
            gu: usize,
            dn: usize,
        }

        let q_bytes = packed_q4_bytes(q_dim, h);
        let kv_bytes = packed_q4_bytes(kv_dim, h);
        let o_bytes = packed_q4_bytes(h, q_dim);
        let gu_bytes = packed_q4_bytes(i_dim, h) * 2;
        let dn_bytes = packed_q4_bytes(h, i_dim);

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for chunk_start in (0..cfg.num_layers).step_by(layers_per_arena) {
            objc2::rc::autoreleasepool(|_| -> Result<(), String> {
            let chunk_end = (chunk_start + layers_per_arena).min(cfg.num_layers);
            let mut cur = 0usize;
            let mut reserve = |bytes: usize| -> usize {
                let off = align256(cur);
                cur = off + bytes;
                off
            };
            let mut offs = Vec::with_capacity(chunk_end - chunk_start);
            for l in chunk_start..chunk_end {
                let lp = wn.layer_prefix(l);
                let in_ln = reserve(h * 2);
                let post_ln = reserve(h * 2);
                let q = reserve(q_bytes);
                let k = reserve(kv_bytes);
                let v_off = reserve(kv_bytes);
                let q_bias = if tensor_locs.contains_key(&format!("{lp}.{}.{}.bias", wn.attn_prefix, wn.q_proj)) {
                    Some(reserve(q_dim * 2))
                } else {
                    None
                };
                let k_bias = if tensor_locs.contains_key(&format!("{lp}.{}.{}.bias", wn.attn_prefix, wn.k_proj)) {
                    Some(reserve(kv_dim * 2))
                } else {
                    None
                };
                let v_bias = if tensor_locs.contains_key(&format!("{lp}.{}.{}.bias", wn.attn_prefix, wn.v_proj)) {
                    Some(reserve(kv_dim * 2))
                } else {
                    None
                };
                let q_norm = if has_qk_norm { Some(reserve(hd * 2)) } else { None };
                let k_norm = if has_qk_norm { Some(reserve(hd * 2)) } else { None };
                let o = reserve(o_bytes);
                let gu = reserve(gu_bytes);
                let dn = reserve(dn_bytes);
                offs.push(SfLayerOffsets {
                    in_ln,
                    post_ln,
                    q,
                    k,
                    v: v_off,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    o,
                    gu,
                    dn,
                });
            }
            let total_sz = align256(cur);
            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let sb = unsafe {
                std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz)
            };

            for (idx, l) in (chunk_start..chunk_end).enumerate() {
                let o = &offs[idx];
                let lp = wn.layer_prefix(l);
                write_1d_bf16(&mut sb[o.in_ln..o.in_ln + h * 2], &format!("{lp}.{}", wn.input_layernorm), h)?;
                write_1d_bf16(&mut sb[o.post_ln..o.post_ln + h * 2], &format!("{lp}.{}", wn.post_attention_layernorm), h)?;
                let qp = format!("{lp}.{}.{}", wn.attn_prefix, wn.q_proj);
                let kp = format!("{lp}.{}.{}", wn.attn_prefix, wn.k_proj);
                let vp = format!("{lp}.{}.{}", wn.attn_prefix, wn.v_proj);
                let op = format!("{lp}.{}.{}", wn.attn_prefix, wn.o_proj);
                let mlp_pfx = wn.mlp_prefix.as_deref().unwrap_or("mlp");
                let gp = if mlp_pfx.is_empty() {
                    format!("{lp}.{}", wn.gate_proj)
                } else {
                    format!("{lp}.{mlp_pfx}.{}", wn.gate_proj)
                };
                let up = if mlp_pfx.is_empty() {
                    format!("{lp}.{}", wn.up_proj)
                } else {
                    format!("{lp}.{mlp_pfx}.{}", wn.up_proj)
                };
                let dp = if mlp_pfx.is_empty() {
                    format!("{lp}.{}", wn.down_proj)
                } else {
                    format!("{lp}.{mlp_pfx}.{}", wn.down_proj)
                };

                if write_2d_q4(&mut sb[o.q..o.q + q_bytes], &format!("{qp}.weight"), &qp, q_dim, h)? {
                    fused_lora_modules += 1;
                }
                if write_2d_q4(&mut sb[o.k..o.k + kv_bytes], &format!("{kp}.weight"), &kp, kv_dim, h)? {
                    fused_lora_modules += 1;
                }
                if write_2d_q4(&mut sb[o.v..o.v + kv_bytes], &format!("{vp}.weight"), &vp, kv_dim, h)? {
                    fused_lora_modules += 1;
                }
                if let Some(off) = o.q_bias {
                    write_1d_bf16(&mut sb[off..off + q_dim * 2], &format!("{qp}.bias"), q_dim)?;
                }
                if let Some(off) = o.k_bias {
                    write_1d_bf16(&mut sb[off..off + kv_dim * 2], &format!("{kp}.bias"), kv_dim)?;
                }
                if let Some(off) = o.v_bias {
                    write_1d_bf16(&mut sb[off..off + kv_dim * 2], &format!("{vp}.bias"), kv_dim)?;
                }
                if let Some(off) = o.q_norm {
                    write_1d_bf16(&mut sb[off..off + hd * 2], &format!("{lp}.{}.{}", wn.attn_prefix, wn.q_norm), hd)?;
                }
                if let Some(off) = o.k_norm {
                    write_1d_bf16(&mut sb[off..off + hd * 2], &format!("{lp}.{}.{}", wn.attn_prefix, wn.k_norm), hd)?;
                }
                if write_2d_q4(&mut sb[o.o..o.o + o_bytes], &format!("{op}.weight"), &op, h, q_dim)? {
                    fused_lora_modules += 1;
                }
                fused_lora_modules += write_gate_up_q4(
                    &mut sb[o.gu..o.gu + gu_bytes],
                    &format!("{gp}.weight"),
                    &gp,
                    &format!("{up}.weight"),
                    &up,
                    i_dim,
                    h,
                )?;
                if write_2d_q4(&mut sb[o.dn..o.dn + dn_bytes], &format!("{dp}.weight"), &dp, h, i_dim)? {
                    fused_lora_modules += 1;
                }
            }

            let (priv_buf, base_addr, sz) = copy_stage_to_private(ctx, &stage_buf, total_sz)?;
            total_weight_bytes += sz;
            private_arenas.push(priv_buf);
            drop(stage_buf);

            for o in offs {
                layers.push(DenseLayerWeights {
                    input_layernorm: base_addr + o.in_ln as u64,
                    post_attention_layernorm: base_addr + o.post_ln as u64,
                    pre_feedforward_layernorm: 0,
                    post_feedforward_layernorm: 0,
                    q_proj: QWeight { packed: base_addr + o.q as u64, m: q_dim as u32, k: h as u32 },
                    k_proj: QWeight { packed: base_addr + o.k as u64, m: kv_dim as u32, k: h as u32 },
                    v_proj: QWeight { packed: base_addr + o.v as u64, m: kv_dim as u32, k: h as u32 },
                    attn_gate_proj: None,
                    q_bias: o.q_bias.map(|off| base_addr + off as u64).unwrap_or(0),
                    k_bias: o.k_bias.map(|off| base_addr + off as u64).unwrap_or(0),
                    v_bias: o.v_bias.map(|off| base_addr + off as u64).unwrap_or(0),
                    q_norm: o.q_norm.map(|off| base_addr + off as u64).unwrap_or(0),
                    k_norm: o.k_norm.map(|off| base_addr + off as u64).unwrap_or(0),
                    o_proj: QWeight { packed: base_addr + o.o as u64, m: h as u32, k: q_dim as u32 },
                    gate_up: QWeight { packed: base_addr + o.gu as u64, m: i_dim as u32, k: h as u32 },
                    down_proj: QWeight { packed: base_addr + o.dn as u64, m: h as u32, k: i_dim as u32 },
                });
            }
            Ok(())
            })?;
        }

        if lora.is_some() {
            eprintln!(
                "[sinter/qwen3-asr] Fused {fused_lora_modules} decoder LoRA modules in FP32 prior to Q4 packing"
            );
        }

        Ok(Self {
            private_arenas,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            is_f16: false,
            has_qk_norm,
            has_qkv_bias,
            has_attn_gate: false,
            has_sandwich_norm: false,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }
}

struct DenseKvCache {
    k_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
    v_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
}

pub struct DenseEngine {
    pub ctx: Metal4Context,
    pub cfg: DenseConfig,
    pub weights: DenseWeights,
    pub vision: Option<crate::vision::VisionEncoder>,
    pub dflash2: Option<crate::dflash2::Dflash2State>,
    pub max_seq: usize,
    pub pos: u32,

    p_persistent: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_argmax_b1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_final_n: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_b1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_part: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_final: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_embed_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_scatter_vis: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rmsnorm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_post_norm_res_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_matmul: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_gemm_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_gemm_b16_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gate_up_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gate_up_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gate_up_b16_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_prescale_inter: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_attn_prep_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gqa_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_attn_prep_multi_slot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gqa_multi_slot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_persistent_multi_slot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_subset_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_attn_prep_tree: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gqa_tree: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_copy_tap_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_compact_kv_layer: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    b_df_taps: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    b_tap_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_compact_slots: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_compact_args: Retained<ProtocolObject<dyn MTLBuffer>>,

    kv_caches: Vec<DenseKvCache>,
    extra_kv_slots: Vec<Option<Vec<DenseKvCache>>>,
    extra_slot_pos: [u32; DENSE_MAX_BATCH_SLOTS],

    // Persistent B=1 scratch (kept alive for GPU residency pointers in DenseScratchDesc)
    #[allow(dead_code)]
    hidden: Retained<ProtocolObject<dyn MTLBuffer>>,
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
    attn_gate_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    residual_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    attn_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    final_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    final_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_part_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_part_idx: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_id: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    burst_tokens: Retained<ProtocolObject<dyn MTLBuffer>>,
    burst_count: Retained<ProtocolObject<dyn MTLBuffer>>,
    burst_next_tok: Retained<ProtocolObject<dyn MTLBuffer>>,
    grid_bar: Retained<ProtocolObject<dyn MTLBuffer>>,
    persist_layers: Retained<ProtocolObject<dyn MTLBuffer>>,
    persist_scratch: Retained<ProtocolObject<dyn MTLBuffer>>,
    run_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    lm_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    lm_final_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    dummy_bias: Retained<ProtocolObject<dyn MTLBuffer>>,
    decode_slot: DecodeCommandSlot,
    decode_tgs: usize,

    // Batched prefill / spec scratch (up to DENSE_PREFILL_CHUNK tokens)
    b_token_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_hidden: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_vis_embeds: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_vis_pos: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_vis_count: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_x_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_x_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_q_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_attn_gate_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_residual_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_attn_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_inter_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_inter_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_base: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_final_base: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_final_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_post_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_q: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_k: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_v: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_gate: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_o: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_dn: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_attn_layers: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_args_gqa_layers: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_multi_slot_meta: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_multi_slot_scratch: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_multi_slot_run_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_tree_rope_pos: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_tree_kv_pos: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_tree_branch_start: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_subset_tok_idx: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_subset_vocab_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_subset_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_subset_args: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Drop for DenseEngine {
    fn drop(&mut self) {
        self.ctx.reset_residency();
    }
}

impl DenseEngine {
    pub fn load(model_dir: &Path, max_seq: usize) -> Result<Self, String> {
        Self::load_with_kv_int8(model_dir, max_seq, false)
    }

    pub fn load_with_kv_int8(model_dir: &Path, max_seq: usize, kv_int8: bool) -> Result<Self, String> {
        Self::load_with_kv_mode(model_dir, max_seq, kv_int8, false)
    }

    pub fn load_with_kv_mode(model_dir: &Path, max_seq: usize, kv_int8: bool, kv_q4: bool) -> Result<Self, String> {
        Self::load_with_kv_override(model_dir, max_seq, if kv_q4 { Some((false, true)) } else if kv_int8 { Some((true, false)) } else { None })
    }

    #[cfg(test)]
    fn load_hermetic_fp16(model_dir: &Path, max_seq: usize) -> Result<Self, String> {
        Self::load_with_kv_override(model_dir, max_seq, Some((false, false)))
    }

    fn load_with_kv_override(
        model_dir: &Path,
        max_seq: usize,
        kv_override: Option<(bool, bool)>,
    ) -> Result<Self, String> {
        let mut ctx = Metal4Context::new()?;
        let (mut cfg, weights) = if let Some(gguf_path) = crate::gguf::resolve_gguf_file(model_dir) {
            let gf = crate::gguf::GgufFile::open(&gguf_path)?;
            let cfg = gf.to_dense_config()?;
            let weights = DenseWeights::load_gguf(&mut ctx, &gguf_path, &cfg)?;
            (cfg, weights)
        } else {
            let cfg = DenseConfig::from_dir(model_dir)?;
            let weights = DenseWeights::load(&mut ctx, model_dir, &cfg)?;
            (cfg, weights)
        };
        if let Some((ov_int8, ov_q4)) = kv_override {
            cfg.kv_int8 = ov_int8;
            cfg.kv_q4 = ov_q4;
        }
        Self::from_ctx_cfg_weights(ctx, cfg, weights, max_seq)
    }

    pub(crate) fn from_ctx_cfg_weights(
        ctx: Metal4Context,
        cfg: DenseConfig,
        weights: DenseWeights,
        max_seq: usize,
    ) -> Result<Self, String> {

        let hdr = cfg.shader_header_with_features(
            weights.is_f16,
            weights.has_qk_norm,
            weights.has_qkv_bias,
            weights.has_attn_gate,
            weights.has_sandwich_norm,
        );
        let src = format!("{hdr}{DENSE_SHADER}");
        let lib = ctx.compile_library(&src)?;

        let p_persistent = ctx.make_pipeline(&lib, "dense_persistent_decode", true, None)?;
        let p_lm_argmax_b1 = ctx.make_pipeline(&lib, "dense_lm_head_argmax_b1", false, None)?;
        let p_argmax_final_n = ctx.make_pipeline(&lib, "dense_argmax_final_n", false, None)?;
        let p_lm_b1 = ctx.make_pipeline(&lib, "dense_lm_head_b1", false, None)?;
        let p_lm_batch = ctx.make_pipeline(&lib, "dense_lm_head_batch", false, None)?;
        let p_argmax_part = ctx.make_pipeline(&lib, "dense_argmax_part_b", false, None)?;
        let p_argmax_final = ctx.make_pipeline(&lib, "dense_argmax_final_b", false, None)?;
        let p_embed_batch = ctx.make_pipeline(&lib, "dense_embed_batch", false, None)?;
        let p_scatter_vis = ctx.make_pipeline(&lib, "dense_scatter_vis_batch", false, None)?;
        let p_rmsnorm_batch = ctx.make_pipeline(&lib, "dense_rmsnorm_batch", false, None)?;
        let p_post_norm_res_batch = ctx.make_pipeline(&lib, "dense_post_norm_res_batch", false, None)?;
        let p_q4_matmul = ctx.make_pipeline(&lib, "dense_q4_matmul_batch", false, None)?;
        let p_q4_gemm_mma = ctx.make_pipeline(&lib, "dense_q4_gemm_mma", false, None)?;
        let p_q4_gemm_b16_mma = ctx.make_pipeline(&lib, "dense_q4_gemm_b16_mma", false, None)?;
        let p_gate_up_batch = ctx.make_pipeline(&lib, "dense_gate_up_batch", false, None)?;
        let p_gate_up_mma = ctx.make_pipeline(&lib, "dense_gate_up_mma", false, None)?;
        let p_gate_up_b16_mma = ctx.make_pipeline(&lib, "dense_gate_up_b16_mma", false, None)?;
        let p_prescale_inter = ctx.make_pipeline(&lib, "dense_prescale_inter_batch", false, None)?;
        let p_attn_prep_batch = ctx.make_pipeline(&lib, "dense_attn_prep_batch", false, None)?;
        let p_gqa_batch = ctx.make_pipeline(&lib, "dense_gqa_batch", false, None)?;
        let p_attn_prep_multi_slot = ctx.make_pipeline(&lib, "dense_attn_prep_multi_slot", false, None)?;
        let p_gqa_multi_slot = ctx.make_pipeline(&lib, "dense_gqa_multi_slot", false, None)?;
        let p_persistent_multi_slot = ctx.make_pipeline(&lib, "dense_persistent_multi_slot", true, Some(256))?;
        let p_lm_subset_batch = ctx.make_pipeline(&lib, "dense_lm_subset_batch", false, None)?;
        let p_attn_prep_tree = ctx.make_pipeline(&lib, "dense_attn_prep_tree", false, None)?;
        let p_gqa_tree = ctx.make_pipeline(&lib, "dense_gqa_tree", false, None)?;
        let p_copy_tap_batch = ctx.make_pipeline(&lib, "dense_copy_tap_batch", false, None)?;
        let p_compact_kv_layer = ctx.make_pipeline(&lib, "dense_compact_kv_layer", false, None)?;

        let h = cfg.hidden_size;
        let i_dim = cfg.intermediate_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v = cfg.vocab_size;
        let c = DENSE_PREFILL_CHUNK;
        let sb = DENSE_MAX_SPEC_B.max(DENSE_MAX_BATCH_SLOTS);
        let kv_bytes = if cfg.kv_q4 {
            cfg.num_key_value_heads * max_seq * (cfg.head_dim / 2 + cfg.head_dim / 8)
        } else if cfg.kv_int8 {
            cfg.num_key_value_heads * max_seq * (cfg.head_dim + 4)
        } else {
            cfg.num_key_value_heads * max_seq * cfg.head_dim * 2
        };

        let mut kv_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            kv_caches.push(DenseKvCache {
                k_cache: ctx.alloc_shared_zeroed(kv_bytes)?,
                v_cache: ctx.alloc_shared_zeroed(kv_bytes)?,
            });
        }

        let hidden = ctx.alloc_shared_zeroed(h * 4)?;
        let x_scaled = ctx.alloc_shared_zeroed(h * 4)?;
        let x_gsum = ctx.alloc_shared_zeroed((h / 64) * 4)?;
        let q_tmp = ctx.alloc_shared_zeroed(q_dim * 4)?;
        let k_tmp = ctx.alloc_shared_zeroed(kv_dim * 4)?;
        let v_tmp = ctx.alloc_shared_zeroed(kv_dim * 4)?;
        let attn_gate_tmp = ctx.alloc_shared_zeroed(if weights.has_attn_gate { q_dim * 4 } else { 64 })?;
        let residual_tmp = ctx.alloc_shared_zeroed(if weights.has_sandwich_norm { h * 4 } else { 64 })?;
        let attn_scaled = ctx.alloc_shared_zeroed(q_dim * 4)?;
        let attn_gsum = ctx.alloc_shared_zeroed((q_dim / 64) * 4)?;
        let inter = ctx.alloc_shared_zeroed(i_dim * 4)?;
        let final_scaled = ctx.alloc_shared_zeroed(h * 4)?;
        let final_gsum = ctx.alloc_shared_zeroed((h / 64) * 4)?;
        let logits = ctx.alloc_shared_zeroed(v * 4)?;
        let argmax_part_val = ctx.alloc_shared_zeroed(sb * 1024 * 4)?;
        let argmax_part_idx = ctx.alloc_shared_zeroed(sb * 1024 * 4)?;
        let argmax_id = ctx.alloc_shared_zeroed((sb * 4).max(64))?;
        let argmax_val = ctx.alloc_shared_zeroed((sb * 4).max(64))?;
        let burst_tokens = ctx.alloc_shared_zeroed((DENSE_BURST_CHUNK * 4).max(256))?;
        let burst_count = ctx.alloc_shared_zeroed(64)?;
        let burst_next_tok = ctx.alloc_shared_zeroed(64)?;
        let grid_bar = ctx.alloc_shared_zeroed(std::mem::size_of::<GridBarrier>().max(256))?;
        let persist_layers = ctx.alloc_shared_zeroed(cfg.num_layers * std::mem::size_of::<DenseLayerDesc>())?;
        let persist_scratch = ctx.alloc_shared_zeroed(std::mem::size_of::<DenseScratchDesc>().max(256))?;
        let run_args = ctx.alloc_shared_zeroed(64)?;
        let lm_args = ctx.alloc_shared_zeroed(64)?;
        let lm_final_args = ctx.alloc_shared_zeroed(64)?;
        let dummy_bias = ctx.alloc_shared_zeroed(64)?;

        {
            let pl = buf_slice_mut::<DenseLayerDesc>(&persist_layers, cfg.num_layers);
            for l in 0..cfg.num_layers {
                let lw = &weights.layers[l];
                let kv = &kv_caches[l];
                let use_rope = cfg.layer_use_rope.get(l).copied().unwrap_or(true);
                let sw = cfg.layer_sliding_window.get(l).copied().unwrap_or(0);
                pl[l] = DenseLayerDesc {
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
                    gate_up_p: lw.gate_up.packed,
                    down_p: lw.down_proj.packed,
                    pre_feedforward_layernorm: lw.pre_feedforward_layernorm,
                    post_feedforward_layernorm: lw.post_feedforward_layernorm,
                    attn_gate_p: lw.attn_gate_proj.as_ref().map(|g| g.packed).unwrap_or(0),
                    sliding_window: sw,
                    layer_flags: if use_rope { 1 } else { 0 },
                };
            }
            buf_slice_mut::<DenseScratchDesc>(&persist_scratch, 1)[0] = DenseScratchDesc {
                hidden: hidden.gpuAddress(),
                x_scaled: x_scaled.gpuAddress(),
                x_gsum: x_gsum.gpuAddress(),
                q_tmp: q_tmp.gpuAddress(),
                k_tmp: k_tmp.gpuAddress(),
                v_tmp: v_tmp.gpuAddress(),
                attn_scaled: attn_scaled.gpuAddress(),
                attn_gsum: attn_gsum.gpuAddress(),
                inter: inter.gpuAddress(),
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
                attn_gate_tmp: attn_gate_tmp.gpuAddress(),
                residual_tmp: residual_tmp.gpuAddress(),
                df_taps: 0,
                df_tap_layers: [u32::MAX; 5],
                df_pad0: 0,
            };
        }

        let b_token_ids = ctx.alloc_shared_zeroed(c * 4)?;
        let b_hidden = ctx.alloc_shared_zeroed(c * h * 4)?;
        let b_vis_embeds = ctx.alloc_shared_zeroed(c * h * 4)?;
        let b_vis_pos = ctx.alloc_shared_zeroed(c * 4)?;
        let b_vis_count = ctx.alloc_shared_zeroed(64)?;
        let b_x_scaled = ctx.alloc_shared_zeroed(c * h * 4)?;
        let b_x_gsum = ctx.alloc_shared_zeroed(c * (h / 64) * 4)?;
        let b_q_tmp = ctx.alloc_shared_zeroed(c * q_dim * 4)?;
        let b_k_tmp = ctx.alloc_shared_zeroed(c * kv_dim * 4)?;
        let b_v_tmp = ctx.alloc_shared_zeroed(c * kv_dim * 4)?;
        let b_attn_gate_tmp = ctx.alloc_shared_zeroed(if weights.has_attn_gate { c * q_dim * 4 } else { 64 })?;
        let b_residual_tmp = ctx.alloc_shared_zeroed(if weights.has_sandwich_norm { c * h * 4 } else { 64 })?;
        let b_q_rope = ctx.alloc_shared_zeroed(c * q_dim * 4)?;
        let b_attn_scaled = ctx.alloc_shared_zeroed(c * q_dim * 4)?;
        let b_attn_gsum = ctx.alloc_shared_zeroed(c * (q_dim / 64) * 4)?;
        let b_inter = ctx.alloc_shared_zeroed(c * i_dim * 4)?;
        let b_inter_scaled = ctx.alloc_shared_zeroed(c * i_dim * 4)?;
        let b_inter_gsum = ctx.alloc_shared_zeroed(c * (i_dim / 64) * 4)?;
        let b_logits = ctx.alloc_shared_zeroed(sb * v * 4)?;
        let b_args_base = ctx.alloc_shared_zeroed(64)?;
        let b_args_raw = ctx.alloc_shared_zeroed(64)?;
        let b_args_final_base = ctx.alloc_shared_zeroed(64)?;
        let b_args_final_raw = ctx.alloc_shared_zeroed(64)?;
        let b_args_post_norm = ctx.alloc_shared_zeroed(64)?;
        let b_args_q = ctx.alloc_shared_zeroed(64)?;
        let b_args_k = ctx.alloc_shared_zeroed(64)?;
        let b_args_v = ctx.alloc_shared_zeroed(64)?;
        let b_args_gate = ctx.alloc_shared_zeroed(64)?;
        let b_args_o = ctx.alloc_shared_zeroed(64)?;
        let b_args_dn = ctx.alloc_shared_zeroed(64)?;
        let b_args_attn_layers = ctx.alloc_shared_zeroed((cfg.num_layers * 64).max(64))?;
        let b_args_gqa_layers = ctx.alloc_shared_zeroed((cfg.num_layers * 64).max(64))?;
        let b_multi_slot_meta =
            ctx.alloc_shared_zeroed((cfg.num_layers * std::mem::size_of::<DenseMultiSlotMeta>()).max(256))?;
        let b_multi_slot_scratch =
            ctx.alloc_shared_zeroed(std::mem::size_of::<DenseMultiSlotScratch>().max(256))?;
        let b_multi_slot_run_args =
            ctx.alloc_shared_zeroed(std::mem::size_of::<DenseMultiSlotRunArgs>().max(64))?;
        let b_tree_rope_pos = ctx.alloc_shared_zeroed(c * 4)?;
        let b_tree_kv_pos = ctx.alloc_shared_zeroed(c * 4)?;
        let b_tree_branch_start = ctx.alloc_shared_zeroed(c * 4)?;
        let b_subset_tok_idx = ctx.alloc_shared_zeroed(c * 4)?;
        let b_subset_vocab_ids = ctx.alloc_shared_zeroed(256 * 4)?;
        let b_subset_logits = ctx.alloc_shared_zeroed(c * 256 * 4)?;
        let b_subset_args = ctx.alloc_shared_zeroed(64)?;
        let b_tap_args = ctx.alloc_shared_zeroed(5 * 64)?;
        let b_compact_slots = ctx.alloc_shared_zeroed(DENSE_MAX_SPEC_B * 4)?;
        let b_compact_args = ctx.alloc_shared_zeroed(64)?;
        buf_slice_mut::<DenseMultiSlotScratch>(&b_multi_slot_scratch, 1)[0] = DenseMultiSlotScratch {
            hidden: b_hidden.gpuAddress(),
            x_scaled: b_x_scaled.gpuAddress(),
            x_gsum: b_x_gsum.gpuAddress(),
            q_tmp: b_q_tmp.gpuAddress(),
            k_tmp: b_k_tmp.gpuAddress(),
            v_tmp: b_v_tmp.gpuAddress(),
            attn_scaled: b_attn_scaled.gpuAddress(),
            attn_gsum: b_attn_gsum.gpuAddress(),
            inter: b_inter.gpuAddress(),
            inter_scaled: b_inter_scaled.gpuAddress(),
            inter_gsum: b_inter_gsum.gpuAddress(),
            embed_p: weights.embed_tokens.packed,
            final_norm_w: weights.final_norm,
            lm_p: weights.lm_head.packed,
            logits: b_logits.gpuAddress(),
            part_val: argmax_part_val.gpuAddress(),
            part_idx: argmax_part_idx.gpuAddress(),
            out_id: argmax_id.gpuAddress(),
            out_val: argmax_val.gpuAddress(),
            attn_gate_tmp: b_attn_gate_tmp.gpuAddress(),
            residual_tmp: b_residual_tmp.gpuAddress(),
        };

        ctx.commit_residency();

        let decode_tgs = ctx.persistent_tgs;
        let decode_slot = DecodeCommandSlot::new(&ctx, "Dense")?;

        Ok(Self {
            ctx,
            cfg,
            weights,
            vision: None,
            dflash2: None,
            max_seq,
            pos: 0,
            p_persistent,
            p_lm_argmax_b1,
            p_argmax_final_n,
            p_lm_b1,
            p_lm_batch,
            p_argmax_part,
            p_argmax_final,
            p_embed_batch,
            p_scatter_vis,
            p_rmsnorm_batch,
            p_post_norm_res_batch,
            p_q4_matmul,
            p_q4_gemm_mma,
            p_q4_gemm_b16_mma,
            p_gate_up_batch,
            p_gate_up_mma,
            p_gate_up_b16_mma,
            p_prescale_inter,
            p_attn_prep_batch,
            p_gqa_batch,
            p_attn_prep_multi_slot,
            p_gqa_multi_slot,
            p_persistent_multi_slot,
            p_lm_subset_batch,
            p_attn_prep_tree,
            p_gqa_tree,
            p_copy_tap_batch,
            p_compact_kv_layer,
            b_df_taps: None,
            b_tap_args,
            b_compact_slots,
            b_compact_args,
            kv_caches,
            extra_kv_slots: (0..DENSE_MAX_BATCH_SLOTS - 1).map(|_| None).collect(),
            extra_slot_pos: [0; DENSE_MAX_BATCH_SLOTS],
            hidden,
            x_scaled,
            x_gsum,
            q_tmp,
            k_tmp,
            v_tmp,
            attn_gate_tmp,
            residual_tmp,
            attn_scaled,
            attn_gsum,
            inter,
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
            lm_final_args,
            dummy_bias,
            decode_slot,
            decode_tgs,
            b_token_ids,
            b_hidden,
            b_vis_embeds,
            b_vis_pos,
            b_vis_count,
            b_x_scaled,
            b_x_gsum,
            b_q_tmp,
            b_k_tmp,
            b_v_tmp,
            b_attn_gate_tmp,
            b_residual_tmp,
            b_q_rope,
            b_attn_scaled,
            b_attn_gsum,
            b_inter,
            b_inter_scaled,
            b_inter_gsum,
            b_logits,
            b_args_base,
            b_args_raw,
            b_args_final_base,
            b_args_final_raw,
            b_args_post_norm,
            b_args_q,
            b_args_k,
            b_args_v,
            b_args_gate,
            b_args_o,
            b_args_dn,
            b_args_attn_layers,
            b_args_gqa_layers,
            b_multi_slot_meta,
            b_multi_slot_scratch,
            b_multi_slot_run_args,
            b_tree_rope_pos,
            b_tree_kv_pos,
            b_tree_branch_start,
            b_subset_tok_idx,
            b_subset_vocab_ids,
            b_subset_logits,
            b_subset_args,
        })
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.weights.total_weight_bytes
    }

    pub fn reset_state(&mut self) {
        self.pos = 0;
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
    }

    pub fn attach_dflash2(&mut self, dflash_dir: &Path) -> Result<(), String> {
        let target = crate::dflash2::Dflash2TargetSpec {
            hidden_size: self.cfg.hidden_size,
            vocab_size: self.cfg.vocab_size,
            non_expert_bits: self.cfg.quant_bits as u32,
            scale_is_fp16: self.weights.is_f16,
            embed_rmsnorm: false,
            rms_norm_eps: self.cfg.rms_norm_eps,
            target_embed_p: self.weights.embed_tokens.packed,
            target_lm_p: self.weights.lm_head.packed,
        };
        let df = crate::dflash2::Dflash2State::load_with_target(&mut self.ctx, dflash_dir, &target)?;
        if self.b_df_taps.is_none() {
            let max_rows = DENSE_PREFILL_CHUNK.max(DENSE_MAX_SPEC_B);
            let tap_bytes = max_rows * 5 * self.cfg.hidden_size * 4;
            let buf = self.ctx.alloc_shared_zeroed(tap_bytes)?;
            self.ctx.commit_residency();
            self.b_df_taps = Some(buf);
        }
        {
            let mut tap_layers = [u32::MAX; 5];
            for (i, &lid) in df.cfg.target_layer_ids.iter().take(5).enumerate() {
                tap_layers[i] = lid as u32;
            }
            let sc = &mut buf_slice_mut::<DenseScratchDesc>(&self.persist_scratch, 1)[0];
            sc.df_taps = self.b_df_taps.as_ref().map(|b| b.gpuAddress()).unwrap_or(0);
            sc.df_tap_layers = tap_layers;
        }
        eprintln!(
            "[sinter] Attached Dense DFlash2 drafter: {:.2} MB (H={}, block={}, layers={}, taps={:?}) in {:.2}s",
            df.total_weight_bytes as f64 / 1e6,
            df.cfg.hidden_size,
            df.cfg.block_size,
            df.cfg.num_hidden_layers,
            df.cfg.target_layer_ids,
            df.load_seconds,
        );
        self.dflash2 = Some(df);
        Ok(())
    }

    pub fn set_dflash2_full_head(&mut self, full: bool) {
        if let Some(ref mut df) = self.dflash2 {
            df.full_head = full;
        }
    }

    pub fn prepare_dflash2_vocab(&mut self, prompt_tokens: &[u32], eos_ids: &[u32]) {
        if let Some(ref mut df) = self.dflash2 {
            df.prepare_vocab_slot(0, prompt_tokens, eos_ids);
        }
    }

    pub fn observe_dflash2_tokens(&mut self, tokens: &[u32]) {
        if let Some(ref mut df) = self.dflash2 {
            df.observe_tokens_slot(0, tokens);
        }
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
            let head_stride = self.max_seq * hd_b;
            let head_copy = kv_len * hd_b;
            let sc_base = nkv * self.max_seq * hd_b;
            let sc_head_stride = self.max_seq * sc_b;
            let sc_head_copy = kv_len * sc_b;
            let total_copy = nkv * (head_copy + sc_head_copy);
            for kv in &self.kv_caches {
                let mut kb = vec![0u8; total_copy];
                let mut vb = vec![0u8; total_copy];
                if kv_len > 0 {
                    unsafe {
                        let ksrc = kv.k_cache.contents().as_ptr() as *const u8;
                        let vsrc = kv.v_cache.contents().as_ptr() as *const u8;
                        for h in 0..nkv {
                            std::ptr::copy_nonoverlapping(ksrc.add(h * head_stride), kb.as_mut_ptr().add(h * head_copy), head_copy);
                            std::ptr::copy_nonoverlapping(vsrc.add(h * head_stride), vb.as_mut_ptr().add(h * head_copy), head_copy);
                            std::ptr::copy_nonoverlapping(ksrc.add(sc_base + h * sc_head_stride), kb.as_mut_ptr().add(nkv * head_copy + h * sc_head_copy), sc_head_copy);
                            std::ptr::copy_nonoverlapping(vsrc.add(sc_base + h * sc_head_stride), vb.as_mut_ptr().add(nkv * head_copy + h * sc_head_copy), sc_head_copy);
                        }
                    }
                }
                kv_k.push(kb);
                kv_v.push(vb);
            }
        } else if self.cfg.kv_int8 {
            let head_stride = self.max_seq * hd;
            let head_copy = kv_len * hd;
            let sc_base = nkv * self.max_seq * hd;
            let sc_head_stride = self.max_seq * 4;
            let sc_head_copy = kv_len * 4;
            let total_copy = nkv * (head_copy + sc_head_copy);
            for kv in &self.kv_caches {
                let mut kb = vec![0u8; total_copy];
                let mut vb = vec![0u8; total_copy];
                if kv_len > 0 {
                    unsafe {
                        let ksrc = kv.k_cache.contents().as_ptr() as *const u8;
                        let vsrc = kv.v_cache.contents().as_ptr() as *const u8;
                        for h in 0..nkv {
                            std::ptr::copy_nonoverlapping(
                                ksrc.add(h * head_stride),
                                kb.as_mut_ptr().add(h * head_copy),
                                head_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                vsrc.add(h * head_stride),
                                vb.as_mut_ptr().add(h * head_copy),
                                head_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                ksrc.add(sc_base + h * sc_head_stride),
                                kb.as_mut_ptr().add(nkv * head_copy + h * sc_head_copy),
                                sc_head_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                vsrc.add(sc_base + h * sc_head_stride),
                                vb.as_mut_ptr().add(nkv * head_copy + h * sc_head_copy),
                                sc_head_copy,
                            );
                        }
                    }
                }
                kv_k.push(kb);
                kv_v.push(vb);
            }
        } else {
            let head_stride = self.max_seq * hd * 2;
            let head_copy = kv_len * hd * 2;
            for kv in &self.kv_caches {
                let mut kb = vec![0u8; nkv * head_copy];
                let mut vb = vec![0u8; nkv * head_copy];
                if kv_len > 0 {
                    unsafe {
                        let ksrc = kv.k_cache.contents().as_ptr() as *const u8;
                        let vsrc = kv.v_cache.contents().as_ptr() as *const u8;
                        for h in 0..nkv {
                            std::ptr::copy_nonoverlapping(
                                ksrc.add(h * head_stride),
                                kb.as_mut_ptr().add(h * head_copy),
                                head_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                vsrc.add(h * head_stride),
                                vb.as_mut_ptr().add(h * head_copy),
                                head_copy,
                            );
                        }
                    }
                }
                kv_k.push(kb);
                kv_v.push(vb);
            }
        }
        StateSnapshot::new_dense(tokens, kv_len, kv_k, kv_v)
            .with_dflash2(self.dflash2.as_ref().map(|d| d.snapshot()))
    }

    pub fn restore_state(&mut self, snap: &StateSnapshot) {
        self.pos = snap.kv_len() as u32;
        if let Some(ref mut df) = self.dflash2 {
            if let Some(df_snap) = snap.dflash2_snapshot() {
                df.restore(df_snap);
            } else {
                df.reset();
            }
        }
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        if snap.kv_len() > 0 {
            if self.cfg.kv_q4 {
                let kv_len = snap.kv_len();
                let hd_b = hd / 2;
                let sc_b = hd / 8;
                let head_stride = self.max_seq * hd_b;
                let head_copy = kv_len * hd_b;
                let sc_base = nkv * self.max_seq * hd_b;
                let sc_head_stride = self.max_seq * sc_b;
                let sc_head_copy = kv_len * sc_b;
                for (kv, (kb, vb)) in self.kv_caches.iter().zip(snap.kv_slices()) {
                    unsafe {
                        let kdst = kv.k_cache.contents().as_ptr() as *mut u8;
                        let vdst = kv.v_cache.contents().as_ptr() as *mut u8;
                        for h in 0..nkv {
                            std::ptr::copy_nonoverlapping(kb.as_ptr().add(h * head_copy), kdst.add(h * head_stride), head_copy);
                            std::ptr::copy_nonoverlapping(vb.as_ptr().add(h * head_copy), vdst.add(h * head_stride), head_copy);
                            std::ptr::copy_nonoverlapping(kb.as_ptr().add(nkv * head_copy + h * sc_head_copy), kdst.add(sc_base + h * sc_head_stride), sc_head_copy);
                            std::ptr::copy_nonoverlapping(vb.as_ptr().add(nkv * head_copy + h * sc_head_copy), vdst.add(sc_base + h * sc_head_stride), sc_head_copy);
                        }
                    }
                }
            } else if self.cfg.kv_int8 {
                let kv_len = snap.kv_len();
                let head_stride = self.max_seq * hd;
                let head_copy = kv_len * hd;
                let sc_base = nkv * self.max_seq * hd;
                let sc_head_stride = self.max_seq * 4;
                let sc_head_copy = kv_len * 4;
                for (kv, (kb, vb)) in self.kv_caches.iter().zip(snap.kv_slices()) {
                    unsafe {
                        let kdst = kv.k_cache.contents().as_ptr() as *mut u8;
                        let vdst = kv.v_cache.contents().as_ptr() as *mut u8;
                        for h in 0..nkv {
                            std::ptr::copy_nonoverlapping(
                                kb.as_ptr().add(h * head_copy),
                                kdst.add(h * head_stride),
                                head_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                vb.as_ptr().add(h * head_copy),
                                vdst.add(h * head_stride),
                                head_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                kb.as_ptr().add(nkv * head_copy + h * sc_head_copy),
                                kdst.add(sc_base + h * sc_head_stride),
                                sc_head_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                vb.as_ptr().add(nkv * head_copy + h * sc_head_copy),
                                vdst.add(sc_base + h * sc_head_stride),
                                sc_head_copy,
                            );
                        }
                    }
                }
            } else {
                let head_stride = self.max_seq * hd * 2;
                let head_copy = snap.kv_len() * hd * 2;
                for (kv, (kb, vb)) in self.kv_caches.iter().zip(snap.kv_slices()) {
                    unsafe {
                        let kdst = kv.k_cache.contents().as_ptr() as *mut u8;
                        let vdst = kv.v_cache.contents().as_ptr() as *mut u8;
                        for h in 0..nkv {
                            std::ptr::copy_nonoverlapping(
                                kb.as_ptr().add(h * head_copy),
                                kdst.add(h * head_stride),
                                head_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                vb.as_ptr().add(h * head_copy),
                                vdst.add(h * head_stride),
                                head_copy,
                            );
                        }
                    }
                }
            }
        }
    }

    pub fn optimal_dense_tgs(&self) -> usize {
        self.decode_tgs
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

    /// 1-DISPATCH persistent all-layer decode + fused Final RMSNorm + LM Head + Argmax!
    pub fn step_decode(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        if (self.pos as usize) >= self.max_seq {
            return Err(format!("Sequence exceeded max_seq={}", self.max_seq));
        }
        let pos_before = self.pos;
        {
            let sc = &mut buf_slice_mut::<DenseScratchDesc>(&self.persist_scratch, 1)[0];
            sc.df_taps = if self.dflash2.is_some() {
                self.b_df_taps.as_ref().map(|b| b.gpuAddress()).unwrap_or(0)
            } else {
                0
            };
        }
        buf_slice_mut::<GridBarrier>(&self.grid_bar, 1)[0] = GridBarrier::ZERO;
        buf_slice_mut::<DenseRunArgs>(&self.run_args, 1)[0] = DenseRunArgs {
            token_id,
            pos: pos_before,
            max_seq: self.max_seq as u32,
            num_layers: self.cfg.num_layers as u32,
            eps: self.cfg.rms_norm_eps,
            stage_mask: 0x3F,
            vocab_size: self.cfg.vocab_size as u32,
            num_steps: 1,
            eos0: u32::MAX,
            eos1: u32::MAX,
            eos2: u32::MAX,
            pad0: 0,
        };

        let cb = self.decode_slot.begin(&self.ctx)?;
        let enc = cb.computeCommandEncoder().ok_or("Dense compute encoder failed")?;
        enc.setComputePipelineState(&self.p_persistent);
        self.ctx.bind_buf(&self.persist_layers, 0, 0);
        self.ctx.bind_buf(&self.persist_scratch, 0, 1);
        self.ctx.bind_buf(&self.grid_bar, 0, 2);
        self.ctx.bind_buf(&self.run_args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.decode_tgs, 1, 1),
            mtl_size(256, 1, 1),
        );
        enc.endEncoding();
        self.ctx.submit_and_wait4_fast(&cb)?;
        if let (Some(df), Some(taps_buf)) = (&mut self.dflash2, &self.b_df_taps) {
            df.commit(&mut self.ctx, taps_buf, 1, pos_before)?;
        }
        self.pos += 1;

        let tok = buf_slice::<u32>(&self.argmax_id, 1)[0];
        let val = buf_slice::<f32>(&self.argmax_val, 1)[0];
        Ok((tok, val))
    }

    /// GPU-resident streaming greedy burst decode: generates up to `max_steps` tokens in chunks of
    /// `DENSE_BURST_CHUNK` (32) inside a single persistent Metal 4 dispatch, streaming each token
    /// live to `on_token` via unified-memory atomic counter as the GPU produces it!
    /// Returns the number of tokens emitted (stops early on any token in `eos_ids` or if `on_token` returns false).
    pub fn step_decode_greedy_burst<F>(
        &mut self,
        first_token: u32,
        max_steps: usize,
        eos_ids: &[u32],
        mut on_token: F,
    ) -> Result<usize, String>
    where
        F: FnMut(u32) -> bool,
    {
        use std::sync::atomic::{AtomicU32, Ordering};

        if max_steps == 0 {
            return Ok(0);
        }
        let eos0 = eos_ids.first().copied().unwrap_or(u32::MAX);
        let eos1 = eos_ids.get(1).copied().unwrap_or(u32::MAX);
        let eos2 = eos_ids.get(2).copied().unwrap_or(u32::MAX);

        let mut cur_tok = first_token;
        let mut total_emitted = 0usize;
        let mut keep_going = true;

        while total_emitted < max_steps && keep_going {
            let rem_seq = self.max_seq.saturating_sub(self.pos as usize);
            if rem_seq == 0 {
                break;
            }
            let chunk = (max_steps - total_emitted).min(DENSE_BURST_CHUNK).min(rem_seq);
            if chunk == 1 {
                let (tok, _) = self.step_decode(cur_tok)?;
                total_emitted += 1;
                let _ = on_token(tok);
                break;
            }

            buf_slice_mut::<GridBarrier>(&self.grid_bar, 1)[0] = GridBarrier::ZERO;
            buf_slice_mut::<u32>(&self.burst_count, 1)[0] = 0;
            let bnext = buf_slice_mut::<u32>(&self.burst_next_tok, 2);
            bnext[0] = 0;
            bnext[1] = 0;
            buf_slice_mut::<DenseRunArgs>(&self.run_args, 1)[0] = DenseRunArgs {
                token_id: cur_tok,
                pos: self.pos,
                max_seq: self.max_seq as u32,
                num_layers: self.cfg.num_layers as u32,
                eps: self.cfg.rms_norm_eps,
                stage_mask: 0x3F,
                vocab_size: self.cfg.vocab_size as u32,
                num_steps: chunk as u32,
                eos0,
                eos1,
                eos2,
                pad0: 0,
            };

            let cb = self.decode_slot.begin(&self.ctx)?;
            let enc = cb.computeCommandEncoder().ok_or("Dense burst encoder failed")?;
            enc.setComputePipelineState(&self.p_persistent);
            self.ctx.bind_buf(&self.persist_layers, 0, 0);
            self.ctx.bind_buf(&self.persist_scratch, 0, 1);
            self.ctx.bind_buf(&self.grid_bar, 0, 2);
            self.ctx.bind_buf(&self.run_args, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(self.decode_tgs, 1, 1),
                mtl_size(256, 1, 1),
            );
            enc.endEncoding();
            let target = self.ctx.submit_async4(&cb);

            let count_atomic = unsafe { &*(self.burst_count.contents().as_ptr() as *const AtomicU32) };
            let tok_ptr = self.burst_tokens.contents().as_ptr() as *const u32;
            let mut emitted_chunk = 0usize;
            let mut hit_eos = false;

            loop {
                let done = (count_atomic.load(Ordering::Acquire) as usize).min(chunk);
                while emitted_chunk < done {
                    let tok = unsafe { std::ptr::read_volatile(tok_ptr.add(emitted_chunk)) };
                    emitted_chunk += 1;
                    total_emitted += 1;
                    cur_tok = tok;
                    if !on_token(tok) {
                        keep_going = false;
                    }
                    if tok == eos0 || tok == eos1 || tok == eos2 {
                        hit_eos = true;
                        keep_going = false;
                    }
                }
                if self.ctx.is_event_done(target) {
                    let final_done = (count_atomic.load(Ordering::Acquire) as usize).min(chunk);
                    while emitted_chunk < final_done {
                        let tok = unsafe { std::ptr::read_volatile(tok_ptr.add(emitted_chunk)) };
                        emitted_chunk += 1;
                        total_emitted += 1;
                        cur_tok = tok;
                        if !on_token(tok) {
                            keep_going = false;
                        }
                        if tok == eos0 || tok == eos1 || tok == eos2 {
                            hit_eos = true;
                            keep_going = false;
                        }
                    }
                    break;
                }
                std::hint::spin_loop();
            }

            self.ctx.wait_event4_fast(target)?;
            self.pos += emitted_chunk as u32;
            if hit_eos || emitted_chunk < chunk {
                break;
            }
        }
        Ok(total_emitted)
    }

    fn run_batch_forward(&mut self, tokens: &[u32], logits_mode: u32) -> Result<Vec<(u32, f32)>, String> {
        self.run_batch_forward_inner(tokens, logits_mode, false)
    }

    fn run_batch_forward_inner(&mut self, tokens: &[u32], logits_mode: u32, multi_slot: bool) -> Result<Vec<(u32, f32)>, String> {
        self.run_batch_forward_core(tokens, logits_mode, multi_slot, None, None)
    }

    fn run_batch_forward_core(
        &mut self,
        tokens: &[u32],
        logits_mode: u32,
        multi_slot: bool,
        tree_cfg: Option<(usize, &[u32], &[u32], &[u32], &[u32], &[u32])>,
        vis_chunk: Option<&[(u32, &[f32])]>,
    ) -> Result<Vec<(u32, f32)>, String> {
        self.run_batch_forward_full(tokens, logits_mode, multi_slot, tree_cfg, false, vis_chunk)
    }

    fn run_batch_forward_full(
        &mut self,
        tokens: &[u32],
        logits_mode: u32,
        multi_slot: bool,
        tree_cfg: Option<(usize, &[u32], &[u32], &[u32], &[u32], &[u32])>,
        tree_bitmask_mode: bool,
        vis_chunk: Option<&[(u32, &[f32])]>,
    ) -> Result<Vec<(u32, f32)>, String> {
        // logits_mode:
        //   0 = none (prefill body),
        //   1 = last token full LM head + argmax,
        //   2 = all B tokens full LM head + argmax,
        //   3 = raw post-final-norm float32 hidden in b_x_scaled (embeddings),
        //   4 = subset LM head on tree_cfg (tok_indices, vocab_ids) -> b_subset_logits.
        let b = tokens.len();
        if b == 0 || b > DENSE_PREFILL_CHUNK {
            return Err(format!("Dense batch size {b} out of range 1..={DENSE_PREFILL_CHUNK}"));
        }
        let max_b2 = DENSE_MAX_SPEC_B.max(DENSE_MAX_BATCH_SLOTS);
        if logits_mode == 2 && b > max_b2 {
            return Err(format!("Dense spec/batch verify size {b} exceeds max {max_b2}"));
        }
        let tree_prefix_len = tree_cfg.as_ref().map(|t| t.0).unwrap_or(self.pos as usize);
        if !multi_slot && tree_cfg.is_none() && (self.pos as usize) + b > self.max_seq {
            return Err(format!("Batch length {} exceeds max_seq={}", (self.pos as usize) + b, self.max_seq));
        }

        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let i_dim = self.cfg.intermediate_size;
        let use_b16_mma = b <= 16 && h % 64 == 0 && q_dim % 64 == 0 && i_dim % 64 == 0;
        let use_mma = use_b16_mma || b > 4;
        let tgs_b = (b + 7) / 8;
        let tgs_b_mma = (b + 63) / 64;

        buf_slice_mut::<u32>(&self.b_token_ids, b).copy_from_slice(tokens);
        if let Some((_, rope_pos, kv_pos, branch_start, tok_idx, vocab_ids)) = &tree_cfg {
            buf_slice_mut::<u32>(&self.b_tree_rope_pos, b).copy_from_slice(rope_pos);
            buf_slice_mut::<u32>(&self.b_tree_kv_pos, b).copy_from_slice(kv_pos);
            buf_slice_mut::<u32>(&self.b_tree_branch_start, b).copy_from_slice(branch_start);
            if !tok_idx.is_empty() && !vocab_ids.is_empty() {
                buf_slice_mut::<u32>(&self.b_subset_tok_idx, tok_idx.len()).copy_from_slice(tok_idx);
                buf_slice_mut::<u32>(&self.b_subset_vocab_ids, vocab_ids.len()).copy_from_slice(vocab_ids);
            }
        }
        let mk = |m: usize, k: usize, add_res: u32, has_bias: u32| DenseBatchArgs {
            b: b as u32,
            start_pos: tree_prefix_len as u32,
            max_seq: self.max_seq as u32,
            m: m as u32,
            k: k as u32,
            add_residual: add_res,
            has_bias,
            eps: self.cfg.rms_norm_eps,
            layer_flags: 1,
            sliding_window: 0,
        };
        let post_eps = if self.cfg.shader_spec.post_norm_eps > 0.0 {
            self.cfg.shader_spec.post_norm_eps
        } else {
            self.cfg.rms_norm_eps
        };
        let sandwich = self.weights.has_sandwich_norm;
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_base, 1)[0] = mk(h, h, 0, 0);
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_raw, 1)[0] = mk(h, h, 1, 0);
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_final_base, 1)[0] = mk(h, h, 0, 1);
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_final_raw, 1)[0] = mk(h, h, 1, 1);
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_post_norm, 1)[0] = DenseBatchArgs {
            eps: post_eps,
            ..mk(h, h, 0, 0)
        };
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_q, 1)[0] = mk(q_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].q_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_k, 1)[0] = mk(kv_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].k_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_v, 1)[0] = mk(kv_dim, h, 0, if self.weights.has_qkv_bias && self.weights.layers[0].v_bias != 0 { 1 } else { 0 });
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_gate, 1)[0] = mk(q_dim, h, 0, 0);
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_o, 1)[0] = mk(h, q_dim, if sandwich { 0 } else { 1 }, 0);
        let mut b_lm_mma_args = mk(self.cfg.vocab_size, h, 0, 2);
        b_lm_mma_args.eps = self.cfg.rms_norm_eps;
        buf_slice_mut::<DenseBatchArgs>(&self.b_args_dn, 1)[0] = mk(h, i_dim, if sandwich { 0 } else { 1 }, 0);
        buf_slice_mut::<DenseBatchArgs>(&self.b_subset_args, 1)[0] = b_lm_mma_args;
        {
            let attn_base = self.b_args_attn_layers.contents().as_ptr() as *mut u8;
            let gqa_base = self.b_args_gqa_layers.contents().as_ptr() as *mut u8;
            let gqa_raw = if use_mma { 1u32 } else { 0u32 };
            for l in 0..self.cfg.num_layers {
                let use_rope = self.cfg.layer_use_rope.get(l).copied().unwrap_or(true);
                let sw = self.cfg.layer_sliding_window.get(l).copied().unwrap_or(0);
                let lflags = if use_rope { 1u32 } else { 0u32 };
                let a_arg = DenseBatchArgs {
                    layer_flags: lflags,
                    sliding_window: sw,
                    ..mk(h, h, 0, if self.weights.has_qk_norm { 1 } else { 0 })
                };
                let g_arg = DenseBatchArgs {
                    layer_flags: lflags,
                    sliding_window: sw,
                    ..mk(h, h, gqa_raw, if tree_bitmask_mode { 1 } else { 0 })
                };
                unsafe {
                    *(attn_base.add(l * 64) as *mut DenseBatchArgs) = a_arg;
                    *(gqa_base.add(l * 64) as *mut DenseBatchArgs) = g_arg;
                }
            }
        }

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("Dense batch encoder failed")?;

        // 0. Batched Embedding
        enc.setComputePipelineState(&self.p_embed_batch);
        self.ctx.bind_addr(self.weights.embed_tokens.packed, 0);
        self.ctx.bind_buf(&self.b_token_ids, 0, 1);
        self.ctx.bind_buf(&self.b_hidden, 0, 2);
        self.ctx.bind_buf(&self.b_args_base, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // 0b. Optional multimodal vision embedding scatter into `b_hidden`
        if let Some(vc) = vis_chunk.filter(|v| !v.is_empty()) {
            let n_vis = vc.len();
            let dst_emb = buf_slice_mut::<f32>(&self.b_vis_embeds, n_vis * h);
            let dst_pos = buf_slice_mut::<u32>(&self.b_vis_pos, n_vis);
            for (i, &(local_pos, emb)) in vc.iter().enumerate() {
                if emb.len() != h {
                    return Err(format!(
                        "Vision embedding dim {} != Dense hidden_size {h}",
                        emb.len()
                    ));
                }
                dst_pos[i] = local_pos;
                dst_emb[i * h..(i + 1) * h].copy_from_slice(emb);
            }
            buf_slice_mut::<u32>(&self.b_vis_count, 1)[0] = n_vis as u32;
            enc.setComputePipelineState(&self.p_scatter_vis);
            self.ctx.bind_buf(&self.b_vis_embeds, 0, 0);
            self.ctx.bind_buf(&self.b_vis_pos, 0, 1);
            self.ctx.bind_buf(&self.b_hidden, 0, 2);
            self.ctx.bind_buf(&self.b_vis_count, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n_vis, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);
        }

        let dummy_addr = self.dummy_bias.gpuAddress();
        let norm_args = if use_mma { &self.b_args_raw } else { &self.b_args_base };
        for l in 0..self.cfg.num_layers {
            let lw = &self.weights.layers[l];
            let kv = &self.kv_caches[l];

            // 1. Input RMSNorm
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(lw.input_layernorm, 1);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 3);
            self.ctx.bind_buf(norm_args, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            // 2. Q, K, V projections
            if use_b16_mma {
                enc.setComputePipelineState(&self.p_q4_gemm_b16_mma);
                self.ctx.bind_addr(lw.q_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_addr(if lw.q_bias != 0 { lw.q_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_q_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_q, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((q_dim + 31) / 32, 1, 1), mtl_size(256, 1, 1));

                self.ctx.bind_addr(lw.k_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_addr(if lw.k_bias != 0 { lw.k_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_k_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_k, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 31) / 32, 1, 1), mtl_size(256, 1, 1));

                self.ctx.bind_addr(lw.v_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_addr(if lw.v_bias != 0 { lw.v_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_v_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_v, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 31) / 32, 1, 1), mtl_size(256, 1, 1));

                if let Some(ref gate_w) = lw.attn_gate_proj {
                    self.ctx.bind_addr(gate_w.packed, 0);
                    self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                    self.ctx.bind_addr(dummy_addr, 2);
                    self.ctx.bind_buf(&self.b_attn_gate_tmp, 0, 3);
                    self.ctx.bind_buf(&self.b_args_gate, 0, 4);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((q_dim + 31) / 32, 1, 1), mtl_size(256, 1, 1));
                }
            } else if use_mma {
                enc.setComputePipelineState(&self.p_q4_gemm_mma);
                self.ctx.bind_addr(lw.q_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_addr(if lw.q_bias != 0 { lw.q_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_q_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_q, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((q_dim + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));

                self.ctx.bind_addr(lw.k_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_addr(if lw.k_bias != 0 { lw.k_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_k_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_k, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));

                self.ctx.bind_addr(lw.v_proj.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_addr(if lw.v_bias != 0 { lw.v_bias } else { dummy_addr }, 2);
                self.ctx.bind_buf(&self.b_v_tmp, 0, 3);
                self.ctx.bind_buf(&self.b_args_v, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((kv_dim + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));

                if let Some(ref gate_w) = lw.attn_gate_proj {
                    self.ctx.bind_addr(gate_w.packed, 0);
                    self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                    self.ctx.bind_addr(dummy_addr, 2);
                    self.ctx.bind_buf(&self.b_attn_gate_tmp, 0, 3);
                    self.ctx.bind_buf(&self.b_args_gate, 0, 4);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((q_dim + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));
                }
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

                if let Some(ref gate_w) = lw.attn_gate_proj {
                    self.ctx.bind_addr(gate_w.packed, 0);
                    self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                    self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
                    self.ctx.bind_addr(dummy_addr, 3);
                    self.ctx.bind_buf(&self.b_attn_gate_tmp, 0, 4);
                    self.ctx.bind_buf(&self.b_args_gate, 0, 5);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((q_dim + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));
                }
            }
            self.ctx.barrier_dispatch(&enc);

            let layer_arg_off = (l * 64) as u64;
            // 3. QK-Norm + RoPE + KV Cache write
            if tree_cfg.is_some() {
                enc.setComputePipelineState(&self.p_attn_prep_tree);
                self.ctx.bind_buf(&self.b_q_tmp, 0, 0);
                self.ctx.bind_buf(&self.b_k_tmp, 0, 1);
                self.ctx.bind_buf(&self.b_v_tmp, 0, 2);
                self.ctx.bind_addr(if lw.q_norm != 0 { lw.q_norm } else { dummy_addr }, 3);
                self.ctx.bind_addr(if lw.k_norm != 0 { lw.k_norm } else { dummy_addr }, 4);
                self.ctx.bind_buf(&self.b_q_rope, 0, 5);
                self.ctx.bind_buf(&kv.k_cache, 0, 6);
                self.ctx.bind_buf(&kv.v_cache, 0, 7);
                self.ctx.bind_buf(&self.b_args_attn_layers, layer_arg_off, 8);
                self.ctx.bind_buf(&self.b_tree_rope_pos, 0, 9);
                self.ctx.bind_buf(&self.b_tree_kv_pos, 0, 10);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(self.cfg.num_attention_heads + self.cfg.num_key_value_heads, b, 1),
                    mtl_size(256, 1, 1),
                );
                self.ctx.barrier_dispatch(&enc);

                // 4. Tree-Masked GQA (shared prefix + candidate causal span)
                enc.setComputePipelineState(&self.p_gqa_tree);
                self.ctx.bind_buf(&self.b_q_rope, 0, 0);
                self.ctx.bind_buf(&kv.k_cache, 0, 1);
                self.ctx.bind_buf(&kv.v_cache, 0, 2);
                self.ctx.bind_buf(&self.b_attn_scaled, 0, 3);
                self.ctx.bind_buf(&self.b_attn_gsum, 0, 4);
                self.ctx.bind_buf(&self.b_args_gqa_layers, layer_arg_off, 5);
                self.ctx.bind_buf(&self.b_tree_kv_pos, 0, 6);
                self.ctx.bind_buf(&self.b_tree_branch_start, 0, 7);
                self.ctx.bind_buf(&self.b_attn_gate_tmp, 0, 8);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(self.cfg.num_attention_heads, b, 1),
                    mtl_size(256, 1, 1),
                );
                self.ctx.barrier_dispatch(&enc);
            } else if multi_slot {
                let meta_off = (l * std::mem::size_of::<DenseMultiSlotMeta>()) as u64;
                enc.setComputePipelineState(&self.p_attn_prep_multi_slot);
                self.ctx.bind_buf(&self.b_q_tmp, 0, 0);
                self.ctx.bind_buf(&self.b_k_tmp, 0, 1);
                self.ctx.bind_buf(&self.b_v_tmp, 0, 2);
                self.ctx.bind_addr(if lw.q_norm != 0 { lw.q_norm } else { dummy_addr }, 3);
                self.ctx.bind_addr(if lw.k_norm != 0 { lw.k_norm } else { dummy_addr }, 4);
                self.ctx.bind_buf(&self.b_q_rope, 0, 5);
                self.ctx.bind_buf(&self.b_multi_slot_meta, meta_off, 6);
                self.ctx.bind_buf(&self.b_args_attn_layers, layer_arg_off, 7);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(self.cfg.num_attention_heads + self.cfg.num_key_value_heads, b, 1),
                    mtl_size(256, 1, 1),
                );
                self.ctx.barrier_dispatch(&enc);

                // 4. Multi-slot Causal GQA
                enc.setComputePipelineState(&self.p_gqa_multi_slot);
                self.ctx.bind_buf(&self.b_q_rope, 0, 0);
                self.ctx.bind_buf(&self.b_multi_slot_meta, meta_off, 1);
                self.ctx.bind_buf(&self.b_attn_scaled, 0, 2);
                self.ctx.bind_buf(&self.b_attn_gsum, 0, 3);
                self.ctx.bind_buf(&self.b_args_gqa_layers, layer_arg_off, 4);
                self.ctx.bind_buf(&self.b_attn_gate_tmp, 0, 5);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(self.cfg.num_attention_heads, b, 1),
                    mtl_size(256, 1, 1),
                );
                self.ctx.barrier_dispatch(&enc);
            } else {
                enc.setComputePipelineState(&self.p_attn_prep_batch);
                self.ctx.bind_buf(&self.b_q_tmp, 0, 0);
                self.ctx.bind_buf(&self.b_k_tmp, 0, 1);
                self.ctx.bind_buf(&self.b_v_tmp, 0, 2);
                self.ctx.bind_addr(if lw.q_norm != 0 { lw.q_norm } else { dummy_addr }, 3);
                self.ctx.bind_addr(if lw.k_norm != 0 { lw.k_norm } else { dummy_addr }, 4);
                self.ctx.bind_buf(&self.b_q_rope, 0, 5);
                self.ctx.bind_buf(&kv.k_cache, 0, 6);
                self.ctx.bind_buf(&kv.v_cache, 0, 7);
                self.ctx.bind_buf(&self.b_args_attn_layers, layer_arg_off, 8);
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
                self.ctx.bind_buf(&self.b_args_gqa_layers, layer_arg_off, 5);
                self.ctx.bind_buf(&self.b_attn_gate_tmp, 0, 6);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(self.cfg.num_attention_heads, b, 1),
                    mtl_size(256, 1, 1),
                );
                self.ctx.barrier_dispatch(&enc);
            }

            // 5. O-proj + residual (or sandwich post-attention norm + residual)
            let o_dst = if sandwich { &self.b_residual_tmp } else { &self.b_hidden };
            if use_b16_mma {
                enc.setComputePipelineState(&self.p_q4_gemm_b16_mma);
                self.ctx.bind_addr(lw.o_proj.packed, 0);
                self.ctx.bind_buf(&self.b_attn_scaled, 0, 1);
                self.ctx.bind_addr(dummy_addr, 2);
                self.ctx.bind_buf(o_dst, 0, 3);
                self.ctx.bind_buf(&self.b_args_o, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 31) / 32, 1, 1), mtl_size(256, 1, 1));
            } else if use_mma {
                enc.setComputePipelineState(&self.p_q4_gemm_mma);
                self.ctx.bind_addr(lw.o_proj.packed, 0);
                self.ctx.bind_buf(&self.b_attn_scaled, 0, 1);
                self.ctx.bind_addr(dummy_addr, 2);
                self.ctx.bind_buf(o_dst, 0, 3);
                self.ctx.bind_buf(&self.b_args_o, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));
            } else {
                enc.setComputePipelineState(&self.p_q4_matmul);
                self.ctx.bind_addr(lw.o_proj.packed, 0);
                self.ctx.bind_buf(&self.b_attn_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_attn_gsum, 0, 2);
                self.ctx.bind_addr(dummy_addr, 3);
                self.ctx.bind_buf(o_dst, 0, 4);
                self.ctx.bind_buf(&self.b_args_o, 0, 5);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));
            }
            self.ctx.barrier_dispatch(&enc);

            if sandwich {
                enc.setComputePipelineState(&self.p_post_norm_res_batch);
                self.ctx.bind_buf(&self.b_hidden, 0, 0);
                self.ctx.bind_buf(&self.b_residual_tmp, 0, 1);
                self.ctx.bind_addr(lw.post_attention_layernorm, 2);
                self.ctx.bind_buf(&self.b_args_post_norm, 0, 3);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(&enc);
            }

            // 6. Post-attention / Pre-FFN RMSNorm
            let ffn_in_norm = if sandwich { lw.pre_feedforward_layernorm } else { lw.post_attention_layernorm };
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(ffn_in_norm, 1);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 3);
            self.ctx.bind_buf(norm_args, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            // 7. Fused Gate+Up+SwiGLU + 8. Down-proj + residual (or sandwich post-FFN norm + residual)
            let dn_dst = if sandwich { &self.b_residual_tmp } else { &self.b_hidden };
            if use_b16_mma {
                enc.setComputePipelineState(&self.p_gate_up_b16_mma);
                self.ctx.bind_addr(lw.gate_up.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_inter, 0, 2);
                self.ctx.bind_buf(&self.b_args_base, 0, 3);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((i_dim + 15) / 16, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(&enc);

                enc.setComputePipelineState(&self.p_q4_gemm_b16_mma);
                self.ctx.bind_addr(lw.down_proj.packed, 0);
                self.ctx.bind_buf(&self.b_inter, 0, 1);
                self.ctx.bind_addr(dummy_addr, 2);
                self.ctx.bind_buf(dn_dst, 0, 3);
                self.ctx.bind_buf(&self.b_args_dn, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 31) / 32, 1, 1), mtl_size(256, 1, 1));
            } else if use_mma {
                enc.setComputePipelineState(&self.p_gate_up_mma);
                self.ctx.bind_addr(lw.gate_up.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_inter, 0, 2);
                self.ctx.bind_buf(&self.b_args_base, 0, 3);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((i_dim + 31) / 32, tgs_b_mma, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(&enc);

                enc.setComputePipelineState(&self.p_q4_gemm_mma);
                self.ctx.bind_addr(lw.down_proj.packed, 0);
                self.ctx.bind_buf(&self.b_inter, 0, 1);
                self.ctx.bind_addr(dummy_addr, 2);
                self.ctx.bind_buf(dn_dst, 0, 3);
                self.ctx.bind_buf(&self.b_args_dn, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 63) / 64, tgs_b_mma, 1), mtl_size(256, 1, 1));
            } else {
                enc.setComputePipelineState(&self.p_gate_up_batch);
                self.ctx.bind_addr(lw.gate_up.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
                self.ctx.bind_buf(&self.b_inter, 0, 3);
                self.ctx.bind_buf(&self.b_args_base, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((i_dim + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(&enc);

                // 8. Pre-scale inter -> down_proj + residual
                enc.setComputePipelineState(&self.p_prescale_inter);
                self.ctx.bind_buf(&self.b_inter, 0, 0);
                self.ctx.bind_buf(&self.b_inter_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_inter_gsum, 0, 2);
                self.ctx.bind_buf(&self.b_args_base, 0, 3);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(&enc);

                enc.setComputePipelineState(&self.p_q4_matmul);
                self.ctx.bind_addr(lw.down_proj.packed, 0);
                self.ctx.bind_buf(&self.b_inter_scaled, 0, 1);
                self.ctx.bind_buf(&self.b_inter_gsum, 0, 2);
                self.ctx.bind_addr(dummy_addr, 3);
                self.ctx.bind_buf(dn_dst, 0, 4);
                self.ctx.bind_buf(&self.b_args_dn, 0, 5);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 7) / 8, tgs_b, 1), mtl_size(256, 1, 1));
            }
            self.ctx.barrier_dispatch(&enc);

            if sandwich {
                enc.setComputePipelineState(&self.p_post_norm_res_batch);
                self.ctx.bind_buf(&self.b_hidden, 0, 0);
                self.ctx.bind_buf(&self.b_residual_tmp, 0, 1);
                self.ctx.bind_addr(lw.post_feedforward_layernorm, 2);
                self.ctx.bind_buf(&self.b_args_post_norm, 0, 3);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(&enc);
            }

            // Capture DFlash2 5-layer hidden tap right after layer `l` completes (exact `hidden_states[l+1]`)!
            if !multi_slot && logits_mode != 4 {
                if let (Some(df), Some(taps_buf)) = (&self.dflash2, &self.b_df_taps) {
                    if let Some(tap_slot) = df.cfg.target_layer_ids.iter().position(|&tid| tid == l) {
                        let tap_off = (tap_slot * 64) as u64;
                        unsafe {
                            let ptr = (self.b_tap_args.contents().as_ptr() as *mut u8).add(tap_slot * 64)
                                as *mut DenseTapArgs;
                            *ptr = DenseTapArgs {
                                b: b as u32,
                                tap_slot: tap_slot as u32,
                                h: h as u32,
                                pad: 0,
                            };
                        }
                        enc.setComputePipelineState(&self.p_copy_tap_batch);
                        self.ctx.bind_buf(&self.b_hidden, 0, 0);
                        self.ctx.bind_buf(taps_buf, 0, 1);
                        self.ctx.bind_buf(&self.b_tap_args, tap_off, 2);
                        enc.setArgumentTable(Some(&self.ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((h + 255) / 256, b, 1),
                            mtl_size(256, 1, 1),
                        );
                        self.ctx.barrier_dispatch(&enc);
                    }
                }
            }
        }

        if logits_mode == 1 {
            // Final norm on all B tokens, then lm_head on token (b - 1) -> self.logits
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(self.weights.final_norm, 1);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 3);
            self.ctx.bind_buf(&self.b_args_final_base, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            buf_slice_mut::<DenseLmArgs>(&self.lm_args, 1)[0] = DenseLmArgs {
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
                mtl_size((self.cfg.vocab_size + 15) / 16, 1, 1),
                mtl_size(128, 1, 1),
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
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(64, 1, 1));
        } else if logits_mode == 2 {
            // High-bandwidth BM=32 MMA LM head (~3-4 ms vs 40 ms scalar FP32!)
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(self.weights.final_norm, 1);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 3);
            self.ctx.bind_buf(if use_b16_mma { &self.b_args_final_raw } else { &self.b_args_final_base }, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            buf_slice_mut::<DenseLmArgs>(&self.lm_args, 1)[0] = DenseLmArgs {
                vocab_size: self.cfg.vocab_size as u32,
                b: b as u32,
            };
            if use_b16_mma {
                enc.setComputePipelineState(&self.p_q4_gemm_b16_mma);
                self.ctx.bind_addr(self.weights.lm_head.packed, 0);
                self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                self.ctx.bind_addr(dummy_addr, 2);
                self.ctx.bind_buf(&self.b_logits, 0, 3);
                self.ctx.bind_buf(&self.b_subset_args, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size((self.cfg.vocab_size + 31) / 32, 1, 1),
                    mtl_size(256, 1, 1),
                );
            } else {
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
            }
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
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, b, 1), mtl_size(64, 1, 1));
        } else if logits_mode == 3 {
            // Normalized hidden state output (raw float32 in b_x_scaled) — skips LM head completely.
            enc.setComputePipelineState(&self.p_rmsnorm_batch);
            self.ctx.bind_buf(&self.b_hidden, 0, 0);
            self.ctx.bind_addr(self.weights.final_norm, 1);
            self.ctx.bind_buf(&self.b_x_scaled, 0, 2);
            self.ctx.bind_buf(&self.b_x_gsum, 0, 3);
            self.ctx.bind_buf(&self.b_args_final_raw, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        } else if logits_mode == 4 {
            if let Some((_, _, _, _, tok_idx, vocab_ids)) = &tree_cfg {
                if !tok_idx.is_empty() && !vocab_ids.is_empty() {
                    enc.setComputePipelineState(&self.p_rmsnorm_batch);
                    self.ctx.bind_buf(&self.b_hidden, 0, 0);
                    self.ctx.bind_addr(self.weights.final_norm, 1);
                    self.ctx.bind_buf(&self.b_x_scaled, 0, 2);
                    self.ctx.bind_buf(&self.b_x_gsum, 0, 3);
                    self.ctx.bind_buf(&self.b_args_final_base, 0, 4);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(&enc);

                    buf_slice_mut::<DenseBatchArgs>(&self.b_subset_args, 1)[0] = DenseBatchArgs {
                        b: tok_idx.len() as u32,
                        start_pos: 0,
                        max_seq: 0,
                        m: vocab_ids.len() as u32,
                        k: 0,
                        add_residual: 0,
                        has_bias: 0,
                        eps: 0.0,
                        layer_flags: 0,
                        sliding_window: 0,
                    };
                    enc.setComputePipelineState(&self.p_lm_subset_batch);
                    self.ctx.bind_addr(self.weights.lm_head.packed, 0);
                    self.ctx.bind_buf(&self.b_x_scaled, 0, 1);
                    self.ctx.bind_buf(&self.b_x_gsum, 0, 2);
                    self.ctx.bind_buf(&self.b_subset_tok_idx, 0, 3);
                    self.ctx.bind_buf(&self.b_subset_vocab_ids, 0, 4);
                    self.ctx.bind_buf(&self.b_subset_logits, 0, 5);
                    self.ctx.bind_buf(&self.b_subset_args, 0, 6);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(vocab_ids.len(), tok_idx.len(), 1),
                        mtl_size(32, 1, 1),
                    );
                }
            }
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;

        if tree_cfg.is_none() && logits_mode != 2 && !multi_slot {
            let pos_before = self.pos;
            self.pos += b as u32;
            if let (Some(df), Some(taps_buf)) = (&mut self.dflash2, &self.b_df_taps) {
                df.commit(&mut self.ctx, taps_buf, b, pos_before)?;
            }
        }
        if logits_mode == 1 {
            let tok = buf_slice::<u32>(&self.argmax_id, 1)[0];
            let val = buf_slice::<f32>(&self.argmax_val, 1)[0];
            Ok(vec![(tok, val)])
        } else if logits_mode == 2 {
            let ids = buf_slice::<u32>(&self.argmax_id, b);
            let vals = buf_slice::<f32>(&self.argmax_val, b);
            Ok((0..b).map(|i| (ids[i], vals[i])).collect())
        } else {
            Ok(Vec::new())
        }
    }

    pub fn attach_vision_with_spec(
        &mut self,
        vision_path: &Path,
        spec: Option<&crate::model_spec::LlmVisionSpec>,
    ) -> Result<(), String> {
        let enc = crate::vision::VisionEncoder::load_with_spec(&mut self.ctx, vision_path, spec)?;
        if enc.cfg.out_hidden_size != self.cfg.hidden_size {
            return Err(format!(
                "Vision projector out_hidden_size={} != Dense hidden_size={}",
                enc.cfg.out_hidden_size, self.cfg.hidden_size
            ));
        }
        eprintln!(
            "[sinter] Attached Dense Vision encoder: {:.2} MB ({} layers, {}x{} patches, out={}) in {:.2}s",
            enc.total_weight_bytes as f64 / 1e6,
            enc.cfg.depth,
            enc.cfg.patch_size,
            enc.cfg.patch_size,
            enc.cfg.out_hidden_size,
            enc.load_seconds,
        );
        self.vision = Some(enc);
        Ok(())
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn encode_image_bytes(
        &mut self,
        bytes: &[u8],
        max_pixels: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let mut vis = self
            .vision
            .take()
            .ok_or_else(|| "Dense vision encoder is not loaded".to_string())?;
        let res = (|| {
            let pp = vis.preprocess_image_bytes(bytes, max_pixels)?;
            let embs = vis.encode_image(&mut self.ctx, &pp)?;
            Ok((pp.merged_h, pp.merged_w, embs))
        })();
        self.vision = Some(vis);
        res
    }

    pub fn prefill_tokens_multimodal(
        &mut self,
        tokens: &[u32],
        vis_embeds_by_pos: &[(usize, &[f32])],
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens_multimodal called with empty slice".into());
        }
        if (self.pos as usize) + tokens.len() > self.max_seq {
            return Err(format!(
                "Dense multimodal prefill {} + {} exceeds max_seq {}",
                self.pos,
                tokens.len(),
                self.max_seq
            ));
        }
        let mut last = (0u32, 0.0f32);
        let chunks: Vec<&[u32]> = tokens.chunks(DENSE_PREFILL_CHUNK).collect();
        let mut vis_cursor = 0usize;
        for (idx, ch) in chunks.iter().enumerate() {
            let c_start = idx * DENSE_PREFILL_CHUNK;
            let c_end = c_start + ch.len();
            let mut chunk_vis: Vec<(u32, &[f32])> = Vec::new();
            while vis_cursor < vis_embeds_by_pos.len() && vis_embeds_by_pos[vis_cursor].0 < c_end {
                let (gpos, emb) = vis_embeds_by_pos[vis_cursor];
                if gpos >= c_start {
                    chunk_vis.push(((gpos - c_start) as u32, emb));
                }
                vis_cursor += 1;
            }
            let is_last = idx + 1 == chunks.len();
            let mode = if compute_logits && is_last { 1 } else { 0 };
            let res = self.run_batch_forward_core(
                ch,
                mode,
                false,
                None,
                if chunk_vis.is_empty() { None } else { Some(&chunk_vis) },
            )?;
            if let Some(&r) = res.first() {
                last = r;
            }
        }
        Ok(last)
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<(u32, f32), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens called with empty slice".into());
        }
        if tokens.len() == 1 && compute_logits {
            return self.step_decode(tokens[0]);
        }
        let mut last = (0u32, 0.0f32);
        let chunks: Vec<&[u32]> = tokens.chunks(DENSE_PREFILL_CHUNK).collect();
        for (idx, ch) in chunks.iter().enumerate() {
            let is_last = idx + 1 == chunks.len();
            let mode = if compute_logits && is_last { 1 } else { 0 };
            let res = self.run_batch_forward(ch, mode)?;
            if let Some(&r) = res.first() {
                last = r;
            }
        }
        Ok(last)
    }

    /// Speculative linear batch verify (`1 <= B <= 4`) for lossless N-gram speculative decoding.
    /// Uses the 1-dispatch persistent multi-slot megakernel in causal mode (`pad0 = 1`) so every
    /// weight matrix is read ONCE across all B draft tokens (10x faster than staged matmuls on 30B!).
    pub fn verify_spec_batch(&mut self, tokens: &[u32]) -> Result<Vec<(u32, f32)>, String> {
        let b = tokens.len();
        if b == 0 || b > 4 {
            return self.run_batch_forward(tokens, 2);
        }
        if (self.pos as usize) + b > self.max_seq {
            return Err(format!(
                "verify_spec_batch length {} exceeds max_seq={}",
                (self.pos as usize) + b,
                self.max_seq
            ));
        }
        let mut token_ids = [0u32; DENSE_MAX_BATCH_SLOTS];
        token_ids[..b].copy_from_slice(tokens);
        {
            let metas =
                buf_slice_mut::<DenseMultiSlotMeta>(&self.b_multi_slot_meta, self.cfg.num_layers);
            for l in 0..self.cfg.num_layers {
                let kv = &self.kv_caches[l];
                let mut meta = DenseMultiSlotMeta {
                    k_caches: [0; DENSE_MAX_BATCH_SLOTS],
                    v_caches: [0; DENSE_MAX_BATCH_SLOTS],
                    slot_pos: [0; DENSE_MAX_BATCH_SLOTS],
                };
                for bi in 0..b {
                    meta.k_caches[bi] = kv.k_cache.gpuAddress();
                    meta.v_caches[bi] = kv.v_cache.gpuAddress();
                    meta.slot_pos[bi] = self.pos + bi as u32;
                }
                metas[l] = meta;
            }
        }
        buf_slice_mut::<GridBarrier>(&self.grid_bar, 1)[0] = GridBarrier::ZERO;
        buf_slice_mut::<DenseMultiSlotRunArgs>(&self.b_multi_slot_run_args, 1)[0] =
            DenseMultiSlotRunArgs {
                token_ids,
                b: b as u32,
                max_seq: self.max_seq as u32,
                num_layers: self.cfg.num_layers as u32,
                vocab_size: self.cfg.vocab_size as u32,
                eps: self.cfg.rms_norm_eps,
                pad0: 1, // causal_spec = true
            };

        let cb = self.decode_slot.begin(&self.ctx)?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or("Dense causal spec encoder failed")?;
        enc.setComputePipelineState(&self.p_persistent_multi_slot);
        self.ctx.bind_buf(&self.persist_layers, 0, 0);
        self.ctx.bind_buf(&self.b_multi_slot_meta, 0, 1);
        self.ctx.bind_buf(&self.b_multi_slot_scratch, 0, 2);
        self.ctx.bind_buf(&self.grid_bar, 0, 3);
        self.ctx.bind_buf(&self.b_multi_slot_run_args, 0, 4);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.decode_tgs, 1, 1),
            mtl_size(256, 1, 1),
        );
        enc.endEncoding();
        self.ctx.submit_and_wait4_fast(&cb)?;

        let ids = buf_slice::<u32>(&self.argmax_id, b);
        let vals = buf_slice::<f32>(&self.argmax_val, b);
        Ok((0..b).map(|i| (ids[i], vals[i])).collect())
    }

    /// Zero-copy commit for dense KV caches: advancing `pos` drops any rejected tail slots!
    pub fn commit_spec_batch(&mut self, num_accept: usize) {
        self.pos += num_accept as u32;
    }

    /// 1-pass speculative verification for an arbitrary prefix-closed verification tree (`1 <= B <= 16`)
    /// using Metal 4 hardware MMA (`B > 4`) + 16-bit bitmask tree GQA (`dense_gqa_tree`).
    /// Also captures DFlash2 5-layer hidden taps for all B nodes in the same dispatch!
    pub fn verify_spec_tree(
        &mut self,
        plan: &crate::trellis_spec::TreeVerifyPlan,
    ) -> Result<Vec<(u32, f32)>, String> {
        let b = plan.tokens.len();
        if b == 0 || b > DENSE_MAX_SPEC_B {
            return Err(format!("verify_spec_tree size {b} out of range 1..={DENSE_MAX_SPEC_B}"));
        }
        if (self.pos as usize) + b > self.max_seq {
            return Err(format!(
                "verify_spec_tree length {} exceeds max_seq={}",
                (self.pos as usize) + b,
                self.max_seq
            ));
        }
        if plan.is_linear {
            // Linear path: if DFlash2 is NOT attached and B <= 4, use 1-dispatch persistent megakernel;
            // otherwise use standard causal batch forward (captures DFlash2 taps + uses MMA for B > 4!).
            if self.dflash2.is_none() && b <= 4 {
                return self.verify_spec_batch(&plan.tokens);
            }
            return self.run_batch_forward_full(&plan.tokens, 2, false, None, false, None);
        }
        let prefix = self.pos as usize;
        let rope_pos: Vec<u32> = plan.depth.iter().map(|&d| (prefix + d) as u32).collect();
        let kv_pos: Vec<u32> = (0..b).map(|i| (prefix + i) as u32).collect();
        self.run_batch_forward_full(
            &plan.tokens,
            2,
            false,
            Some((prefix, &rope_pos, &kv_pos, &plan.ancestor_mask, &[], &[])),
            true,
            None,
        )
    }

    /// Commit accepted nodes from a verified `TreeVerifyPlan`:
    /// - Zero-copy fast path when `outcome.is_contiguous_prefix` (most linear steps!).
    /// - In-place GPU KV compaction (`dense_compact_kv_layer`, ~10 us) + tap compaction when a
    ///   secondary tree branch wins!
    /// - Commits accepted 5-layer hidden taps into DFlash2 sliding-window KV rings.
    pub fn commit_spec_tree(
        &mut self,
        outcome: &crate::trellis_spec::VerifiedTreeOutcome,
    ) -> Result<(), String> {
        let n_acc = outcome.accepted_slots.len();
        if n_acc == 0 {
            return Ok(());
        }
        let pos_before = self.pos;
        if !outcome.is_contiguous_prefix {
            // 1. In-place ascending KV cache compaction across all layers in ONE Metal 4 CB!
            let slots_u32: Vec<u32> = outcome.accepted_slots.iter().map(|&s| s as u32).collect();
            buf_slice_mut::<u32>(&self.b_compact_slots, n_acc).copy_from_slice(&slots_u32);
            buf_slice_mut::<DenseCompactKvArgs>(&self.b_compact_args, 1)[0] = DenseCompactKvArgs {
                prefix_len: pos_before,
                num_accept: n_acc as u32,
                max_seq: self.max_seq as u32,
                pad: 0,
            };
            let cb = self.ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("Dense compact KV encoder failed")?;
            enc.setComputePipelineState(&self.p_compact_kv_layer);
            for l in 0..self.cfg.num_layers {
                let kv = &self.kv_caches[l];
                self.ctx.bind_buf(&kv.k_cache, 0, 0);
                self.ctx.bind_buf(&kv.v_cache, 0, 1);
                self.ctx.bind_buf(&self.b_compact_slots, 0, 2);
                self.ctx.bind_buf(&self.b_compact_args, 0, 3);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(self.cfg.num_key_value_heads, 1, 1),
                    mtl_size(self.cfg.head_dim, 1, 1),
                );
            }
            enc.endEncoding();
            self.ctx.submit_and_wait4(&cb)?;

            // 2. Compact DFlash2 hidden taps in unified shared memory (ascending -> in-place safe!)
            if let Some(ref taps_buf) = self.b_df_taps {
                let row_elems = 5 * self.cfg.hidden_size;
                let max_slot = *outcome.accepted_slots.last().unwrap_or(&0);
                let taps = buf_slice_mut::<f32>(taps_buf, (max_slot + 1) * row_elems);
                for (dst_i, &src_i) in outcome.accepted_slots.iter().enumerate() {
                    if src_i != dst_i {
                        let src_off = src_i * row_elems;
                        let dst_off = dst_i * row_elems;
                        taps.copy_within(src_off..src_off + row_elems, dst_off);
                    }
                }
            }
        }

        if let (Some(df), Some(taps_buf)) = (&mut self.dflash2, &self.b_df_taps) {
            df.commit(&mut self.ctx, taps_buf, n_acc, pos_before)?;
        }
        self.pos += n_acc as u32;
        Ok(())
    }

    /// Lazily allocate per-slot KV cache buffers for continuous batching (`slot` in `0..DENSE_MAX_BATCH_SLOTS`).
    pub fn ensure_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= DENSE_MAX_BATCH_SLOTS {
            return Err(format!("Dense batch slot {slot} exceeds max {DENSE_MAX_BATCH_SLOTS}"));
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
            caches.push(DenseKvCache {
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
        if slot == 0 {
            self.pos
        } else {
            self.extra_slot_pos[slot]
        }
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if slot == 0 {
            self.pos = 0;
        } else if slot < DENSE_MAX_BATCH_SLOTS {
            self.extra_slot_pos[slot] = 0;
        }
    }

    fn swap_extra_slot(&mut self, slot: usize) {
        debug_assert!(slot > 0 && slot < DENSE_MAX_BATCH_SLOTS);
        let extra = self.extra_kv_slots[slot - 1]
            .as_mut()
            .expect("extra slot must be allocated before swap");
        std::mem::swap(&mut self.kv_caches, extra);
        std::mem::swap(&mut self.pos, &mut self.extra_slot_pos[slot]);
    }

    pub fn snapshot_slot(&mut self, slot: usize, tokens: Vec<u32>) -> StateSnapshot {
        if slot == 0 {
            return self.snapshot_state(tokens);
        }
        self.swap_extra_slot(slot);
        let snap = self.snapshot_state(tokens);
        self.swap_extra_slot(slot);
        snap
    }

    pub fn restore_slot(&mut self, slot: usize, snap: &StateSnapshot) -> Result<(), String> {
        self.ensure_slot(slot)?;
        if slot == 0 {
            self.restore_state(snap);
            return Ok(());
        }
        self.swap_extra_slot(slot);
        self.restore_state(snap);
        self.swap_extra_slot(slot);
        Ok(())
    }

    /// Prefill tokens into any batch slot (`0..DENSE_MAX_BATCH_SLOTS`).
    /// When `compute_logits` is true, the final token's logits are placed in `self.logits_slice()`.
    pub fn prefill_tokens_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens_slot called with empty slice".into());
        }
        self.ensure_slot(slot)?;
        if slot == 0 {
            return self.prefill_tokens(tokens, compute_logits);
        }
        if tokens.len() == 1 && compute_logits {
            let res = self.step_decode_multi_slot(&[(slot, tokens[0])])?;
            let v = self.cfg.vocab_size;
            let src = buf_slice::<f32>(&self.b_logits, v).to_vec();
            buf_slice_mut::<f32>(&self.logits, v).copy_from_slice(&src);
            return Ok(res[0]);
        }
        self.swap_extra_slot(slot);
        let mut last = (0u32, 0.0f32);
        let chunks: Vec<&[u32]> = tokens.chunks(DENSE_PREFILL_CHUNK).collect();
        let mut err: Option<String> = None;
        for (idx, ch) in chunks.iter().enumerate() {
            let is_last = idx + 1 == chunks.len();
            let mode = if compute_logits && is_last { 1 } else { 0 };
            match self.run_batch_forward(ch, mode) {
                Ok(res) => {
                    if let Some(&r) = res.first() {
                        last = r;
                    }
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        self.swap_extra_slot(slot);
        if let Some(e) = err {
            return Err(e);
        }
        Ok(last)
    }

    /// True single-pass GPU-batched continuous decode across `1..=4` independent sequences/KV slots.
    /// Reads every model weight matrix ONCE per step for all active sequences; per-slot logits
    /// are available via `self.batch_logits_slice(i)`.
    pub fn step_decode_multi_slot(&mut self, active: &[(usize, u32)]) -> Result<Vec<(u32, f32)>, String> {
        let b = active.len();
        if b == 0 || b > DENSE_MAX_BATCH_SLOTS {
            return Err(format!("step_decode_multi_slot batch size {b} must be in 1..={DENSE_MAX_BATCH_SLOTS}"));
        }
        let mut token_ids = [0u32; DENSE_MAX_BATCH_SLOTS];
        for (bi, &(slot, tok)) in active.iter().enumerate() {
            self.ensure_slot(slot)?;
            let pos = self.slot_pos(slot) as usize;
            if pos >= self.max_seq {
                return Err(format!("Slot {slot} sequence exceeded max_seq={}", self.max_seq));
            }
            token_ids[bi] = tok;
        }

        // Write tightly packed per-layer multi-slot KV pointers and current sequence positions
        {
            let metas = buf_slice_mut::<DenseMultiSlotMeta>(&self.b_multi_slot_meta, self.cfg.num_layers);
            for l in 0..self.cfg.num_layers {
                let mut meta = DenseMultiSlotMeta {
                    k_caches: [0; DENSE_MAX_BATCH_SLOTS],
                    v_caches: [0; DENSE_MAX_BATCH_SLOTS],
                    slot_pos: [0; DENSE_MAX_BATCH_SLOTS],
                };
                for (bi, &(slot, _)) in active.iter().enumerate() {
                    let kv = if slot == 0 {
                        &self.kv_caches[l]
                    } else {
                        let extra = self
                            .extra_kv_slots
                            .get(slot - 1)
                            .and_then(|s| s.as_ref())
                            .ok_or_else(|| format!("unallocated dense extra KV slot {slot}"))?;
                        &extra[l]
                    };
                    meta.k_caches[bi] = kv.k_cache.gpuAddress();
                    meta.v_caches[bi] = kv.v_cache.gpuAddress();
                    meta.slot_pos[bi] = self.slot_pos(slot);
                }
                metas[l] = meta;
            }
        }

        if b <= 4 {
            buf_slice_mut::<GridBarrier>(&self.grid_bar, 1)[0] = GridBarrier::ZERO;
            buf_slice_mut::<DenseMultiSlotRunArgs>(&self.b_multi_slot_run_args, 1)[0] = DenseMultiSlotRunArgs {
                token_ids,
                b: b as u32,
                max_seq: self.max_seq as u32,
                num_layers: self.cfg.num_layers as u32,
                vocab_size: self.cfg.vocab_size as u32,
                eps: self.cfg.rms_norm_eps,
                pad0: 0,
            };

            // 1-DISPATCH persistent all-layer multi-slot megakernel (embedding + all layers + LM head + argmax)!
            let cb = self.decode_slot.begin(&self.ctx)?;
            let enc = cb
                .computeCommandEncoder()
                .ok_or("Dense multi-slot encoder failed")?;
            enc.setComputePipelineState(&self.p_persistent_multi_slot);
            self.ctx.bind_buf(&self.persist_layers, 0, 0);
            self.ctx.bind_buf(&self.b_multi_slot_meta, 0, 1);
            self.ctx.bind_buf(&self.b_multi_slot_scratch, 0, 2);
            self.ctx.bind_buf(&self.grid_bar, 0, 3);
            self.ctx.bind_buf(&self.b_multi_slot_run_args, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(self.decode_tgs, 1, 1),
                mtl_size(256, 1, 1),
            );
            enc.endEncoding();
            self.ctx.submit_and_wait4_fast(&cb)?;
        } else {
            // B = 5..=8: standalone MMA + multi-slot GQA path (zero register/TG-SRAM spill)
            self.run_batch_forward_inner(&token_ids[..b], 2, true)?;
        }

        for &(slot, _) in active {
            if slot == 0 {
                self.pos += 1;
            } else {
                self.extra_slot_pos[slot] += 1;
            }
        }
        let ids = buf_slice::<u32>(&self.argmax_id, b);
        let vals = buf_slice::<f32>(&self.argmax_val, b);
        Ok((0..b).map(|i| (ids[i], vals[i])).collect())
    }

    pub fn xray_dense(&mut self) -> Result<(), String> {
        self.reset_state();
        // Warm up GPU clocks (~50 ms) before X-ray profiling so DVFS is at peak frequency
        for i in 0..20u32 {
            self.step_decode(10 + (i % 50))?;
        }
        self.reset_state();
        for &tok in &[10u32, 20, 30, 40, 50] {
            self.step_decode(tok)?;
        }
        let measure_p = |eng: &mut DenseEngine, num_tgs: usize, mask: u32, sep_lm: bool| -> Result<f64, String> {
            const LM_TGS: usize = 512;
            buf_slice_mut::<DenseLmArgs>(&eng.lm_args, 1)[0] = DenseLmArgs {
                vocab_size: eng.cfg.vocab_size as u32,
                b: 1,
            };
            buf_slice_mut::<DenseLmArgs>(&eng.lm_final_args, 1)[0] = DenseLmArgs {
                vocab_size: eng.cfg.vocab_size as u32,
                b: LM_TGS as u32,
            };
            let mut ts = Vec::with_capacity(20);
            for i in 0..25 {
                buf_slice_mut::<GridBarrier>(&eng.grid_bar, 1)[0] = GridBarrier::ZERO;
                buf_slice_mut::<DenseRunArgs>(&eng.run_args, 1)[0] = DenseRunArgs {
                    token_id: 50,
                    pos: 5,
                    max_seq: eng.max_seq as u32,
                    num_layers: eng.cfg.num_layers as u32,
                    eps: eng.cfg.rms_norm_eps,
                    stage_mask: mask,
                    vocab_size: eng.cfg.vocab_size as u32,
                    num_steps: 1,
                    eos0: u32::MAX,
                    eos1: u32::MAX,
                    eos2: u32::MAX,
                    pad0: 0,
                };
                let cb = eng.ctx.new_command_buffer4()?;
                let enc = cb.computeCommandEncoder().ok_or("enc")?;
                enc.setComputePipelineState(&eng.p_persistent);
                eng.ctx.bind_buf(&eng.persist_layers, 0, 0);
                eng.ctx.bind_buf(&eng.persist_scratch, 0, 1);
                eng.ctx.bind_buf(&eng.grid_bar, 0, 2);
                eng.ctx.bind_buf(&eng.run_args, 0, 3);
                enc.setArgumentTable(Some(&eng.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
                if sep_lm {
                    eng.ctx.barrier_dispatch(&enc);
                    enc.setComputePipelineState(&eng.p_lm_argmax_b1);
                    eng.ctx.bind_addr(eng.weights.lm_head.packed, 0);
                    eng.ctx.bind_buf(&eng.final_scaled, 0, 1);
                    eng.ctx.bind_buf(&eng.final_gsum, 0, 2);
                    eng.ctx.bind_buf(&eng.logits, 0, 3);
                    eng.ctx.bind_buf(&eng.argmax_part_val, 0, 4);
                    eng.ctx.bind_buf(&eng.argmax_part_idx, 0, 5);
                    eng.ctx.bind_buf(&eng.lm_args, 0, 6);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(LM_TGS, 1, 1), mtl_size(128, 1, 1));
                    eng.ctx.barrier_dispatch(&enc);
                    enc.setComputePipelineState(&eng.p_argmax_final_n);
                    eng.ctx.bind_buf(&eng.argmax_part_val, 0, 0);
                    eng.ctx.bind_buf(&eng.argmax_part_idx, 0, 1);
                    eng.ctx.bind_buf(&eng.argmax_id, 0, 2);
                    eng.ctx.bind_buf(&eng.argmax_val, 0, 3);
                    eng.ctx.bind_buf(&eng.lm_final_args, 0, 4);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
                }
                enc.endEncoding();
                let t0 = Instant::now();
                eng.ctx.submit_and_wait4_fast(&cb)?;
                if i >= 5 {
                    ts.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            Ok(ts[ts.len() / 2])
        };

        let tgs = self.optimal_dense_tgs();
        let t_bar  = measure_p(self, tgs, 0x00, false)?;
        let t_a    = measure_p(self, tgs, 0x01, false)?;
        let t_ab   = measure_p(self, tgs, 0x03, false)?;
        let t_abc  = measure_p(self, tgs, 0x07, false)?;
        let t_abcd = measure_p(self, tgs, 0x0F, false)?;
        let t_all  = measure_p(self, tgs, 0x1F, false)?;
        let t_1d   = measure_p(self, tgs, 0x3F, false)?;
        let t_3d   = measure_p(self, tgs, 0x1F, true)?;
        println!("=== Dense Persistent X-Ray: {} ({tgs} TGs) ===", self.cfg.summary_line());
        println!("  Barriers only:     {:6.3} ms", t_bar);
        println!("  + Stage A QKV:     {:6.3} ms", t_a - t_bar);
        println!("  + Stage B GQA:     {:6.3} ms", t_ab - t_a);
        println!("  + Stage C O-proj:  {:6.3} ms", t_abc - t_ab);
        println!("  + Stage D Gate+Up: {:6.3} ms", t_abcd - t_abc);
        println!("  + Stage E Down:    {:6.3} ms", t_all - t_abcd);
        println!("  + Fused LM+Argmax: {:6.3} ms => 1-DISPATCH TOTAL: {:6.3} ms ({:.1} tok/s)", t_1d - t_all, t_1d, 1000.0 / t_1d);
        println!("  + Sep 512-TG LM:   {:6.3} ms => 3-DISPATCH TOTAL: {:6.3} ms ({:.1} tok/s)", t_3d - t_all, t_3d, 1000.0 / t_3d);
        for nt in [30usize, 48, 56, 60, 64, 80, 96, 112] {
            let tb = measure_p(self, nt, 0x00, false)?;
            let t1 = measure_p(self, nt, 0x3F, false)?;
            // Pure GPU burst (32 steps in 1 dispatch -> eliminates host submit jitter!)
            let mut bts = Vec::with_capacity(5);
            for _ in 0..5 {
                buf_slice_mut::<GridBarrier>(&self.grid_bar, 1)[0] = GridBarrier::ZERO;
                buf_slice_mut::<u32>(&self.burst_count, 1)[0] = 0;
                let bnext = buf_slice_mut::<u32>(&self.burst_next_tok, 2);
                bnext[0] = 0; bnext[1] = 0;
                buf_slice_mut::<DenseRunArgs>(&self.run_args, 1)[0] = DenseRunArgs {
                    token_id: 50,
                    pos: 5,
                    max_seq: self.max_seq as u32,
                    num_layers: self.cfg.num_layers as u32,
                    eps: self.cfg.rms_norm_eps,
                    stage_mask: 0x3F,
                    vocab_size: self.cfg.vocab_size as u32,
                    num_steps: 32,
                    eos0: u32::MAX,
                    eos1: u32::MAX,
                    eos2: u32::MAX,
                    pad0: 0,
                };
                let cb = self.ctx.new_command_buffer4()?;
                let enc = cb.computeCommandEncoder().ok_or("enc")?;
                enc.setComputePipelineState(&self.p_persistent);
                self.ctx.bind_buf(&self.persist_layers, 0, 0);
                self.ctx.bind_buf(&self.persist_scratch, 0, 1);
                self.ctx.bind_buf(&self.grid_bar, 0, 2);
                self.ctx.bind_buf(&self.run_args, 0, 3);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(nt, 1, 1), mtl_size(256, 1, 1));
                enc.endEncoding();
                let t0 = Instant::now();
                self.ctx.submit_and_wait4_fast(&cb)?;
                bts.push(t0.elapsed().as_secs_f64() * 1000.0 / 32.0);
            }
            bts.sort_by(|a, b| a.total_cmp(b));
            let tb32 = bts[bts.len() / 2];
            println!(
                "  TG sweep {:3} TGs:  bar={:5.3} ms | 1-step={:5.3} ms ({:5.1} tok/s) | burst32={:5.3} ms ({:5.1} tok/s)",
                nt, tb, t1, 1000.0 / t1, tb32, 1000.0 / tb32
            );
        }
        Ok(())
    }

    pub fn logits_slice(&self) -> &[f32] {
        buf_slice::<f32>(&self.logits, self.cfg.vocab_size)
    }

    pub fn spec_logits_slice(&self, b_idx: usize) -> &[f32] {
        let v = self.cfg.vocab_size;
        let max_b = DENSE_MAX_SPEC_B.max(DENSE_MAX_BATCH_SLOTS);
        let all = buf_slice::<f32>(&self.b_logits, max_b * v);
        &all[b_idx * v..(b_idx + 1) * v]
    }

    pub fn batch_logits_slice(&self, b_idx: usize) -> &[f32] {
        self.spec_logits_slice(b_idx)
    }

    /// Compute an L2-normalized last-token hidden-state embedding without touching `lm_head`.
    pub fn embed_tokens(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("embed_tokens called with empty token slice".into());
        }
        if tokens.len() > self.max_seq {
            return Err(format!(
                "embed_tokens length {} exceeds max_seq={}",
                tokens.len(),
                self.max_seq
            ));
        }
        self.reset_state();
        let chunks: Vec<&[u32]> = tokens.chunks(DENSE_PREFILL_CHUNK).collect();
        let last_i = chunks.len() - 1;
        for (idx, chunk) in chunks.iter().enumerate() {
            let mode = if idx == last_i { 3 } else { 0 };
            self.run_batch_forward_core(chunk, mode, false, None, None)?;
        }
        let last_b = chunks[last_i].len();
        let h = self.cfg.hidden_size;
        let all = buf_slice::<f32>(&self.b_x_scaled, last_b * h);
        let mut out = all[(last_b - 1) * h..last_b * h].to_vec();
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
                    "embed_tokens_batch input {i} len {} exceeds max_seq={}",
                    seq.len(),
                    self.max_seq
                ));
            }
        }
        let pack_cap = self.max_seq.min(DENSE_PREFILL_CHUNK);
        let (batches, oversized) = crate::compact::pack_embed_batches(inputs, pack_cap);
        let h = self.cfg.hidden_size;
        let mut results = vec![Vec::new(); inputs.len()];

        for batch in batches {
            if batch.endpoints.len() == 1 {
                let (orig_idx, _) = batch.endpoints[0];
                results[orig_idx] = self.embed_tokens(&inputs[orig_idx])?;
                continue;
            }
            self.reset_state();
            self.run_batch_forward_core(
                &batch.tokens,
                3,
                false,
                Some((
                    0,
                    &batch.rope_pos,
                    &batch.kv_pos,
                    &batch.branch_start,
                    &[],
                    &[],
                )),
                None,
            )?;
            let all = buf_slice::<f32>(&self.b_x_scaled, batch.tokens.len() * h);
            for (orig_idx, end_tok) in batch.endpoints {
                let mut v = all[end_tok * h..(end_tok + 1) * h].to_vec();
                crate::compact::normalize_l2_in_place(&mut v);
                results[orig_idx] = v;
            }
        }
        for idx in oversized {
            results[idx] = self.embed_tokens(&inputs[idx])?;
        }
        self.pos = 0;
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
            return Err("yes_ids and no_ids must be non-empty".into());
        }
        let vocab_subset: Vec<u32> = yes_ids.iter().chain(no_ids.iter()).copied().collect();
        let k_vocab = vocab_subset.len();
        if k_vocab > 256 {
            return Err(format!("vocab subset {k_vocab} exceeds max 256"));
        }
        let local_yes: Vec<u32> = (0..yes_ids.len() as u32).collect();
        let local_no: Vec<u32> = (yes_ids.len() as u32..k_vocab as u32).collect();
        let pack_cap = self.max_seq.saturating_sub(prefix_len).min(DENSE_PREFILL_CHUNK);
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
                // Single long candidate exceeds one packed chunk: run multi-chunk tree pass
                // reading subset LM head only on its final token.
                let cand = suffixes[i];
                if prefix_len + cand.len() > self.max_seq {
                    return Err(format!(
                        "Score candidate {i} total len {} exceeds max_seq {}",
                        prefix_len + cand.len(),
                        self.max_seq
                    ));
                }
                let chunks: Vec<&[u32]> = cand.chunks(DENSE_PREFILL_CHUNK).collect();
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
                    let mode = if is_last { 4 } else { 0 };
                    self.run_batch_forward_core(
                        chunk,
                        mode,
                        false,
                        Some((
                            prefix_len,
                            &rope_pos,
                            &kv_pos,
                            &branch_start,
                            &tok_idx,
                            &vocab_subset,
                        )),
                        None,
                    )?;
                    offset += chunk.len();
                }
                let sub_logits = buf_slice::<f32>(&self.b_subset_logits, k_vocab);
                scores[i] = crate::compact::score_yes_no_logits(sub_logits, &local_yes, &local_no);
                i += 1;
                continue;
            }

            // Pack as many candidates as fit cleanly into [0..pack_cap].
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

            self.run_batch_forward_core(
                &pack_toks,
                4,
                false,
                Some((
                    prefix_len,
                    &rope_pos,
                    &kv_pos,
                    &branch_start,
                    &tok_idx,
                    &vocab_subset,
                )),
                None,
            )?;
            let n_packed = pack_cand_indices.len();
            let sub_logits = buf_slice::<f32>(&self.b_subset_logits, n_packed * k_vocab);
            for (local_m, &orig_idx) in pack_cand_indices.iter().enumerate() {
                let slice = &sub_logits[local_m * k_vocab..(local_m + 1) * k_vocab];
                scores[orig_idx] =
                    crate::compact::score_yes_no_logits(slice, &local_yes, &local_no);
            }
        }
        self.pos = prefix_len as u32;
        Ok(scores)
    }

    /// Slot-aware wrapper for `score_tree_candidates_loaded`.
    pub fn score_tree_candidates_slot(
        &mut self,
        slot: usize,
        prefix_len: usize,
        suffixes: &[&[u32]],
        yes_ids: &[u32],
        no_ids: &[u32],
    ) -> Result<Vec<f32>, String> {
        self.ensure_slot(slot)?;
        if slot == 0 {
            return self.score_tree_candidates_loaded(prefix_len, suffixes, yes_ids, no_ids);
        }
        self.swap_extra_slot(slot);
        let res = self.score_tree_candidates_loaded(prefix_len, suffixes, yes_ids, no_ids);
        self.swap_extra_slot(slot);
        res
    }

    /// Freshly prefill `prefix_tokens` (if non-empty) and score all candidates in a packed tree pass.
    pub fn score_tree_candidates(
        &mut self,
        prefix_tokens: &[u32],
        suffixes: &[&[u32]],
        yes_ids: &[u32],
        no_ids: &[u32],
    ) -> Result<(Vec<f32>, usize), String> {
        self.reset_state();
        if !prefix_tokens.is_empty() {
            self.prefill_tokens(prefix_tokens, false)?;
        }
        let scores =
            self.score_tree_candidates_loaded(prefix_tokens.len(), suffixes, yes_ids, no_ids)?;
        Ok((scores, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compact::{build_score_token_batch, cosine_similarity, score_yes_no_logits, YesNoTokenIds};
    use crate::tokenizer::{ChatFormat, QwenTokenizer};

    fn find_cached_qwen3_06b() -> Option<std::path::PathBuf> {
        let home = std::env::var_os("HOME")?;
        let base = std::path::PathBuf::from(home)
            .join(".cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots");
        let entries = std::fs::read_dir(base).ok()?;
        for ent in entries.flatten() {
            let p = ent.path();
            if p.join("config.json").is_file() && p.join("tokenizer.json").is_file() {
                return Some(p);
            }
        }
        None
    }

    #[test]
    fn metal_tree_score_matches_serial_and_embeddings_rank_semantic_similarity() {
        let Some(model_dir) = find_cached_qwen3_06b() else {
            eprintln!("Skipping Metal Dense live weight test: Qwen3-0.6B-4bit not in HF cache");
            return;
        };
        let tok = QwenTokenizer::load(&model_dir).expect("load tokenizer");
        let yn = YesNoTokenIds::from_tokenizer(&tok).expect("yes/no ids");
        // Use explicit FP16 KV so host ~/.config/sinter/models/qwen3-*.toml (e.g. kv_mode="int8")
        // does not perturb the 1e-2 serial-vs-tree parity test on 0.6B weights.
        let mut eng = DenseEngine::load_hermetic_fp16(&model_dir, 2048).expect("load DenseEngine");

        let batch = build_score_token_batch(
            ChatFormat::QwenChatMl,
            &tok,
            "Do we need to preserve .bin weights under data/?",
            None,
            vec![
                ("d0".into(), "Rule: Never touch .bin files under data/.".into()),
                ("d1".into(), "We painted the CSS navigation bar blue.".into()),
                ("d2".into(), "Leave binary artifacts untouched during cleanup.".into()),
                ("d3".into(), "Cargo tests passed for HTTP headers.".into()),
            ],
        )
        .expect("build score batch");

        let mut serial_scores = Vec::new();
        for cand in &batch.candidates {
            eng.reset_state();
            if !batch.shared_prefix.is_empty() {
                eng.prefill_tokens(&batch.shared_prefix, false).unwrap();
            }
            eng.prefill_tokens(&cand.suffix_tokens, true).unwrap();
            serial_scores.push(score_yes_no_logits(eng.logits_slice(), &yn.yes_ids, &yn.no_ids));
        }

        let suffix_refs: Vec<&[u32]> = batch
            .candidates
            .iter()
            .map(|c| c.suffix_tokens.as_slice())
            .collect();
        let (tree_scores, _) = eng
            .score_tree_candidates(&batch.shared_prefix, &suffix_refs, &yn.yes_ids, &yn.no_ids)
            .expect("score_tree_candidates");
        assert_eq!(serial_scores.len(), tree_scores.len());
        let mut isolated_tree_scores = Vec::new();
        for sref in &suffix_refs {
            let (one, _) = eng
                .score_tree_candidates(&batch.shared_prefix, &[*sref], &yn.yes_ids, &yn.no_ids)
                .unwrap();
            isolated_tree_scores.push(one[0]);
        }
        eprintln!(
            "Dense parity check: serial={serial_scores:?} isolated_tree={isolated_tree_scores:?} packed_tree={tree_scores:?}"
        );
        for (i, (&s, &t)) in isolated_tree_scores.iter().zip(&tree_scores).enumerate() {
            assert!(
                (s - t).abs() < 1e-3,
                "candidate {i} isolated vs packed tree mismatch: isolated={s} packed={t}"
            );
        }
        for (i, (&s, &t)) in serial_scores.iter().zip(&tree_scores).enumerate() {
            assert!(
                (s - t).abs() < 1e-2,
                "candidate {i} tree vs serial mismatch: serial={s} tree={t}"
            );
        }

        // Verify normalized hidden-state embeddings & semantic ordering.
        let t_q = tok.encode("keep binary files untouched").unwrap();
        let t_rel = tok.encode("do not modify .bin weight artifacts").unwrap();
        let t_irr = tok.encode("banana smoothie breakfast recipe").unwrap();
        let e_q = eng.embed_tokens(&t_q).unwrap();
        let e_rel = eng.embed_tokens(&t_rel).unwrap();
        let e_irr = eng.embed_tokens(&t_irr).unwrap();
        let norm_q: f32 = e_q.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_q - 1.0).abs() < 1e-3, "expected unit norm, got {norm_q}");
        let sim_rel = cosine_similarity(&e_q, &e_rel);
        let sim_irr = cosine_similarity(&e_q, &e_irr);
        assert!(
            sim_rel > sim_irr,
            "expected related embedding similarity ({sim_rel}) > unrelated ({sim_irr})"
        );

        let batch_embs = eng
            .embed_tokens_batch(&[t_q, t_rel, t_irr])
            .expect("embed_tokens_batch");
        assert_eq!(batch_embs.len(), 3);
        for (idx, (serial, batched)) in [e_q, e_rel, e_irr].iter().zip(&batch_embs).enumerate() {
            let max_diff = serial
                .iter()
                .zip(batched)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "embed_tokens_batch[{idx}] diverged from serial embed_tokens: max_diff={max_diff}"
            );
        }
    }
}
