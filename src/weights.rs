use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4CommandBuffer, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTLAllocation, MTLBuffer,
    MTLResidencySet,
};
use serde_json::Value;

use crate::config::ModelConfig;
use crate::metal4::{buf_slice_mut, mtl_size, Metal4Context};

pub const DEFAULT_MODEL_REPO: &str = "mlx-community/Qwen3.6-35B-A3B-4bit";
pub const DEFAULT_MTP_REPO: &str = "mlx-community/Qwen3.6-35B-A3B-MTP-4bit";

const PACK_SHADER: &str = include_str!("../shaders/pack.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct PackQ4Args {
    total_rows: u32,
    k: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct QWeight {
    pub packed: u64,
    pub m: u32,
    #[allow(dead_code)]
    pub k: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct DeltaNetWeights {
    pub in_proj_qkv: QWeight,
    pub in_proj_z: QWeight,
    pub in_proj_a: QWeight,
    pub in_proj_b: QWeight,
    pub conv1d_w: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub out_proj: QWeight,
}

#[derive(Debug, Clone, Copy)]
pub struct FullAttnWeights {
    pub q_proj: QWeight,
    pub k_proj: QWeight,
    pub v_proj: QWeight,
    pub q_norm: u64,
    pub k_norm: u64,
    pub o_proj: QWeight,
}

#[derive(Debug, Clone, Copy)]
pub enum AttnWeights {
    Linear(DeltaNetWeights),
    Full(FullAttnWeights),
}

#[derive(Debug, Clone, Copy)]
pub struct MoeWeights {
    /// Fused 257-row Q8 packed buffer: rows 0..255 = router gate, row 256 = shared_expert_gate.
    /// Row stride = 2176 bytes (128 B bfloat2(s,b) + 2048 B uint8 weights).
    pub router_p: u64,
    /// Interleaved [gate_row, up_row] for 256 routed experts: stride = 2304 B per (eid, row).
    pub switch_gate_up: QWeight,
    /// Packed 1-buffer Q4 for 256 routed experts down_proj: stride = 288 B per (eid, row).
    pub switch_down: QWeight,
    /// Interleaved [gate_row, up_row] for shared expert: stride = 2304 B per row.
    pub shared_gate_up: QWeight,
    /// Packed 1-buffer Q4 for shared expert down_proj: stride = 288 B per row.
    pub shared_down: QWeight,
}

#[derive(Debug, Clone, Copy)]
pub struct LayerWeights {
    pub input_layernorm: u64,
    pub post_attention_layernorm: u64,
    pub attn: AttnWeights,
    pub mlp: MoeWeights,
}

pub struct Qwen36Weights {
    #[allow(dead_code)]
    private_buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub total_weight_bytes: u64,
    pub load_seconds: f64,
    pub embed_tokens: QWeight,
    pub final_norm: u64,
    pub lm_head: QWeight,
    pub layers: Vec<LayerWeights>,
}

struct TensorEntry {
    gpu_addr: u64,
    cpu_ptr: *const u8,
    dtype: String,
    shape: Vec<usize>,
    byte_len: usize,
}

struct SendPtr(*mut u8);
unsafe impl Send for SendPtr {}

fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn packed_q4_bytes(total_rows: usize, k: usize) -> usize {
    total_rows * (k / 64) * 36
}

fn packed_q8_bytes(total_rows: usize, k: usize) -> usize {
    total_rows * (k / 64) * 68
}

fn packed_quant_bytes(total_rows: usize, k: usize, bits: usize) -> usize {
    if bits == 8 {
        packed_q8_bytes(total_rows, k)
    } else {
        packed_q4_bytes(total_rows, k)
    }
}

fn packed_q3_bytes(total_rows: usize, k: usize) -> usize {
    total_rows * (k / 64) * 28
}

fn require_tensor<'a>(
    map: &'a HashMap<String, TensorEntry>,
    name: &str,
    expected_dtype: &str,
    expected_shape: &[usize],
) -> Result<&'a TensorEntry, String> {
    let t = map
        .get(name)
        .ok_or_else(|| format!("Missing required tensor: {name}"))?;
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

struct RawQ4 {
    w: u64,
    s: u64,
    b: u64,
    total_rows: usize,
    m: u32,
    k: u32,
}

fn find_q4(
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    m: usize,
    k: usize,
    bits: usize,
) -> Result<RawQ4, String> {
    let w_cols = (k * bits) / 32;
    let w = require_tensor(map, &format!("{prefix}.weight"), "U32", &[m, w_cols])?;
    let s = require_tensor(map, &format!("{prefix}.scales"), "BF16", &[m, k / 64])?;
    let b = require_tensor(map, &format!("{prefix}.biases"), "BF16", &[m, k / 64])?;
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
    e: usize,
    m: usize,
    k: usize,
    bits: usize,
) -> Result<RawQ4, String> {
    let w_cols = (k * bits) / 32;
    let w = require_tensor(map, &format!("{prefix}.weight"), "U32", &[e, m, w_cols])?;
    let s = require_tensor(map, &format!("{prefix}.scales"), "BF16", &[e, m, k / 64])?;
    let b = require_tensor(map, &format!("{prefix}.biases"), "BF16", &[e, m, k / 64])?;
    Ok(RawQ4 {
        w: w.gpu_addr,
        s: s.gpu_addr,
        b: b.gpu_addr,
        total_rows: e * m,
        m: m as u32,
        k: k as u32,
    })
}

struct RawQ8 {
    w: u64,
    s: u64,
    b: u64,
}

fn find_q8(
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    m: usize,
    k: usize,
) -> Result<RawQ8, String> {
    let w = require_tensor(map, &format!("{prefix}.weight"), "U32", &[m, k / 4])?;
    let s = require_tensor(map, &format!("{prefix}.scales"), "BF16", &[m, k / 64])?;
    let b = require_tensor(map, &format!("{prefix}.biases"), "BF16", &[m, k / 64])?;
    Ok(RawQ8 {
        w: w.gpu_addr,
        s: s.gpu_addr,
        b: b.gpu_addr,
    })
}

#[allow(dead_code)]
enum PackJob {
    Q4 {
        w: u64,
        s: u64,
        b: u64,
        dst_arena: usize,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    Q8 {
        w: u64,
        s: u64,
        b: u64,
        dst_arena: usize,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    Q3 {
        w: u64,
        s: u64,
        b: u64,
        dst_arena: usize,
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
        dst_arena: usize,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    Q8GateUp {
        gw: u64,
        gs: u64,
        gb: u64,
        uw: u64,
        us: u64,
        ub: u64,
        dst_arena: usize,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    Q3GateUp {
        gw: u64,
        gs: u64,
        gb: u64,
        uw: u64,
        us: u64,
        ub: u64,
        dst_arena: usize,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    Q8Router {
        gw: u64,
        gs: u64,
        gb: u64,
        shw: u64,
        shs: u64,
        shb: u64,
        dst_arena: usize,
        dst_off: usize,
        total_rows: u32,
        k: u32,
    },
    RawCopy {
        src: u64,
        dst_arena: usize,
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
            jobs: Vec::with_capacity(600),
        }
    }

    fn reserve(&mut self, arena: usize, bytes: usize) -> usize {
        let off = align256(self.sizes[arena]);
        self.sizes[arena] = off + bytes;
        off
    }

    fn plan_q4(&mut self, arena: usize, raw: RawQ4, bits: usize) -> (usize, usize, u32, u32) {
        let bytes = packed_quant_bytes(raw.total_rows, raw.k as usize, bits);
        let off = self.reserve(arena, bytes);
        if bits == 8 {
            self.jobs.push(PackJob::Q8 {
                w: raw.w,
                s: raw.s,
                b: raw.b,
                dst_arena: arena,
                dst_off: off,
                total_rows: raw.total_rows as u32,
                k: raw.k,
            });
        } else {
            self.jobs.push(PackJob::Q4 {
                w: raw.w,
                s: raw.s,
                b: raw.b,
                dst_arena: arena,
                dst_off: off,
                total_rows: raw.total_rows as u32,
                k: raw.k,
            });
        }
        (arena, off, raw.m, raw.k)
    }

    fn plan_q3(&mut self, arena: usize, raw: RawQ4) -> (usize, usize, u32, u32) {
        let bytes = packed_q3_bytes(raw.total_rows, raw.k as usize);
        let off = self.reserve(arena, bytes);
        self.jobs.push(PackJob::Q3 {
            w: raw.w,
            s: raw.s,
            b: raw.b,
            dst_arena: arena,
            dst_off: off,
            total_rows: raw.total_rows as u32,
            k: raw.k,
        });
        (arena, off, raw.m, raw.k)
    }

    fn plan_q4_gate_up(&mut self, arena: usize, gate: RawQ4, up: RawQ4, bits: usize) -> (usize, usize, u32, u32) {
        assert_eq!(gate.total_rows, up.total_rows);
        assert_eq!(gate.k, up.k);
        let bytes = packed_quant_bytes(gate.total_rows, gate.k as usize, bits) * 2;
        let off = self.reserve(arena, bytes);
        if bits == 8 {
            self.jobs.push(PackJob::Q8GateUp {
                gw: gate.w,
                gs: gate.s,
                gb: gate.b,
                uw: up.w,
                us: up.s,
                ub: up.b,
                dst_arena: arena,
                dst_off: off,
                total_rows: gate.total_rows as u32,
                k: gate.k,
            });
        } else {
            self.jobs.push(PackJob::Q4GateUp {
                gw: gate.w,
                gs: gate.s,
                gb: gate.b,
                uw: up.w,
                us: up.s,
                ub: up.b,
                dst_arena: arena,
                dst_off: off,
                total_rows: gate.total_rows as u32,
                k: gate.k,
            });
        }
        (arena, off, gate.m, gate.k)
    }

    fn plan_q3_gate_up(&mut self, arena: usize, gate: RawQ4, up: RawQ4) -> (usize, usize, u32, u32) {
        assert_eq!(gate.total_rows, up.total_rows);
        assert_eq!(gate.k, up.k);
        let bytes = packed_q3_bytes(gate.total_rows, gate.k as usize) * 2;
        let off = self.reserve(arena, bytes);
        self.jobs.push(PackJob::Q3GateUp {
            gw: gate.w,
            gs: gate.s,
            gb: gate.b,
            uw: up.w,
            us: up.s,
            ub: up.b,
            dst_arena: arena,
            dst_off: off,
            total_rows: gate.total_rows as u32,
            k: gate.k,
        });
        (arena, off, gate.m, gate.k)
    }

    fn plan_q8_router(
        &mut self,
        arena: usize,
        gate: RawQ8,
        sh_gate: RawQ8,
        num_experts: usize,
        k: usize,
    ) -> (usize, usize) {
        let total_rows = num_experts + 1;
        let row_bytes = (k / 64) * 4 + k;
        let bytes = total_rows * row_bytes;
        let off = self.reserve(arena, bytes);
        self.jobs.push(PackJob::Q8Router {
            gw: gate.w,
            gs: gate.s,
            gb: gate.b,
            shw: sh_gate.w,
            shs: sh_gate.s,
            shb: sh_gate.b,
            dst_arena: arena,
            dst_off: off,
            total_rows: total_rows as u32,
            k: k as u32,
        });
        (arena, off)
    }

    fn plan_raw(&mut self, arena: usize, entry: &TensorEntry) -> (usize, usize) {
        assert_eq!(entry.byte_len % 4, 0);
        let off = self.reserve(arena, entry.byte_len);
        self.jobs.push(PackJob::RawCopy {
            src: entry.gpu_addr,
            dst_arena: arena,
            dst_off: off,
            count_u32: (entry.byte_len / 4) as u32,
        });
        (arena, off)
    }
}

impl Qwen36Weights {
    pub fn load_with_opts(
        ctx: &mut Metal4Context,
        model_dir: &Path,
        cfg: &ModelConfig,
        moe_3bit: bool,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let idx_path = model_dir.join("model.safetensors.index.json");
        let (shard_names, has_lm_prefix) = if idx_path.is_file() {
            let idx_text = std::fs::read_to_string(&idx_path)
                .map_err(|e| format!("Failed to read {}: {e}", idx_path.display()))?;
            let idx_json: Value = serde_json::from_str(&idx_text)
                .map_err(|e| format!("Invalid index JSON: {e}"))?;
            let weight_map = idx_json["weight_map"]
                .as_object()
                .ok_or("Missing weight_map in index JSON")?;
            let has_lm = weight_map.keys().any(|k| k.starts_with("language_model."));
            let mut shards = BTreeSet::new();
            for (k, v) in weight_map {
                let keep = if has_lm {
                    k.starts_with("language_model.")
                } else {
                    k.starts_with("model.") || k.starts_with("lm_head.")
                };
                if keep {
                    if let Some(s) = v.as_str() {
                        shards.insert(s.to_string());
                    }
                }
            }
            (shards, has_lm)
        } else {
            let single = model_dir.join("model.safetensors");
            if !single.is_file() {
                return Err(format!(
                    "Missing model.safetensors.index.json and model.safetensors in {}",
                    model_dir.display()
                ));
            }
            let mut shards = BTreeSet::new();
            shards.insert("model.safetensors".to_string());
            (shards, false)
        };

        let mut detected_lm_prefix = has_lm_prefix;
        struct TensorLoc {
            shard_idx: usize,
            file_offset: u64,
            byte_len: usize,
            dtype: String,
            shape: Vec<usize>,
        }

        let mut shard_paths: Vec<std::path::PathBuf> = Vec::with_capacity(shard_names.len());
        let mut tensor_locs: HashMap<String, TensorLoc> = HashMap::with_capacity(2048);

        for shard_name in shard_names {
            let shard_idx = shard_paths.len();
            let path = model_dir.join(&shard_name);
            let mut file = File::open(&path)
                .map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)
                .map_err(|e| format!("Header len read failed for {shard_name}: {e}"))?;
            let header_len = u64::from_le_bytes(len_buf) as usize;
            let mut hdr_bytes = vec![0u8; header_len];
            file.read_exact(&mut hdr_bytes)
                .map_err(|e| format!("Header read failed for {shard_name}: {e}"))?;
            let data_start = 8u64 + header_len as u64;

            let hdr: Value = serde_json::from_slice(&hdr_bytes)
                .map_err(|e| format!("Header JSON parse failed for {shard_name}: {e}"))?;
            let obj = hdr
                .as_object()
                .ok_or_else(|| format!("Header not object in {shard_name}"))?;

            if !detected_lm_prefix && obj.keys().any(|k| k.starts_with("language_model.")) {
                detected_lm_prefix = true;
            }

            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let keep = if detected_lm_prefix {
                    name.starts_with("language_model.")
                } else {
                    name.starts_with("model.") || name.starts_with("lm_head.")
                };
                if !keep {
                    continue;
                }
                let dtype = meta["dtype"]
                    .as_str()
                    .ok_or_else(|| format!("Missing dtype for {name}"))?
                    .to_string();
                let shape: Vec<usize> = meta["shape"]
                    .as_array()
                    .ok_or_else(|| format!("Missing shape for {name}"))?
                    .iter()
                    .map(|x| x.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offs = meta["data_offsets"]
                    .as_array()
                    .ok_or_else(|| format!("Missing data_offsets for {name}"))?;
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

        // Compile GPU pack pipelines once, then stream-load + pack one small arena at a time
        // (keeps peak RAM during load to ~model_size + ~4 GB instead of 2x model_size!).
        let pack_lib = ctx.compile_library(PACK_SHADER)?;
        let p_pack_q4 = ctx.make_pipeline(&pack_lib, "pack_q4_rows", false, None)?;
        let p_pack_q8_rows = ctx.make_pipeline(&pack_lib, "pack_q8_rows", false, None)?;
        let p_pack_q3 = ctx.make_pipeline(&pack_lib, "pack_q4_to_q3_rows", false, None)?;
        let p_pack_gu = ctx.make_pipeline(&pack_lib, "pack_q4_gate_up_rows", false, None)?;
        let p_pack_gu8 = ctx.make_pipeline(&pack_lib, "pack_q8_gate_up_rows", false, None)?;
        let p_pack_gu3 = ctx.make_pipeline(&pack_lib, "pack_q4_to_q3_gate_up_rows", false, None)?;
        let p_pack_q8 = ctx.make_pipeline(&pack_lib, "pack_q8_router_rows", false, None)?;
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
            let total_bytes = align64(cur_off).max(64);
            let buf = ctx.alloc_shared_untracked(total_bytes)?;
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
                            .map_err(|e| format!("Open failed for {}: {e}", path.display()))?;
                        let base = ptr.0;
                        for (file_offset, dst_offset, len) in jobs {
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(base.add(dst_offset), len)
                            };
                            file.read_exact_at(slice, file_offset).map_err(|e| {
                                format!("pread failed on {} @ {file_offset}: {e}", path.display())
                            })?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| "Shard loader thread panicked".to_string())??;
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
            let alloc_sz = align256(planner.sizes[0]).max(256);
            let priv_buf = ctx.alloc_private(alloc_sz)?;
            let priv_addr = priv_buf.gpuAddress();

            let staging_rs = ctx.new_residency_set(staging_bufs.len() + 2)?;
            for b in staging_bufs {
                let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&***b);
                staging_rs.addAllocation(alloc);
            }
            let args_buf = ctx.alloc_shared_untracked((planner.jobs.len() * 16).max(256))?;
            let args_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*args_buf);
            staging_rs.addAllocation(args_alloc);
            staging_rs.commit();
            staging_rs.requestResidency();
            ctx.commit_residency();

            {
                let args_ptr = args_buf.contents().as_ptr() as *mut u8;
                let cb = ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
                let enc = cb.computeCommandEncoder().ok_or("pack computeCommandEncoder failed")?;

                for (job_idx, job) in planner.jobs.iter().enumerate() {
                    let arg_off = (job_idx * 16) as u64;
                    match *job {
                        PackJob::Q4 { w, s, b, dst_off, total_rows, k, .. } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                    PackQ4Args { total_rows, k };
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
                        PackJob::Q8 { w, s, b, dst_off, total_rows, k, .. } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                    PackQ4Args { total_rows, k };
                            }
                            enc.setComputePipelineState(&p_pack_q8_rows);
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
                        PackJob::Q3 { w, s, b, dst_off, total_rows, k, .. } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                    PackQ4Args { total_rows, k };
                            }
                            enc.setComputePipelineState(&p_pack_q3);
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
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                    PackQ4Args { total_rows, k };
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
                        PackJob::Q8GateUp { gw, gs, gb, uw, us, ub, dst_off, total_rows, k, .. } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                    PackQ4Args { total_rows, k };
                            }
                            enc.setComputePipelineState(&p_pack_gu8);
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
                        PackJob::Q3GateUp { gw, gs, gb, uw, us, ub, dst_off, total_rows, k, .. } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                    PackQ4Args { total_rows, k };
                            }
                            enc.setComputePipelineState(&p_pack_gu3);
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
                        PackJob::Q8Router { gw, gs, gb, shw, shs, shb, dst_off, total_rows, k, .. } => {
                            unsafe {
                                *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                    PackQ4Args { total_rows, k };
                            }
                            enc.setComputePipelineState(&p_pack_q8);
                            ctx.bind_addr(gw, 0);
                            ctx.bind_addr(gs, 1);
                            ctx.bind_addr(gb, 2);
                            ctx.bind_addr(shw, 3);
                            ctx.bind_addr(shs, 4);
                            ctx.bind_addr(shb, 5);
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

            staging_rs.removeAllAllocations();
            staging_rs.commit();
            drop(args_buf);
            drop(staging_rs);
            Ok((priv_buf, priv_addr, alloc_sz as u64))
        };

        let vocab = cfg.vocab_size;
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let num_exp = cfg.num_experts;
        let num_layers = cfg.num_layers;
        let root_pfx = if detected_lm_prefix { "language_model." } else { "" };

        let layers_per_arena = 4usize;
        let num_layer_arenas = (num_layers + layers_per_arena - 1) / layers_per_arena;
        let mut private_buffers = Vec::with_capacity(1 + num_layer_arenas);
        let mut total_weight_bytes = 0u64;

        let ne_bits = cfg.non_expert_bits;
        let exp_bits = cfg.expert_bits;

        // Pass 0: embed_tokens, final_norm, lm_head
        let (embed_tokens, final_norm, lm_head) = {
            let top_names: Vec<String> = tensor_locs
                .keys()
                .filter(|k| !k.contains(".layers."))
                .cloned()
                .collect();
            let (stage_buf, tensor_map) = stage_batch(ctx, &top_names)?;
            let mut planner = ArenaPlanner::new(1);
            let embed_ref = planner.plan_q4(0, find_q4(&tensor_map, &format!("{root_pfx}model.embed_tokens"), vocab, h, ne_bits)?, ne_bits);
            let final_norm_ref = planner.plan_raw(
                0,
                require_tensor(&tensor_map, &format!("{root_pfx}model.norm.weight"), "BF16", &[h])?,
            );
            let lm_head_ref = if cfg.tie_word_embeddings && !tensor_map.contains_key(&format!("{root_pfx}lm_head.weight")) {
                embed_ref
            } else {
                planner.plan_q4(0, find_q4(&tensor_map, &format!("{root_pfx}lm_head"), vocab, h, ne_bits)?, ne_bits)
            };
            let (priv_buf, base_addr, sz) = execute_pack_arena(ctx, &planner, &[&stage_buf])?;
            total_weight_bytes += sz;
            private_buffers.push(priv_buf);
            drop(stage_buf);
            let resolve_q = |(_, off, m, k): (usize, usize, u32, u32)| QWeight {
                packed: base_addr + off as u64,
                m,
                k,
            };
            (resolve_q(embed_ref), base_addr + final_norm_ref.1 as u64, resolve_q(lm_head_ref))
        };

        enum PlannedAttn {
            Linear {
                qkv: (usize, usize, u32, u32),
                z: (usize, usize, u32, u32),
                a: (usize, usize, u32, u32),
                b: (usize, usize, u32, u32),
                conv1d_w: (usize, usize),
                a_log: (usize, usize),
                dt_bias: (usize, usize),
                norm_w: (usize, usize),
                out_proj: (usize, usize, u32, u32),
            },
            Full {
                q: (usize, usize, u32, u32),
                k: (usize, usize, u32, u32),
                v: (usize, usize, u32, u32),
                q_norm: (usize, usize),
                k_norm: (usize, usize),
                o_proj: (usize, usize, u32, u32),
            },
        }

        struct PlannedLayer {
            input_layernorm: (usize, usize),
            post_attention_layernorm: (usize, usize),
            attn: PlannedAttn,
            router: (usize, usize),
            sw_gu: (usize, usize, u32, u32),
            sw_dn: (usize, usize, u32, u32),
            sh_gu: (usize, usize, u32, u32),
            sh_dn: (usize, usize, u32, u32),
        }

        struct DeinterleaveBump {
            base_ptr: *mut u8,
            base_gpu: u64,
            off: usize,
            cap: usize,
        }
        impl DeinterleaveBump {
            fn alloc(&mut self, bytes: usize) -> Result<(*mut u8, u64), String> {
                let start = align64(self.off);
                let end = start + bytes;
                if end > self.cap {
                    return Err(format!("Deinterleave staging overflow: {end} > {}", self.cap));
                }
                self.off = end;
                Ok((unsafe { self.base_ptr.add(start) }, self.base_gpu + start as u64))
            }
        }

        let copy_rows = |src: *const u8, dst: *mut u8, src_row: usize, dst_row: usize, count: usize, row_bytes: usize| {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(src_row * row_bytes),
                    dst.add(dst_row * row_bytes),
                    count * row_bytes,
                );
            }
        };

        // Pass 1..N: stream 4 layers at a time into private arenas
        let mut layers = Vec::with_capacity(num_layers);
        for chunk_start in (0..num_layers).step_by(layers_per_arena) {
            let chunk_end = (chunk_start + layers_per_arena).min(num_layers);
            let prefixes: Vec<String> = (chunk_start..chunk_end)
                .map(|l| format!("{root_pfx}model.layers.{l}."))
                .collect();
            let batch_names: Vec<String> = tensor_locs
                .keys()
                .filter(|k| prefixes.iter().any(|pfx| k.starts_with(pfx)))
                .cloned()
                .collect();
            let (stage_buf, tensor_map) = stage_batch(ctx, &batch_names)?;

            let num_fused_qkvz_layers = (chunk_start..chunk_end)
                .filter(|&l| {
                    cfg.layer_is_linear[l]
                        && !tensor_map.contains_key(&format!("{root_pfx}model.layers.{l}.linear_attn.in_proj_qkv.weight"))
                        && tensor_map.contains_key(&format!("{root_pfx}model.layers.{l}.linear_attn.in_proj_qkvz.weight"))
                })
                .count();

            let mut deint_buf_opt: Option<Retained<ProtocolObject<dyn MTLBuffer>>> = None;
            let mut deint_bump: Option<DeinterleaveBump> = if num_fused_qkvz_layers > 0 {
                let w_row_bytes = (h * ne_bits) / 8;
                let sb_row_bytes = (h / 64) * 2;
                let per_layer_bytes = align64(8192 * w_row_bytes)
                    + 2 * align64(8192 * sb_row_bytes)
                    + align64(4096 * w_row_bytes)
                    + 2 * align64(4096 * sb_row_bytes)
                    + 2 * (align64(32 * w_row_bytes) + 2 * align64(32 * sb_row_bytes))
                    + 4096;
                let cap = per_layer_bytes * num_fused_qkvz_layers;
                let buf = ctx.alloc_shared_untracked(cap)?;
                let base_gpu = buf.gpuAddress();
                let base_ptr = buf.contents().as_ptr() as *mut u8;
                deint_buf_opt = Some(buf);
                Some(DeinterleaveBump {
                    base_ptr,
                    base_gpu,
                    off: 0,
                    cap,
                })
            } else {
                None
            };

            let mut planner = ArenaPlanner::new(1);
            let mut planned_chunk = Vec::with_capacity(chunk_end - chunk_start);
            for l in chunk_start..chunk_end {
                let p = format!("{root_pfx}model.layers.{l}");
                let input_layernorm = planner.plan_raw(
                    0,
                    require_tensor(&tensor_map, &format!("{p}.input_layernorm.weight"), "BF16", &[h])?,
                );
                let post_attention_layernorm = planner.plan_raw(
                    0,
                    require_tensor(&tensor_map, &format!("{p}.post_attention_layernorm.weight"), "BF16", &[h])?,
                );

                let is_linear = cfg.layer_is_linear[l];
                let attn = if is_linear {
                    let lp = format!("{p}.linear_attn");
                    let (raw_qkv, raw_z, raw_a, raw_b) = if tensor_map.contains_key(&format!("{lp}.in_proj_qkv.weight")) {
                        (
                            find_q4(&tensor_map, &format!("{lp}.in_proj_qkv"), 8192, h, ne_bits)?,
                            find_q4(&tensor_map, &format!("{lp}.in_proj_z"), 4096, h, ne_bits)?,
                            find_q4(&tensor_map, &format!("{lp}.in_proj_a"), 32, h, ne_bits)?,
                            find_q4(&tensor_map, &format!("{lp}.in_proj_b"), 32, h, ne_bits)?,
                        )
                    } else {
                        let w_cols = (h * ne_bits) / 32;
                        let qkvz_w = require_tensor(&tensor_map, &format!("{lp}.in_proj_qkvz.weight"), "U32", &[12288, w_cols])?;
                        let qkvz_s = require_tensor(&tensor_map, &format!("{lp}.in_proj_qkvz.scales"), "BF16", &[12288, h / 64])?;
                        let qkvz_b = require_tensor(&tensor_map, &format!("{lp}.in_proj_qkvz.biases"), "BF16", &[12288, h / 64])?;
                        let ba_w = require_tensor(&tensor_map, &format!("{lp}.in_proj_ba.weight"), "U32", &[64, w_cols])?;
                        let ba_s = require_tensor(&tensor_map, &format!("{lp}.in_proj_ba.scales"), "BF16", &[64, h / 64])?;
                        let ba_b = require_tensor(&tensor_map, &format!("{lp}.in_proj_ba.biases"), "BF16", &[64, h / 64])?;

                        let bump = deint_bump.as_mut().ok_or("Missing deinterleave staging buffer")?;
                        let w_row = (h * ne_bits) / 8;
                        let sb_row = (h / 64) * 2;

                        let (qkv_w_ptr, qkv_w_gpu) = bump.alloc(8192 * w_row)?;
                        let (qkv_s_ptr, qkv_s_gpu) = bump.alloc(8192 * sb_row)?;
                        let (qkv_b_ptr, qkv_b_gpu) = bump.alloc(8192 * sb_row)?;
                        let (z_w_ptr, z_w_gpu) = bump.alloc(4096 * w_row)?;
                        let (z_s_ptr, z_s_gpu) = bump.alloc(4096 * sb_row)?;
                        let (z_b_ptr, z_b_gpu) = bump.alloc(4096 * sb_row)?;
                        let (a_w_ptr, a_w_gpu) = bump.alloc(32 * w_row)?;
                        let (a_s_ptr, a_s_gpu) = bump.alloc(32 * sb_row)?;
                        let (a_b_ptr, a_b_gpu) = bump.alloc(32 * sb_row)?;
                        let (b_w_ptr, b_w_gpu) = bump.alloc(32 * w_row)?;
                        let (b_s_ptr, b_s_gpu) = bump.alloc(32 * sb_row)?;
                        let (b_b_ptr, b_b_gpu) = bump.alloc(32 * sb_row)?;

                        for g in 0..16usize {
                            let base = g * 768;
                            copy_rows(qkvz_w.cpu_ptr, qkv_w_ptr, base, g * 128, 128, w_row);
                            copy_rows(qkvz_s.cpu_ptr, qkv_s_ptr, base, g * 128, 128, sb_row);
                            copy_rows(qkvz_b.cpu_ptr, qkv_b_ptr, base, g * 128, 128, sb_row);
                            copy_rows(qkvz_w.cpu_ptr, qkv_w_ptr, base + 128, 2048 + g * 128, 128, w_row);
                            copy_rows(qkvz_s.cpu_ptr, qkv_s_ptr, base + 128, 2048 + g * 128, 128, sb_row);
                            copy_rows(qkvz_b.cpu_ptr, qkv_b_ptr, base + 128, 2048 + g * 128, 128, sb_row);
                            copy_rows(qkvz_w.cpu_ptr, qkv_w_ptr, base + 256, 4096 + g * 256, 256, w_row);
                            copy_rows(qkvz_s.cpu_ptr, qkv_s_ptr, base + 256, 4096 + g * 256, 256, sb_row);
                            copy_rows(qkvz_b.cpu_ptr, qkv_b_ptr, base + 256, 4096 + g * 256, 256, sb_row);
                            copy_rows(qkvz_w.cpu_ptr, z_w_ptr, base + 512, g * 256, 256, w_row);
                            copy_rows(qkvz_s.cpu_ptr, z_s_ptr, base + 512, g * 256, 256, sb_row);
                            copy_rows(qkvz_b.cpu_ptr, z_b_ptr, base + 512, g * 256, 256, sb_row);
                            let ba_base = g * 4;
                            copy_rows(ba_w.cpu_ptr, b_w_ptr, ba_base, g * 2, 2, w_row);
                            copy_rows(ba_s.cpu_ptr, b_s_ptr, ba_base, g * 2, 2, sb_row);
                            copy_rows(ba_b.cpu_ptr, b_b_ptr, ba_base, g * 2, 2, sb_row);
                            copy_rows(ba_w.cpu_ptr, a_w_ptr, ba_base + 2, g * 2, 2, w_row);
                            copy_rows(ba_s.cpu_ptr, a_s_ptr, ba_base + 2, g * 2, 2, sb_row);
                            copy_rows(ba_b.cpu_ptr, a_b_ptr, ba_base + 2, g * 2, 2, sb_row);
                        }

                        (
                            RawQ4 { w: qkv_w_gpu, s: qkv_s_gpu, b: qkv_b_gpu, total_rows: 8192, m: 8192, k: h as u32 },
                            RawQ4 { w: z_w_gpu, s: z_s_gpu, b: z_b_gpu, total_rows: 4096, m: 4096, k: h as u32 },
                            RawQ4 { w: a_w_gpu, s: a_s_gpu, b: a_b_gpu, total_rows: 32, m: 32, k: h as u32 },
                            RawQ4 { w: b_w_gpu, s: b_s_gpu, b: b_b_gpu, total_rows: 32, m: 32, k: h as u32 },
                        )
                    };
                    PlannedAttn::Linear {
                        qkv: planner.plan_q4(0, raw_qkv, ne_bits),
                        z: planner.plan_q4(0, raw_z, ne_bits),
                        a: planner.plan_q4(0, raw_a, ne_bits),
                        b: planner.plan_q4(0, raw_b, ne_bits),
                        conv1d_w: planner.plan_raw(
                            0,
                            require_tensor(&tensor_map, &format!("{lp}.conv1d.weight"), "BF16", &[8192, 4, 1])?,
                        ),
                        a_log: planner.plan_raw(
                            0,
                            require_tensor(&tensor_map, &format!("{lp}.A_log"), "BF16", &[32])?,
                        ),
                        dt_bias: planner.plan_raw(
                            0,
                            require_tensor(&tensor_map, &format!("{lp}.dt_bias"), "BF16", &[32])?,
                        ),
                        norm_w: planner.plan_raw(
                            0,
                            require_tensor(&tensor_map, &format!("{lp}.norm.weight"), "BF16", &[128])?,
                        ),
                        out_proj: planner.plan_q4(0, find_q4(&tensor_map, &format!("{lp}.out_proj"), h, 4096, ne_bits)?, ne_bits),
                    }
                } else {
                    let ap = format!("{p}.self_attn");
                    PlannedAttn::Full {
                        q: planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.q_proj"), 8192, h, ne_bits)?, ne_bits),
                        k: planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.k_proj"), 512, h, ne_bits)?, ne_bits),
                        v: planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.v_proj"), 512, h, ne_bits)?, ne_bits),
                        q_norm: planner.plan_raw(
                            0,
                            require_tensor(&tensor_map, &format!("{ap}.q_norm.weight"), "BF16", &[256])?,
                        ),
                        k_norm: planner.plan_raw(
                            0,
                            require_tensor(&tensor_map, &format!("{ap}.k_norm.weight"), "BF16", &[256])?,
                        ),
                        o_proj: planner.plan_q4(0, find_q4(&tensor_map, &format!("{ap}.o_proj"), h, 4096, ne_bits)?, ne_bits),
                    }
                };

                let mp = format!("{p}.mlp");
                let router = planner.plan_q8_router(
                    0,
                    find_q8(&tensor_map, &format!("{mp}.gate"), num_exp, h)?,
                    find_q8(&tensor_map, &format!("{mp}.shared_expert_gate"), 1, h)?,
                    num_exp,
                    h,
                );
                let sw_gu = if moe_3bit && exp_bits == 4 {
                    planner.plan_q3_gate_up(
                        0,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.gate_proj"), num_exp, inter, h, 4)?,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.up_proj"), num_exp, inter, h, 4)?,
                    )
                } else {
                    planner.plan_q4_gate_up(
                        0,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.gate_proj"), num_exp, inter, h, exp_bits)?,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.up_proj"), num_exp, inter, h, exp_bits)?,
                        exp_bits,
                    )
                };
                let sw_dn = if moe_3bit && exp_bits == 4 {
                    planner.plan_q3(
                        0,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.down_proj"), num_exp, h, inter, 4)?,
                    )
                } else {
                    planner.plan_q4(
                        0,
                        find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.down_proj"), num_exp, h, inter, exp_bits)?,
                        exp_bits,
                    )
                };
                let sh_gu = planner.plan_q4_gate_up(
                    0,
                    find_q4(&tensor_map, &format!("{mp}.shared_expert.gate_proj"), inter, h, ne_bits)?,
                    find_q4(&tensor_map, &format!("{mp}.shared_expert.up_proj"), inter, h, ne_bits)?,
                    ne_bits,
                );
                let sh_dn = planner.plan_q4(
                    0,
                    find_q4(&tensor_map, &format!("{mp}.shared_expert.down_proj"), h, inter, ne_bits)?,
                    ne_bits,
                );

                planned_chunk.push(PlannedLayer {
                    input_layernorm,
                    post_attention_layernorm,
                    attn,
                    router,
                    sw_gu,
                    sw_dn,
                    sh_gu,
                    sh_dn,
                });
            }

            let mut bufs: Vec<&Retained<ProtocolObject<dyn MTLBuffer>>> = vec![&stage_buf];
            if let Some(ref db) = deint_buf_opt {
                bufs.push(db);
            }
            let (priv_buf, base_addr, sz) = execute_pack_arena(ctx, &planner, &bufs)?;
            total_weight_bytes += sz;
            private_buffers.push(priv_buf);
            drop(deint_buf_opt);
            drop(stage_buf);

            let resolve_q = |(_, off, m, k): (usize, usize, u32, u32)| QWeight {
                packed: base_addr + off as u64,
                m,
                k,
            };
            let resolve_raw = |(_, off): (usize, usize)| base_addr + off as u64;

            for pl in planned_chunk {
                let attn = match pl.attn {
                    PlannedAttn::Linear {
                        qkv, z, a, b, conv1d_w, a_log, dt_bias, norm_w, out_proj,
                    } => AttnWeights::Linear(DeltaNetWeights {
                        in_proj_qkv: resolve_q(qkv),
                        in_proj_z: resolve_q(z),
                        in_proj_a: resolve_q(a),
                        in_proj_b: resolve_q(b),
                        conv1d_w: resolve_raw(conv1d_w),
                        a_log: resolve_raw(a_log),
                        dt_bias: resolve_raw(dt_bias),
                        norm_w: resolve_raw(norm_w),
                        out_proj: resolve_q(out_proj),
                    }),
                    PlannedAttn::Full { q, k, v, q_norm, k_norm, o_proj } => {
                        AttnWeights::Full(FullAttnWeights {
                            q_proj: resolve_q(q),
                            k_proj: resolve_q(k),
                            v_proj: resolve_q(v),
                            q_norm: resolve_raw(q_norm),
                            k_norm: resolve_raw(k_norm),
                            o_proj: resolve_q(o_proj),
                        })
                    }
                };
                layers.push(LayerWeights {
                    input_layernorm: resolve_raw(pl.input_layernorm),
                    post_attention_layernorm: resolve_raw(pl.post_attention_layernorm),
                    attn,
                    mlp: MoeWeights {
                        router_p: resolve_raw(pl.router),
                        switch_gate_up: resolve_q(pl.sw_gu),
                        switch_down: resolve_q(pl.sw_dn),
                        shared_gate_up: resolve_q(pl.sh_gu),
                        shared_down: resolve_q(pl.sh_dn),
                    },
                });
            }
        }

        let _ = buf_slice_mut::<u8>;
        let load_seconds = t0.elapsed().as_secs_f64();
        Ok(Self {
            private_buffers,
            total_weight_bytes,
            load_seconds,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
        })
    }

    /// Load a Hybrid MoE GGUF (`qwen35moe`, `qwen36moe`, `qwen3next`) directly into sinter's
    /// packed Q4/Q8 BF16 `StorageModePrivate` GPU arenas.
    pub fn load_gguf(ctx: &mut Metal4Context, gguf_path: &Path, cfg: &ModelConfig) -> Result<Self, String> {
        use crate::gguf::{
            dequant_row_f32, f32_to_bf16, ggml_row_bytes, ggml_type_name,
            quantize_row_to_packed_q4_bf16, quantize_row_to_packed_q8_bf16, GgufFile,
        };

        let t0 = Instant::now();
        let gf = GgufFile::open(gguf_path)?;
        let file = File::open(gguf_path)
            .map_err(|e| format!("Failed opening Hybrid MoE GGUF {}: {e}", gguf_path.display()))?;

        let vocab = cfg.vocab_size;
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let num_exp = cfg.num_experts;
        let num_layers = cfg.num_layers;

        let sample_type = gf
            .tensors
            .get("blk.0.ffn_gate_exps.weight")
            .map(|t| ggml_type_name(t.ggml_type))
            .unwrap_or("GGUF");
        eprintln!(
            "[sinter] Loading Hybrid MoE GGUF v{} ({}, {}, {}L, E={} top-{}) from {} -> packed Metal 4 Q4/Q8 ...",
            gf.version,
            gf.arch(),
            sample_type,
            num_layers,
            num_exp,
            cfg.top_k,
            gguf_path.display()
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
            let stage_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&**stage_buf);
            staging_rs.addAllocation(stage_alloc);
            let args_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*args_buf);
            staging_rs.addAllocation(args_alloc);
            staging_rs.commit();
            staging_rs.requestResidency();
            ctx.commit_residency();

            let cb = ctx.new_command_buffer4()?;
            cb.useResidencySet(&staging_rs);
            let enc = cb.computeCommandEncoder().ok_or("hybrid gguf copy encoder failed")?;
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

            staging_rs.removeAllAllocations();
            staging_rs.commit();
            drop(args_buf);
            drop(staging_rs);
            Ok((priv_buf, priv_addr, alloc_sz as u64))
        };

        let write_1d_bf16 = |dst_slice: &mut [u8], name: &str, len: usize| -> Result<(), String> {
            let vals = gf.read_1d_f32(&file, name, len)?;
            for (i, &val) in vals.iter().enumerate() {
                let bf = f32_to_bf16(val).to_le_bytes();
                dst_slice[i * 2] = bf[0];
                dst_slice[i * 2 + 1] = bf[1];
            }
            Ok(())
        };

        let write_a_log_bf16 = |dst_slice: &mut [u8], name: &str, len: usize| -> Result<(), String> {
            // llama.cpp stores `ssm_a = -exp(A_log)` (negative); qwen36.metal expects `A_log`!
            let vals = gf.read_1d_f32(&file, name, len)?;
            for (i, &val) in vals.iter().enumerate() {
                let a_log = if val < 0.0 { (-val).max(1e-12).ln() } else { val };
                let bf = f32_to_bf16(a_log).to_le_bytes();
                dst_slice[i * 2] = bf[0];
                dst_slice[i * 2 + 1] = bf[1];
            }
            Ok(())
        };

        let write_router_q8 = |dst_slice: &mut [u8], l: usize| -> Result<(), String> {
            let q8_rb = (h / 64) * 68;
            let (info, raw) = gf.read_tensor_bytes(&file, &format!("blk.{l}.ffn_gate_inp.weight"))?;
            let rb = ggml_row_bytes(info.ggml_type, h)?;
            let mut f32_row = vec![0.0f32; h];
            for r in 0..num_exp {
                dequant_row_f32(info.ggml_type, &raw[r * rb..(r + 1) * rb], &mut f32_row)?;
                quantize_row_to_packed_q8_bf16(&f32_row, &mut dst_slice[r * q8_rb..(r + 1) * q8_rb]);
            }
            let sh = gf.read_1d_f32(&file, &format!("blk.{l}.ffn_gate_inp_shexp.weight"), h)?;
            quantize_row_to_packed_q8_bf16(&sh, &mut dst_slice[num_exp * q8_rb..(num_exp + 1) * q8_rb]);
            Ok(())
        };

        let ne_bits = cfg.non_expert_bits;
        let exp_bits = cfg.expert_bits;

        let write_rows_quant = |dst_slice: &mut [u8], name: &str, total_rows: usize, k: usize, bits: usize| -> Result<(), String> {
            let (info, raw) = gf.read_tensor_bytes(&file, name)?;
            let n_elems: usize = info.dims.iter().copied().product();
            if n_elems != total_rows * k || info.dims.first().copied() != Some(k) {
                return Err(format!(
                    "Hybrid MoE GGUF tensor `{name}` shape mismatch: expected [{k}, ... ({total_rows} rows)], got {:?}",
                    info.dims
                ));
            }
            let raw_rb = ggml_row_bytes(info.ggml_type, k)?;
            let dst_rb = packed_quant_bytes(1, k, bits);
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
                            let r = r0 + lr;
                            dequant_row_f32(ggml_type, &raw_ref[r * raw_rb..(r + 1) * raw_rb], &mut f32_row)?;
                            if bits == 8 {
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
                    h_res.join().map_err(|_| format!("Hybrid GGUF pack panic on `{name}`"))??;
                }
                Ok(())
            })
        };

        let write_gate_up_rows_quant = |dst_slice: &mut [u8], g_name: &str, u_name: &str, total_rows: usize, k: usize, bits: usize| -> Result<(), String> {
            let (g_info, g_raw) = gf.read_tensor_bytes(&file, g_name)?;
            let (u_info, u_raw) = gf.read_tensor_bytes(&file, u_name)?;
            let g_rb = ggml_row_bytes(g_info.ggml_type, k)?;
            let u_rb = ggml_row_bytes(u_info.ggml_type, k)?;
            let half_rb = packed_quant_bytes(1, k, bits);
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
                            if bits == 8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, &mut out[..half_rb]);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, &mut out[..half_rb]);
                            }
                            dequant_row_f32(u_ty, &u_ref[r * u_rb..(r + 1) * u_rb], &mut f32_row)?;
                            if bits == 8 {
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
                    h_res.join().map_err(|_| format!("Hybrid GGUF gate_up panic on `{g_name}`"))??;
                }
                Ok(())
            })
        };

        let layers_per_arena = 2usize;
        let mut private_buffers = Vec::with_capacity(1 + num_layers.div_ceil(layers_per_arena));
        let mut total_weight_bytes = 0u64;

        // Pass 0: embed_tokens, final_norm, lm_head
        let (embed_tokens, final_norm, lm_head) = {
            let mut cur = 0usize;
            let mut reserve = |bytes: usize| -> usize {
                let off = align256(cur);
                cur = off + bytes;
                off
            };
            let embed_bytes = packed_quant_bytes(vocab, h, ne_bits);
            let embed_off = reserve(embed_bytes);
            let fn_bytes = h * 2;
            let fn_off = reserve(fn_bytes);
            let has_out = !cfg.tie_word_embeddings && gf.tensors.contains_key("output.weight");
            let lm_off = if has_out { reserve(embed_bytes) } else { embed_off };
            let total_sz = align256(cur);

            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let sb = unsafe { std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz) };
            write_rows_quant(&mut sb[embed_off..embed_off + embed_bytes], "token_embd.weight", vocab, h, ne_bits)?;
            write_1d_bf16(&mut sb[fn_off..fn_off + fn_bytes], "output_norm.weight", h)?;
            if has_out {
                write_rows_quant(&mut sb[lm_off..lm_off + embed_bytes], "output.weight", vocab, h, ne_bits)?;
            }
            let (priv_buf, base_addr, sz) = copy_stage_to_private(ctx, &stage_buf, total_sz)?;
            total_weight_bytes += sz;
            private_buffers.push(priv_buf);
            drop(stage_buf);

            (
                QWeight { packed: base_addr + embed_off as u64, m: vocab as u32, k: h as u32 },
                base_addr + fn_off as u64,
                QWeight { packed: base_addr + lm_off as u64, m: vocab as u32, k: h as u32 },
            )
        };

        enum GgufAttnOffs {
            Linear {
                qkv: usize,
                z: usize,
                a: usize,
                b: usize,
                conv1d: usize,
                a_log: usize,
                dt_bias: usize,
                norm: usize,
                out: usize,
            },
            Full {
                q: usize,
                k: usize,
                v: usize,
                q_norm: usize,
                k_norm: usize,
                o: usize,
            },
        }
        struct GgufHybridLayerOffs {
            in_ln: usize,
            post_ln: usize,
            attn: GgufAttnOffs,
            router: usize,
            sw_gu: usize,
            sw_dn: usize,
            sh_gu: usize,
            sh_dn: usize,
        }

        let qkv_bytes = packed_quant_bytes(8192, h, ne_bits);
        let z_bytes = packed_quant_bytes(4096, h, ne_bits);
        let ab_bytes = packed_quant_bytes(32, h, ne_bits);
        let kv_bytes = packed_quant_bytes(512, h, ne_bits);
        let out_bytes = packed_quant_bytes(h, 4096, ne_bits);
        let router_bytes = (num_exp + 1) * (h / 64) * 68;
        let sw_gu_bytes = packed_quant_bytes(num_exp * inter, h, exp_bits) * 2;
        let sw_dn_bytes = packed_quant_bytes(num_exp * h, inter, exp_bits);
        let sh_gu_bytes = packed_quant_bytes(inter, h, ne_bits) * 2;
        let sh_dn_bytes = packed_quant_bytes(h, inter, ne_bits);
        let h_bf16 = h * 2;

        let mut layers = Vec::with_capacity(num_layers);
        for chunk_start in (0..num_layers).step_by(layers_per_arena) {
            let chunk_end = (chunk_start + layers_per_arena).min(num_layers);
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
                let attn = if cfg.layer_is_linear[l] {
                    GgufAttnOffs::Linear {
                        qkv: reserve(qkv_bytes),
                        z: reserve(z_bytes),
                        a: reserve(ab_bytes),
                        b: reserve(ab_bytes),
                        conv1d: reserve(8192 * 4 * 2),
                        a_log: reserve(32 * 2),
                        dt_bias: reserve(32 * 2),
                        norm: reserve(128 * 2),
                        out: reserve(out_bytes),
                    }
                } else {
                    GgufAttnOffs::Full {
                        q: reserve(qkv_bytes),
                        k: reserve(kv_bytes),
                        v: reserve(kv_bytes),
                        q_norm: reserve(256 * 2),
                        k_norm: reserve(256 * 2),
                        o: reserve(out_bytes),
                    }
                };
                let router = reserve(router_bytes);
                let sw_gu = reserve(sw_gu_bytes);
                let sw_dn = reserve(sw_dn_bytes);
                let sh_gu = reserve(sh_gu_bytes);
                let sh_dn = reserve(sh_dn_bytes);
                offs.push(GgufHybridLayerOffs { in_ln, post_ln, attn, router, sw_gu, sw_dn, sh_gu, sh_dn });
            }

            let total_sz = align256(cur);
            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let sb = unsafe { std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz) };

            for (idx, l) in (chunk_start..chunk_end).enumerate() {
                let o = &offs[idx];
                write_1d_bf16(&mut sb[o.in_ln..o.in_ln + h_bf16], &format!("blk.{l}.attn_norm.weight"), h)?;
                let post_name = if gf.tensors.contains_key(&format!("blk.{l}.post_attention_norm.weight")) {
                    format!("blk.{l}.post_attention_norm.weight")
                } else {
                    format!("blk.{l}.ffn_norm.weight")
                };
                write_1d_bf16(&mut sb[o.post_ln..o.post_ln + h_bf16], &post_name, h)?;

                match &o.attn {
                    GgufAttnOffs::Linear { qkv, z, a, b, conv1d, a_log, dt_bias, norm, out } => {
                        write_rows_quant(&mut sb[*qkv..*qkv + qkv_bytes], &format!("blk.{l}.attn_qkv.weight"), 8192, h, ne_bits)?;
                        write_rows_quant(&mut sb[*z..*z + z_bytes], &format!("blk.{l}.attn_gate.weight"), 4096, h, ne_bits)?;
                        write_rows_quant(&mut sb[*a..*a + ab_bytes], &format!("blk.{l}.ssm_alpha.weight"), 32, h, ne_bits)?;
                        write_rows_quant(&mut sb[*b..*b + ab_bytes], &format!("blk.{l}.ssm_beta.weight"), 32, h, ne_bits)?;
                        write_1d_bf16(&mut sb[*conv1d..*conv1d + 8192 * 4 * 2], &format!("blk.{l}.ssm_conv1d.weight"), 8192 * 4)?;
                        write_a_log_bf16(&mut sb[*a_log..*a_log + 32 * 2], &format!("blk.{l}.ssm_a"), 32)?;
                        write_1d_bf16(&mut sb[*dt_bias..*dt_bias + 32 * 2], &format!("blk.{l}.ssm_dt.bias"), 32)?;
                        write_1d_bf16(&mut sb[*norm..*norm + 128 * 2], &format!("blk.{l}.ssm_norm.weight"), 128)?;
                        write_rows_quant(&mut sb[*out..*out + out_bytes], &format!("blk.{l}.ssm_out.weight"), h, 4096, ne_bits)?;
                    }
                    GgufAttnOffs::Full { q, k, v, q_norm, k_norm, o: oo } => {
                        write_rows_quant(&mut sb[*q..*q + qkv_bytes], &format!("blk.{l}.attn_q.weight"), 8192, h, ne_bits)?;
                        write_rows_quant(&mut sb[*k..*k + kv_bytes], &format!("blk.{l}.attn_k.weight"), 512, h, ne_bits)?;
                        write_rows_quant(&mut sb[*v..*v + kv_bytes], &format!("blk.{l}.attn_v.weight"), 512, h, ne_bits)?;
                        write_1d_bf16(&mut sb[*q_norm..*q_norm + 256 * 2], &format!("blk.{l}.attn_q_norm.weight"), 256)?;
                        write_1d_bf16(&mut sb[*k_norm..*k_norm + 256 * 2], &format!("blk.{l}.attn_k_norm.weight"), 256)?;
                        write_rows_quant(&mut sb[*oo..*oo + out_bytes], &format!("blk.{l}.attn_output.weight"), h, 4096, ne_bits)?;
                    }
                }

                write_router_q8(&mut sb[o.router..o.router + router_bytes], l)?;
                write_gate_up_rows_quant(
                    &mut sb[o.sw_gu..o.sw_gu + sw_gu_bytes],
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    num_exp * inter,
                    h,
                    exp_bits,
                )?;
                write_rows_quant(
                    &mut sb[o.sw_dn..o.sw_dn + sw_dn_bytes],
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    num_exp * h,
                    inter,
                    exp_bits,
                )?;
                write_gate_up_rows_quant(
                    &mut sb[o.sh_gu..o.sh_gu + sh_gu_bytes],
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    inter,
                    h,
                    ne_bits,
                )?;
                write_rows_quant(
                    &mut sb[o.sh_dn..o.sh_dn + sh_dn_bytes],
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    h,
                    inter,
                    ne_bits,
                )?;
            }

            let (priv_buf, base_addr, sz) = copy_stage_to_private(ctx, &stage_buf, total_sz)?;
            total_weight_bytes += sz;
            private_buffers.push(priv_buf);
            drop(stage_buf);

            let r_addr = |off: usize| base_addr + off as u64;
            for o in offs {
                let attn = match o.attn {
                    GgufAttnOffs::Linear { qkv, z, a, b, conv1d, a_log, dt_bias, norm, out } => {
                        AttnWeights::Linear(DeltaNetWeights {
                            in_proj_qkv: QWeight { packed: r_addr(qkv), m: 8192, k: h as u32 },
                            in_proj_z: QWeight { packed: r_addr(z), m: 4096, k: h as u32 },
                            in_proj_a: QWeight { packed: r_addr(a), m: 32, k: h as u32 },
                            in_proj_b: QWeight { packed: r_addr(b), m: 32, k: h as u32 },
                            conv1d_w: r_addr(conv1d),
                            a_log: r_addr(a_log),
                            dt_bias: r_addr(dt_bias),
                            norm_w: r_addr(norm),
                            out_proj: QWeight { packed: r_addr(out), m: h as u32, k: 4096 },
                        })
                    }
                    GgufAttnOffs::Full { q, k, v, q_norm, k_norm, o: oo } => {
                        AttnWeights::Full(FullAttnWeights {
                            q_proj: QWeight { packed: r_addr(q), m: 8192, k: h as u32 },
                            k_proj: QWeight { packed: r_addr(k), m: 512, k: h as u32 },
                            v_proj: QWeight { packed: r_addr(v), m: 512, k: h as u32 },
                            q_norm: r_addr(q_norm),
                            k_norm: r_addr(k_norm),
                            o_proj: QWeight { packed: r_addr(oo), m: h as u32, k: 4096 },
                        })
                    }
                };
                layers.push(LayerWeights {
                    input_layernorm: r_addr(o.in_ln),
                    post_attention_layernorm: r_addr(o.post_ln),
                    attn,
                    mlp: MoeWeights {
                        router_p: r_addr(o.router),
                        switch_gate_up: QWeight { packed: r_addr(o.sw_gu), m: inter as u32, k: h as u32 },
                        switch_down: QWeight { packed: r_addr(o.sw_dn), m: h as u32, k: inter as u32 },
                        shared_gate_up: QWeight { packed: r_addr(o.sh_gu), m: inter as u32, k: h as u32 },
                        shared_down: QWeight { packed: r_addr(o.sh_dn), m: h as u32, k: inter as u32 },
                    },
                });
            }
        }

        Ok(Self {
            private_buffers,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            embed_tokens,
            final_norm,
            lm_head,
            layers,
        })
    }
}
