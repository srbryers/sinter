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
    dtype: String,
    shape: Vec<usize>,
    byte_len: usize,
}

struct RawCopyJob {
    file_offset: u64,
    dst_offset: usize,
    len: usize,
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
) -> Result<RawQ4, String> {
    let w = require_tensor(map, &format!("{prefix}.weight"), "U32", &[m, k / 8])?;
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
) -> Result<RawQ4, String> {
    let w = require_tensor(map, &format!("{prefix}.weight"), "U32", &[e, m, k / 8])?;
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

    fn plan_q4(&mut self, arena: usize, raw: RawQ4) -> (usize, usize, u32, u32) {
        let bytes = packed_q4_bytes(raw.total_rows, raw.k as usize);
        let off = self.reserve(arena, bytes);
        self.jobs.push(PackJob::Q4 {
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

    fn plan_q4_gate_up(&mut self, arena: usize, gate: RawQ4, up: RawQ4) -> (usize, usize, u32, u32) {
        assert_eq!(gate.total_rows, up.total_rows);
        assert_eq!(gate.k, up.k);
        let bytes = packed_q4_bytes(gate.total_rows, gate.k as usize) * 2;
        let off = self.reserve(arena, bytes);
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
        struct ShardPlan {
            path: std::path::PathBuf,
            total_bytes: usize,
            jobs: Vec<RawCopyJob>,
            entries: Vec<(String, usize, String, Vec<usize>, usize)>,
        }

        let mut plans = Vec::with_capacity(shard_names.len());

        for shard_name in shard_names {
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

            let mut lm_items: Vec<(u64, u64, String, String, Vec<usize>)> = Vec::new();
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
                lm_items.push((start, end, name.clone(), dtype, shape));
            }
            lm_items.sort_by_key(|x| x.0);

            let mut cur_off = 0usize;
            let mut jobs = Vec::with_capacity(lm_items.len());
            let mut entries = Vec::with_capacity(lm_items.len());
            for (start, end, name, dtype, shape) in lm_items {
                let len = (end - start) as usize;
                let dst_off = align64(cur_off);
                jobs.push(RawCopyJob {
                    file_offset: data_start + start,
                    dst_offset: dst_off,
                    len,
                });
                entries.push((name, dst_off, dtype, shape, len));
                cur_off = dst_off + len;
            }
            let total_bytes = align64(cur_off).max(64);
            plans.push(ShardPlan {
                path,
                total_bytes,
                jobs,
                entries,
            });
        }

        // 1. Load safetensors shards into temporary untracked StorageModeShared staging buffers
        let staging_rs = ctx.new_residency_set(plans.len() + 4)?;
        let mut staging_buffers = Vec::with_capacity(plans.len());
        let mut tensor_map: HashMap<String, TensorEntry> = HashMap::with_capacity(1800);
        let mut copy_tasks: Vec<(&ShardPlan, SendPtr)> = Vec::with_capacity(plans.len());

        for plan in &plans {
            let buf = ctx.alloc_shared_untracked(plan.total_bytes)?;
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buf);
            staging_rs.addAllocation(alloc);
            let base_gpu = buf.gpuAddress();
            let base_ptr = buf.contents().as_ptr() as *mut u8;
            for (name, dst_off, dtype, shape, len) in &plan.entries {
                tensor_map.insert(
                    name.clone(),
                    TensorEntry {
                        gpu_addr: base_gpu + (*dst_off as u64),
                        dtype: dtype.clone(),
                        shape: shape.clone(),
                        byte_len: *len,
                    },
                );
            }
            copy_tasks.push((plan, SendPtr(base_ptr)));
            staging_buffers.push(buf);
        }

        let load_err: Result<(), String> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(copy_tasks.len());
            for (plan, ptr) in copy_tasks {
                handles.push(scope.spawn(move || -> Result<(), String> {
                    let ptr = ptr;
                    let file = File::open(&plan.path)
                        .map_err(|e| format!("Open failed for {}: {e}", plan.path.display()))?;
                    let base = ptr.0;
                    for job in &plan.jobs {
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut(base.add(job.dst_offset), job.len)
                        };
                        file.read_exact_at(slice, job.file_offset).map_err(|e| {
                            format!(
                                "pread failed on {} @ {}: {e}",
                                plan.path.display(),
                                job.file_offset
                            )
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

        // 2. Plan StorageModePrivate 1-buffer packed arenas (Arena 0 = embed/lm_head/aux, Arenas 1.. = 8 layers each)
        let vocab = cfg.vocab_size;
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let num_exp = cfg.num_experts;
        let num_layers = cfg.num_layers;
        let num_arenas = 1 + (num_layers + 7) / 8;
        let root_pfx = if detected_lm_prefix { "language_model." } else { "" };

        let mut planner = ArenaPlanner::new(num_arenas);

        let embed_ref = planner.plan_q4(0, find_q4(&tensor_map, &format!("{root_pfx}model.embed_tokens"), vocab, h)?);
        let final_norm_ref = planner.plan_raw(
            0,
            require_tensor(&tensor_map, &format!("{root_pfx}model.norm.weight"), "BF16", &[h])?,
        );
        let lm_head_ref = if cfg.tie_word_embeddings && !tensor_map.contains_key(&format!("{root_pfx}lm_head.weight")) {
            embed_ref
        } else {
            planner.plan_q4(0, find_q4(&tensor_map, &format!("{root_pfx}lm_head"), vocab, h)?)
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

        let mut planned_layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let arena = 1 + (l / 8);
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
                PlannedAttn::Linear {
                    qkv: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{lp}.in_proj_qkv"), 8192, h)?),
                    z: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{lp}.in_proj_z"), 4096, h)?),
                    a: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{lp}.in_proj_a"), 32, h)?),
                    b: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{lp}.in_proj_b"), 32, h)?),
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
                    out_proj: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{lp}.out_proj"), h, 4096)?),
                }
            } else {
                let ap = format!("{p}.self_attn");
                PlannedAttn::Full {
                    q: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{ap}.q_proj"), 8192, h)?),
                    k: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{ap}.k_proj"), 512, h)?),
                    v: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{ap}.v_proj"), 512, h)?),
                    q_norm: planner.plan_raw(
                        0,
                        require_tensor(&tensor_map, &format!("{ap}.q_norm.weight"), "BF16", &[256])?,
                    ),
                    k_norm: planner.plan_raw(
                        0,
                        require_tensor(&tensor_map, &format!("{ap}.k_norm.weight"), "BF16", &[256])?,
                    ),
                    o_proj: planner.plan_q4(arena, find_q4(&tensor_map, &format!("{ap}.o_proj"), h, 4096)?),
                }
            };

            let mp = format!("{p}.mlp");
            let router = planner.plan_q8_router(
                arena,
                find_q8(&tensor_map, &format!("{mp}.gate"), num_exp, h)?,
                find_q8(&tensor_map, &format!("{mp}.shared_expert_gate"), 1, h)?,
                num_exp,
                h,
            );
            let sw_gu = if moe_3bit {
                planner.plan_q3_gate_up(
                    arena,
                    find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.gate_proj"), num_exp, inter, h)?,
                    find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.up_proj"), num_exp, inter, h)?,
                )
            } else {
                planner.plan_q4_gate_up(
                    arena,
                    find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.gate_proj"), num_exp, inter, h)?,
                    find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.up_proj"), num_exp, inter, h)?,
                )
            };
            let sw_dn = if moe_3bit {
                planner.plan_q3(
                    arena,
                    find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.down_proj"), num_exp, h, inter)?,
                )
            } else {
                planner.plan_q4(
                    arena,
                    find_q4_3d(&tensor_map, &format!("{mp}.switch_mlp.down_proj"), num_exp, h, inter)?,
                )
            };
            let sh_gu = planner.plan_q4_gate_up(
                arena,
                find_q4(&tensor_map, &format!("{mp}.shared_expert.gate_proj"), inter, h)?,
                find_q4(&tensor_map, &format!("{mp}.shared_expert.up_proj"), inter, h)?,
            );
            let sh_dn = planner.plan_q4(
                arena,
                find_q4(&tensor_map, &format!("{mp}.shared_expert.down_proj"), h, inter)?,
            );

            planned_layers.push(PlannedLayer {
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

        // 3. Allocate StorageModePrivate arena buffers and pack all weights on GPU in 1 CB!
        let mut private_buffers = Vec::with_capacity(num_arenas);
        let mut arena_addrs = vec![0u64; num_arenas];
        let mut total_weight_bytes = 0u64;
        for (idx, &sz) in planner.sizes.iter().enumerate() {
            let alloc_sz = align256(sz).max(256);
            let buf = ctx.alloc_private(alloc_sz)?;
            arena_addrs[idx] = buf.gpuAddress();
            total_weight_bytes += alloc_sz as u64;
            private_buffers.push(buf);
        }

        // Staging args buffer for pack dispatches (16-byte slots, untracked)
        let args_buf = ctx.alloc_shared_untracked((planner.jobs.len() * 16).max(256))?;
        let args_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*args_buf);
        staging_rs.addAllocation(args_alloc);
        staging_rs.commit();
        staging_rs.requestResidency();
        ctx.commit_residency();

        let pack_lib = ctx.compile_library(PACK_SHADER)?;
        let p_pack_q4 = ctx.make_pipeline(&pack_lib, "pack_q4_rows", false, None)?;
        let p_pack_q3 = ctx.make_pipeline(&pack_lib, "pack_q4_to_q3_rows", false, None)?;
        let p_pack_gu = ctx.make_pipeline(&pack_lib, "pack_q4_gate_up_rows", false, None)?;
        let p_pack_gu3 = ctx.make_pipeline(&pack_lib, "pack_q4_to_q3_gate_up_rows", false, None)?;
        let p_pack_q8 = ctx.make_pipeline(&pack_lib, "pack_q8_router_rows", false, None)?;
        let p_copy_u32 = ctx.make_pipeline(&pack_lib, "copy_raw_u32", false, None)?;

        {
            let args_ptr = args_buf.contents().as_ptr() as *mut u8;
            let cb = ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
            let enc = cb.computeCommandEncoder().ok_or("pack computeCommandEncoder failed")?;

            for (job_idx, job) in planner.jobs.iter().enumerate() {
                let arg_off = (job_idx * 16) as u64;
                match *job {
                    PackJob::Q4 { w, s, b, dst_arena, dst_off, total_rows, k } => {
                        unsafe {
                            *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                PackQ4Args { total_rows, k };
                        }
                        enc.setComputePipelineState(&p_pack_q4);
                        ctx.bind_addr(w, 0);
                        ctx.bind_addr(s, 1);
                        ctx.bind_addr(b, 2);
                        ctx.bind_addr(arena_addrs[dst_arena] + dst_off as u64, 3);
                        ctx.bind_addr(args_buf.gpuAddress() + arg_off, 4);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((total_rows as usize + 7) / 8, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    PackJob::Q3 { w, s, b, dst_arena, dst_off, total_rows, k } => {
                        unsafe {
                            *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                PackQ4Args { total_rows, k };
                        }
                        enc.setComputePipelineState(&p_pack_q3);
                        ctx.bind_addr(w, 0);
                        ctx.bind_addr(s, 1);
                        ctx.bind_addr(b, 2);
                        ctx.bind_addr(arena_addrs[dst_arena] + dst_off as u64, 3);
                        ctx.bind_addr(args_buf.gpuAddress() + arg_off, 4);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((total_rows as usize + 7) / 8, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    PackJob::Q4GateUp { gw, gs, gb, uw, us, ub, dst_arena, dst_off, total_rows, k } => {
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
                        ctx.bind_addr(arena_addrs[dst_arena] + dst_off as u64, 6);
                        ctx.bind_addr(args_buf.gpuAddress() + arg_off, 7);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((total_rows as usize + 7) / 8, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    PackJob::Q3GateUp { gw, gs, gb, uw, us, ub, dst_arena, dst_off, total_rows, k } => {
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
                        ctx.bind_addr(arena_addrs[dst_arena] + dst_off as u64, 6);
                        ctx.bind_addr(args_buf.gpuAddress() + arg_off, 7);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((total_rows as usize + 7) / 8, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    PackJob::Q8Router { gw, gs, gb, shw, shs, shb, dst_arena, dst_off, total_rows, k } => {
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
                        ctx.bind_addr(arena_addrs[dst_arena] + dst_off as u64, 6);
                        ctx.bind_addr(args_buf.gpuAddress() + arg_off, 7);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((total_rows as usize + 7) / 8, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    PackJob::RawCopy { src, dst_arena, dst_off, count_u32 } => {
                        unsafe {
                            *(args_ptr.add(arg_off as usize) as *mut u32) = count_u32;
                        }
                        enc.setComputePipelineState(&p_copy_u32);
                        ctx.bind_addr(src, 0);
                        ctx.bind_addr(arena_addrs[dst_arena] + dst_off as u64, 1);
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

        // Release all staging shards immediately!
        staging_rs.removeAllAllocations();
        staging_rs.commit();
        drop(args_buf);
        drop(staging_buffers);
        drop(staging_rs);
        let _ = buf_slice_mut::<u8>;

        let resolve_q = |(a, off, m, k): (usize, usize, u32, u32)| QWeight {
            packed: arena_addrs[a] + off as u64,
            m,
            k,
        };
        let resolve_raw = |(a, off): (usize, usize)| arena_addrs[a] + off as u64;

        let embed_tokens = resolve_q(embed_ref);
        let final_norm = resolve_raw(final_norm_ref);
        let lm_head = resolve_q(lm_head_ref);

        let mut layers = Vec::with_capacity(num_layers);
        for pl in planned_layers {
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
}
