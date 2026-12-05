use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4CommandBuffer, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTLAllocation, MTLBuffer,
    MTLComputePipelineState, MTLResidencySet,
};
use serde_json::Value;

use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, Metal4Context};
use crate::model::{HIDDEN_SIZE, MAX_PREFILL_CHUNK, MOE_INTER};
use crate::weights::QWeight;

const PACK_SHADER: &str = include_str!("../shaders/pack.metal");
const MTP_SHADER: &str = include_str!("../shaders/qwen36_mtp.metal");

const MAX_CHAIN_SLOTS: usize = 14; // up to 6 sync + 5 draft steps + margin in 1 CB

#[repr(C)]
#[derive(Clone, Copy)]
struct PackQ4Args {
    total_rows: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpDesc {
    pub embed_p: u64,
    pub pre_fc_norm_emb: u64,
    pub pre_fc_norm_hid: u64,
    pub fc_p: u64,
    pub input_layernorm: u64,
    pub post_attention_layernorm: u64,
    pub q_p: u64,
    pub k_p: u64,
    pub v_p: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub o_p: u64,
    pub router_q4_p: u64,
    pub sw_gate_up_p: u64,
    pub sw_down_p: u64,
    pub sh_gate_up_p: u64,
    pub sh_down_p: u64,
    pub final_norm_w: u64,

    pub k_cache: u64,
    pub v_cache: u64,

    pub eh_half: u64,
    pub eh_gsum: u64,
    pub hidden: u64,
    pub qkv: u64,
    pub k_tmp: u64,
    pub v_tmp: u64,
    pub q_rope: u64,
    pub attn_half: u64,
    pub attn_gsum: u64,
    pub router_logits: u64,
    pub shared_logit: u64,
    pub inter: u64,
    pub final_scaled: u64,
    pub final_gsum: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpDraftState {
    pub abort_flag: u32,
    pub cum_p: f32,
    pub tree_ready: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpArgmaxArgs {
    pub vocab_size: u32,
    pub step_idx: u32,
    pub min_cont_prob: f32,
    pub min_tree_sum: f32,
    pub use_dvocab: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct MtpDraftCand {
    pub tok1: u32,
    pub p1: f32,
    pub tok2: u32,
    pub p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpStepArgs {
    pub pos: u32,
    pub max_seq: u32,
    pub write_final_norm: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpBatchArgs {
    pub b: u32,
    pub eps: f32,
}

#[derive(Clone)]
pub struct MtpSnapshot {
    pub pos: usize,
    pub has_last_h: bool,
    pub last_h: Vec<f32>,
    pub kv_k: Vec<u8>,
    pub kv_v: Vec<u8>,
}

impl MtpSnapshot {
    pub fn approx_bytes(&self) -> usize {
        self.kv_k.len() + self.kv_v.len() + self.last_h.len() * 4
    }
}

pub struct MtpWeights {
    #[allow(dead_code)]
    private_arena: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub total_weight_bytes: u64,
    pub load_seconds: f64,
    pub pre_fc_norm_emb: u64,
    pub pre_fc_norm_hid: u64,
    pub fc: QWeight,
    pub input_layernorm: u64,
    pub post_attention_layernorm: u64,
    pub q_proj: QWeight,
    pub k_proj: QWeight,
    pub v_proj: QWeight,
    pub q_norm: u64,
    pub k_norm: u64,
    pub o_proj: QWeight,
    pub router_q4_p: u64,
    pub switch_gate_up: QWeight,
    pub switch_down: QWeight,
    pub shared_gate_up: QWeight,
    pub shared_down: QWeight,
    pub final_norm: u64,
}

pub struct MtpState {
    pub weights: MtpWeights,
    pub max_seq: usize,
    pub pos: u32,
    pub has_last_h: bool,
    pub last_h_cpu: Vec<f32>,
    pub pending_sync: Vec<(u32, Vec<f32>)>,

    pub p_step: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_prep_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[allow(dead_code)]
    pub p_router_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_argmax_prob_part: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_argmax_prob_final: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_lm_head_h4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    pub k_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub v_cache: Retained<ProtocolObject<dyn MTLBuffer>>,

    // Persistent step scratch (kept alive for GPU residency pointers in MtpDesc)
    pub desc_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub eh_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub eh_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub hidden: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub qkv: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub attn_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub shared_logit: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub final_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub final_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,

    // Chaining slots (stride 64 B for tokens/args/barriers, stride 8192 B for sync_h)
    pub last_h_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub sync_toks: Retained<ProtocolObject<dyn MTLBuffer>>,   // MAX_CHAIN_SLOTS * 64 B
    pub sync_h: Retained<ProtocolObject<dyn MTLBuffer>>,      // 4 * 2048 * 4 B
    pub draft_toks: Retained<ProtocolObject<dyn MTLBuffer>>,  // 4 * 64 B ([top1, top2])
    pub draft_vals: Retained<ProtocolObject<dyn MTLBuffer>>,  // 4 * 64 B ([p1, p2])
    pub argmax_part_sum: Retained<ProtocolObject<dyn MTLBuffer>>, // 64 * 4 B
    pub argmax_part_val2: Retained<ProtocolObject<dyn MTLBuffer>>, // 64 * 4 B
    pub argmax_part_idx2: Retained<ProtocolObject<dyn MTLBuffer>>, // 64 * 4 B
    pub draft_state: Retained<ProtocolObject<dyn MTLBuffer>>,      // 64 B (MtpDraftState)
    pub indirect_args: Retained<ProtocolObject<dyn MTLBuffer>>,    // 8 * 16 B (indirect dispatch args for d=1, d=2)
    pub am_args_buf: Retained<ProtocolObject<dyn MTLBuffer>>, // 6 * 64 B (per-step MtpArgmaxArgs)
    pub dvocab_ids: Retained<ProtocolObject<dyn MTLBuffer>>,  // MAX_DVOCAB_ENTRIES * 4 B
    pub dvocab_len: u32,
    pub dvocab_active: bool,
    pub grid_bars: Retained<ProtocolObject<dyn MTLBuffer>>,   // MAX_CHAIN_SLOTS * 64 B
    pub step_args: Retained<ProtocolObject<dyn MTLBuffer>>,   // MAX_CHAIN_SLOTS * 64 B

    // Batched prefill scratch (reuses target engine's pf_scratch for rest of layer)
    pub pf_toks: Retained<ProtocolObject<dyn MTLBuffer>>,     // MAX_PREFILL_CHUNK * 4 B
    pub pf_h_in: Retained<ProtocolObject<dyn MTLBuffer>>,     // MAX_PREFILL_CHUNK * 2048 * 4 B
    pub pf_eh: Retained<ProtocolObject<dyn MTLBuffer>>,       // MAX_PREFILL_CHUNK * 4096 * 4 B
    pub pf_batch_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub pf_args_fc: Retained<ProtocolObject<dyn MTLBuffer>>,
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

fn require_tensor<'a>(
    map: &'a HashMap<String, TensorEntry>,
    name: &str,
    expected_dtype: &str,
    expected_shape: &[usize],
) -> Result<&'a TensorEntry, String> {
    let t = map
        .get(name)
        .ok_or_else(|| format!("MTP missing tensor: {name}"))?;
    if t.dtype != expected_dtype {
        return Err(format!(
            "MTP tensor {name} dtype mismatch: expected {expected_dtype}, got {}",
            t.dtype
        ));
    }
    if t.shape != expected_shape {
        return Err(format!(
            "MTP tensor {name} shape mismatch: expected {expected_shape:?}, got {:?}",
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

fn find_q4(map: &HashMap<String, TensorEntry>, prefix: &str, m: usize, k: usize) -> Result<RawQ4, String> {
    let w = require_tensor(map, &format!("{prefix}.weight"), "U32", &[m, k / 8])?;
    let s = require_tensor(map, &format!("{prefix}.scales"), "BF16", &[m, k / 64])?;
    let b = require_tensor(map, &format!("{prefix}.biases"), "BF16", &[m, k / 64])?;
    Ok(RawQ4 { w: w.gpu_addr, s: s.gpu_addr, b: b.gpu_addr, total_rows: m, m: m as u32, k: k as u32 })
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
    Ok(RawQ4 { w: w.gpu_addr, s: s.gpu_addr, b: b.gpu_addr, total_rows: e * m, m: m as u32, k: k as u32 })
}

enum MtpPackJob {
    Q4 { w: u64, s: u64, b: u64, dst_off: usize, total_rows: u32, k: u32 },
    Q4GateUp { gw: u64, gs: u64, gb: u64, uw: u64, us: u64, ub: u64, dst_off: usize, total_rows: u32, k: u32 },
    Q4Router { gw: u64, gs: u64, gb: u64, shw: u64, shs: u64, shb: u64, dst_off: usize },
    RawCopy { src: u64, dst_off: usize, count_u32: u32 },
}

impl MtpWeights {
    pub fn load(ctx: &mut Metal4Context, mtp_dir: &Path) -> Result<Self, String> {
        let t0 = Instant::now();
        let path = mtp_dir.join("model.safetensors");
        let mut file = File::open(&path)
            .map_err(|e| format!("Failed to open MTP safetensors {}: {e}", path.display()))?;

        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("MTP header len read failed: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; header_len];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("MTP header read failed: {e}"))?;
        let data_start = 8u64 + header_len as u64;

        let hdr: Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| format!("MTP header JSON parse failed: {e}"))?;
        let obj = hdr.as_object().ok_or("MTP header is not an object")?;

        let mut items: Vec<(u64, u64, String, String, Vec<usize>)> = Vec::with_capacity(obj.len());
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = meta["dtype"].as_str().ok_or("MTP missing dtype")?.to_string();
            let shape: Vec<usize> = meta["shape"]
                .as_array()
                .ok_or("MTP missing shape")?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = meta["data_offsets"].as_array().ok_or("MTP missing data_offsets")?;
            items.push((
                offs[0].as_u64().unwrap_or(0),
                offs[1].as_u64().unwrap_or(0),
                name.clone(),
                dtype,
                shape,
            ));
        }
        items.sort_by_key(|x| x.0);

        let mut cur_off = 0usize;
        let mut copy_jobs = Vec::with_capacity(items.len());
        let mut entry_meta = Vec::with_capacity(items.len());
        for (start, end, name, dtype, shape) in items {
            let len = (end - start) as usize;
            let dst_off = align64(cur_off);
            copy_jobs.push((data_start + start, dst_off, len));
            entry_meta.push((name, dst_off, dtype, shape, len));
            cur_off = dst_off + len;
        }
        let staging_bytes = align64(cur_off).max(64);

        let staging_rs = ctx.new_residency_set(4)?;
        let staging_buf = ctx.alloc_shared_untracked(staging_bytes)?;
        let st_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*staging_buf);
        staging_rs.addAllocation(st_alloc);

        let base_gpu = staging_buf.gpuAddress();
        let base_ptr = staging_buf.contents().as_ptr() as *mut u8;
        for (file_off, dst_off, len) in copy_jobs {
            let slice = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(dst_off), len) };
            file.read_exact_at(slice, file_off)
                .map_err(|e| format!("MTP pread failed @ {file_off}: {e}"))?;
        }

        let mut tensor_map: HashMap<String, TensorEntry> = HashMap::with_capacity(entry_meta.len());
        for (name, dst_off, dtype, shape, len) in entry_meta {
            tensor_map.insert(
                name,
                TensorEntry {
                    gpu_addr: base_gpu + dst_off as u64,
                    dtype,
                    shape,
                    byte_len: len,
                },
            );
        }

        // Plan single StorageModePrivate arena (~475 MB)
        struct MtpPlanner {
            arena_sz: usize,
            jobs: Vec<MtpPackJob>,
        }
        impl MtpPlanner {
            fn reserve(&mut self, bytes: usize) -> usize {
                let off = align256(self.arena_sz);
                self.arena_sz = off + bytes;
                off
            }
            fn plan_raw(&mut self, entry: &TensorEntry) -> usize {
                assert_eq!(entry.byte_len % 4, 0);
                let off = self.reserve(entry.byte_len);
                self.jobs.push(MtpPackJob::RawCopy {
                    src: entry.gpu_addr,
                    dst_off: off,
                    count_u32: (entry.byte_len / 4) as u32,
                });
                off
            }
            fn plan_q4(&mut self, raw: RawQ4) -> (usize, u32, u32) {
                let bytes = packed_q4_bytes(raw.total_rows, raw.k as usize);
                let off = self.reserve(bytes);
                self.jobs.push(MtpPackJob::Q4 {
                    w: raw.w,
                    s: raw.s,
                    b: raw.b,
                    dst_off: off,
                    total_rows: raw.total_rows as u32,
                    k: raw.k,
                });
                (off, raw.m, raw.k)
            }
            fn plan_q4_gu(&mut self, gate: RawQ4, up: RawQ4) -> (usize, u32, u32) {
                let bytes = packed_q4_bytes(gate.total_rows, gate.k as usize) * 2;
                let off = self.reserve(bytes);
                self.jobs.push(MtpPackJob::Q4GateUp {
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
            fn plan_q4_router(&mut self, gate: RawQ4, sh_gate: RawQ4) -> usize {
                let off = self.reserve(257 * 1152);
                self.jobs.push(MtpPackJob::Q4Router {
                    gw: gate.w,
                    gs: gate.s,
                    gb: gate.b,
                    shw: sh_gate.w,
                    shs: sh_gate.s,
                    shb: sh_gate.b,
                    dst_off: off,
                });
                off
            }
        }

        let mut planner = MtpPlanner { arena_sz: 0, jobs: Vec::with_capacity(32) };

        const H: usize = HIDDEN_SIZE;
        const I: usize = MOE_INTER;
        const E: usize = 256;

        let pre_fc_emb_off = planner.plan_raw(require_tensor(&tensor_map, "pre_fc_norm_embedding.weight", "BF16", &[H])?);
        let pre_fc_hid_off = planner.plan_raw(require_tensor(&tensor_map, "pre_fc_norm_hidden.weight", "BF16", &[H])?);
        let final_norm_off = planner.plan_raw(require_tensor(&tensor_map, "norm.weight", "BF16", &[H])?);
        let in_ln_off = planner.plan_raw(require_tensor(&tensor_map, "layers.0.input_layernorm.weight", "BF16", &[H])?);
        let post_ln_off = planner.plan_raw(require_tensor(&tensor_map, "layers.0.post_attention_layernorm.weight", "BF16", &[H])?);
        let q_norm_off = planner.plan_raw(require_tensor(&tensor_map, "layers.0.self_attn.q_norm.weight", "BF16", &[256])?);
        let k_norm_off = planner.plan_raw(require_tensor(&tensor_map, "layers.0.self_attn.k_norm.weight", "BF16", &[256])?);

        let fc_ref = planner.plan_q4(find_q4(&tensor_map, "fc", H, 4096)?);
        let q_ref = planner.plan_q4(find_q4(&tensor_map, "layers.0.self_attn.q_proj", 8192, H)?);
        let k_ref = planner.plan_q4(find_q4(&tensor_map, "layers.0.self_attn.k_proj", 512, H)?);
        let v_ref = planner.plan_q4(find_q4(&tensor_map, "layers.0.self_attn.v_proj", 512, H)?);
        let o_ref = planner.plan_q4(find_q4(&tensor_map, "layers.0.self_attn.o_proj", H, 4096)?);

        let router_off = planner.plan_q4_router(
            find_q4(&tensor_map, "layers.0.mlp.gate", E, H)?,
            find_q4(&tensor_map, "layers.0.mlp.shared_expert_gate", 1, H)?,
        );
        let sw_gu_ref = planner.plan_q4_gu(
            find_q4_3d(&tensor_map, "layers.0.mlp.switch_mlp.gate_proj", E, I, H)?,
            find_q4_3d(&tensor_map, "layers.0.mlp.switch_mlp.up_proj", E, I, H)?,
        );
        let sw_dn_ref = planner.plan_q4(find_q4_3d(&tensor_map, "layers.0.mlp.switch_mlp.down_proj", E, H, I)?);
        let sh_gu_ref = planner.plan_q4_gu(
            find_q4(&tensor_map, "layers.0.mlp.shared_expert.gate_proj", I, H)?,
            find_q4(&tensor_map, "layers.0.mlp.shared_expert.up_proj", I, H)?,
        );
        let sh_dn_ref = planner.plan_q4(find_q4(&tensor_map, "layers.0.mlp.shared_expert.down_proj", H, I)?);

        let jobs = planner.jobs;
        let alloc_sz = align256(planner.arena_sz).max(256);
        let private_arena = ctx.alloc_private(alloc_sz)?;
        let arena_addr = private_arena.gpuAddress();

        let args_buf = ctx.alloc_shared_untracked((jobs.len() * 16).max(256))?;
        let args_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*args_buf);
        staging_rs.addAllocation(args_alloc);
        staging_rs.commit();
        staging_rs.requestResidency();
        ctx.commit_residency();

        let pack_lib = ctx.compile_library(PACK_SHADER)?;
        let p_pack_q4 = ctx.make_pipeline(&pack_lib, "pack_q4_rows", false, None)?;
        let p_pack_gu = ctx.make_pipeline(&pack_lib, "pack_q4_gate_up_rows", false, None)?;
        let p_pack_r4 = ctx.make_pipeline(&pack_lib, "pack_q4_router_rows", false, None)?;
        let p_copy_u32 = ctx.make_pipeline(&pack_lib, "copy_raw_u32", false, None)?;

        {
            let args_ptr = args_buf.contents().as_ptr() as *mut u8;
            let cb = ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
            let enc = cb.computeCommandEncoder().ok_or("MTP pack encoder failed")?;

            for (idx, job) in jobs.iter().enumerate() {
                let arg_off = (idx * 16) as u64;
                match *job {
                    MtpPackJob::Q4 { w, s, b, dst_off, total_rows, k } => {
                        unsafe {
                            *(args_ptr.add(arg_off as usize) as *mut PackQ4Args) =
                                PackQ4Args { total_rows, k };
                        }
                        enc.setComputePipelineState(&p_pack_q4);
                        ctx.bind_addr(w, 0);
                        ctx.bind_addr(s, 1);
                        ctx.bind_addr(b, 2);
                        ctx.bind_addr(arena_addr + dst_off as u64, 3);
                        ctx.bind_addr(args_buf.gpuAddress() + arg_off, 4);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((total_rows as usize + 7) / 8, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    MtpPackJob::Q4GateUp { gw, gs, gb, uw, us, ub, dst_off, total_rows, k } => {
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
                        ctx.bind_addr(arena_addr + dst_off as u64, 6);
                        ctx.bind_addr(args_buf.gpuAddress() + arg_off, 7);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((total_rows as usize + 7) / 8, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    MtpPackJob::Q4Router { gw, gs, gb, shw, shs, shb, dst_off } => {
                        enc.setComputePipelineState(&p_pack_r4);
                        ctx.bind_addr(gw, 0);
                        ctx.bind_addr(gs, 1);
                        ctx.bind_addr(gb, 2);
                        ctx.bind_addr(shw, 3);
                        ctx.bind_addr(shs, 4);
                        ctx.bind_addr(shb, 5);
                        ctx.bind_addr(arena_addr + dst_off as u64, 6);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((257 + 7) / 8, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    MtpPackJob::RawCopy { src, dst_off, count_u32 } => {
                        unsafe {
                            *(args_ptr.add(arg_off as usize) as *mut u32) = count_u32;
                        }
                        enc.setComputePipelineState(&p_copy_u32);
                        ctx.bind_addr(src, 0);
                        ctx.bind_addr(arena_addr + dst_off as u64, 1);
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
        drop(staging_buf);
        drop(staging_rs);

        let rq = |(off, m, k): (usize, u32, u32)| QWeight {
            packed: arena_addr + off as u64,
            m,
            k,
        };

        Ok(Self {
            private_arena,
            total_weight_bytes: alloc_sz as u64,
            load_seconds: t0.elapsed().as_secs_f64(),
            pre_fc_norm_emb: arena_addr + pre_fc_emb_off as u64,
            pre_fc_norm_hid: arena_addr + pre_fc_hid_off as u64,
            fc: rq(fc_ref),
            input_layernorm: arena_addr + in_ln_off as u64,
            post_attention_layernorm: arena_addr + post_ln_off as u64,
            q_proj: rq(q_ref),
            k_proj: rq(k_ref),
            v_proj: rq(v_ref),
            q_norm: arena_addr + q_norm_off as u64,
            k_norm: arena_addr + k_norm_off as u64,
            o_proj: rq(o_ref),
            router_q4_p: arena_addr + router_off as u64,
            switch_gate_up: rq(sw_gu_ref),
            switch_down: rq(sw_dn_ref),
            shared_gate_up: rq(sh_gu_ref),
            shared_down: rq(sh_dn_ref),
            final_norm: arena_addr + final_norm_off as u64,
        })
    }
}

impl MtpState {
    pub fn load(
        ctx: &mut Metal4Context,
        mtp_dir: &Path,
        embed_packed: u64,
        max_seq: usize,
        backbone_ne_bits: usize,
    ) -> Result<Self, String> {
        let weights = MtpWeights::load(ctx, mtp_dir)?;
        let mtp_src = format!("#define Q36_NE_BITS {backbone_ne_bits}u\n{MTP_SHADER}");
        let lib = ctx.compile_library(&mtp_src)?;
        let p_step = ctx.make_pipeline(&lib, "mtp_step_persistent", true, None)?;
        let p_prep_batch = ctx.make_pipeline(&lib, "mtp_prep_concat_batch", false, None)?;
        let p_router_batch = ctx.make_pipeline(&lib, "mtp_q4_router_batch", false, None)?;
        let p_argmax_prob_part = ctx.make_pipeline(&lib, "mtp_argmax_prob_part", false, None)?;
        let p_argmax_prob_final = ctx.make_pipeline(&lib, "mtp_argmax_prob_final", false, None)?;
        let p_lm_head_h4 = ctx.make_pipeline(&lib, "mtp_lm_head_h4", false, None)?;

        let k_cache = ctx.alloc_shared_zeroed(2 * max_seq * 256 * 2)?;
        let v_cache = ctx.alloc_shared_zeroed(2 * max_seq * 256 * 2)?;

        let eh_half = ctx.alloc_shared_zeroed(4096 * 2)?;
        let eh_gsum = ctx.alloc_shared_zeroed(64 * 4)?;
        let hidden = ctx.alloc_shared_zeroed(HIDDEN_SIZE * 4)?;
        let qkv = ctx.alloc_shared_zeroed(8192 * 4)?;
        let k_tmp = ctx.alloc_shared_zeroed(512 * 4)?;
        let v_tmp = ctx.alloc_shared_zeroed(512 * 4)?;
        let q_rope = ctx.alloc_shared_zeroed(4096 * 4)?;
        let attn_half = ctx.alloc_shared_zeroed(4096 * 2)?;
        let attn_gsum = ctx.alloc_shared_zeroed(64 * 4)?;
        let router_logits = ctx.alloc_shared_zeroed(256 * 4)?;
        let shared_logit = ctx.alloc_shared_zeroed(64)?;
        let inter = ctx.alloc_shared_zeroed(9 * MOE_INTER * 2)?;
        let final_scaled = ctx.alloc_shared_zeroed(HIDDEN_SIZE * 4)?;
        let final_gsum = ctx.alloc_shared_zeroed(32 * 4)?;
        let draft_state = ctx.alloc_shared_zeroed(64)?;

        let desc_buf = ctx.alloc_shared_zeroed(std::mem::size_of::<MtpDesc>().max(256))?;
        buf_slice_mut::<MtpDesc>(&desc_buf, 1)[0] = MtpDesc {
            embed_p: embed_packed,
            pre_fc_norm_emb: weights.pre_fc_norm_emb,
            pre_fc_norm_hid: weights.pre_fc_norm_hid,
            fc_p: weights.fc.packed,
            input_layernorm: weights.input_layernorm,
            post_attention_layernorm: weights.post_attention_layernorm,
            q_p: weights.q_proj.packed,
            k_p: weights.k_proj.packed,
            v_p: weights.v_proj.packed,
            q_norm: weights.q_norm,
            k_norm: weights.k_norm,
            o_p: weights.o_proj.packed,
            router_q4_p: weights.router_q4_p,
            sw_gate_up_p: weights.switch_gate_up.packed,
            sw_down_p: weights.switch_down.packed,
            sh_gate_up_p: weights.shared_gate_up.packed,
            sh_down_p: weights.shared_down.packed,
            final_norm_w: weights.final_norm,
            k_cache: k_cache.gpuAddress(),
            v_cache: v_cache.gpuAddress(),
            eh_half: eh_half.gpuAddress(),
            eh_gsum: eh_gsum.gpuAddress(),
            hidden: hidden.gpuAddress(),
            qkv: qkv.gpuAddress(),
            k_tmp: k_tmp.gpuAddress(),
            v_tmp: v_tmp.gpuAddress(),
            q_rope: q_rope.gpuAddress(),
            attn_half: attn_half.gpuAddress(),
            attn_gsum: attn_gsum.gpuAddress(),
            router_logits: router_logits.gpuAddress(),
            shared_logit: shared_logit.gpuAddress(),
            inter: inter.gpuAddress(),
            final_scaled: final_scaled.gpuAddress(),
            final_gsum: final_gsum.gpuAddress(),
        };

        let last_h_buf = ctx.alloc_shared_zeroed(HIDDEN_SIZE * 4)?;
        let sync_toks = ctx.alloc_shared_zeroed(MAX_CHAIN_SLOTS * 64)?;
        let sync_h = ctx.alloc_shared_zeroed(6 * HIDDEN_SIZE * 4)?;
        let draft_toks = ctx.alloc_shared_zeroed(6 * 64)?;
        let draft_vals = ctx.alloc_shared_zeroed(6 * 64)?;
        let argmax_part_sum = ctx.alloc_shared_zeroed(64 * 4)?;
        let argmax_part_val2 = ctx.alloc_shared_zeroed(64 * 4)?;
        let argmax_part_idx2 = ctx.alloc_shared_zeroed(64 * 4)?;
        let indirect_args = ctx.alloc_shared_zeroed(16 * 16)?;
        let am_args_buf = ctx.alloc_shared_zeroed(6 * 64)?;
        let dvocab_ids = ctx.alloc_shared_zeroed(MAX_DVOCAB_ENTRIES * 4)?;
        let grid_bars = ctx.alloc_shared_zeroed(MAX_CHAIN_SLOTS * 64)?;
        let step_args = ctx.alloc_shared_zeroed(MAX_CHAIN_SLOTS * 64)?;

        let c = MAX_PREFILL_CHUNK;
        let pf_toks = ctx.alloc_shared_zeroed(c * 4)?;
        let pf_h_in = ctx.alloc_shared_zeroed(c * HIDDEN_SIZE * 4)?;
        let pf_eh = ctx.alloc_shared_zeroed(c * 4096 * 4)?;
        let pf_batch_args = ctx.alloc_shared_zeroed(64)?;
        let pf_args_fc = ctx.alloc_shared_zeroed(64)?;

        ctx.commit_residency();

        Ok(Self {
            weights,
            max_seq,
            pos: 0,
            has_last_h: false,
            last_h_cpu: vec![0.0f32; HIDDEN_SIZE],
            pending_sync: Vec::with_capacity(16),
            p_step,
            p_prep_batch,
            p_router_batch,
            p_argmax_prob_part,
            p_argmax_prob_final,
            p_lm_head_h4,
            k_cache,
            v_cache,
            desc_buf,
            eh_half,
            eh_gsum,
            hidden,
            qkv,
            k_tmp,
            v_tmp,
            q_rope,
            attn_half,
            attn_gsum,
            router_logits,
            shared_logit,
            inter,
            final_scaled,
            final_gsum,
            last_h_buf,
            sync_toks,
            sync_h,
            draft_toks,
            draft_vals,
            argmax_part_sum,
            argmax_part_val2,
            argmax_part_idx2,
            draft_state,
            indirect_args,
            am_args_buf,
            dvocab_ids,
            dvocab_len: 0,
            dvocab_active: false,
            grid_bars,
            step_args,
            pf_toks,
            pf_h_in,
            pf_eh,
            pf_batch_args,
            pf_args_fc,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.has_last_h = false;
        self.pending_sync.clear();
    }

    pub fn set_last_h_from_buf(&mut self, buf: &ProtocolObject<dyn MTLBuffer>, float_offset: usize) {
        let src = buf_slice::<f32>(buf, float_offset + HIDDEN_SIZE);
        let h_slice = &src[float_offset..float_offset + HIDDEN_SIZE];
        self.last_h_cpu.copy_from_slice(h_slice);
        buf_slice_mut::<f32>(&self.last_h_buf, HIDDEN_SIZE).copy_from_slice(h_slice);
        self.has_last_h = true;
    }

    pub fn snapshot(&self) -> MtpSnapshot {
        let kv_len = self.pos as usize;
        let head_stride = self.max_seq * 256 * 2;
        let head_copy = kv_len * 256 * 2;
        let mut kv_k = vec![0u8; 2 * head_copy];
        let mut kv_v = vec![0u8; 2 * head_copy];
        if kv_len > 0 {
            unsafe {
                let ksrc = self.k_cache.contents().as_ptr() as *const u8;
                let vsrc = self.v_cache.contents().as_ptr() as *const u8;
                for h in 0..2 {
                    std::ptr::copy_nonoverlapping(
                        ksrc.add(h * head_stride),
                        kv_k.as_mut_ptr().add(h * head_copy),
                        head_copy,
                    );
                    std::ptr::copy_nonoverlapping(
                        vsrc.add(h * head_stride),
                        kv_v.as_mut_ptr().add(h * head_copy),
                        head_copy,
                    );
                }
            }
        }
        MtpSnapshot {
            pos: kv_len,
            has_last_h: self.has_last_h,
            last_h: self.last_h_cpu.clone(),
            kv_k,
            kv_v,
        }
    }

    pub fn restore(&mut self, snap: &MtpSnapshot) {
        self.pos = snap.pos as u32;
        self.has_last_h = snap.has_last_h;
        self.pending_sync.clear();
        if snap.last_h.len() == HIDDEN_SIZE {
            self.last_h_cpu.copy_from_slice(&snap.last_h);
            buf_slice_mut::<f32>(&self.last_h_buf, HIDDEN_SIZE).copy_from_slice(&snap.last_h);
        }
        let head_stride = self.max_seq * 256 * 2;
        let head_copy = snap.pos * 256 * 2;
        if snap.pos > 0 {
            unsafe {
                let kdst = self.k_cache.contents().as_ptr() as *mut u8;
                let vdst = self.v_cache.contents().as_ptr() as *mut u8;
                for h in 0..2 {
                    std::ptr::copy_nonoverlapping(
                        snap.kv_k.as_ptr().add(h * head_copy),
                        kdst.add(h * head_stride),
                        head_copy,
                    );
                    std::ptr::copy_nonoverlapping(
                        snap.kv_v.as_ptr().add(h * head_copy),
                        vdst.add(h * head_stride),
                        head_copy,
                    );
                }
            }
        }
    }
}

/// Default trimmed MTP draft vocabulary size (empirically fastest on Qwen BPE: 65,536 base +
/// special control tokens + prompt-specific rare tokens via `dvocab_ids` remap table; target
/// model still verifies over the full 248K vocabulary with 100% lossless output).
pub const DEFAULT_MTP_VOCAB_LIMIT: u32 = 65_536;
pub const MAX_DVOCAB_ENTRIES: usize = 73_728;

/// Automatically select pruned MTP vocabulary for Latin/English/code/math prompts,
/// falling back to full `vocab_size` if the prompt contains many CJK/non-Latin tokens (`>= 98_304` and `< 248_044`).
pub fn choose_mtp_vocab_limit(prompt_tokens: &[u32], vocab_size: usize) -> u32 {
    let full = vocab_size as u32;
    if let Ok(s) = std::env::var("SINTER_MTP_DVOCAB") {
        if let Ok(v) = s.trim().parse::<u32>() {
            return if v == 0 { full } else { v.min(full) };
        }
    }
    let non_latin = prompt_tokens
        .iter()
        .filter(|&&t| t >= 98_304 && t < 248_044)
        .count();
    if non_latin > 8 {
        full
    } else {
        DEFAULT_MTP_VOCAB_LIMIT.min(full)
    }
}

impl MtpState {
    /// Populate the GPU `dvocab_ids` remap table with `[0..base_limit)` + essential special control
    /// tokens (`eos_ids`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`) + any unique rare
    /// tokens present in `prompt_tokens`. Sorted ascending so `lm_head` DRAM reads stay sequential.
    pub fn prepare_dvocab(
        &mut self,
        prompt_tokens: &[u32],
        eos_ids: &[u32],
        vocab_size: usize,
        requested_limit: u32,
    ) -> u32 {
        let full = vocab_size as u32;
        if requested_limit == 0 || requested_limit >= full || requested_limit as usize >= MAX_DVOCAB_ENTRIES {
            self.dvocab_active = false;
            self.dvocab_len = full;
            return full;
        }
        let mut extras: Vec<u32> = Vec::with_capacity(128);
        for &e in eos_ids {
            if e >= requested_limit && e < full {
                extras.push(e);
            }
        }
        // Include Qwen3/3.5/3.6/4 special chat & thinking control tokens (248044..=248070)
        if full > 248_044 {
            for t in 248_044u32..full.min(248_072) {
                if t >= requested_limit {
                    extras.push(t);
                }
            }
        }
        for &t in prompt_tokens {
            if t >= requested_limit && t < full {
                extras.push(t);
            }
        }
        extras.sort_unstable();
        extras.dedup();
        let max_extras = MAX_DVOCAB_ENTRIES.saturating_sub(requested_limit as usize);
        extras.truncate(max_extras);

        let total = requested_limit as usize + extras.len();
        let dst = buf_slice_mut::<u32>(&self.dvocab_ids, total);
        for i in 0..(requested_limit as usize) {
            dst[i] = i as u32;
        }
        dst[requested_limit as usize..total].copy_from_slice(&extras);
        self.dvocab_len = total as u32;
        self.dvocab_active = true;
        self.dvocab_len
    }
}

/// Routing-aware EcoSpec (2026) online expert-overlap estimator (100% lossless).
/// Tracks the rolling ratio of observed unique switch experts per layer vs nominal,
/// scaling marginal MoE verification cost in `pick_optimal_spec_plan`.
pub struct EcoSpecEstimator {
    overlap_scale: f64,
    last_avg_u: f64,
    top_k_scale: f64,
}

impl EcoSpecEstimator {
    pub fn new(top_k: usize) -> Self {
        Self {
            overlap_scale: 1.0,
            last_avg_u: 0.0,
            top_k_scale: (top_k.max(1) as f64) / 8.0,
        }
    }

    pub fn observe(&mut self, batch_len: usize, avg_unique_switch_experts: f64) {
        // Measured nominal unique switch experts per layer for B=1..6 on top-8 MoE (scaled for other top_k)
        const NOMINAL_U: [f64; 7] = [0.0, 8.0, 14.0, 18.1, 20.6, 23.9, 27.4];
        if batch_len >= 2 && batch_len <= 6 && avg_unique_switch_experts > 0.0 {
            self.last_avg_u = avg_unique_switch_experts;
            let nom = NOMINAL_U[batch_len] * self.top_k_scale;
            let ratio = (avg_unique_switch_experts / nom).clamp(0.50, 1.30);
            self.overlap_scale = 0.70 * self.overlap_scale + 0.30 * ratio;
        }
    }

    pub fn scale(&self) -> f64 {
        self.overlap_scale
    }

    #[allow(dead_code)]
    pub fn last_avg_unique(&self) -> f64 {
        self.last_avg_u
    }
}

/// Optimal expected-throughput speculative batch size selector (`0..=probs.len()`).
/// Picks `k*` maximizing `E[tokens(k)] / (draft_ms + verify_ms[k])` given calibrated MTP probabilities.
pub fn pick_optimal_draft_k(probs: &[f32], draft_ms: f64) -> usize {
    const VERIFY_MS: [f64; 6] = [8.7, 13.8, 15.8, 18.4, 20.8, 22.7];
    const CAL: [f64; 5] = [0.95, 0.90, 0.85, 0.82, 0.80];

    let max_k = probs.len().min(5);
    let mut best_k = 0usize;
    let mut best_tps = 1.0 / (draft_ms + VERIFY_MS[0]);
    let mut exp_toks = 1.0f64;
    let mut cum_p = 1.0f64;

    for k in 1..=max_k {
        let p = (probs[k - 1] as f64 * CAL[k - 1]).clamp(0.0, 0.99);
        cum_p *= p;
        exp_toks += cum_p;
        let tps = exp_toks / (draft_ms + VERIFY_MS[k]);
        if tps > best_tps {
            best_tps = tps;
            best_k = k;
        }
    }
    best_k
}

/// Selected verification plan for one speculative turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecPlan {
    Abort,
    Linear(usize),
    RootSplit(u32, u32, u32),   // tree_mode=1: [t0, d1a, d2a, d1b]
    Depth1Split(u32, u32, u32), // tree_mode=2: [t0, d1a, d2a, d2b]
}

/// Unified expected-throughput selector across linear chains (k=0..5, B=1..6) AND 2-branch B=4 trees,
/// modulated by EcoSpec online expert-overlap feedback (`eco_scale`, 1.0 = nominal).
pub fn pick_optimal_spec_plan(
    cands: &[MtpDraftCand],
    draft_ms: f64,
    max_k: usize,
    eco_scale: f64,
) -> SpecPlan {
    // Base empirically measured M3 Ultra verifier wall times (ms) for B = 1, 2, 3, 4, 5, 6
    const VERIFY_MS: [f64; 6] = [8.7, 13.8, 15.8, 18.4, 20.8, 22.7];
    const TREE_EXTRA_MS: f64 = 0.20;
    const CAL: [f64; 5] = [0.95, 0.90, 0.85, 0.82, 0.80];

    let moe_mult = 0.35 + 0.65 * eco_scale.clamp(0.55, 1.35);
    let eff_verify = |k: usize| -> f64 {
        if k == 0 {
            VERIFY_MS[0]
        } else {
            VERIFY_MS[0] + (VERIFY_MS[k] - VERIFY_MS[0]) * moe_mult
        }
    };

    let max_lin = cands.len().min(max_k).min(5);
    let mut best_plan = SpecPlan::Abort;
    let mut best_tps = 1.0 / (draft_ms + eff_verify(0));

    let mut exp_toks = 1.0f64;
    let mut cum_p = 1.0f64;
    for k in 1..=max_lin {
        let p = (cands[k - 1].p1 as f64 * CAL[k - 1]).clamp(0.0, 0.99);
        cum_p *= p;
        exp_toks += cum_p;
        let tps = exp_toks / (draft_ms + eff_verify(k));
        if tps > best_tps {
            best_tps = tps;
            best_plan = SpecPlan::Linear(k);
        }
    }

    // Evaluate 4-token 2-branch trees when we have >= 2 draft steps and batch room for B=4 (max_k >= 3)
    if cands.len() >= 2 && max_k >= 3 {
        let tree_ms = eff_verify(3) + TREE_EXTRA_MS;
        let c0 = cands[0];
        let c1 = cands[1];
        let p0 = (c0.p1 as f64 * CAL[0]).clamp(0.0, 0.99);
        let p1 = (c1.p1 as f64 * CAL[1]).clamp(0.0, 0.99);

        // Tree mode 1: Root-Split [t0, d1a, d2a, d1b]
        if c0.p2 >= 0.14 && c0.tok2 != c0.tok1 {
            let p0_alt = (c0.p2 as f64 * 0.90).clamp(0.0, (0.99 - p0).max(0.0));
            let e_root = 1.0 + p0 + p0 * p1 + p0_alt;
            let tps_root = e_root / (draft_ms + tree_ms);
            if tps_root > best_tps {
                best_tps = tps_root;
                best_plan = SpecPlan::RootSplit(c0.tok1, c1.tok1, c0.tok2);
            }
        }

        // Tree mode 2: Depth-1-Split [t0, d1a, d2a, d2b]
        if c1.p2 >= 0.14 && c1.tok2 != c1.tok1 {
            let p1_alt = (c1.p2 as f64 * 0.85).clamp(0.0, (0.99 - p1).max(0.0));
            let e_d1 = 1.0 + p0 + p0 * (p1 + p1_alt);
            let tps_d1 = e_d1 / (draft_ms + tree_ms);
            if tps_d1 > best_tps {
                best_plan = SpecPlan::Depth1Split(c0.tok1, c1.tok1, c1.tok2);
            }
        }
    }

    best_plan
}
