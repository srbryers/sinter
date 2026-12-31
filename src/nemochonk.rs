use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputePipelineState};
use serde_json::Value;

use crate::config::{NemoChonkConfig, NemoChonkFfn, NemoChonkMixer};
use crate::metal4::{
    buf_slice, buf_slice_mut, mtl_size, ComputeEncoder, DecodeCommandSlot, Metal4Context,
};
use crate::model::StateSnapshot;

pub const NEMOCHONK_MAX_BATCH_SLOTS: usize = 4;
pub const NEMOCHONK_MAX_SPEC_B: usize = 1;

const NEMOCHONK_SHADER: &str = include_str!("../shaders/nemochonk.metal");

// -----------------------------------------------------------------------------
// Metal kernel constant-buffer argument structs (16-byte aligned)
// -----------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedInitArgs {
    token_id: u32,
    hidden_size: u32,
    num_streams: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WideReadNormArgs {
    hidden_size: u32,
    num_streams: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WideWriteArgs {
    hidden_size: u32,
    num_streams: u32,
    max_forget: f32,
    has_extra: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16GemvArgs {
    m: u32,
    k: u32,
    act_mode: u32,
    clamp_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormArgs {
    dim: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Conv1dArgs {
    dim: u32,
    kernel_size: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpRecurArgs {
    num_heads: u32,
    k_dim: u32,
    v_dim: u32,
    num_householder: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatedNormArgs {
    num_groups: u32,
    group_size: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MqaStoreArgs {
    pos: u32,
    head_dim: u32,
    idx_head_dim: u32,
    has_indexer: u32,
    idx_eps: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormArgs {
    dim: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaScoreArgs {
    seq_len: u32,
    n_heads: u32,
    weights_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MqaAttnArgs {
    count: u32,
    use_topk: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RouterTopkArgs {
    num_experts: u32,
    top_k: u32,
    routed_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Mxfp4W1Args {
    n: u32,
    k: u32,
    clamp_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Mxfp4W2Args {
    n: u32,
    k: u32,
    top_k: u32,
    _pad: u32,
}

// -----------------------------------------------------------------------------
// Zero-allocation per-command-buffer constant args arena
// -----------------------------------------------------------------------------

struct ArgsArena {
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    base_gpu: u64,
    cap: usize,
    offset: usize,
}

impl ArgsArena {
    fn new(ctx: &Metal4Context, cap: usize) -> Result<Self, String> {
        let buf = ctx.alloc_shared(cap)?;
        let base_gpu = buf.gpuAddress();
        Ok(Self {
            buf,
            base_gpu,
            cap,
            offset: 0,
        })
    }

    #[inline]
    fn reset(&mut self) {
        self.offset = 0;
    }

    #[inline]
    fn push<T: Copy>(&mut self, val: &T) -> u64 {
        let sz = std::mem::size_of::<T>();
        let aligned = (sz + 15) & !15;
        debug_assert!(self.offset + aligned <= self.cap, "ArgsArena overflow");
        let off = self.offset;
        self.offset += aligned;
        unsafe {
            let dst = (self.buf.contents().as_ptr() as *mut u8).add(off) as *mut T;
            std::ptr::write(dst, *val);
        }
        self.base_gpu + off as u64
    }
}

// -----------------------------------------------------------------------------
// Weight descriptors & parallel direct-to-GPU safetensors loader
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct WideConnWeights {
    read_logit: u64,
    write_logit: u64,
    retention_logit: u64,
}

#[derive(Clone, Copy)]
struct GdpWeights {
    wq: u64,
    wk: u64,
    wv: u64,
    wo_gate: u64,
    w_decay: u64,
    w_beta: u64,
    q_conv1d: u64,
    k_conv1d: u64,
    v_conv1d: u64,
    a_log: u64,
    dt_bias: u64,
    o_norm: u64,
    wo: u64,
}

#[derive(Clone, Copy)]
struct IndexerWeights {
    q_input_norm_w: u64,
    q_input_norm_b: u64,
    wq_b: u64,
    wk: u64,
    k_norm_w: u64,
    k_norm_b: u64,
    weights_proj: u64,
}

#[derive(Clone, Copy)]
struct SparseMqaWeights {
    wq: u64,
    wk: u64,
    wv: u64,
    wo: u64,
    indexer: Option<IndexerWeights>,
}

#[derive(Clone, Copy)]
enum MixerWeights {
    Gdp(GdpWeights),
    SparseMqa(SparseMqaWeights),
}

#[derive(Clone, Copy)]
struct DenseFfnWeights {
    ffn_norm: u64,
    ffn_conn: WideConnWeights,
    w1: u64,
    w2: u64,
}

#[derive(Clone, Copy)]
struct ShortcutMoeWeights {
    shortcut_read_logit: u64,
    shortcut_pre_norm: u64,
    ffn_norm: u64,
    ffn_conn: WideConnWeights,
    gate: u64,
    router_biases: u64,
    down_proj: u64,
    routed_norm: u64,
    up_proj: u64,
    shared_w1: u64,
    shared_w2: u64,
    w1_weight: u64,
    w1_scale: u64,
    w2_weight: u64,
    w2_scale: u64,
}

#[derive(Clone, Copy)]
enum FfnWeights {
    None,
    Dense(DenseFfnWeights),
    ShortcutMoe(ShortcutMoeWeights),
}

#[derive(Clone, Copy)]
struct BlockWeights {
    attn_norm: u64,
    attn_conn: WideConnWeights,
    mixer: MixerWeights,
    ffn: FfnWeights,
    gdp_idx: Option<usize>,
    attn_idx: Option<usize>,
}

struct NemoChonkWeights {
    #[allow(dead_code)]
    buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    total_weight_bytes: u64,
    load_seconds: f64,
    tok_embeddings: u64,
    wide_readout_logit: u64,
    final_norm: u64,
    lm_head: u64,
    blocks: Vec<BlockWeights>,
}

#[derive(Clone)]
struct SafetensorSpec {
    shard_idx: usize,
    file_offset: u64,
    byte_len: usize,
    dtype: String,
    shape: Vec<usize>,
}

struct PreadJob {
    shard_idx: usize,
    file_offset: u64,
    byte_len: usize,
    dst_ptr: usize,
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn should_skip_tensor(name: &str) -> bool {
    name.starts_with("mtp_")
        || name.starts_with("vision_encoder.")
        || name.starts_with("patch_merger.")
        || name.starts_with("pre_mm_projector_norm.")
        || name.starts_with("vision_language_adapter.")
        || name.starts_with("mm_embeddings.vision_")
        || name.starts_with("mm_embeddings.patch_")
        || name.starts_with("mm_embeddings.pre_mm_")
        || name.ends_with(".qscale_weight")
        || name.contains(".image_tokens_fake_quantizer")
}

fn parse_safetensors_index(
    model_dir: &Path,
) -> Result<(Vec<PathBuf>, HashMap<String, SafetensorSpec>), String> {
    let index_candidates = [
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ];
    let shard_files: Vec<PathBuf> = if let Some(idx_path) = index_candidates
        .iter()
        .map(|f| model_dir.join(f))
        .find(|p| p.exists())
    {
        let raw = std::fs::read_to_string(&idx_path)
            .map_err(|e| format!("Failed reading {}: {e}", idx_path.display()))?;
        let val: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid JSON in {}: {e}", idx_path.display()))?;
        let wmap = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("{} missing weight_map", idx_path.display()))?;
        let uniq: BTreeSet<String> = wmap
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        uniq.into_iter().map(|f| model_dir.join(f)).collect()
    } else {
        let mut found: Vec<PathBuf> = std::fs::read_dir(model_dir)
            .map_err(|e| format!("Failed reading {}: {e}", model_dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        found.sort();
        if found.is_empty() {
            return Err(format!("No .safetensors files found in {}", model_dir.display()));
        }
        found
    };

    let mut specs: HashMap<String, SafetensorSpec> = HashMap::with_capacity(64_000);
    for (shard_idx, path) in shard_files.iter().enumerate() {
        let mut f =
            File::open(path).map_err(|e| format!("Failed opening {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("Failed reading header length of {}: {e}", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let data_base = 8u64 + header_len as u64;
        let mut header_bytes = vec![0u8; header_len];
        f.read_exact(&mut header_bytes)
            .map_err(|e| format!("Failed reading header of {}: {e}", path.display()))?;
        let header: Value = serde_json::from_slice(&header_bytes)
            .map_err(|e| format!("Invalid safetensors header in {}: {e}", path.display()))?;
        let obj = header
            .as_object()
            .ok_or_else(|| format!("Safetensors header not an object in {}", path.display()))?;
        for (name, meta) in obj {
            if name == "__metadata__" || should_skip_tensor(name) {
                continue;
            }
            let dtype = meta
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("Tensor `{name}` missing dtype"))?
                .to_string();
            let shape: Vec<usize> = meta
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("Tensor `{name}` missing shape"))?
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect();
            let offs = meta
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("Tensor `{name}` missing data_offsets"))?;
            let start = offs.first().and_then(|v| v.as_u64()).unwrap_or(0);
            let end = offs.get(1).and_then(|v| v.as_u64()).unwrap_or(0);
            if end < start {
                return Err(format!("Invalid data_offsets for `{name}`"));
            }
            specs.insert(
                name.clone(),
                SafetensorSpec {
                    shard_idx,
                    file_offset: data_base + start,
                    byte_len: (end - start) as usize,
                    dtype,
                    shape,
                },
            );
        }
    }
    Ok((shard_files, specs))
}

fn require_spec<'a>(
    specs: &'a HashMap<String, SafetensorSpec>,
    name: &str,
    expected_dtype: &str,
    expected_shape: &[usize],
) -> Result<&'a SafetensorSpec, String> {
    let s = specs
        .get(name)
        .ok_or_else(|| format!("Missing required NemoChonk tensor `{name}`"))?;
    if s.dtype != expected_dtype {
        return Err(format!(
            "NemoChonk tensor `{name}` dtype mismatch: expected {expected_dtype}, got {}",
            s.dtype
        ));
    }
    if s.shape != expected_shape {
        return Err(format!(
            "NemoChonk tensor `{name}` shape mismatch: expected {expected_shape:?}, got {:?}",
            s.shape
        ));
    }
    Ok(s)
}

fn pread_exact_all(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<(), String> {
    while !buf.is_empty() {
        let n = file
            .read_at(buf, offset)
            .map_err(|e| format!("pread failed at offset {offset}: {e}"))?;
        if n == 0 {
            return Err(format!("Unexpected EOF during pread at offset {offset}"));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Chunked arena builder for non-expert tensors so no single Metal buffer exceeds ~2 GiB.
struct ArenaPlanner {
    max_chunk_bytes: usize,
    chunks: Vec<Vec<(String, usize, SafetensorSpec)>>,
    chunk_sizes: Vec<usize>,
}

impl ArenaPlanner {
    fn new(max_chunk_bytes: usize) -> Self {
        Self {
            max_chunk_bytes,
            chunks: Vec::new(),
            chunk_sizes: Vec::new(),
        }
    }

    fn add(&mut self, name: &str, spec: &SafetensorSpec) -> (usize, usize) {
        let need = align256(spec.byte_len);
        if self.chunks.is_empty()
            || self.chunk_sizes.last().copied().unwrap_or(0) + need > self.max_chunk_bytes
        {
            self.chunks.push(Vec::new());
            self.chunk_sizes.push(0);
        }
        let cid = self.chunks.len() - 1;
        let off = self.chunk_sizes[cid];
        self.chunk_sizes[cid] += need;
        self.chunks[cid].push((name.to_string(), off, spec.clone()));
        (cid, off)
    }
}

fn load_nemochonk_weights(
    ctx: &Metal4Context,
    cfg: &NemoChonkConfig,
    model_dir: &Path,
) -> Result<NemoChonkWeights, String> {
    let t0 = Instant::now();
    let (shard_files, specs) = parse_safetensors_index(model_dir)?;

    let h = cfg.hidden_size;
    let s = cfg.num_residual_streams;
    let q_dim_gdp = cfg.gdp_num_qk_heads * cfg.gdp_qk_head_dim; // 3072
    let k_dim_gdp = cfg.gdp_num_qk_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim; // 9216
    let v_dim_gdp = cfg.gdp_num_v_heads * cfg.gdp_num_householder * cfg.gdp_v_head_dim; // 4608
    let gate_dim_gdp = cfg.gdp_num_v_heads * cfg.gdp_v_head_dim; // 1536
    let beta_dim_gdp = cfg.gdp_num_v_heads * cfg.gdp_num_householder; // 72
    let mqa_q_dim = cfg.num_heads * cfg.head_dim; // 4096
    let mqa_kv_dim = cfg.num_kv_heads * cfg.head_dim; // 256
    let idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim; // 512

    // Plan non-expert arenas (<= 2 GiB each).
    let mut planner = ArenaPlanner::new(2 * 1024 * 1024 * 1024);
    let mut planned: HashMap<String, (usize, usize)> = HashMap::with_capacity(2048);

    let mut plan_req = |name: &str, dtype: &str, shape: &[usize]| -> Result<(), String> {
        let spec = require_spec(&specs, name, dtype, shape)?;
        let loc = planner.add(name, spec);
        planned.insert(name.to_string(), loc);
        Ok(())
    };

    let tok_name = if specs.contains_key("tok_embeddings.weight") {
        "tok_embeddings.weight"
    } else {
        "mm_embeddings.tok_embeddings.weight"
    };
    plan_req(tok_name, "BF16", &[cfg.vocab_size, h])?;
    plan_req("wide_residual_readout.read_logit", "BF16", &[s])?;
    plan_req("norm.weight", "BF16", &[h])?;
    plan_req("output.weight", "BF16", &[cfg.vocab_size, h])?;

    for blk in &cfg.blocks {
        let m = blk.mixer_sublayer;
        plan_req(&format!("layers.{m}.attention_norm.weight"), "BF16", &[h])?;
        plan_req(
            &format!("layers.{m}.attention_connection.reader.read_logit"),
            "BF16",
            &[s],
        )?;
        plan_req(
            &format!("layers.{m}.attention_connection.writer.write_logit"),
            "BF16",
            &[s],
        )?;
        plan_req(
            &format!("layers.{m}.attention_connection.writer.discount.retention_logit"),
            "BF16",
            &[s],
        )?;

        match blk.mixer {
            NemoChonkMixer::Gdp => {
                plan_req(&format!("layers.{m}.attention.wq.weight"), "BF16", &[q_dim_gdp, h])?;
                plan_req(&format!("layers.{m}.attention.wk.weight"), "BF16", &[k_dim_gdp, h])?;
                plan_req(&format!("layers.{m}.attention.wv.weight"), "BF16", &[v_dim_gdp, h])?;
                plan_req(
                    &format!("layers.{m}.attention.wo_gate.weight"),
                    "BF16",
                    &[gate_dim_gdp, h],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.w_decay.weight"),
                    "BF16",
                    &[cfg.gdp_num_v_heads, h],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.w_beta.weight"),
                    "BF16",
                    &[beta_dim_gdp, h],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.q_conv1d.weight"),
                    "BF16",
                    &[q_dim_gdp, cfg.gdp_conv_kernel],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.k_conv1d.weight"),
                    "BF16",
                    &[k_dim_gdp, cfg.gdp_conv_kernel],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.v_conv1d.weight"),
                    "BF16",
                    &[v_dim_gdp, cfg.gdp_conv_kernel],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.decay.A_log"),
                    "BF16",
                    &[cfg.gdp_num_v_heads],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.decay.dt_bias"),
                    "BF16",
                    &[cfg.gdp_num_v_heads],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.o_norm.weight"),
                    "BF16",
                    &[gate_dim_gdp],
                )?;
                plan_req(
                    &format!("layers.{m}.attention.wo.weight"),
                    "BF16",
                    &[h, gate_dim_gdp],
                )?;
            }
            NemoChonkMixer::SparseMqa => {
                plan_req(&format!("layers.{m}.attention.wq.weight"), "BF16", &[mqa_q_dim, h])?;
                plan_req(&format!("layers.{m}.attention.wk.weight"), "BF16", &[mqa_kv_dim, h])?;
                plan_req(&format!("layers.{m}.attention.wv.weight"), "BF16", &[mqa_kv_dim, h])?;
                plan_req(&format!("layers.{m}.attention.wo.weight"), "BF16", &[h, mqa_q_dim])?;
                if blk.has_indexer {
                    plan_req(
                        &format!("layers.{m}.attention.indexer.q_input_norm.weight"),
                        "BF16",
                        &[h],
                    )?;
                    plan_req(
                        &format!("layers.{m}.attention.indexer.q_input_norm.bias"),
                        "BF16",
                        &[h],
                    )?;
                    plan_req(
                        &format!("layers.{m}.attention.indexer.wq_b.weight"),
                        "BF16",
                        &[idx_q_dim, h],
                    )?;
                    plan_req(
                        &format!("layers.{m}.attention.indexer.wk.weight"),
                        "BF16",
                        &[cfg.dsa_head_dim, h],
                    )?;
                    plan_req(
                        &format!("layers.{m}.attention.indexer.k_norm.weight"),
                        "BF16",
                        &[cfg.dsa_head_dim],
                    )?;
                    plan_req(
                        &format!("layers.{m}.attention.indexer.k_norm.bias"),
                        "BF16",
                        &[cfg.dsa_head_dim],
                    )?;
                    plan_req(
                        &format!("layers.{m}.attention.indexer.weights_proj.weight"),
                        "BF16",
                        &[cfg.dsa_n_heads, h],
                    )?;
                }
            }
        }

        match blk.ffn {
            NemoChonkFfn::None => {}
            NemoChonkFfn::Dense => {
                let f = blk.ffn_sublayer.expect("dense ffn sublayer");
                plan_req(&format!("layers.{f}.ffn_norm.weight"), "BF16", &[h])?;
                plan_req(
                    &format!("layers.{f}.ffn_connection.reader.read_logit"),
                    "BF16",
                    &[s],
                )?;
                plan_req(
                    &format!("layers.{f}.ffn_connection.writer.write_logit"),
                    "BF16",
                    &[s],
                )?;
                plan_req(
                    &format!("layers.{f}.ffn_connection.writer.discount.retention_logit"),
                    "BF16",
                    &[s],
                )?;
                plan_req(
                    &format!("layers.{f}.ffn.ffn.w1.weight"),
                    "BF16",
                    &[cfg.dense_intermediate_size, h],
                )?;
                plan_req(
                    &format!("layers.{f}.ffn.ffn.w2.weight"),
                    "BF16",
                    &[h, cfg.dense_intermediate_size],
                )?;
            }
            NemoChonkFfn::ShortcutMoe => {
                let f = blk.ffn_sublayer.expect("moe ffn sublayer");
                plan_req(&format!("layers.{f}.shortcut_moe_reader.read_logit"), "BF16", &[s])?;
                plan_req(&format!("layers.{f}.shortcut_moe_pre_norm.weight"), "BF16", &[h])?;
                plan_req(&format!("layers.{f}.ffn_norm.weight"), "BF16", &[h])?;
                plan_req(
                    &format!("layers.{f}.ffn_connection.reader.read_logit"),
                    "BF16",
                    &[s],
                )?;
                plan_req(
                    &format!("layers.{f}.ffn_connection.writer.write_logit"),
                    "BF16",
                    &[s],
                )?;
                plan_req(
                    &format!("layers.{f}.ffn_connection.writer.discount.retention_logit"),
                    "BF16",
                    &[s],
                )?;
                plan_req(
                    &format!("layers.{f}.gate.weight"),
                    "BF16",
                    &[cfg.num_experts, h],
                )?;
                plan_req(&format!("layers.{f}.router_biases"), "F32", &[cfg.num_experts])?;
                plan_req(
                    &format!("layers.{f}.routed_expert_down_proj.weight"),
                    "BF16",
                    &[cfg.expert_latent_dim, h],
                )?;
                plan_req(
                    &format!("layers.{f}.routed_expert_norm.weight"),
                    "BF16",
                    &[cfg.expert_latent_dim],
                )?;
                plan_req(
                    &format!("layers.{f}.routed_expert_up_proj.weight"),
                    "BF16",
                    &[h, cfg.expert_latent_dim],
                )?;
                plan_req(
                    &format!("layers.{f}.shared_experts.w1.weight"),
                    "BF16",
                    &[cfg.expert_hidden_dim, h],
                )?;
                plan_req(
                    &format!("layers.{f}.shared_experts.w2.weight"),
                    "BF16",
                    &[h, cfg.expert_hidden_dim],
                )?;
            }
        }
    }

    // Allocate non-expert GPU shared buffers & queue direct pread jobs
    let mut buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();
    let mut arena_gpu_bases: Vec<u64> = Vec::with_capacity(planner.chunks.len());
    let mut jobs: Vec<PreadJob> = Vec::with_capacity(60_000);
    let mut total_bytes: u64 = 0;

    for (cid, entries) in planner.chunks.iter().enumerate() {
        let sz = planner.chunk_sizes[cid].max(256);
        let buf = ctx.alloc_shared(sz)?;
        let base_ptr = buf.contents().as_ptr() as usize;
        arena_gpu_bases.push(buf.gpuAddress());
        total_bytes += sz as u64;
        for (_, off, spec) in entries {
            jobs.push(PreadJob {
                shard_idx: spec.shard_idx,
                file_offset: spec.file_offset,
                byte_len: spec.byte_len,
                dst_ptr: base_ptr + *off,
            });
        }
        buffers.push(buf);
    }

    let addr_of = |name: &str| -> u64 {
        let (cid, off) = planned[name];
        arena_gpu_bases[cid] + off as u64
    };

    // Allocate contiguous per-MoE-layer MXFP4 expert buffers (4 buffers per MoE layer)
    let e_cnt = cfg.num_experts;
    let w1_e_bytes = cfg.expert_hidden_dim * (cfg.expert_latent_dim / 2);
    let w1_s_bytes = cfg.expert_hidden_dim * (cfg.expert_latent_dim / 32);
    let w2_e_bytes = cfg.expert_latent_dim * (cfg.expert_hidden_dim / 2);
    let w2_s_bytes = cfg.expert_latent_dim * (cfg.expert_hidden_dim / 32);

    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    for blk in &cfg.blocks {
        let m = blk.mixer_sublayer;
        let attn_norm = addr_of(&format!("layers.{m}.attention_norm.weight"));
        let attn_conn = WideConnWeights {
            read_logit: addr_of(&format!("layers.{m}.attention_connection.reader.read_logit")),
            write_logit: addr_of(&format!("layers.{m}.attention_connection.writer.write_logit")),
            retention_logit: addr_of(&format!(
                "layers.{m}.attention_connection.writer.discount.retention_logit"
            )),
        };

        let mixer = match blk.mixer {
            NemoChonkMixer::Gdp => MixerWeights::Gdp(GdpWeights {
                wq: addr_of(&format!("layers.{m}.attention.wq.weight")),
                wk: addr_of(&format!("layers.{m}.attention.wk.weight")),
                wv: addr_of(&format!("layers.{m}.attention.wv.weight")),
                wo_gate: addr_of(&format!("layers.{m}.attention.wo_gate.weight")),
                w_decay: addr_of(&format!("layers.{m}.attention.w_decay.weight")),
                w_beta: addr_of(&format!("layers.{m}.attention.w_beta.weight")),
                q_conv1d: addr_of(&format!("layers.{m}.attention.q_conv1d.weight")),
                k_conv1d: addr_of(&format!("layers.{m}.attention.k_conv1d.weight")),
                v_conv1d: addr_of(&format!("layers.{m}.attention.v_conv1d.weight")),
                a_log: addr_of(&format!("layers.{m}.attention.decay.A_log")),
                dt_bias: addr_of(&format!("layers.{m}.attention.decay.dt_bias")),
                o_norm: addr_of(&format!("layers.{m}.attention.o_norm.weight")),
                wo: addr_of(&format!("layers.{m}.attention.wo.weight")),
            }),
            NemoChonkMixer::SparseMqa => {
                let indexer = if blk.has_indexer {
                    Some(IndexerWeights {
                        q_input_norm_w: addr_of(&format!(
                            "layers.{m}.attention.indexer.q_input_norm.weight"
                        )),
                        q_input_norm_b: addr_of(&format!(
                            "layers.{m}.attention.indexer.q_input_norm.bias"
                        )),
                        wq_b: addr_of(&format!("layers.{m}.attention.indexer.wq_b.weight")),
                        wk: addr_of(&format!("layers.{m}.attention.indexer.wk.weight")),
                        k_norm_w: addr_of(&format!("layers.{m}.attention.indexer.k_norm.weight")),
                        k_norm_b: addr_of(&format!("layers.{m}.attention.indexer.k_norm.bias")),
                        weights_proj: addr_of(&format!(
                            "layers.{m}.attention.indexer.weights_proj.weight"
                        )),
                    })
                } else {
                    None
                };
                MixerWeights::SparseMqa(SparseMqaWeights {
                    wq: addr_of(&format!("layers.{m}.attention.wq.weight")),
                    wk: addr_of(&format!("layers.{m}.attention.wk.weight")),
                    wv: addr_of(&format!("layers.{m}.attention.wv.weight")),
                    wo: addr_of(&format!("layers.{m}.attention.wo.weight")),
                    indexer,
                })
            }
        };

        let ffn = match blk.ffn {
            NemoChonkFfn::None => FfnWeights::None,
            NemoChonkFfn::Dense => {
                let f = blk.ffn_sublayer.expect("dense ffn sublayer");
                FfnWeights::Dense(DenseFfnWeights {
                    ffn_norm: addr_of(&format!("layers.{f}.ffn_norm.weight")),
                    ffn_conn: WideConnWeights {
                        read_logit: addr_of(&format!(
                            "layers.{f}.ffn_connection.reader.read_logit"
                        )),
                        write_logit: addr_of(&format!(
                            "layers.{f}.ffn_connection.writer.write_logit"
                        )),
                        retention_logit: addr_of(&format!(
                            "layers.{f}.ffn_connection.writer.discount.retention_logit"
                        )),
                    },
                    w1: addr_of(&format!("layers.{f}.ffn.ffn.w1.weight")),
                    w2: addr_of(&format!("layers.{f}.ffn.ffn.w2.weight")),
                })
            }
            NemoChonkFfn::ShortcutMoe => {
                let f = blk.ffn_sublayer.expect("moe ffn sublayer");
                let w1_w_buf = ctx.alloc_shared(e_cnt * w1_e_bytes)?;
                let w1_s_buf = ctx.alloc_shared(e_cnt * w1_s_bytes)?;
                let w2_w_buf = ctx.alloc_shared(e_cnt * w2_e_bytes)?;
                let w2_s_buf = ctx.alloc_shared(e_cnt * w2_s_bytes)?;
                total_bytes += (e_cnt * (w1_e_bytes + w1_s_bytes + w2_e_bytes + w2_s_bytes)) as u64;

                let w1_w_ptr = w1_w_buf.contents().as_ptr() as usize;
                let w1_s_ptr = w1_s_buf.contents().as_ptr() as usize;
                let w2_w_ptr = w2_w_buf.contents().as_ptr() as usize;
                let w2_s_ptr = w2_s_buf.contents().as_ptr() as usize;

                for eid in 0..e_cnt {
                    let sp_w1w = require_spec(
                        &specs,
                        &format!("layers.{f}.experts.{eid}.w1.weight"),
                        "U8",
                        &[cfg.expert_hidden_dim, cfg.expert_latent_dim / 2],
                    )?;
                    let sp_w1s = require_spec(
                        &specs,
                        &format!("layers.{f}.experts.{eid}.w1.weight_scale"),
                        "U8",
                        &[cfg.expert_hidden_dim, cfg.expert_latent_dim / 32],
                    )?;
                    let sp_w2w = require_spec(
                        &specs,
                        &format!("layers.{f}.experts.{eid}.w2.weight"),
                        "U8",
                        &[cfg.expert_latent_dim, cfg.expert_hidden_dim / 2],
                    )?;
                    let sp_w2s = require_spec(
                        &specs,
                        &format!("layers.{f}.experts.{eid}.w2.weight_scale"),
                        "U8",
                        &[cfg.expert_latent_dim, cfg.expert_hidden_dim / 32],
                    )?;
                    jobs.push(PreadJob {
                        shard_idx: sp_w1w.shard_idx,
                        file_offset: sp_w1w.file_offset,
                        byte_len: sp_w1w.byte_len,
                        dst_ptr: w1_w_ptr + eid * w1_e_bytes,
                    });
                    jobs.push(PreadJob {
                        shard_idx: sp_w1s.shard_idx,
                        file_offset: sp_w1s.file_offset,
                        byte_len: sp_w1s.byte_len,
                        dst_ptr: w1_s_ptr + eid * w1_s_bytes,
                    });
                    jobs.push(PreadJob {
                        shard_idx: sp_w2w.shard_idx,
                        file_offset: sp_w2w.file_offset,
                        byte_len: sp_w2w.byte_len,
                        dst_ptr: w2_w_ptr + eid * w2_e_bytes,
                    });
                    jobs.push(PreadJob {
                        shard_idx: sp_w2s.shard_idx,
                        file_offset: sp_w2s.file_offset,
                        byte_len: sp_w2s.byte_len,
                        dst_ptr: w2_s_ptr + eid * w2_s_bytes,
                    });
                }

                let moe = ShortcutMoeWeights {
                    shortcut_read_logit: addr_of(&format!(
                        "layers.{f}.shortcut_moe_reader.read_logit"
                    )),
                    shortcut_pre_norm: addr_of(&format!("layers.{f}.shortcut_moe_pre_norm.weight")),
                    ffn_norm: addr_of(&format!("layers.{f}.ffn_norm.weight")),
                    ffn_conn: WideConnWeights {
                        read_logit: addr_of(&format!(
                            "layers.{f}.ffn_connection.reader.read_logit"
                        )),
                        write_logit: addr_of(&format!(
                            "layers.{f}.ffn_connection.writer.write_logit"
                        )),
                        retention_logit: addr_of(&format!(
                            "layers.{f}.ffn_connection.writer.discount.retention_logit"
                        )),
                    },
                    gate: addr_of(&format!("layers.{f}.gate.weight")),
                    router_biases: addr_of(&format!("layers.{f}.router_biases")),
                    down_proj: addr_of(&format!("layers.{f}.routed_expert_down_proj.weight")),
                    routed_norm: addr_of(&format!("layers.{f}.routed_expert_norm.weight")),
                    up_proj: addr_of(&format!("layers.{f}.routed_expert_up_proj.weight")),
                    shared_w1: addr_of(&format!("layers.{f}.shared_experts.w1.weight")),
                    shared_w2: addr_of(&format!("layers.{f}.shared_experts.w2.weight")),
                    w1_weight: w1_w_buf.gpuAddress(),
                    w1_scale: w1_s_buf.gpuAddress(),
                    w2_weight: w2_w_buf.gpuAddress(),
                    w2_scale: w2_s_buf.gpuAddress(),
                };
                buffers.push(w1_w_buf);
                buffers.push(w1_s_buf);
                buffers.push(w2_w_buf);
                buffers.push(w2_s_buf);
                FfnWeights::ShortcutMoe(moe)
            }
        };

        blocks.push(BlockWeights {
            attn_norm,
            attn_conn,
            mixer,
            ffn,
            gdp_idx: blk.gdp_idx,
            attn_idx: blk.attn_idx,
        });
    }

    // Sort jobs by (shard_idx, file_offset) for maximum NVMe sequential throughput!
    jobs.sort_unstable_by_key(|j| (j.shard_idx, j.file_offset));

    let opened_shards: Vec<File> = shard_files
        .iter()
        .map(|p| File::open(p).map_err(|e| format!("Failed opening {}: {e}", p.display())))
        .collect::<Result<Vec<_>, _>>()?;

    // Parallel direct pread into GPU shared memory across 8 worker threads
    let n_threads = 8usize.min(jobs.len().max(1));
    let chunk_len = jobs.len().div_ceil(n_threads);
    let mut first_err: Option<String> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for slice in jobs.chunks(chunk_len) {
            let shards_ref = &opened_shards;
            handles.push(scope.spawn(move || -> Result<(), String> {
                for job in slice {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(job.dst_ptr as *mut u8, job.byte_len)
                    };
                    pread_exact_all(&shards_ref[job.shard_idx], dst, job.file_offset)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some("NemoChonk loader thread panicked".to_string());
                    }
                }
            }
        }
    });
    if let Some(err) = first_err {
        return Err(err);
    }

    let load_seconds = t0.elapsed().as_secs_f64();
    eprintln!(
        "[sinter/nemochonk] Loaded {:.2} GB text-trunk weights in {:.2}s ({:.2} GB/s)",
        total_bytes as f64 / 1e9,
        load_seconds,
        (total_bytes as f64 / 1e9) / load_seconds.max(1e-6),
    );

    Ok(NemoChonkWeights {
        buffers,
        total_weight_bytes: total_bytes,
        load_seconds,
        tok_embeddings: addr_of(tok_name),
        wide_readout_logit: addr_of("wide_residual_readout.read_logit"),
        final_norm: addr_of("norm.weight"),
        lm_head: addr_of("output.weight"),
        blocks,
    })
}

// -----------------------------------------------------------------------------
// Per-sequence recurrent & KV slot state
// -----------------------------------------------------------------------------

struct GdpLayerState {
    conv_q: Retained<ProtocolObject<dyn MTLBuffer>>, // [3072 * 3] f32
    conv_k: Retained<ProtocolObject<dyn MTLBuffer>>, // [9216 * 3] f32
    conv_v: Retained<ProtocolObject<dyn MTLBuffer>>, // [4608 * 3] f32
    ssm: Retained<ProtocolObject<dyn MTLBuffer>>,    // [24 * 64 * 128] f32
}

struct MqaLayerState {
    k_cache: Retained<ProtocolObject<dyn MTLBuffer>>,     // [max_seq * 256] bf16
    v_cache: Retained<ProtocolObject<dyn MTLBuffer>>,     // [max_seq * 256] bf16
    idx_k_cache: Retained<ProtocolObject<dyn MTLBuffer>>, // [max_seq * 128] bf16
}

struct SequenceSlot {
    pos: u32,
    gdp: Vec<GdpLayerState>,
    mqa: Vec<MqaLayerState>,
}

impl SequenceSlot {
    fn alloc(ctx: &Metal4Context, cfg: &NemoChonkConfig, max_seq: usize) -> Result<Self, String> {
        let q_dim = cfg.gdp_num_qk_heads * cfg.gdp_qk_head_dim;
        let k_dim = cfg.gdp_num_qk_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim;
        let v_dim = cfg.gdp_num_v_heads * cfg.gdp_num_householder * cfg.gdp_v_head_dim;
        let conv_hist = cfg.gdp_conv_kernel.saturating_sub(1);
        let ssm_elems = cfg.gdp_num_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;

        let mut gdp = Vec::with_capacity(cfg.num_gdp_layers);
        for _ in 0..cfg.num_gdp_layers {
            gdp.push(GdpLayerState {
                conv_q: ctx.alloc_shared_zeroed(q_dim * conv_hist * 4)?,
                conv_k: ctx.alloc_shared_zeroed(k_dim * conv_hist * 4)?,
                conv_v: ctx.alloc_shared_zeroed(v_dim * conv_hist * 4)?,
                ssm: ctx.alloc_shared_zeroed(ssm_elems * 4)?,
            });
        }

        let kv_row_bytes = cfg.num_kv_heads * cfg.head_dim * 2;
        let idx_row_bytes = cfg.dsa_head_dim * 2;
        let mut mqa = Vec::with_capacity(cfg.num_attn_layers);
        for _ in 0..cfg.num_attn_layers {
            mqa.push(MqaLayerState {
                k_cache: ctx.alloc_shared_zeroed(max_seq * kv_row_bytes)?,
                v_cache: ctx.alloc_shared_zeroed(max_seq * kv_row_bytes)?,
                idx_k_cache: ctx.alloc_shared_zeroed(max_seq * idx_row_bytes)?,
            });
        }

        Ok(Self { pos: 0, gdp, mqa })
    }

    fn reset(&mut self) {
        self.pos = 0;
        for g in &self.gdp {
            unsafe {
                std::ptr::write_bytes(g.conv_q.contents().as_ptr() as *mut u8, 0, g.conv_q.length());
                std::ptr::write_bytes(g.conv_k.contents().as_ptr() as *mut u8, 0, g.conv_k.length());
                std::ptr::write_bytes(g.conv_v.contents().as_ptr() as *mut u8, 0, g.conv_v.length());
                std::ptr::write_bytes(g.ssm.contents().as_ptr() as *mut u8, 0, g.ssm.length());
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Metal 4 Pipelines & Scratch Activations
// -----------------------------------------------------------------------------

struct NemoChonkPipelines {
    embed_init: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    wide_read_rmsnorm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    wide_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    bf16_gemv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    rmsnorm_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    gdp_conv1d_silu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    gdp_recur: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    rmsnorm_gated_mamba2: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mqa_store_kv_and_idx_k: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    layernorm_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    dsa_score_tokens: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mqa_attn_decode: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    router_topk_sigmoid: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mxfp4_moe_w1_act: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mxfp4_moe_w2_accum: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl NemoChonkPipelines {
    fn compile(ctx: &Metal4Context) -> Result<Self, String> {
        let lib = ctx.compile_library(NEMOCHONK_SHADER)?;
        Ok(Self {
            embed_init: ctx.make_pipeline(&lib, "nemochonk_embed_init", false, None)?,
            wide_read_rmsnorm: ctx.make_pipeline(&lib, "nemochonk_wide_read_rmsnorm", false, None)?,
            wide_write: ctx.make_pipeline(&lib, "nemochonk_wide_write", false, None)?,
            bf16_gemv: ctx.make_pipeline(&lib, "nemochonk_bf16_gemv", false, Some(128))?,
            rmsnorm_f32: ctx.make_pipeline(&lib, "nemochonk_rmsnorm_f32", false, None)?,
            gdp_conv1d_silu: ctx.make_pipeline(&lib, "nemochonk_gdp_conv1d_silu", false, None)?,
            gdp_recur: ctx.make_pipeline(&lib, "nemochonk_gdp_recur", false, Some(128))?,
            rmsnorm_gated_mamba2: ctx.make_pipeline(
                &lib,
                "nemochonk_rmsnorm_gated_mamba2",
                false,
                Some(64),
            )?,
            mqa_store_kv_and_idx_k: ctx.make_pipeline(
                &lib,
                "nemochonk_mqa_store_kv_and_idx_k",
                false,
                Some(256),
            )?,
            layernorm_f32: ctx.make_pipeline(&lib, "nemochonk_layernorm_f32", false, None)?,
            dsa_score_tokens: ctx.make_pipeline(&lib, "nemochonk_dsa_score_tokens", false, Some(128))?,
            mqa_attn_decode: ctx.make_pipeline(&lib, "nemochonk_mqa_attn_decode", false, Some(256))?,
            router_topk_sigmoid: ctx.make_pipeline(
                &lib,
                "nemochonk_router_topk_sigmoid",
                false,
                Some(512),
            )?,
            mxfp4_moe_w1_act: ctx.make_pipeline(
                &lib,
                "nemochonk_mxfp4_moe_w1_act",
                false,
                Some(128),
            )?,
            mxfp4_moe_w2_accum: ctx.make_pipeline(
                &lib,
                "nemochonk_mxfp4_moe_w2_accum",
                false,
                Some(64),
            )?,
        })
    }
}

struct ScratchBuffers {
    streams: Retained<ProtocolObject<dyn MTLBuffer>>,
    mixer_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    shortcut_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    mixer_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    ffn_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    ffn_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    routed_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    dense_inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    shared_inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    // GDP scratch
    gdp_q: Retained<ProtocolObject<dyn MTLBuffer>>,
    gdp_k: Retained<ProtocolObject<dyn MTLBuffer>>,
    gdp_v: Retained<ProtocolObject<dyn MTLBuffer>>,
    gdp_gate: Retained<ProtocolObject<dyn MTLBuffer>>,
    gdp_decay: Retained<ProtocolObject<dyn MTLBuffer>>,
    gdp_beta: Retained<ProtocolObject<dyn MTLBuffer>>,
    gdp_y: Retained<ProtocolObject<dyn MTLBuffer>>,
    // Sparse MQA + DSA scratch
    mqa_q: Retained<ProtocolObject<dyn MTLBuffer>>,
    mqa_k: Retained<ProtocolObject<dyn MTLBuffer>>,
    mqa_v: Retained<ProtocolObject<dyn MTLBuffer>>,
    mqa_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    idx_q_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    idx_q: Retained<ProtocolObject<dyn MTLBuffer>>,
    idx_k: Retained<ProtocolObject<dyn MTLBuffer>>,
    idx_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    dsa_scores: Retained<ProtocolObject<dyn MTLBuffer>>,
    dsa_topk_indices: Retained<ProtocolObject<dyn MTLBuffer>>,
    // MoE scratch
    router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    topk_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    topk_weights: Retained<ProtocolObject<dyn MTLBuffer>>,
    latent_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    moe_inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    latent_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    // Logits
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl ScratchBuffers {
    fn alloc(ctx: &Metal4Context, cfg: &NemoChonkConfig, max_seq: usize) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let q_gdp = cfg.gdp_num_qk_heads * cfg.gdp_qk_head_dim;
        let k_gdp = cfg.gdp_num_qk_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim;
        let v_gdp = cfg.gdp_num_v_heads * cfg.gdp_num_householder * cfg.gdp_v_head_dim;
        let g_gdp = cfg.gdp_num_v_heads * cfg.gdp_v_head_dim;
        let b_gdp = cfg.gdp_num_v_heads * cfg.gdp_num_householder;
        let mqa_q = cfg.num_heads * cfg.head_dim;
        let mqa_kv = cfg.num_kv_heads * cfg.head_dim;

        Ok(Self {
            streams: ctx.alloc_shared_zeroed(cfg.num_residual_streams * h * 4)?,
            mixer_in: ctx.alloc_shared_zeroed(h * 4)?,
            shortcut_in: ctx.alloc_shared_zeroed(h * 4)?,
            mixer_out: ctx.alloc_shared_zeroed(h * 4)?,
            ffn_in: ctx.alloc_shared_zeroed(h * 4)?,
            ffn_out: ctx.alloc_shared_zeroed(h * 4)?,
            routed_out: ctx.alloc_shared_zeroed(h * 4)?,
            dense_inter: ctx.alloc_shared_zeroed(cfg.dense_intermediate_size * 4)?,
            shared_inter: ctx.alloc_shared_zeroed(cfg.expert_hidden_dim * 4)?,
            gdp_q: ctx.alloc_shared_zeroed(q_gdp * 4)?,
            gdp_k: ctx.alloc_shared_zeroed(k_gdp * 4)?,
            gdp_v: ctx.alloc_shared_zeroed(v_gdp * 4)?,
            gdp_gate: ctx.alloc_shared_zeroed(g_gdp * 4)?,
            gdp_decay: ctx.alloc_shared_zeroed(cfg.gdp_num_v_heads * 4)?,
            gdp_beta: ctx.alloc_shared_zeroed(b_gdp * 4)?,
            gdp_y: ctx.alloc_shared_zeroed(g_gdp * 4)?,
            mqa_q: ctx.alloc_shared_zeroed(mqa_q * 4)?,
            mqa_k: ctx.alloc_shared_zeroed(mqa_kv * 4)?,
            mqa_v: ctx.alloc_shared_zeroed(mqa_kv * 4)?,
            mqa_out: ctx.alloc_shared_zeroed(mqa_q * 4)?,
            idx_q_in: ctx.alloc_shared_zeroed(h * 4)?,
            idx_q: ctx.alloc_shared_zeroed(cfg.dsa_n_heads * cfg.dsa_head_dim * 4)?,
            idx_k: ctx.alloc_shared_zeroed(cfg.dsa_head_dim * 4)?,
            idx_w: ctx.alloc_shared_zeroed(cfg.dsa_n_heads * 4)?,
            dsa_scores: ctx.alloc_shared_zeroed(max_seq.max(256) * 4)?,
            dsa_topk_indices: ctx.alloc_shared_zeroed(cfg.dsa_topk.max(64) * 4)?,
            router_logits: ctx.alloc_shared_zeroed(cfg.num_experts * 4)?,
            topk_ids: ctx.alloc_shared_zeroed(cfg.top_k * 4)?,
            topk_weights: ctx.alloc_shared_zeroed(cfg.top_k * 4)?,
            latent_in: ctx.alloc_shared_zeroed(cfg.expert_latent_dim * 4)?,
            moe_inter: ctx.alloc_shared_zeroed(cfg.top_k * cfg.expert_hidden_dim * 4)?,
            latent_out: ctx.alloc_shared_zeroed(cfg.expert_latent_dim * 4)?,
            logits: ctx.alloc_shared_zeroed(cfg.vocab_size * 4)?,
        })
    }
}

// -----------------------------------------------------------------------------
// NemoChonkEngine: First-class Mistral 5 Metal 4 Inference Engine
// -----------------------------------------------------------------------------

pub struct NemoChonkEngine {
    pub ctx: Metal4Context,
    pub cfg: NemoChonkConfig,
    pub max_seq: usize,
    pub pos: u32,
    pub total_weight_bytes: u64,
    pub load_seconds: f64,
    weights: NemoChonkWeights,
    pipes: NemoChonkPipelines,
    scratch: ScratchBuffers,
    args_arena: ArgsArena,
    decode_slot: DecodeCommandSlot,
    slots: Vec<Option<SequenceSlot>>,
    dsa_sort_scratch: Vec<(f32, i32)>,
}

impl Drop for NemoChonkEngine {
    fn drop(&mut self) {
        self.ctx.reset_residency();
    }
}

impl NemoChonkEngine {
    pub fn load(model_dir: &Path, max_seq: usize) -> Result<Self, String> {
        let cfg = NemoChonkConfig::from_dir(model_dir)?;
        let ctx = Metal4Context::new()?;
        let pipes = NemoChonkPipelines::compile(&ctx)?;
        let weights = load_nemochonk_weights(&ctx, &cfg, model_dir)?;
        let scratch = ScratchBuffers::alloc(&ctx, &cfg, max_seq)?;
        let args_arena = ArgsArena::new(&ctx, 256 * 1024)?;
        let decode_slot = DecodeCommandSlot::new(&ctx, "nemochonk")?;
        let slot0 = SequenceSlot::alloc(&ctx, &cfg, max_seq)?;
        ctx.commit_residency();

        let total_weight_bytes = weights.total_weight_bytes;
        let load_seconds = weights.load_seconds;
        let mut slots = Vec::with_capacity(NEMOCHONK_MAX_BATCH_SLOTS);
        slots.push(Some(slot0));
        for _ in 1..NEMOCHONK_MAX_BATCH_SLOTS {
            slots.push(None);
        }

        Ok(Self {
            ctx,
            cfg,
            max_seq,
            pos: 0,
            total_weight_bytes,
            load_seconds,
            weights,
            pipes,
            scratch,
            args_arena,
            decode_slot,
            slots,
            dsa_sort_scratch: Vec::new(),
        })
    }

    pub fn ensure_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= NEMOCHONK_MAX_BATCH_SLOTS {
            return Err(format!(
                "NemoChonk slot {slot} exceeds NEMOCHONK_MAX_BATCH_SLOTS ({NEMOCHONK_MAX_BATCH_SLOTS})"
            ));
        }
        if self.slots[slot].is_none() {
            let s = SequenceSlot::alloc(&self.ctx, &self.cfg, self.max_seq)?;
            self.ctx.commit_residency();
            self.slots[slot] = Some(s);
        }
        Ok(())
    }

    pub fn slot_pos(&self, slot: usize) -> u32 {
        self.slots
            .get(slot)
            .and_then(|s| s.as_ref())
            .map(|s| s.pos)
            .unwrap_or(0)
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.ensure_slot(slot)?;
        if let Some(s) = self.slots[slot].as_mut() {
            s.reset();
        }
        if slot == 0 {
            self.pos = 0;
        }
        Ok(())
    }

    pub fn snapshot_slot(&mut self, slot: usize, tokens: Vec<u32>) -> Result<StateSnapshot, String> {
        self.ensure_slot(slot)?;
        let st = self.slots[slot]
            .as_ref()
            .ok_or_else(|| format!("Slot {slot} missing"))?;
        let kv_len = st.pos as usize;
        let mut dn_conv = Vec::with_capacity(st.gdp.len());
        let mut dn_rec = Vec::with_capacity(st.gdp.len());
        for g in &st.gdp {
            let mut c = Vec::with_capacity(g.conv_q.length() + g.conv_k.length() + g.conv_v.length());
            c.extend_from_slice(buf_slice::<u8>(&g.conv_q, g.conv_q.length()));
            c.extend_from_slice(buf_slice::<u8>(&g.conv_k, g.conv_k.length()));
            c.extend_from_slice(buf_slice::<u8>(&g.conv_v, g.conv_v.length()));
            dn_conv.push(c);
            dn_rec.push(buf_slice::<u8>(&g.ssm, g.ssm.length()).to_vec());
        }
        let kv_row_bytes = self.cfg.num_kv_heads * self.cfg.head_dim * 2;
        let idx_row_bytes = self.cfg.dsa_head_dim * 2;
        let kv_used = kv_len * kv_row_bytes;
        let idx_used = kv_len * idx_row_bytes;
        let mut kv_k = Vec::with_capacity(st.mqa.len());
        let mut kv_v = Vec::with_capacity(st.mqa.len());
        for m in &st.mqa {
            let mut k_combined = Vec::with_capacity(kv_used + idx_used);
            k_combined.extend_from_slice(buf_slice::<u8>(&m.k_cache, kv_used));
            k_combined.extend_from_slice(buf_slice::<u8>(&m.idx_k_cache, idx_used));
            kv_k.push(k_combined);
            kv_v.push(buf_slice::<u8>(&m.v_cache, kv_used).to_vec());
        }
        Ok(StateSnapshot::new_qwen4(
            tokens, kv_len, dn_conv, dn_rec, kv_k, kv_v, None,
        ))
    }

    pub fn restore_slot(&mut self, slot: usize, snap: &StateSnapshot) -> Result<(), String> {
        self.ensure_slot(slot)?;
        let st = self.slots[slot]
            .as_mut()
            .ok_or_else(|| format!("Slot {slot} missing"))?;
        let kv_len = snap.kv_len();
        if kv_len > self.max_seq {
            return Err(format!(
                "Snapshot kv_len {kv_len} exceeds NemoChonk max_seq {}",
                self.max_seq
            ));
        }
        let (dn_conv, dn_rec) = snap.dn_slices();
        if dn_conv.len() != st.gdp.len() || dn_rec.len() != st.gdp.len() {
            return Err("Snapshot GDP layer count mismatch".to_string());
        }
        for (g, (c_bytes, r_bytes)) in st.gdp.iter().zip(dn_conv.iter().zip(dn_rec.iter())) {
            let lq = g.conv_q.length();
            let lk = g.conv_k.length();
            let lv = g.conv_v.length();
            if c_bytes.len() != lq + lk + lv || r_bytes.len() != g.ssm.length() {
                return Err("Snapshot GDP state byte length mismatch".to_string());
            }
            buf_slice_mut::<u8>(&g.conv_q, lq).copy_from_slice(&c_bytes[..lq]);
            buf_slice_mut::<u8>(&g.conv_k, lk).copy_from_slice(&c_bytes[lq..lq + lk]);
            buf_slice_mut::<u8>(&g.conv_v, lv).copy_from_slice(&c_bytes[lq + lk..]);
            buf_slice_mut::<u8>(&g.ssm, g.ssm.length()).copy_from_slice(r_bytes);
        }
        let kv_row_bytes = self.cfg.num_kv_heads * self.cfg.head_dim * 2;
        let idx_row_bytes = self.cfg.dsa_head_dim * 2;
        let kv_used = kv_len * kv_row_bytes;
        let idx_used = kv_len * idx_row_bytes;
        for (m, (k_combined, v_bytes)) in st.mqa.iter().zip(snap.kv_slices()) {
            if k_combined.len() != kv_used + idx_used || v_bytes.len() != kv_used {
                return Err("Snapshot MQA KV byte length mismatch".to_string());
            }
            buf_slice_mut::<u8>(&m.k_cache, kv_used).copy_from_slice(&k_combined[..kv_used]);
            buf_slice_mut::<u8>(&m.idx_k_cache, idx_used).copy_from_slice(&k_combined[kv_used..]);
            buf_slice_mut::<u8>(&m.v_cache, kv_used).copy_from_slice(v_bytes);
        }
        st.pos = kv_len as u32;
        if slot == 0 {
            self.pos = st.pos;
        }
        Ok(())
    }

    #[inline]
    pub fn logits_slice(&self) -> &[f32] {
        buf_slice::<f32>(&self.scratch.logits, self.cfg.vocab_size)
    }

    #[inline]
    pub fn batch_logits_slice(&self, _b_idx: usize) -> &[f32] {
        self.logits_slice()
    }

    #[inline]
    pub fn spec_logits_slice(&self, _b_idx: usize) -> &[f32] {
        self.logits_slice()
    }

    pub fn prefill_tokens_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        self.ensure_slot(slot)?;
        if tokens.is_empty() {
            return Ok((0, 0.0));
        }
        let last_idx = tokens.len() - 1;
        let mut out = (0u32, 0.0f32);
        for (i, &tok) in tokens.iter().enumerate() {
            let need_logits = compute_logits && i == last_idx;
            out = self.step_token_slot(slot, tok, need_logits)?;
        }
        Ok(out)
    }

    pub fn step_decode(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        self.step_token_slot(0, token_id, true)
    }

    pub fn step_decode_multi_slot(
        &mut self,
        active: &[(usize, u32)],
    ) -> Result<Vec<(u32, f32)>, String> {
        let mut results = Vec::with_capacity(active.len());
        for &(slot, tok) in active {
            results.push(self.step_token_slot(slot, tok, true)?);
        }
        Ok(results)
    }

    pub fn verify_spec_batch(&mut self, batch: &[u32]) -> Result<Vec<(u32, f32)>, String> {
        let mut results = Vec::with_capacity(batch.len());
        for &tok in batch {
            results.push(self.step_token_slot(0, tok, true)?);
        }
        Ok(results)
    }

    pub fn commit_spec_batch(&mut self, _accepted: usize) {}

    /// Execute one full 38-block Mistral 5 forward pass on `slot` for `token_id`.
    /// When `seq_len <= dsa_topk` (2048), the entire 38-block step runs in ONE single
    /// Metal 4 command buffer with zero CPU stalls.
    pub fn step_token_slot(
        &mut self,
        slot: usize,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        let pos = {
            let st = self.slots[slot]
                .as_ref()
                .ok_or_else(|| format!("Slot {slot} not allocated"))?;
            if (st.pos as usize) >= self.max_seq {
                return Err(format!(
                    "NemoChonk sequence length exceeded max_seq ({})",
                    self.max_seq
                ));
            }
            st.pos
        };
        let seq_len = (pos + 1) as usize;
        let use_sparse_dsa = seq_len > self.cfg.dsa_topk;

        self.args_arena.reset();
        let mut cb = self.decode_slot.begin(&self.ctx)?;
        let mut enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| "Failed to create compute command encoder".to_string())?;

        // 1. Embedding -> initialize all S wide residual streams
        self.encode_embed_init(&enc, token_id);
        self.ctx.barrier_dispatch(&enc);

        let num_blocks = self.weights.blocks.len();
        for b_idx in 0..num_blocks {
            let blk = self.weights.blocks[b_idx];

            // 2a. Pre-mixer Wide Residual Read(s) from streams
            self.encode_wide_read_rmsnorm(
                &enc,
                blk.attn_conn.read_logit,
                blk.attn_norm,
                self.scratch.mixer_in.gpuAddress(),
            );
            if let FfnWeights::ShortcutMoe(moe) = blk.ffn {
                self.encode_wide_read_rmsnorm(
                    &enc,
                    moe.shortcut_read_logit,
                    moe.shortcut_pre_norm,
                    self.scratch.shortcut_in.gpuAddress(),
                );
            }
            self.ctx.barrier_dispatch(&enc);

            // 2b+2c. Wave-fused Shortcut MoE + Mixer (cuts 5 full GPU barriers per MoE block!)
            match (blk.ffn, blk.mixer) {
                (FfnWeights::ShortcutMoe(moe), MixerWeights::Gdp(gdp)) => {
                    let g_idx = blk.gdp_idx.expect("gdp_idx");
                    self.encode_gdp_and_routed_moe_interleaved(&enc, slot, g_idx, &gdp, &moe, blk.attn_conn);
                }
                (FfnWeights::ShortcutMoe(moe), MixerWeights::SparseMqa(mqa))
                    if !(use_sparse_dsa && mqa.indexer.is_some()) =>
                {
                    let a_idx = blk.attn_idx.expect("attn_idx");
                    self.encode_mqa_dense_and_routed_moe_interleaved(
                        &enc,
                        slot,
                        a_idx,
                        pos,
                        seq_len as u32,
                        &mqa,
                        &moe,
                        blk.attn_conn,
                    );
                }
                _ => {
                    if let FfnWeights::ShortcutMoe(moe) = blk.ffn {
                        self.encode_routed_moe(&enc, &moe);
                    }
                    match blk.mixer {
                        MixerWeights::Gdp(gdp) => {
                            let g_idx = blk.gdp_idx.expect("gdp_idx");
                            self.encode_gdp_mixer(&enc, slot, g_idx, &gdp);
                        }
                        MixerWeights::SparseMqa(mqa) => {
                            let a_idx = blk.attn_idx.expect("attn_idx");
                            if use_sparse_dsa && mqa.indexer.is_some() {
                                self.encode_mqa_pre_sparse(&enc, slot, a_idx, pos, seq_len as u32, &mqa);
                                enc.endEncoding();
                                self.ctx.submit_and_wait4_fast(&cb)?;

                                self.select_dsa_topk(seq_len);

                                self.args_arena.reset();
                                cb = self.decode_slot.begin(&self.ctx)?;
                                enc = cb
                                    .computeCommandEncoder()
                                    .ok_or_else(|| "Failed to resume compute encoder".to_string())?;
                                self.encode_mqa_post_sparse(&enc, slot, a_idx, &mqa);
                            } else {
                                self.encode_mqa_dense(&enc, slot, a_idx, pos, seq_len as u32, &mqa);
                            }
                        }
                    }
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_wide_write(
                        &enc,
                        self.scratch.mixer_out.gpuAddress(),
                        self.scratch.mixer_out.gpuAddress(),
                        blk.attn_conn,
                        false,
                    );
                    self.ctx.barrier_dispatch(&enc);
                }
            }

            // 2e. FFN branch (Dense or ShortcutMoE shared + routed write)
            match blk.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense(dense) => {
                    self.encode_wide_read_rmsnorm(
                        &enc,
                        dense.ffn_conn.read_logit,
                        dense.ffn_norm,
                        self.scratch.ffn_in.gpuAddress(),
                    );
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_bf16_gemv(
                        &enc,
                        dense.w1,
                        self.scratch.ffn_in.gpuAddress(),
                        self.scratch.dense_inter.gpuAddress(),
                        self.cfg.dense_intermediate_size as u32,
                        self.cfg.hidden_size as u32,
                        1,
                        self.cfg.clamped_relu2_scale,
                    );
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_bf16_gemv(
                        &enc,
                        dense.w2,
                        self.scratch.dense_inter.gpuAddress(),
                        self.scratch.ffn_out.gpuAddress(),
                        self.cfg.hidden_size as u32,
                        self.cfg.dense_intermediate_size as u32,
                        0,
                        self.cfg.clamped_relu2_scale,
                    );
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_wide_write(
                        &enc,
                        self.scratch.ffn_out.gpuAddress(),
                        self.scratch.ffn_out.gpuAddress(),
                        dense.ffn_conn,
                        false,
                    );
                    self.ctx.barrier_dispatch(&enc);
                }
                FfnWeights::ShortcutMoe(moe) => {
                    self.encode_wide_read_rmsnorm(
                        &enc,
                        moe.ffn_conn.read_logit,
                        moe.ffn_norm,
                        self.scratch.ffn_in.gpuAddress(),
                    );
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_bf16_gemv(
                        &enc,
                        moe.shared_w1,
                        self.scratch.ffn_in.gpuAddress(),
                        self.scratch.shared_inter.gpuAddress(),
                        self.cfg.expert_hidden_dim as u32,
                        self.cfg.hidden_size as u32,
                        1,
                        self.cfg.clamped_relu2_scale,
                    );
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_bf16_gemv(
                        &enc,
                        moe.shared_w2,
                        self.scratch.shared_inter.gpuAddress(),
                        self.scratch.ffn_out.gpuAddress(),
                        self.cfg.hidden_size as u32,
                        self.cfg.expert_hidden_dim as u32,
                        0,
                        self.cfg.clamped_relu2_scale,
                    );
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_wide_write(
                        &enc,
                        self.scratch.ffn_out.gpuAddress(),
                        self.scratch.routed_out.gpuAddress(),
                        moe.ffn_conn,
                        true,
                    );
                    self.ctx.barrier_dispatch(&enc);
                }
            }
        }

        // 3. Final readout + LM Head
        if compute_logits {
            self.encode_wide_read_rmsnorm(
                &enc,
                self.weights.wide_readout_logit,
                self.weights.final_norm,
                self.scratch.mixer_in.gpuAddress(),
            );
            self.ctx.barrier_dispatch(&enc);
            self.encode_bf16_gemv(
                &enc,
                self.weights.lm_head,
                self.scratch.mixer_in.gpuAddress(),
                self.scratch.logits.gpuAddress(),
                self.cfg.vocab_size as u32,
                self.cfg.hidden_size as u32,
                0,
                self.cfg.clamped_relu2_scale,
            );
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4_fast(&cb)?;

        if let Some(st) = self.slots[slot].as_mut() {
            st.pos = pos + 1;
        }
        if slot == 0 {
            self.pos = pos + 1;
        }

        if compute_logits {
            let logits = self.logits_slice();
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            Ok((best_id, best_val))
        } else {
            Ok((0, 0.0))
        }
    }

    fn select_dsa_topk(&mut self, seq_len: usize) {
        let k = self.cfg.dsa_topk.min(seq_len);
        let scores = buf_slice::<f32>(&self.scratch.dsa_scores, seq_len);
        self.dsa_sort_scratch.clear();
        self.dsa_sort_scratch.reserve(seq_len);
        for (i, &s) in scores.iter().enumerate() {
            self.dsa_sort_scratch.push((s, i as i32));
        }
        if k < seq_len {
            self.dsa_sort_scratch.select_nth_unstable_by(k, |a, b| {
                b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
            });
        }
        let dst = buf_slice_mut::<i32>(&self.scratch.dsa_topk_indices, self.cfg.dsa_topk);
        for i in 0..k {
            dst[i] = self.dsa_sort_scratch[i].1;
        }
        for i in k..self.cfg.dsa_topk {
            dst[i] = -1;
        }
    }

    // -------------------------------------------------------------------------
    // Allocation-free kernel encode helpers
    // -------------------------------------------------------------------------

    fn encode_embed_init(&mut self, enc: &ComputeEncoder, token_id: u32) {
        let args = EmbedInitArgs {
            token_id,
            hidden_size: self.cfg.hidden_size as u32,
            num_streams: self.cfg.num_residual_streams as u32,
            _pad: 0,
        };
        let args_addr = self.args_arena.push(&args);
        self.ctx.bind_addr(self.weights.tok_embeddings, 0);
        self.ctx.bind_addr(self.scratch.streams.gpuAddress(), 1);
        self.ctx.bind_addr(args_addr, 2);
        enc.setComputePipelineState(&self.pipes.embed_init);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.hidden_size.div_ceil(256), 1, 1),
            mtl_size(256, 1, 1),
        );
    }

    fn encode_wide_read_rmsnorm(
        &mut self,
        enc: &ComputeEncoder,
        read_logit: u64,
        norm_w: u64,
        out_addr: u64,
    ) {
        let args = WideReadNormArgs {
            hidden_size: self.cfg.hidden_size as u32,
            num_streams: self.cfg.num_residual_streams as u32,
            eps: self.cfg.rms_norm_eps,
            _pad: 0,
        };
        let args_addr = self.args_arena.push(&args);
        self.ctx.bind_addr(self.scratch.streams.gpuAddress(), 0);
        self.ctx.bind_addr(read_logit, 1);
        self.ctx.bind_addr(norm_w, 2);
        self.ctx.bind_addr(out_addr, 3);
        self.ctx.bind_addr(args_addr, 4);
        enc.setComputePipelineState(&self.pipes.wide_read_rmsnorm);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
    }

    fn encode_wide_write(
        &mut self,
        enc: &ComputeEncoder,
        update_addr: u64,
        extra_addr: u64,
        conn: WideConnWeights,
        has_extra: bool,
    ) {
        let args = WideWriteArgs {
            hidden_size: self.cfg.hidden_size as u32,
            num_streams: self.cfg.num_residual_streams as u32,
            max_forget: self.cfg.wide_residual_max_forget,
            has_extra: if has_extra { 1 } else { 0 },
        };
        let args_addr = self.args_arena.push(&args);
        self.ctx.bind_addr(self.scratch.streams.gpuAddress(), 0);
        self.ctx.bind_addr(update_addr, 1);
        self.ctx.bind_addr(extra_addr, 2);
        self.ctx.bind_addr(conn.write_logit, 3);
        self.ctx.bind_addr(conn.retention_logit, 4);
        self.ctx.bind_addr(args_addr, 5);
        enc.setComputePipelineState(&self.pipes.wide_write);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.hidden_size.div_ceil(256), 1, 1),
            mtl_size(256, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bf16_gemv(
        &mut self,
        enc: &ComputeEncoder,
        w_addr: u64,
        x_addr: u64,
        y_addr: u64,
        m: u32,
        k: u32,
        act_mode: u32,
        clamp_scale: f32,
    ) {
        let args = Bf16GemvArgs {
            m,
            k,
            act_mode,
            clamp_scale,
        };
        let args_addr = self.args_arena.push(&args);
        self.ctx.bind_addr(w_addr, 0);
        self.ctx.bind_addr(x_addr, 1);
        self.ctx.bind_addr(y_addr, 2);
        self.ctx.bind_addr(args_addr, 3);
        enc.setComputePipelineState(&self.pipes.bf16_gemv);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((m as usize).div_ceil(16), 1, 1),
            mtl_size(128, 1, 1),
        );
    }

    fn encode_routed_moe(&mut self, enc: &ComputeEncoder, moe: &ShortcutMoeWeights) {
        let h = self.cfg.hidden_size as u32;
        let lat = self.cfg.expert_latent_dim as u32;
        let inter = self.cfg.expert_hidden_dim as u32;
        let num_e = self.cfg.num_experts as u32;
        let top_k = self.cfg.top_k as u32;

        // Gate logits + latent down_proj in parallel
        self.encode_bf16_gemv(
            enc,
            moe.gate,
            self.scratch.shortcut_in.gpuAddress(),
            self.scratch.router_logits.gpuAddress(),
            num_e,
            h,
            0,
            self.cfg.clamped_relu2_scale,
        );
        self.encode_bf16_gemv(
            enc,
            moe.down_proj,
            self.scratch.shortcut_in.gpuAddress(),
            self.scratch.latent_in.gpuAddress(),
            lat,
            h,
            0,
            self.cfg.clamped_relu2_scale,
        );
        self.ctx.barrier_dispatch(enc);

        // Sigmoid + score-space bias + top-K renorm
        let r_args = RouterTopkArgs {
            num_experts: num_e,
            top_k,
            routed_scale: self.cfg.routed_scale,
            _pad: 0,
        };
        let r_addr = self.args_arena.push(&r_args);
        self.ctx.bind_addr(self.scratch.router_logits.gpuAddress(), 0);
        self.ctx.bind_addr(moe.router_biases, 1);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_weights.gpuAddress(), 3);
        self.ctx.bind_addr(r_addr, 4);
        enc.setComputePipelineState(&self.pipes.router_topk_sigmoid);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(512, 1, 1));
        self.ctx.barrier_dispatch(enc);

        // Native MXFP4 W1 + fused clamped squared-ReLU
        let w1_args = Mxfp4W1Args {
            n: inter,
            k: lat,
            clamp_scale: self.cfg.clamped_relu2_scale,
            _pad: 0,
        };
        let w1_addr = self.args_arena.push(&w1_args);
        self.ctx.bind_addr(moe.w1_weight, 0);
        self.ctx.bind_addr(moe.w1_scale, 1);
        self.ctx.bind_addr(self.scratch.latent_in.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.moe_inter.gpuAddress(), 4);
        self.ctx.bind_addr(w1_addr, 5);
        enc.setComputePipelineState(&self.pipes.mxfp4_moe_w1_act);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((inter as usize).div_ceil(4), top_k as usize, 1),
            mtl_size(128, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        // Native MXFP4 W2 + weighted top-K reduction
        let w2_args = Mxfp4W2Args {
            n: lat,
            k: inter,
            top_k,
            _pad: 0,
        };
        let w2_addr = self.args_arena.push(&w2_args);
        self.ctx.bind_addr(moe.w2_weight, 0);
        self.ctx.bind_addr(moe.w2_scale, 1);
        self.ctx.bind_addr(self.scratch.moe_inter.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.topk_weights.gpuAddress(), 4);
        self.ctx.bind_addr(self.scratch.latent_out.gpuAddress(), 5);
        self.ctx.bind_addr(w2_addr, 6);
        enc.setComputePipelineState(&self.pipes.mxfp4_moe_w2_accum);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((lat as usize).div_ceil(2), 1, 1),
            mtl_size(64, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        // Routed expert latent RMSNorm + up_proj
        let rn_args = RmsNormArgs {
            dim: lat,
            eps: self.cfg.rms_norm_eps,
            _pad0: 0,
            _pad1: 0,
        };
        let rn_addr = self.args_arena.push(&rn_args);
        self.ctx.bind_addr(self.scratch.latent_out.gpuAddress(), 0);
        self.ctx.bind_addr(moe.routed_norm, 1);
        self.ctx.bind_addr(rn_addr, 2);
        enc.setComputePipelineState(&self.pipes.rmsnorm_f32);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        self.encode_bf16_gemv(
            enc,
            moe.up_proj,
            self.scratch.latent_out.gpuAddress(),
            self.scratch.routed_out.gpuAddress(),
            h,
            lat,
            0,
            self.cfg.clamped_relu2_scale,
        );
    }

    fn encode_gdp_mixer(
        &mut self,
        enc: &ComputeEncoder,
        slot: usize,
        g_idx: usize,
        gdp: &GdpWeights,
    ) {
        let h = self.cfg.hidden_size as u32;
        let q_dim = (self.cfg.gdp_num_qk_heads * self.cfg.gdp_qk_head_dim) as u32;
        let k_dim = (self.cfg.gdp_num_qk_heads * self.cfg.gdp_num_householder * self.cfg.gdp_qk_head_dim) as u32;
        let v_dim = (self.cfg.gdp_num_v_heads * self.cfg.gdp_num_householder * self.cfg.gdp_v_head_dim) as u32;
        let g_dim = (self.cfg.gdp_num_v_heads * self.cfg.gdp_v_head_dim) as u32;
        let d_dim = self.cfg.gdp_num_v_heads as u32;
        let b_dim = (self.cfg.gdp_num_v_heads * self.cfg.gdp_num_householder) as u32;

        let (conv_q_addr, conv_k_addr, conv_v_addr, ssm_addr) = {
            let g = &self.slots[slot].as_ref().expect("slot").gdp[g_idx];
            (
                g.conv_q.gpuAddress(),
                g.conv_k.gpuAddress(),
                g.conv_v.gpuAddress(),
                g.ssm.gpuAddress(),
            )
        };

        let x_in = self.scratch.mixer_in.gpuAddress();
        self.encode_bf16_gemv(enc, gdp.wq, x_in, self.scratch.gdp_q.gpuAddress(), q_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, gdp.wk, x_in, self.scratch.gdp_k.gpuAddress(), k_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, gdp.wv, x_in, self.scratch.gdp_v.gpuAddress(), v_dim, h, 0, 16.0);
        self.encode_bf16_gemv(
            enc,
            gdp.wo_gate,
            x_in,
            self.scratch.gdp_gate.gpuAddress(),
            g_dim,
            h,
            0,
            16.0,
        );
        self.encode_bf16_gemv(
            enc,
            gdp.w_decay,
            x_in,
            self.scratch.gdp_decay.gpuAddress(),
            d_dim,
            h,
            0,
            16.0,
        );
        self.encode_bf16_gemv(
            enc,
            gdp.w_beta,
            x_in,
            self.scratch.gdp_beta.gpuAddress(),
            b_dim,
            h,
            0,
            16.0,
        );
        self.ctx.barrier_dispatch(enc);

        // Causal Conv1D + SiLU on q, k, v in parallel
        for (buf_addr, st_addr, w_addr, dim) in [
            (self.scratch.gdp_q.gpuAddress(), conv_q_addr, gdp.q_conv1d, q_dim),
            (self.scratch.gdp_k.gpuAddress(), conv_k_addr, gdp.k_conv1d, k_dim),
            (self.scratch.gdp_v.gpuAddress(), conv_v_addr, gdp.v_conv1d, v_dim),
        ] {
            let c_args = Conv1dArgs {
                dim,
                kernel_size: self.cfg.gdp_conv_kernel as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let c_addr = self.args_arena.push(&c_args);
            self.ctx.bind_addr(buf_addr, 0);
            self.ctx.bind_addr(st_addr, 1);
            self.ctx.bind_addr(w_addr, 2);
            self.ctx.bind_addr(c_addr, 3);
            enc.setComputePipelineState(&self.pipes.gdp_conv1d_silu);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((dim as usize).div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
            );
        }
        self.ctx.barrier_dispatch(enc);

        // Householder-3 Gated Delta Product recurrence
        let rec_args = GdpRecurArgs {
            num_heads: self.cfg.gdp_num_v_heads as u32,
            k_dim: self.cfg.gdp_qk_head_dim as u32,
            v_dim: self.cfg.gdp_v_head_dim as u32,
            num_householder: self.cfg.gdp_num_householder as u32,
        };
        let rec_addr = self.args_arena.push(&rec_args);
        self.ctx.bind_addr(self.scratch.gdp_q.gpuAddress(), 0);
        self.ctx.bind_addr(self.scratch.gdp_k.gpuAddress(), 1);
        self.ctx.bind_addr(self.scratch.gdp_v.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.gdp_decay.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.gdp_beta.gpuAddress(), 4);
        self.ctx.bind_addr(gdp.a_log, 5);
        self.ctx.bind_addr(gdp.dt_bias, 6);
        self.ctx.bind_addr(ssm_addr, 7);
        self.ctx.bind_addr(self.scratch.gdp_y.gpuAddress(), 8);
        self.ctx.bind_addr(rec_addr, 9);
        enc.setComputePipelineState(&self.pipes.gdp_recur);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.gdp_num_v_heads * 4, 1, 1),
            mtl_size(128, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        // Mamba-2 Gated RMSNorm (norm_before_gate = False)
        let gn_args = GatedNormArgs {
            num_groups: self.cfg.gdp_num_v_heads as u32,
            group_size: self.cfg.gdp_v_head_dim as u32,
            eps: self.cfg.rms_norm_eps,
            _pad: 0,
        };
        let gn_addr = self.args_arena.push(&gn_args);
        self.ctx.bind_addr(self.scratch.gdp_y.gpuAddress(), 0);
        self.ctx.bind_addr(self.scratch.gdp_gate.gpuAddress(), 1);
        self.ctx.bind_addr(gdp.o_norm, 2);
        self.ctx.bind_addr(gn_addr, 3);
        enc.setComputePipelineState(&self.pipes.rmsnorm_gated_mamba2);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.gdp_num_v_heads, 1, 1),
            mtl_size(self.cfg.gdp_v_head_dim, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        // Output projection wo [3072, 1536]
        self.encode_bf16_gemv(
            enc,
            gdp.wo,
            self.scratch.gdp_y.gpuAddress(),
            self.scratch.mixer_out.gpuAddress(),
            h,
            g_dim,
            0,
            16.0,
        );
    }

    fn encode_mqa_dense(
        &mut self,
        enc: &ComputeEncoder,
        slot: usize,
        a_idx: usize,
        pos: u32,
        seq_len: u32,
        mqa: &SparseMqaWeights,
    ) {
        let h = self.cfg.hidden_size as u32;
        let q_dim = (self.cfg.num_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.num_kv_heads * self.cfg.head_dim) as u32;
        let (k_cache, v_cache, idx_k_cache) = {
            let m = &self.slots[slot].as_ref().expect("slot").mqa[a_idx];
            (
                m.k_cache.gpuAddress(),
                m.v_cache.gpuAddress(),
                m.idx_k_cache.gpuAddress(),
            )
        };

        let x_in = self.scratch.mixer_in.gpuAddress();
        self.encode_bf16_gemv(enc, mqa.wq, x_in, self.scratch.mqa_q.gpuAddress(), q_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, mqa.wk, x_in, self.scratch.mqa_k.gpuAddress(), kv_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, mqa.wv, x_in, self.scratch.mqa_v.gpuAddress(), kv_dim, h, 0, 16.0);
        if let Some(idx) = mqa.indexer {
            self.encode_bf16_gemv(
                enc,
                idx.wk,
                x_in,
                self.scratch.idx_k.gpuAddress(),
                self.cfg.dsa_head_dim as u32,
                h,
                0,
                16.0,
            );
        }
        self.ctx.barrier_dispatch(enc);

        let st_args = MqaStoreArgs {
            pos,
            head_dim: self.cfg.head_dim as u32,
            idx_head_dim: self.cfg.dsa_head_dim as u32,
            has_indexer: if mqa.indexer.is_some() { 1 } else { 0 },
            idx_eps: self.cfg.dsa_norm_eps,
            _pad0: 0,
        };
        let st_addr = self.args_arena.push(&st_args);
        let (kn_w, kn_b) = mqa
            .indexer
            .map(|i| (i.k_norm_w, i.k_norm_b))
            .unwrap_or((k_cache, k_cache));
        self.ctx.bind_addr(self.scratch.mqa_k.gpuAddress(), 0);
        self.ctx.bind_addr(self.scratch.mqa_v.gpuAddress(), 1);
        self.ctx.bind_addr(k_cache, 2);
        self.ctx.bind_addr(v_cache, 3);
        self.ctx.bind_addr(self.scratch.idx_k.gpuAddress(), 4);
        self.ctx.bind_addr(kn_w, 5);
        self.ctx.bind_addr(kn_b, 6);
        self.ctx.bind_addr(idx_k_cache, 7);
        self.ctx.bind_addr(st_addr, 8);
        enc.setComputePipelineState(&self.pipes.mqa_store_kv_and_idx_k);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        let attn_args = MqaAttnArgs {
            count: seq_len,
            use_topk: 0,
            scale: 1.0f32 / (self.cfg.head_dim as f32).sqrt(),
            _pad: 0,
        };
        let attn_addr = self.args_arena.push(&attn_args);
        self.ctx.bind_addr(self.scratch.mqa_q.gpuAddress(), 0);
        self.ctx.bind_addr(k_cache, 1);
        self.ctx.bind_addr(v_cache, 2);
        self.ctx.bind_addr(self.scratch.dsa_topk_indices.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.mqa_out.gpuAddress(), 4);
        self.ctx.bind_addr(attn_addr, 5);
        enc.setComputePipelineState(&self.pipes.mqa_attn_decode);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.num_heads, 1, 1),
            mtl_size(256, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        self.encode_bf16_gemv(
            enc,
            mqa.wo,
            self.scratch.mqa_out.gpuAddress(),
            self.scratch.mixer_out.gpuAddress(),
            h,
            q_dim,
            0,
            16.0,
        );
    }

    fn encode_mqa_pre_sparse(
        &mut self,
        enc: &ComputeEncoder,
        slot: usize,
        a_idx: usize,
        pos: u32,
        seq_len: u32,
        mqa: &SparseMqaWeights,
    ) {
        let idx = mqa.indexer.expect("sparse indexer");
        let h = self.cfg.hidden_size as u32;
        let q_dim = (self.cfg.num_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.num_kv_heads * self.cfg.head_dim) as u32;
        let idx_q_dim = (self.cfg.dsa_n_heads * self.cfg.dsa_head_dim) as u32;
        let (k_cache, v_cache, idx_k_cache) = {
            let m = &self.slots[slot].as_ref().expect("slot").mqa[a_idx];
            (
                m.k_cache.gpuAddress(),
                m.v_cache.gpuAddress(),
                m.idx_k_cache.gpuAddress(),
            )
        };

        let x_in = self.scratch.mixer_in.gpuAddress();
        self.encode_bf16_gemv(enc, mqa.wq, x_in, self.scratch.mqa_q.gpuAddress(), q_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, mqa.wk, x_in, self.scratch.mqa_k.gpuAddress(), kv_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, mqa.wv, x_in, self.scratch.mqa_v.gpuAddress(), kv_dim, h, 0, 16.0);
        self.encode_bf16_gemv(
            enc,
            idx.wk,
            x_in,
            self.scratch.idx_k.gpuAddress(),
            self.cfg.dsa_head_dim as u32,
            h,
            0,
            16.0,
        );
        self.encode_bf16_gemv(
            enc,
            idx.weights_proj,
            x_in,
            self.scratch.idx_w.gpuAddress(),
            self.cfg.dsa_n_heads as u32,
            h,
            0,
            16.0,
        );
        let ln_args = LayerNormArgs {
            dim: h,
            eps: self.cfg.dsa_norm_eps,
            _pad0: 0,
            _pad1: 0,
        };
        let ln_addr = self.args_arena.push(&ln_args);
        self.ctx.bind_addr(x_in, 0);
        self.ctx.bind_addr(idx.q_input_norm_w, 1);
        self.ctx.bind_addr(idx.q_input_norm_b, 2);
        self.ctx.bind_addr(self.scratch.idx_q_in.gpuAddress(), 3);
        self.ctx.bind_addr(ln_addr, 4);
        enc.setComputePipelineState(&self.pipes.layernorm_f32);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        let st_args = MqaStoreArgs {
            pos,
            head_dim: self.cfg.head_dim as u32,
            idx_head_dim: self.cfg.dsa_head_dim as u32,
            has_indexer: 1,
            idx_eps: self.cfg.dsa_norm_eps,
            _pad0: 0,
        };
        let st_addr = self.args_arena.push(&st_args);
        self.ctx.bind_addr(self.scratch.mqa_k.gpuAddress(), 0);
        self.ctx.bind_addr(self.scratch.mqa_v.gpuAddress(), 1);
        self.ctx.bind_addr(k_cache, 2);
        self.ctx.bind_addr(v_cache, 3);
        self.ctx.bind_addr(self.scratch.idx_k.gpuAddress(), 4);
        self.ctx.bind_addr(idx.k_norm_w, 5);
        self.ctx.bind_addr(idx.k_norm_b, 6);
        self.ctx.bind_addr(idx_k_cache, 7);
        self.ctx.bind_addr(st_addr, 8);
        enc.setComputePipelineState(&self.pipes.mqa_store_kv_and_idx_k);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));

        self.encode_bf16_gemv(
            enc,
            idx.wq_b,
            self.scratch.idx_q_in.gpuAddress(),
            self.scratch.idx_q.gpuAddress(),
            idx_q_dim,
            h,
            0,
            16.0,
        );
        self.ctx.barrier_dispatch(enc);

        let ds_args = DsaScoreArgs {
            seq_len,
            n_heads: self.cfg.dsa_n_heads as u32,
            weights_scale: 1.0f32 / ((self.cfg.dsa_head_dim * self.cfg.dsa_n_heads) as f32).sqrt(),
            _pad: 0,
        };
        let ds_addr = self.args_arena.push(&ds_args);
        self.ctx.bind_addr(self.scratch.idx_q.gpuAddress(), 0);
        self.ctx.bind_addr(self.scratch.idx_w.gpuAddress(), 1);
        self.ctx.bind_addr(idx_k_cache, 2);
        self.ctx.bind_addr(self.scratch.dsa_scores.gpuAddress(), 3);
        self.ctx.bind_addr(ds_addr, 4);
        enc.setComputePipelineState(&self.pipes.dsa_score_tokens);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((seq_len as usize).div_ceil(4), 1, 1),
            mtl_size(128, 1, 1),
        );
    }

    fn encode_mqa_post_sparse(
        &mut self,
        enc: &ComputeEncoder,
        slot: usize,
        a_idx: usize,
        mqa: &SparseMqaWeights,
    ) {
        let h = self.cfg.hidden_size as u32;
        let q_dim = (self.cfg.num_heads * self.cfg.head_dim) as u32;
        let (k_cache, v_cache) = {
            let m = &self.slots[slot].as_ref().expect("slot").mqa[a_idx];
            (m.k_cache.gpuAddress(), m.v_cache.gpuAddress())
        };
        let attn_args = MqaAttnArgs {
            count: self.cfg.dsa_topk as u32,
            use_topk: 1,
            scale: 1.0f32 / (self.cfg.head_dim as f32).sqrt(),
            _pad: 0,
        };
        let attn_addr = self.args_arena.push(&attn_args);
        self.ctx.bind_addr(self.scratch.mqa_q.gpuAddress(), 0);
        self.ctx.bind_addr(k_cache, 1);
        self.ctx.bind_addr(v_cache, 2);
        self.ctx.bind_addr(self.scratch.dsa_topk_indices.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.mqa_out.gpuAddress(), 4);
        self.ctx.bind_addr(attn_addr, 5);
        enc.setComputePipelineState(&self.pipes.mqa_attn_decode);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.num_heads, 1, 1),
            mtl_size(256, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        self.encode_bf16_gemv(
            enc,
            mqa.wo,
            self.scratch.mqa_out.gpuAddress(),
            self.scratch.mixer_out.gpuAddress(),
            h,
            q_dim,
            0,
            16.0,
        );
    }

    /// Wave-fused GDP + Shortcut Latent MXFP4 MoE + attention wide_write:
    /// Runs independent MoE & GDP stages in the same GPU waves, eliminating 5 full
    /// device barriers per MoE block and keeping all 60 GPU cores saturated.
    fn encode_gdp_and_routed_moe_interleaved(
        &mut self,
        enc: &ComputeEncoder,
        slot: usize,
        g_idx: usize,
        gdp: &GdpWeights,
        moe: &ShortcutMoeWeights,
        attn_conn: WideConnWeights,
    ) {
        let h = self.cfg.hidden_size as u32;
        let lat = self.cfg.expert_latent_dim as u32;
        let inter = self.cfg.expert_hidden_dim as u32;
        let num_e = self.cfg.num_experts as u32;
        let top_k = self.cfg.top_k as u32;
        let q_dim = (self.cfg.gdp_num_qk_heads * self.cfg.gdp_qk_head_dim) as u32;
        let k_dim = (self.cfg.gdp_num_qk_heads * self.cfg.gdp_num_householder * self.cfg.gdp_qk_head_dim) as u32;
        let v_dim = (self.cfg.gdp_num_v_heads * self.cfg.gdp_num_householder * self.cfg.gdp_v_head_dim) as u32;
        let g_dim = (self.cfg.gdp_num_v_heads * self.cfg.gdp_v_head_dim) as u32;
        let d_dim = self.cfg.gdp_num_v_heads as u32;
        let b_dim = (self.cfg.gdp_num_v_heads * self.cfg.gdp_num_householder) as u32;
        let (conv_q_addr, conv_k_addr, conv_v_addr, ssm_addr) = {
            let g = &self.slots[slot].as_ref().expect("slot").gdp[g_idx];
            (
                g.conv_q.gpuAddress(),
                g.conv_k.gpuAddress(),
                g.conv_v.gpuAddress(),
                g.ssm.gpuAddress(),
            )
        };

        // Wave 1: all input projections (GDP q/k/v/gate/decay/beta + MoE gate/down_proj)
        let x_in = self.scratch.mixer_in.gpuAddress();
        let sc_in = self.scratch.shortcut_in.gpuAddress();
        self.encode_bf16_gemv(enc, gdp.wq, x_in, self.scratch.gdp_q.gpuAddress(), q_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, gdp.wk, x_in, self.scratch.gdp_k.gpuAddress(), k_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, gdp.wv, x_in, self.scratch.gdp_v.gpuAddress(), v_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, gdp.wo_gate, x_in, self.scratch.gdp_gate.gpuAddress(), g_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, gdp.w_decay, x_in, self.scratch.gdp_decay.gpuAddress(), d_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, gdp.w_beta, x_in, self.scratch.gdp_beta.gpuAddress(), b_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, moe.gate, sc_in, self.scratch.router_logits.gpuAddress(), num_e, h, 0, 16.0);
        self.encode_bf16_gemv(enc, moe.down_proj, sc_in, self.scratch.latent_in.gpuAddress(), lat, h, 0, 16.0);
        self.ctx.barrier_dispatch(enc);

        // Wave 2: GDP conv1d (q, k, v) + MoE router top-K
        for (buf_addr, st_addr, w_addr, dim) in [
            (self.scratch.gdp_q.gpuAddress(), conv_q_addr, gdp.q_conv1d, q_dim),
            (self.scratch.gdp_k.gpuAddress(), conv_k_addr, gdp.k_conv1d, k_dim),
            (self.scratch.gdp_v.gpuAddress(), conv_v_addr, gdp.v_conv1d, v_dim),
        ] {
            let c_args = Conv1dArgs {
                dim,
                kernel_size: self.cfg.gdp_conv_kernel as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let c_addr = self.args_arena.push(&c_args);
            self.ctx.bind_addr(buf_addr, 0);
            self.ctx.bind_addr(st_addr, 1);
            self.ctx.bind_addr(w_addr, 2);
            self.ctx.bind_addr(c_addr, 3);
            enc.setComputePipelineState(&self.pipes.gdp_conv1d_silu);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((dim as usize).div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
            );
        }
        let r_args = RouterTopkArgs {
            num_experts: num_e,
            top_k,
            routed_scale: self.cfg.routed_scale,
            _pad: 0,
        };
        let r_addr = self.args_arena.push(&r_args);
        self.ctx.bind_addr(self.scratch.router_logits.gpuAddress(), 0);
        self.ctx.bind_addr(moe.router_biases, 1);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_weights.gpuAddress(), 3);
        self.ctx.bind_addr(r_addr, 4);
        enc.setComputePipelineState(&self.pipes.router_topk_sigmoid);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(512, 1, 1));
        self.ctx.barrier_dispatch(enc);

        // Wave 3: GDP Householder-3 recurrence + MoE MXFP4 W1
        let rec_args = GdpRecurArgs {
            num_heads: self.cfg.gdp_num_v_heads as u32,
            k_dim: self.cfg.gdp_qk_head_dim as u32,
            v_dim: self.cfg.gdp_v_head_dim as u32,
            num_householder: self.cfg.gdp_num_householder as u32,
        };
        let rec_addr = self.args_arena.push(&rec_args);
        self.ctx.bind_addr(self.scratch.gdp_q.gpuAddress(), 0);
        self.ctx.bind_addr(self.scratch.gdp_k.gpuAddress(), 1);
        self.ctx.bind_addr(self.scratch.gdp_v.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.gdp_decay.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.gdp_beta.gpuAddress(), 4);
        self.ctx.bind_addr(gdp.a_log, 5);
        self.ctx.bind_addr(gdp.dt_bias, 6);
        self.ctx.bind_addr(ssm_addr, 7);
        self.ctx.bind_addr(self.scratch.gdp_y.gpuAddress(), 8);
        self.ctx.bind_addr(rec_addr, 9);
        enc.setComputePipelineState(&self.pipes.gdp_recur);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.gdp_num_v_heads * 4, 1, 1),
            mtl_size(128, 1, 1),
        );

        let w1_args = Mxfp4W1Args {
            n: inter,
            k: lat,
            clamp_scale: self.cfg.clamped_relu2_scale,
            _pad: 0,
        };
        let w1_addr = self.args_arena.push(&w1_args);
        self.ctx.bind_addr(moe.w1_weight, 0);
        self.ctx.bind_addr(moe.w1_scale, 1);
        self.ctx.bind_addr(self.scratch.latent_in.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.moe_inter.gpuAddress(), 4);
        self.ctx.bind_addr(w1_addr, 5);
        enc.setComputePipelineState(&self.pipes.mxfp4_moe_w1_act);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((inter as usize).div_ceil(4), top_k as usize, 1),
            mtl_size(128, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        // Wave 4: GDP Mamba-2 gated RMSNorm + MoE MXFP4 W2
        let gn_args = GatedNormArgs {
            num_groups: self.cfg.gdp_num_v_heads as u32,
            group_size: self.cfg.gdp_v_head_dim as u32,
            eps: self.cfg.rms_norm_eps,
            _pad: 0,
        };
        let gn_addr = self.args_arena.push(&gn_args);
        self.ctx.bind_addr(self.scratch.gdp_y.gpuAddress(), 0);
        self.ctx.bind_addr(self.scratch.gdp_gate.gpuAddress(), 1);
        self.ctx.bind_addr(gdp.o_norm, 2);
        self.ctx.bind_addr(gn_addr, 3);
        enc.setComputePipelineState(&self.pipes.rmsnorm_gated_mamba2);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.gdp_num_v_heads, 1, 1),
            mtl_size(self.cfg.gdp_v_head_dim, 1, 1),
        );

        let w2_args = Mxfp4W2Args {
            n: lat,
            k: inter,
            top_k,
            _pad: 0,
        };
        let w2_addr = self.args_arena.push(&w2_args);
        self.ctx.bind_addr(moe.w2_weight, 0);
        self.ctx.bind_addr(moe.w2_scale, 1);
        self.ctx.bind_addr(self.scratch.moe_inter.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.topk_weights.gpuAddress(), 4);
        self.ctx.bind_addr(self.scratch.latent_out.gpuAddress(), 5);
        self.ctx.bind_addr(w2_addr, 6);
        enc.setComputePipelineState(&self.pipes.mxfp4_moe_w2_accum);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((lat as usize).div_ceil(2), 1, 1),
            mtl_size(64, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        // Wave 5: GDP wo + MoE routed_expert_norm
        self.encode_bf16_gemv(
            enc,
            gdp.wo,
            self.scratch.gdp_y.gpuAddress(),
            self.scratch.mixer_out.gpuAddress(),
            h,
            g_dim,
            0,
            16.0,
        );
        let rn_args = RmsNormArgs {
            dim: lat,
            eps: self.cfg.rms_norm_eps,
            _pad0: 0,
            _pad1: 0,
        };
        let rn_addr = self.args_arena.push(&rn_args);
        self.ctx.bind_addr(self.scratch.latent_out.gpuAddress(), 0);
        self.ctx.bind_addr(moe.routed_norm, 1);
        self.ctx.bind_addr(rn_addr, 2);
        enc.setComputePipelineState(&self.pipes.rmsnorm_f32);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        // Wave 6: attention wide_write(streams) + MoE up_proj(routed_out) (100% disjoint outputs!)
        self.encode_wide_write(
            enc,
            self.scratch.mixer_out.gpuAddress(),
            self.scratch.mixer_out.gpuAddress(),
            attn_conn,
            false,
        );
        self.encode_bf16_gemv(
            enc,
            moe.up_proj,
            self.scratch.latent_out.gpuAddress(),
            self.scratch.routed_out.gpuAddress(),
            h,
            lat,
            0,
            16.0,
        );
        self.ctx.barrier_dispatch(enc);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mqa_dense_and_routed_moe_interleaved(
        &mut self,
        enc: &ComputeEncoder,
        slot: usize,
        a_idx: usize,
        pos: u32,
        seq_len: u32,
        mqa: &SparseMqaWeights,
        moe: &ShortcutMoeWeights,
        attn_conn: WideConnWeights,
    ) {
        let h = self.cfg.hidden_size as u32;
        let lat = self.cfg.expert_latent_dim as u32;
        let inter = self.cfg.expert_hidden_dim as u32;
        let num_e = self.cfg.num_experts as u32;
        let top_k = self.cfg.top_k as u32;
        let q_dim = (self.cfg.num_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.num_kv_heads * self.cfg.head_dim) as u32;
        let (k_cache, v_cache, idx_k_cache) = {
            let m = &self.slots[slot].as_ref().expect("slot").mqa[a_idx];
            (
                m.k_cache.gpuAddress(),
                m.v_cache.gpuAddress(),
                m.idx_k_cache.gpuAddress(),
            )
        };

        // Wave 1: MQA q/k/v/idx_k + MoE gate/down_proj
        let x_in = self.scratch.mixer_in.gpuAddress();
        let sc_in = self.scratch.shortcut_in.gpuAddress();
        self.encode_bf16_gemv(enc, mqa.wq, x_in, self.scratch.mqa_q.gpuAddress(), q_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, mqa.wk, x_in, self.scratch.mqa_k.gpuAddress(), kv_dim, h, 0, 16.0);
        self.encode_bf16_gemv(enc, mqa.wv, x_in, self.scratch.mqa_v.gpuAddress(), kv_dim, h, 0, 16.0);
        if let Some(idx) = mqa.indexer {
            self.encode_bf16_gemv(
                enc,
                idx.wk,
                x_in,
                self.scratch.idx_k.gpuAddress(),
                self.cfg.dsa_head_dim as u32,
                h,
                0,
                16.0,
            );
        }
        self.encode_bf16_gemv(enc, moe.gate, sc_in, self.scratch.router_logits.gpuAddress(), num_e, h, 0, 16.0);
        self.encode_bf16_gemv(enc, moe.down_proj, sc_in, self.scratch.latent_in.gpuAddress(), lat, h, 0, 16.0);
        self.ctx.barrier_dispatch(enc);

        // Wave 2: MQA KV+idx_k store + MoE router top-K
        let st_args = MqaStoreArgs {
            pos,
            head_dim: self.cfg.head_dim as u32,
            idx_head_dim: self.cfg.dsa_head_dim as u32,
            has_indexer: if mqa.indexer.is_some() { 1 } else { 0 },
            idx_eps: self.cfg.dsa_norm_eps,
            _pad0: 0,
        };
        let st_addr = self.args_arena.push(&st_args);
        let (kn_w, kn_b) = mqa
            .indexer
            .map(|i| (i.k_norm_w, i.k_norm_b))
            .unwrap_or((k_cache, k_cache));
        self.ctx.bind_addr(self.scratch.mqa_k.gpuAddress(), 0);
        self.ctx.bind_addr(self.scratch.mqa_v.gpuAddress(), 1);
        self.ctx.bind_addr(k_cache, 2);
        self.ctx.bind_addr(v_cache, 3);
        self.ctx.bind_addr(self.scratch.idx_k.gpuAddress(), 4);
        self.ctx.bind_addr(kn_w, 5);
        self.ctx.bind_addr(kn_b, 6);
        self.ctx.bind_addr(idx_k_cache, 7);
        self.ctx.bind_addr(st_addr, 8);
        enc.setComputePipelineState(&self.pipes.mqa_store_kv_and_idx_k);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));

        let r_args = RouterTopkArgs {
            num_experts: num_e,
            top_k,
            routed_scale: self.cfg.routed_scale,
            _pad: 0,
        };
        let r_addr = self.args_arena.push(&r_args);
        self.ctx.bind_addr(self.scratch.router_logits.gpuAddress(), 0);
        self.ctx.bind_addr(moe.router_biases, 1);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_weights.gpuAddress(), 3);
        self.ctx.bind_addr(r_addr, 4);
        enc.setComputePipelineState(&self.pipes.router_topk_sigmoid);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(512, 1, 1));
        self.ctx.barrier_dispatch(enc);

        // Wave 3: MQA attn decode + MoE MXFP4 W1
        let attn_args = MqaAttnArgs {
            count: seq_len,
            use_topk: 0,
            scale: 1.0f32 / (self.cfg.head_dim as f32).sqrt(),
            _pad: 0,
        };
        let attn_addr = self.args_arena.push(&attn_args);
        self.ctx.bind_addr(self.scratch.mqa_q.gpuAddress(), 0);
        self.ctx.bind_addr(k_cache, 1);
        self.ctx.bind_addr(v_cache, 2);
        self.ctx.bind_addr(self.scratch.dsa_topk_indices.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.mqa_out.gpuAddress(), 4);
        self.ctx.bind_addr(attn_addr, 5);
        enc.setComputePipelineState(&self.pipes.mqa_attn_decode);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(self.cfg.num_heads, 1, 1),
            mtl_size(256, 1, 1),
        );

        let w1_args = Mxfp4W1Args {
            n: inter,
            k: lat,
            clamp_scale: self.cfg.clamped_relu2_scale,
            _pad: 0,
        };
        let w1_addr = self.args_arena.push(&w1_args);
        self.ctx.bind_addr(moe.w1_weight, 0);
        self.ctx.bind_addr(moe.w1_scale, 1);
        self.ctx.bind_addr(self.scratch.latent_in.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.moe_inter.gpuAddress(), 4);
        self.ctx.bind_addr(w1_addr, 5);
        enc.setComputePipelineState(&self.pipes.mxfp4_moe_w1_act);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((inter as usize).div_ceil(4), top_k as usize, 1),
            mtl_size(128, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        // Wave 4: MQA wo + MoE MXFP4 W2
        self.encode_bf16_gemv(
            enc,
            mqa.wo,
            self.scratch.mqa_out.gpuAddress(),
            self.scratch.mixer_out.gpuAddress(),
            h,
            q_dim,
            0,
            16.0,
        );
        let w2_args = Mxfp4W2Args {
            n: lat,
            k: inter,
            top_k,
            _pad: 0,
        };
        let w2_addr = self.args_arena.push(&w2_args);
        self.ctx.bind_addr(moe.w2_weight, 0);
        self.ctx.bind_addr(moe.w2_scale, 1);
        self.ctx.bind_addr(self.scratch.moe_inter.gpuAddress(), 2);
        self.ctx.bind_addr(self.scratch.topk_ids.gpuAddress(), 3);
        self.ctx.bind_addr(self.scratch.topk_weights.gpuAddress(), 4);
        self.ctx.bind_addr(self.scratch.latent_out.gpuAddress(), 5);
        self.ctx.bind_addr(w2_addr, 6);
        enc.setComputePipelineState(&self.pipes.mxfp4_moe_w2_accum);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((lat as usize).div_ceil(2), 1, 1),
            mtl_size(64, 1, 1),
        );
        self.ctx.barrier_dispatch(enc);

        // Wave 5: attention wide_write(streams) + MoE routed_expert_norm
        self.encode_wide_write(
            enc,
            self.scratch.mixer_out.gpuAddress(),
            self.scratch.mixer_out.gpuAddress(),
            attn_conn,
            false,
        );
        let rn_args = RmsNormArgs {
            dim: lat,
            eps: self.cfg.rms_norm_eps,
            _pad0: 0,
            _pad1: 0,
        };
        let rn_addr = self.args_arena.push(&rn_args);
        self.ctx.bind_addr(self.scratch.latent_out.gpuAddress(), 0);
        self.ctx.bind_addr(moe.routed_norm, 1);
        self.ctx.bind_addr(rn_addr, 2);
        enc.setComputePipelineState(&self.pipes.rmsnorm_f32);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        // Wave 6: MoE up_proj(routed_out)
        self.encode_bf16_gemv(
            enc,
            moe.up_proj,
            self.scratch.latent_out.gpuAddress(),
            self.scratch.routed_out.gpuAddress(),
            h,
            lat,
            0,
            16.0,
        );
        self.ctx.barrier_dispatch(enc);
    }
}

// -----------------------------------------------------------------------------
// Unit Tests: Metal 4 Kernel vs Independent CPU FP32 Reference Parity
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        let rounding = 0x7FFFu32 + ((bits >> 16) & 1);
        ((bits.wrapping_add(rounding)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f32) -> f32 {
        x * sigmoid(x)
    }

    fn clamped_relu2_cpu(x: f32, scale: f32) -> f32 {
        let c = scale * (x / scale).tanh();
        let r = c.max(0.0);
        r * r
    }

    const FP4_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    fn e8m0_cpu(e: u8) -> f32 {
        if e == 0 {
            0.0
        } else {
            f32::from_bits((e as u32) << 23)
        }
    }

    /// Spock witness (`specs/sinter_nemochonk_and_qwen4_mtp.spock`): verifies Nemochonk
    /// wide-residual and clamped-ReLU2 Metal 4 parity and slot isolation.
    #[test]
    fn metal4_nemochonk_wide_residual_and_clamped_relu2_parity() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let pipes = NemoChonkPipelines::compile(&ctx).expect("compile nemochonk.metal");

        let h = 256usize;
        let s = 3usize;
        let eps = 1e-5f32;
        let max_forget = 0.1f32;

        let streams_buf = ctx.alloc_shared(s * h * 4).unwrap();
        let read_logit_buf = ctx.alloc_shared(s * 2).unwrap();
        let write_logit_buf = ctx.alloc_shared(s * 2).unwrap();
        let ret_logit_buf = ctx.alloc_shared(s * 2).unwrap();
        let norm_w_buf = ctx.alloc_shared(h * 2).unwrap();
        let update_buf = ctx.alloc_shared(h * 4).unwrap();
        let extra_buf = ctx.alloc_shared(h * 4).unwrap();
        let out_normed_buf = ctx.alloc_shared(h * 4).unwrap();
        let args_buf = ctx.alloc_shared(256).unwrap();

        let mut streams_cpu = vec![0.0f32; s * h];
        for i in 0..s * h {
            streams_cpu[i] = ((i as f32 * 0.037).sin()) * 1.5;
        }
        buf_slice_mut::<f32>(&streams_buf, s * h).copy_from_slice(&streams_cpu);

        let r_logits = [0.25f32, -0.5, 1.1];
        let w_logits = [-1.2f32, 0.3, 0.8];
        let ret_logits = [2.0f32, 0.5, -0.4];
        for i in 0..s {
            buf_slice_mut::<u16>(&read_logit_buf, s)[i] = f32_to_bf16(r_logits[i]);
            buf_slice_mut::<u16>(&write_logit_buf, s)[i] = f32_to_bf16(w_logits[i]);
            buf_slice_mut::<u16>(&ret_logit_buf, s)[i] = f32_to_bf16(ret_logits[i]);
        }
        let mut norm_w_cpu = vec![0.0f32; h];
        let mut upd_cpu = vec![0.0f32; h];
        let mut ext_cpu = vec![0.0f32; h];
        for i in 0..h {
            let nw = 0.8 + 0.4 * ((i as f32 * 0.11).cos());
            let b = f32_to_bf16(nw);
            buf_slice_mut::<u16>(&norm_w_buf, h)[i] = b;
            norm_w_cpu[i] = bf16_to_f32(b);
            upd_cpu[i] = (i as f32 * 0.07).cos();
            ext_cpu[i] = (i as f32 * 0.13).sin() * 0.5;
        }
        buf_slice_mut::<f32>(&update_buf, h).copy_from_slice(&upd_cpu);
        buf_slice_mut::<f32>(&extra_buf, h).copy_from_slice(&ext_cpu);

        let r_args = WideReadNormArgs {
            hidden_size: h as u32,
            num_streams: s as u32,
            eps,
            _pad: 0,
        };
        let w_args = WideWriteArgs {
            hidden_size: h as u32,
            num_streams: s as u32,
            max_forget,
            has_extra: 1,
        };
        unsafe {
            std::ptr::write(args_buf.contents().as_ptr() as *mut WideReadNormArgs, r_args);
            std::ptr::write(
                (args_buf.contents().as_ptr() as *mut u8).add(64) as *mut WideWriteArgs,
                w_args,
            );
        }
        ctx.commit_residency();

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        ctx.bind_addr(streams_buf.gpuAddress(), 0);
        ctx.bind_addr(read_logit_buf.gpuAddress(), 1);
        ctx.bind_addr(norm_w_buf.gpuAddress(), 2);
        ctx.bind_addr(out_normed_buf.gpuAddress(), 3);
        ctx.bind_addr(args_buf.gpuAddress(), 4);
        enc.setComputePipelineState(&pipes.wide_read_rmsnorm);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        ctx.bind_addr(streams_buf.gpuAddress(), 0);
        ctx.bind_addr(update_buf.gpuAddress(), 1);
        ctx.bind_addr(extra_buf.gpuAddress(), 2);
        ctx.bind_addr(write_logit_buf.gpuAddress(), 3);
        ctx.bind_addr(ret_logit_buf.gpuAddress(), 4);
        ctx.bind_addr(args_buf.gpuAddress() + 64, 5);
        enc.setComputePipelineState(&pipes.wide_write);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        // CPU reference for wide_read_rmsnorm
        let rw: Vec<f32> = (0..s)
            .map(|i| sigmoid(bf16_to_f32(f32_to_bf16(r_logits[i]))))
            .collect();
        let mut mix = vec![0.0f32; h];
        let mut sq = 0.0f32;
        for i in 0..h {
            for si in 0..s {
                mix[i] += rw[si] * streams_cpu[si * h + i];
            }
            sq += mix[i] * mix[i];
        }
        let inv = 1.0 / (sq / h as f32 + eps).sqrt();
        let gpu_norm = buf_slice::<f32>(&out_normed_buf, h);
        let mut max_err = 0.0f32;
        for i in 0..h {
            let expected = mix[i] * inv * norm_w_cpu[i];
            max_err = max_err.max((gpu_norm[i] - expected).abs());
        }
        assert!(max_err < 1e-4, "wide_read_rmsnorm max_err={max_err}");

        // CPU reference for wide_write
        let gpu_streams = buf_slice::<f32>(&streams_buf, s * h);
        let mut max_w_err = 0.0f32;
        for si in 0..s {
            let ww = 2.0 * sigmoid(bf16_to_f32(f32_to_bf16(w_logits[si])));
            let rt = 1.0 - max_forget * sigmoid(-bf16_to_f32(f32_to_bf16(ret_logits[si])));
            for i in 0..h {
                let expected = streams_cpu[si * h + i] * rt + (upd_cpu[i] + ext_cpu[i]) * ww;
                max_w_err = max_w_err.max((gpu_streams[si * h + i] - expected).abs());
            }
        }
        assert!(max_w_err < 1e-4, "wide_write max_err={max_w_err}");
    }

    #[test]
    fn metal4_nemochonk_gdp_householder3_and_mamba2_norm_parity() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let pipes = NemoChonkPipelines::compile(&ctx).expect("compile nemochonk.metal");

        let nh = 24usize;
        let kd = 128usize;
        let vd = 64usize;
        let hh = 3usize;
        let eps = 1e-5f32;

        let q_buf = ctx.alloc_shared(nh * kd * 4).unwrap();
        let k_buf = ctx.alloc_shared(nh * hh * kd * 4).unwrap();
        let v_buf = ctx.alloc_shared(nh * hh * vd * 4).unwrap();
        let decay_buf = ctx.alloc_shared(nh * 4).unwrap();
        let beta_buf = ctx.alloc_shared(nh * hh * 4).unwrap();
        let a_log_buf = ctx.alloc_shared(nh * 2).unwrap();
        let dt_bias_buf = ctx.alloc_shared(nh * 2).unwrap();
        let ssm_buf = ctx.alloc_shared(nh * vd * kd * 4).unwrap();
        let out_y_buf = ctx.alloc_shared(nh * vd * 4).unwrap();
        let gate_buf = ctx.alloc_shared(nh * vd * 4).unwrap();
        let norm_w_buf = ctx.alloc_shared(nh * vd * 2).unwrap();
        let args_buf = ctx.alloc_shared(256).unwrap();

        let q_cpu: Vec<f32> = (0..nh * kd).map(|i| ((i as f32 * 0.019).sin()) * 0.7).collect();
        let k_cpu: Vec<f32> = (0..nh * hh * kd).map(|i| ((i as f32 * 0.023).cos()) * 0.6).collect();
        let v_cpu: Vec<f32> = (0..nh * hh * vd).map(|i| ((i as f32 * 0.031).sin()) * 0.8).collect();
        let decay_cpu: Vec<f32> = (0..nh).map(|i| -0.5 + 0.1 * i as f32).collect();
        let beta_cpu: Vec<f32> = (0..nh * hh).map(|i| -1.0 + 0.05 * i as f32).collect();
        let a_log_bf: Vec<u16> = (0..nh).map(|i| f32_to_bf16(-1.5 + 0.05 * i as f32)).collect();
        let dt_bias_bf: Vec<u16> = (0..nh).map(|i| f32_to_bf16(0.2 - 0.02 * i as f32)).collect();
        let mut ssm_cpu: Vec<f32> = (0..nh * vd * kd)
            .map(|i| ((i as f32 * 0.007).sin()) * 0.1)
            .collect();
        let gate_cpu: Vec<f32> = (0..nh * vd).map(|i| ((i as f32 * 0.041).cos()) * 1.2).collect();
        let norm_w_bf: Vec<u16> = (0..nh * vd)
            .map(|i| f32_to_bf16(0.9 + 0.2 * (i as f32 * 0.03).sin()))
            .collect();

        buf_slice_mut::<f32>(&q_buf, q_cpu.len()).copy_from_slice(&q_cpu);
        buf_slice_mut::<f32>(&k_buf, k_cpu.len()).copy_from_slice(&k_cpu);
        buf_slice_mut::<f32>(&v_buf, v_cpu.len()).copy_from_slice(&v_cpu);
        buf_slice_mut::<f32>(&decay_buf, decay_cpu.len()).copy_from_slice(&decay_cpu);
        buf_slice_mut::<f32>(&beta_buf, beta_cpu.len()).copy_from_slice(&beta_cpu);
        buf_slice_mut::<u16>(&a_log_buf, nh).copy_from_slice(&a_log_bf);
        buf_slice_mut::<u16>(&dt_bias_buf, nh).copy_from_slice(&dt_bias_bf);
        buf_slice_mut::<f32>(&ssm_buf, ssm_cpu.len()).copy_from_slice(&ssm_cpu);
        buf_slice_mut::<f32>(&gate_buf, gate_cpu.len()).copy_from_slice(&gate_cpu);
        buf_slice_mut::<u16>(&norm_w_buf, norm_w_bf.len()).copy_from_slice(&norm_w_bf);

        let rec_args = GdpRecurArgs {
            num_heads: nh as u32,
            k_dim: kd as u32,
            v_dim: vd as u32,
            num_householder: hh as u32,
        };
        let gn_args = GatedNormArgs {
            num_groups: nh as u32,
            group_size: vd as u32,
            eps,
            _pad: 0,
        };
        unsafe {
            std::ptr::write(args_buf.contents().as_ptr() as *mut GdpRecurArgs, rec_args);
            std::ptr::write(
                (args_buf.contents().as_ptr() as *mut u8).add(64) as *mut GatedNormArgs,
                gn_args,
            );
        }
        ctx.commit_residency();

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        ctx.bind_addr(q_buf.gpuAddress(), 0);
        ctx.bind_addr(k_buf.gpuAddress(), 1);
        ctx.bind_addr(v_buf.gpuAddress(), 2);
        ctx.bind_addr(decay_buf.gpuAddress(), 3);
        ctx.bind_addr(beta_buf.gpuAddress(), 4);
        ctx.bind_addr(a_log_buf.gpuAddress(), 5);
        ctx.bind_addr(dt_bias_buf.gpuAddress(), 6);
        ctx.bind_addr(ssm_buf.gpuAddress(), 7);
        ctx.bind_addr(out_y_buf.gpuAddress(), 8);
        ctx.bind_addr(args_buf.gpuAddress(), 9);
        enc.setComputePipelineState(&pipes.gdp_recur);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(nh * 4, 1, 1), mtl_size(128, 1, 1));
        ctx.barrier_dispatch(&enc);

        ctx.bind_addr(out_y_buf.gpuAddress(), 0);
        ctx.bind_addr(gate_buf.gpuAddress(), 1);
        ctx.bind_addr(norm_w_buf.gpuAddress(), 2);
        ctx.bind_addr(args_buf.gpuAddress() + 64, 3);
        enc.setComputePipelineState(&pipes.rmsnorm_gated_mamba2);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(nh, 1, 1), mtl_size(vd, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        // CPU FP32 reference for GDP Householder-3 + Mamba-2 gated RMSNorm
        let mut y_cpu = vec![0.0f32; nh * vd];
        for h in 0..nh {
            let d_in = decay_cpu[h] + bf16_to_f32(dt_bias_bf[h]);
            let sp = if d_in <= 20.0 {
                (1.0 + d_in.exp()).ln()
            } else {
                d_in
            };
            let g = -(bf16_to_f32(a_log_bf[h]).exp()) * sp;
            let decay = g.exp();
            let base = h * vd * kd;
            for j in 0..hh {
                if j == 0 {
                    for x in &mut ssm_cpu[base..base + vd * kd] {
                        *x *= decay;
                    }
                }
                let k_slice = &k_cpu[(h * hh + j) * kd..(h * hh + j + 1) * kd];
                let k_norm: f32 = k_slice.iter().map(|v| v * v).sum::<f32>();
                let inv_k = 1.0 / (k_norm + 1e-6).sqrt();
                let beta = sigmoid(beta_cpu[h * hh + j]);
                let v_slice = &v_cpu[(h * hh + j) * vd..(h * hh + j + 1) * vd];
                for vi in 0..vd {
                    let row = &mut ssm_cpu[base + vi * kd..base + (vi + 1) * kd];
                    let pred: f32 = row
                        .iter()
                        .zip(k_slice.iter())
                        .map(|(&s, &k)| s * (k * inv_k))
                        .sum();
                    let delta = (v_slice[vi] - pred) * beta;
                    for (s, &k) in row.iter_mut().zip(k_slice.iter()) {
                        *s += delta * (k * inv_k);
                    }
                }
            }
            let q_slice = &q_cpu[h * kd..(h + 1) * kd];
            let q_norm: f32 = q_slice.iter().map(|v| v * v).sum::<f32>();
            let inv_q = (1.0 / (q_norm + 1e-6).sqrt()) / (kd as f32).sqrt();
            let mut z = vec![0.0f32; vd];
            let mut z_sq = 0.0f32;
            for vi in 0..vd {
                let row = &ssm_cpu[base + vi * kd..base + (vi + 1) * kd];
                let yv: f32 = row
                    .iter()
                    .zip(q_slice.iter())
                    .map(|(&s, &q)| s * (q * inv_q))
                    .sum();
                z[vi] = yv * silu(gate_cpu[h * vd + vi]);
                z_sq += z[vi] * z[vi];
            }
            let inv_rms = 1.0 / (z_sq / vd as f32 + eps).sqrt();
            for vi in 0..vd {
                y_cpu[h * vd + vi] = z[vi] * inv_rms * bf16_to_f32(norm_w_bf[h * vd + vi]);
            }
        }

        let gpu_y = buf_slice::<f32>(&out_y_buf, nh * vd);
        let max_y_err = gpu_y
            .iter()
            .zip(y_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_y_err < 1e-4, "gdp_recur + mamba2_norm max_err={max_y_err}");

        let gpu_ssm = buf_slice::<f32>(&ssm_buf, nh * vd * kd);
        let max_s_err = gpu_ssm
            .iter()
            .zip(ssm_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_s_err < 1e-4, "gdp_recur ssm state max_err={max_s_err}");
    }

    #[test]
    fn metal4_nemochonk_router_and_mxfp4_moe_parity() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let pipes = NemoChonkPipelines::compile(&ctx).expect("compile nemochonk.metal");

        let num_e = 512usize;
        let top_k = 10usize;
        let routed_scale = 3.16f32;
        let lat = 256usize;
        let inter = 512usize;
        let clamp = 16.0f32;

        let logits_buf = ctx.alloc_shared(num_e * 4).unwrap();
        let bias_buf = ctx.alloc_shared(num_e * 4).unwrap();
        let topk_ids_buf = ctx.alloc_shared(top_k * 4).unwrap();
        let topk_w_buf = ctx.alloc_shared(top_k * 4).unwrap();

        let w1_w_buf = ctx.alloc_shared(num_e * inter * (lat / 2)).unwrap();
        let w1_s_buf = ctx.alloc_shared(num_e * inter * (lat / 32)).unwrap();
        let w2_w_buf = ctx.alloc_shared(num_e * lat * (inter / 2)).unwrap();
        let w2_s_buf = ctx.alloc_shared(num_e * lat * (inter / 32)).unwrap();
        let x_lat_buf = ctx.alloc_shared(lat * 4).unwrap();
        let inter_buf = ctx.alloc_shared(top_k * inter * 4).unwrap();
        let out_lat_buf = ctx.alloc_shared(lat * 4).unwrap();
        let args_buf = ctx.alloc_shared(256).unwrap();

        let logits_cpu: Vec<f32> = (0..num_e).map(|i| ((i as f32 * 0.173).sin()) * 3.0).collect();
        let bias_cpu: Vec<f32> = (0..num_e).map(|i| ((i as f32 * 0.091).cos()) * 0.25).collect();
        buf_slice_mut::<f32>(&logits_buf, num_e).copy_from_slice(&logits_cpu);
        buf_slice_mut::<f32>(&bias_buf, num_e).copy_from_slice(&bias_cpu);

        let x_cpu: Vec<f32> = (0..lat).map(|i| ((i as f32 * 0.23).sin()) * 0.5).collect();
        buf_slice_mut::<f32>(&x_lat_buf, lat).copy_from_slice(&x_cpu);

        let w1_w_cpu: Vec<u8> = (0..num_e * inter * (lat / 2))
            .map(|i| ((i * 73 + 19) % 256) as u8)
            .collect();
        let w1_s_cpu: Vec<u8> = (0..num_e * inter * (lat / 32))
            .map(|i| 122 + (i % 7) as u8)
            .collect();
        let w2_w_cpu: Vec<u8> = (0..num_e * lat * (inter / 2))
            .map(|i| ((i * 59 + 11) % 256) as u8)
            .collect();
        let w2_s_cpu: Vec<u8> = (0..num_e * lat * (inter / 32))
            .map(|i| 121 + (i % 6) as u8)
            .collect();

        buf_slice_mut::<u8>(&w1_w_buf, w1_w_cpu.len()).copy_from_slice(&w1_w_cpu);
        buf_slice_mut::<u8>(&w1_s_buf, w1_s_cpu.len()).copy_from_slice(&w1_s_cpu);
        buf_slice_mut::<u8>(&w2_w_buf, w2_w_cpu.len()).copy_from_slice(&w2_w_cpu);
        buf_slice_mut::<u8>(&w2_s_buf, w2_s_cpu.len()).copy_from_slice(&w2_s_cpu);

        let r_args = RouterTopkArgs {
            num_experts: num_e as u32,
            top_k: top_k as u32,
            routed_scale,
            _pad: 0,
        };
        let w1_args = Mxfp4W1Args {
            n: inter as u32,
            k: lat as u32,
            clamp_scale: clamp,
            _pad: 0,
        };
        let w2_args = Mxfp4W2Args {
            n: lat as u32,
            k: inter as u32,
            top_k: top_k as u32,
            _pad: 0,
        };
        unsafe {
            std::ptr::write(args_buf.contents().as_ptr() as *mut RouterTopkArgs, r_args);
            std::ptr::write(
                (args_buf.contents().as_ptr() as *mut u8).add(64) as *mut Mxfp4W1Args,
                w1_args,
            );
            std::ptr::write(
                (args_buf.contents().as_ptr() as *mut u8).add(128) as *mut Mxfp4W2Args,
                w2_args,
            );
        }
        ctx.commit_residency();

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        ctx.bind_addr(logits_buf.gpuAddress(), 0);
        ctx.bind_addr(bias_buf.gpuAddress(), 1);
        ctx.bind_addr(topk_ids_buf.gpuAddress(), 2);
        ctx.bind_addr(topk_w_buf.gpuAddress(), 3);
        ctx.bind_addr(args_buf.gpuAddress(), 4);
        enc.setComputePipelineState(&pipes.router_topk_sigmoid);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(512, 1, 1));
        ctx.barrier_dispatch(&enc);

        ctx.bind_addr(w1_w_buf.gpuAddress(), 0);
        ctx.bind_addr(w1_s_buf.gpuAddress(), 1);
        ctx.bind_addr(x_lat_buf.gpuAddress(), 2);
        ctx.bind_addr(topk_ids_buf.gpuAddress(), 3);
        ctx.bind_addr(inter_buf.gpuAddress(), 4);
        ctx.bind_addr(args_buf.gpuAddress() + 64, 5);
        enc.setComputePipelineState(&pipes.mxfp4_moe_w1_act);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(inter / 4, top_k, 1),
            mtl_size(128, 1, 1),
        );
        ctx.barrier_dispatch(&enc);

        ctx.bind_addr(w2_w_buf.gpuAddress(), 0);
        ctx.bind_addr(w2_s_buf.gpuAddress(), 1);
        ctx.bind_addr(inter_buf.gpuAddress(), 2);
        ctx.bind_addr(topk_ids_buf.gpuAddress(), 3);
        ctx.bind_addr(topk_w_buf.gpuAddress(), 4);
        ctx.bind_addr(out_lat_buf.gpuAddress(), 5);
        ctx.bind_addr(args_buf.gpuAddress() + 128, 6);
        enc.setComputePipelineState(&pipes.mxfp4_moe_w2_accum);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(lat / 2, 1, 1), mtl_size(64, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        // CPU reference
        let mut pairs: Vec<(f32, usize, f32)> = (0..num_e)
            .map(|i| {
                let sc = sigmoid(logits_cpu[i]);
                (sc + bias_cpu[i], i, sc)
            })
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let top_ids: Vec<usize> = pairs[..top_k].iter().map(|p| p.1).collect();
        let sum_sc: f32 = pairs[..top_k].iter().map(|p| p.2).sum();
        let top_w: Vec<f32> = pairs[..top_k]
            .iter()
            .map(|p| p.2 / sum_sc * routed_scale)
            .collect();

        let gpu_ids = buf_slice::<u32>(&topk_ids_buf, top_k);
        let gpu_w = buf_slice::<f32>(&topk_w_buf, top_k);
        for k in 0..top_k {
            assert_eq!(gpu_ids[k] as usize, top_ids[k], "router topk id mismatch at {k}");
            assert!(
                (gpu_w[k] - top_w[k]).abs() < 1e-4,
                "router weight mismatch at {k}: {} vs {}",
                gpu_w[k],
                top_w[k]
            );
        }

        let mut out_cpu = vec![0.0f32; lat];
        for slot in 0..top_k {
            let eid = top_ids[slot];
            let mut h_act = vec![0.0f32; inter];
            for r in 0..inter {
                let mut acc = 0.0f32;
                for c in 0..lat {
                    let b = w1_w_cpu[(eid * inter + r) * (lat / 2) + (c / 2)];
                    let nib = if c % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    let sc = e8m0_cpu(w1_s_cpu[(eid * inter + r) * (lat / 32) + (c / 32)]);
                    acc += FP4_LUT[nib as usize] * sc * x_cpu[c];
                }
                h_act[r] = clamped_relu2_cpu(acc, clamp);
            }
            for r in 0..lat {
                let mut acc = 0.0f32;
                for c in 0..inter {
                    let b = w2_w_cpu[(eid * lat + r) * (inter / 2) + (c / 2)];
                    let nib = if c % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    let sc = e8m0_cpu(w2_s_cpu[(eid * lat + r) * (inter / 32) + (c / 32)]);
                    acc += FP4_LUT[nib as usize] * sc * h_act[c];
                }
                out_cpu[r] += top_w[slot] * acc;
            }
        }

        let gpu_out = buf_slice::<f32>(&out_lat_buf, lat);
        let max_err = gpu_out
            .iter()
            .zip(out_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "mxfp4_moe w1+w2 max_err={max_err}");
    }

    #[test]
    fn metal4_nemochonk_sparse_mqa_and_dsa_indexer_parity() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let pipes = NemoChonkPipelines::compile(&ctx).expect("compile nemochonk.metal");

        let seq_len = 16usize;
        let nh = 16usize;
        let hd = 256usize;
        let idx_hd = 128usize;
        let idx_nh = 4usize;

        let q_buf = ctx.alloc_shared(nh * hd * 4).unwrap();
        let k_cache = ctx.alloc_shared(seq_len * hd * 2).unwrap();
        let v_cache = ctx.alloc_shared(seq_len * hd * 2).unwrap();
        let idx_q_buf = ctx.alloc_shared(idx_nh * idx_hd * 4).unwrap();
        let idx_w_buf = ctx.alloc_shared(idx_nh * 4).unwrap();
        let idx_k_cache = ctx.alloc_shared(seq_len * idx_hd * 2).unwrap();
        let scores_buf = ctx.alloc_shared(seq_len * 4).unwrap();
        let topk_buf = ctx.alloc_shared(8 * 4).unwrap();
        let out_buf = ctx.alloc_shared(nh * hd * 4).unwrap();
        let args_buf = ctx.alloc_shared(256).unwrap();

        let q_cpu: Vec<f32> = (0..nh * hd).map(|i| ((i as f32 * 0.031).sin()) * 0.5).collect();
        let k_bf: Vec<u16> = (0..seq_len * hd)
            .map(|i| f32_to_bf16(((i as f32 * 0.017).cos()) * 0.5))
            .collect();
        let v_bf: Vec<u16> = (0..seq_len * hd)
            .map(|i| f32_to_bf16(((i as f32 * 0.029).sin()) * 0.8))
            .collect();
        let idx_q_cpu: Vec<f32> = (0..idx_nh * idx_hd)
            .map(|i| ((i as f32 * 0.043).sin()) * 0.7)
            .collect();
        let idx_w_cpu = [0.6f32, -0.3, 0.9, 0.4];
        let idx_k_bf: Vec<u16> = (0..seq_len * idx_hd)
            .map(|i| f32_to_bf16(((i as f32 * 0.051).cos()) * 0.7))
            .collect();
        let topk_cpu = [0i32, 3, 5, 7, 11, 13, 14, 15];

        buf_slice_mut::<f32>(&q_buf, q_cpu.len()).copy_from_slice(&q_cpu);
        buf_slice_mut::<u16>(&k_cache, k_bf.len()).copy_from_slice(&k_bf);
        buf_slice_mut::<u16>(&v_cache, v_bf.len()).copy_from_slice(&v_bf);
        buf_slice_mut::<f32>(&idx_q_buf, idx_q_cpu.len()).copy_from_slice(&idx_q_cpu);
        buf_slice_mut::<f32>(&idx_w_buf, idx_nh).copy_from_slice(&idx_w_cpu);
        buf_slice_mut::<u16>(&idx_k_cache, idx_k_bf.len()).copy_from_slice(&idx_k_bf);
        buf_slice_mut::<i32>(&topk_buf, topk_cpu.len()).copy_from_slice(&topk_cpu);

        let w_scale = 1.0f32 / ((idx_hd * idx_nh) as f32).sqrt();
        let ds_args = DsaScoreArgs {
            seq_len: seq_len as u32,
            n_heads: idx_nh as u32,
            weights_scale: w_scale,
            _pad: 0,
        };
        let attn_args = MqaAttnArgs {
            count: topk_cpu.len() as u32,
            use_topk: 1,
            scale: 1.0 / (hd as f32).sqrt(),
            _pad: 0,
        };
        unsafe {
            std::ptr::write(args_buf.contents().as_ptr() as *mut DsaScoreArgs, ds_args);
            std::ptr::write(
                (args_buf.contents().as_ptr() as *mut u8).add(64) as *mut MqaAttnArgs,
                attn_args,
            );
        }
        ctx.commit_residency();

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        ctx.bind_addr(idx_q_buf.gpuAddress(), 0);
        ctx.bind_addr(idx_w_buf.gpuAddress(), 1);
        ctx.bind_addr(idx_k_cache.gpuAddress(), 2);
        ctx.bind_addr(scores_buf.gpuAddress(), 3);
        ctx.bind_addr(args_buf.gpuAddress(), 4);
        enc.setComputePipelineState(&pipes.dsa_score_tokens);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(seq_len.div_ceil(4), 1, 1),
            mtl_size(128, 1, 1),
        );

        ctx.bind_addr(q_buf.gpuAddress(), 0);
        ctx.bind_addr(k_cache.gpuAddress(), 1);
        ctx.bind_addr(v_cache.gpuAddress(), 2);
        ctx.bind_addr(topk_buf.gpuAddress(), 3);
        ctx.bind_addr(out_buf.gpuAddress(), 4);
        ctx.bind_addr(args_buf.gpuAddress() + 64, 5);
        enc.setComputePipelineState(&pipes.mqa_attn_decode);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(nh, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        // CPU reference for DSA scores
        let gpu_scores = buf_slice::<f32>(&scores_buf, seq_len);
        for t in 0..seq_len {
            let mut tot = 0.0f32;
            for h in 0..idx_nh {
                let mut dot = 0.0f32;
                for d in 0..idx_hd {
                    dot += idx_q_cpu[h * idx_hd + d] * bf16_to_f32(idx_k_bf[t * idx_hd + d]);
                }
                tot += (idx_w_cpu[h] * w_scale) * dot.max(0.0);
            }
            assert!(
                (gpu_scores[t] - tot).abs() < 1e-4,
                "dsa_score mismatch at t={t}: {} vs {tot}",
                gpu_scores[t]
            );
        }

        // CPU reference for sparse MQA attention
        let gpu_out = buf_slice::<f32>(&out_buf, nh * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut max_err = 0.0f32;
        for h in 0..nh {
            let mut sc = Vec::with_capacity(topk_cpu.len());
            for &t in &topk_cpu {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_cpu[h * hd + d] * scale * bf16_to_f32(k_bf[t as usize * hd + d]);
                }
                sc.push(dot);
            }
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sc.iter().map(|&v| (v - mx).exp()).collect();
            let lsum: f32 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (i, &t) in topk_cpu.iter().enumerate() {
                    acc += (exps[i] / lsum) * bf16_to_f32(v_bf[t as usize * hd + d]);
                }
                max_err = max_err.max((gpu_out[h * hd + d] - acc).abs());
            }
        }
        assert!(max_err < 1e-4, "sparse_mqa max_err={max_err}");
    }
}
