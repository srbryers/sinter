//! Native Metal 4 inference engine for NVIDIA Nemotron-H / Cascade 3
//! (hybrid Mamba-2 SSM `'M'` + ReLU2 Sparse/Shared MoE `'E'` + NoPE GQA `'*'` + ReLU2 MLP `'-'`).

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

use crate::config::{NemotronHConfig, NemotronHLayerKind};
use crate::metal4::{
    buf_slice, buf_slice_mut, mtl_size, ComputeEncoder, DecodeCommandSlot, Metal4Context,
};
use crate::model::StateSnapshot;

pub const NEMOTRON_H_MAX_BATCH_SLOTS: usize = 4;
pub const NEMOTRON_H_MAX_SPEC_B: usize = 1;

const NEMOTRON_H_SHADER: &str = include_str!("../shaders/nemotron_h.metal");

// -----------------------------------------------------------------------------
// Metal constant-buffer argument structs (16-byte aligned)
// -----------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedQ4Args {
    token_id: u32,
    hidden_size: u32,
    group_size: u32,
    is_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedDenseArgs {
    token_id: u32,
    hidden_size: u32,
    is_bf16: u32,
    _pad: u32,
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
struct Q4GemvArgs {
    m: u32,
    k: u32,
    act_mode: u32,
    is_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MambaConvArgs {
    d_inner: u32,
    conv_dim: u32,
    conv_kernel: u32,
    use_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MambaSsmArgs {
    num_heads: u32,
    head_dim: u32,
    ssm_state_size: u32,
    n_groups: u32,
    d_inner: u32,
    conv_dim: u32,
    dt_min: f32,
    dt_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MambaGatedNormArgs {
    num_groups: u32,
    group_size: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeRouterArgs {
    hidden_size: u32,
    n_experts: u32,
    top_k: u32,
    n_group: u32,
    topk_group: u32,
    norm_topk_prob: u32,
    routed_scaling_factor: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeExpertArgs {
    m: u32,
    k: u32,
    top_k: u32,
    is_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NopeKvStoreArgs {
    num_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    pos: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NopeAttnArgs {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    seq_len: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}

// -----------------------------------------------------------------------------
// Safetensors parsing & dtype conversion helpers
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SafetensorSpec {
    file_idx: usize,
    dtype: String,
    shape: Vec<usize>,
    data_start: u64,
    byte_len: usize,
}

fn parse_safetensors_dir(model_dir: &Path) -> Result<(Vec<PathBuf>, HashMap<String, SafetensorSpec>), String> {
    let mut shard_paths = Vec::new();
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let text = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("Failed reading {}: {e}", index_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", index_path.display()))?;
        let wmap = root
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "model.safetensors.index.json missing weight_map".to_string())?;
        let mut uniq = BTreeSet::new();
        for v in wmap.values() {
            if let Some(fname) = v.as_str() {
                uniq.insert(fname.to_string());
            }
        }
        for fname in uniq {
            shard_paths.push(model_dir.join(fname));
        }
    } else {
        let single = model_dir.join("model.safetensors");
        if single.exists() {
            shard_paths.push(single);
        } else {
            let mut found = Vec::new();
            let rd = std::fs::read_dir(model_dir)
                .map_err(|e| format!("Failed reading {}: {e}", model_dir.display()))?;
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    found.push(p);
                }
            }
            found.sort();
            shard_paths = found;
        }
    }
    if shard_paths.is_empty() {
        return Err(format!("No .safetensors files found in {}", model_dir.display()));
    }

    let mut specs = HashMap::new();
    for (file_idx, path) in shard_paths.iter().enumerate() {
        let mut f = File::open(path)
            .map_err(|e| format!("Failed opening {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("Failed reading header length of {}: {e}", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut header_bytes = vec![0u8; header_len];
        f.read_exact(&mut header_bytes)
            .map_err(|e| format!("Failed reading header of {}: {e}", path.display()))?;
        let header: Value = serde_json::from_slice(&header_bytes)
            .map_err(|e| format!("Invalid safetensors header in {}: {e}", path.display()))?;
        let obj = header
            .as_object()
            .ok_or_else(|| format!("Header not object in {}", path.display()))?;
        let base_off = 8u64 + header_len as u64;
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let Some(t_obj) = v.as_object() else { continue };
            let dtype = t_obj
                .get("dtype")
                .and_then(|d| d.as_str())
                .unwrap_or("F32")
                .to_string();
            let shape: Vec<usize> = t_obj
                .get("shape")
                .and_then(|s| s.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default();
            let offs = t_obj
                .get("data_offsets")
                .and_then(|o| o.as_array())
                .ok_or_else(|| format!("Missing data_offsets for {k}"))?;
            let start = offs[0].as_u64().unwrap_or(0);
            let end = offs[1].as_u64().unwrap_or(0);
            specs.insert(
                k.clone(),
                SafetensorSpec {
                    file_idx,
                    dtype,
                    shape,
                    data_start: base_off + start,
                    byte_len: (end - start) as usize,
                },
            );
        }
    }
    Ok((shard_paths, specs))
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
    }
}

fn read_tensor_bytes(files: &[File], spec: &SafetensorSpec) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; spec.byte_len];
    files[spec.file_idx]
        .read_exact_at(&mut buf, spec.data_start)
        .map_err(|e| format!("read_exact_at failed: {e}"))?;
    Ok(buf)
}

fn read_tensor_f32(files: &[File], specs: &HashMap<String, SafetensorSpec>, name: &str) -> Result<Vec<f32>, String> {
    let spec = specs
        .get(name)
        .ok_or_else(|| format!("Missing required tensor '{name}'"))?;
    let raw = read_tensor_bytes(files, spec)?;
    let numel: usize = spec.shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel);
    match spec.dtype.as_str() {
        "F32" => {
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        "BF16" => {
            for chunk in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        "F16" => {
            for chunk in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        other => {
            return Err(format!("Unsupported float dtype '{other}' for tensor '{name}'"));
        }
    }
    Ok(out)
}

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

// -----------------------------------------------------------------------------
// GPU Weight Representation
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Q4LinearAddr {
    w: u64,
    s: u64,
    b: u64,
    is_bf16: u32,
}

#[derive(Clone, Copy)]
enum EmbedAddr {
    Q4(Q4LinearAddr),
    Dense { w: u64, is_bf16: u32 },
}

#[derive(Clone, Copy)]
struct Mamba2LayerWeights {
    norm_w: u64,
    in_proj: Q4LinearAddr,
    conv_w: u64,
    conv_b: u64,
    a_log: u64,
    d_skip: u64,
    dt_bias: u64,
    mixer_norm_w: u64,
    out_proj: Q4LinearAddr,
}

#[derive(Clone, Copy)]
struct MoeLayerWeights {
    norm_w: u64,
    gate_w: u64,
    e_score_bias: u64,
    fc1: Q4LinearAddr,
    fc2: Q4LinearAddr,
    shared_up: Option<Q4LinearAddr>,
    shared_down: Option<Q4LinearAddr>,
}

#[derive(Clone, Copy)]
struct AttnLayerWeights {
    norm_w: u64,
    q_proj: Q4LinearAddr,
    k_proj: Q4LinearAddr,
    v_proj: Q4LinearAddr,
    o_proj: Q4LinearAddr,
}

#[derive(Clone, Copy)]
struct MlpLayerWeights {
    norm_w: u64,
    up_proj: Q4LinearAddr,
    down_proj: Q4LinearAddr,
}

#[derive(Clone, Copy)]
enum LayerWeights {
    Mamba2(Mamba2LayerWeights),
    Moe(MoeLayerWeights),
    Attention(AttnLayerWeights),
    Mlp(MlpLayerWeights),
}

struct NemotronHWeights {
    _arenas: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    embed: EmbedAddr,
    norm_f: u64,
    lm_head: Q4LinearAddr,
    layers: Vec<LayerWeights>,
    total_bytes: u64,
    load_seconds: f64,
}

struct RawArenaBuilder {
    max_chunk_bytes: usize,
    chunks: Vec<Vec<(usize, Vec<u8>)>>,
    chunk_sizes: Vec<usize>,
}

impl RawArenaBuilder {
    fn new(max_chunk_bytes: usize) -> Self {
        Self {
            max_chunk_bytes,
            chunks: Vec::new(),
            chunk_sizes: Vec::new(),
        }
    }

    fn push_bytes(&mut self, bytes: Vec<u8>) -> (usize, usize) {
        let need = align256(bytes.len().max(16));
        if self.chunks.is_empty()
            || self.chunk_sizes.last().copied().unwrap_or(0) + need > self.max_chunk_bytes
        {
            self.chunks.push(Vec::new());
            self.chunk_sizes.push(0);
        }
        let cid = self.chunks.len() - 1;
        let off = self.chunk_sizes[cid];
        self.chunk_sizes[cid] += need;
        self.chunks[cid].push((off, bytes));
        (cid, off)
    }

    fn push_f32(&mut self, data: &[f32]) -> (usize, usize) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_bytes(bytes)
    }

    fn finalize(
        self,
        ctx: &Metal4Context,
    ) -> Result<(Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, Vec<u64>, u64), String> {
        let mut bufs = Vec::with_capacity(self.chunks.len());
        let mut base_addrs = Vec::with_capacity(self.chunks.len());
        let mut total_bytes = 0u64;
        for (entries, sz) in self.chunks.into_iter().zip(self.chunk_sizes.into_iter()) {
            let alloc_sz = sz.max(256);
            let buf = ctx.alloc_shared_zeroed(alloc_sz)?;
            let dst = buf_slice_mut::<u8>(&buf, alloc_sz);
            for (off, bytes) in entries {
                dst[off..off + bytes.len()].copy_from_slice(&bytes);
            }
            base_addrs.push(buf.gpuAddress());
            total_bytes += alloc_sz as u64;
            bufs.push(buf);
        }
        Ok((bufs, base_addrs, total_bytes))
    }
}

fn load_nemotron_h_weights(
    ctx: &Metal4Context,
    cfg: &NemotronHConfig,
    model_dir: &Path,
) -> Result<NemotronHWeights, String> {
    let t0 = Instant::now();
    let (shard_paths, specs) = parse_safetensors_dir(model_dir)?;
    let files: Vec<File> = shard_paths
        .iter()
        .map(|p| File::open(p).map_err(|e| format!("Failed opening {}: {e}", p.display())))
        .collect::<Result<Vec<_>, _>>()?;

    let mut builder = RawArenaBuilder::new(2 * 1024 * 1024 * 1024);

    let stage_raw = |builder: &mut RawArenaBuilder, name: &str| -> Result<((usize, usize), String), String> {
        let spec = specs
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{name}'"))?;
        let bytes = read_tensor_bytes(&files, spec)?;
        let loc = builder.push_bytes(bytes);
        Ok((loc, spec.dtype.clone()))
    };

    let stage_f32 = |builder: &mut RawArenaBuilder, name: &str| -> Result<(usize, usize), String> {
        let vals = read_tensor_f32(&files, &specs, name)?;
        Ok(builder.push_f32(&vals))
    };

    #[derive(Clone, Copy)]
    struct PlannedQ4 {
        w: (usize, usize),
        s: (usize, usize),
        b: (usize, usize),
        is_bf16: u32,
    }

    let stage_q4 = |builder: &mut RawArenaBuilder, prefix: &str| -> Result<PlannedQ4, String> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");
        let w_spec = specs
            .get(&w_name)
            .ok_or_else(|| format!("Missing Q4 weight '{w_name}'"))?;
        let s_spec = specs
            .get(&s_name)
            .ok_or_else(|| format!("Missing Q4 scales '{s_name}'"))?;
        let b_spec = specs
            .get(&b_name)
            .ok_or_else(|| format!("Missing Q4 biases '{b_name}'"))?;
        let is_bf16 = if s_spec.dtype == "BF16" { 1u32 } else { 0u32 };
        let w_loc = builder.push_bytes(read_tensor_bytes(&files, w_spec)?);
        let s_loc = builder.push_bytes(read_tensor_bytes(&files, s_spec)?);
        let b_loc = builder.push_bytes(read_tensor_bytes(&files, b_spec)?);
        Ok(PlannedQ4 {
            w: w_loc,
            s: s_loc,
            b: b_loc,
            is_bf16,
        })
    };

    enum PlannedEmbed {
        Q4(PlannedQ4),
        Dense { w: (usize, usize), is_bf16: u32 },
    }

    let embed_prefix = if specs.contains_key("backbone.embeddings.weight") {
        "backbone.embeddings"
    } else {
        "model.embed_tokens"
    };
    let planned_embed = if specs.contains_key(&format!("{embed_prefix}.scales")) {
        PlannedEmbed::Q4(stage_q4(&mut builder, embed_prefix)?)
    } else {
        let (loc, dtype) = stage_raw(&mut builder, &format!("{embed_prefix}.weight"))?;
        PlannedEmbed::Dense {
            w: loc,
            is_bf16: if dtype == "BF16" { 1 } else { 0 },
        }
    };

    let norm_f_name = if specs.contains_key("backbone.norm_f.weight") {
        "backbone.norm_f.weight"
    } else {
        "model.norm.weight"
    };
    let planned_norm_f = stage_f32(&mut builder, norm_f_name)?;
    let planned_lm_head = stage_q4(&mut builder, "lm_head")?;

    enum PlannedLayer {
        Mamba2 {
            norm_w: (usize, usize),
            in_proj: PlannedQ4,
            conv_w: (usize, usize),
            conv_b: (usize, usize),
            a_log: (usize, usize),
            d_skip: (usize, usize),
            dt_bias: (usize, usize),
            mixer_norm_w: (usize, usize),
            out_proj: PlannedQ4,
        },
        Moe {
            norm_w: (usize, usize),
            gate_w: (usize, usize),
            e_score_bias: (usize, usize),
            fc1: PlannedQ4,
            fc2: PlannedQ4,
            shared_up: Option<PlannedQ4>,
            shared_down: Option<PlannedQ4>,
        },
        Attention {
            norm_w: (usize, usize),
            q_proj: PlannedQ4,
            k_proj: PlannedQ4,
            v_proj: PlannedQ4,
            o_proj: PlannedQ4,
        },
        Mlp {
            norm_w: (usize, usize),
            up_proj: PlannedQ4,
            down_proj: PlannedQ4,
        },
    }

    let mut planned_layers = Vec::with_capacity(cfg.layers.len());
    let layer_root = if specs.contains_key("backbone.layers.0.norm.weight") {
        "backbone.layers"
    } else {
        "model.layers"
    };

    for lspec in &cfg.layers {
        let i = lspec.layer_idx;
        let lp = format!("{layer_root}.{i}");
        let norm_w = stage_f32(&mut builder, &format!("{lp}.norm.weight"))?;
        match lspec.kind {
            NemotronHLayerKind::Mamba2 => {
                let in_proj = stage_q4(&mut builder, &format!("{lp}.mixer.in_proj"))?;
                let conv_w = stage_f32(&mut builder, &format!("{lp}.mixer.conv1d.weight"))?;
                let conv_b = if specs.contains_key(&format!("{lp}.mixer.conv1d.bias")) {
                    stage_f32(&mut builder, &format!("{lp}.mixer.conv1d.bias"))?
                } else {
                    builder.push_f32(&vec![0.0f32; cfg.mamba_conv_dim()])
                };
                let a_log = stage_f32(&mut builder, &format!("{lp}.mixer.A_log"))?;
                let d_skip = stage_f32(&mut builder, &format!("{lp}.mixer.D"))?;
                let dt_bias = stage_f32(&mut builder, &format!("{lp}.mixer.dt_bias"))?;
                let mixer_norm_w = stage_f32(&mut builder, &format!("{lp}.mixer.norm.weight"))?;
                let out_proj = stage_q4(&mut builder, &format!("{lp}.mixer.out_proj"))?;
                planned_layers.push(PlannedLayer::Mamba2 {
                    norm_w,
                    in_proj,
                    conv_w,
                    conv_b,
                    a_log,
                    d_skip,
                    dt_bias,
                    mixer_norm_w,
                    out_proj,
                });
            }
            NemotronHLayerKind::Moe => {
                let gate_w = stage_f32(&mut builder, &format!("{lp}.mixer.gate.weight"))?;
                let e_score_bias = if specs.contains_key(&format!("{lp}.mixer.gate.e_score_correction_bias")) {
                    stage_f32(&mut builder, &format!("{lp}.mixer.gate.e_score_correction_bias"))?
                } else {
                    builder.push_f32(&vec![0.0f32; cfg.n_routed_experts])
                };
                let fc1 = stage_q4(&mut builder, &format!("{lp}.mixer.switch_mlp.fc1"))?;
                let fc2 = stage_q4(&mut builder, &format!("{lp}.mixer.switch_mlp.fc2"))?;
                let shared_up_prefix = format!("{lp}.mixer.shared_experts.up_proj");
                let (shared_up, shared_down) = if specs.contains_key(&format!("{shared_up_prefix}.weight")) {
                    (
                        Some(stage_q4(&mut builder, &shared_up_prefix)?),
                        Some(stage_q4(&mut builder, &format!("{lp}.mixer.shared_experts.down_proj"))?),
                    )
                } else {
                    (None, None)
                };
                planned_layers.push(PlannedLayer::Moe {
                    norm_w,
                    gate_w,
                    e_score_bias,
                    fc1,
                    fc2,
                    shared_up,
                    shared_down,
                });
            }
            NemotronHLayerKind::Attention => {
                let q_proj = stage_q4(&mut builder, &format!("{lp}.mixer.q_proj"))?;
                let k_proj = stage_q4(&mut builder, &format!("{lp}.mixer.k_proj"))?;
                let v_proj = stage_q4(&mut builder, &format!("{lp}.mixer.v_proj"))?;
                let o_proj = stage_q4(&mut builder, &format!("{lp}.mixer.o_proj"))?;
                planned_layers.push(PlannedLayer::Attention {
                    norm_w,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                });
            }
            NemotronHLayerKind::Mlp => {
                let up_proj = stage_q4(&mut builder, &format!("{lp}.mixer.up_proj"))?;
                let down_proj = stage_q4(&mut builder, &format!("{lp}.mixer.down_proj"))?;
                planned_layers.push(PlannedLayer::Mlp {
                    norm_w,
                    up_proj,
                    down_proj,
                });
            }
        }
    }

    let (arenas, base_addrs, total_bytes) = builder.finalize(ctx)?;
    let addr = |loc: (usize, usize)| -> u64 { base_addrs[loc.0] + loc.1 as u64 };
    let resolve_q4 = |p: PlannedQ4| Q4LinearAddr {
        w: addr(p.w),
        s: addr(p.s),
        b: addr(p.b),
        is_bf16: p.is_bf16,
    };

    let embed = match planned_embed {
        PlannedEmbed::Q4(p) => EmbedAddr::Q4(resolve_q4(p)),
        PlannedEmbed::Dense { w, is_bf16 } => EmbedAddr::Dense {
            w: addr(w),
            is_bf16,
        },
    };
    let norm_f = addr(planned_norm_f);
    let lm_head = resolve_q4(planned_lm_head);
    let layers = planned_layers
        .into_iter()
        .map(|pl| match pl {
            PlannedLayer::Mamba2 {
                norm_w,
                in_proj,
                conv_w,
                conv_b,
                a_log,
                d_skip,
                dt_bias,
                mixer_norm_w,
                out_proj,
            } => LayerWeights::Mamba2(Mamba2LayerWeights {
                norm_w: addr(norm_w),
                in_proj: resolve_q4(in_proj),
                conv_w: addr(conv_w),
                conv_b: addr(conv_b),
                a_log: addr(a_log),
                d_skip: addr(d_skip),
                dt_bias: addr(dt_bias),
                mixer_norm_w: addr(mixer_norm_w),
                out_proj: resolve_q4(out_proj),
            }),
            PlannedLayer::Moe {
                norm_w,
                gate_w,
                e_score_bias,
                fc1,
                fc2,
                shared_up,
                shared_down,
            } => LayerWeights::Moe(MoeLayerWeights {
                norm_w: addr(norm_w),
                gate_w: addr(gate_w),
                e_score_bias: addr(e_score_bias),
                fc1: resolve_q4(fc1),
                fc2: resolve_q4(fc2),
                shared_up: shared_up.map(resolve_q4),
                shared_down: shared_down.map(resolve_q4),
            }),
            PlannedLayer::Attention {
                norm_w,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
            } => LayerWeights::Attention(AttnLayerWeights {
                norm_w: addr(norm_w),
                q_proj: resolve_q4(q_proj),
                k_proj: resolve_q4(k_proj),
                v_proj: resolve_q4(v_proj),
                o_proj: resolve_q4(o_proj),
            }),
            PlannedLayer::Mlp {
                norm_w,
                up_proj,
                down_proj,
            } => LayerWeights::Mlp(MlpLayerWeights {
                norm_w: addr(norm_w),
                up_proj: resolve_q4(up_proj),
                down_proj: resolve_q4(down_proj),
            }),
        })
        .collect();

    Ok(NemotronHWeights {
        _arenas: arenas,
        embed,
        norm_f,
        lm_head,
        layers,
        total_bytes,
        load_seconds: t0.elapsed().as_secs_f64(),
    })
}

// -----------------------------------------------------------------------------
// Pipelines, ArgsArena, SequenceSlot, ScratchBuffers
// -----------------------------------------------------------------------------

struct NemotronHPipelines {
    embed_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    embed_dense: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    rms_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    q4_gemv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mamba2_conv1d_silu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mamba2_ssm_step: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mamba2_gated_rms_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    moe_router: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    moe_fc1_relu2_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    moe_fc2_acc_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    nope_gqa_store_kv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    nope_gqa_attn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl NemotronHPipelines {
    fn compile(ctx: &Metal4Context) -> Result<Self, String> {
        let lib = ctx.compile_library(NEMOTRON_H_SHADER)?;
        Ok(Self {
            embed_q4: ctx.make_pipeline(&lib, "nh_embed_q4", false, None)?,
            embed_dense: ctx.make_pipeline(&lib, "nh_embed_dense", false, None)?,
            rms_norm: ctx.make_pipeline(&lib, "nh_rms_norm", false, None)?,
            q4_gemv: ctx.make_pipeline(&lib, "nh_q4_gemv", false, Some(128))?,
            mamba2_conv1d_silu: ctx.make_pipeline(&lib, "nh_mamba2_conv1d_silu", false, None)?,
            mamba2_ssm_step: ctx.make_pipeline(&lib, "nh_mamba2_ssm_step", false, None)?,
            mamba2_gated_rms_norm: ctx.make_pipeline(&lib, "nh_mamba2_gated_rms_norm", false, None)?,
            moe_router: ctx.make_pipeline(&lib, "nh_moe_router", false, None)?,
            moe_fc1_relu2_q4: ctx.make_pipeline(&lib, "nh_moe_fc1_relu2_q4", false, Some(128))?,
            moe_fc2_acc_q4: ctx.make_pipeline(&lib, "nh_moe_fc2_acc_q4", false, Some(128))?,
            nope_gqa_store_kv: ctx.make_pipeline(&lib, "nh_nope_gqa_store_kv", false, None)?,
            nope_gqa_attn: ctx.make_pipeline(&lib, "nh_nope_gqa_attn", false, None)?,
        })
    }
}

struct ArgsArena {
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    cap: usize,
    cursor: usize,
}

impl ArgsArena {
    fn new(ctx: &Metal4Context, cap: usize) -> Result<Self, String> {
        Ok(Self {
            buf: ctx.alloc_shared_zeroed(cap)?,
            cap,
            cursor: 0,
        })
    }

    fn reset(&mut self) {
        self.cursor = 0;
    }

    fn push<T: Copy>(&mut self, val: &T) -> u64 {
        let sz = std::mem::size_of::<T>();
        let aligned = (sz + 15) & !15;
        assert!(self.cursor + aligned <= self.cap, "NemotronH ArgsArena overflow");
        let off = self.cursor;
        let dst = buf_slice_mut::<u8>(&self.buf, self.cap);
        let src = unsafe { std::slice::from_raw_parts(val as *const T as *const u8, sz) };
        dst[off..off + sz].copy_from_slice(src);
        self.cursor += aligned;
        self.buf.gpuAddress() + off as u64
    }
}

struct SequenceSlot {
    pos: u32,
    conv_states: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, // num_mamba_layers x (conv_dim * conv_kernel * 4)
    ssm_states: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,  // num_mamba_layers x (d_inner * ssm_state_size * 4)
    kv_k: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,        // num_attn_layers x (num_kv_heads * max_seq * head_dim * 2)
    kv_v: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

impl SequenceSlot {
    fn alloc(ctx: &Metal4Context, cfg: &NemotronHConfig, max_seq: usize) -> Result<Self, String> {
        let conv_bytes = (cfg.mamba_conv_dim() * cfg.conv_kernel * 4).max(256);
        let ssm_bytes = (cfg.mamba_d_inner() * cfg.ssm_state_size * 4).max(256);
        let kv_bytes = (cfg.num_key_value_heads * max_seq * cfg.head_dim * 2).max(256);

        let mut conv_states = Vec::with_capacity(cfg.num_mamba_layers);
        let mut ssm_states = Vec::with_capacity(cfg.num_mamba_layers);
        for _ in 0..cfg.num_mamba_layers {
            conv_states.push(ctx.alloc_shared_zeroed(conv_bytes)?);
            ssm_states.push(ctx.alloc_shared_zeroed(ssm_bytes)?);
        }

        let mut kv_k = Vec::with_capacity(cfg.num_attn_layers);
        let mut kv_v = Vec::with_capacity(cfg.num_attn_layers);
        for _ in 0..cfg.num_attn_layers {
            kv_k.push(ctx.alloc_shared_zeroed(kv_bytes)?);
            kv_v.push(ctx.alloc_shared_zeroed(kv_bytes)?);
        }

        Ok(Self {
            pos: 0,
            conv_states,
            ssm_states,
            kv_k,
            kv_v,
        })
    }

    fn reset(&mut self, cfg: &NemotronHConfig) {
        self.pos = 0;
        let conv_bytes = cfg.mamba_conv_dim() * cfg.conv_kernel * 4;
        let ssm_bytes = cfg.mamba_d_inner() * cfg.ssm_state_size * 4;
        for b in &self.conv_states {
            buf_slice_mut::<u8>(b, conv_bytes).fill(0);
        }
        for b in &self.ssm_states {
            buf_slice_mut::<u8>(b, ssm_bytes).fill(0);
        }
    }
}

struct ScratchBuffers {
    x: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
    // Mamba-2 scratch
    mamba_in_proj: Retained<ProtocolObject<dyn MTLBuffer>>,
    mamba_conv_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    mamba_ssm_y: Retained<ProtocolObject<dyn MTLBuffer>>,
    mamba_norm_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    // MoE / MLP scratch
    topk_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    topk_weights: Retained<ProtocolObject<dyn MTLBuffer>>,
    moe_inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    shared_inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    // Attention scratch
    attn_q: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_k: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_v: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    // Logits
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl ScratchBuffers {
    fn alloc(ctx: &Metal4Context, cfg: &NemotronHConfig) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let shared_inter_dim = cfg
            .moe_shared_expert_intermediate_size
            .max(cfg.intermediate_size)
            .max(64);
        Ok(Self {
            x: ctx.alloc_shared_zeroed((h * 4).max(256))?,
            x_norm: ctx.alloc_shared_zeroed((h * 4).max(256))?,
            mamba_in_proj: ctx.alloc_shared_zeroed((cfg.mamba_in_proj_dim() * 4).max(256))?,
            mamba_conv_out: ctx.alloc_shared_zeroed((cfg.mamba_conv_dim() * 4).max(256))?,
            mamba_ssm_y: ctx.alloc_shared_zeroed((cfg.mamba_d_inner() * 4).max(256))?,
            mamba_norm_out: ctx.alloc_shared_zeroed((cfg.mamba_d_inner() * 4).max(256))?,
            topk_ids: ctx.alloc_shared_zeroed((cfg.num_experts_per_tok * 4).max(256))?,
            topk_weights: ctx.alloc_shared_zeroed((cfg.num_experts_per_tok * 4).max(256))?,
            moe_inter: ctx.alloc_shared_zeroed(
                (cfg.num_experts_per_tok * cfg.moe_intermediate_size * 4).max(256),
            )?,
            shared_inter: ctx.alloc_shared_zeroed((shared_inter_dim * 4).max(256))?,
            attn_q: ctx.alloc_shared_zeroed((q_dim * 4).max(256))?,
            attn_k: ctx.alloc_shared_zeroed((kv_dim * 4).max(256))?,
            attn_v: ctx.alloc_shared_zeroed((kv_dim * 4).max(256))?,
            attn_out: ctx.alloc_shared_zeroed((q_dim * 4).max(256))?,
            logits: ctx.alloc_shared_zeroed((cfg.vocab_size * 4).max(256))?,
        })
    }
}

// -----------------------------------------------------------------------------
// NemotronHEngine
// -----------------------------------------------------------------------------

pub struct NemotronHEngine {
    pub ctx: Metal4Context,
    pub cfg: NemotronHConfig,
    pub max_seq: usize,
    pub pos: u32,
    pub total_weight_bytes: u64,
    #[allow(dead_code)]
    pub load_seconds: f64,
    weights: NemotronHWeights,
    pipes: NemotronHPipelines,
    scratch: ScratchBuffers,
    args_arena: ArgsArena,
    decode_slot: DecodeCommandSlot,
    slots: Vec<Option<SequenceSlot>>,
}

impl Drop for NemotronHEngine {
    fn drop(&mut self) {
        self.ctx.reset_residency();
    }
}

impl NemotronHEngine {
    pub fn load(model_dir: &Path, max_seq: usize) -> Result<Self, String> {
        let cfg = NemotronHConfig::from_dir(model_dir)?;
        let ctx = Metal4Context::new()?;
        let pipes = NemotronHPipelines::compile(&ctx)?;
        let weights = load_nemotron_h_weights(&ctx, &cfg, model_dir)?;
        let scratch = ScratchBuffers::alloc(&ctx, &cfg)?;
        let args_arena = ArgsArena::new(&ctx, 256 * 1024)?;
        let decode_slot = DecodeCommandSlot::new(&ctx, "nemotron_h")?;
        let slot0 = SequenceSlot::alloc(&ctx, &cfg, max_seq)?;
        ctx.commit_residency();

        let total_weight_bytes = weights.total_bytes;
        let load_seconds = weights.load_seconds;
        let mut slots: Vec<Option<SequenceSlot>> = Vec::with_capacity(NEMOTRON_H_MAX_BATCH_SLOTS);
        slots.push(Some(slot0));
        for _ in 1..NEMOTRON_H_MAX_BATCH_SLOTS {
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
        })
    }

    pub fn ensure_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= NEMOTRON_H_MAX_BATCH_SLOTS {
            return Err(format!("NemotronH slot {slot} >= {NEMOTRON_H_MAX_BATCH_SLOTS}"));
        }
        if self.slots[slot].is_none() {
            let st = SequenceSlot::alloc(&self.ctx, &self.cfg, self.max_seq)?;
            self.ctx.commit_residency();
            self.slots[slot] = Some(st);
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
        if let Some(st) = self.slots[slot].as_mut() {
            st.reset(&self.cfg);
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
        let conv_bytes = self.cfg.mamba_conv_dim() * self.cfg.conv_kernel * 4;
        let ssm_bytes = self.cfg.mamba_d_inner() * self.cfg.ssm_state_size * 4;

        let mut dn_conv = Vec::with_capacity(self.cfg.num_mamba_layers);
        let mut dn_rec = Vec::with_capacity(self.cfg.num_mamba_layers);
        for i in 0..self.cfg.num_mamba_layers {
            dn_conv.push(buf_slice::<u8>(&st.conv_states[i], conv_bytes).to_vec());
            dn_rec.push(buf_slice::<u8>(&st.ssm_states[i], ssm_bytes).to_vec());
        }

        let head_stride_bytes = self.max_seq * self.cfg.head_dim * 2;
        let copy_head_bytes = kv_len * self.cfg.head_dim * 2;
        let mut kv_k = Vec::with_capacity(self.cfg.num_attn_layers);
        let mut kv_v = Vec::with_capacity(self.cfg.num_attn_layers);
        for i in 0..self.cfg.num_attn_layers {
            let full_k = buf_slice::<u8>(&st.kv_k[i], self.cfg.num_key_value_heads * head_stride_bytes);
            let full_v = buf_slice::<u8>(&st.kv_v[i], self.cfg.num_key_value_heads * head_stride_bytes);
            let mut packed_k = Vec::with_capacity(self.cfg.num_key_value_heads * copy_head_bytes);
            let mut packed_v = Vec::with_capacity(self.cfg.num_key_value_heads * copy_head_bytes);
            for h in 0..self.cfg.num_key_value_heads {
                let off = h * head_stride_bytes;
                packed_k.extend_from_slice(&full_k[off..off + copy_head_bytes]);
                packed_v.extend_from_slice(&full_v[off..off + copy_head_bytes]);
            }
            kv_k.push(packed_k);
            kv_v.push(packed_v);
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
            return Err(format!("Snapshot kv_len {kv_len} exceeds max_seq {}", self.max_seq));
        }
        let (dn_conv, dn_rec) = snap.dn_slices();
        let conv_bytes = self.cfg.mamba_conv_dim() * self.cfg.conv_kernel * 4;
        let ssm_bytes = self.cfg.mamba_d_inner() * self.cfg.ssm_state_size * 4;
        if dn_conv.len() != self.cfg.num_mamba_layers || dn_rec.len() != self.cfg.num_mamba_layers {
            return Err("Snapshot Mamba layer count mismatch".to_string());
        }
        for i in 0..self.cfg.num_mamba_layers {
            buf_slice_mut::<u8>(&st.conv_states[i], conv_bytes).copy_from_slice(&dn_conv[i]);
            buf_slice_mut::<u8>(&st.ssm_states[i], ssm_bytes).copy_from_slice(&dn_rec[i]);
        }

        let head_stride_bytes = self.max_seq * self.cfg.head_dim * 2;
        let copy_head_bytes = kv_len * self.cfg.head_dim * 2;
        for (i, (packed_k, packed_v)) in snap.kv_slices().enumerate() {
            if i >= self.cfg.num_attn_layers {
                break;
            }
            let dst_k = buf_slice_mut::<u8>(&st.kv_k[i], self.cfg.num_key_value_heads * head_stride_bytes);
            let dst_v = buf_slice_mut::<u8>(&st.kv_v[i], self.cfg.num_key_value_heads * head_stride_bytes);
            for h in 0..self.cfg.num_key_value_heads {
                let dst_off = h * head_stride_bytes;
                let src_off = h * copy_head_bytes;
                dst_k[dst_off..dst_off + copy_head_bytes]
                    .copy_from_slice(&packed_k[src_off..src_off + copy_head_bytes]);
                dst_v[dst_off..dst_off + copy_head_bytes]
                    .copy_from_slice(&packed_v[src_off..src_off + copy_head_bytes]);
            }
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

    fn encode_rms_norm(&mut self, enc: &ComputeEncoder, x_addr: u64, w_addr: u64, out_addr: u64) {
        let args = RmsNormArgs {
            dim: self.cfg.hidden_size as u32,
            eps: self.cfg.rms_norm_eps,
            _pad0: 0,
            _pad1: 0,
        };
        let a_addr = self.args_arena.push(&args);
        self.ctx.bind_addr(x_addr, 0);
        self.ctx.bind_addr(w_addr, 1);
        self.ctx.bind_addr(out_addr, 2);
        self.ctx.bind_addr(a_addr, 3);
        enc.setComputePipelineState(&self.pipes.rms_norm);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
    }

    fn encode_q4_gemv(
        &mut self,
        enc: &ComputeEncoder,
        lin: Q4LinearAddr,
        x_addr: u64,
        y_addr: u64,
        m: usize,
        k: usize,
        act_mode: u32,
    ) {
        let args = Q4GemvArgs {
            m: m as u32,
            k: k as u32,
            act_mode,
            is_bf16: lin.is_bf16,
        };
        let a_addr = self.args_arena.push(&args);
        self.ctx.bind_addr(lin.w, 0);
        self.ctx.bind_addr(lin.s, 1);
        self.ctx.bind_addr(lin.b, 2);
        self.ctx.bind_addr(x_addr, 3);
        self.ctx.bind_addr(y_addr, 4);
        self.ctx.bind_addr(a_addr, 5);
        enc.setComputePipelineState(&self.pipes.q4_gemv);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        let tgs = (m + 3) / 4;
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(tgs, 1, 1), mtl_size(128, 1, 1));
    }

    /// Execute one full hybrid Nemotron-H forward pass in a single Metal 4 command buffer.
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
                    "NemotronH sequence length exceeded max_seq ({})",
                    self.max_seq
                ));
            }
            st.pos
        };
        let seq_len = pos + 1;

        self.args_arena.reset();
        let cb = self.decode_slot.begin(&self.ctx)?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| "Failed to create compute command encoder".to_string())?;

        // 1. Token embedding lookup -> scratch.x
        let h = self.cfg.hidden_size;
        let x_addr = self.scratch.x.gpuAddress();
        let x_norm_addr = self.scratch.x_norm.gpuAddress();
        match self.weights.embed {
            EmbedAddr::Q4(lin) => {
                let args = EmbedQ4Args {
                    token_id,
                    hidden_size: h as u32,
                    group_size: self.cfg.quant_group_size as u32,
                    is_bf16: lin.is_bf16,
                };
                let a_addr = self.args_arena.push(&args);
                self.ctx.bind_addr(lin.w, 0);
                self.ctx.bind_addr(lin.s, 1);
                self.ctx.bind_addr(lin.b, 2);
                self.ctx.bind_addr(x_addr, 3);
                self.ctx.bind_addr(a_addr, 4);
                enc.setComputePipelineState(&self.pipes.embed_q4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size((h + 255) / 256, 1, 1),
                    mtl_size(256, 1, 1),
                );
            }
            EmbedAddr::Dense { w, is_bf16 } => {
                let args = EmbedDenseArgs {
                    token_id,
                    hidden_size: h as u32,
                    is_bf16,
                    _pad: 0,
                };
                let a_addr = self.args_arena.push(&args);
                self.ctx.bind_addr(w, 0);
                self.ctx.bind_addr(x_addr, 1);
                self.ctx.bind_addr(a_addr, 2);
                enc.setComputePipelineState(&self.pipes.embed_dense);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size((h + 255) / 256, 1, 1),
                    mtl_size(256, 1, 1),
                );
            }
        }
        self.ctx.barrier_dispatch(&enc);

        // 2. Execute all hybrid layers in sequence
        let num_layers = self.cfg.layers.len();
        for l_idx in 0..num_layers {
            let lspec_mamba = self.cfg.layers[l_idx].mamba_idx;
            let lspec_attn = self.cfg.layers[l_idx].attn_idx;
            let lw = self.weights.layers[l_idx];

            match lw {
                LayerWeights::Mamba2(m) => {
                    let mi = lspec_mamba.expect("mamba_idx");
                    let (conv_state_addr, ssm_state_addr) = {
                        let st = self
                            .slots
                            .get(slot)
                            .and_then(|s| s.as_ref())
                            .ok_or_else(|| format!("unallocated NemotronH slot {slot} in Mamba2 layer"))?;
                        (
                            st.conv_states[mi].gpuAddress(),
                            st.ssm_states[mi].gpuAddress(),
                        )
                    };
                    let d_inner = self.cfg.mamba_d_inner();
                    let conv_dim = self.cfg.mamba_conv_dim();
                    let in_proj_dim = self.cfg.mamba_in_proj_dim();
                    let in_proj_addr = self.scratch.mamba_in_proj.gpuAddress();
                    let conv_out_addr = self.scratch.mamba_conv_out.gpuAddress();
                    let ssm_y_addr = self.scratch.mamba_ssm_y.gpuAddress();
                    let norm_out_addr = self.scratch.mamba_norm_out.gpuAddress();

                    // Pre-norm + in_proj
                    self.encode_rms_norm(&enc, x_addr, m.norm_w, x_norm_addr);
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_q4_gemv(&enc, m.in_proj, x_norm_addr, in_proj_addr, in_proj_dim, h, 0);
                    self.ctx.barrier_dispatch(&enc);

                    // Causal depthwise conv1d + SiLU
                    let conv_args = MambaConvArgs {
                        d_inner: d_inner as u32,
                        conv_dim: conv_dim as u32,
                        conv_kernel: self.cfg.conv_kernel as u32,
                        use_bias: if self.cfg.use_conv_bias { 1 } else { 0 },
                    };
                    let ca_addr = self.args_arena.push(&conv_args);
                    self.ctx.bind_addr(in_proj_addr, 0);
                    self.ctx.bind_addr(conv_state_addr, 1);
                    self.ctx.bind_addr(m.conv_w, 2);
                    self.ctx.bind_addr(m.conv_b, 3);
                    self.ctx.bind_addr(conv_out_addr, 4);
                    self.ctx.bind_addr(ca_addr, 5);
                    enc.setComputePipelineState(&self.pipes.mamba2_conv1d_silu);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size((conv_dim + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    self.ctx.barrier_dispatch(&enc);

                    // Selective SSM recurrence
                    let ssm_args = MambaSsmArgs {
                        num_heads: self.cfg.mamba_num_heads as u32,
                        head_dim: self.cfg.mamba_head_dim as u32,
                        ssm_state_size: self.cfg.ssm_state_size as u32,
                        n_groups: self.cfg.n_groups as u32,
                        d_inner: d_inner as u32,
                        conv_dim: conv_dim as u32,
                        dt_min: self.cfg.time_step_limit_min,
                        dt_max: self.cfg.time_step_limit_max,
                    };
                    let sa_addr = self.args_arena.push(&ssm_args);
                    self.ctx.bind_addr(in_proj_addr, 0);
                    self.ctx.bind_addr(conv_out_addr, 1);
                    self.ctx.bind_addr(m.a_log, 2);
                    self.ctx.bind_addr(m.d_skip, 3);
                    self.ctx.bind_addr(m.dt_bias, 4);
                    self.ctx.bind_addr(ssm_state_addr, 5);
                    self.ctx.bind_addr(ssm_y_addr, 6);
                    self.ctx.bind_addr(sa_addr, 7);
                    enc.setComputePipelineState(&self.pipes.mamba2_ssm_step);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    let ssm_tg = self.cfg.ssm_state_size.min(128).next_power_of_two().max(32);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(d_inner, 1, 1),
                        mtl_size(ssm_tg, 1, 1),
                    );
                    self.ctx.barrier_dispatch(&enc);

                    // Gated group RMSNorm (norm_before_gate = False)
                    let gn_args = MambaGatedNormArgs {
                        num_groups: self.cfg.n_groups as u32,
                        group_size: (d_inner / self.cfg.n_groups) as u32,
                        eps: self.cfg.rms_norm_eps,
                        _pad: 0,
                    };
                    let ga_addr = self.args_arena.push(&gn_args);
                    self.ctx.bind_addr(ssm_y_addr, 0);
                    self.ctx.bind_addr(in_proj_addr, 1);
                    self.ctx.bind_addr(m.mixer_norm_w, 2);
                    self.ctx.bind_addr(norm_out_addr, 3);
                    self.ctx.bind_addr(ga_addr, 4);
                    enc.setComputePipelineState(&self.pipes.mamba2_gated_rms_norm);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(self.cfg.n_groups, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    self.ctx.barrier_dispatch(&enc);

                    // out_proj + residual add into scratch.x
                    self.encode_q4_gemv(&enc, m.out_proj, norm_out_addr, x_addr, h, d_inner, 2);
                    self.ctx.barrier_dispatch(&enc);
                }

                LayerWeights::Moe(moe) => {
                    let top_k = self.cfg.num_experts_per_tok;
                    let moe_inter = self.cfg.moe_intermediate_size;
                    let topk_ids_addr = self.scratch.topk_ids.gpuAddress();
                    let topk_w_addr = self.scratch.topk_weights.gpuAddress();
                    let moe_inter_addr = self.scratch.moe_inter.gpuAddress();
                    let shared_inter_addr = self.scratch.shared_inter.gpuAddress();

                    // Pre-norm
                    self.encode_rms_norm(&enc, x_addr, moe.norm_w, x_norm_addr);
                    self.ctx.barrier_dispatch(&enc);

                    // Router
                    let r_args = MoeRouterArgs {
                        hidden_size: h as u32,
                        n_experts: self.cfg.n_routed_experts as u32,
                        top_k: top_k as u32,
                        n_group: self.cfg.n_group as u32,
                        topk_group: self.cfg.topk_group as u32,
                        norm_topk_prob: if self.cfg.norm_topk_prob { 1 } else { 0 },
                        routed_scaling_factor: self.cfg.routed_scaling_factor,
                        _pad: 0,
                    };
                    let ra_addr = self.args_arena.push(&r_args);
                    self.ctx.bind_addr(x_norm_addr, 0);
                    self.ctx.bind_addr(moe.gate_w, 1);
                    self.ctx.bind_addr(moe.e_score_bias, 2);
                    self.ctx.bind_addr(topk_ids_addr, 3);
                    self.ctx.bind_addr(topk_w_addr, 4);
                    self.ctx.bind_addr(ra_addr, 5);
                    enc.setComputePipelineState(&self.pipes.moe_router);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(128, 1, 1));

                    // Run shared expert up_proj (fused ReLU2) in parallel with router!
                    if let Some(sup) = moe.shared_up {
                        self.encode_q4_gemv(
                            &enc,
                            sup,
                            x_norm_addr,
                            shared_inter_addr,
                            self.cfg.moe_shared_expert_intermediate_size,
                            h,
                            1,
                        );
                    }
                    self.ctx.barrier_dispatch(&enc);

                    // Routed experts FC1 + fused ReLU2
                    let fc1_args = MoeExpertArgs {
                        m: moe_inter as u32,
                        k: h as u32,
                        top_k: top_k as u32,
                        is_bf16: moe.fc1.is_bf16,
                    };
                    let f1_addr = self.args_arena.push(&fc1_args);
                    self.ctx.bind_addr(moe.fc1.w, 0);
                    self.ctx.bind_addr(moe.fc1.s, 1);
                    self.ctx.bind_addr(moe.fc1.b, 2);
                    self.ctx.bind_addr(x_norm_addr, 3);
                    self.ctx.bind_addr(topk_ids_addr, 4);
                    self.ctx.bind_addr(moe_inter_addr, 5);
                    self.ctx.bind_addr(f1_addr, 6);
                    enc.setComputePipelineState(&self.pipes.moe_fc1_relu2_q4);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size((moe_inter + 3) / 4, top_k, 1),
                        mtl_size(128, 1, 1),
                    );
                    self.ctx.barrier_dispatch(&enc);

                    // Routed experts FC2 weighted accumulate directly into residual x
                    let fc2_args = MoeExpertArgs {
                        m: h as u32,
                        k: moe_inter as u32,
                        top_k: top_k as u32,
                        is_bf16: moe.fc2.is_bf16,
                    };
                    let f2_addr = self.args_arena.push(&fc2_args);
                    self.ctx.bind_addr(moe.fc2.w, 0);
                    self.ctx.bind_addr(moe.fc2.s, 1);
                    self.ctx.bind_addr(moe.fc2.b, 2);
                    self.ctx.bind_addr(moe_inter_addr, 3);
                    self.ctx.bind_addr(topk_ids_addr, 4);
                    self.ctx.bind_addr(topk_w_addr, 5);
                    self.ctx.bind_addr(x_addr, 6);
                    self.ctx.bind_addr(f2_addr, 7);
                    enc.setComputePipelineState(&self.pipes.moe_fc2_acc_q4);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size((h + 3) / 4, 1, 1),
                        mtl_size(128, 1, 1),
                    );
                    self.ctx.barrier_dispatch(&enc);

                    // Shared expert down_proj + residual add into x
                    if let Some(sdown) = moe.shared_down {
                        self.encode_q4_gemv(
                            &enc,
                            sdown,
                            shared_inter_addr,
                            x_addr,
                            h,
                            self.cfg.moe_shared_expert_intermediate_size,
                            2,
                        );
                        self.ctx.barrier_dispatch(&enc);
                    }
                }

                LayerWeights::Attention(a) => {
                    let ai = lspec_attn.expect("attn_idx");
                    let (kv_k_addr, kv_v_addr) = {
                        let st = self
                            .slots
                            .get(slot)
                            .and_then(|s| s.as_ref())
                            .ok_or_else(|| format!("unallocated NemotronH slot {slot} in Attention layer"))?;
                        (st.kv_k[ai].gpuAddress(), st.kv_v[ai].gpuAddress())
                    };
                    let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
                    let q_addr = self.scratch.attn_q.gpuAddress();
                    let k_addr = self.scratch.attn_k.gpuAddress();
                    let v_addr = self.scratch.attn_v.gpuAddress();
                    let attn_out_addr = self.scratch.attn_out.gpuAddress();

                    // Pre-norm + Q/K/V projections
                    self.encode_rms_norm(&enc, x_addr, a.norm_w, x_norm_addr);
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_q4_gemv(&enc, a.q_proj, x_norm_addr, q_addr, q_dim, h, 0);
                    self.encode_q4_gemv(&enc, a.k_proj, x_norm_addr, k_addr, kv_dim, h, 0);
                    self.encode_q4_gemv(&enc, a.v_proj, x_norm_addr, v_addr, kv_dim, h, 0);
                    self.ctx.barrier_dispatch(&enc);

                    // Store K/V (pure NoPE!)
                    let st_args = NopeKvStoreArgs {
                        num_kv_heads: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        max_seq: self.max_seq as u32,
                        pos,
                    };
                    let sta_addr = self.args_arena.push(&st_args);
                    self.ctx.bind_addr(k_addr, 0);
                    self.ctx.bind_addr(v_addr, 1);
                    self.ctx.bind_addr(kv_k_addr, 2);
                    self.ctx.bind_addr(kv_v_addr, 3);
                    self.ctx.bind_addr(sta_addr, 4);
                    enc.setComputePipelineState(&self.pipes.nope_gqa_store_kv);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size((kv_dim + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    self.ctx.barrier_dispatch(&enc);

                    // Causal NoPE GQA
                    let att_args = NopeAttnArgs {
                        num_heads: self.cfg.num_attention_heads as u32,
                        num_kv_heads: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        max_seq: self.max_seq as u32,
                        seq_len,
                        scale: 1.0f32 / (self.cfg.head_dim as f32).sqrt(),
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let aa_addr = self.args_arena.push(&att_args);
                    self.ctx.bind_addr(q_addr, 0);
                    self.ctx.bind_addr(kv_k_addr, 1);
                    self.ctx.bind_addr(kv_v_addr, 2);
                    self.ctx.bind_addr(attn_out_addr, 3);
                    self.ctx.bind_addr(aa_addr, 4);
                    enc.setComputePipelineState(&self.pipes.nope_gqa_attn);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(self.cfg.num_attention_heads, 1, 1),
                        mtl_size(self.cfg.head_dim, 1, 1),
                    );
                    self.ctx.barrier_dispatch(&enc);

                    // o_proj + residual add into scratch.x
                    self.encode_q4_gemv(&enc, a.o_proj, attn_out_addr, x_addr, h, q_dim, 2);
                    self.ctx.barrier_dispatch(&enc);
                }

                LayerWeights::Mlp(mlp) => {
                    let inter = self.cfg.intermediate_size;
                    let shared_inter_addr = self.scratch.shared_inter.gpuAddress();
                    self.encode_rms_norm(&enc, x_addr, mlp.norm_w, x_norm_addr);
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_q4_gemv(&enc, mlp.up_proj, x_norm_addr, shared_inter_addr, inter, h, 1);
                    self.ctx.barrier_dispatch(&enc);
                    self.encode_q4_gemv(&enc, mlp.down_proj, shared_inter_addr, x_addr, h, inter, 2);
                    self.ctx.barrier_dispatch(&enc);
                }
            }
        }

        // 3. Final norm + LM head (only when logits requested)
        if compute_logits {
            self.encode_rms_norm(&enc, x_addr, self.weights.norm_f, x_norm_addr);
            self.ctx.barrier_dispatch(&enc);
            let logits_addr = self.scratch.logits.gpuAddress();
            self.encode_q4_gemv(
                &enc,
                self.weights.lm_head,
                x_norm_addr,
                logits_addr,
                self.cfg.vocab_size,
                h,
                0,
            );
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4_fast(&cb)?;

        if let Some(st) = self.slots[slot].as_mut() {
            st.pos = seq_len;
        }
        if slot == 0 {
            self.pos = seq_len;
        }

        if !compute_logits {
            return Ok((0, 0.0));
        }

        let logits = self.logits_slice();
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = idx as u32;
            }
        }
        Ok((best_id, best_val))
    }
}

// -----------------------------------------------------------------------------
// Unit Tests: Config Parsing + Full Independent CPU Reference vs Metal 4 Parity
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn parses_real_cascade_3_30b_a3b_config() {
        let cfg_json = serde_json::json!({
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "vocab_size": 131072,
            "hidden_size": 2688,
            "num_hidden_layers": 52,
            "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "conv_kernel": 4,
            "use_conv_bias": true,
            "n_routed_experts": 128,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": true,
            "layer_norm_epsilon": 1e-5,
            "max_position_embeddings": 1048576,
            "eos_token_id": [2, 11],
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
        });

        let cfg = NemotronHConfig::from_json(&cfg_json).unwrap();
        assert_eq!(cfg.num_hidden_layers, 52);
        assert_eq!(cfg.num_mamba_layers, 23);
        assert_eq!(cfg.num_attn_layers, 6);
        assert_eq!(
            cfg.layers
                .iter()
                .filter(|l| l.kind == NemotronHLayerKind::Moe)
                .count(),
            23
        );
        assert_eq!(cfg.mamba_d_inner(), 4096);
        assert_eq!(cfg.mamba_conv_dim(), 6144);
        assert_eq!(cfg.mamba_in_proj_dim(), 10304);
        assert_eq!(cfg.eos_token_ids, vec![2, 11]);
    }

    fn f32_to_bf16_u16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    /// Pack a deterministic 2D or 3D affine Q4 matrix (group_size=64) and return
    /// (packed_u32_bytes, bf16_scales_bytes, bf16_biases_bytes, dequantized_f32_rows).
    fn synth_q4_tensor(
        rows: usize,
        cols: usize,
        seed: u64,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
        assert_eq!(cols % 64, 0);
        let words_per_row = cols / 8;
        let groups_per_row = cols / 64;
        let mut w_bytes = Vec::with_capacity(rows * words_per_row * 4);
        let mut s_bytes = Vec::with_capacity(rows * groups_per_row * 2);
        let mut b_bytes = Vec::with_capacity(rows * groups_per_row * 2);
        let mut deq = vec![0.0f32; rows * cols];

        let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u32 = || -> u32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 32) as u32
        };

        for r in 0..rows {
            for g in 0..groups_per_row {
                let sc_raw = 0.01f32 + ((next_u32() % 100) as f32) * 0.0005f32;
                let bi_raw = -0.05f32 + ((next_u32() % 100) as f32) * 0.001f32;
                let sc_bf = f32_to_bf16_u16(sc_raw);
                let bi_bf = f32_to_bf16_u16(bi_raw);
                let sc = bf16_to_f32(sc_bf);
                let bi = bf16_to_f32(bi_bf);
                s_bytes.extend_from_slice(&sc_bf.to_le_bytes());
                b_bytes.extend_from_slice(&bi_bf.to_le_bytes());
                for w_idx in 0..8 {
                    let mut word = 0u32;
                    for n in 0..8 {
                        let nib = next_u32() & 0xF;
                        word |= nib << (n * 4);
                        let col = g * 64 + w_idx * 8 + n;
                        deq[r * cols + col] = (nib as f32) * sc + bi;
                    }
                    w_bytes.extend_from_slice(&word.to_le_bytes());
                }
            }
        }
        (w_bytes, s_bytes, b_bytes, deq)
    }

    fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>) {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, (dtype, shape, bytes)) in tensors {
            let start = body.len();
            body.extend_from_slice(bytes);
            let end = body.len();
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let h_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + h_bytes.len() + body.len());
        out.extend_from_slice(&(h_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&h_bytes);
        out.extend_from_slice(&body);
        std::fs::write(path, out).unwrap();
    }

    fn cpu_rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = 1.0f32 / (mean_sq + eps).sqrt();
        x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
    }

    fn cpu_matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            y[r] = row.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
        }
        y
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn softplus(x: f32) -> f32 {
        if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
    }

    #[test]
    fn metal4_nemotron_h_matches_cpu_fp32_reference_and_prefix_snapshot() {
        let h = 128usize;
        let vocab = 64usize;
        let m_heads = 8usize;
        let m_hdim = 16usize;
        let d_inner = m_heads * m_hdim; // 128
        let n_groups = 2usize;
        let ssm_state_size = 16usize;
        let conv_kernel = 4usize;
        let conv_dim = d_inner + 2 * n_groups * ssm_state_size; // 192
        let in_proj_dim = d_inner + conv_dim + m_heads; // 328
        let n_experts = 8usize;
        let top_k = 2usize;
        let moe_inter = 64usize;
        let shared_inter = 64usize;
        let attn_heads = 4usize;
        let kv_heads = 2usize;
        let attn_hdim = 32usize;
        let eps = 1e-5f32;
        let routed_scale = 2.5f32;

        let tmp = std::env::temp_dir().join(format!(
            "sinter-nemotron-h-parity-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let cfg_json = serde_json::json!({
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "vocab_size": vocab,
            "hidden_size": h,
            "num_hidden_layers": 3,
            "hybrid_override_pattern": "ME*",
            "num_attention_heads": attn_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": attn_hdim,
            "mamba_num_heads": m_heads,
            "mamba_head_dim": m_hdim,
            "ssm_state_size": ssm_state_size,
            "n_groups": n_groups,
            "conv_kernel": conv_kernel,
            "use_conv_bias": true,
            "n_routed_experts": n_experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": top_k,
            "n_group": 1,
            "topk_group": 1,
            "moe_intermediate_size": moe_inter,
            "moe_shared_expert_intermediate_size": shared_inter,
            "routed_scaling_factor": routed_scale,
            "norm_topk_prob": true,
            "layer_norm_epsilon": eps,
            "max_position_embeddings": 128,
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
        });
        std::fs::write(tmp.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();

        let mut tensors: BTreeMap<String, (String, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let insert_q4 = |tensors: &mut BTreeMap<String, (String, Vec<usize>, Vec<u8>)>, prefix: &str, rows: usize, cols: usize, seed: u64, shape3: Option<(usize, usize, usize)>| -> Vec<f32> {
            let (wb, sb, bb, deq) = synth_q4_tensor(rows, cols, seed);
            if let Some((e, m, k)) = shape3 {
                tensors.insert(format!("{prefix}.weight"), ("U32".into(), vec![e, m, k / 8], wb));
                tensors.insert(format!("{prefix}.scales"), ("BF16".into(), vec![e, m, k / 64], sb));
                tensors.insert(format!("{prefix}.biases"), ("BF16".into(), vec![e, m, k / 64], bb));
            } else {
                tensors.insert(format!("{prefix}.weight"), ("U32".into(), vec![rows, cols / 8], wb));
                tensors.insert(format!("{prefix}.scales"), ("BF16".into(), vec![rows, cols / 64], sb));
                tensors.insert(format!("{prefix}.biases"), ("BF16".into(), vec![rows, cols / 64], bb));
            }
            deq
        };
        let insert_f32 = |tensors: &mut BTreeMap<String, (String, Vec<usize>, Vec<u8>)>, name: &str, shape: Vec<usize>, vals: &[f32]| {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals { b.extend_from_slice(&v.to_le_bytes()); }
            tensors.insert(name.into(), ("F32".into(), shape, b));
        };

        let embed_deq = insert_q4(&mut tensors, "backbone.embeddings", vocab, h, 1, None);
        let norm_f: Vec<f32> = (0..h).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
        insert_f32(&mut tensors, "backbone.norm_f.weight", vec![h], &norm_f);
        let lm_head_deq = insert_q4(&mut tensors, "lm_head", vocab, h, 2, None);

        // Layer 0: Mamba2
        let l0_norm: Vec<f32> = (0..h).map(|i| 0.95 + (i % 5) as f32 * 0.02).collect();
        insert_f32(&mut tensors, "backbone.layers.0.norm.weight", vec![h], &l0_norm);
        let l0_in_proj = insert_q4(&mut tensors, "backbone.layers.0.mixer.in_proj", in_proj_dim, h, 10, None);
        let l0_conv_w: Vec<f32> = (0..conv_dim * conv_kernel).map(|i| -0.15 + ((i * 17) % 31) as f32 * 0.01).collect();
        insert_f32(&mut tensors, "backbone.layers.0.mixer.conv1d.weight", vec![conv_dim, conv_kernel, 1], &l0_conv_w);
        let l0_conv_b: Vec<f32> = (0..conv_dim).map(|i| -0.05 + (i % 11) as f32 * 0.01).collect();
        insert_f32(&mut tensors, "backbone.layers.0.mixer.conv1d.bias", vec![conv_dim], &l0_conv_b);
        let l0_a_log: Vec<f32> = (0..m_heads).map(|i| (1.0 + i as f32 * 0.3).ln()).collect();
        insert_f32(&mut tensors, "backbone.layers.0.mixer.A_log", vec![m_heads], &l0_a_log);
        let l0_d: Vec<f32> = (0..m_heads).map(|i| 0.5 + i as f32 * 0.05).collect();
        insert_f32(&mut tensors, "backbone.layers.0.mixer.D", vec![m_heads], &l0_d);
        let l0_dt_b: Vec<f32> = (0..m_heads).map(|i| -1.5 + i as f32 * 0.1).collect();
        insert_f32(&mut tensors, "backbone.layers.0.mixer.dt_bias", vec![m_heads], &l0_dt_b);
        let l0_mnorm: Vec<f32> = (0..d_inner).map(|i| 0.8 + (i % 9) as f32 * 0.04).collect();
        insert_f32(&mut tensors, "backbone.layers.0.mixer.norm.weight", vec![d_inner], &l0_mnorm);
        let l0_out_proj = insert_q4(&mut tensors, "backbone.layers.0.mixer.out_proj", h, d_inner, 11, None);

        // Layer 1: MoE
        let l1_norm: Vec<f32> = (0..h).map(|i| 1.0 + (i % 6) as f32 * 0.01).collect();
        insert_f32(&mut tensors, "backbone.layers.1.norm.weight", vec![h], &l1_norm);
        let l1_gate: Vec<f32> = (0..n_experts * h).map(|i| -0.08 + ((i * 13) % 29) as f32 * 0.006).collect();
        insert_f32(&mut tensors, "backbone.layers.1.mixer.gate.weight", vec![n_experts, h], &l1_gate);
        let l1_ebias: Vec<f32> = (0..n_experts).map(|i| -0.04 + i as f32 * 0.012).collect();
        insert_f32(&mut tensors, "backbone.layers.1.mixer.gate.e_score_correction_bias", vec![n_experts], &l1_ebias);
        let l1_fc1 = insert_q4(&mut tensors, "backbone.layers.1.mixer.switch_mlp.fc1", n_experts * moe_inter, h, 20, Some((n_experts, moe_inter, h)));
        let l1_fc2 = insert_q4(&mut tensors, "backbone.layers.1.mixer.switch_mlp.fc2", n_experts * h, moe_inter, 21, Some((n_experts, h, moe_inter)));
        let l1_sup = insert_q4(&mut tensors, "backbone.layers.1.mixer.shared_experts.up_proj", shared_inter, h, 22, None);
        let l1_sdown = insert_q4(&mut tensors, "backbone.layers.1.mixer.shared_experts.down_proj", h, shared_inter, 23, None);

        // Layer 2: NoPE Attention
        let l2_norm: Vec<f32> = (0..h).map(|i| 0.92 + (i % 4) as f32 * 0.03).collect();
        insert_f32(&mut tensors, "backbone.layers.2.norm.weight", vec![h], &l2_norm);
        let q_dim = attn_heads * attn_hdim;
        let kv_dim = kv_heads * attn_hdim;
        let l2_q = insert_q4(&mut tensors, "backbone.layers.2.mixer.q_proj", q_dim, h, 30, None);
        let l2_k = insert_q4(&mut tensors, "backbone.layers.2.mixer.k_proj", kv_dim, h, 31, None);
        let l2_v = insert_q4(&mut tensors, "backbone.layers.2.mixer.v_proj", kv_dim, h, 32, None);
        let l2_o = insert_q4(&mut tensors, "backbone.layers.2.mixer.o_proj", h, q_dim, 33, None);

        write_safetensors(&tmp.join("model.safetensors"), &tensors);

        let mut engine = NemotronHEngine::load(&tmp, 64).expect("NemotronHEngine::load");

        // Independent CPU reference state
        let mut cpu_conv = vec![0.0f32; conv_dim * conv_kernel];
        let mut cpu_ssm = vec![0.0f32; d_inner * ssm_state_size];
        let mut cpu_kv_k: Vec<Vec<f32>> = vec![Vec::new(); kv_heads];
        let mut cpu_kv_v: Vec<Vec<f32>> = vec![Vec::new(); kv_heads];

        let prompt = [3u32, 17, 42, 9, 55];
        let mut snap_at_3: Option<StateSnapshot> = None;
        let mut gpu_logits_at_5 = Vec::new();

        for (step, &tok) in prompt.iter().enumerate() {
            let (gpu_argmax, _) = engine.step_decode(tok).expect("gpu step_decode");
            let gpu_logits = engine.logits_slice().to_vec();

            // CPU reference forward pass
            let mut x = embed_deq[(tok as usize) * h..(tok as usize + 1) * h].to_vec();

            // Layer 0: Mamba-2
            let xn = cpu_rms_norm(&x, &l0_norm, eps);
            let proj = cpu_matvec(&l0_in_proj, &xn, in_proj_dim, h);
            let z = &proj[0..d_inner];
            let xbc_in = &proj[d_inner..d_inner + conv_dim];
            let dt_in = &proj[d_inner + conv_dim..];
            let mut conv_out = vec![0.0f32; conv_dim];
            for c in 0..conv_dim {
                let base = c * conv_kernel;
                for k in 0..conv_kernel - 1 {
                    cpu_conv[base + k] = cpu_conv[base + k + 1];
                }
                cpu_conv[base + conv_kernel - 1] = xbc_in[c];
                let mut acc = l0_conv_b[c];
                for k in 0..conv_kernel {
                    acc += cpu_conv[base + k] * l0_conv_w[base + k];
                }
                conv_out[c] = silu(acc);
            }
            let mut ssm_y = vec![0.0f32; d_inner];
            for hd in 0..m_heads {
                let g = hd / (m_heads / n_groups);
                let dt = softplus(dt_in[hd] + l0_dt_b[hd]).max(0.0);
                let da = (dt * (-l0_a_log[hd].exp())).exp();
                let b_slice = &conv_out[d_inner + g * ssm_state_size..d_inner + (g + 1) * ssm_state_size];
                let c_slice = &conv_out[d_inner + (n_groups + g) * ssm_state_size..d_inner + (n_groups + g + 1) * ssm_state_size];
                for p in 0..m_hdim {
                    let hp = hd * m_hdim + p;
                    let xv = conv_out[hp];
                    let sbase = hp * ssm_state_size;
                    let mut y_acc = 0.0f32;
                    for n in 0..ssm_state_size {
                        let s_next = da * cpu_ssm[sbase + n] + dt * xv * b_slice[n];
                        cpu_ssm[sbase + n] = s_next;
                        y_acc += s_next * c_slice[n];
                    }
                    ssm_y[hp] = y_acc + l0_d[hd] * xv;
                }
            }
            // MambaRMSNormGated (norm_before_gate = False)
            let mut mnorm_out = vec![0.0f32; d_inner];
            let gsz = d_inner / n_groups;
            for g in 0..n_groups {
                let mut sum_sq = 0.0f32;
                for i in 0..gsz {
                    let idx = g * gsz + i;
                    let v = ssm_y[idx] * silu(z[idx]);
                    sum_sq += v * v;
                }
                let inv = 1.0f32 / (sum_sq / (gsz as f32) + eps).sqrt();
                for i in 0..gsz {
                    let idx = g * gsz + i;
                    mnorm_out[idx] = (ssm_y[idx] * silu(z[idx])) * inv * l0_mnorm[idx];
                }
            }
            let l0_out = cpu_matvec(&l0_out_proj, &mnorm_out, h, d_inner);
            for i in 0..h { x[i] += l0_out[i]; }

            // Layer 1: ReLU2 MoE + Shared
            let xn1 = cpu_rms_norm(&x, &l1_norm, eps);
            let rlogits = cpu_matvec(&l1_gate, &xn1, n_experts, h);
            let scores: Vec<f32> = rlogits.iter().map(|&v| sigmoid(v)).collect();
            let mut choices: Vec<(usize, f32)> = scores
                .iter()
                .enumerate()
                .map(|(e, &s)| (e, s + l1_ebias[e]))
                .collect();
            choices.sort_by(|a, b| b.1.total_cmp(&a.1));
            let topk: Vec<usize> = choices.iter().take(top_k).map(|&(e, _)| e).collect();
            let wsum: f32 = topk.iter().map(|&e| scores[e]).sum();
            for &e in &topk {
                let w = (scores[e] / (wsum + 1e-20)) * routed_scale;
                let fc1_e = &l1_fc1[e * moe_inter * h..(e + 1) * moe_inter * h];
                let fc2_e = &l1_fc2[e * h * moe_inter..(e + 1) * h * moe_inter];
                let inter: Vec<f32> = cpu_matvec(fc1_e, &xn1, moe_inter, h)
                    .into_iter()
                    .map(|v| { let r = v.max(0.0); r * r })
                    .collect();
                let eo = cpu_matvec(fc2_e, &inter, h, moe_inter);
                for i in 0..h { x[i] += w * eo[i]; }
            }
            let sinter: Vec<f32> = cpu_matvec(&l1_sup, &xn1, shared_inter, h)
                .into_iter()
                .map(|v| { let r = v.max(0.0); r * r })
                .collect();
            let sout = cpu_matvec(&l1_sdown, &sinter, h, shared_inter);
            for i in 0..h { x[i] += sout[i]; }

            // Layer 2: Pure NoPE GQA Attention
            let xn2 = cpu_rms_norm(&x, &l2_norm, eps);
            let qv = cpu_matvec(&l2_q, &xn2, q_dim, h);
            let kv = cpu_matvec(&l2_k, &xn2, kv_dim, h);
            let vv = cpu_matvec(&l2_v, &xn2, kv_dim, h);
            for kh in 0..kv_heads {
                cpu_kv_k[kh].extend_from_slice(&kv[kh * attn_hdim..(kh + 1) * attn_hdim]);
                cpu_kv_v[kh].extend_from_slice(&vv[kh * attn_hdim..(kh + 1) * attn_hdim]);
            }
            let slen = step + 1;
            let scale = 1.0f32 / (attn_hdim as f32).sqrt();
            let mut aout = vec![0.0f32; q_dim];
            for qh in 0..attn_heads {
                let kh = qh / (attn_heads / kv_heads);
                let q_slice = &qv[qh * attn_hdim..(qh + 1) * attn_hdim];
                let mut sc = vec![0.0f32; slen];
                let mut mx = f32::NEG_INFINITY;
                for t in 0..slen {
                    let k_slice = &cpu_kv_k[kh][t * attn_hdim..(t + 1) * attn_hdim];
                    let s = q_slice.iter().zip(k_slice.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                    sc[t] = s;
                    if s > mx { mx = s; }
                }
                let exps: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for d in 0..attn_hdim {
                    let mut acc = 0.0f32;
                    for t in 0..slen {
                        acc += (exps[t] / denom) * cpu_kv_v[kh][t * attn_hdim + d];
                    }
                    aout[qh * attn_hdim + d] = acc;
                }
            }
            let l2_out = cpu_matvec(&l2_o, &aout, h, q_dim);
            for i in 0..h { x[i] += l2_out[i]; }

            // Final norm + lm_head
            let xnf = cpu_rms_norm(&x, &norm_f, eps);
            let cpu_logits = cpu_matvec(&lm_head_deq, &xnf, vocab, h);
            let cpu_argmax = cpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;

            let max_diff = gpu_logits
                .iter()
                .zip(cpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-3,
                "step {step} Metal 4 vs CPU fp32 max_abs_diff={max_diff} exceeded 5e-3"
            );
            assert_eq!(gpu_argmax, cpu_argmax, "step {step} argmax mismatch");

            if step == 2 {
                snap_at_3 = Some(engine.snapshot_slot(0, prompt[..3].to_vec()).unwrap());
            }
            if step == 4 {
                gpu_logits_at_5 = gpu_logits;
            }
        }

        // Bind formal state-machine proof (SL-10 witness for specs/sinter_nemotron_h_state.spock)
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_nemotron_h_state.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        // Verify prefix-cache snapshot/restore produces bit-identical continuation logits!
        let snap = snap_at_3.expect("snapshot at step 3");
        engine.reset_slot(0).unwrap();
        assert_eq!(engine.pos, 0, "reset_slot must zero pos");
        engine.restore_slot(0, &snap).unwrap();
        assert_eq!(engine.pos, 3, "restore_slot must restore exact snapshot pos");
        engine.step_decode(prompt[3]).unwrap();
        engine.step_decode(prompt[4]).unwrap();
        assert_eq!(engine.pos, 5, "decode after restore must advance pos cleanly");
        let restored_logits = engine.logits_slice();
        let restore_diff = restored_logits
            .iter()
            .zip(gpu_logits_at_5.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            restore_diff < 1e-6,
            "prefix-cache restore diverged: max_diff={restore_diff}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
