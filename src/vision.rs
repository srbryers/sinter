use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use base64::Engine as _;
use image::imageops::FilterType;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputePipelineState,
};
use serde_json::Value;

use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, Metal4Context};

const VISION_SHADER: &str = include_str!("../shaders/vision.metal");

/// Default max image pixels for local Qwen4 Vision (`1024 * 1024` = up to `1,024` merged visual tokens).
pub const DEFAULT_VISION_MAX_PIXELS: usize = 1024 * 1024;
pub const MIN_VISION_PIXELS: usize = 64 * 64;

#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub in_channels: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    pub image_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            in_channels: 3,
            num_position_embeddings: 2304,
            out_hidden_size: 2048,
            image_token_id: 248_056,
            vision_start_token_id: 248_053,
            vision_end_token_id: 248_054,
        }
    }
}

impl VisionConfig {
    pub fn from_model_dir(dir: &Path) -> Self {
        let mut cfg = Self::default();
        let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
            return cfg;
        };
        let Ok(v) = serde_json::from_str::<Value>(&raw) else {
            return cfg;
        };
        let u = |obj: &Value, k: &str, d: usize| -> usize {
            obj.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d)
        };
        cfg.image_token_id = u(&v, "image_token_id", cfg.image_token_id as usize) as u32;
        cfg.vision_start_token_id =
            u(&v, "vision_start_token_id", cfg.vision_start_token_id as usize) as u32;
        cfg.vision_end_token_id =
            u(&v, "vision_end_token_id", cfg.vision_end_token_id as usize) as u32;
        if let Some(vc) = v.get("vision_config") {
            cfg.depth = u(vc, "depth", cfg.depth);
            cfg.hidden_size = u(vc, "hidden_size", cfg.hidden_size);
            cfg.intermediate_size = u(vc, "intermediate_size", cfg.intermediate_size);
            cfg.num_heads = u(vc, "num_heads", cfg.num_heads);
            cfg.patch_size = u(vc, "patch_size", cfg.patch_size);
            cfg.temporal_patch_size = u(vc, "temporal_patch_size", cfg.temporal_patch_size);
            cfg.spatial_merge_size = u(vc, "spatial_merge_size", cfg.spatial_merge_size);
            cfg.in_channels = u(vc, "in_channels", cfg.in_channels);
            cfg.num_position_embeddings =
                u(vc, "num_position_embeddings", cfg.num_position_embeddings);
            cfg.out_hidden_size = u(vc, "out_hidden_size", cfg.out_hidden_size);
        }
        cfg
    }
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut f = frac;
            let mut e = -14i32;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x7F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    } else if exp >= 31 {
        return sign | 0x7BFF; // clamp to finite max f16 to avoid inf overflow
    }
    let rounded = (frac + 0x1000) >> 13;
    if rounded == 0x400 {
        sign | (((exp + 1) as u16) << 10)
    } else {
        sign | ((exp as u16) << 10) | (rounded as u16)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisLnArgs {
    n: u32,
    d: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisGemmArgs {
    n: u32,
    m: u32,
    k: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisRopeArgs {
    n: u32,
    nh: u32,
    hd: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisAttnArgs {
    n: u32,
    nh: u32,
    hd: u32,
    scale: f32,
}

#[derive(Clone, Copy)]
struct VisBlockAddrs {
    norm1_w: u64,
    norm1_b: u64,
    qkv_w: u64,
    qkv_b: u64,
    proj_w: u64,
    proj_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
}

struct TensorLoc {
    file: PathBuf,
    data_start: u64,
    offset: u64,
    len: usize,
    dtype: String,
    shape: Vec<usize>,
}

fn scan_vision_tensors(path: &Path) -> Result<HashMap<String, TensorLoc>, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    if path.is_file() {
        files.push(path.to_path_buf());
    } else {
        let single = path.join("model-vision.safetensors");
        if single.is_file() {
            files.push(single);
        } else {
            let idx = path.join("model.safetensors.index.json");
            if idx.is_file() {
                let raw = std::fs::read_to_string(&idx)
                    .map_err(|e| format!("read {}: {e}", idx.display()))?;
                let v: Value = serde_json::from_str(&raw)
                    .map_err(|e| format!("parse {}: {e}", idx.display()))?;
                let mut seen = std::collections::BTreeSet::new();
                if let Some(wm) = v.get("weight_map").and_then(|x| x.as_object()) {
                    for (k, f) in wm {
                        if (k.contains("visual") || k.contains("vision_tower"))
                            && let Some(fname) = f.as_str()
                        {
                            seen.insert(path.join(fname));
                        }
                    }
                }
                files.extend(seen);
            } else if path.join("model.safetensors").is_file() {
                files.push(path.join("model.safetensors"));
            }
        }
    }
    if files.is_empty() {
        return Err(format!("No vision safetensors found in {}", path.display()));
    }
    let mut map = HashMap::new();
    for fpath in files {
        let mut f = File::open(&fpath).map_err(|e| format!("open {}: {e}", fpath.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("metadata {}: {e}", fpath.display()))?
            .len();
        if file_len < 8 {
            return Err(format!("truncated safetensors header in {}", fpath.display()));
        }
        let mut hlen_b = [0u8; 8];
        f.read_exact(&mut hlen_b).map_err(|e| e.to_string())?;
        let hlen = u64::from_le_bytes(hlen_b);
        let data_start = 8u64
            .checked_add(hlen)
            .ok_or_else(|| format!("safetensors header length overflow in {}", fpath.display()))?;
        if data_start > file_len || hlen > 64 * 1024 * 1024 {
            return Err(format!(
                "invalid safetensors header length {hlen} (file_len={file_len}) in {}",
                fpath.display()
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
                let canonical = if let Some(rest) = k.strip_prefix("vision_tower.") {
                    rest.to_string()
                } else if let Some(rest) = k.strip_prefix("model.visual.") {
                    rest.to_string()
                } else if let Some(rest) = k.strip_prefix("visual.") {
                    rest.to_string()
                } else {
                    continue;
                };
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
                    return Err(format!("invalid data_offsets length for {k} in {}", fpath.display()));
                }
                let s = offs[0]
                    .as_u64()
                    .ok_or_else(|| format!("non-integer start offset for {k} in {}", fpath.display()))?;
                let e = offs[1]
                    .as_u64()
                    .ok_or_else(|| format!("non-integer end offset for {k} in {}", fpath.display()))?;
                let span = e
                    .checked_sub(s)
                    .ok_or_else(|| format!("reversed data_offsets [{s}, {e}] for {k} in {}", fpath.display()))?;
                let end_abs = data_start
                    .checked_add(e)
                    .ok_or_else(|| format!("offset overflow for {k} in {}", fpath.display()))?;
                if end_abs > file_len {
                    return Err(format!(
                        "tensor {k} range [{s}, {e}] exceeds file_len={file_len} in {}",
                        fpath.display()
                    ));
                }
                let len = usize::try_from(span)
                    .map_err(|_| format!("tensor {k} byte length overflows usize in {}", fpath.display()))?;
                map.insert(
                    canonical,
                    TensorLoc {
                        file: fpath.clone(),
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
    if map.is_empty() {
        return Err(format!("No vision_tower/visual tensors found in {}", path.display()));
    }
    Ok(map)
}

fn read_tensor_f32(map: &HashMap<String, TensorLoc>, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
    let loc = map
        .get(name)
        .ok_or_else(|| format!("Missing Qwen4 vision tensor `{name}`"))?;
    let f = File::open(&loc.file).map_err(|e| format!("open {}: {e}", loc.file.display()))?;
    let mut raw = vec![0u8; loc.len];
    f.read_exact_at(&mut raw, loc.data_start + loc.offset)
        .map_err(|e| format!("read {name}: {e}"))?;
    let vals = match loc.dtype.as_str() {
        "BF16" => raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "F16" => raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "F32" => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => return Err(format!("Unsupported vision tensor dtype `{other}` for `{name}`")),
    };
    Ok((vals, loc.shape.clone()))
}

/// Auto-discover Qwen4 vision tower weights inside `model_dir` or in the local HF cache
/// (e.g. `unsloth/Qwen4-35B-A3B-MLX-4bit`'s standalone `model-vision.safetensors` sidecar).
pub fn discover_qwen4_vision_path(model_dir: &Path) -> Option<PathBuf> {
    if model_dir.join("model-vision.safetensors").is_file() {
        return Some(model_dir.to_path_buf());
    }
    if scan_vision_tensors(model_dir).is_ok() {
        return Some(model_dir.to_path_buf());
    }
    // Check HF cache for a cached multimodal Qwen4 snapshot carrying `model-vision.safetensors`
    let hub = crate::download::hf_hub_dir()?;
    let candidates = [
        "models--unsloth--Qwen4-35B-A3B-MLX-4bit",
        "models--mlx-community--Qwen4-35B-A3B-4bit",
        "models--Qwen--Qwen4-35B-A3B",
    ];
    for repo_dir in candidates {
        let snaps = hub.join(repo_dir).join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snaps) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.join("model-vision.safetensors").is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Decode an OpenAI `image_url.url` (`data:image/...;base64,...`, `file://...`, local path, or `http(s)://...`)
/// or Anthropic raw base64 string into raw encoded image bytes.
pub fn decode_image_source(spec: &str) -> Result<Vec<u8>, String> {
    let s = spec.trim();
    if let Some(rest) = s.strip_prefix("data:") {
        let Some((_meta, b64)) = rest.split_once(",") else {
            return Err("Invalid data: URI for image (missing comma)".into());
        };
        let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        return base64::engine::general_purpose::STANDARD
            .decode(cleaned.as_bytes())
            .map_err(|e| format!("Failed decoding base64 image data URI: {e}"));
    }
    if let Some(path_str) = s.strip_prefix("file://") {
        return std::fs::read(path_str)
            .map_err(|e| format!("Failed reading image file `{path_str}`: {e}"));
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        let out = std::process::Command::new("curl")
            .args(["-fsSL", "--max-time", "15", "--max-filesize", "33554432", s])
            .output()
            .map_err(|e| format!("Failed spawning curl to fetch image URL: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "Failed fetching image URL `{s}` (status {:?})",
                out.status.code()
            ));
        }
        return Ok(out.stdout);
    }
    let p = Path::new(s);
    if p.is_file() {
        return std::fs::read(p).map_err(|e| format!("Failed reading image `{s}`: {e}"));
    }
    // Fallback: treat as raw base64 (Anthropic `source.data`)
    let cleaned: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(cleaned.as_bytes())
        .map_err(|e| format!("Invalid image source (not file/URL/base64): {e}"))
}

#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    #[allow(dead_code)]
    pub grid_h: usize,
    #[allow(dead_code)]
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
    pub n_patches: usize,
    pub n_merged: usize,
    pub patches_f16: Vec<u16>,
    pub pos_embed_f16: Vec<u16>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

pub struct Qwen4VisionEncoder {
    pub cfg: VisionConfig,
    pub total_weight_bytes: usize,
    pub load_seconds: f64,
    pub last_encode_ms: f64,

    // Keep pos_embed [2304, 1152] f32 on CPU for exact bilinear interpolation per image size
    pos_embed_cpu: Vec<f32>,
    num_grid_per_side: usize,

    #[allow(dead_code)]
    arena: Retained<ProtocolObject<dyn MTLBuffer>>,
    patch_w: u64,
    patch_b: u64,
    blocks: Vec<VisBlockAddrs>,
    merger_norm_w: u64,
    merger_norm_b: u64,
    merger_fc1_w: u64,
    merger_fc1_b: u64,
    merger_fc2_w: u64,
    merger_fc2_b: u64,

    // Pipelines
    p_ln: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_add: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qkv_rope: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Qwen4VisionEncoder {
    pub fn load(ctx: &mut Metal4Context, vision_path: &Path) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = VisionConfig::from_model_dir(vision_path);
        let tensors = scan_vision_tensors(vision_path)?;

        let mut staging: Vec<u8> = Vec::with_capacity(920 * 1024 * 1024);
        let push_f16 = |buf: &mut Vec<u8>, vals: &[f32]| -> u64 {
            while buf.len() % 256 != 0 {
                buf.push(0);
            }
            let off = buf.len() as u64;
            let f16s: Vec<u16> = vals.iter().map(|&v| f32_to_f16(v)).collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(f16s.as_ptr() as *const u8, f16s.len() * 2)
            };
            buf.extend_from_slice(bytes);
            off
        };
        let push_tensor = |buf: &mut Vec<u8>, name: &str| -> Result<u64, String> {
            let (vals, _) = read_tensor_f32(&tensors, name)?;
            Ok(push_f16(buf, &vals))
        };

        // Patch embedding weight: handle both MLX [1152, 2, 16, 16, 3] and PyTorch [1152, 3, 2, 16, 16]
        // Output layout: [out_c=1152, c=3, t=2, ph=16, pw=16] flattened to [1152, 1536]
        let patch_w_off = {
            let (raw_w, shape) = read_tensor_f32(&tensors, "patch_embed.proj.weight")?;
            let out_c = cfg.hidden_size;
            let c_in = cfg.in_channels;
            let pt = cfg.temporal_patch_size;
            let ph = cfg.patch_size;
            let pw = cfg.patch_size;
            let flat_k = c_in * pt * ph * pw;
            if shape == vec![out_c, pt, ph, pw, c_in] {
                let mut reordered = vec![0.0f32; out_c * flat_k];
                for oc in 0..out_c {
                    for c in 0..c_in {
                        for t in 0..pt {
                            for y in 0..ph {
                                for x in 0..pw {
                                    let src_idx = ((((oc * pt + t) * ph + y) * pw + x) * c_in) + c;
                                    let dst_idx = ((((oc * c_in + c) * pt + t) * ph + y) * pw) + x;
                                    reordered[dst_idx] = raw_w[src_idx];
                                }
                            }
                        }
                    }
                }
                push_f16(&mut staging, &reordered)
            } else if shape == vec![out_c, c_in, pt, ph, pw] || shape == vec![out_c, flat_k] {
                push_f16(&mut staging, &raw_w)
            } else {
                return Err(format!("Unexpected patch_embed.proj.weight shape {shape:?}"));
            }
        };
        let patch_b_off = push_tensor(&mut staging, "patch_embed.proj.bias")?;

        let (pos_embed_cpu, pos_shape) = read_tensor_f32(&tensors, "pos_embed.weight")?;
        if pos_shape.len() != 2 || pos_shape[1] != cfg.hidden_size {
            return Err(format!("Unexpected pos_embed.weight shape {pos_shape:?}"));
        }
        let num_grid_per_side = (pos_shape[0] as f64).sqrt().round() as usize;
        if num_grid_per_side * num_grid_per_side != pos_shape[0] {
            return Err(format!("pos_embed rows {} not a perfect square", pos_shape[0]));
        }

        let mut block_offs = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            let p = format!("blocks.{l}");
            block_offs.push(VisBlockAddrs {
                norm1_w: push_tensor(&mut staging, &format!("{p}.norm1.weight"))?,
                norm1_b: push_tensor(&mut staging, &format!("{p}.norm1.bias"))?,
                qkv_w: push_tensor(&mut staging, &format!("{p}.attn.qkv.weight"))?,
                qkv_b: push_tensor(&mut staging, &format!("{p}.attn.qkv.bias"))?,
                proj_w: push_tensor(&mut staging, &format!("{p}.attn.proj.weight"))?,
                proj_b: push_tensor(&mut staging, &format!("{p}.attn.proj.bias"))?,
                norm2_w: push_tensor(&mut staging, &format!("{p}.norm2.weight"))?,
                norm2_b: push_tensor(&mut staging, &format!("{p}.norm2.bias"))?,
                fc1_w: push_tensor(&mut staging, &format!("{p}.mlp.linear_fc1.weight"))?,
                fc1_b: push_tensor(&mut staging, &format!("{p}.mlp.linear_fc1.bias"))?,
                fc2_w: push_tensor(&mut staging, &format!("{p}.mlp.linear_fc2.weight"))?,
                fc2_b: push_tensor(&mut staging, &format!("{p}.mlp.linear_fc2.bias"))?,
            });
        }

        let merger_norm_w_off = push_tensor(&mut staging, "merger.norm.weight")?;
        let merger_norm_b_off = push_tensor(&mut staging, "merger.norm.bias")?;
        let merger_fc1_w_off = push_tensor(&mut staging, "merger.linear_fc1.weight")?;
        let merger_fc1_b_off = push_tensor(&mut staging, "merger.linear_fc1.bias")?;
        let merger_fc2_w_off = push_tensor(&mut staging, "merger.linear_fc2.weight")?;
        let merger_fc2_b_off = push_tensor(&mut staging, "merger.linear_fc2.bias")?;

        let total_weight_bytes = staging.len();
        let arena = ctx.alloc_private(total_weight_bytes)?;
        let stage_buf = ctx.alloc_shared(total_weight_bytes)?;
        buf_slice_mut::<u8>(&stage_buf, total_weight_bytes).copy_from_slice(&staging);
        let blit_cb = ctx.queue3.commandBuffer().ok_or("vision blit cb")?;
        let blit = blit_cb.blitCommandEncoder().ok_or("vision blit enc")?;
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &stage_buf,
                0,
                &arena,
                0,
                total_weight_bytes,
            );
        }
        blit.endEncoding();
        blit_cb.commit();
        blit_cb.waitUntilCompleted();

        let base = arena.gpuAddress();
        let blocks: Vec<VisBlockAddrs> = block_offs
            .into_iter()
            .map(|b| VisBlockAddrs {
                norm1_w: base + b.norm1_w,
                norm1_b: base + b.norm1_b,
                qkv_w: base + b.qkv_w,
                qkv_b: base + b.qkv_b,
                proj_w: base + b.proj_w,
                proj_b: base + b.proj_b,
                norm2_w: base + b.norm2_w,
                norm2_b: base + b.norm2_b,
                fc1_w: base + b.fc1_w,
                fc1_b: base + b.fc1_b,
                fc2_w: base + b.fc2_w,
                fc2_b: base + b.fc2_b,
            })
            .collect();

        let lib = ctx.compile_library(VISION_SHADER)?;
        let p_ln = ctx.make_pipeline(&lib, "vis_layernorm_f16", false, None)?;
        let p_add = ctx.make_pipeline(&lib, "vis_add_f16", false, None)?;
        let p_gemm = ctx.make_pipeline(&lib, "vis_gemm_bias_f16", false, None)?;
        let p_qkv_rope = ctx.make_pipeline(&lib, "vis_qkv_rope_f16", false, None)?;
        let p_sdpa = ctx.make_pipeline(&lib, "vis_sdpa_f16", false, None)?;
        ctx.commit_residency();

        Ok(Self {
            cfg,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            last_encode_ms: 0.0,
            pos_embed_cpu,
            num_grid_per_side,
            arena,
            patch_w: base + patch_w_off,
            patch_b: base + patch_b_off,
            blocks,
            merger_norm_w: base + merger_norm_w_off,
            merger_norm_b: base + merger_norm_b_off,
            merger_fc1_w: base + merger_fc1_w_off,
            merger_fc1_b: base + merger_fc1_b_off,
            merger_fc2_w: base + merger_fc2_w_off,
            merger_fc2_b: base + merger_fc2_b_off,
            p_ln,
            p_add,
            p_gemm,
            p_qkv_rope,
            p_sdpa,
        })
    }

    /// Decode, smart-resize to multiples of `patch_size * spatial_merge_size` (32), normalize,
    /// pack patches in 2x2 merge order, and compute exact bilinear pos_embed + 2D RoPE tables.
    pub fn preprocess_image_bytes(
        &self,
        bytes: &[u8],
        max_pixels: usize,
    ) -> Result<PreprocessedImage, String> {
        let dyn_img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed decoding image bytes: {e}"))?;
        let orig_w = dyn_img.width() as usize;
        let orig_h = dyn_img.height() as usize;
        if orig_w == 0 || orig_h == 0 {
            return Err("Image has zero dimension".into());
        }

        let factor = self.cfg.patch_size * self.cfg.spatial_merge_size; // 32
        let mut h = ((orig_h + factor / 2) / factor).max(1) * factor;
        let mut w = ((orig_w + factor / 2) / factor).max(1) * factor;
        let max_px = max_pixels.max(factor * factor);
        let min_px = MIN_VISION_PIXELS.max(factor * factor);
        if h * w > max_px {
            let beta = ((orig_h * orig_w) as f64 / max_px as f64).sqrt();
            h = (((orig_h as f64 / beta) / factor as f64).floor() as usize).max(1) * factor;
            w = (((orig_w as f64 / beta) / factor as f64).floor() as usize).max(1) * factor;
        } else if h * w < min_px {
            let beta = (min_px as f64 / (orig_h * orig_w) as f64).sqrt();
            h = (((orig_h as f64 * beta) / factor as f64).ceil() as usize).max(1) * factor;
            w = (((orig_w as f64 * beta) / factor as f64).ceil() as usize).max(1) * factor;
        }

        let rgb = dyn_img
            .resize_exact(w as u32, h as u32, FilterType::CatmullRom)
            .to_rgb8();
        let raw = rgb.as_raw();

        let ps = self.cfg.patch_size;
        let ms = self.cfg.spatial_merge_size;
        let pt = self.cfg.temporal_patch_size;
        let grid_h = h / ps;
        let grid_w = w / ps;
        let merged_h = grid_h / ms;
        let merged_w = grid_w / ms;
        let n_patches = grid_h * grid_w;
        let n_merged = merged_h * merged_w;
        let flat_k = self.cfg.in_channels * pt * ps * ps;

        // Pack patches in spatial-merge order (by, bx, iy, ix) and layout (c, t, dy, dx)
        let mut patches_f16 = Vec::with_capacity(n_patches * flat_k);
        for by in 0..merged_h {
            for bx in 0..merged_w {
                for iy in 0..ms {
                    for ix in 0..ms {
                        let r0 = (by * ms + iy) * ps;
                        let c0 = (bx * ms + ix) * ps;
                        for ch in 0..3usize {
                            for _t in 0..pt {
                                for dy in 0..ps {
                                    let row_base = (r0 + dy) * w;
                                    for dx in 0..ps {
                                        let px = raw[(row_base + c0 + dx) * 3 + ch];
                                        let norm = (px as f32) * (2.0 / 255.0) - 1.0;
                                        patches_f16.push(f32_to_f16(norm));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Exact bilinear pos_embed interpolation over 48x48 learned grid, ordered in 2x2 merge order
        let d = self.cfg.hidden_size;
        let gside = self.num_grid_per_side;
        let mut pos_embed_f16 = Vec::with_capacity(n_patches * d);
        for by in 0..merged_h {
            for bx in 0..merged_w {
                for iy in 0..ms {
                    for ix in 0..ms {
                        let py = by * ms + iy;
                        let px = bx * ms + ix;
                        let hy = if grid_h > 1 {
                            (py as f32) * ((gside - 1) as f32) / ((grid_h - 1) as f32)
                        } else {
                            0.0
                        };
                        let wx = if grid_w > 1 {
                            (px as f32) * ((gside - 1) as f32) / ((grid_w - 1) as f32)
                        } else {
                            0.0
                        };
                        let hf = (hy.floor() as usize).min(gside - 1);
                        let hc = (hf + 1).min(gside - 1);
                        let dh = hy - hf as f32;
                        let wf = (wx.floor() as usize).min(gside - 1);
                        let wc = (wf + 1).min(gside - 1);
                        let dw = wx - wf as f32;

                        let w00 = (1.0 - dh) * (1.0 - dw);
                        let w01 = (1.0 - dh) * dw;
                        let w10 = dh * (1.0 - dw);
                        let w11 = dh * dw;

                        let r00 = (hf * gside + wf) * d;
                        let r01 = (hf * gside + wc) * d;
                        let r10 = (hc * gside + wf) * d;
                        let r11 = (hc * gside + wc) * d;
                        for j in 0..d {
                            let val = w00 * self.pos_embed_cpu[r00 + j]
                                + w01 * self.pos_embed_cpu[r01 + j]
                                + w10 * self.pos_embed_cpu[r10 + j]
                                + w11 * self.pos_embed_cpu[r11 + j];
                            pos_embed_f16.push(f32_to_f16(val));
                        }
                    }
                }
            }
        }

        // Exact 2D Vision RoPE tables: [n_patches, hd/2] cos & sin (first hd/4 = row, second hd/4 = col)
        let hd = self.cfg.hidden_size / self.cfg.num_heads; // 72
        let half_d = hd / 2; // 36
        let quarter_d = half_d / 2; // 18
        let mut inv_freq = Vec::with_capacity(quarter_d);
        for i in 0..quarter_d {
            inv_freq.push(1.0f32 / 10_000.0f32.powf((2 * i) as f32 / (half_d as f32)));
        }
        let mut cos = Vec::with_capacity(n_patches * half_d);
        let mut sin = Vec::with_capacity(n_patches * half_d);
        for by in 0..merged_h {
            for bx in 0..merged_w {
                for iy in 0..ms {
                    for ix in 0..ms {
                        let py = (by * ms + iy) as f32;
                        let px = (bx * ms + ix) as f32;
                        for &f in &inv_freq {
                            let a = py * f;
                            cos.push(a.cos());
                            sin.push(a.sin());
                        }
                        for &f in &inv_freq {
                            let a = px * f;
                            cos.push(a.cos());
                            sin.push(a.sin());
                        }
                    }
                }
            }
        }

        Ok(PreprocessedImage {
            grid_h,
            grid_w,
            merged_h,
            merged_w,
            n_patches,
            n_merged,
            patches_f16,
            pos_embed_f16,
            cos,
            sin,
        })
    }

    /// Run all 27 Metal 4 ViT layers + 2x2 PatchMerger in a single Metal 4 command buffer,
    /// returning `[img.n_merged * 2048]` FP32 visual embeddings ready for Qwen4 prefill!
    pub fn encode_image(
        &mut self,
        ctx: &mut Metal4Context,
        img: &PreprocessedImage,
    ) -> Result<Vec<f32>, String> {
        let t0 = Instant::now();
        let n = img.n_patches;
        let nm = img.n_merged;
        let h = self.cfg.hidden_size; // 1152
        let inter = self.cfg.intermediate_size; // 4304
        let nh = self.cfg.num_heads; // 16
        let hd = h / nh; // 72
        let half_d = hd / 2; // 36
        let flat_k = self.cfg.in_channels * self.cfg.temporal_patch_size * self.cfg.patch_size * self.cfg.patch_size;
        let merge_h = h * self.cfg.spatial_merge_size * self.cfg.spatial_merge_size; // 4608
        let out_h = self.cfg.out_hidden_size; // 2048

        // Allocate per-image scratch buffers (freed right after encoding — zero idle RAM!)
        let b_patch = ctx.alloc_shared(n * flat_k * 2)?;
        let b_pos = ctx.alloc_shared(n * h * 2)?;
        let b_cos = ctx.alloc_shared(n * half_d * 4)?;
        let b_sin = ctx.alloc_shared(n * half_d * 4)?;
        let b_x = ctx.alloc_shared(n * h * 2)?;
        let b_norm = ctx.alloc_shared(n * h * 2)?;
        let b_qkv = ctx.alloc_shared(n * 3 * h * 2)?;
        let b_q = ctx.alloc_shared(nh * n * hd * 2)?;
        let b_k = ctx.alloc_shared(nh * n * hd * 2)?;
        let b_v = ctx.alloc_shared(nh * n * hd * 2)?;
        let b_attn = ctx.alloc_shared(n * h * 2)?;
        let b_mlp = ctx.alloc_shared(n * inter * 2)?;
        let b_m1 = ctx.alloc_shared(nm * merge_h * 2)?;
        let b_out = ctx.alloc_shared(nm * out_h * 4)?;
        let b_args = ctx.alloc_shared(256 * 64)?;
        ctx.commit_residency();

        buf_slice_mut::<u16>(&b_patch, img.patches_f16.len()).copy_from_slice(&img.patches_f16);
        buf_slice_mut::<u16>(&b_pos, img.pos_embed_f16.len()).copy_from_slice(&img.pos_embed_f16);
        buf_slice_mut::<f32>(&b_cos, img.cos.len()).copy_from_slice(&img.cos);
        buf_slice_mut::<f32>(&b_sin, img.sin.len()).copy_from_slice(&img.sin);

        let args_base = b_args.contents().as_ptr() as *mut u8;
        let mut arg_slot = 0usize;
        let mut push_pod = |bytes: &[u8]| -> u64 {
            let off = (arg_slot * 64) as u64;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), args_base.add(arg_slot * 64), bytes.len());
            }
            arg_slot += 1;
            off
        };
        macro_rules! pod {
            ($v:expr) => {{
                let val = $v;
                let sl = unsafe {
                    std::slice::from_raw_parts(&val as *const _ as *const u8, std::mem::size_of_val(&val))
                };
                push_pod(sl)
            }};
        }

        let a_patch = pod!(VisGemmArgs { n: n as u32, m: h as u32, k: flat_k as u32, flags: 0 });
        let a_add = pod!((n * h) as u32);
        let a_ln = pod!(VisLnArgs { n: n as u32, d: h as u32, eps: 1e-6, _pad: 0 });
        let a_qkv = pod!(VisGemmArgs { n: n as u32, m: (3 * h) as u32, k: h as u32, flags: 0 });
        let a_rope = pod!(VisRopeArgs { n: n as u32, nh: nh as u32, hd: hd as u32, _pad: 0 });
        let a_sdpa = pod!(VisAttnArgs { n: n as u32, nh: nh as u32, hd: hd as u32, scale: (hd as f32).powf(-0.5) });
        let a_proj = pod!(VisGemmArgs { n: n as u32, m: h as u32, k: h as u32, flags: 2 }); // residual add!
        let a_fc1 = pod!(VisGemmArgs { n: n as u32, m: inter as u32, k: h as u32, flags: 1 }); // gelu_pytorch_tanh!
        let a_fc2 = pod!(VisGemmArgs { n: n as u32, m: h as u32, k: inter as u32, flags: 2 }); // residual add!
        let a_m1 = pod!(VisGemmArgs { n: nm as u32, m: merge_h as u32, k: merge_h as u32, flags: 1 }); // GELU
        let a_m2 = pod!(VisGemmArgs { n: nm as u32, m: out_h as u32, k: merge_h as u32, flags: 4 }); // f32 output

        let cb = ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("vision enc")?;

        // 0. Patch embed GEMM [N, 1536] @ [1152, 1536]^T + bias -> b_x[N, 1152]
        enc.setComputePipelineState(&self.p_gemm);
        ctx.bind_buf(&b_patch, 0, 0);
        ctx.bind_addr(self.patch_w, 1);
        ctx.bind_addr(self.patch_b, 2);
        ctx.bind_buf(&b_x, 0, 3);
        ctx.bind_buf(&b_args, a_patch, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((h + 31) / 32, (n + 31) / 32, 1),
            mtl_size(256, 1, 1),
        );
        ctx.barrier_dispatch(&enc);

        // 1. Add interpolated 2D pos_embed
        enc.setComputePipelineState(&self.p_add);
        ctx.bind_buf(&b_x, 0, 0);
        ctx.bind_buf(&b_pos, 0, 1);
        ctx.bind_buf(&b_args, a_add, 2);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((n * h + 255) / 256, 1, 1),
            mtl_size(256, 1, 1),
        );
        ctx.barrier_dispatch(&enc);

        // 2. All 27 ViT Transformer blocks in ONE Metal 4 command buffer!
        for blk in &self.blocks {
            // norm1
            enc.setComputePipelineState(&self.p_ln);
            ctx.bind_buf(&b_x, 0, 0);
            ctx.bind_addr(blk.norm1_w, 1);
            ctx.bind_addr(blk.norm1_b, 2);
            ctx.bind_buf(&b_norm, 0, 3);
            ctx.bind_buf(&b_args, a_ln, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            // qkv
            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(&b_norm, 0, 0);
            ctx.bind_addr(blk.qkv_w, 1);
            ctx.bind_addr(blk.qkv_b, 2);
            ctx.bind_buf(&b_qkv, 0, 3);
            ctx.bind_buf(&b_args, a_qkv, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((3 * h + 31) / 32, (n + 31) / 32, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            // split QKV + 2D RoPE
            enc.setComputePipelineState(&self.p_qkv_rope);
            ctx.bind_buf(&b_qkv, 0, 0);
            ctx.bind_buf(&b_cos, 0, 1);
            ctx.bind_buf(&b_sin, 0, 2);
            ctx.bind_buf(&b_q, 0, 3);
            ctx.bind_buf(&b_k, 0, 4);
            ctx.bind_buf(&b_v, 0, 5);
            ctx.bind_buf(&b_args, a_rope, 6);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(nh, n, 1), mtl_size(128, 1, 1));
            ctx.barrier_dispatch(&enc);

            // full bidirectional SDPA
            enc.setComputePipelineState(&self.p_sdpa);
            ctx.bind_buf(&b_q, 0, 0);
            ctx.bind_buf(&b_k, 0, 1);
            ctx.bind_buf(&b_v, 0, 2);
            ctx.bind_buf(&b_attn, 0, 3);
            ctx.bind_buf(&b_args, a_sdpa, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((n + 7) / 8, nh, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            // attn proj + residual into b_x
            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(&b_attn, 0, 0);
            ctx.bind_addr(blk.proj_w, 1);
            ctx.bind_addr(blk.proj_b, 2);
            ctx.bind_buf(&b_x, 0, 3);
            ctx.bind_buf(&b_args, a_proj, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((h + 31) / 32, (n + 31) / 32, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            // norm2
            enc.setComputePipelineState(&self.p_ln);
            ctx.bind_buf(&b_x, 0, 0);
            ctx.bind_addr(blk.norm2_w, 1);
            ctx.bind_addr(blk.norm2_b, 2);
            ctx.bind_buf(&b_norm, 0, 3);
            ctx.bind_buf(&b_args, a_ln, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            // mlp fc1 + gelu_pytorch_tanh
            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(&b_norm, 0, 0);
            ctx.bind_addr(blk.fc1_w, 1);
            ctx.bind_addr(blk.fc1_b, 2);
            ctx.bind_buf(&b_mlp, 0, 3);
            ctx.bind_buf(&b_args, a_fc1, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((inter + 31) / 32, (n + 31) / 32, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            // mlp fc2 + residual into b_x
            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(&b_mlp, 0, 0);
            ctx.bind_addr(blk.fc2_w, 1);
            ctx.bind_addr(blk.fc2_b, 2);
            ctx.bind_buf(&b_x, 0, 3);
            ctx.bind_buf(&b_args, a_fc2, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((h + 31) / 32, (n + 31) / 32, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);
        }

        // 3. PatchMerger: LayerNorm(1152) -> zero-copy reshape [nm, 4608] -> fc1+GELU -> fc2 -> f32 [nm, 2048]
        enc.setComputePipelineState(&self.p_ln);
        ctx.bind_buf(&b_x, 0, 0);
        ctx.bind_addr(self.merger_norm_w, 1);
        ctx.bind_addr(self.merger_norm_b, 2);
        ctx.bind_buf(&b_norm, 0, 3);
        ctx.bind_buf(&b_args, a_ln, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.p_gemm);
        ctx.bind_buf(&b_norm, 0, 0);
        ctx.bind_addr(self.merger_fc1_w, 1);
        ctx.bind_addr(self.merger_fc1_b, 2);
        ctx.bind_buf(&b_m1, 0, 3);
        ctx.bind_buf(&b_args, a_m1, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((merge_h + 31) / 32, (nm + 31) / 32, 1),
            mtl_size(256, 1, 1),
        );
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.p_gemm);
        ctx.bind_buf(&b_m1, 0, 0);
        ctx.bind_addr(self.merger_fc2_w, 1);
        ctx.bind_addr(self.merger_fc2_b, 2);
        ctx.bind_buf(&b_out, 0, 3);
        ctx.bind_buf(&b_args, a_m2, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((out_h + 31) / 32, (nm + 31) / 32, 1),
            mtl_size(256, 1, 1),
        );

        enc.endEncoding();
        ctx.submit_and_wait4(&cb)?;
        self.last_encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let result = buf_slice::<f32>(&b_out, nm * out_h).to_vec();
        for buf in [
            &b_patch, &b_pos, &b_cos, &b_sin, &b_x, &b_norm, &b_qkv, &b_q, &b_k, &b_v, &b_attn,
            &b_mlp, &b_m1, &b_out, &b_args,
        ] {
            ctx.remove_from_residency(buf);
        }
        ctx.commit_residency();
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_metal4_shaders_compile_and_match_fp32_reference() {
        let mut ctx = Metal4Context::new().expect("Metal 4 context");
        let lib = ctx
            .compile_library(VISION_SHADER)
            .expect("vision.metal compile failed");
        let p_ln = ctx.make_pipeline(&lib, "vis_layernorm_f16", false, None).unwrap();
        let p_gemm = ctx.make_pipeline(&lib, "vis_gemm_bias_f16", false, None).unwrap();
        let p_rope = ctx.make_pipeline(&lib, "vis_qkv_rope_f16", false, None).unwrap();
        let p_sdpa = ctx.make_pipeline(&lib, "vis_sdpa_f16", false, None).unwrap();

        // Test LayerNorm + GEMM+GELU + QKV RoPE + SDPA against exact FP32 CPU reference!
        let n = 12usize;
        let d = 72usize;
        let nh = 1usize;
        let hd = 72usize;
        let x: Vec<f32> = (0..n * d).map(|i| ((i as f32 * 0.17).sin()) * 0.8).collect();
        let w: Vec<f32> = (0..d).map(|i| 0.8 + ((i as f32 * 0.05).cos()) * 0.2).collect();
        let b: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.11).sin()) * 0.1).collect();

        // CPU LayerNorm
        let mut ref_ln = vec![0.0f32; n * d];
        for r in 0..n {
            let row = &x[r * d..(r + 1) * d];
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + 1e-6).sqrt();
            for j in 0..d {
                ref_ln[r * d + j] = (row[j] - mean) * inv * w[j] + b[j];
            }
        }

        // GEMM [12, 72] @ [40, 72]^T + bias + gelu_pytorch_tanh -> f32
        let m = 40usize;
        let gw: Vec<f32> = (0..m * d).map(|i| ((i as f32 * 0.09).cos()) * 0.25).collect();
        let gb: Vec<f32> = (0..m).map(|i| ((i as f32 * 0.13).sin()) * 0.1).collect();
        let mut ref_gemm = vec![0.0f32; n * m];
        for r in 0..n {
            for c in 0..m {
                let mut acc = gb[c];
                for k in 0..d {
                    acc += ref_ln[r * d + k] * gw[c * d + k];
                }
                let inner = 0.7978845608f32 * (acc + 0.044715 * acc * acc * acc);
                ref_gemm[r * m + c] = 0.5 * acc * (1.0 + inner.tanh());
            }
        }

        let to_f16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|&z| f32_to_f16(z)).collect() };
        let b_x = ctx.alloc_shared(n * d * 2).unwrap();
        let b_w = ctx.alloc_shared(d * 2).unwrap();
        let b_b = ctx.alloc_shared(d * 2).unwrap();
        let b_ln = ctx.alloc_shared(n * d * 2).unwrap();
        let b_gw = ctx.alloc_shared(m * d * 2).unwrap();
        let b_gb = ctx.alloc_shared(m * 2).unwrap();
        let b_gy = ctx.alloc_shared(n * m * 4).unwrap();
        let b_ln_a = ctx.alloc_shared(64).unwrap();
        let b_g_a = ctx.alloc_shared(64).unwrap();

        // Also test SDPA with identity RoPE (cos=1, sin=0)
        let qkv_f32: Vec<f32> = (0..n * 3 * hd).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let b_qkv = ctx.alloc_shared(n * 3 * hd * 2).unwrap();
        let b_cos = ctx.alloc_shared(n * (hd / 2) * 4).unwrap();
        let b_sin = ctx.alloc_shared(n * (hd / 2) * 4).unwrap();
        let b_q = ctx.alloc_shared(n * hd * 2).unwrap();
        let b_k = ctx.alloc_shared(n * hd * 2).unwrap();
        let b_v = ctx.alloc_shared(n * hd * 2).unwrap();
        let b_ao = ctx.alloc_shared(n * hd * 2).unwrap();
        let b_ra = ctx.alloc_shared(64).unwrap();
        let b_aa = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();

        buf_slice_mut::<u16>(&b_x, n * d).copy_from_slice(&to_f16(&x));
        buf_slice_mut::<u16>(&b_w, d).copy_from_slice(&to_f16(&w));
        buf_slice_mut::<u16>(&b_b, d).copy_from_slice(&to_f16(&b));
        buf_slice_mut::<u16>(&b_gw, m * d).copy_from_slice(&to_f16(&gw));
        buf_slice_mut::<u16>(&b_gb, m).copy_from_slice(&to_f16(&gb));
        buf_slice_mut::<VisLnArgs>(&b_ln_a, 1)[0] = VisLnArgs { n: n as u32, d: d as u32, eps: 1e-6, _pad: 0 };
        buf_slice_mut::<VisGemmArgs>(&b_g_a, 1)[0] = VisGemmArgs { n: n as u32, m: m as u32, k: d as u32, flags: 1 | 4 };
        buf_slice_mut::<u16>(&b_qkv, n * 3 * hd).copy_from_slice(&to_f16(&qkv_f32));
        buf_slice_mut::<f32>(&b_cos, n * (hd / 2)).fill(1.0);
        buf_slice_mut::<f32>(&b_sin, n * (hd / 2)).fill(0.0);
        buf_slice_mut::<VisRopeArgs>(&b_ra, 1)[0] = VisRopeArgs { n: n as u32, nh: nh as u32, hd: hd as u32, _pad: 0 };
        buf_slice_mut::<VisAttnArgs>(&b_aa, 1)[0] = VisAttnArgs { n: n as u32, nh: nh as u32, hd: hd as u32, scale: (hd as f32).powf(-0.5) };

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_ln);
        ctx.bind_buf(&b_x, 0, 0);
        ctx.bind_buf(&b_w, 0, 1);
        ctx.bind_buf(&b_b, 0, 2);
        ctx.bind_buf(&b_ln, 0, 3);
        ctx.bind_buf(&b_ln_a, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_gemm);
        ctx.bind_buf(&b_ln, 0, 0);
        ctx.bind_buf(&b_gw, 0, 1);
        ctx.bind_buf(&b_gb, 0, 2);
        ctx.bind_buf(&b_gy, 0, 3);
        ctx.bind_buf(&b_g_a, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((m + 31) / 32, (n + 31) / 32, 1),
            mtl_size(256, 1, 1),
        );
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_rope);
        ctx.bind_buf(&b_qkv, 0, 0);
        ctx.bind_buf(&b_cos, 0, 1);
        ctx.bind_buf(&b_sin, 0, 2);
        ctx.bind_buf(&b_q, 0, 3);
        ctx.bind_buf(&b_k, 0, 4);
        ctx.bind_buf(&b_v, 0, 5);
        ctx.bind_buf(&b_ra, 0, 6);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(nh, n, 1), mtl_size(128, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_sdpa);
        ctx.bind_buf(&b_q, 0, 0);
        ctx.bind_buf(&b_k, 0, 1);
        ctx.bind_buf(&b_v, 0, 2);
        ctx.bind_buf(&b_ao, 0, 3);
        ctx.bind_buf(&b_aa, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((n + 7) / 8, nh, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let got_gemm = buf_slice::<f32>(&b_gy, n * m);
        let max_err = got_gemm
            .iter()
            .zip(ref_gemm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "vis_gemm_bias_f16+gelu max_err={max_err}");

        // CPU reference SDPA
        let scale = (hd as f32).powf(-0.5);
        let got_ao = buf_slice::<u16>(&b_ao, n * hd);
        let mut sdpa_err = 0.0f32;
        for t in 0..n {
            let mut scores = vec![0.0f32; n];
            let mut mx = f32::NEG_INFINITY;
            for s in 0..n {
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot += qkv_f32[t * 3 * hd + j] * qkv_f32[s * 3 * hd + hd + j];
                }
                scores[s] = dot * scale;
                mx = mx.max(scores[s]);
            }
            let exps: Vec<f32> = scores.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for j in 0..hd {
                let mut out_v = 0.0f32;
                for s in 0..n {
                    out_v += (exps[s] / sum) * qkv_f32[s * 3 * hd + 2 * hd + j];
                }
                let got_v = f16_to_f32(got_ao[t * hd + j]);
                sdpa_err = sdpa_err.max((got_v - out_v).abs());
            }
        }
        assert!(sdpa_err < 5e-3, "vis_sdpa_f16 max_err={sdpa_err}");
    }

    #[test]
    fn vision_real_weights_smoke_check() {
        let Some(vpath) = discover_qwen4_vision_path(Path::new("/nonexistent")) else {
            return;
        };
        let mut ctx = Metal4Context::new().expect("metal4");
        let mut enc = Qwen4VisionEncoder::load(&mut ctx, &vpath).expect("load vision");
        // Build 64x64 solid red PNG using image crate
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([255, 0, 0]));
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        let pp = enc.preprocess_image_bytes(&buf.into_inner(), DEFAULT_VISION_MAX_PIXELS).unwrap();
        let out = enc.encode_image(&mut ctx, &pp).unwrap();
        let nan_c = out.iter().filter(|x| x.is_nan()).count();
        let inf_c = out.iter().filter(|x| x.is_infinite()).count();
        let min_v = out.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let n0: f32 = out[..2048].iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!(
            "REAL VISION OUT: len={} ({}x{}) nan={} inf={} min={:.4} max={:.4} norm0={:.4} ms={:.1} first8={:?}",
            out.len(), pp.merged_h, pp.merged_w, nan_c, inf_c, min_v, max_v, n0, enc.last_encode_ms, &out[..8]
        );
        assert_eq!(nan_c, 0, "vision output contains NaN");
        assert_eq!(inf_c, 0, "vision output contains Inf");
        assert!(n0 > 0.1 && n0 < 100.0, "unexpected vision norm0={n0}");
    }

    /// Spock witness (`specs/sinter_weights_and_vision_safety.spock`): verifies zero-panic
    /// safetensors header and `data_offsets` bounds containment.
    #[test]
    fn vision_safetensors_rejects_malformed_and_oob_offsets() {
        let dir = std::env::temp_dir().join(format!("sinter-vision-bounds-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let write_st = |name: &str, hdr: &str, payload: &[u8]| -> PathBuf {
            let p = dir.join(name);
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            bytes.extend_from_slice(hdr.as_bytes());
            bytes.extend_from_slice(payload);
            std::fs::write(&p, bytes).expect("write test safetensors");
            p
        };

        // 1. Reversed offsets [16, 4] must return Err, not panic on underflow.
        let rev = write_st(
            "reversed.safetensors",
            r#"{"visual.w":{"dtype":"F16","shape":[2],"data_offsets":[16,4]}}"#,
            &[0u8; 32],
        );
        assert!(scan_vision_tensors(&rev).is_err(), "reversed offsets must fail closed");

        // 2. Out-of-bounds end offset [0, 9999] must return Err, not allocate huge buffer.
        let oob = write_st(
            "oob.safetensors",
            r#"{"visual.w":{"dtype":"F16","shape":[2],"data_offsets":[0,9999]}}"#,
            &[0u8; 8],
        );
        assert!(scan_vision_tensors(&oob).is_err(), "OOB offsets must fail closed");

        // 3. Non-integer offset ["bad", 4] and short array [0] must return Err, not unwrap-panic.
        let bad_ty = write_st(
            "badtype.safetensors",
            r#"{"visual.w":{"dtype":"F16","shape":[2],"data_offsets":["bad",4]}}"#,
            &[0u8; 8],
        );
        assert!(scan_vision_tensors(&bad_ty).is_err(), "non-integer offsets must fail closed");

        let short_arr = write_st(
            "short.safetensors",
            r#"{"visual.w":{"dtype":"F16","shape":[2],"data_offsets":[0]}}"#,
            &[0u8; 8],
        );
        assert!(scan_vision_tensors(&short_arr).is_err(), "short offset array must fail closed");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
