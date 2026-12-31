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
use crate::model_spec::{LlmVisionSpec, VisionProjectorStageSpec};

const VISION_SHADER: &str = include_str!("../shaders/vision.metal");

/// Default max image pixels for local Vision encoders (`1024 * 1024`).
pub const DEFAULT_VISION_MAX_PIXELS: usize = 1024 * 1024;
pub const MIN_VISION_PIXELS: usize = 64 * 64;

/// Backwards-compatible alias so existing Qwen4 callers continue working seamlessly.
pub type Qwen4VisionEncoder = VisionEncoder;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionPatchLayout {
    /// Qwen4 convention: `(channel, temporal, dy, dx)`.
    CTHW,
    /// Muse Glimmer / video-ViT convention: `(temporal, channel, dy, dx)`.
    TCHW,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionPatchOrder {
    /// Qwen4 convention: patches pre-ordered in `(merge_size x merge_size)` spatial blocks.
    MergedBlocks,
    /// Standard row-major `(gy, gx)` order before the ViT; merge happens after `ln_post`.
    RowMajor,
}

// universal-law:stateless(immutable vision spatial merge layout config)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionMergeMode {
    /// Qwen4 `[nm, merge_size^2, D]` flattened -> `[nm, merge_size^2 * D]`.
    SpatialFirst,
    /// Muse Glimmer `pixel_shuffle`: `[nm, merge_size^2, D].permute(0, 2, 1)` -> `[nm, D * merge_size^2]`.
    ChannelFirst,
    /// No spatial merge (`merge_size == 1`).
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionActivation {
    None,
    GeluTanh,
    GeluExact,
    Silu,
}

impl VisionActivation {
    pub fn parse(raw: &str, default: Self) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" => default,
            "none" | "identity" => Self::None,
            "gelu_tanh" | "gelu_pytorch_tanh" => Self::GeluTanh,
            "gelu" | "gelu_exact" => Self::GeluExact,
            "silu" | "swish" => Self::Silu,
            _ => default,
        }
    }

    pub fn gemm_flag(self) -> u32 {
        match self {
            Self::None => 0,
            Self::GeluTanh => 1,
            Self::GeluExact => 8,
            Self::Silu => 16,
        }
    }
}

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
    /// Final embedding dimension fed into the LLM backbone.
    pub out_hidden_size: usize,
    pub image_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    /// When true, wrap expanded image token runs with `[vision_start_token_id, image_token_id * N, vision_end_token_id]`.
    pub wrap_on_expand: bool,
    /// Placeholder string emitted by chat templates for each image part.
    pub image_placeholder: String,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub patch_layout: VisionPatchLayout,
    pub patch_order: VisionPatchOrder,
    pub pos_embed_align_corners: bool,
    pub pos_embed_swap_hw: bool,
    pub rope_swap_hw: bool,
    pub rope_pos_offset: u32,
    pub rope_theta: f32,
    pub layer_norm_eps: f32,
    pub mlp_activation: VisionActivation,
    pub has_ln_pre: bool,
    pub has_ln_post: bool,
    pub window_size: usize,
    /// True at index `l` when layer `l` uses `window_attention`, false for `full_attention`.
    pub layer_is_window: Vec<bool>,
    pub merge_mode: VisionMergeMode,
    pub post_projector_rmsnorm: bool,
    pub post_projector_rmsnorm_eps: f32,
    pub split_qkv: bool,
    pub prefix: Option<String>,
    pub layers_prefix: Option<String>,
    pub spec_override: Option<LlmVisionSpec>,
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
            wrap_on_expand: false,
            image_placeholder: "<|vision_start|><|image_pad|><|vision_end|>".to_string(),
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            patch_layout: VisionPatchLayout::CTHW,
            patch_order: VisionPatchOrder::MergedBlocks,
            pos_embed_align_corners: true,
            pos_embed_swap_hw: false,
            rope_swap_hw: false,
            rope_pos_offset: 0,
            rope_theta: 10_000.0,
            layer_norm_eps: 1e-6,
            mlp_activation: VisionActivation::GeluTanh,
            has_ln_pre: false,
            has_ln_post: false,
            window_size: 0,
            layer_is_window: Vec::new(),
            merge_mode: VisionMergeMode::SpatialFirst,
            post_projector_rmsnorm: false,
            post_projector_rmsnorm_eps: 1e-6,
            split_qkv: false,
            prefix: None,
            layers_prefix: None,
            spec_override: None,
        }
    }
}

fn lookup_added_token_id(dir: &Path, token_str: &str) -> Option<u32> {
    let raw = std::fs::read_to_string(dir.join("tokenizer.json")).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    for tok in v.get("added_tokens")?.as_array()? {
        if tok.get("content").and_then(|c| c.as_str()) == Some(token_str) {
            if let Some(id) = tok.get("id").and_then(|x| x.as_u64()) {
                return Some(id as u32);
            }
        }
    }
    None
}

impl VisionConfig {
    #[allow(dead_code)]
    pub fn from_model_dir(dir: &Path) -> Self {
        let spec_vis = crate::model_spec::lookup_llm_spec_for_dir(dir).and_then(|s| s.vision);
        Self::resolve_for_model_dir(dir, spec_vis.as_ref())
    }

    pub fn resolve_for_model_dir(dir: &Path, spec: Option<&LlmVisionSpec>) -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                let u_opt = |obj: &Value, k: &str| -> Option<usize> {
                    obj.get(k).and_then(|x| x.as_u64()).map(|x| x as usize)
                };
                let f_opt = |obj: &Value, k: &str| -> Option<f32> {
                    obj.get(k).and_then(|x| x.as_f64()).map(|x| x as f32)
                };

                if let Some(id) = u_opt(&v, "image_token_id") {
                    cfg.image_token_id = id as u32;
                }
                if let Some(id) = u_opt(&v, "vision_start_token_id").or_else(|| u_opt(&v, "image_start_token_id")) {
                    cfg.vision_start_token_id = id as u32;
                }
                if let Some(id) = u_opt(&v, "vision_end_token_id").or_else(|| u_opt(&v, "image_end_token_id")) {
                    cfg.vision_end_token_id = id as u32;
                }

                let text_hidden = v
                    .get("text_config")
                    .and_then(|tc| u_opt(tc, "hidden_size"));
                let text_rms_eps = v
                    .get("text_config")
                    .and_then(|tc| f_opt(tc, "rms_norm_eps"));

                if let Some(vc) = v.get("vision_config") {
                    let vmt = vc
                        .get("model_type")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let is_muse = vmt.contains("muse_glimmer")
                        || vc.get("use_ij_pos_encoding").and_then(|b| b.as_bool()).unwrap_or(false)
                        || v.get("projector_hidden_size").is_some();

                    cfg.depth = u_opt(vc, "depth")
                        .or_else(|| u_opt(vc, "num_hidden_layers"))
                        .unwrap_or(cfg.depth);
                    cfg.hidden_size = u_opt(vc, "hidden_size").unwrap_or(cfg.hidden_size);
                    cfg.intermediate_size = u_opt(vc, "intermediate_size").unwrap_or(cfg.intermediate_size);
                    cfg.num_heads = u_opt(vc, "num_heads")
                        .or_else(|| u_opt(vc, "num_attention_heads"))
                        .unwrap_or(cfg.num_heads);
                    cfg.patch_size = u_opt(vc, "patch_size").unwrap_or(cfg.patch_size);
                    cfg.temporal_patch_size = u_opt(vc, "temporal_patch_size")
                        .or_else(|| u_opt(vc, "patch_temporal"))
                        .unwrap_or(cfg.temporal_patch_size);
                    cfg.spatial_merge_size = u_opt(vc, "spatial_merge_size")
                        .or_else(|| u_opt(vc, "merge_size"))
                        .unwrap_or(cfg.spatial_merge_size);
                    cfg.in_channels = u_opt(vc, "in_channels").unwrap_or(cfg.in_channels);
                    cfg.num_position_embeddings = u_opt(vc, "num_position_embeddings")
                        .or_else(|| {
                            let ph = u_opt(vc, "pos_emb_height")?;
                            let pw = u_opt(vc, "pos_emb_width").unwrap_or(ph);
                            Some(ph * pw)
                        })
                        .or_else(|| u_opt(vc, "max_position_embeddings"))
                        .unwrap_or(cfg.num_position_embeddings);
                    cfg.out_hidden_size = u_opt(vc, "out_hidden_size")
                        .or(text_hidden)
                        .unwrap_or(cfg.out_hidden_size);
                    if let Some(eps) = f_opt(vc, "layer_norm_eps") {
                        cfg.layer_norm_eps = eps;
                    }
                    if let Some(act) = vc.get("hidden_act").and_then(|x| x.as_str()) {
                        cfg.mlp_activation = VisionActivation::parse(act, cfg.mlp_activation);
                    }
                    if let Some(theta) = vc
                        .get("rope_parameters")
                        .and_then(|rp| f_opt(rp, "rope_theta"))
                        .or_else(|| f_opt(vc, "rope_theta"))
                    {
                        cfg.rope_theta = theta;
                    }
                    if let Some(lt) = vc.get("layer_types").and_then(|x| x.as_array()) {
                        cfg.layer_is_window = lt
                            .iter()
                            .map(|x| {
                                x.as_str()
                                    .map(|s| s.eq_ignore_ascii_case("window_attention"))
                                    .unwrap_or(false)
                            })
                            .collect();
                    }

                    // Apply auto-detected defaults for Muse-Glimmer-style ViTs (overridable by [llm.vision]!)
                    if is_muse {
                        cfg.patch_layout = VisionPatchLayout::TCHW;
                        cfg.patch_order = VisionPatchOrder::RowMajor;
                        cfg.pos_embed_align_corners = false;
                        cfg.pos_embed_swap_hw = true;
                        cfg.rope_swap_hw = true;
                        cfg.rope_pos_offset = 1;
                        cfg.has_ln_pre = true;
                        cfg.has_ln_post = true;
                        cfg.split_qkv = true;
                        cfg.merge_mode = VisionMergeMode::ChannelFirst;
                        cfg.post_projector_rmsnorm = true;
                        cfg.post_projector_rmsnorm_eps = text_rms_eps.unwrap_or(1e-6);
                        let ph = u_opt(vc, "pos_emb_height").unwrap_or(32);
                        cfg.window_size = ph * cfg.patch_size;
                        cfg.wrap_on_expand = true;
                        cfg.image_placeholder = "<|patch|>".to_string();
                        if let Some(id) = lookup_added_token_id(dir, "<|image_start|>") {
                            cfg.vision_start_token_id = id;
                        }
                        if let Some(id) = lookup_added_token_id(dir, "<|image_end|>") {
                            cfg.vision_end_token_id = id;
                        }
                        if let Some(th) = text_hidden {
                            cfg.out_hidden_size = th;
                        }
                    }
                }
            }
        }

        // Apply declarative user `[llm.vision]` overrides (highest precedence — no PR needed!).
        if let Some(s) = spec {
            cfg.spec_override = Some(s.clone());
            if let Some(v) = s.depth { cfg.depth = v; }
            if let Some(v) = s.hidden_size { cfg.hidden_size = v; }
            if let Some(v) = s.intermediate_size { cfg.intermediate_size = v; }
            if let Some(v) = s.num_heads { cfg.num_heads = v; }
            if let Some(v) = s.patch_size { cfg.patch_size = v; }
            if let Some(v) = s.temporal_patch_size { cfg.temporal_patch_size = v; }
            if let Some(v) = s.merge_size { cfg.spatial_merge_size = v; }
            if let Some(v) = s.in_channels { cfg.in_channels = v; }
            if let Some(v) = s.out_hidden_size { cfg.out_hidden_size = v; }
            if let Some(v) = s.image_mean { cfg.image_mean = v; }
            if let Some(v) = s.image_std { cfg.image_std = v; }
            if let Some(ref pl) = s.patch_layout {
                cfg.patch_layout = if pl.eq_ignore_ascii_case("t_c_h_w") {
                    VisionPatchLayout::TCHW
                } else {
                    VisionPatchLayout::CTHW
                };
            }
            if let Some(ref po) = s.patch_order {
                cfg.patch_order = if po.eq_ignore_ascii_case("row_major") {
                    VisionPatchOrder::RowMajor
                } else {
                    VisionPatchOrder::MergedBlocks
                };
            }
            if let Some(v) = s.pos_embed_align_corners { cfg.pos_embed_align_corners = v; }
            if let Some(v) = s.pos_embed_swap_hw { cfg.pos_embed_swap_hw = v; }
            if let Some(v) = s.rope_swap_hw { cfg.rope_swap_hw = v; }
            if let Some(v) = s.rope_pos_offset { cfg.rope_pos_offset = v; }
            if let Some(v) = s.rope_theta { cfg.rope_theta = v; }
            if let Some(ref ql) = s.qkv_layout {
                cfg.split_qkv = ql.eq_ignore_ascii_case("split");
            }
            if let Some(v) = s.layer_norm_eps { cfg.layer_norm_eps = v; }
            if let Some(ref act) = s.mlp_activation {
                cfg.mlp_activation = VisionActivation::parse(act, cfg.mlp_activation);
            }
            if let Some(v) = s.has_ln_pre { cfg.has_ln_pre = v; }
            if let Some(v) = s.has_ln_post { cfg.has_ln_post = v; }
            if let Some(v) = s.window_size { cfg.window_size = v; }
            if !s.layer_types.is_empty() {
                cfg.layer_is_window = s
                    .layer_types
                    .iter()
                    .map(|x| x.eq_ignore_ascii_case("window_attention"))
                    .collect();
            }
            if let Some(ref mm) = s.merge_mode {
                cfg.merge_mode = match mm.trim().to_ascii_lowercase().as_str() {
                    "channel_first" => VisionMergeMode::ChannelFirst,
                    "none" => VisionMergeMode::None,
                    _ => VisionMergeMode::SpatialFirst,
                };
            }
            if let Some(v) = s.post_projector_rmsnorm { cfg.post_projector_rmsnorm = v; }
            if let Some(v) = s.post_projector_rmsnorm_eps { cfg.post_projector_rmsnorm_eps = v; }
            if let Some(ref ph) = s.image_placeholder {
                if !ph.is_empty() {
                    cfg.image_placeholder = ph.clone();
                }
            }
            if let Some(ref tok) = s.image_token {
                if let Some(id) = lookup_added_token_id(dir, tok) {
                    cfg.image_token_id = id;
                }
            }
            if let Some(ref tok) = s.image_start_token {
                if let Some(id) = lookup_added_token_id(dir, tok) {
                    cfg.vision_start_token_id = id;
                }
            }
            if let Some(ref tok) = s.image_end_token {
                if let Some(id) = lookup_added_token_id(dir, tok) {
                    cfg.vision_end_token_id = id;
                }
            }
            if let Some(id) = s.image_token_id { cfg.image_token_id = id; }
            if let Some(id) = s.image_start_token_id { cfg.vision_start_token_id = id; }
            if let Some(id) = s.image_end_token_id { cfg.vision_end_token_id = id; }
            if let Some(w) = s.wrap_on_expand { cfg.wrap_on_expand = w; }
            if let Some(ref p) = s.prefix {
                if !p.trim().is_empty() {
                    cfg.prefix = Some(p.trim().trim_end_matches('.').to_string());
                }
            }
            if let Some(ref lp) = s.layers_prefix {
                if !lp.trim().is_empty() {
                    cfg.layers_prefix = Some(lp.trim().trim_end_matches('.').to_string());
                }
            }
        }

        if cfg.layer_is_window.len() != cfg.depth {
            cfg.layer_is_window.resize(cfg.depth, false);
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
        return sign | 0x7BFF;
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

#[repr(C)]
#[derive(Clone, Copy)]
struct VisGatherArgs {
    n: u32,
    d: u32,
    m2: u32,
    _pad: u32,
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

#[derive(Clone, Copy)]
struct ProjectorStageGpu {
    w: u64,
    b: u64,
    in_dim: usize,
    out_dim: usize,
    act_flag: u32,
}

#[derive(Clone)]
struct TensorLoc {
    file: PathBuf,
    data_start: u64,
    offset: u64,
    len: usize,
    dtype: String,
    shape: Vec<usize>,
}

fn is_vision_or_projector_key(k: &str, extra_prefixes: &[String]) -> bool {
    if k.starts_with("language_model.") || k.starts_with("model.layers.") {
        return false;
    }
    if k.contains("visual")
        || k.contains("vision_tower")
        || k.contains("vision_adapter")
        || k.contains("vision_projection")
        || k.contains("multi_modal_projector")
        || k.contains("mm_projector")
        || k.contains("merger")
    {
        return true;
    }
    extra_prefixes.iter().any(|p| !p.is_empty() && k.starts_with(p.as_str()))
}

fn scan_vision_tensors_with_spec(
    path: &Path,
    spec: Option<&LlmVisionSpec>,
) -> Result<HashMap<String, TensorLoc>, String> {
    let mut extra_prefixes: Vec<String> = Vec::new();
    if let Some(s) = spec {
        if let Some(ref p) = s.prefix {
            extra_prefixes.push(format!("{}.", p.trim().trim_end_matches('.')));
        }
        for st in &s.projector_layers {
            extra_prefixes.push(st.weight.clone());
            if let Some(ref b) = st.bias {
                if !b.is_empty() {
                    extra_prefixes.push(b.clone());
                }
            }
        }
    }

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
                        if is_vision_or_projector_key(k, &extra_prefixes) {
                            if let Some(fname) = f.as_str() {
                                seen.insert(path.join(fname));
                            }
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

    let custom_prefix = spec
        .and_then(|s| s.prefix.as_deref())
        .map(|s| format!("{}.", s.trim().trim_end_matches('.')))
        .filter(|s| s.len() > 1);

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
                if k == "__metadata__" || !is_vision_or_projector_key(k, &extra_prefixes) {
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
                let loc = TensorLoc {
                    file: fpath.clone(),
                    data_start,
                    offset: s,
                    len,
                    dtype,
                    shape,
                };
                // Store raw full key (for exact user projector_layers references) AND stripped tower key.
                map.insert(k.clone(), loc.clone());
                let stripped = custom_prefix
                    .as_deref()
                    .and_then(|cp| k.strip_prefix(cp))
                    .or_else(|| k.strip_prefix("vision_tower."))
                    .or_else(|| k.strip_prefix("model.visual."))
                    .or_else(|| k.strip_prefix("visual."));
                if let Some(rest) = stripped {
                    map.entry(rest.to_string()).or_insert(loc);
                }
            }
        }
    }
    if map.is_empty() {
        return Err(format!("No vision_tower/visual tensors found in {}", path.display()));
    }
    Ok(map)
}

fn scan_vision_tensors(path: &Path) -> Result<HashMap<String, TensorLoc>, String> {
    scan_vision_tensors_with_spec(path, None)
}

fn read_raw_bytes(loc: &TensorLoc, name: &str) -> Result<Vec<u8>, String> {
    let f = File::open(&loc.file).map_err(|e| format!("open {}: {e}", loc.file.display()))?;
    let mut raw = vec![0u8; loc.len];
    f.read_exact_at(&mut raw, loc.data_start + loc.offset)
        .map_err(|e| format!("read {name}: {e}"))?;
    Ok(raw)
}

fn read_tensor_f32(map: &HashMap<String, TensorLoc>, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
    let loc = map
        .get(name)
        .ok_or_else(|| format!("Missing vision tensor `{name}`"))?;
    let raw = read_raw_bytes(loc, name)?;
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

/// Read a 2D linear weight matrix `[out_rows, in_cols]` transparently supporting BOTH
/// unquantized (`BF16`/`F16`/`F32`) AND MLX affine quantized (`U32` 4-bit or 8-bit + `scales` + `biases`).
fn read_linear_weight_f32(
    map: &HashMap<String, TensorLoc>,
    weight_key: &str,
    expected_in_cols: Option<usize>,
) -> Result<(Vec<f32>, usize, usize), String> {
    let loc = map
        .get(weight_key)
        .ok_or_else(|| format!("Missing vision linear weight `{weight_key}`"))?;
    if loc.dtype != "U32" {
        let (vals, shape) = read_tensor_f32(map, weight_key)?;
        if shape.len() != 2 {
            return Err(format!("Expected 2D weight `{weight_key}`, got shape {shape:?}"));
        }
        return Ok((vals, shape[0], shape[1]));
    }

    // MLX quantized weight: `{stem}.weight` (U32) + `{stem}.scales` + `{stem}.biases`
    let stem = weight_key.strip_suffix(".weight").unwrap_or(weight_key);
    let scales_key = format!("{stem}.scales");
    let biases_key = format!("{stem}.biases");
    let (scales, s_shape) = read_tensor_f32(map, &scales_key)?;
    let (biases, _) = if map.contains_key(&biases_key) {
        read_tensor_f32(map, &biases_key)?
    } else {
        (vec![0.0f32; scales.len()], s_shape.clone())
    };
    if loc.shape.len() != 2 || s_shape.len() != 2 || loc.shape[0] != s_shape[0] {
        return Err(format!(
            "Invalid MLX quantized vision shapes for `{weight_key}`: w={:?} scales={:?}",
            loc.shape, s_shape
        ));
    }
    let out_rows = loc.shape[0];
    let packed_cols = loc.shape[1];
    let n_groups = s_shape[1];
    if n_groups == 0 || packed_cols == 0 {
        return Err(format!("Zero dimension in quantized vision weight `{weight_key}`"));
    }

    // Resolve exact bits (4 or 8) from `expected_in_cols` when known, else infer standard group_size (32/64/128).
    let (bits, in_cols) = if let Some(exp_k) = expected_in_cols {
        if packed_cols * 8 == exp_k {
            (4usize, exp_k)
        } else if packed_cols * 4 == exp_k {
            (8usize, exp_k)
        } else {
            return Err(format!(
                "Quantized vision `{weight_key}` packed_cols={packed_cols} cannot unpack to expected in_cols={exp_k}"
            ));
        }
    } else {
        // Infer bits from common group_size = 32, 64, 128
        let k4 = packed_cols * 8;
        let k8 = packed_cols * 4;
        if k4 % n_groups == 0 && matches!(k4 / n_groups, 32 | 64 | 128) {
            (4usize, k4)
        } else if k8 % n_groups == 0 && matches!(k8 / n_groups, 32 | 64 | 128) {
            (8usize, k8)
        } else {
            return Err(format!(
                "Cannot infer bit-width for `{weight_key}` (packed_cols={packed_cols}, n_groups={n_groups})"
            ));
        }
    };
    let group_size = in_cols / n_groups;
    let raw = read_raw_bytes(loc, weight_key)?;
    let mut out = vec![0.0f32; out_rows * in_cols];
    let vals_per_u32 = 32 / bits;
    let mask = (1u32 << bits) - 1;

    for r in 0..out_rows {
        let s_row = &scales[r * n_groups..(r + 1) * n_groups];
        let b_row = &biases[r * n_groups..(r + 1) * n_groups];
        let dst_row = &mut out[r * in_cols..(r + 1) * in_cols];
        for pw in 0..packed_cols {
            let off = (r * packed_cols + pw) * 4;
            let word = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            let col0 = pw * vals_per_u32;
            for j in 0..vals_per_u32 {
                let c = col0 + j;
                let g = c / group_size;
                let q = ((word >> (j * bits)) & mask) as f32;
                dst_row[c] = q * s_row[g] + b_row[g];
            }
        }
    }
    Ok((out, out_rows, in_cols))
}

/// Auto-discover Qwen4 vision tower weights inside `model_dir` or in the local HF cache.
pub fn discover_qwen4_vision_path(model_dir: &Path) -> Option<PathBuf> {
    if model_dir.join("model-vision.safetensors").is_file() {
        return Some(model_dir.to_path_buf());
    }
    if scan_vision_tensors(model_dir).is_ok() {
        return Some(model_dir.to_path_buf());
    }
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

/// Generic vision tower discovery for any model family (honors `[llm.vision].vision_dir` if set).
pub fn discover_vision_path(model_dir: &Path, spec: Option<&LlmVisionSpec>) -> Option<PathBuf> {
    if let Some(s) = spec {
        if !s.enabled {
            return None;
        }
        if let Some(ref custom_dir) = s.vision_dir {
            let p = PathBuf::from(custom_dir);
            if p.exists() {
                return Some(p);
            }
        }
    }
    if model_dir.join("model-vision.safetensors").is_file() {
        return Some(model_dir.to_path_buf());
    }
    if scan_vision_tensors_with_spec(model_dir, spec).is_ok() {
        return Some(model_dir.to_path_buf());
    }
    None
}

/// Decode standard or URL-safe base64 (with or without `=` padding and ignoring whitespace).
fn decode_base64_flexible(raw: &str) -> Result<Vec<u8>, base64::DecodeError> {
    let cleaned: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.contains('-') || cleaned.contains('_') {
        base64::engine::general_purpose::URL_SAFE
            .decode(cleaned.as_bytes())
            .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(cleaned.as_bytes()))
    } else {
        base64::engine::general_purpose::STANDARD
            .decode(cleaned.as_bytes())
            .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(cleaned.as_bytes()))
    }
}

fn decode_percent_encoded_path(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| raw.to_string())
}

/// Decode an OpenAI `image_url.url` (`data:image/...;base64,...`, `file://...`, local path, or `http(s)://...`)
/// or Anthropic raw base64 string into raw encoded image bytes.
pub fn decode_image_source(spec: &str) -> Result<Vec<u8>, String> {
    let s = spec.trim();
    if let Some(rest) = s.strip_prefix("data:") {
        let Some((_meta, b64)) = rest.split_once(",") else {
            return Err("Invalid data: URI for image (missing comma)".into());
        };
        return decode_base64_flexible(b64)
            .map_err(|e| format!("Failed decoding base64 image data URI: {e}"));
    }
    if let Some(raw_path) = s.strip_prefix("file://") {
        let path_str = raw_path.strip_prefix("localhost").unwrap_or(raw_path);
        let decoded = decode_percent_encoded_path(path_str);
        return std::fs::read(&decoded)
            .map_err(|e| format!("Failed reading image file `{decoded}`: {e}"));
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
    if s.starts_with("/api/") || s.starts_with("./") || s.starts_with("../") {
        return Err(format!(
            "Unresolved relative image path `{s}` does not exist on the Sinter host; resolve to an inline data: URI before sending"
        ));
    }
    decode_base64_flexible(s)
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
    pub window_index: Option<Vec<u32>>,
    pub reverse_index: Option<Vec<u32>>,
    pub win_bounds: Vec<[u32; 2]>,
    pub full_bounds: Vec<[u32; 2]>,
    pub shuffle_index: Vec<u32>,
}

pub struct VisionEncoder {
    pub cfg: VisionConfig,
    pub total_weight_bytes: usize,
    pub load_seconds: f64,
    pub last_encode_ms: f64,

    pos_embed_cpu: Vec<f32>,
    num_grid_per_side: usize,

    #[allow(dead_code)]
    arena: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    zero_bias: u64,
    patch_w: u64,
    patch_b: u64,
    ln_pre_w: u64,
    ln_pre_b: u64,
    ln_post_w: u64,
    ln_post_b: u64,
    blocks: Vec<VisBlockAddrs>,
    merger_norm_w: u64,
    merger_norm_b: u64,
    projector_stages: Vec<ProjectorStageGpu>,

    p_ln: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_add: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qkv_rope: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_win: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gather: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_shuffle_cf: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rmsnorm_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl VisionEncoder {
    pub fn load(ctx: &mut Metal4Context, vision_path: &Path) -> Result<Self, String> {
        let spec_vis = crate::model_spec::lookup_llm_spec_for_dir(vision_path).and_then(|s| s.vision);
        Self::load_with_spec(ctx, vision_path, spec_vis.as_ref())
    }

    pub fn load_with_spec(
        ctx: &mut Metal4Context,
        vision_path: &Path,
        spec: Option<&LlmVisionSpec>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let mut cfg = VisionConfig::resolve_for_model_dir(vision_path, spec);
        let tensors = scan_vision_tensors_with_spec(vision_path, spec)?;
        let ws = spec.map(|s| &s.weights);

        let mut staging: Vec<u8> = Vec::with_capacity(512 * 1024 * 1024);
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

        // Shared zero bias buffer large enough for any hidden/intermediate/projector width.
        let max_zero_len = cfg
            .hidden_size
            .max(cfg.intermediate_size)
            .max(cfg.out_hidden_size)
            .max(cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size)
            .max(16_384);
        let zero_bias_off = push_f16(&mut staging, &vec![0.0f32; max_zero_len]);

        // Resolve patch embedding weight & optional bias
        let patch_w_key = ws
            .and_then(|w| w.patch_weight.as_deref())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                if tensors.contains_key("patch_embed.proj.weight") {
                    Some("patch_embed.proj.weight".to_string())
                } else if tensors.contains_key("patch_embedder.patch_embedding.weight") {
                    Some("patch_embedder.patch_embedding.weight".to_string())
                } else {
                    None
                }
            })
            .ok_or_else(|| "Missing vision patch embedding weight (set [llm.vision.weights].patch_weight)".to_string())?;

        let patch_w_off = {
            let (raw_w, shape) = read_tensor_f32(&tensors, &patch_w_key)?;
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
                                    let dst_idx = match cfg.patch_layout {
                                        VisionPatchLayout::CTHW => ((((oc * c_in + c) * pt + t) * ph + y) * pw) + x,
                                        VisionPatchLayout::TCHW => ((((oc * pt + t) * c_in + c) * ph + y) * pw) + x,
                                    };
                                    reordered[dst_idx] = raw_w[src_idx];
                                }
                            }
                        }
                    }
                }
                push_f16(&mut staging, &reordered)
            } else if shape == vec![out_c, c_in, pt, ph, pw]
                || shape == vec![out_c, pt, c_in, ph, pw]
                || shape == vec![out_c, flat_k]
            {
                push_f16(&mut staging, &raw_w)
            } else {
                return Err(format!("Unexpected `{patch_w_key}` shape {shape:?} (expected [{out_c}, {flat_k}])"));
            }
        };

        let patch_b_off = match ws.and_then(|w| w.patch_bias.as_deref()) {
            Some("") => zero_bias_off,
            Some(k) => push_tensor(&mut staging, k)?,
            None => {
                if tensors.contains_key("patch_embed.proj.bias") {
                    push_tensor(&mut staging, "patch_embed.proj.bias")?
                } else {
                    zero_bias_off
                }
            }
        };

        // Positional embedding table
        let pos_key = ws
            .and_then(|w| w.pos_embed.as_deref())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                if tensors.contains_key("pos_embed.weight") {
                    Some("pos_embed.weight".to_string())
                } else if tensors.contains_key("patch_embedder.position_embedding_table.weight") {
                    Some("patch_embedder.position_embedding_table.weight".to_string())
                } else {
                    None
                }
            })
            .ok_or_else(|| "Missing vision positional embedding table (set [llm.vision.weights].pos_embed)".to_string())?;
        let (pos_embed_cpu, pos_shape) = read_tensor_f32(&tensors, &pos_key)?;
        if pos_shape.len() != 2 || pos_shape[1] != cfg.hidden_size {
            return Err(format!("Unexpected `{pos_key}` shape {pos_shape:?}"));
        }
        let num_grid_per_side = (pos_shape[0] as f64).sqrt().round() as usize;
        if num_grid_per_side * num_grid_per_side != pos_shape[0] {
            return Err(format!("pos_embed rows {} not a perfect square", pos_shape[0]));
        }

        // Optional ln_pre / ln_post
        let ln_pre_stem = ws.and_then(|w| w.ln_pre.as_deref()).unwrap_or("ln_pre");
        let (ln_pre_w_off, ln_pre_b_off) = if cfg.has_ln_pre || tensors.contains_key(&format!("{ln_pre_stem}.weight")) {
            cfg.has_ln_pre = true;
            (
                push_tensor(&mut staging, &format!("{ln_pre_stem}.weight"))?,
                push_tensor(&mut staging, &format!("{ln_pre_stem}.bias"))?,
            )
        } else {
            (0, 0)
        };
        let ln_post_stem = ws.and_then(|w| w.ln_post.as_deref()).unwrap_or("ln_post");
        let (ln_post_w_off, ln_post_b_off) = if cfg.has_ln_post || tensors.contains_key(&format!("{ln_post_stem}.weight")) {
            cfg.has_ln_post = true;
            (
                push_tensor(&mut staging, &format!("{ln_post_stem}.weight"))?,
                push_tensor(&mut staging, &format!("{ln_post_stem}.bias"))?,
            )
        } else {
            (0, 0)
        };

        // Per-layer container & tensor names (auto-detect blocks vs layers, fused qkv vs split q/k/v)
        let layers_prefix = cfg.layers_prefix.clone().unwrap_or_else(|| {
            if tensors.contains_key("blocks.0.norm1.weight") {
                "blocks".to_string()
            } else {
                "layers".to_string()
            }
        });
        let norm1_stem = ws.and_then(|w| w.norm1.as_deref()).unwrap_or("norm1");
        let norm2_stem = ws.and_then(|w| w.norm2.as_deref()).unwrap_or("norm2");
        let qkv_stem = ws.and_then(|w| w.qkv_proj.as_deref()).unwrap_or("attn.qkv");
        let q_stem = ws.and_then(|w| w.q_proj.as_deref()).unwrap_or("attn.q_proj");
        let k_stem = ws.and_then(|w| w.k_proj.as_deref()).unwrap_or("attn.k_proj");
        let v_stem = ws.and_then(|w| w.v_proj.as_deref()).unwrap_or("attn.v_proj");
        let o_stem = ws.and_then(|w| w.o_proj.as_deref()).unwrap_or("attn.proj");
        let fc1_stem = ws.and_then(|w| w.fc1.as_deref()).unwrap_or_else(|| {
            if tensors.contains_key(&format!("{layers_prefix}.0.mlp.linear_fc1.weight")) {
                "mlp.linear_fc1"
            } else {
                "mlp.fc1"
            }
        });
        let fc2_stem = ws.and_then(|w| w.fc2.as_deref()).unwrap_or_else(|| {
            if tensors.contains_key(&format!("{layers_prefix}.0.mlp.linear_fc2.weight")) {
                "mlp.linear_fc2"
            } else {
                "mlp.fc2"
            }
        });

        let split_qkv = cfg.split_qkv
            || !tensors.contains_key(&format!("{layers_prefix}.0.{qkv_stem}.weight"));

        let push_opt_bias = |buf: &mut Vec<u8>, key: &str, expect_len: usize| -> Result<u64, String> {
            if tensors.contains_key(key) {
                push_tensor(buf, key)
            } else if expect_len <= max_zero_len {
                Ok(zero_bias_off)
            } else {
                Ok(push_f16(buf, &vec![0.0f32; expect_len]))
            }
        };

        let mut block_offs = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            let p = format!("{layers_prefix}.{l}");
            let (qkv_w_off, qkv_b_off) = if split_qkv {
                let (qw, qr, _) = read_linear_weight_f32(&tensors, &format!("{p}.{q_stem}.weight"), Some(cfg.hidden_size))?;
                let (kw, kr, _) = read_linear_weight_f32(&tensors, &format!("{p}.{k_stem}.weight"), Some(cfg.hidden_size))?;
                let (vw, vr, _) = read_linear_weight_f32(&tensors, &format!("{p}.{v_stem}.weight"), Some(cfg.hidden_size))?;
                let mut cat_w = Vec::with_capacity(qw.len() + kw.len() + vw.len());
                cat_w.extend_from_slice(&qw);
                cat_w.extend_from_slice(&kw);
                cat_w.extend_from_slice(&vw);

                let qb = if tensors.contains_key(&format!("{p}.{q_stem}.bias")) {
                    read_tensor_f32(&tensors, &format!("{p}.{q_stem}.bias"))?.0
                } else {
                    vec![0.0f32; qr]
                };
                let kb = if tensors.contains_key(&format!("{p}.{k_stem}.bias")) {
                    read_tensor_f32(&tensors, &format!("{p}.{k_stem}.bias"))?.0
                } else {
                    vec![0.0f32; kr]
                };
                let vb = if tensors.contains_key(&format!("{p}.{v_stem}.bias")) {
                    read_tensor_f32(&tensors, &format!("{p}.{v_stem}.bias"))?.0
                } else {
                    vec![0.0f32; vr]
                };
                let mut cat_b = Vec::with_capacity(qb.len() + kb.len() + vb.len());
                cat_b.extend_from_slice(&qb);
                cat_b.extend_from_slice(&kb);
                cat_b.extend_from_slice(&vb);
                (push_f16(&mut staging, &cat_w), push_f16(&mut staging, &cat_b))
            } else {
                let (w, _, _) = read_linear_weight_f32(&tensors, &format!("{p}.{qkv_stem}.weight"), Some(cfg.hidden_size))?;
                let b_off = push_opt_bias(&mut staging, &format!("{p}.{qkv_stem}.bias"), 3 * cfg.hidden_size)?;
                (push_f16(&mut staging, &w), b_off)
            };

            let (proj_w, _, _) = read_linear_weight_f32(&tensors, &format!("{p}.{o_stem}.weight"), Some(cfg.hidden_size))?;
            let (fc1_w, _, _) = read_linear_weight_f32(&tensors, &format!("{p}.{fc1_stem}.weight"), Some(cfg.hidden_size))?;
            let (fc2_w, _, _) = read_linear_weight_f32(&tensors, &format!("{p}.{fc2_stem}.weight"), Some(cfg.intermediate_size))?;

            block_offs.push(VisBlockAddrs {
                norm1_w: push_tensor(&mut staging, &format!("{p}.{norm1_stem}.weight"))?,
                norm1_b: push_tensor(&mut staging, &format!("{p}.{norm1_stem}.bias"))?,
                qkv_w: qkv_w_off,
                qkv_b: qkv_b_off,
                proj_w: push_f16(&mut staging, &proj_w),
                proj_b: push_opt_bias(&mut staging, &format!("{p}.{o_stem}.bias"), cfg.hidden_size)?,
                norm2_w: push_tensor(&mut staging, &format!("{p}.{norm2_stem}.weight"))?,
                norm2_b: push_tensor(&mut staging, &format!("{p}.{norm2_stem}.bias"))?,
                fc1_w: push_f16(&mut staging, &fc1_w),
                fc1_b: push_opt_bias(&mut staging, &format!("{p}.{fc1_stem}.bias"), cfg.intermediate_size)?,
                fc2_w: push_f16(&mut staging, &fc2_w),
                fc2_b: push_opt_bias(&mut staging, &format!("{p}.{fc2_stem}.bias"), cfg.hidden_size)?,
            });
        }

        // Optional merger pre-MLP LayerNorm (Qwen4 `merger.norm`)
        let merger_norm_stem = ws.and_then(|w| w.merger_norm.as_deref()).unwrap_or("merger.norm");
        let (merger_norm_w_off, merger_norm_b_off) =
            if tensors.contains_key(&format!("{merger_norm_stem}.weight")) {
                (
                    push_tensor(&mut staging, &format!("{merger_norm_stem}.weight"))?,
                    push_tensor(&mut staging, &format!("{merger_norm_stem}.bias"))?,
                )
            } else {
                (0, 0)
            };

        // Declarative projector chain: use user `[llm.vision.projector_layers]` when supplied,
        // else auto-detect Muse-Glimmer (`vision_adapter` + `vision_projection`) or Qwen4 (`merger`).
        let stage_specs: Vec<VisionProjectorStageSpec> = if let Some(s) = spec.filter(|s| !s.projector_layers.is_empty()) {
            s.projector_layers.clone()
        } else if tensors.contains_key("vision_adapter.fc1.weight") && tensors.contains_key("vision_projection.weight") {
            vec![
                VisionProjectorStageSpec {
                    weight: "vision_adapter.fc1.weight".into(),
                    bias: None,
                    activation: "gelu".into(),
                },
                VisionProjectorStageSpec {
                    weight: "vision_adapter.fc2.weight".into(),
                    bias: None,
                    activation: "gelu".into(),
                },
                VisionProjectorStageSpec {
                    weight: "vision_projection.weight".into(),
                    bias: None,
                    activation: "none".into(),
                },
            ]
        } else {
            vec![
                VisionProjectorStageSpec {
                    weight: "merger.linear_fc1.weight".into(),
                    bias: Some("merger.linear_fc1.bias".into()),
                    activation: "gelu_tanh".into(),
                },
                VisionProjectorStageSpec {
                    weight: "merger.linear_fc2.weight".into(),
                    bias: Some("merger.linear_fc2.bias".into()),
                    activation: "none".into(),
                },
            ]
        };

        let mut projector_offs = Vec::with_capacity(stage_specs.len());
        let mut expected_in = cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size;
        if cfg.merge_mode == VisionMergeMode::None {
            expected_in = cfg.hidden_size;
        }
        for st in &stage_specs {
            let (w, out_dim, in_dim) = read_linear_weight_f32(&tensors, &st.weight, Some(expected_in))?;
            let b_off = match st.bias.as_deref() {
                Some("") | None => zero_bias_off,
                Some(bk) => push_opt_bias(&mut staging, bk, out_dim)?,
            };
            let act_flag = VisionActivation::parse(&st.activation, VisionActivation::None).gemm_flag();
            projector_offs.push(ProjectorStageGpu {
                w: push_f16(&mut staging, &w),
                b: b_off,
                in_dim,
                out_dim,
                act_flag,
            });
            expected_in = out_dim;
        }
        if let Some(last) = projector_offs.last() {
            cfg.out_hidden_size = last.out_dim;
        }

        let total_weight_bytes = staging.len();
        let arena = ctx.alloc_private(total_weight_bytes)?;
        // Use an untracked staging buffer for the one-shot queue3 blit so the multi-GB staging
        // allocation is never pinned in `ctx.residency_set` for the lifetime of the model.
        let stage_buf = ctx.alloc_shared_untracked(total_weight_bytes)?;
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
        let projector_stages: Vec<ProjectorStageGpu> = projector_offs
            .into_iter()
            .map(|p| ProjectorStageGpu {
                w: base + p.w,
                b: base + p.b,
                in_dim: p.in_dim,
                out_dim: p.out_dim,
                act_flag: p.act_flag,
            })
            .collect();

        let lib = ctx.compile_library(VISION_SHADER)?;
        let p_ln = ctx.make_pipeline(&lib, "vis_layernorm_f16", false, None)?;
        let p_add = ctx.make_pipeline(&lib, "vis_add_f16", false, None)?;
        let p_gemm = ctx.make_pipeline(&lib, "vis_gemm_bias_f16", false, None)?;
        let p_qkv_rope = ctx.make_pipeline(&lib, "vis_qkv_rope_f16", false, None)?;
        let p_sdpa_win = ctx.make_pipeline(&lib, "vis_sdpa_window_f16", false, None)?;
        let p_gather = ctx.make_pipeline(&lib, "vis_gather_rows_f16", false, None)?;
        let p_shuffle_cf = ctx.make_pipeline(&lib, "vis_pixel_shuffle_cf_f16", false, None)?;
        let p_rmsnorm_f32 = ctx.make_pipeline(&lib, "vis_rmsnorm_f32_inplace", false, None)?;
        ctx.commit_residency();

        Ok(Self {
            cfg,
            total_weight_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            last_encode_ms: 0.0,
            pos_embed_cpu,
            num_grid_per_side,
            arena,
            zero_bias: base + zero_bias_off,
            patch_w: base + patch_w_off,
            patch_b: base + patch_b_off,
            ln_pre_w: if ln_pre_w_off != 0 { base + ln_pre_w_off } else { 0 },
            ln_pre_b: if ln_pre_b_off != 0 { base + ln_pre_b_off } else { 0 },
            ln_post_w: if ln_post_w_off != 0 { base + ln_post_w_off } else { 0 },
            ln_post_b: if ln_post_b_off != 0 { base + ln_post_b_off } else { 0 },
            blocks,
            merger_norm_w: if merger_norm_w_off != 0 { base + merger_norm_w_off } else { 0 },
            merger_norm_b: if merger_norm_b_off != 0 { base + merger_norm_b_off } else { 0 },
            projector_stages,
            p_ln,
            p_add,
            p_gemm,
            p_qkv_rope,
            p_sdpa_win,
            p_gather,
            p_shuffle_cf,
            p_rmsnorm_f32,
        })
    }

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

        let ps = self.cfg.patch_size;
        let ms = if self.cfg.merge_mode == VisionMergeMode::None {
            1
        } else {
            self.cfg.spatial_merge_size.max(1)
        };
        let pt = self.cfg.temporal_patch_size.max(1);
        let factor = ps * ms;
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
            .resize_exact(w as u32, h as u32, FilterType::Lanczos3)
            .to_rgb8();
        let raw = rgb.as_raw();

        let grid_h = h / ps;
        let grid_w = w / ps;
        let merged_h = grid_h / ms;
        let merged_w = grid_w / ms;
        let n_patches = grid_h * grid_w;
        let n_merged = merged_h * merged_w;
        let flat_k = self.cfg.in_channels * pt * ps * ps;

        // Build ordered patch coordinate list `(py, px)` according to `patch_order`.
        let mut coords: Vec<(usize, usize)> = Vec::with_capacity(n_patches);
        match self.cfg.patch_order {
            VisionPatchOrder::MergedBlocks => {
                for by in 0..merged_h {
                    for bx in 0..merged_w {
                        for iy in 0..ms {
                            for ix in 0..ms {
                                coords.push((by * ms + iy, bx * ms + ix));
                            }
                        }
                    }
                }
            }
            VisionPatchOrder::RowMajor => {
                for py in 0..grid_h {
                    for px in 0..grid_w {
                        coords.push((py, px));
                    }
                }
            }
        }

        // Pack pixels into patches according to `patch_layout` + `(image_mean, image_std)`.
        let mean = self.cfg.image_mean;
        let inv_std = [1.0 / self.cfg.image_std[0], 1.0 / self.cfg.image_std[1], 1.0 / self.cfg.image_std[2]];
        let mut patches_f16 = Vec::with_capacity(n_patches * flat_k);
        for &(py, px) in &coords {
            let r0 = py * ps;
            let c0 = px * ps;
            match self.cfg.patch_layout {
                VisionPatchLayout::CTHW => {
                    for ch in 0..3usize {
                        for _t in 0..pt {
                            for dy in 0..ps {
                                let row_base = (r0 + dy) * w;
                                for dx in 0..ps {
                                    let v = raw[(row_base + c0 + dx) * 3 + ch] as f32 / 255.0;
                                    patches_f16.push(f32_to_f16((v - mean[ch]) * inv_std[ch]));
                                }
                            }
                        }
                    }
                }
                VisionPatchLayout::TCHW => {
                    for _t in 0..pt {
                        for ch in 0..3usize {
                            for dy in 0..ps {
                                let row_base = (r0 + dy) * w;
                                for dx in 0..ps {
                                    let v = raw[(row_base + c0 + dx) * 3 + ch] as f32 / 255.0;
                                    patches_f16.push(f32_to_f16((v - mean[ch]) * inv_std[ch]));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Exact bilinear pos_embed interpolation supporting both `align_corners=true` (Qwen4)
        // and `align_corners=false, padding_mode="zeros"` (Muse Glimmer `F.grid_sample`).
        let d = self.cfg.hidden_size;
        let gside = self.num_grid_per_side;
        let mut pos_embed_f16 = Vec::with_capacity(n_patches * d);
        for &(py, px) in &coords {
            let (hy, wx) = if self.cfg.pos_embed_align_corners {
                let y = if grid_h > 1 {
                    (py as f32) * ((gside - 1) as f32) / ((grid_h - 1) as f32)
                } else {
                    0.0
                };
                let x = if grid_w > 1 {
                    (px as f32) * ((gside - 1) as f32) / ((grid_w - 1) as f32)
                } else {
                    0.0
                };
                (y, x)
            } else {
                let y = (py as f32 + 0.5) * (gside as f32 / grid_h as f32) - 0.5;
                let x = (px as f32 + 0.5) * (gside as f32 / grid_w as f32) - 0.5;
                (y, x)
            };
            let (u_row, u_col) = if self.cfg.pos_embed_swap_hw { (wx, hy) } else { (hy, wx) };
            let rf = u_row.floor() as isize;
            let cf = u_col.floor() as isize;
            let dr = u_row - rf as f32;
            let dc = u_col - cf as f32;
            let taps = [
                (rf, cf, (1.0 - dr) * (1.0 - dc)),
                (rf, cf + 1, (1.0 - dr) * dc),
                (rf + 1, cf, dr * (1.0 - dc)),
                (rf + 1, cf + 1, dr * dc),
            ];
            let g_isize = gside as isize;
            for j in 0..d {
                let mut val = 0.0f32;
                for &(tr, tc, wt) in &taps {
                    if self.cfg.pos_embed_align_corners {
                        let rr = tr.clamp(0, g_isize - 1) as usize;
                        let cc = tc.clamp(0, g_isize - 1) as usize;
                        val += wt * self.pos_embed_cpu[(rr * gside + cc) * d + j];
                    } else if tr >= 0 && tr < g_isize && tc >= 0 && tc < g_isize {
                        val += wt * self.pos_embed_cpu[(tr as usize * gside + tc as usize) * d + j];
                    }
                }
                pos_embed_f16.push(f32_to_f16(val));
            }
        }

        // Window partitioning (for models with `window_attention` layers & `window_size > 0`)
        let has_any_window = self.cfg.window_size > 0 && self.cfg.layer_is_window.iter().any(|&w| w);
        let (window_index, reverse_index, win_bounds, rope_coords) = if has_any_window && self.cfg.patch_order == VisionPatchOrder::RowMajor {
            let win_p = (self.cfg.window_size / ps).max(1);
            let mut w_idx: Vec<u32> = Vec::with_capacity(n_patches);
            let mut w_bounds: Vec<[u32; 2]> = vec![[0, n_patches as u32]; n_patches];
            for wy in (0..grid_h).step_by(win_p) {
                let wy_end = (wy + win_p).min(grid_h);
                for wx in (0..grid_w).step_by(win_p) {
                    let wx_end = (wx + win_p).min(grid_w);
                    let start = w_idx.len() as u32;
                    for r in wy..wy_end {
                        for c in wx..wx_end {
                            w_idx.push((r * grid_w + c) as u32);
                        }
                    }
                    let end = w_idx.len() as u32;
                    for p in start..end {
                        w_bounds[p as usize] = [start, end];
                    }
                }
            }
            let mut rev = vec![0u32; n_patches];
            for (new_i, &orig_i) in w_idx.iter().enumerate() {
                rev[orig_i as usize] = new_i as u32;
            }
            let r_coords: Vec<(usize, usize)> = w_idx.iter().map(|&oi| coords[oi as usize]).collect();
            (Some(w_idx), Some(rev), w_bounds, r_coords)
        } else {
            (None, None, vec![[0, n_patches as u32]; n_patches], coords.clone())
        };
        let full_bounds = vec![[0, n_patches as u32]; n_patches];

        // 2D axial Vision RoPE tables `[n_patches, hd/2]`
        let hd = self.cfg.hidden_size / self.cfg.num_heads;
        let half_d = hd / 2;
        let quarter_d = half_d / 2;
        let mut inv_freq = Vec::with_capacity(quarter_d);
        for i in 0..quarter_d {
            inv_freq.push(1.0f32 / self.cfg.rope_theta.powf((2 * i) as f32 / (half_d as f32)));
        }
        let mut cos = Vec::with_capacity(n_patches * half_d);
        let mut sin = Vec::with_capacity(n_patches * half_d);
        let off = self.cfg.rope_pos_offset as f32;
        for &(py, px) in &rope_coords {
            let (c0, c1) = if self.cfg.rope_swap_hw {
                (px as f32 + off, py as f32 + off)
            } else {
                (py as f32 + off, px as f32 + off)
            };
            for &f in &inv_freq {
                let a = c0 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
            for &f in &inv_freq {
                let a = c1 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }

        // Spatial merge shuffle index (groups each `ms x ms` spatial block in row-major order)
        let mut shuffle_index = Vec::with_capacity(n_patches);
        for by in 0..merged_h {
            for bx in 0..merged_w {
                for iy in 0..ms {
                    for ix in 0..ms {
                        shuffle_index.push(((by * ms + iy) * grid_w + (bx * ms + ix)) as u32);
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
            window_index,
            reverse_index,
            win_bounds,
            full_bounds,
            shuffle_index,
        })
    }

    /// Run all ViT layers + spatial merge + declarative projector stages in ONE Metal 4 command buffer,
    /// returning `[img.n_merged * self.cfg.out_hidden_size]` FP32 visual embeddings ready for LLM prefill!
    pub fn encode_image(
        &mut self,
        ctx: &mut Metal4Context,
        img: &PreprocessedImage,
    ) -> Result<Vec<f32>, String> {
        let t0 = Instant::now();
        let n = img.n_patches;
        let nm = img.n_merged;
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let nh = self.cfg.num_heads;
        let hd = h / nh;
        let half_d = hd / 2;
        let flat_k = self.cfg.in_channels * self.cfg.temporal_patch_size * self.cfg.patch_size * self.cfg.patch_size;
        let ms = if self.cfg.merge_mode == VisionMergeMode::None {
            1
        } else {
            self.cfg.spatial_merge_size.max(1)
        };
        let merge_h = h * ms * ms;
        let out_h = self.cfg.out_hidden_size;
        let max_proj_dim = self
            .projector_stages
            .iter()
            .map(|s| s.in_dim.max(s.out_dim))
            .max()
            .unwrap_or(merge_h)
            .max(merge_h);

        let b_patch = ctx.alloc_shared(n * flat_k * 2)?;
        let b_pos = ctx.alloc_shared(n * h * 2)?;
        let b_cos = ctx.alloc_shared(n * half_d * 4)?;
        let b_sin = ctx.alloc_shared(n * half_d * 4)?;
        let b_x = ctx.alloc_shared(n * h * 2)?;
        let b_x2 = ctx.alloc_shared(n * h * 2)?;
        let b_norm = ctx.alloc_shared(n * h * 2)?;
        let b_qkv = ctx.alloc_shared(n * 3 * h * 2)?;
        let b_q = ctx.alloc_shared(nh * n * hd * 2)?;
        let b_k = ctx.alloc_shared(nh * n * hd * 2)?;
        let b_v = ctx.alloc_shared(nh * n * hd * 2)?;
        let b_attn = ctx.alloc_shared(n * h * 2)?;
        let b_mlp = ctx.alloc_shared(n * inter * 2)?;
        let b_win_idx = ctx.alloc_shared(n * 4)?;
        let b_rev_idx = ctx.alloc_shared(n * 4)?;
        let b_shuf_idx = ctx.alloc_shared(n * 4)?;
        let b_win_bounds = ctx.alloc_shared(n * 8)?;
        let b_full_bounds = ctx.alloc_shared(n * 8)?;
        let b_proj_a = ctx.alloc_shared(nm * max_proj_dim * 2)?;
        let b_proj_b = ctx.alloc_shared(nm * max_proj_dim * 2)?;
        let b_out = ctx.alloc_shared(nm * out_h * 4)?;
        let b_args = ctx.alloc_shared(256 * 64)?;
        ctx.commit_residency();

        buf_slice_mut::<u16>(&b_patch, img.patches_f16.len()).copy_from_slice(&img.patches_f16);
        buf_slice_mut::<u16>(&b_pos, img.pos_embed_f16.len()).copy_from_slice(&img.pos_embed_f16);
        buf_slice_mut::<f32>(&b_cos, img.cos.len()).copy_from_slice(&img.cos);
        buf_slice_mut::<f32>(&b_sin, img.sin.len()).copy_from_slice(&img.sin);
        if let Some(ref wi) = img.window_index {
            buf_slice_mut::<u32>(&b_win_idx, wi.len()).copy_from_slice(wi);
        }
        if let Some(ref ri) = img.reverse_index {
            buf_slice_mut::<u32>(&b_rev_idx, ri.len()).copy_from_slice(ri);
        }
        buf_slice_mut::<u32>(&b_shuf_idx, img.shuffle_index.len()).copy_from_slice(&img.shuffle_index);
        buf_slice_mut::<[u32; 2]>(&b_win_bounds, img.win_bounds.len()).copy_from_slice(&img.win_bounds);
        buf_slice_mut::<[u32; 2]>(&b_full_bounds, img.full_bounds.len()).copy_from_slice(&img.full_bounds);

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
        let a_ln = pod!(VisLnArgs { n: n as u32, d: h as u32, eps: self.cfg.layer_norm_eps, _pad: 0 });
        let a_qkv = pod!(VisGemmArgs { n: n as u32, m: (3 * h) as u32, k: h as u32, flags: 0 });
        let a_rope = pod!(VisRopeArgs { n: n as u32, nh: nh as u32, hd: hd as u32, _pad: 0 });
        let a_sdpa = pod!(VisAttnArgs { n: n as u32, nh: nh as u32, hd: hd as u32, scale: (hd as f32).powf(-0.5) });
        let a_proj = pod!(VisGemmArgs { n: n as u32, m: h as u32, k: h as u32, flags: 2 });
        let a_fc1 = pod!(VisGemmArgs { n: n as u32, m: inter as u32, k: h as u32, flags: self.cfg.mlp_activation.gemm_flag() });
        let a_fc2 = pod!(VisGemmArgs { n: n as u32, m: h as u32, k: inter as u32, flags: 2 });
        let a_gather_n = pod!(VisGatherArgs { n: n as u32, d: h as u32, m2: (ms * ms) as u32, _pad: 0 });
        let a_shuf_cf = pod!(VisGatherArgs { n: nm as u32, d: h as u32, m2: (ms * ms) as u32, _pad: 0 });
        let a_rmsnorm = pod!(VisLnArgs { n: nm as u32, d: out_h as u32, eps: self.cfg.post_projector_rmsnorm_eps, _pad: 0 });
        let mut a_proj_stages = Vec::with_capacity(self.projector_stages.len());
        for (si, st) in self.projector_stages.iter().enumerate() {
            let is_last = si + 1 == self.projector_stages.len();
            let flags = st.act_flag | if is_last { 4 } else { 0 };
            a_proj_stages.push(pod!(VisGemmArgs {
                n: nm as u32,
                m: st.out_dim as u32,
                k: st.in_dim as u32,
                flags,
            }));
        }

        let cb = ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("vision enc")?;

        // 0. Patch embed GEMM
        enc.setComputePipelineState(&self.p_gemm);
        ctx.bind_buf(&b_patch, 0, 0);
        ctx.bind_addr(self.patch_w, 1);
        ctx.bind_addr(self.patch_b, 2);
        ctx.bind_buf(&b_x, 0, 3);
        ctx.bind_buf(&b_args, a_patch, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 31) / 32, (n + 31) / 32, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        // 1. Add interpolated 2D pos_embed
        enc.setComputePipelineState(&self.p_add);
        ctx.bind_buf(&b_x, 0, 0);
        ctx.bind_buf(&b_pos, 0, 1);
        ctx.bind_buf(&b_args, a_add, 2);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((n * h + 255) / 256, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        // 1b. Optional ln_pre (Muse Glimmer)
        let mut active_x_is_b2 = false;
        if self.ln_pre_w != 0 {
            enc.setComputePipelineState(&self.p_ln);
            ctx.bind_buf(&b_x, 0, 0);
            ctx.bind_addr(self.ln_pre_w, 1);
            ctx.bind_addr(self.ln_pre_b, 2);
            ctx.bind_buf(&b_x2, 0, 3);
            ctx.bind_buf(&b_args, a_ln, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);
            active_x_is_b2 = true;
        }

        // 1c. Optional window permutation before ViT blocks
        if img.window_index.is_some() {
            let (src, dst) = if active_x_is_b2 { (&b_x2, &b_x) } else { (&b_x, &b_x2) };
            enc.setComputePipelineState(&self.p_gather);
            ctx.bind_buf(src, 0, 0);
            ctx.bind_buf(&b_win_idx, 0, 1);
            ctx.bind_buf(dst, 0, 2);
            ctx.bind_buf(&b_args, a_gather_n, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);
            active_x_is_b2 = !active_x_is_b2;
        }

        let vit_buf = if active_x_is_b2 { &b_x2 } else { &b_x };
        let other_buf = if active_x_is_b2 { &b_x } else { &b_x2 };

        // 2. All ViT Transformer blocks in ONE Metal 4 command buffer!
        for (li, blk) in self.blocks.iter().enumerate() {
            let is_win = self.cfg.layer_is_window.get(li).copied().unwrap_or(false) && img.window_index.is_some();

            enc.setComputePipelineState(&self.p_ln);
            ctx.bind_buf(vit_buf, 0, 0);
            ctx.bind_addr(blk.norm1_w, 1);
            ctx.bind_addr(blk.norm1_b, 2);
            ctx.bind_buf(&b_norm, 0, 3);
            ctx.bind_buf(&b_args, a_ln, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(&b_norm, 0, 0);
            ctx.bind_addr(blk.qkv_w, 1);
            ctx.bind_addr(blk.qkv_b, 2);
            ctx.bind_buf(&b_qkv, 0, 3);
            ctx.bind_buf(&b_args, a_qkv, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((3 * h + 31) / 32, (n + 31) / 32, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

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

            enc.setComputePipelineState(&self.p_sdpa_win);
            ctx.bind_buf(&b_q, 0, 0);
            ctx.bind_buf(&b_k, 0, 1);
            ctx.bind_buf(&b_v, 0, 2);
            ctx.bind_buf(&b_attn, 0, 3);
            ctx.bind_buf(&b_args, a_sdpa, 4);
            ctx.bind_buf(if is_win { &b_win_bounds } else { &b_full_bounds }, 0, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((n + 7) / 8, nh, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(&b_attn, 0, 0);
            ctx.bind_addr(blk.proj_w, 1);
            ctx.bind_addr(blk.proj_b, 2);
            ctx.bind_buf(vit_buf, 0, 3);
            ctx.bind_buf(&b_args, a_proj, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 31) / 32, (n + 31) / 32, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_ln);
            ctx.bind_buf(vit_buf, 0, 0);
            ctx.bind_addr(blk.norm2_w, 1);
            ctx.bind_addr(blk.norm2_b, 2);
            ctx.bind_buf(&b_norm, 0, 3);
            ctx.bind_buf(&b_args, a_ln, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(&b_norm, 0, 0);
            ctx.bind_addr(blk.fc1_w, 1);
            ctx.bind_addr(blk.fc1_b, 2);
            ctx.bind_buf(&b_mlp, 0, 3);
            ctx.bind_buf(&b_args, a_fc1, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((inter + 31) / 32, (n + 31) / 32, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(&b_mlp, 0, 0);
            ctx.bind_addr(blk.fc2_w, 1);
            ctx.bind_addr(blk.fc2_b, 2);
            ctx.bind_buf(vit_buf, 0, 3);
            ctx.bind_buf(&b_args, a_fc2, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h + 31) / 32, (n + 31) / 32, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);
        }

        // 2b. Un-permute window order back to row-major if windowed
        let mut post_buf = vit_buf;
        if img.reverse_index.is_some() {
            enc.setComputePipelineState(&self.p_gather);
            ctx.bind_buf(post_buf, 0, 0);
            ctx.bind_buf(&b_rev_idx, 0, 1);
            ctx.bind_buf(other_buf, 0, 2);
            ctx.bind_buf(&b_args, a_gather_n, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);
            post_buf = other_buf;
        }

        // 2c. Optional ln_post OR merger_norm (per-patch LayerNorm)
        let norm_w = if self.ln_post_w != 0 { self.ln_post_w } else { self.merger_norm_w };
        let norm_b = if self.ln_post_w != 0 { self.ln_post_b } else { self.merger_norm_b };
        let normed_buf = if norm_w != 0 {
            enc.setComputePipelineState(&self.p_ln);
            ctx.bind_buf(post_buf, 0, 0);
            ctx.bind_addr(norm_w, 1);
            ctx.bind_addr(norm_b, 2);
            ctx.bind_buf(&b_norm, 0, 3);
            ctx.bind_buf(&b_args, a_ln, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);
            &b_norm
        } else {
            post_buf
        };

        // 3. Spatial Merge (zero-copy for MergedBlocks+SpatialFirst, gather/shuffle for RowMajor)
        let mut cur_in: &Retained<ProtocolObject<dyn MTLBuffer>> = match self.cfg.merge_mode {
            VisionMergeMode::ChannelFirst => {
                enc.setComputePipelineState(&self.p_shuffle_cf);
                ctx.bind_buf(normed_buf, 0, 0);
                ctx.bind_buf(&b_shuf_idx, 0, 1);
                ctx.bind_buf(&b_proj_a, 0, 2);
                ctx.bind_buf(&b_args, a_shuf_cf, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(nm, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);
                &b_proj_a
            }
            VisionMergeMode::SpatialFirst if self.cfg.patch_order == VisionPatchOrder::RowMajor => {
                enc.setComputePipelineState(&self.p_gather);
                ctx.bind_buf(normed_buf, 0, 0);
                ctx.bind_buf(&b_shuf_idx, 0, 1);
                ctx.bind_buf(&b_proj_a, 0, 2);
                ctx.bind_buf(&b_args, a_gather_n, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);
                &b_proj_a
            }
            _ => normed_buf,
        };

        // 4. Declarative Projector Stages -> final stage writes FP32 to `b_out`
        let mut ping_is_b = std::ptr::eq(cur_in, &b_proj_a);
        for (si, st) in self.projector_stages.iter().enumerate() {
            let is_last = si + 1 == self.projector_stages.len();
            let dst = if is_last {
                &b_out
            } else if ping_is_b {
                &b_proj_b
            } else {
                &b_proj_a
            };
            enc.setComputePipelineState(&self.p_gemm);
            ctx.bind_buf(cur_in, 0, 0);
            ctx.bind_addr(st.w, 1);
            ctx.bind_addr(st.b, 2);
            ctx.bind_buf(dst, 0, 3);
            ctx.bind_buf(&b_args, a_proj_stages[si], 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((st.out_dim + 31) / 32, (nm + 31) / 32, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);
            cur_in = dst;
            ping_is_b = !ping_is_b;
        }

        // 5. Optional post-projector parameter-free RMSNorm (`perception_emb_norm` for Muse Glimmer)
        if self.cfg.post_projector_rmsnorm {
            enc.setComputePipelineState(&self.p_rmsnorm_f32);
            ctx.bind_buf(&b_out, 0, 0);
            ctx.bind_buf(&b_args, a_rmsnorm, 1);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(nm, 1, 1), mtl_size(256, 1, 1));
        }

        enc.endEncoding();
        ctx.submit_and_wait4(&cb)?;
        self.last_encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let result = buf_slice::<f32>(&b_out, nm * out_h).to_vec();
        for buf in [
            &b_patch, &b_pos, &b_cos, &b_sin, &b_x, &b_x2, &b_norm, &b_qkv, &b_q, &b_k, &b_v,
            &b_attn, &b_mlp, &b_win_idx, &b_rev_idx, &b_shuf_idx, &b_win_bounds, &b_full_bounds,
            &b_proj_a, &b_proj_b, &b_out, &b_args,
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
        let p_sdpa = ctx.make_pipeline(&lib, "vis_sdpa_window_f16", false, None).unwrap();

        let n = 12usize;
        let d = 96usize; // verify HD=96 (Muse Glimmer) as well as 72 (Qwen4)!
        let nh = 1usize;
        let hd = 96usize;
        let x: Vec<f32> = (0..n * d).map(|i| ((i as f32 * 0.17).sin()) * 0.8).collect();
        let w: Vec<f32> = (0..d).map(|i| 0.8 + ((i as f32 * 0.05).cos()) * 0.2).collect();
        let b: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.11).sin()) * 0.1).collect();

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

        let qkv_f32: Vec<f32> = (0..n * 3 * hd).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let b_qkv = ctx.alloc_shared(n * 3 * hd * 2).unwrap();
        let b_cos = ctx.alloc_shared(n * (hd / 2) * 4).unwrap();
        let b_sin = ctx.alloc_shared(n * (hd / 2) * 4).unwrap();
        let b_q = ctx.alloc_shared(n * hd * 2).unwrap();
        let b_k = ctx.alloc_shared(n * hd * 2).unwrap();
        let b_v = ctx.alloc_shared(n * hd * 2).unwrap();
        let b_ao = ctx.alloc_shared(n * hd * 2).unwrap();
        let b_wb = ctx.alloc_shared(n * 8).unwrap();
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
        buf_slice_mut::<[u32; 2]>(&b_wb, n).fill([0, n as u32]);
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
        ctx.bind_buf(&b_wb, 0, 5);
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
        assert!(sdpa_err < 5e-3, "vis_sdpa_window_f16 max_err={sdpa_err}");
    }

    #[test]
    fn vision_real_weights_smoke_check() {
        let Some(vpath) = discover_qwen4_vision_path(Path::new("/nonexistent")) else {
            return;
        };
        let mut ctx = Metal4Context::new().expect("metal4");
        let mut enc = Qwen4VisionEncoder::load(&mut ctx, &vpath).expect("load vision");
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([255, 0, 0]));
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        let pp = enc
            .preprocess_image_bytes(&buf.into_inner(), DEFAULT_VISION_MAX_PIXELS)
            .unwrap();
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

        let rev = write_st(
            "reversed.safetensors",
            r#"{"visual.w":{"dtype":"F16","shape":[2],"data_offsets":[16,4]}}"#,
            &[0u8; 32],
        );
        assert!(scan_vision_tensors(&rev).is_err(), "reversed offsets must fail closed");

        let oob = write_st(
            "oob.safetensors",
            r#"{"visual.w":{"dtype":"F16","shape":[2],"data_offsets":[0,9999]}}"#,
            &[0u8; 8],
        );
        assert!(scan_vision_tensors(&oob).is_err(), "OOB offsets must fail closed");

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

    #[test]
    fn decode_image_source_handles_urlsafe_unpadded_file_uri_and_relative_paths() {
        // Payload whose URL-safe base64 encoding includes both `-` (0xFB) and `_` (0xFF)
        let payload: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0xFB, 0xEF, 0xFF, 0x00, 0x3E, 0x3F];
        let std_b64 = base64::engine::general_purpose::STANDARD.encode(&payload);
        let url_b64 = base64::engine::general_purpose::URL_SAFE.encode(&payload);
        let url_nopad = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&payload);
        let std_nopad = base64::engine::general_purpose::STANDARD_NO_PAD.encode(&payload);
        assert!(url_b64.contains('-') && url_b64.contains('_'));

        assert_eq!(decode_image_source(&format!("data:image/png;base64,{std_b64}")).unwrap(), payload);
        assert_eq!(decode_image_source(&format!("data:image/png;base64,{url_b64}")).unwrap(), payload);
        assert_eq!(decode_image_source(&format!("data:image/png;base64,{url_nopad}")).unwrap(), payload);
        assert_eq!(decode_image_source(&format!("data:image/png;base64,{std_nopad}")).unwrap(), payload);
        assert_eq!(decode_image_source(&url_b64).unwrap(), payload);
        assert_eq!(decode_image_source(&url_nopad).unwrap(), payload);
        let spaced_url = format!("{}\n  {}", &url_b64[..4], &url_b64[4..]);
        assert_eq!(
            decode_image_source(&format!("data:image/png;base64,{spaced_url}")).unwrap(),
            payload
        );

        let dir = std::env::temp_dir().join(format!("sinter-vis-uri-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let spaced = dir.join("my image.png");
        std::fs::write(&spaced, &payload).unwrap();
        let encoded_path = spaced.display().to_string().replace(' ', "%20");
        let uri = format!("file://{encoded_path}");
        let localhost_uri = format!("file://localhost{encoded_path}");
        assert_eq!(decode_image_source(&uri).unwrap(), payload);
        assert_eq!(decode_image_source(&localhost_uri).unwrap(), payload);
        let _ = std::fs::remove_dir_all(&dir);

        for rel in [
            "/api/attachments/abc123/att-test-1.png?exp=1&sig=2",
            "./local-missing.png",
            "../parent-missing.png",
        ] {
            let rel_err = decode_image_source(rel)
                .expect_err("unresolved relative path must fail with clear diagnostic");
            assert!(
                rel_err.contains("Unresolved relative image path"),
                "unexpected error for {rel}: {rel_err}"
            );
        }
    }
}
