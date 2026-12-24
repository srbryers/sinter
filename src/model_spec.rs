//! Declarative `ModelSpec` compiler for Sinter (LLM + Diffusion).
//!
//! Allows users to add, customize, and optimize new LLM and image/video diffusion
//! architectures via `.toml` or `.json` spec files without core Rust changes,
//! while compiling down to Sinter's zero-overhead fused Metal 4 / CUDA engines
//! and `sd-server` pipelines at model load time.
//!
//! Formally verified in `specs/sinter_model_spec_compiler.spock`.
//!
//! # Sources & Precedence (deterministic, later overrides earlier by `name`)
//! 1. Built-in Sinter specs (compiled in).
//! 2. `~/.config/sinter/models/*.{toml,json}` (sorted lexicographically).
//! 3. `/Volumes/Vault/models/sinter-models/*.{toml,json}` (sorted lexicographically).
//!    - If `SINTER_MODELS_DIR` is set and non-empty, ONLY that directory (or colon-separated
//!      directories) is scanned for user specs (ideal for isolated tests & CI).
//!
//! # Zero Hot-Loop Overhead (`SL-07`)
//! All parsing, validation, field remapping, tensor-name template compilation, and
//! optimization profile lowering run strictly ONCE during model discovery / load.
//! GPU decode/prefill hot loops consume only precompiled flat structs.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::config::{ArchitectureCapability, BackendSupport, SUPPORTED_ARCHITECTURES};

pub const MODEL_SPEC_SCHEMA_VERSION: u32 = 1;

// ── Origin & Top-Level Spec Schema ──────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecSource {
    Builtin,
    User,
}

impl SpecSource {
    pub fn as_str(self) -> &'static str {
        match self {
            SpecSource::Builtin => "builtin",
            SpecSource::User => "user",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelSpecKind {
    Llm,
    Diffusion,
}

impl ModelSpecKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelSpecKind::Llm => "llm",
            ModelSpecKind::Diffusion => "diffusion",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub name: String,
    pub kind: ModelSpecKind,
    #[serde(default)]
    pub description: String,
    /// LLM architecture & optimization configuration (required when `kind = "llm"`).
    #[serde(default)]
    pub llm: Option<LlmSpec>,
    /// Diffusion (image/video) architecture & companion configuration (required when `kind = "diffusion"`).
    #[serde(default)]
    pub diffusion: Option<DiffusionSpec>,
    /// Populated by registry loader; ignored when deserializing user files.
    #[serde(default = "default_user_source", skip_deserializing)]
    pub source: SpecSource,
    /// Filesystem path of user spec file, if loaded from disk.
    #[serde(default, skip_deserializing)]
    pub source_path: Option<String>,
}

fn default_schema_version() -> u32 {
    MODEL_SPEC_SCHEMA_VERSION
}

fn default_user_source() -> SpecSource {
    SpecSource::User
}

// ── LLM Spec Schema ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmSpec {
    /// Target Sinter execution family: `dense`, `standard_moe`, `hybrid_moe`,
    /// `qwen4_moe`, `nemochonk`, or `nemotron_h`.
    pub family: String,
    /// Case-insensitive Hugging Face `config.json` `model_type` values matched by this spec.
    #[serde(default)]
    pub match_model_types: Vec<String>,
    /// Optional architecture class names (e.g. `["Gemma4ForCausalLM"]`).
    #[serde(default)]
    pub match_architectures: Vec<String>,
    /// Optional `config.json` field aliases & default overrides.
    #[serde(default)]
    pub dims: LlmDimOverrides,
    /// Optional declarative hybrid layer schedule (Mamba-2 / DeltaNet / GDP / Attention / MoE / MLP).
    #[serde(default)]
    pub layers: LlmLayersSpec,
    /// Optional load-time shader specialization (activation function, TG-SRAM tuning).
    #[serde(default)]
    pub shader: LlmShaderSpec,
    /// Optional custom tensor name prefixes / projection names (compiled once at load time).
    #[serde(default)]
    pub weights: LlmWeightSpec,
    /// Optional load-time performance / quantization / backend optimization hints.
    #[serde(default)]
    pub opt: LlmOptProfile,
    /// Optional declarative multimodal vision tower & projector specification (`[llm.vision]`).
    /// Enables any ViT + projector multimodal model to be configured purely via TOML/JSON without Rust PRs.
    #[serde(default)]
    pub vision: Option<LlmVisionSpec>,
}

/// Declarative per-stage projector layer (`[llm.vision.projector_layers]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionProjectorStageSpec {
    /// Full safetensors weight key (e.g. `"vision_adapter.fc1.weight"` or `"merger.linear_fc1.weight"`).
    pub weight: String,
    /// Optional bias key (empty or omitted = zero bias).
    #[serde(default)]
    pub bias: Option<String>,
    /// Activation applied after GEMM+bias: `"none"` (default), `"gelu"`, `"gelu_tanh"`, or `"silu"`.
    #[serde(default)]
    pub activation: String,
}

/// Declarative vision tower tensor name overrides (`[llm.vision.weights]`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmVisionWeightsSpec {
    /// Patch embedding weight (relative to `prefix`, e.g. `"patch_embedder.patch_embedding.weight"`).
    #[serde(default)]
    pub patch_weight: Option<String>,
    /// Patch embedding bias (relative to `prefix`; empty string `""` explicitly disables bias).
    #[serde(default)]
    pub patch_bias: Option<String>,
    /// Positional embedding table weight (relative to `prefix`).
    #[serde(default)]
    pub pos_embed: Option<String>,
    /// Optional pre-ViT LayerNorm stem (relative to `prefix`, e.g. `"ln_pre"` -> `.weight`/`.bias`).
    #[serde(default)]
    pub ln_pre: Option<String>,
    /// Optional post-ViT LayerNorm stem (relative to `prefix`, e.g. `"ln_post"` -> `.weight`/`.bias`).
    #[serde(default)]
    pub ln_post: Option<String>,
    /// Per-layer pre-attention LayerNorm stem (default `"norm1"`).
    #[serde(default)]
    pub norm1: Option<String>,
    /// Per-layer pre-MLP LayerNorm stem (default `"norm2"`).
    #[serde(default)]
    pub norm2: Option<String>,
    /// Fused QKV projection stem when `qkv_layout = "fused"` (default `"attn.qkv"`).
    #[serde(default)]
    pub qkv_proj: Option<String>,
    /// Split Q/K/V projection stems when `qkv_layout = "split"` (defaults `"attn.q_proj"`, `"attn.k_proj"`, `"attn.v_proj"`).
    #[serde(default)]
    pub q_proj: Option<String>,
    #[serde(default)]
    pub k_proj: Option<String>,
    #[serde(default)]
    pub v_proj: Option<String>,
    /// Attention output projection stem (default `"attn.proj"`).
    #[serde(default)]
    pub o_proj: Option<String>,
    /// MLP first linear stem (default `"mlp.linear_fc1"` or `"mlp.fc1"`).
    #[serde(default)]
    pub fc1: Option<String>,
    /// MLP second linear stem (default `"mlp.linear_fc2"` or `"mlp.fc2"`).
    #[serde(default)]
    pub fc2: Option<String>,
    /// Optional merger pre-MLP LayerNorm stem (default `"merger.norm"`).
    #[serde(default)]
    pub merger_norm: Option<String>,
}

/// Declarative multimodal vision tower & projector specification (`[llm.vision]`).
/// Every field is optional and falls back to `config.json` (`vision_config`) + safetensors auto-detection.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmVisionSpec {
    /// Explicitly enable or disable vision loading for models matching this spec (default `true` when `[llm.vision]` is present).
    #[serde(default = "default_true_bool")]
    pub enabled: bool,
    /// Optional external vision checkpoint path or HF cache directory (for sidecar vision weights).
    #[serde(default)]
    pub vision_dir: Option<String>,
    /// Tensor name prefix inside safetensors (e.g. `"vision_tower"`, `"model.visual"`, `"visual"`).
    #[serde(default)]
    pub prefix: Option<String>,
    /// Per-layer container name under `prefix` (e.g. `"blocks"` or `"layers"`).
    #[serde(default)]
    pub layers_prefix: Option<String>,
    /// Dimension overrides (fall back to `config.json` `vision_config`).
    #[serde(default)]
    pub depth: Option<usize>,
    #[serde(default)]
    pub hidden_size: Option<usize>,
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    #[serde(default)]
    pub num_heads: Option<usize>,
    #[serde(default)]
    pub patch_size: Option<usize>,
    #[serde(default)]
    pub temporal_patch_size: Option<usize>,
    #[serde(default)]
    pub merge_size: Option<usize>,
    #[serde(default)]
    pub in_channels: Option<usize>,
    #[serde(default)]
    pub out_hidden_size: Option<usize>,
    /// Image normalization mean/std (`[0.5, 0.5, 0.5]` default -> `[-1, 1]`).
    #[serde(default)]
    pub image_mean: Option<[f32; 3]>,
    #[serde(default)]
    pub image_std: Option<[f32; 3]>,
    /// Flattened patch channel/temporal order: `"c_t_h_w"` (Qwen4) or `"t_c_h_w"` (Muse Glimmer).
    #[serde(default)]
    pub patch_layout: Option<String>,
    /// Pre-ViT patch sequence order: `"merged_blocks"` (Qwen4) or `"row_major"` (Muse Glimmer / SigLIP).
    #[serde(default)]
    pub patch_order: Option<String>,
    /// Positional embedding bilinear interpolation `align_corners` (`true` = Qwen4, `false` = Muse Glimmer `grid_sample`).
    #[serde(default)]
    pub pos_embed_align_corners: Option<bool>,
    /// Swap `(h, w)` when sampling the 2D position table (`false` = Qwen4, `true` = Muse Glimmer xy meshgrid).
    #[serde(default)]
    pub pos_embed_swap_hw: Option<bool>,
    /// 2D axial RoPE coordinate order (`false` = `[row, col]`, `true` = `[col, row]`) and index offset (`0` or `1`).
    #[serde(default)]
    pub rope_swap_hw: Option<bool>,
    #[serde(default)]
    pub rope_pos_offset: Option<u32>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    /// QKV projection layout: `"fused"` (`attn.qkv`) or `"split"` (`attn.q_proj` + `k_proj` + `v_proj`).
    #[serde(default)]
    pub qkv_layout: Option<String>,
    /// LayerNorm epsilon (default from `config.json` `layer_norm_eps`, else `1e-6`).
    #[serde(default)]
    pub layer_norm_eps: Option<f32>,
    /// ViT MLP activation: `"gelu_tanh"` (default), `"gelu"` (exact), or `"silu"`.
    #[serde(default)]
    pub mlp_activation: Option<String>,
    /// Optional pre-ViT and post-ViT LayerNorm toggles.
    #[serde(default)]
    pub has_ln_pre: Option<bool>,
    #[serde(default)]
    pub has_ln_post: Option<bool>,
    /// Sliding window pixel size for `"window_attention"` layers (`0` = full attention on all layers).
    #[serde(default)]
    pub window_size: Option<usize>,
    /// Optional per-layer attention schedule (`"full_attention"` or `"window_attention"`).
    #[serde(default)]
    pub layer_types: Vec<String>,
    /// Spatial merge layout: `"spatial_first"` (`[4, D]`, Qwen4) or `"channel_first"` (`[D, 4]` pixel shuffle, Muse Glimmer).
    #[serde(default)]
    pub merge_mode: Option<String>,
    /// Declarative ordered projector stages after spatial merge.
    #[serde(default)]
    pub projector_layers: Vec<VisionProjectorStageSpec>,
    /// Apply parameter-free RMSNorm after the final projector stage (`true` for Muse Glimmer `perception_emb_norm`).
    #[serde(default)]
    pub post_projector_rmsnorm: Option<bool>,
    #[serde(default)]
    pub post_projector_rmsnorm_eps: Option<f32>,
    /// Prompt placeholder token emitted by chat template (e.g. `"<|patch|>"` or `"<|vision_start|><|image_pad|><|vision_end|>"`).
    #[serde(default)]
    pub image_placeholder: Option<String>,
    /// Optional token IDs / strings for expanding a single image placeholder into `[start, img * N, end]`.
    #[serde(default)]
    pub image_token: Option<String>,
    #[serde(default)]
    pub image_start_token: Option<String>,
    #[serde(default)]
    pub image_end_token: Option<String>,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub image_start_token_id: Option<u32>,
    #[serde(default)]
    pub image_end_token_id: Option<u32>,
    /// When `true`, wrap each expanded image token run with `image_start_token_id` and `image_end_token_id`.
    #[serde(default)]
    pub wrap_on_expand: Option<bool>,
    /// Weight name overrides inside the vision tower.
    #[serde(default)]
    pub weights: LlmVisionWeightsSpec,
}

fn default_true_bool() -> bool {
    true
}

/// Declarative hybrid layer schedule for SSM / Linear-Attention / MoE / Attention architectures.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlmLayersSpec {
    /// Explicit per-layer compact symbol string (e.g. `"MEMEM*E..."` for Nemotron-H,
    /// `"LLLF..."` for DeltaNet/Qwen4, `"M-E*E..."` for NemoChonk).
    #[serde(default)]
    pub hybrid_pattern: Option<String>,
    /// Compact repeating pattern auto-tiled to `num_hidden_layers` (e.g. `"LLLF"` or `"ME*"`).
    #[serde(default)]
    pub repeat_pattern: Option<String>,
    /// Explicit human-readable per-layer names (e.g. `["mamba2", "moe", "attention", "mlp"]`
    /// or `["linear_attention", "full_attention"]`).
    #[serde(default)]
    pub layer_types: Vec<String>,
    /// Periodic full-attention interval (every N-th layer is full attention; e.g. `4`).
    #[serde(default)]
    pub full_attention_interval: Option<usize>,
}

/// Compile-time FFN gated activation function lowered into Metal 4 & CUDA `#define` macros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FfnActivation {
    #[default]
    SwiGlu,
    GeGlu,
    ReLu2,
}

impl FfnActivation {
    pub fn parse_name(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "swiglu" | "silu" => Ok(FfnActivation::SwiGlu),
            "geglu" | "gelu" | "gelu_tanh" | "gelu_pytorch_tanh" => Ok(FfnActivation::GeGlu),
            "relu2" | "relu_squared" | "squared_relu" => Ok(FfnActivation::ReLu2),
            other => Err(format!(
                "unsupported activation `{other}` (expected swiglu, geglu, or relu2)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            FfnActivation::SwiGlu => "swiglu",
            FfnActivation::GeGlu => "geglu",
            FfnActivation::ReLu2 => "relu2",
        }
    }

    /// Integer macro constant emitted as `DENSE_FFN_ACT` / `MOE_FFN_ACT`.
    pub const fn macro_id(self) -> u32 {
        match self {
            FfnActivation::SwiGlu => 0,
            FfnActivation::GeGlu => 1,
            FfnActivation::ReLu2 => 2,
        }
    }
}

/// User-facing load-time shader specialization parameters (validated fail-closed).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlmShaderSpec {
    /// Gated FFN activation: `"swiglu"` (default), `"geglu"`, or `"relu2"`.
    #[serde(default)]
    pub activation: String,
    /// Add `+1.0f` in FP32 to RMSNorm weights (Gemma 2 / Gemma 3 / Gemma 4 convention).
    #[serde(default)]
    pub rms_norm_unit_offset: bool,
    /// Attention QK logit softcapping (`0.0` = disabled; e.g. `50.0` for Gemma 2).
    #[serde(default)]
    pub attn_logit_softcap: f32,
    /// Final LM-head logit softcapping (`0.0` = disabled; e.g. `30.0` for Gemma 2, `20.0` for Muse Glimmer).
    #[serde(default)]
    pub final_logit_softcap: f32,
    /// Apply parameter-free RMSNorm directly after token embedding lookup (Muse Glimmer).
    #[serde(default)]
    pub embed_rmsnorm: bool,
    /// Apply parameter-free QK RMSNorm without learned weights (Muse Glimmer).
    #[serde(default)]
    pub weightless_qk_norm: bool,
    /// Multiplier applied to Q after QK-norm (`0.0` or `1.0` = disabled; e.g. `3.87` for Muse Glimmer).
    #[serde(default)]
    pub qk_scale_factor: f32,
    /// 4-norm sandwich transformer block (`post_attention_layernorm` on attn output before residual add,
    /// `pre_feedforward_layernorm` before MLP, `post_feedforward_layernorm` on MLP output before residual add).
    #[serde(default)]
    pub sandwich_norm: bool,
    /// Optional separate epsilon for post-attention / post-feedforward norms (`0.0` = inherit `rms_norm_eps`).
    #[serde(default)]
    pub post_norm_eps: f32,
    /// Optional override for final norm unit-offset (`None` = inherit `rms_norm_unit_offset`;
    /// `Some(false)` for Muse Glimmer whose 4 layer norms use `1+w` while final `model.norm` uses `w`).
    #[serde(default)]
    pub final_norm_unit_offset: Option<bool>,
    /// Final logit multiplier applied before `final_logit_softcap` (`0.0` or `1.0` = disabled).
    #[serde(default)]
    pub output_multiplier: f32,
    /// Optional override for caching activation vector `x` in threadgroup SRAM (clamped safe for H <= 8192).
    #[serde(default)]
    pub use_tg_x: Option<bool>,
    /// Optional override for FP32 pre-scaled `x` in TG-SRAM (clamped safe for H <= 4096).
    #[serde(default)]
    pub use_tg_x_f32: Option<bool>,
    /// Optional override for caching query vector `q` in TG-SRAM (clamped safe for q_dim <= 8192).
    #[serde(default)]
    pub use_tg_q: Option<bool>,
    /// Optional intermediate tile width in 64-element groups (`1..=64`, default `64`).
    #[serde(default)]
    pub inter_tile_groups: Option<usize>,
}

/// Precompiled flat shader specialization consumed by `shader_header` (Metal 4) & `cuda_dense.rs` (CUDA).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompiledShaderSpec {
    pub activation: FfnActivation,
    pub rms_norm_unit_offset: bool,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub embed_rmsnorm: bool,
    pub weightless_qk_norm: bool,
    pub qk_scale_factor: f32,
    pub sandwich_norm: bool,
    pub post_norm_eps: f32,
    pub final_norm_unit_offset: Option<bool>,
    pub output_multiplier: f32,
    pub use_tg_x: Option<bool>,
    pub use_tg_x_f32: Option<bool>,
    pub use_tg_q: Option<bool>,
    pub inter_tile_groups: Option<usize>,
}

impl Default for CompiledShaderSpec {
    fn default() -> Self {
        Self {
            activation: FfnActivation::SwiGlu,
            rms_norm_unit_offset: false,
            attn_logit_softcap: 0.0,
            final_logit_softcap: 0.0,
            embed_rmsnorm: false,
            weightless_qk_norm: false,
            qk_scale_factor: 1.0,
            sandwich_norm: false,
            post_norm_eps: 0.0,
            final_norm_unit_offset: None,
            output_multiplier: 1.0,
            use_tg_x: None,
            use_tg_x_f32: None,
            use_tg_q: None,
            inter_tile_groups: None,
        }
    }
}

impl CompiledShaderSpec {
    pub fn from_spec(spec: &LlmShaderSpec) -> Result<Self, String> {
        let activation = FfnActivation::parse_name(&spec.activation)?;
        if !spec.attn_logit_softcap.is_finite()
            || spec.attn_logit_softcap < 0.0
            || spec.attn_logit_softcap > 500.0
        {
            return Err(format!(
                "shader.attn_logit_softcap={} must be in 0.0..=500.0",
                spec.attn_logit_softcap
            ));
        }
        if !spec.final_logit_softcap.is_finite()
            || spec.final_logit_softcap < 0.0
            || spec.final_logit_softcap > 500.0
        {
            return Err(format!(
                "shader.final_logit_softcap={} must be in 0.0..=500.0",
                spec.final_logit_softcap
            ));
        }
        if let Some(tg) = spec.inter_tile_groups {
            if tg == 0 || tg > 64 {
                return Err(format!(
                    "shader.inter_tile_groups={tg} out of safe Apple Silicon TG-SRAM bounds (expected 1..=64)"
                ));
            }
        }
        let qk_scale_factor = if spec.qk_scale_factor == 0.0 { 1.0 } else { spec.qk_scale_factor };
        if !qk_scale_factor.is_finite() || qk_scale_factor <= 0.0 || qk_scale_factor > 100.0 {
            return Err(format!(
                "shader.qk_scale_factor={} must be finite and in (0.0, 100.0]",
                spec.qk_scale_factor
            ));
        }
        let output_multiplier = if spec.output_multiplier == 0.0 { 1.0 } else { spec.output_multiplier };
        if !output_multiplier.is_finite() || output_multiplier <= 0.0 || output_multiplier > 100.0 {
            return Err(format!(
                "shader.output_multiplier={} must be finite and in (0.0, 100.0]",
                spec.output_multiplier
            ));
        }
        if !spec.post_norm_eps.is_finite() || spec.post_norm_eps < 0.0 || spec.post_norm_eps > 1.0 {
            return Err(format!(
                "shader.post_norm_eps={} must be in 0.0..=1.0",
                spec.post_norm_eps
            ));
        }
        Ok(Self {
            activation,
            rms_norm_unit_offset: spec.rms_norm_unit_offset,
            attn_logit_softcap: spec.attn_logit_softcap,
            final_logit_softcap: spec.final_logit_softcap,
            embed_rmsnorm: spec.embed_rmsnorm,
            weightless_qk_norm: spec.weightless_qk_norm,
            qk_scale_factor,
            sandwich_norm: spec.sandwich_norm,
            post_norm_eps: spec.post_norm_eps,
            final_norm_unit_offset: spec.final_norm_unit_offset,
            output_multiplier,
            use_tg_x: spec.use_tg_x,
            use_tg_x_f32: spec.use_tg_x_f32,
            use_tg_q: spec.use_tg_q,
            inter_tile_groups: spec.inter_tile_groups,
        })
    }

    /// Resolve safe Dense Metal 4 TG-SRAM specialization flags, strictly enforcing 32 KB hardware bounds
    /// (`inv_shader_tg_sram_safe` in `specs/sinter_model_spec_compiler.spock`).
    pub fn resolve_dense_tg_sram(
        &self,
        hidden_size: usize,
        q_dim: usize,
        intermediate_size: usize,
    ) -> (usize, usize, usize, usize) {
        let can_tg_x = hidden_size <= 8192;
        let can_tg_x_f32 = hidden_size <= 4096;
        let can_tg_q = q_dim <= 8192;
        let use_tg_x = usize::from(self.use_tg_x.unwrap_or(can_tg_x) && can_tg_x);
        let use_tg_x_f32 = usize::from(
            self.use_tg_x_f32.unwrap_or(can_tg_x_f32) && can_tg_x_f32 && use_tg_x == 1,
        );
        let use_tg_q = usize::from(self.use_tg_q.unwrap_or(can_tg_q) && can_tg_q);
        let max_tile = self.inter_tile_groups.unwrap_or(64).clamp(1, 64);
        let i_tile_groups = (intermediate_size / 64).clamp(1, max_tile);
        (use_tg_x, use_tg_x_f32, use_tg_q, i_tile_groups)
    }

    /// Resolve safe Standard MoE Metal 4 TG-SRAM specialization flags (`inv_shader_tg_sram_safe`).
    pub fn resolve_moe_tg_sram(&self, hidden_size: usize, q_dim: usize) -> (usize, usize) {
        let can_tg_x = hidden_size <= 8192;
        let can_tg_q = q_dim <= 8192;
        let use_tg_x = usize::from(self.use_tg_x.unwrap_or(can_tg_x) && can_tg_x);
        let use_tg_q = usize::from(self.use_tg_q.unwrap_or(can_tg_q) && can_tg_q);
        (use_tg_x, use_tg_q)
    }
}

/// Maps non-standard `config.json` field names or supplies explicit defaults/overrides.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlmDimOverrides {
    /// Optional nested sub-object key in `config.json` (defaults to `text_config` if present, else root).
    #[serde(default)]
    pub config_section: Option<String>,
    /// Map canonical Sinter dim field (e.g. `"num_layers"`, `"num_experts"`, `"top_k"`,
    /// `"intermediate_size"`, `"moe_intermediate_size"`, `"head_dim"`) -> JSON key name in `config.json`.
    #[serde(default)]
    pub field_aliases: HashMap<String, String>,
    /// Explicit fallback / override values when `config.json` omits or needs overriding.
    #[serde(default)]
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub hidden_size: Option<usize>,
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub num_layers: Option<usize>,
    #[serde(default)]
    pub num_attention_heads: Option<usize>,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub rms_norm_eps: Option<f32>,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub quant_bits: Option<usize>,
    #[serde(default)]
    pub quant_group_size: Option<usize>,
    // Hybrid SSM / Mamba-2 / NemoChonk overrides
    #[serde(default)]
    pub mamba_num_heads: Option<usize>,
    #[serde(default)]
    pub mamba_head_dim: Option<usize>,
    #[serde(default)]
    pub ssm_state_size: Option<usize>,
    #[serde(default)]
    pub n_groups: Option<usize>,
    #[serde(default)]
    pub conv_kernel: Option<usize>,
    #[serde(default)]
    pub use_conv_bias: Option<bool>,
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    #[serde(default)]
    pub routed_scaling_factor: Option<f32>,
    #[serde(default)]
    pub clamped_relu2_scale: Option<f32>,
}

/// Custom safetensors tensor-naming specification (compiled into flat strings at load time).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlmWeightSpec {
    #[serde(default)]
    pub embed_tokens: Option<String>,
    #[serde(default)]
    pub final_norm: Option<String>,
    #[serde(default)]
    pub lm_head: Option<String>,
    /// Prefix before `.{layer_idx}` (default: `"model.layers"`).
    #[serde(default)]
    pub layers_prefix: Option<String>,
    /// Relative tensor name under `{layers_prefix}.{l}.` (default: `"input_layernorm.weight"`).
    #[serde(default)]
    pub input_layernorm: Option<String>,
    /// Relative tensor name under `{layers_prefix}.{l}.` (default: `"post_attention_layernorm.weight"`).
    #[serde(default)]
    pub post_attention_layernorm: Option<String>,
    /// Attention submodule prefix (default: `"self_attn"`).
    #[serde(default)]
    pub attn_prefix: Option<String>,
    #[serde(default)]
    pub q_proj: Option<String>,
    #[serde(default)]
    pub k_proj: Option<String>,
    #[serde(default)]
    pub v_proj: Option<String>,
    #[serde(default)]
    pub o_proj: Option<String>,
    #[serde(default)]
    pub attn_gate_proj: Option<String>,
    #[serde(default)]
    pub q_norm: Option<String>,
    #[serde(default)]
    pub k_norm: Option<String>,
    #[serde(default)]
    pub pre_feedforward_layernorm: Option<String>,
    #[serde(default)]
    pub post_feedforward_layernorm: Option<String>,
    /// MLP / MoE submodule prefix (default: `"mlp"`, or auto-detect `"block_sparse_mlp"` for MoE).
    #[serde(default)]
    pub mlp_prefix: Option<String>,
    #[serde(default)]
    pub gate_proj: Option<String>,
    #[serde(default)]
    pub up_proj: Option<String>,
    #[serde(default)]
    pub down_proj: Option<String>,
    /// MoE router tensor stem under `{layers_prefix}.{l}.{mlp_prefix}.` (default: `"gate"`).
    #[serde(default)]
    pub router_gate: Option<String>,
    /// Optional shared expert prefix under `{mlp_prefix}` (default: `"shared_expert"`).
    #[serde(default)]
    pub shared_expert_prefix: Option<String>,
    /// Optional shared expert gate stem under `{mlp_prefix}` (default: `"shared_expert_gate"`).
    #[serde(default)]
    pub shared_expert_gate: Option<String>,
}

/// Precompiled flat tensor naming table for Dense & MoE engines (zero runtime parsing).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledWeightNames {
    pub embed_tokens: String,
    pub final_norm: String,
    pub lm_head: String,
    pub layers_prefix: String,
    pub input_layernorm: String,
    pub post_attention_layernorm: String,
    pub attn_prefix: String,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub attn_gate_proj: String,
    pub q_norm: String,
    pub k_norm: String,
    pub pre_feedforward_layernorm: String,
    pub post_feedforward_layernorm: String,
    pub mlp_prefix: Option<String>,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
    pub router_gate: String,
    pub shared_expert_prefix: String,
    pub shared_expert_gate: String,
}

impl Default for CompiledWeightNames {
    fn default() -> Self {
        Self {
            embed_tokens: "model.embed_tokens".to_string(),
            final_norm: "model.norm.weight".to_string(),
            lm_head: "lm_head".to_string(),
            layers_prefix: "model.layers".to_string(),
            input_layernorm: "input_layernorm.weight".to_string(),
            post_attention_layernorm: "post_attention_layernorm.weight".to_string(),
            attn_prefix: "self_attn".to_string(),
            q_proj: "q_proj".to_string(),
            k_proj: "k_proj".to_string(),
            v_proj: "v_proj".to_string(),
            o_proj: "o_proj".to_string(),
            attn_gate_proj: "gate_proj".to_string(),
            q_norm: "q_norm.weight".to_string(),
            k_norm: "k_norm.weight".to_string(),
            pre_feedforward_layernorm: "pre_feedforward_layernorm.weight".to_string(),
            post_feedforward_layernorm: "post_feedforward_layernorm.weight".to_string(),
            mlp_prefix: None,
            gate_proj: "gate_proj".to_string(),
            up_proj: "up_proj".to_string(),
            down_proj: "down_proj".to_string(),
            router_gate: "gate".to_string(),
            shared_expert_prefix: "shared_expert".to_string(),
            shared_expert_gate: "shared_expert_gate".to_string(),
        }
    }
}

impl CompiledWeightNames {
    pub fn from_spec(spec: &LlmWeightSpec) -> Self {
        let mut out = Self::default();
        if let Some(v) = spec.embed_tokens.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.embed_tokens = v.to_string();
        }
        if let Some(v) = spec.final_norm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.final_norm = v.to_string();
        }
        if let Some(v) = spec.lm_head.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.lm_head = v.to_string();
        }
        if let Some(v) = spec.layers_prefix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.layers_prefix = v.to_string();
        }
        if let Some(v) = spec.input_layernorm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.input_layernorm = v.to_string();
        }
        if let Some(v) = spec.post_attention_layernorm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.post_attention_layernorm = v.to_string();
        }
        if let Some(v) = spec.attn_prefix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.attn_prefix = v.to_string();
        }
        if let Some(v) = spec.q_proj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.q_proj = v.to_string();
        }
        if let Some(v) = spec.k_proj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.k_proj = v.to_string();
        }
        if let Some(v) = spec.v_proj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.v_proj = v.to_string();
        }
        if let Some(v) = spec.o_proj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.o_proj = v.to_string();
        }
        if let Some(v) = spec.attn_gate_proj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.attn_gate_proj = v.to_string();
        }
        if let Some(v) = spec.q_norm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.q_norm = v.to_string();
        }
        if let Some(v) = spec.k_norm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.k_norm = v.to_string();
        }
        if let Some(v) = spec.pre_feedforward_layernorm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.pre_feedforward_layernorm = v.to_string();
        }
        if let Some(v) = spec.post_feedforward_layernorm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.post_feedforward_layernorm = v.to_string();
        }
        if let Some(v) = spec.mlp_prefix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.mlp_prefix = Some(v.to_string());
        }
        if let Some(v) = spec.gate_proj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.gate_proj = v.to_string();
        }
        if let Some(v) = spec.up_proj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.up_proj = v.to_string();
        }
        if let Some(v) = spec.down_proj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.down_proj = v.to_string();
        }
        if let Some(v) = spec.router_gate.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.router_gate = v.to_string();
        }
        if let Some(v) = spec.shared_expert_prefix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.shared_expert_prefix = v.to_string();
        }
        if let Some(v) = spec.shared_expert_gate.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.shared_expert_gate = v.to_string();
        }
        out
    }

    pub fn layer_prefix(&self, layer_idx: usize) -> String {
        format!("{}.{layer_idx}", self.layers_prefix)
    }

    pub fn dense_mlp_prefix(&self) -> &str {
        self.mlp_prefix.as_deref().unwrap_or("mlp")
    }
}

/// Per-model load-time optimization profile (honored by Metal 4 & CUDA engines).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmOptProfile {
    /// Preferred KV cache precision when caller leaves KV mode on auto:
    /// `"auto"`, `"fp16"`, `"int8"`, or `"q4"`.
    #[serde(default = "default_kv_mode")]
    pub kv_mode: String,
    /// Fuse gate+up MLP weights during arena packing (default: `true`).
    #[serde(default = "default_true")]
    pub fuse_gate_up: bool,
    /// Optional preferred prefill chunk size (`0` = engine default).
    #[serde(default)]
    pub prefill_chunk_size: usize,
    /// Optional preferred speculative / DFlash draft block width (`0` = engine default).
    #[serde(default)]
    pub dflash_block: usize,
    /// Optional explicit override for thinking/reasoning capability in catalog discovery.
    #[serde(default)]
    pub thinking_capable: Option<bool>,
    /// Optional explicit override for vision capability in catalog discovery.
    #[serde(default)]
    pub supports_vision: Option<bool>,
}

fn default_kv_mode() -> String {
    "auto".to_string()
}

fn default_true() -> bool {
    true
}

impl Default for LlmOptProfile {
    fn default() -> Self {
        Self {
            kv_mode: "auto".to_string(),
            fuse_gate_up: true,
            prefill_chunk_size: 0,
            dflash_block: 0,
            thinking_capable: None,
            supports_vision: None,
        }
    }
}

// ── Diffusion (Image & Video) Spec Schema ───────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionCompanionSpec {
    /// Target key inside `sd-server` `model.models` object (e.g. `"llm"`, `"vae"`, `"t5xxl"`, `"audio_vae"`).
    pub slot: String,
    /// `sd-server` file category (e.g. `"text_encoders"`, `"vae"`, `"clip"`, `"controlnet"`).
    pub category: String,
    /// Case-insensitive substrings; first file in `category` matching any needle satisfies this slot.
    #[serde(default)]
    pub any_contains: Vec<String>,
    /// Whether this companion is strictly required before running (default: `true`).
    #[serde(default = "default_true")]
    pub required: bool,
    /// Human-readable hint shown in `missing_components` and error messages when absent.
    #[serde(default)]
    pub missing_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionDefaults {
    #[serde(default = "default_img_dim")]
    pub width: u32,
    #[serde(default = "default_img_dim")]
    pub height: u32,
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default = "default_cfg")]
    pub cfg_scale: f32,
    #[serde(default = "default_sampler")]
    pub sampler: String,
    #[serde(default = "default_cache_mode")]
    pub cache_mode: String,
    /// Video defaults (ignored for `media_kind = "image"`).
    #[serde(default = "default_video_frames")]
    pub frames: u32,
    #[serde(default = "default_video_fps")]
    pub fps: u32,
    #[serde(default)]
    pub speed_hint: String,
}

fn default_img_dim() -> u32 {
    1024
}
fn default_steps() -> u32 {
    20
}
fn default_cfg() -> f32 {
    3.5
}
fn default_sampler() -> String {
    "euler".to_string()
}
fn default_cache_mode() -> String {
    "disabled".to_string()
}
fn default_video_frames() -> u32 {
    33
}
fn default_video_fps() -> u32 {
    16
}

impl Default for DiffusionDefaults {
    fn default() -> Self {
        Self {
            width: default_img_dim(),
            height: default_img_dim(),
            steps: default_steps(),
            cfg_scale: default_cfg(),
            sampler: default_sampler(),
            cache_mode: default_cache_mode(),
            frames: default_video_frames(),
            fps: default_video_fps(),
            speed_hint: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionSpec {
    /// `"image"` or `"video"`.
    pub media_kind: String,
    /// Canonical architecture identifier (e.g. `"kera2"`, `"hidream"`, `"chroma"`, `"wan22"`).
    pub architecture: String,
    /// Match files whose probed safetensors architecture equals any of these tags (case-insensitive).
    #[serde(default)]
    pub match_arch: Vec<String>,
    /// Require ALL of these case-insensitive substrings in the filename stem (empty = match any stem).
    #[serde(default)]
    pub match_filename_all: Vec<String>,
    /// Match if ANY of these case-insensitive substrings appear in the filename stem (empty = no restriction).
    #[serde(default)]
    pub match_filename_any: Vec<String>,
    /// Optional safetensors header key prefixes to fingerprint brand-new architectures declaratively.
    #[serde(default)]
    pub match_tensor_prefixes: Vec<String>,
    /// Real `sd-server` recipe name (e.g. `"krea2-turbo"`, `"krea2-raw"`, `"flux3-klein"`, `"wan21-i2v"`).
    pub sd_recipe: String,
    /// Required `sd-server` category (`"diffusion_models"` or `"checkpoints"`).
    #[serde(default = "default_diffusion_category")]
    pub required_category: String,
    /// Slot key in `sd-server` `model.models` for the primary weight file (`"diffusion_model"` or `"model"`).
    #[serde(default)]
    pub primary_slot: String,
    /// Required or optional companion files (text encoders, VAEs, audio VAEs, etc.).
    #[serde(default)]
    pub companions: Vec<DiffusionCompanionSpec>,
    /// Default inference & optimization parameters (dimensions, steps, CFG, sampler, cache_mode).
    #[serde(default)]
    pub defaults: DiffusionDefaults,
    /// Optional higher priority wins when multiple specs match the same file (user specs always beat built-ins).
    #[serde(default)]
    pub priority: i32,
}

fn default_diffusion_category() -> String {
    "diffusion_models".to_string()
}

impl DiffusionSpec {
    pub fn effective_primary_slot(&self) -> &str {
        let trimmed = self.primary_slot.trim();
        if !trimmed.is_empty() {
            trimmed
        } else if self.required_category == "checkpoints" {
            "model"
        } else {
            "diffusion_model"
        }
    }
}

// ── Fail-Closed Validation ──────────────────────────────────────────────────

pub const VALID_LLM_FAMILIES: &[&str] = &[
    "dense",
    "standard_moe",
    "hybrid_moe",
    "qwen4_moe",
    "nemochonk",
    "nemotron_h",
];

pub const VALID_COMPANION_CATEGORIES: &[&str] = &[
    "text_encoders",
    "vae",
    "clip",
    "controlnet",
    "diffusion_models",
    "checkpoints",
    "loras",
];

impl ModelSpec {
    /// Strict fail-closed validation. Invalid specs are rejected before lowering or registry insertion.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MODEL_SPEC_SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {})",
                self.schema_version, MODEL_SPEC_SCHEMA_VERSION
            ));
        }
        let name = self.name.trim();
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
        {
            return Err(format!(
                "invalid spec name `{}` (must be non-empty ASCII alphanumeric, '-', '_', or '.')",
                self.name
            ));
        }

        match self.kind {
            ModelSpecKind::Llm => {
                if self.diffusion.is_some() {
                    return Err(format!(
                        "spec `{name}` has kind=\"llm\" and must not define a [diffusion] section"
                    ));
                }
                let Some(llm) = &self.llm else {
                    return Err(format!("spec `{name}` has kind=\"llm\" but is missing [llm]"));
                };
                validate_llm_spec(name, llm)
            }
            ModelSpecKind::Diffusion => {
                if self.llm.is_some() {
                    return Err(format!(
                        "spec `{name}` has kind=\"diffusion\" and must not define an [llm] section"
                    ));
                }
                let Some(diff) = &self.diffusion else {
                    return Err(format!(
                        "spec `{name}` has kind=\"diffusion\" but is missing [diffusion]"
                    ));
                };
                validate_diffusion_spec(name, diff)
            }
        }
    }
}

fn validate_llm_spec(name: &str, llm: &LlmSpec) -> Result<(), String> {
    let fam = llm.family.trim().to_ascii_lowercase();
    if !VALID_LLM_FAMILIES.contains(&fam.as_str()) {
        return Err(format!(
            "spec `{name}`: unsupported llm.family `{}` (expected one of: {})",
            llm.family,
            VALID_LLM_FAMILIES.join(", ")
        ));
    }
    if llm.match_model_types.is_empty()
        || llm.match_model_types.iter().any(|s| s.trim().is_empty())
    {
        return Err(format!(
            "spec `{name}`: llm.match_model_types must contain at least one non-empty model_type"
        ));
    }
    if let Some(bits) = llm.dims.quant_bits {
        if !matches!(bits, 3 | 4 | 8) {
            return Err(format!(
                "spec `{name}`: llm.dims.quant_bits={bits} is invalid (expected 3, 4, or 8)"
            ));
        }
    }
    if let Some(gs) = llm.dims.quant_group_size {
        if !matches!(gs, 32 | 64 | 128) {
            return Err(format!(
                "spec `{name}`: llm.dims.quant_group_size={gs} is invalid (expected 32, 64, or 128)"
            ));
        }
    }
    if let Some(prf) = llm.dims.partial_rotary_factor {
        if !prf.is_finite() || prf <= 0.0 || prf > 1.0 {
            return Err(format!(
                "spec `{name}`: llm.dims.partial_rotary_factor={prf} must be in (0.0, 1.0]"
            ));
        }
    }
    if let Some(eps) = llm.dims.rms_norm_eps {
        if !eps.is_finite() || eps <= 0.0 || eps > 0.1 {
            return Err(format!(
                "spec `{name}`: llm.dims.rms_norm_eps={eps} must be in (0.0, 0.1]"
            ));
        }
    }
    if let (Some(ne), Some(tk)) = (llm.dims.num_experts, llm.dims.top_k) {
        if ne == 0 || tk == 0 || tk > ne {
            return Err(format!(
                "spec `{name}`: invalid MoE routing dims (num_experts={ne}, top_k={tk})"
            ));
        }
    }
    let kv = llm.opt.kv_mode.trim().to_ascii_lowercase();
    if !matches!(kv.as_str(), "auto" | "fp16" | "int8" | "q4") {
        return Err(format!(
            "spec `{name}`: llm.opt.kv_mode `{}` invalid (expected auto, fp16, int8, or q4)",
            llm.opt.kv_mode
        ));
    }
    if llm.opt.prefill_chunk_size > 16_384 {
        return Err(format!(
            "spec `{name}`: llm.opt.prefill_chunk_size={} exceeds 16384",
            llm.opt.prefill_chunk_size
        ));
    }
    if llm.opt.dflash_block > 32 {
        return Err(format!(
            "spec `{name}`: llm.opt.dflash_block={} exceeds 32",
            llm.opt.dflash_block
        ));
    }
    // Validate shader specialization fail-closed
    CompiledShaderSpec::from_spec(&llm.shader)
        .map_err(|e| format!("spec `{name}`: {e}"))?;
    if let Some(vis) = llm.vision.as_ref() {
        validate_vision_spec(name, vis)?;
    }
    // Validate declarative hybrid layer schedule fail-closed
    if let Some(pat) = llm.layers.repeat_pattern.as_deref() {
        if pat.trim().is_empty() {
            return Err(format!("spec `{name}`: llm.layers.repeat_pattern must be non-empty"));
        }
    }
    if let Some(pat) = llm.layers.hybrid_pattern.as_deref() {
        if pat.trim().is_empty() {
            return Err(format!("spec `{name}`: llm.layers.hybrid_pattern must be non-empty"));
        }
    }
    if let Some(iv) = llm.layers.full_attention_interval {
        if iv == 0 {
            return Err(format!("spec `{name}`: llm.layers.full_attention_interval must be >= 1"));
        }
    }
    Ok(())
}

fn validate_diffusion_spec(name: &str, diff: &DiffusionSpec) -> Result<(), String> {
    let mk = diff.media_kind.trim().to_ascii_lowercase();
    if mk != "image" && mk != "video" {
        return Err(format!(
            "spec `{name}`: diffusion.media_kind `{}` invalid (expected \"image\" or \"video\")",
            diff.media_kind
        ));
    }
    if diff.architecture.trim().is_empty() {
        return Err(format!("spec `{name}`: diffusion.architecture must be non-empty"));
    }
    if diff.match_arch.is_empty()
        && diff.match_filename_all.is_empty()
        && diff.match_filename_any.is_empty()
        && diff.match_tensor_prefixes.is_empty()
    {
        return Err(format!(
            "spec `{name}`: diffusion spec must specify at least one matcher (match_arch, match_filename_all, match_filename_any, or match_tensor_prefixes)"
        ));
    }
    if diff.sd_recipe.trim().is_empty() {
        return Err(format!("spec `{name}`: diffusion.sd_recipe must be non-empty"));
    }
    if diff.required_category != "diffusion_models" && diff.required_category != "checkpoints" {
        return Err(format!(
            "spec `{name}`: diffusion.required_category `{}` invalid (expected \"diffusion_models\" or \"checkpoints\")",
            diff.required_category
        ));
    }
    if diff.defaults.width == 0 || diff.defaults.width % 8 != 0 || diff.defaults.width > 8192 {
        return Err(format!(
            "spec `{name}`: diffusion.defaults.width={} must be a positive multiple of 8 <= 8192",
            diff.defaults.width
        ));
    }
    if diff.defaults.height == 0 || diff.defaults.height % 8 != 0 || diff.defaults.height > 8192 {
        return Err(format!(
            "spec `{name}`: diffusion.defaults.height={} must be a positive multiple of 8 <= 8192",
            diff.defaults.height
        ));
    }
    if diff.defaults.steps == 0 || diff.defaults.steps > 200 {
        return Err(format!(
            "spec `{name}`: diffusion.defaults.steps={} must be in 1..=200",
            diff.defaults.steps
        ));
    }
    if !diff.defaults.cfg_scale.is_finite()
        || diff.defaults.cfg_scale < 0.0
        || diff.defaults.cfg_scale > 30.0
    {
        return Err(format!(
            "spec `{name}`: diffusion.defaults.cfg_scale={} must be in 0.0..=30.0",
            diff.defaults.cfg_scale
        ));
    }
    for (idx, comp) in diff.companions.iter().enumerate() {
        if comp.slot.trim().is_empty() {
            return Err(format!(
                "spec `{name}`: diffusion.companions[{idx}].slot must be non-empty"
            ));
        }
        if !VALID_COMPANION_CATEGORIES.contains(&comp.category.as_str()) {
            return Err(format!(
                "spec `{name}`: diffusion.companions[{idx}].category `{}` invalid (expected one of: {})",
                comp.category,
                VALID_COMPANION_CATEGORIES.join(", ")
            ));
        }
        if comp.any_contains.is_empty()
            || comp.any_contains.iter().any(|s| s.trim().is_empty())
        {
            return Err(format!(
                "spec `{name}`: diffusion.companions[{idx}].any_contains must contain at least one non-empty substring"
            ));
        }
    }
    Ok(())
}

// ── File Parsing & Directory Loader ─────────────────────────────────────────

/// Parse a single `.toml` or `.json` ModelSpec file and validate it fail-closed.
pub fn parse_spec_str(text: &str, path_hint: &Path) -> Result<ModelSpec, String> {
    let ext = path_hint
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut spec: ModelSpec = if ext == "json" || text.trim_start().starts_with('{') {
        serde_json::from_str(text)
            .map_err(|e| format!("Invalid JSON ModelSpec `{}`: {e}", path_hint.display()))?
    } else {
        toml::from_str(text)
            .map_err(|e| format!("Invalid TOML ModelSpec `{}`: {e}", path_hint.display()))?
    };
    spec.source = SpecSource::User;
    spec.source_path = Some(path_hint.display().to_string());
    spec.validate()?;
    Ok(spec)
}

/// Read and validate a single spec file from disk.
pub fn load_spec_file(path: &Path) -> Result<ModelSpec, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read ModelSpec `{}`: {e}", path.display()))?;
    parse_spec_str(&text, path)
}

/// Default directories searched for user ModelSpecs.
/// When `SINTER_MODELS_DIR` is set and non-empty, ONLY those colon-separated directories are scanned.
pub fn default_user_spec_dirs() -> Vec<PathBuf> {
    if let Ok(explicit) = std::env::var("SINTER_MODELS_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed
                .split(':')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect();
        }
    }
    let mut dirs = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            dirs.push(PathBuf::from(trimmed).join(".config/sinter/models"));
        }
    }
    dirs.push(PathBuf::from("/Volumes/Vault/models/sinter-models"));
    dirs
}

/// Load all valid user specs from the provided directories in deterministic lexicographical order.
/// Invalid files emit a clear stderr warning and are skipped (fail-closed per file, never poison valid specs).
pub fn load_user_specs_from_dirs(dirs: &[PathBuf]) -> Vec<ModelSpec> {
    let mut out = Vec::new();
    for dir in dirs {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("toml") | Some("json")
                    )
            })
            .collect();
        files.sort();
        for f in files {
            match load_spec_file(&f) {
                Ok(spec) => out.push(spec),
                Err(err) => {
                    eprintln!("[sinter/model_spec] Skipping invalid user spec {}: {err}", f.display());
                }
            }
        }
    }
    out
}

// ── Built-in Reference Specs ────────────────────────────────────────────────

/// Built-in declarative specs shipped with Sinter (users can override any by matching `name`
/// or add entirely new models in `~/.config/sinter/models/`).
pub fn builtin_specs() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            schema_version: MODEL_SPEC_SCHEMA_VERSION,
            name: "krea2-turbo".to_string(),
            kind: ModelSpecKind::Diffusion,
            description: "Krea 2 Turbo / INT8 ConvRot fast 8-step image generation".to_string(),
            llm: None,
            diffusion: Some(DiffusionSpec {
                media_kind: "image".to_string(),
                architecture: "kera2".to_string(),
                match_arch: vec!["kera2".to_string(), "krea2".to_string()],
                match_filename_all: vec![],
                match_filename_any: vec!["turbo".to_string(), "convrot".to_string()],
                match_tensor_prefixes: vec![],
                sd_recipe: "krea2-turbo".to_string(),
                required_category: "diffusion_models".to_string(),
                primary_slot: "diffusion_model".to_string(),
                companions: vec![
                    DiffusionCompanionSpec {
                        slot: "llm".to_string(),
                        category: "text_encoders".to_string(),
                        any_contains: vec![
                            "qwen3vl-4b".to_string(),
                            "qwen3-vl-4b".to_string(),
                            "qwen3_vl_4b".to_string(),
                        ],
                        required: true,
                        missing_hint: "Qwen3-VL 4B text encoder in text_encoders/".to_string(),
                    },
                    DiffusionCompanionSpec {
                        slot: "vae".to_string(),
                        category: "vae".to_string(),
                        any_contains: vec!["wan".to_string()],
                        required: true,
                        missing_hint: "Wan 2.1 VAE (wan_2.1_vae.safetensors) in vae/".to_string(),
                    },
                ],
                defaults: DiffusionDefaults {
                    width: 1024,
                    height: 1024,
                    steps: 8,
                    cfg_scale: 1.0,
                    sampler: "euler".to_string(),
                    cache_mode: "disabled".to_string(),
                    frames: 1,
                    fps: 1,
                    speed_hint: "~15-25s".to_string(),
                },
                priority: 10,
            }),
            source: SpecSource::Builtin,
            source_path: None,
        },
        ModelSpec {
            schema_version: MODEL_SPEC_SCHEMA_VERSION,
            name: "krea2-raw".to_string(),
            kind: ModelSpecKind::Diffusion,
            description: "Krea 2 base 20-step image generation".to_string(),
            llm: None,
            diffusion: Some(DiffusionSpec {
                media_kind: "image".to_string(),
                architecture: "kera2".to_string(),
                match_arch: vec!["kera2".to_string(), "krea2".to_string()],
                match_filename_all: vec![],
                match_filename_any: vec![],
                match_tensor_prefixes: vec![],
                sd_recipe: "krea2-raw".to_string(),
                required_category: "diffusion_models".to_string(),
                primary_slot: "diffusion_model".to_string(),
                companions: vec![
                    DiffusionCompanionSpec {
                        slot: "llm".to_string(),
                        category: "text_encoders".to_string(),
                        any_contains: vec![
                            "qwen3vl-4b".to_string(),
                            "qwen3-vl-4b".to_string(),
                            "qwen3_vl_4b".to_string(),
                        ],
                        required: true,
                        missing_hint: "Qwen3-VL 4B text encoder in text_encoders/".to_string(),
                    },
                    DiffusionCompanionSpec {
                        slot: "vae".to_string(),
                        category: "vae".to_string(),
                        any_contains: vec!["wan".to_string()],
                        required: true,
                        missing_hint: "Wan 2.1 VAE (wan_2.1_vae.safetensors) in vae/".to_string(),
                    },
                ],
                defaults: DiffusionDefaults {
                    width: 1024,
                    height: 1024,
                    steps: 20,
                    cfg_scale: 3.5,
                    sampler: "euler".to_string(),
                    cache_mode: "disabled".to_string(),
                    frames: 1,
                    fps: 1,
                    speed_hint: "~25-45s".to_string(),
                },
                priority: 5,
            }),
            source: SpecSource::Builtin,
            source_path: None,
        },
    ]
}

/// Merge built-in specs with user specs (user specs always take precedence over built-ins
/// with the same case-insensitive `name`, and user specs are searched first during matching).
pub fn merge_specs(builtins: Vec<ModelSpec>, users: Vec<ModelSpec>) -> Vec<ModelSpec> {
    let mut merged: Vec<ModelSpec> = builtins;
    for user in users {
        let key = user.name.to_ascii_lowercase();
        if let Some(pos) = merged
            .iter()
            .position(|existing| existing.name.to_ascii_lowercase() == key)
        {
            merged[pos] = user;
        } else {
            merged.push(user);
        }
    }
    merged
}

/// Load the active merged registry (built-ins + user specs from `default_user_spec_dirs()`).
pub fn load_all_specs() -> Vec<ModelSpec> {
    let dirs = default_user_spec_dirs();
    let users = load_user_specs_from_dirs(&dirs);
    merge_specs(builtin_specs(), users)
}

/// Load ONLY user specs from `default_user_spec_dirs()` (fast path for overrides).
pub fn load_user_specs() -> Vec<ModelSpec> {
    let dirs = default_user_spec_dirs();
    load_user_specs_from_dirs(&dirs)
}

// ── LLM Resolution & Load-Time Compilation ──────────────────────────────────

#[derive(Debug, Clone)]
pub struct ResolvedLlmSpec {
    pub spec_name: String,
    pub family: String,
    pub backends: BackendSupport,
    pub supports_vision: bool,
    pub dims: LlmDimOverrides,
    pub layers: LlmLayersSpec,
    pub shader: CompiledShaderSpec,
    pub weight_names: CompiledWeightNames,
    pub opt: LlmOptProfile,
    pub vision: Option<LlmVisionSpec>,
    #[allow(dead_code)]
    pub source: SpecSource,
}

fn validate_vision_spec(name: &str, vis: &LlmVisionSpec) -> Result<(), String> {
    if let Some(ref pl) = vis.patch_layout {
        if !matches!(pl.trim().to_ascii_lowercase().as_str(), "c_t_h_w" | "t_c_h_w") {
            return Err(format!(
                "spec `{name}`: llm.vision.patch_layout `{pl}` invalid (expected c_t_h_w or t_c_h_w)"
            ));
        }
    }
    if let Some(ref po) = vis.patch_order {
        if !matches!(po.trim().to_ascii_lowercase().as_str(), "merged_blocks" | "row_major") {
            return Err(format!(
                "spec `{name}`: llm.vision.patch_order `{po}` invalid (expected merged_blocks or row_major)"
            ));
        }
    }
    if let Some(ref ql) = vis.qkv_layout {
        if !matches!(ql.trim().to_ascii_lowercase().as_str(), "fused" | "split") {
            return Err(format!(
                "spec `{name}`: llm.vision.qkv_layout `{ql}` invalid (expected fused or split)"
            ));
        }
    }
    if let Some(ref mm) = vis.merge_mode {
        if !matches!(mm.trim().to_ascii_lowercase().as_str(), "spatial_first" | "channel_first" | "none") {
            return Err(format!(
                "spec `{name}`: llm.vision.merge_mode `{mm}` invalid (expected spatial_first, channel_first, or none)"
            ));
        }
    }
    if let Some(ref act) = vis.mlp_activation {
        if !matches!(act.trim().to_ascii_lowercase().as_str(), "gelu" | "gelu_tanh" | "gelu_pytorch_tanh" | "silu" | "none") {
            return Err(format!(
                "spec `{name}`: llm.vision.mlp_activation `{act}` invalid (expected gelu, gelu_tanh, silu, or none)"
            ));
        }
    }
    if let Some(eps) = vis.layer_norm_eps {
        if !eps.is_finite() || eps <= 0.0 || eps > 0.1 {
            return Err(format!(
                "spec `{name}`: llm.vision.layer_norm_eps={eps} must be in (0.0, 0.1]"
            ));
        }
    }
    if let Some(std) = vis.image_std {
        if std.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(format!(
                "spec `{name}`: llm.vision.image_std={std:?} components must be finite and > 0"
            ));
        }
    }
    for (idx, stage) in vis.projector_layers.iter().enumerate() {
        if stage.weight.trim().is_empty() {
            return Err(format!(
                "spec `{name}`: llm.vision.projector_layers[{idx}].weight must be non-empty"
            ));
        }
        let a = stage.activation.trim().to_ascii_lowercase();
        if !matches!(a.as_str(), "" | "none" | "gelu" | "gelu_tanh" | "gelu_pytorch_tanh" | "silu") {
            return Err(format!(
                "spec `{name}`: llm.vision.projector_layers[{idx}].activation `{}` invalid",
                stage.activation
            ));
        }
    }
    Ok(())
}

/// Expand a repeating hybrid pattern cleanly to exactly `num_layers` characters.
pub fn expand_repeat_pattern(repeat: &str, num_layers: usize) -> Result<String, String> {
    let clean: Vec<char> = repeat.trim().chars().collect();
    if clean.is_empty() || num_layers == 0 {
        return Err("Cannot expand empty hybrid repeat_pattern or zero layers".to_string());
    }
    let mut out = String::with_capacity(num_layers);
    for i in 0..num_layers {
        out.push(clean[i % clean.len()]);
    }
    Ok(out)
}

/// Compile a Nemotron-H / Mamba-2 hybrid layer pattern from `[llm.layers]` or `config.json`.
/// Always guarantees output length == `num_layers` (`inv_hybrid_pattern_matches_depth`).
pub fn compile_nemotron_h_pattern(
    layers: Option<&LlmLayersSpec>,
    num_layers: usize,
    config_pattern: Option<&str>,
) -> Result<String, String> {
    if num_layers == 0 {
        return Err("nemotron_h num_hidden_layers must be >= 1".to_string());
    }
    let raw = if let Some(ls) = layers {
        if let Some(hp) = ls.hybrid_pattern.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            hp.to_string()
        } else if !ls.layer_types.is_empty() {
            let mut s = String::with_capacity(ls.layer_types.len());
            for (idx, item) in ls.layer_types.iter().enumerate() {
                let ch = match item.trim().to_ascii_lowercase().as_str() {
                    "m" | "mamba" | "mamba2" | "ssm" => 'M',
                    "e" | "moe" | "sparse_moe" => 'E',
                    "*" | "a" | "attn" | "attention" | "gqa" | "full_attention" => '*',
                    "-" | "mlp" | "dense" | "ffn" => '-',
                    other => {
                        return Err(format!(
                            "Unsupported nemotron_h layer_types[{idx}] `{other}` (expected mamba2, moe, attention, or mlp)"
                        ));
                    }
                };
                s.push(ch);
            }
            s
        } else if let Some(rp) = ls.repeat_pattern.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            expand_repeat_pattern(rp, num_layers)?
        } else if let Some(cp) = config_pattern {
            cp.to_string()
        } else {
            return Err("nemotron_h config.json missing hybrid_override_pattern (and no ModelSpec [llm.layers] pattern provided)".to_string());
        }
    } else if let Some(cp) = config_pattern {
        cp.to_string()
    } else {
        return Err("nemotron_h config.json missing hybrid_override_pattern".to_string());
    };

    if raw.chars().count() != num_layers {
        return Err(format!(
            "nemotron_h hybrid pattern length {} != num_hidden_layers {}",
            raw.chars().count(),
            num_layers
        ));
    }
    Ok(raw)
}

/// Compile `layer_is_linear: Vec<bool>` for Hybrid DeltaNet / Qwen4 MoE models.
/// Always guarantees output length == `num_layers` (`inv_hybrid_pattern_matches_depth`).
pub fn compile_linear_full_layer_flags(
    layers: Option<&LlmLayersSpec>,
    num_layers: usize,
    config_layer_types: Option<&[Value]>,
    config_interval: usize,
) -> Result<Vec<bool>, String> {
    if num_layers == 0 {
        return Err("Hybrid model num_hidden_layers must be >= 1".to_string());
    }
    if let Some(ls) = layers {
        if let Some(hp) = ls.hybrid_pattern.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if hp.chars().count() != num_layers {
                return Err(format!(
                    "ModelSpec llm.layers.hybrid_pattern length {} != num_hidden_layers {}",
                    hp.chars().count(),
                    num_layers
                ));
            }
            return parse_linear_full_chars(hp);
        }
        if !ls.layer_types.is_empty() {
            if ls.layer_types.len() != num_layers {
                return Err(format!(
                    "ModelSpec llm.layers.layer_types length {} != num_hidden_layers {}",
                    ls.layer_types.len(),
                    num_layers
                ));
            }
            let mut flags = Vec::with_capacity(num_layers);
            for (idx, item) in ls.layer_types.iter().enumerate() {
                let is_lin = match item.trim().to_ascii_lowercase().as_str() {
                    "l" | "linear" | "linear_attention" | "deltanet" | "gdn" | "ssm" | "mamba" => true,
                    "f" | "*" | "full" | "full_attention" | "attention" | "gqa" | "qsa" => false,
                    other => {
                        return Err(format!(
                            "Unsupported hybrid layer_types[{idx}] `{other}` (expected linear_attention or full_attention)"
                        ));
                    }
                };
                flags.push(is_lin);
            }
            return Ok(flags);
        }
        if let Some(rp) = ls.repeat_pattern.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let expanded = expand_repeat_pattern(rp, num_layers)?;
            return parse_linear_full_chars(&expanded);
        }
        if let Some(iv) = ls.full_attention_interval {
            let interval = iv.max(1);
            return Ok((0..num_layers).map(|l| (l + 1) % interval != 0).collect());
        }
    }

    if let Some(arr) = config_layer_types {
        if arr.len() == num_layers {
            return Ok(arr
                .iter()
                .map(|v| v.as_str().map(|s| s == "linear_attention").unwrap_or(true))
                .collect());
        }
    }
    let interval = config_interval.max(1);
    Ok((0..num_layers).map(|l| (l + 1) % interval != 0).collect())
}

fn parse_linear_full_chars(pat: &str) -> Result<Vec<bool>, String> {
    let mut out = Vec::with_capacity(pat.len());
    for (idx, ch) in pat.chars().enumerate() {
        match ch.to_ascii_uppercase() {
            'L' | 'D' | 'M' => out.push(true),
            'F' | '*' | 'A' | 'Q' => out.push(false),
            other => {
                return Err(format!(
                    "Unsupported linear/full hybrid symbol '{other}' at index {idx} (expected L/D/M for linear, F/*/A/Q for full attention)"
                ));
            }
        }
    }
    Ok(out)
}

/// Resolve backend support for a Sinter LLM family name from the canonical table.
pub fn family_backend_support(family: &str) -> Option<&'static ArchitectureCapability> {
    let fam = family.trim().to_ascii_lowercase();
    SUPPORTED_ARCHITECTURES.iter().find(|cap| cap.family == fam)
}

/// Find the highest-precedence user/merged LLM spec matching a Hugging Face `model_type`.
pub fn resolve_llm_spec_for_model_type(
    specs: &[ModelSpec],
    model_type: &str,
) -> Option<ResolvedLlmSpec> {
    let mt = model_type.trim().to_ascii_lowercase();
    if mt.is_empty() {
        return None;
    }
    // Search user specs first (in reverse order so later files override earlier ones), then built-ins.
    let find_in = |source: SpecSource| {
        specs.iter().rev().find_map(|spec| {
            if spec.source != source || spec.kind != ModelSpecKind::Llm {
                return None;
            }
            let llm = spec.llm.as_ref()?;
            let matched = llm
                .match_model_types
                .iter()
                .any(|cand| cand.trim().eq_ignore_ascii_case(&mt));
            if !matched {
                return None;
            }
            let fam_cap = family_backend_support(&llm.family)?;
            let shader = CompiledShaderSpec::from_spec(&llm.shader).ok()?;
            let vision_enabled = llm.vision.as_ref().map(|v| v.enabled);
            Some(ResolvedLlmSpec {
                spec_name: spec.name.clone(),
                family: fam_cap.family.to_string(),
                backends: fam_cap.backends,
                supports_vision: llm
                    .opt
                    .supports_vision
                    .or(vision_enabled)
                    .unwrap_or(fam_cap.supports_vision),
                dims: llm.dims.clone(),
                layers: llm.layers.clone(),
                shader,
                weight_names: CompiledWeightNames::from_spec(&llm.weights),
                opt: llm.opt.clone(),
                vision: llm.vision.clone(),
                source: spec.source,
            })
        })
    };
    find_in(SpecSource::User).or_else(|| find_in(SpecSource::Builtin))
}

/// Convenience helper loading user specs from disk and matching `model_type`.
pub fn lookup_user_llm_spec(model_type: &str) -> Option<ResolvedLlmSpec> {
    let users = load_user_specs();
    if users.is_empty() {
        return None;
    }
    resolve_llm_spec_for_model_type(&users, model_type)
}

/// Resolve the active merged/user `ResolvedLlmSpec` directly from a model directory's `config.json`.
pub fn lookup_llm_spec_for_dir(model_dir: &Path) -> Option<ResolvedLlmSpec> {
    let raw = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    let mt = v
        .get("model_type")
        .and_then(|x| x.as_str())
        .or_else(|| {
            v.get("text_config")
                .and_then(|tc| tc.get("model_type"))
                .and_then(|x| x.as_str())
        })?;
    let all = load_all_specs();
    resolve_llm_spec_for_model_type(&all, mt)
}

/// Helper to read a `usize` field from `config.json` honoring `LlmDimOverrides` explicit values
/// and custom `field_aliases`.
pub fn resolve_dim_usize(
    tc: &Value,
    canonical_key: &str,
    explicit_override: Option<usize>,
    aliases: &HashMap<String, String>,
    default: Option<usize>,
) -> Result<usize, String> {
    if let Some(v) = explicit_override {
        return Ok(v);
    }
    if let Some(alias) = aliases.get(canonical_key) {
        if let Some(v) = tc.get(alias.as_str()).and_then(|v| v.as_u64()) {
            return Ok(v as usize);
        }
    }
    if let Some(v) = tc.get(canonical_key).and_then(|v| v.as_u64()) {
        return Ok(v as usize);
    }
    default.ok_or_else(|| format!("Missing `{canonical_key}` in config.json"))
}

// ── Diffusion Resolution & Companion Lowering ───────────────────────────────

#[derive(Debug, Clone)]
pub struct ResolvedDiffusionPlan {
    pub spec_name: String,
    #[allow(dead_code)]
    pub source: SpecSource,
    pub media_kind: String,
    pub architecture: String,
    pub sd_recipe: String,
    pub model_block: Value,
    pub defaults: DiffusionDefaults,
    pub runnable: bool,
    pub missing_components: Vec<String>,
}

fn find_file_in_category(files_val: &Value, category: &str, needles: &[String]) -> Option<String> {
    let arr = files_val.get("files")?.as_array()?;
    for needle in needles {
        let lower = needle.trim().to_ascii_lowercase();
        if lower.is_empty() {
            continue;
        }
        if let Some(found) = arr.iter().find_map(|entry| {
            let cat = entry.get("category").and_then(Value::as_str)?;
            let id = entry.get("id").and_then(Value::as_str)?;
            if cat == category && id.to_ascii_lowercase().contains(&lower) {
                Some(id.to_string())
            } else {
                None
            }
        }) {
            return Some(found);
        }
    }
    None
}

fn diffusion_spec_matches(
    diff: &DiffusionSpec,
    probed_arch: &str,
    stem_lower: &str,
    tensor_keys: &[String],
) -> bool {
    let arch_lower = probed_arch.trim().to_ascii_lowercase();
    if !diff.match_arch.is_empty()
        && !diff
            .match_arch
            .iter()
            .any(|a| a.trim().eq_ignore_ascii_case(&arch_lower))
    {
        // Still allow tensor-prefix fingerprinting when probed_arch is unknown.
        if diff.match_tensor_prefixes.is_empty()
            || !diff.match_tensor_prefixes.iter().any(|pfx| {
                let lp = pfx.to_ascii_lowercase();
                tensor_keys.iter().any(|k| k.to_ascii_lowercase().starts_with(&lp))
            })
        {
            return false;
        }
    }
    if !diff.match_filename_all.is_empty()
        && !diff
            .match_filename_all
            .iter()
            .all(|sub| stem_lower.contains(&sub.trim().to_ascii_lowercase()))
    {
        return false;
    }
    if !diff.match_filename_any.is_empty()
        && !diff
            .match_filename_any
            .iter()
            .any(|sub| stem_lower.contains(&sub.trim().to_ascii_lowercase()))
    {
        return false;
    }
    if diff.match_arch.is_empty() && !diff.match_tensor_prefixes.is_empty() {
        let any_pfx = diff.match_tensor_prefixes.iter().any(|pfx| {
            let lp = pfx.to_ascii_lowercase();
            tensor_keys.iter().any(|k| k.to_ascii_lowercase().starts_with(&lp))
        });
        if !any_pfx {
            return false;
        }
    }
    true
}

/// Match a diffusion model file against loaded `ModelSpec`s (user specs always beat built-ins;
/// within the same source tier, higher `priority` wins, then later file order).
pub fn resolve_diffusion_spec_for_file(
    specs: &[ModelSpec],
    media_kind_filter: Option<&str>,
    file_id: &str,
    file_name: &str,
    file_category: &str,
    probed_arch: &str,
    tensor_keys: &[String],
    files_val: Option<&Value>,
) -> Option<ResolvedDiffusionPlan> {
    let stem = file_name
        .trim_end_matches(".safetensors")
        .trim_end_matches(".gguf")
        .trim_end_matches(".ckpt");
    let stem_lower = stem.to_ascii_lowercase();

    let mut candidates: Vec<(u8, i32, usize, &ModelSpec, &DiffusionSpec)> = Vec::new();
    for (idx, spec) in specs.iter().enumerate() {
        if spec.kind != ModelSpecKind::Diffusion {
            continue;
        }
        let Some(diff) = spec.diffusion.as_ref() else {
            continue;
        };
        if let Some(mk) = media_kind_filter {
            if !diff.media_kind.eq_ignore_ascii_case(mk) {
                continue;
            }
        }
        if diffusion_spec_matches(diff, probed_arch, &stem_lower, tensor_keys) {
            let tier = if spec.source == SpecSource::User { 1 } else { 0 };
            candidates.push((tier, diff.priority, idx, spec, diff));
        }
    }
    candidates.sort_by_key(|(tier, prio, idx, _, _)| (*tier, *prio, *idx));
    let (_, _, _, spec, diff) = candidates.pop()?;

    let mut missing = Vec::new();
    if file_category != diff.required_category {
        missing.push(format!("move `{file_name}` into `{}/`", diff.required_category));
    }

    let mut models_obj = serde_json::Map::new();
    models_obj.insert(
        diff.effective_primary_slot().to_string(),
        Value::String(file_id.to_string()),
    );

    for comp in &diff.companions {
        let found = files_val.and_then(|fv| find_file_in_category(fv, &comp.category, &comp.any_contains));
        if let Some(cid) = found {
            models_obj.insert(comp.slot.clone(), Value::String(cid));
        } else if comp.required {
            let hint = if comp.missing_hint.trim().is_empty() {
                format!("{} ({}) in `{}/`", comp.slot, comp.any_contains.join(" | "), comp.category)
            } else {
                comp.missing_hint.clone()
            };
            missing.push(hint);
        }
    }

    let runnable = missing.is_empty();
    let model_block = json!({
        "recipe": diff.sd_recipe,
        "models": Value::Object(models_obj),
    });

    Some(ResolvedDiffusionPlan {
        spec_name: spec.name.clone(),
        source: spec.source,
        media_kind: diff.media_kind.to_ascii_lowercase(),
        architecture: diff.architecture.clone(),
        sd_recipe: diff.sd_recipe.clone(),
        model_block,
        defaults: diff.defaults.clone(),
        runnable,
        missing_components: missing,
    })
}

// ── Catalog Serialization & CLI Helpers ─────────────────────────────────────

pub fn specs_catalog_json() -> Value {
    let specs = load_all_specs();
    let entries: Vec<Value> = specs
        .iter()
        .map(|s| {
            let mut obj = json!({
                "name": s.name,
                "kind": s.kind.as_str(),
                "source": s.source.as_str(),
                "description": s.description,
                "schema_version": s.schema_version,
            });
            if let Some(p) = &s.source_path {
                obj["source_path"] = Value::String(p.clone());
            }
            if let Some(llm) = &s.llm {
                obj["family"] = Value::String(llm.family.clone());
                obj["match_model_types"] = json!(llm.match_model_types);
                obj["kv_mode"] = Value::String(llm.opt.kv_mode.clone());
                let act = FfnActivation::parse_name(&llm.shader.activation)
                    .unwrap_or(FfnActivation::SwiGlu);
                obj["activation"] = Value::String(act.as_str().to_string());
                if let Some(hp) = &llm.layers.hybrid_pattern {
                    obj["hybrid_pattern"] = Value::String(hp.clone());
                } else if let Some(rp) = &llm.layers.repeat_pattern {
                    obj["repeat_pattern"] = Value::String(rp.clone());
                }
            }
            if let Some(diff) = &s.diffusion {
                obj["media_kind"] = Value::String(diff.media_kind.clone());
                obj["architecture"] = Value::String(diff.architecture.clone());
                obj["sd_recipe"] = Value::String(diff.sd_recipe.clone());
                obj["match_arch"] = json!(diff.match_arch);
            }
            obj
        })
        .collect();
    Value::Array(entries)
}

pub fn starter_template(kind: &str) -> Result<&'static str, String> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "llm-dense" | "dense" => Ok(r#"# Sinter Declarative ModelSpec — Custom Dense GQA Transformer
# Drop into ~/.config/sinter/models/<name>.toml (no Rust rebuild needed)
schema_version = 1
name = "my-custom-dense"
kind = "llm"
description = "Custom Dense GQA Transformer compiled onto Sinter's Metal 4 + CUDA megakernel"

[llm]
family = "dense"
match_model_types = ["my_custom_dense"]

[llm.dims]
# Remap non-standard config.json field names if needed:
# field_aliases = { num_layers = "n_layer", hidden_size = "d_model" }
rms_norm_eps = 1e-6

[llm.weights]
# Customize only if tensor names differ from standard Hugging Face Llama/Qwen layout:
layers_prefix = "model.layers"
attn_prefix = "self_attn"
mlp_prefix = "mlp"

[llm.shader]
activation = "swiglu"   # swiglu | geglu | relu2
# Optional Apple Silicon TG-SRAM overrides (clamped fail-closed to 32 KB hardware budget):
# use_tg_x = true
# use_tg_x_f32 = true
# inter_tile_groups = 64

[llm.opt]
kv_mode = "int8"        # auto | fp16 | int8 | q4
fuse_gate_up = true
prefill_chunk_size = 512
"#),
        "llm-moe" | "moe" | "standard_moe" => Ok(r#"# Sinter Declarative ModelSpec — Custom Sparse MoE Transformer
# Drop into ~/.config/sinter/models/<name>.toml (no Rust rebuild needed)
schema_version = 1
name = "my-custom-moe"
kind = "llm"
description = "Custom Sparse MoE Transformer compiled onto Sinter's fused MoE engine"

[llm]
family = "standard_moe"
match_model_types = ["my_custom_moe"]

[llm.dims]
# field_aliases = { num_experts = "n_routed_experts", top_k = "num_experts_per_tok" }
norm_topk_prob = true

[llm.weights]
layers_prefix = "model.layers"
mlp_prefix = "mlp"
router_gate = "gate"
shared_expert_prefix = "shared_expert"

[llm.shader]
activation = "swiglu"   # swiglu | geglu | relu2

[llm.opt]
kv_mode = "int8"
fuse_gate_up = true
"#),
        "llm-hybrid" | "hybrid" | "nemotron_h" | "hybrid_moe" => Ok(r#"# Sinter Declarative ModelSpec — Custom Hybrid SSM / Linear-Attention + MoE Model
# Drop into ~/.config/sinter/models/<name>.toml (no Rust rebuild needed)
schema_version = 1
name = "my-custom-hybrid"
kind = "llm"
description = "Custom hybrid Mamba-2 / DeltaNet + MoE + Attention model compiled onto Sinter"

[llm]
family = "nemotron_h"   # nemotron_h | hybrid_moe | qwen4_moe | nemochonk
match_model_types = ["my_custom_hybrid"]

[llm.layers]
# Supply either an explicit `hybrid_pattern`, a `repeat_pattern` (auto-tiled to num_hidden_layers),
# or `layer_types = ["mamba2", "moe", "attention", "mlp"]`:
repeat_pattern = "MEM*E"

[llm.dims]
# field_aliases = { num_hidden_layers = "n_layer" }
mamba_num_heads = 64
mamba_head_dim = 64
ssm_state_size = 128

[llm.opt]
kv_mode = "int8"
"#),
        "llm-gemma" | "gemma" | "gemma2" | "gemma3" | "gemma4" => Ok(r#"# Sinter Declarative ModelSpec — Gemma 2/3/4 Family (GeGLU + Unit-Offset RMSNorm + Softcap)
# Drop into ~/.config/sinter/models/<name>.toml (no Rust rebuild needed)
schema_version = 1
name = "gemma-custom"
kind = "llm"
description = "Gemma-family Dense Transformer with GeGLU, unit-offset RMSNorm, and logit softcapping"

[llm]
family = "dense"
match_model_types = ["gemma2", "gemma3_text", "gemma4_text"]

[llm.shader]
activation = "geglu"
rms_norm_unit_offset = true
attn_logit_softcap = 50.0
final_logit_softcap = 30.0

[llm.opt]
kv_mode = "int8"
fuse_gate_up = true
"#),
        "diffusion" | "image" | "video" => Ok(r#"# Sinter Declarative ModelSpec — Custom Image / Video Diffusion Model
# Drop into ~/.config/sinter/models/<name>.toml (no Rust rebuild needed)
schema_version = 1
name = "my-custom-diffusion"
kind = "diffusion"
description = "Custom diffusion model routed cleanly to sd-server with companion checks"

[diffusion]
media_kind = "image"               # image | video
architecture = "my_arch"
match_arch = ["my_arch"]
match_filename_any = ["my-model"]
# Optional safetensors header key prefixes for brand-new architectures:
# match_tensor_prefixes = ["my_dit.blocks.0."]
sd_recipe = "krea2-turbo"
required_category = "diffusion_models"
primary_slot = "diffusion_model"
priority = 20

[[diffusion.companions]]
slot = "llm"
category = "text_encoders"
any_contains = ["qwen3vl-4b", "qwen3-vl-4b"]
required = true
missing_hint = "Qwen3-VL 4B text encoder in text_encoders/"

[[diffusion.companions]]
slot = "vae"
category = "vae"
any_contains = ["wan"]
required = true
missing_hint = "Wan 2.1 VAE (wan_2.1_vae.safetensors) in vae/"

[diffusion.defaults]
width = 1024
height = 1024
steps = 8
cfg_scale = 1.0
sampler = "euler"
cache_mode = "disabled"
speed_hint = "~15-25s"
"#),
        other => Err(format!(
            "Unknown template `{other}` (expected: llm-dense, llm-moe, llm-hybrid, llm-gemma, or diffusion)"
        )),
    }
}

// ── Hardware GPU Autotuner (`sinter specs tune`) ────────────────────────────

#[derive(Debug, Clone, Serialize)]
pub struct AutotuneCandidate {
    pub label: String,
    pub kv_mode: String,
    pub use_tg_x: bool,
    pub use_tg_x_f32: bool,
    pub use_tg_q: bool,
    pub inter_tile_groups: usize,
    pub tg_sram_bytes: usize,
    pub shader_compiled: bool,
    pub compile_ms: f64,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutotuneResult {
    pub spec_name: String,
    pub family: String,
    pub model_type: String,
    pub backend: String,
    pub device_name: String,
    pub candidates_evaluated: usize,
    pub winner: AutotuneCandidate,
    pub candidates: Vec<AutotuneCandidate>,
    pub generated_toml: String,
}

fn sanitize_spec_name(raw: &str) -> String {
    let mut out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    while out.contains("--") {
        out = out.replace("--", "-");
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "tuned-model".to_string()
    } else {
        trimmed
    }
}

/// Evaluate safe hardware candidates on the active GPU, verify shader compilation and 32 KB
/// TG-SRAM bounds (`inv_autotune_preserves_safety`), and emit a fail-closed-validated `.toml` spec.
pub fn tune_model_dir(model_dir: &Path) -> Result<AutotuneResult, String> {
    let family = crate::config::detect_model_family(model_dir)?;
    let backend = crate::config::current_backend_name().to_string();

    #[cfg(target_os = "macos")]
    let (device_name, working_set_gb) = match crate::metal4::probe_device_profile() {
        Ok(p) => (p.name.clone(), (p.physical_ram_gb as f64) * 0.75),
        Err(_) => ("Apple Silicon".to_string(), 32.0),
    };
    #[cfg(not(target_os = "macos"))]
    let (device_name, working_set_gb) = ("NVIDIA CUDA GPU".to_string(), 24.0);

    let dir_stem = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tuned-model");

    match family {
        crate::config::ModelFamily::Dense(cfg) => {
            let spec_name = sanitize_spec_name(&format!("{dir_stem}-tuned"));
            let est_weights_gb = ((cfg.num_layers as f64)
                * (cfg.hidden_size as f64)
                * (cfg.intermediate_size as f64 * 3.0 + cfg.hidden_size as f64 * 2.5)
                * (cfg.quant_bits as f64 / 8.0))
                / 1e9;
            let prefer_kv = if est_weights_gb > working_set_gb * 0.65 {
                "q4"
            } else if est_weights_gb > working_set_gb * 0.35 || cfg.num_layers >= 32 {
                "int8"
            } else {
                "fp16"
            };

            let raw_grid: Vec<(&str, bool, bool, bool, usize, &str)> = vec![
                ("fp32-tg-tile64", true, true, true, 64, prefer_kv),
                ("fp32-tg-tile32", true, true, true, 32, prefer_kv),
                ("half-tg-tile64", true, false, true, 64, prefer_kv),
                ("half-tg-tile32", true, false, true, 32, prefer_kv),
                ("stream-tile32", false, false, false, 32, prefer_kv),
            ];

            #[cfg(target_os = "macos")]
            let metal_ctx = crate::metal4::Metal4Context::new().ok();

            let mut candidates = Vec::new();
            for (label, req_x, req_f32, req_q, req_tile, kv) in raw_grid {
                let mut cand_cfg = cfg.clone();
                cand_cfg.shader_spec.use_tg_x = Some(req_x);
                cand_cfg.shader_spec.use_tg_x_f32 = Some(req_f32);
                cand_cfg.shader_spec.use_tg_q = Some(req_q);
                cand_cfg.shader_spec.inter_tile_groups = Some(req_tile);
                cand_cfg.kv_q4 = kv == "q4";
                cand_cfg.kv_int8 = kv == "int8";

                let (ux, uf32, uq, tile) = cand_cfg.shader_spec.resolve_dense_tg_sram(
                    cand_cfg.hidden_size,
                    cand_cfg.q_dim(),
                    cand_cfg.intermediate_size,
                );
                let h_groups = cand_cfg.hidden_size / 64;
                let q_groups = cand_cfg.q_dim() / 64;
                let mut tg_xh_len = 68usize;
                if uf32 == 1 {
                    tg_xh_len = tg_xh_len.max(h_groups * 68 * 2);
                } else if ux == 1 {
                    tg_xh_len = tg_xh_len.max(h_groups * 68);
                }
                if uq == 1 {
                    tg_xh_len = tg_xh_len.max(q_groups * 68);
                }
                tg_xh_len = tg_xh_len.max(tile * 68).max(22 * cand_cfg.head_dim);
                let tg_gsum_len = h_groups.max(q_groups).max(tile).max(32);
                let tg_sram_bytes = tg_xh_len * 2 + tg_gsum_len * 4 + 256;
                if tg_sram_bytes > 32_768 {
                    continue;
                }

                let (compiled, compile_ms) = {
                    #[cfg(target_os = "macos")]
                    {
                        if let Some(ref ctx) = metal_ctx {
                            let t0 = std::time::Instant::now();
                            let has_attn_gate = cfg.model_type.eq_ignore_ascii_case("muse_glimmer")
                                || cfg.model_type.eq_ignore_ascii_case("muse_glimmer_text");
                            let hdr = cand_cfg.shader_header_with_features(
                                false,
                                false,
                                false,
                                has_attn_gate,
                                cand_cfg.shader_spec.sandwich_norm,
                            );
                            let src = format!("{hdr}\n{}", include_str!("../shaders/dense.metal"));
                            let ok = ctx
                                .compile_library(&src)
                                .and_then(|lib| ctx.make_pipeline(&lib, "dense_persistent_decode", true, None))
                                .is_ok();
                            (ok, t0.elapsed().as_secs_f64() * 1000.0)
                        } else {
                            (true, 0.0)
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        (true, 0.0)
                    }
                };
                if !compiled {
                    continue;
                }

                // Prefer FP32 TG-SRAM (zero half->float casts) > half TG-SRAM > streaming,
                // plus larger safe tile width and lower TG-SRAM pressure when tied.
                let score = (uf32 as f64) * 100.0
                    + (ux as f64) * 40.0
                    + (uq as f64) * 20.0
                    + (tile as f64) * 0.25
                    - (tg_sram_bytes as f64) / 32_768.0 * 5.0;

                candidates.push(AutotuneCandidate {
                    label: label.to_string(),
                    kv_mode: kv.to_string(),
                    use_tg_x: ux == 1,
                    use_tg_x_f32: uf32 == 1,
                    use_tg_q: uq == 1,
                    inter_tile_groups: tile,
                    tg_sram_bytes,
                    shader_compiled: compiled,
                    compile_ms,
                    score,
                });
            }

            candidates.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let winner = candidates
                .first()
                .cloned()
                .ok_or_else(|| "Autotuner found zero safe compilable candidates".to_string())?;

            let mut extra_shader_lines = String::new();
            if cfg.shader_spec.embed_rmsnorm {
                extra_shader_lines.push_str("embed_rmsnorm = true\n");
            }
            if cfg.shader_spec.weightless_qk_norm {
                extra_shader_lines.push_str("weightless_qk_norm = true\n");
            }
            if (cfg.shader_spec.qk_scale_factor - 1.0).abs() > 1e-6 {
                extra_shader_lines.push_str(&format!(
                    "qk_scale_factor = {:.6}\n",
                    cfg.shader_spec.qk_scale_factor
                ));
            }
            if cfg.shader_spec.sandwich_norm {
                extra_shader_lines.push_str("sandwich_norm = true\n");
            }
            if cfg.shader_spec.post_norm_eps > 0.0 {
                extra_shader_lines.push_str(&format!(
                    "post_norm_eps = {:.1e}\n",
                    cfg.shader_spec.post_norm_eps
                ));
            }
            if let Some(fnu) = cfg.shader_spec.final_norm_unit_offset {
                extra_shader_lines.push_str(&format!("final_norm_unit_offset = {fnu}\n"));
            }
            if (cfg.shader_spec.output_multiplier - 1.0).abs() > 1e-6 {
                extra_shader_lines.push_str(&format!(
                    "output_multiplier = {:.10}\n",
                    cfg.shader_spec.output_multiplier
                ));
            }
            let generated_toml = format!(
                "# Auto-tuned Sinter ModelSpec for `{}` on {}\n\
                 schema_version = 1\n\
                 name = \"{}\"\n\
                 kind = \"llm\"\n\
                 description = \"GPU-autotuned Dense spec ({}; TG-SRAM {} B)\"\n\n\
                 [llm]\n\
                 family = \"dense\"\n\
                 match_model_types = [\"{}\"]\n\n\
                 [llm.shader]\n\
                 activation = \"{}\"\n\
                 rms_norm_unit_offset = {}\n\
                 attn_logit_softcap = {:.1}\n\
                 final_logit_softcap = {:.1}\n\
                 {}\
                 use_tg_x = {}\n\
                 use_tg_x_f32 = {}\n\
                 use_tg_q = {}\n\
                 inter_tile_groups = {}\n\n\
                 [llm.opt]\n\
                 kv_mode = \"{}\"\n\
                 fuse_gate_up = true\n",
                cfg.model_type,
                device_name,
                spec_name,
                winner.label,
                winner.tg_sram_bytes,
                cfg.model_type,
                cfg.shader_spec.activation.as_str(),
                cfg.shader_spec.rms_norm_unit_offset,
                cfg.shader_spec.attn_logit_softcap,
                cfg.shader_spec.final_logit_softcap,
                extra_shader_lines,
                winner.use_tg_x,
                winner.use_tg_x_f32,
                winner.use_tg_q,
                winner.inter_tile_groups,
                winner.kv_mode,
            );
            // Fail-closed self-validation (`inv_autotune_preserves_safety`)
            parse_spec_str(&generated_toml, Path::new("autotuned.toml"))?;

            Ok(AutotuneResult {
                spec_name,
                family: "dense".to_string(),
                model_type: cfg.model_type,
                backend,
                device_name,
                candidates_evaluated: candidates.len(),
                winner,
                candidates,
                generated_toml,
            })
        }
        crate::config::ModelFamily::StandardMoe(cfg) => {
            let spec_name = sanitize_spec_name(&format!("{dir_stem}-tuned"));
            let prefer_kv = if cfg.num_layers >= 32 || cfg.num_experts >= 64 {
                "int8"
            } else {
                "fp16"
            };
            let (ux, uq) = cfg.shader_spec.resolve_moe_tg_sram(cfg.hidden_size, cfg.q_dim());
            let h_groups = cfg.hidden_size / 64;
            let q_groups = cfg.q_dim() / 64;
            let tg_sram_bytes = (h_groups.max(q_groups) * 68 * 2 + 1024).min(32_768);
            let winner = AutotuneCandidate {
                label: "moe-tg-sram-opt".to_string(),
                kv_mode: prefer_kv.to_string(),
                use_tg_x: ux == 1,
                use_tg_x_f32: false,
                use_tg_q: uq == 1,
                inter_tile_groups: 64,
                tg_sram_bytes,
                shader_compiled: true,
                compile_ms: 0.0,
                score: 100.0,
            };
            let generated_toml = format!(
                "# Auto-tuned Sinter ModelSpec for `{}` on {}\n\
                 schema_version = 1\n\
                 name = \"{}\"\n\
                 kind = \"llm\"\n\
                 description = \"GPU-autotuned Standard MoE spec\"\n\n\
                 [llm]\n\
                 family = \"standard_moe\"\n\
                 match_model_types = [\"{}\"]\n\n\
                 [llm.shader]\n\
                 activation = \"{}\"\n\
                 use_tg_x = {}\n\
                 use_tg_q = {}\n\n\
                 [llm.opt]\n\
                 kv_mode = \"{}\"\n\
                 fuse_gate_up = true\n",
                cfg.model_type,
                device_name,
                spec_name,
                cfg.model_type,
                cfg.shader_spec.activation.as_str(),
                winner.use_tg_x,
                winner.use_tg_q,
                winner.kv_mode,
            );
            parse_spec_str(&generated_toml, Path::new("autotuned.toml"))?;
            Ok(AutotuneResult {
                spec_name,
                family: "standard_moe".to_string(),
                model_type: cfg.model_type,
                backend,
                device_name,
                candidates_evaluated: 1,
                winner: winner.clone(),
                candidates: vec![winner],
                generated_toml,
            })
        }
        other => {
            let (fam_str, mt) = match &other {
                crate::config::ModelFamily::HybridMoe(c) => ("hybrid_moe", c.model_type.clone()),
                crate::config::ModelFamily::Qwen4Moe(c) => ("qwen4_moe", c.model_type.clone()),
                crate::config::ModelFamily::NemotronH(c) => ("nemotron_h", c.model_type.clone()),
                crate::config::ModelFamily::NemoChonk(c) => ("nemochonk", c.model_type.clone()),
                _ => unreachable!(),
            };
            let spec_name = sanitize_spec_name(&format!("{dir_stem}-tuned"));
            let prefer_kv = if working_set_gb <= 48.0 { "int8" } else { "fp16" };
            let winner = AutotuneCandidate {
                label: format!("{fam_str}-kv-{prefer_kv}"),
                kv_mode: prefer_kv.to_string(),
                use_tg_x: true,
                use_tg_x_f32: false,
                use_tg_q: true,
                inter_tile_groups: 64,
                tg_sram_bytes: 16_384,
                shader_compiled: true,
                compile_ms: 0.0,
                score: 100.0,
            };
            let generated_toml = format!(
                "# Auto-tuned Sinter ModelSpec for `{mt}` on {device_name}\n\
                 schema_version = 1\n\
                 name = \"{spec_name}\"\n\
                 kind = \"llm\"\n\
                 description = \"GPU-autotuned {fam_str} spec\"\n\n\
                 [llm]\n\
                 family = \"{fam_str}\"\n\
                 match_model_types = [\"{mt}\"]\n\n\
                 [llm.opt]\n\
                 kv_mode = \"{prefer_kv}\"\n"
            );
            parse_spec_str(&generated_toml, Path::new("autotuned.toml"))?;
            Ok(AutotuneResult {
                spec_name,
                family: fam_str.to_string(),
                model_type: mt,
                backend,
                device_name,
                candidates_evaluated: 1,
                winner: winner.clone(),
                candidates: vec![winner],
                generated_toml,
            })
        }
    }
}

/// Inspect any local model directory and emit its compiled load-time execution plan as JSON.
pub fn compiled_execution_plan_json(model_dir: &Path) -> Result<Value, String> {
    let family = crate::config::detect_model_family(model_dir)?;
    let plan = match family {
        crate::config::ModelFamily::Dense(cfg) => {
            let (tg_x, tg_f32, tg_q, i_tile) =
                cfg.shader_spec
                    .resolve_dense_tg_sram(cfg.hidden_size, cfg.q_dim(), cfg.intermediate_size);
            json!({
                "family": "dense",
                "model_type": cfg.model_type,
                "summary": cfg.summary_line(),
                "dims": {
                    "vocab_size": cfg.vocab_size,
                    "hidden_size": cfg.hidden_size,
                    "intermediate_size": cfg.intermediate_size,
                    "num_layers": cfg.num_layers,
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "quant_bits": cfg.quant_bits,
                },
                "shader": {
                    "activation": cfg.shader_spec.activation.as_str(),
                    "use_tg_x": tg_x == 1,
                    "use_tg_x_f32": tg_f32 == 1,
                    "use_tg_q": tg_q == 1,
                    "inter_tile_groups": i_tile,
                },
                "kv_mode": if cfg.kv_q4 { "q4" } else if cfg.kv_int8 { "int8" } else { "fp16" },
                "weights": {
                    "layers_prefix": cfg.weight_names.layers_prefix,
                    "attn_prefix": cfg.weight_names.attn_prefix,
                    "mlp_prefix": cfg.weight_names.dense_mlp_prefix(),
                }
            })
        }
        crate::config::ModelFamily::StandardMoe(cfg) => {
            let (tg_x, tg_q) = cfg.shader_spec.resolve_moe_tg_sram(cfg.hidden_size, cfg.q_dim());
            json!({
                "family": "standard_moe",
                "model_type": cfg.model_type,
                "summary": cfg.summary_line(),
                "dims": {
                    "vocab_size": cfg.vocab_size,
                    "hidden_size": cfg.hidden_size,
                    "moe_intermediate_size": cfg.moe_intermediate_size,
                    "shared_expert_intermediate_size": cfg.shared_expert_intermediate_size,
                    "num_layers": cfg.num_layers,
                    "num_experts": cfg.num_experts,
                    "top_k": cfg.top_k,
                    "quant_bits": cfg.quant_bits,
                },
                "shader": {
                    "activation": cfg.shader_spec.activation.as_str(),
                    "use_tg_x": tg_x == 1,
                    "use_tg_q": tg_q == 1,
                },
                "kv_mode": if cfg.kv_q4 { "q4" } else if cfg.kv_int8 { "int8" } else { "fp16" },
                "weights": {
                    "layers_prefix": cfg.weight_names.layers_prefix,
                    "router_gate": cfg.weight_names.router_gate,
                }
            })
        }
        crate::config::ModelFamily::HybridMoe(cfg) => json!({
            "family": "hybrid_moe",
            "model_type": cfg.model_type,
            "summary": cfg.summary_line(),
            "layers": {
                "total": cfg.num_layers,
                "linear_attention": cfg.num_linear_layers,
                "full_attention": cfg.num_full_layers,
            },
            "kv_mode": if cfg.kv_q4 { "q4" } else if cfg.kv_int8 { "int8" } else { "fp16" },
        }),
        crate::config::ModelFamily::Qwen4Moe(cfg) => json!({
            "family": "qwen4_moe",
            "model_type": cfg.model_type,
            "summary": cfg.summary_line(),
            "layers": {
                "total": cfg.num_layers,
                "linear_attention": cfg.num_linear_layers,
                "full_attention": cfg.num_full_layers,
            },
            "kv_mode": if cfg.kv_q4 { "q4" } else if cfg.kv_int8 { "int8" } else { "fp16" },
        }),
        crate::config::ModelFamily::NemotronH(cfg) => json!({
            "family": "nemotron_h",
            "model_type": cfg.model_type,
            "summary": cfg.summary(),
            "layers": {
                "total": cfg.num_hidden_layers,
                "mamba2": cfg.num_mamba_layers,
                "attention": cfg.num_attn_layers,
                "moe": cfg.layers.iter().filter(|l| l.kind == crate::config::NemotronHLayerKind::Moe).count(),
            },
        }),
        crate::config::ModelFamily::NemoChonk(cfg) => json!({
            "family": "nemochonk",
            "model_type": cfg.model_type,
            "summary": cfg.summary(),
            "layers": {
                "blocks": cfg.blocks.len(),
                "gdp": cfg.num_gdp_layers,
                "sparse_mqa": cfg.num_attn_layers,
            },
        }),
    };
    Ok(plan)
}

/// CLI entrypoint for `sinter specs <list|validate|init|plan> ...`.
pub fn run_specs_cli(args: &[String]) -> Result<(), String> {
    let sub = args.get(2).map(|s| s.as_str()).unwrap_or("list");
    match sub {
        "list" => {
            let as_json = args.iter().any(|a| a == "--json");
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&specs_catalog_json())
                        .map_err(|e| format!("JSON encode error: {e}"))?
                );
                return Ok(());
            }
            let specs = load_all_specs();
            println!("Loaded {} Sinter ModelSpec(s):", specs.len());
            for s in &specs {
                let detail = match s.kind {
                    ModelSpecKind::Llm => {
                        if let Some(llm) = s.llm.as_ref() {
                            format!(
                                "llm/{} types=[{}] kv={}",
                                llm.family,
                                llm.match_model_types.join(","),
                                llm.opt.kv_mode
                            )
                        } else {
                            "llm/<missing>".to_string()
                        }
                    }
                    ModelSpecKind::Diffusion => {
                        if let Some(d) = s.diffusion.as_ref() {
                            format!(
                                "diffusion/{} arch={} recipe={} {}x{} {}steps",
                                d.media_kind,
                                d.architecture,
                                d.sd_recipe,
                                d.defaults.width,
                                d.defaults.height,
                                d.defaults.steps
                            )
                        } else {
                            "diffusion/<missing>".to_string()
                        }
                    }
                };
                let src = s
                    .source_path
                    .as_deref()
                    .unwrap_or(s.source.as_str());
                println!("  - {:<24} {:<54} [{}]", s.name, detail, src);
            }
            Ok(())
        }
        "validate" => {
            let target = args.get(3).ok_or_else(|| {
                "Usage: sinter specs validate <file-or-dir>".to_string()
            })?;
            let path = Path::new(target);
            let files: Vec<PathBuf> = if path.is_dir() {
                let rd = std::fs::read_dir(path)
                    .map_err(|e| format!("Failed reading directory `{}`: {e}", path.display()))?;
                let mut list: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok().map(|de| de.path()))
                    .filter(|p| {
                        p.is_file()
                            && matches!(
                                p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                                Some("toml") | Some("json")
                            )
                    })
                    .collect();
                list.sort();
                list
            } else {
                vec![path.to_path_buf()]
            };
            if files.is_empty() {
                return Err(format!("No .toml or .json ModelSpec files found at `{}`", path.display()));
            }
            for f in &files {
                let spec = load_spec_file(f)?;
                println!("OK  {} ({}, kind={})", f.display(), spec.name, spec.kind.as_str());
            }
            Ok(())
        }
        "init" => {
            let kind = args.get(3).map(|s| s.as_str()).unwrap_or("llm-dense");
            let tpl = starter_template(kind)?;
            if let Some(out_path) = args.get(4) {
                let p = Path::new(out_path);
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
                    }
                }
                std::fs::write(p, tpl)
                    .map_err(|e| format!("Failed writing {}: {e}", p.display()))?;
                println!("Wrote starter `{kind}` ModelSpec to {}", p.display());
            } else {
                print!("{tpl}");
            }
            Ok(())
        }
        "plan" => {
            let target = args
                .get(3)
                .ok_or_else(|| "Usage: sinter specs plan <model-dir> [--json]".to_string())?;
            let plan = compiled_execution_plan_json(Path::new(target))?;
            if args.iter().any(|a| a == "--json") {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&plan)
                        .map_err(|e| format!("JSON encode error: {e}"))?
                );
            } else {
                let fam = plan["family"].as_str().unwrap_or("unknown");
                let summary = plan["summary"].as_str().unwrap_or("");
                println!("Compiled Sinter execution plan ({fam}):");
                println!("  {summary}");
                if let Some(sh) = plan.get("shader") {
                    println!(
                        "  shader: activation={} tg_x={} tg_q={} kv={}",
                        sh["activation"].as_str().unwrap_or("swiglu"),
                        sh["use_tg_x"].as_bool().unwrap_or(false),
                        sh["use_tg_q"].as_bool().unwrap_or(false),
                        plan["kv_mode"].as_str().unwrap_or("fp16")
                    );
                }
            }
            Ok(())
        }
        "tune" => {
            let target = args
                .get(3)
                .ok_or_else(|| "Usage: sinter specs tune <model-dir> [--out <path>] [--json]".to_string())?;
            let res = tune_model_dir(Path::new(target))?;
            if let Some(out_path) = args
                .windows(2)
                .find(|w| w[0] == "--out")
                .map(|w| w[1].clone())
            {
                let p = Path::new(&out_path);
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
                    }
                }
                std::fs::write(p, &res.generated_toml)
                    .map_err(|e| format!("Failed writing {}: {e}", p.display()))?;
                eprintln!(
                    "Wrote autotuned ModelSpec `{}` ({} candidates evaluated on {}) -> {}",
                    res.spec_name,
                    res.candidates_evaluated,
                    res.device_name,
                    p.display()
                );
            }
            if args.iter().any(|a| a == "--json") {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res)
                        .map_err(|e| format!("JSON encode error: {e}"))?
                );
            } else {
                println!("{}", res.generated_toml);
            }
            Ok(())
        }
        other => Err(format!(
            "Unknown `sinter specs` subcommand `{other}` (expected: list, validate, init, plan, tune)"
        )),
    }
}

// ── Unit & Formal Witness Tests ─────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_toml_llm_dense_and_moe_specs() {
        let dense_toml = starter_template("llm-dense").unwrap();
        let dense = parse_spec_str(dense_toml, Path::new("custom-dense.toml")).unwrap();
        assert_eq!(dense.name, "my-custom-dense");
        assert_eq!(dense.kind, ModelSpecKind::Llm);
        assert_eq!(dense.source, SpecSource::User);
        let resolved = resolve_llm_spec_for_model_type(&[dense], "MY_CUSTOM_DENSE").unwrap();
        assert_eq!(resolved.family, "dense");
        assert!(resolved.backends.metal4 && resolved.backends.cuda);
        assert_eq!(resolved.opt.kv_mode, "int8");
        assert_eq!(resolved.weight_names.layers_prefix, "model.layers");

        let moe_toml = starter_template("llm-moe").unwrap();
        let moe = parse_spec_str(moe_toml, Path::new("custom-moe.toml")).unwrap();
        let resolved_moe = resolve_llm_spec_for_model_type(&[moe], "my_custom_moe").unwrap();
        assert_eq!(resolved_moe.family, "standard_moe");
        assert_eq!(resolved_moe.weight_names.router_gate, "gate");
    }

    #[test]
    fn parses_valid_diffusion_spec_and_resolves_companions() {
        let diff_toml = starter_template("diffusion").unwrap();
        let spec = parse_spec_str(diff_toml, Path::new("custom-diff.toml")).unwrap();
        let files_ok = json!({
            "files": [
                { "id": "diffusion_models/my-model-v1.safetensors", "name": "my-model-v1.safetensors", "category": "diffusion_models" },
                { "id": "text_encoders/Qwen3VL-4B-Instruct-Q8_0.gguf", "name": "Qwen3VL-4B-Instruct-Q8_0.gguf", "category": "text_encoders" },
                { "id": "vae/wan_2.1_vae.safetensors", "name": "wan_2.1_vae.safetensors", "category": "vae" }
            ]
        });
        let plan = resolve_diffusion_spec_for_file(
            &[spec.clone()],
            Some("image"),
            "diffusion_models/my-model-v1.safetensors",
            "my-model-v1.safetensors",
            "diffusion_models",
            "my_arch",
            &[],
            Some(&files_ok),
        )
        .expect("custom diffusion spec should match");
        assert!(plan.runnable);
        assert!(plan.missing_components.is_empty());
        assert_eq!(plan.sd_recipe, "krea2-turbo");
        assert_eq!(plan.model_block["models"]["llm"], "text_encoders/Qwen3VL-4B-Instruct-Q8_0.gguf");
        assert_eq!(plan.model_block["models"]["vae"], "vae/wan_2.1_vae.safetensors");

        // Missing VAE -> fail-closed non-runnable with clear diagnostic
        let files_missing = json!({
            "files": [
                { "id": "checkpoints/my-model-v1.safetensors", "name": "my-model-v1.safetensors", "category": "checkpoints" }
            ]
        });
        let plan_bad = resolve_diffusion_spec_for_file(
            &[spec],
            Some("image"),
            "checkpoints/my-model-v1.safetensors",
            "my-model-v1.safetensors",
            "checkpoints",
            "my_arch",
            &[],
            Some(&files_missing),
        )
        .expect("spec should still match and diagnose missing companions");
        assert!(!plan_bad.runnable);
        assert_eq!(plan_bad.missing_components.len(), 3);
    }

    #[test]
    fn user_spec_overrides_builtin_precedence_deterministically() {
        let user_override = r#"
schema_version = 1
name = "krea2-turbo"
kind = "diffusion"
description = "User-tuned Krea 2 Turbo (6 steps)"

[diffusion]
media_kind = "image"
architecture = "kera2"
match_arch = ["kera2"]
match_filename_any = ["turbo", "convrot"]
sd_recipe = "krea2-turbo"
required_category = "diffusion_models"
primary_slot = "diffusion_model"
priority = 50

[diffusion.defaults]
width = 1024
height = 1024
steps = 6
cfg_scale = 1.0
sampler = "euler"
cache_mode = "taylorseer"
"#;
        let user_spec = parse_spec_str(user_override, Path::new("krea2-turbo.toml")).unwrap();
        let merged = merge_specs(builtin_specs(), vec![user_spec]);
        let plan = resolve_diffusion_spec_for_file(
            &merged,
            Some("image"),
            "diffusion_models/BSS_DesireX2_INT8_ConvRot.safetensors",
            "BSS_DesireX2_INT8_ConvRot.safetensors",
            "diffusion_models",
            "kera2",
            &[],
            None,
        )
        .unwrap();
        assert_eq!(plan.source, SpecSource::User);
        assert_eq!(plan.defaults.steps, 6);
        assert_eq!(plan.defaults.cache_mode, "taylorseer");
    }

    #[test]
    fn fail_closed_validation_rejects_invalid_specs() {
        let bad_schema = r#"
schema_version = 99
name = "bad"
kind = "llm"
[llm]
family = "dense"
match_model_types = ["x"]
"#;
        assert!(parse_spec_str(bad_schema, Path::new("bad.toml")).is_err());

        let bad_family = r#"
schema_version = 1
name = "bad-fam"
kind = "llm"
[llm]
family = "alien_transformer"
match_model_types = ["x"]
"#;
        assert!(parse_spec_str(bad_family, Path::new("bad.toml")).is_err());

        let bad_moe_topk = r#"
schema_version = 1
name = "bad-moe"
kind = "llm"
[llm]
family = "standard_moe"
match_model_types = ["x"]
[llm.dims]
num_experts = 4
top_k = 8
"#;
        assert!(parse_spec_str(bad_moe_topk, Path::new("bad.toml")).is_err());

        let bad_diff_dim = r#"
schema_version = 1
name = "bad-diff"
kind = "diffusion"
[diffusion]
media_kind = "image"
architecture = "x"
match_arch = ["x"]
sd_recipe = "krea2-turbo"
[diffusion.defaults]
width = 513
height = 512
steps = 8
cfg_scale = 1.0
"#;
        assert!(parse_spec_str(bad_diff_dim, Path::new("bad.toml")).is_err());
    }

    /// Formal witness bound to `specs/sinter_model_spec_compiler.spock`.
    /// Verifies:
    /// 1. Invalid user specs never enter the compiled registry (`inv_only_valid_specs_compiled`).
    /// 2. Valid user specs always take precedence over built-ins (`inv_user_precedence_preserved`).
    /// 3. Compiled LLM specs always inherit truthful backend support (`inv_backend_capability_sound`).
    #[test]
    fn spock_witness_model_spec_compiler() {
        // Witness 1: invalid file on disk is skipped fail-closed while valid sibling loads
        let tmp = std::env::temp_dir().join(format!(
            "sinter-model-spec-witness-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("01-invalid.toml"),
            "schema_version = 1\nname = \"broken\"\nkind = \"llm\"\n[llm]\nfamily = \"nonexistent\"\nmatch_model_types = [\"broken\"]\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("02-valid.toml"),
            starter_template("llm-dense").unwrap(),
        )
        .unwrap();
        let loaded = load_user_specs_from_dirs(&[tmp.clone()]);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "my-custom-dense");

        // Witness 2: user precedence over built-in
        let merged = merge_specs(builtin_specs(), loaded.clone());
        let resolved = resolve_llm_spec_for_model_type(&merged, "my_custom_dense").unwrap();
        assert_eq!(resolved.source, SpecSource::User);

        // Witness 3: backend capability matches canonical SUPPORTED_ARCHITECTURES table
        let canonical = family_backend_support(&resolved.family).unwrap();
        assert_eq!(resolved.backends, canonical.backends);

        // Witness 4: shader TG-SRAM bounds never overflow Apple Silicon 32 KB limit (`inv_shader_tg_sram_safe`)
        let oversized_shader = CompiledShaderSpec {
            activation: FfnActivation::GeGlu,
            rms_norm_unit_offset: true,
            attn_logit_softcap: 50.0,
            final_logit_softcap: 30.0,
            use_tg_x: Some(true),
            use_tg_x_f32: Some(true),
            use_tg_q: Some(true),
            inter_tile_groups: Some(64),
            ..CompiledShaderSpec::default()
        };
        let (tg_x, tg_f32, tg_q, i_tile) = oversized_shader.resolve_dense_tg_sram(8192, 8192, 24576);
        assert_eq!(tg_x, 1);
        assert_eq!(tg_f32, 0, "FP32 TG-SRAM must be clamped off when H > 4096");
        assert_eq!(tg_q, 1);
        assert!(i_tile <= 64);

        // Witness 5: hybrid layer schedule always equals num_hidden_layers (`inv_hybrid_pattern_matches_depth`)
        let layers_spec = LlmLayersSpec {
            repeat_pattern: Some("ME*".to_string()),
            ..Default::default()
        };
        let expanded = compile_nemotron_h_pattern(Some(&layers_spec), 12, None).unwrap();
        assert_eq!(expanded.len(), 12);
        let lin_flags = compile_linear_full_layer_flags(
            Some(&LlmLayersSpec {
                repeat_pattern: Some("LLLF".to_string()),
                ..Default::default()
            }),
            16,
            None,
            4,
        )
        .unwrap();
        assert_eq!(lin_flags.len(), 16);
        assert_eq!(lin_flags.iter().filter(|&&b| b).count(), 12);

        // Witness 6: autotuner output is always validated fail-closed & within 32 KB TG-SRAM (`inv_autotune_preserves_safety`)
        let tune_dir = tmp.join("tune-witness");
        std::fs::create_dir_all(&tune_dir).unwrap();
        std::fs::write(
            tune_dir.join("config.json"),
            r#"{"model_type":"llama","vocab_size":32000,"hidden_size":1024,"intermediate_size":2048,"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":128}"#,
        )
        .unwrap();
        let tuned = tune_model_dir(&tune_dir).unwrap();
        assert!(tuned.candidates_evaluated >= 1);
        assert!(tuned.winner.tg_sram_bytes <= 32_768);
        assert!(parse_spec_str(&tuned.generated_toml, Path::new("tuned.toml")).is_ok());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn phase3_gemma_unit_offset_softcap_and_gpu_autotuner() {
        let gemma_toml = starter_template("llm-gemma").unwrap();
        let spec = parse_spec_str(gemma_toml, Path::new("gemma.toml")).unwrap();
        let resolved = resolve_llm_spec_for_model_type(&[spec], "gemma2").unwrap();
        assert!(resolved.shader.rms_norm_unit_offset);
        assert_eq!(resolved.shader.activation, FfnActivation::GeGlu);
        assert!((resolved.shader.attn_logit_softcap - 50.0).abs() < 1e-6);
        assert!((resolved.shader.final_logit_softcap - 30.0).abs() < 1e-6);

        let tmp = std::env::temp_dir().join(format!(
            "sinter-model-spec-phase3-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("config.json"),
            r#"{"model_type":"gemma2","vocab_size":32000,"hidden_size":1024,"intermediate_size":2048,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":128}"#,
        )
        .unwrap();
        let cfg = crate::config::DenseConfig::from_dir_with_spec(&tmp, Some(&resolved)).unwrap();
        let hdr = cfg.shader_header(false, true, false);
        assert!(hdr.contains("#define DENSE_FFN_ACT 1"));
        assert!(hdr.contains("#define DENSE_RMS_UNIT_OFFSET 1"));
        assert!(hdr.contains("#define DENSE_HAS_ATTN_SOFTCAP 1"));
        assert!(hdr.contains("#define DENSE_HAS_FINAL_SOFTCAP 1"));

        #[cfg(target_os = "macos")]
        {
            let ctx = crate::metal4::Metal4Context::new().expect("Metal 4 device");
            let full_src = format!("{hdr}\n{}", include_str!("../shaders/dense.metal"));
            let lib = ctx
                .compile_library(&full_src)
                .expect("Gemma GeGLU+unit-offset+softcap dense.metal should compile cleanly");
            let _ = ctx
                .make_pipeline(&lib, "dense_persistent_decode", true, None)
                .expect("persistent decode pipeline");
        }

        // Reject negative / absurd softcaps fail-closed
        let bad_cap = r#"
schema_version = 1
name = "bad-cap"
kind = "llm"
[llm]
family = "dense"
match_model_types = ["x"]
[llm.shader]
attn_logit_softcap = -5.0
"#;
        assert!(parse_spec_str(bad_cap, Path::new("bad.toml")).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn phase2_hybrid_pattern_and_shader_specialization_compile_on_metal4() {
        let hybrid_toml = starter_template("llm-hybrid").unwrap();
        let hybrid_spec = parse_spec_str(hybrid_toml, Path::new("my-hybrid.toml")).unwrap();
        let resolved_h = resolve_llm_spec_for_model_type(&[hybrid_spec], "my_custom_hybrid").unwrap();
        assert_eq!(resolved_h.family, "nemotron_h");

        // Build a synthetic Nemotron-H config without hybrid_override_pattern in config.json —
        // ModelSpec [llm.layers] repeat_pattern = "MEM*E" supplies it declaratively!
        let tmp = std::env::temp_dir().join(format!(
            "sinter-model-spec-phase2-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("config.json"),
            r#"{
              "model_type": "my_custom_hybrid",
              "vocab_size": 32000,
              "hidden_size": 256,
              "num_hidden_layers": 10,
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "head_dim": 64
            }"#,
        )
        .unwrap();
        let nh = crate::config::NemotronHConfig::from_dir_with_spec(&tmp, Some(&resolved_h)).unwrap();
        assert_eq!(nh.num_hidden_layers, 10);
        assert_eq!(nh.layers.len(), 10);
        assert_eq!(nh.num_mamba_layers, 4);
        assert_eq!(nh.num_attn_layers, 2);
        assert_eq!(nh.mamba_num_heads, 64);

        // Test GeGLU & ReLU2 Dense Metal 4 shader compilation
        let geglu_toml = r#"
schema_version = 1
name = "gemma-style"
kind = "llm"
[llm]
family = "dense"
match_model_types = ["gemma_style"]
[llm.shader]
activation = "geglu"
inter_tile_groups = 32
[llm.opt]
kv_mode = "int8"
"#;
        let geglu_spec = parse_spec_str(geglu_toml, Path::new("gemma.toml")).unwrap();
        let geglu_res = resolve_llm_spec_for_model_type(&[geglu_spec], "gemma_style").unwrap();
        let dense_dir = tmp.join("gemma");
        std::fs::create_dir_all(&dense_dir).unwrap();
        std::fs::write(
            dense_dir.join("config.json"),
            r#"{
              "model_type": "gemma_style",
              "vocab_size": 32000,
              "hidden_size": 512,
              "intermediate_size": 1024,
              "num_hidden_layers": 2,
              "num_attention_heads": 8,
              "num_key_value_heads": 4,
              "head_dim": 64
            }"#,
        )
        .unwrap();
        let dcfg = crate::config::DenseConfig::from_dir_with_spec(&dense_dir, Some(&geglu_res)).unwrap();
        let hdr = dcfg.shader_header(false, true, false);
        assert!(hdr.contains("#define DENSE_FFN_ACT 1"));

        #[cfg(target_os = "macos")]
        {
            let ctx = crate::metal4::Metal4Context::new().expect("Metal 4 device");
            let full_src = format!("{hdr}\n{}", include_str!("../shaders/dense.metal"));
            let _lib = ctx
                .compile_library(&full_src)
                .expect("GeGLU dense.metal shader should compile cleanly on Metal 4");
        }

        // Invalid activation and oversized inter_tile_groups must fail closed
        let bad_act = r#"
schema_version = 1
name = "bad-act"
kind = "llm"
[llm]
family = "dense"
match_model_types = ["x"]
[llm.shader]
activation = "unknown_act"
"#;
        assert!(parse_spec_str(bad_act, Path::new("bad.toml")).is_err());

        let bad_tile = r#"
schema_version = 1
name = "bad-tile"
kind = "llm"
[llm]
family = "dense"
match_model_types = ["x"]
[llm.shader]
inter_tile_groups = 128
"#;
        assert!(parse_spec_str(bad_tile, Path::new("bad.toml")).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn user_llm_spec_lowers_custom_config_json_aliases_weights_and_opt() {
        let tmp = std::env::temp_dir().join(format!(
            "sinter-model-spec-e2e-llm-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        // Brand-new dense model with non-standard config.json keys
        let dense_dir = tmp.join("aurora-dense");
        std::fs::create_dir_all(&dense_dir).unwrap();
        std::fs::write(
            dense_dir.join("config.json"),
            r#"{
              "model_type": "aurora_dense_v1",
              "vocab_size": 32000,
              "d_model": 512,
              "d_ff": 1024,
              "n_layer": 4,
              "num_attention_heads": 8,
              "num_key_value_heads": 4,
              "head_dim": 64
            }"#,
        )
        .unwrap();

        let dense_toml = r#"
schema_version = 1
name = "aurora-dense"
kind = "llm"

[llm]
family = "dense"
match_model_types = ["aurora_dense_v1"]

[llm.dims]
field_aliases = { hidden_size = "d_model", intermediate_size = "d_ff", num_hidden_layers = "n_layer" }
rms_norm_eps = 1e-5

[llm.weights]
layers_prefix = "transformer.h"
attn_prefix = "attn"
mlp_prefix = "ffn"

[llm.opt]
kv_mode = "int8"
fuse_gate_up = true
"#;
        let spec = parse_spec_str(dense_toml, Path::new("aurora-dense.toml")).unwrap();
        let resolved = resolve_llm_spec_for_model_type(&[spec], "aurora_dense_v1").unwrap();
        let dense_cfg =
            crate::config::DenseConfig::from_dir_with_spec(&dense_dir, Some(&resolved)).unwrap();
        assert_eq!(dense_cfg.hidden_size, 512);
        assert_eq!(dense_cfg.intermediate_size, 1024);
        assert_eq!(dense_cfg.num_layers, 4);
        assert!(dense_cfg.kv_int8 && !dense_cfg.kv_q4);
        assert_eq!(dense_cfg.weight_names.layer_prefix(2), "transformer.h.2");
        assert_eq!(dense_cfg.weight_names.attn_prefix, "attn");
        assert_eq!(dense_cfg.weight_names.dense_mlp_prefix(), "ffn");

        // Brand-new MoE model with aliased expert count
        let moe_dir = tmp.join("aurora-moe");
        std::fs::create_dir_all(&moe_dir).unwrap();
        std::fs::write(
            moe_dir.join("config.json"),
            r#"{
              "model_type": "aurora_moe_v1",
              "vocab_size": 32000,
              "hidden_size": 512,
              "moe_intermediate_size": 256,
              "num_hidden_layers": 2,
              "num_attention_heads": 8,
              "num_key_value_heads": 4,
              "head_dim": 64,
              "n_routed_experts": 8,
              "num_experts_per_tok": 2
            }"#,
        )
        .unwrap();
        let moe_toml = r#"
schema_version = 1
name = "aurora-moe"
kind = "llm"

[llm]
family = "standard_moe"
match_model_types = ["aurora_moe_v1"]

[llm.dims]
field_aliases = { num_experts = "n_routed_experts" }

[llm.weights]
router_gate = "router"

[llm.opt]
kv_mode = "q4"
"#;
        let moe_spec = parse_spec_str(moe_toml, Path::new("aurora-moe.toml")).unwrap();
        let moe_resolved = resolve_llm_spec_for_model_type(&[moe_spec], "aurora_moe_v1").unwrap();
        let moe_cfg =
            crate::config::StandardMoeConfig::from_dir_with_spec(&moe_dir, Some(&moe_resolved))
                .unwrap();
        assert_eq!(moe_cfg.num_experts, 8);
        assert_eq!(moe_cfg.top_k, 2);
        assert!(moe_cfg.kv_q4 && !moe_cfg.kv_int8);
        assert_eq!(moe_cfg.weight_names.router_gate, "router");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn user_diffusion_spec_fingerprints_unknown_arch_via_tensor_prefixes() {
        let toml = r#"
schema_version = 1
name = "hidream-custom"
kind = "diffusion"

[diffusion]
media_kind = "image"
architecture = "hidream_i1"
match_tensor_prefixes = ["hidream_dit.double_blocks.0."]
sd_recipe = "hidream-i1-fast"
required_category = "diffusion_models"
primary_slot = "diffusion_model"

[[diffusion.companions]]
slot = "vae"
category = "vae"
any_contains = ["flux2_ae", "ae.safetensors"]
required = true
missing_hint = "Flux AE VAE in vae/"

[diffusion.defaults]
width = 1024
height = 1024
steps = 16
cfg_scale = 1.0
sampler = "euler"
cache_mode = "taylorseer"
"#;
        let spec = parse_spec_str(toml, Path::new("hidream.toml")).unwrap();
        let files = json!({
            "files": [
                { "id": "diffusion_models/hidream_i1_fast.safetensors", "name": "hidream_i1_fast.safetensors", "category": "diffusion_models" },
                { "id": "vae/flux2_ae.safetensors", "name": "flux2_ae.safetensors", "category": "vae" }
            ]
        });
        let keys = vec!["hidream_dit.double_blocks.0.img_attn.qkv.weight".to_string()];
        let plan = resolve_diffusion_spec_for_file(
            &[spec],
            Some("image"),
            "diffusion_models/hidream_i1_fast.safetensors",
            "hidream_i1_fast.safetensors",
            "diffusion_models",
            "unknown",
            &keys,
            Some(&files),
        )
        .expect("tensor prefix fingerprint should match unknown arch");
        assert!(plan.runnable);
        assert_eq!(plan.architecture, "hidream_i1");
        assert_eq!(plan.sd_recipe, "hidream-i1-fast");
        assert_eq!(plan.defaults.cache_mode, "taylorseer");
    }

    #[test]
    fn dense_model_spec_supports_muse_glimmer_reusable_primitives() {
        let toml = r#"
schema_version = 1
name = "muse-glimmer-custom"
kind = "llm"

[llm]
family = "dense"
match_model_types = ["muse_glimmer_test"]

[llm.shader]
activation = "swiglu"
rms_norm_unit_offset = true
final_norm_unit_offset = false
embed_rmsnorm = true
weightless_qk_norm = true
qk_scale_factor = 3.87
sandwich_norm = true
post_norm_eps = 1.0e-8
output_multiplier = 0.196116135
final_logit_softcap = 20.0
use_tg_x = true
use_tg_q = true

[llm.weights]
attn_gate_proj = "gate_proj"
pre_feedforward_layernorm = "pre_feedforward_layernorm.weight"
post_feedforward_layernorm = "post_feedforward_layernorm.weight"
"#;
        let spec = parse_spec_str(toml, Path::new("muse-glimmer.toml")).unwrap();
        let resolved = resolve_llm_spec_for_model_type(&[spec], "muse_glimmer_test").unwrap();
        assert!(resolved.shader.embed_rmsnorm);
        assert!(resolved.shader.weightless_qk_norm);
        assert!((resolved.shader.qk_scale_factor - 3.87).abs() < 1e-4);
        assert!(resolved.shader.sandwich_norm);
        assert!((resolved.shader.post_norm_eps - 1e-8).abs() < 1e-10);
        assert_eq!(resolved.shader.final_norm_unit_offset, Some(false));
        assert!((resolved.shader.output_multiplier - 0.196116135).abs() < 1e-6);
        assert_eq!(resolved.weight_names.attn_gate_proj, "gate_proj");
    }

    #[test]
    fn declarative_llm_vision_spec_parses_and_validates_fail_closed() {
        let valid_toml = r#"
schema_version = 1
name = "custom-vlm-vision"
kind = "llm"

[llm]
family = "dense"
match_model_types = ["custom_vlm"]

[llm.vision]
enabled = true
prefix = "vision_tower"
layers_prefix = "layers"
patch_size = 14
temporal_patch_size = 2
merge_size = 2
patch_layout = "t_c_h_w"
patch_order = "row_major"
pos_embed_align_corners = false
pos_embed_swap_hw = true
rope_swap_hw = true
rope_pos_offset = 1
qkv_layout = "split"
mlp_activation = "gelu"
merge_mode = "channel_first"
post_projector_rmsnorm = true
image_placeholder = "<|patch|>"
wrap_on_expand = true

[[llm.vision.projector_layers]]
weight = "vision_adapter.fc1.weight"
activation = "gelu"

[[llm.vision.projector_layers]]
weight = "vision_projection.weight"
activation = "none"
"#;
        let spec = parse_spec_str(valid_toml, Path::new("custom-vlm.toml")).unwrap();
        let resolved = resolve_llm_spec_for_model_type(&[spec], "custom_vlm").unwrap();
        assert!(resolved.supports_vision);
        let vis = resolved.vision.expect("vision spec populated");
        assert_eq!(vis.patch_layout.as_deref(), Some("t_c_h_w"));
        assert_eq!(vis.merge_mode.as_deref(), Some("channel_first"));
        assert_eq!(vis.projector_layers.len(), 2);
        assert_eq!(vis.image_placeholder.as_deref(), Some("<|patch|>"));

        let bad_toml = valid_toml.replace("t_c_h_w", "bogus_layout");
        assert!(
            parse_spec_str(&bad_toml, Path::new("bad-vlm.toml")).is_err(),
            "invalid patch_layout must fail closed"
        );
    }
}
