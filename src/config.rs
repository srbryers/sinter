use std::path::Path;

use serde::Serialize;
use serde_json::{json, Value};

/// Per-platform backend availability for a Sinter LLM architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BackendSupport {
    pub metal4: bool,
    pub cuda: bool,
}

impl BackendSupport {
    pub const NONE: Self = Self {
        metal4: false,
        cuda: false,
    };

    pub const fn supported_on_current_platform(self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.metal4
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.cuda
        }
    }
}

/// Canonical capability metadata for an LLM architecture family implemented in Sinter.
/// Single source of truth shared by `detect_model_family`, `catalog.rs`, `server.rs`,
/// `cuda_server.rs`, and external monitors (`sinter-arch-radar`, Mahi, Taura).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ArchitectureCapability {
    pub family: &'static str,
    pub model_types: &'static [&'static str],
    pub backends: BackendSupport,
    pub supports_gguf: bool,
    pub supports_vision: bool,
    pub notes: &'static str,
}

pub const SUPPORTED_ARCHITECTURES: &[ArchitectureCapability] = &[
    ArchitectureCapability {
        family: "dense",
        model_types: &["qwen3", "qwen2", "llama", "mistral", "muse_glimmer", "muse_glimmer_text"],
        backends: BackendSupport {
            metal4: true,
            cuda: true,
        },
        supports_gguf: true,
        supports_vision: true,
        notes: "Dense GQA Transformer (Qwen2/3, Llama, Mistral, Muse Glimmer 1.5) with Metal 4 + CUDA fused kernels + declarative [llm.vision]",
    },
    ArchitectureCapability {
        family: "standard_moe",
        model_types: &["qwen3_moe", "qwen2_moe", "mixtral", "olmoe", "phimoe", "gpt_oss"],
        backends: BackendSupport {
            metal4: true,
            cuda: false,
        },
        supports_gguf: true,
        supports_vision: false,
        notes: "Standard sparse MoE Transformer (Qwen2/3-MoE, Mixtral, OLMoE, Phi-MoE, GPT-OSS)",
    },
    ArchitectureCapability {
        family: "hybrid_moe",
        model_types: &[
            "qwen3_next",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen3_5_text",
            "qwen3_5_moe_text",
            "qwen3_6",
            "qwen3_6_moe",
            "qwen3_8",
            "qwen3_8_moe",
        ],
        backends: BackendSupport {
            metal4: true,
            cuda: false,
        },
        supports_gguf: true,
        supports_vision: true,
        notes: "Hybrid DeltaNet linear-attention + GQA MoE (Qwen3-Next / Qwen3.5+)",
    },
    ArchitectureCapability {
        family: "qwen4_moe",
        model_types: &["qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"],
        backends: BackendSupport {
            metal4: true,
            cuda: true,
        },
        supports_gguf: true,
        supports_vision: true,
        notes: "Qwen4 MoE + multimodal vision + MTP/DFlash2 across Metal 4 + CUDA",
    },
    ArchitectureCapability {
        family: "nemochonk",
        model_types: &["mistral4", "mistral5", "nemochonk"],
        backends: BackendSupport {
            metal4: true,
            cuda: false,
        },
        supports_gguf: false,
        supports_vision: false,
        notes: "Mistral 5 / NemoChonk hybrid GDP + DSA Sparse-MQA + Shortcut Latent MXFP4 MoE",
    },
    ArchitectureCapability {
        family: "nemotron_h",
        model_types: &["nemotron_h"],
        backends: BackendSupport {
            metal4: true,
            cuda: false,
        },
        supports_gguf: false,
        supports_vision: false,
        notes: "NVIDIA Nemotron-H / Cascade 3 hybrid Mamba-2 SSM + ReLU2 MoE + NoPE GQA",
    },
];

pub const fn current_backend_name() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "metal4"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "cuda"
    }
}

/// Exact case-insensitive capability lookup for a Hugging Face `config.json` `model_type`.
pub fn lookup_architecture_capability(model_type: &str) -> Option<&'static ArchitectureCapability> {
    let clean = model_type.trim().to_ascii_lowercase();
    if clean.is_empty() {
        return None;
    }
    SUPPORTED_ARCHITECTURES
        .iter()
        .find(|cap| cap.model_types.iter().any(|mt| *mt == clean))
}

/// Machine-readable capability manifest exported on `/v1/models/catalog`.
pub fn supported_architectures_json() -> Value {
    json!(SUPPORTED_ARCHITECTURES)
}

/// Canonical per-model reasoning/thinking effort capabilities.
/// Single source of truth shared by `GET /v1/models` (Metal 4 & CUDA) and
/// `GET /v1/models/catalog` so downstream apps (Mahi, Taura) show only the
/// effort levels each local model and backend actually support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelEffortCapabilities {
    pub supports_reasoning_effort: bool,
    pub supports_thinking_budget: bool,
    pub supported_efforts: &'static [&'static str],
    pub default_effort: Option<&'static str>,
}

/// Effort levels for thinking-capable models on backends with per-request `thinking_budget`
/// (`none` -> 0 / disabled, `low` -> 1024, `medium` -> 4096, `high` -> unbounded).
pub const SUPPORTED_EFFORTS_BUDGETED: &[&str] = &["none", "low", "medium", "high"];

/// Effort levels for thinking-capable models on backends with binary thinking toggle only
/// (`none` -> disabled, `high` -> unbounded on).
pub const SUPPORTED_EFFORTS_BINARY: &[&str] = &["none", "high"];

/// Empty effort set for non-thinking checkpoints (e.g. Llama 3, Qwen3-Coder, media/embed models).
pub const SUPPORTED_EFFORTS_NONE: &[&str] = &[];

/// Derive canonical reasoning/thinking effort capabilities for a model on budgeted backends
/// (Metal 4) with no server-wide `--thinking-budget` cap configured.
#[allow(dead_code)]
pub fn model_effort_capabilities(thinking_capable: bool) -> ModelEffortCapabilities {
    model_effort_capabilities_with_budget(thinking_capable, None)
}

/// Derive canonical reasoning/thinking effort capabilities for a model on budgeted backends
/// (Metal 4), aligning `default_effort` with the active server `--thinking-budget` default.
pub fn model_effort_capabilities_with_budget(
    thinking_capable: bool,
    default_thinking_budget: Option<usize>,
) -> ModelEffortCapabilities {
    if !thinking_capable {
        return ModelEffortCapabilities {
            supports_reasoning_effort: false,
            supports_thinking_budget: false,
            supported_efforts: SUPPORTED_EFFORTS_NONE,
            default_effort: None,
        };
    }
    let default_effort = match default_thinking_budget {
        Some(0) => Some("none"),
        Some(1..=1024) => Some("low"),
        Some(1025..=4096) => Some("medium"),
        None | Some(_) => Some("high"),
    };
    ModelEffortCapabilities {
        supports_reasoning_effort: true,
        supports_thinking_budget: true,
        supported_efforts: SUPPORTED_EFFORTS_BUDGETED,
        default_effort,
    }
}

/// Derive canonical reasoning/thinking effort capabilities for backends that only toggle
/// thinking off vs unbounded on without a per-request `thinking_budget` cap (CUDA).
#[allow(dead_code)]
pub fn model_effort_capabilities_binary(thinking_capable: bool) -> ModelEffortCapabilities {
    if !thinking_capable {
        return ModelEffortCapabilities {
            supports_reasoning_effort: false,
            supports_thinking_budget: false,
            supported_efforts: SUPPORTED_EFFORTS_NONE,
            default_effort: None,
        };
    }
    ModelEffortCapabilities {
        supports_reasoning_effort: true,
        supports_thinking_budget: false,
        supported_efforts: SUPPORTED_EFFORTS_BINARY,
        default_effort: Some("high"),
    }
}

/// Detected model architecture family from `config.json`.
#[derive(Debug, Clone)]
pub enum ModelFamily {
    HybridMoe(ModelConfig),
    Qwen4Moe(Qwen4Config),
    StandardMoe(StandardMoeConfig),
    Dense(DenseConfig),
    NemoChonk(NemoChonkConfig),
    NemotronH(NemotronHConfig),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronHLayerKind {
    Mamba2,
    Moe,
    Attention,
    Mlp,
}

#[derive(Debug, Clone)]
pub struct NemotronHLayerSpec {
    pub layer_idx: usize,
    pub kind: NemotronHLayerKind,
    pub mamba_idx: Option<usize>,
    pub attn_idx: Option<usize>,
}

/// Runtime configuration for NVIDIA Nemotron-H / Cascade 3 hybrid Mamba-2 + ReLU2 MoE + NoPE GQA models.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct NemotronHConfig {
    #[allow(dead_code)]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub eos_token_ids: Vec<u32>,
    pub quant_bits: usize,
    pub quant_group_size: usize,
    // Mamba-2 SSM
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state_size: usize,
    pub n_groups: usize,
    pub conv_kernel: usize,
    pub use_conv_bias: bool,
    pub time_step_limit_min: f32,
    pub time_step_limit_max: f32,
    // MoE / MLP
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    // Hybrid pattern
    pub layers: Vec<NemotronHLayerSpec>,
    pub num_mamba_layers: usize,
    pub num_attn_layers: usize,
}

impl NemotronHConfig {
    pub fn summary(&self) -> String {
        let num_moe = self
            .layers
            .iter()
            .filter(|l| l.kind == NemotronHLayerKind::Moe)
            .count();
        format!(
            "NemotronH {}L ({}M/{}E/{}*), H={}, Mamba2({}h×{}, N={}), MoE({}e top-{}), GQA({}Q/{}KV×{})",
            self.num_hidden_layers,
            self.num_mamba_layers,
            num_moe,
            self.num_attn_layers,
            self.hidden_size,
            self.mamba_num_heads,
            self.mamba_head_dim,
            self.ssm_state_size,
            self.n_routed_experts,
            self.num_experts_per_tok,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
        )
    }

    pub fn mamba_d_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    pub fn mamba_conv_dim(&self) -> usize {
        self.mamba_d_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    pub fn mamba_in_proj_dim(&self) -> usize {
        self.mamba_d_inner() + self.mamba_conv_dim() + self.mamba_num_heads
    }

    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let mt = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("nemotron_h")
            .trim()
            .to_ascii_lowercase();
        let user_spec = crate::model_spec::lookup_user_llm_spec(&mt);
        Self::from_json_with_spec(&root, user_spec.as_ref())
    }

    pub fn from_dir_with_spec(
        model_dir: &Path,
        spec: Option<&crate::model_spec::ResolvedLlmSpec>,
    ) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        Self::from_json_with_spec(&root, spec)
    }

    #[allow(dead_code)]
    pub fn from_json(root: &Value) -> Result<Self, String> {
        Self::from_json_with_spec(root, None)
    }

    pub fn from_json_with_spec(
        root: &Value,
        spec: Option<&crate::model_spec::ResolvedLlmSpec>,
    ) -> Result<Self, String> {
        let tc = spec
            .and_then(|s| s.dims.config_section.as_deref())
            .and_then(|sec| root.get(sec))
            .or_else(|| root.get("text_config"))
            .unwrap_or(root);
        let empty_aliases = std::collections::HashMap::new();
        let aliases = spec.map(|s| &s.dims.field_aliases).unwrap_or(&empty_aliases);
        let dims = spec.map(|s| &s.dims);
        let u = |k: &str, override_val: Option<usize>, default: usize| -> usize {
            if let Some(ov) = override_val {
                return ov;
            }
            if let Some(alias) = aliases.get(k) {
                if let Some(v) = root
                    .get(alias.as_str())
                    .or_else(|| tc.get(alias.as_str()))
                    .and_then(|v| v.as_u64())
                {
                    return v as usize;
                }
            }
            root.get(k)
                .or_else(|| tc.get(k))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let f = |k: &str, override_val: Option<f32>, default: f32| -> f32 {
            if let Some(ov) = override_val {
                return ov;
            }
            root.get(k)
                .or_else(|| tc.get(k))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(default)
        };
        let b = |k: &str, override_val: Option<bool>, default: bool| -> bool {
            if let Some(ov) = override_val {
                return ov;
            }
            root.get(k)
                .or_else(|| tc.get(k))
                .and_then(|v| v.as_bool())
                .unwrap_or(default)
        };

        let hidden_size = u("hidden_size", dims.and_then(|d| d.hidden_size), 2688);
        let num_attention_heads = u("num_attention_heads", dims.and_then(|d| d.num_attention_heads), 32);
        let num_key_value_heads = u("num_key_value_heads", dims.and_then(|d| d.num_key_value_heads), 2);
        let head_dim = u("head_dim", dims.and_then(|d| d.head_dim), hidden_size / num_attention_heads.max(1));
        let num_hidden_layers = u("num_hidden_layers", dims.and_then(|d| d.num_layers), 52);

        let cfg_pattern = root
            .get("hybrid_override_pattern")
            .or_else(|| tc.get("hybrid_override_pattern"))
            .and_then(|v| v.as_str());
        let pattern = crate::model_spec::compile_nemotron_h_pattern(
            spec.map(|s| &s.layers),
            num_hidden_layers,
            cfg_pattern,
        )?;

        let mut layers = Vec::with_capacity(pattern.len());
        let mut num_mamba_layers = 0usize;
        let mut num_attn_layers = 0usize;
        for (idx, ch) in pattern.chars().enumerate() {
            let (kind, mamba_idx, attn_idx) = match ch {
                'M' => {
                    let mi = num_mamba_layers;
                    num_mamba_layers += 1;
                    (NemotronHLayerKind::Mamba2, Some(mi), None)
                }
                'E' => (NemotronHLayerKind::Moe, None, None),
                '*' => {
                    let ai = num_attn_layers;
                    num_attn_layers += 1;
                    (NemotronHLayerKind::Attention, None, Some(ai))
                }
                '-' => (NemotronHLayerKind::Mlp, None, None),
                other => {
                    return Err(format!(
                        "Unsupported layer symbol '{other}' at index {idx} in nemotron_h hybrid_override_pattern"
                    ));
                }
            };
            layers.push(NemotronHLayerSpec {
                layer_idx: idx,
                kind,
                mamba_idx,
                attn_idx,
            });
        }
        if layers.len() != num_hidden_layers {
            return Err(format!(
                "nemotron_h hybrid_override_pattern length {} != num_hidden_layers {}",
                layers.len(),
                num_hidden_layers
            ));
        }

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = root.get("eos_token_id").or_else(|| tc.get("eos_token_id")) {
            if let Some(id) = eos.as_u64() {
                eos_token_ids.push(id as u32);
            } else if let Some(arr) = eos.as_array() {
                for item in arr {
                    if let Some(id) = item.as_u64() {
                        eos_token_ids.push(id as u32);
                    }
                }
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.push(2);
            eos_token_ids.push(11);
        }

        let qcfg = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"));
        let quant_bits = dims
            .and_then(|d| d.quant_bits)
            .or_else(|| qcfg.and_then(|q| q.get("bits")).and_then(|v| v.as_u64()).map(|v| v as usize))
            .unwrap_or(4);
        let quant_group_size = dims
            .and_then(|d| d.quant_group_size)
            .or_else(|| qcfg.and_then(|q| q.get("group_size")).and_then(|v| v.as_u64()).map(|v| v as usize))
            .unwrap_or(64);

        let (time_step_limit_min, time_step_limit_max) = root
            .get("time_step_limit")
            .or_else(|| tc.get("time_step_limit"))
            .and_then(|v| v.as_array())
            .and_then(|a| {
                if a.len() >= 2 {
                    Some((
                        a[0].as_f64().unwrap_or(0.0) as f32,
                        a[1].as_f64().unwrap_or(f32::INFINITY as f64) as f32,
                    ))
                } else {
                    None
                }
            })
            .unwrap_or((0.0, f32::INFINITY));

        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("nemotron_h")
            .to_string();

        let inter_sz = u("intermediate_size", dims.and_then(|d| d.intermediate_size), 1856);
        Ok(Self {
            model_type,
            vocab_size: u("vocab_size", dims.and_then(|d| d.vocab_size), 131072),
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps: f("layer_norm_epsilon", dims.and_then(|d| d.rms_norm_eps), f("norm_eps", dims.and_then(|d| d.rms_norm_eps), 1e-5)),
            max_position_embeddings: u("max_position_embeddings", None, 1_048_576),
            eos_token_ids,
            quant_bits,
            quant_group_size,
            mamba_num_heads: u("mamba_num_heads", dims.and_then(|d| d.mamba_num_heads), 64),
            mamba_head_dim: u("mamba_head_dim", dims.and_then(|d| d.mamba_head_dim), 64),
            ssm_state_size: u("ssm_state_size", dims.and_then(|d| d.ssm_state_size), 128),
            n_groups: u("n_groups", dims.and_then(|d| d.n_groups), 8),
            conv_kernel: u("conv_kernel", dims.and_then(|d| d.conv_kernel), 4),
            use_conv_bias: b("use_conv_bias", dims.and_then(|d| d.use_conv_bias), true),
            time_step_limit_min,
            time_step_limit_max,
            intermediate_size: inter_sz,
            moe_intermediate_size: u("moe_intermediate_size", dims.and_then(|d| d.moe_intermediate_size), inter_sz),
            moe_shared_expert_intermediate_size: u("moe_shared_expert_intermediate_size", dims.and_then(|d| d.shared_expert_intermediate_size), 3712),
            n_routed_experts: u("n_routed_experts", dims.and_then(|d| d.num_experts), 128),
            n_shared_experts: u("n_shared_experts", dims.and_then(|d| d.n_shared_experts), 1),
            num_experts_per_tok: u("num_experts_per_tok", dims.and_then(|d| d.top_k), 6),
            n_group: u("n_group", None, 1),
            topk_group: u("topk_group", None, 1),
            norm_topk_prob: b("norm_topk_prob", dims.and_then(|d| d.norm_topk_prob), true),
            routed_scaling_factor: f("routed_scaling_factor", dims.and_then(|d| d.routed_scaling_factor), 2.5),
            layers,
            num_mamba_layers,
            num_attn_layers,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkMixer {
    Gdp,
    SparseMqa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkFfn {
    None,
    Dense,
    ShortcutMoe,
}

#[derive(Debug, Clone)]
pub struct NemoChonkBlockSpec {
    #[allow(dead_code)]
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
    pub mixer: NemoChonkMixer,
    pub ffn: NemoChonkFfn,
    pub has_indexer: bool,
    pub gdp_idx: Option<usize>,
    pub attn_idx: Option<usize>,
}

/// Runtime configuration for Mistral 5 / NemoChonk hybrid GDP + DSA Sparse-MQA + Shortcut Latent MXFP4 MoE models.
#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    #[allow(dead_code)]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub dense_intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    #[allow(dead_code)]
    pub max_position_embeddings: usize,
    pub eos_token_ids: Vec<u32>,
    pub num_residual_streams: usize,
    pub wide_residual_max_forget: f32,
    pub clamped_relu2_scale: f32,
    // GDP (Gated Delta Product)
    pub gdp_num_qk_heads: usize,
    pub gdp_num_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel: usize,
    pub gdp_num_householder: usize,
    // DSA sparse indexer
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    // Latent Shortcut MoE (MXFP4 routed experts + BF16 shared expert)
    pub num_experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub expert_latent_dim: usize,
    pub blocks: Vec<NemoChonkBlockSpec>,
    pub num_gdp_layers: usize,
    pub num_attn_layers: usize,
}

impl NemoChonkConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        Self::from_dir_with_spec(model_dir, None)
    }

    pub fn from_dir_with_spec(
        model_dir: &Path,
        spec: Option<&crate::model_spec::ResolvedLlmSpec>,
    ) -> Result<Self, String> {
        let params_path = model_dir.join("params.json");
        let text = std::fs::read_to_string(&params_path)
            .map_err(|e| format!("Failed reading {}: {e}", params_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", params_path.display()))?;
        let dims = spec.map(|s| &s.dims);

        let hidden_size = dims
            .and_then(|d| d.hidden_size)
            .unwrap_or(read_usize(&root, "dim", None)?);
        let vocab_size = dims
            .and_then(|d| d.vocab_size)
            .unwrap_or(read_usize(&root, "vocab_size", Some(262_144))?);
        let dense_intermediate_size = dims
            .and_then(|d| d.intermediate_size)
            .unwrap_or(read_usize(&root, "hidden_dim", Some(hidden_size * 4))?);
        let num_heads = dims
            .and_then(|d| d.num_attention_heads)
            .unwrap_or(read_usize(&root, "n_heads", Some(16))?);
        let num_kv_heads = dims
            .and_then(|d| d.num_key_value_heads)
            .unwrap_or(read_usize(&root, "n_kv_heads", Some(1))?);
        let head_dim = dims
            .and_then(|d| d.head_dim)
            .unwrap_or(read_usize(&root, "head_dim", Some(256))?);
        let rms_norm_eps = dims
            .and_then(|d| d.rms_norm_eps)
            .unwrap_or_else(|| root.get("norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32);
        let max_position_embeddings = read_usize(&root, "max_position_embeddings", Some(1_048_576))?;
        let clamped_relu2_scale = dims
            .and_then(|d| d.clamped_relu2_scale)
            .unwrap_or_else(|| {
                root.get("squared_relu_tanh_clamp_scale")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(16.0) as f32
            });

        let wide_res = root
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .unwrap_or(&Value::Null);
        let num_residual_streams = wide_res
            .get("num_residuals")
            .and_then(|v| v.as_u64())
            .unwrap_or(3) as usize;
        let wide_residual_max_forget = wide_res
            .get("retention")
            .and_then(|r| r.get("max_forget"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.1) as f32;

        let gdp = root.get("gdp").unwrap_or(&Value::Null);
        let gdp_num_qk_heads = gdp.get("n_qk_heads").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
        let gdp_num_v_heads = gdp.get("n_v_heads").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
        let gdp_qk_head_dim = gdp.get("qk_head_dim").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let gdp_v_head_dim = gdp.get("v_head_dim").and_then(|v| v.as_u64()).unwrap_or(64) as usize;
        let gdp_conv_kernel = gdp.get("conv_kernel_size").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
        let gdp_num_householder = gdp.get("num_householder").and_then(|v| v.as_u64()).unwrap_or(3) as usize;

        let dsa = root.get("dsa").unwrap_or(&Value::Null);
        let dsa_topk = dsa.get("topk").and_then(|v| v.as_u64()).unwrap_or(2048) as usize;
        let dsa_n_heads = dsa.get("n_heads").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
        let dsa_head_dim = dsa.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let dsa_norm_eps = dsa.get("norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
        let dsa_sharing: Vec<&str> = dsa
            .get("sharing")
            .and_then(|v| v.as_str())
            .map(|s| s.split(',').map(str::trim).collect())
            .unwrap_or_default();

        let moe = root.get("moe").unwrap_or(&Value::Null);
        let num_experts = moe.get("num_experts").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
        let top_k = moe.get("num_experts_per_tok").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
        let routed_scale = moe.get("routed_scale").and_then(|v| v.as_f64()).unwrap_or(3.16) as f32;
        let expert_hidden_dim = moe.get("expert_hidden_dim").and_then(|v| v.as_u64()).unwrap_or(4096) as usize;
        let expert_latent_dim = moe.get("expert_latent_dim").and_then(|v| v.as_u64()).unwrap_or(768) as usize;

        let pattern_owned = spec
            .and_then(|s| s.layers.hybrid_pattern.as_deref())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                root.get("hybrid_layer_pattern")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            })
            .ok_or_else(|| "params.json missing hybrid_layer_pattern".to_string())?;
        let pattern = pattern_owned.as_str();

        let mut blocks: Vec<NemoChonkBlockSpec> = Vec::new();
        let mut num_gdp_layers = 0usize;
        let mut num_attn_layers = 0usize;

        for (sub_idx, ch) in pattern.chars().enumerate() {
            match ch {
                'M' | '*' => {
                    let is_gdp = ch == 'M';
                    let gdp_idx = if is_gdp {
                        let i = num_gdp_layers;
                        num_gdp_layers += 1;
                        Some(i)
                    } else {
                        None
                    };
                    let attn_idx = if !is_gdp {
                        let i = num_attn_layers;
                        num_attn_layers += 1;
                        Some(i)
                    } else {
                        None
                    };
                    let has_indexer = !is_gdp
                        && dsa_sharing
                            .get(sub_idx)
                            .copied()
                            .unwrap_or("full")
                            == "full";
                    blocks.push(NemoChonkBlockSpec {
                        block_idx: blocks.len(),
                        mixer_sublayer: sub_idx,
                        ffn_sublayer: None,
                        mixer: if is_gdp {
                            NemoChonkMixer::Gdp
                        } else {
                            NemoChonkMixer::SparseMqa
                        },
                        ffn: NemoChonkFfn::None,
                        has_indexer,
                        gdp_idx,
                        attn_idx,
                    });
                }
                '-' | 'E' => {
                    let last = blocks.last_mut().ok_or_else(|| {
                        format!("Invalid hybrid_layer_pattern: FFN '{ch}' at {sub_idx} without preceding mixer")
                    })?;
                    if last.ffn != NemoChonkFfn::None {
                        return Err(format!(
                            "Invalid hybrid_layer_pattern: consecutive FFN '{ch}' at {sub_idx}"
                        ));
                    }
                    if ch == '-' {
                        last.ffn = NemoChonkFfn::Dense;
                        last.ffn_sublayer = Some(sub_idx);
                    } else {
                        last.ffn = NemoChonkFfn::ShortcutMoe;
                        // In consolidated Mistral 5 checkpoints, Shortcut MoE weights live under the mixer's sublayer index.
                        last.ffn_sublayer = Some(last.mixer_sublayer);
                    }
                }
                other => {
                    return Err(format!(
                        "Unsupported symbol '{other}' in hybrid_layer_pattern at index {sub_idx}"
                    ));
                }
            }
        }

        // Tekken v15 EOS = </s> (token ID 2)
        let eos_token_ids = vec![2u32];

        Ok(Self {
            model_type: "nemochonk".to_string(),
            vocab_size,
            hidden_size,
            dense_intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            max_position_embeddings,
            eos_token_ids,
            num_residual_streams,
            wide_residual_max_forget,
            clamped_relu2_scale,
            gdp_num_qk_heads,
            gdp_num_v_heads,
            gdp_qk_head_dim,
            gdp_v_head_dim,
            gdp_conv_kernel,
            gdp_num_householder,
            dsa_topk,
            dsa_n_heads,
            dsa_head_dim,
            dsa_norm_eps,
            num_experts,
            top_k,
            routed_scale,
            expert_hidden_dim,
            expert_latent_dim,
            blocks,
            num_gdp_layers,
            num_attn_layers,
        })
    }

    pub fn summary(&self) -> String {
        let moe_layers = self
            .blocks
            .iter()
            .filter(|b| b.ffn == NemoChonkFfn::ShortcutMoe)
            .count();
        let dense_layers = self
            .blocks
            .iter()
            .filter(|b| b.ffn == NemoChonkFfn::Dense)
            .count();
        format!(
            "nemochonk (Mistral 5 WideRes×{} + GDP×{} + SparseMQA×{} + LatentMoE×{} [E={} top-{} MXFP4] + Dense×{}) | H={} V={}",
            self.num_residual_streams,
            self.num_gdp_layers,
            self.num_attn_layers,
            moe_layers,
            self.num_experts,
            self.top_k,
            dense_layers,
            self.hidden_size,
            self.vocab_size
        )
    }
}

/// Llama 3 smooth wavelength RoPE scaling parameters.
#[derive(Debug, Clone, Copy)]
pub struct Llama3RopeScaling {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

/// Runtime model configuration for standard Dense GQA + SwiGLU Transformers (`qwen3`, `llama`, `mistral`, `qwen2`).
#[derive(Debug, Clone)]
pub struct DenseConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub llama3_rope: Option<Llama3RopeScaling>,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
    pub quant_bits: usize,
    pub quant_group_size: usize,
    pub kv_int8: bool,
    pub kv_q4: bool,
    /// Per-layer RoPE enable flags (`false` = NoPE layer, e.g. Muse Glimmer full-attention layers).
    pub layer_use_rope: Vec<bool>,
    /// Per-layer sliding window size (`0` = full causal attention, `>0` = sliding window tokens).
    pub layer_sliding_window: Vec<u32>,
    pub weight_names: crate::model_spec::CompiledWeightNames,
    pub shader_spec: crate::model_spec::CompiledShaderSpec,
    #[allow(dead_code)]
    pub opt_profile: crate::model_spec::LlmOptProfile,
}

pub fn detect_model_family(model_dir: &Path) -> Result<ModelFamily, String> {
    if let Some(gguf_path) = crate::gguf::resolve_gguf_file(model_dir) {
        let gf = crate::gguf::GgufFile::open(&gguf_path)?;
        return gf.detect_model_family();
    }
    let params_path = model_dir.join("params.json");
    if params_path.exists() {
        if let Ok(text) = std::fs::read_to_string(&params_path) {
            if let Ok(root) = serde_json::from_str::<Value>(&text) {
                if root.get("hybrid_layer_pattern").is_some() && root.get("gdp").is_some() {
                    return Ok(ModelFamily::NemoChonk(NemoChonkConfig::from_dir(model_dir)?));
                }
            }
        }
    }
    let cfg_path = model_dir.join("config.json");
    let text = std::fs::read_to_string(&cfg_path)
        .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
    let root: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
    let tc = root.get("text_config").unwrap_or(&root);
    let mt = root
        .get("model_type")
        .and_then(|v| v.as_str())
        .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if mt.is_empty() {
        return Ok(ModelFamily::HybridMoe(ModelConfig::from_dir(model_dir)?));
    }
    // User-defined ModelSpec takes precedence over static built-in capability table.
    if let Some(user_spec) = crate::model_spec::lookup_user_llm_spec(&mt) {
        return match user_spec.family.as_str() {
            "dense" => Ok(ModelFamily::Dense(DenseConfig::from_dir_with_spec(
                model_dir,
                Some(&user_spec),
            )?)),
            "standard_moe" => Ok(ModelFamily::StandardMoe(
                StandardMoeConfig::from_dir_with_spec(model_dir, Some(&user_spec))?,
            )),
            "qwen4_moe" => Ok(ModelFamily::Qwen4Moe(Qwen4Config::from_dir_with_spec(
                model_dir,
                Some(&user_spec),
            )?)),
            "nemochonk" => Ok(ModelFamily::NemoChonk(NemoChonkConfig::from_dir_with_spec(
                model_dir,
                Some(&user_spec),
            )?)),
            "nemotron_h" => Ok(ModelFamily::NemotronH(NemotronHConfig::from_dir_with_spec(
                model_dir,
                Some(&user_spec),
            )?)),
            "hybrid_moe" => Ok(ModelFamily::HybridMoe(ModelConfig::from_dir_with_spec(
                model_dir,
                Some(&user_spec),
            )?)),
            other => Err(format!(
                "unsupported_model_type:{mt}: user ModelSpec `{}` targets unsupported family `{other}`",
                user_spec.spec_name
            )),
        };
    }
    match lookup_architecture_capability(&mt).map(|c| c.family) {
        Some("dense") => Ok(ModelFamily::Dense(DenseConfig::from_dir(model_dir)?)),
        Some("standard_moe") => Ok(ModelFamily::StandardMoe(StandardMoeConfig::from_dir(model_dir)?)),
        Some("qwen4_moe") => Ok(ModelFamily::Qwen4Moe(Qwen4Config::from_dir(model_dir)?)),
        Some("nemochonk") => Ok(ModelFamily::NemoChonk(NemoChonkConfig::from_dir(model_dir)?)),
        Some("nemotron_h") => Ok(ModelFamily::NemotronH(NemotronHConfig::from_dir(model_dir)?)),
        Some("hybrid_moe") => Ok(ModelFamily::HybridMoe(ModelConfig::from_dir(model_dir)?)),
        _ => Err(format!(
            "unsupported_model_type:{mt}: Sinter ({}) does not yet implement architecture '{mt}'. Add a ~/.config/sinter/models/{mt}.toml ModelSpec or run sinter-arch-radar.",
            current_backend_name()
        )),
    }
}

impl DenseConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let mt = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let user_spec = crate::model_spec::lookup_user_llm_spec(&mt);
        Self::from_dir_with_spec(model_dir, user_spec.as_ref())
    }

    pub fn from_dir_with_spec(
        model_dir: &Path,
        spec: Option<&crate::model_spec::ResolvedLlmSpec>,
    ) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        let tc = spec
            .and_then(|s| s.dims.config_section.as_deref())
            .and_then(|sec| root.get(sec))
            .or_else(|| root.get("text_config"))
            .unwrap_or(&root);

        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("llama")
            .to_string();

        let empty_aliases = std::collections::HashMap::new();
        let aliases = spec.map(|s| &s.dims.field_aliases).unwrap_or(&empty_aliases);
        let dims = spec.map(|s| &s.dims);

        let vocab_size = crate::model_spec::resolve_dim_usize(
            tc,
            "vocab_size",
            dims.and_then(|d| d.vocab_size),
            aliases,
            None,
        )?;
        let hidden_size = crate::model_spec::resolve_dim_usize(
            tc,
            "hidden_size",
            dims.and_then(|d| d.hidden_size),
            aliases,
            None,
        )?;
        let intermediate_size = crate::model_spec::resolve_dim_usize(
            tc,
            "intermediate_size",
            dims.and_then(|d| d.intermediate_size),
            aliases,
            None,
        )?;
        let num_layers = crate::model_spec::resolve_dim_usize(
            tc,
            "num_hidden_layers",
            dims.and_then(|d| d.num_layers),
            aliases,
            None,
        )?;
        let num_attention_heads = crate::model_spec::resolve_dim_usize(
            tc,
            "num_attention_heads",
            dims.and_then(|d| d.num_attention_heads),
            aliases,
            None,
        )?;
        let num_key_value_heads = crate::model_spec::resolve_dim_usize(
            tc,
            "num_key_value_heads",
            dims.and_then(|d| d.num_key_value_heads),
            aliases,
            Some(num_attention_heads),
        )?;
        let head_dim = crate::model_spec::resolve_dim_usize(
            tc,
            "head_dim",
            dims.and_then(|d| d.head_dim),
            aliases,
            Some(hidden_size / num_attention_heads.max(1)),
        )?;

        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = dims
            .and_then(|d| d.rope_theta)
            .or_else(|| rope_params.and_then(|rp| rp.get("rope_theta").and_then(|v| v.as_f64())))
            .or_else(|| tc.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(500_000.0);
        let partial_rotary_factor = dims
            .and_then(|d| d.partial_rotary_factor)
            .or_else(|| {
                rope_params
                    .and_then(|rp| rp.get("partial_rotary_factor").and_then(|v| v.as_f64()))
            })
            .unwrap_or_else(|| read_f64(tc, "partial_rotary_factor", 1.0));

        let llama3_rope = tc
            .get("rope_scaling")
            .and_then(|rs| rs.as_object())
            .and_then(|rs| {
                let rtype = rs
                    .get("rope_type")
                    .or_else(|| rs.get("type"))
                    .and_then(|v| v.as_str())?;
                if rtype == "llama3" {
                    Some(Llama3RopeScaling {
                        factor: rs.get("factor").and_then(|v| v.as_f64()).unwrap_or(8.0),
                        low_freq_factor: rs.get("low_freq_factor").and_then(|v| v.as_f64()).unwrap_or(1.0),
                        high_freq_factor: rs.get("high_freq_factor").and_then(|v| v.as_f64()).unwrap_or(4.0),
                        original_max_position_embeddings: rs
                            .get("original_max_position_embeddings")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(8192.0),
                    })
                } else {
                    None
                }
            });

        let rms_norm_eps = dims
            .and_then(|d| d.rms_norm_eps)
            .unwrap_or_else(|| read_f64(tc, "rms_norm_eps", 1e-6) as f32);
        let tie_word_embeddings = dims
            .and_then(|d| d.tie_word_embeddings)
            .or_else(|| tc.get("tie_word_embeddings").and_then(|v| v.as_bool()))
            .unwrap_or(false);
        let eos_token_ids = parse_eos_ids(model_dir, &root, tc);

        let quant_obj = root.get("quantization").or_else(|| root.get("quantization_config"));
        let quant_bits = dims
            .and_then(|d| d.quant_bits)
            .or_else(|| quant_obj.and_then(|q| q.get("bits").and_then(|v| v.as_u64())).map(|v| v as usize))
            .unwrap_or(4);
        let quant_group_size = dims
            .and_then(|d| d.quant_group_size)
            .or_else(|| quant_obj.and_then(|q| q.get("group_size").and_then(|v| v.as_u64())).map(|v| v as usize))
            .unwrap_or(64);

        let weight_names = spec
            .map(|s| s.weight_names.clone())
            .unwrap_or_default();
        let mut shader_spec = spec
            .map(|s| s.shader)
            .unwrap_or_default();
        let mt_lower = model_type.trim().to_ascii_lowercase();
        let is_muse_glimmer = mt_lower == "muse_glimmer" || mt_lower == "muse_glimmer_text";
        if is_muse_glimmer && spec.is_none() {
            shader_spec.embed_rmsnorm = true;
            shader_spec.weightless_qk_norm = true;
            shader_spec.rms_norm_unit_offset = true;
            shader_spec.final_norm_unit_offset = Some(false);
            shader_spec.sandwich_norm = true;
        }
        if shader_spec.qk_scale_factor == 1.0 {
            if let Some(s) = tc
                .get("qk_scale_factor")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0 && v <= 100.0)
            {
                shader_spec.qk_scale_factor = s as f32;
            }
        }
        if shader_spec.post_norm_eps <= 0.0 {
            if let Some(e) = tc
                .get("post_norm_eps")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0 && v <= 1.0)
            {
                shader_spec.post_norm_eps = e as f32;
            }
        }
        if shader_spec.output_multiplier == 1.0 {
            if let Some(m) = tc
                .get("output_multiplier")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0 && v <= 100.0)
            {
                shader_spec.output_multiplier = m as f32;
            }
        }
        if shader_spec.attn_logit_softcap <= 0.0 {
            if let Some(c) = tc
                .get("attn_logit_softcapping")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0 && v <= 500.0)
            {
                shader_spec.attn_logit_softcap = c as f32;
            }
        }
        if shader_spec.final_logit_softcap <= 0.0 {
            if let Some(c) = tc
                .get("final_logit_softcapping")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0 && v <= 500.0)
            {
                shader_spec.final_logit_softcap = c as f32;
            }
        }
        let layer_use_rope: Vec<bool> = match tc.get("layer_rope_theta").and_then(|v| v.as_array()) {
            Some(arr) if arr.len() == num_layers => arr
                .iter()
                .map(|v| v.as_f64().map(|t| t > 0.0).unwrap_or(true))
                .collect(),
            _ => vec![true; num_layers],
        };
        let sw_default = tc
            .get("sliding_window")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(0);
        let layer_sliding_window: Vec<u32> = match tc.get("layer_types").and_then(|v| v.as_array()) {
            Some(arr) if arr.len() == num_layers && sw_default > 0 => arr
                .iter()
                .map(|v| {
                    if v.as_str() == Some("sliding_attention") {
                        sw_default
                    } else {
                        0
                    }
                })
                .collect(),
            _ => vec![0; num_layers],
        };
        let opt_profile = spec
            .map(|s| s.opt.clone())
            .unwrap_or_default();
        let kv_mode = opt_profile.kv_mode.trim().to_ascii_lowercase();
        let kv_q4 = kv_mode == "q4";
        let kv_int8 = kv_mode == "int8";

        let cfg = Self {
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rope_theta,
            partial_rotary_factor,
            llama3_rope,
            rms_norm_eps,
            tie_word_embeddings,
            eos_token_ids,
            quant_bits,
            quant_group_size,
            kv_int8,
            kv_q4,
            layer_use_rope,
            layer_sliding_window,
            weight_names,
            shader_spec,
            opt_profile,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn validate(&self) -> Result<(), String> {
        if (self.quant_bits != 4 && self.quant_bits != 8) || self.quant_group_size != 64 {
            return Err(format!(
                "Unsupported quantization for `{}`: {}-bit group_size={} (sinter requires 4-bit or 8-bit group_size=64)",
                self.model_type, self.quant_bits, self.quant_group_size
            ));
        }
        if self.hidden_size == 0 || self.hidden_size % 64 != 0 {
            return Err(format!("Dense model hidden_size={} must be a positive multiple of 64", self.hidden_size));
        }
        if self.intermediate_size == 0 || self.intermediate_size % 64 != 0 {
            return Err(format!("Dense model intermediate_size={} must be a positive multiple of 64", self.intermediate_size));
        }
        if self.head_dim == 0 || self.head_dim % 32 != 0 || self.head_dim > 256 {
            return Err(format!("Dense model head_dim={} must be a multiple of 32 up to 256", self.head_dim));
        }
        if self.num_key_value_heads == 0 || self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(format!(
                "Dense model num_attention_heads={} must be divisible by num_key_value_heads={}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.q_dim() % 64 != 0 || self.kv_dim() % 64 != 0 {
            return Err(format!(
                "Dense model q_dim={} and kv_dim={} must be multiples of 64",
                self.q_dim(),
                self.kv_dim()
            ));
        }
        Ok(())
    }

    #[allow(dead_code)]
    #[allow(dead_code)]
    pub fn is_eos(&self, tok: u32) -> bool {
        self.eos_token_ids.contains(&tok)
    }

    pub fn shader_header(&self, is_f16: bool, has_qk_norm: bool, has_qkv_bias: bool) -> String {
        self.shader_header_with_features(
            is_f16,
            has_qk_norm,
            has_qkv_bias,
            false,
            self.shader_spec.sandwich_norm,
        )
    }

    pub fn shader_header_with_features(
        &self,
        is_f16: bool,
        has_qk_norm: bool,
        has_qkv_bias: bool,
        has_attn_gate: bool,
        has_sandwich_norm: bool,
    ) -> String {
        let rotary_dim = ((self.head_dim as f64) * self.partial_rotary_factor).round() as usize;
        let rope_half = (rotary_dim / 2).max(1);
        let mut rope_vals = String::new();
        for i in 0..rope_half {
            let mut inv = 1.0f64 / self.rope_theta.powf((2 * i) as f64 / (rotary_dim as f64));
            if let Some(l3) = self.llama3_rope {
                let wavelen = 2.0 * std::f64::consts::PI / inv;
                let low_wavelen = l3.original_max_position_embeddings / l3.low_freq_factor;
                let high_wavelen = l3.original_max_position_embeddings / l3.high_freq_factor;
                if wavelen > low_wavelen {
                    inv /= l3.factor;
                } else if wavelen >= high_wavelen {
                    let smooth = (l3.original_max_position_embeddings / wavelen - l3.low_freq_factor)
                        / (l3.high_freq_factor - l3.low_freq_factor);
                    inv = (1.0 - smooth) * (inv / l3.factor) + smooth * inv;
                }
            }
            if i > 0 {
                rope_vals.push_str(", ");
            }
            if i % 4 == 0 {
                rope_vals.push('\n');
                rope_vals.push_str("    ");
            }
            rope_vals.push_str(&format!("{inv:.16}f"));
        }

        let sb_type = if is_f16 { "half" } else { "bfloat" };
        let sb2_type = if is_f16 { "half2" } else { "bfloat2" };
        let (use_tg_x, use_tg_x_f32, use_tg_q, i_tile_groups) =
            self.shader_spec
                .resolve_dense_tg_sram(self.hidden_size, self.q_dim(), self.intermediate_size);
        let use_tg_inter = 1; // Tiled in chunks of <= 64 groups (8.5 KB) -> fits EVERY model at high occupancy!
        // Bank-conflict-free group stride: 68 elements/group (17 float4 or 17 half4) eliminates 32-way Apple9 TG-SRAM bank conflicts!
        let h_groups = self.hidden_size / 64;
        let q_groups = self.q_dim() / 64;
        let mut tg_xh_len = 68usize;
        if use_tg_x_f32 == 1 {
            tg_xh_len = tg_xh_len.max(h_groups * 68 * 2);
        } else if use_tg_x == 1 {
            tg_xh_len = tg_xh_len.max(h_groups * 68);
        }
        if use_tg_q == 1 {
            tg_xh_len = tg_xh_len.max(q_groups * 68);
        }
        tg_xh_len = tg_xh_len.max(i_tile_groups * 68);
        // Stage B aliases s_q, s_kcur, s_vcur, and s_out[8*HD] inside s_xh (11*HD floats = 22*HD halves).
        tg_xh_len = tg_xh_len.max(22 * self.head_dim);
        let tg_gsum_len = h_groups.max(q_groups).max(i_tile_groups).max(32);

        let post_norm_eps = if self.shader_spec.post_norm_eps > 0.0 {
            self.shader_spec.post_norm_eps
        } else {
            self.rms_norm_eps
        };
        let final_norm_unit_offset = self
            .shader_spec
            .final_norm_unit_offset
            .unwrap_or(self.shader_spec.rms_norm_unit_offset);
        let has_layer_rope_mask = self.layer_use_rope.iter().any(|&r| !r);
        let has_sliding_window = self.layer_sliding_window.iter().any(|&w| w > 0);
        let qk_scale_factor = if self.shader_spec.qk_scale_factor > 0.0 {
            self.shader_spec.qk_scale_factor
        } else {
            1.0
        };
        let output_multiplier = if self.shader_spec.output_multiplier > 0.0 {
            self.shader_spec.output_multiplier
        } else {
            1.0
        };

        format!(
            "#define DENSE_H {}u\n\
             #define DENSE_H_GROUPS {}u\n\
             #define DENSE_INTER {}u\n\
             #define DENSE_I_GROUPS {}u\n\
             #define DENSE_NH {}u\n\
             #define DENSE_NKV {}u\n\
             #define DENSE_HD {}u\n\
             #define DENSE_Q_DIM {}u\n\
             #define DENSE_Q_GROUPS {}u\n\
             #define DENSE_KV_DIM {}u\n\
             #define DENSE_GQA_RATIO {}u\n\
             #define DENSE_ROTARY_DIM {}u\n\
             #define DENSE_ROPE_HALF {}u\n\
             #define DENSE_HAS_QK_NORM {}\n\
             #define DENSE_HAS_QKV_BIAS {}\n\
             #define DENSE_HAS_EMBED_NORM {}\n\
             #define DENSE_WEIGHTLESS_QK_NORM {}\n\
             #define DENSE_QK_SCALE_FACTOR {:.8}f\n\
             #define DENSE_HAS_ATTN_GATE {}\n\
             #define DENSE_HAS_SANDWICH_NORM {}\n\
             #define DENSE_POST_NORM_EPS {:.10e}f\n\
             #define DENSE_FINAL_NORM_UNIT_OFFSET {}\n\
             #define DENSE_OUTPUT_MULTIPLIER {:.10}f\n\
             #define DENSE_HAS_LAYER_ROPE_MASK {}\n\
             #define DENSE_HAS_SLIDING_WINDOW {}\n\
             #define DENSE_USE_TG_X {}\n\
             #define DENSE_USE_TG_X_F32 {}\n\
             #define DENSE_USE_TG_Q {}\n\
             #define DENSE_USE_TG_INTER {}\n\
             #define DENSE_TG_XH_LEN {}u\n\
             #define DENSE_TG_GSUM_LEN {}u\n\
             #define DENSE_QUANT_BITS {}\n\
             #define DENSE_KV_INT8 {}\n\
             #define DENSE_KV_Q4 {}\n\
             #define DENSE_FFN_ACT {}\n\
             #define DENSE_RMS_UNIT_OFFSET {}\n\
             #define DENSE_HAS_ATTN_SOFTCAP {}\n\
             #define DENSE_ATTN_SOFTCAP {:.6}f\n\
             #define DENSE_HAS_FINAL_SOFTCAP {}\n\
             #define DENSE_FINAL_SOFTCAP {:.6}f\n\
             #define SB_TYPE {}\n\
             #define SB2_TYPE {}\n\
             constant float DENSE_ROPE_INV_FREQ[{}] = {{{}\n}};\n",
            self.hidden_size,
            self.hidden_size / 64,
            self.intermediate_size,
            self.intermediate_size / 64,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.q_dim(),
            self.q_dim() / 64,
            self.kv_dim(),
            self.num_attention_heads / self.num_key_value_heads,
            rotary_dim,
            rope_half,
            if has_qk_norm { 1 } else { 0 },
            if has_qkv_bias { 1 } else { 0 },
            if self.shader_spec.embed_rmsnorm { 1 } else { 0 },
            if self.shader_spec.weightless_qk_norm { 1 } else { 0 },
            qk_scale_factor,
            if has_attn_gate { 1 } else { 0 },
            if has_sandwich_norm { 1 } else { 0 },
            post_norm_eps,
            if final_norm_unit_offset { 1 } else { 0 },
            output_multiplier,
            if has_layer_rope_mask { 1 } else { 0 },
            if has_sliding_window { 1 } else { 0 },
            use_tg_x,
            use_tg_x_f32,
            use_tg_q,
            use_tg_inter,
            tg_xh_len,
            tg_gsum_len,
            self.quant_bits,
            if self.kv_int8 && !self.kv_q4 { 1 } else { 0 },
            if self.kv_q4 { 1 } else { 0 },
            self.shader_spec.activation.macro_id(),
            if self.shader_spec.rms_norm_unit_offset { 1 } else { 0 },
            if self.shader_spec.attn_logit_softcap > 0.0 { 1 } else { 0 },
            self.shader_spec.attn_logit_softcap,
            if self.shader_spec.final_logit_softcap > 0.0 { 1 } else { 0 },
            self.shader_spec.final_logit_softcap,
            sb_type,
            sb2_type,
            rope_half,
            rope_vals,
        )
    }

    pub fn summary_line(&self) -> String {
        let kv_tag = if self.kv_q4 {
            ", KV-q4"
        } else if self.kv_int8 {
            ", KV-int8"
        } else {
            ""
        };
        format!(
            "{} (dense{}) | {}L | H={} | I={} | GQA {}/{} (hd={}) | V={} | rope_theta={:.0}{}",
            self.model_type,
            kv_tag,
            self.num_layers,
            self.hidden_size,
            self.intermediate_size,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.vocab_size,
            self.rope_theta,
            if self.llama3_rope.is_some() { " (llama3)" } else { "" },
        )
    }
}

/// Runtime model configuration for universal Standard GQA + Sparse MoE Transformers
/// (`qwen3_moe`, `qwen2_moe`, `mixtral`, `olmoe`, `phimoe`, `gpt_oss`).
#[derive(Debug, Clone)]
pub struct StandardMoeConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub llama3_rope: Option<Llama3RopeScaling>,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
    pub quant_bits: usize,
    pub quant_group_size: usize,
    pub kv_int8: bool,
    pub kv_q4: bool,
    pub weight_names: crate::model_spec::CompiledWeightNames,
    pub shader_spec: crate::model_spec::CompiledShaderSpec,
    #[allow(dead_code)]
    pub opt_profile: crate::model_spec::LlmOptProfile,
}

impl StandardMoeConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let mt = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let user_spec = crate::model_spec::lookup_user_llm_spec(&mt);
        Self::from_dir_with_spec(model_dir, user_spec.as_ref())
    }

    pub fn from_dir_with_spec(
        model_dir: &Path,
        spec: Option<&crate::model_spec::ResolvedLlmSpec>,
    ) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        let tc = spec
            .and_then(|s| s.dims.config_section.as_deref())
            .and_then(|sec| root.get(sec))
            .or_else(|| root.get("text_config"))
            .unwrap_or(&root);

        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("qwen3_moe")
            .to_string();

        let empty_aliases = std::collections::HashMap::new();
        let aliases = spec.map(|s| &s.dims.field_aliases).unwrap_or(&empty_aliases);
        let dims = spec.map(|s| &s.dims);

        let vocab_size = crate::model_spec::resolve_dim_usize(
            tc,
            "vocab_size",
            dims.and_then(|d| d.vocab_size),
            aliases,
            None,
        )?;
        let hidden_size = crate::model_spec::resolve_dim_usize(
            tc,
            "hidden_size",
            dims.and_then(|d| d.hidden_size),
            aliases,
            None,
        )?;
        let num_layers = crate::model_spec::resolve_dim_usize(
            tc,
            "num_hidden_layers",
            dims.and_then(|d| d.num_layers),
            aliases,
            None,
        )?;
        let num_attention_heads = crate::model_spec::resolve_dim_usize(
            tc,
            "num_attention_heads",
            dims.and_then(|d| d.num_attention_heads),
            aliases,
            None,
        )?;
        let num_key_value_heads = crate::model_spec::resolve_dim_usize(
            tc,
            "num_key_value_heads",
            dims.and_then(|d| d.num_key_value_heads),
            aliases,
            Some(num_attention_heads),
        )?;
        let head_dim = crate::model_spec::resolve_dim_usize(
            tc,
            "head_dim",
            dims.and_then(|d| d.head_dim),
            aliases,
            Some(hidden_size / num_attention_heads.max(1)),
        )?;

        let num_experts = dims
            .and_then(|d| d.num_experts)
            .or_else(|| {
                aliases
                    .get("num_experts")
                    .and_then(|k| tc.get(k.as_str()))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
            })
            .or_else(|| {
                tc.get("num_experts")
                    .or_else(|| tc.get("num_local_experts"))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
            })
            .ok_or_else(|| "Missing `num_experts` / `num_local_experts` in MoE config.json".to_string())?;
        let top_k = crate::model_spec::resolve_dim_usize(
            tc,
            "num_experts_per_tok",
            dims.and_then(|d| d.top_k),
            aliases,
            Some(2),
        )?;
        let moe_intermediate_size = dims
            .and_then(|d| d.moe_intermediate_size)
            .or_else(|| {
                aliases
                    .get("moe_intermediate_size")
                    .and_then(|k| tc.get(k.as_str()))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
            })
            .or_else(|| {
                tc.get("moe_intermediate_size")
                    .or_else(|| tc.get("intermediate_size"))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
            })
            .ok_or_else(|| "Missing `moe_intermediate_size` / `intermediate_size` in MoE config.json".to_string())?;
        let shared_expert_intermediate_size = crate::model_spec::resolve_dim_usize(
            tc,
            "shared_expert_intermediate_size",
            dims.and_then(|d| d.shared_expert_intermediate_size),
            aliases,
            Some(0),
        )?;
        let norm_topk_prob = dims
            .and_then(|d| d.norm_topk_prob)
            .or_else(|| tc.get("norm_topk_prob").and_then(|v| v.as_bool()))
            .unwrap_or(true);

        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = dims
            .and_then(|d| d.rope_theta)
            .or_else(|| rope_params.and_then(|rp| rp.get("rope_theta").and_then(|v| v.as_f64())))
            .or_else(|| tc.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(1_000_000.0);
        let partial_rotary_factor = dims
            .and_then(|d| d.partial_rotary_factor)
            .or_else(|| {
                rope_params
                    .and_then(|rp| rp.get("partial_rotary_factor").and_then(|v| v.as_f64()))
            })
            .unwrap_or_else(|| read_f64(tc, "partial_rotary_factor", 1.0));

        let llama3_rope = tc
            .get("rope_scaling")
            .and_then(|rs| rs.as_object())
            .and_then(|rs| {
                let rtype = rs
                    .get("rope_type")
                    .or_else(|| rs.get("type"))
                    .and_then(|v| v.as_str())?;
                if rtype == "llama3" {
                    Some(Llama3RopeScaling {
                        factor: rs.get("factor").and_then(|v| v.as_f64()).unwrap_or(8.0),
                        low_freq_factor: rs.get("low_freq_factor").and_then(|v| v.as_f64()).unwrap_or(1.0),
                        high_freq_factor: rs.get("high_freq_factor").and_then(|v| v.as_f64()).unwrap_or(4.0),
                        original_max_position_embeddings: rs
                            .get("original_max_position_embeddings")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(8192.0),
                    })
                } else {
                    None
                }
            });

        let rms_norm_eps = dims
            .and_then(|d| d.rms_norm_eps)
            .unwrap_or_else(|| read_f64(tc, "rms_norm_eps", 1e-6) as f32);
        let tie_word_embeddings = dims
            .and_then(|d| d.tie_word_embeddings)
            .or_else(|| tc.get("tie_word_embeddings").and_then(|v| v.as_bool()))
            .unwrap_or(false);
        let eos_token_ids = parse_eos_ids(model_dir, &root, tc);

        let quant_obj = root.get("quantization").or_else(|| root.get("quantization_config"));
        let quant_bits = dims
            .and_then(|d| d.quant_bits)
            .or_else(|| quant_obj.and_then(|q| q.get("bits").and_then(|v| v.as_u64())).map(|v| v as usize))
            .unwrap_or(4);
        let quant_group_size = dims
            .and_then(|d| d.quant_group_size)
            .or_else(|| quant_obj.and_then(|q| q.get("group_size").and_then(|v| v.as_u64())).map(|v| v as usize))
            .unwrap_or(64);

        let weight_names = spec
            .map(|s| s.weight_names.clone())
            .unwrap_or_default();
        let mut shader_spec = spec
            .map(|s| s.shader)
            .unwrap_or_default();
        if shader_spec.attn_logit_softcap <= 0.0 {
            if let Some(c) = tc
                .get("attn_logit_softcapping")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0 && v <= 500.0)
            {
                shader_spec.attn_logit_softcap = c as f32;
            }
        }
        if shader_spec.final_logit_softcap <= 0.0 {
            if let Some(c) = tc
                .get("final_logit_softcapping")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0 && v <= 500.0)
            {
                shader_spec.final_logit_softcap = c as f32;
            }
        }
        let opt_profile = spec
            .map(|s| s.opt.clone())
            .unwrap_or_default();
        let kv_mode = opt_profile.kv_mode.trim().to_ascii_lowercase();
        let kv_q4 = kv_mode == "q4";
        let kv_int8 = kv_mode == "int8";

        let cfg = Self {
            model_type,
            vocab_size,
            hidden_size,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            num_experts,
            top_k,
            norm_topk_prob,
            rope_theta,
            partial_rotary_factor,
            llama3_rope,
            rms_norm_eps,
            tie_word_embeddings,
            eos_token_ids,
            quant_bits,
            quant_group_size,
            kv_int8,
            kv_q4,
            weight_names,
            shader_spec,
            opt_profile,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn validate(&self) -> Result<(), String> {
        if (self.quant_bits != 4 && self.quant_bits != 8) || self.quant_group_size != 64 {
            return Err(format!(
                "Unsupported quantization for `{}`: {}-bit group_size={} (sinter requires 4-bit or 8-bit group_size=64)",
                self.model_type, self.quant_bits, self.quant_group_size
            ));
        }
        if self.hidden_size == 0 || self.hidden_size % 64 != 0 {
            return Err(format!("MoE model hidden_size={} must be a positive multiple of 64", self.hidden_size));
        }
        if self.moe_intermediate_size == 0 || self.moe_intermediate_size % 64 != 0 {
            return Err(format!(
                "MoE model moe_intermediate_size={} must be a positive multiple of 64",
                self.moe_intermediate_size
            ));
        }
        if self.shared_expert_intermediate_size % 64 != 0 {
            return Err(format!(
                "MoE model shared_expert_intermediate_size={} must be a multiple of 64",
                self.shared_expert_intermediate_size
            ));
        }
        if self.head_dim == 0 || self.head_dim % 32 != 0 || self.head_dim > 256 {
            return Err(format!("MoE model head_dim={} must be a multiple of 32 up to 256", self.head_dim));
        }
        if self.num_key_value_heads == 0 || self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(format!(
                "MoE model num_attention_heads={} must be divisible by num_key_value_heads={}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.q_dim() % 64 != 0 || self.kv_dim() % 64 != 0 {
            return Err(format!(
                "MoE model q_dim={} and kv_dim={} must be multiples of 64",
                self.q_dim(),
                self.kv_dim()
            ));
        }
        if self.num_experts < 2 || self.num_experts > 512 {
            return Err(format!(
                "MoE model num_experts={} must be in 2..=512",
                self.num_experts
            ));
        }
        if self.top_k == 0 || self.top_k > 16 || self.top_k > self.num_experts {
            return Err(format!(
                "MoE model top_k={} must be in 1..=min(16, num_experts={})",
                self.top_k, self.num_experts
            ));
        }
        Ok(())
    }

    pub fn shader_header(
        &self,
        is_f16: bool,
        has_qk_norm: bool,
        qk_norm_full: bool,
        has_qkv_bias: bool,
        has_shared_expert: bool,
        has_shared_gate: bool,
    ) -> String {
        let rotary_dim = ((self.head_dim as f64) * self.partial_rotary_factor).round() as usize;
        let rope_half = (rotary_dim / 2).max(1);
        let mut rope_vals = String::new();
        for i in 0..rope_half {
            let mut inv = 1.0f64 / self.rope_theta.powf((2 * i) as f64 / (rotary_dim as f64));
            if let Some(l3) = self.llama3_rope {
                let wavelen = 2.0 * std::f64::consts::PI / inv;
                let low_wavelen = l3.original_max_position_embeddings / l3.low_freq_factor;
                let high_wavelen = l3.original_max_position_embeddings / l3.high_freq_factor;
                if wavelen > low_wavelen {
                    inv /= l3.factor;
                } else if wavelen >= high_wavelen {
                    let smooth = (l3.original_max_position_embeddings / wavelen - l3.low_freq_factor)
                        / (l3.high_freq_factor - l3.low_freq_factor);
                    inv = (1.0 - smooth) * (inv / l3.factor) + smooth * inv;
                }
            }
            if i > 0 {
                rope_vals.push_str(", ");
            }
            if i % 4 == 0 {
                rope_vals.push('\n');
                rope_vals.push_str("    ");
            }
            rope_vals.push_str(&format!("{inv:.16}f"));
        }

        let sb_type = if is_f16 { "half" } else { "bfloat" };
        let sb2_type = if is_f16 { "half2" } else { "bfloat2" };
        let shared_inter = if has_shared_expert {
            self.shared_expert_intermediate_size.max(64)
        } else {
            0
        };
        let (use_tg_x, use_tg_q) = self.shader_spec.resolve_moe_tg_sram(self.hidden_size, self.q_dim());
        let h_groups = self.hidden_size / 64;
        let q_groups = self.q_dim() / 64;
        let mut tg_xh_len = 68usize;
        if use_tg_x == 1 {
            tg_xh_len = tg_xh_len.max(h_groups * 68);
        }
        if use_tg_q == 1 {
            tg_xh_len = tg_xh_len.max(q_groups * 68);
        }
        tg_xh_len = tg_xh_len.max(22 * self.head_dim);
        let tg_gsum_len = h_groups.max(q_groups).max(32);

        format!(
            "#define MOE_H {}u\n\
             #define MOE_H_GROUPS {}u\n\
             #define MOE_INTER {}u\n\
             #define MOE_I_GROUPS {}u\n\
             #define MOE_SHARED_INTER {}u\n\
             #define MOE_SH_GROUPS {}u\n\
             #define MOE_NH {}u\n\
             #define MOE_NKV {}u\n\
             #define MOE_HD {}u\n\
             #define MOE_Q_DIM {}u\n\
             #define MOE_Q_GROUPS {}u\n\
             #define MOE_KV_DIM {}u\n\
             #define MOE_GQA_RATIO {}u\n\
             #define MOE_NUM_EXPERTS {}u\n\
             #define MOE_TOP_K {}u\n\
             #define MOE_NORM_TOPK {}\n\
             #define MOE_HAS_SHARED {}\n\
             #define MOE_HAS_SHARED_GATE {}\n\
             #define MOE_ROTARY_DIM {}u\n\
             #define MOE_ROPE_HALF {}u\n\
             #define MOE_HAS_QK_NORM {}\n\
             #define MOE_QK_NORM_FULL {}\n\
             #define MOE_HAS_QKV_BIAS {}\n\
             #define MOE_USE_TG_X {}\n\
             #define MOE_USE_TG_Q {}\n\
             #define MOE_TG_XH_LEN {}u\n\
             #define MOE_TG_GSUM_LEN {}u\n\
             #define MOE_QUANT_BITS {}\n\
             #define MOE_KV_INT8 {}\n\
             #define MOE_KV_Q4 {}\n\
             #define MOE_FFN_ACT {}\n\
             #if MOE_QUANT_BITS == 8\n\
             #define MOE_GROUP_BYTES 68ul\n\
             #define MOE_W_STRIDE 64ul\n\
             #else\n\
             #define MOE_GROUP_BYTES 36ul\n\
             #define MOE_W_STRIDE 32ul\n\
             #endif\n\
             #define SB_TYPE {}\n\
             #define SB2_TYPE {}\n\
             constant float MOE_ROPE_INV_FREQ[{}] = {{{}\n}};\n",
            self.hidden_size,
            h_groups,
            self.moe_intermediate_size,
            self.moe_intermediate_size / 64,
            shared_inter,
            shared_inter / 64,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.q_dim(),
            q_groups,
            self.kv_dim(),
            self.num_attention_heads / self.num_key_value_heads,
            self.num_experts,
            self.top_k,
            if self.norm_topk_prob { 1 } else { 0 },
            if has_shared_expert { 1 } else { 0 },
            if has_shared_expert && has_shared_gate { 1 } else { 0 },
            rotary_dim,
            rope_half,
            if has_qk_norm { 1 } else { 0 },
            if qk_norm_full { 1 } else { 0 },
            if has_qkv_bias { 1 } else { 0 },
            use_tg_x,
            use_tg_q,
            tg_xh_len,
            tg_gsum_len,
            self.quant_bits,
            if self.kv_int8 && !self.kv_q4 { 1 } else { 0 },
            if self.kv_q4 { 1 } else { 0 },
            self.shader_spec.activation.macro_id(),
            sb_type,
            sb2_type,
            rope_half,
            rope_vals,
        )
    }

    pub fn summary_line(&self) -> String {
        let kv_tag = if self.kv_q4 {
            ", KV-q4"
        } else if self.kv_int8 {
            ", KV-int8"
        } else {
            ""
        };
        format!(
            "{} (moe{}) | {}L | H={} | I={} | E={} (top-{}{}) | GQA {}/{} (hd={}) | V={} | rope_theta={:.0}",
            self.model_type,
            kv_tag,
            self.num_layers,
            self.hidden_size,
            self.moe_intermediate_size,
            self.num_experts,
            self.top_k,
            if self.shared_expert_intermediate_size > 0 { "+shared" } else { "" },
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.vocab_size,
            self.rope_theta,
        )
    }
}

/// Runtime model architecture configuration parsed from `config.json`.
/// Supports Qwen3.5 MoE, Qwen3.6 MoE, and Qwen3-Next MoE checkpoints (`qwen3_5_moe`, `qwen3_next`).
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub layer_is_linear: Vec<bool>,
    pub num_linear_layers: usize,
    pub num_full_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub num_slots: usize, // top_k + 1 (routed + shared)
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
    pub quant_bits: usize,
    pub quant_group_size: usize,
    pub non_expert_bits: usize,
    pub expert_bits: usize,
    pub kv_int8: bool,
    pub kv_q4: bool,
}

fn read_usize(obj: &Value, key: &str, default: Option<usize>) -> Result<usize, String> {
    if let Some(v) = obj.get(key).and_then(|v| v.as_u64()) {
        Ok(v as usize)
    } else if let Some(d) = default {
        Ok(d)
    } else {
        Err(format!("config.json missing required integer field `{key}`"))
    }
}

fn read_f64(obj: &Value, key: &str, default: f64) -> f64 {
    obj.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

fn parse_eos_ids(model_dir: &Path, root: &Value, tc: &Value) -> Vec<u32> {
    let mut ids = Vec::new();
    let gen_cfg: Option<Value> = std::fs::read_to_string(model_dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let mut sources: Vec<&Value> = vec![root, tc];
    if let Some(ref gc) = gen_cfg {
        sources.push(gc);
    }
    for src in sources {
        if let Some(val) = src.get("eos_token_id") {
            if let Some(n) = val.as_u64() {
                let id = n as u32;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            } else if let Some(arr) = val.as_array() {
                for item in arr {
                    if let Some(n) = item.as_u64() {
                        let id = n as u32;
                        if !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
    }
    if ids.is_empty() {
        ids.push(248_046);
        ids.push(248_044);
    }
    ids
}

impl ModelConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        Self::from_dir_with_spec(model_dir, None)
    }

    pub fn from_dir_with_spec(
        model_dir: &Path,
        spec: Option<&crate::model_spec::ResolvedLlmSpec>,
    ) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;

        // Qwen3.5/3.6 multimodal checkpoints nest language fields under `text_config`;
        // Qwen3-Next text-only checkpoints place them at the top level.
        let tc = spec
            .and_then(|s| s.dims.config_section.as_deref())
            .and_then(|sec| root.get(sec))
            .or_else(|| root.get("text_config"))
            .unwrap_or(&root);
        let dims = spec.map(|s| &s.dims);
        let empty_aliases = std::collections::HashMap::new();
        let aliases = spec.map(|s| &s.dims.field_aliases).unwrap_or(&empty_aliases);

        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("qwen3_5_moe")
            .to_string();

        let vocab_size = crate::model_spec::resolve_dim_usize(tc, "vocab_size", dims.and_then(|d| d.vocab_size), aliases, None)?;
        let hidden_size = crate::model_spec::resolve_dim_usize(tc, "hidden_size", dims.and_then(|d| d.hidden_size), aliases, None)?;
        let num_layers = crate::model_spec::resolve_dim_usize(tc, "num_hidden_layers", dims.and_then(|d| d.num_layers), aliases, None)?;
        let num_experts = crate::model_spec::resolve_dim_usize(tc, "num_experts", dims.and_then(|d| d.num_experts), aliases, Some(256))?;
        let top_k = crate::model_spec::resolve_dim_usize(tc, "num_experts_per_tok", dims.and_then(|d| d.top_k), aliases, Some(8))?;
        let moe_intermediate_size = crate::model_spec::resolve_dim_usize(tc, "moe_intermediate_size", dims.and_then(|d| d.moe_intermediate_size), aliases, Some(512))?;
        let shared_expert_intermediate_size = crate::model_spec::resolve_dim_usize(
            tc,
            "shared_expert_intermediate_size",
            dims.and_then(|d| d.shared_expert_intermediate_size),
            aliases,
            Some(moe_intermediate_size),
        )?;

        let num_attention_heads = crate::model_spec::resolve_dim_usize(tc, "num_attention_heads", dims.and_then(|d| d.num_attention_heads), aliases, Some(16))?;
        let num_key_value_heads = crate::model_spec::resolve_dim_usize(tc, "num_key_value_heads", dims.and_then(|d| d.num_key_value_heads), aliases, Some(2))?;
        let head_dim = crate::model_spec::resolve_dim_usize(tc, "head_dim", dims.and_then(|d| d.head_dim), aliases, Some(256))?;

        let linear_num_key_heads = read_usize(tc, "linear_num_key_heads", Some(16))?;
        let linear_num_value_heads = read_usize(tc, "linear_num_value_heads", Some(32))?;
        let linear_key_head_dim = read_usize(tc, "linear_key_head_dim", Some(128))?;
        let linear_value_head_dim = read_usize(tc, "linear_value_head_dim", Some(128))?;
        let linear_conv_kernel_dim = read_usize(tc, "linear_conv_kernel_dim", Some(4))?;

        let full_attn_interval = read_usize(tc, "full_attention_interval", Some(4))?.max(1);
        let layer_is_linear = crate::model_spec::compile_linear_full_layer_flags(
            spec.map(|s| &s.layers),
            num_layers,
            tc.get("layer_types").and_then(|v| v.as_array()).map(|v| v.as_slice()),
            full_attn_interval,
        )?;
        let num_linear_layers = layer_is_linear.iter().filter(|&&x| x).count();
        let num_full_layers = num_layers - num_linear_layers;

        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta").and_then(|v| v.as_f64()))
            .or_else(|| tc.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(10_000_000.0);
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor").and_then(|v| v.as_f64()))
            .unwrap_or_else(|| read_f64(tc, "partial_rotary_factor", 0.25));
        let rms_norm_eps = read_f64(tc, "rms_norm_eps", 1e-6) as f32;
        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let eos_token_ids = parse_eos_ids(model_dir, &root, tc);

        let quant_obj = root.get("quantization").or_else(|| root.get("quantization_config"));
        let quant_bits = quant_obj
            .and_then(|q| q.get("bits").and_then(|v| v.as_u64()))
            .unwrap_or(4) as usize;
        let quant_group_size = quant_obj
            .and_then(|q| q.get("group_size").and_then(|v| v.as_u64()))
            .unwrap_or(64) as usize;
        let map_bits = |b: usize| if b == 4 { 4 } else { 8 };
        let non_expert_bits = map_bits(
            quant_obj
                .and_then(|q| {
                    q.get("model.layers.0.linear_attn.in_proj_qkv")
                        .or_else(|| q.get("model.layers.0.self_attn.q_proj"))
                        .or_else(|| q.get("model.embed_tokens"))
                })
                .and_then(|v| v.get("bits"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(quant_bits),
        );
        let expert_bits = map_bits(
            quant_obj
                .and_then(|q| q.get("model.layers.0.mlp.switch_mlp.gate_proj"))
                .and_then(|v| v.get("bits"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(quant_bits),
        );

        let cfg = Self {
            model_type,
            vocab_size,
            hidden_size,
            num_layers,
            layer_is_linear,
            num_linear_layers,
            num_full_layers,
            num_experts,
            top_k,
            num_slots: top_k + 1,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            rope_theta,
            partial_rotary_factor,
            rms_norm_eps,
            tie_word_embeddings,
            eos_token_ids,
            quant_bits,
            quant_group_size,
            non_expert_bits,
            expert_bits,
            kv_int8: false,
            kv_q4: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.quant_bits, 4 | 6 | 8) || self.quant_group_size != 64 {
            return Err(format!(
                "Unsupported quantization: {}-bit group_size={} (sinter requires 4/6/8-bit MLX affine quantization with group_size=64)",
                self.quant_bits, self.quant_group_size
            ));
        }
        if self.hidden_size != 2048
            || self.moe_intermediate_size != 512
            || self.shared_expert_intermediate_size != 512
            || self.head_dim != 256
            || self.num_attention_heads != 16
            || self.num_key_value_heads != 2
            || self.linear_num_key_heads != 16
            || self.linear_num_value_heads != 32
            || self.linear_key_head_dim != 128
            || self.linear_value_head_dim != 128
            || self.linear_conv_kernel_dim != 4
        {
            return Err(format!(
                "Unsupported model geometry for `{}`: H={}, I={}, nh={}/{}, hd={}, dn={}/{}. \
                 Currently supported: Qwen3.5/3.6/Next MoE models with H=2048, I=512, 16/2 GQA (hd=256), 16/32 DeltaNet (dk=128) \
                 (any layer count, vocab size, 256/512 experts, top-8/top-10 routing).",
                self.model_type,
                self.hidden_size,
                self.moe_intermediate_size,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.linear_num_key_heads,
                self.linear_num_value_heads,
            ));
        }
        if self.num_experts == 0 || self.num_experts % 32 != 0 || self.num_experts > 512 {
            return Err(format!(
                "Unsupported num_experts={} (expected multiple of 32 up to 512, e.g. 256 or 512)",
                self.num_experts
            ));
        }
        if self.top_k == 0 || self.top_k > 14 {
            return Err(format!(
                "Unsupported num_experts_per_tok={} (expected 1..=14, e.g. 8 or 10)",
                self.top_k
            ));
        }
        Ok(())
    }

    #[allow(dead_code)]
    #[allow(dead_code)]
    pub fn is_eos(&self, tok: u32) -> bool {
        self.eos_token_ids.contains(&tok)
    }

    /// Generate compile-time Metal 4 `#define` macros + exact `ROPE_INV_FREQ` constants for this model.
    pub fn shader_header(&self, moe_3bit: bool) -> String {
        let rotary_dim = ((self.head_dim as f64) * self.partial_rotary_factor).round() as usize;
        let rope_half = (rotary_dim / 2).max(1);
        let mut rope_vals = String::new();
        for i in 0..rope_half {
            let inv = 1.0f64 / self.rope_theta.powf((2 * i) as f64 / (rotary_dim as f64));
            if i > 0 {
                rope_vals.push_str(", ");
            }
            if i % 4 == 0 {
                rope_vals.push('\n');
                rope_vals.push_str("    ");
            }
            rope_vals.push_str(&format!("{inv:.16}f"));
        }

        let max_u_b4 = 4 * self.top_k + 1;
        let max_u_b6 = 6 * self.top_k + 1;
        let shared_slots_packed: u32 = (self.top_k as u32) * 0x111111u32;
        let b1_sbuf_floats = 2304usize.max(self.num_slots * 256);

        format!(
            "#define USE_MOE_Q3 {}\n\
             #define Q36_NE_BITS {}u\n\
             #define Q36_EXP_BITS {}u\n\
             #define Q36_KV_INT8 {}\n\
             #define Q36_KV_Q4 {}\n\
             #define NUM_EXPERTS {}u\n\
             #define ROUTER_ROWS {}u\n\
             #define TOP_K {}u\n\
             #define NUM_SLOTS {}u\n\
             #define EXP_REGS_PER_LANE {}u\n\
             #define MAX_U_B4 {}u\n\
             #define MAX_U_B6 {}u\n\
             #define SHARED_SLOTS_PACKED 0x{:06x}u\n\
             #define B1_SBUF_FLOATS {}u\n\
             #define SINTER_CUSTOM_ROPE 1\n\
             constant float ROPE_INV_FREQ[{}] = {{{}\n}};\n",
            if moe_3bit && self.expert_bits == 4 { 1 } else { 0 },
            self.non_expert_bits,
            self.expert_bits,
            if self.kv_int8 && !self.kv_q4 { 1 } else { 0 },
            if self.kv_q4 { 1 } else { 0 },
            self.num_experts,
            self.num_experts + 1,
            self.top_k,
            self.num_slots,
            self.num_experts / 32,
            max_u_b4,
            max_u_b6,
            shared_slots_packed,
            b1_sbuf_floats,
            rope_half,
            rope_vals,
        )
    }

    pub fn summary_line(&self) -> String {
        format!(
            "{} | {}L ({} DN + {} FA) | H={} | E={} (top-{}+1) | V={} | rope_theta={:.0}",
            self.model_type,
            self.num_layers,
            self.num_linear_layers,
            self.num_full_layers,
            self.hidden_size,
            self.num_experts,
            self.top_k,
            self.vocab_size,
            self.rope_theta,
        )
    }
}

/// Runtime model configuration for Qwen 4 hybrid Hyper-Connection + PLE + QSA Sparse MoE models.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub layer_is_linear: Vec<bool>,
    pub num_linear_layers: usize,
    pub num_full_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub rms_norm_eps: f32,
    pub eos_token_ids: Vec<u32>,
    pub ple_eos_token_id: u32,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_intermediate_size: usize,
    #[allow(dead_code)]
    pub shared_expert_intermediate_size: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub output_gate_sigmoid: bool,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    #[allow(dead_code)]
    pub indexer_n_heads: usize,
    #[allow(dead_code)]
    pub indexer_kv_heads: usize,
    #[allow(dead_code)]
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub ple_embed_dim: usize,
    /// 0-indexed layer indices that have a PLE layer (config `ple_layer_ids` is 1-indexed).
    pub ple_layer_indices: Vec<usize>,
    #[allow(dead_code)]
    pub ple_conv_kernel_size: usize,
    pub ple_seed: u64,
    pub quant_bits: usize,
    pub quant_group_size: usize,
    pub non_expert_bits: usize,
    pub expert_gu_bits: usize,
    pub expert_down_bits: usize,
    pub kv_int8: bool,
    pub kv_q4: bool,
}

impl Qwen4Config {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        Self::from_dir_with_spec(model_dir, None)
    }

    pub fn from_dir_with_spec(
        model_dir: &Path,
        spec: Option<&crate::model_spec::ResolvedLlmSpec>,
    ) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        let tc = spec
            .and_then(|s| s.dims.config_section.as_deref())
            .and_then(|sec| root.get(sec))
            .or_else(|| root.get("text_config"))
            .unwrap_or(&root);
        let dims = spec.map(|s| &s.dims);
        let empty_aliases = std::collections::HashMap::new();
        let aliases = spec.map(|s| &s.dims.field_aliases).unwrap_or(&empty_aliases);

        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("qwen4_moe")
            .to_string();

        let vocab_size = crate::model_spec::resolve_dim_usize(tc, "vocab_size", dims.and_then(|d| d.vocab_size), aliases, Some(248_320))?;
        let hidden_size = crate::model_spec::resolve_dim_usize(tc, "hidden_size", dims.and_then(|d| d.hidden_size), aliases, Some(2048))?;
        let num_layers = crate::model_spec::resolve_dim_usize(tc, "num_hidden_layers", dims.and_then(|d| d.num_layers), aliases, Some(40))?;
        let full_attn_interval = read_usize(tc, "full_attention_interval", Some(4))?;

        let layer_is_linear = crate::model_spec::compile_linear_full_layer_flags(
            spec.map(|s| &s.layers),
            num_layers,
            tc.get("layer_types").and_then(|v| v.as_array()).map(|v| v.as_slice()),
            full_attn_interval,
        )?;
        let num_linear_layers = layer_is_linear.iter().filter(|&&b| b).count();
        let num_full_layers = layer_is_linear.len().saturating_sub(num_linear_layers);

        let num_attention_heads = read_usize(tc, "num_attention_heads", Some(16))?;
        let num_key_value_heads = read_usize(tc, "num_key_value_heads", Some(2))?;
        let head_dim = read_usize(tc, "head_dim", Some(256))?;

        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta").and_then(|v| v.as_f64()))
            .or_else(|| tc.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(10_000_000.0);
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor").and_then(|v| v.as_f64()))
            .unwrap_or_else(|| read_f64(tc, "partial_rotary_factor", 0.25));
        let rms_norm_eps = read_f64(tc, "rms_norm_eps", 1e-6) as f32;

        let eos_token_ids = parse_eos_ids(model_dir, &root, tc);
        // PLE n-gram hashing specifically uses `text_config.eos_token_id` (248044 on Qwen4-35B-A3B).
        let ple_eos_token_id = tc
            .get("eos_token_id")
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64()))
            })
            .map(|x| x as u32)
            .unwrap_or_else(|| *eos_token_ids.last().unwrap_or(&248_044));

        let num_experts = read_usize(tc, "num_experts", Some(256))?;
        let top_k = read_usize(tc, "num_experts_per_tok", Some(8))?;
        let moe_intermediate_size = read_usize(tc, "moe_intermediate_size", Some(512))?;
        let shared_expert_intermediate_size = read_usize(tc, "shared_expert_intermediate_size", Some(512))?;

        let linear_num_key_heads = read_usize(tc, "linear_num_key_heads", Some(16))?;
        let linear_num_value_heads = read_usize(tc, "linear_num_value_heads", Some(32))?;
        let linear_key_head_dim = read_usize(tc, "linear_key_head_dim", Some(128))?;
        let linear_value_head_dim = read_usize(tc, "linear_value_head_dim", Some(128))?;
        let linear_conv_kernel_dim = read_usize(tc, "linear_conv_kernel_dim", Some(4))?;
        let output_gate_sigmoid = tc
            .get("output_gate_type")
            .and_then(|v| v.as_str())
            .map(|s| s == "sigmoid")
            .unwrap_or(false);

        let hc_count = read_usize(tc, "hc_count", Some(4))?;
        let hc_lowrank = read_usize(tc, "hc_lowrank", Some(256))?;

        let indexer_n_heads = read_usize(tc, "indexer_n_heads", Some(4))?;
        let indexer_kv_heads = read_usize(tc, "indexer_kv_heads", Some(1))?;
        let indexer_head_dim = read_usize(tc, "indexer_head_dim", Some(128))?;
        let indexer_budget = read_usize(tc, "indexer_budget", Some(2048))?;
        let indexer_compress_ratio = read_usize(tc, "indexer_compress_ratio", Some(4))?;

        let ngram_size = read_usize(tc, "ngram_size", Some(3))?;
        let heads_per_ngram = read_usize(tc, "heads_per_ngram", Some(8))?;
        let ngram_vocab_size_base = read_usize(tc, "ngram_vocab_size_base", Some(10_000_000))?;
        let ple_embed_dim = read_usize(tc, "ple_embed_dim", Some(hidden_size))?;
        let ple_layer_indices: Vec<usize> = tc
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64())
                    .filter(|&id| id >= 1)
                    .map(|id| (id - 1) as usize)
                    .collect()
            })
            .unwrap_or_else(|| vec![1]);
        let ple_conv_kernel_size = read_usize(tc, "ple_conv_kernel_size", Some(4))?;
        let ple_seed = tc.get("seed").and_then(|v| v.as_u64()).unwrap_or(1234);

        let quant_obj = root.get("quantization").or_else(|| root.get("quantization_config"));
        let quant_bits = quant_obj
            .and_then(|q| q.get("bits").and_then(|v| v.as_u64()))
            .unwrap_or(4) as usize;
        let quant_group_size = quant_obj
            .and_then(|q| q.get("group_size").and_then(|v| v.as_u64()))
            .unwrap_or(64) as usize;
        let q_key_bits = |suffixes: &[&str]| -> usize {
            let mut best = 0usize;
            if let Some(qmap) = quant_obj.and_then(|q| q.as_object()) {
                for (k, v) in qmap {
                    if suffixes.iter().any(|s| k == *s || k.ends_with(&format!(".{s}"))) {
                        if let Some(b) = v.get("bits").and_then(|x| x.as_u64()) {
                            best = best.max(b as usize);
                        }
                    }
                }
            }
            if best > 0 { best } else { quant_bits }
        };
        let ne_raw = q_key_bits(&[
            "layers.0.linear_attn.in_proj_qkv",
            "layers.0.self_attn.q_proj",
            "layers.0.mlp.shared_expert.gate_proj",
            "layers.0.mlp.shared_expert.down_proj",
            "embed_tokens",
            "lm_head",
        ]);
        let egu_raw = q_key_bits(&[
            "layers.0.mlp.switch_mlp.gate_proj",
            "layers.0.mlp.switch_mlp.up_proj",
        ]);
        let edn_raw = q_key_bits(&["layers.0.mlp.switch_mlp.down_proj"]);
        let non_expert_bits = if ne_raw == 4 { 4 } else { 8 };
        let expert_gu_bits = if egu_raw == 4 { 4 } else { 8 };
        let expert_down_bits = match edn_raw {
            4 => 4,
            5 => 5,
            _ => 8,
        };

        let cfg = Self {
            model_type,
            vocab_size,
            hidden_size,
            num_layers,
            layer_is_linear,
            num_linear_layers,
            num_full_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rope_theta,
            partial_rotary_factor,
            rms_norm_eps,
            eos_token_ids,
            ple_eos_token_id,
            num_experts,
            top_k,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            output_gate_sigmoid,
            hc_count,
            hc_lowrank,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            ple_embed_dim,
            ple_layer_indices,
            ple_conv_kernel_size,
            ple_seed,
            quant_bits,
            quant_group_size,
            non_expert_bits,
            expert_gu_bits,
            expert_down_bits,
            kv_int8: false,
            kv_q4: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn hc_dim(&self) -> usize {
        self.hidden_size * self.hc_count
    }

    pub fn hc_down_out_rows(&self) -> usize {
        self.hc_lowrank + self.hc_count
    }

    pub fn fa_q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn fa_qraw_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim * 2
    }

    pub fn dn_v_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn dn_qkv_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim * 2 + self.dn_v_dim()
    }

    pub fn attn_dim(&self) -> usize {
        self.fa_q_dim().max(self.dn_v_dim())
    }

    pub fn num_slots(&self) -> usize {
        self.top_k + 1
    }

    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.quant_bits, 4 | 5 | 6 | 8) || !matches!(self.quant_group_size, 32 | 64 | 128) {
            return Err(format!(
                "Unsupported Qwen4 quantization: {}-bit group_size={} (expected 4/5/6/8-bit group_size=32/64/128)",
                self.quant_bits, self.quant_group_size
            ));
        }
        if self.hidden_size == 0 || self.hidden_size % 256 != 0 {
            return Err(format!(
                "Unsupported Qwen4 hidden_size={} (must be a positive multiple of 256)",
                self.hidden_size
            ));
        }
        if self.hc_count != 4 || self.hc_lowrank == 0 || self.hc_lowrank % 64 != 0 || self.hc_lowrank > 512 {
            return Err(format!(
                "Unsupported Qwen4 HC dims: hc_count={} hc_lowrank={} (expected hc_count=4, hc_lowrank multiple of 64 <= 512)",
                self.hc_count, self.hc_lowrank
            ));
        }
        if self.num_experts == 0
            || self.num_experts % 256 != 0
            || self.num_experts > 512
            || self.top_k == 0
            || self.top_k > 15
            || self.top_k > self.num_experts
            || self.moe_intermediate_size == 0
            || self.moe_intermediate_size % 64 != 0
            || self.shared_expert_intermediate_size != self.moe_intermediate_size
        {
            return Err(format!(
                "Unsupported Qwen4 MoE: E={} top_k={} I={} shared_I={} (expected E in {{256,512}}, top_k in 1..=15, I==shared_I multiple of 64)",
                self.num_experts, self.top_k, self.moe_intermediate_size, self.shared_expert_intermediate_size
            ));
        }
        if self.num_attention_heads == 0
            || self.num_attention_heads % 2 != 0
            || self.num_key_value_heads != 2
            || self.head_dim != 256
        {
            return Err(format!(
                "Unsupported Qwen4 attention: {}/{} hd={} (expected even NH, NKV=2, hd=256)",
                self.num_attention_heads, self.num_key_value_heads, self.head_dim
            ));
        }
        if self.linear_num_key_heads != 16
            || self.linear_num_value_heads == 0
            || self.linear_num_value_heads % 16 != 0
            || self.linear_key_head_dim != 128
            || self.linear_value_head_dim != 128
            || self.linear_conv_kernel_dim != 4
        {
            return Err(format!(
                "Unsupported Qwen4 DeltaNet geometry: {}/{} d={}/{} k={} (expected 16/(16*k) d=128 k=4)",
                self.linear_num_key_heads,
                self.linear_num_value_heads,
                self.linear_key_head_dim,
                self.linear_value_head_dim,
                self.linear_conv_kernel_dim
            ));
        }
        if self.ple_embed_dim != self.hidden_size {
            return Err(format!(
                "Unsupported Qwen4 ple_embed_dim={} != hidden_size={}",
                self.ple_embed_dim, self.hidden_size
            ));
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn is_eos(&self, tok: u32) -> bool {
        self.eos_token_ids.contains(&tok)
    }

    pub fn shader_header(&self) -> String {
        let rotary_dim = ((self.head_dim as f64) * self.partial_rotary_factor).round() as usize;
        let rope_half = (rotary_dim / 2).max(1);
        let mut rope_vals = String::new();
        for i in 0..rope_half {
            let inv = 1.0f64 / self.rope_theta.powf((2 * i) as f64 / (rotary_dim as f64));
            if i > 0 {
                rope_vals.push_str(", ");
            }
            if i % 4 == 0 {
                rope_vals.push('\n');
                rope_vals.push_str("    ");
            }
            rope_vals.push_str(&format!("{inv:.16}f"));
        }
        let h = self.hidden_size;
        let h_g = h / 64;
        let hc_dim = self.hc_dim();
        let hc_g = hc_dim / 64;
        let hc_lr = self.hc_lowrank;
        let hc_lr_g = hc_lr / 64;
        let hc_down_out = self.hc_down_out_rows();
        let fa_nh = self.num_attention_heads;
        let fa_gqa = fa_nh / self.num_key_value_heads;
        let fa_q_dim = self.fa_q_dim();
        let fa_qraw_dim = self.fa_qraw_dim();
        let dn_nv = self.linear_num_value_heads;
        let dn_k_ratio = dn_nv / self.linear_num_key_heads;
        let dn_vdim = self.dn_v_dim();
        let dn_qkv_dim = self.dn_qkv_dim();
        let attn_dim = self.attn_dim();
        let attn_g = attn_dim / 64;
        let num_experts = self.num_experts;
        let top_k = self.top_k;
        let num_slots = self.num_slots();
        let moe_i = self.moe_intermediate_size;
        let moe_ig = moe_i / 64;
        let sbuf_floats = 2304usize
            .max((num_slots * moe_i).div_ceil(2))
            .max(attn_dim / 2)
            .max(dn_vdim / 2 + dn_nv)
            .max(h + 16 * top_k);
        let gsum_len = 64usize.max(h_g).max(attn_g);
        format!(
            "#define Q4_H {}u\n\
             #define Q4_H_G {}u\n\
             #define Q4_H_SB {}u\n\
             #define Q4_H_V4 {}u\n\
             #define Q4_H_T8 {}u\n\
             #define Q4_H_T16 {}u\n\
             #define Q4_HC_DIM {}u\n\
             #define Q4_HC_G {}u\n\
             #define Q4_HC_SB {}u\n\
             #define Q4_HC_V4 {}u\n\
             #define Q4_HC_LR {}u\n\
             #define Q4_HC_LR_G {}u\n\
             #define Q4_HC_LR_SB {}u\n\
             #define Q4_HC_DOWN_OUT {}u\n\
             #define Q4_HC_DOWN_STRIDE4 {}u\n\
             #define Q4_FA_NH {}u\n\
             #define Q4_FA_GQA {}u\n\
             #define Q4_FA_Q_DIM {}u\n\
             #define Q4_FA_QRAW_DIM {}u\n\
             #define Q4_FA_PREP_N {}u\n\
             #define Q4_FA_OUT_G {}u\n\
             #define Q4_FA_OUT_SB {}u\n\
             #define Q4_DN_NV {}u\n\
             #define Q4_DN_K_RATIO {}u\n\
             #define Q4_DN_VDIM {}u\n\
             #define Q4_DN_QKV_DIM {}u\n\
             #define Q4_DN_AB_DIM {}u\n\
             #define Q4_DN_OUT_G {}u\n\
             #define Q4_DN_OUT_SB {}u\n\
             #define Q4_ATTN_DIM {}u\n\
             #define Q4_ATTN_G {}u\n\
             #define Q4_NUM_EXPERTS {}u\n\
             #define Q4_ROUTER_ROWS {}u\n\
             #define Q4_ROUTER_T8 {}u\n\
             #define Q4_TOP_K {}u\n\
             #define Q4_NUM_SLOTS {}u\n\
             #define Q4_SH_SLOT_PACK 0x{:08X}u\n\
             #define Q4_MOE_I {}u\n\
             #define Q4_MOE_IG {}u\n\
             #define Q4_MOE_ISB {}u\n\
             #define Q4_MOE_IH {}u\n\
             #define Q4_MOE_IT8 {}u\n\
             #define Q4_MAX_U {}u\n\
             #define Q4_SBUF_FLOATS {}u\n\
             #define Q4_GSUM_LEN {}u\n\
             #define Q4_OUTPUT_GATE_SIGMOID {}\n\
             #define Q4_ROTARY_DIM {}u\n\
             #define Q4_ROPE_HALF {}u\n\
             #define Q4_IDX_BUDGET {}u\n\
             #define Q4_IDX_COMPRESS {}u\n\
             #define Q4_IDX_TOPK {}u\n\
             #define Q4_NE_BITS {}u\n\
             #define Q4_EGU_BITS {}u\n\
             #define Q4_EDN_BITS {}u\n\
             #define Q4_KV_INT8 {}\n\
             #define Q4_KV_Q4 {}\n\
             constant float Q4_ROPE_INV_FREQ[{}] = {{{}\n}};\n",
            h,
            h_g,
            h_g * 4,
            h / 4,
            h / 8,
            h / 16,
            hc_dim,
            hc_g,
            hc_g * 4,
            hc_dim / 4,
            hc_lr,
            hc_lr_g,
            hc_lr_g * 4,
            hc_down_out,
            hc_down_out * 4,
            fa_nh,
            fa_gqa,
            fa_q_dim,
            fa_qraw_dim,
            fa_nh + 2,
            fa_q_dim / 64,
            (fa_q_dim / 64) * 4,
            dn_nv,
            dn_k_ratio,
            dn_vdim,
            dn_qkv_dim,
            dn_nv * 2,
            dn_vdim / 64,
            (dn_vdim / 64) * 4,
            attn_dim,
            attn_g,
            num_experts,
            num_experts + 1,
            (num_experts + 1).div_ceil(8),
            top_k,
            num_slots,
            (top_k as u32) * 0x1111_1111u32,
            moe_i,
            moe_ig,
            moe_ig * 4,
            moe_i / 32,
            moe_i / 8,
            8 * top_k + 2,
            sbuf_floats,
            gsum_len,
            if self.output_gate_sigmoid { 1 } else { 0 },
            rotary_dim,
            rope_half,
            self.indexer_budget,
            self.indexer_compress_ratio,
            self.indexer_budget / self.indexer_compress_ratio,
            self.non_expert_bits,
            self.expert_gu_bits,
            self.expert_down_bits,
            if self.kv_int8 && !self.kv_q4 { 1 } else { 0 },
            if self.kv_q4 { 1 } else { 0 },
            rope_half,
            rope_vals,
        )
    }

    pub fn summary_line(&self) -> String {
        let q_tag = if self.non_expert_bits == self.expert_gu_bits && self.expert_gu_bits == self.expert_down_bits {
            format!("{}b", self.non_expert_bits)
        } else {
            format!("{}b/{}b/{}b mixed", self.non_expert_bits, self.expert_gu_bits, self.expert_down_bits)
        };
        let kv_tag = if self.kv_q4 {
            ", KV-q4"
        } else if self.kv_int8 {
            ", KV-int8"
        } else {
            ""
        };
        format!(
            "{} (Qwen4 HC+PLE+QSA, {}{}) | {}L ({} DN + {} FA) | H={} (HCx{}) | E={} (top-{}+1) | PLE={:?} | V={}",
            self.model_type,
            q_tag,
            kv_tag,
            self.num_layers,
            self.num_linear_layers,
            self.num_full_layers,
            self.hidden_size,
            self.hc_count,
            self.num_experts,
            self.top_k,
            self.ple_layer_indices,
            self.vocab_size,
        )
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    fn write_temp_config(name: &str, json: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("sinter_cfg_test_{}_{}", std::process::id(), name));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("config.json"), json).unwrap();
        dir
    }

    #[test]
    fn parses_qwen36_and_qwen3_next_and_compiles_metal4_shaders() {
        let q36_dir = write_temp_config(
            "q36",
            r#"{
              "model_type": "qwen3_5_moe",
              "eos_token_id": [248046, 248044],
              "quantization": { "bits": 4, "group_size": 64 },
              "text_config": {
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "full_attention_interval": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25 },
                "rms_norm_eps": 1e-6
              }
            }"#,
        );
        let qnext_dir = write_temp_config(
            "qnext",
            r#"{
              "model_type": "qwen3_next",
              "eos_token_id": [151645, 151643],
              "quantization": { "bits": 4, "group_size": 64 },
              "vocab_size": 151936,
              "hidden_size": 2048,
              "num_hidden_layers": 48,
              "full_attention_interval": 4,
              "num_experts": 512,
              "num_experts_per_tok": 10,
              "moe_intermediate_size": 512,
              "shared_expert_intermediate_size": 512,
              "num_attention_heads": 16,
              "num_key_value_heads": 2,
              "head_dim": 256,
              "linear_num_key_heads": 16,
              "linear_num_value_heads": 32,
              "linear_key_head_dim": 128,
              "linear_value_head_dim": 128,
              "linear_conv_kernel_dim": 4,
              "rope_theta": 5000000,
              "partial_rotary_factor": 0.25,
              "rms_norm_eps": 1e-6
            }"#,
        );

        let c36 = ModelConfig::from_dir(&q36_dir).expect("parse qwen3_5_moe");
        assert_eq!(c36.num_layers, 40);
        assert_eq!(c36.num_linear_layers, 30);
        assert_eq!(c36.num_full_layers, 10);
        assert_eq!(c36.num_experts, 256);
        assert_eq!(c36.top_k, 8);
        assert_eq!(c36.num_slots, 9);
        assert!(c36.is_eos(248_046));
        assert!(c36.is_eos(248_044));

        let cnext = ModelConfig::from_dir(&qnext_dir).expect("parse qwen3_next");
        assert_eq!(cnext.num_layers, 48);
        assert_eq!(cnext.num_linear_layers, 36);
        assert_eq!(cnext.num_full_layers, 12);
        assert_eq!(cnext.num_experts, 512);
        assert_eq!(cnext.top_k, 10);
        assert_eq!(cnext.num_slots, 11);
        assert_eq!(cnext.vocab_size, 151_936);
        assert!(cnext.is_eos(151_645));
        assert!(cnext.is_eos(151_643));

        // Verify all 3 Metal 4 shaders compile cleanly for BOTH 256E/top-8 AND 512E/top-10 configs!
        let ctx = crate::metal4::Metal4Context::new().expect("Metal4Context");
        let shaders = [
            include_str!("../shaders/qwen36.metal"),
            include_str!("../shaders/qwen36_prefill.metal"),
            include_str!("../shaders/qwen36_spec.metal"),
        ];
        for cfg in [&c36, &cnext] {
            let hdr = cfg.shader_header(false);
            for (i, src) in shaders.iter().enumerate() {
                let full = format!("{hdr}{src}");
                ctx.compile_library(&full)
                    .unwrap_or_else(|e| panic!("Metal shader #{i} failed for {}: {e}", cfg.model_type));
            }
        }

        let _ = std::fs::remove_dir_all(&q36_dir);
        let _ = std::fs::remove_dir_all(&qnext_dir);
    }

    #[test]
    fn parses_dense_qwen3_and_llama3_and_compiles_metal4_shader() {
        let q3_dir = write_temp_config(
            "dense_qwen3",
            r#"{
              "model_type": "qwen3",
              "eos_token_id": 151645,
              "quantization": { "bits": 4, "group_size": 64 },
              "vocab_size": 151936,
              "hidden_size": 1024,
              "intermediate_size": 3072,
              "num_hidden_layers": 28,
              "num_attention_heads": 16,
              "num_key_value_heads": 8,
              "head_dim": 128,
              "rope_theta": 1000000,
              "rms_norm_eps": 1e-6,
              "tie_word_embeddings": true
            }"#,
        );
        let l3_dir = write_temp_config(
            "dense_llama3",
            r#"{
              "model_type": "llama",
              "eos_token_id": [128001, 128008, 128009],
              "quantization": { "bits": 4, "group_size": 64 },
              "vocab_size": 128256,
              "hidden_size": 2048,
              "intermediate_size": 8192,
              "num_hidden_layers": 16,
              "num_attention_heads": 32,
              "num_key_value_heads": 8,
              "head_dim": 64,
              "rope_theta": 500000.0,
              "rope_scaling": {
                "rope_type": "llama3",
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
              },
              "rms_norm_eps": 1e-5,
              "tie_word_embeddings": true
            }"#,
        );

        let cq3 = DenseConfig::from_dir(&q3_dir).expect("parse dense qwen3");
        assert_eq!(cq3.q_dim(), 2048);
        assert_eq!(cq3.kv_dim(), 1024);
        assert!(cq3.is_eos(151_645));

        let cl3 = DenseConfig::from_dir(&l3_dir).expect("parse dense llama3");
        assert!(cl3.llama3_rope.is_some());
        assert!(cl3.is_eos(128_009));

        let ctx = crate::metal4::Metal4Context::new().expect("Metal4Context");
        let dense_src = include_str!("../shaders/dense.metal");
        let hdr_q3 = cq3.shader_header(false, true, false);
        ctx.compile_library(&format!("{hdr_q3}{dense_src}"))
            .expect("compile dense.metal for qwen3 (BF16 + QK-norm)");
        let hdr_l3 = cl3.shader_header(true, false, false);
        ctx.compile_library(&format!("{hdr_l3}{dense_src}"))
            .expect("compile dense.metal for llama3 (F16 + llama3 RoPE)");

        let _ = std::fs::remove_dir_all(&q3_dir);
        let _ = std::fs::remove_dir_all(&l3_dir);
    }

    #[test]
    fn parses_qwen4_moe_and_compiles_metal4_shader() {
        let q4_dir = write_temp_config(
            "qwen4_moe",
            r#"{
              "model_type": "qwen4_moe",
              "eos_token_id": [248046, 248044],
              "quantization": { "bits": 4, "group_size": 64 },
              "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "full_attention_interval": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rms_norm_eps": 1e-6,
                "eos_token_id": 248044,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "hc_count": 4,
                "hc_lowrank": 256,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ngram_vocab_size_base": 10000000,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "ple_conv_kernel_size": 4,
                "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25 }
              }
            }"#,
        );

        let cfg = Qwen4Config::from_dir(&q4_dir).expect("parse qwen4_moe");
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.num_linear_layers, 30);
        assert_eq!(cfg.num_full_layers, 10);
        assert_eq!(cfg.ple_layer_indices, vec![1]);
        assert_eq!(cfg.ple_eos_token_id, 248_044);
        assert!(cfg.output_gate_sigmoid);
        assert!(cfg.is_eos(248_046));
        assert!(cfg.is_eos(248_044));

        let ctx = crate::metal4::Metal4Context::new().expect("Metal4Context");
        let q4_src = include_str!("../shaders/qwen4.metal");
        let full = format!("{}{}", cfg.shader_header(), q4_src);
        ctx.compile_library(&full)
            .expect("compile qwen4.metal for Qwen4-35B-A3B");
        let q4_spec_src = include_str!("../shaders/qwen4_spec.metal");
        let full_spec = format!("{}{}", cfg.shader_header(), q4_spec_src);
        ctx.compile_library(&full_spec)
            .expect("compile qwen4_spec.metal for Qwen4-35B-A3B");

        let _ = std::fs::remove_dir_all(&q4_dir);
    }

    #[test]
    fn qwen38_flash_next_125b_parses_and_compiles_metal4_shaders() {
        let q38_dir = write_temp_config(
            "qwen38_flash_next",
            r#"{
              "model_type": "qwen4_exp",
              "eos_token_id": [248046, 248044],
              "quantization": { "bits": 4, "group_size": 64 },
              "text_config": {
                "model_type": "qwen4_exp_text",
                "vocab_size": 248320,
                "hidden_size": 2560,
                "num_hidden_layers": 48,
                "full_attention_interval": 4,
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rms_norm_eps": 1e-6,
                "eos_token_id": 248044,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "hc_count": 4,
                "hc_lowrank": 320,
                "ple_layer_ids": [2]
              }
            }"#,
        );
        let fam = detect_model_family(&q38_dir).expect("detect_model_family for 125B-A6B");
        assert!(matches!(fam, ModelFamily::Qwen4Moe(_)));
        let mut cfg = Qwen4Config::from_dir(&q38_dir).expect("parse Qwen3.8-Flash-Next 125B-A6B");
        assert_eq!(cfg.hidden_size, 2560);
        assert_eq!(cfg.hc_dim(), 10240);
        assert_eq!(cfg.hc_lowrank, 320);
        assert_eq!(cfg.num_layers, 48);
        assert_eq!(cfg.num_linear_layers, 36);
        assert_eq!(cfg.num_full_layers, 12);
        assert_eq!(cfg.num_experts, 512);
        assert_eq!(cfg.top_k, 10);
        assert_eq!(cfg.num_slots(), 11);
        assert_eq!(cfg.moe_intermediate_size, 640);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.linear_num_value_heads, 48);
        assert_eq!(cfg.ple_layer_indices, vec![1]);

        let ctx = crate::metal4::Metal4Context::new().expect("Metal4Context");
        let q4_src = include_str!("../shaders/qwen4.metal");
        let q4_spec_src = include_str!("../shaders/qwen4_spec.metal");
        ctx.compile_library(&format!("{}{}", cfg.shader_header(), q4_src))
            .expect("compile qwen4.metal for 125B-A6B (FP16 KV)");
        ctx.compile_library(&format!("{}{}", cfg.shader_header(), q4_spec_src))
            .expect("compile qwen4_spec.metal for 125B-A6B (FP16 KV)");
        cfg.kv_q4 = true;
        ctx.compile_library(&format!("{}{}", cfg.shader_header(), q4_src))
            .expect("compile qwen4.metal for 125B-A6B (Q4 KV)");
        ctx.compile_library(&format!("{}{}", cfg.shader_header(), q4_spec_src))
            .expect("compile qwen4_spec.metal for 125B-A6B (Q4 KV)");

        let _ = std::fs::remove_dir_all(&q38_dir);
    }
}

#[cfg(test)]
mod effort_capabilities_tests {
    use super::*;

    #[test]
    fn thinking_capable_model_exposes_honest_budgeted_efforts() {
        let caps = model_effort_capabilities(true);
        assert!(caps.supports_reasoning_effort);
        assert!(caps.supports_thinking_budget);
        assert_eq!(caps.supported_efforts, &["none", "low", "medium", "high"]);
        assert_eq!(caps.default_effort, Some("high"));

        let v = serde_json::to_value(caps).expect("serialize thinking caps");
        assert_eq!(v["supports_reasoning_effort"], json!(true));
        assert_eq!(v["supports_thinking_budget"], json!(true));
        assert_eq!(v["supported_efforts"], json!(["none", "low", "medium", "high"]));
        assert_eq!(v["default_effort"], json!("high"));
    }

    #[test]
    fn non_thinking_model_exposes_empty_efforts_and_null_default() {
        let caps = model_effort_capabilities(false);
        assert!(!caps.supports_reasoning_effort);
        assert!(!caps.supports_thinking_budget);
        assert!(caps.supported_efforts.is_empty());
        assert_eq!(caps.default_effort, None);

        let v = serde_json::to_value(caps).expect("serialize non-thinking caps");
        assert_eq!(v["supports_reasoning_effort"], json!(false));
        assert_eq!(v["supports_thinking_budget"], json!(false));
        assert_eq!(v["supported_efforts"], json!([]));
        assert_eq!(v["default_effort"], Value::Null);
    }

    #[test]
    fn default_effort_tracks_server_thinking_budget_and_binary_backend() {
        assert_eq!(
            model_effort_capabilities_with_budget(true, Some(0)).default_effort,
            Some("none")
        );
        assert_eq!(
            model_effort_capabilities_with_budget(true, Some(512)).default_effort,
            Some("low")
        );
        assert_eq!(
            model_effort_capabilities_with_budget(true, Some(1024)).default_effort,
            Some("low")
        );
        assert_eq!(
            model_effort_capabilities_with_budget(true, Some(2048)).default_effort,
            Some("medium")
        );
        assert_eq!(
            model_effort_capabilities_with_budget(true, Some(4096)).default_effort,
            Some("medium")
        );
        assert_eq!(
            model_effort_capabilities_with_budget(true, Some(8192)).default_effort,
            Some("high")
        );
        assert_eq!(
            model_effort_capabilities_with_budget(true, None).default_effort,
            Some("high")
        );
        // Non-thinking model stays disabled regardless of server --thinking-budget
        let non_think = model_effort_capabilities_with_budget(false, Some(4096));
        assert!(!non_think.supports_reasoning_effort);
        assert!(!non_think.supports_thinking_budget);
        assert!(non_think.supported_efforts.is_empty());
        assert_eq!(non_think.default_effort, None);

        // Binary (CUDA) backend truthfully omits low/medium budget tiers
        let bin_think = model_effort_capabilities_binary(true);
        assert!(bin_think.supports_reasoning_effort);
        assert!(!bin_think.supports_thinking_budget);
        assert_eq!(bin_think.supported_efforts, &["none", "high"]);
        assert_eq!(bin_think.default_effort, Some("high"));

        let bin_no_think = model_effort_capabilities_binary(false);
        assert!(!bin_no_think.supports_reasoning_effort);
        assert!(!bin_no_think.supports_thinking_budget);
        assert!(bin_no_think.supported_efforts.is_empty());
        assert_eq!(bin_no_think.default_effort, None);
    }

    #[test]
    fn spock_witness_model_effort_capabilities() {
        let spec_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_model_effort_capabilities.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        // Witness inv_non_thinking_zero_efforts across budgeted & binary modes
        for budget in [None, Some(0), Some(1024), Some(4096), Some(8192)] {
            let c = model_effort_capabilities_with_budget(false, budget);
            assert!(!c.supports_reasoning_effort);
            assert!(!c.supports_thinking_budget);
            assert_eq!(c.supported_efforts.len(), 0);
            assert_eq!(c.default_effort, None);
        }
        let cb = model_effort_capabilities_binary(false);
        assert!(!cb.supports_reasoning_effort);
        assert!(!cb.supports_thinking_budget);
        assert_eq!(cb.supported_efforts.len(), 0);
        assert_eq!(cb.default_effort, None);

        // Witness inv_default_in_supported & inv_effort_count_matches_backend
        for (budget, expected_default) in [
            (Some(0), "none"),
            (Some(1024), "low"),
            (Some(4096), "medium"),
            (None, "high"),
            (Some(8192), "high"),
        ] {
            let c = model_effort_capabilities_with_budget(true, budget);
            assert!(c.supports_reasoning_effort);
            assert!(c.supports_thinking_budget);
            assert_eq!(c.supported_efforts.len(), 4);
            let def = c.default_effort.expect("thinking model must have default_effort");
            assert_eq!(def, expected_default);
            assert!(c.supported_efforts.contains(&def));
        }

        let b = model_effort_capabilities_binary(true);
        assert!(b.supports_reasoning_effort);
        assert!(!b.supports_thinking_budget);
        assert_eq!(b.supported_efforts.len(), 2);
        let bdef = b.default_effort.expect("binary thinking model must have default_effort");
        assert!(b.supported_efforts.contains(&bdef));
    }
}
