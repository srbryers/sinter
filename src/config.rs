use std::path::Path;

use serde_json::Value;

/// Detected model architecture family from `config.json`.
#[derive(Debug, Clone)]
pub enum ModelFamily {
    HybridMoe(ModelConfig),
    StandardMoe(StandardMoeConfig),
    Dense(DenseConfig),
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
}

pub fn detect_model_family(model_dir: &Path) -> Result<ModelFamily, String> {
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
        .unwrap_or("qwen3_5_moe");
    match mt {
        "qwen3" | "llama" | "mistral" | "qwen2" => Ok(ModelFamily::Dense(DenseConfig::from_dir(model_dir)?)),
        "qwen3_moe" | "qwen2_moe" | "mixtral" | "olmoe" | "phimoe" | "gpt_oss" => {
            Ok(ModelFamily::StandardMoe(StandardMoeConfig::from_dir(model_dir)?))
        }
        _ => Ok(ModelFamily::HybridMoe(ModelConfig::from_dir(model_dir)?)),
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

        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("llama")
            .to_string();

        let vocab_size = read_usize(tc, "vocab_size", None)?;
        let hidden_size = read_usize(tc, "hidden_size", None)?;
        let intermediate_size = read_usize(tc, "intermediate_size", None)?;
        let num_layers = read_usize(tc, "num_hidden_layers", None)?;
        let num_attention_heads = read_usize(tc, "num_attention_heads", None)?;
        let num_key_value_heads = read_usize(tc, "num_key_value_heads", Some(num_attention_heads))?;
        let head_dim = read_usize(tc, "head_dim", Some(hidden_size / num_attention_heads.max(1)))?;

        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta").and_then(|v| v.as_f64()))
            .or_else(|| tc.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(500_000.0);
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor").and_then(|v| v.as_f64()))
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
        if self.quant_bits != 4 || self.quant_group_size != 64 {
            return Err(format!(
                "Unsupported quantization for `{}`: {}-bit group_size={} (sinter requires 4-bit MLX affine group_size=64)",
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
    pub fn is_eos(&self, tok: u32) -> bool {
        self.eos_token_ids.contains(&tok)
    }

    pub fn shader_header(&self, is_f16: bool, has_qk_norm: bool, has_qkv_bias: bool) -> String {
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
        let use_tg_x = if self.hidden_size <= 8192 { 1 } else { 0 };
        let use_tg_x_f32 = if self.hidden_size <= 4096 { 1 } else { 0 };
        let use_tg_q = if self.q_dim() <= 8192 { 1 } else { 0 };
        let use_tg_inter = 1; // Tiled in chunks of <= 64 groups (8.5 KB) -> fits EVERY model at high occupancy!
        // Bank-conflict-free group stride: 68 elements/group (17 float4 or 17 half4) eliminates 32-way Apple9 TG-SRAM bank conflicts!
        let h_groups = self.hidden_size / 64;
        let q_groups = self.q_dim() / 64;
        let i_tile_groups = (self.intermediate_size / 64).min(64);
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
             #define DENSE_USE_TG_X {}\n\
             #define DENSE_USE_TG_X_F32 {}\n\
             #define DENSE_USE_TG_Q {}\n\
             #define DENSE_USE_TG_INTER {}\n\
             #define DENSE_TG_XH_LEN {}u\n\
             #define DENSE_TG_GSUM_LEN {}u\n\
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
            use_tg_x,
            use_tg_x_f32,
            use_tg_q,
            use_tg_inter,
            tg_xh_len,
            tg_gsum_len,
            sb_type,
            sb2_type,
            rope_half,
            rope_vals,
        )
    }

    pub fn summary_line(&self) -> String {
        format!(
            "{} (dense) | {}L | H={} | I={} | GQA {}/{} (hd={}) | V={} | rope_theta={:.0}{}",
            self.model_type,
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
}

impl StandardMoeConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("qwen3_moe")
            .to_string();

        let vocab_size = read_usize(tc, "vocab_size", None)?;
        let hidden_size = read_usize(tc, "hidden_size", None)?;
        let num_layers = read_usize(tc, "num_hidden_layers", None)?;
        let num_attention_heads = read_usize(tc, "num_attention_heads", None)?;
        let num_key_value_heads = read_usize(tc, "num_key_value_heads", Some(num_attention_heads))?;
        let head_dim = read_usize(tc, "head_dim", Some(hidden_size / num_attention_heads.max(1)))?;

        let num_experts = tc
            .get("num_experts")
            .or_else(|| tc.get("num_local_experts"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or_else(|| "Missing `num_experts` / `num_local_experts` in MoE config.json".to_string())?;
        let top_k = read_usize(tc, "num_experts_per_tok", Some(2))?;
        let moe_intermediate_size = tc
            .get("moe_intermediate_size")
            .or_else(|| tc.get("intermediate_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or_else(|| "Missing `moe_intermediate_size` / `intermediate_size` in MoE config.json".to_string())?;
        let shared_expert_intermediate_size = read_usize(tc, "shared_expert_intermediate_size", Some(0))?;
        let norm_topk_prob = tc
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta").and_then(|v| v.as_f64()))
            .or_else(|| tc.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(1_000_000.0);
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor").and_then(|v| v.as_f64()))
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
        if self.quant_bits != 4 || self.quant_group_size != 64 {
            return Err(format!(
                "Unsupported quantization for `{}`: {}-bit group_size={} (sinter requires 4-bit MLX affine group_size=64)",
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
        let use_tg_x = if self.hidden_size <= 8192 { 1 } else { 0 };
        let use_tg_q = if self.q_dim() <= 8192 { 1 } else { 0 };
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
             #define MOE_HAS_QKV_BIAS {}\n\
             #define MOE_USE_TG_X {}\n\
             #define MOE_USE_TG_Q {}\n\
             #define MOE_TG_XH_LEN {}u\n\
             #define MOE_TG_GSUM_LEN {}u\n\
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
            if has_qkv_bias { 1 } else { 0 },
            use_tg_x,
            use_tg_q,
            tg_xh_len,
            tg_gsum_len,
            sb_type,
            sb2_type,
            rope_half,
            rope_vals,
        )
    }

    pub fn summary_line(&self) -> String {
        format!(
            "{} (moe) | {}L | H={} | I={} | E={} (top-{}{}) | GQA {}/{} (hd={}) | V={} | rope_theta={:.0}",
            self.model_type,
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
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;

        // Qwen3.5/3.6 multimodal checkpoints nest language fields under `text_config`;
        // Qwen3-Next text-only checkpoints place them at the top level.
        let tc = root.get("text_config").unwrap_or(&root);

        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("qwen3_5_moe")
            .to_string();

        let vocab_size = read_usize(tc, "vocab_size", None)?;
        let hidden_size = read_usize(tc, "hidden_size", None)?;
        let num_layers = read_usize(tc, "num_hidden_layers", None)?;
        let num_experts = read_usize(tc, "num_experts", Some(256))?;
        let top_k = read_usize(tc, "num_experts_per_tok", Some(8))?;
        let moe_intermediate_size = read_usize(tc, "moe_intermediate_size", Some(512))?;
        let shared_expert_intermediate_size =
            read_usize(tc, "shared_expert_intermediate_size", Some(moe_intermediate_size))?;

        let num_attention_heads = read_usize(tc, "num_attention_heads", Some(16))?;
        let num_key_value_heads = read_usize(tc, "num_key_value_heads", Some(2))?;
        let head_dim = read_usize(tc, "head_dim", Some(256))?;

        let linear_num_key_heads = read_usize(tc, "linear_num_key_heads", Some(16))?;
        let linear_num_value_heads = read_usize(tc, "linear_num_value_heads", Some(32))?;
        let linear_key_head_dim = read_usize(tc, "linear_key_head_dim", Some(128))?;
        let linear_value_head_dim = read_usize(tc, "linear_value_head_dim", Some(128))?;
        let linear_conv_kernel_dim = read_usize(tc, "linear_conv_kernel_dim", Some(4))?;

        let full_attn_interval = read_usize(tc, "full_attention_interval", Some(4))?.max(1);
        let layer_is_linear: Vec<bool> = if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_array()) {
            if arr.len() == num_layers {
                arr.iter()
                    .map(|v| v.as_str().map(|s| s == "linear_attention").unwrap_or(true))
                    .collect()
            } else {
                (0..num_layers).map(|l| (l + 1) % full_attn_interval != 0).collect()
            }
        } else {
            (0..num_layers).map(|l| (l + 1) % full_attn_interval != 0).collect()
        };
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
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.quant_bits != 4 || self.quant_group_size != 64 {
            return Err(format!(
                "Unsupported quantization: {}-bit group_size={} (sinter requires 4-bit MLX affine quantization with group_size=64)",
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
            if moe_3bit { 1 } else { 0 },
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

#[cfg(test)]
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
}
