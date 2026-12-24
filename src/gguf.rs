use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::config::{
    DenseConfig, Llama3RopeScaling, ModelConfig, ModelFamily, Qwen4Config, StandardMoeConfig,
};
use crate::tokenizer::ChatFormat;

// ============================================================================
// Pure-Rust GGUF v2/v3 Reader + GGML Block Dequantizers + Tokenizer Builder
//   Supports F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K (covers
//   Q4_K_M, Q4_K_S, Q5_K_M, Q6_K, Q8_0, Q4_0, and F16/BF16 GGUF checkpoints).
// ============================================================================

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_BF16: u32 = 30;

/// Returns true if `path` is a `.gguf` file.
pub fn is_gguf_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Resolve either a direct `.gguf` file or a directory containing a `.gguf` file (and no `config.json`).
pub fn resolve_gguf_file(path: &Path) -> Option<PathBuf> {
    if is_gguf_file(path) {
        return Some(path.to_path_buf());
    }
    if path.is_dir() && !path.join("config.json").is_file() {
        let mut found = Vec::new();
        if let Ok(rd) = std::fs::read_dir(path) {
            for entry in rd.flatten() {
                let p = entry.path();
                if is_gguf_file(&p) {
                    found.push(p);
                }
            }
        }
        found.sort();
        return found.into_iter().next();
    }
    None
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::I8(v) if v >= 0 => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::I16(v) if v >= 0 => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::I32(v) if v >= 0 => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            GgufValue::F32(v) => Some(*v as f64),
            GgufValue::F64(v) => Some(*v),
            other => other.as_u64().map(|u| u as f64),
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Dimensions in GGML order: `dims[0]` is fastest-varying (K / cols), `dims[1]` is rows (M).
    pub dims: Vec<usize>,
    pub ggml_type: u32,
    pub rel_offset: u64,
    pub byte_len: usize,
}

#[allow(dead_code)]
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: u64,
}

pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q4_1 => "Q4_1",
        GGML_TYPE_Q5_0 => "Q5_0",
        GGML_TYPE_Q5_1 => "Q5_1",
        GGML_TYPE_Q8_0 => "Q8_0",
        GGML_TYPE_Q4_K => "Q4_K",
        GGML_TYPE_Q5_K => "Q5_K",
        GGML_TYPE_Q6_K => "Q6_K",
        GGML_TYPE_BF16 => "BF16",
        _ => "UNKNOWN",
    }
}

/// Returns `(block_elems, block_bytes)` for a supported GGML tensor quantization type.
pub fn ggml_block_info(ggml_type: u32) -> Result<(usize, usize), String> {
    match ggml_type {
        GGML_TYPE_F32 => Ok((1, 4)),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Ok((1, 2)),
        GGML_TYPE_Q4_0 => Ok((32, 18)),
        GGML_TYPE_Q4_1 => Ok((32, 20)),
        GGML_TYPE_Q5_0 => Ok((32, 22)),
        GGML_TYPE_Q5_1 => Ok((32, 24)),
        GGML_TYPE_Q8_0 => Ok((32, 34)),
        GGML_TYPE_Q4_K => Ok((256, 144)),
        GGML_TYPE_Q5_K => Ok((256, 176)),
        GGML_TYPE_Q6_K => Ok((256, 210)),
        other => Err(format!(
            "Unsupported GGML tensor type {other} (supported: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K)"
        )),
    }
}

pub fn ggml_row_bytes(ggml_type: u32, cols: usize) -> Result<usize, String> {
    let (be, bb) = ggml_block_info(ggml_type)?;
    if cols % be != 0 {
        return Err(format!(
            "GGML row width {cols} is not a multiple of block size {be} for {}",
            ggml_type_name(ggml_type)
        ));
    }
    Ok((cols / be) * bb)
}

struct CursorReader<R: Read> {
    r: R,
    pos: u64,
}

impl<R: Read> CursorReader<R> {
    fn new(r: R) -> Self {
        Self { r, pos: 0 }
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.r
            .read_exact(buf)
            .map_err(|e| format!("GGUF read error at offset {}: {e}", self.pos))?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        if len > 256 * 1024 * 1024 {
            return Err(format!("GGUF string too large: {len} bytes"));
        }
        let mut buf = vec![0u8; len];
        self.read_exact_bytes(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(format!("Unsupported GGUF metadata value type {other}")),
        }
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed to open GGUF {}: {e}", path.display()))?;
        let mut r = CursorReader::new(BufReader::with_capacity(1 << 20, file));

        let magic = r.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(format!(
                "Invalid GGUF magic in {} (got 0x{magic:08x}, expected 0x{GGUF_MAGIC:08x})",
                path.display()
            ));
        }
        let version = r.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported GGUF version {version} (expected 2 or 3)"));
        }

        let tensor_count = r.read_u64()? as usize;
        let kv_count = r.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let vtype = r.read_u32()?;
            let val = r.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.read_u64()? as usize);
            }
            let ggml_type = r.read_u32()?;
            let rel_offset = r.read_u64()?;

            let n_elems: usize = dims.iter().copied().product();
            let byte_len = if let Ok((be, bb)) = ggml_block_info(ggml_type) {
                (n_elems / be) * bb
            } else {
                0
            };
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    byte_len,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32)
            .max(1);
        let data_offset = r.pos.div_ceil(alignment) * alignment;

        Ok(Self {
            path: path.to_path_buf(),
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn arch(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }

    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(|v| v.as_f64())
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    /// True if this GGUF architecture stores `attn_q` / `attn_k` in interleaved RoPE pairs
    /// (`[r0, i0, r1, i1, ...]`) and must be un-permuted to HF half-split (`[r0..r_{d/2-1}, i0..i_{d/2-1}]`).
    pub fn uses_interleaved_rope(&self) -> bool {
        matches!(self.arch(), "llama" | "mistral" | "mixtral")
    }

    pub fn detect_model_family(&self) -> Result<ModelFamily, String> {
        let arch = self.arch();
        match arch {
            "qwen4exp" | "qwen4moe" => Ok(ModelFamily::Qwen4Moe(self.to_qwen4_config()?)),
            "qwen35moe" | "qwen36moe" | "qwen3next" => {
                Ok(ModelFamily::HybridMoe(self.to_hybrid_moe_config()?))
            }
            "qwen3moe" | "qwen2moe" | "mixtral" | "olmoe" | "phimoe" => {
                Ok(ModelFamily::StandardMoe(self.to_standard_moe_config()?))
            }
            "llama" if self.meta_u64("llama.expert_count").unwrap_or(0) > 0 => {
                Ok(ModelFamily::StandardMoe(self.to_standard_moe_config()?))
            }
            "llama" | "qwen2" | "qwen3" | "mistral" => {
                Ok(ModelFamily::Dense(self.to_dense_config()?))
            }
            other => Err(format!(
                "GGUF architecture `{other}` is not yet supported (supported: llama, qwen2, qwen3, mistral, qwen3moe, qwen2moe, mixtral, qwen35moe, qwen3next, qwen4exp)"
            )),
        }
    }

    fn collect_eos_ids(&self) -> Vec<u32> {
        let mut eos_token_ids = Vec::new();
        if let Some(eos) = self.meta_u64("tokenizer.ggml.eos_token_id") {
            eos_token_ids.push(eos as u32);
        }
        if let Some(tokens) = self.metadata.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()) {
            for (id, tok) in tokens.iter().enumerate() {
                if let Some(s) = tok.as_str() {
                    if matches!(s, "<|im_end|>" | "<|eot_id|>" | "<|endoftext|>" | "</s>") {
                        let id_u32 = id as u32;
                        if !eos_token_ids.contains(&id_u32) {
                            eos_token_ids.push(id_u32);
                        }
                    }
                }
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.push(2);
        }
        eos_token_ids
    }

    fn read_llama3_rope(&self, arch: &str) -> Option<Llama3RopeScaling> {
        if self
            .meta_str(&format!("{arch}.rope.scaling.type"))
            .is_some_and(|s| s == "llama3")
        {
            Some(Llama3RopeScaling {
                factor: self
                    .meta_f64(&format!("{arch}.rope.scaling.factor"))
                    .unwrap_or(8.0),
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: self
                    .meta_u64(&format!("{arch}.rope.scaling.original_context_length"))
                    .map(|v| v as f64)
                    .unwrap_or(8192.0),
            })
        } else {
            None
        }
    }

    pub fn to_standard_moe_config(&self) -> Result<StandardMoeConfig, String> {
        let arch = self.arch();
        let model_type = match arch {
            "qwen3moe" => "qwen3_moe",
            "qwen2moe" => "qwen2_moe",
            "llama" | "mixtral" => "mixtral",
            other => other,
        }
        .to_string();

        let num_layers = self
            .meta_u64(&format!("{arch}.block_count"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.block_count`"))?
            as usize;
        let hidden_size = self
            .meta_u64(&format!("{arch}.embedding_length"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.embedding_length`"))?
            as usize;
        let num_attention_heads = self
            .meta_u64(&format!("{arch}.attention.head_count"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.attention.head_count`"))?
            as usize;
        let num_key_value_heads = self
            .meta_u64(&format!("{arch}.attention.head_count_kv"))
            .map(|v| v as usize)
            .unwrap_or(num_attention_heads);
        let head_dim = self
            .meta_u64(&format!("{arch}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_attention_heads.max(1));

        let num_experts = self
            .meta_u64(&format!("{arch}.expert_count"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.expert_count`"))?
            as usize;
        let top_k = self
            .meta_u64(&format!("{arch}.expert_used_count"))
            .unwrap_or(2) as usize;
        let moe_intermediate_size = self
            .meta_u64(&format!("{arch}.expert_feed_forward_length"))
            .or_else(|| self.meta_u64(&format!("{arch}.feed_forward_length")))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.expert_feed_forward_length`"))?
            as usize;
        let shared_expert_intermediate_size = if self.tensors.contains_key("blk.0.ffn_gate_shexp.weight") {
            self.meta_u64(&format!("{arch}.expert_shared_feed_forward_length"))
                .map(|v| v as usize)
                .or_else(|| {
                    self.tensors
                        .get("blk.0.ffn_gate_shexp.weight")
                        .and_then(|t| t.dims.get(1).copied())
                })
                .unwrap_or(0)
        } else {
            0
        };

        let vocab_size = self
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .or_else(|| {
                self.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
            })
            .ok_or("Missing token_embd.weight and tokenizer.ggml.tokens in GGUF")?;

        let rope_theta = self
            .meta_f64(&format!("{arch}.rope.freq_base"))
            .unwrap_or(1_000_000.0);
        let rope_dim = self
            .meta_u64(&format!("{arch}.rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let partial_rotary_factor = (rope_dim as f64 / head_dim.max(1) as f64).clamp(0.0, 1.0);
        let rms_norm_eps = self
            .meta_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6) as f32;
        let tie_word_embeddings = !self.tensors.contains_key("output.weight");
        let norm_topk_prob = match self.metadata.get(&format!("{arch}.expert_weights_norm")) {
            Some(GgufValue::Bool(b)) => *b,
            _ => !matches!(arch, "qwen2moe" | "olmoe"),
        };

        let quant_bits = match self
            .tensors
            .get("blk.0.ffn_gate_exps.weight")
            .or_else(|| self.tensors.get("blk.0.ffn_gate.0.weight"))
            .or_else(|| self.tensors.get("blk.0.attn_q.weight"))
            .map(|t| t.ggml_type)
        {
            Some(GGML_TYPE_Q8_0 | GGML_TYPE_F16 | GGML_TYPE_BF16 | GGML_TYPE_F32) => 8,
            _ => 4,
        };

        let cfg = StandardMoeConfig {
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
            llama3_rope: self.read_llama3_rope(arch),
            rms_norm_eps,
            tie_word_embeddings,
            eos_token_ids: self.collect_eos_ids(),
            quant_bits,
            quant_group_size: 64,
            kv_int8: false,
            kv_q4: false,
            weight_names: Default::default(),
            shader_spec: Default::default(),
            opt_profile: Default::default(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn to_qwen4_config(&self) -> Result<Qwen4Config, String> {
        let arch = self.arch();
        let nextn = self
            .meta_u64(&format!("{arch}.nextn_predict_layers"))
            .unwrap_or(0) as usize;
        let block_count = self
            .meta_u64(&format!("{arch}.block_count"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.block_count`"))?
            as usize;
        let num_layers = block_count.saturating_sub(nextn);
        let hidden_size = self
            .meta_u64(&format!("{arch}.embedding_length"))
            .unwrap_or(2048) as usize;
        let num_experts = self
            .meta_u64(&format!("{arch}.expert_count"))
            .unwrap_or(256) as usize;
        let top_k = self
            .meta_u64(&format!("{arch}.expert_used_count"))
            .unwrap_or(8) as usize;
        let moe_intermediate_size = self
            .meta_u64(&format!("{arch}.expert_feed_forward_length"))
            .unwrap_or(512) as usize;
        let shared_expert_intermediate_size = self
            .meta_u64(&format!("{arch}.expert_shared_feed_forward_length"))
            .map(|v| v as usize)
            .unwrap_or(moe_intermediate_size);

        let num_attention_heads = self
            .meta_u64(&format!("{arch}.attention.head_count"))
            .unwrap_or(16) as usize;
        let num_key_value_heads = self
            .meta_u64(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(2) as usize;
        let head_dim = self
            .meta_u64(&format!("{arch}.attention.key_length"))
            .unwrap_or(256) as usize;

        let linear_num_key_heads = self
            .meta_u64(&format!("{arch}.ssm.group_count"))
            .unwrap_or(16) as usize;
        let linear_num_value_heads = self
            .meta_u64(&format!("{arch}.ssm.time_step_rank"))
            .unwrap_or(32) as usize;
        let linear_key_head_dim = self
            .meta_u64(&format!("{arch}.ssm.state_size"))
            .unwrap_or(128) as usize;
        let linear_inner = self
            .meta_u64(&format!("{arch}.ssm.inner_size"))
            .unwrap_or(4096) as usize;
        let linear_value_head_dim = linear_inner / linear_num_value_heads.max(1);
        let linear_conv_kernel_dim = self
            .meta_u64(&format!("{arch}.ssm.conv_kernel"))
            .unwrap_or(4) as usize;

        let vocab_size = self
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or("Missing token_embd.weight in Qwen4 GGUF")?;

        let full_interval = self
            .meta_u64(&format!("{arch}.full_attention_interval"))
            .unwrap_or(4) as usize;
        let mut layer_is_linear = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let is_lin = if self.tensors.contains_key(&format!("blk.{l}.ssm_out.weight")) {
                true
            } else if self.tensors.contains_key(&format!("blk.{l}.attn_q.weight")) {
                false
            } else {
                ((l + 1) % full_interval.max(1)) != 0
            };
            layer_is_linear.push(is_lin);
        }
        let num_linear_layers = layer_is_linear.iter().filter(|&&x| x).count();
        let num_full_layers = num_layers - num_linear_layers;

        let rope_theta = self
            .meta_f64(&format!("{arch}.rope.freq_base"))
            .unwrap_or(10_000_000.0);
        let rope_dim = self
            .meta_u64(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(64) as usize;
        let partial_rotary_factor = (rope_dim as f64 / head_dim.max(1) as f64).clamp(0.0, 1.0);
        let rms_norm_eps = self
            .meta_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6) as f32;

        let hc_count = self
            .meta_u64(&format!("{arch}.hyper_connection.count"))
            .unwrap_or(4) as usize;
        let hc_lowrank = self
            .meta_u64(&format!("{arch}.hyper_connection.low_rank"))
            .unwrap_or(256) as usize;

        let indexer_n_heads = self
            .meta_u64(&format!("{arch}.attention.indexer.head_count"))
            .unwrap_or(4) as usize;
        let indexer_head_dim = self
            .meta_u64(&format!("{arch}.attention.indexer.key_length"))
            .unwrap_or(128) as usize;
        let indexer_budget = self
            .meta_u64(&format!("{arch}.attention.indexer.top_k"))
            .unwrap_or(2048) as usize;
        let indexer_compress_ratio = self
            .metadata
            .get(&format!("{arch}.attention.compress_ratios"))
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.iter().filter_map(|x| x.as_u64()).find(|&r| r > 0))
            .unwrap_or(4) as usize;

        let ple_layer_indices: Vec<usize> = self
            .metadata
            .get(&format!("{arch}.ple.layers"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_default();
        let ngram_size = self
            .meta_u64(&format!("{arch}.ple.ngram_size"))
            .unwrap_or(3) as usize;
        let heads_per_ngram = self
            .meta_u64(&format!("{arch}.ple.heads_per_ngram"))
            .unwrap_or(8) as usize;
        let ple_conv_kernel_size = self
            .meta_u64(&format!("{arch}.ple.conv_kernel"))
            .unwrap_or(4) as usize;
        let ple_head_dim = self
            .meta_u64(&format!("{arch}.embedding_length_per_layer_input"))
            .unwrap_or(128) as usize;
        let n_ple_heads = (ngram_size.saturating_sub(1)) * heads_per_ngram;
        let ple_embed_dim = ple_head_dim * n_ple_heads.max(1);
        let eos_token_ids = self.collect_eos_ids();
        let ple_eos_token_id = self
            .meta_u64(&format!("{arch}.ple.eos_token_id"))
            .map(|v| v as u32)
            .unwrap_or_else(|| *eos_token_ids.first().unwrap_or(&248_044));

        // Preserve GGUF mixed-precision quality (e.g. Q4_K_M uses Q6_K/BF16 non-expert & down_exps, Q4_K gate/up)
        let is_q4 = |ty: u32| matches!(ty, GGML_TYPE_Q4_0 | GGML_TYPE_Q4_1 | GGML_TYPE_Q4_K);
        let is_q5 = |ty: u32| matches!(ty, GGML_TYPE_Q5_0 | GGML_TYPE_Q5_1 | GGML_TYPE_Q5_K);
        let ne_ty = self
            .tensors
            .get("blk.0.attn_qkv_gate.weight")
            .or_else(|| self.tensors.get("blk.0.attn_qkv.weight"))
            .or_else(|| self.tensors.get("output.weight"))
            .map(|t| t.ggml_type)
            .unwrap_or(GGML_TYPE_Q4_K);
        let egu_ty = self
            .tensors
            .get("blk.0.ffn_gate_exps.weight")
            .map(|t| t.ggml_type)
            .unwrap_or(GGML_TYPE_Q4_K);
        let edn_ty = self
            .tensors
            .get("blk.0.ffn_down_exps.weight")
            .map(|t| t.ggml_type)
            .unwrap_or(egu_ty);

        let non_expert_bits = if is_q4(ne_ty) { 4 } else { 8 };
        let expert_gu_bits = if is_q4(egu_ty) { 4 } else { 8 };
        let expert_down_bits = if is_q4(edn_ty) {
            4
        } else if is_q5(edn_ty) {
            5
        } else {
            8
        };

        let cfg = Qwen4Config {
            model_type: "qwen4_moe".to_string(),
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
            output_gate_sigmoid: true,
            hc_count,
            hc_lowrank,
            indexer_n_heads,
            indexer_kv_heads: 1,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base: 10_000_000,
            ple_embed_dim,
            ple_layer_indices,
            ple_conv_kernel_size,
            ple_seed: 1234,
            quant_bits: expert_gu_bits,
            quant_group_size: 64,
            non_expert_bits,
            expert_gu_bits,
            expert_down_bits,
            kv_int8: false,
            kv_q4: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn to_hybrid_moe_config(&self) -> Result<ModelConfig, String> {
        let arch = self.arch();
        let model_type = match arch {
            "qwen3next" => "qwen3_next",
            _ => "qwen3_5_moe",
        }
        .to_string();

        let num_layers = self
            .meta_u64(&format!("{arch}.block_count"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.block_count`"))?
            as usize;
        let hidden_size = self
            .meta_u64(&format!("{arch}.embedding_length"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.embedding_length`"))?
            as usize;
        let num_experts = self
            .meta_u64(&format!("{arch}.expert_count"))
            .unwrap_or(256) as usize;
        let top_k = self
            .meta_u64(&format!("{arch}.expert_used_count"))
            .unwrap_or(8) as usize;
        let moe_intermediate_size = self
            .meta_u64(&format!("{arch}.expert_feed_forward_length"))
            .unwrap_or(512) as usize;
        let shared_expert_intermediate_size = self
            .meta_u64(&format!("{arch}.expert_shared_feed_forward_length"))
            .map(|v| v as usize)
            .unwrap_or(moe_intermediate_size);

        let num_attention_heads = self
            .meta_u64(&format!("{arch}.attention.head_count"))
            .unwrap_or(16) as usize;
        let num_key_value_heads = self
            .meta_u64(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(2) as usize;
        let head_dim = self
            .meta_u64(&format!("{arch}.attention.key_length"))
            .unwrap_or(256) as usize;

        let linear_num_key_heads = self
            .meta_u64(&format!("{arch}.ssm.group_count"))
            .unwrap_or(16) as usize;
        let linear_num_value_heads = self
            .meta_u64(&format!("{arch}.ssm.time_step_rank"))
            .unwrap_or(32) as usize;
        let linear_key_head_dim = self
            .meta_u64(&format!("{arch}.ssm.state_size"))
            .unwrap_or(128) as usize;
        let linear_inner = self
            .meta_u64(&format!("{arch}.ssm.inner_size"))
            .unwrap_or(4096) as usize;
        let linear_value_head_dim = linear_inner / linear_num_value_heads.max(1);
        let linear_conv_kernel_dim = self
            .meta_u64(&format!("{arch}.ssm.conv_kernel"))
            .unwrap_or(4) as usize;

        let vocab_size = self
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or("Missing token_embd.weight in Hybrid MoE GGUF")?;

        let full_interval = self
            .meta_u64(&format!("{arch}.full_attention_interval"))
            .unwrap_or(4) as usize;
        let mut layer_is_linear = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let is_lin = if self.tensors.contains_key(&format!("blk.{l}.ssm_out.weight")) {
                true
            } else if self.tensors.contains_key(&format!("blk.{l}.attn_q.weight")) {
                false
            } else {
                ((l + 1) % full_interval.max(1)) != 0
            };
            layer_is_linear.push(is_lin);
        }
        let num_linear_layers = layer_is_linear.iter().filter(|&&x| x).count();
        let num_full_layers = num_layers - num_linear_layers;

        let rope_theta = self
            .meta_f64(&format!("{arch}.rope.freq_base"))
            .unwrap_or(10_000_000.0);
        let rope_dim = self
            .meta_u64(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(64) as usize;
        let partial_rotary_factor = (rope_dim as f64 / head_dim.max(1) as f64).clamp(0.0, 1.0);
        let rms_norm_eps = self
            .meta_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6) as f32;
        let tie_word_embeddings = !self.tensors.contains_key("output.weight");
        let is_hi = |ty: u32| {
            matches!(
                ty,
                GGML_TYPE_Q8_0 | GGML_TYPE_Q6_K | GGML_TYPE_F16 | GGML_TYPE_BF16 | GGML_TYPE_F32
            )
        };
        let ne_ty = self
            .tensors
            .get("blk.0.attn_qkv.weight")
            .or_else(|| self.tensors.get("blk.0.attn_q.weight"))
            .or_else(|| self.tensors.get("token_embd.weight"))
            .map(|t| t.ggml_type)
            .unwrap_or(GGML_TYPE_Q4_K);
        let exp_ty = self
            .tensors
            .get("blk.0.ffn_gate_exps.weight")
            .map(|t| t.ggml_type)
            .unwrap_or(ne_ty);
        let non_expert_bits = if is_hi(ne_ty) { 8 } else { 4 };
        let expert_bits = if is_hi(exp_ty) { 8 } else { 4 };

        let cfg = ModelConfig {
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
            eos_token_ids: self.collect_eos_ids(),
            quant_bits: expert_bits,
            quant_group_size: 64,
            non_expert_bits,
            expert_bits,
            kv_int8: false,
            kv_q4: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn to_dense_config(&self) -> Result<DenseConfig, String> {
        let arch = self.arch();
        let model_type = match arch {
            "llama" | "qwen2" | "qwen3" | "mistral" => arch.to_string(),
            other => {
                return Err(format!(
                    "GGUF architecture `{other}` is not yet supported (currently supported: llama, qwen2, qwen3, mistral)"
                ));
            }
        };

        let num_layers = self
            .meta_u64(&format!("{arch}.block_count"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.block_count`"))?
            as usize;
        let hidden_size = self
            .meta_u64(&format!("{arch}.embedding_length"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.embedding_length`"))?
            as usize;
        let intermediate_size = self
            .meta_u64(&format!("{arch}.feed_forward_length"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.feed_forward_length`"))?
            as usize;
        let num_attention_heads = self
            .meta_u64(&format!("{arch}.attention.head_count"))
            .ok_or_else(|| format!("Missing GGUF metadata `{arch}.attention.head_count`"))?
            as usize;
        let num_key_value_heads = self
            .meta_u64(&format!("{arch}.attention.head_count_kv"))
            .map(|v| v as usize)
            .unwrap_or(num_attention_heads);
        let head_dim = self
            .meta_u64(&format!("{arch}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_attention_heads.max(1));

        let vocab_size = self
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .or_else(|| {
                self.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
            })
            .ok_or("Missing token_embd.weight and tokenizer.ggml.tokens in GGUF")?;

        let rope_theta = self
            .meta_f64(&format!("{arch}.rope.freq_base"))
            .unwrap_or(500_000.0);
        let rope_dim = self
            .meta_u64(&format!("{arch}.rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let partial_rotary_factor = (rope_dim as f64 / head_dim.max(1) as f64).clamp(0.0, 1.0);

        let llama3_rope = if self
            .meta_str(&format!("{arch}.rope.scaling.type"))
            .is_some_and(|s| s == "llama3")
        {
            Some(Llama3RopeScaling {
                factor: self
                    .meta_f64(&format!("{arch}.rope.scaling.factor"))
                    .unwrap_or(8.0),
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: self
                    .meta_u64(&format!("{arch}.rope.scaling.original_context_length"))
                    .map(|v| v as f64)
                    .unwrap_or(8192.0),
            })
        } else {
            None
        };

        let rms_norm_eps = self
            .meta_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6) as f32;
        let tie_word_embeddings = !self.tensors.contains_key("output.weight");

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = self.meta_u64("tokenizer.ggml.eos_token_id") {
            eos_token_ids.push(eos as u32);
        }
        if let Some(tokens) = self.metadata.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()) {
            for (id, tok) in tokens.iter().enumerate() {
                if let Some(s) = tok.as_str() {
                    if matches!(s, "<|im_end|>" | "<|eot_id|>" | "<|endoftext|>" | "</s>") {
                        let id_u32 = id as u32;
                        if !eos_token_ids.contains(&id_u32) {
                            eos_token_ids.push(id_u32);
                        }
                    }
                }
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.push(2);
        }

        let quant_bits = match self.tensors.get("blk.0.attn_q.weight").map(|t| t.ggml_type) {
            Some(GGML_TYPE_Q8_0 | GGML_TYPE_F16 | GGML_TYPE_BF16 | GGML_TYPE_F32) => 8,
            _ => 4,
        };

        let cfg = DenseConfig {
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
            quant_group_size: 64,
            kv_int8: false,
            kv_q4: false,
            layer_use_rope: vec![true; num_layers],
            layer_sliding_window: vec![0; num_layers],
            weight_names: Default::default(),
            shader_spec: Default::default(),
            opt_profile: Default::default(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn detect_chat_format(&self) -> ChatFormat {
        if let Some(tpl) = self.meta_str("tokenizer.chat_template") {
            if tpl.contains("<|start_header_id|>") {
                return ChatFormat::Llama3;
            }
            if tpl.contains("<|user|>") && tpl.contains("<|assistant|>") {
                return ChatFormat::Tulu;
            }
            if tpl.contains("Reasoning effort is set to ") && tpl.contains("<|im_start|>tool") {
                return ChatFormat::Qwen4;
            }
            if tpl.contains("<|im_start|>") {
                return ChatFormat::QwenChatMl;
            }
        }
        match self.arch() {
            "qwen4" | "qwen4moe" | "qwen4exp" => ChatFormat::Qwen4,
            "llama" => ChatFormat::Llama3,
            "olmoe" => ChatFormat::Tulu,
            _ => ChatFormat::QwenChatMl,
        }
    }

    pub fn detect_thinking_default(&self, chat_format: ChatFormat) -> bool {
        if chat_format == ChatFormat::Qwen4 {
            return true;
        }
        if chat_format != ChatFormat::QwenChatMl {
            return false;
        }
        if let Some(tpl) = self.meta_str("tokenizer.chat_template") {
            if !tpl.trim().is_empty() {
                return tpl.contains("<think>");
            }
        }
        matches!(
            self.arch(),
            "qwen3" | "qwen3moe" | "qwen35moe" | "qwen36moe" | "qwen4exp" | "qwen4moe"
        )
    }

    /// Build a Hugging Face `tokenizers::Tokenizer` in memory directly from embedded GGUF metadata.
    pub fn build_tokenizer(&self) -> Result<tokenizers::Tokenizer, String> {
        let tokens_arr = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or("Missing `tokenizer.ggml.tokens` in GGUF metadata")?;

        let token_types = self
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array());

        let tok_model = self.meta_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let tok_pre = self.meta_str("tokenizer.ggml.pre").unwrap_or("");

        let mut vocab_map = serde_json::Map::with_capacity(tokens_arr.len());
        let mut added_tokens = Vec::new();
        for (idx, tv) in tokens_arr.iter().enumerate() {
            let s = tv.as_str().unwrap_or("");
            vocab_map.insert(s.to_string(), json!(idx));
            let ttype = token_types
                .and_then(|arr| arr.get(idx))
                .and_then(|v| v.as_u64())
                .unwrap_or(1);
            // GGUF token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
            if ttype == 3 || ttype == 4 {
                added_tokens.push(json!({
                    "id": idx,
                    "content": s,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": ttype == 3
                }));
            }
        }

        let merges: Vec<Value> = self
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .map(|s| Value::String(s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        let is_byte_level = tok_model == "gpt2" || !merges.is_empty();
        let tok_json = if is_byte_level {
            let regex_pat = if tok_pre.contains("llama") || self.arch() == "llama" {
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            } else {
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            };
            json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": added_tokens,
                "normalizer": null,
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                        {
                            "type": "Split",
                            "pattern": { "Regex": regex_pat },
                            "behavior": "Isolated",
                            "invert": false
                        },
                        {
                            "type": "ByteLevel",
                            "add_prefix_space": false,
                            "trim_offsets": false,
                            "use_regex": false
                        }
                    ]
                },
                "post_processor": null,
                "decoder": {
                    "type": "ByteLevel",
                    "add_prefix_space": true,
                    "trim_offsets": true,
                    "use_regex": true
                },
                "model": {
                    "type": "BPE",
                    "dropout": null,
                    "unk_token": null,
                    "continuing_subword_prefix": null,
                    "end_of_word_suffix": null,
                    "fuse_unk": false,
                    "byte_fallback": false,
                    "ignore_merges": false,
                    "vocab": Value::Object(vocab_map),
                    "merges": merges
                }
            })
        } else {
            // SentencePiece-style Metaspace BPE fallback (Llama 2 / Mistral v0.1-v0.3 without gpt2 merges)
            json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": added_tokens,
                "normalizer": {
                    "type": "Prepend",
                    "prepend": "▁"
                },
                "pre_tokenizer": {
                    "type": "Metaspace",
                    "replacement": "▁",
                    "prepend_scheme": "never",
                    "split": true
                },
                "post_processor": null,
                "decoder": {
                    "type": "Sequence",
                    "decoders": [
                        { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
                        { "type": "ByteFallback" },
                        { "type": "Fuse" },
                        { "type": "Strip", "content": " ", "start": 1, "stop": 0 }
                    ]
                },
                "model": {
                    "type": "BPE",
                    "dropout": null,
                    "unk_token": "<unk>",
                    "continuing_subword_prefix": null,
                    "end_of_word_suffix": null,
                    "fuse_unk": false,
                    "byte_fallback": true,
                    "ignore_merges": false,
                    "vocab": Value::Object(vocab_map),
                    "merges": merges
                }
            })
        };

        let bytes = serde_json::to_vec(&tok_json)
            .map_err(|e| format!("Failed serializing GGUF tokenizer JSON: {e}"))?;
        tokenizers::Tokenizer::from_bytes(&bytes)
            .map_err(|e| format!("Failed building tokenizer from GGUF metadata: {e}"))
    }

    pub fn read_tensor_bytes(&self, file: &File, name: &str) -> Result<(&GgufTensorInfo, Vec<u8>), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing GGUF tensor `{name}`"))?;
        let mut buf = vec![0u8; info.byte_len];
        file.read_exact_at(&mut buf, self.data_offset + info.rel_offset)
            .map_err(|e| format!("Failed reading GGUF tensor `{name}`: {e}"))?;
        Ok((info, buf))
    }

    pub fn read_1d_f32(&self, file: &File, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let (info, raw) = self.read_tensor_bytes(file, name)?;
        let n_elems: usize = info.dims.iter().copied().product();
        if n_elems != expected_len {
            return Err(format!(
                "GGUF tensor `{name}` length mismatch: expected {expected_len}, got {n_elems}"
            ));
        }
        let mut out = vec![0.0f32; expected_len];
        dequant_row_f32(info.ggml_type, &raw, &mut out)?;
        Ok(out)
    }
}

// ============================================================================
// Half / BFloat16 Helpers & Exact GGML Block Dequantizers
// ============================================================================

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 1 } else { 0 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp <= 0 {
        return sign;
    }
    if h_exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((h_exp as u16) << 10) | ((mant >> 13) as u16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        let nan_bit = if (bits & 0x007F_FFFF) != 0 { 1u32 } else { 0u32 };
        return ((bits >> 16) | nan_bit) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn read_le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize one contiguous GGML row of `out.len()` elements into `out`.
pub fn dequant_row_f32(ggml_type: u32, src: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    match ggml_type {
        GGML_TYPE_F32 => {
            for (i, chunk) in src.chunks_exact(4).take(n).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GGML_TYPE_F16 => {
            for (i, chunk) in src.chunks_exact(2).take(n).enumerate() {
                out[i] = f16_to_f32(read_le_u16(chunk));
            }
        }
        GGML_TYPE_BF16 => {
            for (i, chunk) in src.chunks_exact(2).take(n).enumerate() {
                out[i] = f32::from_bits((read_le_u16(chunk) as u32) << 16);
            }
        }
        GGML_TYPE_Q4_0 => {
            for (bi, blk) in src.chunks_exact(18).take(n / 32).enumerate() {
                let d = f16_to_f32(read_le_u16(&blk[0..2]));
                let dst = &mut out[bi * 32..(bi + 1) * 32];
                for j in 0..16 {
                    let byte = blk[2 + j];
                    dst[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                    dst[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GGML_TYPE_Q4_1 => {
            for (bi, blk) in src.chunks_exact(20).take(n / 32).enumerate() {
                let d = f16_to_f32(read_le_u16(&blk[0..2]));
                let m = f16_to_f32(read_le_u16(&blk[2..4]));
                let dst = &mut out[bi * 32..(bi + 1) * 32];
                for j in 0..16 {
                    let byte = blk[4 + j];
                    dst[j] = (byte & 0x0F) as f32 * d + m;
                    dst[j + 16] = (byte >> 4) as f32 * d + m;
                }
            }
        }
        GGML_TYPE_Q5_0 => {
            for (bi, blk) in src.chunks_exact(22).take(n / 32).enumerate() {
                let d = f16_to_f32(read_le_u16(&blk[0..2]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let dst = &mut out[bi * 32..(bi + 1) * 32];
                for j in 0..16 {
                    let xh_0 = ((qh >> j) & 1) << 4;
                    let xh_1 = ((qh >> (j + 16)) & 1) << 4;
                    let q0 = ((qs[j] & 0x0F) as u32 | xh_0) as i32 - 16;
                    let q1 = ((qs[j] >> 4) as u32 | xh_1) as i32 - 16;
                    dst[j] = q0 as f32 * d;
                    dst[j + 16] = q1 as f32 * d;
                }
            }
        }
        GGML_TYPE_Q5_1 => {
            for (bi, blk) in src.chunks_exact(24).take(n / 32).enumerate() {
                let d = f16_to_f32(read_le_u16(&blk[0..2]));
                let m = f16_to_f32(read_le_u16(&blk[2..4]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let dst = &mut out[bi * 32..(bi + 1) * 32];
                for j in 0..16 {
                    let xh_0 = ((qh >> j) & 1) << 4;
                    let xh_1 = ((qh >> (j + 16)) & 1) << 4;
                    let q0 = (qs[j] & 0x0F) as u32 | xh_0;
                    let q1 = (qs[j] >> 4) as u32 | xh_1;
                    dst[j] = q0 as f32 * d + m;
                    dst[j + 16] = q1 as f32 * d + m;
                }
            }
        }
        GGML_TYPE_Q8_0 => {
            for (bi, blk) in src.chunks_exact(34).take(n / 32).enumerate() {
                let d = f16_to_f32(read_le_u16(&blk[0..2]));
                let dst = &mut out[bi * 32..(bi + 1) * 32];
                for j in 0..32 {
                    dst[j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        GGML_TYPE_Q4_K => {
            for (bi, blk) in src.chunks_exact(144).take(n / 256).enumerate() {
                let d = f16_to_f32(read_le_u16(&blk[0..2]));
                let dmin = f16_to_f32(read_le_u16(&blk[2..4]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let dst = &mut out[bi * 256..(bi + 1) * 256];

                let mut is = 0usize;
                let mut q_off = 0usize;
                let mut y_off = 0usize;
                for _ in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    for l in 0..32 {
                        dst[y_off + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - min1;
                    }
                    for l in 0..32 {
                        dst[y_off + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - min2;
                    }
                    q_off += 32;
                    y_off += 64;
                    is += 2;
                }
            }
        }
        GGML_TYPE_Q5_K => {
            for (bi, blk) in src.chunks_exact(176).take(n / 256).enumerate() {
                let d = f16_to_f32(read_le_u16(&blk[0..2]));
                let dmin = f16_to_f32(read_le_u16(&blk[2..4]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let dst = &mut out[bi * 256..(bi + 1) * 256];

                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                let mut ql_off = 0usize;
                let mut y_off = 0usize;
                for _ in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    for l in 0..32 {
                        let q_lo = (qs[ql_off + l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        dst[y_off + l] = d1 * q_lo as f32 - min1;
                    }
                    for l in 0..32 {
                        let q_hi = (qs[ql_off + l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[y_off + 32 + l] = d2 * q_hi as f32 - min2;
                    }
                    ql_off += 32;
                    y_off += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GGML_TYPE_Q6_K => {
            for (bi, blk) in src.chunks_exact(210).take(n / 256).enumerate() {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(read_le_u16(&blk[208..210]));
                let dst = &mut out[bi * 256..(bi + 1) * 256];

                for half_idx in 0..2 {
                    let ql_b = half_idx * 64;
                    let qh_b = half_idx * 32;
                    let sc_b = half_idx * 8;
                    let y_b = half_idx * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[ql_b + l] & 0x0F) | (((qh[qh_b + l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[ql_b + l + 32] & 0x0F) | (((qh[qh_b + l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[ql_b + l] >> 4) | (((qh[qh_b + l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[ql_b + l + 32] >> 4) | (((qh[qh_b + l] >> 6) & 3) << 4)) as i32 - 32;
                        dst[y_b + l] = d * (sc[sc_b + is] as i8) as f32 * q1 as f32;
                        dst[y_b + l + 32] = d * (sc[sc_b + is + 2] as i8) as f32 * q2 as f32;
                        dst[y_b + l + 64] = d * (sc[sc_b + is + 4] as i8) as f32 * q3 as f32;
                        dst[y_b + l + 96] = d * (sc[sc_b + is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        other => {
            return Err(format!("Unsupported GGML dequantization type {other}"));
        }
    }
    Ok(())
}

/// Quantize one row of `k` floats (`k % 64 == 0`) directly into sinter's packed Q4 BF16 layout:
/// `[bfloat2(scale, bias) * (k/64)][u32 packed_nibbles * (k/8)]` (`(k/64) * 36` bytes).
pub fn quantize_row_to_packed_q4_bf16(row: &[f32], dst: &mut [u8]) {
    let k = row.len();
    debug_assert_eq!(k % 64, 0);
    let num_groups = k / 64;
    let sb_bytes = num_groups * 4;
    debug_assert_eq!(dst.len(), num_groups * 36);

    for g in 0..num_groups {
        let grp = &row[g * 64..(g + 1) * 64];
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &x in grp {
            if x < vmin {
                vmin = x;
            }
            if x > vmax {
                vmax = x;
            }
        }
        let scale_f = if vmax > vmin { (vmax - vmin) / 15.0 } else { 0.0 };
        let s_bf16 = f32_to_bf16(scale_f);
        let b_bf16 = f32_to_bf16(vmin);
        let s_eff = f32::from_bits((s_bf16 as u32) << 16);
        let b_eff = f32::from_bits((b_bf16 as u32) << 16);
        let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

        let sb_off = g * 4;
        dst[sb_off..sb_off + 2].copy_from_slice(&s_bf16.to_le_bytes());
        dst[sb_off + 2..sb_off + 4].copy_from_slice(&b_bf16.to_le_bytes());

        let w_base = sb_bytes + g * 32;
        for wi in 0..8 {
            let mut word = 0u32;
            for ni in 0..8 {
                let x = grp[wi * 8 + ni];
                let q = if inv_s > 0.0 {
                    ((x - b_eff) * inv_s).round().clamp(0.0, 15.0) as u32
                } else {
                    0
                };
                word |= q << (ni * 4);
            }
            let off = w_base + wi * 4;
            dst[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// Quantize one row of `k` floats (`k % 64 == 0`) into sinter's native 5-bit packed BF16 layout:
/// `[bfloat2(scale, bias) * (k/64)][u32 * 10 * (k/64)]` (`(k/64) * 44` bytes).
pub fn quantize_row_to_packed_q5_bf16(row: &[f32], dst: &mut [u8]) {
    let k = row.len();
    debug_assert_eq!(k % 64, 0);
    let num_groups = k / 64;
    let sb_bytes = num_groups * 4;
    debug_assert_eq!(dst.len(), num_groups * 44);

    for g in 0..num_groups {
        let grp = &row[g * 64..(g + 1) * 64];
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &x in grp {
            if x < vmin {
                vmin = x;
            }
            if x > vmax {
                vmax = x;
            }
        }
        let scale_f = if vmax > vmin { (vmax - vmin) / 31.0 } else { 0.0 };
        let s_bf16 = f32_to_bf16(scale_f);
        let b_bf16 = f32_to_bf16(vmin);
        let s_eff = f32::from_bits((s_bf16 as u32) << 16);
        let b_eff = f32::from_bits((b_bf16 as u32) << 16);
        let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

        let sb_off = g * 4;
        dst[sb_off..sb_off + 2].copy_from_slice(&s_bf16.to_le_bytes());
        dst[sb_off + 2..sb_off + 4].copy_from_slice(&b_bf16.to_le_bytes());

        let mut words = [0u32; 10];
        for i in 0..64 {
            let q = if inv_s > 0.0 {
                ((grp[i] - b_eff) * inv_s).round().clamp(0.0, 31.0) as u32
            } else {
                0
            };
            let bit = i * 5;
            let wi = bit >> 5;
            let sh = bit & 31;
            words[wi] |= q << sh;
            if sh + 5 > 32 {
                words[wi + 1] |= q >> (32 - sh);
            }
        }
        let w_base = sb_bytes + g * 40;
        for wi in 0..10 {
            let off = w_base + wi * 4;
            dst[off..off + 4].copy_from_slice(&words[wi].to_le_bytes());
        }
    }
}

/// Quantize one row of `k` floats (`k % 64 == 0`) into sinter's native 8-bit packed BF16 layout:
/// `[bfloat2(scale, bias) * (k/64)][uchar q * k]` (`(k/64) * 68` bytes).
pub fn quantize_row_to_packed_q8_bf16(row: &[f32], dst: &mut [u8]) {
    let k = row.len();
    debug_assert_eq!(k % 64, 0);
    let num_groups = k / 64;
    let sb_bytes = num_groups * 4;
    debug_assert_eq!(dst.len(), num_groups * 68);

    for g in 0..num_groups {
        let grp = &row[g * 64..(g + 1) * 64];
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &x in grp {
            if x < vmin {
                vmin = x;
            }
            if x > vmax {
                vmax = x;
            }
        }
        let scale_f = if vmax > vmin { (vmax - vmin) / 255.0 } else { 0.0 };
        let s_bf16 = f32_to_bf16(scale_f);
        let b_bf16 = f32_to_bf16(vmin);
        let s_eff = f32::from_bits((s_bf16 as u32) << 16);
        let b_eff = f32::from_bits((b_bf16 as u32) << 16);
        let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

        let sb_off = g * 4;
        dst[sb_off..sb_off + 2].copy_from_slice(&s_bf16.to_le_bytes());
        dst[sb_off + 2..sb_off + 4].copy_from_slice(&b_bf16.to_le_bytes());

        let w_base = sb_bytes + g * 64;
        for i in 0..64 {
            let q = if inv_s > 0.0 {
                ((grp[i] - b_eff) * inv_s).round().clamp(0.0, 255.0) as u8
            } else {
                0
            };
            dst[w_base + i] = q;
        }
    }
}

/// Map an HF half-split output row `dst_row` (`0..n_heads*head_dim`) to its source row in a GGUF
/// interleaved-RoPE `attn_q` / `attn_k` tensor.
#[inline]
pub fn interleaved_rope_src_row(dst_row: usize, head_dim: usize) -> usize {
    let half = head_dim / 2;
    let h = dst_row / head_dim;
    let d = dst_row % head_dim;
    if d < half {
        h * head_dim + 2 * d
    } else {
        h * head_dim + 2 * (d - half) + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        let h_exp = exp - 127 + 15;
        if h_exp <= 0 {
            return sign;
        }
        if h_exp >= 31 {
            return sign | 0x7C00;
        }
        sign | ((h_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    #[test]
    fn ggml_q8_0_q4_0_q4_k_q6_k_dequant_and_packed_q4_roundtrip() {
        // 1. Q8_0: 32 elems with d = 0.5, q[j] = j - 16
        let mut q8_blk = [0u8; 34];
        q8_blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for j in 0..32 {
            q8_blk[2 + j] = (j as i8 - 16) as u8;
        }
        let mut out32 = [0.0f32; 32];
        dequant_row_f32(GGML_TYPE_Q8_0, &q8_blk, &mut out32).unwrap();
        for j in 0..32 {
            assert!((out32[j] - (j as f32 - 16.0) * 0.5).abs() < 1e-5);
        }

        // 2. Q4_0: 32 elems with d = 0.25, low nibble=10 (+2), high nibble=6 (-2)
        let mut q4_blk = [0u8; 18];
        q4_blk[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for j in 0..16 {
            q4_blk[2 + j] = 10u8 | (6u8 << 4);
        }
        dequant_row_f32(GGML_TYPE_Q4_0, &q4_blk, &mut out32).unwrap();
        for j in 0..16 {
            assert!((out32[j] - 0.5).abs() < 1e-5);
            assert!((out32[j + 16] + 0.5).abs() < 1e-5);
        }

        // 3. Q4_K: 256 elems with d = 1.0, dmin = 0.5, scales=2, mins=1, nibbles lo=3 hi=5
        let mut q4k = [0u8; 144];
        q4k[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        q4k[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for j in 0..4 {
            q4k[4 + j] = 2; // sc[0..4] = 2
            q4k[8 + j] = 1; // min[0..4] = 1
            q4k[12 + j] = 2 | (1 << 4); // sc[4..8] = 2, min[4..8] = 1
        }
        for b in &mut q4k[16..144] {
            *b = 3u8 | (5u8 << 4);
        }
        let mut out256 = [0.0f32; 256];
        dequant_row_f32(GGML_TYPE_Q4_K, &q4k, &mut out256).unwrap();
        for blk4 in 0..4 {
            for l in 0..32 {
                assert!((out256[blk4 * 64 + l] - (2.0 * 3.0 - 0.5)).abs() < 1e-4);
                assert!((out256[blk4 * 64 + 32 + l] - (2.0 * 5.0 - 0.5)).abs() < 1e-4);
            }
        }

        // 4. Q6_K: 256 elems with d = 0.5, all sc = 2, all q = 35 (+3) -> 3.0
        let mut q6k = [0u8; 210];
        // q = 35 = 0b10_0011 -> low4 = 3, hi2 = 2
        for b in &mut q6k[0..128] {
            *b = 3u8 | (3u8 << 4);
        }
        for b in &mut q6k[128..192] {
            *b = 2u8 | (2u8 << 2) | (2u8 << 4) | (2u8 << 6);
        }
        for b in &mut q6k[192..208] {
            *b = 2u8;
        }
        q6k[208..210].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        dequant_row_f32(GGML_TYPE_Q6_K, &q6k, &mut out256).unwrap();
        for &v in &out256 {
            assert!((v - 3.0).abs() < 1e-4, "expected 3.0 got {v}");
        }

        // 5. Packed Q4 BF16 roundtrip check (64 elements)
        let mut row = [0.0f32; 64];
        for i in 0..64 {
            row[i] = (i as f32 - 32.0) * 0.1;
        }
        let mut packed = [0u8; 36];
        quantize_row_to_packed_q4_bf16(&row, &mut packed);
        let s = f32::from_bits((u16::from_le_bytes([packed[0], packed[1]]) as u32) << 16);
        let b = f32::from_bits((u16::from_le_bytes([packed[2], packed[3]]) as u32) << 16);
        let mut max_err = 0.0f32;
        for wi in 0..8 {
            let word = u32::from_le_bytes(packed[4 + wi * 4..8 + wi * 4].try_into().unwrap());
            for ni in 0..8 {
                let q = ((word >> (ni * 4)) & 0xF) as f32;
                let recon = s * q + b;
                max_err = max_err.max((recon - row[wi * 8 + ni]).abs());
            }
        }
        assert!(max_err < 0.25, "packed Q4 roundtrip error too large: {max_err}");
    }

    #[test]
    fn interleaved_rope_permutation_is_bijection() {
        let hd = 64;
        let mut seen = vec![false; hd * 4];
        for r in 0..hd * 4 {
            let src = interleaved_rope_src_row(r, hd);
            assert!(!seen[src]);
            seen[src] = true;
        }
        assert_eq!(interleaved_rope_src_row(0, 64), 0);
        assert_eq!(interleaved_rope_src_row(1, 64), 2);
        assert_eq!(interleaved_rope_src_row(32, 64), 1);
        assert_eq!(interleaved_rope_src_row(33, 64), 3);
    }

    #[test]
    fn packed_q8_bf16_roundtrip_is_high_precision() {
        let mut row = [0.0f32; 64];
        for i in 0..64 {
            row[i] = (i as f32 - 32.0) * 0.1;
        }
        let mut packed = [0u8; 68];
        quantize_row_to_packed_q8_bf16(&row, &mut packed);
        let s = f32::from_bits((u16::from_le_bytes([packed[0], packed[1]]) as u32) << 16);
        let b = f32::from_bits((u16::from_le_bytes([packed[2], packed[3]]) as u32) << 16);
        let mut max_err = 0.0f32;
        for i in 0..64 {
            let recon = s * packed[4 + i] as f32 + b;
            max_err = max_err.max((recon - row[i]).abs());
        }
        assert!(max_err < 0.03, "packed Q8 roundtrip error too large: {max_err}");
    }

    struct MiniGgufWriter {
        kvs: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }

    impl MiniGgufWriter {
        fn new() -> Self {
            Self {
                kvs: Vec::new(),
                tensors: Vec::new(),
            }
        }
        fn push_str(&mut self, k: &str, v: &str) {
            let mut b = Vec::new();
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
            self.kvs.push((k.to_string(), 8, b));
        }
        fn push_u32(&mut self, k: &str, v: u32) {
            self.kvs.push((k.to_string(), 4, v.to_le_bytes().to_vec()));
        }
        fn push_f32(&mut self, k: &str, v: f32) {
            self.kvs.push((k.to_string(), 6, v.to_le_bytes().to_vec()));
        }
        fn push_str_arr(&mut self, k: &str, vals: &[String]) {
            let mut b = Vec::new();
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for s in vals {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            }
            self.kvs.push((k.to_string(), 9, b));
        }
        fn push_tensor(&mut self, name: &str, dims: &[usize], ggml_type: u32, data: Vec<u8>) {
            self.tensors.push((
                name.to_string(),
                dims.iter().map(|&d| d as u64).collect(),
                ggml_type,
                data,
            ));
        }
        fn write_to(&self, path: &Path) {
            use std::io::Write;
            let mut hdr = Vec::new();
            hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
            hdr.extend_from_slice(&3u32.to_le_bytes());
            hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            hdr.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            for (k, vt, vb) in &self.kvs {
                hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
                hdr.extend_from_slice(k.as_bytes());
                hdr.extend_from_slice(&vt.to_le_bytes());
                hdr.extend_from_slice(vb);
            }
            let mut rel_off = 0u64;
            let mut offs = Vec::with_capacity(self.tensors.len());
            for (name, dims, tt, data) in &self.tensors {
                let aligned = rel_off.div_ceil(32) * 32;
                offs.push(aligned);
                hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
                hdr.extend_from_slice(name.as_bytes());
                hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    hdr.extend_from_slice(&d.to_le_bytes());
                }
                hdr.extend_from_slice(&tt.to_le_bytes());
                hdr.extend_from_slice(&aligned.to_le_bytes());
                rel_off = aligned + data.len() as u64;
            }
            let data_start = hdr.len().div_ceil(32) * 32;
            hdr.resize(data_start, 0);
            let mut f = File::create(path).unwrap();
            f.write_all(&hdr).unwrap();
            let mut written = 0u64;
            for ((_, _, _, data), &off) in self.tensors.iter().zip(offs.iter()) {
                if off > written {
                    let pad = vec![0u8; (off - written) as usize];
                    f.write_all(&pad).unwrap();
                    written = off;
                }
                f.write_all(data).unwrap();
                written += data.len() as u64;
            }
        }
    }

    fn make_f32_bytes(n: usize, val: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        let b = val.to_le_bytes();
        for _ in 0..n {
            out.extend_from_slice(&b);
        }
        out
    }

    fn make_q8_0_bytes(rows: usize, cols: usize, val: i8) -> Vec<u8> {
        let nb = (rows * cols) / 32;
        let mut out = Vec::with_capacity(nb * 34);
        let d = f32_to_f16(0.01).to_le_bytes();
        for _ in 0..nb {
            out.extend_from_slice(&d);
            out.extend_from_slice(&[val as u8; 32]);
        }
        out
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn loads_and_runs_qwen3_moe_gguf_on_metal4_gpu() {
        let path = std::env::temp_dir().join(format!("sinter_test_qwen3moe_{}.gguf", std::process::id()));
        let mut w = MiniGgufWriter::new();
        let (h, i_moe, e, nh, nkv, hd, v) = (256usize, 128usize, 8usize, 4usize, 2usize, 64usize, 256usize);
        w.push_str("general.architecture", "qwen3moe");
        w.push_u32("qwen3moe.block_count", 2);
        w.push_u32("qwen3moe.embedding_length", h as u32);
        w.push_u32("qwen3moe.expert_feed_forward_length", i_moe as u32);
        w.push_u32("qwen3moe.expert_count", e as u32);
        w.push_u32("qwen3moe.expert_used_count", 2);
        w.push_u32("qwen3moe.attention.head_count", nh as u32);
        w.push_u32("qwen3moe.attention.head_count_kv", nkv as u32);
        w.push_u32("qwen3moe.attention.key_length", hd as u32);
        w.push_f32("qwen3moe.rope.freq_base", 1_000_000.0);
        w.push_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        w.push_u32("tokenizer.ggml.eos_token_id", 2);
        let toks: Vec<String> = (0..v).map(|i| format!("tok{i}")).collect();
        w.push_str_arr("tokenizer.ggml.tokens", &toks);

        w.push_tensor("token_embd.weight", &[h, v], GGML_TYPE_Q8_0, make_q8_0_bytes(v, h, 2));
        w.push_tensor("output_norm.weight", &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
        w.push_tensor("output.weight", &[h, v], GGML_TYPE_Q8_0, make_q8_0_bytes(v, h, 1));
        for l in 0..2 {
            w.push_tensor(&format!("blk.{l}.attn_norm.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
            w.push_tensor(&format!("blk.{l}.ffn_norm.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
            w.push_tensor(&format!("blk.{l}.attn_q.weight"), &[h, nh * hd], GGML_TYPE_Q8_0, make_q8_0_bytes(nh * hd, h, 1));
            w.push_tensor(&format!("blk.{l}.attn_k.weight"), &[h, nkv * hd], GGML_TYPE_Q8_0, make_q8_0_bytes(nkv * hd, h, 1));
            w.push_tensor(&format!("blk.{l}.attn_v.weight"), &[h, nkv * hd], GGML_TYPE_Q8_0, make_q8_0_bytes(nkv * hd, h, 1));
            w.push_tensor(&format!("blk.{l}.attn_output.weight"), &[nh * hd, h], GGML_TYPE_Q8_0, make_q8_0_bytes(h, nh * hd, 1));
            w.push_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[hd], GGML_TYPE_F32, make_f32_bytes(hd, 1.0));
            w.push_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[hd], GGML_TYPE_F32, make_f32_bytes(hd, 1.0));
            w.push_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[h, e], GGML_TYPE_F32, make_f32_bytes(e * h, 0.05));
            w.push_tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[h, i_moe, e], GGML_TYPE_Q8_0, make_q8_0_bytes(e * i_moe, h, 1));
            w.push_tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[h, i_moe, e], GGML_TYPE_Q8_0, make_q8_0_bytes(e * i_moe, h, 1));
            w.push_tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[i_moe, h, e], GGML_TYPE_Q8_0, make_q8_0_bytes(e * h, i_moe, 1));
        }
        w.write_to(&path);

        let fam = crate::config::detect_model_family(&path).unwrap();
        assert!(matches!(fam, ModelFamily::StandardMoe(_)));

        let mut eng = crate::moe::MoeEngine::load(&path, 128).unwrap();
        let (tok0, val0) = eng.prefill_tokens(&[1, 3, 5], true).unwrap();
        assert!(val0.is_finite() && (tok0 as usize) < v, "bad prefill output: ({tok0}, {val0})");
        let (tok1, val1) = eng.step_decode(tok0).unwrap();
        assert!(val1.is_finite() && (tok1 as usize) < v, "bad decode output: ({tok1}, {val1})");

        let _ = std::fs::remove_file(&path);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn loads_and_runs_qwen35_hybrid_moe_gguf_on_metal4_gpu() {
        let path = std::env::temp_dir().join(format!("sinter_test_qwen35moe_{}.gguf", std::process::id()));
        let mut w = MiniGgufWriter::new();
        let (h, inter, e, v) = (2048usize, 512usize, 256usize, 256usize);
        w.push_str("general.architecture", "qwen35moe");
        w.push_u32("qwen35moe.block_count", 2);
        w.push_u32("qwen35moe.embedding_length", h as u32);
        w.push_u32("qwen35moe.expert_feed_forward_length", inter as u32);
        w.push_u32("qwen35moe.expert_shared_feed_forward_length", inter as u32);
        w.push_u32("qwen35moe.expert_count", e as u32);
        w.push_u32("qwen35moe.expert_used_count", 8);
        w.push_u32("qwen35moe.attention.head_count", 16);
        w.push_u32("qwen35moe.attention.head_count_kv", 2);
        w.push_u32("qwen35moe.attention.key_length", 256);
        w.push_u32("qwen35moe.rope.dimension_count", 64);
        w.push_f32("qwen35moe.rope.freq_base", 10_000_000.0);
        w.push_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
        w.push_u32("qwen35moe.full_attention_interval", 2);
        w.push_u32("qwen35moe.ssm.conv_kernel", 4);
        w.push_u32("qwen35moe.ssm.group_count", 16);
        w.push_u32("qwen35moe.ssm.inner_size", 4096);
        w.push_u32("qwen35moe.ssm.state_size", 128);
        w.push_u32("qwen35moe.ssm.time_step_rank", 32);
        w.push_u32("tokenizer.ggml.eos_token_id", 2);
        let toks: Vec<String> = (0..v).map(|i| format!("tok{i}")).collect();
        w.push_str_arr("tokenizer.ggml.tokens", &toks);

        let make_q4_0_bytes = |rows: usize, cols: usize| -> Vec<u8> {
            let nb = (rows * cols) / 32;
            let mut out = vec![0x88u8; nb * 18]; // nibbles=8 -> 0, plus d=0.01
            let d = f32_to_f16(0.01).to_le_bytes();
            for bi in 0..nb {
                out[bi * 18] = d[0];
                out[bi * 18 + 1] = d[1];
                out[bi * 18 + 2] = 0x99; // +1
            }
            out
        };

        w.push_tensor("token_embd.weight", &[h, v], GGML_TYPE_Q4_0, make_q4_0_bytes(v, h));
        w.push_tensor("output_norm.weight", &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
        w.push_tensor("output.weight", &[h, v], GGML_TYPE_Q4_0, make_q4_0_bytes(v, h));

        for l in 0..2 {
            w.push_tensor(&format!("blk.{l}.attn_norm.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
            w.push_tensor(&format!("blk.{l}.post_attention_norm.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
            if l == 0 {
                // DeltaNet linear layer
                w.push_tensor("blk.0.attn_qkv.weight", &[h, 8192], GGML_TYPE_Q4_0, make_q4_0_bytes(8192, h));
                w.push_tensor("blk.0.attn_gate.weight", &[h, 4096], GGML_TYPE_Q4_0, make_q4_0_bytes(4096, h));
                w.push_tensor("blk.0.ssm_alpha.weight", &[h, 32], GGML_TYPE_Q4_0, make_q4_0_bytes(32, h));
                w.push_tensor("blk.0.ssm_beta.weight", &[h, 32], GGML_TYPE_Q4_0, make_q4_0_bytes(32, h));
                w.push_tensor("blk.0.ssm_conv1d.weight", &[4, 8192], GGML_TYPE_F32, make_f32_bytes(4 * 8192, 0.25));
                w.push_tensor("blk.0.ssm_a", &[32], GGML_TYPE_F32, make_f32_bytes(32, -0.05));
                w.push_tensor("blk.0.ssm_dt.bias", &[32], GGML_TYPE_F32, make_f32_bytes(32, -2.0));
                w.push_tensor("blk.0.ssm_norm.weight", &[128], GGML_TYPE_F32, make_f32_bytes(128, 1.0));
                w.push_tensor("blk.0.ssm_out.weight", &[4096, h], GGML_TYPE_Q4_0, make_q4_0_bytes(h, 4096));
            } else {
                // Full GQA layer
                w.push_tensor("blk.1.attn_q.weight", &[h, 8192], GGML_TYPE_Q4_0, make_q4_0_bytes(8192, h));
                w.push_tensor("blk.1.attn_k.weight", &[h, 512], GGML_TYPE_Q4_0, make_q4_0_bytes(512, h));
                w.push_tensor("blk.1.attn_v.weight", &[h, 512], GGML_TYPE_Q4_0, make_q4_0_bytes(512, h));
                w.push_tensor("blk.1.attn_q_norm.weight", &[256], GGML_TYPE_F32, make_f32_bytes(256, 1.0));
                w.push_tensor("blk.1.attn_k_norm.weight", &[256], GGML_TYPE_F32, make_f32_bytes(256, 1.0));
                w.push_tensor("blk.1.attn_output.weight", &[4096, h], GGML_TYPE_Q4_0, make_q4_0_bytes(h, 4096));
            }
            w.push_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[h, e], GGML_TYPE_F32, make_f32_bytes(e * h, 0.01));
            w.push_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 0.01));
            w.push_tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[h, inter, e], GGML_TYPE_Q4_0, make_q4_0_bytes(e * inter, h));
            w.push_tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[h, inter, e], GGML_TYPE_Q4_0, make_q4_0_bytes(e * inter, h));
            w.push_tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[inter, h, e], GGML_TYPE_Q4_0, make_q4_0_bytes(e * h, inter));
            w.push_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[h, inter], GGML_TYPE_Q4_0, make_q4_0_bytes(inter, h));
            w.push_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[h, inter], GGML_TYPE_Q4_0, make_q4_0_bytes(inter, h));
            w.push_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[inter, h], GGML_TYPE_Q4_0, make_q4_0_bytes(h, inter));
        }
        w.write_to(&path);

        let fam = crate::config::detect_model_family(&path).unwrap();
        assert!(matches!(fam, ModelFamily::HybridMoe(_)));

        let mut eng = crate::model::Qwen36Engine::load(&path, 128).unwrap();
        let (tok0, val0) = eng.prefill_tokens(&[1, 3, 5], true).unwrap();
        assert!(val0.is_finite() && (tok0 as usize) < v, "bad hybrid prefill output: ({tok0}, {val0})");
        let (tok1, val1) = eng.step_decode(tok0).unwrap();
        assert!(val1.is_finite() && (tok1 as usize) < v, "bad hybrid decode output: ({tok1}, {val1})");
        let (tok2, val2) = eng.step_decode(tok1).unwrap();
        assert!(val2.is_finite() && (tok2 as usize) < v, "bad hybrid decode step 2: ({tok2}, {val2})");

        // Second independent sequence baseline
        eng.reset_state();
        let (b0, _) = eng.prefill_tokens(&[2, 4, 6, 8, 10], true).unwrap();
        let (b1, _) = eng.step_decode(b0).unwrap();
        let (b2, _) = eng.step_decode(b1).unwrap();

        // Single-pass GPU-batched multi-slot parity across both independent sequences!
        eng.reset_slot(0).unwrap();
        eng.reset_slot(1).unwrap();
        let (ma0, _) = eng.prefill_tokens_slot(0, &[1, 3, 5], true).unwrap();
        let (mb0, _) = eng.prefill_tokens_slot(1, &[2, 4, 6, 8, 10], true).unwrap();
        assert_eq!(ma0, tok0);
        assert_eq!(mb0, b0);
        let r1 = eng.step_decode_multi_slot(&[(0, ma0), (1, mb0)]).unwrap();
        assert_eq!(r1[0].0, tok1, "Qwen3.6 multi-slot 0 step 1 mismatch");
        assert_eq!(r1[1].0, b1, "Qwen3.6 multi-slot 1 step 1 mismatch");
        let r2 = eng.step_decode_multi_slot(&[(0, r1[0].0), (1, r1[1].0)]).unwrap();
        assert_eq!(r2[0].0, tok2, "Qwen3.6 multi-slot 0 step 2 mismatch");
        assert_eq!(r2[1].0, b2, "Qwen3.6 multi-slot 1 step 2 mismatch");

        // Universal --kv-int8 verification on Qwen3.6 (prefill + persistent decode + snapshot/restore + multi-slot)
        let mut eng8 = crate::model::Qwen36Engine::load_with_kv_int8(&path, 128, false, true).unwrap();
        let (q8_t0, q8_v0) = eng8.prefill_tokens(&[1, 3, 5], true).unwrap();
        assert!(q8_v0.is_finite() && (q8_t0 as usize) < v);
        assert_eq!(q8_t0, tok0, "Qwen3.6 kv_int8 prefill argmax mismatch");
        let snap8 = eng8.snapshot_state(vec![1, 3, 5]).unwrap();
        let (q8_t1, _) = eng8.step_decode(q8_t0).unwrap();
        assert_eq!(q8_t1, tok1, "Qwen3.6 kv_int8 decode step 1 argmax mismatch");
        eng8.restore_state(&snap8);
        let (q8_t1_r, _) = eng8.step_decode(q8_t0).unwrap();
        assert_eq!(q8_t1_r, q8_t1, "Qwen3.6 kv_int8 restore mismatch");
        eng8.reset_slot(0).unwrap();
        eng8.reset_slot(1).unwrap();
        let (q8_ma0, _) = eng8.prefill_tokens_slot(0, &[1, 3, 5], true).unwrap();
        let (q8_mb0, _) = eng8.prefill_tokens_slot(1, &[2, 4, 6, 8, 10], true).unwrap();
        let q8_r1 = eng8.step_decode_multi_slot(&[(0, q8_ma0), (1, q8_mb0)]).unwrap();
        assert_eq!(q8_r1[0].0, q8_t1, "Qwen3.6 kv_int8 multi-slot 0 mismatch");
        assert!(q8_r1[1].1.is_finite());

        // Universal --kv-q4 verification on Qwen3.6 (prefill + persistent decode + snapshot/restore + multi-slot)
        let mut eng4 = crate::model::Qwen36Engine::load_with_kv_mode(&path, 128, false, false, true).unwrap();
        let (q4_t0, q4_v0) = eng4.prefill_tokens(&[1, 3, 5], true).unwrap();
        assert!(q4_v0.is_finite() && (q4_t0 as usize) < v);
        let snap4 = eng4.snapshot_state(vec![1, 3, 5]).unwrap();
        let (q4_t1, q4_v1) = eng4.step_decode(q4_t0).unwrap();
        assert!(q4_v1.is_finite() && (q4_t1 as usize) < v);
        eng4.restore_state(&snap4);
        let (q4_t1_r, _) = eng4.step_decode(q4_t0).unwrap();
        assert_eq!(q4_t1_r, q4_t1, "Qwen3.6 kv_q4 restore mismatch");
        eng4.reset_slot(0).unwrap();
        eng4.reset_slot(1).unwrap();
        let (q4_ma0, _) = eng4.prefill_tokens_slot(0, &[1, 3, 5], true).unwrap();
        let (q4_mb0, _) = eng4.prefill_tokens_slot(1, &[2, 4, 6, 8, 10], true).unwrap();
        let q4_r1 = eng4.step_decode_multi_slot(&[(0, q4_ma0), (1, q4_mb0)]).unwrap();
        assert_eq!(q4_r1[0].0, q4_t1, "Qwen3.6 kv_q4 multi-slot 0 mismatch");
        assert!(q4_r1[1].1.is_finite());

        let _ = std::fs::remove_file(&path);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn dense_multi_slot_decode_matches_sequential_b1() {
        let path = std::env::temp_dir().join(format!("sinter_test_dense_multislot_{}.gguf", std::process::id()));
        let mut w = MiniGgufWriter::new();
        let (h, inter, nh, nkv, hd, v) = (128usize, 256usize, 2usize, 1usize, 64usize, 128usize);
        w.push_str("general.architecture", "qwen3");
        w.push_u32("qwen3.block_count", 2);
        w.push_u32("qwen3.embedding_length", h as u32);
        w.push_u32("qwen3.feed_forward_length", inter as u32);
        w.push_u32("qwen3.attention.head_count", nh as u32);
        w.push_u32("qwen3.attention.head_count_kv", nkv as u32);
        w.push_u32("qwen3.attention.key_length", hd as u32);
        w.push_f32("qwen3.rope.freq_base", 10_000.0);
        w.push_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        w.push_u32("tokenizer.ggml.eos_token_id", 2);
        let toks: Vec<String> = (0..v).map(|i| format!("t{i}")).collect();
        w.push_str_arr("tokenizer.ggml.tokens", &toks);

        let make_q4_mat = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let nb = (rows * cols) / 32;
            let mut out = vec![0u8; nb * 18];
            let mut s = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            for bi in 0..nb {
                let d = f32_to_f16(0.05).to_le_bytes();
                out[bi * 18] = d[0];
                out[bi * 18 + 1] = d[1];
                for j in 0..16 {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    out[bi * 18 + 2 + j] = ((s >> 24) & 0xFF) as u8;
                }
            }
            out
        };
        let make_f32_bytes = |n: usize, val: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };

        w.push_tensor("token_embd.weight", &[h, v], GGML_TYPE_Q4_0, make_q4_mat(v, h, 1));
        w.push_tensor("output_norm.weight", &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
        w.push_tensor("output.weight", &[h, v], GGML_TYPE_Q4_0, make_q4_mat(v, h, 2));
        for l in 0..2 {
            let b = (l as u32 + 1) * 17;
            w.push_tensor(&format!("blk.{l}.attn_norm.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
            w.push_tensor(&format!("blk.{l}.ffn_norm.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
            w.push_tensor(&format!("blk.{l}.attn_q.weight"), &[h, nh * hd], GGML_TYPE_Q4_0, make_q4_mat(nh * hd, h, b + 1));
            w.push_tensor(&format!("blk.{l}.attn_k.weight"), &[h, nkv * hd], GGML_TYPE_Q4_0, make_q4_mat(nkv * hd, h, b + 2));
            w.push_tensor(&format!("blk.{l}.attn_v.weight"), &[h, nkv * hd], GGML_TYPE_Q4_0, make_q4_mat(nkv * hd, h, b + 3));
            w.push_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[hd], GGML_TYPE_F32, make_f32_bytes(hd, 1.0));
            w.push_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[hd], GGML_TYPE_F32, make_f32_bytes(hd, 1.0));
            w.push_tensor(&format!("blk.{l}.attn_output.weight"), &[nh * hd, h], GGML_TYPE_Q4_0, make_q4_mat(h, nh * hd, b + 4));
            w.push_tensor(&format!("blk.{l}.ffn_gate.weight"), &[h, inter], GGML_TYPE_Q4_0, make_q4_mat(inter, h, b + 5));
            w.push_tensor(&format!("blk.{l}.ffn_up.weight"), &[h, inter], GGML_TYPE_Q4_0, make_q4_mat(inter, h, b + 6));
            w.push_tensor(&format!("blk.{l}.ffn_down.weight"), &[inter, h], GGML_TYPE_Q4_0, make_q4_mat(h, inter, b + 7));
        }
        w.write_to(&path);

        let mut eng = crate::dense::DenseEngine::load(&path, 64).unwrap();
        eng.reset_state();
        let (a0, _) = eng.prefill_tokens(&[3, 7, 11], true).unwrap();
        let (a1, _) = eng.step_decode(a0).unwrap();
        let (a2, _) = eng.step_decode(a1).unwrap();

        eng.reset_state();
        let (b0, _) = eng.prefill_tokens(&[5, 9, 13, 17, 21], true).unwrap();
        let (b1, _) = eng.step_decode(b0).unwrap();
        let (b2, _) = eng.step_decode(b1).unwrap();

        eng.reset_slot(0);
        eng.reset_slot(1);
        let (ma0, _) = eng.prefill_tokens_slot(0, &[3, 7, 11], true).unwrap();
        let (mb0, _) = eng.prefill_tokens_slot(1, &[5, 9, 13, 17, 21], true).unwrap();
        assert_eq!(ma0, a0);
        assert_eq!(mb0, b0);

        let r1 = eng.step_decode_multi_slot(&[(0, ma0), (1, mb0)]).unwrap();
        assert_eq!(r1[0].0, a1, "slot 0 step 1 mismatch");
        assert_eq!(r1[1].0, b1, "slot 1 step 1 mismatch");

        let r2 = eng.step_decode_multi_slot(&[(0, r1[0].0), (1, r1[1].0)]).unwrap();
        assert_eq!(r2[0].0, a2, "slot 0 step 2 mismatch");
        assert_eq!(r2[1].0, b2, "slot 1 step 2 mismatch");

        // Verify full B=8 continuous batching (exercises MMA + multi-slot GQA path for B=5..8)
        let prompts: Vec<Vec<u32>> = (0..8u32)
            .map(|s| vec![1 + s * 3, 2 + s * 5, 3 + s * 7])
            .collect();
        let mut seq_ref = Vec::with_capacity(8);
        for p in &prompts {
            eng.reset_state();
            let (t0, _) = eng.prefill_tokens(p, true).unwrap();
            let (t1, _) = eng.step_decode(t0).unwrap();
            let (t2, _) = eng.step_decode(t1).unwrap();
            seq_ref.push((t0, t1, t2));
        }
        let mut active1 = Vec::with_capacity(8);
        for (slot, p) in prompts.iter().enumerate() {
            eng.reset_slot(slot);
            let (m0, _) = eng.prefill_tokens_slot(slot, p, true).unwrap();
            assert_eq!(m0, seq_ref[slot].0, "Dense B=8 slot {slot} prefill mismatch");
            active1.push((slot, m0));
        }
        let mr1 = eng.step_decode_multi_slot(&active1).unwrap();
        let mut active2 = Vec::with_capacity(8);
        for slot in 0..8 {
            assert_eq!(mr1[slot].0, seq_ref[slot].1, "Dense B=8 slot {slot} step 1 mismatch");
            active2.push((slot, mr1[slot].0));
        }
        let mr2 = eng.step_decode_multi_slot(&active2).unwrap();
        for slot in 0..8 {
            assert_eq!(mr2[slot].0, seq_ref[slot].2, "Dense B=8 slot {slot} step 2 mismatch");
        }

        // Verify universal --kv-int8 on Dense (prefill + B=1 + snapshot/restore + B=8 multi-slot)
        let mut eng8 = crate::dense::DenseEngine::load_with_kv_int8(&path, 64, true).unwrap();
        let mut q8_ref = Vec::with_capacity(8);
        for p in &prompts {
            eng8.reset_state();
            let (t0, _) = eng8.prefill_tokens(p, true).unwrap();
            let snap = eng8.snapshot_state(p.clone());
            let (t1, _) = eng8.step_decode(t0).unwrap();
            eng8.restore_state(&snap);
            let (t1_r, _) = eng8.step_decode(t0).unwrap();
            assert_eq!(t1_r, t1, "Dense kv_int8 snapshot/restore mismatch");
            q8_ref.push((t0, t1));
        }
        let mut q8_act = Vec::with_capacity(8);
        for (slot, p) in prompts.iter().enumerate() {
            eng8.reset_slot(slot);
            let (m0, _) = eng8.prefill_tokens_slot(slot, p, true).unwrap();
            assert_eq!(m0, q8_ref[slot].0);
            q8_act.push((slot, m0));
        }
        let q8_mr1 = eng8.step_decode_multi_slot(&q8_act).unwrap();
        for slot in 0..8 {
            assert_eq!(q8_mr1[slot].0, q8_ref[slot].1, "Dense kv_int8 B=8 slot {slot} mismatch");
        }

        // Verify universal --kv-q4 on Dense (prefill + B=1 + snapshot/restore + B=8 multi-slot)
        let mut eng4 = crate::dense::DenseEngine::load_with_kv_mode(&path, 64, false, true).unwrap();
        let mut q4_ref = Vec::with_capacity(8);
        for p in &prompts {
            eng4.reset_state();
            let (t0, v0) = eng4.prefill_tokens(p, true).unwrap();
            assert!(v0.is_finite());
            let snap = eng4.snapshot_state(p.clone());
            let (t1, v1) = eng4.step_decode(t0).unwrap();
            assert!(v1.is_finite());
            eng4.restore_state(&snap);
            let (t1_r, _) = eng4.step_decode(t0).unwrap();
            assert_eq!(t1_r, t1, "Dense kv_q4 snapshot/restore mismatch");
            q4_ref.push((t0, t1));
        }
        let mut q4_act = Vec::with_capacity(8);
        for (slot, p) in prompts.iter().enumerate() {
            eng4.reset_slot(slot);
            let (m0, _) = eng4.prefill_tokens_slot(slot, p, true).unwrap();
            assert_eq!(m0, q4_ref[slot].0);
            q4_act.push((slot, m0));
        }
        let q4_mr1 = eng4.step_decode_multi_slot(&q4_act).unwrap();
        for slot in 0..8 {
            assert_eq!(q4_mr1[slot].0, q4_ref[slot].1, "Dense kv_q4 B=8 slot {slot} mismatch");
        }

        let _ = std::fs::remove_file(&path);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn loads_and_runs_q8_standard_moe_gguf_and_multi_slot_on_metal4_gpu() {
        let path = std::env::temp_dir().join(format!("sinter_test_q8_moe_ms_{}.gguf", std::process::id()));
        let mut w = MiniGgufWriter::new();
        let (h, inter, nh, nkv, hd, e, v) = (128usize, 64usize, 2usize, 1usize, 64usize, 4usize, 128usize);
        w.push_str("general.architecture", "qwen3moe");
        w.push_u32("qwen3moe.block_count", 2);
        w.push_u32("qwen3moe.embedding_length", h as u32);
        w.push_u32("qwen3moe.expert_feed_forward_length", inter as u32);
        w.push_u32("qwen3moe.attention.head_count", nh as u32);
        w.push_u32("qwen3moe.attention.head_count_kv", nkv as u32);
        w.push_u32("qwen3moe.attention.key_length", hd as u32);
        w.push_u32("qwen3moe.expert_count", e as u32);
        w.push_u32("qwen3moe.expert_used_count", 2);
        w.push_f32("qwen3moe.rope.freq_base", 10_000.0);
        w.push_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        w.push_u32("tokenizer.ggml.eos_token_id", 2);
        let toks: Vec<String> = (0..v).map(|i| format!("t{i}")).collect();
        w.push_str_arr("tokenizer.ggml.tokens", &toks);

        let make_q8_mat = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let nb = (rows * cols) / 32;
            let mut out = vec![0u8; nb * 34];
            let mut s = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            for bi in 0..nb {
                let d = f32_to_f16(0.015).to_le_bytes();
                out[bi * 34] = d[0];
                out[bi * 34 + 1] = d[1];
                for j in 0..32 {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    out[bi * 34 + 2 + j] = ((s >> 24) as i8 / 2) as u8;
                }
            }
            out
        };
        let make_f32_bytes = |n: usize, val: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };

        w.push_tensor("token_embd.weight", &[h, v], GGML_TYPE_Q8_0, make_q8_mat(v, h, 1));
        w.push_tensor("output_norm.weight", &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
        w.push_tensor("output.weight", &[h, v], GGML_TYPE_Q8_0, make_q8_mat(v, h, 2));
        for l in 0..2 {
            let b = (l as u32 + 1) * 31;
            w.push_tensor(&format!("blk.{l}.attn_norm.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
            w.push_tensor(&format!("blk.{l}.ffn_norm.weight"), &[h], GGML_TYPE_F32, make_f32_bytes(h, 1.0));
            w.push_tensor(&format!("blk.{l}.attn_q.weight"), &[h, nh * hd], GGML_TYPE_Q8_0, make_q8_mat(nh * hd, h, b + 1));
            w.push_tensor(&format!("blk.{l}.attn_k.weight"), &[h, nkv * hd], GGML_TYPE_Q8_0, make_q8_mat(nkv * hd, h, b + 2));
            w.push_tensor(&format!("blk.{l}.attn_v.weight"), &[h, nkv * hd], GGML_TYPE_Q8_0, make_q8_mat(nkv * hd, h, b + 3));
            w.push_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[hd], GGML_TYPE_F32, make_f32_bytes(hd, 1.0));
            w.push_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[hd], GGML_TYPE_F32, make_f32_bytes(hd, 1.0));
            w.push_tensor(&format!("blk.{l}.attn_output.weight"), &[nh * hd, h], GGML_TYPE_Q8_0, make_q8_mat(h, nh * hd, b + 4));
            w.push_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[h, e], GGML_TYPE_F32, make_f32_bytes(e * h, 0.02));
            w.push_tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[h, inter, e], GGML_TYPE_Q8_0, make_q8_mat(e * inter, h, b + 5));
            w.push_tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[h, inter, e], GGML_TYPE_Q8_0, make_q8_mat(e * inter, h, b + 6));
            w.push_tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[inter, h, e], GGML_TYPE_Q8_0, make_q8_mat(e * h, inter, b + 7));
        }
        w.write_to(&path);

        let gf = GgufFile::open(&path).unwrap();
        let cfg = gf.to_standard_moe_config().unwrap();
        assert_eq!(cfg.quant_bits, 8, "Q8_0 MoE GGUF must select native 8-bit kernel");

        let mut eng = crate::moe::MoeEngine::load(&path, 64).unwrap();
        eng.reset_state();
        let (a0, _) = eng.prefill_tokens(&[3, 7, 11], true).unwrap();
        let (a1, _) = eng.step_decode(a0).unwrap();
        let (a2, _) = eng.step_decode(a1).unwrap();

        eng.reset_state();
        let (b0, _) = eng.prefill_tokens(&[5, 9, 13, 17, 21], true).unwrap();
        let (b1, _) = eng.step_decode(b0).unwrap();
        let (b2, _) = eng.step_decode(b1).unwrap();

        eng.reset_slot(0);
        eng.reset_slot(1);
        let (ma0, _) = eng.prefill_tokens_slot(0, &[3, 7, 11], true).unwrap();
        let (mb0, _) = eng.prefill_tokens_slot(1, &[5, 9, 13, 17, 21], true).unwrap();
        assert_eq!(ma0, a0);
        assert_eq!(mb0, b0);

        let r1 = eng.step_decode_multi_slot(&[(0, ma0), (1, mb0)]).unwrap();
        assert_eq!(r1[0].0, a1, "MoE Q8 slot 0 step 1 mismatch");
        assert_eq!(r1[1].0, b1, "MoE Q8 slot 1 step 1 mismatch");

        let r2 = eng.step_decode_multi_slot(&[(0, r1[0].0), (1, r1[1].0)]).unwrap();
        assert_eq!(r2[0].0, a2, "MoE Q8 slot 0 step 2 mismatch");
        assert_eq!(r2[1].0, b2, "MoE Q8 slot 1 step 2 mismatch");

        // Verify full B=8 continuous batching + universal --kv-int8 on Standard MoE
        let prompts: Vec<Vec<u32>> = (0..8u32)
            .map(|s| vec![2 + s * 3, 4 + s * 5, 6 + s * 7])
            .collect();
        let mut eng8 = crate::moe::MoeEngine::load_with_kv_int8(&path, 64, true).unwrap();
        let mut ref8 = Vec::with_capacity(8);
        for p in &prompts {
            eng8.reset_state();
            let (t0, _) = eng8.prefill_tokens(p, true).unwrap();
            let snap = eng8.snapshot_state(p.clone());
            let (t1, _) = eng8.step_decode(t0).unwrap();
            eng8.restore_state(&snap);
            let (t1_r, _) = eng8.step_decode(t0).unwrap();
            assert_eq!(t1_r, t1, "MoE kv_int8 snapshot/restore mismatch");
            ref8.push((t0, t1));
        }
        let mut act8 = Vec::with_capacity(8);
        for (slot, p) in prompts.iter().enumerate() {
            eng8.reset_slot(slot);
            let (m0, _) = eng8.prefill_tokens_slot(slot, p, true).unwrap();
            assert_eq!(m0, ref8[slot].0);
            act8.push((slot, m0));
        }
        let mr8 = eng8.step_decode_multi_slot(&act8).unwrap();
        for slot in 0..8 {
            assert_eq!(mr8[slot].0, ref8[slot].1, "MoE kv_int8 B=8 slot {slot} mismatch");
        }

        // Verify full B=8 continuous batching + universal --kv-q4 on Standard MoE
        let mut eng4 = crate::moe::MoeEngine::load_with_kv_mode(&path, 64, false, true).unwrap();
        let mut ref4 = Vec::with_capacity(8);
        for p in &prompts {
            eng4.reset_state();
            let (t0, v0) = eng4.prefill_tokens(p, true).unwrap();
            assert!(v0.is_finite());
            let snap = eng4.snapshot_state(p.clone());
            let (t1, v1) = eng4.step_decode(t0).unwrap();
            assert!(v1.is_finite());
            eng4.restore_state(&snap);
            let (t1_r, _) = eng4.step_decode(t0).unwrap();
            assert_eq!(t1_r, t1, "MoE kv_q4 snapshot/restore mismatch");
            ref4.push((t0, t1));
        }
        let mut act4 = Vec::with_capacity(8);
        for (slot, p) in prompts.iter().enumerate() {
            eng4.reset_slot(slot);
            let (m0, _) = eng4.prefill_tokens_slot(slot, p, true).unwrap();
            assert_eq!(m0, ref4[slot].0);
            act4.push((slot, m0));
        }
        let mr4 = eng4.step_decode_multi_slot(&act4).unwrap();
        for slot in 0..8 {
            assert_eq!(mr4[slot].0, ref4[slot].1, "MoE kv_q4 B=8 slot {slot} mismatch");
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ggml_q5_0_q5_1_dequant_packed_q5_and_qwen4exp_config_parse() {
        // 1. Q5_0 block: d=0.5, qh=0xFFFF0000 (hi bits 0 for 0..16, 1 for 16..32), qs all 0x25 -> lo=5-16=-11, hi=(2+16)-16=+2
        let mut q5_0 = [0u8; 22];
        q5_0[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q5_0[2..6].copy_from_slice(&0xFFFF_0000u32.to_le_bytes());
        for b in &mut q5_0[6..22] {
            *b = 5u8 | (2u8 << 4);
        }
        let mut out32 = [0.0f32; 32];
        dequant_row_f32(GGML_TYPE_Q5_0, &q5_0, &mut out32).unwrap();
        for j in 0..16 {
            assert!((out32[j] - (-5.5)).abs() < 1e-4, "Q5_0 lo[{j}]={}", out32[j]);
            assert!((out32[j + 16] - 1.0).abs() < 1e-4, "Q5_0 hi[{j}]={}", out32[j + 16]);
        }

        // 2. Q5_1 block: d=0.25, m=1.0, qh=0x0000FFFF (hi bit 1 for 0..16, 0 for 16..32), qs all 0x34 -> lo=(4+16)*0.25+1=6.0, hi=3*0.25+1=1.75
        let mut q5_1 = [0u8; 24];
        q5_1[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q5_1[2..4].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        q5_1[4..8].copy_from_slice(&0x0000_FFFFu32.to_le_bytes());
        for b in &mut q5_1[8..24] {
            *b = 4u8 | (3u8 << 4);
        }
        dequant_row_f32(GGML_TYPE_Q5_1, &q5_1, &mut out32).unwrap();
        for j in 0..16 {
            assert!((out32[j] - 6.0).abs() < 1e-4);
            assert!((out32[j + 16] - 1.75).abs() < 1e-4);
        }

        // 3. Packed Q5 BF16 roundtrip check (64 elements, 44 bytes)
        let mut row64 = [0.0f32; 64];
        for i in 0..64 {
            row64[i] = (i as f32 - 31.5) * 0.08;
        }
        let mut packed5 = [0u8; 44];
        quantize_row_to_packed_q5_bf16(&row64, &mut packed5);
        let s = f32::from_bits((u16::from_le_bytes([packed5[0], packed5[1]]) as u32) << 16);
        let b = f32::from_bits((u16::from_le_bytes([packed5[2], packed5[3]]) as u32) << 16);
        let mut max_err = 0.0f32;
        for i in 0..64 {
            let bit = i * 5;
            let wi = bit >> 5;
            let sh = bit & 31;
            let w0 = u32::from_le_bytes(packed5[4 + wi * 4..8 + wi * 4].try_into().unwrap());
            let mut v = w0 >> sh;
            if sh + 5 > 32 {
                let w1 = u32::from_le_bytes(packed5[8 + wi * 4..12 + wi * 4].try_into().unwrap());
                v |= w1 << (32 - sh);
            }
            let got = ((v & 31) as f32).mul_add(s, b);
            max_err = max_err.max((got - row64[i]).abs());
        }
        assert!(max_err < 0.12, "packed Q5 roundtrip error too high: {max_err}");

        // 4. Synthetic `qwen4exp` GGUF header metadata -> Qwen4Config mixed precision detection + shader compile
        let path = std::env::temp_dir().join(format!("sinter_test_qwen4exp_{}.gguf", std::process::id()));
        let mut w = MiniGgufWriter::new();
        w.push_str("general.architecture", "qwen4exp");
        w.push_u32("qwen4exp.block_count", 40);
        w.push_u32("qwen4exp.embedding_length", 2048);
        w.push_u32("qwen4exp.attention.head_count", 16);
        w.push_u32("qwen4exp.attention.head_count_kv", 2);
        w.push_u32("qwen4exp.attention.key_length", 256);
        w.push_u32("qwen4exp.expert_count", 256);
        w.push_u32("qwen4exp.expert_used_count", 8);
        w.push_u32("qwen4exp.expert_feed_forward_length", 512);
        w.push_u32("qwen4exp.expert_shared_feed_forward_length", 512);
        w.push_u32("qwen4exp.ssm.conv_kernel", 4);
        w.push_u32("qwen4exp.ssm.state_size", 128);
        w.push_u32("qwen4exp.ssm.group_count", 16);
        w.push_u32("qwen4exp.ssm.time_step_rank", 32);
        w.push_u32("qwen4exp.ssm.inner_size", 4096);
        w.push_u32("qwen4exp.full_attention_interval", 4);
        w.push_u32("qwen4exp.rope.dimension_count", 64);
        w.push_f32("qwen4exp.rope.freq_base", 10_000_000.0);
        w.push_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        w.push_u32("qwen4exp.hyper_connection.count", 4);
        w.push_u32("qwen4exp.hyper_connection.low_rank", 256);
        w.push_u32("qwen4exp.attention.indexer.head_count", 4);
        w.push_u32("qwen4exp.attention.indexer.key_length", 128);
        w.push_u32("qwen4exp.attention.indexer.top_k", 2048);
        w.push_u32("qwen4exp.ple.ngram_size", 3);
        w.push_u32("qwen4exp.ple.heads_per_ngram", 8);
        w.push_u32("qwen4exp.ple.conv_kernel", 4);
        w.push_u32("qwen4exp.ple.eos_token_id", 248044);
        w.push_u32("qwen4exp.embedding_length_per_layer_input", 128);
        w.push_u32("tokenizer.ggml.eos_token_id", 248046);
        w.push_tensor("token_embd.weight", &[2048, 256], GGML_TYPE_Q4_K, vec![0u8; 256 * 8 * 144]);
        w.push_tensor("output.weight", &[2048, 256], GGML_TYPE_Q6_K, vec![0u8; 256 * 8 * 210]);
        w.push_tensor("blk.0.attn_qkv_gate.weight", &[2048, 64], GGML_TYPE_Q6_K, vec![0u8; 64 * 8 * 210]);
        w.push_tensor("blk.0.ffn_gate_exps.weight", &[2048, 64, 1], GGML_TYPE_Q4_K, vec![0u8; 64 * 8 * 144]);
        w.push_tensor("blk.0.ffn_down_exps.weight", &[512, 64, 1], GGML_TYPE_Q5_K, vec![0u8; 64 * 2 * 176]);
        w.write_to(&path);

        let gf = GgufFile::open(&path).unwrap();
        let fam = gf.detect_model_family().unwrap();
        let ModelFamily::Qwen4Moe(cfg) = fam else {
            panic!("expected ModelFamily::Qwen4Moe");
        };
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.non_expert_bits, 8);
        assert_eq!(cfg.expert_gu_bits, 4);
        assert_eq!(cfg.expert_down_bits, 5);
        assert!(gf.detect_thinking_default(ChatFormat::QwenChatMl));

        #[cfg(target_os = "macos")]
        {
            let ctx = crate::metal4::Metal4Context::new().expect("Metal4Context");
            let full_src = format!("{}{}", cfg.shader_header(), include_str!("../shaders/qwen4.metal"));
            ctx.compile_library(&full_src)
                .expect("compile qwen4.metal for 8/4/5 mixed qwen4exp GGUF");
        }

        let _ = std::fs::remove_file(&path);
    }
}
