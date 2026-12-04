use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::config::{DenseConfig, Llama3RopeScaling};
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
        GGML_TYPE_Q8_0 => Ok((32, 34)),
        GGML_TYPE_Q4_K => Ok((256, 144)),
        GGML_TYPE_Q5_K => Ok((256, 176)),
        GGML_TYPE_Q6_K => Ok((256, 210)),
        other => Err(format!(
            "Unsupported GGML tensor type {other} (supported: F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K)"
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
        matches!(self.arch(), "llama" | "mistral")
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
            quant_bits: 4,
            quant_group_size: 64,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn detect_chat_format(&self) -> ChatFormat {
        if let Some(tpl) = self.meta_str("tokenizer.chat_template") {
            if tpl.contains("<|start_header_id|>") {
                return ChatFormat::Llama3;
            }
            if tpl.contains("<|im_start|>") {
                return ChatFormat::QwenChatMl;
            }
        }
        match self.arch() {
            "llama" => ChatFormat::Llama3,
            _ => ChatFormat::QwenChatMl,
        }
    }

    pub fn detect_thinking_default(&self, chat_format: ChatFormat) -> bool {
        if chat_format != ChatFormat::QwenChatMl {
            return false;
        }
        if let Some(tpl) = self.meta_str("tokenizer.chat_template") {
            if !tpl.trim().is_empty() {
                return tpl.contains("<think>");
            }
        }
        self.arch() == "qwen3"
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
}
