//! Native Apple Silicon Metal 4 Qwen3-ASR (`0.6B` & `1.7B`) dictation sidecar engine.
//!
//! Architecture (verified against `Qwen/Qwen3-ASR-0.6B`, `Qwen/Qwen3-ASR-1.7B`, and
//! `QwenLM/Qwen3-ASR` `modeling_qwen3_asr.py`):
//! - Audio Encoder (`thinker.audio_tower`):
//!   - 3x `Conv2d(k=3, s=2, p=1)` + exact GELU stem (`1 -> 480 -> 480 -> 480`) in FP16 (~8.3 MB)
//!   - `conv_out` (`7680 -> d_model`, no bias) in packed Q4
//!   - Per-chunk sinusoidal positional embedding added before unpadding valid frames
//!   - 18 (0.6B) or 24 (1.7B) pre-LN Transformer blocks (`d_model=896/1024`, `heads=14/16`, `hd=64`,
//!     windowed bidirectional Flash SDPA over `cu_seqlens` windows, exact GELU FFN) in packed Q4
//!   - `ln_post` -> `proj1` + exact GELU -> `proj2` (`output_dim = 1024/2048` FP32)
//! - Text Decoder (`thinker.model`):
//!   - Standard Qwen3 decoder (`28` layers, `qk_norm`, GQA `16/8`, `hd=128`, `rope_theta=1e6`,
//!     tied `embed_tokens`/`lm_head`) executed via Sinter's persistent Metal 4 `DenseEngine`
//!     with 4-bit weights, bounded `max_seq <= 2048` INT8 KV cache, and optional FP32-fused
//!     `--dictation-lora` adapter support.
//! - Total pinned footprint stays strictly under `1.5 GB` (`~590 MB` for 0.6B, `~1.30 GB` for 1.7B)
//!   with zero interference with the primary chat LLM.

use std::path::Path;
#[cfg(target_os = "macos")]
use std::collections::{BTreeSet, HashMap};
#[cfg(target_os = "macos")]
use std::fs::File;
#[cfg(target_os = "macos")]
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::audio::{feat_extract_output_len, LogMelConfig};
use crate::config::DenseConfig;
use crate::tokenizer::QwenTokenizer;

#[cfg(target_os = "macos")]
use objc2::rc::Retained;
#[cfg(target_os = "macos")]
use objc2::runtime::ProtocolObject;
#[cfg(target_os = "macos")]
use objc2_metal::{MTLBuffer, MTLComputePipelineState};

#[cfg(target_os = "macos")]
use crate::audio::{split_audio_into_chunks, LogMelExtractor, MelSpectrogram, DEFAULT_MAX_CHUNK_SECS};
#[cfg(target_os = "macos")]
use crate::dense::{DenseEngine, DenseWeights};
#[cfg(target_os = "macos")]
use crate::lora::LoraAdapter;
#[cfg(target_os = "macos")]
use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, Metal4Context};

#[cfg(target_os = "macos")]
const AUDIO_ASR_SHADER: &str = include_str!("../shaders/audio_asr.metal");
#[cfg(target_os = "macos")]
const PACK_SHADER: &str = include_str!("../shaders/pack.metal");

/// Hard upper residency budget for the always-warm dictation sidecar (`1.5 GB`).
pub const MAX_DICTATION_RESIDENT_BYTES: u64 = 1_500_000_000;
/// Bounded KV cache sequence length for dictation (covers >30s audio + prompt + full transcript).
pub const DEFAULT_DICTATION_MAX_SEQ: usize = 2048;
/// Default maximum new tokens generated per audio chunk.
pub const DEFAULT_ASR_MAX_NEW_TOKENS: usize = 512;

/// Canonical language names supported by Qwen3-ASR.
pub const QWEN3_ASR_SUPPORTED_LANGUAGES: &[&str] = &[
    "Chinese",
    "English",
    "Cantonese",
    "Arabic",
    "German",
    "French",
    "Spanish",
    "Portuguese",
    "Indonesian",
    "Italian",
    "Korean",
    "Russian",
    "Thai",
    "Vietnamese",
    "Japanese",
    "Turkish",
    "Hindi",
    "Malay",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Polish",
    "Czech",
    "Filipino",
    "Persian",
    "Greek",
    "Romanian",
    "Hungarian",
    "Macedonian",
];

/// Dictation conditioning mode (`dictate` cleans speech into formatted text; `verbatim` transcribes literally).
// universal-law:stateless(immutable dictation mode request enum)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DictationMode {
    #[default]
    Verbatim,
    Dictate,
}

impl DictationMode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "dictate" | "dictation" | "clean" | "polish" => Self::Dictate,
            _ => Self::Verbatim,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dictate => "dictate",
            Self::Verbatim => "verbatim",
        }
    }
}

/// Prompt conditioning options for a transcription / dictation request.
#[derive(Clone, Debug, Default)]
pub struct TranscriptionRequest {
    pub prompt: Option<String>,
    pub language: Option<String>,
    pub mode: DictationMode,
    /// Explicitly set when the caller specified `mode=...` in the API payload.
    pub explicit_mode: bool,
    pub space_vocab: Vec<String>,
    pub max_new_tokens: Option<usize>,
    /// Optional accumulated prefix text for streaming chunk rollback continuation.
    pub prefix_text: Option<String>,
}

/// Structured transcription output with fine-grained latency telemetry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: String,
    pub duration_secs: f32,
    pub audio_tokens: usize,
    pub generated_tokens: usize,
    pub audio_encode_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

/// Audio encoder hyperparameters parsed from `thinker_config.audio_config`.
#[derive(Clone, Debug)]
pub struct Qwen3AsrAudioConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub downsample_hidden_size: usize,
    pub num_mel_bins: usize,
    pub output_dim: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub max_source_positions: usize,
    #[allow(dead_code)]
    pub conv_chunksize: usize,
}

/// Full parsed `Qwen3-ASR` model configuration (`0.6B` or `1.7B`).
#[derive(Clone, Debug)]
pub struct Qwen3AsrConfig {
    pub audio: Qwen3AsrAudioConfig,
    pub text: DenseConfig,
    pub mel: LogMelConfig,
    pub audio_start_token_id: u32,
    pub audio_end_token_id: u32,
    pub audio_token_id: u32,
    pub eos_token_ids: Vec<u32>,
}

impl Qwen3AsrConfig {
    /// Detect whether `model_dir/config.json` describes a `Qwen3-ASR` checkpoint.
    #[allow(dead_code)]
    pub fn is_qwen3_asr_dir(model_dir: &Path) -> bool {
        let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        if v.get("model_type")
            .and_then(|x| x.as_str())
            .map(|s| s.eq_ignore_ascii_case("qwen3_asr"))
            .unwrap_or(false)
        {
            return true;
        }
        v.get("architectures")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter().any(|x| {
                    x.as_str()
                        .map(|s| s.contains("Qwen3ASR"))
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false)
    }

    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed reading {}: {e}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid {}: {e}", cfg_path.display()))?;
        let thinker = root.get("thinker_config").unwrap_or(&root);
        let ac = thinker
            .get("audio_config")
            .ok_or("Missing `thinker_config.audio_config` in Qwen3-ASR config.json")?;
        let tc = thinker
            .get("text_config")
            .ok_or("Missing `thinker_config.text_config` in Qwen3-ASR config.json")?;

        let u_get = |obj: &Value, k: &str, default: usize| -> usize {
            obj.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(default)
        };

        let audio = Qwen3AsrAudioConfig {
            d_model: u_get(ac, "d_model", 896),
            encoder_layers: u_get(ac, "encoder_layers", u_get(ac, "num_hidden_layers", 18)),
            encoder_attention_heads: u_get(ac, "encoder_attention_heads", 14),
            encoder_ffn_dim: u_get(ac, "encoder_ffn_dim", 3584),
            downsample_hidden_size: u_get(ac, "downsample_hidden_size", 480),
            num_mel_bins: u_get(ac, "num_mel_bins", 128),
            output_dim: u_get(ac, "output_dim", 1024),
            n_window: u_get(ac, "n_window", 50),
            n_window_infer: u_get(ac, "n_window_infer", 800),
            max_source_positions: u_get(ac, "max_source_positions", 1500),
            conv_chunksize: u_get(ac, "conv_chunksize", 500),
        };

        let hidden_size = u_get(tc, "hidden_size", audio.output_dim);
        let intermediate_size = u_get(tc, "intermediate_size", 3072);
        let num_layers = u_get(tc, "num_hidden_layers", 28);
        let num_attention_heads = u_get(tc, "num_attention_heads", 16);
        let num_key_value_heads = u_get(tc, "num_key_value_heads", 8);
        let head_dim = u_get(tc, "head_dim", 128);
        let vocab_size = u_get(tc, "vocab_size", 151_936);
        let rope_theta = tc
            .get("rope_theta")
            .and_then(|x| x.as_f64())
            .unwrap_or(1_000_000.0);
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(|x| x.as_f64())
            .unwrap_or(1e-6) as f32;
        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .unwrap_or(true);

        let mut eos_token_ids = vec![151_643u32, 151_645u32];
        let gen_path = model_dir.join("generation_config.json");
        if let Ok(gen_raw) = std::fs::read_to_string(&gen_path)
            && let Ok(gv) = serde_json::from_str::<Value>(&gen_raw)
        {
            if let Some(arr) = gv.get("eos_token_id").and_then(|x| x.as_array()) {
                let parsed: Vec<u32> = arr
                    .iter()
                    .filter_map(|x| x.as_u64().map(|id| id as u32))
                    .collect();
                if !parsed.is_empty() {
                    eos_token_ids = parsed;
                }
            } else if let Some(id) = gv.get("eos_token_id").and_then(|x| x.as_u64()) {
                eos_token_ids = vec![id as u32];
            }
        }

        let wn = crate::model_spec::CompiledWeightNames {
            embed_tokens: "thinker.model.embed_tokens".to_string(),
            final_norm: "thinker.model.norm.weight".to_string(),
            lm_head: "thinker.lm_head".to_string(),
            layers_prefix: "thinker.model.layers".to_string(),
            ..Default::default()
        };

        let text = DenseConfig {
            model_type: "qwen3".to_string(),
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rope_theta,
            partial_rotary_factor: 1.0,
            llama3_rope: None,
            rms_norm_eps,
            tie_word_embeddings,
            eos_token_ids: eos_token_ids.clone(),
            quant_bits: 4,
            quant_group_size: 64,
            kv_int8: true,
            kv_q4: false,
            layer_use_rope: vec![true; num_layers],
            layer_sliding_window: vec![0; num_layers],
            weight_names: wn,
            shader_spec: crate::model_spec::CompiledShaderSpec::default(),
            opt_profile: crate::model_spec::LlmOptProfile::default(),
        };

        let audio_start_token_id = thinker
            .get("audio_start_token_id")
            .and_then(|x| x.as_u64())
            .unwrap_or(151_669) as u32;
        let audio_end_token_id = thinker
            .get("audio_end_token_id")
            .and_then(|x| x.as_u64())
            .unwrap_or(151_670) as u32;
        let audio_token_id = thinker
            .get("audio_token_id")
            .and_then(|x| x.as_u64())
            .unwrap_or(151_676) as u32;

        let mel = LogMelConfig::from_model_dir(model_dir);

        Ok(Self {
            audio,
            text,
            mel,
            audio_start_token_id,
            audio_end_token_id,
            audio_token_id,
            eos_token_ids,
        })
    }

    /// Analytical estimate of pinned GPU weights + INT8 KV cache bytes for residency verification.
    pub fn estimate_resident_bytes(&self, max_seq: usize) -> u64 {
        let q4_mat = |m: usize, k: usize| -> u64 { (m as u64) * ((k as u64) / 64) * 36 };
        let c = self.audio.downsample_hidden_size;
        let d = self.audio.d_model;
        let ffn = self.audio.encoder_ffn_dim;
        let conv_f = self.audio.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);
        // Conv2D FP16 + Audio Transformer Q4 + Projector Q4
        let audio_conv = ((c * 9 + c * c * 9 * 2) * 2) as u64;
        let audio_q4 = q4_mat(d, c * conv_f)
            + (self.audio.encoder_layers as u64)
                * (4 * q4_mat(d, d) + q4_mat(ffn, d) + q4_mat(d, ffn))
            + q4_mat(d, d)
            + q4_mat(self.audio.output_dim, d);
        // Text decoder Q4 (tied embed/lm_head)
        let h = self.text.hidden_size;
        let i_dim = self.text.intermediate_size;
        let q_dim = self.text.num_attention_heads * self.text.head_dim;
        let kv_dim = self.text.num_key_value_heads * self.text.head_dim;
        let embed_bytes = q4_mat(self.text.vocab_size, h);
        let dec_layer = q4_mat(q_dim, h)
            + 2 * q4_mat(kv_dim, h)
            + q4_mat(h, q_dim)
            + 2 * q4_mat(i_dim, h)
            + q4_mat(h, i_dim);
        let dec_bytes = embed_bytes + (self.text.num_layers as u64) * dec_layer;
        // INT8 KV cache
        let kv_per_layer =
            (self.text.num_key_value_heads * max_seq * (self.text.head_dim + 4)) as u64;
        let kv_bytes = (self.text.num_layers as u64) * 2 * kv_per_layer;
        audio_conv + audio_q4 + dec_bytes + kv_bytes
    }
}

/// Normalize ISO-639-1 codes (`en`, `zh`, `es`, ...) or free-form language names into the exact
/// canonical Qwen3-ASR language name (e.g. `"English"`). Returns `None` if empty or auto-detect.
pub fn normalize_language_name(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("auto") {
        return None;
    }
    let mapped = match s.to_ascii_lowercase().as_str() {
        "en" | "en-us" | "en-gb" | "eng" | "english" => "English",
        "zh" | "zh-cn" | "zh-tw" | "cmn" | "chinese" | "mandarin" => "Chinese",
        "yue" | "zh-hk" | "cantonese" => "Cantonese",
        "ar" | "arabic" => "Arabic",
        "de" | "german" => "German",
        "fr" | "french" => "French",
        "es" | "spanish" => "Spanish",
        "pt" | "pt-br" | "portuguese" => "Portuguese",
        "id" | "indonesian" => "Indonesian",
        "it" | "italian" => "Italian",
        "ko" | "korean" => "Korean",
        "ru" | "russian" => "Russian",
        "th" | "thai" => "Thai",
        "vi" | "vietnamese" => "Vietnamese",
        "ja" | "jp" | "japanese" => "Japanese",
        "tr" | "turkish" => "Turkish",
        "hi" | "hindi" => "Hindi",
        "ms" | "malay" => "Malay",
        "nl" | "dutch" => "Dutch",
        "sv" | "swedish" => "Swedish",
        "da" | "danish" => "Danish",
        "fi" | "finnish" => "Finnish",
        "pl" | "polish" => "Polish",
        "cs" | "czech" => "Czech",
        "tl" | "fil" | "filipino" => "Filipino",
        "fa" | "persian" => "Persian",
        "el" | "greek" => "Greek",
        "ro" | "romanian" => "Romanian",
        "hu" | "hungarian" => "Hungarian",
        "mk" | "macedonian" => "Macedonian",
        _ => {
            // Title-case match against official supported list.
            for &lang in QWEN3_ASR_SUPPORTED_LANGUAGES {
                if lang.eq_ignore_ascii_case(s) {
                    return Some(lang.to_string());
                }
            }
            return None;
        }
    };
    Some(mapped.to_string())
}

/// Build the Qwen3-ASR `system` context string injecting optional `[Space vocab]` terms,
/// `[mode: dictate | verbatim]` conditioning, and user `prompt` bias context.
pub fn build_dictation_context(req: &TranscriptionRequest, lora_loaded: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    let vocab_terms: Vec<&str> = req
        .space_vocab
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if lora_loaded || req.explicit_mode {
        parts.push(format!("[mode: {}]", req.mode.as_str()));
    }
    if !vocab_terms.is_empty() {
        parts.push(format!("[Space vocab: {}]", vocab_terms.join(", ")));
    }
    if let Some(ref p) = req.prompt {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed.to_string());
        }
    }
    parts.join("\n")
}

/// Build exact Qwen3-ASR token sequence and the starting index of `<|audio_pad|>` slots.
///
/// Exact template from `Qwen/Qwen3-ASR-0.6B/chat_template.json` & `qwen_asr/inference/qwen3_asr.py`:
/// ```text
/// <|im_start|>system\n{context}<|im_end|>\n
/// <|im_start|>user\n<|audio_start|>{audio_pad * n_audio}<|audio_end|><|im_end|>\n
/// <|im_start|>assistant\n[language {Lang}<asr_text>][{prefix_text}]
/// ```
pub fn build_asr_prompt_tokens(
    tokenizer: &QwenTokenizer,
    cfg: &Qwen3AsrConfig,
    n_audio_tokens: usize,
    context: &str,
    forced_language: Option<&str>,
    prefix_text: Option<&str>,
) -> Result<(Vec<u32>, usize), String> {
    let pre_audio = format!("<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n");
    let mut tokens = tokenizer.encode(&pre_audio)?;
    tokens.push(cfg.audio_start_token_id);
    let audio_start_idx = tokens.len();
    tokens.extend(std::iter::repeat_n(cfg.audio_token_id, n_audio_tokens));
    tokens.push(cfg.audio_end_token_id);

    let mut post_audio = String::from("<|im_end|>\n<|im_start|>assistant\n");
    if let Some(lang) = forced_language {
        post_audio.push_str("language ");
        post_audio.push_str(lang);
        post_audio.push_str("<asr_text>");
    }
    if let Some(pfx) = prefix_text
        && !pfx.is_empty()
    {
        post_audio.push_str(pfx);
    }
    let post_tokens = tokenizer.encode(&post_audio)?;
    tokens.extend_from_slice(&post_tokens);
    Ok((tokens, audio_start_idx))
}

/// Collapse degenerate character or short-pattern repetition loops (exact port of
/// `qwen_asr/inference/utils.py::detect_and_fix_repetitions`).
pub fn detect_and_fix_repetitions(text: &str, threshold: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() || threshold < 2 {
        return text.to_string();
    }
    // 1. Character runs > threshold
    let mut dedup = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    while i < chars.len() {
        let mut cnt = 1usize;
        while i + cnt < chars.len() && chars[i + cnt] == chars[i] {
            cnt += 1;
        }
        if cnt > threshold {
            dedup.push(chars[i]);
        } else {
            dedup.extend_from_slice(&chars[i..i + cnt]);
        }
        i += cnt;
    }

    // 2. Repeating substring patterns of length 1..=20 repeated >= threshold times
    fn fix_patterns(s: &[char], thresh: usize, max_len: usize) -> Vec<char> {
        let n = s.len();
        if n < thresh * 2 {
            return s.to_vec();
        }
        let mut out = Vec::with_capacity(n);
        let mut i = 0usize;
        while i <= n.saturating_sub(thresh * 2) {
            let mut found = false;
            for k in 1..=max_len {
                if i + k * thresh > n {
                    break;
                }
                let pat = &s[i..i + k];
                let mut valid = true;
                for rep in 1..thresh {
                    if &s[i + rep * k..i + (rep + 1) * k] != pat {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    let mut end_idx = i + thresh * k;
                    while end_idx + k <= n && &s[end_idx..end_idx + k] == pat {
                        end_idx += k;
                    }
                    out.extend_from_slice(pat);
                    out.extend_from_slice(&fix_patterns(&s[end_idx..], thresh, max_len));
                    return out;
                }
            }
            if !found {
                out.push(s[i]);
                i += 1;
                let _ = &mut found;
            }
        }
        if i < n {
            out.extend_from_slice(&s[i..]);
        }
        out
    }

    fix_patterns(&dedup, threshold, 20).into_iter().collect()
}

/// Parse raw Qwen3-ASR decoded output into `(language, clean_text)` (exact port of
/// `qwen_asr/inference/utils.py::parse_asr_output`).
pub fn parse_qwen3_asr_output(raw: &str, forced_language: Option<&str>) -> (String, String) {
    let cleaned = raw
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "");
    let s = cleaned.trim();
    if s.is_empty() {
        return (
            forced_language.unwrap_or("").to_string(),
            String::new(),
        );
    }
    let s = detect_and_fix_repetitions(s, 20);
    if let Some(lang) = forced_language {
        return (lang.to_string(), s.trim().to_string());
    }
    const TAG: &str = "<asr_text>";
    let Some((meta_part, text_part)) = s.split_once(TAG) else {
        return (String::new(), s.trim().to_string());
    };
    let meta_lower = meta_part.to_ascii_lowercase();
    if meta_lower.contains("language none") {
        let t = text_part.trim();
        return (String::new(), t.to_string());
    }
    let mut lang = String::new();
    for line in meta_part.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed
            .strip_prefix("language ")
            .or_else(|| trimmed.strip_prefix("Language "))
        {
            let val = rest.trim();
            if !val.is_empty() {
                lang = normalize_language_name(Some(val)).unwrap_or_else(|| val.to_string());
            }
            break;
        }
    }
    (lang, text_part.trim().to_string())
}

/// Helper to build the sinusoidal positional embedding `[max_pos, d_model]` matching
/// `SinusoidsPositionEmbedding` in `modeling_qwen3_asr.py`.
pub fn build_sinusoids_pos_emb(max_pos: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let log_inc = (10_000.0f64).ln() / ((half.saturating_sub(1)).max(1) as f64);
    let inv_timescales: Vec<f64> = (0..half).map(|i| (-log_inc * (i as f64)).exp()).collect();
    let mut out = vec![0.0f32; max_pos * channels];
    for pos in 0..max_pos {
        let row = &mut out[pos * channels..(pos + 1) * channels];
        for i in 0..half {
            let scaled = (pos as f64) * inv_timescales[i];
            row[i] = scaled.sin() as f32;
            row[half + i] = scaled.cos() as f32;
        }
    }
    out
}

/// Compute audio attention window bounds `[s0, s1)` for every frame `0..n_audio`
/// matching `cu_seqlens` in `Qwen3ASRAudioEncoder.forward`.
pub fn build_audio_window_bounds(
    n_mel_frames: usize,
    n_window: usize,
    n_window_infer: usize,
) -> Vec<[u32; 2]> {
    let n_audio = feat_extract_output_len(n_mel_frames);
    if n_audio == 0 {
        return Vec::new();
    }
    let chunk_size = (n_window * 2).max(1);
    let max_chunk_mel = if n_mel_frames > chunk_size {
        chunk_size
    } else {
        n_mel_frames
    };
    let max_chunk_cnn = feat_extract_output_len(max_chunk_mel).max(1);
    let ratio = (n_window_infer / chunk_size).max(1);
    let window_aftercnn = (max_chunk_cnn * ratio).max(1);

    let mut bounds = Vec::with_capacity(n_audio);
    let mut start = 0usize;
    while start < n_audio {
        let end = (start + window_aftercnn).min(n_audio);
        for _ in start..end {
            bounds.push([start as u32, end as u32]);
        }
        start = end;
    }
    bounds
}

// ============================================================================
// Native Metal 4 Audio Encoder & Resident Qwen3-ASR Engine (macOS Apple Silicon)
// ============================================================================

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct AsrConv1Args {
    b: u32,
    cout: u32,
    fin: u32,
    tin: u32,
    fout: u32,
    tout: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct AsrIm2ColArgs {
    b: u32,
    cin: u32,
    fin: u32,
    tin: u32,
    fout: u32,
    tout: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct AsrConvGemmArgs {
    n: u32,
    m: u32,
    k: u32,
    fout: u32,
    tout: u32,
    _pad: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct AsrFlattenArgs {
    b: u32,
    c: u32,
    f: u32,
    t3: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct AsrPosUnpadArgs {
    n_audio: u32,
    t3: u32,
    d: u32,
    _pad: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct AsrQ4GemmArgs {
    n: u32,
    m: u32,
    k: u32,
    flags: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct AsrLnArgs {
    n: u32,
    d: u32,
    eps: f32,
    _pad: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct AsrAttnArgs {
    n: u32,
    nh: u32,
    hd: u32,
    scale: f32,
}

#[cfg(target_os = "macos")]
#[inline]
fn align256(x: usize) -> usize {
    (x + 255) & !255
}

#[cfg(target_os = "macos")]
struct AudioEncoderLayerAddrs {
    attn_ln_w: u64,
    attn_ln_b: u64,
    q_w: u64,
    q_b: u64,
    k_w: u64,
    k_b: u64,
    v_w: u64,
    v_b: u64,
    out_w: u64,
    out_b: u64,
    ffn_ln_w: u64,
    ffn_ln_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
}

#[cfg(target_os = "macos")]
pub struct Qwen3AsrAudioEncoder {
    cfg: Qwen3AsrAudioConfig,
    #[allow(dead_code)]
    weight_arena: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub total_weight_bytes: u64,

    // Weight GPU addresses inside `weight_arena`
    conv1_w: u64,
    conv1_b: u64,
    conv2_w: u64,
    conv2_b: u64,
    conv3_w: u64,
    conv3_b: u64,
    conv_out_w: u64,
    pos_emb: u64,
    layers: Vec<AudioEncoderLayerAddrs>,
    ln_post_w: u64,
    ln_post_b: u64,
    proj1_w: u64,
    proj1_b: u64,
    proj2_w: u64,
    proj2_b: u64,
    dummy_bias: u64,

    // Metal 4 pipelines
    p_conv1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_im2col: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_conv_gemm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_flatten: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_pos_unpad: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_gemm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_layernorm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_window: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

#[cfg(target_os = "macos")]
impl Qwen3AsrAudioEncoder {
    pub fn load(
        ctx: &mut Metal4Context,
        model_dir: &Path,
        cfg: &Qwen3AsrAudioConfig,
        lora: Option<&LoraAdapter>,
    ) -> Result<Self, String> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_files: Vec<String> = if index_path.is_file() {
            let txt = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("Failed reading {}: {e}", index_path.display()))?;
            let v: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("Invalid index JSON: {e}"))?;
            let wm = v["weight_map"]
                .as_object()
                .ok_or("Missing weight_map in model.safetensors.index.json")?;
            let mut set = BTreeSet::new();
            for val in wm.values() {
                if let Some(s) = val.as_str() {
                    set.insert(s.to_string());
                }
            }
            set.into_iter().collect()
        } else if model_dir.join("model.safetensors").is_file() {
            vec!["model.safetensors".to_string()]
        } else {
            return Err(format!("No safetensors weights found in {}", model_dir.display()));
        };

        struct Loc {
            shard_idx: usize,
            off: u64,
            len: usize,
            dtype: String,
            shape: Vec<usize>,
        }
        let mut shard_paths = Vec::with_capacity(shard_files.len());
        let mut locs: HashMap<String, Loc> = HashMap::with_capacity(512);
        for fname in &shard_files {
            let shard_idx = shard_paths.len();
            let path = model_dir.join(fname);
            let (data_start, metas, _) = crate::lora::parse_safetensors_header(&path)?;
            for (name, m) in metas {
                if name.starts_with("thinker.audio_tower.") || name.starts_with("audio_tower.") {
                    locs.insert(
                        name,
                        Loc {
                            shard_idx,
                            off: (data_start + m.start) as u64,
                            len: m.end - m.start,
                            dtype: m.dtype,
                            shape: m.shape,
                        },
                    );
                }
            }
            shard_paths.push(path);
        }

        let pfx = if locs.contains_key("thinker.audio_tower.conv2d1.weight") {
            "thinker.audio_tower"
        } else {
            "audio_tower"
        };

        let read_f32 = |suffix: &str| -> Result<(Vec<f32>, Vec<usize>), String> {
            let full = format!("{pfx}.{suffix}");
            let loc = locs
                .get(&full)
                .ok_or_else(|| format!("Missing audio encoder tensor `{full}`"))?;
            let f = File::open(&shard_paths[loc.shard_idx])
                .map_err(|e| format!("Failed opening {}: {e}", shard_paths[loc.shard_idx].display()))?;
            let mut raw = vec![0u8; loc.len];
            f.read_exact_at(&mut raw, loc.off)
                .map_err(|e| format!("Failed reading `{full}`: {e}"))?;
            let vals = crate::lora::raw_to_f32(&raw, &loc.dtype)?;
            Ok((vals, loc.shape.clone()))
        };

        let c = cfg.downsample_hidden_size;
        let d = cfg.d_model;
        let ffn = cfg.encoder_ffn_dim;
        let out_d = cfg.output_dim;
        let conv_f = cfg.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);
        let conv_in_dim = c * conv_f;

        let q4_bytes = |m: usize, k: usize| -> usize { m * (k / 64) * 36 };

        // Plan single private arena layout
        let mut cur = 0usize;
        let mut reserve = |bytes: usize| -> usize {
            let off = align256(cur);
            cur = off + bytes;
            off
        };

        let conv1_w_off = reserve(c * 9 * 2);
        let conv1_b_off = reserve(c * 2);
        let conv2_w_off = reserve(c * c * 9 * 2);
        let conv2_b_off = reserve(c * 2);
        let conv3_w_off = reserve(c * c * 9 * 2);
        let conv3_b_off = reserve(c * 2);
        let conv_out_w_off = reserve(q4_bytes(d, conv_in_dim));
        let pos_emb_off = reserve(cfg.max_source_positions * d * 2);

        struct LayerOffs {
            attn_ln_w: usize,
            attn_ln_b: usize,
            q_w: usize,
            q_b: usize,
            k_w: usize,
            k_b: usize,
            v_w: usize,
            v_b: usize,
            out_w: usize,
            out_b: usize,
            ffn_ln_w: usize,
            ffn_ln_b: usize,
            fc1_w: usize,
            fc1_b: usize,
            fc2_w: usize,
            fc2_b: usize,
        }
        let mut layer_offs = Vec::with_capacity(cfg.encoder_layers);
        for _ in 0..cfg.encoder_layers {
            layer_offs.push(LayerOffs {
                attn_ln_w: reserve(d * 2),
                attn_ln_b: reserve(d * 2),
                q_w: reserve(q4_bytes(d, d)),
                q_b: reserve(d * 2),
                k_w: reserve(q4_bytes(d, d)),
                k_b: reserve(d * 2),
                v_w: reserve(q4_bytes(d, d)),
                v_b: reserve(d * 2),
                out_w: reserve(q4_bytes(d, d)),
                out_b: reserve(d * 2),
                ffn_ln_w: reserve(d * 2),
                ffn_ln_b: reserve(d * 2),
                fc1_w: reserve(q4_bytes(ffn, d)),
                fc1_b: reserve(ffn * 2),
                fc2_w: reserve(q4_bytes(d, ffn)),
                fc2_b: reserve(d * 2),
            });
        }
        let ln_post_w_off = reserve(d * 2);
        let ln_post_b_off = reserve(d * 2);
        let proj1_w_off = reserve(q4_bytes(d, d));
        let proj1_b_off = reserve(d * 2);
        let proj2_w_off = reserve(q4_bytes(out_d, d));
        let proj2_b_off = reserve(out_d * 2);
        let dummy_bias_off = reserve(64);
        let total_sz = align256(cur).max(256);

        let weight_arena = ctx.alloc_private(total_sz)?;
        let base_addr = weight_arena.gpuAddress();

        // Wrap staging + upload buffers in an inner autoreleasepool so transient upload memory
        // is reclaimed immediately instead of inflating `ri_phys_footprint`.
        objc2::rc::autoreleasepool(|_| -> Result<(), String> {
            let stage_buf = ctx.alloc_shared_untracked(total_sz)?;
            let sb = unsafe {
                std::slice::from_raw_parts_mut(stage_buf.contents().as_ptr() as *mut u8, total_sz)
            };

            let write_f16_slice = |dst: &mut [u8], vals: &[f32]| {
                for (i, &v) in vals.iter().enumerate() {
                    let h = crate::gguf::f32_to_f16(v).to_le_bytes();
                    dst[i * 2] = h[0];
                    dst[i * 2 + 1] = h[1];
                }
            };

            let write_f16_tensor = |dst: &mut [u8], suffix: &str, expected_len: usize| -> Result<(), String> {
                let (vals, shape) = read_f32(suffix)?;
                if vals.len() != expected_len {
                    return Err(format!(
                        "Audio tensor `{suffix}` len {} != expected {expected_len} (shape={shape:?})",
                        vals.len()
                    ));
                }
                write_f16_slice(dst, &vals);
                Ok(())
            };

            let write_q4_tensor = |dst: &mut [u8],
                                   suffix: &str,
                                   lora_mod: &str,
                                   m: usize,
                                   k: usize|
             -> Result<bool, String> {
                let (mut vals, shape) = read_f32(suffix)?;
                if shape != [m, k] {
                    return Err(format!(
                        "Audio tensor `{suffix}` shape {shape:?} != expected [{m}, {k}]"
                    ));
                }
                let row_bytes = (k / 64) * 36;
                let mut hit = false;
                for r in 0..m {
                    let row = &mut vals[r * k..(r + 1) * k];
                    if let Some(ad) = lora
                        && ad.add_row_delta_f32(lora_mod, r, k, row)
                    {
                        hit = true;
                    }
                    crate::gguf::quantize_row_to_packed_q4_bf16(row, &mut dst[r * row_bytes..(r + 1) * row_bytes]);
                }
                Ok(hit)
            };

            let mut fused_audio_lora = 0usize;
            write_f16_tensor(&mut sb[conv1_w_off..conv1_w_off + c * 9 * 2], "conv2d1.weight", c * 9)?;
            write_f16_tensor(&mut sb[conv1_b_off..conv1_b_off + c * 2], "conv2d1.bias", c)?;
            write_f16_tensor(&mut sb[conv2_w_off..conv2_w_off + c * c * 9 * 2], "conv2d2.weight", c * c * 9)?;
            write_f16_tensor(&mut sb[conv2_b_off..conv2_b_off + c * 2], "conv2d2.bias", c)?;
            write_f16_tensor(&mut sb[conv3_w_off..conv3_w_off + c * c * 9 * 2], "conv2d3.weight", c * c * 9)?;
            write_f16_tensor(&mut sb[conv3_b_off..conv3_b_off + c * 2], "conv2d3.bias", c)?;
            if write_q4_tensor(
                &mut sb[conv_out_w_off..conv_out_w_off + q4_bytes(d, conv_in_dim)],
                "conv_out.weight",
                "audio_tower.conv_out",
                d,
                conv_in_dim,
            )? {
                fused_audio_lora += 1;
            }
            let pos_vals = build_sinusoids_pos_emb(cfg.max_source_positions, d);
            write_f16_slice(&mut sb[pos_emb_off..pos_emb_off + pos_vals.len() * 2], &pos_vals);

            for (l, lo) in layer_offs.iter().enumerate() {
                let lp = format!("layers.{l}");
                write_f16_tensor(&mut sb[lo.attn_ln_w..lo.attn_ln_w + d * 2], &format!("{lp}.self_attn_layer_norm.weight"), d)?;
                write_f16_tensor(&mut sb[lo.attn_ln_b..lo.attn_ln_b + d * 2], &format!("{lp}.self_attn_layer_norm.bias"), d)?;
                if write_q4_tensor(&mut sb[lo.q_w..lo.q_w + q4_bytes(d, d)], &format!("{lp}.self_attn.q_proj.weight"), &format!("audio_tower.{lp}.self_attn.q_proj"), d, d)? {
                    fused_audio_lora += 1;
                }
                write_f16_tensor(&mut sb[lo.q_b..lo.q_b + d * 2], &format!("{lp}.self_attn.q_proj.bias"), d)?;
                if write_q4_tensor(&mut sb[lo.k_w..lo.k_w + q4_bytes(d, d)], &format!("{lp}.self_attn.k_proj.weight"), &format!("audio_tower.{lp}.self_attn.k_proj"), d, d)? {
                    fused_audio_lora += 1;
                }
                write_f16_tensor(&mut sb[lo.k_b..lo.k_b + d * 2], &format!("{lp}.self_attn.k_proj.bias"), d)?;
                if write_q4_tensor(&mut sb[lo.v_w..lo.v_w + q4_bytes(d, d)], &format!("{lp}.self_attn.v_proj.weight"), &format!("audio_tower.{lp}.self_attn.v_proj"), d, d)? {
                    fused_audio_lora += 1;
                }
                write_f16_tensor(&mut sb[lo.v_b..lo.v_b + d * 2], &format!("{lp}.self_attn.v_proj.bias"), d)?;
                if write_q4_tensor(&mut sb[lo.out_w..lo.out_w + q4_bytes(d, d)], &format!("{lp}.self_attn.out_proj.weight"), &format!("audio_tower.{lp}.self_attn.out_proj"), d, d)? {
                    fused_audio_lora += 1;
                }
                write_f16_tensor(&mut sb[lo.out_b..lo.out_b + d * 2], &format!("{lp}.self_attn.out_proj.bias"), d)?;
                write_f16_tensor(&mut sb[lo.ffn_ln_w..lo.ffn_ln_w + d * 2], &format!("{lp}.final_layer_norm.weight"), d)?;
                write_f16_tensor(&mut sb[lo.ffn_ln_b..lo.ffn_ln_b + d * 2], &format!("{lp}.final_layer_norm.bias"), d)?;
                if write_q4_tensor(&mut sb[lo.fc1_w..lo.fc1_w + q4_bytes(ffn, d)], &format!("{lp}.fc1.weight"), &format!("audio_tower.{lp}.fc1"), ffn, d)? {
                    fused_audio_lora += 1;
                }
                write_f16_tensor(&mut sb[lo.fc1_b..lo.fc1_b + ffn * 2], &format!("{lp}.fc1.bias"), ffn)?;
                if write_q4_tensor(&mut sb[lo.fc2_w..lo.fc2_w + q4_bytes(d, ffn)], &format!("{lp}.fc2.weight"), &format!("audio_tower.{lp}.fc2"), d, ffn)? {
                    fused_audio_lora += 1;
                }
                write_f16_tensor(&mut sb[lo.fc2_b..lo.fc2_b + d * 2], &format!("{lp}.fc2.bias"), d)?;
            }

            write_f16_tensor(&mut sb[ln_post_w_off..ln_post_w_off + d * 2], "ln_post.weight", d)?;
            write_f16_tensor(&mut sb[ln_post_b_off..ln_post_b_off + d * 2], "ln_post.bias", d)?;
            if write_q4_tensor(&mut sb[proj1_w_off..proj1_w_off + q4_bytes(d, d)], "proj1.weight", "audio_tower.proj1", d, d)? {
                fused_audio_lora += 1;
            }
            write_f16_tensor(&mut sb[proj1_b_off..proj1_b_off + d * 2], "proj1.bias", d)?;
            if write_q4_tensor(&mut sb[proj2_w_off..proj2_w_off + q4_bytes(out_d, d)], "proj2.weight", "audio_tower.proj2", out_d, d)? {
                fused_audio_lora += 1;
            }
            write_f16_tensor(&mut sb[proj2_b_off..proj2_b_off + out_d * 2], "proj2.bias", out_d)?;
            sb[dummy_bias_off..dummy_bias_off + 64].fill(0);

            if fused_audio_lora > 0 {
                eprintln!("[sinter/qwen3-asr] Fused {fused_audio_lora} audio_tower LoRA modules");
            }

            let pack_lib = ctx.compile_library(PACK_SHADER)?;
            let p_copy_u32 = ctx.make_pipeline(&pack_lib, "copy_raw_u32", false, None)?;
            let staging_rs = ctx.new_residency_set(4)?;
            staging_rs.add_buffer(&stage_buf);
            let args_buf = ctx.alloc_shared_untracked(64)?;
            staging_rs.add_buffer(&args_buf);
            staging_rs.commit();
            staging_rs.request_residency();
            ctx.commit_residency();

            let count_u32 = (total_sz / 4) as u32;
            unsafe {
                *(args_buf.contents().as_ptr() as *mut u32) = count_u32;
            }
            let cb = ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
            let enc = cb.computeCommandEncoder().ok_or("Audio encoder weight copy failed")?;
            enc.setComputePipelineState(&p_copy_u32);
            ctx.bind_addr(stage_buf.gpuAddress(), 0);
            ctx.bind_addr(base_addr, 1);
            ctx.bind_addr(args_buf.gpuAddress(), 2);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((count_u32 as usize).div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
            );
            enc.endEncoding();
            ctx.submit_and_wait4(&cb)?;

            staging_rs.remove_all();
            staging_rs.commit();
            staging_rs.end_residency();
            drop(args_buf);
            drop(staging_rs);
            drop(stage_buf);
            Ok(())
        })?;

        let asr_lib = ctx.compile_library(AUDIO_ASR_SHADER)?;
        let p_conv1 = ctx.make_pipeline(&asr_lib, "asr_conv2d1_gelu_f16", false, None)?;
        let p_im2col = ctx.make_pipeline(&asr_lib, "asr_im2col_3x3_s2_p1_f16", false, None)?;
        let p_conv_gemm = ctx.make_pipeline(&asr_lib, "asr_conv_gemm_gelu_nchw_f16", false, None)?;
        let p_flatten = ctx.make_pipeline(&asr_lib, "asr_conv_flatten_f16", false, None)?;
        let p_pos_unpad = ctx.make_pipeline(&asr_lib, "asr_add_pos_unpad_f16", false, None)?;
        let p_q4_gemm = ctx.make_pipeline(&asr_lib, "asr_q4_gemm_bias_f16", false, None)?;
        let p_layernorm = ctx.make_pipeline(&asr_lib, "asr_layernorm_f16", false, None)?;
        let p_sdpa_window = ctx.make_pipeline(&asr_lib, "asr_sdpa_window_f16", false, None)?;

        let layers = layer_offs
            .into_iter()
            .map(|lo| AudioEncoderLayerAddrs {
                attn_ln_w: base_addr + lo.attn_ln_w as u64,
                attn_ln_b: base_addr + lo.attn_ln_b as u64,
                q_w: base_addr + lo.q_w as u64,
                q_b: base_addr + lo.q_b as u64,
                k_w: base_addr + lo.k_w as u64,
                k_b: base_addr + lo.k_b as u64,
                v_w: base_addr + lo.v_w as u64,
                v_b: base_addr + lo.v_b as u64,
                out_w: base_addr + lo.out_w as u64,
                out_b: base_addr + lo.out_b as u64,
                ffn_ln_w: base_addr + lo.ffn_ln_w as u64,
                ffn_ln_b: base_addr + lo.ffn_ln_b as u64,
                fc1_w: base_addr + lo.fc1_w as u64,
                fc1_b: base_addr + lo.fc1_b as u64,
                fc2_w: base_addr + lo.fc2_w as u64,
                fc2_b: base_addr + lo.fc2_b as u64,
            })
            .collect();

        Ok(Self {
            cfg: cfg.clone(),
            weight_arena,
            total_weight_bytes: total_sz as u64,
            conv1_w: base_addr + conv1_w_off as u64,
            conv1_b: base_addr + conv1_b_off as u64,
            conv2_w: base_addr + conv2_w_off as u64,
            conv2_b: base_addr + conv2_b_off as u64,
            conv3_w: base_addr + conv3_w_off as u64,
            conv3_b: base_addr + conv3_b_off as u64,
            conv_out_w: base_addr + conv_out_w_off as u64,
            pos_emb: base_addr + pos_emb_off as u64,
            layers,
            ln_post_w: base_addr + ln_post_w_off as u64,
            ln_post_b: base_addr + ln_post_b_off as u64,
            proj1_w: base_addr + proj1_w_off as u64,
            proj1_b: base_addr + proj1_b_off as u64,
            proj2_w: base_addr + proj2_w_off as u64,
            proj2_b: base_addr + proj2_b_off as u64,
            dummy_bias: base_addr + dummy_bias_off as u64,
            p_conv1,
            p_im2col,
            p_conv_gemm,
            p_flatten,
            p_pos_unpad,
            p_q4_gemm,
            p_layernorm,
            p_sdpa_window,
        })
    }

    /// Run the full `Qwen3ASRAudioEncoder` on a log-mel spectrogram `[128, L]` using Metal 4,
    /// returning `[N_audio * output_dim]` FP32 embeddings ready for `DenseEngine::prefill_tokens_multimodal`.
    pub fn run_audio_tower(
        &self,
        ctx: &mut Metal4Context,
        mel: &MelSpectrogram,
    ) -> Result<(Vec<f32>, usize), String> {
        objc2::rc::autoreleasepool(|_| self.run_audio_tower_inner(ctx, mel))
    }

    fn run_audio_tower_inner(
        &self,
        ctx: &mut Metal4Context,
        mel: &MelSpectrogram,
    ) -> Result<(Vec<f32>, usize), String> {
        let l_total = mel.n_frames;
        let f_in = mel.n_mels;
        if l_total == 0 || f_in != self.cfg.num_mel_bins {
            return Err("Invalid mel spectrogram dimensions for Qwen3-ASR audio encoder".to_string());
        }
        let n_audio = feat_extract_output_len(l_total);
        if n_audio == 0 {
            return Err("Mel spectrogram produced zero audio tokens".to_string());
        }

        let chunk_t = (self.cfg.n_window * 2).max(1);
        let num_chunks = l_total.div_ceil(chunk_t);
        let max_t = if num_chunks > 1 { chunk_t } else { l_total };
        let f1 = (f_in - 1) / 2 + 1;
        let t1 = (max_t - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let f3 = (f2 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;

        let c = self.cfg.downsample_hidden_size;
        let d = self.cfg.d_model;
        let ffn = self.cfg.encoder_ffn_dim;
        let out_d = self.cfg.output_dim;
        let nh = self.cfg.encoder_attention_heads;
        let hd = d / nh;
        let conv_in_dim = c * f3;

        // Build per-chunk padded mel input [num_chunks, f_in, max_t] in FP16 and valid_map
        let mut chunk_lens = Vec::with_capacity(num_chunks);
        let mut valid_map: Vec<[u32; 2]> = Vec::with_capacity(n_audio);
        for b in 0..num_chunks {
            let start = b * chunk_t;
            let len = (l_total - start).min(chunk_t);
            chunk_lens.push(len);
            let out_len = feat_extract_output_len(len);
            for lt in 0..out_len {
                valid_map.push([b as u32, lt as u32]);
            }
        }
        debug_assert_eq!(valid_map.len(), n_audio);

        let win_bounds = build_audio_window_bounds(l_total, self.cfg.n_window, self.cfg.n_window_infer);

        // Process Conv2D stem in micro-batches of up to 4 chunks (~13.8 MB im2col peak!)
        const CONV_BATCH: usize = 4;
        let batch_max = num_chunks.min(CONV_BATCH);

        let b_mel_in = ctx.alloc_shared_untracked((batch_max * f_in * max_t * 2).max(256))?;
        let b_c1 = ctx.alloc_shared_untracked((batch_max * c * f1 * t1 * 2).max(256))?;
        let b_im2col = ctx.alloc_shared_untracked((batch_max * f2 * t2 * c * 9 * 2).max(256))?;
        let b_c2 = ctx.alloc_shared_untracked((batch_max * c * f2 * t2 * 2).max(256))?;
        let b_c3 = ctx.alloc_shared_untracked((batch_max * c * f3 * t3 * 2).max(256))?;
        let b_flat = ctx.alloc_shared_untracked((batch_max * t3 * conv_in_dim * 2).max(256))?;
        let b_conv_out_all = ctx.alloc_shared_untracked((num_chunks * t3 * d * 2).max(256))?;

        let b_valid_map = ctx.alloc_shared_untracked((n_audio * 8).max(64))?;
        buf_slice_mut::<[u32; 2]>(&b_valid_map, n_audio).copy_from_slice(&valid_map);
        let b_win_bounds = ctx.alloc_shared_untracked((n_audio * 8).max(64))?;
        buf_slice_mut::<[u32; 2]>(&b_win_bounds, n_audio).copy_from_slice(&win_bounds);

        let b_hidden = ctx.alloc_shared_untracked((n_audio * d * 2).max(256))?;
        let b_norm = ctx.alloc_shared_untracked((n_audio * d * 2).max(256))?;
        let b_q = ctx.alloc_shared_untracked((n_audio * d * 2).max(256))?;
        let b_k = ctx.alloc_shared_untracked((n_audio * d * 2).max(256))?;
        let b_v = ctx.alloc_shared_untracked((n_audio * d * 2).max(256))?;
        let b_attn = ctx.alloc_shared_untracked((n_audio * d * 2).max(256))?;
        let b_ffn = ctx.alloc_shared_untracked((n_audio * ffn * 2).max(256))?;
        let b_proj1 = ctx.alloc_shared_untracked((n_audio * d * 2).max(256))?;
        let b_out_f32 = ctx.alloc_shared_untracked((n_audio * out_d * 4).max(256))?;

        // Uniform args ring buffer (64-byte aligned slots)
        let max_args_slots = 32 + self.cfg.encoder_layers * 12 + num_chunks * 8;
        let b_args = ctx.alloc_shared_untracked((max_args_slots * 64).max(1024))?;
        let args_ptr = b_args.contents().as_ptr() as *mut u8;
        let args_gpu = b_args.gpuAddress();
        let mut arg_slot = 0usize;
        let mut push_args = |val_bytes: &[u8]| -> u64 {
            let off = arg_slot * 64;
            arg_slot += 1;
            unsafe {
                std::ptr::copy_nonoverlapping(val_bytes.as_ptr(), args_ptr.add(off), val_bytes.len());
            }
            args_gpu + off as u64
        };

        let scratch_rs = ctx.new_residency_set(24)?;
        for buf in [
            &b_mel_in,
            &b_c1,
            &b_im2col,
            &b_c2,
            &b_c3,
            &b_flat,
            &b_conv_out_all,
            &b_valid_map,
            &b_win_bounds,
            &b_hidden,
            &b_norm,
            &b_q,
            &b_k,
            &b_v,
            &b_attn,
            &b_ffn,
            &b_proj1,
            &b_out_f32,
            &b_args,
        ] {
            scratch_rs.add_buffer(buf);
        }
        scratch_rs.commit();
        scratch_rs.request_residency();
        ctx.commit_residency();

        // Stage 1: Conv2D stem + conv_out per micro-batch of up to CONV_BATCH chunks
        for b0 in (0..num_chunks).step_by(CONV_BATCH) {
            let b_cnt = (num_chunks - b0).min(CONV_BATCH);
            // Fill b_mel_in with [b_cnt, f_in, max_t] FP16
            let mel_dst = buf_slice_mut::<u16>(&b_mel_in, b_cnt * f_in * max_t);
            mel_dst.fill(0);
            for lb in 0..b_cnt {
                let gb = b0 + lb;
                let src_t0 = gb * chunk_t;
                let len = chunk_lens[gb];
                let dst_b = lb * f_in * max_t;
                for f in 0..f_in {
                    let src_row = f * l_total + src_t0;
                    let dst_row = dst_b + f * max_t;
                    for t in 0..len {
                        mel_dst[dst_row + t] = crate::gguf::f32_to_f16(mel.data[src_row + t]);
                    }
                }
            }

            let cb = ctx.new_command_buffer4_with_extra_residency(&scratch_rs)?;
            let enc = cb.computeCommandEncoder().ok_or("Audio conv encoder failed")?;

            // conv2d1
            let a_c1 = AsrConv1Args {
                b: b_cnt as u32,
                cout: c as u32,
                fin: f_in as u32,
                tin: max_t as u32,
                fout: f1 as u32,
                tout: t1 as u32,
            };
            let a_c1_addr = push_args(unsafe {
                std::slice::from_raw_parts(&a_c1 as *const _ as *const u8, std::mem::size_of::<AsrConv1Args>())
            });
            enc.setComputePipelineState(&self.p_conv1);
            ctx.bind_addr(b_mel_in.gpuAddress(), 0);
            ctx.bind_addr(self.conv1_w, 1);
            ctx.bind_addr(self.conv1_b, 2);
            ctx.bind_addr(b_c1.gpuAddress(), 3);
            ctx.bind_addr(a_c1_addr, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((b_cnt * c * f1 * t1).div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            // im2col + conv2d2
            let n2 = b_cnt * f2 * t2;
            let k_conv = c * 9;
            let a_i2 = AsrIm2ColArgs {
                b: b_cnt as u32,
                cin: c as u32,
                fin: f1 as u32,
                tin: t1 as u32,
                fout: f2 as u32,
                tout: t2 as u32,
            };
            let a_i2_addr = push_args(unsafe {
                std::slice::from_raw_parts(&a_i2 as *const _ as *const u8, std::mem::size_of::<AsrIm2ColArgs>())
            });
            enc.setComputePipelineState(&self.p_im2col);
            ctx.bind_addr(b_c1.gpuAddress(), 0);
            ctx.bind_addr(b_im2col.gpuAddress(), 1);
            ctx.bind_addr(a_i2_addr, 2);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(k_conv.div_ceil(256), n2, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            let a_g2 = AsrConvGemmArgs {
                n: n2 as u32,
                m: c as u32,
                k: k_conv as u32,
                fout: f2 as u32,
                tout: t2 as u32,
                _pad: 0,
            };
            let a_g2_addr = push_args(unsafe {
                std::slice::from_raw_parts(&a_g2 as *const _ as *const u8, std::mem::size_of::<AsrConvGemmArgs>())
            });
            enc.setComputePipelineState(&self.p_conv_gemm);
            ctx.bind_addr(b_im2col.gpuAddress(), 0);
            ctx.bind_addr(self.conv2_w, 1);
            ctx.bind_addr(self.conv2_b, 2);
            ctx.bind_addr(b_c2.gpuAddress(), 3);
            ctx.bind_addr(a_g2_addr, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(c.div_ceil(32), n2.div_ceil(32), 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            // im2col + conv2d3
            let n3 = b_cnt * f3 * t3;
            let a_i3 = AsrIm2ColArgs {
                b: b_cnt as u32,
                cin: c as u32,
                fin: f2 as u32,
                tin: t2 as u32,
                fout: f3 as u32,
                tout: t3 as u32,
            };
            let a_i3_addr = push_args(unsafe {
                std::slice::from_raw_parts(&a_i3 as *const _ as *const u8, std::mem::size_of::<AsrIm2ColArgs>())
            });
            enc.setComputePipelineState(&self.p_im2col);
            ctx.bind_addr(b_c2.gpuAddress(), 0);
            ctx.bind_addr(b_im2col.gpuAddress(), 1);
            ctx.bind_addr(a_i3_addr, 2);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(k_conv.div_ceil(256), n3, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            let a_g3 = AsrConvGemmArgs {
                n: n3 as u32,
                m: c as u32,
                k: k_conv as u32,
                fout: f3 as u32,
                tout: t3 as u32,
                _pad: 0,
            };
            let a_g3_addr = push_args(unsafe {
                std::slice::from_raw_parts(&a_g3 as *const _ as *const u8, std::mem::size_of::<AsrConvGemmArgs>())
            });
            enc.setComputePipelineState(&self.p_conv_gemm);
            ctx.bind_addr(b_im2col.gpuAddress(), 0);
            ctx.bind_addr(self.conv3_w, 1);
            ctx.bind_addr(self.conv3_b, 2);
            ctx.bind_addr(b_c3.gpuAddress(), 3);
            ctx.bind_addr(a_g3_addr, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(c.div_ceil(32), n3.div_ceil(32), 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            // flatten [b_cnt, c, f3, t3] -> [b_cnt * t3, c * f3]
            let a_fl = AsrFlattenArgs {
                b: b_cnt as u32,
                c: c as u32,
                f: f3 as u32,
                t3: t3 as u32,
            };
            let a_fl_addr = push_args(unsafe {
                std::slice::from_raw_parts(&a_fl as *const _ as *const u8, std::mem::size_of::<AsrFlattenArgs>())
            });
            enc.setComputePipelineState(&self.p_flatten);
            ctx.bind_addr(b_c3.gpuAddress(), 0);
            ctx.bind_addr(b_flat.gpuAddress(), 1);
            ctx.bind_addr(a_fl_addr, 2);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size((b_cnt * t3 * conv_in_dim).div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            // conv_out Q4 GEMM (no bias) -> b_conv_out_all[b0 * t3 ..]
            let n_bt = b_cnt * t3;
            let a_co = AsrQ4GemmArgs {
                n: n_bt as u32,
                m: d as u32,
                k: conv_in_dim as u32,
                flags: 0, // no bias, no gelu, no res, half out
            };
            let a_co_addr = push_args(unsafe {
                std::slice::from_raw_parts(&a_co as *const _ as *const u8, std::mem::size_of::<AsrQ4GemmArgs>())
            });
            let dst_off = (b0 * t3 * d * 2) as u64;
            enc.setComputePipelineState(&self.p_q4_gemm);
            ctx.bind_addr(b_flat.gpuAddress(), 0);
            ctx.bind_addr(self.conv_out_w, 1);
            ctx.bind_addr(self.dummy_bias, 2);
            ctx.bind_addr(b_conv_out_all.gpuAddress() + dst_off, 3);
            ctx.bind_addr(a_co_addr, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(d.div_ceil(32), n_bt.div_ceil(32), 1),
                mtl_size(256, 1, 1),
            );

            enc.endEncoding();
            ctx.submit_and_wait4(&cb)?;
        }

        // Stage 2: PosEmb + Unpad + All 18/24 Transformer Layers + ln_post + proj1 + proj2 in ONE command buffer!
        {
            let cb = ctx.new_command_buffer4_with_extra_residency(&scratch_rs)?;
            let enc = cb.computeCommandEncoder().ok_or("Audio transformer encoder failed")?;

            // Add per-chunk sinusoidal pos emb & unpad -> b_hidden [n_audio, d]
            let a_pu = AsrPosUnpadArgs {
                n_audio: n_audio as u32,
                t3: t3 as u32,
                d: d as u32,
                _pad: 0,
            };
            let a_pu_addr = push_args(unsafe {
                std::slice::from_raw_parts(&a_pu as *const _ as *const u8, std::mem::size_of::<AsrPosUnpadArgs>())
            });
            enc.setComputePipelineState(&self.p_pos_unpad);
            ctx.bind_addr(b_conv_out_all.gpuAddress(), 0);
            ctx.bind_addr(self.pos_emb, 1);
            ctx.bind_addr(b_valid_map.gpuAddress(), 2);
            ctx.bind_addr(b_hidden.gpuAddress(), 3);
            ctx.bind_addr(a_pu_addr, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n_audio, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let ln_args = AsrLnArgs {
                n: n_audio as u32,
                d: d as u32,
                eps: 1e-5,
                _pad: 0,
            };
            let ln_args_addr = push_args(unsafe {
                std::slice::from_raw_parts(&ln_args as *const _ as *const u8, std::mem::size_of::<AsrLnArgs>())
            });
            let qkv_args = AsrQ4GemmArgs {
                n: n_audio as u32,
                m: d as u32,
                k: d as u32,
                flags: 1, // bias
            };
            let qkv_args_addr = push_args(unsafe {
                std::slice::from_raw_parts(&qkv_args as *const _ as *const u8, std::mem::size_of::<AsrQ4GemmArgs>())
            });
            let attn_args = AsrAttnArgs {
                n: n_audio as u32,
                nh: nh as u32,
                hd: hd as u32,
                scale: 1.0f32 / (hd as f32).sqrt(),
            };
            let attn_args_addr = push_args(unsafe {
                std::slice::from_raw_parts(&attn_args as *const _ as *const u8, std::mem::size_of::<AsrAttnArgs>())
            });
            let out_args = AsrQ4GemmArgs {
                n: n_audio as u32,
                m: d as u32,
                k: d as u32,
                flags: 1 | 4, // bias + residual
            };
            let out_args_addr = push_args(unsafe {
                std::slice::from_raw_parts(&out_args as *const _ as *const u8, std::mem::size_of::<AsrQ4GemmArgs>())
            });
            let fc1_args = AsrQ4GemmArgs {
                n: n_audio as u32,
                m: ffn as u32,
                k: d as u32,
                flags: 1 | 2, // bias + gelu_exact
            };
            let fc1_args_addr = push_args(unsafe {
                std::slice::from_raw_parts(&fc1_args as *const _ as *const u8, std::mem::size_of::<AsrQ4GemmArgs>())
            });
            let fc2_args = AsrQ4GemmArgs {
                n: n_audio as u32,
                m: d as u32,
                k: ffn as u32,
                flags: 1 | 4, // bias + residual
            };
            let fc2_args_addr = push_args(unsafe {
                std::slice::from_raw_parts(&fc2_args as *const _ as *const u8, std::mem::size_of::<AsrQ4GemmArgs>())
            });

            for layer in &self.layers {
                // 1. Pre-attn LayerNorm
                enc.setComputePipelineState(&self.p_layernorm);
                ctx.bind_addr(b_hidden.gpuAddress(), 0);
                ctx.bind_addr(layer.attn_ln_w, 1);
                ctx.bind_addr(layer.attn_ln_b, 2);
                ctx.bind_addr(b_norm.gpuAddress(), 3);
                ctx.bind_addr(ln_args_addr, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n_audio, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);

                // 2. Q, K, V projections (independent -> no barrier between them!)
                enc.setComputePipelineState(&self.p_q4_gemm);
                ctx.bind_addr(b_norm.gpuAddress(), 0);
                ctx.bind_addr(layer.q_w, 1);
                ctx.bind_addr(layer.q_b, 2);
                ctx.bind_addr(b_q.gpuAddress(), 3);
                ctx.bind_addr(qkv_args_addr, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(d.div_ceil(32), n_audio.div_ceil(32), 1),
                    mtl_size(256, 1, 1),
                );

                ctx.bind_addr(layer.k_w, 1);
                ctx.bind_addr(layer.k_b, 2);
                ctx.bind_addr(b_k.gpuAddress(), 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(d.div_ceil(32), n_audio.div_ceil(32), 1),
                    mtl_size(256, 1, 1),
                );

                ctx.bind_addr(layer.v_w, 1);
                ctx.bind_addr(layer.v_b, 2);
                ctx.bind_addr(b_v.gpuAddress(), 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(d.div_ceil(32), n_audio.div_ceil(32), 1),
                    mtl_size(256, 1, 1),
                );
                ctx.barrier_dispatch(&enc);

                // 3. Windowed bidirectional Flash SDPA
                enc.setComputePipelineState(&self.p_sdpa_window);
                ctx.bind_addr(b_q.gpuAddress(), 0);
                ctx.bind_addr(b_k.gpuAddress(), 1);
                ctx.bind_addr(b_v.gpuAddress(), 2);
                ctx.bind_addr(b_attn.gpuAddress(), 3);
                ctx.bind_addr(attn_args_addr, 4);
                ctx.bind_addr(b_win_bounds.gpuAddress(), 5);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(n_audio.div_ceil(8), nh, 1),
                    mtl_size(256, 1, 1),
                );
                ctx.barrier_dispatch(&enc);

                // 4. out_proj + residual into b_hidden
                enc.setComputePipelineState(&self.p_q4_gemm);
                ctx.bind_addr(b_attn.gpuAddress(), 0);
                ctx.bind_addr(layer.out_w, 1);
                ctx.bind_addr(layer.out_b, 2);
                ctx.bind_addr(b_hidden.gpuAddress(), 3);
                ctx.bind_addr(out_args_addr, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(d.div_ceil(32), n_audio.div_ceil(32), 1),
                    mtl_size(256, 1, 1),
                );
                ctx.barrier_dispatch(&enc);

                // 5. Pre-FFN LayerNorm
                enc.setComputePipelineState(&self.p_layernorm);
                ctx.bind_addr(b_hidden.gpuAddress(), 0);
                ctx.bind_addr(layer.ffn_ln_w, 1);
                ctx.bind_addr(layer.ffn_ln_b, 2);
                ctx.bind_addr(b_norm.gpuAddress(), 3);
                ctx.bind_addr(ln_args_addr, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n_audio, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);

                // 6. fc1 + exact GELU
                enc.setComputePipelineState(&self.p_q4_gemm);
                ctx.bind_addr(b_norm.gpuAddress(), 0);
                ctx.bind_addr(layer.fc1_w, 1);
                ctx.bind_addr(layer.fc1_b, 2);
                ctx.bind_addr(b_ffn.gpuAddress(), 3);
                ctx.bind_addr(fc1_args_addr, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(ffn.div_ceil(32), n_audio.div_ceil(32), 1),
                    mtl_size(256, 1, 1),
                );
                ctx.barrier_dispatch(&enc);

                // 7. fc2 + residual into b_hidden
                ctx.bind_addr(b_ffn.gpuAddress(), 0);
                ctx.bind_addr(layer.fc2_w, 1);
                ctx.bind_addr(layer.fc2_b, 2);
                ctx.bind_addr(b_hidden.gpuAddress(), 3);
                ctx.bind_addr(fc2_args_addr, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(d.div_ceil(32), n_audio.div_ceil(32), 1),
                    mtl_size(256, 1, 1),
                );
                ctx.barrier_dispatch(&enc);
            }

            // Final ln_post -> proj1 + exact GELU -> proj2 (FP32 output)
            enc.setComputePipelineState(&self.p_layernorm);
            ctx.bind_addr(b_hidden.gpuAddress(), 0);
            ctx.bind_addr(self.ln_post_w, 1);
            ctx.bind_addr(self.ln_post_b, 2);
            ctx.bind_addr(b_norm.gpuAddress(), 3);
            ctx.bind_addr(ln_args_addr, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n_audio, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let p1_args = AsrQ4GemmArgs {
                n: n_audio as u32,
                m: d as u32,
                k: d as u32,
                flags: 1 | 2, // bias + gelu_exact
            };
            let p1_args_addr = push_args(unsafe {
                std::slice::from_raw_parts(&p1_args as *const _ as *const u8, std::mem::size_of::<AsrQ4GemmArgs>())
            });
            enc.setComputePipelineState(&self.p_q4_gemm);
            ctx.bind_addr(b_norm.gpuAddress(), 0);
            ctx.bind_addr(self.proj1_w, 1);
            ctx.bind_addr(self.proj1_b, 2);
            ctx.bind_addr(b_proj1.gpuAddress(), 3);
            ctx.bind_addr(p1_args_addr, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(d.div_ceil(32), n_audio.div_ceil(32), 1),
                mtl_size(256, 1, 1),
            );
            ctx.barrier_dispatch(&enc);

            let p2_args = AsrQ4GemmArgs {
                n: n_audio as u32,
                m: out_d as u32,
                k: d as u32,
                flags: 1 | 8, // bias + FP32 output
            };
            let p2_args_addr = push_args(unsafe {
                std::slice::from_raw_parts(&p2_args as *const _ as *const u8, std::mem::size_of::<AsrQ4GemmArgs>())
            });
            ctx.bind_addr(b_proj1.gpuAddress(), 0);
            ctx.bind_addr(self.proj2_w, 1);
            ctx.bind_addr(self.proj2_b, 2);
            ctx.bind_addr(b_out_f32.gpuAddress(), 3);
            ctx.bind_addr(p2_args_addr, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(out_d.div_ceil(32), n_audio.div_ceil(32), 1),
                mtl_size(256, 1, 1),
            );

            enc.endEncoding();
            ctx.submit_and_wait4(&cb)?;
        }

        let out = buf_slice::<f32>(&b_out_f32, n_audio * out_d).to_vec();

        scratch_rs.remove_all();
        scratch_rs.commit();
        scratch_rs.end_residency();
        drop(scratch_rs);

        Ok((out, n_audio))
    }
}

/// Permanently warm, `<1.5 GB` resident Metal 4 `Qwen3-ASR` dictation sidecar engine.
#[cfg(target_os = "macos")]
pub struct Qwen3AsrEngine {
    pub cfg: Qwen3AsrConfig,
    pub tokenizer: Arc<QwenTokenizer>,
    mel_extractor: LogMelExtractor,
    audio_encoder: Qwen3AsrAudioEncoder,
    decoder: DenseEngine,
    pub lora_loaded: bool,
    pub total_weight_bytes: u64,
    #[allow(dead_code)]
    pub load_seconds: f64,
}

#[cfg(target_os = "macos")]
impl Qwen3AsrEngine {
    pub fn load(
        model_dir: &Path,
        lora_dir: Option<&Path>,
        max_seq: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = Qwen3AsrConfig::from_dir(model_dir)?;
        let bounded_seq = max_seq.clamp(512, DEFAULT_DICTATION_MAX_SEQ);
        let est_bytes = cfg.estimate_resident_bytes(bounded_seq);
        if est_bytes > MAX_DICTATION_RESIDENT_BYTES {
            return Err(format!(
                "Qwen3-ASR estimated resident footprint ({:.2} GB) exceeds strict 1.50 GB sidecar budget",
                est_bytes as f64 / 1e9
            ));
        }

        let tokenizer = Arc::new(QwenTokenizer::load(model_dir)?);
        let lora = if let Some(ldir) = lora_dir {
            Some(LoraAdapter::load(ldir)?)
        } else {
            None
        };
        let lora_loaded = lora.is_some();

        let (audio_encoder, decoder, total_weight_bytes) =
            objc2::rc::autoreleasepool(|_| -> Result<_, String> {
                let mut ctx = Metal4Context::new()?;
                let audio_encoder =
                    Qwen3AsrAudioEncoder::load(&mut ctx, model_dir, &cfg.audio, lora.as_ref())?;
                let dec_weights = DenseWeights::load_bf16_q4_with_lora(
                    &mut ctx,
                    model_dir,
                    &cfg.text,
                    lora.as_ref(),
                )?;
                let total_weight_bytes =
                    audio_encoder.total_weight_bytes + dec_weights.total_weight_bytes;
                let decoder =
                    DenseEngine::from_ctx_cfg_weights(ctx, cfg.text.clone(), dec_weights, bounded_seq)?;
                Ok((audio_encoder, decoder, total_weight_bytes))
            })?;
        drop(lora);
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        unsafe {
            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
        let mel_extractor = LogMelExtractor::new(cfg.mel.clone());
        let load_seconds = t0.elapsed().as_secs_f64();

        eprintln!(
            "[sinter/qwen3-asr] Loaded native Metal 4 Qwen3-ASR (audio={:.1} MB, decoder={:.1} MB, total_weights={:.1} MB, max_seq={}, lora={}) in {:.2}s",
            audio_encoder.total_weight_bytes as f64 / 1e6,
            decoder.total_weight_bytes() as f64 / 1e6,
            total_weight_bytes as f64 / 1e6,
            bounded_seq,
            lora_loaded,
            load_seconds,
        );

        Ok(Self {
            cfg,
            tokenizer,
            mel_extractor,
            audio_encoder,
            decoder,
            lora_loaded,
            total_weight_bytes,
            load_seconds,
        })
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.total_weight_bytes
    }

    /// Transcribe 16 kHz mono float32 audio samples on Metal 4 with optional streaming token callback.
    pub fn transcribe_pcm16k(
        &mut self,
        samples: &[f32],
        req: &TranscriptionRequest,
        mut on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TranscriptionResult, String> {
        let t_total = Instant::now();
        if samples.is_empty() {
            return Ok(TranscriptionResult {
                text: String::new(),
                language: normalize_language_name(req.language.as_deref()).unwrap_or_default(),
                duration_secs: 0.0,
                audio_tokens: 0,
                generated_tokens: 0,
                audio_encode_ms: 0.0,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                total_ms: 0.0,
            });
        }

        let duration_secs = samples.len() as f32 / (self.cfg.mel.sampling_rate.max(1) as f32);
        let forced_lang = normalize_language_name(req.language.as_deref());
        let context = build_dictation_context(req, self.lora_loaded);
        let chunks = split_audio_into_chunks(samples, self.cfg.mel.sampling_rate, DEFAULT_MAX_CHUNK_SECS);
        let max_new = req
            .max_new_tokens
            .unwrap_or(DEFAULT_ASR_MAX_NEW_TOKENS)
            .clamp(1, 1024);

        let mut all_texts: Vec<String> = Vec::with_capacity(chunks.len());
        let mut all_langs: Vec<String> = Vec::with_capacity(chunks.len());
        let mut total_audio_tokens = 0usize;
        let mut total_gen_tokens = 0usize;
        let mut total_enc_ms = 0.0f64;
        let mut total_prefill_ms = 0.0f64;
        let mut total_decode_ms = 0.0f64;
        let h = self.cfg.text.hidden_size;

        for (chunk_idx, (chunk_wav, _offset)) in chunks.iter().enumerate() {
            let t_enc = Instant::now();
            let mel = self.mel_extractor.extract(chunk_wav)?;
            let (audio_embeds, n_audio) = self
                .audio_encoder
                .run_audio_tower(&mut self.decoder.ctx, &mel)?;
            total_enc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;
            total_audio_tokens += n_audio;

            let pfx = if chunk_idx == 0 {
                req.prefix_text.as_deref()
            } else {
                None
            };
            let (prompt_tokens, audio_start_idx) = build_asr_prompt_tokens(
                &self.tokenizer,
                &self.cfg,
                n_audio,
                &context,
                forced_lang.as_deref(),
                pfx,
            )?;

            if prompt_tokens.len() + 4 >= self.decoder.max_seq {
                return Err(format!(
                    "Audio prompt length ({}) exceeds dictation max_seq ({})",
                    prompt_tokens.len(),
                    self.decoder.max_seq
                ));
            }

            let mut audio_slices: Vec<(usize, &[f32])> = Vec::with_capacity(n_audio);
            for i in 0..n_audio {
                audio_slices.push((audio_start_idx + i, &audio_embeds[i * h..(i + 1) * h]));
            }

            let t_pre = Instant::now();
            self.decoder.reset_state();
            let (mut next_tok, _logit) =
                self.decoder
                    .prefill_tokens_multimodal(&prompt_tokens, &audio_slices, true)?;
            total_prefill_ms += t_pre.elapsed().as_secs_f64() * 1000.0;

            let t_dec = Instant::now();
            let mut gen_ids: Vec<u32> = Vec::with_capacity(max_new.min(256));
            let mut prev_emitted_len = 0usize;
            let mut tag_seen = forced_lang.is_some();
            let mut repeat_run = 0usize;
            let mut last_tok = u32::MAX;
            let avail_steps = self
                .decoder
                .max_seq
                .saturating_sub(prompt_tokens.len() + 1)
                .min(max_new);

            for _step in 0..avail_steps {
                if self.cfg.eos_token_ids.contains(&next_tok) {
                    break;
                }
                if next_tok == last_tok {
                    repeat_run += 1;
                    if repeat_run >= 24 {
                        break;
                    }
                } else {
                    repeat_run = 1;
                    last_tok = next_tok;
                }
                gen_ids.push(next_tok);

                if let Some(cb) = on_delta.as_deref_mut()
                    && let Ok(decoded_so_far) = self.tokenizer.decode(&gen_ids, false)
                {
                    let visible = if tag_seen {
                        decoded_so_far.as_str()
                    } else if let Some((_, after)) = decoded_so_far.split_once("<asr_text>") {
                        tag_seen = true;
                        after
                    } else {
                        ""
                    };
                    if visible.len() > prev_emitted_len
                        && visible.is_char_boundary(prev_emitted_len)
                        && !visible.ends_with('\u{FFFD}')
                    {
                        let delta = &visible[prev_emitted_len..];
                        if !delta.is_empty() {
                            cb(delta);
                            prev_emitted_len = visible.len();
                        }
                    }
                }

                if gen_ids.len() >= avail_steps {
                    break;
                }
                let (tok, _) = self.decoder.step_decode(next_tok)?;
                next_tok = tok;
            }
            total_decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            total_gen_tokens += gen_ids.len();

            let raw_text = self.tokenizer.decode(&gen_ids, false)?;
            let full_raw = match pfx {
                Some(p) if !p.is_empty() => format!("{p}{raw_text}"),
                _ => raw_text,
            };
            let (chunk_lang, chunk_text) = parse_qwen3_asr_output(&full_raw, forced_lang.as_deref());
            if !chunk_lang.is_empty() {
                all_langs.push(chunk_lang);
            }
            if !chunk_text.is_empty() {
                all_texts.push(chunk_text);
            }
        }

        let mut merged_langs: Vec<String> = Vec::new();
        for l in all_langs {
            if merged_langs.last() != Some(&l) {
                merged_langs.push(l);
            }
        }
        let language = if merged_langs.is_empty() {
            forced_lang.unwrap_or_default()
        } else {
            merged_langs.join(",")
        };
        let text = all_texts.join(" ").trim().to_string();

        Ok(TranscriptionResult {
            text,
            language,
            duration_secs,
            audio_tokens: total_audio_tokens,
            generated_tokens: total_gen_tokens,
            audio_encode_ms: total_enc_ms,
            prefill_ms: total_prefill_ms,
            decode_ms: total_decode_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_normalization_handles_iso_codes_and_canonical_names() {
        assert_eq!(normalize_language_name(Some("en")), Some("English".to_string()));
        assert_eq!(normalize_language_name(Some("en-US")), Some("English".to_string()));
        assert_eq!(normalize_language_name(Some("cHINese")), Some("Chinese".to_string()));
        assert_eq!(normalize_language_name(Some("ja")), Some("Japanese".to_string()));
        assert_eq!(normalize_language_name(Some("auto")), None);
        assert_eq!(normalize_language_name(Some("")), None);
        assert_eq!(normalize_language_name(None), None);
    }

    #[test]
    fn dictation_context_formats_mode_space_vocab_and_prompt() {
        let mut req = TranscriptionRequest::default();
        assert_eq!(build_dictation_context(&req, false), "");

        req.mode = DictationMode::Dictate;
        req.explicit_mode = true;
        req.space_vocab = vec!["Sinter".into(), "Mahi".into(), "WKWebView".into()];
        req.prompt = Some("Metal 4 kernels".into());
        assert_eq!(
            build_dictation_context(&req, false),
            "[mode: dictate]\n[Space vocab: Sinter, Mahi, WKWebView]\nMetal 4 kernels"
        );
    }

    #[test]
    fn asr_output_parser_strips_tags_and_deduplicates_loops() {
        assert_eq!(
            parse_qwen3_asr_output("language English<asr_text>Hello world.<|im_end|>", None),
            ("English".to_string(), "Hello world.".to_string())
        );
        assert_eq!(
            parse_qwen3_asr_output("language None<asr_text>", None),
            (String::new(), String::new())
        );
        assert_eq!(
            parse_qwen3_asr_output("Clean dictated text.", Some("English")),
            ("English".to_string(), "Clean dictated text.".to_string())
        );
        let looped = format!("language English<asr_text>ok {}", "um ".repeat(30));
        let (lang, txt) = parse_qwen3_asr_output(&looped, None);
        assert_eq!(lang, "English");
        assert_eq!(txt, "ok um");
    }

    #[test]
    fn audio_window_bounds_match_qwen3_asr_cu_seqlens() {
        // 500 mel frames -> 65 audio frames -> single window [0, 65) since window_aftercnn = 13 * 8 = 104
        let b500 = build_audio_window_bounds(500, 50, 800);
        assert_eq!(b500.len(), 65);
        assert_eq!(b500[0], [0, 65]);
        assert_eq!(b500[64], [0, 65]);

        // 1000 mel frames -> 130 audio frames -> window 0: [0, 104), window 1: [104, 130)
        let b1000 = build_audio_window_bounds(1000, 50, 800);
        assert_eq!(b1000.len(), 130);
        assert_eq!(b1000[0], [0, 104]);
        assert_eq!(b1000[103], [0, 104]);
        assert_eq!(b1000[104], [104, 130]);
        assert_eq!(b1000[129], [104, 130]);
    }

    #[test]
    fn resident_footprint_estimates_stay_under_1_5_gb_for_0_6b_and_1_7b() {
        let make_cfg = |d_model, enc_layers, ffn, out_dim, h, inter| Qwen3AsrConfig {
            audio: Qwen3AsrAudioConfig {
                d_model,
                encoder_layers: enc_layers,
                encoder_attention_heads: d_model / 64,
                encoder_ffn_dim: ffn,
                downsample_hidden_size: 480,
                num_mel_bins: 128,
                output_dim: out_dim,
                n_window: 50,
                n_window_infer: 800,
                max_source_positions: 1500,
                conv_chunksize: 500,
            },
            text: DenseConfig {
                model_type: "qwen3".into(),
                vocab_size: 151_936,
                hidden_size: h,
                intermediate_size: inter,
                num_layers: 28,
                num_attention_heads: 16,
                num_key_value_heads: 8,
                head_dim: 128,
                rope_theta: 1_000_000.0,
                partial_rotary_factor: 1.0,
                llama3_rope: None,
                rms_norm_eps: 1e-6,
                tie_word_embeddings: true,
                eos_token_ids: vec![151_643, 151_645],
                quant_bits: 4,
                quant_group_size: 64,
                kv_int8: true,
                kv_q4: false,
                layer_use_rope: vec![true; 28],
                layer_sliding_window: vec![0; 28],
                weight_names: crate::model_spec::CompiledWeightNames::default(),
                shader_spec: crate::model_spec::CompiledShaderSpec::default(),
                opt_profile: crate::model_spec::LlmOptProfile::default(),
            },
            mel: LogMelConfig::qwen3_asr(),
            audio_start_token_id: 151_669,
            audio_end_token_id: 151_670,
            audio_token_id: 151_676,
            eos_token_ids: vec![151_643, 151_645],
        };

        let c06 = make_cfg(896, 18, 3584, 1024, 1024, 3072);
        let b06 = c06.estimate_resident_bytes(DEFAULT_DICTATION_MAX_SEQ);
        assert!(
            b06 < 700_000_000,
            "Qwen3-ASR-0.6B resident estimate ({b06} B) unexpectedly high"
        );

        let c17 = make_cfg(1024, 24, 4096, 2048, 2048, 6144);
        let b17 = c17.estimate_resident_bytes(DEFAULT_DICTATION_MAX_SEQ);
        assert!(
            b17 < MAX_DICTATION_RESIDENT_BYTES,
            "Qwen3-ASR-1.7B resident estimate ({b17} B) exceeded 1.5 GB budget"
        );
    }
}
