use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokenizers::Tokenizer;

#[allow(dead_code)]
pub const EOS_IM_END: u32 = 248_046;
#[allow(dead_code)]
pub const EOS_ENDOFTEXT: u32 = 248_044;

#[allow(dead_code)]
pub fn is_eos_token(id: u32) -> bool {
    id == EOS_IM_END || id == EOS_ENDOFTEXT
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub cache_control: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct ChatTemplateOptions {
    pub enable_thinking: bool,
    pub preserve_thinking: bool,
    pub add_generation_prompt: bool,
    pub continue_final_message: bool,
    pub reasoning_effort: Option<String>,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            preserve_thinking: false,
            add_generation_prompt: true,
            continue_final_message: false,
            reasoning_effort: None,
        }
    }
}

const DEFAULT_IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

fn render_content(content: &Option<Value>) -> String {
    render_content_with_placeholder(content, DEFAULT_IMAGE_PLACEHOLDER)
}

fn render_content_with_placeholder(content: &Option<Value>, image_placeholder: &str) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut out = String::new();
            for item in items {
                let item_type = item.get("type").and_then(|v| v.as_str());
                if matches!(item_type, Some("image_url") | Some("image") | Some("input_image")) {
                    out.push_str(image_placeholder);
                } else if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                } else if let Some(s) = item.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

fn render_muse_content(content: &Option<Value>, image_placeholder: &str) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => muse_esc(s),
        Some(Value::Array(items)) => {
            let mut out = String::new();
            for item in items {
                let item_type = item.get("type").and_then(|v| v.as_str());
                if matches!(item_type, Some("image_url") | Some("image") | Some("input_image")) {
                    out.push_str(image_placeholder);
                } else if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(&muse_esc(t));
                } else if let Some(s) = item.as_str() {
                    out.push_str(&muse_esc(s));
                }
            }
            out
        }
        Some(other) => muse_esc(&other.to_string()),
    }
}

/// Extract and decode all images referenced in OpenAI (`image_url` / `input_image`) or
/// Anthropic (`image` with `source.data` or `source.url`) content blocks, in exact
/// left-to-right appearance order matching `<|image_pad|>` placeholders emitted by `render_content`.
#[cfg(target_os = "macos")]
pub fn extract_message_images(messages: &[ChatMessage]) -> Result<Vec<Vec<u8>>, String> {
    let mut images = Vec::new();
    for msg in messages {
        let Some(Value::Array(items)) = &msg.content else {
            continue;
        };
        for item in items {
            let item_type = item.get("type").and_then(|v| v.as_str());
            match item_type {
                Some("image_url") | Some("input_image") => {
                    let src = item
                        .get("image_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                        .or_else(|| item.get("url").and_then(|u| u.as_str()))
                        .ok_or_else(|| "image_url content block missing `image_url.url`".to_string())?;
                    images.push(crate::vision::decode_image_source(src)?);
                }
                Some("image") => {
                    if let Some(source) = item.get("source") {
                        let stype = source.get("type").and_then(|v| v.as_str()).unwrap_or("base64");
                        if stype == "url" {
                            let url = source
                                .get("url")
                                .and_then(|v| v.as_str())
                                .ok_or_else(|| "Anthropic image block missing `source.url`".to_string())?;
                            images.push(crate::vision::decode_image_source(url)?);
                        } else {
                            let data = source
                                .get("data")
                                .and_then(|v| v.as_str())
                                .ok_or_else(|| "Anthropic image block missing `source.data`".to_string())?;
                            images.push(crate::vision::decode_image_source(data)?);
                        }
                    } else if let Some(src) = item.get("url").and_then(|v| v.as_str()) {
                        images.push(crate::vision::decode_image_source(src)?);
                    } else {
                        return Err("image content block missing `source` or `url`".to_string());
                    }
                }
                _ => {}
            }
        }
    }
    Ok(images)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    QwenChatMl,
    Qwen4,
    Llama3,
    Tulu,
    MistralTekken,
    MuseGlimmer,
}

pub fn detect_chat_format(model_dir: &Path) -> ChatFormat {
    if let Some(gguf_path) = crate::gguf::resolve_gguf_file(model_dir) {
        if let Ok(gf) = crate::gguf::GgufFile::open(&gguf_path) {
            return gf.detect_chat_format();
        }
    }
    if model_dir.join("tekken.json").exists() {
        return ChatFormat::MistralTekken;
    }
    if let Ok(params_text) = std::fs::read_to_string(model_dir.join("params.json")) {
        if let Ok(params_val) = serde_json::from_str::<Value>(&params_text) {
            if params_val.get("hybrid_layer_pattern").is_some() && params_val.get("gdp").is_some() {
                return ChatFormat::MistralTekken;
            }
        }
    }
    if let Ok(text) = std::fs::read_to_string(model_dir.join("config.json")) {
        if let Ok(val) = serde_json::from_str::<Value>(&text) {
            let mt = val
                .get("model_type")
                .and_then(|v| v.as_str())
                .or_else(|| {
                    val.get("text_config")
                        .and_then(|tc| tc.get("model_type"))
                        .and_then(|v| v.as_str())
                });
            match mt {
                Some("qwen4" | "qwen4_moe" | "qwen4_moe_text") => return ChatFormat::Qwen4,
                Some("muse_glimmer" | "muse_glimmer_text") => return ChatFormat::MuseGlimmer,
                Some("llama") => return ChatFormat::Llama3,
                Some("olmoe") => return ChatFormat::Tulu,
                Some("mistral_large5") | Some("mistral4") | Some("mistral5") | Some("nemochonk") => {
                    return ChatFormat::MistralTekken;
                }
                _ => {}
            }
        }
    }
    if let Ok(jinja) = std::fs::read_to_string(model_dir.join("chat_template.jinja")) {
        if jinja.contains("<|start|>assistant to=self<|message|>") {
            return ChatFormat::MuseGlimmer;
        }
        if jinja.contains("Reasoning effort is set to ") && jinja.contains("<|im_start|>tool") {
            return ChatFormat::Qwen4;
        }
    }
    ChatFormat::QwenChatMl
}

/// Detect whether the checkpoint's chat template enables `<think>` reasoning by default.
/// Returns `false` for Llama 3, Tulu, legacy non-thinking families (Qwen2, Mistral, Mixtral,
/// Phi-MoE), and non-thinking Qwen3-Coder / Qwen3-Next checkpoints whose template does not
/// contain `<think>`, and `true` for thinking-capable Qwen3/3.5/3.6/3.8/4, Muse Glimmer, and Mistral 5 models.
pub fn detect_thinking_default(model_dir: &Path, chat_format: ChatFormat) -> bool {
    if matches!(
        chat_format,
        ChatFormat::MistralTekken | ChatFormat::Qwen4 | ChatFormat::MuseGlimmer
    ) {
        return true;
    }
    if chat_format != ChatFormat::QwenChatMl {
        return false;
    }
    if let Some(gguf_path) = crate::gguf::resolve_gguf_file(model_dir) {
        if let Ok(gf) = crate::gguf::GgufFile::open(&gguf_path) {
            return gf.detect_thinking_default(chat_format);
        }
    }
    if let Ok(jinja) = std::fs::read_to_string(model_dir.join("chat_template.jinja")) {
        if !jinja.trim().is_empty() {
            return jinja.contains("<think>");
        }
    }
    if let Ok(text) = std::fs::read_to_string(model_dir.join("tokenizer_config.json")) {
        if let Ok(val) = serde_json::from_str::<Value>(&text) {
            if let Some(tpl) = val.get("chat_template").and_then(|v| v.as_str()) {
                if !tpl.trim().is_empty() {
                    return tpl.contains("<think>");
                }
            } else if let Some(arr) = val.get("chat_template").and_then(|v| v.as_array()) {
                let any_non_empty = arr.iter().any(|item| {
                    item.get("template")
                        .and_then(|v| v.as_str())
                        .is_some_and(|s| !s.trim().is_empty())
                });
                if any_non_empty {
                    return arr.iter().any(|item| {
                        item.get("template")
                            .and_then(|v| v.as_str())
                            .is_some_and(|s| s.contains("<think>"))
                    });
                }
            }
        }
    }
    if let Ok(text) = std::fs::read_to_string(model_dir.join("config.json")) {
        if let Ok(val) = serde_json::from_str::<Value>(&text) {
            let mt = val
                .get("model_type")
                .and_then(|v| v.as_str())
                .or_else(|| {
                    val.get("text_config")
                        .and_then(|tc| tc.get("model_type"))
                        .and_then(|v| v.as_str())
                })
                .map(|s| s.trim().to_ascii_lowercase());
            if matches!(
                mt.as_deref(),
                Some("qwen2" | "qwen2_moe" | "llama" | "olmoe" | "mistral" | "mixtral" | "phimoe")
            ) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod thinking_default_tests {
        use super::*;
        #[test]
        fn detects_non_thinking_qwen_coder_vs_thinking_qwen3() {
            let base = std::env::temp_dir().join(format!("sinter_think_test_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&base);
            let coder = base.join("coder");
            let think = base.join("think");
            std::fs::create_dir_all(&coder).unwrap();
            std::fs::create_dir_all(&think).unwrap();
            std::fs::write(coder.join("tokenizer_config.json"), r#"{"chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}"}"#).unwrap();
            std::fs::write(think.join("tokenizer_config.json"), r#"{"chat_template": "{% if enable_thinking %}<think>\n{% endif %}"}"#).unwrap();
            assert!(!detect_thinking_default(&coder, ChatFormat::QwenChatMl));
            assert!(detect_thinking_default(&think, ChatFormat::QwenChatMl));
            assert!(!detect_thinking_default(&think, ChatFormat::Llama3));

            let qwen2 = base.join("qwen2");
            let mistral5 = base.join("mistral5");
            std::fs::create_dir_all(&qwen2).unwrap();
            std::fs::create_dir_all(&mistral5).unwrap();
            std::fs::write(qwen2.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
            std::fs::write(mistral5.join("params.json"), r#"{"hybrid_layer_pattern":"GGS","gdp":{}}"#).unwrap();
            assert!(!detect_thinking_default(&qwen2, detect_chat_format(&qwen2)));
            assert_eq!(detect_chat_format(&mistral5), ChatFormat::MistralTekken);
            assert!(detect_thinking_default(&mistral5, detect_chat_format(&mistral5)));

            let _ = std::fs::remove_dir_all(&base);
        }
    }

fn prefix_message_content(content: &Option<Value>, prefix: &str) -> Option<Value> {
    match content {
        None | Some(Value::Null) => Some(Value::String(prefix.trim_end().to_string())),
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                Some(Value::String(String::new()))
            } else {
                Some(Value::String(format!("{prefix}{s}")))
            }
        }
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len() + 1);
            out.push(serde_json::json!({"type": "text", "text": prefix}));
            out.extend(items.iter().cloned());
            Some(Value::Array(out))
        }
        Some(other) => Some(Value::String(format!("{prefix}{other}"))),
    }
}

fn append_message_content(base: &mut Option<Value>, extra: &Option<Value>) {
    let extra_text = render_content(extra);
    let extra_trimmed = extra_text.trim();
    if extra_trimmed.is_empty() {
        return;
    }
    match base {
        None | Some(Value::Null) => {
            *base = Some(Value::String(extra_trimmed.to_string()));
        }
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                *s = extra_trimmed.to_string();
            } else {
                s.push_str("\n\n");
                s.push_str(extra_trimmed);
            }
        }
        Some(Value::Array(items)) => {
            items.push(serde_json::json!({"type": "text", "text": format!("\n\n{extra_trimmed}")}));
        }
        Some(other) => {
            let prev = other.to_string();
            *base = Some(Value::String(format!("{prev}\n\n{extra_trimmed}")));
        }
    }
}

/// Normalize chat messages across OpenAI/agent clients before applying any chat template:
/// - Maps `developer` -> `system` and `function` -> `tool` (case-insensitive).
/// - Maps any other unrecognized role -> `user` (preserving a `[<role>]\n` label).
/// - Merges consecutive leading `system` messages into a single leading `system` message.
/// - Converts mid-conversation `system` messages (e.g. context-compaction summaries) into
///   `user` messages prefixed with `[System note]\n` instead of failing with HTTP 400.
pub fn normalize_chat_messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut seen_non_system = false;

    for msg in messages {
        let raw_role = msg.role.trim();
        let lower = raw_role.to_ascii_lowercase();
        let mut norm = msg.clone();
        match lower.as_str() {
            "system" | "developer" => {
                if !seen_non_system {
                    if let Some(first) = out.first_mut() {
                        if first.role == "system" {
                            append_message_content(&mut first.content, &norm.content);
                            if first.cache_control.is_none() {
                                first.cache_control = norm.cache_control;
                            }
                            continue;
                        }
                    }
                    norm.role = "system".to_string();
                    out.push(norm);
                } else {
                    norm.role = "user".to_string();
                    norm.content = prefix_message_content(&norm.content, "[System note]\n");
                    out.push(norm);
                }
            }
            "function" | "tool" => {
                seen_non_system = true;
                norm.role = "tool".to_string();
                out.push(norm);
            }
            "user" | "assistant" => {
                seen_non_system = true;
                norm.role = lower;
                out.push(norm);
            }
            _ => {
                seen_non_system = true;
                norm.role = "user".to_string();
                if !raw_role.is_empty() {
                    let prefix = format!("[{raw_role}]\n");
                    norm.content = prefix_message_content(&norm.content, &prefix);
                }
                out.push(norm);
            }
        }
    }

    out
}

pub fn apply_llama3_chat_template(
    messages: &[ChatMessage],
    opts: &ChatTemplateOptions,
) -> Result<String, String> {
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }
    let normalized = normalize_chat_messages(messages);
    let messages = normalized.as_slice();
    let mut out = String::with_capacity(1024);
    out.push_str("<|begin_of_text|>");
    let last_idx = messages.len() - 1;
    let continuing_assistant =
        opts.continue_final_message && messages[last_idx].role == "assistant";
    for (i, msg) in messages.iter().enumerate() {
        let content = render_content(&msg.content);
        out.push_str("<|start_header_id|>");
        out.push_str(msg.role.as_str());
        out.push_str("<|end_header_id|>\n\n");
        if continuing_assistant && i == last_idx {
            out.push_str(&content);
        } else {
            out.push_str(content.trim());
            out.push_str("<|eot_id|>");
        }
    }
    if opts.add_generation_prompt && !continuing_assistant {
        out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    Ok(out)
}

pub fn apply_tulu_chat_template(
    messages: &[ChatMessage],
    opts: &ChatTemplateOptions,
) -> Result<String, String> {
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }
    let normalized = normalize_chat_messages(messages);
    let messages = normalized.as_slice();
    let mut out = String::with_capacity(1024);
    out.push_str("<|endoftext|>");
    let last_idx = messages.len() - 1;
    let continuing_assistant =
        opts.continue_final_message && messages[last_idx].role == "assistant";
    for (i, msg) in messages.iter().enumerate() {
        let content = render_content(&msg.content);
        match msg.role.as_str() {
            "system" => {
                out.push_str("<|system|>\n");
                out.push_str(content.trim());
                out.push('\n');
            }
            "user" => {
                out.push_str("<|user|>\n");
                out.push_str(content.trim());
                out.push('\n');
            }
            "assistant" => {
                out.push_str("<|assistant|>\n");
                if continuing_assistant && i == last_idx {
                    out.push_str(&content);
                } else {
                    out.push_str(content.trim());
                    out.push_str("<|endoftext|>\n");
                }
            }
            _ => {
                out.push_str("<|user|>\n");
                out.push_str(content.trim());
                out.push('\n');
            }
        }
    }
    if opts.add_generation_prompt && !continuing_assistant {
        out.push_str("<|assistant|>\n");
    }
    Ok(out)
}

pub fn apply_mistral_tekken_chat_template(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<String, String> {
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }
    let normalized = normalize_chat_messages(messages);
    let messages = normalized.as_slice();
    let mut out = String::with_capacity(1024);
    out.push_str("<s>");

    let effort = if opts.enable_thinking { "high" } else { "low" };
    out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\":\"");
    out.push_str(effort);
    out.push_str("\"}[/MODEL_SETTINGS]");

    let mut start_idx = 0usize;
    if messages[0].role == "system" {
        let sys = render_content(&messages[0].content);
        if !sys.trim().is_empty() {
            out.push_str("[SYSTEM_PROMPT]");
            out.push_str(sys.trim());
            out.push_str("[/SYSTEM_PROMPT]");
        }
        start_idx = 1;
    }

    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            out.push_str("[AVAILABLE_TOOLS]");
            out.push_str(&serde_json::to_string(tool_list).unwrap_or_else(|_| "[]".into()));
            out.push_str("[/AVAILABLE_TOOLS]");
        }
    }

    let last_idx = messages.len() - 1;
    let continuing_assistant =
        opts.continue_final_message && messages[last_idx].role == "assistant";

    for (i, msg) in messages.iter().enumerate().skip(start_idx) {
        let content = render_content(&msg.content);
        match msg.role.as_str() {
            "user" => {
                out.push_str("[INST]");
                out.push_str(content.trim());
                out.push_str("[/INST]");
            }
            "assistant" => {
                if let Some(ref rc) = msg.reasoning_content {
                    if opts.preserve_thinking && !rc.trim().is_empty() {
                        out.push_str("[THINK]");
                        out.push_str(rc.trim());
                        out.push_str("[/THINK]");
                    }
                }
                if continuing_assistant && i == last_idx {
                    out.push_str(&content);
                } else {
                    out.push_str(content.trim());
                    out.push_str("</s>");
                }
            }
            "tool" => {
                out.push_str("[TOOL_RESULTS]");
                out.push_str(content.trim());
                out.push_str("[/TOOL_RESULTS]");
            }
            _ => {
                out.push_str("[INST]");
                out.push_str(content.trim());
                out.push_str("[/INST]");
            }
        }
    }

    if opts.add_generation_prompt && !continuing_assistant && opts.enable_thinking {
        out.push_str("[THINK]");
    }
    Ok(out)
}

pub fn apply_chat_template(
    format: ChatFormat,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<String, String> {
    apply_chat_template_with_image_placeholder(format, messages, tools, opts, None)
}

pub fn apply_chat_template_with_image_placeholder(
    format: ChatFormat,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
    image_placeholder: Option<&str>,
) -> Result<String, String> {
    match format {
        ChatFormat::MuseGlimmer => {
            let ph = image_placeholder.filter(|s| !s.is_empty()).unwrap_or("<|patch|>");
            apply_muse_glimmer_chat_template_with_placeholder(messages, tools, opts, ph)
        }
        other => {
            let mut rendered = match other {
                ChatFormat::QwenChatMl => apply_qwen36_chat_template(messages, tools, opts)?,
                ChatFormat::Qwen4 => apply_qwen4_chat_template(messages, tools, opts)?,
                ChatFormat::Llama3 => apply_llama3_chat_template(messages, opts)?,
                ChatFormat::Tulu => apply_tulu_chat_template(messages, opts)?,
                ChatFormat::MistralTekken => apply_mistral_tekken_chat_template(messages, tools, opts)?,
                ChatFormat::MuseGlimmer => unreachable!(),
            };
            if let Some(ph) = image_placeholder.filter(|s| !s.is_empty() && *s != DEFAULT_IMAGE_PLACEHOLDER) {
                rendered = rendered.replace(DEFAULT_IMAGE_PLACEHOLDER, ph);
            }
            Ok(rendered)
        }
    }
}

fn muse_esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn muse_esc_header(s: &str) -> String {
    muse_esc(s).replace('\r', " ").replace('\n', " ")
}

fn muse_esc_attr(s: &str) -> String {
    muse_esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn resolve_muse_reasoning_strength(opts: &ChatTemplateOptions) -> u32 {
    if !opts.enable_thinking {
        return 8;
    }
    match opts
        .reasoning_effort
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("off" | "none" | "low" | "minimal") => 8,
        Some("medium") => 32,
        Some("xhigh" | "max") => 512,
        _ => 256,
    }
}

/// Native Rust renderer for Meta's Muse Glimmer 1.5 chat & `<atem:function_calls>` template.
/// Note: `<|begin_of_text|>` is prepended automatically by the HF tokenizer's TemplateProcessing
/// post-processor when `encode(prompt)` runs, matching `chat_template.jinja` without double BOS.
#[allow(dead_code)]
pub fn apply_muse_glimmer_chat_template(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<String, String> {
    apply_muse_glimmer_chat_template_with_placeholder(messages, tools, opts, "<|patch|>")
}

pub fn apply_muse_glimmer_chat_template_with_placeholder(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
    image_placeholder: &str,
) -> Result<String, String> {
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }
    let normalized = normalize_chat_messages(messages);
    let messages = normalized.as_slice();

    let (instructions, rest) = if matches!(messages[0].role.as_str(), "system" | "developer") {
        let txt = render_content(&messages[0].content)
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        (Some(muse_esc(&txt)), &messages[1..])
    } else {
        (None, messages)
    };

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(ref instr) = instructions {
        if !instr.is_empty() {
            sys_parts.push(instr.clone());
        }
    }

    let tool_list = tools.filter(|t| !t.is_empty());
    if let Some(tlist) = tool_list {
        let mut td = String::from(
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
             You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
             <atem:function_calls>\n\
             <atem:invoke name=\"$FUNCTION_NAME\">\n\
             <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
             ...\n\
             </atem:invoke>\n\
             </atem:function_calls>\n\n\
             String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
             Here are the functions available in JSONSchema format:\n\
             // Tool metadata\n\
             {\"name\": \"\", \"description\": \"\"}\n\
             // Function schemas",
        );
        for tool in tlist {
            let func = tool.get("function").unwrap_or(tool);
            let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let desc = func
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let mut params = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            if let Some(obj) = params.as_object_mut() {
                if obj.is_empty() {
                    obj.insert("type".into(), Value::String("object".into()));
                    obj.insert("properties".into(), Value::Object(serde_json::Map::new()));
                }
                obj.entry("additionalProperties".to_string())
                    .or_insert(Value::Bool(false));
            }
            let name_json = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into());
            let desc_json = serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".into());
            let p_json = serde_json::to_string(&params).unwrap_or_else(|_| "{}".into());
            td.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
                muse_esc(&name_json),
                muse_esc(&desc_json),
                muse_esc(&p_json)
            ));
        }
        td.push_str(
            "\n\nTool Use Constraints:\n\
             You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
        );
        sys_parts.push(td);
    }

    let has_strength = instructions
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));
    if !has_strength {
        sys_parts.push(format!(
            "Reasoning strength: {}.",
            resolve_muse_reasoning_strength(opts)
        ));
    }

    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut rec_block = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if let Some(tlist) = tool_list {
        if let Some(first_name) = tlist
            .first()
            .and_then(|t| t.get("function").unwrap_or(t).get("name"))
            .and_then(|v| v.as_str())
        {
            recipients.push(format!("\"[func_name] (e.g., {})\"", muse_esc_header(first_name)));
        }
        rec_block.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_string());
    rec_block.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: ",
    );
    rec_block.push_str(&recipients.join(", "));
    rec_block.push('.');
    sys_parts.push(rec_block);

    let mut out = String::with_capacity(2048);
    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    let last_user_idx: isize = if !opts.preserve_thinking {
        rest.iter()
            .enumerate()
            .rev()
            .find_map(|(idx, m)| (m.role == "user").then_some(idx as isize))
            .unwrap_or(-1)
    } else {
        -1
    };

    let last_idx = rest.len().saturating_sub(1);
    let continuing_assistant =
        opts.continue_final_message && rest.last().is_some_and(|m| m.role == "assistant");

    for (i, msg) in rest.iter().enumerate() {
        let raw_content = render_muse_content(&msg.content, image_placeholder);
        let end_tok = if i + 1 < rest.len() && rest[i + 1].role == msg.role {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match msg.role.as_str() {
            "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(&msg.role);
                out.push_str("<|message|>");
                out.push_str(&raw_content);
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&raw_content);
                out.push_str("<|eot|>");
            }
            "tool" => {
                let tname = "tool";
                out.push_str("<|start|>tool ");
                out.push_str(tname);
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(tname);
                out.push_str("\">\n");
                out.push_str(&raw_content);
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                if continuing_assistant && i == last_idx {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&raw_content);
                    continue;
                }
                let reasoning = if !opts.preserve_thinking && (i as isize) < last_user_idx {
                    String::new()
                } else {
                    msg.reasoning_content
                        .as_deref()
                        .map(muse_esc)
                        .unwrap_or_default()
                };
                if !reasoning.is_empty() {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(&reasoning);
                    out.push_str("<|eom|>");
                }
                if let Some(tool_calls) = msg.tool_calls.as_ref().filter(|tc| !tc.is_empty()) {
                    if !raw_content.is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(&raw_content);
                        out.push_str("<|eom|>");
                    }
                    for (tc_idx, tc_val) in tool_calls.iter().enumerate() {
                        let func = tc_val.get("function").unwrap_or(tc_val);
                        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&muse_esc_header(name));
                        out.push_str("<|message|><atem:function_calls>\n<atem:invoke name=\"");
                        out.push_str(&muse_esc_attr(name));
                        out.push_str("\">\n");
                        if let Some(args_val) = func.get("arguments") {
                            let parsed_map = match args_val {
                                Value::Object(m) => Some(m.clone()),
                                Value::String(s) => {
                                    serde_json::from_str::<serde_json::Map<String, Value>>(s).ok()
                                }
                                _ => None,
                            };
                            if let Some(map) = parsed_map {
                                for (k, v) in map {
                                    out.push_str("<atem:parameter name=\"");
                                    out.push_str(&muse_esc_attr(&k));
                                    out.push_str("\">");
                                    match v {
                                        Value::String(s) => out.push_str(&muse_esc(&s)),
                                        Value::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                                        Value::Null => out.push_str("null"),
                                        other => out.push_str(&muse_esc(
                                            &serde_json::to_string(&other).unwrap_or_default(),
                                        )),
                                    }
                                    out.push_str("</atem:parameter>\n");
                                }
                            }
                        }
                        out.push_str("</atem:invoke>\n</atem:function_calls>");
                        if tc_idx + 1 == tool_calls.len() {
                            out.push_str(end_tok);
                        } else {
                            out.push_str("<|eom|>");
                        }
                    }
                } else if !raw_content.is_empty() || reasoning.is_empty() {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&raw_content);
                    out.push_str("<|eot|>");
                }
            }
            other => {
                return Err(format!("Unexpected message role: {other}"));
            }
        }
    }

    if opts.add_generation_prompt && !continuing_assistant {
        // When tools are declared, never lock the recipient to `to=user<|message|>`, because
        // Muse Glimmer must be able to emit `<|start|>assistant to=<tool_name><|message|><atem:function_calls>...`
        // even when thinking/reasoning effort is disabled.
        if opts.enable_thinking || tool_list.is_some() {
            out.push_str("<|start|>assistant");
        } else {
            out.push_str("<|start|>assistant to=user<|message|>");
        }
    }

    Ok(out)
}

fn resolve_qwen4_effort(opts: &ChatTemplateOptions) -> &'static str {
    if !opts.enable_thinking {
        return "off";
    }
    match opts
        .reasoning_effort
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("xhigh" | "max") => "xhigh",
        Some("low" | "minimal") => "low",
        Some("off" | "none") => "off",
        _ => "high",
    }
}

fn normalize_qwen4_tool_spec(tool: &Value) -> Value {
    if let Some(obj) = tool.as_object() {
        if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function") {
            return tool.clone();
        }
        if let Some(func) = obj.get("function") {
            return serde_json::json!({ "type": "function", "function": func });
        }
    }
    serde_json::json!({ "type": "function", "function": tool })
}

/// Exact Rust implementation of Qwen4's native `chat_template.jinja` / `encoding_qwen4.py`:
/// - Leading `<|im_start|>system\nReasoning effort is set to {effort}.` (+ `# Tools` when tools exist)
/// - Separate `<|im_start|>system\n...<|im_end|>\n` for user/developer system prompt
/// - Native `<|im_start|>tool\n{content}\n<|im_end|>\n` tool turns (no legacy `<tool_response>` wrapper)
/// - Tight `<think>{reasoning}</think>{content}` assistant turns and `<|im_start|>assistant\n<think>` prompt
pub fn apply_qwen4_chat_template(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<String, String> {
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }
    let normalized = normalize_chat_messages(messages);
    let messages = normalized.as_slice();
    let effort = resolve_qwen4_effort(opts);

    let mut out = String::with_capacity(2048);

    // 1. Mandatory leading system block: reasoning effort + optional tools
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        out.push_str(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in tool_list {
            let norm = normalize_qwen4_tool_spec(tool);
            out.push_str(&serde_json::to_string(&norm).unwrap_or_default());
            out.push('\n');
        }
        out.push_str(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
    }
    out.push_str("<|im_end|>\n");

    // With preserve_thinking=false, reasoning survives only on and after the last user turn.
    let last_user_idx: isize = if !opts.preserve_thinking {
        messages
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, m)| (m.role == "user").then_some(idx as isize))
            .unwrap_or(-1)
    } else {
        -1
    };

    let last_idx = messages.len() - 1;
    let continuing_assistant =
        opts.continue_final_message && messages[last_idx].role == "assistant";

    for (i, msg) in messages.iter().enumerate() {
        let raw_content = render_content(&msg.content);
        match msg.role.as_str() {
            "system" => {
                out.push_str("<|im_start|>system\n");
                out.push_str(&raw_content);
                out.push_str("<|im_end|>\n");
            }
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&raw_content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                if continuing_assistant && i == last_idx {
                    out.push_str("<|im_start|>assistant\n");
                    if raw_content.contains("<think>") {
                        out.push_str(&raw_content);
                    } else {
                        out.push_str("<think></think>");
                        out.push_str(&raw_content);
                    }
                    continue;
                }
                let mut content = raw_content.trim().to_string();
                let mut reasoning = String::new();
                if let Some(rc) = &msg.reasoning_content {
                    reasoning = rc.clone();
                } else if let Some(end_pos) = content.find("</think>") {
                    let before = &content[..end_pos];
                    let after = &content[end_pos + "</think>".len()..];
                    let r = before
                        .trim_end_matches('\n')
                        .rsplit("<think>")
                        .next()
                        .unwrap_or("")
                        .trim_start_matches('\n');
                    reasoning = r.to_string();
                    content = after.trim().to_string();
                }
                let reasoning_out = if !opts.preserve_thinking && (i as isize) < last_user_idx {
                    ""
                } else {
                    reasoning.trim()
                };

                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning_out);
                out.push_str("</think>");
                out.push_str(&content);

                if let Some(tool_calls) = &msg.tool_calls {
                    for tc_val in tool_calls {
                        let func = tc_val.get("function").unwrap_or(tc_val);
                        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        out.push_str("<tool_call>\n<function=");
                        out.push_str(name);
                        out.push_str(">\n");
                        if let Some(args_val) = func.get("arguments") {
                            let parsed_map = match args_val {
                                Value::Object(m) => Some(m.clone()),
                                Value::String(s) => {
                                    serde_json::from_str::<serde_json::Map<String, Value>>(s).ok()
                                }
                                _ => None,
                            };
                            if let Some(map) = parsed_map {
                                for (k, v) in map {
                                    out.push_str("<parameter=");
                                    out.push_str(&k);
                                    out.push_str(">\n");
                                    match v {
                                        Value::String(s) => out.push_str(&s),
                                        other => out.push_str(
                                            &serde_json::to_string(&other).unwrap_or_default(),
                                        ),
                                    }
                                    out.push_str("\n</parameter>\n");
                                }
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&raw_content);
                out.push_str("\n<|im_end|>\n");
            }
            other => {
                return Err(format!("Unexpected message role: {other}"));
            }
        }
    }

    if opts.add_generation_prompt && !continuing_assistant {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }

    Ok(out)
}

/// Exact Rust implementation of Qwen3.6-35B-A3B's chat_template.jinja.
pub fn apply_qwen36_chat_template(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<String, String> {
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }
    let normalized = normalize_chat_messages(messages);
    let messages = normalized.as_slice();

    let mut out = String::with_capacity(2048);

    // System message & optional tools block
    if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        out.push_str("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tool_list {
            out.push('\n');
            out.push_str(&serde_json::to_string(tool).unwrap_or_default());
        }
        out.push_str("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if messages[0].role == "system" {
            let sys = render_content(&messages[0].content);
            let trimmed = sys.trim();
            if !trimmed.is_empty() {
                out.push_str("\n\n");
                out.push_str(trimmed);
            }
        }
        out.push_str("<|im_end|>\n");
    } else if messages[0].role == "system" {
        let sys = render_content(&messages[0].content);
        out.push_str("<|im_start|>system\n");
        out.push_str(sys.trim());
        out.push_str("<|im_end|>\n");
    }

    // Find last non-tool-response user query index
    let mut last_query_index = messages.len() - 1;
    for (idx, msg) in messages.iter().enumerate().rev() {
        if msg.role == "user" {
            let c = render_content(&msg.content);
            let t = c.trim();
            if !(t.starts_with("<tool_response>") && t.ends_with("</tool_response>")) {
                last_query_index = idx;
                break;
            }
        }
    }

    let last_idx = messages.len() - 1;
    let continuing_assistant =
        opts.continue_final_message && messages[last_idx].role == "assistant";

    for (i, msg) in messages.iter().enumerate() {
        let raw_content = render_content(&msg.content);
        let mut content = raw_content.trim().to_string();

        match msg.role.as_str() {
            "system" => {
                if i != 0 {
                    return Err("System message must be at the beginning.".into());
                }
            }
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                if continuing_assistant && i == last_idx {
                    out.push_str("<|im_start|>assistant\n");
                    if raw_content.contains("<think>") {
                        out.push_str(&raw_content);
                    } else {
                        out.push_str("<think>\n\n</think>\n\n");
                        out.push_str(&raw_content);
                    }
                    continue;
                }
                let mut reasoning = String::new();
                if let Some(rc) = &msg.reasoning_content {
                    reasoning = rc.clone();
                } else if let Some(end_pos) = content.find("</think>") {
                    let before = &content[..end_pos];
                    let after = &content[end_pos + "</think>".len()..];
                    let r = before
                        .trim_end_matches('\n')
                        .rsplit("<think>")
                        .next()
                        .unwrap_or("")
                        .trim_start_matches('\n');
                    reasoning = r.to_string();
                    content = after.trim_start_matches('\n').to_string();
                }
                let reasoning = reasoning.trim();

                if opts.preserve_thinking || i > last_query_index {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(reasoning);
                    out.push_str("\n</think>\n\n");
                    out.push_str(&content);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(&content);
                }

                if let Some(tool_calls) = &msg.tool_calls {
                    for (tc_idx, tc_val) in tool_calls.iter().enumerate() {
                        let func = tc_val.get("function").unwrap_or(tc_val);
                        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        if tc_idx == 0 {
                            if !content.trim().is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(name);
                        out.push_str(">\n");

                        if let Some(args_val) = func.get("arguments") {
                            let parsed_map = match args_val {
                                Value::Object(m) => Some(m.clone()),
                                Value::String(s) => serde_json::from_str::<serde_json::Map<String, Value>>(s).ok(),
                                _ => None,
                            };
                            if let Some(map) = parsed_map {
                                for (k, v) in map {
                                    out.push_str("<parameter=");
                                    out.push_str(&k);
                                    out.push_str(">\n");
                                    match v {
                                        Value::String(s) => out.push_str(&s),
                                        other => out.push_str(&serde_json::to_string(&other).unwrap_or_default()),
                                    }
                                    out.push_str("\n</parameter>\n");
                                }
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = i > 0 && messages[i - 1].role == "tool";
                let next_is_tool = i + 1 < messages.len() && messages[i + 1].role == "tool";
                if !prev_is_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(&content);
                out.push_str("\n</tool_response>");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            other => {
                return Err(format!("Unexpected message role: {other}"));
            }
        }
    }

    if opts.add_generation_prompt && !continuing_assistant {
        out.push_str("<|im_start|>assistant\n");
        if opts.enable_thinking {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }

    Ok(out)
}

enum InnerTokenizer {
    Hf(Tokenizer),
    Tekken(crate::tekken::TekkenBpe),
}

pub struct QwenTokenizer {
    inner: InnerTokenizer,
    think_start_id: Option<u32>,
    think_end_id: Option<u32>,
    tool_call_start_id: Option<u32>,
    tool_call_end_id: Option<u32>,
    muse_start_id: Option<u32>,
    muse_message_id: Option<u32>,
    muse_eom_id: Option<u32>,
}

impl QwenTokenizer {
    fn from_inner(inner: Tokenizer) -> Self {
        let think_start_id = inner.token_to_id("<think>");
        let think_end_id = inner.token_to_id("</think>");
        let tool_call_start_id = inner.token_to_id("<tool_call>");
        let tool_call_end_id = inner.token_to_id("</tool_call>");
        let muse_start_id = inner.token_to_id("<|start|>");
        let muse_message_id = inner.token_to_id("<|message|>");
        let muse_eom_id = inner.token_to_id("<|eom|>");
        Self {
            inner: InnerTokenizer::Hf(inner),
            think_start_id,
            think_end_id,
            tool_call_start_id,
            tool_call_end_id,
            muse_start_id,
            muse_message_id,
            muse_eom_id,
        }
    }

    fn from_tekken(tekken: crate::tekken::TekkenBpe) -> Self {
        let think_start_id = tekken.token_to_id("[THINK]");
        let think_end_id = tekken.token_to_id("[/THINK]");
        let tool_call_start_id = tekken.token_to_id("[TOOL_CALLS]");
        let tool_call_end_id = None;
        Self {
            inner: InnerTokenizer::Tekken(tekken),
            think_start_id,
            think_end_id,
            tool_call_start_id,
            tool_call_end_id,
            muse_start_id: None,
            muse_message_id: None,
            muse_eom_id: None,
        }
    }

    pub fn load(model_dir: &Path) -> Result<Self, String> {
        if let Some(gguf_path) = crate::gguf::resolve_gguf_file(model_dir) {
            let gf = crate::gguf::GgufFile::open(&gguf_path)?;
            let inner = gf.build_tokenizer()?;
            return Ok(Self::from_inner(inner));
        }
        let tekken_path = model_dir.join("tekken.json");
        if tekken_path.exists() {
            let tk = crate::tekken::TekkenBpe::from_file(&tekken_path)?;
            return Ok(Self::from_tekken(tk));
        }
        let path = model_dir.join("tokenizer.json");
        if path.exists() {
            let inner = Tokenizer::from_file(&path)
                .map_err(|e| format!("Failed to load tokenizer from {}: {e}", path.display()))?;
            return Ok(Self::from_inner(inner));
        }
        let vocab_path = model_dir.join("vocab.json");
        let merges_path = model_dir.join("merges.txt");
        if vocab_path.exists() && merges_path.exists() {
            let inner = Self::load_qwen_vocab_merges(model_dir, &vocab_path, &merges_path)?;
            return Ok(Self::from_inner(inner));
        }
        Err(format!(
            "Failed to load tokenizer from {} (missing tokenizer.json and vocab.json+merges.txt)",
            model_dir.display()
        ))
    }

    /// Build a Qwen2/Qwen3 ByteLevel BPE tokenizer from `vocab.json` + `merges.txt`
    /// + optional `tokenizer_config.json` (`added_tokens_decoder`), used by checkpoints
    /// such as `Qwen/Qwen3-ASR-0.6B` and `Qwen/Qwen3-ASR-1.7B` that omit `tokenizer.json`.
    fn load_qwen_vocab_merges(
        model_dir: &Path,
        vocab_path: &Path,
        merges_path: &Path,
    ) -> Result<Tokenizer, String> {
        let vocab_text = std::fs::read_to_string(vocab_path)
            .map_err(|e| format!("Failed reading {}: {e}", vocab_path.display()))?;
        let vocab_val: serde_json::Value = serde_json::from_str(&vocab_text)
            .map_err(|e| format!("Invalid {}: {e}", vocab_path.display()))?;
        let merges_text = std::fs::read_to_string(merges_path)
            .map_err(|e| format!("Failed reading {}: {e}", merges_path.display()))?;
        let merges: Vec<serde_json::Value> = merges_text
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with("#version:"))
            .map(|line| serde_json::Value::String(line.to_string()))
            .collect();

        let mut added_tokens: Vec<serde_json::Value> = Vec::new();
        let tok_cfg_path = model_dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&tok_cfg_path) {
                if let Ok(cfg_v) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(atd) = cfg_v.get("added_tokens_decoder").and_then(|x| x.as_object()) {
                        let mut entries: Vec<(u64, &serde_json::Value)> = atd
                            .iter()
                            .filter_map(|(k, v)| k.parse::<u64>().ok().map(|id| (id, v)))
                            .collect();
                        entries.sort_by_key(|(id, _)| *id);
                        for (id, v) in entries {
                            if let Some(content) = v.get("content").and_then(|c| c.as_str()) {
                                added_tokens.push(serde_json::json!({
                                    "id": id,
                                    "content": content,
                                    "single_word": v.get("single_word").and_then(|b| b.as_bool()).unwrap_or(false),
                                    "lstrip": v.get("lstrip").and_then(|b| b.as_bool()).unwrap_or(false),
                                    "rstrip": v.get("rstrip").and_then(|b| b.as_bool()).unwrap_or(false),
                                    "normalized": v.get("normalized").and_then(|b| b.as_bool()).unwrap_or(false),
                                    "special": v.get("special").and_then(|b| b.as_bool()).unwrap_or(false),
                                }));
                            }
                        }
                    }
                }
            }
        }

        let regex_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": { "type": "NFC" },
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
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": vocab_val,
                "merges": merges
            }
        });
        let bytes = serde_json::to_vec(&tok_json)
            .map_err(|e| format!("Failed serializing Qwen BPE tokenizer JSON: {e}"))?;
        Tokenizer::from_bytes(&bytes)
            .map_err(|e| format!("Failed constructing Qwen BPE tokenizer from vocab.json+merges.txt: {e}"))
    }

    pub fn think_end_id(&self) -> Option<u32> {
        self.think_end_id
    }

    pub fn tool_call_start_id(&self) -> Option<u32> {
        self.tool_call_start_id
    }

    pub fn tool_call_end_id(&self) -> Option<u32> {
        self.tool_call_end_id
    }

    #[cold]
    #[inline(never)]
    fn format_encode_err(e: impl std::fmt::Display) -> String {
        format!("Tokenizer encode failed: {e}")
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match &self.inner {
            InnerTokenizer::Hf(t) => {
                let enc = t.encode(text, true).map_err(Self::format_encode_err)?;
                Ok(enc.get_ids().to_vec())
            }
            InnerTokenizer::Tekken(tk) => tk.encode(text, true),
        }
    }

    pub fn encode_no_special(&self, text: &str) -> Result<Vec<u32>, String> {
        match &self.inner {
            InnerTokenizer::Hf(t) => {
                let enc = t.encode(text, false).map_err(Self::format_encode_err)?;
                Ok(enc.get_ids().to_vec())
            }
            InnerTokenizer::Tekken(tk) => tk.encode(text, false),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        match &self.inner {
            InnerTokenizer::Hf(t) => t
                .decode(ids, skip_special_tokens)
                .map_err(|e| format!("Tokenizer decode failed: {e}")),
            InnerTokenizer::Tekken(tk) => tk.decode(ids, skip_special_tokens),
        }
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.inner {
            InnerTokenizer::Hf(t) => t.token_to_id(token),
            InnerTokenizer::Tekken(tk) => tk.token_to_id(token),
        }
    }
}

/// UTF-8 safe incremental token stream decoder that splits `<think>...</think>` and
/// `[THINK]...[/THINK]` blocks into `reasoning_content` vs `content` deltas cleanly while
/// preserving literal control tags inside Markdown inline code spans (`` `...` ``) and
/// fenced code blocks (```` ``` ```` / `~~~`).
///
/// Formally verified by `specs/sinter_output_contract.spock` (`code_literal_think_preserved`
/// + `bug_splitter_eats_code_literal_think`).
///
/// When `has_tools` is true (or whenever the dedicated `<tool_call>` special token is emitted),
/// an unclosed `<think>` / `[THINK]` block automatically closes upon encountering `<tool_call>`
/// or `<function=` so tool-call XML never leaks into `reasoning_content` and always reaches the
/// structured tool-call parser.
pub struct StreamTextSplitter {
    tokens: Vec<u32>,
    emitted_bytes: usize,
    in_thinking: bool,
    has_tools: bool,
    in_tool_call: bool,
    tool_call_tail: String,
    pending: String,
    skip_leading_newlines: bool,
    in_inline_code_len: usize,
    in_fence: Option<(char, usize)>,
    at_line_start: bool,
    muse_header_buf: Option<String>,
    muse_saw_first_header: bool,
}

fn find_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    for i in 0..=h.len() - n.len() {
        if h[i..i + n.len()]
            .iter()
            .zip(n.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
        {
            return Some(i);
        }
    }
    None
}

fn starts_with_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    h.len() >= n.len()
        && h[..n.len()]
            .iter()
            .zip(n.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
}

fn is_ascii_case_insensitive_prefix_of(prefix: &str, target_lower: &str) -> bool {
    let p = prefix.as_bytes();
    let t = target_lower.as_bytes();
    !p.is_empty()
        && p.len() < t.len()
        && p.iter()
            .zip(t.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
}

fn count_byte_run(bytes: &[u8], start: usize, target: u8) -> usize {
    let mut i = start;
    while i < bytes.len() && bytes[i] == target {
        i += 1;
    }
    i - start
}

fn is_closing_fence_line(line: &str, fence_char: char, min_len: usize) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && i < 3 && bytes[i] == b' ' {
        i += 1;
    }
    let fc = fence_char as u8;
    let run = count_byte_run(bytes, i, fc);
    if run < min_len {
        return false;
    }
    i += run;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'\r' {
        i += 1;
    }
    i + 1 == bytes.len() && bytes[i] == b'\n'
}

fn maybe_closing_fence_prefix(fragment: &str, fence_char: char) -> bool {
    let bytes = fragment.as_bytes();
    let mut i = 0;
    while i < bytes.len() && i < 3 && bytes[i] == b' ' {
        i += 1;
    }
    if i == bytes.len() {
        return true;
    }
    let fc = fence_char as u8;
    if bytes[i] != fc {
        return false;
    }
    while i < bytes.len() && bytes[i] == fc {
        i += 1;
    }
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r') {
        i += 1;
    }
    i == bytes.len()
}

impl StreamTextSplitter {
    #[allow(dead_code)]
    pub fn new(started_in_thinking: bool) -> Self {
        Self::new_with_tools(started_in_thinking, false)
    }

    pub fn new_with_tools(started_in_thinking: bool, has_tools: bool) -> Self {
        Self {
            tokens: Vec::new(),
            emitted_bytes: 0,
            in_thinking: started_in_thinking,
            has_tools,
            in_tool_call: false,
            tool_call_tail: String::new(),
            pending: String::new(),
            skip_leading_newlines: false,
            in_inline_code_len: 0,
            in_fence: None,
            at_line_start: true,
            muse_header_buf: None,
            muse_saw_first_header: false,
        }
    }

    pub fn in_thinking(&self) -> bool {
        self.in_thinking
    }

    fn trim_tool_call_tail(&mut self) {
        if self.tool_call_tail.len() > 24 {
            let mut start = self.tool_call_tail.len() - 24;
            while start < self.tool_call_tail.len()
                && !self.tool_call_tail.is_char_boundary(start)
            {
                start += 1;
            }
            self.tool_call_tail.drain(..start);
        }
    }

    /// Push a newly generated token and return `(reasoning_delta, content_delta)`.
    pub fn push(&mut self, tok: &QwenTokenizer, id: u32) -> (String, String) {
        if tok.muse_start_id.is_some() && tok.muse_message_id.is_some() {
            // Muse Glimmer segment protocol: `<|start|>assistant to={recipient}<|message|>...<|eom|>`
            // When the generation prompt ended with `<|start|>assistant` (thinking enabled OR tools
            // declared), the very first generated tokens are the recipient header
            // (` to=self<|message|>`, ` to=user<|message|>`, or ` to=<tool_name><|message|>`).
            if (self.in_thinking || self.has_tools)
                && !self.muse_saw_first_header
                && self.muse_header_buf.is_none()
            {
                self.muse_header_buf = Some(String::new());
            }
            if tok.muse_start_id == Some(id) {
                let (r, c) = self.drain(true);
                self.in_thinking = false;
                self.muse_header_buf = Some(String::new());
                self.muse_saw_first_header = true;
                return (r, c);
            }
            if tok.muse_message_id == Some(id) {
                let hdr = self.muse_header_buf.take().unwrap_or_default();
                self.muse_saw_first_header = true;
                let recipient = hdr
                    .rsplit("to=")
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                self.in_thinking = recipient == "self";
                self.skip_leading_newlines = false;
                self.at_line_start = true;
                return (String::new(), String::new());
            }
            if tok.muse_eom_id == Some(id) {
                let (r, c) = self.drain(true);
                self.in_thinking = false;
                self.muse_header_buf = None;
                self.skip_leading_newlines = true;
                self.at_line_start = true;
                return (r, c);
            }
        }
        if tok.think_start_id == Some(id) {
            if self.in_thinking {
                return (String::new(), String::new());
            }
            if self.in_tool_call {
                return self.route_delta("<think>");
            }
            let tag = match tok.inner {
                InnerTokenizer::Tekken(_) => "[THINK]",
                InnerTokenizer::Hf(_) => "<think>",
            };
            return self.route_delta(tag);
        }
        if tok.think_end_id == Some(id) {
            if self.in_tool_call {
                return self.route_delta("</think>");
            }
            let tag = match tok.inner {
                InnerTokenizer::Tekken(_) => "[/THINK]",
                InnerTokenizer::Hf(_) => "</think>",
            };
            return self.route_delta(tag);
        }
        if tok.tool_call_start_id == Some(id) {
            if self.in_thinking {
                let reason_tail = std::mem::take(&mut self.pending);
                self.in_thinking = false;
                self.in_tool_call = true;
                self.tool_call_tail.clear();
                self.skip_leading_newlines = false;
                self.at_line_start = false;
                self.in_inline_code_len = 0;
                self.in_fence = None;
                return (reason_tail, "<tool_call>".to_string());
            }
            if self.skip_leading_newlines {
                let trim_len = self.pending.len() - self.pending.trim_start_matches('\n').len();
                if trim_len > 0 {
                    self.pending.drain(..trim_len);
                }
                self.skip_leading_newlines = false;
            }
            let mut out = std::mem::take(&mut self.pending);
            out.push_str("<tool_call>");
            self.in_tool_call = true;
            self.tool_call_tail.clear();
            self.at_line_start = false;
            self.in_inline_code_len = 0;
            self.in_fence = None;
            return (String::new(), out);
        }
        if tok.tool_call_end_id == Some(id) {
            if !self.in_thinking {
                let mut out = std::mem::take(&mut self.pending);
                out.push_str("</tool_call>");
                self.in_tool_call = false;
                self.tool_call_tail.clear();
                self.at_line_start = false;
                return (String::new(), out);
            }
            // Special `</tool_call>` inside thinking shouldn't leak raw into reasoning
            return (String::new(), String::new());
        }
        self.tokens.push(id);
        let full = match tok.decode(&self.tokens, true) {
            Ok(s) => s,
            Err(_) => return (String::new(), String::new()),
        };

        // Hold back incomplete UTF-8 sequences (tokenizers emits U+FFFD at the tail when incomplete)
        let safe_end = if full.ends_with('\u{FFFD}') {
            full.len().saturating_sub('\u{FFFD}'.len_utf8())
        } else {
            full.len()
        };

        if safe_end <= self.emitted_bytes {
            return (String::new(), String::new());
        }

        let new_text = full[self.emitted_bytes..safe_end].to_string();
        self.emitted_bytes = safe_end;

        if let Some(ref mut hdr) = self.muse_header_buf {
            hdr.push_str(&new_text);
            return (String::new(), String::new());
        }

        self.route_delta(&new_text)
    }

    pub fn flush(&mut self) -> (String, String) {
        self.drain(true)
    }

    pub fn route_delta(&mut self, delta: &str) -> (String, String) {
        if delta.is_empty() {
            return (String::new(), String::new());
        }
        self.pending.push_str(delta);
        self.drain(false)
    }

    fn drain(&mut self, flush_all: bool) -> (String, String) {
        const THINK_OPEN: &str = "<think>";
        const THINK_CLOSE: &str = "</think>";
        const MISTRAL_THINK_OPEN: &str = "[THINK]";
        const MISTRAL_THINK_CLOSE: &str = "[/THINK]";
        const TOOL_OPEN: &str = "<tool_call>";
        const FN_OPEN: &str = "<function=";

        let mut reasoning = String::new();
        let mut content = String::new();

        while !self.pending.is_empty() {
            if self.in_thinking {
                // Currently inside `<think>` / `[THINK]`: watch for `</think>`, `[/THINK]`,
                // literal `<tool_call>`, and (when tools are declared) bare `<function=` across
                // token boundaries so tool-call XML never leaks into `reasoning_content`.
                let mut earliest: Option<(usize, usize, bool)> = None; // (pos, tag_len, strip_tag)
                if let Some(p) = find_ascii_case_insensitive(&self.pending, THINK_CLOSE) {
                    earliest = Some((p, THINK_CLOSE.len(), true));
                }
                if let Some(p) = self.pending.find(MISTRAL_THINK_CLOSE) {
                    if earliest.is_none_or(|(ep, _, _)| p < ep) {
                        earliest = Some((p, MISTRAL_THINK_CLOSE.len(), true));
                    }
                }
                if let Some(p) = self.pending.find(TOOL_OPEN) {
                    if earliest.is_none_or(|(ep, _, _)| p < ep) {
                        earliest = Some((p, TOOL_OPEN.len(), false));
                    }
                }
                if self.has_tools {
                    if let Some(p) = self.pending.find(FN_OPEN) {
                        if earliest.is_none_or(|(ep, _, _)| p < ep) {
                            earliest = Some((p, FN_OPEN.len(), false));
                        }
                    }
                }

                if let Some((pos, tag_len, strip_tag)) = earliest {
                    reasoning.push_str(&self.pending[..pos]);
                    self.in_thinking = false;
                    self.in_inline_code_len = 0;
                    self.in_fence = None;
                    if strip_tag {
                        self.pending.drain(..pos + tag_len);
                        self.skip_leading_newlines = true;
                        self.at_line_start = true;
                    } else {
                        // Keep `<tool_call>` or `<function=` intact in content for ToolCallStreamParser
                        let matched = &self.pending[pos..pos + tag_len];
                        if matched == TOOL_OPEN {
                            self.in_tool_call = true;
                            self.tool_call_tail.clear();
                        }
                        content.push_str(matched);
                        self.pending.drain(..pos + tag_len);
                        self.skip_leading_newlines = false;
                        self.at_line_start = false;
                    }
                    continue;
                }

                if flush_all {
                    reasoning.push_str(&self.pending);
                    self.pending.clear();
                    break;
                }

                // Hold back trailing bytes that could be a partial prefix of any active trigger tag
                let bytes = self.pending.as_bytes();
                let mut hold = 0usize;
                for len in (1..THINK_CLOSE.len().min(bytes.len() + 1)).rev() {
                    let suffix = &bytes[bytes.len() - len..];
                    if suffix
                        .iter()
                        .zip(THINK_CLOSE.as_bytes().iter())
                        .all(|(&a, &b)| a.to_ascii_lowercase() == b)
                    {
                        hold = hold.max(len);
                        break;
                    }
                }
                let exact_tags: &[&str] = if self.has_tools {
                    &[MISTRAL_THINK_CLOSE, TOOL_OPEN, FN_OPEN]
                } else {
                    &[MISTRAL_THINK_CLOSE, TOOL_OPEN]
                };
                for tag in exact_tags {
                    for len in (1..tag.len().min(bytes.len() + 1)).rev() {
                        if bytes.ends_with(&tag.as_bytes()[..len]) {
                            hold = hold.max(len);
                            break;
                        }
                    }
                }
                let emit_len = self.pending.len() - hold;
                if emit_len > 0 {
                    reasoning.push_str(&self.pending[..emit_len]);
                    self.pending.drain(..emit_len);
                }
                break;
            }

            // Inside an active `<tool_call>...</tool_call>` block: emit verbatim immediately with
            // ZERO holdback on `<`, `</`, `` ` ``, or `[` so `ToolCallGuard` stays in strict
            // token-for-token lockstep and parameter values containing `<think>` or code fences
            // never corrupt splitter state.
            if self.in_tool_call {
                let chunk = std::mem::take(&mut self.pending);
                self.at_line_start = chunk.ends_with('\n');
                content.push_str(&chunk);
                self.tool_call_tail.push_str(&chunk);
                if self.tool_call_tail.contains("</tool_call>") {
                    self.in_tool_call = false;
                    self.tool_call_tail.clear();
                } else {
                    self.trim_tool_call_tail();
                }
                break;
            }

            // Outside thinking: trim leading newlines immediately following a stripped `</think>` / `[/THINK]`.
            if self.skip_leading_newlines {
                let trim_len = self.pending.len() - self.pending.trim_start_matches('\n').len();
                if trim_len > 0 {
                    self.pending.drain(..trim_len);
                    self.at_line_start = true;
                }
                if self.pending.is_empty() {
                    break;
                }
                self.skip_leading_newlines = false;
            }

            // Inside a Markdown fenced code block (``` or ~~~): emit verbatim until matching closing fence.
            if let Some((fence_char, fence_len)) = self.in_fence {
                if let Some(nl_idx) = self.pending.find('\n') {
                    let line = self.pending[..=nl_idx].to_string();
                    self.pending.drain(..=nl_idx);
                    if self.at_line_start && is_closing_fence_line(&line, fence_char, fence_len) {
                        self.in_fence = None;
                    }
                    content.push_str(&line);
                    self.at_line_start = true;
                    continue;
                }
                if flush_all {
                    self.at_line_start = self.pending.ends_with('\n');
                    content.push_str(&self.pending);
                    self.pending.clear();
                    self.in_fence = None;
                    break;
                }
                if self.at_line_start && maybe_closing_fence_prefix(&self.pending, fence_char) {
                    break;
                }
                self.at_line_start = false;
                content.push_str(&self.pending);
                self.pending.clear();
                break;
            }

            // Inside a Markdown inline code span (`...` or ``...``): emit verbatim until exact matching backtick run.
            if self.in_inline_code_len > 0 {
                let Some(bt_idx) = self.pending.find('`') else {
                    self.at_line_start = self.pending.ends_with('\n');
                    content.push_str(&self.pending);
                    self.pending.clear();
                    break;
                };
                if bt_idx > 0 {
                    let chunk = &self.pending[..bt_idx];
                    self.at_line_start = chunk.ends_with('\n');
                    content.push_str(chunk);
                    self.pending.drain(..bt_idx);
                }
                let run_len = count_byte_run(self.pending.as_bytes(), 0, b'`');
                if run_len == self.pending.len() && !flush_all {
                    // Hold split backtick run across chunk boundaries so run length is counted accurately.
                    break;
                }
                content.push_str(&self.pending[..run_len]);
                self.at_line_start = false;
                self.pending.drain(..run_len);
                if run_len == self.in_inline_code_len {
                    self.in_inline_code_len = 0;
                }
                continue;
            }

            // Outside think, outside fence, outside inline code.
            // Check for Markdown fenced code opener at start of line (0-3 spaces + ``` or ~~~).
            if self.at_line_start {
                let bytes = self.pending.as_bytes();
                let mut sp = 0;
                while sp < bytes.len() && sp < 3 && bytes[sp] == b' ' {
                    sp += 1;
                }
                if sp == bytes.len() && !flush_all {
                    break;
                }
                if sp < bytes.len() && (bytes[sp] == b'`' || bytes[sp] == b'~') {
                    let fence_byte = bytes[sp];
                    let fence_char = fence_byte as char;
                    let run_len = count_byte_run(bytes, sp, fence_byte);
                    if sp + run_len == bytes.len() && !flush_all {
                        break;
                    }
                    if run_len >= 3 {
                        if let Some(rel_nl) = self.pending[sp + run_len..].find('\n') {
                            let nl_idx = sp + run_len + rel_nl;
                            let info_str = &self.pending[sp + run_len..=nl_idx];
                            // CommonMark: backtick fence info string cannot contain backticks.
                            if fence_byte == b'`' && info_str.contains('`') {
                                if sp > 0 {
                                    content.push_str(&self.pending[..sp]);
                                    self.at_line_start = false;
                                    self.pending.drain(..sp);
                                }
                            } else {
                                self.in_fence = Some((fence_char, run_len));
                                content.push_str(&self.pending[..=nl_idx]);
                                self.at_line_start = true;
                                self.pending.drain(..=nl_idx);
                                continue;
                            }
                        } else {
                            if !flush_all {
                                break;
                            }
                            self.in_fence = Some((fence_char, run_len));
                            self.at_line_start = self.pending.ends_with('\n');
                            content.push_str(&self.pending);
                            self.pending.clear();
                            break;
                        }
                    }
                }
            }

            // Find next interesting delimiter in normal prose: `<`, `[`, `` ` ``, or `\n`.
            let next_idx = self
                .pending
                .as_bytes()
                .iter()
                .position(|&b| matches!(b, b'<' | b'[' | b'`' | b'\n'));
            let Some(next_idx) = next_idx else {
                let plain = std::mem::take(&mut self.pending);
                self.at_line_start = plain.ends_with('\n');
                content.push_str(&plain);
                if self.has_tools {
                    self.tool_call_tail.push_str(&plain);
                    if self.tool_call_tail.contains("<tool_call>") {
                        self.in_tool_call = true;
                        self.tool_call_tail.clear();
                    } else {
                        self.trim_tool_call_tail();
                    }
                }
                break;
            };
            if next_idx > 0 {
                let plain = self.pending[..next_idx].to_string();
                self.at_line_start = plain.ends_with('\n');
                content.push_str(&plain);
                self.pending.drain(..next_idx);
                if self.has_tools {
                    self.tool_call_tail.push_str(&plain);
                    if self.tool_call_tail.contains("<tool_call>") {
                        self.in_tool_call = true;
                        self.tool_call_tail.clear();
                        continue;
                    } else {
                        self.trim_tool_call_tail();
                    }
                }
            }

            match self.pending.as_bytes()[0] {
                b'\n' => {
                    content.push('\n');
                    self.at_line_start = true;
                    self.pending.drain(..1);
                    if self.has_tools {
                        self.tool_call_tail.push('\n');
                        self.trim_tool_call_tail();
                    }
                }
                b'`' => {
                    let run_len = count_byte_run(self.pending.as_bytes(), 0, b'`');
                    if run_len == self.pending.len() && !flush_all {
                        break;
                    }
                    content.push_str(&self.pending[..run_len]);
                    self.at_line_start = false;
                    self.pending.drain(..run_len);
                    self.in_inline_code_len = run_len;
                }
                b'<' => {
                    if self.pending.starts_with(TOOL_OPEN) {
                        content.push_str(TOOL_OPEN);
                        self.pending.drain(..TOOL_OPEN.len());
                        self.in_tool_call = true;
                        self.tool_call_tail.clear();
                        self.at_line_start = false;
                    } else if starts_with_ascii_case_insensitive(&self.pending, THINK_OPEN) {
                        self.pending.drain(..THINK_OPEN.len());
                        self.in_thinking = true;
                        self.skip_leading_newlines = false;
                    } else if starts_with_ascii_case_insensitive(&self.pending, THINK_CLOSE) {
                        // Strip stray outside-code `</think>`
                        self.pending.drain(..THINK_CLOSE.len());
                    } else if !flush_all
                        && (is_ascii_case_insensitive_prefix_of(&self.pending, THINK_OPEN)
                            || is_ascii_case_insensitive_prefix_of(&self.pending, THINK_CLOSE))
                    {
                        break;
                    } else {
                        content.push('<');
                        self.at_line_start = false;
                        self.pending.drain(..1);
                        if self.has_tools {
                            self.tool_call_tail.push('<');
                            self.trim_tool_call_tail();
                        }
                    }
                }
                b'[' => {
                    if self.pending.starts_with(MISTRAL_THINK_OPEN) {
                        self.pending.drain(..MISTRAL_THINK_OPEN.len());
                        self.in_thinking = true;
                        self.skip_leading_newlines = false;
                    } else if self.pending.starts_with(MISTRAL_THINK_CLOSE) {
                        // Strip stray outside-code `[/THINK]`
                        self.pending.drain(..MISTRAL_THINK_CLOSE.len());
                    } else if !flush_all
                        && (MISTRAL_THINK_OPEN.starts_with(&self.pending)
                            || MISTRAL_THINK_CLOSE.starts_with(&self.pending))
                    {
                        break;
                    } else {
                        content.push('[');
                        self.at_line_start = false;
                        self.pending.drain(..1);
                    }
                }
                _ => unreachable!(),
            }
        }

        (reasoning, content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assistant_prefill_continue_final_message_formats_all_chat_templates() {
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Write a short story.".into())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(Value::String("Sure, here is the opening: ".into())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
        ];
        let opts = ChatTemplateOptions {
            enable_thinking: true,
            preserve_thinking: false,
            add_generation_prompt: false,
            continue_final_message: true,
            reasoning_effort: None,
        };

        let qwen = apply_chat_template(ChatFormat::QwenChatMl, &msgs, None, &opts).unwrap();
        assert!(
            qwen.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\nSure, here is the opening: "),
            "unexpected Qwen prefill: {qwen:?}"
        );
        assert!(!qwen.ends_with("<|im_end|>\n"));

        let llama = apply_chat_template(ChatFormat::Llama3, &msgs, None, &opts).unwrap();
        assert!(
            llama.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\nSure, here is the opening: "),
            "unexpected Llama3 prefill: {llama:?}"
        );
        assert!(!llama.ends_with("<|eot_id|>"));

        let tulu = apply_chat_template(ChatFormat::Tulu, &msgs, None, &opts).unwrap();
        assert!(
            tulu.ends_with("<|assistant|>\nSure, here is the opening: "),
            "unexpected Tulu prefill: {tulu:?}"
        );

        // Explicit <think> prefill preserves open thinking block
        let msgs_think = vec![
            msgs[0].clone(),
            ChatMessage {
                role: "assistant".into(),
                content: Some(Value::String("<think>\nLet me plan".into())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
        ];
        let qwen_think =
            apply_chat_template(ChatFormat::QwenChatMl, &msgs_think, None, &opts).unwrap();
        assert!(
            qwen_think.ends_with("<|im_start|>assistant\n<think>\nLet me plan"),
            "unexpected Qwen <think> prefill: {qwen_think:?}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn vision_blocks_render_qwen4_placeholders_and_extract_images() {
        let b64_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(serde_json::json!([
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64_png}")}},
                    {"type": "text", "text": "What color is this?"}
                ])),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(serde_json::json!([
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_png}},
                    {"type": "text", "text": "And this one?"}
                ])),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
        ];
        let opts = ChatTemplateOptions::default();
        let rendered = apply_chat_template(ChatFormat::QwenChatMl, &msgs, None, &opts).unwrap();
        assert_eq!(
            rendered.matches("<|vision_start|><|image_pad|><|vision_end|>").count(),
            2
        );
        let imgs = extract_message_images(&msgs).unwrap();
        assert_eq!(imgs.len(), 2);
        assert_eq!(&imgs[0][..4], b"\x89PNG");
        assert_eq!(imgs[0], imgs[1]);
    }

    #[test]
    fn normalizes_developer_function_unknown_and_mid_conversation_system_roles() {
        let mk = |role: &str, text: &str| ChatMessage {
            role: role.to_string(),
            content: Some(Value::String(text.to_string())),
            reasoning_content: None,
            tool_calls: None,
            cache_control: None,
        };
        let msgs = vec![
            mk("developer", "You are a helpful coding assistant."),
            mk("system", "Always answer concisely."),
            mk("user", "Read main.rs"),
            mk("assistant", "Checking now."),
            mk("function", r#"{"ok":true}"#),
            mk("system", "Context compacted: previous 12 turns summarized."),
            mk("critic", "Double check edge cases."),
            mk("user", "Continue."),
        ];
        let opts = ChatTemplateOptions::default();
        let rendered = apply_chat_template(ChatFormat::QwenChatMl, &msgs, None, &opts)
            .expect("must not fail with 400 on developer/function/mid-system/unknown roles");

        // Leading developer + system merged into single leading system block
        assert!(
            rendered.starts_with(
                "<|im_start|>system\nYou are a helpful coding assistant.\n\nAlways answer concisely.<|im_end|>\n"
            ),
            "unexpected leading system block: {rendered}"
        );
        // Legacy `function` mapped to tool_response
        assert!(rendered.contains("<tool_response>\n{\"ok\":true}\n</tool_response>"));
        // Mid-conversation system converted to user note instead of rejecting
        assert!(rendered.contains(
            "<|im_start|>user\n[System note]\nContext compacted: previous 12 turns summarized.<|im_end|>\n"
        ));
        // Unknown role converted to labeled user message instead of rejecting
        assert!(rendered.contains("<|im_start|>user\n[critic]\nDouble check edge cases.<|im_end|>\n"));
        // Also works on Llama3 and Tulu without error
        assert!(apply_chat_template(ChatFormat::Llama3, &msgs, None, &opts).is_ok());
        assert!(apply_chat_template(ChatFormat::Tulu, &msgs, None, &opts).is_ok());
    }

    #[test]
    fn splitter_exits_thinking_on_leaked_tool_call_xml_and_special_token() {
        // 1. Bare `<function=Bash>` streamed char-by-char inside unclosed `<think>` when tools exist
        let mut sp = StreamTextSplitter::new_with_tools(true, true);
        let stream = "I should run bash.\n<function=Bash>\n<parameter=command>ls -la</parameter>\n</function>";
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in stream.chars() {
            let (r, c) = sp.route_delta(&ch.to_string());
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (rf, cf) = sp.flush();
        reasoning.push_str(&rf);
        content.push_str(&cf);
        assert!(!sp.in_thinking(), "must exit thinking on leaked <function=");
        assert_eq!(reasoning, "I should run bash.\n");
        assert!(
            content.starts_with("<function=Bash>") && content.ends_with("</function>"),
            "tool XML must route to content: {content:?}"
        );
        assert!(!reasoning.contains("<function="), "XML must not leak into reasoning");

        // 2. Literal `<tool_call>` inside `<think>` closes thinking even without `has_tools`
        let mut sp2 = StreamTextSplitter::new_with_tools(true, false);
        let mut r2 = String::new();
        let mut c2 = String::new();
        for chunk in ["Plan", " done.<tool", "_call><function=Read></function></tool_call>"] {
            let (r, c) = sp2.route_delta(chunk);
            r2.push_str(&r);
            c2.push_str(&c);
        }
        let (rf, cf) = sp2.flush();
        r2.push_str(&rf);
        c2.push_str(&cf);
        assert!(!sp2.in_thinking());
        assert_eq!(r2, "Plan done.");
        assert_eq!(c2, "<tool_call><function=Read></function></tool_call>");

        // 3. Without tools, prose mentioning `<function=foo>` stays safely in reasoning
        let mut sp3 = StreamTextSplitter::new_with_tools(true, false);
        let (r3a, c3a) = sp3.route_delta("Note: <function=foo> is syntax.</think>\nAnswer");
        let (r3b, c3b) = sp3.flush();
        assert_eq!(format!("{r3a}{r3b}"), "Note: <function=foo> is syntax.");
        assert_eq!(format!("{c3a}{c3b}"), "Answer");
    }

    fn feed_char_by_char(started_in_thinking: bool, has_tools: bool, input: &str) -> (String, String) {
        let mut sp = StreamTextSplitter::new_with_tools(started_in_thinking, has_tools);
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in input.chars() {
            let (r, c) = sp.route_delta(&ch.to_string());
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (rf, cf) = sp.flush();
        reasoning.push_str(&rf);
        content.push_str(&cf);
        (reasoning, content)
    }

    #[test]
    fn splitter_preserves_literal_tags_in_inline_code_and_fenced_blocks_char_by_char() {
        // 1. Inline single-backtick and double-backtick spans streamed 1 char at a time
        let inline_input = "Use `<think>`, `</think>`, `<tool_call>`, `[THINK]`, `[/THINK]`, and ``<think>nested `tick`</think>`` safely.";
        let (r, c) = feed_char_by_char(false, false, inline_input);
        assert_eq!(r, "", "inline code tags must never enter reasoning");
        assert_eq!(c, inline_input, "inline code tags must survive verbatim");

        // 2. Backtick fenced code block streamed 1 char at a time, followed by a real `<think>` block
        let fenced_input = "Example:\n```xml\n<think>foo</think>\n[THINK]bar[/THINK]\n<tool_call>x</tool_call>\n```\n<think>real thought</think>\nVisible answer.";
        let (r, c) = feed_char_by_char(false, false, fenced_input);
        assert_eq!(r, "real thought");
        assert_eq!(
            c,
            "Example:\n```xml\n<think>foo</think>\n[THINK]bar[/THINK]\n<tool_call>x</tool_call>\n```\nVisible answer."
        );

        // 3. Tilde fenced code block (~~~) streamed 1 char at a time
        let tilde_input = "~~~md\n<think>keep me</think>\n~~~\nAfter tilde";
        let (r, c) = feed_char_by_char(false, false, tilde_input);
        assert_eq!(r, "");
        assert_eq!(c, tilde_input);

        // 4. Started in thinking -> closes -> immediately emits fenced code block with literal `<think>`
        let after_think = "Plan first.</think>\n```xml\n<think>literal</think>\n```\nDone";
        let (r, c) = feed_char_by_char(true, false, after_think);
        assert_eq!(r, "Plan first.");
        assert_eq!(c, "```xml\n<think>literal</think>\n```\nDone");

        // 5. Mistral `[THINK]...[/THINK]` blocks outside code spans + literal `[THINK]` in prose links
        let mistral = "[THINK]check step 1[/THINK]\nRead [think](https://example.com) and `[THINK]` carefully.";
        let (r, c) = feed_char_by_char(false, false, mistral);
        assert_eq!(r, "check step 1");
        assert_eq!(c, "Read [think](https://example.com) and `[THINK]` carefully.");

        // 6. CommonMark triple-backtick inline span on a single line (info string contains backticks)
        let triple_inline = "Literal ```<think>x</think>``` inline.";
        let (r, c) = feed_char_by_char(false, false, triple_inline);
        assert_eq!(r, "");
        assert_eq!(c, triple_inline);

        // 7. Orphan outside-code `</think>` and `[/THINK]` are stripped while inside-code ones stay
        let orphan = "Before </think> `</think>` [/THINK] `[/THINK]` After";
        let (r, c) = feed_char_by_char(false, false, orphan);
        assert_eq!(r, "");
        assert_eq!(c, "Before  `</think>`  `[/THINK]` After");
    }

    #[test]
    fn splitter_push_preserves_special_think_token_ids_inside_markdown_code() {
        use std::str::FromStr;

        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 8, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 9, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 10, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 11, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Fuse"},
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "Use ": 0,
                    "`": 1,
                    " and\n": 2,
                    "```xml\n": 3,
                    "foo": 4,
                    "\n```\n": 5,
                    "real": 6,
                    "\nDone": 7
                },
                "unk_token": "foo"
            }
        });
        let inner = Tokenizer::from_str(&tok_json.to_string()).unwrap();
        let tok = QwenTokenizer::from_inner(inner);
        let id_think = tok.think_start_id.expect("<think> special token");
        let id_end = tok.think_end_id.expect("</think> special token");

        // Token stream: "Use " "`" <think> "`" " and\n" "```xml\n" <think> "foo" </think> "\n```\n" <think> "real" </think> "\nDone"
        let seq = [0, 1, id_think, 1, 2, 3, id_think, 4, id_end, 5, id_think, 6, id_end, 7];
        let mut sp = StreamTextSplitter::new_with_tools(false, false);
        let mut reasoning = String::new();
        let mut content = String::new();
        for id in seq {
            let (r, c) = sp.push(&tok, id);
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (rf, cf) = sp.flush();
        reasoning.push_str(&rf);
        content.push_str(&cf);

        assert_eq!(reasoning, "real");
        assert_eq!(
            content,
            "Use `<think>` and\n```xml\n<think>foo</think>\n```\nDone"
        );
    }

    #[test]
    fn splitter_does_not_hold_back_xml_angle_brackets_inside_tool_call_for_guard_lockstep() {
        use crate::schema_guard::ToolCallGuard;
        use std::str::FromStr;

        // Reproduce the exact Qwen4 token boundaries: `<tool_call>`, `\n`, `<`, `function`, `=`,
        // `recall_memory`, `>`, `\n`, `<`, `parameter`, `=`, `query`, `>`, `\n`, `ws`, `\n`,
        // `</`, `parameter`, `>`, `\n`, `</`, `function`, `>`, `\n`, `</tool_call>`.
        // Previously `<` and `</` were buffered as prefixes of `<think>`/`</think>`, leaving
        // ToolCallGuard desynchronized on the very next token (`function`/`parameter`) and
        // forcing a duplicate `<`, `{`, or `\n`!
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 12, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 13, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 14, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 15, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Fuse"},
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "Thinking": 0,
                    "\n": 1,
                    "<": 2,
                    "function": 3,
                    "=": 4,
                    "recall_memory": 5,
                    ">": 6,
                    "parameter": 7,
                    "query": 8,
                    "ws-123": 9,
                    "</": 10,
                    "```": 11
                },
                "unk_token": "Thinking"
            }
        });
        let inner = Tokenizer::from_str(&tok_json.to_string()).unwrap();
        let tok = QwenTokenizer::from_inner(inner);
        let id_think_end = tok.think_end_id.expect("</think> special token");
        let id_tc_open = tok.tool_call_start_id.expect("<tool_call> special token");
        let id_tc_close = tok.tool_call_end_id.expect("</tool_call> special token");
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "recall_memory",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]
                }
            }
        })];
        let mut tg = ToolCallGuard::from_tools(&tools).unwrap();
        let mut sp = StreamTextSplitter::new_with_tools(true, true);

        // Full token stream: Thinking </think> \n <tool_call> \n < function = recall_memory > \n
        //   < parameter = query > \n ws-123 \n </ parameter > \n </ function > \n </tool_call>
        let seq: Vec<u32> = vec![
            0, id_think_end, 1, id_tc_open, 1, 2, 3, 4, 5, 6, 1, 2, 7, 4, 8, 6, 1, 9, 1, 10, 7, 6,
            1, 10, 3, 6, 1, id_tc_close,
        ];
        let mut full_content = String::new();
        for &id in &seq {
            if !sp.in_thinking() && tg.is_inside_tool_call() {
                let piece = ToolCallGuard::decode_token_piece(&tok, id).unwrap();
                assert!(
                    tg.can_accept_inside(&piece),
                    "ToolCallGuard desynced and rejected valid token id={id} piece={piece:?} after content={full_content:?}"
                );
            }
            let (_r, c) = sp.push(&tok, id);
            if !c.is_empty() {
                tg.feed(&c);
                full_content.push_str(&c);
            }
            // Specifically verify `<` (id=2) and `</` (id=10) are emitted immediately inside tool_call
            if id == 2 || id == 10 {
                assert!(
                    !c.is_empty(),
                    "StreamTextSplitter held back XML token id={id} inside <tool_call>"
                );
            }
        }
        assert!(!tg.is_inside_tool_call());
        assert_eq!(
            full_content,
            "<tool_call>\n<function=recall_memory>\n<parameter=query>\nws-123\n</parameter>\n</function>\n</tool_call>"
        );

        // Also verify literal `<think>` and triple-backticks inside tool parameters stay verbatim
        // in content and never flip the splitter back into thinking or code-fence mode.
        let mut sp2 = StreamTextSplitter::new_with_tools(false, true);
        let mut r2 = String::new();
        let mut c2 = String::new();
        for piece in [
            "<tool_call>",
            "\n",
            "<",
            "function=recall_memory>\n<parameter=query>\n",
            "```md\n<think>literal</think>\n```\n",
            "</",
            "parameter>\n</",
            "function>\n</tool_call>",
        ] {
            let (r, c) = sp2.route_delta(piece);
            if piece == "<" || piece == "</" {
                assert!(!c.is_empty(), "held back {piece:?} inside literal <tool_call>");
            }
            r2.push_str(&r);
            c2.push_str(&c);
        }
        assert!(r2.is_empty(), "tool parameter must not leak into reasoning: {r2:?}");
        assert!(c2.contains("```md\n<think>literal</think>\n```"));
    }

    #[test]
    fn qwen4_chat_template_matches_native_protocol_and_detects_model_type() {
        let dir = std::env::temp_dir().join(format!("sinter-qwen4-fmt-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}"#,
        )
        .unwrap();
        assert_eq!(detect_chat_format(&dir), ChatFormat::Qwen4);
        assert!(detect_thinking_default(&dir, ChatFormat::Qwen4));
        let _ = std::fs::remove_dir_all(&dir);

        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String("You are Mahi.".into())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Check memory".into())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(Value::String(String::new())),
                reasoning_content: Some("Need memory".into()),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "recall_memory", "arguments": "{\"query\":\"test\"}"}
                })]),
                cache_control: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(Value::String(r#"{"hits":[]}"#.into())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
        ];
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "recall_memory", "parameters": {"type": "object"}}
        })];
        let opts = ChatTemplateOptions {
            enable_thinking: true,
            preserve_thinking: false,
            add_generation_prompt: true,
            continue_final_message: false,
            reasoning_effort: Some("high".into()),
        };
        let rendered = apply_chat_template(ChatFormat::Qwen4, &msgs, Some(&tools), &opts).unwrap();
        assert!(rendered.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n"));
        assert!(rendered.contains("<|im_end|>\n<|im_start|>system\nYou are Mahi.<|im_end|>\n"));
        assert!(rendered.contains("<|im_start|>tool\n{\"hits\":[]}\n<|im_end|>\n"));
        assert!(!rendered.contains("<tool_response>"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));

        let opts_off = ChatTemplateOptions {
            enable_thinking: false,
            reasoning_effort: Some("off".into()),
            ..opts
        };
        let rendered_off =
            apply_chat_template(ChatFormat::Qwen4, &msgs[..2], None, &opts_off).unwrap();
        assert!(rendered_off.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"));
        assert!(rendered_off.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn muse_glimmer_chat_template_renders_segments_tools_and_thinking_toggle() {
        let dir = std::env::temp_dir().join(format!("sinter_muse_tpl_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#,
        )
        .unwrap();
        assert_eq!(detect_chat_format(&dir), ChatFormat::MuseGlimmer);
        assert!(detect_thinking_default(&dir, ChatFormat::MuseGlimmer));
        let _ = std::fs::remove_dir_all(&dir);

        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String("Be concise.".into())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Weather in Tokyo?".into())),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            },
        ];
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })];
        let opts = ChatTemplateOptions {
            enable_thinking: true,
            preserve_thinking: false,
            add_generation_prompt: true,
            continue_final_message: false,
            reasoning_effort: Some("low".into()),
        };
        let rendered =
            apply_chat_template(ChatFormat::MuseGlimmer, &msgs, Some(&tools), &opts).unwrap();
        assert!(rendered.starts_with("<|start|>system<|message|>"));
        assert!(rendered.contains("Reasoning strength: 8."));
        assert!(rendered.contains("<atem:function_calls>"));
        assert!(rendered.contains("<|start|>user<|message|>Weather in Tokyo?<|eot|>"));
        assert!(rendered.ends_with("<|start|>assistant"));

        let opts_off = ChatTemplateOptions {
            enable_thinking: false,
            ..opts
        };
        let rendered_off =
            apply_chat_template(ChatFormat::MuseGlimmer, &msgs, None, &opts_off).unwrap();
        assert!(rendered_off.ends_with("<|start|>assistant to=user<|message|>"));

        // With tools present and enable_thinking=false, recipient must remain unlocked so
        // Muse Glimmer can emit `to=<tool_name><|message|><atem:function_calls>...`.
        let rendered_off_tools =
            apply_chat_template(ChatFormat::MuseGlimmer, &msgs, Some(&tools), &opts_off).unwrap();
        assert!(rendered_off_tools.ends_with("<|start|>assistant"));
    }

    #[test]
    fn muse_glimmer_stream_splitter_parses_tool_recipient_when_thinking_disabled() {
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 1, "content": "<|start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|message|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|eom|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<|start|>": 1,
                    "<|message|>": 2,
                    "<|eom|>": 3,
                    " to=get_weather": 4,
                    "<atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls>": 5
                },
                "unk_token": "<unk>"
            }
        });
        let inner = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
        let tok = QwenTokenizer::from_inner(inner);
        assert_eq!(tok.muse_start_id, Some(1));
        assert_eq!(tok.muse_message_id, Some(2));
        assert_eq!(tok.muse_eom_id, Some(3));

        // Thinking disabled, tools enabled: prompt ended at `<|start|>assistant`, so the first
        // emitted header ` to=get_weather<|message|>` must be stripped cleanly without leaking
        // into content or reasoning, leaving the `<atem:function_calls>` payload in content.
        let mut sp = StreamTextSplitter::new_with_tools(false, true);
        let mut reasoning = String::new();
        let mut content = String::new();
        for id in [4u32, 2, 5, 3] {
            let (r, c) = sp.push(&tok, id);
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (rf, cf) = sp.flush();
        reasoning.push_str(&rf);
        content.push_str(&cf);

        assert!(reasoning.is_empty(), "expected no reasoning when thinking disabled, got {reasoning:?}");
        assert!(
            !content.contains("to=get_weather"),
            "recipient header leaked into content: {content:?}"
        );
        assert!(
            content.contains("<atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls>"),
            "tool call payload missing from content: {content:?}"
        );
    }
}
