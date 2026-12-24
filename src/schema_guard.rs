use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde_json::Value;

use crate::tokenizer::QwenTokenizer;

/// Lightweight, deterministic JSON Schema representation compiled once per request.
#[derive(Debug, Clone)]
pub enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        enum_vals: Option<Vec<String>>,
    },
    Array {
        items: Box<SchemaNode>,
    },
    Object {
        properties: BTreeMap<String, SchemaNode>,
        required: BTreeSet<String>,
        additional_properties: bool,
    },
    AnyOf(Vec<SchemaNode>),
}

impl SchemaNode {
    pub fn from_json(val: &Value, strict_default: bool) -> Self {
        Self::from_json_with_defs(val, val, strict_default, 0)
    }

    fn from_json_with_defs(val: &Value, root: &Value, strict_default: bool, depth: usize) -> Self {
        if depth > 24 {
            return SchemaNode::Any;
        }
        if let Some(ref_path) = val.get("$ref").and_then(Value::as_str) {
            if let Some(resolved) = resolve_json_pointer(root, ref_path) {
                return Self::from_json_with_defs(resolved, root, strict_default, depth + 1);
            }
        }
        if let Some(alts) = val
            .get("anyOf")
            .or_else(|| val.get("oneOf"))
            .and_then(Value::as_array)
        {
            let nodes: Vec<SchemaNode> = alts
                .iter()
                .map(|a| Self::from_json_with_defs(a, root, strict_default, depth + 1))
                .collect();
            if !nodes.is_empty() {
                return SchemaNode::AnyOf(nodes);
            }
        }
        if let Some(enum_arr) = val.get("enum").and_then(Value::as_array) {
            let strs: Vec<String> = enum_arr
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect();
            if strs.len() == enum_arr.len() && !strs.is_empty() {
                return SchemaNode::String {
                    enum_vals: Some(strs),
                };
            }
        }
        if let Some(types) = val.get("type").and_then(Value::as_array) {
            let nodes: Vec<SchemaNode> = types
                .iter()
                .filter_map(Value::as_str)
                .map(|t| {
                    let mut single = val.clone();
                    if let Some(obj) = single.as_object_mut() {
                        obj.insert("type".into(), Value::String(t.to_string()));
                    }
                    Self::from_json_with_defs(&single, root, strict_default, depth + 1)
                })
                .collect();
            if nodes.len() == 1 {
                if let Some(only) = nodes.into_iter().next() {
                    return only;
                }
            } else if !nodes.is_empty() {
                return SchemaNode::AnyOf(nodes);
            }
        }

        let ty = val.get("type").and_then(Value::as_str).or_else(|| {
            if val.get("properties").is_some() {
                Some("object")
            } else if val.get("items").is_some() {
                Some("array")
            } else {
                None
            }
        });

        match ty {
            Some("null") => SchemaNode::Null,
            Some("boolean") => SchemaNode::Boolean,
            Some("integer") => SchemaNode::Integer,
            Some("number") => SchemaNode::Number,
            Some("string") => SchemaNode::String { enum_vals: None },
            Some("array") => {
                let items = val
                    .get("items")
                    .map(|i| Self::from_json_with_defs(i, root, strict_default, depth + 1))
                    .unwrap_or(SchemaNode::Any);
                SchemaNode::Array {
                    items: Box::new(items),
                }
            }
            Some("object") => {
                let mut properties = BTreeMap::new();
                if let Some(props) = val.get("properties").and_then(Value::as_object) {
                    for (k, v) in props {
                        properties.insert(
                            k.clone(),
                            Self::from_json_with_defs(v, root, strict_default, depth + 1),
                        );
                    }
                }
                let mut required = BTreeSet::new();
                if let Some(req) = val.get("required").and_then(Value::as_array) {
                    for item in req {
                        if let Some(k) = item.as_str() {
                            required.insert(k.to_string());
                        }
                    }
                }
                let additional_properties = match val.get("additionalProperties") {
                    Some(Value::Bool(b)) => *b,
                    Some(Value::Object(_)) => true,
                    _ => !(strict_default && !properties.is_empty()),
                };
                SchemaNode::Object {
                    properties,
                    required,
                    additional_properties,
                }
            }
            _ => SchemaNode::Any,
        }
    }

    pub fn open_object() -> Self {
        SchemaNode::Object {
            properties: BTreeMap::new(),
            required: BTreeSet::new(),
            additional_properties: true,
        }
    }
}

fn resolve_json_pointer<'a>(root: &'a Value, ptr: &str) -> Option<&'a Value> {
    let rest = ptr.strip_prefix("#/")?;
    let mut cur = root;
    for seg in rest.split('/') {
        cur = cur.get(seg)?;
    }
    Some(cur)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjStage {
    ExpectKeyOrClose,
    ExpectColon,
    ExpectValue,
    ExpectCommaOrClose,
    ExpectKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrStage {
    ExpectItemOrClose,
    ExpectCommaOrClose,
    ExpectItem,
}

#[derive(Debug, Clone)]
enum Frame {
    ExpectValue(SchemaNode),
    Object {
        properties: BTreeMap<String, SchemaNode>,
        required: BTreeSet<String>,
        additional_properties: bool,
        seen: BTreeSet<String>,
        stage: ObjStage,
        pending_key: Option<String>,
    },
    Array {
        item: SchemaNode,
        stage: ArrStage,
    },
    String {
        escape: bool,
        hex_rem: u8,
        buf: String,
        allowed: Option<Vec<String>>,
        is_object_key: bool,
    },
    Number {
        integer_only: bool,
        buf: String,
    },
    Literal {
        target: &'static [u8],
        pos: usize,
    },
}

/// Exact incremental JSON Schema validator & token-level logit masker.
/// Supports `response_format: { "type": "json_object" }` and
/// `response_format: { "type": "json_schema", "json_schema": { "schema": ... } }`.
#[derive(Debug, Clone)]
pub struct JsonSchemaGuard {
    stack: Vec<Frame>,
    done: bool,
}

impl JsonSchemaGuard {
    pub fn from_response_format(rf: &Value) -> Option<Self> {
        let kind = rf.get("type").and_then(Value::as_str)?;
        match kind {
            "json_object" => Some(Self::new(SchemaNode::open_object())),
            "json_schema" => {
                let js = rf.get("json_schema").unwrap_or(rf);
                let strict = js.get("strict").and_then(Value::as_bool).unwrap_or(true);
                let schema = js
                    .get("schema")
                    .map(|s| SchemaNode::from_json(s, strict))
                    .unwrap_or_else(SchemaNode::open_object);
                Some(Self::new(schema))
            }
            _ => None,
        }
    }

    pub fn new(root: SchemaNode) -> Self {
        Self {
            stack: vec![Frame::ExpectValue(root)],
            done: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn can_accept(&self, piece: &str) -> bool {
        let mut trial = self.clone();
        trial.try_feed(piece)
    }

    pub fn feed(&mut self, piece: &str) {
        let _ = self.try_feed(piece);
    }

    pub fn try_feed(&mut self, piece: &str) -> bool {
        for b in piece.bytes() {
            if !self.step_byte(b) {
                return false;
            }
        }
        true
    }

    fn finish_value(&mut self) {
        if self.stack.is_empty() {
            self.done = true;
            return;
        }
        match self.stack.last_mut() {
            Some(Frame::Object { stage, .. }) => {
                *stage = ObjStage::ExpectCommaOrClose;
            }
            Some(Frame::Array { stage, .. }) => {
                *stage = ArrStage::ExpectCommaOrClose;
            }
            _ => {}
        }
    }

    fn allowed_start_byte(node: &SchemaNode, b: u8) -> bool {
        match node {
            SchemaNode::Any => matches!(b, b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n'),
            SchemaNode::Null => b == b'n',
            SchemaNode::Boolean => b == b't' || b == b'f',
            SchemaNode::Integer | SchemaNode::Number => b == b'-' || b.is_ascii_digit(),
            SchemaNode::String { .. } => b == b'"',
            SchemaNode::Array { .. } => b == b'[',
            SchemaNode::Object { .. } => b == b'{',
            SchemaNode::AnyOf(alts) => alts.iter().any(|a| Self::allowed_start_byte(a, b)),
        }
    }

    fn pick_branch(node: SchemaNode, b: u8) -> Option<SchemaNode> {
        match node {
            SchemaNode::AnyOf(alts) => alts
                .into_iter()
                .find(|a| Self::allowed_start_byte(a, b)),
            other => {
                if Self::allowed_start_byte(&other, b) {
                    Some(other)
                } else {
                    None
                }
            }
        }
    }

    fn start_value(&mut self, node: SchemaNode, b: u8) -> bool {
        let Some(chosen) = Self::pick_branch(node, b) else {
            return false;
        };
        match chosen {
            SchemaNode::Any => match b {
                b'{' => self.stack.push(Frame::Object {
                    properties: BTreeMap::new(),
                    required: BTreeSet::new(),
                    additional_properties: true,
                    seen: BTreeSet::new(),
                    stage: ObjStage::ExpectKeyOrClose,
                    pending_key: None,
                }),
                b'[' => self.stack.push(Frame::Array {
                    item: SchemaNode::Any,
                    stage: ArrStage::ExpectItemOrClose,
                }),
                b'"' => self.stack.push(Frame::String {
                    escape: false,
                    hex_rem: 0,
                    buf: String::new(),
                    allowed: None,
                    is_object_key: false,
                }),
                b'-' | b'0'..=b'9' => {
                    let mut buf = String::new();
                    buf.push(b as char);
                    self.stack.push(Frame::Number {
                        integer_only: false,
                        buf,
                    });
                }
                b't' => self.stack.push(Frame::Literal {
                    target: b"true",
                    pos: 1,
                }),
                b'f' => self.stack.push(Frame::Literal {
                    target: b"false",
                    pos: 1,
                }),
                b'n' => self.stack.push(Frame::Literal {
                    target: b"null",
                    pos: 1,
                }),
                _ => return false,
            },
            SchemaNode::Null => {
                if b != b'n' {
                    return false;
                }
                self.stack.push(Frame::Literal {
                    target: b"null",
                    pos: 1,
                });
            }
            SchemaNode::Boolean => match b {
                b't' => self.stack.push(Frame::Literal {
                    target: b"true",
                    pos: 1,
                }),
                b'f' => self.stack.push(Frame::Literal {
                    target: b"false",
                    pos: 1,
                }),
                _ => return false,
            },
            SchemaNode::Integer => {
                let mut buf = String::new();
                buf.push(b as char);
                self.stack.push(Frame::Number {
                    integer_only: true,
                    buf,
                });
            }
            SchemaNode::Number => {
                let mut buf = String::new();
                buf.push(b as char);
                self.stack.push(Frame::Number {
                    integer_only: false,
                    buf,
                });
            }
            SchemaNode::String { enum_vals } => {
                self.stack.push(Frame::String {
                    escape: false,
                    hex_rem: 0,
                    buf: String::new(),
                    allowed: enum_vals,
                    is_object_key: false,
                });
            }
            SchemaNode::Array { items } => {
                self.stack.push(Frame::Array {
                    item: *items,
                    stage: ArrStage::ExpectItemOrClose,
                });
            }
            SchemaNode::Object {
                properties,
                required,
                additional_properties,
            } => {
                self.stack.push(Frame::Object {
                    properties,
                    required,
                    additional_properties,
                    seen: BTreeSet::new(),
                    stage: ObjStage::ExpectKeyOrClose,
                    pending_key: None,
                });
            }
            SchemaNode::AnyOf(_) => unreachable!(),
        }
        true
    }

    fn number_complete(buf: &str) -> bool {
        if buf.is_empty() || buf == "-" {
            return false;
        }
        buf.as_bytes()
            .last()
            .is_some_and(|last| last.is_ascii_digit())
    }

    fn step_byte(&mut self, b: u8) -> bool {
        if self.done {
            return b.is_ascii_whitespace();
        }
        loop {
            let Some(top) = self.stack.last_mut() else {
                self.done = true;
                return b.is_ascii_whitespace();
            };
            match top {
                Frame::ExpectValue(_) => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    let Some(Frame::ExpectValue(node)) = self.stack.pop() else {
                        return false;
                    };
                    return self.start_value(node, b);
                }
                Frame::Literal { target, pos } => {
                    if b == target[*pos] {
                        *pos += 1;
                        if *pos == target.len() {
                            self.stack.pop();
                            self.finish_value();
                        }
                        return true;
                    }
                    return false;
                }
                Frame::Number { integer_only, buf } => {
                    let valid_cont = if b.is_ascii_digit() {
                        // Reject leading zero like `01` or `-01`
                        !(buf == "0" || buf == "-0")
                    } else if !*integer_only && b == b'.' {
                        !buf.contains('.')
                            && !buf.contains('e')
                            && !buf.contains('E')
                            && Self::number_complete(buf)
                    } else if !*integer_only && (b == b'e' || b == b'E') {
                        !buf.contains('e')
                            && !buf.contains('E')
                            && Self::number_complete(buf)
                    } else if !*integer_only && (b == b'+' || b == b'-') {
                        matches!(buf.as_bytes().last(), Some(b'e' | b'E'))
                    } else {
                        false
                    };
                    if valid_cont {
                        buf.push(b as char);
                        return true;
                    }
                    // Delimiter ends the number if it is complete; re-process `b` in parent frame!
                    if !Self::number_complete(buf) {
                        return false;
                    }
                    self.stack.pop();
                    self.finish_value();
                    continue;
                }
                Frame::String {
                    escape,
                    hex_rem,
                    buf,
                    allowed,
                    is_object_key,
                } => {
                    if *hex_rem > 0 {
                        if !b.is_ascii_hexdigit() {
                            return false;
                        }
                        *hex_rem -= 1;
                        return true;
                    }
                    if *escape {
                        *escape = false;
                        match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                                if allowed.is_none() {
                                    return true;
                                }
                                let ch = match b {
                                    b'"' => '"',
                                    b'\\' => '\\',
                                    b'/' => '/',
                                    b'n' => '\n',
                                    b'r' => '\r',
                                    b't' => '\t',
                                    _ => return false,
                                };
                                buf.push(ch);
                                if let Some(list) = allowed {
                                    return list.iter().any(|cand| cand.starts_with(buf.as_str()));
                                }
                                return true;
                            }
                            b'u' => {
                                *hex_rem = 4;
                                return allowed.is_none();
                            }
                            _ => return false,
                        }
                    }
                    if b == b'\\' {
                        *escape = true;
                        return true;
                    }
                    if b == b'"' {
                        if let Some(list) = allowed {
                            if !list.iter().any(|cand| cand == buf.as_str()) {
                                return false;
                            }
                        }
                        let key_str = buf.clone();
                        let was_key = *is_object_key;
                        self.stack.pop();
                        if was_key {
                            if let Some(Frame::Object {
                                stage,
                                pending_key,
                                seen,
                                ..
                            }) = self.stack.last_mut()
                            {
                                seen.insert(key_str.clone());
                                *pending_key = Some(key_str);
                                *stage = ObjStage::ExpectColon;
                            }
                        } else {
                            self.finish_value();
                        }
                        return true;
                    }
                    if b < 0x20 {
                        return false;
                    }
                    if allowed.is_some() || *is_object_key {
                        buf.push(b as char);
                        if let Some(list) = allowed {
                            if !list.iter().any(|cand| cand.starts_with(buf.as_str())) {
                                return false;
                            }
                        }
                    }
                    return true;
                }
                Frame::Object {
                    properties,
                    required,
                    additional_properties,
                    seen,
                    stage,
                    pending_key,
                } => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    match *stage {
                        ObjStage::ExpectKeyOrClose | ObjStage::ExpectKey => {
                            if b == b'}' && *stage == ObjStage::ExpectKeyOrClose {
                                if !required.is_subset(seen) {
                                    return false;
                                }
                                self.stack.pop();
                                self.finish_value();
                                return true;
                            }
                            if b != b'"' {
                                return false;
                            }
                            let allowed_keys = if !*additional_properties {
                                let rem: Vec<String> = properties
                                    .keys()
                                    .filter(|k| !seen.contains(*k))
                                    .cloned()
                                    .collect();
                                if rem.is_empty() {
                                    return false;
                                }
                                Some(rem)
                            } else {
                                None
                            };
                            self.stack.push(Frame::String {
                                escape: false,
                                hex_rem: 0,
                                buf: String::new(),
                                allowed: allowed_keys,
                                is_object_key: true,
                            });
                            return true;
                        }
                        ObjStage::ExpectColon => {
                            if b != b':' {
                                return false;
                            }
                            *stage = ObjStage::ExpectValue;
                            let key = pending_key.take().unwrap_or_default();
                            let val_schema = properties
                                .get(&key)
                                .cloned()
                                .unwrap_or(SchemaNode::Any);
                            self.stack.push(Frame::ExpectValue(val_schema));
                            return true;
                        }
                        ObjStage::ExpectValue => {
                            // Handled by pushed ExpectValue frame
                            return false;
                        }
                        ObjStage::ExpectCommaOrClose => match b {
                            b',' => {
                                if !*additional_properties
                                    && properties.keys().all(|k| seen.contains(k))
                                {
                                    return false;
                                }
                                *stage = ObjStage::ExpectKey;
                                return true;
                            }
                            b'}' => {
                                if !required.is_subset(seen) {
                                    return false;
                                }
                                self.stack.pop();
                                self.finish_value();
                                return true;
                            }
                            _ => return false,
                        },
                    }
                }
                Frame::Array { item, stage } => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    match *stage {
                        ArrStage::ExpectItemOrClose => {
                            if b == b']' {
                                self.stack.pop();
                                self.finish_value();
                                return true;
                            }
                            let item_schema = item.clone();
                            self.stack.push(Frame::ExpectValue(item_schema));
                            continue;
                        }
                        ArrStage::ExpectItem => {
                            let item_schema = item.clone();
                            self.stack.push(Frame::ExpectValue(item_schema));
                            continue;
                        }
                        ArrStage::ExpectCommaOrClose => match b {
                            b',' => {
                                *stage = ArrStage::ExpectItem;
                                return true;
                            }
                            b']' => {
                                self.stack.pop();
                                self.finish_value();
                                return true;
                            }
                            _ => return false,
                        },
                    }
                }
            }
        }
    }

    /// Constrain a sampled token against the active JSON Schema.
    /// Fast path (~1 us): returns `tok` untouched when already valid.
    pub fn constrain_token(
        &self,
        tok: u32,
        logits: &[f32],
        tokenizer: &QwenTokenizer,
        eos_ids: &[u32],
    ) -> u32 {
        if self.done || logits.is_empty() {
            return tok;
        }
        if !eos_ids.contains(&tok) {
            if let Ok(piece) = tokenizer.decode(&[tok], true) {
                if !piece.is_empty() && self.can_accept(&piece) {
                    return tok;
                }
            }
        }
        // Scan top-128 logits in descending order for the highest-scoring schema-valid token.
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(129);
        let mut min_val = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if top.len() < 128 || val > min_val {
                top.push((i as u32, val));
                if top.len() > 128 {
                    if let Some((mi, _)) = top.iter().enumerate().min_by(|a, b| {
                        a.1 .1
                            .partial_cmp(&b.1 .1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        top.swap_remove(mi);
                    }
                    min_val = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                }
            }
        }
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (cand_id, _) in top {
            if eos_ids.contains(&cand_id) {
                continue;
            }
            if let Ok(piece) = tokenizer.decode(&[cand_id], true) {
                if !piece.is_empty() && self.can_accept(&piece) {
                    return cand_id;
                }
            }
        }
        // Deterministic structural fallback for exact syntax tokens (`"`, `:`, `,`, `}`, `]`, `{`, `[`).
        for lit in ["\"", ":", ",", "}", "]", "{", "[", "true", "false", "null", "0"] {
            if self.can_accept(lit) {
                if let Ok(ids) = tokenizer.encode_no_special(lit) {
                    if ids.len() == 1 {
                        return ids[0];
                    }
                }
            }
        }
        tok
    }
}

/// Declared schema for one OpenAI/Anthropic tool passed to `sinter`.
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub params: BTreeMap<String, SchemaNode>,
    pub required: BTreeSet<String>,
}

/// Incremental Qwen XML `<tool_call>` guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveCallKind {
    ToolCall,
    BareFunction,
}

/// Grammar-constrained tool-call guard for Qwen XML (`<tool_call><function=...>` and bare
/// Live repo-path & symbol grounding constraints compiled once per request.
/// When supplied on `/v1/chat/completions` (or `/v1/e2ee/chat/completions`), `ToolCallGuard`
/// constrains `path` and `symbol` tool-call arguments token-by-token in `O(log N)` time so the
/// model cannot hallucinate nonexistent file paths or symbol names at decode time.
/// `write_file` / `create_file` are always exempt so creating new files remains unconstrained.
#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize)]
pub struct RepoGroundingConstraints {
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default)]
    pub symbols: Vec<String>,
    #[serde(default)]
    pub path_tools: Vec<String>,
    #[serde(default)]
    pub symbol_tools: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CompiledRepoGrounding {
    paths: Vec<String>,
    symbols: Vec<String>,
    path_tools: BTreeSet<String>,
    symbol_tools: BTreeSet<String>,
}

fn normalize_grounded_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed == "." || trimmed == "./" {
        return ".".to_string();
    }
    let stripped = trimmed.strip_prefix("./").unwrap_or(trimmed);
    stripped.trim_end_matches('/').to_string()
}

fn is_file_creation_tool(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let short = lower.rsplit('/').next().unwrap_or(&lower);
    matches!(short, "write_file" | "writefile" | "create_file" | "write")
}

impl CompiledRepoGrounding {
    pub fn from_constraints(c: RepoGroundingConstraints) -> Option<Self> {
        let mut path_set: BTreeSet<String> = BTreeSet::new();
        for raw in c.paths {
            let norm = normalize_grounded_path(&raw);
            if norm.is_empty() {
                continue;
            }
            path_set.insert(norm.clone());
            // Include every ancestor directory prefix + "." so directory targets
            // (e.g. `search_files(path="src")` or `code_symbols(path=".")`) stay valid.
            let mut cur = norm.as_str();
            while let Some(slash) = cur.rfind('/') {
                let parent = &cur[..slash];
                if !parent.is_empty() {
                    path_set.insert(parent.to_string());
                }
                cur = parent;
            }
        }
        if !path_set.is_empty() {
            path_set.insert(".".to_string());
        }

        let mut sym_set: BTreeSet<String> = BTreeSet::new();
        for raw in c.symbols {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            sym_set.insert(trimmed.to_string());
            if let Some((_, leaf)) = trimmed.rsplit_once('.') {
                if !leaf.is_empty() {
                    sym_set.insert(leaf.to_string());
                }
            }
        }

        if path_set.is_empty() && sym_set.is_empty() {
            return None;
        }

        let mut path_tools: BTreeSet<String> = if c.path_tools.is_empty() {
            ["read_file", "edit_file", "code_symbols", "search_files"]
                .into_iter()
                .map(str::to_string)
                .collect()
        } else {
            c.path_tools
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };
        // Never block brand-new file creation tools.
        path_tools.retain(|t| !is_file_creation_tool(t));

        let symbol_tools: BTreeSet<String> = if c.symbol_tools.is_empty() {
            ["code_symbols"].into_iter().map(str::to_string).collect()
        } else {
            c.symbol_tools
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };

        Some(Self {
            paths: path_set.into_iter().collect(),
            symbols: sym_set.into_iter().collect(),
            path_tools,
            symbol_tools,
        })
    }

    pub fn constrains_param(&self, fn_name: &str, pname: &str) -> bool {
        if is_file_creation_tool(fn_name) {
            return false;
        }
        if pname == "path" && !self.paths.is_empty() && self.path_tools.contains(fn_name) {
            return true;
        }
        if pname == "symbol" && !self.symbols.is_empty() && self.symbol_tools.contains(fn_name) {
            return true;
        }
        false
    }

    fn has_prefix(sorted: &[String], prefix: &str) -> bool {
        if prefix.is_empty() {
            return true;
        }
        let idx = sorted.partition_point(|s| s.as_str() < prefix);
        sorted.get(idx).is_some_and(|s| s.starts_with(prefix))
    }

    fn has_exact(sorted: &[String], exact: &str) -> bool {
        sorted.binary_search_by(|s| s.as_str().cmp(exact)).is_ok()
    }

    pub fn allows_param_prefix(&self, fn_name: &str, pname: &str, raw_prefix: &str) -> bool {
        if !self.constrains_param(fn_name, pname) {
            return true;
        }
        let trimmed = raw_prefix.trim_start();
        if trimmed.is_empty() {
            return true;
        }
        let (val_part, tag_part) = match trimmed.find('<') {
            Some(lt) => (&trimmed[..lt], Some(&trimmed[lt..])),
            None => (trimmed, None),
        };
        if let Some(tag) = tag_part {
            if !"</parameter>".starts_with(tag) {
                return false;
            }
        }
        let has_trailing_ws = val_part.len() != val_part.trim_end().len();
        let v = val_part.trim_end();
        let must_be_complete = tag_part.is_some() || has_trailing_ws;
        if must_be_complete {
            return self.allows_param_exact(fn_name, pname, v);
        }
        if pname == "path" {
            let norm = if v == "." || v == "./" {
                ".".to_string()
            } else {
                v.strip_prefix("./").unwrap_or(v).to_string()
            };
            if norm.is_empty() {
                return true;
            }
            Self::has_prefix(&self.paths, &norm)
        } else {
            Self::has_prefix(&self.symbols, v)
        }
    }

    pub fn allows_param_exact(&self, fn_name: &str, pname: &str, raw_val: &str) -> bool {
        if !self.constrains_param(fn_name, pname) {
            return true;
        }
        if pname == "path" {
            let norm = normalize_grounded_path(raw_val);
            Self::has_exact(&self.paths, &norm)
        } else {
            Self::has_exact(&self.symbols, raw_val.trim())
        }
    }
}

/// `<function=...>`) as well as JSON-format `<tool_call>{"name": ..., "arguments": ...}</tool_call>`.
/// Stays completely passive during prose and `<think>`, activating only once a tool call opens
/// to enforce declared tool names, unique declared parameter names, enum/scalar types, required
/// parameters before `</function>`, live repo-path/symbol grounding, and clean tag closure.
#[derive(Debug, Clone)]
pub struct ToolCallGuard {
    tools: Arc<BTreeMap<String, ToolSpec>>,
    denied_targets: Arc<Vec<String>>,
    repo_grounding: Option<Arc<CompiledRepoGrounding>>,
    active_buf: String,
    active_kind: Option<ActiveCallKind>,
    /// True when `active_buf` is currently inside an unclosed free-form string/any
    /// `<parameter=...>` value (enables O(1) zero-allocation fast-path validation).
    in_free_string_param: bool,
}

/// Returns true if a tool name performs mutating file/shell operations that must respect
/// compaction-pinned negative constraints (`denied_targets`).
pub fn is_mutating_tool_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let short = lower.rsplit('/').next().unwrap_or(&lower);
    matches!(
        short,
        "write"
            | "write_file"
            | "writefile"
            | "create_file"
            | "edit"
            | "edit_file"
            | "editfile"
            | "replace_file_content"
            | "multi_edit"
            | "multiedit"
            | "multi_replace_file_content"
            | "patch"
            | "apply_patch"
            | "delete"
            | "delete_file"
            | "rm"
            | "remove"
            | "remove_file"
            | "unlink"
            | "mv"
            | "move_file"
            | "rename"
            | "bash"
            | "run_command"
            | "shell"
            | "exec"
            | "terminal"
    ) || short.contains("write")
        || short.contains("edit")
        || short.contains("delete")
        || short.contains("remove")
        || short.contains("patch")
}

/// Check if a candidate parameter/argument text references any normalized denied target
/// (e.g. `.bin`, `data/weights.bin`, `fixtures/`).
pub fn find_denied_target_match<'a>(text: &str, denied_targets: &'a [String]) -> Option<&'a str> {
    if denied_targets.is_empty() || text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    for target in denied_targets {
        let t = target.trim().to_ascii_lowercase();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('.') {
            // Extension or dotfile check: require non-alphanumeric boundary (or end-of-string)
            // after the extension so `.bin` matches `foo.bin`, `foo.bin"`, `foo.bin/` cleanly
            // without false positives on `.binary_config` unless it's a prefix boundary.
            let mut search_from = 0usize;
            while let Some(rel) = lower[search_from..].find(&t) {
                let end_idx = search_from + rel + t.len();
                let next_ok = match lower.as_bytes().get(end_idx) {
                    None => true,
                    Some(&b) => !b.is_ascii_alphanumeric(),
                };
                if next_ok {
                    return Some(target.as_str());
                }
                search_from += rel + 1;
            }
        } else if lower.contains(&t) {
            return Some(target.as_str());
        }
    }
    None
}

/// Post-parse safety check for completed JSON/XML tool calls on mutating tools.
pub fn check_parsed_tool_call_denied(
    fn_name: &str,
    args_json: &str,
    denied_targets: &[String],
) -> Option<String> {
    if denied_targets.is_empty() || !is_mutating_tool_name(fn_name) {
        return None;
    }
    find_denied_target_match(args_json, denied_targets).map(|m| m.to_string())
}

impl ToolCallGuard {
    pub fn from_tools(tools_json: &[Value]) -> Option<Self> {
        let mut tools = BTreeMap::new();
        for tool in tools_json {
            let func = tool.get("function").unwrap_or(tool);
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut params = BTreeMap::new();
            let mut required = BTreeSet::new();
            if let Some(p_obj) = func.get("parameters") {
                if let Some(props) = p_obj.get("properties").and_then(Value::as_object) {
                    for (k, v) in props {
                        params.insert(k.clone(), SchemaNode::from_json(v, false));
                    }
                }
                if let Some(req) = p_obj.get("required").and_then(Value::as_array) {
                    for r in req {
                        if let Some(k) = r.as_str() {
                            required.insert(k.to_string());
                        }
                    }
                }
            }
            tools.insert(
                name.to_string(),
                ToolSpec {
                    params,
                    required,
                },
            );
        }
        if tools.is_empty() {
            None
        } else {
            Some(Self {
                tools: Arc::new(tools),
                denied_targets: Arc::new(Vec::new()),
                repo_grounding: None,
                active_buf: String::new(),
                active_kind: None,
                in_free_string_param: false,
            })
        }
    }

    /// Attach compaction-derived denied file extensions/paths so mutating tool calls
    /// are guarded token-by-token against touching off-limits targets.
    pub fn with_denied_targets(mut self, targets: Vec<String>) -> Self {
        let cleaned: Vec<String> = targets
            .into_iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| t.len() >= 2)
            .collect();
        self.denied_targets = Arc::new(cleaned);
        self.refresh_free_string_state();
        self
    }

    /// Attach live repository file paths and symbol names so grounded tools (`read_file`,
    /// `edit_file`, `code_symbols`, `search_files`) cannot emit hallucinated paths or symbols.
    pub fn with_repo_grounding(mut self, grounding: Option<RepoGroundingConstraints>) -> Self {
        self.repo_grounding = grounding
            .and_then(CompiledRepoGrounding::from_constraints)
            .map(Arc::new);
        self.refresh_free_string_state();
        self
    }

    pub fn is_inside_tool_call(&self) -> bool {
        self.active_kind.is_some()
    }

    fn refresh_free_string_state(&mut self) {
        if self.active_kind.is_none() {
            self.in_free_string_param = false;
            return;
        }
        let body = self.active_buf.trim_start();
        let Some(after_fn) = body.strip_prefix("<function=") else {
            self.in_free_string_param = false;
            return;
        };
        let Some(gt) = after_fn.find('>') else {
            self.in_free_string_param = false;
            return;
        };
        let fn_name = after_fn[..gt].trim();
        let Some(spec) = self.tools.get(fn_name) else {
            self.in_free_string_param = false;
            return;
        };
        let rest = &after_fn[gt + 1..];
        let Some(last_ps) = rest.rfind("<parameter=") else {
            self.in_free_string_param = false;
            return;
        };
        let after_p = &rest[last_ps + "<parameter=".len()..];
        let Some(pgt) = after_p.find('>') else {
            self.in_free_string_param = false;
            return;
        };
        let pname = after_p[..pgt].trim();
        let val_rest = &after_p[pgt + 1..];
        if val_rest.contains("</parameter>") {
            self.in_free_string_param = false;
            return;
        }
        let is_free = match spec.params.get(pname) {
            None | Some(SchemaNode::Any) => true,
            Some(SchemaNode::String { enum_vals }) => enum_vals.is_none(),
            _ => false,
        };
        let needs_denied_check = !self.denied_targets.is_empty() && is_mutating_tool_name(fn_name);
        let needs_grounding_check = self
            .repo_grounding
            .as_ref()
            .is_some_and(|g| g.constrains_param(fn_name, pname));
        self.in_free_string_param = is_free && !needs_denied_check && !needs_grounding_check;
    }

    /// True if the last <= 12 bytes of `active_buf` contain an unclosed `<` that could
    /// form a closing tag (`</parameter>`, `</function>`, `</tool_call>`) with the next token.
    fn tail_has_partial_close_tag(&self) -> bool {
        let len = self.active_buf.len();
        let start = len.saturating_sub(12);
        let mut s = start;
        while s < len && !self.active_buf.is_char_boundary(s) {
            s += 1;
        }
        let tail = &self.active_buf[s..];
        if let Some(lt) = tail.rfind('<') {
            let frag = &tail[lt..];
            return "</parameter>".starts_with(frag)
                || "</function>".starts_with(frag)
                || "</tool_call>".starts_with(frag)
                || frag.starts_with("</parameter");
        }
        false
    }

    pub fn feed(&mut self, piece: &str) {
        if piece.is_empty() {
            return;
        }
        if self.active_kind.is_none() {
            self.active_buf.push_str(piece);
            let next_open = match (
                self.active_buf.find("<tool_call>"),
                self.active_buf.find("<function="),
            ) {
                (Some(a), Some(b)) => {
                    if a <= b {
                        Some((a, ActiveCallKind::ToolCall))
                    } else {
                        Some((b, ActiveCallKind::BareFunction))
                    }
                }
                (Some(a), None) => Some((a, ActiveCallKind::ToolCall)),
                (None, Some(b)) => Some((b, ActiveCallKind::BareFunction)),
                (None, None) => None,
            };
            if let Some((idx, kind)) = next_open {
                match kind {
                    ActiveCallKind::ToolCall => {
                        let tail = self.active_buf[idx + "<tool_call>".len()..].to_string();
                        self.active_buf = tail;
                        self.active_kind = Some(ActiveCallKind::ToolCall);
                        if let Some(end_idx) = self.active_buf.find("</tool_call>") {
                            let rem =
                                self.active_buf[end_idx + "</tool_call>".len()..].to_string();
                            self.active_buf = rem;
                            self.active_kind = None;
                        }
                    }
                    ActiveCallKind::BareFunction => {
                        let tail = self.active_buf[idx..].to_string();
                        self.active_buf = tail;
                        self.active_kind = Some(ActiveCallKind::BareFunction);
                        if let Some(end_idx) = self.active_buf.find("</function>") {
                            let rem =
                                self.active_buf[end_idx + "</function>".len()..].to_string();
                            self.active_buf = rem;
                            self.active_kind = None;
                        }
                    }
                }
                self.refresh_free_string_state();
            } else if self.active_buf.len() > 16 {
                let keep = self.active_buf.len() - 16;
                let mut start = keep;
                while start < self.active_buf.len() && !self.active_buf.is_char_boundary(start) {
                    start += 1;
                }
                self.active_buf = self.active_buf[start..].to_string();
            }
            return;
        }
        self.active_buf.push_str(piece);
        if piece.contains('<') || piece.contains('>') {
            let close_tag = match self.active_kind {
                Some(ActiveCallKind::BareFunction) => "</function>",
                _ => "</tool_call>",
            };
            if let Some(end_idx) = self.active_buf.find(close_tag) {
                let rem = self.active_buf[end_idx + close_tag.len()..].to_string();
                self.active_buf = rem;
                self.active_kind = None;
                self.in_free_string_param = false;
            } else {
                self.refresh_free_string_state();
            }
        }
    }

    fn can_accept_json_tool_call(&self, body: &str) -> bool {
        // Extract completed tool name (when present) so `arguments` is validated against that
        // exact tool's parameter schema rather than an unconstrained object.
        let parsed_name = extract_json_tool_name(body);
        if let Some(ref fn_name) = parsed_name {
            if !self.tools.contains_key(fn_name) {
                return false;
            }
            if !self.denied_targets.is_empty()
                && is_mutating_tool_name(fn_name)
                && find_denied_target_match(body, &self.denied_targets).is_some()
            {
                return false;
            }
            if let Some(ref grounding) = self.repo_grounding {
                for pname in ["path", "symbol"] {
                    if grounding.constrains_param(fn_name, pname) {
                        if let Some((val, closed)) = extract_json_arg_string_value(body, pname) {
                            let ok = if closed {
                                grounding.allows_param_exact(fn_name, pname, &val)
                            } else {
                                grounding.allows_param_prefix(fn_name, pname, &val)
                            };
                            if !ok {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        let args_schema = parsed_name
            .as_deref()
            .and_then(|n| self.tools.get(n))
            .map(|spec| {
                if spec.params.is_empty() {
                    SchemaNode::open_object()
                } else {
                    SchemaNode::Object {
                        properties: spec.params.clone(),
                        required: spec.required.clone(),
                        additional_properties: false,
                    }
                }
            })
            .unwrap_or_else(SchemaNode::open_object);

        let mut root_props = BTreeMap::new();
        root_props.insert(
            "name".to_string(),
            SchemaNode::String {
                enum_vals: Some(self.tools.keys().cloned().collect()),
            },
        );
        root_props.insert("arguments".to_string(), args_schema);
        let mut root_req = BTreeSet::new();
        root_req.insert("name".to_string());
        root_req.insert("arguments".to_string());
        let mut guard = JsonSchemaGuard::new(SchemaNode::Object {
            properties: root_props,
            required: root_req,
            additional_properties: false,
        });

        let mut consumed = 0usize;
        for (idx, b) in body.bytes().enumerate() {
            if guard.is_done() {
                break;
            }
            if !guard.step_byte(b) {
                return false;
            }
            consumed = idx + 1;
        }
        if !guard.is_done() {
            return true;
        }
        let tail = body[consumed..].trim_start();
        tail.is_empty() || "</tool_call>".starts_with(tail) || tail.starts_with("</tool_call>")
    }

    /// Validate that appending `piece` inside an open `<tool_call>` or bare `<function=...>`
    /// keeps tool name, unique parameter names, scalar/enum types, and required parameter
    /// completeness valid.
    pub fn can_accept_inside(&self, piece: &str) -> bool {
        let Some(kind) = self.active_kind else {
            return true;
        };
        // O(1) zero-allocation fast path: inside a free-form string parameter value with
        // no `<` in `piece` and no partial closing tag at the tail of `active_buf`.
        if self.in_free_string_param
            && !piece.contains('<')
            && !self.tail_has_partial_close_tag()
        {
            return true;
        }
        let combined = format!("{}{}", self.active_buf, piece);
        let body = combined.trim_start();
        if body.is_empty() {
            return true;
        }
        // Grammar-constrain JSON-format tool calls (`{"name": ..., "arguments": ...}`) using JsonSchemaGuard.
        if kind == ActiveCallKind::ToolCall && body.starts_with('{') {
            return self.can_accept_json_tool_call(body);
        }
        const FN_PREFIX: &str = "<function=";
        if body.len() < FN_PREFIX.len() {
            return FN_PREFIX.starts_with(body);
        }
        let Some(after_fn) = body.strip_prefix(FN_PREFIX) else {
            return false;
        };
        let Some(gt) = after_fn.find('>') else {
            // Still typing tool name: must be a prefix of at least one declared tool name!
            return self.tools.keys().any(|k| k.starts_with(after_fn));
        };
        let fn_name = after_fn[..gt].trim();
        let Some(spec) = self.tools.get(fn_name) else {
            return false;
        };
        let enforce_denied = !self.denied_targets.is_empty() && is_mutating_tool_name(fn_name);
        let rest = &after_fn[gt + 1..];
        let mut seen_params: BTreeSet<String> = BTreeSet::new();
        let mut cursor = rest;
        while let Some(ps) = cursor.find("<parameter=") {
            let before = &cursor[..ps];
            if before.contains("</function>") {
                break;
            }
            let after_p = &cursor[ps + "<parameter=".len()..];
            let Some(pgt) = after_p.find('>') else {
                // Still typing parameter name: must be a prefix of an unseen declared param!
                if !spec.params.is_empty() {
                    return spec
                        .params
                        .keys()
                        .any(|k| !seen_params.contains(k.as_str()) && k.starts_with(after_p));
                }
                return true;
            };
            let pname = after_p[..pgt].trim();
            if seen_params.contains(pname) {
                // Reject duplicate parameter repetition loops inside a single tool call!
                return false;
            }
            if !spec.params.is_empty() && !spec.params.contains_key(pname) {
                return false;
            }
            let val_rest = &after_p[pgt + 1..];
            if let Some(pend) = val_rest.find("</parameter>") {
                let raw_val = val_rest[..pend].trim();
                if enforce_denied && find_denied_target_match(raw_val, &self.denied_targets).is_some()
                {
                    return false;
                }
                if let Some(ref grounding) = self.repo_grounding {
                    if !grounding.allows_param_exact(fn_name, pname, raw_val) {
                        return false;
                    }
                }
                if let Some(p_schema) = spec.params.get(pname) {
                    match p_schema {
                        SchemaNode::Integer => {
                            if raw_val.parse::<i64>().is_err() {
                                return false;
                            }
                        }
                        SchemaNode::Number => {
                            if raw_val.parse::<f64>().is_err() {
                                return false;
                            }
                        }
                        SchemaNode::Boolean => {
                            if raw_val != "true" && raw_val != "false" {
                                return false;
                            }
                        }
                        SchemaNode::String {
                            enum_vals: Some(vals),
                        } => {
                            if !vals.iter().any(|e| e == raw_val) {
                                return false;
                            }
                        }
                        _ => {}
                    }
                }
                seen_params.insert(pname.to_string());
                cursor = &val_rest[pend + "</parameter>".len()..];
            } else {
                // Inside parameter value: reject premature closing tags and garbled `</parameter...`
                if val_rest.contains("</function>") || val_rest.contains("</tool_call>") {
                    return false;
                }
                if enforce_denied && find_denied_target_match(val_rest, &self.denied_targets).is_some()
                {
                    return false;
                }
                if let Some(ref grounding) = self.repo_grounding {
                    if !grounding.allows_param_prefix(fn_name, pname, val_rest) {
                        return false;
                    }
                }
                if let Some(pidx) = val_rest.rfind("</parameter") {
                    let tail = &val_rest[pidx..];
                    if !"</parameter>".starts_with(tail) {
                        return false;
                    }
                }
                if let Some(p_schema) = spec.params.get(pname) {
                    if !is_valid_typed_param_prefix(p_schema, val_rest) {
                        return false;
                    }
                }
                return true;
            }
        }
        // Check trailing text after the last </parameter> (before/after </function>)
        let tail = cursor.trim_start();
        if !tail.is_empty() {
            if let Some(after_end) = tail.strip_prefix("</function>") {
                if !spec.required.is_subset(&seen_params) {
                    return false;
                }
                let end_tail = after_end.trim_start();
                if kind == ActiveCallKind::BareFunction {
                    if !end_tail.is_empty() {
                        return false;
                    }
                } else if !end_tail.is_empty() && !"</tool_call>".starts_with(end_tail) {
                    return false;
                }
            } else {
                let has_remaining_params =
                    spec.params.is_empty() || seen_params.len() < spec.params.len();
                let ok_param_prefix = has_remaining_params && "<parameter=".starts_with(tail);
                let ok_fn_close_prefix =
                    "</function>".starts_with(tail) && spec.required.is_subset(&seen_params);
                if !ok_param_prefix && !ok_fn_close_prefix {
                    return false;
                }
            }
        }
        // If closing `</function>` appeared, all required parameters must have been emitted!
        if rest.contains("</function>") && !spec.required.is_subset(&seen_params) {
            return false;
        }
        true
    }

    /// Decode a token into the exact text slice that `StreamTextSplitter` feeds to `ToolCallGuard`,
    /// preserving special `<tool_call>` / `</tool_call>` tokens that `decode(..., true)` strips.
    pub fn decode_token_piece(tokenizer: &QwenTokenizer, tok: u32) -> Option<String> {
        if tokenizer.tool_call_start_id() == Some(tok) {
            return Some("<tool_call>".to_string());
        }
        if tokenizer.tool_call_end_id() == Some(tok) {
            return Some("</tool_call>".to_string());
        }
        tokenizer.decode(&[tok], true).ok()
    }

    pub fn constrain_token(
        &self,
        tok: u32,
        logits: &[f32],
        tokenizer: &QwenTokenizer,
        eos_ids: &[u32],
    ) -> u32 {
        if self.active_kind.is_none() || logits.is_empty() {
            return tok;
        }
        if !eos_ids.contains(&tok) {
            if let Some(piece) = Self::decode_token_piece(tokenizer, tok) {
                if self.can_accept_inside(&piece) {
                    return tok;
                }
            }
        }
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(129);
        let mut min_val = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if top.len() < 128 || val > min_val {
                top.push((i as u32, val));
                if top.len() > 128 {
                    if let Some((mi, _)) = top.iter().enumerate().min_by(|a, b| {
                        a.1 .1
                            .partial_cmp(&b.1 .1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        top.swap_remove(mi);
                    }
                    min_val = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                }
            }
        }
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (cand_id, _) in top {
            if eos_ids.contains(&cand_id) {
                continue;
            }
            if let Some(piece) = Self::decode_token_piece(tokenizer, cand_id) {
                if !piece.is_empty() && self.can_accept_inside(&piece) {
                    return cand_id;
                }
            }
        }
        // Full-vocab fallback when top-128 logits are saturated by an invalid repetition loop:
        // scan the remaining vocabulary for the highest-logit grammar-valid token.
        let mut best_id: Option<u32> = None;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if val <= best_val || !val.is_finite() {
                continue;
            }
            let cand_id = i as u32;
            if eos_ids.contains(&cand_id) {
                continue;
            }
            if let Some(piece) = Self::decode_token_piece(tokenizer, cand_id) {
                if !piece.is_empty() && self.can_accept_inside(&piece) {
                    best_val = val;
                    best_id = Some(cand_id);
                }
            }
        }
        best_id.unwrap_or(tok)
    }
}

/// Extract a completed `"name": "<tool>"` value from a partial JSON tool-call prefix.
fn extract_json_tool_name(body: &str) -> Option<String> {
    let (val, closed) = extract_json_string_field(body, "name")?;
    if closed { Some(val) } else { None }
}

/// Extract a partial or completed string field `"<key>": "<value>` inside `"arguments"` of a
/// JSON tool call. Returns `(unescaped_value, is_closing_quote_seen)`.
fn extract_json_arg_string_value(body: &str, key: &str) -> Option<(String, bool)> {
    let args_idx = body.find("\"arguments\"")?;
    let after_args = &body[args_idx + "\"arguments\"".len()..];
    extract_json_string_field(after_args, key)
}

fn extract_json_string_field(haystack: &str, key: &str) -> Option<(String, bool)> {
    let needle = format!("\"{key}\"");
    let key_idx = haystack.find(&needle)?;
    let after_key = haystack[key_idx + needle.len()..].trim_start();
    let after_colon = after_key.strip_prefix(':')?.trim_start();
    let after_quote = after_colon.strip_prefix('"')?;
    let mut out = String::new();
    let mut esc = false;
    for ch in after_quote.chars() {
        if esc {
            out.push(ch);
            esc = false;
            continue;
        }
        if ch == '\\' {
            esc = true;
            continue;
        }
        if ch == '"' {
            return Some((out, true));
        }
        out.push(ch);
    }
    Some((out, false))
}

/// Streaming prefix check for typed XML tool-call parameter values (`boolean`, `integer`, `number`,
/// and `string` enums) before `</parameter>` arrives, rejecting malformed tokens immediately.
fn is_valid_typed_param_prefix(schema: &SchemaNode, val_rest: &str) -> bool {
    if !matches!(
        schema,
        SchemaNode::Boolean
            | SchemaNode::Integer
            | SchemaNode::Number
            | SchemaNode::String { enum_vals: Some(_) }
    ) {
        return true;
    }
    let trimmed = val_rest.trim_start();
    if trimmed.is_empty() {
        return true;
    }
    let (val_part, tag_part) = match trimmed.find('<') {
        Some(lt) => (&trimmed[..lt], Some(&trimmed[lt..])),
        None => (trimmed, None),
    };
    if let Some(tag) = tag_part {
        if !"</parameter>".starts_with(tag) {
            return false;
        }
    }
    let has_trailing_ws = val_part.len() != val_part.trim_end().len();
    let v = val_part.trim_end();
    let must_be_complete = tag_part.is_some() || has_trailing_ws;

    match schema {
        SchemaNode::Boolean => {
            if must_be_complete {
                v == "true" || v == "false"
            } else {
                "true".starts_with(v) || "false".starts_with(v)
            }
        }
        SchemaNode::String {
            enum_vals: Some(vals),
        } => {
            if must_be_complete {
                vals.iter().any(|e| e == v)
            } else {
                vals.iter().any(|e| e.starts_with(v))
            }
        }
        SchemaNode::Integer => {
            if must_be_complete {
                v.parse::<i64>().is_ok()
            } else if v.is_empty() || v == "-" {
                true
            } else {
                let digits = v.strip_prefix('-').unwrap_or(v);
                !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
            }
        }
        SchemaNode::Number => {
            if must_be_complete {
                v.parse::<f64>().is_ok()
            } else if v.is_empty() || v == "-" {
                true
            } else {
                let mut seen_dot = false;
                let mut seen_exp = false;
                for (idx, b) in v.bytes().enumerate() {
                    match b {
                        b'0'..=b'9' => {}
                        b'-' if idx == 0 => {}
                        b'+' | b'-' if idx > 0 && matches!(v.as_bytes()[idx - 1], b'e' | b'E') => {}
                        b'.' if !seen_dot && !seen_exp => seen_dot = true,
                        b'e' | b'E' if !seen_exp && idx > 0 => seen_exp = true,
                        _ => return false,
                    }
                }
                true
            }
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_schema_guard_enforces_required_types_enums_and_additional_properties() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "patch_plan",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "file": {"type": "string"},
                        "line": {"type": "integer"},
                        "status": {"type": "string", "enum": ["ok", "retry"]}
                    },
                    "required": ["file", "line", "status"],
                    "additionalProperties": false
                }
            }
        });
        let mut g = JsonSchemaGuard::from_response_format(&rf).unwrap();
        assert!(!g.can_accept("hello"));
        assert!(!g.can_accept("[1,2]"));
        assert!(g.try_feed("{"));
        // Cannot close early before required fields are present!
        assert!(!g.can_accept("}"));
        // Reject unknown property name!
        assert!(!g.can_accept("\"unknown\""));
        assert!(g.try_feed("\"file\":\"src/main.rs\","));
        // Reject float/string for integer field!
        assert!(g.try_feed("\"line\":"));
        assert!(!g.can_accept("\"42\""));
        assert!(g.try_feed("42"));
        assert!(!g.can_accept(".5"));
        assert!(g.try_feed(",\"status\":\""));
        // Reject invalid enum value!
        assert!(!g.can_accept("fail\""));
        assert!(g.can_accept("retry\""));
        assert!(g.try_feed("ok\""));
        // All properties emitted -> reject trailing comma, accept closing brace!
        assert!(!g.can_accept(","));
        assert!(g.try_feed("}"));
        assert!(g.is_done());
    }

    #[test]
    fn tool_call_guard_enforces_declared_names_params_and_required_fields() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        })];
        let mut tg = ToolCallGuard::from_tools(&tools).unwrap();
        assert!(!tg.is_inside_tool_call());
        tg.feed("Let me inspect the file.\n<tool_call>\n");
        assert!(tg.is_inside_tool_call());
        assert!(!tg.can_accept_inside("<function=delete_everything>"));
        assert!(tg.can_accept_inside("<function=read_file>\n"));
        tg.feed("<function=read_file>\n");
        // Reject closing </function> before required `path` param!
        assert!(!tg.can_accept_inside("</function>"));
        // Reject undeclared parameter name!
        assert!(!tg.can_accept_inside("<parameter=bogus>"));
        // Accept valid required parameter and integer parameter!
        tg.feed("<parameter=path>\nsrc/qwen4.rs\n</parameter>\n");
        assert!(!tg.can_accept_inside("<parameter=start_line>\nnot_a_num\n</parameter>"));
        assert!(tg.can_accept_inside("<parameter=start_line>\n42\n</parameter>\n</function>"));
        tg.feed("<parameter=start_line>\n42\n</parameter>\n</function>\n</tool_call>");
        assert!(!tg.is_inside_tool_call());
    }

    #[test]
    fn tool_call_guard_blocks_streaming_bad_booleans_integers_and_garbled_tags() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "target": {"type": "string"},
                        "replacement": {"type": "string"},
                        "replace_all": {"type": "boolean"},
                        "max_count": {"type": "integer"}
                    },
                    "required": ["path", "target", "replacement"]
                }
            }
        })];
        let mut tg = ToolCallGuard::from_tools(&tools).unwrap();
        tg.feed("<tool_call>\n<function=edit_file>\n<parameter=path>\ncalc.py\n</parameter>\n");
        // Streaming boolean check: reject capitalized "False" immediately on first token!
        tg.feed("<parameter=replace_all>\n");
        assert!(!tg.can_accept_inside("False"));
        assert!(!tg.can_accept_inside("F"));
        assert!(tg.can_accept_inside("fa"));
        tg.feed("false\n");
        // Reject garbled closing tag `</parameter<arg_name>` immediately!
        assert!(!tg.can_accept_inside("</parameter<arg_name>"));
        assert!(tg.can_accept_inside("</parameter>\n"));
        tg.feed("</parameter>\n");
        // Reject stray non-parameter tag between parameters!
        assert!(!tg.can_accept_inside("<arg_name>"));
        assert!(!tg.can_accept_inside("</invoke>"));
        // Streaming integer check
        tg.feed("<parameter=max_count>\n");
        assert!(!tg.can_accept_inside("abc"));
        assert!(tg.can_accept_inside("12"));
        assert!(!tg.can_accept_inside("12.5"));
        tg.feed("12\n</parameter>\n");
        // String values can still contain normal code with `<` and `>` while blocking garbled `</parameter<`
        tg.feed("<parameter=target>\nVec<u32>\n");
        assert!(tg.in_free_string_param);
        assert!(tg.can_accept_inside("fn helper() -> usize { 42 }\n"));
        assert!(!tg.can_accept_inside("</parameter<"));
        assert!(tg.can_accept_inside("</parameter>\n"));
        // Even when `</parameter` is split across two tokens, fast path defers to full check
        tg.feed("</parameter");
        assert!(!tg.can_accept_inside("X>"));
        assert!(tg.can_accept_inside(">\n"));
        tg.feed(">\n");
        assert!(!tg.in_free_string_param);
    }

    #[test]
    fn tool_call_guard_allows_html_and_angle_brackets_inside_string_params() {
        // Reproduces GitHub Issue #4 Case A (Rust test containing `">Model<"` followed by split
        // `</` + `parameter>`) and Case B (HTML `<!DOCTYPE html>` / `<html lang="zh-CN">` inside
        // a Write tool's `content` parameter).
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "edit",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"}
                        },
                        "required": ["file_path", "old_string", "new_string"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "Write",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "content": {"type": "string"}
                        },
                        "required": ["file_path", "content"]
                    }
                }
            }),
        ];

        // Case A: `edit` with `">Model<"` in `old_string`, then split closing `</` + `parameter>`
        let mut tg = ToolCallGuard::from_tools(&tools).unwrap();
        let case_a_tokens = [
            "<tool_call>\n",
            "<function=edit>\n",
            "<parameter=file_path>\nsrc/web.rs\n</parameter>\n",
            "<parameter=old_string>\n",
            "#[test]\nfn renders_model() {\n",
            "    assert!(html.contains(\"",
            ">Model<",
            "\"));\n",
            "}\n",
            "</",
            "parameter>\n",
            "<parameter=new_string>\n",
            "#[test]\nfn renders_model() {\n    assert!(html.contains(\">Provider<\"));\n}\n",
            "</",
            "parameter>\n",
            "</function>\n",
            "</tool_call>",
        ];
        tg.feed(case_a_tokens[0]);
        for tok in &case_a_tokens[1..] {
            assert!(
                tg.can_accept_inside(tok),
                "Case A rejected valid token {:?} after buf {:?}",
                tok,
                tg.active_buf
            );
            tg.feed(tok);
        }
        assert!(!tg.is_inside_tool_call());

        // Case B: `Write` with full HTML document (`<!DOCTYPE html>`, `<html lang="zh-CN">`, tags)
        let mut tg_html = ToolCallGuard::from_tools(&tools).unwrap();
        let case_b_tokens = [
            "<tool_call>\n",
            "<function=Write>\n",
            "<parameter=file_path>\nindex.html\n</parameter>\n",
            "<parameter=content>\n",
            "<!DOCTYPE",
            " html>\n",
            "<html",
            " lang=\"zh-CN\">\n",
            "<head><meta charset=\"utf-8\"><title>Demo</title></head>\n",
            "<body>\n<div class=\"card\">1 < 2 && 3 > 1</div>\n</body>\n",
            "</html>\n",
            "</",
            "parameter>\n",
            "</function>\n",
            "</tool_call>",
        ];
        tg_html.feed(case_b_tokens[0]);
        for tok in &case_b_tokens[1..] {
            assert!(
                tg_html.can_accept_inside(tok),
                "Case B rejected valid HTML token {:?} after buf {:?}",
                tok,
                tg_html.active_buf
            );
            tg_html.feed(tok);
        }
        assert!(!tg_html.is_inside_tool_call());

        // Premature closing tags inside string param are still blocked
        let mut tg_prem = ToolCallGuard::from_tools(&tools).unwrap();
        tg_prem.feed("<tool_call>\n<function=Write>\n<parameter=file_path>\na.html\n</parameter>\n<parameter=content>\n<div>hi</div>\n");
        assert!(!tg_prem.can_accept_inside("</function>"));
        assert!(!tg_prem.can_accept_inside("</tool_call>"));
        assert!(tg_prem.can_accept_inside("</parameter>\n"));
        tg_prem.feed("</parameter>\n");
        assert!(!tg_prem.can_accept_inside("</tool_call>"));
        assert!(tg_prem.can_accept_inside("</function>\n"));
        tg_prem.feed("</function>\n");
        assert!(tg_prem.can_accept_inside("</tool_call>"));
    }

    #[test]
    fn tool_call_guard_blocks_denied_targets_on_mutating_tools_only() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "target": {"type": "string"}},
                        "required": ["path", "target"]
                    }
                }
            }),
        ];
        let denied = vec![".bin".to_string(), "fixtures/".to_string()];

        // Read-only tools are still allowed to inspect denied targets!
        let mut tg_read = ToolCallGuard::from_tools(&tools)
            .unwrap()
            .with_denied_targets(denied.clone());
        tg_read.feed("<tool_call>\n<function=read_file>\n<parameter=path>\nfixtures/weights");
        assert!(tg_read.can_accept_inside(".bin"));

        // Mutating tools reject tokens mentioning `.bin` or `fixtures/`
        let mut tg_edit = ToolCallGuard::from_tools(&tools)
            .unwrap()
            .with_denied_targets(denied.clone());
        tg_edit.feed("<tool_call>\n<function=edit_file>\n<parameter=path>\n");
        assert!(!tg_edit.can_accept_inside("fixtures/"));
        assert!(tg_edit.can_accept_inside("src/main.rs"));
        tg_edit.feed("weights");
        assert!(!tg_edit.can_accept_inside(".bin"));

        assert_eq!(
            check_parsed_tool_call_denied("bash", "{\"cmd\":\"rm -f model.bin\"}", &denied),
            Some(".bin".to_string())
        );
        assert_eq!(
            check_parsed_tool_call_denied("read_file", "{\"path\":\"model.bin\"}", &denied),
            None
        );
    }

    #[test]
    fn tool_call_guard_guards_bare_function_blocks_duplicate_params_and_enforces_enums() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "local_models",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["discover", "status", "load", "unload"]
                        },
                        "model": {"type": "string"}
                    },
                    "required": ["action"]
                }
            }
        })];

        // 1. Bare `<function=...>` (without `<tool_call>`) activates ToolCallGuard directly
        let mut tg = ToolCallGuard::from_tools(&tools).unwrap();
        assert!(!tg.is_inside_tool_call());
        tg.feed("Checking models:\n<function=");
        assert!(tg.is_inside_tool_call());
        assert!(!tg.can_accept_inside("bogus_tool>"));
        assert!(tg.can_accept_inside("local_models>\n"));
        tg.feed("local_models>\n<parameter=action>\n");

        // 2. Enum string validation blocks invalid prefixes and values immediately
        assert!(!tg.can_accept_inside("delete"));
        assert!(!tg.can_accept_inside("statX"));
        assert!(tg.can_accept_inside("stat"));
        tg.feed("status\n</parameter>\n");

        // 3. Duplicate parameter name is rejected (prevents <parameter=action> repetition loops!)
        assert!(!tg.can_accept_inside("<parameter=action>"));
        assert!(!tg.can_accept_inside("<parameter=act"));
        assert!(tg.can_accept_inside("<parameter=model>\n"));
        tg.feed("<parameter=model>\nqwen4\n</parameter>\n");

        // 4. Once ALL declared parameters are emitted, `<parameter=` is blocked so `</function>` is forced!
        assert!(!tg.can_accept_inside("<parameter="));
        assert!(!tg.can_accept_inside("<p"));
        assert!(tg.can_accept_inside("</"));
        assert!(tg.can_accept_inside("</function>"));
        tg.feed("</function>");
        assert!(!tg.is_inside_tool_call(), "bare <function=...> must close on </function>");
    }

    #[test]
    fn tool_call_guard_constrains_json_tool_calls_with_per_tool_schema() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "replace_all": {"type": "boolean"}
                        },
                        "required": ["path", "old_text", "new_text"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"}
                        },
                        "required": ["path"]
                    }
                }
            }),
        ];

        let mut tg = ToolCallGuard::from_tools(&tools)
            .unwrap()
            .with_denied_targets(vec![".bin".to_string()]);
        tg.feed("<tool_call>\n");
        assert!(tg.is_inside_tool_call());

        // Reject undeclared tool name inside JSON tool call
        assert!(!tg.can_accept_inside("{\"name\":\"rm_rf\""));
        // Accept declared tool name and enforce that tool's required fields + types
        assert!(tg.can_accept_inside("{\"name\":\"edit_file\",\"arguments\":{"));
        tg.feed("{\"name\":\"edit_file\",\"arguments\":{");

        // Reject unknown argument key and denied target on mutating tool
        assert!(!tg.can_accept_inside("\"bogus\":1"));
        assert!(!tg.can_accept_inside("\"path\":\"weights.bin\""));
        // Reject closing arguments before required fields (old_text, new_text)
        assert!(!tg.can_accept_inside("\"path\":\"src/media.rs\"}"));
        // Reject wrong boolean type
        assert!(!tg.can_accept_inside("\"path\":\"src/media.rs\",\"old_text\":\"a\",\"new_text\":\"b\",\"replace_all\":\"yes\""));

        // Valid full JSON tool call + clean </tool_call> closure passes
        let rest = "\"path\":\"src/media.rs\",\"old_text\":\"a\",\"new_text\":\"b\",\"replace_all\":false}}";
        assert!(tg.can_accept_inside(rest));
        tg.feed(rest);
        assert!(!tg.can_accept_inside("garbage"));
        assert!(tg.can_accept_inside("\n</tool_call>"));
        tg.feed("\n</tool_call>");
        assert!(!tg.is_inside_tool_call());
    }

    /// Spock witness test binding `specs/sinter_repo_grounding.spock` to `RepoGroundingConstraints`.
    #[test]
    fn spock_witness_repo_grounding_constraints() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": {"type": "string"} },
                        "required": ["path"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "code_symbols",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": ["context", "outline", "definition", "callers"]},
                            "symbol": {"type": "string"},
                            "path": {"type": "string"}
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"}
                        },
                        "required": ["path", "content"]
                    }
                }
            }),
        ];

        let grounding = RepoGroundingConstraints {
            paths: vec![
                "cloudflare/mahi-cloud/src/private-host.ts".to_string(),
                "scripts/code-symbol-graph.mjs".to_string(),
            ],
            symbols: vec![
                "MahiSpaceDO.buildTurnSystemPrompt".to_string(),
                "resolvePrivateSubagentStrategy".to_string(),
            ],
            path_tools: Vec::new(),
            symbol_tools: Vec::new(),
        };

        // 1. XML tool call: read_file rejects hallucinated paths token-by-token, accepts real paths
        let mut tg = ToolCallGuard::from_tools(&tools)
            .expect("tools parsed")
            .with_repo_grounding(Some(grounding.clone()));
        tg.feed("<tool_call>\n<function=read_file>\n<parameter=path>\n");
        assert!(tg.can_accept_inside("cloudflare/mahi-cloud/"));
        assert!(!tg.can_accept_inside("cloudflare/fake-dir/"));
        tg.feed("cloudflare/mahi-cloud/src/");
        assert!(!tg.can_accept_inside("hallucinated.ts"));
        assert!(tg.can_accept_inside("private-host.ts"));
        tg.feed("private-host.ts");
        assert!(tg.can_accept_inside("\n</parameter>\n</function>\n</tool_call>"));
        tg.feed("\n</parameter>\n</function>\n</tool_call>");
        assert!(!tg.is_inside_tool_call());

        // 2. XML tool call: code_symbols accepts parent dir + both qualified and leaf symbols, rejects invented symbols
        tg.feed("<tool_call>\n<function=code_symbols>\n<parameter=path>\n");
        assert!(tg.can_accept_inside("cloudflare/mahi-cloud\n</parameter>"));
        tg.feed("cloudflare/mahi-cloud\n</parameter>\n<parameter=symbol>\n");
        assert!(!tg.can_accept_inside("inventedSymbolName"));
        assert!(tg.can_accept_inside("buildTurnSystemPrompt\n</parameter>"));
        tg.feed("buildTurnSystemPrompt\n</parameter>\n</function>\n</tool_call>");
        assert!(!tg.is_inside_tool_call());

        // 3. write_file MUST remain unconstrained so creating brand-new files always works
        tg.feed("<tool_call>\n<function=write_file>\n<parameter=path>\n");
        assert!(tg.can_accept_inside("src/brand_new_module.rs\n</parameter>"));
        tg.feed("src/brand_new_module.rs\n</parameter>\n<parameter=content>\nfn main() {}\n</parameter>\n</function>\n</tool_call>");
        assert!(!tg.is_inside_tool_call());

        // 4. JSON tool call: rejects hallucinated path/symbol and accepts grounded ones
        tg.feed("<tool_call>\n{\"name\":\"code_symbols\",\"arguments\":{");
        assert!(!tg.can_accept_inside("\"path\":\"nope/missing.ts\""));
        assert!(tg.can_accept_inside("\"path\":\"scripts/code-symbol-graph.mjs\",\"symbol\":\"resolvePrivate"));
        assert!(!tg.can_accept_inside("\"path\":\"scripts/code-symbol-graph.mjs\",\"symbol\":\"resolveFake"));
        tg.feed("\"path\":\"scripts/code-symbol-graph.mjs\",\"symbol\":\"resolvePrivateSubagentStrategy\"}}");
        assert!(tg.can_accept_inside("\n</tool_call>"));
        tg.feed("\n</tool_call>");
        assert!(!tg.is_inside_tool_call());
    }
}
