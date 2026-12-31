use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::download;

#[derive(Clone)]
pub(crate) struct SfTensorMeta {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoraFormat {
    Peft,
    Mlx,
}

#[derive(Clone)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

struct LoraPair {
    /// Stored normalized to FP32:
    /// - 2D: `a` is `[r, in_dim]`, `b` is `[out_dim, r]` (row-major)
    /// - 3D (MoE experts): `a` is `[E, r, in_dim]`, `b` is `[E, out_dim, r]`
    a_f32: Vec<f32>,
    b_f32: Vec<f32>,
    num_experts: usize, // 1 for 2D linear, E for 3D switch_mlp
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
}

pub struct LoraAdapter {
    pub format: LoraFormat,
    pub default_scale: f32,
    pub default_rank: usize,
    /// Map from canonical suffix (e.g. `layers.0.self_attn.q_proj`) -> `LoraPair`
    pairs: HashMap<String, LoraPair>,
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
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
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = -14i32;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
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
        let m = (frac | 0x80_0000) >> (14 - exp);
        sign | (m as u16)
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        let round = (frac + 0x1000) >> 13;
        if round == 0x400 {
            sign | (((exp + 1) as u16) << 10)
        } else {
            sign | ((exp as u16) << 10) | (round as u16)
        }
    }
}

pub(crate) fn raw_to_f32(raw: &[u8], dtype: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(format!("Unsupported LoRA float dtype `{other}`")),
    }
}

pub(crate) fn f32_to_raw(vals: &[f32], dtype: &str) -> Result<Vec<u8>, String> {
    match dtype {
        "F32" => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        "BF16" => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            Ok(out)
        }
        "F16" => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(format!("Unsupported output float dtype `{other}`")),
    }
}

pub(crate) fn parse_safetensors_header(
    path: &Path,
) -> Result<(usize, BTreeMap<String, SfTensorMeta>, Option<Value>), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb)
        .map_err(|e| format!("read header len {}: {e}", path.display()))?;
    let hlen = u64::from_le_bytes(lb) as usize;
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    let root: Value =
        serde_json::from_slice(&hb).map_err(|e| format!("parse header {}: {e}", path.display()))?;
    let obj = root
        .as_object()
        .ok_or_else(|| format!("safetensors header not JSON object in {}", path.display()))?;
    let metadata = obj.get("__metadata__").cloned();
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().unwrap_or("").to_string();
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_default();
        let offs = v["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("missing data_offsets for `{k}`"))?;
        let start = offs[0].as_u64().unwrap_or(0) as usize;
        let end = offs[1].as_u64().unwrap_or(0) as usize;
        out.insert(
            k.clone(),
            SfTensorMeta {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok((8 + hlen, out, metadata))
}

fn read_all_safetensors(path: &Path) -> Result<HashMap<String, RawTensor>, String> {
    let (data_start, metas, _) = parse_safetensors_header(path)?;
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut out = HashMap::with_capacity(metas.len());
    for (k, m) in metas {
        let len = m.end - m.start;
        let mut data = vec![0u8; len];
        f.read_exact_at(&mut data, (data_start + m.start) as u64)
            .map_err(|e| format!("read `{k}` from {}: {e}", path.display()))?;
        out.insert(
            k,
            RawTensor {
                dtype: m.dtype,
                shape: m.shape,
                data,
            },
        );
    }
    Ok(out)
}

/// Strip framework wrapper prefixes (`base_model.model.`, `thinker.`, `language_model.`, `model.`)
/// so PEFT and MLX keys match any base checkpoint layout cleanly (while keeping `audio_tower.*`
/// distinct from text decoder `layers.*`).
pub fn canonical_module_key(raw_prefix: &str) -> String {
    let mut s = raw_prefix.trim_end_matches('.');
    loop {
        if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("base_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("thinker.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("language_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.") {
            s = rest;
        } else {
            break;
        }
    }
    s.to_string()
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

impl LoraAdapter {
    pub fn load(adapter_dir: &Path) -> Result<Self, String> {
        let cfg_path = adapter_dir.join("adapter_config.json");
        let cfg_json: Value = if cfg_path.is_file() {
            let txt = fs::read_to_string(&cfg_path)
                .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
            serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {e}", cfg_path.display()))?
        } else {
            json!({})
        };

        // Locate safetensors weight file (PEFT: adapter_model.safetensors, MLX: adapters.safetensors)
        let (weights_path, detected_fmt) = if adapter_dir.join("adapter_model.safetensors").is_file() {
            (adapter_dir.join("adapter_model.safetensors"), LoraFormat::Peft)
        } else if adapter_dir.join("adapters.safetensors").is_file() {
            (adapter_dir.join("adapters.safetensors"), LoraFormat::Mlx)
        } else {
            // Fallback: pick first .safetensors in directory
            let mut found = None;
            if let Ok(rd) = fs::read_dir(adapter_dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                        found = Some(p);
                        break;
                    }
                }
            }
            let p = found.ok_or_else(|| {
                format!(
                    "No LoRA safetensors found in {} (expected adapter_model.safetensors or adapters.safetensors)",
                    adapter_dir.display()
                )
            })?;
            let fmt = if p
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.contains("adapters"))
                .unwrap_or(false)
            {
                LoraFormat::Mlx
            } else {
                LoraFormat::Peft
            };
            (p, fmt)
        };

        let tensors = read_all_safetensors(&weights_path)?;

        // Determine scaling factor from adapter_config.json
        let cfg_r = cfg_json
            .get("r")
            .or_else(|| cfg_json.get("rank"))
            .or_else(|| cfg_json.get("lora_parameters").and_then(|lp| lp.get("rank")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let use_rslora = cfg_json
            .get("use_rslora")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let explicit_mlx_scale = cfg_json
            .get("lora_parameters")
            .and_then(|lp| lp.get("scale"))
            .or_else(|| cfg_json.get("scale"))
            .and_then(|v| v.as_f64());
        let cfg_alpha = cfg_json
            .get("lora_alpha")
            .and_then(|v| v.as_f64());

        // Parse PEFT `target_parameters` (e.g. `model.language_model.layers.8.mlp.experts.down_proj`)
        // so `ParamWrapper` 3D MoE LoRA keys (`layers.8.mlp.experts.lora_A/B.weight`) map to their
        // exact parameter name and expert count.
        let mut target_param_map: HashMap<String, String> = HashMap::new();
        if let Some(arr) = cfg_json.get("target_parameters").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let canon = canonical_module_key(s);
                    if let Some((parent, param)) = canon.rsplit_once('.') {
                        target_param_map.insert(parent.to_string(), param.to_string());
                    }
                }
            }
        }

        // Group A/B tensors by canonical module path
        let mut a_map: HashMap<String, (&RawTensor, bool)> = HashMap::new(); // (tensor, is_mlx_transposed)
        let mut b_map: HashMap<String, (&RawTensor, bool)> = HashMap::new();

        for (k, t) in &tensors {
            if let Some(pfx) = k
                .strip_suffix(".lora_A.weight")
                .or_else(|| k.strip_suffix(".lora_A.default.weight"))
            {
                a_map.insert(canonical_module_key(pfx), (t, false));
            } else if let Some(pfx) = k
                .strip_suffix(".lora_B.weight")
                .or_else(|| k.strip_suffix(".lora_B.default.weight"))
            {
                b_map.insert(canonical_module_key(pfx), (t, false));
            } else if let Some(pfx) = k.strip_suffix(".lora_a") {
                a_map.insert(canonical_module_key(pfx), (t, true));
            } else if let Some(pfx) = k.strip_suffix(".lora_b") {
                b_map.insert(canonical_module_key(pfx), (t, true));
            }
        }

        let mut pairs = HashMap::with_capacity(a_map.len());
        let mut default_rank = cfg_r;
        let mut default_scale = 1.0f32;
        let mut actual_fmt = detected_fmt;

        for (mod_key, (ta, is_mlx_a)) in &a_map {
            let Some((tb, is_mlx_b)) = b_map.get(mod_key) else {
                continue;
            };
            if *is_mlx_a || *is_mlx_b {
                actual_fmt = LoraFormat::Mlx;
            }
            let a_raw = raw_to_f32(&ta.data, &ta.dtype)?;
            let b_raw = raw_to_f32(&tb.data, &tb.dtype)?;

            let target_param_name = target_param_map.get(mod_key).cloned();

            let (num_experts, rank, in_dim, out_dim, a_f32, b_f32) = match (ta.shape.as_slice(), tb.shape.as_slice()) {
                (&[a0, a1], &[b0, b1]) => {
                    if *is_mlx_a {
                        // MLX stores lora_a as [in_dim, r] and lora_b as [r, out_dim]
                        let in_d = a0;
                        let r = a1;
                        if b0 != r {
                            return Err(format!(
                                "LoRA rank mismatch for `{mod_key}`: lora_a={:?}, lora_b={:?}",
                                ta.shape, tb.shape
                            ));
                        }
                        let out_d = b1;
                        let a_t = transpose_2d(&a_raw, in_d, r); // -> [r, in_dim]
                        let b_t = transpose_2d(&b_raw, r, out_d); // -> [out_dim, r]
                        (1, r, in_d, out_d, a_t, b_t)
                    } else if target_param_name.is_some()
                        && cfg_r > 0
                        && a0 == b1
                        && a0 > cfg_r
                        && a0 % cfg_r == 0
                    {
                        // PEFT `ParamWrapper` for 3D MoE experts:
                        //   lora_A: [E * r, in_dim] reshaped to [E, r, in_dim]
                        //   lora_B: [out_dim, r * E] reshaped to [out_dim, r, E]
                        //   delta_W = einsum("o r e, e r i -> e o i", B, A) * (alpha / r)
                        let e_cnt = a0 / cfg_r;
                        let r = cfg_r;
                        let in_d = a1;
                        let out_d = b0;
                        let mut b_repacked = vec![0.0f32; e_cnt * out_d * r];
                        for o in 0..out_d {
                            let row_base = o * (r * e_cnt);
                            for ri in 0..r {
                                let rk_base = row_base + ri * e_cnt;
                                for e in 0..e_cnt {
                                    b_repacked[(e * out_d + o) * r + ri] = b_raw[rk_base + e];
                                }
                            }
                        }
                        (e_cnt, r, in_d, out_d, a_raw, b_repacked)
                    } else {
                        // Standard PEFT 2D Linear: lora_A is [r, in_dim], lora_B is [out_dim, r]
                        let r = a0;
                        let in_d = a1;
                        if b1 != r {
                            return Err(format!(
                                "LoRA rank mismatch for `{mod_key}`: lora_A={:?}, lora_B={:?}",
                                ta.shape, tb.shape
                            ));
                        }
                        let out_d = b0;
                        (1, r, in_d, out_d, a_raw, b_raw)
                    }
                }
                (&[e0, a0, a1], &[e1, b0, b1]) if e0 == e1 => {
                    if *is_mlx_a {
                        let in_d = a0;
                        let r = a1;
                        if b0 != r {
                            return Err(format!(
                                "3D LoRA rank mismatch for `{mod_key}`: lora_a={:?}, lora_b={:?}",
                                ta.shape, tb.shape
                            ));
                        }
                        let out_d = b1;
                        let mut a_all = Vec::with_capacity(e0 * r * in_d);
                        let mut b_all = Vec::with_capacity(e0 * out_d * r);
                        for e in 0..e0 {
                            let a_slice = &a_raw[e * in_d * r..(e + 1) * in_d * r];
                            let b_slice = &b_raw[e * r * out_d..(e + 1) * r * out_d];
                            a_all.extend_from_slice(&transpose_2d(a_slice, in_d, r));
                            b_all.extend_from_slice(&transpose_2d(b_slice, r, out_d));
                        }
                        (e0, r, in_d, out_d, a_all, b_all)
                    } else {
                        let r = a0;
                        let in_d = a1;
                        if b1 != r {
                            return Err(format!(
                                "3D LoRA rank mismatch for `{mod_key}`: lora_A={:?}, lora_B={:?}",
                                ta.shape, tb.shape
                            ));
                        }
                        let out_d = b0;
                        (e0, r, in_d, out_d, a_raw, b_raw)
                    }
                }
                _ => {
                    return Err(format!(
                        "Unsupported LoRA tensor shapes for `{mod_key}`: A={:?}, B={:?}",
                        ta.shape, tb.shape
                    ));
                }
            };

            let scale = if let Some(s) = explicit_mlx_scale {
                s as f32
            } else if let Some(alpha) = cfg_alpha {
                let denom = if use_rslora {
                    (rank as f64).sqrt()
                } else {
                    rank as f64
                };
                (alpha / denom.max(1.0)) as f32
            } else {
                1.0f32
            };

            if default_rank == 0 {
                default_rank = rank;
            }
            default_scale = scale;

            if let Some(param_name) = target_param_name {
                if param_name == "gate_up_proj" && out_dim % 2 == 0 {
                    let half = out_dim / 2;
                    let mut b_gate = Vec::with_capacity(num_experts * half * rank);
                    let mut b_up = Vec::with_capacity(num_experts * half * rank);
                    for e in 0..num_experts {
                        let eb = &b_f32[e * out_dim * rank..(e + 1) * out_dim * rank];
                        b_gate.extend_from_slice(&eb[..half * rank]);
                        b_up.extend_from_slice(&eb[half * rank..]);
                    }
                    pairs.insert(
                        format!("{mod_key}.gate_proj"),
                        LoraPair {
                            a_f32: a_f32.clone(),
                            b_f32: b_gate,
                            num_experts,
                            rank,
                            in_dim,
                            out_dim: half,
                            scale,
                        },
                    );
                    pairs.insert(
                        format!("{mod_key}.up_proj"),
                        LoraPair {
                            a_f32,
                            b_f32: b_up,
                            num_experts,
                            rank,
                            in_dim,
                            out_dim: half,
                            scale,
                        },
                    );
                } else {
                    pairs.insert(
                        format!("{mod_key}.{param_name}"),
                        LoraPair {
                            a_f32,
                            b_f32,
                            num_experts,
                            rank,
                            in_dim,
                            out_dim,
                            scale,
                        },
                    );
                }
            } else {
                pairs.insert(
                    mod_key.clone(),
                    LoraPair {
                        a_f32,
                        b_f32,
                        num_experts,
                        rank,
                        in_dim,
                        out_dim,
                        scale,
                    },
                );
            }
        }

        if pairs.is_empty() {
            return Err(format!(
                "No LoRA A/B pairs found in {} (checked PEFT lora_A/lora_B and MLX lora_a/lora_b)",
                weights_path.display()
            ));
        }

        Ok(Self {
            format: actual_fmt,
            default_scale,
            default_rank,
            pairs,
        })
    }

    pub fn num_modules(&self) -> usize {
        self.pairs.len()
    }

    /// Add fused LoRA row delta `scale * (B[row, :] @ A[:, :])` into a single FP32 weight row
    /// of length `k` before quantization. Returns `true` if a matching 2D LoRA module was applied.
    pub fn add_row_delta_f32(
        &self,
        module_prefix: &str,
        row: usize,
        k: usize,
        out_row: &mut [f32],
    ) -> bool {
        let Some(pair) = self.get(module_prefix) else {
            return false;
        };
        if pair.num_experts != 1 || pair.in_dim != k || row >= pair.out_dim || out_row.len() < k {
            return false;
        }
        let r = pair.rank;
        let b_row = &pair.b_f32[row * r..(row + 1) * r];
        for (ri, &b_raw) in b_row.iter().enumerate() {
            let coeff = b_raw * pair.scale;
            if coeff == 0.0 {
                continue;
            }
            let a_row = &pair.a_f32[ri * k..(ri + 1) * k];
            for j in 0..k {
                out_row[j] += coeff * a_row[j];
            }
        }
        true
    }

    fn get(&self, base_prefix: &str) -> Option<&LoraPair> {
        let key = canonical_module_key(base_prefix);
        if let Some(p) = self.pairs.get(&key) {
            return Some(p);
        }
        if key.contains(".mlp.switch_mlp.") {
            let alt = key.replace(".mlp.switch_mlp.", ".mlp.experts.");
            if let Some(p) = self.pairs.get(&alt) {
                return Some(p);
            }
        }
        None
    }
}

/// Dequantize 1 row of MLX affine-quantized weights (`bits` in {4, 5, 6, 8}, `group_size` in {32, 64, 128}) to FP32.
pub(crate) fn dequant_mlx_row_f32(
    w_row: &[u8],
    s_row: &[u8],
    b_row: &[u8],
    sb_is_f16: bool,
    k: usize,
    bits: usize,
    group_size: usize,
    out: &mut [f32],
) {
    let groups = k / group_size;
    let mask = (1u32 << bits) - 1;
    let words = w_row.len() / 4;
    for g in 0..groups {
        let s_u16 = u16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]);
        let b_u16 = u16::from_le_bytes([b_row[g * 2], b_row[g * 2 + 1]]);
        let sc = if sb_is_f16 { f16_to_f32(s_u16) } else { bf16_to_f32(s_u16) };
        let bi = if sb_is_f16 { f16_to_f32(b_u16) } else { bf16_to_f32(b_u16) };
        let base = g * group_size;
        if bits == 4 {
            let half_g = group_size / 2;
            for i in 0..half_g {
                let byte = w_row[g * half_g + i];
                out[base + i * 2] = ((byte & 0x0F) as f32).mul_add(sc, bi);
                out[base + i * 2 + 1] = ((byte >> 4) as f32).mul_add(sc, bi);
            }
        } else if bits == 8 {
            for i in 0..group_size {
                out[base + i] = (w_row[base + i] as f32).mul_add(sc, bi);
            }
        } else {
            for i in 0..group_size {
                let idx = base + i;
                let bit = idx * bits;
                let wi = bit >> 5;
                let sh = bit & 31;
                let w0 = u32::from_le_bytes([
                    w_row[wi * 4],
                    w_row[wi * 4 + 1],
                    w_row[wi * 4 + 2],
                    w_row[wi * 4 + 3],
                ]);
                let mut v = w0 >> sh;
                if sh + bits > 32 && wi + 1 < words {
                    let w1 = u32::from_le_bytes([
                        w_row[(wi + 1) * 4],
                        w_row[(wi + 1) * 4 + 1],
                        w_row[(wi + 1) * 4 + 2],
                        w_row[(wi + 1) * 4 + 3],
                    ]);
                    v |= w1 << (32 - sh);
                }
                out[idx] = ((v & mask) as f32).mul_add(sc, bi);
            }
        }
    }
}

/// Re-quantize 1 FP32 row back into native MLX affine format (`bits` in {4, 5, 6, 8}, `group_size` in {32, 64, 128}).
pub(crate) fn quantize_mlx_row_f32(
    vals: &[f32],
    sb_is_f16: bool,
    bits: usize,
    group_size: usize,
    w_out: &mut [u8],
    s_out: &mut [u8],
    b_out: &mut [u8],
) {
    let k = vals.len();
    let groups = k / group_size;
    let qmax = ((1u32 << bits) - 1) as f32;
    w_out.fill(0);
    for g in 0..groups {
        let base = g * group_size;
        let grp = &vals[base..base + group_size];
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in grp {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let span = (mx - mn).max(0.0);
        let sc_raw = if span > 1e-12 { span / qmax } else { 0.0 };
        let s_u16 = if sb_is_f16 { f32_to_f16(sc_raw) } else { f32_to_bf16(sc_raw) };
        let b_u16 = if sb_is_f16 { f32_to_f16(mn) } else { f32_to_bf16(mn) };
        s_out[g * 2..g * 2 + 2].copy_from_slice(&s_u16.to_le_bytes());
        b_out[g * 2..g * 2 + 2].copy_from_slice(&b_u16.to_le_bytes());

        let sc = if sb_is_f16 { f16_to_f32(s_u16) } else { bf16_to_f32(s_u16) };
        let bi = if sb_is_f16 { f16_to_f32(b_u16) } else { bf16_to_f32(b_u16) };
        let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };

        if bits == 4 {
            let half_g = group_size / 2;
            for i in 0..half_g {
                let q0 = ((grp[i * 2] - bi) * inv_sc).round().clamp(0.0, qmax) as u8;
                let q1 = ((grp[i * 2 + 1] - bi) * inv_sc).round().clamp(0.0, qmax) as u8;
                w_out[g * half_g + i] = q0 | (q1 << 4);
            }
        } else if bits == 8 {
            for i in 0..group_size {
                w_out[base + i] = ((grp[i] - bi) * inv_sc).round().clamp(0.0, qmax) as u8;
            }
        } else {
            // Bit-pack 5-bit or 6-bit little-endian into u32 words (group_size up to 128 -> <= 24 words)
            let words_start = (base * bits) / 32;
            let words_end = ((base + group_size) * bits) / 32;
            let mut local_w = [0u32; 24];
            for i in 0..group_size {
                let q = ((grp[i] - bi) * inv_sc).round().clamp(0.0, qmax) as u32;
                let bit = i * bits;
                let wi = bit >> 5;
                let sh = bit & 31;
                local_w[wi] |= q << sh;
                if sh + bits > 32 {
                    local_w[wi + 1] |= q >> (32 - sh);
                }
            }
            for (li, wi) in (words_start..words_end).enumerate() {
                w_out[wi * 4..wi * 4 + 4].copy_from_slice(&local_w[li].to_le_bytes());
            }
        }
    }
}

/// Fuse a LoRA `(A, B, scale)` pair into an MLX quantized tensor (`w`, `s`, `b`) in parallel across CPU cores.
fn fuse_lora_into_quant_tensor(
    w_raw: &[u8],
    s_raw: &[u8],
    b_raw: &[u8],
    w_shape: &[usize],
    s_shape: &[usize],
    sb_dtype: &str,
    pair: &LoraPair,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String> {
    let s_cols = *s_shape.last().ok_or("bad scales shape")?;
    let w_cols = *w_shape.last().ok_or("bad weight shape")?;
    let k = pair.in_dim;
    if s_cols == 0 || k % s_cols != 0 {
        return Err(format!(
            "LoRA in_dim/scales mismatch: adapter in_dim={k}, scales cols={s_cols}"
        ));
    }
    let group_size = k / s_cols;
    if !matches!(group_size, 32 | 64 | 128) {
        return Err(format!(
            "Unsupported MLX group_size={group_size} (adapter in_dim={k}, scales cols={s_cols})"
        ));
    }
    let total_rows: usize = w_shape[..w_shape.len() - 1].iter().product();
    if total_rows != pair.num_experts * pair.out_dim {
        return Err(format!(
            "LoRA out_dim mismatch: base rows={total_rows}, adapter E*out={}",
            pair.num_experts * pair.out_dim
        ));
    }
    if (w_cols * 32) % k != 0 {
        return Err(format!(
            "Cannot infer MLX quant bits: w_cols={w_cols}, in_dim={k}"
        ));
    }
    let bits = (w_cols * 32) / k;
    if !matches!(bits, 4 | 5 | 6 | 8) {
        return Err(format!("Unsupported MLX quant bits={bits} during LoRA fusion"));
    }
    let sb_is_f16 = sb_dtype == "F16";
    let w_rb = (k * bits) / 8;
    let sb_rb = s_cols * 2;

    let mut out_w = vec![0u8; w_raw.len()];
    let mut out_s = vec![0u8; s_raw.len()];
    let mut out_b = vec![0u8; b_raw.len()];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(1, 16);
    let rows_per_t = total_rows.div_ceil(n_threads).max(1);

    std::thread::scope(|scope| {
        let mut rem_w = out_w.as_mut_slice();
        let mut rem_s = out_s.as_mut_slice();
        let mut rem_b = out_b.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < total_rows {
            let r1 = (r0 + rows_per_t).min(total_rows);
            let cnt = r1 - r0;
            let (cw, nw) = rem_w.split_at_mut(cnt * w_rb);
            let (cs, ns) = rem_s.split_at_mut(cnt * sb_rb);
            let (cb, nb) = rem_b.split_at_mut(cnt * sb_rb);
            rem_w = nw;
            rem_s = ns;
            rem_b = nb;
            let start_r = r0;
            scope.spawn(move || {
                let mut f32_row = vec![0.0f32; k];
                let rank = pair.rank;
                let out_dim = pair.out_dim;
                let scale = pair.scale;
                for lr in 0..cnt {
                    let r = start_r + lr;
                    let e = r / out_dim;
                    let er = r % out_dim;
                    dequant_mlx_row_f32(
                        &w_raw[r * w_rb..(r + 1) * w_rb],
                        &s_raw[r * sb_rb..(r + 1) * sb_rb],
                        &b_raw[r * sb_rb..(r + 1) * sb_rb],
                        sb_is_f16,
                        k,
                        bits,
                        group_size,
                        &mut f32_row,
                    );
                    let b_base = (e * out_dim + er) * rank;
                    let a_exp_base = e * rank * k;
                    for ri in 0..rank {
                        let bv = pair.b_f32[b_base + ri] * scale;
                        if bv == 0.0 {
                            continue;
                        }
                        let a_row = &pair.a_f32[a_exp_base + ri * k..a_exp_base + (ri + 1) * k];
                        for c in 0..k {
                            f32_row[c] += bv * a_row[c];
                        }
                    }
                    quantize_mlx_row_f32(
                        &f32_row,
                        sb_is_f16,
                        bits,
                        group_size,
                        &mut cw[lr * w_rb..(lr + 1) * w_rb],
                        &mut cs[lr * sb_rb..(lr + 1) * sb_rb],
                        &mut cb[lr * sb_rb..(lr + 1) * sb_rb],
                    );
                }
            });
            r0 = r1;
        }
    });

    Ok((out_w, out_s, out_b))
}

/// Fuse a LoRA pair into an unquantized float (`BF16`/`F16`/`F32`) weight tensor.
fn fuse_lora_into_float_tensor(
    w_raw: &[u8],
    dtype: &str,
    w_shape: &[usize],
    pair: &LoraPair,
) -> Result<Vec<u8>, String> {
    let k = *w_shape.last().ok_or("bad float weight shape")?;
    let total_rows: usize = w_shape[..w_shape.len() - 1].iter().product();
    if k != pair.in_dim || total_rows != pair.num_experts * pair.out_dim {
        return Err(format!(
            "LoRA float shape mismatch: base={w_shape:?}, adapter=({}, {}, {})",
            pair.num_experts, pair.out_dim, pair.in_dim
        ));
    }
    let mut vals = raw_to_f32(w_raw, dtype)?;
    let rank = pair.rank;
    let out_dim = pair.out_dim;
    let scale = pair.scale;
    for r in 0..total_rows {
        let e = r / out_dim;
        let er = r % out_dim;
        let b_base = (e * out_dim + er) * rank;
        let a_exp_base = e * rank * k;
        let dst = &mut vals[r * k..(r + 1) * k];
        for ri in 0..rank {
            let bv = pair.b_f32[b_base + ri] * scale;
            if bv == 0.0 {
                continue;
            }
            let a_row = &pair.a_f32[a_exp_base + ri * k..a_exp_base + (ri + 1) * k];
            for c in 0..k {
                dst[c] += bv * a_row[c];
            }
        }
    }
    f32_to_raw(&vals, dtype)
}

pub struct MergeStats {
    pub fused_modules: usize,
    pub total_adapter_modules: usize,
    pub rewritten_shards: usize,
    pub linked_shards: usize,
    pub elapsed_secs: f64,
}

/// Merge an MLX or PEFT LoRA adapter permanently into a base MLX safetensors checkpoint directory.
/// When `hardlink_unchanged` is true (used for cached `--lora` load fusion), shards not touched by
/// the LoRA adapter are hardlinked in <1 ms (falling back to copy across filesystems).
pub fn merge_lora_to_dir(
    base_dir: &Path,
    lora_dir: &Path,
    out_dir: &Path,
    hardlink_unchanged: bool,
) -> Result<MergeStats, String> {
    if crate::gguf::resolve_gguf_file(base_dir).is_some() {
        return Err(
            "--lora / merge-lora currently requires an MLX safetensors base model directory (or HF repo); GGUF LoRA fusion is not yet supported."
                .to_string(),
        );
    }

    let t0 = Instant::now();
    let adapter = LoraAdapter::load(lora_dir)?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create output dir {}: {e}", out_dir.display()))?;

    // Copy config / tokenizer / index metadata files
    for fname in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "model.safetensors.index.json",
    ] {
        let src = base_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, out_dir.join(fname))
                .map_err(|e| format!("copy {fname} to {}: {e}", out_dir.display()))?;
        }
    }

    // Enumerate safetensors shards in base_dir
    let mut shards: Vec<String> = Vec::new();
    let idx_path = base_dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let txt = fs::read_to_string(&idx_path)
            .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
        let root: Value =
            serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", idx_path.display()))?;
        if let Some(wm) = root["weight_map"].as_object() {
            let mut set = std::collections::BTreeSet::new();
            for v in wm.values() {
                if let Some(s) = v.as_str() {
                    set.insert(s.to_string());
                }
            }
            shards.extend(set);
        }
    } else if base_dir.join("model.safetensors").is_file() {
        shards.push("model.safetensors".to_string());
    } else {
        return Err(format!(
            "No model.safetensors or model.safetensors.index.json found in {}",
            base_dir.display()
        ));
    }

    let mut fused_modules = 0usize;
    let mut rewritten_shards = 0usize;
    let mut linked_shards = 0usize;

    for shard_name in &shards {
        let src_path = base_dir.join(shard_name);
        let dst_path = out_dir.join(shard_name);
        let (data_start, metas, metadata) = parse_safetensors_header(&src_path)?;

        // Identify matched weight prefixes in this shard
        let mut matched_prefixes: Vec<String> = Vec::new();
        for key in metas.keys() {
            if let Some(pfx) = key.strip_suffix(".weight") {
                if adapter.get(pfx).is_some() {
                    matched_prefixes.push(pfx.to_string());
                }
            }
        }

        if matched_prefixes.is_empty() {
            if dst_path.exists() || dst_path.symlink_metadata().is_ok() {
                let _ = fs::remove_file(&dst_path);
            }
            // Resolve HF hub relative symlinks (`../../blobs/<sha>`) before hardlinking so
            // hardlinks in `sinter-cache/lora-merged-*` point directly to the real blob inode.
            let real_src = fs::canonicalize(&src_path).unwrap_or_else(|_| src_path.clone());
            if hardlink_unchanged {
                if fs::hard_link(&real_src, &dst_path).is_err() {
                    fs::copy(&real_src, &dst_path)
                        .map_err(|e| format!("copy shard {shard_name}: {e}"))?;
                }
            } else {
                fs::copy(&real_src, &dst_path)
                    .map_err(|e| format!("copy shard {shard_name}: {e}"))?;
            }
            linked_shards += 1;
            continue;
        }

        // Rewrite this shard, fusing matched tensors and streaming untouched tensors verbatim
        let src_file =
            File::open(&src_path).map_err(|e| format!("open shard {shard_name}: {e}"))?;
        let mut overrides: HashMap<String, Vec<u8>> = HashMap::new();

        for pfx in &matched_prefixes {
            let pair = adapter
                .get(pfx)
                .ok_or_else(|| format!("missing LoRA adapter for `{pfx}`"))?;
            let wk = format!("{pfx}.weight");
            let sk = format!("{pfx}.scales");
            let bk = format!("{pfx}.biases");
            let wm = metas
                .get(&wk)
                .ok_or_else(|| format!("missing weight metadata `{wk}`"))?;
            let w_len = wm
                .end
                .checked_sub(wm.start)
                .ok_or_else(|| format!("invalid tensor offset range for `{wk}`"))?;
            let mut w_raw = vec![0u8; w_len];
            src_file
                .read_exact_at(&mut w_raw, (data_start + wm.start) as u64)
                .map_err(|e| format!("read `{wk}`: {e}"))?;

            if let (Some(sm), Some(bm)) = (metas.get(&sk), metas.get(&bk)) {
                let mut s_raw = vec![0u8; sm.end - sm.start];
                let mut b_raw = vec![0u8; bm.end - bm.start];
                src_file
                    .read_exact_at(&mut s_raw, (data_start + sm.start) as u64)
                    .map_err(|e| format!("read `{sk}`: {e}"))?;
                src_file
                    .read_exact_at(&mut b_raw, (data_start + bm.start) as u64)
                    .map_err(|e| format!("read `{bk}`: {e}"))?;
                let (nw, ns, nb) = fuse_lora_into_quant_tensor(
                    &w_raw, &s_raw, &b_raw, &wm.shape, &sm.shape, &sm.dtype, pair,
                )?;
                overrides.insert(wk, nw);
                overrides.insert(sk, ns);
                overrides.insert(bk, nb);
                fused_modules += 1;
            } else {
                let nw = fuse_lora_into_float_tensor(&w_raw, &wm.dtype, &wm.shape, pair)?;
                overrides.insert(wk, nw);
                fused_modules += 1;
            }
        }

        // Build new safetensors header preserving exact tensor list, dtypes, shapes, and byte sizes
        let mut hdr_map = serde_json::Map::new();
        if let Some(md) = metadata {
            hdr_map.insert("__metadata__".to_string(), md);
        }
        let mut offset = 0usize;
        let ordered_keys: Vec<String> = metas.keys().cloned().collect();
        for k in &ordered_keys {
            let m = &metas[k];
            let len = overrides.get(k).map(|v| v.len()).unwrap_or(m.end - m.start);
            hdr_map.insert(
                k.clone(),
                json!({
                    "dtype": m.dtype,
                    "shape": m.shape,
                    "data_offsets": [offset, offset + len],
                }),
            );
            offset += len;
        }
        let mut hdr_bytes =
            serde_json::to_vec(&Value::Object(hdr_map)).map_err(|e| format!("serialize header: {e}"))?;
        while hdr_bytes.len() % 8 != 0 {
            hdr_bytes.push(b' ');
        }

        let tmp_path = out_dir.join(format!(".{shard_name}.tmp"));
        {
            let out_f = File::create(&tmp_path)
                .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
            let mut w = BufWriter::with_capacity(4 * 1024 * 1024, out_f);
            w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
                .map_err(|e| format!("write hdr len: {e}"))?;
            w.write_all(&hdr_bytes)
                .map_err(|e| format!("write hdr: {e}"))?;

            let mut copy_buf = vec![0u8; 4 * 1024 * 1024];
            for k in &ordered_keys {
                if let Some(data) = overrides.get(k) {
                    w.write_all(data)
                        .map_err(|e| format!("write fused `{k}`: {e}"))?;
                } else {
                    let m = &metas[k];
                    let mut rem = m.end - m.start;
                    let mut pos = (data_start + m.start) as u64;
                    while rem > 0 {
                        let n = rem.min(copy_buf.len());
                        src_file
                            .read_exact_at(&mut copy_buf[..n], pos)
                            .map_err(|e| format!("stream read `{k}`: {e}"))?;
                        w.write_all(&copy_buf[..n])
                            .map_err(|e| format!("stream write `{k}`: {e}"))?;
                        pos += n as u64;
                        rem -= n;
                    }
                }
            }
            w.flush().map_err(|e| format!("flush {shard_name}: {e}"))?;
        }
        fs::rename(&tmp_path, &dst_path)
            .map_err(|e| format!("rename {}: {e}", dst_path.display()))?;
        rewritten_shards += 1;
    }

    if fused_modules == 0 {
        return Err(format!(
            "LoRA adapter in {} had {} module pairs, but 0 matched any weight tensor in {}",
            lora_dir.display(),
            adapter.num_modules(),
            base_dir.display()
        ));
    }

    Ok(MergeStats {
        fused_modules,
        total_adapter_modules: adapter.num_modules(),
        rewritten_shards,
        linked_shards,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Resolve `--lora <path-or-repo>`, fuse into a deterministic cached merged MLX directory (0 ms on
/// repeat runs, hardlinking untouched shards!), and return the merged model directory path.
pub fn resolve_or_cache_merged_lora(base_dir: &Path, lora_spec: &str) -> Result<PathBuf, String> {
    let lora_dir = download::resolve_or_download_model(lora_spec)?;
    let canon_base = fs::canonicalize(base_dir).unwrap_or_else(|_| base_dir.to_path_buf());
    let canon_lora = fs::canonicalize(&lora_dir).unwrap_or_else(|_| lora_dir.clone());

    let mut h = 0xCBF2_9CE4_8422_2325u64;
    h = fnv1a_update(h, b"sinter-lora-v2|");
    h = fnv1a_update(h, canon_base.to_string_lossy().as_bytes());
    h = fnv1a_update(h, b"|");
    h = fnv1a_update(h, canon_lora.to_string_lossy().as_bytes());
    for fname in ["adapter_config.json", "adapter_model.safetensors", "adapters.safetensors"] {
        let p = canon_lora.join(fname);
        if let Ok(md) = fs::metadata(&p) {
            h = fnv1a_update(h, fname.as_bytes());
            h = fnv1a_update(h, &md.len().to_le_bytes());
            if let Ok(mt) = md.modified().and_then(|t| t.duration_since(UNIX_EPOCH).map_err(|_| std::io::Error::other("time"))) {
                h = fnv1a_update(h, &mt.as_secs().to_le_bytes());
            }
        }
    }

    let hub_dir = download::hf_hub_dir()
        .ok_or("Could not determine HF cache directory for LoRA fusion cache")?;
    let cache_dir = hub_dir
        .join("sinter-cache")
        .join(format!("lora-merged-{h:016x}"));
    let marker = cache_dir.join(".sinter-lora-complete");
    if marker.is_file() {
        eprintln!(
            "[sinter] Using cached fused LoRA model at {} (0.00 ms runtime overhead)",
            cache_dir.display()
        );
        return Ok(cache_dir);
    }

    let adapter = LoraAdapter::load(&canon_lora)?;
    eprintln!(
        "[sinter] Fusing {:?} LoRA ({} modules, rank={}, scale={:.3}) into {} ...",
        adapter.format,
        adapter.num_modules(),
        adapter.default_rank,
        adapter.default_scale,
        canon_base.display()
    );
    let stats = merge_lora_to_dir(&canon_base, &canon_lora, &cache_dir, true)?;
    fs::write(
        &marker,
        format!(
            "base={}\nlora={}\nfused={}\n",
            canon_base.display(),
            canon_lora.display(),
            stats.fused_modules
        ),
    )
    .map_err(|e| format!("write marker: {e}"))?;
    eprintln!(
        "[sinter] LoRA fused: {}/{} modules merged in {:.2}s ({} shard(s) fused, {} linked) -> 0.00 ms runtime overhead",
        stats.fused_modules,
        stats.total_adapter_modules,
        stats.elapsed_secs,
        stats.rewritten_shards,
        stats.linked_shards
    );
    Ok(cache_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_safetensors(path: &Path, entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = serde_json::Map::new();
        let mut off = 0usize;
        for (name, dtype, shape, data) in entries {
            hdr.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [off, off + data.len()],
                }),
            );
            off += data.len();
        }
        let mut hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        while hb.len() % 8 != 0 {
            hb.push(b' ');
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        for (_, _, _, data) in entries {
            f.write_all(data).unwrap();
        }
    }

    #[test]
    fn peft_and_mlx_lora_fusion_match_fp32_reference_across_4_5_8_bit() {
        let out_dim = 32usize;
        let in_dim = 128usize; // 2 groups of 64
        let rank = 4usize;
        let alpha = 8.0f32;
        let scale = alpha / rank as f32;

        // Deterministic base FP32 weights, LoRA A [r, in], LoRA B [out, r], and input x [in]
        let mut w_base = vec![0.0f32; out_dim * in_dim];
        for r in 0..out_dim {
            for c in 0..in_dim {
                w_base[r * in_dim + c] = ((r * 13 + c * 7) as f32 * 0.11).sin() * 0.4;
            }
        }
        let mut a_peft = vec![0.0f32; rank * in_dim];
        for i in 0..rank * in_dim {
            a_peft[i] = ((i as f32) * 0.19).cos() * 0.25;
        }
        let mut b_peft = vec![0.0f32; out_dim * rank];
        for i in 0..out_dim * rank {
            b_peft[i] = ((i as f32) * 0.23).sin() * 0.30;
        }
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.17).sin()).collect();

        // Exact FP32 reference: y_ref = (W_base + scale * B @ A) @ x
        let mut w_ref = w_base.clone();
        for r in 0..out_dim {
            for ri in 0..rank {
                let bv = b_peft[r * rank + ri] * scale;
                for c in 0..in_dim {
                    w_ref[r * in_dim + c] += bv * a_peft[ri * in_dim + c];
                }
            }
        }
        let mut y_ref = vec![0.0f32; out_dim];
        for r in 0..out_dim {
            for c in 0..in_dim {
                y_ref[r] += w_ref[r * in_dim + c] * x[c];
            }
        }

        let pair = LoraPair {
            a_f32: a_peft.clone(),
            b_f32: b_peft.clone(),
            num_experts: 1,
            rank,
            in_dim,
            out_dim,
            scale,
        };

        for bits in [4usize, 5, 8] {
            let w_rb = (in_dim * bits) / 8;
            let sb_rb = (in_dim / 64) * 2;
            let mut qw = vec![0u8; out_dim * w_rb];
            let mut qs = vec![0u8; out_dim * sb_rb];
            let mut qb = vec![0u8; out_dim * sb_rb];
            for r in 0..out_dim {
                quantize_mlx_row_f32(
                    &w_base[r * in_dim..(r + 1) * in_dim],
                    false,
                    bits,
                    64,
                    &mut qw[r * w_rb..(r + 1) * w_rb],
                    &mut qs[r * sb_rb..(r + 1) * sb_rb],
                    &mut qb[r * sb_rb..(r + 1) * sb_rb],
                );
            }
            let (fw, fs, fb) = fuse_lora_into_quant_tensor(
                &qw,
                &qs,
                &qb,
                &[out_dim, (in_dim * bits) / 32],
                &[out_dim, in_dim / 64],
                "BF16",
                &pair,
            )
            .unwrap();

            let mut max_err = 0.0f32;
            let mut dot_xy = 0.0f64;
            let mut nx = 0.0f64;
            let mut ny = 0.0f64;
            let mut row_f32 = vec![0.0f32; in_dim];
            for r in 0..out_dim {
                dequant_mlx_row_f32(
                    &fw[r * w_rb..(r + 1) * w_rb],
                    &fs[r * sb_rb..(r + 1) * sb_rb],
                    &fb[r * sb_rb..(r + 1) * sb_rb],
                    false,
                    in_dim,
                    bits,
                    64,
                    &mut row_f32,
                );
                let y_got: f32 = row_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                max_err = max_err.max((y_got - y_ref[r]).abs());
                dot_xy += (y_got as f64) * (y_ref[r] as f64);
                nx += (y_got as f64) * (y_got as f64);
                ny += (y_ref[r] as f64) * (y_ref[r] as f64);
            }
            let cos_sim = dot_xy / (nx.sqrt() * ny.sqrt());
            let (tol, min_cos) = match bits {
                8 => (0.05f32, 0.99995f64),
                5 => (0.35f32, 0.999f64),
                _ => (0.50f32, 0.995f64),
            };
            assert!(
                max_err < tol && cos_sim > min_cos,
                "bits={bits} LoRA fusion mismatch: max_err={max_err} (tol={tol}), cos_sim={cos_sim:.6} (min={min_cos})"
            );
        }

        // End-to-end disk roundtrip for BOTH PEFT and MLX adapter formats + merge_lora_to_dir
        let tmp_root = std::env::temp_dir().join(format!("sinter_lora_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_root);
        let base_dir = tmp_root.join("base");
        let peft_dir = tmp_root.join("peft");
        let mlx_dir = tmp_root.join("mlx");
        let out_peft = tmp_root.join("out_peft");
        let out_mlx = tmp_root.join("out_mlx");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&peft_dir).unwrap();
        fs::create_dir_all(&mlx_dir).unwrap();

        fs::write(base_dir.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        let w_rb = (in_dim * 8) / 8;
        let sb_rb = (in_dim / 64) * 2;
        let mut qw = vec![0u8; out_dim * w_rb];
        let mut qs = vec![0u8; out_dim * sb_rb];
        let mut qb = vec![0u8; out_dim * sb_rb];
        for r in 0..out_dim {
            quantize_mlx_row_f32(
                &w_base[r * in_dim..(r + 1) * in_dim],
                false,
                8,
                64,
                &mut qw[r * w_rb..(r + 1) * w_rb],
                &mut qs[r * sb_rb..(r + 1) * sb_rb],
                &mut qb[r * sb_rb..(r + 1) * sb_rb],
            );
        }
        write_test_safetensors(
            &base_dir.join("model.safetensors"),
            &[
                ("model.layers.0.self_attn.q_proj.weight", "U32", vec![out_dim, in_dim / 4], qw),
                ("model.layers.0.self_attn.q_proj.scales", "BF16", vec![out_dim, in_dim / 64], qs),
                ("model.layers.0.self_attn.q_proj.biases", "BF16", vec![out_dim, in_dim / 64], qb),
            ],
        );

        // Write PEFT adapter
        fs::write(
            peft_dir.join("adapter_config.json"),
            format!(r#"{{"r":{rank},"lora_alpha":{alpha}}}"#),
        )
        .unwrap();
        write_test_safetensors(
            &peft_dir.join("adapter_model.safetensors"),
            &[
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    "F32",
                    vec![rank, in_dim],
                    f32_to_raw(&a_peft, "F32").unwrap(),
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    "F32",
                    vec![out_dim, rank],
                    f32_to_raw(&b_peft, "F32").unwrap(),
                ),
            ],
        );

        // Write MLX adapter (transposed A=[in, r], B=[r, out], scale=2.0)
        fs::write(
            mlx_dir.join("adapter_config.json"),
            format!(r#"{{"lora_parameters":{{"rank":{rank},"scale":{scale}}}}}"#),
        )
        .unwrap();
        let a_mlx = transpose_2d(&a_peft, rank, in_dim);
        let b_mlx = transpose_2d(&b_peft, out_dim, rank);
        write_test_safetensors(
            &mlx_dir.join("adapters.safetensors"),
            &[
                (
                    "model.layers.0.self_attn.q_proj.lora_a",
                    "F32",
                    vec![in_dim, rank],
                    f32_to_raw(&a_mlx, "F32").unwrap(),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_b",
                    "F32",
                    vec![rank, out_dim],
                    f32_to_raw(&b_mlx, "F32").unwrap(),
                ),
            ],
        );

        let st_peft = merge_lora_to_dir(&base_dir, &peft_dir, &out_peft, false).unwrap();
        let st_mlx = merge_lora_to_dir(&base_dir, &mlx_dir, &out_mlx, false).unwrap();
        assert_eq!(st_peft.fused_modules, 1);
        assert_eq!(st_mlx.fused_modules, 1);

        // PEFT and MLX fused checkpoints must produce bit-identical safetensors weights!
        let tp = read_all_safetensors(&out_peft.join("model.safetensors")).unwrap();
        let tm = read_all_safetensors(&out_mlx.join("model.safetensors")).unwrap();
        assert_eq!(
            tp["model.layers.0.self_attn.q_proj.weight"].data,
            tm["model.layers.0.self_attn.q_proj.weight"].data
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn peft_moe_param_wrapper_3d_fusion_matches_exact_einsum() {
        // Verify PEFT 0.22 `target_parameters` ParamWrapper layout on 5-bit 3D `switch_mlp.down_proj`:
        //   lora_A: [E * r, in_dim] -> [E, r, in_dim]
        //   lora_B: [out_dim, r * E] -> [out_dim, r, E]
        //   delta_W[e, o, i] = scale * sum_ri B[o, ri, e] * A[e, ri, i]
        let num_experts = 4usize;
        let out_dim = 16usize;
        let in_dim = 128usize;
        let rank = 2usize;
        let alpha = 2.0f32;
        let scale = alpha / rank as f32;

        let mut w_base = vec![0.0f32; num_experts * out_dim * in_dim];
        for e in 0..num_experts {
            for o in 0..out_dim {
                for i in 0..in_dim {
                    let idx = (e * out_dim + o) * in_dim + i;
                    w_base[idx] = ((e * 31 + o * 13 + i * 7) as f32 * 0.09).sin() * 0.35;
                }
            }
        }
        // Raw PEFT lora_A [E*r, in_dim]
        let mut a_raw = vec![0.0f32; num_experts * rank * in_dim];
        for i in 0..a_raw.len() {
            a_raw[i] = ((i as f32) * 0.17).cos() * 0.22;
        }
        // Raw PEFT lora_B [out_dim, r*E] (indexed as [o, ri, e])
        let mut b_raw = vec![0.0f32; out_dim * rank * num_experts];
        for i in 0..b_raw.len() {
            b_raw[i] = ((i as f32) * 0.29).sin() * 0.28;
        }

        // Exact reference W_ref[e, o, i]
        let mut w_ref = w_base.clone();
        for e in 0..num_experts {
            for o in 0..out_dim {
                for ri in 0..rank {
                    let bv = b_raw[o * (rank * num_experts) + ri * num_experts + e] * scale;
                    for i in 0..in_dim {
                        let av = a_raw[(e * rank + ri) * in_dim + i];
                        w_ref[(e * out_dim + o) * in_dim + i] += bv * av;
                    }
                }
            }
        }

        let tmp_root =
            std::env::temp_dir().join(format!("sinter_moe_lora_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_root);
        let base_dir = tmp_root.join("base");
        let peft_dir = tmp_root.join("peft");
        let out_dir = tmp_root.join("out");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&peft_dir).unwrap();
        fs::write(base_dir.join("config.json"), r#"{"model_type":"qwen4"}"#).unwrap();

        // Base 5-bit MLX tensor with group_size=64 (just like Unsloth Qwen4 switch_mlp.down_proj!)
        let bits = 5usize;
        let gs = 64usize;
        let total_rows = num_experts * out_dim;
        let w_rb = (in_dim * bits) / 8;
        let sb_rb = (in_dim / gs) * 2;
        let mut qw = vec![0u8; total_rows * w_rb];
        let mut qs = vec![0u8; total_rows * sb_rb];
        let mut qb = vec![0u8; total_rows * sb_rb];
        for r in 0..total_rows {
            quantize_mlx_row_f32(
                &w_base[r * in_dim..(r + 1) * in_dim],
                false,
                bits,
                gs,
                &mut qw[r * w_rb..(r + 1) * w_rb],
                &mut qs[r * sb_rb..(r + 1) * sb_rb],
                &mut qb[r * sb_rb..(r + 1) * sb_rb],
            );
        }
        write_test_safetensors(
            &base_dir.join("model.safetensors"),
            &[
                (
                    "model.layers.8.mlp.switch_mlp.down_proj.weight",
                    "U32",
                    vec![num_experts, out_dim, (in_dim * bits) / 32],
                    qw,
                ),
                (
                    "model.layers.8.mlp.switch_mlp.down_proj.scales",
                    "BF16",
                    vec![num_experts, out_dim, in_dim / gs],
                    qs,
                ),
                (
                    "model.layers.8.mlp.switch_mlp.down_proj.biases",
                    "BF16",
                    vec![num_experts, out_dim, in_dim / gs],
                    qb,
                ),
            ],
        );

        fs::write(
            peft_dir.join("adapter_config.json"),
            format!(
                r#"{{"r":{rank},"lora_alpha":{alpha},"target_parameters":["model.language_model.layers.8.mlp.experts.down_proj"]}}"#
            ),
        )
        .unwrap();
        write_test_safetensors(
            &peft_dir.join("adapter_model.safetensors"),
            &[
                (
                    "base_model.model.model.language_model.layers.8.mlp.experts.lora_A.weight",
                    "F32",
                    vec![num_experts * rank, in_dim],
                    f32_to_raw(&a_raw, "F32").unwrap(),
                ),
                (
                    "base_model.model.model.language_model.layers.8.mlp.experts.lora_B.weight",
                    "F32",
                    vec![out_dim, rank * num_experts],
                    f32_to_raw(&b_raw, "F32").unwrap(),
                ),
            ],
        );

        let stats = merge_lora_to_dir(&base_dir, &peft_dir, &out_dir, false).unwrap();
        assert_eq!(stats.fused_modules, 1);
        assert_eq!(stats.total_adapter_modules, 1);

        let merged = read_all_safetensors(&out_dir.join("model.safetensors")).unwrap();
        let fw = &merged["model.layers.8.mlp.switch_mlp.down_proj.weight"].data;
        let fs_d = &merged["model.layers.8.mlp.switch_mlp.down_proj.scales"].data;
        let fb = &merged["model.layers.8.mlp.switch_mlp.down_proj.biases"].data;

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut row_f32 = vec![0.0f32; in_dim];
        for r in 0..total_rows {
            dequant_mlx_row_f32(
                &fw[r * w_rb..(r + 1) * w_rb],
                &fs_d[r * sb_rb..(r + 1) * sb_rb],
                &fb[r * sb_rb..(r + 1) * sb_rb],
                false,
                in_dim,
                bits,
                gs,
                &mut row_f32,
            );
            for i in 0..in_dim {
                let got = row_f32[i] as f64;
                let rf = w_ref[r * in_dim + i] as f64;
                dot += got * rf;
                na += got * got;
                nb += rf * rf;
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.999, "PEFT 3D MoE ParamWrapper cosine similarity too low: {cos:.6}");
        let _ = fs::remove_dir_all(&tmp_root);
    }
}
