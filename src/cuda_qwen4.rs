//! Qwen4-35B-A3B CUDA Persistent Cooperative Megakernel Engine.
//!
//! Full Qwen4 architecture on NVIDIA GPUs (A100, L4, H100, RTX 4090/5090):
//! - Hyper-Connections (`HCx4` stream mixing)
//! - Zero-copy host `mmap` Per-Layer Embeddings (`PLE`, saves ~12 GB VRAM -> fits 35B-A3B on 24 GB L4!)
//! - 30 Gated DeltaNet linear-attention layers + 10 Full GQA/QSA sparse-attention layers
//! - 256-Expert Top-8 + 1 Shared MoE with lossless BF16 scale/bias Q4 unpacking
//! - Full state snapshotting (KV caches + DeltaNet recurrent states + PLE conv & n-gram history)
//!   for instant multi-turn prefix cache reuse.

#![cfg(not(target_os = "macos"))]

use std::collections::{BTreeSet, HashMap};
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::Value;

use crate::config::{ModelFamily, Qwen4Config, detect_model_family};
use crate::cuda::{CudaBuffer, CudaContext, CudaFunction, CudaModule};
use crate::gguf::{f16_to_f32, f32_to_f16};

const QWEN4_CU_SRC: &str = include_str!("../shaders/qwen4.cu");

// ============================================================================
// POSIX Zero-Copy mmap for ~12 GB PLE N-Gram Embedding Tables (0 bytes VRAM!)
// ============================================================================
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_RANDOM: i32 = 1;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

struct MmapFile {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Err(format!("empty file {}", path.display()));
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if ptr == (-1isize as *mut c_void) || ptr.is_null() {
            return Err(format!("mmap failed for {}", path.display()));
        }
        unsafe {
            madvise(ptr, len, MADV_RANDOM);
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

// ============================================================================
// Exact Qwen4 PLE SplitMix64 N-Gram Hash & Zero-Copy Table Reader
// ============================================================================
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn is_prime(v: u64) -> bool {
    if v < 2 { return false; }
    if v % 2 == 0 { return v == 2; }
    let mut d = 3u64;
    while d * d <= v {
        if v % d == 0 { return false; }
        d += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) { p += 1; }
    }
    p
}

fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(M1);
    v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

fn ngram_multipliers(vocab_size: u64, ngram_size: usize, seed: u64) -> Vec<u64> {
    let half = (((1u64 << 63) - 1) / vocab_size.max(1) / 2).max(1);
    (0..ngram_size)
        .map(|i| {
            let arg = seed.wrapping_add(GAMMA.wrapping_mul((i + 1) as u64));
            2 * (splitmix64(arg) % half) + 1
        })
        .collect()
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn dequant_mlx_row_f32_local(
    w_raw: &[u8],
    s_raw: &[u8],
    b_raw: &[u8],
    sb_is_f16: bool,
    k: usize,
    bits: usize,
    group_size: usize,
    dst: &mut [f32],
) {
    let groups = k / group_size;
    let vals_per_u32 = 32 / bits;
    let mask = (1u32 << bits) - 1;
    for g in 0..groups {
        let s16 = u16::from_le_bytes([s_raw[g * 2], s_raw[g * 2 + 1]]);
        let b16 = u16::from_le_bytes([b_raw[g * 2], b_raw[g * 2 + 1]]);
        let sc = if sb_is_f16 { f16_to_f32(s16) } else { bf16_to_f32(s16) };
        let bi = if sb_is_f16 { f16_to_f32(b16) } else { bf16_to_f32(b16) };
        if bits == 4 || bits == 8 {
            let words_per_g = group_size / vals_per_u32;
            let w_base = g * words_per_g * 4;
            for wi in 0..words_per_g {
                let off = w_base + wi * 4;
                let word = u32::from_le_bytes([w_raw[off], w_raw[off + 1], w_raw[off + 2], w_raw[off + 3]]);
                for j in 0..vals_per_u32 {
                    let q = ((word >> (j * bits)) & mask) as f32;
                    dst[g * group_size + wi * vals_per_u32 + j] = q * sc + bi;
                }
            }
        } else {
            // General bit-packed (e.g. 5-bit or 6-bit)
            for i in 0..group_size {
                let bit_off = (g * group_size + i) * bits;
                let byte_i = bit_off / 8;
                let shift = bit_off % 8;
                let mut acc = 0u32;
                for b in 0..3 {
                    if byte_i + b < w_raw.len() {
                        acc |= (w_raw[byte_i + b] as u32) << (b * 8);
                    }
                }
                let q = ((acc >> shift) & mask) as f32;
                dst[g * group_size + i] = q * sc + bi;
            }
        }
    }
}

struct NgramHeadTable {
    file_idx: usize,
    w_offset: usize,
    s_offset: usize,
    b_offset: usize,
    sb_is_f16: bool,
    bits: usize,
    group_size: usize,
    rows: u64,
    head_dim: usize,
}

struct PleNgramReader {
    mmaps: Vec<MmapFile>,
    heads: Vec<NgramHeadTable>,
    mults: Vec<u64>,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_id: u32,
    history: Vec<u32>,
}

impl PleNgramReader {
    fn open(
        _model_dir: &Path,
        cfg: &Qwen4Config,
        ple_layer_idx: usize,
        model_prefix: &str,
        st: &SafeTensorsReader,
    ) -> Result<Self, String> {
        let n_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let head_dim = cfg.ple_embed_dim / n_heads;
        let base_prefix = format!("{model_prefix}layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding.");
        let prefix = if st.has(&format!("{base_prefix}0.weight")) {
            base_prefix
        } else if st.has(&format!("{base_prefix}shards.0.weight")) {
            format!("{base_prefix}shards.")
        } else {
            return Err(format!("Missing PLE n-gram tensor `{base_prefix}0.weight`"));
        };

        let mut file_set: BTreeSet<PathBuf> = BTreeSet::new();
        for h in 0..n_heads {
            for suf in ["weight", "scales", "biases"] {
                let meta = st
                    .meta(&format!("{prefix}{h}.{suf}"))
                    .ok_or_else(|| format!("Missing PLE n-gram tensor `{prefix}{h}.{suf}`"))?;
                file_set.insert(meta.file_path.clone());
            }
        }
        let file_list: Vec<PathBuf> = file_set.into_iter().collect();
        let file_to_idx: HashMap<PathBuf, usize> = file_list
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i))
            .collect();
        let mut mmaps = Vec::with_capacity(file_list.len());
        for p in &file_list {
            mmaps.push(MmapFile::open(p)?);
        }

        let mut heads = Vec::with_capacity(n_heads);
        for h in 0..n_heads {
            let expected_rows = nth_prime_after((cfg.ngram_vocab_size_base - 1) as u64, h + 1);
            let wm = st.meta(&format!("{prefix}{h}.weight")).unwrap();
            let sm = st.meta(&format!("{prefix}{h}.scales")).unwrap();
            let bm = st.meta(&format!("{prefix}{h}.biases")).unwrap();
            if wm.file_path != sm.file_path || wm.file_path != bm.file_path {
                return Err(format!("PLE head {h} split across shards"));
            }
            let w_cols = wm.shape.get(1).copied().unwrap_or(head_dim / 8);
            let s_cols = sm.shape.get(1).copied().unwrap_or(head_dim / 64).max(1);
            let group_size = head_dim / s_cols;
            let bits = (w_cols * 32) / head_dim;
            heads.push(NgramHeadTable {
                file_idx: file_to_idx[&wm.file_path],
                w_offset: wm.data_start as usize + wm.offsets.0,
                s_offset: sm.data_start as usize + sm.offsets.0,
                b_offset: bm.data_start as usize + bm.offsets.0,
                sb_is_f16: sm.dtype == "F16",
                bits,
                group_size,
                rows: expected_rows,
                head_dim,
            });
        }
        let mults = ngram_multipliers(cfg.vocab_size as u64, cfg.ngram_size, cfg.ple_seed);
        let history = vec![cfg.ple_eos_token_id; cfg.ngram_size - 1];
        Ok(Self {
            mmaps,
            heads,
            mults,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos_id: cfg.ple_eos_token_id,
            history,
        })
    }

    fn reset(&mut self) {
        for h in &mut self.history {
            *h = self.eos_id;
        }
    }

    fn step_lookup(&mut self, token_id: u32, out: &mut [f32]) {
        let n = self.ngram_size;
        let eos = self.eos_id;
        let mut prev = [0u32; 8];
        prev[0] = token_id;
        prev[1] = self.history[n - 2];
        for s in 2..n {
            prev[s] = if prev[s - 1] == eos { eos } else { self.history[n - 1 - s] };
        }
        let mut mixed = (prev[0] as u64).wrapping_mul(self.mults[0]);
        for s in 1..n {
            mixed ^= (prev[s] as u64).wrapping_mul(self.mults[s]);
            let lo = (s - 1) * self.heads_per_ngram;
            for j in 0..self.heads_per_ngram {
                let h = lo + j;
                let tbl = &self.heads[h];
                let row = (mixed % tbl.rows) as usize;
                let hd = tbl.head_dim;
                let slice = self.mmaps[tbl.file_idx].as_slice();
                let groups = hd / tbl.group_size;
                let row_w_bytes = (hd * tbl.bits) / 8;
                let w_ptr = &slice[tbl.w_offset + row * row_w_bytes..tbl.w_offset + (row + 1) * row_w_bytes];
                let s_ptr = &slice[tbl.s_offset + row * groups * 2..tbl.s_offset + (row + 1) * groups * 2];
                let b_ptr = &slice[tbl.b_offset + row * groups * 2..tbl.b_offset + (row + 1) * groups * 2];
                dequant_mlx_row_f32_local(
                    w_ptr,
                    s_ptr,
                    b_ptr,
                    tbl.sb_is_f16,
                    hd,
                    tbl.bits,
                    tbl.group_size,
                    &mut out[h * hd..(h + 1) * hd],
                );
            }
        }
        // Advance history: shift left and append token_id
        for i in 0..(n - 2) {
            self.history[i] = self.history[i + 1];
        }
        self.history[n - 2] = token_id;
    }
}

// ============================================================================
// SafeTensors Reader (auto-handles pure 4-bit MLX AND mixed/float checkpoints)
// ============================================================================
struct SafeTensorMeta {
    file_path: PathBuf,
    data_start: u64,
    dtype: String,
    shape: Vec<usize>,
    offsets: (usize, usize),
}

struct SafeTensorsReader {
    tensors: HashMap<String, SafeTensorMeta>,
}

impl SafeTensorsReader {
    fn open(dir: &Path) -> Result<Self, String> {
        let mut files = Vec::new();
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("read {}: {e}", index_path.display()))?;
            let val: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {e}", index_path.display()))?;
            let mut seen = BTreeSet::new();
            if let Some(map) = val.get("weight_map").and_then(|v| v.as_object()) {
                for v in map.values() {
                    if let Some(f) = v.as_str() {
                        seen.insert(f.to_string());
                    }
                }
            }
            for f in seen {
                files.push(dir.join(f));
            }
        } else {
            let single = dir.join("model.safetensors");
            if single.exists() {
                files.push(single);
            } else {
                for entry in std::fs::read_dir(dir).map_err(|e| format!("read_dir: {e}"))? {
                    let p = entry.map_err(|e| e.to_string())?.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                        files.push(p);
                    }
                }
                files.sort();
            }
        }
        let mut tensors = HashMap::new();
        for path in files {
            let mut f = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            let mut hdr_bytes = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
            let hdr: Value = serde_json::from_slice(&hdr_bytes).map_err(|e| e.to_string())?;
            let data_start = 8 + hdr_len as u64;
            if let Some(obj) = hdr.as_object() {
                for (name, info) in obj {
                    if name == "__metadata__" { continue; }
                    let dtype = info.get("dtype").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let shape: Vec<usize> = info
                        .get("shape")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                        .unwrap_or_default();
                    if let Some(arr) = info.get("data_offsets").and_then(|v| v.as_array()) {
                        if arr.len() == 2 {
                            tensors.insert(
                                name.clone(),
                                SafeTensorMeta {
                                    file_path: path.clone(),
                                    data_start,
                                    dtype,
                                    shape,
                                    offsets: (arr[0].as_u64().unwrap_or(0) as usize, arr[1].as_u64().unwrap_or(0) as usize),
                                },
                            );
                        }
                    }
                }
            }
        }
        Ok(Self { tensors })
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn meta(&self, name: &str) -> Option<&SafeTensorMeta> {
        self.tensors.get(name)
    }

    fn read_raw(&self, name: &str) -> Result<(&SafeTensorMeta, Vec<u8>), String> {
        let meta = self.tensors.get(name).ok_or_else(|| format!("missing tensor `{name}`"))?;
        let f = File::open(&meta.file_path).map_err(|e| e.to_string())?;
        let len = meta.offsets.1 - meta.offsets.0;
        let mut buf = vec![0u8; len];
        f.read_exact_at(&mut buf, meta.data_start + meta.offsets.0 as u64)
            .map_err(|e| format!("read `{name}`: {e}"))?;
        Ok((meta, buf))
    }

    fn read_f32(&self, name: &str, add_one: bool) -> Result<Vec<f32>, String> {
        let (meta, raw) = self.read_raw(name)?;
        let mut vals: Vec<f32> = match meta.dtype.as_str() {
            "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "BF16" => raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            "F16" => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            other => return Err(format!("unsupported float dtype `{other}` for `{name}`")),
        };
        if add_one {
            for v in &mut vals { *v += 1.0; }
        }
        Ok(vals)
    }

    fn read_f16_bits(&self, prefix: &str, expected_k: usize) -> Result<Vec<u16>, String> {
        let sk = format!("{prefix}.scales");
        if self.has(&sk) {
            let (wm, w_raw) = self.read_raw(&format!("{prefix}.weight"))?;
            let (sm, s_raw) = self.read_raw(&sk)?;
            let (_, b_raw) = self.read_raw(&format!("{prefix}.biases"))?;
            let total_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
            let s_cols = *sm.shape.last().unwrap_or(&1);
            let w_cols = *wm.shape.last().unwrap_or(&1);
            let gs = expected_k / s_cols;
            let bits = (w_cols * 32) / expected_k;
            let w_rb = (expected_k * bits) / 8;
            let sb_rb = s_cols * 2;
            let sb_is_f16 = sm.dtype == "F16";
            let mut out = vec![0u16; total_rows * expected_k];
            let mut tmp = vec![0.0f32; expected_k];
            for r in 0..total_rows {
                dequant_mlx_row_f32_local(
                    &w_raw[r * w_rb..(r + 1) * w_rb],
                    &s_raw[r * sb_rb..(r + 1) * sb_rb],
                    &b_raw[r * sb_rb..(r + 1) * sb_rb],
                    sb_is_f16,
                    expected_k,
                    bits,
                    gs,
                    &mut tmp,
                );
                for c in 0..expected_k {
                    out[r * expected_k + c] = f32_to_f16(tmp[c]);
                }
            }
            Ok(out)
        } else {
            let (meta, raw) = self.read_raw(&format!("{prefix}.weight"))?;
            match meta.dtype.as_str() {
                "F16" => Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
                "BF16" => Ok(raw.chunks_exact(2).map(|c| f32_to_f16(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))).collect()),
                "F32" => Ok(raw.chunks_exact(4).map(|c| f32_to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect()),
                other => Err(format!("unsupported dtype `{other}` for f16 `{prefix}`")),
            }
        }
    }

    /// Reads an MLX affine Q4/Q5/Q8 or float tensor and returns `(w_u32, sb_bf16_u32)` in Q4 group_size=64.
    /// Zero-copy fast path for native 4-bit G=64 BF16 safetensors (used by `mlx-community/Qwen4-35B-A3B-4bit-text`!).
    fn read_q4_bf16(&self, prefix: &str, expected_k: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
        let sk = format!("{prefix}.scales");
        if self.has(&sk) {
            let (wm, w_raw) = self.read_raw(&format!("{prefix}.weight"))?;
            let (sm, s_raw) = self.read_raw(&sk)?;
            let (_, b_raw) = self.read_raw(&format!("{prefix}.biases"))?;
            let total_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
            let s_cols = *sm.shape.last().unwrap_or(&1);
            let w_cols = *wm.shape.last().unwrap_or(&1);
            let gs = expected_k / s_cols;
            let bits = (w_cols * 32) / expected_k;

            if bits == 4 && gs == 64 {
                let w_u32: Vec<u32> = w_raw
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let sb_is_f16 = sm.dtype == "F16";
                let sb: Vec<u32> = s_raw
                    .chunks_exact(2)
                    .zip(b_raw.chunks_exact(2))
                    .map(|(sc, bc)| {
                        let s16 = u16::from_le_bytes([sc[0], sc[1]]);
                        let b16 = u16::from_le_bytes([bc[0], bc[1]]);
                        let s_bf = if sb_is_f16 { f32_to_bf16(f16_to_f32(s16)) } else { s16 };
                        let b_bf = if sb_is_f16 { f32_to_bf16(f16_to_f32(b16)) } else { b16 };
                        (s_bf as u32) | ((b_bf as u32) << 16)
                    })
                    .collect();
                return Ok((w_u32, sb));
            }

            // Requantize non-4bit / non-gs64 (e.g. Unsloth 5-bit/8-bit layers) into Q4 G=64 BF16
            let w_rb = (expected_k * bits) / 8;
            let sb_rb = s_cols * 2;
            let sb_is_f16 = sm.dtype == "F16";
            let mut f32_mat = vec![0.0f32; total_rows * expected_k];
            for r in 0..total_rows {
                dequant_mlx_row_f32_local(
                    &w_raw[r * w_rb..(r + 1) * w_rb],
                    &s_raw[r * sb_rb..(r + 1) * sb_rb],
                    &b_raw[r * sb_rb..(r + 1) * sb_rb],
                    sb_is_f16,
                    expected_k,
                    bits,
                    gs,
                    &mut f32_mat[r * expected_k..(r + 1) * expected_k],
                );
            }
            Ok(quantize_f32_to_q4_bf16(total_rows, expected_k, &f32_mat))
        } else {
            let vals = self.read_f32(&format!("{prefix}.weight"), false)?;
            let total_rows = vals.len() / expected_k;
            Ok(quantize_f32_to_q4_bf16(total_rows, expected_k, &vals))
        }
    }
}

fn quantize_f32_to_q4_bf16(rows: usize, cols: usize, data: &[f32]) -> (Vec<u32>, Vec<u32>) {
    assert_eq!(cols % 64, 0);
    let groups = cols / 64;
    let words_per_row = cols / 8;
    let mut w_u32 = vec![0u32; rows * words_per_row];
    let mut sb = vec![0u32; rows * groups];

    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        for g in 0..groups {
            let grp = &row[g * 64..(g + 1) * 64];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in grp {
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            let scale = if (mx - mn) > 1e-8 { (mx - mn) / 15.0 } else { 1e-6 };
            let s_bf = f32_to_bf16(scale);
            let b_bf = f32_to_bf16(mn);
            sb[r * groups + g] = (s_bf as u32) | ((b_bf as u32) << 16);
            let s_rt = bf16_to_f32(s_bf).max(1e-7);
            let b_rt = bf16_to_f32(b_bf);
            let inv_rt = 1.0 / s_rt;

            for wi in 0..8 {
                let mut packed = 0u32;
                for nib in 0..8 {
                    let v = grp[wi * 8 + nib];
                    let q = ((v - b_rt) * inv_rt).round().clamp(0.0, 15.0) as u32;
                    packed |= q << (nib * 4);
                }
                w_u32[r * words_per_row + g * 8 + wi] = packed;
            }
        }
    }
    (w_u32, sb)
}

// ============================================================================
// #[repr(C)] CUDA Kernel Descriptors (100% matching shaders/qwen4.cu)
// ============================================================================
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q4Mat {
    w_u4: u64,
    sb_bf16: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4LayerDesc {
    is_linear: u32,
    has_ple: u32,
    _pad0: u32,
    _pad1: u32,

    attn_hc_norm: u64,
    attn_hc_down: Q4Mat,
    attn_hc_up: Q4Mat,

    mlp_hc_norm: u64,
    mlp_hc_down: Q4Mat,
    mlp_hc_up: Q4Mat,

    in0: Q4Mat,
    in1: Q4Mat,
    in2: Q4Mat,
    in3: Q4Mat,
    in2_f16: u64,
    in3_f16: u64,
    out_proj: Q4Mat,

    aux0: u64,
    aux1: u64,
    aux2: u64,
    aux3: u64,

    state0: u64,
    state1: u64,
    state2: u64,
    state3: u64,

    router_f16: u64,
    sw_gate: Q4Mat,
    sw_up: Q4Mat,
    sw_down: Q4Mat,
    sh_gate: Q4Mat,
    sh_up: Q4Mat,
    sh_down: Q4Mat,

    ple_key: Q4Mat,
    ple_val: Q4Mat,
    ple_norm_key: u64,
    ple_norm_qry: u64,
    ple_norm_conv: u64,
    ple_conv_w: u64,
    ple_conv_state: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4ModelDesc {
    layers: u64,
    embed_q4: Q4Mat,
    final_hc_norm: u64,
    final_hc_down: Q4Mat,
    final_hc_up: Q4Mat,
    lm_head_q4: Q4Mat,
    rope_inv_freq: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4Scratch {
    hidden_hc: u64,
    hc_normed: u64,
    hc_down_part: u64,
    hc_w: u64,
    hc_inject: u64,
    x_in: u64,

    ple_emb: u64,
    ple_key_raw: u64,
    ple_val: u64,

    qkv: u64,
    z: u64,
    a_in: u64,
    b_in: u64,
    k_tmp: u64,
    v_tmp: u64,
    idx_qk: u64,
    idx_q_rope: u64,
    qsa_blocks: u64,
    qsa_scores: u64,
    q_rope: u64,
    head_out: u64,
    head_sq4: u64,
    attn_out: u64,

    router_logits: u64,
    shared_logit: u64,
    inter: u64,

    logits: u64,
    part_max_val: u64,
    part_max_idx: u64,
    out_token: u64,
}

#[derive(Clone)]
pub struct Qwen4CudaSnapshot {
    pub tokens: Vec<u32>,
    pub conv_rings: Vec<Vec<f32>>,
    pub dn_states: Vec<Vec<f32>>,
    pub k_layers: Vec<Vec<u16>>,
    pub v_layers: Vec<Vec<u16>>,
    pub idx_raw_layers: Vec<Vec<u16>>,
    pub idx_blk_layers: Vec<Vec<u16>>,
    pub ple_conv_state: Option<Vec<f32>>,
    pub ple_history: Option<Vec<u32>>,
}

struct LinearStateBufs {
    conv_ring: CudaBuffer,
    s_state: CudaBuffer,
}

struct FullStateBufs {
    k_cache: CudaBuffer,
    v_cache: CudaBuffer,
    idx_raw_k: CudaBuffer,
    idx_blk_k: CudaBuffer,
}

pub struct Qwen4CudaEngine {
    pub ctx: CudaContext,
    pub cfg: Qwen4Config,
    pub max_seq: usize,
    pub weight_bytes: usize,
    pub num_coop_blocks: u32,
    pub smem_bytes: u32,
    _module: CudaModule,
    fn_forward: CudaFunction,
    _weight_bufs: Vec<CudaBuffer>,
    _layers_desc_buf: CudaBuffer,
    linear_states: Vec<LinearStateBufs>,
    full_states: Vec<FullStateBufs>,
    ple_conv_buf: Option<CudaBuffer>,
    ple_reader: Option<PleNgramReader>,
    ple_emb_host: Vec<f32>,
    ple_emb_dev: CudaBuffer,
    model_desc: Qwen4ModelDesc,
    scratch: Qwen4Scratch,
    _scratch_bufs: Vec<CudaBuffer>,
    logits_buf: CudaBuffer,
    out_tok_buf: CudaBuffer,
}

fn qwen4_shader_header(cfg: &Qwen4Config) -> (String, u32) {
    let rotary_dim = ((cfg.head_dim as f64 * cfg.partial_rotary_factor).round() as usize)
        .min(cfg.head_dim)
        & !1usize;
    let rope_half = (rotary_dim / 2).max(1);
    let fa_gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
    let fa_kvdim = cfg.num_key_value_heads * cfg.head_dim;
    let dn_k_ratio = cfg.linear_num_value_heads / cfg.linear_num_key_heads;
    let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    let idx_topk = cfg.indexer_budget / cfg.indexer_compress_ratio;

    let pad_slots = |k: usize| (k / 32) * 33;
    let svec_cap = (pad_slots(cfg.hidden_size) + cfg.hidden_size)
        .max(pad_slots(cfg.attn_dim()))
        .max(8 * cfg.head_dim)
        .max(cfg.num_slots() * pad_slots(cfg.moe_intermediate_size))
        .max(512);
    let smem_bytes = ((64 + svec_cap) * 4) as u32;

    let header = format!(
        "#define Q4_H {}U\n\
         #define Q4_HC_DIM {}U\n\
         #define Q4_HC_LR {}U\n\
         #define Q4_HC_DOWN_OUT {}U\n\
         #define Q4_NUM_LAYERS {}U\n\
         #define Q4_VOCAB_SIZE {}U\n\
         #define Q4_RMS_EPS {:.9e}f\n\
         #define Q4_DN_NK {}U\n\
         #define Q4_DN_NV {}U\n\
         #define Q4_DN_K_RATIO {}U\n\
         #define Q4_DN_VDIM {}U\n\
         #define Q4_DN_QKV_DIM {}U\n\
         #define Q4_OUTPUT_GATE_SIGMOID {}\n\
         #define Q4_FA_NH {}U\n\
         #define Q4_FA_NKV {}U\n\
         #define Q4_FA_GQA {}U\n\
         #define Q4_FA_HD {}U\n\
         #define Q4_FA_Q_DIM {}U\n\
         #define Q4_FA_QRAW_DIM {}U\n\
         #define Q4_FA_KVDIM {}U\n\
         #define Q4_ROTARY_DIM {}U\n\
         #define Q4_ROPE_HALF {}U\n\
         #define Q4_IDX_NH {}U\n\
         #define Q4_IDX_HD {}U\n\
         #define Q4_IDX_QK_DIM {}U\n\
         #define Q4_IDX_BUDGET {}U\n\
         #define Q4_IDX_COMPRESS {}U\n\
         #define Q4_IDX_TOPK {}U\n\
         #define Q4_NUM_EXPERTS {}U\n\
         #define Q4_TOP_K {}U\n\
         #define Q4_NUM_SLOTS {}U\n\
         #define Q4_MOE_I {}U\n",
        cfg.hidden_size,
        cfg.hc_dim(),
        cfg.hc_lowrank,
        cfg.hc_down_out_rows(),
        cfg.num_layers,
        cfg.vocab_size,
        cfg.rms_norm_eps,
        cfg.linear_num_key_heads,
        cfg.linear_num_value_heads,
        dn_k_ratio,
        cfg.dn_v_dim(),
        cfg.dn_qkv_dim(),
        if cfg.output_gate_sigmoid { 1 } else { 0 },
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        fa_gqa,
        cfg.head_dim,
        cfg.fa_q_dim(),
        cfg.fa_qraw_dim(),
        fa_kvdim,
        rotary_dim,
        rope_half,
        cfg.indexer_n_heads,
        cfg.indexer_head_dim,
        idx_qk_dim,
        cfg.indexer_budget,
        cfg.indexer_compress_ratio,
        idx_topk,
        cfg.num_experts,
        cfg.top_k,
        cfg.num_slots(),
        cfg.moe_intermediate_size,
    );
    (header, smem_bytes)
}

fn build_rope_inv_freq(cfg: &Qwen4Config) -> Vec<f32> {
    let rotary_dim = ((cfg.head_dim as f64 * cfg.partial_rotary_factor).round() as usize)
        .min(cfg.head_dim)
        & !1usize;
    let rope_half = (rotary_dim / 2).max(1);
    (0..rope_half)
        .map(|i| (1.0f64 / cfg.rope_theta.powf((2 * i) as f64 / rotary_dim as f64)) as f32)
        .collect()
}

impl Qwen4CudaEngine {
    pub fn load(model_path: &Path, max_seq: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let family = detect_model_family(model_path)?;
        let cfg = match family {
            ModelFamily::Qwen4Moe(c) => c,
            other => return Err(format!("Qwen4CudaEngine expects Qwen4Moe, got `{:?}`", other)),
        };
        let ctx = CudaContext::new(0)?;
        let max_seq = max_seq.max(256);

        let (header, smem_bytes) = qwen4_shader_header(&cfg);
        let full_src = format!("{header}\n{QWEN4_CU_SRC}");
        let module = ctx.compile_cu("qwen4.cu", &full_src, &[])?;
        let fn_forward = module.function("qwen4_forward_persistent")?;

        let max_blk_per_sm = fn_forward.max_active_blocks_per_sm(256, smem_bytes as usize)?;
        // Round down to a multiple of 4 so 4-stream HC partitioning has balanced stream blocks
        let raw_blocks = (ctx.summary.sm_count as u32 * max_blk_per_sm).min(216).max(4);
        let num_coop_blocks = (raw_blocks / 4) * 4;

        let st = SafeTensorsReader::open(model_path)?;
        let model_prefix = if st.tensors.keys().any(|k| k.starts_with("language_model.model.")) {
            "language_model.model."
        } else if st.tensors.keys().any(|k| k.starts_with("model.language_model.")) {
            "model.language_model."
        } else {
            "model."
        };
        let lm_head_prefix = if st.has("language_model.lm_head.weight") {
            "language_model.lm_head"
        } else if st.has("lm_head.weight") {
            "lm_head"
        } else {
            "model.embed_tokens"
        };
        let fold_one = st.tensors.keys().any(|k| k.starts_with("model.language_model."));

        let ple_reader = if let Some(&ple_l) = cfg.ple_layer_indices.first() {
            Some(PleNgramReader::open(model_path, &cfg, ple_l, model_prefix, &st)?)
        } else {
            None
        };

        let mut weight_bufs: Vec<CudaBuffer> = Vec::new();
        let mut weight_bytes = 0usize;

        let push_f32 = |ctx: &CudaContext, bufs: &mut Vec<CudaBuffer>, total: &mut usize, data: &[f32]| -> Result<u64, String> {
            let b = ctx.alloc_from_slice(data)?;
            let ptr = b.ptr;
            *total += b.len_bytes;
            bufs.push(b);
            Ok(ptr)
        };
        let push_u16 = |ctx: &CudaContext, bufs: &mut Vec<CudaBuffer>, total: &mut usize, data: &[u16]| -> Result<u64, String> {
            let b = ctx.alloc_from_slice(data)?;
            let ptr = b.ptr;
            *total += b.len_bytes;
            bufs.push(b);
            Ok(ptr)
        };
        let push_q4 = |ctx: &CudaContext, bufs: &mut Vec<CudaBuffer>, total: &mut usize, w: &[u32], sb: &[u32]| -> Result<Q4Mat, String> {
            let bw = ctx.alloc_from_slice(w)?;
            let bs = ctx.alloc_from_slice(sb)?;
            let mat = Q4Mat { w_u4: bw.ptr, sb_bf16: bs.ptr };
            *total += bw.len_bytes + bs.len_bytes;
            bufs.push(bw);
            bufs.push(bs);
            Ok(mat)
        };

        let load_q4 = |prefix: &str, k: usize, bufs: &mut Vec<CudaBuffer>, total: &mut usize| -> Result<Q4Mat, String> {
            let (w, sb) = st.read_q4_bf16(prefix, k)?;
            push_q4(&ctx, bufs, total, &w, &sb)
        };

        let h_dim = cfg.hidden_size;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_lowrank;

        let rope_inv = build_rope_inv_freq(&cfg);
        let rope_inv_ptr = push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &rope_inv)?;

        let embed_q4 = load_q4(&format!("{model_prefix}embed_tokens"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
        let lm_head_q4 = load_q4(lm_head_prefix, h_dim, &mut weight_bufs, &mut weight_bytes)?;

        let fhc_pfx = format!("{model_prefix}hyper_connection_mixer");
        let fhc_norm_v = st.read_f32(&format!("{fhc_pfx}.hc_norm.weight"), fold_one)?;
        let final_hc_norm = push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &fhc_norm_v)?;
        let final_hc_down = load_q4(&format!("{fhc_pfx}.input_mix_weight_down"), hc_dim, &mut weight_bufs, &mut weight_bytes)?;
        let final_hc_up = load_q4(&format!("{fhc_pfx}.input_mix_weight_up"), hc_lr, &mut weight_bufs, &mut weight_bytes)?;

        let mut layer_descs = Vec::with_capacity(cfg.num_layers);
        let mut linear_states = Vec::new();
        let mut full_states = Vec::new();
        let mut ple_conv_buf: Option<CudaBuffer> = None;

        let fa_kvdim = cfg.num_key_value_heads * cfg.head_dim;

        for l in 0..cfg.num_layers {
            let lp = format!("{model_prefix}layers.{l}");
            let is_lin = cfg.layer_is_linear[l];
            let has_ple = cfg.ple_layer_indices.contains(&l);

            let ahc_n = st.read_f32(&format!("{lp}.attn_hyper_connection.hc_norm.weight"), fold_one)?;
            let attn_hc_norm = push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &ahc_n)?;
            let attn_hc_down = load_q4(&format!("{lp}.attn_hyper_connection.input_mix_weight_down"), hc_dim, &mut weight_bufs, &mut weight_bytes)?;
            let attn_hc_up = load_q4(&format!("{lp}.attn_hyper_connection.input_mix_weight_up"), hc_lr, &mut weight_bufs, &mut weight_bytes)?;

            let mhc_n = st.read_f32(&format!("{lp}.mlp_hyper_connection.hc_norm.weight"), fold_one)?;
            let mlp_hc_norm = push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &mhc_n)?;
            let mlp_hc_down = load_q4(&format!("{lp}.mlp_hyper_connection.input_mix_weight_down"), hc_dim, &mut weight_bufs, &mut weight_bytes)?;
            let mlp_hc_up = load_q4(&format!("{lp}.mlp_hyper_connection.input_mix_weight_up"), hc_lr, &mut weight_bufs, &mut weight_bytes)?;

            let (in0, in1, in2, in3, in2_f16, in3_f16, out_proj, aux0, aux1, aux2, aux3, state0, state1, state2, state3) =
                if is_lin {
                    let ap = format!("{lp}.linear_attn");
                    let qkv = load_q4(&format!("{ap}.in_proj_qkv"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
                    let z = load_q4(&format!("{ap}.in_proj_z"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
                    let a_f16 = st.read_f16_bits(&format!("{ap}.in_proj_a"), h_dim)?;
                    let b_f16 = st.read_f16_bits(&format!("{ap}.in_proj_b"), h_dim)?;
                    let a_ptr = push_u16(&ctx, &mut weight_bufs, &mut weight_bytes, &a_f16)?;
                    let b_ptr = push_u16(&ctx, &mut weight_bufs, &mut weight_bytes, &b_f16)?;
                    let cw = st.read_f32(&format!("{ap}.conv1d.weight"), false)?;
                    let al = st.read_f32(&format!("{ap}.A_log"), false)?;
                    let dt = st.read_f32(&format!("{ap}.dt_bias"), false)?;
                    let nw = st.read_f32(&format!("{ap}.norm.weight"), false)?;
                    let op = load_q4(&format!("{ap}.out_proj"), cfg.dn_v_dim(), &mut weight_bufs, &mut weight_bytes)?;

                    let conv_ring = ctx.alloc_zeros(cfg.dn_qkv_dim() * 4 * 4)?;
                    let s_state = ctx.alloc_zeros(cfg.linear_num_value_heads * 128 * 128 * 4)?;
                    let s0 = conv_ring.ptr;
                    let s1 = s_state.ptr;
                    linear_states.push(LinearStateBufs { conv_ring, s_state });

                    (
                        qkv,
                        z,
                        Q4Mat::default(),
                        Q4Mat::default(),
                        a_ptr,
                        b_ptr,
                        op,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &cw)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &al)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &dt)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &nw)?,
                        s0,
                        s1,
                        0,
                        0,
                    )
                } else {
                    let ap = format!("{lp}.self_attn");
                    let qp = load_q4(&format!("{ap}.q_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
                    let kp = load_q4(&format!("{ap}.k_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
                    let vp = load_q4(&format!("{ap}.v_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
                    let iqk = load_q4(&format!("{ap}.indexer.index_qk_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
                    let op = load_q4(&format!("{ap}.o_proj"), cfg.fa_q_dim(), &mut weight_bufs, &mut weight_bytes)?;
                    let qn = st.read_f32(&format!("{ap}.q_norm.weight"), fold_one)?;
                    let kn = st.read_f32(&format!("{ap}.k_norm.weight"), fold_one)?;
                    let iqn = st.read_f32(&format!("{ap}.indexer.q_layernorm.weight"), fold_one)?;
                    let ikn = st.read_f32(&format!("{ap}.indexer.k_layernorm.weight"), fold_one)?;

                    let k_cache = ctx.alloc_zeros(max_seq * fa_kvdim * 2)?;
                    let v_cache = ctx.alloc_zeros(max_seq * fa_kvdim * 2)?;
                    let idx_raw_k = ctx.alloc_zeros(max_seq * cfg.indexer_head_dim * 2)?;
                    let idx_blk_k = ctx.alloc_zeros((max_seq / cfg.indexer_compress_ratio + 4) * cfg.indexer_head_dim * 2)?;
                    let (s0, s1, s2, s3) = (k_cache.ptr, v_cache.ptr, idx_raw_k.ptr, idx_blk_k.ptr);
                    full_states.push(FullStateBufs { k_cache, v_cache, idx_raw_k, idx_blk_k });

                    (
                        qp,
                        kp,
                        vp,
                        iqk,
                        0,
                        0,
                        op,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &qn)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &kn)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &iqn)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &ikn)?,
                        s0,
                        s1,
                        s2,
                        s3,
                    )
                };

            // Router FP16: [NUM_EXPERTS + 1, H] (gate + shared_expert_gate)
            let mut router_f16 = st.read_f16_bits(&format!("{lp}.mlp.gate"), h_dim)?;
            let sh_gate_row = st.read_f16_bits(&format!("{lp}.mlp.shared_expert_gate"), h_dim)?;
            router_f16.extend_from_slice(&sh_gate_row);
            let router_ptr = push_u16(&ctx, &mut weight_bufs, &mut weight_bytes, &router_f16)?;

            let sw_gate = load_q4(&format!("{lp}.mlp.switch_mlp.gate_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
            let sw_up = load_q4(&format!("{lp}.mlp.switch_mlp.up_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
            let sw_down = load_q4(&format!("{lp}.mlp.switch_mlp.down_proj"), cfg.moe_intermediate_size, &mut weight_bufs, &mut weight_bytes)?;
            let sh_gate = load_q4(&format!("{lp}.mlp.shared_expert.gate_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
            let sh_up = load_q4(&format!("{lp}.mlp.shared_expert.up_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
            let sh_down = load_q4(&format!("{lp}.mlp.shared_expert.down_proj"), cfg.shared_expert_intermediate_size, &mut weight_bufs, &mut weight_bytes)?;

            let (ple_key, ple_val, ple_norm_key, ple_norm_qry, ple_norm_conv, ple_conv_w, ple_conv_state) =
                if has_ple {
                    let pp = format!("{lp}.ple");
                    let pk = load_q4(&format!("{pp}.key_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
                    let pv = load_q4(&format!("{pp}.value_proj"), h_dim, &mut weight_bufs, &mut weight_bytes)?;
                    let nk = st.read_f32(&format!("{pp}.norm_key.weight"), fold_one)?;
                    let nq = st.read_f32(&format!("{pp}.norm_query.weight"), fold_one)?;
                    let nc = st.read_f32(&format!("{pp}.norm_conv.weight"), fold_one)?;
                    let cw = st.read_f32(&format!("{pp}.conv1d.weight"), false)?;
                    let pcb = ctx.alloc_zeros(hc_dim * 9 * 4)?;
                    let p_ptr = pcb.ptr;
                    ple_conv_buf = Some(pcb);
                    (
                        pk,
                        pv,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &nk)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &nq)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &nc)?,
                        push_f32(&ctx, &mut weight_bufs, &mut weight_bytes, &cw)?,
                        p_ptr,
                    )
                } else {
                    (Q4Mat::default(), Q4Mat::default(), 0, 0, 0, 0, 0)
                };

            layer_descs.push(Qwen4LayerDesc {
                is_linear: if is_lin { 1 } else { 0 },
                has_ple: if has_ple { 1 } else { 0 },
                _pad0: 0,
                _pad1: 0,
                attn_hc_norm,
                attn_hc_down,
                attn_hc_up,
                mlp_hc_norm,
                mlp_hc_down,
                mlp_hc_up,
                in0,
                in1,
                in2,
                in3,
                in2_f16,
                in3_f16,
                out_proj,
                aux0,
                aux1,
                aux2,
                aux3,
                state0,
                state1,
                state2,
                state3,
                router_f16: router_ptr,
                sw_gate,
                sw_up,
                sw_down,
                sh_gate,
                sh_up,
                sh_down,
                ple_key,
                ple_val,
                ple_norm_key,
                ple_norm_qry,
                ple_norm_conv,
                ple_conv_w,
                ple_conv_state,
            });
            if (l + 1) % 10 == 0 || l + 1 == cfg.num_layers {
                eprintln!(
                    "[sinter-cuda] Qwen4 loaded layer {}/{} ({:.2} GB VRAM)",
                    l + 1,
                    cfg.num_layers,
                    weight_bytes as f64 / 1e9
                );
            }
        }

        let layers_desc_buf = ctx.alloc_from_slice(&layer_descs)?;
        let model_desc = Qwen4ModelDesc {
            layers: layers_desc_buf.ptr,
            embed_q4,
            final_hc_norm,
            final_hc_down,
            final_hc_up,
            lm_head_q4,
            rope_inv_freq: rope_inv_ptr,
        };

        let mut scratch_bufs = Vec::new();
        let mut alloc_sc = |bytes: usize| -> Result<u64, String> {
            let b = ctx.alloc_zeros(bytes)?;
            let p = b.ptr;
            scratch_bufs.push(b);
            Ok(p)
        };
        let ple_emb_dev = ctx.alloc_zeros(h_dim * 4)?;
        let logits_buf = ctx.alloc_zeros(cfg.vocab_size * 4)?;
        let out_tok_buf = ctx.alloc_zeros(4)?;

        let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let idx_topk = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let scratch = Qwen4Scratch {
            hidden_hc: alloc_sc(hc_dim * 4)?,
            hc_normed: alloc_sc(hc_dim * 4)?,
            hc_down_part: alloc_sc(4 * cfg.hc_down_out_rows() * 4)?,
            hc_w: alloc_sc(hc_lr * 4)?,
            hc_inject: alloc_sc(4 * 4)?,
            x_in: alloc_sc(h_dim * 4)?,
            ple_emb: ple_emb_dev.ptr,
            ple_key_raw: alloc_sc(hc_dim * 4)?,
            ple_val: alloc_sc(h_dim * 4)?,
            qkv: alloc_sc(cfg.dn_qkv_dim().max(cfg.fa_qraw_dim()) * 4)?,
            z: alloc_sc(cfg.dn_v_dim() * 4)?,
            a_in: alloc_sc(cfg.linear_num_value_heads * 4)?,
            b_in: alloc_sc(cfg.linear_num_value_heads * 4)?,
            k_tmp: alloc_sc(fa_kvdim * 4)?,
            v_tmp: alloc_sc(fa_kvdim * 4)?,
            idx_qk: alloc_sc(idx_qk_dim * 4)?,
            idx_q_rope: alloc_sc(cfg.indexer_n_heads * cfg.indexer_head_dim * 4)?,
            qsa_blocks: alloc_sc((idx_topk + 4) * 4)?,
            qsa_scores: alloc_sc((max_seq / cfg.indexer_compress_ratio + 4) * 4)?,
            q_rope: alloc_sc(cfg.fa_q_dim() * 4)?,
            head_out: alloc_sc(cfg.attn_dim() * 4)?,
            head_sq4: alloc_sc(cfg.linear_num_value_heads * 2 * 4)?,
            attn_out: alloc_sc(cfg.attn_dim() * 4)?,
            router_logits: alloc_sc(cfg.num_experts * 4)?,
            shared_logit: alloc_sc(4)?,
            inter: alloc_sc(cfg.num_slots() * cfg.moe_intermediate_size * 4)?,
            logits: logits_buf.ptr,
            part_max_val: alloc_sc(num_coop_blocks as usize * 4)?,
            part_max_idx: alloc_sc(num_coop_blocks as usize * 4)?,
            out_token: out_tok_buf.ptr,
        };

        eprintln!(
            "[sinter-cuda] Loaded Qwen4 {} ({}L = {} DN + {} FA, H={}, E={} top-{}+1, V={}) | {:.2} GB VRAM in {:.2}s | {} coop blocks ({} KB smem)",
            cfg.model_type,
            cfg.num_layers,
            cfg.num_linear_layers,
            cfg.num_full_layers,
            cfg.hidden_size,
            cfg.num_experts,
            cfg.top_k,
            cfg.vocab_size,
            weight_bytes as f64 / 1e9,
            t0.elapsed().as_secs_f64(),
            num_coop_blocks,
            smem_bytes / 1024
        );

        Ok(Self {
            ctx,
            cfg,
            max_seq,
            weight_bytes,
            num_coop_blocks,
            smem_bytes,
            _module: module,
            fn_forward,
            _weight_bufs: weight_bufs,
            _layers_desc_buf: layers_desc_buf,
            linear_states,
            full_states,
            ple_conv_buf,
            ple_reader,
            ple_emb_host: vec![0.0f32; h_dim],
            ple_emb_dev,
            model_desc,
            scratch,
            _scratch_bufs: scratch_bufs,
            logits_buf,
            out_tok_buf,
        })
    }

    pub fn reset_state(&mut self) -> Result<(), String> {
        self.ctx.make_current()?;
        for ls in &self.linear_states {
            let z_conv = vec![0u8; ls.conv_ring.len_bytes];
            ls.conv_ring.copy_from_slice(&z_conv)?;
            let z_s = vec![0u8; ls.s_state.len_bytes];
            ls.s_state.copy_from_slice(&z_s)?;
        }
        if let Some(ref pcb) = self.ple_conv_buf {
            let z = vec![0u8; pcb.len_bytes];
            pcb.copy_from_slice(&z)?;
        }
        if let Some(ref mut pr) = self.ple_reader {
            pr.reset();
        }
        Ok(())
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<u32, String> {
        if pos >= self.max_seq {
            return Err(format!("pos {pos} exceeds max_seq {}", self.max_seq));
        }
        self.ctx.make_current()?;
        if let Some(ref mut pr) = self.ple_reader {
            pr.step_lookup(token_id, &mut self.ple_emb_host);
            self.ple_emb_dev.copy_from_slice(&self.ple_emb_host)?;
        }
        let mut model = self.model_desc;
        let mut sc = self.scratch;
        let mut tok = token_id;
        let mut p = pos as u32;
        let mut comp = if compute_logits { 1u32 } else { 0u32 };
        let mut params = [
            &mut model as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut tok as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut comp as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_forward.launch_cooperative(
                &self.ctx,
                (self.num_coop_blocks, 1, 1),
                (256, 1, 1),
                self.smem_bytes,
                &mut params,
            )?;
        }
        self.ctx.synchronize()?;
        if compute_logits {
            let out: Vec<u32> = self.out_tok_buf.copy_to_vec(1)?;
            Ok(out[0])
        } else {
            Ok(0)
        }
    }

    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
    ) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("forward_tokens called with empty slice".to_string());
        }
        if start_pos == 0 {
            self.reset_state()?;
        }
        let mut last = 0u32;
        for (i, &tok) in tokens.iter().enumerate() {
            let need_logits = compute_logits && (i + 1 == tokens.len());
            last = self.forward_token(tok, start_pos + i, need_logits)?;
        }
        Ok(last)
    }

    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
        self.logits_buf.copy_to_vec(self.cfg.vocab_size)
    }

    pub fn snapshot_state(&self, tokens: &[u32]) -> Result<Qwen4CudaSnapshot, String> {
        let fa_kvdim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let kv_elems = tokens.len() * fa_kvdim;
        let raw_elems = tokens.len() * self.cfg.indexer_head_dim;
        let blk_elems = (tokens.len() / self.cfg.indexer_compress_ratio) * self.cfg.indexer_head_dim;

        let mut conv_rings = Vec::with_capacity(self.linear_states.len());
        let mut dn_states = Vec::with_capacity(self.linear_states.len());
        for ls in &self.linear_states {
            conv_rings.push(ls.conv_ring.copy_to_vec::<f32>(ls.conv_ring.len_bytes / 4)?);
            dn_states.push(ls.s_state.copy_to_vec::<f32>(ls.s_state.len_bytes / 4)?);
        }
        let mut k_layers = Vec::with_capacity(self.full_states.len());
        let mut v_layers = Vec::with_capacity(self.full_states.len());
        let mut idx_raw_layers = Vec::with_capacity(self.full_states.len());
        let mut idx_blk_layers = Vec::with_capacity(self.full_states.len());
        for fs in &self.full_states {
            k_layers.push(fs.k_cache.copy_to_vec::<u16>(kv_elems)?);
            v_layers.push(fs.v_cache.copy_to_vec::<u16>(kv_elems)?);
            idx_raw_layers.push(fs.idx_raw_k.copy_to_vec::<u16>(raw_elems)?);
            idx_blk_layers.push(fs.idx_blk_k.copy_to_vec::<u16>(blk_elems)?);
        }
        let ple_conv_state = match self.ple_conv_buf {
            Some(ref b) => Some(b.copy_to_vec::<f32>(b.len_bytes / 4)?),
            None => None,
        };
        let ple_history = self.ple_reader.as_ref().map(|r| r.history.clone());

        Ok(Qwen4CudaSnapshot {
            tokens: tokens.to_vec(),
            conv_rings,
            dn_states,
            k_layers,
            v_layers,
            idx_raw_layers,
            idx_blk_layers,
            ple_conv_state,
            ple_history,
        })
    }

    /// Exact full-state restore (for hybrid DeltaNet+QSA, snapshot must match exact prefix boundary).
    pub fn restore_state(&mut self, snap: &Qwen4CudaSnapshot) -> Result<(), String> {
        self.ctx.make_current()?;
        for (ls, (cr, ds)) in self.linear_states.iter().zip(snap.conv_rings.iter().zip(snap.dn_states.iter())) {
            ls.conv_ring.copy_from_slice(cr)?;
            ls.s_state.copy_from_slice(ds)?;
        }
        for (i, fs) in self.full_states.iter().enumerate() {
            if !snap.k_layers[i].is_empty() {
                fs.k_cache.copy_from_slice(&snap.k_layers[i])?;
                fs.v_cache.copy_from_slice(&snap.v_layers[i])?;
            }
            if !snap.idx_raw_layers[i].is_empty() {
                fs.idx_raw_k.copy_from_slice(&snap.idx_raw_layers[i])?;
            }
            if !snap.idx_blk_layers[i].is_empty() {
                fs.idx_blk_k.copy_from_slice(&snap.idx_blk_layers[i])?;
            }
        }
        if let (Some(b), Some(data)) = (&self.ple_conv_buf, &snap.ple_conv_state) {
            b.copy_from_slice(data)?;
        }
        if let (Some(pr), Some(hist)) = (&mut self.ple_reader, &snap.ple_history) {
            pr.history.clone_from(hist);
        }
        Ok(())
    }
}

// ============================================================================
// Synthetic Tiny Qwen4 Exact CPU FP32 Parity Verification (Zero Model Download!)
// Tests ALL Qwen4 ops: Embed -> HCx4 -> PLE + Dilated Conv1d -> DeltaNet ->
// Full GQA + Sigmoid Gate + RoPE -> 32E Top-4 + 1 Shared MoE -> Final HC -> LM Head!
// ============================================================================
pub fn verify_qwen4_cuda_parity() -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    let cfg = Qwen4Config {
        model_type: "qwen4_moe_synthetic".to_string(),
        vocab_size: 128,
        hidden_size: 256,
        num_layers: 2,
        layer_is_linear: vec![true, false],
        num_linear_layers: 1,
        num_full_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 256,
        rope_theta: 10_000.0,
        partial_rotary_factor: 0.25,
        rms_norm_eps: 1e-6,
        eos_token_ids: vec![0],
        ple_eos_token_id: 0,
        num_experts: 32,
        top_k: 4,
        moe_intermediate_size: 128,
        shared_expert_intermediate_size: 128,
        linear_num_key_heads: 2,
        linear_num_value_heads: 4,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_conv_kernel_dim: 4,
        output_gate_sigmoid: true,
        hc_count: 4,
        hc_lowrank: 64,
        indexer_n_heads: 4,
        indexer_kv_heads: 1,
        indexer_head_dim: 128,
        indexer_budget: 2048,
        indexer_compress_ratio: 4,
        ngram_size: 3,
        heads_per_ngram: 4,
        ngram_vocab_size_base: 100,
        ple_embed_dim: 256,
        ple_layer_indices: vec![0],
        ple_conv_kernel_size: 4,
        ple_seed: 1234,
        quant_bits: 4,
        quant_group_size: 64,
        non_expert_bits: 4,
        expert_gu_bits: 4,
        expert_down_bits: 4,
        kv_int8: false,
        kv_q4: false,
    };

    let (header, smem_bytes) = qwen4_shader_header(&cfg);
    let full_src = format!("{header}\n{QWEN4_CU_SRC}");
    let module = ctx.compile_cu("qwen4_parity.cu", &full_src, &[])?;
    let fn_forward = module.function("qwen4_forward_persistent")?;
    let max_blk_per_sm = fn_forward.max_active_blocks_per_sm(256, smem_bytes as usize)?;
    let num_coop_blocks = (((ctx.summary.sm_count as u32 * max_blk_per_sm).min(64).max(4)) / 4) * 4;

    // Deterministic PRNG + builder helper for tiny Qwen4 weights
    struct SynthBuilder<'a> {
        ctx: &'a CudaContext,
        seed: u64,
        bufs: Vec<CudaBuffer>,
    }
    impl<'a> SynthBuilder<'a> {
        fn next_f(&mut self) -> f32 {
            self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((self.seed >> 33) as i32 as f32) / (i32::MAX as f32)) * 0.25
        }
        fn make_vec(&mut self, n: usize, bias: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f() + bias).collect()
        }
        fn push_f32(&mut self, v: &[f32]) -> Result<u64, String> {
            let b = self.ctx.alloc_from_slice(v)?;
            let p = b.ptr;
            self.bufs.push(b);
            Ok(p)
        }
        fn push_f16(&mut self, v: &[f32]) -> Result<(Vec<f32>, u64), String> {
            let h16: Vec<u16> = v.iter().map(|&x| f32_to_f16(x)).collect();
            let rt: Vec<f32> = h16.iter().map(|&u| f16_to_f32(u)).collect();
            let b = self.ctx.alloc_from_slice(&h16)?;
            let p = b.ptr;
            self.bufs.push(b);
            Ok((rt, p))
        }
        fn make_q4(&mut self, rows: usize, cols: usize) -> Result<(Vec<f32>, Q4Mat), String> {
            let raw: Vec<f32> = (0..rows * cols).map(|_| self.next_f()).collect();
            let (w_u32, sb) = quantize_f32_to_q4_bf16(rows, cols, &raw);
            let mut dq = vec![0.0f32; rows * cols];
            let groups = cols / 64;
            let words_per_row = cols / 8;
            for r in 0..rows {
                for g in 0..groups {
                    let sbv = sb[r * groups + g];
                    let s = bf16_to_f32((sbv & 0xffff) as u16);
                    let b = bf16_to_f32((sbv >> 16) as u16);
                    for wi in 0..8 {
                        let w = w_u32[r * words_per_row + g * 8 + wi];
                        for nib in 0..8 {
                            let q = ((w >> (nib * 4)) & 0xf) as f32;
                            dq[r * cols + g * 64 + wi * 8 + nib] = q * s + b;
                        }
                    }
                }
            }
            let bw = self.ctx.alloc_from_slice(&w_u32)?;
            let bs = self.ctx.alloc_from_slice(&sb)?;
            let mat = Q4Mat { w_u4: bw.ptr, sb_bf16: bs.ptr };
            self.bufs.push(bw);
            self.bufs.push(bs);
            Ok((dq, mat))
        }
    }
    let mut sb = SynthBuilder { ctx: &ctx, seed: 0x51a7_4040_cafe_babe, bufs: Vec::new() };

    let h = cfg.hidden_size;
    let hc = cfg.hc_dim();
    let lr = cfg.hc_lowrank;
    let hd_out = cfg.hc_down_out_rows();
    let max_seq = 64usize;

    let (embed_dq, embed_q4) = sb.make_q4(cfg.vocab_size, h)?;
    let (lm_dq, lm_q4) = sb.make_q4(cfg.vocab_size, h)?;
    let fhc_norm_v = sb.make_vec(hc, 1.0);
    let fhc_norm_p = sb.push_f32(&fhc_norm_v)?;
    let (fhc_down_dq, fhc_down_q4) = sb.make_q4(lr, hc)?;
    let (fhc_up_dq, fhc_up_q4) = sb.make_q4(hc, lr)?;
    let rope_inv = build_rope_inv_freq(&cfg);
    let rope_inv_p = sb.push_f32(&rope_inv)?;

    struct CpuLayer {
        is_linear: bool,
        has_ple: bool,
        attn_hc_norm: Vec<f32>,
        attn_hc_down: Vec<f32>,
        attn_hc_up: Vec<f32>,
        mlp_hc_norm: Vec<f32>,
        mlp_hc_down: Vec<f32>,
        mlp_hc_up: Vec<f32>,
        in0: Vec<f32>,
        in1: Vec<f32>,
        in2: Vec<f32>,
        in3: Vec<f32>,
        out_proj: Vec<f32>,
        aux0: Vec<f32>,
        aux1: Vec<f32>,
        aux2: Vec<f32>,
        aux3: Vec<f32>,
        router: Vec<f32>,
        sw_gate: Vec<f32>,
        sw_up: Vec<f32>,
        sw_down: Vec<f32>,
        sh_gate: Vec<f32>,
        sh_up: Vec<f32>,
        sh_down: Vec<f32>,
        ple_key: Vec<f32>,
        ple_val: Vec<f32>,
        ple_norm_key: Vec<f32>,
        ple_norm_qry: Vec<f32>,
        ple_norm_conv: Vec<f32>,
        ple_conv_w: Vec<f32>,
    }

    let mut cpu_layers = Vec::new();
    let mut layer_descs = Vec::new();
    let mut state_bufs: Vec<CudaBuffer> = Vec::new();
    let fa_kvdim = cfg.num_key_value_heads * cfg.head_dim;

    for l in 0..2 {
        let is_lin = cfg.layer_is_linear[l];
        let has_ple = l == 0;

        let ahc_n = sb.make_vec(hc, 1.0);
        let (ahc_d, ahc_dq4) = sb.make_q4(hd_out, hc)?;
        let (ahc_u, ahc_uq4) = sb.make_q4(hc, lr)?;
        let mhc_n = sb.make_vec(hc, 1.0);
        let (mhc_d, mhc_dq4) = sb.make_q4(hd_out, hc)?;
        let (mhc_u, mhc_uq4) = sb.make_q4(hc, lr)?;

        let (in0_c, in0_q, in1_c, in1_q, in2_c, in2_q, in3_c, in3_q, in2_f16, in3_f16, out_c, out_q, a0, a1, a2, a3, s0, s1, s2, s3) =
            if is_lin {
                let (i0, i0q) = sb.make_q4(cfg.dn_qkv_dim(), h)?;
                let (i1, i1q) = sb.make_q4(cfg.dn_v_dim(), h)?;
                let i2_raw = sb.make_vec(cfg.linear_num_value_heads * h, 0.0);
                let (i2, i2p) = sb.push_f16(&i2_raw)?;
                let i3_raw = sb.make_vec(cfg.linear_num_value_heads * h, 0.0);
                let (i3, i3p) = sb.push_f16(&i3_raw)?;
                let (op, opq) = sb.make_q4(h, cfg.dn_v_dim())?;
                let cw = sb.make_vec(cfg.dn_qkv_dim() * 4, 0.1);
                let al = sb.make_vec(cfg.linear_num_value_heads, -1.0);
                let dt = sb.make_vec(cfg.linear_num_value_heads, 0.0);
                let nw = sb.make_vec(128, 1.0);
                let cr = ctx.alloc_zeros(cfg.dn_qkv_dim() * 4 * 4)?;
                let ss = ctx.alloc_zeros(cfg.linear_num_value_heads * 128 * 128 * 4)?;
                let (p0, p1) = (cr.ptr, ss.ptr);
                state_bufs.push(cr);
                state_bufs.push(ss);
                (i0, i0q, i1, i1q, i2, Q4Mat::default(), i3, Q4Mat::default(), i2p, i3p, op, opq, cw, al, dt, nw, p0, p1, 0, 0)
            } else {
                let (i0, i0q) = sb.make_q4(cfg.fa_qraw_dim(), h)?;
                let (i1, i1q) = sb.make_q4(fa_kvdim, h)?;
                let (i2, i2q) = sb.make_q4(fa_kvdim, h)?;
                let (i3, i3q) = sb.make_q4((cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim, h)?;
                let (op, opq) = sb.make_q4(h, cfg.fa_q_dim())?;
                let qn = sb.make_vec(cfg.head_dim, 1.0);
                let kn = sb.make_vec(cfg.head_dim, 1.0);
                let iqn = sb.make_vec(cfg.indexer_head_dim, 1.0);
                let ikn = sb.make_vec(cfg.indexer_head_dim, 1.0);
                let kc = ctx.alloc_zeros(max_seq * fa_kvdim * 2)?;
                let vc = ctx.alloc_zeros(max_seq * fa_kvdim * 2)?;
                let irk = ctx.alloc_zeros(max_seq * cfg.indexer_head_dim * 2)?;
                let ibk = ctx.alloc_zeros((max_seq / 4 + 4) * cfg.indexer_head_dim * 2)?;
                let (p0, p1, p2, p3) = (kc.ptr, vc.ptr, irk.ptr, ibk.ptr);
                state_bufs.push(kc);
                state_bufs.push(vc);
                state_bufs.push(irk);
                state_bufs.push(ibk);
                (i0, i0q, i1, i1q, i2, i2q, i3, i3q, 0, 0, op, opq, qn, kn, iqn, ikn, p0, p1, p2, p3)
            };

        let r_raw = sb.make_vec((cfg.num_experts + 1) * h, 0.0);
        let (router_c, router_p) = sb.push_f16(&r_raw)?;
        let (swg_c, swg_q) = sb.make_q4(cfg.num_experts * cfg.moe_intermediate_size, h)?;
        let (swu_c, swu_q) = sb.make_q4(cfg.num_experts * cfg.moe_intermediate_size, h)?;
        let (swd_c, swd_q) = sb.make_q4(cfg.num_experts * h, cfg.moe_intermediate_size)?;
        let (shg_c, shg_q) = sb.make_q4(cfg.moe_intermediate_size, h)?;
        let (shu_c, shu_q) = sb.make_q4(cfg.moe_intermediate_size, h)?;
        let (shd_c, shd_q) = sb.make_q4(h, cfg.moe_intermediate_size)?;

        let (pk_c, pk_q, pv_c, pv_q, pnk, pnq, pnc, pcw, pcs_p) = if has_ple {
            let (pk, pkq) = sb.make_q4(hc, h)?;
            let (pv, pvq) = sb.make_q4(h, h)?;
            let nk = sb.make_vec(hc, 1.0);
            let nq = sb.make_vec(hc, 1.0);
            let nc = sb.make_vec(hc, 1.0);
            let cw = sb.make_vec(hc * 4, 0.1);
            let cs = ctx.alloc_zeros(hc * 9 * 4)?;
            let csp = cs.ptr;
            state_bufs.push(cs);
            (pk, pkq, pv, pvq, nk, nq, nc, cw, csp)
        } else {
            (vec![], Q4Mat::default(), vec![], Q4Mat::default(), vec![], vec![], vec![], vec![], 0)
        };

        layer_descs.push(Qwen4LayerDesc {
            is_linear: if is_lin { 1 } else { 0 },
            has_ple: if has_ple { 1 } else { 0 },
            _pad0: 0,
            _pad1: 0,
            attn_hc_norm: sb.push_f32(&ahc_n)?,
            attn_hc_down: ahc_dq4,
            attn_hc_up: ahc_uq4,
            mlp_hc_norm: sb.push_f32(&mhc_n)?,
            mlp_hc_down: mhc_dq4,
            mlp_hc_up: mhc_uq4,
            in0: in0_q,
            in1: in1_q,
            in2: in2_q,
            in3: in3_q,
            in2_f16,
            in3_f16,
            out_proj: out_q,
            aux0: sb.push_f32(&a0)?,
            aux1: sb.push_f32(&a1)?,
            aux2: sb.push_f32(&a2)?,
            aux3: sb.push_f32(&a3)?,
            state0: s0,
            state1: s1,
            state2: s2,
            state3: s3,
            router_f16: router_p,
            sw_gate: swg_q,
            sw_up: swu_q,
            sw_down: swd_q,
            sh_gate: shg_q,
            sh_up: shu_q,
            sh_down: shd_q,
            ple_key: pk_q,
            ple_val: pv_q,
            ple_norm_key: if has_ple { sb.push_f32(&pnk)? } else { 0 },
            ple_norm_qry: if has_ple { sb.push_f32(&pnq)? } else { 0 },
            ple_norm_conv: if has_ple { sb.push_f32(&pnc)? } else { 0 },
            ple_conv_w: if has_ple { sb.push_f32(&pcw)? } else { 0 },
            ple_conv_state: pcs_p,
        });

        cpu_layers.push(CpuLayer {
            is_linear: is_lin,
            has_ple,
            attn_hc_norm: ahc_n,
            attn_hc_down: ahc_d,
            attn_hc_up: ahc_u,
            mlp_hc_norm: mhc_n,
            mlp_hc_down: mhc_d,
            mlp_hc_up: mhc_u,
            in0: in0_c,
            in1: in1_c,
            in2: in2_c,
            in3: in3_c,
            out_proj: out_c,
            aux0: a0,
            aux1: a1,
            aux2: a2,
            aux3: a3,
            router: router_c,
            sw_gate: swg_c,
            sw_up: swu_c,
            sw_down: swd_c,
            sh_gate: shg_c,
            sh_up: shu_c,
            sh_down: shd_c,
            ple_key: pk_c,
            ple_val: pv_c,
            ple_norm_key: pnk,
            ple_norm_qry: pnq,
            ple_norm_conv: pnc,
            ple_conv_w: pcw,
        });
    }

    let layers_desc_buf = ctx.alloc_from_slice(&layer_descs)?;
    let model_desc = Qwen4ModelDesc {
        layers: layers_desc_buf.ptr,
        embed_q4,
        final_hc_norm: fhc_norm_p,
        final_hc_down: fhc_down_q4,
        final_hc_up: fhc_up_q4,
        lm_head_q4: lm_q4,
        rope_inv_freq: rope_inv_p,
    };

    let mut sc_bufs = Vec::new();
    let mut alloc_sc = |bytes: usize| -> Result<u64, String> {
        let b = ctx.alloc_zeros(bytes)?;
        let p = b.ptr;
        sc_bufs.push(b);
        Ok(p)
    };
    let ple_emb_dev = ctx.alloc_zeros(h * 4)?;
    let logits_buf = ctx.alloc_zeros(cfg.vocab_size * 4)?;
    let out_tok_buf = ctx.alloc_zeros(4)?;
    let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    let scratch = Qwen4Scratch {
        hidden_hc: alloc_sc(hc * 4)?,
        hc_normed: alloc_sc(hc * 4)?,
        hc_down_part: alloc_sc(4 * hd_out * 4)?,
        hc_w: alloc_sc(lr * 4)?,
        hc_inject: alloc_sc(4 * 4)?,
        x_in: alloc_sc(h * 4)?,
        ple_emb: ple_emb_dev.ptr,
        ple_key_raw: alloc_sc(hc * 4)?,
        ple_val: alloc_sc(h * 4)?,
        qkv: alloc_sc(cfg.dn_qkv_dim().max(cfg.fa_qraw_dim()) * 4)?,
        z: alloc_sc(cfg.dn_v_dim() * 4)?,
        a_in: alloc_sc(cfg.linear_num_value_heads * 4)?,
        b_in: alloc_sc(cfg.linear_num_value_heads * 4)?,
        k_tmp: alloc_sc(fa_kvdim * 4)?,
        v_tmp: alloc_sc(fa_kvdim * 4)?,
        idx_qk: alloc_sc(idx_qk_dim * 4)?,
        idx_q_rope: alloc_sc(cfg.indexer_n_heads * cfg.indexer_head_dim * 4)?,
        qsa_blocks: alloc_sc(520 * 4)?,
        qsa_scores: alloc_sc(64 * 4)?,
        q_rope: alloc_sc(cfg.fa_q_dim() * 4)?,
        head_out: alloc_sc(cfg.attn_dim() * 4)?,
        head_sq4: alloc_sc(cfg.linear_num_value_heads * 2 * 4)?,
        attn_out: alloc_sc(cfg.attn_dim() * 4)?,
        router_logits: alloc_sc(cfg.num_experts * 4)?,
        shared_logit: alloc_sc(4)?,
        inter: alloc_sc(cfg.num_slots() * cfg.moe_intermediate_size * 4)?,
        logits: logits_buf.ptr,
        part_max_val: alloc_sc(num_coop_blocks as usize * 4)?,
        part_max_idx: alloc_sc(num_coop_blocks as usize * 4)?,
        out_token: out_tok_buf.ptr,
    };

    // CPU FP32 reference state across 3 tokens!
    let mut cpu_ple_conv = vec![0.0f32; hc * 9];
    let mut cpu_dn_conv = vec![0.0f32; cfg.dn_qkv_dim() * 4];
    let mut cpu_dn_s = vec![0.0f32; cfg.linear_num_value_heads * 128 * 128];
    let mut cpu_k_cache = vec![0.0f32; max_seq * fa_kvdim];
    let mut cpu_v_cache = vec![0.0f32; max_seq * fa_kvdim];

    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigm = |x: f32| 1.0 / (1.0 + (-x).exp());
    let softplus = |x: f32| if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    let matvec = |w: &[f32], x: &[f32], m: usize, k: usize| -> Vec<f32> {
        (0..m).map(|r| (0..k).map(|c| w[r * k + c] * x[c]).sum::<f32>()).collect()
    };
    let rmsnorm = |x: &[f32], w: &[f32], eps: f32| -> Vec<f32> {
        let msq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (msq + eps).sqrt();
        x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
    };

    let test_tokens = [7u32, 42u32, 19u32];
    for (pos, &tok) in test_tokens.iter().enumerate() {
        let ple_emb: Vec<f32> = (0..h).map(|i| ((pos * 31 + i) as f32 * 0.05).sin() * 0.4).collect();
        ple_emb_dev.copy_from_slice(&ple_emb)?;

        // Run GPU megakernel
        let mut md = model_desc;
        let mut sc = scratch;
        let mut tid_u = tok;
        let mut p_u = pos as u32;
        let mut cl = 1u32;
        let mut params = [
            &mut md as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut tid_u as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut cl as *mut _ as *mut c_void,
        ];
        unsafe {
            fn_forward.launch_cooperative(&ctx, (num_coop_blocks, 1, 1), (256, 1, 1), smem_bytes, &mut params)?;
        }
        ctx.synchronize()?;
        let gpu_logits: Vec<f32> = logits_buf.copy_to_vec(cfg.vocab_size)?;

        // Run CPU FP32 reference
        let mut hidden_hc = vec![0.0f32; hc];
        for s in 0..4 {
            hidden_hc[s * h..(s + 1) * h].copy_from_slice(&embed_dq[tok as usize * h..(tok as usize + 1) * h]);
        }
        for l in 0..2 {
            let cl_l = &cpu_layers[l];
            if cl_l.has_ple {
                let pk = matvec(&cl_l.ple_key, &ple_emb, hc, h);
                let pv = matvec(&cl_l.ple_val, &ple_emb, h, h);
                let (r0, r1, r2) = (pos % 9, (pos + 3) % 9, (pos + 6) % 9);
                for s in 0..4 {
                    let sb = s * h;
                    let kn = rmsnorm(&pk[sb..sb + h], &cl_l.ple_norm_key[sb..sb + h], cfg.rms_norm_eps);
                    let qn = rmsnorm(&hidden_hc[sb..sb + h], &cl_l.ple_norm_qry[sb..sb + h], cfg.rms_norm_eps);
                    let dp: f32 = kn.iter().zip(qn.iter()).map(|(a, b)| a * b).sum();
                    let g_raw = dp / (h as f32).sqrt();
                    let sgn = if g_raw > 0.0 { 1.0 } else if g_raw < 0.0 { -1.0 } else { 0.0 };
                    let gate = sigm(g_raw.abs().max(1e-6).sqrt() * sgn);
                    let gated: Vec<f32> = pv.iter().map(|&v| v * gate).collect();
                    let cn = rmsnorm(&gated, &cl_l.ple_norm_conv[sb..sb + h], cfg.rms_norm_eps);
                    for i in 0..h {
                        let ch = sb + i;
                        let hist = &mut cpu_ple_conv[ch * 9..(ch + 1) * 9];
                        let cw = &cl_l.ple_conv_w[ch * 4..(ch + 1) * 4];
                        let cv = silu(hist[r0] * cw[0] + hist[r1] * cw[1] + hist[r2] * cw[2] + cn[i] * cw[3]);
                        hist[r0] = cn[i];
                        hidden_hc[ch] += gated[i] + cv;
                    }
                }
            }

            let run_hc = |hhc: &[f32], norm: &[f32], down: &[f32], up: &[f32], is_final: bool| -> (Vec<f32>, [f32; 4]) {
                let mut normed = vec![0.0f32; hc];
                for s in 0..4 {
                    let n = rmsnorm(&hhc[s * h..(s + 1) * h], &norm[s * h..(s + 1) * h], cfg.rms_norm_eps);
                    normed[s * h..(s + 1) * h].copy_from_slice(&n);
                }
                let out_r = if is_final { lr } else { hd_out };
                let d_out = matvec(down, &normed, out_r, hc);
                let w: Vec<f32> = (0..lr).map(|c| silu(d_out[c] * 0.25)).collect();
                let mut inj = [0.0f32; 4];
                if !is_final {
                    for s in 0..4 { inj[s] = 2.0 * sigm(d_out[lr + s] * 0.25); }
                }
                let u_out = matvec(up, &w, hc, lr);
                let mut x_in = vec![0.0f32; h];
                for j in 0..h {
                    let mut m = 0.0f32;
                    for s in 0..4 { m += sigm(u_out[s * h + j]) * normed[s * h + j]; }
                    x_in[j] = m * 0.25;
                }
                (x_in, inj)
            };

            let (x_in, inj) = run_hc(&hidden_hc, &cl_l.attn_hc_norm, &cl_l.attn_hc_down, &cl_l.attn_hc_up, false);
            let attn_out = if cl_l.is_linear {
                let qkv = matvec(&cl_l.in0, &x_in, cfg.dn_qkv_dim(), h);
                let z = matvec(&cl_l.in1, &x_in, cfg.dn_v_dim(), h);
                let a_in = matvec(&cl_l.in2, &x_in, cfg.linear_num_value_heads, h);
                let b_in = matvec(&cl_l.in3, &x_in, cfg.linear_num_value_heads, h);
                let (s0, s1, s2, sw) = (pos & 3, (pos + 1) & 3, (pos + 2) & 3, (pos + 3) & 3);
                let mut conv_out = vec![0.0f32; cfg.dn_qkv_dim()];
                for ch in 0..cfg.dn_qkv_dim() {
                    let hist = &mut cpu_dn_conv[ch * 4..(ch + 1) * 4];
                    let cw = &cl_l.aux0[ch * 4..(ch + 1) * 4];
                    conv_out[ch] = silu(hist[s0] * cw[0] + hist[s1] * cw[1] + hist[s2] * cw[2] + qkv[ch] * cw[3]);
                    hist[sw] = qkv[ch];
                }
                let k_ratio = cfg.linear_num_value_heads / cfg.linear_num_key_heads;
                let mut head_out = vec![0.0f32; cfg.dn_v_dim()];
                for hv in 0..cfg.linear_num_value_heads {
                    let hk = hv / k_ratio;
                    let mut q = conv_out[hk * 128..(hk + 1) * 128].to_vec();
                    let mut k = conv_out[cfg.linear_num_key_heads * 128 + hk * 128..cfg.linear_num_key_heads * 128 + (hk + 1) * 128].to_vec();
                    let v = &conv_out[cfg.linear_num_key_heads * 256 + hv * 128..cfg.linear_num_key_heads * 256 + (hv + 1) * 128];
                    let qsq: f32 = q.iter().map(|x| x * x).sum::<f32>() / 128.0;
                    let ksq: f32 = k.iter().map(|x| x * x).sum::<f32>() / 128.0;
                    for x in &mut q { *x *= 1.0 / (qsq + 1e-6).sqrt() / 128.0; }
                    for x in &mut k { *x *= 1.0 / (ksq + 1e-6).sqrt() / 128.0f32.sqrt(); }
                    let g = (-cl_l.aux1[hv].exp() * softplus(a_in[hv] + cl_l.aux2[hv])).exp();
                    let beta = sigm(b_in[hv]);
                    let mut o = vec![0.0f32; 128];
                    for dv in 0..128 {
                        let srow = &mut cpu_dn_s[(hv * 128 + dv) * 128..(hv * 128 + dv + 1) * 128];
                        for x in srow.iter_mut() { *x *= g; }
                        let kv_mem: f32 = srow.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
                        let delta = (v[dv] - kv_mem) * beta;
                        for dk in 0..128 { srow[dk] += k[dk] * delta; }
                        o[dv] = srow.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                    }
                    let osq: f32 = o.iter().map(|x| x * x).sum::<f32>() / 128.0;
                    let inv_o = 1.0 / (osq + cfg.rms_norm_eps).sqrt();
                    for d in 0..128 {
                        head_out[hv * 128 + d] = o[d] * inv_o * cl_l.aux3[d] * sigm(z[hv * 128 + d]);
                    }
                }
                head_out
            } else {
                let qraw = matvec(&cl_l.in0, &x_in, cfg.fa_qraw_dim(), h);
                let ktmp = matvec(&cl_l.in1, &x_in, fa_kvdim, h);
                let vtmp = matvec(&cl_l.in2, &x_in, fa_kvdim, h);
                let mut q_rope = vec![0.0f32; cfg.fa_q_dim()];
                let rh = rope_inv.len();
                for hq in 0..cfg.num_attention_heads {
                    let mut qn = rmsnorm(&qraw[hq * 512..hq * 512 + 256], &cl_l.aux0, cfg.rms_norm_eps);
                    for d in 0..rh {
                        let ang = pos as f32 * rope_inv[d];
                        let (v0, v1) = (qn[d], qn[d + rh]);
                        qn[d] = v0 * ang.cos() - v1 * ang.sin();
                        qn[d + rh] = v1 * ang.cos() + v0 * ang.sin();
                    }
                    q_rope[hq * 256..(hq + 1) * 256].copy_from_slice(&qn);
                }
                for hkv in 0..cfg.num_key_value_heads {
                    let mut kn = rmsnorm(&ktmp[hkv * 256..(hkv + 1) * 256], &cl_l.aux1, cfg.rms_norm_eps);
                    for d in 0..rh {
                        let ang = pos as f32 * rope_inv[d];
                        let (v0, v1) = (kn[d], kn[d + rh]);
                        kn[d] = v0 * ang.cos() - v1 * ang.sin();
                        kn[d + rh] = v1 * ang.cos() + v0 * ang.sin();
                    }
                    for d in 0..256 {
                        cpu_k_cache[pos * fa_kvdim + hkv * 256 + d] = f16_to_f32(f32_to_f16(kn[d]));
                        cpu_v_cache[pos * fa_kvdim + hkv * 256 + d] = f16_to_f32(f32_to_f16(vtmp[hkv * 256 + d]));
                    }
                }
                let gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
                let mut ao = vec![0.0f32; cfg.fa_q_dim()];
                for hq in 0..cfg.num_attention_heads {
                    let hkv = hq / gqa;
                    let qv = &q_rope[hq * 256..(hq + 1) * 256];
                    let mut scores = Vec::with_capacity(pos + 1);
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..=pos {
                        let kv = &cpu_k_cache[t * fa_kvdim + hkv * 256..t * fa_kvdim + (hkv + 1) * 256];
                        let sc: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() / 16.0;
                        if sc > mx { mx = sc; }
                        scores.push(sc);
                    }
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let lsum: f32 = exps.iter().sum();
                    for d in 0..256 {
                        let mut acc = 0.0f32;
                        for t in 0..=pos {
                            acc += (exps[t] / lsum) * cpu_v_cache[t * fa_kvdim + hkv * 256 + d];
                        }
                        ao[hq * 256 + d] = acc * sigm(qraw[hq * 512 + 256 + d]);
                    }
                }
                ao
            };

            let o_proj = matvec(&cl_l.out_proj, &attn_out, h, attn_out.len());
            for s in 0..4 {
                for r in 0..h { hidden_hc[s * h + r] += o_proj[r] * inj[s]; }
            }

            // MLP HC + MoE
            let (xm, inj_m) = run_hc(&hidden_hc, &cl_l.mlp_hc_norm, &cl_l.mlp_hc_down, &cl_l.mlp_hc_up, false);
            let r_all = matvec(&cl_l.router, &xm, cfg.num_experts + 1, h);
            let mut idx_v: Vec<(usize, f32)> = (0..cfg.num_experts).map(|e| (e, r_all[e])).collect();
            idx_v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let topk = &idx_v[..cfg.top_k];
            let m0 = topk[0].1;
            let exps: Vec<f32> = topk.iter().map(|&(_, v)| (v - m0).exp()).collect();
            let esum: f32 = exps.iter().sum();
            let mut moe_out = vec![0.0f32; h];
            for (slot, &(eid, _)) in topk.iter().enumerate() {
                let w = exps[slot] / esum;
                let g_base = eid * cfg.moe_intermediate_size * h;
                let gv = matvec(&cl_l.sw_gate[g_base..g_base + cfg.moe_intermediate_size * h], &xm, cfg.moe_intermediate_size, h);
                let uv = matvec(&cl_l.sw_up[g_base..g_base + cfg.moe_intermediate_size * h], &xm, cfg.moe_intermediate_size, h);
                let act: Vec<f32> = gv.iter().zip(uv.iter()).map(|(&a, &b)| silu(a) * b).collect();
                let d_base = eid * h * cfg.moe_intermediate_size;
                let dv = matvec(&cl_l.sw_down[d_base..d_base + h * cfg.moe_intermediate_size], &act, h, cfg.moe_intermediate_size);
                for r in 0..h { moe_out[r] += w * dv[r]; }
            }
            let sh_w = sigm(r_all[cfg.num_experts]);
            let sh_g = matvec(&cl_l.sh_gate, &xm, cfg.moe_intermediate_size, h);
            let sh_u = matvec(&cl_l.sh_up, &xm, cfg.moe_intermediate_size, h);
            let sh_act: Vec<f32> = sh_g.iter().zip(sh_u.iter()).map(|(&a, &b)| silu(a) * b).collect();
            let sh_d = matvec(&cl_l.sh_down, &sh_act, h, cfg.moe_intermediate_size);
            for r in 0..h { moe_out[r] += sh_w * sh_d[r]; }
            for s in 0..4 {
                for r in 0..h { hidden_hc[s * h + r] += moe_out[r] * inj_m[s]; }
            }
        }

        // Final HC + LM head
        let mut f_normed = vec![0.0f32; hc];
        for s in 0..4 {
            let n = rmsnorm(&hidden_hc[s * h..(s + 1) * h], &fhc_norm_v[s * h..(s + 1) * h], cfg.rms_norm_eps);
            f_normed[s * h..(s + 1) * h].copy_from_slice(&n);
        }
        let fd = matvec(&fhc_down_dq, &f_normed, lr, hc);
        let fw: Vec<f32> = fd.iter().map(|&v| silu(v * 0.25)).collect();
        let fu = matvec(&fhc_up_dq, &fw, hc, lr);
        let mut x_final = vec![0.0f32; h];
        for j in 0..h {
            let mut m = 0.0f32;
            for s in 0..4 { m += sigm(fu[s * h + j]) * f_normed[s * h + j]; }
            x_final[j] = m * 0.25;
        }
        let cpu_logits = matvec(&lm_dq, &x_final, cfg.vocab_size, h);

        let max_err = cpu_logits.iter().zip(gpu_logits.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dot: f64 = cpu_logits.iter().zip(gpu_logits.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
        let na: f64 = cpu_logits.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = gpu_logits.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb).max(1e-12);
        eprintln!(
            "[sinter-cuda] Qwen4 synthetic parity pos={pos}: max_err={max_err:.4e} cos={cos:.7} (cpu[0]={:.5} gpu[0]={:.5})",
            cpu_logits[0], gpu_logits[0]
        );
        if max_err > 5e-3 || cos < 0.9999 {
            return Err(format!("Qwen4 CUDA parity failed at pos={pos}: max_err={max_err:.4e} cos={cos:.7}"));
        }
    }
    Ok(())
}
