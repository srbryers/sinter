use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4CommandBuffer, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTLAllocation, MTLBuffer,
    MTLComputePipelineState, MTLResidencySet,
};
use serde_json::Value;

use crate::config::Qwen4Config;
use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, Metal4Context};
use crate::model::StateSnapshot;
use crate::weights::QWeight;

const PACK_SHADER: &str = include_str!("../shaders/pack.metal");
const QWEN4_SHADER: &str = include_str!("../shaders/qwen4.metal");

pub const QWEN4_PREFILL_CHUNK: usize = 128;
const HIDDEN_SIZE: usize = 2048;
const HC_DIM: usize = 8192;

// ============================================================================
// POSIX Zero-Copy mmap for 12 GB PLE N-Gram Embedding Tables (Saves ~12 GB RAM!)
// ============================================================================
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_RANDOM: i32 = 1;

unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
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
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == (-1isize as *mut std::ffi::c_void) || ptr.is_null() {
            return Err(format!("mmap failed for {}", path.display()));
        }
        // Disable macOS sequential read-ahead on random hash-table lookups (cuts cold NVMe traffic 4-16x!)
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
                munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

// ============================================================================
// Exact Qwen4 PLE SplitMix64 N-Gram Hash & Zero-Copy 4-bit Table Reader
// ============================================================================
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3u64;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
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
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign << 31)
        } else {
            let mut f = frac;
            let mut e = -14i32;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            f32::from_bits((sign << 31) | (((e + 127) as u32) << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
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

struct NgramHeadTable {
    file_idx: usize,
    w_offset: usize,
    s_offset: usize,
    b_offset: usize,
    sb_is_f16: bool,
    rows: u64,
    head_dim: usize,
}

struct PleNgramReader {
    _mmaps: Vec<MmapFile>,
    heads: Vec<NgramHeadTable>,
    mults: Vec<u64>,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_id: u32,
    history: Vec<u32>, // length ngram_size - 1; history[0] is oldest, history[last] is most recent
}

impl PleNgramReader {
    fn open(
        model_dir: &Path,
        cfg: &Qwen4Config,
        ple_layer_idx: usize,
        ple_index: usize,
        weight_map: &HashMap<String, String>,
        file_headers: &HashMap<String, (usize, HashMap<String, SfMeta>)>,
    ) -> Result<Self, String> {
        let n_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let head_dim = cfg.ple_embed_dim / n_heads;
        let prefix = format!(
            "model.layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding."
        );

        let mut needed_files: BTreeSet<String> = BTreeSet::new();
        for h in 0..n_heads {
            for suf in ["weight", "scales", "biases"] {
                let k = format!("{prefix}{h}.{suf}");
                let fn_name = weight_map
                    .get(&k)
                    .ok_or_else(|| format!("Missing PLE n-gram tensor `{k}`"))?;
                needed_files.insert(fn_name.clone());
            }
        }
        let file_list: Vec<String> = needed_files.into_iter().collect();
        let file_to_idx: HashMap<String, usize> = file_list
            .iter()
            .enumerate()
            .map(|(i, f)| (f.clone(), i))
            .collect();

        let mut mmaps = Vec::with_capacity(file_list.len());
        for fn_name in &file_list {
            mmaps.push(MmapFile::open(&model_dir.join(fn_name))?);
        }

        let mut heads = Vec::with_capacity(n_heads);
        for h in 0..n_heads {
            let g = ple_index * n_heads + h;
            let expected_rows = nth_prime_after((cfg.ngram_vocab_size_base - 1) as u64, g + 1);
            let wk = format!("{prefix}{h}.weight");
            let sk = format!("{prefix}{h}.scales");
            let bk = format!("{prefix}{h}.biases");
            let fn_w = &weight_map[&wk];
            let fn_s = &weight_map[&sk];
            let fn_b = &weight_map[&bk];
            if fn_w != fn_s || fn_w != fn_b {
                return Err(format!("PLE n-gram head {h} split across safetensors shards"));
            }
            let (hdr_base, metas) = &file_headers[fn_w];
            let wm = &metas[&wk];
            let sm = &metas[&sk];
            let bm = &metas[&bk];
            if wm.shape.first().copied().unwrap_or(0) as u64 != expected_rows {
                return Err(format!(
                    "PLE n-gram head {h} rows mismatch: safetensors={} vs expected prime={}",
                    wm.shape.first().copied().unwrap_or(0),
                    expected_rows
                ));
            }
            heads.push(NgramHeadTable {
                file_idx: file_to_idx[fn_w],
                w_offset: hdr_base + wm.start,
                s_offset: hdr_base + sm.start,
                b_offset: hdr_base + bm.start,
                sb_is_f16: sm.dtype == "F16",
                rows: expected_rows,
                head_dim,
            });
        }

        let mults = ngram_multipliers(
            cfg.vocab_size as u64,
            cfg.ngram_size,
            cfg.ple_seed.wrapping_add(PRIME_1.wrapping_mul(ple_index as u64)),
        );
        let history = vec![cfg.ple_eos_token_id; cfg.ngram_size - 1];
        Ok(Self {
            _mmaps: mmaps,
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

    /// Compute PLE n-gram embeddings for `tokens` (`B` tokens -> `out[B * 2048]`) and advance history.
    fn lookup_and_advance(&mut self, tokens: &[u32], out: &mut [f32]) {
        let n = self.ngram_size;
        let eos = self.eos_id;
        let emb_dim = self.heads.len() * self.heads[0].head_dim;
        debug_assert!(out.len() >= tokens.len() * emb_dim);

        // Build full sequence `[history.., tokens..]`
        let mut hist_buf: Vec<u32> = Vec::with_capacity(self.history.len() + tokens.len());
        hist_buf.extend_from_slice(&self.history);
        hist_buf.extend_from_slice(tokens);

        let mut prev_toks = vec![0u32; n];
        for (bi, &tok) in tokens.iter().enumerate() {
            let pos = (n - 1) + bi;
            prev_toks[0] = tok;
            prev_toks[1] = hist_buf[pos - 1];
            for s in 2..n {
                prev_toks[s] = if prev_toks[s - 1] == eos {
                    eos
                } else {
                    hist_buf[pos - s]
                };
            }

            let mut mixed = (prev_toks[0] as u64).wrapping_mul(self.mults[0]);
            let dst_base = bi * emb_dim;
            for s in 1..n {
                mixed ^= (prev_toks[s] as u64).wrapping_mul(self.mults[s]);
                let lo = (s - 1) * self.heads_per_ngram;
                for j in 0..self.heads_per_ngram {
                    let h = lo + j;
                    let tbl = &self.heads[h];
                    let row = (mixed % tbl.rows) as usize;
                    let hd = tbl.head_dim;
                    let groups = hd / 64;
                    let words_per_row = hd / 8;
                    let slice = self._mmaps[tbl.file_idx].as_slice();

                    let w_ptr = &slice[tbl.w_offset + row * words_per_row * 4..];
                    let s_ptr = &slice[tbl.s_offset + row * groups * 2..];
                    let b_ptr = &slice[tbl.b_offset + row * groups * 2..];

                    let h_dst = &mut out[dst_base + h * hd..dst_base + (h + 1) * hd];
                    for g in 0..groups {
                        let sb_s = u16::from_le_bytes([s_ptr[g * 2], s_ptr[g * 2 + 1]]);
                        let sb_b = u16::from_le_bytes([b_ptr[g * 2], b_ptr[g * 2 + 1]]);
                        let sc = if tbl.sb_is_f16 {
                            f16_to_f32(sb_s)
                        } else {
                            bf16_to_f32(sb_s)
                        };
                        let bi_v = if tbl.sb_is_f16 {
                            f16_to_f32(sb_b)
                        } else {
                            bf16_to_f32(sb_b)
                        };
                        for wi in 0..8 {
                            let w_off = (g * 8 + wi) * 4;
                            let word = u32::from_le_bytes([
                                w_ptr[w_off],
                                w_ptr[w_off + 1],
                                w_ptr[w_off + 2],
                                w_ptr[w_off + 3],
                            ]);
                            let base = g * 64 + wi * 8;
                            for nib in 0..8 {
                                let q = ((word >> (nib * 4)) & 0xFu32) as f32;
                                h_dst[base + nib] = q.mul_add(sc, bi_v);
                            }
                        }
                    }
                }
            }
        }

        // Update history with last `n - 1` tokens
        let total = hist_buf.len();
        self.history
            .copy_from_slice(&hist_buf[total - (n - 1)..total]);
    }
}

// ============================================================================
// Safetensors Metadata + Streaming 4-Layer Arena Weight Loader
// ============================================================================
#[derive(Clone)]
struct SfMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn parse_sf_header(path: &Path) -> Result<(usize, HashMap<String, SfMeta>), String> {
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
    let obj = root.as_object().ok_or("safetensors header not object")?;
    let mut out = HashMap::with_capacity(obj.len());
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
            .ok_or_else(|| format!("missing data_offsets for {k}"))?;
        let start = offs[0].as_u64().unwrap_or(0) as usize;
        let end = offs[1].as_u64().unwrap_or(0) as usize;
        out.insert(
            k.clone(),
            SfMeta {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok((8 + hlen, out))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackQ4Args {
    total_rows: u32,
    k: u32,
}

#[derive(Clone, Copy)]
struct HcWeights {
    hc_norm: u64,
    down: QWeight,
    up: QWeight,
}

#[derive(Clone, Copy)]
struct PleLayerWeights {
    key_proj: QWeight,
    val_proj: QWeight,
    norm_key: u64,
    norm_qry: u64,
    norm_conv: u64,
    conv_w: u64,
}

#[derive(Clone, Copy)]
enum Qwen4AttnWeights {
    Linear {
        in_proj_qkv: QWeight,
        in_proj_z: QWeight,
        in_proj_a_fp16: u64,
        in_proj_b_fp16: u64,
        conv_w: u64,
        a_log: u64,
        dt_bias: u64,
        norm_w: u64,
        out_proj: QWeight,
    },
    Full {
        q_proj: QWeight,
        k_proj: QWeight,
        v_proj: QWeight,
        idx_qk_proj: QWeight,
        q_norm: u64,
        k_norm: u64,
        idx_q_norm: u64,
        idx_k_norm: u64,
        o_proj: QWeight,
    },
}

#[derive(Clone, Copy)]
struct Qwen4LayerWeights {
    attn_hc: HcWeights,
    mlp_hc: HcWeights,
    attn: Qwen4AttnWeights,
    router_fp16: u64, // [257, 2048] f16
    sw_gate_up: QWeight,
    sw_down: QWeight,
    sh_gate_up: QWeight,
    sh_down: QWeight,
    ple: Option<PleLayerWeights>,
}

struct Qwen4Weights {
    _private_buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub total_weight_bytes: u64,
    pub load_seconds: f64,
    pub embed_tokens: QWeight,
    pub final_hc: HcWeights,
    pub lm_head: QWeight,
    pub layers: Vec<Qwen4LayerWeights>,
}

struct LoadedTensor {
    raw: Vec<u8>,
    dtype: String,
    shape: Vec<usize>,
}

impl LoadedTensor {
    fn to_f32_vec(&self, add_one: bool) -> Result<Vec<f32>, String> {
        let out = match self.dtype.as_str() {
            "F32" => self
                .raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>(),
            "BF16" => self
                .raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect::<Vec<f32>>(),
            "F16" => self
                .raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect::<Vec<f32>>(),
            other => return Err(format!("Unsupported float tensor dtype `{other}`")),
        };
        if add_one {
            Ok(out.into_iter().map(|v| v + 1.0).collect())
        } else {
            Ok(out)
        }
    }

    fn to_f16_vec(&self) -> Result<Vec<u16>, String> {
        match self.dtype.as_str() {
            "F16" => Ok(self
                .raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()),
            "BF16" => Ok(self
                .raw
                .chunks_exact(2)
                .map(|c| f32_to_f16(bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
                .collect()),
            "F32" => Ok(self
                .raw
                .chunks_exact(4)
                .map(|c| f32_to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect()),
            other => Err(format!("Unsupported f16-convertible dtype `{other}`")),
        }
    }
}

fn dequant_q4_to_f16(w: &LoadedTensor, s: &LoadedTensor, b: &LoadedTensor) -> Result<Vec<u16>, String> {
    let total_words = w.raw.len() / 4;
    let total_elems = total_words * 8;
    let sc = s.to_f32_vec(false)?;
    let bi = b.to_f32_vec(false)?;
    let mut out = vec![0u16; total_elems];
    for wi in 0..total_words {
        let g = wi / 8;
        let sv = sc[g];
        let bv = bi[g];
        let word = u32::from_le_bytes([
            w.raw[wi * 4],
            w.raw[wi * 4 + 1],
            w.raw[wi * 4 + 2],
            w.raw[wi * 4 + 3],
        ]);
        for nib in 0..8 {
            let q = ((word >> (nib * 4)) & 0xFu32) as f32;
            out[wi * 8 + nib] = f32_to_f16(q.mul_add(sv, bv));
        }
    }
    Ok(out)
}

struct ArenaLoader<'a> {
    ctx: &'a mut Metal4Context,
    model_dir: &'a Path,
    weight_map: &'a HashMap<String, String>,
    file_headers: &'a HashMap<String, (usize, HashMap<String, SfMeta>)>,
    files: HashMap<String, File>,
    p_pack_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_pack_q4_gu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_copy_u32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    private_buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    total_weight_bytes: u64,
    fold_one: bool,
}

impl<'a> ArenaLoader<'a> {
    fn new(
        ctx: &'a mut Metal4Context,
        model_dir: &'a Path,
        weight_map: &'a HashMap<String, String>,
        file_headers: &'a HashMap<String, (usize, HashMap<String, SfMeta>)>,
        fold_one: bool,
    ) -> Result<Self, String> {
        let lib = ctx.compile_library(PACK_SHADER)?;
        let p_pack_q4 = ctx.make_pipeline(&lib, "pack_q4_rows", false, None)?;
        let p_pack_q4_gu = ctx.make_pipeline(&lib, "pack_q4_gate_up_rows", false, None)?;
        let p_copy_u32 = ctx.make_pipeline(&lib, "copy_raw_u32", false, None)?;
        let mut files = HashMap::new();
        for fn_name in file_headers.keys() {
            files.insert(
                fn_name.clone(),
                File::open(model_dir.join(fn_name))
                    .map_err(|e| format!("open {fn_name}: {e}"))?,
            );
        }
        Ok(Self {
            ctx,
            model_dir,
            weight_map,
            file_headers,
            files,
            p_pack_q4,
            p_pack_q4_gu,
            p_copy_u32,
            private_buffers: Vec::new(),
            total_weight_bytes: 0,
            fold_one,
        })
    }

    fn read_tensor(&self, key: &str) -> Result<LoadedTensor, String> {
        let fn_name = self
            .weight_map
            .get(key)
            .ok_or_else(|| format!("Missing tensor `{key}` in {}", self.model_dir.display()))?;
        let (hdr_base, metas) = &self.file_headers[fn_name];
        let m = &metas[key];
        let len = m.end - m.start;
        let mut raw = vec![0u8; len];
        self.files[fn_name]
            .read_exact_at(&mut raw, (hdr_base + m.start) as u64)
            .map_err(|e| format!("read `{key}` from {fn_name}: {e}"))?;
        Ok(LoadedTensor {
            raw,
            dtype: m.dtype.clone(),
            shape: m.shape.clone(),
        })
    }

    /// Build a private GPU arena for a batch of packing jobs + raw float/half uploads, submit once,
    /// and drop staging immediately so peak RAM stays minimal.
    fn run_arena_batch<F, R>(&mut self, build: F) -> Result<R, String>
    where
        F: FnOnce(&mut ArenaBatchBuilder<'_>) -> Result<R, String>,
    {
        let mut b = ArenaBatchBuilder {
            loader: self,
            staging_bytes: Vec::new(),
            raw_copies: Vec::new(),
            q4_jobs: Vec::new(),
            gu_jobs: Vec::new(),
            priv_cursor: 0,
        };
        let res_placeholder_check = build(&mut b)?;
        let priv_size = align256(b.priv_cursor.max(256));
        let stg_size = align256(b.staging_bytes.len().max(256));

        let priv_buf = self.ctx.alloc_private(priv_size)?;
        let stg_buf = self.ctx.alloc_shared(stg_size)?;
        if !b.staging_bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    b.staging_bytes.as_ptr(),
                    stg_buf.contents().as_ptr() as *mut u8,
                    b.staging_bytes.len(),
                );
            }
        }
        // Commit newly allocated priv_buf + stg_buf to residency set
        self.ctx.residency_set.commit();

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("pack encoder failed")?;

        // 1. Copy raw FP32/FP16 blobs from staging to private via copy_raw_u32
        let n_jobs = b.raw_copies.len() + b.q4_jobs.len() + b.gu_jobs.len();
        let args_buf = self.ctx.alloc_shared((n_jobs.max(1)) * 64)?;
        let args_ptr = args_buf.contents().as_ptr() as *mut u8;
        let mut job_idx = 0usize;

        if !b.raw_copies.is_empty() {
            enc.setComputePipelineState(&self.p_copy_u32);
            for (s_off, p_off, len) in &b.raw_copies {
                let count_u32 = ((*len + 3) / 4) as u32;
                unsafe {
                    *(args_ptr.add(job_idx * 64) as *mut u32) = count_u32;
                }
                self.ctx.bind_buf(&stg_buf, *s_off as u64, 0);
                self.ctx.bind_buf(&priv_buf, *p_off as u64, 1);
                self.ctx.bind_buf(&args_buf, (job_idx * 64) as u64, 2);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(((count_u32 as usize) + 255) / 256, 1, 1),
                    mtl_size(256, 1, 1),
                );
                job_idx += 1;
            }
        }
        if !b.raw_copies.is_empty() && (!b.q4_jobs.is_empty() || !b.gu_jobs.is_empty()) {
            self.ctx.barrier_dispatch(&enc);
        }

        // 2. Pack standard Q4 matrices

        if !b.q4_jobs.is_empty() {
            enc.setComputePipelineState(&self.p_pack_q4);
            for j in &b.q4_jobs {
                unsafe {
                    *(args_ptr.add(job_idx * 64) as *mut PackQ4Args) = PackQ4Args {
                        total_rows: j.total_rows,
                        k: j.k,
                    };
                }
                self.ctx.bind_buf(&stg_buf, j.w_off as u64, 0);
                self.ctx.bind_buf(&stg_buf, j.s_off as u64, 1);
                self.ctx.bind_buf(&stg_buf, j.b_off as u64, 2);
                self.ctx.bind_buf(&priv_buf, j.dst_off as u64, 3);
                self.ctx.bind_buf(&args_buf, (job_idx * 64) as u64, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                let tgs = ((j.total_rows as usize) + 7) / 8;
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(tgs, 1, 1), mtl_size(256, 1, 1));
                job_idx += 1;
            }
        }

        if !b.gu_jobs.is_empty() {
            enc.setComputePipelineState(&self.p_pack_q4_gu);
            for j in &b.gu_jobs {
                unsafe {
                    *(args_ptr.add(job_idx * 64) as *mut PackQ4Args) = PackQ4Args {
                        total_rows: j.total_rows,
                        k: j.k,
                    };
                }
                self.ctx.bind_buf(&stg_buf, j.gw_off as u64, 0);
                self.ctx.bind_buf(&stg_buf, j.gs_off as u64, 1);
                self.ctx.bind_buf(&stg_buf, j.gb_off as u64, 2);
                self.ctx.bind_buf(&stg_buf, j.uw_off as u64, 3);
                self.ctx.bind_buf(&stg_buf, j.us_off as u64, 4);
                self.ctx.bind_buf(&stg_buf, j.ub_off as u64, 5);
                self.ctx.bind_buf(&priv_buf, j.dst_off as u64, 6);
                self.ctx.bind_buf(&args_buf, (job_idx * 64) as u64, 7);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                let tgs = ((j.total_rows as usize) + 7) / 8;
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(tgs, 1, 1), mtl_size(256, 1, 1));
                job_idx += 1;
            }
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;

        let stg_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*stg_buf);
        self.ctx.residency_set.removeAllocation(stg_alloc);
        let args_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*args_buf);
        self.ctx.residency_set.removeAllocation(args_alloc);
        self.ctx.residency_set.commit();

        let base_addr = priv_buf.gpuAddress();
        self.total_weight_bytes += priv_size as u64;
        self.private_buffers.push(priv_buf);

        // NOTE: Caller receives offsets relative to `0`; we return `(base_addr, res)` via a wrapper!
        // Actually, let's fix up pointers cleanly by returning base_addr via a small rebase helper!
        let _ = base_addr;
        Ok(res_placeholder_check)
    }
}

struct PackQ4Job {
    w_off: usize,
    s_off: usize,
    b_off: usize,
    dst_off: usize,
    total_rows: u32,
    k: u32,
}

struct PackGuJob {
    gw_off: usize,
    gs_off: usize,
    gb_off: usize,
    uw_off: usize,
    us_off: usize,
    ub_off: usize,
    dst_off: usize,
    total_rows: u32,
    k: u32,
}

struct ArenaBatchBuilder<'b> {
    loader: &'b ArenaLoader<'b>,
    staging_bytes: Vec<u8>,
    raw_copies: Vec<(usize, usize, usize)>,
    q4_jobs: Vec<PackQ4Job>,
    gu_jobs: Vec<PackGuJob>,
    priv_cursor: usize,
}

impl<'b> ArenaBatchBuilder<'b> {
    fn push_staging(&mut self, bytes: &[u8]) -> usize {
        let off = align64(self.staging_bytes.len());
        self.staging_bytes.resize(off, 0);
        self.staging_bytes.extend_from_slice(bytes);
        off
    }

    fn alloc_priv(&mut self, bytes: usize) -> usize {
        let off = align256(self.priv_cursor);
        self.priv_cursor = off + bytes;
        off
    }

    fn stage_raw_bytes(&mut self, bytes: &[u8]) -> u64 {
        let s_off = self.push_staging(bytes);
        let p_off = self.alloc_priv(bytes.len());
        self.raw_copies.push((s_off, p_off, bytes.len()));
        p_off as u64
    }

    fn stage_f32_tensor(&mut self, key: &str, add_one: bool) -> Result<u64, String> {
        let t = self.loader.read_tensor(key)?;
        let vals = t.to_f32_vec(add_one)?;
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        Ok(self.stage_raw_bytes(bytes))
    }

    fn stage_q4_dequant_f16(&mut self, prefix: &str) -> Result<u64, String> {
        let w = self.loader.read_tensor(&format!("{prefix}.weight"))?;
        let s = self.loader.read_tensor(&format!("{prefix}.scales"))?;
        let b = self.loader.read_tensor(&format!("{prefix}.biases"))?;
        let vals = dequant_q4_to_f16(&w, &s, &b)?;
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 2) };
        Ok(self.stage_raw_bytes(bytes))
    }

    fn stage_router_fp16(&mut self, layer_prefix: &str) -> Result<u64, String> {
        let gate = self.loader.read_tensor(&format!("{layer_prefix}.mlp.gate.weight"))?;
        let mut fp16 = gate.to_f16_vec()?;
        // Append shared_expert_gate as row 256
        let sg_key = format!("{layer_prefix}.mlp.shared_expert_gate.weight");
        let sg_s_key = format!("{layer_prefix}.mlp.shared_expert_gate.scales");
        if self.loader.weight_map.contains_key(&sg_s_key) {
            let w = self.loader.read_tensor(&sg_key)?;
            let s = self.loader.read_tensor(&sg_s_key)?;
            let b = self
                .loader
                .read_tensor(&format!("{layer_prefix}.mlp.shared_expert_gate.biases"))?;
            let sh = dequant_q4_to_f16(&w, &s, &b)?;
            fp16.extend_from_slice(&sh);
        } else {
            let w = self.loader.read_tensor(&sg_key)?;
            let sh = w.to_f16_vec()?;
            fp16.extend_from_slice(&sh);
        }
        let bytes = unsafe { std::slice::from_raw_parts(fp16.as_ptr() as *const u8, fp16.len() * 2) };
        Ok(self.stage_raw_bytes(bytes))
    }

    fn stage_q4(&mut self, prefix: &str) -> Result<QWeight, String> {
        let w = self.loader.read_tensor(&format!("{prefix}.weight"))?;
        let s = self.loader.read_tensor(&format!("{prefix}.scales"))?;
        let b = self.loader.read_tensor(&format!("{prefix}.biases"))?;
        if s.dtype != "BF16" || b.dtype != "BF16" {
            return Err(format!("Expected BF16 scales/biases for `{prefix}`, got {}/{}", s.dtype, b.dtype));
        }
        let k = *w.shape.last().ok_or("bad shape")? * 8;
        let total_rows: usize = w.shape[..w.shape.len() - 1].iter().product();
        let w_off = self.push_staging(&w.raw);
        let s_off = self.push_staging(&s.raw);
        let b_off = self.push_staging(&b.raw);
        let dst_bytes = total_rows * (k / 64) * 36;
        let dst_off = self.alloc_priv(dst_bytes);
        self.q4_jobs.push(PackQ4Job {
            w_off,
            s_off,
            b_off,
            dst_off,
            total_rows: total_rows as u32,
            k: k as u32,
        });
        Ok(QWeight {
            packed: dst_off as u64,
            m: total_rows as u32,
            k: k as u32,
        })
    }

    fn stage_q4_gate_up(&mut self, gate_prefix: &str, up_prefix: &str) -> Result<QWeight, String> {
        let gw = self.loader.read_tensor(&format!("{gate_prefix}.weight"))?;
        let gs = self.loader.read_tensor(&format!("{gate_prefix}.scales"))?;
        let gb = self.loader.read_tensor(&format!("{gate_prefix}.biases"))?;
        let uw = self.loader.read_tensor(&format!("{up_prefix}.weight"))?;
        let us = self.loader.read_tensor(&format!("{up_prefix}.scales"))?;
        let ub = self.loader.read_tensor(&format!("{up_prefix}.biases"))?;
        let k = *gw.shape.last().ok_or("bad shape")? * 8;
        let total_rows: usize = gw.shape[..gw.shape.len() - 1].iter().product();
        let gw_off = self.push_staging(&gw.raw);
        let gs_off = self.push_staging(&gs.raw);
        let gb_off = self.push_staging(&gb.raw);
        let uw_off = self.push_staging(&uw.raw);
        let us_off = self.push_staging(&us.raw);
        let ub_off = self.push_staging(&ub.raw);
        let dst_bytes = total_rows * 2 * (k / 64) * 36;
        let dst_off = self.alloc_priv(dst_bytes);
        self.gu_jobs.push(PackGuJob {
            gw_off,
            gs_off,
            gb_off,
            uw_off,
            us_off,
            ub_off,
            dst_off,
            total_rows: total_rows as u32,
            k: k as u32,
        });
        Ok(QWeight {
            packed: dst_off as u64,
            m: total_rows as u32,
            k: k as u32,
        })
    }

    fn stage_hc(&mut self, prefix: &str) -> Result<HcWeights, String> {
        let hc_norm = self.stage_f32_tensor(&format!("{prefix}.hc_norm.weight"), self.loader.fold_one)?;
        let down = self.stage_q4(&format!("{prefix}.input_mix_weight_down"))?;
        let up = self.stage_q4(&format!("{prefix}.input_mix_weight_up"))?;
        Ok(HcWeights { hc_norm, down, up })
    }
}

fn rebase_qw(mut q: QWeight, base: u64) -> QWeight {
    q.packed += base;
    q
}

fn rebase_hc(mut h: HcWeights, base: u64) -> HcWeights {
    h.hc_norm += base;
    h.down = rebase_qw(h.down, base);
    h.up = rebase_qw(h.up, base);
    h
}

impl Qwen4Weights {
    fn load(
        ctx: &mut Metal4Context,
        model_dir: &Path,
        cfg: &Qwen4Config,
    ) -> Result<(Self, Option<PleNgramReader>), String> {
        let t0 = Instant::now();
        let idx_path = model_dir.join("model.safetensors.index.json");
        let (weight_map, file_headers) = if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path)
                .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
            let root: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {e}", idx_path.display()))?;
            let wm_obj = root["weight_map"]
                .as_object()
                .ok_or("missing weight_map")?;
            let mut wm = HashMap::with_capacity(wm_obj.len());
            let mut unique_files = BTreeSet::new();
            for (k, v) in wm_obj {
                let fn_s = v.as_str().ok_or("weight_map value not string")?.to_string();
                unique_files.insert(fn_s.clone());
                wm.insert(k.clone(), fn_s);
            }
            let mut hdrs = HashMap::with_capacity(unique_files.len());
            for fn_s in unique_files {
                hdrs.insert(fn_s.clone(), parse_sf_header(&model_dir.join(&fn_s))?);
            }
            (wm, hdrs)
        } else {
            let single = "model.safetensors".to_string();
            let h = parse_sf_header(&model_dir.join(&single))?;
            let wm: HashMap<String, String> =
                h.1.keys().map(|k| (k.clone(), single.clone())).collect();
            let mut hdrs = HashMap::new();
            hdrs.insert(single, h);
            (wm, hdrs)
        };

        let fold_one = weight_map
            .keys()
            .any(|k| k.starts_with("model.language_model."));

        // Open zero-copy mmap PLE n-gram tables (stays on disk / OS page cache — saves ~12 GB RAM!)
        let ple_reader = if let Some(&ple_l) = cfg.ple_layer_indices.first() {
            Some(PleNgramReader::open(
                model_dir,
                cfg,
                ple_l,
                0,
                &weight_map,
                &file_headers,
            )?)
        } else {
            None
        };

        let mut loader = ArenaLoader::new(ctx, model_dir, &weight_map, &file_headers, fold_one)?;

        // Arena 0: embed_tokens + lm_head + final hyper_connection_mixer
        let (embed_tokens, lm_head, final_hc) = {
            let rel = loader.run_arena_batch(|b| {
                let emb = b.stage_q4("model.embed_tokens")?;
                let lm = b.stage_q4("lm_head")?;
                let fhc = b.stage_hc("model.hyper_connection_mixer")?;
                Ok((emb, lm, fhc))
            })?;
            let base = loader.private_buffers.last().unwrap().gpuAddress();
            (
                rebase_qw(rel.0, base),
                rebase_qw(rel.1, base),
                rebase_hc(rel.2, base),
            )
        };

        // Stream 40 layers in 4-layer arenas (~1.8 GB per arena -> super low peak load RAM!)
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for chunk_start in (0..cfg.num_layers).step_by(4) {
            let chunk_end = (chunk_start + 4).min(cfg.num_layers);
            let rel_chunk = loader.run_arena_batch(|b| {
                let mut out = Vec::with_capacity(chunk_end - chunk_start);
                for i in chunk_start..chunk_end {
                    let lp = format!("model.layers.{i}");
                    let attn_hc = b.stage_hc(&format!("{lp}.attn_hyper_connection"))?;
                    let mlp_hc = b.stage_hc(&format!("{lp}.mlp_hyper_connection"))?;

                    let attn = if cfg.layer_is_linear[i] {
                        let ap = format!("{lp}.linear_attn");
                        Qwen4AttnWeights::Linear {
                            in_proj_qkv: b.stage_q4(&format!("{ap}.in_proj_qkv"))?,
                            in_proj_z: b.stage_q4(&format!("{ap}.in_proj_z"))?,
                            in_proj_a_fp16: b.stage_q4_dequant_f16(&format!("{ap}.in_proj_a"))?,
                            in_proj_b_fp16: b.stage_q4_dequant_f16(&format!("{ap}.in_proj_b"))?,
                            conv_w: b.stage_f32_tensor(&format!("{ap}.conv1d.weight"), false)?,
                            a_log: b.stage_f32_tensor(&format!("{ap}.A_log"), false)?,
                            dt_bias: b.stage_f32_tensor(&format!("{ap}.dt_bias"), false)?,
                            norm_w: b.stage_f32_tensor(&format!("{ap}.norm.weight"), false)?,
                            out_proj: b.stage_q4(&format!("{ap}.out_proj"))?,
                        }
                    } else {
                        let ap = format!("{lp}.self_attn");
                        Qwen4AttnWeights::Full {
                            q_proj: b.stage_q4(&format!("{ap}.q_proj"))?,
                            k_proj: b.stage_q4(&format!("{ap}.k_proj"))?,
                            v_proj: b.stage_q4(&format!("{ap}.v_proj"))?,
                            idx_qk_proj: b.stage_q4(&format!("{ap}.indexer.index_qk_proj"))?,
                            q_norm: b.stage_f32_tensor(&format!("{ap}.q_norm.weight"), b.loader.fold_one)?,
                            k_norm: b.stage_f32_tensor(&format!("{ap}.k_norm.weight"), b.loader.fold_one)?,
                            idx_q_norm: b.stage_f32_tensor(&format!("{ap}.indexer.q_layernorm.weight"), b.loader.fold_one)?,
                            idx_k_norm: b.stage_f32_tensor(&format!("{ap}.indexer.k_layernorm.weight"), b.loader.fold_one)?,
                            o_proj: b.stage_q4(&format!("{ap}.o_proj"))?,
                        }
                    };

                    let router_fp16 = b.stage_router_fp16(&lp)?;
                    let sw_gate_up = b.stage_q4_gate_up(
                        &format!("{lp}.mlp.switch_mlp.gate_proj"),
                        &format!("{lp}.mlp.switch_mlp.up_proj"),
                    )?;
                    let sw_down = b.stage_q4(&format!("{lp}.mlp.switch_mlp.down_proj"))?;
                    let sh_gate_up = b.stage_q4_gate_up(
                        &format!("{lp}.mlp.shared_expert.gate_proj"),
                        &format!("{lp}.mlp.shared_expert.up_proj"),
                    )?;
                    let sh_down = b.stage_q4(&format!("{lp}.mlp.shared_expert.down_proj"))?;

                    let ple = if cfg.ple_layer_indices.contains(&i) {
                        let pp = format!("{lp}.ple");
                        Some(PleLayerWeights {
                            key_proj: b.stage_q4(&format!("{pp}.key_proj"))?,
                            val_proj: b.stage_q4(&format!("{pp}.value_proj"))?,
                            norm_key: b.stage_f32_tensor(&format!("{pp}.norm_key.weight"), b.loader.fold_one)?,
                            norm_qry: b.stage_f32_tensor(&format!("{pp}.norm_query.weight"), b.loader.fold_one)?,
                            norm_conv: b.stage_f32_tensor(&format!("{pp}.norm_conv.weight"), b.loader.fold_one)?,
                            conv_w: b.stage_f32_tensor(&format!("{pp}.conv1d.weight"), false)?,
                        })
                    } else {
                        None
                    };

                    out.push(Qwen4LayerWeights {
                        attn_hc,
                        mlp_hc,
                        attn,
                        router_fp16,
                        sw_gate_up,
                        sw_down,
                        sh_gate_up,
                        sh_down,
                        ple,
                    });
                }
                Ok(out)
            })?;

            let base = loader.private_buffers.last().unwrap().gpuAddress();
            for mut lw in rel_chunk {
                lw.attn_hc = rebase_hc(lw.attn_hc, base);
                lw.mlp_hc = rebase_hc(lw.mlp_hc, base);
                lw.attn = match lw.attn {
                    Qwen4AttnWeights::Linear {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a_fp16,
                        in_proj_b_fp16,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    } => Qwen4AttnWeights::Linear {
                        in_proj_qkv: rebase_qw(in_proj_qkv, base),
                        in_proj_z: rebase_qw(in_proj_z, base),
                        in_proj_a_fp16: in_proj_a_fp16 + base,
                        in_proj_b_fp16: in_proj_b_fp16 + base,
                        conv_w: conv_w + base,
                        a_log: a_log + base,
                        dt_bias: dt_bias + base,
                        norm_w: norm_w + base,
                        out_proj: rebase_qw(out_proj, base),
                    },
                    Qwen4AttnWeights::Full {
                        q_proj,
                        k_proj,
                        v_proj,
                        idx_qk_proj,
                        q_norm,
                        k_norm,
                        idx_q_norm,
                        idx_k_norm,
                        o_proj,
                    } => Qwen4AttnWeights::Full {
                        q_proj: rebase_qw(q_proj, base),
                        k_proj: rebase_qw(k_proj, base),
                        v_proj: rebase_qw(v_proj, base),
                        idx_qk_proj: rebase_qw(idx_qk_proj, base),
                        q_norm: q_norm + base,
                        k_norm: k_norm + base,
                        idx_q_norm: idx_q_norm + base,
                        idx_k_norm: idx_k_norm + base,
                        o_proj: rebase_qw(o_proj, base),
                    },
                };
                lw.router_fp16 += base;
                lw.sw_gate_up = rebase_qw(lw.sw_gate_up, base);
                lw.sw_down = rebase_qw(lw.sw_down, base);
                lw.sh_gate_up = rebase_qw(lw.sh_gate_up, base);
                lw.sh_down = rebase_qw(lw.sh_down, base);
                if let Some(ref mut p) = lw.ple {
                    p.key_proj = rebase_qw(p.key_proj, base);
                    p.val_proj = rebase_qw(p.val_proj, base);
                    p.norm_key += base;
                    p.norm_qry += base;
                    p.norm_conv += base;
                    p.conv_w += base;
                }
                layers.push(lw);
            }
        }

        let load_seconds = t0.elapsed().as_secs_f64();
        Ok((
            Self {
                _private_buffers: loader.private_buffers,
                total_weight_bytes: loader.total_weight_bytes,
                load_seconds,
                embed_tokens,
                final_hc,
                lm_head,
                layers,
            },
            ple_reader,
        ))
    }
}

// ============================================================================
// GPU Structs Matching shaders/qwen4.metal 1:1
// ============================================================================
#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen4LayerDesc {
    is_linear: u32,
    has_ple: u32,
    _pad0: u32,
    _pad1: u32,

    attn_hc_norm: u64,
    attn_hc_down: u64,
    attn_hc_up: u64,

    mlp_hc_norm: u64,
    mlp_hc_down: u64,
    mlp_hc_up: u64,

    in0_p: u64,
    in1_p: u64,
    in2_p: u64,
    in3_p: u64,
    out_p: u64,

    aux0: u64,
    aux1: u64,
    aux2: u64,
    aux3: u64,

    state0: u64,
    state1: u64,
    state2: u64,
    state3: u64,

    router_fp16: u64,
    sw_gate_up_p: u64,
    sw_down_p: u64,
    sh_gate_up_p: u64,
    sh_down_p: u64,

    ple_key_p: u64,
    ple_val_p: u64,
    ple_norm_key: u64,
    ple_norm_qry: u64,
    ple_norm_conv: u64,
    ple_conv_w: u64,
    ple_conv_state: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen4ScratchDesc {
    embed_p: u64,
    final_hc_norm: u64,
    final_hc_down: u64,
    final_hc_up: u64,

    hidden_hc: u64,
    hc_normed: u64,
    hc_scaled: u64,
    hc_gsum: u64,
    hc_down_out: u64,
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
    attn_half: u64,
    attn_gsum: u64,

    router_logits: u64,
    shared_logit: u64,
    inter: u64,

    final_scaled: u64,
    final_gsum: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen4RunArgs {
    token_id: u32,
    pos: u32,
    max_seq: u32,
    num_layers: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4LmArgs {
    vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BatchArgs {
    b: u32,
    m: u32,
    k: u32,
    pos0: u32,
    max_seq: u32,
    eps: f32,
    add_residual: u32,
    _pad: u32,
}

struct PersistentBufs {
    hidden_hc: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_normed: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_down_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_inject: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_emb: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_key_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    qkv: Retained<ProtocolObject<dyn MTLBuffer>>,
    z: Retained<ProtocolObject<dyn MTLBuffer>>,
    a_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    idx_qk: Retained<ProtocolObject<dyn MTLBuffer>>,
    idx_q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    qsa_blocks: Retained<ProtocolObject<dyn MTLBuffer>>,
    qsa_scores: Retained<ProtocolObject<dyn MTLBuffer>>,
    q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    head_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    head_sq4: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    shared_logit: Retained<ProtocolObject<dyn MTLBuffer>>,
    inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    final_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    final_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    part_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    part_idx: Retained<ProtocolObject<dyn MTLBuffer>>,
    out_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    out_idx: Retained<ProtocolObject<dyn MTLBuffer>>,
    grid_bar: Retained<ProtocolObject<dyn MTLBuffer>>,
    layer_descs: Retained<ProtocolObject<dyn MTLBuffer>>,
    scratch_desc: Retained<ProtocolObject<dyn MTLBuffer>>,
    run_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    lm_args: Retained<ProtocolObject<dyn MTLBuffer>>,
}

struct PrefillBufs {
    tokens: Retained<ProtocolObject<dyn MTLBuffer>>,
    hidden_hc: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_normed: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_down: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_w_low: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_w_up: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_inject: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_emb: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_key_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    qkv: Retained<ProtocolObject<dyn MTLBuffer>>,
    qkv_conv: Retained<ProtocolObject<dyn MTLBuffer>>,
    z: Retained<ProtocolObject<dyn MTLBuffer>>,
    a_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    idx_qk: Retained<ProtocolObject<dyn MTLBuffer>>,
    q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    block_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    router_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    top_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    top_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    exp_counts: Retained<ProtocolObject<dyn MTLBuffer>>,
    exp_offsets: Retained<ProtocolObject<dyn MTLBuffer>>,
    bucket_tok: Retained<ProtocolObject<dyn MTLBuffer>>,
    bucket_slot: Retained<ProtocolObject<dyn MTLBuffer>>,
    inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    down_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_ring: Retained<ProtocolObject<dyn MTLBuffer>>,
}

// ============================================================================
// Native Metal 4 Qwen4-35B-A3B Engine
// ============================================================================
pub struct Qwen4Engine {
    pub ctx: Metal4Context,
    pub cfg: Qwen4Config,
    weights: Qwen4Weights,
    ple_reader: Option<PleNgramReader>,
    pub max_seq: usize,
    pub pos: u32,
    pub last_ple_ms: f64,
    pub last_gpu_ms: f64,

    // Persistent states
    dn_conv_states: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, // 30 x [8192 * 4] f32
    dn_rec_states: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,  // 30 x [32 * 128 * 128] f32
    kv_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,    // 10 x [2 * max_seq * 256] f16
    kv_v_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,    // 10 x [2 * max_seq * 256] f16
    idx_raw_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, // 10 x [max_seq * 128] f16
    idx_blk_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, // 10 x [(max_seq/4) * 128] f16
    ple_conv_state: Retained<ProtocolObject<dyn MTLBuffer>>,      // [8192 * 9] f32

    sc: PersistentBufs,
    pf: PrefillBufs,

    // Pipelines
    p_persistent: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_head: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_embed_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fp16_gemm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_hc_norm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_hc_silu_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_hc_comb_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_hc_inj_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_ple_apply_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_dn_conv_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_dn_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_dn_norm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_qk_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_idx_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_attn_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_route_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_bucket_build: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_gu_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_dn_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_reduce_inj: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_prescale_row: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Qwen4Engine {
    pub fn new(
        mut ctx: Metal4Context,
        model_dir: &Path,
        cfg: Qwen4Config,
        max_seq: usize,
    ) -> Result<Self, String> {
        let max_seq = (max_seq.max(256) + 3) & !3;
        let (weights, ple_reader) = Qwen4Weights::load(&mut ctx, model_dir, &cfg)?;

        let shader_src = format!("{}{}", cfg.shader_header(), QWEN4_SHADER);
        let lib = ctx.compile_library(&shader_src)?;

        let p_persistent = ctx.make_pipeline(&lib, "qwen4_persistent_step", true, None)?;
        let p_lm_head = ctx.make_pipeline(&lib, "q4_lm_head_argmax", false, None)?;
        let p_argmax = ctx.make_pipeline(&lib, "q4_argmax_final_256", false, None)?;
        let p_embed_batch = ctx.make_pipeline(&lib, "q4_embed_batch", false, None)?;
        let p_gemm_mma = ctx.make_pipeline(&lib, "q4_gemm_mma", false, None)?;
        let p_fp16_gemm = ctx.make_pipeline(&lib, "q4_fp16_gemm_batch", false, None)?;
        let p_hc_norm_batch = ctx.make_pipeline(&lib, "q4_hc_norm_batch", false, None)?;
        let p_hc_silu_batch = ctx.make_pipeline(&lib, "q4_hc_silu_inject_batch", false, None)?;
        let p_hc_comb_batch = ctx.make_pipeline(&lib, "q4_hc_combine_batch", false, None)?;
        let p_hc_inj_batch = ctx.make_pipeline(&lib, "q4_hc_inject_add_batch", false, None)?;
        let p_ple_apply_batch = ctx.make_pipeline(&lib, "q4_ple_apply_batch", false, None)?;
        let p_dn_conv_batch = ctx.make_pipeline(&lib, "q4_deltanet_conv_batch", false, None)?;
        let p_dn_batch = ctx.make_pipeline(&lib, "q4_deltanet_batch", false, None)?;
        let p_dn_norm_batch = ctx.make_pipeline(&lib, "q4_deltanet_norm_batch", false, None)?;
        let p_fa_qk_batch = ctx.make_pipeline(&lib, "q4_fa_qk_rope_batch", false, None)?;
        let p_fa_idx_batch = ctx.make_pipeline(&lib, "q4_fa_idx_cache_batch", false, None)?;
        let p_fa_attn_batch = ctx.make_pipeline(&lib, "q4_fa_attn_batch", false, None)?;
        let p_moe_route_batch = ctx.make_pipeline(&lib, "q4_moe_route_batch", false, None)?;
        let p_moe_bucket_build = ctx.make_pipeline(&lib, "q4_moe_bucket_build", false, None)?;
        let p_moe_gu_mma = ctx.make_pipeline(&lib, "q4_moe_gate_up_bucket_mma", false, None)?;
        let p_moe_dn_mma = ctx.make_pipeline(&lib, "q4_moe_down_bucket_mma", false, None)?;
        let p_moe_reduce_inj = ctx.make_pipeline(&lib, "q4_moe_reduce_inject_batch", false, None)?;
        let p_prescale_row = ctx.make_pipeline(&lib, "q4_prescale_row", false, None)?;

        let mut dn_conv_states = Vec::with_capacity(cfg.num_linear_layers);
        let mut dn_rec_states = Vec::with_capacity(cfg.num_linear_layers);
        let mut kv_k_caches = Vec::with_capacity(cfg.num_full_layers);
        let mut kv_v_caches = Vec::with_capacity(cfg.num_full_layers);
        let mut idx_raw_k_caches = Vec::with_capacity(cfg.num_full_layers);
        let mut idx_blk_k_caches = Vec::with_capacity(cfg.num_full_layers);

        for _ in 0..cfg.num_linear_layers {
            dn_conv_states.push(ctx.alloc_shared(8192 * 4 * 4)?);
            dn_rec_states.push(ctx.alloc_shared(32 * 128 * 128 * 4)?);
        }
        for _ in 0..cfg.num_full_layers {
            kv_k_caches.push(ctx.alloc_shared(2 * max_seq * 256 * 2)?);
            kv_v_caches.push(ctx.alloc_shared(2 * max_seq * 256 * 2)?);
            idx_raw_k_caches.push(ctx.alloc_shared(max_seq * 128 * 2)?);
            idx_blk_k_caches.push(ctx.alloc_shared((max_seq / 4) * 128 * 2)?);
        }
        let ple_conv_state = ctx.alloc_shared(HC_DIM * 9 * 4)?;

        let sc = PersistentBufs {
            hidden_hc: ctx.alloc_shared(HC_DIM * 4)?,
            hc_normed: ctx.alloc_shared(HC_DIM * 4)?,
            hc_scaled: ctx.alloc_shared(HC_DIM * 4)?,
            hc_gsum: ctx.alloc_shared(128 * 4)?,
            hc_down_out: ctx.alloc_shared(4 * 260 * 4)?,
            hc_inject: ctx.alloc_shared(64)?,
            x_in: ctx.alloc_shared(HIDDEN_SIZE * 4)?,
            ple_emb: ctx.alloc_shared(HIDDEN_SIZE * 4)?,
            ple_key_raw: ctx.alloc_shared(HC_DIM * 4)?,
            ple_val: ctx.alloc_shared(HIDDEN_SIZE * 4)?,
            qkv: ctx.alloc_shared(8192 * 4)?,
            z: ctx.alloc_shared(4096 * 4)?,
            a_in: ctx.alloc_shared(64 * 4)?,
            b_in: ctx.alloc_shared(64 * 4)?,
            k_tmp: ctx.alloc_shared(512 * 4)?,
            v_tmp: ctx.alloc_shared(512 * 4)?,
            idx_qk: ctx.alloc_shared(640 * 4)?,
            idx_q_rope: ctx.alloc_shared(512 * 4)?,
            qsa_blocks: ctx.alloc_shared(520 * 4)?,
            qsa_scores: ctx.alloc_shared((max_seq / 4).max(64) * 4)?,
            q_rope: ctx.alloc_shared(4096 * 4)?,
            head_out: ctx.alloc_shared(4096 * 4)?,
            head_sq4: ctx.alloc_shared(64 * 4)?,
            attn_half: ctx.alloc_shared(4096 * 2)?,
            attn_gsum: ctx.alloc_shared(64 * 4)?,
            router_logits: ctx.alloc_shared(256 * 4)?,
            shared_logit: ctx.alloc_shared(64)?,
            inter: ctx.alloc_shared(4608 * 2)?,
            final_scaled: ctx.alloc_shared(HIDDEN_SIZE * 4)?,
            final_gsum: ctx.alloc_shared(32 * 4)?,
            logits: ctx.alloc_shared(cfg.vocab_size * 4)?,
            part_val: ctx.alloc_shared(256 * 4)?,
            part_idx: ctx.alloc_shared(256 * 4)?,
            out_val: ctx.alloc_shared(64)?,
            out_idx: ctx.alloc_shared(64)?,
            grid_bar: ctx.alloc_shared(64)?,
            layer_descs: ctx.alloc_shared(cfg.num_layers * std::mem::size_of::<Qwen4LayerDesc>())?,
            scratch_desc: ctx.alloc_shared(std::mem::size_of::<Qwen4ScratchDesc>())?,
            run_args: ctx.alloc_shared(64)?,
            lm_args: ctx.alloc_shared(64)?,
        };

        let bmax = QWEN4_PREFILL_CHUNK;
        let pf = PrefillBufs {
            tokens: ctx.alloc_shared(bmax * 4)?,
            hidden_hc: ctx.alloc_shared(bmax * HC_DIM * 4)?,
            hc_normed: ctx.alloc_shared(bmax * HC_DIM * 4)?,
            hc_down: ctx.alloc_shared(bmax * 260 * 4)?,
            hc_w_low: ctx.alloc_shared(bmax * 256 * 4)?,
            hc_w_up: ctx.alloc_shared(bmax * HC_DIM * 4)?,
            hc_inject: ctx.alloc_shared(bmax * 4 * 4)?,
            x_in: ctx.alloc_shared(bmax * HIDDEN_SIZE * 4)?,
            ple_emb: ctx.alloc_shared(bmax * HIDDEN_SIZE * 4)?,
            ple_key_raw: ctx.alloc_shared(bmax * HC_DIM * 4)?,
            ple_val: ctx.alloc_shared(bmax * HIDDEN_SIZE * 4)?,
            qkv: ctx.alloc_shared(bmax * 8192 * 4)?,
            qkv_conv: ctx.alloc_shared(bmax * 8192 * 4)?,
            z: ctx.alloc_shared(bmax * 4096 * 4)?,
            a_in: ctx.alloc_shared(bmax * 32 * 4)?,
            b_in: ctx.alloc_shared(bmax * 32 * 4)?,
            k_tmp: ctx.alloc_shared(bmax * 512 * 4)?,
            v_tmp: ctx.alloc_shared(bmax * 512 * 4)?,
            idx_qk: ctx.alloc_shared(bmax * 640 * 4)?,
            q_rope: ctx.alloc_shared(bmax * 4096 * 4)?,
            attn_out: ctx.alloc_shared(bmax * 4096 * 4)?,
            block_out: ctx.alloc_shared(bmax * HIDDEN_SIZE * 4)?,
            router_out: ctx.alloc_shared(bmax * 257 * 4)?,
            top_ids: ctx.alloc_shared(bmax * 8 * 4)?,
            top_w: ctx.alloc_shared(bmax * 9 * 4)?,
            exp_counts: ctx.alloc_shared(256 * 4)?,
            exp_offsets: ctx.alloc_shared(256 * 4)?,
            bucket_tok: ctx.alloc_shared(bmax * 8 * 4)?,
            bucket_slot: ctx.alloc_shared(bmax * 8 * 4)?,
            inter: ctx.alloc_shared(bmax * 9 * 512 * 4)?,
            down_tmp: ctx.alloc_shared(bmax * 9 * 2048 * 4)?,
            args_ring: ctx.alloc_shared(2048 * 64)?,
        };

        // Commit all shared state/scratch buffers to residency set (critical for GPU pointer access!)
        ctx.residency_set.commit();

        // Populate layer descriptors + scratch descriptor
        {
            let descs = buf_slice_mut::<Qwen4LayerDesc>(&sc.layer_descs, cfg.num_layers);
            let mut lin_i = 0usize;
            let mut full_i = 0usize;
            for (i, lw) in weights.layers.iter().enumerate() {
                let (is_linear, in0, in1, in2, in3, out_p, aux0, aux1, aux2, aux3, s0, s1, s2, s3) =
                    match lw.attn {
                        Qwen4AttnWeights::Linear {
                            in_proj_qkv,
                            in_proj_z,
                            in_proj_a_fp16,
                            in_proj_b_fp16,
                            conv_w,
                            a_log,
                            dt_bias,
                            norm_w,
                            out_proj,
                        } => {
                            let idx = lin_i;
                            lin_i += 1;
                            (
                                1u32,
                                in_proj_qkv.packed,
                                in_proj_z.packed,
                                in_proj_a_fp16,
                                in_proj_b_fp16,
                                out_proj.packed,
                                conv_w,
                                a_log,
                                dt_bias,
                                norm_w,
                                dn_conv_states[idx].gpuAddress(),
                                dn_rec_states[idx].gpuAddress(),
                                0u64,
                                0u64,
                            )
                        }
                        Qwen4AttnWeights::Full {
                            q_proj,
                            k_proj,
                            v_proj,
                            idx_qk_proj,
                            q_norm,
                            k_norm,
                            idx_q_norm,
                            idx_k_norm,
                            o_proj,
                        } => {
                            let idx = full_i;
                            full_i += 1;
                            (
                                0u32,
                                q_proj.packed,
                                k_proj.packed,
                                v_proj.packed,
                                idx_qk_proj.packed,
                                o_proj.packed,
                                q_norm,
                                k_norm,
                                idx_q_norm,
                                idx_k_norm,
                                kv_k_caches[idx].gpuAddress(),
                                kv_v_caches[idx].gpuAddress(),
                                idx_raw_k_caches[idx].gpuAddress(),
                                idx_blk_k_caches[idx].gpuAddress(),
                            )
                        }
                    };
                let (has_ple, p_key, p_val, p_nk, p_nq, p_nc, p_cw, p_cs) =
                    if let Some(p) = lw.ple {
                        (
                            1u32,
                            p.key_proj.packed,
                            p.val_proj.packed,
                            p.norm_key,
                            p.norm_qry,
                            p.norm_conv,
                            p.conv_w,
                            ple_conv_state.gpuAddress(),
                        )
                    } else {
                        (0u32, 0, 0, 0, 0, 0, 0, 0)
                    };
                descs[i] = Qwen4LayerDesc {
                    is_linear,
                    has_ple,
                    _pad0: 0,
                    _pad1: 0,
                    attn_hc_norm: lw.attn_hc.hc_norm,
                    attn_hc_down: lw.attn_hc.down.packed,
                    attn_hc_up: lw.attn_hc.up.packed,
                    mlp_hc_norm: lw.mlp_hc.hc_norm,
                    mlp_hc_down: lw.mlp_hc.down.packed,
                    mlp_hc_up: lw.mlp_hc.up.packed,
                    in0_p: in0,
                    in1_p: in1,
                    in2_p: in2,
                    in3_p: in3,
                    out_p,
                    aux0,
                    aux1,
                    aux2,
                    aux3,
                    state0: s0,
                    state1: s1,
                    state2: s2,
                    state3: s3,
                    router_fp16: lw.router_fp16,
                    sw_gate_up_p: lw.sw_gate_up.packed,
                    sw_down_p: lw.sw_down.packed,
                    sh_gate_up_p: lw.sh_gate_up.packed,
                    sh_down_p: lw.sh_down.packed,
                    ple_key_p: p_key,
                    ple_val_p: p_val,
                    ple_norm_key: p_nk,
                    ple_norm_qry: p_nq,
                    ple_norm_conv: p_nc,
                    ple_conv_w: p_cw,
                    ple_conv_state: p_cs,
                };
            }

            buf_slice_mut::<Qwen4ScratchDesc>(&sc.scratch_desc, 1)[0] = Qwen4ScratchDesc {
                embed_p: weights.embed_tokens.packed,
                final_hc_norm: weights.final_hc.hc_norm,
                final_hc_down: weights.final_hc.down.packed,
                final_hc_up: weights.final_hc.up.packed,
                hidden_hc: sc.hidden_hc.gpuAddress(),
                hc_normed: sc.hc_normed.gpuAddress(),
                hc_scaled: sc.hc_scaled.gpuAddress(),
                hc_gsum: sc.hc_gsum.gpuAddress(),
                hc_down_out: sc.hc_down_out.gpuAddress(),
                hc_inject: sc.hc_inject.gpuAddress(),
                x_in: sc.x_in.gpuAddress(),
                ple_emb: sc.ple_emb.gpuAddress(),
                ple_key_raw: sc.ple_key_raw.gpuAddress(),
                ple_val: sc.ple_val.gpuAddress(),
                qkv: sc.qkv.gpuAddress(),
                z: sc.z.gpuAddress(),
                a_in: sc.a_in.gpuAddress(),
                b_in: sc.b_in.gpuAddress(),
                k_tmp: sc.k_tmp.gpuAddress(),
                v_tmp: sc.v_tmp.gpuAddress(),
                idx_qk: sc.idx_qk.gpuAddress(),
                idx_q_rope: sc.idx_q_rope.gpuAddress(),
                qsa_blocks: sc.qsa_blocks.gpuAddress(),
                qsa_scores: sc.qsa_scores.gpuAddress(),
                q_rope: sc.q_rope.gpuAddress(),
                head_out: sc.head_out.gpuAddress(),
                head_sq4: sc.head_sq4.gpuAddress(),
                attn_half: sc.attn_half.gpuAddress(),
                attn_gsum: sc.attn_gsum.gpuAddress(),
                router_logits: sc.router_logits.gpuAddress(),
                shared_logit: sc.shared_logit.gpuAddress(),
                inter: sc.inter.gpuAddress(),
                final_scaled: sc.final_scaled.gpuAddress(),
                final_gsum: sc.final_gsum.gpuAddress(),
            };

            buf_slice_mut::<Q4LmArgs>(&sc.lm_args, 1)[0] = Q4LmArgs {
                vocab_size: cfg.vocab_size as u32,
            };
        }

        let mut eng = Self {
            ctx,
            cfg,
            weights,
            ple_reader,
            max_seq,
            pos: 0,
            last_ple_ms: 0.0,
            last_gpu_ms: 0.0,
            dn_conv_states,
            dn_rec_states,
            kv_k_caches,
            kv_v_caches,
            idx_raw_k_caches,
            idx_blk_k_caches,
            ple_conv_state,
            sc,
            pf,
            p_persistent,
            p_lm_head,
            p_argmax,
            p_embed_batch,
            p_gemm_mma,
            p_fp16_gemm,
            p_hc_norm_batch,
            p_hc_silu_batch,
            p_hc_comb_batch,
            p_hc_inj_batch,
            p_ple_apply_batch,
            p_dn_conv_batch,
            p_dn_batch,
            p_dn_norm_batch,
            p_fa_qk_batch,
            p_fa_idx_batch,
            p_fa_attn_batch,
            p_moe_route_batch,
            p_moe_bucket_build,
            p_moe_gu_mma,
            p_moe_dn_mma,
            p_moe_reduce_inj,
            p_prescale_row,
        };
        eng.reset_state();
        Ok(eng)
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.weights.total_weight_bytes
    }

    pub fn load_seconds(&self) -> f64 {
        self.weights.load_seconds
    }

    pub fn logits_slice(&self) -> &[f32] {
        buf_slice::<f32>(&self.sc.logits, self.cfg.vocab_size)
    }

    pub fn reset_state(&mut self) {
        self.pos = 0;
        if let Some(ref mut pr) = self.ple_reader {
            pr.reset();
        }
        let zero_buf = |b: &Retained<ProtocolObject<dyn MTLBuffer>>| unsafe {
            std::ptr::write_bytes(b.contents().as_ptr() as *mut u8, 0, b.length());
        };
        for b in &self.dn_conv_states { zero_buf(b); }
        for b in &self.dn_rec_states { zero_buf(b); }
        for b in &self.kv_k_caches { zero_buf(b); }
        for b in &self.kv_v_caches { zero_buf(b); }
        for b in &self.idx_raw_k_caches { zero_buf(b); }
        for b in &self.idx_blk_k_caches { zero_buf(b); }
        zero_buf(&self.ple_conv_state);
    }

    pub fn snapshot_state(&self, tokens: Vec<u32>) -> StateSnapshot {
        // Pack DeltaNet + PLE + QSA caches into StateSnapshot for exact prefix caching!
        let pos = self.pos as usize;
        let mut dn_conv = Vec::with_capacity(self.dn_conv_states.len() + 2);
        for b in &self.dn_conv_states {
            dn_conv.push(buf_slice::<u8>(b, b.length()).to_vec());
        }
        // Extra slot 0: ple_conv_state
        dn_conv.push(buf_slice::<u8>(&self.ple_conv_state, self.ple_conv_state.length()).to_vec());
        // Extra slot 1: ple n-gram history (u32 LE)
        let mut hist_bytes = Vec::new();
        if let Some(ref pr) = self.ple_reader {
            for &t in &pr.history {
                hist_bytes.extend_from_slice(&t.to_le_bytes());
            }
        }
        dn_conv.push(hist_bytes);

        let mut dn_rec = Vec::with_capacity(self.dn_rec_states.len() + self.idx_raw_k_caches.len() * 2);
        for b in &self.dn_rec_states {
            dn_rec.push(buf_slice::<u8>(b, b.length()).to_vec());
        }
        for b in &self.idx_raw_k_caches {
            dn_rec.push(buf_slice::<u8>(b, pos * 128 * 2).to_vec());
        }
        let blks = pos / self.cfg.indexer_compress_ratio;
        for b in &self.idx_blk_k_caches {
            dn_rec.push(buf_slice::<u8>(b, blks * 128 * 2).to_vec());
        }

        let head_copy = pos * 256 * 2;
        let head_stride = self.max_seq * 256 * 2;
        let mut kv_k = Vec::with_capacity(self.kv_k_caches.len());
        let mut kv_v = Vec::with_capacity(self.kv_v_caches.len());
        for (bk, bv) in self.kv_k_caches.iter().zip(self.kv_v_caches.iter()) {
            let mut kc = vec![0u8; 2 * head_copy];
            let mut vc = vec![0u8; 2 * head_copy];
            if head_copy > 0 {
                unsafe {
                    let ks = bk.contents().as_ptr() as *const u8;
                    let vs = bv.contents().as_ptr() as *const u8;
                    for h in 0..2 {
                        std::ptr::copy_nonoverlapping(ks.add(h * head_stride), kc.as_mut_ptr().add(h * head_copy), head_copy);
                        std::ptr::copy_nonoverlapping(vs.add(h * head_stride), vc.as_mut_ptr().add(h * head_copy), head_copy);
                    }
                }
            }
            kv_k.push(kc);
            kv_v.push(vc);
        }
        StateSnapshot::new_qwen4(tokens, pos, dn_conv, dn_rec, kv_k, kv_v)
    }

    pub fn restore_state(&mut self, snap: &StateSnapshot) {
        let pos = snap.kv_len();
        self.pos = pos as u32;
        let (dn_conv, dn_rec) = snap.dn_slices();
        let n_lin = self.dn_conv_states.len();
        for i in 0..n_lin {
            if let Some(src) = dn_conv.get(i) {
                buf_slice_mut::<u8>(&self.dn_conv_states[i], src.len()).copy_from_slice(src);
            }
            if let Some(src) = dn_rec.get(i) {
                buf_slice_mut::<u8>(&self.dn_rec_states[i], src.len()).copy_from_slice(src);
            }
        }
        if let Some(ple_c) = dn_conv.get(n_lin) {
            buf_slice_mut::<u8>(&self.ple_conv_state, ple_c.len()).copy_from_slice(ple_c);
        }
        if let Some(hist_b) = dn_conv.get(n_lin + 1) {
            if let Some(ref mut pr) = self.ple_reader {
                for (j, ch) in hist_b.chunks_exact(4).enumerate() {
                    if j < pr.history.len() {
                        pr.history[j] = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    }
                }
            }
        }
        let n_full = self.idx_raw_k_caches.len();
        for i in 0..n_full {
            if let Some(raw_k) = dn_rec.get(n_lin + i) {
                if !raw_k.is_empty() {
                    buf_slice_mut::<u8>(&self.idx_raw_k_caches[i], raw_k.len()).copy_from_slice(raw_k);
                }
            }
            if let Some(blk_k) = dn_rec.get(n_lin + n_full + i) {
                if !blk_k.is_empty() {
                    buf_slice_mut::<u8>(&self.idx_blk_k_caches[i], blk_k.len()).copy_from_slice(blk_k);
                }
            }
        }
        let head_copy = pos * 256 * 2;
        let head_stride = self.max_seq * 256 * 2;
        for (i, (ks, vs)) in snap.kv_slices().enumerate() {
            if head_copy > 0 && i < self.kv_k_caches.len() {
                unsafe {
                    let kd = self.kv_k_caches[i].contents().as_ptr() as *mut u8;
                    let vd = self.kv_v_caches[i].contents().as_ptr() as *mut u8;
                    for h in 0..2 {
                        std::ptr::copy_nonoverlapping(ks.as_ptr().add(h * head_copy), kd.add(h * head_stride), head_copy);
                        std::ptr::copy_nonoverlapping(vs.as_ptr().add(h * head_copy), vd.add(h * head_stride), head_copy);
                    }
                }
            }
        }
    }

    /// Single-dispatch persistent Metal 4 B=1 decode step!
    pub fn step_decode(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        if self.pos as usize >= self.max_seq {
            return Err(format!("Qwen4 max_seq {} exceeded", self.max_seq));
        }
        // 1. Zero-copy mmap PLE n-gram lookup (~2 us hot, measures page faults when cold!)
        let t_ple = Instant::now();
        if let Some(ref mut pr) = self.ple_reader {
            let dst = buf_slice_mut::<f32>(&self.sc.ple_emb, HIDDEN_SIZE);
            pr.lookup_and_advance(&[token_id], dst);
        }
        self.last_ple_ms = t_ple.elapsed().as_secs_f64() * 1000.0;
        let t_gpu = Instant::now();

        // Zero grid barrier & write run args
        unsafe {
            std::ptr::write_bytes(self.sc.grid_bar.contents().as_ptr() as *mut u8, 0, 64);
        }
        buf_slice_mut::<Qwen4RunArgs>(&self.sc.run_args, 1)[0] = Qwen4RunArgs {
            token_id,
            pos: self.pos,
            max_seq: self.max_seq as u32,
            num_layers: self.cfg.num_layers as u32,
            eps: self.cfg.rms_norm_eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("qwen4 decode encoder failed")?;

        // Dispatch 1: ALL 40 layers + PLE + 81 Hyper-Connections + DeltaNet + QSA FullAttn + MoE in ONE persistent kernel!
        // persistent_tgs must be a multiple of 4 for stream-local HC parallelism!
        let dispatch_tgs = (self.ctx.persistent_tgs & !3).max(16);
        enc.setComputePipelineState(&self.p_persistent);
        self.ctx.bind_buf(&self.sc.layer_descs, 0, 0);
        self.ctx.bind_buf(&self.sc.scratch_desc, 0, 1);
        self.ctx.bind_buf(&self.sc.grid_bar, 0, 2);
        self.ctx.bind_buf(&self.sc.run_args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(dispatch_tgs, 1, 1),
            mtl_size(256, 1, 1),
        );
        self.ctx.barrier_dispatch(&enc);

        // Dispatch 2: LM Head + partial argmax (256 TGs)
        enc.setComputePipelineState(&self.p_lm_head);
        self.ctx.bind_addr(self.weights.lm_head.packed, 0);
        self.ctx.bind_buf(&self.sc.final_scaled, 0, 1);
        self.ctx.bind_buf(&self.sc.final_gsum, 0, 2);
        self.ctx.bind_buf(&self.sc.logits, 0, 3);
        self.ctx.bind_buf(&self.sc.part_val, 0, 4);
        self.ctx.bind_buf(&self.sc.part_idx, 0, 5);
        self.ctx.bind_buf(&self.sc.lm_args, 0, 6);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // Dispatch 3: Final argmax
        enc.setComputePipelineState(&self.p_argmax);
        self.ctx.bind_buf(&self.sc.part_val, 0, 0);
        self.ctx.bind_buf(&self.sc.part_idx, 0, 1);
        self.ctx.bind_buf(&self.sc.out_val, 0, 2);
        self.ctx.bind_buf(&self.sc.out_idx, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        self.last_gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        self.pos += 1;
        let tok = buf_slice::<u32>(&self.sc.out_idx, 1)[0];
        let val = buf_slice::<f32>(&self.sc.out_val, 1)[0];
        Ok((tok, val))
    }

    /// Batched Hardware-MMA Prefill (`chunk <= 64`).
    pub fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<(u32, f32), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens called with empty slice".to_string());
        }
        if self.pos as usize + tokens.len() > self.max_seq {
            return Err(format!(
                "Qwen4 prefill {} + {} exceeds max_seq {}",
                self.pos,
                tokens.len(),
                self.max_seq
            ));
        }
        if tokens.len() == 1 && compute_logits {
            return self.step_decode(tokens[0]);
        }

        let mut last_res = (0u32, 0.0f32);
        let total_chunks = (tokens.len() + QWEN4_PREFILL_CHUNK - 1) / QWEN4_PREFILL_CHUNK;
        for (ci, chunk) in tokens.chunks(QWEN4_PREFILL_CHUNK).enumerate() {
            let is_last = ci + 1 == total_chunks;
            last_res = self.prefill_chunk(chunk, compute_logits && is_last)?;
        }
        Ok(last_res)
    }

    fn prefill_chunk(&mut self, chunk: &[u32], compute_logits: bool) -> Result<(u32, f32), String> {
        let b = chunk.len();
        let pos0 = self.pos;
        buf_slice_mut::<u32>(&self.pf.tokens, b).copy_from_slice(chunk);

        if let Some(ref mut pr) = self.ple_reader {
            let dst = buf_slice_mut::<f32>(&self.pf.ple_emb, b * HIDDEN_SIZE);
            pr.lookup_and_advance(chunk, dst);
        }

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("qwen4 prefill encoder failed")?;
        let args_ptr = self.pf.args_ring.contents().as_ptr() as *mut u8;
        let mut arg_slot = 0usize;

        let mut push_args = |m: u32, k: u32, p0: u32| -> u64 {
            let off = (arg_slot * 64) as u64;
            unsafe {
                *(args_ptr.add(arg_slot * 64) as *mut BatchArgs) = BatchArgs {
                    b: b as u32,
                    m,
                    k,
                    pos0: p0,
                    max_seq: self.max_seq as u32,
                    eps: self.cfg.rms_norm_eps,
                    add_residual: 0,
                    _pad: 0,
                };
            }
            arg_slot += 1;
            off
        };

        let ctx = &self.ctx;
        let mma_tgs_y = (b + 63) / 64;

        // 0. Embed B tokens -> pf.hidden_hc[B, 8192]
        {
            let a_off = push_args(HIDDEN_SIZE as u32, 0, pos0);
            enc.setComputePipelineState(&self.p_embed_batch);
            ctx.bind_addr(self.weights.embed_tokens.packed, 0);
            ctx.bind_buf(&self.pf.tokens, 0, 1);
            ctx.bind_buf(&self.pf.hidden_hc, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a_off, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);
        }

        let mut lin_i = 0usize;
        let mut full_i = 0usize;

        for lw in &self.weights.layers {
            // Optional PLE layer (layer == 1)
            if let Some(p) = lw.ple {
                // key_proj [8192, 2048] + val_proj [2048, 2048] via MMA GEMM
                {
                    let a1 = push_args(8192, 2048, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma);
                    ctx.bind_addr(p.key_proj.packed, 0);
                    ctx.bind_buf(&self.pf.ple_emb, 0, 1);
                    ctx.bind_buf(&self.pf.ple_key_raw, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a1, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let a2 = push_args(2048, 2048, pos0);
                    ctx.bind_addr(p.val_proj.packed, 0);
                    ctx.bind_buf(&self.pf.ple_emb, 0, 1);
                    ctx.bind_buf(&self.pf.ple_val, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a2, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2048 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
                {
                    let a3 = push_args(8192, 2048, pos0);
                    enc.setComputePipelineState(&self.p_ple_apply_batch);
                    ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                    ctx.bind_buf(&self.pf.ple_key_raw, 0, 1);
                    ctx.bind_buf(&self.pf.ple_val, 0, 2);
                    ctx.bind_addr(p.norm_key, 3);
                    ctx.bind_addr(p.norm_qry, 4);
                    ctx.bind_addr(p.norm_conv, 5);
                    ctx.bind_addr(p.conv_w, 6);
                    ctx.bind_buf(&self.ple_conv_state, 0, 7);
                    ctx.bind_buf(&self.pf.args_ring, a3, 8);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, 1, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
            }

            // Helper closure for Hyper-Connection on batch B -> pf.x_in[B, 2048] + pf.hc_inject[B, 4]
            macro_rules! encode_hc_batch {
                ($hc:expr, $out_rows:expr) => {{
                    let a1 = push_args(8192, 2048, pos0);
                    enc.setComputePipelineState(&self.p_hc_norm_batch);
                    ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                    ctx.bind_addr($hc.hc_norm, 1);
                    ctx.bind_buf(&self.pf.hc_normed, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a1, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    let a2 = push_args($out_rows, 8192, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma);
                    ctx.bind_addr($hc.down.packed, 0);
                    ctx.bind_buf(&self.pf.hc_normed, 0, 1);
                    ctx.bind_buf(&self.pf.hc_down, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a2, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size((($out_rows as usize) + 63) / 64, mma_tgs_y, 1),
                        mtl_size(256, 1, 1),
                    );
                    ctx.barrier_dispatch(&enc);

                    let a3 = push_args($out_rows, 256, pos0);
                    enc.setComputePipelineState(&self.p_hc_silu_batch);
                    ctx.bind_buf(&self.pf.hc_down, 0, 0);
                    ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
                    ctx.bind_buf(&self.pf.hc_inject, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a3, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    let a4 = push_args(8192, 256, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma);
                    ctx.bind_addr($hc.up.packed, 0);
                    ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
                    ctx.bind_buf(&self.pf.hc_w_up, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a4, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    let a5 = push_args(2048, 8192, pos0);
                    enc.setComputePipelineState(&self.p_hc_comb_batch);
                    ctx.bind_buf(&self.pf.hc_w_up, 0, 0);
                    ctx.bind_buf(&self.pf.hc_normed, 0, 1);
                    ctx.bind_buf(&self.pf.x_in, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a5, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }};
            }

            // 1. Attn Hyper-Connection
            encode_hc_batch!(lw.attn_hc, 260u32);

            // 2. Attention block -> pf.block_out[B, 2048]
            match lw.attn {
                Qwen4AttnWeights::Linear {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a_fp16,
                    in_proj_b_fp16,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj,
                } => {
                    let li = lin_i;
                    lin_i += 1;
                    // MMA QKV + Z
                    enc.setComputePipelineState(&self.p_gemm_mma);
                    let aq = push_args(8192, 2048, pos0);
                    ctx.bind_addr(in_proj_qkv.packed, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.qkv, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, aq, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let az = push_args(4096, 2048, pos0);
                    ctx.bind_addr(in_proj_z.packed, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.z, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, az, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4096 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    // FP16 in_proj_a + in_proj_b
                    enc.setComputePipelineState(&self.p_fp16_gemm);
                    let aa = push_args(32, 2048, pos0);
                    ctx.bind_addr(in_proj_a_fp16, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.a_in, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, aa, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, b, 1), mtl_size(32, 1, 1));

                    let ab = push_args(32, 2048, pos0);
                    ctx.bind_addr(in_proj_b_fp16, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.b_in, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ab, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, b, 1), mtl_size(32, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // Race-free DeltaNet causal conv1d + conv_state update
                    let acv = push_args(8192, 4, pos0);
                    enc.setComputePipelineState(&self.p_dn_conv_batch);
                    ctx.bind_buf(&self.pf.qkv, 0, 0);
                    ctx.bind_addr(conv_w, 1);
                    ctx.bind_buf(&self.dn_conv_states[li], 0, 2);
                    ctx.bind_buf(&self.pf.qkv_conv, 0, 3);
                    ctx.bind_buf(&self.pf.args_ring, acv, 4);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 256, 1, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // Race-free DeltaNet recurrence
                    let adn = push_args(4096, 2048, pos0);
                    enc.setComputePipelineState(&self.p_dn_batch);
                    ctx.bind_buf(&self.pf.qkv_conv, 0, 0);
                    ctx.bind_buf(&self.pf.a_in, 0, 1);
                    ctx.bind_buf(&self.pf.b_in, 0, 2);
                    ctx.bind_addr(a_log, 3);
                    ctx.bind_addr(dt_bias, 4);
                    ctx.bind_buf(&self.dn_rec_states[li], 0, 5);
                    ctx.bind_buf(&self.pf.attn_out, 0, 6);
                    ctx.bind_buf(&self.pf.args_ring, adn, 7);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, 1, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // Gated RMSNorm (sigmoid!)
                    let anorm = push_args(4096, 128, pos0);
                    enc.setComputePipelineState(&self.p_dn_norm_batch);
                    ctx.bind_buf(&self.pf.attn_out, 0, 0);
                    ctx.bind_buf(&self.pf.z, 0, 1);
                    ctx.bind_addr(norm_w, 2);
                    ctx.bind_buf(&self.pf.args_ring, anorm, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, b, 1), mtl_size(128, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // out_proj [2048, 4096]
                    let ao = push_args(2048, 4096, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma);
                    ctx.bind_addr(out_proj.packed, 0);
                    ctx.bind_buf(&self.pf.attn_out, 0, 1);
                    ctx.bind_buf(&self.pf.block_out, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ao, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2048 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
                Qwen4AttnWeights::Full {
                    q_proj,
                    k_proj,
                    v_proj,
                    idx_qk_proj,
                    q_norm,
                    k_norm,
                    idx_q_norm: _,
                    idx_k_norm,
                    o_proj,
                } => {
                    let fi = full_i;
                    full_i += 1;
                    enc.setComputePipelineState(&self.p_gemm_mma);
                    let aq = push_args(8192, 2048, pos0);
                    ctx.bind_addr(q_proj.packed, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.qkv, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, aq, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let ak = push_args(512, 2048, pos0);
                    ctx.bind_addr(k_proj.packed, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.k_tmp, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ak, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let av = push_args(512, 2048, pos0);
                    ctx.bind_addr(v_proj.packed, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.v_tmp, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, av, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let ai = push_args(640, 2048, pos0);
                    ctx.bind_addr(idx_qk_proj.packed, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.idx_qk, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ai, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(640 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // QK norm + RoPE + KV write AND QSA indexer cache update in parallel
                    let aqk = push_args(4096, 256, pos0);
                    enc.setComputePipelineState(&self.p_fa_qk_batch);
                    ctx.bind_buf(&self.pf.qkv, 0, 0);
                    ctx.bind_buf(&self.pf.k_tmp, 0, 1);
                    ctx.bind_buf(&self.pf.v_tmp, 0, 2);
                    ctx.bind_addr(q_norm, 3);
                    ctx.bind_addr(k_norm, 4);
                    ctx.bind_buf(&self.pf.q_rope, 0, 5);
                    ctx.bind_buf(&self.kv_k_caches[fi], 0, 6);
                    ctx.bind_buf(&self.kv_v_caches[fi], 0, 7);
                    ctx.bind_buf(&self.pf.args_ring, aqk, 8);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(18, b, 1), mtl_size(256, 1, 1));

                    let aic = push_args(128, 640, pos0);
                    enc.setComputePipelineState(&self.p_fa_idx_batch);
                    ctx.bind_buf(&self.pf.idx_qk, 0, 0);
                    ctx.bind_addr(idx_k_norm, 1);
                    ctx.bind_buf(&self.idx_raw_k_caches[fi], 0, 2);
                    ctx.bind_buf(&self.idx_blk_k_caches[fi], 0, 3);
                    ctx.bind_buf(&self.pf.args_ring, aic, 4);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(128, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // Causal GQA + sigmoid gate
                    let aat = push_args(4096, 256, pos0);
                    enc.setComputePipelineState(&self.p_fa_attn_batch);
                    ctx.bind_buf(&self.pf.q_rope, 0, 0);
                    ctx.bind_buf(&self.pf.qkv, 0, 1);
                    ctx.bind_buf(&self.kv_k_caches[fi], 0, 2);
                    ctx.bind_buf(&self.kv_v_caches[fi], 0, 3);
                    ctx.bind_buf(&self.pf.attn_out, 0, 4);
                    ctx.bind_buf(&self.pf.args_ring, aat, 5);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(16, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // o_proj [2048, 4096]
                    let ao = push_args(2048, 4096, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma);
                    ctx.bind_addr(o_proj.packed, 0);
                    ctx.bind_buf(&self.pf.attn_out, 0, 1);
                    ctx.bind_buf(&self.pf.block_out, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ao, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2048 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
            }

            // 3. Inject-add attn output into 4-stream hidden_hc
            {
                let ainj = push_args(2048, 4, pos0);
                enc.setComputePipelineState(&self.p_hc_inj_batch);
                ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                ctx.bind_buf(&self.pf.block_out, 0, 1);
                ctx.bind_buf(&self.pf.hc_inject, 0, 2);
                ctx.bind_buf(&self.pf.args_ring, ainj, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8, b, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);
            }

            // 4. MLP Hyper-Connection
            encode_hc_batch!(lw.mlp_hc, 260u32);

            // 5. Router [257, 2048] FP16 + Top-8 Softmax + MoE Gate+Up + MoE Down + Inject-Add!
            {
                let ar = push_args(257, 2048, pos0);
                enc.setComputePipelineState(&self.p_fp16_gemm);
                ctx.bind_addr(lw.router_fp16, 0);
                ctx.bind_buf(&self.pf.x_in, 0, 1);
                ctx.bind_buf(&self.pf.router_out, 0, 2);
                ctx.bind_buf(&self.pf.args_ring, ar, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(257, b, 1), mtl_size(32, 1, 1));
                ctx.barrier_dispatch(&enc);

                let art = push_args(256, 8, pos0);
                enc.setComputePipelineState(&self.p_moe_route_batch);
                ctx.bind_buf(&self.pf.router_out, 0, 0);
                ctx.bind_buf(&self.pf.top_ids, 0, 1);
                ctx.bind_buf(&self.pf.top_w, 0, 2);
                ctx.bind_buf(&self.pf.args_ring, art, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);

                // Expert-Bucketed Hardware-MMA MoE Gate+Up + Down + Reduce+Inject!
                let abk = push_args(256, 8, pos0);
                enc.setComputePipelineState(&self.p_moe_bucket_build);
                ctx.bind_buf(&self.pf.top_ids, 0, 0);
                ctx.bind_buf(&self.pf.exp_counts, 0, 1);
                ctx.bind_buf(&self.pf.exp_offsets, 0, 2);
                ctx.bind_buf(&self.pf.bucket_tok, 0, 3);
                ctx.bind_buf(&self.pf.bucket_slot, 0, 4);
                ctx.bind_buf(&self.pf.args_ring, abk, 5);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);

                let z_tiles = (b + 31) / 32;
                let agu = push_args(512, 2048, pos0);
                enc.setComputePipelineState(&self.p_moe_gu_mma);
                ctx.bind_addr(lw.sw_gate_up.packed, 0);
                ctx.bind_addr(lw.sh_gate_up.packed, 1);
                ctx.bind_buf(&self.pf.x_in, 0, 2);
                ctx.bind_buf(&self.pf.exp_counts, 0, 3);
                ctx.bind_buf(&self.pf.exp_offsets, 0, 4);
                ctx.bind_buf(&self.pf.bucket_tok, 0, 5);
                ctx.bind_buf(&self.pf.bucket_slot, 0, 6);
                ctx.bind_buf(&self.pf.inter, 0, 7);
                ctx.bind_buf(&self.pf.args_ring, agu, 8);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 32, 257, z_tiles), mtl_size(128, 1, 1));
                ctx.barrier_dispatch(&enc);

                let adn = push_args(2048, 512, pos0);
                enc.setComputePipelineState(&self.p_moe_dn_mma);
                ctx.bind_addr(lw.sw_down.packed, 0);
                ctx.bind_addr(lw.sh_down.packed, 1);
                ctx.bind_buf(&self.pf.inter, 0, 2);
                ctx.bind_buf(&self.pf.exp_counts, 0, 3);
                ctx.bind_buf(&self.pf.exp_offsets, 0, 4);
                ctx.bind_buf(&self.pf.bucket_tok, 0, 5);
                ctx.bind_buf(&self.pf.bucket_slot, 0, 6);
                ctx.bind_buf(&self.pf.down_tmp, 0, 7);
                ctx.bind_buf(&self.pf.args_ring, adn, 8);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2048 / 32, 257, z_tiles), mtl_size(128, 1, 1));
                ctx.barrier_dispatch(&enc);

                let ared = push_args(2048, 9, pos0);
                enc.setComputePipelineState(&self.p_moe_reduce_inj);
                ctx.bind_buf(&self.pf.down_tmp, 0, 0);
                ctx.bind_buf(&self.pf.top_w, 0, 1);
                ctx.bind_buf(&self.pf.hc_inject, 0, 2);
                ctx.bind_buf(&self.pf.hidden_hc, 0, 3);
                ctx.bind_buf(&self.pf.args_ring, ared, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8, b, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);
            }
        }

        if compute_logits {
            // Final Hyper-Connection Mixer (only needed on last token, or batch B -> take row B-1!)
            let fhc = self.weights.final_hc;
            let a1 = push_args(8192, 2048, pos0);
            enc.setComputePipelineState(&self.p_hc_norm_batch);
            ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
            ctx.bind_addr(fhc.hc_norm, 1);
            ctx.bind_buf(&self.pf.hc_normed, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a1, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a2 = push_args(256, 8192, pos0);
            enc.setComputePipelineState(&self.p_gemm_mma);
            ctx.bind_addr(fhc.down.packed, 0);
            ctx.bind_buf(&self.pf.hc_normed, 0, 1);
            ctx.bind_buf(&self.pf.hc_down, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a2, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a3 = push_args(256, 256, pos0);
            enc.setComputePipelineState(&self.p_hc_silu_batch);
            ctx.bind_buf(&self.pf.hc_down, 0, 0);
            ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
            ctx.bind_buf(&self.pf.hc_inject, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a3, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a4 = push_args(8192, 256, pos0);
            enc.setComputePipelineState(&self.p_gemm_mma);
            ctx.bind_addr(fhc.up.packed, 0);
            ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
            ctx.bind_buf(&self.pf.hc_w_up, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a4, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a5 = push_args(2048, 8192, pos0);
            enc.setComputePipelineState(&self.p_hc_comb_batch);
            ctx.bind_buf(&self.pf.hc_w_up, 0, 0);
            ctx.bind_buf(&self.pf.hc_normed, 0, 1);
            ctx.bind_buf(&self.pf.x_in, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a5, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8, b, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            // Prescale row (b - 1) -> sc.final_scaled + sc.final_gsum
            let apr = push_args(2048, 0, (b - 1) as u32);
            enc.setComputePipelineState(&self.p_prescale_row);
            ctx.bind_buf(&self.pf.x_in, 0, 0);
            ctx.bind_buf(&self.sc.final_scaled, 0, 1);
            ctx.bind_buf(&self.sc.final_gsum, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, apr, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            // LM Head + Argmax
            enc.setComputePipelineState(&self.p_lm_head);
            ctx.bind_addr(self.weights.lm_head.packed, 0);
            ctx.bind_buf(&self.sc.final_scaled, 0, 1);
            ctx.bind_buf(&self.sc.final_gsum, 0, 2);
            ctx.bind_buf(&self.sc.logits, 0, 3);
            ctx.bind_buf(&self.sc.part_val, 0, 4);
            ctx.bind_buf(&self.sc.part_idx, 0, 5);
            ctx.bind_buf(&self.sc.lm_args, 0, 6);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.p_argmax);
            ctx.bind_buf(&self.sc.part_val, 0, 0);
            ctx.bind_buf(&self.sc.part_idx, 0, 1);
            ctx.bind_buf(&self.sc.out_val, 0, 2);
            ctx.bind_buf(&self.sc.out_idx, 0, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        self.pos += b as u32;

        if compute_logits {
            Ok((
                buf_slice::<u32>(&self.sc.out_idx, 1)[0],
                buf_slice::<f32>(&self.sc.out_val, 1)[0],
            ))
        } else {
            Ok((0, 0.0))
        }
    }

    /// Run parity verification against `mlx_reference.json` (if present) and benchmark Qwen4!
    pub fn bench_qwen4(&mut self, ref_json: Option<&Path>) -> Result<(), String> {
        println!(
            "=== sinter Qwen4-35B-A3B Native Metal 4 Benchmark ===\n\
             Config: {}\n\
             Loaded GPU backbone: {:.2} GB in {:.2}s (PLE n-gram tables zero-copy mmap'd — ~12 GB RAM saved!)\n\
             Persistent kernel: max_threads={} persistent_tgs={}",
            self.cfg.summary_line(),
            self.total_weight_bytes() as f64 / 1e9,
            self.load_seconds(),
            self.p_persistent.maxTotalThreadsPerThreadgroup(),
            (self.ctx.persistent_tgs & !3).max(16),
        );

        if let Some(rp) = ref_json {
            let txt = std::fs::read_to_string(rp).map_err(|e| format!("read {}: {e}", rp.display()))?;
            let root: Value = serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", rp.display()))?;
            let prompt_ids: Vec<u32> = root["prompt_ids"]
                .as_array()
                .ok_or("missing prompt_ids")?
                .iter()
                .filter_map(|v| v.as_u64())
                .map(|x| x as u32)
                .collect();
            let ref_gen: Vec<u32> = root["gen_ids"]
                .as_array()
                .ok_or("missing gen_ids")?
                .iter()
                .filter_map(|v| v.as_u64())
                .map(|x| x as u32)
                .collect();

            // 1. Check 3-token trace first (both step-by-step AND batched prefill!)
            if let Some(tr) = root["trace_ids"].as_array() {
                let trace_ids: Vec<u32> = tr.iter().filter_map(|v| v.as_u64()).map(|x| x as u32).collect();
                let ref_nxt = root["trace_next_tok"].as_u64().unwrap_or(0) as u32;
                self.reset_state();
                let mut step_tok = 0u32;
                let mut step_val = 0.0f32;
                for &t in &trace_ids {
                    let (nt, nv) = self.step_decode(t)?;
                    step_tok = nt;
                    step_val = nv;
                }
                self.reset_state();
                let (pf_tok, pf_val) = self.prefill_tokens(&trace_ids, true)?;
                println!(
                    "  [3-tok trace] mlx_ref={} | sinter_b1={} ({:.3}) | sinter_prefill={} ({:.3})",
                    ref_nxt, step_tok, step_val, pf_tok, pf_val
                );
            }

            // 2. Full 64-token greedy parity test against Apple mlx-lm!
            self.reset_state();
            let (first_tok, first_val) = self.prefill_tokens(&prompt_ids, true)?;
            let mut got = vec![first_tok];
            let mut cur = first_tok;
            let t0 = Instant::now();
            let mut ple_ms_sum = 0.0f64;
            let mut gpu_ms_sum = 0.0f64;
            for _ in 1..ref_gen.len() {
                let (nt, _) = self.step_decode(cur)?;
                ple_ms_sum += self.last_ple_ms;
                gpu_ms_sum += self.last_gpu_ms;
                got.push(nt);
                cur = nt;
            }
            let dec_s = t0.elapsed().as_secs_f64();
            let matches = got.iter().zip(ref_gen.iter()).filter(|(a, b)| a == b).count();
            let first_diff = got.iter().zip(ref_gen.iter()).position(|(a, b)| a != b);
            let n_steps = (got.len() - 1) as f64;
            println!(
                "  [64-tok parity vs mlx-lm] first_tok={} (logit={:.3}) | exact_match={}/{} | first_diff={:?} | decode={:.2} tok/s (ple={:.2}ms gpu={:.2}ms)",
                first_tok,
                first_val,
                matches,
                ref_gen.len(),
                first_diff,
                n_steps / dec_s,
                ple_ms_sum / n_steps,
                gpu_ms_sum / n_steps
            );
            if matches < ref_gen.len() {
                println!("    mlx_ref[..16] = {:?}", &ref_gen[..ref_gen.len().min(16)]);
                println!("    sinter[..16]  = {:?}", &got[..got.len().min(16)]);
            }

            // 3. Also test pure step_decode prefill vs batched prefill self-consistency on prompt_ids
            self.reset_state();
            let mut b1_first = 0u32;
            let mut b1_val = 0.0f32;
            for &t in &prompt_ids {
                let (nt, nv) = self.step_decode(t)?;
                b1_first = nt;
                b1_val = nv;
            }
            println!(
                "  [prefill vs b1 self-check] prefill={} ({:.3}) vs b1={} ({:.3}) -> exact={}",
                first_tok,
                first_val,
                b1_first,
                b1_val,
                first_tok == b1_first
            );
        }

        // 4. Clean pp256 + tg128 benchmark (2 warmup + measured)
        let prompt256: Vec<u32> = (0..256).map(|i| 100 + (i % 40) as u32).collect();
        self.reset_state();
        let (warm_tok, _) = self.prefill_tokens(&prompt256[..64], true)?;
        let _ = self.step_decode(warm_tok)?;

        self.reset_state();
        let t_pf = Instant::now();
        let (tok0, _) = self.prefill_tokens(&prompt256, true)?;
        let pf_s = t_pf.elapsed().as_secs_f64();

        let t_dec = Instant::now();
        let mut cur = tok0;
        let mut ple_sum = 0.0f64;
        let mut gpu_sum = 0.0f64;
        for _ in 0..128 {
            let (nt, _) = self.step_decode(cur)?;
            ple_sum += self.last_ple_ms;
            gpu_sum += self.last_gpu_ms;
            cur = nt;
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        println!(
            "  [BENCH] pp256={:.1} tok/s ({:.1}ms) | tg128={:.2} tok/s ({:.2}ms/tok: ple={:.2}ms gpu={:.2}ms)",
            256.0 / pf_s,
            pf_s * 1000.0,
            128.0 / dec_s,
            (dec_s / 128.0) * 1000.0,
            ple_sum / 128.0,
            gpu_sum / 128.0,
        );
        Ok(())
    }
}
