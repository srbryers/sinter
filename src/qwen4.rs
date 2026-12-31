use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputePipelineState};
use serde_json::Value;

use crate::config::Qwen4Config;
use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, ComputeEncoder, Metal4Context};
use crate::model::{SharedKvPage, StateSnapshot};
use crate::mtp::{choose_mtp_vocab_limit, MtpDraftCand};
use crate::qwen4_mtp::{Q4MtpBatchArgs, Qwen4MtpState};
use crate::weights::QWeight;

const PACK_SHADER: &str = include_str!("../shaders/pack.metal");
const QWEN4_SHADER: &str = include_str!("../shaders/qwen4.metal");
const QWEN4_SPEC_SHADER: &str = include_str!("../shaders/qwen4_spec.metal");
pub const QWEN4_MAX_SPEC_B: usize = 8;
pub const QWEN4_MAX_BATCH_SLOTS: usize = 8;
pub const QWEN4_KV_PAGE_TOKENS: usize = 256;
const QWEN4_IDX_RAW_PAGE_BYTES: usize = QWEN4_KV_PAGE_TOKENS * 128 * 2; // 65,536 B
const QWEN4_IDX_BLK_PAGE_BYTES: usize = (QWEN4_KV_PAGE_TOKENS / 4) * 128 * 2; // 16,384 B
const QWEN4_IDX_PAGE_BYTES: usize = QWEN4_IDX_RAW_PAGE_BYTES + QWEN4_IDX_BLK_PAGE_BYTES; // 81,920 B

pub const QWEN4_PREFILL_CHUNK: usize = 1024;
/// 64-block indexer pages scored per threadgroup by `q4_fa_qsa_batch_score` (matches `Q4_QSA_SCORE_PAGES`).
const QWEN4_QSA_SCORE_PAGES: usize = 4;
/// Cap on the lazily allocated QSA prefill block-score buffer (fp32 elements, 128 MB). One score+top-k
/// pass covers all 256 groups of a 1024-token chunk up to 512K context and two passes at 1M.
const QWEN4_QSA_SCORE_CAP_ELEMS: usize = 33_554_432;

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
    path: std::path::PathBuf,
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
            path: path.to_path_buf(),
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
    bits: u8,
    group_size: usize,
    rows: u64,
    head_dim: usize,
    ggml_type: Option<u32>,
}

enum PleTableLayout {
    PerHead(Vec<NgramHeadTable>),
    Sharded {
        head_rows: Vec<u64>,
        head_offsets: Vec<u64>,
        shards: Vec<NgramHeadTable>,
        uniform_shard_rows: Option<u64>,
        shard_starts: Vec<u64>,
    },
}

impl PleTableLayout {
    #[inline]
    fn num_heads(&self) -> usize {
        match self {
            PleTableLayout::PerHead(heads) => heads.len(),
            PleTableLayout::Sharded { head_rows, .. } => head_rows.len(),
        }
    }

    #[inline]
    fn head_dim(&self) -> usize {
        match self {
            PleTableLayout::PerHead(heads) => heads.first().map(|h| h.head_dim).unwrap_or(0),
            PleTableLayout::Sharded { shards, .. } => shards.first().map(|s| s.head_dim).unwrap_or(0),
        }
    }

    #[inline]
    fn all_tables(&self) -> &[NgramHeadTable] {
        match self {
            PleTableLayout::PerHead(heads) => heads,
            PleTableLayout::Sharded { shards, .. } => shards,
        }
    }

    #[inline]
    fn resolve(&self, head_idx: usize, mixed: u64) -> (&NgramHeadTable, usize) {
        match self {
            PleTableLayout::PerHead(heads) => {
                let tbl = &heads[head_idx];
                (tbl, (mixed % tbl.rows) as usize)
            }
            PleTableLayout::Sharded {
                head_rows,
                head_offsets,
                shards,
                uniform_shard_rows,
                shard_starts,
            } => {
                let flat_row = head_offsets[head_idx] + (mixed % head_rows[head_idx]);
                if let Some(sr) = uniform_shard_rows {
                    let s_idx = (flat_row / *sr) as usize;
                    let local_row = (flat_row % *sr) as usize;
                    (&shards[s_idx], local_row)
                } else {
                    let s_idx = shard_starts
                        .partition_point(|&start| start <= flat_row)
                        .saturating_sub(1);
                    let local_row = (flat_row - shard_starts[s_idx]) as usize;
                    (&shards[s_idx], local_row)
                }
            }
        }
    }
}

fn read_sf_u64_vec(
    model_dir: &Path,
    weight_map: &HashMap<String, String>,
    file_headers: &HashMap<String, (usize, HashMap<String, SfMeta>)>,
    key: &str,
) -> Option<Vec<u64>> {
    let fn_name = weight_map.get(key)?;
    let (hdr_base, metas) = file_headers.get(fn_name)?;
    let meta = metas.get(key)?;
    let byte_len = meta.end.checked_sub(meta.start)?;
    let f = File::open(model_dir.join(fn_name)).ok()?;
    let mut buf = vec![0u8; byte_len];
    f.read_exact_at(&mut buf, (hdr_base + meta.start) as u64).ok()?;
    match meta.dtype.as_str() {
        "I64" | "U64" => {
            if byte_len % 8 != 0 {
                return None;
            }
            Some(
                buf.chunks_exact(8)
                    .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect(),
            )
        }
        "I32" | "U32" => {
            if byte_len % 4 != 0 {
                return None;
            }
            Some(
                buf.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64)
                    .collect(),
            )
        }
        _ => None,
    }
}

struct PleNgramReader {
    _mmaps: Vec<MmapFile>,
    layout: PleTableLayout,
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
        model_prefix: &str,
        weight_map: &HashMap<String, String>,
        file_headers: &HashMap<String, (usize, HashMap<String, SfMeta>)>,
    ) -> Result<Self, String> {
        let n_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let head_dim = cfg.ple_embed_dim / n_heads;
        let ple_emb_prefix = format!("{model_prefix}layers.{ple_layer_idx}.ple.ple_embedding.");
        let base_prefix = format!("{ple_emb_prefix}ngram_embedding.");
        let (prefix, is_shards_prefix) = if weight_map.contains_key(&format!("{base_prefix}0.weight")) {
            (base_prefix, false)
        } else if weight_map.contains_key(&format!("{base_prefix}shards.0.weight")) {
            (format!("{base_prefix}shards."), true)
        } else {
            return Err(format!(
                "Missing PLE n-gram tensor `{base_prefix}0.weight` (also checked `{base_prefix}shards.0.weight`)"
            ));
        };

        let table_count = if is_shards_prefix {
            let mut count = 0usize;
            while weight_map.contains_key(&format!("{prefix}{count}.weight")) {
                count += 1;
            }
            if count == 0 {
                return Err(format!("Missing PLE n-gram shard tensor `{prefix}0.weight`"));
            }
            count
        } else {
            n_heads
        };

        let mut needed_files: BTreeSet<String> = BTreeSet::new();
        for idx in 0..table_count {
            for suf in ["weight", "scales", "biases"] {
                let k = format!("{prefix}{idx}.{suf}");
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

        let head_rows: Vec<u64> = read_sf_u64_vec(
            model_dir,
            weight_map,
            file_headers,
            &format!("{ple_emb_prefix}ngram_heads_vocab_sizes"),
        )
        .filter(|v| v.len() == n_heads && v.iter().all(|&r| r > 0))
        .unwrap_or_else(|| {
            (0..n_heads)
                .map(|h| {
                    let g = ple_index * n_heads + h;
                    nth_prime_after((cfg.ngram_vocab_size_base - 1) as u64, g + 1)
                })
                .collect()
        });

        let head_offsets: Vec<u64> = read_sf_u64_vec(
            model_dir,
            weight_map,
            file_headers,
            &format!("{ple_emb_prefix}ngram_heads_offsets"),
        )
        .filter(|v| v.len() == n_heads)
        .unwrap_or_else(|| {
            let mut offs = Vec::with_capacity(n_heads);
            let mut acc = 0u64;
            for &r in &head_rows {
                offs.push(acc);
                acc += r;
            }
            offs
        });

        let mut tables = Vec::with_capacity(table_count);
        for idx in 0..table_count {
            let wk = format!("{prefix}{idx}.weight");
            let sk = format!("{prefix}{idx}.scales");
            let bk = format!("{prefix}{idx}.biases");
            let fn_w = &weight_map[&wk];
            let fn_s = &weight_map[&sk];
            let fn_b = &weight_map[&bk];
            if fn_w != fn_s || fn_w != fn_b {
                return Err(format!("PLE n-gram table {idx} split across safetensors shards"));
            }
            let (hdr_base, metas) = &file_headers[fn_w];
            let wm = &metas[&wk];
            let sm = &metas[&sk];
            let bm = &metas[&bk];
            let rows = wm.shape.first().copied().unwrap_or(0) as u64;
            if rows == 0 {
                return Err(format!("PLE n-gram table {idx} has 0 rows"));
            }
            let w_cols = wm.shape.get(1).copied().unwrap_or(head_dim / 8);
            let s_cols = sm.shape.get(1).copied().unwrap_or(head_dim / 64).max(1);
            let group_size = head_dim / s_cols;
            if head_dim % s_cols != 0 || !matches!(group_size, 32 | 64 | 128) {
                return Err(format!(
                    "Unsupported PLE n-gram group_size={group_size} for table {idx} (s_cols={s_cols}, head_dim={head_dim})"
                ));
            }
            let bits = ((w_cols * 32) / head_dim) as u8;
            if !matches!(bits, 4 | 5 | 6 | 8) {
                return Err(format!(
                    "Unsupported PLE n-gram bit-width {bits} for table {idx} (w_cols={w_cols}, head_dim={head_dim})"
                ));
            }
            tables.push(NgramHeadTable {
                file_idx: file_to_idx[fn_w],
                w_offset: hdr_base + wm.start,
                s_offset: hdr_base + sm.start,
                b_offset: hdr_base + bm.start,
                sb_is_f16: sm.dtype == "F16",
                bits,
                group_size,
                rows,
                head_dim,
                ggml_type: None,
            });
        }

        let per_head_exact = tables.len() == n_heads
            && tables
                .iter()
                .zip(head_rows.iter())
                .all(|(t, &r)| t.rows == r);

        let layout = if per_head_exact {
            PleTableLayout::PerHead(tables)
        } else if is_shards_prefix {
            let mut shard_starts = Vec::with_capacity(tables.len());
            let mut total_rows = 0u64;
            for t in &tables {
                shard_starts.push(total_rows);
                total_rows += t.rows;
            }
            let required_rows = head_offsets
                .iter()
                .zip(head_rows.iter())
                .map(|(&o, &r)| o + r)
                .max()
                .unwrap_or(0);
            if total_rows < required_rows {
                return Err(format!(
                    "PLE n-gram sharded tables too small: total_rows={total_rows} across {} shards < required={required_rows}",
                    tables.len()
                ));
            }
            let first_rows = tables[0].rows;
            let uniform_shard_rows = if tables.iter().all(|t| t.rows == first_rows) {
                Some(first_rows)
            } else {
                None
            };
            PleTableLayout::Sharded {
                head_rows,
                head_offsets,
                shards: tables,
                uniform_shard_rows,
                shard_starts,
            }
        } else {
            let h = tables
                .iter()
                .zip(head_rows.iter())
                .position(|(t, &r)| t.rows != r)
                .unwrap_or(0);
            return Err(format!(
                "PLE n-gram head {h} rows mismatch: safetensors={} vs expected prime={}",
                tables[h].rows, head_rows[h]
            ));
        };

        let mults = read_sf_u64_vec(
            model_dir,
            weight_map,
            file_headers,
            &format!("{ple_emb_prefix}layer_multipliers"),
        )
        .filter(|v| v.len() >= cfg.ngram_size)
        .unwrap_or_else(|| {
            ngram_multipliers(
                cfg.vocab_size as u64,
                cfg.ngram_size,
                cfg.ple_seed.wrapping_add(PRIME_1.wrapping_mul(ple_index as u64)),
            )
        });
        let history = vec![cfg.ple_eos_token_id; cfg.ngram_size - 1];
        Ok(Self {
            _mmaps: mmaps,
            layout,
            mults,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos_id: cfg.ple_eos_token_id,
            history,
        })
    }

    fn open_gguf(gguf: &crate::gguf::GgufFile, cfg: &Qwen4Config) -> Result<Self, String> {
        let arch = gguf.arch();
        let n_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let head_dim = cfg.ple_embed_dim / n_heads.max(1);
        let t_info = gguf
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or("Missing `per_layer_token_embd.weight` in Qwen4 GGUF")?;
        let row_bytes = crate::gguf::ggml_row_bytes(t_info.ggml_type, head_dim)?;
        let base_off = (gguf.data_offset + t_info.rel_offset) as usize;

        let head_offsets: Vec<u64> = gguf
            .metadata
            .get(&format!("{arch}.ple.head_offsets"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default();
        let head_vocab_sizes: Vec<u64> = gguf
            .metadata
            .get(&format!("{arch}.ple.head_vocab_sizes"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default();

        let mut heads = Vec::with_capacity(n_heads);
        let mut running_off = 0u64;
        for h in 0..n_heads {
            let rows = head_vocab_sizes
                .get(h)
                .copied()
                .unwrap_or_else(|| nth_prime_after((cfg.ngram_vocab_size_base - 1) as u64, h + 1));
            let row_off = head_offsets.get(h).copied().unwrap_or(running_off);
            running_off = row_off + rows;
            heads.push(NgramHeadTable {
                file_idx: 0,
                w_offset: base_off + (row_off as usize) * row_bytes,
                s_offset: 0,
                b_offset: 0,
                sb_is_f16: false,
                bits: 0,
                group_size: 64,
                rows,
                head_dim,
                ggml_type: Some(t_info.ggml_type),
            });
        }

        let mults: Vec<u64> = gguf
            .metadata
            .get(&format!("{arch}.ple.layer_multipliers"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
            .filter(|v: &Vec<u64>| v.len() >= cfg.ngram_size)
            .unwrap_or_else(|| {
                ngram_multipliers(cfg.vocab_size as u64, cfg.ngram_size, cfg.ple_seed)
            });

        let mmap = MmapFile::open(&gguf.path)?;
        let history = vec![cfg.ple_eos_token_id; cfg.ngram_size - 1];
        Ok(Self {
            _mmaps: vec![mmap],
            layout: PleTableLayout::PerHead(heads),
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

    /// Sequentially stream the 16 PLE n-gram byte ranges into macOS's clean file page cache
    /// (zero wired GPU RAM, ~2s at NVMe sequential bandwidth -> eliminates 3ms cold page faults!).
    fn warm_page_cache(&self) {
        let mut ranges: Vec<(std::path::PathBuf, usize, usize)> = Vec::new();
        for tbl in self.layout.all_tables() {
            let p = self._mmaps[tbl.file_idx].path.clone();
            let rows = tbl.rows as usize;
            if let Some(gt) = tbl.ggml_type {
                if let Ok(rb) = crate::gguf::ggml_row_bytes(gt, tbl.head_dim) {
                    ranges.push((p, tbl.w_offset, rows * rb));
                }
            } else {
                let w_len = rows * ((tbl.head_dim * tbl.bits as usize) / 8);
                let sb_len = rows * (tbl.head_dim / tbl.group_size) * 2;
                ranges.push((p.clone(), tbl.w_offset, w_len));
                ranges.push((p.clone(), tbl.s_offset, sb_len));
                ranges.push((p, tbl.b_offset, sb_len));
            }
        }
        // Stream with 4 MB sequential chunks so NVMe hits ~6 GB/s and OS populates clean page cache
        let mut buf = vec![0u8; 4 * 1024 * 1024];
        let mut open_files: HashMap<std::path::PathBuf, File> = HashMap::new();
        for (path, off, len) in ranges {
            let f = match open_files.entry(path.clone()) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    if let Ok(file) = File::open(&path) {
                        v.insert(file)
                    } else {
                        continue;
                    }
                }
            };
            let mut cur = 0usize;
            while cur < len {
                let n = (len - cur).min(buf.len());
                if f.read_exact_at(&mut buf[..n], (off + cur) as u64).is_err() {
                    break;
                }
                cur += n;
            }
        }
    }

    fn spawn_bg_warmer(&self) -> std::thread::JoinHandle<()> {
        let mut ranges: Vec<(std::path::PathBuf, usize, usize)> = Vec::new();
        for tbl in self.layout.all_tables() {
            let p = self._mmaps[tbl.file_idx].path.clone();
            let rows = tbl.rows as usize;
            if let Some(gt) = tbl.ggml_type {
                if let Ok(rb) = crate::gguf::ggml_row_bytes(gt, tbl.head_dim) {
                    ranges.push((p, tbl.w_offset, rows * rb));
                }
            } else {
                let w_len = rows * ((tbl.head_dim * tbl.bits as usize) / 8);
                let sb_len = rows * (tbl.head_dim / tbl.group_size) * 2;
                ranges.push((p.clone(), tbl.w_offset, w_len));
                ranges.push((p.clone(), tbl.s_offset, sb_len));
                ranges.push((p, tbl.b_offset, sb_len));
            }
        }
        // Sort by (file, offset) so each worker streams contiguous NVMe ranges sequentially
        ranges.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        std::thread::spawn(move || {
            const WORKERS: usize = 4;
            let mut buckets: Vec<Vec<(std::path::PathBuf, usize, usize)>> = vec![Vec::new(); WORKERS];
            for (i, item) in ranges.into_iter().enumerate() {
                buckets[i % WORKERS].push(item);
            }
            let handles: Vec<_> = buckets
                .into_iter()
                .filter(|b| !b.is_empty())
                .map(|bucket| {
                    std::thread::spawn(move || {
                        let mut buf = vec![0u8; 8 * 1024 * 1024];
                        let mut open_files: HashMap<std::path::PathBuf, File> = HashMap::new();
                        for (path, off, len) in bucket {
                            let f = match open_files.entry(path.clone()) {
                                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                                std::collections::hash_map::Entry::Vacant(v) => {
                                    if let Ok(file) = File::open(&path) {
                                        v.insert(file)
                                    } else {
                                        continue;
                                    }
                                }
                            };
                            let mut cur = 0usize;
                            while cur < len {
                                let n = (len - cur).min(buf.len());
                                if f.read_exact_at(&mut buf[..n], (off + cur) as u64).is_err() {
                                    break;
                                }
                                cur += n;
                            }
                        }
                    })
                })
                .collect();
            for h in handles {
                let _ = h.join();
            }
        })
    }

    #[inline]
    fn lookup_token_range(
        &self,
        hist_buf: &[u32],
        tok_start: usize,
        tok_count: usize,
        out: &mut [f32],
    ) {
        let n = self.ngram_size;
        let eos = self.eos_id;
        let emb_dim = self.layout.num_heads() * self.layout.head_dim();
        let mut prev_toks_stack = [0u32; 8];
        let mut prev_toks_heap;
        let prev_toks: &mut [u32] = if n <= 8 {
            &mut prev_toks_stack[..n]
        } else {
            prev_toks_heap = vec![0u32; n];
            &mut prev_toks_heap[..]
        };

        for local_i in 0..tok_count {
            let bi = tok_start + local_i;
            let pos = (n - 1) + bi;
            prev_toks[0] = hist_buf[pos];
            prev_toks[1] = hist_buf[pos - 1];
            for s in 2..n {
                prev_toks[s] = if prev_toks[s - 1] == eos {
                    eos
                } else {
                    hist_buf[pos - s]
                };
            }

            let mut mixed = (prev_toks[0] as u64).wrapping_mul(self.mults[0]);
            let dst_base = local_i * emb_dim;
            for s in 1..n {
                mixed ^= (prev_toks[s] as u64).wrapping_mul(self.mults[s]);
                let lo = (s - 1) * self.heads_per_ngram;
                for j in 0..self.heads_per_ngram {
                    let h = lo + j;
                    let (tbl, row) = self.layout.resolve(h, mixed);
                    let hd = tbl.head_dim;
                    let slice = self._mmaps[tbl.file_idx].as_slice();
                    let h_dst = &mut out[dst_base + h * hd..dst_base + (h + 1) * hd];
                    if let Some(gt) = tbl.ggml_type {
                        if let Ok(rb) = crate::gguf::ggml_row_bytes(gt, hd) {
                            let row_bytes = &slice[tbl.w_offset + row * rb..tbl.w_offset + (row + 1) * rb];
                            let _ = crate::gguf::dequant_row_f32(gt, row_bytes, h_dst);
                        }
                    } else {
                        let gs = tbl.group_size;
                        let groups = hd / gs;
                        let row_w_bytes = (hd * tbl.bits as usize) / 8;
                        let w_ptr = &slice[tbl.w_offset + row * row_w_bytes..tbl.w_offset + (row + 1) * row_w_bytes];
                        let s_ptr = &slice[tbl.s_offset + row * groups * 2..tbl.s_offset + (row + 1) * groups * 2];
                        let b_ptr = &slice[tbl.b_offset + row * groups * 2..tbl.b_offset + (row + 1) * groups * 2];
                        crate::lora::dequant_mlx_row_f32(
                            w_ptr,
                            s_ptr,
                            b_ptr,
                            tbl.sb_is_f16,
                            hd,
                            tbl.bits as usize,
                            gs,
                            h_dst,
                        );
                    }
                }
            }
        }
    }

    /// Compute PLE n-gram embeddings for `tokens` (`B` tokens -> `out[B * 2048]`) WITHOUT mutating history.
    /// Zero heap alloc & zero thread-spawn overhead for `B <= 8`; parallelizes across 8 threads during prefill (`B >= 16`).
    fn lookup_speculative(&self, tokens: &[u32], out: &mut [f32]) {
        let emb_dim = self.layout.num_heads() * self.layout.head_dim();
        debug_assert!(out.len() >= tokens.len() * emb_dim);

        let b = tokens.len();
        let total_hist = self.history.len() + b;
        if b < 16 && total_hist <= 24 {
            let mut stack_buf = [0u32; 24];
            let hlen = self.history.len();
            stack_buf[..hlen].copy_from_slice(&self.history);
            stack_buf[hlen..hlen + b].copy_from_slice(tokens);
            self.lookup_token_range(&stack_buf[..total_hist], 0, b, out);
            return;
        }

        let mut hist_buf: Vec<u32> = Vec::with_capacity(total_hist);
        hist_buf.extend_from_slice(&self.history);
        hist_buf.extend_from_slice(tokens);

        if b < 16 {
            self.lookup_token_range(&hist_buf, 0, b, out);
            return;
        }
        let workers = b.min(8);
        let chunk_toks = (b + workers - 1) / workers;
        let out_slice = &mut out[..b * emb_dim];
        std::thread::scope(|s| {
            let mut tok_off = 0usize;
            for chunk_out in out_slice.chunks_mut(chunk_toks * emb_dim) {
                let count = chunk_out.len() / emb_dim;
                let start = tok_off;
                tok_off += count;
                let hist_ref = &hist_buf;
                s.spawn(move || {
                    self.lookup_token_range(hist_ref, start, count, chunk_out);
                });
            }
        });
    }

    /// Non-mutating tree-aware PLE n-gram lookup for `tree_mode`:
    /// `0` = linear, `1` = RootSplit `[0->{1->2,3}]`, `2` = Depth1Split `[0->1->{2,3}]`.
    fn lookup_speculative_tree(&self, tokens: &[u32], tree_mode: u32, out: &mut [f32]) {
        if tree_mode == 0 || tokens.len() < 4 {
            self.lookup_speculative(tokens, out);
            return;
        }
        let emb_dim = self.layout.num_heads() * self.layout.head_dim();
        self.lookup_speculative(&tokens[..3], &mut out[..3 * emb_dim]);
        let mut alt_hist: Vec<u32> = Vec::with_capacity(self.history.len() + 3);
        alt_hist.extend_from_slice(&self.history);
        alt_hist.push(tokens[0]);
        if tree_mode == 1 {
            // RootSplit: slot 3 has parent slot 0
            alt_hist.push(tokens[3]);
            self.lookup_token_range(&alt_hist, 1, 1, &mut out[3 * emb_dim..4 * emb_dim]);
        } else {
            // Depth1Split: slot 3 has parent slot 1
            alt_hist.push(tokens[1]);
            alt_hist.push(tokens[3]);
            self.lookup_token_range(&alt_hist, 2, 1, &mut out[3 * emb_dim..4 * emb_dim]);
        }
    }

    /// Advance n-gram history by `accepted_tokens` after speculative verification commit.
    fn advance_history(&mut self, accepted_tokens: &[u32]) {
        if accepted_tokens.is_empty() {
            return;
        }
        let n = self.ngram_size;
        let mut hist_buf: Vec<u32> = Vec::with_capacity(self.history.len() + accepted_tokens.len());
        hist_buf.extend_from_slice(&self.history);
        hist_buf.extend_from_slice(accepted_tokens);
        let total = hist_buf.len();
        self.history.copy_from_slice(&hist_buf[total - (n - 1)..total]);
    }

    /// Compute PLE n-gram embeddings for `tokens` (`B` tokens -> `out[B * 2048]`) and advance history.
    fn lookup_and_advance(&mut self, tokens: &[u32], out: &mut [f32]) {
        self.lookup_speculative(tokens, out);
        self.advance_history(tokens);
    }

    /// Compute PLE n-gram embeddings for a single token using an external per-slot history buffer,
    /// and advance that history in-place (used by multi-slot concurrent decoding).
    fn lookup_and_advance_with_history(&self, history: &mut [u32], token: u32, out: &mut [f32]) {
        let n = self.ngram_size;
        let mut hist_buf: Vec<u32> = Vec::with_capacity(n);
        hist_buf.extend_from_slice(history);
        hist_buf.push(token);
        self.lookup_token_range(&hist_buf, 0, 1, out);
        let total = hist_buf.len();
        history.copy_from_slice(&hist_buf[total - (n - 1)..total]);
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

fn detect_mlx_bits_gs(
    w: &LoadedTensor,
    s: &LoadedTensor,
    expected_k: Option<usize>,
) -> Result<(usize, usize, u8, usize), String> {
    let s_cols = *s.shape.last().ok_or("bad scales shape")?;
    let w_cols = *w.shape.last().ok_or("bad weight shape")?;
    let (k, group_size) = if let Some(ek) = expected_k {
        if s_cols == 0 || ek % s_cols != 0 {
            return Err(format!(
                "Invalid MLX scales cols {s_cols} for expected_k={ek} (w_shape={:?}, s_shape={:?})",
                w.shape, s.shape
            ));
        }
        (ek, ek / s_cols)
    } else {
        (s_cols * 64, 64)
    };
    if !matches!(group_size, 32 | 64 | 128) || k == 0 || (w_cols * 32) % k != 0 {
        return Err(format!(
            "Cannot infer MLX bit-width/group_size: w_shape={:?}, s_shape={:?}, k={k}, gs={group_size}",
            w.shape, s.shape
        ));
    }
    let bits = ((w_cols * 32) / k) as u8;
    if !matches!(bits, 4 | 5 | 6 | 8) {
        return Err(format!(
            "Unsupported MLX bit-width {bits} (w_shape={:?}, s_shape={:?})",
            w.shape, s.shape
        ));
    }
    let total_rows: usize = w.shape[..w.shape.len() - 1].iter().product();
    Ok((total_rows, k, bits, group_size))
}

fn requant_mlx_to_gs64_bf16(
    w: &LoadedTensor,
    s: &LoadedTensor,
    b: &LoadedTensor,
    total_rows: usize,
    k: usize,
    src_bits: u8,
    src_gs: usize,
    dst_bits: u8,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let sb_is_f16 = s.dtype == "F16";
    let src_w_rb = (k * src_bits as usize) / 8;
    let src_sb_rb = (k / src_gs) * 2;
    let dst_w_rb = (k * dst_bits as usize) / 8;
    let dst_sb_rb = (k / 64) * 2;
    let mut out_w = vec![0u8; total_rows * dst_w_rb];
    let mut out_s = vec![0u8; total_rows * dst_sb_rb];
    let mut out_b = vec![0u8; total_rows * dst_sb_rb];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(1, 16);
    let rows_per_t = total_rows.div_ceil(n_threads).max(1);
    std::thread::scope(|scope| {
        let mut rw = out_w.as_mut_slice();
        let mut rs = out_s.as_mut_slice();
        let mut rb = out_b.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < total_rows {
            let r1 = (r0 + rows_per_t).min(total_rows);
            let cnt = r1 - r0;
            let (cw, nw) = rw.split_at_mut(cnt * dst_w_rb);
            let (cs, ns) = rs.split_at_mut(cnt * dst_sb_rb);
            let (cb, nb) = rb.split_at_mut(cnt * dst_sb_rb);
            rw = nw;
            rs = ns;
            rb = nb;
            let start = r0;
            scope.spawn(move || {
                let mut f32_row = vec![0.0f32; k];
                for lr in 0..cnt {
                    let r = start + lr;
                    crate::lora::dequant_mlx_row_f32(
                        &w.raw[r * src_w_rb..(r + 1) * src_w_rb],
                        &s.raw[r * src_sb_rb..(r + 1) * src_sb_rb],
                        &b.raw[r * src_sb_rb..(r + 1) * src_sb_rb],
                        sb_is_f16,
                        k,
                        src_bits as usize,
                        src_gs,
                        &mut f32_row,
                    );
                    crate::lora::quantize_mlx_row_f32(
                        &f32_row,
                        false,
                        dst_bits as usize,
                        64,
                        &mut cw[lr * dst_w_rb..(lr + 1) * dst_w_rb],
                        &mut cs[lr * dst_sb_rb..(lr + 1) * dst_sb_rb],
                        &mut cb[lr * dst_sb_rb..(lr + 1) * dst_sb_rb],
                    );
                }
            });
            r0 = r1;
        }
    });
    (out_w, out_s, out_b)
}

fn quant_float_to_gs64_bf16(
    vals: &[f32],
    total_rows: usize,
    k: usize,
    dst_bits: u8,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let dst_w_rb = (k * dst_bits as usize) / 8;
    let dst_sb_rb = (k / 64) * 2;
    let mut out_w = vec![0u8; total_rows * dst_w_rb];
    let mut out_s = vec![0u8; total_rows * dst_sb_rb];
    let mut out_b = vec![0u8; total_rows * dst_sb_rb];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(1, 16);
    let rows_per_t = total_rows.div_ceil(n_threads).max(1);
    std::thread::scope(|scope| {
        let mut rw = out_w.as_mut_slice();
        let mut rs = out_s.as_mut_slice();
        let mut rb = out_b.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < total_rows {
            let r1 = (r0 + rows_per_t).min(total_rows);
            let cnt = r1 - r0;
            let (cw, nw) = rw.split_at_mut(cnt * dst_w_rb);
            let (cs, ns) = rs.split_at_mut(cnt * dst_sb_rb);
            let (cb, nb) = rb.split_at_mut(cnt * dst_sb_rb);
            rw = nw;
            rs = ns;
            rb = nb;
            let start = r0;
            scope.spawn(move || {
                for lr in 0..cnt {
                    let r = start + lr;
                    crate::lora::quantize_mlx_row_f32(
                        &vals[r * k..(r + 1) * k],
                        false,
                        dst_bits as usize,
                        64,
                        &mut cw[lr * dst_w_rb..(lr + 1) * dst_w_rb],
                        &mut cs[lr * dst_sb_rb..(lr + 1) * dst_sb_rb],
                        &mut cb[lr * dst_sb_rb..(lr + 1) * dst_sb_rb],
                    );
                }
            });
            r0 = r1;
        }
    });
    (out_w, out_s, out_b)
}

fn widen_mlx_to_u8(w_raw: &[u8], total_rows: usize, k: usize, bits: u8) -> Vec<u8> {
    if bits == 8 {
        return w_raw.to_vec();
    }
    let mut out = vec![0u8; total_rows * k];
    let row_w_bytes = (k * bits as usize) / 8;
    let mask = (1u32 << bits) - 1;
    for r in 0..total_rows {
        let src = &w_raw[r * row_w_bytes..(r + 1) * row_w_bytes];
        let dst = &mut out[r * k..(r + 1) * k];
        if bits == 4 {
            for (i, &byte) in src.iter().enumerate() {
                dst[i * 2] = byte & 0x0F;
                dst[i * 2 + 1] = byte >> 4;
            }
        } else {
            let words = row_w_bytes / 4;
            for i in 0..k {
                let bit = i * bits as usize;
                let wi = bit >> 5;
                let sh = bit & 31;
                let w0 = u32::from_le_bytes([src[wi * 4], src[wi * 4 + 1], src[wi * 4 + 2], src[wi * 4 + 3]]);
                let mut v = w0 >> sh;
                if sh + (bits as usize) > 32 && wi + 1 < words {
                    let w1 = u32::from_le_bytes([
                        src[(wi + 1) * 4],
                        src[(wi + 1) * 4 + 1],
                        src[(wi + 1) * 4 + 2],
                        src[(wi + 1) * 4 + 3],
                    ]);
                    v |= w1 << (32 - sh);
                }
                dst[i] = (v & mask) as u8;
            }
        }
    }
    out
}

fn dequant_affine_to_f16(
    w: &LoadedTensor,
    s: &LoadedTensor,
    b: &LoadedTensor,
    expected_k: Option<usize>,
) -> Result<Vec<u16>, String> {
    let (total_rows, k, bits, gs) = detect_mlx_bits_gs(w, s, expected_k)?;
    let sb_is_f16 = s.dtype == "F16";
    let w_rb = (k * bits as usize) / 8;
    let sb_rb = (k / gs) * 2;
    let mut out = vec![0u16; total_rows * k];
    let mut f32_row = vec![0.0f32; k];
    for r in 0..total_rows {
        crate::lora::dequant_mlx_row_f32(
            &w.raw[r * w_rb..(r + 1) * w_rb],
            &s.raw[r * sb_rb..(r + 1) * sb_rb],
            &b.raw[r * sb_rb..(r + 1) * sb_rb],
            sb_is_f16,
            k,
            bits as usize,
            gs,
            &mut f32_row,
        );
        for i in 0..k {
            out[r * k + i] = f32_to_f16(f32_row[i]);
        }
    }
    Ok(out)
}

/// Detect whether Qwen4 RMSNorm weights are stored zero-centered (`w`, requiring `1 + w`)
/// vs pre-folded (`1 + w`). Layer-0 `attn_hyper_connection.hc_norm.weight` has mean ~`0.0`
/// (e.g. `-0.06`) when zero-centered and ~`+1.0` (e.g. `+0.94`) when pre-folded.
fn detect_fold_one_from_hc_norm(hc_norm_vals: &[f32]) -> bool {
    if hc_norm_vals.is_empty() {
        return false;
    }
    let mean: f64 =
        hc_norm_vals.iter().map(|&v| v as f64).sum::<f64>() / hc_norm_vals.len() as f64;
    mean < 0.45
}

struct ArenaLoader<'a> {
    ctx: &'a mut Metal4Context,
    model_dir: &'a Path,
    weight_map: &'a HashMap<String, String>,
    file_headers: &'a HashMap<String, (usize, HashMap<String, SfMeta>)>,
    files: HashMap<String, File>,
    p_pack_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_pack_q4_gu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_pack_q5: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_pack_q6_to_q8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_pack_q8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_pack_q8_gu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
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
        let p_pack_q5 = ctx.make_pipeline(&lib, "pack_q5_rows", false, None)?;
        let p_pack_q6_to_q8 = ctx.make_pipeline(&lib, "pack_q6_to_q8_rows", false, None)?;
        let p_pack_q8 = ctx.make_pipeline(&lib, "pack_q8_rows", false, None)?;
        let p_pack_q8_gu = ctx.make_pipeline(&lib, "pack_q8_gate_up_rows", false, None)?;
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
            p_pack_q5,
            p_pack_q6_to_q8,
            p_pack_q8,
            p_pack_q8_gu,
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
        let ArenaBatchBuilder {
            staging_bytes,
            raw_copies,
            q4_jobs,
            gu_jobs,
            priv_cursor,
            ..
        } = b;
        let priv_size = align256(priv_cursor.max(256));
        let stg_size = align256(staging_bytes.len().max(256));

        let priv_buf = self.ctx.alloc_private(priv_size)?;
        // Wrap transient staging/upload buffers in an inner autorelease pool + temporary
        // residency set so ~25 GB of weight staging buffers release immediately after each batch
        // instead of lingering inside `load_model`'s outer pool.
        let staging_result: Result<(), String> = objc2::rc::autoreleasepool(|_| {
            let stg_buf = self.ctx.alloc_shared_untracked(stg_size)?;
            if !staging_bytes.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        staging_bytes.as_ptr(),
                        stg_buf.contents().as_ptr() as *mut u8,
                        staging_bytes.len(),
                    );
                }
            }
            let n_jobs = raw_copies.len() + q4_jobs.len() + gu_jobs.len();
            let args_buf = self.ctx.alloc_shared_untracked((n_jobs.max(1)) * 64)?;
            let staging_rs = self.ctx.new_residency_set(4)?;
            staging_rs.add_buffer(&stg_buf);
            staging_rs.add_buffer(&args_buf);
            staging_rs.commit();
            staging_rs.request_residency();
            // Commit newly allocated priv_buf to primary residency set BEFORE encoding!
            self.ctx.commit_residency();

            let cb = self.ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
            let enc = cb.computeCommandEncoder().ok_or("pack encoder failed")?;

            // 1. Copy raw FP32/FP16 blobs from staging to private via copy_raw_u32
            let args_ptr = args_buf.contents().as_ptr() as *mut u8;
            let mut job_idx = 0usize;

            if !raw_copies.is_empty() {
                enc.setComputePipelineState(&self.p_copy_u32);
                for (s_off, p_off, len) in &raw_copies {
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
            if !raw_copies.is_empty() && (!q4_jobs.is_empty() || !gu_jobs.is_empty()) {
                self.ctx.barrier_dispatch(&enc);
            }

            // 2. Pack quantized matrices (Q4 / Q5 / Q6->Q8 / Q8)
            if !q4_jobs.is_empty() {
                for j in &q4_jobs {
                    let pso = match (j.src_bits, j.dst_bits) {
                        (4, 4) => &self.p_pack_q4,
                        (5, 5) => &self.p_pack_q5,
                        (6, 8) => &self.p_pack_q6_to_q8,
                        (8, 8) => &self.p_pack_q8,
                        (s, d) => {
                            enc.endEncoding();
                            staging_rs.remove_all();
                            staging_rs.commit();
                            staging_rs.end_residency();
                            return Err(format!("Unsupported pack job {s}-bit -> {d}-bit"));
                        }
                    };
                    enc.setComputePipelineState(pso);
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

            if !gu_jobs.is_empty() {
                for j in &gu_jobs {
                    let pso = match j.dst_bits {
                        4 => &self.p_pack_q4_gu,
                        8 => &self.p_pack_q8_gu,
                        d => {
                            enc.endEncoding();
                            staging_rs.remove_all();
                            staging_rs.commit();
                            staging_rs.end_residency();
                            return Err(format!("Unsupported gate_up pack bit-width {d}"));
                        }
                    };
                    enc.setComputePipelineState(pso);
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
            let wait_res = self.ctx.submit_and_wait4(&cb);
            staging_rs.remove_all();
            staging_rs.commit();
            staging_rs.end_residency();
            wait_res
        });
        staging_result?;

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
    src_bits: u8,
    dst_bits: u8,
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
    dst_bits: u8,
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

    fn stage_q4_dequant_f16(&mut self, prefix: &str, expected_k: usize) -> Result<u64, String> {
        let sk = format!("{prefix}.scales");
        let vals = if self.loader.weight_map.contains_key(&sk) {
            let w = self.loader.read_tensor(&format!("{prefix}.weight"))?;
            let s = self.loader.read_tensor(&sk)?;
            let b = self.loader.read_tensor(&format!("{prefix}.biases"))?;
            dequant_affine_to_f16(&w, &s, &b, Some(expected_k))?
        } else {
            let w = self.loader.read_tensor(&format!("{prefix}.weight"))?;
            w.to_f16_vec()?
        };
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 2) };
        Ok(self.stage_raw_bytes(bytes))
    }

    fn stage_router_fp16(&mut self, layer_prefix: &str, hidden_size: usize) -> Result<u64, String> {
        let g_key = format!("{layer_prefix}.mlp.gate.weight");
        let g_s_key = format!("{layer_prefix}.mlp.gate.scales");
        let mut fp16 = if self.loader.weight_map.contains_key(&g_s_key) {
            let w = self.loader.read_tensor(&g_key)?;
            let s = self.loader.read_tensor(&g_s_key)?;
            let b = self.loader.read_tensor(&format!("{layer_prefix}.mlp.gate.biases"))?;
            dequant_affine_to_f16(&w, &s, &b, Some(hidden_size))?
        } else {
            let gate = self.loader.read_tensor(&g_key)?;
            gate.to_f16_vec()?
        };
        // Append shared_expert_gate as final router row (index `num_experts`)
        let sg_key = format!("{layer_prefix}.mlp.shared_expert_gate.weight");
        let sg_s_key = format!("{layer_prefix}.mlp.shared_expert_gate.scales");
        if self.loader.weight_map.contains_key(&sg_s_key) {
            let w = self.loader.read_tensor(&sg_key)?;
            let s = self.loader.read_tensor(&sg_s_key)?;
            let b = self
                .loader
                .read_tensor(&format!("{layer_prefix}.mlp.shared_expert_gate.biases"))?;
            let sh = dequant_affine_to_f16(&w, &s, &b, Some(hidden_size))?;
            fp16.extend_from_slice(&sh);
        } else {
            let w = self.loader.read_tensor(&sg_key)?;
            let sh = w.to_f16_vec()?;
            fp16.extend_from_slice(&sh);
        }
        let bytes = unsafe { std::slice::from_raw_parts(fp16.as_ptr() as *const u8, fp16.len() * 2) };
        Ok(self.stage_raw_bytes(bytes))
    }

    fn stage_quant(&mut self, prefix: &str, expected_k: usize, target_bits: usize) -> Result<QWeight, String> {
        let dst_bits = target_bits as u8;
        let sk = format!("{prefix}.scales");
        let (total_rows, k, w_off, s_off, b_off, job_src_bits) =
            if self.loader.weight_map.contains_key(&sk) {
                let w = self.loader.read_tensor(&format!("{prefix}.weight"))?;
                let s = self.loader.read_tensor(&sk)?;
                let b = self.loader.read_tensor(&format!("{prefix}.biases"))?;
                let (total_rows, k, src_bits, src_gs) = detect_mlx_bits_gs(&w, &s, Some(expected_k))?;
                if src_gs == 64 && s.dtype == "BF16" && b.dtype == "BF16" {
                    let (w_off, job_src_bits) =
                        if src_bits == dst_bits || (src_bits == 6 && dst_bits == 8) {
                            (self.push_staging(&w.raw), src_bits)
                        } else if dst_bits == 8 {
                            let widened = widen_mlx_to_u8(&w.raw, total_rows, k, src_bits);
                            (self.push_staging(&widened), 8u8)
                        } else {
                            return Err(format!(
                                "Cannot pack `{prefix}` from {src_bits}-bit into {dst_bits}-bit target slot"
                            ));
                        };
                    let s_off = self.push_staging(&s.raw);
                    let b_off = self.push_staging(&b.raw);
                    (total_rows, k, w_off, s_off, b_off, job_src_bits)
                } else {
                    // Auto-regroup non-64 group_size (32/128) or F16 scales/biases into native gs=64 BF16!
                    let (rw, rs, rb) =
                        requant_mlx_to_gs64_bf16(&w, &s, &b, total_rows, k, src_bits, src_gs, dst_bits);
                    let w_off = self.push_staging(&rw);
                    let s_off = self.push_staging(&rs);
                    let b_off = self.push_staging(&rb);
                    (total_rows, k, w_off, s_off, b_off, dst_bits)
                }
            } else {
                // Unquantized BF16/F16/F32 weight -> quantize directly to dst_bits (gs=64, BF16 s/b)
                let w = self.loader.read_tensor(&format!("{prefix}.weight"))?;
                let k = *w.shape.last().ok_or("bad float weight shape")?;
                let total_rows: usize = w.shape[..w.shape.len() - 1].iter().product();
                let vals = w.to_f32_vec(false)?;
                let (rw, rs, rb) = quant_float_to_gs64_bf16(&vals, total_rows, k, dst_bits);
                let w_off = self.push_staging(&rw);
                let s_off = self.push_staging(&rs);
                let b_off = self.push_staging(&rb);
                (total_rows, k, w_off, s_off, b_off, dst_bits)
            };
        let group_bytes = match dst_bits {
            4 => 36usize,
            5 => 44usize,
            8 => 68usize,
            _ => return Err(format!("Unsupported target_bits {dst_bits}")),
        };
        let dst_bytes = total_rows * (k / 64) * group_bytes;
        let dst_off = self.alloc_priv(dst_bytes);
        self.q4_jobs.push(PackQ4Job {
            w_off,
            s_off,
            b_off,
            dst_off,
            total_rows: total_rows as u32,
            k: k as u32,
            src_bits: job_src_bits,
            dst_bits,
        });
        Ok(QWeight {
            packed: dst_off as u64,
            m: total_rows as u32,
            k: k as u32,
        })
    }

    fn stage_quant_gate_up(
        &mut self,
        gate_prefix: &str,
        up_prefix: &str,
        expected_k: usize,
        target_bits: usize,
    ) -> Result<QWeight, String> {
        let dst_bits = target_bits as u8;
        let stage_one = |loader: &ArenaLoader<'_>, pfx: &str| -> Result<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>), String> {
            let sk = format!("{pfx}.scales");
            if loader.weight_map.contains_key(&sk) {
                let w = loader.read_tensor(&format!("{pfx}.weight"))?;
                let s = loader.read_tensor(&sk)?;
                let b = loader.read_tensor(&format!("{pfx}.biases"))?;
                let (total_rows, k, src_bits, src_gs) = detect_mlx_bits_gs(&w, &s, Some(expected_k))?;
                if src_gs == 64 && s.dtype == "BF16" && b.dtype == "BF16" {
                    let w_bytes = if src_bits == dst_bits {
                        w.raw
                    } else if dst_bits == 8 {
                        widen_mlx_to_u8(&w.raw, total_rows, k, src_bits)
                    } else {
                        return Err(format!("Cannot pack `{pfx}` ({src_bits}-bit) into {dst_bits}-bit"));
                    };
                    Ok((total_rows, k, w_bytes, s.raw, b.raw))
                } else {
                    let (rw, rs, rb) =
                        requant_mlx_to_gs64_bf16(&w, &s, &b, total_rows, k, src_bits, src_gs, dst_bits);
                    Ok((total_rows, k, rw, rs, rb))
                }
            } else {
                let w = loader.read_tensor(&format!("{pfx}.weight"))?;
                let k = *w.shape.last().ok_or("bad float weight shape")?;
                let total_rows: usize = w.shape[..w.shape.len() - 1].iter().product();
                let vals = w.to_f32_vec(false)?;
                let (rw, rs, rb) = quant_float_to_gs64_bf16(&vals, total_rows, k, dst_bits);
                Ok((total_rows, k, rw, rs, rb))
            }
        };
        let (total_rows, k, gw, gs, gb) = stage_one(self.loader, gate_prefix)?;
        let (_, _, uw, us, ub) = stage_one(self.loader, up_prefix)?;
        let gw_off = self.push_staging(&gw);
        let gs_off = self.push_staging(&gs);
        let gb_off = self.push_staging(&gb);
        let uw_off = self.push_staging(&uw);
        let us_off = self.push_staging(&us);
        let ub_off = self.push_staging(&ub);
        let group_bytes = match dst_bits {
            4 => 36usize,
            8 => 68usize,
            _ => return Err(format!("Unsupported gate_up target_bits {dst_bits}")),
        };
        let dst_bytes = total_rows * 2 * (k / 64) * group_bytes;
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
            dst_bits,
        });
        Ok(QWeight {
            packed: dst_off as u64,
            m: total_rows as u32,
            k: k as u32,
        })
    }

    fn stage_quant_concat(
        &mut self,
        first_prefix: &str,
        second_prefix: &str,
        expected_k: usize,
        target_bits: usize,
    ) -> Result<QWeight, String> {
        let dst_bits = target_bits as u8;
        let read_part = |loader: &ArenaLoader<'_>, pfx: &str| -> Result<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>, u8), String> {
            let sk = format!("{pfx}.scales");
            if loader.weight_map.contains_key(&sk) {
                let w = loader.read_tensor(&format!("{pfx}.weight"))?;
                let s = loader.read_tensor(&sk)?;
                let b = loader.read_tensor(&format!("{pfx}.biases"))?;
                let (rows, k, src_bits, src_gs) = detect_mlx_bits_gs(&w, &s, Some(expected_k))?;
                if src_gs == 64 && s.dtype == "BF16" && b.dtype == "BF16" {
                    let (w_bytes, job_bits) = if src_bits == dst_bits || (src_bits == 6 && dst_bits == 8) {
                        (w.raw, src_bits)
                    } else if dst_bits == 8 {
                        (widen_mlx_to_u8(&w.raw, rows, k, src_bits), 8u8)
                    } else {
                        return Err(format!("Cannot pack `{pfx}` ({src_bits}-bit) into {dst_bits}-bit"));
                    };
                    Ok((rows, k, w_bytes, s.raw, b.raw, job_bits))
                } else {
                    let (rw, rs, rb) =
                        requant_mlx_to_gs64_bf16(&w, &s, &b, rows, k, src_bits, src_gs, dst_bits);
                    Ok((rows, k, rw, rs, rb, dst_bits))
                }
            } else {
                let w = loader.read_tensor(&format!("{pfx}.weight"))?;
                let k = *w.shape.last().ok_or("bad float weight shape")?;
                let rows: usize = w.shape[..w.shape.len() - 1].iter().product();
                let vals = w.to_f32_vec(false)?;
                let (rw, rs, rb) = quant_float_to_gs64_bf16(&vals, rows, k, dst_bits);
                Ok((rows, k, rw, rs, rb, dst_bits))
            }
        };
        let (rows_a, k_a, mut wa, mut sa, mut ba, bits_a) = read_part(self.loader, first_prefix)?;
        let (rows_b, k_b, mut wb, sb, bb, bits_b) = read_part(self.loader, second_prefix)?;
        if k_a != k_b {
            return Err(format!(
                "Cannot concat `{first_prefix}` (k={k_a}) with `{second_prefix}` (k={k_b})"
            ));
        }
        let job_src_bits = if bits_a == bits_b {
            bits_a
        } else if dst_bits == 8 {
            if bits_a != 8 {
                wa = widen_mlx_to_u8(&wa, rows_a, k_a, bits_a);
            }
            if bits_b != 8 {
                wb = widen_mlx_to_u8(&wb, rows_b, k_b, bits_b);
            }
            8u8
        } else {
            return Err(format!(
                "Mismatched src_bits ({bits_a} vs {bits_b}) concatenating `{first_prefix}` and `{second_prefix}`"
            ));
        };
        wa.extend_from_slice(&wb);
        sa.extend_from_slice(&sb);
        ba.extend_from_slice(&bb);
        let total_rows = rows_a + rows_b;
        let w_off = self.push_staging(&wa);
        let s_off = self.push_staging(&sa);
        let b_off = self.push_staging(&ba);
        let group_bytes = match dst_bits {
            4 => 36usize,
            5 => 44usize,
            8 => 68usize,
            _ => return Err(format!("Unsupported target_bits {dst_bits}")),
        };
        let dst_bytes = total_rows * (k_a / 64) * group_bytes;
        let dst_off = self.alloc_priv(dst_bytes);
        self.q4_jobs.push(PackQ4Job {
            w_off,
            s_off,
            b_off,
            dst_off,
            total_rows: total_rows as u32,
            k: k_a as u32,
            src_bits: job_src_bits,
            dst_bits,
        });
        Ok(QWeight {
            packed: dst_off as u64,
            m: total_rows as u32,
            k: k_a as u32,
        })
    }

    fn stage_hc(&mut self, prefix: &str, cfg: &Qwen4Config, ne_bits: usize) -> Result<HcWeights, String> {
        let hc_norm = self.stage_f32_tensor(&format!("{prefix}.hc_norm.weight"), self.loader.fold_one)?;
        let down_pfx = format!("{prefix}.input_mix_weight_down");
        let inject_pfx = format!("{prefix}.block_inject_weight");
        let down = if self.loader.weight_map.contains_key(&format!("{inject_pfx}.weight")) {
            self.stage_quant_concat(&down_pfx, &inject_pfx, cfg.hc_dim(), ne_bits)?
        } else {
            self.stage_quant(&down_pfx, cfg.hc_dim(), ne_bits)?
        };
        let up = self.stage_quant(&format!("{prefix}.input_mix_weight_up"), cfg.hc_lowrank, ne_bits)?;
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

        let model_prefix = if weight_map.keys().any(|k| k.starts_with("language_model.model.")) {
            "language_model.model."
        } else if weight_map.keys().any(|k| k.starts_with("model.language_model.")) {
            "model.language_model."
        } else {
            "model."
        };
        let lm_head_prefix = if weight_map.contains_key("language_model.lm_head.weight") {
            "language_model.lm_head"
        } else if weight_map.contains_key("lm_head.weight") {
            "lm_head"
        } else {
            "model.embed_tokens"
        };
        let mut fold_one = weight_map
            .keys()
            .any(|k| k.starts_with("model.language_model."));

        // Open zero-copy mmap PLE n-gram tables (stays on disk / OS page cache — saves ~12 GB RAM!)
        let ple_reader = if let Some(&ple_l) = cfg.ple_layer_indices.first() {
            Some(PleNgramReader::open(
                model_dir,
                cfg,
                ple_l,
                0,
                model_prefix,
                &weight_map,
                &file_headers,
            )?)
        } else {
            None
        };

        let mut loader = ArenaLoader::new(ctx, model_dir, &weight_map, &file_headers, fold_one)?;
        if !fold_one {
            let probe_key = format!("{model_prefix}layers.0.attn_hyper_connection.hc_norm.weight");
            if let Ok(t) = loader.read_tensor(&probe_key) {
                if let Ok(vals) = t.to_f32_vec(false) {
                    fold_one = detect_fold_one_from_hc_norm(&vals);
                    loader.fold_one = fold_one;
                }
            }
        }

        let ne_bits = cfg.non_expert_bits;
        let egu_bits = cfg.expert_gu_bits;
        let edn_bits = cfg.expert_down_bits;
        let h_dim = cfg.hidden_size;
        let dn_v_dim = cfg.dn_v_dim();
        let fa_q_dim = cfg.fa_q_dim();

        // Arena 0: embed_tokens + lm_head + final hyper_connection_mixer
        let (embed_tokens, lm_head, final_hc) = {
            let rel = loader.run_arena_batch(|b| {
                let emb = b.stage_quant(&format!("{model_prefix}embed_tokens"), h_dim, ne_bits)?;
                let lm = b.stage_quant(lm_head_prefix, h_dim, ne_bits)?;
                let fhc = b.stage_hc(&format!("{model_prefix}hyper_connection_mixer"), cfg, ne_bits)?;
                Ok((emb, lm, fhc))
            })?;
            let base = loader
                .private_buffers
                .last()
                .ok_or_else(|| "missing private Metal buffer after staging embeddings".to_string())?
                .gpuAddress();
            (
                rebase_qw(rel.0, base),
                rebase_qw(rel.1, base),
                rebase_hc(rel.2, base),
            )
        };

        // Stream layers in 4-layer arenas (~1.8 GB per arena -> super low peak load RAM!)
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for chunk_start in (0..cfg.num_layers).step_by(4) {
            let chunk_end = (chunk_start + 4).min(cfg.num_layers);
            let rel_chunk = loader.run_arena_batch(|b| {
                let mut out = Vec::with_capacity(chunk_end - chunk_start);
                for i in chunk_start..chunk_end {
                    let lp = format!("{model_prefix}layers.{i}");
                    let attn_hc = b.stage_hc(&format!("{lp}.attn_hyper_connection"), cfg, ne_bits)?;
                    let mlp_hc = b.stage_hc(&format!("{lp}.mlp_hyper_connection"), cfg, ne_bits)?;

                    let attn = if cfg.layer_is_linear[i] {
                        let ap = format!("{lp}.linear_attn");
                        Qwen4AttnWeights::Linear {
                            in_proj_qkv: b.stage_quant(&format!("{ap}.in_proj_qkv"), h_dim, ne_bits)?,
                            in_proj_z: b.stage_quant(&format!("{ap}.in_proj_z"), h_dim, ne_bits)?,
                            in_proj_a_fp16: b.stage_q4_dequant_f16(&format!("{ap}.in_proj_a"), h_dim)?,
                            in_proj_b_fp16: b.stage_q4_dequant_f16(&format!("{ap}.in_proj_b"), h_dim)?,
                            conv_w: b.stage_f32_tensor(&format!("{ap}.conv1d.weight"), false)?,
                            a_log: b.stage_f32_tensor(&format!("{ap}.A_log"), false)?,
                            dt_bias: b.stage_f32_tensor(&format!("{ap}.dt_bias"), false)?,
                            norm_w: b.stage_f32_tensor(&format!("{ap}.norm.weight"), false)?,
                            out_proj: b.stage_quant(&format!("{ap}.out_proj"), dn_v_dim, ne_bits)?,
                        }
                    } else {
                        let ap = format!("{lp}.self_attn");
                        Qwen4AttnWeights::Full {
                            q_proj: b.stage_quant(&format!("{ap}.q_proj"), h_dim, ne_bits)?,
                            k_proj: b.stage_quant(&format!("{ap}.k_proj"), h_dim, ne_bits)?,
                            v_proj: b.stage_quant(&format!("{ap}.v_proj"), h_dim, ne_bits)?,
                            idx_qk_proj: b.stage_quant(&format!("{ap}.indexer.index_qk_proj"), h_dim, ne_bits)?,
                            q_norm: b.stage_f32_tensor(&format!("{ap}.q_norm.weight"), b.loader.fold_one)?,
                            k_norm: b.stage_f32_tensor(&format!("{ap}.k_norm.weight"), b.loader.fold_one)?,
                            idx_q_norm: b.stage_f32_tensor(&format!("{ap}.indexer.q_layernorm.weight"), b.loader.fold_one)?,
                            idx_k_norm: b.stage_f32_tensor(&format!("{ap}.indexer.k_layernorm.weight"), b.loader.fold_one)?,
                            o_proj: b.stage_quant(&format!("{ap}.o_proj"), fa_q_dim, ne_bits)?,
                        }
                    };

                    let router_fp16 = b.stage_router_fp16(&lp, h_dim)?;
                    let sw_gate_up = b.stage_quant_gate_up(
                        &format!("{lp}.mlp.switch_mlp.gate_proj"),
                        &format!("{lp}.mlp.switch_mlp.up_proj"),
                        h_dim,
                        egu_bits,
                    )?;
                    let sw_down = b.stage_quant(
                        &format!("{lp}.mlp.switch_mlp.down_proj"),
                        cfg.moe_intermediate_size,
                        edn_bits,
                    )?;
                    let sh_gate_up = b.stage_quant_gate_up(
                        &format!("{lp}.mlp.shared_expert.gate_proj"),
                        &format!("{lp}.mlp.shared_expert.up_proj"),
                        h_dim,
                        ne_bits,
                    )?;
                    let sh_down = b.stage_quant(
                        &format!("{lp}.mlp.shared_expert.down_proj"),
                        cfg.shared_expert_intermediate_size,
                        ne_bits,
                    )?;

                    let ple = if cfg.ple_layer_indices.contains(&i) {
                        let pp = format!("{lp}.ple");
                        Some(PleLayerWeights {
                            key_proj: b.stage_quant(&format!("{pp}.key_proj"), h_dim, ne_bits)?,
                            val_proj: b.stage_quant(&format!("{pp}.value_proj"), h_dim, ne_bits)?,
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

            let base = loader
                .private_buffers
                .last()
                .ok_or_else(|| "missing private Metal buffer after staging embeddings".to_string())?
                .gpuAddress();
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

    fn load_gguf(
        ctx: &mut Metal4Context,
        gguf_path: &Path,
        cfg: &Qwen4Config,
    ) -> Result<(Self, Option<PleNgramReader>), String> {
        use crate::gguf::{
            dequant_row_f32, ggml_row_bytes, quantize_row_to_packed_q4_bf16,
            quantize_row_to_packed_q5_bf16, quantize_row_to_packed_q8_bf16, GgufFile,
        };
        let t0 = Instant::now();
        let gguf = GgufFile::open(gguf_path)?;
        let file = File::open(gguf_path)
            .map_err(|e| format!("open GGUF {}: {e}", gguf_path.display()))?;

        let ple_reader = if !cfg.ple_layer_indices.is_empty()
            && gguf.tensors.contains_key("per_layer_token_embd.weight")
        {
            Some(PleNgramReader::open_gguf(&gguf, cfg)?)
        } else {
            None
        };

        let lib = ctx.compile_library(PACK_SHADER)?;
        let p_copy_u32 = ctx.make_pipeline(&lib, "copy_raw_u32", false, None)?;
        let mut private_buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();
        let mut total_weight_bytes = 0u64;

        let read_gguf_f32_all = |name: &str| -> Result<Vec<f32>, String> {
            let ti = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("Missing GGUF tensor `{name}`"))?;
            let n_elems: usize = ti.dims.iter().copied().product();
            let mut raw = vec![0u8; ti.byte_len];
            file.read_exact_at(&mut raw, gguf.data_offset + ti.rel_offset)
                .map_err(|e| format!("read GGUF `{name}`: {e}"))?;
            let mut out = vec![0.0f32; n_elems];
            dequant_row_f32(ti.ggml_type, &raw, &mut out)?;
            Ok(out)
        };

        let quant_packed_rows = |name: &str,
                                 row_start: usize,
                                 row_count: usize,
                                 k: usize,
                                 dst_bits: usize|
         -> Result<Vec<u8>, String> {
            let ti = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("Missing GGUF tensor `{name}`"))?;
            let src_rb = ggml_row_bytes(ti.ggml_type, k)?;
            let mut raw = vec![0u8; row_count * src_rb];
            let byte_off = gguf.data_offset + ti.rel_offset + (row_start as u64) * (src_rb as u64);
            file.read_exact_at(&mut raw, byte_off)
                .map_err(|e| format!("read GGUF `{name}` rows {row_start}..{}: {e}", row_start + row_count))?;
            let gb = match dst_bits {
                4 => 36usize,
                5 => 44usize,
                8 => 68usize,
                _ => return Err(format!("Unsupported Qwen4 GGUF dst_bits={dst_bits}")),
            };
            let dst_rb = (k / 64) * gb;
            let mut out = vec![0u8; row_count * dst_rb];
            let ggml_ty = ti.ggml_type;
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .clamp(1, 16);
            let rows_per_t = row_count.div_ceil(n_threads).max(1);
            std::thread::scope(|scope| {
                let mut rem = out.as_mut_slice();
                let mut r0 = 0usize;
                while r0 < row_count {
                    let r1 = (r0 + rows_per_t).min(row_count);
                    let cnt = r1 - r0;
                    let (chunk, next) = rem.split_at_mut(cnt * dst_rb);
                    rem = next;
                    let raw_ref = &raw;
                    let start = r0;
                    scope.spawn(move || {
                        let mut f32_row = vec![0.0f32; k];
                        for lr in 0..cnt {
                            let r = start + lr;
                            let _ = dequant_row_f32(
                                ggml_ty,
                                &raw_ref[r * src_rb..(r + 1) * src_rb],
                                &mut f32_row,
                            );
                            let d = &mut chunk[lr * dst_rb..(lr + 1) * dst_rb];
                            match dst_bits {
                                4 => quantize_row_to_packed_q4_bf16(&f32_row, d),
                                5 => quantize_row_to_packed_q5_bf16(&f32_row, d),
                                _ => quantize_row_to_packed_q8_bf16(&f32_row, d),
                            }
                        }
                    });
                    r0 = r1;
                }
            });
            Ok(out)
        };

        let quant_packed_gate_up = |g_name: &str,
                                    u_name: &str,
                                    row_count: usize,
                                    k: usize,
                                    dst_bits: usize|
         -> Result<Vec<u8>, String> {
            let tg = gguf
                .tensors
                .get(g_name)
                .ok_or_else(|| format!("Missing GGUF tensor `{g_name}`"))?;
            let tu = gguf
                .tensors
                .get(u_name)
                .ok_or_else(|| format!("Missing GGUF tensor `{u_name}`"))?;
            let g_rb = ggml_row_bytes(tg.ggml_type, k)?;
            let u_rb = ggml_row_bytes(tu.ggml_type, k)?;
            let mut g_raw = vec![0u8; row_count * g_rb];
            let mut u_raw = vec![0u8; row_count * u_rb];
            file.read_exact_at(&mut g_raw, gguf.data_offset + tg.rel_offset)
                .map_err(|e| format!("read GGUF `{g_name}`: {e}"))?;
            file.read_exact_at(&mut u_raw, gguf.data_offset + tu.rel_offset)
                .map_err(|e| format!("read GGUF `{u_name}`: {e}"))?;
            let gb = if dst_bits == 8 { 68usize } else { 36usize };
            let half_rb = (k / 64) * gb;
            let full_rb = half_rb * 2;
            let mut out = vec![0u8; row_count * full_rb];
            let g_ty = tg.ggml_type;
            let u_ty = tu.ggml_type;
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .clamp(1, 16);
            let rows_per_t = row_count.div_ceil(n_threads).max(1);
            std::thread::scope(|scope| {
                let mut rem = out.as_mut_slice();
                let mut r0 = 0usize;
                while r0 < row_count {
                    let r1 = (r0 + rows_per_t).min(row_count);
                    let cnt = r1 - r0;
                    let (chunk, next) = rem.split_at_mut(cnt * full_rb);
                    rem = next;
                    let gr = &g_raw;
                    let ur = &u_raw;
                    let start = r0;
                    scope.spawn(move || {
                        let mut f32_row = vec![0.0f32; k];
                        for lr in 0..cnt {
                            let r = start + lr;
                            let _ = dequant_row_f32(
                                g_ty,
                                &gr[r * g_rb..(r + 1) * g_rb],
                                &mut f32_row,
                            );
                            let dg = &mut chunk[lr * full_rb..lr * full_rb + half_rb];
                            if dst_bits == 8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, dg);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, dg);
                            }
                            let _ = dequant_row_f32(
                                u_ty,
                                &ur[r * u_rb..(r + 1) * u_rb],
                                &mut f32_row,
                            );
                            let du = &mut chunk[lr * full_rb + half_rb..(lr + 1) * full_rb];
                            if dst_bits == 8 {
                                quantize_row_to_packed_q8_bf16(&f32_row, du);
                            } else {
                                quantize_row_to_packed_q4_bf16(&f32_row, du);
                            }
                        }
                    });
                    r0 = r1;
                }
            });
            Ok(out)
        };

        let read_gguf_f16_rows =
            |name: &str, row_start: usize, row_count: usize, k: usize| -> Result<Vec<u16>, String> {
                let ti = gguf
                    .tensors
                    .get(name)
                    .ok_or_else(|| format!("Missing GGUF tensor `{name}`"))?;
                let src_rb = ggml_row_bytes(ti.ggml_type, k)?;
                let mut raw = vec![0u8; row_count * src_rb];
                let byte_off =
                    gguf.data_offset + ti.rel_offset + (row_start as u64) * (src_rb as u64);
                file.read_exact_at(&mut raw, byte_off)
                    .map_err(|e| format!("read GGUF `{name}`: {e}"))?;
                let mut f32_row = vec![0.0f32; k];
                let mut out = Vec::with_capacity(row_count * k);
                for r in 0..row_count {
                    dequant_row_f32(ti.ggml_type, &raw[r * src_rb..(r + 1) * src_rb], &mut f32_row)?;
                    for &v in &f32_row {
                        out.push(f32_to_f16(v));
                    }
                }
                Ok(out)
            };

        let mut upload_arena = |staging: Vec<u8>| -> Result<u64, String> {
            let sz = align256(staging.len().max(256));
            let priv_buf = ctx.alloc_private(sz)?;
            let copy_res: Result<(), String> = objc2::rc::autoreleasepool(|_| {
                let stg_buf = ctx.alloc_shared_untracked(sz)?;
                if !staging.is_empty() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            staging.as_ptr(),
                            stg_buf.contents().as_ptr() as *mut u8,
                            staging.len(),
                        );
                    }
                }
                let args_buf = ctx.alloc_shared_untracked(64)?;
                let count_u32 = ((staging.len() + 3) / 4) as u32;
                unsafe {
                    *(args_buf.contents().as_ptr() as *mut u32) = count_u32;
                }
                let staging_rs = ctx.new_residency_set(4)?;
                staging_rs.add_buffer(&stg_buf);
                staging_rs.add_buffer(&args_buf);
                staging_rs.commit();
                staging_rs.request_residency();
                ctx.commit_residency();
                let cb = ctx.new_command_buffer4_with_extra_residency(&staging_rs)?;
                let enc = cb.computeCommandEncoder().ok_or("gguf copy encoder failed")?;
                enc.setComputePipelineState(&p_copy_u32);
                ctx.bind_buf(&stg_buf, 0, 0);
                ctx.bind_buf(&priv_buf, 0, 1);
                ctx.bind_buf(&args_buf, 0, 2);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(((count_u32 as usize) + 255) / 256, 1, 1),
                    mtl_size(256, 1, 1),
                );
                enc.endEncoding();
                let wait_res = ctx.submit_and_wait4(&cb);
                staging_rs.remove_all();
                staging_rs.commit();
                staging_rs.end_residency();
                wait_res
            });
            copy_res?;
            let base = priv_buf.gpuAddress();
            total_weight_bytes += sz as u64;
            private_buffers.push(priv_buf);
            Ok(base)
        };

        let push_bytes = |arena: &mut Vec<u8>, bytes: &[u8]| -> u64 {
            let off = align256(arena.len());
            arena.resize(off, 0);
            arena.extend_from_slice(bytes);
            off as u64
        };
        let push_f32s = |arena: &mut Vec<u8>, vals: &[f32]| -> u64 {
            let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
            push_bytes(arena, bytes)
        };
        let push_f16s = |arena: &mut Vec<u8>, vals: &[u16]| -> u64 {
            let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 2) };
            push_bytes(arena, bytes)
        };

        let ne_bits = cfg.non_expert_bits;
        let egu_bits = cfg.expert_gu_bits;
        let edn_bits = cfg.expert_down_bits;
        let h_dim = cfg.hidden_size;
        let hc_dim = cfg.hc_dim();

        // Arena 0: embed_tokens + lm_head + final hyper_connection_mixer
        let (embed_tokens, lm_head, final_hc) = {
            let mut arena = Vec::new();
            let emb_b = quant_packed_rows("token_embd.weight", 0, cfg.vocab_size, h_dim, ne_bits)?;
            let emb_off = push_bytes(&mut arena, &emb_b);
            let lm_name = if gguf.tensors.contains_key("output.weight") {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            let lm_b = quant_packed_rows(lm_name, 0, cfg.vocab_size, h_dim, ne_bits)?;
            let lm_off = push_bytes(&mut arena, &lm_b);
            let fhc_norm = push_f32s(&mut arena, &read_gguf_f32_all("output_hc_norm.weight")?);
            let fhc_down_b = quant_packed_rows("output_hc_down.weight", 0, cfg.hc_lowrank, hc_dim, ne_bits)?;
            let fhc_down = QWeight {
                packed: push_bytes(&mut arena, &fhc_down_b),
                m: cfg.hc_lowrank as u32,
                k: hc_dim as u32,
            };
            let fhc_up_b = quant_packed_rows("output_hc_up.weight", 0, hc_dim, cfg.hc_lowrank, ne_bits)?;
            let fhc_up = QWeight {
                packed: push_bytes(&mut arena, &fhc_up_b),
                m: hc_dim as u32,
                k: cfg.hc_lowrank as u32,
            };
            let base = upload_arena(arena)?;
            (
                rebase_qw(
                    QWeight {
                        packed: emb_off,
                        m: cfg.vocab_size as u32,
                        k: h_dim as u32,
                    },
                    base,
                ),
                rebase_qw(
                    QWeight {
                        packed: lm_off,
                        m: cfg.vocab_size as u32,
                        k: h_dim as u32,
                    },
                    base,
                ),
                rebase_hc(
                    HcWeights {
                        hc_norm: fhc_norm,
                        down: fhc_down,
                        up: fhc_up,
                    },
                    base,
                ),
            )
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for chunk_start in (0..cfg.num_layers).step_by(4) {
            let chunk_end = (chunk_start + 4).min(cfg.num_layers);
            let mut arena = Vec::new();
            let mut rel_chunk = Vec::with_capacity(chunk_end - chunk_start);

            for i in chunk_start..chunk_end {
                let stage_hc_gguf = |arena: &mut Vec<u8>, tag: &str| -> Result<HcWeights, String> {
                    let hc_norm =
                        push_f32s(arena, &read_gguf_f32_all(&format!("blk.{i}.hc_{tag}_norm.weight"))?);
                    let merged_name = format!("blk.{i}.hc_{tag}_down_inject.weight");
                    let down_b = if gguf.tensors.contains_key(&merged_name) {
                        quant_packed_rows(&merged_name, 0, cfg.hc_lowrank + cfg.hc_count, hc_dim, ne_bits)?
                    } else {
                        let mut d = quant_packed_rows(
                            &format!("blk.{i}.hc_{tag}_down.weight"),
                            0,
                            cfg.hc_lowrank,
                            hc_dim,
                            ne_bits,
                        )?;
                        let inj = quant_packed_rows(
                            &format!("blk.{i}.hc_{tag}_inject.weight"),
                            0,
                            cfg.hc_count,
                            hc_dim,
                            ne_bits,
                        )?;
                        d.extend_from_slice(&inj);
                        d
                    };
                    let down = QWeight {
                        packed: push_bytes(arena, &down_b),
                        m: (cfg.hc_lowrank + cfg.hc_count) as u32,
                        k: hc_dim as u32,
                    };
                    let up_b = quant_packed_rows(
                        &format!("blk.{i}.hc_{tag}_up.weight"),
                        0,
                        hc_dim,
                        cfg.hc_lowrank,
                        ne_bits,
                    )?;
                    let up = QWeight {
                        packed: push_bytes(arena, &up_b),
                        m: hc_dim as u32,
                        k: cfg.hc_lowrank as u32,
                    };
                    Ok(HcWeights { hc_norm, down, up })
                };

                let attn_hc = stage_hc_gguf(&mut arena, "attn")?;
                let mlp_hc = stage_hc_gguf(&mut arena, "ffn")?;

                let attn = if cfg.layer_is_linear[i] {
                    let qkv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                        + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                    let z_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                    let merged_qkvz = format!("blk.{i}.attn_qkv_gate.weight");
                    let (qkv_b, z_b) = if gguf.tensors.contains_key(&merged_qkvz) {
                        (
                            quant_packed_rows(&merged_qkvz, 0, qkv_dim, h_dim, ne_bits)?,
                            quant_packed_rows(&merged_qkvz, qkv_dim, z_dim, h_dim, ne_bits)?,
                        )
                    } else {
                        (
                            quant_packed_rows(&format!("blk.{i}.attn_qkv.weight"), 0, qkv_dim, h_dim, ne_bits)?,
                            quant_packed_rows(&format!("blk.{i}.attn_gate.weight"), 0, z_dim, h_dim, ne_bits)?,
                        )
                    };
                    let nv = cfg.linear_num_value_heads;
                    let merged_ba = format!("blk.{i}.ssm_beta_alpha.weight");
                    let (b_f16, a_f16) = if gguf.tensors.contains_key(&merged_ba) {
                        (
                            read_gguf_f16_rows(&merged_ba, 0, nv, h_dim)?,
                            read_gguf_f16_rows(&merged_ba, nv, nv, h_dim)?,
                        )
                    } else {
                        (
                            read_gguf_f16_rows(&format!("blk.{i}.ssm_beta.weight"), 0, nv, h_dim)?,
                            read_gguf_f16_rows(&format!("blk.{i}.ssm_alpha.weight"), 0, nv, h_dim)?,
                        )
                    };
                    let ssm_a_raw = read_gguf_f32_all(&format!("blk.{i}.ssm_a"))?;
                    // llama.cpp stores ssm_a = -exp(A_log) (negative); qwen4.metal expects A_log
                    let a_log_vals: Vec<f32> = ssm_a_raw
                        .into_iter()
                        .map(|v| if v < 0.0 { (-v).max(1e-30).ln() } else { v })
                        .collect();
                    let conv_vals = read_gguf_f32_all(&format!("blk.{i}.ssm_conv1d.weight"))?;
                    let dt_bias_vals = read_gguf_f32_all(&format!("blk.{i}.ssm_dt.bias"))?;
                    let norm_vals = read_gguf_f32_all(&format!("blk.{i}.ssm_norm.weight"))?;
                    let out_b = quant_packed_rows(
                        &format!("blk.{i}.ssm_out.weight"),
                        0,
                        h_dim,
                        z_dim,
                        ne_bits,
                    )?;
                    Qwen4AttnWeights::Linear {
                        in_proj_qkv: QWeight {
                            packed: push_bytes(&mut arena, &qkv_b),
                            m: qkv_dim as u32,
                            k: h_dim as u32,
                        },
                        in_proj_z: QWeight {
                            packed: push_bytes(&mut arena, &z_b),
                            m: z_dim as u32,
                            k: h_dim as u32,
                        },
                        in_proj_a_fp16: push_f16s(&mut arena, &a_f16),
                        in_proj_b_fp16: push_f16s(&mut arena, &b_f16),
                        conv_w: push_f32s(&mut arena, &conv_vals),
                        a_log: push_f32s(&mut arena, &a_log_vals),
                        dt_bias: push_f32s(&mut arena, &dt_bias_vals),
                        norm_w: push_f32s(&mut arena, &norm_vals),
                        out_proj: QWeight {
                            packed: push_bytes(&mut arena, &out_b),
                            m: h_dim as u32,
                            k: z_dim as u32,
                        },
                    }
                } else {
                    let q_dim = cfg.num_attention_heads * cfg.head_dim;
                    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                    let q_b = quant_packed_rows(
                        &format!("blk.{i}.attn_q.weight"),
                        0,
                        q_dim * 2,
                        h_dim,
                        ne_bits,
                    )?;
                    let k_b = quant_packed_rows(
                        &format!("blk.{i}.attn_k.weight"),
                        0,
                        kv_dim,
                        h_dim,
                        ne_bits,
                    )?;
                    let v_b = quant_packed_rows(
                        &format!("blk.{i}.attn_v.weight"),
                        0,
                        kv_dim,
                        h_dim,
                        ne_bits,
                    )?;
                    let idx_q_rows = cfg.indexer_n_heads * cfg.indexer_head_dim;
                    let idx_k_rows = cfg.indexer_head_dim;
                    let mut idx_qk_b = quant_packed_rows(
                        &format!("blk.{i}.indexer.q_proj.weight"),
                        0,
                        idx_q_rows,
                        h_dim,
                        ne_bits,
                    )?;
                    let idx_k_b = quant_packed_rows(
                        &format!("blk.{i}.indexer.k_proj.weight"),
                        0,
                        idx_k_rows,
                        h_dim,
                        ne_bits,
                    )?;
                    idx_qk_b.extend_from_slice(&idx_k_b);
                    let o_b = quant_packed_rows(
                        &format!("blk.{i}.attn_output.weight"),
                        0,
                        h_dim,
                        q_dim,
                        ne_bits,
                    )?;
                    Qwen4AttnWeights::Full {
                        q_proj: QWeight {
                            packed: push_bytes(&mut arena, &q_b),
                            m: (q_dim * 2) as u32,
                            k: h_dim as u32,
                        },
                        k_proj: QWeight {
                            packed: push_bytes(&mut arena, &k_b),
                            m: kv_dim as u32,
                            k: h_dim as u32,
                        },
                        v_proj: QWeight {
                            packed: push_bytes(&mut arena, &v_b),
                            m: kv_dim as u32,
                            k: h_dim as u32,
                        },
                        idx_qk_proj: QWeight {
                            packed: push_bytes(&mut arena, &idx_qk_b),
                            m: (idx_q_rows + idx_k_rows) as u32,
                            k: h_dim as u32,
                        },
                        q_norm: push_f32s(
                            &mut arena,
                            &read_gguf_f32_all(&format!("blk.{i}.attn_q_norm.weight"))?,
                        ),
                        k_norm: push_f32s(
                            &mut arena,
                            &read_gguf_f32_all(&format!("blk.{i}.attn_k_norm.weight"))?,
                        ),
                        idx_q_norm: push_f32s(
                            &mut arena,
                            &read_gguf_f32_all(&format!("blk.{i}.indexer.q_norm.weight"))?,
                        ),
                        idx_k_norm: push_f32s(
                            &mut arena,
                            &read_gguf_f32_all(&format!("blk.{i}.indexer.k_norm.weight"))?,
                        ),
                        o_proj: QWeight {
                            packed: push_bytes(&mut arena, &o_b),
                            m: h_dim as u32,
                            k: q_dim as u32,
                        },
                    }
                };

                let mut router_f16 = read_gguf_f16_rows(
                    &format!("blk.{i}.ffn_gate_inp.weight"),
                    0,
                    cfg.num_experts,
                    h_dim,
                )?;
                let sh_gate_f16 = read_gguf_f16_rows(
                    &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                    0,
                    1,
                    h_dim,
                )?;
                router_f16.extend_from_slice(&sh_gate_f16);
                let router_fp16 = push_f16s(&mut arena, &router_f16);

                let sw_gu_rows = cfg.num_experts * cfg.moe_intermediate_size;
                let sw_gu_b = quant_packed_gate_up(
                    &format!("blk.{i}.ffn_gate_exps.weight"),
                    &format!("blk.{i}.ffn_up_exps.weight"),
                    sw_gu_rows,
                    h_dim,
                    egu_bits,
                )?;
                let sw_down_b = quant_packed_rows(
                    &format!("blk.{i}.ffn_down_exps.weight"),
                    0,
                    cfg.num_experts * h_dim,
                    cfg.moe_intermediate_size,
                    edn_bits,
                )?;
                let sh_gu_b = quant_packed_gate_up(
                    &format!("blk.{i}.ffn_gate_shexp.weight"),
                    &format!("blk.{i}.ffn_up_shexp.weight"),
                    cfg.shared_expert_intermediate_size,
                    h_dim,
                    ne_bits,
                )?;
                let sh_down_b = quant_packed_rows(
                    &format!("blk.{i}.ffn_down_shexp.weight"),
                    0,
                    h_dim,
                    cfg.shared_expert_intermediate_size,
                    ne_bits,
                )?;

                let ple = if cfg.ple_layer_indices.contains(&i) {
                    let key_b = quant_packed_rows(
                        &format!("blk.{i}.ple_key.weight"),
                        0,
                        hc_dim,
                        h_dim,
                        ne_bits,
                    )?;
                    let val_b = quant_packed_rows(
                        &format!("blk.{i}.ple_value.weight"),
                        0,
                        h_dim,
                        h_dim,
                        ne_bits,
                    )?;
                    Some(PleLayerWeights {
                        key_proj: QWeight {
                            packed: push_bytes(&mut arena, &key_b),
                            m: hc_dim as u32,
                            k: h_dim as u32,
                        },
                        val_proj: QWeight {
                            packed: push_bytes(&mut arena, &val_b),
                            m: h_dim as u32,
                            k: h_dim as u32,
                        },
                        norm_key: push_f32s(
                            &mut arena,
                            &read_gguf_f32_all(&format!("blk.{i}.ple_norm_key.weight"))?,
                        ),
                        norm_qry: push_f32s(
                            &mut arena,
                            &read_gguf_f32_all(&format!("blk.{i}.ple_norm_query.weight"))?,
                        ),
                        norm_conv: push_f32s(
                            &mut arena,
                            &read_gguf_f32_all(&format!("blk.{i}.ple_norm_conv.weight"))?,
                        ),
                        conv_w: push_f32s(
                            &mut arena,
                            &read_gguf_f32_all(&format!("blk.{i}.ple_conv1d.weight"))?,
                        ),
                    })
                } else {
                    None
                };

                rel_chunk.push(Qwen4LayerWeights {
                    attn_hc,
                    mlp_hc,
                    attn,
                    router_fp16,
                    sw_gate_up: QWeight {
                        packed: push_bytes(&mut arena, &sw_gu_b),
                        m: sw_gu_rows as u32,
                        k: h_dim as u32,
                    },
                    sw_down: QWeight {
                        packed: push_bytes(&mut arena, &sw_down_b),
                        m: (cfg.num_experts * h_dim) as u32,
                        k: cfg.moe_intermediate_size as u32,
                    },
                    sh_gate_up: QWeight {
                        packed: push_bytes(&mut arena, &sh_gu_b),
                        m: cfg.shared_expert_intermediate_size as u32,
                        k: h_dim as u32,
                    },
                    sh_down: QWeight {
                        packed: push_bytes(&mut arena, &sh_down_b),
                        m: h_dim as u32,
                        k: cfg.shared_expert_intermediate_size as u32,
                    },
                    ple,
                });
            }

            let base = upload_arena(arena)?;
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
                _private_buffers: private_buffers,
                total_weight_bytes,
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

    lm_p: u64,
    logits: u64,
    part_val: u64,
    part_idx: u64,
    out_val: u64,
    out_idx: u64,
    df_taps: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen4RunArgs {
    token_id: u32,
    pos: u32,
    max_seq: u32,
    num_layers: u32,
    eps: f32,
    stage_mask: u32,
    has_loop: u32,
    vocab_size: u32,
    cd_mask: u32,
    echolock_tau_sr: f32,
    echolock_pass1_end: u32,
    echolock_coda_start: u32,
    echolock_core_len: u32,
    df_tap_layers: [u32; 5],
    _pad4: u32,
    _pad5: u32,
}

#[derive(Clone, Debug)]
pub struct Qwen4LoopOptions {
    pub adapter_dir: std::path::PathBuf,
    pub depth: usize,
    pub cd_omega: f32,
    pub echolock_thresh: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4LoopStepDesc {
    pre_op: u32,
    post_flags: u32,
    delta_rms: u32,
    cd_omega: f32,
    norm_a: u64,
    norm_s: u64,
    mat_a: u64,
    mat_b: u64,
    gate0: u64,
    gate1: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4LoopStateDesc {
    steps: u64,
    anchor: u64,
    m_prev: u64,
    m0: u64,
    norm_cat: u64,
    low: u64,
    delta: u64,
    rms_buf: u64,
    echolock_state: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q4LoopBatchArgs {
    b: u32,
    op: u32,
    delta_rms: u32,
    flags: u32,
    m: u32,
    k: u32,
    cd_omega: f32,
    _pad: u32,
}

struct Qwen4LoopRuntime {
    pub depth: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub cd_omega: f32,
    pub echolock_thresh: f32,
    pub adapter_bytes: u64,
    _weight_bufs: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    steps_cpu: Vec<Qwen4LoopStepDesc>,
    #[allow(dead_code)]
    steps_gpu: Retained<ProtocolObject<dyn MTLBuffer>>,
    state_b1_desc: Retained<ProtocolObject<dyn MTLBuffer>>,
    state_spec_desc: Retained<ProtocolObject<dyn MTLBuffer>>,
    // Decode/Spec scratch (B up to QWEN4_MAX_SPEC_B = 5)
    #[allow(dead_code)]
    s_anchor: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    s_m_prev: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    s_m0: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    s_norm_cat: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    s_low: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    s_delta: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    s_rms_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    echolock_state: Retained<ProtocolObject<dyn MTLBuffer>>,
    // Prefill scratch (B up to QWEN4_PREFILL_CHUNK = 256)
    pf_anchor: Retained<ProtocolObject<dyn MTLBuffer>>,
    pf_m_prev: Retained<ProtocolObject<dyn MTLBuffer>>,
    pf_m0: Retained<ProtocolObject<dyn MTLBuffer>>,
    pf_norm_cat: Retained<ProtocolObject<dyn MTLBuffer>>,
    pf_low: Retained<ProtocolObject<dyn MTLBuffer>>,
    pf_delta: Retained<ProtocolObject<dyn MTLBuffer>>,
    pf_rms_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pf_think_mask: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Qwen4LoopRuntime {
    fn load(
        ctx: &mut Metal4Context,
        opts: &Qwen4LoopOptions,
        base_num_layers: usize,
        hc_dim: usize,
    ) -> Result<(Self, Vec<usize>), String> {
        let json_path = opts.adapter_dir.join("loop_adapter_mlx.json");
        let sf_path = opts.adapter_dir.join("loop_adapter_mlx.safetensors");
        let meta_txt = std::fs::read_to_string(&json_path)
            .map_err(|e| format!("read {}: {e}", json_path.display()))?;
        let meta: Value = serde_json::from_str(&meta_txt)
            .map_err(|e| format!("parse {}: {e}", json_path.display()))?;

        let core_start = meta["core_start"].as_u64().unwrap_or(12) as usize;
        let core_end = meta["core_end"].as_u64().unwrap_or(28) as usize;
        let max_passes = meta["num_passes"]
            .as_u64()
            .or_else(|| meta["max_trained_passes"].as_u64())
            .unwrap_or(3) as usize;
        let depth = opts.depth.clamp(1, max_passes);
        let delta_rms = meta["delta_rms_match"].as_bool().unwrap_or(true);
        let sushi_compat = meta["sushi_compat"].as_bool().unwrap_or(false);
        let mixer_layers: Vec<usize> = meta["mixer_layers"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_else(|| vec![15, 19, 23, 27]);

        if core_start >= core_end || core_end > base_num_layers {
            return Err(format!(
                "Invalid loop core range [{core_start}, {core_end}) for {base_num_layers} layers"
            ));
        }

        let (hdr_base, tensors) = parse_sf_header(&sf_path)?;
        let file = File::open(&sf_path).map_err(|e| format!("open {}: {e}", sf_path.display()))?;

        let read_raw = |key: &str| -> Result<(&SfMeta, Vec<u8>), String> {
            let m = tensors
                .get(key)
                .ok_or_else(|| format!("Missing loop adapter tensor `{key}` in {}", sf_path.display()))?;
            let mut raw = vec![0u8; m.end - m.start];
            file.read_exact_at(&mut raw, (hdr_base + m.start) as u64)
                .map_err(|e| format!("read `{key}`: {e}"))?;
            Ok((m, raw))
        };

        let mut weight_bufs: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();
        let mut adapter_bytes: u64 = 0;

        let upload_f32 = |ctx: &mut Metal4Context,
                          weight_bufs: &mut Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
                          adapter_bytes: &mut u64,
                          vals: &[f32]|
         -> Result<u64, String> {
            let nbytes = vals.len() * 4;
            let buf = ctx.alloc_shared(nbytes)?;
            buf_slice_mut::<f32>(&buf, vals.len()).copy_from_slice(vals);
            let addr = buf.gpuAddress();
            *adapter_bytes += nbytes as u64;
            weight_bufs.push(buf);
            Ok(addr)
        };

        // Load a 1D/2D float tensor as F32 Vec (optionally applying tanh or 1+tanh(x-1))
        let load_f32_vec = |key: &str, mode: u8| -> Result<Vec<f32>, String> {
            let (m, raw) = read_raw(key)?;
            let lt = LoadedTensor {
                raw,
                dtype: m.dtype.clone(),
                shape: m.shape.clone(),
            };
            let mut v = lt.to_f32_vec(false)?;
            match mode {
                1 => {
                    for x in &mut v {
                        *x = x.tanh();
                    }
                }
                2 => {
                    for x in &mut v {
                        *x = 1.0 + (*x - 1.0).tanh();
                    }
                }
                _ => {}
            }
            Ok(v)
        };

        // Load a [rows_src, cols_src] BF16/F16/F32 matrix and transpose to [cols_src, rows_src] BF16 on GPU!
        let upload_transposed_bf16 = |ctx: &mut Metal4Context,
                                      weight_bufs: &mut Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
                                      adapter_bytes: &mut u64,
                                      key: &str,
                                      expect_rows: usize,
                                      expect_cols: usize|
         -> Result<u64, String> {
            let (m, raw) = read_raw(key)?;
            if m.shape.len() != 2 || m.shape[0] != expect_rows || m.shape[1] != expect_cols {
                return Err(format!(
                    "Loop tensor `{key}` shape {:?} != expected [{expect_rows}, {expect_cols}]",
                    m.shape
                ));
            }
            let src_bf16: Vec<u16> = match m.dtype.as_str() {
                "BF16" => raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect(),
                "F16" => raw
                    .chunks_exact(2)
                    .map(|c| (f16_to_f32(u16::from_le_bytes([c[0], c[1]])).to_bits() >> 16) as u16)
                    .collect(),
                "F32" => raw
                    .chunks_exact(4)
                    .map(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]) >> 16) as u16)
                    .collect(),
                other => return Err(format!("Unsupported loop matrix dtype `{other}` for `{key}`")),
            };
            let mut dst = vec![0u16; expect_rows * expect_cols];
            for r in 0..expect_rows {
                let row_off = r * expect_cols;
                for c in 0..expect_cols {
                    dst[c * expect_rows + r] = src_bf16[row_off + c];
                }
            }
            let nbytes = dst.len() * 2;
            let buf = ctx.alloc_shared(nbytes)?;
            buf_slice_mut::<u16>(&buf, dst.len()).copy_from_slice(&dst);
            let addr = buf.gpuAddress();
            *adapter_bytes += nbytes as u64;
            weight_bufs.push(buf);
            Ok(addr)
        };

        // Workspace entry shared weights
        let we_norm_a = upload_f32(ctx, &mut weight_bufs, &mut adapter_bytes, &load_f32_vec("workspace_entry.norm_a.weight", 0)?)?;
        let we_norm_s = upload_f32(ctx, &mut weight_bufs, &mut adapter_bytes, &load_f32_vec("workspace_entry.norm_s.weight", 0)?)?;
        let we_mat_a = upload_transposed_bf16(ctx, &mut weight_bufs, &mut adapter_bytes, "workspace_entry.entry_a_t", hc_dim * 2, 128)?;
        let we_mat_b = upload_transposed_bf16(ctx, &mut weight_bufs, &mut adapter_bytes, "workspace_entry.entry_b_t", 128, hc_dim)?;

        // Per-mixer shared weights
        let mut mixer_shared: HashMap<usize, (u64, u64, u64)> = HashMap::new();
        for &lid in &mixer_layers {
            let norm_w = upload_f32(ctx, &mut weight_bufs, &mut adapter_bytes, &load_f32_vec(&format!("mixer.{lid}.norm.weight"), 0)?)?;
            let ma = upload_transposed_bf16(ctx, &mut weight_bufs, &mut adapter_bytes, &format!("mixer.{lid}.mix_a_t"), hc_dim, 128)?;
            let mb = upload_transposed_bf16(ctx, &mut weight_bufs, &mut adapter_bytes, &format!("mixer.{lid}.mix_b_t"), 128, hc_dim)?;
            mixer_shared.insert(lid, (norm_w, ma, mb));
        }

        // Build logical execution layer schedule: Prelude + depth * Core + Coda
        let core_len = core_end - core_start;
        let mut exec_layers: Vec<usize> = Vec::with_capacity(base_num_layers + (depth - 1) * core_len);
        for l in 0..core_start {
            exec_layers.push(l);
        }
        for _ in 0..depth {
            for l in core_start..core_end {
                exec_layers.push(l);
            }
        }
        for l in core_end..base_num_layers {
            exec_layers.push(l);
        }

        let mut steps_cpu = vec![Qwen4LoopStepDesc::default(); exec_layers.len()];
        // Save anchor after Prelude (core_start - 1)
        if core_start > 0 {
            steps_cpu[core_start - 1].post_flags |= 1;
        }
        // Save m_prev & m0 after pass 0 Core (core_end - 1)
        steps_cpu[core_end - 1].post_flags |= 2 | 4;

        for p in 1..depth {
            let pass_base = core_start + p * core_len;
            // WorkspaceEntry before pass `p` core_start
            let gs = upload_f32(ctx, &mut weight_bufs, &mut adapter_bytes, &load_f32_vec(&format!("pass.{p}.workspace_entry.gs_tanh"), 0)?)?;
            let gm_tanh_key = format!("pass.{p}.workspace_entry.gm_tanh");
            let gm_vec = if tensors.contains_key(&gm_tanh_key) {
                load_f32_vec(&gm_tanh_key, 0)?
            } else {
                let mode = if delta_rms && !sushi_compat { 1 } else { 0 };
                load_f32_vec(&format!("pass.{p}.workspace_entry.gm"), mode)?
            };
            let gm = upload_f32(ctx, &mut weight_bufs, &mut adapter_bytes, &gm_vec)?;
            steps_cpu[pass_base].pre_op = 1;
            steps_cpu[pass_base].delta_rms = if delta_rms { 1 } else { 0 };
            steps_cpu[pass_base].norm_a = we_norm_a;
            steps_cpu[pass_base].norm_s = we_norm_s;
            steps_cpu[pass_base].mat_a = we_mat_a;
            steps_cpu[pass_base].mat_b = we_mat_b;
            steps_cpu[pass_base].gate0 = gs;
            steps_cpu[pass_base].gate1 = gm;

            // CrossPassMixers before each configured mixer layer in pass `p`
            for &lid in &mixer_layers {
                if lid < core_start || lid >= core_end {
                    continue;
                }
                let exec_i = pass_base + (lid - core_start);
                let &(norm_w, ma, mb) = &mixer_shared[&lid];
                let opd_tanh_key = format!("pass.{p}.mixer.{lid}.one_plus_dkappa_tanh");
                let opd_vec = if tensors.contains_key(&opd_tanh_key) {
                    load_f32_vec(&opd_tanh_key, 0)?
                } else {
                    let mode = if delta_rms && !sushi_compat { 2 } else { 0 };
                    load_f32_vec(&format!("pass.{p}.mixer.{lid}.one_plus_dkappa"), mode)?
                };
                let gam_tanh_key = format!("pass.{p}.mixer.{lid}.gamma_tanh");
                let gam_vec = if tensors.contains_key(&gam_tanh_key) {
                    load_f32_vec(&gam_tanh_key, 0)?
                } else {
                    let mode = if delta_rms && !sushi_compat { 1 } else { 0 };
                    load_f32_vec(&format!("pass.{p}.mixer.{lid}.gamma"), mode)?
                };
                let opd = upload_f32(ctx, &mut weight_bufs, &mut adapter_bytes, &opd_vec)?;
                let gam = upload_f32(ctx, &mut weight_bufs, &mut adapter_bytes, &gam_vec)?;
                steps_cpu[exec_i].pre_op = 2;
                steps_cpu[exec_i].delta_rms = if delta_rms { 1 } else { 0 };
                steps_cpu[exec_i].norm_s = norm_w;
                steps_cpu[exec_i].mat_a = ma;
                steps_cpu[exec_i].mat_b = mb;
                steps_cpu[exec_i].gate0 = opd;
                steps_cpu[exec_i].gate1 = gam;
            }

            let pass_end = pass_base + core_len - 1;
            if p + 1 < depth {
                steps_cpu[pass_end].post_flags |= 2; // save m_prev for next pass
            } else if opts.cd_omega != 0.0 {
                steps_cpu[pass_end].post_flags |= 8; // apply LoopCD-Hidden against m0
                steps_cpu[pass_end].cd_omega = opts.cd_omega;
            }
        }

        let steps_gpu = ctx.alloc_shared(steps_cpu.len() * std::mem::size_of::<Qwen4LoopStepDesc>())?;
        buf_slice_mut::<Qwen4LoopStepDesc>(&steps_gpu, steps_cpu.len()).copy_from_slice(&steps_cpu);

        let sb = QWEN4_MAX_SPEC_B;
        let s_anchor = ctx.alloc_shared(sb * hc_dim * 4)?;
        let s_m_prev = ctx.alloc_shared(sb * hc_dim * 4)?;
        let s_m0 = ctx.alloc_shared(sb * hc_dim * 4)?;
        let s_norm_cat = ctx.alloc_shared(sb * (hc_dim * 2) * 4)?;
        let s_low = ctx.alloc_shared(sb * 128 * 4)?;
        let s_delta = ctx.alloc_shared(sb * hc_dim * 4)?;
        let s_rms_buf = ctx.alloc_shared(sb * 4 * 4 + 64)?;
        let echolock_state = ctx.alloc_shared_zeroed(64)?;

        let bmax = QWEN4_PREFILL_CHUNK;
        let pf_anchor = ctx.alloc_shared(bmax * hc_dim * 4)?;
        let pf_m_prev = ctx.alloc_shared(bmax * hc_dim * 4)?;
        let pf_m0 = ctx.alloc_shared(bmax * hc_dim * 4)?;
        let pf_norm_cat = ctx.alloc_shared(bmax * (hc_dim * 2) * 4)?;
        let pf_low = ctx.alloc_shared(bmax * 128 * 4)?;
        let pf_delta = ctx.alloc_shared(bmax * hc_dim * 4)?;
        let pf_rms_buf = ctx.alloc_shared(bmax * 4 * 4 + 64)?;
        let pf_think_mask = ctx.alloc_shared(bmax * 4 + 64)?;

        let state_desc = Qwen4LoopStateDesc {
            steps: steps_gpu.gpuAddress(),
            anchor: s_anchor.gpuAddress(),
            m_prev: s_m_prev.gpuAddress(),
            m0: s_m0.gpuAddress(),
            norm_cat: s_norm_cat.gpuAddress(),
            low: s_low.gpuAddress(),
            delta: s_delta.gpuAddress(),
            rms_buf: s_rms_buf.gpuAddress(),
            echolock_state: echolock_state.gpuAddress(),
        };
        let state_b1_desc = ctx.alloc_shared(std::mem::size_of::<Qwen4LoopStateDesc>())?;
        buf_slice_mut::<Qwen4LoopStateDesc>(&state_b1_desc, 1)[0] = state_desc;
        let state_spec_desc = ctx.alloc_shared(std::mem::size_of::<Qwen4LoopStateDesc>())?;
        buf_slice_mut::<Qwen4LoopStateDesc>(&state_spec_desc, 1)[0] = state_desc;

        Ok((
            Self {
                depth,
                core_start,
                core_end,
                cd_omega: opts.cd_omega,
                echolock_thresh: opts.echolock_thresh.max(0.0),
                adapter_bytes,
                _weight_bufs: weight_bufs,
                steps_cpu,
                steps_gpu,
                state_b1_desc,
                state_spec_desc,
                s_anchor,
                s_m_prev,
                s_m0,
                s_norm_cat,
                s_low,
                s_delta,
                s_rms_buf,
                echolock_state,
                pf_anchor,
                pf_m_prev,
                pf_m0,
                pf_norm_cat,
                pf_low,
                pf_delta,
                pf_rms_buf,
                pf_think_mask,
            },
            exec_layers,
        ))
    }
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
    df_taps: Retained<ProtocolObject<dyn MTLBuffer>>,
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
    hc_normed_f16: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_down: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_w_low: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_w_up: Retained<ProtocolObject<dyn MTLBuffer>>,
    hc_inject: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_in_f16: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_emb: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_emb_next: Retained<ProtocolObject<dyn MTLBuffer>>,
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
    attn_out_f16: Retained<ProtocolObject<dyn MTLBuffer>>,
    block_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    router_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    top_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    top_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    exp_counts: Retained<ProtocolObject<dyn MTLBuffer>>,
    exp_offsets: Retained<ProtocolObject<dyn MTLBuffer>>,
    bucket_tok: Retained<ProtocolObject<dyn MTLBuffer>>,
    bucket_slot: Retained<ProtocolObject<dyn MTLBuffer>>,
    moe_tiles: Retained<ProtocolObject<dyn MTLBuffer>>,
    moe_ind: Retained<ProtocolObject<dyn MTLBuffer>>,
    inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    down_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    df_taps: Retained<ProtocolObject<dyn MTLBuffer>>,
    mrope_pos: Retained<ProtocolObject<dyn MTLBuffer>>,
    vis_embeds: Retained<ProtocolObject<dyn MTLBuffer>>,
    vis_pos: Retained<ProtocolObject<dyn MTLBuffer>>,
    vis_count: Retained<ProtocolObject<dyn MTLBuffer>>,
    qsa_blocks: Retained<ProtocolObject<dyn MTLBuffer>>,
    qsa_scores: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    qsa_scores_cap_elems: usize,
    /// QSA prefill indexer queries (normalized + RoPE'd, scaled by 1/sqrt(128), half) `[bmax + 16, 4, 128]`.
    idx_iq: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_ring: Retained<ProtocolObject<dyn MTLBuffer>>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen4SpecScratchDesc {
    embed_p: u64,
    final_hc_norm: u64,
    final_hc_down: u64,
    final_hc_up: u64,

    hidden_hc: u64,
    hc_normed: u64,
    hc_down_out: u64,
    hc_inject: u64,
    x_in: u64,
    x_half: u64,
    df_taps: u64,

    ple_emb: u64,
    ple_key_raw: u64,
    ple_val: u64,
    ple_conv_in: u64,
    ple_conv_work: u64,

    qkv: u64,
    z: u64,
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
    o_tmp: u64,

    router_logits: u64,
    shared_logit: u64,
    inter: u64,
    down_tmp: u64,

    final_half: u64,
    final_gsum: u64,

    replay_qkv: u64,
    replay_ab: u64,
    moe_meta: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4SpecStepArg {
    layer: u32,
    mode: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen4SpecRunArgs {
    tokens: [u32; QWEN4_MAX_SPEC_B],
    b: u32,
    pos0: u32,
    max_seq: u32,
    num_layers: u32,
    eps: f32,
    max_blocks: u32,
    stage_mask: u32,
    cd_mask: u32,
    tree_mode: u32,
    df_tap_layers: [u32; 5],
    multi_groups_packed: u32,
    num_multi_groups: u32,
    rope_delta: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4SpecLmArgs {
    vocab_size: u32,
    b: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4CommitArgs {
    num_accept: u32,
    start_pos: u32,
    max_seq: u32,
    eps: f32,
    path_slots: [u32; QWEN4_MAX_SPEC_B],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4CommitFullDesc {
    k_cache: u64,
    v_cache: u64,
    idx_raw_k: u64,
    idx_blk_k: u64,
    idx_k_norm: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4CommitLinearDesc {
    conv_w: u64,
    a_log: u64,
    dt_bias: u64,
    conv_state: u64,
    rec_state: u64,
    replay_qkv: u64,
    replay_ab: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4MultiSlotMeta {
    state0: [u64; 8],
    state1: [u64; 8],
    state2: [u64; 8],
    state3: [u64; 8],
    slot_pos: [u32; 8],
}

struct Qwen4ExtraSlot {
    dn_conv_states: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    dn_rec_states: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    kv_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, // [max_pages] u64 GPU addresses
    kv_v_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, // [max_pages] u64 GPU addresses
    kv_k_pages: Vec<Vec<SharedKvPage>>,
    kv_v_pages: Vec<Vec<SharedKvPage>>,
    idx_raw_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, // [max_pages] u64 GPU addresses
    idx_blk_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, // [max_pages] u64 GPU addresses (+65536)
    idx_pages: Vec<Vec<SharedKvPage>>,
    ple_conv_state: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_history: Vec<u32>,
    pos: u32,
    in_thinking: bool,
}

struct SpecBufs {
    hidden_hc: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    hc_normed: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    hc_down_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    hc_inject: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    x_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    x_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    df_taps: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_emb: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    ple_key_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    ple_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    ple_conv_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    ple_conv_work: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    qkv: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    z: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    idx_qk: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    idx_q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    qsa_blocks: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    qsa_scores: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    head_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    head_sq4: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    attn_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    o_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    shared_logit: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    down_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    final_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    final_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    replay_qkv: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    replay_ab: Retained<ProtocolObject<dyn MTLBuffer>>,
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    part_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    part_idx: Retained<ProtocolObject<dyn MTLBuffer>>,
    out_id: Retained<ProtocolObject<dyn MTLBuffer>>,
    out_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    scratch_desc: Retained<ProtocolObject<dyn MTLBuffer>>,
    run_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    lm_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    commit_descs: Retained<ProtocolObject<dyn MTLBuffer>>,
    commit_full_descs: Retained<ProtocolObject<dyn MTLBuffer>>,
    commit_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    multi_slot_meta: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    moe_meta: Retained<ProtocolObject<dyn MTLBuffer>>,
    step_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    max_blocks: usize,
}

struct SpecFastPipelines {
    embed: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ple_proj: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ple_conv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    hc_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    hc_down: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    hc_up: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_a: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_a_ab: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_b_dn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_b_fa_prep: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_b_fa_qsa_score: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_b_fa_qsa_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_b_fa_attn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_c: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_d_router: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_e_dedup: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_f_moe_gu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_g_moe_dn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stage_h_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    final_half: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ms_ple_conv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ms_stage_b_dn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ms_stage_b_dn_qk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ms_stage_b_fa_prep: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ms_stage_b_fa_qsa_score: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ms_stage_b_fa_qsa_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    ms_stage_b_fa_attn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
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
    pub prefill_chunk: usize,
    pub prefill_layers_per_cb: usize,
    pub ui_friendly: bool,
    pub pos: u32,
    pub last_ple_ms: f64,
    pub last_gpu_ms: f64,
    exec_layers: Vec<usize>,
    num_exec_linear: usize,
    num_exec_full: usize,
    loop_rt: Option<Qwen4LoopRuntime>,
    dummy_loop_desc: Retained<ProtocolObject<dyn MTLBuffer>>,
    think_start_id: Option<u32>,
    think_end_id: Option<u32>,
    in_thinking: bool,

    // Persistent states (Paged KV: kv_k_caches/kv_v_caches hold [max_pages] u64 page tables!)
    dn_conv_states: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    dn_rec_states: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    kv_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    kv_v_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    kv_k_pages: Vec<Vec<SharedKvPage>>,
    kv_v_pages: Vec<Vec<SharedKvPage>>,
    kv_page_pool: Vec<SharedKvPage>,
    kv_page_bytes: usize,
    kv_max_pages: usize,
    idx_raw_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    idx_blk_k_caches: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    idx_pages: Vec<Vec<SharedKvPage>>,
    idx_page_pool: Vec<SharedKvPage>,
    ple_conv_state: Retained<ProtocolObject<dyn MTLBuffer>>,      // [8192 * 9] f32
    extra_slots: Vec<Option<Qwen4ExtraSlot>>,                     // lazy slots 1..QWEN4_MAX_BATCH_SLOTS

    sc: PersistentBufs,
    pf: PrefillBufs,
    spec: SpecBufs,

    // Pipelines
    p_persistent: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_persistent_loop: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lm_head: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[allow(dead_code)]
    p_spec_verify: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_spec_verify_loop: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[allow(dead_code)]
    p_multi_slot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_multi_slot_loop: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_loop_prep: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_loop_bf16_mv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_loop_finish: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_loop_cd: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_loop_copy: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_spec_lm_head: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_spec_argmax_final: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_spec_commit_dn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_spec_commit_dn_qk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_spec_commit_ple: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_spec_commit_fa_tree: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    spec_fast: SpecFastPipelines,
    p_embed_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_inject_vision_embeds: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm_mma_f16x: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm_mma_f16x_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm_mma_64x128: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm_mma_64x128_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm_mma_64x128_f16x: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemm_mma_64x128_f16x_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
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
    p_fa_idx_raw_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_idx_blk_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_qsa_iq_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_qsa_score_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_qsa_topk_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_attn_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_attn_batch_qsa: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_route_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_bucket_build: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_gu_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_dn_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_reduce_inj: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_prescale_row: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_copy_tap_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub mtp: Option<Qwen4MtpState>,
    pub dflash2: Option<crate::dflash2::Dflash2State>,
    pub vision: Option<crate::vision::Qwen4VisionEncoder>,
    rope_pos_delta: i32,
    layer_limit_override: Option<u32>,
    last_qsa_prefill_groups: usize,
    last_qsa_prefill_pos: u32,
    last_qsa_decode_pos: u32,
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        self.ctx.reset_residency();
    }
}

/// Aggregate QSA top-512 attention-selected 4-token block IDs into per-turn `[0.0, 1.0]` salience scores.
pub fn accumulate_qsa_salience_blocks(
    qsa_blocks: &[u32],
    num_groups: usize,
    seq_len: usize,
    compress_ratio: usize,
    turn_spans: &[(usize, usize)],
) -> Vec<f32> {
    if turn_spans.is_empty() || num_groups == 0 || seq_len == 0 {
        return vec![0.0; turn_spans.len()];
    }
    let ratio = compress_ratio.max(1);
    let max_blk = seq_len / ratio;
    let mut hits = vec![0.0f32; turn_spans.len()];
    let avail_groups = num_groups.min(qsa_blocks.len() / 512);

    for g in 0..avail_groups {
        let base = g * 512;
        for &blk_id in &qsa_blocks[base..base + 512] {
            let b = blk_id as usize;
            if b >= max_blk {
                continue;
            }
            let b_start = b * ratio;
            let b_end = b_start + ratio;
            for (ti, &(ts, te)) in turn_spans.iter().enumerate() {
                let ov_start = b_start.max(ts);
                let ov_end = b_end.min(te);
                if ov_end > ov_start {
                    hits[ti] += (ov_end - ov_start) as f32 / (te - ts).max(1) as f32;
                }
            }
        }
    }

    let max_hit = hits.iter().copied().fold(0.0f32, f32::max);
    if max_hit > 1e-6 {
        for h in &mut hits {
            *h /= max_hit;
        }
    }
    hits
}

impl Qwen4Engine {
    #[allow(dead_code)]
    pub fn new(
        ctx: Metal4Context,
        model_dir: &Path,
        cfg: Qwen4Config,
        max_seq: usize,
    ) -> Result<Self, String> {
        Self::new_with_loop(ctx, model_dir, cfg, max_seq, None)
    }

    pub fn new_with_loop(
        mut ctx: Metal4Context,
        model_dir: &Path,
        cfg: Qwen4Config,
        max_seq: usize,
        loop_opts: Option<&Qwen4LoopOptions>,
    ) -> Result<Self, String> {
        let max_seq = (max_seq.max(256) + 3) & !3;
        let (weights, ple_reader) = if let Some(gguf_path) = crate::gguf::resolve_gguf_file(model_dir) {
            Qwen4Weights::load_gguf(&mut ctx, &gguf_path, &cfg)?
        } else {
            Qwen4Weights::load(&mut ctx, model_dir, &cfg)?
        };

        let (loop_rt, exec_layers) = if let Some(opts) = loop_opts.filter(|o| o.depth > 1) {
            let (rt, sched) = Qwen4LoopRuntime::load(&mut ctx, opts, cfg.num_layers, cfg.hc_dim())?;
            eprintln!(
                "[sinter] Loaded Qwen4 recurrent-depth loop adapter: T={} (core L{}..{}, {} exec layers, {:.1} MB, loopcd_omega={:.2})",
                rt.depth,
                rt.core_start,
                rt.core_end,
                sched.len(),
                rt.adapter_bytes as f64 / 1e6,
                rt.cd_omega
            );
            (Some(rt), sched)
        } else {
            (None, (0..cfg.num_layers).collect::<Vec<usize>>())
        };
        let dummy_loop_desc = ctx.alloc_shared(std::mem::size_of::<Qwen4LoopStateDesc>())?;

        let mut num_exec_linear = 0usize;
        let mut num_exec_full = 0usize;
        for &phys_i in &exec_layers {
            match weights.layers[phys_i].attn {
                Qwen4AttnWeights::Linear { .. } => num_exec_linear += 1,
                Qwen4AttnWeights::Full { .. } => num_exec_full += 1,
            }
        }

        let shader_src = format!("{}{}", cfg.shader_header(), QWEN4_SHADER);
        let lib = ctx.compile_library(&shader_src)?;
        let spec_src = format!("{}{}", cfg.shader_header(), QWEN4_SPEC_SHADER);
        let spec_lib = ctx.compile_library(&spec_src)?;

        let p_persistent = ctx.make_pipeline(&lib, "qwen4_persistent_step", true, Some(256))?;
        let p_persistent_loop = ctx.make_pipeline(&lib, "qwen4_persistent_step_loop", true, Some(256))?;
        let p_lm_head = ctx.make_pipeline(&lib, "q4_lm_head_argmax", false, None)?;
        let p_argmax = ctx.make_pipeline(&lib, "q4_argmax_final_256", false, None)?;
        let p_spec_verify = ctx.make_pipeline(&spec_lib, "qwen4_persistent_verify_b5", true, Some(256))?;
        let p_spec_verify_loop = ctx.make_pipeline(&spec_lib, "qwen4_persistent_verify_b5_loop", true, Some(256))?;
        let p_multi_slot = ctx.make_pipeline(&spec_lib, "qwen4_persistent_multi_slot", true, Some(256))?;
        let p_multi_slot_loop = ctx.make_pipeline(&spec_lib, "qwen4_persistent_multi_slot_loop", true, Some(256))?;
        let p_loop_prep = ctx.make_pipeline(&lib, "q4_loop_prep_batch", false, None)?;
        let p_loop_bf16_mv = ctx.make_pipeline(&lib, "q4_loop_bf16_mv_batch", false, None)?;
        let p_loop_finish = ctx.make_pipeline(&lib, "q4_loop_finish_batch", false, None)?;
        let p_loop_cd = ctx.make_pipeline(&lib, "q4_loop_cd_batch", false, None)?;
        let p_loop_copy = ctx.make_pipeline(&lib, "q4_loop_copy_batch", false, None)?;
        let p_spec_lm_head = ctx.make_pipeline(&spec_lib, "q4_spec_lm_head_b5", false, None)?;
        let p_spec_argmax_final = ctx.make_pipeline(&spec_lib, "q4_spec_argmax_final_b", false, None)?;
        let p_spec_commit_dn = ctx.make_pipeline(&spec_lib, "q4_spec_commit_dn_all30", false, None)?;
        let p_spec_commit_dn_qk = ctx.make_pipeline(&spec_lib, "q4_spec_commit_dn_qk_all30", false, None)?;
        let p_spec_commit_ple = ctx.make_pipeline(&spec_lib, "q4_spec_commit_ple", false, None)?;
        let p_spec_commit_fa_tree = ctx.make_pipeline(&spec_lib, "q4_spec_commit_fa_tree", false, None)?;
        let spec_fast = SpecFastPipelines {
            embed: ctx.make_pipeline(&spec_lib, "q4s_embed", false, None)?,
            ple_proj: ctx.make_pipeline(&spec_lib, "q4s_ple_proj", false, None)?,
            ple_conv: ctx.make_pipeline(&spec_lib, "q4s_ple_conv", false, None)?,
            hc_norm: ctx.make_pipeline(&spec_lib, "q4s_hc_norm", false, None)?,
            hc_down: ctx.make_pipeline(&spec_lib, "q4s_hc_down", false, None)?,
            hc_up: ctx.make_pipeline(&spec_lib, "q4s_hc_up", false, None)?,
            stage_a: ctx.make_pipeline(&spec_lib, "q4s_stage_a", false, None)?,
            stage_a_ab: ctx.make_pipeline(&spec_lib, "q4s_stage_a_ab", false, None)?,
            stage_b_dn: ctx.make_pipeline(&spec_lib, "q4s_stage_b_dn", false, None)?,
            stage_b_fa_prep: ctx.make_pipeline(&spec_lib, "q4s_stage_b_fa_prep", false, None)?,
            stage_b_fa_qsa_score: ctx.make_pipeline(&spec_lib, "q4s_stage_b_fa_qsa_score", false, None)?,
            stage_b_fa_qsa_topk: ctx.make_pipeline(&spec_lib, "q4s_stage_b_fa_qsa_topk", false, None)?,
            stage_b_fa_attn: ctx.make_pipeline(&spec_lib, "q4s_stage_b_fa_attn", false, None)?,
            stage_c: ctx.make_pipeline(&spec_lib, "q4s_stage_c", false, None)?,
            stage_d_router: ctx.make_pipeline(&spec_lib, "q4s_stage_d_router", false, None)?,
            stage_e_dedup: ctx.make_pipeline(&spec_lib, "q4s_stage_e_dedup", false, None)?,
            stage_f_moe_gu: ctx.make_pipeline(&spec_lib, "q4s_stage_f_moe_gu", false, None)?,
            stage_g_moe_dn: ctx.make_pipeline(&spec_lib, "q4s_stage_g_moe_dn", false, None)?,
            stage_h_reduce: ctx.make_pipeline(&spec_lib, "q4s_stage_h_reduce", false, None)?,
            final_half: ctx.make_pipeline(&spec_lib, "q4s_final_half", false, None)?,
            ms_ple_conv: ctx.make_pipeline(&spec_lib, "q4s_ms_ple_conv", false, None)?,
            ms_stage_b_dn: ctx.make_pipeline(&spec_lib, "q4s_ms_stage_b_dn", false, None)?,
            ms_stage_b_dn_qk: ctx.make_pipeline(&spec_lib, "q4s_ms_stage_b_dn_qk", false, None)?,
            ms_stage_b_fa_prep: ctx.make_pipeline(&spec_lib, "q4s_ms_stage_b_fa_prep", false, None)?,
            ms_stage_b_fa_qsa_score: ctx.make_pipeline(&spec_lib, "q4s_ms_stage_b_fa_qsa_score", false, None)?,
            ms_stage_b_fa_qsa_topk: ctx.make_pipeline(&spec_lib, "q4s_ms_stage_b_fa_qsa_topk", false, None)?,
            ms_stage_b_fa_attn: ctx.make_pipeline(&spec_lib, "q4s_ms_stage_b_fa_attn", false, None)?,
        };
        let p_embed_batch = ctx.make_pipeline(&lib, "q4_embed_batch", false, None)?;
        let p_inject_vision_embeds = ctx.make_pipeline(&lib, "q4_inject_vision_embeds", false, None)?;
        let p_gemm_mma_f16x = ctx.make_pipeline(&lib, "q4_gemm_mma_f16x", false, None)?;
        let p_gemm_mma_f16x_q4 = ctx.make_pipeline(&lib, "q4_gemm_mma_f16x_q4", false, None)?;
        let p_gemm_mma_64x128 = ctx.make_pipeline(&lib, "q4_gemm_mma_64x128", false, None)?;
        let p_gemm_mma_64x128_q4 = ctx.make_pipeline(&lib, "q4_gemm_mma_64x128_q4", false, None)?;
        let p_gemm_mma_64x128_f16x = ctx.make_pipeline(&lib, "q4_gemm_mma_64x128_f16x", false, None)?;
        let p_gemm_mma_64x128_f16x_q4 = ctx.make_pipeline(&lib, "q4_gemm_mma_64x128_f16x_q4", false, None)?;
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
        let p_fa_idx_raw_batch = ctx.make_pipeline(&lib, "q4_fa_idx_raw_batch", false, None)?;
        let p_fa_idx_blk_batch = ctx.make_pipeline(&lib, "q4_fa_idx_blk_batch", false, None)?;
        let p_fa_qsa_iq_batch = ctx.make_pipeline(&lib, "q4_fa_qsa_batch_iq", false, None)?;
        let p_fa_qsa_score_batch = ctx.make_pipeline(&lib, "q4_fa_qsa_batch_score", false, None)?;
        let p_fa_qsa_topk_batch = ctx.make_pipeline(&lib, "q4_fa_qsa_batch_topk", false, None)?;
        let p_fa_attn_batch = ctx.make_pipeline(&lib, "q4_fa_attn_batch", false, None)?;
        let p_fa_attn_batch_qsa = ctx.make_pipeline(&lib, "q4_fa_attn_batch_qsa", false, None)?;
        let p_moe_route_batch = ctx.make_pipeline(&lib, "q4_moe_route_batch", false, None)?;
        let p_moe_bucket_build = ctx.make_pipeline(&lib, "q4_moe_bucket_build", false, None)?;
        let p_moe_gu_mma = ctx.make_pipeline(&lib, "q4_moe_gate_up_bucket_mma", false, None)?;
        let p_moe_dn_mma = ctx.make_pipeline(&lib, "q4_moe_down_bucket_mma", false, None)?;
        let p_moe_reduce_inj = ctx.make_pipeline(&lib, "q4_moe_reduce_inject_batch", false, None)?;
        let p_prescale_row = ctx.make_pipeline(&lib, "q4_prescale_row", false, None)?;
        let p_copy_tap_batch = ctx.make_pipeline(&lib, "q4_copy_tap_batch", false, None)?;

        let mut dn_conv_states = Vec::with_capacity(num_exec_linear);
        let mut dn_rec_states = Vec::with_capacity(num_exec_linear);
        let mut kv_k_caches = Vec::with_capacity(num_exec_full);
        let mut kv_v_caches = Vec::with_capacity(num_exec_full);
        let mut idx_raw_k_caches = Vec::with_capacity(num_exec_full);
        let mut idx_blk_k_caches = Vec::with_capacity(num_exec_full);

        let h_dim = cfg.hidden_size;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_lowrank;
        let hc_down_out = cfg.hc_down_out_rows();
        let fa_q_dim = cfg.fa_q_dim();
        let fa_qraw_dim = cfg.fa_qraw_dim();
        let dn_nv = cfg.linear_num_value_heads;
        let dn_v_dim = cfg.dn_v_dim();
        let dn_qkv_dim = cfg.dn_qkv_dim();
        let attn_dim = cfg.attn_dim();
        let qkv_scratch_dim = dn_qkv_dim.max(fa_qraw_dim);
        let num_exp = cfg.num_experts;
        let top_k = cfg.top_k;
        let num_slots = cfg.num_slots();
        let moe_i = cfg.moe_intermediate_size;

        for _ in 0..num_exec_linear {
            dn_conv_states.push(ctx.alloc_shared(dn_qkv_dim * 4 * 4)?);
            dn_rec_states.push(ctx.alloc_shared(dn_nv * 128 * 128 * 4)?);
        }
        let kv_page_bytes = if cfg.kv_q4 {
            // 128 packed 4-bit bytes + 8 half2(scale, min) (group_size=32) = 160 bytes/token/head (68.75% smaller than FP16)
            2 * QWEN4_KV_PAGE_TOKENS * 160
        } else if cfg.kv_int8 {
            // 256 int8 values + 4 f32 scales (group_size=64) = 272 bytes/token/head (~46.9% smaller than FP16)
            2 * QWEN4_KV_PAGE_TOKENS * 272
        } else {
            2 * QWEN4_KV_PAGE_TOKENS * 256 * 2
        };
        let kv_max_pages = ((max_seq + QWEN4_KV_PAGE_TOKENS - 1) / QWEN4_KV_PAGE_TOKENS).max(1);
        let tbl_bytes = (kv_max_pages * 8).max(64);
        let mut kv_k_pages: Vec<Vec<SharedKvPage>> = Vec::with_capacity(num_exec_full);
        let mut kv_v_pages: Vec<Vec<SharedKvPage>> = Vec::with_capacity(num_exec_full);
        let mut idx_pages: Vec<Vec<SharedKvPage>> = Vec::with_capacity(num_exec_full);
        for _ in 0..num_exec_full {
            let kt = ctx.alloc_shared(tbl_bytes)?;
            let vt = ctx.alloc_shared(tbl_bytes)?;
            let kp0 = Arc::new(ctx.alloc_shared(kv_page_bytes)?);
            let vp0 = Arc::new(ctx.alloc_shared(kv_page_bytes)?);
            buf_slice_mut::<u64>(&kt, kv_max_pages).fill(0);
            buf_slice_mut::<u64>(&vt, kv_max_pages).fill(0);
            buf_slice_mut::<u64>(&kt, kv_max_pages)[0] = kp0.gpuAddress();
            buf_slice_mut::<u64>(&vt, kv_max_pages)[0] = vp0.gpuAddress();
            kv_k_caches.push(kt);
            kv_v_caches.push(vt);
            kv_k_pages.push(vec![kp0]);
            kv_v_pages.push(vec![vp0]);

            let irt = ctx.alloc_shared(tbl_bytes)?;
            let ibt = ctx.alloc_shared(tbl_bytes)?;
            let ip0 = Arc::new(ctx.alloc_shared(QWEN4_IDX_PAGE_BYTES)?);
            buf_slice_mut::<u64>(&irt, kv_max_pages).fill(0);
            buf_slice_mut::<u64>(&ibt, kv_max_pages).fill(0);
            buf_slice_mut::<u64>(&irt, kv_max_pages)[0] = ip0.gpuAddress();
            buf_slice_mut::<u64>(&ibt, kv_max_pages)[0] = ip0.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
            idx_raw_k_caches.push(irt);
            idx_blk_k_caches.push(ibt);
            idx_pages.push(vec![ip0]);
        }
        let ple_conv_state = ctx.alloc_shared(hc_dim * 9 * 4)?;

        let sc = PersistentBufs {
            hidden_hc: ctx.alloc_shared(hc_dim * 4)?,
            hc_normed: ctx.alloc_shared(hc_dim * 4)?,
            hc_scaled: ctx.alloc_shared(hc_dim * 4)?,
            hc_gsum: ctx.alloc_shared((hc_dim / 64) * 4)?,
            hc_down_out: ctx.alloc_shared(4 * hc_down_out * 4)?,
            hc_inject: ctx.alloc_shared(64)?,
            x_in: ctx.alloc_shared(h_dim * 4)?,
            ple_emb: ctx.alloc_shared(h_dim * 4)?,
            ple_key_raw: ctx.alloc_shared(hc_dim * 4)?,
            ple_val: ctx.alloc_shared(h_dim * 4)?,
            qkv: ctx.alloc_shared(qkv_scratch_dim * 4)?,
            z: ctx.alloc_shared(dn_v_dim * 4)?,
            a_in: ctx.alloc_shared(dn_nv.max(64) * 4)?,
            b_in: ctx.alloc_shared(dn_nv.max(64) * 4)?,
            k_tmp: ctx.alloc_shared(512 * 4)?,
            v_tmp: ctx.alloc_shared(512 * 4)?,
            idx_qk: ctx.alloc_shared(640 * 4)?,
            idx_q_rope: ctx.alloc_shared(512 * 4)?,
            qsa_blocks: ctx.alloc_shared(520 * 4)?,
            qsa_scores: ctx.alloc_shared((max_seq / 4).max(64) * 4)?,
            q_rope: ctx.alloc_shared(fa_q_dim * 4)?,
            head_out: ctx.alloc_shared(dn_v_dim * 4)?,
            head_sq4: ctx.alloc_shared((dn_nv * 2) * 4)?,
            attn_half: ctx.alloc_shared(attn_dim * 2)?,
            attn_gsum: ctx.alloc_shared((attn_dim / 64) * 4)?,
            router_logits: ctx.alloc_shared(num_exp * 4)?,
            shared_logit: ctx.alloc_shared(64)?,
            inter: ctx.alloc_shared(num_slots * moe_i * 2)?,
            final_scaled: ctx.alloc_shared(h_dim * 4)?,
            final_gsum: ctx.alloc_shared((h_dim / 64) * 4)?,
            logits: ctx.alloc_shared(cfg.vocab_size * 4)?,
            part_val: ctx.alloc_shared(512 * 4)?,
            part_idx: ctx.alloc_shared(512 * 4)?,
            out_val: ctx.alloc_shared(64)?,
            out_idx: ctx.alloc_shared(64)?,
            df_taps: ctx.alloc_shared(5 * h_dim * 4)?,
            grid_bar: ctx.alloc_shared(256)?,
            layer_descs: ctx.alloc_shared(exec_layers.len() * std::mem::size_of::<Qwen4LayerDesc>())?,
            scratch_desc: ctx.alloc_shared(std::mem::size_of::<Qwen4ScratchDesc>())?,
            run_args: ctx.alloc_shared(128)?,
            lm_args: ctx.alloc_shared(64)?,
        };

        let bmax = QWEN4_PREFILL_CHUNK;
        let pf = PrefillBufs {
            tokens: ctx.alloc_shared(bmax * 4)?,
            hidden_hc: ctx.alloc_shared(bmax * hc_dim * 4)?,
            hc_normed: ctx.alloc_shared(bmax * hc_dim * 4)?,
            hc_normed_f16: ctx.alloc_shared(bmax * hc_dim * 2)?,
            hc_down: ctx.alloc_shared(bmax * hc_down_out * 4)?,
            hc_w_low: ctx.alloc_shared(bmax * hc_lr * 2)?,
            hc_w_up: ctx.alloc_shared(bmax * hc_dim * 4)?,
            hc_inject: ctx.alloc_shared(bmax * 4 * 4)?,
            x_in: ctx.alloc_shared(bmax * h_dim * 4)?,
            x_in_f16: ctx.alloc_shared(bmax * h_dim * 2)?,
            ple_emb: ctx.alloc_shared(bmax * h_dim * 4)?,
            ple_emb_next: ctx.alloc_shared(bmax * h_dim * 4)?,
            ple_key_raw: ctx.alloc_shared(bmax * hc_dim * 4)?,
            ple_val: ctx.alloc_shared(bmax * h_dim * 4)?,
            qkv: ctx.alloc_shared(bmax * qkv_scratch_dim * 4)?,
            qkv_conv: ctx.alloc_shared(bmax * dn_qkv_dim * 4)?,
            z: ctx.alloc_shared(bmax * dn_v_dim * 4)?,
            a_in: ctx.alloc_shared(bmax * dn_nv * 4)?,
            b_in: ctx.alloc_shared(bmax * dn_nv * 4)?,
            k_tmp: ctx.alloc_shared(bmax * 512 * 4)?,
            v_tmp: ctx.alloc_shared(bmax * 512 * 4)?,
            idx_qk: ctx.alloc_shared(bmax * 640 * 4)?,
            q_rope: ctx.alloc_shared(bmax * fa_q_dim * 4)?,
            attn_out: ctx.alloc_shared(bmax * attn_dim * 4)?,
            attn_out_f16: ctx.alloc_shared(bmax * attn_dim * 2)?,
            block_out: ctx.alloc_shared(bmax * h_dim * 4)?,
            router_out: ctx.alloc_shared(bmax * (num_exp + 1) * 4)?,
            top_ids: ctx.alloc_shared(bmax * top_k * 4)?,
            top_w: ctx.alloc_shared(bmax * num_slots * 4)?,
            exp_counts: ctx.alloc_shared(num_exp * 4)?,
            exp_offsets: ctx.alloc_shared(num_exp * 4)?,
            bucket_tok: ctx.alloc_shared(bmax * top_k * 4)?,
            bucket_slot: ctx.alloc_shared(bmax * top_k * 4)?,
            moe_tiles: ctx.alloc_shared(((num_exp + 1 + (bmax * top_k + 15) / 16) * 8).max(8192))?,
            moe_ind: ctx.alloc_shared(64)?,
            inter: ctx.alloc_shared(bmax * num_slots * moe_i * 2)?,
            down_tmp: ctx.alloc_shared(bmax * num_slots * h_dim * 2)?,
            df_taps: ctx.alloc_shared(bmax * 5 * h_dim * 4)?,
            mrope_pos: ctx.alloc_shared_zeroed(bmax * 3 * 4)?,
            vis_embeds: ctx.alloc_shared(bmax * h_dim * 4)?,
            vis_pos: ctx.alloc_shared(bmax * 4)?,
            vis_count: ctx.alloc_shared(64)?,
            qsa_blocks: ctx.alloc_shared(((bmax + 3) / 4) * 512 * 4)?,
            qsa_scores: None,
            qsa_scores_cap_elems: 0,
            idx_iq: ctx.alloc_shared_zeroed((bmax + 16) * 4 * 128 * 2)?,
            args_ring: ctx.alloc_shared(4096 * 64)?,
        };

        let sb = QWEN4_MAX_SPEC_B;
        let max_blocks = (max_seq / 4).max(64);
        let n_lin = num_exec_linear;
        let spec = SpecBufs {
            hidden_hc: ctx.alloc_shared(sb * hc_dim * 4)?,
            hc_normed: ctx.alloc_shared(sb * hc_dim * 4)?,
            hc_down_out: ctx.alloc_shared(sb * 4 * hc_down_out * 4)?,
            hc_inject: ctx.alloc_shared(sb * 4 * 4)?,
            x_in: ctx.alloc_shared(sb * h_dim * 4)?,
            x_half: ctx.alloc_shared(sb * h_dim * 2)?,
            df_taps: ctx.alloc_shared(sb * 5 * h_dim * 4)?,
            ple_emb: ctx.alloc_shared(sb * h_dim * 4)?,
            ple_key_raw: ctx.alloc_shared(sb * hc_dim * 4)?,
            ple_val: ctx.alloc_shared(sb * h_dim * 4)?,
            ple_conv_in: ctx.alloc_shared(sb * hc_dim * 4)?,
            ple_conv_work: ctx.alloc_shared(hc_dim * 9 * 4)?,
            qkv: ctx.alloc_shared(sb * qkv_scratch_dim * 4)?,
            z: ctx.alloc_shared(sb * dn_v_dim * 4)?,
            k_tmp: ctx.alloc_shared(sb * 512 * 4)?,
            v_tmp: ctx.alloc_shared(sb * 512 * 4)?,
            idx_qk: ctx.alloc_shared(sb * 640 * 4)?,
            idx_q_rope: ctx.alloc_shared(sb * 512 * 4)?,
            qsa_blocks: ctx.alloc_shared(sb * 512 * 4)?,
            qsa_scores: ctx.alloc_shared(sb * max_blocks * 4)?,
            q_rope: ctx.alloc_shared(sb * fa_q_dim * 4)?,
            head_out: ctx.alloc_shared(sb * dn_v_dim * 4)?,
            head_sq4: ctx.alloc_shared(sb * (dn_nv * 2) * 4)?,
            attn_half: ctx.alloc_shared(sb * attn_dim * 2)?,
            attn_gsum: ctx.alloc_shared(sb * (attn_dim / 64) * 4)?,
            o_tmp: ctx.alloc_shared(sb * h_dim * 4)?,
            router_logits: ctx.alloc_shared(sb * num_exp * 4)?,
            shared_logit: ctx.alloc_shared(sb * 4 + 64)?,
            inter: ctx.alloc_shared(sb * num_slots * moe_i * 2)?,
            down_tmp: ctx.alloc_shared(sb * num_slots * h_dim * 4)?,
            final_half: ctx.alloc_shared(sb * h_dim * 2)?,
            final_gsum: ctx.alloc_shared(sb * (h_dim / 64) * 4)?,
            replay_qkv: ctx.alloc_shared(n_lin * sb * dn_qkv_dim * 4)?,
            replay_ab: ctx.alloc_shared(n_lin * sb * (dn_nv * 2) * 4)?,
            logits: ctx.alloc_shared(sb * cfg.vocab_size * 4)?,
            part_val: ctx.alloc_shared(sb * 256 * 4)?,
            part_idx: ctx.alloc_shared(sb * 256 * 4)?,
            out_id: ctx.alloc_shared(sb * 4 + 64)?,
            out_val: ctx.alloc_shared(sb * 4 + 64)?,
            scratch_desc: ctx.alloc_shared(std::mem::size_of::<Qwen4SpecScratchDesc>())?,
            run_args: ctx.alloc_shared(128)?,
            lm_args: ctx.alloc_shared(64)?,
            commit_descs: ctx.alloc_shared(5 * n_lin * std::mem::size_of::<Q4CommitLinearDesc>())?,
            commit_full_descs: ctx.alloc_shared(5 * num_exec_full.max(1) * std::mem::size_of::<Q4CommitFullDesc>())?,
            commit_args: ctx.alloc_shared(9 * 64)?,
            multi_slot_meta: ctx.alloc_shared(exec_layers.len() * std::mem::size_of::<Qwen4MultiSlotMeta>())?,
            moe_meta: ctx.alloc_shared(4096)?,
            step_args: ctx.alloc_shared((exec_layers.len() * 2 + 1) * 64)?,
            max_blocks,
        };

        // Commit all shared state/scratch buffers to residency set (critical for GPU pointer access!)
        ctx.commit_residency();

        // Populate layer descriptors + commit descriptors + scratch descriptors
        {
            let descs = buf_slice_mut::<Qwen4LayerDesc>(&sc.layer_descs, exec_layers.len());
            let cdescs = buf_slice_mut::<Q4CommitLinearDesc>(&spec.commit_descs, n_lin);
            let fdescs = buf_slice_mut::<Q4CommitFullDesc>(&spec.commit_full_descs, num_exec_full);
            let mut lin_i = 0usize;
            let mut full_i = 0usize;
            for (i, &phys_i) in exec_layers.iter().enumerate() {
                let lw = &weights.layers[phys_i];
                let (is_linear, lin_idx_u, in0, in1, in2, in3, out_p, aux0, aux1, aux2, aux3, s0, s1, s2, s3) =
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
                            cdescs[idx] = Q4CommitLinearDesc {
                                conv_w,
                                a_log,
                                dt_bias,
                                conv_state: dn_conv_states[idx].gpuAddress(),
                                rec_state: dn_rec_states[idx].gpuAddress(),
                                replay_qkv: spec.replay_qkv.gpuAddress() + (idx * sb * dn_qkv_dim * 4) as u64,
                                replay_ab: spec.replay_ab.gpuAddress() + (idx * sb * (dn_nv * 2) * 4) as u64,
                            };
                            (
                                1u32,
                                idx as u32,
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
                            fdescs[idx] = Q4CommitFullDesc {
                                k_cache: kv_k_caches[idx].gpuAddress(),
                                v_cache: kv_v_caches[idx].gpuAddress(),
                                idx_raw_k: idx_raw_k_caches[idx].gpuAddress(),
                                idx_blk_k: idx_blk_k_caches[idx].gpuAddress(),
                                idx_k_norm,
                            };
                            (
                                0u32,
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
                    _pad0: lin_idx_u,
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
                lm_p: weights.lm_head.packed,
                logits: sc.logits.gpuAddress(),
                part_val: sc.part_val.gpuAddress(),
                part_idx: sc.part_idx.gpuAddress(),
                out_val: sc.out_val.gpuAddress(),
                out_idx: sc.out_idx.gpuAddress(),
                df_taps: sc.df_taps.gpuAddress(),
            };

            buf_slice_mut::<Q4LmArgs>(&sc.lm_args, 1)[0] = Q4LmArgs {
                vocab_size: cfg.vocab_size as u32,
            };
            buf_slice_mut::<Qwen4SpecScratchDesc>(&spec.scratch_desc, 1)[0] = Qwen4SpecScratchDesc {
                embed_p: weights.embed_tokens.packed,
                final_hc_norm: weights.final_hc.hc_norm,
                final_hc_down: weights.final_hc.down.packed,
                final_hc_up: weights.final_hc.up.packed,
                hidden_hc: spec.hidden_hc.gpuAddress(),
                hc_normed: spec.hc_normed.gpuAddress(),
                hc_down_out: spec.hc_down_out.gpuAddress(),
                hc_inject: spec.hc_inject.gpuAddress(),
                x_in: spec.x_in.gpuAddress(),
                x_half: spec.x_half.gpuAddress(),
                df_taps: spec.df_taps.gpuAddress(),
                ple_emb: spec.ple_emb.gpuAddress(),
                ple_key_raw: spec.ple_key_raw.gpuAddress(),
                ple_val: spec.ple_val.gpuAddress(),
                ple_conv_in: spec.ple_conv_in.gpuAddress(),
                ple_conv_work: spec.ple_conv_work.gpuAddress(),
                qkv: spec.qkv.gpuAddress(),
                z: spec.z.gpuAddress(),
                k_tmp: spec.k_tmp.gpuAddress(),
                v_tmp: spec.v_tmp.gpuAddress(),
                idx_qk: spec.idx_qk.gpuAddress(),
                idx_q_rope: spec.idx_q_rope.gpuAddress(),
                qsa_blocks: spec.qsa_blocks.gpuAddress(),
                qsa_scores: spec.qsa_scores.gpuAddress(),
                q_rope: spec.q_rope.gpuAddress(),
                head_out: spec.head_out.gpuAddress(),
                head_sq4: spec.head_sq4.gpuAddress(),
                attn_half: spec.attn_half.gpuAddress(),
                attn_gsum: spec.attn_gsum.gpuAddress(),
                o_tmp: spec.o_tmp.gpuAddress(),
                router_logits: spec.router_logits.gpuAddress(),
                shared_logit: spec.shared_logit.gpuAddress(),
                inter: spec.inter.gpuAddress(),
                down_tmp: spec.down_tmp.gpuAddress(),
                final_half: spec.final_half.gpuAddress(),
                final_gsum: spec.final_gsum.gpuAddress(),
                replay_qkv: spec.replay_qkv.gpuAddress(),
                replay_ab: spec.replay_ab.gpuAddress(),
                moe_meta: spec.moe_meta.gpuAddress(),
            };
            let sa_base = spec.step_args.contents().as_ptr() as *mut u8;
            for l in 0..exec_layers.len() {
                unsafe {
                    *(sa_base.add((l * 2) * 64) as *mut Q4SpecStepArg) = Q4SpecStepArg {
                        layer: l as u32,
                        mode: 0,
                        _p0: 0,
                        _p1: 0,
                    };
                    *(sa_base.add((l * 2 + 1) * 64) as *mut Q4SpecStepArg) = Q4SpecStepArg {
                        layer: l as u32,
                        mode: 1,
                        _p0: 0,
                        _p1: 0,
                    };
                }
            }
            unsafe {
                *(sa_base.add((exec_layers.len() * 2) * 64) as *mut Q4SpecStepArg) = Q4SpecStepArg {
                    layer: 0,
                    mode: 2,
                    _p0: 0,
                    _p1: 0,
                };
            }
        }

        let (think_start_id, think_end_id) = Self::detect_think_token_ids(model_dir);

        let default_prefill_chunk = ctx
            .profile
            .recommended_prefill_chunk
            .clamp(128, QWEN4_PREFILL_CHUNK);
        let mut eng = Self {
            ctx,
            cfg,
            weights,
            ple_reader,
            max_seq,
            prefill_chunk: default_prefill_chunk,
            prefill_layers_per_cb: exec_layers.len().max(1),
            ui_friendly: false,
            pos: 0,
            last_ple_ms: 0.0,
            last_gpu_ms: 0.0,
            exec_layers,
            num_exec_linear,
            num_exec_full,
            loop_rt,
            dummy_loop_desc,
            think_start_id,
            think_end_id,
            in_thinking: false,
            dn_conv_states,
            dn_rec_states,
            kv_k_caches,
            kv_v_caches,
            kv_k_pages,
            kv_v_pages,
            kv_page_pool: Vec::new(),
            kv_page_bytes,
            kv_max_pages,
            idx_raw_k_caches,
            idx_blk_k_caches,
            idx_pages,
            idx_page_pool: Vec::new(),
            ple_conv_state,
            extra_slots: (1..QWEN4_MAX_BATCH_SLOTS).map(|_| None).collect(),
            sc,
            pf,
            spec,
            p_persistent,
            p_persistent_loop,
            p_lm_head,
            p_argmax,
            p_spec_verify,
            p_spec_verify_loop,
            p_multi_slot,
            p_multi_slot_loop,
            p_loop_prep,
            p_loop_bf16_mv,
            p_loop_finish,
            p_loop_cd,
            p_loop_copy,
            p_spec_lm_head,
            p_spec_argmax_final,
            p_spec_commit_dn,
            p_spec_commit_dn_qk,
            p_spec_commit_ple,
            p_spec_commit_fa_tree,
            spec_fast,
            p_embed_batch,
            p_inject_vision_embeds,
            p_gemm_mma_f16x,
            p_gemm_mma_f16x_q4,
            p_gemm_mma_64x128,
            p_gemm_mma_64x128_q4,
            p_gemm_mma_64x128_f16x,
            p_gemm_mma_64x128_f16x_q4,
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
            p_fa_idx_raw_batch,
            p_fa_idx_blk_batch,
            p_fa_qsa_iq_batch,
            p_fa_qsa_score_batch,
            p_fa_qsa_topk_batch,
            p_fa_attn_batch,
            p_fa_attn_batch_qsa,
            p_moe_route_batch,
            p_moe_bucket_build,
            p_moe_gu_mma,
            p_moe_dn_mma,
            p_moe_reduce_inj,
            p_prescale_row,
            p_copy_tap_batch,
            mtp: None,
            dflash2: None,
            vision: None,
            rope_pos_delta: 0,
            layer_limit_override: None,
            last_qsa_prefill_groups: 0,
            last_qsa_prefill_pos: 0,
            last_qsa_decode_pos: 0,
        };
        eng.reset_state();
        // Start non-blocking background sequential page-cache warmer for 12 GB PLE tables (~2s on NVMe, 0 wired GPU RAM!)
        if let Some(ref pr) = eng.ple_reader {
            let _ = pr.spawn_bg_warmer();
        }
        Ok(eng)
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.weights.total_weight_bytes
            + self.mtp.as_ref().map_or(0, |m| m.weights.total_weight_bytes)
            + self.dflash2.as_ref().map_or(0, |d| d.total_weight_bytes as u64)
            + self.vision.as_ref().map_or(0, |v| v.total_weight_bytes as u64)
            + self.loop_rt.as_ref().map_or(0, |l| l.adapter_bytes)
    }

    fn df_tap_layers(&self) -> [u32; 5] {
        self.dflash2
            .as_ref()
            .map_or([u32::MAX; 5], |d| d.cfg.tap_layers_u32())
    }

    pub fn loop_depth(&self) -> usize {
        self.loop_rt.as_ref().map_or(1, |l| l.depth)
    }

    fn detect_think_token_ids(model_dir: &Path) -> (Option<u32>, Option<u32>) {
        let mut ts: Option<u32> = None;
        let mut te: Option<u32> = None;
        if let Ok(txt) = std::fs::read_to_string(model_dir.join("tokenizer_config.json")) {
            if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                if let Some(map) = v.get("added_tokens_decoder").and_then(|x| x.as_object()) {
                    for (id_str, entry) in map {
                        if let (Ok(id), Some(content)) = (
                            id_str.parse::<u32>(),
                            entry.get("content").and_then(|c| c.as_str()),
                        ) {
                            if content == "<think>" {
                                ts = Some(id);
                            } else if content == "</think>" {
                                te = Some(id);
                            }
                        }
                    }
                }
            }
        }
        if ts.is_none() || te.is_none() {
            if let Ok(tok) = crate::tokenizer::QwenTokenizer::load(model_dir) {
                if ts.is_none() {
                    ts = tok.token_to_id("<think>");
                }
                if te.is_none() {
                    te = tok.token_to_id("</think>");
                }
            }
        }
        (ts, te)
    }

    #[inline]
    fn next_thinking_state(&self, cur: bool, tok: u32) -> bool {
        if Some(tok) == self.think_start_id {
            true
        } else if Some(tok) == self.think_end_id {
            false
        } else {
            cur
        }
    }

    #[inline]
    fn cd_active_for(&self, in_think: bool) -> bool {
        in_think || self.think_start_id.is_none()
    }

    pub fn load_seconds(&self) -> f64 {
        self.weights.load_seconds
    }

    pub fn logits_slice(&self) -> &[f32] {
        buf_slice::<f32>(&self.sc.logits, self.cfg.vocab_size)
    }

    pub fn attach_mtp(&mut self, mtp_dir: &Path) -> Result<(), String> {
        if self.cfg.hidden_size != 2048 || self.cfg.num_experts != 256 {
            return Err(format!(
                "Qwen4 MTP drafter currently requires H=2048, E=256 (model has H={}, E={})",
                self.cfg.hidden_size, self.cfg.num_experts
            ));
        }
        let m = Qwen4MtpState::new(
            &mut self.ctx,
            &self.cfg,
            mtp_dir,
            self.weights.embed_tokens.packed,
            self.max_seq,
            QWEN4_PREFILL_CHUNK,
        )?;
        println!(
            "Loaded Qwen4 MTP head: {:.2} MB in {:.2}s (4-bit uniform, persistent Metal 4!)",
            m.weights.total_weight_bytes as f64 / 1e6,
            m.weights.load_seconds
        );
        self.mtp = Some(m);
        Ok(())
    }

    pub fn attach_dflash2(&mut self, dflash_dir: &Path) -> Result<(), String> {
        if self.cfg.hidden_size != 2048 {
            return Err(format!(
                "DFlash2 drafter currently requires H=2048 (model has H={})",
                self.cfg.hidden_size
            ));
        }
        let df = crate::dflash2::Dflash2State::load(
            &mut self.ctx,
            dflash_dir,
            &self.cfg,
            self.weights.embed_tokens.packed,
            self.weights.lm_head.packed,
        )?;
        println!(
            "Loaded DFlash2 drafter: {:.1} MB in {:.2}s (5L causal SW-GQA W={}, block={}, taps={:?}, head={})",
            df.total_weight_bytes as f64 / 1e6,
            df.load_seconds,
            df.cfg.sliding_window,
            df.cfg.block_size,
            df.cfg.target_layer_ids,
            if df.full_head { "full-248k" } else { "65k+512supp" },
        );
        self.dflash2 = Some(df);
        Ok(())
    }

    pub fn attach_vision(&mut self, vision_path: &Path) -> Result<(), String> {
        let vis = crate::vision::Qwen4VisionEncoder::load(&mut self.ctx, vision_path)?;
        if vis.cfg.out_hidden_size != self.cfg.hidden_size {
            return Err(format!(
                "Vision tower out_hidden_size={} does not match Qwen4 hidden_size={}",
                vis.cfg.out_hidden_size, self.cfg.hidden_size
            ));
        }
        eprintln!(
            "[sinter] Loaded Qwen4 Vision tower: {:.1} MB in {:.2}s ({}L ViT H={}, {} heads, patch={}, merge={} -> {})",
            vis.total_weight_bytes as f64 / 1e6,
            vis.load_seconds,
            vis.cfg.depth,
            vis.cfg.hidden_size,
            vis.cfg.num_heads,
            vis.cfg.patch_size,
            vis.cfg.spatial_merge_size,
            vis.cfg.out_hidden_size,
        );
        self.vision = Some(vis);
        Ok(())
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Preprocess and encode raw image bytes on Metal 4, returning `(merged_h, merged_w, embeds_f32)`.
    pub fn encode_image_bytes(
        &mut self,
        bytes: &[u8],
        max_pixels: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let Some(ref mut vis) = self.vision else {
            return Err("Vision tower is not loaded on this model (pass --vision <path-or-repo>)".into());
        };
        let img = vis.preprocess_image_bytes(bytes, max_pixels)?;
        let embeds = vis.encode_image(&mut self.ctx, &img)?;
        Ok((img.merged_h, img.merged_w, embeds))
    }

    pub fn set_dflash2_full_head(&mut self, full_head: bool) {
        if let Some(ref mut df) = self.dflash2 {
            df.full_head = full_head;
        }
    }

    pub fn prepare_dflash2_vocab_slot(
        &mut self,
        slot: usize,
        prompt_tokens: &[u32],
        eos_ids: &[u32],
    ) -> Option<(u32, usize)> {
        let df = self.dflash2.as_mut()?;
        if slot > 0 {
            let _ = df.ensure_slot(&mut self.ctx, slot);
        }
        Some(df.prepare_vocab_slot(slot, prompt_tokens, eos_ids))
    }

    pub fn observe_dflash2_tokens_slot(&mut self, slot: usize, tokens: &[u32]) {
        if let Some(ref mut df) = self.dflash2 {
            df.observe_tokens_slot(slot, tokens);
        }
    }

    pub fn dflash2_draft_with_conf(
        &mut self,
        anchor_tok: u32,
        vocab_limit: Option<u32>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let pos = self.pos;
        let Some(ref mut df) = self.dflash2 else {
            return Ok((Vec::new(), Vec::new()));
        };
        df.draft_with_conf(&mut self.ctx, anchor_tok, pos, vocab_limit)
    }

    pub fn prepare_mtp_dvocab(&mut self, prompt_tokens: &[u32], eos_ids: &[u32]) -> Option<u32> {
        let limit = choose_mtp_vocab_limit(prompt_tokens, self.cfg.vocab_size);
        self.mtp
            .as_mut()
            .map(|m| m.prepare_dvocab(prompt_tokens, eos_ids, self.cfg.vocab_size, limit))
    }

    fn alloc_or_pop_kv_page(
        ctx: &mut Metal4Context,
        pool: &mut Vec<SharedKvPage>,
        page_bytes: usize,
        allocated_new: &mut bool,
    ) -> Result<SharedKvPage, String> {
        while let Some(p) = pool.pop() {
            if Arc::strong_count(&p) == 1 {
                return Ok(p);
            }
        }
        *allocated_new = true;
        Ok(Arc::new(ctx.alloc_shared(page_bytes)?))
    }

    fn recycle_kv_page(pool: &mut Vec<SharedKvPage>, page: SharedKvPage) {
        if Arc::strong_count(&page) == 1 {
            pool.push(page);
        }
    }

    /// Ensure slot 0 has enough 256-token KV pages allocated across all Full Attention layers
    /// to cover `[write_start..write_end)`, performing Copy-on-Write if any target write page
    /// is shared with a prefix snapshot or another active batch slot.
    fn ensure_kv_pages_slot0(&mut self, write_start: usize, write_end: usize) -> Result<(), String> {
        let need_pages = ((write_end + QWEN4_KV_PAGE_TOKENS - 1) / QWEN4_KV_PAGE_TOKENS)
            .max(1)
            .min(self.kv_max_pages);
        let first_write_page = (write_start / QWEN4_KV_PAGE_TOKENS).min(need_pages - 1);
        let mut allocated_new = false;
        let max_p = self.kv_max_pages;
        let page_bytes = self.kv_page_bytes;
        for fi in 0..self.kv_k_caches.len() {
            while self.kv_k_pages[fi].len() < need_pages {
                let p_idx = self.kv_k_pages[fi].len();
                let kp = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new)?;
                let vp = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new)?;
                buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p)[p_idx] = kp.gpuAddress();
                buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p)[p_idx] = vp.gpuAddress();
                self.kv_k_pages[fi].push(kp);
                self.kv_v_pages[fi].push(vp);
            }
            while self.idx_pages[fi].len() < need_pages {
                let p_idx = self.idx_pages[fi].len();
                let ip = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.idx_page_pool, QWEN4_IDX_PAGE_BYTES, &mut allocated_new)?;
                buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p)[p_idx] = ip.gpuAddress();
                buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p)[p_idx] = ip.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                self.idx_pages[fi].push(ip);
            }
            for p_idx in first_write_page..need_pages {
                if Arc::strong_count(&self.kv_k_pages[fi][p_idx]) > 1 {
                    let nk = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new)?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.kv_k_pages[fi][p_idx].contents().as_ptr() as *const u8,
                            nk.contents().as_ptr() as *mut u8,
                            page_bytes,
                        );
                    }
                    buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p)[p_idx] = nk.gpuAddress();
                    self.kv_k_pages[fi][p_idx] = nk;
                }
                if Arc::strong_count(&self.kv_v_pages[fi][p_idx]) > 1 {
                    let nv = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new)?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.kv_v_pages[fi][p_idx].contents().as_ptr() as *const u8,
                            nv.contents().as_ptr() as *mut u8,
                            page_bytes,
                        );
                    }
                    buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p)[p_idx] = nv.gpuAddress();
                    self.kv_v_pages[fi][p_idx] = nv;
                }
                if Arc::strong_count(&self.idx_pages[fi][p_idx]) > 1 {
                    let ni = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.idx_page_pool, QWEN4_IDX_PAGE_BYTES, &mut allocated_new)?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.idx_pages[fi][p_idx].contents().as_ptr() as *const u8,
                            ni.contents().as_ptr() as *mut u8,
                            QWEN4_IDX_PAGE_BYTES,
                        );
                    }
                    buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p)[p_idx] = ni.gpuAddress();
                    buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p)[p_idx] = ni.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                    self.idx_pages[fi][p_idx] = ni;
                }
            }
        }
        if allocated_new {
            self.ctx.commit_residency();
        }
        Ok(())
    }

    /// Ensure any slot `0..QWEN4_MAX_BATCH_SLOTS` has enough private/CoW 256-token KV pages for `[write_start..write_end)`.
    fn ensure_kv_pages_slot(&mut self, slot: usize, write_start: usize, write_end: usize) -> Result<(), String> {
        if slot == 0 {
            return self.ensure_kv_pages_slot0(write_start, write_end);
        }
        let need_pages = ((write_end + QWEN4_KV_PAGE_TOKENS - 1) / QWEN4_KV_PAGE_TOKENS)
            .max(1)
            .min(self.kv_max_pages);
        let first_write_page = (write_start / QWEN4_KV_PAGE_TOKENS).min(need_pages - 1);
        let mut allocated_new = false;
        let max_p = self.kv_max_pages;
        let page_bytes = self.kv_page_bytes;
        let extra = self.extra_slots[slot - 1]
            .as_mut()
            .expect("ensure_kv_pages_slot called before ensure_slot");
        for fi in 0..extra.kv_k_caches.len() {
            while extra.kv_k_pages[fi].len() < need_pages {
                let p_idx = extra.kv_k_pages[fi].len();
                let kp = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new)?;
                let vp = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new)?;
                buf_slice_mut::<u64>(&extra.kv_k_caches[fi], max_p)[p_idx] = kp.gpuAddress();
                buf_slice_mut::<u64>(&extra.kv_v_caches[fi], max_p)[p_idx] = vp.gpuAddress();
                extra.kv_k_pages[fi].push(kp);
                extra.kv_v_pages[fi].push(vp);
            }
            while extra.idx_pages[fi].len() < need_pages {
                let p_idx = extra.idx_pages[fi].len();
                let ip = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.idx_page_pool, QWEN4_IDX_PAGE_BYTES, &mut allocated_new)?;
                buf_slice_mut::<u64>(&extra.idx_raw_k_caches[fi], max_p)[p_idx] = ip.gpuAddress();
                buf_slice_mut::<u64>(&extra.idx_blk_k_caches[fi], max_p)[p_idx] = ip.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                extra.idx_pages[fi].push(ip);
            }
            for p_idx in first_write_page..need_pages {
                if Arc::strong_count(&extra.kv_k_pages[fi][p_idx]) > 1 {
                    let nk = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new)?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            extra.kv_k_pages[fi][p_idx].contents().as_ptr() as *const u8,
                            nk.contents().as_ptr() as *mut u8,
                            page_bytes,
                        );
                    }
                    buf_slice_mut::<u64>(&extra.kv_k_caches[fi], max_p)[p_idx] = nk.gpuAddress();
                    extra.kv_k_pages[fi][p_idx] = nk;
                }
                if Arc::strong_count(&extra.kv_v_pages[fi][p_idx]) > 1 {
                    let nv = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new)?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            extra.kv_v_pages[fi][p_idx].contents().as_ptr() as *const u8,
                            nv.contents().as_ptr() as *mut u8,
                            page_bytes,
                        );
                    }
                    buf_slice_mut::<u64>(&extra.kv_v_caches[fi], max_p)[p_idx] = nv.gpuAddress();
                    extra.kv_v_pages[fi][p_idx] = nv;
                }
                if Arc::strong_count(&extra.idx_pages[fi][p_idx]) > 1 {
                    let ni = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.idx_page_pool, QWEN4_IDX_PAGE_BYTES, &mut allocated_new)?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            extra.idx_pages[fi][p_idx].contents().as_ptr() as *const u8,
                            ni.contents().as_ptr() as *mut u8,
                            QWEN4_IDX_PAGE_BYTES,
                        );
                    }
                    buf_slice_mut::<u64>(&extra.idx_raw_k_caches[fi], max_p)[p_idx] = ni.gpuAddress();
                    buf_slice_mut::<u64>(&extra.idx_blk_k_caches[fi], max_p)[p_idx] = ni.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                    extra.idx_pages[fi][p_idx] = ni;
                }
            }
        }
        if allocated_new {
            self.ctx.commit_residency();
        }
        Ok(())
    }

    pub fn reset_state(&mut self) {
        let prev_pos = (self.pos as usize + 8).min(self.max_seq);
        self.pos = 0;
        self.rope_pos_delta = 0;
        self.in_thinking = false;
        self.last_qsa_prefill_groups = 0;
        self.last_qsa_prefill_pos = 0;
        self.last_qsa_decode_pos = 0;
        if let Some(ref lrt) = self.loop_rt {
            unsafe {
                std::ptr::write_bytes(lrt.echolock_state.contents().as_ptr() as *mut u8, 0, 64);
            }
        }
        if let Some(ref mut pr) = self.ple_reader {
            pr.reset();
        }
        if let Some(ref mut m) = self.mtp {
            m.reset();
        }
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
        let zero_buf = |b: &Retained<ProtocolObject<dyn MTLBuffer>>| unsafe {
            std::ptr::write_bytes(b.contents().as_ptr() as *mut u8, 0, b.length());
        };
        for b in &self.dn_conv_states { zero_buf(b); }
        for b in &self.dn_rec_states { zero_buf(b); }
        zero_buf(&self.ple_conv_state);
        // Release extra KV pages (> page 0) back to the free-list pool (only if exclusively owned),
        // and ensure page 0 is private before zeroing its used prefix!
        let max_p = self.kv_max_pages;
        let page_bytes = self.kv_page_bytes;
        let mut allocated_new = false;
        for fi in 0..self.kv_k_pages.len() {
            while self.kv_k_pages[fi].len() > 1 {
                let p_idx = self.kv_k_pages[fi].len() - 1;
                if let Some(kp) = self.kv_k_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.kv_page_pool, kp);
                }
                if let Some(vp) = self.kv_v_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.kv_page_pool, vp);
                }
                buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p)[p_idx] = 0;
                buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p)[p_idx] = 0;
            }
            let need_priv_k = self.kv_k_pages[fi].is_empty() || Arc::strong_count(&self.kv_k_pages[fi][0]) > 1;
            if need_priv_k {
                if let Ok(nk) = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new) {
                    buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p)[0] = nk.gpuAddress();
                    if self.kv_k_pages[fi].is_empty() {
                        self.kv_k_pages[fi].push(nk);
                    } else {
                        self.kv_k_pages[fi][0] = nk;
                    }
                }
            }
            let need_priv_v = self.kv_v_pages[fi].is_empty() || Arc::strong_count(&self.kv_v_pages[fi][0]) > 1;
            if need_priv_v {
                if let Ok(nv) = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new) {
                    buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p)[0] = nv.gpuAddress();
                    if self.kv_v_pages[fi].is_empty() {
                        self.kv_v_pages[fi].push(nv);
                    } else {
                        self.kv_v_pages[fi][0] = nv;
                    }
                }
            }
            while self.idx_pages[fi].len() > 1 {
                let p_idx = self.idx_pages[fi].len() - 1;
                if let Some(ip) = self.idx_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.idx_page_pool, ip);
                }
                buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p)[p_idx] = 0;
                buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p)[p_idx] = 0;
            }
            let need_priv_idx = self.idx_pages[fi].is_empty() || Arc::strong_count(&self.idx_pages[fi][0]) > 1;
            if need_priv_idx {
                if let Ok(ni) = Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.idx_page_pool, QWEN4_IDX_PAGE_BYTES, &mut allocated_new) {
                    buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p)[0] = ni.gpuAddress();
                    buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p)[0] = ni.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                    if self.idx_pages[fi].is_empty() {
                        self.idx_pages[fi].push(ni);
                    } else {
                        self.idx_pages[fi][0] = ni;
                    }
                }
            }
        }
        if allocated_new {
            self.ctx.commit_residency();
        }
        if prev_pos > 0 {
            let p0_toks = prev_pos.min(QWEN4_KV_PAGE_TOKENS);
            if self.cfg.kv_q4 {
                let head_stride = QWEN4_KV_PAGE_TOKENS * 128;
                let head_zero = p0_toks * 128;
                let sc_base = 2 * QWEN4_KV_PAGE_TOKENS * 128;
                let sc_stride = QWEN4_KV_PAGE_TOKENS * 32;
                let sc_zero = p0_toks * 32;
                for fi in 0..self.kv_k_pages.len() {
                    for b in [self.kv_k_pages[fi].first(), self.kv_v_pages[fi].first()]
                        .into_iter()
                        .flatten()
                    {
                        unsafe {
                            let p = b.contents().as_ptr() as *mut u8;
                            for h in 0..2 {
                                std::ptr::write_bytes(p.add(h * head_stride), 0, head_zero);
                                std::ptr::write_bytes(p.add(sc_base + h * sc_stride), 0, sc_zero);
                            }
                        }
                    }
                }
            } else if self.cfg.kv_int8 {
                let head_stride = QWEN4_KV_PAGE_TOKENS * 256;
                let head_zero = p0_toks * 256;
                let sc_base = 2 * QWEN4_KV_PAGE_TOKENS * 256;
                let sc_stride = QWEN4_KV_PAGE_TOKENS * 16;
                let sc_zero = p0_toks * 16;
                for fi in 0..self.kv_k_pages.len() {
                    for b in [self.kv_k_pages[fi].first(), self.kv_v_pages[fi].first()]
                        .into_iter()
                        .flatten()
                    {
                        unsafe {
                            let p = b.contents().as_ptr() as *mut u8;
                            for h in 0..2 {
                                std::ptr::write_bytes(p.add(h * head_stride), 0, head_zero);
                                std::ptr::write_bytes(p.add(sc_base + h * sc_stride), 0, sc_zero);
                            }
                        }
                    }
                }
            } else {
                let head_stride = QWEN4_KV_PAGE_TOKENS * 256 * 2;
                let head_zero = p0_toks * 256 * 2;
                for fi in 0..self.kv_k_pages.len() {
                    for b in [self.kv_k_pages[fi].first(), self.kv_v_pages[fi].first()]
                        .into_iter()
                        .flatten()
                    {
                        unsafe {
                            let p = b.contents().as_ptr() as *mut u8;
                            for h in 0..2 {
                                std::ptr::write_bytes(p.add(h * head_stride), 0, head_zero);
                            }
                        }
                    }
                }
            }
            let raw_zero = (p0_toks * 128 * 2).min(QWEN4_IDX_RAW_PAGE_BYTES);
            let blk_zero = (((p0_toks / self.cfg.indexer_compress_ratio) + 2) * 128 * 2).min(QWEN4_IDX_BLK_PAGE_BYTES);
            for pages in &self.idx_pages {
                if let Some(p0) = pages.first() {
                    unsafe {
                        let ptr = p0.contents().as_ptr() as *mut u8;
                        std::ptr::write_bytes(ptr, 0, raw_zero);
                        std::ptr::write_bytes(ptr.add(QWEN4_IDX_RAW_PAGE_BYTES), 0, blk_zero);
                    }
                }
            }
        }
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

        let full_pages = pos / QWEN4_KV_PAGE_TOKENS;
        let tail_len = pos % QWEN4_KV_PAGE_TOKENS;
        let mut dn_rec = Vec::with_capacity(self.dn_rec_states.len() + self.idx_pages.len() * 2);
        for b in &self.dn_rec_states {
            dn_rec.push(buf_slice::<u8>(b, b.length()).to_vec());
        }
        // Zero-copy CoW for full 256-token QSA indexer pages; copy only the <256-token tail into `dn_rec`!
        let mut cow_idx: Vec<Vec<SharedKvPage>> = Vec::with_capacity(self.idx_pages.len());
        let tail_raw_bytes = tail_len * 128 * 2;
        let tail_blk_bytes = (tail_len / self.cfg.indexer_compress_ratio) * 128 * 2;
        for ips in &self.idx_pages {
            let n_full = full_pages.min(ips.len());
            cow_idx.push(ips[..n_full].iter().map(Arc::clone).collect());
            if tail_raw_bytes > 0 && full_pages < ips.len() {
                dn_rec.push(buf_slice::<u8>(&ips[full_pages], tail_raw_bytes).to_vec());
            } else {
                dn_rec.push(Vec::new());
            }
        }
        for ips in &self.idx_pages {
            if tail_blk_bytes > 0 && full_pages < ips.len() {
                let mut v = vec![0u8; tail_blk_bytes];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (ips[full_pages].contents().as_ptr() as *const u8).add(QWEN4_IDX_RAW_PAGE_BYTES),
                        v.as_mut_ptr(),
                        tail_blk_bytes,
                    );
                }
                dn_rec.push(v);
            } else {
                dn_rec.push(Vec::new());
            }
        }

        // Zero-copy CoW snapshot: complete 256-token KV pages are shared via Arc clone (0 bytes copied!);
        // only the partial tail (< 256 tokens) is copied into CPU `kv_k` / `kv_v`.
        let mut cow_k: Vec<Vec<SharedKvPage>> = Vec::with_capacity(self.kv_k_pages.len());
        let mut cow_v: Vec<Vec<SharedKvPage>> = Vec::with_capacity(self.kv_v_pages.len());
        let mut kv_k = Vec::with_capacity(self.kv_k_pages.len());
        let mut kv_v = Vec::with_capacity(self.kv_v_pages.len());
        if self.cfg.kv_q4 {
            let tail_data = tail_len * 128;
            let tail_sc = tail_len * 32;
            let pg_head_stride = QWEN4_KV_PAGE_TOKENS * 128;
            let pg_sc_base = 2 * QWEN4_KV_PAGE_TOKENS * 128;
            let pg_sc_stride = QWEN4_KV_PAGE_TOKENS * 32;
            for (kps, vps) in self.kv_k_pages.iter().zip(self.kv_v_pages.iter()) {
                let n_full = full_pages.min(kps.len()).min(vps.len());
                cow_k.push(kps[..n_full].iter().map(Arc::clone).collect());
                cow_v.push(vps[..n_full].iter().map(Arc::clone).collect());
                let mut kc = vec![0u8; 2 * (tail_data + tail_sc)];
                let mut vc = vec![0u8; 2 * (tail_data + tail_sc)];
                if tail_len > 0 && full_pages < kps.len() && full_pages < vps.len() {
                    unsafe {
                        let ks = kps[full_pages].contents().as_ptr() as *const u8;
                        let vs = vps[full_pages].contents().as_ptr() as *const u8;
                        for h in 0..2 {
                            std::ptr::copy_nonoverlapping(
                                ks.add(h * pg_head_stride),
                                kc.as_mut_ptr().add(h * tail_data),
                                tail_data,
                            );
                            std::ptr::copy_nonoverlapping(
                                vs.add(h * pg_head_stride),
                                vc.as_mut_ptr().add(h * tail_data),
                                tail_data,
                            );
                            std::ptr::copy_nonoverlapping(
                                ks.add(pg_sc_base + h * pg_sc_stride),
                                kc.as_mut_ptr().add(2 * tail_data + h * tail_sc),
                                tail_sc,
                            );
                            std::ptr::copy_nonoverlapping(
                                vs.add(pg_sc_base + h * pg_sc_stride),
                                vc.as_mut_ptr().add(2 * tail_data + h * tail_sc),
                                tail_sc,
                            );
                        }
                    }
                }
                kv_k.push(kc);
                kv_v.push(vc);
            }
        } else if self.cfg.kv_int8 {
            let tail_data = tail_len * 256;
            let tail_sc = tail_len * 16;
            let pg_head_stride = QWEN4_KV_PAGE_TOKENS * 256;
            let pg_sc_base = 2 * QWEN4_KV_PAGE_TOKENS * 256;
            let pg_sc_stride = QWEN4_KV_PAGE_TOKENS * 16;
            for (kps, vps) in self.kv_k_pages.iter().zip(self.kv_v_pages.iter()) {
                let n_full = full_pages.min(kps.len()).min(vps.len());
                cow_k.push(kps[..n_full].iter().map(Arc::clone).collect());
                cow_v.push(vps[..n_full].iter().map(Arc::clone).collect());
                let mut kc = vec![0u8; 2 * (tail_data + tail_sc)];
                let mut vc = vec![0u8; 2 * (tail_data + tail_sc)];
                if tail_len > 0 && full_pages < kps.len() && full_pages < vps.len() {
                    unsafe {
                        let ks = kps[full_pages].contents().as_ptr() as *const u8;
                        let vs = vps[full_pages].contents().as_ptr() as *const u8;
                        for h in 0..2 {
                            std::ptr::copy_nonoverlapping(
                                ks.add(h * pg_head_stride),
                                kc.as_mut_ptr().add(h * tail_data),
                                tail_data,
                            );
                            std::ptr::copy_nonoverlapping(
                                vs.add(h * pg_head_stride),
                                vc.as_mut_ptr().add(h * tail_data),
                                tail_data,
                            );
                            std::ptr::copy_nonoverlapping(
                                ks.add(pg_sc_base + h * pg_sc_stride),
                                kc.as_mut_ptr().add(2 * tail_data + h * tail_sc),
                                tail_sc,
                            );
                            std::ptr::copy_nonoverlapping(
                                vs.add(pg_sc_base + h * pg_sc_stride),
                                vc.as_mut_ptr().add(2 * tail_data + h * tail_sc),
                                tail_sc,
                            );
                        }
                    }
                }
                kv_k.push(kc);
                kv_v.push(vc);
            }
        } else {
            let tail_copy = tail_len * 256 * 2;
            let pg_head_stride = QWEN4_KV_PAGE_TOKENS * 256 * 2;
            for (kps, vps) in self.kv_k_pages.iter().zip(self.kv_v_pages.iter()) {
                let n_full = full_pages.min(kps.len()).min(vps.len());
                cow_k.push(kps[..n_full].iter().map(Arc::clone).collect());
                cow_v.push(vps[..n_full].iter().map(Arc::clone).collect());
                let mut kc = vec![0u8; 2 * tail_copy];
                let mut vc = vec![0u8; 2 * tail_copy];
                if tail_copy > 0 && full_pages < kps.len() && full_pages < vps.len() {
                    unsafe {
                        let ks = kps[full_pages].contents().as_ptr() as *const u8;
                        let vs = vps[full_pages].contents().as_ptr() as *const u8;
                        for h in 0..2 {
                            std::ptr::copy_nonoverlapping(
                                ks.add(h * pg_head_stride),
                                kc.as_mut_ptr().add(h * tail_copy),
                                tail_copy,
                            );
                            std::ptr::copy_nonoverlapping(
                                vs.add(h * pg_head_stride),
                                vc.as_mut_ptr().add(h * tail_copy),
                                tail_copy,
                            );
                        }
                    }
                }
                kv_k.push(kc);
                kv_v.push(vc);
            }
        }
        let mtp_snap = self.mtp.as_ref().map(|m| m.snapshot());
        let df_snap = self.dflash2.as_ref().map(|d| d.snapshot());
        StateSnapshot::new_qwen4(tokens, pos, dn_conv, dn_rec, kv_k, kv_v, mtp_snap)
            .with_q4_cow_pages(cow_k, cow_v)
            .with_q4_cow_idx_pages(cow_idx)
            .with_multimodal_meta(self.rope_pos_delta, 0)
            .with_dflash2(df_snap)
    }

    pub fn restore_state(&mut self, snap: &StateSnapshot) {
        let pos = snap.kv_len();
        self.pos = pos as u32;
        self.rope_pos_delta = snap.rope_pos_delta();
        let mut th = false;
        for &t in &snap.tokens {
            th = self.next_thinking_state(th, t);
        }
        self.in_thinking = th;
        if let Some(ref mut m) = self.mtp {
            if let Some(ms) = snap.mtp_snapshot() {
                m.restore(ms);
            } else {
                m.reset();
            }
        }
        if let Some(ref mut df) = self.dflash2 {
            if let Some(ds) = snap.dflash2_snapshot() {
                df.restore(ds);
            } else {
                df.reset();
            }
        }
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
        // Zero-copy CoW mount: attach shared GPU prefix pages directly into this slot's page table
        // and copy only the partial tail (< 256 tokens) into a private tail page!
        let (cow_k, cow_v) = snap.q4_cow_pages();
        let cow_idx = snap.q4_cow_idx_pages();
        let tail_len = pos % QWEN4_KV_PAGE_TOKENS;
        let max_p = self.kv_max_pages;
        let page_bytes = self.kv_page_bytes;
        let mut allocated_new = false;
        let kv_slices: Vec<(&[u8], &[u8])> = snap.kv_slices().collect();
        for fi in 0..n_full {
            while let Some(ip) = self.idx_pages[fi].pop() {
                Self::recycle_kv_page(&mut self.idx_page_pool, ip);
            }
            buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p).fill(0);
            buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p).fill(0);

            let shared_idx_n = cow_idx.get(fi).map(|v| v.len()).unwrap_or(0).min(max_p);
            for p_idx in 0..shared_idx_n {
                let ip = Arc::clone(&cow_idx[fi][p_idx]);
                buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p)[p_idx] = ip.gpuAddress();
                buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p)[p_idx] =
                    ip.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                self.idx_pages[fi].push(ip);
            }
            if (tail_len > 0 || shared_idx_n == 0) && shared_idx_n < max_p {
                if let Ok(ti) = Self::alloc_or_pop_kv_page(
                    &mut self.ctx,
                    &mut self.idx_page_pool,
                    QWEN4_IDX_PAGE_BYTES,
                    &mut allocated_new,
                ) {
                    if let Some(raw_k) = dn_rec.get(n_lin + fi) {
                        if !raw_k.is_empty() {
                            let n_cp = raw_k.len().min(QWEN4_IDX_RAW_PAGE_BYTES);
                            buf_slice_mut::<u8>(&ti, n_cp).copy_from_slice(&raw_k[..n_cp]);
                        }
                    }
                    if let Some(blk_k) = dn_rec.get(n_lin + n_full + fi) {
                        if !blk_k.is_empty() {
                            let n_cp = blk_k.len().min(QWEN4_IDX_BLK_PAGE_BYTES);
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    blk_k.as_ptr(),
                                    (ti.contents().as_ptr() as *mut u8).add(QWEN4_IDX_RAW_PAGE_BYTES),
                                    n_cp,
                                );
                            }
                        }
                    }
                    buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p)[shared_idx_n] = ti.gpuAddress();
                    buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p)[shared_idx_n] =
                        ti.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                    self.idx_pages[fi].push(ti);
                }
            }
        }
        for fi in 0..self.kv_k_pages.len() {
            while let Some(kp) = self.kv_k_pages[fi].pop() {
                Self::recycle_kv_page(&mut self.kv_page_pool, kp);
            }
            while let Some(vp) = self.kv_v_pages[fi].pop() {
                Self::recycle_kv_page(&mut self.kv_page_pool, vp);
            }
            buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p).fill(0);
            buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p).fill(0);

            let shared_n = cow_k.get(fi).map(|v| v.len()).unwrap_or(0)
                .min(cow_v.get(fi).map(|v| v.len()).unwrap_or(0))
                .min(max_p);
            for p_idx in 0..shared_n {
                let kp = Arc::clone(&cow_k[fi][p_idx]);
                let vp = Arc::clone(&cow_v[fi][p_idx]);
                buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p)[p_idx] = kp.gpuAddress();
                buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p)[p_idx] = vp.gpuAddress();
                self.kv_k_pages[fi].push(kp);
                self.kv_v_pages[fi].push(vp);
            }
            if (tail_len > 0 || shared_n == 0) && shared_n < max_p {
                if let (Ok(tk), Ok(tv)) = (
                    Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new),
                    Self::alloc_or_pop_kv_page(&mut self.ctx, &mut self.kv_page_pool, page_bytes, &mut allocated_new),
                ) {
                    if tail_len > 0 {
                        if let Some(&(ks, vs)) = kv_slices.get(fi) {
                            if self.cfg.kv_q4 {
                                let tail_data = tail_len * 128;
                                let tail_sc = tail_len * 32;
                                let pg_head_stride = QWEN4_KV_PAGE_TOKENS * 128;
                                let pg_sc_base = 2 * QWEN4_KV_PAGE_TOKENS * 128;
                                let pg_sc_stride = QWEN4_KV_PAGE_TOKENS * 32;
                                unsafe {
                                    let kd = tk.contents().as_ptr() as *mut u8;
                                    let vd = tv.contents().as_ptr() as *mut u8;
                                    for h in 0..2 {
                                        std::ptr::copy_nonoverlapping(
                                            ks.as_ptr().add(h * tail_data),
                                            kd.add(h * pg_head_stride),
                                            tail_data,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            vs.as_ptr().add(h * tail_data),
                                            vd.add(h * pg_head_stride),
                                            tail_data,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            ks.as_ptr().add(2 * tail_data + h * tail_sc),
                                            kd.add(pg_sc_base + h * pg_sc_stride),
                                            tail_sc,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            vs.as_ptr().add(2 * tail_data + h * tail_sc),
                                            vd.add(pg_sc_base + h * pg_sc_stride),
                                            tail_sc,
                                        );
                                    }
                                }
                            } else if self.cfg.kv_int8 {
                                let tail_data = tail_len * 256;
                                let tail_sc = tail_len * 16;
                                let pg_head_stride = QWEN4_KV_PAGE_TOKENS * 256;
                                let pg_sc_base = 2 * QWEN4_KV_PAGE_TOKENS * 256;
                                let pg_sc_stride = QWEN4_KV_PAGE_TOKENS * 16;
                                unsafe {
                                    let kd = tk.contents().as_ptr() as *mut u8;
                                    let vd = tv.contents().as_ptr() as *mut u8;
                                    for h in 0..2 {
                                        std::ptr::copy_nonoverlapping(
                                            ks.as_ptr().add(h * tail_data),
                                            kd.add(h * pg_head_stride),
                                            tail_data,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            vs.as_ptr().add(h * tail_data),
                                            vd.add(h * pg_head_stride),
                                            tail_data,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            ks.as_ptr().add(2 * tail_data + h * tail_sc),
                                            kd.add(pg_sc_base + h * pg_sc_stride),
                                            tail_sc,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            vs.as_ptr().add(2 * tail_data + h * tail_sc),
                                            vd.add(pg_sc_base + h * pg_sc_stride),
                                            tail_sc,
                                        );
                                    }
                                }
                            } else {
                                let tail_copy = tail_len * 256 * 2;
                                let pg_head_stride = QWEN4_KV_PAGE_TOKENS * 256 * 2;
                                unsafe {
                                    let kd = tk.contents().as_ptr() as *mut u8;
                                    let vd = tv.contents().as_ptr() as *mut u8;
                                    for h in 0..2 {
                                        std::ptr::copy_nonoverlapping(
                                            ks.as_ptr().add(h * tail_copy),
                                            kd.add(h * pg_head_stride),
                                            tail_copy,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            vs.as_ptr().add(h * tail_copy),
                                            vd.add(h * pg_head_stride),
                                            tail_copy,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p)[shared_n] = tk.gpuAddress();
                    buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p)[shared_n] = tv.gpuAddress();
                    self.kv_k_pages[fi].push(tk);
                    self.kv_v_pages[fi].push(tv);
                }
            }
        }
        if allocated_new {
            self.ctx.commit_residency();
        }
    }

    /// Single-dispatch persistent Metal 4 B=1 decode step!
    pub fn step_decode(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        self.step_decode_inner(token_id, true)
    }

    /// Extract exact per-layer unnormalized stream-averaged residual vectors `[layers.len()][hidden_size]`
    /// (`0.25 * sum_s hidden_hc[s]`) right after each layer in `layers`, matching the residual space
    /// that `linear_attn.out_proj` writes into.
    pub fn extract_post_layer_hiddens(
        &mut self,
        tokens: &[u32],
        layers: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        if tokens.is_empty() {
            return Err("extract_post_layer_hiddens requires at least 1 token".into());
        }
        let mut results: Vec<Vec<f32>> = Vec::with_capacity(layers.len());
        let &last_tok = tokens
            .last()
            .ok_or_else(|| "extract_post_layer_hiddens requires at least 1 token".to_string())?;
        let n_exec = self.exec_layers.len();
        let inv_c = 1.0f32 / (self.cfg.hc_count as f32);
        for &l in layers {
            let lim = (l + 1).min(n_exec) as u32;
            self.reset_state();
            if tokens.len() > 1 {
                self.prefill_tokens(&tokens[..tokens.len() - 1], false)?;
            }
            self.layer_limit_override = Some(lim);
            let step_res = self.step_decode(last_tok);
            self.layer_limit_override = None;
            step_res?;

            let h_dim = self.cfg.hidden_size;
            let hc_dim = self.cfg.hc_dim();
            let hc = buf_slice::<f32>(&self.sc.hidden_hc, hc_dim);
            let mut v = vec![0.0f32; h_dim];
            for s in 0..self.cfg.hc_count {
                let base = s * h_dim;
                for j in 0..h_dim {
                    v[j] += hc[base + j] * inv_c;
                }
            }
            results.push(v);
        }
        Ok(results)
    }

    /// Run a prompt through the model and return the stream-averaged final residual vector `[hidden_size]`.
    pub fn extract_last_hidden(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("extract_last_hidden requires at least 1 token".into());
        }
        self.reset_state();
        if tokens.len() > 1 {
            self.prefill_tokens(&tokens[..tokens.len() - 1], false)?;
        }
        let &last_tok = tokens
            .last()
            .ok_or_else(|| "extract_last_hidden requires at least 1 token".to_string())?;
        self.step_decode(last_tok)?;
        let h_dim = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc = buf_slice::<f32>(&self.sc.hidden_hc, hc_dim);
        let mut out = vec![0.0f32; h_dim];
        let inv_c = 1.0f32 / (self.cfg.hc_count as f32);
        for s in 0..self.cfg.hc_count {
            let base = s * h_dim;
            for i in 0..h_dim {
                out[i] += hc[base + i] * inv_c;
            }
        }
        Ok(out)
    }

    pub fn step_decode_inner(&mut self, token_id: u32, push_prev_to_mtp: bool) -> Result<(u32, f32), String> {
        if self.pos as usize >= self.max_seq {
            return Err(format!("Qwen4 max_seq {} exceeded", self.max_seq));
        }
        self.ensure_kv_pages_slot0(self.pos as usize, self.pos as usize + 1)?;
        // 1. Zero-copy mmap PLE n-gram lookup (~2 us hot, measures page faults when cold!)
        let t_ple = Instant::now();
        if let Some(ref mut pr) = self.ple_reader {
            let dst = buf_slice_mut::<f32>(&self.sc.ple_emb, self.cfg.hidden_size);
            pr.lookup_and_advance(&[token_id], dst);
        }
        self.last_ple_ms = t_ple.elapsed().as_secs_f64() * 1000.0;
        let t_gpu = Instant::now();

        // Zero grid barrier & write run args
        self.in_thinking = self.next_thinking_state(self.in_thinking, token_id);
        let cd_mask = if self.cd_active_for(self.in_thinking) { 1u32 } else { 0u32 };
        unsafe {
            std::ptr::write_bytes(self.sc.grid_bar.contents().as_ptr() as *mut u8, 0, 256);
        }
        let (el_tau, el_p1_end, el_coda, el_core) = match self.loop_rt {
            Some(ref lrt) if lrt.depth >= 3 && lrt.echolock_thresh > 0.0 => {
                let cl = lrt.core_end - lrt.core_start;
                (
                    lrt.echolock_thresh,
                    (lrt.core_start + 2 * cl - 1) as u32,
                    (lrt.core_start + lrt.depth * cl) as u32,
                    cl as u32,
                )
            }
            _ => (0.0f32, 0u32, 0u32, 0u32),
        };
        let run_num_layers = self
            .layer_limit_override
            .unwrap_or(self.exec_layers.len() as u32);
        let run_stage_mask = if self.layer_limit_override.is_some() {
            0x0FFu32 // skip LM head when probing intermediate hidden_hc
        } else {
            0x1FFu32
        };
        buf_slice_mut::<Qwen4RunArgs>(&self.sc.run_args, 1)[0] = Qwen4RunArgs {
            token_id,
            pos: self.pos,
            max_seq: self.max_seq as u32,
            num_layers: run_num_layers,
            eps: self.cfg.rms_norm_eps,
            stage_mask: run_stage_mask,
            has_loop: if self.loop_rt.is_some() { 1 } else { 0 },
            vocab_size: self.cfg.vocab_size as u32,
            cd_mask,
            echolock_tau_sr: el_tau,
            echolock_pass1_end: el_p1_end,
            echolock_coda_start: el_coda,
            echolock_core_len: el_core,
            df_tap_layers: self.df_tap_layers(),
            _pad4: self.rope_pos_delta as u32,
            _pad5: 0,
        };

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("qwen4 decode encoder failed")?;

        // ONE SINGLE Metal 4 persistent dispatch: ALL 40/56/72 layers + PLE + Hyper-Connections +
        // DeltaNet + QSA FullAttn + MoE + Fused 248K LM Head + Argmax!
        // persistent_tgs must be a multiple of 4 for stream-local HC parallelism!
        let dispatch_tgs = (self.ctx.persistent_tgs & !3).max(16);
        if let Some(ref lrt) = self.loop_rt {
            enc.setComputePipelineState(&self.p_persistent_loop);
            self.ctx.bind_buf(&lrt.state_b1_desc, 0, 4);
        } else {
            enc.setComputePipelineState(&self.p_persistent);
            self.ctx.bind_buf(&self.dummy_loop_desc, 0, 4);
        }
        self.ctx.bind_buf(&self.sc.layer_descs, 0, 0);
        self.ctx.bind_buf(&self.sc.scratch_desc, 0, 1);
        self.ctx.bind_buf(&self.sc.grid_bar, 0, 2);
        self.ctx.bind_buf(&self.sc.run_args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(dispatch_tgs, 1, 1),
            mtl_size(256, 1, 1),
        );

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        self.last_gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let pos_before = self.pos;
        self.pos += 1;
        if pos_before >= 3072 && self.num_exec_full > 0 {
            self.last_qsa_decode_pos = self.pos;
        }
        if let Some(ref mut df) = self.dflash2 {
            df.commit(&mut self.ctx, &self.sc.df_taps, 1, pos_before)?;
        }
        if let Some(ref mut m) = self.mtp {
            if push_prev_to_mtp && m.has_last_h {
                m.pending_sync.push((token_id, m.last_h_cpu.clone()));
            }
            m.set_last_h_from_buf(&self.sc.hidden_hc, 0);
        }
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
        self.ensure_kv_pages_slot0(self.pos as usize, self.pos as usize + tokens.len())?;
        if tokens.len() == 1 && compute_logits {
            return self.step_decode(tokens[0]);
        }

        let mut last_res = (0u32, 0.0f32);
        let chunk_sz = self.prefill_chunk.clamp(128, QWEN4_PREFILL_CHUNK);
        let chunks: Vec<&[u32]> = tokens.chunks(chunk_sz).collect();
        let total_chunks = chunks.len();
        let mut ple_preloaded = false;
        for (ci, &chunk) in chunks.iter().enumerate() {
            let is_last = ci + 1 == total_chunks;
            let next_chunk = chunks.get(ci + 1).copied();
            last_res = self.prefill_chunk_with_vision_pipelined(
                chunk,
                None,
                None,
                compute_logits && is_last,
                ple_preloaded,
                next_chunk,
            )?;
            ple_preloaded = next_chunk.is_some() && self.ple_reader.is_some();
        }
        Ok(last_res)
    }

    /// Multimodal batched prefill with visual embeddings (for `<|image_pad|>` token positions)
    /// and 3D interleaved M-RoPE coordinates `mrope_pos[seq_len][3]` (`[t, h, w]`) + `rope_delta`.
    pub fn prefill_tokens_multimodal(
        &mut self,
        tokens: &[u32],
        vis_embeds_by_pos: &[(usize, &[f32])],
        mrope_pos: &[[u32; 3]],
        rope_delta: i32,
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens_multimodal called with empty slice".to_string());
        }
        if mrope_pos.len() != tokens.len() {
            return Err(format!(
                "mrope_pos len {} != tokens len {}",
                mrope_pos.len(),
                tokens.len()
            ));
        }
        if self.pos as usize + tokens.len() > self.max_seq {
            return Err(format!(
                "Qwen4 multimodal prefill {} + {} exceeds max_seq {}",
                self.pos,
                tokens.len(),
                self.max_seq
            ));
        }
        self.ensure_kv_pages_slot0(self.pos as usize, self.pos as usize + tokens.len())?;
        self.rope_pos_delta = rope_delta;

        let mut last_res = (0u32, 0.0f32);
        let chunk_sz = self.prefill_chunk.clamp(128, QWEN4_PREFILL_CHUNK);
        let chunks: Vec<&[u32]> = tokens.chunks(chunk_sz).collect();
        let total_chunks = chunks.len();
        let mut vis_cursor = 0usize;
        let mut ple_preloaded = false;
        for (ci, &chunk) in chunks.iter().enumerate() {
            let c_start = ci * chunk_sz;
            let c_end = c_start + chunk.len();
            let mut chunk_vis: Vec<(u32, &[f32])> = Vec::new();
            while vis_cursor < vis_embeds_by_pos.len() && vis_embeds_by_pos[vis_cursor].0 < c_end {
                let (gpos, emb) = vis_embeds_by_pos[vis_cursor];
                if gpos >= c_start {
                    chunk_vis.push(((gpos - c_start) as u32, emb));
                }
                vis_cursor += 1;
            }
            let is_last = ci + 1 == total_chunks;
            let next_chunk = chunks.get(ci + 1).copied();
            last_res = self.prefill_chunk_with_vision_pipelined(
                chunk,
                if chunk_vis.is_empty() { None } else { Some(&chunk_vis) },
                Some(&mrope_pos[c_start..c_end]),
                compute_logits && is_last,
                ple_preloaded,
                next_chunk,
            )?;
            ple_preloaded = next_chunk.is_some() && self.ple_reader.is_some();
        }
        Ok(last_res)
    }

    #[allow(dead_code)]
    fn prefill_chunk_with_vision(
        &mut self,
        chunk: &[u32],
        chunk_vis: Option<&[(u32, &[f32])]>,
        chunk_mrope: Option<&[[u32; 3]]>,
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        self.prefill_chunk_with_vision_pipelined(chunk, chunk_vis, chunk_mrope, compute_logits, false, None)
    }

    fn prefill_chunk_with_vision_pipelined(
        &mut self,
        chunk: &[u32],
        chunk_vis: Option<&[(u32, &[f32])]>,
        chunk_mrope: Option<&[[u32; 3]]>,
        compute_logits: bool,
        ple_preloaded: bool,
        next_chunk: Option<&[u32]>,
    ) -> Result<(u32, f32), String> {
        let b = chunk.len();
        let pos0 = self.pos;
        let h_dim = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_lr = self.cfg.hc_lowrank;
        let hc_down_out = self.cfg.hc_down_out_rows();
        let fa_nh = self.cfg.num_attention_heads;
        let fa_q_dim = self.cfg.fa_q_dim();
        let fa_qraw_dim = self.cfg.fa_qraw_dim();
        let fa_x_tgs = 2 * ((fa_nh / 2) + 7) / 8;
        let dn_nv = self.cfg.linear_num_value_heads;
        let dn_v_dim = self.cfg.dn_v_dim();
        let dn_qkv_dim = self.cfg.dn_qkv_dim();
        let num_exp = self.cfg.num_experts;
        let top_k = self.cfg.top_k;
        let num_slots = self.cfg.num_slots();
        let moe_i = self.cfg.moe_intermediate_size;
        let h_v4_tgs = (h_dim / 4 + 255) / 256;
        buf_slice_mut::<u32>(&self.pf.tokens, b).copy_from_slice(chunk);

        // Track thinking state across prefill chunk for thinking-only LoopCD-Hidden gating
        let mut any_think = false;
        let mut think_vec = [0u32; QWEN4_PREFILL_CHUNK];
        let mut th = self.in_thinking;
        for (i, &tok) in chunk.iter().enumerate() {
            th = self.next_thinking_state(th, tok);
            let act = self.cd_active_for(th);
            think_vec[i] = if act { 1 } else { 0 };
            any_think |= act;
        }
        self.in_thinking = th;
        if let Some(ref lrt) = self.loop_rt {
            buf_slice_mut::<u32>(&lrt.pf_think_mask, b).copy_from_slice(&think_vec[..b]);
        }

        if !ple_preloaded {
            if let Some(ref mut pr) = self.ple_reader {
                let dst = buf_slice_mut::<f32>(&self.pf.ple_emb, b * h_dim);
                pr.lookup_and_advance(chunk, dst);
            }
        }

        let has_mrope = if let Some(mp) = chunk_mrope {
            let dst = buf_slice_mut::<u32>(&self.pf.mrope_pos, b * 3);
            for (i, &[pt, ph, pw]) in mp.iter().enumerate() {
                dst[i * 3] = pt;
                dst[i * 3 + 1] = ph;
                dst[i * 3 + 2] = pw;
            }
            true
        } else {
            false
        };
        let n_vis_chunk = if let Some(vis_list) = chunk_vis {
            let nv = vis_list.len().min(QWEN4_PREFILL_CHUNK);
            let dst_e = buf_slice_mut::<f32>(&self.pf.vis_embeds, nv * h_dim);
            let dst_p = buf_slice_mut::<u32>(&self.pf.vis_pos, nv);
            for (i, &(local_b, emb)) in vis_list.iter().take(nv).enumerate() {
                dst_p[i] = local_b;
                dst_e[i * h_dim..(i + 1) * h_dim].copy_from_slice(&emb[..h_dim]);
            }
            buf_slice_mut::<u32>(&self.pf.vis_count, 1)[0] = nv as u32;
            nv
        } else {
            0
        };

        // Lazily provision bounded QSA block-score buffer only for long-context chunks (pos0 >= 3072)
        let use_qsa_prefill = pos0 >= 3072;
        let qsa_num_groups = (b + 3) / 4;
        let qsa_score_stride = ((((pos0 as usize) + b) / 4) + 63) & !63;
        let qsa_sub_groups = if use_qsa_prefill {
            (QWEN4_QSA_SCORE_CAP_ELEMS / qsa_score_stride.max(1)).clamp(1, qsa_num_groups)
        } else {
            0
        };
        if use_qsa_prefill {
            let need_elems = qsa_sub_groups * qsa_score_stride;
            if self.pf.qsa_scores_cap_elems < need_elems {
                let alloc_elems = need_elems.next_power_of_two().min(QWEN4_QSA_SCORE_CAP_ELEMS).max(need_elems);
                self.pf.qsa_scores = Some(self.ctx.alloc_shared(alloc_elems * 4)?);
                self.pf.qsa_scores_cap_elems = alloc_elems;
                self.ctx.commit_residency();
            }
        }

        let ui_friendly = self.ui_friendly;
        let layers_per_cb = if ui_friendly {
            self.prefill_layers_per_cb.max(1)
        } else {
            self.exec_layers.len().max(1)
        };
        let ctx = &mut self.ctx;
        let mut cb = ctx.new_command_buffer4()?;
        let mut enc = cb.computeCommandEncoder().ok_or("qwen4 prefill encoder failed")?;
        let args_ptr = self.pf.args_ring.contents().as_ptr() as *mut u8;
        let arg_slot = std::cell::Cell::new(0usize);

        let push_args = |m: u32, k: u32, p0: u32| -> u64 {
            let slot = arg_slot.get();
            let off = (slot * 64) as u64;
            unsafe {
                *(args_ptr.add(slot * 64) as *mut BatchArgs) = BatchArgs {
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
            arg_slot.set(slot + 1);
            off
        };
        let push_loop_args = |la: Q4LoopBatchArgs| -> u64 {
            let slot = arg_slot.get();
            let off = (slot * 64) as u64;
            unsafe {
                *(args_ptr.add(slot * 64) as *mut Q4LoopBatchArgs) = la;
            }
            arg_slot.set(slot + 1);
            off
        };

        let mma_tgs_y = (b + 63) / 64;

        // 0. Embed B tokens -> pf.hidden_hc[B, hc_dim] (+ optional Qwen4 Vision embedding injection!)
        {
            let a_off = push_args(h_dim as u32, 0, pos0);
            enc.setComputePipelineState(&self.p_embed_batch);
            ctx.bind_addr(self.weights.embed_tokens.packed, 0);
            ctx.bind_buf(&self.pf.tokens, 0, 1);
            ctx.bind_buf(&self.pf.hidden_hc, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a_off, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            if n_vis_chunk > 0 {
                enc.setComputePipelineState(&self.p_inject_vision_embeds);
                ctx.bind_buf(&self.pf.vis_embeds, 0, 0);
                ctx.bind_buf(&self.pf.vis_pos, 0, 1);
                ctx.bind_buf(&self.pf.hidden_hc, 0, 2);
                ctx.bind_buf(&self.pf.vis_count, 0, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(n_vis_chunk, 1, 1),
                    mtl_size(256, 1, 1),
                );
                ctx.barrier_dispatch(&enc);
            }
        }

        let mut lin_i = 0usize;
        let mut full_i = 0usize;

        for (exec_i, &phys_i) in self.exec_layers.iter().enumerate() {
            let lw = &self.weights.layers[phys_i];

            // Optional loop adapter pre-op (WorkspaceEntry / CrossPassMixer)
            if let Some(ref lrt) = self.loop_rt {
                let st = lrt.steps_cpu[exec_i];
                if st.pre_op != 0 {
                    let is_entry = st.pre_op == 1;
                    let k_in = if is_entry { (hc_dim * 2) as u32 } else { hc_dim as u32 };
                    let a_prep = push_loop_args(Q4LoopBatchArgs {
                        b: b as u32,
                        op: st.pre_op,
                        delta_rms: st.delta_rms,
                        flags: 0,
                        m: 0,
                        k: k_in,
                        cd_omega: 0.0,
                        _pad: 0,
                    });
                    enc.setComputePipelineState(&self.p_loop_prep);
                    ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                    ctx.bind_buf(&lrt.pf_anchor, 0, 1);
                    ctx.bind_buf(&lrt.pf_m_prev, 0, 2);
                    ctx.bind_addr(if is_entry { st.norm_a } else { st.norm_s }, 3);
                    ctx.bind_addr(st.norm_s, 4);
                    ctx.bind_buf(&lrt.pf_norm_cat, 0, 5);
                    ctx.bind_buf(&lrt.pf_rms_buf, 0, 6);
                    ctx.bind_buf(&self.pf.args_ring, a_prep, 7);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    let a_mva = push_loop_args(Q4LoopBatchArgs {
                        b: b as u32,
                        op: st.pre_op,
                        delta_rms: st.delta_rms,
                        flags: (hc_dim * 2) as u32, // X stride = 2 * hc_dim in pf_norm_cat
                        m: 128,
                        k: k_in,
                        cd_omega: 0.0,
                        _pad: 0,
                    });
                    enc.setComputePipelineState(&self.p_loop_bf16_mv);
                    ctx.bind_addr(st.mat_a, 0);
                    ctx.bind_buf(&lrt.pf_norm_cat, 0, 1);
                    ctx.bind_buf(&lrt.pf_low, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a_mva, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(128 / 8, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    let a_mvb = push_loop_args(Q4LoopBatchArgs {
                        b: b as u32,
                        op: st.pre_op,
                        delta_rms: st.delta_rms,
                        flags: 128, // X stride = 128 in pf_low
                        m: hc_dim as u32,
                        k: 128,
                        cd_omega: 0.0,
                        _pad: 0,
                    });
                    enc.setComputePipelineState(&self.p_loop_bf16_mv);
                    ctx.bind_addr(st.mat_b, 0);
                    ctx.bind_buf(&lrt.pf_low, 0, 1);
                    ctx.bind_buf(&lrt.pf_delta, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a_mvb, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(hc_dim / 8, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    enc.setComputePipelineState(&self.p_loop_finish);
                    ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                    ctx.bind_buf(&lrt.pf_anchor, 0, 1);
                    ctx.bind_buf(&lrt.pf_norm_cat, 0, 2);
                    ctx.bind_buf(&lrt.pf_delta, 0, 3);
                    ctx.bind_buf(&lrt.pf_rms_buf, 0, 4);
                    ctx.bind_addr(st.gate0, 5);
                    ctx.bind_addr(st.gate1, 6);
                    ctx.bind_buf(&self.pf.args_ring, a_prep, 7);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
            }

            // Optional PLE layer
            if let Some(p) = lw.ple {
                // key_proj [hc_dim, h_dim] + val_proj [h_dim, h_dim] via 64x128 MMA GEMM
                {
                    let a1 = push_args(hc_dim as u32, h_dim as u32, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma_64x128);
                    ctx.bind_addr(p.key_proj.packed, 0);
                    ctx.bind_buf(&self.pf.ple_emb, 0, 1);
                    ctx.bind_buf(&self.pf.ple_key_raw, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a1, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(hc_dim / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let a2 = push_args(h_dim as u32, h_dim as u32, pos0);
                    ctx.bind_addr(p.val_proj.packed, 0);
                    ctx.bind_buf(&self.pf.ple_emb, 0, 1);
                    ctx.bind_buf(&self.pf.ple_val, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a2, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_dim / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
                {
                    let a3 = push_args(hc_dim as u32, h_dim as u32, pos0);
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

            // Helper closure for Hyper-Connection on batch B -> pf.x_in[B, h_dim] + pf.hc_inject[B, 4]
            macro_rules! encode_hc_batch {
                ($hc:expr, $out_rows:expr) => {{
                    let a1 = push_args(hc_dim as u32, h_dim as u32, pos0);
                    enc.setComputePipelineState(&self.p_hc_norm_batch);
                    ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                    ctx.bind_addr($hc.hc_norm, 1);
                    ctx.bind_buf(&self.pf.hc_normed, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a1, 3);
                    ctx.bind_buf(&self.pf.hc_normed_f16, 0, 4);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    let a2 = push_args($out_rows, hc_dim as u32, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma_f16x);
                    ctx.bind_addr($hc.down.packed, 0);
                    ctx.bind_buf(&self.pf.hc_normed_f16, 0, 1);
                    ctx.bind_buf(&self.pf.hc_down, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a2, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size((($out_rows as usize) + 63) / 64, mma_tgs_y, 1),
                        mtl_size(256, 1, 1),
                    );
                    ctx.barrier_dispatch(&enc);

                    let a3 = push_args($out_rows, hc_lr as u32, pos0);
                    enc.setComputePipelineState(&self.p_hc_silu_batch);
                    ctx.bind_buf(&self.pf.hc_down, 0, 0);
                    ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
                    ctx.bind_buf(&self.pf.hc_inject, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a3, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    let a4 = push_args(hc_dim as u32, hc_lr as u32, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma_64x128_f16x);
                    ctx.bind_addr($hc.up.packed, 0);
                    ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
                    ctx.bind_buf(&self.pf.hc_w_up, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a4, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(hc_dim / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    let a5 = push_args(h_dim as u32, hc_dim as u32, pos0);
                    enc.setComputePipelineState(&self.p_hc_comb_batch);
                    ctx.bind_buf(&self.pf.hc_w_up, 0, 0);
                    ctx.bind_buf(&self.pf.hc_normed, 0, 1);
                    ctx.bind_buf(&self.pf.x_in, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, a5, 3);
                    ctx.bind_buf(&self.pf.x_in_f16, 0, 4);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_v4_tgs, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }};
            }

            // 1. Attn Hyper-Connection
            encode_hc_batch!(lw.attn_hc, hc_down_out as u32);

            // Capture DFlash2 5-layer hidden tap right after attn_hc (target_layer_id + 1)!
            if let Some(ref df) = self.dflash2 {
                let taps = df.cfg.tap_layers_u32();
                if let Some(tap_slot) = taps.iter().position(|&t| t as usize == exec_i) {
                    let atap = push_args(tap_slot as u32, h_dim as u32, pos0);
                    enc.setComputePipelineState(&self.p_copy_tap_batch);
                    ctx.bind_buf(&self.pf.x_in, 0, 0);
                    ctx.bind_buf(&self.pf.df_taps, 0, 1);
                    ctx.bind_buf(&self.pf.args_ring, atap, 2);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h_dim + 255) / 256, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
            }

            // 2. Attention block -> pf.block_out[B, h_dim]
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
                    // MMA 64x128 FP16-X QKV + MMA 64x64 FP16-X Z
                    enc.setComputePipelineState(&self.p_gemm_mma_64x128_f16x);
                    let aq = push_args(dn_qkv_dim as u32, h_dim as u32, pos0);
                    ctx.bind_addr(in_proj_qkv.packed, 0);
                    ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
                    ctx.bind_buf(&self.pf.qkv, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, aq, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((dn_qkv_dim + 127) / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    enc.setComputePipelineState(&self.p_gemm_mma_f16x);
                    let az = push_args(dn_v_dim as u32, h_dim as u32, pos0);
                    ctx.bind_addr(in_proj_z.packed, 0);
                    ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
                    ctx.bind_buf(&self.pf.z, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, az, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((dn_v_dim + 63) / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    // Hardware-MMA FP16 in_proj_a + in_proj_b
                    enc.setComputePipelineState(&self.p_fp16_gemm);
                    let ab_tgs_x = (dn_nv + 63) / 64;
                    let aa = push_args(dn_nv as u32, h_dim as u32, pos0);
                    ctx.bind_addr(in_proj_a_fp16, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.a_in, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, aa, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(ab_tgs_x, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let ab = push_args(dn_nv as u32, h_dim as u32, pos0);
                    ctx.bind_addr(in_proj_b_fp16, 0);
                    ctx.bind_buf(&self.pf.x_in, 0, 1);
                    ctx.bind_buf(&self.pf.b_in, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ab, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(ab_tgs_x, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // Race-free DeltaNet causal conv1d + conv_state update
                    let acv = push_args(dn_qkv_dim as u32, 4, pos0);
                    enc.setComputePipelineState(&self.p_dn_conv_batch);
                    ctx.bind_buf(&self.pf.qkv, 0, 0);
                    ctx.bind_addr(conv_w, 1);
                    ctx.bind_buf(&self.dn_conv_states[li], 0, 2);
                    ctx.bind_buf(&self.pf.qkv_conv, 0, 3);
                    ctx.bind_buf(&self.pf.args_ring, acv, 4);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((dn_qkv_dim + 255) / 256, 1, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // Race-free DeltaNet recurrence (dn_nv * 4 TGs, minimal Q/K reload!)
                    let adn = push_args(dn_v_dim as u32, h_dim as u32, pos0);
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
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dn_nv * 4, 1, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // Zero-barrier SIMD float4 Gated RMSNorm (8 heads/TG, writes FP16 shadow!)
                    let anorm = push_args(dn_v_dim as u32, 128, pos0);
                    enc.setComputePipelineState(&self.p_dn_norm_batch);
                    ctx.bind_buf(&self.pf.attn_out, 0, 0);
                    ctx.bind_buf(&self.pf.z, 0, 1);
                    ctx.bind_addr(norm_w, 2);
                    ctx.bind_buf(&self.pf.args_ring, anorm, 3);
                    ctx.bind_buf(&self.pf.attn_out_f16, 0, 4);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((dn_nv + 7) / 8, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // out_proj [h_dim, dn_v_dim] reading FP16 attn_out shadow
                    let ao = push_args(h_dim as u32, dn_v_dim as u32, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma_64x128_f16x);
                    ctx.bind_addr(out_proj.packed, 0);
                    ctx.bind_buf(&self.pf.attn_out_f16, 0, 1);
                    ctx.bind_buf(&self.pf.block_out, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ao, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_dim / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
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
                    let fi = full_i;
                    full_i += 1;
                    enc.setComputePipelineState(&self.p_gemm_mma_64x128_f16x);
                    let aq = push_args(fa_qraw_dim as u32, h_dim as u32, pos0);
                    ctx.bind_addr(q_proj.packed, 0);
                    ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
                    ctx.bind_buf(&self.pf.qkv, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, aq, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(fa_qraw_dim / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    enc.setComputePipelineState(&self.p_gemm_mma_f16x);
                    let ak = push_args(512, h_dim as u32, pos0);
                    ctx.bind_addr(k_proj.packed, 0);
                    ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
                    ctx.bind_buf(&self.pf.k_tmp, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ak, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let av = push_args(512, h_dim as u32, pos0);
                    ctx.bind_addr(v_proj.packed, 0);
                    ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
                    ctx.bind_buf(&self.pf.v_tmp, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, av, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

                    let ai = push_args(640, h_dim as u32, pos0);
                    ctx.bind_addr(idx_qk_proj.packed, 0);
                    ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
                    ctx.bind_buf(&self.pf.idx_qk, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ai, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(640 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);

                    // QK norm + RoPE (or 3D interleaved M-RoPE) + KV write AND QSA indexer cache update in parallel
                    let aqk = push_args(fa_q_dim as u32, 256, pos0);
                    if has_mrope {
                        unsafe {
                            (*(args_ptr.add(aqk as usize) as *mut BatchArgs))._pad = 1;
                        }
                    }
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
                    ctx.bind_buf(&self.pf.mrope_pos, 0, 9);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(fa_nh + 2, b, 1), mtl_size(256, 1, 1));

                    // Pass 1: write raw_k for each token
                    let aic = push_args(128, 640, pos0);
                    enc.setComputePipelineState(&self.p_fa_idx_raw_batch);
                    ctx.bind_buf(&self.pf.idx_qk, 0, 0);
                    ctx.bind_addr(idx_k_norm, 1);
                    ctx.bind_buf(&self.idx_raw_k_caches[fi], 0, 2);
                    ctx.bind_buf(&self.idx_blk_k_caches[fi], 0, 3);
                    ctx.bind_buf(&self.pf.args_ring, aic, 4);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(128, 1, 1));

                    if use_qsa_prefill {
                        // QSA indexer queries (RMSNorm + RoPE) once per token, concurrent with the raw_k store
                        let aiq = push_args(0, 0, pos0);
                        enc.setComputePipelineState(&self.p_fa_qsa_iq_batch);
                        ctx.bind_buf(&self.pf.idx_qk, 0, 0);
                        ctx.bind_addr(idx_q_norm, 1);
                        ctx.bind_buf(&self.pf.idx_iq, 0, 2);
                        ctx.bind_buf(&self.pf.args_ring, aiq, 3);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(128, 1, 1));
                    }
                    ctx.barrier_dispatch(&enc);

                    // Pass 2: pool + RMSNorm + RoPE + write blk_k for completed blocks
                    let first_blk = (pos0 as usize) / 4;
                    let end_blk = ((pos0 as usize) + b) / 4;
                    let num_blks = end_blk - first_blk;
                    if num_blks > 0 {
                        let aic2 = push_args(128, 640, pos0);
                        enc.setComputePipelineState(&self.p_fa_idx_blk_batch);
                        ctx.bind_buf(&self.pf.idx_qk, 0, 0);
                        ctx.bind_addr(idx_k_norm, 1);
                        ctx.bind_buf(&self.idx_raw_k_caches[fi], 0, 2);
                        ctx.bind_buf(&self.idx_blk_k_caches[fi], 0, 3);
                        ctx.bind_buf(&self.pf.args_ring, aic2, 4);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_blks, 1, 1), mtl_size(128, 1, 1));
                        ctx.barrier_dispatch(&enc);
                    }

                    if use_qsa_prefill {
                        // Sparse QSA Prefill (O(1) KV visits per token = top-512 blocks + local tail!)
                        // Block scores for each 4-token group: tiled hardware-MMA scoring, then radix top-512.
                        let qsa_scores_buf = self
                            .pf
                            .qsa_scores
                            .as_ref()
                            .expect("qsa_scores allocated for pos0 >= 3072");
                        let blk_tiles = (qsa_score_stride / 64 + QWEN4_QSA_SCORE_PAGES - 1) / QWEN4_QSA_SCORE_PAGES;
                        let mut g0 = 0usize;
                        while g0 < qsa_num_groups {
                            let cnt = (qsa_num_groups - g0).min(qsa_sub_groups);
                            let asel = push_args(qsa_score_stride as u32, g0 as u32, pos0);
                            enc.setComputePipelineState(&self.p_fa_qsa_score_batch);
                            ctx.bind_buf(&self.pf.idx_iq, 0, 0);
                            ctx.bind_buf(&self.idx_blk_k_caches[fi], 0, 1);
                            ctx.bind_buf(qsa_scores_buf, 0, 2);
                            ctx.bind_buf(&self.pf.args_ring, asel, 3);
                            enc.setArgumentTable(Some(&ctx.arg_table));
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(blk_tiles, (cnt + 7) / 8, 1),
                                mtl_size(256, 1, 1),
                            );
                            ctx.barrier_dispatch(&enc);

                            enc.setComputePipelineState(&self.p_fa_qsa_topk_batch);
                            ctx.bind_buf(qsa_scores_buf, 0, 0);
                            ctx.bind_buf(&self.pf.qsa_blocks, 0, 1);
                            ctx.bind_buf(&self.pf.args_ring, asel, 2);
                            enc.setArgumentTable(Some(&ctx.arg_table));
                            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(cnt, 1, 1), mtl_size(256, 1, 1));
                            ctx.barrier_dispatch(&enc);
                            g0 += cnt;
                        }

                        let aat = push_args(fa_q_dim as u32, 256, pos0);
                        enc.setComputePipelineState(&self.p_fa_attn_batch_qsa);
                        ctx.bind_buf(&self.pf.q_rope, 0, 0);
                        ctx.bind_buf(&self.pf.qkv, 0, 1);
                        ctx.bind_buf(&self.kv_k_caches[fi], 0, 2);
                        ctx.bind_buf(&self.kv_v_caches[fi], 0, 3);
                        ctx.bind_buf(&self.pf.attn_out, 0, 4);
                        ctx.bind_buf(&self.pf.args_ring, aat, 5);
                        ctx.bind_buf(&self.pf.qsa_blocks, 0, 6);
                        ctx.bind_buf(&self.pf.attn_out_f16, 0, 7);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(fa_x_tgs, qsa_num_groups, 1), mtl_size(256, 1, 1));
                        ctx.barrier_dispatch(&enc);
                    } else {
                        // Causal Zero-Spill Hardware-MMA FlashAttention-2 + sigmoid gate
                        let aat = push_args(fa_q_dim as u32, 256, pos0);
                        enc.setComputePipelineState(&self.p_fa_attn_batch);
                        ctx.bind_buf(&self.pf.q_rope, 0, 0);
                        ctx.bind_buf(&self.pf.qkv, 0, 1);
                        ctx.bind_buf(&self.kv_k_caches[fi], 0, 2);
                        ctx.bind_buf(&self.kv_v_caches[fi], 0, 3);
                        ctx.bind_buf(&self.pf.attn_out, 0, 4);
                        ctx.bind_buf(&self.pf.args_ring, aat, 5);
                        ctx.bind_buf(&self.pf.attn_out_f16, 0, 6);
                        enc.setArgumentTable(Some(&ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(fa_x_tgs, (b + 3) / 4, 1), mtl_size(256, 1, 1));
                        ctx.barrier_dispatch(&enc);
                    }

                    // o_proj [h_dim, fa_q_dim] reading FP16 attn_out shadow
                    let ao = push_args(h_dim as u32, fa_q_dim as u32, pos0);
                    enc.setComputePipelineState(&self.p_gemm_mma_64x128_f16x);
                    ctx.bind_addr(o_proj.packed, 0);
                    ctx.bind_buf(&self.pf.attn_out_f16, 0, 1);
                    ctx.bind_buf(&self.pf.block_out, 0, 2);
                    ctx.bind_buf(&self.pf.args_ring, ao, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_dim / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
            }

            // 3. Inject-add attn output into 4-stream hidden_hc
            {
                let ainj = push_args(h_dim as u32, 4, pos0);
                enc.setComputePipelineState(&self.p_hc_inj_batch);
                ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                ctx.bind_buf(&self.pf.block_out, 0, 1);
                ctx.bind_buf(&self.pf.hc_inject, 0, 2);
                ctx.bind_buf(&self.pf.args_ring, ainj, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_v4_tgs, b, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);
            }

            // 4. MLP Hyper-Connection
            encode_hc_batch!(lw.mlp_hc, hc_down_out as u32);

            // 5. Router [num_exp + 1, h_dim] FP16 + Top-K Softmax + MoE Gate+Up + MoE Down + Inject-Add!
            {
                let router_rows = num_exp + 1;
                let ar = push_args(router_rows as u32, h_dim as u32, pos0);
                enc.setComputePipelineState(&self.p_fp16_gemm);
                ctx.bind_addr(lw.router_fp16, 0);
                ctx.bind_buf(&self.pf.x_in, 0, 1);
                ctx.bind_buf(&self.pf.router_out, 0, 2);
                ctx.bind_buf(&self.pf.args_ring, ar, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((router_rows + 63) / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);

                let art = push_args(num_exp as u32, top_k as u32, pos0);
                enc.setComputePipelineState(&self.p_moe_route_batch);
                ctx.bind_buf(&self.pf.router_out, 0, 0);
                ctx.bind_buf(&self.pf.top_ids, 0, 1);
                ctx.bind_buf(&self.pf.top_w, 0, 2);
                ctx.bind_buf(&self.pf.args_ring, art, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);

                // Expert-Bucketed Hardware-MMA MoE Gate+Up + Down + Reduce+Inject (indirect compact tiles, 0 dead TGs!)
                let abk = push_args(num_exp as u32, top_k as u32, pos0);
                enc.setComputePipelineState(&self.p_moe_bucket_build);
                ctx.bind_buf(&self.pf.top_ids, 0, 0);
                ctx.bind_buf(&self.pf.exp_counts, 0, 1);
                ctx.bind_buf(&self.pf.exp_offsets, 0, 2);
                ctx.bind_buf(&self.pf.bucket_tok, 0, 3);
                ctx.bind_buf(&self.pf.bucket_slot, 0, 4);
                ctx.bind_buf(&self.pf.args_ring, abk, 5);
                ctx.bind_buf(&self.pf.moe_tiles, 0, 6);
                ctx.bind_buf(&self.pf.moe_ind, 0, 7);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);

                let ind_base = self.pf.moe_ind.gpuAddress();
                let agu = push_args(moe_i as u32, h_dim as u32, pos0);
                enc.setComputePipelineState(&self.p_moe_gu_mma);
                ctx.bind_addr(lw.sw_gate_up.packed, 0);
                ctx.bind_addr(lw.sh_gate_up.packed, 1);
                ctx.bind_buf(&self.pf.x_in_f16, 0, 2);
                ctx.bind_buf(&self.pf.exp_counts, 0, 3);
                ctx.bind_buf(&self.pf.exp_offsets, 0, 4);
                ctx.bind_buf(&self.pf.bucket_tok, 0, 5);
                ctx.bind_buf(&self.pf.bucket_slot, 0, 6);
                ctx.bind_buf(&self.pf.inter, 0, 7);
                ctx.bind_buf(&self.pf.args_ring, agu, 8);
                ctx.bind_buf(&self.pf.moe_tiles, 0, 9);
                enc.setArgumentTable(Some(&ctx.arg_table));
                unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                        ind_base,
                        mtl_size(128, 1, 1),
                    );
                }
                ctx.barrier_dispatch(&enc);

                let adn = push_args(h_dim as u32, moe_i as u32, pos0);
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
                ctx.bind_buf(&self.pf.moe_tiles, 0, 9);
                enc.setArgumentTable(Some(&ctx.arg_table));
                unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                        ind_base + 16,
                        mtl_size(128, 1, 1),
                    );
                }
                ctx.barrier_dispatch(&enc);

                let ared = push_args(h_dim as u32, num_slots as u32, pos0);
                enc.setComputePipelineState(&self.p_moe_reduce_inj);
                ctx.bind_buf(&self.pf.down_tmp, 0, 0);
                ctx.bind_buf(&self.pf.top_w, 0, 1);
                ctx.bind_buf(&self.pf.hc_inject, 0, 2);
                ctx.bind_buf(&self.pf.hidden_hc, 0, 3);
                ctx.bind_buf(&self.pf.args_ring, ared, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_v4_tgs, b, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);
            }

            // Optional post-layer loop state save (anchor / m_prev / m0) + LoopCD-Hidden
            if let Some(ref lrt) = self.loop_rt {
                let st = lrt.steps_cpu[exec_i];
                if (st.post_flags & 7) != 0 {
                    let a_cp = push_loop_args(Q4LoopBatchArgs {
                        b: b as u32,
                        op: 0,
                        delta_rms: 0,
                        flags: st.post_flags & 7,
                        m: 0,
                        k: 0,
                        cd_omega: 0.0,
                        _pad: 0,
                    });
                    enc.setComputePipelineState(&self.p_loop_copy);
                    ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                    ctx.bind_buf(&lrt.pf_anchor, 0, 1);
                    ctx.bind_buf(&lrt.pf_m_prev, 0, 2);
                    ctx.bind_buf(&lrt.pf_m0, 0, 3);
                    ctx.bind_buf(&self.pf.args_ring, a_cp, 4);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size((b * (hc_dim / 4) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    ctx.barrier_dispatch(&enc);
                }
                if (st.post_flags & 8) != 0 && st.cd_omega != 0.0 && any_think {
                    let a_cd = push_loop_args(Q4LoopBatchArgs {
                        b: b as u32,
                        op: 0,
                        delta_rms: 0,
                        flags: 0,
                        m: 0,
                        k: 0,
                        cd_omega: st.cd_omega,
                        _pad: 0,
                    });
                    enc.setComputePipelineState(&self.p_loop_cd);
                    ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
                    ctx.bind_buf(&lrt.pf_m0, 0, 1);
                    ctx.bind_buf(&self.pf.args_ring, a_cd, 2);
                    ctx.bind_buf(&lrt.pf_think_mask, 0, 3);
                    enc.setArgumentTable(Some(&ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
                    ctx.barrier_dispatch(&enc);
                }
            }

            // Split long prefill command buffers across layer slices so macOS WindowServer
            // can preempt between slices without starving cursor movement or UI compositing.
            let is_last_layer = exec_i + 1 == self.exec_layers.len();
            if !is_last_layer && (exec_i + 1) % layers_per_cb == 0 {
                enc.endEncoding();
                ctx.submit_and_wait4(&cb)?;
                arg_slot.set(0);
                if ui_friendly {
                    std::thread::sleep(std::time::Duration::from_micros(1000));
                }
                cb = ctx.new_command_buffer4()?;
                enc = cb.computeCommandEncoder().ok_or("qwen4 prefill encoder failed")?;
            }
        }

        if compute_logits {
            // Final Hyper-Connection Mixer (only needed on last token, or batch B -> take row B-1!)
            let fhc = self.weights.final_hc;
            let a1 = push_args(hc_dim as u32, h_dim as u32, pos0);
            enc.setComputePipelineState(&self.p_hc_norm_batch);
            ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
            ctx.bind_addr(fhc.hc_norm, 1);
            ctx.bind_buf(&self.pf.hc_normed, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a1, 3);
            ctx.bind_buf(&self.pf.hc_normed_f16, 0, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a2 = push_args(hc_lr as u32, hc_dim as u32, pos0);
            enc.setComputePipelineState(&self.p_gemm_mma_f16x);
            ctx.bind_addr(fhc.down.packed, 0);
            ctx.bind_buf(&self.pf.hc_normed_f16, 0, 1);
            ctx.bind_buf(&self.pf.hc_down, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a2, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((hc_lr + 63) / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a3 = push_args(hc_lr as u32, hc_lr as u32, pos0);
            enc.setComputePipelineState(&self.p_hc_silu_batch);
            ctx.bind_buf(&self.pf.hc_down, 0, 0);
            ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
            ctx.bind_buf(&self.pf.hc_inject, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a3, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a4 = push_args(hc_dim as u32, hc_lr as u32, pos0);
            enc.setComputePipelineState(&self.p_gemm_mma_64x128_f16x);
            ctx.bind_addr(fhc.up.packed, 0);
            ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
            ctx.bind_buf(&self.pf.hc_w_up, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a4, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(hc_dim / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a5 = push_args(h_dim as u32, hc_dim as u32, pos0);
            enc.setComputePipelineState(&self.p_hc_comb_batch);
            ctx.bind_buf(&self.pf.hc_w_up, 0, 0);
            ctx.bind_buf(&self.pf.hc_normed, 0, 1);
            ctx.bind_buf(&self.pf.x_in, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a5, 3);
            ctx.bind_buf(&self.pf.x_in_f16, 0, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_v4_tgs, b, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            // Prescale row (b - 1) -> sc.final_scaled + sc.final_gsum
            let apr = push_args(h_dim as u32, 0, (b - 1) as u32);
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

        let mut df_committed_inline = false;
        if !ui_friendly && b <= crate::dflash2::MAX_COMMIT_CHUNK {
            if let Some(ref mut df) = self.dflash2 {
                ctx.barrier_dispatch(&enc);
                let mut df_arg_slot = 0usize;
                df.encode_commit_offset(ctx, &enc, &mut df_arg_slot, &self.pf.df_taps, 0, b, pos0)?;
                df_committed_inline = true;
            }
        }

        enc.endEncoding();
        if let Some(nxt) = next_chunk.filter(|nxt| !nxt.is_empty() && self.ple_reader.is_some()) {
            let ev = self.ctx.submit_async4(&cb);
            if let Some(ref mut pr) = self.ple_reader {
                let dst_next = buf_slice_mut::<f32>(&self.pf.ple_emb_next, nxt.len() * h_dim);
                pr.lookup_and_advance(nxt, dst_next);
            }
            self.ctx.wait_event4_fast(ev)?;
            std::mem::swap(&mut self.pf.ple_emb, &mut self.pf.ple_emb_next);
        } else {
            self.ctx.submit_and_wait4(&cb)?;
        }
        self.pos += b as u32;
        if use_qsa_prefill && self.num_exec_full > 0 {
            self.last_qsa_prefill_groups = qsa_num_groups.min(qsa_sub_groups);
            self.last_qsa_prefill_pos = self.pos;
        }

        if !df_committed_inline {
            if let Some(ref mut df) = self.dflash2 {
                df.commit(&mut self.ctx, &self.pf.df_taps, b, pos0)?;
            }
        }
        if self.mtp.is_some() {
            self.mtp_prefill_after_chunk(chunk)?;
        }

        if compute_logits {
            Ok((
                buf_slice::<u32>(&self.sc.out_idx, 1)[0],
                buf_slice::<f32>(&self.sc.out_val, 1)[0],
            ))
        } else {
            Ok((0, 0.0))
        }
    }

    fn mtp_prefill_after_chunk(&mut self, chunk: &[u32]) -> Result<(), String> {
        let b = chunk.len();
        if b == 0 || self.mtp.is_none() {
            return Ok(());
        }
        let Some(has_prev) = self.mtp.as_ref().map(|m| m.has_last_h) else {
            return Ok(());
        };
        let hc_dim = self.cfg.hc_dim();
        let hidden_all = buf_slice::<f32>(&self.pf.hidden_hc, b * hc_dim).to_vec();
        if has_prev {
            let mut h_pairs = Vec::with_capacity(b * hc_dim);
            if let Some(m) = self.mtp.as_ref() {
                h_pairs.extend_from_slice(&m.last_h_cpu);
            }
            h_pairs.extend_from_slice(&hidden_all[..(b - 1) * hc_dim]);
            if let Some(m) = self.mtp.as_mut() {
                m.set_last_h_from_buf(&self.pf.hidden_hc, (b - 1) * hc_dim);
            }
            self.mtp_prefill_pairs(chunk, &h_pairs)?;
        } else {
            if let Some(m) = self.mtp.as_mut() {
                m.set_last_h_from_buf(&self.pf.hidden_hc, (b - 1) * hc_dim);
            }
            if b >= 2 {
                self.mtp_prefill_pairs(&chunk[1..], &hidden_all[..(b - 1) * hc_dim])?;
            }
        }
        Ok(())
    }

    /// Batched Hardware-MMA KV + QSA prefill for Qwen4 MTP (< 2 ms for 256 tokens!).
    fn mtp_prefill_pairs(&mut self, toks: &[u32], h_hc_flat: &[f32]) -> Result<(), String> {
        let b = toks.len();
        if b == 0 {
            return Ok(());
        }
        let hc_dim = self.cfg.hc_dim();
        let mtp = match self.mtp.as_mut() {
            Some(m) => m,
            None => return Ok(()),
        };
        if mtp.pos as usize + b > mtp.max_seq {
            return Err(format!("Qwen4 MTP max_seq {} exceeded", mtp.max_seq));
        }

        buf_slice_mut::<u32>(&mtp.pf_toks, b).copy_from_slice(toks);
        buf_slice_mut::<f32>(&mtp.pf_h_in, b * hc_dim).copy_from_slice(h_hc_flat);
        buf_slice_mut::<Q4MtpBatchArgs>(&mtp.pf_batch_args, 1)[0] = Q4MtpBatchArgs {
            b: b as u32,
            eps: self.cfg.rms_norm_eps,
        };

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("q4 mtp prefill encoder failed")?;
        let args_ptr = self.pf.args_ring.contents().as_ptr() as *mut u8;
        let mut arg_slot = 0usize;
        let max_seq_u = mtp.max_seq as u32;
        let eps = self.cfg.rms_norm_eps;
        let pos0 = mtp.pos;

        let mut push_args = |nb: u32, m: u32, k: u32, p0: u32| -> u64 {
            let off = (arg_slot * 64) as u64;
            unsafe {
                *(args_ptr.add(arg_slot * 64) as *mut BatchArgs) = BatchArgs {
                    b: nb,
                    m,
                    k,
                    pos0: p0,
                    max_seq: max_seq_u,
                    eps,
                    add_residual: 0,
                    _pad: 0,
                };
            }
            arg_slot += 1;
            off
        };

        let ctx = &self.ctx;
        let mma_tgs_y = (b + 63) / 64;
        let mma_tgs_y4 = (b * 4 + 63) / 64;

        // 1. Prep e_norm[B, 2048] + h_norm[B*4, 2048] (8192-dim RMSNorm across 4 streams!)
        enc.setComputePipelineState(&mtp.p_prep_batch);
        ctx.bind_addr(self.weights.embed_tokens.packed, 0);
        ctx.bind_buf(&mtp.pf_toks, 0, 1);
        ctx.bind_buf(&mtp.pf_h_in, 0, 2);
        ctx.bind_addr(mtp.weights.pre_fc_norm_emb, 3);
        ctx.bind_addr(mtp.weights.pre_fc_norm_hid, 4);
        ctx.bind_buf(&mtp.pf_e_norm, 0, 5);
        ctx.bind_buf(&mtp.pf_h_norm, 0, 6);
        ctx.bind_buf(&mtp.pf_batch_args, 0, 7);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        // 2. fc_embedding(e_norm) -> mtp.pf_e_proj[B, 2048] & fc_hidden(h_norm) -> pf.hidden_hc[B*4, 2048]
        enc.setComputePipelineState(&self.p_gemm_mma_64x128_q4);
        let ae = push_args(b as u32, 2048, 2048, pos0);
        ctx.bind_addr(mtp.weights.fc_emb.packed, 0);
        ctx.bind_buf(&mtp.pf_e_norm, 0, 1);
        ctx.bind_buf(&mtp.pf_e_proj, 0, 2);
        ctx.bind_buf(&self.pf.args_ring, ae, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2048 / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));

        let ah = push_args((b * 4) as u32, 2048, 2048, pos0);
        ctx.bind_addr(mtp.weights.fc_hid.packed, 0);
        ctx.bind_buf(&mtp.pf_h_norm, 0, 1);
        ctx.bind_buf(&self.pf.hidden_hc, 0, 2);
        ctx.bind_buf(&self.pf.args_ring, ah, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2048 / 128, mma_tgs_y4, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        // 3. hidden_hc[b, s] += e_proj[b]
        enc.setComputePipelineState(&mtp.p_add_eproj);
        ctx.bind_buf(&mtp.pf_e_proj, 0, 0);
        ctx.bind_buf(&self.pf.hidden_hc, 0, 1);
        ctx.bind_buf(&mtp.pf_batch_args, 0, 2);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        // 4. attn_hyper_connection -> pf.x_in[B, 2048]
        {
            let a1 = push_args(b as u32, 8192, 2048, pos0);
            enc.setComputePipelineState(&self.p_hc_norm_batch);
            ctx.bind_buf(&self.pf.hidden_hc, 0, 0);
            ctx.bind_addr(mtp.weights.attn_hc_norm, 1);
            ctx.bind_buf(&self.pf.hc_normed, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a1, 3);
            ctx.bind_buf(&self.pf.hc_normed_f16, 0, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a2 = push_args(b as u32, 260, 8192, pos0);
            enc.setComputePipelineState(&self.p_gemm_mma_f16x_q4);
            ctx.bind_addr(mtp.weights.attn_hc_down.packed, 0);
            ctx.bind_buf(&self.pf.hc_normed_f16, 0, 1);
            ctx.bind_buf(&self.pf.hc_down, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a2, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((260 + 63) / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a3 = push_args(b as u32, 260, 256, pos0);
            enc.setComputePipelineState(&self.p_hc_silu_batch);
            ctx.bind_buf(&self.pf.hc_down, 0, 0);
            ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
            ctx.bind_buf(&self.pf.hc_inject, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a3, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a4 = push_args(b as u32, 8192, 256, pos0);
            enc.setComputePipelineState(&self.p_gemm_mma_64x128_f16x_q4);
            ctx.bind_addr(mtp.weights.attn_hc_up.packed, 0);
            ctx.bind_buf(&self.pf.hc_w_low, 0, 1);
            ctx.bind_buf(&self.pf.hc_w_up, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a4, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let a5 = push_args(b as u32, 2048, 8192, pos0);
            enc.setComputePipelineState(&self.p_hc_comb_batch);
            ctx.bind_buf(&self.pf.hc_w_up, 0, 0);
            ctx.bind_buf(&self.pf.hc_normed, 0, 1);
            ctx.bind_buf(&self.pf.x_in, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, a5, 3);
            ctx.bind_buf(&self.pf.x_in_f16, 0, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2, b, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);
        }

        // 5. K, V, idx_qk projections -> MTP KV & QSA cache write!
        {
            enc.setComputePipelineState(&self.p_gemm_mma_64x128_f16x_q4);
            let aq = push_args(b as u32, 8192, 2048, pos0);
            ctx.bind_addr(mtp.weights.q_proj.packed, 0);
            ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
            ctx.bind_buf(&self.pf.qkv, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, aq, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 128, mma_tgs_y, 1), mtl_size(256, 1, 1));
            enc.setComputePipelineState(&self.p_gemm_mma_f16x_q4);

            let ak = push_args(b as u32, 512, 2048, pos0);
            ctx.bind_addr(mtp.weights.k_proj.packed, 0);
            ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
            ctx.bind_buf(&self.pf.k_tmp, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, ak, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

            let av = push_args(b as u32, 512, 2048, pos0);
            ctx.bind_addr(mtp.weights.v_proj.packed, 0);
            ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
            ctx.bind_buf(&self.pf.v_tmp, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, av, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));

            let ai = push_args(b as u32, 640, 2048, pos0);
            ctx.bind_addr(mtp.weights.idx_qk_proj.packed, 0);
            ctx.bind_buf(&self.pf.x_in_f16, 0, 1);
            ctx.bind_buf(&self.pf.idx_qk, 0, 2);
            ctx.bind_buf(&self.pf.args_ring, ai, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(640 / 64, mma_tgs_y, 1), mtl_size(256, 1, 1));
            ctx.barrier_dispatch(&enc);

            let aqk = push_args(b as u32, 0, 256, pos0);
            enc.setComputePipelineState(&self.p_fa_qk_batch);
            ctx.bind_buf(&self.pf.qkv, 0, 0);
            ctx.bind_buf(&self.pf.k_tmp, 0, 1);
            ctx.bind_buf(&self.pf.v_tmp, 0, 2);
            ctx.bind_addr(mtp.weights.q_norm, 3);
            ctx.bind_addr(mtp.weights.k_norm, 4);
            ctx.bind_buf(&self.pf.q_rope, 0, 5);
            ctx.bind_buf(&mtp.k_cache, 0, 6);
            ctx.bind_buf(&mtp.v_cache, 0, 7);
            ctx.bind_buf(&self.pf.args_ring, aqk, 8);
            ctx.bind_buf(&self.pf.mrope_pos, 0, 9);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(18, b, 1), mtl_size(256, 1, 1));

            let aidx = push_args(b as u32, 128, 128, pos0);
            unsafe {
                (*(args_ptr.add(aidx as usize) as *mut BatchArgs)).add_residual = 1; // flat MTP buffer
            }
            enc.setComputePipelineState(&self.p_fa_idx_raw_batch);
            ctx.bind_buf(&self.pf.idx_qk, 0, 0);
            ctx.bind_addr(mtp.weights.idx_k_norm, 1);
            ctx.bind_buf(&mtp.idx_raw_k, 0, 2);
            ctx.bind_buf(&mtp.idx_blk_k, 0, 3);
            ctx.bind_buf(&self.pf.args_ring, aidx, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(128, 1, 1));
            ctx.barrier_dispatch(&enc);

            let first_blk = (pos0 as usize) / 4;
            let end_blk = ((pos0 as usize) + b) / 4;
            let num_blks = end_blk - first_blk;
            if num_blks > 0 {
                enc.setComputePipelineState(&self.p_fa_idx_blk_batch);
                ctx.bind_buf(&self.pf.idx_qk, 0, 0);
                ctx.bind_addr(mtp.weights.idx_k_norm, 1);
                ctx.bind_buf(&mtp.idx_raw_k, 0, 2);
                ctx.bind_buf(&mtp.idx_blk_k, 0, 3);
                ctx.bind_buf(&self.pf.args_ring, aidx, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_blks, 1, 1), mtl_size(128, 1, 1));
            }
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        if let Some(m) = self.mtp.as_mut() {
            m.pos += b as u32;
        }
        Ok(())
    }

    pub fn mtp_draft_chain(
        &mut self,
        start_tok: u32,
        draft_k: usize,
        min_cont_probs: &[f32; 5],
    ) -> Result<Vec<MtpDraftCand>, String> {
        let m = match self.mtp.as_mut() {
            Some(m) if m.has_last_h => m,
            _ => return Ok(Vec::new()),
        };
        m.sync_and_draft_chain(
            &mut self.ctx,
            self.weights.lm_head.packed,
            &self.sc.logits,
            &self.sc.part_val,
            &self.sc.part_idx,
            self.cfg.vocab_size,
            self.cfg.rms_norm_eps,
            start_tok,
            draft_k,
            min_cont_probs,
        )
    }

    /// Run single-dispatch persistent speculative verification for `B` tokens (`1..=5`) WITHOUT mutating
    /// DeltaNet or PLE states! Supports linear (`tree_mode=0`), RootSplit (`1`), and Depth1Split (`2`).
    pub fn verify_spec_batch(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, Vec<f32>), String> {
        self.verify_spec_tree(tokens, 0)
    }

    fn encode_spec_fast(
        &self,
        enc: &ComputeEncoder,
        b: usize,
        pos0: u32,
        stage_mask: u32,
    ) {
        self.ctx.bind_buf(&self.sc.layer_descs, 0, 0);
        self.ctx.bind_buf(&self.spec.scratch_desc, 0, 1);
        self.ctx.bind_buf(&self.spec.run_args, 0, 2);
        enc.setArgumentTable(Some(&self.ctx.arg_table));

        // 0. Embed B tokens into 4 HC streams
        enc.setComputePipelineState(&self.spec_fast.embed);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        let num_layers = self.exec_layers.len();
        let total_steps = num_layers * 2;
        let moe_ind_base = self.spec.moe_meta.gpuAddress();
        let h_dim = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_lr = self.cfg.hc_lowrank;
        let hc_down_out = self.cfg.hc_down_out_rows();
        let fa_nh = self.cfg.num_attention_heads;
        let fa_qraw_dim = self.cfg.fa_qraw_dim();
        let dn_nv = self.cfg.linear_num_value_heads;
        let dn_v_dim = self.cfg.dn_v_dim();
        let dn_qkv_dim = self.cfg.dn_qkv_dim();
        let router_t8 = (self.cfg.num_experts + 1 + 7) / 8;

        for step in 0..=total_steps {
            let is_final = step == total_steps;
            let layer = if is_final { 0 } else { step >> 1 };
            let is_mlp = !is_final && ((step & 1) != 0);
            let lw = &self.weights.layers[self.exec_layers[layer]];

            self.ctx.bind_buf(&self.spec.step_args, (step * 64) as u64, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));

            if !is_final && !is_mlp && lw.ple.is_some() && (stage_mask & 1) != 0 {
                enc.setComputePipelineState(&self.spec_fast.ple_proj);
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((hc_dim + h_dim) / 8, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);
                enc.setComputePipelineState(&self.spec_fast.ple_conv);
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);
            }

            if (stage_mask & 2) != 0 {
                enc.setComputePipelineState(&self.spec_fast.hc_norm);
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4 * b, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);
                enc.setComputePipelineState(&self.spec_fast.hc_down);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(if is_final { (hc_lr + 7) / 8 } else { (hc_down_out + 7) / 8 }, 4, 1),
                    mtl_size(256, 1, 1),
                );
                self.ctx.barrier_dispatch(enc);
                enc.setComputePipelineState(&self.spec_fast.hc_up);
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_dim / 8, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);
            }

            if is_final {
                break;
            }

            if !is_mlp {
                let is_linear = matches!(lw.attn, Qwen4AttnWeights::Linear { .. });
                if (stage_mask & 4) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_a);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(
                            if is_linear {
                                (dn_qkv_dim + dn_v_dim) / 8
                            } else {
                                (fa_qraw_dim + 1664) / 8
                            },
                            1,
                            1,
                        ),
                        mtl_size(256, 1, 1),
                    );
                    if is_linear {
                        enc.setComputePipelineState(&self.spec_fast.stage_a_ab);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((dn_nv / 8) * 2, 1, 1), mtl_size(256, 1, 1));
                    }
                    self.ctx.barrier_dispatch(enc);
                }
                if (stage_mask & 8) != 0 {
                    if is_linear {
                        enc.setComputePipelineState(&self.spec_fast.stage_b_dn);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dn_nv * 2, 1, 1), mtl_size(256, 1, 1));
                        self.ctx.barrier_dispatch(enc);
                    } else {
                        enc.setComputePipelineState(&self.spec_fast.stage_b_fa_prep);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((fa_nh + 2) * b + 2, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                        self.ctx.barrier_dispatch(enc);
                        if pos0 as usize + b > 2048 {
                            let max_nblk = (pos0 as usize + b + 3) / 4;
                            enc.setComputePipelineState(&self.spec_fast.stage_b_fa_qsa_score);
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size((max_nblk + 7) / 8, 1, 1),
                                mtl_size(256, 1, 1),
                            );
                            self.ctx.barrier_dispatch(enc);
                            enc.setComputePipelineState(&self.spec_fast.stage_b_fa_qsa_topk);
                            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                            self.ctx.barrier_dispatch(enc);
                        }
                        enc.setComputePipelineState(&self.spec_fast.stage_b_fa_attn);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(fa_nh * b, 1, 1), mtl_size(256, 1, 1));
                        self.ctx.barrier_dispatch(enc);
                    }
                }
                if (stage_mask & 16) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_c);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_dim / 8, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(enc);
                }
            } else {
                if (stage_mask & 32) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_d_router);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(router_t8, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(enc);
                    enc.setComputePipelineState(&self.spec_fast.stage_e_dedup);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(enc);
                }
                if (stage_mask & 64) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_f_moe_gu);
                    unsafe {
                        enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                            moe_ind_base,
                            mtl_size(256, 1, 1),
                        );
                    }
                    self.ctx.barrier_dispatch(enc);
                }
                if (stage_mask & 128) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_g_moe_dn);
                    unsafe {
                        enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                            moe_ind_base + 16,
                            mtl_size(256, 1, 1),
                        );
                    }
                    self.ctx.barrier_dispatch(enc);
                }
                if (stage_mask & 256) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_h_reduce);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h_dim * b + 255) / 256, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(enc);
                }
            }
        }

        enc.setComputePipelineState(&self.spec_fast.final_half);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
    }

    fn encode_multi_slot_fast(
        &self,
        enc: &ComputeEncoder,
        b: usize,
        max_slot_pos: u32,
        stage_mask: u32,
        spec_groups: Option<usize>,
    ) {
        self.ctx.bind_buf(&self.sc.layer_descs, 0, 0);
        self.ctx.bind_buf(&self.spec.scratch_desc, 0, 1);
        self.ctx.bind_buf(&self.spec.run_args, 0, 2);
        self.ctx.bind_buf(&self.spec.multi_slot_meta, 0, 4);
        enc.setArgumentTable(Some(&self.ctx.arg_table));

        enc.setComputePipelineState(&self.spec_fast.embed);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        let num_layers = self.exec_layers.len();
        let total_steps = num_layers * 2;
        let moe_ind_base = self.spec.moe_meta.gpuAddress();
        let h_dim = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_lr = self.cfg.hc_lowrank;
        let hc_down_out = self.cfg.hc_down_out_rows();
        let fa_nh = self.cfg.num_attention_heads;
        let fa_qraw_dim = self.cfg.fa_qraw_dim();
        let dn_nv = self.cfg.linear_num_value_heads;
        let dn_v_dim = self.cfg.dn_v_dim();
        let dn_qkv_dim = self.cfg.dn_qkv_dim();
        let router_t8 = (self.cfg.num_experts + 1 + 7) / 8;

        for step in 0..=total_steps {
            let is_final = step == total_steps;
            let layer = if is_final { 0 } else { step >> 1 };
            let is_mlp = !is_final && ((step & 1) != 0);
            let lw = &self.weights.layers[self.exec_layers[layer]];

            self.ctx.bind_buf(&self.spec.step_args, (step * 64) as u64, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));

            if !is_final && !is_mlp && lw.ple.is_some() && (stage_mask & 1) != 0 {
                enc.setComputePipelineState(&self.spec_fast.ple_proj);
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((hc_dim + h_dim) / 8, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);
                enc.setComputePipelineState(&self.spec_fast.ms_ple_conv);
                let ple_y = spec_groups.unwrap_or(b);
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, ple_y, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);
            }

            if (stage_mask & 2) != 0 {
                enc.setComputePipelineState(&self.spec_fast.hc_norm);
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4 * b, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);
                enc.setComputePipelineState(&self.spec_fast.hc_down);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(if is_final { (hc_lr + 7) / 8 } else { (hc_down_out + 7) / 8 }, 4, 1),
                    mtl_size(256, 1, 1),
                );
                self.ctx.barrier_dispatch(enc);
                enc.setComputePipelineState(&self.spec_fast.hc_up);
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_dim / 8, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);
            }

            if is_final {
                break;
            }

            if !is_mlp {
                let is_linear = matches!(lw.attn, Qwen4AttnWeights::Linear { .. });
                if (stage_mask & 4) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_a);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(
                            if is_linear {
                                (dn_qkv_dim + dn_v_dim) / 8
                            } else {
                                (fa_qraw_dim + 1664) / 8
                            },
                            1,
                            1,
                        ),
                        mtl_size(256, 1, 1),
                    );
                    if is_linear {
                        enc.setComputePipelineState(&self.spec_fast.stage_a_ab);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((dn_nv / 8) * 2, 1, 1), mtl_size(256, 1, 1));
                    }
                    self.ctx.barrier_dispatch(enc);
                }
                if (stage_mask & 8) != 0 {
                    if is_linear {
                        let dn_y = spec_groups.unwrap_or(b);
                        enc.setComputePipelineState(&self.spec_fast.ms_stage_b_dn);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dn_nv * 2, dn_y, 1), mtl_size(256, 1, 1));
                        self.ctx.barrier_dispatch(enc);
                        if spec_groups.is_none() {
                            enc.setComputePipelineState(&self.spec_fast.ms_stage_b_dn_qk);
                            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(16, b, 1), mtl_size(128, 1, 1));
                            self.ctx.barrier_dispatch(enc);
                        }
                    } else {
                        enc.setComputePipelineState(&self.spec_fast.ms_stage_b_fa_prep);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((fa_nh + 2) * b + 2, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                        self.ctx.barrier_dispatch(enc);
                        if max_slot_pos as usize + 1 > 2048 {
                            let max_nblk = (max_slot_pos as usize + 1 + 3) / 4;
                            enc.setComputePipelineState(&self.spec_fast.ms_stage_b_fa_qsa_score);
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size((max_nblk + 7) / 8, b, 1),
                                mtl_size(256, 1, 1),
                            );
                            self.ctx.barrier_dispatch(enc);
                            enc.setComputePipelineState(&self.spec_fast.ms_stage_b_fa_qsa_topk);
                            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
                            self.ctx.barrier_dispatch(enc);
                        }
                        enc.setComputePipelineState(&self.spec_fast.ms_stage_b_fa_attn);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(fa_nh * b, 1, 1), mtl_size(256, 1, 1));
                        self.ctx.barrier_dispatch(enc);
                    }
                }
                if (stage_mask & 16) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_c);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(h_dim / 8, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(enc);
                }
            } else {
                if (stage_mask & 32) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_d_router);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(router_t8, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(enc);
                    enc.setComputePipelineState(&self.spec_fast.stage_e_dedup);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(enc);
                }
                if (stage_mask & 64) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_f_moe_gu);
                    unsafe {
                        enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                            moe_ind_base,
                            mtl_size(256, 1, 1),
                        );
                    }
                    self.ctx.barrier_dispatch(enc);
                }
                if (stage_mask & 128) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_g_moe_dn);
                    unsafe {
                        enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                            moe_ind_base + 16,
                            mtl_size(256, 1, 1),
                        );
                    }
                    self.ctx.barrier_dispatch(enc);
                }
                if (stage_mask & 256) != 0 {
                    enc.setComputePipelineState(&self.spec_fast.stage_h_reduce);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h_dim * b + 255) / 256, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(enc);
                }
            }
        }

        enc.setComputePipelineState(&self.spec_fast.final_half);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
    }

    pub fn verify_spec_tree(&mut self, tokens: &[u32], tree_mode: u32) -> Result<(Vec<u32>, Vec<f32>), String> {
        let b = tokens.len();
        if b == 0 || b > QWEN4_MAX_SPEC_B {
            return Err(format!("Qwen4 verify_spec_tree invalid B={b}"));
        }
        if self.pos as usize + b > self.max_seq {
            return Err(format!("Qwen4 max_seq {} exceeded", self.max_seq));
        }
        self.ensure_kv_pages_slot0(self.pos as usize, self.pos as usize + b)?;

        // 1. Non-mutating tree-aware PLE n-gram lookup for all B tokens!
        let t_ple = Instant::now();
        if let Some(ref pr) = self.ple_reader {
            let dst = buf_slice_mut::<f32>(&self.spec.ple_emb, b * self.cfg.hidden_size);
            pr.lookup_speculative_tree(tokens, tree_mode, dst);
        }
        self.last_ple_ms = t_ple.elapsed().as_secs_f64() * 1000.0;
        let t_gpu = Instant::now();

        let mut tok_arr = [0u32; QWEN4_MAX_SPEC_B];
        let mut cd_mask = 0u32;
        let mut th_slot = [false; QWEN4_MAX_SPEC_B];
        for (i, &t) in tokens.iter().enumerate() {
            tok_arr[i] = t;
            let parent_th = if i == 0 {
                self.in_thinking
            } else if tree_mode == 1 && i == 3 {
                th_slot[0]
            } else if tree_mode == 2 && i == 3 {
                th_slot[1]
            } else {
                th_slot[i - 1]
            };
            let th = self.next_thinking_state(parent_th, t);
            th_slot[i] = th;
            if self.cd_active_for(th) {
                cd_mask |= 1u32 << i;
            }
        }
        unsafe {
            std::ptr::write_bytes(self.sc.grid_bar.contents().as_ptr() as *mut u8, 0, 256);
        }
        buf_slice_mut::<Qwen4SpecRunArgs>(&self.spec.run_args, 1)[0] = Qwen4SpecRunArgs {
            tokens: tok_arr,
            b: b as u32,
            pos0: self.pos,
            max_seq: self.max_seq as u32,
            num_layers: self.exec_layers.len() as u32,
            eps: self.cfg.rms_norm_eps,
            max_blocks: self.spec.max_blocks as u32,
            stage_mask: 0x1FF,
            cd_mask,
            tree_mode,
            df_tap_layers: self.df_tap_layers(),
            multi_groups_packed: 0,
            num_multi_groups: 0,
            rope_delta: self.rope_pos_delta,
        };
        buf_slice_mut::<Q4SpecLmArgs>(&self.spec.lm_args, 1)[0] = Q4SpecLmArgs {
            vocab_size: self.cfg.vocab_size as u32,
            b: b as u32,
        };

        let dispatch_tgs = (self.ctx.persistent_tgs & !3).max(16);
        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("qwen4 spec encoder failed")?;

        // Dispatch 1: ALL 40 layers (zero-spill standalone fast path when non-looped, persistent when looped!)
        if let Some(ref lrt) = self.loop_rt {
            enc.setComputePipelineState(&self.p_spec_verify_loop);
            self.ctx.bind_buf(&lrt.state_spec_desc, 0, 5);
            self.ctx.bind_buf(&self.sc.layer_descs, 0, 0);
            self.ctx.bind_buf(&self.spec.scratch_desc, 0, 1);
            self.ctx.bind_buf(&self.sc.grid_bar, 0, 2);
            self.ctx.bind_buf(&self.spec.run_args, 0, 3);
            self.ctx.bind_buf(&self.spec.multi_slot_meta, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dispatch_tgs, 1, 1), mtl_size(256, 1, 1));
        } else {
            self.encode_spec_fast(&enc, b, self.pos, 0x1FF);
        }
        self.ctx.barrier_dispatch(&enc);

        // Dispatch 2: Fused TG-SRAM Multi-Token LM Head + Partial Argmax (256 TGs, reads 248K ONCE!)
        enc.setComputePipelineState(&self.p_spec_lm_head);
        self.ctx.bind_addr(self.weights.lm_head.packed, 0);
        self.ctx.bind_buf(&self.spec.final_half, 0, 1);
        self.ctx.bind_buf(&self.spec.final_gsum, 0, 2);
        self.ctx.bind_buf(&self.spec.logits, 0, 3);
        self.ctx.bind_buf(&self.spec.part_val, 0, 4);
        self.ctx.bind_buf(&self.spec.part_idx, 0, 5);
        self.ctx.bind_buf(&self.spec.lm_args, 0, 6);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // Dispatch 3: Final argmax per slot (256 threads)
        enc.setComputePipelineState(&self.p_spec_argmax_final);
        self.ctx.bind_buf(&self.spec.part_val, 0, 0);
        self.ctx.bind_buf(&self.spec.part_idx, 0, 1);
        self.ctx.bind_buf(&self.spec.out_id, 0, 2);
        self.ctx.bind_buf(&self.spec.out_val, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, b, 1), mtl_size(256, 1, 1));

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        self.last_gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let ids = buf_slice::<u32>(&self.spec.out_id, b).to_vec();
        let vals = buf_slice::<f32>(&self.spec.out_val, b).to_vec();
        Ok((ids, vals))
    }

    /// Access target logits slice `[0..vocab_size]` for verified batch slot `slot` (`0..B`).
    pub fn spec_logits_row(&self, slot: usize) -> &[f32] {
        let v = self.cfg.vocab_size;
        let all = buf_slice::<f32>(&self.spec.logits, (slot + 1) * v);
        &all[slot * v..(slot + 1) * v]
    }

    pub fn batch_logits_slice(&self, b_idx: usize) -> &[f32] {
        self.spec_logits_row(b_idx)
    }

    /// Lazily allocate independent DeltaNet, KV, QSA, and PLE caches for `slot` (`0..QWEN4_MAX_BATCH_SLOTS`).
    pub fn ensure_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot == 0 {
            return Ok(());
        }
        if slot >= QWEN4_MAX_BATCH_SLOTS {
            return Err(format!(
                "Qwen4 slot {slot} exceeds QWEN4_MAX_BATCH_SLOTS={QWEN4_MAX_BATCH_SLOTS}"
            ));
        }
        let idx = slot - 1;
        if self.extra_slots[idx].is_some() {
            return Ok(());
        }
        let n_lin = self.num_exec_linear;
        let n_full = self.num_exec_full;
        let mut dn_conv_states = Vec::with_capacity(n_lin);
        let mut dn_rec_states = Vec::with_capacity(n_lin);
        let mut kv_k_caches = Vec::with_capacity(n_full);
        let mut kv_v_caches = Vec::with_capacity(n_full);
        let mut idx_raw_k_caches = Vec::with_capacity(n_full);
        let mut idx_blk_k_caches = Vec::with_capacity(n_full);
        let dn_qkv_dim = self.cfg.dn_qkv_dim();
        let dn_nv = self.cfg.linear_num_value_heads;
        let hc_dim = self.cfg.hc_dim();
        for _ in 0..n_lin {
            dn_conv_states.push(self.ctx.alloc_shared(dn_qkv_dim * 4 * 4)?);
            dn_rec_states.push(self.ctx.alloc_shared(dn_nv * 128 * 128 * 4)?);
        }
        let tbl_bytes = (self.kv_max_pages * 8).max(64);
        let mut kv_k_pages: Vec<Vec<SharedKvPage>> = Vec::with_capacity(n_full);
        let mut kv_v_pages: Vec<Vec<SharedKvPage>> = Vec::with_capacity(n_full);
        let mut idx_pages: Vec<Vec<SharedKvPage>> = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            let kt = self.ctx.alloc_shared(tbl_bytes)?;
            let vt = self.ctx.alloc_shared(tbl_bytes)?;
            kv_k_caches.push(kt);
            kv_v_caches.push(vt);
            kv_k_pages.push(Vec::new());
            kv_v_pages.push(Vec::new());
            idx_raw_k_caches.push(self.ctx.alloc_shared(tbl_bytes)?);
            idx_blk_k_caches.push(self.ctx.alloc_shared(tbl_bytes)?);
            idx_pages.push(Vec::new());
        }
        let ple_conv_state = self.ctx.alloc_shared(hc_dim * 9 * 4)?;
        self.ctx.commit_residency();

        let zero_buf = |b: &Retained<ProtocolObject<dyn MTLBuffer>>| unsafe {
            std::ptr::write_bytes(b.contents().as_ptr() as *mut u8, 0, b.length());
        };
        for b in &dn_conv_states { zero_buf(b); }
        for b in &dn_rec_states { zero_buf(b); }
        for b in &kv_k_caches { zero_buf(b); }
        for b in &kv_v_caches { zero_buf(b); }
        for b in &idx_raw_k_caches { zero_buf(b); }
        for b in &idx_blk_k_caches { zero_buf(b); }
        zero_buf(&ple_conv_state);

        let ple_history = vec![self.cfg.ple_eos_token_id; self.cfg.ngram_size.saturating_sub(1)];
        self.extra_slots[idx] = Some(Qwen4ExtraSlot {
            dn_conv_states,
            dn_rec_states,
            kv_k_caches,
            kv_v_caches,
            kv_k_pages,
            kv_v_pages,
            idx_raw_k_caches,
            idx_blk_k_caches,
            idx_pages,
            ple_conv_state,
            ple_history,
            pos: 0,
            in_thinking: false,
        });
        Ok(())
    }

    pub fn slot_pos(&self, slot: usize) -> u32 {
        if slot == 0 {
            self.pos
        } else {
            self.extra_slots
                .get(slot - 1)
                .and_then(|s| s.as_ref())
                .map_or(0, |s| s.pos)
        }
    }

    fn swap_extra_slot(&mut self, slot: usize) {
        debug_assert!(slot > 0 && slot < QWEN4_MAX_BATCH_SLOTS);
        let extra = self.extra_slots[slot - 1]
            .as_mut()
            .expect("swap_extra_slot called before ensure_slot");
        std::mem::swap(&mut self.dn_conv_states, &mut extra.dn_conv_states);
        std::mem::swap(&mut self.dn_rec_states, &mut extra.dn_rec_states);
        std::mem::swap(&mut self.kv_k_caches, &mut extra.kv_k_caches);
        std::mem::swap(&mut self.kv_v_caches, &mut extra.kv_v_caches);
        std::mem::swap(&mut self.kv_k_pages, &mut extra.kv_k_pages);
        std::mem::swap(&mut self.kv_v_pages, &mut extra.kv_v_pages);
        std::mem::swap(&mut self.idx_raw_k_caches, &mut extra.idx_raw_k_caches);
        std::mem::swap(&mut self.idx_blk_k_caches, &mut extra.idx_blk_k_caches);
        std::mem::swap(&mut self.idx_pages, &mut extra.idx_pages);
        std::mem::swap(&mut self.ple_conv_state, &mut extra.ple_conv_state);
        if let Some(ref mut pr) = self.ple_reader {
            std::mem::swap(&mut pr.history, &mut extra.ple_history);
        }
        std::mem::swap(&mut self.pos, &mut extra.pos);
        std::mem::swap(&mut self.in_thinking, &mut extra.in_thinking);
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.ensure_slot(slot)?;
        if slot == 0 {
            self.reset_state();
            return Ok(());
        }
        let saved_mtp = self.mtp.take();
        if let Some(ref mut df) = self.dflash2 {
            df.ensure_slot(&mut self.ctx, slot)?;
            df.swap_slot(slot);
        }
        self.swap_extra_slot(slot);
        self.reset_state();
        self.swap_extra_slot(slot);
        if let Some(ref mut df) = self.dflash2 {
            df.swap_slot(slot);
        }
        self.mtp = saved_mtp;
        Ok(())
    }

    fn copy_between_slot0_and_extra(&mut self, extra_slot: usize, slot0_is_src: bool) -> Result<(), String> {
        let extra = self.extra_slots[extra_slot - 1]
            .as_mut()
            .ok_or_else(|| format!("Slot {extra_slot} not initialized"))?;

        let src_pos = if slot0_is_src { self.pos as usize } else { extra.pos as usize };
        let full_pages = src_pos / QWEN4_KV_PAGE_TOKENS;
        let tail_len = src_pos % QWEN4_KV_PAGE_TOKENS;
        let max_p = self.kv_max_pages;
        let page_bytes = self.kv_page_bytes;
        let mut allocated_new = false;

        // Share immutable complete 256-token KV/indexer pages via CoW Arc::clone, and allocate
        // one private destination tail page per layer when needed.
        if slot0_is_src {
            extra.pos = self.pos;
            extra.in_thinking = self.in_thinking;
            if let Some(ref pr) = self.ple_reader {
                extra.ple_history = pr.history.clone();
            }
            for fi in 0..self.idx_pages.len() {
                while let Some(ip) = extra.idx_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.idx_page_pool, ip);
                }
                buf_slice_mut::<u64>(&extra.idx_raw_k_caches[fi], max_p).fill(0);
                buf_slice_mut::<u64>(&extra.idx_blk_k_caches[fi], max_p).fill(0);
                let n_full = full_pages.min(self.idx_pages[fi].len()).min(max_p);
                for p_idx in 0..n_full {
                    let ip = Arc::clone(&self.idx_pages[fi][p_idx]);
                    buf_slice_mut::<u64>(&extra.idx_raw_k_caches[fi], max_p)[p_idx] = ip.gpuAddress();
                    buf_slice_mut::<u64>(&extra.idx_blk_k_caches[fi], max_p)[p_idx] =
                        ip.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                    extra.idx_pages[fi].push(ip);
                }
                if (tail_len > 0 || n_full == 0) && n_full < max_p {
                    let ti = Self::alloc_or_pop_kv_page(
                        &mut self.ctx,
                        &mut self.idx_page_pool,
                        QWEN4_IDX_PAGE_BYTES,
                        &mut allocated_new,
                    )?;
                    buf_slice_mut::<u64>(&extra.idx_raw_k_caches[fi], max_p)[n_full] = ti.gpuAddress();
                    buf_slice_mut::<u64>(&extra.idx_blk_k_caches[fi], max_p)[n_full] =
                        ti.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                    extra.idx_pages[fi].push(ti);
                }
            }
            for fi in 0..self.kv_k_pages.len() {
                while let Some(kp) = extra.kv_k_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.kv_page_pool, kp);
                }
                while let Some(vp) = extra.kv_v_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.kv_page_pool, vp);
                }
                buf_slice_mut::<u64>(&extra.kv_k_caches[fi], max_p).fill(0);
                buf_slice_mut::<u64>(&extra.kv_v_caches[fi], max_p).fill(0);
                let n_full = full_pages
                    .min(self.kv_k_pages[fi].len())
                    .min(self.kv_v_pages[fi].len())
                    .min(max_p);
                for p_idx in 0..n_full {
                    let kp = Arc::clone(&self.kv_k_pages[fi][p_idx]);
                    let vp = Arc::clone(&self.kv_v_pages[fi][p_idx]);
                    buf_slice_mut::<u64>(&extra.kv_k_caches[fi], max_p)[p_idx] = kp.gpuAddress();
                    buf_slice_mut::<u64>(&extra.kv_v_caches[fi], max_p)[p_idx] = vp.gpuAddress();
                    extra.kv_k_pages[fi].push(kp);
                    extra.kv_v_pages[fi].push(vp);
                }
                if (tail_len > 0 || n_full == 0) && n_full < max_p {
                    let tk = Self::alloc_or_pop_kv_page(
                        &mut self.ctx,
                        &mut self.kv_page_pool,
                        page_bytes,
                        &mut allocated_new,
                    )?;
                    let tv = Self::alloc_or_pop_kv_page(
                        &mut self.ctx,
                        &mut self.kv_page_pool,
                        page_bytes,
                        &mut allocated_new,
                    )?;
                    buf_slice_mut::<u64>(&extra.kv_k_caches[fi], max_p)[n_full] = tk.gpuAddress();
                    buf_slice_mut::<u64>(&extra.kv_v_caches[fi], max_p)[n_full] = tv.gpuAddress();
                    extra.kv_k_pages[fi].push(tk);
                    extra.kv_v_pages[fi].push(tv);
                }
            }
        } else {
            self.pos = extra.pos;
            self.in_thinking = extra.in_thinking;
            if let Some(ref mut pr) = self.ple_reader {
                pr.history = extra.ple_history.clone();
            }
            for fi in 0..self.idx_pages.len() {
                while let Some(ip) = self.idx_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.idx_page_pool, ip);
                }
                buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p).fill(0);
                buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p).fill(0);
                let n_full = full_pages.min(extra.idx_pages[fi].len()).min(max_p);
                for p_idx in 0..n_full {
                    let ip = Arc::clone(&extra.idx_pages[fi][p_idx]);
                    buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p)[p_idx] = ip.gpuAddress();
                    buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p)[p_idx] =
                        ip.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                    self.idx_pages[fi].push(ip);
                }
                if (tail_len > 0 || n_full == 0) && n_full < max_p {
                    let ti = Self::alloc_or_pop_kv_page(
                        &mut self.ctx,
                        &mut self.idx_page_pool,
                        QWEN4_IDX_PAGE_BYTES,
                        &mut allocated_new,
                    )?;
                    buf_slice_mut::<u64>(&self.idx_raw_k_caches[fi], max_p)[n_full] = ti.gpuAddress();
                    buf_slice_mut::<u64>(&self.idx_blk_k_caches[fi], max_p)[n_full] =
                        ti.gpuAddress() + QWEN4_IDX_RAW_PAGE_BYTES as u64;
                    self.idx_pages[fi].push(ti);
                }
            }
            for fi in 0..self.kv_k_pages.len() {
                while let Some(kp) = self.kv_k_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.kv_page_pool, kp);
                }
                while let Some(vp) = self.kv_v_pages[fi].pop() {
                    Self::recycle_kv_page(&mut self.kv_page_pool, vp);
                }
                buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p).fill(0);
                buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p).fill(0);
                let n_full = full_pages
                    .min(extra.kv_k_pages[fi].len())
                    .min(extra.kv_v_pages[fi].len())
                    .min(max_p);
                for p_idx in 0..n_full {
                    let kp = Arc::clone(&extra.kv_k_pages[fi][p_idx]);
                    let vp = Arc::clone(&extra.kv_v_pages[fi][p_idx]);
                    buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p)[p_idx] = kp.gpuAddress();
                    buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p)[p_idx] = vp.gpuAddress();
                    self.kv_k_pages[fi].push(kp);
                    self.kv_v_pages[fi].push(vp);
                }
                if (tail_len > 0 || n_full == 0) && n_full < max_p {
                    let tk = Self::alloc_or_pop_kv_page(
                        &mut self.ctx,
                        &mut self.kv_page_pool,
                        page_bytes,
                        &mut allocated_new,
                    )?;
                    let tv = Self::alloc_or_pop_kv_page(
                        &mut self.ctx,
                        &mut self.kv_page_pool,
                        page_bytes,
                        &mut allocated_new,
                    )?;
                    buf_slice_mut::<u64>(&self.kv_k_caches[fi], max_p)[n_full] = tk.gpuAddress();
                    buf_slice_mut::<u64>(&self.kv_v_caches[fi], max_p)[n_full] = tv.gpuAddress();
                    self.kv_k_pages[fi].push(tk);
                    self.kv_v_pages[fi].push(tv);
                }
            }
        }
        if allocated_new {
            self.ctx.commit_residency();
        }

        // Single GPU-to-GPU Metal Blit CommandEncoder copies DeltaNet + PLE + partial tail pages
        // directly in unified/GPU memory with zero CPU heap allocation.
        let extra_ro = self
            .extra_slots
            .get(extra_slot - 1)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| format!("unallocated Qwen4 extra slot {extra_slot} in blit"))?;
        let cb = self.ctx.new_command_buffer3()?;
        let blit = cb.blitCommandEncoder().ok_or("Qwen4 slot blit encoder failed")?;
        let copy_buf = |src: &Retained<ProtocolObject<dyn MTLBuffer>>,
                        dst: &Retained<ProtocolObject<dyn MTLBuffer>>| {
            let n = src.length().min(dst.length());
            if n > 0 {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, 0, dst, 0, n);
                }
            }
        };
        for i in 0..self.dn_conv_states.len() {
            let (s, d) = if slot0_is_src {
                (&self.dn_conv_states[i], &extra_ro.dn_conv_states[i])
            } else {
                (&extra_ro.dn_conv_states[i], &self.dn_conv_states[i])
            };
            copy_buf(s, d);
        }
        for i in 0..self.dn_rec_states.len() {
            let (s, d) = if slot0_is_src {
                (&self.dn_rec_states[i], &extra_ro.dn_rec_states[i])
            } else {
                (&extra_ro.dn_rec_states[i], &self.dn_rec_states[i])
            };
            copy_buf(s, d);
        }
        if slot0_is_src {
            copy_buf(&self.ple_conv_state, &extra_ro.ple_conv_state);
        } else {
            copy_buf(&extra_ro.ple_conv_state, &self.ple_conv_state);
        }
        if tail_len > 0 {
            for fi in 0..self.idx_pages.len() {
                if let (Some(sp), Some(dp)) = (
                    if slot0_is_src { self.idx_pages[fi].get(full_pages) } else { extra_ro.idx_pages[fi].get(full_pages) },
                    if slot0_is_src { extra_ro.idx_pages[fi].get(full_pages) } else { self.idx_pages[fi].get(full_pages) },
                ) {
                    copy_buf(sp, dp);
                }
            }
            for fi in 0..self.kv_k_pages.len() {
                if let (Some(sk), Some(dk), Some(sv), Some(dv)) = (
                    if slot0_is_src { self.kv_k_pages[fi].get(full_pages) } else { extra_ro.kv_k_pages[fi].get(full_pages) },
                    if slot0_is_src { extra_ro.kv_k_pages[fi].get(full_pages) } else { self.kv_k_pages[fi].get(full_pages) },
                    if slot0_is_src { self.kv_v_pages[fi].get(full_pages) } else { extra_ro.kv_v_pages[fi].get(full_pages) },
                    if slot0_is_src { extra_ro.kv_v_pages[fi].get(full_pages) } else { self.kv_v_pages[fi].get(full_pages) },
                ) {
                    copy_buf(sk, dk);
                    copy_buf(sv, dv);
                }
            }
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Ok(())
    }

    /// Fast GPU-to-GPU blit copy of all DeltaNet + PLE + KV state between active slots,
    /// eliminating the 63 MB CPU `snapshot_slot`/`restore_slot` round-trip during candidate scoring.
    pub fn copy_slot_gpu(&mut self, src_slot: usize, dst_slot: usize) -> Result<(), String> {
        if src_slot == dst_slot {
            return Ok(());
        }
        self.ensure_slot(src_slot)?;
        self.ensure_slot(dst_slot)?;
        match (src_slot, dst_slot) {
            (0, d) => self.copy_between_slot0_and_extra(d, true),
            (s, 0) => self.copy_between_slot0_and_extra(s, false),
            (s, d) => {
                self.swap_extra_slot(s);
                let res = self.copy_between_slot0_and_extra(d, true);
                self.swap_extra_slot(s);
                res
            }
        }
    }

    /// Read normalized `[0.0, 1.0]` QSA Full-Attention salience scores per token span from the most
    /// recent long-context (`pos >= 3072`) QSA top-512 block selection.
    pub fn extract_qsa_salience(&self, turn_spans: &[(usize, usize)]) -> Option<Vec<f32>> {
        if turn_spans.is_empty() || self.num_exec_full == 0 {
            return None;
        }
        let ratio = self.cfg.indexer_compress_ratio.max(1);
        if self.last_qsa_decode_pos >= 3072 && self.last_qsa_decode_pos >= self.last_qsa_prefill_pos {
            let blocks = buf_slice::<u32>(&self.sc.qsa_blocks, 512);
            return Some(accumulate_qsa_salience_blocks(
                blocks,
                1,
                self.last_qsa_decode_pos as usize,
                ratio,
                turn_spans,
            ));
        }
        if self.last_qsa_prefill_pos >= 3072 && self.last_qsa_prefill_groups > 0 {
            let cap_u32 = self.pf.qsa_blocks.length() / 4;
            let groups = self.last_qsa_prefill_groups.min(cap_u32 / 512);
            if groups == 0 {
                return None;
            }
            let blocks = buf_slice::<u32>(&self.pf.qsa_blocks, groups * 512);
            return Some(accumulate_qsa_salience_blocks(
                blocks,
                groups,
                self.last_qsa_prefill_pos as usize,
                ratio,
                turn_spans,
            ));
        }
        None
    }

    pub fn snapshot_slot(&mut self, slot: usize, tokens: Vec<u32>) -> Result<StateSnapshot, String> {
        self.ensure_slot(slot)?;
        if slot == 0 {
            return Ok(self.snapshot_state(tokens));
        }
        let saved_mtp = self.mtp.take();
        if let Some(ref mut df) = self.dflash2 {
            df.ensure_slot(&mut self.ctx, slot)?;
            df.swap_slot(slot);
        }
        self.swap_extra_slot(slot);
        let snap = self.snapshot_state(tokens);
        self.swap_extra_slot(slot);
        if let Some(ref mut df) = self.dflash2 {
            df.swap_slot(slot);
        }
        self.mtp = saved_mtp;
        Ok(snap)
    }

    pub fn restore_slot(&mut self, slot: usize, snap: &StateSnapshot) -> Result<(), String> {
        self.ensure_slot(slot)?;
        if slot == 0 {
            self.restore_state(snap);
            return Ok(());
        }
        let saved_mtp = self.mtp.take();
        if let Some(ref mut df) = self.dflash2 {
            df.ensure_slot(&mut self.ctx, slot)?;
            df.swap_slot(slot);
        }
        self.swap_extra_slot(slot);
        self.restore_state(snap);
        self.swap_extra_slot(slot);
        if let Some(ref mut df) = self.dflash2 {
            df.swap_slot(slot);
        }
        self.mtp = saved_mtp;
        Ok(())
    }

    pub fn prefill_tokens_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        self.ensure_slot(slot)?;
        if slot == 0 {
            return self.prefill_tokens(tokens, compute_logits);
        }
        if tokens.len() == 1 && compute_logits {
            let res = self.step_decode_multi_slot(&[(slot, tokens[0])])?;
            let v = self.cfg.vocab_size;
            let src = buf_slice::<f32>(&self.spec.logits, v).to_vec();
            buf_slice_mut::<f32>(&self.sc.logits, v).copy_from_slice(&src);
            return Ok(res[0]);
        }
        let saved_mtp = self.mtp.take();
        if let Some(ref mut df) = self.dflash2 {
            df.ensure_slot(&mut self.ctx, slot)?;
            df.swap_slot(slot);
        }
        self.swap_extra_slot(slot);
        let res = self.prefill_tokens(tokens, compute_logits);
        self.swap_extra_slot(slot);
        if let Some(ref mut df) = self.dflash2 {
            df.swap_slot(slot);
        }
        self.mtp = saved_mtp;
        res
    }

    /// True single-pass GPU-batched multi-slot decode (`B = 1..=QWEN4_MAX_BATCH_SLOTS`).
    /// Runs ALL 40 layers (PLE + 81x HC + 30x DeltaNet + 10x QSA FA + Deduplicated MoE) + LM head
    /// ONCE across independent sequences, updating each slot's DeltaNet/KV/QSA/PLE state in-place.
    pub fn step_decode_multi_slot(
        &mut self,
        active: &[(usize, u32)],
    ) -> Result<Vec<(u32, f32)>, String> {
        let b = active.len();
        if b == 0 || b > QWEN4_MAX_BATCH_SLOTS {
            return Err(format!(
                "Qwen4 step_decode_multi_slot invalid batch size {b} (max {QWEN4_MAX_BATCH_SLOTS})"
            ));
        }
        let mut max_slot_pos = 0u32;
        for &(slot, _) in active {
            self.ensure_slot(slot)?;
            let pos = self.slot_pos(slot);
            if pos as usize >= self.max_seq {
                return Err(format!("Qwen4 slot {slot} max_seq {} exceeded", self.max_seq));
            }
            self.ensure_kv_pages_slot(slot, pos as usize, pos as usize + 1)?;
            if pos > max_slot_pos {
                max_slot_pos = pos;
            }
        }

        // 1. Zero-copy mmap PLE n-gram lookup + advance per independent slot!
        let t_ple = Instant::now();
        let h_dim = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        if let Some(ref mut pr) = self.ple_reader {
            let dst = buf_slice_mut::<f32>(&self.spec.ple_emb, b * h_dim);
            for (bi, &(slot, tok)) in active.iter().enumerate() {
                let row = &mut dst[bi * h_dim..(bi + 1) * h_dim];
                if slot == 0 {
                    pr.lookup_and_advance(&[tok], row);
                } else {
                    let extra = self
                        .extra_slots
                        .get_mut(slot - 1)
                        .and_then(|s| s.as_mut())
                        .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in PLE lookup"))?;
                    pr.lookup_and_advance_with_history(&mut extra.ple_history, tok, row);
                }
            }
        }
        self.last_ple_ms = t_ple.elapsed().as_secs_f64() * 1000.0;
        let t_gpu = Instant::now();

        // 2. Populate per-layer Qwen4MultiSlotMeta pointers & slot_pos
        {
            let metas = buf_slice_mut::<Qwen4MultiSlotMeta>(
                &self.spec.multi_slot_meta,
                self.exec_layers.len(),
            );
            let mut lin_i = 0usize;
            let mut full_i = 0usize;
            for (l_idx, &phys_i) in self.exec_layers.iter().enumerate() {
                let lw = &self.weights.layers[phys_i];
                let mut m = Qwen4MultiSlotMeta::default();
                match lw.attn {
                    Qwen4AttnWeights::Linear { .. } => {
                        let li = lin_i;
                        lin_i += 1;
                        for (bi, &(slot, _)) in active.iter().enumerate() {
                            if slot == 0 {
                                m.state0[bi] = self.dn_conv_states[li].gpuAddress();
                                m.state1[bi] = self.dn_rec_states[li].gpuAddress();
                                if lw.ple.is_some() {
                                    m.state2[bi] = self.ple_conv_state.gpuAddress();
                                }
                                m.slot_pos[bi] = self.pos;
                            } else {
                                let ex = self
                                    .extra_slots
                                    .get(slot - 1)
                                    .and_then(|s| s.as_ref())
                                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in DN meta"))?;
                                m.state0[bi] = ex.dn_conv_states[li].gpuAddress();
                                m.state1[bi] = ex.dn_rec_states[li].gpuAddress();
                                if lw.ple.is_some() {
                                    m.state2[bi] = ex.ple_conv_state.gpuAddress();
                                }
                                m.slot_pos[bi] = ex.pos;
                            }
                        }
                    }
                    Qwen4AttnWeights::Full { .. } => {
                        let fi = full_i;
                        full_i += 1;
                        for (bi, &(slot, _)) in active.iter().enumerate() {
                            if slot == 0 {
                                m.state0[bi] = self.kv_k_caches[fi].gpuAddress();
                                m.state1[bi] = self.kv_v_caches[fi].gpuAddress();
                                m.state2[bi] = self.idx_raw_k_caches[fi].gpuAddress();
                                m.state3[bi] = self.idx_blk_k_caches[fi].gpuAddress();
                                m.slot_pos[bi] = self.pos;
                            } else {
                                let ex = self
                                    .extra_slots
                                    .get(slot - 1)
                                    .and_then(|s| s.as_ref())
                                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in FA meta"))?;
                                m.state0[bi] = ex.kv_k_caches[fi].gpuAddress();
                                m.state1[bi] = ex.kv_v_caches[fi].gpuAddress();
                                m.state2[bi] = ex.idx_raw_k_caches[fi].gpuAddress();
                                m.state3[bi] = ex.idx_blk_k_caches[fi].gpuAddress();
                                m.slot_pos[bi] = ex.pos;
                            }
                        }
                    }
                }
                metas[l_idx] = m;
            }
        }

        let mut tok_arr = [0u32; QWEN4_MAX_SPEC_B];
        let mut cd_mask = 0u32;
        for (bi, &(slot, tok)) in active.iter().enumerate() {
            tok_arr[bi] = tok;
            let th = if slot == 0 {
                let nxt = self.next_thinking_state(self.in_thinking, tok);
                self.in_thinking = nxt;
                nxt
            } else {
                let prev = self
                    .extra_slots
                    .get(slot - 1)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in thinking update"))?
                    .in_thinking;
                let nxt = self.next_thinking_state(prev, tok);
                let ex = self
                    .extra_slots
                    .get_mut(slot - 1)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in thinking update"))?;
                ex.in_thinking = nxt;
                nxt
            };
            if self.cd_active_for(th) {
                cd_mask |= 1u32 << bi;
            }
        }
        unsafe {
            std::ptr::write_bytes(self.sc.grid_bar.contents().as_ptr() as *mut u8, 0, 256);
        }
        buf_slice_mut::<Qwen4SpecRunArgs>(&self.spec.run_args, 1)[0] = Qwen4SpecRunArgs {
            tokens: tok_arr,
            b: b as u32,
            pos0: 0,
            max_seq: self.max_seq as u32,
            num_layers: self.exec_layers.len() as u32,
            eps: self.cfg.rms_norm_eps,
            max_blocks: self.spec.max_blocks as u32,
            stage_mask: 0x1FF,
            cd_mask,
            tree_mode: 0,
            df_tap_layers: self.df_tap_layers(),
            multi_groups_packed: 0,
            num_multi_groups: 0,
            rope_delta: self.rope_pos_delta,
        };
        buf_slice_mut::<Q4SpecLmArgs>(&self.spec.lm_args, 1)[0] = Q4SpecLmArgs {
            vocab_size: self.cfg.vocab_size as u32,
            b: b as u32,
        };

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("qwen4 multi-slot encoder failed")?;

        // Dispatch 1: ALL 40 layers zero-spill Hybrid MMA+Sparse multi-slot decode (or looped persistent)!
        if let Some(ref lrt) = self.loop_rt {
            let dispatch_tgs = (self.ctx.persistent_tgs & !3).max(16);
            enc.setComputePipelineState(&self.p_multi_slot_loop);
            self.ctx.bind_buf(&self.sc.layer_descs, 0, 0);
            self.ctx.bind_buf(&self.spec.scratch_desc, 0, 1);
            self.ctx.bind_buf(&self.sc.grid_bar, 0, 2);
            self.ctx.bind_buf(&self.spec.run_args, 0, 3);
            self.ctx.bind_buf(&self.spec.multi_slot_meta, 0, 4);
            self.ctx.bind_buf(&lrt.state_spec_desc, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dispatch_tgs, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);
        } else {
            self.encode_multi_slot_fast(&enc, b, max_slot_pos, 0x1FF, None);
            self.ctx.barrier_dispatch(&enc);
        }

        // Dispatch 2: Fused TG-SRAM Multi-Token LM Head + Partial Argmax (reads 248K weights ONCE!)
        enc.setComputePipelineState(&self.p_spec_lm_head);
        self.ctx.bind_addr(self.weights.lm_head.packed, 0);
        self.ctx.bind_buf(&self.spec.final_half, 0, 1);
        self.ctx.bind_buf(&self.spec.final_gsum, 0, 2);
        self.ctx.bind_buf(&self.spec.logits, 0, 3);
        self.ctx.bind_buf(&self.spec.part_val, 0, 4);
        self.ctx.bind_buf(&self.spec.part_idx, 0, 5);
        self.ctx.bind_buf(&self.spec.lm_args, 0, 6);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // Dispatch 3: Final argmax per slot
        enc.setComputePipelineState(&self.p_spec_argmax_final);
        self.ctx.bind_buf(&self.spec.part_val, 0, 0);
        self.ctx.bind_buf(&self.spec.part_idx, 0, 1);
        self.ctx.bind_buf(&self.spec.out_id, 0, 2);
        self.ctx.bind_buf(&self.spec.out_val, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, b, 1), mtl_size(256, 1, 1));

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        self.last_gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        for (bi, &(slot, tok)) in active.iter().enumerate() {
            let pos_before = if slot == 0 {
                let p = self.pos;
                self.pos += 1;
                if let Some(ref mut m) = self.mtp {
                    if m.has_last_h {
                        m.pending_sync.push((tok, m.last_h_cpu.clone()));
                    }
                    m.set_last_h_from_buf(&self.spec.hidden_hc, bi * hc_dim);
                }
                p
            } else {
                let ex = self
                    .extra_slots
                    .get_mut(slot - 1)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in pos update"))?;
                let p = ex.pos;
                ex.pos += 1;
                p
            };
            if b < 4 {
                if let Some(ref mut df) = self.dflash2 {
                    df.commit_slot(&mut self.ctx, slot, &self.spec.df_taps, bi, 1, pos_before)?;
                }
            }
        }

        let ids = buf_slice::<u32>(&self.spec.out_id, b);
        let vals = buf_slice::<f32>(&self.spec.out_val, b);
        Ok((0..b).map(|i| (ids[i], vals[i])).collect())
    }

    /// Allocate a fresh GPU-resident CoW KV page initialized from persisted disk bytes.
    pub fn alloc_cow_kv_page_from_bytes(&mut self, bytes: &[u8]) -> Result<SharedKvPage, String> {
        let len = bytes.len();
        let pool = if len == self.kv_page_bytes {
            &mut self.kv_page_pool
        } else if len == QWEN4_IDX_PAGE_BYTES {
            &mut self.idx_page_pool
        } else {
            return Err(format!(
                "disk CoW page size {} != kv ({}) or idx ({})",
                len, self.kv_page_bytes, QWEN4_IDX_PAGE_BYTES
            ));
        };
        let buf = if let Some(b) = pool.pop() {
            b
        } else {
            let b = self.ctx.alloc_shared(len)?;
            self.ctx.commit_residency();
            std::sync::Arc::new(b)
        };
        buf_slice_mut::<u8>(&buf, len).copy_from_slice(bytes);
        Ok(buf)
    }

    pub fn kv_page_bytes(&self) -> usize {
        self.kv_page_bytes
    }

    pub fn kv_int8_enabled(&self) -> bool {
        self.cfg.kv_int8 && !self.cfg.kv_q4
    }

    pub fn kv_q4_enabled(&self) -> bool {
        self.cfg.kv_q4
    }

    /// True when Multi-Slot Batched DFlash2 (`1..=4` concurrent speculative streams) is ready.
    pub fn supports_multi_slot_dflash2(&self) -> bool {
        self.dflash2.is_some() && self.loop_rt.is_none()
    }

    /// True when `slot`'s DFlash2 sliding-window KV ring is in exact position sync with Qwen4.
    /// Slots that ran plain `S >= 4` batched decode skip DFlash2 ring sync for full plain-batch
    /// throughput and cleanly stay on plain batching until reset.
    pub fn dflash2_slot_synced(&self, slot: usize) -> bool {
        let Some(ref df) = self.dflash2 else {
            return false;
        };
        let slot_pos = if slot == 0 {
            self.pos
        } else {
            self.extra_slots
                .get(slot - 1)
                .and_then(|o| o.as_ref())
                .map_or(u32::MAX, |ex| ex.pos)
        };
        df.slot_pos(slot) == slot_pos
    }

    /// Draft candidate tokens + confidence for any active batch slot `0..QWEN4_MAX_BATCH_SLOTS`.
    pub fn dflash2_draft_slot(
        &mut self,
        slot: usize,
        anchor_tok: u32,
        vocab_limit: Option<u32>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let pos = self.slot_pos(slot);
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| "DFlash2 not attached".to_string())?;
        df.draft_block_slot(&mut self.ctx, slot, anchor_tok, pos, vocab_limit)
    }

    /// Single-pass Multi-Slot Speculative Verifier (`1..=4` concurrent streams, total tokens `B <= 8`).
    /// Runs ALL 40 layers + LM head ONCE across all streams' drafted tokens without mutating DeltaNet/PLE states.
    pub fn verify_multi_slot_spec(
        &mut self,
        groups: &[(usize, &[u32])],
    ) -> Result<Vec<(u32, f32)>, String> {
        let ng = groups.len();
        if ng == 0 || ng > 4 {
            return Err(format!(
                "verify_multi_slot_spec invalid group count {ng} (expected 1..=4)"
            ));
        }
        let mut total_b = 0usize;
        let mut packed_groups = 0u32;
        for (gi, &(slot, toks)) in groups.iter().enumerate() {
            let gl = toks.len();
            if gl == 0 || gl > 4 || total_b + gl > QWEN4_MAX_SPEC_B {
                return Err(format!(
                    "verify_multi_slot_spec invalid group {gi} len {gl} (total {total_b})"
                ));
            }
            self.ensure_slot(slot)?;
            let pos = self.slot_pos(slot) as usize;
            if pos + gl > self.max_seq {
                return Err(format!("Qwen4 slot {slot} max_seq {} exceeded", self.max_seq));
            }
            self.ensure_kv_pages_slot(slot, pos, pos + gl)?;
            packed_groups |= (((total_b as u32) << 4) | (gl as u32)) << (gi * 8);
            total_b += gl;
        }

        // 1. Non-mutating PLE n-gram lookup for every token in every stream
        let t_ple = Instant::now();
        let h_dim = self.cfg.hidden_size;
        if let Some(ref mut pr) = self.ple_reader {
            let dst = buf_slice_mut::<f32>(&self.spec.ple_emb, total_b * h_dim);
            let mut bi = 0usize;
            for &(slot, toks) in groups {
                let mut hist = if slot == 0 {
                    pr.history.clone()
                } else {
                    self.extra_slots
                        .get(slot - 1)
                        .and_then(|s| s.as_ref())
                        .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in PLE history"))?
                        .ple_history
                        .clone()
                };
                for &tok in toks {
                    let row = &mut dst[bi * h_dim..(bi + 1) * h_dim];
                    pr.lookup_and_advance_with_history(&mut hist, tok, row);
                    bi += 1;
                }
            }
        }
        self.last_ple_ms = t_ple.elapsed().as_secs_f64() * 1000.0;
        let t_gpu = Instant::now();

        // 2. Populate per-layer Qwen4MultiSlotMeta pointers & sequential per-group slot_pos
        {
            let metas = buf_slice_mut::<Qwen4MultiSlotMeta>(
                &self.spec.multi_slot_meta,
                self.exec_layers.len(),
            );
            let mut lin_i = 0usize;
            let mut full_i = 0usize;
            for (l_idx, &phys_i) in self.exec_layers.iter().enumerate() {
                let lw = &self.weights.layers[phys_i];
                let mut m = Qwen4MultiSlotMeta::default();
                match lw.attn {
                    Qwen4AttnWeights::Linear { .. } => {
                        let li = lin_i;
                        lin_i += 1;
                        let mut bi = 0usize;
                        for &(slot, toks) in groups {
                            let (s0, s1, s2, base_pos) = if slot == 0 {
                                (
                                    self.dn_conv_states[li].gpuAddress(),
                                    self.dn_rec_states[li].gpuAddress(),
                                    if lw.ple.is_some() { self.ple_conv_state.gpuAddress() } else { 0 },
                                    self.pos,
                                )
                            } else {
                                let ex = self
                                    .extra_slots
                                    .get(slot - 1)
                                    .and_then(|s| s.as_ref())
                                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in spec DN"))?;
                                (
                                    ex.dn_conv_states[li].gpuAddress(),
                                    ex.dn_rec_states[li].gpuAddress(),
                                    if lw.ple.is_some() { ex.ple_conv_state.gpuAddress() } else { 0 },
                                    ex.pos,
                                )
                            };
                            for k in 0..toks.len() {
                                m.state0[bi] = s0;
                                m.state1[bi] = s1;
                                m.state2[bi] = s2;
                                m.slot_pos[bi] = base_pos + k as u32;
                                bi += 1;
                            }
                        }
                    }
                    Qwen4AttnWeights::Full { .. } => {
                        let fi = full_i;
                        full_i += 1;
                        let mut bi = 0usize;
                        for &(slot, toks) in groups {
                            let (s0, s1, s2, s3, base_pos) = if slot == 0 {
                                (
                                    self.kv_k_caches[fi].gpuAddress(),
                                    self.kv_v_caches[fi].gpuAddress(),
                                    self.idx_raw_k_caches[fi].gpuAddress(),
                                    self.idx_blk_k_caches[fi].gpuAddress(),
                                    self.pos,
                                )
                            } else {
                                let ex = self
                                    .extra_slots
                                    .get(slot - 1)
                                    .and_then(|s| s.as_ref())
                                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in spec FA"))?;
                                (
                                    ex.kv_k_caches[fi].gpuAddress(),
                                    ex.kv_v_caches[fi].gpuAddress(),
                                    ex.idx_raw_k_caches[fi].gpuAddress(),
                                    ex.idx_blk_k_caches[fi].gpuAddress(),
                                    ex.pos,
                                )
                            };
                            for k in 0..toks.len() {
                                m.state0[bi] = s0;
                                m.state1[bi] = s1;
                                m.state2[bi] = s2;
                                m.state3[bi] = s3;
                                m.slot_pos[bi] = base_pos + k as u32;
                                bi += 1;
                            }
                        }
                    }
                }
                metas[l_idx] = m;
            }
        }

        let mut tok_arr = [0u32; QWEN4_MAX_SPEC_B];
        let mut cd_mask = 0u32;
        {
            let mut bi = 0usize;
            for &(slot, toks) in groups {
                let mut th = if slot == 0 {
                    self.in_thinking
                } else {
                    self.extra_slots
                        .get(slot - 1)
                        .and_then(|s| s.as_ref())
                        .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in spec thinking"))?
                        .in_thinking
                };
                for &tok in toks {
                    tok_arr[bi] = tok;
                    th = self.next_thinking_state(th, tok);
                    if self.cd_active_for(th) {
                        cd_mask |= 1u32 << bi;
                    }
                    bi += 1;
                }
            }
        }
        unsafe {
            std::ptr::write_bytes(self.sc.grid_bar.contents().as_ptr() as *mut u8, 0, 256);
        }
        buf_slice_mut::<Qwen4SpecRunArgs>(&self.spec.run_args, 1)[0] = Qwen4SpecRunArgs {
            tokens: tok_arr,
            b: total_b as u32,
            pos0: 0,
            max_seq: self.max_seq as u32,
            num_layers: self.exec_layers.len() as u32,
            eps: self.cfg.rms_norm_eps,
            max_blocks: self.spec.max_blocks as u32,
            stage_mask: 0x1FF,
            cd_mask,
            tree_mode: 3, // Multi-Slot Speculative (non-mutating DeltaNet/PLE!)
            df_tap_layers: self.df_tap_layers(),
            multi_groups_packed: packed_groups,
            num_multi_groups: ng as u32,
            rope_delta: 0,
        };
        buf_slice_mut::<Q4SpecLmArgs>(&self.spec.lm_args, 1)[0] = Q4SpecLmArgs {
            vocab_size: self.cfg.vocab_size as u32,
            b: total_b as u32,
        };

        let mut max_slot_pos = 0u32;
        for &(slot, toks) in groups {
            let end_p = self.slot_pos(slot) + toks.len() as u32;
            if end_p > max_slot_pos {
                max_slot_pos = end_p;
            }
        }
        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("qwen4 multi-slot spec encoder failed")?;

        // Zero-spill Hybrid MMA+Sparse standalone fast path (2.5x-3x faster than persistent multi_slot!)
        self.encode_multi_slot_fast(&enc, total_b, max_slot_pos, 0x1FF, Some(ng));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.p_spec_lm_head);
        self.ctx.bind_addr(self.weights.lm_head.packed, 0);
        self.ctx.bind_buf(&self.spec.final_half, 0, 1);
        self.ctx.bind_buf(&self.spec.final_gsum, 0, 2);
        self.ctx.bind_buf(&self.spec.logits, 0, 3);
        self.ctx.bind_buf(&self.spec.part_val, 0, 4);
        self.ctx.bind_buf(&self.spec.part_idx, 0, 5);
        self.ctx.bind_buf(&self.spec.lm_args, 0, 6);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.p_spec_argmax_final);
        self.ctx.bind_buf(&self.spec.part_val, 0, 0);
        self.ctx.bind_buf(&self.spec.part_idx, 0, 1);
        self.ctx.bind_buf(&self.spec.out_id, 0, 2);
        self.ctx.bind_buf(&self.spec.out_val, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, total_b, 1), mtl_size(256, 1, 1));

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        self.last_gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let ids = buf_slice::<u32>(&self.spec.out_id, total_b);
        let vals = buf_slice::<f32>(&self.spec.out_val, total_b);
        Ok((0..total_b).map(|i| (ids[i], vals[i])).collect())
    }

    /// Commit accepted tokens for `1..=4` concurrent speculative streams in ONE Metal 4 command buffer
    /// (plus per-slot DFlash2 KV sync). Each entry is `(slot_id, g_start, accepted_input_tokens)`.
    pub fn commit_multi_slot_spec(
        &mut self,
        commits: &[(usize, usize, &[u32])],
    ) -> Result<(), String> {
        if commits.is_empty() || commits.len() > 4 {
            return Err(format!(
                "commit_multi_slot_spec invalid count {} (expected 1..=4)",
                commits.len()
            ));
        }
        let n_lin = self.num_exec_linear;
        let n_full = self.num_exec_full;
        let dn_nv = self.cfg.linear_num_value_heads;
        let dn_qkv_dim = self.cfg.dn_qkv_dim();
        let hc_dim = self.cfg.hc_dim();
        let h_dim = self.cfg.hidden_size;
        let lin_desc_bytes = std::mem::size_of::<Q4CommitLinearDesc>();
        let full_desc_bytes = std::mem::size_of::<Q4CommitFullDesc>();
        let qkv_base = self.spec.replay_qkv.gpuAddress();
        let ab_base = self.spec.replay_ab.gpuAddress();

        // Populate commit descriptors & args for all streams at scratch indices 1..=S (never touching slot 0's index 0!)
        let mut start_positions = [0u32; 4];
        {
            let all_lin = buf_slice_mut::<Q4CommitLinearDesc>(&self.spec.commit_descs, 5 * n_lin);
            let all_full =
                buf_slice_mut::<Q4CommitFullDesc>(&self.spec.commit_full_descs, 5 * n_full.max(1));
            let all_args = buf_slice_mut::<Q4CommitArgs>(&self.spec.commit_args, 9);

            for (ci, &(slot, g_start, accepted)) in commits.iter().enumerate() {
                let n_acc = accepted.len().min(4);
                let base_pos = self.slot_pos(slot);
                start_positions[ci] = base_pos;
                let mut slots_u32 = [0u32; QWEN4_MAX_SPEC_B];
                let mut lin_slots_u32 = [0u32; QWEN4_MAX_SPEC_B];
                for k in 0..n_acc {
                    slots_u32[k] = (g_start + k) as u32;
                    lin_slots_u32[k] = k as u32;
                }
                // Args index 1+ci: DeltaNet + PLE (uses global batch slot g_start+k)
                all_args[1 + ci] = Q4CommitArgs {
                    num_accept: n_acc as u32,
                    start_pos: base_pos,
                    max_seq: self.max_seq as u32,
                    eps: self.cfg.rms_norm_eps,
                    path_slots: slots_u32,
                };
                // Args index 5+ci: FA QSA finalize (uses relative 0..n_acc so KV is not re-copied!)
                all_args[5 + ci] = Q4CommitArgs {
                    num_accept: n_acc as u32,
                    start_pos: base_pos,
                    max_seq: self.max_seq as u32,
                    eps: self.cfg.rms_norm_eps,
                    path_slots: lin_slots_u32,
                };

                let lin_dst = &mut all_lin[(1 + ci) * n_lin..(2 + ci) * n_lin];
                let full_dst = &mut all_full[(1 + ci) * n_full.max(1)..(2 + ci) * n_full.max(1)];
                let mut li = 0usize;
                let mut fi = 0usize;
                for &phys_i in &self.exec_layers {
                    match self.weights.layers[phys_i].attn {
                        Qwen4AttnWeights::Linear {
                            conv_w,
                            a_log,
                            dt_bias,
                            ..
                        } => {
                            let (cs, rs) = if slot == 0 {
                                (
                                    self.dn_conv_states[li].gpuAddress(),
                                    self.dn_rec_states[li].gpuAddress(),
                                )
                            } else {
                                let ex = self
                                    .extra_slots
                                    .get(slot - 1)
                                    .and_then(|s| s.as_ref())
                                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in commit DN"))?;
                                (
                                    ex.dn_conv_states[li].gpuAddress(),
                                    ex.dn_rec_states[li].gpuAddress(),
                                )
                            };
                            lin_dst[li] = Q4CommitLinearDesc {
                                conv_w,
                                a_log,
                                dt_bias,
                                conv_state: cs,
                                rec_state: rs,
                                replay_qkv: qkv_base + (li * QWEN4_MAX_SPEC_B * dn_qkv_dim * 4) as u64,
                                replay_ab: ab_base + (li * QWEN4_MAX_SPEC_B * (dn_nv * 2) * 4) as u64,
                            };
                            li += 1;
                        }
                        Qwen4AttnWeights::Full { idx_k_norm, .. } => {
                            let (kc, vc, rk, bk) = if slot == 0 {
                                (
                                    self.kv_k_caches[fi].gpuAddress(),
                                    self.kv_v_caches[fi].gpuAddress(),
                                    self.idx_raw_k_caches[fi].gpuAddress(),
                                    self.idx_blk_k_caches[fi].gpuAddress(),
                                )
                            } else {
                                let ex = self
                                    .extra_slots
                                    .get(slot - 1)
                                    .and_then(|s| s.as_ref())
                                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in spec FA"))?;
                                (
                                    ex.kv_k_caches[fi].gpuAddress(),
                                    ex.kv_v_caches[fi].gpuAddress(),
                                    ex.idx_raw_k_caches[fi].gpuAddress(),
                                    ex.idx_blk_k_caches[fi].gpuAddress(),
                                )
                            };
                            full_dst[fi] = Q4CommitFullDesc {
                                k_cache: kc,
                                v_cache: vc,
                                idx_raw_k: rk,
                                idx_blk_k: bk,
                                idx_k_norm,
                            };
                            fi += 1;
                        }
                    }
                }
            }
        }

        // Encode ALL streams' commits into ONE single Metal 4 command buffer!
        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("qwen4 multi commit encoder failed")?;

        // Phase 1: DeltaNet rec + v-conv for ALL streams in parallel!
        enc.setComputePipelineState(&self.p_spec_commit_dn);
        for ci in 0..commits.len() {
            let d_off = ((1 + ci) * n_lin * lin_desc_bytes) as u64;
            let a_off = ((1 + ci) * std::mem::size_of::<Q4CommitArgs>()) as u64;
            self.ctx.bind_buf(&self.spec.commit_descs, d_off, 0);
            self.ctx.bind_buf(&self.spec.commit_args, a_off, 1);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dn_nv, n_lin, 1), mtl_size(256, 1, 1));
        }
        self.ctx.barrier_dispatch(&enc);

        // Phase 2: DeltaNet q/k conv + PLE + FA QSA finalize for ALL streams in parallel!
        enc.setComputePipelineState(&self.p_spec_commit_dn_qk);
        for ci in 0..commits.len() {
            let d_off = ((1 + ci) * n_lin * lin_desc_bytes) as u64;
            let a_off = ((1 + ci) * std::mem::size_of::<Q4CommitArgs>()) as u64;
            self.ctx.bind_buf(&self.spec.commit_descs, d_off, 0);
            self.ctx.bind_buf(&self.spec.commit_args, a_off, 1);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(16, n_lin, 1), mtl_size(128, 1, 1));
        }
        enc.setComputePipelineState(&self.p_spec_commit_ple);
        for (ci, &(slot, _, _)) in commits.iter().enumerate() {
            let a_off = ((1 + ci) * std::mem::size_of::<Q4CommitArgs>()) as u64;
            let ple_buf = if slot == 0 {
                &self.ple_conv_state
            } else {
                &self
                    .extra_slots
                    .get(slot - 1)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in commit PLE"))?
                    .ple_conv_state
            };
            self.ctx.bind_buf(&self.spec.ple_conv_in, 0, 0);
            self.ctx.bind_buf(ple_buf, 0, 1);
            self.ctx.bind_buf(&self.spec.commit_args, a_off, 2);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(hc_dim / 256, 1, 1), mtl_size(256, 1, 1));
        }
        if n_full > 0 {
            enc.setComputePipelineState(&self.p_spec_commit_fa_tree);
            for ci in 0..commits.len() {
                let d_off = ((1 + ci) * n_full * full_desc_bytes) as u64;
                let a_off = ((5 + ci) * std::mem::size_of::<Q4CommitArgs>()) as u64;
                self.ctx.bind_buf(&self.spec.commit_full_descs, d_off, 0);
                self.ctx.bind_buf(&self.spec.commit_args, a_off, 1);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, n_full, 1), mtl_size(256, 1, 1));
            }
        }

        // Fuse ALL slots' DFlash2 KV ring commits into this SAME Metal 4 command buffer!
        if self.dflash2.is_some() {
            let mut df_arg_slot = 0usize;
            for (ci, &(slot, g_start, accepted)) in commits.iter().enumerate() {
                let n_acc = accepted.len().min(4);
                if n_acc == 0 {
                    continue;
                }
                if let Some(ref mut df) = self.dflash2 {
                    df.ensure_slot(&mut self.ctx, slot)?;
                    df.swap_slot(slot);
                    self.ctx.barrier_dispatch(&enc);
                    let enc_res = df.encode_commit_offset(
                        &mut self.ctx,
                        &enc,
                        &mut df_arg_slot,
                        &self.spec.df_taps,
                        g_start,
                        n_acc,
                        start_positions[ci],
                    );
                    df.swap_slot(slot);
                    enc_res?;
                }
            }
        }
        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;

        // Phase 3: Advance per-slot CPU histories, thinking states, and positions!
        for &(slot, _g_start, accepted) in commits {
            let n_acc = accepted.len().min(4);
            if let Some(ref mut pr) = self.ple_reader {
                if slot == 0 {
                    pr.advance_history(&accepted[..n_acc]);
                } else {
                    let ex = self
                        .extra_slots
                        .get_mut(slot - 1)
                        .and_then(|s| s.as_mut())
                        .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in commit PLE hist"))?;
                    let mut tmp = vec![0.0f32; h_dim];
                    for &tok in &accepted[..n_acc] {
                        pr.lookup_and_advance_with_history(&mut ex.ple_history, tok, &mut tmp);
                    }
                }
            }
            if slot == 0 {
                for &tok in &accepted[..n_acc] {
                    self.in_thinking = self.next_thinking_state(self.in_thinking, tok);
                }
                self.pos += n_acc as u32;
            } else {
                let mut th = self
                    .extra_slots
                    .get(slot - 1)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in commit thinking"))?
                    .in_thinking;
                for &tok in &accepted[..n_acc] {
                    th = self.next_thinking_state(th, tok);
                }
                let ex = self
                    .extra_slots
                    .get_mut(slot - 1)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("unallocated Qwen4 extra slot {slot} in commit pos"))?;
                ex.in_thinking = th;
                ex.pos += n_acc as u32;
            }
        }
        Ok(())
    }

    /// Returns `(halted_at_t2, total_evaluated)` EchoLock counters since last `reset_state()`.
    pub fn echolock_stats(&self) -> (u32, u32) {
        if let Some(ref lrt) = self.loop_rt {
            let s = buf_slice::<f32>(&lrt.echolock_state, 8);
            (s[3] as u32, s[4] as u32)
        } else {
            (0, 0)
        }
    }

    /// Commit `num_accept` (`1..=B`) accepted linear tokens into DeltaNet, PLE, FullAttn pos, and MTP sync state!
    #[allow(dead_code)]
    pub fn commit_spec_batch(&mut self, batch_tokens: &[u32], num_accept: usize, used_mtp: bool) -> Result<(), String> {
        let n = num_accept.min(batch_tokens.len());
        let path: Vec<usize> = (0..n).collect();
        self.commit_spec_path(batch_tokens, 0, &path, used_mtp)
    }

    /// Commit an arbitrary accepted tree path `path_slots` (e.g. `[0, 3]` on RootSplit alt hit)
    /// into DeltaNet, PLE, FullAttn KV/QSA, DFlash2 KV rings (fused into the SAME Metal 4 CB!),
    /// thinking state, and MTP sync state!
    pub fn commit_spec_path(
        &mut self,
        batch_tokens: &[u32],
        tree_mode: u32,
        path_slots: &[usize],
        used_mtp: bool,
    ) -> Result<(), String> {
        let _ = self.commit_spec_path_inner(batch_tokens, tree_mode, path_slots, used_mtp, None)?;
        Ok(())
    }

    /// Zero-bubble single-CB fused commit + next DFlash2 block draft!
    /// Runs DeltaNet commit + PLE commit + DFlash2 KV ring commit + next 5-layer DFlash2 draft
    /// inside ONE Metal 4 command buffer (cutting 3 GPU waits down to 1 per speculative round).
    pub fn commit_spec_path_and_draft_dflash2(
        &mut self,
        batch_tokens: &[u32],
        tree_mode: u32,
        path_slots: &[usize],
        next_anchor_tok: u32,
        vocab_limit: Option<u32>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let drafted = self.commit_spec_path_inner(
            batch_tokens,
            tree_mode,
            path_slots,
            false,
            Some((next_anchor_tok, vocab_limit)),
        )?;
        Ok(drafted.unwrap_or_default())
    }

    fn commit_spec_path_inner(
        &mut self,
        batch_tokens: &[u32],
        tree_mode: u32,
        path_slots: &[usize],
        used_mtp: bool,
        next_dflash_draft: Option<(u32, Option<u32>)>,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>, String> {
        let n = path_slots.len().min(QWEN4_MAX_SPEC_B);
        if n == 0 {
            return Ok(None);
        }
        let start_pos = self.pos;
        let mut slots_u32 = [0u32; QWEN4_MAX_SPEC_B];
        for (i, &s) in path_slots.iter().take(n).enumerate() {
            slots_u32[i] = s as u32;
        }
        buf_slice_mut::<Q4CommitArgs>(&self.spec.commit_args, 1)[0] = Q4CommitArgs {
            num_accept: n as u32,
            start_pos,
            max_seq: self.max_seq as u32,
            eps: self.cfg.rms_norm_eps,
            path_slots: slots_u32,
        };

        // Compact non-contiguous tree taps on CPU before opening the fused Metal 4 CB
        let h_dim = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let dn_nv = self.cfg.linear_num_value_heads;
        if self.dflash2.is_some() {
            let need_compact = path_slots.iter().take(n).enumerate().any(|(i, &s)| s != i);
            if need_compact {
                let row_elems = 5 * h_dim;
                let max_slot = path_slots.iter().take(n).copied().max().unwrap_or(0);
                let src_copy =
                    buf_slice::<f32>(&self.spec.df_taps, (max_slot + 1) * row_elems).to_vec();
                let dst = buf_slice_mut::<f32>(&self.spec.df_taps, n * row_elems);
                for (i, &s) in path_slots.iter().take(n).enumerate() {
                    dst[i * row_elems..(i + 1) * row_elems]
                        .copy_from_slice(&src_copy[s * row_elems..(s + 1) * row_elems]);
                }
            }
        }

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("qwen4 commit encoder failed")?;

        // 1. Commit all DeltaNet recurrent states & v conv rings along path_slots (reads k_st read-only!)
        enc.setComputePipelineState(&self.p_spec_commit_dn);
        self.ctx.bind_buf(&self.spec.commit_descs, 0, 0);
        self.ctx.bind_buf(&self.spec.commit_args, 0, 1);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(dn_nv, self.num_exec_linear, 1),
            mtl_size(256, 1, 1),
        );
        self.ctx.barrier_dispatch(&enc);

        // 1b. Race-free commit of shared q/k conv rings (16 unique hk per layer)
        enc.setComputePipelineState(&self.p_spec_commit_dn_qk);
        self.ctx.bind_buf(&self.spec.commit_descs, 0, 0);
        self.ctx.bind_buf(&self.spec.commit_args, 0, 1);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(16, self.num_exec_linear, 1),
            mtl_size(128, 1, 1),
        );
        self.ctx.barrier_dispatch(&enc);

        // 2. Commit PLE dilated conv ring along path_slots in 1 tiny dispatch!
        enc.setComputePipelineState(&self.p_spec_commit_ple);
        self.ctx.bind_buf(&self.spec.ple_conv_in, 0, 0);
        self.ctx.bind_buf(&self.ple_conv_state, 0, 1);
        self.ctx.bind_buf(&self.spec.commit_args, 0, 2);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(hc_dim / 256, 1, 1), mtl_size(256, 1, 1));

        // 3. When tree_mode != 0, compact alt-branch FullAttn KV/QSA & finalize any completed QSA block!
        if tree_mode != 0 && self.num_exec_full > 0 {
            self.ctx.barrier_dispatch(&enc);
            enc.setComputePipelineState(&self.p_spec_commit_fa_tree);
            self.ctx.bind_buf(&self.spec.commit_full_descs, 0, 0);
            self.ctx.bind_buf(&self.spec.commit_args, 0, 1);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(1, self.num_exec_full, 1),
                mtl_size(256, 1, 1),
            );
        }

        // 3b. Fused DFlash2 KV ring commit (+ optional next DFlash2 draft!) in the SAME command buffer!
        let mut did_draft = false;
        if let Some(ref mut df) = self.dflash2 {
            let mut df_arg_slot = 0usize;
            self.ctx.barrier_dispatch(&enc);
            df.encode_commit_offset(
                &mut self.ctx,
                &enc,
                &mut df_arg_slot,
                &self.spec.df_taps,
                0,
                n,
                start_pos,
            )?;
            if let Some((anchor_tok, vocab_limit)) = next_dflash_draft {
                self.ctx.barrier_dispatch(&enc);
                df.encode_draft_with_conf(
                    &mut self.ctx,
                    &enc,
                    &mut df_arg_slot,
                    anchor_tok,
                    start_pos + n as u32,
                    vocab_limit,
                )?;
                did_draft = true;
            }
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;

        // 4. Advance PLE n-gram history, thinking state & position along accepted path tokens!
        let accepted_toks: Vec<u32> = path_slots.iter().take(n).map(|&s| batch_tokens[s]).collect();
        if let Some(ref mut pr) = self.ple_reader {
            pr.advance_history(&accepted_toks);
        }
        for &tok in &accepted_toks {
            self.in_thinking = self.next_thinking_state(self.in_thinking, tok);
        }
        self.pos += n as u32;

        // 5. Sync accepted path into MTP (if used_mtp, slot 0 was already synced at d=0 of mtp_draft_chain!)
        if let Some(ref mut m) = self.mtp {
            let max_slot = path_slots.iter().take(n).copied().max().unwrap_or(0);
            let h_all = buf_slice::<f32>(&self.spec.hidden_hc, (max_slot + 1) * hc_dim);
            if !used_mtp && m.has_last_h {
                m.pending_sync.push((accepted_toks[0], m.last_h_cpu.clone()));
            }
            for i in 1..n {
                let prev_slot = path_slots[i - 1];
                m.pending_sync.push((
                    accepted_toks[i],
                    h_all[prev_slot * hc_dim..(prev_slot + 1) * hc_dim].to_vec(),
                ));
            }
            let last_slot = path_slots[n - 1];
            m.set_last_h_from_buf(&self.spec.hidden_hc, last_slot * hc_dim);
        }
        if did_draft {
            Ok(self.dflash2.as_ref().map(|df| df.read_draft_output()))
        } else {
            Ok(None)
        }
    }

    /// Optimal expected-throughput speculative plan selector across linear chains (`k=0..4`)
    /// AND 2-branch B=4 trees (`RootSplit` / `Depth1Split`), calibrated for Qwen4 `T=1`, `T=2`, and `T=3`!
    pub fn pick_spec_plan(&self, cands: &[MtpDraftCand], draft_ms: f64, max_k: usize) -> crate::mtp::SpecPlan {
        // Measured M3 Ultra persistent verify wall times [B=1, B=2, B=3, B=4, B=5] (ms)
        let (verify_ms, cal): ([f64; 5], [f64; 4]) = match self.loop_depth() {
            1 => ([11.6, 17.5, 22.5, 24.7, 28.1], [0.97, 0.92, 0.87, 0.83]),
            2 => ([16.3, 24.9, 30.9, 33.8, 38.5], [0.91, 0.85, 0.79, 0.74]),
            _ => ([20.6, 32.3, 39.3, 43.0, 49.0], [0.86, 0.80, 0.74, 0.68]),
        };
        const TREE_EXTRA_MS: f64 = 0.35;

        let lim = cands.len().min(max_k).min(4);
        let mut best_plan = crate::mtp::SpecPlan::Abort;
        let mut best_tps = 1.0 / (draft_ms + verify_ms[0]);
        let mut exp_toks = 1.0f64;
        let mut cum_p = 1.0f64;
        for k in 1..=lim {
            let p = (cands[k - 1].p1 as f64 * cal[k - 1]).clamp(0.0, 0.99);
            cum_p *= p;
            exp_toks += cum_p;
            let tps = exp_toks / (draft_ms + verify_ms[k]);
            if tps > best_tps {
                best_tps = tps;
                best_plan = crate::mtp::SpecPlan::Linear(k);
            }
        }

        // Evaluate 4-token 2-branch trees when we have >= 2 draft steps and strong bimodal top-2 mass!
        if cands.len() >= 2 && max_k >= 3 {
            let tree_ms = verify_ms[3] + TREE_EXTRA_MS;
            let c0 = cands[0];
            let c1 = cands[1];
            let p0 = (c0.p1 as f64 * cal[0]).clamp(0.0, 0.99);
            let p1 = (c1.p1 as f64 * cal[1]).clamp(0.0, 0.99);

            // Tree mode 1: RootSplit [t0, d1a, d2a, d1b]
            if c0.p2 >= 0.20 && (c0.p1 + c0.p2) >= 0.74 && c0.tok2 != c0.tok1 {
                let p0_alt = (c0.p2 as f64 * cal[0] * 0.92).clamp(0.0, (0.99 - p0).max(0.0));
                let e_root = 1.0 + p0 + p0 * p1 + p0_alt;
                let tps_root = e_root / (draft_ms + tree_ms);
                if tps_root > best_tps {
                    best_tps = tps_root;
                    best_plan = crate::mtp::SpecPlan::RootSplit(c0.tok1, c1.tok1, c0.tok2);
                }
            }

            // Tree mode 2: Depth1Split [t0, d1a, d2a, d2b]
            if c1.p2 >= 0.20 && (c1.p1 + c1.p2) >= 0.74 && c1.tok2 != c1.tok1 {
                let p1_alt = (c1.p2 as f64 * cal[1] * 0.88).clamp(0.0, (0.99 - p1).max(0.0));
                let e_d1 = 1.0 + p0 + p0 * (p1 + p1_alt);
                let tps_d1 = e_d1 / (draft_ms + tree_ms);
                if tps_d1 > best_tps {
                    best_plan = crate::mtp::SpecPlan::Depth1Split(c0.tok1, c1.tok1, c1.tok2);
                }
            }
        }
        best_plan
    }

    /// Full 100% lossless Tier-1 N-gram + MTP 2-branch speculative tree greedy decode loop!
    pub fn generate_speculative_greedy(
        &mut self,
        prompt_tokens: &[u32],
        first_tok: u32,
        max_gen: usize,
        eos_ids: &[u32],
    ) -> Result<(Vec<u32>, f64, f64, usize, usize), String> {
        let mut out = vec![first_tok];
        if max_gen <= 1 || eos_ids.contains(&first_tok) {
            return Ok((out, 0.0, 0.0, 0, 0));
        }
        let mut drafter = crate::speculate::RequestDrafter::new(prompt_tokens);
        let session_bank = crate::speculate::SessionNgramBank::new();
        drafter.push_token(first_tok);
        let mut draft_buf: Vec<u32> = Vec::with_capacity(4);
        let mut cur = first_tok;
        let mut draft_ms_tot = 0.0f64;
        let mut verify_ms_tot = 0.0f64;
        let mut drafted_tot = 0usize;
        let mut accepted_tot = 0usize;
        const MIN_CONT: [f32; 5] = [0.22, 0.16, 0.14, 0.12, 0.10];

        while out.len() < max_gen {
            let rem = max_gen - out.len();
            let room = self.max_seq.saturating_sub(self.pos as usize + 1);
            let max_k = rem.saturating_sub(1).min(4).min(room);
            if max_k == 0 {
                let tv = Instant::now();
                let (nt, _) = self.step_decode(cur)?;
                verify_ms_tot += tv.elapsed().as_secs_f64() * 1000.0;
                out.push(nt);
                drafter.push_token(nt);
                cur = nt;
                if eos_ids.contains(&cur) {
                    break;
                }
                continue;
            }

            // Tier-1 0.00ms N-gram self-speculation first, falling back to Official Qwen4 MTP neural drafter!
            let k_ng = drafter.propose(&session_bank, max_k, self.mtp.is_some(), eos_ids, &mut draft_buf);
            let mut tree_mode = 0u32;
            let (k_use, used_mtp) = if k_ng > 0 {
                (k_ng, false)
            } else if self.mtp.is_some() {
                let td = Instant::now();
                let cands = self.mtp_draft_chain(cur, max_k, &MIN_CONT)?;
                let d_ms = td.elapsed().as_secs_f64() * 1000.0;
                draft_ms_tot += d_ms;

                match self.pick_spec_plan(&cands, d_ms, max_k) {
                    crate::mtp::SpecPlan::Abort => {
                        let tv = Instant::now();
                        let (nt, _) = self.step_decode_inner(cur, false)?;
                        verify_ms_tot += tv.elapsed().as_secs_f64() * 1000.0;
                        out.push(nt);
                        drafter.push_token(nt);
                        cur = nt;
                        if eos_ids.contains(&cur) {
                            break;
                        }
                        continue;
                    }
                    crate::mtp::SpecPlan::Linear(k_m) => {
                        draft_buf.clear();
                        for i in 0..k_m {
                            draft_buf.push(cands[i].tok1);
                        }
                        (k_m, true)
                    }
                    crate::mtp::SpecPlan::RootSplit(d1a, d2a, d1b) => {
                        draft_buf.clear();
                        draft_buf.extend_from_slice(&[d1a, d2a, d1b]);
                        tree_mode = 1;
                        (3, true)
                    }
                    crate::mtp::SpecPlan::Depth1Split(d1a, d2a, d2b) => {
                        draft_buf.clear();
                        draft_buf.extend_from_slice(&[d1a, d2a, d2b]);
                        tree_mode = 2;
                        (3, true)
                    }
                }
            } else {
                let tv = Instant::now();
                let (nt, _) = self.step_decode(cur)?;
                verify_ms_tot += tv.elapsed().as_secs_f64() * 1000.0;
                out.push(nt);
                drafter.push_token(nt);
                cur = nt;
                if eos_ids.contains(&cur) {
                    break;
                }
                continue;
            };

            let mut batch = Vec::with_capacity(k_use + 1);
            batch.push(cur);
            batch.extend_from_slice(&draft_buf[..k_use]);
            drafted_tot += k_use;

            let tv = Instant::now();
            let (preds, _) = self.verify_spec_tree(&batch, tree_mode)?;
            let mut path_slots: Vec<usize> = Vec::with_capacity(5);
            path_slots.push(0);
            let mut emitted: Vec<u32> = Vec::with_capacity(5);
            if tree_mode == 0 {
                let mut n_acc = 0usize;
                while n_acc < k_use && preds[n_acc] == batch[n_acc + 1] {
                    emitted.push(preds[n_acc]);
                    n_acc += 1;
                    path_slots.push(n_acc);
                }
                emitted.push(preds[n_acc]);
            } else if tree_mode == 1 {
                // RootSplit: [t0, d1a, d2a, d1b]
                if preds[0] == batch[1] {
                    emitted.push(preds[0]);
                    path_slots.push(1);
                    if preds[1] == batch[2] {
                        emitted.push(preds[1]);
                        path_slots.push(2);
                        emitted.push(preds[2]);
                    } else {
                        emitted.push(preds[1]);
                    }
                } else if preds[0] == batch[3] {
                    emitted.push(preds[0]);
                    path_slots.push(3);
                    emitted.push(preds[3]);
                } else {
                    emitted.push(preds[0]);
                }
            } else {
                // Depth1Split: [t0, d1a, d2a, d2b]
                if preds[0] == batch[1] {
                    emitted.push(preds[0]);
                    path_slots.push(1);
                    if preds[1] == batch[2] {
                        emitted.push(preds[1]);
                        path_slots.push(2);
                        emitted.push(preds[2]);
                    } else if preds[1] == batch[3] {
                        emitted.push(preds[1]);
                        path_slots.push(3);
                        emitted.push(preds[3]);
                    } else {
                        emitted.push(preds[1]);
                    }
                } else {
                    emitted.push(preds[0]);
                }
            }

            let n_acc = path_slots.len() - 1;
            self.commit_spec_path(&batch, tree_mode, &path_slots, used_mtp)?;
            verify_ms_tot += tv.elapsed().as_secs_f64() * 1000.0;
            accepted_tot += n_acc;
            if !used_mtp {
                drafter.record_outcome(k_use, n_acc);
            }

            let mut hit_eos = false;
            for emit in emitted {
                if out.len() < max_gen {
                    out.push(emit);
                    drafter.push_token(emit);
                    cur = emit;
                    if eos_ids.contains(&emit) {
                        hit_eos = true;
                        break;
                    }
                }
            }
            if hit_eos {
                break;
            }
        }
        Ok((out, draft_ms_tot, verify_ms_tot, drafted_tot, accepted_tot))
    }

    /// Stage-by-stage GPU timing X-ray for `qwen4_persistent_step` + `lm_head`.
    pub fn xray_qwen4(&mut self) -> Result<(), String> {
        // Ensure PLE cache is warm
        if let Some(ref pr) = self.ple_reader {
            pr.warm_page_cache();
        }
        self.reset_state();
        let _ = self.step_decode(760)?;
        let _ = self.step_decode(1156)?;

        let dispatch_tgs = (self.ctx.persistent_tgs & !3).max(16);
        let run_masked = |eng: &mut Self, mask: u32, run_lm: bool, iters: usize| -> Result<f64, String> {
            let mut sum_ms = 0.0f64;
            for _ in 0..iters {
                unsafe {
                    std::ptr::write_bytes(eng.sc.grid_bar.contents().as_ptr() as *mut u8, 0, 256);
                }
                buf_slice_mut::<Qwen4RunArgs>(&eng.sc.run_args, 1)[0] = Qwen4RunArgs {
                    token_id: 760,
                    pos: eng.pos,
                    max_seq: eng.max_seq as u32,
                    num_layers: eng.exec_layers.len() as u32,
                    eps: eng.cfg.rms_norm_eps,
                    stage_mask: mask,
                    has_loop: if eng.loop_rt.is_some() { 1 } else { 0 },
                    vocab_size: eng.cfg.vocab_size as u32,
                    cd_mask: 1,
                    echolock_tau_sr: 0.0,
                    echolock_pass1_end: 0,
                    echolock_coda_start: 0,
                    echolock_core_len: 0,
                    df_tap_layers: [u32::MAX; 5],
                    _pad4: 0,
                    _pad5: 0,
                };
                let t0 = Instant::now();
                let cb = eng.ctx.new_command_buffer4()?;
                let enc = cb.computeCommandEncoder().ok_or("xray enc")?;
                if mask != 0 {
                    if let Some(ref lrt) = eng.loop_rt {
                        enc.setComputePipelineState(&eng.p_persistent_loop);
                        eng.ctx.bind_buf(&lrt.state_b1_desc, 0, 4);
                    } else {
                        enc.setComputePipelineState(&eng.p_persistent);
                        eng.ctx.bind_buf(&eng.dummy_loop_desc, 0, 4);
                    }
                    eng.ctx.bind_buf(&eng.sc.layer_descs, 0, 0);
                    eng.ctx.bind_buf(&eng.sc.scratch_desc, 0, 1);
                    eng.ctx.bind_buf(&eng.sc.grid_bar, 0, 2);
                    eng.ctx.bind_buf(&eng.sc.run_args, 0, 3);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dispatch_tgs, 1, 1), mtl_size(256, 1, 1));
                    if run_lm {
                        eng.ctx.barrier_dispatch(&enc);
                    }
                }
                if run_lm {
                    enc.setComputePipelineState(&eng.p_lm_head);
                    eng.ctx.bind_addr(eng.weights.lm_head.packed, 0);
                    eng.ctx.bind_buf(&eng.sc.final_scaled, 0, 1);
                    eng.ctx.bind_buf(&eng.sc.final_gsum, 0, 2);
                    eng.ctx.bind_buf(&eng.sc.logits, 0, 3);
                    eng.ctx.bind_buf(&eng.sc.part_val, 0, 4);
                    eng.ctx.bind_buf(&eng.sc.part_idx, 0, 5);
                    eng.ctx.bind_buf(&eng.sc.lm_args, 0, 6);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
                    eng.ctx.barrier_dispatch(&enc);
                    enc.setComputePipelineState(&eng.p_argmax);
                    eng.ctx.bind_buf(&eng.sc.part_val, 0, 0);
                    eng.ctx.bind_buf(&eng.sc.part_idx, 0, 1);
                    eng.ctx.bind_buf(&eng.sc.out_val, 0, 2);
                    eng.ctx.bind_buf(&eng.sc.out_idx, 0, 3);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
                }
                enc.endEncoding();
                eng.ctx.submit_and_wait4(&cb)?;
                sum_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(sum_ms / iters as f64)
        };

        // Warmup
        let _ = run_masked(self, 0xFF, true, 5)?;
        let full_ms = run_masked(self, 0xFF, true, 20)?;
        let no_lm = run_masked(self, 0xFF, false, 20)?;
        let stages: [(&str, u32); 8] = [
            ("PLE (L1)", 1),
            ("81x Hyper-Connections", 2),
            ("Stage A (in_proj)", 4),
            ("Stage B (DeltaNet/FA)", 8),
            ("Stage C (out_proj)", 16),
            ("Stage D+E (Router+Top8)", 32),
            ("Stage F (MoE Gate+Up)", 64),
            ("Stage G (MoE Down)", 128),
        ];
        println!("=== Qwen4-35B-A3B B=1 Persistent X-Ray (tgs={dispatch_tgs}) ===");
        println!("  Full step (40L + LM head): {:.2} ms ({:.2} tok/s)", full_ms, 1000.0 / full_ms);
        println!("  LM head + argmax         : {:.2} ms", full_ms - no_lm);
        for (name, bit) in stages {
            let without = run_masked(self, 0xFF & !bit, false, 15)?;
            let solo = run_masked(self, bit, false, 15)?;
            println!("  {:<25}: delta={:5.2} ms | solo={:5.2} ms", name, (no_lm - without).max(0.0), solo);
        }

        // B=4 Persistent Speculative Verifier X-Ray!
        let run_spec_masked = |eng: &mut Self, b: usize, mask: u32, run_lm: bool, iters: usize| -> Result<f64, String> {
            let mut sum_ms = 0.0f64;
            for _ in 0..iters {
                unsafe {
                    std::ptr::write_bytes(eng.sc.grid_bar.contents().as_ptr() as *mut u8, 0, 256);
                }
                buf_slice_mut::<Qwen4SpecRunArgs>(&eng.spec.run_args, 1)[0] = Qwen4SpecRunArgs {
                    tokens: [760, 1156, 6587, 264, 61446, 760, 1156, 6587],
                    b: b as u32,
                    pos0: eng.pos,
                    max_seq: eng.max_seq as u32,
                    num_layers: eng.exec_layers.len() as u32,
                    eps: eng.cfg.rms_norm_eps,
                    max_blocks: eng.spec.max_blocks as u32,
                    stage_mask: mask,
                    cd_mask: 0xFF,
                    tree_mode: 0,
                    df_tap_layers: [u32::MAX; 5],
                    multi_groups_packed: 0,
                    num_multi_groups: 0,
                    rope_delta: 0,
                };
                buf_slice_mut::<Q4SpecLmArgs>(&eng.spec.lm_args, 1)[0] = Q4SpecLmArgs {
                    vocab_size: eng.cfg.vocab_size as u32,
                    b: b as u32,
                };
                let t0 = Instant::now();
                let cb = eng.ctx.new_command_buffer4()?;
                let enc = cb.computeCommandEncoder().ok_or("spec xray enc")?;
                if mask != 0 {
                    if let Some(ref lrt) = eng.loop_rt {
                        enc.setComputePipelineState(&eng.p_spec_verify_loop);
                        eng.ctx.bind_buf(&lrt.state_spec_desc, 0, 5);
                        eng.ctx.bind_buf(&eng.sc.layer_descs, 0, 0);
                        eng.ctx.bind_buf(&eng.spec.scratch_desc, 0, 1);
                        eng.ctx.bind_buf(&eng.sc.grid_bar, 0, 2);
                        eng.ctx.bind_buf(&eng.spec.run_args, 0, 3);
                        eng.ctx.bind_buf(&eng.spec.multi_slot_meta, 0, 4);
                        enc.setArgumentTable(Some(&eng.ctx.arg_table));
                        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dispatch_tgs, 1, 1), mtl_size(256, 1, 1));
                    } else {
                        eng.encode_spec_fast(&enc, b, eng.pos, mask);
                    }
                    if run_lm {
                        eng.ctx.barrier_dispatch(&enc);
                    }
                }
                if run_lm {
                    enc.setComputePipelineState(&eng.p_spec_lm_head);
                    eng.ctx.bind_addr(eng.weights.lm_head.packed, 0);
                    eng.ctx.bind_buf(&eng.spec.final_half, 0, 1);
                    eng.ctx.bind_buf(&eng.spec.final_gsum, 0, 2);
                    eng.ctx.bind_buf(&eng.spec.logits, 0, 3);
                    eng.ctx.bind_buf(&eng.spec.part_val, 0, 4);
                    eng.ctx.bind_buf(&eng.spec.part_idx, 0, 5);
                    eng.ctx.bind_buf(&eng.spec.lm_args, 0, 6);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(256, 1, 1));
                    eng.ctx.barrier_dispatch(&enc);
                    enc.setComputePipelineState(&eng.p_spec_argmax_final);
                    eng.ctx.bind_buf(&eng.spec.part_val, 0, 0);
                    eng.ctx.bind_buf(&eng.spec.part_idx, 0, 1);
                    eng.ctx.bind_buf(&eng.spec.out_id, 0, 2);
                    eng.ctx.bind_buf(&eng.spec.out_val, 0, 3);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, b, 1), mtl_size(256, 1, 1));
                }
                enc.endEncoding();
                eng.ctx.submit_and_wait4(&cb)?;
                sum_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(sum_ms / iters as f64)
        };
        for spec_b in [4usize, 8usize] {
            let _ = run_spec_masked(self, spec_b, 0x1FF, true, 3)?;
            let s_full = run_spec_masked(self, spec_b, 0x1FF, true, 12)?;
            let s_nolm = run_spec_masked(self, spec_b, 0x1FF, false, 12)?;
            let s_lm_solo = run_spec_masked(self, spec_b, 0, true, 15)?;
            let s_stages: [(&str, u32); 9] = [
                ("PLE (L1)", 1),
                ("81x Hyper-Connections", 2),
                ("Stage A (in_proj)", 4),
                ("Stage B (DeltaNet/FA)", 8),
                ("Stage C (out_proj)", 16),
                ("Stage D+E (Router+Dedup)", 32),
                ("Stage F (MoE Gate+Up)", 64),
                ("Stage G (MoE Down)", 128),
                ("Stage H (MoE Reduce)", 256),
            ];
            println!(
                "=== Qwen4-35B-A3B B={spec_b} Hybrid MMA+Sparse Spec Verifier X-Ray ==="
            );
            println!("  Full B={spec_b} (40L + LM head) : {:.2} ms", s_full);
            println!(
                "  LM head + argmax (B={spec_b})   : delta={:.2} ms | solo={:.2} ms",
                (s_full - s_nolm).max(0.0),
                s_lm_solo
            );
            for (name, bit) in s_stages {
                let without = run_spec_masked(self, spec_b, 0x1FF & !bit, false, 10)?;
                let solo = run_spec_masked(self, spec_b, bit, false, 10)?;
                println!(
                    "  {:<25}: delta={:5.2} ms | solo={:5.2} ms",
                    name,
                    (s_nolm - without).max(0.0),
                    solo
                );
            }
        }
        Ok(())
    }

    /// Run parity verification against `mlx_reference.json` (if present) and benchmark Qwen4!
    pub fn bench_qwen4(&mut self, model_dir: &Path, ref_json: Option<&Path>) -> Result<(), String> {
        println!(
            "=== sinter Qwen4-35B-A3B Native Metal 4 Benchmark ===\n\
             Config: {} (loop T={}, {} exec layers)\n\
             Loaded GPU backbone: {:.2} GB in {:.2}s (PLE n-gram tables zero-copy mmap'd — ~12 GB RAM saved!)\n\
             Persistent kernel: max_threads={} persistent_tgs={}",
            self.cfg.summary_line(),
            self.loop_depth(),
            self.exec_layers.len(),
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

            // 3b. Official Qwen4 MTP Speculative Verify Timing (B=2..5) + 100% Lossless Parity vs B=1!
            if self.mtp.is_some() {
                if let Some(ref pr) = self.ple_reader {
                    pr.warm_page_cache();
                }
                // Measure exact B=2..5 persistent verify latency (ms)
                print!("  [SPEC VERIFY TIMING]");
                for b_try in 2..=5usize {
                    self.reset_state();
                    let _ = self.prefill_tokens(&prompt_ids, true)?;
                    let dummy: Vec<u32> = (0..b_try).map(|i| 760 + i as u32).collect();
                    let _ = self.verify_spec_batch(&dummy)?;
                    let tv = Instant::now();
                    let iters = 8usize;
                    for _ in 0..iters {
                        let _ = self.verify_spec_batch(&dummy)?;
                    }
                    let ms = tv.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    print!(" B{}={:.2}ms", b_try, ms);
                }
                println!();

                // End-to-end 64-tok lossless speculative parity vs pure B=1 decode (`got`)!
                self.reset_state();
                let dv = self.prepare_mtp_dvocab(&prompt_ids, &[]);
                let (t0_tok, _) = self.prefill_tokens(&prompt_ids, true)?;
                let t_spec = Instant::now();
                let (spec_out, d_ms, v_ms, drafted, accepted) =
                    self.generate_speculative_greedy(&prompt_ids, t0_tok, ref_gen.len(), &[])?;
                let spec_s = t_spec.elapsed().as_secs_f64();
                let b1_exact = spec_out == got;
                let first_diff_b1 = spec_out.iter().zip(got.iter()).position(|(a, b)| a != b);
                let n_gen = spec_out.len().saturating_sub(1);
                println!(
                    "  [SPEC 64-TOK PARITY] dvocab={:?} | lossless_vs_b1={} (first_diff={:?}) | speed={:.2} tok/s (draft={:.1}ms verify={:.1}ms acc={}/{}={:.1}%)",
                    dv,
                    b1_exact,
                    first_diff_b1,
                    n_gen as f64 / spec_s,
                    d_ms,
                    v_ms,
                    accepted,
                    drafted,
                    if drafted > 0 { 100.0 * accepted as f64 / drafted as f64 } else { 0.0 },
                );
                if !b1_exact {
                    println!("    b1[..16]   = {:?}", &got[..got.len().min(16)]);
                    println!("    spec[..16] = {:?}", &spec_out[..spec_out.len().min(16)]);
                }
            }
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
        if self.max_seq >= 1024 {
            let prompt512: Vec<u32> = (0..512).map(|i| 100 + (i % 64) as u32).collect();
            self.reset_state();
            let t512 = Instant::now();
            let _ = self.prefill_tokens(&prompt512, true)?;
            let s512 = t512.elapsed().as_secs_f64();

            let prompt1024: Vec<u32> = (0..1024).map(|i| 100 + (i % 64) as u32).collect();
            self.reset_state();
            let t1024 = Instant::now();
            let _ = self.prefill_tokens(&prompt1024, true)?;
            let s1024 = t1024.elapsed().as_secs_f64();
            println!(
                "  [PREFILL] pp512={:.1} tok/s ({:.1}ms) | pp1024={:.1} tok/s ({:.1}ms)",
                512.0 / s512,
                s512 * 1000.0,
                1024.0 / s1024,
                s1024 * 1000.0,
            );
        }
        let (el_h, el_t) = self.echolock_stats();
        if el_t > 0 {
            println!(
                "  [ECHOLOCK] halted {}/{} ({:.1}%) tokens at T=2",
                el_h,
                el_t,
                100.0 * el_h as f64 / el_t as f64
            );
        }

        // 5. 4-Workload Real-World Speculative Benchmark (Prose, Math, Code, JSON — 128 tokens each!)
        if self.mtp.is_some() {
            if let Ok(tok) = crate::tokenizer::QwenTokenizer::load(model_dir) {
                let workloads: [(&str, &str); 4] = [
                    ("Prose", "<|im_start|>user\nExplain how modern memory hierarchies work in Apple Silicon GPUs in clear technical detail.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
                    ("Math", "<|im_start|>user\nSolve step by step: Find all positive integers n such that n^2 + 3n + 1 is a perfect square, and prove there are no others.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
                    ("Code", "<|im_start|>user\nWrite a clean, idiomatic Rust implementation of an LRU cache using HashMap and a doubly-linked index arena with get and put methods.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
                    ("JSON", "<|im_start|>user\nReturn a valid JSON array of 6 European capital cities with keys name, country, population_millions, and founded_year. Output ONLY JSON.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
                ];
                let eos = self.cfg.eos_token_ids.clone();
                let mut total_toks = 0usize;
                let mut total_secs = 0.0f64;
                println!("  === Qwen4-35B-A3B 4-Workload MTP Speculative Suite (128 tok/workload, 65K dvocab) ===");
                for (name, prompt) in workloads {
                    let pids = tok.encode(prompt)?;
                    self.reset_state();
                    let _ = self.prepare_mtp_dvocab(&pids, &eos);
                    let (t0_tok, _) = self.prefill_tokens(&pids, true)?;
                    let tw = Instant::now();
                    let (gen_ids, d_ms, v_ms, drafted, accepted) = self.generate_speculative_greedy(&pids, t0_tok, 128, &eos)?;
                    let dt = tw.elapsed().as_secs_f64();
                    let n_gen = gen_ids.len().saturating_sub(1);
                    total_toks += n_gen;
                    total_secs += dt;
                    println!(
                        "    {:<6}: {:6.2} tok/s ({:3} tok in {:6.1}ms | draft={:5.1}ms verify={:6.1}ms | acc={:3}/{:3}={:4.1}%)",
                        name,
                        n_gen as f64 / dt,
                        n_gen,
                        dt * 1000.0,
                        d_ms,
                        v_ms,
                        accepted,
                        drafted,
                        if drafted > 0 { 100.0 * accepted as f64 / drafted as f64 } else { 0.0 },
                    );
                }
                println!(
                    "    COMBINED: {:.2} tok/s ({} tokens in {:.2}s)",
                    total_toks as f64 / total_secs,
                    total_toks,
                    total_secs
                );
            }
        }
        // 5b. 4-Workload Real-World DFlash2 Block-Diffusion Speculative Suite + Exact B=1 Parity!
        if self.dflash2.is_some() {
            if let Ok(tok) = crate::tokenizer::QwenTokenizer::load(model_dir) {
                let workloads: [(&str, &str); 4] = [
                    ("Prose", "<|im_start|>user\nExplain how modern memory hierarchies work in Apple Silicon GPUs in clear technical detail.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
                    ("Math", "<|im_start|>user\nSolve step by step: Find all positive integers n such that n^2 + 3n + 1 is a perfect square, and prove there are no others.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
                    ("Code", "<|im_start|>user\nWrite a clean, idiomatic Rust implementation of an LRU cache using HashMap and a doubly-linked index arena with get and put methods.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
                    ("JSON", "<|im_start|>user\nReturn a valid JSON array of 6 European capital cities with keys name, country, population_millions, and founded_year. Output ONLY JSON.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
                ];
                let eos = self.cfg.eos_token_ids.clone();

                // First: exact B=8 verify_spec_tree logit parity vs B=1 greedy + 32-tok generation parity!
                let parity_pids = tok.encode(workloads[2].1)?;
                self.reset_state();
                let (b1_first, _) = self.prefill_tokens(&parity_pids, true)?;
                let mut b1_ids = vec![b1_first];
                let mut b1_logits8: Vec<Vec<f32>> = Vec::new();
                let mut cur_b1 = b1_first;
                for step_i in 1..32 {
                    let (nt, _) = self.step_decode(cur_b1)?;
                    if step_i <= 8 {
                        b1_logits8.push(self.logits_slice().to_vec());
                    }
                    b1_ids.push(nt);
                    if eos.contains(&nt) {
                        break;
                    }
                    cur_b1 = nt;
                }

                // Check direct B=8 verify_spec_tree max logit diff against B=1!
                self.reset_state();
                let _ = self.prefill_tokens(&parity_pids, true)?;
                let (v8_ids, _) = self.verify_spec_tree(&b1_ids[..8], 0)?;
                let mut max_logit_diff = 0.0f32;
                let mut v8_exact = 0usize;
                for bi in 0..8 {
                    let vl = self.batch_logits_slice(bi);
                    let diff = vl.iter().zip(b1_logits8[bi].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    if diff > max_logit_diff { max_logit_diff = diff; }
                    if v8_ids[bi] == b1_ids[bi + 1] { v8_exact += 1; }
                }
                println!(
                    "  [B=8 VERIFY PARITY] 8/8 argmax match: {}/8 | max_logit_diff vs B=1: {:.5}",
                    v8_exact, max_logit_diff
                );

                self.reset_state();
                let (df_first, _) = self.prefill_tokens(&parity_pids, true)?;
                let parity_vlim = Some(choose_mtp_vocab_limit(&parity_pids, self.cfg.vocab_size));
                let (df_ids, _, _, _, df_steps, df_acc, _df_lkp) =
                    self.generate_dflash2_greedy(&parity_pids, df_first, 32, &eos, parity_vlim)?;
                let first_diff = b1_ids.iter().zip(df_ids.iter()).position(|(a, b)| a != b);
                println!(
                    "  [DFLASH2 PARITY] 32-tok vs B=1 greedy: {} (first_diff={:?}, steps={}, acc={}, AL={:.2})",
                    if first_diff.is_none() && b1_ids.len() == df_ids.len() { "EXACT MATCH (100% lossless)" } else { "DIFF" },
                    first_diff,
                    df_steps,
                    df_acc,
                    if df_steps > 0 { (df_ids.len() - 1) as f64 / df_steps as f64 } else { 0.0 },
                );
                if let Some(di) = first_diff {
                    println!("    b1[{}..]: {:?}", di.saturating_sub(2), &b1_ids[di.saturating_sub(2)..b1_ids.len().min(di + 6)]);
                    println!("    df[{}..]: {:?}", di.saturating_sub(2), &df_ids[di.saturating_sub(2)..df_ids.len().min(di + 6)]);
                }

                let mut total_toks = 0usize;
                let mut total_steps = 0usize;
                let mut total_secs = 0.0f64;
                let head_label = if self.dflash2.as_ref().map(|d| d.full_head).unwrap_or(false) {
                    "full-248k"
                } else {
                    "65k+512supp"
                };
                println!("  === Qwen4-35B-A3B 4-Workload Adaptive DFlash2+Lookup Speculative Suite (128 tok/workload, B=2..8, head={head_label}) ===");
                for (name, prompt) in workloads {
                    let pids = tok.encode(prompt)?;
                    let vlim = Some(choose_mtp_vocab_limit(&pids, self.cfg.vocab_size));
                    self.reset_state();
                    let (t0_tok, _) = self.prefill_tokens(&pids, true)?;
                    let tw = Instant::now();
                    let (gen_ids, d_ms, v_ms, c_ms, steps, accepted, lkp_steps) =
                        self.generate_dflash2_greedy(&pids, t0_tok, 128, &eos, vlim)?;
                    let dt = tw.elapsed().as_secs_f64();
                    let n_gen = gen_ids.len().saturating_sub(1);
                    total_toks += n_gen;
                    total_steps += steps;
                    total_secs += dt;
                    let al = if steps > 0 { n_gen as f64 / steps as f64 } else { 0.0 };
                    println!(
                        "    {:<6}: {:6.2} tok/s ({:3} tok in {:6.1}ms | steps={:2} lkp={:2} AL={:.2} | draft={:5.1}ms verify={:6.1}ms commit={:4.1}ms | acc={:3})",
                        name,
                        n_gen as f64 / dt,
                        n_gen,
                        dt * 1000.0,
                        steps,
                        lkp_steps,
                        al,
                        d_ms,
                        v_ms,
                        c_ms,
                        accepted,
                    );
                }
                println!(
                    "    COMBINED: {:.2} tok/s ({} tokens in {:.2}s | mean AL={:.2})",
                    total_toks as f64 / total_secs,
                    total_toks,
                    total_secs,
                    if total_steps > 0 { total_toks as f64 / total_steps as f64 } else { 0.0 }
                );

                // 5th standalone benchmark: realistic Code-Edit / Refactor workload exercising Cost-Model Prompt Lookup + DFlash2!
                let edit_prompt = "<|im_start|>user\nUpdate the following Rust struct and impl to add a `pub retry_limit: u32` field (default 3) and output the full updated code block verbatim with no extra commentary:\n\n```rust\n#[derive(Clone, Debug)]\npub struct WorkerConfig {\n    pub host: String,\n    pub port: u16,\n    pub max_batch: usize,\n    pub timeout_ms: u64,\n    pub enable_cache: bool,\n}\n\nimpl WorkerConfig {\n    pub fn local_default() -> Self {\n        Self {\n            host: \"127.0.0.1\".to_string(),\n            port: 8089,\n            max_batch: 8,\n            timeout_ms: 30_000,\n            enable_cache: true,\n        }\n    }\n\n    pub fn endpoint(&self) -> String {\n        format!(\"http://{}:{}\", self.host, self.port)\n    }\n}\n```<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
                let edit_pids = tok.encode(edit_prompt)?;
                let edit_vlim = Some(choose_mtp_vocab_limit(&edit_pids, self.cfg.vocab_size));
                self.reset_state();
                let (e0_tok, _) = self.prefill_tokens(&edit_pids, true)?;
                let te = Instant::now();
                let (e_ids, ed_ms, ev_ms, ec_ms, e_steps, e_acc, e_lkp) =
                    self.generate_dflash2_greedy(&edit_pids, e0_tok, 128, &eos, edit_vlim)?;
                let edt = te.elapsed().as_secs_f64();
                let e_gen = e_ids.len().saturating_sub(1);
                println!(
                    "    CodeEdit (Hybrid Lookup+DF2): {:6.2} tok/s ({:3} tok in {:6.1}ms | steps={:2} lkp={:2} AL={:.2} | draft={:5.1}ms verify={:6.1}ms commit={:4.1}ms | acc={:3})",
                    e_gen as f64 / edt,
                    e_gen,
                    edt * 1000.0,
                    e_steps,
                    e_lkp,
                    if e_steps > 0 { e_gen as f64 / e_steps as f64 } else { 0.0 },
                    ed_ms,
                    ev_ms,
                    ec_ms,
                    e_acc,
                );
            }
        }
        Ok(())
    }

    pub fn generate_dflash2_greedy(
        &mut self,
        prompt_tokens: &[u32],
        first_tok: u32,
        max_new: usize,
        eos_ids: &[u32],
        vocab_limit: Option<u32>,
    ) -> Result<(Vec<u32>, f64, f64, f64, usize, usize, usize), String> {
        let mut out = Vec::with_capacity(max_new);
        out.push(first_tok);
        if eos_ids.contains(&first_tok) || max_new <= 1 {
            return Ok((out, 0.0, 0.0, 0.0, 0, 0, 0));
        }
        let _ = self.prepare_dflash2_vocab_slot(0, prompt_tokens, eos_ids);
        self.observe_dflash2_tokens_slot(0, &[first_tok]);
        let max_d = self
            .dflash2
            .as_ref()
            .map(|d| d.cfg.block_size.saturating_sub(1))
            .unwrap_or(0)
            .min(QWEN4_MAX_SPEC_B - 1);
        let mut cur = first_tok;
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;
        let mut commit_ms = 0.0f64;
        let mut steps = 0usize;
        let mut total_accepted = 0usize;
        let mut lookup_steps = 0usize;
        let mut ctrl = Dflash2AdaptiveController::for_device(&self.ctx.profile);
        let mut lkp = crate::speculate::PromptLookup::new(prompt_tokens);
        lkp.push_token(first_tok);
        let mut lkp_buf: Vec<u32> = Vec::with_capacity(7);
        let disable_lookup = std::env::var("SINTER_NO_PROMPT_LOOKUP").ok().as_deref() == Some("1");
        let mut prefetched_df: Option<(Vec<u32>, Vec<f32>, f64)> = None;
        let mut prefetched_lkp: Option<Vec<u32>> = None;

        while out.len() < max_new {
            let rem = max_new - out.len();
            let room = self.max_seq.saturating_sub(self.pos as usize + 1);
            let k = rem.saturating_sub(1).min(room).min(max_d);
            if k == 0 {
                prefetched_df = None;
                prefetched_lkp = None;
                let tv = Instant::now();
                let (nt, _) = self.step_decode(cur)?;
                verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                steps += 1;
                out.push(nt);
                lkp.push_token(nt);
                self.observe_dflash2_tokens_slot(0, &[nt]);
                if eos_ids.contains(&nt) {
                    break;
                }
                cur = nt;
                continue;
            }

            let (drafts, confs_opt, step_d_ms, k_use) = if let Some(lkp_toks) = prefetched_lkp.take() {
                lookup_steps += 1;
                let ku = k.min(lkp_toks.len());
                (lkp_toks, None, 0.0f64, ku)
            } else if let Some((df_drafts, confs, sd_ms)) = prefetched_df.take() {
                let k_lim = k.min(df_drafts.len());
                let ku = ctrl.choose_k(&confs[..k_lim], k_lim);
                (df_drafts, Some(confs), sd_ms, ku)
            } else {
                // Step 0 (or non-prefetched): arbitrate Prompt Lookup vs DFlash2
                let (lkp_k, lkp_prob, lkp_conf) = if disable_lookup {
                    (0, 0.0, false)
                } else {
                    lkp.propose(k, eos_ids, &mut lkp_buf)
                };
                if let Some(ku) = ctrl.choose_lookup_k(lkp_prob, lkp_k, lkp_conf) {
                    lookup_steps += 1;
                    (lkp_buf[..ku].to_vec(), None, 0.0f64, ku)
                } else {
                    let td = Instant::now();
                    let (df_drafts, confs) = self.dflash2_draft_with_conf(cur, vocab_limit)?;
                    let sd_ms = td.elapsed().as_secs_f64() * 1000.0;
                    draft_ms += sd_ms;
                    let k_lim = k.min(df_drafts.len());
                    let ku = ctrl.choose_k(&confs[..k_lim], k_lim);
                    (df_drafts, Some(confs), sd_ms, ku)
                }
            };

            let mut batch = Vec::with_capacity(1 + k_use);
            batch.push(cur);
            batch.extend_from_slice(&drafts[..k_use]);

            let tv = Instant::now();
            let (argmax_ids, _) = self.verify_spec_tree(&batch, 0)?;
            let step_v_ms = tv.elapsed().as_secs_f64() * 1000.0;
            verify_ms += step_v_ms;
            steps += 1;

            let mut n_acc = 0usize;
            while n_acc < k_use && argmax_ids[n_acc] == drafts[n_acc] {
                n_acc += 1;
            }
            let bonus = argmax_ids[n_acc];
            let path: Vec<usize> = (0..=n_acc).collect();
            total_accepted += n_acc;

            // Update output + lookup + vocab supplement BEFORE commit so we can fuse commit + next draft into 1 CB!
            let mut step_emitted: Vec<u32> = Vec::with_capacity(n_acc + 1);
            let mut hit_eos = false;
            for i in 0..n_acc {
                let t = drafts[i];
                out.push(t);
                step_emitted.push(t);
                if eos_ids.contains(&t) || out.len() >= max_new {
                    hit_eos = true;
                    break;
                }
            }
            if !hit_eos && out.len() < max_new {
                out.push(bonus);
                step_emitted.push(bonus);
                if eos_ids.contains(&bonus) {
                    hit_eos = true;
                }
            }
            lkp.observe(&step_emitted);
            lkp.push_slice(&step_emitted);
            self.observe_dflash2_tokens_slot(0, &step_emitted);

            let next_pos = self.pos as usize + path.len();
            let next_k = if hit_eos || out.len() >= max_new {
                0
            } else {
                (max_new - out.len())
                    .saturating_sub(1)
                    .min(self.max_seq.saturating_sub(next_pos + 1))
                    .min(max_d)
            };
            let mut fuse_next_dflash = false;
            if next_k > 0 {
                let (lkp_k, lkp_prob, lkp_conf) = if disable_lookup {
                    (0, 0.0, false)
                } else {
                    lkp.propose(next_k, eos_ids, &mut lkp_buf)
                };
                if let Some(ku) = ctrl.choose_lookup_k(lkp_prob, lkp_k, lkp_conf) {
                    prefetched_lkp = Some(lkp_buf[..ku].to_vec());
                } else {
                    fuse_next_dflash = true;
                }
            }

            let tc = Instant::now();
            if fuse_next_dflash {
                let (next_df, next_confs) =
                    self.commit_spec_path_and_draft_dflash2(&batch, 0, &path, bonus, vocab_limit)?;
                let fused_ms = tc.elapsed().as_secs_f64() * 1000.0;
                // Attribute fused commit+draft time cleanly between commit (~0.5ms) and next draft
                let est_c = fused_ms.min(0.55);
                let est_d = (fused_ms - est_c).max(0.1);
                commit_ms += est_c;
                draft_ms += est_d;
                if let Some(ref confs) = confs_opt {
                    ctrl.observe(k_use, n_acc, &confs[..k_use], step_d_ms, step_v_ms, est_c);
                } else {
                    ctrl.observe_lookup(k_use, step_v_ms, est_c);
                }
                prefetched_df = Some((next_df, next_confs, est_d));
            } else {
                self.commit_spec_path(&batch, 0, &path, false)?;
                let step_c_ms = tc.elapsed().as_secs_f64() * 1000.0;
                commit_ms += step_c_ms;
                if let Some(ref confs) = confs_opt {
                    ctrl.observe(k_use, n_acc, &confs[..k_use], step_d_ms, step_v_ms, step_c_ms);
                } else {
                    ctrl.observe_lookup(k_use, step_v_ms, step_c_ms);
                }
            }

            if hit_eos {
                break;
            }
            cur = bonus;
        }
        Ok((out, draft_ms, verify_ms, commit_ms, steps, total_accepted, lookup_steps))
    }
}

/// Online-calibrated expected-throughput controller for DFlash2 + Prompt Lookup speculative decoding.
/// Chooses dynamic verify width `k_use in 1..=max_k` (`B = 2..=8`) using DFlash2's per-position
/// bilinear softmax confidences and live EMA timings, and arbitrates against zero-GPU-cost
/// Prompt Lookup proposals whenever lookup expected `tok/ms` exceeds DFlash2's running throughput.
#[derive(Clone, Debug)]
pub struct Dflash2AdaptiveController {
    verify_ms: [f64; 9],
    draft_ms: f64,
    commit_ms: f64,
    conf_cal: f64,
    dflash_tok_per_ms: f64,
    max_draft_k: usize,
}

impl Dflash2AdaptiveController {
    pub fn new() -> Self {
        Self {
            // Seeded from measured M3 Ultra Qwen4-35B-A3B curve; auto-adapts via EMA on any Mac/precision!
            verify_ms: [0.0, 9.3, 14.0, 15.6, 17.0, 18.8, 20.4, 21.9, 23.3],
            draft_ms: 2.0,
            commit_ms: 0.9,
            conf_cal: 0.90,
            dflash_tok_per_ms: 0.145,
            max_draft_k: 7,
        }
    }

    /// Seed initial latency curve and maximum speculative verify width from the detected Apple Silicon
    /// `DeviceProfile` (`<= 4` on Base, `<= 6` on Pro, `<= 8` on Max/Ultra); live EMA still refines
    /// timings on every step.
    pub fn for_device(profile: &crate::device::DeviceProfile) -> Self {
        let mut ctrl = Self::new();
        let bw = (profile.estimated_bandwidth_gb_s as f64).clamp(64.0, 1200.0);
        let scale = (800.0 / bw).clamp(0.75, 10.0);
        for v in &mut ctrl.verify_ms[1..] {
            *v *= scale;
        }
        ctrl.draft_ms *= scale;
        ctrl.commit_ms *= scale.sqrt();
        ctrl.dflash_tok_per_ms /= scale;
        ctrl.max_draft_k = profile
            .recommended_dflash_max_verify_width
            .saturating_sub(1)
            .clamp(1, 7);
        ctrl
    }

    /// Decide whether a zero-GPU-draft PromptLookup proposal beats running DFlash2 this step.
    /// Returns `Some(k_use)` (`1..=avail_k`) when expected `tok/ms` beats DFlash2's EMA (or lookup is confident).
    pub fn choose_lookup_k(&self, lkp_prob: f64, avail_k: usize, confident: bool) -> Option<usize> {
        let lim = avail_k.min(self.max_draft_k);
        if lim == 0 || lkp_prob < 0.35 {
            return None;
        }
        let p = lkp_prob.clamp(0.01, 0.98);
        let mut best_k = 1usize;
        let mut best_tps = -1.0f64;
        let mut p_cum = 1.0f64;
        let mut e_tok = 1.0f64;
        for k in 1..=lim {
            p_cum *= p;
            e_tok += p_cum;
            let t_step = (self.verify_ms[k + 1] + self.commit_ms).max(1.0);
            let tps = e_tok / t_step;
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        if confident || best_tps > self.dflash_tok_per_ms {
            Some(best_k)
        } else {
            None
        }
    }

    pub fn observe_lookup(&mut self, k_use: usize, step_verify_ms: f64, step_commit_ms: f64) {
        let b = (k_use + 1).min(8);
        if step_verify_ms > 1.0 && step_verify_ms < 500.0 {
            self.verify_ms[b] = 0.75 * self.verify_ms[b] + 0.25 * step_verify_ms;
        }
        if step_commit_ms > 0.05 && step_commit_ms < 100.0 {
            self.commit_ms = 0.8 * self.commit_ms + 0.2 * step_commit_ms;
        }
    }

    pub fn choose_k(&self, confs: &[f32], max_k: usize) -> usize {
        let lim = max_k.min(confs.len()).min(self.max_draft_k);
        if lim <= 1 {
            return lim;
        }
        let mut best_k = 1usize;
        let mut best_tps = -1.0f64;
        let mut p_cum = 1.0f64;
        let mut e_tok = 1.0f64;
        for k in 1..=lim {
            let p_i = (self.conf_cal * (confs[k - 1] as f64)).clamp(0.05, 0.995);
            p_cum *= p_i;
            e_tok += p_cum;
            let t_step = (self.draft_ms + self.verify_ms[k + 1] + self.commit_ms).max(1.0);
            let tps = e_tok / t_step;
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    pub fn observe(
        &mut self,
        k_use: usize,
        n_acc: usize,
        confs: &[f32],
        step_draft_ms: f64,
        step_verify_ms: f64,
        step_commit_ms: f64,
    ) {
        let b = (k_use + 1).min(8);
        if step_draft_ms > 0.1 && step_draft_ms < 200.0 {
            self.draft_ms = 0.8 * self.draft_ms + 0.2 * step_draft_ms;
        }
        if step_verify_ms > 1.0 && step_verify_ms < 500.0 {
            self.verify_ms[b] = 0.75 * self.verify_ms[b] + 0.25 * step_verify_ms;
            // Keep monotonic smoothness across neighboring B sizes
            for j in (b + 1)..=8 {
                if self.verify_ms[j] < self.verify_ms[j - 1] + 0.8 {
                    self.verify_ms[j] = self.verify_ms[j - 1] + 1.3;
                }
            }
            for j in (2..b).rev() {
                if self.verify_ms[j] > self.verify_ms[j + 1] - 0.8 {
                    self.verify_ms[j] = (self.verify_ms[j + 1] - 1.3).max(self.verify_ms[1] + 2.0);
                }
            }
        }
        if step_commit_ms > 0.05 && step_commit_ms < 100.0 {
            self.commit_ms = 0.8 * self.commit_ms + 0.2 * step_commit_ms;
        }
        let step_total = (step_draft_ms + step_verify_ms + step_commit_ms).max(1.0);
        let step_tps = (1.0 + n_acc as f64) / step_total;
        self.dflash_tok_per_ms = 0.80 * self.dflash_tok_per_ms + 0.20 * step_tps;
        if k_use > 0 && confs.len() >= k_use {
            let mut p_cum = 1.0f64;
            let mut pred_acc = 0.0f64;
            for &c in &confs[..k_use] {
                p_cum *= (self.conf_cal * (c as f64)).clamp(0.05, 0.995);
                pred_acc += p_cum;
            }
            let ratio = ((n_acc as f64) + 0.25) / (pred_acc + 0.25);
            let target = (self.conf_cal * ratio.powf(0.25)).clamp(0.55, 1.15);
            self.conf_cal = 0.85 * self.conf_cal + 0.15 * target;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_metal4_shaders_compile() {
        let ctx = Metal4Context::new().expect("Metal4Context::new");
        let mut freqs = String::new();
        for i in 0..32usize {
            let inv = 1.0f64 / 10_000_000.0f64.powf((2 * i) as f64 / 64.0);
            freqs.push_str(&format!("{:.10e}f, ", inv));
        }
        let hdr = format!(
            "#define Q4_OUTPUT_GATE_SIGMOID 1\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );

        let main_lib = ctx
            .compile_library(&format!("{hdr}{}", include_str!("../shaders/qwen4.metal")))
            .expect("compile qwen4.metal");
        for (name, persistent) in [
            ("qwen4_persistent_step", true),
            ("qwen4_persistent_step_loop", true),
            ("q4_lm_head_argmax", false),
            ("q4_argmax_final_256", false),
            ("q4_gemm_mma", false),
            ("q4_fp16_gemm_batch", false),
            ("q4_moe_gate_up_bucket_mma", false),
            ("q4_moe_down_bucket_mma", false),
            ("q4_prescale_row", false),
            ("q4_loop_prep_batch", false),
            ("q4_loop_bf16_mv_batch", false),
            ("q4_loop_finish_batch", false),
            ("q4_loop_cd_batch", false),
            ("q4_loop_copy_batch", false),
        ] {
            let _ = ctx
                .make_pipeline(&main_lib, name, persistent, if persistent { Some(256) } else { None })
                .expect(name);
        }

        let spec_lib = ctx
            .compile_library(&format!("{hdr}{}", include_str!("../shaders/qwen4_spec.metal")))
            .expect("compile qwen4_spec.metal");
        for (name, persistent) in [
            ("qwen4_persistent_verify_b5", true),
            ("qwen4_persistent_verify_b5_loop", true),
            ("qwen4_persistent_multi_slot", true),
            ("qwen4_persistent_multi_slot_loop", true),
            ("q4_spec_lm_head_b5", false),
            ("q4_spec_argmax_final_b", false),
            ("q4_spec_commit_dn_all30", false),
            ("q4_spec_commit_dn_qk_all30", false),
            ("q4_spec_commit_ple", false),
        ] {
            let _ = ctx
                .make_pipeline(&spec_lib, name, persistent, if persistent { Some(256) } else { None })
                .expect(name);
        }

        let mtp_lib = ctx
            .compile_library(&format!("{hdr}{}", include_str!("../shaders/qwen4_mtp.metal")))
            .expect("compile qwen4_mtp.metal");
        for (name, persistent) in [
            ("q4_mtp_step_persistent", true),
            ("q4_mtp_lm_head_h4", false),
            ("q4_mtp_argmax_prob_part", false),
            ("q4_mtp_argmax_prob_final", false),
            ("q4_mtp_prep_batch", false),
            ("q4_mtp_add_eproj_batch", false),
        ] {
            let _ = ctx
                .make_pipeline(&mtp_lib, name, persistent, if persistent { Some(256) } else { None })
                .expect(name);
        }
    }

    #[test]
    fn qwen4_loop_ops_match_fp32_reference() {
        let mut ctx = Metal4Context::new().expect("Metal4Context::new");
        let mut freqs = String::new();
        for i in 0..32usize {
            let inv = 1.0f64 / 10_000_000.0f64.powf((2 * i) as f64 / 64.0);
            freqs.push_str(&format!("{:.10e}f, ", inv));
        }
        let hdr = format!(
            "#define Q4_OUTPUT_GATE_SIGMOID 1\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        let lib = ctx
            .compile_library(&format!("{hdr}{}", include_str!("../shaders/qwen4.metal")))
            .expect("compile qwen4.metal");
        let p_prep = ctx.make_pipeline(&lib, "q4_loop_prep_batch", false, None).unwrap();
        let p_mv = ctx.make_pipeline(&lib, "q4_loop_bf16_mv_batch", false, None).unwrap();
        let p_fin = ctx.make_pipeline(&lib, "q4_loop_finish_batch", false, None).unwrap();
        let p_cd = ctx.make_pipeline(&lib, "q4_loop_cd_batch", false, None).unwrap();

        let f32_to_bf16_u16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
        let mut anchor_v = vec![0.0f32; 8192];
        let mut mprev_v = vec![0.0f32; 8192];
        let mut norm_a_v = vec![0.0f32; 8192];
        let mut norm_s_v = vec![0.0f32; 8192];
        let mut gs_v = vec![0.0f32; 8192];
        let mut gm_v = vec![0.0f32; 8192];
        for i in 0..8192 {
            let f = i as f32;
            anchor_v[i] = (f * 0.013 + 0.3).sin() * 1.4;
            mprev_v[i] = (f * 0.019 - 0.7).cos() * 1.8;
            norm_a_v[i] = 0.9 + 0.2 * (f * 0.007).sin();
            norm_s_v[i] = 1.1 - 0.15 * (f * 0.011).cos();
            gs_v[i] = 0.03 * (f * 0.005).sin();
            gm_v[i] = 0.004 * (f * 0.009).cos();
        }
        // Inject a massive outlier channel (> 8 * rms) in stream 2 to verify LoopCD outlier guard
        mprev_v[2 * 2048 + 77] = 55.0;

        let mut mat_a_bf = vec![0u16; 128 * 16384];
        let mut mat_b_bf = vec![0u16; 8192 * 128];
        for r in 0..128 {
            for k in 0..16384 {
                let v = (((r * 31 + k * 7) % 97) as f32 - 48.0) * 0.0005;
                mat_a_bf[r * 16384 + k] = f32_to_bf16_u16(v);
            }
        }
        for c in 0..8192 {
            for r in 0..128 {
                let v = (((c * 13 + r * 19) % 89) as f32 - 44.0) * 0.001;
                mat_b_bf[c * 128 + r] = f32_to_bf16_u16(v);
            }
        }

        // Exact FP32 reference for HCWorkspaceEntry (delta_rms_match = true)
        let mut ns = vec![0.0f32; 8192];
        let mut na = vec![0.0f32; 8192];
        let mut rms_a = [0.0f32; 4];
        for s in 0..4 {
            let base = s * 2048;
            let ms_m: f32 = mprev_v[base..base + 2048].iter().map(|x| x * x).sum::<f32>() / 2048.0;
            let inv_s = 1.0 / (ms_m + 1e-6f32).sqrt();
            let ms_a: f32 = anchor_v[base..base + 2048].iter().map(|x| x * x).sum::<f32>() / 2048.0;
            rms_a[s] = (ms_a + 1e-6f32).sqrt();
            let inv_a = 1.0 / rms_a[s];
            for i in 0..2048 {
                ns[base + i] = mprev_v[base + i] * inv_s * norm_s_v[base + i];
                na[base + i] = anchor_v[base + i] * inv_a * norm_a_v[base + i];
            }
        }
        let mut cat = Vec::with_capacity(16384);
        cat.extend_from_slice(&ns);
        cat.extend_from_slice(&na);
        let mut low_ref = vec![0.0f32; 128];
        for r in 0..128 {
            let mut acc = 0.0f32;
            for k in 0..16384 {
                acc += bf16_to_f32(mat_a_bf[r * 16384 + k]) * cat[k];
            }
            low_ref[r] = acc;
        }
        let mut delta_ref = vec![0.0f32; 8192];
        for c in 0..8192 {
            let mut acc = 0.0f32;
            for r in 0..128 {
                acc += bf16_to_f32(mat_b_bf[c * 128 + r]) * low_ref[r];
            }
            delta_ref[c] = acc;
        }
        let mut out_ref = vec![0.0f32; 8192];
        for s in 0..4 {
            let base = s * 2048;
            let ms_d: f32 = delta_ref[base..base + 2048].iter().map(|x| x * x).sum::<f32>() / 2048.0;
            let d_scl = rms_a[s] / (ms_d + 1e-6f32).sqrt();
            for i in 0..2048 {
                let idx = base + i;
                let sh = ns[idx] * rms_a[s];
                out_ref[idx] = anchor_v[idx] + gs_v[idx] * (sh - anchor_v[idx]) + gm_v[idx] * (delta_ref[idx] * d_scl);
            }
        }

        // Run GPU WorkspaceEntry
        let b_hid = ctx.alloc_shared(8192 * 4).unwrap();
        let b_anc = ctx.alloc_shared(8192 * 4).unwrap();
        let b_mpr = ctx.alloc_shared(8192 * 4).unwrap();
        let b_na = ctx.alloc_shared(8192 * 4).unwrap();
        let b_ns = ctx.alloc_shared(8192 * 4).unwrap();
        let b_cat = ctx.alloc_shared(16384 * 4).unwrap();
        let b_rms = ctx.alloc_shared(64).unwrap();
        let b_ma = ctx.alloc_shared(mat_a_bf.len() * 2).unwrap();
        let b_mb = ctx.alloc_shared(mat_b_bf.len() * 2).unwrap();
        let b_low = ctx.alloc_shared(128 * 4).unwrap();
        let b_del = ctx.alloc_shared(8192 * 4).unwrap();
        let b_g0 = ctx.alloc_shared(8192 * 4).unwrap();
        let b_g1 = ctx.alloc_shared(8192 * 4).unwrap();
        let b_args = ctx.alloc_shared(4 * 64).unwrap();
        ctx.commit_residency();

        buf_slice_mut::<f32>(&b_anc, 8192).copy_from_slice(&anchor_v);
        buf_slice_mut::<f32>(&b_mpr, 8192).copy_from_slice(&mprev_v);
        buf_slice_mut::<f32>(&b_na, 8192).copy_from_slice(&norm_a_v);
        buf_slice_mut::<f32>(&b_ns, 8192).copy_from_slice(&norm_s_v);
        buf_slice_mut::<u16>(&b_ma, mat_a_bf.len()).copy_from_slice(&mat_a_bf);
        buf_slice_mut::<u16>(&b_mb, mat_b_bf.len()).copy_from_slice(&mat_b_bf);
        buf_slice_mut::<f32>(&b_g0, 8192).copy_from_slice(&gs_v);
        buf_slice_mut::<f32>(&b_g1, 8192).copy_from_slice(&gm_v);

        let ap = b_args.contents().as_ptr() as *mut u8;
        unsafe {
            *(ap.add(0) as *mut Q4LoopBatchArgs) = Q4LoopBatchArgs { b: 1, op: 1, delta_rms: 1, flags: 0, m: 0, k: 16384, cd_omega: 0.0, _pad: 0 };
            *(ap.add(64) as *mut Q4LoopBatchArgs) = Q4LoopBatchArgs { b: 1, op: 1, delta_rms: 1, flags: 16384, m: 128, k: 16384, cd_omega: 0.0, _pad: 0 };
            *(ap.add(128) as *mut Q4LoopBatchArgs) = Q4LoopBatchArgs { b: 1, op: 1, delta_rms: 1, flags: 128, m: 8192, k: 128, cd_omega: 0.0, _pad: 0 };
            *(ap.add(192) as *mut Q4LoopBatchArgs) = Q4LoopBatchArgs { b: 1, op: 0, delta_rms: 0, flags: 0, m: 0, k: 0, cd_omega: 0.15, _pad: 0 };
        }

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_prep);
        ctx.bind_buf(&b_hid, 0, 0); ctx.bind_buf(&b_anc, 0, 1); ctx.bind_buf(&b_mpr, 0, 2);
        ctx.bind_buf(&b_na, 0, 3); ctx.bind_buf(&b_ns, 0, 4); ctx.bind_buf(&b_cat, 0, 5);
        ctx.bind_buf(&b_rms, 0, 6); ctx.bind_buf(&b_args, 0, 7);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_mv);
        ctx.bind_buf(&b_ma, 0, 0); ctx.bind_buf(&b_cat, 0, 1); ctx.bind_buf(&b_low, 0, 2); ctx.bind_buf(&b_args, 64, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(128 / 8, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        ctx.bind_buf(&b_mb, 0, 0); ctx.bind_buf(&b_low, 0, 1); ctx.bind_buf(&b_del, 0, 2); ctx.bind_buf(&b_args, 128, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 8, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_fin);
        ctx.bind_buf(&b_hid, 0, 0); ctx.bind_buf(&b_anc, 0, 1); ctx.bind_buf(&b_cat, 0, 2);
        ctx.bind_buf(&b_del, 0, 3); ctx.bind_buf(&b_rms, 0, 4); ctx.bind_buf(&b_g0, 0, 5);
        ctx.bind_buf(&b_g1, 0, 6); ctx.bind_buf(&b_args, 0, 7);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let got = buf_slice::<f32>(&b_hid, 8192);
        let max_err = got.iter().zip(out_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "HCWorkspaceEntry GPU vs FP32 max_err={max_err}");

        // Verify LoopCD-Hidden outlier preservation on stream 2 index 77 (value = 55.0) + thinking mask gating!
        let b_tmask = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();
        buf_slice_mut::<u32>(&b_tmask, 1)[0] = 0; // non-thinking -> must leave hidden_hc untouched!
        buf_slice_mut::<f32>(&b_hid, 8192).copy_from_slice(&mprev_v);
        let cb_skip = ctx.new_command_buffer4().unwrap();
        let enc_skip = cb_skip.computeCommandEncoder().unwrap();
        enc_skip.setComputePipelineState(&p_cd);
        ctx.bind_buf(&b_hid, 0, 0); ctx.bind_buf(&b_anc, 0, 1); ctx.bind_buf(&b_args, 192, 2); ctx.bind_buf(&b_tmask, 0, 3);
        enc_skip.setArgumentTable(Some(&ctx.arg_table));
        enc_skip.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, 1, 1), mtl_size(256, 1, 1));
        enc_skip.endEncoding();
        ctx.submit_and_wait4(&cb_skip).unwrap();
        assert_eq!(buf_slice::<f32>(&b_hid, 8192), &mprev_v[..], "LoopCD must skip non-thinking tokens");

        buf_slice_mut::<u32>(&b_tmask, 1)[0] = 1; // thinking token -> apply LoopCD + preserve outlier
        let cb2 = ctx.new_command_buffer4().unwrap();
        let enc2 = cb2.computeCommandEncoder().unwrap();
        enc2.setComputePipelineState(&p_cd);
        ctx.bind_buf(&b_hid, 0, 0); ctx.bind_buf(&b_anc, 0, 1); ctx.bind_buf(&b_args, 192, 2); ctx.bind_buf(&b_tmask, 0, 3);
        enc2.setArgumentTable(Some(&ctx.arg_table));
        enc2.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, 1, 1), mtl_size(256, 1, 1));
        enc2.endEncoding();
        ctx.submit_and_wait4(&cb2).unwrap();
        let cd_got = buf_slice::<f32>(&b_hid, 8192);
        assert_eq!(cd_got[2 * 2048 + 77], 55.0, "LoopCD must preserve outlier channel untouched");
        assert_ne!(cd_got[0], mprev_v[0], "LoopCD must modify non-outlier channels on thinking tokens");
    }

    #[test]
    fn qwen4_mixed_precision_8_4_5_compiles_and_matches_fp32() {
        let mut ctx = Metal4Context::new().expect("Metal 4 context");
        let make_cfg = |ne: usize, egu: usize, edn: usize, kv_int8: bool, kv_q4: bool| Qwen4Config {
            model_type: "qwen4_moe".to_string(),
            vocab_size: 248_320,
            hidden_size: 2048,
            num_layers: 40,
            layer_is_linear: (0..40).map(|i| (i + 1) % 4 != 0).collect(),
            num_linear_layers: 30,
            num_full_layers: 10,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            rms_norm_eps: 1e-6,
            eos_token_ids: vec![248044],
            ple_eos_token_id: 248044,
            num_experts: 256,
            top_k: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            output_gate_sigmoid: true,
            hc_count: 4,
            hc_lowrank: 256,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            ngram_size: 5,
            heads_per_ngram: 4,
            ngram_vocab_size_base: 100_000,
            ple_embed_dim: 2048,
            ple_layer_indices: vec![1],
            ple_conv_kernel_size: 4,
            ple_seed: 42,
            quant_bits: egu,
            quant_group_size: 64,
            non_expert_bits: ne,
            expert_gu_bits: egu,
            expert_down_bits: edn,
            kv_int8,
            kv_q4,
        };
        // 1. Verify exact Unsloth recipe (8-bit non-expert, 4-bit expert gate/up, 5-bit expert down),
        //    pure 8-bit, KV-int8, AND KV-q4 compile cleanly across ALL 3 Qwen4 shader suites (decode, spec, MTP)!
        for (ne, egu, edn, kv_i8, kv_q4) in [
            (8usize, 4usize, 5usize, false, false),
            (8, 8, 8, false, false),
            (4, 4, 4, true, false),
            (8, 4, 5, true, false),
            (4, 4, 4, false, true),
            (8, 4, 5, false, true),
        ] {
            let cfg = make_cfg(ne, egu, edn, kv_i8, kv_q4);
            let hdr = cfg.shader_header();
            let lib_main = ctx
                .compile_library(&format!("{hdr}{QWEN4_SHADER}"))
                .unwrap_or_else(|e| panic!("qwen4.metal failed for ({ne},{egu},{edn}): {e}"));
            ctx.make_pipeline(&lib_main, "qwen4_persistent_step", true, Some(256))
                .unwrap();
            ctx.make_pipeline(&lib_main, "q4_gemm_mma", false, None).unwrap();
            ctx.make_pipeline(&lib_main, "q4_gemm_mma_q4", false, None).unwrap();
            ctx.make_pipeline(&lib_main, "q4_moe_gate_up_bucket_mma", false, None).unwrap();
            ctx.make_pipeline(&lib_main, "q4_moe_down_bucket_mma", false, None).unwrap();
            let lib_spec = ctx
                .compile_library(&format!("{hdr}{QWEN4_SPEC_SHADER}"))
                .unwrap_or_else(|e| panic!("qwen4_spec.metal failed for ({ne},{egu},{edn}): {e}"));
            ctx.make_pipeline(&lib_spec, "qwen4_persistent_verify_b5", true, Some(256))
                .unwrap();
            ctx.make_pipeline(&lib_spec, "q4_spec_lm_head_b5", false, None).unwrap();
            for name in [
                "q4s_embed",
                "q4s_ple_proj",
                "q4s_ple_conv",
                "q4s_hc_norm",
                "q4s_hc_down",
                "q4s_hc_up",
                "q4s_stage_a",
                "q4s_stage_a_ab",
                "q4s_stage_b_dn",
                "q4s_stage_b_fa_prep",
                "q4s_stage_b_fa_qsa_score",
                "q4s_stage_b_fa_qsa_topk",
                "q4s_stage_b_fa_attn",
                "q4s_stage_c",
                "q4s_stage_d_router",
                "q4s_stage_e_dedup",
                "q4s_stage_f_moe_gu",
                "q4s_stage_g_moe_dn",
                "q4s_stage_h_reduce",
                "q4s_final_half",
                "q4s_ms_ple_conv",
                "q4s_ms_stage_b_dn",
                "q4s_ms_stage_b_dn_qk",
                "q4s_ms_stage_b_fa_prep",
                "q4s_ms_stage_b_fa_qsa_score",
                "q4s_ms_stage_b_fa_qsa_topk",
                "q4s_ms_stage_b_fa_attn",
            ] {
                ctx.make_pipeline(&lib_spec, name, false, None).unwrap();
            }
            let lib_mtp = ctx
                .compile_library(&format!("{hdr}{}", include_str!("../shaders/qwen4_mtp.metal")))
                .unwrap_or_else(|e| panic!("qwen4_mtp.metal failed for ({ne},{egu},{edn}): {e}"));
            ctx.make_pipeline(&lib_mtp, "q4_mtp_step_persistent", true, Some(256))
                .unwrap();
            ctx.make_pipeline(&lib_mtp, "q4_mtp_lm_head_h4", false, None).unwrap();
        }

        // Also verify Qwen3.6 native 8-bit & mixed-precision (8/4, 8/8) compile across ALL 4 Qwen3.6 shaders!
        for (ne, exp) in [(8usize, 4usize), (8, 8)] {
            let q36_hdr = format!(
                "#define NUM_EXPERTS 256u\n#define TOP_K 8u\n#define Q36_NE_BITS {ne}u\n#define Q36_EXP_BITS {exp}u\n"
            );
            let l1 = ctx
                .compile_library(&format!("{q36_hdr}{}", include_str!("../shaders/qwen36.metal")))
                .unwrap_or_else(|e| panic!("qwen36.metal failed for ({ne},{exp}): {e}"));
            ctx.make_pipeline(&l1, "qwen36_persistent_40layers", true, None).unwrap();
            ctx.make_pipeline(&l1, "q4_lm_head_packed_argmax", false, None).unwrap();
            let l2 = ctx
                .compile_library(&format!("{q36_hdr}{}", include_str!("../shaders/qwen36_prefill.metal")))
                .unwrap_or_else(|e| panic!("qwen36_prefill.metal failed for ({ne},{exp}): {e}"));
            ctx.make_pipeline(&l2, "q4_gemm_mma_batch", false, None).unwrap();
            ctx.make_pipeline(&l2, "q4_gemm_mma_batch_q4", false, None).unwrap();
            ctx.make_pipeline(&l2, "moe_gate_up_bucket_mma", false, None).unwrap();
            ctx.make_pipeline(&l2, "moe_down_bucket_mma", false, None).unwrap();
            let l3 = ctx
                .compile_library(&format!("{q36_hdr}{}", include_str!("../shaders/qwen36_spec.metal")))
                .unwrap_or_else(|e| panic!("qwen36_spec.metal failed for ({ne},{exp}): {e}"));
            ctx.make_pipeline(&l3, "qwen36_persistent_verify_b", true, None).unwrap();
            ctx.make_pipeline(&l3, "qwen36_persistent_verify_b6", true, None).unwrap();
            ctx.make_pipeline(&l3, "q4_lm_head_prescaled_b", false, None).unwrap();
            let l4 = ctx
                .compile_library(&format!("#define Q36_NE_BITS {ne}u\n{}", include_str!("../shaders/qwen36_mtp.metal")))
                .unwrap_or_else(|e| panic!("qwen36_mtp.metal failed for ({ne},{exp}): {e}"));
            ctx.make_pipeline(&l4, "mtp_step_persistent", true, None).unwrap();
            ctx.make_pipeline(&l4, "mtp_lm_head_h4", false, None).unwrap();
        }

        // 2. Numerically verify pack_q8_rows + q4_gemm_mma (8-bit) and pack_q5_rows + bit round-trip!
        let pack_lib = ctx.compile_library(PACK_SHADER).unwrap();
        let p_pack_q8 = ctx.make_pipeline(&pack_lib, "pack_q8_rows", false, None).unwrap();
        let p_pack_q5 = ctx.make_pipeline(&pack_lib, "pack_q5_rows", false, None).unwrap();

        let cfg = make_cfg(8, 4, 5, false, false);
        let lib = ctx.compile_library(&format!("{}{QWEN4_SHADER}", cfg.shader_header())).unwrap();
        let p_gemm8 = ctx.make_pipeline(&lib, "q4_gemm_mma", false, None).unwrap();

        let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
        let rows = 64usize;
        let k = 128usize; // 2 groups of 64
        let mut w_q8 = vec![0u8; rows * k];
        let mut s_bf16 = vec![0u16; rows * 2];
        let mut b_bf16 = vec![0u16; rows * 2];
        let mut x_vec = vec![0.0f32; k];
        for i in 0..k {
            x_vec[i] = ((i as f32 * 0.13).sin()) * 0.75;
        }
        let mut ref_y = vec![0.0f32; rows];
        for r in 0..rows {
            for g in 0..2 {
                let sc = 0.01f32 + 0.002 * ((r + g) % 7) as f32;
                let bi = -0.3f32 + 0.05 * ((r * 3 + g) % 5) as f32;
                let sc_b = f32_to_bf16(sc);
                let bi_b = f32_to_bf16(bi);
                s_bf16[r * 2 + g] = sc_b;
                b_bf16[r * 2 + g] = bi_b;
                let sc_r = bf16_to_f32(sc_b);
                let bi_r = bf16_to_f32(bi_b);
                for i in 0..64 {
                    let q = ((r * 31 + g * 17 + i * 7) % 256) as u8;
                    w_q8[r * k + g * 64 + i] = q;
                    ref_y[r] += ((q as f32) * sc_r + bi_r) * x_vec[g * 64 + i];
                }
            }
        }

        let b_w = ctx.alloc_shared(w_q8.len()).unwrap();
        let b_s = ctx.alloc_shared(s_bf16.len() * 2).unwrap();
        let b_b = ctx.alloc_shared(b_bf16.len() * 2).unwrap();
        let b_packed = ctx.alloc_shared(rows * 2 * 68).unwrap();
        let b_pargs = ctx.alloc_shared(64).unwrap();
        let b_x = ctx.alloc_shared(k * 4).unwrap();
        let b_y = ctx.alloc_shared(rows * 4).unwrap();
        let b_gargs = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();

        buf_slice_mut::<u8>(&b_w, w_q8.len()).copy_from_slice(&w_q8);
        buf_slice_mut::<u16>(&b_s, s_bf16.len()).copy_from_slice(&s_bf16);
        buf_slice_mut::<u16>(&b_b, b_bf16.len()).copy_from_slice(&b_bf16);
        buf_slice_mut::<PackQ4Args>(&b_pargs, 1)[0] = PackQ4Args { total_rows: rows as u32, k: k as u32 };
        buf_slice_mut::<f32>(&b_x, k).copy_from_slice(&x_vec);
        buf_slice_mut::<BatchArgs>(&b_gargs, 1)[0] = BatchArgs {
            b: 1, m: rows as u32, k: k as u32, pos0: 0, max_seq: 64, eps: 1e-6, add_residual: 0, _pad: 0,
        };

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_pack_q8);
        ctx.bind_buf(&b_w, 0, 0); ctx.bind_buf(&b_s, 0, 1); ctx.bind_buf(&b_b, 0, 2);
        ctx.bind_buf(&b_packed, 0, 3); ctx.bind_buf(&b_pargs, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((rows + 7) / 8, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_gemm8);
        ctx.bind_buf(&b_packed, 0, 0); ctx.bind_buf(&b_x, 0, 1); ctx.bind_buf(&b_y, 0, 2); ctx.bind_buf(&b_gargs, 0, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let got_y = buf_slice::<f32>(&b_y, rows);
        let max_err8 = got_y.iter().zip(ref_y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err8 < 2e-2, "Q8 pack + MMA GEMM max_err={max_err8}");

        // Verify pack_q5_rows exact bit layout on 64 weights (10 uint32s per group = 44 B/group)!
        let mut q5_vals = [0u8; 64];
        let mut raw_u32 = [0u32; 10];
        for i in 0..64 {
            let v = ((i * 11 + 5) % 32) as u8;
            q5_vals[i] = v;
            let bit = i * 5;
            let wi = bit >> 5;
            let sh = bit & 31;
            raw_u32[wi] |= (v as u32) << sh;
            if sh > 27 {
                raw_u32[wi + 1] |= (v as u32) >> (32 - sh);
            }
        }
        let b_w5 = ctx.alloc_shared(40).unwrap();
        let b_s5 = ctx.alloc_shared(4).unwrap();
        let b_b5 = ctx.alloc_shared(4).unwrap();
        let b_p5 = ctx.alloc_shared(44).unwrap();
        let b_a5 = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();
        buf_slice_mut::<u32>(&b_w5, 10).copy_from_slice(&raw_u32);
        buf_slice_mut::<u16>(&b_s5, 1)[0] = f32_to_bf16(0.25);
        buf_slice_mut::<u16>(&b_b5, 1)[0] = f32_to_bf16(-1.5);
        buf_slice_mut::<PackQ4Args>(&b_a5, 1)[0] = PackQ4Args { total_rows: 1, k: 64 };

        let cb5 = ctx.new_command_buffer4().unwrap();
        let enc5 = cb5.computeCommandEncoder().unwrap();
        enc5.setComputePipelineState(&p_pack_q5);
        ctx.bind_buf(&b_w5, 0, 0); ctx.bind_buf(&b_s5, 0, 1); ctx.bind_buf(&b_b5, 0, 2);
        ctx.bind_buf(&b_p5, 0, 3); ctx.bind_buf(&b_a5, 0, 4);
        enc5.setArgumentTable(Some(&ctx.arg_table));
        enc5.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        enc5.endEncoding();
        ctx.submit_and_wait4(&cb5).unwrap();

        let p5 = buf_slice::<u8>(&b_p5, 44);
        assert_eq!(u16::from_le_bytes([p5[0], p5[1]]), f32_to_bf16(0.25));
        assert_eq!(u16::from_le_bytes([p5[2], p5[3]]), f32_to_bf16(-1.5));
        let unpacked = widen_mlx_to_u8(&p5[4..44], 1, 64, 5);
        assert_eq!(&unpacked[..], &q5_vals[..], "pack_q5_rows bit round-trip mismatch");
    }

    #[test]
    fn qwen4_radix_topk512_matches_cpu_exact_at_256k_context() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let mut freqs = String::new();
        for i in 0..32usize {
            let inv = 1.0f64 / 10_000_000.0f64.powf((2 * i) as f64 / 64.0);
            freqs.push_str(&format!("{:.10e}f, ", inv));
        }
        let hdr = format!(
            "#define Q4_OUTPUT_GATE_SIGMOID 1\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        let spec_src = format!("{hdr}{QWEN4_SPEC_SHADER}");
        let spec_lib = ctx.compile_library(&spec_src).expect("compile spec shader");
        let p_topk = ctx
            .make_pipeline(&spec_lib, "q4s_stage_b_fa_qsa_topk", false, None)
            .expect("q4s_stage_b_fa_qsa_topk");

        // Test 65,536 blocks (= 262,144 tokens = 256K context!) with zeros, ties, and 1e30f tail sentinel!
        let nb: usize = 65_536;
        let b_scores = ctx.alloc_shared(nb * 4).unwrap();
        let b_blocks = ctx.alloc_shared(512 * 4).unwrap();
        let b_layers = ctx.alloc_shared(64).unwrap();
        let b_sc = ctx.alloc_shared(std::mem::size_of::<Qwen4SpecScratchDesc>()).unwrap();
        let b_args = ctx.alloc_shared(std::mem::size_of::<Qwen4SpecRunArgs>()).unwrap();
        ctx.commit_residency();

        let mut scores = vec![0.0f32; nb];
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        for i in 0..nb {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // Quantize to 2048 discrete levels so there are MANY ties right at the 512th threshold!
            scores[i] = ((rng >> 53) as f32) * 0.01;
        }
        scores[nb - 1] = 1e30f32; // incomplete tail sentinel
        scores[42] = 0.0;
        scores[12345] = 999.5;
        buf_slice_mut::<f32>(&b_scores, nb).copy_from_slice(&scores);

        let mut sc_desc = unsafe { std::mem::zeroed::<Qwen4SpecScratchDesc>() };
        sc_desc.qsa_scores = b_scores.gpuAddress();
        sc_desc.qsa_blocks = b_blocks.gpuAddress();
        buf_slice_mut::<Qwen4SpecScratchDesc>(&b_sc, 1)[0] = sc_desc;

        let mut run_args = unsafe { std::mem::zeroed::<Qwen4SpecRunArgs>() };
        run_args.b = 1;
        run_args.pos0 = (nb * 4 - 1) as u32;
        run_args.max_blocks = nb as u32;
        run_args.tree_mode = 0;
        buf_slice_mut::<Qwen4SpecRunArgs>(&b_args, 1)[0] = run_args;

        let t0 = Instant::now();
        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_topk);
        ctx.bind_buf(&b_layers, 0, 0);
        ctx.bind_buf(&b_sc, 0, 1);
        ctx.bind_buf(&b_args, 0, 2);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();
        let gpu_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut got: Vec<u32> = buf_slice::<u32>(&b_blocks, 512).to_vec();
        got.sort_unstable();
        got.dedup();
        assert_eq!(got.len(), 512, "radix topk512 returned duplicate block indices");

        let mut expected: Vec<(u32, u32)> = scores
            .iter()
            .enumerate()
            .map(|(i, &v)| (v.max(0.0).to_bits(), i as u32))
            .collect();
        expected.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_idx: Vec<u32> = expected[..512].iter().map(|x| x.1).collect();
        exp_idx.sort_unstable();

        assert_eq!(got, exp_idx, "radix topk512 set mismatch vs exact CPU top-512 at 256K context");
        eprintln!("QSA radix top-512 @ 256K ctx (65,536 blocks): 100% EXACT match in {gpu_us:.1} us");
    }

    #[test]
    fn qwen4_fa_attn_batch_mma_matches_cpu_exact() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let mut freqs = String::new();
        for i in 0..32usize {
            let inv = 1.0f64 / 10_000_000.0f64.powf((2 * i) as f64 / 64.0);
            freqs.push_str(&format!("{:.10e}f, ", inv));
        }
        let hdr = format!(
            "#define Q4_OUTPUT_GATE_SIGMOID 1\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        let lib = ctx.compile_library(&format!("{hdr}{QWEN4_SHADER}")).expect("compile qwen4.metal");
        let p_attn = ctx.make_pipeline(&lib, "q4_fa_attn_batch", false, None).expect("p_attn");

        // Cross a 256-token page boundary with non-multiple-of-8/16 counts!
        let pos0: usize = 247;
        let b: usize = 21; // seq_len goes 248..268 (spans page 0 and page 1!)
        let tot_seq = pos0 + b;
        let kv_page_bytes = 2 * 256 * 256 * 2;
        let b_q = ctx.alloc_shared(b * 4096 * 4).unwrap();
        let b_qraw = ctx.alloc_shared(b * 8192 * 4).unwrap();
        let b_out = ctx.alloc_shared(b * 4096 * 4).unwrap();
        let b_ktbl = ctx.alloc_shared(64).unwrap();
        let b_vtbl = ctx.alloc_shared(64).unwrap();
        let kp0 = ctx.alloc_shared(kv_page_bytes).unwrap();
        let kp1 = ctx.alloc_shared(kv_page_bytes).unwrap();
        let vp0 = ctx.alloc_shared(kv_page_bytes).unwrap();
        let vp1 = ctx.alloc_shared(kv_page_bytes).unwrap();
        let b_args = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();

        let mut rng: u64 = 0xfeed_face_cafe_babe;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 1.4
        };
        let q_cpu: Vec<f32> = (0..b * 4096).map(|_| next_f()).collect();
        let qraw_cpu: Vec<f32> = (0..b * 8192).map(|_| next_f()).collect();
        let k_cpu: Vec<f32> = (0..2 * tot_seq * 256).map(|_| next_f()).collect();
        let v_cpu: Vec<f32> = (0..2 * tot_seq * 256).map(|_| next_f()).collect();

        buf_slice_mut::<f32>(&b_q, q_cpu.len()).copy_from_slice(&q_cpu);
        buf_slice_mut::<f32>(&b_qraw, qraw_cpu.len()).copy_from_slice(&qraw_cpu);
        buf_slice_mut::<u64>(&b_ktbl, 2).copy_from_slice(&[kp0.gpuAddress(), kp1.gpuAddress()]);
        buf_slice_mut::<u64>(&b_vtbl, 2).copy_from_slice(&[vp0.gpuAddress(), vp1.gpuAddress()]);

        let f32_to_f16_u16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let frac = bits & 0x7F_FFFF;
            if exp <= 0 { sign } else if exp >= 31 { sign | 0x7BFF }
            else { sign | ((exp as u16) << 10) | ((frac >> 13) as u16) }
        };
        for h in 0..2 {
            for t in 0..tot_seq {
                let p_idx = t >> 8;
                let t_in = t & 255;
                let dst_k = if p_idx == 0 { buf_slice_mut::<u16>(&kp0, 2 * 256 * 256) } else { buf_slice_mut::<u16>(&kp1, 2 * 256 * 256) };
                let dst_v = if p_idx == 0 { buf_slice_mut::<u16>(&vp0, 2 * 256 * 256) } else { buf_slice_mut::<u16>(&vp1, 2 * 256 * 256) };
                for d in 0..256 {
                    let s_i = (h * tot_seq + t) * 256 + d;
                    let d_i = (h * 256 + t_in) * 256 + d;
                    dst_k[d_i] = f32_to_f16_u16(k_cpu[s_i]);
                    dst_v[d_i] = f32_to_f16_u16(v_cpu[s_i]);
                }
            }
        }

        buf_slice_mut::<BatchArgs>(&b_args, 1)[0] = BatchArgs {
            b: b as u32, m: 4096, k: 256, pos0: pos0 as u32, max_seq: 512, eps: 1e-6, add_residual: 0, _pad: 0,
        };
        let b_out_f16 = ctx.alloc_shared(b * 4096 * 2).unwrap();
        ctx.commit_residency();
        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_attn);
        ctx.bind_buf(&b_q, 0, 0);
        ctx.bind_buf(&b_qraw, 0, 1);
        ctx.bind_buf(&b_ktbl, 0, 2);
        ctx.bind_buf(&b_vtbl, 0, 3);
        ctx.bind_buf(&b_out, 0, 4);
        ctx.bind_buf(&b_args, 0, 5);
        ctx.bind_buf(&b_out_f16, 0, 6);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2, (b + 3) / 4, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let got = buf_slice::<f32>(&b_out, b * 4096);
        let mut max_err = 0.0f32;
        for bi in 0..b {
            let sl = pos0 + bi + 1;
            for hq in 0..16 {
                let hkv = hq >> 3;
                let mut scores = vec![0.0f32; sl];
                let mut mx = f32::NEG_INFINITY;
                for t in 0..sl {
                    let mut dot = 0.0f32;
                    for d in 0..256 {
                        dot += q_cpu[bi * 4096 + hq * 256 + d] * k_cpu[(hkv * tot_seq + t) * 256 + d];
                    }
                    scores[t] = dot * 0.0625;
                    mx = mx.max(scores[t]);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..256 {
                    let mut acc = 0.0f32;
                    for t in 0..sl {
                        acc += (exps[t] / sum) * v_cpu[(hkv * tot_seq + t) * 256 + d];
                    }
                    let g = 1.0 / (1.0 + (-qraw_cpu[bi * 8192 + hq * 512 + 256 + d]).exp());
                    let ref_v = acc * g;
                    let err = (got[bi * 4096 + hq * 256 + d] - ref_v).abs();
                    max_err = max_err.max(err);
                }
            }
        }
        assert!(max_err < 3e-3, "q4_fa_attn_batch MMA FlashAttention-2 max_err={max_err}");
        assert_eq!(
            p_attn.maxTotalThreadsPerThreadgroup(),
            1024,
            "q4_fa_attn_batch spilled registers (maxTotalThreadsPerThreadgroup < 1024)"
        );
        eprintln!(
            "q4_fa_attn_batch Zero-Spill Hardware-MMA GQA-8 FlashAttention-2: max_err={max_err:.6}, max_threads_per_tg={}, tg_mem={}",
            p_attn.maxTotalThreadsPerThreadgroup(),
            p_attn.staticThreadgroupMemoryLength()
        );
        // Micro-benchmark 1 layer at pos0=16384, B=1024 (reusing kp0/vp0 across all 68 page table slots)
        let bench_b = 1024usize;
        let bench_pos0 = 16384usize;
        let b_qb = ctx.alloc_shared(bench_b * 4096 * 4).unwrap();
        let b_qrb = ctx.alloc_shared(bench_b * 8192 * 4).unwrap();
        let b_ob = ctx.alloc_shared(bench_b * 4096 * 4).unwrap();
        let b_ob_f16 = ctx.alloc_shared(bench_b * 4096 * 2).unwrap();
        let b_ktb = ctx.alloc_shared(72 * 8).unwrap();
        let b_vtb = ctx.alloc_shared(72 * 8).unwrap();
        ctx.commit_residency();
        for i in 0..72 {
            buf_slice_mut::<u64>(&b_ktb, 72)[i] = kp0.gpuAddress();
            buf_slice_mut::<u64>(&b_vtb, 72)[i] = vp0.gpuAddress();
        }
        buf_slice_mut::<BatchArgs>(&b_args, 1)[0] = BatchArgs {
            b: bench_b as u32, m: 4096, k: 256, pos0: bench_pos0 as u32, max_seq: 32768, eps: 1e-6, add_residual: 0, _pad: 0,
        };
        let t0 = std::time::Instant::now();
        let cb2 = ctx.new_command_buffer4().unwrap();
        let enc2 = cb2.computeCommandEncoder().unwrap();
        enc2.setComputePipelineState(&p_attn);
        ctx.bind_buf(&b_qb, 0, 0);
        ctx.bind_buf(&b_qrb, 0, 1);
        ctx.bind_buf(&b_ktb, 0, 2);
        ctx.bind_buf(&b_vtb, 0, 3);
        ctx.bind_buf(&b_ob, 0, 4);
        ctx.bind_buf(&b_args, 0, 5);
        ctx.bind_buf(&b_ob_f16, 0, 6);
        enc2.setArgumentTable(Some(&ctx.arg_table));
        enc2.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2, (bench_b + 3) / 4, 1), mtl_size(256, 1, 1));
        enc2.endEncoding();
        ctx.submit_and_wait4(&cb2).unwrap();
        eprintln!(
            "q4_fa_attn_batch GPU bench (pos0=16384, B=1024, 1 layer): {:.2} ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }

    #[test]
    fn qwen4_fa_qsa_batch_matches_cpu_exact() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let inv_freqs: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 10_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();
        let freqs = inv_freqs.iter().map(|v| format!("{v:.9e}f")).collect::<Vec<_>>().join(", ");
        let hdr = format!(
            "#define Q4_NUM_LAYERS 40u\n\
             #define Q4_HIDDEN_SIZE 2048u\n\
             #define Q4_HC_DIM 8192u\n\
             #define Q4_NUM_EXPERTS 256u\n\
             #define Q4_EXPERT_INTER 512u\n\
             #define Q4_VOCAB_SIZE 248320u\n\
             #define Q4_KV_INT8 0\n\
             #define Q4_ROPE_THETA 10000000.0f\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        let lib = ctx.compile_library(&format!("{hdr}{QWEN4_SHADER}")).expect("compile qwen4.metal");
        let sel = QsaPrefillSelect::new(&ctx, &lib);
        let p_qsa = ctx.make_pipeline(&lib, "q4_fa_attn_batch_qsa", false, None).expect("p_qsa");
        assert_eq!(
            p_qsa.maxTotalThreadsPerThreadgroup(),
            1024,
            "q4_fa_attn_batch_qsa spilled registers"
        );

        let pos0: usize = 3072; // 768 complete history blocks (> 512)
        let b: usize = 13; // 4 groups (last group partial: 1 token!)
        let tot_seq = pos0 + b;
        let n_pages = (tot_seq + 255) / 256;
        let num_groups = (b + 3) / 4;
        let stride = (((pos0 + b) / 4) + 63) & !63;
        let kv_page_bytes = 2 * 256 * 256 * 2;
        let blk_page_bytes = 64 * 128 * 2;

        let b_idx_qk = ctx.alloc_shared(b * 640 * 4).unwrap();
        let b_idx_qnorm = ctx.alloc_shared(128 * 4).unwrap();
        let b_q = ctx.alloc_shared(b * 4096 * 4).unwrap();
        let b_qraw = ctx.alloc_shared(b * 8192 * 4).unwrap();
        let b_out = ctx.alloc_shared(b * 4096 * 4).unwrap();
        let b_scores = ctx.alloc_shared(num_groups * stride * 4).unwrap();
        let b_blks = ctx.alloc_shared(num_groups * 512 * 4).unwrap();
        let b_ktbl = ctx.alloc_shared(n_pages * 8).unwrap();
        let b_vtbl = ctx.alloc_shared(n_pages * 8).unwrap();
        let b_blktbl = ctx.alloc_shared(n_pages * 8).unwrap();
        let mut k_pages = Vec::with_capacity(n_pages);
        let mut v_pages = Vec::with_capacity(n_pages);
        let mut blk_pages = Vec::with_capacity(n_pages);
        for _ in 0..n_pages {
            k_pages.push(ctx.alloc_shared(kv_page_bytes).unwrap());
            v_pages.push(ctx.alloc_shared(kv_page_bytes).unwrap());
            blk_pages.push(ctx.alloc_shared(blk_page_bytes).unwrap());
        }
        let b_args_sel = ctx.alloc_shared(64 * 64).unwrap();
        let b_idx_iq = ctx.alloc_shared_zeroed((b + 16) * 4 * 128 * 2).unwrap();
        let b_args_attn = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();

        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 1.2
        };
        let f32_to_f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let frac = bits & 0x7F_FFFF;
            if exp <= 0 { sign } else if exp >= 31 { sign | 0x7BFF }
            else { sign | ((exp as u16) << 10) | ((frac >> 13) as u16) }
        };

        let idx_qk_cpu: Vec<f32> = (0..b * 640).map(|_| next_f()).collect();
        let idx_qnorm_cpu: Vec<f32> = (0..128).map(|_| 0.8 + next_f() * 0.2).collect();
        let q_cpu: Vec<f32> = (0..b * 4096).map(|_| next_f()).collect();
        let qraw_cpu: Vec<f32> = (0..b * 8192).map(|_| next_f()).collect();
        let n_all_blks = (tot_seq + 3) / 4;
        let blk_k_cpu: Vec<f32> = (0..n_all_blks * 128).map(|_| next_f()).collect();
        let k_cpu: Vec<f32> = (0..2 * tot_seq * 256).map(|_| next_f()).collect();
        let v_cpu: Vec<f32> = (0..2 * tot_seq * 256).map(|_| next_f()).collect();

        buf_slice_mut::<f32>(&b_idx_qk, idx_qk_cpu.len()).copy_from_slice(&idx_qk_cpu);
        buf_slice_mut::<f32>(&b_idx_qnorm, 128).copy_from_slice(&idx_qnorm_cpu);
        buf_slice_mut::<f32>(&b_q, q_cpu.len()).copy_from_slice(&q_cpu);
        buf_slice_mut::<f32>(&b_qraw, qraw_cpu.len()).copy_from_slice(&qraw_cpu);
        for p in 0..n_pages {
            buf_slice_mut::<u64>(&b_ktbl, n_pages)[p] = k_pages[p].gpuAddress();
            buf_slice_mut::<u64>(&b_vtbl, n_pages)[p] = v_pages[p].gpuAddress();
            buf_slice_mut::<u64>(&b_blktbl, n_pages)[p] = blk_pages[p].gpuAddress();
        }
        for blk in 0..n_all_blks {
            let dst = buf_slice_mut::<u16>(&blk_pages[blk >> 6], 64 * 128);
            for d in 0..128 {
                dst[(blk & 63) * 128 + d] = f32_to_f16(blk_k_cpu[blk * 128 + d]);
            }
        }
        for h in 0..2 {
            for t in 0..tot_seq {
                let dst_k = buf_slice_mut::<u16>(&k_pages[t >> 8], 2 * 256 * 256);
                let dst_v = buf_slice_mut::<u16>(&v_pages[t >> 8], 2 * 256 * 256);
                let ti = t & 255;
                for d in 0..256 {
                    dst_k[(h * 256 + ti) * 256 + d] = f32_to_f16(k_cpu[(h * tot_seq + t) * 256 + d]);
                    dst_v[(h * 256 + ti) * 256 + d] = f32_to_f16(v_cpu[(h * tot_seq + t) * 256 + d]);
                }
            }
        }

        buf_slice_mut::<BatchArgs>(&b_args_attn, 1)[0] = BatchArgs {
            b: b as u32, m: 4096, k: 256, pos0: pos0 as u32, max_seq: 4096, eps: 1e-6, add_residual: 0, _pad: 0,
        };

        let b_out_f16 = ctx.alloc_shared(b * 4096 * 2).unwrap();
        ctx.commit_residency();
        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        sel.encode(
            &ctx, &enc, &b_idx_qk, &b_idx_qnorm, &b_idx_iq, &b_blktbl, &b_scores, &b_blks, &b_args_sel,
            b, pos0, num_groups * stride,
        );

        enc.setComputePipelineState(&p_qsa);
        ctx.bind_buf(&b_q, 0, 0);
        ctx.bind_buf(&b_qraw, 0, 1);
        ctx.bind_buf(&b_ktbl, 0, 2);
        ctx.bind_buf(&b_vtbl, 0, 3);
        ctx.bind_buf(&b_out, 0, 4);
        ctx.bind_buf(&b_args_attn, 0, 5);
        ctx.bind_buf(&b_blks, 0, 6);
        ctx.bind_buf(&b_out_f16, 0, 7);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2, num_groups, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        // CPU reference: verify selected blocks + exact FlashAttention-2 output on those blocks + local tail!
        let gpu_blks = buf_slice::<u32>(&b_blks, num_groups * 512);
        let got = buf_slice::<f32>(&b_out, b * 4096);
        let mut max_err = 0.0f32;
        let inv_sq = 1.0f32 / 128.0f32.sqrt();
        for g in 0..num_groups {
            let b0 = g * 4;
            let b_end = (b0 + 4).min(b);
            let n_hist = (pos0 + b0) / 4;
            // Verify every selected block is in bounds and distinct
            let sel = &gpu_blks[g * 512..(g + 1) * 512];
            let mut uniq = std::collections::BTreeSet::new();
            for &blk in sel {
                assert!((blk as usize) < n_hist, "selected block {blk} >= n_hist {n_hist}");
                assert!(uniq.insert(blk), "duplicate block {blk} in group {g}");
            }
            // Spot-check top-1 block matches CPU score argmax!
            let mut best_cpu_blk = 0usize;
            let mut best_cpu_sc = -1.0f32;
            let mut q_rot = vec![vec![0.0f32; 4 * 128]; b_end - b0];
            for tok in 0..(b_end - b0) {
                let pos_f = (pos0 + b0 + tok) as f32;
                for h in 0..4 {
                    let src = &idx_qk_cpu[(b0 + tok) * 640 + h * 128..(b0 + tok) * 640 + (h + 1) * 128];
                    let sq: f32 = src.iter().map(|x| x * x).sum();
                    let inv_rms = 1.0 / (sq / 128.0 + 1e-6).sqrt();
                    let mut tmp = [0.0f32; 128];
                    for d in 0..128 {
                        tmp[d] = src[d] * inv_rms * idx_qnorm_cpu[d];
                    }
                    for d in 0..128 {
                        let v = if d < 32 {
                            let a = pos_f * inv_freqs[d];
                            tmp[d] * a.cos() - tmp[d + 32] * a.sin()
                        } else if d < 64 {
                            let a = pos_f * inv_freqs[d - 32];
                            tmp[d] * a.cos() + tmp[d - 32] * a.sin()
                        } else {
                            tmp[d]
                        };
                        q_rot[tok][h * 128 + d] = v * inv_sq;
                    }
                }
            }
            for blk in 0..n_hist {
                let kb = &blk_k_cpu[blk * 128..(blk + 1) * 128];
                let mut best_t = 0.0f32;
                for tok in 0..(b_end - b0) {
                    let mut s_tok = 0.0f32;
                    for h in 0..4 {
                        let mut dp = 0.0f32;
                        for d in 0..128 {
                            dp += q_rot[tok][h * 128 + d] * kb[d];
                        }
                        s_tok += dp.max(0.0);
                    }
                    best_t = best_t.max(s_tok);
                }
                if best_t > best_cpu_sc {
                    best_cpu_sc = best_t;
                    best_cpu_blk = blk;
                }
            }
            assert!(
                uniq.contains(&(best_cpu_blk as u32)),
                "top CPU block {best_cpu_blk} missing from GPU top-512 in group {g}"
            );

            // Compute exact sparse attention on GPU's selected 512 blocks + local blocks for each token in group
            let first_local = (pos0 + b0) / 4;
            let last_local = (pos0 + b_end - 1) / 4;
            let mut visit_t = Vec::with_capacity((512 + 2) * 4);
            for &blk in sel {
                for off in 0..4 {
                    visit_t.push(blk as usize * 4 + off);
                }
            }
            for lb in first_local..=last_local {
                for off in 0..4 {
                    visit_t.push(lb * 4 + off);
                }
            }
            for bi in b0..b_end {
                let sl = pos0 + bi + 1;
                for hq in 0..16 {
                    let hkv = hq >> 3;
                    let mut scores = Vec::with_capacity(visit_t.len());
                    let mut mx = f32::NEG_INFINITY;
                    for &t in &visit_t {
                        if t < sl {
                            let mut dot = 0.0f32;
                            for d in 0..256 {
                                dot += q_cpu[bi * 4096 + hq * 256 + d] * k_cpu[(hkv * tot_seq + t) * 256 + d];
                            }
                            let sc = dot * 0.0625;
                            mx = mx.max(sc);
                            scores.push((t, sc));
                        }
                    }
                    let mut sum = 0.0f32;
                    let mut acc = [0.0f32; 256];
                    for (t, sc) in scores {
                        let p = (sc - mx).exp();
                        sum += p;
                        for d in 0..256 {
                            acc[d] += p * v_cpu[(hkv * tot_seq + t) * 256 + d];
                        }
                    }
                    for d in 0..256 {
                        let g_sig = 1.0 / (1.0 + (-qraw_cpu[bi * 8192 + hq * 512 + 256 + d]).exp());
                        let ref_v = (acc[d] / sum) * g_sig;
                        max_err = max_err.max((got[bi * 4096 + hq * 256 + d] - ref_v).abs());
                    }
                }
            }
        }
        assert!(max_err < 3e-3, "q4_fa_attn_batch_qsa max_err={max_err}");
        eprintln!(
            "q4_fa_attn_batch_qsa Sparse QSA Prefill: max_err={max_err:.6}, max_threads_per_tg={}, tg_mem={}",
            p_qsa.maxTotalThreadsPerThreadgroup(),
            p_qsa.staticThreadgroupMemoryLength()
        );
    }

    #[test]
    fn qwen4_fa_idx_parallel_matches_cpu_exact() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let inv_freqs: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 10_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();
        let freqs = inv_freqs.iter().map(|v| format!("{v:.9e}f")).collect::<Vec<_>>().join(", ");
        let hdr = format!(
            "#define Q4_NUM_LAYERS 40u\n\
             #define Q4_HIDDEN_SIZE 2048u\n\
             #define Q4_HC_DIM 8192u\n\
             #define Q4_NUM_EXPERTS 256u\n\
             #define Q4_EXPERT_INTER 512u\n\
             #define Q4_VOCAB_SIZE 248320u\n\
             #define Q4_KV_INT8 0\n\
             #define Q4_ROPE_THETA 10000000.0f\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        let lib = ctx.compile_library(&format!("{hdr}{QWEN4_SHADER}")).expect("compile qwen4.metal");
        let p_raw = ctx.make_pipeline(&lib, "q4_fa_idx_raw_batch", false, None).expect("p_raw");
        let p_blk = ctx.make_pipeline(&lib, "q4_fa_idx_blk_batch", false, None).expect("p_blk");

        // Cross a 256-token page boundary with pos0 % 4 != 0:
        // pos0 = 254 (block 63 has pre-existing raw_k at 252, 253 and new writes at 254, 255!)
        // B = 11 -> tokens 254..264 -> completed blocks: 63 (252..255), 64 (256..259), 65 (260..263)!
        let pos0: usize = 254;
        let b: usize = 11;
        let first_blk = pos0 / 4; // 63
        let end_blk = (pos0 + b) / 4; // 66
        let num_blks = end_blk - first_blk; // 3

        let b_idx_qk = ctx.alloc_shared(b * 640 * 4).unwrap();
        let b_knorm = ctx.alloc_shared(128 * 4).unwrap();
        let b_raw_tbl = ctx.alloc_shared(16).unwrap();
        let b_blk_tbl = ctx.alloc_shared(16).unwrap();
        let raw_p0 = ctx.alloc_shared(256 * 128 * 2).unwrap();
        let raw_p1 = ctx.alloc_shared(256 * 128 * 2).unwrap();
        let blk_p0 = ctx.alloc_shared(64 * 128 * 2).unwrap();
        let blk_p1 = ctx.alloc_shared(64 * 128 * 2).unwrap();
        let b_args = ctx.alloc_shared(64).unwrap();
        ctx.commit_residency();

        let f32_to_f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let frac = bits & 0x7F_FFFF;
            if exp <= 0 { sign } else if exp >= 31 { sign | 0x7BFF }
            else { sign | ((exp as u16) << 10) | ((frac >> 13) as u16) }
        };
        let f16_to_f32 = |h: u16| -> f32 {
            let s = ((h >> 15) & 1) as u32;
            let e = ((h >> 10) & 0x1F) as u32;
            let f = (h & 0x3FF) as u32;
            let bits = if e == 0 {
                if f == 0 { s << 31 } else {
                    let mut m = f;
                    let mut exp = 127 - 14;
                    while (m & 0x400) == 0 { m <<= 1; exp -= 1; }
                    (s << 31) | (exp << 23) | ((m & 0x3FF) << 13)
                }
            } else if e == 31 {
                (s << 31) | (0xFF << 23) | (f << 13)
            } else {
                (s << 31) | ((e + 127 - 15) << 23) | (f << 13)
            };
            f32::from_bits(bits)
        };

        let mut rng: u64 = 0xabcd_1234_5678_9ef0;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 1.5
        };

        // Pre-populate raw_k for tokens 252 and 253 on page 0
        let mut raw_cpu = vec![0.0f32; 265 * 128];
        for pos in 252..254 {
            for d in 0..128 {
                let v = next_f();
                let h = f32_to_f16(v);
                buf_slice_mut::<u16>(&raw_p0, 256 * 128)[pos * 128 + d] = h;
                raw_cpu[pos * 128 + d] = f16_to_f32(h);
            }
        }
        let mut idx_qk_cpu = vec![0.0f32; b * 640];
        for bi in 0..b {
            for d in 0..128 {
                let v = next_f();
                idx_qk_cpu[bi * 640 + 512 + d] = v;
                raw_cpu[(pos0 + bi) * 128 + d] = f16_to_f32(f32_to_f16(v));
            }
        }
        let knorm_cpu: Vec<f32> = (0..128).map(|_| 0.9 + next_f() * 0.2).collect();
        buf_slice_mut::<f32>(&b_idx_qk, idx_qk_cpu.len()).copy_from_slice(&idx_qk_cpu);
        buf_slice_mut::<f32>(&b_knorm, 128).copy_from_slice(&knorm_cpu);
        buf_slice_mut::<u64>(&b_raw_tbl, 2).copy_from_slice(&[raw_p0.gpuAddress(), raw_p1.gpuAddress()]);
        buf_slice_mut::<u64>(&b_blk_tbl, 2).copy_from_slice(&[blk_p0.gpuAddress(), blk_p1.gpuAddress()]);
        buf_slice_mut::<BatchArgs>(&b_args, 1)[0] = BatchArgs {
            b: b as u32, m: 128, k: 640, pos0: pos0 as u32, max_seq: 512, eps: 1e-6, add_residual: 0, _pad: 0,
        };

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_raw);
        ctx.bind_buf(&b_idx_qk, 0, 0);
        ctx.bind_buf(&b_knorm, 0, 1);
        ctx.bind_buf(&b_raw_tbl, 0, 2);
        ctx.bind_buf(&b_blk_tbl, 0, 3);
        ctx.bind_buf(&b_args, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(128, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_blk);
        ctx.bind_buf(&b_idx_qk, 0, 0);
        ctx.bind_buf(&b_knorm, 0, 1);
        ctx.bind_buf(&b_raw_tbl, 0, 2);
        ctx.bind_buf(&b_blk_tbl, 0, 3);
        ctx.bind_buf(&b_args, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_blks, 1, 1), mtl_size(128, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let mut max_err = 0.0f32;
        for blk in first_blk..end_blk {
            let mut avg = [0.0f32; 128];
            for d in 0..128 {
                avg[d] = 0.25 * (
                    raw_cpu[(blk * 4 + 0) * 128 + d]
                    + raw_cpu[(blk * 4 + 1) * 128 + d]
                    + raw_cpu[(blk * 4 + 2) * 128 + d]
                    + raw_cpu[(blk * 4 + 3) * 128 + d]
                );
            }
            let sq: f32 = avg.iter().map(|x| x * x).sum();
            let inv_rms = 1.0 / (sq / 128.0 + 1e-6).sqrt();
            let mut normed = [0.0f32; 128];
            for d in 0..128 {
                normed[d] = avg[d] * inv_rms * knorm_cpu[d];
            }
            let blk_pos = (blk * 4) as f32;
            let got_page = if (blk >> 6) == 0 {
                buf_slice::<u16>(&blk_p0, 64 * 128)
            } else {
                buf_slice::<u16>(&blk_p1, 64 * 128)
            };
            for d in 0..128 {
                let ref_v = if d < 32 {
                    let a = blk_pos * inv_freqs[d];
                    normed[d] * a.cos() - normed[d + 32] * a.sin()
                } else if d < 64 {
                    let a = blk_pos * inv_freqs[d - 32];
                    normed[d] * a.cos() + normed[d - 32] * a.sin()
                } else {
                    normed[d]
                };
                let got_v = f16_to_f32(got_page[(blk & 63) * 128 + d]);
                max_err = max_err.max((got_v - ref_v).abs());
            }
        }
        assert!(max_err < 3e-3, "q4_fa_idx parallel max_err={max_err}");
        eprintln!("q4_fa_idx_raw_batch + q4_fa_idx_blk_batch parallel: max_err={max_err:.6}");
    }

    #[test]
    fn qwen4_prefill_fast_kernels_match_cpu_exact() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let inv_freqs: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 10_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();
        let freqs = inv_freqs.iter().map(|v| format!("{v:.9e}f")).collect::<Vec<_>>().join(", ");
        let hdr = format!(
            "#define Q4_NUM_LAYERS 40u\n\
             #define Q4_HIDDEN_SIZE 2048u\n\
             #define Q4_HC_DIM 8192u\n\
             #define Q4_NUM_EXPERTS 256u\n\
             #define Q4_EXPERT_INTER 512u\n\
             #define Q4_VOCAB_SIZE 248320u\n\
             #define Q4_KV_INT8 0\n\
             #define Q4_ROPE_THETA 10000000.0f\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             #define Q4_OUTPUT_GATE_SIGMOID 1\n\
             #define Q4_NE_BITS 4u\n\
             #define Q4_NE_GS 64u\n\
             #define Q4_EGU_BITS 4u\n\
             #define Q4_EGU_GS 64u\n\
             #define Q4_EDN_BITS 4u\n\
             #define Q4_EDN_GS 64u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        let lib = ctx.compile_library(&format!("{hdr}{QWEN4_SHADER}")).expect("compile");
        let p_gemm128 = ctx.make_pipeline(&lib, "q4_gemm_mma_64x128", false, None).unwrap();
        let p_dn_norm = ctx.make_pipeline(&lib, "q4_deltanet_norm_batch", false, None).unwrap();
        let p_hc_comb = ctx.make_pipeline(&lib, "q4_hc_combine_batch", false, None).unwrap();
        let p_hc_inj = ctx.make_pipeline(&lib, "q4_hc_inject_add_batch", false, None).unwrap();
        assert_eq!(p_gemm128.maxTotalThreadsPerThreadgroup(), 1024);

        // 1. Test q4_gemm_mma_64x128 on both full (64x128) and boundary tiles: B=67, M=135, K=128
        let (b_g, m_g, k_g) = (67usize, 135usize, 128usize);
        let ng = k_g / 64;
        let row_bytes = ng * 36;
        let b_w = ctx.alloc_shared(m_g * row_bytes).unwrap();
        let b_x = ctx.alloc_shared(b_g * k_g * 4).unwrap();
        let b_y = ctx.alloc_shared(b_g * m_g * 4).unwrap();
        let b_args = ctx.alloc_shared(64).unwrap();

        // 2. Test q4_deltanet_norm_batch: B=5, 32 heads x 128
        let b_n = 5usize;
        let b_ao = ctx.alloc_shared(b_n * 4096 * 4).unwrap();
        let b_ao_f16 = ctx.alloc_shared(b_n * 4096 * 2).unwrap();
        let b_z = ctx.alloc_shared(b_n * 4096 * 4).unwrap();
        let b_nw = ctx.alloc_shared(128 * 4).unwrap();

        // 3. Test q4_hc_combine_batch + q4_hc_inject_add_batch: B=3
        let b_hc = 3usize;
        let b_wup = ctx.alloc_shared(b_hc * 8192 * 4).unwrap();
        let b_norm = ctx.alloc_shared(b_hc * 8192 * 4).unwrap();
        let b_xout = ctx.alloc_shared(b_hc * 2048 * 4).unwrap();
        let b_xout_f16 = ctx.alloc_shared(b_hc * 2048 * 2).unwrap();
        let b_hhc = ctx.alloc_shared(b_hc * 8192 * 4).unwrap();
        let b_bout = ctx.alloc_shared(b_hc * 2048 * 4).unwrap();
        let b_inj = ctx.alloc_shared(b_hc * 4 * 4).unwrap();
        ctx.commit_residency();

        // Populate Q4 weights & X deterministically
        let mut w_cpu = vec![0.0f32; m_g * k_g];
        let w_raw = buf_slice_mut::<u8>(&b_w, m_g * row_bytes);
        for row in 0..m_g {
            let p = &mut w_raw[row * row_bytes..(row + 1) * row_bytes];
            for g in 0..ng {
                let sc = 0.03125f32 * (1.0 + ((row + g) % 5) as f32 * 0.25);
                let bi = -0.25f32 + ((row * 3 + g) % 7) as f32 * 0.0625;
                let sc_bf = (sc.to_bits() >> 16) as u16;
                let bi_bf = (bi.to_bits() >> 16) as u16;
                let sc_exact = f32::from_bits((sc_bf as u32) << 16);
                let bi_exact = f32::from_bits((bi_bf as u32) << 16);
                p[g * 4..g * 4 + 2].copy_from_slice(&sc_bf.to_le_bytes());
                p[g * 4 + 2..g * 4 + 4].copy_from_slice(&bi_bf.to_le_bytes());
                for wi in 0..8 {
                    let mut word = 0u32;
                    for ni in 0..8 {
                        let q = ((row * 17 + g * 13 + wi * 7 + ni * 3) & 15) as u32;
                        word |= q << (ni * 4);
                        w_cpu[row * k_g + g * 64 + wi * 8 + ni] = (q as f32) * sc_exact + bi_exact;
                    }
                    let off = ng * 4 + g * 32 + wi * 4;
                    p[off..off + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        let x_s = buf_slice_mut::<f32>(&b_x, b_g * k_g);
        for i in 0..x_s.len() {
            x_s[i] = (((i * 29 + 7) % 101) as f32 - 50.0) * 0.02;
        }
        buf_slice_mut::<BatchArgs>(&b_args, 1)[0] = BatchArgs {
            b: b_g as u32, m: m_g as u32, k: k_g as u32, pos0: 0, max_seq: 1024, eps: 1e-6, add_residual: 0, _pad: 0,
        };
        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_gemm128);
        ctx.bind_buf(&b_w, 0, 0); ctx.bind_buf(&b_x, 0, 1); ctx.bind_buf(&b_y, 0, 2); ctx.bind_buf(&b_args, 0, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((m_g + 127) / 128, (b_g + 63) / 64, 1),
            mtl_size(256, 1, 1),
        );
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let y_got = buf_slice::<f32>(&b_y, b_g * m_g);
        let mut gemm_err = 0.0f32;
        for bi in 0..b_g {
            for mi in 0..m_g {
                let mut acc = 0.0f32;
                for ki in 0..k_g {
                    acc += x_s[bi * k_g + ki] * w_cpu[mi * k_g + ki];
                }
                gemm_err = gemm_err.max((y_got[bi * m_g + mi] - acc).abs());
            }
        }
        assert!(gemm_err < 2e-2, "q4_gemm_mma_64x128 max_err={gemm_err}");

        // Verify q4_deltanet_norm_batch
        let ao_orig: Vec<f32> = (0..b_n * 4096).map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.03).collect();
        let z_orig: Vec<f32> = (0..b_n * 4096).map(|i| (((i * 31 + 5) % 89) as f32 - 44.0) * 0.05).collect();
        let nw_orig: Vec<f32> = (0..128).map(|i| 0.5 + (i as f32) * 0.01).collect();
        buf_slice_mut::<f32>(&b_ao, b_n * 4096).copy_from_slice(&ao_orig);
        buf_slice_mut::<f32>(&b_z, b_n * 4096).copy_from_slice(&z_orig);
        buf_slice_mut::<f32>(&b_nw, 128).copy_from_slice(&nw_orig);
        buf_slice_mut::<BatchArgs>(&b_args, 1)[0] = BatchArgs {
            b: b_n as u32, m: 4096, k: 128, pos0: 0, max_seq: 1024, eps: 1e-6, add_residual: 0, _pad: 0,
        };
        let cb2 = ctx.new_command_buffer4().unwrap();
        let enc2 = cb2.computeCommandEncoder().unwrap();
        enc2.setComputePipelineState(&p_dn_norm);
        ctx.bind_buf(&b_ao, 0, 0); ctx.bind_buf(&b_z, 0, 1); ctx.bind_buf(&b_nw, 0, 2); ctx.bind_buf(&b_args, 0, 3);
        ctx.bind_buf(&b_ao_f16, 0, 4);
        enc2.setArgumentTable(Some(&ctx.arg_table));
        enc2.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b_n, 1), mtl_size(256, 1, 1));
        enc2.endEncoding();
        ctx.submit_and_wait4(&cb2).unwrap();

        let ao_got = buf_slice::<f32>(&b_ao, b_n * 4096);
        let mut norm_err = 0.0f32;
        for bi in 0..b_n {
            for h in 0..32 {
                let base = bi * 4096 + h * 128;
                let sq: f32 = ao_orig[base..base + 128].iter().map(|v| v * v).sum();
                let inv = 1.0 / (sq / 128.0 + 1e-6).sqrt();
                for d in 0..128 {
                    let ref_v = ao_orig[base + d] * inv * nw_orig[d] / (1.0 + (-z_orig[base + d]).exp());
                    norm_err = norm_err.max((ao_got[base + d] - ref_v).abs());
                }
            }
        }
        assert!(norm_err < 1e-5, "q4_deltanet_norm_batch float4 max_err={norm_err}");

        // Verify q4_hc_combine_batch + q4_hc_inject_add_batch
        let wup_cpu: Vec<f32> = (0..b_hc * 8192).map(|i| (((i * 11 + 1) % 71) as f32 - 35.0) * 0.04).collect();
        let norm_cpu: Vec<f32> = (0..b_hc * 8192).map(|i| (((i * 23 + 9) % 83) as f32 - 41.0) * 0.03).collect();
        let mut hhc_cpu: Vec<f32> = (0..b_hc * 8192).map(|i| ((i % 53) as f32 - 26.0) * 0.02).collect();
        let bout_cpu: Vec<f32> = (0..b_hc * 2048).map(|i| ((i % 47) as f32 - 23.0) * 0.05).collect();
        let inj_cpu: Vec<f32> = (0..b_hc * 4).map(|i| 0.25 + (i as f32) * 0.1).collect();
        buf_slice_mut::<f32>(&b_wup, b_hc * 8192).copy_from_slice(&wup_cpu);
        buf_slice_mut::<f32>(&b_norm, b_hc * 8192).copy_from_slice(&norm_cpu);
        buf_slice_mut::<f32>(&b_hhc, b_hc * 8192).copy_from_slice(&hhc_cpu);
        buf_slice_mut::<f32>(&b_bout, b_hc * 2048).copy_from_slice(&bout_cpu);
        buf_slice_mut::<f32>(&b_inj, b_hc * 4).copy_from_slice(&inj_cpu);
        buf_slice_mut::<BatchArgs>(&b_args, 1)[0] = BatchArgs {
            b: b_hc as u32, m: 2048, k: 8192, pos0: 0, max_seq: 1024, eps: 1e-6, add_residual: 0, _pad: 0,
        };
        let cb3 = ctx.new_command_buffer4().unwrap();
        let enc3 = cb3.computeCommandEncoder().unwrap();
        enc3.setComputePipelineState(&p_hc_comb);
        ctx.bind_buf(&b_wup, 0, 0); ctx.bind_buf(&b_norm, 0, 1); ctx.bind_buf(&b_xout, 0, 2); ctx.bind_buf(&b_args, 0, 3);
        ctx.bind_buf(&b_xout_f16, 0, 4);
        enc3.setArgumentTable(Some(&ctx.arg_table));
        enc3.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2, b_hc, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc3);
        enc3.setComputePipelineState(&p_hc_inj);
        ctx.bind_buf(&b_hhc, 0, 0); ctx.bind_buf(&b_bout, 0, 1); ctx.bind_buf(&b_inj, 0, 2); ctx.bind_buf(&b_args, 0, 3);
        enc3.setArgumentTable(Some(&ctx.arg_table));
        enc3.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2, b_hc, 1), mtl_size(256, 1, 1));
        enc3.endEncoding();
        ctx.submit_and_wait4(&cb3).unwrap();

        let xout_got = buf_slice::<f32>(&b_xout, b_hc * 2048);
        let hhc_got = buf_slice::<f32>(&b_hhc, b_hc * 8192);
        let mut hc_err = 0.0f32;
        for bi in 0..b_hc {
            for j in 0..2048 {
                let mut s = 0.0f32;
                for st in 0..4 {
                    let idx = bi * 8192 + st * 2048 + j;
                    s += norm_cpu[idx] / (1.0 + (-wup_cpu[idx]).exp());
                    hhc_cpu[idx] += bout_cpu[bi * 2048 + j] * inj_cpu[bi * 4 + st];
                    hc_err = hc_err.max((hhc_got[idx] - hhc_cpu[idx]).abs());
                }
                hc_err = hc_err.max((xout_got[bi * 2048 + j] - s * 0.25).abs());
            }
        }
        assert!(hc_err < 1e-5, "q4_hc float4 kernels max_err={hc_err}");
        eprintln!("q4_prefill_fast_kernels exact parity: gemm128={gemm_err:.6}, dn_norm={norm_err:.6}, hc={hc_err:.6}");
    }

    #[test]
    // universal-law:waived(UL-02: opt-in Apple Silicon GPU prefill profiling harness run with --ignored --nocapture)
    #[ignore]
    fn profile_qwen4_prefill_b1024_breakdown() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let inv_freqs: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 10_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();
        let freqs = inv_freqs.iter().map(|v| format!("{v:.9e}f")).collect::<Vec<_>>().join(", ");
        let hdr = format!(
            "#define Q4_NUM_LAYERS 40u\n\
             #define Q4_HIDDEN_SIZE 2048u\n\
             #define Q4_HC_DIM 8192u\n\
             #define Q4_NUM_EXPERTS 256u\n\
             #define Q4_EXPERT_INTER 512u\n\
             #define Q4_VOCAB_SIZE 248320u\n\
             #define Q4_KV_INT8 1\n\
             #define Q4_ROPE_THETA 10000000.0f\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             #define Q4_OUTPUT_GATE_SIGMOID 1\n\
             #define Q4_NE_BITS 4u\n\
             #define Q4_NE_GS 64u\n\
             #define Q4_NE_GB 36u\n\
             #define Q4_EGU_BITS 4u\n\
             #define Q4_EGU_GS 64u\n\
             #define Q4_EGU_GB 36u\n\
             #define Q4_EDN_BITS 4u\n\
             #define Q4_EDN_GS 64u\n\
             #define Q4_EDN_GB 36u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        let lib = ctx.compile_library(&format!("{hdr}{QWEN4_SHADER}")).expect("compile");
        let p_gemm = ctx.make_pipeline(&lib, "q4_gemm_mma_f16x", false, None).unwrap();
        let p_gemm128 = ctx.make_pipeline(&lib, "q4_gemm_mma_64x128_f16x", false, None).unwrap();
        eprintln!(
            "q4_gemm_mma: max_tg={} tg_mem={} | q4_gemm_mma_64x128: max_tg={} tg_mem={}",
            p_gemm.maxTotalThreadsPerThreadgroup(),
            p_gemm.staticThreadgroupMemoryLength(),
            p_gemm128.maxTotalThreadsPerThreadgroup(),
            p_gemm128.staticThreadgroupMemoryLength()
        );
        let p_dn_conv = ctx.make_pipeline(&lib, "q4_deltanet_conv_batch", false, None).unwrap();
        let p_dn = ctx.make_pipeline(&lib, "q4_deltanet_batch", false, None).unwrap();
        let p_dn_norm = ctx.make_pipeline(&lib, "q4_deltanet_norm_batch", false, None).unwrap();
        let qsa_sel = QsaPrefillSelect::new(&ctx, &lib);
        let p_qsa_attn = ctx.make_pipeline(&lib, "q4_fa_attn_batch_qsa", false, None).unwrap();
        let p_moe_gu = ctx.make_pipeline(&lib, "q4_moe_gate_up_bucket_mma", false, None).unwrap();
        let p_moe_dn = ctx.make_pipeline(&lib, "q4_moe_down_bucket_mma", false, None).unwrap();
        let p_moe_red = ctx.make_pipeline(&lib, "q4_moe_reduce_inject_batch", false, None).unwrap();

        let b = 1024usize;
        let mma_y = (b + 63) / 64;

        // Allocate synthetic buffers sized for B=1024
        let w_big = ctx.alloc_shared(8192 * 256 * 36).unwrap(); // 75 MB weight scratch
        let x_big = ctx.alloc_shared(b * 8192 * 4).unwrap();
        let y_big = ctx.alloc_shared(b * 8192 * 4).unwrap();
        let z_big = ctx.alloc_shared(b * 4096 * 4).unwrap();
        let a_in = ctx.alloc_shared(b * 32 * 4).unwrap();
        let b_in = ctx.alloc_shared(b * 32 * 4).unwrap();
        let a_log = ctx.alloc_shared(32 * 4).unwrap();
        let dt_bias = ctx.alloc_shared(32 * 4).unwrap();
        let conv_w = ctx.alloc_shared(8192 * 4 * 4).unwrap();
        let conv_st = ctx.alloc_shared(8192 * 3 * 4).unwrap();
        let dn_st = ctx.alloc_shared(32 * 128 * 128 * 4).unwrap();
        let norm_w = ctx.alloc_shared(128 * 4).unwrap();
        let args = ctx.alloc_shared(64).unwrap();

        // MoE realistic buckets: 1024 * 8 = 8192 assignments uniformly across 256 experts -> 32 tokens/expert + shared(1024 = 32 tiles) -> 288 tiles
        let sw_gu = ctx.alloc_shared(256 * 512 * 32 * 36 * 2).unwrap();
        let sh_gu = ctx.alloc_shared(512 * 32 * 36 * 2).unwrap();
        let sw_dn = ctx.alloc_shared(256 * 2048 * 8 * 36).unwrap();
        let sh_dn = ctx.alloc_shared(2048 * 8 * 36).unwrap();
        let exp_counts = ctx.alloc_shared(256 * 4).unwrap();
        let exp_offsets = ctx.alloc_shared(256 * 4).unwrap();
        let bucket_tok = ctx.alloc_shared(b * 8 * 4).unwrap();
        let bucket_slot = ctx.alloc_shared(b * 8 * 4).unwrap();
        let moe_tiles = ctx.alloc_shared(512 * 8).unwrap();
        let inter = ctx.alloc_shared(b * 9 * 512 * 4).unwrap();
        let down_tmp = ctx.alloc_shared(b * 9 * 2048 * 4).unwrap();
        let top_w = ctx.alloc_shared(b * 9 * 4).unwrap();
        let hc_inj = ctx.alloc_shared(b * 4 * 4).unwrap();

        // QSA buffers for pos0=16384 and pos0=65536
        let idx_qk = ctx.alloc_shared(b * 640 * 4).unwrap();
        let idx_qn = ctx.alloc_shared(128 * 4).unwrap();
        let blk_page = ctx.alloc_shared(64 * 128 * 2).unwrap();
        let blk_tbl = ctx.alloc_shared(512 * 8).unwrap();
        let qsa_scores = ctx.alloc_shared(256 * 16640 * 4).unwrap();
        let qsa_blocks = ctx.alloc_shared(256 * 512 * 4).unwrap();
        let qsa_iq = ctx.alloc_shared_zeroed((b + 16) * 4 * 128 * 2).unwrap();
        let qsa_args = ctx.alloc_shared(64 * 64).unwrap();
        let kv_page = ctx.alloc_shared(256 * 2 * (256 + 16)).unwrap();
        let kv_tbl = ctx.alloc_shared(512 * 8).unwrap();
        ctx.commit_residency();

        for i in 0..256 {
            buf_slice_mut::<u32>(&exp_counts, 256)[i] = 32;
            buf_slice_mut::<u32>(&exp_offsets, 256)[i] = (i * 32) as u32;
        }
        let tiles_s = buf_slice_mut::<[u32; 2]>(&moe_tiles, 512);
        let mut nt = 0usize;
        for e in 0..256 {
            tiles_s[nt] = [e as u32, 0];
            nt += 1;
        }
        for t0 in (0..b).step_by(32) {
            tiles_s[nt] = [256, t0 as u32];
            nt += 1;
        }
        for i in 0..(b * 8) {
            buf_slice_mut::<u32>(&bucket_tok, b * 8)[i] = (i % b) as u32;
            buf_slice_mut::<u32>(&bucket_slot, b * 8)[i] = (i % 8) as u32;
        }
        for i in 0..512 {
            buf_slice_mut::<u64>(&blk_tbl, 512)[i] = blk_page.gpuAddress();
            buf_slice_mut::<u64>(&kv_tbl, 512)[i] = kv_page.gpuAddress();
        }
        for i in 0..(256 * 512) {
            buf_slice_mut::<u32>(&qsa_blocks, 256 * 512)[i] = (i % 512) as u32;
        }

        let mut time_op = |label: &str, mult: usize, f: &mut dyn FnMut(&mut Metal4Context, &ComputeEncoder)| -> f64 {
            // Warmup + 3 timed runs
            for run in 0..4 {
                let t0 = std::time::Instant::now();
                let cb = ctx.new_command_buffer4().unwrap();
                let enc = cb.computeCommandEncoder().unwrap();
                f(&mut ctx, &enc);
                enc.endEncoding();
                ctx.submit_and_wait4(&cb).unwrap();
                if run == 3 {
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!("{label:<34} 1x={ms:6.2} ms  ({mult:2}x = {:6.2} ms)", ms * mult as f64);
                    return ms * mult as f64;
                }
            }
            0.0
        };

        let mut total = 0.0;
        // 1. DeltaNet recurrence (30x)
        buf_slice_mut::<BatchArgs>(&args, 1)[0] = BatchArgs { b: b as u32, m: 4096, k: 2048, pos0: 0, max_seq: 65536, eps: 1e-6, add_residual: 0, _pad: 0 };
        total += time_op("q4_deltanet_batch", 30, &mut |ctx, enc| {
            enc.setComputePipelineState(&p_dn);
            ctx.bind_buf(&x_big, 0, 0); ctx.bind_buf(&a_in, 0, 1); ctx.bind_buf(&b_in, 0, 2);
            ctx.bind_buf(&a_log, 0, 3); ctx.bind_buf(&dt_bias, 0, 4); ctx.bind_buf(&dn_st, 0, 5);
            ctx.bind_buf(&y_big, 0, 6); ctx.bind_buf(&args, 0, 7);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(128, 1, 1), mtl_size(256, 1, 1));
        });
        // 2. DeltaNet conv1d (30x)
        buf_slice_mut::<BatchArgs>(&args, 1)[0] = BatchArgs { b: b as u32, m: 8192, k: 4, pos0: 0, max_seq: 65536, eps: 1e-6, add_residual: 0, _pad: 0 };
        total += time_op("q4_deltanet_conv_batch", 30, &mut |ctx, enc| {
            enc.setComputePipelineState(&p_dn_conv);
            ctx.bind_buf(&x_big, 0, 0); ctx.bind_buf(&conv_w, 0, 1); ctx.bind_buf(&conv_st, 0, 2);
            ctx.bind_buf(&y_big, 0, 3); ctx.bind_buf(&args, 0, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 256, 1, 1), mtl_size(256, 1, 1));
        });
        // 3. DeltaNet norm (30x)
        buf_slice_mut::<BatchArgs>(&args, 1)[0] = BatchArgs { b: b as u32, m: 4096, k: 128, pos0: 0, max_seq: 65536, eps: 1e-6, add_residual: 0, _pad: 0 };
        total += time_op("q4_deltanet_norm_batch", 30, &mut |ctx, enc| {
            enc.setComputePipelineState(&p_dn_norm);
            ctx.bind_buf(&y_big, 0, 0); ctx.bind_buf(&z_big, 0, 1); ctx.bind_buf(&norm_w, 0, 2);
            ctx.bind_buf(&args, 0, 3); ctx.bind_buf(&x_big, 0, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(4, b, 1), mtl_size(256, 1, 1));
        });
        // 4. GEMM MMA 64x64 vs 64x128 side-by-side!
        for (name, m, k, mult) in [
            ("gemm_mma64  8192x2048 (QKV/Q)", 8192u32, 2048u32, 40usize),
            ("gemm_mma64  4096x2048 (DN Z)", 4096, 2048, 30),
            ("gemm_mma64  2048x4096 (O proj)", 2048, 4096, 40),
            ("gemm_mma64  8192x256 (HC up)", 8192, 256, 80),
            ("gemm_mma64  260x8192 (HC down)", 260, 8192, 80),
        ] {
            buf_slice_mut::<BatchArgs>(&args, 1)[0] = BatchArgs { b: b as u32, m, k, pos0: 0, max_seq: 65536, eps: 1e-6, add_residual: 0, _pad: 0 };
            let ms64 = time_op(name, mult, &mut |ctx, enc| {
                enc.setComputePipelineState(&p_gemm);
                ctx.bind_buf(&w_big, 0, 0); ctx.bind_buf(&x_big, 0, 1); ctx.bind_buf(&y_big, 0, 2);
                ctx.bind_buf(&args, 0, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((m as usize + 63) / 64, mma_y, 1), mtl_size(256, 1, 1));
            });
            let ms128 = time_op(&name.replace("mma64 ", "mma128"), mult, &mut |ctx, enc| {
                enc.setComputePipelineState(&p_gemm128);
                ctx.bind_buf(&w_big, 0, 0); ctx.bind_buf(&x_big, 0, 1); ctx.bind_buf(&y_big, 0, 2);
                ctx.bind_buf(&args, 0, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((m as usize + 127) / 128, mma_y, 1), mtl_size(256, 1, 1));
            });
            total += if m >= 2048 { ms128 } else { ms64 };
        }
        // 5. MoE Gate+Up (40x), MoE Down (40x), MoE Reduce (40x)
        buf_slice_mut::<BatchArgs>(&args, 1)[0] = BatchArgs { b: b as u32, m: 512, k: 2048, pos0: 0, max_seq: 65536, eps: 1e-6, add_residual: 0, _pad: 0 };
        total += time_op("q4_moe_gate_up_bucket_mma", 40, &mut |ctx, enc| {
            enc.setComputePipelineState(&p_moe_gu);
            ctx.bind_buf(&sw_gu, 0, 0); ctx.bind_buf(&sh_gu, 0, 1); ctx.bind_buf(&x_big, 0, 2);
            ctx.bind_buf(&exp_counts, 0, 3); ctx.bind_buf(&exp_offsets, 0, 4); ctx.bind_buf(&bucket_tok, 0, 5);
            ctx.bind_buf(&bucket_slot, 0, 6); ctx.bind_buf(&inter, 0, 7); ctx.bind_buf(&args, 0, 8);
            ctx.bind_buf(&moe_tiles, 0, 9);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(16, nt, 1), mtl_size(128, 1, 1));
        });
        buf_slice_mut::<BatchArgs>(&args, 1)[0] = BatchArgs { b: b as u32, m: 2048, k: 512, pos0: 0, max_seq: 65536, eps: 1e-6, add_residual: 0, _pad: 0 };
        total += time_op("q4_moe_down_bucket_mma", 40, &mut |ctx, enc| {
            enc.setComputePipelineState(&p_moe_dn);
            ctx.bind_buf(&sw_dn, 0, 0); ctx.bind_buf(&sh_dn, 0, 1); ctx.bind_buf(&inter, 0, 2);
            ctx.bind_buf(&exp_counts, 0, 3); ctx.bind_buf(&exp_offsets, 0, 4); ctx.bind_buf(&bucket_tok, 0, 5);
            ctx.bind_buf(&bucket_slot, 0, 6); ctx.bind_buf(&down_tmp, 0, 7); ctx.bind_buf(&args, 0, 8);
            ctx.bind_buf(&moe_tiles, 0, 9);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, nt, 1), mtl_size(128, 1, 1));
        });
        buf_slice_mut::<BatchArgs>(&args, 1)[0] = BatchArgs { b: b as u32, m: 2048, k: 9, pos0: 0, max_seq: 65536, eps: 1e-6, add_residual: 0, _pad: 0 };
        total += time_op("q4_moe_reduce_inject_batch", 40, &mut |ctx, enc| {
            enc.setComputePipelineState(&p_moe_red);
            ctx.bind_buf(&down_tmp, 0, 0); ctx.bind_buf(&top_w, 0, 1); ctx.bind_buf(&hc_inj, 0, 2);
            ctx.bind_buf(&x_big, 0, 3); ctx.bind_buf(&args, 0, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2, b, 1), mtl_size(256, 1, 1));
        });
        // 6. QSA select + QSA attn at pos0=16384 (10x) and pos0=65536 (10x)
        for pos0 in [16384u32, 65536u32] {
            let sel_ms = time_op(&format!("q4_fa_qsa_select pos0={pos0}"), 10, &mut |ctx, enc| {
                qsa_sel.encode(
                    ctx, enc, &idx_qk, &idx_qn, &qsa_iq, &blk_tbl, &qsa_scores, &qsa_blocks, &qsa_args,
                    b, pos0 as usize, 256 * 16640,
                );
            });
            buf_slice_mut::<BatchArgs>(&args, 1)[0] = BatchArgs { b: b as u32, m: 4096, k: 256, pos0, max_seq: 131072, eps: 1e-6, add_residual: 0, _pad: 0 };
            let attn_ms = time_op(&format!("q4_fa_attn_qsa   pos0={pos0}"), 10, &mut |ctx, enc| {
                enc.setComputePipelineState(&p_qsa_attn);
                ctx.bind_buf(&z_big, 0, 0); ctx.bind_buf(&x_big, 0, 1); ctx.bind_buf(&kv_tbl, 0, 2);
                ctx.bind_buf(&kv_tbl, 0, 3); ctx.bind_buf(&y_big, 0, 4); ctx.bind_buf(&args, 0, 5);
                ctx.bind_buf(&qsa_blocks, 0, 6); ctx.bind_buf(&x_big, 0, 7);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(2, 256, 1), mtl_size(256, 1, 1));
            });
            if pos0 == 16384 {
                total += sel_ms + attn_ms;
            }
        }
        eprintln!("=== ACCOUNTED TOTAL (pos0=16384, B=1024): {total:.2} ms ({:.1} tok/s) ===", 1024.0 / (total / 1000.0));
    }

    #[test]
    fn dflash2_controller_adapts_verify_width_and_latency_seeds_by_device() {
        let high_conf = [0.99f32; 7];

        let base = crate::device::DeviceProfile::from_hardware(
            "Apple M4",
            10,
            16,
            10_922,
            true,
            true,
            false,
            true,
        );
        let c_base = Dflash2AdaptiveController::for_device(&base);
        assert_eq!(c_base.choose_k(&high_conf, 7), 3, "Base tier must cap verify width at B=4 (k=3)");
        assert!(c_base.choose_lookup_k(0.95, 7, true).unwrap() <= 3);
        assert!(c_base.verify_ms[1] > 40.0, "120 GB/s Base seed should scale verify latency above M3 Ultra");

        let pro = crate::device::DeviceProfile::from_hardware(
            "Apple M3 Pro",
            18,
            36,
            24_576,
            true,
            true,
            false,
            true,
        );
        let c_pro = Dflash2AdaptiveController::for_device(&pro);
        assert_eq!(c_pro.choose_k(&high_conf, 7), 5, "Pro tier must cap verify width at B=6 (k=5)");

        let ultra = crate::device::DeviceProfile::from_hardware(
            "Apple M3 Ultra",
            60,
            96,
            79_626,
            true,
            true,
            false,
            true,
        );
        let c_ultra = Dflash2AdaptiveController::for_device(&ultra);
        assert_eq!(c_ultra.choose_k(&high_conf, 7), 7, "Ultra tier must allow full B=8 (k=7)");
        assert!((c_ultra.verify_ms[1] - 9.3).abs() < 1e-6);
    }

    #[test]
    fn qwen4_kv_q4_write_and_attn_match_fp32_reference() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let inv_freqs: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 10_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();
        let freqs = inv_freqs
            .iter()
            .map(|v| format!("{v:.9e}f"))
            .collect::<Vec<_>>()
            .join(", ");
        let hdr = format!(
            "#define Q4_OUTPUT_GATE_SIGMOID 1\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             #define Q4_NE_BITS 4u\n\
             #define Q4_EGU_BITS 4u\n\
             #define Q4_EDN_BITS 4u\n\
             #define Q4_KV_INT8 0\n\
             #define Q4_KV_Q4 1\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        let lib = ctx
            .compile_library(&format!("{hdr}{QWEN4_SHADER}"))
            .expect("compile qwen4.metal with Q4_KV_Q4=1");
        let _spec_lib = ctx
            .compile_library(&format!("{hdr}{QWEN4_SPEC_SHADER}"))
            .expect("compile qwen4_spec.metal with Q4_KV_Q4=1");
        let p_qk = ctx
            .make_pipeline(&lib, "q4_fa_qk_rope_batch", false, None)
            .expect("p_qk");
        let p_attn = ctx
            .make_pipeline(&lib, "q4_fa_attn_batch", false, None)
            .expect("p_attn");
        assert_eq!(
            p_attn.maxTotalThreadsPerThreadgroup(),
            1024,
            "q4_fa_attn_batch with Q4_KV_Q4 must not spill registers"
        );

        // Verify 68.75% KV page RAM savings vs FP16 and 41.2% vs Int8
        let q4_page_bytes = 2 * QWEN4_KV_PAGE_TOKENS * 160;
        let i8_page_bytes = 2 * QWEN4_KV_PAGE_TOKENS * 272;
        let f16_page_bytes = 2 * QWEN4_KV_PAGE_TOKENS * 512;
        assert_eq!(q4_page_bytes, 81_920);
        assert!(q4_page_bytes * 100 / f16_page_bytes == 31);
        assert!(q4_page_bytes < i8_page_bytes);

        // Cross a 256-token page boundary (B = 270 -> page 0 full + 14 tokens on page 1)
        let b: usize = 270;
        let n_pages = (b + 255) / 256;
        let b_qraw = ctx.alloc_shared(b * 8192 * 4).unwrap();
        let b_kraw = ctx.alloc_shared(b * 512 * 4).unwrap();
        let b_vraw = ctx.alloc_shared(b * 512 * 4).unwrap();
        let b_qnorm = ctx.alloc_shared(256 * 4).unwrap();
        let b_knorm = ctx.alloc_shared(256 * 4).unwrap();
        let b_qrope = ctx.alloc_shared(b * 4096 * 4).unwrap();
        let b_out = ctx.alloc_shared(b * 4096 * 4).unwrap();
        let b_out_f16 = ctx.alloc_shared(b * 4096 * 2).unwrap();
        let b_ktbl = ctx.alloc_shared(n_pages * 8).unwrap();
        let b_vtbl = ctx.alloc_shared(n_pages * 8).unwrap();
        let mut k_pages = Vec::with_capacity(n_pages);
        let mut v_pages = Vec::with_capacity(n_pages);
        for _ in 0..n_pages {
            k_pages.push(ctx.alloc_shared(q4_page_bytes).unwrap());
            v_pages.push(ctx.alloc_shared(q4_page_bytes).unwrap());
        }
        let b_args = ctx.alloc_shared(64).unwrap();
        let b_mrope = ctx.alloc_shared(16).unwrap();
        ctx.commit_residency();

        let mut rng: u64 = 0x51a7_c0de_f00d_beef;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0
        };
        let qraw_cpu: Vec<f32> = (0..b * 8192).map(|_| next_f()).collect();
        let kraw_cpu: Vec<f32> = (0..b * 512).map(|_| next_f()).collect();
        let vraw_cpu: Vec<f32> = (0..b * 512).map(|_| next_f()).collect();
        let qnorm_cpu: Vec<f32> = (0..256).map(|_| 0.8 + next_f() * 0.2).collect();
        let knorm_cpu: Vec<f32> = (0..256).map(|_| 0.8 + next_f() * 0.2).collect();

        buf_slice_mut::<f32>(&b_qraw, qraw_cpu.len()).copy_from_slice(&qraw_cpu);
        buf_slice_mut::<f32>(&b_kraw, kraw_cpu.len()).copy_from_slice(&kraw_cpu);
        buf_slice_mut::<f32>(&b_vraw, vraw_cpu.len()).copy_from_slice(&vraw_cpu);
        buf_slice_mut::<f32>(&b_qnorm, 256).copy_from_slice(&qnorm_cpu);
        buf_slice_mut::<f32>(&b_knorm, 256).copy_from_slice(&knorm_cpu);
        for p in 0..n_pages {
            buf_slice_mut::<u64>(&b_ktbl, n_pages)[p] = k_pages[p].gpuAddress();
            buf_slice_mut::<u64>(&b_vtbl, n_pages)[p] = v_pages[p].gpuAddress();
        }
        buf_slice_mut::<BatchArgs>(&b_args, 1)[0] = BatchArgs {
            b: b as u32,
            m: 1, // paged KV mode
            k: 256,
            pos0: 0,
            max_seq: 512,
            eps: 1e-6,
            add_residual: 0,
            _pad: 0,
        };

        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&p_qk);
        ctx.bind_buf(&b_qraw, 0, 0);
        ctx.bind_buf(&b_kraw, 0, 1);
        ctx.bind_buf(&b_vraw, 0, 2);
        ctx.bind_buf(&b_qnorm, 0, 3);
        ctx.bind_buf(&b_knorm, 0, 4);
        ctx.bind_buf(&b_qrope, 0, 5);
        ctx.bind_buf(&b_ktbl, 0, 6);
        ctx.bind_buf(&b_vtbl, 0, 7);
        ctx.bind_buf(&b_args, 0, 8);
        ctx.bind_buf(&b_mrope, 0, 9);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(18, b, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_attn);
        ctx.bind_buf(&b_qrope, 0, 0);
        ctx.bind_buf(&b_qraw, 0, 1);
        ctx.bind_buf(&b_ktbl, 0, 2);
        ctx.bind_buf(&b_vtbl, 0, 3);
        ctx.bind_buf(&b_out, 0, 4);
        ctx.bind_buf(&b_args, 0, 5);
        ctx.bind_buf(&b_out_f16, 0, 6);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(2, (b + 3) / 4, 1),
            mtl_size(256, 1, 1),
        );
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let f16_to_f32 = |h: u16| -> f32 {
            let s = ((h >> 15) & 1) as u32;
            let e = ((h >> 10) & 0x1F) as u32;
            let f = (h & 0x3FF) as u32;
            if e == 0 {
                if f == 0 {
                    f32::from_bits(s << 31)
                } else {
                    let v = (f as f32) * 2.0f32.powi(-24);
                    if s != 0 { -v } else { v }
                }
            } else if e == 31 {
                f32::from_bits((s << 31) | 0x7F80_0000 | (f << 13))
            } else {
                f32::from_bits((s << 31) | ((e + 112) << 23) | (f << 13))
            }
        };

        let mut k_deq = vec![0.0f32; 2 * b * 256];
        let mut v_deq = vec![0.0f32; 2 * b * 256];
        for h in 0..2 {
            for t in 0..b {
                let kp = buf_slice::<u8>(&k_pages[t >> 8], q4_page_bytes);
                let vp = buf_slice::<u8>(&v_pages[t >> 8], q4_page_bytes);
                let ti = t & 255;
                for d in 0..256 {
                    let boff = (h * 256 + ti) * 128 + (d >> 1);
                    let soff = (h * 256 + ti) * 8 + (d >> 5);
                    let kbyte = kp[boff];
                    let vbyte = vp[boff];
                    let kq = if (d & 1) == 0 { kbyte & 0xF } else { kbyte >> 4 } as f32;
                    let vq = if (d & 1) == 0 { vbyte & 0xF } else { vbyte >> 4 } as f32;
                    let ks_off = 65_536 + soff * 4;
                    let k_sc = f16_to_f32(u16::from_le_bytes([kp[ks_off], kp[ks_off + 1]]));
                    let k_mn = f16_to_f32(u16::from_le_bytes([kp[ks_off + 2], kp[ks_off + 3]]));
                    let v_sc = f16_to_f32(u16::from_le_bytes([vp[ks_off], vp[ks_off + 1]]));
                    let v_mn = f16_to_f32(u16::from_le_bytes([vp[ks_off + 2], vp[ks_off + 3]]));
                    k_deq[(h * b + t) * 256 + d] = kq * k_sc + k_mn;
                    v_deq[(h * b + t) * 256 + d] = vq * v_sc + v_mn;
                }
            }
        }

        // Check V reconstruction cosine similarity > 0.995 across all 270 tokens & both pages
        let mut v_dot = 0.0f64;
        let mut v_n1 = 0.0f64;
        let mut v_n2 = 0.0f64;
        for h in 0..2 {
            for t in 0..b {
                for d in 0..256 {
                    let orig = vraw_cpu[t * 512 + h * 256 + d] as f64;
                    let rec = v_deq[(h * b + t) * 256 + d] as f64;
                    v_dot += orig * rec;
                    v_n1 += orig * orig;
                    v_n2 += rec * rec;
                }
            }
        }
        let v_cos = v_dot / (v_n1.sqrt() * v_n2.sqrt());
        assert!(v_cos > 0.995, "Q4 KV V reconstruction cosine too low: {v_cos:.6}");

        // Compare GPU q4_fa_attn_batch output vs exact CPU FP32 attention over dequantized Q4 K/V
        let qrope_gpu = buf_slice::<f32>(&b_qrope, b * 4096);
        let out_gpu = buf_slice::<f32>(&b_out, b * 4096);
        let mut max_err = 0.0f32;
        for &tok in &[0usize, 15, 255, 256, 269] {
            for hq in 0..16 {
                let hkv = hq >> 3;
                let mut scores = vec![0.0f32; tok + 1];
                let mut m_val = f32::NEG_INFINITY;
                for t in 0..=tok {
                    let mut s = 0.0f32;
                    for d in 0..256 {
                        s += qrope_gpu[tok * 4096 + hq * 256 + d] * k_deq[(hkv * b + t) * 256 + d];
                    }
                    s *= 0.0625;
                    scores[t] = s;
                    if s > m_val {
                        m_val = s;
                    }
                }
                let mut l_val = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m_val).exp();
                    l_val += *s;
                }
                for d in 0..256 {
                    let mut acc = 0.0f32;
                    for t in 0..=tok {
                        acc += (scores[t] / l_val) * v_deq[(hkv * b + t) * 256 + d];
                    }
                    let gate = 1.0f32 / (1.0f32 + (-qraw_cpu[tok * 8192 + hq * 512 + 256 + d]).exp());
                    let expected = acc * gate;
                    let got = out_gpu[tok * 4096 + hq * 256 + d];
                    max_err = max_err.max((got - expected).abs());
                }
            }
        }
        assert!(
            max_err < 3e-3,
            "q4_fa_attn_batch Q4 KV mismatch vs CPU dequantized reference: max_err={max_err:.6}"
        );
    }

    #[test]
    fn qwen4_125b_a6b_geometry_compiles_and_matches_fp32_reference() {
        // Real Qwen3.8-Flash-Next (125B-A6B) architecture geometry:
        // H=2560, HC=10240, LR=320, E=512, top_k=10 (11 slots), I=640,
        // FA NH=24/2 (GQA-12, Q_CHUNKS=2), DN NV=48/16 (K_RATIO=3), L=48.
        let mut dir = std::env::temp_dir();
        dir.push(format!("sinter_test_q4_125b_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(
            dir.join("config.json"),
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
                "output_gate_type": "sigmoid",
                "hc_count": 4,
                "hc_lowrank": 320,
                "ple_layer_ids": [2]
              }
            }"#,
        )
        .unwrap();
        let cfg = Qwen4Config::from_dir(&dir).expect("parse 125B-A6B config");
        let _ = std::fs::remove_dir_all(&dir);

        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let hdr = cfg.shader_header();
        let lib = ctx
            .compile_library(&format!("{hdr}{QWEN4_SHADER}"))
            .expect("compile qwen4.metal for 125B-A6B");
        let spec_lib = ctx
            .compile_library(&format!("{hdr}{QWEN4_SPEC_SHADER}"))
            .expect("compile qwen4_spec.metal for 125B-A6B");

        // 1. Instantiate ALL persistent + standalone + prefill pipelines to prove TG-SRAM & register bounds!
        let _p_pers = ctx.make_pipeline(&lib, "qwen4_persistent_step", true, Some(256)).expect("qwen4_persistent_step 125B");
        let _p_spec = ctx.make_pipeline(&spec_lib, "qwen4_persistent_verify_b5", true, Some(256)).expect("qwen4_persistent_verify_b5 125B");
        let _p_ms = ctx.make_pipeline(&spec_lib, "qwen4_persistent_multi_slot", true, Some(256)).expect("qwen4_persistent_multi_slot 125B");
        for name in [
            "q4s_embed", "q4s_ple_proj", "q4s_ple_conv", "q4s_hc_norm", "q4s_hc_down", "q4s_hc_up",
            "q4s_stage_a", "q4s_stage_a_ab", "q4s_stage_b_dn", "q4s_stage_b_fa_prep",
            "q4s_stage_b_fa_attn", "q4s_stage_c", "q4s_stage_d_router", "q4s_stage_e_dedup",
            "q4s_stage_f_moe_gu", "q4s_stage_g_moe_dn", "q4s_stage_h_reduce", "q4s_final_half",
            "q4s_ms_ple_conv", "q4s_ms_stage_b_dn", "q4s_ms_stage_b_dn_qk",
            "q4s_ms_stage_b_fa_prep", "q4s_ms_stage_b_fa_attn",
        ] {
            ctx.make_pipeline(&spec_lib, name, false, None)
                .unwrap_or_else(|e| panic!("125B pipeline `{name}` failed: {e}"));
        }

        let p_qk = ctx.make_pipeline(&lib, "q4_fa_qk_rope_batch", false, None).unwrap();
        let p_attn = ctx.make_pipeline(&lib, "q4_fa_attn_batch", false, None).unwrap();
        let p_route = ctx.make_pipeline(&lib, "q4_moe_route_batch", false, None).unwrap();
        let p_bucket = ctx.make_pipeline(&lib, "q4_moe_bucket_build", false, None).unwrap();
        let p_dn = ctx.make_pipeline(&lib, "q4_deltanet_batch", false, None).unwrap();
        let p_hc_silu = ctx.make_pipeline(&lib, "q4_hc_silu_inject_batch", false, None).unwrap();
        let p_hc_comb = ctx.make_pipeline(&lib, "q4_hc_combine_batch", false, None).unwrap();

        let mut rng: u64 = 0x125b_a6b0_cafe_babe;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0
        };

        // 2. Verify GQA-12 (NH=24, NKV=2, 2 Q-chunks/KV head) FlashAttention-2 vs exact FP32 CPU reference!
        let b_fa: usize = 12;
        let fa_nh = cfg.num_attention_heads; // 24
        let fa_q_dim = cfg.fa_q_dim();       // 6144
        let fa_qraw_dim = cfg.fa_qraw_dim(); // 12288
        let page_bytes = 2 * QWEN4_KV_PAGE_TOKENS * 256 * 2;
        let b_qraw = ctx.alloc_shared(b_fa * fa_qraw_dim * 4).unwrap();
        let b_kraw = ctx.alloc_shared(b_fa * 512 * 4).unwrap();
        let b_vraw = ctx.alloc_shared(b_fa * 512 * 4).unwrap();
        let b_qnorm = ctx.alloc_shared(256 * 4).unwrap();
        let b_knorm = ctx.alloc_shared(256 * 4).unwrap();
        let b_qrope = ctx.alloc_shared(b_fa * fa_q_dim * 4).unwrap();
        let b_out = ctx.alloc_shared(b_fa * fa_q_dim * 4).unwrap();
        let b_out_f16 = ctx.alloc_shared(b_fa * fa_q_dim * 2).unwrap();
        let k_page = ctx.alloc_shared(page_bytes).unwrap();
        let v_page = ctx.alloc_shared(page_bytes).unwrap();
        let b_ktbl = ctx.alloc_shared(64).unwrap();
        let b_vtbl = ctx.alloc_shared(64).unwrap();
        let b_args_fa = ctx.alloc_shared(64).unwrap();
        let b_mrope = ctx.alloc_shared(16).unwrap();

        // 3. Verify 512-expert Top-10 router + bucket_build (E=512, top_k=10, slots=11) vs FP32 CPU!
        let b_moe: usize = 16;
        let num_exp = cfg.num_experts; // 512
        let top_k = cfg.top_k;         // 10
        let num_slots = cfg.num_slots(); // 11
        let b_router_out = ctx.alloc_shared(b_moe * (num_exp + 1) * 4).unwrap();
        let b_top_ids = ctx.alloc_shared(b_moe * top_k * 4).unwrap();
        let b_top_w = ctx.alloc_shared(b_moe * num_slots * 4).unwrap();
        let b_exp_counts = ctx.alloc_shared(num_exp * 4).unwrap();
        let b_exp_offsets = ctx.alloc_shared(num_exp * 4).unwrap();
        let b_bucket_tok = ctx.alloc_shared(b_moe * top_k * 4).unwrap();
        let b_bucket_slot = ctx.alloc_shared(b_moe * top_k * 4).unwrap();
        let b_moe_tiles = ctx.alloc_shared(16384).unwrap();
        let b_moe_ind = ctx.alloc_shared(64).unwrap();
        let b_args_moe = ctx.alloc_shared(64).unwrap();

        // 4. Verify DeltaNet 48V/16K (K_RATIO=3, QKV=10240, V=6144) vs FP32 CPU!
        let b_dn: usize = 6;
        let dn_nv = cfg.linear_num_value_heads; // 48
        let dn_qkv_dim = cfg.dn_qkv_dim();      // 10240
        let dn_v_dim = cfg.dn_v_dim();          // 6144
        let b_dn_qkv = ctx.alloc_shared(b_dn * dn_qkv_dim * 4).unwrap();
        let b_dn_a = ctx.alloc_shared(b_dn * dn_nv * 4).unwrap();
        let b_dn_b = ctx.alloc_shared(b_dn * dn_nv * 4).unwrap();
        let b_dn_alog = ctx.alloc_shared(dn_nv * 4).unwrap();
        let b_dn_dt = ctx.alloc_shared(dn_nv * 4).unwrap();
        let b_dn_s = ctx.alloc_shared_zeroed(dn_nv * 128 * 128 * 4).unwrap();
        let b_dn_out = ctx.alloc_shared(b_dn * dn_v_dim * 4).unwrap();
        let b_args_dn = ctx.alloc_shared(64).unwrap();

        // 5. Verify HC lowrank=320 / H=2560 / HC=10240 silu_inject + combine vs FP32 CPU!
        let b_hc: usize = 4;
        let h_dim = cfg.hidden_size;           // 2560
        let hc_dim = cfg.hc_dim();             // 10240
        let hc_lr = cfg.hc_lowrank;            // 320
        let hc_down_out = cfg.hc_down_out_rows(); // 324
        let b_hc_down = ctx.alloc_shared(b_hc * hc_down_out * 4).unwrap();
        let b_hc_w_low = ctx.alloc_shared(b_hc * hc_lr * 2).unwrap();
        let b_hc_inj = ctx.alloc_shared(b_hc * 4 * 4).unwrap();
        let b_hc_w_up = ctx.alloc_shared(b_hc * hc_dim * 4).unwrap();
        let b_hc_normed = ctx.alloc_shared(b_hc * hc_dim * 4).unwrap();
        let b_hc_xin = ctx.alloc_shared(b_hc * h_dim * 4).unwrap();
        let b_hc_xin_f16 = ctx.alloc_shared(b_hc * h_dim * 2).unwrap();
        let b_args_hc1 = ctx.alloc_shared(64).unwrap();
        let b_args_hc2 = ctx.alloc_shared(64).unwrap();

        ctx.commit_residency();

        // Populate inputs
        let qraw_cpu: Vec<f32> = (0..b_fa * fa_qraw_dim).map(|_| next_f()).collect();
        let kraw_cpu: Vec<f32> = (0..b_fa * 512).map(|_| next_f()).collect();
        let vraw_cpu: Vec<f32> = (0..b_fa * 512).map(|_| next_f()).collect();
        let qnorm_cpu: Vec<f32> = (0..256).map(|_| 0.8 + next_f() * 0.2).collect();
        let knorm_cpu: Vec<f32> = (0..256).map(|_| 0.8 + next_f() * 0.2).collect();
        buf_slice_mut::<f32>(&b_qraw, qraw_cpu.len()).copy_from_slice(&qraw_cpu);
        buf_slice_mut::<f32>(&b_kraw, kraw_cpu.len()).copy_from_slice(&kraw_cpu);
        buf_slice_mut::<f32>(&b_vraw, vraw_cpu.len()).copy_from_slice(&vraw_cpu);
        buf_slice_mut::<f32>(&b_qnorm, 256).copy_from_slice(&qnorm_cpu);
        buf_slice_mut::<f32>(&b_knorm, 256).copy_from_slice(&knorm_cpu);
        buf_slice_mut::<u64>(&b_ktbl, 1)[0] = k_page.gpuAddress();
        buf_slice_mut::<u64>(&b_vtbl, 1)[0] = v_page.gpuAddress();
        buf_slice_mut::<BatchArgs>(&b_args_fa, 1)[0] = BatchArgs {
            b: b_fa as u32, m: fa_q_dim as u32, k: 256, pos0: 0, max_seq: 256, eps: 1e-6, add_residual: 0, _pad: 0,
        };

        let router_cpu: Vec<f32> = (0..b_moe * (num_exp + 1)).map(|_| next_f() * 3.0).collect();
        buf_slice_mut::<f32>(&b_router_out, router_cpu.len()).copy_from_slice(&router_cpu);
        buf_slice_mut::<BatchArgs>(&b_args_moe, 1)[0] = BatchArgs {
            b: b_moe as u32, m: num_exp as u32, k: top_k as u32, pos0: 0, max_seq: 256, eps: 1e-6, add_residual: 0, _pad: 0,
        };

        let dn_qkv_cpu: Vec<f32> = (0..b_dn * dn_qkv_dim).map(|_| next_f() * 0.5).collect();
        let dn_a_cpu: Vec<f32> = (0..b_dn * dn_nv).map(|_| next_f() * 0.5).collect();
        let dn_b_cpu: Vec<f32> = (0..b_dn * dn_nv).map(|_| next_f() * 0.5).collect();
        let dn_alog_cpu: Vec<f32> = (0..dn_nv).map(|_| -1.0 + next_f() * 0.3).collect();
        let dn_dt_cpu: Vec<f32> = (0..dn_nv).map(|_| next_f() * 0.2).collect();
        buf_slice_mut::<f32>(&b_dn_qkv, dn_qkv_cpu.len()).copy_from_slice(&dn_qkv_cpu);
        buf_slice_mut::<f32>(&b_dn_a, dn_a_cpu.len()).copy_from_slice(&dn_a_cpu);
        buf_slice_mut::<f32>(&b_dn_b, dn_b_cpu.len()).copy_from_slice(&dn_b_cpu);
        buf_slice_mut::<f32>(&b_dn_alog, dn_alog_cpu.len()).copy_from_slice(&dn_alog_cpu);
        buf_slice_mut::<f32>(&b_dn_dt, dn_dt_cpu.len()).copy_from_slice(&dn_dt_cpu);
        buf_slice_mut::<BatchArgs>(&b_args_dn, 1)[0] = BatchArgs {
            b: b_dn as u32, m: dn_v_dim as u32, k: h_dim as u32, pos0: 0, max_seq: 256, eps: 1e-6, add_residual: 0, _pad: 0,
        };

        let hc_down_cpu: Vec<f32> = (0..b_hc * hc_down_out).map(|_| next_f()).collect();
        let hc_w_up_cpu: Vec<f32> = (0..b_hc * hc_dim).map(|_| next_f()).collect();
        let hc_normed_cpu: Vec<f32> = (0..b_hc * hc_dim).map(|_| next_f()).collect();
        buf_slice_mut::<f32>(&b_hc_down, hc_down_cpu.len()).copy_from_slice(&hc_down_cpu);
        buf_slice_mut::<f32>(&b_hc_w_up, hc_w_up_cpu.len()).copy_from_slice(&hc_w_up_cpu);
        buf_slice_mut::<f32>(&b_hc_normed, hc_normed_cpu.len()).copy_from_slice(&hc_normed_cpu);
        buf_slice_mut::<BatchArgs>(&b_args_hc1, 1)[0] = BatchArgs {
            b: b_hc as u32, m: hc_down_out as u32, k: hc_lr as u32, pos0: 0, max_seq: 256, eps: 1e-6, add_residual: 0, _pad: 0,
        };
        buf_slice_mut::<BatchArgs>(&b_args_hc2, 1)[0] = BatchArgs {
            b: b_hc as u32, m: h_dim as u32, k: hc_dim as u32, pos0: 0, max_seq: 256, eps: 1e-6, add_residual: 0, _pad: 0,
        };

        // Run all 125B-A6B kernels in one Metal 4 command buffer!
        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();

        // FA GQA-12 (2 Q-chunks/KV head -> fa_x_tgs = 4)
        enc.setComputePipelineState(&p_qk);
        ctx.bind_buf(&b_qraw, 0, 0); ctx.bind_buf(&b_kraw, 0, 1); ctx.bind_buf(&b_vraw, 0, 2);
        ctx.bind_buf(&b_qnorm, 0, 3); ctx.bind_buf(&b_knorm, 0, 4); ctx.bind_buf(&b_qrope, 0, 5);
        ctx.bind_buf(&b_ktbl, 0, 6); ctx.bind_buf(&b_vtbl, 0, 7); ctx.bind_buf(&b_args_fa, 0, 8);
        ctx.bind_buf(&b_mrope, 0, 9);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(fa_nh + 2, b_fa, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        let fa_x_tgs = 2 * ((fa_nh / 2) + 7) / 8;
        assert_eq!(fa_x_tgs, 4);
        enc.setComputePipelineState(&p_attn);
        ctx.bind_buf(&b_qrope, 0, 0); ctx.bind_buf(&b_qraw, 0, 1);
        ctx.bind_buf(&b_ktbl, 0, 2); ctx.bind_buf(&b_vtbl, 0, 3);
        ctx.bind_buf(&b_out, 0, 4); ctx.bind_buf(&b_args_fa, 0, 5); ctx.bind_buf(&b_out_f16, 0, 6);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(fa_x_tgs, (b_fa + 3) / 4, 1), mtl_size(256, 1, 1));

        // 512-expert Top-10 router + bucket build
        enc.setComputePipelineState(&p_route);
        ctx.bind_buf(&b_router_out, 0, 0); ctx.bind_buf(&b_top_ids, 0, 1);
        ctx.bind_buf(&b_top_w, 0, 2); ctx.bind_buf(&b_args_moe, 0, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b_moe, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_bucket);
        ctx.bind_buf(&b_top_ids, 0, 0); ctx.bind_buf(&b_exp_counts, 0, 1);
        ctx.bind_buf(&b_exp_offsets, 0, 2); ctx.bind_buf(&b_bucket_tok, 0, 3);
        ctx.bind_buf(&b_bucket_slot, 0, 4); ctx.bind_buf(&b_args_moe, 0, 5);
        ctx.bind_buf(&b_moe_tiles, 0, 6); ctx.bind_buf(&b_moe_ind, 0, 7);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));

        // DeltaNet 48V/16K (K_RATIO=3)
        enc.setComputePipelineState(&p_dn);
        ctx.bind_buf(&b_dn_qkv, 0, 0); ctx.bind_buf(&b_dn_a, 0, 1); ctx.bind_buf(&b_dn_b, 0, 2);
        ctx.bind_buf(&b_dn_alog, 0, 3); ctx.bind_buf(&b_dn_dt, 0, 4); ctx.bind_buf(&b_dn_s, 0, 5);
        ctx.bind_buf(&b_dn_out, 0, 6); ctx.bind_buf(&b_args_dn, 0, 7);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dn_nv * 4, 1, 1), mtl_size(256, 1, 1));

        // HC lowrank=320 silu_inject + H=2560 combine
        enc.setComputePipelineState(&p_hc_silu);
        ctx.bind_buf(&b_hc_down, 0, 0); ctx.bind_buf(&b_hc_w_low, 0, 1);
        ctx.bind_buf(&b_hc_inj, 0, 2); ctx.bind_buf(&b_args_hc1, 0, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b_hc, 1, 1), mtl_size(256, 1, 1));

        enc.setComputePipelineState(&p_hc_comb);
        ctx.bind_buf(&b_hc_w_up, 0, 0); ctx.bind_buf(&b_hc_normed, 0, 1);
        ctx.bind_buf(&b_hc_xin, 0, 2); ctx.bind_buf(&b_args_hc2, 0, 3); ctx.bind_buf(&b_hc_xin_f16, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((h_dim / 4 + 255) / 256, b_hc, 1), mtl_size(256, 1, 1));

        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        // Check A: GQA-12 FlashAttention-2 across ALL 24 Q heads (specifically verifying heads 8..11 and 20..23 in chunk 1!)
        let qrope_gpu = buf_slice::<f32>(&b_qrope, b_fa * fa_q_dim);
        let out_gpu = buf_slice::<f32>(&b_out, b_fa * fa_q_dim);
        let kp_f16 = buf_slice::<u16>(&k_page, 2 * QWEN4_KV_PAGE_TOKENS * 256);
        let vp_f16 = buf_slice::<u16>(&v_page, 2 * QWEN4_KV_PAGE_TOKENS * 256);
        let mut fa_max_err = 0.0f32;
        for tok in [0usize, 5, 11] {
            for hq in 0..fa_nh {
                let hkv = hq / 12;
                let mut scores = vec![0.0f32; tok + 1];
                let mut mv = f32::NEG_INFINITY;
                for t in 0..=tok {
                    let mut s = 0.0f32;
                    for d in 0..256 {
                        let kv = f16_to_f32(kp_f16[(hkv * 256 + t) * 256 + d]);
                        s += qrope_gpu[tok * fa_q_dim + hq * 256 + d] * kv;
                    }
                    s *= 0.0625;
                    scores[t] = s;
                    mv = mv.max(s);
                }
                let mut lv = 0.0f32;
                for s in &mut scores { *s = (*s - mv).exp(); lv += *s; }
                for d in 0..256 {
                    let mut acc = 0.0f32;
                    for t in 0..=tok {
                        let vv = f16_to_f32(vp_f16[(hkv * 256 + t) * 256 + d]);
                        acc += (scores[t] / lv) * vv;
                    }
                    let gate = 1.0f32 / (1.0f32 + (-qraw_cpu[tok * fa_qraw_dim + hq * 512 + 256 + d]).exp());
                    let exp_v = acc * gate;
                    let got = out_gpu[tok * fa_q_dim + hq * 256 + d];
                    fa_max_err = fa_max_err.max((got - exp_v).abs());
                }
            }
        }
        assert!(fa_max_err < 2e-3, "125B GQA-12 FA mismatch: max_err={fa_max_err:.6}");

        // Check B: 512-expert Top-10 router + indirect MoE tile grid (ind_f[0]=640/32=20, ind_g[0]=2560/32=80)
        let top_ids_gpu = buf_slice::<u32>(&b_top_ids, b_moe * top_k);
        let top_w_gpu = buf_slice::<f32>(&b_top_w, b_moe * num_slots);
        let moe_ind_gpu = buf_slice::<u32>(&b_moe_ind, 8);
        assert_eq!(moe_ind_gpu[0], (cfg.moe_intermediate_size / 32) as u32); // 20
        assert_eq!(moe_ind_gpu[4], (cfg.hidden_size / 32) as u32);           // 80
        let mut route_max_err = 0.0f32;
        for bi in 0..b_moe {
            let row = &router_cpu[bi * (num_exp + 1)..(bi + 1) * (num_exp + 1)];
            let mut pairs: Vec<(usize, f32)> = (0..num_exp).map(|e| (e, row[e])).collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let m0 = pairs[0].1;
            let exps: Vec<f32> = pairs[..top_k].iter().map(|&(_, v)| (v - m0).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for k in 0..top_k {
                assert_eq!(top_ids_gpu[bi * top_k + k] as usize, pairs[k].0, "router id mismatch b={bi} k={k}");
                route_max_err = route_max_err.max((top_w_gpu[bi * num_slots + k] - exps[k] / sum).abs());
            }
            let sh_exp = 1.0f32 / (1.0f32 + (-row[num_exp]).exp());
            route_max_err = route_max_err.max((top_w_gpu[bi * num_slots + top_k] - sh_exp).abs());
        }
        assert!(route_max_err < 1e-5, "125B 512E top-10 router mismatch: max_err={route_max_err:.6}");

        // Check C: DeltaNet 48V/16K (K_RATIO=3 -> hv=0,1,2 share hk=0; hv=45,46,47 share hk=15)
        let dn_out_gpu = buf_slice::<f32>(&b_dn_out, b_dn * dn_v_dim);
        let mut dn_max_err = 0.0f32;
        for hv in [0usize, 1, 2, 3, 23, 45, 47] {
            let hk = hv / 3;
            let mut s_mat = vec![0.0f32; 128 * 128];
            let neg_exp_a = -dn_alog_cpu[hv].exp();
            let dtb = dn_dt_cpu[hv];
            for bi in 0..b_dn {
                let base = bi * dn_qkv_dim;
                let mut q = [0.0f32; 128];
                let mut k = [0.0f32; 128];
                let mut v = [0.0f32; 128];
                let mut qsq = 0.0f32;
                let mut ksq = 0.0f32;
                for d in 0..128 {
                    q[d] = dn_qkv_cpu[base + hk * 128 + d];
                    k[d] = dn_qkv_cpu[base + 2048 + hk * 128 + d];
                    v[d] = dn_qkv_cpu[base + 4096 + hv * 128 + d];
                    qsq += q[d] * q[d];
                    ksq += k[d] * k[d];
                }
                let qs = (qsq / 128.0 + 1e-6).sqrt().recip() / 128.0;
                let ks = (ksq / 128.0 + 1e-6).sqrt().recip() / 128.0f32.sqrt();
                for d in 0..128 { q[d] *= qs; k[d] *= ks; }
                let sp_in = dn_a_cpu[bi * dn_nv + hv] + dtb;
                let sp = if sp_in > 20.0 { sp_in } else { (1.0 + sp_in.exp()).ln() };
                let g = (neg_exp_a * sp).exp();
                let beta = 1.0 / (1.0 + (-dn_b_cpu[bi * dn_nv + hv]).exp());
                for dv in 0..128 {
                    let row = &mut s_mat[dv * 128..(dv + 1) * 128];
                    let mut kv_mem = 0.0f32;
                    for dk in 0..128 {
                        row[dk] *= g;
                        kv_mem += row[dk] * k[dk];
                    }
                    let delta = (v[dv] - kv_mem) * beta;
                    let mut ov = 0.0f32;
                    for dk in 0..128 {
                        row[dk] += k[dk] * delta;
                        ov += row[dk] * q[dk];
                    }
                    let got = dn_out_gpu[bi * dn_v_dim + hv * 128 + dv];
                    dn_max_err = dn_max_err.max((got - ov).abs());
                }
            }
        }
        assert!(dn_max_err < 1e-4, "125B DeltaNet 48V/16K mismatch: max_err={dn_max_err:.6}");

        // Check D: HC lowrank=320 silu_inject (tail indices 256..320 + inject 320..324) + H=2560 combine
        let hc_w_low_gpu = buf_slice::<u16>(&b_hc_w_low, b_hc * hc_lr);
        let hc_inj_gpu = buf_slice::<f32>(&b_hc_inj, b_hc * 4);
        let hc_xin_gpu = buf_slice::<f32>(&b_hc_xin, b_hc * h_dim);
        let mut hc_max_err = 0.0f32;
        for bi in 0..b_hc {
            for r in 0..hc_lr {
                let v = hc_down_cpu[bi * hc_down_out + r] * 0.25;
                let exp_v = v / (1.0 + (-v).exp());
                let got = f16_to_f32(hc_w_low_gpu[bi * hc_lr + r]);
                hc_max_err = hc_max_err.max((got - exp_v).abs());
            }
            for s in 0..4 {
                let v = hc_down_cpu[bi * hc_down_out + hc_lr + s] * 0.25;
                let exp_v = 2.0 / (1.0 + (-v).exp());
                hc_max_err = hc_max_err.max((hc_inj_gpu[bi * 4 + s] - exp_v).abs());
            }
            for j in 0..h_dim {
                let mut acc = 0.0f32;
                for s in 0..4 {
                    let idx = bi * hc_dim + s * h_dim + j;
                    let sig = 1.0 / (1.0 + (-hc_w_up_cpu[idx]).exp());
                    acc += sig * hc_normed_cpu[idx];
                }
                hc_max_err = hc_max_err.max((hc_xin_gpu[bi * h_dim + j] - acc * 0.25).abs());
            }
        }
        assert!(hc_max_err < 2e-3, "125B HC LR=320/H=2560 mismatch: max_err={hc_max_err:.6}");
    }

    #[test]
    fn qwen4_spec_dedup_selects_experts_across_full_256_and_512_range() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        for (num_experts, top_k) in [(256usize, 8usize), (512usize, 10usize)] {
            let num_slots = top_k + 1;
            let cfg = Qwen4Config {
                model_type: "qwen4_moe".into(),
                vocab_size: 248_320,
                hidden_size: if num_experts == 512 { 2560 } else { 2048 },
                num_layers: 4,
                num_linear_layers: 3,
                num_full_layers: 1,
                layer_is_linear: vec![true, true, true, false],
                num_attention_heads: if num_experts == 512 { 24 } else { 16 },
                num_key_value_heads: 2,
                head_dim: 256,
                rope_theta: 10_000_000.0,
                partial_rotary_factor: 0.25,
                rms_norm_eps: 1e-6,
                eos_token_ids: vec![248_044],
                ple_eos_token_id: 248_044,
                num_experts,
                top_k,
                moe_intermediate_size: if num_experts == 512 { 640 } else { 512 },
                shared_expert_intermediate_size: if num_experts == 512 { 640 } else { 512 },
                linear_num_key_heads: 16,
                linear_num_value_heads: if num_experts == 512 { 48 } else { 32 },
                linear_key_head_dim: 128,
                linear_value_head_dim: 128,
                linear_conv_kernel_dim: 4,
                output_gate_sigmoid: true,
                hc_count: 4,
                hc_lowrank: if num_experts == 512 { 320 } else { 256 },
                indexer_n_heads: 4,
                indexer_kv_heads: 1,
                indexer_head_dim: 128,
                indexer_budget: 2048,
                indexer_compress_ratio: 4,
                ngram_size: 3,
                heads_per_ngram: 8,
                ngram_vocab_size_base: 10_000_000,
                ple_embed_dim: if num_experts == 512 { 2560 } else { 2048 },
                ple_layer_indices: vec![1],
                ple_conv_kernel_size: 4,
                ple_seed: 1234,
                quant_bits: 4,
                quant_group_size: 64,
                non_expert_bits: 8,
                expert_gu_bits: 4,
                expert_down_bits: 5,
                kv_int8: false,
                kv_q4: false,
            };
            let lib = ctx
                .compile_library(&format!("{}{QWEN4_SPEC_SHADER}", cfg.shader_header()))
                .expect("compile qwen4_spec.metal");
            let p_dedup = ctx
                .make_pipeline(&lib, "q4s_stage_e_dedup", false, None)
                .expect("q4s_stage_e_dedup");

            let b = 3usize;
            let b_layers = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4LayerDesc>()).unwrap();
            let b_rlogits = ctx.alloc_shared_zeroed(b * num_experts * 4).unwrap();
            let b_shlogit = ctx.alloc_shared_zeroed(b * 4).unwrap();
            let b_meta = ctx.alloc_shared_zeroed(4096).unwrap();
            let b_sc = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4SpecScratchDesc>()).unwrap();
            let b_args = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4SpecRunArgs>()).unwrap();
            ctx.commit_residency();

            // Place winning experts strictly in high indices (> 32, spanning up to num_experts - 1)
            let mut expected_top: Vec<Vec<(usize, f32)>> = Vec::new();
            let rl = buf_slice_mut::<f32>(&b_rlogits, b * num_experts);
            for bi in 0..b {
                for e in 0..num_experts {
                    rl[bi * num_experts + e] = -50.0 + ((e * 7 + bi * 13) % 19) as f32 * 0.01;
                }
                let mut winners = Vec::new();
                for k in 0..top_k {
                    let eid = num_experts - 1 - k * 19 - bi * 3;
                    let score = 20.0 - k as f32 * 0.7;
                    rl[bi * num_experts + eid] = score;
                    winners.push((eid, score));
                }
                expected_top.push(winners);
            }
            buf_slice_mut::<f32>(&b_shlogit, b).copy_from_slice(&[0.5, -0.5, 1.0]);

            unsafe {
                let sc_ptr = b_sc.contents().as_ptr() as *mut Qwen4SpecScratchDesc;
                (*sc_ptr).router_logits = b_rlogits.gpuAddress();
                (*sc_ptr).shared_logit = b_shlogit.gpuAddress();
                (*sc_ptr).moe_meta = b_meta.gpuAddress();
                *(b_args.contents().as_ptr() as *mut Qwen4SpecRunArgs) = Qwen4SpecRunArgs {
                    tokens: [0; QWEN4_MAX_SPEC_B],
                    b: b as u32,
                    pos0: 0,
                    max_seq: 64,
                    num_layers: 1,
                    eps: 1e-6,
                    max_blocks: 16,
                    stage_mask: 0x1FF,
                    cd_mask: 0,
                    tree_mode: 0,
                    df_tap_layers: [u32::MAX; 5],
                    multi_groups_packed: 0,
                    num_multi_groups: 0,
                    rope_delta: 0,
                };
            }

            let cb = ctx.new_command_buffer4().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            enc.setComputePipelineState(&p_dedup);
            ctx.bind_buf(&b_layers, 0, 0);
            ctx.bind_buf(&b_sc, 0, 1);
            ctx.bind_buf(&b_args, 0, 2);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
            enc.endEncoding();
            ctx.submit_and_wait4(&cb).unwrap();

            // Read back Qwen4SpecMoeMeta: ind_f[4], ind_g[4], uexp[128], umask[128], uslots[128], top_w[128], num_u
            let meta_u32 = buf_slice::<u32>(&b_meta, 4 + 4 + 128 * 4 + 4);
            let meta_f32 = buf_slice::<f32>(&b_meta, 4 + 4 + 128 * 4 + 4);
            let nu = meta_u32[8 + 128 * 4] as usize;
            let uexp = &meta_u32[8..8 + nu];
            let umask = &meta_u32[8 + 128..8 + 128 + nu];
            let uslots = &meta_u32[8 + 256..8 + 256 + nu];
            let top_w = &meta_f32[8 + 384..8 + 384 + 128];

            for bi in 0..b {
                let mut got_ids = vec![usize::MAX; top_k];
                for u in 0..nu {
                    if (umask[u] >> bi) & 1 != 0 {
                        let ks = ((uslots[u] >> (bi * 4)) & 0xF) as usize;
                        got_ids[ks] = uexp[u] as usize;
                    }
                }
                let exp_ids: Vec<usize> = expected_top[bi].iter().map(|&(e, _)| e).collect();
                assert_eq!(
                    got_ids, exp_ids,
                    "q4s_stage_e_dedup E={num_experts} K={top_k} token {bi} selected wrong experts"
                );
                let max_s = expected_top[bi][0].1;
                let exps: Vec<f32> = expected_top[bi].iter().map(|&(_, s)| (s - max_s).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for k in 0..top_k {
                    let want = exps[k] / sum_e;
                    let got = top_w[bi * num_slots + k];
                    assert!(
                        (got - want).abs() < 1e-5,
                        "E={num_experts} tok {bi} k={k}: got weight {got}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn qwen4_ms_qsa_spec_keeps_unfinalized_mid_draft_blocks_selected() {
        // Regression test for multi-slot DFlash2 speculative verification (`tree_mode == 3`) at
        // context > 2048 (QSA active). When a draft crosses a 4-token QSA block boundary
        // (e.g. base_pos = 2050 -> pos = 2050, 2051, 2052, 2053), `q4s_ms_stage_b_fa_prep` defers
        // finalizing block 512 (`[2048..2051]`) until `commit_multi_slot_spec`.
        // `q4s_ms_stage_b_fa_qsa_score` MUST score every block `>= group_pos0 / 4` as `1e30f`
        // (guaranteed selected) rather than reading unfinalized/zeroed `blk_pages` and evicting
        // the immediately preceding 4 tokens from Full Attention.
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let cfg = Qwen4Config {
            model_type: "qwen4_moe".into(),
            vocab_size: 248_320,
            hidden_size: 2048,
            num_layers: 4,
            num_linear_layers: 3,
            num_full_layers: 1,
            layer_is_linear: vec![true, true, true, false],
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            rms_norm_eps: 1e-6,
            eos_token_ids: vec![248_044],
            ple_eos_token_id: 248_044,
            num_experts: 256,
            top_k: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            output_gate_sigmoid: true,
            hc_count: 4,
            hc_lowrank: 256,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 10_000_000,
            ple_embed_dim: 2048,
            ple_layer_indices: vec![1],
            ple_conv_kernel_size: 4,
            ple_seed: 1234,
            quant_bits: 4,
            quant_group_size: 64,
            non_expert_bits: 8,
            expert_gu_bits: 4,
            expert_down_bits: 5,
            kv_int8: false,
            kv_q4: false,
        };
        let lib = ctx
            .compile_library(&format!("{}{QWEN4_SPEC_SHADER}", cfg.shader_header()))
            .expect("compile qwen4_spec.metal");
        let p_score = ctx
            .make_pipeline(&lib, "q4s_ms_stage_b_fa_qsa_score", false, None)
            .expect("q4s_ms_stage_b_fa_qsa_score");
        let p_topk = ctx
            .make_pipeline(&lib, "q4s_ms_stage_b_fa_qsa_topk", false, None)
            .expect("q4s_ms_stage_b_fa_qsa_topk");

        // 2 concurrent slots, 4 tokens each (B = 8):
        //   Slot 0: base_pos = 2050 -> [2050, 2051, 2052, 2053] (crosses block 512 boundary!)
        //   Slot 1: base_pos = 2058 -> [2058, 2059, 2060, 2061] (crosses block 514 boundary!)
        let b = 8usize;
        let max_blocks = 600usize;
        let num_blk_pages = 10usize; // 10 * 64 = 640 blocks

        let mut slot0_pages = Vec::new();
        let mut slot1_pages = Vec::new();
        for p in 0..num_blk_pages {
            let p0 = ctx.alloc_shared_zeroed(64 * 128 * 2).unwrap();
            let p1 = ctx.alloc_shared_zeroed(64 * 128 * 2).unwrap();
            // Fill finalized blocks (< 512 for slot 0, < 514 for slot 1) with positive keys
            // so their QSA score is ~1.0 (> 0.0), while leaving unfinalized blocks 512+ zeroed.
            let h0 = buf_slice_mut::<u16>(&p0, 64 * 128);
            let h1 = buf_slice_mut::<u16>(&p1, 64 * 128);
            let one_f16: u16 = 0x3400; // 0.25 in IEEE-754 binary16
            for lb in 0..64 {
                let blk = p * 64 + lb;
                if blk < 512 {
                    for d in 0..128 {
                        h0[lb * 128 + d] = one_f16;
                    }
                }
                if blk < 514 {
                    for d in 0..128 {
                        h1[lb * 128 + d] = one_f16;
                    }
                }
            }
            slot0_pages.push(p0);
            slot1_pages.push(p1);
        }

        let b_s0_ptrs = ctx.alloc_shared_zeroed(num_blk_pages * 8).unwrap();
        let b_s1_ptrs = ctx.alloc_shared_zeroed(num_blk_pages * 8).unwrap();
        for p in 0..num_blk_pages {
            buf_slice_mut::<u64>(&b_s0_ptrs, num_blk_pages)[p] = slot0_pages[p].gpuAddress();
            buf_slice_mut::<u64>(&b_s1_ptrs, num_blk_pages)[p] = slot1_pages[p].gpuAddress();
        }

        let b_idx_q = ctx.alloc_shared_zeroed(b * 512 * 4).unwrap();
        for v in buf_slice_mut::<f32>(&b_idx_q, b * 512) {
            *v = 0.25;
        }
        let b_scores = ctx.alloc_shared_zeroed(b * max_blocks * 4).unwrap();
        let b_blocks = ctx.alloc_shared_zeroed(b * 512 * 4).unwrap();
        let b_layers = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4LayerDesc>()).unwrap();
        let b_sc = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4SpecScratchDesc>()).unwrap();
        let b_args = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4SpecRunArgs>()).unwrap();
        let b_step = ctx.alloc_shared_zeroed(64).unwrap();
        let b_meta = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4MultiSlotMeta>()).unwrap();
        ctx.commit_residency();

        let slot_positions: [u32; 8] = [2050, 2051, 2052, 2053, 2058, 2059, 2060, 2061];
        let packed_groups: u32 = ((0u32 << 4) | 4u32) | (((4u32 << 4) | 4u32) << 8);
        unsafe {
            let sc_ptr = b_sc.contents().as_ptr() as *mut Qwen4SpecScratchDesc;
            (*sc_ptr).idx_q_rope = b_idx_q.gpuAddress();
            (*sc_ptr).qsa_scores = b_scores.gpuAddress();
            (*sc_ptr).qsa_blocks = b_blocks.gpuAddress();

            *(b_args.contents().as_ptr() as *mut Qwen4SpecRunArgs) = Qwen4SpecRunArgs {
                tokens: [0; QWEN4_MAX_SPEC_B],
                b: b as u32,
                pos0: 0,
                max_seq: 4096,
                num_layers: 1,
                eps: 1e-6,
                max_blocks: max_blocks as u32,
                stage_mask: 0x1FF,
                cd_mask: 0,
                tree_mode: 3,
                df_tap_layers: [u32::MAX; 5],
                multi_groups_packed: packed_groups,
                num_multi_groups: 2,
                rope_delta: 0,
            };

            let mut meta = Qwen4MultiSlotMeta::default();
            for bi in 0..4 {
                meta.state3[bi] = b_s0_ptrs.gpuAddress();
                meta.slot_pos[bi] = slot_positions[bi];
            }
            for bi in 4..8 {
                meta.state3[bi] = b_s1_ptrs.gpuAddress();
                meta.slot_pos[bi] = slot_positions[bi];
            }
            *(b_meta.contents().as_ptr() as *mut Qwen4MultiSlotMeta) = meta;
        }

        let max_nblk = (2062usize + 3) / 4;
        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        ctx.bind_buf(&b_layers, 0, 0);
        ctx.bind_buf(&b_sc, 0, 1);
        ctx.bind_buf(&b_args, 0, 2);
        ctx.bind_buf(&b_step, 0, 3);
        ctx.bind_buf(&b_meta, 0, 4);
        enc.setArgumentTable(Some(&ctx.arg_table));

        enc.setComputePipelineState(&p_score);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size((max_nblk + 7) / 8, b, 1),
            mtl_size(256, 1, 1),
        );
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_topk);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();

        let scores = buf_slice::<f32>(&b_scores, b * max_blocks);
        let blocks = buf_slice::<u32>(&b_blocks, b * 512);

        for bi in 0..b {
            let group_base_blk = if bi < 4 { 2050 / 4 } else { 2058 / 4 };
            let cur_blk = (slot_positions[bi] / 4) as usize;
            for req_blk in group_base_blk..=cur_blk {
                let s = scores[bi * max_blocks + req_blk];
                assert!(
                    s > 1e20,
                    "token {bi} (pos={}): unfinalized block {req_blk} scored {s}, expected 1e30f",
                    slot_positions[bi]
                );
                let sel = &blocks[bi * 512..(bi + 1) * 512];
                assert!(
                    sel.contains(&(req_blk as u32)),
                    "token {bi} (pos={}): unfinalized block {req_blk} was EVICTED from QSA top-512!",
                    slot_positions[bi]
                );
            }
        }
    }

    /// Runs the staged single-sequence QSA decode/verify selector (`q4s_stage_b_fa_qsa_score` +
    /// `q4s_stage_b_fa_qsa_topk`, tree_mode 0, B = 1) for the token at `pos`. Every complete history
    /// block gets a positive indexer score EXCEPT the block holding `pos`, whose keys oppose the query
    /// (score 0). Returns (selected blocks, own block index).
    fn run_spec_qsa_own_block_case(
        ctx: &mut Metal4Context,
        p_score: &ProtocolObject<dyn MTLComputePipelineState>,
        p_topk: &ProtocolObject<dyn MTLComputePipelineState>,
        pos: usize,
    ) -> (Vec<u32>, usize) {
        let sl = pos + 1;
        let max_blocks = (sl + 3) / 4 + 64;
        let n_pages = (max_blocks + 63) / 64;
        let own = pos / 4;
        let pos_key: u16 = 0x3400; // +0.25
        let neg_key: u16 = 0xB400; // -0.25
        let mut pages = Vec::new();
        for p in 0..n_pages {
            let pg = ctx.alloc_shared_zeroed(64 * 128 * 2).unwrap();
            let h = buf_slice_mut::<u16>(&pg, 64 * 128);
            for lb in 0..64 {
                let blk = p * 64 + lb;
                let v = if blk == own { neg_key } else { pos_key };
                h[lb * 128..(lb + 1) * 128].fill(v);
            }
            pages.push(pg);
        }
        let b_tbl = ctx.alloc_shared_zeroed(n_pages * 8).unwrap();
        for (p, pg) in pages.iter().enumerate() {
            buf_slice_mut::<u64>(&b_tbl, n_pages)[p] = pg.gpuAddress();
        }
        let b_idx_q = ctx.alloc_shared_zeroed(512 * 4).unwrap();
        buf_slice_mut::<f32>(&b_idx_q, 512).fill(0.25);
        let b_scores = ctx.alloc_shared_zeroed(max_blocks * 4).unwrap();
        let b_blocks = ctx.alloc_shared_zeroed(512 * 4).unwrap();
        let b_layers = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4LayerDesc>()).unwrap();
        let b_sc = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4SpecScratchDesc>()).unwrap();
        let b_args = ctx.alloc_shared_zeroed(std::mem::size_of::<Qwen4SpecRunArgs>()).unwrap();
        let b_step = ctx.alloc_shared_zeroed(64).unwrap();
        ctx.commit_residency();
        unsafe {
            (*(b_layers.contents().as_ptr() as *mut Qwen4LayerDesc)).state3 = b_tbl.gpuAddress();
            let sc_ptr = b_sc.contents().as_ptr() as *mut Qwen4SpecScratchDesc;
            (*sc_ptr).idx_q_rope = b_idx_q.gpuAddress();
            (*sc_ptr).qsa_scores = b_scores.gpuAddress();
            (*sc_ptr).qsa_blocks = b_blocks.gpuAddress();
            *(b_args.contents().as_ptr() as *mut Qwen4SpecRunArgs) = Qwen4SpecRunArgs {
                tokens: [0; QWEN4_MAX_SPEC_B],
                b: 1,
                pos0: pos as u32,
                max_seq: (max_blocks * 4) as u32,
                num_layers: 1,
                eps: 1e-6,
                max_blocks: max_blocks as u32,
                stage_mask: 0x1FF,
                cd_mask: 0,
                tree_mode: 0,
                df_tap_layers: [u32::MAX; 5],
                multi_groups_packed: 0,
                num_multi_groups: 0,
                rope_delta: 0,
            };
        }
        let max_nblk = (sl + 3) / 4;
        let cb = ctx.new_command_buffer4().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        ctx.bind_buf(&b_layers, 0, 0);
        ctx.bind_buf(&b_sc, 0, 1);
        ctx.bind_buf(&b_args, 0, 2);
        ctx.bind_buf(&b_step, 0, 3);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.setComputePipelineState(p_score);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((max_nblk + 7) / 8, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);
        enc.setComputePipelineState(p_topk);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb).unwrap();
        (buf_slice::<u32>(&b_blocks, 512).to_vec(), own)
    }

    #[test]
    fn qwen4_qsa_decode_always_keeps_current_token_block() {
        // Regression (Issue #4 long-context follow-up): decode / speculative verify used
        // `candidates = seq_len / 4` with only the *partial* trailing block forced local. On every
        // 4th position (seq_len % 4 == 0) the block holding the current token is complete, so it
        // became an ordinary top-512 candidate and could be evicted -> the token lost attention to
        // itself and its 3 predecessors in that Full-Attention layer. Prefill always keeps it.
        // Cover every 4-token phase, both sides of the 32,768 / 65,536-block (131K / 262K token) marks.
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let (hdr, _) = qsa_test_header();
        let lib = ctx
            .compile_library(&format!("{hdr}{QWEN4_SPEC_SHADER}"))
            .expect("compile qwen4_spec.metal");
        let p_score = ctx.make_pipeline(&lib, "q4s_stage_b_fa_qsa_score", false, None).expect("score");
        let p_topk = ctx.make_pipeline(&lib, "q4s_stage_b_fa_qsa_topk", false, None).expect("topk");
        for &pos in &[4095usize, 4096, 4097, 4098, 131_071, 131_072, 262_143, 262_147] {
            let (sel, own) = run_spec_qsa_own_block_case(&mut ctx, &p_score, &p_topk, pos);
            assert!(
                sel.contains(&(own as u32)),
                "pos={pos} (seq_len % 4 = {}): block {own} holding the current token was evicted from QSA top-512",
                (pos + 1) % 4
            );
            let mut uniq = std::collections::BTreeSet::new();
            for &blk in &sel {
                assert!((blk as usize) <= own, "pos={pos}: selected future block {blk}");
                assert!(uniq.insert(blk), "pos={pos}: duplicate block {blk}");
            }
        }
    }

    #[test]
    fn qwen4_qsa_candidate_ranges_exclude_current_token_block_in_all_kernels() {
        // Drift guard for the own-block rule across every QSA decode/verify kernel (Metal decode,
        // Metal spec persistent / staged / multi-slot, MTP head, CUDA decode / prefill / multi-slot).
        let cuda_src = include_str!("../shaders/qwen4.cu");
        let mtp_src = include_str!("../shaders/qwen4_mtp.metal");
        for (name, src) in [
            ("qwen4.metal", QWEN4_SHADER),
            ("qwen4_spec.metal", QWEN4_SPEC_SHADER),
            ("qwen4_mtp.metal", mtp_src),
            ("qwen4.cu", cuda_src),
        ] {
            for bad in [
                "n_blocks = seq_len / Q4_IDX_COMPRESS",
                "full_blocks = seq_len / Q4_IDX_COMPRESS",
                "(sl / Q4_IDX_COMPRESS)",
                "fb = sl / Q4_IDX_COMPRESS",
            ] {
                assert!(!src.contains(bad), "{name} still uses own-block-evicting QSA candidate range `{bad}`");
            }
        }
    }

    #[test]
    fn qwen4_qsa_prefill_select_exact_at_long_context() {
        // GPU parity for the tiled-MMA prefill selector at 32,768 / 65,536 / 131,072-block marks
        // (131K / 262K / 524K tokens): every group's GPU top-512 must equal the exact CPU top-512 up
        // to fp16/fp32 rounding ties, and a planted needle block at 75% depth must be selected.
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let (hdr, inv_freqs) = qsa_test_header();
        let lib = ctx.compile_library(&format!("{hdr}{QWEN4_SHADER}")).expect("compile qwen4.metal");
        let sel = QsaPrefillSelect::new(&ctx, &lib);
        let f16_to_f32 = |h: u16| -> f32 {
            let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
            let e = ((h >> 10) & 0x1F) as i32;
            let m = (h & 0x3FF) as f32;
            if e == 0 { sign * m * 2f32.powi(-24) } else { sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
        };
        let mut rng: u64 = 0x5eed_1234_abcd_0001;
        let mut next_f = move || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0
        };
        // (pos0, B): groups straddle the block-count marks; last group partial where B % 4 != 0.
        for &(pos0, b) in &[(131_064usize, 9usize), (262_136, 6), (524_280, 1)] {
            let tot = pos0 + b;
            let n_blk = (tot + 3) / 4;
            let n_pages = (n_blk + 63) / 64;
            let num_groups = (b + 3) / 4;
            let stride = ((tot / 4) + 63) & !63;

            let idx_qk: Vec<f32> = (0..b * 640).map(|_| next_f()).collect();
            let qnorm: Vec<f32> = (0..128).map(|_| 0.9 + 0.1 * next_f()).collect();
            // CPU indexer queries exactly as the GPU stores them (fp16 of RMSNorm+RoPE * 1/sqrt(128)).
            let inv_sq = 1.0f32 / 128.0f32.sqrt();
            let mut q_h = vec![0.0f32; b * 512];
            for t in 0..b {
                let pos_f = (pos0 + t) as f32;
                for h in 0..4 {
                    let src = &idx_qk[t * 640 + h * 128..t * 640 + (h + 1) * 128];
                    let sq: f32 = src.iter().map(|x| x * x).sum();
                    let inv_rms = 1.0 / (sq / 128.0 + 1e-6).sqrt();
                    let tmp: Vec<f32> = (0..128).map(|d| src[d] * inv_rms * qnorm[d]).collect();
                    for d in 0..128 {
                        let v = if d < 32 {
                            let a = pos_f * inv_freqs[d];
                            tmp[d] * a.cos() - tmp[d + 32] * a.sin()
                        } else if d < 64 {
                            let a = pos_f * inv_freqs[d - 32];
                            tmp[d] * a.cos() + tmp[d - 32] * a.sin()
                        } else {
                            tmp[d]
                        };
                        q_h[t * 512 + h * 128 + d] = f16_to_f32(f32_to_f16(v * inv_sq));
                    }
                }
            }
            // Random keys + one needle block aligned with token 0's head-summed query.
            let needle = (pos0 / 4) * 3 / 4;
            let mut k_bits = vec![0u16; n_blk * 128];
            for v in k_bits.iter_mut() {
                *v = f32_to_f16(next_f());
            }
            for d in 0..128 {
                let qs: f32 = (0..4).map(|h| q_h[h * 128 + d]).sum();
                k_bits[needle * 128 + d] = f32_to_f16(if qs >= 0.0 { 2.0 } else { -2.0 });
            }
            let mut pages = Vec::with_capacity(n_pages);
            for p in 0..n_pages {
                let pg = ctx.alloc_shared(64 * 128 * 2).unwrap();
                let dst = buf_slice_mut::<u16>(&pg, 64 * 128);
                for lb in 0..64 {
                    let blk = p * 64 + lb;
                    if blk < n_blk {
                        dst[lb * 128..(lb + 1) * 128].copy_from_slice(&k_bits[blk * 128..(blk + 1) * 128]);
                    } else {
                        dst[lb * 128..(lb + 1) * 128].fill(0x7E00); // NaN: unwritten tail must never be read
                    }
                }
                pages.push(pg);
            }
            let b_tbl = ctx.alloc_shared(n_pages * 8).unwrap();
            for (p, pg) in pages.iter().enumerate() {
                buf_slice_mut::<u64>(&b_tbl, n_pages)[p] = pg.gpuAddress();
            }
            let b_qk = ctx.alloc_shared(b * 640 * 4).unwrap();
            buf_slice_mut::<f32>(&b_qk, b * 640).copy_from_slice(&idx_qk);
            let b_qn = ctx.alloc_shared(128 * 4).unwrap();
            buf_slice_mut::<f32>(&b_qn, 128).copy_from_slice(&qnorm);
            let b_iq = ctx.alloc_shared_zeroed((b + 16) * 512 * 2).unwrap();
            let b_scores = ctx.alloc_shared(num_groups * stride * 4).unwrap();
            let b_blks = ctx.alloc_shared(num_groups * 512 * 4).unwrap();
            let b_args = ctx.alloc_shared(64 * 64).unwrap();
            ctx.commit_residency();
            let cb = ctx.new_command_buffer4().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            sel.encode(&ctx, &enc, &b_qk, &b_qn, &b_iq, &b_tbl, &b_scores, &b_blks, &b_args, b, pos0, num_groups * stride);
            enc.endEncoding();
            ctx.submit_and_wait4(&cb).unwrap();
            let gpu = buf_slice::<u32>(&b_blks, num_groups * 512).to_vec();
            let k_f: Vec<f32> = k_bits.iter().map(|&h| f16_to_f32(h)).collect();

            for g in 0..num_groups {
                let b0 = g * 4;
                let tok_cnt = (b - b0).min(4);
                let n_hist = (pos0 + b0) / 4;
                let mut cpu: Vec<(f32, usize)> = (0..n_hist)
                    .map(|blk| {
                        let kb = &k_f[blk * 128..(blk + 1) * 128];
                        let mut best = 0.0f32;
                        for t in b0..b0 + tok_cnt {
                            let mut s_tok = 0.0f32;
                            for h in 0..4 {
                                let q = &q_h[t * 512 + h * 128..t * 512 + (h + 1) * 128];
                                let dp: f32 = q.iter().zip(kb).map(|(a, c)| a * c).sum();
                                s_tok += dp.max(0.0);
                            }
                            best = best.max(s_tok);
                        }
                        (best, blk)
                    })
                    .collect();
                cpu.sort_by(|a, c| c.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&c.1)));
                let thresh = cpu[511].0;
                let tol = 1e-3f32 * thresh.abs().max(1.0);
                let score_of: std::collections::HashMap<usize, f32> = cpu.iter().map(|&(sc, i)| (i, sc)).collect();
                let sel_g = &gpu[g * 512..(g + 1) * 512];
                let mut uniq = std::collections::BTreeSet::new();
                for &blk in sel_g {
                    let blk = blk as usize;
                    assert!(blk < n_hist, "pos0={pos0} g={g}: block {blk} >= n_hist {n_hist}");
                    assert!(uniq.insert(blk), "pos0={pos0} g={g}: duplicate block {blk}");
                    assert!(
                        score_of[&blk] >= thresh - tol,
                        "pos0={pos0} g={g}: GPU picked block {blk} (score {}) below CPU 512th score {thresh}",
                        score_of[&blk]
                    );
                }
                for &(sc, blk) in cpu.iter().take(512) {
                    if sc > thresh + tol {
                        assert!(uniq.contains(&blk), "pos0={pos0} g={g}: CPU top block {blk} (score {sc}) missing on GPU");
                    }
                }
                if g == 0 {
                    assert!(uniq.contains(&needle), "pos0={pos0}: needle block {needle} not selected");
                }
            }
        }
    }

    fn qsa_test_header() -> (String, Vec<f32>) {
        let inv_freqs: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 10_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();
        let freqs = inv_freqs.iter().map(|v| format!("{v:.9e}f")).collect::<Vec<_>>().join(", ");
        let hdr = format!(
            "#define Q4_NUM_LAYERS 40u\n\
             #define Q4_HIDDEN_SIZE 2048u\n\
             #define Q4_HC_DIM 8192u\n\
             #define Q4_NUM_EXPERTS 256u\n\
             #define Q4_EXPERT_INTER 512u\n\
             #define Q4_VOCAB_SIZE 248320u\n\
             #define Q4_KV_INT8 0\n\
             #define Q4_ROPE_THETA 10000000.0f\n\
             #define Q4_ROTARY_DIM 64u\n\
             #define Q4_ROPE_HALF 32u\n\
             #define Q4_IDX_BUDGET 2048u\n\
             #define Q4_IDX_COMPRESS 4u\n\
             #define Q4_IDX_TOPK 512u\n\
             constant float Q4_ROPE_INV_FREQ[32] = {{ {freqs} }};\n"
        );
        (hdr, inv_freqs)
    }

    struct QsaPrefillSelect {
        p_iq: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        p_score: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        p_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    impl QsaPrefillSelect {
        fn new(ctx: &Metal4Context, lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>) -> Self {
            Self {
                p_iq: ctx.make_pipeline(lib, "q4_fa_qsa_batch_iq", false, None).expect("p_iq"),
                p_score: ctx.make_pipeline(lib, "q4_fa_qsa_batch_score", false, None).expect("p_score"),
                p_topk: ctx.make_pipeline(lib, "q4_fa_qsa_batch_topk", false, None).expect("p_topk"),
            }
        }

        /// Encode the production prefill selection sequence (iq -> [score -> topk] per sub-group batch).
        /// `args` must hold >= 1 + ceil(groups / sub) BatchArgs slots of 64 B each.
        #[allow(clippy::too_many_arguments)]
        fn encode(
            &self,
            ctx: &Metal4Context,
            enc: &ComputeEncoder,
            idx_qk: &ProtocolObject<dyn MTLBuffer>,
            idx_qnorm: &ProtocolObject<dyn MTLBuffer>,
            idx_iq: &ProtocolObject<dyn MTLBuffer>,
            blk_tbl: &ProtocolObject<dyn MTLBuffer>,
            scores: &ProtocolObject<dyn MTLBuffer>,
            blocks: &ProtocolObject<dyn MTLBuffer>,
            args: &ProtocolObject<dyn MTLBuffer>,
            b: usize,
            pos0: usize,
            score_cap_elems: usize,
        ) {
            let num_groups = (b + 3) / 4;
            let stride = ((((pos0) + b) / 4) + 63) & !63;
            let sub = (score_cap_elems / stride.max(1)).clamp(1, num_groups);
            let mk = |m: usize, k: usize| BatchArgs {
                b: b as u32, m: m as u32, k: k as u32, pos0: pos0 as u32,
                max_seq: (pos0 + b) as u32, eps: 1e-6, add_residual: 0, _pad: 0,
            };
            let n_slots = 1 + (num_groups + sub - 1) / sub;
            let slots = buf_slice_mut::<BatchArgs>(args, n_slots * 2);
            slots[0] = mk(0, 0);
            enc.setComputePipelineState(&self.p_iq);
            ctx.bind_buf(idx_qk, 0, 0);
            ctx.bind_buf(idx_qnorm, 0, 1);
            ctx.bind_buf(idx_iq, 0, 2);
            ctx.bind_buf(args, 0, 3);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(128, 1, 1));
            ctx.barrier_dispatch(enc);
            let mut g0 = 0usize;
            let mut slot = 1usize;
            while g0 < num_groups {
                let cnt = (num_groups - g0).min(sub);
                slots[slot * 2] = mk(stride, g0);
                let off = (slot * 2 * std::mem::size_of::<BatchArgs>()) as u64;
                enc.setComputePipelineState(&self.p_score);
                ctx.bind_buf(idx_iq, 0, 0);
                ctx.bind_buf(blk_tbl, 0, 1);
                ctx.bind_buf(scores, 0, 2);
                ctx.bind_buf(args, off, 3);
                enc.setArgumentTable(Some(&ctx.arg_table));
                let tiles = (stride / 64 + QWEN4_QSA_SCORE_PAGES - 1) / QWEN4_QSA_SCORE_PAGES;
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(tiles, (cnt + 7) / 8, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(enc);
                enc.setComputePipelineState(&self.p_topk);
                ctx.bind_buf(scores, 0, 0);
                ctx.bind_buf(blocks, 0, 1);
                ctx.bind_buf(args, off, 2);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(cnt, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(enc);
                g0 += cnt;
                slot += 1;
            }
        }
    }

    /// Long-context QSA prefill selection cost per 1024-token chunk per FA layer (run with `--ignored --nocapture`).
    #[test]
    // universal-law:waived(UL-02: opt-in 1M-token Apple Silicon GPU QSA scaling benchmark run with --ignored --nocapture)
    #[ignore]
    fn qwen4_qsa_prefill_select_scaling_bench() {
        let mut ctx = Metal4Context::new().expect("Metal4Context");
        let (hdr, _) = qsa_test_header();
        let lib = ctx.compile_library(&format!("{hdr}{QWEN4_SHADER}")).expect("compile qwen4.metal");
        let sel = QsaPrefillSelect::new(&ctx, &lib);
        eprintln!(
            "q4_fa_qsa_batch_score: max_threads_per_tg={} tg_mem={}",
            sel.p_score.maxTotalThreadsPerThreadgroup(),
            sel.p_score.staticThreadgroupMemoryLength()
        );
        let b = 1024usize;
        let max_tok = 1_048_576usize + b;
        let n_pages = max_tok / 256 + 1;
        // 32 distinct random 64-block pages cycled through the page table.
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0
        };
        let mut pages = Vec::new();
        for _ in 0..32 {
            let pg = ctx.alloc_shared(64 * 128 * 2).unwrap();
            let dst = buf_slice_mut::<u16>(&pg, 64 * 128);
            for v in dst.iter_mut() {
                *v = f32_to_f16(next_f());
            }
            pages.push(pg);
        }
        let b_tbl = ctx.alloc_shared(n_pages * 8).unwrap();
        for p in 0..n_pages {
            buf_slice_mut::<u64>(&b_tbl, n_pages)[p] = pages[p % 32].gpuAddress();
        }
        let b_idx_qk = ctx.alloc_shared(b * 640 * 4).unwrap();
        for v in buf_slice_mut::<f32>(&b_idx_qk, b * 640).iter_mut() {
            *v = next_f();
        }
        let b_qn = ctx.alloc_shared(128 * 4).unwrap();
        buf_slice_mut::<f32>(&b_qn, 128).fill(1.0);
        let b_scores = ctx.alloc_shared(QWEN4_QSA_SCORE_CAP_ELEMS * 4).unwrap();
        let b_blks = ctx.alloc_shared((b / 4) * 512 * 4).unwrap();
        let b_iq = ctx.alloc_shared_zeroed((b + 16) * 4 * 128 * 2).unwrap();
        let b_args = ctx.alloc_shared(64 * 64).unwrap();
        ctx.commit_residency();
        for &pos0 in &[65_536usize, 131_072, 262_144, 524_288, 1_047_552] {
            let stride = (((pos0 + b) / 4) + 63) & !63;
            let sub = (QWEN4_QSA_SCORE_CAP_ELEMS / stride).clamp(1, b / 4);
            let mut best = f64::MAX;
            for _rep in 0..3 {
                let cb = ctx.new_command_buffer4().unwrap();
                let enc = cb.computeCommandEncoder().unwrap();
                sel.encode(&ctx, &enc, &b_idx_qk, &b_qn, &b_iq, &b_tbl, &b_scores, &b_blks, &b_args, b, pos0, QWEN4_QSA_SCORE_CAP_ELEMS);
                enc.endEncoding();
                let t0 = std::time::Instant::now();
                ctx.submit_and_wait4(&cb).unwrap();
                best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            // Single-group radix top-512 (= the per-token decode / verify selection cost per FA layer).
            let mut best_topk = f64::MAX;
            for _rep in 0..3 {
                buf_slice_mut::<BatchArgs>(&b_args, 64)[63] = BatchArgs {
                    b: 4, m: stride as u32, k: 0, pos0: pos0 as u32, max_seq: max_tok as u32, eps: 1e-6, add_residual: 0, _pad: 0,
                };
                let cb = ctx.new_command_buffer4().unwrap();
                let enc = cb.computeCommandEncoder().unwrap();
                enc.setComputePipelineState(&sel.p_topk);
                ctx.bind_buf(&b_scores, 0, 0);
                ctx.bind_buf(&b_blks, 0, 1);
                ctx.bind_buf(&b_args, 63 * 32, 2);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
                enc.endEncoding();
                let t0 = std::time::Instant::now();
                ctx.submit_and_wait4(&cb).unwrap();
                best_topk = best_topk.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            eprintln!("  single-token radix top-512 over {:>7} blocks: {best_topk:6.3} ms (incl. submit overhead)", pos0 / 4);
            eprintln!(
                "QSA prefill select: pos0={pos0:>8} n_hist_blocks~{:>7} sub_groups={sub:>3} -> {best:8.2} ms / chunk / FA layer",
                pos0 / 4
            );
        }
    }

    #[test]
    fn ple_sharded_layout_matches_flat_concat_uniform_and_variable_shards() {
        let head_rows: Vec<u64> = (0..16).map(|h| nth_prime_after(9_999_999, h + 1)).collect();
        let mut head_offsets = Vec::with_capacity(16);
        let mut acc = 0u64;
        for &r in &head_rows {
            head_offsets.push(acc);
            acc += r;
        }
        assert_eq!(head_rows[0], 10_000_019);
        assert_eq!(acc, 160_003_086);

        let shard_rows = 1_250_028u64;
        let shards: Vec<NgramHeadTable> = (0..128)
            .map(|i| NgramHeadTable {
                file_idx: i,
                w_offset: i * 100,
                s_offset: 0,
                b_offset: 0,
                sb_is_f16: false,
                bits: 4,
                group_size: 64,
                rows: shard_rows,
                head_dim: 128,
                ggml_type: None,
            })
            .collect();
        let shard_starts: Vec<u64> = (0..128).map(|i| i as u64 * shard_rows).collect();

        let uniform = PleTableLayout::Sharded {
            head_rows: head_rows.clone(),
            head_offsets: head_offsets.clone(),
            shards: shards.iter().map(|s| NgramHeadTable { ..*s }).collect(),
            uniform_shard_rows: Some(shard_rows),
            shard_starts: shard_starts.clone(),
        };
        let variable = PleTableLayout::Sharded {
            head_rows: head_rows.clone(),
            head_offsets: head_offsets.clone(),
            shards,
            uniform_shard_rows: None,
            shard_starts,
        };

        // Head 0, row 0 -> shard 0, row 0
        let (t, r) = uniform.resolve(0, 0);
        assert_eq!((t.file_idx, r), (0, 0));
        // Head 0, row 1_250_028 -> shard 1, row 0
        let (t, r) = uniform.resolve(0, 1_250_028);
        assert_eq!((t.file_idx, r), (1, 0));
        // Head 1, row 0 -> flat row 10_000_019 -> shard 7, row 1_249_823
        let (t, r) = uniform.resolve(1, 0);
        assert_eq!((t.file_idx, r), (7, 1_249_823));
        // Head 5, row 42 -> shard 39, row 1_249_411
        let (t, r) = uniform.resolve(5, 42);
        assert_eq!((t.file_idx, r), (39, 1_249_411));
        // Head 15, last row -> shard 127, row 1_249_529
        let (t, r) = uniform.resolve(15, head_rows[15] - 1);
        assert_eq!((t.file_idx, r), (127, 1_249_529));

        // Verify variable-shard binary search path matches uniform O(1) path across all 16 heads
        for h in 0..16 {
            for probe in [0u64, 1, 42, 1_250_028, head_rows[h] - 1, u64::MAX] {
                let (tu, ru) = uniform.resolve(h, probe);
                let (tv, rv) = variable.resolve(h, probe);
                assert_eq!((tu.file_idx, ru), (tv.file_idx, rv));
            }
        }
    }

    #[test]
    fn fold_one_detection_distinguishes_zero_centered_and_prefolded_hc_norm() {
        assert!(detect_fold_one_from_hc_norm(&[-0.06, -0.02, -0.10, -0.06]));
        assert!(!detect_fold_one_from_hc_norm(&[0.94, 0.98, 0.90, 0.94]));
        assert!(!detect_fold_one_from_hc_norm(&[]));
    }

    #[test]
    fn qsa_salience_blocks_rank_attended_turns_above_ignored_turns() {
        // 512 QSA block slots: block 100 (tokens 400..404) & block 101 (tokens 404..408) heavily selected;
        // turn 0 = [0..200), turn 1 = [400..440), turn 2 = [800..900) -> turn 1 should score 1.0, others 0.0.
        let mut qsa_blocks = vec![u32::MAX; 512];
        qsa_blocks[0] = 100;
        qsa_blocks[1] = 101;
        qsa_blocks[2] = 102;
        let spans = [(0, 200), (400, 440), (800, 900)];
        let sal = accumulate_qsa_salience_blocks(&qsa_blocks, 1, 4096, 4, &spans);
        assert_eq!(sal.len(), 3);
        assert!((sal[1] - 1.0).abs() < 1e-5, "expected turn 1 peak salience, got {sal:?}");
        assert_eq!(sal[0], 0.0);
        assert_eq!(sal[2], 0.0);
    }
}
