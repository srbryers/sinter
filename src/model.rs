use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputePipelineState};
use serde::{Deserialize, Serialize};

use crate::config::ModelConfig;
use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, ComputeEncoder, Metal4Context};
use crate::mtp::{MtpBatchArgs, MtpSnapshot, MtpState, MtpStepArgs};
use crate::weights::{AttnWeights, QWeight, Qwen36Weights};

const QWEN36_SHADER: &str = include_str!("../shaders/qwen36.metal");
const QWEN36_PREFILL_SHADER: &str = include_str!("../shaders/qwen36_prefill.metal");
const QWEN36_SPEC_SHADER: &str = include_str!("../shaders/qwen36_spec.metal");

pub const HIDDEN_SIZE: usize = 2048;
pub const MOE_INTER: usize = 512;
pub const MAX_PREFILL_CHUNK: usize = 128;
pub const MAX_SPEC_B: usize = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct BatchArgs {
    b: u32,
    start_pos: u32,
    max_seq: u32,
    m: u32,
    k: u32,
    add_residual: u32,
    eps: f32,
}

/// Shared ref-counted GPU KV page (256 tokens) enabling zero-copy CoW prefix sharing across slots.
pub type SharedKvPage = std::sync::Arc<Retained<ProtocolObject<dyn MTLBuffer>>>;

/// CPU-side snapshot of recurrent DeltaNet states and Full Attention KV cache for exact prefix caching.
/// On Qwen4, complete 256-token KV pages are shared zero-copy via `q4_cow_k_pages` / `q4_cow_v_pages`.
#[derive(Clone)]
pub struct StateSnapshot {
    pub tokens: Vec<u32>,
    dn_conv: Vec<Vec<u8>>, // 30 x (8192 * 4 * 4)
    dn_rec: Vec<Vec<u8>>,  // 30 x (32 * 128 * 128 * 4)
    kv_len: usize,
    kv_k: Vec<Vec<u8>>,    // 10 x (2 heads x tail_or_full_len)
    kv_v: Vec<Vec<u8>>,    // 10 x (2 heads x tail_or_full_len)
    q4_cow_k_pages: Vec<Vec<SharedKvPage>>,
    q4_cow_v_pages: Vec<Vec<SharedKvPage>>,
    q4_cow_idx_pages: Vec<Vec<SharedKvPage>>,
    rope_pos_delta: i32,
    vision_hash: u64,
    mtp: Option<MtpSnapshot>,
    dflash2: Option<crate::dflash2::Dflash2Snapshot>,
    exact_logits: Option<(Vec<f32>, u32, f32)>,
}

impl StateSnapshot {
    pub fn new_dense(tokens: Vec<u32>, kv_len: usize, kv_k: Vec<Vec<u8>>, kv_v: Vec<Vec<u8>>) -> Self {
        Self {
            tokens,
            dn_conv: Vec::new(),
            dn_rec: Vec::new(),
            kv_len,
            kv_k,
            kv_v,
            q4_cow_k_pages: Vec::new(),
            q4_cow_v_pages: Vec::new(),
            q4_cow_idx_pages: Vec::new(),
            rope_pos_delta: 0,
            vision_hash: 0,
            mtp: None,
            dflash2: None,
            exact_logits: None,
        }
    }

    pub fn new_qwen4(
        tokens: Vec<u32>,
        kv_len: usize,
        dn_conv: Vec<Vec<u8>>,
        dn_rec: Vec<Vec<u8>>,
        kv_k: Vec<Vec<u8>>,
        kv_v: Vec<Vec<u8>>,
        mtp: Option<MtpSnapshot>,
    ) -> Self {
        Self {
            tokens,
            dn_conv,
            dn_rec,
            kv_len,
            kv_k,
            kv_v,
            q4_cow_k_pages: Vec::new(),
            q4_cow_v_pages: Vec::new(),
            q4_cow_idx_pages: Vec::new(),
            rope_pos_delta: 0,
            vision_hash: 0,
            mtp,
            dflash2: None,
            exact_logits: None,
        }
    }

    pub fn with_q4_cow_pages(
        mut self,
        k_pages: Vec<Vec<SharedKvPage>>,
        v_pages: Vec<Vec<SharedKvPage>>,
    ) -> Self {
        self.q4_cow_k_pages = k_pages;
        self.q4_cow_v_pages = v_pages;
        self
    }

    pub fn with_q4_cow_idx_pages(mut self, idx_pages: Vec<Vec<SharedKvPage>>) -> Self {
        self.q4_cow_idx_pages = idx_pages;
        self
    }

    pub fn with_multimodal_meta(mut self, rope_pos_delta: i32, vision_hash: u64) -> Self {
        self.rope_pos_delta = rope_pos_delta;
        self.vision_hash = vision_hash;
        self
    }

    pub fn set_vision_hash(&mut self, vision_hash: u64) {
        self.vision_hash = vision_hash;
    }

    pub fn q4_cow_pages(&self) -> (&[Vec<SharedKvPage>], &[Vec<SharedKvPage>]) {
        (&self.q4_cow_k_pages, &self.q4_cow_v_pages)
    }

    pub fn q4_cow_idx_pages(&self) -> &[Vec<SharedKvPage>] {
        &self.q4_cow_idx_pages
    }

    pub fn rope_pos_delta(&self) -> i32 {
        self.rope_pos_delta
    }

    pub fn vision_hash(&self) -> u64 {
        self.vision_hash
    }

    pub fn with_dflash2(mut self, df: Option<crate::dflash2::Dflash2Snapshot>) -> Self {
        self.dflash2 = df;
        self
    }

    pub fn dflash2_snapshot(&self) -> Option<&crate::dflash2::Dflash2Snapshot> {
        self.dflash2.as_ref()
    }

    pub fn set_exact_logits(&mut self, logits: Vec<f32>, argmax_idx: u32, argmax_val: f32) {
        self.exact_logits = Some((logits, argmax_idx, argmax_val));
    }

    pub fn exact_logits(&self) -> Option<(&[f32], u32, f32)> {
        self.exact_logits
            .as_ref()
            .map(|(v, idx, val)| (v.as_slice(), *idx, *val))
    }

    pub fn mtp_snapshot(&self) -> Option<&MtpSnapshot> {
        self.mtp.as_ref()
    }

    pub fn dn_slices(&self) -> (&[Vec<u8>], &[Vec<u8>]) {
        (&self.dn_conv, &self.dn_rec)
    }

    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub fn kv_slices(&self) -> impl Iterator<Item = (&[u8], &[u8])> {
        self.kv_k.iter().map(|v| v.as_slice()).zip(self.kv_v.iter().map(|v| v.as_slice()))
    }

    pub fn approx_bytes(&self) -> usize {
        let dn: usize = self.dn_conv.iter().map(|v| v.len()).sum::<usize>()
            + self.dn_rec.iter().map(|v| v.len()).sum::<usize>();
        let kv: usize = self.kv_k.iter().map(|v| v.len()).sum::<usize>()
            + self.kv_v.iter().map(|v| v.len()).sum::<usize>();
        let mtp_b = self.mtp.as_ref().map(|m| m.approx_bytes()).unwrap_or(0);
        let df_b = self
            .dflash2
            .as_ref()
            .map(|d| {
                d.k_rings.iter().map(|v| v.len()).sum::<usize>()
                    + d.v_rings.iter().map(|v| v.len()).sum::<usize>()
            })
            .unwrap_or(0);
        let logits_b = self
            .exact_logits
            .as_ref()
            .map(|(v, _, _)| v.len() * std::mem::size_of::<f32>())
            .unwrap_or(0);
        dn + kv + mtp_b + df_b + logits_b
    }

    /// Persist this prefix snapshot atomically to `path` in `SPFX0001` binary format.
    pub fn write_disk_file(
        &self,
        path: &Path,
        engine_sig: &str,
        kv_page_bytes: usize,
    ) -> Result<u64, String> {
        use std::io::{BufWriter, Write};
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create prefix cache dir {}: {e}", parent.display()))?;
        }
        let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
        let file = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, file);

        let write_u32 = |w: &mut BufWriter<std::fs::File>, v: u32| -> std::io::Result<()> {
            w.write_all(&v.to_le_bytes())
        };
        let write_u64 = |w: &mut BufWriter<std::fs::File>, v: u64| -> std::io::Result<()> {
            w.write_all(&v.to_le_bytes())
        };
        let write_vec_bytes = |w: &mut BufWriter<std::fs::File>, vecs: &[Vec<u8>]| -> std::io::Result<()> {
            write_u32(w, vecs.len() as u32)?;
            for v in vecs {
                write_u64(w, v.len() as u64)?;
                w.write_all(v)?;
            }
            Ok(())
        };
        let write_cow_pages = |w: &mut BufWriter<std::fs::File>,
                               layers: &[Vec<SharedKvPage>],
                               page_bytes_hint: usize|
         -> std::io::Result<()> {
            write_u32(w, layers.len() as u32)?;
            for pages in layers {
                write_u32(w, pages.len() as u32)?;
                for p in pages {
                    let plen = if page_bytes_hint > 0 { page_bytes_hint } else { p.length() };
                    write_u64(w, plen as u64)?;
                    let slice = buf_slice::<u8>(p, plen);
                    w.write_all(slice)?;
                }
            }
            Ok(())
        };

        (|| -> std::io::Result<()> {
            w.write_all(b"SPFX0002")?;
            let sig_b = engine_sig.as_bytes();
            write_u32(&mut w, sig_b.len() as u32)?;
            w.write_all(sig_b)?;
            write_u32(&mut w, self.tokens.len() as u32)?;
            for &t in &self.tokens {
                write_u32(&mut w, t)?;
            }
            write_u64(&mut w, self.kv_len as u64)?;
            write_u32(&mut w, self.rope_pos_delta as u32)?;
            write_u64(&mut w, self.vision_hash)?;
            write_vec_bytes(&mut w, &self.dn_conv)?;
            write_vec_bytes(&mut w, &self.dn_rec)?;
            write_vec_bytes(&mut w, &self.kv_k)?;
            write_vec_bytes(&mut w, &self.kv_v)?;
            write_cow_pages(&mut w, &self.q4_cow_k_pages, kv_page_bytes)?;
            write_cow_pages(&mut w, &self.q4_cow_v_pages, kv_page_bytes)?;
            write_cow_pages(&mut w, &self.q4_cow_idx_pages, 0)?;
            if let Some(ref df) = self.dflash2 {
                w.write_all(&[1u8])?;
                write_u32(&mut w, df.pos)?;
                write_vec_bytes(&mut w, &df.k_rings)?;
                write_vec_bytes(&mut w, &df.v_rings)?;
            } else {
                w.write_all(&[0u8])?;
            }
            w.flush()?;
            Ok(())
        })()
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("write {}: {e}", tmp_path.display())
        })?;
        drop(w);
        let written = std::fs::metadata(&tmp_path).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp_path, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("rename {} -> {}: {e}", tmp_path.display(), path.display())
        })?;
        Ok(written)
    }

    /// Load a persisted `SPFX0001` prefix snapshot from `path`, verifying exact `engine_sig` and `expected_tokens`.
    pub fn read_disk_file<F>(
        path: &Path,
        expected_sig: &str,
        expected_tokens: &[u32],
        mut alloc_page: F,
    ) -> Result<Option<Self>, String>
    where
        F: FnMut(&[u8]) -> Result<SharedKvPage, String>,
    {
        use std::io::{BufReader, Read};
        let file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("open {}: {e}", path.display())),
        };
        let mut r = BufReader::with_capacity(1 << 20, file);
        let read_u32 = |r: &mut BufReader<std::fs::File>| -> std::io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64 = |r: &mut BufReader<std::fs::File>| -> std::io::Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let read_vec_bytes =
            |r: &mut BufReader<std::fs::File>| -> std::io::Result<Vec<Vec<u8>>> {
                let n = read_u32(r)? as usize;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let len = read_u64(r)? as usize;
                    let mut buf = vec![0u8; len];
                    r.read_exact(&mut buf)?;
                    out.push(buf);
                }
                Ok(out)
            };

        let mut magic = [0u8; 8];
        if r.read_exact(&mut magic).is_err() || &magic != b"SPFX0002" {
            return Ok(None);
        }
        let sig_len = read_u32(&mut r).map_err(|e| format!("read sig len: {e}"))? as usize;
        if sig_len > 4096 {
            return Ok(None);
        }
        let mut sig_bytes = vec![0u8; sig_len];
        r.read_exact(&mut sig_bytes)
            .map_err(|e| format!("read sig: {e}"))?;
        if sig_bytes != expected_sig.as_bytes() {
            return Ok(None);
        }
        let tok_len = read_u32(&mut r).map_err(|e| format!("read tok len: {e}"))? as usize;
        if tok_len != expected_tokens.len() {
            return Ok(None);
        }
        let mut tokens = Vec::with_capacity(tok_len);
        for _ in 0..tok_len {
            tokens.push(read_u32(&mut r).map_err(|e| format!("read tok: {e}"))?);
        }
        if tokens != expected_tokens {
            return Ok(None);
        }
        let kv_len = read_u64(&mut r).map_err(|e| format!("read kv_len: {e}"))? as usize;
        let rope_pos_delta = read_u32(&mut r).map_err(|e| format!("read rope_delta: {e}"))? as i32;
        let vision_hash = read_u64(&mut r).map_err(|e| format!("read vision_hash: {e}"))?;
        let dn_conv = read_vec_bytes(&mut r).map_err(|e| format!("read dn_conv: {e}"))?;
        let dn_rec = read_vec_bytes(&mut r).map_err(|e| format!("read dn_rec: {e}"))?;
        let kv_k = read_vec_bytes(&mut r).map_err(|e| format!("read kv_k: {e}"))?;
        let kv_v = read_vec_bytes(&mut r).map_err(|e| format!("read kv_v: {e}"))?;

        let read_cow_pages =
            |r: &mut BufReader<std::fs::File>,
             alloc_page: &mut F|
             -> Result<Vec<Vec<SharedKvPage>>, String> {
                let n_layers = read_u32(r).map_err(|e| format!("read cow layers: {e}"))? as usize;
                let mut layers = Vec::with_capacity(n_layers);
                let mut scratch = Vec::new();
                for _ in 0..n_layers {
                    let n_pages = read_u32(r).map_err(|e| format!("read cow pages: {e}"))? as usize;
                    let mut pages = Vec::with_capacity(n_pages);
                    for _ in 0..n_pages {
                        let plen =
                            read_u64(r).map_err(|e| format!("read cow page len: {e}"))? as usize;
                        scratch.resize(plen, 0u8);
                        r.read_exact(&mut scratch)
                            .map_err(|e| format!("read cow page bytes: {e}"))?;
                        pages.push(alloc_page(&scratch)?);
                    }
                    layers.push(pages);
                }
                Ok(layers)
            };

        let q4_cow_k_pages = read_cow_pages(&mut r, &mut alloc_page)?;
        let q4_cow_v_pages = read_cow_pages(&mut r, &mut alloc_page)?;
        let q4_cow_idx_pages = read_cow_pages(&mut r, &mut alloc_page)?;

        let mut has_df = [0u8; 1];
        r.read_exact(&mut has_df)
            .map_err(|e| format!("read df flag: {e}"))?;
        let dflash2 = if has_df[0] != 0 {
            let pos = read_u32(&mut r).map_err(|e| format!("read df pos: {e}"))?;
            let k_rings = read_vec_bytes(&mut r).map_err(|e| format!("read df k: {e}"))?;
            let v_rings = read_vec_bytes(&mut r).map_err(|e| format!("read df v: {e}"))?;
            Some(crate::dflash2::Dflash2Snapshot {
                pos,
                k_rings,
                v_rings,
            })
        } else {
            None
        };

        Ok(Some(Self {
            tokens,
            dn_conv,
            dn_rec,
            kv_len,
            kv_k,
            kv_v,
            q4_cow_k_pages,
            q4_cow_v_pages,
            q4_cow_idx_pages,
            rope_pos_delta,
            vision_hash,
            mtp: None,
            dflash2,
            exact_logits: None,
        }))
    }
}

/// Deterministic 128-bit content key for disk prefix cache files (always paired with exact signature + token match on read).
pub fn prefix_cache_key_hex(engine_sig: &str, tokens: &[u32]) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for &b in engine_sig.as_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_add((b as u64).wrapping_mul(0x9e3779b97f4a7c15));
        h2 = h2.rotate_left(27).wrapping_mul(0xbf58476d1ce4e5b9);
    }
    h1 ^= 0xff;
    h2 ^= tokens.len() as u64;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
        }
        h2 = h2.wrapping_add((t as u64).wrapping_mul(0x94d049bb133111eb));
        h2 = h2.rotate_left(31).wrapping_mul(0xbf58476d1ce4e5b9);
    }
    format!("{h1:016x}{h2:016x}")
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedArgs {
    token_id: u32,
    h: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsArgs {
    n: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MatvecArgs {
    m: u32,
    k: u32,
    add_residual: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeltaNetArgs {
    ring_pos: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnArgs {
    pos: u32,
    max_seq: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeArgs {
    h: u32,
    i: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxArgs {
    vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GridBarrier {
    count: u32,
    epoch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PersistentLayerDesc {
    is_linear: u32,
    _pad: u32,
    input_layernorm: u64,
    post_attention_layernorm: u64,
    in0_p: u64,
    in1_p: u64,
    in2_p: u64,
    in3_p: u64,
    aux0: u64, aux1: u64, aux2: u64, aux3: u64,
    state0: u64, state1: u64,
    out_p: u64,
    router_p: u64,
    sw_gate_up_p: u64,
    sw_down_p: u64,
    sh_gate_up_p: u64,
    sh_down_p: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PersistentScratchDesc {
    hidden: u64,
    qkv: u64,
    z: u64,
    a_in: u64,
    b_in: u64,
    k_tmp: u64,
    v_tmp: u64,
    q_rope: u64,
    head_out: u64,
    head_sq4: u64,
    attn_half: u64,
    attn_gsum: u64,
    router_logits: u64,
    shared_logit: u64,
    top_ids: u64,
    top_weights: u64,
    inter: u64,
    final_scaled: u64,
    final_gsum: u64,
    embed_p: u64,
    final_norm_w: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PersistentRunArgs {
    token_id: u32,
    pos: u32,
    max_seq: u32,
    num_layers: u32,
    eps: f32,
    stage_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SpecLayerDesc {
    is_linear: u32,
    _pad: u32,
    input_layernorm: u64,
    post_attention_layernorm: u64,
    in0_p: u64,
    in1_p: u64,
    in2_p: u64,
    in3_p: u64,
    aux0: u64, aux1: u64, aux2: u64, aux3: u64,
    state0: u64, state1: u64,
    state0_alt: u64, state1_alt: u64,
    replay_qkv: u64, replay_ab: u64,
    out_p: u64,
    router_p: u64,
    sw_gate_up_p: u64,
    sw_down_p: u64,
    sh_gate_up_p: u64,
    sh_down_p: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SpecScratchDesc {
    token_ids: u64,
    hidden: u64,
    x_norm_half: u64,
    x_gsum: u64,
    qkv: u64,
    z: u64,
    a_in: u64,
    b_in: u64,
    k_tmp: u64,
    v_tmp: u64,
    q_rope: u64,
    attn_half: u64,
    attn_gsum: u64,
    router_logits: u64,
    shared_logit: u64,
    top_weights: u64,
    exp_meta: u64,
    inter_half: u64,
    down_tmp: u64,
    final_scaled: u64,
    final_gsum: u64,
    embed_p: u64,
    final_norm_w: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SpecRunArgs {
    b: u32,
    start_pos: u32,
    max_seq: u32,
    num_layers: u32,
    eps: f32,
    stage_mask: u32,
    tree_mode: u32,
    moe_budget: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SpecLmHeadArgs {
    vocab_size: u32,
    b: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CommitArgs {
    num_accept: u32,
    start_pos: u32,
    path_packed: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CommitLinearDesc {
    conv_w: u64,
    a_log: u64,
    dt_bias: u64,
    conv_state_src: u64,
    conv_state_dst: u64,
    rec_state: u64,
    replay_qkv: u64,
    replay_ab: u64,
}

struct SpecPipelines {
    verify: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    verify_tree: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    verify_b6: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    verify_budget: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    verify_tree_budget: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    verify_b6_budget: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    multi_slot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    lm_head: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    lm_head_b6: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    argmax_part: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    argmax_final: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    dn_commit: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

struct SpecScratch {
    token_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    hidden: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_norm_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    qkv: Retained<ProtocolObject<dyn MTLBuffer>>,
    z: Retained<ProtocolObject<dyn MTLBuffer>>,
    a_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    shared_logit: Retained<ProtocolObject<dyn MTLBuffer>>,
    top_weights: Retained<ProtocolObject<dyn MTLBuffer>>,
    exp_meta: Retained<ProtocolObject<dyn MTLBuffer>>,
    inter_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    down_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    final_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    final_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_part_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_part_idx: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_id: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_val: Retained<ProtocolObject<dyn MTLBuffer>>,
    layers_desc: Retained<ProtocolObject<dyn MTLBuffer>>,
    scratch_desc: Retained<ProtocolObject<dyn MTLBuffer>>,
    run_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    lm_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    commit_descs: Retained<ProtocolObject<dyn MTLBuffer>>,
    commit_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    multi_slot_meta: Retained<ProtocolObject<dyn MTLBuffer>>,
}

struct DeltaNetState {
    conv_state: Retained<ProtocolObject<dyn MTLBuffer>>,     // [8192 * 4] f32
    rec_state: Retained<ProtocolObject<dyn MTLBuffer>>,      // [32 * 128 * 128] f32
    conv_state_alt: Retained<ProtocolObject<dyn MTLBuffer>>, // [8192 * 4] f32
    rec_state_alt: Retained<ProtocolObject<dyn MTLBuffer>>,  // [32 * 128 * 128] f32
    replay_qkv: Retained<ProtocolObject<dyn MTLBuffer>>,     // [MAX_SPEC_B * 8192] f32
    replay_ab: Retained<ProtocolObject<dyn MTLBuffer>>,      // [MAX_SPEC_B * 64] f32
}

struct FullAttnCache {
    k_cache: Retained<ProtocolObject<dyn MTLBuffer>>, // [2 * max_seq * 256] f16
    v_cache: Retained<ProtocolObject<dyn MTLBuffer>>, // [2 * max_seq * 256] f16
}

pub const QWEN36_MAX_BATCH_SLOTS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen36MultiSlotMeta {
    state0: [u64; QWEN36_MAX_BATCH_SLOTS],
    state1: [u64; QWEN36_MAX_BATCH_SLOTS],
    slot_pos: [u32; QWEN36_MAX_BATCH_SLOTS],
}

struct Qwen36ExtraSlot {
    dn_conv: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    dn_rec: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    kv_caches: Vec<FullAttnCache>,
    pos: u32,
}

struct StaticArgs {
    rms_2048: Retained<ProtocolObject<dyn MTLBuffer>>,
    mv_2048_4096_add: Retained<ProtocolObject<dyn MTLBuffer>>,
    mv_2048_4096_raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    mv_vocab_2048: Retained<ProtocolObject<dyn MTLBuffer>>,
    moe_2048_512: Retained<ProtocolObject<dyn MTLBuffer>>,
    argmax_vocab: Retained<ProtocolObject<dyn MTLBuffer>>,
}

struct Scratch {
    hidden: Retained<ProtocolObject<dyn MTLBuffer>>,        // [2048]
    x_norm: Retained<ProtocolObject<dyn MTLBuffer>>,        // [2048]
    x_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,      // [2048]
    x_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,        // [32]
    qkv: Retained<ProtocolObject<dyn MTLBuffer>>,           // [8192] (reused as q_proj_out)
    z: Retained<ProtocolObject<dyn MTLBuffer>>,             // [4096]
    a_in: Retained<ProtocolObject<dyn MTLBuffer>>,          // [32]
    b_in: Retained<ProtocolObject<dyn MTLBuffer>>,          // [32]
    k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,         // [512]
    v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,         // [512]
    q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,        // [4096]
    attn_out: Retained<ProtocolObject<dyn MTLBuffer>>,      // [4096] (DeltaNet head_out)
    attn_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,   // [4096] pre-scaled attn output
    attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,     // [64] group sums of attn output
    head_sq4: Retained<ProtocolObject<dyn MTLBuffer>>,      // [128] (32 heads x 4 partial sq sums)
    attn_proj_dbg: Retained<ProtocolObject<dyn MTLBuffer>>, // [2048]
    router_logits: Retained<ProtocolObject<dyn MTLBuffer>>, // [256]
    shared_logit: Retained<ProtocolObject<dyn MTLBuffer>>,  // [1]
    top_ids: Retained<ProtocolObject<dyn MTLBuffer>>,       // [8] u32
    top_weights: Retained<ProtocolObject<dyn MTLBuffer>>,   // [9] f32
    inter: Retained<ProtocolObject<dyn MTLBuffer>>,         // [9 * 512]
    mlp_out_dbg: Retained<ProtocolObject<dyn MTLBuffer>>,   // [2048]
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,        // [248320]
    argmax_part_val: Retained<ProtocolObject<dyn MTLBuffer>>, // [64] f32
    argmax_part_idx: Retained<ProtocolObject<dyn MTLBuffer>>, // [64] u32
    argmax_id: Retained<ProtocolObject<dyn MTLBuffer>>,     // [1] u32
    argmax_val: Retained<ProtocolObject<dyn MTLBuffer>>,    // [1] f32
    embed_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    dn_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    inter_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    grid_bar: Retained<ProtocolObject<dyn MTLBuffer>>,
    persist_layers: Retained<ProtocolObject<dyn MTLBuffer>>,
    persist_scratch: Retained<ProtocolObject<dyn MTLBuffer>>,
    persist_args: Retained<ProtocolObject<dyn MTLBuffer>>,
}

struct PrefillPipelines {
    embed: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    rmsnorm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    q4_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    q4_mma_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    dn_conv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    dn_recur: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    dn_norm_pre: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    attn_prep: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    attn_dec: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    q8_router: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    route_top8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    bucket_build: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    moe_gu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    moe_dn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    moe_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

struct PrefillScratch {
    token_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    hidden: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    x_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    qkv: Retained<ProtocolObject<dyn MTLBuffer>>,
    qkv_conv: Retained<ProtocolObject<dyn MTLBuffer>>,
    z: Retained<ProtocolObject<dyn MTLBuffer>>,
    a_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    b_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    head_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    head_sq4: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_scaled: Retained<ProtocolObject<dyn MTLBuffer>>,
    attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    shared_logit: Retained<ProtocolObject<dyn MTLBuffer>>,
    top_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    top_weights: Retained<ProtocolObject<dyn MTLBuffer>>,
    exp_counts: Retained<ProtocolObject<dyn MTLBuffer>>,
    exp_offsets: Retained<ProtocolObject<dyn MTLBuffer>>,
    bucket_tok: Retained<ProtocolObject<dyn MTLBuffer>>,
    bucket_slot: Retained<ProtocolObject<dyn MTLBuffer>>,
    inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    down_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_base: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_m8192: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_m4096: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_m512: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_m32: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_out_add: Retained<ProtocolObject<dyn MTLBuffer>>,
}

pub struct Qwen36Engine {
    pub ctx: Metal4Context,
    pub cfg: ModelConfig,
    pub weights: Qwen36Weights,
    pub max_seq: usize,
    pub pos: u32,
    p_embed: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rmsnorm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_lin_in: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_fa_qkv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q4_pre: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_dn_norm_pre: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_out_pre: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_deltanet: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_attn_prep: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_attn_dec: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_norm_router: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_route: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_gu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_dn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_part: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_final: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_persistent: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pf_pipe: PrefillPipelines,
    pf_scratch: PrefillScratch,
    spec_pipe: SpecPipelines,
    spec_scratch: SpecScratch,
    static_args: StaticArgs,
    scratch: Scratch,
    dn_states: Vec<DeltaNetState>,
    kv_caches: Vec<FullAttnCache>,
    extra_slots: Vec<Option<Qwen36ExtraSlot>>,
    pending_dn_commit: bool,
    pub moe_budget: u32,
    pub mtp: Option<MtpState>,
}

impl Drop for Qwen36Engine {
    fn drop(&mut self) {
        self.ctx.reset_residency();
    }
}

fn fill_arg<T: Copy>(ctx: &Metal4Context, v: T) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
    let b = ctx.alloc_shared(std::mem::size_of::<T>().max(64))?;
    buf_slice_mut::<T>(&b, 1)[0] = v;
    Ok(b)
}

impl Qwen36Engine {
    pub fn load(model_dir: &Path, max_seq: usize) -> Result<Self, String> {
        Self::load_with_kv_int8(model_dir, max_seq, false, false)
    }

    pub fn load_with_opts(model_dir: &Path, max_seq: usize, moe_3bit: bool) -> Result<Self, String> {
        Self::load_with_kv_int8(model_dir, max_seq, moe_3bit, false)
    }

    pub fn load_with_kv_int8(model_dir: &Path, max_seq: usize, moe_3bit: bool, kv_int8: bool) -> Result<Self, String> {
        Self::load_with_kv_mode(model_dir, max_seq, moe_3bit, kv_int8, false)
    }

    pub fn load_with_kv_mode(model_dir: &Path, max_seq: usize, moe_3bit: bool, kv_int8: bool, kv_q4: bool) -> Result<Self, String> {
        let gguf_opt = crate::gguf::resolve_gguf_file(model_dir);
        let (mut cfg, effective_moe_3bit) = if let Some(ref gp) = gguf_opt {
            let gf = crate::gguf::GgufFile::open(gp)?;
            (gf.to_hybrid_moe_config()?, false)
        } else {
            (ModelConfig::from_dir(model_dir)?, moe_3bit)
        };
        cfg.kv_int8 = kv_int8 && !kv_q4;
        cfg.kv_q4 = kv_q4;
        let mut ctx = Metal4Context::new()?;
        let def_hdr = cfg.shader_header(effective_moe_3bit);
        let qwen36_src = format!("{def_hdr}{QWEN36_SHADER}");
        let pf_src = format!("{def_hdr}{QWEN36_PREFILL_SHADER}");
        let spec_src = format!("{def_hdr}{QWEN36_SPEC_SHADER}");
        let lib = ctx.compile_library(&qwen36_src)?;

        let p_embed = ctx.make_pipeline(&lib, "embed_q4_lookup", false, None)?;
        let p_rmsnorm = ctx.make_pipeline(&lib, "rmsnorm_prescale", false, None)?;
        let p_lin_in = ctx.make_pipeline(&lib, "fused_lin_in_proj", false, None)?;
        let p_fa_qkv = ctx.make_pipeline(&lib, "fused_fa_qkv_proj", false, None)?;
        let p_q4_pre = ctx.make_pipeline(&lib, "q4_matvec_prescaled", false, None)?;
        let p_dn_norm_pre = ctx.make_pipeline(&lib, "deltanet_norm_prescale", false, None)?;
        let p_out_pre = ctx.make_pipeline(&lib, "q4_out_proj_prescaled", false, None)?;
        let p_deltanet = ctx.make_pipeline(&lib, "deltanet_step_128tg", false, None)?;
        let p_attn_prep = ctx.make_pipeline(&lib, "attn_qk_norm_rope_kv", false, None)?;
        let p_attn_dec = ctx.make_pipeline(&lib, "attn_gqa_decode_gated", false, None)?;
        let p_norm_router = ctx.make_pipeline(&lib, "fused_norm_q8_router", false, None)?;
        let p_route = ctx.make_pipeline(&lib, "moe_route_top8", false, None)?;
        let p_moe_gu = ctx.make_pipeline(&lib, "moe9_mlx_gate_up", false, None)?;
        let p_moe_dn = ctx.make_pipeline(&lib, "moe9_mlx_down_add_residual", false, None)?;
        let p_argmax_part = ctx.make_pipeline(&lib, "argmax_vocab_part", false, None)?;
        let p_argmax_final = ctx.make_pipeline(&lib, "argmax_vocab_final", false, None)?;
        let p_persistent = ctx.make_pipeline(&lib, "qwen36_persistent_40layers", true, None)?;

        let pf_lib = ctx.compile_library(&pf_src)?;
        let pf_pipe = PrefillPipelines {
            embed: ctx.make_pipeline(&pf_lib, "embed_q4_batch", false, None)?,
            rmsnorm: ctx.make_pipeline(&pf_lib, "rmsnorm_prescale_batch", false, None)?,
            q4_mma: ctx.make_pipeline(&pf_lib, "q4_gemm_mma_batch", false, None)?,
            q4_mma_q4: ctx.make_pipeline(&pf_lib, "q4_gemm_mma_batch_q4", false, None)?,
            dn_conv: ctx.make_pipeline(&pf_lib, "deltanet_conv1d_batch", false, None)?,
            dn_recur: ctx.make_pipeline(&pf_lib, "deltanet_recur_batch", false, None)?,
            dn_norm_pre: ctx.make_pipeline(&pf_lib, "deltanet_norm_prescale_batch", false, None)?,
            attn_prep: ctx.make_pipeline(&pf_lib, "attn_qk_norm_rope_kv_batch", false, None)?,
            attn_dec: ctx.make_pipeline(&pf_lib, "attn_gqa_prefill_batch", false, None)?,
            q8_router: ctx.make_pipeline(&pf_lib, "q8_router_batch", false, None)?,
            route_top8: ctx.make_pipeline(&pf_lib, "moe_route_top8_batch", false, None)?,
            bucket_build: ctx.make_pipeline(&pf_lib, "moe_bucket_build", false, None)?,
            moe_gu: ctx.make_pipeline(&pf_lib, "moe_gate_up_bucket_mma", false, None)?,
            moe_dn: ctx.make_pipeline(&pf_lib, "moe_down_bucket_mma", false, None)?,
            moe_reduce: ctx.make_pipeline(&pf_lib, "moe_reduce_add_batch", false, None)?,
        };

        let c = MAX_PREFILL_CHUNK;
        let pf_scratch = PrefillScratch {
            token_ids: ctx.alloc_shared_zeroed(c * 4)?,
            hidden: ctx.alloc_shared_zeroed(c * HIDDEN_SIZE * 4)?,
            x_norm: ctx.alloc_shared_zeroed(c * HIDDEN_SIZE * 4)?,
            x_scaled: ctx.alloc_shared_zeroed(c * HIDDEN_SIZE * 4)?,
            x_gsum: ctx.alloc_shared_zeroed(c * 32 * 4)?,
            qkv: ctx.alloc_shared_zeroed(c * 8192 * 4)?,
            qkv_conv: ctx.alloc_shared_zeroed(c * 8192 * 4)?,
            z: ctx.alloc_shared_zeroed(c * 4096 * 4)?,
            a_in: ctx.alloc_shared_zeroed(c * 32 * 4)?,
            b_in: ctx.alloc_shared_zeroed(c * 32 * 4)?,
            k_tmp: ctx.alloc_shared_zeroed(c * 512 * 4)?,
            v_tmp: ctx.alloc_shared_zeroed(c * 512 * 4)?,
            q_rope: ctx.alloc_shared_zeroed(c * 4096 * 4)?,
            head_out: ctx.alloc_shared_zeroed(c * 4096 * 4)?,
            head_sq4: ctx.alloc_shared_zeroed(c * 128 * 4)?,
            attn_scaled: ctx.alloc_shared_zeroed(c * 4096 * 4)?,
            attn_gsum: ctx.alloc_shared_zeroed(c * 64 * 4)?,
            router_logits: ctx.alloc_shared_zeroed(c * cfg.num_experts * 4)?,
            shared_logit: ctx.alloc_shared_zeroed(c * 4)?,
            top_ids: ctx.alloc_shared_zeroed(c * cfg.top_k * 4)?,
            top_weights: ctx.alloc_shared_zeroed(c * cfg.num_slots * 4)?,
            exp_counts: ctx.alloc_shared_zeroed(cfg.num_experts * 4)?,
            exp_offsets: ctx.alloc_shared_zeroed(cfg.num_experts * 4)?,
            bucket_tok: ctx.alloc_shared_zeroed(c * cfg.top_k * 4)?,
            bucket_slot: ctx.alloc_shared_zeroed(c * cfg.top_k * 4)?,
            inter: ctx.alloc_shared_zeroed(c * cfg.num_slots * MOE_INTER * 4)?,
            down_tmp: ctx.alloc_shared_zeroed(c * cfg.num_slots * HIDDEN_SIZE * 4)?,
            args_base: ctx.alloc_shared_zeroed(64)?,
            args_m8192: ctx.alloc_shared_zeroed(64)?,
            args_m4096: ctx.alloc_shared_zeroed(64)?,
            args_m512: ctx.alloc_shared_zeroed(64)?,
            args_m32: ctx.alloc_shared_zeroed(64)?,
            args_out_add: ctx.alloc_shared_zeroed(64)?,
        };

        let weights = if let Some(ref gp) = gguf_opt {
            Qwen36Weights::load_gguf(&mut ctx, gp, &cfg)?
        } else {
            Qwen36Weights::load_with_opts(&mut ctx, model_dir, &cfg, effective_moe_3bit)?
        };

        let static_args = StaticArgs {
            rms_2048: fill_arg(&ctx, RmsArgs { n: HIDDEN_SIZE as u32, eps: cfg.rms_norm_eps })?,
            mv_2048_4096_add: fill_arg(&ctx, MatvecArgs { m: 2048, k: 4096, add_residual: 1 })?,
            mv_2048_4096_raw: fill_arg(&ctx, MatvecArgs { m: 2048, k: 4096, add_residual: 0 })?,
            mv_vocab_2048: fill_arg(&ctx, MatvecArgs { m: cfg.vocab_size as u32, k: 2048, add_residual: 0 })?,
            moe_2048_512: fill_arg(&ctx, MoeArgs { h: HIDDEN_SIZE as u32, i: MOE_INTER as u32 })?,
            argmax_vocab: fill_arg(&ctx, ArgmaxArgs { vocab_size: cfg.vocab_size as u32 })?,
        };

        let scratch = Scratch {
            hidden: ctx.alloc_shared_zeroed(HIDDEN_SIZE * 4)?,
            x_norm: ctx.alloc_shared_zeroed(HIDDEN_SIZE * 4)?,
            x_scaled: ctx.alloc_shared_zeroed(HIDDEN_SIZE * 4)?,
            x_gsum: ctx.alloc_shared_zeroed(32 * 4)?,
            qkv: ctx.alloc_shared_zeroed(8192 * 4)?,
            z: ctx.alloc_shared_zeroed(4096 * 4)?,
            a_in: ctx.alloc_shared_zeroed(32 * 4)?,
            b_in: ctx.alloc_shared_zeroed(32 * 4)?,
            k_tmp: ctx.alloc_shared_zeroed(512 * 4)?,
            v_tmp: ctx.alloc_shared_zeroed(512 * 4)?,
            q_rope: ctx.alloc_shared_zeroed(4096 * 4)?,
            attn_out: ctx.alloc_shared_zeroed(4096 * 4)?,
            attn_scaled: ctx.alloc_shared_zeroed(4096 * 4)?,
            attn_gsum: ctx.alloc_shared_zeroed(64 * 4)?,
            head_sq4: ctx.alloc_shared_zeroed(128 * 4)?,
            attn_proj_dbg: ctx.alloc_shared_zeroed(HIDDEN_SIZE * 4)?,
            router_logits: ctx.alloc_shared_zeroed(cfg.num_experts * 4)?,
            shared_logit: ctx.alloc_shared_zeroed(64)?,
            top_ids: ctx.alloc_shared_zeroed((cfg.top_k * 4).max(64))?,
            top_weights: ctx.alloc_shared_zeroed((cfg.num_slots * 4).max(64))?,
            inter: ctx.alloc_shared_zeroed(cfg.num_slots * MOE_INTER * 4)?,
            mlp_out_dbg: ctx.alloc_shared_zeroed(HIDDEN_SIZE * 4)?,
            logits: ctx.alloc_shared_zeroed(cfg.vocab_size * 4)?,
            argmax_part_val: ctx.alloc_shared_zeroed(1024 * 4)?,
            argmax_part_idx: ctx.alloc_shared_zeroed(1024 * 4)?,
            argmax_id: ctx.alloc_shared_zeroed(64)?,
            argmax_val: ctx.alloc_shared_zeroed(64)?,
            embed_args: ctx.alloc_shared_zeroed(64)?,
            dn_args: ctx.alloc_shared_zeroed(64)?,
            attn_args: ctx.alloc_shared_zeroed(64)?,
            attn_half: ctx.alloc_shared_zeroed(4096 * 2)?,
            inter_half: ctx.alloc_shared_zeroed(cfg.num_slots * MOE_INTER * 2)?,
            grid_bar: ctx.alloc_shared_zeroed(64)?,
            persist_layers: ctx.alloc_shared_zeroed(cfg.num_layers * std::mem::size_of::<PersistentLayerDesc>())?,
            persist_scratch: ctx.alloc_shared_zeroed(std::mem::size_of::<PersistentScratchDesc>().max(64))?,
            persist_args: ctx.alloc_shared_zeroed(64)?,
        };

        let spec_lib = ctx.compile_library(&spec_src)?;
        let spec_pipe = SpecPipelines {
            verify: ctx.make_pipeline(&spec_lib, "qwen36_persistent_verify_b", true, None)?,
            verify_tree: ctx.make_pipeline(&spec_lib, "qwen36_persistent_verify_tree_b", true, None)?,
            verify_b6: ctx.make_pipeline(&spec_lib, "qwen36_persistent_verify_b6", true, None)?,
            verify_budget: ctx.make_pipeline(&spec_lib, "qwen36_persistent_verify_b_budget", true, None)?,
            verify_tree_budget: ctx.make_pipeline(&spec_lib, "qwen36_persistent_verify_tree_b_budget", true, None)?,
            verify_b6_budget: ctx.make_pipeline(&spec_lib, "qwen36_persistent_verify_b6_budget", true, None)?,
            multi_slot: ctx.make_pipeline(&spec_lib, "qwen36_persistent_multi_slot", true, None)?,
            lm_head: ctx.make_pipeline(&spec_lib, "q4_lm_head_prescaled_b", false, None)?,
            lm_head_b6: ctx.make_pipeline(&spec_lib, "q4_lm_head_prescaled_b6", false, None)?,
            argmax_part: ctx.make_pipeline(&spec_lib, "argmax_vocab_part_b", false, None)?,
            argmax_final: ctx.make_pipeline(&spec_lib, "argmax_vocab_final_b", false, None)?,
            dn_commit: ctx.make_pipeline(&spec_lib, "deltanet_commit_all30", false, None)?,
        };

        let sb = MAX_SPEC_B;
        let spec_scratch = SpecScratch {
            token_ids: ctx.alloc_shared_zeroed((sb * 4).max(64))?,
            hidden: ctx.alloc_shared_zeroed(sb * HIDDEN_SIZE * 4)?,
            x_norm_half: ctx.alloc_shared_zeroed(sb * HIDDEN_SIZE * 2)?,
            x_gsum: ctx.alloc_shared_zeroed(sb * 32 * 4)?,
            qkv: ctx.alloc_shared_zeroed(sb * 8192 * 4)?,
            z: ctx.alloc_shared_zeroed(sb * 4096 * 4)?,
            a_in: ctx.alloc_shared_zeroed(sb * 32 * 4)?,
            b_in: ctx.alloc_shared_zeroed(sb * 32 * 4)?,
            k_tmp: ctx.alloc_shared_zeroed(sb * 512 * 4)?,
            v_tmp: ctx.alloc_shared_zeroed(sb * 512 * 4)?,
            q_rope: ctx.alloc_shared_zeroed(sb * 4096 * 4)?,
            attn_half: ctx.alloc_shared_zeroed(sb * 4096 * 2)?,
            attn_gsum: ctx.alloc_shared_zeroed(sb * 64 * 4)?,
            router_logits: ctx.alloc_shared_zeroed(sb * cfg.num_experts * 4)?,
            shared_logit: ctx.alloc_shared_zeroed((sb * 4).max(64))?,
            top_weights: ctx.alloc_shared_zeroed(sb * cfg.num_slots * 4)?,
            exp_meta: ctx.alloc_shared_zeroed(256 * 4)?,
            inter_half: ctx.alloc_shared_zeroed(sb * cfg.num_slots * MOE_INTER * 2)?,
            down_tmp: ctx.alloc_shared_zeroed(sb * cfg.num_slots * HIDDEN_SIZE * 4)?,
            final_scaled: ctx.alloc_shared_zeroed(sb * HIDDEN_SIZE * 4)?,
            final_gsum: ctx.alloc_shared_zeroed(sb * 32 * 4)?,
            logits: ctx.alloc_shared_zeroed(sb * cfg.vocab_size * 4)?,
            argmax_part_val: ctx.alloc_shared_zeroed(sb * 1024 * 4)?,
            argmax_part_idx: ctx.alloc_shared_zeroed(sb * 1024 * 4)?,
            argmax_id: ctx.alloc_shared_zeroed((sb * 4).max(64))?,
            argmax_val: ctx.alloc_shared_zeroed((sb * 4).max(64))?,
            layers_desc: ctx.alloc_shared_zeroed(cfg.num_layers * std::mem::size_of::<SpecLayerDesc>())?,
            scratch_desc: ctx.alloc_shared_zeroed(std::mem::size_of::<SpecScratchDesc>().max(64))?,
            run_args: ctx.alloc_shared_zeroed(64)?,
            lm_args: ctx.alloc_shared_zeroed(64)?,
            commit_descs: ctx.alloc_shared_zeroed(cfg.num_linear_layers * std::mem::size_of::<CommitLinearDesc>())?,
            commit_args: ctx.alloc_shared_zeroed(64)?,
            multi_slot_meta: ctx.alloc_shared_zeroed((cfg.num_layers * std::mem::size_of::<Qwen36MultiSlotMeta>()).max(256))?,
        };

        let mut dn_states = Vec::with_capacity(cfg.num_linear_layers);
        for _ in 0..cfg.num_linear_layers {
            dn_states.push(DeltaNetState {
                conv_state: ctx.alloc_shared_zeroed(8192 * 4 * 4)?,
                rec_state: ctx.alloc_shared_zeroed(32 * 128 * 128 * 4)?,
                conv_state_alt: ctx.alloc_shared_zeroed(8192 * 4 * 4)?,
                rec_state_alt: ctx.alloc_shared_zeroed(32 * 128 * 128 * 4)?,
                replay_qkv: ctx.alloc_shared_zeroed(sb * 8192 * 4)?,
                replay_ab: ctx.alloc_shared_zeroed(sb * 64 * 4)?,
            });
        }

        let kv_bytes = if cfg.kv_q4 {
            2 * max_seq * (128 + 32)
        } else if cfg.kv_int8 {
            2 * max_seq * (256 + 4)
        } else {
            2 * max_seq * 256 * 2
        };
        let mut kv_caches = Vec::with_capacity(cfg.num_full_layers);
        for _ in 0..cfg.num_full_layers {
            kv_caches.push(FullAttnCache {
                k_cache: ctx.alloc_shared_zeroed(kv_bytes)?,
                v_cache: ctx.alloc_shared_zeroed(kv_bytes)?,
            });
        }

        // Populate persistent layer descriptor table & scratch pointers
        {
            let pl = buf_slice_mut::<PersistentLayerDesc>(&scratch.persist_layers, cfg.num_layers);
            let mut di = 0usize;
            let mut fi = 0usize;
            for l in 0..cfg.num_layers {
                let lw = &weights.layers[l];
                let mlp = &lw.mlp;
                pl[l] = match &lw.attn {
                    AttnWeights::Linear(dn) => {
                        let st = &dn_states[di];
                        di += 1;
                        PersistentLayerDesc {
                            is_linear: 1,
                            _pad: 0,
                            input_layernorm: lw.input_layernorm,
                            post_attention_layernorm: lw.post_attention_layernorm,
                            in0_p: dn.in_proj_qkv.packed,
                            in1_p: dn.in_proj_z.packed,
                            in2_p: dn.in_proj_a.packed,
                            in3_p: dn.in_proj_b.packed,
                            aux0: dn.conv1d_w, aux1: dn.a_log, aux2: dn.dt_bias, aux3: dn.norm_w,
                            state0: st.conv_state.gpuAddress(),
                            state1: st.rec_state.gpuAddress(),
                            out_p: dn.out_proj.packed,
                            router_p: mlp.router_p,
                            sw_gate_up_p: mlp.switch_gate_up.packed,
                            sw_down_p: mlp.switch_down.packed,
                            sh_gate_up_p: mlp.shared_gate_up.packed,
                            sh_down_p: mlp.shared_down.packed,
                        }
                    }
                    AttnWeights::Full(fa) => {
                        let kv = &kv_caches[fi];
                        fi += 1;
                        PersistentLayerDesc {
                            is_linear: 0,
                            _pad: 0,
                            input_layernorm: lw.input_layernorm,
                            post_attention_layernorm: lw.post_attention_layernorm,
                            in0_p: fa.q_proj.packed,
                            in1_p: fa.k_proj.packed,
                            in2_p: fa.v_proj.packed,
                            in3_p: 0,
                            aux0: fa.q_norm, aux1: fa.k_norm, aux2: 0, aux3: 0,
                            state0: kv.k_cache.gpuAddress(),
                            state1: kv.v_cache.gpuAddress(),
                            out_p: fa.o_proj.packed,
                            router_p: mlp.router_p,
                            sw_gate_up_p: mlp.switch_gate_up.packed,
                            sw_down_p: mlp.switch_down.packed,
                            sh_gate_up_p: mlp.shared_gate_up.packed,
                            sh_down_p: mlp.shared_down.packed,
                        }
                    }
                };
            }
            buf_slice_mut::<PersistentScratchDesc>(&scratch.persist_scratch, 1)[0] = PersistentScratchDesc {
                hidden: scratch.hidden.gpuAddress(),
                qkv: scratch.qkv.gpuAddress(),
                z: scratch.z.gpuAddress(),
                a_in: scratch.a_in.gpuAddress(),
                b_in: scratch.b_in.gpuAddress(),
                k_tmp: scratch.k_tmp.gpuAddress(),
                v_tmp: scratch.v_tmp.gpuAddress(),
                q_rope: scratch.q_rope.gpuAddress(),
                head_out: scratch.attn_out.gpuAddress(),
                head_sq4: scratch.head_sq4.gpuAddress(),
                attn_half: scratch.attn_half.gpuAddress(),
                attn_gsum: scratch.attn_gsum.gpuAddress(),
                router_logits: scratch.router_logits.gpuAddress(),
                shared_logit: scratch.shared_logit.gpuAddress(),
                top_ids: scratch.top_ids.gpuAddress(),
                top_weights: scratch.top_weights.gpuAddress(),
                inter: scratch.inter_half.gpuAddress(),
                final_scaled: scratch.x_scaled.gpuAddress(),
                final_gsum: scratch.x_gsum.gpuAddress(),
                embed_p: weights.embed_tokens.packed,
                final_norm_w: weights.final_norm,
            };

            // Populate Speculative Verification layer descriptor table & commit table
            let sl = buf_slice_mut::<SpecLayerDesc>(&spec_scratch.layers_desc, cfg.num_layers);
            let cd = buf_slice_mut::<CommitLinearDesc>(&spec_scratch.commit_descs, cfg.num_linear_layers);
            let mut di = 0usize;
            let mut fi = 0usize;
            for l in 0..cfg.num_layers {
                let lw = &weights.layers[l];
                let mlp = &lw.mlp;
                sl[l] = match &lw.attn {
                    AttnWeights::Linear(dn) => {
                        let st = &dn_states[di];
                        cd[di] = CommitLinearDesc {
                            conv_w: dn.conv1d_w,
                            a_log: dn.a_log,
                            dt_bias: dn.dt_bias,
                            conv_state_src: st.conv_state.gpuAddress(),
                            conv_state_dst: st.conv_state_alt.gpuAddress(),
                            rec_state: st.rec_state.gpuAddress(),
                            replay_qkv: st.replay_qkv.gpuAddress(),
                            replay_ab: st.replay_ab.gpuAddress(),
                        };
                        di += 1;
                        SpecLayerDesc {
                            is_linear: 1,
                            _pad: 0,
                            input_layernorm: lw.input_layernorm,
                            post_attention_layernorm: lw.post_attention_layernorm,
                            in0_p: dn.in_proj_qkv.packed,
                            in1_p: dn.in_proj_z.packed,
                            in2_p: dn.in_proj_a.packed,
                            in3_p: dn.in_proj_b.packed,
                            aux0: dn.conv1d_w, aux1: dn.a_log, aux2: dn.dt_bias, aux3: dn.norm_w,
                            state0: st.conv_state.gpuAddress(),
                            state1: st.rec_state.gpuAddress(),
                            state0_alt: st.conv_state_alt.gpuAddress(),
                            state1_alt: st.rec_state_alt.gpuAddress(),
                            replay_qkv: st.replay_qkv.gpuAddress(),
                            replay_ab: st.replay_ab.gpuAddress(),
                            out_p: dn.out_proj.packed,
                            router_p: mlp.router_p,
                            sw_gate_up_p: mlp.switch_gate_up.packed,
                            sw_down_p: mlp.switch_down.packed,
                            sh_gate_up_p: mlp.shared_gate_up.packed,
                            sh_down_p: mlp.shared_down.packed,
                        }
                    }
                    AttnWeights::Full(fa) => {
                        let kv = &kv_caches[fi];
                        fi += 1;
                        SpecLayerDesc {
                            is_linear: 0,
                            _pad: 0,
                            input_layernorm: lw.input_layernorm,
                            post_attention_layernorm: lw.post_attention_layernorm,
                            in0_p: fa.q_proj.packed,
                            in1_p: fa.k_proj.packed,
                            in2_p: fa.v_proj.packed,
                            in3_p: 0,
                            aux0: fa.q_norm, aux1: fa.k_norm, aux2: 0, aux3: 0,
                            state0: kv.k_cache.gpuAddress(),
                            state1: kv.v_cache.gpuAddress(),
                            state0_alt: 0, state1_alt: 0,
                            replay_qkv: 0, replay_ab: 0,
                            out_p: fa.o_proj.packed,
                            router_p: mlp.router_p,
                            sw_gate_up_p: mlp.switch_gate_up.packed,
                            sw_down_p: mlp.switch_down.packed,
                            sh_gate_up_p: mlp.shared_gate_up.packed,
                            sh_down_p: mlp.shared_down.packed,
                        }
                    }
                };
            }
            buf_slice_mut::<SpecScratchDesc>(&spec_scratch.scratch_desc, 1)[0] = SpecScratchDesc {
                token_ids: spec_scratch.token_ids.gpuAddress(),
                hidden: spec_scratch.hidden.gpuAddress(),
                x_norm_half: spec_scratch.x_norm_half.gpuAddress(),
                x_gsum: spec_scratch.x_gsum.gpuAddress(),
                qkv: spec_scratch.qkv.gpuAddress(),
                z: spec_scratch.z.gpuAddress(),
                a_in: spec_scratch.a_in.gpuAddress(),
                b_in: spec_scratch.b_in.gpuAddress(),
                k_tmp: spec_scratch.k_tmp.gpuAddress(),
                v_tmp: spec_scratch.v_tmp.gpuAddress(),
                q_rope: spec_scratch.q_rope.gpuAddress(),
                attn_half: spec_scratch.attn_half.gpuAddress(),
                attn_gsum: spec_scratch.attn_gsum.gpuAddress(),
                router_logits: spec_scratch.router_logits.gpuAddress(),
                shared_logit: spec_scratch.shared_logit.gpuAddress(),
                top_weights: spec_scratch.top_weights.gpuAddress(),
                exp_meta: spec_scratch.exp_meta.gpuAddress(),
                inter_half: spec_scratch.inter_half.gpuAddress(),
                down_tmp: spec_scratch.down_tmp.gpuAddress(),
                final_scaled: spec_scratch.final_scaled.gpuAddress(),
                final_gsum: spec_scratch.final_gsum.gpuAddress(),
                embed_p: weights.embed_tokens.packed,
                final_norm_w: weights.final_norm,
            };
        }

        ctx.commit_residency();

        Ok(Self {
            ctx,
            cfg,
            weights,
            max_seq,
            pos: 0,
            p_embed,
            p_rmsnorm,
            p_lin_in,
            p_fa_qkv,
            p_q4_pre,
            p_dn_norm_pre,
            p_out_pre,
            p_deltanet,
            p_attn_prep,
            p_attn_dec,
            p_norm_router,
            p_route,
            p_moe_gu,
            p_moe_dn,
            p_argmax_part,
            p_argmax_final,
            p_persistent,
            pf_pipe,
            pf_scratch,
            spec_pipe,
            spec_scratch,
            static_args,
            scratch,
            dn_states,
            kv_caches,
            extra_slots: (0..QWEN36_MAX_BATCH_SLOTS - 1).map(|_| None).collect(),
            pending_dn_commit: false,
            moe_budget: 0,
            mtp: None,
        })
    }

    pub fn load_mtp(&mut self, mtp_dir: &Path) -> Result<(), String> {
        if self.cfg.num_experts != 256 || self.cfg.top_k != 8 || self.cfg.vocab_size != 248_320 {
            return Err(format!(
                "MTP draft head is currently Qwen3.6-35B-A3B specific (expected E=256/top-8/V=248320, model has E={}/top-{}/V={})",
                self.cfg.num_experts, self.cfg.top_k, self.cfg.vocab_size
            ));
        }
        let state = MtpState::load(
            &mut self.ctx,
            mtp_dir,
            self.weights.embed_tokens.packed,
            self.max_seq,
            self.cfg.non_expert_bits,
        )?;
        self.mtp = Some(state);
        Ok(())
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.weights.total_weight_bytes
            + self.mtp.as_ref().map(|m| m.weights.total_weight_bytes).unwrap_or(0)
    }

    pub fn reset_state(&mut self) {
        self.pending_dn_commit = false;
        self.refresh_dn_descriptors();
        self.pos = 0;
        for s in &self.dn_states {
            unsafe {
                std::ptr::write_bytes(s.conv_state.contents().as_ptr() as *mut u8, 0, 8192 * 4 * 4);
                std::ptr::write_bytes(s.rec_state.contents().as_ptr() as *mut u8, 0, 32 * 128 * 128 * 4);
            }
        }
        if let Some(m) = &mut self.mtp {
            m.reset();
        }
    }

    pub fn snapshot_state(&mut self, tokens: Vec<u32>) -> Result<StateSnapshot, String> {
        self.flush_pending_dn_commit()?;
        self.flush_mtp_pending()?;
        let kv_len = self.pos as usize;
        let conv_bytes = 8192 * 4 * 4;
        let rec_bytes = 32 * 128 * 128 * 4;
        let mut dn_conv = Vec::with_capacity(self.cfg.num_linear_layers);
        let mut dn_rec = Vec::with_capacity(self.cfg.num_linear_layers);
        for s in &self.dn_states {
            let mut cv = vec![0u8; conv_bytes];
            let mut rv = vec![0u8; rec_bytes];
            unsafe {
                std::ptr::copy_nonoverlapping(s.conv_state.contents().as_ptr() as *const u8, cv.as_mut_ptr(), conv_bytes);
                std::ptr::copy_nonoverlapping(s.rec_state.contents().as_ptr() as *const u8, rv.as_mut_ptr(), rec_bytes);
            }
            dn_conv.push(cv);
            dn_rec.push(rv);
        }

        // Pack only [0..kv_len] for each of the 2 KV heads (FP16 or Int8 + scales)
        let mut kv_k = Vec::with_capacity(self.cfg.num_full_layers);
        let mut kv_v = Vec::with_capacity(self.cfg.num_full_layers);
        if self.cfg.kv_q4 {
            let head_stride = self.max_seq * 128;
            let head_copy = kv_len * 128;
            let sc_base = 2 * self.max_seq * 128;
            let sc_stride = self.max_seq * 32;
            let sc_copy = kv_len * 32;
            let snap_bytes = 2 * (head_copy + sc_copy);
            for kv in &self.kv_caches {
                let mut kb = vec![0u8; snap_bytes];
                let mut vb = vec![0u8; snap_bytes];
                if kv_len > 0 {
                    unsafe {
                        let ksrc = kv.k_cache.contents().as_ptr() as *const u8;
                        let vsrc = kv.v_cache.contents().as_ptr() as *const u8;
                        for h in 0..2 {
                            std::ptr::copy_nonoverlapping(ksrc.add(h * head_stride), kb.as_mut_ptr().add(h * head_copy), head_copy);
                            std::ptr::copy_nonoverlapping(vsrc.add(h * head_stride), vb.as_mut_ptr().add(h * head_copy), head_copy);
                            std::ptr::copy_nonoverlapping(ksrc.add(sc_base + h * sc_stride), kb.as_mut_ptr().add(2 * head_copy + h * sc_copy), sc_copy);
                            std::ptr::copy_nonoverlapping(vsrc.add(sc_base + h * sc_stride), vb.as_mut_ptr().add(2 * head_copy + h * sc_copy), sc_copy);
                        }
                    }
                }
                kv_k.push(kb);
                kv_v.push(vb);
            }
        } else if self.cfg.kv_int8 {
            let head_stride = self.max_seq * 256;
            let head_copy = kv_len * 256;
            let sc_base = 2 * self.max_seq * 256;
            let sc_stride = self.max_seq * 4;
            let sc_copy = kv_len * 4;
            let snap_bytes = 2 * (head_copy + sc_copy);
            for kv in &self.kv_caches {
                let mut kb = vec![0u8; snap_bytes];
                let mut vb = vec![0u8; snap_bytes];
                if kv_len > 0 {
                    unsafe {
                        let ksrc = kv.k_cache.contents().as_ptr() as *const u8;
                        let vsrc = kv.v_cache.contents().as_ptr() as *const u8;
                        for h in 0..2 {
                            std::ptr::copy_nonoverlapping(ksrc.add(h * head_stride), kb.as_mut_ptr().add(h * head_copy), head_copy);
                            std::ptr::copy_nonoverlapping(vsrc.add(h * head_stride), vb.as_mut_ptr().add(h * head_copy), head_copy);
                            std::ptr::copy_nonoverlapping(ksrc.add(sc_base + h * sc_stride), kb.as_mut_ptr().add(2 * head_copy + h * sc_copy), sc_copy);
                            std::ptr::copy_nonoverlapping(vsrc.add(sc_base + h * sc_stride), vb.as_mut_ptr().add(2 * head_copy + h * sc_copy), sc_copy);
                        }
                    }
                }
                kv_k.push(kb);
                kv_v.push(vb);
            }
        } else {
            let head_stride = self.max_seq * 256 * 2;
            let head_copy = kv_len * 256 * 2;
            for kv in &self.kv_caches {
                let mut kb = vec![0u8; 2 * head_copy];
                let mut vb = vec![0u8; 2 * head_copy];
                unsafe {
                    let ksrc = kv.k_cache.contents().as_ptr() as *const u8;
                    let vsrc = kv.v_cache.contents().as_ptr() as *const u8;
                    for h in 0..2 {
                        std::ptr::copy_nonoverlapping(ksrc.add(h * head_stride), kb.as_mut_ptr().add(h * head_copy), head_copy);
                        std::ptr::copy_nonoverlapping(vsrc.add(h * head_stride), vb.as_mut_ptr().add(h * head_copy), head_copy);
                    }
                }
                kv_k.push(kb);
                kv_v.push(vb);
            }
        }

        let mtp = self.mtp.as_ref().map(|m| m.snapshot());
        Ok(StateSnapshot {
            tokens,
            dn_conv,
            dn_rec,
            kv_len,
            kv_k,
            kv_v,
            q4_cow_k_pages: Vec::new(),
            q4_cow_v_pages: Vec::new(),
            q4_cow_idx_pages: Vec::new(),
            rope_pos_delta: 0,
            vision_hash: 0,
            mtp,
            dflash2: None,
            exact_logits: None,
        })
    }

    pub fn restore_state(&mut self, snap: &StateSnapshot) {
        self.pending_dn_commit = false;
        self.refresh_dn_descriptors();
        self.pos = snap.kv_len as u32;
        for (s, (cv, rv)) in self.dn_states.iter().zip(snap.dn_conv.iter().zip(snap.dn_rec.iter())) {
            unsafe {
                std::ptr::copy_nonoverlapping(cv.as_ptr(), s.conv_state.contents().as_ptr() as *mut u8, cv.len());
                std::ptr::copy_nonoverlapping(rv.as_ptr(), s.rec_state.contents().as_ptr() as *mut u8, rv.len());
            }
        }
        if self.cfg.kv_q4 {
            let head_stride = self.max_seq * 128;
            let head_copy = snap.kv_len * 128;
            let sc_base = 2 * self.max_seq * 128;
            let sc_stride = self.max_seq * 32;
            let sc_copy = snap.kv_len * 32;
            if snap.kv_len > 0 {
                for (kv, (kb, vb)) in self.kv_caches.iter().zip(snap.kv_k.iter().zip(snap.kv_v.iter())) {
                    unsafe {
                        let kdst = kv.k_cache.contents().as_ptr() as *mut u8;
                        let vdst = kv.v_cache.contents().as_ptr() as *mut u8;
                        for h in 0..2 {
                            std::ptr::copy_nonoverlapping(kb.as_ptr().add(h * head_copy), kdst.add(h * head_stride), head_copy);
                            std::ptr::copy_nonoverlapping(vb.as_ptr().add(h * head_copy), vdst.add(h * head_stride), head_copy);
                            std::ptr::copy_nonoverlapping(kb.as_ptr().add(2 * head_copy + h * sc_copy), kdst.add(sc_base + h * sc_stride), sc_copy);
                            std::ptr::copy_nonoverlapping(vb.as_ptr().add(2 * head_copy + h * sc_copy), vdst.add(sc_base + h * sc_stride), sc_copy);
                        }
                    }
                }
            }
        } else if self.cfg.kv_int8 {
            let head_stride = self.max_seq * 256;
            let head_copy = snap.kv_len * 256;
            let sc_base = 2 * self.max_seq * 256;
            let sc_stride = self.max_seq * 4;
            let sc_copy = snap.kv_len * 4;
            if snap.kv_len > 0 {
                for (kv, (kb, vb)) in self.kv_caches.iter().zip(snap.kv_k.iter().zip(snap.kv_v.iter())) {
                    unsafe {
                        let kdst = kv.k_cache.contents().as_ptr() as *mut u8;
                        let vdst = kv.v_cache.contents().as_ptr() as *mut u8;
                        for h in 0..2 {
                            std::ptr::copy_nonoverlapping(kb.as_ptr().add(h * head_copy), kdst.add(h * head_stride), head_copy);
                            std::ptr::copy_nonoverlapping(vb.as_ptr().add(h * head_copy), vdst.add(h * head_stride), head_copy);
                            std::ptr::copy_nonoverlapping(kb.as_ptr().add(2 * head_copy + h * sc_copy), kdst.add(sc_base + h * sc_stride), sc_copy);
                            std::ptr::copy_nonoverlapping(vb.as_ptr().add(2 * head_copy + h * sc_copy), vdst.add(sc_base + h * sc_stride), sc_copy);
                        }
                    }
                }
            }
        } else {
            let head_stride = self.max_seq * 256 * 2;
            let head_copy = snap.kv_len * 256 * 2;
            for (kv, (kb, vb)) in self.kv_caches.iter().zip(snap.kv_k.iter().zip(snap.kv_v.iter())) {
                unsafe {
                    let kdst = kv.k_cache.contents().as_ptr() as *mut u8;
                    let vdst = kv.v_cache.contents().as_ptr() as *mut u8;
                    for h in 0..2 {
                        std::ptr::copy_nonoverlapping(kb.as_ptr().add(h * head_copy), kdst.add(h * head_stride), head_copy);
                        std::ptr::copy_nonoverlapping(vb.as_ptr().add(h * head_copy), vdst.add(h * head_stride), head_copy);
                    }
                }
            }
        }
        if let Some(m) = &mut self.mtp {
            if let Some(ms) = &snap.mtp {
                m.restore(ms);
            } else {
                m.reset();
            }
        }
    }

    pub fn step_decode(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        let tgs = self.ctx.persistent_tgs;
        self.step_persistent_tgs(token_id, tgs)
    }

    /// Run a prompt through the model and return the final unnormalized residual stream `[hidden_size]`.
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
        Ok(buf_slice::<f32>(&self.scratch.hidden, self.cfg.hidden_size).to_vec())
    }

    /// Run `B=1` decode when MTP Step 0 ALREADY synced `(token_id, prev_last_h)` during a confidence-gated abort (`k* == 0`).
    pub fn step_decode_after_mtp_abort(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        let tgs = self.ctx.persistent_tgs;
        let res = self.step_persistent_tgs_inner(token_id, tgs, false)?;
        Ok(res)
    }

    fn encode_prefill_q4_mma(
        &self,
        enc: &ComputeEncoder,
        qw: &QWeight,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        out: &ProtocolObject<dyn MTLBuffer>,
        args: &ProtocolObject<dyn MTLBuffer>,
        b: usize,
    ) {
        enc.setComputePipelineState(&self.pf_pipe.q4_mma);
        self.ctx.bind_addr(qw.packed, 0);
        self.ctx.bind_buf(x_buf, 0, 1);
        self.ctx.bind_buf(out, 0, 2);
        self.ctx.bind_buf(args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        let tgs_m = (qw.m as usize + 31) / 32;
        let tgs_b = (b + 31) / 32;
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(tgs_m, tgs_b, 1), mtl_size(128, 1, 1));
    }

    fn prefill_chunk(&mut self, tokens: &[u32], compute_logits: bool) -> Result<(u32, f32), String> {
        self.flush_pending_dn_commit()?;
        let b = tokens.len();
        if b == 0 {
            return Err("prefill_chunk called with 0 tokens".into());
        }
        if b == 1 && compute_logits {
            return self.step_decode(tokens[0]);
        }
        if (self.pos as usize) + b > self.max_seq {
            return Err(format!("Prompt length {} exceeds max_seq={}", (self.pos as usize) + b, self.max_seq));
        }

        buf_slice_mut::<u32>(&self.pf_scratch.token_ids, b).copy_from_slice(tokens);
        let mk_args = |m: u32, k: u32, add_res: u32| BatchArgs {
            b: b as u32,
            start_pos: self.pos,
            max_seq: self.max_seq as u32,
            m,
            k,
            add_residual: add_res,
            eps: self.cfg.rms_norm_eps,
        };
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_base, 1)[0] = mk_args(HIDDEN_SIZE as u32, HIDDEN_SIZE as u32, 0);
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_m8192, 1)[0] = mk_args(8192, HIDDEN_SIZE as u32, 0);
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_m4096, 1)[0] = mk_args(4096, HIDDEN_SIZE as u32, 0);
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_m512, 1)[0] = mk_args(512, HIDDEN_SIZE as u32, 0);
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_m32, 1)[0] = mk_args(32, HIDDEN_SIZE as u32, 0);
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_out_add, 1)[0] = mk_args(HIDDEN_SIZE as u32, 4096, 1);

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;

        // 0. Batched Packed Embedding Lookup
        enc.setComputePipelineState(&self.pf_pipe.embed);
        self.ctx.bind_addr(self.weights.embed_tokens.packed, 0);
        self.ctx.bind_buf(&self.pf_scratch.token_ids, 0, 1);
        self.ctx.bind_buf(&self.pf_scratch.hidden, 0, 2);
        self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        let mut dn_idx = 0usize;
        let mut fa_idx = 0usize;
        for l in 0..self.cfg.num_layers {
            let lw = &self.weights.layers[l];

            // 1. Input RMSNorm -> x_norm [B, 2048]
            enc.setComputePipelineState(&self.pf_pipe.rmsnorm);
            self.ctx.bind_buf(&self.pf_scratch.hidden, 0, 0);
            self.ctx.bind_addr(lw.input_layernorm, 1);
            self.ctx.bind_buf(&self.pf_scratch.x_scaled, 0, 2);
            self.ctx.bind_buf(&self.pf_scratch.x_gsum, 0, 3);
            self.ctx.bind_buf(&self.pf_scratch.x_norm, 0, 4);
            self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            // 2. Attention (Linear DeltaNet OR Full GQA)
            match &lw.attn {
                AttnWeights::Linear(lin) => {
                    self.encode_prefill_q4_mma(&enc, &lin.in_proj_qkv, &self.pf_scratch.x_norm, &self.pf_scratch.qkv, &self.pf_scratch.args_m8192, b);
                    self.encode_prefill_q4_mma(&enc, &lin.in_proj_z, &self.pf_scratch.x_norm, &self.pf_scratch.z, &self.pf_scratch.args_m4096, b);
                    self.encode_prefill_q4_mma(&enc, &lin.in_proj_a, &self.pf_scratch.x_norm, &self.pf_scratch.a_in, &self.pf_scratch.args_m32, b);
                    self.encode_prefill_q4_mma(&enc, &lin.in_proj_b, &self.pf_scratch.x_norm, &self.pf_scratch.b_in, &self.pf_scratch.args_m32, b);
                    self.ctx.barrier_dispatch(&enc);

                    // Conv1d across B tokens
                    enc.setComputePipelineState(&self.pf_pipe.dn_conv);
                    self.ctx.bind_buf(&self.pf_scratch.qkv, 0, 0);
                    self.ctx.bind_buf(&self.dn_states[dn_idx].conv_state, 0, 1);
                    self.ctx.bind_addr(lin.conv1d_w, 2);
                    self.ctx.bind_buf(&self.pf_scratch.qkv_conv, 0, 3);
                    self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 4);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, 1, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(&enc);

                    // Register-resident DeltaNet recurrence across B tokens
                    enc.setComputePipelineState(&self.pf_pipe.dn_recur);
                    self.ctx.bind_buf(&self.pf_scratch.qkv_conv, 0, 0);
                    self.ctx.bind_buf(&self.pf_scratch.a_in, 0, 1);
                    self.ctx.bind_buf(&self.pf_scratch.b_in, 0, 2);
                    self.ctx.bind_addr(lin.a_log, 3);
                    self.ctx.bind_addr(lin.dt_bias, 4);
                    self.ctx.bind_buf(&self.dn_states[dn_idx].rec_state, 0, 5);
                    self.ctx.bind_buf(&self.pf_scratch.head_out, 0, 6);
                    self.ctx.bind_buf(&self.pf_scratch.head_sq4, 0, 7);
                    self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 8);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, 4, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(&enc);

                    // RMSNormGated -> unscaled attn_scaled [B, 4096]
                    enc.setComputePipelineState(&self.pf_pipe.dn_norm_pre);
                    self.ctx.bind_buf(&self.pf_scratch.head_out, 0, 0);
                    self.ctx.bind_buf(&self.pf_scratch.head_sq4, 0, 1);
                    self.ctx.bind_buf(&self.pf_scratch.z, 0, 2);
                    self.ctx.bind_addr(lin.norm_w, 3);
                    self.ctx.bind_buf(&self.pf_scratch.attn_scaled, 0, 4);
                    self.ctx.bind_buf(&self.pf_scratch.attn_gsum, 0, 5);
                    self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 6);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, b, 1), mtl_size(128, 1, 1));
                    self.ctx.barrier_dispatch(&enc);

                    // Hardware-MMA Out projection + residual add
                    self.encode_prefill_q4_mma(&enc, &lin.out_proj, &self.pf_scratch.attn_scaled, &self.pf_scratch.hidden, &self.pf_scratch.args_out_add, b);
                    self.ctx.barrier_dispatch(&enc);

                    dn_idx += 1;
                }
                AttnWeights::Full(fa) => {
                    self.encode_prefill_q4_mma(&enc, &fa.q_proj, &self.pf_scratch.x_norm, &self.pf_scratch.qkv, &self.pf_scratch.args_m8192, b);
                    self.encode_prefill_q4_mma(&enc, &fa.k_proj, &self.pf_scratch.x_norm, &self.pf_scratch.k_tmp, &self.pf_scratch.args_m512, b);
                    self.encode_prefill_q4_mma(&enc, &fa.v_proj, &self.pf_scratch.x_norm, &self.pf_scratch.v_tmp, &self.pf_scratch.args_m512, b);
                    self.ctx.barrier_dispatch(&enc);

                    enc.setComputePipelineState(&self.pf_pipe.attn_prep);
                    self.ctx.bind_buf(&self.pf_scratch.qkv, 0, 0);
                    self.ctx.bind_buf(&self.pf_scratch.k_tmp, 0, 1);
                    self.ctx.bind_buf(&self.pf_scratch.v_tmp, 0, 2);
                    self.ctx.bind_addr(fa.q_norm, 3);
                    self.ctx.bind_addr(fa.k_norm, 4);
                    self.ctx.bind_buf(&self.pf_scratch.q_rope, 0, 5);
                    self.ctx.bind_buf(&self.kv_caches[fa_idx].k_cache, 0, 6);
                    self.ctx.bind_buf(&self.kv_caches[fa_idx].v_cache, 0, 7);
                    self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 8);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(18, b, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(&enc);

                    enc.setComputePipelineState(&self.pf_pipe.attn_dec);
                    self.ctx.bind_buf(&self.pf_scratch.q_rope, 0, 0);
                    self.ctx.bind_buf(&self.pf_scratch.qkv, 0, 1);
                    self.ctx.bind_buf(&self.kv_caches[fa_idx].k_cache, 0, 2);
                    self.ctx.bind_buf(&self.kv_caches[fa_idx].v_cache, 0, 3);
                    self.ctx.bind_buf(&self.pf_scratch.attn_scaled, 0, 4);
                    self.ctx.bind_buf(&self.pf_scratch.attn_gsum, 0, 5);
                    self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 6);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(16, b, 1), mtl_size(256, 1, 1));
                    self.ctx.barrier_dispatch(&enc);

                    self.encode_prefill_q4_mma(&enc, &fa.o_proj, &self.pf_scratch.attn_scaled, &self.pf_scratch.hidden, &self.pf_scratch.args_out_add, b);
                    self.ctx.barrier_dispatch(&enc);

                    fa_idx += 1;
                }
            }

            // 3. Post-Attention RMSNorm -> x_norm [B, 2048] + x_gsum [B, 32]
            enc.setComputePipelineState(&self.pf_pipe.rmsnorm);
            self.ctx.bind_buf(&self.pf_scratch.hidden, 0, 0);
            self.ctx.bind_addr(lw.post_attention_layernorm, 1);
            self.ctx.bind_buf(&self.pf_scratch.x_scaled, 0, 2);
            self.ctx.bind_buf(&self.pf_scratch.x_gsum, 0, 3);
            self.ctx.bind_buf(&self.pf_scratch.x_norm, 0, 4);
            self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            // 4. Packed Q8 Router + Top-8 + Expert Bucketing + Hardware-MMA MoE!
            let mlp = &lw.mlp;
            enc.setComputePipelineState(&self.pf_pipe.q8_router);
            self.ctx.bind_addr(mlp.router_p, 0);
            self.ctx.bind_buf(&self.pf_scratch.x_norm, 0, 1);
            self.ctx.bind_buf(&self.pf_scratch.x_gsum, 0, 2);
            self.ctx.bind_buf(&self.pf_scratch.router_logits, 0, 3);
            self.ctx.bind_buf(&self.pf_scratch.shared_logit, 0, 4);
            self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((self.cfg.num_experts + 1 + 3) / 4, b, 1), mtl_size(128, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.pf_pipe.route_top8);
            self.ctx.bind_buf(&self.pf_scratch.router_logits, 0, 0);
            self.ctx.bind_buf(&self.pf_scratch.shared_logit, 0, 1);
            self.ctx.bind_buf(&self.pf_scratch.top_ids, 0, 2);
            self.ctx.bind_buf(&self.pf_scratch.top_weights, 0, 3);
            self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.pf_pipe.bucket_build);
            self.ctx.bind_buf(&self.pf_scratch.top_ids, 0, 0);
            self.ctx.bind_buf(&self.pf_scratch.exp_counts, 0, 1);
            self.ctx.bind_buf(&self.pf_scratch.exp_offsets, 0, 2);
            self.ctx.bind_buf(&self.pf_scratch.bucket_tok, 0, 3);
            self.ctx.bind_buf(&self.pf_scratch.bucket_slot, 0, 4);
            self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.pf_pipe.moe_gu);
            self.ctx.bind_addr(mlp.switch_gate_up.packed, 0);
            self.ctx.bind_addr(mlp.shared_gate_up.packed, 1);
            self.ctx.bind_buf(&self.pf_scratch.x_norm, 0, 2);
            self.ctx.bind_buf(&self.pf_scratch.exp_counts, 0, 3);
            self.ctx.bind_buf(&self.pf_scratch.exp_offsets, 0, 4);
            self.ctx.bind_buf(&self.pf_scratch.bucket_tok, 0, 5);
            self.ctx.bind_buf(&self.pf_scratch.bucket_slot, 0, 6);
            self.ctx.bind_buf(&self.pf_scratch.inter, 0, 7);
            self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 8);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            let tgs_b = (b + 31) / 32;
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(MOE_INTER / 32, self.cfg.num_experts + 1, tgs_b), mtl_size(128, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.pf_pipe.moe_dn);
            self.ctx.bind_addr(mlp.switch_down.packed, 0);
            self.ctx.bind_addr(mlp.shared_down.packed, 1);
            self.ctx.bind_buf(&self.pf_scratch.inter, 0, 2);
            self.ctx.bind_buf(&self.pf_scratch.exp_counts, 0, 3);
            self.ctx.bind_buf(&self.pf_scratch.exp_offsets, 0, 4);
            self.ctx.bind_buf(&self.pf_scratch.bucket_tok, 0, 5);
            self.ctx.bind_buf(&self.pf_scratch.bucket_slot, 0, 6);
            self.ctx.bind_buf(&self.pf_scratch.down_tmp, 0, 7);
            self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 8);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(HIDDEN_SIZE / 32, self.cfg.num_experts + 1, tgs_b), mtl_size(128, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&self.pf_pipe.moe_reduce);
            self.ctx.bind_buf(&self.pf_scratch.down_tmp, 0, 0);
            self.ctx.bind_buf(&self.pf_scratch.top_weights, 0, 1);
            self.ctx.bind_buf(&self.pf_scratch.hidden, 0, 2);
            self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(HIDDEN_SIZE / 256, b, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);
        }

        if compute_logits {
            // Final RMSNorm on last token (b - 1) -> lm_head -> argmax
            let last_off = ((b - 1) * HIDDEN_SIZE * 4) as u64;
            enc.setComputePipelineState(&self.p_rmsnorm);
            self.ctx.bind_buf(&self.pf_scratch.hidden, last_off, 0);
            self.ctx.bind_addr(self.weights.final_norm, 1);
            self.ctx.bind_buf(&self.scratch.x_norm, 0, 2);
            self.ctx.bind_buf(&self.scratch.x_scaled, 0, 3);
            self.ctx.bind_buf(&self.scratch.x_gsum, 0, 4);
            self.ctx.bind_buf(&self.static_args.rms_2048, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);

            self.encode_lm_head_argmax(&enc);
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        self.pos += b as u32;

        if self.mtp.is_some() {
            self.mtp_record_prefill_chunk(tokens)?;
        }

        if compute_logits {
            let tok = buf_slice::<u32>(&self.scratch.argmax_id, 1)[0];
            let val = buf_slice::<f32>(&self.scratch.argmax_val, 1)[0];
            Ok((tok, val))
        } else {
            Ok((0, 0.0))
        }
    }

    /// Prefills an arbitrary prompt in chunks of MAX_PREFILL_CHUNK (64), computing logits on the final token if requested.
    pub fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<(u32, f32), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens called with empty slice".into());
        }
        let mut last_res = (0u32, 0.0f32);
        let chunks: Vec<&[u32]> = tokens.chunks(MAX_PREFILL_CHUNK).collect();
        for (i, ch) in chunks.iter().enumerate() {
            let is_last = i + 1 == chunks.len();
            last_res = self.prefill_chunk(ch, compute_logits && is_last)?;
        }
        Ok(last_res)
    }

    fn encode_q4_pre(
        &self,
        enc: &ComputeEncoder,
        qw: &QWeight,
        out: &ProtocolObject<dyn MTLBuffer>,
        args: &ProtocolObject<dyn MTLBuffer>,
    ) {
        enc.setComputePipelineState(&self.p_q4_pre);
        self.ctx.bind_addr(qw.packed, 0);
        self.ctx.bind_buf(&self.scratch.x_scaled, 0, 1);
        self.ctx.bind_buf(&self.scratch.x_gsum, 0, 2);
        self.ctx.bind_buf(out, 0, 3);
        self.ctx.bind_buf(args, 0, 4);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        let tgs = (qw.m as usize + 15) / 16;
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(tgs, 1, 1), mtl_size(128, 1, 1));
    }

    fn encode_lm_head_argmax(&self, enc: &ComputeEncoder) {
        self.encode_q4_pre(enc, &self.weights.lm_head, &self.scratch.logits, &self.static_args.mv_vocab_2048);
        self.ctx.barrier_dispatch(enc);
        self.encode_argmax(enc);
    }

    fn encode_rmsnorm(
        &self,
        enc: &ComputeEncoder,
        norm_w_addr: u64,
    ) {
        enc.setComputePipelineState(&self.p_rmsnorm);
        self.ctx.bind_buf(&self.scratch.hidden, 0, 0);
        self.ctx.bind_addr(norm_w_addr, 1);
        self.ctx.bind_buf(&self.scratch.x_norm, 0, 2);
        self.ctx.bind_buf(&self.scratch.x_scaled, 0, 3);
        self.ctx.bind_buf(&self.scratch.x_gsum, 0, 4);
        self.ctx.bind_buf(&self.static_args.rms_2048, 0, 5);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
    }

    fn encode_argmax(&self, enc: &ComputeEncoder) {
        enc.setComputePipelineState(&self.p_argmax_part);
        self.ctx.bind_buf(&self.scratch.logits, 0, 0);
        self.ctx.bind_buf(&self.scratch.argmax_part_val, 0, 1);
        self.ctx.bind_buf(&self.scratch.argmax_part_idx, 0, 2);
        self.ctx.bind_buf(&self.static_args.argmax_vocab, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        enc.setComputePipelineState(&self.p_argmax_final);
        self.ctx.bind_buf(&self.scratch.argmax_part_val, 0, 0);
        self.ctx.bind_buf(&self.scratch.argmax_part_idx, 0, 1);
        self.ctx.bind_buf(&self.scratch.argmax_id, 0, 2);
        self.ctx.bind_buf(&self.scratch.argmax_val, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(64, 1, 1));
    }

    fn encode_layer_attn(
        &self,
        enc: &ComputeEncoder,
        layer_idx: usize,
        dn_idx: usize,
        fa_idx: usize,
        write_attn_dbg_separately: bool,
    ) {
        let lw = &self.weights.layers[layer_idx];
        self.encode_rmsnorm(enc, lw.input_layernorm);
        self.ctx.barrier_dispatch(enc);

        match &lw.attn {
            AttnWeights::Linear(dn) => {
                enc.setComputePipelineState(&self.p_lin_in);
                self.ctx.bind_addr(dn.in_proj_qkv.packed, 0);
                self.ctx.bind_addr(dn.in_proj_z.packed, 1);
                self.ctx.bind_addr(dn.in_proj_a.packed, 2);
                self.ctx.bind_addr(dn.in_proj_b.packed, 3);
                self.ctx.bind_buf(&self.scratch.x_scaled, 0, 4);
                self.ctx.bind_buf(&self.scratch.x_gsum, 0, 5);
                self.ctx.bind_buf(&self.scratch.qkv, 0, 6);
                self.ctx.bind_buf(&self.scratch.z, 0, 7);
                self.ctx.bind_buf(&self.scratch.a_in, 0, 8);
                self.ctx.bind_buf(&self.scratch.b_in, 0, 9);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(772, 1, 1), mtl_size(128, 1, 1));
                self.ctx.barrier_dispatch(enc);

                let st = &self.dn_states[dn_idx];
                enc.setComputePipelineState(&self.p_deltanet);
                self.ctx.bind_buf(&self.scratch.qkv, 0, 0);
                self.ctx.bind_buf(&self.scratch.a_in, 0, 1);
                self.ctx.bind_buf(&self.scratch.b_in, 0, 2);
                self.ctx.bind_addr(dn.conv1d_w, 3);
                self.ctx.bind_buf(&st.conv_state, 0, 4);
                self.ctx.bind_addr(dn.a_log, 5);
                self.ctx.bind_addr(dn.dt_bias, 6);
                self.ctx.bind_buf(&st.rec_state, 0, 7);
                self.ctx.bind_buf(&self.scratch.attn_out, 0, 8);
                self.ctx.bind_buf(&self.scratch.head_sq4, 0, 9);
                self.ctx.bind_buf(&self.scratch.dn_args, 0, 10);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, 4, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);

                enc.setComputePipelineState(&self.p_dn_norm_pre);
                self.ctx.bind_buf(&self.scratch.attn_out, 0, 0);
                self.ctx.bind_buf(&self.scratch.head_sq4, 0, 1);
                self.ctx.bind_addr(dn.norm_w, 2);
                self.ctx.bind_buf(&self.scratch.z, 0, 3);
                self.ctx.bind_buf(&self.scratch.attn_scaled, 0, 4);
                self.ctx.bind_buf(&self.scratch.attn_gsum, 0, 5);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, 1, 1), mtl_size(64, 1, 1));
                self.ctx.barrier_dispatch(enc);

                enc.setComputePipelineState(&self.p_out_pre);
                self.ctx.bind_addr(dn.out_proj.packed, 0);
                self.ctx.bind_buf(&self.scratch.attn_scaled, 0, 1);
                self.ctx.bind_buf(&self.scratch.attn_gsum, 0, 2);
                if write_attn_dbg_separately {
                    self.ctx.bind_buf(&self.scratch.attn_proj_dbg, 0, 3);
                    self.ctx.bind_buf(&self.static_args.mv_2048_4096_raw, 0, 4);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(128, 1, 1));
                }
                self.ctx.bind_buf(&self.scratch.hidden, 0, 3);
                self.ctx.bind_buf(&self.static_args.mv_2048_4096_add, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(128, 1, 1));
                self.ctx.barrier_dispatch(enc);
            }
            AttnWeights::Full(fa) => {
                enc.setComputePipelineState(&self.p_fa_qkv);
                self.ctx.bind_addr(fa.q_proj.packed, 0);
                self.ctx.bind_addr(fa.k_proj.packed, 1);
                self.ctx.bind_addr(fa.v_proj.packed, 2);
                self.ctx.bind_buf(&self.scratch.x_scaled, 0, 3);
                self.ctx.bind_buf(&self.scratch.x_gsum, 0, 4);
                self.ctx.bind_buf(&self.scratch.qkv, 0, 5);
                self.ctx.bind_buf(&self.scratch.k_tmp, 0, 6);
                self.ctx.bind_buf(&self.scratch.v_tmp, 0, 7);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(576, 1, 1), mtl_size(128, 1, 1));
                self.ctx.barrier_dispatch(enc);

                let kv = &self.kv_caches[fa_idx];
                enc.setComputePipelineState(&self.p_attn_prep);
                self.ctx.bind_buf(&self.scratch.qkv, 0, 0);
                self.ctx.bind_buf(&self.scratch.k_tmp, 0, 1);
                self.ctx.bind_buf(&self.scratch.v_tmp, 0, 2);
                self.ctx.bind_addr(fa.q_norm, 3);
                self.ctx.bind_addr(fa.k_norm, 4);
                self.ctx.bind_buf(&self.scratch.q_rope, 0, 5);
                self.ctx.bind_buf(&kv.k_cache, 0, 6);
                self.ctx.bind_buf(&kv.v_cache, 0, 7);
                self.ctx.bind_buf(&self.scratch.attn_args, 0, 8);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(18, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);

                enc.setComputePipelineState(&self.p_attn_dec);
                self.ctx.bind_buf(&self.scratch.q_rope, 0, 0);
                self.ctx.bind_buf(&self.scratch.qkv, 0, 1);
                self.ctx.bind_buf(&kv.k_cache, 0, 2);
                self.ctx.bind_buf(&kv.v_cache, 0, 3);
                self.ctx.bind_buf(&self.scratch.attn_scaled, 0, 4);
                self.ctx.bind_buf(&self.scratch.attn_gsum, 0, 5);
                self.ctx.bind_buf(&self.scratch.attn_args, 0, 6);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(16, 1, 1), mtl_size(256, 1, 1));
                self.ctx.barrier_dispatch(enc);

                enc.setComputePipelineState(&self.p_out_pre);
                self.ctx.bind_addr(fa.o_proj.packed, 0);
                self.ctx.bind_buf(&self.scratch.attn_scaled, 0, 1);
                self.ctx.bind_buf(&self.scratch.attn_gsum, 0, 2);
                if write_attn_dbg_separately {
                    self.ctx.bind_buf(&self.scratch.attn_proj_dbg, 0, 3);
                    self.ctx.bind_buf(&self.static_args.mv_2048_4096_raw, 0, 4);
                    enc.setArgumentTable(Some(&self.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(128, 1, 1));
                }
                self.ctx.bind_buf(&self.scratch.hidden, 0, 3);
                self.ctx.bind_buf(&self.static_args.mv_2048_4096_add, 0, 4);
                enc.setArgumentTable(Some(&self.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(128, 1, 1));
                self.ctx.barrier_dispatch(enc);
            }
        }
    }

    fn encode_layer_mlp(
        &self,
        enc: &ComputeEncoder,
        layer_idx: usize,
    ) {
        let lw = &self.weights.layers[layer_idx];
        let mlp = &lw.mlp;

        enc.setComputePipelineState(&self.p_norm_router);
        self.ctx.bind_buf(&self.scratch.hidden, 0, 0);
        self.ctx.bind_addr(lw.post_attention_layernorm, 1);
        self.ctx.bind_addr(mlp.router_p, 2);
        self.ctx.bind_buf(&self.scratch.x_scaled, 0, 3);
        self.ctx.bind_buf(&self.scratch.x_gsum, 0, 4);
        self.ctx.bind_buf(&self.scratch.router_logits, 0, 5);
        self.ctx.bind_buf(&self.scratch.shared_logit, 0, 6);
        self.ctx.bind_buf(&self.static_args.rms_2048, 0, 7);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(self.cfg.num_experts / 4, 1, 1), mtl_size(128, 1, 1));
        self.ctx.barrier_dispatch(enc);

        enc.setComputePipelineState(&self.p_route);
        self.ctx.bind_buf(&self.scratch.router_logits, 0, 0);
        self.ctx.bind_buf(&self.scratch.shared_logit, 0, 1);
        self.ctx.bind_buf(&self.scratch.top_ids, 0, 2);
        self.ctx.bind_buf(&self.scratch.top_weights, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);

        enc.setComputePipelineState(&self.p_moe_gu);
        self.ctx.bind_addr(mlp.switch_gate_up.packed, 0);
        self.ctx.bind_addr(mlp.shared_gate_up.packed, 1);
        self.ctx.bind_buf(&self.scratch.x_scaled, 0, 2);
        self.ctx.bind_buf(&self.scratch.x_gsum, 0, 3);
        self.ctx.bind_buf(&self.scratch.top_ids, 0, 4);
        self.ctx.bind_buf(&self.scratch.inter, 0, 5);
        self.ctx.bind_buf(&self.static_args.moe_2048_512, 0, 6);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(MOE_INTER / 4, self.cfg.num_slots, 1), mtl_size(128, 1, 1));
        self.ctx.barrier_dispatch(enc);

        enc.setComputePipelineState(&self.p_moe_dn);
        self.ctx.bind_addr(mlp.switch_down.packed, 0);
        self.ctx.bind_addr(mlp.shared_down.packed, 1);
        self.ctx.bind_buf(&self.scratch.inter, 0, 2);
        self.ctx.bind_buf(&self.scratch.top_ids, 0, 3);
        self.ctx.bind_buf(&self.scratch.top_weights, 0, 4);
        self.ctx.bind_buf(&self.scratch.hidden, 0, 5);
        self.ctx.bind_buf(&self.scratch.mlp_out_dbg, 0, 6);
        self.ctx.bind_buf(&self.static_args.moe_2048_512, 0, 7);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(HIDDEN_SIZE / 8, 1, 1), mtl_size(128, 1, 1));
        self.ctx.barrier_dispatch(enc);
    }

    /// 3-dispatch persistent Metal 4 forward pass with fused lm_head + argmax!
    pub fn step_persistent_tgs(&mut self, token_id: u32, num_tgs: usize) -> Result<(u32, f32), String> {
        self.step_persistent_tgs_inner(token_id, num_tgs, true)
    }

    fn step_persistent_tgs_inner(
        &mut self,
        token_id: u32,
        num_tgs: usize,
        push_prev_to_mtp: bool,
    ) -> Result<(u32, f32), String> {
        if (self.pos as usize) >= self.max_seq {
            return Err(format!("Sequence exceeded max_seq={}", self.max_seq));
        }
        buf_slice_mut::<GridBarrier>(&self.scratch.grid_bar, 1)[0] = GridBarrier { count: 0, epoch: 0 };
        buf_slice_mut::<PersistentRunArgs>(&self.scratch.persist_args, 1)[0] = PersistentRunArgs {
            token_id,
            pos: self.pos,
            max_seq: self.max_seq as u32,
            num_layers: self.cfg.num_layers as u32,
            eps: self.cfg.rms_norm_eps,
            stage_mask: 0x7F,
        };

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;

        let ran_commit = self.encode_pending_dn_commit(&enc);

        enc.setComputePipelineState(&self.p_persistent);
        self.ctx.bind_buf(&self.scratch.persist_layers, 0, 0);
        self.ctx.bind_buf(&self.scratch.persist_scratch, 0, 1);
        self.ctx.bind_buf(&self.scratch.grid_bar, 0, 2);
        self.ctx.bind_buf(&self.scratch.persist_args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        self.encode_lm_head_argmax(&enc);

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        if ran_commit {
            self.refresh_commit_descriptors();
        }
        self.pos += 1;

        if let Some(m) = &mut self.mtp {
            if push_prev_to_mtp && m.has_last_h {
                m.pending_sync.push((token_id, m.last_h_cpu.clone()));
            }
            m.set_last_h_from_buf(&self.scratch.hidden, 0);
        }

        let tok = buf_slice::<u32>(&self.scratch.argmax_id, 1)[0];
        let val = buf_slice::<f32>(&self.scratch.argmax_val, 1)[0];
        Ok((tok, val))
    }

    fn refresh_target_dn_descriptors(&mut self) {
        let n_layers = self.cfg.num_layers;
        let pl = buf_slice_mut::<PersistentLayerDesc>(&self.scratch.persist_layers, n_layers);
        let sl = buf_slice_mut::<SpecLayerDesc>(&self.spec_scratch.layers_desc, n_layers);
        let mut di = 0usize;
        for l in 0..n_layers {
            if pl[l].is_linear != 0 {
                let st = &self.dn_states[di];
                let c0 = st.conv_state.gpuAddress();
                let r0 = st.rec_state.gpuAddress();
                let c1 = st.conv_state_alt.gpuAddress();
                let r1 = st.rec_state_alt.gpuAddress();
                pl[l].state0 = c0;
                pl[l].state1 = r0;
                sl[l].state0 = c0;
                sl[l].state1 = r0;
                sl[l].state0_alt = c1;
                sl[l].state1_alt = r1;
                di += 1;
            }
        }
    }

    fn refresh_commit_descriptors(&mut self) {
        let cd = buf_slice_mut::<CommitLinearDesc>(&self.spec_scratch.commit_descs, self.cfg.num_linear_layers);
        for (di, st) in self.dn_states.iter().enumerate() {
            cd[di].conv_state_src = st.conv_state.gpuAddress();
            cd[di].conv_state_dst = st.conv_state_alt.gpuAddress();
            cd[di].rec_state = st.rec_state.gpuAddress();
        }
    }

    fn refresh_dn_descriptors(&mut self) {
        self.refresh_target_dn_descriptors();
        self.refresh_commit_descriptors();
    }

    fn encode_pending_dn_commit(&mut self, enc: &ComputeEncoder) -> bool {
        if !self.pending_dn_commit {
            return false;
        }
        enc.setComputePipelineState(&self.spec_pipe.dn_commit);
        self.ctx.bind_buf(&self.spec_scratch.commit_descs, 0, 0);
        self.ctx.bind_buf(&self.spec_scratch.commit_args, 0, 1);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, self.cfg.num_linear_layers, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(enc);
        self.pending_dn_commit = false;
        true
    }

    pub fn flush_pending_dn_commit(&mut self) -> Result<(), String> {
        if !self.pending_dn_commit {
            return Ok(());
        }
        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;
        let ran = self.encode_pending_dn_commit(&enc);
        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        if ran {
            self.refresh_commit_descriptors();
        }
        Ok(())
    }

    /// Verify `B` tokens (`1 <= B <= MAX_SPEC_B`) as a linear chain (`tree_mode=0`).
    pub fn verify_spec_batch(&mut self, tokens: &[u32]) -> Result<Vec<(u32, f32)>, String> {
        self.verify_spec_tree(tokens, 0)
    }

    /// Verify `B` tokens (`1 <= B <= MAX_SPEC_B`) in ONE persistent 40-layer all-TG-SRAM dispatch
    /// + 1 weight-stationary lm_head, supporting:
    /// - `tree_mode = 0`: linear chain `[0 -> 1 -> 2 -> 3]`
    /// - `tree_mode = 1`: root-split tree `[0 -> {1 -> 2, 3}]` (`B = 4`)
    /// - `tree_mode = 2`: depth-1-split tree `[0 -> 1 -> {2, 3}]` (`B = 4`)
    pub fn verify_spec_tree(&mut self, tokens: &[u32], tree_mode: u32) -> Result<Vec<(u32, f32)>, String> {
        let b = tokens.len();
        if b == 0 || b > MAX_SPEC_B {
            return Err(format!("verify_spec_tree requires 1 <= B <= {MAX_SPEC_B}, got {b}"));
        }
        if tree_mode != 0 && b != 4 {
            return Err(format!("verify_spec_tree mode {tree_mode} requires B=4, got {b}"));
        }
        if (self.pos as usize) + b > self.max_seq {
            return Err(format!("Speculative batch exceeds max_seq={}", self.max_seq));
        }

        buf_slice_mut::<u32>(&self.spec_scratch.token_ids, b).copy_from_slice(tokens);
        buf_slice_mut::<u32>(&self.spec_scratch.exp_meta, 256)[255] = 0;
        buf_slice_mut::<GridBarrier>(&self.scratch.grid_bar, 1)[0] = GridBarrier { count: 0, epoch: 0 };
        buf_slice_mut::<SpecRunArgs>(&self.spec_scratch.run_args, 1)[0] = SpecRunArgs {
            b: b as u32,
            start_pos: self.pos,
            max_seq: self.max_seq as u32,
            num_layers: self.cfg.num_layers as u32,
            eps: self.cfg.rms_norm_eps,
            stage_mask: 0xFF,
            tree_mode,
            moe_budget: self.moe_budget,
        };
        buf_slice_mut::<SpecLmHeadArgs>(&self.spec_scratch.lm_args, 1)[0] = SpecLmHeadArgs {
            vocab_size: self.cfg.vocab_size as u32,
            b: b as u32,
        };

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;

        let ran_commit = self.encode_pending_dn_commit(&enc);

        let use_budget = self.moe_budget != 0;
        if b > 4 {
            enc.setComputePipelineState(if use_budget { &self.spec_pipe.verify_b6_budget } else { &self.spec_pipe.verify_b6 });
        } else if tree_mode == 0 {
            enc.setComputePipelineState(if use_budget { &self.spec_pipe.verify_budget } else { &self.spec_pipe.verify });
        } else {
            enc.setComputePipelineState(if use_budget { &self.spec_pipe.verify_tree_budget } else { &self.spec_pipe.verify_tree });
        }
        self.ctx.bind_buf(&self.spec_scratch.layers_desc, 0, 0);
        self.ctx.bind_buf(&self.spec_scratch.scratch_desc, 0, 1);
        self.ctx.bind_buf(&self.scratch.grid_bar, 0, 2);
        self.ctx.bind_buf(&self.spec_scratch.run_args, 0, 3);
        if b <= 4 {
            self.ctx.bind_buf(&self.spec_scratch.multi_slot_meta, 0, 4);
        }
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(self.ctx.persistent_tgs, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        if b > 4 {
            enc.setComputePipelineState(&self.spec_pipe.lm_head_b6);
        } else {
            enc.setComputePipelineState(&self.spec_pipe.lm_head);
        }
        self.ctx.bind_addr(self.weights.lm_head.packed, 0);
        self.ctx.bind_buf(&self.spec_scratch.final_scaled, 0, 1);
        self.ctx.bind_buf(&self.spec_scratch.final_gsum, 0, 2);
        self.ctx.bind_buf(&self.spec_scratch.logits, 0, 3);
        self.ctx.bind_buf(&self.spec_scratch.lm_args, 0, 4);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((self.cfg.vocab_size + 7) / 8, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.spec_pipe.argmax_part);
        self.ctx.bind_buf(&self.spec_scratch.logits, 0, 0);
        self.ctx.bind_buf(&self.spec_scratch.argmax_part_val, 0, 1);
        self.ctx.bind_buf(&self.spec_scratch.argmax_part_idx, 0, 2);
        self.ctx.bind_buf(&self.spec_scratch.lm_args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, b, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.spec_pipe.argmax_final);
        self.ctx.bind_buf(&self.spec_scratch.argmax_part_val, 0, 0);
        self.ctx.bind_buf(&self.spec_scratch.argmax_part_idx, 0, 1);
        self.ctx.bind_buf(&self.spec_scratch.argmax_id, 0, 2);
        self.ctx.bind_buf(&self.spec_scratch.argmax_val, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, b, 1), mtl_size(64, 1, 1));

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        if ran_commit {
            self.refresh_commit_descriptors();
        }

        let ids = buf_slice::<u32>(&self.spec_scratch.argmax_id, b);
        let vals = buf_slice::<f32>(&self.spec_scratch.argmax_val, b);
        Ok((0..b).map(|i| (ids[i], vals[i])).collect())
    }

    pub fn spec_logits_slice(&self, b_idx: usize) -> &[f32] {
        let v = self.cfg.vocab_size;
        let all = buf_slice::<f32>(&self.spec_scratch.logits, MAX_SPEC_B * v);
        &all[b_idx * v..(b_idx + 1) * v]
    }

    pub fn ensure_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= QWEN36_MAX_BATCH_SLOTS {
            return Err(format!("Qwen3.6 batch slot {slot} exceeds max {QWEN36_MAX_BATCH_SLOTS}"));
        }
        if slot == 0 {
            return Ok(());
        }
        let idx = slot - 1;
        if self.extra_slots[idx].is_some() {
            return Ok(());
        }
        let mut dn_conv = Vec::with_capacity(self.cfg.num_linear_layers);
        let mut dn_rec = Vec::with_capacity(self.cfg.num_linear_layers);
        for _ in 0..self.cfg.num_linear_layers {
            dn_conv.push(self.ctx.alloc_shared_zeroed(8192 * 4 * 4)?);
            dn_rec.push(self.ctx.alloc_shared_zeroed(32 * 128 * 128 * 4)?);
        }
        let kv_bytes = if self.cfg.kv_q4 {
            2 * self.max_seq * (128 + 32)
        } else if self.cfg.kv_int8 {
            2 * self.max_seq * (256 + 4)
        } else {
            2 * self.max_seq * 256 * 2
        };
        let mut kv_caches = Vec::with_capacity(self.cfg.num_full_layers);
        for _ in 0..self.cfg.num_full_layers {
            kv_caches.push(FullAttnCache {
                k_cache: self.ctx.alloc_shared_zeroed(kv_bytes)?,
                v_cache: self.ctx.alloc_shared_zeroed(kv_bytes)?,
            });
        }
        self.ctx.commit_residency();
        self.extra_slots[idx] = Some(Qwen36ExtraSlot {
            dn_conv,
            dn_rec,
            kv_caches,
            pos: 0,
        });
        Ok(())
    }

    pub fn slot_pos(&self, slot: usize) -> u32 {
        if slot == 0 {
            self.pos
        } else {
            self.extra_slots[slot - 1].as_ref().map(|s| s.pos).unwrap_or(0)
        }
    }

    fn swap_extra_slot(&mut self, slot: usize) {
        debug_assert!(slot > 0 && slot < QWEN36_MAX_BATCH_SLOTS);
        let extra = self.extra_slots[slot - 1].as_mut().expect("Qwen3.6 extra slot must be allocated");
        for (dn, (c, r)) in self.dn_states.iter_mut().zip(extra.dn_conv.iter_mut().zip(extra.dn_rec.iter_mut())) {
            std::mem::swap(&mut dn.conv_state, c);
            std::mem::swap(&mut dn.rec_state, r);
        }
        std::mem::swap(&mut self.kv_caches, &mut extra.kv_caches);
        std::mem::swap(&mut self.pos, &mut extra.pos);
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.flush_pending_dn_commit()?;
        if slot == 0 {
            self.reset_state();
            return Ok(());
        }
        self.ensure_slot(slot)?;
        let saved_mtp = self.mtp.take();
        self.swap_extra_slot(slot);
        self.reset_state();
        self.swap_extra_slot(slot);
        self.refresh_dn_descriptors();
        self.mtp = saved_mtp;
        Ok(())
    }

    pub fn snapshot_slot(&mut self, slot: usize, tokens: Vec<u32>) -> Result<StateSnapshot, String> {
        self.flush_pending_dn_commit()?;
        if slot == 0 {
            return self.snapshot_state(tokens);
        }
        let saved_mtp = self.mtp.take();
        self.swap_extra_slot(slot);
        let snap = self.snapshot_state(tokens);
        self.swap_extra_slot(slot);
        self.mtp = saved_mtp;
        snap
    }

    pub fn restore_slot(&mut self, slot: usize, snap: &StateSnapshot) -> Result<(), String> {
        self.flush_pending_dn_commit()?;
        self.ensure_slot(slot)?;
        if slot == 0 {
            self.restore_state(snap);
            return Ok(());
        }
        let saved_mtp = self.mtp.take();
        self.swap_extra_slot(slot);
        self.restore_state(snap);
        self.swap_extra_slot(slot);
        self.refresh_dn_descriptors();
        self.mtp = saved_mtp;
        Ok(())
    }

    pub fn prefill_tokens_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<(u32, f32), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens_slot called with empty slice".into());
        }
        self.flush_pending_dn_commit()?;
        self.ensure_slot(slot)?;
        if slot == 0 {
            return self.prefill_tokens(tokens, compute_logits);
        }
        if tokens.len() == 1 && compute_logits {
            let res = self.step_decode_multi_slot(&[(slot, tokens[0])])?;
            let v = self.cfg.vocab_size;
            let src = buf_slice::<f32>(&self.spec_scratch.logits, v).to_vec();
            buf_slice_mut::<f32>(&self.scratch.logits, v).copy_from_slice(&src);
            return Ok(res[0]);
        }
        let chunks: Vec<&[u32]> = tokens.chunks(MAX_PREFILL_CHUNK).collect();
        let last_is_single_logits = compute_logits && chunks.last().is_some_and(|c| c.len() == 1);
        let body_chunks = if last_is_single_logits { &chunks[..chunks.len() - 1] } else { &chunks[..] };
        let mut last_res = (0u32, 0.0f32);
        if !body_chunks.is_empty() {
            let saved_mtp = self.mtp.take();
            self.swap_extra_slot(slot);
            let mut err = None;
            for (i, ch) in body_chunks.iter().enumerate() {
                let want_logits = compute_logits && !last_is_single_logits && (i + 1 == body_chunks.len());
                match self.prefill_chunk(ch, want_logits) {
                    Ok(r) => last_res = r,
                    Err(e) => { err = Some(e); break; }
                }
            }
            self.swap_extra_slot(slot);
            self.mtp = saved_mtp;
            if let Some(e) = err {
                return Err(e);
            }
        }
        if last_is_single_logits {
            let tok = chunks
                .last()
                .and_then(|c| c.first().copied())
                .ok_or_else(|| "empty prefill chunk for final logits".to_string())?;
            let res = self.step_decode_multi_slot(&[(slot, tok)])?;
            let v = self.cfg.vocab_size;
            let src = buf_slice::<f32>(&self.spec_scratch.logits, v).to_vec();
            buf_slice_mut::<f32>(&self.scratch.logits, v).copy_from_slice(&src);
            return Ok(res[0]);
        }
        Ok(last_res)
    }

    /// True 1-dispatch 40-layer persistent GPU-batched continuous decode across `1..=4`
    /// independent Qwen3.6 / Hybrid MoE sequences (reads shared projections, routers,
    /// deduplicated routed experts, shared expert, and 248K LM head ONCE per step!).
    pub fn step_decode_multi_slot(&mut self, active: &[(usize, u32)]) -> Result<Vec<(u32, f32)>, String> {
        let b = active.len();
        if b == 0 || b > QWEN36_MAX_BATCH_SLOTS {
            return Err(format!("Qwen3.6 step_decode_multi_slot B={b} must be in 1..={QWEN36_MAX_BATCH_SLOTS}"));
        }
        self.flush_pending_dn_commit()?;
        for &(slot, _) in active {
            self.ensure_slot(slot)?;
            if (self.slot_pos(slot) as usize) >= self.max_seq {
                return Err(format!("Qwen3.6 slot {slot} exceeded max_seq={}", self.max_seq));
            }
        }

        {
            let tids = buf_slice_mut::<u32>(&self.spec_scratch.token_ids, b);
            for (i, &(_, tok)) in active.iter().enumerate() {
                tids[i] = tok;
            }
        }

        // Populate per-layer multi-slot state pointers & positions
        {
            let metas = buf_slice_mut::<Qwen36MultiSlotMeta>(&self.spec_scratch.multi_slot_meta, self.cfg.num_layers);
            let mut dn_idx = 0usize;
            let mut fa_idx = 0usize;
            for l in 0..self.cfg.num_layers {
                let is_lin = matches!(self.weights.layers[l].attn, AttnWeights::Linear(_));
                let mut meta = Qwen36MultiSlotMeta {
                    state0: [0; QWEN36_MAX_BATCH_SLOTS],
                    state1: [0; QWEN36_MAX_BATCH_SLOTS],
                    slot_pos: [0; QWEN36_MAX_BATCH_SLOTS],
                };
                for (bi, &(slot, _)) in active.iter().enumerate() {
                    if is_lin {
                        if slot == 0 {
                            meta.state0[bi] = self.dn_states[dn_idx].conv_state.gpuAddress();
                            meta.state1[bi] = self.dn_states[dn_idx].rec_state.gpuAddress();
                        } else {
                            let ex = self
                                .extra_slots
                                .get(slot - 1)
                                .and_then(|s| s.as_ref())
                                .ok_or_else(|| format!("unallocated extra slot {slot} in multi-slot decode"))?;
                            meta.state0[bi] = ex.dn_conv[dn_idx].gpuAddress();
                            meta.state1[bi] = ex.dn_rec[dn_idx].gpuAddress();
                        }
                    } else if slot == 0 {
                        meta.state0[bi] = self.kv_caches[fa_idx].k_cache.gpuAddress();
                        meta.state1[bi] = self.kv_caches[fa_idx].v_cache.gpuAddress();
                    } else {
                        let ex = self
                            .extra_slots
                            .get(slot - 1)
                            .and_then(|s| s.as_ref())
                            .ok_or_else(|| format!("unallocated extra slot {slot} in multi-slot KV bind"))?;
                        meta.state0[bi] = ex.kv_caches[fa_idx].k_cache.gpuAddress();
                        meta.state1[bi] = ex.kv_caches[fa_idx].v_cache.gpuAddress();
                    }
                    meta.slot_pos[bi] = self.slot_pos(slot);
                }
                metas[l] = meta;
                if is_lin { dn_idx += 1; } else { fa_idx += 1; }
            }
        }

        buf_slice_mut::<u32>(&self.spec_scratch.exp_meta, 256)[255] = 0;
        buf_slice_mut::<GridBarrier>(&self.scratch.grid_bar, 1)[0] = GridBarrier { count: 0, epoch: 0 };
        buf_slice_mut::<SpecRunArgs>(&self.spec_scratch.run_args, 1)[0] = SpecRunArgs {
            b: b as u32,
            start_pos: 0,
            max_seq: self.max_seq as u32,
            num_layers: self.cfg.num_layers as u32,
            eps: self.cfg.rms_norm_eps,
            stage_mask: 0xFF,
            tree_mode: 0,
            moe_budget: 0,
        };
        buf_slice_mut::<SpecLmHeadArgs>(&self.spec_scratch.lm_args, 1)[0] = SpecLmHeadArgs {
            vocab_size: self.cfg.vocab_size as u32,
            b: b as u32,
        };

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("Qwen3.6 multi-slot encoder failed")?;

        enc.setComputePipelineState(&self.spec_pipe.multi_slot);
        self.ctx.bind_buf(&self.spec_scratch.layers_desc, 0, 0);
        self.ctx.bind_buf(&self.spec_scratch.scratch_desc, 0, 1);
        self.ctx.bind_buf(&self.scratch.grid_bar, 0, 2);
        self.ctx.bind_buf(&self.spec_scratch.run_args, 0, 3);
        self.ctx.bind_buf(&self.spec_scratch.multi_slot_meta, 0, 4);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(self.ctx.persistent_tgs, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.spec_pipe.lm_head);
        self.ctx.bind_addr(self.weights.lm_head.packed, 0);
        self.ctx.bind_buf(&self.spec_scratch.final_scaled, 0, 1);
        self.ctx.bind_buf(&self.spec_scratch.final_gsum, 0, 2);
        self.ctx.bind_buf(&self.spec_scratch.logits, 0, 3);
        self.ctx.bind_buf(&self.spec_scratch.lm_args, 0, 4);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((self.cfg.vocab_size + 7) / 8, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.spec_pipe.argmax_part);
        self.ctx.bind_buf(&self.spec_scratch.logits, 0, 0);
        self.ctx.bind_buf(&self.spec_scratch.argmax_part_val, 0, 1);
        self.ctx.bind_buf(&self.spec_scratch.argmax_part_idx, 0, 2);
        self.ctx.bind_buf(&self.spec_scratch.lm_args, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, b, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&self.spec_pipe.argmax_final);
        self.ctx.bind_buf(&self.spec_scratch.argmax_part_val, 0, 0);
        self.ctx.bind_buf(&self.spec_scratch.argmax_part_idx, 0, 1);
        self.ctx.bind_buf(&self.spec_scratch.argmax_id, 0, 2);
        self.ctx.bind_buf(&self.spec_scratch.argmax_val, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, b, 1), mtl_size(64, 1, 1));

        enc.endEncoding();
        self.ctx.submit_and_wait4_fast(&cb)?;

        for (bi, &(slot, tok)) in active.iter().enumerate() {
            if slot == 0 {
                self.pos += 1;
                if let Some(m) = &mut self.mtp {
                    if m.has_last_h {
                        m.pending_sync.push((tok, m.last_h_cpu.clone()));
                    }
                    m.set_last_h_from_buf(&self.spec_scratch.hidden, bi * HIDDEN_SIZE);
                }
            } else if let Some(ex) = self.extra_slots.get_mut(slot - 1).and_then(|s| s.as_mut()) {
                ex.pos += 1;
            } else {
                return Err(format!("unallocated extra slot {slot} during pos advance"));
            }
        }
        let ids = buf_slice::<u32>(&self.spec_scratch.argmax_id, b);
        let vals = buf_slice::<f32>(&self.spec_scratch.argmax_val, b);
        Ok((0..b).map(|i| (ids[i], vals[i])).collect())
    }

    pub fn batch_logits_slice(&self, b_idx: usize) -> &[f32] {
        self.spec_logits_slice(b_idx)
    }

    pub fn last_avg_unique_switch_experts(&self) -> f64 {
        buf_slice::<u32>(&self.spec_scratch.exp_meta, 256)[255] as f64 / self.cfg.num_layers as f64
    }

    /// Commit `num_accept` (`1 <= num_accept <= batch_len`) linear tokens from the last `verify_spec_batch`.
    pub fn commit_spec_batch(&mut self, batch_len: usize, num_accept: usize) -> Result<(), String> {
        let linear_slots: [usize; 6] = [0, 1, 2, 3, 4, 5];
        if num_accept == 0 || num_accept > batch_len || num_accept > MAX_SPEC_B {
            return Err(format!("Invalid commit_spec_batch: num_accept={num_accept}, batch_len={batch_len}"));
        }
        self.commit_spec_path(batch_len, 0, &linear_slots[..num_accept])
    }

    /// Commit an arbitrary accepted tree path `path_slots` (`1 <= len <= batch_len`) from `verify_spec_tree`.
    /// - Linear full accept (`tree_mode == 0 && len == batch_len`): 0.00 ms pointer swap!
    /// - Partial linear or tree accept: ~2 us Full-Attn KV compaction + 1-dispatch exact DeltaNet replay (~0.22 ms)!
    pub fn commit_spec_path(&mut self, batch_len: usize, tree_mode: u32, path_slots: &[usize]) -> Result<(), String> {
        let num_accept = path_slots.len();
        if num_accept == 0 || num_accept > batch_len || num_accept > MAX_SPEC_B {
            return Err(format!("Invalid commit_spec_path: len={num_accept}, batch_len={batch_len}"));
        }
        if tree_mode == 0 && num_accept == batch_len {
            for st in &mut self.dn_states {
                std::mem::swap(&mut st.conv_state, &mut st.conv_state_alt);
                std::mem::swap(&mut st.rec_state, &mut st.rec_state_alt);
            }
            self.refresh_dn_descriptors();
            self.pos += num_accept as u32;
            return Ok(());
        }

        // Compact Full-Attention KV cache when an alt tree branch slot moves earlier (e.g. slot 3 -> pos+1 or pos+2)
        let start_pos = self.pos as usize;
        if self.cfg.kv_q4 {
            let head_stride = self.max_seq * 128;
            let tok_bytes = 128;
            let sc_base = 2 * self.max_seq * 128;
            let sc_stride = self.max_seq * 32;
            for (out_idx, &slot) in path_slots.iter().enumerate() {
                if slot != out_idx {
                    for kv in &self.kv_caches {
                        unsafe {
                            let kptr = kv.k_cache.contents().as_ptr() as *mut u8;
                            let vptr = kv.v_cache.contents().as_ptr() as *mut u8;
                            for h in 0..2 {
                                let base = h * head_stride;
                                std::ptr::copy_nonoverlapping(kptr.add(base + (start_pos + slot) * tok_bytes), kptr.add(base + (start_pos + out_idx) * tok_bytes), tok_bytes);
                                std::ptr::copy_nonoverlapping(vptr.add(base + (start_pos + slot) * tok_bytes), vptr.add(base + (start_pos + out_idx) * tok_bytes), tok_bytes);
                                let sbase = sc_base + h * sc_stride;
                                std::ptr::copy_nonoverlapping(kptr.add(sbase + (start_pos + slot) * 32), kptr.add(sbase + (start_pos + out_idx) * 32), 32);
                                std::ptr::copy_nonoverlapping(vptr.add(sbase + (start_pos + slot) * 32), vptr.add(sbase + (start_pos + out_idx) * 32), 32);
                            }
                        }
                    }
                }
            }
        } else if self.cfg.kv_int8 {
            let head_stride = self.max_seq * 256;
            let tok_bytes = 256;
            let sc_base = 2 * self.max_seq * 256;
            let sc_stride = self.max_seq * 4;
            for (out_idx, &slot) in path_slots.iter().enumerate() {
                if slot != out_idx {
                    for kv in &self.kv_caches {
                        unsafe {
                            let kptr = kv.k_cache.contents().as_ptr() as *mut u8;
                            let vptr = kv.v_cache.contents().as_ptr() as *mut u8;
                            for h in 0..2 {
                                let base = h * head_stride;
                                std::ptr::copy_nonoverlapping(
                                    kptr.add(base + (start_pos + slot) * tok_bytes),
                                    kptr.add(base + (start_pos + out_idx) * tok_bytes),
                                    tok_bytes,
                                );
                                std::ptr::copy_nonoverlapping(
                                    vptr.add(base + (start_pos + slot) * tok_bytes),
                                    vptr.add(base + (start_pos + out_idx) * tok_bytes),
                                    tok_bytes,
                                );
                                let sbase = sc_base + h * sc_stride;
                                std::ptr::copy_nonoverlapping(
                                    kptr.add(sbase + (start_pos + slot) * 4),
                                    kptr.add(sbase + (start_pos + out_idx) * 4),
                                    4,
                                );
                                std::ptr::copy_nonoverlapping(
                                    vptr.add(sbase + (start_pos + slot) * 4),
                                    vptr.add(sbase + (start_pos + out_idx) * 4),
                                    4,
                                );
                            }
                        }
                    }
                }
            }
        } else {
            let head_stride = self.max_seq * 256 * 2;
            let tok_bytes = 256 * 2;
            for (out_idx, &slot) in path_slots.iter().enumerate() {
                if slot != out_idx {
                    for kv in &self.kv_caches {
                        unsafe {
                            let kptr = kv.k_cache.contents().as_ptr() as *mut u8;
                            let vptr = kv.v_cache.contents().as_ptr() as *mut u8;
                            for h in 0..2 {
                                let base = h * head_stride;
                                std::ptr::copy_nonoverlapping(
                                    kptr.add(base + (start_pos + slot) * tok_bytes),
                                    kptr.add(base + (start_pos + out_idx) * tok_bytes),
                                    tok_bytes,
                                );
                                std::ptr::copy_nonoverlapping(
                                    vptr.add(base + (start_pos + slot) * tok_bytes),
                                    vptr.add(base + (start_pos + out_idx) * tok_bytes),
                                    tok_bytes,
                                );
                            }
                        }
                    }
                }
            }
        }

        let mut path_packed = 0u32;
        for (i, &s) in path_slots.iter().enumerate() {
            path_packed |= ((s as u32) & 0xFu32) << (i * 4);
        }
        buf_slice_mut::<CommitArgs>(&self.spec_scratch.commit_args, 1)[0] = CommitArgs {
            num_accept: num_accept as u32,
            start_pos: self.pos,
            path_packed,
            _pad: 0,
        };
        // Defer deltanet_commit_all30 into the start of the NEXT GPU command buffer (zero extra submit_and_wait4!)
        // Swap conv_state <-> conv_state_alt and update target descriptors now; leave commit_descs pointing old->new!
        for st in &mut self.dn_states {
            std::mem::swap(&mut st.conv_state, &mut st.conv_state_alt);
        }
        self.refresh_target_dn_descriptors();
        self.pending_dn_commit = true;
        self.pos += num_accept as u32;
        Ok(())
    }

    // =========================================================================
    // Official Qwen3.6-35B-A3B-MTP-4bit Neural Drafter Integration
    // =========================================================================

    fn mtp_prefill_pairs(&mut self, toks: &[u32], h_flat: &[f32]) -> Result<(), String> {
        let b = toks.len();
        if b == 0 {
            return Ok(());
        }
        let mtp = match self.mtp.as_mut() {
            Some(m) => m,
            None => return Ok(()),
        };
        if (mtp.pos as usize) + b > self.max_seq {
            return Err(format!("MTP prefill exceeds max_seq={}", self.max_seq));
        }

        buf_slice_mut::<u32>(&mtp.pf_toks, b).copy_from_slice(toks);
        buf_slice_mut::<f32>(&mtp.pf_h_in, b * HIDDEN_SIZE).copy_from_slice(&h_flat[..b * HIDDEN_SIZE]);
        buf_slice_mut::<MtpBatchArgs>(&mtp.pf_batch_args, 1)[0] = MtpBatchArgs {
            b: b as u32,
            eps: 1e-6,
        };

        let mk_args = |m: u32, k: u32, add_res: u32| BatchArgs {
            b: b as u32,
            start_pos: mtp.pos,
            max_seq: self.max_seq as u32,
            m,
            k,
            add_residual: add_res,
            eps: 1e-6,
        };
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_base, 1)[0] = mk_args(HIDDEN_SIZE as u32, HIDDEN_SIZE as u32, 2);
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_m8192, 1)[0] = mk_args(8192, HIDDEN_SIZE as u32, 0);
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_m512, 1)[0] = mk_args(512, HIDDEN_SIZE as u32, 0);
        buf_slice_mut::<BatchArgs>(&self.pf_scratch.args_out_add, 1)[0] = mk_args(HIDDEN_SIZE as u32, 4096, 1);
        buf_slice_mut::<BatchArgs>(&mtp.pf_args_fc, 1)[0] = mk_args(HIDDEN_SIZE as u32, 4096, 0);

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("MTP prefill encoder failed")?;

        // 1. Concat [pre_fc_norm_emb(embed(tok)), pre_fc_norm_hid(h)] -> pf_eh [B, 4096]
        enc.setComputePipelineState(&mtp.p_prep_batch);
        self.ctx.bind_addr(self.weights.embed_tokens.packed, 0);
        self.ctx.bind_buf(&mtp.pf_toks, 0, 1);
        self.ctx.bind_buf(&mtp.pf_h_in, 0, 2);
        self.ctx.bind_addr(mtp.weights.pre_fc_norm_emb, 3);
        self.ctx.bind_addr(mtp.weights.pre_fc_norm_hid, 4);
        self.ctx.bind_buf(&mtp.pf_eh, 0, 5);
        self.ctx.bind_buf(&mtp.pf_batch_args, 0, 6);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // 2. fc: [B, 4096] -> pf_scratch.hidden [B, 2048]
        let tgs_b = (b + 31) / 32;
        enc.setComputePipelineState(&self.pf_pipe.q4_mma_q4);
        self.ctx.bind_addr(mtp.weights.fc.packed, 0);
        self.ctx.bind_buf(&mtp.pf_eh, 0, 1);
        self.ctx.bind_buf(&self.pf_scratch.hidden, 0, 2);
        self.ctx.bind_buf(&mtp.pf_args_fc, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(HIDDEN_SIZE / 32, tgs_b, 1), mtl_size(128, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // 3. input_layernorm -> x_norm
        enc.setComputePipelineState(&self.pf_pipe.rmsnorm);
        self.ctx.bind_buf(&self.pf_scratch.hidden, 0, 0);
        self.ctx.bind_addr(mtp.weights.input_layernorm, 1);
        self.ctx.bind_buf(&self.pf_scratch.x_scaled, 0, 2);
        self.ctx.bind_buf(&self.pf_scratch.x_gsum, 0, 3);
        self.ctx.bind_buf(&self.pf_scratch.x_norm, 0, 4);
        self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 5);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(b, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // 4. Q, K, V projections
        enc.setComputePipelineState(&self.pf_pipe.q4_mma_q4);
        self.ctx.bind_addr(mtp.weights.q_proj.packed, 0);
        self.ctx.bind_buf(&self.pf_scratch.x_norm, 0, 1);
        self.ctx.bind_buf(&self.pf_scratch.qkv, 0, 2);
        self.ctx.bind_buf(&self.pf_scratch.args_m8192, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(8192 / 32, tgs_b, 1), mtl_size(128, 1, 1));

        self.ctx.bind_addr(mtp.weights.k_proj.packed, 0);
        self.ctx.bind_buf(&self.pf_scratch.x_norm, 0, 1);
        self.ctx.bind_buf(&self.pf_scratch.k_tmp, 0, 2);
        self.ctx.bind_buf(&self.pf_scratch.args_m512, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 32, tgs_b, 1), mtl_size(128, 1, 1));

        self.ctx.bind_addr(mtp.weights.v_proj.packed, 0);
        self.ctx.bind_buf(&self.pf_scratch.x_norm, 0, 1);
        self.ctx.bind_buf(&self.pf_scratch.v_tmp, 0, 2);
        self.ctx.bind_buf(&self.pf_scratch.args_m512, 0, 3);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(512 / 32, tgs_b, 1), mtl_size(128, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // 5. Q/K RMSNorm + RoPE + Write MTP KV Cache!
        enc.setComputePipelineState(&self.pf_pipe.attn_prep);
        self.ctx.bind_buf(&self.pf_scratch.qkv, 0, 0);
        self.ctx.bind_buf(&self.pf_scratch.k_tmp, 0, 1);
        self.ctx.bind_buf(&self.pf_scratch.v_tmp, 0, 2);
        self.ctx.bind_addr(mtp.weights.q_norm, 3);
        self.ctx.bind_addr(mtp.weights.k_norm, 4);
        self.ctx.bind_buf(&self.pf_scratch.q_rope, 0, 5);
        self.ctx.bind_buf(&mtp.k_cache, 0, 6);
        self.ctx.bind_buf(&mtp.v_cache, 0, 7);
        self.ctx.bind_buf(&self.pf_scratch.args_base, 0, 8);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(18, b, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        // Note: For prefill KV population, MTP only needs its KV cache populated!
        // (MTP's attention + MoE outputs for prompt tokens are never read again!)
        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        if let Some(m) = self.mtp.as_mut() {
            m.pos += b as u32;
        }
        Ok(())
    }

    fn mtp_record_prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || self.mtp.is_none() {
            return Ok(());
        }
        self.flush_mtp_pending()?;

        let Some(has_prev) = self.mtp.as_ref().map(|m| m.has_last_h) else {
            return Ok(());
        };
        let hidden_all = buf_slice::<f32>(&self.pf_scratch.hidden, b * HIDDEN_SIZE).to_vec();

        if has_prev {
            // Pair 0: (tokens[0], prev_last_h); pairs 1..b: (tokens[i], hidden[i-1])
            let mut h_pairs = Vec::with_capacity(b * HIDDEN_SIZE);
            if let Some(m) = self.mtp.as_ref() {
                h_pairs.extend_from_slice(&m.last_h_cpu);
            }
            h_pairs.extend_from_slice(&hidden_all[..(b - 1) * HIDDEN_SIZE]);
            if let Some(m) = self.mtp.as_mut() {
                m.set_last_h_from_buf(&self.pf_scratch.hidden, (b - 1) * HIDDEN_SIZE);
            }
            self.mtp_prefill_pairs(tokens, &h_pairs)?;
        } else {
            if let Some(m) = self.mtp.as_mut() {
                m.set_last_h_from_buf(&self.pf_scratch.hidden, (b - 1) * HIDDEN_SIZE);
            }
            if b >= 2 {
                // Pairs 0..b-1: (tokens[1..b], hidden[0..b-1])
                self.mtp_prefill_pairs(&tokens[1..], &hidden_all[..(b - 1) * HIDDEN_SIZE])?;
            }
        }
        Ok(())
    }

    pub fn flush_mtp_pending(&mut self) -> Result<(), String> {
        let pending = match self.mtp.as_mut() {
            Some(m) if !m.pending_sync.is_empty() => std::mem::take(&mut m.pending_sync),
            _ => return Ok(()),
        };
        for chunk in pending.chunks(MAX_PREFILL_CHUNK) {
            let mut toks = Vec::with_capacity(chunk.len());
            let mut h_flat = Vec::with_capacity(chunk.len() * HIDDEN_SIZE);
            for (t, h) in chunk {
                toks.push(*t);
                h_flat.extend_from_slice(h);
            }
            self.mtp_prefill_pairs(&toks, &h_flat)?;
        }
        Ok(())
    }

    pub fn mtp_record_spec_commit(
        &mut self,
        batch_tokens: &[u32],
        num_accept: usize,
        was_mtp_draft: bool,
    ) {
        let linear_slots: [usize; 6] = [0, 1, 2, 3, 4, 5];
        if num_accept == 0 || num_accept > MAX_SPEC_B {
            return;
        }
        self.mtp_record_spec_path(batch_tokens, &linear_slots[..num_accept], was_mtp_draft);
    }

    pub fn mtp_record_spec_path(
        &mut self,
        batch_tokens: &[u32],
        path_slots: &[usize],
        was_mtp_draft: bool,
    ) {
        let mtp = match self.mtp.as_mut() {
            Some(m) => m,
            None => return,
        };
        if path_slots.is_empty() || batch_tokens.is_empty() {
            return;
        }
        let max_slot = path_slots.iter().copied().max().unwrap_or(0);
        let spec_h = buf_slice::<f32>(&self.spec_scratch.hidden, (max_slot + 1) * HIDDEN_SIZE);
        if !was_mtp_draft && mtp.has_last_h {
            mtp.pending_sync.push((batch_tokens[path_slots[0]], mtp.last_h_cpu.clone()));
        }
        for j in 1..path_slots.len() {
            let prev_slot = path_slots[j - 1];
            let cur_slot = path_slots[j];
            let h_slice = &spec_h[prev_slot * HIDDEN_SIZE..(prev_slot + 1) * HIDDEN_SIZE];
            mtp.pending_sync.push((batch_tokens[cur_slot], h_slice.to_vec()));
        }
        let Some(&last_slot) = path_slots.last() else {
            return;
        };
        mtp.set_last_h_from_buf(&self.spec_scratch.hidden, last_slot * HIDDEN_SIZE);
    }

    /// Prepare the trimmed MTP draft vocabulary remap table (`[0..requested_limit)` + special
    /// control tokens + prompt-specific rare tokens) so MTP drafts at high speed without dropping
    /// EOS / thinking / prompt tokens.
    pub fn prepare_mtp_dvocab(&mut self, prompt_tokens: &[u32], requested_limit: u32) -> u32 {
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.prepare_dvocab(
                prompt_tokens,
                &self.cfg.eos_token_ids,
                self.cfg.vocab_size,
                requested_limit,
            )
        } else {
            requested_limit.min(self.cfg.vocab_size as u32)
        }
    }

    /// Propose up to `k` (`1..=5`) Top-2 draft candidates AND their exact softmax probabilities
    /// in ONE Metal 4 CB with GPU-side confidence early stop!
    pub fn mtp_draft_top2_with_early_stop(
        &mut self,
        next_tok: u32,
        k: usize,
        vocab_limit: u32,
        min_cont_prob: f32,
        min_tree_sum: f32,
    ) -> Result<Vec<crate::mtp::MtpDraftCand>, String> {
        let k = k.clamp(1, crate::speculate::MAX_SPEC_DRAFT);
        let need_batch_flush = match self.mtp.as_ref() {
            Some(m) => {
                if !m.has_last_h {
                    return Ok(Vec::new());
                }
                m.pending_sync.len() > 5
            }
            None => return Ok(Vec::new()),
        };
        if need_batch_flush {
            self.flush_mtp_pending()?;
        }

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("MTP draft encoder failed")?;

        // 0. Fuse any deferred DeltaNet partial/tree commit right into this CB (zero extra CPU-GPU sync!)
        let ran_commit = self.encode_pending_dn_commit(&enc);

        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| "MTP weights not loaded for speculative drafting".to_string())?;
        let sync_items = std::mem::take(&mut mtp.pending_sync);
        let n_sync = sync_items.len();
        let total_steps = n_sync + k;
        if (mtp.pos as usize) + total_steps > self.max_seq {
            enc.endEncoding();
            if ran_commit {
                self.ctx.submit_and_wait4(&cb)?;
                self.refresh_commit_descriptors();
            }
            return Ok(Vec::new());
        }

        let use_dvocab = mtp.dvocab_active && vocab_limit < self.cfg.vocab_size as u32;
        let v_lim = if use_dvocab {
            mtp.dvocab_len.clamp(1024, self.cfg.vocab_size as u32)
        } else {
            vocab_limit.clamp(1024, self.cfg.vocab_size as u32)
        };
        let lm_tgs = (v_lim as usize + 15) / 16;

        // Initialize GPU early-stop draft state, per-step argmax args, and indirect dispatch args
        buf_slice_mut::<crate::mtp::MtpDraftState>(&mtp.draft_state, 1)[0] = crate::mtp::MtpDraftState {
            abort_flag: 0,
            cum_p: 1.0,
            tree_ready: 0,
            _pad: 0,
        };
        let mtp_tgs = self.ctx.mtp_persistent_tgs;
        let ind = buf_slice_mut::<[u32; 4]>(&mtp.indirect_args, 16);
        for grp in 0..4usize {
            ind[grp * 4 + 0] = [mtp_tgs as u32, 1, 1, 0];
            ind[grp * 4 + 1] = [lm_tgs as u32, 1, 1, 0];
            ind[grp * 4 + 2] = [64, 1, 1, 0];
            ind[grp * 4 + 3] = [1, 1, 1, 0];
        }
        let am_ptr = mtp.am_args_buf.contents().as_ptr() as *mut u8;
        for d in 0..k {
            let step_cut = match d {
                0 => 0.30,
                1 => min_cont_prob,
                2 => 0.45,
                _ => 0.72,
            };
            unsafe {
                *(am_ptr.add(d * 64) as *mut crate::mtp::MtpArgmaxArgs) = crate::mtp::MtpArgmaxArgs {
                    vocab_size: v_lim,
                    step_idx: d as u32,
                    min_cont_prob: step_cut,
                    min_tree_sum,
                    use_dvocab: if use_dvocab { 1 } else { 0 },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
            }
        }

        // Zero draft_vals (so skipped indirect steps cleanly report p1=0.0) & grid barriers
        unsafe {
            std::ptr::write_bytes(mtp.draft_vals.contents().as_ptr() as *mut u8, 0, k * 64);
            std::ptr::write_bytes(mtp.grid_bars.contents().as_ptr() as *mut u8, 0, total_steps * 64);
        }

        let sync_toks_ptr = mtp.sync_toks.contents().as_ptr() as *mut u8;
        let sync_h_slice = buf_slice_mut::<f32>(&mtp.sync_h, 6 * HIDDEN_SIZE);
        for (s, (tok, h)) in sync_items.iter().enumerate() {
            unsafe {
                *(sync_toks_ptr.add(s * 64) as *mut u32) = *tok;
            }
            sync_h_slice[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE].copy_from_slice(h);
        }
        unsafe {
            *(sync_toks_ptr.add(n_sync * 64) as *mut u32) = next_tok;
        }

        let args_ptr = mtp.step_args.contents().as_ptr() as *mut u8;
        let mut cur_pos = mtp.pos;
        let ind_base = mtp.indirect_args.gpuAddress();

        // 1. Fuse 0..=3 exact target KV sync steps (NO lm_head -> ~0.03 ms each!)
        for s in 0..n_sync {
            unsafe {
                *(args_ptr.add(s * 64) as *mut MtpStepArgs) = MtpStepArgs {
                    pos: cur_pos,
                    max_seq: self.max_seq as u32,
                    write_final_norm: 0,
                    eps: 1e-6,
                };
            }
            enc.setComputePipelineState(&mtp.p_step);
            self.ctx.bind_buf(&mtp.desc_buf, 0, 0);
            self.ctx.bind_buf(&mtp.sync_toks, (s * 64) as u64, 1);
            self.ctx.bind_buf(&mtp.sync_h, (s * HIDDEN_SIZE * 4) as u64, 2);
            self.ctx.bind_buf(&mtp.grid_bars, (s * 64) as u64, 3);
            self.ctx.bind_buf(&mtp.step_args, (s * 64) as u64, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(mtp_tgs, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);
            cur_pos += 1;
        }

        // 2. Chain `k` draft steps on GPU with ZERO CPU round-trips + hardware indirect-dispatch early stop!
        let exact_pos_after_step0 = cur_pos + 1;
        for d in 0..k {
            let slot = n_sync + d;
            unsafe {
                *(args_ptr.add(slot * 64) as *mut MtpStepArgs) = MtpStepArgs {
                    pos: cur_pos + d as u32,
                    max_seq: self.max_seq as u32,
                    write_final_norm: 1,
                    eps: 1e-6,
                };
            }
            enc.setComputePipelineState(&mtp.p_step);
            self.ctx.bind_buf(&mtp.desc_buf, 0, 0);
            if d == 0 {
                self.ctx.bind_buf(&mtp.sync_toks, (n_sync * 64) as u64, 1);
                self.ctx.bind_buf(&mtp.last_h_buf, 0, 2);
            } else {
                self.ctx.bind_buf(&mtp.draft_toks, ((d - 1) * 64) as u64, 1);
                self.ctx.bind_buf(&mtp.hidden, 0, 2);
            }
            self.ctx.bind_buf(&mtp.grid_bars, (slot * 64) as u64, 3);
            self.ctx.bind_buf(&mtp.step_args, (slot * 64) as u64, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            if d == 0 {
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(mtp_tgs, 1, 1), mtl_size(256, 1, 1));
            } else {
                let off = (((d - 1) * 4 + 0) * 16) as u64;
                unsafe { enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(ind_base + off, mtl_size(256, 1, 1)); }
            }
            self.ctx.barrier_dispatch(&enc);

            // Specialized K=2048 half4 pruned-vocab shared target lm_head -> scratch.logits[0..v_lim]
            enc.setComputePipelineState(&mtp.p_lm_head_h4);
            self.ctx.bind_addr(self.weights.lm_head.packed, 0);
            self.ctx.bind_buf(&mtp.final_scaled, 0, 1);
            self.ctx.bind_buf(&mtp.final_gsum, 0, 2);
            self.ctx.bind_buf(&self.scratch.logits, 0, 3);
            self.ctx.bind_buf(&mtp.am_args_buf, (d * 64) as u64, 4);
            self.ctx.bind_buf(&mtp.dvocab_ids, 0, 5);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            if d == 0 {
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(lm_tgs, 1, 1), mtl_size(128, 1, 1));
            } else {
                let off = (((d - 1) * 4 + 1) * 16) as u64;
                unsafe { enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(ind_base + off, mtl_size(128, 1, 1)); }
            }
            self.ctx.barrier_dispatch(&enc);

            // Single-pass Top-2 argmax + exact softmax p1/p2 + hardware indirect early-stop!
            enc.setComputePipelineState(&mtp.p_argmax_prob_part);
            self.ctx.bind_buf(&self.scratch.logits, 0, 0);
            self.ctx.bind_buf(&self.scratch.argmax_part_val, 0, 1);
            self.ctx.bind_buf(&self.scratch.argmax_part_idx, 0, 2);
            self.ctx.bind_buf(&mtp.argmax_part_sum, 0, 3);
            self.ctx.bind_buf(&mtp.argmax_part_val2, 0, 4);
            self.ctx.bind_buf(&mtp.argmax_part_idx2, 0, 5);
            self.ctx.bind_buf(&mtp.am_args_buf, (d * 64) as u64, 6);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            if d == 0 {
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, 1, 1), mtl_size(256, 1, 1));
            } else {
                let off = (((d - 1) * 4 + 2) * 16) as u64;
                unsafe { enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(ind_base + off, mtl_size(256, 1, 1)); }
            }
            self.ctx.barrier_dispatch(&enc);

            enc.setComputePipelineState(&mtp.p_argmax_prob_final);
            self.ctx.bind_buf(&self.scratch.argmax_part_val, 0, 0);
            self.ctx.bind_buf(&self.scratch.argmax_part_idx, 0, 1);
            self.ctx.bind_buf(&mtp.argmax_part_sum, 0, 2);
            self.ctx.bind_buf(&mtp.argmax_part_val2, 0, 3);
            self.ctx.bind_buf(&mtp.argmax_part_idx2, 0, 4);
            self.ctx.bind_buf(&mtp.draft_toks, (d * 64) as u64, 5);
            self.ctx.bind_buf(&mtp.draft_vals, (d * 64) as u64, 6);
            self.ctx.bind_buf(&mtp.am_args_buf, (d * 64) as u64, 7);
            self.ctx.bind_buf(&mtp.draft_state, 0, 8);
            self.ctx.bind_buf(&mtp.indirect_args, 0, 9);
            self.ctx.bind_buf(&mtp.dvocab_ids, 0, 10);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            if d == 0 {
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(64, 1, 1));
            } else {
                let off = (((d - 1) * 4 + 3) * 16) as u64;
                unsafe { enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(ind_base + off, mtl_size(64, 1, 1)); }
            }
            if d + 1 < k {
                self.ctx.barrier_dispatch(&enc);
            }
        }

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;

        mtp.pos = exact_pos_after_step0;

        let mut out = Vec::with_capacity(k);
        let dt_ptr = mtp.draft_toks.contents().as_ptr() as *const u8;
        let dv_ptr = mtp.draft_vals.contents().as_ptr() as *const u8;
        for d in 0..k {
            let toks = unsafe { std::slice::from_raw_parts(dt_ptr.add(d * 64) as *const u32, 2) };
            let probs = unsafe { std::slice::from_raw_parts(dv_ptr.add(d * 64) as *const f32, 2) };
            if d > 0 && probs[0] <= 0.0 {
                break;
            }
            out.push(crate::mtp::MtpDraftCand {
                tok1: toks[0],
                p1: probs[0],
                tok2: toks[1],
                p2: probs[1],
            });
        }
        if ran_commit {
            self.refresh_commit_descriptors();
        }
        Ok(out)
    }

    /// Propose `k` (`1..=3`) greedy draft tokens AND their exact softmax top-1 probabilities
    /// using the official Qwen3.6 MTP head in ONE Metal 4 CB with GPU-side early stop!
    pub fn mtp_draft_greedy_with_probs(
        &mut self,
        next_tok: u32,
        k: usize,
        vocab_limit: u32,
    ) -> Result<Vec<(u32, f32)>, String> {
        let cands = self.mtp_draft_top2_with_early_stop(next_tok, k, vocab_limit, 0.36, 2.0)?;
        Ok(cands.into_iter().map(|c| (c.tok1, c.p1)).collect())
    }

    pub fn test_mtp_parity_and_speed(&mut self, model_dir: &Path) -> Result<(), String> {
        let tok = crate::tokenizer::QwenTokenizer::load(model_dir)?;
        let prompts = [
            ("cold_prose", false, 120usize, "Explain clearly why ocean tides occur twice per day and how the Moon and Sun combine during spring and neap tides."),
            ("think_math", true, 160usize, "A train leaves City A at 60 mph. 45 minutes later, a faster train leaves City A on a parallel track at 85 mph. How long after the second train leaves will it catch the first, and how far from City A?"),
        ];

        for (label, think, gen_len, text) in prompts {
            let msgs = vec![crate::tokenizer::ChatMessage {
                role: "user".into(),
                content: Some(serde_json::Value::String(text.into())),
                tool_calls: None,
                reasoning_content: None,
                cache_control: None,
            }];
            let prompt_str = crate::tokenizer::apply_qwen36_chat_template(
                &msgs,
                None,
                &crate::tokenizer::ChatTemplateOptions {
                    enable_thinking: think,
                    preserve_thinking: false,
                    add_generation_prompt: true,
                    continue_final_message: false,
                    reasoning_effort: None,
                },
            )?;
            let prompt_ids = tok.encode(&prompt_str)?;

            // 1. Base B=1 reference
            self.reset_state();
            let (first_base, _) = self.prefill_tokens(&prompt_ids, true)?;
            let t0 = Instant::now();
            let mut base_out = vec![first_base];
            let mut cur = first_base;
            for _ in 1..gen_len {
                let (nxt, _) = self.step_decode(cur)?;
                base_out.push(nxt);
                cur = nxt;
            }
            let base_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let base_tps = (gen_len - 1) as f64 / (base_ms / 1000.0);
            println!("\n=== MTP Sweep [{label}] (prompt={} tok, gen={gen_len} tok) ===", prompt_ids.len());
            println!("  Base B=1:                 {:5.1} tok/s ({:.2} ms/tok)", base_tps, base_ms / (gen_len - 1) as f64);

            // 2. Sweep pruned vocab sizes, fast softmax gating, AND B=5 (K=4)!
            let configs: [(&str, u32, usize, bool); 5] = [
                ("V=248320 K=3 fixed", 248_320, 3, false),
                ("V= 65536 K=3 optK ",  65_536, 3, true),
                ("V= 65536 K=4 optK ",  65_536, 4, true),
                ("V= 49152 K=4 optK ",  49_152, 4, true),
                ("V= 65536 K=4 fixed",  65_536, 4, false),
            ];

            for (cname, v_lim, draft_k, use_opt_k) in configs {
                self.reset_state();
                let v_lim = self.prepare_mtp_dvocab(&prompt_ids, v_lim);
                let (first_tok, _) = self.prefill_tokens(&prompt_ids, true)?;
                let t_spec = Instant::now();
                let mut spec_out = vec![first_tok];
                let mut next_tok = first_tok;
                let mut total_drafted = 0usize;
                let mut total_accepted = 0usize;
                let mut draft_ms_sum = 0.0f64;
                let mut verify_ms_sum = 0.0f64;
                let mut rounds = 0usize;
                let mut k_hist = [0usize; 5];

                while spec_out.len() < gen_len {
                    let rem = gen_len - spec_out.len();
                    let use_k = draft_k.min(rem.saturating_sub(1));
                    if use_k == 0 {
                        let (nxt, _) = self.step_decode(next_tok)?;
                        spec_out.push(nxt);
                        break;
                    }
                    let td = Instant::now();
                    let pairs = self.mtp_draft_greedy_with_probs(next_tok, use_k, v_lim)?;
                    let this_d_ms = td.elapsed().as_secs_f64() * 1000.0;
                    draft_ms_sum += this_d_ms;

                    let probs: Vec<f32> = pairs.iter().map(|x| x.1).collect();
                    let chosen_k = if use_opt_k {
                        crate::mtp::pick_optimal_draft_k(&probs, this_d_ms)
                    } else {
                        pairs.len()
                    };
                    k_hist[chosen_k.min(4)] += 1;

                    let tv = Instant::now();
                    if chosen_k == 0 {
                        let (nxt, _) = self.step_decode_after_mtp_abort(next_tok)?;
                        verify_ms_sum += tv.elapsed().as_secs_f64() * 1000.0;
                        rounds += 1;
                        spec_out.push(nxt);
                        next_tok = nxt;
                        continue;
                    }

                    let mut batch = Vec::with_capacity(1 + chosen_k);
                    batch.push(next_tok);
                    for &(dt, _) in &pairs[..chosen_k] {
                        batch.push(dt);
                    }

                    let argmaxes = self.verify_spec_batch(&batch)?;
                    let mut accepted = 0usize;
                    let mut next_after = 0u32;
                    for i in 0..chosen_k {
                        if argmaxes[i].0 == pairs[i].0 {
                            accepted += 1;
                        } else {
                            next_after = argmaxes[i].0;
                            break;
                        }
                    }
                    if accepted == chosen_k {
                        next_after = argmaxes[chosen_k].0;
                    }
                    self.commit_spec_batch(batch.len(), 1 + accepted)?;
                    verify_ms_sum += tv.elapsed().as_secs_f64() * 1000.0;
                    self.mtp_record_spec_commit(&batch, 1 + accepted, true);

                    total_drafted += chosen_k;
                    total_accepted += accepted;
                    rounds += 1;

                    for i in 0..accepted {
                        spec_out.push(pairs[i].0);
                    }
                    if spec_out.len() < gen_len {
                        spec_out.push(next_after);
                    }
                    next_tok = next_after;
                }

                let spec_ms = t_spec.elapsed().as_secs_f64() * 1000.0;
                let spec_tps = (spec_out.len() - 1) as f64 / (spec_ms / 1000.0);
                let exact = spec_out == base_out;
                let avg_tok_round = (spec_out.len() - 1) as f64 / rounds.max(1) as f64;
                println!(
                    "  {cname}: {:5.1} tok/s ({:.2}x) | exact={:<5} | acc={:3}/{:3} ({:2.0}%) | tok/r={:.2} | d={:.2}ms v={:.2}ms | k={:?}",
                    spec_tps,
                    spec_tps / base_tps,
                    exact,
                    total_accepted,
                    total_drafted,
                    100.0 * total_accepted as f64 / total_drafted.max(1) as f64,
                    avg_tok_round,
                    draft_ms_sum / rounds.max(1) as f64,
                    verify_ms_sum / rounds.max(1) as f64,
                    k_hist,
                );
            }
        }
        Ok(())
    }

    /// Fast, low-noise 4-workload benchmark for autoresearch (median of 2 passes):
    /// Cold Prose, Math Reasoning (<think>), Code Edit, and Structured JSON using the exact
    /// production hybrid Tier-1 6-gram + Tier-2 pruned-vocab confidence-gated MTP loop.
    pub fn bench_autoresearch(&mut self, model_dir: &Path) -> Result<(), String> {
        let tok = crate::tokenizer::QwenTokenizer::load(model_dir)?;
        let prompts: [(&str, bool, usize, bool, &str); 4] = [
            (
                "prose",
                false,
                120,
                false,
                "Explain clearly why ocean tides occur twice per day and how the Moon and Sun combine during spring and neap tides.",
            ),
            (
                "math",
                true,
                160,
                true,
                "A train leaves City A at 60 mph. 45 minutes later, a faster train leaves City A on a parallel track at 85 mph. How long after the second train leaves will it catch the first, and how far from City A?",
            ),
            (
                "code",
                false,
                160,
                true,
                "Update this Python function to also track `max_latency_ms` and return it in the dict. Keep all other lines and variable names unchanged and output only the updated function:\n\n```python\ndef summarize_metrics(records):\n    total_tokens = 0\n    total_latency_ms = 0.0\n    error_count = 0\n    for item in records:\n        if item.get('status') != 'ok':\n            error_count += 1\n            continue\n        total_tokens += item['tokens']\n        total_latency_ms += item['latency_ms']\n    ok_count = len(records) - error_count\n    avg_latency_ms = total_latency_ms / ok_count if ok_count else 0.0\n    return {\n        'ok_count': ok_count,\n        'error_count': error_count,\n        'total_tokens': total_tokens,\n        'avg_latency_ms': round(avg_latency_ms, 2),\n    }\n```",
            ),
            (
                "json",
                false,
                140,
                true,
                "Copy this JSON config verbatim, changing only `port` to 8089, `speculative` to true, and adding `\"mtp_enabled\": true` inside `engine`. Output only JSON:\n\n{\n  \"service\": \"sinter\",\n  \"host\": \"127.0.0.1\",\n  \"port\": 8088,\n  \"engine\": {\n    \"backend\": \"metal4\",\n    \"quantization\": \"4bit\",\n    \"speculative\": false,\n    \"max_seq\": 8192,\n    \"idle_unload_secs\": 300\n  }\n}",
            ),
        ];

        // Pre-encode prompts & compute base B=1 references once
        let mut encoded = Vec::with_capacity(4);
        let mut base_refs: Vec<Vec<u32>> = Vec::with_capacity(4);
        let mut base_tps_sum = 0.0f64;

        for &(label, think, gen_len, require_exact, text) in &prompts {
            let msgs = vec![crate::tokenizer::ChatMessage {
                role: "user".into(),
                content: Some(serde_json::Value::String(text.into())),
                tool_calls: None,
                reasoning_content: None,
                cache_control: None,
            }];
            let prompt_str = crate::tokenizer::apply_qwen36_chat_template(
                &msgs,
                None,
                &crate::tokenizer::ChatTemplateOptions {
                    enable_thinking: think,
                    preserve_thinking: false,
                    add_generation_prompt: true,
                    continue_final_message: false,
                    reasoning_effort: None,
                },
            )?;
            let prompt_ids = tok.encode(&prompt_str)?;

            self.reset_state();
            let (first_base, _) = self.prefill_tokens(&prompt_ids, true)?;
            let t0 = Instant::now();
            let mut base_out = vec![first_base];
            let mut cur = first_base;
            for _ in 1..gen_len {
                if self.cfg.is_eos(cur) {
                    break;
                }
                let (nxt, _) = self.step_decode(cur)?;
                base_out.push(nxt);
                cur = nxt;
            }
            let btps = (base_out.len().saturating_sub(1)) as f64 / t0.elapsed().as_secs_f64();
            base_tps_sum += btps;
            base_refs.push(base_out);
            encoded.push((label, gen_len, require_exact, prompt_ids));
        }

        // Run 2 full passes and take the mean/median of each workload for low noise
        let mut tps_runs = [[0.0f64; 2]; 4];
        let mut acc_runs = [0.0f64; 4];
        let mut exact_flags = [true; 4];
        let empty_bank = crate::speculate::SessionNgramBank::new();

        for pass in 0..2usize {
            for (idx, &(_, gen_len, require_exact, ref prompt_ids)) in encoded.iter().enumerate() {
                let req_v_lim = crate::mtp::choose_mtp_vocab_limit(prompt_ids, self.cfg.vocab_size);
                self.reset_state();
                let v_lim = self.prepare_mtp_dvocab(prompt_ids, req_v_lim);
                let (first_tok, _) = self.prefill_tokens(prompt_ids, true)?;
                let t_spec = Instant::now();
                let mut spec_out = vec![first_tok];
                let mut next_tok = first_tok;
                let mut drafter = crate::speculate::RequestDrafter::new(prompt_ids);
                drafter.push_token(first_tok);
                let mut draft_buf = Vec::with_capacity(crate::speculate::MAX_SPEC_DRAFT);
                let mut total_drafted = 0usize;
                let mut total_accepted = 0usize;
                let mut tree_rounds = 0usize;
                let mut tree_alt_hits = 0usize;
                let mut d_ms_sum = 0.0f64;
                let mut d_cnt = 0usize;
                let mut v_ms_sum = 0.0f64;
                let mut c_ms_sum = 0.0f64;
                let mut r_cnt = 0usize;
                let mut early_stops = 0usize;
                let mut eco = crate::mtp::EcoSpecEstimator::new(self.cfg.top_k);
                let mut b_hist = [0usize; 7];
                let mut u_sum = 0.0f64;

                while spec_out.len() < gen_len && !self.cfg.is_eos(next_tok) {
                    let rem = gen_len - spec_out.len();
                    let max_k = crate::speculate::MAX_SPEC_DRAFT.min(rem.saturating_sub(1));
                    if max_k == 0 {
                        let (nxt, _) = self.step_decode(next_tok)?;
                        spec_out.push(nxt);
                        break;
                    }

                    let mut used_mtp = false;
                    let mut mtp_aborted = false;
                    let mut tree_mode = 0u32;
                    let k_ng = drafter.propose(&empty_bank, max_k, true, &self.cfg.eos_token_ids, &mut draft_buf);
                    let plan = if k_ng > 0 {
                        crate::mtp::SpecPlan::Linear(k_ng)
                    } else {
                        let td = Instant::now();
                        // Draft 4 steps by default (unlocks B=5 @ 19.6ms = 256 t/s ceiling!), 5 when high-confidence
                        let ask_k = max_k.min(4);
                        let cands = self.mtp_draft_top2_with_early_stop(next_tok, ask_k, v_lim, 0.16, 0.66)?;
                        let d_ms = td.elapsed().as_secs_f64() * 1000.0;
                        d_ms_sum += d_ms;
                        d_cnt += 1;
                        if cands.len() < ask_k {
                            early_stops += 1;
                        }
                        let p = crate::mtp::pick_optimal_spec_plan(&cands, d_ms.min(2.8), max_k, eco.scale());
                        match p {
                            crate::mtp::SpecPlan::Abort => {
                                mtp_aborted = true;
                            }
                            crate::mtp::SpecPlan::Linear(k) => {
                                draft_buf.clear();
                                for c in &cands[..k] {
                                    draft_buf.push(c.tok1);
                                }
                                used_mtp = true;
                            }
                            crate::mtp::SpecPlan::RootSplit(d1a, d2a, d1b) => {
                                draft_buf.clear();
                                draft_buf.extend_from_slice(&[d1a, d2a, d1b]);
                                tree_mode = 1;
                                used_mtp = true;
                            }
                            crate::mtp::SpecPlan::Depth1Split(d1a, d2a, d2b) => {
                                draft_buf.clear();
                                draft_buf.extend_from_slice(&[d1a, d2a, d2b]);
                                tree_mode = 2;
                                used_mtp = true;
                            }
                        }
                        p
                    };

                    if plan == crate::mtp::SpecPlan::Abort {
                        b_hist[1] += 1;
                        let (nxt, _) = if mtp_aborted {
                            self.step_decode_after_mtp_abort(next_tok)?
                        } else {
                            self.step_decode(next_tok)?
                        };
                        spec_out.push(nxt);
                        drafter.push_token(nxt);
                        next_tok = nxt;
                        continue;
                    }

                    let k = draft_buf.len();
                    let mut batch = Vec::with_capacity(1 + k);
                    batch.push(next_tok);
                    batch.extend_from_slice(&draft_buf[..k]);
                    b_hist[batch.len().min(6)] += 1;
                    let tv = Instant::now();
                    let argmaxes = self.verify_spec_tree(&batch, tree_mode)?;
                    v_ms_sum += tv.elapsed().as_secs_f64() * 1000.0;
                    let avg_u = self.last_avg_unique_switch_experts();
                    eco.observe(batch.len(), avg_u);
                    u_sum += avg_u;
                    r_cnt += 1;

                    let mut path_slots = Vec::with_capacity(6);
                    path_slots.push(0usize);
                    let mut accepted_toks = Vec::with_capacity(5);
                    let next_after: u32;

                    if tree_mode == 0 {
                        let mut na = 0u32;
                        let mut matched_all = true;
                        for i in 0..k {
                            if argmaxes[i].0 == draft_buf[i] {
                                path_slots.push(i + 1);
                                accepted_toks.push(draft_buf[i]);
                            } else {
                                na = argmaxes[i].0;
                                matched_all = false;
                                break;
                            }
                        }
                        next_after = if matched_all { argmaxes[k].0 } else { na };
                    } else if tree_mode == 1 {
                        tree_rounds += 1;
                        // [t0, d1a, d2a, d1b]
                        if argmaxes[0].0 == draft_buf[0] {
                            path_slots.push(1);
                            accepted_toks.push(draft_buf[0]);
                            if argmaxes[1].0 == draft_buf[1] {
                                path_slots.push(2);
                                accepted_toks.push(draft_buf[1]);
                                next_after = argmaxes[2].0;
                            } else {
                                next_after = argmaxes[1].0;
                            }
                        } else if argmaxes[0].0 == draft_buf[2] {
                            tree_alt_hits += 1;
                            path_slots.push(3);
                            accepted_toks.push(draft_buf[2]);
                            next_after = argmaxes[3].0;
                        } else {
                            next_after = argmaxes[0].0;
                        }
                    } else {
                        tree_rounds += 1;
                        // tree_mode == 2: [t0, d1a, d2a, d2b]
                        if argmaxes[0].0 == draft_buf[0] {
                            path_slots.push(1);
                            accepted_toks.push(draft_buf[0]);
                            if argmaxes[1].0 == draft_buf[1] {
                                path_slots.push(2);
                                accepted_toks.push(draft_buf[1]);
                                next_after = argmaxes[2].0;
                            } else if argmaxes[1].0 == draft_buf[2] {
                                tree_alt_hits += 1;
                                path_slots.push(3);
                                accepted_toks.push(draft_buf[2]);
                                next_after = argmaxes[3].0;
                            } else {
                                next_after = argmaxes[1].0;
                            }
                        } else {
                            next_after = argmaxes[0].0;
                        }
                    }

                    let accepted = accepted_toks.len();
                    let tc = Instant::now();
                    self.commit_spec_path(batch.len(), tree_mode, &path_slots)?;
                    c_ms_sum += tc.elapsed().as_secs_f64() * 1000.0;
                    self.mtp_record_spec_path(&batch, &path_slots, used_mtp);
                    if !used_mtp {
                        drafter.record_outcome(k, accepted);
                    }

                    total_drafted += if tree_mode == 0 { k } else { 2 };
                    total_accepted += accepted;
                    let mut hit_eos = false;
                    for &t in &accepted_toks {
                        spec_out.push(t);
                        drafter.push_token(t);
                        if self.cfg.is_eos(t) {
                            hit_eos = true;
                            break;
                        }
                    }
                    if hit_eos {
                        break;
                    }
                    if spec_out.len() < gen_len {
                        spec_out.push(next_after);
                        drafter.push_token(next_after);
                    }
                    next_tok = next_after;
                }
                if pass == 1 {
                    println!(
                        "  [{}] rounds={} d={:.2}ms (n={}, early={}) v={:.2}ms c={:.2}ms tree={}/{} avg_u={:.1} eco={:.2} B={:?}",
                        encoded[idx].0,
                        r_cnt,
                        d_ms_sum / d_cnt.max(1) as f64,
                        d_cnt,
                        early_stops,
                        v_ms_sum / r_cnt.max(1) as f64,
                        c_ms_sum / r_cnt.max(1) as f64,
                        tree_alt_hits,
                        tree_rounds,
                        u_sum / r_cnt.max(1) as f64,
                        eco.scale(),
                        &b_hist[1..7],
                    );
                }

                let tps = (spec_out.len().saturating_sub(1)) as f64 / t_spec.elapsed().as_secs_f64();
                tps_runs[idx][pass] = tps;
                acc_runs[idx] = 100.0 * total_accepted as f64 / total_drafted.max(1) as f64;
                if require_exact && spec_out != base_refs[idx] {
                    exact_flags[idx] = false;
                }
            }
        }

        let prose_tps = 0.5 * (tps_runs[0][0] + tps_runs[0][1]);
        let math_tps = 0.5 * (tps_runs[1][0] + tps_runs[1][1]);
        let code_tps = 0.5 * (tps_runs[2][0] + tps_runs[2][1]);
        let json_tps = 0.5 * (tps_runs[3][0] + tps_runs[3][1]);
        let base_avg = base_tps_sum / 4.0;
        let combined = 0.25 * (prose_tps + math_tps + code_tps + json_tps);

        println!("METRIC combined_tok_s={combined:.2}");
        println!("METRIC prose_tok_s={prose_tps:.2}");
        println!("METRIC math_tok_s={math_tps:.2}");
        println!("METRIC code_tok_s={code_tps:.2}");
        println!("METRIC json_tok_s={json_tps:.2}");
        println!("METRIC base_b1_tok_s={base_avg:.2}");
        println!("METRIC prose_acc_pct={:.1}", acc_runs[0]);
        println!("METRIC math_acc_pct={:.1}", acc_runs[1]);
        println!("METRIC code_acc_pct={:.1}", acc_runs[2]);
        println!("METRIC json_acc_pct={:.1}", acc_runs[3]);

        if self.moe_budget == 0 {
            for idx in 1..4 {
                if !exact_flags[idx] {
                    return Err(format!(
                        "Accuracy gate failed: {} speculative output diverged from base B=1",
                        encoded[idx].0
                    ));
                }
            }
        } else {
            println!(
                "METRIC moe_budget={} exact_math={} exact_code={} exact_json={}",
                self.moe_budget, exact_flags[1], exact_flags[2], exact_flags[3]
            );
        }
        Ok(())
    }

    pub fn measure_persistent_split(&mut self, num_tgs: usize) -> Result<(f64, f64), String> {
        let mut l_times = Vec::with_capacity(15);
        for i in 0..18 {
            buf_slice_mut::<GridBarrier>(&self.scratch.grid_bar, 1)[0] = GridBarrier { count: 0, epoch: 0 };
            buf_slice_mut::<PersistentRunArgs>(&self.scratch.persist_args, 1)[0] = PersistentRunArgs {
                token_id: 11751,
                pos: 5,
                max_seq: self.max_seq as u32,
                num_layers: self.cfg.num_layers as u32,
                eps: self.cfg.rms_norm_eps,
                stage_mask: 0x7F,
            };
            let cb = self.ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("enc")?;
            enc.setComputePipelineState(&self.p_persistent);
            self.ctx.bind_buf(&self.scratch.persist_layers, 0, 0);
            self.ctx.bind_buf(&self.scratch.persist_scratch, 0, 1);
            self.ctx.bind_buf(&self.scratch.grid_bar, 0, 2);
            self.ctx.bind_buf(&self.scratch.persist_args, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
            enc.endEncoding();
            let t0 = Instant::now();
            self.ctx.submit_and_wait4(&cb)?;
            if i >= 3 { l_times.push(t0.elapsed().as_secs_f64() * 1000.0); }
        }
        l_times.sort_by(|a, b| a.total_cmp(b));

        let mut head_times = Vec::with_capacity(15);
        for i in 0..18 {
            let cb = self.ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("enc")?;
            self.encode_lm_head_argmax(&enc);
            enc.endEncoding();
            let t0 = Instant::now();
            self.ctx.submit_and_wait4(&cb)?;
            if i >= 3 { head_times.push(t0.elapsed().as_secs_f64() * 1000.0); }
        }
        head_times.sort_by(|a, b| a.total_cmp(b));
        Ok((l_times[l_times.len() / 2], head_times[head_times.len() / 2]))
    }

    pub fn step(&mut self, token_id: u32) -> Result<(u32, f32), String> {
        if (self.pos as usize) >= self.max_seq {
            return Err(format!("Sequence exceeded max_seq={}", self.max_seq));
        }
        buf_slice_mut::<EmbedArgs>(&self.scratch.embed_args, 1)[0] = EmbedArgs {
            token_id,
            h: HIDDEN_SIZE as u32,
        };
        buf_slice_mut::<DeltaNetArgs>(&self.scratch.dn_args, 1)[0] = DeltaNetArgs {
            ring_pos: self.pos,
            eps: self.cfg.rms_norm_eps,
        };
        buf_slice_mut::<AttnArgs>(&self.scratch.attn_args, 1)[0] = AttnArgs {
            pos: self.pos,
            max_seq: self.max_seq as u32,
            eps: self.cfg.rms_norm_eps,
        };

        let cb = self.ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;

        enc.setComputePipelineState(&self.p_embed);
        self.ctx.bind_addr(self.weights.embed_tokens.packed, 0);
        self.ctx.bind_buf(&self.scratch.hidden, 0, 1);
        self.ctx.bind_buf(&self.scratch.embed_args, 0, 2);
        enc.setArgumentTable(Some(&self.ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        self.ctx.barrier_dispatch(&enc);

        let mut dn_idx = 0usize;
        let mut fa_idx = 0usize;
        for l in 0..self.cfg.num_layers {
            self.encode_layer_attn(&enc, l, dn_idx, fa_idx, false);
            self.encode_layer_mlp(&enc, l);
            match self.weights.layers[l].attn {
                AttnWeights::Linear(_) => dn_idx += 1,
                AttnWeights::Full(_) => fa_idx += 1,
            }
        }

        self.encode_rmsnorm(&enc, self.weights.final_norm);
        self.ctx.barrier_dispatch(&enc);
        self.encode_lm_head_argmax(&enc);

        enc.endEncoding();
        self.ctx.submit_and_wait4(&cb)?;
        self.pos += 1;

        if let Some(m) = &mut self.mtp {
            if m.has_last_h {
                m.pending_sync.push((token_id, m.last_h_cpu.clone()));
            }
            m.set_last_h_from_buf(&self.scratch.hidden, 0);
        }

        let tok = buf_slice::<u32>(&self.scratch.argmax_id, 1)[0];
        let val = buf_slice::<f32>(&self.scratch.argmax_val, 1)[0];
        Ok((tok, val))
    }

    pub fn step_traced(&mut self, token_id: u32) -> Result<(u32, f32, HashMap<String, Vec<f32>>), String> {
        let mut traces: HashMap<String, Vec<f32>> = HashMap::new();
        buf_slice_mut::<EmbedArgs>(&self.scratch.embed_args, 1)[0] = EmbedArgs {
            token_id,
            h: HIDDEN_SIZE as u32,
        };
        buf_slice_mut::<DeltaNetArgs>(&self.scratch.dn_args, 1)[0] = DeltaNetArgs {
            ring_pos: self.pos,
            eps: self.cfg.rms_norm_eps,
        };
        buf_slice_mut::<AttnArgs>(&self.scratch.attn_args, 1)[0] = AttnArgs {
            pos: self.pos,
            max_seq: self.max_seq as u32,
            eps: self.cfg.rms_norm_eps,
        };

        {
            let cb = self.ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("enc failed")?;
            enc.setComputePipelineState(&self.p_embed);
            self.ctx.bind_addr(self.weights.embed_tokens.packed, 0);
            self.ctx.bind_buf(&self.scratch.hidden, 0, 1);
            self.ctx.bind_buf(&self.scratch.embed_args, 0, 2);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
            enc.endEncoding();
            self.ctx.submit_and_wait4(&cb)?;
            traces.insert("embed".into(), buf_slice::<f32>(&self.scratch.hidden, HIDDEN_SIZE).to_vec());
        }

        let mut dn_idx = 0usize;
        let mut fa_idx = 0usize;
        for l in 0..self.cfg.num_layers {
            let record_sub = l == 0 || l == 3 || l == 39;
            let cb = self.ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("enc failed")?;
            self.encode_layer_attn(&enc, l, dn_idx, fa_idx, record_sub);
            self.encode_layer_mlp(&enc, l);
            enc.endEncoding();
            self.ctx.submit_and_wait4(&cb)?;

            if record_sub {
                traces.insert(
                    format!("l{l}_attn_out"),
                    buf_slice::<f32>(&self.scratch.attn_proj_dbg, HIDDEN_SIZE).to_vec(),
                );
                traces.insert(
                    format!("l{l}_mlp_out"),
                    buf_slice::<f32>(&self.scratch.mlp_out_dbg, HIDDEN_SIZE).to_vec(),
                );
            }
            traces.insert(
                format!("l{l}_out"),
                buf_slice::<f32>(&self.scratch.hidden, HIDDEN_SIZE).to_vec(),
            );
            match self.weights.layers[l].attn {
                AttnWeights::Linear(_) => dn_idx += 1,
                AttnWeights::Full(_) => fa_idx += 1,
            }
        }

        {
            let cb = self.ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("enc failed")?;
            self.encode_rmsnorm(&enc, self.weights.final_norm);
            self.ctx.barrier_dispatch(&enc);
            self.encode_lm_head_argmax(&enc);
            enc.endEncoding();
            self.ctx.submit_and_wait4(&cb)?;
            traces.insert("final_norm".into(), buf_slice::<f32>(&self.scratch.x_norm, HIDDEN_SIZE).to_vec());
        }

        self.pos += 1;
        let tok = buf_slice::<u32>(&self.scratch.argmax_id, 1)[0];
        let val = buf_slice::<f32>(&self.scratch.argmax_val, 1)[0];
        Ok((tok, val, traces))
    }

    pub fn logits_slice(&self) -> &[f32] {
        buf_slice::<f32>(&self.scratch.logits, self.cfg.vocab_size)
    }

    #[allow(dead_code)]
    pub fn profile_stages(&mut self) -> Result<(), String> {
        self.reset_state();
        for &pid in &[760u32, 6511, 314, 9338, 369] {
            self.step(pid)?;
        }
        let n_warm = 3usize;
        let n_runs = 15usize;

        let mut measure = |label: &str, mut f: Box<dyn FnMut(&mut Qwen36Engine, &ComputeEncoder)>| -> Result<f64, String> {
            let mut times = Vec::with_capacity(n_runs);
            for i in 0..(n_warm + n_runs) {
                let cb = self.ctx.new_command_buffer4()?;
                let enc = cb.computeCommandEncoder().ok_or("enc")?;
                f(self, &enc);
                enc.endEncoding();
                let t0 = Instant::now();
                self.ctx.submit_and_wait4(&cb)?;
                if i >= n_warm {
                    times.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let med = times[times.len() / 2];
            println!("  {:<38} {:6.2} ms", label, med);
            Ok(med)
        };

        println!("\n=== Wave 1.5 Stage-by-Stage Real Qwen3.6 Breakdown (Median Wall ms) ===");
        let t_lin_in = measure("30x norm + packed fused_lin_in_proj", Box::new(|eng, enc| {
            for l in 0..eng.cfg.num_layers {
                if let AttnWeights::Linear(dn) = &eng.weights.layers[l].attn {
                    eng.encode_rmsnorm(enc, eng.weights.layers[l].input_layernorm);
                    eng.ctx.barrier_dispatch(enc);
                    enc.setComputePipelineState(&eng.p_lin_in);
                    eng.ctx.bind_addr(dn.in_proj_qkv.packed, 0);
                    eng.ctx.bind_addr(dn.in_proj_z.packed, 1);
                    eng.ctx.bind_addr(dn.in_proj_a.packed, 2);
                    eng.ctx.bind_addr(dn.in_proj_b.packed, 3);
                    eng.ctx.bind_buf(&eng.scratch.x_scaled, 0, 4);
                    eng.ctx.bind_buf(&eng.scratch.x_gsum, 0, 5);
                    eng.ctx.bind_buf(&eng.scratch.qkv, 0, 6);
                    eng.ctx.bind_buf(&eng.scratch.z, 0, 7);
                    eng.ctx.bind_buf(&eng.scratch.a_in, 0, 8);
                    eng.ctx.bind_buf(&eng.scratch.b_in, 0, 9);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(772, 1, 1), mtl_size(128, 1, 1));
                    eng.ctx.barrier_dispatch(enc);
                }
            }
        }))?;

        let t_dn = measure("30x deltanet_128tg + norm_prescale", Box::new(|eng, enc| {
            let mut di = 0;
            for l in 0..eng.cfg.num_layers {
                if let AttnWeights::Linear(dn) = &eng.weights.layers[l].attn {
                    let st = &eng.dn_states[di];
                    enc.setComputePipelineState(&eng.p_deltanet);
                    eng.ctx.bind_buf(&eng.scratch.qkv, 0, 0);
                    eng.ctx.bind_buf(&eng.scratch.a_in, 0, 1);
                    eng.ctx.bind_buf(&eng.scratch.b_in, 0, 2);
                    eng.ctx.bind_addr(dn.conv1d_w, 3);
                    eng.ctx.bind_buf(&st.conv_state, 0, 4);
                    eng.ctx.bind_addr(dn.a_log, 5);
                    eng.ctx.bind_addr(dn.dt_bias, 6);
                    eng.ctx.bind_buf(&st.rec_state, 0, 7);
                    eng.ctx.bind_buf(&eng.scratch.attn_out, 0, 8);
                    eng.ctx.bind_buf(&eng.scratch.head_sq4, 0, 9);
                    eng.ctx.bind_buf(&eng.scratch.dn_args, 0, 10);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(32, 4, 1), mtl_size(256, 1, 1));
                    eng.ctx.barrier_dispatch(enc);

                    enc.setComputePipelineState(&eng.p_dn_norm_pre);
                    eng.ctx.bind_buf(&eng.scratch.attn_out, 0, 0);
                    eng.ctx.bind_buf(&eng.scratch.head_sq4, 0, 1);
                    eng.ctx.bind_addr(dn.norm_w, 2);
                    eng.ctx.bind_buf(&eng.scratch.z, 0, 3);
                    eng.ctx.bind_buf(&eng.scratch.attn_scaled, 0, 4);
                    eng.ctx.bind_buf(&eng.scratch.attn_gsum, 0, 5);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, 1, 1), mtl_size(64, 1, 1));
                    eng.ctx.barrier_dispatch(enc);
                    di += 1;
                }
            }
        }))?;

        let t_dn_out = measure("30x packed q4_out_proj (256-TG)", Box::new(|eng, enc| {
            enc.setComputePipelineState(&eng.p_out_pre);
            for l in 0..eng.cfg.num_layers {
                if let AttnWeights::Linear(dn) = &eng.weights.layers[l].attn {
                    eng.ctx.bind_addr(dn.out_proj.packed, 0);
                    eng.ctx.bind_buf(&eng.scratch.attn_scaled, 0, 1);
                    eng.ctx.bind_buf(&eng.scratch.attn_gsum, 0, 2);
                    eng.ctx.bind_buf(&eng.scratch.hidden, 0, 3);
                    eng.ctx.bind_buf(&eng.static_args.mv_2048_4096_add, 0, 4);
                    enc.setArgumentTable(Some(&eng.ctx.arg_table));
                    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(256, 1, 1), mtl_size(128, 1, 1));
                    eng.ctx.barrier_dispatch(enc);
                }
            }
        }))?;

        let t_fa = measure("10x full_attn (fused qkv+prep+dec+o)", Box::new(|eng, enc| {
            let mut fi = 0;
            for l in 0..eng.cfg.num_layers {
                if matches!(eng.weights.layers[l].attn, AttnWeights::Full(_)) {
                    eng.encode_layer_attn(enc, l, 0, fi, false);
                    fi += 1;
                }
            }
        }))?;

        let t_router = measure("40x packed norm_q8_router + top8", Box::new(|eng, enc| {
            for l in 0..eng.cfg.num_layers {
                let lw = &eng.weights.layers[l];
                let mlp = &lw.mlp;
                enc.setComputePipelineState(&eng.p_norm_router);
                eng.ctx.bind_buf(&eng.scratch.hidden, 0, 0);
                eng.ctx.bind_addr(lw.post_attention_layernorm, 1);
                eng.ctx.bind_addr(mlp.router_p, 2);
                eng.ctx.bind_buf(&eng.scratch.x_scaled, 0, 3);
                eng.ctx.bind_buf(&eng.scratch.x_gsum, 0, 4);
                eng.ctx.bind_buf(&eng.scratch.router_logits, 0, 5);
                eng.ctx.bind_buf(&eng.scratch.shared_logit, 0, 6);
                eng.ctx.bind_buf(&eng.static_args.rms_2048, 0, 7);
                enc.setArgumentTable(Some(&eng.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(eng.cfg.num_experts / 4, 1, 1), mtl_size(128, 1, 1));
                eng.ctx.barrier_dispatch(enc);

                enc.setComputePipelineState(&eng.p_route);
                eng.ctx.bind_buf(&eng.scratch.router_logits, 0, 0);
                eng.ctx.bind_buf(&eng.scratch.shared_logit, 0, 1);
                eng.ctx.bind_buf(&eng.scratch.top_ids, 0, 2);
                eng.ctx.bind_buf(&eng.scratch.top_weights, 0, 3);
                enc.setArgumentTable(Some(&eng.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
                eng.ctx.barrier_dispatch(enc);
            }
        }))?;

        let t_moe_gu = measure("40x packed moe9_gate_up (1152-TG)", Box::new(|eng, enc| {
            enc.setComputePipelineState(&eng.p_moe_gu);
            for l in 0..eng.cfg.num_layers {
                let mlp = &eng.weights.layers[l].mlp;
                eng.ctx.bind_addr(mlp.switch_gate_up.packed, 0);
                eng.ctx.bind_addr(mlp.shared_gate_up.packed, 1);
                eng.ctx.bind_buf(&eng.scratch.x_scaled, 0, 2);
                eng.ctx.bind_buf(&eng.scratch.x_gsum, 0, 3);
                eng.ctx.bind_buf(&eng.scratch.top_ids, 0, 4);
                eng.ctx.bind_buf(&eng.scratch.inter, 0, 5);
                eng.ctx.bind_buf(&eng.static_args.moe_2048_512, 0, 6);
                enc.setArgumentTable(Some(&eng.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(MOE_INTER / 4, eng.cfg.num_slots, 1), mtl_size(128, 1, 1));
                eng.ctx.barrier_dispatch(enc);
            }
        }))?;

        let t_moe_dn = measure("40x packed moe9_down_add (256-TG)", Box::new(|eng, enc| {
            enc.setComputePipelineState(&eng.p_moe_dn);
            for l in 0..eng.cfg.num_layers {
                let mlp = &eng.weights.layers[l].mlp;
                eng.ctx.bind_addr(mlp.switch_down.packed, 0);
                eng.ctx.bind_addr(mlp.shared_down.packed, 1);
                eng.ctx.bind_buf(&eng.scratch.inter, 0, 2);
                eng.ctx.bind_buf(&eng.scratch.top_ids, 0, 3);
                eng.ctx.bind_buf(&eng.scratch.top_weights, 0, 4);
                eng.ctx.bind_buf(&eng.scratch.hidden, 0, 5);
                eng.ctx.bind_buf(&eng.scratch.mlp_out_dbg, 0, 6);
                eng.ctx.bind_buf(&eng.static_args.moe_2048_512, 0, 7);
                enc.setArgumentTable(Some(&eng.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(HIDDEN_SIZE / 8, 1, 1), mtl_size(128, 1, 1));
                eng.ctx.barrier_dispatch(enc);
            }
        }))?;

        let t_lm = measure("1x final_norm + fused lm_head+argmax", Box::new(|eng, enc| {
            eng.encode_rmsnorm(enc, eng.weights.final_norm);
            eng.ctx.barrier_dispatch(enc);
            eng.encode_lm_head_argmax(enc);
        }))?;

        let sum = t_lin_in + t_dn + t_dn_out + t_fa + t_router + t_moe_gu + t_moe_dn + t_lm;
        println!("  {:<38} {:6.2} ms (sum of parts)", "TOTAL", sum);
        Ok(())
    }

    pub fn xray_persistent_and_spec(&mut self, num_tgs: usize) -> Result<(), String> {
        self.reset_state();
        for &pid in &[760u32, 6511, 314, 9338, 369] {
            self.step_persistent_tgs(pid, num_tgs)?;
        }

        let measure_p = |eng: &mut Qwen36Engine, mask: u32| -> Result<f64, String> {
            let mut ts = Vec::with_capacity(12);
            for i in 0..15 {
                buf_slice_mut::<GridBarrier>(&eng.scratch.grid_bar, 1)[0] = GridBarrier { count: 0, epoch: 0 };
                buf_slice_mut::<PersistentRunArgs>(&eng.scratch.persist_args, 1)[0] = PersistentRunArgs {
                    token_id: 11751,
                    pos: 5,
                    max_seq: eng.max_seq as u32,
                    num_layers: eng.cfg.num_layers as u32,
                    eps: eng.cfg.rms_norm_eps,
                    stage_mask: mask,
                };
                let cb = eng.ctx.new_command_buffer4()?;
                let enc = cb.computeCommandEncoder().ok_or("enc")?;
                enc.setComputePipelineState(&eng.p_persistent);
                eng.ctx.bind_buf(&eng.scratch.persist_layers, 0, 0);
                eng.ctx.bind_buf(&eng.scratch.persist_scratch, 0, 1);
                eng.ctx.bind_buf(&eng.scratch.grid_bar, 0, 2);
                eng.ctx.bind_buf(&eng.scratch.persist_args, 0, 3);
                enc.setArgumentTable(Some(&eng.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
                enc.endEncoding();
                let t0 = Instant::now();
                eng.ctx.submit_and_wait4(&cb)?;
                if i >= 3 { ts.push(t0.elapsed().as_secs_f64() * 1000.0); }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            Ok(ts[ts.len() / 2])
        };

        println!("\n=== B=1 Persistent 40L X-Ray ({num_tgs} TGs) ===");
        let t_bar = measure_p(self, 0x00)?;
        let t_a   = measure_p(self, 0x01)?;
        let t_ab  = measure_p(self, 0x03)?;
        let t_abc = measure_p(self, 0x07)?;
        let t_abcd = measure_p(self, 0x0F)?;
        let t_abcde = measure_p(self, 0x1F)?;
        let t_abcdef = measure_p(self, 0x3F)?;
        let t_all = measure_p(self, 0x7F)?;
        let (_, t_lm) = self.measure_persistent_split(num_tgs)?;
        println!("  Barriers only (241): {:6.2} ms", t_bar);
        println!("  + Stage A in_proj:   {:6.2} ms  (531 MB => {:5.1} GB/s)", t_a - t_bar, 531.0 / (t_a - t_bar).max(0.01));
        println!("  + Stage B DN + FA:   {:6.2} ms  (126 MB => {:5.1} GB/s)", t_ab - t_a, 126.0 / (t_ab - t_a).max(0.01));
        println!("  + Stage C out_proj:  {:6.2} ms  (189 MB => {:5.1} GB/s)", t_abc - t_ab, 189.0 / (t_abc - t_ab).max(0.01));
        println!("  + Stage D router:    {:6.2} ms  ( 22 MB => {:5.1} GB/s)", t_abcd - t_abc, 22.0 / (t_abcd - t_abc).max(0.01));
        println!("  + Stage E top8:      {:6.2} ms", t_abcde - t_abcd);
        println!("  + Stage F MoE g+u:   {:6.2} ms  (425 MB => {:5.1} GB/s)", t_abcdef - t_abcde, 425.0 / (t_abcdef - t_abcde).max(0.01));
        println!("  + Stage G MoE down:  {:6.2} ms  (212 MB => {:5.1} GB/s)", t_all - t_abcdef, 212.0 / (t_all - t_abcdef).max(0.01));
        println!("  40L Persistent SUM:  {:6.2} ms  | lm_head+argmax (0-TG-SRAM 1024-TG): {:5.2} ms (286 MB => {:5.1} GB/s)", t_all, t_lm, 286.0 / t_lm.max(0.01));
        println!("  TOTAL B=1:           {:6.2} ms  => {:5.1} tok/s", t_all + t_lm, 1000.0 / (t_all + t_lm));

        // Now B=4 Speculative Verifier X-Ray!
        let batch = [760u32, 6511, 314, 9338];
        buf_slice_mut::<u32>(&self.spec_scratch.token_ids, 4).copy_from_slice(&batch);
        let measure_s = |eng: &mut Qwen36Engine, mask: u32| -> Result<f64, String> {
            let mut ts = Vec::with_capacity(10);
            for i in 0..13 {
                buf_slice_mut::<GridBarrier>(&eng.scratch.grid_bar, 1)[0] = GridBarrier { count: 0, epoch: 0 };
                buf_slice_mut::<SpecRunArgs>(&eng.spec_scratch.run_args, 1)[0] = SpecRunArgs {
                    b: 4,
                    start_pos: 5,
                    max_seq: eng.max_seq as u32,
                    num_layers: eng.cfg.num_layers as u32,
                    eps: eng.cfg.rms_norm_eps,
                    stage_mask: mask,
                    tree_mode: 0,
                    moe_budget: 0,
                };
                let cb = eng.ctx.new_command_buffer4()?;
                let enc = cb.computeCommandEncoder().ok_or("enc")?;
                enc.setComputePipelineState(&eng.spec_pipe.verify);
                eng.ctx.bind_buf(&eng.spec_scratch.layers_desc, 0, 0);
                eng.ctx.bind_buf(&eng.spec_scratch.scratch_desc, 0, 1);
                eng.ctx.bind_buf(&eng.scratch.grid_bar, 0, 2);
                eng.ctx.bind_buf(&eng.spec_scratch.run_args, 0, 3);
                enc.setArgumentTable(Some(&eng.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
                enc.endEncoding();
                let t0 = Instant::now();
                eng.ctx.submit_and_wait4(&cb)?;
                if i >= 3 { ts.push(t0.elapsed().as_secs_f64() * 1000.0); }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            Ok(ts[ts.len() / 2])
        };

        // Prime router_logits & s_exp with 1 full pass first
        let _ = measure_s(self, 0xFF)?;
        let s_bar = measure_s(self, 0x00)?;
        let s_a   = measure_s(self, 0x01)?;
        let s_ab  = measure_s(self, 0x03)?;
        let s_abc = measure_s(self, 0x07)?;
        let s_abcd = measure_s(self, 0x0F)?;
        let s_abcde = measure_s(self, 0x1F)?;
        let s_abcdef = measure_s(self, 0x3F)?;
        let s_abcdefg = measure_s(self, 0x7F)?;
        let s_all = measure_s(self, 0xFF)?;

        // Measure B=4 lm_head + argmax
        buf_slice_mut::<SpecLmHeadArgs>(&self.spec_scratch.lm_args, 1)[0] = SpecLmHeadArgs { vocab_size: self.cfg.vocab_size as u32, b: 4 };
        let mut lm4_ts = Vec::with_capacity(10);
        for i in 0..13 {
            let cb = self.ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("enc")?;
            enc.setComputePipelineState(&self.spec_pipe.lm_head);
            self.ctx.bind_addr(self.weights.lm_head.packed, 0);
            self.ctx.bind_buf(&self.spec_scratch.final_scaled, 0, 1);
            self.ctx.bind_buf(&self.spec_scratch.final_gsum, 0, 2);
            self.ctx.bind_buf(&self.spec_scratch.logits, 0, 3);
            self.ctx.bind_buf(&self.spec_scratch.lm_args, 0, 4);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size((self.cfg.vocab_size + 7) / 8, 1, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);
            enc.setComputePipelineState(&self.spec_pipe.argmax_part);
            self.ctx.bind_buf(&self.spec_scratch.logits, 0, 0);
            self.ctx.bind_buf(&self.spec_scratch.argmax_part_val, 0, 1);
            self.ctx.bind_buf(&self.spec_scratch.argmax_part_idx, 0, 2);
            self.ctx.bind_buf(&self.spec_scratch.lm_args, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, 4, 1), mtl_size(256, 1, 1));
            self.ctx.barrier_dispatch(&enc);
            enc.setComputePipelineState(&self.spec_pipe.argmax_final);
            self.ctx.bind_buf(&self.spec_scratch.argmax_part_val, 0, 0);
            self.ctx.bind_buf(&self.spec_scratch.argmax_part_idx, 0, 1);
            self.ctx.bind_buf(&self.spec_scratch.argmax_id, 0, 2);
            self.ctx.bind_buf(&self.spec_scratch.argmax_val, 0, 3);
            enc.setArgumentTable(Some(&self.ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 4, 1), mtl_size(64, 1, 1));
            enc.endEncoding();
            let t0 = Instant::now();
            self.ctx.submit_and_wait4(&cb)?;
            if i >= 3 { lm4_ts.push(t0.elapsed().as_secs_f64() * 1000.0); }
        }
        lm4_ts.sort_by(|a, b| a.total_cmp(b));
        let s_lm4 = lm4_ts[lm4_ts.len() / 2];

        println!("\n=== B=4 Speculative 40L X-Ray ({num_tgs} TGs) ===");
        println!("  Barriers only (281): {:6.2} ms", s_bar);
        println!("  + Stage A in_proj:   {:6.2} ms  (531 MB => {:5.1} GB/s)", s_a - s_bar, 531.0 / (s_a - s_bar).max(0.01));
        println!("  + Stage B DN + FA:   {:6.2} ms", s_ab - s_a);
        println!("  + Stage C out_proj:  {:6.2} ms  (189 MB => {:5.1} GB/s)", s_abc - s_ab, 189.0 / (s_abc - s_ab).max(0.01));
        println!("  + Stage D router:    {:6.2} ms", s_abcd - s_abc);
        println!("  + Stage E top8+dedup:{:6.2} ms", s_abcde - s_abcd);
        println!("  + Stage F MoE g+u:   {:6.2} ms", s_abcdef - s_abcde);
        println!("  + Stage G MoE down:  {:6.2} ms", s_abcdefg - s_abcdef);
        println!("  + Stage H red+norm:  {:6.2} ms", s_all - s_abcdefg);
        println!("  40L Spec SUM:        {:6.2} ms  | B=4 lm_head+argmax: {:5.2} ms", s_all, s_lm4);
        println!("  TOTAL B=4:           {:6.2} ms  => {:5.1} tok/s max", s_all + s_lm4, 4000.0 / (s_all + s_lm4));

        // B=6 Speculative Verifier X-Ray!
        let batch6 = [760u32, 6511, 314, 9338, 369, 11751];
        buf_slice_mut::<u32>(&self.spec_scratch.token_ids, 6).copy_from_slice(&batch6);
        let measure_s6 = |eng: &mut Qwen36Engine, mask: u32, budget: u32| -> Result<f64, String> {
            let mut ts = Vec::with_capacity(10);
            for i in 0..13 {
                buf_slice_mut::<u32>(&eng.spec_scratch.exp_meta, 256)[255] = 0;
                buf_slice_mut::<GridBarrier>(&eng.scratch.grid_bar, 1)[0] = GridBarrier { count: 0, epoch: 0 };
                buf_slice_mut::<SpecRunArgs>(&eng.spec_scratch.run_args, 1)[0] = SpecRunArgs {
                    b: 6,
                    start_pos: 5,
                    max_seq: eng.max_seq as u32,
                    num_layers: eng.cfg.num_layers as u32,
                    eps: eng.cfg.rms_norm_eps,
                    stage_mask: mask,
                    tree_mode: 0,
                    moe_budget: budget,
                };
                let cb = eng.ctx.new_command_buffer4()?;
                let enc = cb.computeCommandEncoder().ok_or("enc")?;
                enc.setComputePipelineState(if budget != 0 { &eng.spec_pipe.verify_b6_budget } else { &eng.spec_pipe.verify_b6 });
                eng.ctx.bind_buf(&eng.spec_scratch.layers_desc, 0, 0);
                eng.ctx.bind_buf(&eng.spec_scratch.scratch_desc, 0, 1);
                eng.ctx.bind_buf(&eng.scratch.grid_bar, 0, 2);
                eng.ctx.bind_buf(&eng.spec_scratch.run_args, 0, 3);
                enc.setArgumentTable(Some(&eng.ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
                enc.endEncoding();
                let t0 = Instant::now();
                eng.ctx.submit_and_wait4(&cb)?;
                if i >= 3 { ts.push(t0.elapsed().as_secs_f64() * 1000.0); }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            Ok(ts[ts.len() / 2])
        };
        let _ = measure_s6(self, 0xFF, 0)?;
        let s6_bar = measure_s6(self, 0x00, 0)?;
        let s6_a = measure_s6(self, 0x01, 0)?;
        let s6_ab = measure_s6(self, 0x03, 0)?;
        let s6_abc = measure_s6(self, 0x07, 0)?;
        let s6_abcd = measure_s6(self, 0x0F, 0)?;
        let s6_abcde = measure_s6(self, 0x1F, 0)?;
        let s6_abcdef = measure_s6(self, 0x3F, 0)?;
        let s6_abcdefg = measure_s6(self, 0x7F, 0)?;
        let s6_all = measure_s6(self, 0xFF, 0)?;
        let s6_b16 = measure_s6(self, 0xFF, 16)?;
        let s6_b14 = measure_s6(self, 0xFF, 14)?;
        println!("\n=== B=6 Speculative 40L X-Ray ({num_tgs} TGs) ===");
        println!("  Barriers only (281): {:6.2} ms", s6_bar);
        println!("  + Stage A in_proj:   {:6.2} ms", s6_a - s6_bar);
        println!("  + Stage B DN + FA:   {:6.2} ms", s6_ab - s6_a);
        println!("  + Stage C out_proj:  {:6.2} ms", s6_abc - s6_ab);
        println!("  + Stage D router:    {:6.2} ms", s6_abcd - s6_abc);
        println!("  + Stage E top8+dedup:{:6.2} ms", s6_abcde - s6_abcd);
        println!("  + Stage F MoE g+u:   {:6.2} ms", s6_abcdef - s6_abcde);
        println!("  + Stage G MoE down:  {:6.2} ms", s6_abcdefg - s6_abcdef);
        println!("  + Stage H red+norm:  {:6.2} ms", s6_all - s6_abcdefg);
        println!("  40L B=6 SUM:         {:6.2} ms  | budget=16: {:5.2} ms | budget=14: {:5.2} ms", s6_all, s6_b16, s6_b14);
        Ok(())
    }
}

#[derive(Deserialize)]
struct MlxRefTensor {
    offset: usize,
    len: usize,
}

#[derive(Deserialize)]
struct MlxRefStep {
    step: usize,
    #[allow(dead_code)]
    input_tok: u32,
    pred_tok: u32,
    pred_text: String,
    top5: Vec<(u32, f64)>,
}

#[derive(Deserialize)]
struct MlxRefMeta {
    prompt: String,
    prompt_ids: Vec<u32>,
    steps: Vec<MlxRefStep>,
    tensors: HashMap<String, MlxRefTensor>,
    s0_top64_ids: Vec<usize>,
    s4_top64_ids: Vec<usize>,
    generated_ids: Vec<u32>,
    generated_text: String,
}

#[derive(Serialize)]
pub struct LayerParity {
    pub name: String,
    pub cosine_sim: f64,
    pub max_abs_err: f64,
    pub mean_abs_err: f64,
}

#[derive(Serialize)]
pub struct Phase1Report {
    pub device_name: String,
    pub weight_bytes: u64,
    pub load_seconds: f64,
    pub prompt: String,
    pub mlx_generated_ids: Vec<u32>,
    pub sinter_generated_ids: Vec<u32>,
    pub exact_token_match: bool,
    pub all_9_steps_exact_argmax: bool,
    pub s0_layer_parity: Vec<LayerParity>,
    pub s4_layer_parity: Vec<LayerParity>,
    pub s0_top64_logit_cos: f64,
    pub s4_top64_logit_cos: f64,
    pub tg64_ms_per_tok: f64,
    pub tg64_tok_s: f64,
    pub tg128_ms_per_tok: f64,
    pub tg128_tok_s: f64,
}

fn compare_vecs(got: &[f32], expected: &[f32]) -> (f64, f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_e = 0.0f64;
    let mut sum_e = 0.0f64;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        let af = a as f64;
        let bf = b as f64;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
        let e = (af - bf).abs();
        if e > max_e {
            max_e = e;
        }
        sum_e += e;
    }
    let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);
    (cos, max_e, sum_e / (got.len().max(1) as f64))
}

fn read_ref_tensor(bin: &[u8], info: &MlxRefTensor) -> Vec<f32> {
    let slice = &bin[info.offset..info.offset + info.len * 4];
    let mut out = Vec::with_capacity(info.len);
    for ch in slice.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    out
}

pub fn run_phase1_verify_and_bench(model_dir: &Path, ref_dir: &Path) -> Result<Phase1Report, String> {
    let meta_text = std::fs::read_to_string(ref_dir.join("mlx_ref.json"))
        .map_err(|e| format!("Failed reading mlx_ref.json: {e}"))?;
    let meta: MlxRefMeta = serde_json::from_str(&meta_text)
        .map_err(|e| format!("Failed parsing mlx_ref.json: {e}"))?;
    let ref_bin = std::fs::read(ref_dir.join("mlx_ref.bin"))
        .map_err(|e| format!("Failed reading mlx_ref.bin: {e}"))?;

    println!("Loading Qwen3.6-35B-A3B-4bit from {} ...", model_dir.display());
    let mut engine = Qwen36Engine::load(model_dir, 512)?;
    let summary = engine.ctx.summary();
    println!(
        "Loaded {:.3} GB in {:.2}s ({:.1} GB/s) on {} ({} GPU cores -> {}/{} persistent TGs)",
        engine.weights.total_weight_bytes as f64 / 1e9,
        engine.weights.load_seconds,
        (engine.weights.total_weight_bytes as f64 / 1e9) / engine.weights.load_seconds,
        summary.name,
        engine.ctx.gpu_cores,
        engine.ctx.persistent_tgs,
        engine.ctx.mtp_persistent_tgs
    );

    let check_names = [
        "embed",
        "l0_attn_out",
        "l0_mlp_out",
        "l0_out",
        "l1_out",
        "l2_out",
        "l3_attn_out",
        "l3_mlp_out",
        "l3_out",
        "l19_out",
        "l39_attn_out",
        "l39_mlp_out",
        "l39_out",
        "final_norm",
    ];

    let mut s0_layer_parity = Vec::new();
    let mut s4_layer_parity = Vec::new();
    let mut s0_top64_logit_cos = 0.0;
    let mut s4_top64_logit_cos = 0.0;
    let mut sinter_generated_ids = Vec::new();
    let mut all_9_exact = true;

    println!("\n=== Layer-by-Layer & Token Parity vs MLX ({:?}) ===", meta.prompt);
    let mut cur_tok = meta.prompt_ids[0];
    for step_info in &meta.steps {
        let s = step_info.step;
        let is_traced = s == 0 || s == meta.prompt_ids.len() - 1;
        let (pred_tok, top_logit) = if is_traced {
            let (tok, val, traces) = engine.step_traced(cur_tok)?;
            let prefix = format!("s{s}_");
            let dst = if s == 0 { &mut s0_layer_parity } else { &mut s4_layer_parity };
            println!("\n[Step {s} Layer Parity (in_tok={cur_tok})]");
            for &cname in &check_names {
                let ref_key = format!("{prefix}{cname}");
                if let (Some(got), Some(rinfo)) = (traces.get(cname), meta.tensors.get(&ref_key)) {
                    let expected = read_ref_tensor(&ref_bin, rinfo);
                    let (cos, max_e, mean_e) = compare_vecs(got, &expected);
                    println!(
                        "  {:<14} cos={:.6} max_err={:.4e} mean_err={:.4e}",
                        cname, cos, max_e, mean_e
                    );
                    dst.push(LayerParity {
                        name: cname.into(),
                        cosine_sim: cos,
                        max_abs_err: max_e,
                        mean_abs_err: mean_e,
                    });
                }
            }
            let top_ids = if s == 0 { &meta.s0_top64_ids } else { &meta.s4_top64_ids };
            let logits = engine.logits_slice();
            let got_top64: Vec<f32> = top_ids.iter().map(|&id| logits[id]).collect();
            let ref_top64 = read_ref_tensor(&ref_bin, &meta.tensors[&format!("{prefix}logits_top64")]);
            let (lcos, lmax, lmean) = compare_vecs(&got_top64, &ref_top64);
            println!("  top64_logits   cos={:.6} max_err={:.4e} mean_err={:.4e}", lcos, lmax, lmean);
            if s == 0 {
                s0_top64_logit_cos = lcos;
            } else {
                s4_top64_logit_cos = lcos;
            }
            (tok, val)
        } else {
            engine.step(cur_tok)?
        };

        let matched = pred_tok == step_info.pred_tok;
        if !matched {
            all_9_exact = false;
        }
        println!(
            "  step {:2}: in={:6} | sinter={:6} ({:7.4}) | mlx={:6} ({:7.4}, {:?}) | match={}",
            s, cur_tok, pred_tok, top_logit, step_info.pred_tok, step_info.top5[0].1, step_info.pred_text, matched
        );

        if s + 1 < meta.prompt_ids.len() {
            cur_tok = meta.prompt_ids[s + 1];
        } else {
            sinter_generated_ids.push(pred_tok);
            cur_tok = pred_tok;
        }
    }

    let exact_token_match = sinter_generated_ids == meta.generated_ids;
    println!(
        "\nToken Parity: exact_continuation={} (all_9_steps={}) | MLX {:?} => ids {:?} vs Sinter {:?}",
        exact_token_match, all_9_exact, meta.generated_text, meta.generated_ids, sinter_generated_ids
    );

    // Verify Phase 2 Persistent 40-Layer Megakernel (4 dispatches/token) across all 9 MLX steps!
    println!("\n=== Phase 2 Persistent 40-Layer Megakernel (4 Dispatches/Token) Parity & Speed ===");
    engine.reset_state();
    let mut p_tok = meta.prompt_ids[0];
    let mut p_gen = Vec::new();
    let mut p_all_9 = true;
    let auto_tgs = engine.ctx.persistent_tgs;
    for step_info in &meta.steps {
        let s = step_info.step;
        let (pred, logit) = engine.step_persistent_tgs(p_tok, auto_tgs)?;
        let ok = pred == step_info.pred_tok;
        if !ok { p_all_9 = false; }
        println!(
            "  persist step {:2}: in={:6} | sinter={:6} ({:7.4}) | mlx={:6} ({:7.4}, {:?}) | match={}",
            s, p_tok, pred, logit, step_info.pred_tok, step_info.top5[0].1, step_info.pred_text, ok
        );
        if s + 1 < meta.prompt_ids.len() {
            p_tok = meta.prompt_ids[s + 1];
        } else {
            p_gen.push(pred);
            p_tok = pred;
        }
    }
    println!(
        "Persistent Megakernel Parity: exact_continuation={} (all_9={}) | ids {:?}",
        p_gen == meta.generated_ids, p_all_9, p_gen
    );
    if !p_all_9 || p_gen != meta.generated_ids {
        return Err("Wave 2D persistent megakernel failed 9-step exact parity against MLX!".into());
    }

    let mut sweep_candidates: Vec<usize> = vec![
        ((auto_tgs * 3 / 4) & !1).max(16),
        ((auto_tgs * 7 / 8) & !1).max(16),
        auto_tgs.saturating_sub(4).max(16),
        auto_tgs,
    ];
    sweep_candidates.sort();
    sweep_candidates.dedup();
    let mut best_tgs = auto_tgs;
    let mut best_ms = f64::INFINITY;
    for &ntgs in &sweep_candidates {
        engine.reset_state();
        let mut tok = meta.prompt_ids[0];
        for &pid in &meta.prompt_ids {
            let (next, _) = engine.step_persistent_tgs(pid, ntgs)?;
            tok = next;
        }
        let ts = Instant::now();
        for _ in 0..32 {
            let (next, _) = engine.step_persistent_tgs(tok, ntgs)?;
            tok = next;
        }
        let ms = ts.elapsed().as_secs_f64() * 1000.0 / 32.0;
        println!("  PERSIST-256 sweep {:3} TGs x 256 thr: {:6.2} ms/tok => {:5.1} tok/s", ntgs, ms, 1000.0 / ms);
        if ms < best_ms {
            best_ms = ms;
            best_tgs = ntgs;
        }
    }

    let (t_layers, t_head) = engine.measure_persistent_split(best_tgs)?;
    println!(
        "  PERSIST-256 ({best_tgs} TGs) split: 40L megakernel={:.2} ms | lm_head+argmax={:.2} ms",
        t_layers, t_head
    );

    // Benchmark winner on tg64 and tg128!
    engine.reset_state();
    let mut tok = meta.prompt_ids[0];
    for &pid in &meta.prompt_ids {
        let (next, _) = engine.step_persistent_tgs(pid, best_tgs)?;
        tok = next;
    }

    let t64 = Instant::now();
    for _ in 0..64 {
        let (next, _) = engine.step_persistent_tgs(tok, best_tgs)?;
        tok = next;
    }
    let dt64_ms = t64.elapsed().as_secs_f64() * 1000.0;
    let tg64_ms_per_tok = dt64_ms / 64.0;
    let tg64_tok_s = 64_000.0 / dt64_ms;
    println!("  PERSIST-256 ({best_tgs} TGs) tg64:  {:.2} ms/tok => {:.1} tok/s (total {:.1} ms)", tg64_ms_per_tok, tg64_tok_s, dt64_ms);

    engine.reset_state();
    for &pid in &meta.prompt_ids {
        let (next, _) = engine.step_persistent_tgs(pid, best_tgs)?;
        tok = next;
    }
    let t128 = Instant::now();
    for _ in 0..128 {
        let (next, _) = engine.step_persistent_tgs(tok, best_tgs)?;
        tok = next;
    }
    let dt128_ms = t128.elapsed().as_secs_f64() * 1000.0;
    let tg128_ms_per_tok = dt128_ms / 128.0;
    let tg128_tok_s = 128_000.0 / dt128_ms;
    println!("  PERSIST-256 ({best_tgs} TGs) tg128: {:.2} ms/tok => {:.1} tok/s (total {:.1} ms)", tg128_ms_per_tok, tg128_tok_s, dt128_ms);

    // Phase 3 Batched Prefill Parity & pp512 Speed Test!
    println!("\n=== Phase 3 Batched Metal 4 Prefill Parity & pp512 Speed ===");
    engine.reset_state();
    let (pf_first, pf_logit) = engine.prefill_tokens(&meta.prompt_ids, true)?;
    let mut pf_gen = vec![pf_first];
    let mut cur = pf_first;
    for _ in 1..meta.generated_ids.len() {
        let (next, _) = engine.step_decode(cur)?;
        pf_gen.push(next);
        cur = next;
    }
    let pf_exact = pf_gen == meta.generated_ids;
    println!(
        "  Batched Prefill (5-tok prompt -> 5-tok decode): first={} ({:.4}) | ids {:?} vs MLX {:?} | match={}",
        pf_first, pf_logit, pf_gen, meta.generated_ids, pf_exact
    );
    if !pf_exact {
        return Err(format!("Batched prefill parity mismatch! got {:?} vs {:?}", pf_gen, meta.generated_ids));
    }

    // Verify prefix snapshot + restore produces exact same continuation!
    engine.reset_state();
    engine.prefill_tokens(&meta.prompt_ids[..meta.prompt_ids.len() - 1], false)?;
    let snap = engine.snapshot_state(meta.prompt_ids[..meta.prompt_ids.len() - 1].to_vec())?;
    engine.reset_state();
    let t_restore = Instant::now();
    engine.restore_state(&snap);
    let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
    let &last_prompt = meta
        .prompt_ids
        .last()
        .ok_or_else(|| "empty prompt_ids in prefix snapshot restore test".to_string())?;
    let (s_first, _) = engine.step_decode(last_prompt)?;
    if s_first != meta.generated_ids[0] {
        return Err(format!("Prefix snapshot restore mismatch! got {} vs {}", s_first, meta.generated_ids[0]));
    }
    println!(
        "  Prefix Cache Snapshot/Restore: {:.2} ms ({:.1} MB) -> exact first token {} (match=true)",
        restore_ms,
        snap.approx_bytes() as f64 / 1e6,
        s_first
    );

    // Benchmark pp512 (8 chunks x 64 tokens)!
    let dummy_512: Vec<u32> = (0..512).map(|i| meta.prompt_ids[i % meta.prompt_ids.len()]).collect();
    engine.reset_state();
    let _ = engine.prefill_tokens(&dummy_512[..64], false)?; // warmup
    engine.reset_state();
    let t_pp = Instant::now();
    let _ = engine.prefill_tokens(&dummy_512, true)?;
    let pp512_ms = t_pp.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  BATCHED PREFILL pp512 (chunk={}): {:.1} ms => {:.1} tok/s",
        MAX_PREFILL_CHUNK,
        pp512_ms,
        512_000.0 / pp512_ms
    );

    // Phase 4 Speculative Verification Parity (Full Accept + Partial Rollback) & Latency Sweep!
    println!("\n=== Phase 4 Speculative Verification (B = 2..4) Parity, Rollback & Speed ===");
    // 1) Full-accept 4-token prompt verify in ONE pass: feed prompt[0..4] -> verify all 4 match MLX steps 0..3!
    engine.reset_state();
    let spec_p = engine.verify_spec_batch(&meta.prompt_ids[0..4])?;
    let spec_p_ids: Vec<u32> = spec_p.iter().map(|&(id, _)| id).collect();
    let exp_p_ids: Vec<u32> = meta.steps[0..4].iter().map(|s| s.pred_tok).collect();
    let full_p_match = spec_p_ids == exp_p_ids;
    println!(
        "  Spec B=4 Full Prompt Verify: got {:?} vs MLX {:?} | match={}",
        spec_p_ids, exp_p_ids, full_p_match
    );
    if !full_p_match {
        return Err(format!("Spec B=4 full prompt parity mismatch: {:?} vs {:?}", spec_p_ids, exp_p_ids));
    }
    // Commit all 4 (0.00 ms pointer swap!), step prompt[4] -> 11751, then verify 4-token continuation matches MLX exact!
    engine.commit_spec_batch(4, 4)?;
    let (p4_tok, _) = engine.step_decode(meta.prompt_ids[4])?;
    if p4_tok != meta.generated_ids[0] {
        return Err(format!("Spec post-swap prompt[4] mismatch: {} vs {}", p4_tok, meta.generated_ids[0]));
    }
    let spec_gen_in = [meta.generated_ids[0], meta.generated_ids[1], meta.generated_ids[2], meta.generated_ids[3]];
    let spec_g = engine.verify_spec_batch(&spec_gen_in)?;
    let spec_g_ids: Vec<u32> = spec_g.iter().map(|&(id, _)| id).collect();
    let full_g_match = spec_g_ids == meta.generated_ids[1..5];
    println!(
        "  Spec B=4 Post-Swap Continuation: got {:?} vs MLX {:?} | match={}",
        spec_g_ids, &meta.generated_ids[1..5], full_g_match
    );
    if !full_g_match {
        return Err(format!("Spec B=4 post-swap parity mismatch: {:?} vs {:?}", spec_g_ids, &meta.generated_ids[1..5]));
    }

    // 2) Partial-accept rollback test: verify [11751, 11, 99999, 88888] after prompt, accept ONLY 2,
    //    run deltanet_commit_all30 rollback, and verify subsequent decode still produces exact [264, 3177, 34756]!
    engine.reset_state();
    engine.prefill_tokens(&meta.prompt_ids, false)?;
    let bad_draft = [meta.generated_ids[0], meta.generated_ids[1], 99_999u32, 88_888u32];
    let bad_res = engine.verify_spec_batch(&bad_draft)?;
    let t_commit = Instant::now();
    engine.commit_spec_batch(4, 2)?;
    let commit_ms = t_commit.elapsed().as_secs_f64() * 1000.0;
    let first_after = bad_res[1].0;
    let (tok_after_2, _) = engine.step_decode(first_after)?;
    let (tok_after_3, _) = engine.step_decode(tok_after_2)?;
    let rb_ids = vec![bad_res[0].0, first_after, tok_after_2, tok_after_3];
    let rb_match = rb_ids == meta.generated_ids[1..5];
    println!(
        "  Spec Partial-Accept Rollback (2/4 -> commit {:.2} ms): got {:?} vs MLX {:?} | match={}",
        commit_ms, rb_ids, &meta.generated_ids[1..5], rb_match
    );
    if !rb_match {
        return Err(format!("Spec partial rollback parity mismatch: {:?} vs {:?}", rb_ids, &meta.generated_ids[1..5]));
    }

    // 2B) Bit-exact Speculative Tree Verification Tests (Mode 1 Root-Split & Mode 2 Depth-1-Split alt branches!)
    {
        // Mode 1 Root-Split: [gen[0], FAKE, FAKE, gen[1]] -> alt branch slot 3 MUST predict exact gen[2],
        // and commit_spec_path(&[0, 3]) + subsequent decodes MUST produce exact [gen[1], gen[2], gen[3], gen[4]]!
        engine.reset_state();
        engine.prefill_tokens(&meta.prompt_ids, false)?;
        let t1_batch = [meta.generated_ids[0], 99_999u32, 88_888u32, meta.generated_ids[1]];
        let t1_res = engine.verify_spec_tree(&t1_batch, 1)?;
        engine.commit_spec_path(4, 1, &[0, 3])?;
        let (t1_a, _) = engine.step_decode(t1_res[3].0)?;
        let (t1_b, _) = engine.step_decode(t1_a)?;
        let t1_ids = vec![t1_res[0].0, t1_res[3].0, t1_a, t1_b];
        let t1_ok = t1_ids == meta.generated_ids[1..5];
        println!("  Spec Tree Mode-1 (Root-Split alt [0,3]): got {:?} vs MLX {:?} | match={}", t1_ids, &meta.generated_ids[1..5], t1_ok);
        if !t1_ok {
            return Err(format!("Spec Tree Mode-1 parity mismatch: {:?} vs {:?}", t1_ids, &meta.generated_ids[1..5]));
        }

        // Mode 2 Depth-1-Split: [gen[0], gen[1], FAKE, gen[2]] -> alt branch slot 3 MUST predict exact gen[3],
        // and commit_spec_path(&[0, 1, 3]) + subsequent decode MUST produce exact [gen[1], gen[2], gen[3], gen[4]]!
        engine.reset_state();
        engine.prefill_tokens(&meta.prompt_ids, false)?;
        let t2_batch = [meta.generated_ids[0], meta.generated_ids[1], 99_999u32, meta.generated_ids[2]];
        let t2_res = engine.verify_spec_tree(&t2_batch, 2)?;
        engine.commit_spec_path(4, 2, &[0, 1, 3])?;
        let (t2_a, _) = engine.step_decode(t2_res[3].0)?;
        let t2_ids = vec![t2_res[0].0, t2_res[1].0, t2_res[3].0, t2_a];
        let t2_ok = t2_ids == meta.generated_ids[1..5];
        println!("  Spec Tree Mode-2 (Depth1-Split alt [0,1,3]): got {:?} vs MLX {:?} | match={}", t2_ids, &meta.generated_ids[1..5], t2_ok);
        if !t2_ok {
            return Err(format!("Spec Tree Mode-2 parity mismatch: {:?} vs {:?}", t2_ids, &meta.generated_ids[1..5]));
        }
        // 2C) Bit-exact B=6 Persistent Verifier Full-Accept & Partial-Rollback (3/6) Tests!
        {
            // Run 6 tokens from pos=0: [prompt[0..5], gen[0]] -> must predict exact [steps[0..4].pred_tok, gen[1]]!
            engine.reset_state();
            let b6_in = [
                meta.prompt_ids[0],
                meta.prompt_ids[1],
                meta.prompt_ids[2],
                meta.prompt_ids[3],
                meta.prompt_ids[4],
                meta.generated_ids[0],
            ];
            let b6_res = engine.verify_spec_batch(&b6_in)?;
            let b6_ids: Vec<u32> = b6_res.iter().map(|&(id, _)| id).collect();
            let b6_exp: Vec<u32> = meta.steps[0..6].iter().map(|s| s.pred_tok).collect();
            let b6_ok = b6_ids == b6_exp;
            println!(
                "  Spec B=6 Full 6-Tok Verify (avg_u={:.1}): got {:?} vs MLX {:?} | match={}",
                engine.last_avg_unique_switch_experts(),
                b6_ids,
                b6_exp,
                b6_ok
            );
            if !b6_ok {
                return Err(format!("Spec B=6 full verify parity mismatch: {:?} vs {:?}", b6_ids, b6_exp));
            }
            // Full commit 6 (0.00 ms pointer swap!), then verify remaining continuation matches MLX exact!
            engine.commit_spec_batch(6, 6)?;
            let (b6_next1, _) = engine.step_decode(meta.generated_ids[1])?;
            let (b6_next2, _) = engine.step_decode(b6_next1)?;
            let (b6_next3, _) = engine.step_decode(b6_next2)?;
            let b6_post = vec![b6_next1, b6_next2, b6_next3];
            let b6_post_ok = b6_post == meta.generated_ids[2..5];
            println!(
                "  Spec B=6 Post-Swap Continuation: got {:?} vs MLX {:?} | match={}",
                b6_post, &meta.generated_ids[2..5], b6_post_ok
            );
            if !b6_post_ok {
                return Err(format!("Spec B=6 post-swap parity mismatch: {:?} vs {:?}", b6_post, &meta.generated_ids[2..5]));
            }

            // Partial rollback 3/6: verify [gen[0], gen[1], gen[2], FAKE, FAKE, FAKE], accept 3, decode rest!
            engine.reset_state();
            engine.prefill_tokens(&meta.prompt_ids, false)?;
            let b6_bad = [meta.generated_ids[0], meta.generated_ids[1], meta.generated_ids[2], 99_999u32, 88_888u32, 77_777u32];
            let b6_bad_res = engine.verify_spec_batch(&b6_bad)?;
            engine.commit_spec_batch(6, 3)?;
            let (b6_rb_next, _) = engine.step_decode(b6_bad_res[2].0)?;
            let b6_rb = vec![b6_bad_res[0].0, b6_bad_res[1].0, b6_bad_res[2].0, b6_rb_next];
            let b6_rb_ok = b6_rb == meta.generated_ids[1..5];
            println!(
                "  Spec B=6 Partial Rollback (3/6): got {:?} vs MLX {:?} | match={}",
                b6_rb, &meta.generated_ids[1..5], b6_rb_ok
            );
            if !b6_rb_ok {
                return Err(format!("Spec B=6 partial rollback mismatch: {:?} vs {:?}", b6_rb, &meta.generated_ids[1..5]));
            }
        }
    }

    // 3) Measure raw B=2, 3, 4, 5, 6 verify_spec_batch latency!
    {
        let mut line = String::from("  SPEC-VERIFY (v5 112-TG):");
        for b in [2usize, 3, 4, 5, 6] {
            engine.reset_state();
            engine.prefill_tokens(&meta.prompt_ids, false)?;
            let batch: Vec<u32> = (0..b).map(|i| meta.generated_ids[i % meta.generated_ids.len()]).collect();
            for _ in 0..3 {
                let _ = engine.verify_spec_batch(&batch)?;
            }
            let ts = Instant::now();
            for _ in 0..16 {
                let _ = engine.verify_spec_batch(&batch)?;
            }
            let ms = ts.elapsed().as_secs_f64() * 1000.0 / 16.0;
            let avg_u = engine.last_avg_unique_switch_experts();
            line.push_str(&format!(" B={b}:{ms:5.2}ms (u={avg_u:4.1}, {:.0}t/s) |", (b as f64) * 1000.0 / ms));
        }
        println!("{line}");
    }

    Ok(Phase1Report {
        device_name: summary.name,
        weight_bytes: engine.weights.total_weight_bytes,
        load_seconds: engine.weights.load_seconds,
        prompt: meta.prompt,
        mlx_generated_ids: meta.generated_ids,
        sinter_generated_ids,
        exact_token_match,
        all_9_steps_exact_argmax: all_9_exact,
        s0_layer_parity,
        s4_layer_parity,
        s0_top64_logit_cos,
        s4_top64_logit_cos,
        tg64_ms_per_tok,
        tg64_tok_s,
        tg128_ms_per_tok,
        tg128_tok_s,
    })
}

#[cfg(test)]
mod disk_prefix_cache_tests {
    use super::*;

    #[test]
    fn state_snapshot_disk_roundtrip_and_mismatch_rejection() {
        let dir = std::env::temp_dir().join(format!("sinter-spfx-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sig = "qwen4|test-model|kv_int8=true|dflash=true|loop=1|max_seq=8192|pg=139264";
        let tokens: Vec<u32> = (10..90).collect();
        let path = dir.join(format!("{}.spfx", prefix_cache_key_hex(sig, &tokens)));

        let snap = StateSnapshot::new_qwen4(
            tokens.clone(),
            tokens.len(),
            vec![vec![1, 2, 3, 4]],
            vec![vec![5, 6, 7, 8, 9]],
            vec![vec![11, 12]],
            vec![vec![13, 14]],
            None,
        )
        .with_dflash2(Some(crate::dflash2::Dflash2Snapshot {
            pos: 80,
            k_rings: vec![vec![21, 22, 23]],
            v_rings: vec![vec![24, 25, 26]],
        }));

        let written = snap.write_disk_file(&path, sig, 0).expect("write spfx");
        assert!(written > 32);

        // Exact match roundtrips all state slices + DFlash2 rings.
        let loaded = StateSnapshot::read_disk_file(&path, sig, &tokens, |_| {
            Err("unexpected cow page".to_string())
        })
        .expect("read spfx")
        .expect("expected Some(snapshot)");
        assert_eq!(loaded.tokens, tokens);
        assert_eq!(loaded.kv_len(), 80);
        assert_eq!(loaded.dn_slices().0, &[vec![1, 2, 3, 4]]);
        assert_eq!(loaded.dn_slices().1, &[vec![5, 6, 7, 8, 9]]);
        let df = loaded.dflash2_snapshot().expect("dflash2 snapshot");
        assert_eq!(df.pos, 80);
        assert_eq!(df.k_rings, vec![vec![21, 22, 23]]);

        // Different engine signature or token list must safely return None (no stale load).
        let wrong_sig = StateSnapshot::read_disk_file(&path, "qwen4|other", &tokens, |_| {
            Err("unexpected".to_string())
        })
        .expect("wrong sig read");
        assert!(wrong_sig.is_none());

        let mut wrong_toks = tokens.clone();
        wrong_toks[0] = 9999;
        let wrong_t = StateSnapshot::read_disk_file(&path, sig, &wrong_toks, |_| {
            Err("unexpected".to_string())
        })
        .expect("wrong toks read");
        assert!(wrong_t.is_none());

        // Dense / StandardMoE / HybridMoE snapshots roundtrip cleanly without Qwen4 CoW pages,
        // and reject mismatched KV-precision signatures (`kv_int8` vs `kv_q4`).
        let dense_sig = "dense|qwen3-4b|kv_int8=false|kv_q4=true|max_seq=8192";
        let dense_path = dir.join(format!("{}.spfx", prefix_cache_key_hex(dense_sig, &tokens)));
        let dense_snap = StateSnapshot::new_qwen4(
            tokens.clone(),
            tokens.len(),
            vec![],
            vec![],
            vec![vec![41, 42, 43, 44]],
            vec![vec![51, 52, 53, 54]],
            None,
        );
        dense_snap
            .write_disk_file(&dense_path, dense_sig, 0)
            .expect("write dense spfx");
        let dense_loaded = StateSnapshot::read_disk_file(&dense_path, dense_sig, &tokens, |_| {
            Err("dense has no cow pages".to_string())
        })
        .expect("read dense spfx")
        .expect("expected Some(dense snapshot)");
        assert_eq!(dense_loaded.kv_slices().next(), Some((&[41, 42, 43, 44][..], &[51, 52, 53, 54][..])));
        let wrong_kv_mode = StateSnapshot::read_disk_file(
            &dense_path,
            "dense|qwen3-4b|kv_int8=true|kv_q4=false|max_seq=8192",
            &tokens,
            |_| Err("unexpected".to_string()),
        )
        .expect("wrong kv mode read");
        assert!(wrong_kv_mode.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spock_witness_prefix_cache_atomic_disk_io() {
        // spock_witness binding for `specs/sinter_prefix_cache_lifecycle.spock`
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs/sinter_prefix_cache_lifecycle.spock");
        assert!(spec_path.exists(), "missing {}", spec_path.display());

        let dir = std::env::temp_dir().join(format!(
            "sinter_spock_atomic_spfx_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let tokens: Vec<u32> = (10..90).collect();
        let sig = "qwen4|spock-atomic|kv_int8=true|max_seq=8192";
        let path = dir.join(format!("{}.spfx", prefix_cache_key_hex(sig, &tokens)));
        let snap = StateSnapshot::new_qwen4(tokens.clone(), tokens.len(), vec![], vec![], vec![], vec![], None);
        let written = snap.write_disk_file(&path, sig, 0).expect("atomic write_disk_file");
        assert!(written > 0);
        // Verify atomic temp-file rename leaves zero `.tmp.<pid>` residue (`inv_atomic_visibility`).
        let tmp_leftovers = std::fs::read_dir(&dir)
            .expect("read dir")
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .count();
        assert_eq!(tmp_leftovers, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
