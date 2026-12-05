use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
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
use crate::mtp::{MtpDraftCand, MAX_DVOCAB_ENTRIES};
use crate::weights::QWeight;

const PACK_SHADER: &str = include_str!("../shaders/pack.metal");
const QWEN4_MTP_SHADER: &str = include_str!("../shaders/qwen4_mtp.metal");

const HIDDEN_SIZE: usize = 2048;
const HC_DIM: usize = 8192;
const MAX_CHAIN_SLOTS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct PackQ4Args {
    total_rows: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4MtpDesc {
    pub embed_p: u64,
    pub pre_fc_norm_emb: u64,
    pub pre_fc_norm_hid: u64,
    pub fc_emb_p: u64,
    pub fc_hid_p: u64,

    pub attn_hc_norm: u64,
    pub attn_hc_down: u64,
    pub attn_hc_up: u64,

    pub mlp_hc_norm: u64,
    pub mlp_hc_down: u64,
    pub mlp_hc_up: u64,

    pub final_hc_norm: u64,
    pub final_hc_down: u64,
    pub final_hc_up: u64,

    pub q_p: u64,
    pub k_p: u64,
    pub v_p: u64,
    pub idx_qk_p: u64,
    pub o_p: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub idx_q_norm: u64,
    pub idx_k_norm: u64,

    pub router_fp16: u64,
    pub sw_gate_up_p: u64,
    pub sw_down_p: u64,
    pub sh_gate_up_p: u64,
    pub sh_down_p: u64,

    pub k_cache: u64,
    pub v_cache: u64,
    pub idx_raw_k: u64,
    pub idx_blk_k: u64,

    pub e_norm_half: u64,
    pub e_norm_gsum: u64,
    pub h_norm_half: u64,
    pub h_norm_gsum: u64,
    pub e_proj: u64,

    pub hidden_hc: u64,
    pub hc_normed: u64,
    pub hc_down_out: u64,
    pub hc_inject: u64,
    pub x_in: u64,

    pub qkv: u64,
    pub k_tmp: u64,
    pub v_tmp: u64,
    pub idx_qk: u64,
    pub idx_q_rope: u64,
    pub qsa_blocks: u64,
    pub qsa_scores: u64,
    pub q_rope: u64,
    pub attn_half: u64,
    pub attn_gsum: u64,

    pub router_logits: u64,
    pub shared_logit: u64,
    pub inter: u64,
    pub final_half: u64,
    pub final_gsum: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4MtpStepArgs {
    pub pos: u32,
    pub max_seq: u32,
    pub write_final_norm: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4MtpBatchArgs {
    pub b: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4MtpDraftState {
    pub abort_flag: u32,
    pub cum_p: f32,
    pub tree_ready: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4MtpArgmaxArgs {
    pub vocab_size: u32,
    pub step_idx: u32,
    pub min_cont_prob: f32,
    pub min_tree_sum: f32,
    pub use_dvocab: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn packed_q4_bytes(total_rows: usize, k: usize) -> usize {
    total_rows * (k / 64) * 36
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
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

struct SfMeta {
    dtype: String,
    start: usize,
    end: usize,
}

pub struct Qwen4MtpWeights {
    #[allow(dead_code)]
    private_arena: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub total_weight_bytes: u64,
    pub load_seconds: f64,

    pub pre_fc_norm_emb: u64,
    pub pre_fc_norm_hid: u64,
    pub fc_emb: QWeight,
    pub fc_hid: QWeight,

    pub attn_hc_norm: u64,
    pub attn_hc_down: QWeight,
    pub attn_hc_up: QWeight,
    pub mlp_hc_norm: u64,
    pub mlp_hc_down: QWeight,
    pub mlp_hc_up: QWeight,
    pub final_hc_norm: u64,
    pub final_hc_down: QWeight,
    pub final_hc_up: QWeight,

    pub q_proj: QWeight,
    pub k_proj: QWeight,
    pub v_proj: QWeight,
    pub idx_qk_proj: QWeight,
    pub o_proj: QWeight,
    pub q_norm: u64,
    pub k_norm: u64,
    pub idx_q_norm: u64,
    pub idx_k_norm: u64,

    pub router_fp16: u64,
    pub sw_gate_up: QWeight,
    pub sw_down: QWeight,
    pub sh_gate_up: QWeight,
    pub sh_down: QWeight,
}

impl Qwen4MtpWeights {
    pub fn load(ctx: &mut Metal4Context, mtp_dir: &Path) -> Result<Self, String> {
        if let Some(gguf_path) = crate::gguf::resolve_gguf_file(mtp_dir) {
            return Self::load_gguf(ctx, &gguf_path);
        }
        let t0 = Instant::now();
        let path = if mtp_dir.is_file() {
            mtp_dir.to_path_buf()
        } else {
            mtp_dir.join("model.safetensors")
        };
        let mut file = File::open(&path)
            .map_err(|e| format!("Failed to open Qwen4 MTP safetensors {}: {e}", path.display()))?;

        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("Qwen4 MTP header len read failed: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; header_len];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("Qwen4 MTP header read failed: {e}"))?;
        let data_start = 8u64 + header_len as u64;

        let hdr: Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| format!("Qwen4 MTP header JSON parse failed: {e}"))?;
        let obj = hdr.as_object().ok_or("Qwen4 MTP header is not an object")?;

        let mut meta_map: HashMap<String, SfMeta> = HashMap::with_capacity(obj.len());
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().ok_or("MTP missing dtype")?.to_string();
            let offs = v["data_offsets"].as_array().ok_or("MTP missing data_offsets")?;
            meta_map.insert(
                name.clone(),
                SfMeta {
                    dtype,
                    start: offs[0].as_u64().unwrap_or(0) as usize,
                    end: offs[1].as_u64().unwrap_or(0) as usize,
                },
            );
        }

        struct MtpStager<'a> {
            file: &'a File,
            data_start: u64,
            meta_map: &'a HashMap<String, SfMeta>,
            staging: Vec<u8>,
            priv_cursor: usize,
            raw_copies: Vec<(usize, usize, usize)>,
            q4_jobs: Vec<(usize, usize, usize, usize, u32, u32)>,
            gu_jobs: Vec<(usize, usize, usize, usize, usize, usize, usize, u32, u32)>,
        }
        impl<'a> MtpStager<'a> {
            fn read_raw(&self, key: &str) -> Result<(&'a SfMeta, Vec<u8>), String> {
                let m = self
                    .meta_map
                    .get(key)
                    .ok_or_else(|| format!("Qwen4 MTP missing tensor `{key}`"))?;
                let mut buf = vec![0u8; m.end - m.start];
                self.file
                    .read_exact_at(&mut buf, self.data_start + m.start as u64)
                    .map_err(|e| format!("read {key}: {e}"))?;
                Ok((m, buf))
            }
            fn push_stg(&mut self, bytes: &[u8]) -> usize {
                let off = align64(self.staging.len());
                self.staging.resize(off, 0);
                self.staging.extend_from_slice(bytes);
                off
            }
            fn alloc_priv(&mut self, bytes: usize) -> usize {
                let off = align256(self.priv_cursor);
                self.priv_cursor = off + bytes;
                off
            }
            fn stage_f32(&mut self, key: &str, expected_len: usize) -> Result<usize, String> {
                let (m, raw) = self.read_raw(key)?;
                let mut f32s = Vec::with_capacity(expected_len);
                match m.dtype.as_str() {
                    "BF16" => {
                        for ch in raw.chunks_exact(2) {
                            f32s.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                        }
                    }
                    "F32" => {
                        for ch in raw.chunks_exact(4) {
                            f32s.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                        }
                    }
                    other => return Err(format!("Unsupported MTP norm dtype {other} for {key}")),
                }
                if f32s.len() != expected_len {
                    return Err(format!("MTP {key} len {} != expected {expected_len}", f32s.len()));
                }
                let bytes = unsafe { std::slice::from_raw_parts(f32s.as_ptr() as *const u8, f32s.len() * 4) };
                let s_off = self.push_stg(bytes);
                let p_off = self.alloc_priv(bytes.len());
                self.raw_copies.push((s_off, p_off, bytes.len()));
                Ok(p_off)
            }
            fn stage_q4(&mut self, prefix: &str, total_rows: usize, m_dim: usize, k: usize) -> Result<QWeight, String> {
                let (_, wb) = self.read_raw(&format!("{prefix}.weight"))?;
                let (_, sb) = self.read_raw(&format!("{prefix}.scales"))?;
                let (_, bb) = self.read_raw(&format!("{prefix}.biases"))?;
                let w_off = self.push_stg(&wb);
                let s_off = self.push_stg(&sb);
                let b_off = self.push_stg(&bb);
                let bytes = packed_q4_bytes(total_rows, k);
                let dst_off = self.alloc_priv(bytes);
                self.q4_jobs.push((w_off, s_off, b_off, dst_off, total_rows as u32, k as u32));
                Ok(QWeight { packed: dst_off as u64, m: m_dim as u32, k: k as u32 })
            }
            fn stage_q4_gu(
                &mut self,
                g_pre: &str,
                u_pre: &str,
                total_rows: usize,
                m_dim: usize,
                k: usize,
            ) -> Result<QWeight, String> {
                let (_, gwb) = self.read_raw(&format!("{g_pre}.weight"))?;
                let (_, gsb) = self.read_raw(&format!("{g_pre}.scales"))?;
                let (_, gbb) = self.read_raw(&format!("{g_pre}.biases"))?;
                let (_, uwb) = self.read_raw(&format!("{u_pre}.weight"))?;
                let (_, usb) = self.read_raw(&format!("{u_pre}.scales"))?;
                let (_, ubb) = self.read_raw(&format!("{u_pre}.biases"))?;
                let gw_off = self.push_stg(&gwb);
                let gs_off = self.push_stg(&gsb);
                let gb_off = self.push_stg(&gbb);
                let uw_off = self.push_stg(&uwb);
                let us_off = self.push_stg(&usb);
                let ub_off = self.push_stg(&ubb);
                let bytes = 2 * packed_q4_bytes(total_rows, k);
                let dst_off = self.alloc_priv(bytes);
                self.gu_jobs.push((gw_off, gs_off, gb_off, uw_off, us_off, ub_off, dst_off, total_rows as u32, k as u32));
                Ok(QWeight { packed: dst_off as u64, m: m_dim as u32, k: k as u32 })
            }
        }

        let mut stg = MtpStager {
            file: &file,
            data_start,
            meta_map: &meta_map,
            staging: Vec::with_capacity(512 * 1024 * 1024),
            priv_cursor: 0,
            raw_copies: Vec::new(),
            q4_jobs: Vec::new(),
            gu_jobs: Vec::new(),
        };

        // Stage router FP16: rows 0..255 = mtp.layers.0.mlp.gate.weight (BF16), row 256 = dequantized shared_expert_gate (Q4)
        let router_off = {
            let (_, gate_raw) = stg.read_raw("mtp.layers.0.mlp.gate.weight")?;
            let mut fp16 = Vec::with_capacity(257 * HIDDEN_SIZE);
            for ch in gate_raw.chunks_exact(2) {
                fp16.push(f32_to_f16(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]))));
            }
            let (_, sg_w) = stg.read_raw("mtp.layers.0.mlp.shared_expert_gate.weight")?;
            let (_, sg_s) = stg.read_raw("mtp.layers.0.mlp.shared_expert_gate.scales")?;
            let (_, sg_b) = stg.read_raw("mtp.layers.0.mlp.shared_expert_gate.biases")?;
            for g in 0..(HIDDEN_SIZE / 64) {
                let sc = bf16_to_f32(u16::from_le_bytes([sg_s[g * 2], sg_s[g * 2 + 1]]));
                let bi = bf16_to_f32(u16::from_le_bytes([sg_b[g * 2], sg_b[g * 2 + 1]]));
                for wi in 0..8 {
                    let wo = (g * 8 + wi) * 4;
                    let word = u32::from_le_bytes([sg_w[wo], sg_w[wo + 1], sg_w[wo + 2], sg_w[wo + 3]]);
                    for nib in 0..8 {
                        let q = ((word >> (nib * 4)) & 0xFu32) as f32;
                        fp16.push(f32_to_f16(q.mul_add(sc, bi)));
                    }
                }
            }
            let bytes = unsafe { std::slice::from_raw_parts(fp16.as_ptr() as *const u8, fp16.len() * 2) };
            let s_off = stg.push_stg(bytes);
            let p_off = stg.alloc_priv(bytes.len());
            stg.raw_copies.push((s_off, p_off, bytes.len()));
            p_off
        };

        let pre_fc_norm_emb = stg.stage_f32("mtp.pre_fc_norm_embedding.weight", HIDDEN_SIZE)?;
        let pre_fc_norm_hid = stg.stage_f32("mtp.pre_fc_norm_hidden.weight", HC_DIM)?;
        let fc_emb = stg.stage_q4("mtp.fc_embedding", HIDDEN_SIZE, HIDDEN_SIZE, HIDDEN_SIZE)?;
        let fc_hid = stg.stage_q4("mtp.fc_hidden", HIDDEN_SIZE, HIDDEN_SIZE, HIDDEN_SIZE)?;

        let attn_hc_norm = stg.stage_f32("mtp.layers.0.attn_hyper_connection.hc_norm.weight", HC_DIM)?;
        let attn_hc_down = stg.stage_q4("mtp.layers.0.attn_hyper_connection.input_mix_weight_down", 260, 260, HC_DIM)?;
        let attn_hc_up = stg.stage_q4("mtp.layers.0.attn_hyper_connection.input_mix_weight_up", HC_DIM, HC_DIM, 256)?;

        let mlp_hc_norm = stg.stage_f32("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", HC_DIM)?;
        let mlp_hc_down = stg.stage_q4("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down", 260, 260, HC_DIM)?;
        let mlp_hc_up = stg.stage_q4("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up", HC_DIM, HC_DIM, 256)?;

        let final_hc_norm = stg.stage_f32("mtp.hyper_connection_mixer.hc_norm.weight", HC_DIM)?;
        let final_hc_down = stg.stage_q4("mtp.hyper_connection_mixer.input_mix_weight_down", 256, 256, HC_DIM)?;
        let final_hc_up = stg.stage_q4("mtp.hyper_connection_mixer.input_mix_weight_up", HC_DIM, HC_DIM, 256)?;

        let q_proj = stg.stage_q4("mtp.layers.0.self_attn.q_proj", 8192, 8192, HIDDEN_SIZE)?;
        let k_proj = stg.stage_q4("mtp.layers.0.self_attn.k_proj", 512, 512, HIDDEN_SIZE)?;
        let v_proj = stg.stage_q4("mtp.layers.0.self_attn.v_proj", 512, 512, HIDDEN_SIZE)?;
        let idx_qk_proj = stg.stage_q4("mtp.layers.0.self_attn.indexer.index_qk_proj", 640, 640, HIDDEN_SIZE)?;
        let o_proj = stg.stage_q4("mtp.layers.0.self_attn.o_proj", HIDDEN_SIZE, HIDDEN_SIZE, 4096)?;
        let q_norm = stg.stage_f32("mtp.layers.0.self_attn.q_norm.weight", 256)?;
        let k_norm = stg.stage_f32("mtp.layers.0.self_attn.k_norm.weight", 256)?;
        let idx_q_norm = stg.stage_f32("mtp.layers.0.self_attn.indexer.q_layernorm.weight", 128)?;
        let idx_k_norm = stg.stage_f32("mtp.layers.0.self_attn.indexer.k_layernorm.weight", 128)?;

        let sw_gate_up = stg.stage_q4_gu(
            "mtp.layers.0.mlp.switch_mlp.gate_proj",
            "mtp.layers.0.mlp.switch_mlp.up_proj",
            256 * 512,
            512,
            HIDDEN_SIZE,
        )?;
        let sw_down = stg.stage_q4("mtp.layers.0.mlp.switch_mlp.down_proj", 256 * HIDDEN_SIZE, HIDDEN_SIZE, 512)?;
        let sh_gate_up = stg.stage_q4_gu(
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "mtp.layers.0.mlp.shared_expert.up_proj",
            512,
            512,
            HIDDEN_SIZE,
        )?;
        let sh_down = stg.stage_q4("mtp.layers.0.mlp.shared_expert.down_proj", HIDDEN_SIZE, HIDDEN_SIZE, 512)?;

        let MtpStager { staging, priv_cursor, raw_copies, q4_jobs, gu_jobs, .. } = stg;

        // Pack everything on GPU into one single private arena!
        let pack_lib = ctx.compile_library(PACK_SHADER)?;
        let p_copy_u32 = ctx.make_pipeline(&pack_lib, "copy_raw_u32", false, None)?;
        let p_pack_q4 = ctx.make_pipeline(&pack_lib, "pack_q4_rows", false, None)?;
        let p_pack_q4_gu = ctx.make_pipeline(&pack_lib, "pack_q4_gate_up_rows", false, None)?;

        let priv_size = align256(priv_cursor.max(256));
        let stg_size = align256(staging.len().max(256));
        let priv_buf = ctx.alloc_private(priv_size)?;
        let stg_buf = ctx.alloc_shared(stg_size)?;
        unsafe {
            std::ptr::copy_nonoverlapping(staging.as_ptr(), stg_buf.contents().as_ptr() as *mut u8, staging.len());
        }
        let n_jobs = raw_copies.len() + q4_jobs.len() + gu_jobs.len();
        let args_buf = ctx.alloc_shared((n_jobs.max(1)) * 64)?;
        // CRITICAL: commit residency AFTER allocating priv_buf + stg_buf + args_buf!
        ctx.commit_residency();

        let cb = ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("mtp pack encoder failed")?;
        let args_ptr = args_buf.contents().as_ptr() as *mut u8;
        let mut ji = 0usize;

        enc.setComputePipelineState(&p_copy_u32);
        for (s_off, p_off, len) in &raw_copies {
            let count_u32 = ((*len + 3) / 4) as u32;
            unsafe { *(args_ptr.add(ji * 64) as *mut u32) = count_u32; }
            ctx.bind_buf(&stg_buf, *s_off as u64, 0);
            ctx.bind_buf(&priv_buf, *p_off as u64, 1);
            ctx.bind_buf(&args_buf, (ji * 64) as u64, 2);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(((count_u32 as usize) + 255) / 256, 1, 1),
                mtl_size(256, 1, 1),
            );
            ji += 1;
        }
        ctx.barrier_dispatch(&enc);

        enc.setComputePipelineState(&p_pack_q4);
        for &(w_off, s_off, b_off, dst_off, total_rows, k) in &q4_jobs {
            unsafe { *(args_ptr.add(ji * 64) as *mut PackQ4Args) = PackQ4Args { total_rows, k }; }
            ctx.bind_buf(&stg_buf, w_off as u64, 0);
            ctx.bind_buf(&stg_buf, s_off as u64, 1);
            ctx.bind_buf(&stg_buf, b_off as u64, 2);
            ctx.bind_buf(&priv_buf, dst_off as u64, 3);
            ctx.bind_buf(&args_buf, (ji * 64) as u64, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(((total_rows as usize) + 7) / 8, 1, 1), mtl_size(256, 1, 1));
            ji += 1;
        }

        enc.setComputePipelineState(&p_pack_q4_gu);
        for &(gw, gs, gb, uw, us, ub, dst_off, total_rows, k) in &gu_jobs {
            unsafe { *(args_ptr.add(ji * 64) as *mut PackQ4Args) = PackQ4Args { total_rows, k }; }
            ctx.bind_buf(&stg_buf, gw as u64, 0);
            ctx.bind_buf(&stg_buf, gs as u64, 1);
            ctx.bind_buf(&stg_buf, gb as u64, 2);
            ctx.bind_buf(&stg_buf, uw as u64, 3);
            ctx.bind_buf(&stg_buf, us as u64, 4);
            ctx.bind_buf(&stg_buf, ub as u64, 5);
            ctx.bind_buf(&priv_buf, dst_off as u64, 6);
            ctx.bind_buf(&args_buf, (ji * 64) as u64, 7);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(((total_rows as usize) + 7) / 8, 1, 1), mtl_size(256, 1, 1));
            ji += 1;
        }

        enc.endEncoding();
        ctx.submit_and_wait4(&cb)?;

        let stg_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*stg_buf);
        ctx.residency_set.removeAllocation(stg_alloc);
        let args_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*args_buf);
        ctx.residency_set.removeAllocation(args_alloc);
        ctx.commit_residency();

        let base = priv_buf.gpuAddress();
        let rb = |qw: QWeight| QWeight { packed: qw.packed + base, m: qw.m, k: qw.k };

        Ok(Self {
            private_arena: priv_buf,
            total_weight_bytes: priv_size as u64,
            load_seconds: t0.elapsed().as_secs_f64(),
            pre_fc_norm_emb: base + pre_fc_norm_emb as u64,
            pre_fc_norm_hid: base + pre_fc_norm_hid as u64,
            fc_emb: rb(fc_emb),
            fc_hid: rb(fc_hid),
            attn_hc_norm: base + attn_hc_norm as u64,
            attn_hc_down: rb(attn_hc_down),
            attn_hc_up: rb(attn_hc_up),
            mlp_hc_norm: base + mlp_hc_norm as u64,
            mlp_hc_down: rb(mlp_hc_down),
            mlp_hc_up: rb(mlp_hc_up),
            final_hc_norm: base + final_hc_norm as u64,
            final_hc_down: rb(final_hc_down),
            final_hc_up: rb(final_hc_up),
            q_proj: rb(q_proj),
            k_proj: rb(k_proj),
            v_proj: rb(v_proj),
            idx_qk_proj: rb(idx_qk_proj),
            o_proj: rb(o_proj),
            q_norm: base + q_norm as u64,
            k_norm: base + k_norm as u64,
            idx_q_norm: base + idx_q_norm as u64,
            idx_k_norm: base + idx_k_norm as u64,
            router_fp16: base + router_off as u64,
            sw_gate_up: rb(sw_gate_up),
            sw_down: rb(sw_down),
            sh_gate_up: rb(sh_gate_up),
            sh_down: rb(sh_down),
        })
    }

    pub fn load_gguf(ctx: &mut Metal4Context, gguf_path: &Path) -> Result<Self, String> {
        use crate::gguf::{dequant_row_f32, ggml_row_bytes, quantize_row_to_packed_q4_bf16, GgufFile};
        let t0 = Instant::now();
        let gguf = GgufFile::open(gguf_path)?;
        let file = File::open(gguf_path)
            .map_err(|e| format!("open Qwen4 MTP GGUF {}: {e}", gguf_path.display()))?;

        // Find the MTP block index (e.g. `blk.40.nextn.eh_proj.weight`)
        let mtp_blk = gguf
            .tensors
            .keys()
            .find_map(|k| {
                let rest = k.strip_prefix("blk.")?;
                let idx_str = rest.strip_suffix(".nextn.eh_proj.weight")?;
                idx_str.parse::<usize>().ok()
            })
            .ok_or_else(|| {
                format!(
                    "No `blk.<N>.nextn.eh_proj.weight` found in GGUF {}",
                    gguf_path.display()
                )
            })?;
        let bp = format!("blk.{mtp_blk}");

        let read_f32_all = |name: &str| -> Result<Vec<f32>, String> {
            let ti = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("Qwen4 MTP GGUF missing `{name}`"))?;
            let n_elems: usize = ti.dims.iter().copied().product();
            let mut raw = vec![0u8; ti.byte_len];
            file.read_exact_at(&mut raw, gguf.data_offset + ti.rel_offset)
                .map_err(|e| format!("read `{name}`: {e}"))?;
            let mut out = vec![0.0f32; n_elems];
            dequant_row_f32(ti.ggml_type, &raw, &mut out)?;
            Ok(out)
        };

        let read_f16_rows = |name: &str, rows: usize, k: usize| -> Result<Vec<u16>, String> {
            let ti = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("Qwen4 MTP GGUF missing `{name}`"))?;
            let src_rb = ggml_row_bytes(ti.ggml_type, k)?;
            let mut raw = vec![0u8; rows * src_rb];
            file.read_exact_at(&mut raw, gguf.data_offset + ti.rel_offset)
                .map_err(|e| format!("read `{name}`: {e}"))?;
            let mut row_f32 = vec![0.0f32; k];
            let mut out = Vec::with_capacity(rows * k);
            for r in 0..rows {
                dequant_row_f32(ti.ggml_type, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
                for &v in &row_f32 {
                    out.push(f32_to_f16(v));
                }
            }
            Ok(out)
        };

        let quant_q4 = |name: &str, rows: usize, k: usize| -> Result<Vec<u8>, String> {
            let ti = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("Qwen4 MTP GGUF missing `{name}`"))?;
            let src_rb = ggml_row_bytes(ti.ggml_type, k)?;
            let mut raw = vec![0u8; rows * src_rb];
            file.read_exact_at(&mut raw, gguf.data_offset + ti.rel_offset)
                .map_err(|e| format!("read `{name}`: {e}"))?;
            let dst_rb = (k / 64) * 36;
            let mut out = vec![0u8; rows * dst_rb];
            let mut row_f32 = vec![0.0f32; k];
            for r in 0..rows {
                dequant_row_f32(ti.ggml_type, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
                quantize_row_to_packed_q4_bf16(&row_f32, &mut out[r * dst_rb..(r + 1) * dst_rb]);
            }
            Ok(out)
        };

        let quant_q4_gu = |g_name: &str, u_name: &str, rows: usize, k: usize| -> Result<Vec<u8>, String> {
            let tg = gguf
                .tensors
                .get(g_name)
                .ok_or_else(|| format!("Qwen4 MTP GGUF missing `{g_name}`"))?;
            let tu = gguf
                .tensors
                .get(u_name)
                .ok_or_else(|| format!("Qwen4 MTP GGUF missing `{u_name}`"))?;
            let g_rb = ggml_row_bytes(tg.ggml_type, k)?;
            let u_rb = ggml_row_bytes(tu.ggml_type, k)?;
            let mut g_raw = vec![0u8; rows * g_rb];
            let mut u_raw = vec![0u8; rows * u_rb];
            file.read_exact_at(&mut g_raw, gguf.data_offset + tg.rel_offset)
                .map_err(|e| format!("read `{g_name}`: {e}"))?;
            file.read_exact_at(&mut u_raw, gguf.data_offset + tu.rel_offset)
                .map_err(|e| format!("read `{u_name}`: {e}"))?;
            let half_rb = (k / 64) * 36;
            let mut out = vec![0u8; rows * half_rb * 2];
            let mut row_f32 = vec![0.0f32; k];
            for r in 0..rows {
                dequant_row_f32(tg.ggml_type, &g_raw[r * g_rb..(r + 1) * g_rb], &mut row_f32)?;
                quantize_row_to_packed_q4_bf16(&row_f32, &mut out[r * half_rb * 2..r * half_rb * 2 + half_rb]);
                dequant_row_f32(tu.ggml_type, &u_raw[r * u_rb..(r + 1) * u_rb], &mut row_f32)?;
                quantize_row_to_packed_q4_bf16(&row_f32, &mut out[r * half_rb * 2 + half_rb..(r + 1) * half_rb * 2]);
            }
            Ok(out)
        };

        let mut arena: Vec<u8> = Vec::with_capacity(512 * 1024 * 1024);
        let push_bytes = |a: &mut Vec<u8>, bytes: &[u8]| -> usize {
            let off = align256(a.len());
            a.resize(off, 0);
            a.extend_from_slice(bytes);
            off
        };
        let push_f32 = |a: &mut Vec<u8>, vals: &[f32]| -> usize {
            let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
            push_bytes(a, bytes)
        };
        let push_qw = |a: &mut Vec<u8>, bytes: &[u8], m_dim: usize, k: usize| -> QWeight {
            QWeight {
                packed: push_bytes(a, bytes) as u64,
                m: m_dim as u32,
                k: k as u32,
            }
        };

        // Router FP16: rows 0..255 + shared_expert_gate row 256
        let mut router_f16 = read_f16_rows(&format!("{bp}.ffn_gate_inp.weight"), 256, HIDDEN_SIZE)?;
        router_f16.extend_from_slice(&read_f16_rows(&format!("{bp}.ffn_gate_inp_shexp.weight"), 1, HIDDEN_SIZE)?);
        let router_bytes = unsafe { std::slice::from_raw_parts(router_f16.as_ptr() as *const u8, router_f16.len() * 2) };
        let router_off = push_bytes(&mut arena, router_bytes);

        let pre_fc_norm_emb = push_f32(&mut arena, &read_f32_all(&format!("{bp}.nextn.enorm.weight"))?);
        let pre_fc_norm_hid = push_f32(&mut arena, &read_f32_all(&format!("{bp}.nextn.hnorm.weight"))?);

        // Split `nextn.eh_proj.weight` [2048, 4096] into `fc_emb` (cols 0..2048) and `fc_hid` (cols 2048..4096)
        let (fc_emb_b, fc_hid_b) = {
            let name = format!("{bp}.nextn.eh_proj.weight");
            let ti = gguf
                .tensors
                .get(&name)
                .ok_or_else(|| format!("Qwen4 MTP GGUF missing `{name}`"))?;
            let src_rb = ggml_row_bytes(ti.ggml_type, HIDDEN_SIZE * 2)?;
            let mut raw = vec![0u8; HIDDEN_SIZE * src_rb];
            file.read_exact_at(&mut raw, gguf.data_offset + ti.rel_offset)
                .map_err(|e| format!("read `{name}`: {e}"))?;
            let dst_rb = (HIDDEN_SIZE / 64) * 36;
            let mut eb = vec![0u8; HIDDEN_SIZE * dst_rb];
            let mut hb = vec![0u8; HIDDEN_SIZE * dst_rb];
            let mut row_f32 = vec![0.0f32; HIDDEN_SIZE * 2];
            for r in 0..HIDDEN_SIZE {
                dequant_row_f32(ti.ggml_type, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
                quantize_row_to_packed_q4_bf16(&row_f32[..HIDDEN_SIZE], &mut eb[r * dst_rb..(r + 1) * dst_rb]);
                quantize_row_to_packed_q4_bf16(&row_f32[HIDDEN_SIZE..], &mut hb[r * dst_rb..(r + 1) * dst_rb]);
            }
            (eb, hb)
        };
        let fc_emb = push_qw(&mut arena, &fc_emb_b, HIDDEN_SIZE, HIDDEN_SIZE);
        let fc_hid = push_qw(&mut arena, &fc_hid_b, HIDDEN_SIZE, HIDDEN_SIZE);

        let attn_hc_norm = push_f32(&mut arena, &read_f32_all(&format!("{bp}.hc_attn_norm.weight"))?);
        let attn_hc_down = push_qw(&mut arena, &quant_q4(&format!("{bp}.hc_attn_down_inject.weight"), 260, HC_DIM)?, 260, HC_DIM);
        let attn_hc_up = push_qw(&mut arena, &quant_q4(&format!("{bp}.hc_attn_up.weight"), HC_DIM, 256)?, HC_DIM, 256);

        let mlp_hc_norm = push_f32(&mut arena, &read_f32_all(&format!("{bp}.hc_ffn_norm.weight"))?);
        let mlp_hc_down = push_qw(&mut arena, &quant_q4(&format!("{bp}.hc_ffn_down_inject.weight"), 260, HC_DIM)?, 260, HC_DIM);
        let mlp_hc_up = push_qw(&mut arena, &quant_q4(&format!("{bp}.hc_ffn_up.weight"), HC_DIM, 256)?, HC_DIM, 256);

        let final_hc_norm = push_f32(&mut arena, &read_f32_all(&format!("{bp}.nextn.hc_head_norm.weight"))?);
        let final_hc_down = push_qw(&mut arena, &quant_q4(&format!("{bp}.nextn.hc_head_down.weight"), 256, HC_DIM)?, 256, HC_DIM);
        let final_hc_up = push_qw(&mut arena, &quant_q4(&format!("{bp}.nextn.hc_head_up.weight"), HC_DIM, 256)?, HC_DIM, 256);

        let q_proj = push_qw(&mut arena, &quant_q4(&format!("{bp}.attn_q.weight"), 8192, HIDDEN_SIZE)?, 8192, HIDDEN_SIZE);
        let k_proj = push_qw(&mut arena, &quant_q4(&format!("{bp}.attn_k.weight"), 512, HIDDEN_SIZE)?, 512, HIDDEN_SIZE);
        let v_proj = push_qw(&mut arena, &quant_q4(&format!("{bp}.attn_v.weight"), 512, HIDDEN_SIZE)?, 512, HIDDEN_SIZE);
        let mut idx_qk_b = quant_q4(&format!("{bp}.indexer.q_proj.weight"), 512, HIDDEN_SIZE)?;
        idx_qk_b.extend_from_slice(&quant_q4(&format!("{bp}.indexer.k_proj.weight"), 128, HIDDEN_SIZE)?);
        let idx_qk_proj = push_qw(&mut arena, &idx_qk_b, 640, HIDDEN_SIZE);
        let o_proj = push_qw(&mut arena, &quant_q4(&format!("{bp}.attn_output.weight"), HIDDEN_SIZE, 4096)?, HIDDEN_SIZE, 4096);
        let q_norm = push_f32(&mut arena, &read_f32_all(&format!("{bp}.attn_q_norm.weight"))?);
        let k_norm = push_f32(&mut arena, &read_f32_all(&format!("{bp}.attn_k_norm.weight"))?);
        let idx_q_norm = push_f32(&mut arena, &read_f32_all(&format!("{bp}.indexer.q_norm.weight"))?);
        let idx_k_norm = push_f32(&mut arena, &read_f32_all(&format!("{bp}.indexer.k_norm.weight"))?);

        let sw_gate_up = push_qw(
            &mut arena,
            &quant_q4_gu(&format!("{bp}.ffn_gate_exps.weight"), &format!("{bp}.ffn_up_exps.weight"), 256 * 512, HIDDEN_SIZE)?,
            512,
            HIDDEN_SIZE,
        );
        let sw_down = push_qw(
            &mut arena,
            &quant_q4(&format!("{bp}.ffn_down_exps.weight"), 256 * HIDDEN_SIZE, 512)?,
            HIDDEN_SIZE,
            512,
        );
        let sh_gate_up = push_qw(
            &mut arena,
            &quant_q4_gu(&format!("{bp}.ffn_gate_shexp.weight"), &format!("{bp}.ffn_up_shexp.weight"), 512, HIDDEN_SIZE)?,
            512,
            HIDDEN_SIZE,
        );
        let sh_down = push_qw(
            &mut arena,
            &quant_q4(&format!("{bp}.ffn_down_shexp.weight"), HIDDEN_SIZE, 512)?,
            HIDDEN_SIZE,
            512,
        );

        let priv_size = align256(arena.len().max(256));
        let priv_buf = ctx.alloc_private(priv_size)?;
        let stg_buf = ctx.alloc_shared(priv_size)?;
        unsafe {
            std::ptr::copy_nonoverlapping(arena.as_ptr(), stg_buf.contents().as_ptr() as *mut u8, arena.len());
        }
        let args_buf = ctx.alloc_shared(64)?;
        let count_u32 = ((arena.len() + 3) / 4) as u32;
        unsafe { *(args_buf.contents().as_ptr() as *mut u32) = count_u32; }
        ctx.commit_residency();

        let pack_lib = ctx.compile_library(PACK_SHADER)?;
        let p_copy_u32 = ctx.make_pipeline(&pack_lib, "copy_raw_u32", false, None)?;
        let cb = ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("mtp gguf copy encoder failed")?;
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
        ctx.submit_and_wait4(&cb)?;

        let stg_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*stg_buf);
        ctx.residency_set.removeAllocation(stg_alloc);
        let args_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*args_buf);
        ctx.residency_set.removeAllocation(args_alloc);
        ctx.commit_residency();

        let base = priv_buf.gpuAddress();
        let rb = |qw: QWeight| QWeight { packed: qw.packed + base, m: qw.m, k: qw.k };
        Ok(Self {
            private_arena: priv_buf,
            total_weight_bytes: priv_size as u64,
            load_seconds: t0.elapsed().as_secs_f64(),
            pre_fc_norm_emb: base + pre_fc_norm_emb as u64,
            pre_fc_norm_hid: base + pre_fc_norm_hid as u64,
            fc_emb: rb(fc_emb),
            fc_hid: rb(fc_hid),
            attn_hc_norm: base + attn_hc_norm as u64,
            attn_hc_down: rb(attn_hc_down),
            attn_hc_up: rb(attn_hc_up),
            mlp_hc_norm: base + mlp_hc_norm as u64,
            mlp_hc_down: rb(mlp_hc_down),
            mlp_hc_up: rb(mlp_hc_up),
            final_hc_norm: base + final_hc_norm as u64,
            final_hc_down: rb(final_hc_down),
            final_hc_up: rb(final_hc_up),
            q_proj: rb(q_proj),
            k_proj: rb(k_proj),
            v_proj: rb(v_proj),
            idx_qk_proj: rb(idx_qk_proj),
            o_proj: rb(o_proj),
            q_norm: base + q_norm as u64,
            k_norm: base + k_norm as u64,
            idx_q_norm: base + idx_q_norm as u64,
            idx_k_norm: base + idx_k_norm as u64,
            router_fp16: base + router_off as u64,
            sw_gate_up: rb(sw_gate_up),
            sw_down: rb(sw_down),
            sh_gate_up: rb(sh_gate_up),
            sh_down: rb(sh_down),
        })
    }
}

pub struct Qwen4MtpState {
    pub weights: Qwen4MtpWeights,
    pub max_seq: usize,
    pub pos: u32,
    pub has_last_h: bool,
    pub last_h_cpu: Vec<f32>,              // [8192]
    pub pending_sync: Vec<(u32, Vec<f32>)>, // (tok, h_hc[8192])

    pub p_step: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_prep_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_add_eproj: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_lm_head_h4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_argmax_prob_part: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub p_argmax_prob_final: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    pub k_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub v_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub idx_raw_k: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub idx_blk_k: Retained<ProtocolObject<dyn MTLBuffer>>,

    pub desc_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub e_norm_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub e_norm_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub h_norm_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub h_norm_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub e_proj: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub hidden_hc: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub hc_normed: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub hc_down_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub hc_inject: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub x_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub qkv: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub k_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub v_tmp: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub idx_qk: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub idx_q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub qsa_blocks: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub qsa_scores: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub q_rope: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub attn_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub attn_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub shared_logit: Retained<ProtocolObject<dyn MTLBuffer>>,
    #[allow(dead_code)]
    pub inter: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub final_half: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub final_gsum: Retained<ProtocolObject<dyn MTLBuffer>>,

    // Chaining slots
    pub last_h_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub sync_toks: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub sync_h: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub draft_toks: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub draft_probs: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub argmax_part_sum: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub argmax_part_val2: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub argmax_part_idx2: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub draft_state: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub indirect_args: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub am_args_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub dvocab_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub dvocab_len: u32,
    pub dvocab_active: bool,
    pub grid_bars: Retained<ProtocolObject<dyn MTLBuffer>>, // MAX_CHAIN_SLOTS * 256 B
    pub step_args: Retained<ProtocolObject<dyn MTLBuffer>>, // MAX_CHAIN_SLOTS * 64 B

    // Batched KV prefill scratch
    pub pf_toks: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub pf_h_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub pf_e_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub pf_h_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub pf_e_proj: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub pf_batch_args: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Qwen4MtpState {
    pub fn new(
        ctx: &mut Metal4Context,
        cfg: &Qwen4Config,
        mtp_dir: &Path,
        embed_packed_addr: u64,
        max_seq: usize,
        prefill_chunk: usize,
    ) -> Result<Self, String> {
        let weights = Qwen4MtpWeights::load(ctx, mtp_dir)?;
        let shader_src = format!("{}{}", cfg.shader_header(), QWEN4_MTP_SHADER);
        let lib = ctx.compile_library(&shader_src)?;

        let p_step = ctx.make_pipeline(&lib, "q4_mtp_step_persistent", true, Some(256))?;
        let p_prep_batch = ctx.make_pipeline(&lib, "q4_mtp_prep_batch", false, None)?;
        let p_add_eproj = ctx.make_pipeline(&lib, "q4_mtp_add_eproj_batch", false, None)?;
        let p_lm_head_h4 = ctx.make_pipeline(&lib, "q4_mtp_lm_head_h4", false, None)?;
        let p_argmax_prob_part = ctx.make_pipeline(&lib, "q4_mtp_argmax_prob_part", false, None)?;
        let p_argmax_prob_final = ctx.make_pipeline(&lib, "q4_mtp_argmax_prob_final", false, None)?;

        let max_blocks = (max_seq / 4).max(64);
        let k_cache = ctx.alloc_shared_zeroed(2 * max_seq * 256 * 2)?;
        let v_cache = ctx.alloc_shared_zeroed(2 * max_seq * 256 * 2)?;
        let idx_raw_k = ctx.alloc_shared_zeroed(max_seq * 128 * 2)?;
        let idx_blk_k = ctx.alloc_shared_zeroed(max_blocks * 128 * 2)?;

        let e_norm_half = ctx.alloc_shared(HIDDEN_SIZE * 2)?;
        let e_norm_gsum = ctx.alloc_shared(32 * 4)?;
        let h_norm_half = ctx.alloc_shared(HC_DIM * 2)?;
        let h_norm_gsum = ctx.alloc_shared(128 * 4)?;
        let e_proj = ctx.alloc_shared(HIDDEN_SIZE * 4)?;
        let hidden_hc = ctx.alloc_shared(HC_DIM * 4)?;
        let hc_normed = ctx.alloc_shared(HC_DIM * 4)?;
        let hc_down_out = ctx.alloc_shared(4 * 260 * 4)?;
        let hc_inject = ctx.alloc_shared(4 * 4)?;
        let x_in = ctx.alloc_shared(HIDDEN_SIZE * 4)?;
        let qkv = ctx.alloc_shared(8192 * 4)?;
        let k_tmp = ctx.alloc_shared(512 * 4)?;
        let v_tmp = ctx.alloc_shared(512 * 4)?;
        let idx_qk = ctx.alloc_shared(640 * 4)?;
        let idx_q_rope = ctx.alloc_shared(512 * 4)?;
        let qsa_blocks = ctx.alloc_shared(512 * 4)?;
        let qsa_scores = ctx.alloc_shared(max_blocks * 4)?;
        let q_rope = ctx.alloc_shared(4096 * 4)?;
        let attn_half = ctx.alloc_shared(4096 * 2)?;
        let attn_gsum = ctx.alloc_shared(64 * 4)?;
        let router_logits = ctx.alloc_shared(256 * 4)?;
        let shared_logit = ctx.alloc_shared(64)?;
        let inter = ctx.alloc_shared(4608 * 2)?;
        let final_half = ctx.alloc_shared(HIDDEN_SIZE * 2)?;
        let final_gsum = ctx.alloc_shared(32 * 4)?;

        let desc_buf = ctx.alloc_shared(std::mem::size_of::<Qwen4MtpDesc>())?;
        buf_slice_mut::<Qwen4MtpDesc>(&desc_buf, 1)[0] = Qwen4MtpDesc {
            embed_p: embed_packed_addr,
            pre_fc_norm_emb: weights.pre_fc_norm_emb,
            pre_fc_norm_hid: weights.pre_fc_norm_hid,
            fc_emb_p: weights.fc_emb.packed,
            fc_hid_p: weights.fc_hid.packed,
            attn_hc_norm: weights.attn_hc_norm,
            attn_hc_down: weights.attn_hc_down.packed,
            attn_hc_up: weights.attn_hc_up.packed,
            mlp_hc_norm: weights.mlp_hc_norm,
            mlp_hc_down: weights.mlp_hc_down.packed,
            mlp_hc_up: weights.mlp_hc_up.packed,
            final_hc_norm: weights.final_hc_norm,
            final_hc_down: weights.final_hc_down.packed,
            final_hc_up: weights.final_hc_up.packed,
            q_p: weights.q_proj.packed,
            k_p: weights.k_proj.packed,
            v_p: weights.v_proj.packed,
            idx_qk_p: weights.idx_qk_proj.packed,
            o_p: weights.o_proj.packed,
            q_norm: weights.q_norm,
            k_norm: weights.k_norm,
            idx_q_norm: weights.idx_q_norm,
            idx_k_norm: weights.idx_k_norm,
            router_fp16: weights.router_fp16,
            sw_gate_up_p: weights.sw_gate_up.packed,
            sw_down_p: weights.sw_down.packed,
            sh_gate_up_p: weights.sh_gate_up.packed,
            sh_down_p: weights.sh_down.packed,
            k_cache: k_cache.gpuAddress(),
            v_cache: v_cache.gpuAddress(),
            idx_raw_k: idx_raw_k.gpuAddress(),
            idx_blk_k: idx_blk_k.gpuAddress(),
            e_norm_half: e_norm_half.gpuAddress(),
            e_norm_gsum: e_norm_gsum.gpuAddress(),
            h_norm_half: h_norm_half.gpuAddress(),
            h_norm_gsum: h_norm_gsum.gpuAddress(),
            e_proj: e_proj.gpuAddress(),
            hidden_hc: hidden_hc.gpuAddress(),
            hc_normed: hc_normed.gpuAddress(),
            hc_down_out: hc_down_out.gpuAddress(),
            hc_inject: hc_inject.gpuAddress(),
            x_in: x_in.gpuAddress(),
            qkv: qkv.gpuAddress(),
            k_tmp: k_tmp.gpuAddress(),
            v_tmp: v_tmp.gpuAddress(),
            idx_qk: idx_qk.gpuAddress(),
            idx_q_rope: idx_q_rope.gpuAddress(),
            qsa_blocks: qsa_blocks.gpuAddress(),
            qsa_scores: qsa_scores.gpuAddress(),
            q_rope: q_rope.gpuAddress(),
            attn_half: attn_half.gpuAddress(),
            attn_gsum: attn_gsum.gpuAddress(),
            router_logits: router_logits.gpuAddress(),
            shared_logit: shared_logit.gpuAddress(),
            inter: inter.gpuAddress(),
            final_half: final_half.gpuAddress(),
            final_gsum: final_gsum.gpuAddress(),
        };

        let last_h_buf = ctx.alloc_shared_zeroed(HC_DIM * 4)?;
        let sync_toks = ctx.alloc_shared_zeroed(MAX_CHAIN_SLOTS * 64)?;
        let sync_h = ctx.alloc_shared_zeroed(MAX_CHAIN_SLOTS * HC_DIM * 4)?;
        let draft_toks = ctx.alloc_shared_zeroed(6 * 64)?;
        let draft_probs = ctx.alloc_shared_zeroed(6 * 64)?;
        let argmax_part_sum = ctx.alloc_shared_zeroed(64 * 4)?;
        let argmax_part_val2 = ctx.alloc_shared_zeroed(64 * 4)?;
        let argmax_part_idx2 = ctx.alloc_shared_zeroed(64 * 4)?;
        let draft_state = ctx.alloc_shared_zeroed(64)?;
        let indirect_args = ctx.alloc_shared_zeroed(16 * 16)?;
        let am_args_buf = ctx.alloc_shared_zeroed(6 * 64)?;
        let dvocab_ids = ctx.alloc_shared_zeroed(MAX_DVOCAB_ENTRIES * 4)?;
        let grid_bars = ctx.alloc_shared_zeroed(MAX_CHAIN_SLOTS * 256)?;
        let step_args = ctx.alloc_shared_zeroed(MAX_CHAIN_SLOTS * 64)?;

        let pf_toks = ctx.alloc_shared(prefill_chunk * 4)?;
        let pf_h_in = ctx.alloc_shared(prefill_chunk * HC_DIM * 4)?;
        let pf_e_norm = ctx.alloc_shared(prefill_chunk * HIDDEN_SIZE * 4)?;
        let pf_h_norm = ctx.alloc_shared(prefill_chunk * HC_DIM * 4)?;
        let pf_e_proj = ctx.alloc_shared(prefill_chunk * HIDDEN_SIZE * 4)?;
        let pf_batch_args = ctx.alloc_shared(64)?;

        ctx.commit_residency();

        Ok(Self {
            weights,
            max_seq,
            pos: 0,
            has_last_h: false,
            last_h_cpu: vec![0.0f32; HC_DIM],
            pending_sync: Vec::with_capacity(8),
            p_step,
            p_prep_batch,
            p_add_eproj,
            p_lm_head_h4,
            p_argmax_prob_part,
            p_argmax_prob_final,
            k_cache,
            v_cache,
            idx_raw_k,
            idx_blk_k,
            desc_buf,
            e_norm_half,
            e_norm_gsum,
            h_norm_half,
            h_norm_gsum,
            e_proj,
            hidden_hc,
            hc_normed,
            hc_down_out,
            hc_inject,
            x_in,
            qkv,
            k_tmp,
            v_tmp,
            idx_qk,
            idx_q_rope,
            qsa_blocks,
            qsa_scores,
            q_rope,
            attn_half,
            attn_gsum,
            router_logits,
            shared_logit,
            inter,
            final_half,
            final_gsum,
            last_h_buf,
            sync_toks,
            sync_h,
            draft_toks,
            draft_probs,
            argmax_part_sum,
            argmax_part_val2,
            argmax_part_idx2,
            draft_state,
            indirect_args,
            am_args_buf,
            dvocab_ids,
            dvocab_len: 0,
            dvocab_active: false,
            grid_bars,
            step_args,
            pf_toks,
            pf_h_in,
            pf_e_norm,
            pf_h_norm,
            pf_e_proj,
            pf_batch_args,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.has_last_h = false;
        self.pending_sync.clear();
    }

    pub fn set_last_h_from_buf(&mut self, buf: &ProtocolObject<dyn MTLBuffer>, float_offset: usize) {
        let src = buf_slice::<f32>(buf, float_offset + HC_DIM);
        let h_slice = &src[float_offset..float_offset + HC_DIM];
        self.last_h_cpu.copy_from_slice(h_slice);
        buf_slice_mut::<f32>(&self.last_h_buf, HC_DIM).copy_from_slice(h_slice);
        self.has_last_h = true;
    }

    pub fn snapshot(&self) -> crate::mtp::MtpSnapshot {
        let kv_len = self.pos as usize;
        let head_stride = self.max_seq * 256 * 2;
        let head_copy = kv_len * 256 * 2;
        let raw_k_bytes = kv_len * 128 * 2;
        let blk_k_bytes = (kv_len / 4) * 128 * 2;
        let mut kv_k = vec![0u8; 2 * head_copy + raw_k_bytes];
        let mut kv_v = vec![0u8; 2 * head_copy + blk_k_bytes];
        if kv_len > 0 {
            unsafe {
                let ksrc = self.k_cache.contents().as_ptr() as *const u8;
                let vsrc = self.v_cache.contents().as_ptr() as *const u8;
                for h in 0..2 {
                    std::ptr::copy_nonoverlapping(ksrc.add(h * head_stride), kv_k.as_mut_ptr().add(h * head_copy), head_copy);
                    std::ptr::copy_nonoverlapping(vsrc.add(h * head_stride), kv_v.as_mut_ptr().add(h * head_copy), head_copy);
                }
                std::ptr::copy_nonoverlapping(
                    self.idx_raw_k.contents().as_ptr() as *const u8,
                    kv_k.as_mut_ptr().add(2 * head_copy),
                    raw_k_bytes,
                );
                if blk_k_bytes > 0 {
                    std::ptr::copy_nonoverlapping(
                        self.idx_blk_k.contents().as_ptr() as *const u8,
                        kv_v.as_mut_ptr().add(2 * head_copy),
                        blk_k_bytes,
                    );
                }
            }
        }
        crate::mtp::MtpSnapshot {
            pos: kv_len,
            has_last_h: self.has_last_h,
            last_h: self.last_h_cpu.clone(),
            kv_k,
            kv_v,
        }
    }

    pub fn restore(&mut self, snap: &crate::mtp::MtpSnapshot) {
        self.pos = snap.pos as u32;
        self.has_last_h = snap.has_last_h;
        self.pending_sync.clear();
        if snap.last_h.len() == HC_DIM {
            self.last_h_cpu.copy_from_slice(&snap.last_h);
            buf_slice_mut::<f32>(&self.last_h_buf, HC_DIM).copy_from_slice(&snap.last_h);
        }
        let head_stride = self.max_seq * 256 * 2;
        let head_copy = snap.pos * 256 * 2;
        let raw_k_bytes = snap.pos * 128 * 2;
        let blk_k_bytes = (snap.pos / 4) * 128 * 2;
        if snap.pos > 0 && snap.kv_k.len() >= 2 * head_copy + raw_k_bytes {
            unsafe {
                let kdst = self.k_cache.contents().as_ptr() as *mut u8;
                let vdst = self.v_cache.contents().as_ptr() as *mut u8;
                for h in 0..2 {
                    std::ptr::copy_nonoverlapping(snap.kv_k.as_ptr().add(h * head_copy), kdst.add(h * head_stride), head_copy);
                    std::ptr::copy_nonoverlapping(snap.kv_v.as_ptr().add(h * head_copy), vdst.add(h * head_stride), head_copy);
                }
                std::ptr::copy_nonoverlapping(
                    snap.kv_k.as_ptr().add(2 * head_copy),
                    self.idx_raw_k.contents().as_ptr() as *mut u8,
                    raw_k_bytes,
                );
                if blk_k_bytes > 0 && snap.kv_v.len() >= 2 * head_copy + blk_k_bytes {
                    std::ptr::copy_nonoverlapping(
                        snap.kv_v.as_ptr().add(2 * head_copy),
                        self.idx_blk_k.contents().as_ptr() as *mut u8,
                        blk_k_bytes,
                    );
                }
            }
        }
    }

    pub fn prepare_dvocab(
        &mut self,
        prompt_tokens: &[u32],
        eos_ids: &[u32],
        vocab_size: usize,
        requested_limit: u32,
    ) -> u32 {
        let full = vocab_size as u32;
        if requested_limit == 0 || requested_limit >= full || requested_limit as usize >= MAX_DVOCAB_ENTRIES {
            self.dvocab_active = false;
            self.dvocab_len = full;
            return full;
        }
        let mut extras: Vec<u32> = Vec::with_capacity(128);
        for &e in eos_ids {
            if e >= requested_limit && e < full {
                extras.push(e);
            }
        }
        if full > 248_044 {
            for t in 248_044u32..full.min(248_072) {
                if t >= requested_limit {
                    extras.push(t);
                }
            }
        }
        for &t in prompt_tokens {
            if t >= requested_limit && t < full {
                extras.push(t);
            }
        }
        extras.sort_unstable();
        extras.dedup();
        let max_extras = MAX_DVOCAB_ENTRIES.saturating_sub(requested_limit as usize);
        extras.truncate(max_extras);

        let total = requested_limit as usize + extras.len();
        let dst = buf_slice_mut::<u32>(&self.dvocab_ids, total);
        for i in 0..(requested_limit as usize) {
            dst[i] = i as u32;
        }
        dst[requested_limit as usize..total].copy_from_slice(&extras);
        self.dvocab_len = total as u32;
        self.dvocab_active = true;
        self.dvocab_len
    }

    /// Run pending KV syncs + `draft_k` (1..=5) chained draft steps in ONE single Metal 4 command buffer
    /// with GPU-side indirect early stop!
    #[allow(clippy::too_many_arguments)]
    pub fn sync_and_draft_chain(
        &mut self,
        ctx: &mut Metal4Context,
        lm_head_packed: u64,
        logits_buf: &ProtocolObject<dyn MTLBuffer>,
        part_val_buf: &ProtocolObject<dyn MTLBuffer>,
        part_idx_buf: &ProtocolObject<dyn MTLBuffer>,
        vocab_size: usize,
        eps: f32,
        start_tok: u32,
        draft_k: usize,
        min_cont_probs: &[f32; 5],
    ) -> Result<Vec<MtpDraftCand>, String> {
        let draft_k = draft_k.clamp(1, 5);
        // If long consecutive N-gram streaks queued more sync tokens than fit in one chain,
        // flush excess KV-sync steps in lightweight batches first (never overflow MAX_CHAIN_SLOTS!).
        while self.pending_sync.len() + draft_k > MAX_CHAIN_SLOTS {
            let chunk_n = self.pending_sync.len().min(MAX_CHAIN_SLOTS);
            if self.pos as usize + chunk_n > self.max_seq {
                self.pending_sync.clear();
                return Ok(Vec::new());
            }
            let sync_toks_ptr = self.sync_toks.contents().as_ptr() as *mut u8;
            let sync_h_slice = buf_slice_mut::<f32>(&self.sync_h, chunk_n * HC_DIM);
            let sargs_ptr = self.step_args.contents().as_ptr() as *mut u8;
            unsafe {
                std::ptr::write_bytes(self.grid_bars.contents().as_ptr() as *mut u8, 0, chunk_n * 256);
            }
            for i in 0..chunk_n {
                let (tok, ref h) = self.pending_sync[i];
                unsafe {
                    *(sync_toks_ptr.add(i * 64) as *mut u32) = tok;
                    *(sargs_ptr.add(i * 64) as *mut Qwen4MtpStepArgs) = Qwen4MtpStepArgs {
                        pos: self.pos + i as u32,
                        max_seq: self.max_seq as u32,
                        write_final_norm: 0,
                        eps,
                    };
                }
                sync_h_slice[i * HC_DIM..(i + 1) * HC_DIM].copy_from_slice(h);
            }
            let dispatch_tgs = (ctx.persistent_tgs & !3).max(16);
            let cb = ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("q4 mtp sync flush encoder failed")?;
            enc.setComputePipelineState(&self.p_step);
            for i in 0..chunk_n {
                ctx.bind_buf(&self.desc_buf, 0, 0);
                ctx.bind_buf(&self.sync_toks, (i * 64) as u64, 1);
                ctx.bind_buf(&self.sync_h, (i * HC_DIM * 4) as u64, 2);
                ctx.bind_buf(&self.grid_bars, (i * 256) as u64, 3);
                ctx.bind_buf(&self.step_args, (i * 64) as u64, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dispatch_tgs, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);
            }
            enc.endEncoding();
            ctx.submit_and_wait4(&cb)?;
            self.pos += chunk_n as u32;
            self.pending_sync.drain(0..chunk_n);
        }

        let n_sync = self.pending_sync.len();
        if self.pos as usize + n_sync + draft_k > self.max_seq {
            return Ok(Vec::new());
        }

        // 1. Stage pending sync tokens & h_hc states
        let sync_toks_ptr = self.sync_toks.contents().as_ptr() as *mut u8;
        let sync_h_slice = buf_slice_mut::<f32>(&self.sync_h, MAX_CHAIN_SLOTS * HC_DIM);
        for (i, (tok, h)) in self.pending_sync.iter().enumerate() {
            unsafe { *(sync_toks_ptr.add(i * 64) as *mut u32) = *tok; }
            sync_h_slice[i * HC_DIM..(i + 1) * HC_DIM].copy_from_slice(h);
        }
        // Start token at slot `n_sync`
        unsafe { *(sync_toks_ptr.add(n_sync * 64) as *mut u32) = start_tok; }

        // Zero grid barriers + draft state + draft outputs
        let total_steps = n_sync + draft_k;
        unsafe {
            std::ptr::write_bytes(self.grid_bars.contents().as_ptr() as *mut u8, 0, total_steps * 256);
            std::ptr::write_bytes(self.draft_toks.contents().as_ptr() as *mut u8, 0, draft_k * 64);
            std::ptr::write_bytes(self.draft_probs.contents().as_ptr() as *mut u8, 0, draft_k * 64);
        }
        buf_slice_mut::<Q4MtpDraftState>(&self.draft_state, 1)[0] = Q4MtpDraftState {
            abort_flag: 0,
            cum_p: 1.0,
            tree_ready: 0,
            _pad: 0,
        };

        let dispatch_tgs = (ctx.persistent_tgs & !3).max(16);
        let eff_vocab = if self.dvocab_active && self.dvocab_len > 0 {
            self.dvocab_len
        } else {
            vocab_size as u32
        };
        let lm_tgs = ((eff_vocab as usize) + 15) / 16;

        // Pre-populate indirect dispatch args for d=1..4 (each step has 4 dispatches: step, lm_head, argmax_part, argmax_final)
        let ind = buf_slice_mut::<u32>(&self.indirect_args, 16 * 4);
        for d in 1..5usize {
            let base = (d - 1) * 16;
            // slot 0: q4_mtp_step_persistent
            ind[base + 0] = dispatch_tgs as u32; ind[base + 1] = 1; ind[base + 2] = 1; ind[base + 3] = 0;
            // slot 1: q4_mtp_lm_head_h4
            ind[base + 4] = lm_tgs as u32; ind[base + 5] = 1; ind[base + 6] = 1; ind[base + 7] = 0;
            // slot 2: q4_mtp_argmax_prob_part
            ind[base + 8] = 64; ind[base + 9] = 1; ind[base + 10] = 1; ind[base + 11] = 0;
            // slot 3: q4_mtp_argmax_prob_final
            ind[base + 12] = 1; ind[base + 13] = 1; ind[base + 14] = 1; ind[base + 15] = 0;
        }

        // Write step_args & argmax_args
        let sargs_ptr = self.step_args.contents().as_ptr() as *mut u8;
        let am_ptr = self.am_args_buf.contents().as_ptr() as *mut u8;
        let mut cur_pos = self.pos;
        for i in 0..n_sync {
            unsafe {
                *(sargs_ptr.add(i * 64) as *mut Qwen4MtpStepArgs) = Qwen4MtpStepArgs {
                    pos: cur_pos,
                    max_seq: self.max_seq as u32,
                    write_final_norm: 0,
                    eps,
                };
            }
            cur_pos += 1;
        }
        for d in 0..draft_k {
            let slot = n_sync + d;
            unsafe {
                *(sargs_ptr.add(slot * 64) as *mut Qwen4MtpStepArgs) = Qwen4MtpStepArgs {
                    pos: cur_pos,
                    max_seq: self.max_seq as u32,
                    write_final_norm: 1,
                    eps,
                };
                *(am_ptr.add(d * 64) as *mut Q4MtpArgmaxArgs) = Q4MtpArgmaxArgs {
                    vocab_size: eff_vocab,
                    step_idx: d as u32,
                    min_cont_prob: min_cont_probs[d],
                    min_tree_sum: 0.74,
                    use_dvocab: if self.dvocab_active { 1 } else { 0 },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
            }
            cur_pos += 1;
        }

        let cb = ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("q4 mtp encoder failed")?;

        // 1. Encode KV-sync steps (early exit after KV/indexer write -> ~0.08ms each!)
        if n_sync > 0 {
            enc.setComputePipelineState(&self.p_step);
            for i in 0..n_sync {
                ctx.bind_buf(&self.desc_buf, 0, 0);
                ctx.bind_buf(&self.sync_toks, (i * 64) as u64, 1);
                ctx.bind_buf(&self.sync_h, (i * HC_DIM * 4) as u64, 2);
                ctx.bind_buf(&self.grid_bars, (i * 256) as u64, 3);
                ctx.bind_buf(&self.step_args, (i * 64) as u64, 4);
                enc.setArgumentTable(Some(&ctx.arg_table));
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dispatch_tgs, 1, 1), mtl_size(256, 1, 1));
                ctx.barrier_dispatch(&enc);
            }
        }

        // 2. Encode chained draft steps d = 0..draft_k (d >= 1 uses indirect dispatch for zero-cost GPU early stop!)
        for d in 0..draft_k {
            let slot = n_sync + d;
            let use_ind = d >= 1;
            let ind_base = ((d.saturating_sub(1)) * 64) as u64;

            // 2a. MTP Persistent Layer Step
            enc.setComputePipelineState(&self.p_step);
            ctx.bind_buf(&self.desc_buf, 0, 0);
            if d == 0 {
                ctx.bind_buf(&self.sync_toks, (n_sync * 64) as u64, 1);
                ctx.bind_buf(&self.last_h_buf, 0, 2);
            } else {
                ctx.bind_buf(&self.draft_toks, ((d - 1) * 64) as u64, 1);
                ctx.bind_buf(&self.hidden_hc, 0, 2);
            }
            ctx.bind_buf(&self.grid_bars, (slot * 256) as u64, 3);
            ctx.bind_buf(&self.step_args, (slot * 64) as u64, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            if use_ind {
                unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                        self.indirect_args.gpuAddress() + ind_base,
                        mtl_size(256, 1, 1),
                    );
                }
            } else {
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(dispatch_tgs, 1, 1), mtl_size(256, 1, 1));
            }
            ctx.barrier_dispatch(&enc);

            // 2b. Fast Half4 LM Head (Trimmed Draft Vocab!)
            enc.setComputePipelineState(&self.p_lm_head_h4);
            ctx.bind_addr(lm_head_packed, 0);
            ctx.bind_buf(&self.final_half, 0, 1);
            ctx.bind_buf(&self.final_gsum, 0, 2);
            ctx.bind_buf(logits_buf, 0, 3);
            ctx.bind_buf(&self.am_args_buf, (d * 64) as u64, 4);
            ctx.bind_buf(&self.dvocab_ids, 0, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            if use_ind {
                unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                        self.indirect_args.gpuAddress() + ind_base + 16,
                        mtl_size(128, 1, 1),
                    );
                }
            } else {
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(lm_tgs, 1, 1), mtl_size(128, 1, 1));
            }
            ctx.barrier_dispatch(&enc);

            // 2c. Top-2 Argmax + Softmax Partial
            enc.setComputePipelineState(&self.p_argmax_prob_part);
            ctx.bind_buf(logits_buf, 0, 0);
            ctx.bind_buf(part_val_buf, 0, 1);
            ctx.bind_buf(part_idx_buf, 0, 2);
            ctx.bind_buf(&self.argmax_part_sum, 0, 3);
            ctx.bind_buf(&self.argmax_part_val2, 0, 4);
            ctx.bind_buf(&self.argmax_part_idx2, 0, 5);
            ctx.bind_buf(&self.am_args_buf, (d * 64) as u64, 6);
            enc.setArgumentTable(Some(&ctx.arg_table));
            if use_ind {
                unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                        self.indirect_args.gpuAddress() + ind_base + 32,
                        mtl_size(256, 1, 1),
                    );
                }
            } else {
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(64, 1, 1), mtl_size(256, 1, 1));
            }
            ctx.barrier_dispatch(&enc);

            // 2d. Top-2 Argmax Final + GPU-side Early Stop
            enc.setComputePipelineState(&self.p_argmax_prob_final);
            ctx.bind_buf(part_val_buf, 0, 0);
            ctx.bind_buf(part_idx_buf, 0, 1);
            ctx.bind_buf(&self.argmax_part_sum, 0, 2);
            ctx.bind_buf(&self.argmax_part_val2, 0, 3);
            ctx.bind_buf(&self.argmax_part_idx2, 0, 4);
            ctx.bind_buf(&self.draft_toks, (d * 64) as u64, 5);
            ctx.bind_buf(&self.draft_probs, (d * 64) as u64, 6);
            ctx.bind_buf(&self.am_args_buf, (d * 64) as u64, 7);
            ctx.bind_buf(&self.draft_state, 0, 8);
            ctx.bind_buf(&self.indirect_args, 0, 9);
            ctx.bind_buf(&self.dvocab_ids, 0, 10);
            enc.setArgumentTable(Some(&ctx.arg_table));
            if use_ind {
                unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                        self.indirect_args.gpuAddress() + ind_base + 48,
                        mtl_size(64, 1, 1),
                    );
                }
            } else {
                enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(64, 1, 1));
            }
            if d + 1 < draft_k {
                ctx.barrier_dispatch(&enc);
            }
        }

        enc.endEncoding();
        ctx.submit_and_wait4(&cb)?;

        // Pending syncs + d=0 are now permanently in MTP KV cache; d>=1 speculative slots are overwritten on next turn!
        self.pos += (n_sync + 1) as u32;
        self.pending_sync.clear();

        let toks_ptr = self.draft_toks.contents().as_ptr() as *const u8;
        let probs_ptr = self.draft_probs.contents().as_ptr() as *const u8;
        let mut out = Vec::with_capacity(draft_k);
        for d in 0..draft_k {
            let (t1, t2, p1, p2) = unsafe {
                let tp = toks_ptr.add(d * 64) as *const u32;
                let pp = probs_ptr.add(d * 64) as *const f32;
                (*tp, *tp.add(1), *pp, *pp.add(1))
            };
            if p1 <= 0.0 && d > 0 {
                break;
            }
            out.push(MtpDraftCand { tok1: t1, p1, tok2: t2, p2 });
        }
        Ok(out)
    }
}
