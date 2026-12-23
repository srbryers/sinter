use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLComputePipelineState,
};
use serde::Serialize;

use crate::metal4::{buf_slice, buf_slice_mut, mtl_size, ComputeEncoder, DeviceSummary, Metal4Context};

const PHASE0_SHADER: &str = include_str!("../shaders/phase0.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct MatvecArgs {
    m: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsArgs {
    n: u32,
    steps: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeArgs {
    h: u32,
    i: u32,
    num_experts: u32,
    num_layers: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeltaNetArgs {
    num_k_heads: u32,
    num_v_heads: u32,
    head_dim: u32,
    ring_pos: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GridBarrier {
    count: u32,
    epoch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeLayerDesc {
    gate_w: u64,
    gate_s: u64,
    gate_b: u64,
    up_w: u64,
    up_s: u64,
    up_b: u64,
    down_w: u64,
    down_s: u64,
    down_b: u64,
    top_ids: u64,
    top_weights: u64,
    gate_packed: u64,
    up_packed: u64,
    down_packed: u64,
}

#[derive(Debug, Serialize)]
pub struct VerificationCheck {
    pub name: String,
    pub max_abs_err: f64,
    pub cosine_sim: f64,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Serialize)]
pub struct BandwidthResult {
    pub layout: String,
    pub working_set_bytes: u64,
    pub wall_1x_ms: f64,
    pub diff_ms: f64,
    pub min_1x_ms: f64,
    pub wall_1x_gbps: f64,
    pub diff_gbps: f64,
    pub peak_1x_gbps: f64,
}

#[derive(Debug, Serialize)]
pub struct SpeculativeBatch4Result {
    pub working_set_bytes: u64,
    pub diff_ms: f64,
    pub effective_weight_gbps: f64,
    pub batch4_vs_batch1_time_ratio: f64,
    pub speedup_at_3_accepted: f64,
}

#[derive(Debug, Serialize)]
pub struct DispatchTaxResult {
    pub m3_800_dispatches_ms: f64,
    pub m4_80_encoder_barriers_ms: f64,
    pub m4_120_encoder_barriers_ms: f64,
    pub persistent_80_grid_barriers_ms: f64,
    pub persistent_120_grid_barriers_ms: f64,
    pub persistent_vs_m4_encoder_speedup: f64,
    pub persistent_vs_m3_speedup: f64,
}

#[derive(Debug, Serialize)]
pub struct PersistentMoeResult {
    pub layout: String,
    pub num_tgs: usize,
    pub num_experts: usize,
    pub active_bytes_40_layers: u64,
    pub wall_1x_ms: f64,
    pub diff_ms: f64,
    pub us_per_layer: f64,
    pub achieved_gbps: f64,
}

#[derive(Debug, Serialize)]
pub struct DeltaNetBenchResult {
    pub num_layers: usize,
    pub state_bytes_total: u64,
    pub diff_ms: f64,
    pub us_per_layer: f64,
    pub achieved_gbps: f64,
}

#[derive(Debug, Serialize)]
pub struct Phase0Report {
    pub device_name: String,
    pub backend: String,
    pub supports_apple9: bool,
    pub supports_metal4: bool,
    pub persistent_api_supported: bool,
    pub timestamp_freq_hz: u64,
    pub working_set_mb: u64,
    pub checks: Vec<VerificationCheck>,
    pub failure_control_passed: bool,
    pub raw_dram_shared_gbps: f64,
    pub raw_dram_private_gbps: f64,
    pub bandwidth_mlx_shared: BandwidthResult,
    pub bandwidth_packed_shared: BandwidthResult,
    pub bandwidth_packed_private: BandwidthResult,
    pub speculative_batch4: SpeculativeBatch4Result,
    pub dispatch_tax: DispatchTaxResult,
    pub persistent_moe_mlx: PersistentMoeResult,
    pub persistent_moe_packed: PersistentMoeResult,
    pub nonpersist_moe_packed: PersistentMoeResult,
    pub deltanet: DeltaNetBenchResult,
    pub projected_mlx_token_ms: f64,
    pub projected_mlx_tok_s: f64,
    pub projected_packed_token_ms: f64,
    pub projected_packed_tok_s: f64,
    pub projected_best_single_ms: f64,
    pub projected_best_single_tok_s: f64,
    pub projected_speculative_3tok_s: f64,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    let rounded = mant + 0x1000;
    if rounded >= 0x0080_0000 {
        return sign | (((new_exp + 1) as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

fn prepare_prescaled_x(raw_x: &[f32], k: usize, batch: usize) -> (Vec<f32>, Vec<f32>) {
    const INV_POW: [f32; 4] = [1.0, 1.0 / 16.0, 1.0 / 256.0, 1.0 / 4096.0];
    let groups = k / 64;
    let mut scaled = vec![0.0f32; batch * k];
    let mut gsum = vec![0.0f32; batch * groups];
    for b in 0..batch {
        for g in 0..groups {
            let mut s = 0.0f32;
            for i in 0..64 {
                let idx = b * k + g * 64 + i;
                let v = raw_x[idx];
                s += v;
                scaled[idx] = v * INV_POW[i & 3];
            }
            gsum[b * groups + g] = s;
        }
    }
    (scaled, gsum)
}

fn cosine_similarity(a: &[f32], b: &[f64]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        dot += xf * y;
        na += xf * xf;
        nb += y * y;
        let err = (xf - y).abs();
        if err > max_err {
            max_err = err;
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);
    (max_err, cos)
}

fn fill_args<T: Copy>(ctx: &Metal4Context, val: T) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
    let buf = ctx.alloc_shared(std::mem::size_of::<T>().max(64))?;
    buf_slice_mut::<T>(&buf, 1)[0] = val;
    Ok(buf)
}

fn alloc_private_filled(ctx: &Metal4Context, bytes: usize, tag: u8) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
    let buf = ctx.alloc_private(bytes)?;
    let cb = ctx.new_command_buffer3()?;
    let blit = cb.blitCommandEncoder().ok_or("blitCommandEncoder failed")?;
    blit.fillBuffer_range_value(&buf, objc2_foundation::NSRange::new(0, bytes), tag);
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    Ok(buf)
}

fn median_min(vals: &mut [f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let min = vals[0];
    let med = if vals.len() % 2 == 1 {
        vals[vals.len() / 2]
    } else {
        0.5 * (vals[vals.len() / 2 - 1] + vals[vals.len() / 2])
    };
    (med, min)
}

// Physically sound differential GPU timer:
// Measures wall(3 back-to-back passes in 1 CB) - wall(1 pass in 1 CB) / 2,
// cancelling CPU commit + MTLSharedEvent wake-up jitter with zero hardware counter quirks.
fn time_differential<F>(
    ctx: &mut Metal4Context,
    warmup: usize,
    samples: usize,
    mut encode_once: F,
) -> Result<(f64, f64, f64), String>
where
    F: FnMut(&Metal4Context, &ComputeEncoder),
{
    let mut t1_vec = Vec::with_capacity(samples);
    let mut t3_vec = Vec::with_capacity(samples);

    for iter in 0..(warmup + samples) {
        // 1x pass
        let cb1 = ctx.new_command_buffer4()?;
        let enc1 = cb1.computeCommandEncoder().ok_or("encoder failed")?;
        encode_once(ctx, &enc1);
        enc1.endEncoding();
        let s1 = Instant::now();
        ctx.submit_and_wait4(&cb1)?;
        let d1 = s1.elapsed().as_secs_f64() * 1000.0;

        // 3x back-to-back passes in 1 command buffer (separated by barrier so all 3 execute sequentially)
        let cb3 = ctx.new_command_buffer4()?;
        let enc3 = cb3.computeCommandEncoder().ok_or("encoder failed")?;
        for rep in 0..3 {
            encode_once(ctx, &enc3);
            if rep < 2 {
                ctx.barrier_dispatch(&enc3);
            }
        }
        enc3.endEncoding();
        let s3 = Instant::now();
        ctx.submit_and_wait4(&cb3)?;
        let d3 = s3.elapsed().as_secs_f64() * 1000.0;

        if iter >= warmup {
            t1_vec.push(d1);
            t3_vec.push(d3);
        }
    }
    let (med1, min1) = median_min(&mut t1_vec);
    let (med3, _) = median_min(&mut t3_vec);
    let diff = ((med3 - med1) * 0.5).max(0.001);
    Ok((med1, diff, min1))
}

fn verify_q4_and_batch4(
    ctx: &mut Metal4Context,
    p_mlx: &ProtocolObject<dyn MTLComputePipelineState>,
    p_packed: &ProtocolObject<dyn MTLComputePipelineState>,
    p_mat4: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Result<(Vec<VerificationCheck>, bool), String> {
    const M: usize = 128;
    const K: usize = 2048;
    const GROUPS: usize = K / 64;
    const WORDS: usize = K / 8;

    let mut rng = Rng::new(0xA11CE_0001);
    let w_buf = ctx.alloc_shared(M * WORDS * 4)?;
    let s_buf = ctx.alloc_shared(M * GROUPS * 2)?;
    let b_buf = ctx.alloc_shared(M * GROUPS * 2)?;
    let packed_buf = ctx.alloc_shared(M * (GROUPS * 4 + WORDS * 4))?;
    let xs_buf = ctx.alloc_shared(4 * K * 4)?;
    let xg_buf = ctx.alloc_shared(4 * GROUPS * 4)?;
    let y_mlx = ctx.alloc_shared(M * 4)?;
    let y_pak = ctx.alloc_shared(M * 4)?;
    let y_b4 = ctx.alloc_shared(4 * M * 4)?;
    let args = fill_args(ctx, MatvecArgs { m: M as u32, k: K as u32 })?;

    let w_sl = buf_slice_mut::<u32>(&w_buf, M * WORDS);
    let s_sl = buf_slice_mut::<u16>(&s_buf, M * GROUPS);
    let b_sl = buf_slice_mut::<u16>(&b_buf, M * GROUPS);
    let p_sl = buf_slice_mut::<u8>(&packed_buf, M * (GROUPS * 4 + WORDS * 4));

    let raw_x: Vec<f32> = (0..(4 * K)).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let (x_scaled, x_gsum) = prepare_prescaled_x(&raw_x, K, 4);
    buf_slice_mut::<f32>(&xs_buf, 4 * K).copy_from_slice(&x_scaled);
    buf_slice_mut::<f32>(&xg_buf, 4 * GROUPS).copy_from_slice(&x_gsum);

    let row_bytes = GROUPS * 4 + WORDS * 4;
    for r in 0..M {
        let p_row = &mut p_sl[r * row_bytes..(r + 1) * row_bytes];
        for g in 0..GROUPS {
            let s_bf = f32_to_bf16(rng.next_f32(0.002, 0.025));
            let b_bf = f32_to_bf16(rng.next_f32(-0.12, -0.02));
            s_sl[r * GROUPS + g] = s_bf;
            b_sl[r * GROUPS + g] = b_bf;
            p_row[g * 4..g * 4 + 2].copy_from_slice(&s_bf.to_le_bytes());
            p_row[g * 4 + 2..g * 4 + 4].copy_from_slice(&b_bf.to_le_bytes());
        }
        for j in 0..WORDS {
            let word = rng.next_u32();
            w_sl[r * WORDS + j] = word;
            let off = GROUPS * 4 + j * 4;
            p_row[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    ctx.commit_residency();

    let mut ref_b4 = vec![0.0f64; 4 * M];
    for tok in 0..4 {
        for r in 0..M {
            let mut acc = 0.0f64;
            for g in 0..GROUPS {
                let s = bf16_to_f32(s_sl[r * GROUPS + g]) as f64;
                let b = bf16_to_f32(b_sl[r * GROUPS + g]) as f64;
                for j in 0..8 {
                    let word = w_sl[r * WORDS + g * 8 + j];
                    for nib in 0..8 {
                        let q = ((word >> (nib * 4)) & 0xF) as f64;
                        let xv = raw_x[tok * K + g * 64 + j * 8 + nib] as f64;
                        acc += (q * s + b) * xv;
                    }
                }
            }
            ref_b4[tok * M + r] = acc;
        }
    }

    let cb = ctx.new_command_buffer4()?;
    let enc = cb.computeCommandEncoder().ok_or("encoder failed")?;

    enc.setComputePipelineState(p_mlx);
    ctx.bind_buf(&w_buf, 0, 0);
    ctx.bind_buf(&s_buf, 0, 1);
    ctx.bind_buf(&b_buf, 0, 2);
    ctx.bind_buf(&xs_buf, 0, 3);
    ctx.bind_buf(&xg_buf, 0, 4);
    ctx.bind_buf(&y_mlx, 0, 5);
    ctx.bind_buf(&args, 0, 6);
    enc.setArgumentTable(Some(&ctx.arg_table));
    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(M / 16, 1, 1), mtl_size(128, 1, 1));

    enc.setComputePipelineState(p_packed);
    ctx.bind_buf(&packed_buf, 0, 0);
    ctx.bind_buf(&xs_buf, 0, 1);
    ctx.bind_buf(&xg_buf, 0, 2);
    ctx.bind_buf(&y_pak, 0, 3);
    ctx.bind_buf(&args, 0, 4);
    enc.setArgumentTable(Some(&ctx.arg_table));
    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(M / 16, 1, 1), mtl_size(128, 1, 1));

    enc.setComputePipelineState(p_mat4);
    ctx.bind_buf(&packed_buf, 0, 0);
    ctx.bind_buf(&xs_buf, 0, 1);
    ctx.bind_buf(&xg_buf, 0, 2);
    ctx.bind_buf(&y_b4, 0, 3);
    ctx.bind_buf(&args, 0, 4);
    enc.setArgumentTable(Some(&ctx.arg_table));
    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(M / 16, 1, 1), mtl_size(128, 1, 1));

    enc.endEncoding();
    ctx.submit_and_wait4(&cb)?;

    let (err_mlx, cos_mlx) = cosine_similarity(buf_slice::<f32>(&y_mlx, M), &ref_b4[..M]);
    let (err_pak, cos_pak) = cosine_similarity(buf_slice::<f32>(&y_pak, M), &ref_b4[..M]);
    let (err_b4, cos_b4) = cosine_similarity(buf_slice::<f32>(&y_b4, 4 * M), &ref_b4);

    let orig_w0 = w_sl[0];
    w_sl[0] ^= 0xF;
    let cb_bad = ctx.new_command_buffer4()?;
    let enc_bad = cb_bad.computeCommandEncoder().ok_or("encoder failed")?;
    enc_bad.setComputePipelineState(p_mlx);
    ctx.bind_buf(&w_buf, 0, 0);
    ctx.bind_buf(&s_buf, 0, 1);
    ctx.bind_buf(&b_buf, 0, 2);
    ctx.bind_buf(&xs_buf, 0, 3);
    ctx.bind_buf(&xg_buf, 0, 4);
    ctx.bind_buf(&y_mlx, 0, 5);
    ctx.bind_buf(&args, 0, 6);
    enc_bad.setArgumentTable(Some(&ctx.arg_table));
    enc_bad.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(M / 16, 1, 1), mtl_size(128, 1, 1));
    enc_bad.endEncoding();
    ctx.submit_and_wait4(&cb_bad)?;
    let (err_bad, _) = cosine_similarity(buf_slice::<f32>(&y_mlx, M), &ref_b4[..M]);
    w_sl[0] = orig_w0;
    let failure_control_passed = err_bad > 5e-3 && err_bad > err_mlx * 100.0;

    ctx.reset_residency();

    let checks = vec![
        VerificationCheck {
            name: "q4_matvec_mlx_fast".into(),
            max_abs_err: err_mlx,
            cosine_sim: cos_mlx,
            passed: err_mlx < 1e-4 && cos_mlx > 0.999999,
            detail: format!("prescaled shiftless, err={err_mlx:.2e}, fail_ctrl={err_bad:.2e}"),
        },
        VerificationCheck {
            name: "q4_matvec_packed_fast".into(),
            max_abs_err: err_pak,
            cosine_sim: cos_pak,
            passed: err_pak < 1e-4 && cos_pak > 0.999999,
            detail: format!("prescaled packed, err={err_pak:.2e}"),
        },
        VerificationCheck {
            name: "q4_mat4_speculative".into(),
            max_abs_err: err_b4,
            cosine_sim: cos_b4,
            passed: err_b4 < 1e-4 && cos_b4 > 0.999999,
            detail: format!("batch=4 4rows/SG 0-TG-SRAM, err={err_b4:.2e}"),
        },
    ];
    Ok((checks, failure_control_passed))
}

fn verify_persistent_rmsnorm(
    ctx: &mut Metal4Context,
    p_persist: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Result<VerificationCheck, String> {
    const N: usize = 2048;
    const STEPS: usize = 80;
    const NUM_TGS: usize = 60;

    let mut rng = Rng::new(0xC0DE_0080);
    let a_buf = ctx.alloc_shared(N * 4)?;
    let b_buf = ctx.alloc_shared(N * 4)?;
    let w_buf = ctx.alloc_shared(N * 2)?;
    let bar_buf = ctx.alloc_shared(64)?;
    let args = fill_args(ctx, RmsArgs { n: N as u32, steps: STEPS as u32, eps: 1e-6 })?;

    for v in buf_slice_mut::<f32>(&a_buf, N) { *v = rng.next_f32(-1.0, 1.0); }
    for v in buf_slice_mut::<u16>(&w_buf, N) { *v = f32_to_bf16(rng.next_f32(0.85, 1.15)); }
    buf_slice_mut::<GridBarrier>(&bar_buf, 1)[0] = GridBarrier { count: 0, epoch: 0 };
    ctx.commit_residency();

    let mut cur: Vec<f64> = buf_slice::<f32>(&a_buf, N).iter().map(|&v| v as f64).collect();
    let w_sl = buf_slice::<u16>(&w_buf, N);
    let mut nxt = vec![0.0f64; N];
    for _ in 0..STEPS {
        let sq: f64 = cur.iter().map(|v| v * v).sum::<f64>() / (N as f64) + 1e-6;
        let inv = 1.0 / sq.sqrt();
        for i in 0..N { nxt[i] = cur[i] * inv * (bf16_to_f32(w_sl[i]) as f64); }
        std::mem::swap(&mut cur, &mut nxt);
    }

    let cb = ctx.new_command_buffer4()?;
    let enc = cb.computeCommandEncoder().ok_or("encoder failed")?;
    enc.setComputePipelineState(p_persist);
    ctx.bind_buf(&a_buf, 0, 0);
    ctx.bind_buf(&b_buf, 0, 1);
    ctx.bind_buf(&w_buf, 0, 2);
    ctx.bind_buf(&bar_buf, 0, 3);
    ctx.bind_buf(&args, 0, 4);
    enc.setArgumentTable(Some(&ctx.arg_table));
    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(NUM_TGS, 1, 1), mtl_size(256, 1, 1));
    enc.endEncoding();
    ctx.submit_and_wait4(&cb)?;

    let out_buf = if STEPS % 2 == 0 { &a_buf } else { &b_buf };
    let (err, cos) = cosine_similarity(buf_slice::<f32>(out_buf, N), &cur);
    ctx.reset_residency();

    Ok(VerificationCheck {
        name: "persistent_grid_barrier".into(),
        max_abs_err: err,
        cosine_sim: cos,
        passed: err < 1e-4 && cos > 0.999999,
        detail: format!("60 TGs x 80 chained stages, err={err:.2e}"),
    })
}

fn verify_persistent_moe(
    ctx: &mut Metal4Context,
    p_mlx: &ProtocolObject<dyn MTLComputePipelineState>,
    p_pak: &ProtocolObject<dyn MTLComputePipelineState>,
    num_tgs: usize,
) -> Result<Vec<VerificationCheck>, String> {
    const LAYERS: usize = 3;
    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 16;
    const ACT: usize = 9;

    let mut rng = Rng::new(0x51A7_E003);
    let gu_w_len = E * I * (H / 8);
    let gu_sb_len = E * I * (H / 64);
    let d_w_len = E * H * (I / 8);
    let d_sb_len = E * H * (I / 64);
    let h_row_bytes = (H / 64) * 4 + (H / 2);
    let i_row_bytes = (I / 64) * 4 + (I / 2);

    let gw_buf = ctx.alloc_shared(gu_w_len * 4)?;
    let gs_buf = ctx.alloc_shared(gu_sb_len * 2)?;
    let gb_buf = ctx.alloc_shared(gu_sb_len * 2)?;
    let uw_buf = ctx.alloc_shared(gu_w_len * 4)?;
    let us_buf = ctx.alloc_shared(gu_sb_len * 2)?;
    let ub_buf = ctx.alloc_shared(gu_sb_len * 2)?;
    let dw_buf = ctx.alloc_shared(d_w_len * 4)?;
    let ds_buf = ctx.alloc_shared(d_sb_len * 2)?;
    let db_buf = ctx.alloc_shared(d_sb_len * 2)?;

    let gp_buf = ctx.alloc_shared(E * I * h_row_bytes)?;
    let up_buf = ctx.alloc_shared(E * I * h_row_bytes)?;
    let dp_buf = ctx.alloc_shared(E * H * i_row_bytes)?;

    let fill_pair = |w: &ProtocolObject<dyn MTLBuffer>,
                     s: &ProtocolObject<dyn MTLBuffer>,
                     b: &ProtocolObject<dyn MTLBuffer>,
                     packed: &ProtocolObject<dyn MTLBuffer>,
                     rows: usize,
                     cols: usize,
                     rng: &mut Rng| {
        let groups = cols / 64;
        let words = cols / 8;
        let row_bytes = groups * 4 + words * 4;
        let w_sl = buf_slice_mut::<u32>(w, rows * words);
        let s_sl = buf_slice_mut::<u16>(s, rows * groups);
        let b_sl = buf_slice_mut::<u16>(b, rows * groups);
        let p_sl = buf_slice_mut::<u8>(packed, rows * row_bytes);
        for r in 0..rows {
            let p_row = &mut p_sl[r * row_bytes..(r + 1) * row_bytes];
            for g in 0..groups {
                let sb = f32_to_bf16(rng.next_f32(0.001, 0.008));
                let bb = f32_to_bf16(rng.next_f32(-0.04, -0.005));
                s_sl[r * groups + g] = sb;
                b_sl[r * groups + g] = bb;
                p_row[g * 4..g * 4 + 2].copy_from_slice(&sb.to_le_bytes());
                p_row[g * 4 + 2..g * 4 + 4].copy_from_slice(&bb.to_le_bytes());
            }
            for j in 0..words {
                let word = rng.next_u32();
                w_sl[r * words + j] = word;
                let off = groups * 4 + j * 4;
                p_row[off..off + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    };

    fill_pair(&gw_buf, &gs_buf, &gb_buf, &gp_buf, E * I, H, &mut rng);
    fill_pair(&uw_buf, &us_buf, &ub_buf, &up_buf, E * I, H, &mut rng);
    fill_pair(&dw_buf, &ds_buf, &db_buf, &dp_buf, E * H, I, &mut rng);

    let top_ids = [0u32, 2, 4, 6, 8, 10, 12, 14, 15];
    let top_w = [0.16f32, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07, 0.06, 0.18];
    let ids_buf = ctx.alloc_shared(ACT * 4)?;
    let weights_buf = ctx.alloc_shared(ACT * 4)?;
    buf_slice_mut::<u32>(&ids_buf, ACT).copy_from_slice(&top_ids);
    buf_slice_mut::<f32>(&weights_buf, ACT).copy_from_slice(&top_w);

    let layers_buf = ctx.alloc_shared(LAYERS * std::mem::size_of::<MoeLayerDesc>())?;
    let desc = MoeLayerDesc {
        gate_w: gw_buf.gpuAddress(),
        gate_s: gs_buf.gpuAddress(),
        gate_b: gb_buf.gpuAddress(),
        up_w: uw_buf.gpuAddress(),
        up_s: us_buf.gpuAddress(),
        up_b: ub_buf.gpuAddress(),
        down_w: dw_buf.gpuAddress(),
        down_s: ds_buf.gpuAddress(),
        down_b: db_buf.gpuAddress(),
        top_ids: ids_buf.gpuAddress(),
        top_weights: weights_buf.gpuAddress(),
        gate_packed: gp_buf.gpuAddress(),
        up_packed: up_buf.gpuAddress(),
        down_packed: dp_buf.gpuAddress(),
    };
    for l in 0..LAYERS {
        buf_slice_mut::<MoeLayerDesc>(&layers_buf, LAYERS)[l] = desc;
    }

    let xa_buf = ctx.alloc_shared(H * 4)?;
    let xb_buf = ctx.alloc_shared(H * 4)?;
    let inter_buf = ctx.alloc_shared(ACT * I * 2)?; // half
    let bar_buf = ctx.alloc_shared(64)?;
    let args = fill_args(
        ctx,
        MoeArgs { h: H as u32, i: I as u32, num_experts: ACT as u32, num_layers: LAYERS as u32 },
    )?;

    let x0: Vec<f32> = (0..H).map(|_| rng.next_f32(-0.3, 0.3)).collect();
    ctx.commit_residency();

    let gw_sl = buf_slice::<u32>(&gw_buf, gu_w_len);
    let gs_sl = buf_slice::<u16>(&gs_buf, gu_sb_len);
    let gb_sl = buf_slice::<u16>(&gb_buf, gu_sb_len);
    let uw_sl = buf_slice::<u32>(&uw_buf, gu_w_len);
    let us_sl = buf_slice::<u16>(&us_buf, gu_sb_len);
    let ub_sl = buf_slice::<u16>(&ub_buf, gu_sb_len);
    let dw_sl = buf_slice::<u32>(&dw_buf, d_w_len);
    let ds_sl = buf_slice::<u16>(&ds_buf, d_sb_len);
    let db_sl = buf_slice::<u16>(&db_buf, d_sb_len);

    let dot_q4 = |w: &[u32], s: &[u16], b: &[u16], row_idx: usize, cols: usize, inp: &[f64]| -> f64 {
        let groups = cols / 64;
        let words = cols / 8;
        let mut acc = 0.0f64;
        for g in 0..groups {
            let sf = bf16_to_f32(s[row_idx * groups + g]) as f64;
            let bf = bf16_to_f32(b[row_idx * groups + g]) as f64;
            for j in 0..8 {
                let word = w[row_idx * words + g * 8 + j];
                for nib in 0..8 {
                    let q = ((word >> (nib * 4)) & 0xF) as f64;
                    acc += (q * sf + bf) * inp[g * 64 + j * 8 + nib];
                }
            }
        }
        acc
    };

    let mut x_cur: Vec<f64> = x0.iter().map(|&v| v as f64).collect();
    for _ in 0..LAYERS {
        let mut x_next = vec![0.0f64; H];
        for (&eid, &kw) in top_ids.iter().zip(top_w.iter()) {
            let mut inter = vec![0.0f64; I];
            for r in 0..I {
                let erow = (eid as usize) * I + r;
                let gv = dot_q4(gw_sl, gs_sl, gb_sl, erow, H, &x_cur);
                let uv = dot_q4(uw_sl, us_sl, ub_sl, erow, H, &x_cur);
                let val = (gv / (1.0 + (-gv).exp())) * uv;
                inter[r] = f16_to_f32(f32_to_f16(val as f32)) as f64;
            }
            for r in 0..H {
                let erow = (eid as usize) * H + r;
                x_next[r] += (kw as f64) * dot_q4(dw_sl, ds_sl, db_sl, erow, I, &inter);
            }
        }
        x_cur = x_next;
    }

    let mut checks = Vec::new();
    for (name, pso) in [
        ("persistent_moe_3l_mlx", p_mlx),
        ("persistent_moe_3l_packed", p_pak),
    ] {
        buf_slice_mut::<f32>(&xa_buf, H).copy_from_slice(&x0);
        buf_slice_mut::<GridBarrier>(&bar_buf, 1)[0] = GridBarrier { count: 0, epoch: 0 };

        let cb = ctx.new_command_buffer4()?;
        let enc = cb.computeCommandEncoder().ok_or("encoder failed")?;
        enc.setComputePipelineState(pso);
        ctx.bind_buf(&layers_buf, 0, 0);
        ctx.bind_buf(&xa_buf, 0, 1);
        ctx.bind_buf(&xb_buf, 0, 2);
        ctx.bind_buf(&inter_buf, 0, 3);
        ctx.bind_buf(&bar_buf, 0, 4);
        ctx.bind_buf(&args, 0, 5);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
        enc.endEncoding();
        ctx.submit_and_wait4(&cb)?;

        let out_b = if LAYERS % 2 == 0 { &xa_buf } else { &xb_buf };
        let (err, cos) = cosine_similarity(buf_slice::<f32>(out_b, H), &x_cur);
        checks.push(VerificationCheck {
            name: name.into(),
            max_abs_err: err,
            cosine_sim: cos,
            passed: err < 1e-4 && cos > 0.999999,
            detail: format!("{num_tgs} TGs x 3 layers x 9 experts, err={err:.2e}"),
        });
    }

    ctx.reset_residency();
    Ok(checks)
}

fn verify_nonpersist_moe_packed(
    ctx: &mut Metal4Context,
    p_gu: &ProtocolObject<dyn MTLComputePipelineState>,
    p_dn: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Result<VerificationCheck, String> {
    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 16;
    const ACT: usize = 9;

    let mut rng = Rng::new(0x9090_E009);
    let h_row_bytes = (H / 64) * 4 + (H / 2);
    let i_row_bytes = (I / 64) * 4 + (I / 2);

    let gp_buf = ctx.alloc_shared(E * I * h_row_bytes)?;
    let up_buf = ctx.alloc_shared(E * I * h_row_bytes)?;
    let dp_buf = ctx.alloc_shared(E * H * i_row_bytes)?;
    let xs_buf = ctx.alloc_shared(H * 4)?;
    let xg_buf = ctx.alloc_shared((H / 64) * 4)?;
    let inter_buf = ctx.alloc_shared(ACT * I * 4)?;
    let out_buf = ctx.alloc_shared(H * 4)?;
    let ids_buf = ctx.alloc_shared(ACT * 4)?;
    let weights_buf = ctx.alloc_shared(ACT * 4)?;
    let args = fill_args(
        ctx,
        MoeArgs { h: H as u32, i: I as u32, num_experts: ACT as u32, num_layers: 1 },
    )?;

    let fill_packed = |buf: &ProtocolObject<dyn MTLBuffer>, rows: usize, cols: usize, rng: &mut Rng| {
        let groups = cols / 64;
        let words = cols / 8;
        let row_bytes = groups * 4 + words * 4;
        let sl = buf_slice_mut::<u8>(buf, rows * row_bytes);
        for r in 0..rows {
            let p_row = &mut sl[r * row_bytes..(r + 1) * row_bytes];
            for g in 0..groups {
                let sb = f32_to_bf16(rng.next_f32(0.001, 0.01));
                let bb = f32_to_bf16(rng.next_f32(-0.05, -0.005));
                p_row[g * 4..g * 4 + 2].copy_from_slice(&sb.to_le_bytes());
                p_row[g * 4 + 2..g * 4 + 4].copy_from_slice(&bb.to_le_bytes());
            }
            for j in 0..words {
                let word = rng.next_u32();
                let off = groups * 4 + j * 4;
                p_row[off..off + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    };
    fill_packed(&gp_buf, E * I, H, &mut rng);
    fill_packed(&up_buf, E * I, H, &mut rng);
    fill_packed(&dp_buf, E * H, I, &mut rng);

    let top_ids = [1u32, 3, 5, 7, 9, 11, 13, 14, 15];
    let top_w = [0.15f32, 0.13, 0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.15];
    buf_slice_mut::<u32>(&ids_buf, ACT).copy_from_slice(&top_ids);
    buf_slice_mut::<f32>(&weights_buf, ACT).copy_from_slice(&top_w);

    let x0: Vec<f32> = (0..H).map(|_| rng.next_f32(-0.35, 0.35)).collect();
    let (xs, xg) = prepare_prescaled_x(&x0, H, 1);
    buf_slice_mut::<f32>(&xs_buf, H).copy_from_slice(&xs);
    buf_slice_mut::<f32>(&xg_buf, H / 64).copy_from_slice(&xg);
    ctx.commit_residency();

    let dot_packed = |buf: &ProtocolObject<dyn MTLBuffer>, row_idx: usize, cols: usize, inp: &[f64]| -> f64 {
        let groups = cols / 64;
        let words = cols / 8;
        let row_bytes = groups * 4 + words * 4;
        let sl = buf_slice::<u8>(buf, (row_idx + 1) * row_bytes);
        let p_row = &sl[row_idx * row_bytes..(row_idx + 1) * row_bytes];
        let mut acc = 0.0f64;
        for g in 0..groups {
            let s_bits = u16::from_le_bytes([p_row[g * 4], p_row[g * 4 + 1]]);
            let b_bits = u16::from_le_bytes([p_row[g * 4 + 2], p_row[g * 4 + 3]]);
            let sf = bf16_to_f32(s_bits) as f64;
            let bf = bf16_to_f32(b_bits) as f64;
            for j in 0..8 {
                let off = groups * 4 + (g * 8 + j) * 4;
                let word = u32::from_le_bytes([p_row[off], p_row[off + 1], p_row[off + 2], p_row[off + 3]]);
                for nib in 0..8 {
                    let q = ((word >> (nib * 4)) & 0xF) as f64;
                    acc += (q * sf + bf) * inp[g * 64 + j * 8 + nib];
                }
            }
        }
        acc
    };

    let x_f64: Vec<f64> = x0.iter().map(|&v| v as f64).collect();
    let mut ref_out = vec![0.0f64; H];
    for (&eid, &kw) in top_ids.iter().zip(top_w.iter()) {
        let mut inter = vec![0.0f64; I];
        for r in 0..I {
            let erow = (eid as usize) * I + r;
            let gv = dot_packed(&gp_buf, erow, H, &x_f64);
            let uv = dot_packed(&up_buf, erow, H, &x_f64);
            inter[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..H {
            let erow = (eid as usize) * H + r;
            ref_out[r] += (kw as f64) * dot_packed(&dp_buf, erow, I, &inter);
        }
    }

    let cb = ctx.new_command_buffer4()?;
    let enc = cb.computeCommandEncoder().ok_or("encoder failed")?;

    enc.setComputePipelineState(p_gu);
    ctx.bind_buf(&gp_buf, 0, 0);
    ctx.bind_buf(&up_buf, 0, 1);
    ctx.bind_buf(&xs_buf, 0, 2);
    ctx.bind_buf(&xg_buf, 0, 3);
    ctx.bind_buf(&ids_buf, 0, 4);
    ctx.bind_buf(&inter_buf, 0, 5);
    ctx.bind_buf(&args, 0, 6);
    enc.setArgumentTable(Some(&ctx.arg_table));
    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(I / 8, ACT, 1), mtl_size(128, 1, 1));

    ctx.barrier_dispatch(&enc);

    enc.setComputePipelineState(p_dn);
    ctx.bind_buf(&dp_buf, 0, 0);
    ctx.bind_buf(&inter_buf, 0, 1);
    ctx.bind_buf(&ids_buf, 0, 2);
    ctx.bind_buf(&weights_buf, 0, 3);
    ctx.bind_buf(&out_buf, 0, 4);
    ctx.bind_buf(&args, 0, 5);
    enc.setArgumentTable(Some(&ctx.arg_table));
    enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(H / 16, 1, 1), mtl_size(128, 1, 1));

    enc.endEncoding();
    ctx.submit_and_wait4(&cb)?;

    let (err, cos) = cosine_similarity(buf_slice::<f32>(&out_buf, H), &ref_out);
    ctx.reset_residency();

    Ok(VerificationCheck {
        name: "nonpersist_moe9_packed".into(),
        max_abs_err: err,
        cosine_sim: cos,
        passed: err < 1e-4 && cos > 0.999999,
        detail: format!("9 experts uint4 half-warp, err={err:.2e}"),
    })
}

fn verify_deltanet(
    ctx: &mut Metal4Context,
    p_step: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Result<VerificationCheck, String> {
    const KH: usize = 16;
    const VH: usize = 32;
    const D: usize = 128;
    const QKV_DIM: usize = 8192;
    const STEPS: u32 = 20;

    let mut rng = Rng::new(0xDE17_A003);
    let qkv_buf = ctx.alloc_shared(QKV_DIM * 4)?;
    let z_buf = ctx.alloc_shared(VH * D * 4)?;
    let a_buf = ctx.alloc_shared(VH * 4)?;
    let b_buf = ctx.alloc_shared(VH * 4)?;
    let conv_w_buf = ctx.alloc_shared(QKV_DIM * 4 * 2)?;
    let conv_state_buf = ctx.alloc_shared(QKV_DIM * 4 * 4)?;
    let a_log_buf = ctx.alloc_shared(VH * 2)?;
    let dt_bias_buf = ctx.alloc_shared(VH * 2)?;
    let state_buf = ctx.alloc_shared(VH * D * D * 4)?;
    let norm_w_buf = ctx.alloc_shared(D * 2)?;
    let out_buf = ctx.alloc_shared(VH * D * 4)?;

    for v in buf_slice_mut::<f32>(&qkv_buf, QKV_DIM) { *v = rng.next_f32(-0.5, 0.5); }
    for v in buf_slice_mut::<f32>(&z_buf, VH * D) { *v = rng.next_f32(-1.0, 1.0); }
    for v in buf_slice_mut::<f32>(&a_buf, VH) { *v = rng.next_f32(-1.0, 1.0); }
    for v in buf_slice_mut::<f32>(&b_buf, VH) { *v = rng.next_f32(-1.0, 1.0); }
    for v in buf_slice_mut::<u16>(&conv_w_buf, QKV_DIM * 4) { *v = f32_to_bf16(rng.next_f32(-0.4, 0.4)); }
    for v in buf_slice_mut::<f32>(&conv_state_buf, QKV_DIM * 4) { *v = rng.next_f32(-0.3, 0.3); }
    for v in buf_slice_mut::<u16>(&a_log_buf, VH) { *v = f32_to_bf16(rng.next_f32(-2.0, 0.2)); }
    for v in buf_slice_mut::<u16>(&dt_bias_buf, VH) { *v = f32_to_bf16(rng.next_f32(-0.5, 0.5)); }
    for v in buf_slice_mut::<f32>(&state_buf, VH * D * D) { *v = rng.next_f32(-0.1, 0.1); }
    for v in buf_slice_mut::<u16>(&norm_w_buf, D) { *v = f32_to_bf16(rng.next_f32(0.8, 1.2)); }

    let mut step_args = Vec::with_capacity(STEPS as usize);
    for step in 0..STEPS {
        step_args.push(fill_args(
            ctx,
            DeltaNetArgs { num_k_heads: KH as u32, num_v_heads: VH as u32, head_dim: D as u32, ring_pos: step, eps: 1e-6 },
        )?);
    }
    ctx.commit_residency();

    let mut cpu_conv = buf_slice::<f32>(&conv_state_buf, QKV_DIM * 4).to_vec();
    let mut cpu_state: Vec<f64> = buf_slice::<f32>(&state_buf, VH * D * D).iter().map(|&v| v as f64).collect();
    let qkv_sl = buf_slice::<f32>(&qkv_buf, QKV_DIM);
    let z_sl = buf_slice::<f32>(&z_buf, VH * D);
    let a_sl = buf_slice::<f32>(&a_buf, VH);
    let b_sl = buf_slice::<f32>(&b_buf, VH);
    let cw_sl = buf_slice::<u16>(&conv_w_buf, QKV_DIM * 4);
    let alog_sl = buf_slice::<u16>(&a_log_buf, VH);
    let dtb_sl = buf_slice::<u16>(&dt_bias_buf, VH);
    let nw_sl = buf_slice::<u16>(&norm_w_buf, D);
    let silu64 = |x: f64| x / (1.0 + (-x).exp());
    let mut cpu_out = vec![0.0f64; VH * D];

    for step in 0..STEPS {
        let s0 = (step & 3) as usize;
        let s1 = ((step + 1) & 3) as usize;
        let s2 = ((step + 2) & 3) as usize;
        let sw = ((step + 3) & 3) as usize;

        let mut qk_conv = vec![0.0f64; 4096];
        let mut v_conv = vec![0.0f64; 4096];
        for i in 0..4096 {
            let c = (cpu_conv[i * 4 + s0] as f64) * (bf16_to_f32(cw_sl[i * 4]) as f64)
                + (cpu_conv[i * 4 + s1] as f64) * (bf16_to_f32(cw_sl[i * 4 + 1]) as f64)
                + (cpu_conv[i * 4 + s2] as f64) * (bf16_to_f32(cw_sl[i * 4 + 2]) as f64)
                + (qkv_sl[i] as f64) * (bf16_to_f32(cw_sl[i * 4 + 3]) as f64);
            cpu_conv[i * 4 + sw] = qkv_sl[i];
            qk_conv[i] = silu64(c);
        }
        for i in 0..4096 {
            let idx = 4096 + i;
            let c = (cpu_conv[idx * 4 + s0] as f64) * (bf16_to_f32(cw_sl[idx * 4]) as f64)
                + (cpu_conv[idx * 4 + s1] as f64) * (bf16_to_f32(cw_sl[idx * 4 + 1]) as f64)
                + (cpu_conv[idx * 4 + s2] as f64) * (bf16_to_f32(cw_sl[idx * 4 + 2]) as f64)
                + (qkv_sl[idx] as f64) * (bf16_to_f32(cw_sl[idx * 4 + 3]) as f64);
            cpu_conv[idx * 4 + sw] = qkv_sl[idx];
            v_conv[i] = silu64(c);
        }
        for hv in 0..VH {
            let hk = hv / 2;
            let q_slice = &qk_conv[hk * D..(hk + 1) * D];
            let k_slice = &qk_conv[2048 + hk * D..2048 + (hk + 1) * D];
            let qn = (q_slice.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt() * (D as f64).sqrt();
            let kn = (k_slice.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
            let q_vec: Vec<f64> = q_slice.iter().map(|v| v / qn).collect();
            let k_vec: Vec<f64> = k_slice.iter().map(|v| v / kn).collect();

            let x_a = (a_sl[hv] as f64) + (bf16_to_f32(dtb_sl[hv]) as f64);
            let sp = if x_a > 20.0 { x_a } else { (1.0 + x_a.exp()).ln() };
            let g = (-(bf16_to_f32(alog_sl[hv]) as f64).exp() * sp).exp();
            let beta = 1.0 / (1.0 + (-(b_sl[hv] as f64)).exp());

            let st = &mut cpu_state[hv * D * D..(hv + 1) * D * D];
            let mut raw = [0.0f64; D];
            for c in 0..D {
                let mut kv = 0.0f64;
                for r in 0..D {
                    st[r * D + c] *= g;
                    kv += st[r * D + c] * k_vec[r];
                }
                let delta = (v_conv[hv * D + c] - kv) * beta;
                let mut ov = 0.0f64;
                for r in 0..D {
                    st[r * D + c] += k_vec[r] * delta;
                    ov += st[r * D + c] * q_vec[r];
                }
                raw[c] = ov;
            }
            let rms_sq = raw.iter().map(|v| v * v).sum::<f64>() / (D as f64) + 1e-6;
            let inv_rms = 1.0 / rms_sq.sqrt();
            for c in 0..D {
                cpu_out[hv * D + c] = raw[c] * inv_rms * (bf16_to_f32(nw_sl[c]) as f64) * silu64(z_sl[hv * D + c] as f64);
            }
        }
    }

    let cb = ctx.new_command_buffer4()?;
    let enc = cb.computeCommandEncoder().ok_or("encoder failed")?;
    for a_ptr in &step_args {
        enc.setComputePipelineState(p_step);
        ctx.bind_buf(&qkv_buf, 0, 0);
        ctx.bind_buf(&z_buf, 0, 1);
        ctx.bind_buf(&a_buf, 0, 2);
        ctx.bind_buf(&b_buf, 0, 3);
        ctx.bind_buf(&conv_w_buf, 0, 4);
        ctx.bind_buf(&conv_state_buf, 0, 5);
        ctx.bind_buf(&a_log_buf, 0, 6);
        ctx.bind_buf(&dt_bias_buf, 0, 7);
        ctx.bind_buf(&state_buf, 0, 8);
        ctx.bind_buf(&norm_w_buf, 0, 9);
        ctx.bind_buf(&out_buf, 0, 10);
        ctx.bind_buf(a_ptr, 0, 11);
        enc.setArgumentTable(Some(&ctx.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(VH, 1, 1), mtl_size(256, 1, 1));
        ctx.barrier_dispatch(&enc);
    }
    enc.endEncoding();
    ctx.submit_and_wait4(&cb)?;

    let (err, cos) = cosine_similarity(buf_slice::<f32>(&out_buf, VH * D), &cpu_out);
    ctx.reset_residency();

    Ok(VerificationCheck {
        name: "fused_deltanet_20steps".into(),
        max_abs_err: err,
        cosine_sim: cos,
        passed: err < 1e-4 && cos > 0.99999,
        detail: format!("KH={KH}, VH={VH}, D={D}, 20-step ring_pos, err={err:.2e}"),
    })
}

fn bench_bandwidth_suite(
    ctx: &mut Metal4Context,
    p_raw: &ProtocolObject<dyn MTLComputePipelineState>,
    p_mlx: &ProtocolObject<dyn MTLComputePipelineState>,
    p_packed: &ProtocolObject<dyn MTLComputePipelineState>,
    p_mat4: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Result<(f64, f64, BandwidthResult, BandwidthResult, BandwidthResult, SpeculativeBatch4Result), String> {
    const CHUNKS: usize = 16;
    const M: usize = 98_304;
    const K: usize = 2048;
    const GROUPS: usize = K / 64;
    const WORDS: usize = K / 8;

    let w_bytes_chunk = M * WORDS * 4;
    let sb_bytes_chunk = M * GROUPS * 2;
    let packed_row_bytes = GROUPS * 4 + WORDS * 4;
    let packed_bytes_chunk = M * packed_row_bytes;
    let total_bytes = (CHUNKS * packed_bytes_chunk) as u64;

    // 0. Unrolled raw uint4 DRAM ceiling (differential 3x-1x timing)
    let raw_n4: u32 = (total_bytes / 16) as u32;
    let raw_out = ctx.alloc_shared(256)?;
    let raw_args = fill_args(ctx, raw_n4)?;

    let raw_shared_buf = ctx.alloc_shared(total_bytes as usize)?;
    {
        let sl = buf_slice_mut::<u32>(&raw_shared_buf, (total_bytes / 4) as usize);
        for i in (0..sl.len()).step_by(1024) { sl[i] = i as u32; }
    }
    ctx.commit_residency();
    let (_, raw_s_diff, _) = time_differential(ctx, 3, 10, |c, enc| {
        enc.setComputePipelineState(p_raw);
        c.bind_buf(&raw_shared_buf, 0, 0);
        c.bind_buf(&raw_out, 0, 1);
        c.bind_buf(&raw_args, 0, 2);
        enc.setArgumentTable(Some(&c.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(240, 1, 1), mtl_size(256, 1, 1));
    })?;
    let raw_dram_shared_gbps = (total_bytes as f64) / (raw_s_diff * 1e6);
    drop(raw_shared_buf);
    ctx.reset_residency();

    let raw_priv_buf = alloc_private_filled(ctx, total_bytes as usize, 0x5A)?;
    ctx.residency_set.add_buffer(&raw_out);
    ctx.residency_set.add_buffer(&raw_args);
    ctx.commit_residency();
    let (_, raw_p_diff, _) = time_differential(ctx, 3, 10, |c, enc| {
        enc.setComputePipelineState(p_raw);
        c.bind_buf(&raw_priv_buf, 0, 0);
        c.bind_buf(&raw_out, 0, 1);
        c.bind_buf(&raw_args, 0, 2);
        enc.setArgumentTable(Some(&c.arg_table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(240, 1, 1), mtl_size(256, 1, 1));
    })?;
    let raw_dram_private_gbps = (total_bytes as f64) / (raw_p_diff * 1e6);
    drop(raw_priv_buf);
    ctx.reset_residency();

    let xs_buf = ctx.alloc_shared(4 * K * 4)?;
    let xg_buf = ctx.alloc_shared(4 * GROUPS * 4)?;
    let y_buf = ctx.alloc_shared(4 * M * 4)?;
    let args = fill_args(ctx, MatvecArgs { m: M as u32, k: K as u32 })?;
    let raw_x = vec![0.02f32; 4 * K];
    let (x_scaled, x_gsum) = prepare_prescaled_x(&raw_x, K, 4);
    buf_slice_mut::<f32>(&xs_buf, 4 * K).copy_from_slice(&x_scaled);
    buf_slice_mut::<f32>(&xg_buf, 4 * GROUPS).copy_from_slice(&x_gsum);

    // 1A: MLX 3-buffer Shared (prescaled shiftless float4)
    let mut w_bufs = Vec::with_capacity(CHUNKS);
    let mut s_bufs = Vec::with_capacity(CHUNKS);
    let mut b_bufs = Vec::with_capacity(CHUNKS);
    for c in 0..CHUNKS {
        let w = ctx.alloc_shared(w_bytes_chunk)?;
        let s = ctx.alloc_shared(sb_bytes_chunk)?;
        let b = ctx.alloc_shared(sb_bytes_chunk)?;
        let w_sl = buf_slice_mut::<u32>(&w, M * WORDS);
        for i in (0..w_sl.len()).step_by(1024) { w_sl[i] = (c as u32).wrapping_add(i as u32); }
        let s_sl = buf_slice_mut::<u16>(&s, M * GROUPS);
        for i in (0..s_sl.len()).step_by(2048) { s_sl[i] = f32_to_bf16(0.01); }
        let b_sl = buf_slice_mut::<u16>(&b, M * GROUPS);
        for i in (0..b_sl.len()).step_by(2048) { b_sl[i] = f32_to_bf16(-0.02); }
        w_bufs.push(w);
        s_bufs.push(s);
        b_bufs.push(b);
    }
    ctx.commit_residency();

    let (w1, diff, min1) = time_differential(ctx, 3, 10, |c, enc| {
        enc.setComputePipelineState(p_mlx);
        for ch in 0..CHUNKS {
            c.bind_buf(&w_bufs[ch], 0, 0);
            c.bind_buf(&s_bufs[ch], 0, 1);
            c.bind_buf(&b_bufs[ch], 0, 2);
            c.bind_buf(&xs_buf, 0, 3);
            c.bind_buf(&xg_buf, 0, 4);
            c.bind_buf(&y_buf, 0, 5);
            c.bind_buf(&args, 0, 6);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(M / 16, 1, 1), mtl_size(128, 1, 1));
        }
    })?;
    let bw_mlx_shared = BandwidthResult {
        layout: "mlx_3buf_prescaled_shared".into(),
        working_set_bytes: total_bytes,
        wall_1x_ms: w1,
        diff_ms: diff,
        min_1x_ms: min1,
        wall_1x_gbps: (total_bytes as f64) / (w1 * 1e6),
        diff_gbps: (total_bytes as f64) / (diff * 1e6),
        peak_1x_gbps: (total_bytes as f64) / (min1 * 1e6),
    };

    drop(w_bufs);
    drop(s_bufs);
    drop(b_bufs);
    ctx.reset_residency();

    // 1B: Packed 1-buffer Shared + Speculative Batch=4
    let mut p_bufs = Vec::with_capacity(CHUNKS);
    for c in 0..CHUNKS {
        let p = ctx.alloc_shared(packed_bytes_chunk)?;
        let p_sl = buf_slice_mut::<u32>(&p, packed_bytes_chunk / 4);
        for i in (0..p_sl.len()).step_by(1024) { p_sl[i] = (c as u32).wrapping_add(i as u32); }
        p_bufs.push(p);
    }
    for buf in [&xs_buf, &xg_buf, &y_buf, &args] {
        ctx.residency_set.add_buffer(buf);
    }
    ctx.commit_residency();

    let (pw1, pdiff, pmin1) = time_differential(ctx, 3, 10, |c, enc| {
        enc.setComputePipelineState(p_packed);
        for ch in 0..CHUNKS {
            c.bind_buf(&p_bufs[ch], 0, 0);
            c.bind_buf(&xs_buf, 0, 1);
            c.bind_buf(&xg_buf, 0, 2);
            c.bind_buf(&y_buf, 0, 3);
            c.bind_buf(&args, 0, 4);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(M / 16, 1, 1), mtl_size(128, 1, 1));
        }
    })?;
    let bw_pak_shared = BandwidthResult {
        layout: "packed_1buf_prescaled_shared".into(),
        working_set_bytes: total_bytes,
        wall_1x_ms: pw1,
        diff_ms: pdiff,
        min_1x_ms: pmin1,
        wall_1x_gbps: (total_bytes as f64) / (pw1 * 1e6),
        diff_gbps: (total_bytes as f64) / (pdiff * 1e6),
        peak_1x_gbps: (total_bytes as f64) / (pmin1 * 1e6),
    };

    let (_, b4_diff, _) = time_differential(ctx, 3, 10, |c, enc| {
        enc.setComputePipelineState(p_mat4);
        for ch in 0..CHUNKS {
            c.bind_buf(&p_bufs[ch], 0, 0);
            c.bind_buf(&xs_buf, 0, 1);
            c.bind_buf(&xg_buf, 0, 2);
            c.bind_buf(&y_buf, 0, 3);
            c.bind_buf(&args, 0, 4);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(M / 16, 1, 1), mtl_size(128, 1, 1));
        }
    })?;
    let spec_b4 = SpeculativeBatch4Result {
        working_set_bytes: total_bytes,
        diff_ms: b4_diff,
        effective_weight_gbps: (total_bytes as f64 * 4.0) / (b4_diff * 1e6),
        batch4_vs_batch1_time_ratio: b4_diff / pdiff,
        speedup_at_3_accepted: 3.0 / (b4_diff / pdiff),
    };

    drop(p_bufs);
    ctx.reset_residency();

    // 1C: Packed 1-buffer Private
    let mut pp_bufs = Vec::with_capacity(CHUNKS);
    for c in 0..CHUNKS {
        pp_bufs.push(alloc_private_filled(ctx, packed_bytes_chunk, (c + 1) as u8)?);
    }
    for buf in [&xs_buf, &xg_buf, &y_buf, &args] {
        ctx.residency_set.add_buffer(buf);
    }
    ctx.commit_residency();

    let (ppw1, ppdiff, ppmin1) = time_differential(ctx, 3, 10, |c, enc| {
        enc.setComputePipelineState(p_packed);
        for ch in 0..CHUNKS {
            c.bind_buf(&pp_bufs[ch], 0, 0);
            c.bind_buf(&xs_buf, 0, 1);
            c.bind_buf(&xg_buf, 0, 2);
            c.bind_buf(&y_buf, 0, 3);
            c.bind_buf(&args, 0, 4);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(M / 16, 1, 1), mtl_size(128, 1, 1));
        }
    })?;
    let bw_pak_priv = BandwidthResult {
        layout: "packed_1buf_prescaled_private".into(),
        working_set_bytes: total_bytes,
        wall_1x_ms: ppw1,
        diff_ms: ppdiff,
        min_1x_ms: ppmin1,
        wall_1x_gbps: (total_bytes as f64) / (ppw1 * 1e6),
        diff_gbps: (total_bytes as f64) / (ppdiff * 1e6),
        peak_1x_gbps: (total_bytes as f64) / (ppmin1 * 1e6),
    };

    ctx.reset_residency();
    Ok((
        raw_dram_shared_gbps,
        raw_dram_private_gbps,
        bw_mlx_shared,
        bw_pak_shared,
        bw_pak_priv,
        spec_b4,
    ))
}

fn bench_dispatch_and_persistent_tax(
    ctx: &mut Metal4Context,
    p_rms: &ProtocolObject<dyn MTLComputePipelineState>,
    p_persist: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Result<DispatchTaxResult, String> {
    const N: usize = 2048;
    const NUM_TGS: usize = 60;

    let a_buf = ctx.alloc_shared(N * 4)?;
    let b_buf = ctx.alloc_shared(N * 4)?;
    let w_buf = ctx.alloc_shared(N * 2)?;
    let bar_buf = ctx.alloc_shared(64)?;
    let args1 = fill_args(ctx, RmsArgs { n: N as u32, steps: 1, eps: 1e-6 })?;
    let args80 = fill_args(ctx, RmsArgs { n: N as u32, steps: 80, eps: 1e-6 })?;
    let args120 = fill_args(ctx, RmsArgs { n: N as u32, steps: 120, eps: 1e-6 })?;
    let args240 = fill_args(ctx, RmsArgs { n: N as u32, steps: 240, eps: 1e-6 })?;

    for v in buf_slice_mut::<f32>(&a_buf, N) { *v = 0.5; }
    for v in buf_slice_mut::<u16>(&w_buf, N) { *v = f32_to_bf16(1.0); }
    ctx.commit_residency();

    let mut m3_times = Vec::new();
    for iter in 0..16 {
        let cb = ctx.new_command_buffer3()?;
        let enc = cb.computeCommandEncoder().ok_or("M3 encoder failed")?;
        enc.setComputePipelineState(p_rms);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&w_buf), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&args1), 0, 3);
        }
        for step in 0..800 {
            let (ib, ob) = if step % 2 == 0 { (&a_buf, &b_buf) } else { (&b_buf, &a_buf) };
            unsafe {
                enc.setBuffer_offset_atIndex(Some(ib), 0, 0);
                enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
        }
        enc.endEncoding();
        let t0 = Instant::now();
        cb.commit();
        cb.waitUntilCompleted();
        if iter >= 3 { m3_times.push(t0.elapsed().as_secs_f64() * 1000.0); }
    }
    let m3_800 = median_min(&mut m3_times).0;

    let (_, m4_80, _) = time_differential(ctx, 3, 12, |c, enc| {
        enc.setComputePipelineState(p_rms);
        c.bind_buf(&w_buf, 0, 1);
        c.bind_buf(&args1, 0, 3);
        for step in 0..80 {
            let (ib, ob) = if step % 2 == 0 { (&a_buf, &b_buf) } else { (&b_buf, &a_buf) };
            c.bind_buf(ib, 0, 0);
            c.bind_buf(ob, 0, 2);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
            c.barrier_dispatch(enc);
        }
    })?;

    let (_, m4_120, _) = time_differential(ctx, 3, 12, |c, enc| {
        enc.setComputePipelineState(p_rms);
        c.bind_buf(&w_buf, 0, 1);
        c.bind_buf(&args1, 0, 3);
        for step in 0..120 {
            let (ib, ob) = if step % 2 == 0 { (&a_buf, &b_buf) } else { (&b_buf, &a_buf) };
            c.bind_buf(ib, 0, 0);
            c.bind_buf(ob, 0, 2);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(256, 1, 1));
            c.barrier_dispatch(enc);
        }
    })?;

    // Differential persistent barrier timing: wall(240 steps) - wall(80 steps) => 160 grid barriers!
    let mut t80 = Vec::new();
    let mut t120 = Vec::new();
    let mut t240 = Vec::new();
    for iter in 0..18 {
        for (a_ptr, dst_vec) in [(&args80, &mut t80), (&args120, &mut t120), (&args240, &mut t240)] {
            buf_slice_mut::<GridBarrier>(&bar_buf, 1)[0] = GridBarrier { count: 0, epoch: 0 };
            let cb = ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("encoder failed")?;
            enc.setComputePipelineState(p_persist);
            ctx.bind_buf(&a_buf, 0, 0);
            ctx.bind_buf(&b_buf, 0, 1);
            ctx.bind_buf(&w_buf, 0, 2);
            ctx.bind_buf(&bar_buf, 0, 3);
            ctx.bind_buf(a_ptr, 0, 4);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(NUM_TGS, 1, 1), mtl_size(256, 1, 1));
            enc.endEncoding();
            let s = Instant::now();
            ctx.submit_and_wait4(&cb)?;
            if iter >= 4 { dst_vec.push(s.elapsed().as_secs_f64() * 1000.0); }
        }
    }
    let m80 = median_min(&mut t80).0;
    let m240 = median_min(&mut t240).0;
    let per_barrier_ms = ((m240 - m80) / 160.0).max(0.0005);
    let p80 = per_barrier_ms * 80.0;
    let p120 = per_barrier_ms * 120.0;

    ctx.reset_residency();
    Ok(DispatchTaxResult {
        m3_800_dispatches_ms: m3_800,
        m4_80_encoder_barriers_ms: m4_80,
        m4_120_encoder_barriers_ms: m4_120,
        persistent_80_grid_barriers_ms: p80,
        persistent_120_grid_barriers_ms: p120,
        persistent_vs_m4_encoder_speedup: m4_80 / p80,
        persistent_vs_m3_speedup: m3_800 / p80,
    })
}

fn bench_persistent_moe_40layers(
    ctx: &mut Metal4Context,
    p_mlx: &ProtocolObject<dyn MTLComputePipelineState>,
    p_pak: &ProtocolObject<dyn MTLComputePipelineState>,
    num_tgs: usize,
) -> Result<(PersistentMoeResult, PersistentMoeResult), String> {
    const BANKS: usize = 4;
    const E: usize = 256;
    const H: usize = 2048;
    const I: usize = 512;
    const ACT: usize = 9;
    const LAYERS: usize = 40;
    const LAYERS_2X: usize = 80;

    let gu_w_sz = E * I * (H / 8) * 4;
    let gu_sb_sz = E * I * (H / 64) * 2;
    let d_w_sz = E * H * (I / 8) * 4;
    let d_sb_sz = E * H * (I / 64) * 2;
    let bank_bytes = (2 * (gu_w_sz + 2 * gu_sb_sz) + (d_w_sz + 2 * d_sb_sz)) as u64;
    let active_bytes_40 = (bank_bytes * ACT as u64 / E as u64) * LAYERS as u64;

    let xa_buf = ctx.alloc_shared(H * 4)?;
    let xb_buf = ctx.alloc_shared(H * 4)?;
    let inter_buf = ctx.alloc_shared(ACT * I * 2)?;
    let bar_buf = ctx.alloc_shared(64)?;
    let weights_buf = ctx.alloc_shared(ACT * 4)?;
    let args40 = fill_args(
        ctx,
        MoeArgs { h: H as u32, i: I as u32, num_experts: ACT as u32, num_layers: LAYERS as u32 },
    )?;
    let args80 = fill_args(
        ctx,
        MoeArgs { h: H as u32, i: I as u32, num_experts: ACT as u32, num_layers: LAYERS_2X as u32 },
    )?;
    for v in buf_slice_mut::<f32>(&xa_buf, H) { *v = 0.02; }
    buf_slice_mut::<f32>(&weights_buf, ACT).copy_from_slice(&[1.0 / ACT as f32; ACT]);

    let mut ids_bufs = Vec::with_capacity(LAYERS_2X);
    for l in 0..LAYERS_2X {
        let ib = ctx.alloc_shared(ACT * 4)?;
        let base_e = ((l / BANKS) * 23) % E;
        let sl = buf_slice_mut::<u32>(&ib, ACT);
        for k in 0..ACT { sl[k] = ((base_e + k * 27) % E) as u32; }
        ids_bufs.push(ib);
    }

    struct MlxBank {
        gw: Retained<ProtocolObject<dyn MTLBuffer>>,
        gs: Retained<ProtocolObject<dyn MTLBuffer>>,
        gb: Retained<ProtocolObject<dyn MTLBuffer>>,
        uw: Retained<ProtocolObject<dyn MTLBuffer>>,
        us: Retained<ProtocolObject<dyn MTLBuffer>>,
        ub: Retained<ProtocolObject<dyn MTLBuffer>>,
        dw: Retained<ProtocolObject<dyn MTLBuffer>>,
        ds: Retained<ProtocolObject<dyn MTLBuffer>>,
        db: Retained<ProtocolObject<dyn MTLBuffer>>,
    }
    let mut mlx_banks = Vec::with_capacity(BANKS);
    for b in 0..BANKS {
        mlx_banks.push(MlxBank {
            gw: alloc_private_filled(ctx, gu_w_sz, (b + 1) as u8)?,
            gs: alloc_private_filled(ctx, gu_sb_sz, 0x3C)?,
            gb: alloc_private_filled(ctx, gu_sb_sz, 0xBC)?,
            uw: alloc_private_filled(ctx, gu_w_sz, (b + 2) as u8)?,
            us: alloc_private_filled(ctx, gu_sb_sz, 0x3C)?,
            ub: alloc_private_filled(ctx, gu_sb_sz, 0xBC)?,
            dw: alloc_private_filled(ctx, d_w_sz, (b + 3) as u8)?,
            ds: alloc_private_filled(ctx, d_sb_sz, 0x3C)?,
            db: alloc_private_filled(ctx, d_sb_sz, 0xBC)?,
        });
    }

    let layers_buf = ctx.alloc_shared(LAYERS_2X * std::mem::size_of::<MoeLayerDesc>())?;
    {
        let sl = buf_slice_mut::<MoeLayerDesc>(&layers_buf, LAYERS_2X);
        for l in 0..LAYERS_2X {
            let b = &mlx_banks[l % BANKS];
            sl[l] = MoeLayerDesc {
                gate_w: b.gw.gpuAddress(),
                gate_s: b.gs.gpuAddress(),
                gate_b: b.gb.gpuAddress(),
                up_w: b.uw.gpuAddress(),
                up_s: b.us.gpuAddress(),
                up_b: b.ub.gpuAddress(),
                down_w: b.dw.gpuAddress(),
                down_s: b.ds.gpuAddress(),
                down_b: b.db.gpuAddress(),
                top_ids: ids_bufs[l].gpuAddress(),
                top_weights: weights_buf.gpuAddress(),
                gate_packed: 0,
                up_packed: 0,
                down_packed: 0,
            };
        }
    }
    ctx.commit_residency();

    let mut t40 = Vec::new();
    let mut t80 = Vec::new();
    for iter in 0..16 {
        for (a_ptr, dst) in [(&args40, &mut t40), (&args80, &mut t80)] {
            buf_slice_mut::<GridBarrier>(&bar_buf, 1)[0] = GridBarrier { count: 0, epoch: 0 };
            let cb = ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("encoder failed")?;
            enc.setComputePipelineState(p_mlx);
            ctx.bind_buf(&layers_buf, 0, 0);
            ctx.bind_buf(&xa_buf, 0, 1);
            ctx.bind_buf(&xb_buf, 0, 2);
            ctx.bind_buf(&inter_buf, 0, 3);
            ctx.bind_buf(&bar_buf, 0, 4);
            ctx.bind_buf(a_ptr, 0, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
            enc.endEncoding();
            let s = Instant::now();
            ctx.submit_and_wait4(&cb)?;
            if iter >= 3 { dst.push(s.elapsed().as_secs_f64() * 1000.0); }
        }
    }
    let m40 = median_min(&mut t40).0;
    let m80 = median_min(&mut t80).0;
    let mdiff = (m80 - m40).max(0.01);
    let res_mlx = PersistentMoeResult {
        layout: "persistent_40l_9exp_mlx".into(),
        num_tgs,
        num_experts: ACT,
        active_bytes_40_layers: active_bytes_40,
        wall_1x_ms: m40,
        diff_ms: mdiff,
        us_per_layer: (mdiff * 1000.0) / (LAYERS as f64),
        achieved_gbps: (active_bytes_40 as f64) / (mdiff * 1e6),
    };

    drop(mlx_banks);
    ctx.reset_residency();

    let gu_pak_sz = E * I * ((H / 64) * 4 + (H / 2));
    let d_pak_sz = E * H * ((I / 64) * 4 + (I / 2));
    struct PakBank {
        gp: Retained<ProtocolObject<dyn MTLBuffer>>,
        up: Retained<ProtocolObject<dyn MTLBuffer>>,
        dp: Retained<ProtocolObject<dyn MTLBuffer>>,
    }
    let mut pak_banks = Vec::with_capacity(BANKS);
    for b in 0..BANKS {
        pak_banks.push(PakBank {
            gp: alloc_private_filled(ctx, gu_pak_sz, (b + 1) as u8)?,
            up: alloc_private_filled(ctx, gu_pak_sz, (b + 2) as u8)?,
            dp: alloc_private_filled(ctx, d_pak_sz, (b + 3) as u8)?,
        });
    }
    {
        let sl = buf_slice_mut::<MoeLayerDesc>(&layers_buf, LAYERS_2X);
        for l in 0..LAYERS_2X {
            let b = &pak_banks[l % BANKS];
            sl[l].gate_packed = b.gp.gpuAddress();
            sl[l].up_packed = b.up.gpuAddress();
            sl[l].down_packed = b.dp.gpuAddress();
        }
    }
    for buf in [&xa_buf, &xb_buf, &inter_buf, &bar_buf, &weights_buf, &args40, &args80, &layers_buf] {
        ctx.residency_set.add_buffer(buf);
    }
    for ib in &ids_bufs {
        ctx.residency_set.add_buffer(ib);
    }
    ctx.commit_residency();

    let mut pt40 = Vec::new();
    let mut pt80 = Vec::new();
    for iter in 0..16 {
        for (a_ptr, dst) in [(&args40, &mut pt40), (&args80, &mut pt80)] {
            buf_slice_mut::<GridBarrier>(&bar_buf, 1)[0] = GridBarrier { count: 0, epoch: 0 };
            let cb = ctx.new_command_buffer4()?;
            let enc = cb.computeCommandEncoder().ok_or("encoder failed")?;
            enc.setComputePipelineState(p_pak);
            ctx.bind_buf(&layers_buf, 0, 0);
            ctx.bind_buf(&xa_buf, 0, 1);
            ctx.bind_buf(&xb_buf, 0, 2);
            ctx.bind_buf(&inter_buf, 0, 3);
            ctx.bind_buf(&bar_buf, 0, 4);
            ctx.bind_buf(a_ptr, 0, 5);
            enc.setArgumentTable(Some(&ctx.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(num_tgs, 1, 1), mtl_size(256, 1, 1));
            enc.endEncoding();
            let s = Instant::now();
            ctx.submit_and_wait4(&cb)?;
            if iter >= 3 { dst.push(s.elapsed().as_secs_f64() * 1000.0); }
        }
    }
    let pm40 = median_min(&mut pt40).0;
    let pm80 = median_min(&mut pt80).0;
    let pdiff = (pm80 - pm40).max(0.01);
    let res_pak = PersistentMoeResult {
        layout: "persistent_40l_9exp_packed".into(),
        num_tgs,
        num_experts: ACT,
        active_bytes_40_layers: active_bytes_40,
        wall_1x_ms: pm40,
        diff_ms: pdiff,
        us_per_layer: (pdiff * 1000.0) / (LAYERS as f64),
        achieved_gbps: (active_bytes_40 as f64) / (pdiff * 1e6),
    };

    ctx.reset_residency();
    Ok((res_mlx, res_pak))
}

fn bench_nonpersist_moe_packed(
    ctx: &mut Metal4Context,
    p_gu: &ProtocolObject<dyn MTLComputePipelineState>,
    p_dn: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Result<PersistentMoeResult, String> {
    const BANKS: usize = 4;
    const E: usize = 256;
    const H: usize = 2048;
    const I: usize = 512;
    const ACT: usize = 9;
    const LAYERS: usize = 40;

    let gu_pak_sz = E * I * ((H / 64) * 4 + (H / 2));
    let d_pak_sz = E * H * ((I / 64) * 4 + (I / 2));
    let bank_bytes = (2 * gu_pak_sz + d_pak_sz) as u64;
    let active_bytes_40 = (bank_bytes * ACT as u64 / E as u64) * LAYERS as u64;

    let xs_buf = ctx.alloc_shared(H * 4)?;
    let xg_buf = ctx.alloc_shared((H / 64) * 4)?;
    let inter_buf = ctx.alloc_shared(ACT * I * 4)?;
    let out_buf = ctx.alloc_shared(H * 4)?;
    let weights_buf = ctx.alloc_shared(ACT * 4)?;
    let args = fill_args(
        ctx,
        MoeArgs { h: H as u32, i: I as u32, num_experts: ACT as u32, num_layers: LAYERS as u32 },
    )?;

    let raw_x = vec![0.02f32; H];
    let (xs, xg) = prepare_prescaled_x(&raw_x, H, 1);
    buf_slice_mut::<f32>(&xs_buf, H).copy_from_slice(&xs);
    buf_slice_mut::<f32>(&xg_buf, H / 64).copy_from_slice(&xg);
    buf_slice_mut::<f32>(&weights_buf, ACT).copy_from_slice(&[1.0 / ACT as f32; ACT]);

    let mut ids_bufs = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let ib = ctx.alloc_shared(ACT * 4)?;
        let base_e = ((l / BANKS) * 23) % E;
        let sl = buf_slice_mut::<u32>(&ib, ACT);
        for k in 0..ACT { sl[k] = ((base_e + k * 27) % E) as u32; }
        ids_bufs.push(ib);
    }

    struct PakBank {
        gp: Retained<ProtocolObject<dyn MTLBuffer>>,
        up: Retained<ProtocolObject<dyn MTLBuffer>>,
        dp: Retained<ProtocolObject<dyn MTLBuffer>>,
    }
    let mut pak_banks = Vec::with_capacity(BANKS);
    for b in 0..BANKS {
        pak_banks.push(PakBank {
            gp: alloc_private_filled(ctx, gu_pak_sz, (b + 1) as u8)?,
            up: alloc_private_filled(ctx, gu_pak_sz, (b + 2) as u8)?,
            dp: alloc_private_filled(ctx, d_pak_sz, (b + 3) as u8)?,
        });
    }
    ctx.commit_residency();

    let (w1, diff, _) = time_differential(ctx, 3, 10, |c, enc| {
        for l in 0..LAYERS {
            let b = &pak_banks[l % BANKS];
            enc.setComputePipelineState(p_gu);
            c.bind_buf(&b.gp, 0, 0);
            c.bind_buf(&b.up, 0, 1);
            c.bind_buf(&xs_buf, 0, 2);
            c.bind_buf(&xg_buf, 0, 3);
            c.bind_buf(&ids_bufs[l], 0, 4);
            c.bind_buf(&inter_buf, 0, 5);
            c.bind_buf(&args, 0, 6);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(I / 8, ACT, 1), mtl_size(128, 1, 1));

            c.barrier_dispatch(enc);

            enc.setComputePipelineState(p_dn);
            c.bind_buf(&b.dp, 0, 0);
            c.bind_buf(&inter_buf, 0, 1);
            c.bind_buf(&ids_bufs[l], 0, 2);
            c.bind_buf(&weights_buf, 0, 3);
            c.bind_buf(&out_buf, 0, 4);
            c.bind_buf(&args, 0, 5);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(H / 16, 1, 1), mtl_size(128, 1, 1));

            if l + 1 < LAYERS {
                c.barrier_dispatch(enc);
            }
        }
    })?;

    ctx.reset_residency();
    Ok(PersistentMoeResult {
        layout: "nonpersist_40l_9exp_packed".into(),
        num_tgs: (I / 8) * ACT,
        num_experts: ACT,
        active_bytes_40_layers: active_bytes_40,
        wall_1x_ms: w1,
        diff_ms: diff,
        us_per_layer: (diff * 1000.0) / (LAYERS as f64),
        achieved_gbps: (active_bytes_40 as f64) / (diff * 1e6),
    })
}

fn bench_deltanet(
    ctx: &mut Metal4Context,
    p_step: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Result<DeltaNetBenchResult, String> {
    const LAYERS: usize = 30;
    const KH: usize = 16;
    const VH: usize = 32;
    const D: usize = 128;
    const QKV_DIM: usize = 8192;

    let qkv_buf = ctx.alloc_shared(QKV_DIM * 4)?;
    let z_buf = ctx.alloc_shared(VH * D * 4)?;
    let a_buf = ctx.alloc_shared(VH * 4)?;
    let b_buf = ctx.alloc_shared(VH * 4)?;
    let out_buf = ctx.alloc_shared(VH * D * 4)?;
    let args = fill_args(
        ctx,
        DeltaNetArgs { num_k_heads: KH as u32, num_v_heads: VH as u32, head_dim: D as u32, ring_pos: 0, eps: 1e-6 },
    )?;

    struct LayerState {
        conv_w: Retained<ProtocolObject<dyn MTLBuffer>>,
        conv_state: Retained<ProtocolObject<dyn MTLBuffer>>,
        a_log: Retained<ProtocolObject<dyn MTLBuffer>>,
        dt_bias: Retained<ProtocolObject<dyn MTLBuffer>>,
        state: Retained<ProtocolObject<dyn MTLBuffer>>,
        norm_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    }
    let mut layers = Vec::with_capacity(LAYERS);
    for _ in 0..LAYERS {
        layers.push(LayerState {
            conv_w: alloc_private_filled(ctx, QKV_DIM * 4 * 2, 0x3C)?,
            conv_state: alloc_private_filled(ctx, QKV_DIM * 4 * 4, 0)?,
            a_log: alloc_private_filled(ctx, VH * 2, 0xBC)?,
            dt_bias: alloc_private_filled(ctx, VH * 2, 0)?,
            state: alloc_private_filled(ctx, VH * D * D * 4, 0)?,
            norm_w: alloc_private_filled(ctx, D * 2, 0x3C)?,
        });
    }
    ctx.commit_residency();

    let state_bytes_total = (LAYERS * VH * D * D * 4) as u64;
    let traffic_per_run = (LAYERS * (VH * D * D * 4 * 2 + QKV_DIM * 4 * 4 + QKV_DIM * 4 * 2)) as u64;

    let (_, diff_ms, _) = time_differential(ctx, 4, 14, |c, enc| {
        enc.setComputePipelineState(p_step);
        for l in 0..LAYERS {
            let ls = &layers[l];
            c.bind_buf(&qkv_buf, 0, 0);
            c.bind_buf(&z_buf, 0, 1);
            c.bind_buf(&a_buf, 0, 2);
            c.bind_buf(&b_buf, 0, 3);
            c.bind_buf(&ls.conv_w, 0, 4);
            c.bind_buf(&ls.conv_state, 0, 5);
            c.bind_buf(&ls.a_log, 0, 6);
            c.bind_buf(&ls.dt_bias, 0, 7);
            c.bind_buf(&ls.state, 0, 8);
            c.bind_buf(&ls.norm_w, 0, 9);
            c.bind_buf(&out_buf, 0, 10);
            c.bind_buf(&args, 0, 11);
            enc.setArgumentTable(Some(&c.arg_table));
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(VH, 1, 1), mtl_size(256, 1, 1));
        }
    })?;
    ctx.reset_residency();

    Ok(DeltaNetBenchResult {
        num_layers: LAYERS,
        state_bytes_total,
        diff_ms,
        us_per_layer: (diff_ms * 1000.0) / (LAYERS as f64),
        achieved_gbps: (traffic_per_run as f64) / (diff_ms * 1e6),
    })
}

pub fn run_phase0() -> Result<Phase0Report, String> {
    let mut ctx = Metal4Context::new()?;
    let summary: DeviceSummary = ctx.summary();
    let lib = ctx.compile_library(PHASE0_SHADER)?;

    let p_raw = ctx.make_pipeline(&lib, "raw_bw_probe", false, None)?;
    let p_q4_mlx = ctx.make_pipeline(&lib, "q4_matvec_mlx_fast", false, None)?;
    let p_q4_pak = ctx.make_pipeline(&lib, "q4_matvec_packed_fast", false, None)?;
    let p_q4_mat4 = ctx.make_pipeline(&lib, "q4_mat4_packed_fast", false, None)?;
    let p_rms = ctx.make_pipeline(&lib, "tiny_rmsnorm", false, None)?;
    let p_persist_rms = ctx.make_pipeline(&lib, "persistent_rmsnorm_chain", true, None)?;
    let p_pmoe_mlx = ctx.make_pipeline(&lib, "persistent_moe_40layers_mlx", true, None)?;
    let p_pmoe_pak = ctx.make_pipeline(&lib, "persistent_moe_40layers_packed", true, None)?;
    let p_np_moe_gu = ctx.make_pipeline(&lib, "moe9_packed_gate_up", false, None)?;
    let p_np_moe_dn = ctx.make_pipeline(&lib, "moe9_packed_down_accum", false, None)?;
    let p_dn_step = ctx.make_pipeline(&lib, "fused_deltanet_step", false, None)?;

    // 120 TGs (exact 2.0/core on 60-core M3 Ultra) x 384 threads = 1,440 SGs (24 SGs/core)!
    const PERSIST_MOE_TGS: usize = 120;

    let (mut checks, failure_control_passed) =
        verify_q4_and_batch4(&mut ctx, &p_q4_mlx, &p_q4_pak, &p_q4_mat4)?;
    checks.push(verify_persistent_rmsnorm(&mut ctx, &p_persist_rms)?);
    checks.extend(verify_persistent_moe(&mut ctx, &p_pmoe_mlx, &p_pmoe_pak, PERSIST_MOE_TGS)?);
    checks.push(verify_nonpersist_moe_packed(&mut ctx, &p_np_moe_gu, &p_np_moe_dn)?);
    checks.push(verify_deltanet(&mut ctx, &p_dn_step)?);

    let (
        raw_dram_shared_gbps,
        raw_dram_private_gbps,
        bandwidth_mlx_shared,
        bandwidth_packed_shared,
        bandwidth_packed_private,
        speculative_batch4,
    ) = bench_bandwidth_suite(&mut ctx, &p_raw, &p_q4_mlx, &p_q4_pak, &p_q4_mat4)?;

    let dispatch_tax = bench_dispatch_and_persistent_tax(&mut ctx, &p_rms, &p_persist_rms)?;
    let (persistent_moe_mlx, persistent_moe_packed) =
        bench_persistent_moe_40layers(&mut ctx, &p_pmoe_mlx, &p_pmoe_pak, PERSIST_MOE_TGS)?;
    let nonpersist_moe_packed =
        bench_nonpersist_moe_packed(&mut ctx, &p_np_moe_gu, &p_np_moe_dn)?;
    let deltanet = bench_deltanet(&mut ctx, &p_dn_step)?;

    let dense_non_moe_bytes = 1_032_550_656.0;
    let remaining_persist_barrier_ms = 0.5 * dispatch_tax.persistent_80_grid_barriers_ms;
    let remaining_m4_barrier_ms = 0.5 * dispatch_tax.m4_80_encoder_barriers_ms;

    let dense_mlx_ms = dense_non_moe_bytes / (bandwidth_mlx_shared.diff_gbps * 1e6);
    let projected_mlx_token_ms =
        dense_mlx_ms + persistent_moe_mlx.diff_ms + deltanet.diff_ms + remaining_persist_barrier_ms;
    let projected_mlx_tok_s = 1000.0 / projected_mlx_token_ms;

    let dense_pak_ms = dense_non_moe_bytes / (bandwidth_packed_shared.diff_gbps * 1e6);
    let projected_packed_token_ms =
        dense_pak_ms + persistent_moe_packed.diff_ms + deltanet.diff_ms + remaining_persist_barrier_ms;
    let projected_packed_tok_s = 1000.0 / projected_packed_token_ms;

    let nonpersist_packed_ms =
        dense_pak_ms + nonpersist_moe_packed.diff_ms + deltanet.diff_ms + remaining_m4_barrier_ms;
    let projected_best_single_ms = projected_mlx_token_ms
        .min(projected_packed_token_ms)
        .min(nonpersist_packed_ms);
    let projected_best_single_tok_s = 1000.0 / projected_best_single_ms;

    let projected_speculative_3tok_s =
        projected_best_single_tok_s * speculative_batch4.speedup_at_3_accepted;

    Ok(Phase0Report {
        device_name: summary.name,
        backend: summary.backend.display_label().to_string(),
        supports_apple9: summary.supports_apple9,
        supports_metal4: summary.supports_metal4,
        persistent_api_supported: summary.persistent_api_supported,
        timestamp_freq_hz: summary.timestamp_freq_hz,
        working_set_mb: summary.working_set_mb,
        checks,
        failure_control_passed,
        raw_dram_shared_gbps,
        raw_dram_private_gbps,
        bandwidth_mlx_shared,
        bandwidth_packed_shared,
        bandwidth_packed_private,
        speculative_batch4,
        dispatch_tax,
        persistent_moe_mlx,
        persistent_moe_packed,
        nonpersist_moe_packed,
        deltanet,
        projected_mlx_token_ms,
        projected_mlx_tok_s,
        projected_packed_token_ms,
        projected_packed_tok_s,
        projected_best_single_ms,
        projected_best_single_tok_s,
        projected_speculative_3tok_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spock witness (`specs/sinter_abliterate_recipes_and_bench.spock`): verifies `median_min`
    /// never panics on empty slices or `NaN` samples.
    #[test]
    fn bench_median_min_handles_nan_and_empty_without_panic() {
        assert_eq!(median_min(&mut []), (0.0, 0.0));
        let mut odd = [3.0, 1.0, 2.0];
        assert_eq!(median_min(&mut odd), (2.0, 1.0));
        let mut with_nan = [4.0, f64::NAN, 1.0];
        let (med, min) = median_min(&mut with_nan);
        assert_eq!(min, 1.0);
        assert_eq!(med, 4.0);
    }
}
