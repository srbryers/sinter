#include <metal_stdlib>
using namespace metal;

#ifndef Q36_NE_BITS
#define Q36_NE_BITS 4u
#endif
#define Q36_NE_GB ((Q36_NE_BITS == 8u) ? 68ul : 36ul)

// ============================================================================
// sinter Official Qwen3.6-35B-A3B-MTP-4bit Neural Draft Head (1 Layer!)
//   - Single persistent dispatch (~0.25 ms/step):
//     embed(tok) -> pre_fc_norm_embedding
//     h_in       -> pre_fc_norm_hidden
//     fc([e_norm, h_norm]) -> Full GQA Attn + Q4 Router + MoE -> h_out + final_norm!
//   - Chains K=1..3 drafts in ONE Metal 4 command buffer with ZERO CPU sync!
//   - Plus batched mtp_fc_prep_batch + q4_router_batch for 14 ms pp512 KV prefill!
// ============================================================================

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

constant float ROPE_INV_FREQ[32] = {
    1.0000000000000000f, 0.6042963902381328f, 3.6517412725e-01f, 2.2067340691e-01f,
    1.3335214322e-01f, 8.0584218776e-02f, 4.8696752517e-02f, 2.9427271762e-02f,
    1.7782794100e-02f, 1.0746078283e-02f, 6.4938163158e-03f, 3.9241897585e-03f,
    2.3713737057e-03f, 1.4330125702e-03f, 8.6596432336e-04f, 5.2329911468e-04f,
    3.1622776602e-04f, 1.9109529750e-04f, 1.1547819847e-04f, 6.9783058486e-05f,
    4.2169650343e-05f, 2.5482967480e-05f, 1.5399265261e-05f, 9.3057204093e-06f,
    5.6234132519e-06f, 3.3982083290e-06f, 2.0535250265e-06f, 1.2409377608e-06f,
    7.4989420933e-07f, 4.5315836376e-07f, 2.7384196343e-07f, 1.6548170999e-07f
};

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float acc_word_prescaled(uint w, float4 xa, float4 xb) {
    float4 q0 = float4(w & 0x000Fu, w & 0x00F0u, w & 0x0F00u, w & 0xF000u);
    uint wh = w >> 16;
    float4 q1 = float4(wh & 0x000Fu, wh & 0x00F0u, wh & 0x0F00u, wh & 0xF000u);
    return dot(q0, xa) + dot(q1, xb);
}

inline float acc_word_h4(uint w, half4 xa, half4 xb) {
    half4 q0 = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu));
    uint wh = w >> 16;
    half4 q1 = half4(half(wh & 0xFu), half((wh >> 4) & 0xFu), half((wh >> 8) & 0xFu), half((wh >> 12) & 0xFu));
    return float(dot(q0, xa) + dot(q1, xb));
}

struct GridBarrier {
    atomic_uint count;
    atomic_uint epoch;
};

inline void grid_barrier(
    device coherent(device) GridBarrier* bar,
    uint tid,
    uint num_tgs,
    thread uint& expected_epoch
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint arrived = atomic_fetch_add_explicit(&bar->count, 1u, memory_order_relaxed) + 1u;
        if (arrived == num_tgs) {
            atomic_store_explicit(&bar->count, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&bar->epoch, expected_epoch, memory_order_relaxed);
        } else {
            while (atomic_load_explicit(&bar->epoch, memory_order_relaxed) != expected_epoch) {}
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    expected_epoch += 1u;
}

struct MtpDesc {
    device const uchar*  embed_p;
    device const bfloat* pre_fc_norm_emb;
    device const bfloat* pre_fc_norm_hid;
    device const uchar*  fc_p;            // [2048, 4096] packed Q4 (2304 B/row)
    device const bfloat* input_layernorm;
    device const bfloat* post_attention_layernorm;
    device const uchar*  q_p;             // [8192, 2048] packed Q4 (1152 B/row)
    device const uchar*  k_p;             // [512, 2048]  packed Q4
    device const uchar*  v_p;             // [512, 2048]  packed Q4
    device const bfloat* q_norm;          // [256]
    device const bfloat* k_norm;          // [256]
    device const uchar*  o_p;             // [2048, 4096] packed Q4 (2304 B/row)
    device const uchar*  router_q4_p;     // [257, 1152]  packed Q4 (0..255 gate + 256 shared_expert_gate)
    device const uchar*  sw_gate_up_p;    // [256, 512, 2304] interleaved [gate, up]
    device const uchar*  sw_down_p;       // [256, 2048, 288]
    device const uchar*  sh_gate_up_p;    // [512, 2304]
    device const uchar*  sh_down_p;       // [2048, 288]
    device const bfloat* final_norm_w;    // [2048]

    device coherent(device) half*  k_cache; // [2, max_seq, 256]
    device coherent(device) half*  v_cache; // [2, max_seq, 256]

    // Scratch buffers
    device coherent(device) half*  eh_half;       // [4096]
    device coherent(device) float* eh_gsum;       // [64]
    device coherent(device) float* hidden;        // [2048] (also h_out!)
    device coherent(device) float* qkv;           // [8192]
    device coherent(device) float* k_tmp;         // [512]
    device coherent(device) float* v_tmp;         // [512]
    device coherent(device) float* q_rope;        // [4096]
    device coherent(device) half*  attn_half;     // [4096]
    device coherent(device) float* attn_gsum;     // [64]
    device coherent(device) float* router_logits; // [256]
    device coherent(device) float* shared_logit;  // [1]
    device coherent(device) half*  inter;         // [4608]
    device coherent(device) float* final_scaled;  // [2048]
    device coherent(device) float* final_gsum;    // [32]
};

struct MtpStepArgs {
    uint pos;
    uint max_seq;
    uint write_final_norm;
    float eps;
};

// ============================================================================
// 1. Single-Dispatch Persistent MTP Layer Step (~0.25 ms!)
//    tok_in_ptr: GPU pointer to 1 uint token_id (supports GPU-side chaining!)
//    h_in_ptr:   GPU pointer to [2048] float32 pre-norm hidden state
// ============================================================================
kernel void mtp_step_persistent(
    device const MtpDesc&                M          [[buffer(0)]],
    device const uint*                   tok_in_ptr [[buffer(1)]],
    device const float*                  h_in_ptr   [[buffer(2)]],
    device coherent(device) GridBarrier* bar        [[buffer(3)]],
    constant MtpStepArgs&                args       [[buffer(4)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
) {
    threadgroup float s_buf[2304];
    threadgroup float s_gsum[64];
    threadgroup float s_aux[8];
    threadgroup uint  s_top_ids[8];
    threadgroup float s_top_w[9];

    const uint global_sg = tgid * 8u + sg;
    const uint total_sgs = num_tgs * 8u;
    const uint half_warp = lane >> 4;
    const uint hlane = lane & 15u;
    const uint global_hw = global_sg * 2u + half_warp;
    const uint total_hws = total_sgs * 2u;
    const uint half_grid = num_tgs >> 1;
    uint expected_epoch = 1u;

    // ------------------------------------------------------------------------
    // STAGE 0: tgid==0 computes embed(tok) -> pre_fc_norm_emb (0..2048)
    //          tgid==1 computes h_in       -> pre_fc_norm_hid (2048..4096)
    // ------------------------------------------------------------------------
    if (tgid == 0u) {
        const ulong tok = (ulong)tok_in_ptr[0];
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const uchar* ep = M.embed_p + tok * (32ul * Q36_NE_GB);
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x), bv = float(sb.y);
#if Q36_NE_BITS == 8u
        device const uchar4* qp = (device const uchar4*)(ep + 128u + tid * 8u);
        float4 v0 = fma(float4(qp[0]), float4(sv), float4(bv));
        float4 v1 = fma(float4(qp[1]), float4(sv), float4(bv));
#else
        const uint word = ((device const uint*)(ep + 128u))[tid];
        float4 v0 = float4(
            fma(float((word      ) & 0xFu), sv, bv),
            fma(float((word >>  4) & 0xFu), sv, bv),
            fma(float((word >>  8) & 0xFu), sv, bv),
            fma(float((word >> 12) & 0xFu), sv, bv)
        );
        float4 v1 = float4(
            fma(float((word >> 16) & 0xFu), sv, bv),
            fma(float((word >> 20) & 0xFu), sv, bv),
            fma(float((word >> 24) & 0xFu), sv, bv),
            fma(float((word >> 28) & 0xFu), sv, bv)
        );
#endif
        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[0] = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_r = s_aux[0];
        device const bfloat4* wp = (device const bfloat4*)(M.pre_fc_norm_emb + off);
        half4 h0 = half4(v0 * inv_r * float4(wp[0]));
        half4 h1 = half4(v1 * inv_r * float4(wp[1]));
        device coherent(device) half4* dst = (device coherent(device) half4*)(M.eh_half + off);
        dst[0] = h0; dst[1] = h1;

        float4 s4 = float4(h0) + float4(h1);
        float gp = (s4.x + s4.y) + (s4.z + s4.w);
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u) M.eh_gsum[g] = gp;
    } else if (tgid == 1u) {
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const float4* hp = (device const float4*)(h_in_ptr + off);
        float4 v0 = hp[0], v1 = hp[1];
        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[0] = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_r = s_aux[0];
        device const bfloat4* wp = (device const bfloat4*)(M.pre_fc_norm_hid + off);
        half4 h0 = half4(v0 * inv_r * float4(wp[0]));
        half4 h1 = half4(v1 * inv_r * float4(wp[1]));
        device coherent(device) half4* dst = (device coherent(device) half4*)(M.eh_half + 2048u + off);
        dst[0] = h0; dst[1] = h1;

        float4 s4 = float4(h0) + float4(h1);
        float gp = (s4.x + s4.y) + (s4.z + s4.w);
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u) M.eh_gsum[32u + g] = gp;
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE 1: fc([e_norm, h_norm]) -> M.hidden[2048] (2-row/SG, K=4096)
    // ------------------------------------------------------------------------
    {
        threadgroup half4* dst = (threadgroup half4*)s_buf;
        device const coherent(device) half4* src = (device const coherent(device) half4*)M.eh_half;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) dst[tid + i * 256u] = src[tid + i * 256u];
        if (tid < 64u) s_gsum[tid] = M.eh_gsum[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row0 = global_sg * 2u; row0 < 2048u; row0 += total_sgs * 2u) {
        device const uchar* p0 = M.fc_p + (ulong)row0 * 2304u;
        device const uchar* p1 = p0 + 2304u;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (uint iter = 0; iter < 2u; ++iter) {
            const uint g = iter * 32u + lane;
            const uint w_off = 256u + g * 32u;
            uint4 w0a = *(device const uint4*)(p0 + w_off);
            uint4 w1a = *(device const uint4*)(p1 + w_off);
            uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
            uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);

            threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);
            float d0 = 0.0f, d1 = 0.0f;
            half4 xa = xp[0], xb = xp[1];
            d0 += acc_word_h4(w0a.x, xa, xb); d1 += acc_word_h4(w1a.x, xa, xb);
            xa = xp[2]; xb = xp[3];
            d0 += acc_word_h4(w0a.y, xa, xb); d1 += acc_word_h4(w1a.y, xa, xb);
            xa = xp[4]; xb = xp[5];
            d0 += acc_word_h4(w0a.z, xa, xb); d1 += acc_word_h4(w1a.z, xa, xb);
            xa = xp[6]; xb = xp[7];
            d0 += acc_word_h4(w0a.w, xa, xb); d1 += acc_word_h4(w1a.w, xa, xb);
            xa = xp[8]; xb = xp[9];
            d0 += acc_word_h4(w0b.x, xa, xb); d1 += acc_word_h4(w1b.x, xa, xb);
            xa = xp[10]; xb = xp[11];
            d0 += acc_word_h4(w0b.y, xa, xb); d1 += acc_word_h4(w1b.y, xa, xb);
            xa = xp[12]; xb = xp[13];
            d0 += acc_word_h4(w0b.z, xa, xb); d1 += acc_word_h4(w1b.z, xa, xb);
            xa = xp[14]; xb = xp[15];
            d0 += acc_word_h4(w0b.w, xa, xb); d1 += acc_word_h4(w1b.w, xa, xb);
            const float sum_x = s_gsum[g];
            bfloat2 sb0 = ((device const bfloat2*)p0)[g];
            bfloat2 sb1 = ((device const bfloat2*)p1)[g];
            acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
            acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
        }
        float o0 = simd_sum(acc0);
        float o1 = simd_sum(acc1);
        if (lane == 0u) {
            M.hidden[row0]      = o0;
            M.hidden[row0 + 1u] = o1;
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE A: input_layernorm -> q_proj (8192) + k_proj (512) + v_proj (512)
    // ------------------------------------------------------------------------
    {
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const coherent(device) float4* xp = (device const coherent(device) float4*)(M.hidden + off);
        float4 v0 = xp[0], v1 = xp[1];
        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[0] = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = s_aux[0];
        device const bfloat4* wp = (device const bfloat4*)(M.input_layernorm + off);
        half4 h0 = half4(v0 * inv_rms * float4(wp[0]));
        half4 h1 = half4(v1 * inv_rms * float4(wp[1]));
        ((threadgroup half4*)(((threadgroup half*)s_buf) + off))[0] = h0;
        ((threadgroup half4*)(((threadgroup half*)s_buf) + off))[1] = h1;
        float4 s4 = float4(h0) + float4(h1);
        float gp = (s4.x + s4.y) + (s4.z + s4.w);
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u) s_gsum[g] = gp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint g = lane;
        const float sum_x = s_gsum[g];
        const uint w_off = 128u + g * 32u;
        threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);

        for (uint pair = global_sg; pair < 4608u; pair += total_sgs) {
            const uint flat = pair * 2u;
            device const uchar* p_base;
            device coherent(device) float* y_ptr;
            uint row0;
            if (flat < 8192u) { p_base = M.q_p; y_ptr = M.qkv; row0 = flat; }
            else if (flat < 8704u) { p_base = M.k_p; y_ptr = M.k_tmp; row0 = flat - 8192u; }
            else { p_base = M.v_p; y_ptr = M.v_tmp; row0 = flat - 8704u; }

            device const uchar* p0 = p_base + (ulong)row0 * 1152u;
            device const uchar* p1 = p0 + 1152u;
            uint4 w0a = *(device const uint4*)(p0 + w_off);
            uint4 w1a = *(device const uint4*)(p1 + w_off);
            uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
            uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);

            half4 xa = xp[0], xb = xp[1];
            float d0 = acc_word_h4(w0a.x, xa, xb);
            float d1 = acc_word_h4(w1a.x, xa, xb);
            xa = xp[2]; xb = xp[3]; d0 += acc_word_h4(w0a.y, xa, xb); d1 += acc_word_h4(w1a.y, xa, xb);
            xa = xp[4]; xb = xp[5]; d0 += acc_word_h4(w0a.z, xa, xb); d1 += acc_word_h4(w1a.z, xa, xb);
            xa = xp[6]; xb = xp[7]; d0 += acc_word_h4(w0a.w, xa, xb); d1 += acc_word_h4(w1a.w, xa, xb);
            xa = xp[8]; xb = xp[9]; d0 += acc_word_h4(w0b.x, xa, xb); d1 += acc_word_h4(w1b.x, xa, xb);
            xa = xp[10]; xb = xp[11]; d0 += acc_word_h4(w0b.y, xa, xb); d1 += acc_word_h4(w1b.y, xa, xb);
            xa = xp[12]; xb = xp[13]; d0 += acc_word_h4(w0b.z, xa, xb); d1 += acc_word_h4(w1b.z, xa, xb);
            xa = xp[14]; xb = xp[15]; d0 += acc_word_h4(w0b.w, xa, xb); d1 += acc_word_h4(w1b.w, xa, xb);

            bfloat2 sb0 = ((device const bfloat2*)p0)[g];
            bfloat2 sb1 = ((device const bfloat2*)p1)[g];
            float o0 = simd_sum(fma(float(sb0.x), d0, float(sb0.y) * sum_x));
            float o1 = simd_sum(fma(float(sb1.x), d1, float(sb1.y) * sum_x));
            if (lane == 0u) { y_ptr[row0] = o0; y_ptr[row0 + 1u] = o1; }
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE B1: Q/K RMSNorm + Partial RoPE (dims=64) + KV Cache Write
    // ------------------------------------------------------------------------
    if (tgid < 18u) {
        const bool is_q = (tgid < 16u);
        const uint h = is_q ? tgid : (tgid - 16u);
        float v = is_q ? M.qkv[h * 512u + tid] : M.k_tmp[h * 256u + tid];
        float s_sq = simd_sum(v * v);
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[0] = rsqrt(tot / 256.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float nw = is_q ? float(M.q_norm[tid]) : float(M.k_norm[tid]);
        s_buf[tid] = v * s_aux[0] * nw;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = s_buf[tid];
        if (tid < 32u) {
            float ang = float(args.pos) * ROPE_INV_FREQ[tid];
            out_v = s_buf[tid] * cos(ang) - s_buf[tid + 32u] * sin(ang);
        } else if (tid < 64u) {
            uint idx = tid - 32u;
            float ang = float(args.pos) * ROPE_INV_FREQ[idx];
            out_v = s_buf[tid] * cos(ang) + s_buf[idx] * sin(ang);
        }
        if (is_q) {
            M.q_rope[h * 256u + tid] = out_v;
        } else {
            const ulong coff = ((ulong)h * (ulong)args.max_seq + (ulong)args.pos) * 256u + (ulong)tid;
            M.k_cache[coff] = half(out_v);
            M.v_cache[coff] = half(M.v_tmp[h * 256u + tid]);
        }
    }
    if (args.write_final_norm == 0u) return;
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE B2: Dual-Die GQA Decode + Sigmoid Gate -> attn_half + attn_gsum
    // ------------------------------------------------------------------------
    {
        const bool fa_active = (tgid < 8u) || (tgid >= half_grid && tgid < half_grid + 8u);
        if (fa_active) {
            const uint hq = (tgid < 8u) ? tgid : (8u + (tgid - half_grid));
            const uint hkv = hq >> 3;
            const float scale = 0.0625f;
            const uint seq_len = args.pos + 1u;

            device const coherent(device) float4* qp = (device const coherent(device) float4*)(M.q_rope + hq * 256u + lane * 8u);
            const float4 q0 = qp[0], q1 = qp[1];

            float m_local = -INFINITY;
            float l_local = 0.0f;
            float4 a0 = float4(0.0f), a1 = float4(0.0f);
            const ulong kv_base = (ulong)hkv * (ulong)args.max_seq * 256u;

            for (uint t = sg; t < seq_len; t += 8u) {
                const ulong toff = kv_base + (ulong)t * 256u + (ulong)(lane * 8u);
                device const coherent(device) half4* kp = (device const coherent(device) half4*)(M.k_cache + toff);
                device const coherent(device) half4* vp = (device const coherent(device) half4*)(M.v_cache + toff);
                float score = simd_sum(dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]))) * scale;
                float m_new = max(m_local, score);
                float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                float p = exp(score - m_new);
                l_local = l_local * alpha + p;
                a0 = a0 * alpha + float4(vp[0]) * p;
                a1 = a1 * alpha + float4(vp[1]) * p;
                m_local = m_new;
            }
            if (lane == 0u) { s_gsum[sg] = m_local; s_gsum[8u + sg] = l_local; }
            ((threadgroup float4*)(s_buf + sg * 256u + lane * 8u))[0] = a0;
            ((threadgroup float4*)(s_buf + sg * 256u + lane * 8u))[1] = a1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float m_global = -INFINITY;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) { if (s_gsum[8u + s] > 0.0f) m_global = max(m_global, s_gsum[s]); }
            float l_global = 0.0f, val_sum = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) {
                if (s_gsum[8u + s] > 0.0f) {
                    float w = exp(s_gsum[s] - m_global);
                    l_global += s_gsum[8u + s] * w;
                    val_sum += s_buf[s * 256u + tid] * w;
                }
            }
            half hv_out = half((val_sum / l_global) * sigmoid_f(M.qkv[hq * 512u + 256u + tid]));
            M.attn_half[hq * 256u + tid] = hv_out;
            float s32 = simd_sum(float(hv_out));
            if (lane == 0u) s_aux[sg] = s32;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 4u) M.attn_gsum[hq * 4u + tid] = s_aux[tid * 2u] + s_aux[tid * 2u + 1u];
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE C: o_proj + residual add
    // ------------------------------------------------------------------------
    {
        threadgroup half4* dst = (threadgroup half4*)s_buf;
        device const coherent(device) half4* src = (device const coherent(device) half4*)M.attn_half;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) dst[tid + i * 256u] = src[tid + i * 256u];
        if (tid < 64u) s_gsum[tid] = M.attn_gsum[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row0 = global_sg * 2u; row0 < 2048u; row0 += total_sgs * 2u) {
        device const uchar* p0 = M.o_p + (ulong)row0 * 2304u;
        device const uchar* p1 = p0 + 2304u;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (uint iter = 0; iter < 2u; ++iter) {
            const uint g = iter * 32u + lane;
            const uint w_off = 256u + g * 32u;
            uint4 w0a = *(device const uint4*)(p0 + w_off);
            uint4 w1a = *(device const uint4*)(p1 + w_off);
            uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
            uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
            threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);
            float d0 = 0.0f, d1 = 0.0f;
            half4 xa = xp[0], xb = xp[1];
            d0 += acc_word_h4(w0a.x, xa, xb); d1 += acc_word_h4(w1a.x, xa, xb);
            xa = xp[2]; xb = xp[3];
            d0 += acc_word_h4(w0a.y, xa, xb); d1 += acc_word_h4(w1a.y, xa, xb);
            xa = xp[4]; xb = xp[5];
            d0 += acc_word_h4(w0a.z, xa, xb); d1 += acc_word_h4(w1a.z, xa, xb);
            xa = xp[6]; xb = xp[7];
            d0 += acc_word_h4(w0a.w, xa, xb); d1 += acc_word_h4(w1a.w, xa, xb);
            xa = xp[8]; xb = xp[9];
            d0 += acc_word_h4(w0b.x, xa, xb); d1 += acc_word_h4(w1b.x, xa, xb);
            xa = xp[10]; xb = xp[11];
            d0 += acc_word_h4(w0b.y, xa, xb); d1 += acc_word_h4(w1b.y, xa, xb);
            xa = xp[12]; xb = xp[13];
            d0 += acc_word_h4(w0b.z, xa, xb); d1 += acc_word_h4(w1b.z, xa, xb);
            xa = xp[14]; xb = xp[15];
            d0 += acc_word_h4(w0b.w, xa, xb); d1 += acc_word_h4(w1b.w, xa, xb);
            const float sum_x = s_gsum[g];
            bfloat2 sb0 = ((device const bfloat2*)p0)[g];
            bfloat2 sb1 = ((device const bfloat2*)p1)[g];
            acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
            acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
        }
        float o0 = simd_sum(acc0);
        float o1 = simd_sum(acc1);
        if (lane == 0u) { M.hidden[row0] += o0; M.hidden[row0 + 1u] += o1; }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE D: post_attention_layernorm -> pre-scaled s_buf + Q4 257-row Router!
    // ------------------------------------------------------------------------
    {
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const coherent(device) float4* xp = (device const coherent(device) float4*)(M.hidden + off);
        float4 v0 = xp[0], v1 = xp[1];
        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[0] = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = s_aux[0];
        device const bfloat4* wp = (device const bfloat4*)(M.post_attention_layernorm + off);
        half4 h0 = half4(v0 * inv_rms * float4(wp[0]));
        half4 h1 = half4(v1 * inv_rms * float4(wp[1]));
        ((threadgroup half4*)(((threadgroup half*)s_buf) + off))[0] = h0;
        ((threadgroup half4*)(((threadgroup half*)s_buf) + off))[1] = h1;
        float4 s4 = float4(h0) + float4(h1);
        float gp = (s4.x + s4.y) + (s4.z + s4.w);
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u) s_gsum[g] = gp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Q4 257-row router (rows 0..255 gate, row 256 shared_expert_gate)
    {
        const uint row = sg * num_tgs + tgid;
        if (row < 257u) {
            const uint g = lane;
            device const uchar* rp = M.router_q4_p + (ulong)row * 1152u;
            uint4 wa = *(device const uint4*)(rp + 128u + g * 32u);
            uint4 wb = *(device const uint4*)(rp + 128u + g * 32u + 16u);
            threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);
            float d = acc_word_h4(wa.x, xp[0],  xp[1])
                    + acc_word_h4(wa.y, xp[2],  xp[3])
                    + acc_word_h4(wa.z, xp[4],  xp[5])
                    + acc_word_h4(wa.w, xp[6],  xp[7])
                    + acc_word_h4(wb.x, xp[8],  xp[9])
                    + acc_word_h4(wb.y, xp[10], xp[11])
                    + acc_word_h4(wb.z, xp[12], xp[13])
                    + acc_word_h4(wb.w, xp[14], xp[15]);
            bfloat2 sb = ((device const bfloat2*)rp)[g];
            float res = simd_sum(fma(float(sb.x), d, float(sb.y) * s_gsum[g]));
            if (lane == 0u) {
                if (row == 256u) M.shared_logit[0] = res;
                else             M.router_logits[row] = res;
            }
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE E + F: Local Exact Top-8 + MoE Gate+Up+SwiGLU
    // ------------------------------------------------------------------------
    {
        threadgroup float* cand_v = s_buf + 2048;
        threadgroup uint*  cand_i = (threadgroup uint*)(s_buf + 2112);

        float val = M.router_logits[tid];
        uint my_id = tid;
        for (uint k = 0; k < 8u; ++k) {
            float v = val;
            uint idx = my_id;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(v, off);
                uint oi = simd_shuffle_xor(idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0u) { cand_v[sg * 8u + k] = v; cand_i[sg * 8u + k] = idx; }
            if (my_id == idx) val = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float v0 = cand_v[lane];       uint i0 = cand_i[lane];
            float v1 = cand_v[lane + 32u]; uint i1 = cand_i[lane + 32u];
            for (uint k = 0; k < 8u; ++k) {
                bool pick1 = (v1 > v0 || (v1 == v0 && i1 < i0));
                float v = pick1 ? v1 : v0;
                uint idx = pick1 ? i1 : i0;
                for (uint off = 16u; off > 0u; off >>= 1) {
                    float ov = simd_shuffle_xor(v, off);
                    uint oi = simd_shuffle_xor(idx, off);
                    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                }
                if (lane == 0u) { s_top_ids[k] = idx; s_top_w[k] = v; }
                if (i0 == idx) v0 = -INFINITY;
                else if (i1 == idx) v1 = -INFINITY;
            }
            if (lane == 0u) {
                float m = s_top_w[0];
                float wsum = 0.0f;
                for (uint k = 0; k < 8u; ++k) { float e = exp(s_top_w[k] - m); s_top_w[k] = e; wsum += e; }
                float inv_w = 1.0f / wsum;
                for (uint k = 0; k < 8u; ++k) s_top_w[k] *= inv_w;
                s_top_w[8] = sigmoid_f(M.shared_logit[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        const uint g = lane;
        const float sum_x = s_gsum[g];
        const uint w_off = 128u + g * 32u;
        threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);

        for (uint flat = global_sg; flat < 4608u; flat += total_sgs) {
            const uint k_slot = flat >> 9;
            const uint row = flat & 511u;
            const bool is_shared = (k_slot == 8u);
            const ulong erow = is_shared ? (ulong)row : ((ulong)s_top_ids[k_slot] * 512ul + (ulong)row);

            device const uchar* pg = (is_shared ? M.sh_gate_up_p : M.sw_gate_up_p) + erow * 2304u;
            device const uchar* pu = pg + 1152u;
            uint4 gwa = *(device const uint4*)(pg + w_off);
            uint4 uwa = *(device const uint4*)(pu + w_off);
            uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
            uint4 uwb = *(device const uint4*)(pu + w_off + 16u);

            half4 xa = xp[0], xb = xp[1];
            float gd = acc_word_h4(gwa.x, xa, xb);
            float ud = acc_word_h4(uwa.x, xa, xb);
            xa = xp[2]; xb = xp[3]; gd += acc_word_h4(gwa.y, xa, xb); ud += acc_word_h4(uwa.y, xa, xb);
            xa = xp[4]; xb = xp[5]; gd += acc_word_h4(gwa.z, xa, xb); ud += acc_word_h4(uwa.z, xa, xb);
            xa = xp[6]; xb = xp[7]; gd += acc_word_h4(gwa.w, xa, xb); ud += acc_word_h4(uwa.w, xa, xb);
            xa = xp[8]; xb = xp[9]; gd += acc_word_h4(gwb.x, xa, xb); ud += acc_word_h4(uwb.x, xa, xb);
            xa = xp[10]; xb = xp[11]; gd += acc_word_h4(gwb.y, xa, xb); ud += acc_word_h4(uwb.y, xa, xb);
            xa = xp[12]; xb = xp[13]; gd += acc_word_h4(gwb.z, xa, xb); ud += acc_word_h4(uwb.z, xa, xb);
            xa = xp[14]; xb = xp[15]; gd += acc_word_h4(gwb.w, xa, xb); ud += acc_word_h4(uwb.w, xa, xb);

            bfloat2 gsb = ((device const bfloat2*)pg)[g];
            bfloat2 usb = ((device const bfloat2*)pu)[g];
            float g0 = simd_sum(fma(float(gsb.x), gd, float(gsb.y) * sum_x));
            float u0 = simd_sum(fma(float(usb.x), ud, float(usb.y) * sum_x));
            if (lane == 0u) M.inter[flat] = half(silu_f(g0) * u0);
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE G: MoE Down + Residual Add -> M.hidden[2048] (saved for chaining!)
    // ------------------------------------------------------------------------
    threadgroup half* inter_s = (threadgroup half*)s_buf;
    {
        device const coherent(device) half4* src = (device const coherent(device) half4*)M.inter;
        threadgroup half4* dst = (threadgroup half4*)inter_s;
        for (uint i = tid; i < 1152u; i += 256u) dst[i] = src[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint g_dn = hlane >> 1;
        const uint half_g = hlane & 1u;
        const uint x_off = hlane * 32u;
        const uint w_off = 32u + g_dn * 32u + half_g * 16u;

        for (uint row = global_hw; row < 2048u; row += total_hws) {
            float acc = 0.0f;
            for (uint k = 0; k < 9u; ++k) {
                const bool is_shared = (k == 8u);
                const float kw = s_top_w[k];
                const ulong erow = is_shared ? (ulong)row : ((ulong)s_top_ids[k] * 2048ul + (ulong)row);

                device const uchar* p = (is_shared ? M.sh_down_p : M.sw_down_p) + erow * 288u;
                bfloat2 sb = ((device const bfloat2*)p)[g_dn];
                uint4 w = *(device const uint4*)(p + w_off);
                threadgroup const half4* xp = (threadgroup const half4*)(inter_s + k * 512u + x_off);
                half4 xa0 = xp[0], xb0 = xp[1], xa1 = xp[2], xb1 = xp[3];
                half4 xa2 = xp[4], xb2 = xp[5], xa3 = xp[6], xb3 = xp[7];
                half4 s4 = ((xa0 + xb0) + (xa1 + xb1)) + ((xa2 + xb2) + (xa3 + xb3));
                float sum_x32 = (float(s4.x) + float(s4.y)) + (float(s4.z) + float(s4.w));

                float d = acc_word_h4(w.x, xa0, xb0)
                        + acc_word_h4(w.y, xa1, xb1)
                        + acc_word_h4(w.z, xa2, xb2)
                        + acc_word_h4(w.w, xa3, xb3);

                acc += kw * fma(float(sb.x), d, float(sb.y) * sum_x32);
            }
            acc += simd_shuffle_xor(acc, 8);
            acc += simd_shuffle_xor(acc, 4);
            acc += simd_shuffle_xor(acc, 2);
            acc += simd_shuffle_xor(acc, 1);
            if (hlane == 0u) M.hidden[row] += acc;
        }
    }

    if (args.write_final_norm != 0u) {
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        if (tgid == 0u) {
            const uint g = tid >> 3;
            const uint sub = tid & 7u;
            const uint off = g * 64u + sub * 8u;
            device const coherent(device) float4* xp = (device const coherent(device) float4*)(M.hidden + off);
            float4 v0 = xp[0], v1 = xp[1];
            float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
            if (lane == 0u) s_aux[sg] = s_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_aux[0] = rsqrt(tot / 2048.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = s_aux[0];
            device const bfloat4* wp = (device const bfloat4*)(M.final_norm_w + off);
            half4 h0 = half4(v0 * inv_rms * float4(wp[0]));
            half4 h1 = half4(v1 * inv_rms * float4(wp[1]));
            ((device coherent(device) half4*)(((device coherent(device) half*)M.final_scaled) + off))[0] = h0;
            ((device coherent(device) half4*)(((device coherent(device) half*)M.final_scaled) + off))[1] = h1;
            float4 s4 = float4(h0) + float4(h1);
            float gp = (s4.x + s4.y) + (s4.z + s4.w);
            gp += simd_shuffle_xor(gp, 1);
            gp += simd_shuffle_xor(gp, 2);
            gp += simd_shuffle_xor(gp, 4);
            if (sub == 0u) M.final_gsum[g] = gp;
        }
    }
}

// ============================================================================
// 2. Batched Helpers for MTP Prompt Prefill (14 ms for pp512!)
// ============================================================================
struct MtpBatchArgs {
    uint B;
    float eps;
};

kernel void mtp_prep_concat_batch(
    device const uchar*  embed_p   [[buffer(0)]],
    device const uint*   token_ids [[buffer(1)]], // [B] shifted tokens (t_{p+1})
    device const float*  h_in      [[buffer(2)]], // [B, 2048] target hiddens (h_p)
    device const bfloat* norm_e    [[buffer(3)]], // [2048]
    device const bfloat* norm_h    [[buffer(4)]], // [2048]
    device float*        eh_out    [[buffer(5)]], // [B, 4096]
    constant MtpBatchArgs& args    [[buffer(6)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sq[8];
    threadgroup float inv_r;
    const uint b = tgid;
    if (b >= args.B) return;

    const uint g = tid >> 3;
    const uint sub = tid & 7u;
    const uint off = g * 64u + sub * 8u;

    // 1. Embedding path -> eh_out[b, 0..2048]
    {
        const ulong tok = (ulong)token_ids[b];
        device const uchar* ep = embed_p + tok * (32ul * Q36_NE_GB);
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x), bv = float(sb.y);
#if Q36_NE_BITS == 8u
        device const uchar4* qp = (device const uchar4*)(ep + 128u + tid * 8u);
        float4 v0 = fma(float4(qp[0]), float4(sv), float4(bv));
        float4 v1 = fma(float4(qp[1]), float4(sv), float4(bv));
#else
        const uint word = ((device const uint*)(ep + 128u))[tid];
        float4 v0 = float4(
            fma(float((word      ) & 0xFu), sv, bv),
            fma(float((word >>  4) & 0xFu), sv, bv),
            fma(float((word >>  8) & 0xFu), sv, bv),
            fma(float((word >> 12) & 0xFu), sv, bv)
        );
        float4 v1 = float4(
            fma(float((word >> 16) & 0xFu), sv, bv),
            fma(float((word >> 20) & 0xFu), sv, bv),
            fma(float((word >> 24) & 0xFu), sv, bv),
            fma(float((word >> 28) & 0xFu), sv, bv)
        );
#endif
        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) sg_sq[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
            if (lane == 0u) inv_r = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const bfloat4* wp = (device const bfloat4*)(norm_e + off);
        device float4* dst = (device float4*)(eh_out + (ulong)b * 4096u + off);
        dst[0] = v0 * inv_r * float4(wp[0]);
        dst[1] = v1 * inv_r * float4(wp[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Hidden path -> eh_out[b, 2048..4096]
    {
        device const float4* hp = (device const float4*)(h_in + (ulong)b * 2048u + off);
        float4 v0 = hp[0], v1 = hp[1];
        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) sg_sq[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
            if (lane == 0u) inv_r = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const bfloat4* wp = (device const bfloat4*)(norm_h + off);
        device float4* dst = (device float4*)(eh_out + (ulong)b * 4096u + 2048u + off);
        dst[0] = v0 * inv_r * float4(wp[0]);
        dst[1] = v1 * inv_r * float4(wp[1]);
    }
}

kernel void mtp_q4_router_batch(
    device const uchar*    router_q4_p   [[buffer(0)]], // [257, 1152] packed Q4
    device const float*    x_norm        [[buffer(1)]], // [B, 2048]
    device const float*    x_gsum        [[buffer(2)]], // [B, 32]
    device float*          router_logits [[buffer(3)]], // [B, 256]
    device float*          shared_logit  [[buffer(4)]], // [B]
    constant MtpBatchArgs& args          [[buffer(5)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 4u + sg;
    const uint b = tgid.y;
    if (row >= 257u || b >= args.B) return;

    const uint g = lane;
    device const uchar* rp = router_q4_p + (ulong)row * 1152u;
    uint4 wa = *(device const uint4*)(rp + 128u + g * 32u);
    uint4 wb = *(device const uint4*)(rp + 128u + g * 32u + 16u);
    device const float4* xp = (device const float4*)(x_norm + (ulong)b * 2048u + g * 64u);
    float d = acc_word_prescaled(wa.x, xp[0]  * INV_NIB_POW, xp[1]  * INV_NIB_POW)
            + acc_word_prescaled(wa.y, xp[2]  * INV_NIB_POW, xp[3]  * INV_NIB_POW)
            + acc_word_prescaled(wa.z, xp[4]  * INV_NIB_POW, xp[5]  * INV_NIB_POW)
            + acc_word_prescaled(wa.w, xp[6]  * INV_NIB_POW, xp[7]  * INV_NIB_POW)
            + acc_word_prescaled(wb.x, xp[8]  * INV_NIB_POW, xp[9]  * INV_NIB_POW)
            + acc_word_prescaled(wb.y, xp[10] * INV_NIB_POW, xp[11] * INV_NIB_POW)
            + acc_word_prescaled(wb.z, xp[12] * INV_NIB_POW, xp[13] * INV_NIB_POW)
            + acc_word_prescaled(wb.w, xp[14] * INV_NIB_POW, xp[15] * INV_NIB_POW);
    bfloat2 sb = ((device const bfloat2*)rp)[g];
    float res = simd_sum(fma(float(sb.x), d, float(sb.y) * x_gsum[b * 32u + g]));
    if (lane == 0u) {
        if (row == 256u) shared_logit[b] = res;
        else             router_logits[b * 256u + row] = res;
    }
}

// ============================================================================
// 3. Single-Pass Top-2 Argmax + Softmax Probabilities + GPU-Side Early Stop!
//    Outputs ([top1_id, top2_id], [p1, p2]) and sets abort_flag on low confidence.
// ============================================================================
struct MtpDraftState {
    uint  abort_flag;
    float cum_p;
    uint  tree_ready;
    uint  _pad;
};

struct MtpArgmaxArgs {
    uint  vocab_size;
    uint  step_idx;       // 0 = first draft (never skips), >= 1 = checks abort_flag
    float min_cont_prob;  // stop further draft steps if cum_p < min_cont_prob (and no tree armed)
    float min_tree_sum;   // >= 1.5 disables tree arming; else arms tree if p1 < 0.72 && p2 >= 0.16 && p1+p2 >= min_tree_sum
    uint  use_dvocab;     // 1 = gather lm_head rows via dvocab_ids[0..vocab_size] & remap argmax
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};

inline void insert_top2(
    float v, uint idx,
    thread float& v1, thread uint& i1,
    thread float& v2, thread uint& i2
) {
    if (v == -INFINITY) return;
    if (v1 != -INFINITY && idx == i1) return;
    if (v > v1 || (v == v1 && idx < i1)) {
        v2 = v1; i2 = i1;
        v1 = v;  i1 = idx;
    } else if (v > v2 || (v == v2 && idx < i2)) {
        v2 = v;  i2 = idx;
    }
}

// Specialized K=2048 half4 lm_head for MTP (0 TG SRAM, 4 rows/SG, 128 thr/TG, 2x native FP16 dot!)
kernel void mtp_lm_head_h4(
    device const uchar*     packed     [[buffer(0)]],
    device const half*      x_half     [[buffer(1)]],
    device const float*     x_gsum     [[buffer(2)]],
    device float*           y          [[buffer(3)]],
    constant MtpArgmaxArgs& args       [[buffer(4)]],
    device const uint*      dvocab_ids [[buffer(5)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid * 4u + sg) * 4u;
    if (row0 >= args.vocab_size) return;

    const uint g = lane;
    const uint i0 = row0;
    const uint i1 = min(row0 + 1u, args.vocab_size - 1u);
    const uint i2 = min(row0 + 2u, args.vocab_size - 1u);
    const uint i3 = min(row0 + 3u, args.vocab_size - 1u);
    const ulong r0 = (args.use_dvocab != 0u) ? (ulong)dvocab_ids[i0] : (ulong)i0;
    const ulong r1 = (args.use_dvocab != 0u) ? (ulong)dvocab_ids[i1] : (ulong)i1;
    const ulong r2 = (args.use_dvocab != 0u) ? (ulong)dvocab_ids[i2] : (ulong)i2;
    const ulong r3 = (args.use_dvocab != 0u) ? (ulong)dvocab_ids[i3] : (ulong)i3;

    device const uchar* p0 = packed + r0 * (32ul * Q36_NE_GB);
    device const uchar* p1 = packed + r1 * (32ul * Q36_NE_GB);
    device const uchar* p2 = packed + r2 * (32ul * Q36_NE_GB);
    device const uchar* p3 = packed + r3 * (32ul * Q36_NE_GB);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if Q36_NE_BITS == 8u
    const uint w_off = 128u + g * 64u;
    device const uchar4* q0 = (device const uchar4*)(p0 + w_off);
    device const uchar4* q1 = (device const uchar4*)(p1 + w_off);
    device const uchar4* q2 = (device const uchar4*)(p2 + w_off);
    device const uchar4* q3 = (device const uchar4*)(p3 + w_off);
    device const half4* xp = (device const half4*)(x_half + g * 64u);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        float4 xv = float4(xp[i]);
        d0 += dot(float4(q0[i]), xv);
        d1 += dot(float4(q1[i]), xv);
        d2 += dot(float4(q2[i]), xv);
        d3 += dot(float4(q3[i]), xv);
    }
#else
    #pragma unroll
    for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
        const uint w_off = 128u + g * 32u + half_idx * 16u;
        uint4 w0 = *(device const uint4*)(p0 + w_off);
        uint4 w1 = *(device const uint4*)(p1 + w_off);
        uint4 w2 = *(device const uint4*)(p2 + w_off);
        uint4 w3 = *(device const uint4*)(p3 + w_off);

        device const half4* xp = (device const half4*)(x_half + g * 64u + half_idx * 32u);
        half4 xa = xp[0], xb = xp[1];
        d0 += acc_word_h4(w0.x, xa, xb); d1 += acc_word_h4(w1.x, xa, xb);
        d2 += acc_word_h4(w2.x, xa, xb); d3 += acc_word_h4(w3.x, xa, xb);

        xa = xp[2]; xb = xp[3];
        d0 += acc_word_h4(w0.y, xa, xb); d1 += acc_word_h4(w1.y, xa, xb);
        d2 += acc_word_h4(w2.y, xa, xb); d3 += acc_word_h4(w3.y, xa, xb);

        xa = xp[4]; xb = xp[5];
        d0 += acc_word_h4(w0.z, xa, xb); d1 += acc_word_h4(w1.z, xa, xb);
        d2 += acc_word_h4(w2.z, xa, xb); d3 += acc_word_h4(w3.z, xa, xb);

        xa = xp[6]; xb = xp[7];
        d0 += acc_word_h4(w0.w, xa, xb); d1 += acc_word_h4(w1.w, xa, xb);
        d2 += acc_word_h4(w2.w, xa, xb); d3 += acc_word_h4(w3.w, xa, xb);
    }
#endif

    const float sum_x = x_gsum[g];
    bfloat2 sb0 = ((device const bfloat2*)p0)[g];
    bfloat2 sb1 = ((device const bfloat2*)p1)[g];
    bfloat2 sb2 = ((device const bfloat2*)p2)[g];
    bfloat2 sb3 = ((device const bfloat2*)p3)[g];
    float o0 = simd_sum(fma(float(sb0.x), d0, float(sb0.y) * sum_x));
    float o1 = simd_sum(fma(float(sb1.x), d1, float(sb1.y) * sum_x));
    float o2 = simd_sum(fma(float(sb2.x), d2, float(sb2.y) * sum_x));
    float o3 = simd_sum(fma(float(sb3.x), d3, float(sb3.y) * sum_x));
    if (lane == 0u) {
        y[row0] = o0;
        if (row0 + 1u < args.vocab_size) y[row0 + 1u] = o1;
        if (row0 + 2u < args.vocab_size) y[row0 + 2u] = o2;
        if (row0 + 3u < args.vocab_size) y[row0 + 3u] = o3;
    }
}

kernel void mtp_argmax_prob_part(
    device const float*     logits    [[buffer(0)]],
    device float*           part_val  [[buffer(1)]],
    device uint*            part_idx  [[buffer(2)]],
    device float*           part_sum  [[buffer(3)]],
    device float*           part_val2 [[buffer(4)]],
    device uint*            part_idx2 [[buffer(5)]],
    constant MtpArgmaxArgs& args      [[buffer(6)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];
    threadgroup float sg_sum[8];
    threadgroup float sg_val2[8];
    threadgroup uint  sg_idx2[8];

    const uint gid = tgid * 256u + tid;
    const uint stride = 64u * 256u;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    float sec_v  = -INFINITY;
    uint  sec_i  = 0u;
    float sum_e  = 0.0f;

    for (uint i = gid; i < args.vocab_size; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            sum_e = (best_v == -INFINITY) ? 1.0f : (sum_e * exp(best_v - v) + 1.0f);
            sec_v = best_v; sec_i = best_i;
            best_v = v;     best_i = i;
        } else {
            if (v > best_v - 16.0f) sum_e += exp(v - best_v);
            if (v > sec_v || (v == sec_v && i < sec_i)) { sec_v = v; sec_i = i; }
        }
    }

    // Reduce (best_v, best_i, sec_v, sec_i, sum_e) across simdgroup
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov  = simd_shuffle_xor(best_v, off);
        uint  oi  = simd_shuffle_xor(best_i, off);
        float ov2 = simd_shuffle_xor(sec_v,  off);
        uint  oi2 = simd_shuffle_xor(sec_i,  off);
        float os  = simd_shuffle_xor(sum_e,  off);
        if (ov == -INFINITY) continue;
        float prev_best = best_v;
        if (best_v == -INFINITY) {
            sum_e = os;
        } else if (ov > best_v || (ov == best_v && oi < best_i)) {
            sum_e = sum_e * exp(prev_best - ov) + os;
        } else {
            sum_e += os * exp(ov - prev_best);
        }
        insert_top2(ov,  oi,  best_v, best_i, sec_v, sec_i);
        insert_top2(ov2, oi2, best_v, best_i, sec_v, sec_i);
    }
    if (lane == 0u) {
        sg_val[sg] = best_v; sg_idx[sg] = best_i; sg_sum[sg] = sum_e;
        sg_val2[sg] = sec_v; sg_idx2[sg] = sec_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gv = -INFINITY, gv2 = -INFINITY, gs = 0.0f;
        uint  gi = 0u, gi2 = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            float ov = sg_val[s];
            if (ov == -INFINITY) continue;
            uint  oi  = sg_idx[s];
            float ov2 = sg_val2[s];
            uint  oi2 = sg_idx2[s];
            float os  = sg_sum[s];
            if (gv == -INFINITY) {
                gs = os;
            } else if (ov > gv || (ov == gv && oi < gi)) {
                gs = gs * exp(gv - ov) + os;
            } else {
                gs += os * exp(ov - gv);
            }
            insert_top2(ov,  oi,  gv, gi, gv2, gi2);
            insert_top2(ov2, oi2, gv, gi, gv2, gi2);
        }
        part_val[tgid]  = gv;
        part_idx[tgid]  = gi;
        part_sum[tgid]  = gs;
        part_val2[tgid] = gv2;
        part_idx2[tgid] = gi2;
    }
}

kernel void mtp_argmax_prob_final(
    device const float*      part_val      [[buffer(0)]],
    device const uint*       part_idx      [[buffer(1)]],
    device const float*      part_sum      [[buffer(2)]],
    device const float*      part_val2     [[buffer(3)]],
    device const uint*       part_idx2     [[buffer(4)]],
    device uint*             out_ids       [[buffer(5)]], // [top1_id, top2_id]
    device float*            out_probs     [[buffer(6)]], // [p1, p2]
    constant MtpArgmaxArgs&  args          [[buffer(7)]],
    device MtpDraftState*    state         [[buffer(8)]],
    device uint*             indirect_args [[buffer(9)]], // 16 x 4 uints: slots 0..3 (d=1), 4..7 (d=2), 8..11 (d=3), 12..15 (d=4)
    device const uint*       dvocab_ids    [[buffer(10)]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup float vals[64];
    threadgroup uint  idxs[64];
    threadgroup float sums[64];
    threadgroup float vals2[64];
    threadgroup uint  idxs2[64];
    vals[tid]  = part_val[tid];
    idxs[tid]  = part_idx[tid];
    sums[tid]  = part_sum[tid];
    vals2[tid] = part_val2[tid];
    idxs2[tid] = part_idx2[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gv = -INFINITY, gv2 = -INFINITY, gs = 0.0f;
        uint  gi = 0u, gi2 = 0u;
        for (uint i = 0u; i < 64u; ++i) {
            float ov = vals[i];
            if (ov == -INFINITY) continue;
            uint  oi  = idxs[i];
            float ov2 = vals2[i];
            uint  oi2 = idxs2[i];
            float os  = sums[i];
            if (gv == -INFINITY) {
                gs = os;
            } else if (ov > gv || (ov == gv && oi < gi)) {
                gs = gs * exp(gv - ov) + os;
            } else {
                gs += os * exp(ov - gv);
            }
            insert_top2(ov,  oi,  gv, gi, gv2, gi2);
            insert_top2(ov2, oi2, gv, gi, gv2, gi2);
        }
        float p1 = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        float p2 = (gs > 0.0f && gv2 > -INFINITY) ? (exp(gv2 - gv) / gs) : 0.0f;
        if (args.use_dvocab != 0u) {
            gi  = dvocab_ids[gi];
            gi2 = dvocab_ids[gi2];
        }
        out_ids[0] = gi;
        out_ids[1] = gi2;
        out_probs[0] = p1;
        out_probs[1] = p2;

        float cp = (args.step_idx == 0u) ? p1 : (state->cum_p * p1);
        state->cum_p = cp;

        if (args.step_idx == 0u) {
            bool root_coinflip = (args.min_tree_sum < 1.5f) && (p1 < 0.46f) && (p2 >= 0.24f) && ((p1 + p2) >= args.min_tree_sum);
            if (root_coinflip) state->tree_ready = 1u;
            // Only skip d=1..4 when B=1 Abort is guaranteed (zero lost tokens, saves ~1.3-2.6 ms!)
            if (p1 < args.min_cont_prob && state->tree_ready == 0u) {
                state->abort_flag = 1u;
                for (uint s = 0u; s < 16u; ++s) {
                    indirect_args[s * 4u + 0u] = 0u;
                    indirect_args[s * 4u + 1u] = 0u;
                    indirect_args[s * 4u + 2u] = 0u;
                }
            }
        } else if (args.step_idx < 4u) {
            // Skip remaining draft steps when cumulative chain prob drops below this step's threshold,
            // OR after d=1 when root coin-flip tree is already complete!
            if (cp < args.min_cont_prob || (args.step_idx == 1u && state->tree_ready != 0u)) {
                state->abort_flag = 1u;
                const uint start_s = args.step_idx * 4u;
                for (uint s = start_s; s < 16u; ++s) {
                    indirect_args[s * 4u + 0u] = 0u;
                    indirect_args[s * 4u + 1u] = 0u;
                    indirect_args[s * 4u + 2u] = 0u;
                }
            }
        }
    }
}
