#include <metal_stdlib>
using namespace metal;

// ============================================================================
// sinter Official Qwen4-35B-A3B-MTP-4bit Neural Draft Head (1 Layer!)
//   - Single persistent dispatch (~0.35 ms/step):
//     embed(tok) -> pre_fc_norm_embedding [2048] -> fc_embedding [2048, 2048]
//     h_hc_in[4,2048] -> pre_fc_norm_hidden [8192!] -> fc_hidden [2048, 2048]
//     hidden_hc[s] = e_proj + fc_hidden(h_norm[s])
//     -> attn_hc -> Full GQA + QSA Indexer -> o_proj + hc_inject
//     -> mlp_hc  -> FP16 257-row Router + Top-8+Shared MoE + hc_inject (saves hidden_hc!)
//     -> final_hc (mtp.hyper_connection_mixer) -> final_half + final_gsum!
//   - Shared target lm_head with Trimmed Draft Vocab (65,536) + GPU Indirect Early Stop!
// ============================================================================

#ifndef Q4_NE_BITS
#define Q4_NE_BITS 4u
#endif
#define Q4_NE_GB ((Q4_NE_BITS == 8u) ? 68ul : 36ul)

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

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
    atomic_uint arrived;
    uint _pad0[31];
    atomic_uint epoch;
    uint _pad1[31];
};

inline void grid_barrier(
    device coherent(device) GridBarrier* bar,
    uint tid,
    uint num_tgs,
    thread uint& expected_epoch
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint prev = atomic_fetch_add_explicit(&bar->arrived, 1u, memory_order_relaxed);
        if (prev + 1u == num_tgs) {
            atomic_store_explicit(&bar->arrived, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&bar->epoch, expected_epoch, memory_order_relaxed);
        } else {
            while (atomic_load_explicit(&bar->epoch, memory_order_relaxed) < expected_epoch) {
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    expected_epoch += 1u;
}

struct Qwen4MtpDesc {
    device const uchar*  embed_p;          // shared target embed_tokens packed Q4 [V, 2048]
    device const float*  pre_fc_norm_emb;  // [2048] f32 (1+w already folded)
    device const float*  pre_fc_norm_hid;  // [8192] f32 (1+w already folded)
    device const uchar*  fc_emb_p;         // [2048, 2048] packed Q4
    device const uchar*  fc_hid_p;         // [2048, 2048] packed Q4

    device const float*  attn_hc_norm;     // [8192]
    device const uchar*  attn_hc_down;     // [260, 8192] packed Q4
    device const uchar*  attn_hc_up;       // [8192, 256] packed Q4

    device const float*  mlp_hc_norm;      // [8192]
    device const uchar*  mlp_hc_down;      // [260, 8192] packed Q4
    device const uchar*  mlp_hc_up;        // [8192, 256] packed Q4

    device const float*  final_hc_norm;    // [8192]
    device const uchar*  final_hc_down;    // [256, 8192] packed Q4
    device const uchar*  final_hc_up;      // [8192, 256] packed Q4

    device const uchar*  q_p;              // [8192, 2048] packed Q4
    device const uchar*  k_p;              // [512, 2048] packed Q4
    device const uchar*  v_p;              // [512, 2048] packed Q4
    device const uchar*  idx_qk_p;         // [640, 2048] packed Q4
    device const uchar*  o_p;              // [2048, 4096] packed Q4
    device const float*  q_norm;           // [256]
    device const float*  k_norm;           // [256]
    device const float*  idx_q_norm;       // [128]
    device const float*  idx_k_norm;       // [128]

    device const half*   router_fp16;      // [257, 2048] fp16 (0..255 gate + 256 shared_expert_gate)
    device const uchar*  sw_gate_up_p;     // [256, 512, 2304]
    device const uchar*  sw_down_p;        // [256, 2048, 288]
    device const uchar*  sh_gate_up_p;     // [512, 2304]
    device const uchar*  sh_down_p;        // [2048, 288]

    device coherent(device) half*  k_cache;    // [2, max_seq, 256]
    device coherent(device) half*  v_cache;    // [2, max_seq, 256]
    device coherent(device) half*  idx_raw_k;  // [max_seq, 128]
    device coherent(device) half*  idx_blk_k;  // [max_seq/4, 128]

    // Scratch buffers
    device coherent(device) half*  e_norm_half; // [2048]
    device coherent(device) float* e_norm_gsum; // [32]
    device coherent(device) half*  h_norm_half; // [8192]
    device coherent(device) float* h_norm_gsum; // [128]
    device coherent(device) float* e_proj;      // [2048]

    device coherent(device) float* hidden_hc;   // [8192] (also output for next draft step!)
    device coherent(device) float* hc_normed;   // [8192]
    device coherent(device) float* hc_down_out; // [4 * 260]
    device coherent(device) float* hc_inject;   // [4]
    device coherent(device) float* x_in;        // [2048]

    device coherent(device) float* qkv;         // [8192]
    device coherent(device) float* k_tmp;       // [512]
    device coherent(device) float* v_tmp;       // [512]
    device coherent(device) float* idx_qk;      // [640]
    device coherent(device) float* idx_q_rope;  // [512]
    device coherent(device) uint*  qsa_blocks;  // [512]
    device coherent(device) float* qsa_scores;  // [max_blocks]
    device coherent(device) float* q_rope;      // [4096]
    device coherent(device) half*  attn_half;   // [4096]
    device coherent(device) float* attn_gsum;   // [64]

    device coherent(device) float* router_logits; // [256]
    device coherent(device) float* shared_logit;  // [1]
    device coherent(device) half*  inter;         // [4608]
    device coherent(device) half*  final_half;    // [2048]
    device coherent(device) float* final_gsum;    // [32]
};

struct Qwen4MtpStepArgs {
    uint  pos;
    uint  max_seq;
    uint  write_final_norm; // 0 = KV-sync only (early exit after Stage B1!), 1 = full draft step
    float eps;
};

// ============================================================================
// 1. Single-Dispatch Persistent Qwen4 MTP Step (~0.35 ms!)
//    Requires num_tgs to be a multiple of 4 (e.g. 112 TGs on M3 Ultra).
// ============================================================================
kernel void q4_mtp_step_persistent(
    device const Qwen4MtpDesc&           M          [[buffer(0)]],
    device const uint*                   tok_in_ptr [[buffer(1)]],
    device const float*                  h_in_ptr   [[buffer(2)]],
    device coherent(device) GridBarrier* bar        [[buffer(3)]],
    constant Qwen4MtpStepArgs&           args       [[buffer(4)]],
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
    const uint my_stream = tgid & 3u;
    const uint stream_tg = tgid >> 2;
    const uint stream_tgs = num_tgs >> 2;
    uint expected_epoch = 1u;

    // ------------------------------------------------------------------------
    // STAGE 0a: tgid==0 computes RMSNorm_2048(embed(tok))
    //           tgid==1 computes RMSNorm_8192(h_in[0..8192]) across ALL 4 streams!
    // ------------------------------------------------------------------------
    if (tgid == 0u) {
        const ulong tok = (ulong)tok_in_ptr[0];
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const uchar* ep = M.embed_p + tok * (32ul * Q4_NE_GB);
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x), bv = float(sb.y);
#if Q4_NE_BITS == 8u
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
        device const float4* wp = (device const float4*)(M.pre_fc_norm_emb + off);
        half4 h0 = half4(v0 * inv_r * wp[0]);
        half4 h1 = half4(v1 * inv_r * wp[1]);
        device coherent(device) half4* dst = (device coherent(device) half4*)(M.e_norm_half + off);
        dst[0] = h0; dst[1] = h1;

        float4 s4 = float4(h0) + float4(h1);
        float gp = (s4.x + s4.y) + (s4.z + s4.w);
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u) M.e_norm_gsum[g] = gp;
    } else if (tgid == 1u) {
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        float4 va[4], vb[4];
        float sq = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            device const float4* hp = (device const float4*)(h_in_ptr + s * 2048u + off);
            va[s] = hp[0];
            vb[s] = hp[1];
            sq += dot(va[s], va[s]) + dot(vb[s], vb[s]);
        }
        float s_sq = simd_sum(sq);
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            // CRITICAL: Qwen4 MTP pre_fc_norm_hidden is a SINGLE 8192-dim RMSNorm across all 4 streams!
            if (lane == 0u) s_aux[0] = rsqrt(tot / 8192.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_r = s_aux[0];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint base = s * 2048u + off;
            device const float4* wp = (device const float4*)(M.pre_fc_norm_hid + base);
            half4 h0 = half4(va[s] * inv_r * wp[0]);
            half4 h1 = half4(vb[s] * inv_r * wp[1]);
            device coherent(device) half4* dst = (device coherent(device) half4*)(M.h_norm_half + base);
            dst[0] = h0; dst[1] = h1;

            float4 s4 = float4(h0) + float4(h1);
            float gp = (s4.x + s4.y) + (s4.z + s4.w);
            gp += simd_shuffle_xor(gp, 1);
            gp += simd_shuffle_xor(gp, 2);
            gp += simd_shuffle_xor(gp, 4);
            if (sub == 0u) M.h_norm_gsum[s * 32u + g] = gp;
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE 0b: fc_embedding(e_norm) -> M.e_proj[2048]
    // ------------------------------------------------------------------------
    {
        threadgroup half4* dst = (threadgroup half4*)s_buf;
        device const coherent(device) half4* src = (device const coherent(device) half4*)M.e_norm_half;
        dst[tid] = src[tid];
        dst[tid + 256u] = src[tid + 256u];
        if (tid < 32u) s_gsum[tid] = M.e_norm_gsum[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint g = lane;
        const float sum_x = s_gsum[g];
        const uint w_off = 128u + g * 32u;
        threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);

        for (uint pair = global_sg; pair < 1024u; pair += total_sgs) {
            const uint row0 = pair * 2u;
            device const uchar* p0 = M.fc_emb_p + (ulong)row0 * 1152ul;
            device const uchar* p1 = p0 + 1152ul;
            uint4 w0a = *(device const uint4*)(p0 + w_off);
            uint4 w1a = *(device const uint4*)(p1 + w_off);
            uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
            uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
            half4 xa = xp[0], xb = xp[1];
            float d0 = acc_word_h4(w0a.x, xa, xb), d1 = acc_word_h4(w1a.x, xa, xb);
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
            if (lane == 0u) {
                M.e_proj[row0]      = o0;
                M.e_proj[row0 + 1u] = o1;
            }
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // STAGE 0c: Stream-parallel fc_hidden(h_norm[s]) + e_proj -> M.hidden_hc[s, 0..2048]
    // ------------------------------------------------------------------------
    {
        threadgroup half4* dst = (threadgroup half4*)s_buf;
        device const coherent(device) half4* src = (device const coherent(device) half4*)(M.h_norm_half + my_stream * 2048u);
        dst[tid] = src[tid];
        dst[tid + 256u] = src[tid + 256u];
        if (tid < 32u) s_gsum[tid] = M.h_norm_gsum[my_stream * 32u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint g = lane;
        const float sum_x = s_gsum[g];
        const uint w_off = 128u + g * 32u;
        threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);
        const uint my_sg = stream_tg * 8u + sg;
        const uint my_total_sgs = stream_tgs * 8u;

        for (uint pair = my_sg; pair < 1024u; pair += my_total_sgs) {
            const uint row0 = pair * 2u;
            device const uchar* p0 = M.fc_hid_p + (ulong)row0 * 1152ul;
            device const uchar* p1 = p0 + 1152ul;
            uint4 w0a = *(device const uint4*)(p0 + w_off);
            uint4 w1a = *(device const uint4*)(p1 + w_off);
            uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
            uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
            half4 xa = xp[0], xb = xp[1];
            float d0 = acc_word_h4(w0a.x, xa, xb), d1 = acc_word_h4(w1a.x, xa, xb);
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
            if (lane == 0u) {
                M.hidden_hc[my_stream * 2048u + row0]      = M.e_proj[row0]      + o0;
                M.hidden_hc[my_stream * 2048u + row0 + 1u] = M.e_proj[row0 + 1u] + o1;
            }
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // ------------------------------------------------------------------------
    // Unified 3-step loop:
    //   step == 0: attn_hc + Full GQA + QSA Indexer + o_proj + hc_inject (early exit on KV-sync!)
    //   step == 1: mlp_hc  + FP16 Router + Top-8+Shared MoE + hc_inject
    //   step == 2: final_hc (mtp.hyper_connection_mixer) -> break!
    // ------------------------------------------------------------------------
    for (uint step = 0u; step <= 2u; ++step) {
        const bool is_final = (step == 2u);
        const bool is_mlp   = (step == 1u);

        // SINGLE INLINE HYPER-CONNECTION BODY (ZERO ABI SPILLS)
        {
            device const float* hc_norm   = is_final ? M.final_hc_norm : (is_mlp ? M.mlp_hc_norm : M.attn_hc_norm);
            device const uchar* hc_down_p = is_final ? M.final_hc_down : (is_mlp ? M.mlp_hc_down : M.attn_hc_down);
            device const uchar* hc_up_p   = is_final ? M.final_hc_up   : (is_mlp ? M.mlp_hc_up   : M.attn_hc_up);
            const uint out_rows = is_final ? 256u : 260u;

            {
                const uint g = tid >> 3;
                const uint sub = tid & 7u;
                const uint off = g * 64u + sub * 8u;
                const uint base = my_stream * 2048u + off;

                device const coherent(device) float4* xp = (device const coherent(device) float4*)(M.hidden_hc + base);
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
                device const float4* wp = (device const float4*)(hc_norm + base);
                float4 n0 = v0 * inv_rms * wp[0];
                float4 n1 = v1 * inv_rms * wp[1];

                if (stream_tg == 0u) {
                    ((device coherent(device) float4*)(M.hc_normed + base))[0] = n0;
                    ((device coherent(device) float4*)(M.hc_normed + base))[1] = n1;
                }
                ((threadgroup float4*)(s_buf + off))[0] = n0 * INV_NIB_POW;
                ((threadgroup float4*)(s_buf + off))[1] = n1 * INV_NIB_POW;

                float4 s4 = n0 + n1;
                float gp = (s4.x + s4.y) + (s4.z + s4.w);
                gp += simd_shuffle_xor(gp, 1);
                gp += simd_shuffle_xor(gp, 2);
                gp += simd_shuffle_xor(gp, 4);
                if (sub == 0u) s_gsum[g] = gp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const uint my_hw = (stream_tg * 8u + sg) * 2u + half_warp;
                const uint my_total_hws = (stream_tgs * 8u) * 2u;

                for (uint row = my_hw; row < out_rows; row += my_total_hws) {
                    device const uchar* p = hc_down_p + (ulong)row * 4608ul;
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint pass = 0u; pass < 2u; ++pass) {
                        const uint g_local = pass * 16u + hlane;
                        const uint g_global = my_stream * 32u + g_local;
                        const uint w_off = 512u + g_global * 32u;
                        threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g_local * 64u);
                        uint4 wa = *(device const uint4*)(p + w_off);
                        uint4 wb = *(device const uint4*)(p + w_off + 16u);
                        float d = acc_word_prescaled(wa.x, xp[0], xp[1])
                                + acc_word_prescaled(wa.y, xp[2], xp[3])
                                + acc_word_prescaled(wa.z, xp[4], xp[5])
                                + acc_word_prescaled(wa.w, xp[6], xp[7])
                                + acc_word_prescaled(wb.x, xp[8], xp[9])
                                + acc_word_prescaled(wb.y, xp[10], xp[11])
                                + acc_word_prescaled(wb.z, xp[12], xp[13])
                                + acc_word_prescaled(wb.w, xp[14], xp[15]);
                        bfloat2 sb = ((device const bfloat2*)p)[g_global];
                        acc += fma(float(sb.x), d, float(sb.y) * s_gsum[g_local]);
                    }
                    acc += simd_shuffle_xor(acc, 8);
                    acc += simd_shuffle_xor(acc, 4);
                    acc += simd_shuffle_xor(acc, 2);
                    acc += simd_shuffle_xor(acc, 1);
                    if (hlane == 0u) M.hc_down_out[my_stream * 260u + row] = acc;
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            {
                float d_tot = M.hc_down_out[tid]
                            + M.hc_down_out[260u + tid]
                            + M.hc_down_out[520u + tid]
                            + M.hc_down_out[780u + tid];
                float wv = silu_f(d_tot * 0.25f);
                float scale_pow = (tid & 3u) == 0u ? 1.0f : ((tid & 3u) == 1u ? (1.0f / 16.0f) : ((tid & 3u) == 2u ? (1.0f / 256.0f) : (1.0f / 4096.0f)));
                s_buf[tid] = wv * scale_pow;
                float s32 = simd_sum(wv);
                if (lane == 0u) s_aux[sg] = s32;
                if (out_rows == 260u && tgid == 0u && tid < 4u) {
                    float inj_raw = M.hc_down_out[256u + tid]
                                  + M.hc_down_out[260u + 256u + tid]
                                  + M.hc_down_out[520u + 256u + tid]
                                  + M.hc_down_out[780u + 256u + tid];
                    M.hc_inject[tid] = 2.0f * sigmoid_f(inj_raw * 0.25f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 4u) s_gsum[tid] = s_aux[tid * 2u] + s_aux[tid * 2u + 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint sub = lane >> 2;
                const uint g = lane & 3u;
                const float sum_w = s_gsum[g];
                threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64u);
                const uint w_off = 16u + g * 32u;

                for (uint j_base = global_sg * 8u; j_base < 2048u; j_base += total_sgs * 8u) {
                    const uint j = j_base + sub;
                    float mixed_acc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const uint row = s * 2048u + j;
                        device const uchar* p = hc_up_p + (ulong)row * 144ul;
                        uint4 wa = *(device const uint4*)(p + w_off);
                        uint4 wb = *(device const uint4*)(p + w_off + 16u);
                        float d = acc_word_prescaled(wa.x, xp[0], xp[1])
                                + acc_word_prescaled(wa.y, xp[2], xp[3])
                                + acc_word_prescaled(wa.z, xp[4], xp[5])
                                + acc_word_prescaled(wa.w, xp[6], xp[7])
                                + acc_word_prescaled(wb.x, xp[8], xp[9])
                                + acc_word_prescaled(wb.y, xp[10], xp[11])
                                + acc_word_prescaled(wb.z, xp[12], xp[13])
                                + acc_word_prescaled(wb.w, xp[14], xp[15]);
                        bfloat2 sb = ((device const bfloat2*)p)[g];
                        float v = fma(float(sb.x), d, float(sb.y) * sum_w);
                        v += simd_shuffle_xor(v, 2);
                        v += simd_shuffle_xor(v, 1);
                        if (g == 0u) mixed_acc += sigmoid_f(v) * M.hc_normed[row];
                    }
                    if (g == 0u) M.x_in[j] = mixed_acc * 0.25f;
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        if (is_final) break;

        if (!is_mlp) {
            // ----------------------------------------------------------------
            // STAGE A: FullAttn q(8192) + k(512) + v(512) + idx_qk(640)
            //          On KV-sync (write_final_norm == 0), skip q(0..8192)!
            // ----------------------------------------------------------------
            {
                const uint g = tid >> 3;
                const uint sub = tid & 7u;
                const uint off = g * 64u + sub * 8u;
                device const coherent(device) float4* xp = (device const coherent(device) float4*)(M.x_in + off);
                float4 n0 = xp[0], n1 = xp[1];
                ((threadgroup float4*)(s_buf + off))[0] = n0 * INV_NIB_POW;
                ((threadgroup float4*)(s_buf + off))[1] = n1 * INV_NIB_POW;
                float4 s4 = n0 + n1;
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
                threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64u);
                const uint start_pair = (args.write_final_norm == 0u) ? 4096u : 0u;

                for (uint pair = start_pair + global_sg; pair < 4928u; pair += total_sgs) {
                    const uint flat = pair * 2u;
                    device const uchar* p_base;
                    device coherent(device) float* y_ptr;
                    uint row0;
                    if (flat < 8192u)      { p_base = M.q_p;      y_ptr = M.qkv;    row0 = flat; }
                    else if (flat < 8704u) { p_base = M.k_p;      y_ptr = M.k_tmp;  row0 = flat - 8192u; }
                    else if (flat < 9216u) { p_base = M.v_p;      y_ptr = M.v_tmp;  row0 = flat - 8704u; }
                    else                   { p_base = M.idx_qk_p; y_ptr = M.idx_qk; row0 = flat - 9216u; }

                    device const uchar* p0 = p_base + (ulong)row0 * 1152ul;
                    device const uchar* p1 = p0 + 1152ul;
                    uint4 w0a = *(device const uint4*)(p0 + w_off);
                    uint4 w1a = *(device const uint4*)(p1 + w_off);
                    uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                    uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                    float d0 = acc_word_prescaled(w0a.x, xp[0], xp[1]) + acc_word_prescaled(w0a.y, xp[2], xp[3])
                             + acc_word_prescaled(w0a.z, xp[4], xp[5]) + acc_word_prescaled(w0a.w, xp[6], xp[7])
                             + acc_word_prescaled(w0b.x, xp[8], xp[9]) + acc_word_prescaled(w0b.y, xp[10], xp[11])
                             + acc_word_prescaled(w0b.z, xp[12], xp[13]) + acc_word_prescaled(w0b.w, xp[14], xp[15]);
                    float d1 = acc_word_prescaled(w1a.x, xp[0], xp[1]) + acc_word_prescaled(w1a.y, xp[2], xp[3])
                             + acc_word_prescaled(w1a.z, xp[4], xp[5]) + acc_word_prescaled(w1a.w, xp[6], xp[7])
                             + acc_word_prescaled(w1b.x, xp[8], xp[9]) + acc_word_prescaled(w1b.y, xp[10], xp[11])
                             + acc_word_prescaled(w1b.z, xp[12], xp[13]) + acc_word_prescaled(w1b.w, xp[14], xp[15]);
                    bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                    bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                    float o0 = simd_sum(fma(float(sb0.x), d0, float(sb0.y) * sum_x));
                    float o1 = simd_sum(fma(float(sb1.x), d1, float(sb1.y) * sum_x));
                    if (lane == 0u) { y_ptr[row0] = o0; y_ptr[row0 + 1u] = o1; }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // ----------------------------------------------------------------
            // STAGE B1: Q/K RMSNorm + Partial RoPE(64) + KV Write + QSA Indexer
            // ----------------------------------------------------------------
            const uint seq_len = args.pos + 1u;
            for (uint work = tgid; work < 20u; work += num_tgs) {
            if (work < 18u) {
                const bool is_q = (work < 16u);
                if (!is_q || args.write_final_norm != 0u) {
                    const uint h = is_q ? work : (work - 16u);
                    float v = is_q ? M.qkv[h * 512u + tid] : M.k_tmp[h * 256u + tid];
                    float s_sq = simd_sum(v * v);
                    if (lane == 0u) s_aux[sg] = s_sq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_aux[0] = rsqrt(tot / 256.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float nw = is_q ? M.q_norm[tid] : M.k_norm[tid];
                    s_buf[tid] = v * s_aux[0] * nw;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float out_v = s_buf[tid];
                    if (tid < Q4_ROPE_HALF) {
                        float ang = float(args.pos) * Q4_ROPE_INV_FREQ[tid];
                        out_v = s_buf[tid] * cos(ang) - s_buf[tid + Q4_ROPE_HALF] * sin(ang);
                    } else if (tid < Q4_ROTARY_DIM) {
                        uint idx = tid - Q4_ROPE_HALF;
                        float ang = float(args.pos) * Q4_ROPE_INV_FREQ[idx];
                        out_v = s_buf[tid] * cos(ang) + s_buf[idx] * sin(ang);
                    }
                    if (is_q) {
                        M.q_rope[h * 256u + tid] = out_v;
                    } else {
                        const ulong coff = ((ulong)h * (ulong)args.max_seq + (ulong)args.pos) * 256ul + (ulong)tid;
                        M.k_cache[coff] = half(out_v);
                        M.v_cache[coff] = half(M.v_tmp[h * 256u + tid]);
                    }
                }
            } else if (work == 18u) {
                if (tid < 128u) {
                    float rk = M.idx_qk[512u + tid];
                    M.idx_raw_k[(ulong)args.pos * 128ul + (ulong)tid] = half(rk);
                    if (((args.pos + 1u) % Q4_IDX_COMPRESS) == 0u) {
                        uint blk = args.pos / Q4_IDX_COMPRESS;
                        ulong b0 = (ulong)(blk * Q4_IDX_COMPRESS) * 128ul + (ulong)tid;
                        float pooled = (float(M.idx_raw_k[b0])
                                      + float(M.idx_raw_k[b0 + 128ul])
                                      + float(M.idx_raw_k[b0 + 256ul])
                                      + rk) * 0.25f;
                        s_buf[tid] = pooled;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (((args.pos + 1u) % Q4_IDX_COMPRESS) == 0u) {
                    float val = (tid < 128u) ? s_buf[tid] : 0.0f;
                    float s_sq = simd_sum(val * val);
                    if (lane == 0u) s_aux[sg] = s_sq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 128u) s_buf[tid] = s_buf[tid] * s_aux[0] * M.idx_k_norm[tid];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 128u) {
                        uint blk = args.pos / Q4_IDX_COMPRESS;
                        float blk_pos = float(blk * Q4_IDX_COMPRESS);
                        float ov = s_buf[tid];
                        if (tid < Q4_ROPE_HALF) {
                            float ang = blk_pos * Q4_ROPE_INV_FREQ[tid];
                            ov = s_buf[tid] * cos(ang) - s_buf[tid + Q4_ROPE_HALF] * sin(ang);
                        } else if (tid < Q4_ROTARY_DIM) {
                            uint idx = tid - Q4_ROPE_HALF;
                            float ang = blk_pos * Q4_ROPE_INV_FREQ[idx];
                            ov = s_buf[tid] * cos(ang) + s_buf[idx] * sin(ang);
                        }
                        M.idx_blk_k[(ulong)blk * 128ul + (ulong)tid] = half(ov);
                    }
                }
            } else if (work == 19u && args.write_final_norm != 0u && seq_len > Q4_IDX_TOPK * Q4_IDX_COMPRESS) {
                for (uint h = 0u; h < 4u; ++h) {
                    float qv = (tid < 128u) ? M.idx_qk[h * 128u + tid] : 0.0f;
                    float s_sq = simd_sum(qv * qv);
                    if (lane == 0u) s_aux[sg] = s_sq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 128u) s_buf[tid] = qv * s_aux[0] * M.idx_q_norm[tid];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 128u) {
                        float ov = s_buf[tid];
                        if (tid < Q4_ROPE_HALF) {
                            float ang = float(args.pos) * Q4_ROPE_INV_FREQ[tid];
                            ov = s_buf[tid] * cos(ang) - s_buf[tid + Q4_ROPE_HALF] * sin(ang);
                        } else if (tid < Q4_ROTARY_DIM) {
                            uint idx = tid - Q4_ROPE_HALF;
                            float ang = float(args.pos) * Q4_ROPE_INV_FREQ[idx];
                            ov = s_buf[tid] * cos(ang) + s_buf[idx] * sin(ang);
                        }
                        M.idx_q_rope[h * 128u + tid] = ov;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (args.write_final_norm == 0u) return;
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // QSA sparse indexer when seq_len > 2048
            const uint num_blocks = (seq_len + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
            const bool use_qsa = (seq_len > Q4_IDX_TOPK * Q4_IDX_COMPRESS);
            if (use_qsa) {
                // Block holding the current token (pos = seq_len - 1) is always forced, like the target model.
                const uint full_blocks = (seq_len - 1u) / Q4_IDX_COMPRESS;
                const float idx_scale = rsqrt(128.0f);
                for (uint b = global_sg; b < num_blocks; b += total_sgs) {
                    if (b < full_blocks) {
                        device const coherent(device) half4* kb = (device const coherent(device) half4*)(M.idx_blk_k + (ulong)b * 128ul);
                        float4 kv = float4(kb[lane]);
                        float score_sum = 0.0f;
                        #pragma unroll
                        for (uint h = 0u; h < 4u; ++h) {
                            float4 q4 = ((device const coherent(device) float4*)(M.idx_q_rope + h * 128u))[lane];
                            float s = simd_sum(dot(q4, kv)) * idx_scale;
                            score_sum += max(s, 0.0f);
                        }
                        if (lane == 0u) M.qsa_scores[b] = score_sum;
                    } else {
                        if (lane == 0u) M.qsa_scores[b] = 1e30f;
                    }
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);
                if (tgid == 0u) {
                    const uint k_sel = Q4_IDX_TOPK;
                    for (uint k = 0u; k < k_sel; ++k) {
                        float bv = -INFINITY;
                        uint bi = 0u;
                        for (uint b = tid; b < num_blocks; b += 256u) {
                            float v = M.qsa_scores[b];
                            if (v > bv || (v == bv && b < bi)) { bv = v; bi = b; }
                        }
                        for (uint off = 16u; off > 0u; off >>= 1) {
                            float ov = simd_shuffle_xor(bv, off);
                            uint oi = simd_shuffle_xor(bi, off);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { s_buf[sg] = bv; ((threadgroup uint*)(s_buf + 8))[sg] = bi; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float tv = (lane < 8u) ? s_buf[lane] : -INFINITY;
                            uint ti = (lane < 8u) ? ((threadgroup uint*)(s_buf + 8))[lane] : 0u;
                            for (uint off = 4u; off > 0u; off >>= 1) {
                                float ov = simd_shuffle_xor(tv, off);
                                uint oi = simd_shuffle_xor(ti, off);
                                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
                            }
                            if (lane == 0u) {
                                M.qsa_blocks[k] = ti;
                                M.qsa_scores[ti] = -INFINITY;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);
            }

            // STAGE B2: Dual-Die 16-TG GQA Decode + Sigmoid Gate -> attn_half + attn_gsum
            {
                const bool fa_active = (tgid < 8u) || (tgid >= half_grid && tgid < half_grid + 8u);
                if (fa_active) {
                    const uint hq = (tgid < 8u) ? tgid : (8u + (tgid - half_grid));
                    const uint hkv = hq >> 3;
                    const float scale = 0.0625f;

                    device const coherent(device) float4* qp = (device const coherent(device) float4*)(M.q_rope + hq * 256u + lane * 8u);
                    const float4 q0 = qp[0], q1 = qp[1];

                    float m_local = -INFINITY;
                    float l_local = 0.0f;
                    float4 a0 = float4(0.0f), a1 = float4(0.0f);
                    const ulong kv_base = (ulong)hkv * (ulong)args.max_seq * 256ul;

                    if (!use_qsa) {
                        for (uint t = sg; t < seq_len; t += 8u) {
                            const ulong toff = kv_base + (ulong)t * 256ul + (ulong)(lane * 8u);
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
                    } else {
                        for (uint bi = sg; bi < Q4_IDX_TOPK; bi += 8u) {
                            const uint blk = M.qsa_blocks[bi];
                            const uint t0 = blk * Q4_IDX_COMPRESS;
                            const uint t1 = min(t0 + Q4_IDX_COMPRESS, seq_len);
                            for (uint t = t0; t < t1; ++t) {
                                const ulong toff = kv_base + (ulong)t * 256ul + (ulong)(lane * 8u);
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
                        }
                    }

                    if (lane == 0u) { s_gsum[sg] = m_local; s_gsum[8u + sg] = l_local; }
                    ((threadgroup float4*)(s_buf + sg * 256u + lane * 8u))[0] = a0;
                    ((threadgroup float4*)(s_buf + sg * 256u + lane * 8u))[1] = a1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float m_global = -INFINITY;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) { if (s_gsum[8u + s] > 0.0f) m_global = max(m_global, s_gsum[s]); }
                    float l_global = 0.0f, val_sum = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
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

            // STAGE C: o_proj [2048, 4096] + 4-stream hc_inject add into M.hidden_hc!
            {
                threadgroup half4* dst = (threadgroup half4*)s_buf;
                device const coherent(device) half4* src = (device const coherent(device) half4*)M.attn_half;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) dst[tid + i * 256u] = src[tid + i * 256u];
                if (tid < 64u) s_gsum[tid] = M.attn_gsum[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const float inj0 = M.hc_inject[0], inj1 = M.hc_inject[1], inj2 = M.hc_inject[2], inj3 = M.hc_inject[3];
                for (uint row0 = global_sg * 2u; row0 < 2048u; row0 += total_sgs * 2u) {
                    device const uchar* p0 = M.o_p + (ulong)row0 * 2304ul;
                    device const uchar* p1 = p0 + 2304ul;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    #pragma unroll
                    for (uint iter = 0u; iter < 2u; ++iter) {
                        const uint g = iter * 32u + lane;
                        const uint w_off = 256u + g * 32u;
                        uint4 w0a = *(device const uint4*)(p0 + w_off);
                        uint4 w1a = *(device const uint4*)(p1 + w_off);
                        uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                        uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                        threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);
                        half4 xa = xp[0], xb = xp[1];
                        float d0 = acc_word_h4(w0a.x, xa, xb), d1 = acc_word_h4(w1a.x, xa, xb);
                        xa = xp[2]; xb = xp[3]; d0 += acc_word_h4(w0a.y, xa, xb); d1 += acc_word_h4(w1a.y, xa, xb);
                        xa = xp[4]; xb = xp[5]; d0 += acc_word_h4(w0a.z, xa, xb); d1 += acc_word_h4(w1a.z, xa, xb);
                        xa = xp[6]; xb = xp[7]; d0 += acc_word_h4(w0a.w, xa, xb); d1 += acc_word_h4(w1a.w, xa, xb);
                        xa = xp[8]; xb = xp[9]; d0 += acc_word_h4(w0b.x, xa, xb); d1 += acc_word_h4(w1b.x, xa, xb);
                        xa = xp[10]; xb = xp[11]; d0 += acc_word_h4(w0b.y, xa, xb); d1 += acc_word_h4(w1b.y, xa, xb);
                        xa = xp[12]; xb = xp[13]; d0 += acc_word_h4(w0b.z, xa, xb); d1 += acc_word_h4(w1b.z, xa, xb);
                        xa = xp[14]; xb = xp[15]; d0 += acc_word_h4(w0b.w, xa, xb); d1 += acc_word_h4(w1b.w, xa, xb);
                        const float sum_x = s_gsum[g];
                        bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                        bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                        acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
                        acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
                    }
                    float o0 = simd_sum(acc0);
                    float o1 = simd_sum(acc1);
                    if (lane == 0u) {
                        M.hidden_hc[0u * 2048u + row0]      += o0 * inj0;
                        M.hidden_hc[1u * 2048u + row0]      += o0 * inj1;
                        M.hidden_hc[2u * 2048u + row0]      += o0 * inj2;
                        M.hidden_hc[3u * 2048u + row0]      += o0 * inj3;
                        M.hidden_hc[0u * 2048u + row0 + 1u] += o1 * inj0;
                        M.hidden_hc[1u * 2048u + row0 + 1u] += o1 * inj1;
                        M.hidden_hc[2u * 2048u + row0 + 1u] += o1 * inj2;
                        M.hidden_hc[3u * 2048u + row0 + 1u] += o1 * inj3;
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        } else {
            // ----------------------------------------------------------------
            // STAGE D+E: Coalesced FP16 257-Row Router + Local Exact Top-8
            // ----------------------------------------------------------------
            {
                const uint g = tid >> 3;
                const uint sub = tid & 7u;
                const uint off = g * 64u + sub * 8u;
                device const coherent(device) float4* xp = (device const coherent(device) float4*)(M.x_in + off);
                float4 n0 = xp[0], n1 = xp[1];
                ((threadgroup float4*)(s_buf + off))[0] = n0;
                ((threadgroup float4*)(s_buf + off))[1] = n1;
                float4 s4 = n0 + n1;
                float gp = (s4.x + s4.y) + (s4.z + s4.w);
                gp += simd_shuffle_xor(gp, 1);
                gp += simd_shuffle_xor(gp, 2);
                gp += simd_shuffle_xor(gp, 4);
                if (sub == 0u) s_gsum[g] = gp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                threadgroup const float4* xp = (threadgroup const float4*)s_buf;
                for (uint row = sg * num_tgs + tgid; row < 257u; row += total_sgs) {
                    device const half4* rp = (device const half4*)(M.router_fp16 + (ulong)row * 2048ul);
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint j = lane; j < 512u; j += 32u) {
                        acc += dot(float4(rp[j]), xp[j]);
                    }
                    float res = simd_sum(acc);
                    if (lane == 0u) {
                        if (row == 256u) M.shared_logit[0] = res;
                        else             M.router_logits[row] = res;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                threadgroup float4* sp = (threadgroup float4*)s_buf;
                sp[tid]        *= INV_NIB_POW;
                sp[tid + 256u] *= INV_NIB_POW;
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            {
                threadgroup float* cand_v = s_buf + 2048;
                threadgroup uint*  cand_i = (threadgroup uint*)(s_buf + 2112);

                float val = M.router_logits[tid];
                uint my_id = tid;
                for (uint k = 0u; k < 8u; ++k) {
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
                    float v0 = cand_v[lane], v1 = cand_v[lane + 32u];
                    uint  i0 = cand_i[lane], i1 = cand_i[lane + 32u];
                    for (uint k = 0u; k < 8u; ++k) {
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
                        if (i1 == idx) v1 = -INFINITY;
                    }
                    if (lane == 0u) {
                        float m = s_top_w[0], wsum = 0.0f;
                        for (uint k = 0u; k < 8u; ++k) { float e = exp(s_top_w[k] - m); s_top_w[k] = e; wsum += e; }
                        float inv_w = 1.0f / wsum;
                        for (uint k = 0u; k < 8u; ++k) s_top_w[k] *= inv_w;
                        s_top_w[8] = sigmoid_f(M.shared_logit[0]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // STAGE F: 9-Slot Interleaved Q4 MoE Gate+Up + SwiGLU
            {
                const uint g = lane;
                const float sum_x = s_gsum[g];
                const uint w_off = 128u + g * 32u;
                threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64u);

                for (uint flat = global_sg; flat < 4608u; flat += total_sgs) {
                    const uint k_slot = flat >> 9;
                    const uint row = flat & 511u;
                    const bool is_shared = (k_slot == 8u);
                    const ulong erow = is_shared ? (ulong)row : ((ulong)s_top_ids[k_slot] * 512ul + (ulong)row);

                    device const uchar* pg = (is_shared ? M.sh_gate_up_p : M.sw_gate_up_p) + erow * 2304ul;
                    device const uchar* pu = pg + 1152ul;
                    uint4 gwa = *(device const uint4*)(pg + w_off);
                    uint4 uwa = *(device const uint4*)(pu + w_off);
                    uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                    uint4 uwb = *(device const uint4*)(pu + w_off + 16u);

                    float gd = acc_word_prescaled(gwa.x, xp[0], xp[1]) + acc_word_prescaled(gwa.y, xp[2], xp[3])
                             + acc_word_prescaled(gwa.z, xp[4], xp[5]) + acc_word_prescaled(gwa.w, xp[6], xp[7])
                             + acc_word_prescaled(gwb.x, xp[8], xp[9]) + acc_word_prescaled(gwb.y, xp[10], xp[11])
                             + acc_word_prescaled(gwb.z, xp[12], xp[13]) + acc_word_prescaled(gwb.w, xp[14], xp[15]);
                    float ud = acc_word_prescaled(uwa.x, xp[0], xp[1]) + acc_word_prescaled(uwa.y, xp[2], xp[3])
                             + acc_word_prescaled(uwa.z, xp[4], xp[5]) + acc_word_prescaled(uwa.w, xp[6], xp[7])
                             + acc_word_prescaled(uwb.x, xp[8], xp[9]) + acc_word_prescaled(uwb.y, xp[10], xp[11])
                             + acc_word_prescaled(uwb.z, xp[12], xp[13]) + acc_word_prescaled(uwb.w, xp[14], xp[15]);
                    bfloat2 gsb = ((device const bfloat2*)pg)[g];
                    bfloat2 usb = ((device const bfloat2*)pu)[g];
                    float g0 = simd_sum(fma(float(gsb.x), gd, float(gsb.y) * sum_x));
                    float u0 = simd_sum(fma(float(usb.x), ud, float(usb.y) * sum_x));
                    if (lane == 0u) M.inter[flat] = half(silu_f(g0) * u0);
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // STAGE G: MoE Down + 4-stream hc_inject add into M.hidden_hc (preserved for chaining!)
            {
                threadgroup half* inter_s = (threadgroup half*)s_buf;
                device const coherent(device) half4* src = (device const coherent(device) half4*)M.inter;
                threadgroup half4* dst = (threadgroup half4*)inter_s;
                for (uint i = tid; i < 1152u; i += 256u) dst[i] = src[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint g_dn = hlane >> 1;
                const uint half_g = hlane & 1u;
                const uint x_off = hlane * 32u;
                const uint w_off = 32u + g_dn * 32u + half_g * 16u;
                const float inj0 = M.hc_inject[0], inj1 = M.hc_inject[1], inj2 = M.hc_inject[2], inj3 = M.hc_inject[3];

                for (uint row = global_hw; row < 2048u; row += total_hws) {
                    float acc = 0.0f;
                    for (uint k = 0u; k < 9u; ++k) {
                        const bool is_shared = (k == 8u);
                        const float kw = s_top_w[k];
                        const ulong erow = is_shared ? (ulong)row : ((ulong)s_top_ids[k] * 2048ul + (ulong)row);

                        device const uchar* p = (is_shared ? M.sh_down_p : M.sw_down_p) + erow * 288ul;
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
                    if (hlane == 0u) {
                        M.hidden_hc[0u * 2048u + row] += acc * inj0;
                        M.hidden_hc[1u * 2048u + row] += acc * inj1;
                        M.hidden_hc[2u * 2048u + row] += acc * inj2;
                        M.hidden_hc[3u * 2048u + row] += acc * inj3;
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }
    }

    // STAGE 6: Convert M.x_in[2048] -> M.final_half[2048] + M.final_gsum[32] for mtp_lm_head_h4!
    if (tgid == 0u) {
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const coherent(device) float4* xp = (device const coherent(device) float4*)(M.x_in + off);
        half4 h0 = half4(xp[0]);
        half4 h1 = half4(xp[1]);
        ((device coherent(device) half4*)(M.final_half + off))[0] = h0;
        ((device coherent(device) half4*)(M.final_half + off))[1] = h1;
        float4 s4 = float4(h0) + float4(h1);
        float gp = (s4.x + s4.y) + (s4.z + s4.w);
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u) M.final_gsum[g] = gp;
    }
}

// ============================================================================
// 2. Batched MTP Input Fusion Helpers (for < 2 ms pp256 KV Prefill!)
// ============================================================================
struct Q4MtpBatchArgs {
    uint  B;
    float eps;
};

// Grid: (B, 1, 1), TG: (256, 1, 1)
// Computes e_norm[B, 2048] and h_norm[B * 4, 2048] (with 8192-dim RMSNorm across 4 streams!)
kernel void q4_mtp_prep_batch(
    device const uchar*     embed_p   [[buffer(0)]],
    device const uint*      token_ids [[buffer(1)]], // [B]
    device const float*     h_hc_in   [[buffer(2)]], // [B, 8192]
    device const float*     norm_e    [[buffer(3)]], // [2048]
    device const float*     norm_h    [[buffer(4)]], // [8192]
    device float*           e_norm    [[buffer(5)]], // [B, 2048]
    device float*           h_norm    [[buffer(6)]], // [B * 4, 2048]
    constant Q4MtpBatchArgs& args     [[buffer(7)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sq[8];
    threadgroup float inv_r;
    const uint b = tgid;
    if (b >= args.B) return;

    const uint g = tid >> 3;
    const uint sub = tid & 7u;
    const uint off = g * 64u + sub * 8u;

    // 1. Embedding path -> e_norm[b, 0..2048]
    {
        const ulong tok = (ulong)token_ids[b];
        device const uchar* ep = embed_p + tok * (32ul * Q4_NE_GB);
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x), bv = float(sb.y);
#if Q4_NE_BITS == 8u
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
        device const float4* wp = (device const float4*)(norm_e + off);
        device float4* dst = (device float4*)(e_norm + (ulong)b * 2048ul + off);
        dst[0] = v0 * inv_r * wp[0];
        dst[1] = v1 * inv_r * wp[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Hidden path -> 8192-dim RMSNorm across all 4 streams -> h_norm[b*4 + s, 0..2048]
    {
        float4 va[4], vb[4];
        float sq = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            device const float4* hp = (device const float4*)(h_hc_in + (ulong)b * 8192ul + s * 2048u + off);
            va[s] = hp[0];
            vb[s] = hp[1];
            sq += dot(va[s], va[s]) + dot(vb[s], vb[s]);
        }
        float s_sq = simd_sum(sq);
        if (lane == 0u) sg_sq[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
            if (lane == 0u) inv_r = rsqrt(tot / 8192.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            device const float4* wp = (device const float4*)(norm_h + s * 2048u + off);
            device float4* dst = (device float4*)(h_norm + (ulong)(b * 4u + s) * 2048ul + off);
            dst[0] = va[s] * inv_r * wp[0];
            dst[1] = vb[s] * inv_r * wp[1];
        }
    }
}

// Grid: (B, 1, 1), TG: (256, 1, 1): hidden_hc[b, s, j] = e_proj[b, j] + h_proj[b*4+s, j]
kernel void q4_mtp_add_eproj_batch(
    device const float*     e_proj    [[buffer(0)]], // [B, 2048]
    device float*           hidden_hc [[buffer(1)]], // [B, 8192] (already contains h_proj!)
    constant Q4MtpBatchArgs& args     [[buffer(2)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= args.B) return;
    const uint off = tid * 8u;
    device const float4* ep = (device const float4*)(e_proj + (ulong)b * 2048ul + off);
    float4 e0 = ep[0], e1 = ep[1];
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        device float4* hp = (device float4*)(hidden_hc + (ulong)b * 8192ul + s * 2048u + off);
        hp[0] += e0;
        hp[1] += e1;
    }
}

// ============================================================================
// 3. Fast Half4 LM Head + Trimmed Draft Vocab Remap + Top-2 Softmax Early Stop!
// ============================================================================
struct Q4MtpDraftState {
    uint  abort_flag;
    float cum_p;
    uint  tree_ready;
    uint  _pad;
};

struct Q4MtpArgmaxArgs {
    uint  vocab_size;
    uint  step_idx;
    float min_cont_prob;
    float min_tree_sum;
    uint  use_dvocab;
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

kernel void q4_mtp_lm_head_h4(
    device const uchar*       packed     [[buffer(0)]],
    device const half*        x_half     [[buffer(1)]],
    device const float*       x_gsum     [[buffer(2)]],
    device float*             y          [[buffer(3)]],
    constant Q4MtpArgmaxArgs& args       [[buffer(4)]],
    device const uint*        dvocab_ids [[buffer(5)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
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

    device const uchar* p0 = packed + r0 * (32ul * Q4_NE_GB);
    device const uchar* p1 = packed + r1 * (32ul * Q4_NE_GB);
    device const uchar* p2 = packed + r2 * (32ul * Q4_NE_GB);
    device const uchar* p3 = packed + r3 * (32ul * Q4_NE_GB);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if Q4_NE_BITS == 8u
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

kernel void q4_mtp_argmax_prob_part(
    device const float*       logits    [[buffer(0)]],
    device float*             part_val  [[buffer(1)]],
    device uint*              part_idx  [[buffer(2)]],
    device float*             part_sum  [[buffer(3)]],
    device float*             part_val2 [[buffer(4)]],
    device uint*              part_idx2 [[buffer(5)]],
    constant Q4MtpArgmaxArgs& args      [[buffer(6)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_val[8], sg_sum[8], sg_val2[8];
    threadgroup uint  sg_idx[8], sg_idx2[8];

    const uint gid = tgid * 256u + tid;
    const uint stride = 64u * 256u;
    float best_v = -INFINITY, sec_v = -INFINITY, sum_e = 0.0f;
    uint  best_i = 0u, sec_i = 0u;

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

    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off), ov2 = simd_shuffle_xor(sec_v, off), os = simd_shuffle_xor(sum_e, off);
        uint  oi = simd_shuffle_xor(best_i, off), oi2 = simd_shuffle_xor(sec_i, off);
        if (ov == -INFINITY) continue;
        float prev_best = best_v;
        if (best_v == -INFINITY) sum_e = os;
        else if (ov > best_v || (ov == best_v && oi < best_i)) sum_e = sum_e * exp(prev_best - ov) + os;
        else sum_e += os * exp(ov - prev_best);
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
            uint oi = sg_idx[s], oi2 = sg_idx2[s];
            float ov2 = sg_val2[s], os = sg_sum[s];
            if (gv == -INFINITY) gs = os;
            else if (ov > gv || (ov == gv && oi < gi)) gs = gs * exp(gv - ov) + os;
            else gs += os * exp(ov - gv);
            insert_top2(ov,  oi,  gv, gi, gv2, gi2);
            insert_top2(ov2, oi2, gv, gi, gv2, gi2);
        }
        part_val[tgid] = gv; part_idx[tgid] = gi; part_sum[tgid] = gs;
        part_val2[tgid] = gv2; part_idx2[tgid] = gi2;
    }
}

kernel void q4_mtp_argmax_prob_final(
    device const float*       part_val      [[buffer(0)]],
    device const uint*        part_idx      [[buffer(1)]],
    device const float*       part_sum      [[buffer(2)]],
    device const float*       part_val2     [[buffer(3)]],
    device const uint*        part_idx2     [[buffer(4)]],
    device uint*              out_ids       [[buffer(5)]],
    device float*             out_probs     [[buffer(6)]],
    constant Q4MtpArgmaxArgs& args          [[buffer(7)]],
    device Q4MtpDraftState*   state         [[buffer(8)]],
    device uint*              indirect_args [[buffer(9)]],
    device const uint*        dvocab_ids    [[buffer(10)]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    threadgroup float vals[64], sums[64], vals2[64];
    threadgroup uint  idxs[64], idxs2[64];
    vals[tid] = part_val[tid]; idxs[tid] = part_idx[tid]; sums[tid] = part_sum[tid];
    vals2[tid] = part_val2[tid]; idxs2[tid] = part_idx2[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gv = -INFINITY, gv2 = -INFINITY, gs = 0.0f;
        uint  gi = 0u, gi2 = 0u;
        for (uint i = 0u; i < 64u; ++i) {
            float ov = vals[i];
            if (ov == -INFINITY) continue;
            uint oi = idxs[i], oi2 = idxs2[i];
            float ov2 = vals2[i], os = sums[i];
            if (gv == -INFINITY) gs = os;
            else if (ov > gv || (ov == gv && oi < gi)) gs = gs * exp(gv - ov) + os;
            else gs += os * exp(ov - gv);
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
            if (p1 < args.min_cont_prob) {
                // Keep d=1 alive when top-2 sum qualifies for a RootSplit tree!
                if ((p1 + p2) >= args.min_tree_sum && p2 >= 0.14f) {
                    state->tree_ready = 1u;
                    for (uint s = 4u; s < 16u; ++s) {
                        indirect_args[s * 4u + 0u] = 0u;
                        indirect_args[s * 4u + 1u] = 0u;
                        indirect_args[s * 4u + 2u] = 0u;
                    }
                } else {
                    state->abort_flag = 1u;
                    for (uint s = 0u; s < 16u; ++s) {
                        indirect_args[s * 4u + 0u] = 0u;
                        indirect_args[s * 4u + 1u] = 0u;
                        indirect_args[s * 4u + 2u] = 0u;
                    }
                }
            }
        } else if (args.step_idx < 4u) {
            if (cp < args.min_cont_prob && state->tree_ready == 0u) {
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
