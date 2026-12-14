#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef Q4_H
#define Q4_H 2048u
#endif
#ifndef Q4_H_G
#define Q4_H_G (Q4_H / 64u)
#endif
#ifndef Q4_H_SB
#define Q4_H_SB (Q4_H_G * 4u)
#endif
#ifndef Q4_H_V4
#define Q4_H_V4 (Q4_H / 4u)
#endif
#ifndef Q4_H_T8
#define Q4_H_T8 (Q4_H / 8u)
#endif
#ifndef Q4_H_T16
#define Q4_H_T16 (Q4_H / 16u)
#endif
#ifndef Q4_HC_DIM
#define Q4_HC_DIM (4u * Q4_H)
#endif
#ifndef Q4_HC_G
#define Q4_HC_G (Q4_HC_DIM / 64u)
#endif
#ifndef Q4_HC_SB
#define Q4_HC_SB (Q4_HC_G * 4u)
#endif
#ifndef Q4_HC_V4
#define Q4_HC_V4 (Q4_HC_DIM / 4u)
#endif
#ifndef Q4_HC_LR
#define Q4_HC_LR 256u
#endif
#ifndef Q4_HC_LR_G
#define Q4_HC_LR_G (Q4_HC_LR / 64u)
#endif
#ifndef Q4_HC_LR_SB
#define Q4_HC_LR_SB (Q4_HC_LR_G * 4u)
#endif
#ifndef Q4_HC_DOWN_OUT
#define Q4_HC_DOWN_OUT (Q4_HC_LR + 4u)
#endif
#ifndef Q4_HC_DOWN_STRIDE4
#define Q4_HC_DOWN_STRIDE4 (4u * Q4_HC_DOWN_OUT)
#endif
#ifndef Q4_FA_NH
#define Q4_FA_NH 16u
#endif
#ifndef Q4_FA_GQA
#define Q4_FA_GQA (Q4_FA_NH / 2u)
#endif
#ifndef Q4_FA_Q_DIM
#define Q4_FA_Q_DIM (Q4_FA_NH * 256u)
#endif
#ifndef Q4_FA_QRAW_DIM
#define Q4_FA_QRAW_DIM (Q4_FA_NH * 512u)
#endif
#ifndef Q4_FA_PREP_N
#define Q4_FA_PREP_N (Q4_FA_NH + 2u)
#endif
#ifndef Q4_FA_OUT_G
#define Q4_FA_OUT_G (Q4_FA_Q_DIM / 64u)
#endif
#ifndef Q4_FA_OUT_SB
#define Q4_FA_OUT_SB (Q4_FA_OUT_G * 4u)
#endif
#ifndef Q4_DN_NV
#define Q4_DN_NV 32u
#endif
#ifndef Q4_DN_K_RATIO
#define Q4_DN_K_RATIO (Q4_DN_NV / 16u)
#endif
#ifndef Q4_DN_VDIM
#define Q4_DN_VDIM (Q4_DN_NV * 128u)
#endif
#ifndef Q4_DN_QKV_DIM
#define Q4_DN_QKV_DIM (4096u + Q4_DN_VDIM)
#endif
#ifndef Q4_DN_AB_DIM
#define Q4_DN_AB_DIM (2u * Q4_DN_NV)
#endif
#ifndef Q4_DN_OUT_G
#define Q4_DN_OUT_G (Q4_DN_VDIM / 64u)
#endif
#ifndef Q4_DN_OUT_SB
#define Q4_DN_OUT_SB (Q4_DN_OUT_G * 4u)
#endif
#ifndef Q4_ATTN_DIM
#define Q4_ATTN_DIM ((Q4_FA_Q_DIM > Q4_DN_VDIM) ? Q4_FA_Q_DIM : Q4_DN_VDIM)
#endif
#ifndef Q4_ATTN_G
#define Q4_ATTN_G (Q4_ATTN_DIM / 64u)
#endif
#ifndef Q4_NUM_EXPERTS
#define Q4_NUM_EXPERTS 256u
#endif
#ifndef Q4_ROUTER_ROWS
#define Q4_ROUTER_ROWS (Q4_NUM_EXPERTS + 1u)
#endif
#ifndef Q4_ROUTER_T8
#define Q4_ROUTER_T8 ((Q4_ROUTER_ROWS + 7u) / 8u)
#endif
#ifndef Q4_TOP_K
#define Q4_TOP_K 8u
#endif
#ifndef Q4_NUM_SLOTS
#define Q4_NUM_SLOTS (Q4_TOP_K + 1u)
#endif
#ifndef Q4_SH_SLOT_PACK
#define Q4_SH_SLOT_PACK (Q4_TOP_K * 0x11111111u)
#endif
#ifndef Q4_MOE_I
#define Q4_MOE_I 512u
#endif
#ifndef Q4_MOE_IG
#define Q4_MOE_IG (Q4_MOE_I / 64u)
#endif
#ifndef Q4_MOE_ISB
#define Q4_MOE_ISB (Q4_MOE_IG * 4u)
#endif
#ifndef Q4_MOE_IH
#define Q4_MOE_IH (Q4_MOE_I / 32u)
#endif
#ifndef Q4_MOE_IT8
#define Q4_MOE_IT8 (Q4_MOE_I / 8u)
#endif
#ifndef Q4_MAX_U
#define Q4_MAX_U (8u * Q4_TOP_K + 2u)
#endif
#ifndef Q4_SBUF_FLOATS
#define Q4_SBUF_FLOATS 2304u
#endif
#ifndef Q4_GSUM_LEN
#define Q4_GSUM_LEN 64u
#endif
#define Q4_H_PASSES ((Q4_H + 2047u) / 2048u)
#define Q4_EXP_PER_T (Q4_NUM_EXPERTS / 256u)
#define Q4_CAND_MC ((8u * Q4_TOP_K + 31u) / 32u)

#ifndef Q4_OUTPUT_GATE_SIGMOID
#define Q4_OUTPUT_GATE_SIGMOID 1
#endif
#ifndef Q4_ROTARY_DIM
#define Q4_ROTARY_DIM 64u
#endif
#ifndef Q4_ROPE_HALF
#define Q4_ROPE_HALF 32u
#endif
#ifndef Q4_IDX_BUDGET
#define Q4_IDX_BUDGET 2048u
#endif
#ifndef Q4_IDX_COMPRESS
#define Q4_IDX_COMPRESS 4u
#endif
#ifndef Q4_IDX_TOPK
#define Q4_IDX_TOPK 512u
#endif
#ifndef Q4_NE_BITS
#define Q4_NE_BITS 4u
#endif
#ifndef Q4_EGU_BITS
#define Q4_EGU_BITS 4u
#endif
#ifndef Q4_EDN_BITS
#define Q4_EDN_BITS 4u
#endif
#ifndef Q4_KV_INT8
#define Q4_KV_INT8 0
#endif
#ifndef Q4_KV_Q4
#define Q4_KV_Q4 0
#endif

inline void q4_kv_unpack_pair(uchar4 pk, half2 sm, thread float4& v0, thread float4& v1) {
    const float sc = float(sm.x);
    const float mn = float(sm.y);
    v0 = float4(float(pk.x & 0xFu), float(pk.x >> 4), float(pk.y & 0xFu), float(pk.y >> 4)) * sc + mn;
    v1 = float4(float(pk.z & 0xFu), float(pk.z >> 4), float(pk.w & 0xFu), float(pk.w >> 4)) * sc + mn;
}

#define Q4_NE_GB   ((Q4_NE_BITS  == 8u) ? 68ul : 36ul)
#define Q4_NE_WS   ((Q4_NE_BITS  == 8u) ? 64u  : 32u)
#define Q4_EGU_GB  ((Q4_EGU_BITS == 8u) ? 68ul : 36ul)
#define Q4_EGU_WS  ((Q4_EGU_BITS == 8u) ? 64u  : 32u)
#define Q4_EDN_GB  ((Q4_EDN_BITS == 8u) ? 68ul : ((Q4_EDN_BITS == 5u) ? 44ul : 36ul))
#define Q4_EDN_WS  ((Q4_EDN_BITS == 8u) ? 64u  : ((Q4_EDN_BITS == 5u) ? 40u  : 32u))
#define Q4_EDN_HWS ((Q4_EDN_BITS == 8u) ? 32u  : ((Q4_EDN_BITS == 5u) ? 20u  : 16u))

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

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

inline float q8_dot_group_f4(device const uchar* gp, threadgroup const float4* xp) {
    device const uchar4* q = (device const uchar4*)gp;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc += dot(float4(q[i]), xp[i]);
    }
    return acc;
}

inline float q8_dot_group_h4(device const uchar* gp, threadgroup const half4* xp) {
    device const uchar4* q = (device const uchar4*)gp;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc += dot(float4(q[i]), float4(xp[i]));
    }
    return acc;
}

inline float q4_dot_group_unscaled_f4(device const uchar* gp, threadgroup const float4* xp) {
    uint4 wa = *(device const uint4*)gp;
    uint4 wb = *(device const uint4*)(gp + 16u);
    return acc_word_prescaled(wa.x, xp[0] * INV_NIB_POW, xp[1] * INV_NIB_POW)
         + acc_word_prescaled(wa.y, xp[2] * INV_NIB_POW, xp[3] * INV_NIB_POW)
         + acc_word_prescaled(wa.z, xp[4] * INV_NIB_POW, xp[5] * INV_NIB_POW)
         + acc_word_prescaled(wa.w, xp[6] * INV_NIB_POW, xp[7] * INV_NIB_POW)
         + acc_word_prescaled(wb.x, xp[8] * INV_NIB_POW, xp[9] * INV_NIB_POW)
         + acc_word_prescaled(wb.y, xp[10] * INV_NIB_POW, xp[11] * INV_NIB_POW)
         + acc_word_prescaled(wb.z, xp[12] * INV_NIB_POW, xp[13] * INV_NIB_POW)
         + acc_word_prescaled(wb.w, xp[14] * INV_NIB_POW, xp[15] * INV_NIB_POW);
}

inline float q8_dot_32_f4(device const uchar* hp, float4 xa0, float4 xb0, float4 xa1, float4 xb1, float4 xa2, float4 xb2, float4 xa3, float4 xb3) {
    device const uchar4* q = (device const uchar4*)hp;
    return dot(float4(q[0]), xa0) + dot(float4(q[1]), xb0)
         + dot(float4(q[2]), xa1) + dot(float4(q[3]), xb1)
         + dot(float4(q[4]), xa2) + dot(float4(q[5]), xb2)
         + dot(float4(q[6]), xa3) + dot(float4(q[7]), xb3);
}

inline float q5_dot_32_f4(device const uchar* hp, float4 xa0, float4 xb0, float4 xa1, float4 xb1, float4 xa2, float4 xb2, float4 xa3, float4 xb3) {
    device const uint* wp = (device const uint*)hp;
    uint w[5] = { wp[0], wp[1], wp[2], wp[3], wp[4] };
    float4 xs[8] = { xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3 };
    float acc = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint b0 = (k * 4u) * 5u;
        float4 qv;
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            uint bit = b0 + m * 5u;
            uint wi = bit >> 5;
            uint sh = bit & 31u;
            uint v = w[wi] >> sh;
            if (sh > 27u) v |= w[wi + 1u] << (32u - sh);
            qv[m] = float(v & 0x1Fu);
        }
        acc += dot(qv, xs[k]);
    }
    return acc;
}

// ============================================================================
// Metal 4 Device-Coherent Grid Barrier (Separate 128-Byte Cache Lines -> ZERO UltraFusion False Sharing!)
// ============================================================================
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

// ============================================================================
// Persistent Descriptors (100% matching #[repr(C)] in src/qwen4.rs)
// ============================================================================
struct Qwen4LayerDesc {
    uint is_linear;
    uint has_ple;
    uint _pad0;
    uint _pad1;

    // Attn Hyper-Connection
    device const float* attn_hc_norm;  // [8192]
    device const uchar* attn_hc_down;  // packed Q4 [260, 8192]
    device const uchar* attn_hc_up;    // packed Q4 [8192, 256]

    // MLP Hyper-Connection
    device const float* mlp_hc_norm;   // [8192]
    device const uchar* mlp_hc_down;   // packed Q4 [260, 8192]
    device const uchar* mlp_hc_up;     // packed Q4 [8192, 256]

    // Attention weights:
    //   Linear: in0=qkv[8192,2048], in1=z[4096,2048], in2_fp16=a[32,2048], in3_fp16=b[32,2048]
    //   Full:   in0=q[8192,2048], in1=k[512,2048], in2=v[512,2048], idx_qk=index_qk[640,2048]
    device const uchar* in0_p;
    device const uchar* in1_p;
    device const uchar* in2_p;
    device const uchar* in3_p;
    device const uchar* out_p;         // [2048, 4096]

    // Aux float pointers:
    //   Linear: aux0=conv1d_w[8192*4], aux1=A_log[32], aux2=dt_bias[32], aux3=norm_w[128]
    //   Full:   aux0=q_norm[256], aux1=k_norm[256], aux2=idx_q_norm[128], aux3=idx_k_norm[128]
    device const float* aux0;
    device const float* aux1;
    device const float* aux2;
    device const float* aux3;

    // Recurrent / KV states:
    //   Linear: state0=conv_ring[8192*4] f32, state1=S[32*128*128] f32, state2=unused, state3=unused
    //   Full:   state0=k_cache[2*max_seq*256] f16, state1=v_cache[2*max_seq*256] f16,
    //           state2=idx_raw_k[max_seq*128] f16, state3=idx_blk_k[(max_seq/4)*128] f16
    device coherent(device) uchar* state0;
    device coherent(device) uchar* state1;
    device coherent(device) uchar* state2;
    device coherent(device) uchar* state3;

    // MoE weights:
    device const half*  router_fp16;   // [257, 2048] (0..255 gate, 256 shared_expert_gate)
    device const uchar* sw_gate_up_p;  // interleaved Q4 [256*512, 2048]
    device const uchar* sw_down_p;     // packed Q4 [256*2048, 512]
    device const uchar* sh_gate_up_p;  // interleaved Q4 [512, 2048]
    device const uchar* sh_down_p;     // packed Q4 [2048, 512]

    // PLE weights (non-null only when has_ple == 1):
    device const uchar* ple_key_p;     // packed Q4 [8192, 2048]
    device const uchar* ple_val_p;     // packed Q4 [2048, 2048]
    device const float* ple_norm_key;  // [8192]
    device const float* ple_norm_qry;  // [8192]
    device const float* ple_norm_conv; // [8192]
    device const float* ple_conv_w;    // [8192 * 4]
    device coherent(device) float* ple_conv_state; // [8192 * 9]
};

struct Qwen4Scratch {
    device const uchar*            embed_p;       // packed Q4 [V, 2048]
    device const float*            final_hc_norm; // [8192]
    device const uchar*            final_hc_down; // packed Q4 [256, 8192]
    device const uchar*            final_hc_up;   // packed Q4 [8192, 256]

    device coherent(device) float* hidden_hc;     // [8192] (4 streams x 2048)
    device coherent(device) float* hc_normed;     // [8192]
    device coherent(device) float* hc_scaled;     // [8192]
    device coherent(device) float* hc_gsum;       // [128]
    device coherent(device) float* hc_down_out;   // [260]
    device coherent(device) float* hc_inject;     // [4]
    device coherent(device) float* x_in;          // [2048]

    device coherent(device) float* ple_emb;       // [2048] (written by CPU before dispatch)
    device coherent(device) float* ple_key_raw;   // [8192]
    device coherent(device) float* ple_val;       // [2048]

    device coherent(device) float* qkv;           // [8192]
    device coherent(device) float* z;             // [4096]
    device coherent(device) float* a_in;          // [32]
    device coherent(device) float* b_in;          // [32]
    device coherent(device) float* k_tmp;         // [512]
    device coherent(device) float* v_tmp;         // [512]
    device coherent(device) float* idx_qk;        // [640]
    device coherent(device) float* idx_q_rope;    // [512]
    device coherent(device) uint*  qsa_blocks;    // [516] (512 picked blocks)
    device coherent(device) float* qsa_scores;    // [max_seq / 4]
    device coherent(device) float* q_rope;        // [4096]
    device coherent(device) float* head_out;      // [4096]
    device coherent(device) float* head_sq4;      // [64]
    device coherent(device) half*  attn_half;     // [4096]
    device coherent(device) float* attn_gsum;     // [64]

    device coherent(device) float* router_logits; // [256]
    device coherent(device) float* shared_logit;  // [1]
    device coherent(device) half*  inter;         // [4608] (9 * 512)

    device coherent(device) float* final_scaled;  // [2048]
    device coherent(device) float* final_gsum;    // [32]

    device const uchar*            lm_p;          // packed Q4 [V, 2048]
    device float*                  logits;        // [V]
    device coherent(device) float* part_val;      // [512]
    device coherent(device) uint*  part_idx;      // [512]
    device float*                  out_val;       // [1]
    device uint*                   out_idx;       // [1]
    device coherent(device) float* df_taps;       // [5, 2048] (DFlash2 5-layer hidden taps!)
};

struct Qwen4RunArgs {
    uint  token_id;
    uint  pos;
    uint  max_seq;
    uint  num_layers;
    float eps;
    uint  stage_mask; // bit 0=PLE, 1=HC, 2=StageA, 3=StageB, 4=StageC, 5=StageD+E, 6=StageF, 7=StageG, 8=Fused LM head+argmax (0x1FF=all)
    uint  has_loop;
    uint  vocab_size;
    uint  cd_mask;    // bit 0: apply LoopCD-Hidden on this token (thinking-only gate)
    float echolock_tau_sr;      // 0.0 = disabled; > 0 enables adaptive T=2/T=3 halting
    uint  echolock_pass1_end;   // exec layer index at end of pass 1 (e.g. 43)
    uint  echolock_coda_start;  // exec layer index of Coda start (e.g. 60)
    uint  echolock_core_len;    // number of core layers per pass (e.g. 16)
    uint  df_tap_layers[5];     // [20, 24, 28, 32, 36] when DFlash2 active, 0xFFFFFFFF otherwise
    uint  _pad4;
    uint  _pad5;
};

struct Qwen4LoopStep {
    uint pre_op;      // 0 = none, 1 = WorkspaceEntry, 2 = CrossPassMixer
    uint post_flags;  // bit 0 = save anchor, bit 1 = save m_prev, bit 2 = save m0, bit 3 = LoopCD
    uint delta_rms;   // 1 = v4 delta_rms_match, 0 = v3
    float cd_omega;

    device const float*  norm_a; // [8192] F32 (Entry only)
    device const float*  norm_s; // [8192] F32 (Entry: norm_s, Mixer: norm)
    device const bfloat* mat_a;  // Entry: [128, 16384] BF16; Mixer: [128, 8192] BF16
    device const bfloat* mat_b;  // [8192, 128] BF16
    device const float*  gate0;  // Entry: gs_tanh; Mixer: one_plus_dkappa_eff
    device const float*  gate1;  // Entry: gm_eff;  Mixer: gamma_eff
};

struct Qwen4LoopState {
    device const Qwen4LoopStep*    steps;          // [num_exec_layers]
    device coherent(device) float* anchor;         // [B_max, 8192]
    device coherent(device) float* m_prev;         // [B_max, 8192]
    device coherent(device) float* m0;             // [B_max, 8192]
    device coherent(device) float* norm_cat;       // [B_max, 16384]
    device coherent(device) float* low;            // [B_max, 128]
    device coherent(device) float* delta;          // [B_max, 8192]
    device coherent(device) float* rms_buf;        // [B_max, 4]
    device coherent(device) float* echolock_state; // [16]: [0]=ema, [1]=burst_lock, [2]=halt_flag, [3]=halt_cnt, [4]=tot_cnt, [5]=sr_clean, [6]=exit_cos
};

// Fast O(N) 4-pass 8-bit MSB radix top-512 selector (exact IEEE-754 non-negative float order + ascending index tie-break).
// Uses 272 uints (~1.08 KB) of caller-supplied 4-byte-aligned threadgroup scratch `s_raw` (0 extra TG-SRAM in persistent kernel!).
inline void q4_radix_topk512_tg(
    device const coherent(device) float* scores,
    uint nb,
    device coherent(device) uint* blks,
    threadgroup uint* s_raw,
    uint tid,
    uint sg,
    uint lane
) {
    threadgroup atomic_uint* s_hist = (threadgroup atomic_uint*)s_raw; // [256]
    threadgroup uint* s_meta = s_raw + 256u;                           // [0]=prefix, [1]=need, [2..11]=sg prefix
    threadgroup atomic_uint* s_out_cnt = (threadgroup atomic_uint*)(s_raw + 268u);

    if (tid == 0u) {
        s_meta[0] = 0u;
        s_meta[1] = Q4_IDX_TOPK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint pref = s_meta[0];
        const uint vec_lim = nb & ~3u;
        for (uint x4 = tid * 4u; x4 < vec_lim; x4 += 256u * 4u) {
            const float4 s4 = *(device const coherent(device) float4*)(scores + x4);
            const uint k0 = (s4.x > 0.0f) ? as_type<uint>(s4.x) : 0u;
            const uint k1 = (s4.y > 0.0f) ? as_type<uint>(s4.y) : 0u;
            const uint k2 = (s4.z > 0.0f) ? as_type<uint>(s4.z) : 0u;
            const uint k3 = (s4.w > 0.0f) ? as_type<uint>(s4.w) : 0u;
            if (pass == 0u || ((k0 >> (shift + 8u)) == pref)) atomic_fetch_add_explicit(&s_hist[(k0 >> shift) & 0xFFu], 1u, memory_order_relaxed);
            if (pass == 0u || ((k1 >> (shift + 8u)) == pref)) atomic_fetch_add_explicit(&s_hist[(k1 >> shift) & 0xFFu], 1u, memory_order_relaxed);
            if (pass == 0u || ((k2 >> (shift + 8u)) == pref)) atomic_fetch_add_explicit(&s_hist[(k2 >> shift) & 0xFFu], 1u, memory_order_relaxed);
            if (pass == 0u || ((k3 >> (shift + 8u)) == pref)) atomic_fetch_add_explicit(&s_hist[(k3 >> shift) & 0xFFu], 1u, memory_order_relaxed);
        }
        for (uint x = vec_lim + tid; x < nb; x += 256u) {
            const float sv = scores[x];
            const uint kv = (sv > 0.0f) ? as_type<uint>(sv) : 0u;
            if (pass == 0u || ((kv >> (shift + 8u)) == pref)) {
                atomic_fetch_add_explicit(&s_hist[(kv >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = s_meta[1];
            uint chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint c = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                if (c >= rem) {
                    chosen = uint(bin);
                    break;
                }
                rem -= c;
            }
            s_meta[0] = (pref << 8u) | chosen;
            s_meta[1] = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh = s_meta[0];
    if (tid == 0u) atomic_store_explicit(s_out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit Pass A: vectorized 4-wide skip for non-qualifying blocks (>99.8% skipped in 1 check!)
    const uint vec_lim = nb & ~3u;
    for (uint x4 = tid * 4u; x4 < vec_lim; x4 += 256u * 4u) {
        const float4 s4 = *(device const coherent(device) float4*)(scores + x4);
        const uint k0 = (s4.x > 0.0f) ? as_type<uint>(s4.x) : 0u;
        const uint k1 = (s4.y > 0.0f) ? as_type<uint>(s4.y) : 0u;
        const uint k2 = (s4.z > 0.0f) ? as_type<uint>(s4.z) : 0u;
        const uint k3 = (s4.w > 0.0f) ? as_type<uint>(s4.w) : 0u;
        if (k0 > thresh || k1 > thresh || k2 > thresh || k3 > thresh) {
            if (k0 > thresh) { uint p = atomic_fetch_add_explicit(s_out_cnt, 1u, memory_order_relaxed); if (p < Q4_IDX_TOPK) blks[p] = x4 + 0u; }
            if (k1 > thresh) { uint p = atomic_fetch_add_explicit(s_out_cnt, 1u, memory_order_relaxed); if (p < Q4_IDX_TOPK) blks[p] = x4 + 1u; }
            if (k2 > thresh) { uint p = atomic_fetch_add_explicit(s_out_cnt, 1u, memory_order_relaxed); if (p < Q4_IDX_TOPK) blks[p] = x4 + 2u; }
            if (k3 > thresh) { uint p = atomic_fetch_add_explicit(s_out_cnt, 1u, memory_order_relaxed); if (p < Q4_IDX_TOPK) blks[p] = x4 + 3u; }
        }
    }
    for (uint x = vec_lim + tid; x < nb; x += 256u) {
        const float sv = scores[x];
        const uint kv = (sv > 0.0f) ? as_type<uint>(sv) : 0u;
        if (kv > thresh) {
            uint pos = atomic_fetch_add_explicit(s_out_cnt, 1u, memory_order_relaxed);
            if (pos < Q4_IDX_TOPK) blks[pos] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit Pass B: deterministic ascending-index tie fill for `kv == thresh` until count == 512
    uint cur = atomic_load_explicit(s_out_cnt, memory_order_relaxed);
    for (uint base = 0u; base < nb && cur < Q4_IDX_TOPK; base += 256u) {
        const uint x = base + tid;
        const uint is_tie = (x < nb && as_type<uint>(max(scores[x], 0.0f)) == thresh) ? 1u : 0u;
        const uint sg_off = simd_prefix_exclusive_sum(is_tie);
        const uint sg_tot = simd_sum(is_tie);
        if (lane == 0u) s_meta[2u + sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? s_meta[2u + lane] : 0u;
            uint pfx = simd_prefix_exclusive_sum(v);
            uint tot = simd_sum(v);
            if (lane < 8u) s_meta[2u + lane] = pfx;
            if (lane == 0u) s_meta[10u] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_tie != 0u) {
            uint dst = cur + s_meta[2u + sg] + sg_off;
            if (dst < Q4_IDX_TOPK) blks[dst] = x;
        }
        cur += s_meta[10u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 1. PERSISTENT SINGLE-DISPATCH B=1 DECODE MEGAKERNEL (ALL 40/56/72 LAYERS!)
//    Unified `step = 0 .. 2*num_layers` loop gives ONE single inline Hyper-Connection
//    body with ZERO noinline ABI register spills -> full 3-TG/core occupancy!
// ============================================================================
template<bool HAS_LOOP = false>
kernel void qwen4_persistent_step_tpl(
    device const Qwen4LayerDesc*         layers   [[buffer(0)]],
    device const Qwen4Scratch&           sc       [[buffer(1)]],
    device coherent(device) GridBarrier* bar      [[buffer(2)]],
    constant Qwen4RunArgs&               args     [[buffer(3)]],
    device const Qwen4LoopState*         loop_ptr [[buffer(4)]],
    uint tgid                                     [[threadgroup_position_in_grid]],
    uint num_tgs                                  [[threadgroups_per_grid]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint sg                                       [[simdgroup_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]]
) {
    threadgroup float s_buf[Q4_SBUF_FLOATS]; // x_scaled[Q4_H] OR half attn[Q4_ATTN_DIM] OR half inter[Q4_NUM_SLOTS * Q4_MOE_I]
    threadgroup float s_gsum[Q4_GSUM_LEN];
    threadgroup float s_aux[8];
    threadgroup uint  s_top_ids[Q4_TOP_K];
    threadgroup float s_top_w[Q4_NUM_SLOTS];

    const uint global_sg = tgid * 8u + sg;
    const uint total_sgs = num_tgs * 8u;
    const uint half_warp = lane >> 4;
    const uint hlane = lane & 15u;
    const uint global_hw = global_sg * 2u + half_warp;
    const uint total_hws = total_sgs * 2u;
    const uint half_grid = num_tgs >> 1;

    uint expected_epoch = 1u;

    // 0. Packed Q4/Q8 Embedding Lookup -> tile across 4 Hyper-Connection streams (tgid == 0)
    if (tgid == 0u) {
        const ulong tok = (ulong)args.token_id;
        device const uchar* ep = sc.embed_p + tok * ((ulong)Q4_H_G * Q4_NE_GB);
        for (uint c8 = tid; c8 < Q4_H_T8; c8 += 256u) {
            const uint g = c8 >> 3;
            const bfloat2 sb = ((device const bfloat2*)ep)[g];
            const float sv = float(sb.x);
            const float bv = float(sb.y);
#if Q4_NE_BITS == 8u
            device const uchar* qp = ep + Q4_H_SB + c8 * 8u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float val = fma(float(qp[i]), sv, bv);
                uint col = c8 * 8u + i;
                sc.hidden_hc[col]               = val;
                sc.hidden_hc[Q4_H + col]        = val;
                sc.hidden_hc[2u * Q4_H + col]   = val;
                sc.hidden_hc[3u * Q4_H + col]   = val;
            }
#else
            const uint word = ((device const uint*)(ep + Q4_H_SB))[c8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float val = fma(float((word >> (i * 4u)) & 0xFu), sv, bv);
                uint col = c8 * 8u + i;
                sc.hidden_hc[col]               = val;
                sc.hidden_hc[Q4_H + col]        = val;
                sc.hidden_hc[2u * Q4_H + col]   = val;
                sc.hidden_hc[3u * Q4_H + col]   = val;
            }
#endif
        }
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // 1. Unified loop: step = 0..(2*num_layers)
    //    even steps < 2*num_layers: [optional PLE] + attn_hc + Attention (A, B, C)
    //    odd  steps < 2*num_layers: mlp_hc + MoE (D, E, F, G)
    //    step == 2*num_layers:      final_hc mixer -> break!
    const uint total_steps = args.num_layers * 2u;
    for (uint step = 0u; step <= total_steps; ++step) {
        const bool is_final = (step == total_steps);
        const uint layer = is_final ? 0u : (step >> 1);
        const bool is_mlp = (!is_final) && ((step & 1u) != 0u);
        device const Qwen4LayerDesc& L = layers[layer];

        // --------------------------------------------------------------------
        // OPTIONAL LOOP ADAPTER PRE-OP (WorkspaceEntry / CrossPassMixer)
        // --------------------------------------------------------------------
        if constexpr (HAS_LOOP) {
            if (!is_final && !is_mlp) {
                device const Qwen4LoopState& LS = loop_ptr[0];
                device const Qwen4LoopStep& ST = LS.steps[layer];
                if (ST.pre_op != 0u) {
                    const bool is_entry = (ST.pre_op == 1u);
                    // 1. Per-stream RMSNorm of m_prev (+ anchor if Entry)
                    if (tgid < 4u) {
                        const uint s = tgid;
                        const uint sbase = s * Q4_H;
                        float msq_l = 0.0f, rsq_l = 0.0f;
                        #pragma unroll
                        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                            const uint loc = p * 2048u + tid * 8u;
                            if (loc < Q4_H) {
                                const uint off = sbase + loc;
                                device const coherent(device) float4* mp = (device const coherent(device) float4*)(LS.m_prev + off);
                                msq_l += dot(mp[0], mp[0]) + dot(mp[1], mp[1]);
                                device const coherent(device) float4* refp = (device const coherent(device) float4*)((is_entry ? LS.anchor : sc.hidden_hc) + off);
                                rsq_l += dot(refp[0], refp[0]) + dot(refp[1], refp[1]);
                            }
                        }
                        float msq = simd_sum(msq_l);
                        float rsq = simd_sum(rsq_l);
                        if (lane == 0u) { s_aux[sg] = msq; s_gsum[sg] = rsq; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float tm = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                            float tr = simd_sum((lane < 8u) ? s_gsum[lane] : 0.0f);
                            if (lane == 0u) {
                                s_aux[0] = rsqrt(tm / float(Q4_H) + 1e-6f);
                                float rms_ref = sqrt(tr / float(Q4_H) + 1e-6f);
                                LS.rms_buf[s] = rms_ref;
                                s_aux[1] = 1.0f / rms_ref;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const float inv_s = s_aux[0];
                        const float inv_a = s_aux[1];
                        #pragma unroll
                        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                            const uint loc = p * 2048u + tid * 8u;
                            if (loc < Q4_H) {
                                const uint off = sbase + loc;
                                device const coherent(device) float4* mp = (device const coherent(device) float4*)(LS.m_prev + off);
                                device const float4* nsp = (device const float4*)(ST.norm_s + off);
                                ((device coherent(device) float4*)(LS.norm_cat + off))[0] = mp[0] * inv_s * nsp[0];
                                ((device coherent(device) float4*)(LS.norm_cat + off))[1] = mp[1] * inv_s * nsp[1];
                                if (is_entry) {
                                    device const coherent(device) float4* ap = (device const coherent(device) float4*)(LS.anchor + off);
                                    device const float4* nap = (device const float4*)(ST.norm_a + off);
                                    ((device coherent(device) float4*)(LS.norm_cat + Q4_HC_DIM + off))[0] = ap[0] * inv_a * nap[0];
                                    ((device coherent(device) float4*)(LS.norm_cat + Q4_HC_DIM + off))[1] = ap[1] * inv_a * nap[1];
                                }
                            }
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);

                    // 2. low[128] = mat_a[128, K] @ norm_cat[K] (K = 2*Q4_HC_DIM for Entry, Q4_HC_DIM for Mixer)
                    {
                        const uint k_dim = is_entry ? (2u * Q4_HC_DIM) : Q4_HC_DIM;
                        const uint k4 = k_dim >> 2;
                        for (uint r = global_sg; r < 128u; r += total_sgs) {
                            device const bfloat4* wp = (device const bfloat4*)(ST.mat_a + (ulong)r * (ulong)k_dim);
                            device const coherent(device) float4* xp = (device const coherent(device) float4*)LS.norm_cat;
                            float acc = 0.0f;
                            for (uint i = lane; i < k4; i += 32u) {
                                acc += dot(float4(wp[i]), xp[i]);
                            }
                            float v = simd_sum(acc);
                            if (lane == 0u) LS.low[r] = v;
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);

                    // 3. delta[Q4_HC_DIM] = mat_b[Q4_HC_DIM, 128] @ low[128]
                    {
                        if (tid < 128u) s_buf[tid] = LS.low[tid];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const float4 lv = ((threadgroup const float4*)s_buf)[lane];
                        for (uint c = global_sg; c < Q4_HC_DIM; c += total_sgs) {
                            device const bfloat4* wp = (device const bfloat4*)(ST.mat_b + (ulong)c * 128ul);
                            float v = simd_sum(dot(float4(wp[lane]), lv));
                            if (lane == 0u) LS.delta[c] = v;
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);

                    // 4. Per-stream delta_rms_match + gated write into sc.hidden_hc[Q4_HC_DIM]
                    if (tgid < 4u) {
                        const uint s = tgid;
                        const uint sbase = s * Q4_H;
                        float d_scale = 1.0f;
                        if (ST.delta_rms != 0u) {
                            float dsq_l = 0.0f;
                            #pragma unroll
                            for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                                const uint loc = p * 2048u + tid * 8u;
                                if (loc < Q4_H) {
                                    device const coherent(device) float4* dp = (device const coherent(device) float4*)(LS.delta + sbase + loc);
                                    dsq_l += dot(dp[0], dp[0]) + dot(dp[1], dp[1]);
                                }
                            }
                            float dsq = simd_sum(dsq_l);
                            if (lane == 0u) s_aux[sg] = dsq;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) s_aux[0] = LS.rms_buf[s] * rsqrt(t / float(Q4_H) + 1e-6f);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            d_scale = s_aux[0];
                        }
                        #pragma unroll
                        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                            const uint loc = p * 2048u + tid * 8u;
                            if (loc < Q4_H) {
                                const uint off = sbase + loc;
                                device const coherent(device) float4* dp = (device const coherent(device) float4*)(LS.delta + off);
                                float4 d0v = dp[0], d1v = dp[1];
                                device const float4* g0p = (device const float4*)(ST.gate0 + off);
                                device const float4* g1p = (device const float4*)(ST.gate1 + off);
                                if (is_entry) {
                                    const float rms_a = LS.rms_buf[s];
                                    device const coherent(device) float4* ap = (device const coherent(device) float4*)(LS.anchor + off);
                                    device const coherent(device) float4* nsp = (device const coherent(device) float4*)(LS.norm_cat + off);
                                    float4 a0 = ap[0], a1 = ap[1];
                                    float4 sh0 = nsp[0] * rms_a, sh1 = nsp[1] * rms_a;
                                    ((device coherent(device) float4*)(sc.hidden_hc + off))[0] = fma(g0p[0], sh0 - a0, fma(g1p[0], d0v * d_scale, a0));
                                    ((device coherent(device) float4*)(sc.hidden_hc + off))[1] = fma(g0p[1], sh1 - a1, fma(g1p[1], d1v * d_scale, a1));
                                } else {
                                    device coherent(device) float4* xp = (device coherent(device) float4*)(sc.hidden_hc + off);
                                    xp[0] = fma(g0p[0], xp[0], g1p[0] * (d0v * d_scale));
                                    xp[1] = fma(g0p[1], xp[1], g1p[1] * (d1v * d_scale));
                                }
                            }
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);
                }
            }
        }

        // --------------------------------------------------------------------
        // OPTIONAL PLE LAYER (layer == 1, before attn_hc)
        // --------------------------------------------------------------------
        if (!is_final && !is_mlp && L.has_ple != 0u && (args.stage_mask & 1u) != 0u) {
            // PLE-1: Load sc.ple_emb[Q4_H] -> key_proj[Q4_HC_DIM] + value_proj[Q4_H]
            {
                const uint sub = tid & 7u;
                for (uint g = tid >> 3; g < Q4_H_G; g += 32u) {
                    const uint off = g * 64u + sub * 8u;
                    device const coherent(device) float4* ep = (device const coherent(device) float4*)(sc.ple_emb + off);
                    float4 e0 = ep[0], e1 = ep[1];
#if Q4_NE_BITS == 8u
                    ((threadgroup float4*)(s_buf + off))[0] = e0;
                    ((threadgroup float4*)(s_buf + off))[1] = e1;
#else
                    ((threadgroup float4*)(s_buf + off))[0] = e0 * INV_NIB_POW;
                    ((threadgroup float4*)(s_buf + off))[1] = e1 * INV_NIB_POW;
#endif
                    float4 s4 = e0 + e1;
                    float gp = (s4.x + s4.y) + (s4.z + s4.w);
                    gp += simd_shuffle_xor(gp, 1);
                    gp += simd_shuffle_xor(gp, 2);
                    gp += simd_shuffle_xor(gp, 4);
                    if (sub == 0u) s_gsum[g] = gp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const uint total_pairs = (Q4_HC_DIM + Q4_H) / 2u;
                for (uint pair = global_sg; pair < total_pairs; pair += total_sgs) {
                    const uint flat = pair * 2u;
                    device const uchar* p_base = (flat < Q4_HC_DIM) ? L.ple_key_p : L.ple_val_p;
                    device coherent(device) float* y_ptr = (flat < Q4_HC_DIM) ? sc.ple_key_raw : sc.ple_val;
                    const uint row0 = (flat < Q4_HC_DIM) ? flat : (flat - Q4_HC_DIM);

                    device const uchar* p0 = p_base + (ulong)row0 * ((ulong)Q4_H_G * Q4_NE_GB);
                    device const uchar* p1 = p0 + ((ulong)Q4_H_G * Q4_NE_GB);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (uint g = lane; g < Q4_H_G; g += 32u) {
                        const float sum_x = s_gsum[g];
                        threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64u);
                        const uint w_off = Q4_H_SB + g * Q4_NE_WS;
#if Q4_NE_BITS == 8u
                        float d0 = q8_dot_group_f4(p0 + w_off, xp);
                        float d1 = q8_dot_group_f4(p1 + w_off, xp);
#else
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
#endif
                        bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                        bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                        acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
                        acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
                    }
                    float o0 = simd_sum(acc0);
                    float o1 = simd_sum(acc1);
                    if (lane == 0u) {
                        y_ptr[row0] = o0;
                        y_ptr[row0 + 1u] = o1;
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // PLE-2: 4 TGs (one per stream) -> norm_key, norm_query, gate, gated, norm_conv, dilated conv1d, add to hidden_hc
            if (tgid < 4u) {
                const uint s = tgid;
                const uint sbase = s * Q4_H;

                float4 k0[Q4_H_PASSES], k1[Q4_H_PASSES], q0[Q4_H_PASSES], q1[Q4_H_PASSES];
                float ksq_l = 0.0f, qsq_l = 0.0f;
                #pragma unroll
                for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                    const uint off = p * 2048u + tid * 8u;
                    if (off < Q4_H) {
                        const uint base = sbase + off;
                        device const coherent(device) float4* kp = (device const coherent(device) float4*)(sc.ple_key_raw + base);
                        device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.hidden_hc + base);
                        k0[p] = kp[0]; k1[p] = kp[1];
                        q0[p] = qp[0]; q1[p] = qp[1];
                        ksq_l += dot(k0[p], k0[p]) + dot(k1[p], k1[p]);
                        qsq_l += dot(q0[p], q0[p]) + dot(q1[p], q1[p]);
                    }
                }
                float ksq = simd_sum(ksq_l);
                float qsq = simd_sum(qsq_l);
                if (lane == 0u) { s_aux[sg] = ksq; s_gsum[sg] = qsq; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tk = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    float tq = simd_sum((lane < 8u) ? s_gsum[lane] : 0.0f);
                    if (lane == 0u) {
                        s_gsum[8] = rsqrt(tk / float(Q4_H) + args.eps);
                        s_gsum[9] = rsqrt(tq / float(Q4_H) + args.eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float inv_k = s_gsum[8];
                float inv_q = s_gsum[9];
                float dp_l = 0.0f;
                #pragma unroll
                for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                    const uint off = p * 2048u + tid * 8u;
                    if (off < Q4_H) {
                        const uint base = sbase + off;
                        device const float4* nkp = (device const float4*)(L.ple_norm_key + base);
                        device const float4* nqp = (device const float4*)(L.ple_norm_qry + base);
                        float4 kn0 = k0[p] * inv_k * nkp[0], kn1 = k1[p] * inv_k * nkp[1];
                        float4 qn0 = q0[p] * inv_q * nqp[0], qn1 = q1[p] * inv_q * nqp[1];
                        dp_l += dot(kn0, qn0) + dot(kn1, qn1);
                    }
                }
                float dp = simd_sum(dp_l);
                if (lane == 0u) s_aux[sg] = dp;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float td = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) {
                        float g_raw = td * rsqrt(float(Q4_H));
                        float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
                        float g_sq = sqrt(max(fabs(g_raw), 1e-6f)) * sgn;
                        s_gsum[10] = sigmoid_f(g_sq);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float gate_val = s_gsum[10];
                float4 g0[Q4_H_PASSES], g1[Q4_H_PASSES];
                float gsq_l = 0.0f;
                #pragma unroll
                for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                    const uint off = p * 2048u + tid * 8u;
                    if (off < Q4_H) {
                        device const coherent(device) float4* vp = (device const coherent(device) float4*)(sc.ple_val + off);
                        g0[p] = vp[0] * gate_val;
                        g1[p] = vp[1] * gate_val;
                        gsq_l += dot(g0[p], g0[p]) + dot(g1[p], g1[p]);
                    }
                }
                float gsq = simd_sum(gsq_l);
                if (lane == 0u) s_aux[sg] = gsq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tg = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_gsum[11] = rsqrt(tg / float(Q4_H) + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float inv_c = s_gsum[11];
                const uint r0 = args.pos % 9u;
                const uint r1 = (args.pos + 3u) % 9u;
                const uint r2 = (args.pos + 6u) % 9u;

                #pragma unroll
                for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                    const uint off = p * 2048u + tid * 8u;
                    if (off < Q4_H) {
                        const uint base = sbase + off;
                        device const float4* ncp = (device const float4*)(L.ple_norm_conv + base);
                        float4 c0 = g0[p] * inv_c * ncp[0];
                        float4 c1 = g1[p] * inv_c * ncp[1];
                        float g_arr[8] = { g0[p].x, g0[p].y, g0[p].z, g0[p].w, g1[p].x, g1[p].y, g1[p].z, g1[p].w };
                        float c_arr[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            const uint ch = base + i;
                            device coherent(device) float* hist = L.ple_conv_state + (ulong)ch * 9ul;
                            device const float* cw = L.ple_conv_w + (ulong)ch * 4ul;
                            float cin = c_arr[i];
                            float cv = silu_f(fma(hist[r0], cw[0], fma(hist[r1], cw[1], fma(hist[r2], cw[2], cin * cw[3]))));
                            hist[r0] = cin;
                            sc.hidden_hc[ch] += g_arr[i] + cv;
                        }
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        // --------------------------------------------------------------------
        // SINGLE INLINE HYPER-CONNECTION (attn_hc / mlp_hc / final_hc) -> ZERO ABI SPILLS!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 2u) != 0u) {
            device const float* hc_norm   = is_final ? sc.final_hc_norm : (is_mlp ? L.mlp_hc_norm : L.attn_hc_norm);
            device const uchar* hc_down_p = is_final ? sc.final_hc_down : (is_mlp ? L.mlp_hc_down : L.attn_hc_down);
            device const uchar* hc_up_p   = is_final ? sc.final_hc_up   : (is_mlp ? L.mlp_hc_up   : L.attn_hc_up);
            const uint out_rows = is_final ? Q4_HC_LR : Q4_HC_DOWN_OUT;

            const uint my_stream = tgid & 3u;
            const uint stream_tg = tgid >> 2;
            const uint stream_tgs = num_tgs >> 2;
            {
                const uint sub = tid & 7u;
                float4 v0[Q4_H_PASSES], v1[Q4_H_PASSES];
                float s_sq_l = 0.0f;
                #pragma unroll
                for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                    const uint g = p * 32u + (tid >> 3);
                    if (g < Q4_H_G) {
                        const uint off = g * 64u + sub * 8u;
                        const uint base = my_stream * Q4_H + off;
                        device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden_hc + base);
                        v0[p] = xp[0]; v1[p] = xp[1];
                        s_sq_l += dot(v0[p], v0[p]) + dot(v1[p], v1[p]);
                    }
                }
                float s_sq = simd_sum(s_sq_l);
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_aux[0] = rsqrt(tot / float(Q4_H) + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float inv_rms = s_aux[0];
                #pragma unroll
                for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                    const uint g = p * 32u + (tid >> 3);
                    if (g < Q4_H_G) {
                        const uint off = g * 64u + sub * 8u;
                        const uint base = my_stream * Q4_H + off;
                        device const float4* wp = (device const float4*)(hc_norm + base);
                        float4 n0 = v0[p] * inv_rms * wp[0];
                        float4 n1 = v1[p] * inv_rms * wp[1];

                        if (stream_tg == 0u) {
                            ((device coherent(device) float4*)(sc.hc_normed + base))[0] = n0;
                            ((device coherent(device) float4*)(sc.hc_normed + base))[1] = n1;
                        }
#if Q4_NE_BITS == 8u
                        ((threadgroup float4*)(s_buf + off))[0] = n0;
                        ((threadgroup float4*)(s_buf + off))[1] = n1;
#else
                        ((threadgroup float4*)(s_buf + off))[0] = n0 * INV_NIB_POW;
                        ((threadgroup float4*)(s_buf + off))[1] = n1 * INV_NIB_POW;
#endif
                        float4 s4 = n0 + n1;
                        float gp = (s4.x + s4.y) + (s4.z + s4.w);
                        gp += simd_shuffle_xor(gp, 1);
                        gp += simd_shuffle_xor(gp, 2);
                        gp += simd_shuffle_xor(gp, 4);
                        if (sub == 0u) s_gsum[g] = gp;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const uint my_hw = (stream_tg * 8u + sg) * 2u + half_warp;
                const uint my_total_hws = (stream_tgs * 8u) * 2u;

                for (uint row = my_hw; row < out_rows; row += my_total_hws) {
                    device const uchar* p = hc_down_p + (ulong)row * ((ulong)Q4_HC_G * Q4_NE_GB);
                    float acc = 0.0f;
                    for (uint g_local = hlane; g_local < Q4_H_G; g_local += 16u) {
                        const uint g_global = my_stream * Q4_H_G + g_local;
                        const uint w_off = Q4_HC_SB + g_global * Q4_NE_WS;
                        threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g_local * 64u);
#if Q4_NE_BITS == 8u
                        float d = q8_dot_group_f4(p + w_off, xp);
#else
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
#endif
                        bfloat2 sb = ((device const bfloat2*)p)[g_global];
                        acc += fma(float(sb.x), d, float(sb.y) * s_gsum[g_local]);
                    }
                    acc += simd_shuffle_xor(acc, 8);
                    acc += simd_shuffle_xor(acc, 4);
                    acc += simd_shuffle_xor(acc, 2);
                    acc += simd_shuffle_xor(acc, 1);
                    if (hlane == 0u) sc.hc_down_out[my_stream * Q4_HC_DOWN_OUT + row] = acc;
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            {
                const uint lr_passes = (Q4_HC_LR + 255u) / 256u;
                for (uint pass = 0u; pass < lr_passes; ++pass) {
                    const uint c = pass * 256u + tid;
                    float wv = 0.0f;
                    if (c < Q4_HC_LR) {
                        float d_tot = sc.hc_down_out[c]
                                    + sc.hc_down_out[Q4_HC_DOWN_OUT + c]
                                    + sc.hc_down_out[2u * Q4_HC_DOWN_OUT + c]
                                    + sc.hc_down_out[3u * Q4_HC_DOWN_OUT + c];
                        wv = silu_f(d_tot * 0.25f);
#if Q4_NE_BITS == 8u
                        s_buf[c] = wv;
#else
                        float scale_pow = (c & 3u) == 0u ? 1.0f : ((c & 3u) == 1u ? (1.0f / 16.0f) : ((c & 3u) == 2u ? (1.0f / 256.0f) : (1.0f / 4096.0f)));
                        s_buf[c] = wv * scale_pow;
#endif
                    }
                    float s32 = simd_sum(wv);
                    if (lane == 0u) s_aux[sg] = s32;
                    if (pass == 0u && out_rows == Q4_HC_DOWN_OUT && tgid == 0u && tid < 4u) {
                        float inj_raw = sc.hc_down_out[Q4_HC_LR + tid]
                                      + sc.hc_down_out[Q4_HC_DOWN_OUT + Q4_HC_LR + tid]
                                      + sc.hc_down_out[2u * Q4_HC_DOWN_OUT + Q4_HC_LR + tid]
                                      + sc.hc_down_out[3u * Q4_HC_DOWN_OUT + Q4_HC_LR + tid];
                        sc.hc_inject[tid] = 2.0f * sigmoid_f(inj_raw * 0.25f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 4u && (pass * 4u + tid) < Q4_HC_LR_G) {
                        s_gsum[pass * 4u + tid] = s_aux[tid * 2u] + s_aux[tid * 2u + 1u];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                int tap_slot = -1;
                if (!is_final && !is_mlp) {
                    #pragma unroll
                    for (uint ti = 0u; ti < 5u; ++ti) {
                        if (args.df_tap_layers[ti] == layer) tap_slot = int(ti);
                    }
                }
#if Q4_HC_LR_G <= 4u
                const uint sub = lane >> 2;
                const uint g = lane & 3u;
                const float sum_w = (g < Q4_HC_LR_G) ? s_gsum[g] : 0.0f;
                threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64u);
                const uint w_off = Q4_HC_LR_SB + g * Q4_NE_WS;

                for (uint j_base = global_sg * 8u; j_base < Q4_H; j_base += total_sgs * 8u) {
                    const uint j = j_base + sub;
                    float mixed_acc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const uint row = s * Q4_H + j;
                        device const uchar* p = hc_up_p + (ulong)row * ((ulong)Q4_HC_LR_G * Q4_NE_GB);
                        float v = 0.0f;
                        if (g < Q4_HC_LR_G) {
#if Q4_NE_BITS == 8u
                            float d = q8_dot_group_f4(p + w_off, xp);
#else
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
#endif
                            bfloat2 sb = ((device const bfloat2*)p)[g];
                            v = fma(float(sb.x), d, float(sb.y) * sum_w);
                        }
                        v += simd_shuffle_xor(v, 2);
                        v += simd_shuffle_xor(v, 1);
                        if (g == 0u) {
                            mixed_acc += sigmoid_f(v) * sc.hc_normed[row];
                        }
                    }
                    if (g == 0u) {
                        const float xv = mixed_acc * 0.25f;
                        sc.x_in[j] = xv;
                        if (tap_slot >= 0) {
                            sc.df_taps[(ulong)tap_slot * (ulong)Q4_H + j] = xv;
                        }
                    }
                }
#else
                const uint sub = lane >> 3;
                const uint g = lane & 7u;
                const float sum_w = (g < Q4_HC_LR_G) ? s_gsum[g] : 0.0f;
                threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64u);
                const uint w_off = Q4_HC_LR_SB + g * Q4_NE_WS;

                for (uint j_base = global_sg * 4u; j_base < Q4_H; j_base += total_sgs * 4u) {
                    const uint j = j_base + sub;
                    float mixed_acc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const uint row = s * Q4_H + j;
                        device const uchar* p = hc_up_p + (ulong)row * ((ulong)Q4_HC_LR_G * Q4_NE_GB);
                        float v = 0.0f;
                        if (g < Q4_HC_LR_G) {
#if Q4_NE_BITS == 8u
                            float d = q8_dot_group_f4(p + w_off, xp);
#else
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
#endif
                            bfloat2 sb = ((device const bfloat2*)p)[g];
                            v = fma(float(sb.x), d, float(sb.y) * sum_w);
                        }
                        v += simd_shuffle_xor(v, 4);
                        v += simd_shuffle_xor(v, 2);
                        v += simd_shuffle_xor(v, 1);
                        if (g == 0u) {
                            mixed_acc += sigmoid_f(v) * sc.hc_normed[row];
                        }
                    }
                    if (g == 0u) {
                        const float xv = mixed_acc * 0.25f;
                        sc.x_in[j] = xv;
                        if (tap_slot >= 0) {
                            sc.df_taps[(ulong)tap_slot * (ulong)Q4_H + j] = xv;
                        }
                    }
                }
#endif
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        if (is_final) break;

        if (!is_mlp) {
        // --------------------------------------------------------------------
        // STAGE A: Load sc.x_in[Q4_H] -> s_buf + Fused Input Projections!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 4u) != 0u) {
        {
            const uint sub = tid & 7u;
            for (uint g = tid >> 3; g < Q4_H_G; g += 32u) {
                const uint off = g * 64u + sub * 8u;
                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + off);
                float4 n0 = xp[0], n1 = xp[1];
#if Q4_NE_BITS == 8u
                ((threadgroup float4*)(s_buf + off))[0] = n0;
                ((threadgroup float4*)(s_buf + off))[1] = n1;
#else
                ((threadgroup float4*)(s_buf + off))[0] = n0 * INV_NIB_POW;
                ((threadgroup float4*)(s_buf + off))[1] = n1 * INV_NIB_POW;
#endif
                float4 s4 = n0 + n1;
                float gp = (s4.x + s4.y) + (s4.z + s4.w);
                gp += simd_shuffle_xor(gp, 1);
                gp += simd_shuffle_xor(gp, 2);
                gp += simd_shuffle_xor(gp, 4);
                if (sub == 0u) s_gsum[g] = gp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint total_pairs = L.is_linear
                ? ((Q4_DN_QKV_DIM + Q4_DN_VDIM) / 2u)
                : ((Q4_FA_QRAW_DIM + 1664u) / 2u);
            for (uint pair = global_sg; pair < total_pairs; pair += total_sgs) {
                const uint flat = pair * 2u;
                device const uchar* p_base;
                device coherent(device) float* y_ptr;
                uint row0;

                if (L.is_linear) {
                    if (flat < Q4_DN_QKV_DIM) {
                        p_base = L.in0_p; y_ptr = sc.qkv; row0 = flat;
                    } else {
                        p_base = L.in1_p; y_ptr = sc.z; row0 = flat - Q4_DN_QKV_DIM;
                    }
                } else {
                    if (flat < Q4_FA_QRAW_DIM) {
                        p_base = L.in0_p; y_ptr = sc.qkv; row0 = flat;
                    } else if (flat < Q4_FA_QRAW_DIM + 512u) {
                        p_base = L.in1_p; y_ptr = sc.k_tmp; row0 = flat - Q4_FA_QRAW_DIM;
                    } else if (flat < Q4_FA_QRAW_DIM + 1024u) {
                        p_base = L.in2_p; y_ptr = sc.v_tmp; row0 = flat - (Q4_FA_QRAW_DIM + 512u);
                    } else {
                        p_base = L.in3_p; y_ptr = sc.idx_qk; row0 = flat - (Q4_FA_QRAW_DIM + 1024u);
                    }
                }

                device const uchar* p0 = p_base + (ulong)row0 * ((ulong)Q4_H_G * Q4_NE_GB);
                device const uchar* p1 = p0 + ((ulong)Q4_H_G * Q4_NE_GB);
                float acc0 = 0.0f, acc1 = 0.0f;
                for (uint g = lane; g < Q4_H_G; g += 32u) {
                    const float sum_x = s_gsum[g];
                    threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64u);
                    const uint w_off = Q4_H_SB + g * Q4_NE_WS;
#if Q4_NE_BITS == 8u
                    float d0 = q8_dot_group_f4(p0 + w_off, xp);
                    float d1 = q8_dot_group_f4(p1 + w_off, xp);
#else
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
#endif
                    bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                    bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                    acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
                    acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
                }
                float o0 = simd_sum(acc0);
                float o1 = simd_sum(acc1);
                if (lane == 0u) {
                    y_ptr[row0] = o0;
                    y_ptr[row0 + 1u] = o1;
                }
            }

            // Linear attention: 100% COALESCED FP16 in_proj_a (Q4_DN_NV rows) + in_proj_b (Q4_DN_NV rows) from TG SRAM!
            if (L.is_linear) {
#if Q4_NE_BITS != 8u
                const float4 NIB_POW = float4(1.0f, 16.0f, 256.0f, 4096.0f);
#endif
                threadgroup const float4* xs = (threadgroup const float4*)s_buf;
                for (uint r = global_sg; r < Q4_DN_AB_DIM; r += total_sgs) {
                    const bool is_b = (r >= Q4_DN_NV);
                    const uint row = is_b ? (r - Q4_DN_NV) : r;
                    device const half4* wp = (device const half4*)((is_b ? L.in3_p : L.in2_p) + (ulong)row * (ulong)(Q4_H * 2u));
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint j = lane; j < Q4_H_V4; j += 32u) {
#if Q4_NE_BITS == 8u
                        acc += dot(float4(wp[j]), xs[j]);
#else
                        acc += dot(float4(wp[j]) * NIB_POW, xs[j]);
#endif
                    }
                    float res = simd_sum(acc);
                    if (lane == 0u) {
                        if (is_b) sc.b_in[row] = res;
                        else      sc.a_in[row] = res;
                    }
                }
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        // --------------------------------------------------------------------
        // STAGE B: Dual-Die Gated DeltaNet (sigmoid output gate!) OR Full GQA + QSA
        // --------------------------------------------------------------------
        if ((args.stage_mask & 8u) != 0u) {
        if (L.is_linear) {
            const uint dn_slots = 2u * Q4_DN_NV;
            const uint slot_start = (num_tgs >= dn_slots && half_grid >= Q4_DN_NV)
                ? ((tgid < Q4_DN_NV) ? tgid : ((tgid >= half_grid && tgid < half_grid + Q4_DN_NV) ? (Q4_DN_NV + (tgid - half_grid)) : dn_slots))
                : tgid;
            const uint slot_step = (num_tgs >= dn_slots && half_grid >= Q4_DN_NV) ? dn_slots : num_tgs;
            for (uint slot = slot_start; slot < dn_slots; slot += slot_step) {
                const uint hv = slot >> 1;
                const uint dv_half = slot & 1u;
                const uint dv_base = dv_half * 64u;
                const uint hk = hv / Q4_DN_K_RATIO;

                threadgroup float* q_s = s_buf;
                threadgroup float* k_s = s_buf + 128;
                threadgroup float* v_s = s_buf + 256;
                threadgroup float* out_s = s_buf + 320;

                device coherent(device) float* conv_state = (device coherent(device) float*)L.state0;
                device coherent(device) float* s_state    = (device coherent(device) float*)L.state1;

                const uint s0 = args.pos & 3u;
                const uint s1 = (args.pos + 1u) & 3u;
                const uint s2 = (args.pos + 2u) & 3u;
                const uint s_write = (args.pos + 3u) & 3u;

                if (tid < 128u) {
                    const uint q_idx = hk * 128u + tid;
                    const uint k_idx = 2048u + hk * 128u + tid;

                    device coherent(device) float* q_hist = conv_state + q_idx * 4u;
                    device const float* qw = L.aux0 + q_idx * 4u;
                    float q_new = sc.qkv[q_idx];
                    q_s[tid] = silu_f(fma(q_hist[s0], qw[0], fma(q_hist[s1], qw[1], fma(q_hist[s2], qw[2], q_new * qw[3]))));

                    device coherent(device) float* k_hist = conv_state + k_idx * 4u;
                    device const float* kw = L.aux0 + k_idx * 4u;
                    float k_new = sc.qkv[k_idx];
                    k_s[tid] = silu_f(fma(k_hist[s0], kw[0], fma(k_hist[s1], kw[1], fma(k_hist[s2], kw[2], k_new * kw[3]))));

                    if (dv_half == 0u && (hv % Q4_DN_K_RATIO) == 0u) {
                        q_hist[s_write] = q_new;
                        k_hist[s_write] = k_new;
                    }
                }
                if (tid < 64u) {
                    const uint v_idx = 4096u + hv * 128u + dv_base + tid;
                    device coherent(device) float* v_hist = conv_state + v_idx * 4u;
                    device const float* vw = L.aux0 + v_idx * 4u;
                    float v_new = sc.qkv[v_idx];
                    v_s[tid] = silu_f(fma(v_hist[s0], vw[0], fma(v_hist[s1], vw[1], fma(v_hist[s2], vw[2], v_new * vw[3]))));
                    v_hist[s_write] = v_new;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg < 4u) {
                    float qsq = simd_sum(q_s[tid] * q_s[tid]);
                    float ksq = simd_sum(k_s[tid] * k_s[tid]);
                    if (lane == 0u) { s_aux[sg] = qsq; s_aux[sg + 4u] = ksq; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float tq = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                    float tk = (s_aux[4] + s_aux[5]) + (s_aux[6] + s_aux[7]);
                    s_aux[0] = rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
                    s_aux[1] = rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    q_s[tid] *= s_aux[0];
                    k_s[tid] *= s_aux[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float g = exp(-exp(L.aux1[hv]) * softplus_f(sc.a_in[hv] + L.aux2[hv]));
                const float beta = sigmoid_f(sc.b_in[hv]);
                const float4 q4 = ((threadgroup const float4*)q_s)[lane];
                const float4 k4 = ((threadgroup const float4*)k_s)[lane];
                device coherent(device) float4* S_head = (device coherent(device) float4*)(s_state + (ulong)hv * (128ul * 128ul));

                for (uint dl = sg; dl < 64u; dl += 8u) {
                    const uint dv = dv_base + dl;
                    device coherent(device) float4* S_row = S_head + dv * 32u;
                    float4 sv = S_row[lane] * g;
                    float kv_mem = simd_sum(dot(sv, k4));
                    float delta = (v_s[dl] - kv_mem) * beta;
                    sv = fma(k4, float4(delta), sv);
                    S_row[lane] = sv;
                    float o_val = simd_sum(dot(sv, q4));
                    if (lane == 0u) out_s[dl] = o_val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg < 2u) {
                    const uint d = dv_base + tid;
                    const uint idx = hv * 128u + d;
                    float ov = out_s[tid];
                    float sq32 = simd_sum(ov * ov);
                    if (lane == 0u) s_aux[sg] = sq32;
#if Q4_OUTPUT_GATE_SIGMOID
                    float gate_act = sigmoid_f(sc.z[idx]);
#else
                    float gate_act = silu_f(sc.z[idx]);
#endif
                    sc.head_out[idx] = ov * L.aux3[d] * gate_act;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    sc.head_sq4[hv * 2u + dv_half] = s_aux[0] + s_aux[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        } else {
            device coherent(device) half* k_cache     = (device coherent(device) half*)L.state0;
            device coherent(device) half* v_cache     = (device coherent(device) half*)L.state1;
            device const ulong* idx_raw_pages = (device const ulong*)L.state2;
            device const ulong* idx_blk_pages = (device const ulong*)L.state3;
            const uint seq_len = args.pos + 1u;

            // Stage B1: Q/K norm + RoPE(64) + KV cache write (work 0..Q4_FA_PREP_N-1) + QSA indexer cache/Q
            for (uint work = tgid; work < Q4_FA_PREP_N + 2u; work += num_tgs) {
            if (work < Q4_FA_PREP_N) {
                const bool is_q = (work < Q4_FA_NH);
                const uint h = is_q ? work : (work - Q4_FA_NH);
                float v = is_q ? sc.qkv[h * 512u + tid] : sc.k_tmp[h * 256u + tid];
                float s_sq = simd_sum(v * v);
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_aux[0] = rsqrt(tot / 256.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float nw = is_q ? L.aux0[tid] : L.aux1[tid];
                s_buf[tid] = v * s_aux[0] * nw;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float out_v = s_buf[tid];
                const float rope_pos = float(int(args.pos) + int(args._pad4));
                if (tid < Q4_ROPE_HALF) {
                    float ang = rope_pos * Q4_ROPE_INV_FREQ[tid];
                    out_v = s_buf[tid] * cos(ang) - s_buf[tid + Q4_ROPE_HALF] * sin(ang);
                } else if (tid < Q4_ROTARY_DIM) {
                    uint idx = tid - Q4_ROPE_HALF;
                    float ang = rope_pos * Q4_ROPE_INV_FREQ[idx];
                    out_v = s_buf[tid] * cos(ang) + s_buf[idx] * sin(ang);
                }
                if (is_q) {
                    sc.q_rope[h * 256u + tid] = out_v;
                } else {
                    const uint p_idx = args.pos >> 8;
                    const uint t_in = args.pos & 255u;
                    device coherent(device) uchar* kp_raw = (device coherent(device) uchar*)(((device const ulong*)k_cache)[p_idx]);
                    device coherent(device) uchar* vp_raw = (device coherent(device) uchar*)(((device const ulong*)v_cache)[p_idx]);
                    const ulong coff = ((ulong)h * 256ul + (ulong)t_in) * 256ul + (ulong)tid;
                    const float kv_v = sc.v_tmp[h * 256u + tid];
#if Q4_KV_Q4
                    float k_min = clamp(simd_min(out_v), -65000.0f, 65000.0f);
                    float k_max = clamp(simd_max(out_v), -65000.0f, 65000.0f);
                    float v_min = clamp(simd_min(kv_v), -65000.0f, 65000.0f);
                    float v_max = clamp(simd_max(kv_v), -65000.0f, 65000.0f);
                    half k_sc_h = half((k_max - k_min > 1e-12f) ? ((k_max - k_min) * (1.0f / 15.0f)) : 0.0f);
                    half k_mn_h = half(k_min);
                    half v_sc_h = half((v_max - v_min > 1e-12f) ? ((v_max - v_min) * (1.0f / 15.0f)) : 0.0f);
                    half v_mn_h = half(v_min);
                    float k_inv = (float(k_sc_h) > 1e-12f) ? (1.0f / float(k_sc_h)) : 0.0f;
                    float v_inv = (float(v_sc_h) > 1e-12f) ? (1.0f / float(v_sc_h)) : 0.0f;
                    uint k_q = (uint)rint(clamp((out_v - float(k_mn_h)) * k_inv, 0.0f, 15.0f));
                    uint v_q = (uint)rint(clamp((kv_v - float(v_mn_h)) * v_inv, 0.0f, 15.0f));
                    uint k_q_hi = simd_shuffle_xor(k_q, 1u);
                    uint v_q_hi = simd_shuffle_xor(v_q, 1u);
                    if ((tid & 1u) == 0u) {
                        const ulong boff = ((ulong)h * 256ul + (ulong)t_in) * 128ul + (ulong)(tid >> 1);
                        kp_raw[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                        vp_raw[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
                    }
                    if (lane == 0u) {
                        const ulong soff = ((ulong)h * 256ul + (ulong)t_in) * 8ul + (ulong)sg;
                        ((device coherent(device) half2*)(kp_raw + 65536ul))[soff] = half2(k_sc_h, k_mn_h);
                        ((device coherent(device) half2*)(vp_raw + 65536ul))[soff] = half2(v_sc_h, v_mn_h);
                    }
#elif Q4_KV_INT8
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float k_am = simd_max(abs(out_v));
                    float v_am = simd_max(abs(kv_v));
                    if (lane == 0u) { s_aux[sg] = k_am; s_buf[sg] = v_am; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint grp = tid >> 6;
                    float k_max = max(s_aux[grp * 2u], s_aux[grp * 2u + 1u]);
                    float v_max = max(s_buf[grp * 2u], s_buf[grp * 2u + 1u]);
                    float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                    float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                    ((device coherent(device) char*)kp_raw)[coff] = (char)rint(clamp(out_v * k_inv, -127.0f, 127.0f));
                    ((device coherent(device) char*)vp_raw)[coff] = (char)rint(clamp(kv_v * v_inv, -127.0f, 127.0f));
                    if ((tid & 63u) == 0u) {
                        const ulong soff = ((ulong)h * 256ul + (ulong)t_in) * 4ul + (ulong)grp;
                        ((device coherent(device) float*)(kp_raw + 131072ul))[soff] = k_max * (1.0f / 127.0f);
                        ((device coherent(device) float*)(vp_raw + 131072ul))[soff] = v_max * (1.0f / 127.0f);
                    }
#else
                    ((device coherent(device) half*)kp_raw)[coff] = half(out_v);
                    ((device coherent(device) half*)vp_raw)[coff] = half(kv_v);
#endif
                }
            } else if (work == Q4_FA_PREP_N) {
                // QSA indexer raw_k store + pooled block_k on every 4th token (256-token paged!)
                device coherent(device) half* raw_p = (device coherent(device) half*)idx_raw_pages[args.pos >> 8];
                const uint t_in = args.pos & 255u;
                if (tid < 128u) {
                    float rk = sc.idx_qk[512u + tid];
                    raw_p[(ulong)t_in * 128ul + (ulong)tid] = half(rk);
                    if ((seq_len % Q4_IDX_COMPRESS) == 0u) {
                        ulong b0 = (ulong)(t_in & ~3u) * 128ul + (ulong)tid;
                        float pooled = 0.25f * (float(raw_p[b0])
                                              + float(raw_p[b0 + 128ul])
                                              + float(raw_p[b0 + 256ul])
                                              + rk);
                        float psq = simd_sum(pooled * pooled);
                        if (lane == 0u) s_aux[sg] = psq;
                        s_buf[tid] = pooled;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if ((seq_len % Q4_IDX_COMPRESS) == 0u) {
                    if (tid == 0u) {
                        float tot = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                        s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 128u) {
                        s_buf[tid] = s_buf[tid] * s_aux[0] * L.aux3[tid];
                    }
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
                        device coherent(device) half* blk_p = (device coherent(device) half*)idx_blk_pages[blk >> 6];
                        blk_p[(ulong)(blk & 63u) * 128ul + (ulong)tid] = half(ov);
                    }
                }
            } else if (work == Q4_FA_PREP_N + 1u && seq_len > Q4_IDX_BUDGET) {
                // QSA indexer Q norm + RoPE (4 heads x 128 dims)
                for (uint h = 0u; h < 4u; ++h) {
                    float qv = (tid < 128u) ? sc.idx_qk[h * 128u + tid] : 0.0f;
                    if (tid < 128u) {
                        float qsq = simd_sum(qv * qv);
                        if (lane == 0u) s_aux[sg] = qsq;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        float tot = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                        s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 128u) {
                        s_buf[tid] = qv * s_aux[0] * L.aux2[tid];
                    }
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
                        sc.idx_q_rope[h * 128u + tid] = ov;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // Optional QSA block scoring + top-512 selection when seq_len > 2048
            const bool use_qsa = (seq_len > Q4_IDX_BUDGET);
            // Candidates = complete history blocks BEFORE the block holding the current token (pos = seq_len - 1).
            // That block is always visited as the local block (1..4 tokens), exactly like prefill, so the token
            // never loses attention to itself / its block on every 4th position (seq_len % 4 == 0).
            const uint n_blocks = (seq_len - 1u) / Q4_IDX_COMPRESS;
            if (use_qsa) {
                // Score all complete blocks across all SGs (256-token paged!)
                const float inv_sq = rsqrt(128.0f);
                for (uint b = global_sg; b < n_blocks; b += total_sgs) {
                    device const coherent(device) half* bp = (device const coherent(device) half*)idx_blk_pages[b >> 6];
                    device const coherent(device) half4* kb = (device const coherent(device) half4*)(bp + (ulong)(b & 63u) * 128ul);
                    float4 k4 = float4(kb[lane]);
                    float sum_h = 0.0f;
                    #pragma unroll
                    for (uint h = 0u; h < 4u; ++h) {
                        float4 q4 = ((device const coherent(device) float4*)(sc.idx_q_rope + h * 128u))[lane];
                        float dp = simd_sum(dot(q4, k4));
                        sum_h += max(dp, 0.0f);
                    }
                    if (lane == 0u) sc.qsa_scores[b] = sum_h * inv_sq;
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);

                // Select top-512 block indices via O(N) 4-pass radix select (tgid == 0, reuses s_buf -> 0 extra TG-SRAM!)
                if (tgid == 0u) {
                    q4_radix_topk512_tg(sc.qsa_scores, n_blocks, sc.qsa_blocks, (threadgroup uint*)s_buf, tid, sg, lane);
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);
            }

            // Stage B2: Dual-Die GQA Decode + Sigmoid Gate -> attn_half[Q4_FA_Q_DIM] + attn_gsum[Q4_FA_OUT_G]
            const uint fa_half = Q4_FA_NH / 2u;
            const uint fa_start = (num_tgs >= Q4_FA_NH && half_grid >= fa_half)
                ? ((tgid < fa_half) ? tgid : ((tgid >= half_grid && tgid < half_grid + fa_half) ? (fa_half + (tgid - half_grid)) : Q4_FA_NH))
                : tgid;
            const uint fa_step = (num_tgs >= Q4_FA_NH && half_grid >= fa_half) ? Q4_FA_NH : num_tgs;
            for (uint hq = fa_start; hq < Q4_FA_NH; hq += fa_step) {
                const uint hkv = hq / Q4_FA_GQA;
                const float scale = 0.0625f;

                device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.q_rope + hq * 256u + lane * 8u);
                const float4 q0 = qp[0], q1 = qp[1];

                float m_local = -INFINITY;
                float l_local = 0.0f;
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                device const ulong* k_pages = (device const ulong*)k_cache;
                device const ulong* v_pages = (device const ulong*)v_cache;

                if (!use_qsa) {
                    for (uint t = sg; t < seq_len; t += 8u) {
                        const uint p_idx = t >> 8;
                        const uint t_in = t & 255u;
                        device const coherent(device) uchar* kp_raw = (device const coherent(device) uchar*)k_pages[p_idx];
                        device const coherent(device) uchar* vp_raw = (device const coherent(device) uchar*)v_pages[p_idx];
                        const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
                        const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
                        const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
                        uchar4 kpk = ((device const coherent(device) uchar4*)kp_raw)[voff];
                        uchar4 vpk = ((device const coherent(device) uchar4*)vp_raw)[voff];
                        half2 ksm = ((device const coherent(device) half2*)(kp_raw + 65536ul))[soff];
                        half2 vsm = ((device const coherent(device) half2*)(vp_raw + 65536ul))[soff];
                        float4 k0, k1, v0, v1;
                        q4_kv_unpack_pair(kpk, ksm, k0, k1);
                        q4_kv_unpack_pair(vpk, vsm, v0, v1);
                        float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
                        float m_new = max(m_local, score);
                        float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                        float p = exp(score - m_new);
                        l_local = l_local * alpha + p;
                        a0 = a0 * alpha + v0 * p;
                        a1 = a1 * alpha + v1 * p;
                        m_local = m_new;
#elif Q4_KV_INT8
                        device const coherent(device) char4* kp = (device const coherent(device) char4*)((device const coherent(device) char*)kp_raw + toff);
                        device const coherent(device) char4* vp = (device const coherent(device) char4*)((device const coherent(device) char*)vp_raw + toff);
                        const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
                        float k_sc = ((device const coherent(device) float*)(kp_raw + 131072ul))[soff];
                        float v_sc = ((device const coherent(device) float*)(vp_raw + 131072ul))[soff];
                        float score = simd_sum((dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]))) * k_sc) * scale;
                        float m_new = max(m_local, score);
                        float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                        float p = exp(score - m_new);
                        l_local = l_local * alpha + p;
                        float pv = p * v_sc;
                        a0 = a0 * alpha + float4(vp[0]) * pv;
                        a1 = a1 * alpha + float4(vp[1]) * pv;
                        m_local = m_new;
#else
                        device const coherent(device) half4* kp = (device const coherent(device) half4*)((device const coherent(device) half*)kp_raw + toff);
                        device const coherent(device) half4* vp = (device const coherent(device) half4*)((device const coherent(device) half*)vp_raw + toff);
                        float score = simd_sum(dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]))) * scale;
                        float m_new = max(m_local, score);
                        float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                        float p = exp(score - m_new);
                        l_local = l_local * alpha + p;
                        a0 = a0 * alpha + float4(vp[0]) * p;
                        a1 = a1 * alpha + float4(vp[1]) * p;
                        m_local = m_new;
#endif
                    }
                } else {
                    const uint total_sel = (Q4_IDX_TOPK + 1u) * Q4_IDX_COMPRESS;
                    for (uint idx = sg; idx < total_sel; idx += 8u) {
                        const uint b_slot = idx / Q4_IDX_COMPRESS;
                        const uint b_off = idx % Q4_IDX_COMPRESS;
                        const uint blk_id = (b_slot < Q4_IDX_TOPK) ? sc.qsa_blocks[b_slot] : n_blocks;
                        const uint t = blk_id * Q4_IDX_COMPRESS + b_off;
                        if (t >= seq_len) continue;
                        const uint p_idx = t >> 8;
                        const uint t_in = t & 255u;
                        device const coherent(device) uchar* kp_raw = (device const coherent(device) uchar*)k_pages[p_idx];
                        device const coherent(device) uchar* vp_raw = (device const coherent(device) uchar*)v_pages[p_idx];
                        const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
                        const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
                        const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
                        uchar4 kpk = ((device const coherent(device) uchar4*)kp_raw)[voff];
                        uchar4 vpk = ((device const coherent(device) uchar4*)vp_raw)[voff];
                        half2 ksm = ((device const coherent(device) half2*)(kp_raw + 65536ul))[soff];
                        half2 vsm = ((device const coherent(device) half2*)(vp_raw + 65536ul))[soff];
                        float4 k0, k1, v0, v1;
                        q4_kv_unpack_pair(kpk, ksm, k0, k1);
                        q4_kv_unpack_pair(vpk, vsm, v0, v1);
                        float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
                        float m_new = max(m_local, score);
                        float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                        float p = exp(score - m_new);
                        l_local = l_local * alpha + p;
                        a0 = a0 * alpha + v0 * p;
                        a1 = a1 * alpha + v1 * p;
                        m_local = m_new;
#elif Q4_KV_INT8
                        device const coherent(device) char4* kp = (device const coherent(device) char4*)((device const coherent(device) char*)kp_raw + toff);
                        device const coherent(device) char4* vp = (device const coherent(device) char4*)((device const coherent(device) char*)vp_raw + toff);
                        const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
                        float k_sc = ((device const coherent(device) float*)(kp_raw + 131072ul))[soff];
                        float v_sc = ((device const coherent(device) float*)(vp_raw + 131072ul))[soff];
                        float score = simd_sum((dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]))) * k_sc) * scale;
                        float m_new = max(m_local, score);
                        float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                        float p = exp(score - m_new);
                        l_local = l_local * alpha + p;
                        float pv = p * v_sc;
                        a0 = a0 * alpha + float4(vp[0]) * pv;
                        a1 = a1 * alpha + float4(vp[1]) * pv;
                        m_local = m_new;
#else
                        device const coherent(device) half4* kp = (device const coherent(device) half4*)((device const coherent(device) half*)kp_raw + toff);
                        device const coherent(device) half4* vp = (device const coherent(device) half4*)((device const coherent(device) half*)vp_raw + toff);
                        float score = simd_sum(dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]))) * scale;
                        float m_new = max(m_local, score);
                        float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                        float p = exp(score - m_new);
                        l_local = l_local * alpha + p;
                        a0 = a0 * alpha + float4(vp[0]) * p;
                        a1 = a1 * alpha + float4(vp[1]) * p;
                        m_local = m_new;
#endif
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
                half hv_out = half((val_sum / l_global) * sigmoid_f(sc.qkv[hq * 512u + 256u + tid]));
                sc.attn_half[hq * 256u + tid] = hv_out;
                float s32 = simd_sum(float(hv_out));
                if (lane == 0u) s_aux[sg] = s32;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 4u) sc.attn_gsum[hq * 4u + tid] = s_aux[tid * 2u] + s_aux[tid * 2u + 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }
        }

        // --------------------------------------------------------------------
        // STAGE C: out_proj [Q4_H, Q4_DN_VDIM / Q4_FA_Q_DIM] + 4-stream hc_inject add into hidden_hc!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 16u) != 0u) {
        if (L.is_linear) {
            threadgroup float* inv_r_s = s_buf + (Q4_DN_VDIM / 2u);
            if (tid < Q4_DN_NV) {
                float sq = sc.head_sq4[tid * 2u] + sc.head_sq4[tid * 2u + 1u];
                inv_r_s[tid] = rsqrt(sq / 128.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sub4 = tid & 3u;
            device const coherent(device) float4* src = (device const coherent(device) float4*)sc.head_out;
            threadgroup half4* dst = (threadgroup half4*)s_buf;
            for (uint g64 = tid >> 2; g64 < Q4_DN_OUT_G; g64 += 64u) {
                const uint hv = g64 >> 1;
                const float inv_r = inv_r_s[hv];
                const uint base4 = g64 * 16u + sub4 * 4u;

                half4 h0 = half4(src[base4 + 0u] * inv_r);
                half4 h1 = half4(src[base4 + 1u] * inv_r);
                half4 h2 = half4(src[base4 + 2u] * inv_r);
                half4 h3 = half4(src[base4 + 3u] * inv_r);
                dst[base4 + 0u] = h0; dst[base4 + 1u] = h1; dst[base4 + 2u] = h2; dst[base4 + 3u] = h3;

                float4 s4 = (float4(h0) + float4(h1)) + (float4(h2) + float4(h3));
                float gp = (s4.x + s4.y) + (s4.z + s4.w);
                gp += simd_shuffle_xor(gp, 1);
                gp += simd_shuffle_xor(gp, 2);
                if (sub4 == 0u) s_gsum[g64] = gp;
            }
        } else {
            threadgroup half4* dst = (threadgroup half4*)s_buf;
            device const coherent(device) half4* src = (device const coherent(device) half4*)sc.attn_half;
            for (uint i = tid; i < (Q4_FA_Q_DIM / 4u); i += 256u) dst[i] = src[i];
            if (tid < Q4_FA_OUT_G) s_gsum[tid] = sc.attn_gsum[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint out_g  = L.is_linear ? Q4_DN_OUT_G  : Q4_FA_OUT_G;
            const uint out_sb = L.is_linear ? Q4_DN_OUT_SB : Q4_FA_OUT_SB;
            const float inj0 = sc.hc_inject[0], inj1 = sc.hc_inject[1], inj2 = sc.hc_inject[2], inj3 = sc.hc_inject[3];
            for (uint row0 = global_sg * 2u; row0 < Q4_H; row0 += total_sgs * 2u) {
                device const uchar* p0 = L.out_p + (ulong)row0 * ((ulong)out_g * Q4_NE_GB);
                device const uchar* p1 = p0 + ((ulong)out_g * Q4_NE_GB);
                float acc0 = 0.0f, acc1 = 0.0f;

                for (uint g = lane; g < out_g; g += 32u) {
                    const uint w_off = out_sb + g * Q4_NE_WS;
                    threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64u);
#if Q4_NE_BITS == 8u
                    float d0 = q8_dot_group_h4(p0 + w_off, xp);
                    float d1 = q8_dot_group_h4(p1 + w_off, xp);
#else
                    uint4 w0a = *(device const uint4*)(p0 + w_off);
                    uint4 w1a = *(device const uint4*)(p1 + w_off);
                    uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                    uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);

                    float d0 = 0.0f, d1 = 0.0f;
                    uint ws0[8] = { w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w };
                    uint ws1[8] = { w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w };
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        float4 xa = float4(xp[j * 2u])      * INV_NIB_POW;
                        float4 xb = float4(xp[j * 2u + 1u]) * INV_NIB_POW;
                        d0 += acc_word_prescaled(ws0[j], xa, xb);
                        d1 += acc_word_prescaled(ws1[j], xa, xb);
                    }
#endif
                    const float sum_x = s_gsum[g];
                    bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                    bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                    acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
                    acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
                }
                float o0 = simd_sum(acc0);
                float o1 = simd_sum(acc1);
                if (lane == 0u) {
                    sc.hidden_hc[0u * Q4_H + row0]      += o0 * inj0;
                    sc.hidden_hc[1u * Q4_H + row0]      += o0 * inj1;
                    sc.hidden_hc[2u * Q4_H + row0]      += o0 * inj2;
                    sc.hidden_hc[3u * Q4_H + row0]      += o0 * inj3;
                    sc.hidden_hc[0u * Q4_H + row0 + 1u] += o1 * inj0;
                    sc.hidden_hc[1u * Q4_H + row0 + 1u] += o1 * inj1;
                    sc.hidden_hc[2u * Q4_H + row0 + 1u] += o1 * inj2;
                    sc.hidden_hc[3u * Q4_H + row0 + 1u] += o1 * inj3;
                }
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        }
        } else {
        // --------------------------------------------------------------------
        // STAGE D: Load sc.x_in[Q4_H] -> s_buf + 100% COALESCED FP16 Router + pre-scale!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 32u) != 0u) {
        {
            const uint sub = tid & 7u;
            for (uint g = tid >> 3; g < Q4_H_G; g += 32u) {
                const uint off = g * 64u + sub * 8u;
                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + off);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup const float4* xp = (threadgroup const float4*)s_buf;
            for (uint row = sg * num_tgs + tgid; row < Q4_ROUTER_ROWS; row += total_sgs) {
                device const half4* rp = (device const half4*)(L.router_fp16 + (ulong)row * (ulong)Q4_H);
                float acc = 0.0f;
                #pragma unroll
                for (uint j = lane; j < Q4_H_V4; j += 32u) {
                    acc += dot(float4(rp[j]), xp[j]);
                }
                float res = simd_sum(acc);
                if (lane == 0u) {
                    if (row == Q4_NUM_EXPERTS) sc.shared_logit[0] = res;
                    else                       sc.router_logits[row] = res;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if Q4_NE_BITS == 4u && Q4_EGU_BITS == 4u
        {
            threadgroup float4* sp = (threadgroup float4*)s_buf;
            for (uint i = tid; i < Q4_H_V4; i += 256u) {
                sp[i] *= INV_NIB_POW;
            }
        }
#endif
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE E: Local Exact Register Top-K Softmax + Shared Sigmoid
        // --------------------------------------------------------------------
        {
            threadgroup float* cand_v = s_buf + Q4_H;
            threadgroup uint*  cand_i = (threadgroup uint*)(s_buf + Q4_H + 8u * Q4_TOP_K);

            float vals[Q4_EXP_PER_T];
            uint  ids[Q4_EXP_PER_T];
            #pragma unroll
            for (uint i = 0u; i < Q4_EXP_PER_T; ++i) {
                uint e = i * 256u + tid;
                vals[i] = sc.router_logits[e];
                ids[i] = e;
            }
            for (uint k = 0u; k < Q4_TOP_K; ++k) {
                float bv = vals[0]; uint bi = ids[0]; uint bk = 0u;
                #pragma unroll
                for (uint i = 1u; i < Q4_EXP_PER_T; ++i) {
                    if (vals[i] > bv || (vals[i] == bv && ids[i] < bi)) { bv = vals[i]; bi = ids[i]; bk = i; }
                }
                float v = bv;
                uint idx = bi;
                for (uint off = 16u; off > 0u; off >>= 1) {
                    float ov = simd_shuffle_xor(v, off);
                    uint oi = simd_shuffle_xor(idx, off);
                    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                }
                if (lane == 0u) {
                    cand_v[sg * Q4_TOP_K + k] = v;
                    cand_i[sg * Q4_TOP_K + k] = idx;
                }
                if (bi == idx && bv == v) vals[bk] = -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float cv[Q4_CAND_MC];
                uint  ci[Q4_CAND_MC];
                #pragma unroll
                for (uint i = 0u; i < Q4_CAND_MC; ++i) {
                    uint pos = i * 32u + lane;
                    if (pos < 8u * Q4_TOP_K) { cv[i] = cand_v[pos]; ci[i] = cand_i[pos]; }
                    else                     { cv[i] = -INFINITY;   ci[i] = 0xFFFFFFFFu; }
                }
                for (uint k = 0u; k < Q4_TOP_K; ++k) {
                    float bv = cv[0]; uint bi = ci[0]; uint bk = 0u;
                    #pragma unroll
                    for (uint i = 1u; i < Q4_CAND_MC; ++i) {
                        if (cv[i] > bv || (cv[i] == bv && ci[i] < bi)) { bv = cv[i]; bi = ci[i]; bk = i; }
                    }
                    float v = bv;
                    uint idx = bi;
                    for (uint off = 16u; off > 0u; off >>= 1) {
                        float ov = simd_shuffle_xor(v, off);
                        uint oi = simd_shuffle_xor(idx, off);
                        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                    }
                    if (lane == 0u) { s_top_ids[k] = idx; s_top_w[k] = v; }
                    if (bi == idx && bv == v) cv[bk] = -INFINITY;
                }
                if (lane == 0u) {
                    float m = s_top_w[0];
                    float wsum = 0.0f;
                    for (uint k = 0u; k < Q4_TOP_K; ++k) {
                        float e = exp(s_top_w[k] - m);
                        s_top_w[k] = e;
                        wsum += e;
                    }
                    float inv_w = 1.0f / wsum;
                    for (uint k = 0u; k < Q4_TOP_K; ++k) s_top_w[k] *= inv_w;
                    s_top_w[Q4_TOP_K] = sigmoid_f(sc.shared_logit[0]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        }

        // --------------------------------------------------------------------
        // STAGE F: Interleaved Q4/Q8 MoE Gate+Up + SwiGLU
        // --------------------------------------------------------------------
        if ((args.stage_mask & 64u) != 0u) {
        {
            const uint total_moe = Q4_NUM_SLOTS * Q4_MOE_I;
            for (uint flat = global_sg; flat < total_moe; flat += total_sgs) {
                const uint k_slot = flat / Q4_MOE_I;
                const uint row = flat % Q4_MOE_I;
                const bool is_shared = (k_slot == Q4_TOP_K);
                const ulong erow = is_shared ? (ulong)row : ((ulong)s_top_ids[k_slot] * (ulong)Q4_MOE_I + (ulong)row);

                device const uchar* pg;
                device const uchar* pu;
                if (is_shared) {
                    const ulong half_b = (ulong)Q4_H_G * Q4_NE_GB;
                    pg = L.sh_gate_up_p + erow * (half_b * 2ul);
                    pu = pg + half_b;
                } else {
                    const ulong half_b = (ulong)Q4_H_G * Q4_EGU_GB;
                    pg = L.sw_gate_up_p + erow * (half_b * 2ul);
                    pu = pg + half_b;
                }

                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint g = lane; g < Q4_H_G; g += 32u) {
                    const float sum_x = s_gsum[g];
                    threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64u);
                    float gd, ud;
                    if (is_shared) {
                        const uint w_off = Q4_H_SB + g * Q4_NE_WS;
#if Q4_NE_BITS == 8u
                        gd = q8_dot_group_f4(pg + w_off, xp);
                        ud = q8_dot_group_f4(pu + w_off, xp);
#elif Q4_EGU_BITS == 8u
                        gd = q4_dot_group_unscaled_f4(pg + w_off, xp);
                        ud = q4_dot_group_unscaled_f4(pu + w_off, xp);
#else
                        uint4 gwa = *(device const uint4*)(pg + w_off);
                        uint4 uwa = *(device const uint4*)(pu + w_off);
                        uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                        uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
                        gd = acc_word_prescaled(gwa.x, xp[0], xp[1]) + acc_word_prescaled(gwa.y, xp[2], xp[3])
                           + acc_word_prescaled(gwa.z, xp[4], xp[5]) + acc_word_prescaled(gwa.w, xp[6], xp[7])
                           + acc_word_prescaled(gwb.x, xp[8], xp[9]) + acc_word_prescaled(gwb.y, xp[10], xp[11])
                           + acc_word_prescaled(gwb.z, xp[12], xp[13]) + acc_word_prescaled(gwb.w, xp[14], xp[15]);
                        ud = acc_word_prescaled(uwa.x, xp[0], xp[1]) + acc_word_prescaled(uwa.y, xp[2], xp[3])
                           + acc_word_prescaled(uwa.z, xp[4], xp[5]) + acc_word_prescaled(uwa.w, xp[6], xp[7])
                           + acc_word_prescaled(uwb.x, xp[8], xp[9]) + acc_word_prescaled(uwb.y, xp[10], xp[11])
                           + acc_word_prescaled(uwb.z, xp[12], xp[13]) + acc_word_prescaled(uwb.w, xp[14], xp[15]);
#endif
                    } else {
                        const uint w_off = Q4_H_SB + g * Q4_EGU_WS;
#if Q4_EGU_BITS == 8u
                        gd = q8_dot_group_f4(pg + w_off, xp);
                        ud = q8_dot_group_f4(pu + w_off, xp);
#elif Q4_NE_BITS == 8u
                        gd = q4_dot_group_unscaled_f4(pg + w_off, xp);
                        ud = q4_dot_group_unscaled_f4(pu + w_off, xp);
#else
                        uint4 gwa = *(device const uint4*)(pg + w_off);
                        uint4 uwa = *(device const uint4*)(pu + w_off);
                        uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                        uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
                        gd = acc_word_prescaled(gwa.x, xp[0], xp[1]) + acc_word_prescaled(gwa.y, xp[2], xp[3])
                           + acc_word_prescaled(gwa.z, xp[4], xp[5]) + acc_word_prescaled(gwa.w, xp[6], xp[7])
                           + acc_word_prescaled(gwb.x, xp[8], xp[9]) + acc_word_prescaled(gwb.y, xp[10], xp[11])
                           + acc_word_prescaled(gwb.z, xp[12], xp[13]) + acc_word_prescaled(gwb.w, xp[14], xp[15]);
                        ud = acc_word_prescaled(uwa.x, xp[0], xp[1]) + acc_word_prescaled(uwa.y, xp[2], xp[3])
                           + acc_word_prescaled(uwa.z, xp[4], xp[5]) + acc_word_prescaled(uwa.w, xp[6], xp[7])
                           + acc_word_prescaled(uwb.x, xp[8], xp[9]) + acc_word_prescaled(uwb.y, xp[10], xp[11])
                           + acc_word_prescaled(uwb.z, xp[12], xp[13]) + acc_word_prescaled(uwb.w, xp[14], xp[15]);
#endif
                    }
                    bfloat2 gsb = ((device const bfloat2*)pg)[g];
                    bfloat2 usb = ((device const bfloat2*)pu)[g];
                    acc_g += fma(float(gsb.x), gd, float(gsb.y) * sum_x);
                    acc_u += fma(float(usb.x), ud, float(usb.y) * sum_x);
                }
                float g0 = simd_sum(acc_g);
                float u0 = simd_sum(acc_u);
                if (lane == 0u) sc.inter[flat] = half(silu_f(g0) * u0);
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        // --------------------------------------------------------------------
        // STAGE G: MoE Down (Q4/Q5/Q8 routed + Q4/Q8 shared) + 4-stream hc_inject!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 128u) != 0u) {
        {
            threadgroup half* inter_s = (threadgroup half*)s_buf;
            device const coherent(device) half4* src = (device const coherent(device) half4*)sc.inter;
            threadgroup half4* dst = (threadgroup half4*)inter_s;
            const uint inter_h4 = (Q4_NUM_SLOTS * Q4_MOE_I) / 4u;
            for (uint i = tid; i < inter_h4; i += 256u) dst[i] = src[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inj0 = sc.hc_inject[0], inj1 = sc.hc_inject[1], inj2 = sc.hc_inject[2], inj3 = sc.hc_inject[3];

            for (uint row = global_hw; row < Q4_H; row += total_hws) {
                float acc = 0.0f;
                for (uint k = 0u; k < Q4_NUM_SLOTS; ++k) {
                    const bool is_shared = (k == Q4_TOP_K);
                    const float kw = s_top_w[k];
                    const ulong erow = is_shared ? (ulong)row : ((ulong)s_top_ids[k] * (ulong)Q4_H + (ulong)row);
                    device const uchar* p = is_shared
                        ? (L.sh_down_p + erow * ((ulong)Q4_MOE_IG * Q4_NE_GB))
                        : (L.sw_down_p + erow * ((ulong)Q4_MOE_IG * Q4_EDN_GB));

                    for (uint h_idx = hlane; h_idx < Q4_MOE_IH; h_idx += 16u) {
                        const uint g_dn = h_idx >> 1;
                        const uint half_g = h_idx & 1u;
                        const uint x_off = h_idx * 32u;

                        threadgroup const half4* xp = (threadgroup const half4*)(inter_s + k * Q4_MOE_I + x_off);
                        float4 xa0 = float4(xp[0]), xb0 = float4(xp[1]), xa1 = float4(xp[2]), xb1 = float4(xp[3]);
                        float4 xa2 = float4(xp[4]), xb2 = float4(xp[5]), xa3 = float4(xp[6]), xb3 = float4(xp[7]);
                        float4 s4 = ((xa0 + xb0) + (xa1 + xb1)) + ((xa2 + xb2) + (xa3 + xb3));
                        float sum_x32 = (s4.x + s4.y) + (s4.z + s4.w);

                        float d;
                        if (is_shared) {
                            const uint w_off = Q4_MOE_ISB + g_dn * Q4_NE_WS + half_g * (Q4_NE_WS >> 1);
#if Q4_NE_BITS == 8u
                            d = q8_dot_32_f4(p + w_off, xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3);
#else
                            uint4 w = *(device const uint4*)(p + w_off);
                            d = acc_word_prescaled(w.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                              + acc_word_prescaled(w.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                              + acc_word_prescaled(w.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                              + acc_word_prescaled(w.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);
#endif
                        } else {
                            const uint w_off = Q4_MOE_ISB + g_dn * Q4_EDN_WS + half_g * Q4_EDN_HWS;
#if Q4_EDN_BITS == 8u
                            d = q8_dot_32_f4(p + w_off, xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3);
#elif Q4_EDN_BITS == 5u
                            d = q5_dot_32_f4(p + w_off, xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3);
#else
                            uint4 w = *(device const uint4*)(p + w_off);
                            d = acc_word_prescaled(w.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                              + acc_word_prescaled(w.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                              + acc_word_prescaled(w.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                              + acc_word_prescaled(w.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);
#endif
                        }
                        bfloat2 sb = ((device const bfloat2*)p)[g_dn];
                        acc += kw * fma(float(sb.x), d, float(sb.y) * sum_x32);
                    }
                }
                acc += simd_shuffle_xor(acc, 8);
                acc += simd_shuffle_xor(acc, 4);
                acc += simd_shuffle_xor(acc, 2);
                acc += simd_shuffle_xor(acc, 1);
                if (hlane == 0u) {
                    sc.hidden_hc[0u * Q4_H + row] += acc * inj0;
                    sc.hidden_hc[1u * Q4_H + row] += acc * inj1;
                    sc.hidden_hc[2u * Q4_H + row] += acc * inj2;
                    sc.hidden_hc[3u * Q4_H + row] += acc * inj3;
                }
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        }
        if constexpr (HAS_LOOP) {
            device const Qwen4LoopState& LS = loop_ptr[0];
            device const Qwen4LoopStep& ST = LS.steps[layer];
            if (ST.post_flags != 0u) {
                const uint pf = ST.post_flags;
                if ((pf & 7u) != 0u) {
                    device const coherent(device) float4* src = (device const coherent(device) float4*)sc.hidden_hc;
                    for (uint idx = tgid * 256u + tid; idx < Q4_HC_V4; idx += num_tgs * 256u) {
                        float4 v = src[idx];
                        if (pf & 1u) ((device coherent(device) float4*)LS.anchor)[idx] = v;
                        if (pf & 2u) ((device coherent(device) float4*)LS.m_prev)[idx] = v;
                        if (pf & 4u) ((device coherent(device) float4*)LS.m0)[idx]     = v;
                    }
                }
                if ((pf & 8u) != 0u && ST.cd_omega != 0.0f && (args.cd_mask & 1u) != 0u) {
                    if (tgid < 4u) {
                        const uint s = tgid;
                        const uint sbase = s * Q4_H;
                        float msq_l = 0.0f;
                        #pragma unroll
                        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                            const uint loc = p * 2048u + tid * 8u;
                            if (loc < Q4_H) {
                                device coherent(device) float4* mp = (device coherent(device) float4*)(sc.hidden_hc + sbase + loc);
                                msq_l += dot(mp[0], mp[0]) + dot(mp[1], mp[1]);
                            }
                        }
                        float msq = simd_sum(msq_l);
                        if (lane == 0u) s_aux[sg] = msq;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                            if (lane == 0u) s_aux[0] = 8.0f * sqrt(t / float(Q4_H) + 1e-6f);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const float lim = s_aux[0];
                        const float om = ST.cd_omega;
                        float cnt_l = 0.0f, src_sq = 0.0f, ref_sq = 0.0f;
                        #pragma unroll
                        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                            const uint loc = p * 2048u + tid * 8u;
                            if (loc < Q4_H) {
                                const uint off = sbase + loc;
                                device coherent(device) float4* mp = (device coherent(device) float4*)(sc.hidden_hc + off);
                                device const coherent(device) float4* rp = (device const coherent(device) float4*)(LS.m0 + off);
                                float4 m0v = mp[0], m1v = mp[1];
                                float4 r0v = rp[0], r1v = rp[1];
                                float ma[8] = { m0v.x, m0v.y, m0v.z, m0v.w, m1v.x, m1v.y, m1v.z, m1v.w };
                                float ra[8] = { r0v.x, r0v.y, r0v.z, r0v.w, r1v.x, r1v.y, r1v.z, r1v.w };
                                #pragma unroll
                                for (uint i = 0u; i < 8u; ++i) {
                                    bool k = (fabs(ma[i]) <= lim);
                                    float c = k ? fma(om, ma[i] - ra[i], ma[i]) : ma[i];
                                    if (k) { cnt_l += 1.0f; src_sq += c * c; ref_sq += ma[i] * ma[i]; }
                                }
                            }
                        }
                        float scnt = simd_sum(cnt_l);
                        float ssrc = simd_sum(src_sq);
                        float sref = simd_sum(ref_sq);
                        if (lane == 0u) { s_buf[sg] = scnt; s_buf[8u + sg] = ssrc; s_buf[16u + sg] = sref; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float tc = simd_sum((lane < 8u) ? s_buf[lane] : 0.0f);
                            float ts = simd_sum((lane < 8u) ? s_buf[8u + lane] : 0.0f);
                            float tr = simd_sum((lane < 8u) ? s_buf[16u + lane] : 0.0f);
                            if (lane == 0u) {
                                float cs = max(tc, 1.0f);
                                s_aux[0] = (tc > 0.0f) ? (sqrt(tr / cs + 1e-6f) * rsqrt(ts / cs + 1e-6f)) : 1.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const float scl = s_aux[0];
                        #pragma unroll
                        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
                            const uint loc = p * 2048u + tid * 8u;
                            if (loc < Q4_H) {
                                const uint off = sbase + loc;
                                device coherent(device) float4* mp = (device coherent(device) float4*)(sc.hidden_hc + off);
                                device const coherent(device) float4* rp = (device const coherent(device) float4*)(LS.m0 + off);
                                float4 m0v = mp[0], m1v = mp[1];
                                float4 r0v = rp[0], r1v = rp[1];
                                float ma[8] = { m0v.x, m0v.y, m0v.z, m0v.w, m1v.x, m1v.y, m1v.z, m1v.w };
                                float ra[8] = { r0v.x, r0v.y, r0v.z, r0v.w, r1v.x, r1v.y, r1v.z, r1v.w };
                                float ca[8];
                                #pragma unroll
                                for (uint i = 0u; i < 8u; ++i) {
                                    bool k = (fabs(ma[i]) <= lim);
                                    float c = k ? fma(om, ma[i] - ra[i], ma[i]) : ma[i];
                                    ca[i] = k ? (c * scl) : c;
                                }
                                mp[0] = float4(ca[0], ca[1], ca[2], ca[3]);
                                mp[1] = float4(ca[4], ca[5], ca[6], ca[7]);
                            }
                        }
                    }
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);
            }
            // Adaptive EchoLock Per-Token Loop Halting at end of Pass 1 (T_min = 2 -> skip Pass 2 when converged!)
            if (args.echolock_tau_sr > 0.0f && layer == args.echolock_pass1_end && args.echolock_coda_start > args.echolock_pass1_end + 1u) {
                if (tgid == 0u) {
                    device const coherent(device) float4* pf4 = (device const coherent(device) float4*)LS.m0;
                    device const coherent(device) float4* cf4 = (device const coherent(device) float4*)sc.hidden_hc;
                    float np_sq = 0.0f, nc_sq = 0.0f, dot_pc = 0.0f;
                    for (uint i = tid; i < Q4_HC_V4; i += 256u) {
                        float4 p = pf4[i], c = cf4[i];
                        np_sq += dot(p, p);
                        nc_sq += dot(c, c);
                        dot_pc += dot(p, c);
                    }
                    float snp = simd_sum(np_sq);
                    float snc = simd_sum(nc_sq);
                    float sdp = simd_sum(dot_pc);
                    if (lane == 0u) { s_buf[sg] = snp; s_buf[8u + sg] = snc; s_buf[16u + sg] = sdp; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tp = simd_sum((lane < 8u) ? s_buf[lane] : 0.0f);
                        float tc = simd_sum((lane < 8u) ? s_buf[8u + lane] : 0.0f);
                        float td = simd_sum((lane < 8u) ? s_buf[16u + lane] : 0.0f);
                        if (lane == 0u) {
                            s_aux[0] = 8.0f * sqrt(tc / float(Q4_HC_DIM) + 1e-6f);
                            s_aux[1] = tp;
                            s_aux[2] = tc;
                            s_aux[3] = td;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const float lim = s_aux[0];
                    float pfc_sq = 0.0f, dfc_sq = 0.0f;
                    for (uint i = tid; i < Q4_HC_V4; i += 256u) {
                        float4 p = pf4[i], c = cf4[i], d = c - p;
                        float4 k = float4(fabs(c.x) <= lim ? 1.0f : 0.0f,
                                          fabs(c.y) <= lim ? 1.0f : 0.0f,
                                          fabs(c.z) <= lim ? 1.0f : 0.0f,
                                          fabs(c.w) <= lim ? 1.0f : 0.0f);
                        float4 pk = p * k, dk = d * k;
                        pfc_sq += dot(pk, pk);
                        dfc_sq += dot(dk, dk);
                    }
                    float spc = simd_sum(pfc_sq);
                    float sdc = simd_sum(dfc_sq);
                    if (lane == 0u) { s_buf[sg] = spc; s_buf[8u + sg] = sdc; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tpc = simd_sum((lane < 8u) ? s_buf[lane] : 0.0f);
                        float tdc = simd_sum((lane < 8u) ? s_buf[8u + lane] : 0.0f);
                        if (lane == 0u) {
                            float sr_clean = sqrt(tdc) / (sqrt(tpc) + 1e-6f);
                            float np = sqrt(s_aux[1]);
                            float nc = sqrt(s_aux[2]);
                            float exit_cos = (np > 0.0f && nc > 0.0f) ? clamp(s_aux[3] / (np * nc), -1.0f, 1.0f) : 1.0f;
                            float ema = 0.55f * sr_clean + 0.45f * LS.echolock_state[0];
                            float burst_thresh = 1.4f * args.echolock_tau_sr;
                            float bl = LS.echolock_state[1];
                            if (sr_clean > burst_thresh || ema > burst_thresh) bl = max(bl, 2.0f);
                            else if (bl > 0.0f) bl -= 1.0f;
                            bool should_halt = (bl == 0.0f) && (sr_clean < args.echolock_tau_sr) && (exit_cos >= 0.85f);
                            LS.echolock_state[0] = ema;
                            LS.echolock_state[1] = bl;
                            LS.echolock_state[2] = should_halt ? 1.0f : 0.0f;
                            LS.echolock_state[3] += should_halt ? 1.0f : 0.0f;
                            LS.echolock_state[4] += 1.0f;
                            LS.echolock_state[5] = sr_clean;
                            LS.echolock_state[6] = exit_cos;
                        }
                    }
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);
                if (LS.echolock_state[2] > 0.5f) {
                    const uint p1_base = args.echolock_pass1_end + 1u - args.echolock_core_len;
                    const uint p2_base = args.echolock_pass1_end + 1u;
                    const uint stride_tot = num_tgs * 256u;
                    const uint gtid = tgid * 256u + tid;
                    for (uint off = 0u; off < args.echolock_core_len; ++off) {
                        device const Qwen4LayerDesc& L1 = layers[p1_base + off];
                        device const Qwen4LayerDesc& L2 = layers[p2_base + off];
                        if (L2.is_linear) {
                            device const coherent(device) float4* cs1 = (device const coherent(device) float4*)L1.state0;
                            device coherent(device) float4* cs2 = (device coherent(device) float4*)L2.state0;
                            for (uint i = gtid; i < Q4_DN_QKV_DIM; i += stride_tot) cs2[i] = cs1[i];
                            device const coherent(device) float4* rs1 = (device const coherent(device) float4*)L1.state1;
                            device coherent(device) float4* rs2 = (device coherent(device) float4*)L2.state1;
                            for (uint i = gtid; i < Q4_DN_NV * 4096u; i += stride_tot) rs2[i] = rs1[i];
                        } else if (tgid == 0u) {
                            const uint pos = args.pos;
                            const uint p_idx = pos >> 8;
                            const uint t_in = pos & 255u;
                            device const coherent(device) uchar* k1 = (device const coherent(device) uchar*)(((device const ulong*)L1.state0)[p_idx]);
                            device const coherent(device) uchar* v1 = (device const coherent(device) uchar*)(((device const ulong*)L1.state1)[p_idx]);
                            device coherent(device) uchar* k2 = (device coherent(device) uchar*)(((device const ulong*)L2.state0)[p_idx]);
                            device coherent(device) uchar* v2 = (device coherent(device) uchar*)(((device const ulong*)L2.state1)[p_idx]);
                            for (uint h = 0u; h < 2u; ++h) {
                                const ulong coff = ((ulong)h * 256ul + (ulong)t_in) * 256ul + (ulong)tid;
#if Q4_KV_Q4
                                if (tid < 128u) {
                                    const ulong boff = ((ulong)h * 256ul + (ulong)t_in) * 128ul + (ulong)tid;
                                    k2[boff] = k1[boff];
                                    v2[boff] = v1[boff];
                                }
                                if (tid < 8u) {
                                    const ulong soff = ((ulong)h * 256ul + (ulong)t_in) * 8ul + (ulong)tid;
                                    ((device coherent(device) half2*)(k2 + 65536ul))[soff] =
                                        ((device const coherent(device) half2*)(k1 + 65536ul))[soff];
                                    ((device coherent(device) half2*)(v2 + 65536ul))[soff] =
                                        ((device const coherent(device) half2*)(v1 + 65536ul))[soff];
                                }
#elif Q4_KV_INT8
                                ((device coherent(device) char*)k2)[coff] = ((device const coherent(device) char*)k1)[coff];
                                ((device coherent(device) char*)v2)[coff] = ((device const coherent(device) char*)v1)[coff];
                                if (tid < 4u) {
                                    const ulong soff = ((ulong)h * 256ul + (ulong)t_in) * 4ul + (ulong)tid;
                                    ((device coherent(device) float*)(k2 + 131072ul))[soff] =
                                        ((device const coherent(device) float*)(k1 + 131072ul))[soff];
                                    ((device coherent(device) float*)(v2 + 131072ul))[soff] =
                                        ((device const coherent(device) float*)(v1 + 131072ul))[soff];
                                }
#else
                                ((device coherent(device) half*)k2)[coff] = ((device const coherent(device) half*)k1)[coff];
                                ((device coherent(device) half*)v2)[coff] = ((device const coherent(device) half*)v1)[coff];
#endif
                            }
                            if (tid < 128u) {
                                device const coherent(device) half* ir1 = (device const coherent(device) half*)L1.state2;
                                device coherent(device) half* ir2 = (device coherent(device) half*)L2.state2;
                                ir2[(ulong)pos * 128ul + (ulong)tid] = ir1[(ulong)pos * 128ul + (ulong)tid];
                                if (((pos + 1u) % Q4_IDX_COMPRESS) == 0u) {
                                    const uint blk = pos / Q4_IDX_COMPRESS;
                                    device const coherent(device) half* ib1 = (device const coherent(device) half*)L1.state3;
                                    device coherent(device) half* ib2 = (device coherent(device) half*)L2.state3;
                                    ib2[(ulong)blk * 128ul + (ulong)tid] = ib1[(ulong)blk * 128ul + (ulong)tid];
                                }
                            }
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);
                    step = args.echolock_coda_start * 2u - 1u;
                }
            }
        }
        }
    }

    // 3. Fused Single-Dispatch LM Head + Argmax (or legacy final_scaled export when stage_mask bit 8 == 0)
    if ((args.stage_mask & 256u) != 0u && args.vocab_size > 0u) {
        threadgroup half* s_x = (threadgroup half*)s_buf;
        {
            const uint sub = tid & 7u;
            for (uint g = tid >> 3; g < Q4_H_G; g += 32u) {
                const uint off = g * 64u + sub * 8u;
                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + off);
                half4 h0 = half4(xp[0]), h1 = half4(xp[1]);
                ((threadgroup half4*)(s_x + off))[0] = h0;
                ((threadgroup half4*)(s_x + off))[1] = h1;
                float4 s4 = float4(h0) + float4(h1);
                float gp = (s4.x + s4.y) + (s4.z + s4.w);
                gp += simd_shuffle_xor(gp, 1);
                gp += simd_shuffle_xor(gp, 2);
                gp += simd_shuffle_xor(gp, 4);
                if (sub == 0u) s_gsum[g] = gp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint total_quads = (args.vocab_size + 3u) >> 2;
        float best_v = -INFINITY;
        uint best_i = 0u;

        for (uint q = global_sg; q < total_quads; q += total_sgs) {
            const uint row0 = q * 4u;
            const ulong r0 = (ulong)row0;
            const ulong r1 = (ulong)min(row0 + 1u, args.vocab_size - 1u);
            const ulong r2 = (ulong)min(row0 + 2u, args.vocab_size - 1u);
            const ulong r3 = (ulong)min(row0 + 3u, args.vocab_size - 1u);

            device const uchar* p0 = sc.lm_p + r0 * ((ulong)Q4_H_G * Q4_NE_GB);
            device const uchar* p1 = sc.lm_p + r1 * ((ulong)Q4_H_G * Q4_NE_GB);
            device const uchar* p2 = sc.lm_p + r2 * ((ulong)Q4_H_G * Q4_NE_GB);
            device const uchar* p3 = sc.lm_p + r3 * ((ulong)Q4_H_G * Q4_NE_GB);

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint g = lane; g < Q4_H_G; g += 32u) {
                const float sum_x = s_gsum[g];
                threadgroup const half4* xp = (threadgroup const half4*)(s_x + g * 64u);
                const uint w_off = Q4_H_SB + g * Q4_NE_WS;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if Q4_NE_BITS == 8u
                d0 = q8_dot_group_h4(p0 + w_off, xp);
                d1 = q8_dot_group_h4(p1 + w_off, xp);
                d2 = q8_dot_group_h4(p2 + w_off, xp);
                d3 = q8_dot_group_h4(p3 + w_off, xp);
#else
                #pragma unroll
                for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                    uint off_w = w_off + half_idx * 16u;
                    uint4 w0 = *(device const uint4*)(p0 + off_w);
                    uint4 w1 = *(device const uint4*)(p1 + off_w);
                    uint4 w2 = *(device const uint4*)(p2 + off_w);
                    uint4 w3 = *(device const uint4*)(p3 + off_w);
                    uint base = half_idx * 8u;
                    half4 xa = xp[base + 0u], xb = xp[base + 1u];
                    d0 += acc_word_h4(w0.x, xa, xb); d1 += acc_word_h4(w1.x, xa, xb); d2 += acc_word_h4(w2.x, xa, xb); d3 += acc_word_h4(w3.x, xa, xb);
                    xa = xp[base + 2u]; xb = xp[base + 3u];
                    d0 += acc_word_h4(w0.y, xa, xb); d1 += acc_word_h4(w1.y, xa, xb); d2 += acc_word_h4(w2.y, xa, xb); d3 += acc_word_h4(w3.y, xa, xb);
                    xa = xp[base + 4u]; xb = xp[base + 5u];
                    d0 += acc_word_h4(w0.z, xa, xb); d1 += acc_word_h4(w1.z, xa, xb); d2 += acc_word_h4(w2.z, xa, xb); d3 += acc_word_h4(w3.z, xa, xb);
                    xa = xp[base + 6u]; xb = xp[base + 7u];
                    d0 += acc_word_h4(w0.w, xa, xb); d1 += acc_word_h4(w1.w, xa, xb); d2 += acc_word_h4(w2.w, xa, xb); d3 += acc_word_h4(w3.w, xa, xb);
                }
#endif
                bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                bfloat2 sb2 = ((device const bfloat2*)p2)[g];
                bfloat2 sb3 = ((device const bfloat2*)p3)[g];
                acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
                acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
                acc2 += fma(float(sb2.x), d2, float(sb2.y) * sum_x);
                acc3 += fma(float(sb3.x), d3, float(sb3.y) * sum_x);
            }
            float o0 = simd_sum(acc0);
            float o1 = simd_sum(acc1);
            float o2 = simd_sum(acc2);
            float o3 = simd_sum(acc3);

            if (lane == 0u) {
                if (row0      < args.vocab_size) { sc.logits[row0]      = o0; if (o0 > best_v) { best_v = o0; best_i = row0; } }
                if (row0 + 1u < args.vocab_size) { sc.logits[row0 + 1u] = o1; if (o1 > best_v) { best_v = o1; best_i = row0 + 1u; } }
                if (row0 + 2u < args.vocab_size) { sc.logits[row0 + 2u] = o2; if (o2 > best_v) { best_v = o2; best_i = row0 + 2u; } }
                if (row0 + 3u < args.vocab_size) { sc.logits[row0 + 3u] = o3; if (o3 > best_v) { best_v = o3; best_i = row0 + 3u; } }
            }
        }

        if (lane == 0u) { s_aux[sg] = best_v; s_top_ids[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float bv = (lane < 8u) ? s_aux[lane] : -INFINITY;
            uint bi = (lane < 8u) ? s_top_ids[lane] : 0u;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                uint oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sc.part_val[tgid] = bv; sc.part_idx[tgid] = bi; }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        if (tgid == 0u) {
            float bv = -INFINITY;
            uint bi = 0u;
            for (uint i = tid; i < num_tgs; i += 256u) {
                float v = sc.part_val[i];
                uint idx = sc.part_idx[i];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                uint oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { s_aux[sg] = bv; s_top_ids[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float fv = (lane < 8u) ? s_aux[lane] : -INFINITY;
                uint fi = (lane < 8u) ? s_top_ids[lane] : 0u;
                for (uint off = 4u; off > 0u; off >>= 1) {
                    float ov = simd_shuffle_xor(fv, off);
                    uint oi = simd_shuffle_xor(fi, off);
                    if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
                }
                if (lane == 0u) { sc.out_val[0] = fv; sc.out_idx[0] = fi; }
            }
        }
    } else if (tgid == 0u) {
        const uint sub = tid & 7u;
        for (uint g = tid >> 3; g < Q4_H_G; g += 32u) {
            const uint off = g * 64u + sub * 8u;
            device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + off);
            half4 h0 = half4(xp[0]), h1 = half4(xp[1]);
            ((device coherent(device) half4*)(((device coherent(device) half*)sc.final_scaled) + off))[0] = h0;
            ((device coherent(device) half4*)(((device coherent(device) half*)sc.final_scaled) + off))[1] = h1;
            float4 s4 = float4(h0) + float4(h1);
            float gp = (s4.x + s4.y) + (s4.z + s4.w);
            gp += simd_shuffle_xor(gp, 1);
            gp += simd_shuffle_xor(gp, 2);
            gp += simd_shuffle_xor(gp, 4);
            if (sub == 0u) sc.final_gsum[g] = gp;
        }
    }
}

template [[host_name("qwen4_persistent_step")]]
kernel void qwen4_persistent_step_tpl<false>(
    device const Qwen4LayerDesc*         layers   [[buffer(0)]],
    device const Qwen4Scratch&           sc       [[buffer(1)]],
    device coherent(device) GridBarrier* bar      [[buffer(2)]],
    constant Qwen4RunArgs&               args     [[buffer(3)]],
    device const Qwen4LoopState*         loop_ptr [[buffer(4)]],
    uint tgid                                     [[threadgroup_position_in_grid]],
    uint num_tgs                                  [[threadgroups_per_grid]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint sg                                       [[simdgroup_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]]
);

template [[host_name("qwen4_persistent_step_loop")]]
kernel void qwen4_persistent_step_tpl<true>(
    device const Qwen4LayerDesc*         layers   [[buffer(0)]],
    device const Qwen4Scratch&           sc       [[buffer(1)]],
    device coherent(device) GridBarrier* bar      [[buffer(2)]],
    constant Qwen4RunArgs&               args     [[buffer(3)]],
    device const Qwen4LoopState*         loop_ptr [[buffer(4)]],
    uint tgid                                     [[threadgroup_position_in_grid]],
    uint num_tgs                                  [[threadgroups_per_grid]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint sg                                       [[simdgroup_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]]
);

// ============================================================================
// 2. FAST HALF4 LM HEAD + ARGMAX (cuts B=1 LM head from 2.77ms -> ~1.1ms!)
// ============================================================================
struct Q4LmArgs {
    uint vocab_size;
};

kernel void q4_lm_head_argmax(
    device const uchar*                 packed   [[buffer(0)]],
    device const coherent(device) half* x_half   [[buffer(1)]],
    device const coherent(device) float* x_gsum  [[buffer(2)]],
    device float*                       logits   [[buffer(3)]],
    device float*                       part_val [[buffer(4)]],
    device uint*                        part_idx [[buffer(5)]],
    constant Q4LmArgs&                  args     [[buffer(6)]],
    uint tgid                                    [[threadgroup_position_in_grid]],
    uint num_tgs                                 [[threadgroups_per_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    threadgroup half  s_x[Q4_H];
    threadgroup float s_gs[Q4_H_G];
    threadgroup float s_bv[8];
    threadgroup uint  s_bi[8];

    {
        device const coherent(device) half4* src = (device const coherent(device) half4*)x_half;
        threadgroup half4* dst = (threadgroup half4*)s_x;
        for (uint i = tid; i < Q4_H_V4; i += 256u) dst[i] = src[i];
        if (tid < Q4_H_G) s_gs[tid] = x_gsum[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_sgs = num_tgs * 8u;
    const uint global_sg = tgid * 8u + sg;
    const uint total_quads = (args.vocab_size + 3u) >> 2;

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint q = global_sg; q < total_quads; q += total_sgs) {
        const uint row0 = q * 4u;
        const ulong r0 = (ulong)row0;
        const ulong r1 = (ulong)min(row0 + 1u, args.vocab_size - 1u);
        const ulong r2 = (ulong)min(row0 + 2u, args.vocab_size - 1u);
        const ulong r3 = (ulong)min(row0 + 3u, args.vocab_size - 1u);

        device const uchar* p0 = packed + r0 * ((ulong)Q4_H_G * Q4_NE_GB);
        device const uchar* p1 = packed + r1 * ((ulong)Q4_H_G * Q4_NE_GB);
        device const uchar* p2 = packed + r2 * ((ulong)Q4_H_G * Q4_NE_GB);
        device const uchar* p3 = packed + r3 * ((ulong)Q4_H_G * Q4_NE_GB);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint g = lane; g < Q4_H_G; g += 32u) {
            const float sum_x = s_gs[g];
            threadgroup const half4* xp = (threadgroup const half4*)(s_x + g * 64u);
            const uint w_off = Q4_H_SB + g * Q4_NE_WS;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if Q4_NE_BITS == 8u
            d0 = q8_dot_group_h4(p0 + w_off, xp);
            d1 = q8_dot_group_h4(p1 + w_off, xp);
            d2 = q8_dot_group_h4(p2 + w_off, xp);
            d3 = q8_dot_group_h4(p3 + w_off, xp);
#else
            #pragma unroll
            for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                uint off_w = w_off + half_idx * 16u;
                uint4 w0 = *(device const uint4*)(p0 + off_w);
                uint4 w1 = *(device const uint4*)(p1 + off_w);
                uint4 w2 = *(device const uint4*)(p2 + off_w);
                uint4 w3 = *(device const uint4*)(p3 + off_w);
                uint base = half_idx * 8u;
                half4 xa = xp[base + 0u], xb = xp[base + 1u];
                d0 += acc_word_h4(w0.x, xa, xb); d1 += acc_word_h4(w1.x, xa, xb); d2 += acc_word_h4(w2.x, xa, xb); d3 += acc_word_h4(w3.x, xa, xb);
                xa = xp[base + 2u]; xb = xp[base + 3u];
                d0 += acc_word_h4(w0.y, xa, xb); d1 += acc_word_h4(w1.y, xa, xb); d2 += acc_word_h4(w2.y, xa, xb); d3 += acc_word_h4(w3.y, xa, xb);
                xa = xp[base + 4u]; xb = xp[base + 5u];
                d0 += acc_word_h4(w0.z, xa, xb); d1 += acc_word_h4(w1.z, xa, xb); d2 += acc_word_h4(w2.z, xa, xb); d3 += acc_word_h4(w3.z, xa, xb);
                xa = xp[base + 6u]; xb = xp[base + 7u];
                d0 += acc_word_h4(w0.w, xa, xb); d1 += acc_word_h4(w1.w, xa, xb); d2 += acc_word_h4(w2.w, xa, xb); d3 += acc_word_h4(w3.w, xa, xb);
            }
#endif
            bfloat2 sb0 = ((device const bfloat2*)p0)[g];
            bfloat2 sb1 = ((device const bfloat2*)p1)[g];
            bfloat2 sb2 = ((device const bfloat2*)p2)[g];
            bfloat2 sb3 = ((device const bfloat2*)p3)[g];
            acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
            acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
            acc2 += fma(float(sb2.x), d2, float(sb2.y) * sum_x);
            acc3 += fma(float(sb3.x), d3, float(sb3.y) * sum_x);
        }
        float o0 = simd_sum(acc0);
        float o1 = simd_sum(acc1);
        float o2 = simd_sum(acc2);
        float o3 = simd_sum(acc3);

        if (lane == 0u) {
            if (row0      < args.vocab_size) { logits[row0]      = o0; if (o0 > best_v) { best_v = o0; best_i = row0; } }
            if (row0 + 1u < args.vocab_size) { logits[row0 + 1u] = o1; if (o1 > best_v) { best_v = o1; best_i = row0 + 1u; } }
            if (row0 + 2u < args.vocab_size) { logits[row0 + 2u] = o2; if (o2 > best_v) { best_v = o2; best_i = row0 + 2u; } }
            if (row0 + 3u < args.vocab_size) { logits[row0 + 3u] = o3; if (o3 > best_v) { best_v = o3; best_i = row0 + 3u; } }
        }
    }

    if (lane == 0u) { s_bv[sg] = best_v; s_bi[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bv = (lane < 8u) ? s_bv[lane] : -INFINITY;
        uint bi = (lane < 8u) ? s_bi[lane] : 0u;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { part_val[tgid] = bv; part_idx[tgid] = bi; }
    }
}

kernel void q4_argmax_final_256(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device float*       out_val  [[buffer(2)]],
    device uint*        out_idx  [[buffer(3)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    float bv = part_val[tid];
    uint bi = part_idx[tid];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float rv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint ri = (lane < 8u) ? s_i[lane] : 0u;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(rv, off);
            uint oi = simd_shuffle_xor(ri, off);
            if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0u) { out_val[0] = rv; out_idx[0] = ri; }
    }
}

// ============================================================================
// 3. BATCHED PREFILL & SPECULATIVE KERNELS (Hardware MMA + Exact Qwen4 Math!)
// ============================================================================
struct BatchArgs {
    uint B;
    uint M;
    uint K;
    uint pos0;
    uint max_seq;
    float eps;
    uint add_residual;
    uint _pad;
};

// Embed B tokens -> tile into hidden_hc[B, Q4_HC_DIM]
kernel void q4_embed_batch(
    device const uchar* packed    [[buffer(0)]],
    device const uint*  tokens    [[buffer(1)]],
    device float*       hidden_hc [[buffer(2)]],
    constant BatchArgs& args      [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= args.B) return;
    const ulong tok = (ulong)tokens[tgid];
    device const uchar* ep = packed + tok * ((ulong)Q4_H_G * Q4_NE_GB);
    device float* dst = hidden_hc + (ulong)tgid * (ulong)Q4_HC_DIM;
    for (uint c8 = tid; c8 < Q4_H_T8; c8 += 256u) {
        const uint g = c8 >> 3;
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x), bv = float(sb.y);
#if Q4_NE_BITS == 8u
        device const uchar* qp = ep + Q4_H_SB + c8 * 8u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float val = fma(float(qp[i]), sv, bv);
            uint col = c8 * 8u + i;
            dst[col]             = val;
            dst[Q4_H + col]      = val;
            dst[2u * Q4_H + col] = val;
            dst[3u * Q4_H + col] = val;
        }
#else
        const uint word = ((device const uint*)(ep + Q4_H_SB))[c8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float val = fma(float((word >> (i * 4u)) & 0xFu), sv, bv);
            uint col = c8 * 8u + i;
            dst[col]             = val;
            dst[Q4_H + col]      = val;
            dst[2u * Q4_H + col] = val;
            dst[3u * Q4_H + col] = val;
        }
#endif
    }
}

// Overwrite visual token rows in hidden_hc[B, Q4_HC_DIM] with Qwen4 Vision embeddings [N_vis, Q4_H]
kernel void q4_inject_vision_embeds(
    device const float* vis_embeds [[buffer(0)]], // [N_vis, Q4_H]
    device const uint*  vis_pos    [[buffer(1)]], // [N_vis] chunk-local indices in 0..B
    device float*       hidden_hc  [[buffer(2)]], // [B, Q4_HC_DIM]
    constant uint&      n_vis      [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (tgid >= n_vis) return;
    const uint b = vis_pos[tgid];
    device const float* src = vis_embeds + (ulong)tgid * (ulong)Q4_H;
    device float* dst = hidden_hc + (ulong)b * (ulong)Q4_HC_DIM;
    for (uint i = tid; i < Q4_H; i += 256u) {
        float val = src[i];
        dst[i]             = val;
        dst[Q4_H + i]      = val;
        dst[2u * Q4_H + i] = val;
        dst[3u * Q4_H + i] = val;
    }
}
// Tile: BM=64 x BN=64 x BK=32 (stride=40 half -> bank-free, 12 KB TG SRAM!).
// Grid: (ceil(M/64), ceil(B/64), 1), TG: (256, 1, 1) -> 8 SGs (2x4 tile of 32x16 -> 4x2 of 8x8 MMA!).
template<uint BITS, bool ALIAS = false, bool HALF_X = false>
kernel void q4_gemm_mma_tpl(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    const uint n_base = tgid.x * 64u;
    const uint m_base = tgid.y * 64u;
    if (n_base >= args.M || m_base >= args.B) return;

    const uint K = args.K;
    const uint num_groups = K >> 6;
    const uint sb_bytes = num_groups * 4u;
    const ulong gb = (BITS == 8u) ? 68ul : 36ul;
    const ulong row_bytes = (ulong)num_groups * gb;

    // 16-byte-aligned stride=40 half (80 B = 5 x 16B, 64 * 40 * 2 = 5,120 B each -> 10.2 KB total, 3 TGs/core!)
    threadgroup half As[64 * 40];
    threadgroup half Bs[64 * 40];

    const uint sg_row = (sg >> 2) * 32u; // 0 or 32 (along B/m)
    const uint sg_col = (sg & 3u) * 16u; // 0, 16, 32, 48 (along M/n)

    simdgroup_matrix<float, 8, 8> acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_r = tid >> 2;          // 0..63
    const uint a_c = (tid & 3u) * 8u;   // 0, 8, 16, 24
    const uint gm = m_base + a_r;
    const uint b_r = tid >> 2;          // 0..63
    const uint c_word = tid & 3u;       // 0..3
    const uint gn = n_base + b_r;
    const bool a_valid = (gm < args.B);
    const bool b_valid = (gn < args.M);
    device const uchar* bp = b_valid ? (packed + (ulong)gn * row_bytes) : packed;
    threadgroup half4* a_dst4 = (threadgroup half4*)(As + a_r * 40u + a_c);
    threadgroup half4* b_dst4 = (threadgroup half4*)(Bs + b_r * 40u + c_word * 8u);

    // Group-level K=64 software-pipelined loop: 1 sb load per 64 weights (50% fewer sb loads!)
    // + register-prefetched sub-tile 1 loads overlapped with sub-tile 0 MMA!
    for (uint g = 0u; g < num_groups; ++g) {
        const uint k0 = g << 6;
        // Load sub-tile 0 (k0..k0+32) + prefetch sub-tile 1 (k0+32..k0+64) weights & sb!
        half hsc = half(0.0h), hbi = half(0.0h);
        uint w1_q4 = 0u;
        if (b_valid) {
            const bfloat2 sb = ((device const bfloat2*)bp)[g];
            hsc = half(float(sb.x));
            hbi = half(float(sb.y));
            if constexpr (BITS == 8u) {
                device const uchar* qp = bp + sb_bytes + k0 + c_word * 8u;
                b_dst4[0] = fma(half4(half(qp[0]), half(qp[1]), half(qp[2]), half(qp[3])), hsc, hbi);
                b_dst4[1] = fma(half4(half(qp[4]), half(qp[5]), half(qp[6]), half(qp[7])), hsc, hbi);
            } else {
                device const uint* wp = (device const uint*)(bp + sb_bytes);
                const uint w0_q4 = wp[(k0 >> 3) + c_word];
                w1_q4 = wp[((k0 + 32u) >> 3) + c_word];
                b_dst4[0] = fma(half4(half(w0_q4 & 0xFu), half((w0_q4 >> 4u) & 0xFu), half((w0_q4 >> 8u) & 0xFu), half((w0_q4 >> 12u) & 0xFu)), hsc, hbi);
                b_dst4[1] = fma(half4(half((w0_q4 >> 16u) & 0xFu), half((w0_q4 >> 20u) & 0xFu), half((w0_q4 >> 24u) & 0xFu), half((w0_q4 >> 28u) & 0xFu)), hsc, hbi);
            }
        } else {
            b_dst4[0] = half4(0.0h);
            b_dst4[1] = half4(0.0h);
        }
        half4 a1_0 = half4(0.0h), a1_1 = half4(0.0h);
        if (a_valid) {
            if constexpr (HALF_X) {
                device const half4* src0 = (device const half4*)(((device const half*)X) + (ulong)gm * (ulong)K + (ulong)(k0 + a_c));
                a_dst4[0] = src0[0];
                a_dst4[1] = src0[1];
                device const half4* src1 = src0 + 8;
                a1_0 = src1[0];
                a1_1 = src1[1];
            } else {
                device const float4* src0 = (device const float4*)(((device const float*)X) + (ulong)gm * (ulong)K + (ulong)(k0 + a_c));
                a_dst4[0] = half4(src0[0]);
                a_dst4[1] = half4(src0[1]);
                device const float4* src1 = src0 + 8;
                a1_0 = half4(src1[0]);
                a1_1 = half4(src1[1]);
            }
        } else {
            a_dst4[0] = half4(0.0h);
            a_dst4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-tile 0 MMA (overlaps DRAM latency of prefetched a1_0/a1_1/w1_q4!)
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma[4];
            simdgroup_matrix<half, 8, 8> mb[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(ma[i], As + (sg_row + i * 8u) * 40u + kk, 40u);
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_load(mb[j], Bs + (sg_col + j * 8u) * 40u + kk, 40u, 0, true);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-tile 1 store from registers (0 sb loads, 0 Q4/X DRAM loads!)
        a_dst4[0] = a1_0;
        a_dst4[1] = a1_1;
        if (b_valid) {
            if constexpr (BITS == 8u) {
                device const uchar* qp = bp + sb_bytes + (k0 + 32u) + c_word * 8u;
                b_dst4[0] = fma(half4(half(qp[0]), half(qp[1]), half(qp[2]), half(qp[3])), hsc, hbi);
                b_dst4[1] = fma(half4(half(qp[4]), half(qp[5]), half(qp[6]), half(qp[7])), hsc, hbi);
            } else {
                b_dst4[0] = fma(half4(half(w1_q4 & 0xFu), half((w1_q4 >> 4u) & 0xFu), half((w1_q4 >> 8u) & 0xFu), half((w1_q4 >> 12u) & 0xFu)), hsc, hbi);
                b_dst4[1] = fma(half4(half((w1_q4 >> 16u) & 0xFu), half((w1_q4 >> 20u) & 0xFu), half((w1_q4 >> 24u) & 0xFu), half((w1_q4 >> 28u) & 0xFu)), hsc, hbi);
            }
        } else {
            b_dst4[0] = half4(0.0h);
            b_dst4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-tile 1 MMA
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma[4];
            simdgroup_matrix<half, 8, 8> mb[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(ma[i], As + (sg_row + i * 8u) * 40u + kk, 40u);
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_load(mb[j], Bs + (sg_col + j * 8u) * 40u + kk, 40u, 0, true);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fast path: direct hardware-coalesced simdgroup_store to device Y (0 barriers, 0 TG round-trip!)
    if (m_base + 64u <= args.B && n_base + 64u <= args.M) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_store(
                    acc[i][j],
                    Y + (ulong)(m_base + sg_row + i * 8u) * (ulong)args.M + (ulong)(n_base + sg_col + j * 8u),
                    args.M
                );
            }
        }
        return;
    }

    // Boundary tile fallback via TG-SRAM staging
    threadgroup float* sg_out = ((threadgroup float*)As) + sg * 64u;
    const uint lane = tid & 31u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], sg_out, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3;
                uint lc = e & 7u;
                uint gm = m_base + sg_row + i * 8u + lr;
                uint gn = n_base + sg_col + j * 8u + lc;
                if (gm < args.B && gn < args.M) {
                    Y[(ulong)gm * (ulong)args.M + (ulong)gn] = sg_out[e];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("q4_gemm_mma")]]
kernel void q4_gemm_mma_tpl<Q4_NE_BITS, false, false>(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
);

template [[host_name("q4_gemm_mma_q4")]]
kernel void q4_gemm_mma_tpl<4u, true, false>(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
);

template [[host_name("q4_gemm_mma_f16x")]]
kernel void q4_gemm_mma_tpl<Q4_NE_BITS, false, true>(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
);

template [[host_name("q4_gemm_mma_f16x_q4")]]
kernel void q4_gemm_mma_tpl<4u, true, true>(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
);

// High-intensity 64x128 Hardware-MMA GEMM (Grid: ((M+127)/128, (B+63)/64, 1), TG: (256, 1, 1))
// 15.0 KB TG-SRAM (2 TGs/core), 2x fewer X reads, 2x fewer sb loads, 64-bit coalesced uint2 weight loads!
template <uint BITS, bool TAG, bool HALF_X = false>
kernel void q4_gemm_mma_64x128_tpl(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    const uint n_base = tgid.x * 128u;
    const uint m_base = tgid.y * 64u;
    if (n_base >= args.M || m_base >= args.B) return;

    const uint K = args.K;
    const uint num_groups = K >> 6;
    const uint sb_bytes = num_groups * 4u;
    const ulong gb = (BITS == 8u) ? 68ul : 36ul;
    const ulong row_bytes = (ulong)num_groups * gb;

    threadgroup half As[64 * 40];
    threadgroup half Bs[128 * 40];

    const uint sg_row = (sg >> 2) * 32u; // 0 or 32
    const uint sg_col = (sg & 3u) * 32u; // 0, 32, 64, 96

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    const uint gm = m_base + a_r;
    const uint b_r = tid >> 1;
    const uint b_half = tid & 1u;
    const uint gn = n_base + b_r;
    const bool a_valid = (gm < args.B);
    const bool b_valid = (gn < args.M);
    device const uchar* bp = b_valid ? (packed + (ulong)gn * row_bytes) : packed;
    threadgroup half4* a_dst4 = (threadgroup half4*)(As + a_r * 40u + a_c);
    threadgroup half4* b_dst4 = (threadgroup half4*)(Bs + b_r * 40u + b_half * 16u);

    // Group-level K=64 software-pipelined loop: 1 sb load per 64 weights (50% fewer sb loads!)
    // + register-prefetched sub-tile 1 loads overlapped with sub-tile 0's 64 MMA ops!
    for (uint g = 0u; g < num_groups; ++g) {
        const uint k0 = g << 6;
        half hsc = half(0.0h), hbi = half(0.0h);
        uint2 w2_next = uint2(0u);
        if (b_valid) {
            const bfloat2 sb = ((device const bfloat2*)bp)[g];
            hsc = half(float(sb.x));
            hbi = half(float(sb.y));
            if constexpr (BITS == 8u) {
                device const uchar* qp = bp + sb_bytes + k0 + b_half * 16u;
                #pragma unroll
                for (uint q = 0u; q < 4u; ++q) {
                    b_dst4[q] = fma(half4(half(qp[q*4u]), half(qp[q*4u+1u]), half(qp[q*4u+2u]), half(qp[q*4u+3u])), hsc, hbi);
                }
            } else {
                device const uchar* wp = bp + sb_bytes + (k0 >> 1) + b_half * 8u;
                const uint2 w2 = *(device const uint2*)wp;
                w2_next = *(device const uint2*)(wp + 16u);
                const uint w0 = w2.x;
                b_dst4[0] = fma(half4(half(w0 & 0xFu), half((w0 >> 4u) & 0xFu), half((w0 >> 8u) & 0xFu), half((w0 >> 12u) & 0xFu)), hsc, hbi);
                b_dst4[1] = fma(half4(half((w0 >> 16u) & 0xFu), half((w0 >> 20u) & 0xFu), half((w0 >> 24u) & 0xFu), half((w0 >> 28u) & 0xFu)), hsc, hbi);
                const uint w1 = w2.y;
                b_dst4[2] = fma(half4(half(w1 & 0xFu), half((w1 >> 4u) & 0xFu), half((w1 >> 8u) & 0xFu), half((w1 >> 12u) & 0xFu)), hsc, hbi);
                b_dst4[3] = fma(half4(half((w1 >> 16u) & 0xFu), half((w1 >> 20u) & 0xFu), half((w1 >> 24u) & 0xFu), half((w1 >> 28u) & 0xFu)), hsc, hbi);
            }
        } else {
            b_dst4[0] = half4(0.0h); b_dst4[1] = half4(0.0h); b_dst4[2] = half4(0.0h); b_dst4[3] = half4(0.0h);
        }
        half4 a1_0 = half4(0.0h), a1_1 = half4(0.0h);
        if (a_valid) {
            if constexpr (HALF_X) {
                device const half4* src0 = (device const half4*)(((device const half*)X) + (ulong)gm * (ulong)K + (ulong)(k0 + a_c));
                a_dst4[0] = src0[0];
                a_dst4[1] = src0[1];
                device const half4* src1 = src0 + 8;
                a1_0 = src1[0];
                a1_1 = src1[1];
            } else {
                device const float4* src0 = (device const float4*)(((device const float*)X) + (ulong)gm * (ulong)K + (ulong)(k0 + a_c));
                a_dst4[0] = half4(src0[0]);
                a_dst4[1] = half4(src0[1]);
                device const float4* src1 = src0 + 8;
                a1_0 = half4(src1[0]);
                a1_1 = half4(src1[1]);
            }
        } else {
            a_dst4[0] = half4(0.0h);
            a_dst4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-tile 0 MMA (overlaps DRAM latency of prefetched a1_0/a1_1/w2_next!)
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma[4];
            simdgroup_matrix<half, 8, 8> mb[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(ma[i], As + (sg_row + i * 8u) * 40u + kk, 40u);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(mb[j], Bs + (sg_col + j * 8u) * 40u + kk, 40u, 0, true);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-tile 1 store from registers (0 sb loads, 0 Q4/X DRAM loads!)
        a_dst4[0] = a1_0;
        a_dst4[1] = a1_1;
        if (b_valid) {
            if constexpr (BITS == 8u) {
                device const uchar* qp = bp + sb_bytes + (k0 + 32u) + b_half * 16u;
                #pragma unroll
                for (uint q = 0u; q < 4u; ++q) {
                    b_dst4[q] = fma(half4(half(qp[q*4u]), half(qp[q*4u+1u]), half(qp[q*4u+2u]), half(qp[q*4u+3u])), hsc, hbi);
                }
            } else {
                const uint w0 = w2_next.x;
                b_dst4[0] = fma(half4(half(w0 & 0xFu), half((w0 >> 4u) & 0xFu), half((w0 >> 8u) & 0xFu), half((w0 >> 12u) & 0xFu)), hsc, hbi);
                b_dst4[1] = fma(half4(half((w0 >> 16u) & 0xFu), half((w0 >> 20u) & 0xFu), half((w0 >> 24u) & 0xFu), half((w0 >> 28u) & 0xFu)), hsc, hbi);
                const uint w1 = w2_next.y;
                b_dst4[2] = fma(half4(half(w1 & 0xFu), half((w1 >> 4u) & 0xFu), half((w1 >> 8u) & 0xFu), half((w1 >> 12u) & 0xFu)), hsc, hbi);
                b_dst4[3] = fma(half4(half((w1 >> 16u) & 0xFu), half((w1 >> 20u) & 0xFu), half((w1 >> 24u) & 0xFu), half((w1 >> 28u) & 0xFu)), hsc, hbi);
            }
        } else {
            b_dst4[0] = half4(0.0h); b_dst4[1] = half4(0.0h); b_dst4[2] = half4(0.0h); b_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-tile 1 MMA
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma[4];
            simdgroup_matrix<half, 8, 8> mb[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(ma[i], As + (sg_row + i * 8u) * 40u + kk, 40u);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(mb[j], Bs + (sg_col + j * 8u) * 40u + kk, 40u, 0, true);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m_base + 64u <= args.B && n_base + 128u <= args.M) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(
                    acc[i][j],
                    Y + (ulong)(m_base + sg_row + i * 8u) * (ulong)args.M + (ulong)(n_base + sg_col + j * 8u),
                    args.M
                );
            }
        }
        return;
    }

    threadgroup float* sg_out = ((threadgroup float*)As) + sg * 64u;
    const uint lane = tid & 31u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], sg_out, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3;
                uint lc = e & 7u;
                uint gm = m_base + sg_row + i * 8u + lr;
                uint gn = n_base + sg_col + j * 8u + lc;
                if (gm < args.B && gn < args.M) {
                    Y[(ulong)gm * (ulong)args.M + (ulong)gn] = sg_out[e];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("q4_gemm_mma_64x128")]]
kernel void q4_gemm_mma_64x128_tpl<Q4_NE_BITS, false, false>(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
);

template [[host_name("q4_gemm_mma_64x128_q4")]]
kernel void q4_gemm_mma_64x128_tpl<4u, true, false>(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
);

template [[host_name("q4_gemm_mma_64x128_f16x")]]
kernel void q4_gemm_mma_64x128_tpl<Q4_NE_BITS, false, true>(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
);

template [[host_name("q4_gemm_mma_64x128_f16x_q4")]]
kernel void q4_gemm_mma_64x128_tpl<4u, true, true>(
    device const uchar* packed [[buffer(0)]],
    device const void*  X      [[buffer(1)]],
    device float*       Y      [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
);

// Bank-free Hardware MMA FP16 GEMM: Y[B, M] = X[B, K] @ W^T[M, K] (W FP16, for router [257,2048] & in_proj_a/b [32,2048])
// Grid: (ceil(M/64), ceil(B/64), 1), TG: (256, 1, 1) -> replaces 32,896 tiny TGs with 10 MMA TGs!
kernel void q4_fp16_gemm_batch(
    device const half*  W    [[buffer(0)]],
    device const float* X    [[buffer(1)]],
    device float*       Y    [[buffer(2)]],
    constant BatchArgs& args [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint n_base = tgid.x * 64u;
    const uint m_base = tgid.y * 64u;
    if (n_base >= args.M || m_base >= args.B) return;

    const uint K = args.K;
    threadgroup half As[64 * 40];
    threadgroup half Bs[64 * 40];

    const uint sg_row = (sg >> 2) * 32u;
    const uint sg_col = (sg & 3u) * 16u;

    simdgroup_matrix<float, 8, 8> acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r = tid >> 2;
    const uint c = (tid & 3u) * 8u;
    const uint gm = m_base + r;
    const uint gn = n_base + r;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        threadgroup half* adst = As + r * 40u + c;
        if (gm < args.B) {
            device const float4* src = (device const float4*)(X + (ulong)gm * (ulong)K + (ulong)(k0 + c));
            float4 v0 = src[0], v1 = src[1];
            adst[0] = half(v0.x); adst[1] = half(v0.y); adst[2] = half(v0.z); adst[3] = half(v0.w);
            adst[4] = half(v1.x); adst[5] = half(v1.y); adst[6] = half(v1.z); adst[7] = half(v1.w);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) adst[i] = half(0.0h);
        }

        threadgroup half* bdst = Bs + r * 40u + c;
        if (gn < args.M) {
            device const half4* src = (device const half4*)(W + (ulong)gn * (ulong)K + (ulong)(k0 + c));
            ((threadgroup half4*)bdst)[0] = src[0];
            ((threadgroup half4*)bdst)[1] = src[1];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) bdst[i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma[4];
            simdgroup_matrix<half, 8, 8> mb[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(ma[i], As + (sg_row + i * 8u) * 40u + kk, 40u);
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_load(mb[j], Bs + (sg_col + j * 8u) * 40u + kk, 40u, 0, true);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_out = ((threadgroup float*)As) + sg * 64u;
    const uint lane = tid & 31u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], sg_out, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3;
                uint lc = e & 7u;
                uint rm = m_base + sg_row + i * 8u + lr;
                uint rn = n_base + sg_col + j * 8u + lc;
                if (rm < args.B && rn < args.M) {
                    Y[(ulong)rm * (ulong)args.M + (ulong)rn] = sg_out[e];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Group RMSNorm on [B, 4, Q4_H]: Grid (4, B, 1), TG (256, 1, 1) — writes both FP32 + FP16 shadow!
kernel void q4_hc_norm_batch(
    device const float* hidden_hc    [[buffer(0)]],
    device const float* hc_norm      [[buffer(1)]],
    device float*       out_norm     [[buffer(2)]],
    constant BatchArgs& args         [[buffer(3)]],
    device half*        out_norm_f16 [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint s = tgid.x;
    const uint b = tgid.y;
    if (s >= 4u || b >= args.B) return;
    threadgroup float s_aux[8];
    const ulong sb = (ulong)b * (ulong)Q4_HC_DIM + (ulong)s * (ulong)Q4_H;
    const uint ws = s * Q4_H;

    float4 v0[Q4_H_PASSES], v1[Q4_H_PASSES];
    float sq_l = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < Q4_H_PASSES; ++p) {
        const uint off = p * 2048u + tid * 8u;
        if (off < Q4_H) {
            device const float4* xp = (device const float4*)(hidden_hc + sb + (ulong)off);
            v0[p] = xp[0]; v1[p] = xp[1];
            sq_l += dot(v0[p], v0[p]) + dot(v1[p], v1[p]);
        }
    }
    float sq = simd_sum(sq_l);
    if (lane == 0u) s_aux[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_aux[0] = rsqrt(tot / float(Q4_H) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_aux[0];
    #pragma unroll
    for (uint p = 0u; p < Q4_H_PASSES; ++p) {
        const uint off = p * 2048u + tid * 8u;
        if (off < Q4_H) {
            const ulong xbase = sb + (ulong)off;
            device const float4* wp = (device const float4*)(hc_norm + ws + off);
            float4 o0 = v0[p] * inv_rms * wp[0];
            float4 o1 = v1[p] * inv_rms * wp[1];
            ((device float4*)(out_norm + xbase))[0] = o0;
            ((device float4*)(out_norm + xbase))[1] = o1;
            ((device half4*)(out_norm_f16 + xbase))[0] = half4(o0);
            ((device half4*)(out_norm_f16 + xbase))[1] = half4(o1);
        }
    }
}

// Split hc_down[B, out_rows] -> w_low[B, Q4_HC_LR] = silu(down/4), inject[B, 4] = 2*sigmoid(down[Q4_HC_LR..]/4)
// Grid (B, 1, 1), TG (256, 1, 1)
kernel void q4_hc_silu_inject_batch(
    device const float* down   [[buffer(0)]],
    device half*        w_low  [[buffer(1)]],
    device float*       inject [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    if (tgid >= args.B) return;
    const uint out_rows = args.M; // Q4_HC_DOWN_OUT or Q4_HC_LR
    const ulong base = (ulong)tgid * (ulong)out_rows;
    for (uint c = tid; c < Q4_HC_LR; c += 256u) {
        w_low[(ulong)tgid * (ulong)Q4_HC_LR + (ulong)c] = half(silu_f(down[base + (ulong)c] * 0.25f));
    }
    if (out_rows == Q4_HC_DOWN_OUT && tid < 4u) {
        inject[(ulong)tgid * 4ul + (ulong)tid] = 2.0f * sigmoid_f(down[base + (ulong)Q4_HC_LR + (ulong)tid] * 0.25f);
    }
}

// Combine w_up[B, Q4_HC_DIM] + normed[B, Q4_HC_DIM] -> x_out[B, Q4_H] + x_out_f16[B, Q4_H]: Grid (ceil(Q4_H_V4/256), B, 1), TG (256, 1, 1)
kernel void q4_hc_combine_batch(
    device const float* w_up      [[buffer(0)]],
    device const float* normed    [[buffer(1)]],
    device float*       x_out     [[buffer(2)]],
    constant BatchArgs& args      [[buffer(3)]],
    device half*        x_out_f16 [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint j4 = tgid.x * 256u + tid;
    const uint b = tgid.y;
    if (j4 >= Q4_H_V4 || b >= args.B) return;
    const ulong base4 = (ulong)b * (ulong)Q4_HC_V4 + (ulong)j4;
    device const float4* w4 = (device const float4*)w_up;
    device const float4* n4 = (device const float4*)normed;
    float4 s0 = w4[base4],                       n0 = n4[base4];
    float4 s1 = w4[base4 + (ulong)Q4_H_V4],      n1 = n4[base4 + (ulong)Q4_H_V4];
    float4 s2 = w4[base4 + 2ul * (ulong)Q4_H_V4], n2 = n4[base4 + 2ul * (ulong)Q4_H_V4];
    float4 s3 = w4[base4 + 3ul * (ulong)Q4_H_V4], n3 = n4[base4 + 3ul * (ulong)Q4_H_V4];
    float4 sum = (1.0f / (1.0f + exp(-s0))) * n0
               + (1.0f / (1.0f + exp(-s1))) * n1
               + (1.0f / (1.0f + exp(-s2))) * n2
               + (1.0f / (1.0f + exp(-s3))) * n3;
    float4 res = sum * 0.25f;
    const ulong out4 = (ulong)b * (ulong)Q4_H_V4 + (ulong)j4;
    ((device float4*)x_out)[out4] = res;
    ((device half4*)x_out_f16)[out4] = half4(res);
}

// Inject-add: hidden_hc[b, s, j] += block_out[b, j] * inject[b, s]: Grid (ceil(Q4_H_V4/256), B, 1), TG (256, 1, 1)
kernel void q4_hc_inject_add_batch(
    device float*       hidden_hc [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* inject    [[buffer(2)]],
    constant BatchArgs& args      [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint j4 = tgid.x * 256u + tid;
    const uint b = tgid.y;
    if (j4 >= Q4_H_V4 || b >= args.B) return;
    const float4 v = ((device const float4*)block_out)[(ulong)b * (ulong)Q4_H_V4 + (ulong)j4];
    const float4 inj = ((device const float4*)inject)[b];
    const ulong hb4 = (ulong)b * (ulong)Q4_HC_V4 + (ulong)j4;
    device float4* h4 = (device float4*)hidden_hc;
    h4[hb4]                        += v * inj.x;
    h4[hb4 + (ulong)Q4_H_V4]       += v * inj.y;
    h4[hb4 + 2ul * (ulong)Q4_H_V4] += v * inj.z;
    h4[hb4 + 3ul * (ulong)Q4_H_V4] += v * inj.w;
}

// PLE Layer batched post-projection (runs sequentially over b=0..B for exact dilated conv1d state!)
// Grid (4, 1, 1) -> 1 TG per stream s=0..3, TG (256, 1, 1)
kernel void q4_ple_apply_batch(
    device float*       hidden_hc      [[buffer(0)]],
    device const float* ple_key_raw    [[buffer(1)]],
    device const float* ple_val        [[buffer(2)]],
    device const float* norm_key       [[buffer(3)]],
    device const float* norm_qry       [[buffer(4)]],
    device const float* norm_conv      [[buffer(5)]],
    device const float* conv_w         [[buffer(6)]],
    device float*       ple_conv_state [[buffer(7)]],
    constant BatchArgs& args           [[buffer(8)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    if (tgid >= 4u) return;
    threadgroup float s_aux[8];
    threadgroup float s_aux2[8];
    threadgroup float s_sc[4];
    const uint s = tgid;
    const uint sbase = s * Q4_H;

    for (uint b = 0u; b < args.B; ++b) {
        const uint pos = args.pos0 + b;
        const ulong b_hc = (ulong)b * (ulong)Q4_HC_DIM + (ulong)sbase;
        float4 k0[Q4_H_PASSES], k1[Q4_H_PASSES], q0[Q4_H_PASSES], q1[Q4_H_PASSES];
        float ksq_l = 0.0f, qsq_l = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
            const uint off = p * 2048u + tid * 8u;
            if (off < Q4_H) {
                device const float4* kp = (device const float4*)(ple_key_raw + b_hc + (ulong)off);
                device const float4* qp = (device const float4*)(hidden_hc + b_hc + (ulong)off);
                k0[p] = kp[0]; k1[p] = kp[1];
                q0[p] = qp[0]; q1[p] = qp[1];
                ksq_l += dot(k0[p], k0[p]) + dot(k1[p], k1[p]);
                qsq_l += dot(q0[p], q0[p]) + dot(q1[p], q1[p]);
            }
        }
        float ksq = simd_sum(ksq_l);
        float qsq = simd_sum(qsq_l);
        if (lane == 0u) { s_aux[sg] = ksq; s_aux2[sg] = qsq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tk = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            float tq = simd_sum((lane < 8u) ? s_aux2[lane] : 0.0f);
            if (lane == 0u) {
                s_sc[0] = rsqrt(tk / float(Q4_H) + args.eps);
                s_sc[1] = rsqrt(tq / float(Q4_H) + args.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dp_l = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
            const uint off = p * 2048u + tid * 8u;
            if (off < Q4_H) {
                const uint wbase = sbase + off;
                device const float4* nkp = (device const float4*)(norm_key + wbase);
                device const float4* nqp = (device const float4*)(norm_qry + wbase);
                float4 kn0 = k0[p] * s_sc[0] * nkp[0], kn1 = k1[p] * s_sc[0] * nkp[1];
                float4 qn0 = q0[p] * s_sc[1] * nqp[0], qn1 = q1[p] * s_sc[1] * nqp[1];
                dp_l += dot(kn0, qn0) + dot(kn1, qn1);
            }
        }
        float dp = simd_sum(dp_l);
        if (lane == 0u) s_aux[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float td = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) {
                float g_raw = td * rsqrt(float(Q4_H));
                float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
                s_sc[2] = sigmoid_f(sqrt(max(fabs(g_raw), 1e-6f)) * sgn);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gate_val = s_sc[2];
        float4 g0[Q4_H_PASSES], g1[Q4_H_PASSES];
        float gsq_l = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
            const uint off = p * 2048u + tid * 8u;
            if (off < Q4_H) {
                device const float4* vp = (device const float4*)(ple_val + (ulong)b * (ulong)Q4_H + (ulong)off);
                g0[p] = vp[0] * gate_val;
                g1[p] = vp[1] * gate_val;
                gsq_l += dot(g0[p], g0[p]) + dot(g1[p], g1[p]);
            }
        }
        float gsq = simd_sum(gsq_l);
        if (lane == 0u) s_aux[sg] = gsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tg = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_sc[3] = rsqrt(tg / float(Q4_H) + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r0 = pos % 9u;
        const uint r1 = (pos + 3u) % 9u;
        const uint r2 = (pos + 6u) % 9u;
        #pragma unroll
        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
            const uint off = p * 2048u + tid * 8u;
            if (off < Q4_H) {
                const uint wbase = sbase + off;
                const ulong base = b_hc + (ulong)off;
                device const float4* ncp = (device const float4*)(norm_conv + wbase);
                float4 c0 = g0[p] * s_sc[3] * ncp[0], c1 = g1[p] * s_sc[3] * ncp[1];
                float g_arr[8] = { g0[p].x, g0[p].y, g0[p].z, g0[p].w, g1[p].x, g1[p].y, g1[p].z, g1[p].w };
                float c_arr[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const uint ch = wbase + i;
                    device float* hist = ple_conv_state + (ulong)ch * 9ul;
                    device const float* cw = conv_w + (ulong)ch * 4ul;
                    float cin = c_arr[i];
                    float cv = silu_f(fma(hist[r0], cw[0], fma(hist[r1], cw[1], fma(hist[r2], cw[2], cin * cw[3]))));
                    hist[r0] = cin;
                    hidden_hc[base + i] += g_arr[i] + cv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Race-free batched causal conv1d + silu + exact conv_state ring update (Grid: Q4_DN_QKV_DIM/256 TGs x 256 threads)
kernel void q4_deltanet_conv_batch(
    device const float* qkv        [[buffer(0)]], // [B, Q4_DN_QKV_DIM]
    device const float* conv_w     [[buffer(1)]], // [Q4_DN_QKV_DIM, 4]
    device float*       conv_state [[buffer(2)]], // [Q4_DN_QKV_DIM, 4]
    device float*       qkv_conv   [[buffer(3)]], // [B, Q4_DN_QKV_DIM]
    constant BatchArgs& args       [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid * 256u + tid;
    if (ch >= Q4_DN_QKV_DIM) return;
    device float* hs = conv_state + (ulong)ch * 4ul;
    device const float* cw = conv_w + (ulong)ch * 4ul;
    const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    uint pos = args.pos0;
    float h0 = hs[pos & 3u];
    float h1 = hs[(pos + 1u) & 3u];
    float h2 = hs[(pos + 2u) & 3u];

    for (uint b = 0u; b < args.B; ++b) {
        float x_new = qkv[(ulong)b * (ulong)Q4_DN_QKV_DIM + (ulong)ch];
        qkv_conv[(ulong)b * (ulong)Q4_DN_QKV_DIM + (ulong)ch] = silu_f(fma(h0, w0, fma(h1, w1, fma(h2, w2, x_new * w3))));
        hs[(pos + 3u) & 3u] = x_new;
        h0 = h1;
        h1 = h2;
        h2 = x_new;
        pos += 1u;
    }
}

// High-throughput 8-token TG-SRAM tiled DeltaNet recurrence (Grid: Q4_DN_NV*4 TGs, TG: 256 threads)
kernel void q4_deltanet_batch(
    device const float* qkv_conv   [[buffer(0)]],
    device const float* a_in       [[buffer(1)]],
    device const float* b_in       [[buffer(2)]],
    device const float* a_log      [[buffer(3)]],
    device const float* dt_bias    [[buffer(4)]],
    device float*       s_state    [[buffer(5)]],
    device float*       attn_out   [[buffer(6)]], // [B, Q4_DN_VDIM]
    constant BatchArgs& args       [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (tgid >= Q4_DN_NV * 4u) return;
    const uint hv = tgid >> 2;
    const uint dv_chunk = tgid & 3u;
    const uint dv_base = dv_chunk * 32u;
    const uint hk = hv / Q4_DN_K_RATIO;

    threadgroup float4 q_tile[8][32];
    threadgroup float4 k_tile[8][32];
    threadgroup float  v_tile[8][32];
    threadgroup float  g_tile[8];
    threadgroup float  beta_tile[8];

    const float neg_exp_a = -exp(a_log[hv]);
    const float dtb = dt_bias[hv];

    device float4* S_head = (device float4*)(s_state + (ulong)hv * (128ul * 128ul));
    const uint dv0 = dv_base + sg;
    const uint dv1 = dv_base + 8u + sg;
    const uint dv2 = dv_base + 16u + sg;
    const uint dv3 = dv_base + 24u + sg;

    float4 sv0 = S_head[dv0 * 32u + lane];
    float4 sv1 = S_head[dv1 * 32u + lane];
    float4 sv2 = S_head[dv2 * 32u + lane];
    float4 sv3 = S_head[dv3 * 32u + lane];

    const uint B = args.B;
    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint b_cnt = min(8u, B - b0);
        if (sg < b_cnt) {
            const uint bt = b0 + sg;
            const ulong qkv_off = (ulong)bt * (ulong)Q4_DN_QKV_DIM;
            float4 qv = ((device const float4*)(qkv_conv + qkv_off + (ulong)(hk * 128u)))[lane];
            float4 kv = ((device const float4*)(qkv_conv + qkv_off + (ulong)(2048u + hk * 128u)))[lane];
            float tq = simd_sum(dot(qv, qv));
            float tk = simd_sum(dot(kv, kv));
            q_tile[sg][lane] = qv * (rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f));
            k_tile[sg][lane] = kv * (rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f));
            v_tile[sg][lane] = qkv_conv[qkv_off + (ulong)(4096u + hv * 128u + dv_base + lane)];
            if (lane == 0u) {
                g_tile[sg]    = exp(neg_exp_a * softplus_f(a_in[bt * Q4_DN_NV + hv] + dtb));
                beta_tile[sg] = sigmoid_f(b_in[bt * Q4_DN_NV + hv]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < b_cnt; ++t) {
            const float g = g_tile[t];
            const float beta = beta_tile[t];
            const float4 q4 = q_tile[t][lane];
            const float4 k4 = k_tile[t][lane];

            sv0 *= g;
            float d0 = (v_tile[t][sg] - simd_sum(dot(sv0, k4))) * beta;
            sv0 = fma(k4, float4(d0), sv0);
            float o0 = simd_sum(dot(sv0, q4));

            sv1 *= g;
            float d1 = (v_tile[t][8u + sg] - simd_sum(dot(sv1, k4))) * beta;
            sv1 = fma(k4, float4(d1), sv1);
            float o1 = simd_sum(dot(sv1, q4));

            sv2 *= g;
            float d2 = (v_tile[t][16u + sg] - simd_sum(dot(sv2, k4))) * beta;
            sv2 = fma(k4, float4(d2), sv2);
            float o2 = simd_sum(dot(sv2, q4));

            sv3 *= g;
            float d3 = (v_tile[t][24u + sg] - simd_sum(dot(sv3, k4))) * beta;
            sv3 = fma(k4, float4(d3), sv3);
            float o3 = simd_sum(dot(sv3, q4));

            if (lane == 0u) {
                device float* dst = attn_out + (ulong)(b0 + t) * (ulong)Q4_DN_VDIM + (ulong)(hv * 128u);
                dst[dv0] = o0;
                dst[dv1] = o1;
                dst[dv2] = o2;
                dst[dv3] = o3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    S_head[dv0 * 32u + lane] = sv0;
    S_head[dv1 * 32u + lane] = sv1;
    S_head[dv2 * 32u + lane] = sv2;
    S_head[dv3 * 32u + lane] = sv3;
}

// Zero-barrier SIMD-only float4 Gated RMSNorm on DeltaNet output: Grid (ceil(Q4_DN_NV/8), B, 1), TG (256, 1, 1)
kernel void q4_deltanet_norm_batch(
    device float*       attn_out     [[buffer(0)]], // in-place [B, Q4_DN_VDIM]
    device const float* z            [[buffer(1)]],
    device const float* norm_w       [[buffer(2)]],
    constant BatchArgs& args         [[buffer(3)]],
    device half*        attn_out_f16 [[buffer(4)]], // [B, Q4_DN_VDIM] FP16 shadow
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid.x * 8u + sg;
    const uint b = tgid.y;
    if (hv >= Q4_DN_NV || b >= args.B) return;
    const ulong base4 = (ulong)b * (ulong)(Q4_DN_VDIM / 4u) + (ulong)hv * 32ul + (ulong)lane;
    float4 v = ((device float4*)attn_out)[base4];
    float4 z4 = ((device const float4*)z)[base4];
    float4 w4 = ((device const float4*)norm_w)[lane];
    float sq = simd_sum(dot(v, v));
    float inv_rms = rsqrt(sq / 128.0f + args.eps);
#if Q4_OUTPUT_GATE_SIGMOID
    float4 gate_act = 1.0f / (1.0f + exp(-z4));
#else
    float4 gate_act = z4 / (1.0f + exp(-z4));
#endif
    float4 out4 = v * inv_rms * w4 * gate_act;
    ((device float4*)attn_out)[base4] = out4;
    ((device half4*)attn_out_f16)[base4] = half4(out4);
}

// Full-Attn Q/K norm + RoPE(64) + KV cache write (Grid: (Q4_FA_PREP_N, B, 1), TG: (256, 1, 1))
kernel void q4_fa_qk_rope_batch(
    device const float* q_raw     [[buffer(0)]], // [B, Q4_FA_QRAW_DIM]
    device const float* k_raw     [[buffer(1)]], // [B, 512]
    device const float* v_raw     [[buffer(2)]], // [B, 512]
    device const float* q_norm    [[buffer(3)]], // [256]
    device const float* k_norm    [[buffer(4)]], // [256]
    device float*       q_rope    [[buffer(5)]], // [B, Q4_FA_Q_DIM]
    device half*        k_cache   [[buffer(6)]], // [2, max_seq, 256]
    device half*        v_cache   [[buffer(7)]], // [2, max_seq, 256]
    constant BatchArgs& args      [[buffer(8)]],
    device const uint*  mrope_pos [[buffer(9)]], // optional [B, 3] (t, h, w) when args._pad != 0
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.y;
    if (tgid.x >= Q4_FA_PREP_N || b >= args.B) return;
    threadgroup float s_buf[256];
    threadgroup float s_aux[8];
    const bool is_q = (tgid.x < Q4_FA_NH);
    const uint h = is_q ? tgid.x : (tgid.x - Q4_FA_NH);
    const uint pos = args.pos0 + b;

    float v = is_q ? q_raw[(ulong)b * (ulong)Q4_FA_QRAW_DIM + (ulong)(h * 512u + tid)]
                   : k_raw[(ulong)b * 512ul  + (ulong)(h * 256u + tid)];
    float sq = simd_sum(v * v);
    if (lane == 0u) s_aux[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_aux[0] = rsqrt(tot / 256.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    s_buf[tid] = v * s_aux[0] * (is_q ? q_norm[tid] : k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = s_buf[tid];
    if (tid < Q4_ROTARY_DIM) {
        uint idx = (tid < Q4_ROPE_HALF) ? tid : (tid - Q4_ROPE_HALF);
        float rp = float(pos);
        if (args._pad != 0u) {
            const ulong mb = (ulong)b * 3ul;
            if ((idx % 3u) == 1u && idx < 33u) {
                rp = float(mrope_pos[mb + 1ul]);
            } else if ((idx % 3u) == 2u && idx < 30u) {
                rp = float(mrope_pos[mb + 2ul]);
            } else {
                rp = float(mrope_pos[mb]);
            }
        }
        float ang = rp * Q4_ROPE_INV_FREQ[idx];
        if (tid < Q4_ROPE_HALF) {
            out_v = s_buf[tid] * cos(ang) - s_buf[tid + Q4_ROPE_HALF] * sin(ang);
        } else {
            out_v = s_buf[tid] * cos(ang) + s_buf[idx] * sin(ang);
        }
    }
    if (is_q) {
        q_rope[(ulong)b * (ulong)Q4_FA_Q_DIM + (ulong)(h * 256u + tid)] = out_v;
    } else {
        const float kv_v = v_raw[(ulong)b * 512ul + (ulong)(h * 256u + tid)];
        if (args.M == 0u) {
            // Flat FP16 KV cache (MTP 1-layer prefill)
            const ulong coff = ((ulong)h * (ulong)args.max_seq + (ulong)pos) * 256ul + (ulong)tid;
            k_cache[coff] = half(out_v);
            v_cache[coff] = half(kv_v);
            return;
        }
        const uint p_idx = pos >> 8;
        const uint t_in = pos & 255u;
        device uchar* kp_raw = (device uchar*)(((device const ulong*)k_cache)[p_idx]);
        device uchar* vp_raw = (device uchar*)(((device const ulong*)v_cache)[p_idx]);
        const ulong coff = ((ulong)h * 256ul + (ulong)t_in) * 256ul + (ulong)tid;
#if Q4_KV_Q4
        float k_min = clamp(simd_min(out_v), -65000.0f, 65000.0f);
        float k_max = clamp(simd_max(out_v), -65000.0f, 65000.0f);
        float v_min = clamp(simd_min(kv_v), -65000.0f, 65000.0f);
        float v_max = clamp(simd_max(kv_v), -65000.0f, 65000.0f);
        half k_sc_h = half((k_max - k_min > 1e-12f) ? ((k_max - k_min) * (1.0f / 15.0f)) : 0.0f);
        half k_mn_h = half(k_min);
        half v_sc_h = half((v_max - v_min > 1e-12f) ? ((v_max - v_min) * (1.0f / 15.0f)) : 0.0f);
        half v_mn_h = half(v_min);
        float k_inv = (float(k_sc_h) > 1e-12f) ? (1.0f / float(k_sc_h)) : 0.0f;
        float v_inv = (float(v_sc_h) > 1e-12f) ? (1.0f / float(v_sc_h)) : 0.0f;
        uint k_q = (uint)rint(clamp((out_v - float(k_mn_h)) * k_inv, 0.0f, 15.0f));
        uint v_q = (uint)rint(clamp((kv_v - float(v_mn_h)) * v_inv, 0.0f, 15.0f));
        uint k_q_hi = simd_shuffle_xor(k_q, 1u);
        uint v_q_hi = simd_shuffle_xor(v_q, 1u);
        if ((tid & 1u) == 0u) {
            const ulong boff = ((ulong)h * 256ul + (ulong)t_in) * 128ul + (ulong)(tid >> 1);
            kp_raw[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
            vp_raw[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
        }
        if (lane == 0u) {
            const ulong soff = ((ulong)h * 256ul + (ulong)t_in) * 8ul + (ulong)sg;
            ((device half2*)(kp_raw + 65536ul))[soff] = half2(k_sc_h, k_mn_h);
            ((device half2*)(vp_raw + 65536ul))[soff] = half2(v_sc_h, v_mn_h);
        }
#elif Q4_KV_INT8
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_am = simd_max(abs(out_v));
        float v_am = simd_max(abs(kv_v));
        if (lane == 0u) { s_aux[sg] = k_am; s_buf[sg] = v_am; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint grp = tid >> 6;
        float k_max = max(s_aux[grp * 2u], s_aux[grp * 2u + 1u]);
        float v_max = max(s_buf[grp * 2u], s_buf[grp * 2u + 1u]);
        float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
        float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
        ((device char*)kp_raw)[coff] = (char)rint(clamp(out_v * k_inv, -127.0f, 127.0f));
        ((device char*)vp_raw)[coff] = (char)rint(clamp(kv_v * v_inv, -127.0f, 127.0f));
        if ((tid & 63u) == 0u) {
            const ulong soff = ((ulong)h * 256ul + (ulong)t_in) * 4ul + (ulong)grp;
            ((device float*)(kp_raw + 131072ul))[soff] = k_max * (1.0f / 127.0f);
            ((device float*)(vp_raw + 131072ul))[soff] = v_max * (1.0f / 127.0f);
        }
#else
        ((device half*)kp_raw)[coff] = half(out_v);
        ((device half*)vp_raw)[coff] = half(kv_v);
#endif
    }
}

// Pass 1: QSA Indexer raw_k store for batch B (Grid: (B, 1, 1), TG: (128, 1, 1))
// Each TG b = tgid writes idx_raw_k for pos = args.pos0 + b
kernel void q4_fa_idx_raw_batch(
    device const float* idx_qk    [[buffer(0)]], // [B, 640]
    device const float* idx_knorm [[buffer(1)]], // [128] (unused in pass 1, kept for ABI compat)
    device half*        idx_raw_k [[buffer(2)]], // [max_seq, 128]
    device half*        idx_blk_k [[buffer(3)]], // [max_seq/4, 128] (unused in pass 1, kept for ABI compat)
    constant BatchArgs& args      [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= args.B) return;
    const uint pos = args.pos0 + b;
    float rk = idx_qk[(ulong)b * 640ul + 512ul + (ulong)tid];
    const bool is_flat_mtp = (args.add_residual != 0u);
    device const ulong* raw_pages = (device const ulong*)idx_raw_k;
    device half* raw_p = is_flat_mtp ? idx_raw_k : (device half*)raw_pages[pos >> 8];
    const uint r_pos = is_flat_mtp ? pos : (pos & 255u);
    raw_p[(ulong)r_pos * 128ul + (ulong)tid] = half(rk);
}

// Pass 2: QSA Indexer pooled block_k update (Grid: (num_blks, 1, 1), TG: (128, 1, 1))
// TG bi = tgid handles completed block blk = (args.pos0 / 4) + bi
kernel void q4_fa_idx_blk_batch(
    device const float* idx_qk    [[buffer(0)]], // [B, 640] (unused, kept for ABI compat)
    device const float* idx_knorm [[buffer(1)]], // [128]
    device half*        idx_raw_k [[buffer(2)]], // [max_seq, 128]
    device half*        idx_blk_k [[buffer(3)]], // [max_seq/4, 128]
    constant BatchArgs& args      [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float s_buf[128];
    threadgroup float s_aux[4];
    const uint bi = tgid;
    const uint first_blk = args.pos0 / Q4_IDX_COMPRESS;
    const uint end_blk = (args.pos0 + args.B) / Q4_IDX_COMPRESS;
    const uint num_blks = end_blk - first_blk;
    if (bi >= num_blks) return;
    const uint blk = first_blk + bi;
    const bool is_flat_mtp = (args.add_residual != 0u);
    device const ulong* raw_pages = (device const ulong*)idx_raw_k;
    device const ulong* blk_pages = (device const ulong*)idx_blk_k;

    // Read 4 raw_k rows for this block and pool
    // Each row corresponds to a token position within the block
    float pooled[4];
    for (uint r = 0; r < 4; ++r) {
        uint pos = blk * Q4_IDX_COMPRESS + r;
        device half* raw_p = is_flat_mtp ? idx_raw_k : (device half*)raw_pages[pos >> 8];
        const uint r_pos = is_flat_mtp ? pos : (pos & 255u);
        pooled[r] = float(raw_p[(ulong)r_pos * 128ul + (ulong)tid]);
    }
    // Average the 4 rows
    float avg = 0.25f * (pooled[0] + pooled[1] + pooled[2] + pooled[3]);
    float psq = simd_sum(avg * avg);
    if (lane == 0u) s_aux[sg] = psq;
    s_buf[tid] = avg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
        s_aux[0] = rsqrt(tot / 128.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_buf[tid] = s_buf[tid] * s_aux[0] * idx_knorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    if (is_flat_mtp) {
        idx_blk_k[(ulong)blk * 128ul + (ulong)tid] = half(ov);
    } else {
        device half* blk_p = (device half*)blk_pages[blk >> 6];
        blk_p[(ulong)(blk & 63u) * 128ul + (ulong)tid] = half(ov);
    }
}

// Full-Attn Causal Zero-Spill Hardware-MMA GQA-8 FlashAttention-2 + Sigmoid Gate for batch B
// Grid: (2, ceil(B / 4), 1), TG: (256, 1, 1) -> 1 TG = 1 KV head x 4 tokens x 8 Q heads = 32 query rows (32x KV reuse!)
// 2 SGs cooperate per token (d_half = sg & 1 splits D=256 into 128+128 -> only 16 q_mat + 16 o_mat tiles/SG -> ZERO register spill!)
// TG-SRAM: 8,448 B (s_kv) + 4,096 B (s_S) + 1,024 B (s_P) + 272 B (m/l/flag) = 13,840 B (< 16 KB -> 2 TGs/core!).
kernel void q4_fa_attn_batch(
    device const float* q_rope       [[buffer(0)]], // [B, 4096]
    device const float* q_raw        [[buffer(1)]], // [B, 8192] (for sigmoid gate)
    device const half*  k_cache      [[buffer(2)]], // [max_pages] u64 GPU addresses
    device const half*  v_cache      [[buffer(3)]], // [max_pages] u64 GPU addresses
    device float*       attn_out     [[buffer(4)]], // [B, 4096]
    constant BatchArgs& args         [[buffer(5)]],
    device half*        attn_out_f16 [[buffer(6)]], // [B, 4096] FP16 shadow for o_proj
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint Q_CHUNKS = (Q4_FA_GQA + 7u) / 8u;
    const uint b0 = tgid.y * 4u;
    if (tgid.x >= 2u * Q_CHUNKS || b0 >= args.B) return;
    const uint hkv     = tgid.x / Q_CHUNKS;
    const uint q_chunk = tgid.x % Q_CHUNKS;
    const uint q_base  = q_chunk * 8u;
    const uint q_cnt   = min(8u, Q4_FA_GQA - q_base);

    threadgroup half  s_kv[16 * 264]; // [16 rows, 256 cols], stride 264 (bank-free!)
    threadgroup float s_S[8 * 128];   // per-SG [8, 16] partial scores; even SG also holds [8, 8] d_alpha
    threadgroup half  s_P[4 * 128];   // per-token [8, 16] softmax weights shared by even/odd SG pair
    threadgroup float s_m[4 * 8];
    threadgroup float s_l[4 * 8];
    threadgroup uint  s_rescale[4];

    const uint tok    = sg >> 1;      // 0..3
    const uint d_half = sg & 1u;      // 0 -> d=0..127, 1 -> d=128..255
    const uint d_off  = d_half * 128u;
    const uint my_b   = b0 + tok;
    const bool valid_b = (my_b < args.B);
    const uint my_seq_len = valid_b ? (args.pos0 + my_b + 1u) : 0u;
    const uint tg_b_end   = min(b0 + 4u, args.B);
    const uint tg_max_seq = args.pos0 + tg_b_end;
    const float scale = 0.0625f;

    // 1. Prolog: stage each SG's [q_cnt <= 8 Q heads, 128] half-dim slice into register-resident MMA tiles
    simdgroup_matrix<half, 8, 8> q_mat[16];
    for (uint tok_pair = 0u; tok_pair < 2u; ++tok_pair) {
        const uint t_a = tok_pair * 2u;
        const uint t_b = t_a + 1u;
        if (tok == t_a || tok == t_b) {
            const uint row_off = (tok == t_a) ? 0u : 8u;
            if (valid_b) {
                device const float* qb = q_rope + (ulong)my_b * (ulong)Q4_FA_Q_DIM + (ulong)((hkv * Q4_FA_GQA + q_base) * 256u + d_off);
                for (uint r = 0u; r < 8u; ++r) {
                    if (r < q_cnt) {
                        float4 qv = ((device const float4*)(qb + (ulong)r * 256ul))[lane];
                        ((threadgroup half4*)(s_kv + (row_off + r) * 264u + d_off))[lane] = half4(qv * scale);
                    } else {
                        ((threadgroup half4*)(s_kv + (row_off + r) * 264u + d_off))[lane] = half4(0.0h);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tok == t_a || tok == t_b) && valid_b) {
            const uint row_off = (tok == t_a) ? 0u : 8u;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_load(q_mat[k], s_kv + row_off * 264u + d_off + k * 8u, 264u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Output accumulator [8 Q heads, 128] per SG (only 16 fp32 MMA tiles = 32 regs -> ZERO spill!)
    simdgroup_matrix<float, 8, 8> o_mat[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        o_mat[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    if (d_half == 0u && lane < 8u) {
        s_m[tok * 8u + lane] = -INFINITY;
        s_l[tok * 8u + lane] = 0.0f;
    }
    if (d_half == 0u && lane == 0u) {
        s_rescale[tok] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ulong* k_pages = (device const ulong*)k_cache;
    device const ulong* v_pages = (device const ulong*)v_cache;
    threadgroup float* my_S    = s_S + sg * 128u;
    threadgroup float* tok_Slo = s_S + (tok * 2u) * 128u;
    threadgroup float* tok_Shi = s_S + (tok * 2u + 1u) * 128u;
    threadgroup half*  tok_P   = s_P + tok * 128u;
    threadgroup float* tok_m   = s_m + tok * 8u;
    threadgroup float* tok_l   = s_l + tok * 8u;

    // 2. Main KV loop: 16 KV tokens per tile, shared across all 32 query rows in the TG!
    for (uint t0 = 0u; t0 < tg_max_seq; t0 += 16u) {
        // 2a. Cooperative load of K[16, 256] into s_kv (each of 8 SGs loads 2 rows, 8 dims/lane)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint tr = pass * 8u + sg;
            const uint t = t0 + tr;
            threadgroup half4* dst = (threadgroup half4*)(s_kv + tr * 264u + lane * 8u);
            if (t < tg_max_seq) {
                const uint p_idx = t >> 8;
                const uint t_in  = t & 255u;
                device const uchar* kp_raw = (device const uchar*)k_pages[p_idx];
                const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
                const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
                uchar4 kpk = ((device const uchar4*)kp_raw)[voff];
                half2 ksm = ((device const half2*)(kp_raw + 65536ul))[soff];
                float4 k0, k1;
                q4_kv_unpack_pair(kpk, ksm, k0, k1);
                dst[0] = half4(k0);
                dst[1] = half4(k1);
#elif Q4_KV_INT8
                device const char4* kp = (device const char4*)((device const char*)kp_raw + toff);
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
                float k_sc = ((device const float*)(kp_raw + 131072ul))[soff];
                dst[0] = half4(float4(kp[0]) * k_sc);
                dst[1] = half4(float4(kp[1]) * k_sc);
#else
                device const half4* kp = (device const half4*)((device const half*)kp_raw + toff);
                dst[0] = kp[0];
                dst[1] = kp[1];
#endif
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Parallel Hardware MMA: S_half[8, 16] = Q_half[8, 128] @ K_half[16, 128]^T
        if (valid_b && t0 < my_seq_len) {
            simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_matrix<half, 8, 8> mk0, mk1;
                simdgroup_load(mk0, s_kv + 0u * 264u + d_off + k * 8u, 264u, 0, true);
                simdgroup_load(mk1, s_kv + 8u * 264u + d_off + k * 8u, 264u, 0, true);
                simdgroup_multiply_accumulate(acc0, q_mat[k], mk0, acc0);
                simdgroup_multiply_accumulate(acc1, q_mat[k], mk1, acc1);
            }
            simdgroup_store(acc0, my_S + 0u, 16u);
            simdgroup_store(acc1, my_S + 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Even SG combines S = S_lo + S_hi & computes per-head causal online softmax (disjoint from s_kv!)
        if (d_half == 0u && valid_b && t0 < my_seq_len) {
            #pragma unroll
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint idx = pass * 32u + lane;
                tok_Slo[idx] += tok_Shi[idx];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha_r = 1.0f;
            if (lane < 8u) {
                const uint r = lane;
                float m_tile = -INFINITY;
                #pragma unroll
                for (uint c = 0u; c < 16u; ++c) {
                    if (t0 + c < my_seq_len) {
                        m_tile = max(m_tile, tok_Slo[r * 16u + c]);
                    }
                }
                const float m_old = tok_m[r];
                const float l_old = tok_l[r];
                const float m_new = max(m_old, m_tile);
                alpha_r = (l_old == 0.0f) ? 0.0f : exp(m_old - m_new);
                float l_tile = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 16u; ++c) {
                    float pv = (t0 + c < my_seq_len) ? exp(tok_Slo[r * 16u + c] - m_new) : 0.0f;
                    tok_P[r * 16u + c] = half(pv);
                    l_tile += pv;
                }
                tok_m[r] = m_new;
                tok_l[r] = l_old * alpha_r + l_tile;
            }
            bool need_rescale = simd_any(lane < 8u && alpha_r != 1.0f && tok_l[lane] > 0.0f);
            if (lane == 0u) {
                s_rescale[tok] = need_rescale ? 1u : 0u;
            }
            if (need_rescale) {
                tok_Slo[lane]       = 0.0f;
                tok_Slo[lane + 32u] = 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 8u) {
                    tok_Slo[lane * 8u + lane] = alpha_r;
                }
            }
        }

        // 2d. Cooperative load of V[16, 256] into s_kv (completely disjoint from 2c's s_S/s_P -> NO extra barrier!)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint tr = pass * 8u + sg;
            const uint t = t0 + tr;
            threadgroup half4* dst = (threadgroup half4*)(s_kv + tr * 264u + lane * 8u);
            if (t < tg_max_seq) {
                const uint p_idx = t >> 8;
                const uint t_in  = t & 255u;
                device const uchar* vp_raw = (device const uchar*)v_pages[p_idx];
                const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
                const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
                uchar4 vpk = ((device const uchar4*)vp_raw)[voff];
                half2 vsm = ((device const half2*)(vp_raw + 65536ul))[soff];
                float4 v0, v1;
                q4_kv_unpack_pair(vpk, vsm, v0, v1);
                dst[0] = half4(v0);
                dst[1] = half4(v1);
#elif Q4_KV_INT8
                device const char4* vp = (device const char4*)((device const char*)vp_raw + toff);
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
                float v_sc = ((device const float*)(vp_raw + 131072ul))[soff];
                dst[0] = half4(float4(vp[0]) * v_sc);
                dst[1] = half4(float4(vp[1]) * v_sc);
#else
                device const half4* vp = (device const half4*)((device const half*)vp_raw + toff);
                dst[0] = vp[0];
                dst[1] = vp[1];
#endif
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e. Parallel Hardware MMA: O_half[8, 128] = d_alpha * O_half + P[8, 16] @ V_half[16, 128]
        if (valid_b && t0 < my_seq_len) {
            if (s_rescale[tok] != 0u) {
                simdgroup_matrix<float, 8, 8> d_alpha;
                simdgroup_load(d_alpha, tok_Slo, 8u);
                #pragma unroll
                for (uint k = 0u; k < 16u; ++k) {
                    simdgroup_multiply(o_mat[k], d_alpha, o_mat[k]);
                }
            }
            simdgroup_matrix<half, 8, 8> mp0, mp1;
            simdgroup_load(mp0, tok_P + 0u, 16u);
            simdgroup_load(mp1, tok_P + 8u, 16u);
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_matrix<half, 8, 8> mv0, mv1;
                simdgroup_load(mv0, s_kv + 0u * 264u + d_off + k * 8u, 264u);
                simdgroup_load(mv1, s_kv + 8u * 264u + d_off + k * 8u, 264u);
                simdgroup_multiply_accumulate(o_mat[k], mp0, mv0, o_mat[k]);
                simdgroup_multiply_accumulate(o_mat[k], mp1, mv1, o_mat[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Epilog: normalize by 1/l_row, apply sigmoid gate from q_raw, and write attn_out[my_b, hq, d_off + 0..128]!
    if (valid_b) {
        const ulong qraw_base = (ulong)my_b * (ulong)Q4_FA_QRAW_DIM;
        const ulong out_base  = (ulong)my_b * (ulong)Q4_FA_Q_DIM;
        for (uint k = 0u; k < 16u; ++k) {
            simdgroup_store(o_mat[k], my_S, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint e = pass * 32u + lane;
                const uint r = e >> 3;
                const uint c = e & 7u;
                if (r < q_cnt) {
                    const uint hq = hkv * Q4_FA_GQA + q_base + r;
                    const uint dim = d_off + k * 8u + c;
                    const float inv_l = (tok_l[r] > 0.0f) ? (1.0f / tok_l[r]) : 0.0f;
                    const float gate = sigmoid_f(q_raw[qraw_base + (ulong)(hq * 512u + 256u + dim)]);
                    const float out_v = (my_S[e] * inv_l) * gate;
                    const ulong oidx = out_base + (ulong)(hq * 256u + dim);
                    attn_out[oidx] = out_v;
                    attn_out_f16[oidx] = half(out_v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// Sparse QSA Prefill Block Selection (4-token groups share one top-512 block list)
//   1. q4_fa_qsa_batch_iq    : indexer Q RMSNorm + RoPE + 1/sqrt(128) -> half [B, 4, 128] (once per token)
//   2. q4_fa_qsa_batch_score : hardware-MMA block scoring, one TG = 8 groups x 4 indexer pages (256 blocks)
//   3. q4_fa_qsa_batch_topk  : exact O(N) radix top-512 per group
// Score(group, blk) = max over the group's tokens of sum_h ReLU(q_h . k_blk) (max preserves every needle).
// Scoring every history block for every group is inherently O(N) per group (O(N^2) per prompt).
// The old fused selector did it with 16 serial simd_sum reductions per block (one TG per group) at
// ~3 TFLOP/s; the tiled MMA path below runs the same math ~3x faster (~10 TFLOP/s on M3 Ultra).
// ============================================================================

// Grid: (B, 1, 1), TG: (128, 1, 1) -> SG h handles indexer head h of token b.
kernel void q4_fa_qsa_batch_iq(
    device const float* idx_qk    [[buffer(0)]], // [B, 640]
    device const float* idx_qnorm [[buffer(1)]], // [128]
    device half*        idx_iq    [[buffer(2)]], // [B_pad, 4, 128]
    constant BatchArgs& args      [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= args.B || sg >= 4u) return;
    const uint h = sg;
    const float inv_sq = rsqrt(128.0f);
    const float4 qn4 = ((device const float4*)idx_qnorm)[lane];
    const float pos_f = float(args.pos0 + b);
    float4 q4 = ((device const float4*)(idx_qk + (ulong)b * 640ul + (ulong)(h * 128u)))[lane];
    float qsq = simd_sum(dot(q4, q4));
    float inv_rms = rsqrt(qsq / 128.0f + args.eps);
    q4 *= (inv_rms * qn4);
    float4 partner = simd_shuffle(q4, lane ^ 8u);
    float4 out = q4;
    if (lane < 8u) {
        const uint d0 = lane * 4u;
        float a0 = pos_f * Q4_ROPE_INV_FREQ[d0 + 0u];
        float a1 = pos_f * Q4_ROPE_INV_FREQ[d0 + 1u];
        float a2 = pos_f * Q4_ROPE_INV_FREQ[d0 + 2u];
        float a3 = pos_f * Q4_ROPE_INV_FREQ[d0 + 3u];
        out = float4(
            q4.x * cos(a0) - partner.x * sin(a0),
            q4.y * cos(a1) - partner.y * sin(a1),
            q4.z * cos(a2) - partner.z * sin(a2),
            q4.w * cos(a3) - partner.w * sin(a3)
        );
    } else if (lane < 16u) {
        const uint d0 = (lane - 8u) * 4u;
        float a0 = pos_f * Q4_ROPE_INV_FREQ[d0 + 0u];
        float a1 = pos_f * Q4_ROPE_INV_FREQ[d0 + 1u];
        float a2 = pos_f * Q4_ROPE_INV_FREQ[d0 + 2u];
        float a3 = pos_f * Q4_ROPE_INV_FREQ[d0 + 3u];
        out = float4(
            q4.x * cos(a0) + partner.x * sin(a0),
            q4.y * cos(a1) + partner.y * sin(a1),
            q4.z * cos(a2) + partner.z * sin(a2),
            q4.w * cos(a3) + partner.w * sin(a3)
        );
    }
    ((device half4*)(idx_iq + ((ulong)b * 4ul + (ulong)h) * 128ul))[lane] = half4(out * inv_sq);
}

#ifndef Q4_QSA_SCORE_PAGES
#define Q4_QSA_SCORE_PAGES 4u
#endif
// Grid: (ceil(n_pages / Q4_QSA_SCORE_PAGES), ceil(groups_in_dispatch / 8), 1), TG: (256, 1, 1)
// SG s owns group (8 * tgid.y + s): 16 query rows (4 tokens x 4 heads).
// Stages 32 K-blocks at a time into TG-SRAM (< 16 KB total -> 2+ TGs/core occupancy!) and
// accumulates 4 K-chunks (32 blocks) per Q load loop, cutting device Q reloads and barriers 4x.
// TG-SRAM: 8,704 B (K half-page, stride 136 bank-free) + 4,096 B (8 x [16, 8] fp32) = 12,800 B.
kernel void q4_fa_qsa_batch_score(
    device const half*  idx_iq     [[buffer(0)]], // [B_pad, 4, 128]
    device const half*  idx_blk_k  [[buffer(1)]], // [max_pages] u64 GPU addresses to half[64, 128]
    device float*       qsa_scores [[buffer(2)]], // [groups_in_dispatch, args.M]
    constant BatchArgs& args       [[buffer(3)]], // M = score stride, K = first group of this dispatch
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint n_groups = (args.B + 3u) / 4u;
    const uint g_tile = args.K + tgid.y * 8u;
    if (g_tile >= n_groups) return;
    const uint g_last = min(g_tile + 7u, n_groups - 1u);
    const uint tg_hist = (args.pos0 + g_last * 4u) / Q4_IDX_COMPRESS; // largest n_hist in this TG
    const uint page0 = tgid.x * Q4_QSA_SCORE_PAGES;
    if (page0 * 64u >= tg_hist) return;

    threadgroup half  s_k[32 * 136];
    threadgroup float s_red[8 * 128];

    const uint g = g_tile + sg;
    const bool g_valid = (g < n_groups);
    const uint b0 = g * 4u;
    const uint n_hist = g_valid ? ((args.pos0 + b0) / Q4_IDX_COMPRESS) : 0u;
    const uint tok_cnt = g_valid ? min(4u, args.B - b0) : 0u;

    device const half* qrow = idx_iq + (ulong)g * 16ul * 128ul;
    threadgroup float* my_red = s_red + sg * 128u; // [16 rows, 8 blocks]
    device const ulong* blk_pages = (device const ulong*)idx_blk_k;
    device float* my_scores = qsa_scores + (ulong)(g - args.K) * (ulong)args.M;

    for (uint pi = 0u; pi < Q4_QSA_SCORE_PAGES; ++pi) {
        const uint page = page0 + pi;
        const uint blk_base = page * 64u;
        if (blk_base >= tg_hist) break; // uniform across the TG
        device const half* bp = (device const half*)blk_pages[page];
        for (uint hp = 0u; hp < 2u; ++hp) {
            const uint blk_h = blk_base + hp * 32u;
            if (blk_h >= tg_hist) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 1024u; i += 256u) {
                const uint r = i >> 5;
                const uint c4 = i & 31u;
                ((threadgroup half4*)(s_k + r * 136u))[c4] =
                    ((device const half4*)(bp + (ulong)(hp * 32u + r) * 128ul))[c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!g_valid || blk_h >= n_hist) continue;

            simdgroup_matrix<float, 8, 8> acc_lo0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_hi0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_lo1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_hi1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_lo2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_hi2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_lo3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_hi3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_matrix<half, 8, 8> ql, qh, km0, km1, km2, km3;
                simdgroup_load(ql, qrow + k * 8u, 128u);
                simdgroup_load(qh, qrow + 8u * 128u + k * 8u, 128u);
                simdgroup_load(km0, s_k + 0u  * 136u + k * 8u, 136u, 0, true);
                simdgroup_load(km1, s_k + 8u  * 136u + k * 8u, 136u, 0, true);
                simdgroup_load(km2, s_k + 16u * 136u + k * 8u, 136u, 0, true);
                simdgroup_load(km3, s_k + 24u * 136u + k * 8u, 136u, 0, true);
                simdgroup_multiply_accumulate(acc_lo0, ql, km0, acc_lo0);
                simdgroup_multiply_accumulate(acc_hi0, qh, km0, acc_hi0);
                simdgroup_multiply_accumulate(acc_lo1, ql, km1, acc_lo1);
                simdgroup_multiply_accumulate(acc_hi1, qh, km1, acc_hi1);
                simdgroup_multiply_accumulate(acc_lo2, ql, km2, acc_lo2);
                simdgroup_multiply_accumulate(acc_hi2, qh, km2, acc_hi2);
                simdgroup_multiply_accumulate(acc_lo3, ql, km3, acc_lo3);
                simdgroup_multiply_accumulate(acc_hi3, qh, km3, acc_hi3);
            }

            simdgroup_matrix<float, 8, 8> acc_lo[4] = { acc_lo0, acc_lo1, acc_lo2, acc_lo3 };
            simdgroup_matrix<float, 8, 8> acc_hi[4] = { acc_hi0, acc_hi1, acc_hi2, acc_hi3 };
            for (uint c = 0u; c < 4u; ++c) {
                const uint blk_c = blk_h + c * 8u;
                if (blk_c >= n_hist) break;
                simdgroup_store(acc_lo[c], my_red, 8u);
                simdgroup_store(acc_hi[c], my_red + 64u, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint t = lane >> 3;
                const uint j = lane & 7u;
                float s_tok = 0.0f;
                if (t < tok_cnt) {
                    #pragma unroll
                    for (uint h = 0u; h < 4u; ++h) {
                        s_tok += max(my_red[(t * 4u + h) * 8u + j], 0.0f);
                    }
                }
                s_tok = max(s_tok, simd_shuffle_xor(s_tok, 8u));
                s_tok = max(s_tok, simd_shuffle_xor(s_tok, 16u));
                if (lane < 8u && blk_c + lane < n_hist) {
                    my_scores[blk_c + lane] = s_tok;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// Fast 3-pass (11 + 10 + 10 bit) vectorized radix top-512 over non-negative float scores.
// Grid: (groups_in_dispatch, 1, 1), TG: (256, 1, 1), TG-SRAM: 8,244 B (< 16 KB).
kernel void q4_fa_qsa_batch_topk(
    device coherent(device) float* qsa_scores [[buffer(0)]], // [groups_in_dispatch, args.M]
    device coherent(device) uint*  qsa_blocks [[buffer(1)]], // [ceil(B/4), 512]
    constant BatchArgs&            args       [[buffer(2)]], // M = score stride, K = first group of this dispatch
    uint                           tgid       [[threadgroup_position_in_grid]],
    uint                           tid        [[thread_index_in_threadgroup]],
    uint                           sg         [[simdgroup_index_in_threadgroup]],
    uint                           lane       [[thread_index_in_simdgroup]]
) {
    const uint g = args.K + tgid;
    const uint b0 = g * 4u;
    if (b0 >= args.B) return;
    const uint n_hist = (args.pos0 + b0) / Q4_IDX_COMPRESS;
    device coherent(device) uint* my_blocks = qsa_blocks + (ulong)g * (ulong)Q4_IDX_TOPK;
    if (n_hist <= Q4_IDX_TOPK) {
        for (uint i = tid; i < Q4_IDX_TOPK; i += 256u) {
            my_blocks[i] = (i < n_hist) ? i : 0xFFFFFFFFu;
        }
        return;
    }

    device const coherent(device) float* scores = qsa_scores + (ulong)tgid * (ulong)args.M;
    threadgroup atomic_uint s_hist[2048];
    threadgroup uint s_meta[12]; // [0]=pref, [1]=rem, [2..9]=sg totals, [10]=emit tot, [11]=chosen
    threadgroup atomic_uint s_out_cnt;

    if (tid == 0u) {
        s_meta[0] = 0u;
        s_meta[1] = Q4_IDX_TOPK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vec_lim = n_hist & ~3u;
    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = (pass == 0u) ? 20u : ((pass == 1u) ? 10u : 0u);
        const uint bits = (pass == 0u) ? 11u : 10u;
        const uint n_bins = 1u << bits;
        const uint mask = n_bins - 1u;
        const uint filt_shift = shift + bits;
        for (uint b = tid; b < n_bins; b += 256u) {
            atomic_store_explicit(&s_hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint pref = s_meta[0];
        for (uint x4 = tid * 4u; x4 < vec_lim; x4 += 256u * 4u) {
            const float4 s4 = *(device const coherent(device) float4*)(scores + x4);
            const uint k0 = (s4.x > 0.0f) ? as_type<uint>(s4.x) : 0u;
            const uint k1 = (s4.y > 0.0f) ? as_type<uint>(s4.y) : 0u;
            const uint k2 = (s4.z > 0.0f) ? as_type<uint>(s4.z) : 0u;
            const uint k3 = (s4.w > 0.0f) ? as_type<uint>(s4.w) : 0u;
            if (pass == 0u || (k0 >> filt_shift) == pref) atomic_fetch_add_explicit(&s_hist[(k0 >> shift) & mask], 1u, memory_order_relaxed);
            if (pass == 0u || (k1 >> filt_shift) == pref) atomic_fetch_add_explicit(&s_hist[(k1 >> shift) & mask], 1u, memory_order_relaxed);
            if (pass == 0u || (k2 >> filt_shift) == pref) atomic_fetch_add_explicit(&s_hist[(k2 >> shift) & mask], 1u, memory_order_relaxed);
            if (pass == 0u || (k3 >> filt_shift) == pref) atomic_fetch_add_explicit(&s_hist[(k3 >> shift) & mask], 1u, memory_order_relaxed);
        }
        for (uint x = vec_lim + tid; x < n_hist; x += 256u) {
            const float sv = scores[x];
            const uint kv = (sv > 0.0f) ? as_type<uint>(sv) : 0u;
            if (pass == 0u || (kv >> filt_shift) == pref) {
                atomic_fetch_add_explicit(&s_hist[(kv >> shift) & mask], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel 256-thread descending chunk scan over n_bins
        const uint chunk_bins = n_bins >> 8u; // 8 for 2048, 4 for 1024
        const uint b_hi = (n_bins - 1u) - tid * chunk_bins;
        uint chunk_sum = 0u;
        for (uint k = 0u; k < chunk_bins; ++k) {
            chunk_sum += atomic_load_explicit(&s_hist[b_hi - k], memory_order_relaxed);
        }
        const uint sg_incl = simd_prefix_inclusive_sum(chunk_sum);
        if (lane == 31u) s_meta[2u + sg] = sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? s_meta[2u + lane] : 0u;
            uint pfx = simd_prefix_exclusive_sum(v);
            if (lane < 8u) s_meta[2u + lane] = pfx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rem_tot = s_meta[1];
        const uint incl = s_meta[2u + sg] + sg_incl;
        const uint excl = incl - chunk_sum;
        if (excl < rem_tot && incl >= rem_tot) {
            uint r = rem_tot - excl;
            uint chosen = b_hi;
            for (uint k = 0u; k < chunk_bins; ++k) {
                const uint bin = b_hi - k;
                const uint c = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                if (c >= r) {
                    chosen = bin;
                    break;
                }
                r -= c;
            }
            s_meta[0] = (pref << bits) | chosen;
            s_meta[1] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh = s_meta[0];
    if (tid == 0u) atomic_store_explicit(&s_out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint x4 = tid * 4u; x4 < vec_lim; x4 += 256u * 4u) {
        const float4 s4 = *(device const coherent(device) float4*)(scores + x4);
        const uint k0 = (s4.x > 0.0f) ? as_type<uint>(s4.x) : 0u;
        const uint k1 = (s4.y > 0.0f) ? as_type<uint>(s4.y) : 0u;
        const uint k2 = (s4.z > 0.0f) ? as_type<uint>(s4.z) : 0u;
        const uint k3 = (s4.w > 0.0f) ? as_type<uint>(s4.w) : 0u;
        if (k0 > thresh || k1 > thresh || k2 > thresh || k3 > thresh) {
            if (k0 > thresh) { uint p = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed); if (p < Q4_IDX_TOPK) my_blocks[p] = x4 + 0u; }
            if (k1 > thresh) { uint p = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed); if (p < Q4_IDX_TOPK) my_blocks[p] = x4 + 1u; }
            if (k2 > thresh) { uint p = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed); if (p < Q4_IDX_TOPK) my_blocks[p] = x4 + 2u; }
            if (k3 > thresh) { uint p = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed); if (p < Q4_IDX_TOPK) my_blocks[p] = x4 + 3u; }
        }
    }
    for (uint x = vec_lim + tid; x < n_hist; x += 256u) {
        const float sv = scores[x];
        const uint kv = (sv > 0.0f) ? as_type<uint>(sv) : 0u;
        if (kv > thresh) {
            uint p = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
            if (p < Q4_IDX_TOPK) my_blocks[p] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cur = atomic_load_explicit(&s_out_cnt, memory_order_relaxed);
    for (uint base = 0u; base < n_hist && cur < Q4_IDX_TOPK; base += 256u) {
        const uint x = base + tid;
        const float sv = (x < n_hist) ? scores[x] : 0.0f;
        const uint is_tie = (x < n_hist && ((sv > 0.0f) ? as_type<uint>(sv) : 0u) == thresh) ? 1u : 0u;
        const uint sg_off = simd_prefix_exclusive_sum(is_tie);
        const uint sg_tot = simd_sum(is_tie);
        if (lane == 0u) s_meta[2u + sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? s_meta[2u + lane] : 0u;
            uint pfx = simd_prefix_exclusive_sum(v);
            uint tot = simd_sum(v);
            if (lane < 8u) s_meta[2u + lane] = pfx;
            if (lane == 0u) s_meta[10u] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_tie != 0u) {
            uint dst = cur + s_meta[2u + sg] + sg_off;
            if (dst < Q4_IDX_TOPK) my_blocks[dst] = x;
        }
        cur += s_meta[10u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Full-Attn Sparse QSA Zero-Spill Hardware-MMA GQA-8 FlashAttention-2 + Sigmoid Gate for batch B (pos0 >= 2048)
// Visits ONLY top-512 selected history blocks + 1..2 local blocks (~2,056 KV tokens = O(1) cost up to 1M context!)
// Grid: (2, ceil(B / 4), 1), TG: (256, 1, 1), TG-SRAM: 13,904 B (< 16 KB -> 2 TGs/core, max_threads_per_tg = 1024!).
kernel void q4_fa_attn_batch_qsa(
    device const float* q_rope       [[buffer(0)]], // [B, 4096]
    device const float* q_raw        [[buffer(1)]], // [B, 8192] (for sigmoid gate)
    device const half*  k_cache      [[buffer(2)]], // [max_pages] u64 GPU addresses
    device const half*  v_cache      [[buffer(3)]], // [max_pages] u64 GPU addresses
    device float*       attn_out     [[buffer(4)]], // [B, 4096]
    constant BatchArgs& args         [[buffer(5)]],
    device const uint*  qsa_blocks   [[buffer(6)]], // [ceil(B/4), 512]
    device half*        attn_out_f16 [[buffer(7)]], // [B, 4096] FP16 shadow for o_proj
    uint2               tgid         [[threadgroup_position_in_grid]],
    uint                tid          [[thread_index_in_threadgroup]],
    uint                sg           [[simdgroup_index_in_threadgroup]],
    uint                lane         [[thread_index_in_simdgroup]]
) {
    const uint Q_CHUNKS = (Q4_FA_GQA + 7u) / 8u;
    const uint g   = tgid.y;
    const uint b0  = g * 4u;
    if (tgid.x >= 2u * Q_CHUNKS || b0 >= args.B) return;
    const uint hkv     = tgid.x / Q_CHUNKS;
    const uint q_chunk = tgid.x % Q_CHUNKS;
    const uint q_base  = q_chunk * 8u;
    const uint q_cnt   = min(8u, Q4_FA_GQA - q_base);

    threadgroup half  s_kv[16 * 264]; // [16 rows, 256 cols], stride 264 (bank-free!)
    threadgroup float s_S[8 * 128];   // per-SG [8, 16] partial scores; even SG also holds [8, 8] d_alpha
    threadgroup half  s_P[4 * 128];   // per-token [8, 16] softmax weights
    threadgroup float s_m[4 * 8];
    threadgroup float s_l[4 * 8];
    threadgroup uint  s_rescale[4];
    threadgroup uint  s_t[16];        // actual KV token positions for the 16 rows in the current tile

    const uint tok    = sg >> 1;      // 0..3
    const uint d_half = sg & 1u;      // 0 -> d=0..127, 1 -> d=128..255
    const uint d_off  = d_half * 128u;
    const uint my_b   = b0 + tok;
    const bool valid_b = (my_b < args.B);
    const uint my_seq_len = valid_b ? (args.pos0 + my_b + 1u) : 0u;
    const uint tg_b_end   = min(b0 + 4u, args.B);
    const uint tg_max_seq = args.pos0 + tg_b_end;
    const float scale = 0.0625f;

    // 1. Prolog: stage each SG's [q_cnt <= 8 Q heads, 128] half-dim slice into register-resident MMA tiles
    simdgroup_matrix<half, 8, 8> q_mat[16];
    for (uint tok_pair = 0u; tok_pair < 2u; ++tok_pair) {
        const uint t_a = tok_pair * 2u;
        const uint t_b = t_a + 1u;
        if (tok == t_a || tok == t_b) {
            const uint row_off = (tok == t_a) ? 0u : 8u;
            if (valid_b) {
                device const float* qb = q_rope + (ulong)my_b * (ulong)Q4_FA_Q_DIM + (ulong)((hkv * Q4_FA_GQA + q_base) * 256u + d_off);
                for (uint r = 0u; r < 8u; ++r) {
                    if (r < q_cnt) {
                        float4 qv = ((device const float4*)(qb + (ulong)r * 256ul))[lane];
                        ((threadgroup half4*)(s_kv + (row_off + r) * 264u + d_off))[lane] = half4(qv * scale);
                    } else {
                        ((threadgroup half4*)(s_kv + (row_off + r) * 264u + d_off))[lane] = half4(0.0h);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tok == t_a || tok == t_b) && valid_b) {
            const uint row_off = (tok == t_a) ? 0u : 8u;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_load(q_mat[k], s_kv + row_off * 264u + d_off + k * 8u, 264u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_matrix<float, 8, 8> o_mat[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        o_mat[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    if (d_half == 0u && lane < 8u) {
        s_m[tok * 8u + lane] = -INFINITY;
        s_l[tok * 8u + lane] = 0.0f;
    }
    if (d_half == 0u && lane == 0u) {
        s_rescale[tok] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ulong* k_pages = (device const ulong*)k_cache;
    device const ulong* v_pages = (device const ulong*)v_cache;
    device const uint*  my_blks = qsa_blocks + (ulong)g * (ulong)Q4_IDX_TOPK;
    threadgroup float* my_S    = s_S + sg * 128u;
    threadgroup float* tok_Slo = s_S + (tok * 2u) * 128u;
    threadgroup float* tok_Shi = s_S + (tok * 2u + 1u) * 128u;
    threadgroup half*  tok_P   = s_P + tok * 128u;
    threadgroup float* tok_m   = s_m + tok * 8u;
    threadgroup float* tok_l   = s_l + tok * 8u;

    const uint first_local = (args.pos0 + b0) / Q4_IDX_COMPRESS;
    const uint last_local  = (args.pos0 + tg_b_end - 1u) / Q4_IDX_COMPRESS;
    const uint local_cnt   = (last_local - first_local) + 1u;
    const uint total_blks  = Q4_IDX_TOPK + local_cnt;

    // 2. Main Sparse KV loop: 4 selected blocks (= 16 KV tokens) per tile -> ~129 iterations constant!
    for (uint sb0 = 0u; sb0 < total_blks; sb0 += 4u) {
        // 2a. Cooperative load of 16 selected K rows + record their exact token positions in s_t[16]
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint tr = pass * 8u + sg;
            const uint b_slot = sb0 + (tr >> 2);
            const uint b_off  = tr & 3u;
            uint t = 0xFFFFFFFFu;
            if (b_slot < total_blks) {
                const uint blk_id = (b_slot < Q4_IDX_TOPK) ? my_blks[b_slot] : (first_local + (b_slot - Q4_IDX_TOPK));
                const uint cand = blk_id * Q4_IDX_COMPRESS + b_off;
                if (cand < tg_max_seq) t = cand;
            }
            if (lane == 0u) s_t[tr] = t;
            threadgroup half4* dst = (threadgroup half4*)(s_kv + tr * 264u + lane * 8u);
            if (t < tg_max_seq) {
                const uint p_idx = t >> 8;
                const uint t_in  = t & 255u;
                device const uchar* kp_raw = (device const uchar*)k_pages[p_idx];
                const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
                const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
                uchar4 kpk = ((device const uchar4*)kp_raw)[voff];
                half2 ksm = ((device const half2*)(kp_raw + 65536ul))[soff];
                float4 k0, k1;
                q4_kv_unpack_pair(kpk, ksm, k0, k1);
                dst[0] = half4(k0);
                dst[1] = half4(k1);
#elif Q4_KV_INT8
                device const char4* kp = (device const char4*)((device const char*)kp_raw + toff);
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
                float k_sc = ((device const float*)(kp_raw + 131072ul))[soff];
                dst[0] = half4(float4(kp[0]) * k_sc);
                dst[1] = half4(float4(kp[1]) * k_sc);
#else
                device const half4* kp = (device const half4*)((device const half*)kp_raw + toff);
                dst[0] = kp[0];
                dst[1] = kp[1];
#endif
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Parallel Hardware MMA: S_half[8, 16] = Q_half[8, 128] @ K_half[16, 128]^T
        if (valid_b) {
            simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_matrix<half, 8, 8> mk0, mk1;
                simdgroup_load(mk0, s_kv + 0u * 264u + d_off + k * 8u, 264u, 0, true);
                simdgroup_load(mk1, s_kv + 8u * 264u + d_off + k * 8u, 264u, 0, true);
                simdgroup_multiply_accumulate(acc0, q_mat[k], mk0, acc0);
                simdgroup_multiply_accumulate(acc1, q_mat[k], mk1, acc1);
            }
            simdgroup_store(acc0, my_S + 0u, 16u);
            simdgroup_store(acc1, my_S + 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Even SG combines S_lo + S_hi & runs causal online softmax against exact s_t[c] < my_seq_len
        if (d_half == 0u && valid_b) {
            #pragma unroll
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint idx = pass * 32u + lane;
                tok_Slo[idx] += tok_Shi[idx];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha_r = 1.0f;
            if (lane < 8u) {
                const uint r = lane;
                float m_tile = -INFINITY;
                #pragma unroll
                for (uint c = 0u; c < 16u; ++c) {
                    if (s_t[c] < my_seq_len) {
                        m_tile = max(m_tile, tok_Slo[r * 16u + c]);
                    }
                }
                if (m_tile > -INFINITY) {
                    const float m_old = tok_m[r];
                    const float l_old = tok_l[r];
                    const float m_new = max(m_old, m_tile);
                    alpha_r = (l_old == 0.0f) ? 0.0f : exp(m_old - m_new);
                    float l_tile = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < 16u; ++c) {
                        float pv = (s_t[c] < my_seq_len) ? exp(tok_Slo[r * 16u + c] - m_new) : 0.0f;
                        tok_P[r * 16u + c] = half(pv);
                        l_tile += pv;
                    }
                    tok_m[r] = m_new;
                    tok_l[r] = l_old * alpha_r + l_tile;
                } else {
                    #pragma unroll
                    for (uint c = 0u; c < 16u; ++c) {
                        tok_P[r * 16u + c] = half(0.0h);
                    }
                }
            }
            bool need_rescale = simd_any(lane < 8u && alpha_r != 1.0f && tok_l[lane] > 0.0f);
            if (lane == 0u) {
                s_rescale[tok] = need_rescale ? 1u : 0u;
            }
            if (need_rescale) {
                tok_Slo[lane]       = 0.0f;
                tok_Slo[lane + 32u] = 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 8u) {
                    tok_Slo[lane * 8u + lane] = alpha_r;
                }
            }
        }

        // 2d. Cooperative load of 16 selected V rows into s_kv (disjoint from s_S/s_P -> NO extra barrier!)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint tr = pass * 8u + sg;
            const uint t = s_t[tr];
            threadgroup half4* dst = (threadgroup half4*)(s_kv + tr * 264u + lane * 8u);
            if (t < tg_max_seq) {
                const uint p_idx = t >> 8;
                const uint t_in  = t & 255u;
                device const uchar* vp_raw = (device const uchar*)v_pages[p_idx];
                const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
                const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
                uchar4 vpk = ((device const uchar4*)vp_raw)[voff];
                half2 vsm = ((device const half2*)(vp_raw + 65536ul))[soff];
                float4 v0, v1;
                q4_kv_unpack_pair(vpk, vsm, v0, v1);
                dst[0] = half4(v0);
                dst[1] = half4(v1);
#elif Q4_KV_INT8
                device const char4* vp = (device const char4*)((device const char*)vp_raw + toff);
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
                float v_sc = ((device const float*)(vp_raw + 131072ul))[soff];
                dst[0] = half4(float4(vp[0]) * v_sc);
                dst[1] = half4(float4(vp[1]) * v_sc);
#else
                device const half4* vp = (device const half4*)((device const half*)vp_raw + toff);
                dst[0] = vp[0];
                dst[1] = vp[1];
#endif
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e. Parallel Hardware MMA: O_half[8, 128] = d_alpha * O_half + P[8, 16] @ V_half[16, 128]
        if (valid_b) {
            if (s_rescale[tok] != 0u) {
                simdgroup_matrix<float, 8, 8> d_alpha;
                simdgroup_load(d_alpha, tok_Slo, 8u);
                #pragma unroll
                for (uint k = 0u; k < 16u; ++k) {
                    simdgroup_multiply(o_mat[k], d_alpha, o_mat[k]);
                }
            }
            simdgroup_matrix<half, 8, 8> mp0, mp1;
            simdgroup_load(mp0, tok_P + 0u, 16u);
            simdgroup_load(mp1, tok_P + 8u, 16u);
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_matrix<half, 8, 8> mv0, mv1;
                simdgroup_load(mv0, s_kv + 0u * 264u + d_off + k * 8u, 264u);
                simdgroup_load(mv1, s_kv + 8u * 264u + d_off + k * 8u, 264u);
                simdgroup_multiply_accumulate(o_mat[k], mp0, mv0, o_mat[k]);
                simdgroup_multiply_accumulate(o_mat[k], mp1, mv1, o_mat[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Epilog: normalize by 1/l_row, apply sigmoid gate from q_raw, and write attn_out!
    if (valid_b) {
        const ulong qraw_base = (ulong)my_b * (ulong)Q4_FA_QRAW_DIM;
        const ulong out_base  = (ulong)my_b * (ulong)Q4_FA_Q_DIM;
        for (uint k = 0u; k < 16u; ++k) {
            simdgroup_store(o_mat[k], my_S, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint e = pass * 32u + lane;
                const uint r = e >> 3;
                const uint c = e & 7u;
                if (r < q_cnt) {
                    const uint hq = hkv * Q4_FA_GQA + q_base + r;
                    const uint dim = d_off + k * 8u + c;
                    const float inv_l = (tok_l[r] > 0.0f) ? (1.0f / tok_l[r]) : 0.0f;
                    const float gate = sigmoid_f(q_raw[qraw_base + (ulong)(hq * 512u + 256u + dim)]);
                    const float out_v = (my_S[e] * inv_l) * gate;
                    const ulong oidx = out_base + (ulong)(hq * 256u + dim);
                    attn_out[oidx] = out_v;
                    attn_out_f16[oidx] = half(out_v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Batched MoE Top-K Routing from router_logits[B, Q4_ROUTER_ROWS]: Grid (B, 1, 1), TG (256, 1, 1)
kernel void q4_moe_route_batch(
    device const float* router_out [[buffer(0)]], // [B, Q4_ROUTER_ROWS]
    device uint*        top_ids    [[buffer(1)]], // [B, Q4_TOP_K]
    device float*       top_w      [[buffer(2)]], // [B, Q4_NUM_SLOTS]
    constant BatchArgs& args       [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= args.B) return;
    threadgroup float cand_v[8 * Q4_TOP_K];
    threadgroup uint  cand_i[8 * Q4_TOP_K];
    threadgroup float s_w[Q4_TOP_K];

    const ulong rbase = (ulong)b * (ulong)Q4_ROUTER_ROWS;
    float vals[Q4_EXP_PER_T];
    uint  ids[Q4_EXP_PER_T];
    #pragma unroll
    for (uint i = 0u; i < Q4_EXP_PER_T; ++i) {
        uint e = i * 256u + tid;
        vals[i] = router_out[rbase + (ulong)e];
        ids[i] = e;
    }
    for (uint k = 0u; k < Q4_TOP_K; ++k) {
        float bv = vals[0]; uint bi = ids[0]; uint bk = 0u;
        #pragma unroll
        for (uint i = 1u; i < Q4_EXP_PER_T; ++i) {
            if (vals[i] > bv || (vals[i] == bv && ids[i] < bi)) { bv = vals[i]; bi = ids[i]; bk = i; }
        }
        float v = bv;
        uint idx = bi;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(v, off);
            uint oi = simd_shuffle_xor(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) { cand_v[sg * Q4_TOP_K + k] = v; cand_i[sg * Q4_TOP_K + k] = idx; }
        if (bi == idx && bv == v) vals[bk] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float cv[Q4_CAND_MC];
        uint  ci[Q4_CAND_MC];
        #pragma unroll
        for (uint i = 0u; i < Q4_CAND_MC; ++i) {
            uint pos = i * 32u + lane;
            if (pos < 8u * Q4_TOP_K) { cv[i] = cand_v[pos]; ci[i] = cand_i[pos]; }
            else                     { cv[i] = -INFINITY;   ci[i] = 0xFFFFFFFFu; }
        }
        for (uint k = 0u; k < Q4_TOP_K; ++k) {
            float bv = cv[0]; uint bi = ci[0]; uint bk = 0u;
            #pragma unroll
            for (uint i = 1u; i < Q4_CAND_MC; ++i) {
                if (cv[i] > bv || (cv[i] == bv && ci[i] < bi)) { bv = cv[i]; bi = ci[i]; bk = i; }
            }
            float v = bv;
            uint idx = bi;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(v, off);
                uint oi = simd_shuffle_xor(idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0u) { top_ids[(ulong)b * (ulong)Q4_TOP_K + k] = idx; s_w[k] = v; }
            if (bi == idx && bv == v) cv[bk] = -INFINITY;
        }
        if (lane == 0u) {
            float m = s_w[0], wsum = 0.0f;
            for (uint k = 0u; k < Q4_TOP_K; ++k) { float e = exp(s_w[k] - m); s_w[k] = e; wsum += e; }
            float inv_w = 1.0f / wsum;
            for (uint k = 0u; k < Q4_TOP_K; ++k) top_w[(ulong)b * (ulong)Q4_NUM_SLOTS + k] = s_w[k] * inv_w;
            top_w[(ulong)b * (ulong)Q4_NUM_SLOTS + (ulong)Q4_TOP_K] = sigmoid_f(router_out[rbase + (ulong)Q4_NUM_EXPERTS]);
        }
    }
}

inline void unpack_q4_u32_to_half(uint w, float sc, float bi, threadgroup half* dst) {
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        dst[i] = half(fma(float((w >> (i * 4u)) & 0xFu), sc, bi));
    }
}

// Build per-expert token buckets + compact non-empty tile list & indirect dispatch args (Grid: (1,1,1), TG: (256,1,1))
kernel void q4_moe_bucket_build(
    device const uint*  top_ids     [[buffer(0)]], // [B * Q4_TOP_K]
    device uint*        exp_counts  [[buffer(1)]], // [Q4_NUM_EXPERTS]
    device uint*        exp_offsets [[buffer(2)]], // [Q4_NUM_EXPERTS]
    device uint*        bucket_tok  [[buffer(3)]], // [B * Q4_TOP_K]
    device uint*        bucket_slot [[buffer(4)]], // [B * Q4_TOP_K]
    constant BatchArgs& args        [[buffer(5)]],
    device uint2*       moe_tiles   [[buffer(6)]], // [(e, t0)] non-empty 32-token tiles
    device uint*        moe_ind     [[buffer(7)]], // [8]: {Q4_MOE_I/32, nt, 1, 0, Q4_H/32, nt, 1, 0}
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[Q4_NUM_EXPERTS];
    threadgroup atomic_uint cursors[Q4_NUM_EXPERTS];

    for (uint e = tid; e < Q4_NUM_EXPERTS; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = args.B * Q4_TOP_K;
    for (uint i = tid; i < total; i += 256u) {
        uint e = top_ids[i];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint nt = 0u;
        for (uint e = 0u; e < Q4_NUM_EXPERTS; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            exp_counts[e] = c;
            exp_offsets[e] = acc;
            acc += c;
            for (uint t0 = 0u; t0 < c; t0 += 32u) {
                moe_tiles[nt++] = uint2(e, t0);
            }
        }
        // Shared expert (e = Q4_NUM_EXPERTS) covers all args.B tokens
        for (uint t0 = 0u; t0 < args.B; t0 += 32u) {
            moe_tiles[nt++] = uint2(Q4_NUM_EXPERTS, t0);
        }
        moe_ind[0] = Q4_MOE_I / 32u; moe_ind[1] = nt; moe_ind[2] = 1u; moe_ind[3] = 0u;
        moe_ind[4] = Q4_H / 32u;     moe_ind[5] = nt; moe_ind[6] = 1u; moe_ind[7] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        uint e = top_ids[i];
        uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        bucket_tok[dst] = i / Q4_TOP_K;
        bucket_slot[dst] = i % Q4_TOP_K;
    }
}

// Hardware-MMA Expert-Bucketed MoE Gate+Up+SwiGLU (FP16 X + FP16 inter, indirect compact tiles): Grid (Q4_MOE_I/32, nt, 1), TG (128,1,1)
kernel void q4_moe_gate_up_bucket_mma(
    device const uchar*  sw_gate_up  [[buffer(0)]],
    device const uchar*  sh_gate_up  [[buffer(1)]],
    device const half*   X           [[buffer(2)]], // [B, Q4_H] FP16
    device const uint*   exp_counts  [[buffer(3)]], // [Q4_NUM_EXPERTS]
    device const uint*   exp_offsets [[buffer(4)]], // [Q4_NUM_EXPERTS]
    device const uint*   bucket_tok  [[buffer(5)]], // [B * Q4_TOP_K]
    device const uint*   bucket_slot [[buffer(6)]], // [B * Q4_TOP_K]
    device half*         inter       [[buffer(7)]], // [B, Q4_NUM_SLOTS, Q4_MOE_I] FP16
    constant BatchArgs&  args        [[buffer(8)]],
    device const uint2*  moe_tiles   [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    const uint2 tile = moe_tiles[tgid.y];
    const uint e = tile.x;
    const uint t0 = tile.y;
    const bool is_shared = (e == Q4_NUM_EXPERTS);
    const uint count = is_shared ? args.B : exp_counts[e];
    if (t0 >= count) return;

    threadgroup half  s_x[32 * 64];
    threadgroup half  s_wg[32 * 64];
    threadgroup half  s_wu[32 * 64];
    threadgroup float s_out_g[4 * 64];
    threadgroup float s_out_u[4 * 64];
    threadgroup uint  s_tok[32];
    threadgroup uint  s_slot[32];

    const uint row_base = tgid.x * 32u;
    const uint off = is_shared ? 0u : exp_offsets[e];
    const uint r_loc = tid >> 2;
    const uint k_qtr = tid & 3u;
    const ulong erow = is_shared ? (ulong)(row_base + r_loc) : ((ulong)e * (ulong)Q4_MOE_I + (ulong)(row_base + r_loc));

    const ulong half_b = is_shared ? ((ulong)Q4_H_G * Q4_NE_GB) : ((ulong)Q4_H_G * Q4_EGU_GB);
    device const uchar* pg = (is_shared ? sh_gate_up : sw_gate_up) + erow * (half_b * 2ul);
    device const uchar* pu = pg + half_b;

    const uint m_off = sg * 8u;
    const uint lane = tid & 31u;
    const uint tile_n = min(32u, count - t0);
    if (tid < tile_n) {
        s_tok[tid]  = is_shared ? (t0 + tid) : bucket_tok[off + t0 + tid];
        s_slot[tid] = is_shared ? Q4_TOP_K   : bucket_slot[off + t0 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool t_valid = (r_loc < tile_n);
    const uint my_tok = t_valid ? s_tok[r_loc] : 0u;
    threadgroup half4* xd = (threadgroup half4*)(s_x + r_loc * 64u + k_qtr * 16u);
    threadgroup half* wdg = s_wg + r_loc * 64u + k_qtr * 16u;
    threadgroup half* wdu = s_wu + r_loc * 64u + k_qtr * 16u;

    bfloat2 sbg_cur = ((device const bfloat2*)pg)[0];
    bfloat2 sbu_cur = ((device const bfloat2*)pu)[0];
    uint2 w2g_cur = uint2(0u), w2u_cur = uint2(0u);
    if (is_shared) {
#if Q4_NE_BITS != 8u
        w2g_cur = *(device const uint2*)(pg + Q4_H_SB + k_qtr * 8u);
        w2u_cur = *(device const uint2*)(pu + Q4_H_SB + k_qtr * 8u);
#endif
    } else {
#if Q4_EGU_BITS != 8u
        w2g_cur = *(device const uint2*)(pg + Q4_H_SB + k_qtr * 8u);
        w2u_cur = *(device const uint2*)(pu + Q4_H_SB + k_qtr * 8u);
#endif
    }

    for (uint g = 0u; g < Q4_H_G; ++g) {
        if (t_valid) {
            device const half4* xs = (device const half4*)(X + (ulong)my_tok * (ulong)Q4_H + (ulong)(g * 64u + k_qtr * 16u));
            xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
        } else {
            xd[0] = half4(0); xd[1] = half4(0); xd[2] = half4(0); xd[3] = half4(0);
        }

        {
            const float scg = float(sbg_cur.x), big = float(sbg_cur.y);
            const float scu = float(sbu_cur.x), biu = float(sbu_cur.y);
            if (is_shared) {
#if Q4_NE_BITS == 8u
                device const uchar* qpg = pg + Q4_H_SB + g * 64u + k_qtr * 16u;
                device const uchar* qpu = pu + Q4_H_SB + g * 64u + k_qtr * 16u;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    wdg[i] = half(fma(float(qpg[i]), scg, big));
                    wdu[i] = half(fma(float(qpu[i]), scu, biu));
                }
#else
                unpack_q4_u32_to_half(w2g_cur.x, scg, big, wdg);
                unpack_q4_u32_to_half(w2g_cur.y, scg, big, wdg + 8u);
                unpack_q4_u32_to_half(w2u_cur.x, scu, biu, wdu);
                unpack_q4_u32_to_half(w2u_cur.y, scu, biu, wdu + 8u);
#endif
            } else {
#if Q4_EGU_BITS == 8u
                device const uchar* qpg = pg + Q4_H_SB + g * 64u + k_qtr * 16u;
                device const uchar* qpu = pu + Q4_H_SB + g * 64u + k_qtr * 16u;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    wdg[i] = half(fma(float(qpg[i]), scg, big));
                    wdu[i] = half(fma(float(qpu[i]), scu, biu));
                }
#else
                unpack_q4_u32_to_half(w2g_cur.x, scg, big, wdg);
                unpack_q4_u32_to_half(w2g_cur.y, scg, big, wdg + 8u);
                unpack_q4_u32_to_half(w2u_cur.x, scu, biu, wdu);
                unpack_q4_u32_to_half(w2u_cur.y, scu, biu, wdu + 8u);
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g + 1u < Q4_H_G) {
            const uint gn = g + 1u;
            sbg_cur = ((device const bfloat2*)pg)[gn];
            sbu_cur = ((device const bfloat2*)pu)[gn];
            if (is_shared) {
#if Q4_NE_BITS != 8u
                w2g_cur = *(device const uint2*)(pg + Q4_H_SB + gn * 32u + k_qtr * 8u);
                w2u_cur = *(device const uint2*)(pu + Q4_H_SB + gn * 32u + k_qtr * 8u);
#endif
            } else {
#if Q4_EGU_BITS != 8u
                w2g_cur = *(device const uint2*)(pg + Q4_H_SB + gn * 32u + k_qtr * 8u);
                w2u_cur = *(device const uint2*)(pu + Q4_H_SB + gn * 32u + k_qtr * 8u);
#endif
            }
        }

        if (tile_n <= 8u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mwg, mwu, mx0;
                simdgroup_load(mx0, s_x + 0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mwg, s_wg + m_off * 64u + kk, 64u);
                simdgroup_multiply_accumulate(g0, mwg, mx0, g0);
                simdgroup_load(mwu, s_wu + m_off * 64u + kk, 64u);
                simdgroup_multiply_accumulate(u0, mwu, mx0, u0);
            }
        } else if (tile_n <= 16u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mwg, mwu, mx0, mx1;
                simdgroup_load(mx0, s_x + 0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x + 8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mwg, s_wg + m_off * 64u + kk, 64u);
                simdgroup_multiply_accumulate(g0, mwg, mx0, g0);
                simdgroup_multiply_accumulate(g1, mwg, mx1, g1);
                simdgroup_load(mwu, s_wu + m_off * 64u + kk, 64u);
                simdgroup_multiply_accumulate(u0, mwu, mx0, u0);
                simdgroup_multiply_accumulate(u1, mwu, mx1, u1);
            }
        } else {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mwg, mwu, mx0, mx1, mx2, mx3;
                simdgroup_load(mx0, s_x +  0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + 24u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mwg, s_wg + m_off * 64u + kk, 64u);
                simdgroup_multiply_accumulate(g0, mwg, mx0, g0);
                simdgroup_multiply_accumulate(g1, mwg, mx1, g1);
                simdgroup_multiply_accumulate(g2, mwg, mx2, g2);
                simdgroup_multiply_accumulate(g3, mwg, mx3, g3);
                simdgroup_load(mwu, s_wu + m_off * 64u + kk, 64u);
                simdgroup_multiply_accumulate(u0, mwu, mx0, u0);
                simdgroup_multiply_accumulate(u1, mwu, mx1, u1);
                simdgroup_multiply_accumulate(u2, mwu, mx2, u2);
                simdgroup_multiply_accumulate(u3, mwu, mx3, u3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sog = s_out_g + sg * 64u;
    threadgroup float* sou = s_out_u + sg * 64u;
    const uint n_cols = (tile_n + 7u) >> 3;
    for (uint c = 0u; c < n_cols; ++c) {
        if (c == 0u)      { simdgroup_store(g0, sog, 8u); simdgroup_store(u0, sou, 8u); }
        else if (c == 1u) { simdgroup_store(g1, sog, 8u); simdgroup_store(u1, sou, 8u); }
        else if (c == 2u) { simdgroup_store(g2, sog, 8u); simdgroup_store(u2, sou, 8u); }
        else              { simdgroup_store(g3, sog, 8u); simdgroup_store(u3, sou, 8u); }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_off = c * 8u;
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint idx = lane + p * 32u;
            const uint i = idx >> 3;
            const uint j = idx & 7u;
            const uint loc_n = n_off + j;
            if (loc_n < tile_n) {
                const uint b = s_tok[loc_n];
                const uint ks = s_slot[loc_n];
                inter[((ulong)b * (ulong)Q4_NUM_SLOTS + (ulong)ks) * (ulong)Q4_MOE_I + (ulong)(row_base + m_off + i)] = half(silu_f(sog[idx]) * sou[idx]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Hardware-MMA Expert-Bucketed MoE Down (FP16 inter + FP16 down_tmp, indirect compact tiles): Grid (Q4_H/32, nt, 1), TG (128,1,1)
kernel void q4_moe_down_bucket_mma(
    device const uchar*  sw_down     [[buffer(0)]],
    device const uchar*  sh_down     [[buffer(1)]],
    device const half*   inter       [[buffer(2)]], // [B, Q4_NUM_SLOTS, Q4_MOE_I] FP16
    device const uint*   exp_counts  [[buffer(3)]], // [Q4_NUM_EXPERTS]
    device const uint*   exp_offsets [[buffer(4)]], // [Q4_NUM_EXPERTS]
    device const uint*   bucket_tok  [[buffer(5)]], // [B * Q4_TOP_K]
    device const uint*   bucket_slot [[buffer(6)]], // [B * Q4_TOP_K]
    device half*         down_tmp    [[buffer(7)]], // [B, Q4_NUM_SLOTS, Q4_H] FP16
    constant BatchArgs&  args        [[buffer(8)]],
    device const uint2*  moe_tiles   [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    const uint2 tile = moe_tiles[tgid.y];
    const uint e = tile.x;
    const uint t0 = tile.y;
    const bool is_shared = (e == Q4_NUM_EXPERTS);
    const uint count = is_shared ? args.B : exp_counts[e];
    if (t0 >= count) return;

    threadgroup half  s_x[32 * 64];
    threadgroup half  s_w[32 * 64];
    threadgroup float s_out[4 * 64];
    threadgroup uint  s_tok[32];
    threadgroup uint  s_slot[32];

    const uint row_base = tgid.x * 32u;
    const uint off = is_shared ? 0u : exp_offsets[e];
    const uint r_loc = tid >> 2;
    const uint k_qtr = tid & 3u;
    const ulong erow = is_shared ? (ulong)(row_base + r_loc) : ((ulong)e * (ulong)Q4_H + (ulong)(row_base + r_loc));

    device const uchar* dp = is_shared
        ? (sh_down + erow * ((ulong)Q4_MOE_IG * Q4_NE_GB))
        : (sw_down + erow * ((ulong)Q4_MOE_IG * Q4_EDN_GB));
    const uint m_off = sg * 8u;
    const uint lane = tid & 31u;
    const uint tile_n = min(32u, count - t0);
    if (tid < tile_n) {
        s_tok[tid]  = is_shared ? (t0 + tid) : bucket_tok[off + t0 + tid];
        s_slot[tid] = is_shared ? Q4_TOP_K   : bucket_slot[off + t0 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool t_valid = (r_loc < tile_n);
    const ulong my_inter_base = t_valid ? (((ulong)s_tok[r_loc] * (ulong)Q4_NUM_SLOTS + (ulong)s_slot[r_loc]) * (ulong)Q4_MOE_I) : 0ul;

    for (uint g = 0u; g < Q4_MOE_IG; ++g) {
        threadgroup half* wd = s_w + r_loc * 64u + k_qtr * 16u;
        const bfloat2 sb = ((device const bfloat2*)dp)[g];
        const float sc = float(sb.x), bi = float(sb.y);
        if (is_shared) {
#if Q4_NE_BITS == 8u
            device const uchar* qp = dp + Q4_MOE_ISB + g * 64u + k_qtr * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) wd[i] = half(fma(float(qp[i]), sc, bi));
#else
            const uint2 w2 = *(device const uint2*)(dp + Q4_MOE_ISB + g * 32u + k_qtr * 8u);
            unpack_q4_u32_to_half(w2.x, sc, bi, wd);
            unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8u);
#endif
        } else {
#if Q4_EDN_BITS == 8u
            device const uchar* qp = dp + Q4_MOE_ISB + g * 64u + k_qtr * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) wd[i] = half(fma(float(qp[i]), sc, bi));
#elif Q4_EDN_BITS == 5u
            device const uint* gw = (device const uint*)(dp + Q4_MOE_ISB + g * 40u);
            const uint idx_base = k_qtr * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint bit = (idx_base + i) * 5u;
                uint wi = bit >> 5;
                uint sh = bit & 31u;
                uint v = gw[wi] >> sh;
                if (sh > 27u) v |= gw[wi + 1u] << (32u - sh);
                wd[i] = half(fma(float(v & 0x1Fu), sc, bi));
            }
#else
            const uint2 w2 = *(device const uint2*)(dp + Q4_MOE_ISB + g * 32u + k_qtr * 8u);
            unpack_q4_u32_to_half(w2.x, sc, bi, wd);
            unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8u);
#endif
        }

        threadgroup half4* xd = (threadgroup half4*)(s_x + r_loc * 64u + k_qtr * 16u);
        if (t_valid) {
            device const half4* xs = (device const half4*)(inter + my_inter_base + (ulong)(g * 64u + k_qtr * 16u));
            xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
        } else {
            xd[0] = half4(0); xd[1] = half4(0); xd[2] = half4(0); xd[3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tile_n <= 8u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x + 0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            }
        } else if (tile_n <= 16u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0, mx1;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x + 0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x + 8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
        } else {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0, mx1, mx2, mx3;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x +  0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + 24u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* so = s_out + sg * 64u;
    const uint n_cols = (tile_n + 7u) >> 3;
    for (uint c = 0u; c < n_cols; ++c) {
        if (c == 0u)      simdgroup_store(acc0, so, 8u);
        else if (c == 1u) simdgroup_store(acc1, so, 8u);
        else if (c == 2u) simdgroup_store(acc2, so, 8u);
        else              simdgroup_store(acc3, so, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_off = c * 8u;
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint idx = lane + p * 32u;
            const uint i = idx >> 3;
            const uint j = idx & 7u;
            const uint loc_n = n_off + j;
            if (loc_n < tile_n) {
                const uint b = s_tok[loc_n];
                const uint ks = s_slot[loc_n];
                down_tmp[((ulong)b * (ulong)Q4_NUM_SLOTS + (ulong)ks) * (ulong)Q4_H + (ulong)(row_base + m_off + i)] = half(so[idx]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Vectorized float4 weighted MoE reduction (FP16 down_tmp -> FP32 hidden_hc[B, Q4_HC_DIM]): Grid (ceil(Q4_H_V4/256), B, 1), TG (256,1,1)
kernel void q4_moe_reduce_inject_batch(
    device const half*  down_tmp  [[buffer(0)]], // [B, Q4_NUM_SLOTS, Q4_H] FP16
    device const float* top_w     [[buffer(1)]], // [B, Q4_NUM_SLOTS]
    device const float* inject    [[buffer(2)]], // [B, 4]
    device float*       hidden_hc [[buffer(3)]], // [B, Q4_HC_DIM]
    constant BatchArgs& args      [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint j4 = tgid.x * 256u + tid;
    const uint b = tgid.y;
    if (j4 >= Q4_H_V4 || b >= args.B) return;

    float4 acc = float4(0.0f);
    device const half4* d4 = (device const half4*)down_tmp;
    const ulong base4 = (ulong)b * (ulong)Q4_NUM_SLOTS * (ulong)Q4_H_V4 + (ulong)j4;
    const ulong wb = (ulong)b * (ulong)Q4_NUM_SLOTS;
    #pragma unroll
    for (uint k = 0u; k < Q4_NUM_SLOTS; ++k) {
        acc = fma(float4(d4[base4 + (ulong)k * (ulong)Q4_H_V4]), float4(top_w[wb + (ulong)k]), acc);
    }
    const float4 inj = ((device const float4*)inject)[b];
    const ulong hb4 = (ulong)b * (ulong)Q4_HC_V4 + (ulong)j4;
    device float4* h4 = (device float4*)hidden_hc;
    h4[hb4]                        += acc * inj.x;
    h4[hb4 + (ulong)Q4_H_V4]       += acc * inj.y;
    h4[hb4 + 2ul * (ulong)Q4_H_V4] += acc * inj.z;
    h4[hb4 + 3ul * (ulong)Q4_H_V4] += acc * inj.w;
}

// Convert a single [Q4_H] row (e.g. token `pos0` of X[B, Q4_H]) to half[Q4_H] + gsum[Q4_H_G] for half4 q4_lm_head_argmax
// Grid (1, 1, 1), TG (256, 1, 1)
kernel void q4_prescale_row(
    device const float* X      [[buffer(0)]],
    device half*        x_half [[buffer(1)]],
    device float*       x_gsum [[buffer(2)]],
    constant BatchArgs& args   [[buffer(3)]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    const uint sub = tid & 7u;
    for (uint g = tid >> 3; g < Q4_H_G; g += 32u) {
        const uint off = g * 64u + sub * 8u;
        device const float4* xp = (device const float4*)(X + (ulong)args.pos0 * (ulong)Q4_H + (ulong)off);
        half4 h0 = half4(xp[0]), h1 = half4(xp[1]);
        ((device half4*)(x_half + off))[0] = h0;
        ((device half4*)(x_half + off))[1] = h1;
        float4 s4 = float4(h0) + float4(h1);
        float gp = (s4.x + s4.y) + (s4.z + s4.w);
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u) x_gsum[g] = gp;
    }
}

// ============================================================================
// BATCHED LOOP ADAPTER KERNELS (PREFILL B = 1..256, EXACT FP32/BF16 MATH!)
// ============================================================================
struct Q4LoopBatchArgs {
    uint B;
    uint op;        // 1 = WorkspaceEntry, 2 = CrossPassMixer
    uint delta_rms; // 1 = v4 delta_rms_match
    uint flags;     // copy bitmask: 1=anchor, 2=m_prev, 4=m0
    uint M;
    uint K;
    float cd_omega;
    uint _pad;
};

// Grid (4, B, 1), TG (256, 1, 1)
kernel void q4_loop_prep_batch(
    device const float*      hidden_hc [[buffer(0)]], // [B, Q4_HC_DIM]
    device const float*      anchor    [[buffer(1)]], // [B, Q4_HC_DIM]
    device const float*      m_prev    [[buffer(2)]], // [B, Q4_HC_DIM]
    device const float*      norm_a    [[buffer(3)]], // [Q4_HC_DIM]
    device const float*      norm_s    [[buffer(4)]], // [Q4_HC_DIM]
    device float*            norm_cat  [[buffer(5)]], // [B, 2 * Q4_HC_DIM]
    device float*            rms_buf   [[buffer(6)]], // [B, 4]
    constant Q4LoopBatchArgs& args     [[buffer(7)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    threadgroup float s_aux[8];
    threadgroup float s_aux2[8];
    const uint s = tgid.x;
    const uint b = tgid.y;
    if (b >= args.B || s >= 4u) return;
    const bool is_entry = (args.op == 1u);
    const uint sbase = s * Q4_H;
    const ulong b_hc = (ulong)b * (ulong)Q4_HC_DIM + (ulong)sbase;
    const ulong b_cat = (ulong)b * (2ul * (ulong)Q4_HC_DIM) + (ulong)sbase;

    float msq_l = 0.0f, rsq_l = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < Q4_H_PASSES; ++p) {
        const uint loc = p * 2048u + tid * 8u;
        if (loc < Q4_H) {
            device const float4* mp = (device const float4*)(m_prev + b_hc + (ulong)loc);
            msq_l += dot(mp[0], mp[0]) + dot(mp[1], mp[1]);
            device const float4* refp = (device const float4*)((is_entry ? anchor : hidden_hc) + b_hc + (ulong)loc);
            rsq_l += dot(refp[0], refp[0]) + dot(refp[1], refp[1]);
        }
    }
    float msq = simd_sum(msq_l);
    float rsq = simd_sum(rsq_l);
    if (lane == 0u) { s_aux[sg] = msq; s_aux2[sg] = rsq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tm = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        float tr = simd_sum((lane < 8u) ? s_aux2[lane] : 0.0f);
        if (lane == 0u) {
            s_aux[0] = rsqrt(tm / float(Q4_H) + 1e-6f);
            float rms_ref = sqrt(tr / float(Q4_H) + 1e-6f);
            rms_buf[(ulong)b * 4ul + s] = rms_ref;
            s_aux[1] = 1.0f / rms_ref;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = s_aux[0];
    const float inv_a = s_aux[1];
    #pragma unroll
    for (uint p = 0u; p < Q4_H_PASSES; ++p) {
        const uint loc = p * 2048u + tid * 8u;
        if (loc < Q4_H) {
            const uint ch_off = sbase + loc;
            device const float4* mp = (device const float4*)(m_prev + b_hc + (ulong)loc);
            device const float4* nsp = (device const float4*)(norm_s + ch_off);
            ((device float4*)(norm_cat + b_cat + (ulong)loc))[0] = mp[0] * inv_s * nsp[0];
            ((device float4*)(norm_cat + b_cat + (ulong)loc))[1] = mp[1] * inv_s * nsp[1];
            if (is_entry) {
                device const float4* ap = (device const float4*)(anchor + b_hc + (ulong)loc);
                device const float4* nap = (device const float4*)(norm_a + ch_off);
                ((device float4*)(norm_cat + b_cat + (ulong)Q4_HC_DIM + (ulong)loc))[0] = ap[0] * inv_a * nap[0];
                ((device float4*)(norm_cat + b_cat + (ulong)Q4_HC_DIM + (ulong)loc))[1] = ap[1] * inv_a * nap[1];
            }
        }
    }
}

// Grid ((M + 7) / 8, B, 1), TG (256, 1, 1) -> 1 row per SG!
kernel void q4_loop_bf16_mv_batch(
    device const bfloat*      W    [[buffer(0)]], // [M, K]
    device const float*       X    [[buffer(1)]], // [B, x_stride]
    device float*             Y    [[buffer(2)]], // [B, M]
    constant Q4LoopBatchArgs& args [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 8u + sg;
    const uint b = tgid.y;
    if (row >= args.M || b >= args.B) return;
    const uint k4 = args.K >> 2;
    const ulong x_stride = (ulong)args.flags;
    device const bfloat4* wp = (device const bfloat4*)(W + (ulong)row * (ulong)args.K);
    device const float4*  xp = (device const float4*)(X + (ulong)b * x_stride);
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        acc += dot(float4(wp[i]), xp[i]);
    }
    float v = simd_sum(acc);
    if (lane == 0u) Y[(ulong)b * (ulong)args.M + (ulong)row] = v;
}

// Grid (4, B, 1), TG (256, 1, 1)
kernel void q4_loop_finish_batch(
    device float*             hidden_hc [[buffer(0)]], // [B, Q4_HC_DIM]
    device const float*       anchor    [[buffer(1)]], // [B, Q4_HC_DIM]
    device const float*       norm_cat  [[buffer(2)]], // [B, 2 * Q4_HC_DIM]
    device const float*       delta     [[buffer(3)]], // [B, Q4_HC_DIM]
    device const float*       rms_buf   [[buffer(4)]], // [B, 4]
    device const float*       gate0     [[buffer(5)]], // [Q4_HC_DIM]
    device const float*       gate1     [[buffer(6)]], // [Q4_HC_DIM]
    constant Q4LoopBatchArgs& args      [[buffer(7)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup float s_aux[8];
    const uint s = tgid.x;
    const uint b = tgid.y;
    if (b >= args.B || s >= 4u) return;
    const bool is_entry = (args.op == 1u);
    const uint sbase = s * Q4_H;
    const ulong b_hc = (ulong)b * (ulong)Q4_HC_DIM + (ulong)sbase;
    const ulong b_cat = (ulong)b * (2ul * (ulong)Q4_HC_DIM) + (ulong)sbase;
    const float rms_ref = rms_buf[(ulong)b * 4ul + s];
    float d_scale = 1.0f;
    if (args.delta_rms != 0u) {
        float dsq_l = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < Q4_H_PASSES; ++p) {
            const uint loc = p * 2048u + tid * 8u;
            if (loc < Q4_H) {
                device const float4* dp = (device const float4*)(delta + b_hc + (ulong)loc);
                dsq_l += dot(dp[0], dp[0]) + dot(dp[1], dp[1]);
            }
        }
        float dsq = simd_sum(dsq_l);
        if (lane == 0u) s_aux[sg] = dsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[0] = rms_ref * rsqrt(t / float(Q4_H) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        d_scale = s_aux[0];
    }
    #pragma unroll
    for (uint p = 0u; p < Q4_H_PASSES; ++p) {
        const uint loc = p * 2048u + tid * 8u;
        if (loc < Q4_H) {
            const uint ch_off = sbase + loc;
            const ulong b8 = b_hc + (ulong)loc;
            const ulong b16 = b_cat + (ulong)loc;
            device const float4* dp = (device const float4*)(delta + b8);
            float4 d0v = dp[0], d1v = dp[1];
            device const float4* g0p = (device const float4*)(gate0 + ch_off);
            device const float4* g1p = (device const float4*)(gate1 + ch_off);
            if (is_entry) {
                device const float4* ap = (device const float4*)(anchor + b8);
                device const float4* nsp = (device const float4*)(norm_cat + b16);
                float4 a0 = ap[0], a1 = ap[1];
                float4 sh0 = nsp[0] * rms_ref, sh1 = nsp[1] * rms_ref;
                ((device float4*)(hidden_hc + b8))[0] = fma(g0p[0], sh0 - a0, fma(g1p[0], d0v * d_scale, a0));
                ((device float4*)(hidden_hc + b8))[1] = fma(g0p[1], sh1 - a1, fma(g1p[1], d1v * d_scale, a1));
            } else {
                device float4* xp = (device float4*)(hidden_hc + b8);
                xp[0] = fma(g0p[0], xp[0], g1p[0] * (d0v * d_scale));
                xp[1] = fma(g0p[1], xp[1], g1p[1] * (d1v * d_scale));
            }
        }
    }
}

// Grid (4, B, 1), TG (256, 1, 1) -> per-stream outlier_guarded_loopcd_hidden
kernel void q4_loop_cd_batch(
    device float*             hidden_hc  [[buffer(0)]], // [B, Q4_HC_DIM]
    device const float*       m0         [[buffer(1)]], // [B, Q4_HC_DIM]
    constant Q4LoopBatchArgs& args       [[buffer(2)]],
    device const uint*        think_mask [[buffer(3)]], // [B] (1 = apply LoopCD, 0 = skip)
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float s_aux[24];
    const uint s = tgid.x;
    const uint b = tgid.y;
    if (b >= args.B || s >= 4u || args.cd_omega == 0.0f) return;
    if (think_mask != nullptr && think_mask[b] == 0u) return;
    const ulong b_hc = (ulong)b * (ulong)Q4_HC_DIM + (ulong)(s * Q4_H);
    float msq_l = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < Q4_H_PASSES; ++p) {
        const uint loc = p * 2048u + tid * 8u;
        if (loc < Q4_H) {
            device float4* mp = (device float4*)(hidden_hc + b_hc + (ulong)loc);
            msq_l += dot(mp[0], mp[0]) + dot(mp[1], mp[1]);
        }
    }
    float msq = simd_sum(msq_l);
    if (lane == 0u) s_aux[sg] = msq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_aux[0] = 8.0f * sqrt(t / float(Q4_H) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float lim = s_aux[0];
    const float om = args.cd_omega;
    float cnt_l = 0.0f, src_sq = 0.0f, ref_sq = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < Q4_H_PASSES; ++p) {
        const uint loc = p * 2048u + tid * 8u;
        if (loc < Q4_H) {
            const ulong b8 = b_hc + (ulong)loc;
            device float4* mp = (device float4*)(hidden_hc + b8);
            device const float4* rp = (device const float4*)(m0 + b8);
            float4 m0v = mp[0], m1v = mp[1];
            float4 r0v = rp[0], r1v = rp[1];
            float ma[8] = { m0v.x, m0v.y, m0v.z, m0v.w, m1v.x, m1v.y, m1v.z, m1v.w };
            float ra[8] = { r0v.x, r0v.y, r0v.z, r0v.w, r1v.x, r1v.y, r1v.z, r1v.w };
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                bool k = (fabs(ma[i]) <= lim);
                float c = k ? fma(om, ma[i] - ra[i], ma[i]) : ma[i];
                if (k) { cnt_l += 1.0f; src_sq += c * c; ref_sq += ma[i] * ma[i]; }
            }
        }
    }
    float scnt = simd_sum(cnt_l);
    float ssrc = simd_sum(src_sq);
    float sref = simd_sum(ref_sq);
    if (lane == 0u) { s_aux[sg] = scnt; s_aux[8u + sg] = ssrc; s_aux[16u + sg] = sref; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tc = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        float ts = simd_sum((lane < 8u) ? s_aux[8u + lane] : 0.0f);
        float tr = simd_sum((lane < 8u) ? s_aux[16u + lane] : 0.0f);
        if (lane == 0u) {
            float cs = max(tc, 1.0f);
            s_aux[0] = (tc > 0.0f) ? (sqrt(tr / cs + 1e-6f) * rsqrt(ts / cs + 1e-6f)) : 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scl = s_aux[0];
    #pragma unroll
    for (uint p = 0u; p < Q4_H_PASSES; ++p) {
        const uint loc = p * 2048u + tid * 8u;
        if (loc < Q4_H) {
            const ulong b8 = b_hc + (ulong)loc;
            device float4* mp = (device float4*)(hidden_hc + b8);
            device const float4* rp = (device const float4*)(m0 + b8);
            float4 m0v = mp[0], m1v = mp[1];
            float4 r0v = rp[0], r1v = rp[1];
            float ma[8] = { m0v.x, m0v.y, m0v.z, m0v.w, m1v.x, m1v.y, m1v.z, m1v.w };
            float ra[8] = { r0v.x, r0v.y, r0v.z, r0v.w, r1v.x, r1v.y, r1v.z, r1v.w };
            float ca[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                bool k = (fabs(ma[i]) <= lim);
                float c = k ? fma(om, ma[i] - ra[i], ma[i]) : ma[i];
                ca[i] = k ? (c * scl) : c;
            }
            mp[0] = float4(ca[0], ca[1], ca[2], ca[3]);
            mp[1] = float4(ca[4], ca[5], ca[6], ca[7]);
        }
    }
}

// Grid ((B * Q4_HC_V4 + 255) / 256, 1, 1), TG (256, 1, 1) -> copy float4[B * Q4_HC_V4]
kernel void q4_loop_copy_batch(
    device const float4*      src    [[buffer(0)]],
    device float4*            anchor [[buffer(1)]],
    device float4*            m_prev [[buffer(2)]],
    device float4*            m0     [[buffer(3)]],
    constant Q4LoopBatchArgs& args   [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint idx = tgid * 256u + tid;
    if (idx >= args.B * Q4_HC_V4) return;
    float4 v = src[idx];
    if (args.flags & 1u) anchor[idx] = v;
    if (args.flags & 2u) m_prev[idx] = v;
    if (args.flags & 4u) m0[idx]     = v;
}

// Grid: (Q4_H/256, B, 1), TG: (256, 1, 1) -> copy x_in[b, Q4_H] into df_taps[(b * 5 + tap_slot) * Q4_H ..]
// Uses BatchArgs: B = batch_size, M = tap_slot (0..4)
kernel void q4_copy_tap_batch(
    device const float*  x_in    [[buffer(0)]],
    device float*        df_taps [[buffer(1)]],
    constant BatchArgs&  args    [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    const uint b = tgid.y;
    const uint col = tgid.x * 256u + tid;
    if (b >= args.B || col >= Q4_H) return;
    df_taps[((ulong)b * 5ul + (ulong)args.M) * (ulong)Q4_H + (ulong)col] = x_in[(ulong)b * (ulong)Q4_H + (ulong)col];
}
