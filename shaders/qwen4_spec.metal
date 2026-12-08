#include <metal_stdlib>
using namespace metal;

// ============================================================================
// sinter Native Metal 4 Qwen4-35B-A3B Persistent Speculative Verifier (B = 1..5)
//   - Single persistent dispatch for ALL 40 layers (PLE + 81x HC + 30x DeltaNet + 10x QSA FA + 40x Deduplicated MoE)
//   - Reads EVERY weight matrix ONCE across all B tokens (native half4 ALU!)
//   - Non-mutating DeltaNet + PLE conv1d -> 0.25 ms exact 1-dispatch rollback/commit!
//   - Preserves post-layer-39 hidden_hc[B, 8192] for exact Qwen4 MTP chaining!
// ============================================================================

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

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log(1.0f + exp(x)); }

inline float acc_word_prescaled(uint w, float4 xa, float4 xb) {
    float4 q0 = float4(w & 0x000Fu, w & 0x00F0u, w & 0x0F00u, w & 0xF000u);
    uint wh = w >> 16;
    float4 q1 = float4(wh & 0x000Fu, wh & 0x00F0u, wh & 0x0F00u, wh & 0xF000u);
    return dot(q0, xa) + dot(q1, xb);
}

inline float acc_8words_f4_tg(uint4 wa, uint4 wb, threadgroup const float4* xp) {
    return acc_word_prescaled(wa.x, xp[0],  xp[1])
         + acc_word_prescaled(wa.y, xp[2],  xp[3])
         + acc_word_prescaled(wa.z, xp[4],  xp[5])
         + acc_word_prescaled(wa.w, xp[6],  xp[7])
         + acc_word_prescaled(wb.x, xp[8],  xp[9])
         + acc_word_prescaled(wb.y, xp[10], xp[11])
         + acc_word_prescaled(wb.z, xp[12], xp[13])
         + acc_word_prescaled(wb.w, xp[14], xp[15]);
}

inline void unpack_q4_word_h4(uint w, thread half4& qa, thread half4& qb) {
    qa = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu));
    uint hi = w >> 16;
    qb = half4(half(hi & 0xFu), half((hi >> 4) & 0xFu), half((hi >> 8) & 0xFu), half((hi >> 12) & 0xFu));
}

// Cache-line-coalesced Hardware MMA dequant helper: 1 SG (32 lanes) decodes 1 row x 256 weights!
// Reads 128 contiguous bytes (Q4) / 160B (Q5) / 256B (Q8) per row + 4-lane sb broadcast via simd_shuffle!
template<uint BITS>
inline void q4_dequant_row_k256(
    device const uchar* p,
    uint sb_bytes,
    uint k0,
    uint lane,
    threadgroup half* dst_row
) {
    const uint gl = lane >> 3;
    float sc = 0.0f, bi = 0.0f;
    if (lane < 4u) {
        bfloat2 sb = ((device const bfloat2*)p)[(k0 >> 6) + lane];
        sc = float(sb.x);
        bi = float(sb.y);
    }
    sc = simd_shuffle(sc, gl);
    bi = simd_shuffle(bi, gl);
    threadgroup half4* dst4 = (threadgroup half4*)(dst_row + lane * 8u);
    if constexpr (BITS == 8u) {
        device const uchar4* qp = (device const uchar4*)(p + sb_bytes + (ulong)k0 + (ulong)lane * 8ul);
        dst4[0] = half4(fma(float4(qp[0]), sc, bi));
        dst4[1] = half4(fma(float4(qp[1]), sc, bi));
    } else if constexpr (BITS == 5u) {
        const uint g = (k0 >> 6) + gl;
        const uint c_in_64 = (lane & 7u) * 8u;
        device const uint* wp = (device const uint*)(p + sb_bytes + (ulong)g * 40ul);
        float4 q0, q1;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint bit = (c_in_64 + i) * 5u;
            uint wi = bit >> 5, sh = bit & 31u;
            uint v = wp[wi] >> sh;
            if (sh > 27u) v |= wp[wi + 1u] << (32u - sh);
            q0[i] = float(v & 0x1Fu);
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint bit = (c_in_64 + 4u + i) * 5u;
            uint wi = bit >> 5, sh = bit & 31u;
            uint v = wp[wi] >> sh;
            if (sh > 27u) v |= wp[wi + 1u] << (32u - sh);
            q1[i] = float(v & 0x1Fu);
        }
        dst4[0] = half4(fma(q0, sc, bi));
        dst4[1] = half4(fma(q1, sc, bi));
    } else {
        const uint word = ((device const uint*)(p + sb_bytes))[(k0 >> 3) + lane];
        float4 q0 = float4(float(word & 0xFu), float((word >> 4) & 0xFu), float((word >> 8) & 0xFu), float((word >> 12) & 0xFu));
        uint hi = word >> 16;
        float4 q1 = float4(float(hi & 0xFu), float((hi >> 4) & 0xFu), float((hi >> 8) & 0xFu), float((hi >> 12) & 0xFu));
        dst4[0] = half4(fma(q0, sc, bi));
        dst4[1] = half4(fma(q1, sc, bi));
    }
}

inline float acc_q4_group_unscaled_f4_tg(device const uchar* gp, threadgroup const float4* xp) {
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

inline float acc_q8_group_f4_tg(device const uchar* gp, threadgroup const float4* xp) {
    device const uchar4* q = (device const uchar4*)gp;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc += dot(float4(q[i]), xp[i]);
    }
    return acc;
}

inline float acc_q5_group_f4_tg(device const uchar* gp, threadgroup const float4* xp) {
    device const uint* wp = (device const uint*)gp;
    float acc = 0.0f;
    #pragma unroll
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        uint w[5] = {
            wp[half_i * 5u + 0u], wp[half_i * 5u + 1u], wp[half_i * 5u + 2u],
            wp[half_i * 5u + 3u], wp[half_i * 5u + 4u]
        };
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
            acc += dot(qv, xp[half_i * 8u + k]);
        }
    }
    return acc;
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

// Same Qwen4LayerDesc layout as shaders/qwen4.metal (1:1 reuse!)
struct Qwen4SpecLayerDesc {
    uint is_linear;
    uint has_ple;
    uint linear_idx; // 0..29 for linear layers, 0 otherwise
    uint _pad1;

    device const float* attn_hc_norm;
    device const uchar* attn_hc_down;
    device const uchar* attn_hc_up;

    device const float* mlp_hc_norm;
    device const uchar* mlp_hc_down;
    device const uchar* mlp_hc_up;

    device const uchar* in0_p;
    device const uchar* in1_p;
    device const uchar* in2_p;
    device const uchar* in3_p;
    device const uchar* out_p;

    device const float* aux0;
    device const float* aux1;
    device const float* aux2;
    device const float* aux3;

    device void* state0;
    device void* state1;
    device void* state2;
    device void* state3;

    device const half*  router_fp16;
    device const uchar* sw_gate_up_p;
    device const uchar* sw_down_p;
    device const uchar* sh_gate_up_p;
    device const uchar* sh_down_p;

    device const uchar* ple_key_p;
    device const uchar* ple_val_p;
    device const float* ple_norm_key;
    device const float* ple_norm_qry;
    device const float* ple_norm_conv;
    device const float* ple_conv_w;
    device coherent(device) float* ple_conv_state;
};

struct Qwen4SpecMoeMeta {
    uint  ind_f[4]; // MTLDispatchThreadgroupsIndirectArguments for Stage F: {64, nu+1, 1, 0}
    uint  ind_g[4]; // MTLDispatchThreadgroupsIndirectArguments for Stage G: {128, nu+1, 1, 0}
    uint  uexp[66];
    uint  umask[66];
    uint  uslots[66];
    float top_w[72];
    uint  num_u;
    uint  _pad[3];
};

struct Q4SpecStepArg {
    uint layer;
    uint mode; // 0 = attn, 1 = mlp, 2 = final_hc
    uint _p0;
    uint _p1;
};

struct Qwen4SpecScratch {
    device const uchar* embed_p;
    device const float* final_hc_norm;
    device const uchar* final_hc_down;
    device const uchar* final_hc_up;

    device coherent(device) float* hidden_hc;     // [8, 8192] (preserved post-L39 for MTP!)
    device coherent(device) float* hc_normed;     // [8, 8192]
    device coherent(device) float* hc_down_out;   // [8, 4, 260]
    device coherent(device) float* hc_inject;     // [8, 4]
    device coherent(device) float* x_in;          // [8, 2048]
    device coherent(device) half*  x_half;        // [8, 2048] (L1-resident half activations for B=1..8!)
    device coherent(device) float* df_taps;       // [8, 5, 2048] (DFlash2 5-layer hidden taps!)

    device coherent(device) float* ple_emb;       // [8, 2048] (written by CPU before dispatch!)
    device coherent(device) float* ple_key_raw;   // [8, 8192]
    device coherent(device) float* ple_val;       // [8, 2048]
    device coherent(device) float* ple_conv_in;   // [8, 8192] (saved for exact commit!)
    device coherent(device) float* ple_conv_work; // [8192, 9] (scratch copy -> ZERO 72-reg spill!)

    device coherent(device) float* qkv;           // [8, 8192] (FA q_proj)
    device coherent(device) float* z;             // [8, 4096]
    device coherent(device) float* k_tmp;         // [8, 512]
    device coherent(device) float* v_tmp;         // [8, 512]
    device coherent(device) float* idx_qk;        // [8, 640]
    device coherent(device) float* idx_q_rope;    // [8, 512]
    device coherent(device) uint*  qsa_blocks;    // [8, 512]
    device coherent(device) float* qsa_scores;    // [8, max_blocks]
    device coherent(device) float* q_rope;        // [8, 4096]
    device coherent(device) float* head_out;      // [8, 4096]
    device coherent(device) float* head_sq4;      // [8, 64]
    device coherent(device) half*  attn_half;     // [8, 4096]
    device coherent(device) float* attn_gsum;     // [8, 64]
    device coherent(device) float* o_tmp;         // [8, 2048]

    device coherent(device) float* router_logits; // [8, 256]
    device coherent(device) float* shared_logit;  // [8]
    device coherent(device) half*  inter;         // [8, 9, 512]
    device coherent(device) float* down_tmp;      // [8, 9, 2048]

    device coherent(device) half*  final_half;    // [8, 2048]
    device coherent(device) float* final_gsum;    // [8, 32]

    // Replay buffers for 1-dispatch exact DeltaNet commit across all 30 linear layers!
    device coherent(device) float* replay_qkv;    // [30, 8, 8192]
    device coherent(device) float* replay_ab;     // [30, 8, 64] (0..31 = a, 32..63 = b)

    // Deduplicated MoE routing metadata for standalone zero-spill verifier kernels!
    device Qwen4SpecMoeMeta* moe_meta;
};

struct Qwen4SpecRunArgs {
    uint  tokens[8];
    uint  B;
    uint  pos0;
    uint  max_seq;
    uint  num_layers;
    float eps;
    uint  max_blocks;
    uint  stage_mask; // bit 0=PLE, 1=HC, 2=A, 3=B, 4=C, 5=D+E, 6=F, 7=G, 8=H (0x1FF=all)
    uint  cd_mask;    // bit b: apply LoopCD-Hidden on slot b (thinking-only gate)
    uint  tree_mode;  // 0 = linear, 1 = RootSplit, 2 = Depth1Split, 3 = Multi-Slot Speculative
    uint  df_tap_layers[5]; // [20,24,28,32,36] when DFlash2 attached, 0xFFFFFFFF otherwise
    uint  multi_groups_packed; // tree_mode==3: 4 packed bytes, each = (g_start << 4) | g_len (1..4)
    uint  num_multi_groups;    // tree_mode==3: number of concurrent streams (1..4)
    int   rope_delta;          // M-RoPE offset after multimodal prefill (0 for text-only)
};

inline uint q4_tree_pos_off(uint tree_mode, uint b) {
    if (tree_mode == 1u && b == 3u) return 1u;
    if (tree_mode == 2u && b == 3u) return 2u;
    return b;
}

inline uint q4_tree_mask(uint tree_mode, uint b) {
    if (tree_mode == 1u) {
        if (b == 0u) return 1u;
        if (b == 1u) return 3u;
        if (b == 2u) return 7u;
        return 9u; // bits 0, 3
    } else if (tree_mode == 2u) {
        if (b == 0u) return 1u;
        if (b == 1u) return 3u;
        if (b == 2u) return 7u;
        return 11u; // bits 0, 1, 3
    }
    return (1u << (b + 1u)) - 1u;
}

struct Qwen4SpecLoopStep {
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

struct Qwen4SpecLoopState {
    device const Qwen4SpecLoopStep* steps;          // [num_exec_layers]
    device coherent(device) float*  anchor;         // [5, 8192]
    device coherent(device) float*  m_prev;         // [5, 8192]
    device coherent(device) float*  m0;             // [5, 8192]
    device coherent(device) float*  norm_cat;       // [5, 16384]
    device coherent(device) float*  low;            // [5, 128]
    device coherent(device) float*  delta;          // [5, 8192]
    device coherent(device) float*  rms_buf;        // [5, 4]
    device coherent(device) float*  echolock_state; // [16]
};

// ============================================================================
// 1. PERSISTENT SINGLE-DISPATCH B=1..5 SPECULATIVE VERIFIER (ALL 40/56/72 LAYERS!)
//    TG memory: s_xh[5 * 2048] (20,480 B) + s_gs[5 * 32] (640 B) + small aux (~1.5 KB) = ~22.6 KB!
// ============================================================================
template<typename ScorePtr, typename BlkPtr>
inline void q4s_radix_topk512_tg(
    ScorePtr scores,
    uint nb,
    BlkPtr blks,
    threadgroup uint* s_raw,
    uint tid,
    uint sg,
    uint lane
) {
    threadgroup atomic_uint* s_hist = (threadgroup atomic_uint*)s_raw;
    threadgroup uint* s_meta = s_raw + 256u;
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
        for (uint x = tid; x < nb; x += 256u) {
            const uint kv = as_type<uint>(max(scores[x], 0.0f));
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

    for (uint x = tid; x < nb; x += 256u) {
        const uint kv = as_type<uint>(max(scores[x], 0.0f));
        if (kv > thresh) {
            uint pos = atomic_fetch_add_explicit(s_out_cnt, 1u, memory_order_relaxed);
            if (pos < Q4_IDX_TOPK) blks[pos] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

struct Qwen4MultiSlotMeta {
    ulong state0[8];    // dn_conv (linear) or kv_k_pages (full attn)
    ulong state1[8];    // dn_rec  (linear) or kv_v_pages (full attn)
    ulong state2[8];    // ple_conv_state (PLE layer) or idx_raw_k (full attn)
    ulong state3[8];    // idx_blk_k (full attn)
    uint  slot_pos[8];  // current pos for each active sequence b=0..B-1
};

template<bool MULTI_SLOT = false, bool HAS_LOOP = false>
kernel void qwen4_persistent_verify_b5_tpl(
    device const Qwen4SpecLayerDesc*     layers     [[buffer(0)]],
    device const Qwen4SpecScratch*       sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant Qwen4SpecRunArgs&           args       [[buffer(3)]],
    device const Qwen4MultiSlotMeta*     slot_metas [[buffer(4)]],
    device const Qwen4SpecLoopState*     loop_ptr   [[buffer(5)]],
    uint tgid                                   [[threadgroup_position_in_grid]],
    uint num_tgs                                [[threadgroups_per_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint sg                                     [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]]
) {
    device const Qwen4SpecScratch& sc = sc_ptr[0];

    // 12,672 B half buffer (fits cache-line MMA As[8*264]+Bg[8*264]+Bu[8*264]=12,672 B, sf[2048]=8,192 B!)
    // Total TG-SRAM = 15.1 KB (< 16 KB -> MAXIMUM occupancy on Apple Silicon!)
    threadgroup half  s_xh[6336];
    threadgroup float s_gs[8 * 32];
    threadgroup float s_aux[72];     // [0..63] = 8 tokens x 8 SGs partials (or top_ids[64]), [64..71] = 8 inv_rms
    threadgroup uint  s_uexp[66];    // up to 8 * 8 + 1 = 65 unique experts
    threadgroup uint  s_umask[66];   // 8-bit active token mask per unique expert
    threadgroup uint  s_uslots[66];  // 4-bit slot per token: (slot_b << (b*4)) (8 * 4 = 32 bits!)
    threadgroup float s_top_w[8 * 9];
    threadgroup uint  s_num_u;

    const uint mma_ks = sg * 32u;          // 8-way K-split across 256 K-columns (0, 32, ..., 224)
    threadgroup half* mma_As = s_xh;
    threadgroup half* mma_Bs = s_xh + 2112u; // 8 * 264 = 2112
    threadgroup half* mma_Bu = s_xh + 4224u; // 4224 + 2112 = 6336

    const uint B = args.B;
    const uint full_mask = (1u << B) - 1u;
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

    // 0. Embed B tokens -> tile across 4 Hyper-Connection streams (tgid < B)
    if (tgid < B) {
        const uint b = tgid;
        const ulong tok = (ulong)args.tokens[b];
        device const uchar* ep = sc.embed_p + tok * (32ul * Q4_NE_GB);
        const uint g = tid >> 3;
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x), bv = float(sb.y);
        const ulong hbase = (ulong)b * 8192ul;
#if Q4_NE_BITS == 8u
        device const uchar* qptr = ep + 128u + tid * 8u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float val = fma(float(qptr[i]), sv, bv);
            uint col = tid * 8u + i;
            sc.hidden_hc[hbase + col]          = val;
            sc.hidden_hc[hbase + 2048u + col]  = val;
            sc.hidden_hc[hbase + 4096u + col]  = val;
            sc.hidden_hc[hbase + 6144u + col]  = val;
        }
#else
        const uint word = ((device const uint*)(ep + 128u))[tid];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float val = fma(float((word >> (i * 4u)) & 0xFu), sv, bv);
            uint col = tid * 8u + i;
            sc.hidden_hc[hbase + col]          = val;
            sc.hidden_hc[hbase + 2048u + col]  = val;
            sc.hidden_hc[hbase + 4096u + col]  = val;
            sc.hidden_hc[hbase + 6144u + col]  = val;
        }
#endif
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    const uint total_steps = args.num_layers * 2u;
    for (uint step = 0u; step <= total_steps; ++step) {
        const bool is_final = (step == total_steps);
        const uint layer = is_final ? 0u : (step >> 1);
        const bool is_mlp = (!is_final) && ((step & 1u) != 0u);
        device const Qwen4SpecLayerDesc& L = layers[layer];

        // --------------------------------------------------------------------
        // OPTIONAL LOOP ADAPTER PRE-OP (WorkspaceEntry / CrossPassMixer, B=1..5)
        // --------------------------------------------------------------------
        if constexpr (HAS_LOOP) {
            if (!is_final && !is_mlp) {
                device const Qwen4SpecLoopState& LS = loop_ptr[0];
                device const Qwen4SpecLoopStep& ST = LS.steps[layer];
                if (ST.pre_op != 0u) {
                    const bool is_entry = (ST.pre_op == 1u);
                    // 1. Per-stream RMSNorm of m_prev (+ anchor if Entry) across B*4 streams
                    for (uint work = tgid; work < B * 4u; work += num_tgs) {
                        const uint b = work >> 2;
                        const uint s = work & 3u;
                        const uint ch_off = s * 2048u + tid * 8u;
                        const ulong b8 = (ulong)b * 8192ul + (ulong)ch_off;
                        const ulong b16 = (ulong)b * 16384ul + (ulong)ch_off;

                        device const coherent(device) float4* mp = (device const coherent(device) float4*)(LS.m_prev + b8);
                        float4 m0v = mp[0], m1v = mp[1];
                        float msq = simd_sum(dot(m0v, m0v) + dot(m1v, m1v));
                        if (lane == 0u) s_aux[sg] = msq;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                            if (lane == 0u) s_aux[0] = rsqrt(t / 2048.0f + 1e-6f);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const float inv_s = s_aux[0];
                        device const float4* nsp = (device const float4*)(ST.norm_s + ch_off);
                        ((device coherent(device) float4*)(LS.norm_cat + b16))[0] = m0v * inv_s * nsp[0];
                        ((device coherent(device) float4*)(LS.norm_cat + b16))[1] = m1v * inv_s * nsp[1];

                        device const coherent(device) float4* refp = (device const coherent(device) float4*)((is_entry ? LS.anchor : sc.hidden_hc) + b8);
                        float4 r0v = refp[0], r1v = refp[1];
                        float rsq = simd_sum(dot(r0v, r0v) + dot(r1v, r1v));
                        if (lane == 0u) s_aux[sg] = rsq;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                            if (lane == 0u) {
                                float rms_ref = sqrt(t / 2048.0f + 1e-6f);
                                LS.rms_buf[b * 4u + s] = rms_ref;
                                s_aux[0] = 1.0f / rms_ref;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (is_entry) {
                            const float inv_a = s_aux[0];
                            device const float4* nap = (device const float4*)(ST.norm_a + ch_off);
                            ((device coherent(device) float4*)(LS.norm_cat + b16 + 8192ul))[0] = r0v * inv_a * nap[0];
                            ((device coherent(device) float4*)(LS.norm_cat + b16 + 8192ul))[1] = r1v * inv_a * nap[1];
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);

                    // 2. low[B, 128] = mat_a[128, K] @ norm_cat[B, K] (reads mat_a ONCE across B tokens!)
                    {
                        const uint k_dim = is_entry ? 16384u : 8192u;
                        const uint k4 = k_dim >> 2;
                        for (uint r = global_sg; r < 128u; r += total_sgs) {
                            device const bfloat4* wp = (device const bfloat4*)(ST.mat_a + (ulong)r * (ulong)k_dim);
                            float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                            for (uint i = lane; i < k4; i += 32u) {
                                float4 wv = float4(wp[i]);
                                for (uint b = 0u; b < B; ++b) {
                                    device const coherent(device) float4* xp = (device const coherent(device) float4*)(LS.norm_cat + (ulong)b * 16384ul);
                                    acc[b] += dot(wv, xp[i]);
                                }
                            }
                            for (uint b = 0u; b < B; ++b) {
                                float v = simd_sum(acc[b]);
                                if (lane == 0u) LS.low[b * 128u + r] = v;
                            }
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);

                    // 3. delta[B, 8192] = mat_b[8192, 128] @ low[B, 128] (reads mat_b ONCE across B tokens!)
                    {
                        threadgroup float* s_low = (threadgroup float*)s_xh;
                        for (uint idx = tid; idx < B * 128u; idx += 256u) s_low[idx] = LS.low[idx];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint c = global_sg; c < 8192u; c += total_sgs) {
                            device const bfloat4* wp = (device const bfloat4*)(ST.mat_b + (ulong)c * 128ul);
                            float4 wv = float4(wp[lane]);
                            for (uint b = 0u; b < B; ++b) {
                                float4 lv = ((threadgroup const float4*)(s_low + b * 128u))[lane];
                                float v = simd_sum(dot(wv, lv));
                                if (lane == 0u) LS.delta[(ulong)b * 8192ul + c] = v;
                            }
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);

                    // 4. Per-stream delta_rms_match + gated write into sc.hidden_hc[B, 8192]
                    for (uint work = tgid; work < B * 4u; work += num_tgs) {
                        const uint b = work >> 2;
                        const uint s = work & 3u;
                        const uint ch_off = s * 2048u + tid * 8u;
                        const ulong b8 = (ulong)b * 8192ul + (ulong)ch_off;
                        const ulong b16 = (ulong)b * 16384ul + (ulong)ch_off;
                        device const coherent(device) float4* dp = (device const coherent(device) float4*)(LS.delta + b8);
                        float4 d0v = dp[0], d1v = dp[1];
                        const float rms_ref = LS.rms_buf[b * 4u + s];
                        float d_scale = 1.0f;
                        if (ST.delta_rms != 0u) {
                            float dsq = simd_sum(dot(d0v, d0v) + dot(d1v, d1v));
                            if (lane == 0u) s_aux[sg] = dsq;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) s_aux[0] = rms_ref * rsqrt(t / 2048.0f + 1e-6f);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            d_scale = s_aux[0];
                        }
                        device const float4* g0p = (device const float4*)(ST.gate0 + ch_off);
                        device const float4* g1p = (device const float4*)(ST.gate1 + ch_off);
                        if (is_entry) {
                            device const coherent(device) float4* ap = (device const coherent(device) float4*)(LS.anchor + b8);
                            device const coherent(device) float4* nsp = (device const coherent(device) float4*)(LS.norm_cat + b16);
                            float4 a0 = ap[0], a1 = ap[1];
                            float4 sh0 = nsp[0] * rms_ref, sh1 = nsp[1] * rms_ref;
                            ((device coherent(device) float4*)(sc.hidden_hc + b8))[0] = fma(g0p[0], sh0 - a0, fma(g1p[0], d0v * d_scale, a0));
                            ((device coherent(device) float4*)(sc.hidden_hc + b8))[1] = fma(g0p[1], sh1 - a1, fma(g1p[1], d1v * d_scale, a1));
                        } else {
                            device coherent(device) float4* xp = (device coherent(device) float4*)(sc.hidden_hc + b8);
                            xp[0] = fma(g0p[0], xp[0], g1p[0] * (d0v * d_scale));
                            xp[1] = fma(g0p[1], xp[1], g1p[1] * (d1v * d_scale));
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);
                }
            }
        }

        // --------------------------------------------------------------------
        // OPTIONAL PLE LAYER (layer == 1, before attn_hc) — NON-MUTATING!
        // --------------------------------------------------------------------
        if (!is_final && !is_mlp && L.has_ple != 0u && (args.stage_mask & 1u) != 0u) {
            // PLE-1: Cache-line MMA key_proj(8192) + val_proj(2048) (8 rows/tile = 1280 tiles!)
            for (uint tile = tgid; tile < 1280u; tile += num_tgs) {
                const uint flat_base = tile * 8u;
                const bool is_k = (flat_base < 8192u);
                device const uchar* p_base = is_k ? L.ple_key_p : L.ple_val_p;
                device coherent(device) float* y_ptr = is_k ? sc.ple_key_raw : sc.ple_val;
                const uint n_base = is_k ? flat_base : (flat_base - 8192u);
                const ulong y_stride = is_k ? 8192ul : 2048ul;
                simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
                    {
                        threadgroup half4* dst4 = (threadgroup half4*)(mma_As + sg * 264u + lane * 8u);
                        if (sg < B) {
                            device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.ple_emb + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                            dst4[0] = half4(xp[0]);
                            dst4[1] = half4(xp[1]);
                        } else {
                            dst4[0] = half4(0.0h);
                            dst4[1] = half4(0.0h);
                        }
                    }
                    {
                        device const uchar* p = p_base + (ulong)(n_base + sg) * (32ul * Q4_NE_GB);
                        q4_dequant_row_k256<Q4_NE_BITS>(p, 128u, k0, lane, mma_Bs + sg * 264u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> ma, mb;
                        simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                        simdgroup_load(mb, mma_Bs + mma_ks + kk, 264u, 0, true);
                        simdgroup_multiply_accumulate(acc, ma, mb, acc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                threadgroup float* sg_out = ((threadgroup float*)mma_Bs) + sg * 64u;
                simdgroup_store(acc, sg_out, 8u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 64u) {
                    const uint r = tid >> 3;
                    const uint lc = tid & 7u;
                    if (r < B) {
                        threadgroup const float* bp = (threadgroup const float*)mma_Bs + tid;
                        y_ptr[(ulong)r * y_stride + (n_base + lc)] =
                            (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // PLE-2: 4 TGs (spec) OR B*4 TGs (multi-slot in-place) OR num_groups*4 TGs (multi-slot spec non-mutating)
            if constexpr (MULTI_SLOT) {
                if (args.tree_mode == 3u) {
                    const uint ng = args.num_multi_groups;
                    for (uint work = tgid; work < ng * 4u; work += num_tgs) {
                        const uint g_idx = work >> 2;
                        const uint s = work & 3u;
                        const uint gp = (args.multi_groups_packed >> (g_idx * 8u)) & 0xFFu;
                        const uint g_start = gp >> 4;
                        const uint g_len = gp & 0xFu;
                        const uint off = tid * 8u;
                        const uint wbase = s * 2048u + off;
                        const uint pos0 = slot_metas[layer].slot_pos[g_start];
                        device const coherent(device) float* ple_state = (device const coherent(device) float*)slot_metas[layer].state2[g_start];
                        device const float4* nkp = (device const float4*)(L.ple_norm_key + wbase);
                        device const float4* nqp = (device const float4*)(L.ple_norm_qry + wbase);
                        device const float4* ncp = (device const float4*)(L.ple_norm_conv + wbase);
                        float saved_c0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

                        for (uint k = 0u; k < g_len; ++k) {
                            const uint b = g_start + k;
                            const uint pos = pos0 + k;
                            const ulong base = (ulong)b * 8192ul + (ulong)wbase;
                            device const coherent(device) float4* kp = (device const coherent(device) float4*)(sc.ple_key_raw + base);
                            device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.hidden_hc + base);
                            float4 k0 = kp[0], k1 = kp[1];
                            float4 q0 = qp[0], q1 = qp[1];

                            float ksq = simd_sum(dot(k0, k0) + dot(k1, k1));
                            float qsq = simd_sum(dot(q0, q0) + dot(q1, q1));
                            if (lane == 0u) { s_aux[sg] = ksq; s_aux[8u + sg] = qsq; }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float tk = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                                float tq = simd_sum((lane < 8u) ? s_aux[8u + lane] : 0.0f);
                                if (lane == 0u) {
                                    s_aux[16] = rsqrt(tk / 2048.0f + args.eps);
                                    s_aux[17] = rsqrt(tq / 2048.0f + args.eps);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);

                            float4 kn0 = k0 * s_aux[16] * nkp[0], kn1 = k1 * s_aux[16] * nkp[1];
                            float4 qn0 = q0 * s_aux[17] * nqp[0], qn1 = q1 * s_aux[17] * nqp[1];
                            float dp = simd_sum(dot(kn0, qn0) + dot(kn1, qn1));
                            if (lane == 0u) s_aux[sg] = dp;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float td = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) {
                                    float g_raw = td * rsqrt(2048.0f);
                                    float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
                                    s_aux[18] = sigmoid_f(sqrt(max(fabs(g_raw), 1e-6f)) * sgn);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);

                            float gate_val = s_aux[18];
                            device const coherent(device) float4* vp = (device const coherent(device) float4*)(sc.ple_val + (ulong)b * 2048ul + off);
                            float4 g0 = vp[0] * gate_val, g1 = vp[1] * gate_val;

                            float gsq = simd_sum(dot(g0, g0) + dot(g1, g1));
                            if (lane == 0u) s_aux[sg] = gsq;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float tg = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) s_aux[19] = rsqrt(tg / 2048.0f + args.eps);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);

                            float4 c0 = g0 * s_aux[19] * ncp[0], c1 = g1 * s_aux[19] * ncp[1];
                            const uint r0 = pos % 9u;
                            const uint r1 = (pos + 3u) % 9u;
                            const uint r2 = (pos + 6u) % 9u;
                            float g_arr[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
                            float c_arr[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
                            #pragma unroll
                            for (uint i = 0u; i < 8u; ++i) {
                                const uint ch = wbase + i;
                                device const coherent(device) float* hist = ple_state + (ulong)ch * 9ul;
                                device const float* cw = L.ple_conv_w + (ulong)ch * 4ul;
                                float cin = c_arr[i];
                                sc.ple_conv_in[(ulong)b * 8192ul + (ulong)ch] = cin;
                                float h2_val = (k == 3u) ? saved_c0[i] : hist[r2];
                                float cv = silu_f(fma(hist[r0], cw[0], fma(hist[r1], cw[1], fma(h2_val, cw[2], cin * cw[3]))));
                                if (k == 0u) saved_c0[i] = cin;
                                sc.hidden_hc[base + i] += g_arr[i] + cv;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                } else {
                for (uint work = tgid; work < B * 4u; work += num_tgs) {
                    const uint b = work >> 2;
                    const uint s = work & 3u;
                    const uint off = tid * 8u;
                    const uint wbase = s * 2048u + off;
                    const uint pos = slot_metas[layer].slot_pos[b];
                    device coherent(device) float* ple_state = (device coherent(device) float*)slot_metas[layer].state2[b];
                    device const float4* nkp = (device const float4*)(L.ple_norm_key + wbase);
                    device const float4* nqp = (device const float4*)(L.ple_norm_qry + wbase);
                    device const float4* ncp = (device const float4*)(L.ple_norm_conv + wbase);

                    const ulong base = (ulong)b * 8192ul + (ulong)wbase;
                    device const coherent(device) float4* kp = (device const coherent(device) float4*)(sc.ple_key_raw + base);
                    device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.hidden_hc + base);
                    float4 k0 = kp[0], k1 = kp[1];
                    float4 q0 = qp[0], q1 = qp[1];

                    float ksq = simd_sum(dot(k0, k0) + dot(k1, k1));
                    float qsq = simd_sum(dot(q0, q0) + dot(q1, q1));
                    if (lane == 0u) { s_aux[sg] = ksq; s_aux[8u + sg] = qsq; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tk = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                        float tq = simd_sum((lane < 8u) ? s_aux[8u + lane] : 0.0f);
                        if (lane == 0u) {
                            s_aux[16] = rsqrt(tk / 2048.0f + args.eps);
                            s_aux[17] = rsqrt(tq / 2048.0f + args.eps);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float4 kn0 = k0 * s_aux[16] * nkp[0], kn1 = k1 * s_aux[16] * nkp[1];
                    float4 qn0 = q0 * s_aux[17] * nqp[0], qn1 = q1 * s_aux[17] * nqp[1];
                    float dp = simd_sum(dot(kn0, qn0) + dot(kn1, qn1));
                    if (lane == 0u) s_aux[sg] = dp;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float td = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) {
                            float g_raw = td * rsqrt(2048.0f);
                            float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
                            s_aux[18] = sigmoid_f(sqrt(max(fabs(g_raw), 1e-6f)) * sgn);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float gate_val = s_aux[18];
                    device const coherent(device) float4* vp = (device const coherent(device) float4*)(sc.ple_val + (ulong)b * 2048ul + off);
                    float4 g0 = vp[0] * gate_val, g1 = vp[1] * gate_val;

                    float gsq = simd_sum(dot(g0, g0) + dot(g1, g1));
                    if (lane == 0u) s_aux[sg] = gsq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tg = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_aux[19] = rsqrt(tg / 2048.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float4 c0 = g0 * s_aux[19] * ncp[0], c1 = g1 * s_aux[19] * ncp[1];
                    const uint r0 = pos % 9u;
                    const uint r1 = (pos + 3u) % 9u;
                    const uint r2 = (pos + 6u) % 9u;
                    float g_arr[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
                    float c_arr[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint ch = wbase + i;
                        device coherent(device) float* hist = ple_state + (ulong)ch * 9ul;
                        device const float* cw = L.ple_conv_w + (ulong)ch * 4ul;
                        float cin = c_arr[i];
                        float cv = silu_f(fma(hist[r0], cw[0], fma(hist[r1], cw[1], fma(hist[r2], cw[2], cin * cw[3]))));
                        hist[r0] = cin;
                        sc.hidden_hc[base + i] += g_arr[i] + cv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                }
            } else if (tgid < 4u) {
                const uint s = tgid;
                const uint off = tid * 8u;
                const uint wbase = s * 2048u + off;
                device const float4* nkp = (device const float4*)(L.ple_norm_key + wbase);
                device const float4* nqp = (device const float4*)(L.ple_norm_qry + wbase);
                device const float4* ncp = (device const float4*)(L.ple_norm_conv + wbase);

                // Copy 9-slot conv state into scratch work buffer (294 KB, ~1 us, frees 72 registers/thread!)
                for (uint i = 0u; i < 8u; ++i) {
                    const ulong coff = (ulong)(wbase + i) * 9ul;
                    device const coherent(device) float* src_h = L.ple_conv_state + coff;
                    device coherent(device) float* dst_h = sc.ple_conv_work + coff;
                    #pragma unroll
                    for (uint r = 0u; r < 9u; ++r) dst_h[r] = src_h[r];
                }

                for (uint b = 0u; b < B; ++b) {
                    const uint pos = args.pos0 + q4_tree_pos_off(args.tree_mode, b);
                    const ulong base = (ulong)b * 8192ul + (ulong)wbase;
                    device const coherent(device) float4* kp = (device const coherent(device) float4*)(sc.ple_key_raw + base);
                    device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.hidden_hc + base);
                    float4 k0 = kp[0], k1 = kp[1];
                    float4 q0 = qp[0], q1 = qp[1];

                    float ksq = simd_sum(dot(k0, k0) + dot(k1, k1));
                    float qsq = simd_sum(dot(q0, q0) + dot(q1, q1));
                    if (lane == 0u) { s_aux[sg] = ksq; s_aux[8u + sg] = qsq; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tk = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                        float tq = simd_sum((lane < 8u) ? s_aux[8u + lane] : 0.0f);
                        if (lane == 0u) {
                            s_aux[16] = rsqrt(tk / 2048.0f + args.eps);
                            s_aux[17] = rsqrt(tq / 2048.0f + args.eps);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float4 kn0 = k0 * s_aux[16] * nkp[0], kn1 = k1 * s_aux[16] * nkp[1];
                    float4 qn0 = q0 * s_aux[17] * nqp[0], qn1 = q1 * s_aux[17] * nqp[1];
                    float dp = simd_sum(dot(kn0, qn0) + dot(kn1, qn1));
                    if (lane == 0u) s_aux[sg] = dp;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float td = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) {
                            float g_raw = td * rsqrt(2048.0f);
                            float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
                            s_aux[18] = sigmoid_f(sqrt(max(fabs(g_raw), 1e-6f)) * sgn);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float gate_val = s_aux[18];
                    device const coherent(device) float4* vp = (device const coherent(device) float4*)(sc.ple_val + (ulong)b * 2048ul + off);
                    float4 g0 = vp[0] * gate_val, g1 = vp[1] * gate_val;

                    float gsq = simd_sum(dot(g0, g0) + dot(g1, g1));
                    if (lane == 0u) s_aux[sg] = gsq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tg = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_aux[19] = rsqrt(tg / 2048.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float4 c0 = g0 * s_aux[19] * ncp[0], c1 = g1 * s_aux[19] * ncp[1];
                    const uint r0 = pos % 9u;
                    const uint r1 = (pos + 3u) % 9u;
                    const uint r2 = (pos + 6u) % 9u;
                    float g_arr[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
                    float c_arr[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint ch = wbase + i;
                        device coherent(device) float* hist = sc.ple_conv_work + (ulong)ch * 9ul;
                        device const float* cw = L.ple_conv_w + (ulong)ch * 4ul;
                        float cin = c_arr[i];
                        float cv = silu_f(fma(hist[r0], cw[0], fma(hist[r1], cw[1], fma(hist[r2], cw[2], cin * cw[3]))));
                        if (args.tree_mode == 0u) hist[r0] = cin;
                        sc.ple_conv_in[(ulong)b * 8192ul + (ulong)ch] = cin;
                        sc.hidden_hc[base + i] += g_arr[i] + cv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        // --------------------------------------------------------------------
        // SINGLE INLINE HYPER-CONNECTION (attn_hc / mlp_hc / final_hc) FOR ALL B TOKENS!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 2u) != 0u) {
            device const float* hc_norm   = is_final ? sc.final_hc_norm : (is_mlp ? L.mlp_hc_norm : L.attn_hc_norm);
            device const uchar* hc_down_p = is_final ? sc.final_hc_down : (is_mlp ? L.mlp_hc_down : L.attn_hc_down);
            device const uchar* hc_up_p   = is_final ? sc.final_hc_up   : (is_mlp ? L.mlp_hc_up   : L.attn_hc_up);
            const uint out_rows = is_final ? 256u : 260u;

            // 1. Batched stream-local RMSNorm -> writes sc.hc_normed[0..B, 8192] once (4*B TGs!)
            for (uint work = tgid; work < B * 4u; work += num_tgs) {
                const uint b = work >> 2;
                const uint s = work & 3u;
                const uint wbase = s * 2048u + tid * 8u;
                const ulong base = (ulong)b * 8192ul + (ulong)wbase;
                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden_hc + base);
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
                device const float4* wp = (device const float4*)(hc_norm + wbase);
                ((device coherent(device) float4*)(sc.hc_normed + base))[0] = v0 * inv_rms * wp[0];
                ((device coherent(device) float4*)(sc.hc_normed + base))[1] = v1 * inv_rms * wp[1];
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // 2. Stream-parallel Cache-Line MMA hc_down [out_rows, 8192] (33 tiles x 4 streams = 132 tiles -> fills 112 TGs!)
            {
                const uint n_tiles = (out_rows + 7u) / 8u;
                const uint stream_k_base = my_stream * 2048u;
                for (uint tile = stream_tg; tile < n_tiles; tile += stream_tgs) {
                    const uint n_base = tile * 8u;
                    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint k_loc = 0u; k_loc < 2048u; k_loc += 256u) {
                        const uint k0 = stream_k_base + k_loc;
                        {
                            threadgroup half4* dst4 = (threadgroup half4*)(mma_As + sg * 264u + lane * 8u);
                            if (sg < B) {
                                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hc_normed + (ulong)sg * 8192ul + (ulong)(k0 + lane * 8u));
                                dst4[0] = half4(xp[0]);
                                dst4[1] = half4(xp[1]);
                            } else {
                                dst4[0] = half4(0.0h);
                                dst4[1] = half4(0.0h);
                            }
                        }
                        {
                            const uint gn = n_base + sg;
                            if (gn < out_rows) {
                                device const uchar* p = hc_down_p + (ulong)gn * (128ul * Q4_NE_GB);
                                q4_dequant_row_k256<Q4_NE_BITS>(p, 512u, k0, lane, mma_Bs + sg * 264u);
                            } else {
                                threadgroup half4* dst4 = (threadgroup half4*)(mma_Bs + sg * 264u + lane * 8u);
                                dst4[0] = half4(0.0h);
                                dst4[1] = half4(0.0h);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint kk = 0u; kk < 32u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> ma, mb;
                            simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                            simdgroup_load(mb, mma_Bs + mma_ks + kk, 264u, 0, true);
                            simdgroup_multiply_accumulate(acc, ma, mb, acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup float* sg_out = ((threadgroup float*)mma_Bs) + sg * 64u;
                    simdgroup_store(acc, sg_out, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 64u) {
                        const uint r = tid >> 3;
                        const uint lc = tid & 7u;
                        const uint gn = n_base + lc;
                        if (r < B && gn < out_rows) {
                            threadgroup const float* bp = (threadgroup const float*)mma_Bs + tid;
                            sc.hc_down_out[((ulong)r * 4ul + my_stream) * 260ul + gn] =
                                (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // 3. Batched silu + hc_inject + Cache-Line MMA hc_up [8192, 256] (256 tiles -> fills 112 TGs, As loaded ONCE!)
            {
                // Pre-load silu(hc_down) DIRECTLY into mma_As[0..B, 0..255] ONCE for all 256 tiles & 4 streams!
                for (uint b = 0u; b < 8u; ++b) {
                    if (b < B) {
                        const ulong db = (ulong)b * 1040ul;
                        float d_tot = sc.hc_down_out[db + tid]
                                    + sc.hc_down_out[db + 260u + tid]
                                    + sc.hc_down_out[db + 520u + tid]
                                    + sc.hc_down_out[db + 780u + tid];
                        mma_As[b * 264u + tid] = half(silu_f(d_tot * 0.25f));
                        if (out_rows == 260u && tgid == 0u && tid < 4u) {
                            float inj_raw = sc.hc_down_out[db + 256u + tid]
                                          + sc.hc_down_out[db + 260u + 256u + tid]
                                          + sc.hc_down_out[db + 520u + 256u + tid]
                                          + sc.hc_down_out[db + 780u + 256u + tid];
                            sc.hc_inject[b * 4u + tid] = 2.0f * sigmoid_f(inj_raw * 0.25f);
                        }
                    } else {
                        mma_As[b * 264u + tid] = half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int tap_slot = -1;
                if (!is_final && !is_mlp) {
                    #pragma unroll
                    for (uint ti = 0u; ti < 5u; ++ti) {
                        if (args.df_tap_layers[ti] == layer) tap_slot = int(ti);
                    }
                }

                for (uint tile = tgid; tile < 256u; tile += num_tgs) {
                    const uint j_base = tile * 8u;
                    float mix = 0.0f; // owned by tid < 64u: r = tid >> 3, lc = tid & 7u
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        {
                            const uint row = s * 2048u + j_base + sg;
                            device const uchar* p = hc_up_p + (ulong)row * (4ul * Q4_NE_GB);
                            q4_dequant_row_k256<Q4_NE_BITS>(p, 16u, 0u, lane, mma_Bs + sg * 264u);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        #pragma unroll
                        for (uint kk = 0u; kk < 32u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> ma, mb;
                            simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                            simdgroup_load(mb, mma_Bs + mma_ks + kk, 264u, 0, true);
                            simdgroup_multiply_accumulate(acc, ma, mb, acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        threadgroup float* sg_out = ((threadgroup float*)mma_Bs) + sg * 64u;
                        simdgroup_store(acc, sg_out, 8u);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid < 64u) {
                            const uint r = tid >> 3;
                            const uint lc = tid & 7u;
                            if (r < B) {
                                threadgroup const float* bp = (threadgroup const float*)mma_Bs + tid;
                                float val = (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                                uint row = s * 2048u + j_base + lc;
                                mix += sigmoid_f(val) * sc.hc_normed[(ulong)r * 8192ul + row];
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (tid < 64u) {
                        const uint r = tid >> 3;
                        const uint lc = tid & 7u;
                        if (r < B) {
                            const uint j = j_base + lc;
                            const float xv = mix * 0.25f;
                            sc.x_in[(ulong)r * 2048ul + j] = xv;
                            if (tap_slot >= 0) sc.df_taps[((ulong)r * 5ul + (ulong)tap_slot) * 2048ul + j] = xv;
                        }
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        if (is_final) break;

        if (!is_mlp) {
            device coherent(device) float* dn_qkv_base = sc.replay_qkv + (ulong)L.linear_idx * (8ul * 8192ul);
            device coherent(device) float* dn_ab_base  = sc.replay_ab  + (ulong)L.linear_idx * (8ul * 64ul);

            // ----------------------------------------------------------------
            // STAGE A: Cache-Line-Coalesced Hardware MMA Fused Input Projections (8 rows/tile, K=256!)
            // ----------------------------------------------------------------
            if ((args.stage_mask & 4u) != 0u) {
            {
                const uint total_tiles = L.is_linear ? 1536u : 1232u; // 12288/8 = 1536, 9856/8 = 1232
                for (uint tile = tgid; tile < total_tiles; tile += num_tgs) {
                    const uint flat = tile * 8u;
                    device const uchar* p_base;
                    device coherent(device) float* y_ptr;
                    uint n_base;
                    ulong y_stride;

                    if (L.is_linear) {
                        if (flat < 8192u) { p_base = L.in0_p; y_ptr = dn_qkv_base; n_base = flat;         y_stride = 8192ul; }
                        else              { p_base = L.in1_p; y_ptr = sc.z;        n_base = flat - 8192u; y_stride = 4096ul; }
                    } else {
                        if (flat < 8192u)      { p_base = L.in0_p; y_ptr = sc.qkv;    n_base = flat;         y_stride = 8192ul; }
                        else if (flat < 8704u) { p_base = L.in1_p; y_ptr = sc.k_tmp;  n_base = flat - 8192u; y_stride = 512ul;  }
                        else if (flat < 9216u) { p_base = L.in2_p; y_ptr = sc.v_tmp;  n_base = flat - 8704u; y_stride = 512ul;  }
                        else                   { p_base = L.in3_p; y_ptr = sc.idx_qk; n_base = flat - 9216u; y_stride = 640ul;  }
                    }

                    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
                        {
                            threadgroup half4* dst4 = (threadgroup half4*)(mma_As + sg * 264u + lane * 8u);
                            if (sg < B) {
                                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                                dst4[0] = half4(xp[0]);
                                dst4[1] = half4(xp[1]);
                            } else {
                                dst4[0] = half4(0.0h);
                                dst4[1] = half4(0.0h);
                            }
                        }
                        {
                            device const uchar* p = p_base + (ulong)(n_base + sg) * (32ul * Q4_NE_GB);
                            q4_dequant_row_k256<Q4_NE_BITS>(p, 128u, k0, lane, mma_Bs + sg * 264u);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint kk = 0u; kk < 32u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> ma, mb;
                            simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                            simdgroup_load(mb, mma_Bs + mma_ks + kk, 264u, 0, true);
                            simdgroup_multiply_accumulate(acc, ma, mb, acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup float* sg_out = ((threadgroup float*)mma_Bs) + sg * 64u;
                    simdgroup_store(acc, sg_out, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 64u) {
                        const uint r = tid >> 3;
                        const uint lc = tid & 7u;
                        if (r < B) {
                            threadgroup const float* bp = (threadgroup const float*)mma_Bs + tid;
                            y_ptr[(ulong)r * y_stride + (n_base + lc)] =
                                (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // FP16 in_proj_a (32 rows) + in_proj_b (32 rows) -> 8 cache-line MMA tiles!
                if (L.is_linear && tgid < 8u) {
                    const bool is_b = (tgid >= 4u);
                    const uint r_base = (tgid & 3u) * 8u;
                    device const half* w_fp16 = (device const half*)(is_b ? L.in3_p : L.in2_p);
                    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
                        {
                            threadgroup half4* dst4 = (threadgroup half4*)(mma_As + sg * 264u + lane * 8u);
                            if (sg < B) {
                                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                                dst4[0] = half4(xp[0]);
                                dst4[1] = half4(xp[1]);
                            } else {
                                dst4[0] = half4(0.0h);
                                dst4[1] = half4(0.0h);
                            }
                        }
                        {
                            device const half4* wp = (device const half4*)(w_fp16 + (ulong)(r_base + sg) * 2048ul + (ulong)(k0 + lane * 8u));
                            threadgroup half4* dst4 = (threadgroup half4*)(mma_Bs + sg * 264u + lane * 8u);
                            dst4[0] = wp[0];
                            dst4[1] = wp[1];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint kk = 0u; kk < 32u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> ma, mb;
                            simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                            simdgroup_load(mb, mma_Bs + mma_ks + kk, 264u, 0, true);
                            simdgroup_multiply_accumulate(acc, ma, mb, acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup float* sg_out = ((threadgroup float*)mma_Bs) + sg * 64u;
                    simdgroup_store(acc, sg_out, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 64u) {
                        const uint r = tid >> 3;
                        const uint lc = tid & 7u;
                        const uint r_off = (is_b ? 32u : 0u) + r_base;
                        if (r < B) {
                            threadgroup const float* bp = (threadgroup const float*)mma_Bs + tid;
                            dn_ab_base[(ulong)r * 64ul + r_off + lc] =
                                (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                        }
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
            }

            // ----------------------------------------------------------------
            // STAGE B: NON-MUTATING Register-Resident DeltaNet OR Multi-Token Causal QSA FullAttn!
            // ----------------------------------------------------------------
            if ((args.stage_mask & 8u) != 0u) {
            if (L.is_linear) {
                if constexpr (MULTI_SLOT) {
                    const Qwen4MultiSlotMeta M = slot_metas[layer];
                    threadgroup float* q_s   = (threadgroup float*)s_xh;
                    threadgroup float* k_s   = q_s + 128;
                    threadgroup float* v_s   = q_s + 256;
                    threadgroup float* out_s = q_s + 320;

                    if (args.tree_mode == 3u) {
                        const uint ng = args.num_multi_groups;
                        for (uint work = tgid; work < ng * 64u; work += num_tgs) {
                            const uint g_idx = work >> 6;
                            const uint slot = work & 63u;
                            const uint hv = slot >> 1;
                            const uint dv_half = slot & 1u;
                            const uint dv_base = dv_half * 64u;
                            const uint hk = hv >> 1;
                            const uint gp = (args.multi_groups_packed >> (g_idx * 8u)) & 0xFFu;
                            const uint g_start = gp >> 4;
                            const uint g_len = gp & 0xFu;
                            const uint pos0 = M.slot_pos[g_start];
                            const uint s0 = pos0 & 3u, s1 = (pos0 + 1u) & 3u, s2 = (pos0 + 2u) & 3u;

                            device const coherent(device) float* conv_state = (device const coherent(device) float*)M.state0[g_start];
                            device const coherent(device) float* s_state    = (device const coherent(device) float*)M.state1[g_start];

                            const uint q_idx = hk * 128u + tid;
                            const uint k_idx = 2048u + hk * 128u + tid;
                            const uint v_idx = 4096u + hv * 128u + dv_base + tid;

                            float qh0 = 0.0f, qh1 = 0.0f, qh2 = 0.0f, qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f, qw3 = 0.0f;
                            float kh0 = 0.0f, kh1 = 0.0f, kh2 = 0.0f, kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
                            float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f, vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
                            if (tid < 128u) {
                                device const coherent(device) float* q_hist = conv_state + q_idx * 4u;
                                device const float* qw = L.aux0 + q_idx * 4u;
                                qh0 = q_hist[s0]; qh1 = q_hist[s1]; qh2 = q_hist[s2];
                                qw0 = qw[0]; qw1 = qw[1]; qw2 = qw[2]; qw3 = qw[3];

                                device const coherent(device) float* k_hist = conv_state + k_idx * 4u;
                                device const float* kw = L.aux0 + k_idx * 4u;
                                kh0 = k_hist[s0]; kh1 = k_hist[s1]; kh2 = k_hist[s2];
                                kw0 = kw[0]; kw1 = kw[1]; kw2 = kw[2]; kw3 = kw[3];
                            }
                            if (tid < 64u) {
                                device const coherent(device) float* v_hist = conv_state + v_idx * 4u;
                                device const float* vw = L.aux0 + v_idx * 4u;
                                vh0 = v_hist[s0]; vh1 = v_hist[s1]; vh2 = v_hist[s2];
                                vw0 = vw[0]; vw1 = vw[1]; vw2 = vw[2]; vw3 = vw[3];
                            }

                            device const coherent(device) float4* S_head = (device const coherent(device) float4*)(s_state + (ulong)hv * (128ul * 128ul));
                            float4 sv[8];
                            #pragma unroll
                            for (uint r = 0u; r < 8u; ++r) {
                                uint dv = dv_base + sg + r * 8u;
                                sv[r] = S_head[dv * 32u + lane];
                            }

                            const float neg_exp_a = -exp(L.aux1[hv]);
                            const float dtb = L.aux2[hv];

                            for (uint k = 0u; k < g_len; ++k) {
                                const uint b = g_start + k;
                                const ulong qoff = (ulong)b * 8192ul;
                                if (tid < 128u) {
                                    float q_new = dn_qkv_base[qoff + q_idx];
                                    q_s[tid] = silu_f(fma(qh0, qw0, fma(qh1, qw1, fma(qh2, qw2, q_new * qw3))));
                                    qh0 = qh1; qh1 = qh2; qh2 = q_new;

                                    float k_new = dn_qkv_base[qoff + k_idx];
                                    k_s[tid] = silu_f(fma(kh0, kw0, fma(kh1, kw1, fma(kh2, kw2, k_new * kw3))));
                                    kh0 = kh1; kh1 = kh2; kh2 = k_new;
                                }
                                if (tid < 64u) {
                                    float v_new = dn_qkv_base[qoff + v_idx];
                                    v_s[tid] = silu_f(fma(vh0, vw0, fma(vh1, vw1, fma(vh2, vw2, v_new * vw3))));
                                    vh0 = vh1; vh1 = vh2; vh2 = v_new;
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);

                                if (sg < 4u) {
                                    float qsq = simd_sum(q_s[tid] * q_s[tid]);
                                    float ksq = simd_sum(k_s[tid] * k_s[tid]);
                                    if (lane == 0u) { s_aux[sg] = qsq; s_aux[4u + sg] = ksq; }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                if (tid == 0u) {
                                    float tq = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                                    float tk = (s_aux[4] + s_aux[5]) + (s_aux[6] + s_aux[7]);
                                    s_aux[0] = rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
                                    s_aux[1] = rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f);
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                if (tid < 128u) { q_s[tid] *= s_aux[0]; k_s[tid] *= s_aux[1]; }
                                threadgroup_barrier(mem_flags::mem_threadgroup);

                                const float g = exp(neg_exp_a * softplus_f(dn_ab_base[(ulong)b * 64ul + hv] + dtb));
                                const float beta = sigmoid_f(dn_ab_base[(ulong)b * 64ul + 32u + hv]);
                                const float4 q4 = ((threadgroup const float4*)q_s)[lane];
                                const float4 k4 = ((threadgroup const float4*)k_s)[lane];

                                #pragma unroll
                                for (uint r = 0u; r < 8u; ++r) {
                                    uint dl = sg + r * 8u;
                                    sv[r] *= g;
                                    float kv_mem = simd_sum(dot(sv[r], k4));
                                    float delta = (v_s[dl] - kv_mem) * beta;
                                    sv[r] = fma(k4, float4(delta), sv[r]);
                                    float o_val = simd_sum(dot(sv[r], q4));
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
                                    float gate_act = sigmoid_f(sc.z[(ulong)b * 4096ul + idx]);
#else
                                    float gate_act = silu_f(sc.z[(ulong)b * 4096ul + idx]);
#endif
                                    sc.head_out[(ulong)b * 4096ul + idx] = ov * L.aux3[d] * gate_act;
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                if (tid == 0u) sc.head_sq4[b * 64u + hv * 2u + dv_half] = s_aux[0] + s_aux[1];
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                    } else {
                    for (uint work = tgid; work < B * 64u; work += num_tgs) {
                        const uint b = work >> 6;
                        const uint slot = work & 63u;
                        const uint hv = slot >> 1;
                        const uint dv_half = slot & 1u;
                        const uint dv_base = dv_half * 64u;
                        const uint hk = hv >> 1;
                        const uint pos = M.slot_pos[b];
                        const uint s0 = pos & 3u, s1 = (pos + 1u) & 3u, s2 = (pos + 2u) & 3u, sw = (pos + 3u) & 3u;

                        device coherent(device) float* conv_state = (device coherent(device) float*)M.state0[b];
                        device coherent(device) float* s_state    = (device coherent(device) float*)M.state1[b];

                        const uint q_idx = hk * 128u + tid;
                        const uint k_idx = 2048u + hk * 128u + tid;
                        const uint v_idx = 4096u + hv * 128u + dv_base + tid;
                        const ulong qoff = (ulong)b * 8192ul;

                        if (tid < 128u) {
                            device coherent(device) float* q_hist = conv_state + q_idx * 4u;
                            device const float* qw = L.aux0 + q_idx * 4u;
                            float q_new = dn_qkv_base[qoff + q_idx];
                            q_s[tid] = silu_f(fma(q_hist[s0], qw[0], fma(q_hist[s1], qw[1], fma(q_hist[s2], qw[2], q_new * qw[3]))));
                            if ((hv & 1u) == 0u && dv_half == 0u) q_hist[sw] = q_new;

                            device coherent(device) float* k_hist = conv_state + k_idx * 4u;
                            device const float* kw = L.aux0 + k_idx * 4u;
                            float k_new = dn_qkv_base[qoff + k_idx];
                            k_s[tid] = silu_f(fma(k_hist[s0], kw[0], fma(k_hist[s1], kw[1], fma(k_hist[s2], kw[2], k_new * kw[3]))));
                            if ((hv & 1u) == 0u && dv_half == 0u) k_hist[sw] = k_new;
                        }
                        if (tid < 64u) {
                            device coherent(device) float* v_hist = conv_state + v_idx * 4u;
                            device const float* vw = L.aux0 + v_idx * 4u;
                            float v_new = dn_qkv_base[qoff + v_idx];
                            v_s[tid] = silu_f(fma(v_hist[s0], vw[0], fma(v_hist[s1], vw[1], fma(v_hist[s2], vw[2], v_new * vw[3]))));
                            v_hist[sw] = v_new;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (sg < 4u) {
                            float qsq = simd_sum(q_s[tid] * q_s[tid]);
                            float ksq = simd_sum(k_s[tid] * k_s[tid]);
                            if (lane == 0u) { s_aux[sg] = qsq; s_aux[4u + sg] = ksq; }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid == 0u) {
                            float tq = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                            float tk = (s_aux[4] + s_aux[5]) + (s_aux[6] + s_aux[7]);
                            s_aux[0] = rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
                            s_aux[1] = rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid < 128u) { q_s[tid] *= s_aux[0]; k_s[tid] *= s_aux[1]; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const float g = exp(-exp(L.aux1[hv]) * softplus_f(dn_ab_base[(ulong)b * 64ul + hv] + L.aux2[hv]));
                        const float beta = sigmoid_f(dn_ab_base[(ulong)b * 64ul + 32u + hv]);
                        const float4 q4 = ((threadgroup const float4*)q_s)[lane];
                        const float4 k4 = ((threadgroup const float4*)k_s)[lane];

                        device coherent(device) float4* S_head = (device coherent(device) float4*)(s_state + (ulong)hv * (128ul * 128ul));
                        #pragma unroll
                        for (uint r = 0u; r < 8u; ++r) {
                            uint dl = sg + r * 8u;
                            uint dv = dv_base + dl;
                            float4 sv = S_head[dv * 32u + lane] * g;
                            float kv_mem = simd_sum(dot(sv, k4));
                            float delta = (v_s[dl] - kv_mem) * beta;
                            sv = fma(k4, float4(delta), sv);
                            S_head[dv * 32u + lane] = sv;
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
                            float gate_act = sigmoid_f(sc.z[(ulong)b * 4096ul + idx]);
#else
                            float gate_act = silu_f(sc.z[(ulong)b * 4096ul + idx]);
#endif
                            sc.head_out[(ulong)b * 4096ul + idx] = ov * L.aux3[d] * gate_act;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid == 0u) sc.head_sq4[b * 64u + hv * 2u + dv_half] = s_aux[0] + s_aux[1];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    }
                } else {
                const uint slot_start = (num_tgs >= 64u)
                    ? ((tgid < 32u) ? tgid : ((tgid >= half_grid && tgid < half_grid + 32u) ? (32u + (tgid - half_grid)) : 64u))
                    : tgid;
                const uint slot_step = (num_tgs >= 64u) ? 64u : num_tgs;
                for (uint slot = slot_start; slot < 64u; slot += slot_step) {
                    const uint hv = slot >> 1;
                    const uint dv_half = slot & 1u;
                    const uint dv_base = dv_half * 64u;
                    const uint hk = hv >> 1;

                    threadgroup float* q_s   = (threadgroup float*)s_xh;
                    threadgroup float* k_s   = q_s + 128;
                    threadgroup float* v_s   = q_s + 256;
                    threadgroup float* out_s = q_s + 320;

                    device coherent(device) float* conv_state = (device coherent(device) float*)L.state0;
                    device coherent(device) float* s_state    = (device coherent(device) float*)L.state1;

                    // Load conv_state ring into registers (NON-MUTATING!)
                    const uint q_idx = hk * 128u + tid;
                    const uint k_idx = 2048u + hk * 128u + tid;
                    const uint v_idx = 4096u + hv * 128u + dv_base + tid;

                    float qh0 = 0.0f, qh1 = 0.0f, qh2 = 0.0f;
                    float kh0 = 0.0f, kh1 = 0.0f, kh2 = 0.0f;
                    float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f;
                    float qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f, qw3 = 0.0f;
                    float kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
                    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;

                    const uint s0 = args.pos0 & 3u;
                    const uint s1 = (args.pos0 + 1u) & 3u;
                    const uint s2 = (args.pos0 + 2u) & 3u;
                    if (tid < 128u) {
                        device coherent(device) float* q_hist = conv_state + q_idx * 4u;
                        qh0 = q_hist[s0]; qh1 = q_hist[s1]; qh2 = q_hist[s2];
                        device const float* qw = L.aux0 + q_idx * 4u;
                        qw0 = qw[0]; qw1 = qw[1]; qw2 = qw[2]; qw3 = qw[3];

                        device coherent(device) float* k_hist = conv_state + k_idx * 4u;
                        kh0 = k_hist[s0]; kh1 = k_hist[s1]; kh2 = k_hist[s2];
                        device const float* kw = L.aux0 + k_idx * 4u;
                        kw0 = kw[0]; kw1 = kw[1]; kw2 = kw[2]; kw3 = kw[3];
                    }
                    if (tid < 64u) {
                        device coherent(device) float* v_hist = conv_state + v_idx * 4u;
                        vh0 = v_hist[s0]; vh1 = v_hist[s1]; vh2 = v_hist[s2];
                        device const float* vw = L.aux0 + v_idx * 4u;
                        vw0 = vw[0]; vw1 = vw[1]; vw2 = vw[2]; vw3 = vw[3];
                    }

                    // Load S_head rows into registers ONCE (NON-MUTATING!)
                    device coherent(device) float4* S_head = (device coherent(device) float4*)(s_state + (ulong)hv * (128ul * 128ul));
                    float4 S_reg[8];
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) {
                        uint dv = dv_base + sg + r * 8u;
                        S_reg[r] = S_head[dv * 32u + lane];
                    }

                    for (uint step_i = 0u; step_i < B; ++step_i) {
                        uint b = step_i;
                        bool mutate = true;
                        if (args.tree_mode == 1u) {
                            // RootSplit [0 -> 1 -> 2, 0 -> 3]: visit 0(mut), 3(ro leaf), 1(mut), 2(ro leaf)
                            b = (step_i == 0u) ? 0u : ((step_i == 1u) ? 3u : ((step_i == 2u) ? 1u : 2u));
                            mutate = (step_i == 0u || step_i == 2u);
                        } else if (args.tree_mode == 2u) {
                            // Depth1Split [0 -> 1 -> 2, 0 -> 1 -> 3]: visit 0(mut), 1(mut), 3(ro leaf), 2(ro leaf)
                            b = (step_i == 0u) ? 0u : ((step_i == 1u) ? 1u : ((step_i == 2u) ? 3u : 2u));
                            mutate = (step_i < 2u);
                        }
                        const ulong qoff = (ulong)b * 8192ul;
                        if (tid < 128u) {
                            float q_new = dn_qkv_base[qoff + q_idx];
                            q_s[tid] = silu_f(fma(qh0, qw0, fma(qh1, qw1, fma(qh2, qw2, q_new * qw3))));
                            if (mutate) { qh0 = qh1; qh1 = qh2; qh2 = q_new; }

                            float k_new = dn_qkv_base[qoff + k_idx];
                            k_s[tid] = silu_f(fma(kh0, kw0, fma(kh1, kw1, fma(kh2, kw2, k_new * kw3))));
                            if (mutate) { kh0 = kh1; kh1 = kh2; kh2 = k_new; }
                        }
                        if (tid < 64u) {
                            float v_new = dn_qkv_base[qoff + v_idx];
                            v_s[tid] = silu_f(fma(vh0, vw0, fma(vh1, vw1, fma(vh2, vw2, v_new * vw3))));
                            if (mutate) { vh0 = vh1; vh1 = vh2; vh2 = v_new; }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (sg < 4u) {
                            float qsq = simd_sum(q_s[tid] * q_s[tid]);
                            float ksq = simd_sum(k_s[tid] * k_s[tid]);
                            if (lane == 0u) { s_aux[sg] = qsq; s_aux[4u + sg] = ksq; }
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

                        const float g = exp(-exp(L.aux1[hv]) * softplus_f(dn_ab_base[(ulong)b * 64ul + hv] + L.aux2[hv]));
                        const float beta = sigmoid_f(dn_ab_base[(ulong)b * 64ul + 32u + hv]);
                        const float4 q4 = ((threadgroup const float4*)q_s)[lane];
                        const float4 k4 = ((threadgroup const float4*)k_s)[lane];

                        #pragma unroll
                        for (uint r = 0u; r < 8u; ++r) {
                            uint dl = sg + r * 8u;
                            float4 sv = S_reg[r] * g;
                            float kv_mem = simd_sum(dot(sv, k4));
                            float delta = (v_s[dl] - kv_mem) * beta;
                            sv = fma(k4, float4(delta), sv);
                            if (mutate) S_reg[r] = sv;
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
                            float gate_act = sigmoid_f(sc.z[(ulong)b * 4096ul + idx]);
#else
                            float gate_act = silu_f(sc.z[(ulong)b * 4096ul + idx]);
#endif
                            sc.head_out[(ulong)b * 4096ul + idx] = ov * L.aux3[d] * gate_act;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid == 0u) sc.head_sq4[b * 64u + hv * 2u + dv_half] = s_aux[0] + s_aux[1];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);
            } else {
                device coherent(device) half* k_cache_0   = (device coherent(device) half*)L.state0;
                device coherent(device) half* v_cache_0   = (device coherent(device) half*)L.state1;
                device const ulong* idx_raw_pages_0 = (device const ulong*)L.state2;
                device const ulong* idx_blk_pages_0 = (device const ulong*)L.state3;
                uint max_sl_fa = args.pos0 + B;
                if constexpr (MULTI_SLOT) {
                    max_sl_fa = 0u;
                    for (uint bb = 0u; bb < B; ++bb) {
                        max_sl_fa = max(max_sl_fa, slot_metas[layer].slot_pos[bb] + 1u);
                    }
                }
                threadgroup float* sf = (threadgroup float*)s_xh;

                // Stage B1: Q/K norm + RoPE(64) + KV cache write across ALL B tokens + QSA indexer (strided for <92 TGs!)
                for (uint work = tgid; work < 18u * B + 2u; work += num_tgs) {
                if (work < 18u * B) {
                    const uint b = work / 18u;
                    const uint local_id = work % 18u;
                    const uint cache_pos = MULTI_SLOT ? slot_metas[layer].slot_pos[b] : (args.pos0 + b);
                    const uint rope_pos  = MULTI_SLOT
                        ? cache_pos
                        : uint(int(args.pos0 + q4_tree_pos_off(args.tree_mode, b)) + args.rope_delta);
                    device coherent(device) half* k_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state0[b] : k_cache_0;
                    device coherent(device) half* v_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state1[b] : v_cache_0;
                    const bool is_q = (local_id < 16u);
                    const uint h = is_q ? local_id : (local_id - 16u);
                    float v = is_q ? sc.qkv[(ulong)b * 8192ul + h * 512u + tid]
                                   : sc.k_tmp[(ulong)b * 512ul + h * 256u + tid];
                    float s_sq = simd_sum(v * v);
                    if (lane == 0u) s_aux[sg] = s_sq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_aux[0] = rsqrt(tot / 256.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float nw = is_q ? L.aux0[tid] : L.aux1[tid];
                    sf[tid] = v * s_aux[0] * nw;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float out_v = sf[tid];
                    if (tid < Q4_ROPE_HALF) {
                        float ang = float(rope_pos) * Q4_ROPE_INV_FREQ[tid];
                        out_v = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
                    } else if (tid < Q4_ROTARY_DIM) {
                        uint idx = tid - Q4_ROPE_HALF;
                        float ang = float(rope_pos) * Q4_ROPE_INV_FREQ[idx];
                        out_v = sf[tid] * cos(ang) + sf[idx] * sin(ang);
                    }
                    if (is_q) {
                        sc.q_rope[(ulong)b * 4096ul + h * 256u + tid] = out_v;
                    } else {
                        const uint p_idx = cache_pos >> 8;
                        const uint t_in = cache_pos & 255u;
                        device coherent(device) uchar* kp_raw = (device coherent(device) uchar*)(((device const ulong*)k_cache)[p_idx]);
                        device coherent(device) uchar* vp_raw = (device coherent(device) uchar*)(((device const ulong*)v_cache)[p_idx]);
                        const ulong coff = ((ulong)h * 256ul + (ulong)t_in) * 256ul + (ulong)tid;
                        const float kv_v = sc.v_tmp[(ulong)b * 512ul + h * 256u + tid];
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
                        if (lane == 0u) { s_aux[sg] = k_am; sf[sg] = v_am; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const uint grp = tid >> 6;
                        float k_max = max(s_aux[grp * 2u], s_aux[grp * 2u + 1u]);
                        float v_max = max(sf[grp * 2u], sf[grp * 2u + 1u]);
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
                } else if (work == 18u * B) {
                    // Sequential QSA idx_raw_k + idx_blk_k update for b=0..B-1 (256-token paged!)
                    for (uint b = 0u; b < B; ++b) {
                        const uint pos = MULTI_SLOT ? slot_metas[layer].slot_pos[b] : (args.pos0 + b);
                        const bool finalize_blk = (args.tree_mode == 0u) && (((pos + 1u) % Q4_IDX_COMPRESS) == 0u);
                        device const ulong* raw_pages = MULTI_SLOT ? (device const ulong*)slot_metas[layer].state2[b] : idx_raw_pages_0;
                        device const ulong* blk_pages = MULTI_SLOT ? (device const ulong*)slot_metas[layer].state3[b] : idx_blk_pages_0;
                        device coherent(device) half* raw_p = (device coherent(device) half*)raw_pages[pos >> 8];
                        const uint t_in = pos & 255u;
                        if (tid < 128u) {
                            float rk = sc.idx_qk[(ulong)b * 640ul + 512u + tid];
                            raw_p[(ulong)t_in * 128ul + (ulong)tid] = half(rk);
                            if (finalize_blk) {
                                ulong b0 = (ulong)(t_in & ~3u) * 128ul + (ulong)tid;
                                sf[tid] = (float(raw_p[b0])
                                         + float(raw_p[b0 + 128ul])
                                         + float(raw_p[b0 + 256ul])
                                         + rk) * 0.25f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (finalize_blk) {
                            float val = (tid < 128u) ? sf[tid] : 0.0f;
                            float s_sq = simd_sum(val * val);
                            if (lane == 0u) s_aux[sg] = s_sq;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid < 128u) sf[tid] = sf[tid] * s_aux[0] * L.aux3[tid];
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid < 128u) {
                                uint blk = pos / Q4_IDX_COMPRESS;
                                float blk_pos = float(blk * Q4_IDX_COMPRESS);
                                float ov = sf[tid];
                                if (tid < Q4_ROPE_HALF) {
                                    float ang = blk_pos * Q4_ROPE_INV_FREQ[tid];
                                    ov = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
                                } else if (tid < Q4_ROTARY_DIM) {
                                    uint idx = tid - Q4_ROPE_HALF;
                                    float ang = blk_pos * Q4_ROPE_INV_FREQ[idx];
                                    ov = sf[tid] * cos(ang) + sf[idx] * sin(ang);
                                }
                                device coherent(device) half* blk_p = (device coherent(device) half*)blk_pages[blk >> 6];
                                blk_p[(ulong)(blk & 63u) * 128ul + (ulong)tid] = half(ov);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else if (work == 18u * B + 1u && max_sl_fa > Q4_IDX_TOPK * Q4_IDX_COMPRESS) {
                    for (uint b = 0u; b < B; ++b) {
                        const uint pos = MULTI_SLOT ? slot_metas[layer].slot_pos[b] : (args.pos0 + q4_tree_pos_off(args.tree_mode, b));
                        for (uint h = 0u; h < 4u; ++h) {
                            float qv = (tid < 128u) ? sc.idx_qk[(ulong)b * 640ul + h * 128u + tid] : 0.0f;
                            float s_sq = simd_sum(qv * qv);
                            if (lane == 0u) s_aux[sg] = s_sq;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid < 128u) sf[tid] = qv * s_aux[0] * L.aux2[tid];
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid < 128u) {
                                float ov = sf[tid];
                                if (tid < Q4_ROPE_HALF) {
                                    float ang = float(pos) * Q4_ROPE_INV_FREQ[tid];
                                    ov = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
                                } else if (tid < Q4_ROTARY_DIM) {
                                    uint idx = tid - Q4_ROPE_HALF;
                                    float ang = float(pos) * Q4_ROPE_INV_FREQ[idx];
                                    ov = sf[tid] * cos(ang) + sf[idx] * sin(ang);
                                }
                                sc.idx_q_rope[(ulong)b * 512ul + h * 128u + tid] = ov;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);

                // QSA Sparse Selection if any token has seq_len > 2048
                const bool any_qsa = (max_sl_fa > Q4_IDX_TOPK * Q4_IDX_COMPRESS);
                if (any_qsa) {
                    const uint max_nblk = (max_sl_fa + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
                    const float idx_scale = rsqrt(128.0f);
                    for (uint blk = global_sg; blk < max_nblk; blk += total_sgs) {
                        for (uint b = 0u; b < B; ++b) {
                            const uint sl = MULTI_SLOT ? (slot_metas[layer].slot_pos[b] + 1u)
                                : ((args.tree_mode == 0u) ? (args.pos0 + b + 1u) : (args.pos0 + B));
                            const uint nb = (sl + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
                            const uint fb = (MULTI_SLOT || args.tree_mode == 0u) ? (sl / Q4_IDX_COMPRESS) : (args.pos0 / Q4_IDX_COMPRESS);
                            if (blk < nb) {
                                float sc_val = 1e30f;
                                if (blk < fb) {
                                    device const ulong* blk_pages = MULTI_SLOT ? (device const ulong*)slot_metas[layer].state3[b] : idx_blk_pages_0;
                                    device const coherent(device) half* bp = (device const coherent(device) half*)blk_pages[blk >> 6];
                                    float4 kv = float4(((device const coherent(device) half4*)(bp + (ulong)(blk & 63u) * 128ul))[lane]);
                                    float score_sum = 0.0f;
                                    #pragma unroll
                                    for (uint h = 0u; h < 4u; ++h) {
                                        float4 q4 = ((device const coherent(device) float4*)(sc.idx_q_rope + (ulong)b * 512ul + h * 128u))[lane];
                                        score_sum += max(simd_sum(dot(q4, kv)) * idx_scale, 0.0f);
                                    }
                                    sc_val = score_sum;
                                }
                                if (lane == 0u) sc.qsa_scores[(ulong)b * (ulong)args.max_blocks + blk] = sc_val;
                            }
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);
                    if (tgid < B) {
                        const uint b = tgid;
                        const uint sl = MULTI_SLOT ? (slot_metas[layer].slot_pos[b] + 1u)
                            : ((args.tree_mode == 0u) ? (args.pos0 + b + 1u) : (args.pos0 + B));
                        if (sl > Q4_IDX_TOPK * Q4_IDX_COMPRESS) {
                            const uint nb = (sl + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
                            device coherent(device) float* scores = sc.qsa_scores + (ulong)b * (ulong)args.max_blocks;
                            device coherent(device) uint*  blks   = sc.qsa_blocks + (ulong)b * 512ul;
                            q4s_radix_topk512_tg(scores, nb, blks, (threadgroup uint*)mma_As, tid, sg, lane);
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);
                }

                // Stage B2: 16*B GQA heads (1 wave on Ultra, strided loop on Pro/Max/Base Macs!)
                for (uint work = tgid; work < 16u * B; work += num_tgs) {
                    const uint b = work >> 4;
                    const uint hq = work & 15u;
                    const uint hkv = hq >> 3;
                    const float scale = 0.0625f;
                    const uint seq_len = MULTI_SLOT ? (slot_metas[layer].slot_pos[b] + 1u)
                        : ((args.tree_mode == 0u) ? (args.pos0 + b + 1u) : (args.pos0 + B));
                    const uint tmask = (!MULTI_SLOT && args.tree_mode != 0u) ? q4_tree_mask(args.tree_mode, b) : 0xFFu;
                    const bool is_tree = (!MULTI_SLOT && args.tree_mode != 0u);
                    const bool use_qsa = (seq_len > Q4_IDX_TOPK * Q4_IDX_COMPRESS);
                    device coherent(device) half* k_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state0[b] : k_cache_0;
                    device coherent(device) half* v_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state1[b] : v_cache_0;

                    device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.q_rope + (ulong)b * 4096ul + hq * 256u + lane * 8u);
                    const float4 q0 = qp[0], q1 = qp[1];

                    float m_local = -INFINITY, l_local = 0.0f;
                    float4 a0 = float4(0.0f), a1 = float4(0.0f);
                    device const ulong* k_pages = (device const ulong*)k_cache;
                    device const ulong* v_pages = (device const ulong*)v_cache;

                    if (!use_qsa) {
                        for (uint t = sg; t < seq_len; t += 8u) {
                            if (is_tree && t >= args.pos0 && ((tmask >> (t - args.pos0)) & 1u) == 0u) continue;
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
                        device const coherent(device) uint* blks = sc.qsa_blocks + (ulong)b * 512ul;
                        for (uint bi = sg; bi < Q4_IDX_TOPK; bi += 8u) {
                            const uint blk = blks[bi];
                            const uint t0 = blk * Q4_IDX_COMPRESS;
                            const uint t1 = min(t0 + Q4_IDX_COMPRESS, seq_len);
                            for (uint t = t0; t < t1; ++t) {
                                if (is_tree && t >= args.pos0 && ((tmask >> (t - args.pos0)) & 1u) == 0u) continue;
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
                    }

                    if (lane == 0u) { s_gs[sg] = m_local; s_gs[8u + sg] = l_local; }
                    ((threadgroup float4*)(sf + sg * 256u + lane * 8u))[0] = a0;
                    ((threadgroup float4*)(sf + sg * 256u + lane * 8u))[1] = a1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float m_global = -INFINITY;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) { if (s_gs[8u + s] > 0.0f) m_global = max(m_global, s_gs[s]); }
                    float l_global = 0.0f, val_sum = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s_gs[8u + s] > 0.0f) {
                            float w = exp(s_gs[s] - m_global);
                            l_global += s_gs[8u + s] * w;
                            val_sum += sf[s * 256u + tid] * w;
                        }
                    }
                    half hv_out = half((val_sum / l_global) * sigmoid_f(sc.qkv[(ulong)b * 8192ul + hq * 512u + 256u + tid]));
                    sc.attn_half[(ulong)b * 4096ul + hq * 256u + tid] = hv_out;
                    float s32 = simd_sum(float(hv_out));
                    if (lane == 0u) s_aux[sg] = s32;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 4u) sc.attn_gsum[(ulong)b * 64ul + hq * 4u + tid] = s_aux[tid * 2u] + s_aux[tid * 2u + 1u];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                grid_barrier(bar, tid, num_tgs, expected_epoch);
            }
            }

            // ----------------------------------------------------------------
            // STAGE C: Cache-Line-Coalesced Hardware MMA out_proj [2048, 4096] (256 tiles -> fills 112 TGs!)
            // ----------------------------------------------------------------
            if ((args.stage_mask & 16u) != 0u) {
            for (uint tile = tgid; tile < 256u; tile += num_tgs) {
                const uint n_base = tile * 8u;
                simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint k0 = 0u; k0 < 4096u; k0 += 256u) {
                    {
                        threadgroup half4* dst4 = (threadgroup half4*)(mma_As + sg * 264u + lane * 8u);
                        if (sg < B) {
                            const uint col = k0 + lane * 8u;
                            if (L.is_linear) {
                                const uint hv = col >> 7;
                                float sq_tot = sc.head_sq4[sg * 64u + hv * 2u] + sc.head_sq4[sg * 64u + hv * 2u + 1u];
                                float inv_r = rsqrt(sq_tot / 128.0f + args.eps);
                                device const coherent(device) float4* hp = (device const coherent(device) float4*)(sc.head_out + (ulong)sg * 4096ul + (ulong)col);
                                dst4[0] = half4(hp[0] * inv_r);
                                dst4[1] = half4(hp[1] * inv_r);
                            } else {
                                device const coherent(device) half4* ap = (device const coherent(device) half4*)(sc.attn_half + (ulong)sg * 4096ul + (ulong)col);
                                dst4[0] = ap[0];
                                dst4[1] = ap[1];
                            }
                        } else {
                            dst4[0] = half4(0.0h);
                            dst4[1] = half4(0.0h);
                        }
                    }
                    {
                        device const uchar* p = L.out_p + (ulong)(n_base + sg) * (64ul * Q4_NE_GB);
                        q4_dequant_row_k256<Q4_NE_BITS>(p, 256u, k0, lane, mma_Bs + sg * 264u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> ma, mb;
                        simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                        simdgroup_load(mb, mma_Bs + mma_ks + kk, 264u, 0, true);
                        simdgroup_multiply_accumulate(acc, ma, mb, acc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                threadgroup float* sg_out = ((threadgroup float*)mma_Bs) + sg * 64u;
                simdgroup_store(acc, sg_out, 8u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 64u) {
                    const uint r = tid >> 3;
                    const uint lc = tid & 7u;
                    if (r < B) {
                        const uint row = n_base + lc;
                        threadgroup const float* bp = (threadgroup const float*)mma_Bs + tid;
                        const float t0 = (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                        const ulong hb = (ulong)r * 8192ul;
                        sc.hidden_hc[hb + 0u * 2048u + row] += t0 * sc.hc_inject[r * 4u + 0u];
                        sc.hidden_hc[hb + 1u * 2048u + row] += t0 * sc.hc_inject[r * 4u + 1u];
                        sc.hidden_hc[hb + 2u * 2048u + row] += t0 * sc.hc_inject[r * 4u + 2u];
                        sc.hidden_hc[hb + 3u * 2048u + row] += t0 * sc.hc_inject[r * 4u + 3u];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
            }
        } else {
            // ----------------------------------------------------------------
            // STAGE D+E: Cache-Line Hardware MMA FP16 257-Row Router (33 tiles!) + Exact Top-8 + Expert Dedup!
            // ----------------------------------------------------------------
            if ((args.stage_mask & 32u) != 0u) {
            for (uint tile = tgid; tile < 33u; tile += num_tgs) {
                const uint n_base = tile * 8u;
                simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
                    {
                        threadgroup half4* dst4 = (threadgroup half4*)(mma_As + sg * 264u + lane * 8u);
                        if (sg < B) {
                            device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                            dst4[0] = half4(xp[0]);
                            dst4[1] = half4(xp[1]);
                        } else {
                            dst4[0] = half4(0.0h);
                            dst4[1] = half4(0.0h);
                        }
                    }
                    {
                        const uint gn = n_base + sg;
                        threadgroup half4* dst4 = (threadgroup half4*)(mma_Bs + sg * 264u + lane * 8u);
                        if (gn < 257u) {
                            device const half4* rp = (device const half4*)(L.router_fp16 + (ulong)gn * 2048ul + (ulong)(k0 + lane * 8u));
                            dst4[0] = rp[0];
                            dst4[1] = rp[1];
                        } else {
                            dst4[0] = half4(0.0h);
                            dst4[1] = half4(0.0h);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> ma, mb;
                        simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                        simdgroup_load(mb, mma_Bs + mma_ks + kk, 264u, 0, true);
                        simdgroup_multiply_accumulate(acc, ma, mb, acc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                threadgroup float* sg_out = ((threadgroup float*)mma_Bs) + sg * 64u;
                simdgroup_store(acc, sg_out, 8u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 64u) {
                    const uint r = tid >> 3;
                    const uint lc = tid & 7u;
                    const uint gn = n_base + lc;
                    if (r < B && gn < 257u) {
                        threadgroup const float* bp = (threadgroup const float*)mma_Bs + tid;
                        float res = (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                        if (gn == 256u) sc.shared_logit[r] = res;
                        else            sc.router_logits[(ulong)r * 256ul + gn] = res;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // Stage E: Zero-Register-Spill Exact Top-8 Softmax per token + Unique Expert Deduplication!
            {
                threadgroup float cand_v[64];
                threadgroup uint  cand_i[64];
                threadgroup uint* top_ids_local = (threadgroup uint*)s_aux; // 64 uints (fits in s_aux[72]!)

                for (uint b = 0u; b < B; ++b) {
                    float val = sc.router_logits[(ulong)b * 256ul + tid];
                    uint my_id = tid;
                    for (uint k = 0u; k < 8u; ++k) {
                        float v = val;
                        uint idx = my_id;
                        for (uint off = 16u; off > 0u; off >>= 1) {
                            float ov = simd_shuffle_xor(v, off);
                            uint  oi = simd_shuffle_xor(idx, off);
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
                                uint  oi = simd_shuffle_xor(idx, off);
                                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                            }
                            if (lane == 0u) { top_ids_local[b * 8u + k] = idx; s_top_w[b * 9u + k] = v; }
                            if (i0 == idx) v0 = -INFINITY;
                            if (i1 == idx) v1 = -INFINITY;
                        }
                        if (lane == 0u) {
                            float m = s_top_w[b * 9u], wsum = 0.0f;
                            for (uint k = 0u; k < 8u; ++k) {
                                float e = exp(s_top_w[b * 9u + k] - m);
                                s_top_w[b * 9u + k] = e;
                                wsum += e;
                            }
                            float inv_w = 1.0f / wsum;
                            for (uint k = 0u; k < 8u; ++k) s_top_w[b * 9u + k] *= inv_w;
                            s_top_w[b * 9u + 8u] = sigmoid_f(sc.shared_logit[b]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Build deduplicated unique expert table (tid == 0 -> <= 40 items, ~100 ns!)
                if (tid == 0u) {
                    uint nu = 0u;
                    for (uint b = 0u; b < B; ++b) {
                        for (uint k = 0u; k < 8u; ++k) {
                            uint e = top_ids_local[b * 8u + k];
                            uint found = 99u;
                            for (uint u = 0u; u < nu; ++u) {
                                if (s_uexp[u] == e) { found = u; break; }
                            }
                            if (found == 99u) {
                                s_uexp[nu] = e;
                                s_umask[nu] = (1u << b);
                                s_uslots[nu] = (k << (b * 4u));
                                nu += 1u;
                            } else {
                                s_umask[found] |= (1u << b);
                                s_uslots[found] |= (k << (b * 4u));
                            }
                        }
                    }
                    // Append shared expert as entry `nu`
                    s_uexp[nu] = 256u;
                    s_umask[nu] = full_mask;
                    s_uslots[nu] = 0x88888888u;
                    s_num_u = nu;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            }

            // STAGE F: Cache-Line-Coalesced Hardware MMA Fused MoE Gate+Up + SwiGLU (64 tiles/expert, K=256!)
            if ((args.stage_mask & 64u) != 0u) {
            {
                const uint total_u = s_num_u + 1u;
                const uint total_tiles = total_u * 64u; // 512 / 8 = 64 tiles per unique expert!
                for (uint tile = tgid; tile < total_tiles; tile += num_tgs) {
                    const uint u = tile >> 6;
                    const uint n_base = (tile & 63u) * 8u;
                    const uint e = s_uexp[u];
                    const bool is_shared = (e == 256u);
                    const uint mask = s_umask[u];
                    const uint slots_p = s_uslots[u];

                    simdgroup_matrix<float, 8, 8> acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                    for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
                        {
                            threadgroup half4* dst4 = (threadgroup half4*)(mma_As + sg * 264u + lane * 8u);
                            if (sg < B && ((mask >> sg) & 1u) != 0u) {
                                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                                dst4[0] = half4(xp[0]);
                                dst4[1] = half4(xp[1]);
                            } else {
                                dst4[0] = half4(0.0h);
                                dst4[1] = half4(0.0h);
                            }
                        }
                        {
                            const ulong erow = is_shared ? (ulong)(n_base + sg) : ((ulong)e * 512ul + (ulong)(n_base + sg));
                            if (is_shared) {
                                device const uchar* pg = L.sh_gate_up_p + erow * (64ul * Q4_NE_GB);
                                device const uchar* pu = pg + (32ul * Q4_NE_GB);
                                q4_dequant_row_k256<Q4_NE_BITS>(pg, 128u, k0, lane, mma_Bs + sg * 264u);
                                q4_dequant_row_k256<Q4_NE_BITS>(pu, 128u, k0, lane, mma_Bu + sg * 264u);
                            } else {
                                device const uchar* pg = L.sw_gate_up_p + erow * (64ul * Q4_EGU_GB);
                                device const uchar* pu = pg + (32ul * Q4_EGU_GB);
                                q4_dequant_row_k256<Q4_EGU_BITS>(pg, 128u, k0, lane, mma_Bs + sg * 264u);
                                q4_dequant_row_k256<Q4_EGU_BITS>(pu, 128u, k0, lane, mma_Bu + sg * 264u);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint kk = 0u; kk < 32u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> ma, mg, mu;
                            simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                            simdgroup_load(mg, mma_Bs + mma_ks + kk, 264u, 0, true);
                            simdgroup_load(mu, mma_Bu + mma_ks + kk, 264u, 0, true);
                            simdgroup_multiply_accumulate(acc_g, ma, mg, acc_g);
                            simdgroup_multiply_accumulate(acc_u, ma, mu, acc_u);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup float* sg_g = ((threadgroup float*)mma_Bs) + sg * 64u;
                    threadgroup float* sg_u = ((threadgroup float*)mma_Bu) + sg * 64u;
                    simdgroup_store(acc_g, sg_g, 8u);
                    simdgroup_store(acc_u, sg_u, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 64u) {
                        const uint r = tid >> 3;
                        const uint lc = tid & 7u;
                        if (r < B && ((mask >> r) & 1u) != 0u) {
                            const uint ks_slot = (slots_p >> (r * 4u)) & 0xFu;
                            threadgroup const float* bg = (threadgroup const float*)mma_Bs + tid;
                            threadgroup const float* bu = (threadgroup const float*)mma_Bu + tid;
                            float gv = (bg[0] + bg[64]) + (bg[128] + bg[192]) + (bg[256] + bg[320]) + (bg[384] + bg[448]);
                            float uv = (bu[0] + bu[64]) + (bu[128] + bu[192]) + (bu[256] + bu[320]) + (bu[384] + bu[448]);
                            sc.inter[((ulong)r * 9ul + ks_slot) * 512ul + (n_base + lc)] = half(silu_f(gv) * uv);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
            }

            // STAGE G: Cache-Line-Coalesced Hardware MMA Deduplicated MoE Down (256 tiles/expert, K=512 = 2 iters!)
            if ((args.stage_mask & 128u) != 0u) {
            {
                const uint total_u = s_num_u + 1u;
                const uint total_tiles = total_u * 256u; // 2048 / 8 = 256 tiles per unique expert!
                for (uint tile = tgid; tile < total_tiles; tile += num_tgs) {
                    const uint u = tile >> 8;
                    const uint n_base = (tile & 255u) * 8u;
                    const uint eid = s_uexp[u];
                    const uint mask = s_umask[u];
                    const uint slots_p = s_uslots[u];
                    const bool is_sh = (eid == 256u);

                    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint k0 = 0u; k0 < 512u; k0 += 256u) {
                        {
                            threadgroup half4* dst4 = (threadgroup half4*)(mma_As + sg * 264u + lane * 8u);
                            if (sg < B && ((mask >> sg) & 1u) != 0u) {
                                const uint ks_slot = (slots_p >> (sg * 4u)) & 0xFu;
                                device const coherent(device) half4* ip = (device const coherent(device) half4*)(sc.inter + ((ulong)sg * 9ul + ks_slot) * 512ul + (ulong)(k0 + lane * 8u));
                                dst4[0] = ip[0];
                                dst4[1] = ip[1];
                            } else {
                                dst4[0] = half4(0.0h);
                                dst4[1] = half4(0.0h);
                            }
                        }
                        {
                            const ulong erow = is_sh ? (ulong)(n_base + sg) : ((ulong)eid * 2048ul + (ulong)(n_base + sg));
                            if (is_sh) {
                                device const uchar* dp = L.sh_down_p + erow * (8ul * Q4_NE_GB);
                                q4_dequant_row_k256<Q4_NE_BITS>(dp, 32u, k0, lane, mma_Bs + sg * 264u);
                            } else {
                                device const uchar* dp = L.sw_down_p + erow * (8ul * Q4_EDN_GB);
                                q4_dequant_row_k256<Q4_EDN_BITS>(dp, 32u, k0, lane, mma_Bs + sg * 264u);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint kk = 0u; kk < 32u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> ma, mb;
                            simdgroup_load(ma, mma_As + mma_ks + kk, 264u);
                            simdgroup_load(mb, mma_Bs + mma_ks + kk, 264u, 0, true);
                            simdgroup_multiply_accumulate(acc, ma, mb, acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup float* sg_out = ((threadgroup float*)mma_Bs) + sg * 64u;
                    simdgroup_store(acc, sg_out, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 64u) {
                        const uint r = tid >> 3;
                        const uint lc = tid & 7u;
                        if (r < B && ((mask >> r) & 1u) != 0u) {
                            const uint ks_slot = (slots_p >> (r * 4u)) & 0xFu;
                            threadgroup const float* bp = (threadgroup const float*)mma_Bs + tid;
                            sc.down_tmp[((ulong)r * 9ul + ks_slot) * 2048ul + (n_base + lc)] =
                                (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
            }

            // STAGE H: Fast parallel MoE slot reduction + 4-stream hc_inject add into sc.hidden_hc!
            if ((args.stage_mask & 256u) != 0u) {
            {
                const uint total_r = B * 2048u;
                for (uint flat = tgid * 256u + tid; flat < total_r; flat += num_tgs * 256u) {
                    const uint b = flat >> 11;
                    const uint row = flat & 2047u;
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint ks = 0u; ks < 9u; ++ks) {
                        acc += s_top_w[b * 9u + ks] * sc.down_tmp[((ulong)b * 9ul + ks) * 2048ul + row];
                    }
                    const ulong hb = (ulong)b * 8192ul;
                    sc.hidden_hc[hb + 0u * 2048u + row] += acc * sc.hc_inject[b * 4u + 0u];
                    sc.hidden_hc[hb + 1u * 2048u + row] += acc * sc.hc_inject[b * 4u + 1u];
                    sc.hidden_hc[hb + 2u * 2048u + row] += acc * sc.hc_inject[b * 4u + 2u];
                    sc.hidden_hc[hb + 3u * 2048u + row] += acc * sc.hc_inject[b * 4u + 3u];
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
            }
            if constexpr (HAS_LOOP) {
                device const Qwen4SpecLoopState& LS = loop_ptr[0];
                device const Qwen4SpecLoopStep& ST = LS.steps[layer];
                if (ST.post_flags != 0u) {
                    const uint pf = ST.post_flags;
                    if ((pf & 7u) != 0u) {
                        const uint total4 = B * 2048u;
                        device const coherent(device) float4* src = (device const coherent(device) float4*)sc.hidden_hc;
                        for (uint idx = tgid * 256u + tid; idx < total4; idx += num_tgs * 256u) {
                            float4 v = src[idx];
                            if (pf & 1u) ((device coherent(device) float4*)LS.anchor)[idx] = v;
                            if (pf & 2u) ((device coherent(device) float4*)LS.m_prev)[idx] = v;
                            if (pf & 4u) ((device coherent(device) float4*)LS.m0)[idx]     = v;
                        }
                    }
                    if ((pf & 8u) != 0u && ST.cd_omega != 0.0f && args.cd_mask != 0u) {
                        for (uint work = tgid; work < B * 4u; work += num_tgs) {
                            const uint b = work >> 2;
                            if ((args.cd_mask & (1u << b)) == 0u) continue;
                            const uint s = work & 3u;
                            const ulong b8 = (ulong)b * 8192ul + (ulong)(s * 2048u + tid * 8u);
                            device coherent(device) float4* mp = (device coherent(device) float4*)(sc.hidden_hc + b8);
                            device const coherent(device) float4* rp = (device const coherent(device) float4*)(LS.m0 + b8);
                            float4 m0v = mp[0], m1v = mp[1];
                            float4 r0v = rp[0], r1v = rp[1];
                            float msq = simd_sum(dot(m0v, m0v) + dot(m1v, m1v));
                            if (lane == 0u) s_aux[sg] = msq;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) s_aux[0] = 8.0f * sqrt(t / 2048.0f + 1e-6f);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            const float lim = s_aux[0];
                            const float om = ST.cd_omega;
                            float ma[8] = { m0v.x, m0v.y, m0v.z, m0v.w, m1v.x, m1v.y, m1v.z, m1v.w };
                            float ra[8] = { r0v.x, r0v.y, r0v.z, r0v.w, r1v.x, r1v.y, r1v.z, r1v.w };
                            float ca[8];
                            bool  ka[8];
                            float cnt_l = 0.0f, src_sq = 0.0f, ref_sq = 0.0f;
                            #pragma unroll
                            for (uint i = 0u; i < 8u; ++i) {
                                bool k = (fabs(ma[i]) <= lim);
                                ka[i] = k;
                                float c = k ? fma(om, ma[i] - ra[i], ma[i]) : ma[i];
                                ca[i] = c;
                                if (k) { cnt_l += 1.0f; src_sq += c * c; ref_sq += ma[i] * ma[i]; }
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
                                    s_aux[24] = (tc > 0.0f) ? (sqrt(tr / cs + 1e-6f) * rsqrt(ts / cs + 1e-6f)) : 1.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            const float scl = s_aux[24];
                            #pragma unroll
                            for (uint i = 0u; i < 8u; ++i) {
                                if (ka[i]) ca[i] *= scl;
                            }
                            mp[0] = float4(ca[0], ca[1], ca[2], ca[3]);
                            mp[1] = float4(ca[4], ca[5], ca[6], ca[7]);
                        }
                    }
                    grid_barrier(bar, tid, num_tgs, expected_epoch);
                }
            }
        }
    }

    // Final: Convert sc.x_in[0..B, 2048] -> sc.final_half[0..B, 2048] + sc.final_gsum[0..B, 32]
    if (tgid < B) {
        const uint b = tgid;
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + (ulong)b * 2048ul + off);
        half4 h0 = half4(xp[0]), h1 = half4(xp[1]);
        ((device coherent(device) half4*)(sc.final_half + (ulong)b * 2048ul + off))[0] = h0;
        ((device coherent(device) half4*)(sc.final_half + (ulong)b * 2048ul + off))[1] = h1;
        float4 s4 = float4(h0) + float4(h1);
        float gp = (s4.x + s4.y) + (s4.z + s4.w);
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u) sc.final_gsum[b * 32u + g] = gp;
    }
}

// ============================================================================
// 2. Fused TG-SRAM Multi-Token Packed Q4 LM Head + Partial Argmax (256 TGs, Reads 248K ONCE!)
// ============================================================================
template [[host_name("qwen4_persistent_verify_b5")]]
kernel void qwen4_persistent_verify_b5_tpl<false, false>(
    device const Qwen4SpecLayerDesc*     layers     [[buffer(0)]],
    device const Qwen4SpecScratch*       sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant Qwen4SpecRunArgs&           args       [[buffer(3)]],
    device const Qwen4MultiSlotMeta*     slot_metas [[buffer(4)]],
    device const Qwen4SpecLoopState*     loop_ptr   [[buffer(5)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

template [[host_name("qwen4_persistent_multi_slot")]]
kernel void qwen4_persistent_verify_b5_tpl<true, false>(
    device const Qwen4SpecLayerDesc*     layers     [[buffer(0)]],
    device const Qwen4SpecScratch*       sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant Qwen4SpecRunArgs&           args       [[buffer(3)]],
    device const Qwen4MultiSlotMeta*     slot_metas [[buffer(4)]],
    device const Qwen4SpecLoopState*     loop_ptr   [[buffer(5)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

template [[host_name("qwen4_persistent_verify_b5_loop")]]
kernel void qwen4_persistent_verify_b5_tpl<false, true>(
    device const Qwen4SpecLayerDesc*     layers     [[buffer(0)]],
    device const Qwen4SpecScratch*       sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant Qwen4SpecRunArgs&           args       [[buffer(3)]],
    device const Qwen4MultiSlotMeta*     slot_metas [[buffer(4)]],
    device const Qwen4SpecLoopState*     loop_ptr   [[buffer(5)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

template [[host_name("qwen4_persistent_multi_slot_loop")]]
kernel void qwen4_persistent_verify_b5_tpl<true, true>(
    device const Qwen4SpecLayerDesc*     layers     [[buffer(0)]],
    device const Qwen4SpecScratch*       sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant Qwen4SpecRunArgs&           args       [[buffer(3)]],
    device const Qwen4MultiSlotMeta*     slot_metas [[buffer(4)]],
    device const Qwen4SpecLoopState*     loop_ptr   [[buffer(5)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

struct Q4SpecLmArgs {
    uint vocab_size;
    uint B;
};

kernel void q4_spec_lm_head_b5(
    device const uchar*    packed   [[buffer(0)]],
    device const half*     x_half   [[buffer(1)]],
    device const float*    x_gsum   [[buffer(2)]], // unused by MMA
    device float*          logits   [[buffer(3)]],
    device float*          part_val [[buffer(4)]], // [B, 256]
    device uint*           part_idx [[buffer(5)]], // [B, 256]
    constant Q4SpecLmArgs& args     [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    (void)x_gsum;
    // Cache-line-coalesced Hardware MMA LM head (8 vocab rows/step, K=256 = 128B Q4 / 256B Q8 per row!)
    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];

    const uint B = args.B;
    const ulong V = (ulong)args.vocab_size;
    const ulong row_bytes = 32ul * Q4_NE_GB;
    const uint mma_ks = sg * 32u;

    float best_v = -INFINITY;
    uint  best_i = 0u;

    for (uint n_base = tgid * 8u; n_base < args.vocab_size; n_base += num_tgs * 8u) {
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
            {
                threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
                if (sg < B) {
                    device const half4* src4 = (device const half4*)(x_half + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                    dst4[0] = src4[0];
                    dst4[1] = src4[1];
                } else {
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
            }
            {
                const uint gn = n_base + sg;
                if (gn < args.vocab_size) {
                    device const uchar* p = packed + (ulong)gn * row_bytes;
                    q4_dequant_row_k256<Q4_NE_BITS>(p, 128u, k0, lane, Bs + sg * 264u);
                } else {
                    threadgroup half4* dst4 = (threadgroup half4*)(Bs + sg * 264u + lane * 8u);
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma, mb;
                simdgroup_load(ma, As + mma_ks + kk, 264u);
                simdgroup_load(mb, Bs + mma_ks + kk, 264u, 0, true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
        simdgroup_store(acc, sg_out, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint b = tid >> 3;
            const uint lc = tid & 7u;
            const uint gn = n_base + lc;
            if (b < B && gn < args.vocab_size) {
                threadgroup const float* bp = (threadgroup const float*)Bs + tid;
                float o = (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                logits[(ulong)b * V + (ulong)gn] = o;
                if (o > best_v || (o == best_v && gn < best_i)) { best_v = o; best_i = gn; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 64u) {
        const uint b = tid >> 3;
        const uint lc = tid & 7u;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lc == 0u && b < B) {
            part_val[b * 256u + tgid] = best_v;
            part_idx[b * 256u + tgid] = best_i;
        }
    }
}

kernel void q4_spec_argmax_final_b(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device uint*        out_id   [[buffer(2)]],
    device float*       out_val  [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    const uint b = tgid.y;
    float bv = part_val[b * 256u + tid];
    uint  bi = part_idx[b * 256u + tid];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float rv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  ri = (lane < 8u) ? s_i[lane] : 0u;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(rv, off); uint oi = simd_shuffle_xor(ri, off);
            if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0u) { out_id[b] = ri; out_val[b] = rv; }
    }
}

// ============================================================================
// 3. Exact 1-Dispatch DeltaNet + PLE Partial-Accept Commit (~0.25 ms!)
// ============================================================================
struct Q4CommitArgs {
    uint  num_accept;
    uint  start_pos;
    uint  max_seq;
    float eps;
    uint  path_slots[8];
};

struct Q4CommitFullDesc {
    device coherent(device) half* k_cache;
    device coherent(device) half* v_cache;
    device coherent(device) half* idx_raw_k;
    device coherent(device) half* idx_blk_k;
    device const float*           idx_k_norm;
};

struct Q4CommitLinearDesc {
    device const float* conv_w;
    device const float* a_log;
    device const float* dt_bias;
    device coherent(device) float* conv_state;
    device coherent(device) float* rec_state;
    device const float* replay_qkv; // [8, 8192]
    device const float* replay_ab;  // [8, 64]
};

// Grid: (32, 30, 1), TG: (256, 1, 1) -> commits ALL 30 linear layers in 1 dispatch!
kernel void q4_spec_commit_dn_all30(
    device const Q4CommitLinearDesc* descs [[buffer(0)]],
    constant Q4CommitArgs&           args  [[buffer(1)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    threadgroup float k_s[8 * 128];
    threadgroup float v_s[8 * 128];
    threadgroup float g_s[8];
    threadgroup float beta_s[8];
    threadgroup float s_aux[8];

    const uint hv = tgid.x;
    const uint dl = tgid.y;
    const uint hk = hv >> 1;
    const uint N = args.num_accept;
    if (N == 0u) return;

    device const Q4CommitLinearDesc& D = descs[dl];

    if (tid < 128u) {
        const uint k_idx = 2048u + hk * 128u + tid;
        const uint v_idx = 4096u + hv * 128u + tid;

        // Read k_st read-only here! Shared q_st / k_st ring buffers are updated in
        // q4_spec_commit_dn_qk_all30 after a dispatch barrier so even/odd hv TGs never race!
        device const coherent(device) float* k_st = D.conv_state + k_idx * 4u;
        device const float* kw = D.conv_w + k_idx * 4u;
        float kh0 = k_st[args.start_pos & 3u];
        float kh1 = k_st[(args.start_pos + 1u) & 3u];
        float kh2 = k_st[(args.start_pos + 2u) & 3u];

        device coherent(device) float* v_st = D.conv_state + v_idx * 4u;
        device const float* vw = D.conv_w + v_idx * 4u;
        float vh0 = v_st[args.start_pos & 3u];
        float vh1 = v_st[(args.start_pos + 1u) & 3u];
        float vh2 = v_st[(args.start_pos + 2u) & 3u];
        float v_ring[4] = { v_st[0], v_st[1], v_st[2], v_st[3] };

        for (uint b = 0u; b < N; ++b) {
            const uint slot_b = args.path_slots[b];
            const uint sw = (args.start_pos + b + 3u) & 3u;
            float k_new = D.replay_qkv[(ulong)slot_b * 8192ul + k_idx];
            k_s[b * 128u + tid] = silu_f(fma(kh0, kw[0], fma(kh1, kw[1], fma(kh2, kw[2], k_new * kw[3]))));
            kh0 = kh1; kh1 = kh2; kh2 = k_new;

            float v_new = D.replay_qkv[(ulong)slot_b * 8192ul + v_idx];
            v_s[b * 128u + tid] = silu_f(fma(vh0, vw[0], fma(vh1, vw[1], fma(vh2, vw[2], v_new * vw[3]))));
            vh0 = vh1; vh1 = vh2; vh2 = v_new;
            if (sw == 0u) v_ring[0] = v_new; else if (sw == 1u) v_ring[1] = v_new; else if (sw == 2u) v_ring[2] = v_new; else v_ring[3] = v_new;
        }
        v_st[0] = v_ring[0]; v_st[1] = v_ring[1]; v_st[2] = v_ring[2]; v_st[3] = v_ring[3];
    }
    if (tid < N) {
        const uint slot_b = args.path_slots[tid];
        const float a_val = D.replay_ab[slot_b * 64u + hv];
        const float b_val = D.replay_ab[slot_b * 64u + 32u + hv];
        g_s[tid]    = exp(-exp(D.a_log[hv]) * softplus_f(a_val + D.dt_bias[hv]));
        beta_s[tid] = sigmoid_f(b_val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < N; ++b) {
        if (sg < 4u) {
            float kv = k_s[b * 128u + tid];
            float ksq = simd_sum(kv * kv);
            if (lane == 0u) s_aux[sg] = ksq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tk = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
            s_aux[0] = rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) k_s[b * 128u + tid] *= s_aux[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device coherent(device) float4* S_head = (device coherent(device) float4*)(D.rec_state + (ulong)hv * (128ul * 128ul));
    for (uint blk = 0u; blk < 4u; ++blk) {
        const uint dv0 = blk * 32u + sg;
        const uint dv1 = blk * 32u + 8u + sg;
        const uint dv2 = blk * 32u + 16u + sg;
        const uint dv3 = blk * 32u + 24u + sg;
        float4 sv0 = S_head[dv0 * 32u + lane];
        float4 sv1 = S_head[dv1 * 32u + lane];
        float4 sv2 = S_head[dv2 * 32u + lane];
        float4 sv3 = S_head[dv3 * 32u + lane];

        for (uint b = 0u; b < N; ++b) {
            const float g = g_s[b];
            const float beta = beta_s[b];
            const float4 k4 = ((threadgroup const float4*)(k_s + b * 128u))[lane];
            sv0 *= g; sv0 = fma(k4, float4((v_s[b * 128u + dv0] - simd_sum(dot(sv0, k4))) * beta), sv0);
            sv1 *= g; sv1 = fma(k4, float4((v_s[b * 128u + dv1] - simd_sum(dot(sv1, k4))) * beta), sv1);
            sv2 *= g; sv2 = fma(k4, float4((v_s[b * 128u + dv2] - simd_sum(dot(sv2, k4))) * beta), sv2);
            sv3 *= g; sv3 = fma(k4, float4((v_s[b * 128u + dv3] - simd_sum(dot(sv3, k4))) * beta), sv3);
        }

        S_head[dv0 * 32u + lane] = sv0;
        S_head[dv1 * 32u + lane] = sv1;
        S_head[dv2 * 32u + lane] = sv2;
        S_head[dv3 * 32u + lane] = sv3;
    }
}

// Grid: (16, 30, 1), TG: (128, 1, 1) -> race-free commit of shared q/k conv rings after q4_spec_commit_dn_all30!
kernel void q4_spec_commit_dn_qk_all30(
    device const Q4CommitLinearDesc* descs [[buffer(0)]],
    constant Q4CommitArgs&           args  [[buffer(1)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    const uint N = args.num_accept;
    if (N == 0u || tid >= 128u) return;
    const uint hk = tgid.x;
    const uint dl = tgid.y;
    device const Q4CommitLinearDesc& D = descs[dl];

    const uint q_idx = hk * 128u + tid;
    const uint k_idx = 2048u + hk * 128u + tid;
    device coherent(device) float* q_st = D.conv_state + q_idx * 4u;
    device coherent(device) float* k_st = D.conv_state + k_idx * 4u;

    float q_ring[4] = { q_st[0], q_st[1], q_st[2], q_st[3] };
    float k_ring[4] = { k_st[0], k_st[1], k_st[2], k_st[3] };
    for (uint b = 0u; b < N; ++b) {
        const uint slot_b = args.path_slots[b];
        const uint sw = (args.start_pos + b + 3u) & 3u;
        float q_new = D.replay_qkv[(ulong)slot_b * 8192ul + q_idx];
        float k_new = D.replay_qkv[(ulong)slot_b * 8192ul + k_idx];
        if (sw == 0u) { q_ring[0] = q_new; k_ring[0] = k_new; }
        else if (sw == 1u) { q_ring[1] = q_new; k_ring[1] = k_new; }
        else if (sw == 2u) { q_ring[2] = q_new; k_ring[2] = k_new; }
        else { q_ring[3] = q_new; k_ring[3] = k_new; }
    }
    q_st[0] = q_ring[0]; q_st[1] = q_ring[1]; q_st[2] = q_ring[2]; q_st[3] = q_ring[3];
    k_st[0] = k_ring[0]; k_st[1] = k_ring[1]; k_st[2] = k_ring[2]; k_st[3] = k_ring[3];
}

// Grid: (32, 1, 1), TG: (256, 1, 1) -> 8192 channels, commits PLE dilated conv ring in 5 us!
kernel void q4_spec_commit_ple(
    device const float*    ple_conv_in    [[buffer(0)]], // [5, 8192]
    device float*          ple_conv_state [[buffer(1)]], // [8192, 9]
    constant Q4CommitArgs& args           [[buffer(2)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid * 256u + tid;
    if (ch >= 8192u) return;
    device float* hist = ple_conv_state + (ulong)ch * 9ul;
    for (uint b = 0u; b < args.num_accept; ++b) {
        const uint slot_b = args.path_slots[b];
        const uint r0 = (args.start_pos + b) % 9u;
        hist[r0] = ple_conv_in[(ulong)slot_b * 8192ul + (ulong)ch];
    }
}

// Grid: (1, num_exec_full, 1), TG: (256, 1, 1) -> compacts alt-branch FullAttn KV/QSA & finalizes idx_blk_k!
kernel void q4_spec_commit_fa_tree(
    device const Q4CommitFullDesc* descs [[buffer(0)]],
    constant Q4CommitArgs&         args  [[buffer(1)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float sf[128];
    threadgroup float s_aux[8];
    const uint fl = tgid.y;
    device const Q4CommitFullDesc& D = descs[fl];
    const uint N = args.num_accept;

    // 1. Compact K/V/idx_raw_k when an alt branch won (path_slots[i] != i)
    for (uint i = 0u; i < N; ++i) {
        const uint slot_b = args.path_slots[i];
        if (slot_b != i) {
            const uint src_pos = args.start_pos + slot_b;
            const uint dst_pos = args.start_pos + i;
            device const ulong* k_pages = (device const ulong*)D.k_cache;
            device const ulong* v_pages = (device const ulong*)D.v_cache;
            device const coherent(device) uchar* ks_p = (device const coherent(device) uchar*)k_pages[src_pos >> 8];
            device const coherent(device) uchar* vs_p = (device const coherent(device) uchar*)v_pages[src_pos >> 8];
            device coherent(device) uchar* kd_p = (device coherent(device) uchar*)k_pages[dst_pos >> 8];
            device coherent(device) uchar* vd_p = (device coherent(device) uchar*)v_pages[dst_pos >> 8];
            const uint s_in = src_pos & 255u;
            const uint d_in = dst_pos & 255u;
            for (uint h = 0u; h < 2u; ++h) {
                const ulong s_off = ((ulong)h * 256ul + (ulong)s_in) * 256ul + (ulong)tid;
                const ulong d_off = ((ulong)h * 256ul + (ulong)d_in) * 256ul + (ulong)tid;
#if Q4_KV_Q4
                if (tid < 128u) {
                    const ulong sb = ((ulong)h * 256ul + (ulong)s_in) * 128ul + (ulong)tid;
                    const ulong db = ((ulong)h * 256ul + (ulong)d_in) * 128ul + (ulong)tid;
                    kd_p[db] = ks_p[sb];
                    vd_p[db] = vs_p[sb];
                }
                if (tid < 8u) {
                    const ulong ss = ((ulong)h * 256ul + (ulong)s_in) * 8ul + (ulong)tid;
                    const ulong ds = ((ulong)h * 256ul + (ulong)d_in) * 8ul + (ulong)tid;
                    ((device coherent(device) half2*)(kd_p + 65536ul))[ds] = ((device const coherent(device) half2*)(ks_p + 65536ul))[ss];
                    ((device coherent(device) half2*)(vd_p + 65536ul))[ds] = ((device const coherent(device) half2*)(vs_p + 65536ul))[ss];
                }
#elif Q4_KV_INT8
                ((device coherent(device) char*)kd_p)[d_off] = ((device const coherent(device) char*)ks_p)[s_off];
                ((device coherent(device) char*)vd_p)[d_off] = ((device const coherent(device) char*)vs_p)[s_off];
                if (tid < 4u) {
                    const ulong ss = ((ulong)h * 256ul + (ulong)s_in) * 4ul + (ulong)tid;
                    const ulong ds = ((ulong)h * 256ul + (ulong)d_in) * 4ul + (ulong)tid;
                    ((device coherent(device) float*)(kd_p + 131072ul))[ds] = ((device const coherent(device) float*)(ks_p + 131072ul))[ss];
                    ((device coherent(device) float*)(vd_p + 131072ul))[ds] = ((device const coherent(device) float*)(vs_p + 131072ul))[ss];
                }
#else
                ((device coherent(device) half*)kd_p)[d_off] = ((device const coherent(device) half*)ks_p)[s_off];
                ((device coherent(device) half*)vd_p)[d_off] = ((device const coherent(device) half*)vs_p)[s_off];
#endif
            }
            if (tid < 128u) {
                device const ulong* raw_pages = (device const ulong*)D.idx_raw_k;
                device const coherent(device) half* src_rp = (device const coherent(device) half*)raw_pages[src_pos >> 8];
                device coherent(device) half* dst_rp = (device coherent(device) half*)raw_pages[dst_pos >> 8];
                dst_rp[(ulong)(dst_pos & 255u) * 128ul + (ulong)tid] = src_rp[(ulong)(src_pos & 255u) * 128ul + (ulong)tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // 2. Finalize any QSA compressed key block completed in [start_pos .. start_pos + N)
    device const ulong* raw_pages = (device const ulong*)D.idx_raw_k;
    device const ulong* blk_pages = (device const ulong*)D.idx_blk_k;
    for (uint i = 0u; i < N; ++i) {
        const uint pos = args.start_pos + i;
        if (((pos + 1u) % Q4_IDX_COMPRESS) == 0u) {
            const uint blk = pos / Q4_IDX_COMPRESS;
            if (tid < 128u) {
                device const coherent(device) half* rp = (device const coherent(device) half*)raw_pages[pos >> 8];
                ulong b0 = (ulong)((pos & 255u) & ~3u) * 128ul + (ulong)tid;
                sf[tid] = (float(rp[b0])
                         + float(rp[b0 + 128ul])
                         + float(rp[b0 + 256ul])
                         + float(rp[b0 + 384ul])) * 0.25f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float val = (tid < 128u) ? sf[tid] : 0.0f;
            float s_sq = simd_sum(val * val);
            if (lane == 0u) s_aux[sg] = s_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) sf[tid] = sf[tid] * s_aux[0] * D.idx_k_norm[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                float blk_pos = float(blk * Q4_IDX_COMPRESS);
                float ov = sf[tid];
                if (tid < Q4_ROPE_HALF) {
                    float ang = blk_pos * Q4_ROPE_INV_FREQ[tid];
                    ov = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
                } else if (tid < Q4_ROTARY_DIM) {
                    uint idx = tid - Q4_ROPE_HALF;
                    float ang = blk_pos * Q4_ROPE_INV_FREQ[idx];
                    ov = sf[tid] * cos(ang) + sf[idx] * sin(ang);
                }
                device coherent(device) half* bp = (device coherent(device) half*)blk_pages[blk >> 6];
                bp[(ulong)(blk & 63u) * 128ul + (ulong)tid] = half(ov);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 4. STANDALONE ZERO-SPILL, MAX-OCCUPANCY CACHE-LINE MMA SPEC VERIFIER (B=1..8)
//    Runs ALL 40 layers in 1 single Metal 4 command buffer with ZERO register
//    spilling, ZERO coherent(device) L1 bypass, and 100% 76-core occupancy!
// ============================================================================

kernel void q4s_embed(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    (void)layers;
    if (tgid >= args.B) return;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const ulong tok = (ulong)args.tokens[tgid];
    device const uchar* ep = sc.embed_p + tok * (32ul * Q4_NE_GB);
    const uint g = tid >> 3;
    const bfloat2 sb = ((device const bfloat2*)ep)[g];
    const float sv = float(sb.x), bv = float(sb.y);
    device float* dst = (device float*)sc.hidden_hc + (ulong)tgid * 8192ul;
#if Q4_NE_BITS == 8u
    device const uchar* qptr = ep + 128u + tid * 8u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float val = fma(float(qptr[i]), sv, bv);
        uint col = tid * 8u + i;
        dst[col] = val; dst[2048u + col] = val; dst[4096u + col] = val; dst[6144u + col] = val;
    }
#else
    const uint word = ((device const uint*)(ep + 128u))[tid];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float val = fma(float((word >> (i * 4u)) & 0xFu), sv, bv);
        uint col = tid * 8u + i;
        dst[col] = val; dst[2048u + col] = val; dst[4096u + col] = val; dst[6144u + col] = val;
    }
#endif
}

kernel void q4s_ple_proj(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    if (tgid >= 1280u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint B = args.B;
    const uint flat_base = tgid * 8u;
    const bool is_k = (flat_base < 8192u);
    device const uchar* p_base = is_k ? L.ple_key_p : L.ple_val_p;
    device float* y_ptr = (device float*)(is_k ? sc.ple_key_raw : sc.ple_val);
    const uint n_base = is_k ? flat_base : (flat_base - 8192u);
    const ulong y_stride = is_k ? 8192ul : 2048ul;

    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];
    const uint ks = sg * 32u;
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
        {
            threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
            if (sg < B) {
                device const float4* xp = (device const float4*)((device const float*)sc.ple_emb + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                dst4[0] = half4(xp[0]);
                dst4[1] = half4(xp[1]);
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            }
        }
        {
            device const uchar* p = p_base + (ulong)(n_base + sg) * (32ul * Q4_NE_GB);
            q4_dequant_row_k256<Q4_NE_BITS>(p, 128u, k0, lane, Bs + sg * 264u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks + kk, 264u);
            simdgroup_load(mb, Bs + ks + kk, 264u, 0, true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
    simdgroup_store(acc, sg_out, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint lc = tid & 7u;
        if (r < B) {
            threadgroup const float* bp = (threadgroup const float*)Bs + tid;
            y_ptr[(ulong)r * y_stride + (n_base + lc)] =
                (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
        }
    }
}

kernel void q4s_ple_conv(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    if (tgid >= 4u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    threadgroup float s_aux[24];
    const uint B = args.B;
    const uint s = tgid;
    const uint off = tid * 8u;
    const uint wbase = s * 2048u + off;
    device const float4* nkp = (device const float4*)(L.ple_norm_key + wbase);
    device const float4* nqp = (device const float4*)(L.ple_norm_qry + wbase);
    device const float4* ncp = (device const float4*)(L.ple_norm_conv + wbase);

    for (uint i = 0u; i < 8u; ++i) {
        const ulong coff = (ulong)(wbase + i) * 9ul;
        device const float* src_h = (device const float*)L.ple_conv_state + coff;
        device float* dst_h = (device float*)sc.ple_conv_work + coff;
        #pragma unroll
        for (uint r = 0u; r < 9u; ++r) dst_h[r] = src_h[r];
    }

    for (uint b = 0u; b < B; ++b) {
        const uint pos = args.pos0 + q4_tree_pos_off(args.tree_mode, b);
        const ulong base = (ulong)b * 8192ul + (ulong)wbase;
        device const float4* kp = (device const float4*)((device const float*)sc.ple_key_raw + base);
        device const float4* qp = (device const float4*)((device const float*)sc.hidden_hc + base);
        float4 k0 = kp[0], k1 = kp[1];
        float4 q0 = qp[0], q1 = qp[1];

        float ksq = simd_sum(dot(k0, k0) + dot(k1, k1));
        float qsq = simd_sum(dot(q0, q0) + dot(q1, q1));
        if (lane == 0u) { s_aux[sg] = ksq; s_aux[8u + sg] = qsq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tk = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            float tq = simd_sum((lane < 8u) ? s_aux[8u + lane] : 0.0f);
            if (lane == 0u) {
                s_aux[16] = rsqrt(tk / 2048.0f + args.eps);
                s_aux[17] = rsqrt(tq / 2048.0f + args.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 kn0 = k0 * s_aux[16] * nkp[0], kn1 = k1 * s_aux[16] * nkp[1];
        float4 qn0 = q0 * s_aux[17] * nqp[0], qn1 = q1 * s_aux[17] * nqp[1];
        float dp = simd_sum(dot(kn0, qn0) + dot(kn1, qn1));
        if (lane == 0u) s_aux[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float td = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) {
                float g_raw = td * rsqrt(2048.0f);
                float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
                s_aux[18] = sigmoid_f(sqrt(max(fabs(g_raw), 1e-6f)) * sgn);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gate_val = s_aux[18];
        device const float4* vp = (device const float4*)((device const float*)sc.ple_val + (ulong)b * 2048ul + off);
        float4 g0 = vp[0] * gate_val, g1 = vp[1] * gate_val;

        float gsq = simd_sum(dot(g0, g0) + dot(g1, g1));
        if (lane == 0u) s_aux[sg] = gsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tg = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[19] = rsqrt(tg / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 c0 = g0 * s_aux[19] * ncp[0], c1 = g1 * s_aux[19] * ncp[1];
        const uint r0 = pos % 9u, r1 = (pos + 3u) % 9u, r2 = (pos + 6u) % 9u;
        float g_arr[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
        float c_arr[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
        device float* hc_dst = (device float*)sc.hidden_hc;
        device float* cin_dst = (device float*)sc.ple_conv_in;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint ch = wbase + i;
            device float* hist = (device float*)sc.ple_conv_work + (ulong)ch * 9ul;
            device const float* cw = L.ple_conv_w + (ulong)ch * 4ul;
            float cin = c_arr[i];
            float cv = silu_f(fma(hist[r0], cw[0], fma(hist[r1], cw[1], fma(hist[r2], cw[2], cin * cw[3]))));
            if (args.tree_mode == 0u) hist[r0] = cin;
            cin_dst[(ulong)b * 8192ul + (ulong)ch] = cin;
            hc_dst[base + i] += g_arr[i] + cv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void q4s_hc_norm(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    if (tgid >= args.B * 4u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const float* hc_norm = (st.mode == 2u) ? sc.final_hc_norm : ((st.mode == 1u) ? L.mlp_hc_norm : L.attn_hc_norm);
    threadgroup float s_aux[8];

    const uint b = tgid >> 2;
    const uint s = tgid & 3u;
    const uint wbase = s * 2048u + tid * 8u;
    const ulong base = (ulong)b * 8192ul + (ulong)wbase;
    device const float4* xp = (device const float4*)((device const float*)sc.hidden_hc + base);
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
    device const float4* wp = (device const float4*)(hc_norm + wbase);
    device float4* dst = (device float4*)((device float*)sc.hc_normed + base);
    dst[0] = v0 * inv_rms * wp[0];
    dst[1] = v1 * inv_rms * wp[1];
}

kernel void q4s_hc_down(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint out_rows = (st.mode == 2u) ? 256u : 260u;
    const uint n_base = tgid.x * 8u;
    const uint my_stream = tgid.y;
    if (n_base >= out_rows || my_stream >= 4u) return;

    device const uchar* hc_down_p = (st.mode == 2u) ? sc.final_hc_down : ((st.mode == 1u) ? L.mlp_hc_down : L.attn_hc_down);
    const uint B = args.B;
    const uint stream_k_base = my_stream * 2048u;

    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];
    const uint ks = sg * 32u;
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_loc = 0u; k_loc < 2048u; k_loc += 256u) {
        const uint k0 = stream_k_base + k_loc;
        {
            threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
            if (sg < B) {
                device const float4* xp = (device const float4*)((device const float*)sc.hc_normed + (ulong)sg * 8192ul + (ulong)(k0 + lane * 8u));
                dst4[0] = half4(xp[0]);
                dst4[1] = half4(xp[1]);
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            }
        }
        {
            const uint gn = n_base + sg;
            if (gn < out_rows) {
                device const uchar* p = hc_down_p + (ulong)gn * (128ul * Q4_NE_GB);
                q4_dequant_row_k256<Q4_NE_BITS>(p, 512u, k0, lane, Bs + sg * 264u);
            } else {
                threadgroup half4* dst4 = (threadgroup half4*)(Bs + sg * 264u + lane * 8u);
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks + kk, 264u);
            simdgroup_load(mb, Bs + ks + kk, 264u, 0, true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
    simdgroup_store(acc, sg_out, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint lc = tid & 7u;
        const uint gn = n_base + lc;
        if (r < B && gn < out_rows) {
            threadgroup const float* bp = (threadgroup const float*)Bs + tid;
            ((device float*)sc.hc_down_out)[((ulong)r * 4ul + my_stream) * 260ul + gn] =
                (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
        }
    }
}

kernel void q4s_hc_up(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    if (tgid >= 256u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint out_rows = (st.mode == 2u) ? 256u : 260u;
    device const uchar* hc_up_p = (st.mode == 2u) ? sc.final_hc_up : ((st.mode == 1u) ? L.mlp_hc_up : L.attn_hc_up);
    device const float* hc_down_out = (device const float*)sc.hc_down_out;
    device const float* hc_normed = (device const float*)sc.hc_normed;
    const uint B = args.B;
    const uint j_base = tgid * 8u;

    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];
    const uint ks = sg * 32u;

    for (uint b = 0u; b < 8u; ++b) {
        if (b < B) {
            const ulong db = (ulong)b * 1040ul;
            float d_tot = hc_down_out[db + tid] + hc_down_out[db + 260u + tid]
                        + hc_down_out[db + 520u + tid] + hc_down_out[db + 780u + tid];
            As[b * 264u + tid] = half(silu_f(d_tot * 0.25f));
            if (out_rows == 260u && tgid == 0u && tid < 4u) {
                float inj_raw = hc_down_out[db + 256u + tid] + hc_down_out[db + 260u + 256u + tid]
                              + hc_down_out[db + 520u + 256u + tid] + hc_down_out[db + 780u + 256u + tid];
                ((device float*)sc.hc_inject)[b * 4u + tid] = 2.0f * sigmoid_f(inj_raw * 0.25f);
            }
        } else {
            As[b * 264u + tid] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tap_slot = -1;
    if (st.mode == 0u) {
        #pragma unroll
        for (uint ti = 0u; ti < 5u; ++ti) {
            if (args.df_tap_layers[ti] == st.layer) tap_slot = int(ti);
        }
    }

    float mix = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        {
            const uint row = s * 2048u + j_base + sg;
            device const uchar* p = hc_up_p + (ulong)row * (4ul * Q4_NE_GB);
            q4_dequant_row_k256<Q4_NE_BITS>(p, 16u, 0u, lane, Bs + sg * 264u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks + kk, 264u);
            simdgroup_load(mb, Bs + ks + kk, 264u, 0, true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
        simdgroup_store(acc, sg_out, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint r = tid >> 3;
            const uint lc = tid & 7u;
            if (r < B) {
                threadgroup const float* bp = (threadgroup const float*)Bs + tid;
                float val = (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                mix += sigmoid_f(val) * hc_normed[(ulong)r * 8192ul + (s * 2048u + j_base + lc)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint lc = tid & 7u;
        if (r < B) {
            const uint j = j_base + lc;
            const float xv = mix * 0.25f;
            ((device float*)sc.x_in)[(ulong)r * 2048ul + j] = xv;
            ((device half*)sc.x_half)[(ulong)r * 2048ul + j] = half(xv);
            if (tap_slot >= 0) ((device float*)sc.df_taps)[((ulong)r * 5ul + (ulong)tap_slot) * 2048ul + j] = xv;
        }
    }
}

kernel void q4s_stage_a(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    const uint total_tiles = L.is_linear ? 1536u : 1232u;
    if (tgid >= total_tiles) return;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint B = args.B;
    const uint flat = tgid * 8u;
    device const uchar* p_base;
    device float* y_ptr;
    uint n_base;
    ulong y_stride;

    if (L.is_linear) {
        device float* dn_qkv = (device float*)sc.replay_qkv + (ulong)L.linear_idx * (8ul * 8192ul);
        if (flat < 8192u) { p_base = L.in0_p; y_ptr = dn_qkv;              n_base = flat;         y_stride = 8192ul; }
        else              { p_base = L.in1_p; y_ptr = (device float*)sc.z; n_base = flat - 8192u; y_stride = 4096ul; }
    } else {
        if (flat < 8192u)      { p_base = L.in0_p; y_ptr = (device float*)sc.qkv;    n_base = flat;         y_stride = 8192ul; }
        else if (flat < 8704u) { p_base = L.in1_p; y_ptr = (device float*)sc.k_tmp;  n_base = flat - 8192u; y_stride = 512ul;  }
        else if (flat < 9216u) { p_base = L.in2_p; y_ptr = (device float*)sc.v_tmp;  n_base = flat - 8704u; y_stride = 512ul;  }
        else                   { p_base = L.in3_p; y_ptr = (device float*)sc.idx_qk; n_base = flat - 9216u; y_stride = 640ul;  }
    }

    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];
    const uint ks = sg * 32u;
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
        {
            threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
            if (sg < B) {
                device const half4* xp = (device const half4*)((device const half*)sc.x_half + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                dst4[0] = xp[0];
                dst4[1] = xp[1];
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            }
        }
        {
            device const uchar* p = p_base + (ulong)(n_base + sg) * (32ul * Q4_NE_GB);
            q4_dequant_row_k256<Q4_NE_BITS>(p, 128u, k0, lane, Bs + sg * 264u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks + kk, 264u);
            simdgroup_load(mb, Bs + ks + kk, 264u, 0, true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
    simdgroup_store(acc, sg_out, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint lc = tid & 7u;
        if (r < B) {
            threadgroup const float* bp = (threadgroup const float*)Bs + tid;
            y_ptr[(ulong)r * y_stride + (n_base + lc)] =
                (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
        }
    }
}

kernel void q4s_stage_a_ab(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    if (tgid >= 8u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint B = args.B;
    const bool is_b = (tgid >= 4u);
    const uint r_base = (tgid & 3u) * 8u;
    device const half* w_fp16 = (device const half*)(is_b ? L.in3_p : L.in2_p);
    device float* dn_ab = (device float*)sc.replay_ab + (ulong)L.linear_idx * (8ul * 64ul);

    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];
    const uint ks = sg * 32u;
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
        {
            threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
            if (sg < B) {
                device const float4* xp = (device const float4*)((device const float*)sc.x_in + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                dst4[0] = half4(xp[0]); dst4[1] = half4(xp[1]);
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            }
        }
        {
            device const half4* wp = (device const half4*)(w_fp16 + (ulong)(r_base + sg) * 2048ul + (ulong)(k0 + lane * 8u));
            threadgroup half4* dst4 = (threadgroup half4*)(Bs + sg * 264u + lane * 8u);
            dst4[0] = wp[0]; dst4[1] = wp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks + kk, 264u);
            simdgroup_load(mb, Bs + ks + kk, 264u, 0, true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
    simdgroup_store(acc, sg_out, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint lc = tid & 7u;
        const uint r_off = (is_b ? 32u : 0u) + r_base;
        if (r < B) {
            threadgroup const float* bp = (threadgroup const float*)Bs + tid;
            dn_ab[(ulong)r * 64ul + r_off + lc] =
                (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
        }
    }
}

kernel void q4s_stage_b_dn(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    if (tgid >= 64u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint B = args.B;
    const uint hv = tgid >> 1;
    const uint dv_half = tgid & 1u;
    const uint dv_base = dv_half * 64u;
    const uint hk = hv >> 1;

    threadgroup float q_s[128];
    threadgroup float k_s[128];
    threadgroup float v_s[64];
    threadgroup float out_s[64];
    threadgroup float s_aux[8];

    device const float* conv_state = (device const float*)L.state0;
    device const float* s_state    = (device const float*)L.state1;
    device const float* dn_qkv     = (device const float*)sc.replay_qkv + (ulong)L.linear_idx * (8ul * 8192ul);
    device const float* dn_ab      = (device const float*)sc.replay_ab  + (ulong)L.linear_idx * (8ul * 64ul);

    const uint q_idx = hk * 128u + tid;
    const uint k_idx = 2048u + hk * 128u + tid;
    const uint v_idx = 4096u + hv * 128u + dv_base + tid;

    float qh0 = 0.0f, qh1 = 0.0f, qh2 = 0.0f;
    float kh0 = 0.0f, kh1 = 0.0f, kh2 = 0.0f;
    float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f;
    float qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f, qw3 = 0.0f;
    float kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;

    const uint s0 = args.pos0 & 3u, s1 = (args.pos0 + 1u) & 3u, s2 = (args.pos0 + 2u) & 3u;
    if (tid < 128u) {
        device const float* q_hist = conv_state + q_idx * 4u;
        qh0 = q_hist[s0]; qh1 = q_hist[s1]; qh2 = q_hist[s2];
        device const float* qw = L.aux0 + q_idx * 4u;
        qw0 = qw[0]; qw1 = qw[1]; qw2 = qw[2]; qw3 = qw[3];

        device const float* k_hist = conv_state + k_idx * 4u;
        kh0 = k_hist[s0]; kh1 = k_hist[s1]; kh2 = k_hist[s2];
        device const float* kw = L.aux0 + k_idx * 4u;
        kw0 = kw[0]; kw1 = kw[1]; kw2 = kw[2]; kw3 = kw[3];
    }
    if (tid < 64u) {
        device const float* v_hist = conv_state + v_idx * 4u;
        vh0 = v_hist[s0]; vh1 = v_hist[s1]; vh2 = v_hist[s2];
        device const float* vw = L.aux0 + v_idx * 4u;
        vw0 = vw[0]; vw1 = vw[1]; vw2 = vw[2]; vw3 = vw[3];
    }

    device const float4* S_head = (device const float4*)(s_state + (ulong)hv * (128ul * 128ul));
    float4 S_reg[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint dv = dv_base + sg + r * 8u;
        S_reg[r] = S_head[dv * 32u + lane];
    }

    for (uint step_i = 0u; step_i < B; ++step_i) {
        uint b = step_i;
        bool mutate = true;
        if (args.tree_mode == 1u) {
            b = (step_i == 0u) ? 0u : ((step_i == 1u) ? 3u : ((step_i == 2u) ? 1u : 2u));
            mutate = (step_i == 0u || step_i == 2u);
        } else if (args.tree_mode == 2u) {
            b = (step_i == 0u) ? 0u : ((step_i == 1u) ? 1u : ((step_i == 2u) ? 3u : 2u));
            mutate = (step_i < 2u);
        }
        const ulong qoff = (ulong)b * 8192ul;
        if (tid < 128u) {
            float q_new = dn_qkv[qoff + q_idx];
            q_s[tid] = silu_f(fma(qh0, qw0, fma(qh1, qw1, fma(qh2, qw2, q_new * qw3))));
            if (mutate) { qh0 = qh1; qh1 = qh2; qh2 = q_new; }
            float k_new = dn_qkv[qoff + k_idx];
            k_s[tid] = silu_f(fma(kh0, kw0, fma(kh1, kw1, fma(kh2, kw2, k_new * kw3))));
            if (mutate) { kh0 = kh1; kh1 = kh2; kh2 = k_new; }
        }
        if (tid < 64u) {
            float v_new = dn_qkv[qoff + v_idx];
            v_s[tid] = silu_f(fma(vh0, vw0, fma(vh1, vw1, fma(vh2, vw2, v_new * vw3))));
            if (mutate) { vh0 = vh1; vh1 = vh2; vh2 = v_new; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 4u) {
            float qsq = simd_sum(q_s[tid] * q_s[tid]);
            float ksq = simd_sum(k_s[tid] * k_s[tid]);
            if (lane == 0u) { s_aux[sg] = qsq; s_aux[4u + sg] = ksq; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tq = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
            float tk = (s_aux[4] + s_aux[5]) + (s_aux[6] + s_aux[7]);
            s_aux[0] = rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
            s_aux[1] = rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) { q_s[tid] *= s_aux[0]; k_s[tid] *= s_aux[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g = exp(-exp(L.aux1[hv]) * softplus_f(dn_ab[(ulong)b * 64ul + hv] + L.aux2[hv]));
        const float beta = sigmoid_f(dn_ab[(ulong)b * 64ul + 32u + hv]);
        const float4 q4 = ((threadgroup const float4*)q_s)[lane];
        const float4 k4 = ((threadgroup const float4*)k_s)[lane];

        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint dl = sg + r * 8u;
            float4 sv = S_reg[r] * g;
            float kv_mem = simd_sum(dot(sv, k4));
            float delta = (v_s[dl] - kv_mem) * beta;
            sv = fma(k4, float4(delta), sv);
            if (mutate) S_reg[r] = sv;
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
            float gate_act = sigmoid_f(((device const float*)sc.z)[(ulong)b * 4096ul + idx]);
#else
            float gate_act = silu_f(((device const float*)sc.z)[(ulong)b * 4096ul + idx]);
#endif
            ((device float*)sc.head_out)[(ulong)b * 4096ul + idx] = ov * L.aux3[d] * gate_act;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) ((device float*)sc.head_sq4)[b * 64u + hv * 2u + dv_half] = s_aux[0] + s_aux[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void q4s_stage_b_fa_prep(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint B = args.B;
    if (tgid >= 18u * B + 2u) return;

    threadgroup float sf[256];
    threadgroup float s_aux[8];
    device half* k_cache   = (device half*)L.state0;
    device half* v_cache   = (device half*)L.state1;
    device const ulong* idx_raw_pages = (device const ulong*)L.state2;
    device const ulong* idx_blk_pages = (device const ulong*)L.state3;

    if (tgid < 18u * B) {
        const uint b = tgid / 18u;
        const uint local_id = tgid % 18u;
        const uint cache_pos = args.pos0 + b;
        const uint rope_pos  = uint(int(args.pos0 + q4_tree_pos_off(args.tree_mode, b)) + args.rope_delta);
        const bool is_q = (local_id < 16u);
        const uint h = is_q ? local_id : (local_id - 16u);
        float v = is_q ? ((device const float*)sc.qkv)[(ulong)b * 8192ul + h * 512u + tid]
                       : ((device const float*)sc.k_tmp)[(ulong)b * 512ul + h * 256u + tid];
        float s_sq = simd_sum(v * v);
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[0] = rsqrt(tot / 256.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sf[tid] = v * s_aux[0] * (is_q ? L.aux0[tid] : L.aux1[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = sf[tid];
        if (tid < Q4_ROPE_HALF) {
            float ang = float(rope_pos) * Q4_ROPE_INV_FREQ[tid];
            out_v = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
        } else if (tid < Q4_ROTARY_DIM) {
            uint idx = tid - Q4_ROPE_HALF;
            float ang = float(rope_pos) * Q4_ROPE_INV_FREQ[idx];
            out_v = sf[tid] * cos(ang) + sf[idx] * sin(ang);
        }
        if (is_q) {
            ((device float*)sc.q_rope)[(ulong)b * 4096ul + h * 256u + tid] = out_v;
        } else {
            const uint p_idx = cache_pos >> 8;
            const uint t_in = cache_pos & 255u;
            device uchar* kp_raw = (device uchar*)(((device const ulong*)k_cache)[p_idx]);
            device uchar* vp_raw = (device uchar*)(((device const ulong*)v_cache)[p_idx]);
            const ulong coff = ((ulong)h * 256ul + (ulong)t_in) * 256ul + (ulong)tid;
            const float kv_v = ((device const float*)sc.v_tmp)[(ulong)b * 512ul + h * 256u + tid];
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
            if (lane == 0u) { s_aux[sg] = k_am; sf[sg] = v_am; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint grp = tid >> 6;
            float k_max = max(s_aux[grp * 2u], s_aux[grp * 2u + 1u]);
            float v_max = max(sf[grp * 2u], sf[grp * 2u + 1u]);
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
    } else if (tgid == 18u * B) {
        for (uint b = 0u; b < B; ++b) {
            const uint pos = args.pos0 + b;
            const bool finalize_blk = (args.tree_mode == 0u) && (((pos + 1u) % Q4_IDX_COMPRESS) == 0u);
            device half* raw_p = (device half*)idx_raw_pages[pos >> 8];
            const uint t_in = pos & 255u;
            if (tid < 128u) {
                float rk = ((device const float*)sc.idx_qk)[(ulong)b * 640ul + 512u + tid];
                raw_p[(ulong)t_in * 128ul + (ulong)tid] = half(rk);
                if (finalize_blk) {
                    ulong b0 = (ulong)(t_in & ~3u) * 128ul + (ulong)tid;
                    sf[tid] = (float(raw_p[b0]) + float(raw_p[b0 + 128ul]) + float(raw_p[b0 + 256ul]) + rk) * 0.25f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (finalize_blk) {
                float val = (tid < 128u) ? sf[tid] : 0.0f;
                float s_sq = simd_sum(val * val);
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) sf[tid] = sf[tid] * s_aux[0] * L.aux3[tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    uint blk = pos / Q4_IDX_COMPRESS;
                    float blk_pos = float(blk * Q4_IDX_COMPRESS);
                    float ov = sf[tid];
                    if (tid < Q4_ROPE_HALF) {
                        float ang = blk_pos * Q4_ROPE_INV_FREQ[tid];
                        ov = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
                    } else if (tid < Q4_ROTARY_DIM) {
                        uint idx = tid - Q4_ROPE_HALF;
                        float ang = blk_pos * Q4_ROPE_INV_FREQ[idx];
                        ov = sf[tid] * cos(ang) + sf[idx] * sin(ang);
                    }
                    device half* blk_p = (device half*)idx_blk_pages[blk >> 6];
                    blk_p[(ulong)(blk & 63u) * 128ul + (ulong)tid] = half(ov);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (args.pos0 + B > Q4_IDX_TOPK * Q4_IDX_COMPRESS) {
        for (uint b = 0u; b < B; ++b) {
            const uint pos = args.pos0 + q4_tree_pos_off(args.tree_mode, b);
            for (uint h = 0u; h < 4u; ++h) {
                float qv = (tid < 128u) ? ((device const float*)sc.idx_qk)[(ulong)b * 640ul + h * 128u + tid] : 0.0f;
                float s_sq = simd_sum(qv * qv);
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) sf[tid] = qv * s_aux[0] * L.aux2[tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    float ov = sf[tid];
                    if (tid < Q4_ROPE_HALF) {
                        float ang = float(pos) * Q4_ROPE_INV_FREQ[tid];
                        ov = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
                    } else if (tid < Q4_ROTARY_DIM) {
                        uint idx = tid - Q4_ROPE_HALF;
                        float ang = float(pos) * Q4_ROPE_INV_FREQ[idx];
                        ov = sf[tid] * cos(ang) + sf[idx] * sin(ang);
                    }
                    ((device float*)sc.idx_q_rope)[(ulong)b * 512ul + h * 128u + tid] = ov;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void q4s_stage_b_fa_qsa_score(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint B = args.B;
    const uint max_sl_fa = args.pos0 + B;
    const uint max_nblk = (max_sl_fa + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
    const uint blk = tgid * 8u + sg;
    if (blk >= max_nblk) return;
    const float idx_scale = rsqrt(128.0f);
    device const ulong* blk_pages = (device const ulong*)L.state3;
    device const half* blk_p = (device const half*)blk_pages[blk >> 6];
    float4 kv = float4(((device const half4*)(blk_p + (ulong)(blk & 63u) * 128ul))[lane]);
    for (uint b = 0u; b < B; ++b) {
        const uint sl = (args.tree_mode == 0u) ? (args.pos0 + b + 1u) : (args.pos0 + B);
        const uint nb = (sl + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
        const uint fb = (args.tree_mode == 0u) ? (sl / Q4_IDX_COMPRESS) : (args.pos0 / Q4_IDX_COMPRESS);
        if (blk < nb) {
            float sc_val = 1e30f;
            if (blk < fb) {
                float score_sum = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 4u; ++h) {
                    float4 q4 = ((device const float4*)((device const float*)sc.idx_q_rope + (ulong)b * 512ul + h * 128u))[lane];
                    score_sum += max(simd_sum(dot(q4, kv)) * idx_scale, 0.0f);
                }
                sc_val = score_sum;
            }
            if (lane == 0u) ((device float*)sc.qsa_scores)[(ulong)b * (ulong)args.max_blocks + blk] = sc_val;
        }
    }
}

kernel void q4s_stage_b_fa_qsa_topk(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    (void)layers;
    if (tgid >= args.B) return;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint b = tgid;
    const uint sl = (args.tree_mode == 0u) ? (args.pos0 + b + 1u) : (args.pos0 + args.B);
    if (sl <= Q4_IDX_TOPK * Q4_IDX_COMPRESS) return;
    threadgroup uint s_radix[272];
    const uint nb = (sl + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
    device const float* scores = (device const float*)sc.qsa_scores + (ulong)b * (ulong)args.max_blocks;
    device uint* blks = (device uint*)sc.qsa_blocks + (ulong)b * 512ul;
    q4s_radix_topk512_tg(scores, nb, blks, s_radix, tid, sg, lane);
}

kernel void q4s_stage_b_fa_attn(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    const uint B = args.B;
    if (tgid >= 16u * B) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    threadgroup float sf[2048];
    threadgroup float s_gs[16];

    const uint b = tgid >> 4;
    const uint hq = tgid & 15u;
    const uint hkv = hq >> 3;
    const float scale = 0.0625f;
    const uint seq_len = (args.tree_mode == 0u) ? (args.pos0 + b + 1u) : (args.pos0 + B);
    const uint tmask = (args.tree_mode != 0u) ? q4_tree_mask(args.tree_mode, b) : 0xFFu;
    const bool is_tree = (args.tree_mode != 0u);
    const bool use_qsa = (seq_len > Q4_IDX_TOPK * Q4_IDX_COMPRESS);
    device const half* k_cache = (device const half*)L.state0;
    device const half* v_cache = (device const half*)L.state1;

    device const float4* qp = (device const float4*)((device const float*)sc.q_rope + (ulong)b * 4096ul + hq * 256u + lane * 8u);
    const float4 q0 = qp[0], q1 = qp[1];

    float m_local = -INFINITY, l_local = 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    device const ulong* k_pages = (device const ulong*)k_cache;
    device const ulong* v_pages = (device const ulong*)v_cache;

    if (!use_qsa) {
        for (uint t = sg; t < seq_len; t += 8u) {
            if (is_tree && t >= args.pos0 && ((tmask >> (t - args.pos0)) & 1u) == 0u) continue;
            const uint p_idx = t >> 8;
            const uint t_in = t & 255u;
            device const uchar* kp_raw = (device const uchar*)k_pages[p_idx];
            device const uchar* vp_raw = (device const uchar*)v_pages[p_idx];
            const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
            const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
            const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
            uchar4 kpk = ((device const uchar4*)kp_raw)[voff];
            uchar4 vpk = ((device const uchar4*)vp_raw)[voff];
            half2 ksm = ((device const half2*)(kp_raw + 65536ul))[soff];
            half2 vsm = ((device const half2*)(vp_raw + 65536ul))[soff];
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
            device const char4* kp = (device const char4*)((device const char*)kp_raw + toff);
            device const char4* vp = (device const char4*)((device const char*)vp_raw + toff);
            const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
            float k_sc = ((device const float*)(kp_raw + 131072ul))[soff];
            float v_sc = ((device const float*)(vp_raw + 131072ul))[soff];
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
            device const half4* kp = (device const half4*)((device const half*)kp_raw + toff);
            device const half4* vp = (device const half4*)((device const half*)vp_raw + toff);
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
        device const uint* blks = (device const uint*)sc.qsa_blocks + (ulong)b * 512ul;
        for (uint bi = sg; bi < Q4_IDX_TOPK; bi += 8u) {
            const uint blk = blks[bi];
            const uint t0 = blk * Q4_IDX_COMPRESS;
            const uint t1 = min(t0 + Q4_IDX_COMPRESS, seq_len);
            for (uint t = t0; t < t1; ++t) {
                if (is_tree && t >= args.pos0 && ((tmask >> (t - args.pos0)) & 1u) == 0u) continue;
                const uint p_idx = t >> 8;
                const uint t_in = t & 255u;
                device const uchar* kp_raw = (device const uchar*)k_pages[p_idx];
                device const uchar* vp_raw = (device const uchar*)v_pages[p_idx];
                const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
                const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
                uchar4 kpk = ((device const uchar4*)kp_raw)[voff];
                uchar4 vpk = ((device const uchar4*)vp_raw)[voff];
                half2 ksm = ((device const half2*)(kp_raw + 65536ul))[soff];
                half2 vsm = ((device const half2*)(vp_raw + 65536ul))[soff];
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
                device const char4* kp = (device const char4*)((device const char*)kp_raw + toff);
                device const char4* vp = (device const char4*)((device const char*)vp_raw + toff);
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
                float k_sc = ((device const float*)(kp_raw + 131072ul))[soff];
                float v_sc = ((device const float*)(vp_raw + 131072ul))[soff];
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
                device const half4* kp = (device const half4*)((device const half*)kp_raw + toff);
                device const half4* vp = (device const half4*)((device const half*)vp_raw + toff);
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
    }

    if (lane == 0u) { s_gs[sg] = m_local; s_gs[8u + sg] = l_local; }
    ((threadgroup float4*)(sf + sg * 256u + lane * 8u))[0] = a0;
    ((threadgroup float4*)(sf + sg * 256u + lane * 8u))[1] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_global = -INFINITY;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) { if (s_gs[8u + s] > 0.0f) m_global = max(m_global, s_gs[s]); }
    float l_global = 0.0f, val_sum = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s_gs[8u + s] > 0.0f) {
            float w = exp(s_gs[s] - m_global);
            l_global += s_gs[8u + s] * w;
            val_sum += sf[s * 256u + tid] * w;
        }
    }
    half hv_out = half((val_sum / l_global) * sigmoid_f(((device const float*)sc.qkv)[(ulong)b * 8192ul + hq * 512u + 256u + tid]));
    ((device half*)sc.attn_half)[(ulong)b * 4096ul + hq * 256u + tid] = hv_out;
}

kernel void q4s_stage_c(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    if (tgid >= 256u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint B = args.B;
    const uint n_base = tgid * 8u;

    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];
    const uint ks = sg * 32u;
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < 4096u; k0 += 256u) {
        {
            threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
            if (sg < B) {
                const uint col = k0 + lane * 8u;
                if (L.is_linear) {
                    const uint hv = col >> 7;
                    device const float* hsq = (device const float*)sc.head_sq4;
                    float sq_tot = hsq[sg * 64u + hv * 2u] + hsq[sg * 64u + hv * 2u + 1u];
                    float inv_r = rsqrt(sq_tot / 128.0f + args.eps);
                    device const float4* hp = (device const float4*)((device const float*)sc.head_out + (ulong)sg * 4096ul + (ulong)col);
                    dst4[0] = half4(hp[0] * inv_r);
                    dst4[1] = half4(hp[1] * inv_r);
                } else {
                    device const half4* ap = (device const half4*)((device const half*)sc.attn_half + (ulong)sg * 4096ul + (ulong)col);
                    dst4[0] = ap[0];
                    dst4[1] = ap[1];
                }
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            }
        }
        {
            device const uchar* p = L.out_p + (ulong)(n_base + sg) * (64ul * Q4_NE_GB);
            q4_dequant_row_k256<Q4_NE_BITS>(p, 256u, k0, lane, Bs + sg * 264u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks + kk, 264u);
            simdgroup_load(mb, Bs + ks + kk, 264u, 0, true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
    simdgroup_store(acc, sg_out, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint lc = tid & 7u;
        if (r < B) {
            const uint row = n_base + lc;
            threadgroup const float* bp = (threadgroup const float*)Bs + tid;
            const float t0 = (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
            const ulong hb = (ulong)r * 8192ul;
            device float* hc = (device float*)sc.hidden_hc;
            device const float* inj = (device const float*)sc.hc_inject + r * 4u;
            hc[hb + 0u * 2048u + row] += t0 * inj[0];
            hc[hb + 1u * 2048u + row] += t0 * inj[1];
            hc[hb + 2u * 2048u + row] += t0 * inj[2];
            hc[hb + 3u * 2048u + row] += t0 * inj[3];
        }
    }
}

kernel void q4s_stage_d_router(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    if (tgid >= 33u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint B = args.B;
    const uint n_base = tgid * 8u;

    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];
    const uint ks = sg * 32u;
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < 2048u; k0 += 256u) {
        {
            threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
            if (sg < B) {
                device const half4* xp = (device const half4*)((device const half*)sc.x_half + (ulong)sg * 2048ul + (ulong)(k0 + lane * 8u));
                dst4[0] = xp[0]; dst4[1] = xp[1];
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            }
        }
        {
            const uint gn = n_base + sg;
            threadgroup half4* dst4 = (threadgroup half4*)(Bs + sg * 264u + lane * 8u);
            if (gn < 257u) {
                device const half4* rp = (device const half4*)(L.router_fp16 + (ulong)gn * 2048ul + (ulong)(k0 + lane * 8u));
                dst4[0] = rp[0]; dst4[1] = rp[1];
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks + kk, 264u);
            simdgroup_load(mb, Bs + ks + kk, 264u, 0, true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
    simdgroup_store(acc, sg_out, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint lc = tid & 7u;
        const uint gn = n_base + lc;
        if (r < B && gn < 257u) {
            threadgroup const float* bp = (threadgroup const float*)Bs + tid;
            float res = (bp[0] + bp[64]) + (bp[128] + bp[192]) + (bp[256] + bp[320]) + (bp[384] + bp[448]);
            if (gn == 256u) ((device float*)sc.shared_logit)[r] = res;
            else            ((device float*)sc.router_logits)[(ulong)r * 256ul + gn] = res;
        }
    }
}

kernel void q4s_stage_e_dedup(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    (void)layers;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device Qwen4SpecMoeMeta* M = sc.moe_meta;
    const uint B = args.B;
    const uint full_mask = (1u << B) - 1u;

    threadgroup uint s_top_ids[64];
    threadgroup atomic_uint s_nu;
    if (tid == 0u) atomic_store_explicit(&s_nu, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. All B tokens compute exact Top-8 + Softmax IN PARALLEL (1 SG per token, ZERO TG barriers!)
    if (sg < B) {
        const uint b = sg;
        device const float* rl = (device const float*)sc.router_logits + (ulong)b * 256ul;
        float v[8];
        uint id[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = i * 32u + lane;
            v[i] = rl[e];
            id[i] = e;
        }
        float top_w[8];
        for (uint k = 0u; k < 8u; ++k) {
            float bv = v[0]; uint bi = id[0]; uint bk = 0u;
            #pragma unroll
            for (uint i = 1u; i < 8u; ++i) {
                if (v[i] > bv || (v[i] == bv && id[i] < bi)) { bv = v[i]; bi = id[i]; bk = i; }
            }
            float wv = bv; uint wi = bi;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(wv, off);
                uint  oi = simd_shuffle_xor(wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0u) {
                s_top_ids[b * 8u + k] = wi;
                top_w[k] = wv;
            }
            if (bi == wi && bv == wv) v[bk] = -INFINITY;
        }
        if (lane == 0u) {
            float m = top_w[0], wsum = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                top_w[k] = exp(top_w[k] - m);
                wsum += top_w[k];
            }
            float inv_w = 1.0f / wsum;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) M->top_w[b * 9u + k] = top_w[k] * inv_w;
            M->top_w[b * 9u + 8u] = sigmoid_f(((device const float*)sc.shared_logit)[b]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. 256-thread parallel expert deduplication (1 thread per expert, ~30 ns!)
    {
        const uint e = tid;
        uint mask = 0u;
        uint slots = 0u;
        for (uint b = 0u; b < B; ++b) {
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                if (s_top_ids[b * 8u + k] == e) {
                    mask |= (1u << b);
                    slots |= (k << (b * 4u));
                }
            }
        }
        if (mask != 0u) {
            uint u = atomic_fetch_add_explicit(&s_nu, 1u, memory_order_relaxed);
            M->uexp[u] = e;
            M->umask[u] = mask;
            M->uslots[u] = slots;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint nu = atomic_load_explicit(&s_nu, memory_order_relaxed);
        M->uexp[nu] = 256u;
        M->umask[nu] = full_mask;
        M->uslots[nu] = 0x88888888u;
        M->num_u = nu;
        M->ind_f[0] = 64u;
        M->ind_f[1] = nu + 1u;
        M->ind_f[2] = 1u;
        M->ind_f[3] = 0u;
        M->ind_g[0] = 128u;
        M->ind_g[1] = nu + 1u;
        M->ind_g[2] = 1u;
        M->ind_g[3] = 0u;
    }
}

kernel void q4s_stage_f_moe_gu(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    // Zero-barrier 1,024-byte-coalesced uint4 streaming + SPARSE active-token loop (avg 1.5 tokens/expert!)
    // Grid: (64, max_u, 1), TG: (256, 1, 1) -> 1 SG = 1 row of 512!
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4SpecMoeMeta* M = sc.moe_meta;
    const uint u = tgid.y;
    const uint row = tgid.x * 8u + sg;
    if (u > M->num_u || row >= 512u) return;

    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    const uint e = M->uexp[u];
    const bool is_shared = (e == 256u);
    const uint mask = M->umask[u];
    const uint slots_p = M->uslots[u];
    const uint g = lane;
    const ulong erow = is_shared ? (ulong)row : ((ulong)e * 512ul + (ulong)row);

    device const uchar* pg;
    device const uchar* pu;
    uint w_off;
    bool is_q8;
    if (is_shared) {
        pg = L.sh_gate_up_p + erow * (64ul * Q4_NE_GB);
        pu = pg + (32ul * Q4_NE_GB);
        w_off = 128u + g * Q4_NE_WS;
        is_q8 = (Q4_NE_BITS == 8u);
    } else {
        pg = L.sw_gate_up_p + erow * (64ul * Q4_EGU_GB);
        pu = pg + (32ul * Q4_EGU_GB);
        w_off = 128u + g * Q4_EGU_WS;
        is_q8 = (Q4_EGU_BITS == 8u);
    }

    const bfloat2 gsb = ((device const bfloat2*)pg)[g];
    const bfloat2 usb = ((device const bfloat2*)pu)[g];
    const float gsc = float(gsb.x), gbi = float(gsb.y);
    const float usc = float(usb.x), ubi = float(usb.y);

    if (is_q8) {
        device const uchar4* qg = (device const uchar4*)(pg + w_off);
        device const uchar4* qu = (device const uchar4*)(pu + w_off);
        uint m = mask;
        while (m != 0u) {
            const uint b = ctz(m);
            m &= m - 1u;
            device const half4* xp = (device const half4*)((device const half*)sc.x_half + (ulong)b * 2048ul + g * 64u);
            float gd = 0.0f, ud = 0.0f, sx = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                float4 xv = float4(xp[i]);
                gd += dot(float4(qg[i]), xv);
                ud += dot(float4(qu[i]), xv);
                sx += (xv.x + xv.y) + (xv.z + xv.w);
            }
            float gv = simd_sum(fma(gsc, gd, gbi * sx));
            float uv = simd_sum(fma(usc, ud, ubi * sx));
            if (lane == 0u) {
                const uint ks_slot = (slots_p >> (b * 4u)) & 0xFu;
                ((device half*)sc.inter)[((ulong)b * 9ul + ks_slot) * 512ul + row] = half(silu_f(gv) * uv);
            }
        }
    } else {
        uint4 gwa = *(device const uint4*)(pg + w_off);
        uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
        uint4 uwa = *(device const uint4*)(pu + w_off);
        uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
        uint m = mask;
        while (m != 0u) {
            const uint b = ctz(m);
            m &= m - 1u;
            device const half4* xp = (device const half4*)((device const half*)sc.x_half + (ulong)b * 2048ul + g * 64u);
            float4 x0 = float4(xp[0]),   x1 = float4(xp[1]),   x2 = float4(xp[2]),   x3 = float4(xp[3]);
            float4 x4 = float4(xp[4]),   x5 = float4(xp[5]),   x6 = float4(xp[6]),   x7 = float4(xp[7]);
            float4 x8 = float4(xp[8]),   x9 = float4(xp[9]),   x10 = float4(xp[10]), x11 = float4(xp[11]);
            float4 x12 = float4(xp[12]), x13 = float4(xp[13]), x14 = float4(xp[14]), x15 = float4(xp[15]);
            float4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
                      + ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15));
            float sx = (s4.x + s4.y) + (s4.z + s4.w);
            half4 qa, qb;
            float gd = 0.0f, ud = 0.0f;
            unpack_q4_word_h4(gwa.x, qa, qb); gd += dot(float4(qa), x0)  + dot(float4(qb), x1);
            unpack_q4_word_h4(gwa.y, qa, qb); gd += dot(float4(qa), x2)  + dot(float4(qb), x3);
            unpack_q4_word_h4(gwa.z, qa, qb); gd += dot(float4(qa), x4)  + dot(float4(qb), x5);
            unpack_q4_word_h4(gwa.w, qa, qb); gd += dot(float4(qa), x6)  + dot(float4(qb), x7);
            unpack_q4_word_h4(gwb.x, qa, qb); gd += dot(float4(qa), x8)  + dot(float4(qb), x9);
            unpack_q4_word_h4(gwb.y, qa, qb); gd += dot(float4(qa), x10) + dot(float4(qb), x11);
            unpack_q4_word_h4(gwb.z, qa, qb); gd += dot(float4(qa), x12) + dot(float4(qb), x13);
            unpack_q4_word_h4(gwb.w, qa, qb); gd += dot(float4(qa), x14) + dot(float4(qb), x15);
            unpack_q4_word_h4(uwa.x, qa, qb); ud += dot(float4(qa), x0)  + dot(float4(qb), x1);
            unpack_q4_word_h4(uwa.y, qa, qb); ud += dot(float4(qa), x2)  + dot(float4(qb), x3);
            unpack_q4_word_h4(uwa.z, qa, qb); ud += dot(float4(qa), x4)  + dot(float4(qb), x5);
            unpack_q4_word_h4(uwa.w, qa, qb); ud += dot(float4(qa), x6)  + dot(float4(qb), x7);
            unpack_q4_word_h4(uwb.x, qa, qb); ud += dot(float4(qa), x8)  + dot(float4(qb), x9);
            unpack_q4_word_h4(uwb.y, qa, qb); ud += dot(float4(qa), x10) + dot(float4(qb), x11);
            unpack_q4_word_h4(uwb.z, qa, qb); ud += dot(float4(qa), x12) + dot(float4(qb), x13);
            unpack_q4_word_h4(uwb.w, qa, qb); ud += dot(float4(qa), x14) + dot(float4(qb), x15);
            float gv = simd_sum(fma(gsc, gd, gbi * sx));
            float uv = simd_sum(fma(usc, ud, ubi * sx));
            if (lane == 0u) {
                const uint ks_slot = (slots_p >> (b * 4u)) & 0xFu;
                ((device half*)sc.inter)[((ulong)b * 9ul + ks_slot) * 512ul + row] = half(silu_f(gv) * uv);
            }
        }
    }
}

kernel void q4s_stage_g_moe_dn(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    constant Q4SpecStepArg&          st     [[buffer(3)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint sg                                 [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    // Zero-barrier 256-byte-coalesced uint4 streaming + SPARSE active-token loop!
    // Grid: (128, max_u, 1), TG: (256, 1, 1) -> 16 half-warps/TG = 16 rows/TG (16 * 128 = 2048!)
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4SpecMoeMeta* M = sc.moe_meta;
    const uint u = tgid.y;
    const uint hw = (sg << 1) | (lane >> 4);
    const uint hlane = lane & 15u;
    const uint row = tgid.x * 16u + hw;
    if (u > M->num_u || row >= 2048u) return;

    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    const uint eid = M->uexp[u];
    const bool is_sh = (eid == 256u);
    const uint mask = M->umask[u];
    const uint slots_p = M->uslots[u];
    const uint g = hlane >> 1;      // 0..7
    const uint half_g = hlane & 1u; // 0 or 1 (32 weights per hlane!)
    const ulong erow = is_sh ? (ulong)row : ((ulong)eid * 2048ul + (ulong)row);

    device const uchar* dp;
    uint bits;
    uint w_off;
    if (is_sh) {
        dp = L.sh_down_p + erow * (8ul * Q4_NE_GB);
        bits = Q4_NE_BITS;
        w_off = 32u + g * Q4_NE_WS + half_g * (Q4_NE_WS >> 1);
    } else {
        dp = L.sw_down_p + erow * (8ul * Q4_EDN_GB);
        bits = Q4_EDN_BITS;
        w_off = 32u + g * Q4_EDN_WS + half_g * (Q4_EDN_WS >> 1);
    }
    const bfloat2 sb = ((device const bfloat2*)dp)[g];
    const float sc_v = float(sb.x), bi_v = float(sb.y);

    if (bits == 8u) {
        device const uchar4* q = (device const uchar4*)(dp + w_off);
        uint m = mask;
        while (m != 0u) {
            const uint b = ctz(m);
            m &= m - 1u;
            const uint ks_slot = (slots_p >> (b * 4u)) & 0xFu;
            device const half4* xp = (device const half4*)((device const half*)sc.inter + ((ulong)b * 9ul + ks_slot) * 512ul + hlane * 32u);
            float d = 0.0f, sx = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float4 xv = float4(xp[i]);
                d += dot(float4(q[i]), xv);
                sx += (xv.x + xv.y) + (xv.z + xv.w);
            }
            float v = fma(sc_v, d, bi_v * sx);
            v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
            if (hlane == 0u) ((device float*)sc.down_tmp)[((ulong)b * 9ul + ks_slot) * 2048ul + row] = v;
        }
    } else if (bits == 5u) {
        device const uint* wp = (device const uint*)(dp + w_off);
        uint w5[5] = { wp[0], wp[1], wp[2], wp[3], wp[4] };
        uint m = mask;
        while (m != 0u) {
            const uint b = ctz(m);
            m &= m - 1u;
            const uint ks_slot = (slots_p >> (b * 4u)) & 0xFu;
            device const half4* xp = (device const half4*)((device const half*)sc.inter + ((ulong)b * 9ul + ks_slot) * 512ul + hlane * 32u);
            float d = 0.0f, sx = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                float4 qv;
                uint b0 = (k * 4u) * 5u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint bit = b0 + j * 5u;
                    uint wi = bit >> 5, sh = bit & 31u;
                    uint vv = w5[wi] >> sh;
                    if (sh > 27u) vv |= w5[wi + 1u] << (32u - sh);
                    qv[j] = float(vv & 0x1Fu);
                }
                float4 xv = float4(xp[k]);
                d += dot(qv, xv);
                sx += (xv.x + xv.y) + (xv.z + xv.w);
            }
            float v = fma(sc_v, d, bi_v * sx);
            v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
            if (hlane == 0u) ((device float*)sc.down_tmp)[((ulong)b * 9ul + ks_slot) * 2048ul + row] = v;
        }
    } else {
        uint4 w = *(device const uint4*)(dp + w_off);
        half4 q0, q1, q2, q3, q4, q5, q6, q7;
        unpack_q4_word_h4(w.x, q0, q1); unpack_q4_word_h4(w.y, q2, q3);
        unpack_q4_word_h4(w.z, q4, q5); unpack_q4_word_h4(w.w, q6, q7);
        uint m = mask;
        while (m != 0u) {
            const uint b = ctz(m);
            m &= m - 1u;
            const uint ks_slot = (slots_p >> (b * 4u)) & 0xFu;
            device const half4* xp = (device const half4*)((device const half*)sc.inter + ((ulong)b * 9ul + ks_slot) * 512ul + hlane * 32u);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
            float4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float sx = (s4.x + s4.y) + (s4.z + s4.w);
            float d = (dot(float4(q0), x0) + dot(float4(q1), x1))
                    + (dot(float4(q2), x2) + dot(float4(q3), x3))
                    + (dot(float4(q4), x4) + dot(float4(q5), x5))
                    + (dot(float4(q6), x6) + dot(float4(q7), x7));
            float v = fma(sc_v, d, bi_v * sx);
            v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
            if (hlane == 0u) ((device float*)sc.down_tmp)[((ulong)b * 9ul + ks_slot) * 2048ul + row] = v;
        }
    }
}

kernel void q4s_stage_h_reduce(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    (void)layers;
    const uint flat = tgid * 256u + tid;
    if (flat >= args.B * 2048u) return;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4SpecMoeMeta* M = sc.moe_meta;
    const uint b = flat >> 11;
    const uint row = flat & 2047u;
    float acc = 0.0f;
    device const float* dt = (device const float*)sc.down_tmp;
    #pragma unroll
    for (uint ks = 0u; ks < 9u; ++ks) {
        acc += M->top_w[b * 9u + ks] * dt[((ulong)b * 9ul + ks) * 2048ul + row];
    }
    const ulong hb = (ulong)b * 8192ul;
    device float* hc = (device float*)sc.hidden_hc;
    device const float* inj = (device const float*)sc.hc_inject + b * 4u;
    hc[hb + 0u * 2048u + row] += acc * inj[0];
    hc[hb + 1u * 2048u + row] += acc * inj[1];
    hc[hb + 2u * 2048u + row] += acc * inj[2];
    hc[hb + 3u * 2048u + row] += acc * inj[3];
}

kernel void q4s_final_half(
    device const Qwen4SpecLayerDesc* layers [[buffer(0)]],
    device const Qwen4SpecScratch*   sc_ptr [[buffer(1)]],
    constant Qwen4SpecRunArgs&       args   [[buffer(2)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    (void)layers;
    if (tgid >= args.B) return;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    const uint b = tgid;
    const uint g = tid >> 3;
    const uint sub = tid & 7u;
    const uint off = g * 64u + sub * 8u;
    device const float4* xp = (device const float4*)((device const float*)sc.x_in + (ulong)b * 2048ul + off);
    half4 h0 = half4(xp[0]), h1 = half4(xp[1]);
    device half4* dst = (device half4*)((device half*)sc.final_half + (ulong)b * 2048ul + off);
    dst[0] = h0; dst[1] = h1;
    float4 s4 = float4(h0) + float4(h1);
    float gp = (s4.x + s4.y) + (s4.z + s4.w);
    gp += simd_shuffle_xor(gp, 1);
    gp += simd_shuffle_xor(gp, 2);
    gp += simd_shuffle_xor(gp, 4);
    if (sub == 0u) ((device float*)sc.final_gsum)[b * 32u + g] = gp;
}

// ============================================================================
// 5. STANDALONE ZERO-SPILL MULTI-SLOT (B=1..8) STATEFUL KERNELS (q4s_ms_*)
//    Reuses all q4s_* MMA + Indirect MoE kernels for 8 concurrent HTTP streams!
// ============================================================================

// Grid: (4, B, 1), TG: (256, 1, 1) -> independent per-slot PLE dilated conv1d in-place!
kernel void q4s_ms_ple_conv(
    device const Qwen4SpecLayerDesc*  layers     [[buffer(0)]],
    device const Qwen4SpecScratch*    sc_ptr     [[buffer(1)]],
    constant Qwen4SpecRunArgs&        args       [[buffer(2)]],
    constant Q4SpecStepArg&           st         [[buffer(3)]],
    device const Qwen4MultiSlotMeta*  slot_metas [[buffer(4)]],
    uint2 tgid                                   [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    const uint s = tgid.x;
    const uint b_or_g = tgid.y;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4MultiSlotMeta& M = slot_metas[st.layer];
    threadgroup float s_aux[24];

    if (args.tree_mode == 3u) {
        if (s >= 4u || b_or_g >= args.num_multi_groups) return;
        const uint gp = (args.multi_groups_packed >> (b_or_g * 8u)) & 0xFFu;
        const uint g_start = gp >> 4;
        const uint g_len = gp & 0xFu;
        const uint pos0 = M.slot_pos[g_start];
        const uint off = tid * 8u;
        const uint wbase = s * 2048u + off;
        device const float4* nkp = (device const float4*)(L.ple_norm_key + wbase);
        device const float4* nqp = (device const float4*)(L.ple_norm_qry + wbase);
        device const float4* ncp = (device const float4*)(L.ple_norm_conv + wbase);
        device float* hc_dst = (device float*)sc.hidden_hc;
        device const float* ple_conv = (device const float*)M.state2[g_start];
        float saved_c0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint k = 0u; k < g_len; ++k) {
            const uint b = g_start + k;
            const uint pos = pos0 + k;
            const ulong base = (ulong)b * 8192ul + (ulong)wbase;
            device const float4* kp = (device const float4*)((device const float*)sc.ple_key_raw + base);
            device const float4* qp = (device const float4*)((device const float*)sc.hidden_hc + base);
            float4 k0 = kp[0], k1 = kp[1];
            float4 q0 = qp[0], q1 = qp[1];

            float ksq = simd_sum(dot(k0, k0) + dot(k1, k1));
            float qsq = simd_sum(dot(q0, q0) + dot(q1, q1));
            if (lane == 0u) { s_aux[sg] = ksq; s_aux[8u + sg] = qsq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tk = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                float tq = simd_sum((lane < 8u) ? s_aux[8u + lane] : 0.0f);
                if (lane == 0u) {
                    s_aux[16] = rsqrt(tk / 2048.0f + args.eps);
                    s_aux[17] = rsqrt(tq / 2048.0f + args.eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float4 kn0 = k0 * s_aux[16] * nkp[0], kn1 = k1 * s_aux[16] * nkp[1];
            float4 qn0 = q0 * s_aux[17] * nqp[0], qn1 = q1 * s_aux[17] * nqp[1];
            float dp = simd_sum(dot(kn0, qn0) + dot(kn1, qn1));
            if (lane == 0u) s_aux[sg] = dp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float td = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) {
                    float g_raw = td * rsqrt(2048.0f);
                    float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
                    s_aux[18] = sigmoid_f(sqrt(max(fabs(g_raw), 1e-6f)) * sgn);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float gate_val = s_aux[18];
            device const float4* vp = (device const float4*)((device const float*)sc.ple_val + (ulong)b * 2048ul + off);
            float4 g0 = vp[0] * gate_val, g1 = vp[1] * gate_val;

            float gsq = simd_sum(dot(g0, g0) + dot(g1, g1));
            if (lane == 0u) s_aux[sg] = gsq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tg = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_aux[19] = rsqrt(tg / 2048.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float4 c0 = g0 * s_aux[19] * ncp[0], c1 = g1 * s_aux[19] * ncp[1];
            const uint r0 = pos % 9u, r1 = (pos + 3u) % 9u, r2 = (pos + 6u) % 9u;
            float g_arr[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
            float c_arr[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint ch = wbase + i;
                device const float* hist = ple_conv + (ulong)ch * 9ul;
                device const float* cw = L.ple_conv_w + (ulong)ch * 4ul;
                float cin = c_arr[i];
                ((device float*)sc.ple_conv_in)[(ulong)b * 8192ul + (ulong)ch] = cin;
                float h2_val = (k == 3u) ? saved_c0[i] : hist[r2];
                float cv = silu_f(fma(hist[r0], cw[0], fma(hist[r1], cw[1], fma(h2_val, cw[2], cin * cw[3]))));
                if (k == 0u) saved_c0[i] = cin;
                hc_dst[base + i] += g_arr[i] + cv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint b = b_or_g;
    if (s >= 4u || b >= args.B) return;

    const uint pos = M.slot_pos[b];
    const uint off = tid * 8u;
    const uint wbase = s * 2048u + off;
    const ulong base = (ulong)b * 8192ul + (ulong)wbase;
    device const float4* nkp = (device const float4*)(L.ple_norm_key + wbase);
    device const float4* nqp = (device const float4*)(L.ple_norm_qry + wbase);
    device const float4* ncp = (device const float4*)(L.ple_norm_conv + wbase);
    device const float4* kp = (device const float4*)((device const float*)sc.ple_key_raw + base);
    device const float4* qp = (device const float4*)((device const float*)sc.hidden_hc + base);
    float4 k0 = kp[0], k1 = kp[1];
    float4 q0 = qp[0], q1 = qp[1];

    float ksq = simd_sum(dot(k0, k0) + dot(k1, k1));
    float qsq = simd_sum(dot(q0, q0) + dot(q1, q1));
    if (lane == 0u) { s_aux[sg] = ksq; s_aux[8u + sg] = qsq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tk = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        float tq = simd_sum((lane < 8u) ? s_aux[8u + lane] : 0.0f);
        if (lane == 0u) {
            s_aux[16] = rsqrt(tk / 2048.0f + args.eps);
            s_aux[17] = rsqrt(tq / 2048.0f + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 kn0 = k0 * s_aux[16] * nkp[0], kn1 = k1 * s_aux[16] * nkp[1];
    float4 qn0 = q0 * s_aux[17] * nqp[0], qn1 = q1 * s_aux[17] * nqp[1];
    float dp = simd_sum(dot(kn0, qn0) + dot(kn1, qn1));
    if (lane == 0u) s_aux[sg] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float td = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) {
            float g_raw = td * rsqrt(2048.0f);
            float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
            s_aux[18] = sigmoid_f(sqrt(max(fabs(g_raw), 1e-6f)) * sgn);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gate_val = s_aux[18];
    device const float4* vp = (device const float4*)((device const float*)sc.ple_val + (ulong)b * 2048ul + off);
    float4 g0 = vp[0] * gate_val, g1 = vp[1] * gate_val;

    float gsq = simd_sum(dot(g0, g0) + dot(g1, g1));
    if (lane == 0u) s_aux[sg] = gsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tg = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_aux[19] = rsqrt(tg / 2048.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 c0 = g0 * s_aux[19] * ncp[0], c1 = g1 * s_aux[19] * ncp[1];
    const uint r0 = pos % 9u, r1 = (pos + 3u) % 9u, r2 = (pos + 6u) % 9u;
    float g_arr[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    float c_arr[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
    device float* hc_dst = (device float*)sc.hidden_hc;
    device float* ple_conv = (device float*)M.state2[b];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint ch = wbase + i;
        device float* hist = ple_conv + (ulong)ch * 9ul;
        device const float* cw = L.ple_conv_w + (ulong)ch * 4ul;
        float cin = c_arr[i];
        float cv = silu_f(fma(hist[r0], cw[0], fma(hist[r1], cw[1], fma(hist[r2], cw[2], cin * cw[3]))));
        hist[r0] = cin;
        hc_dst[base + i] += g_arr[i] + cv;
    }
}

// Grid: (64, B, 1), TG: (256, 1, 1) -> independent per-slot DeltaNet conv1d + recurrence in-place!
// Note: q/k conv ring update is deferred to q4s_ms_stage_b_dn_qk (race-free across shared hk=hv>>1)!
kernel void q4s_ms_stage_b_dn(
    device const Qwen4SpecLayerDesc*  layers     [[buffer(0)]],
    device const Qwen4SpecScratch*    sc_ptr     [[buffer(1)]],
    constant Qwen4SpecRunArgs&        args       [[buffer(2)]],
    constant Q4SpecStepArg&           st         [[buffer(3)]],
    device const Qwen4MultiSlotMeta*  slot_metas [[buffer(4)]],
    uint2 tgid                                   [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    const uint b_or_g = tgid.y;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4MultiSlotMeta& M = slot_metas[st.layer];
    const uint hv = tgid.x >> 1;
    const uint dv_half = tgid.x & 1u;
    const uint dv_base = dv_half * 64u;
    const uint hk = hv >> 1;

    threadgroup float q_s[128];
    threadgroup float k_s[128];
    threadgroup float v_s[64];
    threadgroup float out_s[64];
    threadgroup float s_aux[8];

    if (args.tree_mode == 3u) {
        if (tgid.x >= 64u || b_or_g >= args.num_multi_groups) return;
        const uint gp = (args.multi_groups_packed >> (b_or_g * 8u)) & 0xFFu;
        const uint g_start = gp >> 4;
        const uint g_len = gp & 0xFu;
        const uint pos0 = M.slot_pos[g_start];
        const uint s0 = pos0 & 3u, s1 = (pos0 + 1u) & 3u, s2 = (pos0 + 2u) & 3u;
        device const float* conv_state = (device const float*)M.state0[g_start];
        device const float* s_state    = (device const float*)M.state1[g_start];
        device const float* dn_qkv_l   = (device const float*)sc.replay_qkv + (ulong)L.linear_idx * (8ul * 8192ul);
        device const float* dn_ab_l    = (device const float*)sc.replay_ab  + (ulong)L.linear_idx * (8ul * 64ul);

        const uint q_idx = hk * 128u + tid;
        const uint k_idx = 2048u + hk * 128u + tid;
        const uint v_idx = 4096u + hv * 128u + dv_base + tid;

        float qh0 = 0.0f, qh1 = 0.0f, qh2 = 0.0f, qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f, qw3 = 0.0f;
        float kh0 = 0.0f, kh1 = 0.0f, kh2 = 0.0f, kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
        float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f, vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
        if (tid < 128u) {
            device const float* q_hist = conv_state + q_idx * 4u;
            device const float* qw = L.aux0 + q_idx * 4u;
            qh0 = q_hist[s0]; qh1 = q_hist[s1]; qh2 = q_hist[s2];
            qw0 = qw[0]; qw1 = qw[1]; qw2 = qw[2]; qw3 = qw[3];

            device const float* k_hist = conv_state + k_idx * 4u;
            device const float* kw = L.aux0 + k_idx * 4u;
            kh0 = k_hist[s0]; kh1 = k_hist[s1]; kh2 = k_hist[s2];
            kw0 = kw[0]; kw1 = kw[1]; kw2 = kw[2]; kw3 = kw[3];
        }
        if (tid < 64u) {
            device const float* v_hist = conv_state + v_idx * 4u;
            device const float* vw = L.aux0 + v_idx * 4u;
            vh0 = v_hist[s0]; vh1 = v_hist[s1]; vh2 = v_hist[s2];
            vw0 = vw[0]; vw1 = vw[1]; vw2 = vw[2]; vw3 = vw[3];
        }

        device const float4* S_head = (device const float4*)(s_state + (ulong)hv * (128ul * 128ul));
        float4 sv[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint dv = dv_base + sg + r * 8u;
            sv[r] = S_head[dv * 32u + lane];
        }
        const float neg_exp_a = -exp(L.aux1[hv]);
        const float dtb = L.aux2[hv];

        for (uint k = 0u; k < g_len; ++k) {
            const uint b = g_start + k;
            const ulong qoff = (ulong)b * 8192ul;
            if (tid < 128u) {
                float q_new = dn_qkv_l[qoff + q_idx];
                q_s[tid] = silu_f(fma(qh0, qw0, fma(qh1, qw1, fma(qh2, qw2, q_new * qw3))));
                qh0 = qh1; qh1 = qh2; qh2 = q_new;

                float k_new = dn_qkv_l[qoff + k_idx];
                k_s[tid] = silu_f(fma(kh0, kw0, fma(kh1, kw1, fma(kh2, kw2, k_new * kw3))));
                kh0 = kh1; kh1 = kh2; kh2 = k_new;
            }
            if (tid < 64u) {
                float v_new = dn_qkv_l[qoff + v_idx];
                v_s[tid] = silu_f(fma(vh0, vw0, fma(vh1, vw1, fma(vh2, vw2, v_new * vw3))));
                vh0 = vh1; vh1 = vh2; vh2 = v_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < 4u) {
                float qsq = simd_sum(q_s[tid] * q_s[tid]);
                float ksq = simd_sum(k_s[tid] * k_s[tid]);
                if (lane == 0u) { s_aux[sg] = qsq; s_aux[4u + sg] = ksq; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tq = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                float tk = (s_aux[4] + s_aux[5]) + (s_aux[6] + s_aux[7]);
                s_aux[0] = rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
                s_aux[1] = rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) { q_s[tid] *= s_aux[0]; k_s[tid] *= s_aux[1]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float g = exp(neg_exp_a * softplus_f(dn_ab_l[(ulong)b * 64ul + hv] + dtb));
            const float beta = sigmoid_f(dn_ab_l[(ulong)b * 64ul + 32u + hv]);
            const float4 q4 = ((threadgroup const float4*)q_s)[lane];
            const float4 k4 = ((threadgroup const float4*)k_s)[lane];

            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint dl = sg + r * 8u;
                sv[r] *= g;
                float kv_mem = simd_sum(dot(sv[r], k4));
                float delta = (v_s[dl] - kv_mem) * beta;
                sv[r] = fma(k4, float4(delta), sv[r]);
                float o_val = simd_sum(dot(sv[r], q4));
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
                float gate_act = sigmoid_f(((device const float*)sc.z)[(ulong)b * 4096ul + idx]);
#else
                float gate_act = silu_f(((device const float*)sc.z)[(ulong)b * 4096ul + idx]);
#endif
                ((device float*)sc.head_out)[(ulong)b * 4096ul + idx] = ov * L.aux3[d] * gate_act;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) ((device float*)sc.head_sq4)[b * 64u + hv * 2u + dv_half] = s_aux[0] + s_aux[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint b = b_or_g;
    if (tgid.x >= 64u || b >= args.B) return;

    const uint pos = M.slot_pos[b];
    const uint s0 = pos & 3u, s1 = (pos + 1u) & 3u, s2 = (pos + 2u) & 3u, sw = (pos + 3u) & 3u;
    device float* conv_state = (device float*)M.state0[b];
    device float* s_state    = (device float*)M.state1[b];
    device const float* dn_qkv = (device const float*)sc.replay_qkv + (ulong)L.linear_idx * (8ul * 8192ul) + (ulong)b * 8192ul;
    device const float* dn_ab  = (device const float*)sc.replay_ab  + (ulong)L.linear_idx * (8ul * 64ul)   + (ulong)b * 64ul;

    const uint q_idx = hk * 128u + tid;
    const uint k_idx = 2048u + hk * 128u + tid;
    const uint v_idx = 4096u + hv * 128u + dv_base + tid;

    if (tid < 128u) {
        device const float* q_hist = conv_state + q_idx * 4u;
        device const float* qw = L.aux0 + q_idx * 4u;
        float q_new = dn_qkv[q_idx];
        q_s[tid] = silu_f(fma(q_hist[s0], qw[0], fma(q_hist[s1], qw[1], fma(q_hist[s2], qw[2], q_new * qw[3]))));

        device const float* k_hist = conv_state + k_idx * 4u;
        device const float* kw = L.aux0 + k_idx * 4u;
        float k_new = dn_qkv[k_idx];
        k_s[tid] = silu_f(fma(k_hist[s0], kw[0], fma(k_hist[s1], kw[1], fma(k_hist[s2], kw[2], k_new * kw[3]))));
    }
    if (tid < 64u) {
        device float* v_hist = conv_state + v_idx * 4u;
        device const float* vw = L.aux0 + v_idx * 4u;
        float v_new = dn_qkv[v_idx];
        v_s[tid] = silu_f(fma(v_hist[s0], vw[0], fma(v_hist[s1], vw[1], fma(v_hist[s2], vw[2], v_new * vw[3]))));
        v_hist[sw] = v_new; // unique per (hv, dv_half, tid) -> 100% race-free!
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        float qsq = simd_sum(q_s[tid] * q_s[tid]);
        float ksq = simd_sum(k_s[tid] * k_s[tid]);
        if (lane == 0u) { s_aux[sg] = qsq; s_aux[4u + sg] = ksq; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tq = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
        float tk = (s_aux[4] + s_aux[5]) + (s_aux[6] + s_aux[7]);
        s_aux[0] = rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
        s_aux[1] = rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) { q_s[tid] *= s_aux[0]; k_s[tid] *= s_aux[1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g = exp(-exp(L.aux1[hv]) * softplus_f(dn_ab[hv] + L.aux2[hv]));
    const float beta = sigmoid_f(dn_ab[32u + hv]);
    const float4 q4 = ((threadgroup const float4*)q_s)[lane];
    const float4 k4 = ((threadgroup const float4*)k_s)[lane];
    device float4* S_head = (device float4*)(s_state + (ulong)hv * (128ul * 128ul));

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint dl = sg + r * 8u;
        uint dv = dv_base + dl;
        float4 sv = S_head[dv * 32u + lane] * g;
        float kv_mem = simd_sum(dot(sv, k4));
        float delta = (v_s[dl] - kv_mem) * beta;
        sv = fma(k4, float4(delta), sv);
        S_head[dv * 32u + lane] = sv;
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
        float gate_act = sigmoid_f(((device const float*)sc.z)[(ulong)b * 4096ul + idx]);
#else
        float gate_act = silu_f(((device const float*)sc.z)[(ulong)b * 4096ul + idx]);
#endif
        ((device float*)sc.head_out)[(ulong)b * 4096ul + idx] = ov * L.aux3[d] * gate_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) ((device float*)sc.head_sq4)[b * 64u + hv * 2u + dv_half] = s_aux[0] + s_aux[1];
}

// Grid: (16, B, 1), TG: (128, 1, 1) -> race-free q/k conv ring update after q4s_ms_stage_b_dn!
kernel void q4s_ms_stage_b_dn_qk(
    device const Qwen4SpecLayerDesc*  layers     [[buffer(0)]],
    device const Qwen4SpecScratch*    sc_ptr     [[buffer(1)]],
    constant Qwen4SpecRunArgs&        args       [[buffer(2)]],
    constant Q4SpecStepArg&           st         [[buffer(3)]],
    device const Qwen4MultiSlotMeta*  slot_metas [[buffer(4)]],
    uint2 tgid                                   [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]]
) {
    const uint hk = tgid.x;
    const uint b = tgid.y;
    if (hk >= 16u || b >= args.B || tid >= 128u) return;
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4MultiSlotMeta& M = slot_metas[st.layer];
    const uint sw = (M.slot_pos[b] + 3u) & 3u;
    device float* conv_state = (device float*)M.state0[b];
    device const float* dn_qkv = (device const float*)sc.replay_qkv + (ulong)L.linear_idx * (8ul * 8192ul) + (ulong)b * 8192ul;
    const uint q_idx = hk * 128u + tid;
    const uint k_idx = 2048u + hk * 128u + tid;
    conv_state[q_idx * 4u + sw] = dn_qkv[q_idx];
    conv_state[k_idx * 4u + sw] = dn_qkv[k_idx];
}

// Grid: (18 * B + 2, 1, 1), TG: (256, 1, 1) -> multi-slot FA Q/K RoPE + Paged KV write + QSA prep!
kernel void q4s_ms_stage_b_fa_prep(
    device const Qwen4SpecLayerDesc*  layers     [[buffer(0)]],
    device const Qwen4SpecScratch*    sc_ptr     [[buffer(1)]],
    constant Qwen4SpecRunArgs&        args       [[buffer(2)]],
    constant Q4SpecStepArg&           st         [[buffer(3)]],
    device const Qwen4MultiSlotMeta*  slot_metas [[buffer(4)]],
    uint tgid                                    [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    device const Qwen4SpecLayerDesc& L = layers[st.layer];
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4MultiSlotMeta& M = slot_metas[st.layer];
    const uint B = args.B;
    if (tgid >= 18u * B + 2u) return;

    threadgroup float sf[256];
    threadgroup float s_aux[8];

    if (tgid < 18u * B) {
        const uint b = tgid / 18u;
        const uint local_id = tgid % 18u;
        const uint pos = M.slot_pos[b];
        const bool is_q = (local_id < 16u);
        const uint h = is_q ? local_id : (local_id - 16u);
        float v = is_q ? ((device const float*)sc.qkv)[(ulong)b * 8192ul + h * 512u + tid]
                       : ((device const float*)sc.k_tmp)[(ulong)b * 512ul + h * 256u + tid];
        float s_sq = simd_sum(v * v);
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_aux[0] = rsqrt(tot / 256.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sf[tid] = v * s_aux[0] * (is_q ? L.aux0[tid] : L.aux1[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = sf[tid];
        if (tid < Q4_ROPE_HALF) {
            float ang = float(pos) * Q4_ROPE_INV_FREQ[tid];
            out_v = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
        } else if (tid < Q4_ROTARY_DIM) {
            uint idx = tid - Q4_ROPE_HALF;
            float ang = float(pos) * Q4_ROPE_INV_FREQ[idx];
            out_v = sf[tid] * cos(ang) + sf[idx] * sin(ang);
        }
        if (is_q) {
            ((device float*)sc.q_rope)[(ulong)b * 4096ul + h * 256u + tid] = out_v;
        } else {
            const uint p_idx = pos >> 8;
            const uint t_in = pos & 255u;
            device uchar* kp_raw = (device uchar*)(((device const ulong*)M.state0[b])[p_idx]);
            device uchar* vp_raw = (device uchar*)(((device const ulong*)M.state1[b])[p_idx]);
            const ulong coff = ((ulong)h * 256ul + (ulong)t_in) * 256ul + (ulong)tid;
            const float kv_v = ((device const float*)sc.v_tmp)[(ulong)b * 512ul + h * 256u + tid];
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
            if (lane == 0u) { s_aux[sg] = k_am; sf[sg] = v_am; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint grp = tid >> 6;
            float k_max = max(s_aux[grp * 2u], s_aux[grp * 2u + 1u]);
            float v_max = max(sf[grp * 2u], sf[grp * 2u + 1u]);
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
    } else if (tgid == 18u * B) {
        for (uint b = 0u; b < B; ++b) {
            const uint pos = M.slot_pos[b];
            const bool finalize_blk = (args.tree_mode == 0u) && (((pos + 1u) % Q4_IDX_COMPRESS) == 0u);
            device const ulong* raw_pages = (device const ulong*)M.state2[b];
            device const ulong* blk_pages = (device const ulong*)M.state3[b];
            device half* raw_p = (device half*)raw_pages[pos >> 8];
            const uint t_in = pos & 255u;
            if (tid < 128u) {
                float rk = ((device const float*)sc.idx_qk)[(ulong)b * 640ul + 512u + tid];
                raw_p[(ulong)t_in * 128ul + (ulong)tid] = half(rk);
                if (finalize_blk) {
                    ulong b0 = (ulong)(t_in & ~3u) * 128ul + (ulong)tid;
                    sf[tid] = (float(raw_p[b0]) + float(raw_p[b0 + 128ul]) + float(raw_p[b0 + 256ul]) + rk) * 0.25f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (finalize_blk) {
                float val = (tid < 128u) ? sf[tid] : 0.0f;
                float s_sq = simd_sum(val * val);
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) sf[tid] = sf[tid] * s_aux[0] * L.aux3[tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    uint blk = pos / Q4_IDX_COMPRESS;
                    float blk_pos = float(blk * Q4_IDX_COMPRESS);
                    float ov = sf[tid];
                    if (tid < Q4_ROPE_HALF) {
                        float ang = blk_pos * Q4_ROPE_INV_FREQ[tid];
                        ov = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
                    } else if (tid < Q4_ROTARY_DIM) {
                        uint idx = tid - Q4_ROPE_HALF;
                        float ang = blk_pos * Q4_ROPE_INV_FREQ[idx];
                        ov = sf[tid] * cos(ang) + sf[idx] * sin(ang);
                    }
                    device half* blk_p = (device half*)blk_pages[blk >> 6];
                    blk_p[(ulong)(blk & 63u) * 128ul + (ulong)tid] = half(ov);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint b = 0u; b < B; ++b) {
            const uint pos = M.slot_pos[b];
            if (pos + 1u <= Q4_IDX_TOPK * Q4_IDX_COMPRESS) continue;
            for (uint h = 0u; h < 4u; ++h) {
                float qv = (tid < 128u) ? ((device const float*)sc.idx_qk)[(ulong)b * 640ul + h * 128u + tid] : 0.0f;
                float s_sq = simd_sum(qv * qv);
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_aux[0] = rsqrt(tot / 128.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) sf[tid] = qv * s_aux[0] * L.aux2[tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    float ov = sf[tid];
                    if (tid < Q4_ROPE_HALF) {
                        float ang = float(pos) * Q4_ROPE_INV_FREQ[tid];
                        ov = sf[tid] * cos(ang) - sf[tid + Q4_ROPE_HALF] * sin(ang);
                    } else if (tid < Q4_ROTARY_DIM) {
                        uint idx = tid - Q4_ROPE_HALF;
                        float ang = float(pos) * Q4_ROPE_INV_FREQ[idx];
                        ov = sf[tid] * cos(ang) + sf[idx] * sin(ang);
                    }
                    ((device float*)sc.idx_q_rope)[(ulong)b * 512ul + h * 128u + tid] = ov;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// Grid: ((max_nblk + 7) / 8, B, 1), TG: (256, 1, 1)
kernel void q4s_ms_stage_b_fa_qsa_score(
    device const Qwen4SpecLayerDesc*  layers     [[buffer(0)]],
    device const Qwen4SpecScratch*    sc_ptr     [[buffer(1)]],
    constant Qwen4SpecRunArgs&        args       [[buffer(2)]],
    constant Q4SpecStepArg&           st         [[buffer(3)]],
    device const Qwen4MultiSlotMeta*  slot_metas [[buffer(4)]],
    uint2 tgid                                   [[threadgroup_position_in_grid]],
    uint sg                                      [[simdgroup_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    (void)layers;
    const uint b = tgid.y;
    if (b >= args.B) return;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4MultiSlotMeta& M = slot_metas[st.layer];
    const uint sl = M.slot_pos[b] + 1u;
    if (sl <= Q4_IDX_TOPK * Q4_IDX_COMPRESS) return;
    const uint nb = (sl + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
    const uint blk = tgid.x * 8u + sg;
    if (blk >= nb) return;
    const uint fb = sl / Q4_IDX_COMPRESS;
    float sc_val = 1e30f;
    if (blk < fb) {
        const float idx_scale = rsqrt(128.0f);
        device const ulong* blk_pages = (device const ulong*)M.state3[b];
        device const half* blk_p = (device const half*)blk_pages[blk >> 6];
        float4 kv = float4(((device const half4*)(blk_p + (ulong)(blk & 63u) * 128ul))[lane]);
        float score_sum = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            float4 q4 = ((device const float4*)((device const float*)sc.idx_q_rope + (ulong)b * 512ul + h * 128u))[lane];
            score_sum += max(simd_sum(dot(q4, kv)) * idx_scale, 0.0f);
        }
        sc_val = score_sum;
    }
    if (lane == 0u) ((device float*)sc.qsa_scores)[(ulong)b * (ulong)args.max_blocks + blk] = sc_val;
}

// Grid: (B, 1, 1), TG: (256, 1, 1)
kernel void q4s_ms_stage_b_fa_qsa_topk(
    device const Qwen4SpecLayerDesc*  layers     [[buffer(0)]],
    device const Qwen4SpecScratch*    sc_ptr     [[buffer(1)]],
    constant Qwen4SpecRunArgs&        args       [[buffer(2)]],
    constant Q4SpecStepArg&           st         [[buffer(3)]],
    device const Qwen4MultiSlotMeta*  slot_metas [[buffer(4)]],
    uint tgid                                    [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    (void)layers;
    if (tgid >= args.B) return;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4MultiSlotMeta& M = slot_metas[st.layer];
    const uint b = tgid;
    const uint sl = M.slot_pos[b] + 1u;
    if (sl <= Q4_IDX_TOPK * Q4_IDX_COMPRESS) return;
    threadgroup uint s_radix[272];
    const uint nb = (sl + Q4_IDX_COMPRESS - 1u) / Q4_IDX_COMPRESS;
    device const float* scores = (device const float*)sc.qsa_scores + (ulong)b * (ulong)args.max_blocks;
    device uint* blks = (device uint*)sc.qsa_blocks + (ulong)b * 512ul;
    q4s_radix_topk512_tg(scores, nb, blks, s_radix, tid, sg, lane);
}

// Grid: (16 * B, 1, 1), TG: (256, 1, 1) -> multi-slot Paged KV GQA + Sigmoid Gate!
kernel void q4s_ms_stage_b_fa_attn(
    device const Qwen4SpecLayerDesc*  layers     [[buffer(0)]],
    device const Qwen4SpecScratch*    sc_ptr     [[buffer(1)]],
    constant Qwen4SpecRunArgs&        args       [[buffer(2)]],
    constant Q4SpecStepArg&           st         [[buffer(3)]],
    device const Qwen4MultiSlotMeta*  slot_metas [[buffer(4)]],
    uint tgid                                    [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    (void)layers;
    const uint B = args.B;
    if (tgid >= 16u * B) return;
    device const Qwen4SpecScratch& sc = sc_ptr[0];
    device const Qwen4MultiSlotMeta& M = slot_metas[st.layer];
    threadgroup float sf[2048];
    threadgroup float s_gs[16];

    const uint b = tgid >> 4;
    const uint hq = tgid & 15u;
    const uint hkv = hq >> 3;
    const float scale = 0.0625f;
    const uint seq_len = M.slot_pos[b] + 1u;
    const bool use_qsa = (seq_len > Q4_IDX_TOPK * Q4_IDX_COMPRESS);
    device const ulong* k_pages = (device const ulong*)M.state0[b];
    device const ulong* v_pages = (device const ulong*)M.state1[b];

    device const float4* qp = (device const float4*)((device const float*)sc.q_rope + (ulong)b * 4096ul + hq * 256u + lane * 8u);
    const float4 q0 = qp[0], q1 = qp[1];

    float m_local = -INFINITY, l_local = 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    if (!use_qsa) {
        for (uint t = sg; t < seq_len; t += 8u) {
            const uint p_idx = t >> 8;
            const uint t_in = t & 255u;
            device const uchar* kp_raw = (device const uchar*)k_pages[p_idx];
            device const uchar* vp_raw = (device const uchar*)v_pages[p_idx];
            const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
            const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
            const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
            uchar4 kpk = ((device const uchar4*)kp_raw)[voff];
            uchar4 vpk = ((device const uchar4*)vp_raw)[voff];
            half2 ksm = ((device const half2*)(kp_raw + 65536ul))[soff];
            half2 vsm = ((device const half2*)(vp_raw + 65536ul))[soff];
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
            device const char4* kp = (device const char4*)((device const char*)kp_raw + toff);
            device const char4* vp = (device const char4*)((device const char*)vp_raw + toff);
            const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
            float k_sc = ((device const float*)(kp_raw + 131072ul))[soff];
            float v_sc = ((device const float*)(vp_raw + 131072ul))[soff];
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
            device const half4* kp = (device const half4*)((device const half*)kp_raw + toff);
            device const half4* vp = (device const half4*)((device const half*)vp_raw + toff);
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
        device const uint* blks = (device const uint*)sc.qsa_blocks + (ulong)b * 512ul;
        for (uint bi = sg; bi < Q4_IDX_TOPK; bi += 8u) {
            const uint blk = blks[bi];
            const uint t0 = blk * Q4_IDX_COMPRESS;
            const uint t1 = min(t0 + Q4_IDX_COMPRESS, seq_len);
            for (uint t = t0; t < t1; ++t) {
                const uint p_idx = t >> 8;
                const uint t_in = t & 255u;
                device const uchar* kp_raw = (device const uchar*)k_pages[p_idx];
                device const uchar* vp_raw = (device const uchar*)v_pages[p_idx];
                const ulong toff = ((ulong)hkv * 256ul + (ulong)t_in) * 256ul + (ulong)(lane * 8u);
#if Q4_KV_Q4
                const ulong voff = ((ulong)hkv * 256ul + (ulong)t_in) * 32ul + (ulong)lane;
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 8ul + (ulong)(lane >> 2);
                uchar4 kpk = ((device const uchar4*)kp_raw)[voff];
                uchar4 vpk = ((device const uchar4*)vp_raw)[voff];
                half2 ksm = ((device const half2*)(kp_raw + 65536ul))[soff];
                half2 vsm = ((device const half2*)(vp_raw + 65536ul))[soff];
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
                device const char4* kp = (device const char4*)((device const char*)kp_raw + toff);
                device const char4* vp = (device const char4*)((device const char*)vp_raw + toff);
                const ulong soff = ((ulong)hkv * 256ul + (ulong)t_in) * 4ul + (ulong)(lane >> 3);
                float k_sc = ((device const float*)(kp_raw + 131072ul))[soff];
                float v_sc = ((device const float*)(vp_raw + 131072ul))[soff];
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
                device const half4* kp = (device const half4*)((device const half*)kp_raw + toff);
                device const half4* vp = (device const half4*)((device const half*)vp_raw + toff);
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
    }

    if (lane == 0u) { s_gs[sg] = m_local; s_gs[8u + sg] = l_local; }
    ((threadgroup float4*)(sf + sg * 256u + lane * 8u))[0] = a0;
    ((threadgroup float4*)(sf + sg * 256u + lane * 8u))[1] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_global = -INFINITY;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) { if (s_gs[8u + s] > 0.0f) m_global = max(m_global, s_gs[s]); }
    float l_global = 0.0f, val_sum = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s_gs[8u + s] > 0.0f) {
            float w = exp(s_gs[s] - m_global);
            l_global += s_gs[8u + s] * w;
            val_sum += sf[s * 256u + tid] * w;
        }
    }
    half hv_out = half((val_sum / l_global) * sigmoid_f(((device const float*)sc.qkv)[(ulong)b * 8192ul + hq * 512u + 256u + tid]));
    ((device half*)sc.attn_half)[(ulong)b * 4096ul + hq * 256u + tid] = hv_out;
}
