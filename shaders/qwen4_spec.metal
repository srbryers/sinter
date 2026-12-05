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

// Unpack 8 Q4 words for 1 row ONCE and dot across B=1..5 tokens in TG SRAM (stride = row_stride halves)
inline void acc_8words_1row_b5_h4_tg(
    uint4 wa, uint4 wb,
    threadgroup const half* s_xh,
    uint g_off, uint row_stride, uint B, uint mask,
    thread float (&d)[5]
) {
    d[0] = 0.0f; d[1] = 0.0f; d[2] = 0.0f; d[3] = 0.0f; d[4] = 0.0f;
    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);
    const bool b4 = (B > 4u) && ((mask & 16u) != 0u);

    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * row_stride + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * row_stride + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * row_stride + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * row_stride + g_off);
    threadgroup const half4* xp4 = (threadgroup const half4*)(s_xh + 4u * row_stride + g_off);

    uint ws[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        half4 qa, qb;
        unpack_q4_word_h4(ws[j], qa, qb);
        const uint k0 = j * 2u;
        const uint k1 = k0 + 1u;
        if (b0) d[0] += float(dot(qa, xp0[k0]) + dot(qb, xp0[k1]));
        if (b1) d[1] += float(dot(qa, xp1[k0]) + dot(qb, xp1[k1]));
        if (b2) d[2] += float(dot(qa, xp2[k0]) + dot(qb, xp2[k1]));
        if (b3) d[3] += float(dot(qa, xp3[k0]) + dot(qb, xp3[k1]));
        if (b4) d[4] += float(dot(qa, xp4[k0]) + dot(qb, xp4[k1]));
    }
}

// Unpack 8 Q4 words for 2 rows ONCE and dot across B=1..5 tokens in TG SRAM (stride = 2048 halves)
inline void acc_8words_2rows_b5_h4_tg(
    uint4 w0a, uint4 w0b, uint4 w1a, uint4 w1b,
    threadgroup const half* s_xh,
    uint g_off, uint B, uint mask,
    thread float (&d0)[5], thread float (&d1)[5]
) {
    d0[0] = 0.0f; d0[1] = 0.0f; d0[2] = 0.0f; d0[3] = 0.0f; d0[4] = 0.0f;
    d1[0] = 0.0f; d1[1] = 0.0f; d1[2] = 0.0f; d1[3] = 0.0f; d1[4] = 0.0f;
    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);
    const bool b4 = (B > 4u) && ((mask & 16u) != 0u);

    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g_off);
    threadgroup const half4* xp4 = (threadgroup const half4*)(s_xh + 4u * 2048u + g_off);

    uint ws0[8] = { w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w };
    uint ws1[8] = { w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w };
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        half4 q0a, q0b, q1a, q1b;
        unpack_q4_word_h4(ws0[j], q0a, q0b);
        unpack_q4_word_h4(ws1[j], q1a, q1b);
        const uint k0 = j * 2u;
        const uint k1 = k0 + 1u;
        if (b0) {
            half4 xa = xp0[k0], xb = xp0[k1];
            d0[0] += float(dot(q0a, xa) + dot(q0b, xb));
            d1[0] += float(dot(q1a, xa) + dot(q1b, xb));
        }
        if (b1) {
            half4 xa = xp1[k0], xb = xp1[k1];
            d0[1] += float(dot(q0a, xa) + dot(q0b, xb));
            d1[1] += float(dot(q1a, xa) + dot(q1b, xb));
        }
        if (b2) {
            half4 xa = xp2[k0], xb = xp2[k1];
            d0[2] += float(dot(q0a, xa) + dot(q0b, xb));
            d1[2] += float(dot(q1a, xa) + dot(q1b, xb));
        }
        if (b3) {
            half4 xa = xp3[k0], xb = xp3[k1];
            d0[3] += float(dot(q0a, xa) + dot(q0b, xb));
            d1[3] += float(dot(q1a, xa) + dot(q1b, xb));
        }
        if (b4) {
            half4 xa = xp4[k0], xb = xp4[k1];
            d0[4] += float(dot(q0a, xa) + dot(q0b, xb));
            d1[4] += float(dot(q1a, xa) + dot(q1b, xb));
        }
    }
}

inline void acc_q8_1row_b5_h4_tg(
    device const uchar* gp,
    threadgroup const half* s_xh,
    uint g_off, uint row_stride, uint B, uint mask,
    thread float (&d)[5]
) {
    d[0] = 0.0f; d[1] = 0.0f; d[2] = 0.0f; d[3] = 0.0f; d[4] = 0.0f;
    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);
    const bool b4 = (B > 4u) && ((mask & 16u) != 0u);
    device const uchar4* q = (device const uchar4*)gp;
    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * row_stride + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * row_stride + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * row_stride + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * row_stride + g_off);
    threadgroup const half4* xp4 = (threadgroup const half4*)(s_xh + 4u * row_stride + g_off);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        float4 qv = float4(q[i]);
        if (b0) d[0] += dot(qv, float4(xp0[i]));
        if (b1) d[1] += dot(qv, float4(xp1[i]));
        if (b2) d[2] += dot(qv, float4(xp2[i]));
        if (b3) d[3] += dot(qv, float4(xp3[i]));
        if (b4) d[4] += dot(qv, float4(xp4[i]));
    }
}

inline void acc_q8_2rows_b5_h4_tg(
    device const uchar* gp0,
    device const uchar* gp1,
    threadgroup const half* s_xh,
    uint g_off, uint B, uint mask,
    thread float (&d0)[5], thread float (&d1)[5]
) {
    d0[0] = 0.0f; d0[1] = 0.0f; d0[2] = 0.0f; d0[3] = 0.0f; d0[4] = 0.0f;
    d1[0] = 0.0f; d1[1] = 0.0f; d1[2] = 0.0f; d1[3] = 0.0f; d1[4] = 0.0f;
    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);
    const bool b4 = (B > 4u) && ((mask & 16u) != 0u);
    device const uchar4* q0 = (device const uchar4*)gp0;
    device const uchar4* q1 = (device const uchar4*)gp1;
    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g_off);
    threadgroup const half4* xp4 = (threadgroup const half4*)(s_xh + 4u * 2048u + g_off);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        float4 q0v = float4(q0[i]);
        float4 q1v = float4(q1[i]);
        if (b0) { float4 xv = float4(xp0[i]); d0[0] += dot(q0v, xv); d1[0] += dot(q1v, xv); }
        if (b1) { float4 xv = float4(xp1[i]); d0[1] += dot(q0v, xv); d1[1] += dot(q1v, xv); }
        if (b2) { float4 xv = float4(xp2[i]); d0[2] += dot(q0v, xv); d1[2] += dot(q1v, xv); }
        if (b3) { float4 xv = float4(xp3[i]); d0[3] += dot(q0v, xv); d1[3] += dot(q1v, xv); }
        if (b4) { float4 xv = float4(xp4[i]); d0[4] += dot(q0v, xv); d1[4] += dot(q1v, xv); }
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

struct Qwen4SpecScratch {
    device const uchar* embed_p;
    device const float* final_hc_norm;
    device const uchar* final_hc_down;
    device const uchar* final_hc_up;

    device coherent(device) float* hidden_hc;     // [5, 8192] (preserved post-L39 for MTP!)
    device coherent(device) float* hc_normed;     // [5, 8192]
    device coherent(device) float* hc_down_out;   // [5, 4, 260]
    device coherent(device) float* hc_inject;     // [5, 4]
    device coherent(device) float* x_in;          // [5, 2048]

    device coherent(device) float* ple_emb;       // [5, 2048] (written by CPU before dispatch!)
    device coherent(device) float* ple_key_raw;   // [5, 8192]
    device coherent(device) float* ple_val;       // [5, 2048]
    device coherent(device) float* ple_conv_in;   // [5, 8192] (saved for exact commit!)
    device coherent(device) float* ple_conv_work; // [8192, 9] (scratch copy -> ZERO 72-reg spill!)

    device coherent(device) float* qkv;           // [5, 8192] (FA q_proj)
    device coherent(device) float* z;             // [5, 4096]
    device coherent(device) float* k_tmp;         // [5, 512]
    device coherent(device) float* v_tmp;         // [5, 512]
    device coherent(device) float* idx_qk;        // [5, 640]
    device coherent(device) float* idx_q_rope;    // [5, 512]
    device coherent(device) uint*  qsa_blocks;    // [5, 512]
    device coherent(device) float* qsa_scores;    // [5, max_blocks]
    device coherent(device) float* q_rope;        // [5, 4096]
    device coherent(device) float* head_out;      // [5, 4096]
    device coherent(device) float* head_sq4;      // [5, 64]
    device coherent(device) half*  attn_half;     // [5, 4096]
    device coherent(device) float* attn_gsum;     // [5, 64]
    device coherent(device) float* o_tmp;         // [5, 2048]

    device coherent(device) float* router_logits; // [5, 256]
    device coherent(device) float* shared_logit;  // [5]
    device coherent(device) half*  inter;         // [5, 9, 512]
    device coherent(device) float* down_tmp;      // [5, 9, 2048]

    device coherent(device) half*  final_half;    // [5, 2048]
    device coherent(device) float* final_gsum;    // [5, 32]

    // Replay buffers for 1-dispatch exact DeltaNet commit across all 30 linear layers!
    device coherent(device) float* replay_qkv;    // [30, 5, 8192]
    device coherent(device) float* replay_ab;     // [30, 5, 64] (0..31 = a, 32..63 = b)
};

struct Qwen4SpecRunArgs {
    uint  tokens[5];
    uint  B;
    uint  pos0;
    uint  max_seq;
    uint  num_layers;
    float eps;
    uint  max_blocks;
    uint  stage_mask; // bit 0=PLE, 1=HC, 2=A, 3=B, 4=C, 5=D+E, 6=F, 7=G, 8=H (0x1FF=all)
    uint  cd_mask;    // bit b: apply LoopCD-Hidden on slot b (thinking-only gate)
    uint  tree_mode;  // 0 = linear, 1 = RootSplit [0->{1->2,3}], 2 = Depth1Split [0->1->{2,3}]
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
struct Qwen4MultiSlotMeta {
    ulong state0[4];    // dn_conv (linear) or kv_k (full attn)
    ulong state1[4];    // dn_rec  (linear) or kv_v (full attn)
    ulong state2[4];    // ple_conv_state (PLE layer) or idx_raw_k (full attn)
    ulong state3[4];    // idx_blk_k (full attn)
    uint  slot_pos[4];  // current pos for each active sequence b=0..B-1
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

    // 20,480 B half buffer (fits B=5 x K=2048 in 1 shot!) + 640 B gsum + aux
    threadgroup half  s_xh[5 * 2048];
    threadgroup float s_gs[5 * 32];
    threadgroup float s_aux[48];     // [0..39] = 5 tokens x 8 SGs partials, [40..44] = 5 inv_rms (ZERO race!)
    threadgroup uint  s_uexp[42];    // up to 5 * 8 + 1 = 41 unique experts
    threadgroup uint  s_umask[42];   // 5-bit active token mask per unique expert
    threadgroup uint  s_uslots[42];  // 4-bit slot per token: (slot_b << (b*4))
    threadgroup float s_top_w[5 * 9];
    threadgroup uint  s_num_u;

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
                            float acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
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
            // PLE-1: Load sc.ple_emb[0..B, 2048] -> s_xh + s_gs -> key_proj(8192) + val_proj(2048) ONCE!
            {
                const uint g = tid >> 3;
                const uint sub = tid & 7u;
                const uint off = g * 64u + sub * 8u;
                for (uint b = 0u; b < B; ++b) {
                    device const coherent(device) float4* ep = (device const coherent(device) float4*)(sc.ple_emb + (ulong)b * 2048ul + off);
                    half4 h0 = half4(ep[0]), h1 = half4(ep[1]);
                    ((threadgroup half4*)(s_xh + b * 2048u + off))[0] = h0;
                    ((threadgroup half4*)(s_xh + b * 2048u + off))[1] = h1;
                    float4 s4 = float4(h0) + float4(h1);
                    float gp = (s4.x + s4.y) + (s4.z + s4.w);
                    gp += simd_shuffle_xor(gp, 1);
                    gp += simd_shuffle_xor(gp, 2);
                    gp += simd_shuffle_xor(gp, 4);
                    if (sub == 0u) s_gs[b * 32u + g] = gp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const uint g = lane;
                const uint g_off = g * 64u;
                const uint w_off = 128u + g * Q4_NE_WS;
                for (uint pair = global_sg; pair < 5120u; pair += total_sgs) {
                    const uint flat = pair * 2u;
                    const bool is_k = (flat < 8192u);
                    device const uchar* p_base = is_k ? L.ple_key_p : L.ple_val_p;
                    device coherent(device) float* y_ptr = is_k ? sc.ple_key_raw : sc.ple_val;
                    const uint row0 = is_k ? flat : (flat - 8192u);
                    const ulong y_stride = is_k ? 8192ul : 2048ul;

                    device const uchar* p0 = p_base + (ulong)row0 * (32ul * Q4_NE_GB);
                    device const uchar* p1 = p0 + (32ul * Q4_NE_GB);
                    bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                    bfloat2 sb1 = ((device const bfloat2*)p1)[g];

                    float d0[5], d1[5];
#if Q4_NE_BITS == 8u
                    acc_q8_2rows_b5_h4_tg(p0 + w_off, p1 + w_off, s_xh, g_off, B, full_mask, d0, d1);
#else
                    uint4 w0a = *(device const uint4*)(p0 + w_off);
                    uint4 w1a = *(device const uint4*)(p1 + w_off);
                    uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                    uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                    acc_8words_2rows_b5_h4_tg(w0a, w0b, w1a, w1b, s_xh, g_off, B, full_mask, d0, d1);
#endif
                    #pragma unroll
                    for (uint b = 0u; b < 5u; ++b) {
                        if (b < B) {
                            const float sx = s_gs[b * 32u + g];
                            float o0 = simd_sum(fma(float(sb0.x), d0[b], float(sb0.y) * sx));
                            float o1 = simd_sum(fma(float(sb1.x), d1[b], float(sb1.y) * sx));
                            if (lane == 0u) {
                                y_ptr[(ulong)b * y_stride + row0]      = o0;
                                y_ptr[(ulong)b * y_stride + row0 + 1u] = o1;
                            }
                        }
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // PLE-2: 4 TGs (spec) OR B*4 TGs (multi-slot in-place)
            if constexpr (MULTI_SLOT) {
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

            // 1. Batched stream-local RMSNorm for ALL B tokens in 2 barriers total (0 extra registers — re-reads L1-hot hidden_hc!)
            {
                const uint g = tid >> 3;
                const uint sub = tid & 7u;
                const uint off = g * 64u + sub * 8u;
                const uint wbase = my_stream * 2048u + off;

                for (uint b = 0u; b < B; ++b) {
                    const ulong base = (ulong)b * 8192ul + (ulong)wbase;
                    device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden_hc + base);
                    float4 v0 = xp[0], v1 = xp[1];
                    float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
                    if (lane == 0u) s_aux[b * 8u + sg] = s_sq;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < B) {
                    float tot = simd_sum((lane < 8u) ? s_aux[sg * 8u + lane] : 0.0f);
                    if (lane == 0u) s_aux[40u + sg] = rsqrt(tot / 2048.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                device const float4* wp = (device const float4*)(hc_norm + wbase);
                float4 w0 = wp[0], w1 = wp[1];
                for (uint b = 0u; b < B; ++b) {
                    const float inv_rms = s_aux[40u + b];
                    const ulong base = (ulong)b * 8192ul + (ulong)wbase;
                    device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden_hc + base);
                    float4 n0 = xp[0] * inv_rms * w0;
                    float4 n1 = xp[1] * inv_rms * w1;
                    if (stream_tg == 0u) {
                        ((device coherent(device) float4*)(sc.hc_normed + base))[0] = n0;
                        ((device coherent(device) float4*)(sc.hc_normed + base))[1] = n1;
                    }
                    half4 h0 = half4(n0), h1 = half4(n1);
                    ((threadgroup half4*)(s_xh + b * 2048u + off))[0] = h0;
                    ((threadgroup half4*)(s_xh + b * 2048u + off))[1] = h1;
                    float4 s4 = float4(h0) + float4(h1);
                    float gp = (s4.x + s4.y) + (s4.z + s4.w);
                    gp += simd_shuffle_xor(gp, 1);
                    gp += simd_shuffle_xor(gp, 2);
                    gp += simd_shuffle_xor(gp, 4);
                    if (sub == 0u) s_gs[b * 32u + g] = gp;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // 2. Stream-parallel half-warp hc_down [out_rows, 8192] reading weights ONCE across all B tokens!
            {
                const uint my_hw = (stream_tg * 8u + sg) * 2u + half_warp;
                const uint my_total_hws = (stream_tgs * 8u) * 2u;

                for (uint row = my_hw; row < out_rows; row += my_total_hws) {
                    device const uchar* p = hc_down_p + (ulong)row * (128ul * Q4_NE_GB);
                    float acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                    #pragma unroll
                    for (uint pass = 0u; pass < 2u; ++pass) {
                        const uint g_local = pass * 16u + hlane;
                        const uint g_global = my_stream * 32u + g_local;
                        const uint w_off = 512u + g_global * Q4_NE_WS;
                        bfloat2 sb = ((device const bfloat2*)p)[g_global];
                        float d[5];
#if Q4_NE_BITS == 8u
                        acc_q8_1row_b5_h4_tg(p + w_off, s_xh, g_local * 64u, 2048u, B, full_mask, d);
#else
                        uint4 wa = *(device const uint4*)(p + w_off);
                        uint4 wb = *(device const uint4*)(p + w_off + 16u);
                        acc_8words_1row_b5_h4_tg(wa, wb, s_xh, g_local * 64u, 2048u, B, full_mask, d);
#endif
                        #pragma unroll
                        for (uint b = 0u; b < 5u; ++b) {
                            if (b < B) acc[b] += fma(float(sb.x), d[b], float(sb.y) * s_gs[b * 32u + g_local]);
                        }
                    }
                    #pragma unroll
                    for (uint b = 0u; b < 5u; ++b) {
                        if (b < B) {
                            float v = acc[b];
                            v += simd_shuffle_xor(v, 8);
                            v += simd_shuffle_xor(v, 4);
                            v += simd_shuffle_xor(v, 2);
                            v += simd_shuffle_xor(v, 1);
                            if (hlane == 0u) sc.hc_down_out[((ulong)b * 4ul + my_stream) * 260ul + row] = v;
                        }
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // 3. Batched silu + hc_inject (2 barriers total instead of 2*B=10!) -> fused hc_up [8192, 256]
            {
                for (uint b = 0u; b < B; ++b) {
                    const ulong db = (ulong)b * 1040ul;
                    float d_tot = sc.hc_down_out[db + tid]
                                + sc.hc_down_out[db + 260u + tid]
                                + sc.hc_down_out[db + 520u + tid]
                                + sc.hc_down_out[db + 780u + tid];
                    half hv = half(silu_f(d_tot * 0.25f));
                    s_xh[b * 256u + tid] = hv;
                    float s32 = simd_sum(float(hv));
                    if (lane == 0u) s_aux[b * 8u + sg] = s32;
                    if (out_rows == 260u && tgid == 0u && tid < 4u) {
                        float inj_raw = sc.hc_down_out[db + 256u + tid]
                                      + sc.hc_down_out[db + 260u + 256u + tid]
                                      + sc.hc_down_out[db + 520u + 256u + tid]
                                      + sc.hc_down_out[db + 780u + 256u + tid];
                        sc.hc_inject[b * 4u + tid] = 2.0f * sigmoid_f(inj_raw * 0.25f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < B * 4u) {
                    const uint b = tid >> 2;
                    const uint g4 = tid & 3u;
                    s_gs[tid] = s_aux[b * 8u + g4 * 2u] + s_aux[b * 8u + g4 * 2u + 1u];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint sub = lane >> 2;
                const uint g = lane & 3u;
                const uint w_off = 16u + g * Q4_NE_WS;

                for (uint j_base = global_sg * 8u; j_base < 2048u; j_base += total_sgs * 8u) {
                    const uint j = j_base + sub;
                    float mixed_acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const uint row = s * 2048u + j;
                        device const uchar* p = hc_up_p + (ulong)row * (4ul * Q4_NE_GB);
                        bfloat2 sb = ((device const bfloat2*)p)[g];
                        float d[5];
#if Q4_NE_BITS == 8u
                        acc_q8_1row_b5_h4_tg(p + w_off, s_xh, g * 64u, 256u, B, full_mask, d);
#else
                        uint4 wa = *(device const uint4*)(p + w_off);
                        uint4 wb = *(device const uint4*)(p + w_off + 16u);
                        acc_8words_1row_b5_h4_tg(wa, wb, s_xh, g * 64u, 256u, B, full_mask, d);
#endif
                        #pragma unroll
                        for (uint b = 0u; b < 5u; ++b) {
                            if (b < B) {
                                float v = fma(float(sb.x), d[b], float(sb.y) * s_gs[b * 4u + g]);
                                v += simd_shuffle_xor(v, 2);
                                v += simd_shuffle_xor(v, 1);
                                if (g == 0u) mixed_acc[b] += sigmoid_f(v) * sc.hc_normed[(ulong)b * 8192ul + row];
                            }
                        }
                    }
                    if (g == 0u) {
                        #pragma unroll
                        for (uint b = 0u; b < 5u; ++b) {
                            if (b < B) sc.x_in[(ulong)b * 2048ul + j] = mixed_acc[b] * 0.25f;
                        }
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        if (is_final) break;

        if (!is_mlp) {
            device coherent(device) float* dn_qkv_base = sc.replay_qkv + (ulong)L.linear_idx * (5ul * 8192ul);
            device coherent(device) float* dn_ab_base  = sc.replay_ab  + (ulong)L.linear_idx * (5ul * 64ul);

            // ----------------------------------------------------------------
            // STAGE A: Load sc.x_in[0..B, 2048] -> s_xh + Fused Input Projections ONCE!
            // ----------------------------------------------------------------
            if ((args.stage_mask & 4u) != 0u) {
            {
                const uint g = tid >> 3;
                const uint sub = tid & 7u;
                const uint off = g * 64u + sub * 8u;
                for (uint b = 0u; b < B; ++b) {
                    device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + (ulong)b * 2048ul + off);
                    half4 h0 = half4(xp[0]), h1 = half4(xp[1]);
                    ((threadgroup half4*)(s_xh + b * 2048u + off))[0] = h0;
                    ((threadgroup half4*)(s_xh + b * 2048u + off))[1] = h1;
                    float4 s4 = float4(h0) + float4(h1);
                    float gp = (s4.x + s4.y) + (s4.z + s4.w);
                    gp += simd_shuffle_xor(gp, 1);
                    gp += simd_shuffle_xor(gp, 2);
                    gp += simd_shuffle_xor(gp, 4);
                    if (sub == 0u) s_gs[b * 32u + g] = gp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const uint g = lane;
                const uint g_off = g * 64u;
                const uint w_off = 128u + g * Q4_NE_WS;
                const uint total_pairs = L.is_linear ? 6144u : 4928u;

                for (uint pair = global_sg; pair < total_pairs; pair += total_sgs) {
                    const uint flat = pair * 2u;
                    device const uchar* p_base;
                    device coherent(device) float* y_ptr;
                    uint row0;
                    ulong y_stride;

                    if (L.is_linear) {
                        if (flat < 8192u) { p_base = L.in0_p; y_ptr = dn_qkv_base; row0 = flat;         y_stride = 8192ul; }
                        else              { p_base = L.in1_p; y_ptr = sc.z;        row0 = flat - 8192u; y_stride = 4096ul; }
                    } else {
                        if (flat < 8192u)      { p_base = L.in0_p; y_ptr = sc.qkv;    row0 = flat;         y_stride = 8192ul; }
                        else if (flat < 8704u) { p_base = L.in1_p; y_ptr = sc.k_tmp;  row0 = flat - 8192u; y_stride = 512ul;  }
                        else if (flat < 9216u) { p_base = L.in2_p; y_ptr = sc.v_tmp;  row0 = flat - 8704u; y_stride = 512ul;  }
                        else                   { p_base = L.in3_p; y_ptr = sc.idx_qk; row0 = flat - 9216u; y_stride = 640ul;  }
                    }

                    device const uchar* p0 = p_base + (ulong)row0 * (32ul * Q4_NE_GB);
                    device const uchar* p1 = p0 + (32ul * Q4_NE_GB);
                    bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                    bfloat2 sb1 = ((device const bfloat2*)p1)[g];

                    float d0[5], d1[5];
#if Q4_NE_BITS == 8u
                    acc_q8_2rows_b5_h4_tg(p0 + w_off, p1 + w_off, s_xh, g_off, B, full_mask, d0, d1);
#else
                    uint4 w0a = *(device const uint4*)(p0 + w_off);
                    uint4 w1a = *(device const uint4*)(p1 + w_off);
                    uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                    uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                    acc_8words_2rows_b5_h4_tg(w0a, w0b, w1a, w1b, s_xh, g_off, B, full_mask, d0, d1);
#endif
                    #pragma unroll
                    for (uint b = 0u; b < 5u; ++b) {
                        if (b < B) {
                            const float sx = s_gs[b * 32u + g];
                            float o0 = simd_sum(fma(float(sb0.x), d0[b], float(sb0.y) * sx));
                            float o1 = simd_sum(fma(float(sb1.x), d1[b], float(sb1.y) * sx));
                            if (lane == 0u) {
                                y_ptr[(ulong)b * y_stride + row0]      = o0;
                                y_ptr[(ulong)b * y_stride + row0 + 1u] = o1;
                            }
                        }
                    }
                }

                // Coalesced FP16 in_proj_a (32) + in_proj_b (32) reading weight ONCE across all B tokens!
                if (L.is_linear) {
                    for (uint r = global_sg; r < 64u; r += total_sgs) {
                        const bool is_b = (r >= 32u);
                        const uint row = is_b ? (r - 32u) : r;
                        device const half4* wp = (device const half4*)((is_b ? L.in3_p : L.in2_p) + (ulong)row * 4096ul);
                        float acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                        for (uint j = lane; j < 512u; j += 32u) {
                            half4 wv = wp[j];
                            #pragma unroll
                            for (uint b = 0u; b < 5u; ++b) {
                                if (b < B) {
                                    half4 xv = ((threadgroup const half4*)(s_xh + b * 2048u))[j];
                                    acc[b] += float(dot(wv, xv));
                                }
                            }
                        }
                        #pragma unroll
                        for (uint b = 0u; b < 5u; ++b) {
                            if (b < B) {
                                float res = simd_sum(acc[b]);
                                if (lane == 0u) dn_ab_base[(ulong)b * 64ul + r] = res;
                            }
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
                device coherent(device) half* idx_raw_k_0 = (device coherent(device) half*)L.state2;
                device coherent(device) half* idx_blk_k_0 = (device coherent(device) half*)L.state3;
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
                    const uint rope_pos  = MULTI_SLOT ? cache_pos : (args.pos0 + q4_tree_pos_off(args.tree_mode, b));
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
                        const ulong coff = ((ulong)h * (ulong)args.max_seq + (ulong)cache_pos) * 256ul + (ulong)tid;
                        k_cache[coff] = half(out_v);
                        v_cache[coff] = half(sc.v_tmp[(ulong)b * 512ul + h * 256u + tid]);
                    }
                } else if (work == 18u * B) {
                    // Sequential QSA idx_raw_k + idx_blk_k update for b=0..B-1 (in tree_mode != 0, idx_blk_k is finalized on commit!)
                    for (uint b = 0u; b < B; ++b) {
                        const uint pos = MULTI_SLOT ? slot_metas[layer].slot_pos[b] : (args.pos0 + b);
                        const bool finalize_blk = (MULTI_SLOT || args.tree_mode == 0u) && (((pos + 1u) % Q4_IDX_COMPRESS) == 0u);
                        device coherent(device) half* idx_raw_k = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state2[b] : idx_raw_k_0;
                        device coherent(device) half* idx_blk_k = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state3[b] : idx_blk_k_0;
                        if (tid < 128u) {
                            float rk = sc.idx_qk[(ulong)b * 640ul + 512u + tid];
                            idx_raw_k[(ulong)pos * 128ul + (ulong)tid] = half(rk);
                            if (finalize_blk) {
                                uint blk = pos / Q4_IDX_COMPRESS;
                                ulong b0 = (ulong)(blk * Q4_IDX_COMPRESS) * 128ul + (ulong)tid;
                                sf[tid] = (float(idx_raw_k[b0])
                                         + float(idx_raw_k[b0 + 128ul])
                                         + float(idx_raw_k[b0 + 256ul])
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
                                idx_blk_k[(ulong)blk * 128ul + (ulong)tid] = half(ov);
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
                                    device const coherent(device) half* ib = MULTI_SLOT ? (device const coherent(device) half*)slot_metas[layer].state3[b] : idx_blk_k_0;
                                    float4 kv = float4(((device const coherent(device) half4*)(ib + (ulong)blk * 128ul))[lane]);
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
                            for (uint k = 0u; k < Q4_IDX_TOPK; ++k) {
                                float bv = -INFINITY; uint bi = 0u;
                                for (uint x = tid; x < nb; x += 256u) {
                                    float v = scores[x];
                                    if (v > bv || (v == bv && x < bi)) { bv = v; bi = x; }
                                }
                                for (uint off = 16u; off > 0u; off >>= 1) {
                                    float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);
                                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                                }
                                if (lane == 0u) { sf[sg] = bv; ((threadgroup uint*)(sf + 8))[sg] = bi; }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                if (sg == 0u) {
                                    float tv = (lane < 8u) ? sf[lane] : -INFINITY;
                                    uint ti = (lane < 8u) ? ((threadgroup uint*)(sf + 8))[lane] : 0u;
                                    for (uint off = 4u; off > 0u; off >>= 1) {
                                        float ov = simd_shuffle_xor(tv, off); uint oi = simd_shuffle_xor(ti, off);
                                        if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
                                    }
                                    if (lane == 0u) { blks[k] = ti; scores[ti] = -INFINITY; }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }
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
                    const uint tmask = (!MULTI_SLOT && args.tree_mode != 0u) ? q4_tree_mask(args.tree_mode, b) : 0x1Fu;
                    const bool is_tree = (!MULTI_SLOT && args.tree_mode != 0u);
                    const bool use_qsa = (seq_len > Q4_IDX_TOPK * Q4_IDX_COMPRESS);
                    device coherent(device) half* k_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state0[b] : k_cache_0;
                    device coherent(device) half* v_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state1[b] : v_cache_0;

                    device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.q_rope + (ulong)b * 4096ul + hq * 256u + lane * 8u);
                    const float4 q0 = qp[0], q1 = qp[1];

                    float m_local = -INFINITY, l_local = 0.0f;
                    float4 a0 = float4(0.0f), a1 = float4(0.0f);
                    const ulong kv_base = (ulong)hkv * (ulong)args.max_seq * 256ul;

                    if (!use_qsa) {
                        for (uint t = sg; t < seq_len; t += 8u) {
                            if (is_tree && t >= args.pos0 && ((tmask >> (t - args.pos0)) & 1u) == 0u) continue;
                            const ulong toff = kv_base + (ulong)t * 256ul + (ulong)(lane * 8u);
                            device const coherent(device) half4* kp = (device const coherent(device) half4*)(k_cache + toff);
                            device const coherent(device) half4* vp = (device const coherent(device) half4*)(v_cache + toff);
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
                        device const coherent(device) uint* blks = sc.qsa_blocks + (ulong)b * 512ul;
                        for (uint bi = sg; bi < Q4_IDX_TOPK; bi += 8u) {
                            const uint blk = blks[bi];
                            const uint t0 = blk * Q4_IDX_COMPRESS;
                            const uint t1 = min(t0 + Q4_IDX_COMPRESS, seq_len);
                            for (uint t = t0; t < t1; ++t) {
                                if (is_tree && t >= args.pos0 && ((tmask >> (t - args.pos0)) & 1u) == 0u) continue;
                                const ulong toff = kv_base + (ulong)t * 256ul + (ulong)(lane * 8u);
                                device const coherent(device) half4* kp = (device const coherent(device) half4*)(k_cache + toff);
                                device const coherent(device) half4* vp = (device const coherent(device) half4*)(v_cache + toff);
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
            // STAGE C: out_proj [2048, 4096] in 2 K-halves (20 KB TG SRAM, ZERO extra grid_barrier!)
            // ----------------------------------------------------------------
            if ((args.stage_mask & 16u) != 0u) {
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint k_base = kh * 2048u;
                const uint g_base = kh * 32u;
                if (L.is_linear) {
                    const uint g = tid >> 3;
                    const uint sub = tid & 7u;
                    const uint off = g * 64u + sub * 8u;
                    const uint hv_base = (k_base + off) >> 7;
                    for (uint b = 0u; b < B; ++b) {
                        float sq_tot = sc.head_sq4[b * 64u + hv_base * 2u] + sc.head_sq4[b * 64u + hv_base * 2u + 1u];
                        float inv_r = rsqrt(sq_tot / 128.0f + args.eps);
                        device const coherent(device) float4* hp = (device const coherent(device) float4*)(sc.head_out + (ulong)b * 4096ul + k_base + off);
                        half4 h0 = half4(hp[0] * inv_r);
                        half4 h1 = half4(hp[1] * inv_r);
                        ((threadgroup half4*)(s_xh + b * 2048u + off))[0] = h0;
                        ((threadgroup half4*)(s_xh + b * 2048u + off))[1] = h1;
                        float4 s4 = float4(h0) + float4(h1);
                        float gp = (s4.x + s4.y) + (s4.z + s4.w);
                        gp += simd_shuffle_xor(gp, 1);
                        gp += simd_shuffle_xor(gp, 2);
                        gp += simd_shuffle_xor(gp, 4);
                        if (sub == 0u) s_gs[b * 32u + g] = gp;
                    }
                } else {
                    for (uint b = 0u; b < B; ++b) {
                        threadgroup half4* dst = (threadgroup half4*)(s_xh + b * 2048u);
                        device const coherent(device) half4* src = (device const coherent(device) half4*)(sc.attn_half + (ulong)b * 4096ul + k_base);
                        dst[tid] = src[tid];
                        dst[tid + 256u] = src[tid + 256u];
                        if (tid < 32u) s_gs[b * 32u + tid] = sc.attn_gsum[(ulong)b * 64ul + g_base + tid];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint g_local = lane;
                const uint g_global = g_base + g_local;
                const uint w_off = 256u + g_global * Q4_NE_WS;

                for (uint row0 = global_sg * 2u; row0 < 2048u; row0 += total_sgs * 2u) {
                    device const uchar* p0 = L.out_p + (ulong)row0 * (64ul * Q4_NE_GB);
                    device const uchar* p1 = p0 + (64ul * Q4_NE_GB);
                    bfloat2 sb0 = ((device const bfloat2*)p0)[g_global];
                    bfloat2 sb1 = ((device const bfloat2*)p1)[g_global];

                    float d0[5], d1[5];
#if Q4_NE_BITS == 8u
                    acc_q8_2rows_b5_h4_tg(p0 + w_off, p1 + w_off, s_xh, g_local * 64u, B, full_mask, d0, d1);
#else
                    uint4 w0a = *(device const uint4*)(p0 + w_off);
                    uint4 w1a = *(device const uint4*)(p1 + w_off);
                    uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                    uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                    acc_8words_2rows_b5_h4_tg(w0a, w0b, w1a, w1b, s_xh, g_local * 64u, B, full_mask, d0, d1);
#endif
                    #pragma unroll
                    for (uint b = 0u; b < 5u; ++b) {
                        if (b < B) {
                            const float sx = s_gs[b * 32u + g_local];
                            float o0 = simd_sum(fma(float(sb0.x), d0[b], float(sb0.y) * sx));
                            float o1 = simd_sum(fma(float(sb1.x), d1[b], float(sb1.y) * sx));
                            if (lane == 0u) {
                                if (kh == 0u) {
                                    sc.o_tmp[(ulong)b * 2048ul + row0]      = o0;
                                    sc.o_tmp[(ulong)b * 2048ul + row0 + 1u] = o1;
                                } else {
                                    float t0 = sc.o_tmp[(ulong)b * 2048ul + row0]      + o0;
                                    float t1 = sc.o_tmp[(ulong)b * 2048ul + row0 + 1u] + o1;
                                    const float inj0 = sc.hc_inject[b * 4u + 0u];
                                    const float inj1 = sc.hc_inject[b * 4u + 1u];
                                    const float inj2 = sc.hc_inject[b * 4u + 2u];
                                    const float inj3 = sc.hc_inject[b * 4u + 3u];
                                    const ulong hb = (ulong)b * 8192ul;
                                    sc.hidden_hc[hb + 0u * 2048u + row0]      += t0 * inj0;
                                    sc.hidden_hc[hb + 1u * 2048u + row0]      += t0 * inj1;
                                    sc.hidden_hc[hb + 2u * 2048u + row0]      += t0 * inj2;
                                    sc.hidden_hc[hb + 3u * 2048u + row0]      += t0 * inj3;
                                    sc.hidden_hc[hb + 0u * 2048u + row0 + 1u] += t1 * inj0;
                                    sc.hidden_hc[hb + 1u * 2048u + row0 + 1u] += t1 * inj1;
                                    sc.hidden_hc[hb + 2u * 2048u + row0 + 1u] += t1 * inj2;
                                    sc.hidden_hc[hb + 3u * 2048u + row0 + 1u] += t1 * inj3;
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
            }
        } else {
            // ----------------------------------------------------------------
            // STAGE D+E: Coalesced FP16 257-Row Router ONCE across all B + Exact Top-8 + Expert Deduplication!
            // ----------------------------------------------------------------
            if ((args.stage_mask & 32u) != 0u) {
            {
                const uint g = tid >> 3;
                const uint sub = tid & 7u;
                const uint off = g * 64u + sub * 8u;
                for (uint b = 0u; b < B; ++b) {
                    device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.x_in + (ulong)b * 2048ul + off);
                    half4 h0 = half4(xp[0]), h1 = half4(xp[1]);
                    ((threadgroup half4*)(s_xh + b * 2048u + off))[0] = h0;
                    ((threadgroup half4*)(s_xh + b * 2048u + off))[1] = h1;
                    float4 s4 = float4(h0) + float4(h1);
                    float gp = (s4.x + s4.y) + (s4.z + s4.w);
                    gp += simd_shuffle_xor(gp, 1);
                    gp += simd_shuffle_xor(gp, 2);
                    gp += simd_shuffle_xor(gp, 4);
                    if (sub == 0u) s_gs[b * 32u + g] = gp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint row = sg * num_tgs + tgid; row < 257u; row += total_sgs) {
                device const half4* rp = (device const half4*)(L.router_fp16 + (ulong)row * 2048ul);
                float acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                for (uint j = lane; j < 512u; j += 32u) {
                    half4 wv = rp[j];
                    #pragma unroll
                    for (uint b = 0u; b < 5u; ++b) {
                        if (b < B) {
                            half4 xv = ((threadgroup const half4*)(s_xh + b * 2048u))[j];
                            acc[b] += float(dot(wv, xv));
                        }
                    }
                }
                #pragma unroll
                for (uint b = 0u; b < 5u; ++b) {
                    if (b < B) {
                        float res = simd_sum(acc[b]);
                        if (lane == 0u) {
                            if (row == 256u) sc.shared_logit[b] = res;
                            else             sc.router_logits[(ulong)b * 256ul + row] = res;
                        }
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // Stage E: Zero-Register-Spill Exact Top-8 Softmax per token + Unique Expert Deduplication!
            {
                threadgroup float cand_v[64];
                threadgroup uint  cand_i[64];
                threadgroup uint* top_ids_local = (threadgroup uint*)s_aux; // 40 uints (reuses s_aux!)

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
                    s_uslots[nu] = 0x88888u;
                    s_num_u = nu;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            }

            // STAGE F: Deduplicated MoE Gate+Up + SwiGLU (each unique expert read ONCE!)
            if ((args.stage_mask & 64u) != 0u) {
            {
                const uint g = lane;
                const uint g_off = g * 64u;
                const uint total_u = s_num_u + 1u;
                const uint total_rows = total_u * 512u;

                for (uint flat = global_sg; flat < total_rows; flat += total_sgs) {
                    const uint u = flat >> 9;
                    const uint row = flat & 511u;
                    const uint e = s_uexp[u];
                    const bool is_shared = (e == 256u);
                    const uint mask = s_umask[u];
                    const uint slots_p = s_uslots[u];
                    const ulong erow = is_shared ? (ulong)row : ((ulong)e * 512ul + (ulong)row);

                    bfloat2 gsb, usb;
                    float gd[5], ud[5];
                    if (is_shared) {
                        const uint w_off = 128u + g * Q4_NE_WS;
                        device const uchar* pg = L.sh_gate_up_p + erow * (64ul * Q4_NE_GB);
                        device const uchar* pu = pg + (32ul * Q4_NE_GB);
                        gsb = ((device const bfloat2*)pg)[g];
                        usb = ((device const bfloat2*)pu)[g];
#if Q4_NE_BITS == 8u
                        acc_q8_2rows_b5_h4_tg(pg + w_off, pu + w_off, s_xh, g_off, B, mask, gd, ud);
#else
                        uint4 gwa = *(device const uint4*)(pg + w_off);
                        uint4 uwa = *(device const uint4*)(pu + w_off);
                        uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                        uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
                        acc_8words_2rows_b5_h4_tg(gwa, gwb, uwa, uwb, s_xh, g_off, B, mask, gd, ud);
#endif
                    } else {
                        const uint w_off = 128u + g * Q4_EGU_WS;
                        device const uchar* pg = L.sw_gate_up_p + erow * (64ul * Q4_EGU_GB);
                        device const uchar* pu = pg + (32ul * Q4_EGU_GB);
                        gsb = ((device const bfloat2*)pg)[g];
                        usb = ((device const bfloat2*)pu)[g];
#if Q4_EGU_BITS == 8u
                        acc_q8_2rows_b5_h4_tg(pg + w_off, pu + w_off, s_xh, g_off, B, mask, gd, ud);
#else
                        uint4 gwa = *(device const uint4*)(pg + w_off);
                        uint4 uwa = *(device const uint4*)(pu + w_off);
                        uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                        uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
                        acc_8words_2rows_b5_h4_tg(gwa, gwb, uwa, uwb, s_xh, g_off, B, mask, gd, ud);
#endif
                    }
                    #pragma unroll
                    for (uint b = 0u; b < 5u; ++b) {
                        if (b < B && (mask & (1u << b)) != 0u) {
                            const float sx = s_gs[b * 32u + g];
                            float g0 = simd_sum(fma(float(gsb.x), gd[b], float(gsb.y) * sx));
                            float u0 = simd_sum(fma(float(usb.x), ud[b], float(usb.y) * sx));
                            if (lane == 0u) {
                                const uint ks = (slots_p >> (b * 4u)) & 0xFu;
                                sc.inter[((ulong)b * 9ul + ks) * 512ul + row] = half(silu_f(g0) * u0);
                            }
                        }
                    }
                }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
            }

            // STAGE G: Expert-Cooperative TG-SRAM MoE Down (100% TG-SRAM s_inter, ZERO DRAM inner reads!)
            if ((args.stage_mask & 128u) != 0u) {
            {
                threadgroup float* s_inter = (threadgroup float*)s_xh;       // [5, 512] = 10 KB!
                threadgroup float* s_igsum = s_inter + 5u * 512u;            // [5, 8]   = 160 B!
                const uint total_u = s_num_u + 1u;
                const uint total_chunks = total_u * 16u;                     // 16 chunks of 128 rows = 2048 rows!
                const uint g_down = lane & 7u;                               // 0..7
                const uint row_sub = lane >> 3;                              // 0..3 (4 rows/SG!)

                for (uint chunk = tgid; chunk < total_chunks; chunk += num_tgs) {
                    const uint u = chunk >> 4;
                    const uint blk = chunk & 15u;
                    const uint eid = s_uexp[u];
                    const uint mask = s_umask[u];
                    const uint slots_p = s_uslots[u];
                    const bool is_sh = (eid == 256u);

                    for (uint b = 0u; b < B; ++b) {
                        if ((mask & (1u << b)) == 0u) continue;
                        const uint ks = (slots_p >> (b * 4u)) & 0xFu;
                        if (tid < 128u) {
                            const uint g8 = tid >> 4;
                            const uint sub16 = tid & 15u;
                            device const coherent(device) half4* src =
                                (device const coherent(device) half4*)(sc.inter + ((ulong)b * 9ul + ks) * 512ul);
                            float4 v = float4(src[tid]);
#if (Q4_EDN_BITS == 4u) && (Q4_NE_BITS == 4u)
                            ((threadgroup float4*)(s_inter + b * 512u))[tid] = v * INV_NIB_POW;
#else
                            ((threadgroup float4*)(s_inter + b * 512u))[tid] = v;
#endif
                            float s = (v.x + v.y) + (v.z + v.w);
                            s += simd_shuffle_xor(s, 1);
                            s += simd_shuffle_xor(s, 2);
                            s += simd_shuffle_xor(s, 4);
                            s += simd_shuffle_xor(s, 8);
                            if (sub16 == 0u) s_igsum[b * 8u + g8] = s;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    device const uchar* dn_base = is_sh ? L.sh_down_p : L.sw_down_p;
                    const uint row_chunk_base = blk * 128u;
                    for (uint it = 0u; it < 4u; ++it) {
                        const uint row = row_chunk_base + (it * 8u + sg) * 4u + row_sub;
                        const ulong erow = is_sh ? (ulong)row : ((ulong)eid * 2048ul + (ulong)row);
                        const ulong rbytes = is_sh ? (8ul * Q4_NE_GB) : (8ul * Q4_EDN_GB);
                        const uint w_off = 32u + g_down * (is_sh ? Q4_NE_WS : Q4_EDN_WS);
                        device const uchar* dp = dn_base + erow * rbytes;
                        bfloat2 dsb = ((device const bfloat2*)dp)[g_down];
                        const float dsc = float(dsb.x), dbi = float(dsb.y);
#if (Q4_EDN_BITS == 4u) && (Q4_NE_BITS == 4u)
                        uint4 dwa = *(device const uint4*)(dp + w_off);
                        uint4 dwb = *(device const uint4*)(dp + w_off + 16u);
#endif
                        for (uint b = 0u; b < B; ++b) {
                            if ((mask & (1u << b)) == 0u) continue;
                            const uint ks = (slots_p >> (b * 4u)) & 0xFu;
                            threadgroup const float4* ip = (threadgroup const float4*)(s_inter + b * 512u + g_down * 64u);
                            float d;
#if (Q4_EDN_BITS == 4u) && (Q4_NE_BITS == 4u)
                            d = acc_8words_f4_tg(dwa, dwb, ip);
#else
                            if (is_sh) {
#if Q4_NE_BITS == 8u
                                d = acc_q8_group_f4_tg(dp + w_off, ip);
#else
                                d = acc_q4_group_unscaled_f4_tg(dp + w_off, ip);
#endif
                            } else {
#if Q4_EDN_BITS == 8u
                                d = acc_q8_group_f4_tg(dp + w_off, ip);
#elif Q4_EDN_BITS == 5u
                                d = acc_q5_group_f4_tg(dp + w_off, ip);
#else
                                d = acc_q4_group_unscaled_f4_tg(dp + w_off, ip);
#endif
                            }
#endif
                            float val = fma(dsc, d, dbi * s_igsum[b * 8u + g_down]);
                            val += simd_shuffle_xor(val, 1);
                            val += simd_shuffle_xor(val, 2);
                            val += simd_shuffle_xor(val, 4);
                            if (g_down == 0u) {
                                sc.down_tmp[((ulong)b * 9ul + ks) * 2048ul + row] = val;
                            }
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
    device const uchar*                  packed   [[buffer(0)]],
    device const coherent(device) half*  x_half   [[buffer(1)]],
    device const coherent(device) float* x_gsum   [[buffer(2)]],
    device float*                        logits   [[buffer(3)]],
    device float*                        part_val [[buffer(4)]], // [B, 256]
    device uint*                         part_idx [[buffer(5)]], // [B, 256]
    constant Q4SpecLmArgs&               args     [[buffer(6)]],
    uint tgid                                     [[threadgroup_position_in_grid]],
    uint num_tgs                                  [[threadgroups_per_grid]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint sg                                       [[simdgroup_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]]
) {
    threadgroup half  s_xh[5 * 2048];
    threadgroup float s_gs[5 * 32];
    threadgroup float s_bv[5 * 8];
    threadgroup uint  s_bi[5 * 8];

    const uint B = args.B;
    const uint full_mask = (1u << B) - 1u;
    const ulong V = (ulong)args.vocab_size;

    for (uint b = 0u; b < B; ++b) {
        threadgroup half4* dst = (threadgroup half4*)(s_xh + b * 2048u);
        device const coherent(device) half4* src = (device const coherent(device) half4*)(x_half + (ulong)b * 2048ul);
        dst[tid]        = src[tid];
        dst[tid + 256u] = src[tid + 256u];
        if (tid < 32u) s_gs[b * 32u + tid] = x_gsum[b * 32u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_v[5] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    uint  best_i[5] = { 0u, 0u, 0u, 0u, 0u };

    const uint g = lane;
    const uint g_off = g * 64u;
    const uint w_off = 128u + g * Q4_NE_WS;
    const uint global_sg = tgid * 8u + sg;
    const uint total_sgs = num_tgs * 8u;

    for (uint row0 = global_sg * 2u; row0 < args.vocab_size; row0 += total_sgs * 2u) {
        const uint row1 = min(row0 + 1u, args.vocab_size - 1u);
        device const uchar* p0 = packed + (ulong)row0 * (32ul * Q4_NE_GB);
        device const uchar* p1 = packed + (ulong)row1 * (32ul * Q4_NE_GB);
        bfloat2 sb0 = ((device const bfloat2*)p0)[g];
        bfloat2 sb1 = ((device const bfloat2*)p1)[g];

        float d0[5], d1[5];
#if Q4_NE_BITS == 8u
        acc_q8_2rows_b5_h4_tg(p0 + w_off, p1 + w_off, s_xh, g_off, B, full_mask, d0, d1);
#else
        uint4 w0a = *(device const uint4*)(p0 + w_off);
        uint4 w1a = *(device const uint4*)(p1 + w_off);
        uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
        uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
        acc_8words_2rows_b5_h4_tg(w0a, w0b, w1a, w1b, s_xh, g_off, B, full_mask, d0, d1);
#endif
        #pragma unroll
        for (uint b = 0u; b < 5u; ++b) {
            if (b < B) {
                const float sx = s_gs[b * 32u + g];
                float o0 = simd_sum(fma(float(sb0.x), d0[b], float(sb0.y) * sx));
                float o1 = simd_sum(fma(float(sb1.x), d1[b], float(sb1.y) * sx));
                if (lane == 0u) {
                    logits[(ulong)b * V + (ulong)row0] = o0;
                    if (o0 > best_v[b]) { best_v[b] = o0; best_i[b] = row0; }
                    if (row0 + 1u < args.vocab_size) {
                        logits[(ulong)b * V + (ulong)row1] = o1;
                        if (o1 > best_v[b]) { best_v[b] = o1; best_i[b] = row1; }
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint b = 0u; b < 5u; ++b) {
            if (b < B) {
                s_bv[b * 8u + sg] = best_v[b];
                s_bi[b * 8u + sg] = best_i[b];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < B) {
        const uint b = sg;
        float bv = (lane < 8u) ? s_bv[b * 8u + lane] : -INFINITY;
        uint  bi = (lane < 8u) ? s_bi[b * 8u + lane] : 0u;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            part_val[b * 256u + tgid] = bv;
            part_idx[b * 256u + tgid] = bi;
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
    uint  path_slots[5];
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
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
    device const float* replay_qkv; // [5, 8192]
    device const float* replay_ab;  // [5, 64]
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
    threadgroup float k_s[5 * 128];
    threadgroup float v_s[5 * 128];
    threadgroup float g_s[5];
    threadgroup float beta_s[5];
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
            for (uint h = 0u; h < 2u; ++h) {
                const ulong s_off = ((ulong)h * (ulong)args.max_seq + (ulong)src_pos) * 256ul + (ulong)tid;
                const ulong d_off = ((ulong)h * (ulong)args.max_seq + (ulong)dst_pos) * 256ul + (ulong)tid;
                D.k_cache[d_off] = D.k_cache[s_off];
                D.v_cache[d_off] = D.v_cache[s_off];
            }
            if (tid < 128u) {
                D.idx_raw_k[(ulong)dst_pos * 128ul + (ulong)tid] = D.idx_raw_k[(ulong)src_pos * 128ul + (ulong)tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // 2. Finalize any QSA compressed key block completed in [start_pos .. start_pos + N)
    for (uint i = 0u; i < N; ++i) {
        const uint pos = args.start_pos + i;
        if (((pos + 1u) % Q4_IDX_COMPRESS) == 0u) {
            const uint blk = pos / Q4_IDX_COMPRESS;
            if (tid < 128u) {
                ulong b0 = (ulong)(blk * Q4_IDX_COMPRESS) * 128ul + (ulong)tid;
                sf[tid] = (float(D.idx_raw_k[b0])
                         + float(D.idx_raw_k[b0 + 128ul])
                         + float(D.idx_raw_k[b0 + 256ul])
                         + float(D.idx_raw_k[b0 + 384ul])) * 0.25f;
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
                D.idx_blk_k[(ulong)blk * 128ul + (ulong)tid] = half(ov);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
