#include <metal_stdlib>
using namespace metal;

#ifndef MOE_KV_INT8
#define MOE_KV_INT8 0
#endif
#ifndef MOE_KV_Q4
#define MOE_KV_Q4 0
#endif

// ============================================================================
// sinter Universal Standard GQA + Sparse MoE Metal 4 Engine
// Supports: Qwen3-MoE (30B-A3B, 235B-A22B), Mixtral (8x7B, 8x22B), Qwen2-MoE,
//           OLMoE, PhiMoE, GPT-OSS — ANY H, I, E (2..512), top_k (1..16),
//           optional shared expert, QK-Norm, QKV-Bias, BF16/F16, arbitrary RoPE!
// ============================================================================

struct GridBarrier {
    atomic_uint count;
    uint _pad0[31];
    atomic_uint epoch;
    uint _pad1[31];
};

inline void grid_barrier(
    device coherent(device) GridBarrier* bar,
    uint num_tgs,
    uint tid,
    thread uint& my_epoch
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint target = my_epoch + 1u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint arrived = atomic_fetch_add_explicit(&bar->count, 1u, memory_order_relaxed) + 1u;
        if (arrived == num_tgs) {
            atomic_store_explicit(&bar->count, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&bar->epoch, target, memory_order_relaxed);
        } else {
            while (atomic_load_explicit(&bar->epoch, memory_order_relaxed) < target) {}
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        my_epoch = target;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

#ifndef MOE_FFN_ACT
#define MOE_FFN_ACT 0
#endif

inline float silu_f(float x) {
#if MOE_FFN_ACT == 1
    // GeGLU (tanh GELU approximation)
    return 0.5f * x * (1.0f + tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
#elif MOE_FFN_ACT == 2
    // Squared ReLU gated
    float r = max(x, 0.0f);
    return r * r;
#else
    // SwiGLU (SiLU)
    return x / (1.0f + exp(-x));
#endif
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float acc_8words_dev(uint4 wa, uint4 wb, device const float4* xp) {
    float s = 0.0f;
    uint w;
    w = wa.x;
    s = fma(float(w & 0x000Fu), xp[0].x, s); s = fma(float(w & 0x00F0u), xp[0].y, s);
    s = fma(float(w & 0x0F00u), xp[0].z, s); s = fma(float(w & 0xF000u), xp[0].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[1].x, s); s = fma(float(w & 0x00F0u), xp[1].y, s);
    s = fma(float(w & 0x0F00u), xp[1].z, s); s = fma(float(w & 0xF000u), xp[1].w, s);

    w = wa.y;
    s = fma(float(w & 0x000Fu), xp[2].x, s); s = fma(float(w & 0x00F0u), xp[2].y, s);
    s = fma(float(w & 0x0F00u), xp[2].z, s); s = fma(float(w & 0xF000u), xp[2].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[3].x, s); s = fma(float(w & 0x00F0u), xp[3].y, s);
    s = fma(float(w & 0x0F00u), xp[3].z, s); s = fma(float(w & 0xF000u), xp[3].w, s);

    w = wa.z;
    s = fma(float(w & 0x000Fu), xp[4].x, s); s = fma(float(w & 0x00F0u), xp[4].y, s);
    s = fma(float(w & 0x0F00u), xp[4].z, s); s = fma(float(w & 0xF000u), xp[4].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[5].x, s); s = fma(float(w & 0x00F0u), xp[5].y, s);
    s = fma(float(w & 0x0F00u), xp[5].z, s); s = fma(float(w & 0xF000u), xp[5].w, s);

    w = wa.w;
    s = fma(float(w & 0x000Fu), xp[6].x, s); s = fma(float(w & 0x00F0u), xp[6].y, s);
    s = fma(float(w & 0x0F00u), xp[6].z, s); s = fma(float(w & 0xF000u), xp[6].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[7].x, s); s = fma(float(w & 0x00F0u), xp[7].y, s);
    s = fma(float(w & 0x0F00u), xp[7].z, s); s = fma(float(w & 0xF000u), xp[7].w, s);

    w = wb.x;
    s = fma(float(w & 0x000Fu), xp[8].x, s);  s = fma(float(w & 0x00F0u), xp[8].y, s);
    s = fma(float(w & 0x0F00u), xp[8].z, s);  s = fma(float(w & 0xF000u), xp[8].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[9].x, s);  s = fma(float(w & 0x00F0u), xp[9].y, s);
    s = fma(float(w & 0x0F00u), xp[9].z, s);  s = fma(float(w & 0xF000u), xp[9].w, s);

    w = wb.y;
    s = fma(float(w & 0x000Fu), xp[10].x, s); s = fma(float(w & 0x00F0u), xp[10].y, s);
    s = fma(float(w & 0x0F00u), xp[10].z, s); s = fma(float(w & 0xF000u), xp[10].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[11].x, s); s = fma(float(w & 0x00F0u), xp[11].y, s);
    s = fma(float(w & 0x0F00u), xp[11].z, s); s = fma(float(w & 0xF000u), xp[11].w, s);

    w = wb.z;
    s = fma(float(w & 0x000Fu), xp[12].x, s); s = fma(float(w & 0x00F0u), xp[12].y, s);
    s = fma(float(w & 0x0F00u), xp[12].z, s); s = fma(float(w & 0xF000u), xp[12].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[13].x, s); s = fma(float(w & 0x00F0u), xp[13].y, s);
    s = fma(float(w & 0x0F00u), xp[13].z, s); s = fma(float(w & 0xF000u), xp[13].w, s);

    w = wb.w;
    s = fma(float(w & 0x000Fu), xp[14].x, s); s = fma(float(w & 0x00F0u), xp[14].y, s);
    s = fma(float(w & 0x0F00u), xp[14].z, s); s = fma(float(w & 0xF000u), xp[14].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[15].x, s); s = fma(float(w & 0x00F0u), xp[15].y, s);
    s = fma(float(w & 0x0F00u), xp[15].z, s); s = fma(float(w & 0xF000u), xp[15].w, s);
    return s;
}

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

inline float acc_word_prescaled(uint w, float4 xa, float4 xb) {
    float s = 0.0f;
    s = fma(float(w & 0x000Fu), xa.x, s); s = fma(float(w & 0x00F0u), xa.y, s);
    s = fma(float(w & 0x0F00u), xa.z, s); s = fma(float(w & 0xF000u), xa.w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xb.x, s); s = fma(float(w & 0x00F0u), xb.y, s);
    s = fma(float(w & 0x0F00u), xb.z, s); s = fma(float(w & 0xF000u), xb.w, s);
    return s;
}

inline float acc_8words_tg_h(uint4 wa, uint4 wb, threadgroup const half4* xp) {
    float d = 0.0f;
    uint ws[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        float4 xa = float4(xp[j * 2u])      * INV_NIB_POW;
        float4 xb = float4(xp[j * 2u + 1u]) * INV_NIB_POW;
        d += acc_word_prescaled(ws[j], xa, xb);
    }
    return d;
}

inline float acc_8words_dev_coh(uint4 wa, uint4 wb, device const coherent(device) float4* xp) {
    float s = 0.0f;
    uint w;
    w = wa.x;
    s = fma(float(w & 0x000Fu), xp[0].x, s); s = fma(float(w & 0x00F0u), xp[0].y, s);
    s = fma(float(w & 0x0F00u), xp[0].z, s); s = fma(float(w & 0xF000u), xp[0].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[1].x, s); s = fma(float(w & 0x00F0u), xp[1].y, s);
    s = fma(float(w & 0x0F00u), xp[1].z, s); s = fma(float(w & 0xF000u), xp[1].w, s);
    w = wa.y;
    s = fma(float(w & 0x000Fu), xp[2].x, s); s = fma(float(w & 0x00F0u), xp[2].y, s);
    s = fma(float(w & 0x0F00u), xp[2].z, s); s = fma(float(w & 0xF000u), xp[2].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[3].x, s); s = fma(float(w & 0x00F0u), xp[3].y, s);
    s = fma(float(w & 0x0F00u), xp[3].z, s); s = fma(float(w & 0xF000u), xp[3].w, s);
    w = wa.z;
    s = fma(float(w & 0x000Fu), xp[4].x, s); s = fma(float(w & 0x00F0u), xp[4].y, s);
    s = fma(float(w & 0x0F00u), xp[4].z, s); s = fma(float(w & 0xF000u), xp[4].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[5].x, s); s = fma(float(w & 0x00F0u), xp[5].y, s);
    s = fma(float(w & 0x0F00u), xp[5].z, s); s = fma(float(w & 0xF000u), xp[5].w, s);
    w = wa.w;
    s = fma(float(w & 0x000Fu), xp[6].x, s); s = fma(float(w & 0x00F0u), xp[6].y, s);
    s = fma(float(w & 0x0F00u), xp[6].z, s); s = fma(float(w & 0xF000u), xp[6].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[7].x, s); s = fma(float(w & 0x00F0u), xp[7].y, s);
    s = fma(float(w & 0x0F00u), xp[7].z, s); s = fma(float(w & 0xF000u), xp[7].w, s);
    w = wb.x;
    s = fma(float(w & 0x000Fu), xp[8].x, s);  s = fma(float(w & 0x00F0u), xp[8].y, s);
    s = fma(float(w & 0x0F00u), xp[8].z, s);  s = fma(float(w & 0xF000u), xp[8].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[9].x, s);  s = fma(float(w & 0x00F0u), xp[9].y, s);
    s = fma(float(w & 0x0F00u), xp[9].z, s);  s = fma(float(w & 0xF000u), xp[9].w, s);
    w = wb.y;
    s = fma(float(w & 0x000Fu), xp[10].x, s); s = fma(float(w & 0x00F0u), xp[10].y, s);
    s = fma(float(w & 0x0F00u), xp[10].z, s); s = fma(float(w & 0xF000u), xp[10].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[11].x, s); s = fma(float(w & 0x00F0u), xp[11].y, s);
    s = fma(float(w & 0x0F00u), xp[11].z, s); s = fma(float(w & 0xF000u), xp[11].w, s);
    w = wb.z;
    s = fma(float(w & 0x000Fu), xp[12].x, s); s = fma(float(w & 0x00F0u), xp[12].y, s);
    s = fma(float(w & 0x0F00u), xp[12].z, s); s = fma(float(w & 0xF000u), xp[12].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[13].x, s); s = fma(float(w & 0x00F0u), xp[13].y, s);
    s = fma(float(w & 0x0F00u), xp[13].z, s); s = fma(float(w & 0xF000u), xp[13].w, s);
    w = wb.w;
    s = fma(float(w & 0x000Fu), xp[14].x, s); s = fma(float(w & 0x00F0u), xp[14].y, s);
    s = fma(float(w & 0x0F00u), xp[14].z, s); s = fma(float(w & 0xF000u), xp[14].w, s);
    w >>= 16;
    s = fma(float(w & 0x000Fu), xp[15].x, s); s = fma(float(w & 0x00F0u), xp[15].y, s);
    s = fma(float(w & 0x0F00u), xp[15].z, s); s = fma(float(w & 0xF000u), xp[15].w, s);
    return s;
}

inline float moe_dot_group_dev_coh(device const uchar* gp, device const coherent(device) float4* xp) {
#if MOE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)gp;
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) s = fma(float4(q[j]), xp[j], s);
    return (s.x + s.y) + (s.z + s.w);
#else
    uint4 wa = *(device const uint4*)gp;
    uint4 wb = *(device const uint4*)(gp + 16ul);
    return acc_8words_dev_coh(wa, wb, xp);
#endif
}

inline float moe_dot_group_dev(device const uchar* gp, device const float4* xp) {
#if MOE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)gp;
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) s = fma(float4(q[j]), xp[j], s);
    return (s.x + s.y) + (s.z + s.w);
#else
    uint4 wa = *(device const uint4*)gp;
    uint4 wb = *(device const uint4*)(gp + 16ul);
    return acc_8words_dev(wa, wb, xp);
#endif
}

inline float moe_dot_group_tg_h(device const uchar* gp, threadgroup const half4* xp) {
#if MOE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)gp;
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) s = fma(float4(q[j]), float4(xp[j]), s);
    return (s.x + s.y) + (s.z + s.w);
#else
    uint4 wa = *(device const uint4*)gp;
    uint4 wb = *(device const uint4*)(gp + 16ul);
    return acc_8words_tg_h(wa, wb, xp);
#endif
}

inline float dot_q4_row_dev_coh(
    device const uchar* row_ptr,
    device const coherent(device) float* x_scaled,
    device const coherent(device) float* x_gsum,
    uint G,
    uint lane
) {
    const ulong sb_bytes = (ulong)G * 4ul;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)row_ptr;
    device const uchar* wp = row_ptr + sb_bytes;
    float acc = 0.0f;
    for (uint g = lane; g < G; g += 32u) {
        device const coherent(device) float4* xp = (device const coherent(device) float4*)(x_scaled + (ulong)g * 64ul);
        float d = moe_dot_group_dev_coh(wp + (ulong)g * MOE_W_STRIDE, xp);
        SB2_TYPE sb = sbp[g];
        acc += fma(float(sb.x), d, float(sb.y) * x_gsum[g]);
    }
    return simd_sum(acc);
}

inline float dot_q4_row_dev(
    device const uchar* row_ptr,
    device const float* x_scaled,
    device const float* x_gsum,
    uint G,
    uint lane
) {
    const ulong sb_bytes = (ulong)G * 4ul;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)row_ptr;
    device const uchar* wp = row_ptr + sb_bytes;
    float acc = 0.0f;
    for (uint g = lane; g < G; g += 32u) {
        device const float4* xp = (device const float4*)(x_scaled + (ulong)g * 64ul);
        float d = moe_dot_group_dev(wp + (ulong)g * MOE_W_STRIDE, xp);
        SB2_TYPE sb = sbp[g];
        acc += fma(float(sb.x), d, float(sb.y) * x_gsum[g]);
    }
    return simd_sum(acc);
}

inline float dot_q4_row_tg_h(
    device const uchar* row_ptr,
    threadgroup const half* s_xh,
    threadgroup const float* s_gsum,
    uint G,
    uint lane
) {
    const ulong sb_bytes = (ulong)G * 4ul;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)row_ptr;
    device const uchar* wp = row_ptr + sb_bytes;
    float acc = 0.0f;
    for (uint g = lane; g < G; g += 32u) {
        threadgroup const half4* xp = (threadgroup const half4*)(s_xh + g * 68u);
        float d = moe_dot_group_tg_h(wp + (ulong)g * MOE_W_STRIDE, xp);
        SB2_TYPE sb = sbp[g];
        acc += fma(float(sb.x), d, float(sb.y) * s_gsum[g]);
    }
    return simd_sum(acc);
}

inline void moe_unpack_w8_to_half(device const uchar* gp, uint sub_idx, float sc, float bi, threadgroup half* dst) {
#if MOE_QUANT_BITS == 8
    device const uchar* qp = gp + (ulong)sub_idx * 8ul;
    dst[0] = half(fma(float(qp[0]), sc, bi));
    dst[1] = half(fma(float(qp[1]), sc, bi));
    dst[2] = half(fma(float(qp[2]), sc, bi));
    dst[3] = half(fma(float(qp[3]), sc, bi));
    dst[4] = half(fma(float(qp[4]), sc, bi));
    dst[5] = half(fma(float(qp[5]), sc, bi));
    dst[6] = half(fma(float(qp[6]), sc, bi));
    dst[7] = half(fma(float(qp[7]), sc, bi));
#else
    const uint word = *(device const uint*)(gp + (ulong)sub_idx * 4ul);
    dst[0] = half(fma(float( word        & 0xFu), sc, bi));
    dst[1] = half(fma(float((word >>  4) & 0xFu), sc, bi));
    dst[2] = half(fma(float((word >>  8) & 0xFu), sc, bi));
    dst[3] = half(fma(float((word >> 12) & 0xFu), sc, bi));
    dst[4] = half(fma(float((word >> 16) & 0xFu), sc, bi));
    dst[5] = half(fma(float((word >> 20) & 0xFu), sc, bi));
    dst[6] = half(fma(float((word >> 24) & 0xFu), sc, bi));
    dst[7] = half(fma(float((word >> 28) & 0xFu), sc, bi));
#endif
}

struct MoeLayerDesc {
    device const SB_TYPE*         input_layernorm;
    device const SB_TYPE*         post_attention_layernorm;
    device const uchar*           q_p;
    device const uchar*           k_p;
    device const uchar*           v_p;
    device const SB_TYPE*         q_bias;
    device const SB_TYPE*         k_bias;
    device const SB_TYPE*         v_bias;
    device const SB_TYPE*         q_norm;
    device const SB_TYPE*         k_norm;
    device coherent(device) half* k_cache;
    device coherent(device) half* v_cache;
    device const uchar*           o_p;
    device const half*            router_w;       // [MOE_NUM_EXPERTS (+1 if shared_gate), MOE_H]
    device const uchar*           sw_gate_up_p;   // [MOE_NUM_EXPERTS, MOE_INTER, 2 * MOE_H_GROUPS * 36]
    device const uchar*           sw_down_p;      // [MOE_NUM_EXPERTS, MOE_H, MOE_I_GROUPS * 36]
    device const uchar*           sh_gate_up_p;   // [MOE_SHARED_INTER, 2 * MOE_H_GROUPS * 36] or null
    device const uchar*           sh_down_p;      // [MOE_H, MOE_SH_GROUPS * 36] or null
};

struct MoeScratchDesc {
    device coherent(device) float* hidden;         // [MOE_H]
    device coherent(device) float* x_raw;          // [MOE_H]
    device coherent(device) float* x_scaled;       // [MOE_H]
    device coherent(device) float* x_gsum;         // [MOE_H_GROUPS]
    device coherent(device) float* q_tmp;          // [MOE_Q_DIM]
    device coherent(device) float* k_tmp;          // [MOE_KV_DIM]
    device coherent(device) float* v_tmp;          // [MOE_KV_DIM]
    device coherent(device) float* attn_scaled;    // [MOE_Q_DIM]
    device coherent(device) float* attn_gsum;      // [MOE_Q_GROUPS]
    device coherent(device) float* router_logits;  // [MOE_NUM_EXPERTS + 1]
    device coherent(device) uint*  top_ids;        // [MOE_TOP_K]
    device coherent(device) float* top_weights;    // [MOE_TOP_K]
    device coherent(device) float* shared_gate;    // [1]
    device coherent(device) float* inter;          // [MOE_TOP_K * MOE_INTER + MOE_SHARED_INTER]
    device coherent(device) float* inter_scaled;   // [MOE_TOP_K * MOE_INTER + MOE_SHARED_INTER]
    device coherent(device) float* inter_gsum;     // [MOE_TOP_K * MOE_I_GROUPS + MOE_SH_GROUPS]
    device coherent(device) float* final_scaled;   // [MOE_H]
    device coherent(device) float* final_gsum;     // [MOE_H_GROUPS]
    device const uchar*            embed_p;
    device const SB_TYPE*          final_norm_w;
    device const uchar*            lm_p;
    device coherent(device) float* logits;         // [V]
    device coherent(device) float* part_val;       // [1024]
    device coherent(device) uint*  part_idx;       // [1024]
    device coherent(device) uint*  out_id;         // [1]
    device coherent(device) float* out_val;        // [1]
    device coherent(device) uint*  burst_tokens;   // [32]
    device coherent(device) uint*  burst_count;    // [1]
    device coherent(device) uint*  burst_next_tok; // [1]
};

struct MoeRunArgs {
    uint  token_id;
    uint  pos;
    uint  max_seq;
    uint  num_layers;
    float eps;
    uint  stage_mask;
    uint  vocab_size;
    uint  num_steps;
    uint  eos0;
    uint  eos1;
    uint  eos2;
    uint  pad0;
};

struct MoeLmArgs {
    uint vocab_size;
    uint b;
};

struct MoeBatchArgs {
    uint  b;
    uint  start_pos;
    uint  max_seq;
    uint  m;
    uint  k;
    uint  add_residual;
    uint  has_bias;
    float eps;
};

inline void moe_rmsnorm_to_tg_and_dev(
    device const coherent(device) float* hidden,
    device const SB_TYPE*                norm_w,
    device coherent(device) float*       x_raw_out,
    device coherent(device) float*       x_scaled_out,
    device coherent(device) float*       x_gsum_out,
    bool                  write_dev,
    bool                  write_raw,
    float                 eps,
    uint                  tid,
    uint                  sg,
    uint                  lane,
    threadgroup float*    s_aux,
    threadgroup float&    s_scalar,
    threadgroup half*     s_xh,
    threadgroup float*    s_gsum
) {
    float sq = 0.0f;
    for (uint i = tid; i < MOE_H; i += 256u) {
        float v = hidden[i];
        sq = fma(v, v, sq);
    }
    float ssq = simd_sum(sq);
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(tot / float(MOE_H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_scalar;

    for (uint g = sg; g < MOE_H_GROUPS; g += 8u) {
        uint idx0 = g * 64u + lane * 2u;
        float v0 = hidden[idx0]      * inv_rms * float(norm_w[idx0]);
        float v1 = hidden[idx0 + 1u] * inv_rms * float(norm_w[idx0 + 1u]);
        float gsum = simd_sum(v0 + v1);
        #if MOE_QUANT_BITS == 8
        float p0 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
#endif
        #if MOE_QUANT_BITS == 8
        float p1 = 1.0f;
#else
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
        float s0 = v0 * p0;
        float s1 = v1 * p1;
#if MOE_USE_TG_X
        s_xh[g * 68u + lane * 2u]      = half(v0);
        s_xh[g * 68u + lane * 2u + 1u] = half(v1);
        if (lane == 0u) s_gsum[g] = gsum;
#endif
        if (write_dev) {
            x_scaled_out[idx0]      = s0;
            x_scaled_out[idx0 + 1u] = s1;
            if (lane == 0u) x_gsum_out[g] = gsum;
            if (write_raw) {
                x_raw_out[idx0]      = v0;
                x_raw_out[idx0 + 1u] = v1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// 1. Persistent B=1 Decode + Fused LM Head + GPU-Resident Burst
//    Grid: (num_tgs, 1, 1), TG: (256, 1, 1) -> 8 SGs
// ============================================================================
kernel void moe_persistent_decode(
    device const MoeLayerDesc*           layers [[buffer(0)]],
    device const MoeScratchDesc*         sc_ptr [[buffer(1)]],
    device coherent(device) GridBarrier* bar    [[buffer(2)]],
    constant MoeRunArgs&                 args   [[buffer(3)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint num_tgs                        [[threadgroups_per_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup float s_aux[32];
    threadgroup float s_scalar;
    threadgroup half  s_xh[MOE_TG_XH_LEN];
    threadgroup float s_gsum[MOE_TG_GSUM_LEN];
    threadgroup uint  s_top_ids[MOE_TOP_K];
    threadgroup float s_top_w[MOE_TOP_K];

    const MoeScratchDesc sc = *sc_ptr;
    uint my_epoch = 0u;
    const uint steps = (args.num_steps == 0u) ? 1u : args.num_steps;
    const bool do_lm = ((args.stage_mask & 0x100u) != 0u);
    const bool write_logits = ((args.stage_mask & 0x200u) != 0u);

    uint cur_tok = args.token_id;
    uint cur_pos = args.pos;

    for (uint step = 0u; step < steps; ++step) {
        // Stage 0: Embed cur_tok -> sc.hidden
        {
            const ulong row_bytes = (ulong)MOE_H_GROUPS * MOE_GROUP_BYTES;
            const ulong sb_bytes  = (ulong)MOE_H_GROUPS * 4ul;
            device const uchar* ep = sc.embed_p + (ulong)cur_tok * row_bytes;
            device const SB2_TYPE* sbp = (device const SB2_TYPE*)ep;
            device const uchar* w_bytes = ep + sb_bytes;
            const uint total_words = MOE_H >> 3;
            for (uint wi = tgid * 256u + tid; wi < total_words; wi += num_tgs * 256u) {
                uint g = wi >> 3;
                SB2_TYPE sb = sbp[g];
                float sv = float(sb.x), bv = float(sb.y);
                uint base = wi * 8u;
#if MOE_QUANT_BITS == 8
                device const uchar* qp = w_bytes + base;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) sc.hidden[base + b] = fma(float(qp[b]), sv, bv);
#else
                uint word = ((device const uint*)w_bytes)[wi];
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) sc.hidden[base + b] = fma(float((word >> (b * 4u)) & 0xFu), sv, bv);
#endif
            }
        }
        grid_barrier(bar, num_tgs, tid, my_epoch);

        const ulong h_row_bytes  = (ulong)MOE_H_GROUPS * MOE_GROUP_BYTES;
        const ulong q_row_bytes  = (ulong)MOE_Q_GROUPS * MOE_GROUP_BYTES;
        const ulong i_row_bytes  = (ulong)MOE_I_GROUPS * MOE_GROUP_BYTES;
        const ulong gu_row_bytes = h_row_bytes * 2ul;

        for (uint l = 0u; l < args.num_layers; ++l) {
            const MoeLayerDesc L = layers[l];

            // Stage 1: Input RMSNorm
            moe_rmsnorm_to_tg_and_dev(
                sc.hidden, L.input_layernorm, sc.x_raw, sc.x_scaled, sc.x_gsum,
                (MOE_USE_TG_X == 0) && (tgid == 0u), false,
                args.eps, tid, sg, lane, s_aux, s_scalar, s_xh, s_gsum
            );
#if MOE_USE_TG_X == 0
            grid_barrier(bar, num_tgs, tid, my_epoch);
#endif

            // Stage 2: Q, K, V projections
            {
                const uint total_qkv = MOE_Q_DIM + MOE_KV_DIM * 2u;
                for (uint rb = tgid * 8u; rb < total_qkv; rb += num_tgs * 8u) {
                    uint gr = rb + sg;
                    if (gr < total_qkv) {
                        device const uchar* w_base;
                        device const SB_TYPE* bias_p;
                        device coherent(device) float* dst;
                        uint local_r;
                        if (gr < MOE_Q_DIM) {
                            local_r = gr; w_base = L.q_p; bias_p = L.q_bias; dst = sc.q_tmp;
                        } else if (gr < MOE_Q_DIM + MOE_KV_DIM) {
                            local_r = gr - MOE_Q_DIM; w_base = L.k_p; bias_p = L.k_bias; dst = sc.k_tmp;
                        } else {
                            local_r = gr - (MOE_Q_DIM + MOE_KV_DIM); w_base = L.v_p; bias_p = L.v_bias; dst = sc.v_tmp;
                        }
                        device const uchar* rp = w_base + (ulong)local_r * h_row_bytes;
#if MOE_USE_TG_X
                        float v = dot_q4_row_tg_h(rp, s_xh, s_gsum, MOE_H_GROUPS, lane);
#else
                        float v = dot_q4_row_dev_coh(rp, sc.x_scaled, sc.x_gsum, MOE_H_GROUPS, lane);
#endif
                        if (lane == 0u) {
#if MOE_HAS_QKV_BIAS
                            if (bias_p != nullptr) v += float(bias_p[local_r]);
#endif
                            dst[local_r] = v;
                        }
                    }
                }
            }
            grid_barrier(bar, num_tgs, tid, my_epoch);

            // Stage 3: QK-Norm + RoPE + KV write + Causal GQA
            {
                threadgroup float* s_q    = (threadgroup float*)s_xh;
                threadgroup float* s_kcur = s_q + MOE_HD;
                threadgroup float* s_vcur = s_kcur + MOE_HD;
                threadgroup float* s_out  = s_vcur + MOE_HD; // 8 * MOE_HD
                const float attn_scale = rsqrt(float(MOE_HD));
                const uint ELEMS = MOE_HD / 32u;

                for (uint kvh = tgid; kvh < MOE_NKV; kvh += num_tgs) {
                    if (tid < MOE_HD) {
                        s_kcur[tid] = sc.k_tmp[kvh * MOE_HD + tid];
                        s_vcur[tid] = sc.v_tmp[kvh * MOE_HD + tid];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
#if MOE_HAS_QK_NORM
                    {
#if MOE_QK_NORM_FULL
                        float sq = 0.0f;
                        for (uint d = tid; d < MOE_KV_DIM; d += 256u) {
                            float v = sc.k_tmp[d];
                            sq = fma(v, v, sq);
                        }
                        float ss = simd_sum(sq);
                        if (lane == 0u) s_aux[sg] = ss;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                            if (lane == 0u) s_scalar = rsqrt(t / float(MOE_KV_DIM) + args.eps);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid < MOE_HD) s_kcur[tid] *= s_scalar * float(L.k_norm[kvh * MOE_HD + tid]);
#else
                        float sq = (tid < MOE_HD) ? (s_kcur[tid] * s_kcur[tid]) : 0.0f;
                        float ss = simd_sum(sq);
                        if (lane == 0u) s_aux[sg] = ss;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                            if (lane == 0u) s_scalar = rsqrt(t / float(MOE_HD) + args.eps);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid < MOE_HD) s_kcur[tid] *= s_scalar * float(L.k_norm[tid]);
#endif
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
#endif
                    if (tid < MOE_ROPE_HALF) {
                        float angle = float(cur_pos) * MOE_ROPE_INV_FREQ[tid];
                        float cs = cos(angle), sn = sin(angle);
                        float v0 = s_kcur[tid], v1 = s_kcur[tid + MOE_ROPE_HALF];
                        s_kcur[tid]                 = v0 * cs - v1 * sn;
                        s_kcur[tid + MOE_ROPE_HALF] = v1 * cs + v0 * sn;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const ulong kv_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)MOE_HD;
                    const ulong cur_off = kv_head_off + (ulong)cur_pos * (ulong)MOE_HD;
#if MOE_KV_Q4
                    if (tid < MOE_HD) {
                        float kv_in_k = s_kcur[tid];
                        float kv_in_v = s_vcur[tid];
                        float k_min = clamp(simd_min(kv_in_k), -65000.0f, 65000.0f);
                        float k_max = clamp(simd_max(kv_in_k), -65000.0f, 65000.0f);
                        float v_min = clamp(simd_min(kv_in_v), -65000.0f, 65000.0f);
                        float v_max = clamp(simd_max(kv_in_v), -65000.0f, 65000.0f);
                        half k_sc_h = half((k_max - k_min > 1e-12f) ? ((k_max - k_min) * (1.0f / 15.0f)) : 0.0f);
                        half k_mn_h = half(k_min);
                        half v_sc_h = half((v_max - v_min > 1e-12f) ? ((v_max - v_min) * (1.0f / 15.0f)) : 0.0f);
                        half v_mn_h = half(v_min);
                        float k_inv = (float(k_sc_h) > 1e-12f) ? (1.0f / float(k_sc_h)) : 0.0f;
                        float v_inv = (float(v_sc_h) > 1e-12f) ? (1.0f / float(v_sc_h)) : 0.0f;
                        uint k_q = (uint)rint(clamp((kv_in_k - float(k_mn_h)) * k_inv, 0.0f, 15.0f));
                        uint v_q = (uint)rint(clamp((kv_in_v - float(v_mn_h)) * v_inv, 0.0f, 15.0f));
                        s_kcur[tid] = fma(float(k_q), float(k_sc_h), float(k_mn_h));
                        s_vcur[tid] = fma(float(v_q), float(v_sc_h), float(v_mn_h));
                        uint k_q_hi = simd_shuffle_xor(k_q, 1u);
                        uint v_q_hi = simd_shuffle_xor(v_q, 1u);
                        if ((tid & 1u) == 0u) {
                            const ulong boff = ((ulong)kvh * (ulong)args.max_seq + (ulong)cur_pos) * (ulong)(MOE_HD / 2u) + (ulong)(tid >> 1);
                            ((device coherent(device) uchar*)L.k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                            ((device coherent(device) uchar*)L.v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
                        }
                        if (lane == 0u) {
                            const ulong sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
                            const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)cur_pos) * (ulong)(MOE_HD / 32u) + (ulong)sg;
                            ((device coherent(device) half2*)((device coherent(device) uchar*)L.k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                            ((device coherent(device) half2*)((device coherent(device) uchar*)L.v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
                        }
                    }
#elif MOE_KV_INT8
                    {
                        float k_am = simd_max((tid < MOE_HD) ? fabs(s_kcur[tid]) : 0.0f);
                        float v_am = simd_max((tid < MOE_HD) ? fabs(s_vcur[tid]) : 0.0f);
                        if (lane == 0u) { s_aux[sg] = k_am; s_aux[8u + sg] = v_am; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                            float vm = simd_max((lane < 8u) ? s_aux[8u + lane] : 0.0f);
                            if (lane == 0u) { s_aux[16u] = km; s_aux[17u] = vm; }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float k_max = s_aux[16u], v_max = s_aux[17u];
                        float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                        float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                        if (tid < MOE_HD) {
                            ((device coherent(device) char*)L.k_cache)[cur_off + tid] = (char)rint(clamp(s_kcur[tid] * k_inv, -127.0f, 127.0f));
                            ((device coherent(device) char*)L.v_cache)[cur_off + tid] = (char)rint(clamp(s_vcur[tid] * v_inv, -127.0f, 127.0f));
                        }
                        if (tid == 0u) {
                            const ulong sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)MOE_HD;
                            const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)cur_pos;
                            ((device coherent(device) float*)((device coherent(device) uchar*)L.k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
                            ((device coherent(device) float*)((device coherent(device) uchar*)L.v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
                        }
                    }
#else
                    if (tid < MOE_HD) {
                        L.k_cache[cur_off + tid] = half(s_kcur[tid]);
                        L.v_cache[cur_off + tid] = half(s_vcur[tid]);
                    }
#endif
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint sub = 0u; sub < MOE_GQA_RATIO; ++sub) {
                        const uint hq = kvh * MOE_GQA_RATIO + sub;
                        if (tid < MOE_HD) s_q[tid] = sc.q_tmp[hq * MOE_HD + tid];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
#if MOE_HAS_QK_NORM
                        {
#if MOE_QK_NORM_FULL
                            float sq = 0.0f;
                            for (uint d = tid; d < MOE_Q_DIM; d += 256u) {
                                float v = sc.q_tmp[d];
                                sq = fma(v, v, sq);
                            }
                            float ss = simd_sum(sq);
                            if (lane == 0u) s_aux[sg] = ss;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_Q_DIM) + args.eps);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid < MOE_HD) s_q[tid] *= s_scalar * float(L.q_norm[hq * MOE_HD + tid]);
#else
                            float sq = (tid < MOE_HD) ? (s_q[tid] * s_q[tid]) : 0.0f;
                            float ss = simd_sum(sq);
                            if (lane == 0u) s_aux[sg] = ss;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_HD) + args.eps);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid < MOE_HD) s_q[tid] *= s_scalar * float(L.q_norm[tid]);
#endif
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
#endif
                        if (tid < MOE_ROPE_HALF) {
                            float angle = float(cur_pos) * MOE_ROPE_INV_FREQ[tid];
                            float cs = cos(angle), sn = sin(angle);
                            float v0 = s_q[tid], v1 = s_q[tid + MOE_ROPE_HALF];
                            s_q[tid]                 = v0 * cs - v1 * sn;
                            s_q[tid + MOE_ROPE_HALF] = v1 * cs + v0 * sn;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        float q_reg[8];
                        float out_reg[8];
                        #pragma unroll
                        for (uint e = 0u; e < ELEMS; ++e) {
                            q_reg[e] = s_q[e * 32u + lane];
                            out_reg[e] = 0.0f;
                        }
                        float m_sg = -INFINITY;
                        float l_sg = 0.0f;

#if MOE_KV_Q4
                        const ulong kv_q4_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
                        const ulong kv_sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
                        device const coherent(device) half2* k_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)L.k_cache + kv_sc_base);
                        device const coherent(device) half2* v_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)L.v_cache + kv_sc_base);
#elif MOE_KV_INT8
                        const ulong kv_sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)MOE_HD;
                        device const coherent(device) float* k_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)L.k_cache + kv_sc_base);
                        device const coherent(device) float* v_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)L.v_cache + kv_sc_base);
#endif
                        for (uint t = sg; t <= cur_pos; t += 8u) {
                            float dot_qk = 0.0f;
                            float k_sc = 1.0f;
                            if (t == cur_pos) {
                                #pragma unroll
                                for (uint e = 0u; e < ELEMS; ++e) dot_qk = fma(q_reg[e], s_kcur[e * 32u + lane], dot_qk);
                            } else {
#if MOE_KV_Q4
                                device const coherent(device) uchar* kp = (device const coherent(device) uchar*)L.k_cache + kv_q4_head_off + (ulong)t * (ulong)(MOE_HD / 2u);
                                const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)t) * (ulong)ELEMS;
                                #pragma unroll
                                for (uint e = 0u; e < ELEMS; ++e) {
                                    half2 ksm = k_scales[soff + e];
                                    uchar kb = kp[e * 16u + (lane >> 1)];
                                    float kq = float((lane & 1u) == 0u ? (kb & 0xFu) : (kb >> 4));
                                    dot_qk = fma(q_reg[e], fma(kq, float(ksm.x), float(ksm.y)), dot_qk);
                                }
#elif MOE_KV_INT8
                                device const coherent(device) char* kp = (device const coherent(device) char*)L.k_cache + kv_head_off + (ulong)t * MOE_HD;
                                #pragma unroll
                                for (uint e = 0u; e < ELEMS; ++e) dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
                                k_sc = k_scales[(ulong)kvh * (ulong)args.max_seq + (ulong)t];
#else
                                device const coherent(device) half* kp = L.k_cache + kv_head_off + (ulong)t * MOE_HD;
                                #pragma unroll
                                for (uint e = 0u; e < ELEMS; ++e) dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
#endif
                            }
                            float score = simd_sum(dot_qk) * (attn_scale * k_sc);
                            float m_new = max(m_sg, score);
                            float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                            float w = exp(score - m_new);
                            l_sg = fma(l_sg, alpha, w);
                            if (t == cur_pos) {
                                #pragma unroll
                                for (uint e = 0u; e < ELEMS; ++e) out_reg[e] = fma(out_reg[e], alpha, w * s_vcur[e * 32u + lane]);
                            } else {
#if MOE_KV_Q4
                                device const coherent(device) uchar* vp = (device const coherent(device) uchar*)L.v_cache + kv_q4_head_off + (ulong)t * (ulong)(MOE_HD / 2u);
                                const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)t) * (ulong)ELEMS;
                                #pragma unroll
                                for (uint e = 0u; e < ELEMS; ++e) {
                                    half2 vsm = v_scales[soff + e];
                                    uchar vb = vp[e * 16u + (lane >> 1)];
                                    float vq = float((lane & 1u) == 0u ? (vb & 0xFu) : (vb >> 4));
                                    out_reg[e] = fma(out_reg[e], alpha, w * fma(vq, float(vsm.x), float(vsm.y)));
                                }
#elif MOE_KV_INT8
                                float wv = w * v_scales[(ulong)kvh * (ulong)args.max_seq + (ulong)t];
                                device const coherent(device) char* vp = (device const coherent(device) char*)L.v_cache + kv_head_off + (ulong)t * MOE_HD;
                                #pragma unroll
                                for (uint e = 0u; e < ELEMS; ++e) out_reg[e] = fma(out_reg[e], alpha, wv * float(vp[e * 32u + lane]));
#else
                                device const coherent(device) half* vp = L.v_cache + kv_head_off + (ulong)t * MOE_HD;
                                #pragma unroll
                                for (uint e = 0u; e < ELEMS; ++e) out_reg[e] = fma(out_reg[e], alpha, w * float(vp[e * 32u + lane]));
#endif
                            }
                            m_sg = m_new;
                        }

                        if (lane == 0u) { s_aux[sg] = m_sg; s_aux[8u + sg] = l_sg; }
                        #pragma unroll
                        for (uint e = 0u; e < ELEMS; ++e) s_out[sg * MOE_HD + e * 32u + lane] = out_reg[e];
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (sg == 0u) {
                            float gm = simd_max((lane < 8u) ? s_aux[lane] : -INFINITY);
                            float sc_l = (lane < 8u && s_aux[lane] != -INFINITY) ? (s_aux[8u + lane] * exp(s_aux[lane] - gm)) : 0.0f;
                            float gl = simd_sum(sc_l);
                            if (lane < 8u) s_aux[16u + lane] = (s_aux[lane] != -INFINITY && gl > 0.0f) ? (exp(s_aux[lane] - gm) / gl) : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const uint hd_groups = MOE_HD >> 6;
                        if (sg < hd_groups) {
                            uint idx0 = sg * 64u + lane * 2u;
                            float v0 = 0.0f, v1 = 0.0f;
                            #pragma unroll
                            for (uint s = 0u; s < 8u; ++s) {
                                float sw = s_aux[16u + s];
                                v0 = fma(s_out[s * MOE_HD + idx0],      sw, v0);
                                v1 = fma(s_out[s * MOE_HD + idx0 + 1u], sw, v1);
                            }
                            float gsum = simd_sum(v0 + v1);
                            #if MOE_QUANT_BITS == 8
        float p0 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
#endif
                            #if MOE_QUANT_BITS == 8
        float p1 = 1.0f;
#else
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
                            sc.attn_scaled[hq * MOE_HD + idx0]      = v0 * p0;
                            sc.attn_scaled[hq * MOE_HD + idx0 + 1u] = v1 * p1;
                            if (lane == 0u) sc.attn_gsum[hq * hd_groups + sg] = gsum;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            grid_barrier(bar, num_tgs, tid, my_epoch);

            // Stage 4: O-proj + residual -> sc.hidden
            {
#if MOE_USE_TG_Q
                for (uint g = sg; g < MOE_Q_GROUPS; g += 8u) {
                    uint idx0 = g * 64u + lane * 2u;
                    #if MOE_QUANT_BITS == 8
                    float ip0 = 1.0f;
                    float ip1 = 1.0f;
#else
                    float ip0 = ((lane & 1u) == 0u) ? 1.0f : 256.0f;
                    float ip1 = ((lane & 1u) == 0u) ? 16.0f : 4096.0f;
#endif
                    s_xh[g * 68u + lane * 2u]      = half(sc.attn_scaled[idx0] * ip0);
                    s_xh[g * 68u + lane * 2u + 1u] = half(sc.attn_scaled[idx0 + 1u] * ip1);
                    if (lane == 0u) s_gsum[g] = sc.attn_gsum[g];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
                for (uint rb = tgid * 8u; rb < MOE_H; rb += num_tgs * 8u) {
                    uint r = rb + sg;
                    if (r < MOE_H) {
                        device const uchar* rp = L.o_p + (ulong)r * q_row_bytes;
#if MOE_USE_TG_Q
                        float v = dot_q4_row_tg_h(rp, s_xh, s_gsum, MOE_Q_GROUPS, lane);
#else
                        float v = dot_q4_row_dev_coh(rp, sc.attn_scaled, sc.attn_gsum, MOE_Q_GROUPS, lane);
#endif
                        if (lane == 0u) sc.hidden[r] += v;
                    }
                }
            }
            grid_barrier(bar, num_tgs, tid, my_epoch);

            // Stage 5: Post-attention RMSNorm + FP16 Router GEMV
            moe_rmsnorm_to_tg_and_dev(
                sc.hidden, L.post_attention_layernorm, sc.x_raw, sc.x_scaled, sc.x_gsum,
                (tgid == 0u), true,
                args.eps, tid, sg, lane, s_aux, s_scalar, s_xh, s_gsum
            );
            grid_barrier(bar, num_tgs, tid, my_epoch);

            {
                const uint r_rows = MOE_NUM_EXPERTS + (MOE_HAS_SHARED_GATE ? 1u : 0u);
                for (uint rb = tgid * 8u; rb < r_rows; rb += num_tgs * 8u) {
                    uint r = rb + sg;
                    if (r < r_rows) {
                        device const half4* wp = (device const half4*)(L.router_w + (ulong)r * MOE_H);
                        device const coherent(device) float4* xp = (device const coherent(device) float4*)sc.x_raw;
                        float acc = 0.0f;
                        const uint h4 = MOE_H >> 2;
                        for (uint i = lane; i < h4; i += 32u) {
                            acc += dot(float4(wp[i]), xp[i]);
                        }
                        float v = simd_sum(acc);
                        if (lane == 0u) sc.router_logits[r] = v;
                    }
                }
            }
            grid_barrier(bar, num_tgs, tid, my_epoch);

            // Stage 6: Exact Softmax + Top-K Routing (TG0, SG0)
            if (tgid == 0u && sg == 0u) {
                float vals[16];
                uint  ids[16];
                uint  n_mine = 0u;
                float lmax = -INFINITY;
                for (uint e = lane; e < MOE_NUM_EXPERTS; e += 32u) {
                    float v = sc.router_logits[e];
                    vals[n_mine] = v;
                    ids[n_mine] = e;
                    lmax = max(lmax, v);
                    n_mine++;
                }
                float gmax = simd_max(lmax);
                float lsum = 0.0f;
                for (uint i = 0u; i < n_mine; ++i) {
                    vals[i] = exp(vals[i] - gmax);
                    lsum += vals[i];
                }
                float gsum_exp = simd_sum(lsum);
                float inv_sum = 1.0f / gsum_exp;
                for (uint i = 0u; i < n_mine; ++i) vals[i] *= inv_sum;

                float top_sum = 0.0f;
                for (uint k = 0u; k < MOE_TOP_K; ++k) {
                    float best_v = -INFINITY;
                    uint  best_i = 0xFFFFFFFFu;
                    for (uint i = 0u; i < n_mine; ++i) {
                        if (vals[i] > best_v || (vals[i] == best_v && ids[i] < best_i)) {
                            best_v = vals[i];
                            best_i = ids[i];
                        }
                    }
                    float g_best_v = simd_max(best_v);
                    uint cand_i = (best_v == g_best_v) ? best_i : 0xFFFFFFFFu;
                    uint g_best_i = simd_min(cand_i);
                    for (uint i = 0u; i < n_mine; ++i) {
                        if (ids[i] == g_best_i) vals[i] = -INFINITY;
                    }
                    if (lane == 0u) {
                        sc.top_ids[k] = g_best_i;
                        sc.top_weights[k] = g_best_v;
                    }
                    top_sum += g_best_v;
                }
                if (lane == 0u) {
#if MOE_NORM_TOPK
                    float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
                    for (uint k = 0u; k < MOE_TOP_K; ++k) sc.top_weights[k] *= inv_top;
#endif
#if MOE_HAS_SHARED_GATE
                    sc.shared_gate[0] = sigmoid_f(sc.router_logits[MOE_NUM_EXPERTS]);
#else
                    sc.shared_gate[0] = 1.0f;
#endif
                }
            }
            grid_barrier(bar, num_tgs, tid, my_epoch);

            // Cache top_ids / top_weights in TG SRAM (all TGs!)
            if (tid < MOE_TOP_K) {
                s_top_ids[tid] = sc.top_ids[tid];
                s_top_w[tid]   = sc.top_weights[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Stage 7A: Cooperative MoE Gate+Up+SwiGLU across all active experts (+ optional shared)
            {
                const uint routed_rows = MOE_TOP_K * MOE_INTER;
                const uint total_rows  = routed_rows + MOE_SHARED_INTER;
                for (uint rb = tgid * 8u; rb < total_rows; rb += num_tgs * 8u) {
                    uint r = rb + sg;
                    if (r < routed_rows) {
                        uint slot = r / MOE_INTER;
                        uint lr   = r - slot * MOE_INTER;
                        uint eid  = s_top_ids[slot];
                        device const uchar* pg = L.sw_gate_up_p + ((ulong)eid * MOE_INTER + lr) * gu_row_bytes;
                        device const uchar* pu = pg + h_row_bytes;
#if MOE_USE_TG_X
                        float gv = dot_q4_row_tg_h(pg, s_xh, s_gsum, MOE_H_GROUPS, lane);
                        float uv = dot_q4_row_tg_h(pu, s_xh, s_gsum, MOE_H_GROUPS, lane);
#else
                        float gv = dot_q4_row_dev_coh(pg, sc.x_scaled, sc.x_gsum, MOE_H_GROUPS, lane);
                        float uv = dot_q4_row_dev_coh(pu, sc.x_scaled, sc.x_gsum, MOE_H_GROUPS, lane);
#endif
                        if (lane == 0u) sc.inter[r] = silu_f(gv) * uv;
                    }
#if MOE_HAS_SHARED
                    else if (r < total_rows) {
                        uint lr = r - routed_rows;
                        device const uchar* pg = L.sh_gate_up_p + (ulong)lr * gu_row_bytes;
                        device const uchar* pu = pg + h_row_bytes;
#if MOE_USE_TG_X
                        float gv = dot_q4_row_tg_h(pg, s_xh, s_gsum, MOE_H_GROUPS, lane);
                        float uv = dot_q4_row_tg_h(pu, s_xh, s_gsum, MOE_H_GROUPS, lane);
#else
                        float gv = dot_q4_row_dev_coh(pg, sc.x_scaled, sc.x_gsum, MOE_H_GROUPS, lane);
                        float uv = dot_q4_row_dev_coh(pu, sc.x_scaled, sc.x_gsum, MOE_H_GROUPS, lane);
#endif
                        if (lane == 0u) sc.inter[r] = silu_f(gv) * uv;
                    }
#endif
                }
            }
            grid_barrier(bar, num_tgs, tid, my_epoch);

            // Stage 7B: Cooperative Pre-Scale inter -> inter_scaled, inter_gsum
            {
                const uint total_g = MOE_TOP_K * MOE_I_GROUPS + MOE_SH_GROUPS;
                for (uint gb = tgid * 8u; gb < total_g; gb += num_tgs * 8u) {
                    uint g = gb + sg;
                    if (g < total_g) {
                        uint idx0 = g * 64u + lane * 2u;
                        float v0 = sc.inter[idx0];
                        float v1 = sc.inter[idx0 + 1u];
                        float gsum = simd_sum(v0 + v1);
                        #if MOE_QUANT_BITS == 8
        float p0 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
#endif
                        #if MOE_QUANT_BITS == 8
        float p1 = 1.0f;
#else
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
                        sc.inter_scaled[idx0]      = v0 * p0;
                        sc.inter_scaled[idx0 + 1u] = v1 * p1;
                        if (lane == 0u) sc.inter_gsum[g] = gsum;
                    }
                }
            }
            grid_barrier(bar, num_tgs, tid, my_epoch);

            // Stage 8: Cooperative MoE Down + Weighted Reduce + Residual Add -> sc.hidden
            {
#if MOE_HAS_SHARED
                const float sh_gate = sc.shared_gate[0];
                const ulong sh_row_bytes = (ulong)MOE_SH_GROUPS * MOE_GROUP_BYTES;
#endif
                for (uint rb = tgid * 8u; rb < MOE_H; rb += num_tgs * 8u) {
                    uint r = rb + sg;
                    if (r < MOE_H) {
                        float sum = 0.0f;
                        for (uint k = 0u; k < MOE_TOP_K; ++k) {
                            uint eid = s_top_ids[k];
                            device const uchar* dp = L.sw_down_p + ((ulong)eid * MOE_H + r) * i_row_bytes;
                            float d = dot_q4_row_dev_coh(
                                dp,
                                sc.inter_scaled + (ulong)k * MOE_INTER,
                                sc.inter_gsum + (ulong)k * MOE_I_GROUPS,
                                MOE_I_GROUPS,
                                lane
                            );
                            sum = fma(s_top_w[k], d, sum);
                        }
#if MOE_HAS_SHARED
                        {
                            device const uchar* dp = L.sh_down_p + (ulong)r * sh_row_bytes;
                            float d = dot_q4_row_dev_coh(
                                dp,
                                sc.inter_scaled + (ulong)(MOE_TOP_K * MOE_INTER),
                                sc.inter_gsum + (ulong)(MOE_TOP_K * MOE_I_GROUPS),
                                MOE_SH_GROUPS,
                                lane
                            );
                            sum = fma(sh_gate, d, sum);
                        }
#endif
                        if (lane == 0u) sc.hidden[r] += sum;
                    }
                }
            }
            grid_barrier(bar, num_tgs, tid, my_epoch);
        }

        // Final RMSNorm
        moe_rmsnorm_to_tg_and_dev(
            sc.hidden, sc.final_norm_w, sc.x_raw, sc.final_scaled, sc.final_gsum,
            (tgid == 0u), false,
            args.eps, tid, sg, lane, s_aux, s_scalar, s_xh, s_gsum
        );

        if (!do_lm) {
            return;
        }
#if MOE_USE_TG_X == 0
        grid_barrier(bar, num_tgs, tid, my_epoch);
#endif

        // Fused LM Head + Argmax across all persistent TGs!
        {
            const uint V = args.vocab_size;
            float best_v = -INFINITY;
            uint  best_i = 0u;
            for (uint rb = tgid * 8u; rb < V; rb += num_tgs * 8u) {
                uint row = rb + sg;
                if (row < V) {
                    device const uchar* rp = sc.lm_p + (ulong)row * h_row_bytes;
#if MOE_USE_TG_X
                    float v = dot_q4_row_tg_h(rp, s_xh, s_gsum, MOE_H_GROUPS, lane);
#else
                    float v = dot_q4_row_dev_coh(rp, sc.final_scaled, sc.final_gsum, MOE_H_GROUPS, lane);
#endif
                    if (lane == 0u) {
                        if (write_logits) sc.logits[row] = v;
                        if (v > best_v || (v == best_v && row < best_i)) {
                            best_v = v;
                            best_i = row;
                        }
                    }
                }
            }
            if (lane == 0u) { s_aux[sg] = best_v; s_aux[8u + sg] = as_type<float>(best_i); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float bv = (lane < 8u) ? s_aux[lane] : -INFINITY;
                uint  bi = (lane < 8u) ? as_type<uint>(s_aux[8u + lane]) : 0xFFFFFFFFu;
                float mv = simd_max(bv);
                uint ci = (bv == mv) ? bi : 0xFFFFFFFFu;
                uint mi = simd_min(ci);
                if (lane == 0u) {
                    sc.part_val[tgid] = mv;
                    sc.part_idx[tgid] = mi;
                }
            }
        }
        grid_barrier(bar, num_tgs, tid, my_epoch);

        if (tgid == 0u && sg == 0u) {
            float bv = -INFINITY;
            uint  bi = 0xFFFFFFFFu;
            for (uint i = lane; i < num_tgs; i += 32u) {
                float v = sc.part_val[i];
                uint idx = sc.part_idx[i];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            float mv = simd_max(bv);
            uint ci = (bv == mv) ? bi : 0xFFFFFFFFu;
            uint mi = simd_min(ci);
            if (lane == 0u) {
                sc.out_id[0] = mi;
                sc.out_val[0] = mv;
                if (steps > 1u) {
                    sc.burst_tokens[step] = mi;
                    sc.burst_count[0] = step + 1u;
                    sc.burst_next_tok[0] = mi;
                }
            }
        }
        if (steps > 1u) {
            grid_barrier(bar, num_tgs, tid, my_epoch);
            uint nxt = sc.burst_next_tok[0];
            if (nxt == args.eos0 || nxt == args.eos1 || nxt == args.eos2) {
                return;
            }
            cur_tok = nxt;
            cur_pos += 1u;
        }
    }
}

// ============================================================================
// 2. Batched Prefill & Spec Verify Kernels
// ============================================================================

kernel void moe_embed_batch(
    device const uchar*     embed_p   [[buffer(0)]],
    device const uint*      token_ids [[buffer(1)]],
    device float*           out       [[buffer(2)]],
    constant MoeBatchArgs&  args      [[buffer(3)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= args.b) return;
    const ulong tok = (ulong)token_ids[b];
    const ulong row_bytes = (ulong)MOE_H_GROUPS * MOE_GROUP_BYTES;
    const ulong sb_bytes  = (ulong)MOE_H_GROUPS * 4ul;
    device const uchar* ep = embed_p + tok * row_bytes;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)ep;
    device const uchar* w_bytes = ep + sb_bytes;
    device float* dst = out + (ulong)b * MOE_H;
    const uint total_words = MOE_H >> 3;
    for (uint wi = tid; wi < total_words; wi += 256u) {
        uint g = wi >> 3;
        SB2_TYPE sb = sbp[g];
        float sv = float(sb.x), bv = float(sb.y);
        uint base = wi * 8u;
#if MOE_QUANT_BITS == 8
        device const uchar* qp = w_bytes + base;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) dst[base + j] = fma(float(qp[j]), sv, bv);
#else
        uint word = ((device const uint*)w_bytes)[wi];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) dst[base + j] = fma(float((word >> (j * 4u)) & 0xFu), sv, bv);
#endif
    }
}

kernel void moe_rmsnorm_batch(
    device const float*     hidden   [[buffer(0)]],
    device const SB_TYPE*   norm_w   [[buffer(1)]],
    device float*           x_raw    [[buffer(2)]],
    device float*           x_scaled [[buffer(3)]],
    device float*           x_gsum   [[buffer(4)]],
    constant MoeBatchArgs&  args     [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float s_aux[8];
    threadgroup float s_scalar;
    const uint b = tgid;
    if (b >= args.b) return;
    device const float* src = hidden + (ulong)b * MOE_H;
    device float* dst_r = x_raw    + (ulong)b * MOE_H;
    device float* dst_s = x_scaled + (ulong)b * MOE_H;
    device float* dst_g = x_gsum   + (ulong)b * MOE_H_GROUPS;

    float sq = 0.0f;
    for (uint i = tid; i < MOE_H; i += 256u) {
        float v = src[i];
        sq = fma(v, v, sq);
    }
    float ssq = simd_sum(sq);
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(t / float(MOE_H) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_scalar;

    for (uint g = sg; g < MOE_H_GROUPS; g += 8u) {
        uint idx0 = g * 64u + lane * 2u;
        float v0 = src[idx0]      * inv_rms * float(norm_w[idx0]);
        float v1 = src[idx0 + 1u] * inv_rms * float(norm_w[idx0 + 1u]);
        dst_r[idx0]      = v0;
        dst_r[idx0 + 1u] = v1;
        float gsum = simd_sum(v0 + v1);
        #if MOE_QUANT_BITS == 8
        float p0 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
#endif
        #if MOE_QUANT_BITS == 8
        float p1 = 1.0f;
#else
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
        dst_s[idx0]      = v0 * p0;
        dst_s[idx0 + 1u] = v1 * p1;
        if (lane == 0u) dst_g[g] = gsum;
    }
}

// Hardware-MMA tiled Q4 GEMM (BM=64 x BN=64 x BK=32, bank-free stride=40)
kernel void moe_q4_gemm_mma(
    device const uchar*     w_p      [[buffer(0)]],
    device const float*     x        [[buffer(1)]],
    device const SB_TYPE*   bias_p   [[buffer(2)]],
    device float*           out      [[buffer(3)]],
    constant MoeBatchArgs&  args     [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint ST = 40u;
    threadgroup half  s_w[64 * ST];
    threadgroup half  s_x[64 * ST];
    threadgroup float s_out[8 * 64];

    const uint row_base = tgid.x * 64u;
    const uint tok_base = tgid.y * 64u;
    if (row_base >= args.m || tok_base >= args.b) return;

    const uint num_groups = args.k >> 6;
    const ulong sb_bytes  = (ulong)num_groups * 4ul;
    const ulong row_bytes = (ulong)num_groups * MOE_GROUP_BYTES;
    const uint r_loc = tid >> 2;
    const uint k_qtr = tid & 3u;

    simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint global_r = row_base + r_loc;
    const uint global_t = tok_base + r_loc;
    const bool r_valid = (global_r < args.m);
    const bool t_valid = (global_t < args.b);
    device const uchar* r_ptr = r_valid ? (w_p + (ulong)global_r * row_bytes) : w_p;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const uint m_off = sg_m * 16u;
    const uint n_sg_off = sg_n * 32u;

    for (uint g = 0u; g < num_groups; ++g) {
        const SB2_TYPE sb = r_valid ? ((device const SB2_TYPE*)r_ptr)[g] : SB2_TYPE(0);
        const float sc = float(sb.x), bi = float(sb.y);
        device const uchar* gp = r_ptr + sb_bytes + (ulong)g * MOE_W_STRIDE;

        #pragma unroll
        for (uint hg = 0u; hg < 2u; ++hg) {
            threadgroup half* wd = s_w + r_loc * ST + k_qtr * 8u;
            if (r_valid) {
                moe_unpack_w8_to_half(gp, hg * 4u + k_qtr, sc, bi, wd);
            } else {
                ((threadgroup half4*)wd)[0] = half4(0);
                ((threadgroup half4*)wd)[1] = half4(0);
            }
            threadgroup half4* xd = (threadgroup half4*)(s_x + r_loc * ST + k_qtr * 8u);
            if (t_valid) {
                device const float4* xs = (device const float4*)(x + (ulong)global_t * args.k + (ulong)g * 64ul + (ulong)(hg * 32u + k_qtr * 8u));
                xd[0] = half4(xs[0]);
                xd[1] = half4(xs[1]);
            } else {
                xd[0] = half4(0); xd[1] = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 mw0, mw1;
                simdgroup_load(mw0, s_w + (m_off + 0u) * ST + kk, ST);
                simdgroup_load(mw1, s_w + (m_off + 8u) * ST + kk, ST);
                simdgroup_half8x8 mx0, mx1, mx2, mx3;
                simdgroup_load(mx0, s_x + (n_sg_off +  0u) * ST + kk, ST, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x + (n_sg_off +  8u) * ST + kk, ST, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + (n_sg_off + 16u) * ST + kk, ST, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + (n_sg_off + 24u) * ST + kk, ST, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(a0, mw0, mx0, a0);
                simdgroup_multiply_accumulate(a1, mw0, mx1, a1);
                simdgroup_multiply_accumulate(a2, mw0, mx2, a2);
                simdgroup_multiply_accumulate(a3, mw0, mx3, a3);
                simdgroup_multiply_accumulate(b0, mw1, mx0, b0);
                simdgroup_multiply_accumulate(b1, mw1, mx1, b1);
                simdgroup_multiply_accumulate(b2, mw1, mx2, b2);
                simdgroup_multiply_accumulate(b3, mw1, mx3, b3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* so = s_out + sg * 64u;
    const uint lane = tid & 31u;
    for (uint sub_m = 0u; sub_m < 2u; ++sub_m) {
        const uint rm = m_off + sub_m * 8u;
        for (uint c = 0u; c < 4u; ++c) {
            if (sub_m == 0u) {
                if (c == 0u)      simdgroup_store(a0, so, 8);
                else if (c == 1u) simdgroup_store(a1, so, 8);
                else if (c == 2u) simdgroup_store(a2, so, 8);
                else              simdgroup_store(a3, so, 8);
            } else {
                if (c == 0u)      simdgroup_store(b0, so, 8);
                else if (c == 1u) simdgroup_store(b1, so, 8);
                else if (c == 2u) simdgroup_store(b2, so, 8);
                else              simdgroup_store(b3, so, 8);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint n_off = n_sg_off + c * 8u;
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                const uint idx = lane + p * 32u;
                const uint rr = row_base + rm + (idx >> 3);
                const uint tt = tok_base + n_off + (idx & 7u);
                if (rr < args.m && tt < args.b) {
                    const float bv = (args.has_bias != 0u) ? float(bias_p[rr]) : 0.0f;
                    const ulong dst_i = (ulong)tt * args.m + rr;
                    if (args.add_residual != 0u) out[dst_i] += so[idx] + bv;
                    else                         out[dst_i]  = so[idx] + bv;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void moe_q4_matmul_batch(
    device const uchar*     w_p      [[buffer(0)]],
    device const float*     x_scaled [[buffer(1)]],
    device const float*     x_gsum   [[buffer(2)]],
    device const SB_TYPE*   bias_p   [[buffer(3)]],
    device float*           out      [[buffer(4)]],
    constant MoeBatchArgs&  args     [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 8u + sg;
    if (row >= args.m) return;
    const uint b0 = tgid.y * 8u;
    if (b0 >= args.b) return;
    const uint bn = min(8u, args.b - b0);
    const uint G = args.k >> 6;
    const ulong row_bytes = (ulong)G * MOE_GROUP_BYTES;
    const ulong sb_bytes = (ulong)G * 4ul;
    device const uchar* rp = w_p + (ulong)row * row_bytes;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)rp;
    device const uchar* wp = rp + sb_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint g = lane; g < G; g += 32u) {
        device const uchar* gp = wp + (ulong)g * MOE_W_STRIDE;
        SB2_TYPE sb = sbp[g];
        float sc_w = float(sb.x), bi_w = float(sb.y);
#if MOE_QUANT_BITS == 8
        device const uchar4* q = (device const uchar4*)gp;
        float4 w0  = float4(q[0]),  w1  = float4(q[1]),  w2  = float4(q[2]),  w3  = float4(q[3]);
        float4 w4  = float4(q[4]),  w5  = float4(q[5]),  w6  = float4(q[6]),  w7  = float4(q[7]);
        float4 w8  = float4(q[8]),  w9  = float4(q[9]),  w10 = float4(q[10]), w11 = float4(q[11]);
        float4 w12 = float4(q[12]), w13 = float4(q[13]), w14 = float4(q[14]), w15 = float4(q[15]);
        for (uint j = 0u; j < bn; ++j) {
            uint b = b0 + j;
            device const float4* xp = (device const float4*)(x_scaled + (ulong)b * args.k + (ulong)g * 64ul);
            float4 s = float4(0.0f);
            s = fma(w0, xp[0], s); s = fma(w1, xp[1], s); s = fma(w2, xp[2], s); s = fma(w3, xp[3], s);
            s = fma(w4, xp[4], s); s = fma(w5, xp[5], s); s = fma(w6, xp[6], s); s = fma(w7, xp[7], s);
            s = fma(w8, xp[8], s); s = fma(w9, xp[9], s); s = fma(w10, xp[10], s); s = fma(w11, xp[11], s);
            s = fma(w12, xp[12], s); s = fma(w13, xp[13], s); s = fma(w14, xp[14], s); s = fma(w15, xp[15], s);
            acc[j] += fma(sc_w, (s.x + s.y) + (s.z + s.w), bi_w * x_gsum[(ulong)b * G + g]);
        }
#else
        uint4 wa = *(device const uint4*)gp;
        uint4 wb = *(device const uint4*)(gp + 16ul);
        for (uint j = 0u; j < bn; ++j) {
            uint b = b0 + j;
            device const float4* xp = (device const float4*)(x_scaled + (ulong)b * args.k + (ulong)g * 64ul);
            acc[j] += fma(sc_w, acc_8words_dev(wa, wb, xp), bi_w * x_gsum[(ulong)b * G + g]);
        }
#endif
    }
    float bv = (args.has_bias != 0u) ? float(bias_p[row]) : 0.0f;
    for (uint j = 0u; j < bn; ++j) {
        float v = simd_sum(acc[j]) + bv;
        if (lane == 0u) {
            ulong idx = (ulong)(b0 + j) * args.m + row;
            if (args.add_residual != 0u) out[idx] += v;
            else                         out[idx]  = v;
        }
    }
}

kernel void moe_attn_prep_batch(
    device const float*     q_tmp   [[buffer(0)]],
    device const float*     k_tmp   [[buffer(1)]],
    device const float*     v_tmp   [[buffer(2)]],
    device const SB_TYPE*   q_norm  [[buffer(3)]],
    device const SB_TYPE*   k_norm  [[buffer(4)]],
    device float*           q_rope  [[buffer(5)]],
    device half*            k_cache [[buffer(6)]],
    device half*            v_cache [[buffer(7)]],
    constant MoeBatchArgs&  args    [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float buf[MOE_HD];
    threadgroup float s_aux[8];
    threadgroup float s_scalar;
    const uint head_idx = tgid.x;
    const uint b = tgid.y;
    if (b >= args.b) return;
    const uint pos = args.start_pos + b;

    if (head_idx < MOE_NH) {
        if (tid < MOE_HD) buf[tid] = q_tmp[(ulong)b * MOE_Q_DIM + head_idx * MOE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if MOE_HAS_QK_NORM
        if (args.has_bias != 0u) {
#if MOE_QK_NORM_FULL
            device const float* q_row = q_tmp + (ulong)b * MOE_Q_DIM;
            float sq = 0.0f;
            for (uint d = tid; d < MOE_Q_DIM; d += 256u) {
                float v = q_row[d];
                sq = fma(v, v, sq);
            }
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_Q_DIM) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < MOE_HD) buf[tid] *= s_scalar * float(q_norm[head_idx * MOE_HD + tid]);
#else
            float sq = (tid < MOE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < MOE_HD) buf[tid] *= s_scalar * float(q_norm[tid]);
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
        if (tid < MOE_ROPE_HALF) {
            float angle = float(pos) * MOE_ROPE_INV_FREQ[tid];
            float cs = cos(angle), sn = sin(angle);
            float v0 = buf[tid], v1 = buf[tid + MOE_ROPE_HALF];
            buf[tid]                 = v0 * cs - v1 * sn;
            buf[tid + MOE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MOE_HD) q_rope[(ulong)b * MOE_Q_DIM + head_idx * MOE_HD + tid] = buf[tid];
    } else {
        const uint kvh = head_idx - MOE_NH;
        if (kvh >= MOE_NKV) return;
        if (tid < MOE_HD) buf[tid] = k_tmp[(ulong)b * MOE_KV_DIM + kvh * MOE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if MOE_HAS_QK_NORM
        if (args.has_bias != 0u) {
#if MOE_QK_NORM_FULL
            device const float* k_row = k_tmp + (ulong)b * MOE_KV_DIM;
            float sq = 0.0f;
            for (uint d = tid; d < MOE_KV_DIM; d += 256u) {
                float v = k_row[d];
                sq = fma(v, v, sq);
            }
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_KV_DIM) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < MOE_HD) buf[tid] *= s_scalar * float(k_norm[kvh * MOE_HD + tid]);
#else
            float sq = (tid < MOE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < MOE_HD) buf[tid] *= s_scalar * float(k_norm[tid]);
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
        if (tid < MOE_ROPE_HALF) {
            float angle = float(pos) * MOE_ROPE_INV_FREQ[tid];
            float cs = cos(angle), sn = sin(angle);
            float v0 = buf[tid], v1 = buf[tid + MOE_ROPE_HALF];
            buf[tid]                 = v0 * cs - v1 * sn;
            buf[tid + MOE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong kv_off = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)MOE_HD;
#if MOE_KV_Q4
        if (tid < MOE_HD) {
            float kv_in_k = buf[tid];
            float kv_in_v = v_tmp[(ulong)b * MOE_KV_DIM + kvh * MOE_HD + tid];
            float k_min = clamp(simd_min(kv_in_k), -65000.0f, 65000.0f);
            float k_max = clamp(simd_max(kv_in_k), -65000.0f, 65000.0f);
            float v_min = clamp(simd_min(kv_in_v), -65000.0f, 65000.0f);
            float v_max = clamp(simd_max(kv_in_v), -65000.0f, 65000.0f);
            half k_sc_h = half((k_max - k_min > 1e-12f) ? ((k_max - k_min) * (1.0f / 15.0f)) : 0.0f);
            half k_mn_h = half(k_min);
            half v_sc_h = half((v_max - v_min > 1e-12f) ? ((v_max - v_min) * (1.0f / 15.0f)) : 0.0f);
            half v_mn_h = half(v_min);
            float k_inv = (float(k_sc_h) > 1e-12f) ? (1.0f / float(k_sc_h)) : 0.0f;
            float v_inv = (float(v_sc_h) > 1e-12f) ? (1.0f / float(v_sc_h)) : 0.0f;
            uint k_q = (uint)rint(clamp((kv_in_k - float(k_mn_h)) * k_inv, 0.0f, 15.0f));
            uint v_q = (uint)rint(clamp((kv_in_v - float(v_mn_h)) * v_inv, 0.0f, 15.0f));
            uint k_q_hi = simd_shuffle_xor(k_q, 1u);
            uint v_q_hi = simd_shuffle_xor(v_q, 1u);
            if ((tid & 1u) == 0u) {
                const ulong boff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)(MOE_HD / 2u) + (ulong)(tid >> 1);
                ((device uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                ((device uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
            }
            if (lane == 0u) {
                const ulong sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
                const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)(MOE_HD / 32u) + (ulong)sg;
                ((device half2*)((device uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                ((device half2*)((device uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
            }
        }
#elif MOE_KV_INT8
        float kv_v = (tid < MOE_HD) ? v_tmp[(ulong)b * MOE_KV_DIM + kvh * MOE_HD + tid] : 0.0f;
        float k_am = simd_max((tid < MOE_HD) ? fabs(buf[tid]) : 0.0f);
        float v_am = simd_max(fabs(kv_v));
        if (lane == 0u) { s_aux[sg] = k_am; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = km;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_max = s_scalar;
        if (lane == 0u) { s_aux[sg] = v_am; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float vm = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = vm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v_max = s_scalar;
        float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
        float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
        if (tid < MOE_HD) {
            ((device char*)k_cache)[kv_off + tid] = (char)rint(clamp(buf[tid] * k_inv, -127.0f, 127.0f));
            ((device char*)v_cache)[kv_off + tid] = (char)rint(clamp(kv_v * v_inv, -127.0f, 127.0f));
        }
        if (tid == 0u) {
            const ulong sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)MOE_HD;
            const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)pos;
            ((device float*)((device uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
            ((device float*)((device uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
        }
#else
        if (tid < MOE_HD) {
            k_cache[kv_off + tid] = half(buf[tid]);
            v_cache[kv_off + tid] = half(v_tmp[(ulong)b * MOE_KV_DIM + kvh * MOE_HD + tid]);
        }
#endif
    }
}

kernel void moe_gqa_batch(
    device const float*     q_rope      [[buffer(0)]],
    device const half*      k_cache     [[buffer(1)]],
    device const half*      v_cache     [[buffer(2)]],
    device float*           attn_out    [[buffer(3)]],
    device float*           attn_gsum   [[buffer(4)]],
    constant MoeBatchArgs&  args        [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup float s_q[MOE_HD];
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_w[8];

    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= MOE_NH || b >= args.b) return;
    const uint kvh = h / MOE_GQA_RATIO;
    const uint cur_pos = args.start_pos + b;
    const float attn_scale = rsqrt(float(MOE_HD));
    if (tid < MOE_HD) s_q[tid] = q_rope[(ulong)b * MOE_Q_DIM + h * MOE_HD + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kv_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)MOE_HD;
    const uint ELEMS = MOE_HD / 32u;
    float q_reg[8], out_reg[8];
    #pragma unroll
    for (uint e = 0u; e < ELEMS; ++e) { q_reg[e] = s_q[e * 32u + lane]; out_reg[e] = 0.0f; }
    float m_sg = -INFINITY, l_sg = 0.0f;

#if MOE_KV_Q4
    const ulong kv_q4_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
    const ulong kv_sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
    device const half2* k_scales = (device const half2*)((device const uchar*)k_cache + kv_sc_base);
    device const half2* v_scales = (device const half2*)((device const uchar*)v_cache + kv_sc_base);
#elif MOE_KV_INT8
    const ulong kv_sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)MOE_HD;
    device const float* k_scales = (device const float*)((device const uchar*)k_cache + kv_sc_base);
    device const float* v_scales = (device const float*)((device const uchar*)v_cache + kv_sc_base);
#endif
    for (uint t = sg; t <= cur_pos; t += 8u) {
#if MOE_KV_Q4
        device const uchar* kp = (device const uchar*)k_cache + kv_q4_head_off + (ulong)t * (ulong)(MOE_HD / 2u);
        const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)t) * (ulong)ELEMS;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) {
            half2 ksm = k_scales[soff + e];
            uchar kb = kp[e * 16u + (lane >> 1)];
            float kq = float((lane & 1u) == 0u ? (kb & 0xFu) : (kb >> 4));
            dot_qk = fma(q_reg[e], fma(kq, float(ksm.x), float(ksm.y)), dot_qk);
        }
        float score = simd_sum(dot_qk) * attn_scale;
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const uchar* vp = (device const uchar*)v_cache + kv_q4_head_off + (ulong)t * (ulong)(MOE_HD / 2u);
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) {
            half2 vsm = v_scales[soff + e];
            uchar vb = vp[e * 16u + (lane >> 1)];
            float vq = float((lane & 1u) == 0u ? (vb & 0xFu) : (vb >> 4));
            out_reg[e] = fma(out_reg[e], alpha, w * fma(vq, float(vsm.x), float(vsm.y)));
        }
        m_sg = m_new;
#elif MOE_KV_INT8
        device const char* kp = (device const char*)k_cache + kv_head_off + (ulong)t * MOE_HD;
        const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)t;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
        float score = simd_sum(dot_qk) * (attn_scale * k_scales[soff]);
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        float wv = w * v_scales[soff];
        device const char* vp = (device const char*)v_cache + kv_head_off + (ulong)t * MOE_HD;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) out_reg[e] = fma(out_reg[e], alpha, wv * float(vp[e * 32u + lane]));
        m_sg = m_new;
#else
        device const half* kp = k_cache + kv_head_off + (ulong)t * MOE_HD;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
        float score = simd_sum(dot_qk) * attn_scale;
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const half* vp = v_cache + kv_head_off + (ulong)t * MOE_HD;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) out_reg[e] = fma(out_reg[e], alpha, w * float(vp[e * 32u + lane]));
        m_sg = m_new;
#endif
    }

    if (lane == 0u) { s_m[sg] = m_sg; s_l[sg] = l_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 8u) ? s_m[lane] : -INFINITY);
        float sc_l = (lane < 8u && s_m[lane] != -INFINITY) ? (s_l[lane] * exp(s_m[lane] - gm)) : 0.0f;
        float gl = simd_sum(sc_l);
        if (lane < 8u) s_w[lane] = (s_m[lane] != -INFINITY && gl > 0.0f) ? (exp(s_m[lane] - gm) / gl) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < MOE_HD) s_q[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float my_w = s_w[sg];
    for (uint s = 0u; s < 8u; ++s) {
        if (sg == s) {
            #pragma unroll
            for (uint e = 0u; e < ELEMS; ++e) s_q[e * 32u + lane] += out_reg[e] * my_w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint hd_groups = MOE_HD >> 6;
    const bool raw_mode = (args.add_residual != 0u);
    if (sg < hd_groups) {
        uint idx0 = sg * 64u + lane * 2u;
        float v0 = s_q[idx0], v1 = s_q[idx0 + 1u];
        ulong out_base = (ulong)b * MOE_Q_DIM + h * MOE_HD + idx0;
        if (raw_mode) {
            attn_out[out_base]      = v0;
            attn_out[out_base + 1u] = v1;
        } else {
            float gsum = simd_sum(v0 + v1);
            #if MOE_QUANT_BITS == 8
        float p0 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
#endif
            #if MOE_QUANT_BITS == 8
        float p1 = 1.0f;
#else
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
            attn_out[out_base]      = v0 * p0;
            attn_out[out_base + 1u] = v1 * p1;
            if (lane == 0u) attn_gsum[(ulong)b * MOE_Q_GROUPS + h * hd_groups + sg] = gsum;
        }
    }
}

// Batched FP16 Router + Exact Softmax + Top-K: Grid (B, 1, 1), TG (256, 1, 1)
kernel void moe_router_topk_batch(
    device const half*     router_w     [[buffer(0)]],
    device const float*    x_raw        [[buffer(1)]],
    device uint*           b_top_ids    [[buffer(2)]],
    device float*          b_top_w      [[buffer(3)]],
    device float*          b_sh_gate    [[buffer(4)]],
    constant MoeBatchArgs& args         [[buffer(5)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup float s_logits[MOE_NUM_EXPERTS + 1u];
    const uint b = tgid;
    if (b >= args.b) return;
    device const float4* xp = (device const float4*)(x_raw + (ulong)b * MOE_H);
    const uint h4 = MOE_H >> 2;
    const uint r_rows = MOE_NUM_EXPERTS + (MOE_HAS_SHARED_GATE ? 1u : 0u);
    for (uint r = sg; r < r_rows; r += 8u) {
        device const half4* wp = (device const half4*)(router_w + (ulong)r * MOE_H);
        float acc = 0.0f;
        for (uint i = lane; i < h4; i += 32u) acc += dot(float4(wp[i]), xp[i]);
        float v = simd_sum(acc);
        if (lane == 0u) s_logits[r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float vals[16];
        uint  ids[16];
        uint  n_mine = 0u;
        float lmax = -INFINITY;
        for (uint e = lane; e < MOE_NUM_EXPERTS; e += 32u) {
            float v = s_logits[e];
            vals[n_mine] = v;
            ids[n_mine] = e;
            lmax = max(lmax, v);
            n_mine++;
        }
        float gmax = simd_max(lmax);
        float lsum = 0.0f;
        for (uint i = 0u; i < n_mine; ++i) { vals[i] = exp(vals[i] - gmax); lsum += vals[i]; }
        float inv_sum = 1.0f / simd_sum(lsum);
        for (uint i = 0u; i < n_mine; ++i) vals[i] *= inv_sum;

        float top_sum = 0.0f;
        for (uint k = 0u; k < MOE_TOP_K; ++k) {
            float best_v = -INFINITY;
            uint  best_i = 0xFFFFFFFFu;
            for (uint i = 0u; i < n_mine; ++i) {
                if (vals[i] > best_v || (vals[i] == best_v && ids[i] < best_i)) {
                    best_v = vals[i]; best_i = ids[i];
                }
            }
            float g_best_v = simd_max(best_v);
            uint ci = (best_v == g_best_v) ? best_i : 0xFFFFFFFFu;
            uint g_best_i = simd_min(ci);
            for (uint i = 0u; i < n_mine; ++i) if (ids[i] == g_best_i) vals[i] = -INFINITY;
            if (lane == 0u) {
                b_top_ids[(ulong)b * MOE_TOP_K + k] = g_best_i;
                b_top_w[(ulong)b * MOE_TOP_K + k]   = g_best_v;
            }
            top_sum += g_best_v;
        }
        if (lane == 0u) {
#if MOE_NORM_TOPK
            float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
            for (uint k = 0u; k < MOE_TOP_K; ++k) b_top_w[(ulong)b * MOE_TOP_K + k] *= inv_top;
#endif
#if MOE_HAS_SHARED_GATE
            b_sh_gate[b] = sigmoid_f(s_logits[MOE_NUM_EXPERTS]);
#else
            b_sh_gate[b] = 1.0f;
#endif
        }
    }
}

// Batched MoE Gate+Up+SwiGLU: Grid (ceil((TOP_K*INTER + SH_INTER)/8), B, 1), TG (256, 1, 1)
kernel void moe_gate_up_batch(
    device const uchar*    sw_gu_p  [[buffer(0)]],
    device const uchar*    sh_gu_p  [[buffer(1)]],
    device const float*    x_scaled [[buffer(2)]],
    device const float*    x_gsum   [[buffer(3)]],
    device const uint*     b_ids    [[buffer(4)]],
    device float*          b_inter  [[buffer(5)]],
    constant MoeBatchArgs& args     [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.y;
    if (b >= args.b) return;
    const uint routed_rows = MOE_TOP_K * MOE_INTER;
    const uint total_rows  = routed_rows + MOE_SHARED_INTER;
    const uint r = tgid.x * 8u + sg;
    if (r >= total_rows) return;

    const ulong h_row_bytes  = (ulong)MOE_H_GROUPS * MOE_GROUP_BYTES;
    const ulong gu_row_bytes = h_row_bytes * 2ul;
    device const float* xs = x_scaled + (ulong)b * MOE_H;
    device const float* xg = x_gsum   + (ulong)b * MOE_H_GROUPS;

    device const uchar* pg;
    if (r < routed_rows) {
        uint slot = r / MOE_INTER;
        uint lr   = r - slot * MOE_INTER;
        uint eid  = b_ids[(ulong)b * MOE_TOP_K + slot];
        pg = sw_gu_p + ((ulong)eid * MOE_INTER + lr) * gu_row_bytes;
    } else {
        uint lr = r - routed_rows;
        pg = sh_gu_p + (ulong)lr * gu_row_bytes;
    }
    device const uchar* pu = pg + h_row_bytes;
    float gv = dot_q4_row_dev(pg, xs, xg, MOE_H_GROUPS, lane);
    float uv = dot_q4_row_dev(pu, xs, xg, MOE_H_GROUPS, lane);
    if (lane == 0u) b_inter[(ulong)b * total_rows + r] = silu_f(gv) * uv;
}

kernel void moe_prescale_inter_batch(
    device const float*    b_inter        [[buffer(0)]],
    device float*          b_inter_scaled [[buffer(1)]],
    device float*          b_inter_gsum   [[buffer(2)]],
    constant MoeBatchArgs& args           [[buffer(3)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= args.b) return;
    const uint total_rows = MOE_TOP_K * MOE_INTER + MOE_SHARED_INTER;
    const uint total_g    = MOE_TOP_K * MOE_I_GROUPS + MOE_SH_GROUPS;
    device const float* src = b_inter        + (ulong)b * total_rows;
    device float* dst_s     = b_inter_scaled + (ulong)b * total_rows;
    device float* dst_g     = b_inter_gsum   + (ulong)b * total_g;
    for (uint g = sg; g < total_g; g += 8u) {
        uint idx0 = g * 64u + lane * 2u;
        float v0 = src[idx0], v1 = src[idx0 + 1u];
        float gsum = simd_sum(v0 + v1);
        #if MOE_QUANT_BITS == 8
        float p0 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
#endif
        #if MOE_QUANT_BITS == 8
        float p1 = 1.0f;
#else
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
        dst_s[idx0]      = v0 * p0;
        dst_s[idx0 + 1u] = v1 * p1;
        if (lane == 0u) dst_g[g] = gsum;
    }
}

kernel void moe_down_reduce_batch(
    device const uchar*    sw_dn_p        [[buffer(0)]],
    device const uchar*    sh_dn_p        [[buffer(1)]],
    device const float*    b_inter_scaled [[buffer(2)]],
    device const float*    b_inter_gsum   [[buffer(3)]],
    device const uint*     b_ids          [[buffer(4)]],
    device const float*    b_w            [[buffer(5)]],
    device const float*    b_sh_gate      [[buffer(6)]],
    device float*          b_hidden       [[buffer(7)]],
    constant MoeBatchArgs& args           [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.y;
    const uint r = tgid.x * 8u + sg;
    if (b >= args.b || r >= MOE_H) return;
    const uint total_rows = MOE_TOP_K * MOE_INTER + MOE_SHARED_INTER;
    const uint total_g    = MOE_TOP_K * MOE_I_GROUPS + MOE_SH_GROUPS;
    const ulong i_row_bytes = (ulong)MOE_I_GROUPS * MOE_GROUP_BYTES;
    device const float* isc = b_inter_scaled + (ulong)b * total_rows;
    device const float* igs = b_inter_gsum   + (ulong)b * total_g;

    float sum = 0.0f;
    for (uint k = 0u; k < MOE_TOP_K; ++k) {
        uint eid = b_ids[(ulong)b * MOE_TOP_K + k];
        float w  = b_w[(ulong)b * MOE_TOP_K + k];
        device const uchar* dp = sw_dn_p + ((ulong)eid * MOE_H + r) * i_row_bytes;
        float d = dot_q4_row_dev(dp, isc + (ulong)k * MOE_INTER, igs + (ulong)k * MOE_I_GROUPS, MOE_I_GROUPS, lane);
        sum = fma(w, d, sum);
    }
#if MOE_HAS_SHARED
    {
        const ulong sh_row_bytes = (ulong)MOE_SH_GROUPS * MOE_GROUP_BYTES;
        device const uchar* dp = sh_dn_p + (ulong)r * sh_row_bytes;
        float d = dot_q4_row_dev(dp, isc + (ulong)(MOE_TOP_K * MOE_INTER), igs + (ulong)(MOE_TOP_K * MOE_I_GROUPS), MOE_SH_GROUPS, lane);
        sum = fma(b_sh_gate[b], d, sum);
    }
#endif
    if (lane == 0u) b_hidden[(ulong)b * MOE_H + r] += sum;
}

kernel void moe_lm_head_b1(
    device const uchar*  lm_p     [[buffer(0)]],
    device const float*  x_scaled [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        logits   [[buffer(3)]],
    constant MoeLmArgs&  args     [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.vocab_size) return;
    const ulong h_row_bytes = (ulong)MOE_H_GROUPS * MOE_GROUP_BYTES;
    float v = dot_q4_row_dev(lm_p + (ulong)row * h_row_bytes, x_scaled, x_gsum, MOE_H_GROUPS, lane);
    if (lane == 0u) logits[row] = v;
}

kernel void moe_lm_head_batch(
    device const uchar*  lm_p     [[buffer(0)]],
    device const float*  x_scaled [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        logits   [[buffer(3)]],
    constant MoeLmArgs&  args     [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.vocab_size) return;
    const ulong h_row_bytes = (ulong)MOE_H_GROUPS * MOE_GROUP_BYTES;
    const ulong sb_bytes = (ulong)MOE_H_GROUPS * 4ul;
    device const uchar* rp = lm_p + (ulong)row * h_row_bytes;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)rp;
    device const uchar* wp = rp + sb_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const uint B = min(8u, args.b);
    for (uint g = lane; g < MOE_H_GROUPS; g += 32u) {
        device const uchar* gp = wp + (ulong)g * MOE_W_STRIDE;
        SB2_TYPE sb = sbp[g];
        float sc_w = float(sb.x), bi_w = float(sb.y);
#if MOE_QUANT_BITS == 8
        device const uchar4* q = (device const uchar4*)gp;
        float4 w0  = float4(q[0]),  w1  = float4(q[1]),  w2  = float4(q[2]),  w3  = float4(q[3]);
        float4 w4  = float4(q[4]),  w5  = float4(q[5]),  w6  = float4(q[6]),  w7  = float4(q[7]);
        float4 w8  = float4(q[8]),  w9  = float4(q[9]),  w10 = float4(q[10]), w11 = float4(q[11]);
        float4 w12 = float4(q[12]), w13 = float4(q[13]), w14 = float4(q[14]), w15 = float4(q[15]);
        for (uint b = 0u; b < B; ++b) {
            device const float4* xp = (device const float4*)(x_scaled + (ulong)b * MOE_H + (ulong)g * 64ul);
            float4 s = float4(0.0f);
            s = fma(w0, xp[0], s); s = fma(w1, xp[1], s); s = fma(w2, xp[2], s); s = fma(w3, xp[3], s);
            s = fma(w4, xp[4], s); s = fma(w5, xp[5], s); s = fma(w6, xp[6], s); s = fma(w7, xp[7], s);
            s = fma(w8, xp[8], s); s = fma(w9, xp[9], s); s = fma(w10, xp[10], s); s = fma(w11, xp[11], s);
            s = fma(w12, xp[12], s); s = fma(w13, xp[13], s); s = fma(w14, xp[14], s); s = fma(w15, xp[15], s);
            acc[b] += fma(sc_w, (s.x + s.y) + (s.z + s.w), bi_w * x_gsum[(ulong)b * MOE_H_GROUPS + g]);
        }
#else
        uint4 wa = *(device const uint4*)gp;
        uint4 wb = *(device const uint4*)(gp + 16ul);
        for (uint b = 0u; b < B; ++b) {
            device const float4* xp = (device const float4*)(x_scaled + (ulong)b * MOE_H + (ulong)g * 64ul);
            acc[b] += fma(sc_w, acc_8words_dev(wa, wb, xp), bi_w * x_gsum[(ulong)b * MOE_H_GROUPS + g]);
        }
#endif
    }
    for (uint b = 0u; b < B; ++b) {
        float v = simd_sum(acc[b]);
        if (lane == 0u) logits[(ulong)b * args.vocab_size + row] = v;
    }
}

kernel void moe_argmax_part_b(
    device const float*  logits   [[buffer(0)]],
    device float*        part_val [[buffer(1)]],
    device uint*         part_idx [[buffer(2)]],
    constant MoeLmArgs&  args     [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    const uint b = tgid.y;
    const uint blk = tgid.x;
    if (b >= args.b) return;
    device const float* lg = logits + (ulong)b * args.vocab_size;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = blk * 256u + tid; i < args.vocab_size; i += 64u * 256u) {
        float v = lg[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    float mv = simd_max(bv);
    uint ci = (bv == mv) ? bi : 0xFFFFFFFFu;
    uint mi = simd_min(ci);
    if (lane == 0u) { s_v[sg] = mv; s_i[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sbv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  sbi = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
        float smv = simd_max(sbv);
        uint sci = (sbv == smv) ? sbi : 0xFFFFFFFFu;
        uint smi = simd_min(sci);
        if (lane == 0u) {
            part_val[b * 64u + blk] = smv;
            part_idx[b * 64u + blk] = smi;
        }
    }
}

kernel void moe_argmax_final_b(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device uint*        out_id   [[buffer(2)]],
    device float*       out_val  [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    float v0 = part_val[b * 64u + lane];
    uint  i0 = part_idx[b * 64u + lane];
    float v1 = part_val[b * 64u + 32u + lane];
    uint  i1 = part_idx[b * 64u + 32u + lane];
    float bv = (v1 > v0 || (v1 == v0 && i1 < i0)) ? v1 : v0;
    uint  bi = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
    float mv = simd_max(bv);
    uint ci = (bv == mv) ? bi : 0xFFFFFFFFu;
    uint mi = simd_min(ci);
    if (lane == 0u) {
        out_id[b] = mi;
        out_val[b] = mv;
    }
}

// ============================================================================
// Multi-Slot Continuous Batching Kernels for Standard MoE (B = 1..8)
// ============================================================================
struct MoeMultiSlotMeta {
    ulong k_caches[8];
    ulong v_caches[8];
    uint  slot_pos[8];
};

kernel void moe_attn_prep_multi_slot(
    device const float*         q_tmp  [[buffer(0)]],
    device const float*         k_tmp  [[buffer(1)]],
    device const float*         v_tmp  [[buffer(2)]],
    device const SB_TYPE*       q_norm [[buffer(3)]],
    device const SB_TYPE*       k_norm [[buffer(4)]],
    device float*               q_rope [[buffer(5)]],
    constant MoeMultiSlotMeta&  meta   [[buffer(6)]],
    constant MoeBatchArgs&      args   [[buffer(7)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    threadgroup float buf[MOE_HD];
    threadgroup float s_aux[8];
    threadgroup float s_scalar;
    const uint head_idx = tgid.x;
    const uint b = tgid.y;
    if (b >= args.b) return;
    const uint pos = meta.slot_pos[b];

    if (head_idx < MOE_NH) {
        if (tid < MOE_HD) buf[tid] = q_tmp[(ulong)b * MOE_Q_DIM + head_idx * MOE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if MOE_HAS_QK_NORM
        if (args.has_bias != 0u) {
#if MOE_QK_NORM_FULL
            device const float* q_row = q_tmp + (ulong)b * MOE_Q_DIM;
            float sq = 0.0f;
            for (uint d = tid; d < MOE_Q_DIM; d += 256u) { float v = q_row[d]; sq = fma(v, v, sq); }
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_Q_DIM) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < MOE_HD) buf[tid] *= s_scalar * float(q_norm[head_idx * MOE_HD + tid]);
#else
            float sq = (tid < MOE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < MOE_HD) buf[tid] *= s_scalar * float(q_norm[tid]);
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
        if (tid < MOE_ROPE_HALF) {
            float angle = float(pos) * MOE_ROPE_INV_FREQ[tid];
            float cs = cos(angle), sn = sin(angle);
            float v0 = buf[tid], v1 = buf[tid + MOE_ROPE_HALF];
            buf[tid]                 = v0 * cs - v1 * sn;
            buf[tid + MOE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MOE_HD) q_rope[(ulong)b * MOE_Q_DIM + head_idx * MOE_HD + tid] = buf[tid];
    } else {
        const uint kvh = head_idx - MOE_NH;
        if (kvh >= MOE_NKV) return;
        if (tid < MOE_HD) buf[tid] = k_tmp[(ulong)b * MOE_KV_DIM + kvh * MOE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if MOE_HAS_QK_NORM
        if (args.has_bias != 0u) {
#if MOE_QK_NORM_FULL
            device const float* k_row = k_tmp + (ulong)b * MOE_KV_DIM;
            float sq = 0.0f;
            for (uint d = tid; d < MOE_KV_DIM; d += 256u) { float v = k_row[d]; sq = fma(v, v, sq); }
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_KV_DIM) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < MOE_HD) buf[tid] *= s_scalar * float(k_norm[kvh * MOE_HD + tid]);
#else
            float sq = (tid < MOE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(MOE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < MOE_HD) buf[tid] *= s_scalar * float(k_norm[tid]);
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
        if (tid < MOE_ROPE_HALF) {
            float angle = float(pos) * MOE_ROPE_INV_FREQ[tid];
            float cs = cos(angle), sn = sin(angle);
            float v0 = buf[tid], v1 = buf[tid + MOE_ROPE_HALF];
            buf[tid]                 = v0 * cs - v1 * sn;
            buf[tid + MOE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device half* k_cache = (device half*)meta.k_caches[b];
        device half* v_cache = (device half*)meta.v_caches[b];
        const ulong kv_off = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)MOE_HD;
#if MOE_KV_Q4
        if (tid < MOE_HD) {
            float kv_in_k = buf[tid];
            float kv_in_v = v_tmp[(ulong)b * MOE_KV_DIM + kvh * MOE_HD + tid];
            float k_min = clamp(simd_min(kv_in_k), -65000.0f, 65000.0f);
            float k_max = clamp(simd_max(kv_in_k), -65000.0f, 65000.0f);
            float v_min = clamp(simd_min(kv_in_v), -65000.0f, 65000.0f);
            float v_max = clamp(simd_max(kv_in_v), -65000.0f, 65000.0f);
            half k_sc_h = half((k_max - k_min > 1e-12f) ? ((k_max - k_min) * (1.0f / 15.0f)) : 0.0f);
            half k_mn_h = half(k_min);
            half v_sc_h = half((v_max - v_min > 1e-12f) ? ((v_max - v_min) * (1.0f / 15.0f)) : 0.0f);
            half v_mn_h = half(v_min);
            float k_inv = (float(k_sc_h) > 1e-12f) ? (1.0f / float(k_sc_h)) : 0.0f;
            float v_inv = (float(v_sc_h) > 1e-12f) ? (1.0f / float(v_sc_h)) : 0.0f;
            uint k_q = (uint)rint(clamp((kv_in_k - float(k_mn_h)) * k_inv, 0.0f, 15.0f));
            uint v_q = (uint)rint(clamp((kv_in_v - float(v_mn_h)) * v_inv, 0.0f, 15.0f));
            uint k_q_hi = simd_shuffle_xor(k_q, 1u);
            uint v_q_hi = simd_shuffle_xor(v_q, 1u);
            if ((tid & 1u) == 0u) {
                const ulong boff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)(MOE_HD / 2u) + (ulong)(tid >> 1);
                ((device uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                ((device uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
            }
            if (lane == 0u) {
                const ulong sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
                const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)(MOE_HD / 32u) + (ulong)sg;
                ((device half2*)((device uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                ((device half2*)((device uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
            }
        }
#elif MOE_KV_INT8
        float kv_v = (tid < MOE_HD) ? v_tmp[(ulong)b * MOE_KV_DIM + kvh * MOE_HD + tid] : 0.0f;
        float k_am = simd_max((tid < MOE_HD) ? fabs(buf[tid]) : 0.0f);
        float v_am = simd_max(fabs(kv_v));
        if (lane == 0u) { s_aux[sg] = k_am; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = km;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_max = s_scalar;
        if (lane == 0u) { s_aux[sg] = v_am; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float vm = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = vm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v_max = s_scalar;
        float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
        float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
        if (tid < MOE_HD) {
            ((device char*)k_cache)[kv_off + tid] = (char)rint(clamp(buf[tid] * k_inv, -127.0f, 127.0f));
            ((device char*)v_cache)[kv_off + tid] = (char)rint(clamp(kv_v * v_inv, -127.0f, 127.0f));
        }
        if (tid == 0u) {
            const ulong sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)MOE_HD;
            const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)pos;
            ((device float*)((device uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
            ((device float*)((device uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
        }
#else
        if (tid < MOE_HD) {
            k_cache[kv_off + tid] = half(buf[tid]);
            v_cache[kv_off + tid] = half(v_tmp[(ulong)b * MOE_KV_DIM + kvh * MOE_HD + tid]);
        }
#endif
    }
}

kernel void moe_gqa_multi_slot(
    device const float*        q_rope    [[buffer(0)]],
    constant MoeMultiSlotMeta& meta      [[buffer(1)]],
    device float*              attn_out  [[buffer(2)]],
    device float*              attn_gsum [[buffer(3)]],
    constant MoeBatchArgs&     args      [[buffer(4)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float s_q[MOE_HD];
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_w[8];

    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= MOE_NH || b >= args.b) return;
    const uint kvh = h / MOE_GQA_RATIO;
    const uint cur_pos = meta.slot_pos[b];
    const float attn_scale = rsqrt(float(MOE_HD));
    device const half* k_cache = (device const half*)meta.k_caches[b];
    device const half* v_cache = (device const half*)meta.v_caches[b];

    if (tid < MOE_HD) s_q[tid] = q_rope[(ulong)b * MOE_Q_DIM + h * MOE_HD + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kv_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)MOE_HD;
    const uint ELEMS = MOE_HD / 32u;
    float q_reg[8];
    float out_reg[8];
    #pragma unroll
    for (uint e = 0u; e < ELEMS; ++e) {
        q_reg[e] = s_q[e * 32u + lane];
        out_reg[e] = 0.0f;
    }
    float m_sg = -INFINITY, l_sg = 0.0f;

#if MOE_KV_Q4
    const ulong kv_q4_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
    const ulong kv_sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)(MOE_HD / 2u);
    device const half2* k_scales = (device const half2*)((device const uchar*)k_cache + kv_sc_base);
    device const half2* v_scales = (device const half2*)((device const uchar*)v_cache + kv_sc_base);
#elif MOE_KV_INT8
    const ulong kv_sc_base = (ulong)MOE_NKV * (ulong)args.max_seq * (ulong)MOE_HD;
    device const float* k_scales = (device const float*)((device const uchar*)k_cache + kv_sc_base);
    device const float* v_scales = (device const float*)((device const uchar*)v_cache + kv_sc_base);
#endif
    for (uint t = sg; t <= cur_pos; t += 8u) {
#if MOE_KV_Q4
        device const uchar* kp = (device const uchar*)k_cache + kv_q4_head_off + (ulong)t * (ulong)(MOE_HD / 2u);
        const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)t) * (ulong)ELEMS;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) {
            half2 ksm = k_scales[soff + e];
            uchar kb = kp[e * 16u + (lane >> 1)];
            float kq = float((lane & 1u) == 0u ? (kb & 0xFu) : (kb >> 4));
            dot_qk = fma(q_reg[e], fma(kq, float(ksm.x), float(ksm.y)), dot_qk);
        }
        float score = simd_sum(dot_qk) * attn_scale;
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const uchar* vp = (device const uchar*)v_cache + kv_q4_head_off + (ulong)t * (ulong)(MOE_HD / 2u);
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) {
            half2 vsm = v_scales[soff + e];
            uchar vb = vp[e * 16u + (lane >> 1)];
            float vq = float((lane & 1u) == 0u ? (vb & 0xFu) : (vb >> 4));
            out_reg[e] = fma(out_reg[e], alpha, w * fma(vq, float(vsm.x), float(vsm.y)));
        }
        m_sg = m_new;
#elif MOE_KV_INT8
        device const char* kp = (device const char*)k_cache + kv_head_off + (ulong)t * MOE_HD;
        const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)t;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
        float score = simd_sum(dot_qk) * (attn_scale * k_scales[soff]);
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        float wv = w * v_scales[soff];
        device const char* vp = (device const char*)v_cache + kv_head_off + (ulong)t * MOE_HD;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) out_reg[e] = fma(out_reg[e], alpha, wv * float(vp[e * 32u + lane]));
        m_sg = m_new;
#else
        device const half* kp = k_cache + kv_head_off + (ulong)t * MOE_HD;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
        float score = simd_sum(dot_qk) * attn_scale;
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const half* vp = v_cache + kv_head_off + (ulong)t * MOE_HD;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) out_reg[e] = fma(out_reg[e], alpha, w * float(vp[e * 32u + lane]));
        m_sg = m_new;
#endif
    }

    if (lane == 0u) { s_m[sg] = m_sg; s_l[sg] = l_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 8u) ? s_m[lane] : -INFINITY);
        float sc_l = (lane < 8u && s_m[lane] != -INFINITY) ? (s_l[lane] * exp(s_m[lane] - gm)) : 0.0f;
        float gl = simd_sum(sc_l);
        if (lane < 8u) s_w[lane] = (s_m[lane] != -INFINITY && gl > 0.0f) ? (exp(s_m[lane] - gm) / gl) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < MOE_HD) s_q[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float my_w = s_w[sg];
    for (uint s = 0u; s < 8u; ++s) {
        if (sg == s) {
            #pragma unroll
            for (uint e = 0u; e < ELEMS; ++e) s_q[e * 32u + lane] += out_reg[e] * my_w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint hd_groups = MOE_HD >> 6;
    if (sg < hd_groups) {
        uint idx0 = sg * 64u + lane * 2u;
        float v0 = s_q[idx0], v1 = s_q[idx0 + 1u];
        ulong out_base = (ulong)b * MOE_Q_DIM + h * MOE_HD + idx0;
        float gsum = simd_sum(v0 + v1);
#if MOE_QUANT_BITS == 8
        float p0 = 1.0f, p1 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
        attn_out[out_base]      = v0 * p0;
        attn_out[out_base + 1u] = v1 * p1;
        if (lane == 0u) attn_gsum[(ulong)b * MOE_Q_GROUPS + h * hd_groups + sg] = gsum;
    }
}
