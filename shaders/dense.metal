#include <metal_stdlib>
using namespace metal;

// Compile-time defaults (always overridden by DenseConfig::shader_header)
#ifndef DENSE_H
#define DENSE_H 2048u
#define DENSE_H_GROUPS 32u
#define DENSE_INTER 8192u
#define DENSE_I_GROUPS 128u
#define DENSE_NH 32u
#define DENSE_NKV 8u
#define DENSE_HD 64u
#define DENSE_Q_DIM 2048u
#define DENSE_Q_GROUPS 32u
#define DENSE_KV_DIM 512u
#define DENSE_GQA_RATIO 4u
#define DENSE_ROTARY_DIM 64u
#define DENSE_ROPE_HALF 32u
#define DENSE_HAS_QK_NORM 0
#define DENSE_HAS_QKV_BIAS 0
#define DENSE_USE_TG_X 1
#define DENSE_USE_TG_X_F32 1
#define DENSE_USE_TG_Q 1
#define DENSE_USE_TG_INTER 1
#define DENSE_TG_XH_LEN 8192u
#define DENSE_TG_GSUM_LEN 128u
#define DENSE_QUANT_BITS 4
#define SB_TYPE bfloat
#define SB2_TYPE bfloat2
constant float DENSE_ROPE_INV_FREQ[32] = { 1.0f };
#endif

#ifndef DENSE_KV_INT8
#define DENSE_KV_INT8 0
#endif
#ifndef DENSE_KV_Q4
#define DENSE_KV_Q4 0
#endif

#ifndef DENSE_QUANT_BITS
#define DENSE_QUANT_BITS 4
#endif

#if DENSE_QUANT_BITS == 8
#define DENSE_GROUP_BYTES 68ul
#define DENSE_W_STRIDE 64ul
#define DENSE_X_SCALE float4(1.0f)
#else
#define DENSE_GROUP_BYTES 36ul
#define DENSE_W_STRIDE 32ul
#define DENSE_X_SCALE INV_NIB_POW
#endif

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

#ifndef DENSE_FFN_ACT
#define DENSE_FFN_ACT 0
#endif
#ifndef DENSE_RMS_UNIT_OFFSET
#define DENSE_RMS_UNIT_OFFSET 0
#endif
#ifndef DENSE_HAS_ATTN_SOFTCAP
#define DENSE_HAS_ATTN_SOFTCAP 0
#endif
#ifndef DENSE_ATTN_SOFTCAP
#define DENSE_ATTN_SOFTCAP 0.0f
#endif
#ifndef DENSE_HAS_FINAL_SOFTCAP
#define DENSE_HAS_FINAL_SOFTCAP 0
#endif
#ifndef DENSE_FINAL_SOFTCAP
#define DENSE_FINAL_SOFTCAP 0.0f
#endif
#ifndef DENSE_HAS_EMBED_NORM
#define DENSE_HAS_EMBED_NORM 0
#endif
#ifndef DENSE_WEIGHTLESS_QK_NORM
#define DENSE_WEIGHTLESS_QK_NORM 0
#endif
#ifndef DENSE_QK_SCALE_FACTOR
#define DENSE_QK_SCALE_FACTOR 1.0f
#endif
#ifndef DENSE_HAS_ATTN_GATE
#define DENSE_HAS_ATTN_GATE 0
#endif
#ifndef DENSE_HAS_SANDWICH_NORM
#define DENSE_HAS_SANDWICH_NORM 0
#endif
#ifndef DENSE_POST_NORM_EPS
#define DENSE_POST_NORM_EPS 1e-6f
#endif
#ifndef DENSE_FINAL_NORM_UNIT_OFFSET
#define DENSE_FINAL_NORM_UNIT_OFFSET DENSE_RMS_UNIT_OFFSET
#endif
#ifndef DENSE_OUTPUT_MULTIPLIER
#define DENSE_OUTPUT_MULTIPLIER 1.0f
#endif
#ifndef DENSE_HAS_LAYER_ROPE_MASK
#define DENSE_HAS_LAYER_ROPE_MASK 0
#endif
#ifndef DENSE_HAS_SLIDING_WINDOW
#define DENSE_HAS_SLIDING_WINDOW 0
#endif

inline float norm_w_f(SB_TYPE w) {
#if DENSE_RMS_UNIT_OFFSET
    return 1.0f + float(w);
#else
    return float(w);
#endif
}

inline float final_norm_w_f(SB_TYPE w) {
#if DENSE_FINAL_NORM_UNIT_OFFSET
    return 1.0f + float(w);
#else
    return float(w);
#endif
}

inline float apply_attn_softcap(float s) {
#if DENSE_HAS_ATTN_SOFTCAP
    return DENSE_ATTN_SOFTCAP * tanh(s / DENSE_ATTN_SOFTCAP);
#else
    return s;
#endif
}

inline float apply_final_softcap(float v) {
    v *= DENSE_OUTPUT_MULTIPLIER;
#if DENSE_HAS_FINAL_SOFTCAP
    return DENSE_FINAL_SOFTCAP * tanh(v / DENSE_FINAL_SOFTCAP);
#else
    return v;
#endif
}

inline float silu_f(float x) {
#if DENSE_FFN_ACT == 1
    // GeGLU (tanh GELU approximation — Gemma 2/3/4)
    return 0.5f * x * (1.0f + tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
#elif DENSE_FFN_ACT == 2
    // Squared ReLU gated (Nemotron / Mistral / Primer)
    float r = max(x, 0.0f);
    return r * r;
#else
    // SwiGLU (SiLU — Llama / Qwen / Mistral / DeepSeek)
    return x / (1.0f + exp(-x));
#endif
}

inline float acc_word_prescaled(uint w, float4 xa, float4 xb) {
    float4 q0 = float4(w & 0x000Fu, w & 0x00F0u, w & 0x0F00u, w & 0xF000u);
    uint wh = w >> 16;
    float4 q1 = float4(wh & 0x000Fu, wh & 0x00F0u, wh & 0x0F00u, wh & 0xF000u);
    return dot(q0, xa) + dot(q1, xb);
}

inline float acc_word_h4(uint w, half4 xa, half4 xb) {
    return acc_word_prescaled(w, float4(xa) * INV_NIB_POW, float4(xb) * INV_NIB_POW);
}

// Pre-scaled FP32 TG-SRAM Q4 dot product (ZERO half->float cast, ZERO INV_NIB_POW mul, 100% FP32 exact!)
inline float acc_8words_f4_tg(uint4 wa, uint4 wb, const threadgroup float4* xp) {
    return (acc_word_prescaled(wa.x, xp[0],  xp[1])  + acc_word_prescaled(wa.y, xp[2],  xp[3]))
         + (acc_word_prescaled(wa.z, xp[4],  xp[5])  + acc_word_prescaled(wa.w, xp[6],  xp[7]))
         + (acc_word_prescaled(wb.x, xp[8],  xp[9])  + acc_word_prescaled(wb.y, xp[10], xp[11]))
         + (acc_word_prescaled(wb.z, xp[12], xp[13]) + acc_word_prescaled(wb.w, xp[14], xp[15]));
}

inline float2 acc_8words_f4_tg_pair(
    uint4 wa0, uint4 wb0,
    uint4 wa1, uint4 wb1,
    const threadgroup float4* xp
) {
    float4 xa = xp[0], xb = xp[1];
    float d0 = acc_word_prescaled(wa0.x, xa, xb);
    float d1 = acc_word_prescaled(wa1.x, xa, xb);
    xa = xp[2];  xb = xp[3];  d0 += acc_word_prescaled(wa0.y, xa, xb); d1 += acc_word_prescaled(wa1.y, xa, xb);
    xa = xp[4];  xb = xp[5];  d0 += acc_word_prescaled(wa0.z, xa, xb); d1 += acc_word_prescaled(wa1.z, xa, xb);
    xa = xp[6];  xb = xp[7];  d0 += acc_word_prescaled(wa0.w, xa, xb); d1 += acc_word_prescaled(wa1.w, xa, xb);
    xa = xp[8];  xb = xp[9];  d0 += acc_word_prescaled(wb0.x, xa, xb); d1 += acc_word_prescaled(wb1.x, xa, xb);
    xa = xp[10]; xb = xp[11]; d0 += acc_word_prescaled(wb0.y, xa, xb); d1 += acc_word_prescaled(wb1.y, xa, xb);
    xa = xp[12]; xb = xp[13]; d0 += acc_word_prescaled(wb0.z, xa, xb); d1 += acc_word_prescaled(wb1.z, xa, xb);
    xa = xp[14]; xb = xp[15]; d0 += acc_word_prescaled(wb0.w, xa, xb); d1 += acc_word_prescaled(wb1.w, xa, xb);
    return float2(d0, d1);
}

// Low-register shiftless FP32 Q4 dot product from half4 TG SRAM (exact FP32 accumulation, 1 reg!)
inline float acc_8words_h4_tg(uint4 wa, uint4 wb, const threadgroup half4* xp) {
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

// Low-register dual-row paired Q4 dot product: loads xp[0..15] ONCE across 2 rows (2 float regs, 2x MLP!)
inline float2 acc_8words_h4_tg_pair(
    uint4 wa0, uint4 wb0,
    uint4 wa1, uint4 wb1,
    const threadgroup half4* xp
) {
    float d0 = 0.0f, d1 = 0.0f;
    uint ws0[8] = { wa0.x, wa0.y, wa0.z, wa0.w, wb0.x, wb0.y, wb0.z, wb0.w };
    uint ws1[8] = { wa1.x, wa1.y, wa1.z, wa1.w, wb1.x, wb1.y, wb1.z, wb1.w };
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        float4 xa = float4(xp[j * 2u])      * INV_NIB_POW;
        float4 xb = float4(xp[j * 2u + 1u]) * INV_NIB_POW;
        d0 += acc_word_prescaled(ws0[j], xa, xb);
        d1 += acc_word_prescaled(ws1[j], xa, xb);
    }
    return float2(d0, d1);
}

inline float acc_8words_h4_dev_coh(uint4 wa, uint4 wb, device const coherent(device) half4* xp) {
    return (acc_word_h4(wa.x, xp[0],  xp[1])  + acc_word_h4(wa.y, xp[2],  xp[3]))
         + (acc_word_h4(wa.z, xp[4],  xp[5])  + acc_word_h4(wa.w, xp[6],  xp[7]))
         + (acc_word_h4(wb.x, xp[8],  xp[9])  + acc_word_h4(wb.y, xp[10], xp[11]))
         + (acc_word_h4(wb.z, xp[12], xp[13]) + acc_word_h4(wb.w, xp[14], xp[15]));
}

inline float acc_8words_h4_raw_dev_coh(uint4 wa, uint4 wb, device const coherent(device) half4* xp, float sc, float bi) {
    half4 x0 = xp[0],  x1 = xp[1],  x2 = xp[2],  x3 = xp[3];
    half4 x4 = xp[4],  x5 = xp[5],  x6 = xp[6],  x7 = xp[7];
    half4 x8 = xp[8],  x9 = xp[9],  x10 = xp[10], x11 = xp[11];
    half4 x12 = xp[12], x13 = xp[13], x14 = xp[14], x15 = xp[15];
    float4 s4 = float4((x0 + x1) + (x2 + x3)) + float4((x4 + x5) + (x6 + x7))
              + float4((x8 + x9) + (x10 + x11)) + float4((x12 + x13) + (x14 + x15));
    float sum_x = (s4.x + s4.y) + (s4.z + s4.w);
    float d = (acc_word_h4(wa.x, x0, x1) + acc_word_h4(wa.y, x2, x3))
            + (acc_word_h4(wa.z, x4, x5) + acc_word_h4(wa.w, x6, x7))
            + (acc_word_h4(wb.x, x8, x9) + acc_word_h4(wb.y, x10, x11))
            + (acc_word_h4(wb.z, x12, x13) + acc_word_h4(wb.w, x14, x15));
    return fma(sc, d, bi * sum_x);
}

inline float half_sg_sum16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float acc_4words_f4(uint4 w, float4 x0, float4 x1, float4 x2, float4 x3,
                           float4 x4, float4 x5, float4 x6, float4 x7) {
    float4 s = float4(0.0f);
    s = fma(float4(w.x & 0x000Fu, w.x & 0x00F0u, w.x & 0x0F00u, w.x & 0xF000u), x0, s);
    uint t0 = w.x >> 16;
    s = fma(float4(t0 & 0x000Fu, t0 & 0x00F0u, t0 & 0x0F00u, t0 & 0xF000u), x1, s);
    s = fma(float4(w.y & 0x000Fu, w.y & 0x00F0u, w.y & 0x0F00u, w.y & 0xF000u), x2, s);
    uint t1 = w.y >> 16;
    s = fma(float4(t1 & 0x000Fu, t1 & 0x00F0u, t1 & 0x0F00u, t1 & 0xF000u), x3, s);
    s = fma(float4(w.z & 0x000Fu, w.z & 0x00F0u, w.z & 0x0F00u, w.z & 0xF000u), x4, s);
    uint t2 = w.z >> 16;
    s = fma(float4(t2 & 0x000Fu, t2 & 0x00F0u, t2 & 0x0F00u, t2 & 0xF000u), x5, s);
    s = fma(float4(w.w & 0x000Fu, w.w & 0x00F0u, w.w & 0x0F00u, w.w & 0xF000u), x6, s);
    uint t3 = w.w >> 16;
    s = fma(float4(t3 & 0x000Fu, t3 & 0x00F0u, t3 & 0x0F00u, t3 & 0xF000u), x7, s);
    return (s.x + s.y) + (s.z + s.w);
}

inline float acc_8words_ptr(uint4 wa, uint4 wb, const threadgroup float4* xp) {
    return acc_4words_f4(wa, xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xp[7])
         + acc_4words_f4(wb, xp[8], xp[9], xp[10], xp[11], xp[12], xp[13], xp[14], xp[15]);
}

inline float acc_8words_dev(uint4 wa, uint4 wb, device const float4* xp) {
    return acc_4words_f4(wa, xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xp[7])
         + acc_4words_f4(wb, xp[8], xp[9], xp[10], xp[11], xp[12], xp[13], xp[14], xp[15]);
}

inline float acc_8words_dev_coh(uint4 wa, uint4 wb, device const coherent(device) float4* xp) {
    return acc_4words_f4(wa, xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xp[7])
         + acc_4words_f4(wb, xp[8], xp[9], xp[10], xp[11], xp[12], xp[13], xp[14], xp[15]);
}

// Compute Q4 dot product for an unscaled device float4* input (applies INV_NIB_POW & computes group sum inline)
inline float acc_8words_raw_group(uint4 wa, uint4 wb, device const coherent(device) float4* xp, float sc, float bi) {
    float4 x0 = xp[0],  x1 = xp[1],  x2 = xp[2],  x3 = xp[3];
    float4 x4 = xp[4],  x5 = xp[5],  x6 = xp[6],  x7 = xp[7];
    float4 x8 = xp[8],  x9 = xp[9],  x10 = xp[10], x11 = xp[11];
    float4 x12 = xp[12], x13 = xp[13], x14 = xp[14], x15 = xp[15];

    float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7)
              + (x8 + x9 + x10 + x11) + (x12 + x13 + x14 + x15);
    float sum_x = (s4.x + s4.y) + (s4.z + s4.w);

    float d = acc_4words_f4(wa,
        x0 * INV_NIB_POW, x1 * INV_NIB_POW, x2 * INV_NIB_POW, x3 * INV_NIB_POW,
        x4 * INV_NIB_POW, x5 * INV_NIB_POW, x6 * INV_NIB_POW, x7 * INV_NIB_POW)
      + acc_4words_f4(wb,
        x8 * INV_NIB_POW, x9 * INV_NIB_POW, x10 * INV_NIB_POW, x11 * INV_NIB_POW,
        x12 * INV_NIB_POW, x13 * INV_NIB_POW, x14 * INV_NIB_POW, x15 * INV_NIB_POW);
    return fma(sc, d, bi * sum_x);
}

// ============================================================================
// Unified Q4 / Native Q8 Weight-Group Dot Product & Unpack Helpers
// ============================================================================
inline float dense_dot_f4_tg(device const uchar* wp, const threadgroup float4* xp) {
#if DENSE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)wp;
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        s = fma(float4(q[j]), xp[j], s);
    }
    return (s.x + s.y) + (s.z + s.w);
#else
    uint4 wa = *(device const uint4*)wp;
    uint4 wb = *(device const uint4*)(wp + 16u);
    return acc_8words_f4_tg(wa, wb, xp);
#endif
}

inline float2 dense_dot_f4_tg_pair(device const uchar* wp0, device const uchar* wp1, const threadgroup float4* xp) {
#if DENSE_QUANT_BITS == 8
    device const uchar4* q0 = (device const uchar4*)wp0;
    device const uchar4* q1 = (device const uchar4*)wp1;
    float4 s0 = float4(0.0f), s1 = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        float4 x = xp[j];
        s0 = fma(float4(q0[j]), x, s0);
        s1 = fma(float4(q1[j]), x, s1);
    }
    return float2((s0.x + s0.y) + (s0.z + s0.w), (s1.x + s1.y) + (s1.z + s1.w));
#else
    uint4 wa0 = *(device const uint4*)wp0, wb0 = *(device const uint4*)(wp0 + 16u);
    uint4 wa1 = *(device const uint4*)wp1, wb1 = *(device const uint4*)(wp1 + 16u);
    return acc_8words_f4_tg_pair(wa0, wb0, wa1, wb1, xp);
#endif
}

inline float dense_dot_h4_tg(device const uchar* wp, const threadgroup half4* xp) {
#if DENSE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)wp;
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        s = fma(float4(q[j]), float4(xp[j]), s);
    }
    return (s.x + s.y) + (s.z + s.w);
#else
    uint4 wa = *(device const uint4*)wp;
    uint4 wb = *(device const uint4*)(wp + 16u);
    return acc_8words_h4_tg(wa, wb, xp);
#endif
}

inline float2 dense_dot_h4_tg_pair(device const uchar* wp0, device const uchar* wp1, const threadgroup half4* xp) {
#if DENSE_QUANT_BITS == 8
    device const uchar4* q0 = (device const uchar4*)wp0;
    device const uchar4* q1 = (device const uchar4*)wp1;
    float4 s0 = float4(0.0f), s1 = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        float4 x = float4(xp[j]);
        s0 = fma(float4(q0[j]), x, s0);
        s1 = fma(float4(q1[j]), x, s1);
    }
    return float2((s0.x + s0.y) + (s0.z + s0.w), (s1.x + s1.y) + (s1.z + s1.w));
#else
    uint4 wa0 = *(device const uint4*)wp0, wb0 = *(device const uint4*)(wp0 + 16u);
    uint4 wa1 = *(device const uint4*)wp1, wb1 = *(device const uint4*)(wp1 + 16u);
    return acc_8words_h4_tg_pair(wa0, wb0, wa1, wb1, xp);
#endif
}

inline float dense_dot_h4_dev_coh(device const uchar* wp, device const coherent(device) half4* xp) {
#if DENSE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)wp;
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        s = fma(float4(q[j]), float4(xp[j]), s);
    }
    return (s.x + s.y) + (s.z + s.w);
#else
    uint4 wa = *(device const uint4*)wp;
    uint4 wb = *(device const uint4*)(wp + 16u);
    return acc_8words_h4_dev_coh(wa, wb, xp);
#endif
}

inline float dense_dot_h4_dev(device const uchar* wp, device const half4* xp) {
#if DENSE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)wp;
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        s = fma(float4(q[j]), float4(xp[j]), s);
    }
    return (s.x + s.y) + (s.z + s.w);
#else
    uint4 wa = *(device const uint4*)wp;
    uint4 wb = *(device const uint4*)(wp + 16u);
    return (acc_word_h4(wa.x, xp[0],  xp[1])  + acc_word_h4(wa.y, xp[2],  xp[3]))
         + (acc_word_h4(wa.z, xp[4],  xp[5])  + acc_word_h4(wa.w, xp[6],  xp[7]))
         + (acc_word_h4(wb.x, xp[8],  xp[9])  + acc_word_h4(wb.y, xp[10], xp[11]))
         + (acc_word_h4(wb.z, xp[12], xp[13]) + acc_word_h4(wb.w, xp[14], xp[15]));
#endif
}

inline float dense_dot_f4_dev(device const uchar* wp, device const float4* xp) {
#if DENSE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)wp;
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        s = fma(float4(q[j]), xp[j], s);
    }
    return (s.x + s.y) + (s.z + s.w);
#else
    uint4 wa = *(device const uint4*)wp;
    uint4 wb = *(device const uint4*)(wp + 16u);
    return acc_8words_dev(wa, wb, xp);
#endif
}

// ============================================================================
// Device-Coherent Grid Barrier for Persistent Metal 4 Megakernel
// ============================================================================
// Separate 128-byte cache lines for count vs epoch eliminates UltraFusion cache-line ping-pong!
struct GridBarrier {
    atomic_uint count;
    uint        _pad0[31];
    atomic_uint epoch;
    uint        _pad1[31];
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
        uint arrived = atomic_fetch_add_explicit(&bar->count, 1u, memory_order_relaxed) + 1u;
        if (arrived == num_tgs) {
            atomic_store_explicit(&bar->count, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&bar->epoch, expected_epoch, memory_order_relaxed);
        } else {
            while (atomic_load_explicit(&bar->epoch, memory_order_relaxed) != expected_epoch) {
                // spin wait
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    expected_epoch += 1u;
}

// ============================================================================
// Persistent Decode Descriptors
// ============================================================================
struct DenseLayerDesc {
    device const SB_TYPE* input_layernorm;
    device const SB_TYPE* post_attention_layernorm;
    device const uchar*   q_p;
    device const uchar*   k_p;
    device const uchar*   v_p;
    device const SB_TYPE* q_bias;
    device const SB_TYPE* k_bias;
    device const SB_TYPE* v_bias;
    device const SB_TYPE* q_norm;
    device const SB_TYPE* k_norm;
    device coherent(device) half* k_cache; // [NKV, max_seq, HD] (coherent for GPU-resident multi-step!)
    device coherent(device) half* v_cache; // [NKV, max_seq, HD] (coherent for GPU-resident multi-step!)
    device const uchar*   o_p;
    device const uchar*   gate_up_p;       // interleaved [gate_row, up_row]
    device const uchar*   down_p;
    device const SB_TYPE* pre_feedforward_layernorm;
    device const SB_TYPE* post_feedforward_layernorm;
    device const uchar*   attn_gate_p;
    uint                  sliding_window;
    uint                  layer_flags;     // bit 0 = USE_ROPE
};

struct DenseScratchDesc {
    device coherent(device) float* hidden;        // [H]
    device coherent(device) half*  x_half;        // [H] (used when H > 8192)
    device coherent(device) float* x_gsum;        // [H_GROUPS]
    device coherent(device) float* q_tmp;         // [Q_DIM]
    device coherent(device) float* k_tmp;         // [KV_DIM]
    device coherent(device) float* v_tmp;         // [KV_DIM]
    device coherent(device) half*  attn_half;     // [Q_DIM]
    device coherent(device) float* attn_gsum;     // [Q_GROUPS]
    device coherent(device) half*  inter_half;    // [INTER]
    device coherent(device) half*  final_half;    // [H]
    device coherent(device) float* final_gsum;    // [H_GROUPS]
    device const uchar*            embed_p;       // packed Q4 [V, H]
    device const SB_TYPE*          final_norm_w;  // [H]
    device const uchar*            lm_p;          // packed Q4 [V, H]
    device coherent(device) float* logits;        // [V]
    device coherent(device) float* part_val;      // [max_tgs]
    device coherent(device) uint*  part_idx;      // [max_tgs]
    device coherent(device) uint*        out_id;         // [1]
    device coherent(device) float*       out_val;        // [1]
    device coherent(device) uint*        burst_tokens;   // [max_burst]
    device coherent(device) atomic_uint* burst_count;    // [1] live streaming counter
    device coherent(device) uint*        burst_next_tok; // [2]: [0]=next_tok, [1]=stop_flag
    device coherent(device) float*       attn_gate_tmp;  // [Q_DIM]
    device coherent(device) float*       residual_tmp;   // [H]
    device coherent(device) float*       df_taps;        // [5 * H] optional DFlash2 5-layer taps (nullptr when off)
    uint                                 df_tap_layers[5];
    uint                                 df_pad0;
};

struct DenseRunArgs {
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

// Fast single-pass register-cached RMSNorm -> unscaled half4 TG SRAM + group sums!
inline void compute_rmsnorm_half_tg(
    device const coherent(device) float* hidden,
    device const SB_TYPE* norm_w,
    float eps,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half*  s_xh,
    threadgroup float* s_gsum,
    threadgroup float* s_aux,
    threadgroup float& s_scalar,
    device coherent(device) half*  dev_x_half,
    device coherent(device) float* dev_x_gsum,
    bool is_final = false
) {
#if DENSE_USE_TG_X_F32 && DENSE_H == 1024u
    // Single vectorized 16-byte float4 coherent load -> pre-scaled float4 in s_xh (100% FP32 exact!)
    const uint g = tid >> 4;
    const uint sub = tid & 15u;
    const uint off = g * 64u + sub * 4u;
    float4 v0 = *(device const coherent(device) float4*)(hidden + off);
    float ssq = simd_sum(dot(v0, v0));
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_scalar;
    device const SB_TYPE* wp = norm_w + off;
    float4 nw = is_final
        ? float4(final_norm_w_f(wp[0]), final_norm_w_f(wp[1]), final_norm_w_f(wp[2]), final_norm_w_f(wp[3]))
        : float4(norm_w_f(wp[0]), norm_w_f(wp[1]), norm_w_f(wp[2]), norm_w_f(wp[3]));
    float4 n0 = v0 * inv_rms * nw;
    *(threadgroup float4*)(((threadgroup float*)s_xh) + g * 68u + sub * 4u) = n0 * DENSE_X_SCALE;
    float gp = (n0.x + n0.y) + (n0.z + n0.w);
    gp += simd_shuffle_xor(gp, 1u);
    gp += simd_shuffle_xor(gp, 2u);
    gp += simd_shuffle_xor(gp, 4u);
    gp += simd_shuffle_xor(gp, 8u);
    if (sub == 0u) s_gsum[g] = gp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#elif DENSE_USE_TG_X_F32 && DENSE_H == 2048u
    // Two vectorized 16-byte float4 coherent loads -> pre-scaled float4 in s_xh (100% FP32 exact!)
    const uint g = tid >> 3;
    const uint sub = tid & 7u;
    const uint off = g * 64u + sub * 8u;
    device const coherent(device) float4* xp = (device const coherent(device) float4*)(hidden + off);
    float4 v0 = xp[0], v1 = xp[1];
    float ssq = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_scalar;
    device const SB_TYPE* wp = norm_w + off;
    float4 nw0 = is_final
        ? float4(final_norm_w_f(wp[0]), final_norm_w_f(wp[1]), final_norm_w_f(wp[2]), final_norm_w_f(wp[3]))
        : float4(norm_w_f(wp[0]), norm_w_f(wp[1]), norm_w_f(wp[2]), norm_w_f(wp[3]));
    float4 nw1 = is_final
        ? float4(final_norm_w_f(wp[4]), final_norm_w_f(wp[5]), final_norm_w_f(wp[6]), final_norm_w_f(wp[7]))
        : float4(norm_w_f(wp[4]), norm_w_f(wp[5]), norm_w_f(wp[6]), norm_w_f(wp[7]));
    float4 n0 = v0 * inv_rms * nw0;
    float4 n1 = v1 * inv_rms * nw1;
    ((threadgroup float4*)(((threadgroup float*)s_xh) + g * 68u + sub * 8u))[0] = n0 * DENSE_X_SCALE;
    ((threadgroup float4*)(((threadgroup float*)s_xh) + g * 68u + sub * 8u))[1] = n1 * DENSE_X_SCALE;
    float4 f4 = n0 + n1;
    float gp = (f4.x + f4.y) + (f4.z + f4.w);
    gp += simd_shuffle_xor(gp, 1u);
    gp += simd_shuffle_xor(gp, 2u);
    gp += simd_shuffle_xor(gp, 4u);
    if (sub == 0u) s_gsum[g] = gp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    float sq = 0.0f;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        float v = hidden[i];
        sq = fma(v, v, sq);
    }
    float ssq = simd_sum(sq);
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_scalar;

    for (uint g = sg; g < DENSE_H_GROUPS; g += 8u) {
        uint idx0 = g * 64u + lane * 2u;
        uint dst0 = g * 68u + lane * 2u;
        float w0 = is_final ? final_norm_w_f(norm_w[idx0]) : norm_w_f(norm_w[idx0]);
        float w1 = is_final ? final_norm_w_f(norm_w[idx0 + 1u]) : norm_w_f(norm_w[idx0 + 1u]);
        float v0 = hidden[idx0]      * inv_rms * w0;
        float v1 = hidden[idx0 + 1u] * inv_rms * w1;
#if DENSE_USE_TG_X_F32
        float gsum = simd_sum(v0 + v1);
#if DENSE_QUANT_BITS == 8
        float p0 = 1.0f;
        float p1 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
        ((threadgroup float*)s_xh)[dst0]      = v0 * p0;
        ((threadgroup float*)s_xh)[dst0 + 1u] = v1 * p1;
        if (lane == 0u) s_gsum[g] = gsum;
#elif DENSE_USE_TG_X
        half h0 = half(v0);
        half h1 = half(v1);
        float gsum = simd_sum(float(h0) + float(h1));
        s_xh[dst0]      = h0;
        s_xh[dst0 + 1u] = h1;
        if (lane == 0u) s_gsum[g] = gsum;
#else
        half h0 = half(v0);
        half h1 = half(v1);
        float gsum = simd_sum(float(h0) + float(h1));
        dev_x_half[idx0]      = h0;
        dev_x_half[idx0 + 1u] = h1;
        if (lane == 0u) dev_x_gsum[g] = gsum;
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
}

inline void apply_post_norm_res_b1(
    device coherent(device) float* hidden,
    device const coherent(device) float* residual_in,
    device const SB_TYPE* norm_w,
    float post_eps,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* s_aux,
    threadgroup float& s_scalar
) {
    float sq = 0.0f;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        float v = residual_in[i];
        sq = fma(v, v, sq);
    }
    float ssq = simd_sum(sq);
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_scalar;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        hidden[i] += residual_in[i] * inv_rms * norm_w_f(norm_w[i]);
    }
}

// ============================================================================
// 1. SINGLE-DISPATCH PERSISTENT ALL-LAYER DENSE MEGAKERNEL (B = 1, half4 TG-SRAM)
// ============================================================================
kernel void dense_persistent_decode(
    device const DenseLayerDesc*         layers   [[buffer(0)]],
    device const DenseScratchDesc*       sc_ptr   [[buffer(1)]],
    device coherent(device) GridBarrier* bar      [[buffer(2)]],
    constant DenseRunArgs&               args     [[buffer(3)]],
    uint tgid                                     [[threadgroup_position_in_grid]],
    uint num_tgs                                  [[threadgroups_per_grid]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint sg                                       [[simdgroup_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half  s_xh[DENSE_TG_XH_LEN];
    threadgroup float s_gsum[DENSE_TG_GSUM_LEN];
    threadgroup float s_aux[8];
    threadgroup float s_l[8];
    threadgroup float s_w[8];
    threadgroup uint  s_idx[8];
    threadgroup float s_scalar;

    // Stage B aliases s_q, s_kcur, s_vcur, and s_out[8*HD] inside s_xh (zero extra TG SRAM!)
    threadgroup float* s_q    = (threadgroup float*)s_xh;
    threadgroup float* s_kcur = s_q + DENSE_HD;
    threadgroup float* s_vcur = s_kcur + DENSE_HD;
    threadgroup float* s_out  = s_vcur + DENSE_HD;

    const DenseScratchDesc sc = *sc_ptr;
    const uint global_sg = tgid * 8u + sg;
    const uint total_sgs = num_tgs * 8u;
    uint pos = args.pos;
    uint cur_tok = args.token_id;
    const uint max_seq = args.max_seq;
    const float eps = args.eps;
    const uint steps = max(args.num_steps, 1u);
    uint expected_epoch = 1u;

    const ulong h_row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
    const ulong h_sb_bytes  = (ulong)DENSE_H_GROUPS * 4ul;
    const ulong q_row_bytes = (ulong)DENSE_Q_GROUPS * DENSE_GROUP_BYTES;
    const ulong q_sb_bytes  = (ulong)DENSE_Q_GROUPS * 4ul;
    const ulong i_row_bytes = (ulong)DENSE_I_GROUPS * DENSE_GROUP_BYTES;
    const ulong i_sb_bytes  = (ulong)DENSE_I_GROUPS * 4ul;
    const float attn_scale  = rsqrt(float(DENSE_HD));

    for (uint step = 0u; step < steps; ++step) {
    // ------------------------------------------------------------------------
    // STAGE 0: Packed Q4/Q8 Embedding Lookup (tgid == 0)
    // ------------------------------------------------------------------------
    if (tgid == 0u) {
        const ulong row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
        device const uchar* row_p = sc.embed_p + (ulong)cur_tok * row_bytes;
        device const SB2_TYPE* sb_p = (device const SB2_TYPE*)row_p;
        device const uchar* w_bytes = row_p + (ulong)DENSE_H_GROUPS * 4ul;

        for (uint wi = tid; wi < (DENSE_H >> 3); wi += 256u) {
            uint g = wi >> 3;
            SB2_TYPE sb = sb_p[g];
            float scale = float(sb.x);
            float bias = float(sb.y);
            uint base = wi * 8u;
#if DENSE_QUANT_BITS == 8
            device const uchar* qp = w_bytes + base;
            #pragma unroll
            for (uint n = 0; n < 8u; ++n) {
                sc.hidden[base + n] = fma(float(qp[n]), scale, bias);
            }
#else
            uint word = ((device const uint*)w_bytes)[wi];
            #pragma unroll
            for (uint n = 0; n < 8u; ++n) {
                sc.hidden[base + n] = fma(float((word >> (n * 4u)) & 0xFu), scale, bias);
            }
#endif
        }
#if DENSE_HAS_EMBED_NORM
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float esq = 0.0f;
        for (uint i = tid; i < DENSE_H; i += 256u) {
            float v = sc.hidden[i];
            esq = fma(v, v, esq);
        }
        float ess = simd_sum(esq);
        if (lane == 0u) s_aux[sg] = ess;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float einv = s_scalar;
        for (uint i = tid; i < DENSE_H; i += 256u) {
            sc.hidden[i] *= einv;
        }
#endif
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    for (uint l = 0; l < args.num_layers; ++l) {
        const DenseLayerDesc L = layers[l];

        // --------------------------------------------------------------------
        // STAGE A: Input RMSNorm + Fused Q, K, V Projections (half4 TG-SRAM)
        // --------------------------------------------------------------------
        if (args.stage_mask & 1u) {
#if DENSE_USE_TG_X
        compute_rmsnorm_half_tg(
            sc.hidden, L.input_layernorm, eps, tid, sg, lane,
            s_xh, s_gsum, s_aux, s_scalar, sc.x_half, sc.x_gsum
        );
#else
        if (tgid == 0u) {
            compute_rmsnorm_half_tg(
                sc.hidden, L.input_layernorm, eps, tid, sg, lane,
                s_xh, s_gsum, s_aux, s_scalar, sc.x_half, sc.x_gsum
            );
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#endif

#if DENSE_HAS_ATTN_GATE
        const uint total_qkv = DENSE_Q_DIM + DENSE_KV_DIM + DENSE_KV_DIM + DENSE_Q_DIM;
#else
        const uint total_qkv = DENSE_Q_DIM + DENSE_KV_DIM + DENSE_KV_DIM;
#endif
#if DENSE_H_GROUPS == 16u && DENSE_USE_TG_X_F32
        // Half-SG packing + Bank-conflict-free pre-scaled FP32 2-row pairing!
        const uint half_id = lane >> 4;
        const uint g = lane & 15u;
        const uint total_half_sgs = total_sgs * 2u;
        const threadgroup float4* xp = (const threadgroup float4*)(((const threadgroup float*)s_xh) + g * 68u);
        const float gx = s_gsum[g];
        const ulong wo = h_sb_bytes + g * DENSE_W_STRIDE;
        for (uint row = (global_sg * 2u + half_id) * 2u; row < total_qkv; row += total_half_sgs * 2u) {
            device const uchar* r0;
            device coherent(device) float* out_p;
            uint out_idx;
            float b0 = 0.0f, b1 = 0.0f;
            if (row < DENSE_Q_DIM) {
                out_idx = row;
                r0 = L.q_p + (ulong)out_idx * h_row_bytes;
                out_p = sc.q_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.q_bias != nullptr) { b0 = float(L.q_bias[out_idx]); b1 = float(L.q_bias[out_idx + 1u]); }
#endif
            } else if (row < DENSE_Q_DIM + DENSE_KV_DIM) {
                out_idx = row - DENSE_Q_DIM;
                r0 = L.k_p + (ulong)out_idx * h_row_bytes;
                out_p = sc.k_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.k_bias != nullptr) { b0 = float(L.k_bias[out_idx]); b1 = float(L.k_bias[out_idx + 1u]); }
#endif
            } else if (row < DENSE_Q_DIM + DENSE_KV_DIM + DENSE_KV_DIM) {
                out_idx = row - DENSE_Q_DIM - DENSE_KV_DIM;
                r0 = L.v_p + (ulong)out_idx * h_row_bytes;
                out_p = sc.v_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.v_bias != nullptr) { b0 = float(L.v_bias[out_idx]); b1 = float(L.v_bias[out_idx + 1u]); }
#endif
            } else {
                out_idx = row - DENSE_Q_DIM - DENSE_KV_DIM - DENSE_KV_DIM;
                r0 = L.attn_gate_p + (ulong)out_idx * h_row_bytes;
                out_p = sc.attn_gate_tmp;
            }
            device const uchar* r1 = r0 + h_row_bytes;
            SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
            SB2_TYPE sb1 = ((device const SB2_TYPE*)r1)[g];
            float2 dp = dense_dot_f4_tg_pair(r0 + wo, r1 + wo, xp);
            float v0 = half_sg_sum16(fma(float(sb0.x), dp.x, float(sb0.y) * gx)) + b0;
            float v1 = half_sg_sum16(fma(float(sb1.x), dp.y, float(sb1.y) * gx)) + b1;
            if (g == 0u) {
                out_p[out_idx]      = v0;
                out_p[out_idx + 1u] = v1;
            }
        }
#else
        for (uint row = global_sg * 2u; row < total_qkv; row += total_sgs * 2u) {
            device const uchar* r0;
            device coherent(device) float* out_p;
            uint out_idx;
            float b0 = 0.0f, b1 = 0.0f;

            if (row < DENSE_Q_DIM) {
                out_idx = row;
                r0 = L.q_p + (ulong)out_idx * h_row_bytes;
                out_p = sc.q_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.q_bias != nullptr) { b0 = float(L.q_bias[out_idx]); b1 = float(L.q_bias[out_idx + 1u]); }
#endif
            } else if (row < DENSE_Q_DIM + DENSE_KV_DIM) {
                out_idx = row - DENSE_Q_DIM;
                r0 = L.k_p + (ulong)out_idx * h_row_bytes;
                out_p = sc.k_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.k_bias != nullptr) { b0 = float(L.k_bias[out_idx]); b1 = float(L.k_bias[out_idx + 1u]); }
#endif
            } else if (row < DENSE_Q_DIM + DENSE_KV_DIM + DENSE_KV_DIM) {
                out_idx = row - DENSE_Q_DIM - DENSE_KV_DIM;
                r0 = L.v_p + (ulong)out_idx * h_row_bytes;
                out_p = sc.v_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.v_bias != nullptr) { b0 = float(L.v_bias[out_idx]); b1 = float(L.v_bias[out_idx + 1u]); }
#endif
            } else {
                out_idx = row - DENSE_Q_DIM - DENSE_KV_DIM - DENSE_KV_DIM;
                r0 = L.attn_gate_p + (ulong)out_idx * h_row_bytes;
                out_p = sc.attn_gate_tmp;
            }
            device const uchar* r1 = r0 + h_row_bytes;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
                const ulong wo = h_sb_bytes + g * DENSE_W_STRIDE;
                SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
                SB2_TYPE sb1 = ((device const SB2_TYPE*)r1)[g];
#if DENSE_USE_TG_X_F32
                float2 dp = dense_dot_f4_tg_pair(r0 + wo, r1 + wo, (const threadgroup float4*)(((const threadgroup float*)s_xh) + g * 68u));
                float gx = s_gsum[g];
#elif DENSE_USE_TG_X
                float2 dp = dense_dot_h4_tg_pair(r0 + wo, r1 + wo, (const threadgroup half4*)(s_xh + g * 68u));
                float gx = s_gsum[g];
#else
                device const coherent(device) half4* xp = (device const coherent(device) half4*)(sc.x_half + g * 64u);
                float2 dp = float2(dense_dot_h4_dev_coh(r0 + wo, xp), dense_dot_h4_dev_coh(r1 + wo, xp));
                float gx = sc.x_gsum[g];
#endif
                a0 += fma(float(sb0.x), dp.x, float(sb0.y) * gx);
                a1 += fma(float(sb1.x), dp.y, float(sb1.y) * gx);
            }
            float v0 = simd_sum(a0) + b0;
            float v1 = simd_sum(a1) + b1;
            if (lane == 0u) {
                out_p[out_idx]      = v0;
                out_p[out_idx + 1u] = v1;
            }
        }
#endif
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE B: Fused 2-Barrier QK-Norm + RoPE + KV Write + 1-Barrier Parallel GQA!
        // --------------------------------------------------------------------
        if (args.stage_mask & 2u) {
        for (uint h = tgid; h < DENSE_NH; h += num_tgs) {
            const uint kvh = h / DENSE_GQA_RATIO;
            const bool write_kv = ((h % DENSE_GQA_RATIO) == 0u);

            if (tid < DENSE_HD) {
                s_q[tid]    = sc.q_tmp[h * DENSE_HD + tid];
                s_kcur[tid] = sc.k_tmp[kvh * DENSE_HD + tid];
                s_vcur[tid] = sc.v_tmp[kvh * DENSE_HD + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if DENSE_WEIGHTLESS_QK_NORM
            {
                float qsq = (tid < DENSE_HD) ? (s_q[tid] * s_q[tid]) : 0.0f;
                float ksq = (tid < DENSE_HD) ? (s_kcur[tid] * s_kcur[tid]) : 0.0f;
                float qss = simd_sum(qsq);
                float kss = simd_sum(ksq);
                if (lane == 0u) { s_aux[sg] = qss; s_l[sg] = kss; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float qt = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    float kt = simd_sum((lane < 8u) ? s_l[lane] : 0.0f);
                    if (lane == 0u) {
                        s_w[0] = rsqrt(qt / float(DENSE_HD) + eps) * DENSE_QK_SCALE_FACTOR;
                        s_w[1] = rsqrt(kt / float(DENSE_HD) + eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < DENSE_HD) {
                    s_q[tid]    *= s_w[0];
                    s_kcur[tid] *= s_w[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#elif DENSE_HAS_QK_NORM
            if (L.q_norm != nullptr || L.k_norm != nullptr) {
                float qsq = (tid < DENSE_HD) ? (s_q[tid] * s_q[tid]) : 0.0f;
                float ksq = (tid < DENSE_HD) ? (s_kcur[tid] * s_kcur[tid]) : 0.0f;
                float qss = simd_sum(qsq);
                float kss = simd_sum(ksq);
                if (lane == 0u) { s_aux[sg] = qss; s_l[sg] = kss; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float qt = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    float kt = simd_sum((lane < 8u) ? s_l[lane] : 0.0f);
                    if (lane == 0u) {
                        s_w[0] = rsqrt(qt / float(DENSE_HD) + eps);
                        s_w[1] = rsqrt(kt / float(DENSE_HD) + eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < DENSE_HD) {
                    if (L.q_norm != nullptr) s_q[tid]    *= s_w[0] * norm_w_f(L.q_norm[tid]) * DENSE_QK_SCALE_FACTOR;
                    if (L.k_norm != nullptr) s_kcur[tid] *= s_w[1] * norm_w_f(L.k_norm[tid]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#endif

#if DENSE_HAS_LAYER_ROPE_MASK
            if ((L.layer_flags & 1u) != 0u)
#endif
            if (tid < DENSE_ROPE_HALF) {
                float angle = float(pos) * DENSE_ROPE_INV_FREQ[tid];
                float cs = cos(angle);
                float sn = sin(angle);

                float q0 = s_q[tid];
                float q1 = s_q[tid + DENSE_ROPE_HALF];
                s_q[tid]                   = q0 * cs - q1 * sn;
                s_q[tid + DENSE_ROPE_HALF] = q1 * cs + q0 * sn;

                float k0 = s_kcur[tid];
                float k1 = s_kcur[tid + DENSE_ROPE_HALF];
                s_kcur[tid]                   = k0 * cs - k1 * sn;
                s_kcur[tid + DENSE_ROPE_HALF] = k1 * cs + k0 * sn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#if DENSE_HAS_SLIDING_WINDOW
            const uint t_start = (L.sliding_window > 0u && pos >= L.sliding_window) ? (pos + 1u - L.sliding_window) : 0u;
#else
            const uint t_start = 0u;
#endif

            const ulong kv_head_off = (ulong)kvh * (ulong)max_seq * (ulong)DENSE_HD;
#if DENSE_KV_Q4
            const ulong kv_q4_head_off = (ulong)kvh * (ulong)max_seq * (ulong)(DENSE_HD / 2u);
            const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)max_seq * (ulong)(DENSE_HD / 2u);
            const uint Q4_NG = DENSE_HD / 32u;
            if (tid < DENSE_HD) {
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
                if (write_kv && (tid & 1u) == 0u) {
                    const ulong boff = kv_q4_head_off + (ulong)pos * (ulong)(DENSE_HD / 2u) + (ulong)(tid >> 1);
                    ((device coherent(device) uchar*)L.k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                    ((device coherent(device) uchar*)L.v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
                }
                if (write_kv && lane == 0u) {
                    const ulong soff = ((ulong)kvh * (ulong)max_seq + (ulong)pos) * (ulong)Q4_NG + (ulong)sg;
                    ((device coherent(device) half2*)((device coherent(device) uchar*)L.k_cache + kv_sc_base))[soff] = half2(k_sc_h, k_mn_h);
                    ((device coherent(device) half2*)((device coherent(device) uchar*)L.v_cache + kv_sc_base))[soff] = half2(v_sc_h, v_mn_h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const coherent(device) half2* k_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)L.k_cache + kv_sc_base);
            device const coherent(device) half2* v_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)L.v_cache + kv_sc_base);
            const uint ELEMS = DENSE_HD / 32u;
            float q_reg[8];
            float out_reg[8];
            #pragma unroll
            for (uint e = 0u; e < ELEMS; ++e) {
                q_reg[e] = s_q[e * 32u + lane];
                out_reg[e] = 0.0f;
            }
            float m_sg = -INFINITY;
            float l_sg = 0.0f;
            for (uint t = t_start + sg; t <= pos; t += 8u) {
                const ulong soff = ((ulong)kvh * (ulong)max_seq + (ulong)t) * (ulong)Q4_NG;
                float dot_qk = 0.0f;
                if (t < pos) {
                    device const coherent(device) uchar* kp = (device const coherent(device) uchar*)L.k_cache + kv_q4_head_off + (ulong)t * (ulong)(DENSE_HD / 2u);
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        half2 ksm = k_scales[soff + e];
                        uchar kb = kp[e * 16u + (lane >> 1)];
                        float kq = float((lane & 1u) == 0u ? (kb & 0xFu) : (kb >> 4));
                        dot_qk = fma(q_reg[e], fma(kq, float(ksm.x), float(ksm.y)), dot_qk);
                    }
                } else {
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        dot_qk = fma(q_reg[e], s_kcur[e * 32u + lane], dot_qk);
                    }
                }
                float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
                float m_new = max(m_sg, score);
                float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                float w = exp(score - m_new);
                l_sg = fma(l_sg, alpha, w);
                if (t < pos) {
                    device const coherent(device) uchar* vp = (device const coherent(device) uchar*)L.v_cache + kv_q4_head_off + (ulong)t * (ulong)(DENSE_HD / 2u);
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        half2 vsm = v_scales[soff + e];
                        uchar vb = vp[e * 16u + (lane >> 1)];
                        float vq = float((lane & 1u) == 0u ? (vb & 0xFu) : (vb >> 4));
                        out_reg[e] = fma(out_reg[e], alpha, w * fma(vq, float(vsm.x), float(vsm.y)));
                    }
                } else {
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        out_reg[e] = fma(out_reg[e], alpha, w * s_vcur[e * 32u + lane]);
                    }
                }
                m_sg = m_new;
            }
#elif DENSE_KV_INT8
            const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)max_seq * (ulong)DENSE_HD;
            if (write_kv) {
                float k_am = simd_max((tid < DENSE_HD) ? fabs(s_kcur[tid]) : 0.0f);
                float v_am = simd_max((tid < DENSE_HD) ? fabs(s_vcur[tid]) : 0.0f);
                if (lane == 0u) { s_aux[sg] = k_am; s_l[sg] = v_am; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                    float vm = simd_max((lane < 8u) ? s_l[lane] : 0.0f);
                    if (lane == 0u) { s_w[0] = km; s_w[1] = vm; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float k_max = s_w[0], v_max = s_w[1];
                float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                if (tid < DENSE_HD) {
                    char kq = (char)rint(clamp(s_kcur[tid] * k_inv, -127.0f, 127.0f));
                    char vq = (char)rint(clamp(s_vcur[tid] * v_inv, -127.0f, 127.0f));
                    ((device coherent(device) char*)L.k_cache)[kv_head_off + (ulong)pos * DENSE_HD + tid] = kq;
                    ((device coherent(device) char*)L.v_cache)[kv_head_off + (ulong)pos * DENSE_HD + tid] = vq;
                    s_kcur[tid] = float(kq) * (k_max * (1.0f / 127.0f));
                    s_vcur[tid] = float(vq) * (v_max * (1.0f / 127.0f));
                }
                if (tid == 0u) {
                    const ulong soff = (ulong)kvh * (ulong)max_seq + (ulong)pos;
                    ((device coherent(device) float*)((device coherent(device) uchar*)L.k_cache + kv_sc_base))[soff] = k_max * (1.0f / 127.0f);
                    ((device coherent(device) float*)((device coherent(device) uchar*)L.v_cache + kv_sc_base))[soff] = v_max * (1.0f / 127.0f);
                }
            } else {
                float k_am = simd_max((tid < DENSE_HD) ? fabs(s_kcur[tid]) : 0.0f);
                float v_am = simd_max((tid < DENSE_HD) ? fabs(s_vcur[tid]) : 0.0f);
                if (lane == 0u) { s_aux[sg] = k_am; s_l[sg] = v_am; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                    float vm = simd_max((lane < 8u) ? s_l[lane] : 0.0f);
                    if (lane == 0u) { s_w[0] = km; s_w[1] = vm; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float k_max = s_w[0], v_max = s_w[1];
                float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                if (tid < DENSE_HD) {
                    s_kcur[tid] = float((char)rint(clamp(s_kcur[tid] * k_inv, -127.0f, 127.0f))) * (k_max * (1.0f / 127.0f));
                    s_vcur[tid] = float((char)rint(clamp(s_vcur[tid] * v_inv, -127.0f, 127.0f))) * (v_max * (1.0f / 127.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const coherent(device) float* k_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)L.k_cache + kv_sc_base);
            device const coherent(device) float* v_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)L.v_cache + kv_sc_base);
#if DENSE_HD == 128u
            float4 q4 = ((threadgroup float4*)s_q)[lane];
            float4 o4 = float4(0.0f);
            float m_sg = -INFINITY;
            float l_sg = 0.0f;

            for (uint t = t_start + sg; t <= pos; t += 8u) {
                const ulong soff = (ulong)kvh * (ulong)max_seq + (ulong)t;
                float4 k4 = (t < pos)
                    ? (float4(((device const coherent(device) char4*)((device const coherent(device) char*)L.k_cache + kv_head_off + (ulong)t * DENSE_HD))[lane]) * k_scales[soff])
                    : ((threadgroup float4*)s_kcur)[lane];
                float score = apply_attn_softcap(simd_sum(dot(q4, k4)) * attn_scale);
                float m_new = max(m_sg, score);
                float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                float w = exp(score - m_new);
                l_sg = fma(l_sg, alpha, w);
                float4 v4 = (t < pos)
                    ? (float4(((device const coherent(device) char4*)((device const coherent(device) char*)L.v_cache + kv_head_off + (ulong)t * DENSE_HD))[lane]) * v_scales[soff])
                    : ((threadgroup float4*)s_vcur)[lane];
                o4 = fma(o4, float4(alpha), float4(w) * v4);
                m_sg = m_new;
            }
#elif DENSE_HD == 64u
            float2 q2 = ((threadgroup float2*)s_q)[lane];
            float2 o2 = float2(0.0f);
            float m_sg = -INFINITY;
            float l_sg = 0.0f;

            for (uint t = t_start + sg; t <= pos; t += 8u) {
                const ulong soff = (ulong)kvh * (ulong)max_seq + (ulong)t;
                float2 k2 = (t < pos)
                    ? (float2(((device const coherent(device) char2*)((device const coherent(device) char*)L.k_cache + kv_head_off + (ulong)t * DENSE_HD))[lane]) * k_scales[soff])
                    : ((threadgroup float2*)s_kcur)[lane];
                float score = apply_attn_softcap(simd_sum(dot(q2, k2)) * attn_scale);
                float m_new = max(m_sg, score);
                float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                float w = exp(score - m_new);
                l_sg = fma(l_sg, alpha, w);
                float2 v2 = (t < pos)
                    ? (float2(((device const coherent(device) char2*)((device const coherent(device) char*)L.v_cache + kv_head_off + (ulong)t * DENSE_HD))[lane]) * v_scales[soff])
                    : ((threadgroup float2*)s_vcur)[lane];
                o2 = fma(o2, float2(alpha), float2(w) * v2);
                m_sg = m_new;
            }
#else
            const uint ELEMS = DENSE_HD / 32u;
            float q_reg[8];
            float out_reg[8];
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                q_reg[e] = s_q[e * 32u + lane];
                out_reg[e] = 0.0f;
            }
            float m_sg = -INFINITY;
            float l_sg = 0.0f;

            for (uint t = t_start + sg; t <= pos; t += 8u) {
                const ulong soff = (ulong)kvh * (ulong)max_seq + (ulong)t;
                float dot_qk = 0.0f;
                if (t < pos) {
                    device const coherent(device) char* kp = (device const coherent(device) char*)L.k_cache + kv_head_off + (ulong)t * DENSE_HD;
                    float ks = k_scales[soff];
                    #pragma unroll
                    for (uint e = 0; e < ELEMS; ++e) {
                        dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]) * ks, dot_qk);
                    }
                } else {
                    #pragma unroll
                    for (uint e = 0; e < ELEMS; ++e) {
                        dot_qk = fma(q_reg[e], s_kcur[e * 32u + lane], dot_qk);
                    }
                }
                float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
                float m_new = max(m_sg, score);
                float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                float w = exp(score - m_new);
                l_sg = fma(l_sg, alpha, w);
                if (t < pos) {
                    device const coherent(device) char* vp = (device const coherent(device) char*)L.v_cache + kv_head_off + (ulong)t * DENSE_HD;
                    float wv = w * v_scales[soff];
                    #pragma unroll
                    for (uint e = 0; e < ELEMS; ++e) {
                        out_reg[e] = fma(out_reg[e], alpha, wv * float(vp[e * 32u + lane]));
                    }
                } else {
                    #pragma unroll
                    for (uint e = 0; e < ELEMS; ++e) {
                        out_reg[e] = fma(out_reg[e], alpha, w * s_vcur[e * 32u + lane]);
                    }
                }
                m_sg = m_new;
            }
#endif
#else
            if (write_kv && tid < DENSE_HD) {
                L.k_cache[kv_head_off + (ulong)pos * DENSE_HD + tid] = half(s_kcur[tid]);
                L.v_cache[kv_head_off + (ulong)pos * DENSE_HD + tid] = half(s_vcur[tid]);
            }

            if (tid < DENSE_HD) {
                s_kcur[tid] = float(half(s_kcur[tid]));
                s_vcur[tid] = float(half(s_vcur[tid]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if DENSE_HD == 128u
            // Vectorized L1-cached half4 KV loads: 1 load for K + 1 load for V per token!
            float4 q4 = ((threadgroup float4*)s_q)[lane];
            float4 o4 = float4(0.0f);
            float m_sg = -INFINITY;
            float l_sg = 0.0f;

            for (uint t = t_start + sg; t <= pos; t += 8u) {
                float4 k4 = (t < pos)
                    ? float4(((device const coherent(device) half4*)(L.k_cache + kv_head_off + (ulong)t * DENSE_HD))[lane])
                    : ((threadgroup float4*)s_kcur)[lane];
                float score = apply_attn_softcap(simd_sum(dot(q4, k4)) * attn_scale);
                float m_new = max(m_sg, score);
                float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                float w = exp(score - m_new);
                l_sg = fma(l_sg, alpha, w);
                float4 v4 = (t < pos)
                    ? float4(((device const coherent(device) half4*)(L.v_cache + kv_head_off + (ulong)t * DENSE_HD))[lane])
                    : ((threadgroup float4*)s_vcur)[lane];
                o4 = fma(o4, float4(alpha), float4(w) * v4);
                m_sg = m_new;
            }
#elif DENSE_HD == 64u
            // Vectorized half2 KV loads: 1 load for K + 1 load for V per token!
            float2 q2 = ((threadgroup float2*)s_q)[lane];
            float2 o2 = float2(0.0f);
            float m_sg = -INFINITY;
            float l_sg = 0.0f;

            for (uint t = t_start + sg; t <= pos; t += 8u) {
                float2 k2 = (t < pos)
                    ? float2(((device const coherent(device) half2*)(L.k_cache + kv_head_off + (ulong)t * DENSE_HD))[lane])
                    : ((threadgroup float2*)s_kcur)[lane];
                float score = apply_attn_softcap(simd_sum(dot(q2, k2)) * attn_scale);
                float m_new = max(m_sg, score);
                float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                float w = exp(score - m_new);
                l_sg = fma(l_sg, alpha, w);
                float2 v2 = (t < pos)
                    ? float2(((device const coherent(device) half2*)(L.v_cache + kv_head_off + (ulong)t * DENSE_HD))[lane])
                    : ((threadgroup float2*)s_vcur)[lane];
                o2 = fma(o2, float2(alpha), float2(w) * v2);
                m_sg = m_new;
            }
#else
            const uint ELEMS = DENSE_HD / 32u;
            float q_reg[8];
            float out_reg[8];
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                q_reg[e] = s_q[e * 32u + lane];
                out_reg[e] = 0.0f;
            }
            float m_sg = -INFINITY;
            float l_sg = 0.0f;

            for (uint t = t_start + sg; t <= pos; t += 8u) {
                float dot_qk = 0.0f;
                if (t < pos) {
                    device const coherent(device) half* kp = L.k_cache + kv_head_off + (ulong)t * DENSE_HD;
                    #pragma unroll
                    for (uint e = 0; e < ELEMS; ++e) {
                        dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
                    }
                } else {
                    #pragma unroll
                    for (uint e = 0; e < ELEMS; ++e) {
                        dot_qk = fma(q_reg[e], s_kcur[e * 32u + lane], dot_qk);
                    }
                }
                float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
                float m_new = max(m_sg, score);
                float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                float w = exp(score - m_new);
                l_sg = fma(l_sg, alpha, w);
                if (t < pos) {
                    device const coherent(device) half* vp = L.v_cache + kv_head_off + (ulong)t * DENSE_HD;
                    #pragma unroll
                    for (uint e = 0; e < ELEMS; ++e) {
                        out_reg[e] = fma(out_reg[e], alpha, w * float(vp[e * 32u + lane]));
                    }
                } else {
                    #pragma unroll
                    for (uint e = 0; e < ELEMS; ++e) {
                        out_reg[e] = fma(out_reg[e], alpha, w * s_vcur[e * 32u + lane]);
                    }
                }
                m_sg = m_new;
            }
#endif
#endif

            if (lane == 0u) {
                s_aux[sg] = m_sg;
                s_l[sg] = l_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float gm = simd_max((lane < 8u) ? s_aux[lane] : -INFINITY);
                float sc_l = (lane < 8u && s_aux[lane] != -INFINITY) ? (s_l[lane] * exp(s_aux[lane] - gm)) : 0.0f;
                float gl = simd_sum(sc_l);
                if (lane < 8u) {
                    s_w[lane] = (s_aux[lane] != -INFINITY && gl > 0.0f) ? (exp(s_aux[lane] - gm) / gl) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Parallel 1-barrier merge via s_out (replaces 8 sequential barriers!)
            float my_scale = s_w[sg];
#if !DENSE_KV_Q4 && DENSE_HD == 128u
            ((threadgroup float4*)(s_out + sg * DENSE_HD))[lane] = o4 * my_scale;
#elif !DENSE_KV_Q4 && DENSE_HD == 64u
            ((threadgroup float2*)(s_out + sg * DENSE_HD))[lane] = o2 * my_scale;
#else
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                s_out[sg * DENSE_HD + e * 32u + lane] = out_reg[e] * my_scale;
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < DENSE_HD) {
                float acc = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    acc += s_out[s * DENSE_HD + tid];
                }
#if DENSE_HAS_ATTN_GATE
                float g = sc.attn_gate_tmp[h * DENSE_HD + tid];
                acc *= 1.0f / (1.0f + exp(-g));
#endif
                s_q[tid] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Write compact unscaled half attn_half[h*HD .. (h+1)*HD] & group sums attn_gsum
            const uint hd_groups = DENSE_HD >> 6;
            if (sg < hd_groups) {
                uint idx0 = sg * 64u + lane * 2u;
                half h0 = half(s_q[idx0]);
                half h1 = half(s_q[idx0 + 1u]);
                float gsum = simd_sum(float(h0) + float(h1));
                uint out_base = h * DENSE_HD + idx0;
                sc.attn_half[out_base]      = h0;
                sc.attn_half[out_base + 1u] = h1;
                if (lane == 0u) sc.attn_gsum[h * hd_groups + sg] = gsum;
            }
        }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE C: O-Projection + Residual Add (Bank-Conflict-Free 68u Stride!)
        // --------------------------------------------------------------------
        if (args.stage_mask & 4u) {
#if DENSE_USE_TG_Q
        {
            const uint total_8 = DENSE_Q_DIM >> 3;
            device const coherent(device) uint4* src_u4 = (device const coherent(device) uint4*)sc.attn_half;
            for (uint idx = tid; idx < total_8; idx += 256u) {
                uint lg = idx >> 3;
                uint sub8 = idx & 7u;
                uint4 raw = src_u4[idx];
                threadgroup half4* dst = (threadgroup half4*)(s_xh + lg * 68u + sub8 * 8u);
                dst[0] = as_type<half4>(raw.xy);
                dst[1] = as_type<half4>(raw.zw);
            }
            if (tid < DENSE_Q_GROUPS) s_gsum[tid] = sc.attn_gsum[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
#if DENSE_H <= 1024u && DENSE_USE_TG_Q
        // 16-lane half-SG packing: finishes all 1024 rows in 1 wave at 100% SIMD utilization!
        {
            const uint half_id = lane >> 4;
            const uint hl = lane & 15u;
            const uint total_half_sgs = total_sgs * 2u;
            for (uint row = global_sg * 2u + half_id; row < DENSE_H; row += total_half_sgs) {
                device const uchar* r0 = L.o_p + (ulong)row * q_row_bytes;
                float a0 = 0.0f;
                for (uint g = hl; g < DENSE_Q_GROUPS; g += 16u) {
                    const ulong wo = q_sb_bytes + g * DENSE_W_STRIDE;
                    SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
                    float d = dense_dot_h4_tg(r0 + wo, (const threadgroup half4*)(s_xh + g * 68u));
                    a0 += fma(float(sb0.x), d, float(sb0.y) * s_gsum[g]);
                }
                float v0 = half_sg_sum16(a0);
#if DENSE_HAS_SANDWICH_NORM
                if (hl == 0u) sc.residual_tmp[row] = v0;
#else
                if (hl == 0u) sc.hidden[row] += v0;
#endif
            }
        }
#else
        // 1 row/SG eliminates wave-tail waste on H=2048 (3 waves of 1 row vs 2 waves of 2 rows!)
        for (uint row = global_sg; row < DENSE_H; row += total_sgs) {
            device const uchar* r0 = L.o_p + (ulong)row * q_row_bytes;
            float a0 = 0.0f;
            for (uint g = lane; g < DENSE_Q_GROUPS; g += 32u) {
                const ulong wo = q_sb_bytes + g * DENSE_W_STRIDE;
                SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
#if DENSE_USE_TG_Q
                float d = dense_dot_h4_tg(r0 + wo, (const threadgroup half4*)(s_xh + g * 68u));
                float gx = s_gsum[g];
#else
                float d = dense_dot_h4_dev_coh(r0 + wo, (device const coherent(device) half4*)(sc.attn_half + g * 64u));
                float gx = sc.attn_gsum[g];
#endif
                a0 += fma(float(sb0.x), d, float(sb0.y) * gx);
            }
            float v0 = simd_sum(a0);
#if DENSE_HAS_SANDWICH_NORM
            if (lane == 0u) sc.residual_tmp[row] = v0;
#else
            if (lane == 0u) sc.hidden[row] += v0;
#endif
        }
#endif
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#if DENSE_HAS_SANDWICH_NORM
        if ((args.stage_mask & 4u) && tgid == 0u) {
            apply_post_norm_res_b1(
                sc.hidden, sc.residual_tmp, L.post_attention_layernorm, DENSE_POST_NORM_EPS,
                tid, sg, lane, s_aux, s_scalar
            );
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#endif

        // --------------------------------------------------------------------
        // STAGE D: Post-Attention / Pre-FFN RMSNorm + Paired Gate+Up+SwiGLU (half4 TG-SRAM)
        // --------------------------------------------------------------------
        if (args.stage_mask & 8u) {
#if DENSE_HAS_SANDWICH_NORM
        device const SB_TYPE* ffn_in_norm = L.pre_feedforward_layernorm;
#else
        device const SB_TYPE* ffn_in_norm = L.post_attention_layernorm;
#endif
#if DENSE_USE_TG_X
        compute_rmsnorm_half_tg(
            sc.hidden, ffn_in_norm, eps, tid, sg, lane,
            s_xh, s_gsum, s_aux, s_scalar, sc.x_half, sc.x_gsum
        );
#else
        if (tgid == 0u) {
            compute_rmsnorm_half_tg(
                sc.hidden, ffn_in_norm, eps, tid, sg, lane,
                s_xh, s_gsum, s_aux, s_scalar, sc.x_half, sc.x_gsum
            );
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#endif

#if DENSE_H_GROUPS == 16u && DENSE_USE_TG_X_F32
        // Half-SG packing + Bank-conflict-free pre-scaled FP32 paired gate+up!
        const uint half_id = lane >> 4;
        const uint g = lane & 15u;
        const uint total_half_sgs = total_sgs * 2u;
        const threadgroup float4* xp = (const threadgroup float4*)(((const threadgroup float*)s_xh) + g * 68u);
        const float gx = s_gsum[g];
        const ulong wo = h_sb_bytes + g * DENSE_W_STRIDE;
        for (uint row = global_sg * 2u + half_id; row < DENSE_INTER; row += total_half_sgs) {
            device const uchar* pg = L.gate_up_p + (ulong)row * (h_row_bytes * 2ul);
            device const uchar* pu = pg + h_row_bytes;
            SB2_TYPE gsb = ((device const SB2_TYPE*)pg)[g];
            SB2_TYPE usb = ((device const SB2_TYPE*)pu)[g];
            float2 dp = dense_dot_f4_tg_pair(pg + wo, pu + wo, xp);
            float gv = half_sg_sum16(fma(float(gsb.x), dp.x, float(gsb.y) * gx));
            float uv = half_sg_sum16(fma(float(usb.x), dp.y, float(usb.y) * gx));
            if (g == 0u) sc.inter_half[row] = half(silu_f(gv) * uv);
        }
#else
        for (uint row = global_sg; row < DENSE_INTER; row += total_sgs) {
            device const uchar* pg = L.gate_up_p + (ulong)row * (h_row_bytes * 2ul);
            device const uchar* pu = pg + h_row_bytes;
            float gacc = 0.0f;
            float uacc = 0.0f;
            for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
                const ulong wo = h_sb_bytes + g * DENSE_W_STRIDE;
                SB2_TYPE gsb = ((device const SB2_TYPE*)pg)[g];
                SB2_TYPE usb = ((device const SB2_TYPE*)pu)[g];
#if DENSE_USE_TG_X_F32
                float2 dp = dense_dot_f4_tg_pair(pg + wo, pu + wo, (const threadgroup float4*)(((const threadgroup float*)s_xh) + g * 68u));
                float gx = s_gsum[g];
#elif DENSE_USE_TG_X
                float2 dp = dense_dot_h4_tg_pair(pg + wo, pu + wo, (const threadgroup half4*)(s_xh + g * 68u));
                float gx = s_gsum[g];
#else
                device const coherent(device) half4* xp = (device const coherent(device) half4*)(sc.x_half + g * 64u);
                float2 dp = float2(dense_dot_h4_dev_coh(pg + wo, xp), dense_dot_h4_dev_coh(pu + wo, xp));
                float gx = sc.x_gsum[g];
#endif
                gacc += fma(float(gsb.x), dp.x, float(gsb.y) * gx);
                uacc += fma(float(usb.x), dp.y, float(usb.y) * gx);
            }
            float gv = simd_sum(gacc);
            float uv = simd_sum(uacc);
            if (lane == 0u) sc.inter_half[row] = half(silu_f(gv) * uv);
        }
#endif
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE E: Down Projection + Residual Add (64-Group Tiled, 8.5 KB SRAM, Bank-Free!)
        // --------------------------------------------------------------------
        if (args.stage_mask & 16u) {
        const uint sub8 = tid & 7u;
        device const coherent(device) uint4* src_u4 = (device const coherent(device) uint4*)sc.inter_half;
        for (uint g_base = 0u; g_base < DENSE_I_GROUPS; g_base += 64u) {
            const uint n_g = min(64u, DENSE_I_GROUPS - g_base);
            const uint tile_u4 = n_g * 8u;
            const uint src_off_u4 = g_base * 8u;
            for (uint idx = tid; idx < tile_u4; idx += 256u) {
                uint4 raw = src_u4[src_off_u4 + idx];
                uint lg = idx >> 3;
                half4 ha = as_type<half4>(raw.xy);
                half4 hb = as_type<half4>(raw.zw);
                threadgroup half4* dst = (threadgroup half4*)(s_xh + lg * 68u + sub8 * 8u);
                dst[0] = ha;
                dst[1] = hb;
                float4 s4 = float4(ha) + float4(hb);
                float gp = (s4.x + s4.y) + (s4.z + s4.w);
                gp += simd_shuffle_xor(gp, 1u);
                gp += simd_shuffle_xor(gp, 2u);
                gp += simd_shuffle_xor(gp, 4u);
                if (sub8 == 0u) s_gsum[lg] = gp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if DENSE_H <= 1024u || (DENSE_I_GROUPS % 32u == 16u)
            // 16-lane half-SG packing: 48/16 = 3 exact groups/lane (100% SIMD utilization, 0 idle lanes!)
            {
                const uint half_id = lane >> 4;
                const uint hl = lane & 15u;
                const uint total_half_sgs = total_sgs * 2u;
                for (uint row = global_sg * 2u + half_id; row < DENSE_H; row += total_half_sgs) {
                    device const uchar* r0 = L.down_p + (ulong)row * i_row_bytes;
                    float a0 = 0.0f;
                    for (uint lg = hl; lg < n_g; lg += 16u) {
                        const uint g = g_base + lg;
                        const ulong wo = i_sb_bytes + g * DENSE_W_STRIDE;
                        SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
                        float d = dense_dot_h4_tg(r0 + wo, (const threadgroup half4*)(s_xh + lg * 68u));
                        a0 += fma(float(sb0.x), d, float(sb0.y) * s_gsum[lg]);
                    }
                    float v0 = half_sg_sum16(a0);
#if DENSE_HAS_SANDWICH_NORM
                    if (hl == 0u) {
                        if (g_base == 0u) sc.residual_tmp[row] = v0;
                        else              sc.residual_tmp[row] += v0;
                    }
#else
                    if (hl == 0u) sc.hidden[row] += v0;
#endif
                }
            }
#else
            // 1 row/SG eliminates 86% wave-tail waste on H=2048 at 112 TGs!
            for (uint row = global_sg; row < DENSE_H; row += total_sgs) {
                device const uchar* r0 = L.down_p + (ulong)row * i_row_bytes;
                float a0 = 0.0f;
                for (uint lg = lane; lg < n_g; lg += 32u) {
                    const uint g = g_base + lg;
                    const ulong wo = i_sb_bytes + g * DENSE_W_STRIDE;
                    SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
                    float d = dense_dot_h4_tg(r0 + wo, (const threadgroup half4*)(s_xh + lg * 68u));
                    a0 += fma(float(sb0.x), d, float(sb0.y) * s_gsum[lg]);
                }
                float v0 = simd_sum(a0);
#if DENSE_HAS_SANDWICH_NORM
                if (lane == 0u) {
                    if (g_base == 0u) sc.residual_tmp[row] = v0;
                    else              sc.residual_tmp[row] += v0;
                }
#else
                if (lane == 0u) sc.hidden[row] += v0;
#endif
            }
#endif
            if (g_base + 64u < DENSE_I_GROUPS) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#if DENSE_HAS_SANDWICH_NORM
        if ((args.stage_mask & 16u) && tgid == 0u) {
            apply_post_norm_res_b1(
                sc.hidden, sc.residual_tmp, L.post_feedforward_layernorm, DENSE_POST_NORM_EPS,
                tid, sg, lane, s_aux, s_scalar
            );
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#endif
        if (sc.df_taps != nullptr && tgid == 0u) {
            #pragma unroll
            for (uint ts = 0u; ts < 5u; ++ts) {
                if (sc.df_tap_layers[ts] == l) {
                    device coherent(device) float* dst = sc.df_taps + (ulong)ts * (ulong)DENSE_H;
                    for (uint i = tid; i < DENSE_H; i += 256u) {
                        dst[i] = sc.hidden[i];
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // FINAL STAGE: Either Fused 1-Dispatch LM Head + Argmax (mask bit 5)
    //              OR write final_half/final_gsum for separate LM Head!
    // ------------------------------------------------------------------------
    if (args.stage_mask & 32u) {
#if DENSE_USE_TG_X
        compute_rmsnorm_half_tg(
            sc.hidden, sc.final_norm_w, eps, tid, sg, lane,
            s_xh, s_gsum, s_aux, s_scalar, sc.final_half, sc.final_gsum, true
        );
#else
        if (tgid == 0u) {
            compute_rmsnorm_half_tg(
                sc.hidden, sc.final_norm_w, eps, tid, sg, lane,
                s_xh, s_gsum, s_aux, s_scalar, sc.final_half, sc.final_gsum, true
            );
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#endif
        const uint V = args.vocab_size;
        float best_v = -INFINITY;
        uint  best_i = 0u;

#if DENSE_H_GROUPS == 16u && DENSE_USE_TG_X_F32
        const uint half_id = lane >> 4;
        const uint g = lane & 15u;
        const threadgroup float4* xp = (const threadgroup float4*)(((const threadgroup float*)s_xh) + g * 68u);
        const float gx = s_gsum[g];
        const ulong wo = h_sb_bytes + g * DENSE_W_STRIDE;
        const uint total_w = total_sgs * 2u;
        const uint wid = global_sg * 2u + half_id;
        const uint rows_per_w = (V + total_w - 1u) / total_w;
        const uint row_start = wid * rows_per_w;
        const uint row_end = min(row_start + rows_per_w, V);
        uint row = row_start;
        for (; row + 1u < row_end; row += 2u) {
            device const uchar* r0 = sc.lm_p + (ulong)row * h_row_bytes;
            device const uchar* r1 = r0 + h_row_bytes;
            SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
            SB2_TYPE sb1 = ((device const SB2_TYPE*)r1)[g];
            float2 dp = dense_dot_f4_tg_pair(r0 + wo, r1 + wo, xp);
            float v0 = apply_final_softcap(half_sg_sum16(fma(float(sb0.x), dp.x, float(sb0.y) * gx)));
            float v1 = apply_final_softcap(half_sg_sum16(fma(float(sb1.x), dp.y, float(sb1.y) * gx)));
            if (g == 0u) {
                if (steps == 1u) {
                    sc.logits[row]      = v0;
                    sc.logits[row + 1u] = v1;
                }
                if (v0 > best_v || (v0 == best_v && row < best_i)) { best_v = v0; best_i = row; }
                if (v1 > best_v || (v1 == best_v && (row + 1u) < best_i)) { best_v = v1; best_i = row + 1u; }
            }
        }
        if (row < row_end) {
            device const uchar* r0 = sc.lm_p + (ulong)row * h_row_bytes;
            SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
            float v0 = apply_final_softcap(half_sg_sum16(fma(float(sb0.x), dense_dot_f4_tg(r0 + wo, xp), float(sb0.y) * gx)));
            if (g == 0u) {
                if (steps == 1u) sc.logits[row] = v0;
                if (v0 > best_v || (v0 == best_v && row < best_i)) { best_v = v0; best_i = row; }
            }
        }
#else
        const uint rows_per_w = (V + total_sgs - 1u) / total_sgs;
        const uint row_start = global_sg * rows_per_w;
        const uint row_end = min(row_start + rows_per_w, V);
        uint row = row_start;
        for (; row + 1u < row_end; row += 2u) {
            device const uchar* r0 = sc.lm_p + (ulong)row * h_row_bytes;
            device const uchar* r1 = r0 + h_row_bytes;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
                const ulong wo = h_sb_bytes + g * DENSE_W_STRIDE;
                SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
                SB2_TYPE sb1 = ((device const SB2_TYPE*)r1)[g];
#if DENSE_USE_TG_X_F32
                float2 dp = dense_dot_f4_tg_pair(r0 + wo, r1 + wo, (const threadgroup float4*)(((const threadgroup float*)s_xh) + g * 68u));
                float gx = s_gsum[g];
#elif DENSE_USE_TG_X
                float2 dp = dense_dot_h4_tg_pair(r0 + wo, r1 + wo, (const threadgroup half4*)(s_xh + g * 68u));
                float gx = s_gsum[g];
#else
                device const coherent(device) half4* xp = (device const coherent(device) half4*)(sc.final_half + g * 64u);
                float2 dp = float2(dense_dot_h4_dev_coh(r0 + wo, xp), dense_dot_h4_dev_coh(r1 + wo, xp));
                float gx = sc.final_gsum[g];
#endif
                a0 += fma(float(sb0.x), dp.x, float(sb0.y) * gx);
                a1 += fma(float(sb1.x), dp.y, float(sb1.y) * gx);
            }
            float v0 = apply_final_softcap(simd_sum(a0));
            float v1 = apply_final_softcap(simd_sum(a1));
            if (lane == 0u) {
                if (steps == 1u) {
                    sc.logits[row]      = v0;
                    sc.logits[row + 1u] = v1;
                }
                if (v0 > best_v || (v0 == best_v && row < best_i)) { best_v = v0; best_i = row; }
                if (v1 > best_v || (v1 == best_v && (row + 1u) < best_i)) { best_v = v1; best_i = row + 1u; }
            }
        }
        if (row < row_end) {
            device const uchar* r0 = sc.lm_p + (ulong)row * h_row_bytes;
            float a0 = 0.0f;
            for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
                const ulong wo = h_sb_bytes + g * DENSE_W_STRIDE;
                SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
#if DENSE_USE_TG_X_F32
                float d = dense_dot_f4_tg(r0 + wo, (const threadgroup float4*)(((const threadgroup float*)s_xh) + g * 68u));
                float gx = s_gsum[g];
#elif DENSE_USE_TG_X
                float d = dense_dot_h4_tg(r0 + wo, (const threadgroup half4*)(s_xh + g * 68u));
                float gx = s_gsum[g];
#else
                float d = dense_dot_h4_dev_coh(r0 + wo, (device const coherent(device) half4*)(sc.final_half + g * 64u));
                float gx = sc.final_gsum[g];
#endif
                a0 += fma(float(sb0.x), d, float(sb0.y) * gx);
            }
            float v0 = apply_final_softcap(simd_sum(a0));
            if (lane == 0u) {
                if (steps == 1u) sc.logits[row] = v0;
                if (v0 > best_v || (v0 == best_v && row < best_i)) { best_v = v0; best_i = row; }
            }
        }
#endif
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_aux[sg] = best_v; s_idx[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float bv = (lane < 8u) ? s_aux[lane] : -INFINITY;
            uint  bi = (lane < 8u) ? s_idx[lane] : 0u;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                uint  oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sc.part_val[tgid] = bv; sc.part_idx[tgid] = bi; }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        if (tgid == 0u) {
            float bv = -INFINITY;
            uint  bi = 0u;
            for (uint i = tid; i < num_tgs; i += 256u) {
                float v = sc.part_val[i];
                uint  id = sc.part_idx[i];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                uint  oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { s_aux[sg] = bv; s_idx[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float v = (lane < 8u) ? s_aux[lane] : -INFINITY;
                uint  i = (lane < 8u) ? s_idx[lane] : 0u;
                for (uint off = 4u; off > 0u; off >>= 1) {
                    float ov = simd_shuffle_xor(v, off);
                    uint  oi = simd_shuffle_xor(i, off);
                    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
                }
                if (lane == 0u) {
                    sc.out_id[0] = i;
                    sc.out_val[0] = v;
                    if (steps > 1u) {
                        sc.burst_tokens[step] = i;
                        sc.burst_next_tok[0] = i;
                        bool is_eos = (i == args.eos0 || i == args.eos1 || i == args.eos2);
                        sc.burst_next_tok[1] = is_eos ? 1u : 0u;
                        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                        atomic_store_explicit(sc.burst_count, step + 1u, memory_order_relaxed);
                    }
                }
            }
        }
        if (step + 1u < steps) {
            grid_barrier(bar, tid, num_tgs, expected_epoch);
            if (sc.burst_next_tok[1] != 0u) break;
            cur_tok = sc.burst_next_tok[0];
            pos += 1u;
        }
    } else if (tgid == 0u) {
        float sq = 0.0f;
        for (uint i = tid; i < DENSE_H; i += 256u) {
            float v = sc.hidden[i];
            sq = fma(v, v, sq);
        }
        float ssq = simd_sum(sq);
        if (lane == 0u) s_aux[sg] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = s_scalar;
        for (uint g = sg; g < DENSE_H_GROUPS; g += 8u) {
            uint idx0 = g * 64u + lane * 2u;
            half h0 = half(sc.hidden[idx0]      * inv_rms * final_norm_w_f(sc.final_norm_w[idx0]));
            half h1 = half(sc.hidden[idx0 + 1u] * inv_rms * final_norm_w_f(sc.final_norm_w[idx0 + 1u]));
            float gsum = simd_sum(float(h0) + float(h1));
            sc.final_half[idx0]      = h0;
            sc.final_half[idx0 + 1u] = h1;
            if (lane == 0u) sc.final_gsum[g] = gsum;
        }
    }
    } // end for (step)
}

// ============================================================================
// 2. FUSED HIGH-BANDWIDTH half4 LM HEAD + ARGMAX (512 TGs x 128 thr -> 500+ GB/s!)
// ============================================================================
struct DenseLmArgs {
    uint vocab_size;
    uint b;
};

kernel void dense_lm_head_argmax_b1(
    device const uchar*   lm_p       [[buffer(0)]],
    device const half*    final_half [[buffer(1)]],
    device const float*   final_gsum [[buffer(2)]],
    device float*         logits     [[buffer(3)]],
    device float*         part_val   [[buffer(4)]],
    device uint*          part_idx   [[buffer(5)]],
    constant DenseLmArgs& args       [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint num_tgs                     [[threadgroups_per_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    // 128 threads = 4 SGs; load final_half[0..H] into TG SRAM ONCE per TG!
#if DENSE_USE_TG_X
    alignas(16) threadgroup half  s_xh[DENSE_H_GROUPS * 68u];
    threadgroup float s_gsum[DENSE_H_GROUPS];
    {
        const uint total_8 = DENSE_H >> 3;
        device const uint4* src_u4 = (device const uint4*)final_half;
        for (uint idx = tid; idx < total_8; idx += 128u) {
            uint lg = idx >> 3;
            uint sub8 = idx & 7u;
            uint4 raw = src_u4[idx];
            threadgroup half4* dst = (threadgroup half4*)(s_xh + lg * 68u + sub8 * 8u);
            dst[0] = as_type<half4>(raw.xy);
            dst[1] = as_type<half4>(raw.zw);
        }
        if (tid < DENSE_H_GROUPS) s_gsum[tid] = final_gsum[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
    threadgroup float sv[4];
    threadgroup uint  si[4];

    const ulong row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
    const ulong sb_bytes  = (ulong)DENSE_H_GROUPS * 4ul;
    const uint V = args.vocab_size;

    float best_v = -INFINITY;
    uint  best_i = 0u;

#if DENSE_H_GROUPS == 16u && DENSE_USE_TG_X
    // Contiguous tiles + 2-row pairing (16 lanes/row, 2 rows/iter -> 2x MLP + coalesced DRAM!)
    const uint half_id = lane >> 4;
    const uint g = lane & 15u;
    const threadgroup half4* xp = (const threadgroup half4*)(s_xh + g * 68u);
    const float gx = s_gsum[g];
    const ulong wo = sb_bytes + g * DENSE_W_STRIDE;
    const uint total_w = num_tgs * 8u;
    const uint wid = tgid * 8u + sg * 2u + half_id;
    const uint rows_per_w = (V + total_w - 1u) / total_w;
    const uint row_start = wid * rows_per_w;
    const uint row_end = min(row_start + rows_per_w, V);
    uint row = row_start;
    for (; row + 1u < row_end; row += 2u) {
        device const uchar* r0 = lm_p + (ulong)row * row_bytes;
        device const uchar* r1 = r0 + row_bytes;
        SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
        SB2_TYPE sb1 = ((device const SB2_TYPE*)r1)[g];
        float2 dp = dense_dot_h4_tg_pair(r0 + wo, r1 + wo, xp);
        float v0 = apply_final_softcap(half_sg_sum16(fma(float(sb0.x), dp.x, float(sb0.y) * gx)));
        float v1 = apply_final_softcap(half_sg_sum16(fma(float(sb1.x), dp.y, float(sb1.y) * gx)));
        if (g == 0u) {
            logits[row]      = v0;
            logits[row + 1u] = v1;
            if (v0 > best_v || (v0 == best_v && row < best_i)) { best_v = v0; best_i = row; }
            if (v1 > best_v || (v1 == best_v && (row + 1u) < best_i)) { best_v = v1; best_i = row + 1u; }
        }
    }
    if (row < row_end) {
        device const uchar* r0 = lm_p + (ulong)row * row_bytes;
        SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
        float v0 = apply_final_softcap(half_sg_sum16(fma(float(sb0.x), dense_dot_h4_tg(r0 + wo, xp), float(sb0.y) * gx)));
        if (g == 0u) {
            logits[row] = v0;
            if (v0 > best_v || (v0 == best_v && row < best_i)) { best_v = v0; best_i = row; }
        }
    }
#else
    const uint total_w = num_tgs * 4u;
    const uint wid = tgid * 4u + sg;
    const uint rows_per_w = (V + total_w - 1u) / total_w;
    const uint row_start = wid * rows_per_w;
    const uint row_end = min(row_start + rows_per_w, V);
    uint row = row_start;
    for (; row + 1u < row_end; row += 2u) {
        device const uchar* r0 = lm_p + (ulong)row * row_bytes;
        device const uchar* r1 = r0 + row_bytes;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
            const ulong wo = sb_bytes + g * DENSE_W_STRIDE;
            SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
            SB2_TYPE sb1 = ((device const SB2_TYPE*)r1)[g];
#if DENSE_USE_TG_X
            float2 dp = dense_dot_h4_tg_pair(r0 + wo, r1 + wo, (const threadgroup half4*)(s_xh + g * 68u));
            float gx = s_gsum[g];
#else
            device const half4* xp = (device const half4*)(final_half + g * 64u);
            float2 dp = float2(dense_dot_h4_dev(r0 + wo, xp), dense_dot_h4_dev(r1 + wo, xp));
            float gx = final_gsum[g];
#endif
            a0 += fma(float(sb0.x), dp.x, float(sb0.y) * gx);
            a1 += fma(float(sb1.x), dp.y, float(sb1.y) * gx);
        }
        float v0 = apply_final_softcap(simd_sum(a0));
        float v1 = apply_final_softcap(simd_sum(a1));
        if (lane == 0u) {
            logits[row]      = v0;
            logits[row + 1u] = v1;
            if (v0 > best_v || (v0 == best_v && row < best_i)) { best_v = v0; best_i = row; }
            if (v1 > best_v || (v1 == best_v && (row + 1u) < best_i)) { best_v = v1; best_i = row + 1u; }
        }
    }
    if (row < row_end) {
        device const uchar* r0 = lm_p + (ulong)row * row_bytes;
        float a0 = 0.0f;
        for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
            const ulong wo = sb_bytes + g * DENSE_W_STRIDE;
            SB2_TYPE sb0 = ((device const SB2_TYPE*)r0)[g];
#if DENSE_USE_TG_X
            float d = dense_dot_h4_tg(r0 + wo, (const threadgroup half4*)(s_xh + g * 68u));
            float gx = s_gsum[g];
#else
            device const half4* xp = (device const half4*)(final_half + g * 64u);
            float d = dense_dot_h4_dev(r0 + wo, xp);
            float gx = final_gsum[g];
#endif
            a0 += fma(float(sb0.x), d, float(sb0.y) * gx);
        }
        float v0 = apply_final_softcap(simd_sum(a0));
        if (lane == 0u) {
            logits[row] = v0;
            if (v0 > best_v || (v0 == best_v && row < best_i)) { best_v = v0; best_i = row; }
        }
    }
#endif

    // Reduce best across SG then across 4 SGs in TG!
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        }
        part_val[tgid] = bv;
        part_idx[tgid] = bi;
    }
}

// Reduce N <= 512 partial argmax values in 1 TG of 256 threads!
kernel void dense_argmax_final_n(
    device const float*   part_val [[buffer(0)]],
    device const uint*    part_idx [[buffer(1)]],
    device uint*          out_id   [[buffer(2)]],
    device float*         out_val  [[buffer(3)]],
    constant DenseLmArgs& args     [[buffer(4)]], // args.b = number of partials
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < args.b; i += 256u) {
        float v = part_val[i];
        uint  id = part_idx[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        uint  i = (lane < 8u) ? si[lane] : 0u;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(v, off);
            uint  oi = simd_shuffle_xor(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) { out_id[0] = i; out_val[0] = v; }
    }
}

kernel void dense_lm_head_b1(
    device const uchar*  lm_p         [[buffer(0)]],
    device const float*  final_scaled [[buffer(1)]],
    device const float*  final_gsum   [[buffer(2)]],
    device float*        logits       [[buffer(3)]],
    constant DenseLmArgs& args        [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    // 128 threads = 4 SGs, each SG computes 4 vocab rows (16 rows/TG)
    const uint base_row = tgid * 16u + sg * 4u;
    const ulong row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
    const ulong sb_bytes = (ulong)DENSE_H_GROUPS * 4ul;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
        device const float4* xp = (device const float4*)(final_scaled + g * 64u);
#if DENSE_QUANT_BITS != 8
        float4 x0 = xp[0],  x1 = xp[1],  x2 = xp[2],  x3 = xp[3];
        float4 x4 = xp[4],  x5 = xp[5],  x6 = xp[6],  x7 = xp[7];
        float4 x8 = xp[8],  x9 = xp[9],  x10 = xp[10], x11 = xp[11];
        float4 x12 = xp[12], x13 = xp[13], x14 = xp[14], x15 = xp[15];
#endif
        float gx = final_gsum[g];

        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            uint row = base_row + r;
            if (row >= args.vocab_size) continue;
            device const uchar* rp = lm_p + (ulong)row * row_bytes;
            SB2_TYPE sb = ((device const SB2_TYPE*)rp)[g];
            device const uchar* wp = rp + sb_bytes + g * DENSE_W_STRIDE;
#if DENSE_QUANT_BITS == 8
            float d = dense_dot_f4_dev(wp, xp);
#else
            uint4 wa = *(device const uint4*)wp;
            uint4 wb = *(device const uint4*)(wp + 16u);
            float d = acc_4words_f4(wa, x0, x1, x2, x3, x4, x5, x6, x7)
                    + acc_4words_f4(wb, x8, x9, x10, x11, x12, x13, x14, x15);
#endif
            float v = fma(float(sb.x), d, float(sb.y) * gx);
            if (r == 0u) acc0 += v;
            else if (r == 1u) acc1 += v;
            else if (r == 2u) acc2 += v;
            else acc3 += v;
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    if (lane == 0u) {
        if (base_row + 0u < args.vocab_size) logits[base_row + 0u] = apply_final_softcap(s0);
        if (base_row + 1u < args.vocab_size) logits[base_row + 1u] = apply_final_softcap(s1);
        if (base_row + 2u < args.vocab_size) logits[base_row + 2u] = apply_final_softcap(s2);
        if (base_row + 3u < args.vocab_size) logits[base_row + 3u] = apply_final_softcap(s3);
    }
}

kernel void dense_lm_head_batch(
    device const uchar*   lm_p         [[buffer(0)]],
    device const float*   final_scaled [[buffer(1)]],
    device const float*   final_gsum   [[buffer(2)]],
    device float*         logits       [[buffer(3)]],
    constant DenseLmArgs& args         [[buffer(4)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    // 256 threads = 8 SGs, 1 row/SG, reads each vocab weight ONCE across B <= 16 tokens!
    const uint row = tgid * 8u + sg;
    if (row >= args.vocab_size) return;
    const uint B = args.b;
    const ulong row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
    const ulong sb_bytes = (ulong)DENSE_H_GROUPS * 4ul;
    device const uchar* rp = lm_p + (ulong)row * row_bytes;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)rp;
    device const uchar* wp = rp + sb_bytes;

    float acc[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
        device const uchar* gwp = wp + g * DENSE_W_STRIDE;
        SB2_TYPE sb = sbp[g];
        float sc_w = float(sb.x);
        float bi_w = float(sb.y);
        for (uint b = 0; b < B; ++b) {
            device const float4* xp = (device const float4*)(final_scaled + (ulong)b * DENSE_H + g * 64u);
            float d = dense_dot_f4_dev(gwp, xp);
            acc[b] += fma(sc_w, d, bi_w * final_gsum[b * DENSE_H_GROUPS + g]);
        }
    }
    for (uint b = 0; b < B; ++b) {
        float v = simd_sum(acc[b]);
        if (lane == 0u) logits[(ulong)b * args.vocab_size + row] = apply_final_softcap(v);
    }
}

kernel void dense_argmax_part_b(
    device const float*   logits   [[buffer(0)]],
    device float*         part_val [[buffer(1)]],
    device uint*          part_idx [[buffer(2)]],
    constant DenseLmArgs& args     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    const uint b = tgid.y;
    const uint V = args.vocab_size;
    device const float* row = logits + (ulong)b * V;

    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tgid.x * 256u + tid; i < V; i += 64u * 256u) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        uint  i = (lane < 8u) ? si[lane] : 0u;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(v, off);
            uint  oi = simd_shuffle_xor(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) {
            part_val[b * 1024u + tgid.x] = v;
            part_idx[b * 1024u + tgid.x] = i;
        }
    }
}

kernel void dense_argmax_final_b(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device uint*        out_id   [[buffer(2)]],
    device float*       out_val  [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[2];
    threadgroup uint  si[2];
    const uint b = tgid.y;
    float v = part_val[b * 1024u + tid];
    uint  i = part_idx[b * 1024u + tid];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(v, off);
        uint  oi = simd_shuffle_xor(i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    if (lane == 0u) { sv[sg] = v; si[sg] = i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        out_id[b]  = pick1 ? si[1] : si[0];
        out_val[b] = pick1 ? sv[1] : sv[0];
    }
}

// ============================================================================
// 3. BATCHED PREFILL & SPECULATIVE VERIFY KERNELS (B = 1..64)
// ============================================================================
struct DenseBatchArgs {
    uint  b;
    uint  start_pos;
    uint  max_seq;
    uint  m;
    uint  k;
    uint  add_residual;
    uint  has_bias;
    float eps;
    uint  layer_flags;    // bit 0 = USE_ROPE
    uint  sliding_window; // 0 = full causal, >0 = sliding window tokens
};

kernel void dense_embed_batch(
    device const uchar*     embed_p   [[buffer(0)]],
    device const uint*      token_ids [[buffer(1)]],
    device float*           hidden    [[buffer(2)]],
    constant DenseBatchArgs& args     [[buffer(3)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= args.b) return;
    const uint tok = token_ids[b];
    const ulong row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
    device const uchar* row_p = embed_p + (ulong)tok * row_bytes;
    device const SB2_TYPE* sb_p = (device const SB2_TYPE*)row_p;
    device const uchar* w_bytes = row_p + (ulong)DENSE_H_GROUPS * 4ul;
    device float* dst = hidden + (ulong)b * DENSE_H;

    for (uint wi = tid; wi < (DENSE_H >> 3); wi += 256u) {
        uint g = wi >> 3;
        SB2_TYPE sb = sb_p[g];
        float scale = float(sb.x);
        float bias = float(sb.y);
        uint base = wi * 8u;
#if DENSE_QUANT_BITS == 8
        device const uchar* qp = w_bytes + base;
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {
            dst[base + n] = fma(float(qp[n]), scale, bias);
        }
#else
        uint word = ((device const uint*)w_bytes)[wi];
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {
            dst[base + n] = fma(float((word >> (n * 4u)) & 0xFu), scale, bias);
        }
#endif
    }
#if DENSE_HAS_EMBED_NORM
    threadgroup float s_aux[8];
    threadgroup float s_scalar;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float sq = 0.0f;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        float v = dst[i];
        sq = fma(v, v, sq);
    }
    float ssq = simd_sum(sq);
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = s_scalar;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        dst[i] *= inv;
    }
#endif
}

kernel void dense_scatter_vis_batch(
    device const float* vis_embeds [[buffer(0)]],
    device const uint*  vis_pos    [[buffer(1)]],
    device float*       hidden     [[buffer(2)]],
    constant uint&      n_vis      [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (tgid >= n_vis) return;
    const uint pos = vis_pos[tgid];
    device const float* src = vis_embeds + (ulong)tgid * (ulong)DENSE_H;
    device float*       dst = hidden + (ulong)pos * (ulong)DENSE_H;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        dst[i] = src[i];
    }
}

kernel void dense_rmsnorm_batch(
    device const float*     hidden   [[buffer(0)]],
    device const SB_TYPE*   norm_w   [[buffer(1)]],
    device float*           x_scaled [[buffer(2)]],
    device float*           x_gsum   [[buffer(3)]],
    constant DenseBatchArgs& args    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float s_aux[8];
    threadgroup float s_scalar;
    const uint b = tgid;
    if (b >= args.b) return;
    device const float* src = hidden + (ulong)b * DENSE_H;
    device float* dst_s = x_scaled + (ulong)b * DENSE_H;
    device float* dst_g = x_gsum + (ulong)b * DENSE_H_GROUPS;

    float sq = 0.0f;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        float v = src[i];
        sq = fma(v, v, sq);
    }
    float ssq = simd_sum(sq);
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_scalar;

    const bool raw_mode = (args.add_residual != 0u);
    const bool is_final = (args.has_bias != 0u);
    for (uint g = sg; g < DENSE_H_GROUPS; g += 8u) {
        uint idx0 = g * 64u + lane * 2u;
        float w0 = is_final ? final_norm_w_f(norm_w[idx0])      : norm_w_f(norm_w[idx0]);
        float w1 = is_final ? final_norm_w_f(norm_w[idx0 + 1u]) : norm_w_f(norm_w[idx0 + 1u]);
        float v0 = src[idx0]      * inv_rms * w0;
        float v1 = src[idx0 + 1u] * inv_rms * w1;
        if (raw_mode) {
            dst_s[idx0]      = v0;
            dst_s[idx0 + 1u] = v1;
        } else {
            float gsum = simd_sum(v0 + v1);
#if DENSE_QUANT_BITS == 8
            float p0 = 1.0f;
            float p1 = 1.0f;
#else
            float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
            float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
            dst_s[idx0]      = v0 * p0;
            dst_s[idx0 + 1u] = v1 * p1;
            if (lane == 0u) dst_g[g] = gsum;
        }
    }
}

kernel void dense_post_norm_res_batch(
    device float*            hidden      [[buffer(0)]],
    device const float*      residual_in [[buffer(1)]],
    device const SB_TYPE*    norm_w      [[buffer(2)]],
    constant DenseBatchArgs& args        [[buffer(3)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float s_aux[8];
    threadgroup float s_scalar;
    const uint b = tgid;
    if (b >= args.b) return;
    device const float* src = residual_in + (ulong)b * DENSE_H;
    device float*       dst = hidden      + (ulong)b * DENSE_H;

    float sq = 0.0f;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        float v = src[i];
        sq = fma(v, v, sq);
    }
    float ssq = simd_sum(sq);
    if (lane == 0u) s_aux[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
        if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_scalar;
    for (uint i = tid; i < DENSE_H; i += 256u) {
        dst[i] += src[i] * inv_rms * norm_w_f(norm_w[i]);
    }
}

inline void dense_unpack_q4_u32_to_half(uint word, float sc, float bi, threadgroup half* dst) {
    dst[0] = half(fma(float( word        & 0xFu), sc, bi));
    dst[1] = half(fma(float((word >>  4) & 0xFu), sc, bi));
    dst[2] = half(fma(float((word >>  8) & 0xFu), sc, bi));
    dst[3] = half(fma(float((word >> 12) & 0xFu), sc, bi));
    dst[4] = half(fma(float((word >> 16) & 0xFu), sc, bi));
    dst[5] = half(fma(float((word >> 20) & 0xFu), sc, bi));
    dst[6] = half(fma(float((word >> 24) & 0xFu), sc, bi));
    dst[7] = half(fma(float((word >> 28) & 0xFu), sc, bi));
}

inline void dense_unpack_w8_to_half(device const uchar* gp, uint sub_idx, float sc, float bi, threadgroup half* dst) {
#if DENSE_QUANT_BITS == 8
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
    dense_unpack_q4_u32_to_half(word, sc, bi, dst);
#endif
}

// Hardware-MMA tiled Q4/Q8 GEMM for dense prefill (BM=64 rows x BN=64 tokens x BK=32)
// Stride=40 avoids TG SRAM bank conflicts; 12 KB TG SRAM; 8 MMAs per 6 loads!
// Grid: (ceil(M / 64), ceil(B / 64), 1), TG: (256, 1, 1) -> 8 SGs (4 along M x 2 along N)!
kernel void dense_q4_gemm_mma(
    device const uchar*     w_p      [[buffer(0)]],
    device const float*     x        [[buffer(1)]], // [B, K] raw float32
    device const SB_TYPE*   bias_p   [[buffer(2)]],
    device float*           out      [[buffer(3)]], // [B, M] float32
    constant DenseBatchArgs& args    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint ST = 40u; // 32 + 8 padding for bank-free simdgroup_load
    threadgroup half  s_w[64 * ST];  // 5 KB
    threadgroup half  s_x[64 * ST];  // 5 KB
    threadgroup float s_out[8 * 64]; // 2 KB

    const uint row_base = tgid.x * 64u;
    const uint tok_base = tgid.y * 64u;
    if (row_base >= args.m || tok_base >= args.b) return;

    const uint num_groups = args.k >> 6;
    const ulong sb_bytes  = (ulong)num_groups * 4ul;
    const ulong row_bytes = (ulong)num_groups * DENSE_GROUP_BYTES;

    const uint r_loc = tid >> 2; // 0..63
    const uint k_qtr = tid & 3u; // 0..3 -> 8 elems (1 u32 word / 2 float4)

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

    const uint sg_m = sg >> 1; // 0..3 -> 16 rows/SG
    const uint sg_n = sg & 1u; // 0..1 -> 32 cols/SG
    const uint m_off = sg_m * 16u;
    const uint n_sg_off = sg_n * 32u;

    for (uint g = 0; g < num_groups; ++g) {
        const SB2_TYPE sb = r_valid ? ((device const SB2_TYPE*)r_ptr)[g] : SB2_TYPE(0);
        const float sc = float(sb.x);
        const float bi = float(sb.y);
        device const uchar* gp = r_ptr + sb_bytes + (ulong)g * DENSE_W_STRIDE;

        #pragma unroll
        for (uint hg = 0; hg < 2u; ++hg) {
            threadgroup half* wd = s_w + r_loc * ST + k_qtr * 8u;
            if (r_valid) {
                dense_unpack_w8_to_half(gp, hg * 4u + k_qtr, sc, bi, wd);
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
                xd[0] = half4(0);
                xd[1] = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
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
    for (uint sub_m = 0; sub_m < 2u; ++sub_m) {
        const uint rm = m_off + sub_m * 8u;
        for (uint c = 0; c < 4u; ++c) {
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
            for (uint p = 0; p < 2u; ++p) {
                const uint idx = lane + p * 32u;
                const uint i = idx >> 3;
                const uint j = idx & 7u;
                const uint rr = row_base + rm + i;
                const uint tt = tok_base + n_off + j;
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

// Hardware-MMA fused interleaved Gate+Up+SwiGLU for dense prefill (BM=32 x BN=64 x BK=32)
// Loads Gate & Up simultaneously in parallel across the 256 threads (only 1 barrier/half-group, 12 KB SRAM!).
// Grid: (ceil(DENSE_INTER / 32), ceil(B / 64), 1), TG: (256, 1, 1) -> 8 SGs (4x2)!
kernel void dense_gate_up_mma(
    device const uchar*     gu_p     [[buffer(0)]],
    device const float*     x        [[buffer(1)]], // [B, DENSE_H] raw float32
    device float*           inter    [[buffer(2)]], // [B, DENSE_INTER] float32
    constant DenseBatchArgs& args    [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint ST = 40u;
    threadgroup half  s_wg[32 * ST];   // 2.5 KB
    threadgroup half  s_wu[32 * ST];   // 2.5 KB
    threadgroup half  s_x[64 * ST];    // 5.0 KB
    threadgroup float s_out[8 * 64];   // 2.0 KB (reused across gate/up store via 2-step)
    threadgroup float s_out_u[8 * 64]; // 2.0 KB -> 14 KB total

    const uint row_base = tgid.x * 32u;
    const uint tok_base = tgid.y * 64u;
    if (row_base >= DENSE_INTER || tok_base >= args.b) return;

    const ulong sb_bytes  = (ulong)DENSE_H_GROUPS * 4ul;
    const ulong row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;

    // Split 256 threads: tid 0..127 load Gate (32 rows x 4 words), tid 128..255 load Up (32 rows x 4 words)!
    const bool is_up_loader = (tid >= 128u);
    const uint w_tid = tid & 127u;
    const uint w_r   = w_tid >> 2; // 0..31
    const uint w_col = w_tid & 3u; // 0..3
    const uint x_t   = tid >> 2;   // 0..63
    const uint x_col = tid & 3u;   // 0..3

    simdgroup_float8x8 gacc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 gacc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 gacc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 gacc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_float8x8 uacc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uacc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uacc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uacc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint global_r = row_base + w_r;
    const uint global_t = tok_base + x_t;
    const bool r_valid = (global_r < DENSE_INTER);
    const bool t_valid = (global_t < args.b);
    device const uchar* my_p = r_valid
        ? (gu_p + (ulong)global_r * (row_bytes * 2ul) + (is_up_loader ? row_bytes : 0ul))
        : gu_p;
    threadgroup half* my_w_dst = (is_up_loader ? s_wu : s_wg) + w_r * ST + w_col * 8u;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const uint m_off = sg_m * 8u;
    const uint n_sg_off = sg_n * 32u;

    for (uint g = 0; g < DENSE_H_GROUPS; ++g) {
        const SB2_TYPE sb = r_valid ? ((device const SB2_TYPE*)my_p)[g] : SB2_TYPE(0);
        const float sc = float(sb.x);
        const float bi = float(sb.y);
        device const uchar* gp = my_p + sb_bytes + (ulong)g * DENSE_W_STRIDE;

        #pragma unroll
        for (uint hg = 0; hg < 2u; ++hg) {
            if (r_valid) {
                dense_unpack_w8_to_half(gp, hg * 4u + w_col, sc, bi, my_w_dst);
            } else {
                ((threadgroup half4*)my_w_dst)[0] = half4(0);
                ((threadgroup half4*)my_w_dst)[1] = half4(0);
            }

            threadgroup half4* xd = (threadgroup half4*)(s_x + x_t * ST + x_col * 8u);
            if (t_valid) {
                device const float4* xs = (device const float4*)(x + (ulong)global_t * DENSE_H + (ulong)g * 64ul + (ulong)(hg * 32u + x_col * 8u));
                xd[0] = half4(xs[0]);
                xd[1] = half4(xs[1]);
            } else {
                xd[0] = half4(0);
                xd[1] = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 mwg, mwu;
                simdgroup_load(mwg, s_wg + m_off * ST + kk, ST);
                simdgroup_load(mwu, s_wu + m_off * ST + kk, ST);

                simdgroup_half8x8 mx0, mx1, mx2, mx3;
                simdgroup_load(mx0, s_x + (n_sg_off +  0u) * ST + kk, ST, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x + (n_sg_off +  8u) * ST + kk, ST, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + (n_sg_off + 16u) * ST + kk, ST, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + (n_sg_off + 24u) * ST + kk, ST, ulong2(0, 0), true);

                simdgroup_multiply_accumulate(gacc0, mwg, mx0, gacc0);
                simdgroup_multiply_accumulate(gacc1, mwg, mx1, gacc1);
                simdgroup_multiply_accumulate(gacc2, mwg, mx2, gacc2);
                simdgroup_multiply_accumulate(gacc3, mwg, mx3, gacc3);
                simdgroup_multiply_accumulate(uacc0, mwu, mx0, uacc0);
                simdgroup_multiply_accumulate(uacc1, mwu, mx1, uacc1);
                simdgroup_multiply_accumulate(uacc2, mwu, mx2, uacc2);
                simdgroup_multiply_accumulate(uacc3, mwu, mx3, uacc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sog = s_out + sg * 64u;
    threadgroup float* sou = s_out_u + sg * 64u;
    const uint lane = tid & 31u;
    for (uint c = 0; c < 4u; ++c) {
        if (c == 0u)      { simdgroup_store(gacc0, sog, 8); simdgroup_store(uacc0, sou, 8); }
        else if (c == 1u) { simdgroup_store(gacc1, sog, 8); simdgroup_store(uacc1, sou, 8); }
        else if (c == 2u) { simdgroup_store(gacc2, sog, 8); simdgroup_store(uacc2, sou, 8); }
        else              { simdgroup_store(gacc3, sog, 8); simdgroup_store(uacc3, sou, 8); }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_off = n_sg_off + c * 8u;
        #pragma unroll
        for (uint p = 0; p < 2u; ++p) {
            const uint idx = lane + p * 32u;
            const uint i = idx >> 3;
            const uint j = idx & 7u;
            const uint rr = row_base + m_off + i;
            const uint tt = tok_base + n_off + j;
            if (rr < DENSE_INTER && tt < args.b) {
                inter[(ulong)tt * DENSE_INTER + rr] = silu_f(sog[idx]) * sou[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// High-Occupancy BM=32 x BN=16 x BK=128 (GEMM) & BM=16 x BN=16 x BK=128 (Gate+Up)
// Coalesced Hardware MMA Kernels!
//   - GEMM: 8 SGs = 4 along M (32 rows) x 2 along K (128 elems) -> 2x less x reads,
//     13.0 KB TG SRAM (2 TGs/core), only 1-2 MMA accs/SG, 1-add K reduction!
//   - Gate+Up: 8 SGs = 2 along M (16 rows) x 4 along K (128 elems) -> 13.0 KB TG SRAM
//     (2 TGs/core), 4x x reuse, 2-4 MMA accs/SG!
//   - Dedicated B <= 8 fast-path specialization (zero has_t1 branches, 10.9 KB -> 3 TGs/core!)
// ============================================================================
inline void dense_dequant_row_k128_halfsg(
    device const uchar* p,
    ulong sb_bytes,
    uint k0,
    uint K,
    uint sub_lane, // 0..15 -> 8 elems each = 128 elems
    threadgroup half* dst_row
) {
    const uint elem = k0 + sub_lane * 8u;
    threadgroup half4* dst4 = (threadgroup half4*)(dst_row + sub_lane * 8u);
    if (elem >= K) {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
        return;
    }
    const uint g = (k0 >> 6) + (sub_lane >> 3);
    const SB2_TYPE sb = ((device const SB2_TYPE*)p)[g];
    const float sc = float(sb.x);
    const float bi = float(sb.y);
#if DENSE_QUANT_BITS == 8
    device const uchar4* qp = (device const uchar4*)(p + sb_bytes + (ulong)elem);
    dst4[0] = half4(fma(float4(qp[0]), sc, bi));
    dst4[1] = half4(fma(float4(qp[1]), sc, bi));
#else
    const uint word = ((device const uint*)(p + sb_bytes))[(k0 >> 3) + sub_lane];
    dst4[0] = half4(fma(float4(float(word & 0xFu), float((word >> 4) & 0xFu), float((word >> 8) & 0xFu), float((word >> 12) & 0xFu)), sc, bi));
    const uint wh = word >> 16;
    dst4[1] = half4(fma(float4(float(wh & 0xFu), float((wh >> 4) & 0xFu), float((wh >> 8) & 0xFu), float((wh >> 12) & 0xFu)), sc, bi));
#endif
}

// Grid: ((M + 31) / 32, 1, 1), TG: (256, 1, 1) -> 13.0 KB TG SRAM (2 TGs/core!)
kernel void dense_q4_gemm_b16_mma(
    device const uchar*     w_p    [[buffer(0)]],
    device const float*     x      [[buffer(1)]], // [B, K] raw float32
    device const SB_TYPE*   bias_p [[buffer(2)]],
    device float*           out    [[buffer(3)]], // [B, M] float32
    constant DenseBatchArgs& args  [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    (void)lane;
    const uint n_base = tgid * 32u;
    const uint B = args.b;
    if (n_base >= args.m || B == 0u) return;

    const uint K = args.k;
    const uint n_groups = K >> 6;
    const ulong sb_bytes = (ulong)n_groups * 4ul;
    const ulong row_bytes = (ulong)n_groups * DENSE_GROUP_BYTES;
    const bool has_t1 = (B > 8u);

    constexpr uint ST = 136u;
    threadgroup half As[16 * ST]; // 4.35 KB
    threadgroup half Bs[32 * ST]; // 8.70 KB -> 13.05 KB total (2 TGs/core!)

    const uint half_row = tid >> 4;   // 0..15
    const uint sub_lane = tid & 15u;  // 0..15 (8 elems each = 128 elems)
    const uint gr0 = n_base + half_row;
    const uint gr1 = n_base + 16u + half_row;
    const bool r0_valid = (gr0 < args.m);
    const bool r1_valid = (gr1 < args.m);
    const bool t_valid = (half_row < B);
    device const uchar* rp0 = r0_valid ? (w_p + (ulong)gr0 * row_bytes) : w_p;
    device const uchar* rp1 = r1_valid ? (w_p + (ulong)gr1 * row_bytes) : w_p;

    const uint sg_m = sg >> 1;  // 0..3 (rows 0..7, 8..15, 16..23, 24..31)
    const uint sg_k = sg & 1u;  // 0..1 (k slice 0..63 vs 64..127)
    const uint m_off = sg_m * 8u;
    const uint k_off = sg_k * 64u;

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 128u) {
        const uint elem = k0 + sub_lane * 8u;
        const bool k_ok = (elem < K);
        threadgroup half4* xd = (threadgroup half4*)(As + half_row * ST + sub_lane * 8u);
        if (t_valid && k_ok) {
            device const float4* xp = (device const float4*)(x + (ulong)half_row * (ulong)K + (ulong)elem);
            xd[0] = half4(xp[0]);
            xd[1] = half4(xp[1]);
        } else {
            xd[0] = half4(0.0h);
            xd[1] = half4(0.0h);
        }
        if (r0_valid) {
            dense_dequant_row_k128_halfsg(rp0, sb_bytes, k0, K, sub_lane, Bs + half_row * ST);
        } else {
            threadgroup half4* wd = (threadgroup half4*)(Bs + half_row * ST + sub_lane * 8u);
            wd[0] = half4(0.0h); wd[1] = half4(0.0h);
        }
        if (r1_valid) {
            dense_dequant_row_k128_halfsg(rp1, sb_bytes, k0, K, sub_lane, Bs + (16u + half_row) * ST);
        } else {
            threadgroup half4* wd = (threadgroup half4*)(Bs + (16u + half_row) * ST + sub_lane * 8u);
            wd[0] = half4(0.0h); wd[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma0, mb;
            simdgroup_load(ma0, As + 0u * ST + k_off + kk, ST);
            simdgroup_load(mb,  Bs + m_off * ST + k_off + kk, ST, 0, true);
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            if (has_t1) {
                simdgroup_matrix<half, 8, 8> ma1;
                simdgroup_load(ma1, As + 8u * ST + k_off + kk, ST);
                simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce 2 K-slices per M-quarter inside Bs (512 floats = 2 KB <= 8.7 KB)
    threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
    simdgroup_store(acc0, sg_out, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint mq = tid >> 6;   // 0..3 (4 row-quarters = 32 rows)
        const uint idx = tid & 63u;
        const uint r = idx >> 3;    // 0..7 (token)
        const uint lc = idx & 7u;   // 0..7 (row in quarter)
        const uint rr = n_base + mq * 8u + lc;
        if (r < B && rr < args.m) {
            threadgroup const float* bp = (threadgroup const float*)Bs + mq * 128u + idx;
            float val = bp[0] + bp[64];
            if (args.has_bias == 1u)      val += float(bias_p[rr]);
            else if (args.has_bias == 2u) val = apply_final_softcap(val);
            const ulong ob = (ulong)r * (ulong)args.m + rr;
            if (args.add_residual != 0u) out[ob] += val; else out[ob] = val;
        }
    }
    if (has_t1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc1, sg_out, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint mq = tid >> 6;
            const uint idx = tid & 63u;
            const uint r = 8u + (idx >> 3);
            const uint lc = idx & 7u;
            const uint rr = n_base + mq * 8u + lc;
            if (r < B && rr < args.m) {
                threadgroup const float* bp = (threadgroup const float*)Bs + mq * 128u + idx;
                float val = bp[0] + bp[64];
                if (args.has_bias == 1u)      val += float(bias_p[rr]);
                else if (args.has_bias == 2u) val = apply_final_softcap(val);
                const ulong ob = (ulong)r * (ulong)args.m + rr;
                if (args.add_residual != 0u) out[ob] += val; else out[ob] = val;
            }
        }
    }
}

// High-Occupancy BM=16 x BN=16 x BK=128 Fused Gate+Up+SwiGLU MMA!
// TG SRAM: 13.0 KB -> 2 TGs/core (16 SGs/core), 4 MMA accumulators -> ZERO spills!
// Grid: ((DENSE_INTER + 15) / 16, 1, 1), TG: (256, 1, 1)
kernel void dense_gate_up_b16_mma(
    device const uchar*     gu_p  [[buffer(0)]],
    device const float*     x     [[buffer(1)]], // [B, DENSE_H] raw float32
    device float*           inter [[buffer(2)]], // [B, DENSE_INTER] float32
    constant DenseBatchArgs& args [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    (void)lane;
    const uint n_base = tgid * 16u;
    const uint B = args.b;
    if (n_base >= DENSE_INTER || B == 0u) return;

    const uint K = DENSE_H;
    const uint n_groups = DENSE_H_GROUPS;
    const ulong sb_bytes = (ulong)n_groups * 4ul;
    const ulong row_bytes = (ulong)n_groups * DENSE_GROUP_BYTES;
    const bool has_t1 = (B > 8u);

    constexpr uint ST = 136u;
    threadgroup half As[16 * ST]; // 4.35 KB
    threadgroup half Bg[16 * ST]; // 4.35 KB
    threadgroup half Bu[16 * ST]; // 4.35 KB -> 13.05 KB total (2 TGs/core!)

    const uint half_row = tid >> 4;
    const uint sub_lane = tid & 15u;
    const uint gr = n_base + half_row;
    const bool r_valid = (gr < DENSE_INTER);
    const bool t_valid = (half_row < B);
    device const uchar* pg_row = r_valid ? (gu_p + (ulong)(gr * 2u) * row_bytes) : gu_p;
    device const uchar* pu_row = pg_row + row_bytes;

    const uint sg_m = sg >> 2;
    const uint sg_k = sg & 3u;
    const uint m_off = sg_m * 8u;
    const uint k_off = sg_k * 32u;

    simdgroup_matrix<float, 8, 8> gacc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gacc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 128u) {
        const uint elem = k0 + sub_lane * 8u;
        const bool k_ok = (elem < K);
        threadgroup half4* xd = (threadgroup half4*)(As + half_row * ST + sub_lane * 8u);
        if (t_valid && k_ok) {
            device const float4* xp = (device const float4*)(x + (ulong)half_row * (ulong)K + (ulong)elem);
            xd[0] = half4(xp[0]);
            xd[1] = half4(xp[1]);
        } else {
            xd[0] = half4(0.0h);
            xd[1] = half4(0.0h);
        }
        if (r_valid) {
            dense_dequant_row_k128_halfsg(pg_row, sb_bytes, k0, K, sub_lane, Bg + half_row * ST);
            dense_dequant_row_k128_halfsg(pu_row, sb_bytes, k0, K, sub_lane, Bu + half_row * ST);
        } else {
            threadgroup half4* dg = (threadgroup half4*)(Bg + half_row * ST + sub_lane * 8u);
            threadgroup half4* du = (threadgroup half4*)(Bu + half_row * ST + sub_lane * 8u);
            dg[0] = half4(0.0h); dg[1] = half4(0.0h);
            du[0] = half4(0.0h); du[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma0, mg, mu;
            simdgroup_load(ma0, As + 0u * ST + k_off + kk, ST);
            simdgroup_load(mg,  Bg + m_off * ST + k_off + kk, ST, 0, true);
            simdgroup_load(mu,  Bu + m_off * ST + k_off + kk, ST, 0, true);
            simdgroup_multiply_accumulate(gacc0, ma0, mg, gacc0);
            simdgroup_multiply_accumulate(uacc0, ma0, mu, uacc0);
            if (has_t1) {
                simdgroup_matrix<half, 8, 8> ma1;
                simdgroup_load(ma1, As + 8u * ST + k_off + kk, ST);
                simdgroup_multiply_accumulate(gacc1, ma1, mg, gacc1);
                simdgroup_multiply_accumulate(uacc1, ma1, mu, uacc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_g = ((threadgroup float*)Bg) + sg * 64u;
    threadgroup float* sg_u = ((threadgroup float*)Bu) + sg * 64u;
    simdgroup_store(gacc0, sg_g, 8u);
    simdgroup_store(uacc0, sg_u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const uint mh = tid >> 6;
        const uint idx = tid & 63u;
        const uint r = idx >> 3;
        const uint lc = idx & 7u;
        const uint rr = n_base + mh * 8u + lc;
        if (r < B && rr < DENSE_INTER) {
            threadgroup const float* bg = (threadgroup const float*)Bg + mh * 256u + idx;
            threadgroup const float* bu = (threadgroup const float*)Bu + mh * 256u + idx;
            float gv = (bg[0] + bg[64]) + (bg[128] + bg[192]);
            float uv = (bu[0] + bu[64]) + (bu[128] + bu[192]);
            inter[(ulong)r * DENSE_INTER + rr] = silu_f(gv) * uv;
        }
    }
    if (has_t1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(gacc1, sg_g, 8u);
        simdgroup_store(uacc1, sg_u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            const uint mh = tid >> 6;
            const uint idx = tid & 63u;
            const uint r = 8u + (idx >> 3);
            const uint lc = idx & 7u;
            const uint rr = n_base + mh * 8u + lc;
            if (r < B && rr < DENSE_INTER) {
                threadgroup const float* bg = (threadgroup const float*)Bg + mh * 256u + idx;
                threadgroup const float* bu = (threadgroup const float*)Bu + mh * 256u + idx;
                float gv = (bg[0] + bg[64]) + (bg[128] + bg[192]);
                float uv = (bu[0] + bu[64]) + (bu[128] + bu[192]);
                inter[(ulong)r * DENSE_INTER + rr] = silu_f(gv) * uv;
            }
        }
    }
}

// Weight-stationary tiled Q4 matmul for ANY (M, K%64==0, B):
// Grid: (ceil(M/8), ceil(B/8), 1), 256 threads (8 SGs), 1 row/SG across up to 8 tokens!
kernel void dense_q4_matmul_batch(
    device const uchar*     w_p      [[buffer(0)]],
    device const float*     x_scaled [[buffer(1)]],
    device const float*     x_gsum   [[buffer(2)]],
    device const SB_TYPE*   bias_p   [[buffer(3)]],
    device float*           out      [[buffer(4)]],
    constant DenseBatchArgs& args    [[buffer(5)]],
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
    const ulong row_bytes = (ulong)G * DENSE_GROUP_BYTES;
    const ulong sb_bytes = (ulong)G * 4ul;
    device const uchar* rp = w_p + (ulong)row * row_bytes;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)rp;
    device const uchar* wp = rp + sb_bytes;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint g = lane; g < G; g += 32u) {
        device const uchar* gwp = wp + g * DENSE_W_STRIDE;
        SB2_TYPE sb = sbp[g];
        float sc_w = float(sb.x);
        float bi_w = float(sb.y);
        for (uint j = 0; j < bn; ++j) {
            uint b = b0 + j;
            device const float4* xp = (device const float4*)(x_scaled + (ulong)b * args.k + g * 64u);
            float d = dense_dot_f4_dev(gwp, xp);
            acc[j] += fma(sc_w, d, bi_w * x_gsum[(ulong)b * G + g]);
        }
    }

    float bv = (args.has_bias != 0u) ? float(bias_p[row]) : 0.0f;
    for (uint j = 0; j < bn; ++j) {
        float v = simd_sum(acc[j]) + bv;
        if (lane == 0u) {
            ulong idx = (ulong)(b0 + j) * args.m + row;
            if (args.add_residual != 0u) out[idx] += v;
            else                         out[idx] = v;
        }
    }
}

// Fused interleaved Gate+Up+SwiGLU batch -> outputs pre-scaled inter_scaled & inter_gsum?
// Outputs raw inter[B, I] (then down_proj uses raw_group helper or prescale)
kernel void dense_gate_up_batch(
    device const uchar*     gu_p     [[buffer(0)]],
    device const float*     x_scaled [[buffer(1)]],
    device const float*     x_gsum   [[buffer(2)]],
    device float*           inter    [[buffer(3)]],
    constant DenseBatchArgs& args    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 8u + sg;
    if (row >= DENSE_INTER) return;
    const uint b0 = tgid.y * 8u;
    if (b0 >= args.b) return;
    const uint bn = min(8u, args.b - b0);

    const ulong row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
    const ulong sb_bytes  = (ulong)DENSE_H_GROUPS * 4ul;
    device const uchar* pg = gu_p + (ulong)row * (row_bytes * 2ul);
    device const uchar* pu = pg + row_bytes;
    device const SB2_TYPE* gsbp = (device const SB2_TYPE*)pg;
    device const SB2_TYPE* usbp = (device const SB2_TYPE*)pu;
    device const uchar* gwp = pg + sb_bytes;
    device const uchar* uwp = pu + sb_bytes;

    float gacc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float uacc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
        device const uchar* gw = gwp + g * DENSE_W_STRIDE;
        SB2_TYPE gsb = gsbp[g];
        float gsc = float(gsb.x), gbi = float(gsb.y);
        device const uchar* uw = uwp + g * DENSE_W_STRIDE;
        SB2_TYPE usb = usbp[g];
        float usc = float(usb.x), ubi = float(usb.y);
        for (uint j = 0; j < bn; ++j) {
            uint b = b0 + j;
            device const float4* xp = (device const float4*)(x_scaled + (ulong)b * DENSE_H + g * 64u);
            float gx = x_gsum[(ulong)b * DENSE_H_GROUPS + g];
            gacc[j] += fma(gsc, dense_dot_f4_dev(gw, xp), gbi * gx);
            uacc[j] += fma(usc, dense_dot_f4_dev(uw, xp), ubi * gx);
        }
    }
    for (uint j = 0; j < bn; ++j) {
        float gv = simd_sum(gacc[j]);
        float uv = simd_sum(uacc[j]);
        if (lane == 0u) {
            inter[(ulong)(b0 + j) * DENSE_INTER + row] = silu_f(gv) * uv;
        }
    }
}

kernel void dense_prescale_inter_batch(
    device const float*     inter        [[buffer(0)]],
    device float*           inter_scaled [[buffer(1)]],
    device float*           inter_gsum   [[buffer(2)]],
    constant DenseBatchArgs& args        [[buffer(3)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= args.b) return;
    device const float* src = inter + (ulong)b * DENSE_INTER;
    device float* dst_s = inter_scaled + (ulong)b * DENSE_INTER;
    device float* dst_g = inter_gsum + (ulong)b * DENSE_I_GROUPS;
    for (uint g = sg; g < DENSE_I_GROUPS; g += 8u) {
        uint idx0 = g * 64u + lane * 2u;
        float v0 = src[idx0];
        float v1 = src[idx0 + 1u];
        float gsum = simd_sum(v0 + v1);
#if DENSE_QUANT_BITS == 8
        float p0 = 1.0f;
        float p1 = 1.0f;
#else
        float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
        float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
        dst_s[idx0]      = v0 * p0;
        dst_s[idx0 + 1u] = v1 * p1;
        if (lane == 0u) dst_g[g] = gsum;
    }
}

kernel void dense_attn_prep_batch(
    device const float*     q_tmp   [[buffer(0)]],
    device const float*     k_tmp   [[buffer(1)]],
    device const float*     v_tmp   [[buffer(2)]],
    device const SB_TYPE*   q_norm  [[buffer(3)]],
    device const SB_TYPE*   k_norm  [[buffer(4)]],
    device float*           q_rope  [[buffer(5)]],
    device half*            k_cache [[buffer(6)]],
    device half*            v_cache [[buffer(7)]],
    constant DenseBatchArgs& args   [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float buf[DENSE_HD];
    threadgroup float s_aux[8];
    threadgroup float s_scalar;

    const uint head_idx = tgid.x; // 0..NH-1 = Q, NH..NH+NKV-1 = K+V
    const uint b = tgid.y;
    if (b >= args.b) return;
    const uint pos = args.start_pos + b;

    if (head_idx < DENSE_NH) {
        if (tid < DENSE_HD) buf[tid] = q_tmp[(ulong)b * DENSE_Q_DIM + head_idx * DENSE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if DENSE_WEIGHTLESS_QK_NORM
        {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps) * DENSE_QK_SCALE_FACTOR;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#elif DENSE_HAS_QK_NORM
        if (args.has_bias != 0u) { // reuse has_bias flag to indicate q_norm/k_norm present
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps) * DENSE_QK_SCALE_FACTOR;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar * norm_w_f(q_norm[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
#if DENSE_HAS_LAYER_ROPE_MASK
        if ((args.layer_flags & 1u) != 0u)
#endif
        if (tid < DENSE_ROPE_HALF) {
            float angle = float(pos) * DENSE_ROPE_INV_FREQ[tid];
            float cs = cos(angle);
            float sn = sin(angle);
            float v0 = buf[tid];
            float v1 = buf[tid + DENSE_ROPE_HALF];
            buf[tid]                   = v0 * cs - v1 * sn;
            buf[tid + DENSE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < DENSE_HD) q_rope[(ulong)b * DENSE_Q_DIM + head_idx * DENSE_HD + tid] = buf[tid];
    } else {
        const uint kvh = head_idx - DENSE_NH;
        if (kvh >= DENSE_NKV) return;
        if (tid < DENSE_HD) buf[tid] = k_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if DENSE_WEIGHTLESS_QK_NORM
        {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#elif DENSE_HAS_QK_NORM
        if (args.has_bias != 0u) {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar * norm_w_f(k_norm[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
#if DENSE_HAS_LAYER_ROPE_MASK
        if ((args.layer_flags & 1u) != 0u)
#endif
        if (tid < DENSE_ROPE_HALF) {
            float angle = float(pos) * DENSE_ROPE_INV_FREQ[tid];
            float cs = cos(angle);
            float sn = sin(angle);
            float v0 = buf[tid];
            float v1 = buf[tid + DENSE_ROPE_HALF];
            buf[tid]                   = v0 * cs - v1 * sn;
            buf[tid + DENSE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong kv_off = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)DENSE_HD;
#if DENSE_KV_Q4
        if (tid < DENSE_HD) {
            float kv_in_k = buf[tid];
            float kv_in_v = v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid];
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
                const ulong boff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)(DENSE_HD / 2u) + (ulong)(tid >> 1);
                ((device uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                ((device uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
            }
            if (lane == 0u) {
                const ulong sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
                const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)(DENSE_HD / 32u) + (ulong)sg;
                ((device half2*)((device uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                ((device half2*)((device uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
            }
        }
#elif DENSE_KV_INT8
        float kv_v = (tid < DENSE_HD) ? v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid] : 0.0f;
        float k_am = simd_max((tid < DENSE_HD) ? fabs(buf[tid]) : 0.0f);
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
        if (tid < DENSE_HD) {
            ((device char*)k_cache)[kv_off + tid] = (char)rint(clamp(buf[tid] * k_inv, -127.0f, 127.0f));
            ((device char*)v_cache)[kv_off + tid] = (char)rint(clamp(kv_v * v_inv, -127.0f, 127.0f));
        }
        if (tid == 0u) {
            const ulong sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)DENSE_HD;
            const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)pos;
            ((device float*)((device uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
            ((device float*)((device uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
        }
#else
        if (tid < DENSE_HD) {
            k_cache[kv_off + tid] = half(buf[tid]);
            v_cache[kv_off + tid] = half(v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid]);
        }
#endif
    }
}

kernel void dense_gqa_batch(
    device const float*     q_rope      [[buffer(0)]],
    device const half*      k_cache     [[buffer(1)]],
    device const half*      v_cache     [[buffer(2)]],
    device float*           attn_scaled [[buffer(3)]],
    device float*           attn_gsum   [[buffer(4)]],
    constant DenseBatchArgs& args       [[buffer(5)]],
    device const float*     attn_gate   [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup float s_q[DENSE_HD];
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_w[8];

    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= DENSE_NH || b >= args.b) return;
    const uint kvh = h / DENSE_GQA_RATIO;
    const uint cur_pos = args.start_pos + b;
    const float attn_scale = rsqrt(float(DENSE_HD));
#if DENSE_HAS_SLIDING_WINDOW
    const uint t_start = (args.sliding_window > 0u && cur_pos >= args.sliding_window) ? (cur_pos + 1u - args.sliding_window) : 0u;
#else
    const uint t_start = 0u;
#endif

    if (tid < DENSE_HD) s_q[tid] = q_rope[(ulong)b * DENSE_Q_DIM + h * DENSE_HD + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kv_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)DENSE_HD;
    const uint ELEMS = DENSE_HD / 32u;
    float q_reg[8];
    float out_reg[8];
    #pragma unroll
    for (uint e = 0; e < ELEMS; ++e) {
        q_reg[e] = s_q[e * 32u + lane];
        out_reg[e] = 0.0f;
    }
    float m_sg = -INFINITY;
    float l_sg = 0.0f;

#if DENSE_KV_Q4
    const ulong kv_q4_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
    const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
    device const half2* k_scales = (device const half2*)((device const uchar*)k_cache + kv_sc_base);
    device const half2* v_scales = (device const half2*)((device const uchar*)v_cache + kv_sc_base);
#elif DENSE_KV_INT8
    const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)DENSE_HD;
    device const float* k_scales = (device const float*)((device const uchar*)k_cache + kv_sc_base);
    device const float* v_scales = (device const float*)((device const uchar*)v_cache + kv_sc_base);
#endif
    for (uint t = t_start + sg; t <= cur_pos; t += 8u) {
#if DENSE_KV_Q4
        device const uchar* kp = (device const uchar*)k_cache + kv_q4_head_off + (ulong)t * (ulong)(DENSE_HD / 2u);
        const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)t) * (ulong)ELEMS;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            half2 ksm = k_scales[soff + e];
            uchar kb = kp[e * 16u + (lane >> 1)];
            float kq = float((lane & 1u) == 0u ? (kb & 0xFu) : (kb >> 4));
            dot_qk = fma(q_reg[e], fma(kq, float(ksm.x), float(ksm.y)), dot_qk);
        }
        float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const uchar* vp = (device const uchar*)v_cache + kv_q4_head_off + (ulong)t * (ulong)(DENSE_HD / 2u);
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            half2 vsm = v_scales[soff + e];
            uchar vb = vp[e * 16u + (lane >> 1)];
            float vq = float((lane & 1u) == 0u ? (vb & 0xFu) : (vb >> 4));
            out_reg[e] = fma(out_reg[e], alpha, w * fma(vq, float(vsm.x), float(vsm.y)));
        }
        m_sg = m_new;
#elif DENSE_KV_INT8
        device const char* kp = (device const char*)k_cache + kv_head_off + (ulong)t * DENSE_HD;
        const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)t;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
        }
        float score = apply_attn_softcap(simd_sum(dot_qk) * (attn_scale * k_scales[soff]));
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const char* vp = (device const char*)v_cache + kv_head_off + (ulong)t * DENSE_HD;
        float wv = w * v_scales[soff];
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            out_reg[e] = fma(out_reg[e], alpha, wv * float(vp[e * 32u + lane]));
        }
        m_sg = m_new;
#else
        device const half* kp = k_cache + kv_head_off + (ulong)t * DENSE_HD;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
        }
        float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const half* vp = v_cache + kv_head_off + (ulong)t * DENSE_HD;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            out_reg[e] = fma(out_reg[e], alpha, w * float(vp[e * 32u + lane]));
        }
        m_sg = m_new;
#endif
    }

    if (lane == 0u) { s_m[sg] = m_sg; s_l[sg] = l_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 8u) ? s_m[lane] : -INFINITY);
        float sc_l = (lane < 8u && s_m[lane] != -INFINITY) ? (s_l[lane] * exp(s_m[lane] - gm)) : 0.0f;
        float gl = simd_sum(sc_l);
        if (lane < 8u) {
            s_w[lane] = (s_m[lane] != -INFINITY && gl > 0.0f) ? (exp(s_m[lane] - gm) / gl) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < DENSE_HD) s_q[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float my_w = s_w[sg];
    for (uint s = 0; s < 8u; ++s) {
        if (sg == s) {
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                s_q[e * 32u + lane] += out_reg[e] * my_w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint hd_groups = DENSE_HD >> 6;
    const bool raw_mode = (args.add_residual != 0u);
    if (sg < hd_groups) {
        uint idx0 = sg * 64u + lane * 2u;
        ulong out_base = (ulong)b * DENSE_Q_DIM + h * DENSE_HD + idx0;
        float v0 = s_q[idx0];
        float v1 = s_q[idx0 + 1u];
#if DENSE_HAS_ATTN_GATE
        v0 *= 1.0f / (1.0f + exp(-attn_gate[out_base]));
        v1 *= 1.0f / (1.0f + exp(-attn_gate[out_base + 1u]));
#endif
        if (raw_mode) {
            attn_scaled[out_base]      = v0;
            attn_scaled[out_base + 1u] = v1;
        } else {
            float gsum = simd_sum(v0 + v1);
#if DENSE_QUANT_BITS == 8
            float p0 = 1.0f;
            float p1 = 1.0f;
#else
            float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
            float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
            attn_scaled[out_base]      = v0 * p0;
            attn_scaled[out_base + 1u] = v1 * p1;
            if (lane == 0u) attn_gsum[(ulong)b * DENSE_Q_GROUPS + h * hd_groups + sg] = gsum;
        }
    }
}

// ============================================================================
// Packed Tree-Masked Scoring Kernels (Subset LM Head + Prefix-Shared Tree Attn)
// ============================================================================
kernel void dense_lm_subset_batch(
    device const uchar*     lm_p         [[buffer(0)]],
    device const float*     final_scaled [[buffer(1)]],
    device const float*     final_gsum   [[buffer(2)]],
    device const uint*      tok_indices  [[buffer(3)]],
    device const uint*      vocab_ids    [[buffer(4)]],
    device float*           out_logits   [[buffer(5)]],
    constant DenseBatchArgs& args        [[buffer(6)]], // args.b = M cands, args.m = K vocab subset
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint k = tgid.x;
    const uint c = tgid.y;
    if (k >= args.m || c >= args.b) return;
    const uint b = tok_indices[c];
    const uint row = vocab_ids[k];
    const ulong row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
    const ulong sb_bytes = (ulong)DENSE_H_GROUPS * 4ul;
    device const uchar* rp = lm_p + (ulong)row * row_bytes;
    device const SB2_TYPE* sbp = (device const SB2_TYPE*)rp;
    device const uchar* wp_base = rp + sb_bytes;
    device const float* xs = final_scaled + (ulong)b * DENSE_H;
    device const float* xg = final_gsum + (ulong)b * DENSE_H_GROUPS;

    float acc = 0.0f;
    for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
        SB2_TYPE sb = sbp[g];
        device const float4* xp = (device const float4*)(xs + g * 64u);
        device const uchar* wp = wp_base + g * DENSE_W_STRIDE;
#if DENSE_QUANT_BITS == 8
        float d = dense_dot_f4_dev(wp, xp);
#else
        uint4 wa = *(device const uint4*)wp;
        uint4 wb = *(device const uint4*)(wp + 16u);
        float d = acc_4words_f4(wa, xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xp[7])
                + acc_4words_f4(wb, xp[8], xp[9], xp[10], xp[11], xp[12], xp[13], xp[14], xp[15]);
#endif
        acc += fma(float(sb.x), d, float(sb.y) * xg[g]);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        out_logits[(ulong)c * args.m + k] = apply_final_softcap(total);
    }
}

kernel void dense_attn_prep_tree(
    device const float*     q_tmp         [[buffer(0)]],
    device const float*     k_tmp         [[buffer(1)]],
    device const float*     v_tmp         [[buffer(2)]],
    device const SB_TYPE*   q_norm        [[buffer(3)]],
    device const SB_TYPE*   k_norm        [[buffer(4)]],
    device float*           q_rope        [[buffer(5)]],
    device half*            k_cache       [[buffer(6)]],
    device half*            v_cache       [[buffer(7)]],
    constant DenseBatchArgs& args         [[buffer(8)]],
    device const uint*      tree_rope_pos [[buffer(9)]],
    device const uint*      tree_kv_pos   [[buffer(10)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    threadgroup float buf[DENSE_HD];
    threadgroup float s_aux[8];
    threadgroup float s_scalar;

    const uint head_idx = tgid.x;
    const uint b = tgid.y;
    if (b >= args.b) return;
    const uint pos_rope = tree_rope_pos[b];
    const uint pos_kv   = tree_kv_pos[b];

    if (head_idx < DENSE_NH) {
        if (tid < DENSE_HD) buf[tid] = q_tmp[(ulong)b * DENSE_Q_DIM + head_idx * DENSE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if DENSE_WEIGHTLESS_QK_NORM
        {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps) * DENSE_QK_SCALE_FACTOR;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#elif DENSE_HAS_QK_NORM
        if (args.has_bias != 0u) {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps) * DENSE_QK_SCALE_FACTOR;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar * norm_w_f(q_norm[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
#if DENSE_HAS_LAYER_ROPE_MASK
        if ((args.layer_flags & 1u) != 0u)
#endif
        if (tid < DENSE_ROPE_HALF) {
            float angle = float(pos_rope) * DENSE_ROPE_INV_FREQ[tid];
            float cs = cos(angle);
            float sn = sin(angle);
            float v0 = buf[tid];
            float v1 = buf[tid + DENSE_ROPE_HALF];
            buf[tid]                   = v0 * cs - v1 * sn;
            buf[tid + DENSE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < DENSE_HD) q_rope[(ulong)b * DENSE_Q_DIM + head_idx * DENSE_HD + tid] = buf[tid];
    } else {
        const uint kvh = head_idx - DENSE_NH;
        if (kvh >= DENSE_NKV) return;
        if (tid < DENSE_HD) buf[tid] = k_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if DENSE_WEIGHTLESS_QK_NORM
        {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#elif DENSE_HAS_QK_NORM
        if (args.has_bias != 0u) {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar * norm_w_f(k_norm[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
#if DENSE_HAS_LAYER_ROPE_MASK
        if ((args.layer_flags & 1u) != 0u)
#endif
        if (tid < DENSE_ROPE_HALF) {
            float angle = float(pos_rope) * DENSE_ROPE_INV_FREQ[tid];
            float cs = cos(angle);
            float sn = sin(angle);
            float v0 = buf[tid];
            float v1 = buf[tid + DENSE_ROPE_HALF];
            buf[tid]                   = v0 * cs - v1 * sn;
            buf[tid + DENSE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong kv_off = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos_kv) * (ulong)DENSE_HD;
#if DENSE_KV_Q4
        if (tid < DENSE_HD) {
            float kv_in_k = buf[tid];
            float kv_in_v = v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid];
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
                const ulong boff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos_kv) * (ulong)(DENSE_HD / 2u) + (ulong)(tid >> 1);
                ((device uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                ((device uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
            }
            if (lane == 0u) {
                const ulong sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
                const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos_kv) * (ulong)(DENSE_HD / 32u) + (ulong)sg;
                ((device half2*)((device uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                ((device half2*)((device uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
            }
        }
#elif DENSE_KV_INT8
        float kv_v = (tid < DENSE_HD) ? v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid] : 0.0f;
        float k_am = simd_max((tid < DENSE_HD) ? fabs(buf[tid]) : 0.0f);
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
        if (tid < DENSE_HD) {
            ((device char*)k_cache)[kv_off + tid] = (char)rint(clamp(buf[tid] * k_inv, -127.0f, 127.0f));
            ((device char*)v_cache)[kv_off + tid] = (char)rint(clamp(kv_v * v_inv, -127.0f, 127.0f));
        }
        if (tid == 0u) {
            const ulong sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)DENSE_HD;
            const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)pos_kv;
            ((device float*)((device uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
            ((device float*)((device uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
        }
#else
        if (tid < DENSE_HD) {
            k_cache[kv_off + tid] = half(buf[tid]);
            v_cache[kv_off + tid] = half(v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid]);
        }
#endif
    }
}

kernel void dense_gqa_tree(
    device const float*     q_rope            [[buffer(0)]],
    device const half*      k_cache           [[buffer(1)]],
    device const half*      v_cache           [[buffer(2)]],
    device float*           attn_scaled       [[buffer(3)]],
    device float*           attn_gsum         [[buffer(4)]],
    constant DenseBatchArgs& args             [[buffer(5)]], // args.start_pos = shared prefix_len
    device const uint*      tree_kv_pos       [[buffer(6)]],
    device const uint*      tree_branch_start [[buffer(7)]],
    device const float*     attn_gate         [[buffer(8)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint sg                                   [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]]
) {
    threadgroup float s_q[DENSE_HD];
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_w[8];

    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= DENSE_NH || b >= args.b) return;
    const uint kvh = h / DENSE_GQA_RATIO;
    const uint prefix_len = args.start_pos;
    const uint cur_kv_pos = tree_kv_pos[b];
    const uint branch_start = tree_branch_start[b];
    const float attn_scale = rsqrt(float(DENSE_HD));

    if (tid < DENSE_HD) s_q[tid] = q_rope[(ulong)b * DENSE_Q_DIM + h * DENSE_HD + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint ELEMS = DENSE_HD / 32u;
    float q_reg[ELEMS];
    float out_reg[ELEMS];
    #pragma unroll
    for (uint e = 0; e < ELEMS; ++e) {
        q_reg[e] = s_q[e * 32u + lane];
        out_reg[e] = 0.0f;
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
#if DENSE_KV_Q4
    const ulong q4_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
    const ulong q4_sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
    device const uchar* k_bytes = (device const uchar*)k_cache + q4_head_off;
    device const uchar* v_bytes = (device const uchar*)v_cache + q4_head_off;
    device const half2* k_scales = (device const half2*)((device const uchar*)k_cache + q4_sc_base);
    device const half2* v_scales = (device const half2*)((device const uchar*)v_cache + q4_sc_base);
#elif DENSE_KV_INT8
    const ulong kv_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)DENSE_HD;
    const ulong sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)DENSE_HD;
    device const float* k_scales = (device const float*)((device const uchar*)k_cache + sc_base);
    device const float* v_scales = (device const float*)((device const uchar*)v_cache + sc_base);
#else
    const ulong kv_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)DENSE_HD;
#endif

    // Mode 0 (args.has_bias == 0): shared prefix [0..prefix_len) union branch causal span [branch_start..=cur_kv_pos].
    // Mode 1 (args.has_bias != 0): arbitrary <=16-node speculative verification tree where
    //   `tree_branch_start[b]` holds the 16-bit ancestor bitmask (bit j set iff slot j at prefix_len+j is ancestor of b).
    const bool bitmask_mode = (args.has_bias != 0u);
    const uint tree_mask = branch_start;
    const uint branch_len = bitmask_mode ? popcount(tree_mask) : (cur_kv_pos + 1u - branch_start);
    const uint logical_len = prefix_len + branch_len;
#if DENSE_HAS_SLIDING_WINDOW
    const uint drop_cnt = (args.sliding_window > 0u && logical_len > args.sliding_window)
        ? (logical_len - args.sliding_window) : 0u;
    const uint p0_lo = min(drop_cnt, prefix_len);
    const uint p1_lo = bitmask_mode
        ? prefix_len
        : (branch_start + ((drop_cnt > prefix_len) ? (drop_cnt - prefix_len) : 0u));
#else
    const uint p0_lo = 0u;
    const uint p1_lo = bitmask_mode ? prefix_len : branch_start;
#endif
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint lo = (pass == 0u) ? p0_lo : p1_lo;
        const uint hi_excl = (pass == 0u) ? prefix_len : (bitmask_mode ? (prefix_len + b + 1u) : (cur_kv_pos + 1u));
        for (uint t = lo + sg; t < hi_excl; t += 8u) {
            if (pass == 1u && bitmask_mode) {
                const uint rel = t - prefix_len;
                if (((tree_mask >> rel) & 1u) == 0u) continue;
            }
#if DENSE_KV_Q4
            device const uchar* kp = k_bytes + (ulong)t * (DENSE_HD / 2u);
            const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)t) * ELEMS;
            float dot_qk = 0.0f;
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                half2 sm = k_scales[soff + e];
                uchar kb = kp[e * 16u + (lane >> 1)];
                float kq = float((lane & 1u) == 0u ? (kb & 0xFu) : (kb >> 4));
                dot_qk = fma(q_reg[e], fma(kq, float(sm.x), float(sm.y)), dot_qk);
            }
            float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
            float m_new = max(m_sg, score);
            float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
            float w = exp(score - m_new);
            l_sg = fma(l_sg, alpha, w);
            device const uchar* vp = v_bytes + (ulong)t * (DENSE_HD / 2u);
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                half2 vsm = v_scales[soff + e];
                uchar vb = vp[e * 16u + (lane >> 1)];
                float vq = float((lane & 1u) == 0u ? (vb & 0xFu) : (vb >> 4));
                out_reg[e] = fma(out_reg[e], alpha, w * fma(vq, float(vsm.x), float(vsm.y)));
            }
            m_sg = m_new;
#elif DENSE_KV_INT8
            device const char* kp = (device const char*)k_cache + kv_head_off + (ulong)t * DENSE_HD;
            const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)t;
            float dot_qk = 0.0f;
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
            }
            float score = apply_attn_softcap(simd_sum(dot_qk) * (attn_scale * k_scales[soff]));
            float m_new = max(m_sg, score);
            float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
            float w = exp(score - m_new);
            l_sg = fma(l_sg, alpha, w);
            device const char* vp = (device const char*)v_cache + kv_head_off + (ulong)t * DENSE_HD;
            float wv = w * v_scales[soff];
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                out_reg[e] = fma(out_reg[e], alpha, wv * float(vp[e * 32u + lane]));
            }
            m_sg = m_new;
#else
            device const half* kp = k_cache + kv_head_off + (ulong)t * DENSE_HD;
            float dot_qk = 0.0f;
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
            }
            float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
            float m_new = max(m_sg, score);
            float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
            float w = exp(score - m_new);
            l_sg = fma(l_sg, alpha, w);
            device const half* vp = v_cache + kv_head_off + (ulong)t * DENSE_HD;
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                out_reg[e] = fma(out_reg[e], alpha, w * float(vp[e * 32u + lane]));
            }
            m_sg = m_new;
#endif
        }
    }

    if (lane == 0u) { s_m[sg] = m_sg; s_l[sg] = l_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 8u) ? s_m[lane] : -INFINITY);
        float sc_l = (lane < 8u && s_m[lane] != -INFINITY) ? (s_l[lane] * exp(s_m[lane] - gm)) : 0.0f;
        float gl = simd_sum(sc_l);
        if (lane < 8u) {
            s_w[lane] = (s_m[lane] != -INFINITY && gl > 0.0f) ? (exp(s_m[lane] - gm) / gl) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < DENSE_HD) s_q[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float my_w = s_w[sg];
    for (uint s = 0; s < 8u; ++s) {
        if (sg == s) {
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                s_q[e * 32u + lane] += out_reg[e] * my_w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint hd_groups = DENSE_HD >> 6;
    const bool raw_mode = (args.add_residual != 0u);
    if (sg < hd_groups) {
        uint idx0 = sg * 64u + lane * 2u;
        ulong out_base = (ulong)b * DENSE_Q_DIM + h * DENSE_HD + idx0;
        float v0 = s_q[idx0];
        float v1 = s_q[idx0 + 1u];
#if DENSE_HAS_ATTN_GATE
        v0 *= 1.0f / (1.0f + exp(-attn_gate[out_base]));
        v1 *= 1.0f / (1.0f + exp(-attn_gate[out_base + 1u]));
#endif
        if (raw_mode) {
            attn_scaled[out_base]      = v0;
            attn_scaled[out_base + 1u] = v1;
        } else {
            float gsum = simd_sum(v0 + v1);
#if DENSE_QUANT_BITS == 8
            float p0 = 1.0f;
            float p1 = 1.0f;
#else
            float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
            float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
            attn_scaled[out_base]      = v0 * p0;
            attn_scaled[out_base + 1u] = v1 * p1;
            if (lane == 0u) attn_gsum[(ulong)b * DENSE_Q_GROUPS + h * hd_groups + sg] = gsum;
        }
    }
}

// ============================================================================
// DFlash2 5-Layer Tap Capture & In-Place Tree KV Compaction Kernels
// ============================================================================
struct DenseTapArgs {
    uint b;
    uint tap_slot; // 0..5
    uint h;
    uint pad;
};

// Grid: ((H + 255) / 256, B, 1), TG: (256, 1, 1)
kernel void dense_copy_tap_batch(
    device const float*   src_hidden [[buffer(0)]], // [B, H]
    device float*         dst_taps   [[buffer(1)]], // [B, 5 * H]
    constant DenseTapArgs& args      [[buffer(2)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint col = tgid.x * 256u + tid;
    const uint b = tgid.y;
    if (b >= args.b || col >= args.h) return;
    dst_taps[(ulong)b * (ulong)(5u * args.h) + (ulong)args.tap_slot * (ulong)args.h + (ulong)col] =
        src_hidden[(ulong)b * (ulong)args.h + (ulong)col];
}

struct DenseCompactKvArgs {
    uint prefix_len;
    uint num_accept;
    uint max_seq;
    uint pad;
};

// In-place ascending compaction of accepted tree KV slots:
//   dst_t = prefix_len + i, src_t = prefix_len + accepted_slots[i] (accepted_slots strictly increasing -> dst_t <= src_t!)
// Grid: (DENSE_NKV, 1, 1), TG: (128, 1, 1)
kernel void dense_compact_kv_layer(
    device uchar*               k_cache        [[buffer(0)]],
    device uchar*               v_cache        [[buffer(1)]],
    device const uint*          accepted_slots [[buffer(2)]],
    constant DenseCompactKvArgs& args          [[buffer(3)]],
    uint tgid                                  [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]]
) {
    const uint kvh = tgid;
    if (kvh >= DENSE_NKV || tid >= DENSE_HD) return;
    const uint ms = args.max_seq;
    for (uint i = 0u; i < args.num_accept; ++i) {
        const uint src_rel = accepted_slots[i];
        if (src_rel == i) continue;
        const ulong src_t = (ulong)(args.prefix_len + src_rel);
        const ulong dst_t = (ulong)(args.prefix_len + i);
#if DENSE_KV_Q4
        const ulong q4_h = (ulong)kvh * (ulong)ms * (ulong)(DENSE_HD / 2u);
        const ulong q4_sc_base = (ulong)DENSE_NKV * (ulong)ms * (ulong)(DENSE_HD / 2u);
        if (tid < (DENSE_HD / 2u)) {
            k_cache[q4_h + dst_t * (DENSE_HD / 2u) + tid] = k_cache[q4_h + src_t * (DENSE_HD / 2u) + tid];
            v_cache[q4_h + dst_t * (DENSE_HD / 2u) + tid] = v_cache[q4_h + src_t * (DENSE_HD / 2u) + tid];
        }
        const uint ng = DENSE_HD / 32u;
        if (tid < ng) {
            device half2* ks = (device half2*)(k_cache + q4_sc_base);
            device half2* vs = (device half2*)(v_cache + q4_sc_base);
            const ulong s_off = ((ulong)kvh * (ulong)ms + src_t) * ng + tid;
            const ulong d_off = ((ulong)kvh * (ulong)ms + dst_t) * ng + tid;
            ks[d_off] = ks[s_off];
            vs[d_off] = vs[s_off];
        }
#elif DENSE_KV_INT8
        const ulong kv_h = (ulong)kvh * (ulong)ms * (ulong)DENSE_HD;
        const ulong sc_base = (ulong)DENSE_NKV * (ulong)ms * (ulong)DENSE_HD;
        k_cache[kv_h + dst_t * DENSE_HD + tid] = k_cache[kv_h + src_t * DENSE_HD + tid];
        v_cache[kv_h + dst_t * DENSE_HD + tid] = v_cache[kv_h + src_t * DENSE_HD + tid];
        if (tid == 0u) {
            device float* ks = (device float*)(k_cache + sc_base);
            device float* vs = (device float*)(v_cache + sc_base);
            ks[(ulong)kvh * (ulong)ms + dst_t] = ks[(ulong)kvh * (ulong)ms + src_t];
            vs[(ulong)kvh * (ulong)ms + dst_t] = vs[(ulong)kvh * (ulong)ms + src_t];
        }
#else
        const ulong kv_h = (ulong)kvh * (ulong)ms * (ulong)DENSE_HD;
        device half* kh = (device half*)k_cache;
        device half* vh = (device half*)v_cache;
        kh[kv_h + dst_t * DENSE_HD + tid] = kh[kv_h + src_t * DENSE_HD + tid];
        vh[kv_h + dst_t * DENSE_HD + tid] = vh[kv_h + src_t * DENSE_HD + tid];
#endif
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ============================================================================
// Multi-Slot Continuous Batching Kernels (B <= 4 independent sequences/KV caches)
// ============================================================================
struct DenseMultiSlotMeta {
    ulong k_caches[8];
    ulong v_caches[8];
    uint  slot_pos[8];
};

kernel void dense_attn_prep_multi_slot(
    device const float*           q_tmp  [[buffer(0)]],
    device const float*           k_tmp  [[buffer(1)]],
    device const float*           v_tmp  [[buffer(2)]],
    device const SB_TYPE*         q_norm [[buffer(3)]],
    device const SB_TYPE*         k_norm [[buffer(4)]],
    device float*                 q_rope [[buffer(5)]],
    constant DenseMultiSlotMeta&  meta   [[buffer(6)]],
    constant DenseBatchArgs&      args   [[buffer(7)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float buf[DENSE_HD];
    threadgroup float s_aux[8];
    threadgroup float s_scalar;

    const uint head_idx = tgid.x;
    const uint b = tgid.y;
    if (b >= args.b) return;
    const uint pos = meta.slot_pos[b];

    if (head_idx < DENSE_NH) {
        if (tid < DENSE_HD) buf[tid] = q_tmp[(ulong)b * DENSE_Q_DIM + head_idx * DENSE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if DENSE_WEIGHTLESS_QK_NORM
        {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps) * DENSE_QK_SCALE_FACTOR;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#elif DENSE_HAS_QK_NORM
        if (args.has_bias != 0u) {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps) * DENSE_QK_SCALE_FACTOR;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar * norm_w_f(q_norm[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
#if DENSE_HAS_LAYER_ROPE_MASK
        if ((args.layer_flags & 1u) != 0u)
#endif
        if (tid < DENSE_ROPE_HALF) {
            float angle = float(pos) * DENSE_ROPE_INV_FREQ[tid];
            float cs = cos(angle);
            float sn = sin(angle);
            float v0 = buf[tid];
            float v1 = buf[tid + DENSE_ROPE_HALF];
            buf[tid]                   = v0 * cs - v1 * sn;
            buf[tid + DENSE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < DENSE_HD) q_rope[(ulong)b * DENSE_Q_DIM + head_idx * DENSE_HD + tid] = buf[tid];
    } else {
        const uint kvh = head_idx - DENSE_NH;
        if (kvh >= DENSE_NKV) return;
        if (tid < DENSE_HD) buf[tid] = k_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if DENSE_WEIGHTLESS_QK_NORM
        {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#elif DENSE_HAS_QK_NORM
        if (args.has_bias != 0u) {
            float sq = (tid < DENSE_HD) ? (buf[tid] * buf[tid]) : 0.0f;
            float ss = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_HD) + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DENSE_HD) buf[tid] *= s_scalar * norm_w_f(k_norm[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
#if DENSE_HAS_LAYER_ROPE_MASK
        if ((args.layer_flags & 1u) != 0u)
#endif
        if (tid < DENSE_ROPE_HALF) {
            float angle = float(pos) * DENSE_ROPE_INV_FREQ[tid];
            float cs = cos(angle);
            float sn = sin(angle);
            float v0 = buf[tid];
            float v1 = buf[tid + DENSE_ROPE_HALF];
            buf[tid]                   = v0 * cs - v1 * sn;
            buf[tid + DENSE_ROPE_HALF] = v1 * cs + v0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device half* k_cache = (device half*)meta.k_caches[b];
        device half* v_cache = (device half*)meta.v_caches[b];
        const ulong kv_off = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)DENSE_HD;
#if DENSE_KV_Q4
        if (tid < DENSE_HD) {
            float kv_in_k = buf[tid];
            float kv_in_v = v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid];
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
                const ulong boff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)(DENSE_HD / 2u) + (ulong)(tid >> 1);
                ((device uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                ((device uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
            }
            if (lane == 0u) {
                const ulong sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
                const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)pos) * (ulong)(DENSE_HD / 32u) + (ulong)sg;
                ((device half2*)((device uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                ((device half2*)((device uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
            }
        }
#elif DENSE_KV_INT8
        float kv_v = (tid < DENSE_HD) ? v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid] : 0.0f;
        float k_am = simd_max((tid < DENSE_HD) ? fabs(buf[tid]) : 0.0f);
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
        if (tid < DENSE_HD) {
            ((device char*)k_cache)[kv_off + tid] = (char)rint(clamp(buf[tid] * k_inv, -127.0f, 127.0f));
            ((device char*)v_cache)[kv_off + tid] = (char)rint(clamp(kv_v * v_inv, -127.0f, 127.0f));
        }
        if (tid == 0u) {
            const ulong sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)DENSE_HD;
            const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)pos;
            ((device float*)((device uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
            ((device float*)((device uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
        }
#else
        if (tid < DENSE_HD) {
            k_cache[kv_off + tid] = half(buf[tid]);
            v_cache[kv_off + tid] = half(v_tmp[(ulong)b * DENSE_KV_DIM + kvh * DENSE_HD + tid]);
        }
#endif
    }
}

kernel void dense_gqa_multi_slot(
    device const float*           q_rope      [[buffer(0)]],
    constant DenseMultiSlotMeta&  meta        [[buffer(1)]],
    device float*                 attn_scaled [[buffer(2)]],
    device float*                 attn_gsum   [[buffer(3)]],
    constant DenseBatchArgs&      args        [[buffer(4)]],
    device const float*           attn_gate   [[buffer(5)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint sg                                   [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]]
) {
    threadgroup float s_q[DENSE_HD];
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_w[8];

    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= DENSE_NH || b >= args.b) return;
    const uint kvh = h / DENSE_GQA_RATIO;
    const uint cur_pos = meta.slot_pos[b];
    const float attn_scale = rsqrt(float(DENSE_HD));
#if DENSE_HAS_SLIDING_WINDOW
    const uint t_start = (args.sliding_window > 0u && cur_pos >= args.sliding_window) ? (cur_pos + 1u - args.sliding_window) : 0u;
#else
    const uint t_start = 0u;
#endif
    device const half* k_cache = (device const half*)meta.k_caches[b];
    device const half* v_cache = (device const half*)meta.v_caches[b];

    if (tid < DENSE_HD) s_q[tid] = q_rope[(ulong)b * DENSE_Q_DIM + h * DENSE_HD + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kv_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)DENSE_HD;
    const uint ELEMS = DENSE_HD / 32u;
    float q_reg[8];
    float out_reg[8];
    #pragma unroll
    for (uint e = 0; e < ELEMS; ++e) {
        q_reg[e] = s_q[e * 32u + lane];
        out_reg[e] = 0.0f;
    }
    float m_sg = -INFINITY;
    float l_sg = 0.0f;

#if DENSE_KV_Q4
    const ulong kv_q4_head_off = (ulong)kvh * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
    const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)(DENSE_HD / 2u);
    device const half2* k_scales = (device const half2*)((device const uchar*)k_cache + kv_sc_base);
    device const half2* v_scales = (device const half2*)((device const uchar*)v_cache + kv_sc_base);
#elif DENSE_KV_INT8
    const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)args.max_seq * (ulong)DENSE_HD;
    device const float* k_scales = (device const float*)((device const uchar*)k_cache + kv_sc_base);
    device const float* v_scales = (device const float*)((device const uchar*)v_cache + kv_sc_base);
#endif
    for (uint t = t_start + sg; t <= cur_pos; t += 8u) {
#if DENSE_KV_Q4
        device const uchar* kp = (device const uchar*)k_cache + kv_q4_head_off + (ulong)t * (ulong)(DENSE_HD / 2u);
        const ulong soff = ((ulong)kvh * (ulong)args.max_seq + (ulong)t) * (ulong)ELEMS;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            half2 ksm = k_scales[soff + e];
            uchar kb = kp[e * 16u + (lane >> 1)];
            float kq = float((lane & 1u) == 0u ? (kb & 0xFu) : (kb >> 4));
            dot_qk = fma(q_reg[e], fma(kq, float(ksm.x), float(ksm.y)), dot_qk);
        }
        float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const uchar* vp = (device const uchar*)v_cache + kv_q4_head_off + (ulong)t * (ulong)(DENSE_HD / 2u);
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            half2 vsm = v_scales[soff + e];
            uchar vb = vp[e * 16u + (lane >> 1)];
            float vq = float((lane & 1u) == 0u ? (vb & 0xFu) : (vb >> 4));
            out_reg[e] = fma(out_reg[e], alpha, w * fma(vq, float(vsm.x), float(vsm.y)));
        }
        m_sg = m_new;
#elif DENSE_KV_INT8
        device const char* kp = (device const char*)k_cache + kv_head_off + (ulong)t * DENSE_HD;
        const ulong soff = (ulong)kvh * (ulong)args.max_seq + (ulong)t;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
        }
        float score = apply_attn_softcap(simd_sum(dot_qk) * (attn_scale * k_scales[soff]));
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const char* vp = (device const char*)v_cache + kv_head_off + (ulong)t * DENSE_HD;
        float wv = w * v_scales[soff];
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            out_reg[e] = fma(out_reg[e], alpha, wv * float(vp[e * 32u + lane]));
        }
        m_sg = m_new;
#else
        device const half* kp = k_cache + kv_head_off + (ulong)t * DENSE_HD;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
        }
        float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        device const half* vp = v_cache + kv_head_off + (ulong)t * DENSE_HD;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            out_reg[e] = fma(out_reg[e], alpha, w * float(vp[e * 32u + lane]));
        }
        m_sg = m_new;
#endif
    }

    if (lane == 0u) { s_m[sg] = m_sg; s_l[sg] = l_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 8u) ? s_m[lane] : -INFINITY);
        float sc_l = (lane < 8u && s_m[lane] != -INFINITY) ? (s_l[lane] * exp(s_m[lane] - gm)) : 0.0f;
        float gl = simd_sum(sc_l);
        if (lane < 8u) {
            s_w[lane] = (s_m[lane] != -INFINITY && gl > 0.0f) ? (exp(s_m[lane] - gm) / gl) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < DENSE_HD) s_q[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float my_w = s_w[sg];
    for (uint s = 0; s < 8u; ++s) {
        if (sg == s) {
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                s_q[e * 32u + lane] += out_reg[e] * my_w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint hd_groups = DENSE_HD >> 6;
    const bool raw_mode = (args.add_residual != 0u);
    if (sg < hd_groups) {
        uint idx0 = sg * 64u + lane * 2u;
        ulong out_base = (ulong)b * DENSE_Q_DIM + h * DENSE_HD + idx0;
        float v0 = s_q[idx0];
        float v1 = s_q[idx0 + 1u];
#if DENSE_HAS_ATTN_GATE
        v0 *= 1.0f / (1.0f + exp(-attn_gate[out_base]));
        v1 *= 1.0f / (1.0f + exp(-attn_gate[out_base + 1u]));
#endif
        if (raw_mode) {
            attn_scaled[out_base]      = v0;
            attn_scaled[out_base + 1u] = v1;
        } else {
            float gsum = simd_sum(v0 + v1);
#if DENSE_QUANT_BITS == 8
            float p0 = 1.0f;
            float p1 = 1.0f;
#else
            float p0 = ((lane & 1u) == 0u) ? 1.0f : (1.0f / 256.0f);
            float p1 = ((lane & 1u) == 0u) ? (1.0f / 16.0f) : (1.0f / 4096.0f);
#endif
            attn_scaled[out_base]      = v0 * p0;
            attn_scaled[out_base + 1u] = v1 * p1;
            if (lane == 0u) attn_gsum[(ulong)b * DENSE_Q_GROUPS + h * hd_groups + sg] = gsum;
        }
    }
}

// ============================================================================
// Single-Dispatch Persistent Multi-Slot Dense Megakernel (B = 1..4)
// Fuses Embedding + All Layers + Final RMSNorm + Batched LM Head + Argmax
// into ONE Metal 4 dispatch (1 weight read shared across all B sequences!).
// ============================================================================
struct DenseMultiSlotScratch {
    device coherent(device) float* hidden;
    device coherent(device) float* x_scaled;
    device coherent(device) float* x_gsum;
    device coherent(device) float* q_tmp;
    device coherent(device) float* k_tmp;
    device coherent(device) float* v_tmp;
    device coherent(device) float* attn_scaled;
    device coherent(device) float* attn_gsum;
    device coherent(device) float* inter;
    device coherent(device) float* inter_scaled;
    device coherent(device) float* inter_gsum;
    device const uchar*            embed_p;
    device const SB_TYPE*          final_norm_w;
    device const uchar*            lm_p;
    device coherent(device) float* logits;
    device coherent(device) float* part_val;
    device coherent(device) uint*  part_idx;
    device coherent(device) uint*  out_id;
    device coherent(device) float* out_val;
    device coherent(device) float* attn_gate_tmp;
    device coherent(device) float* residual_tmp;
};

struct DenseMultiSlotRunArgs {
    uint  token_ids[8];
    uint  b;
    uint  max_seq;
    uint  num_layers;
    uint  vocab_size;
    float eps;
    uint  pad0;
};

inline void dense_acc_group_multi_h4_tg(
    device const uchar* wp,
    float sc,
    float bi,
    const threadgroup half* s_xh,
    const threadgroup float* s_gsum,
    uint tile_elems,
    uint tile_groups,
    uint lg,
    uint B,
    thread float (&acc)[4]
) {
#if DENSE_QUANT_BITS == 8
    device const uchar4* q = (device const uchar4*)wp;
    float4 w0  = float4(q[0]),  w1  = float4(q[1]),  w2  = float4(q[2]),  w3  = float4(q[3]);
    float4 w4  = float4(q[4]),  w5  = float4(q[5]),  w6  = float4(q[6]),  w7  = float4(q[7]);
    float4 w8  = float4(q[8]),  w9  = float4(q[9]),  w10 = float4(q[10]), w11 = float4(q[11]);
    float4 w12 = float4(q[12]), w13 = float4(q[13]), w14 = float4(q[14]), w15 = float4(q[15]);
    for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
        const threadgroup half4* xp = (const threadgroup half4*)(s_xh + bi_idx * tile_elems + lg * 64u);
        float4 s = float4(0.0f);
        s = fma(w0,  float4(xp[0]),  s); s = fma(w1,  float4(xp[1]),  s); s = fma(w2,  float4(xp[2]),  s); s = fma(w3,  float4(xp[3]),  s);
        s = fma(w4,  float4(xp[4]),  s); s = fma(w5,  float4(xp[5]),  s); s = fma(w6,  float4(xp[6]),  s); s = fma(w7,  float4(xp[7]),  s);
        s = fma(w8,  float4(xp[8]),  s); s = fma(w9,  float4(xp[9]),  s); s = fma(w10, float4(xp[10]), s); s = fma(w11, float4(xp[11]), s);
        s = fma(w12, float4(xp[12]), s); s = fma(w13, float4(xp[13]), s); s = fma(w14, float4(xp[14]), s); s = fma(w15, float4(xp[15]), s);
        float d = (s.x + s.y) + (s.z + s.w);
        acc[bi_idx] += fma(sc, d, bi * s_gsum[bi_idx * tile_groups + lg]);
    }
#else
    uint4 wa = *(device const uint4*)wp;
    uint4 wb = *(device const uint4*)(wp + 16u);
    const threadgroup half4* xp0 = (const threadgroup half4*)(s_xh + 0u * tile_elems + lg * 64u);
    const threadgroup half4* xp1 = (const threadgroup half4*)(s_xh + 1u * tile_elems + lg * 64u);
    const threadgroup half4* xp2 = (const threadgroup half4*)(s_xh + 2u * tile_elems + lg * 64u);
    const threadgroup half4* xp3 = (const threadgroup half4*)(s_xh + 3u * tile_elems + lg * 64u);
    const bool b1 = (B > 1u);
    const bool b2 = (B > 2u);
    const bool b3 = (B > 3u);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint ws[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint w = ws[j];
        half4 qa = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu));
        uint hi = w >> 16;
        half4 qb = half4(half(hi & 0xFu), half((hi >> 4) & 0xFu), half((hi >> 8) & 0xFu), half((hi >> 12) & 0xFu));
        uint k0 = j * 2u;
        uint k1 = k0 + 1u;
        d0 += float(dot(qa, xp0[k0]) + dot(qb, xp0[k1]));
        if (b1) d1 += float(dot(qa, xp1[k0]) + dot(qb, xp1[k1]));
        if (b2) d2 += float(dot(qa, xp2[k0]) + dot(qb, xp2[k1]));
        if (b3) d3 += float(dot(qa, xp3[k0]) + dot(qb, xp3[k1]));
    }
    acc[0] += fma(sc, d0, bi * s_gsum[0u * tile_groups + lg]);
    if (b1) acc[1] += fma(sc, d1, bi * s_gsum[1u * tile_groups + lg]);
    if (b2) acc[2] += fma(sc, d2, bi * s_gsum[2u * tile_groups + lg]);
    if (b3) acc[3] += fma(sc, d3, bi * s_gsum[3u * tile_groups + lg]);
#endif
}

inline void dense_load_rmsnorm_multi_tg(
    device const coherent(device) float* hidden,
    device const SB_TYPE* norm_w,
    float eps,
    uint B,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half*  s_xh,
    threadgroup float* s_gsum,
    threadgroup float* s_aux,
    threadgroup float& s_scalar,
    bool is_final = false
) {
    for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
        device const coherent(device) float* src = hidden + (ulong)bi_idx * DENSE_H;
        float sq = 0.0f;
        for (uint i = tid; i < DENSE_H; i += 256u) {
            float v = src[i];
            sq = fma(v, v, sq);
        }
        float ssq = simd_sum(sq);
        if (lane == 0u) s_aux[sg] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = s_scalar;
        threadgroup half*  dst_h = s_xh   + bi_idx * DENSE_H;
        threadgroup float* dst_g = s_gsum + bi_idx * DENSE_H_GROUPS;
        for (uint g = sg; g < DENSE_H_GROUPS; g += 8u) {
            uint idx0 = g * 64u + lane * 2u;
            float w0 = is_final ? final_norm_w_f(norm_w[idx0])      : norm_w_f(norm_w[idx0]);
            float w1 = is_final ? final_norm_w_f(norm_w[idx0 + 1u]) : norm_w_f(norm_w[idx0 + 1u]);
            half h0 = half(src[idx0]      * inv_rms * w0);
            half h1 = half(src[idx0 + 1u] * inv_rms * w1);
            float gsum = simd_sum(float(h0) + float(h1));
            dst_h[idx0]      = h0;
            dst_h[idx0 + 1u] = h1;
            if (lane == 0u) dst_g[g] = gsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void dense_load_tile_half_tg(
    device const coherent(device) float* src_base,
    uint full_dim,
    uint g_start,
    uint g_cnt,
    uint B,
    uint sg,
    uint lane,
    threadgroup half*  s_xh,
    threadgroup float* s_gsum
) {
    const uint tile_elems = g_cnt * 64u;
    for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
        device const coherent(device) float* src = src_base + (ulong)bi_idx * full_dim + (ulong)g_start * 64ul;
        threadgroup half*  dst_h = s_xh   + bi_idx * tile_elems;
        threadgroup float* dst_g = s_gsum + bi_idx * g_cnt;
        for (uint lg = sg; lg < g_cnt; lg += 8u) {
            uint idx0 = lg * 64u + lane * 2u;
            half h0 = half(src[idx0]);
            half h1 = half(src[idx0 + 1u]);
            float gsum = simd_sum(float(h0) + float(h1));
            dst_h[idx0]      = h0;
            dst_h[idx0 + 1u] = h1;
            if (lane == 0u) dst_g[lg] = gsum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void dense_persistent_multi_slot(
    device const DenseLayerDesc*          layers   [[buffer(0)]],
    device const DenseMultiSlotMeta*      metas    [[buffer(1)]],
    device const DenseMultiSlotScratch*   sc_ptr   [[buffer(2)]],
    device coherent(device) GridBarrier*  bar      [[buffer(3)]],
    constant DenseMultiSlotRunArgs&       args     [[buffer(4)]],
    uint tgid                                      [[threadgroup_position_in_grid]],
    uint num_tgs                                   [[threadgroups_per_grid]],
    uint tid                                       [[thread_index_in_threadgroup]],
    uint sg                                        [[simdgroup_index_in_threadgroup]],
    uint lane                                      [[thread_index_in_simdgroup]]
) {
    // Up to 21 KB TG SRAM holds 4 x 2560 (40 groups) or 4 x 2048 (32 groups) half activations
#if DENSE_H_GROUPS > 32u && DENSE_H_GROUPS <= 40u
    constexpr uint MS_TILE_G = 40u;
#else
    constexpr uint MS_TILE_G = 32u;
#endif
    alignas(16) threadgroup half  s_xh[4u * MS_TILE_G * 64u];
    threadgroup float s_gsum[4u * MS_TILE_G];
    threadgroup float s_aux[8];
    threadgroup float s_l[8];
    threadgroup float s_w[8];
    threadgroup uint  s_idx[8];
    threadgroup float s_scalar;

    threadgroup float* s_q    = (threadgroup float*)s_xh;
    threadgroup float* s_kcur = s_q + DENSE_HD;
    threadgroup float* s_vcur = s_kcur + DENSE_HD;
    threadgroup float* s_out  = s_vcur + DENSE_HD;

    const DenseMultiSlotScratch sc = *sc_ptr;
    const uint B = args.b;
    const uint global_sg = tgid * 8u + sg;
    const uint total_sgs = num_tgs * 8u;
    const uint max_seq = args.max_seq;
    const float eps = args.eps;
    uint expected_epoch = 1u;

    const ulong h_row_bytes = (ulong)DENSE_H_GROUPS * DENSE_GROUP_BYTES;
    const ulong h_sb_bytes  = (ulong)DENSE_H_GROUPS * 4ul;
    const ulong q_row_bytes = (ulong)DENSE_Q_GROUPS * DENSE_GROUP_BYTES;
    const ulong q_sb_bytes  = (ulong)DENSE_Q_GROUPS * 4ul;
    const ulong i_row_bytes = (ulong)DENSE_I_GROUPS * DENSE_GROUP_BYTES;
    const ulong i_sb_bytes  = (ulong)DENSE_I_GROUPS * 4ul;
    const float attn_scale  = rsqrt(float(DENSE_HD));

    // STAGE 0: Parallel multi-slot embedding lookup (1 TG per active sequence)
    if (tgid < B) {
        const uint tok = args.token_ids[tgid];
        device const uchar* row_p = sc.embed_p + (ulong)tok * h_row_bytes;
        device const SB2_TYPE* sb_p = (device const SB2_TYPE*)row_p;
        device const uchar* w_bytes = row_p + h_sb_bytes;
        device coherent(device) float* dst = sc.hidden + (ulong)tgid * DENSE_H;

        for (uint wi = tid; wi < (DENSE_H >> 3); wi += 256u) {
            uint g = wi >> 3;
            SB2_TYPE sb = sb_p[g];
            float scale = float(sb.x);
            float bias = float(sb.y);
            uint base = wi * 8u;
#if DENSE_QUANT_BITS == 8
            device const uchar* qp = w_bytes + base;
            #pragma unroll
            for (uint n = 0; n < 8u; ++n) {
                dst[base + n] = fma(float(qp[n]), scale, bias);
            }
#else
            uint word = ((device const uint*)w_bytes)[wi];
            #pragma unroll
            for (uint n = 0; n < 8u; ++n) {
                dst[base + n] = fma(float((word >> (n * 4u)) & 0xFu), scale, bias);
            }
#endif
        }
#if DENSE_HAS_EMBED_NORM
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float esq = 0.0f;
        for (uint i = tid; i < DENSE_H; i += 256u) {
            float v = dst[i];
            esq = fma(v, v, esq);
        }
        float ess = simd_sum(esq);
        if (lane == 0u) s_aux[sg] = ess;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float einv = s_scalar;
        for (uint i = tid; i < DENSE_H; i += 256u) {
            dst[i] *= einv;
        }
#endif
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    for (uint l = 0u; l < args.num_layers; ++l) {
        const DenseLayerDesc L = layers[l];
        const DenseMultiSlotMeta M = metas[l];

        // --------------------------------------------------------------------
        // STAGE A: Local TG-SRAM Input RMSNorm + Fused Q, K, V (1 weight read!)
        // --------------------------------------------------------------------
#if DENSE_H_GROUPS <= 40u
        dense_load_rmsnorm_multi_tg(sc.hidden, L.input_layernorm, eps, B, tid, sg, lane, s_xh, s_gsum, s_aux, s_scalar);
#else
        if (tgid < B) {
            device const coherent(device) float* src = sc.hidden + (ulong)tgid * DENSE_H;
            device coherent(device) float* dst = sc.x_scaled + (ulong)tgid * DENSE_H;
            float sq = 0.0f;
            for (uint i = tid; i < DENSE_H; i += 256u) { float v = src[i]; sq = fma(v, v, sq); }
            float ssq = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ssq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = s_scalar;
            for (uint i = tid; i < DENSE_H; i += 256u) dst[i] = src[i] * inv_rms * norm_w_f(L.input_layernorm[i]);
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#endif

#if DENSE_HAS_ATTN_GATE
        const uint total_qkv = DENSE_Q_DIM + DENSE_KV_DIM + DENSE_KV_DIM + DENSE_Q_DIM;
#else
        const uint total_qkv = DENSE_Q_DIM + DENSE_KV_DIM + DENSE_KV_DIM;
#endif
#if DENSE_H_GROUPS <= 40u
        for (uint row = global_sg; row < total_qkv; row += total_sgs) {
            device const uchar* r_ptr;
            device coherent(device) float* out_p;
            uint out_idx, out_stride;
            float bias_v = 0.0f;
            if (row < DENSE_Q_DIM) {
                out_idx = row; out_stride = DENSE_Q_DIM;
                r_ptr = L.q_p + (ulong)out_idx * h_row_bytes; out_p = sc.q_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.q_bias != nullptr) bias_v = float(L.q_bias[out_idx]);
#endif
            } else if (row < DENSE_Q_DIM + DENSE_KV_DIM) {
                out_idx = row - DENSE_Q_DIM; out_stride = DENSE_KV_DIM;
                r_ptr = L.k_p + (ulong)out_idx * h_row_bytes; out_p = sc.k_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.k_bias != nullptr) bias_v = float(L.k_bias[out_idx]);
#endif
            } else if (row < DENSE_Q_DIM + DENSE_KV_DIM + DENSE_KV_DIM) {
                out_idx = row - DENSE_Q_DIM - DENSE_KV_DIM; out_stride = DENSE_KV_DIM;
                r_ptr = L.v_p + (ulong)out_idx * h_row_bytes; out_p = sc.v_tmp;
#if DENSE_HAS_QKV_BIAS
                if (L.v_bias != nullptr) bias_v = float(L.v_bias[out_idx]);
#endif
            } else {
                out_idx = row - DENSE_Q_DIM - DENSE_KV_DIM - DENSE_KV_DIM; out_stride = DENSE_Q_DIM;
                r_ptr = L.attn_gate_p + (ulong)out_idx * h_row_bytes; out_p = sc.attn_gate_tmp;
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
                SB2_TYPE sb = ((device const SB2_TYPE*)r_ptr)[g];
                dense_acc_group_multi_h4_tg(
                    r_ptr + h_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                    float(sb.x), float(sb.y),
                    s_xh, s_gsum, DENSE_H, DENSE_H_GROUPS, g, B, acc
                );
            }
            for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
                float val = simd_sum(acc[bi_idx]) + bias_v;
                if (lane == 0u) out_p[(ulong)bi_idx * out_stride + out_idx] = val;
            }
        }
#else
        for (uint g0 = 0u; g0 < DENSE_H_GROUPS; g0 += MS_TILE_G) {
            const uint gc = min(MS_TILE_G, DENSE_H_GROUPS - g0);
            dense_load_tile_half_tg(sc.x_scaled, DENSE_H, g0, gc, B, sg, lane, s_xh, s_gsum);
            for (uint row = global_sg; row < total_qkv; row += total_sgs) {
                device const uchar* r_ptr;
                device coherent(device) float* out_p;
                uint out_idx, out_stride;
                float bias_v = 0.0f;
                if (row < DENSE_Q_DIM) {
                    out_idx = row; out_stride = DENSE_Q_DIM;
                    r_ptr = L.q_p + (ulong)out_idx * h_row_bytes; out_p = sc.q_tmp;
#if DENSE_HAS_QKV_BIAS
                    if (g0 == 0u && L.q_bias != nullptr) bias_v = float(L.q_bias[out_idx]);
#endif
                } else if (row < DENSE_Q_DIM + DENSE_KV_DIM) {
                    out_idx = row - DENSE_Q_DIM; out_stride = DENSE_KV_DIM;
                    r_ptr = L.k_p + (ulong)out_idx * h_row_bytes; out_p = sc.k_tmp;
#if DENSE_HAS_QKV_BIAS
                    if (g0 == 0u && L.k_bias != nullptr) bias_v = float(L.k_bias[out_idx]);
#endif
                } else if (row < DENSE_Q_DIM + DENSE_KV_DIM + DENSE_KV_DIM) {
                    out_idx = row - DENSE_Q_DIM - DENSE_KV_DIM; out_stride = DENSE_KV_DIM;
                    r_ptr = L.v_p + (ulong)out_idx * h_row_bytes; out_p = sc.v_tmp;
#if DENSE_HAS_QKV_BIAS
                    if (g0 == 0u && L.v_bias != nullptr) bias_v = float(L.v_bias[out_idx]);
#endif
                } else {
                    out_idx = row - DENSE_Q_DIM - DENSE_KV_DIM - DENSE_KV_DIM; out_stride = DENSE_Q_DIM;
                    r_ptr = L.attn_gate_p + (ulong)out_idx * h_row_bytes; out_p = sc.attn_gate_tmp;
                }
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (lane < gc) {
                    uint g = g0 + lane;
                    SB2_TYPE sb = ((device const SB2_TYPE*)r_ptr)[g];
                    dense_acc_group_multi_h4_tg(
                        r_ptr + h_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                        float(sb.x), float(sb.y),
                        s_xh, s_gsum, gc * 64u, gc, lane, B, acc
                    );
                }
                for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
                    float val = simd_sum(acc[bi_idx]) + bias_v;
                    if (lane == 0u) {
                        ulong dst_i = (ulong)bi_idx * out_stride + out_idx;
                        if (g0 == 0u) out_p[dst_i]  = val;
                        else          out_p[dst_i] += val;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE B: Per-slot QK-Norm + RoPE + KV Cache Write + Parallel GQA
        //   Writes RAW unscaled FP32 attention output to sc.attn_scaled!
        //   When args.pad0 != 0u (causal speculative verify on shared KV slot):
        //   pre-write all B tokens' K/V to coherent KV cache + grid_barrier so
        //   later tokens attend causally to earlier tokens in the same batch.
        // --------------------------------------------------------------------
        if (args.pad0 != 0u) {
            for (uint kv_pair = tgid; kv_pair < B * DENSE_NKV; kv_pair += num_tgs) {
                const uint bi_idx = kv_pair / DENSE_NKV;
                const uint kvh = kv_pair % DENSE_NKV;
                const uint pos = M.slot_pos[bi_idx];
                device coherent(device) half* k_cache = (device coherent(device) half*)M.k_caches[bi_idx];
                device coherent(device) half* v_cache = (device coherent(device) half*)M.v_caches[bi_idx];

                if (tid < DENSE_HD) {
                    s_kcur[tid] = sc.k_tmp[(ulong)bi_idx * DENSE_KV_DIM + kvh * DENSE_HD + tid];
                    s_vcur[tid] = sc.v_tmp[(ulong)bi_idx * DENSE_KV_DIM + kvh * DENSE_HD + tid];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

#if DENSE_WEIGHTLESS_QK_NORM
                {
                    float ksq = (tid < DENSE_HD) ? (s_kcur[tid] * s_kcur[tid]) : 0.0f;
                    float kss = simd_sum(ksq);
                    if (lane == 0u) s_l[sg] = kss;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float kt = simd_sum((lane < 8u) ? s_l[lane] : 0.0f);
                        if (lane == 0u) s_w[1] = rsqrt(kt / float(DENSE_HD) + eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < DENSE_HD) s_kcur[tid] *= s_w[1];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
#elif DENSE_HAS_QK_NORM
                if (L.k_norm != nullptr) {
                    float ksq = (tid < DENSE_HD) ? (s_kcur[tid] * s_kcur[tid]) : 0.0f;
                    float kss = simd_sum(ksq);
                    if (lane == 0u) s_l[sg] = kss;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float kt = simd_sum((lane < 8u) ? s_l[lane] : 0.0f);
                        if (lane == 0u) s_w[1] = rsqrt(kt / float(DENSE_HD) + eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < DENSE_HD) s_kcur[tid] *= s_w[1] * norm_w_f(L.k_norm[tid]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
#endif
#if DENSE_HAS_LAYER_ROPE_MASK
                if ((L.layer_flags & 1u) != 0u)
#endif
                if (tid < DENSE_ROPE_HALF) {
                    float angle = float(pos) * DENSE_ROPE_INV_FREQ[tid];
                    float cs = cos(angle);
                    float sn = sin(angle);
                    float k0 = s_kcur[tid], k1 = s_kcur[tid + DENSE_ROPE_HALF];
                    s_kcur[tid]                   = k0 * cs - k1 * sn;
                    s_kcur[tid + DENSE_ROPE_HALF] = k1 * cs + k0 * sn;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const ulong kv_head_off = (ulong)kvh * (ulong)max_seq * (ulong)DENSE_HD;
#if DENSE_KV_Q4
                const ulong kv_q4_head_off = (ulong)kvh * (ulong)max_seq * (ulong)(DENSE_HD / 2u);
                const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)max_seq * (ulong)(DENSE_HD / 2u);
                const uint Q4_NG = DENSE_HD / 32u;
                if (tid < DENSE_HD) {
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
                    uint k_q_hi = simd_shuffle_xor(k_q, 1u);
                    uint v_q_hi = simd_shuffle_xor(v_q, 1u);
                    if ((tid & 1u) == 0u) {
                        const ulong boff = kv_q4_head_off + (ulong)pos * (ulong)(DENSE_HD / 2u) + (ulong)(tid >> 1);
                        ((device coherent(device) uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                        ((device coherent(device) uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
                    }
                    if (lane == 0u) {
                        const ulong soff = ((ulong)kvh * (ulong)max_seq + (ulong)pos) * (ulong)Q4_NG + (ulong)sg;
                        ((device coherent(device) half2*)((device coherent(device) uchar*)k_cache + kv_sc_base))[soff] = half2(k_sc_h, k_mn_h);
                        ((device coherent(device) half2*)((device coherent(device) uchar*)v_cache + kv_sc_base))[soff] = half2(v_sc_h, v_mn_h);
                    }
                }
#elif DENSE_KV_INT8
                const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)max_seq * (ulong)DENSE_HD;
                {
                    float k_am = simd_max((tid < DENSE_HD) ? fabs(s_kcur[tid]) : 0.0f);
                    float v_am = simd_max((tid < DENSE_HD) ? fabs(s_vcur[tid]) : 0.0f);
                    if (lane == 0u) { s_aux[sg] = k_am; s_l[sg] = v_am; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                        float vm = simd_max((lane < 8u) ? s_l[lane] : 0.0f);
                        if (lane == 0u) { s_w[0] = km; s_w[1] = vm; }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float k_max = s_w[0], v_max = s_w[1];
                    float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                    float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                    if (tid < DENSE_HD) {
                        ((device coherent(device) char*)k_cache)[kv_head_off + (ulong)pos * DENSE_HD + tid] = (char)rint(clamp(s_kcur[tid] * k_inv, -127.0f, 127.0f));
                        ((device coherent(device) char*)v_cache)[kv_head_off + (ulong)pos * DENSE_HD + tid] = (char)rint(clamp(s_vcur[tid] * v_inv, -127.0f, 127.0f));
                    }
                    if (tid == 0u) {
                        const ulong soff = (ulong)kvh * (ulong)max_seq + (ulong)pos;
                        ((device coherent(device) float*)((device coherent(device) uchar*)k_cache + kv_sc_base))[soff] = k_max * (1.0f / 127.0f);
                        ((device coherent(device) float*)((device coherent(device) uchar*)v_cache + kv_sc_base))[soff] = v_max * (1.0f / 127.0f);
                    }
                }
#else
                if (tid < DENSE_HD) {
                    k_cache[kv_head_off + (ulong)pos * DENSE_HD + tid] = half(s_kcur[tid]);
                    v_cache[kv_head_off + (ulong)pos * DENSE_HD + tid] = half(s_vcur[tid]);
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        for (uint pair = tgid; pair < B * DENSE_NH; pair += num_tgs) {
            const uint bi_idx = pair / DENSE_NH;
            const uint h = pair % DENSE_NH;
            const uint kvh = h / DENSE_GQA_RATIO;
            const bool write_kv = (args.pad0 == 0u) && ((h % DENSE_GQA_RATIO) == 0u);
            const uint pos = M.slot_pos[bi_idx];
            device coherent(device) half* k_cache = (device coherent(device) half*)M.k_caches[bi_idx];
            device coherent(device) half* v_cache = (device coherent(device) half*)M.v_caches[bi_idx];

            if (tid < DENSE_HD) {
                s_q[tid]    = sc.q_tmp[(ulong)bi_idx * DENSE_Q_DIM + h * DENSE_HD + tid];
                s_kcur[tid] = sc.k_tmp[(ulong)bi_idx * DENSE_KV_DIM + kvh * DENSE_HD + tid];
                s_vcur[tid] = sc.v_tmp[(ulong)bi_idx * DENSE_KV_DIM + kvh * DENSE_HD + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if DENSE_WEIGHTLESS_QK_NORM
            {
                float qsq = (tid < DENSE_HD) ? (s_q[tid] * s_q[tid]) : 0.0f;
                float ksq = (tid < DENSE_HD) ? (s_kcur[tid] * s_kcur[tid]) : 0.0f;
                float qss = simd_sum(qsq);
                float kss = simd_sum(ksq);
                if (lane == 0u) { s_aux[sg] = qss; s_l[sg] = kss; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float qt = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    float kt = simd_sum((lane < 8u) ? s_l[lane] : 0.0f);
                    if (lane == 0u) {
                        s_w[0] = rsqrt(qt / float(DENSE_HD) + eps) * DENSE_QK_SCALE_FACTOR;
                        s_w[1] = rsqrt(kt / float(DENSE_HD) + eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < DENSE_HD) {
                    s_q[tid]    *= s_w[0];
                    s_kcur[tid] *= s_w[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#elif DENSE_HAS_QK_NORM
            if (L.q_norm != nullptr || L.k_norm != nullptr) {
                float qsq = (tid < DENSE_HD) ? (s_q[tid] * s_q[tid]) : 0.0f;
                float ksq = (tid < DENSE_HD) ? (s_kcur[tid] * s_kcur[tid]) : 0.0f;
                float qss = simd_sum(qsq);
                float kss = simd_sum(ksq);
                if (lane == 0u) { s_aux[sg] = qss; s_l[sg] = kss; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float qt = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    float kt = simd_sum((lane < 8u) ? s_l[lane] : 0.0f);
                    if (lane == 0u) {
                        s_w[0] = rsqrt(qt / float(DENSE_HD) + eps);
                        s_w[1] = rsqrt(kt / float(DENSE_HD) + eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < DENSE_HD) {
                    if (L.q_norm != nullptr) s_q[tid]    *= s_w[0] * norm_w_f(L.q_norm[tid]) * DENSE_QK_SCALE_FACTOR;
                    if (L.k_norm != nullptr) s_kcur[tid] *= s_w[1] * norm_w_f(L.k_norm[tid]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#endif

#if DENSE_HAS_LAYER_ROPE_MASK
            if ((L.layer_flags & 1u) != 0u)
#endif
            if (tid < DENSE_ROPE_HALF) {
                float angle = float(pos) * DENSE_ROPE_INV_FREQ[tid];
                float cs = cos(angle);
                float sn = sin(angle);
                float q0 = s_q[tid], q1 = s_q[tid + DENSE_ROPE_HALF];
                s_q[tid]                   = q0 * cs - q1 * sn;
                s_q[tid + DENSE_ROPE_HALF] = q1 * cs + q0 * sn;
                float k0 = s_kcur[tid], k1 = s_kcur[tid + DENSE_ROPE_HALF];
                s_kcur[tid]                   = k0 * cs - k1 * sn;
                s_kcur[tid + DENSE_ROPE_HALF] = k1 * cs + k0 * sn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#if DENSE_HAS_SLIDING_WINDOW
            const uint t_start = (L.sliding_window > 0u && pos >= L.sliding_window) ? (pos + 1u - L.sliding_window) : 0u;
#else
            const uint t_start = 0u;
#endif

            const ulong kv_head_off = (ulong)kvh * (ulong)max_seq * (ulong)DENSE_HD;
#if DENSE_KV_Q4
            const ulong kv_q4_head_off = (ulong)kvh * (ulong)max_seq * (ulong)(DENSE_HD / 2u);
            const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)max_seq * (ulong)(DENSE_HD / 2u);
            const uint Q4_NG = DENSE_HD / 32u;
            if (tid < DENSE_HD) {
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
                if (write_kv && (tid & 1u) == 0u) {
                    const ulong boff = kv_q4_head_off + (ulong)pos * (ulong)(DENSE_HD / 2u) + (ulong)(tid >> 1);
                    ((device coherent(device) uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                    ((device coherent(device) uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
                }
                if (write_kv && lane == 0u) {
                    const ulong soff = ((ulong)kvh * (ulong)max_seq + (ulong)pos) * (ulong)Q4_NG + (ulong)sg;
                    ((device coherent(device) half2*)((device coherent(device) uchar*)k_cache + kv_sc_base))[soff] = half2(k_sc_h, k_mn_h);
                    ((device coherent(device) half2*)((device coherent(device) uchar*)v_cache + kv_sc_base))[soff] = half2(v_sc_h, v_mn_h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const coherent(device) half2* k_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)k_cache + kv_sc_base);
            device const coherent(device) half2* v_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)v_cache + kv_sc_base);
#elif DENSE_KV_INT8
            const ulong kv_sc_base = (ulong)DENSE_NKV * (ulong)max_seq * (ulong)DENSE_HD;
            {
                float k_am = simd_max((tid < DENSE_HD) ? fabs(s_kcur[tid]) : 0.0f);
                float v_am = simd_max((tid < DENSE_HD) ? fabs(s_vcur[tid]) : 0.0f);
                if (lane == 0u) { s_aux[sg] = k_am; s_l[sg] = v_am; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                    float vm = simd_max((lane < 8u) ? s_l[lane] : 0.0f);
                    if (lane == 0u) { s_w[0] = km; s_w[1] = vm; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float k_max = s_w[0], v_max = s_w[1];
                float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                if (tid < DENSE_HD) {
                    char kq = (char)rint(clamp(s_kcur[tid] * k_inv, -127.0f, 127.0f));
                    char vq = (char)rint(clamp(s_vcur[tid] * v_inv, -127.0f, 127.0f));
                    if (write_kv) {
                        ((device coherent(device) char*)k_cache)[kv_head_off + (ulong)pos * DENSE_HD + tid] = kq;
                        ((device coherent(device) char*)v_cache)[kv_head_off + (ulong)pos * DENSE_HD + tid] = vq;
                    }
                    s_kcur[tid] = float(kq) * (k_max * (1.0f / 127.0f));
                    s_vcur[tid] = float(vq) * (v_max * (1.0f / 127.0f));
                }
                if (write_kv && tid == 0u) {
                    const ulong soff = (ulong)kvh * (ulong)max_seq + (ulong)pos;
                    ((device coherent(device) float*)((device coherent(device) uchar*)k_cache + kv_sc_base))[soff] = k_max * (1.0f / 127.0f);
                    ((device coherent(device) float*)((device coherent(device) uchar*)v_cache + kv_sc_base))[soff] = v_max * (1.0f / 127.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const coherent(device) float* k_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)k_cache + kv_sc_base);
            device const coherent(device) float* v_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)v_cache + kv_sc_base);
#else
            if (write_kv && tid < DENSE_HD) {
                k_cache[kv_head_off + (ulong)pos * DENSE_HD + tid] = half(s_kcur[tid]);
                v_cache[kv_head_off + (ulong)pos * DENSE_HD + tid] = half(s_vcur[tid]);
            }
            if (tid < DENSE_HD) {
                s_kcur[tid] = float(half(s_kcur[tid]));
                s_vcur[tid] = float(half(s_vcur[tid]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

            const uint ELEMS = DENSE_HD / 32u;
            float q_reg[8];
            float out_reg[8];
            #pragma unroll
            for (uint e = 0u; e < ELEMS; ++e) {
                q_reg[e] = s_q[e * 32u + lane];
                out_reg[e] = 0.0f;
            }
            float m_sg = -INFINITY;
            float l_sg = 0.0f;

            for (uint t = t_start + sg; t <= pos; t += 8u) {
                float dot_qk = 0.0f;
                if (t < pos) {
#if DENSE_KV_Q4
                    const ulong soff = ((ulong)kvh * (ulong)max_seq + (ulong)t) * (ulong)ELEMS;
                    device const coherent(device) uchar* kp = (device const coherent(device) uchar*)k_cache + kv_q4_head_off + (ulong)t * (ulong)(DENSE_HD / 2u);
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        half2 ksm = k_scales[soff + e];
                        uchar kb = kp[e * 16u + (lane >> 1)];
                        float kq = float((lane & 1u) == 0u ? (kb & 0xFu) : (kb >> 4));
                        dot_qk = fma(q_reg[e], fma(kq, float(ksm.x), float(ksm.y)), dot_qk);
                    }
#elif DENSE_KV_INT8
                    const ulong soff = (ulong)kvh * (ulong)max_seq + (ulong)t;
                    device const coherent(device) char* kp = (device const coherent(device) char*)k_cache + kv_head_off + (ulong)t * DENSE_HD;
                    float ks = k_scales[soff];
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]) * ks, dot_qk);
                    }
#else
                    device const coherent(device) half* kp = k_cache + kv_head_off + (ulong)t * DENSE_HD;
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        dot_qk = fma(q_reg[e], float(kp[e * 32u + lane]), dot_qk);
                    }
#endif
                } else {
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        dot_qk = fma(q_reg[e], s_kcur[e * 32u + lane], dot_qk);
                    }
                }
                float score = apply_attn_softcap(simd_sum(dot_qk) * attn_scale);
                float m_new = max(m_sg, score);
                float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
                float w = exp(score - m_new);
                l_sg = fma(l_sg, alpha, w);
                if (t < pos) {
#if DENSE_KV_Q4
                    const ulong soff = ((ulong)kvh * (ulong)max_seq + (ulong)t) * (ulong)ELEMS;
                    device const coherent(device) uchar* vp = (device const coherent(device) uchar*)v_cache + kv_q4_head_off + (ulong)t * (ulong)(DENSE_HD / 2u);
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        half2 vsm = v_scales[soff + e];
                        uchar vb = vp[e * 16u + (lane >> 1)];
                        float vq = float((lane & 1u) == 0u ? (vb & 0xFu) : (vb >> 4));
                        out_reg[e] = fma(out_reg[e], alpha, w * fma(vq, float(vsm.x), float(vsm.y)));
                    }
#elif DENSE_KV_INT8
                    const ulong soff = (ulong)kvh * (ulong)max_seq + (ulong)t;
                    device const coherent(device) char* vp = (device const coherent(device) char*)v_cache + kv_head_off + (ulong)t * DENSE_HD;
                    float wv = w * v_scales[soff];
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        out_reg[e] = fma(out_reg[e], alpha, wv * float(vp[e * 32u + lane]));
                    }
#else
                    device const coherent(device) half* vp = v_cache + kv_head_off + (ulong)t * DENSE_HD;
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        out_reg[e] = fma(out_reg[e], alpha, w * float(vp[e * 32u + lane]));
                    }
#endif
                } else {
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        out_reg[e] = fma(out_reg[e], alpha, w * s_vcur[e * 32u + lane]);
                    }
                }
                m_sg = m_new;
            }

            if (lane == 0u) { s_aux[sg] = m_sg; s_l[sg] = l_sg; }
            #pragma unroll
            for (uint e = 0u; e < ELEMS; ++e) {
                s_out[sg * DENSE_HD + e * 32u + lane] = out_reg[e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float gm = simd_max((lane < 8u) ? s_aux[lane] : -INFINITY);
                float sc_l = (lane < 8u && s_aux[lane] != -INFINITY) ? (s_l[lane] * exp(s_aux[lane] - gm)) : 0.0f;
                float gl = simd_sum(sc_l);
                if (lane < 8u) {
                    s_w[lane] = (s_aux[lane] != -INFINITY && gl > 0.0f) ? (exp(s_aux[lane] - gm) / gl) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < DENSE_HD) {
                float val = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    val = fma(s_out[s * DENSE_HD + tid], s_w[s], val);
                }
                const ulong qoff = (ulong)bi_idx * DENSE_Q_DIM + h * DENSE_HD + tid;
#if DENSE_HAS_ATTN_GATE
                float g = sc.attn_gate_tmp[qoff];
                val *= 1.0f / (1.0f + exp(-g));
#endif
                sc.attn_scaled[qoff] = val;
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE C: O-proj + residual add (TG-SRAM tiled activations, 1 weight read!)
        // --------------------------------------------------------------------
        for (uint g0 = 0u; g0 < DENSE_Q_GROUPS; g0 += MS_TILE_G) {
            const uint gc = min(MS_TILE_G, DENSE_Q_GROUPS - g0);
            dense_load_tile_half_tg(sc.attn_scaled, DENSE_Q_DIM, g0, gc, B, sg, lane, s_xh, s_gsum);
            for (uint row = global_sg; row < DENSE_H; row += total_sgs) {
                device const uchar* r_ptr = L.o_p + (ulong)row * q_row_bytes;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint lg = lane; lg < gc; lg += 32u) {
                    uint g = g0 + lg;
                    SB2_TYPE sb = ((device const SB2_TYPE*)r_ptr)[g];
                    dense_acc_group_multi_h4_tg(
                        r_ptr + q_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                        float(sb.x), float(sb.y),
                        s_xh, s_gsum, gc * 64u, gc, lg, B, acc
                    );
                }
                for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
                    float val = simd_sum(acc[bi_idx]);
                    if (lane == 0u) {
                        ulong dst_i = (ulong)bi_idx * DENSE_H + row;
#if DENSE_HAS_SANDWICH_NORM
                        if (g0 == 0u) sc.residual_tmp[dst_i]  = val;
                        else          sc.residual_tmp[dst_i] += val;
#else
                        sc.hidden[dst_i] += val;
#endif
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#if DENSE_HAS_SANDWICH_NORM
        if (tgid < B) {
            apply_post_norm_res_b1(
                sc.hidden + (ulong)tgid * DENSE_H,
                sc.residual_tmp + (ulong)tgid * DENSE_H,
                L.post_attention_layernorm, DENSE_POST_NORM_EPS,
                tid, sg, lane, s_aux, s_scalar
            );
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#endif

        // --------------------------------------------------------------------
        // STAGE D: Local TG-SRAM Post-Attn / Pre-FFN RMSNorm + Fused Gate+Up+SwiGLU
        // --------------------------------------------------------------------
#if DENSE_HAS_SANDWICH_NORM
        device const SB_TYPE* ffn_in_norm = L.pre_feedforward_layernorm;
#else
        device const SB_TYPE* ffn_in_norm = L.post_attention_layernorm;
#endif
#if DENSE_H_GROUPS <= 40u
        dense_load_rmsnorm_multi_tg(sc.hidden, ffn_in_norm, eps, B, tid, sg, lane, s_xh, s_gsum, s_aux, s_scalar);
        const ulong gu_row_bytes = h_row_bytes * 2ul;
        for (uint row = global_sg; row < DENSE_INTER; row += total_sgs) {
            device const uchar* g_ptr = L.gate_up_p + (ulong)row * gu_row_bytes;
            device const uchar* u_ptr = g_ptr + h_row_bytes;
            float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
                SB2_TYPE sbg = ((device const SB2_TYPE*)g_ptr)[g];
                dense_acc_group_multi_h4_tg(
                    g_ptr + h_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                    float(sbg.x), float(sbg.y),
                    s_xh, s_gsum, DENSE_H, DENSE_H_GROUPS, g, B, ag
                );
                SB2_TYPE sbu = ((device const SB2_TYPE*)u_ptr)[g];
                dense_acc_group_multi_h4_tg(
                    u_ptr + h_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                    float(sbu.x), float(sbu.y),
                    s_xh, s_gsum, DENSE_H, DENSE_H_GROUPS, g, B, au
                );
            }
            for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
                float gv = simd_sum(ag[bi_idx]);
                float uv = simd_sum(au[bi_idx]);
                if (lane == 0u) {
                    sc.inter[(ulong)bi_idx * DENSE_INTER + row] = silu_f(gv) * uv;
                }
            }
        }
#else
        if (tgid < B) {
            device const coherent(device) float* src = sc.hidden + (ulong)tgid * DENSE_H;
            device coherent(device) float* dst = sc.x_scaled + (ulong)tgid * DENSE_H;
            float sq = 0.0f;
            for (uint i = tid; i < DENSE_H; i += 256u) { float v = src[i]; sq = fma(v, v, sq); }
            float ssq = simd_sum(sq);
            if (lane == 0u) s_aux[sg] = ssq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = s_scalar;
            for (uint i = tid; i < DENSE_H; i += 256u) dst[i] = src[i] * inv_rms * norm_w_f(ffn_in_norm[i]);
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        const ulong gu_row_bytes = h_row_bytes * 2ul;
        for (uint g0 = 0u; g0 < DENSE_H_GROUPS; g0 += MS_TILE_G) {
            const uint gc = min(MS_TILE_G, DENSE_H_GROUPS - g0);
            dense_load_tile_half_tg(sc.x_scaled, DENSE_H, g0, gc, B, sg, lane, s_xh, s_gsum);
            for (uint row = global_sg; row < DENSE_INTER; row += total_sgs) {
                device const uchar* g_ptr = L.gate_up_p + (ulong)row * gu_row_bytes;
                device const uchar* u_ptr = g_ptr + h_row_bytes;
                float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (lane < gc) {
                    uint g = g0 + lane;
                    SB2_TYPE sbg = ((device const SB2_TYPE*)g_ptr)[g];
                    dense_acc_group_multi_h4_tg(
                        g_ptr + h_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                        float(sbg.x), float(sbg.y),
                        s_xh, s_gsum, gc * 64u, gc, lane, B, ag
                    );
                    SB2_TYPE sbu = ((device const SB2_TYPE*)u_ptr)[g];
                    dense_acc_group_multi_h4_tg(
                        u_ptr + h_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                        float(sbu.x), float(sbu.y),
                        s_xh, s_gsum, gc * 64u, gc, lane, B, au
                    );
                }
                for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
                    float gv = simd_sum(ag[bi_idx]);
                    float uv = simd_sum(au[bi_idx]);
                    if (lane == 0u) {
                        ulong idx = (ulong)bi_idx * DENSE_INTER + row;
                        if (g0 == 0u) {
                            sc.inter[idx] = gv;
                            sc.inter_scaled[idx] = uv;
                        } else {
                            gv += sc.inter[idx];
                            uv += sc.inter_scaled[idx];
                            if (g0 + gc >= DENSE_H_GROUPS) {
                                sc.inter[idx] = silu_f(gv) * uv;
                            } else {
                                sc.inter[idx] = gv;
                                sc.inter_scaled[idx] = uv;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE E: Down-proj + residual add (TG-SRAM tiled activations, 0 prescale barrier!)
        // --------------------------------------------------------------------
        for (uint g0 = 0u; g0 < DENSE_I_GROUPS; g0 += MS_TILE_G) {
            const uint gc = min(MS_TILE_G, DENSE_I_GROUPS - g0);
            dense_load_tile_half_tg(sc.inter, DENSE_INTER, g0, gc, B, sg, lane, s_xh, s_gsum);
            for (uint row = global_sg; row < DENSE_H; row += total_sgs) {
                device const uchar* r_ptr = L.down_p + (ulong)row * i_row_bytes;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint lg = lane; lg < gc; lg += 32u) {
                    uint g = g0 + lg;
                    SB2_TYPE sb = ((device const SB2_TYPE*)r_ptr)[g];
                    dense_acc_group_multi_h4_tg(
                        r_ptr + i_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                        float(sb.x), float(sb.y),
                        s_xh, s_gsum, gc * 64u, gc, lg, B, acc
                    );
                }
                for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
                    float val = simd_sum(acc[bi_idx]);
                    if (lane == 0u) {
                        ulong dst_i = (ulong)bi_idx * DENSE_H + row;
#if DENSE_HAS_SANDWICH_NORM
                        if (g0 == 0u) sc.residual_tmp[dst_i]  = val;
                        else          sc.residual_tmp[dst_i] += val;
#else
                        sc.hidden[dst_i] += val;
#endif
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#if DENSE_HAS_SANDWICH_NORM
        if (tgid < B) {
            apply_post_norm_res_b1(
                sc.hidden + (ulong)tgid * DENSE_H,
                sc.residual_tmp + (ulong)tgid * DENSE_H,
                L.post_feedforward_layernorm, DENSE_POST_NORM_EPS,
                tid, sg, lane, s_aux, s_scalar
            );
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
#endif
    }

    // ------------------------------------------------------------------------
    // FINAL RMSNORM (TG-SRAM!) + FUSED BATCHED LM HEAD + PER-SLOT ARGMAX
    // ------------------------------------------------------------------------
    const uint vocab = args.vocab_size;
    float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint  best_i[4] = {0u, 0u, 0u, 0u};

#if DENSE_H_GROUPS <= 40u
    dense_load_rmsnorm_multi_tg(sc.hidden, sc.final_norm_w, eps, B, tid, sg, lane, s_xh, s_gsum, s_aux, s_scalar, true);
    for (uint row = global_sg; row < vocab; row += total_sgs) {
        device const uchar* r_ptr = sc.lm_p + (ulong)row * h_row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane; g < DENSE_H_GROUPS; g += 32u) {
            SB2_TYPE sb = ((device const SB2_TYPE*)r_ptr)[g];
            dense_acc_group_multi_h4_tg(
                r_ptr + h_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                float(sb.x), float(sb.y),
                s_xh, s_gsum, DENSE_H, DENSE_H_GROUPS, g, B, acc
            );
        }
        for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
            float val = apply_final_softcap(simd_sum(acc[bi_idx]));
            if (lane == 0u) {
                sc.logits[(ulong)bi_idx * vocab + row] = val;
                if (val > best_v[bi_idx]) {
                    best_v[bi_idx] = val;
                    best_i[bi_idx] = row;
                }
            }
        }
    }
#else
    if (tgid < B) {
        device const coherent(device) float* src = sc.hidden + (ulong)tgid * DENSE_H;
        device coherent(device) float* dst = sc.x_scaled + (ulong)tgid * DENSE_H;
        float sq = 0.0f;
        for (uint i = tid; i < DENSE_H; i += 256u) { float v = src[i]; sq = fma(v, v, sq); }
        float ssq = simd_sum(sq);
        if (lane == 0u) s_aux[sg] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = rsqrt(t / float(DENSE_H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = s_scalar;
        for (uint i = tid; i < DENSE_H; i += 256u) dst[i] = src[i] * inv_rms * final_norm_w_f(sc.final_norm_w[i]);
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);
    for (uint g0 = 0u; g0 < DENSE_H_GROUPS; g0 += MS_TILE_G) {
        const uint gc = min(MS_TILE_G, DENSE_H_GROUPS - g0);
        dense_load_tile_half_tg(sc.x_scaled, DENSE_H, g0, gc, B, sg, lane, s_xh, s_gsum);
        for (uint row = global_sg; row < vocab; row += total_sgs) {
            device const uchar* r_ptr = sc.lm_p + (ulong)row * h_row_bytes;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (lane < gc) {
                uint g = g0 + lane;
                SB2_TYPE sb = ((device const SB2_TYPE*)r_ptr)[g];
                dense_acc_group_multi_h4_tg(
                    r_ptr + h_sb_bytes + (ulong)g * DENSE_W_STRIDE,
                    float(sb.x), float(sb.y),
                    s_xh, s_gsum, gc * 64u, gc, lane, B, acc
                );
            }
            for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
                float val = simd_sum(acc[bi_idx]);
                if (lane == 0u) {
                    ulong idx = (ulong)bi_idx * vocab + row;
                    if (g0 == 0u) sc.logits[idx]  = val;
                    else          sc.logits[idx] += val;
                    if (g0 + gc >= DENSE_H_GROUPS) {
                        float fv = apply_final_softcap(sc.logits[idx]);
                        sc.logits[idx] = fv;
                        if (fv > best_v[bi_idx]) { best_v[bi_idx] = fv; best_i[bi_idx] = row; }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif

    for (uint bi_idx = 0u; bi_idx < B; ++bi_idx) {
        if (lane == 0u) { s_aux[sg] = best_v[bi_idx]; s_idx[sg] = best_i[bi_idx]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) {
            float mv = -INFINITY; uint mi = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                if (s_aux[s] > mv) { mv = s_aux[s]; mi = s_idx[s]; }
            }
            sc.part_val[(ulong)bi_idx * 1024ul + tgid] = mv;
            sc.part_idx[(ulong)bi_idx * 1024ul + tgid] = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    if (tgid < B) {
        device const coherent(device) float* pv = sc.part_val + (ulong)tgid * 1024ul;
        device const coherent(device) uint*  pi = sc.part_idx + (ulong)tgid * 1024ul;
        float mv = -INFINITY; uint mi = 0u;
        for (uint i = tid; i < num_tgs; i += 256u) {
            float v = pv[i];
            if (v > mv) { mv = v; mi = pi[i]; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off);
            uint  oi = simd_shuffle_down(mi, off);
            if (ov > mv) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { s_aux[sg] = mv; s_idx[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) {
            float fv = -INFINITY; uint fi = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                if (s_aux[s] > fv) { fv = s_aux[s]; fi = s_idx[s]; }
            }
            sc.out_id[tgid] = fi;
            sc.out_val[tgid] = fv;
        }
    }
}
