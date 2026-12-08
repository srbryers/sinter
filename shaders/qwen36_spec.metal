#include <metal_stdlib>
using namespace metal;

#ifndef USE_MOE_Q3
#define USE_MOE_Q3 0
#endif
#ifndef NUM_EXPERTS
#define NUM_EXPERTS 256u
#endif
#ifndef ROUTER_ROWS
#define ROUTER_ROWS (NUM_EXPERTS + 1u)
#endif
#ifndef TOP_K
#define TOP_K 8u
#endif
#ifndef NUM_SLOTS
#define NUM_SLOTS (TOP_K + 1u)
#endif
#ifndef EXP_REGS_PER_LANE
#define EXP_REGS_PER_LANE (NUM_EXPERTS / 32u)
#endif
#ifndef MAX_U_B4
#define MAX_U_B4 (4u * TOP_K + 1u)
#endif
#ifndef MAX_U_B6
#define MAX_U_B6 (6u * TOP_K + 1u)
#endif
#ifndef SHARED_SLOTS_PACKED
#define SHARED_SLOTS_PACKED (TOP_K * 0x111111u)
#endif
#ifndef Q36_KV_INT8
#define Q36_KV_INT8 0
#endif
#ifndef Q36_KV_Q4
#define Q36_KV_Q4 0
#endif

inline void q36s_kv_unpack_pair(uchar4 pk, half2 sm, thread float4& v0, thread float4& v1) {
    const float sc = float(sm.x);
    const float mn = float(sm.y);
    v0 = float4(float(pk.x & 0xFu), float(pk.x >> 4), float(pk.y & 0xFu), float(pk.y >> 4)) * sc + mn;
    v1 = float4(float(pk.z & 0xFu), float(pk.z >> 4), float(pk.w & 0xFu), float(pk.w >> 4)) * sc + mn;
}
#ifndef Q36_NE_BITS
#define Q36_NE_BITS 4u
#endif
#ifndef Q36_EXP_BITS
#define Q36_EXP_BITS 4u
#endif
#define Q36_NE_GB   ((Q36_NE_BITS  == 8u) ? 68ul : 36ul)
#define Q36_NE_WS   ((Q36_NE_BITS  == 8u) ? 64u  : 32u)
#define Q36_EXP_GB  ((Q36_EXP_BITS == 8u) ? 68ul : 36ul)
#define Q36_EXP_WS  ((Q36_EXP_BITS == 8u) ? 64u  : 32u)

// ============================================================================
// sinter Speculative Verification Kernels v5 (Config-Driven Qwen3.5/3.6/Next MoE, B = 1..6)
// ============================================================================

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

inline void acc_q8_2rows_b4_h4_tg(
    device const uchar* gp0, device const uchar* gp1,
    threadgroup const half* s_xh, uint g_off, uint B, uint mask,
    thread float (&d0)[4], thread float (&d1)[4]
) {
    d0[0] = 0.0f; d0[1] = 0.0f; d0[2] = 0.0f; d0[3] = 0.0f;
    d1[0] = 0.0f; d1[1] = 0.0f; d1[2] = 0.0f; d1[3] = 0.0f;
    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);
    device const uchar4* q0 = (device const uchar4*)gp0;
    device const uchar4* q1 = (device const uchar4*)gp1;
    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g_off);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        float4 q0v = float4(q0[i]);
        float4 q1v = float4(q1[i]);
        if (b0) { float4 xv = float4(xp0[i]); d0[0] += dot(q0v, xv); d1[0] += dot(q1v, xv); }
        if (b1) { float4 xv = float4(xp1[i]); d0[1] += dot(q0v, xv); d1[1] += dot(q1v, xv); }
        if (b2) { float4 xv = float4(xp2[i]); d0[2] += dot(q0v, xv); d1[2] += dot(q1v, xv); }
        if (b3) { float4 xv = float4(xp3[i]); d0[3] += dot(q0v, xv); d1[3] += dot(q1v, xv); }
    }
}

inline void acc_q8_2rows_b6_h4_tg(
    device const uchar* gp0, device const uchar* gp1,
    threadgroup const half* s_xh, uint g_off, uint B, uint mask,
    thread float (&d0)[6], thread float (&d1)[6]
) {
    d0[0] = 0.0f; d0[1] = 0.0f; d0[2] = 0.0f; d0[3] = 0.0f; d0[4] = 0.0f; d0[5] = 0.0f;
    d1[0] = 0.0f; d1[1] = 0.0f; d1[2] = 0.0f; d1[3] = 0.0f; d1[4] = 0.0f; d1[5] = 0.0f;
    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);
    const bool b4 = (B > 4u) && ((mask & 16u) != 0u);
    const bool b5 = (B > 5u) && ((mask & 32u) != 0u);
    device const uchar4* q0 = (device const uchar4*)gp0;
    device const uchar4* q1 = (device const uchar4*)gp1;
    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g_off);
    threadgroup const half4* xp4 = (threadgroup const half4*)(s_xh + 4u * 2048u + g_off);
    threadgroup const half4* xp5 = (threadgroup const half4*)(s_xh + 5u * 2048u + g_off);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        float4 q0v = float4(q0[i]);
        float4 q1v = float4(q1[i]);
        if (b0) { float4 xv = float4(xp0[i]); d0[0] += dot(q0v, xv); d1[0] += dot(q1v, xv); }
        if (b1) { float4 xv = float4(xp1[i]); d0[1] += dot(q0v, xv); d1[1] += dot(q1v, xv); }
        if (b2) { float4 xv = float4(xp2[i]); d0[2] += dot(q0v, xv); d1[2] += dot(q1v, xv); }
        if (b3) { float4 xv = float4(xp3[i]); d0[3] += dot(q0v, xv); d1[3] += dot(q1v, xv); }
        if (b4) { float4 xv = float4(xp4[i]); d0[4] += dot(q0v, xv); d1[4] += dot(q1v, xv); }
        if (b5) { float4 xv = float4(xp5[i]); d0[5] += dot(q0v, xv); d1[5] += dot(q1v, xv); }
    }
}

inline float acc_q8_group_f4_tg(device const uchar* gp, threadgroup const float4* xp) {
    device const uchar4* q = (device const uchar4*)gp;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) acc += dot(float4(q[i]), xp[i]);
    return acc;
}

#ifndef SINTER_CUSTOM_ROPE
constant float ROPE_INV_FREQ[32] = {
    1.0000000000000000f, 0.6042963902381328f, 0.3651741272548377f, 0.2206734069084590f,
    0.1333521432163324f, 0.0805842187761482f, 0.0486967525165863f, 0.0294272717620928f,
    0.0177827941003892f, 0.0107460782832132f, 0.0064938163157621f, 0.0039241897584845f,
    0.0023713737056617f, 0.0014330125702370f, 0.0008659643233601f, 0.0005232991146815f,
    0.0003162277660168f, 0.0001910952974970f, 0.0001154781984689f, 0.0000697830584860f,
    0.0000421696503429f, 0.0000254829674798f, 0.0000153992652606f, 0.0000093057204093f,
    0.0000056234132519f, 0.0000033982083289f, 0.0000020535250265f, 0.0000012409377608f,
    0.0000007498942093f, 0.0000004531583638f, 0.0000002738419634f, 0.0000001654817100f
};
#endif

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float acc_word_prescaled(uint word, float4 xa, float4 xb) {
    float4 qa = float4(
        float(word & 0x000Fu),
        float(word & 0x00F0u),
        float(word & 0x0F00u),
        float(word & 0xF000u)
    );
    uint hi = word >> 16;
    float4 qb = float4(
        float(hi & 0x000Fu),
        float(hi & 0x00F0u),
        float(hi & 0x0F00u),
        float(hi & 0xF000u)
    );
    return dot(qa, xa) + dot(qb, xb);
}

inline void unpack_q4_word_h4(uint w, thread half4& qa, thread half4& qb) {
    qa = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu));
    uint hi = w >> 16;
    qb = half4(half(hi & 0xFu), half((hi >> 4) & 0xFu), half((hi >> 8) & 0xFu), half((hi >> 12) & 0xFu));
}

// Unpack 8 Q4 words for 2 rows ONCE into native half4 and dot across ALL B tokens (1..4)!
inline void acc_8words_2rows_b4_h4_tg(
    uint4 w0a, uint4 w0b, uint4 w1a, uint4 w1b,
    threadgroup const half* s_xh,
    uint g_off, uint B, uint mask,
    thread float (&d0)[4], thread float (&d1)[4]
) {
    d0[0] = 0.0f; d0[1] = 0.0f; d0[2] = 0.0f; d0[3] = 0.0f;
    d1[0] = 0.0f; d1[1] = 0.0f; d1[2] = 0.0f; d1[3] = 0.0f;

    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g_off);

    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);

    uint ws0[8] = { w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w };
    uint ws1[8] = { w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w };

    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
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
    }
}

// Unpack 8 Q4 words for 2 rows ONCE into native half4 and dot across B=1..6 (full K=2048 in 1 pass!)
inline void acc_8words_2rows_b6_h4_tg(
    uint4 w0a, uint4 w0b, uint4 w1a, uint4 w1b,
    threadgroup const half* s_xh,
    uint g_off, uint B, uint mask,
    thread float (&d0)[6], thread float (&d1)[6]
) {
    d0[0] = 0.0f; d0[1] = 0.0f; d0[2] = 0.0f; d0[3] = 0.0f; d0[4] = 0.0f; d0[5] = 0.0f;
    d1[0] = 0.0f; d1[1] = 0.0f; d1[2] = 0.0f; d1[3] = 0.0f; d1[4] = 0.0f; d1[5] = 0.0f;

    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g_off);
    threadgroup const half4* xp4 = (threadgroup const half4*)(s_xh + 4u * 2048u + g_off);
    threadgroup const half4* xp5 = (threadgroup const half4*)(s_xh + 5u * 2048u + g_off);

    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);
    const bool b4 = (B > 4u) && ((mask & 16u) != 0u);
    const bool b5 = (B > 5u) && ((mask & 32u) != 0u);

    uint ws0[8] = { w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w };
    uint ws1[8] = { w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w };

    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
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
        if (b5) {
            half4 xa = xp5[k0], xb = xp5[k1];
            d0[5] += float(dot(q0a, xa) + dot(q0b, xb));
            d1[5] += float(dot(q1a, xa) + dot(q1b, xb));
        }
    }
}

inline float acc_8words_f4_tg(uint4 wa, uint4 wb, threadgroup const float4* xp) {
    float d = 0.0f;
    d += acc_word_prescaled(wa.x, xp[0],  xp[1]);
    d += acc_word_prescaled(wa.y, xp[2],  xp[3]);
    d += acc_word_prescaled(wa.z, xp[4],  xp[5]);
    d += acc_word_prescaled(wa.w, xp[6],  xp[7]);
    d += acc_word_prescaled(wb.x, xp[8],  xp[9]);
    d += acc_word_prescaled(wb.y, xp[10], xp[11]);
    d += acc_word_prescaled(wb.z, xp[12], xp[13]);
    d += acc_word_prescaled(wb.w, xp[14], xp[15]);
    return d;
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

#if USE_MOE_Q3
constant float4 NIB_POW = float4(1.0f, 16.0f, 256.0f, 4096.0f);

inline half4 unpack_q3_4_h4(uint lo8, uint hi4) {
    return half4(
        half((lo8 & 3u) | ((hi4 & 1u) << 2)),
        half(((lo8 >> 2) & 3u) | ((hi4 & 2u) << 1)),
        half(((lo8 >> 4) & 3u) | (hi4 & 4u)),
        half(((lo8 >> 6) & 3u) | ((hi4 & 8u) >> 1))
    );
}

inline void acc_q3_2rows_b4_h4_tg(
    uint4 glo, uint2 ghi, uint4 ulo, uint2 uhi,
    threadgroup const half* s_xh,
    uint g_off, uint B, uint mask,
    thread float (&gd)[4], thread float (&ud)[4]
) {
    gd[0] = 0.0f; gd[1] = 0.0f; gd[2] = 0.0f; gd[3] = 0.0f;
    ud[0] = 0.0f; ud[1] = 0.0f; ud[2] = 0.0f; ud[3] = 0.0f;

    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g_off);

    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);

    uint glos[4] = { glo.x, glo.y, glo.z, glo.w };
    uint ulos[4] = { ulo.x, ulo.y, ulo.z, ulo.w };
    uint ghis[4] = { ghi.x, ghi.x >> 16, ghi.y, ghi.y >> 16 };
    uint uhis[4] = { uhi.x, uhi.x >> 16, uhi.y, uhi.y >> 16 };

    #pragma unroll
    for (uint q = 0; q < 4u; ++q) {
        uint gl = glos[q], ul = ulos[q], gh = ghis[q], uh = uhis[q];
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            half4 gq = unpack_q3_4_h4(gl >> (s * 8u), gh >> (s * 4u));
            half4 uq = unpack_q3_4_h4(ul >> (s * 8u), uh >> (s * 4u));
            const uint k = q * 4u + s;
            if (b0) { half4 x = xp0[k]; gd[0] += float(dot(gq, x)); ud[0] += float(dot(uq, x)); }
            if (b1) { half4 x = xp1[k]; gd[1] += float(dot(gq, x)); ud[1] += float(dot(uq, x)); }
            if (b2) { half4 x = xp2[k]; gd[2] += float(dot(gq, x)); ud[2] += float(dot(uq, x)); }
            if (b3) { half4 x = xp3[k]; gd[3] += float(dot(gq, x)); ud[3] += float(dot(uq, x)); }
        }
    }
}

inline void acc_q3_2rows_b6_h4_tg(
    uint4 glo, uint2 ghi, uint4 ulo, uint2 uhi,
    threadgroup const half* s_xh,
    uint g_off, uint B, uint mask,
    thread float (&gd)[6], thread float (&ud)[6]
) {
    gd[0] = 0.0f; gd[1] = 0.0f; gd[2] = 0.0f; gd[3] = 0.0f; gd[4] = 0.0f; gd[5] = 0.0f;
    ud[0] = 0.0f; ud[1] = 0.0f; ud[2] = 0.0f; ud[3] = 0.0f; ud[4] = 0.0f; ud[5] = 0.0f;

    threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g_off);
    threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g_off);
    threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g_off);
    threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g_off);
    threadgroup const half4* xp4 = (threadgroup const half4*)(s_xh + 4u * 2048u + g_off);
    threadgroup const half4* xp5 = (threadgroup const half4*)(s_xh + 5u * 2048u + g_off);

    const bool b0 = (mask & 1u) != 0u;
    const bool b1 = (B > 1u) && ((mask & 2u) != 0u);
    const bool b2 = (B > 2u) && ((mask & 4u) != 0u);
    const bool b3 = (B > 3u) && ((mask & 8u) != 0u);
    const bool b4 = (B > 4u) && ((mask & 16u) != 0u);
    const bool b5 = (B > 5u) && ((mask & 32u) != 0u);

    uint glos[4] = { glo.x, glo.y, glo.z, glo.w };
    uint ulos[4] = { ulo.x, ulo.y, ulo.z, ulo.w };
    uint ghis[4] = { ghi.x, ghi.x >> 16, ghi.y, ghi.y >> 16 };
    uint uhis[4] = { uhi.x, uhi.x >> 16, uhi.y, uhi.y >> 16 };

    #pragma unroll
    for (uint q = 0; q < 4u; ++q) {
        uint gl = glos[q], ul = ulos[q], gh = ghis[q], uh = uhis[q];
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            half4 gq = unpack_q3_4_h4(gl >> (s * 8u), gh >> (s * 4u));
            half4 uq = unpack_q3_4_h4(ul >> (s * 8u), uh >> (s * 4u));
            const uint k = q * 4u + s;
            if (b0) { half4 x = xp0[k]; gd[0] += float(dot(gq, x)); ud[0] += float(dot(uq, x)); }
            if (b1) { half4 x = xp1[k]; gd[1] += float(dot(gq, x)); ud[1] += float(dot(uq, x)); }
            if (b2) { half4 x = xp2[k]; gd[2] += float(dot(gq, x)); ud[2] += float(dot(uq, x)); }
            if (b3) { half4 x = xp3[k]; gd[3] += float(dot(gq, x)); ud[3] += float(dot(uq, x)); }
            if (b4) { half4 x = xp4[k]; gd[4] += float(dot(gq, x)); ud[4] += float(dot(uq, x)); }
            if (b5) { half4 x = xp5[k]; gd[5] += float(dot(gq, x)); ud[5] += float(dot(uq, x)); }
        }
    }
}

inline float acc_q3_4_pre(uint lo8, uint hi4, float4 xp) {
    float4 q = float4(
        float((lo8 & 3u) | ((hi4 & 1u) << 2)),
        float(((lo8 >> 2) & 3u) | ((hi4 & 2u) << 1)),
        float(((lo8 >> 4) & 3u) | (hi4 & 4u)),
        float(((lo8 >> 6) & 3u) | ((hi4 & 8u) >> 1))
    );
    return dot(q * NIB_POW, xp);
}

inline float acc_q3_64_f4_tg(uint4 dlo, uint2 dhi, threadgroup const float4* ip) {
    return acc_q3_4_pre(dlo.x,       dhi.x,       ip[0])  + acc_q3_4_pre(dlo.x >> 8,  dhi.x >> 4,  ip[1])
         + acc_q3_4_pre(dlo.x >> 16, dhi.x >> 8,  ip[2])  + acc_q3_4_pre(dlo.x >> 24, dhi.x >> 12, ip[3])
         + acc_q3_4_pre(dlo.y,       dhi.x >> 16, ip[4])  + acc_q3_4_pre(dlo.y >> 8,  dhi.x >> 20, ip[5])
         + acc_q3_4_pre(dlo.y >> 16, dhi.x >> 24, ip[6])  + acc_q3_4_pre(dlo.y >> 24, dhi.x >> 28, ip[7])
         + acc_q3_4_pre(dlo.z,       dhi.y,       ip[8])  + acc_q3_4_pre(dlo.z >> 8,  dhi.y >> 4,  ip[9])
         + acc_q3_4_pre(dlo.z >> 16, dhi.y >> 8,  ip[10]) + acc_q3_4_pre(dlo.z >> 24, dhi.y >> 12, ip[11])
         + acc_q3_4_pre(dlo.w,       dhi.y >> 16, ip[12]) + acc_q3_4_pre(dlo.w >> 8,  dhi.y >> 20, ip[13])
         + acc_q3_4_pre(dlo.w >> 16, dhi.y >> 24, ip[14]) + acc_q3_4_pre(dlo.w >> 24, dhi.y >> 28, ip[15]);
}
#endif

inline float acc_8words_f4_dev(uint4 wa, uint4 wb, device const float4* xp) {
    float d = 0.0f;
    d += acc_word_prescaled(wa.x, xp[0],  xp[1]);
    d += acc_word_prescaled(wa.y, xp[2],  xp[3]);
    d += acc_word_prescaled(wa.z, xp[4],  xp[5]);
    d += acc_word_prescaled(wa.w, xp[6],  xp[7]);
    d += acc_word_prescaled(wb.x, xp[8],  xp[9]);
    d += acc_word_prescaled(wb.y, xp[10], xp[11]);
    d += acc_word_prescaled(wb.z, xp[12], xp[13]);
    d += acc_word_prescaled(wb.w, xp[14], xp[15]);
    return d;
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

struct SpecLayerDesc {
    uint is_linear;
    uint _pad;
    device const bfloat* input_layernorm;
    device const bfloat* post_attention_layernorm;
    device const uchar*  in0_p;
    device const uchar*  in1_p;
    device const uchar*  in2_p;
    device const uchar*  in3_p;
    device const bfloat* aux0;
    device const bfloat* aux1;
    device const bfloat* aux2;
    device const bfloat* aux3;
    device float*        state0;
    device float*        state1;
    device float*        state0_alt;
    device float*        state1_alt;
    device float*        replay_qkv;
    device float*        replay_ab;
    device const uchar*  out_p;
    device const uchar*  router_p;
    device const uchar*  sw_gate_up_p;
    device const uchar*  sw_down_p;
    device const uchar*  sh_gate_up_p;
    device const uchar*  sh_down_p;
};

struct SpecScratchDesc {
    device const uint*                token_ids;     // [5]
    device coherent(device) float*    hidden;        // [5, 2048]
    device coherent(device) half*     x_norm_half;   // [5, 2048] half (20 KB -> fast bulk copy!)
    device coherent(device) float*    x_gsum;        // [5, 32]
    device coherent(device) float*    qkv;           // [5, 8192]
    device coherent(device) float*    z;             // [5, 4096]
    device coherent(device) float*    a_in;          // [5, 32]
    device coherent(device) float*    b_in;          // [5, 32]
    device coherent(device) float*    k_tmp;         // [5, 512]
    device coherent(device) float*    v_tmp;         // [5, 512]
    device coherent(device) float*    q_rope;        // [5, 4096]
    device coherent(device) half*     attn_half;     // [5, 4096]
    device coherent(device) float*    attn_gsum;     // [5, 64]
    device coherent(device) float*    router_logits; // [5, 256]
    device coherent(device) float*    shared_logit;  // [5]
    device coherent(device) float*    top_weights;   // [5, 9]
    device coherent(device) uint*     exp_meta;      // [100]: id[33], mask[33], slots[33], num_u[1]
    device coherent(device) half*     inter_half;    // [5, 9, 512]
    device coherent(device) float*    down_tmp;      // [5, 9, 2048]
    device coherent(device) float*    final_scaled;  // [5, 2048]
    device coherent(device) float*    final_gsum;    // [5, 32]
    device const uchar*               embed_p;
    device const bfloat*              final_norm_w;
};

struct SpecRunArgs {
    uint B;
    uint start_pos;
    uint max_seq;
    uint num_layers;
    float eps;
    uint stage_mask; // bit 0=A, 1=B, 2=C, 3=D, 4=E, 5=F, 6=G, 7=H (0xFF=all)
    uint tree_mode;  // 0=linear chain, 1=root-split [0->{1->2,3}], 2=depth1-split [0->1->{2,3}]
    uint moe_budget; // 0 = 100% lossless exact; >0 = max unique switch experts kept per layer (>=8, token 0 exact!)
};

// ============================================================================
// 1. Persistent 40-Layer Speculative Verification Megakernel v4 (B = 1..5)
//    ALL inner matvec loops (A, C, D, F, G) read 100% from zero-latency TG SRAM!
// ============================================================================
struct Qwen36MultiSlotMeta {
    ulong state0[4];   // conv_state (linear) or k_cache (full attn)
    ulong state1[4];   // rec_state  (linear) or v_cache (full attn)
    uint  slot_pos[4]; // current position for each active sequence b=0..B-1
};

template<bool IS_TREE, bool USE_BUDGET, bool MULTI_SLOT = false>
kernel void qwen36_persistent_verify_tpl(
    device const SpecLayerDesc*          layers [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr [[buffer(1)]],
    device coherent(device) GridBarrier* bar    [[buffer(2)]],
    constant SpecRunArgs&                args       [[buffer(3)]],
    device const Qwen36MultiSlotMeta*    slot_metas [[buffer(4)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                [[threadgroups_per_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint sg                                     [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]]
) {
    // 18.8 KB TG SRAM (keeps 2 TGs/core on Apple9!)
    threadgroup half  s_xh[4 * 2048];   // 16 KB (reused as Stage B float scratch & Stage G pre-scaled float4 s_inter!)
    threadgroup float s_probs[256];     // 1 KB
    threadgroup float s_gsum[4 * 64];   // 1 KB
    threadgroup float s_aux[32];        // 128 B
    threadgroup float s_scalar;
    threadgroup uint  s_exp_id[MAX_U_B4];
    threadgroup uint  s_exp_mask[MAX_U_B4];
    threadgroup uint  s_exp_slots[MAX_U_B4];
    threadgroup uint  s_num_u;

    const SpecScratchDesc sc = *sc_ptr;
    const uint B = args.B;
    const uint global_sg = tgid * 8u + sg;
    const uint total_sgs = num_tgs * 8u;
    const uint half_grid = num_tgs >> 1;
    uint expected_epoch = 1u;

    // 0. Batched Packed Embed + Layer 0 input_layernorm (ONLY tgid < B!) -> hidden & x_norm_half!
    if (tgid < B) {
        const uint b = tgid;
        const ulong tok = (ulong)sc.token_ids[b];
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const uchar* ep = sc.embed_p + tok * (32ul * Q36_NE_GB);
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x);
        const float bv = float(sb.y);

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
        device coherent(device) float4* hp = (device coherent(device) float4*)(sc.hidden + (ulong)b * 2048u + off);
        hp[0] = v0; hp[1] = v1;

        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const bfloat4* wp = (device const bfloat4*)(layers[0].input_layernorm + off);
        half4 h0 = half4(v0 * s_scalar * float4(wp[0]));
        half4 h1 = half4(v1 * s_scalar * float4(wp[1]));
        device coherent(device) half4* np = (device coherent(device) half4*)(sc.x_norm_half + (ulong)b * 2048u + off);
        np[0] = h0; np[1] = h1;

        float4 s4 = float4(h0) + float4(h1);
        float gpart = (s4.x + s4.y) + (s4.z + s4.w);
        gpart += simd_shuffle_xor(gpart, 1);
        gpart += simd_shuffle_xor(gpart, 2);
        gpart += simd_shuffle_xor(gpart, 4);
        if (sub == 0u) sc.x_gsum[b * 32u + g] = gpart;
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    for (uint layer = 0; layer < args.num_layers; ++layer) {
        device const SpecLayerDesc& L = layers[layer];

        // --------------------------------------------------------------------
        // STAGE A: Bulk copy x_norm_half -> s_xh (20 KB) + 2-row/SG in_proj!
        // --------------------------------------------------------------------
        if (args.stage_mask & 1u) {
        {
            for (uint b = 0; b < B; ++b) {
                device const coherent(device) half4* src = (device const coherent(device) half4*)(sc.x_norm_half + (ulong)b * 2048u);
                threadgroup half4* dst = (threadgroup half4*)(s_xh + b * 2048u);
                dst[tid]        = src[tid];
                dst[tid + 256u] = src[tid + 256u];
                if (tid < 32u) s_gsum[b * 32u + tid] = sc.x_gsum[b * 32u + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint g = lane;
            const uint w_off = 128u + g * 32u;
            const uint total_pairs = L.is_linear ? 6176u : 4608u;
            for (uint pair = global_sg; pair < total_pairs; pair += total_sgs) {
                const uint flat = pair * 2u;
                device const uchar* p_base;
                device coherent(device) float* y_ptr;
                uint row0;
                uint y_stride;

                if (L.is_linear) {
                    if (flat < 8192u) {
                        p_base = L.in0_p; y_ptr = sc.qkv; row0 = flat; y_stride = 8192u;
                    } else if (flat < 12288u) {
                        p_base = L.in1_p; y_ptr = sc.z; row0 = flat - 8192u; y_stride = 4096u;
                    } else if (flat < 12320u) {
                        p_base = L.in2_p; y_ptr = sc.a_in; row0 = flat - 12288u; y_stride = 32u;
                    } else {
                        p_base = L.in3_p; y_ptr = sc.b_in; row0 = flat - 12320u; y_stride = 32u;
                    }
                } else {
                    if (flat < 8192u) {
                        p_base = L.in0_p; y_ptr = sc.qkv; row0 = flat; y_stride = 8192u;
                    } else if (flat < 8704u) {
                        p_base = L.in1_p; y_ptr = sc.k_tmp; row0 = flat - 8192u; y_stride = 512u;
                    } else {
                        p_base = L.in2_p; y_ptr = sc.v_tmp; row0 = flat - 8704u; y_stride = 512u;
                    }
                }

                device const uchar* p0 = p_base + (ulong)row0 * (32ul * Q36_NE_GB);
                device const uchar* p1 = p0 + (32ul * Q36_NE_GB);
                bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                float d0[4], d1[4];
#if Q36_NE_BITS == 8u
                acc_q8_2rows_b4_h4_tg(p0 + 128u + g * 64u, p1 + 128u + g * 64u, s_xh, g * 64u, B, 0xFu, d0, d1);
#else
                uint4 w0a = *(device const uint4*)(p0 + w_off);
                uint4 w1a = *(device const uint4*)(p1 + w_off);
                uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                acc_8words_2rows_b4_h4_tg(w0a, w0b, w1a, w1b, s_xh, g * 64u, B, 0xFu, d0, d1);
#endif
                for (uint b = 0; b < B; ++b) {
                    const float sum_x = s_gsum[b * 32u + g];
                    float o0 = simd_sum(fma(sc0, d0[b], bi0 * sum_x));
                    float o1 = simd_sum(fma(sc1, d1[b], bi1 * sum_x));
                    if (lane == 0u) {
                        const ulong yoff = (ulong)b * y_stride + row0;
                        y_ptr[yoff]      = o0;
                        y_ptr[yoff + 1u] = o1;
                    }
                }
            }
        }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE B: Dual-Die DeltaNet (zero-copy rollback -> *_alt + replay)
        //          OR Causal Full GQA Attention -> attn_half[B, 4096] + attn_gsum[B, 64]
        // --------------------------------------------------------------------
        if (L.is_linear) {
            if (args.stage_mask & 2u) {
            if constexpr (MULTI_SLOT) {
                const Qwen36MultiSlotMeta M = slot_metas[layer];
                threadgroup float* s_flt = (threadgroup float*)s_xh;
                threadgroup float* q_s   = s_flt;          // [128]
                threadgroup float* k_s   = s_flt + 128;    // [128]
                threadgroup float* v_s   = s_flt + 256;    // [128]
                threadgroup float* out_s = s_flt + 384;    // [128]

                for (uint work = tgid; work < B * 32u; work += num_tgs) {
                    const uint b = work >> 5;
                    const uint hv = work & 31u;
                    const uint hk = hv >> 1;
                    const uint pos = M.slot_pos[b];
                    device coherent(device) float* conv_state = (device coherent(device) float*)M.state0[b];
                    device coherent(device) float* rec_state  = (device coherent(device) float*)M.state1[b];

                    if (tid < 128u) {
                        const uint q_idx = hk * 128u + tid;
                        const uint k_idx = 2048u + hk * 128u + tid;
                        const uint v_idx = 4096u + hv * 128u + tid;
                        const uint s0 = pos & 3u, s1 = (pos + 1u) & 3u, s2 = (pos + 2u) & 3u, sw = (pos + 3u) & 3u;

                        device coherent(device) float* q_hist = conv_state + q_idx * 4u;
                        device const bfloat* qw = L.aux0 + q_idx * 4u;
                        float q_new = sc.qkv[(ulong)b * 8192u + q_idx];
                        q_s[tid] = silu_f(fma(q_hist[s0], float(qw[0]), fma(q_hist[s1], float(qw[1]), fma(q_hist[s2], float(qw[2]), q_new * float(qw[3])))));
                        if ((hv & 1u) == 0u) q_hist[sw] = q_new;

                        device coherent(device) float* k_hist = conv_state + k_idx * 4u;
                        device const bfloat* kw = L.aux0 + k_idx * 4u;
                        float k_new = sc.qkv[(ulong)b * 8192u + k_idx];
                        k_s[tid] = silu_f(fma(k_hist[s0], float(kw[0]), fma(k_hist[s1], float(kw[1]), fma(k_hist[s2], float(kw[2]), k_new * float(kw[3])))));
                        if ((hv & 1u) == 0u) k_hist[sw] = k_new;

                        device coherent(device) float* v_hist = conv_state + v_idx * 4u;
                        device const bfloat* vw = L.aux0 + v_idx * 4u;
                        float v_new = sc.qkv[(ulong)b * 8192u + v_idx];
                        v_s[tid] = silu_f(fma(v_hist[s0], float(vw[0]), fma(v_hist[s1], float(vw[1]), fma(v_hist[s2], float(vw[2]), v_new * float(vw[3])))));
                        v_hist[sw] = v_new;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sg < 4u) {
                        float qv = q_s[tid], kv = k_s[tid];
                        float qsq = simd_sum(qv * qv);
                        float ksq = simd_sum(kv * kv);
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

                    const float a_val = sc.a_in[b * 32u + hv];
                    const float b_val = sc.b_in[b * 32u + hv];
                    const float g = exp(-exp(float(L.aux1[hv])) * softplus_f(a_val + float(L.aux2[hv])));
                    const float beta = sigmoid_f(b_val);
                    const float4 q4 = ((threadgroup const float4*)q_s)[lane];
                    const float4 k4 = ((threadgroup const float4*)k_s)[lane];

                    device coherent(device) float4* S_head = (device coherent(device) float4*)(rec_state + (ulong)hv * (128u * 128u));
                    for (uint blk = 0u; blk < 8u; ++blk) {
                        const uint dv0 = blk * 16u + sg;
                        const uint dv1 = blk * 16u + 8u + sg;
                        float4 sv0 = S_head[dv0 * 32u + lane] * g;
                        sv0 = fma(k4, float4((v_s[dv0] - simd_sum(dot(sv0, k4))) * beta), sv0);
                        float o0 = simd_sum(dot(sv0, q4));
                        S_head[dv0 * 32u + lane] = sv0;

                        float4 sv1 = S_head[dv1 * 32u + lane] * g;
                        sv1 = fma(k4, float4((v_s[dv1] - simd_sum(dot(sv1, k4))) * beta), sv1);
                        float o1 = simd_sum(dot(sv1, q4));
                        S_head[dv1 * 32u + lane] = sv1;

                        if (lane == 0u) { out_s[dv0] = o0; out_s[dv1] = o1; }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const float nw_tid = (tid < 128u) ? float(L.aux3[tid]) : 0.0f;
                    if (sg < 4u) {
                        float ov = out_s[tid];
                        float sg_sq = simd_sum(ov * ov);
                        if (lane == 0u) s_aux[sg] = sg_sq;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        float tot = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                        s_scalar = rsqrt(tot / 128.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 4u) {
                        const ulong idx = (ulong)b * 4096u + hv * 128u + tid;
                        half hv_out = half(out_s[tid] * s_scalar * nw_tid * silu_f(sc.z[idx]));
                        sc.attn_half[idx] = hv_out;
                        float s32 = simd_sum(float(hv_out));
                        if (lane == 0u) s_aux[4u + sg] = s32;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 2u) {
                        sc.attn_gsum[b * 64u + hv * 2u + tid] = s_aux[4u + tid * 2u] + s_aux[4u + tid * 2u + 1u];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
            const uint hv_start = (num_tgs >= 32u)
                ? ((tgid < 16u) ? tgid : ((tgid >= half_grid && tgid < half_grid + 16u) ? (16u + (tgid - half_grid)) : 32u))
                : tgid;
            const uint hv_step = (num_tgs >= 32u) ? 32u : num_tgs;
            for (uint hv = hv_start; hv < 32u; hv += hv_step) {
                const uint hk = hv >> 1;

                threadgroup float* s_flt  = (threadgroup float*)s_xh;
                threadgroup float* q_s    = s_flt;          // [4, 128] = 512
                threadgroup float* k_s    = s_flt + 512;    // [4, 128] = 512
                threadgroup float* v_s    = s_flt + 1024;   // [4, 128] = 512
                threadgroup float* out_s  = s_flt + 1536;   // [4, 128] = 512
                threadgroup float* g_s    = s_flt + 2048;   // [4]
                threadgroup float* beta_s = s_flt + 2056;   // [4]

                if (tid < 128u) {
                    const uint q_idx = hk * 128u + tid;
                    const uint k_idx = 2048u + hk * 128u + tid;
                    const uint v_idx = 4096u + hv * 128u + tid;

                    device const float* q_hist = L.state0 + q_idx * 4u;
                    device const bfloat* qw = L.aux0 + q_idx * 4u;
                    float qh0 = q_hist[args.start_pos & 3u];
                    float qh1 = q_hist[(args.start_pos + 1u) & 3u];
                    float qh2 = q_hist[(args.start_pos + 2u) & 3u];
                    float q_ring[4] = { q_hist[0], q_hist[1], q_hist[2], q_hist[3] };

                    device const float* k_hist = L.state0 + k_idx * 4u;
                    device const bfloat* kw = L.aux0 + k_idx * 4u;
                    float kh0 = k_hist[args.start_pos & 3u];
                    float kh1 = k_hist[(args.start_pos + 1u) & 3u];
                    float kh2 = k_hist[(args.start_pos + 2u) & 3u];
                    float k_ring[4] = { k_hist[0], k_hist[1], k_hist[2], k_hist[3] };

                    device const float* v_hist = L.state0 + v_idx * 4u;
                    device const bfloat* vw = L.aux0 + v_idx * 4u;
                    float vh0 = v_hist[args.start_pos & 3u];
                    float vh1 = v_hist[(args.start_pos + 1u) & 3u];
                    float vh2 = v_hist[(args.start_pos + 2u) & 3u];
                    float v_ring[4] = { v_hist[0], v_hist[1], v_hist[2], v_hist[3] };

                    for (uint b = 0; b < B; ++b) {
                        if constexpr (IS_TREE) {
                            if (b == 3u && args.tree_mode != 0u) {
                                if (args.tree_mode == 1u) {
                                    qh0 = q_hist[(args.start_pos + 1u) & 3u]; qh1 = q_hist[(args.start_pos + 2u) & 3u]; qh2 = sc.qkv[q_idx];
                                    kh0 = k_hist[(args.start_pos + 1u) & 3u]; kh1 = k_hist[(args.start_pos + 2u) & 3u]; kh2 = sc.qkv[k_idx];
                                    vh0 = v_hist[(args.start_pos + 1u) & 3u]; vh1 = v_hist[(args.start_pos + 2u) & 3u]; vh2 = sc.qkv[v_idx];
                                } else {
                                    qh0 = q_hist[(args.start_pos + 2u) & 3u]; qh1 = sc.qkv[q_idx]; qh2 = sc.qkv[8192u + q_idx];
                                    kh0 = k_hist[(args.start_pos + 2u) & 3u]; kh1 = sc.qkv[k_idx]; kh2 = sc.qkv[8192u + k_idx];
                                    vh0 = v_hist[(args.start_pos + 2u) & 3u]; vh1 = sc.qkv[v_idx]; vh2 = sc.qkv[8192u + v_idx];
                                }
                            }
                        }
                        const uint sw = (args.start_pos + b + 3u) & 3u;
                        float q_new = sc.qkv[(ulong)b * 8192u + q_idx];
                        q_s[b * 128u + tid] = silu_f(fma(qh0, float(qw[0]), fma(qh1, float(qw[1]), fma(qh2, float(qw[2]), q_new * float(qw[3])))));
                        qh0 = qh1; qh1 = qh2; qh2 = q_new;
                        if (sw == 0u) q_ring[0] = q_new; else if (sw == 1u) q_ring[1] = q_new; else if (sw == 2u) q_ring[2] = q_new; else q_ring[3] = q_new;

                        float k_new = sc.qkv[(ulong)b * 8192u + k_idx];
                        k_s[b * 128u + tid] = silu_f(fma(kh0, float(kw[0]), fma(kh1, float(kw[1]), fma(kh2, float(kw[2]), k_new * float(kw[3])))));
                        kh0 = kh1; kh1 = kh2; kh2 = k_new;
                        if (sw == 0u) k_ring[0] = k_new; else if (sw == 1u) k_ring[1] = k_new; else if (sw == 2u) k_ring[2] = k_new; else k_ring[3] = k_new;

                        float v_new = sc.qkv[(ulong)b * 8192u + v_idx];
                        v_s[b * 128u + tid] = silu_f(fma(vh0, float(vw[0]), fma(vh1, float(vw[1]), fma(vh2, float(vw[2]), v_new * float(vw[3])))));
                        vh0 = vh1; vh1 = vh2; vh2 = v_new;
                        if (sw == 0u) v_ring[0] = v_new; else if (sw == 1u) v_ring[1] = v_new; else if (sw == 2u) v_ring[2] = v_new; else v_ring[3] = v_new;

                        if ((hv & 1u) == 0u) {
                            L.replay_qkv[(ulong)b * 8192u + q_idx] = q_new;
                            L.replay_qkv[(ulong)b * 8192u + k_idx] = k_new;
                        }
                        L.replay_qkv[(ulong)b * 8192u + v_idx] = v_new;
                    }
                    if ((hv & 1u) == 0u) {
                        device float* q_alt = L.state0_alt + q_idx * 4u;
                        device float* k_alt = L.state0_alt + k_idx * 4u;
                        q_alt[0] = q_ring[0]; q_alt[1] = q_ring[1]; q_alt[2] = q_ring[2]; q_alt[3] = q_ring[3];
                        k_alt[0] = k_ring[0]; k_alt[1] = k_ring[1]; k_alt[2] = k_ring[2]; k_alt[3] = k_ring[3];
                    }
                    device float* v_alt = L.state0_alt + v_idx * 4u;
                    v_alt[0] = v_ring[0]; v_alt[1] = v_ring[1]; v_alt[2] = v_ring[2]; v_alt[3] = v_ring[3];
                }
                if (tid < B) {
                    const float a_val = sc.a_in[tid * 32u + hv];
                    const float b_val = sc.b_in[tid * 32u + hv];
                    L.replay_ab[tid * 64u + hv]       = a_val;
                    L.replay_ab[tid * 64u + 32u + hv] = b_val;
                    g_s[tid]    = exp(-exp(float(L.aux1[hv])) * softplus_f(a_val + float(L.aux2[hv])));
                    beta_s[tid] = sigmoid_f(b_val);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint b = 0; b < B; ++b) {
                    if (sg < 4u) {
                        float qv = q_s[b * 128u + tid];
                        float kv = k_s[b * 128u + tid];
                        float qsq = simd_sum(qv * qv);
                        float ksq = simd_sum(kv * kv);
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
                        q_s[b * 128u + tid] *= s_aux[0];
                        k_s[b * 128u + tid] *= s_aux[1];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                device const float4* S_src = (device const float4*)(L.state1     + (ulong)hv * (128u * 128u));
                device float4*       S_dst = (device float4*)      (L.state1_alt + (ulong)hv * (128u * 128u));

                for (uint blk = 0; blk < 8u; ++blk) {
                    const uint dv0 = blk * 16u + sg;
                    const uint dv1 = blk * 16u + 8u + sg;
                    float4 sv0 = S_src[dv0 * 32u + lane];
                    float4 sv1 = S_src[dv1 * 32u + lane];
                    float4 sv0_br, sv1_br;
                    if constexpr (IS_TREE) {
                        sv0_br = sv0;
                        sv1_br = sv1;
                    }

                    for (uint b = 0; b < B; ++b) {
                        if constexpr (IS_TREE) {
                            if (b == 3u && args.tree_mode != 0u) {
                                sv0 = sv0_br;
                                sv1 = sv1_br;
                            }
                        }
                        const float g = g_s[b];
                        const float beta = beta_s[b];
                        const float4 q4 = ((threadgroup const float4*)(q_s + b * 128u))[lane];
                        const float4 k4 = ((threadgroup const float4*)(k_s + b * 128u))[lane];

                        sv0 *= g; sv0 = fma(k4, float4((v_s[b * 128u + dv0] - simd_sum(dot(sv0, k4))) * beta), sv0);
                        float o0 = simd_sum(dot(sv0, q4));
                        sv1 *= g; sv1 = fma(k4, float4((v_s[b * 128u + dv1] - simd_sum(dot(sv1, k4))) * beta), sv1);
                        float o1 = simd_sum(dot(sv1, q4));

                        if (lane == 0u) {
                            out_s[b * 128u + dv0] = o0;
                            out_s[b * 128u + dv1] = o1;
                        }
                        if constexpr (IS_TREE) {
                            if ((args.tree_mode == 1u && b == 0u) || (args.tree_mode == 2u && b == 1u)) {
                                sv0_br = sv0;
                                sv1_br = sv1;
                            }
                        }
                    }
                    S_dst[dv0 * 32u + lane] = sv0;
                    S_dst[dv1 * 32u + lane] = sv1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float nw_tid = (tid < 128u) ? float(L.aux3[tid]) : 0.0f;
                for (uint b = 0; b < B; ++b) {
                    if (sg < 4u) {
                        float ov = out_s[b * 128u + tid];
                        float sg_sq = simd_sum(ov * ov);
                        if (lane == 0u) s_aux[sg] = sg_sq;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        float tot = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                        s_scalar = rsqrt(tot / 128.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 4u) {
                        const ulong idx = (ulong)b * 4096u + hv * 128u + tid;
                        half hv_out = half(out_s[b * 128u + tid] * s_scalar * nw_tid * silu_f(sc.z[idx]));
                        sc.attn_half[idx] = hv_out;
                        float s32 = simd_sum(float(hv_out));
                        if (lane == 0u) s_aux[4u + sg] = s32;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 2u) {
                        sc.attn_gsum[b * 64u + hv * 2u + tid] = s_aux[4u + tid * 2u] + s_aux[4u + tid * 2u + 1u];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        } else {
            device coherent(device) half* k_cache_0 = (device coherent(device) half*)L.state0;
            device coherent(device) half* v_cache_0 = (device coherent(device) half*)L.state1;
            threadgroup float* s_flt = (threadgroup float*)s_xh;

            if (args.stage_mask & 2u) for (uint work = tgid; work < 18u * B; work += num_tgs) {
                const uint b = work / 18u;
                const uint head_id = work - b * 18u;
                const bool is_q = (head_id < 16u);
                const uint h = is_q ? head_id : (head_id - 16u);
                const uint depth = IS_TREE
                    ? ((b == 3u && args.tree_mode == 1u) ? 1u : ((b == 3u && args.tree_mode == 2u) ? 2u : b))
                    : b;
                const uint rope_pos  = MULTI_SLOT ? slot_metas[layer].slot_pos[b] : (args.start_pos + depth);
                const uint cache_pos = MULTI_SLOT ? slot_metas[layer].slot_pos[b] : (args.start_pos + b);
                device coherent(device) half* k_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state0[b] : k_cache_0;
                device coherent(device) half* v_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state1[b] : v_cache_0;

                float v = is_q ? sc.qkv[(ulong)b * 8192u + h * 512u + tid] : sc.k_tmp[(ulong)b * 512u + h * 256u + tid];
                float s_sq = simd_sum(v * v);
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_scalar = rsqrt(tot / 256.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float nw = is_q ? float(L.aux0[tid]) : float(L.aux1[tid]);
                s_flt[tid] = v * s_scalar * nw;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float out_v = s_flt[tid];
                if (tid < 32u) {
                    float ang = float(rope_pos) * ROPE_INV_FREQ[tid];
                    out_v = s_flt[tid] * cos(ang) - s_flt[tid + 32u] * sin(ang);
                } else if (tid < 64u) {
                    uint idx = tid - 32u;
                    float ang = float(rope_pos) * ROPE_INV_FREQ[idx];
                    out_v = s_flt[tid] * cos(ang) + s_flt[idx] * sin(ang);
                }
                if (is_q) {
                    sc.q_rope[(ulong)b * 4096u + h * 256u + tid] = out_v;
                } else {
                    const ulong coff = ((ulong)h * (ulong)args.max_seq + (ulong)cache_pos) * 256u + (ulong)tid;
#if Q36_KV_Q4
                    float vv = sc.v_tmp[(ulong)b * 512u + h * 256u + tid];
                    float k_min = clamp(simd_min(out_v), -65000.0f, 65000.0f);
                    float k_max = clamp(simd_max(out_v), -65000.0f, 65000.0f);
                    float v_min = clamp(simd_min(vv), -65000.0f, 65000.0f);
                    float v_max = clamp(simd_max(vv), -65000.0f, 65000.0f);
                    half k_sc_h = half((k_max - k_min > 1e-12f) ? ((k_max - k_min) * (1.0f / 15.0f)) : 0.0f);
                    half k_mn_h = half(k_min);
                    half v_sc_h = half((v_max - v_min > 1e-12f) ? ((v_max - v_min) * (1.0f / 15.0f)) : 0.0f);
                    half v_mn_h = half(v_min);
                    float k_inv = (float(k_sc_h) > 1e-12f) ? (1.0f / float(k_sc_h)) : 0.0f;
                    float v_inv = (float(v_sc_h) > 1e-12f) ? (1.0f / float(v_sc_h)) : 0.0f;
                    uint k_q = (uint)rint(clamp((out_v - float(k_mn_h)) * k_inv, 0.0f, 15.0f));
                    uint v_q = (uint)rint(clamp((vv - float(v_mn_h)) * v_inv, 0.0f, 15.0f));
                    uint k_q_hi = simd_shuffle_xor(k_q, 1u);
                    uint v_q_hi = simd_shuffle_xor(v_q, 1u);
                    if ((tid & 1u) == 0u) {
                        const ulong boff = ((ulong)h * (ulong)args.max_seq + (ulong)cache_pos) * 128ul + (ulong)(tid >> 1);
                        ((device coherent(device) uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                        ((device coherent(device) uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
                    }
                    if (lane == 0u) {
                        const ulong sc_base = 2ul * (ulong)args.max_seq * 128ul;
                        const ulong soff = ((ulong)h * (ulong)args.max_seq + (ulong)cache_pos) * 8ul + (ulong)sg;
                        ((device coherent(device) half2*)((device coherent(device) uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                        ((device coherent(device) half2*)((device coherent(device) uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
                    }
#elif Q36_KV_INT8
                    float vv = sc.v_tmp[(ulong)b * 512u + h * 256u + tid];
                    float k_am = simd_max(fabs(out_v));
                    if (lane == 0u) s_aux[sg] = k_am;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_scalar = km;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float k_max = s_scalar;
                    float v_am = simd_max(fabs(vv));
                    if (lane == 0u) s_aux[sg] = v_am;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float vm = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_scalar = vm;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float v_max = s_scalar;
                    float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                    float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                    ((device coherent(device) char*)k_cache)[coff] = (char)rint(clamp(out_v * k_inv, -127.0f, 127.0f));
                    ((device coherent(device) char*)v_cache)[coff] = (char)rint(clamp(vv * v_inv, -127.0f, 127.0f));
                    if (tid == 0u) {
                        const ulong sc_base = 2ul * (ulong)args.max_seq * 256ul;
                        const ulong soff = (ulong)h * (ulong)args.max_seq + (ulong)cache_pos;
                        ((device coherent(device) float*)((device coherent(device) uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
                        ((device coherent(device) float*)((device coherent(device) uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
                    }
#else
                    k_cache[coff] = half(out_v);
                    v_cache[coff] = half(sc.v_tmp[(ulong)b * 512u + h * 256u + tid]);
#endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            if (args.stage_mask & 2u) for (uint work = tgid; work < 16u * B; work += num_tgs) {
                const uint b = work >> 4;
                const uint hq = work & 15u;
                const uint hkv = hq >> 3;
                const float scale = 0.0625f;
                const uint seq_len = MULTI_SLOT ? (slot_metas[layer].slot_pos[b] + 1u) : (args.start_pos + b + 1u);
                device coherent(device) half* k_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state0[b] : k_cache_0;
                device coherent(device) half* v_cache = MULTI_SLOT ? (device coherent(device) half*)slot_metas[layer].state1[b] : v_cache_0;

                device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.q_rope + (ulong)b * 4096u + hq * 256u + lane * 8u);
                const float4 q0 = qp[0], q1 = qp[1];

                float m_local = -INFINITY;
                float l_local = 0.0f;
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                const ulong kv_base = (ulong)hkv * (ulong)args.max_seq * 256u;
#if Q36_KV_Q4
                const ulong kv_sc_base = 2ul * (ulong)args.max_seq * 128ul;
                device const coherent(device) half2* k_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)k_cache + kv_sc_base);
                device const coherent(device) half2* v_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)v_cache + kv_sc_base);
#elif Q36_KV_INT8
                const ulong kv_sc_base = 2ul * (ulong)args.max_seq * 256ul;
                device const coherent(device) float* k_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)k_cache + kv_sc_base);
                device const coherent(device) float* v_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)v_cache + kv_sc_base);
#endif

                for (uint t = sg; t < seq_len; t += 8u) {
                    if constexpr (IS_TREE) {
                        if (b == 3u && t > args.start_pos && t < args.start_pos + 3u) {
                            if (args.tree_mode == 1u || (args.tree_mode == 2u && t == args.start_pos + 2u)) continue;
                        }
                    }
                    const ulong toff = kv_base + (ulong)t * 256u + (ulong)(lane * 8u);
#if Q36_KV_Q4
                    const ulong voff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 32ul + (ulong)lane;
                    const ulong soff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 8ul + (ulong)(lane >> 2);
                    uchar4 kpk = ((device const coherent(device) uchar4*)k_cache)[voff];
                    uchar4 vpk = ((device const coherent(device) uchar4*)v_cache)[voff];
                    float4 k0, k1, v0, v1;
                    q36s_kv_unpack_pair(kpk, k_scales[soff], k0, k1);
                    q36s_kv_unpack_pair(vpk, v_scales[soff], v0, v1);
                    float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
                    float m_new = max(m_local, score);
                    float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                    float p = exp(score - m_new);
                    l_local = l_local * alpha + p;
                    a0 = a0 * alpha + v0 * p;
                    a1 = a1 * alpha + v1 * p;
                    m_local = m_new;
#elif Q36_KV_INT8
                    device const coherent(device) char4* kp = (device const coherent(device) char4*)((device const coherent(device) char*)k_cache + toff);
                    device const coherent(device) char4* vp = (device const coherent(device) char4*)((device const coherent(device) char*)v_cache + toff);
                    const ulong soff = (ulong)hkv * (ulong)args.max_seq + (ulong)t;
                    float score = simd_sum(dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]))) * (scale * k_scales[soff]);
                    float m_new = max(m_local, score);
                    float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                    float p = exp(score - m_new);
                    l_local = l_local * alpha + p;
                    float pv = p * v_scales[soff];
                    a0 = a0 * alpha + float4(vp[0]) * pv;
                    a1 = a1 * alpha + float4(vp[1]) * pv;
                    m_local = m_new;
#else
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
#endif
                }
                if (lane == 0u) { s_aux[sg] = m_local; s_aux[8u + sg] = l_local; }
                ((threadgroup float4*)(s_flt + sg * 256u + lane * 8u))[0] = a0;
                ((threadgroup float4*)(s_flt + sg * 256u + lane * 8u))[1] = a1;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float m_global = -INFINITY;
                #pragma unroll
                for (uint s = 0; s < 8u; ++s) { if (s_aux[8u + s] > 0.0f) m_global = max(m_global, s_aux[s]); }
                float l_global = 0.0f, val_sum = 0.0f;
                #pragma unroll
                for (uint s = 0; s < 8u; ++s) {
                    if (s_aux[8u + s] > 0.0f) {
                        float w = exp(s_aux[s] - m_global);
                        l_global += s_aux[8u + s] * w;
                        val_sum += s_flt[s * 256u + tid] * w;
                    }
                }
                const ulong a_idx = (ulong)b * 4096u + hq * 256u + tid;
                half hv_out = half((val_sum / l_global) * sigmoid_f(sc.qkv[(ulong)b * 8192u + hq * 512u + 256u + tid]));
                sc.attn_half[a_idx] = hv_out;
                float s32 = simd_sum(float(hv_out));
                if (lane == 0u) s_aux[16u + sg] = s32;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 4u) sc.attn_gsum[b * 64u + hq * 4u + tid] = s_aux[16u + tid * 2u] + s_aux[16u + tid * 2u + 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        // --------------------------------------------------------------------
        // STAGE C: 2-pass 2-row/SG out_proj reading 100% from TG SRAM s_xh!
        // --------------------------------------------------------------------
        if (args.stage_mask & 4u) for (uint half_k = 0; half_k < 2u; ++half_k) {
            for (uint b = 0; b < B; ++b) {
                device const coherent(device) half4* src = (device const coherent(device) half4*)(sc.attn_half + (ulong)b * 4096u + half_k * 2048u);
                threadgroup half4* dst = (threadgroup half4*)(s_xh + b * 2048u);
                dst[tid]        = src[tid];
                dst[tid + 256u] = src[tid + 256u];
                if (tid < 32u) s_gsum[b * 32u + tid] = sc.attn_gsum[b * 64u + half_k * 32u + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint g = half_k * 32u + lane;
            const uint w_off = 256u + g * 32u;
            for (uint row0 = global_sg * 2u; row0 < 2048u; row0 += total_sgs * 2u) {
                device const uchar* p0 = L.out_p + (ulong)row0 * (64ul * Q36_NE_GB);
                device const uchar* p1 = p0 + (64ul * Q36_NE_GB);
                bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                float d0[4], d1[4];
#if Q36_NE_BITS == 8u
                acc_q8_2rows_b4_h4_tg(p0 + 256u + g * 64u, p1 + 256u + g * 64u, s_xh, lane * 64u, B, 0xFu, d0, d1);
#else
                uint4 w0a = *(device const uint4*)(p0 + w_off);
                uint4 w1a = *(device const uint4*)(p1 + w_off);
                uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                acc_8words_2rows_b4_h4_tg(w0a, w0b, w1a, w1b, s_xh, lane * 64u, B, 0xFu, d0, d1);
#endif
                for (uint b = 0; b < B; ++b) {
                    const float sum_x = s_gsum[b * 32u + lane];
                    float o0 = simd_sum(fma(sc0, d0[b], bi0 * sum_x));
                    float o1 = simd_sum(fma(sc1, d1[b], bi1 * sum_x));
                    if (lane == 0u) {
                        const ulong hoff = (ulong)b * 2048u + row0;
                        sc.hidden[hoff]      += o0;
                        sc.hidden[hoff + 1u] += o1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE D: post_attention_layernorm -> s_xh[B, 2048] + Dual-Die Q8 Router (100% TG SRAM!)
        // --------------------------------------------------------------------
        if (args.stage_mask & 8u) {
        {
            const uint g = tid >> 3;
            const uint sub = tid & 7u;
            const uint off = g * 64u + sub * 8u;
            device const bfloat4* wp = (device const bfloat4*)(L.post_attention_layernorm + off);
            const float4 w0 = float4(wp[0]);
            const float4 w1 = float4(wp[1]);

            for (uint b = 0; b < B; ++b) {
                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden + (ulong)b * 2048u + off);
                float4 v0 = xp[0], v1 = xp[1];
                float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_scalar = rsqrt(tot / 2048.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                half4 h0 = half4(v0 * s_scalar * w0);
                half4 h1 = half4(v1 * s_scalar * w1);
                ((threadgroup half4*)(s_xh + b * 2048u + off))[0] = h0;
                ((threadgroup half4*)(s_xh + b * 2048u + off))[1] = h1;

                float4 s4 = float4(h0) + float4(h1);
                float gpart = (s4.x + s4.y) + (s4.z + s4.w);
                gpart += simd_shuffle_xor(gpart, 1);
                gpart += simd_shuffle_xor(gpart, 2);
                gpart += simd_shuffle_xor(gpart, 4);
                if (sub == 0u) s_gsum[b * 32u + g] = gpart;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        {
            for (uint row = sg * num_tgs + tgid; row < ROUTER_ROWS; row += total_sgs) {
                const uint g = lane;
                device const uchar* rp = L.router_p + (ulong)row * 2176u;
                bfloat2 sb = ((device const bfloat2*)rp)[g];
                device const uint4* wp = (device const uint4*)(rp + 128u + g * 64u);
                const uint4 qw0 = wp[0];
                const uint4 qw1 = wp[1];
                const uint4 qw2 = wp[2];
                const uint4 qw3 = wp[3];
                const float sc_w = float(sb.x);
                const float bi_w = float(sb.y);

                float d_b[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g * 64u);
                threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g * 64u);
                threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g * 64u);
                threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g * 64u);
                uint qwords[16] = {
                    qw0.x, qw0.y, qw0.z, qw0.w,
                    qw1.x, qw1.y, qw1.z, qw1.w,
                    qw2.x, qw2.y, qw2.z, qw2.w,
                    qw3.x, qw3.y, qw3.z, qw3.w
                };
                for (uint j = 0; j < 16u; ++j) {
                    half4 qh = half4(as_type<uchar4>(qwords[j]));
                    d_b[0] += float(dot(qh, xp0[j]));
                    if (B > 1u) d_b[1] += float(dot(qh, xp1[j]));
                    if (B > 2u) d_b[2] += float(dot(qh, xp2[j]));
                    if (B > 3u) d_b[3] += float(dot(qh, xp3[j]));
                }
                for (uint b = 0; b < B; ++b) {
                    float res = simd_sum(fma(sc_w, d_b[b], bi_w * s_gsum[b * 32u + g]));
                    if (lane == 0u) {
                        if (row == NUM_EXPERTS) sc.shared_logit[b] = res;
                        else                    sc.router_logits[b * NUM_EXPERTS + row] = res;
                    }
                }
            }
        }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE E: Single-TG (tgid==0) PARALLEL-B Register-Only Top-K + Dedup!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 16u) && tgid == 0u) {
            threadgroup uint*  top_i = (threadgroup uint*)s_probs;
            threadgroup float* top_v = s_probs + (6u * TOP_K);
            if (sg < B) {
                const uint b = sg;
                float vals[EXP_REGS_PER_LANE];
                #pragma unroll
                for (uint r = 0; r < EXP_REGS_PER_LANE; ++r) {
                    vals[r] = sc.router_logits[b * NUM_EXPERTS + r * 32u + lane];
                }
                for (uint k = 0; k < TOP_K; ++k) {
                    float bv = vals[0];
                    uint  bi = lane;
                    #pragma unroll
                    for (uint r = 1u; r < EXP_REGS_PER_LANE; ++r) {
                        float vr = vals[r];
                        uint  ir = r * 32u + lane;
                        if (vr > bv) { bv = vr; bi = ir; }
                    }
                    for (uint off = 16u; off > 0u; off >>= 1) {
                        float ov = simd_shuffle_xor(bv, off);
                        uint  oi = simd_shuffle_xor(bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) {
                        top_i[b * TOP_K + k] = bi;
                        top_v[b * TOP_K + k] = bv;
                    }
                    if ((bi & 31u) == lane) {
                        vals[bi >> 5] = -INFINITY;
                    }
                }
                if (lane == 0u) {
                    float m = top_v[b * TOP_K];
                    float wsum = 0.0f;
                    float ex[TOP_K];
                    #pragma unroll
                    for (uint k = 0; k < TOP_K; ++k) { ex[k] = exp(top_v[b * TOP_K + k] - m); wsum += ex[k]; }
                    float inv_w = 1.0f / wsum;
                    #pragma unroll
                    for (uint k = 0; k < TOP_K; ++k) sc.top_weights[b * NUM_SLOTS + k] = ex[k] * inv_w;
                    sc.top_weights[b * NUM_SLOTS + TOP_K] = sigmoid_f(sc.shared_logit[b]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint nu = 0u;
                for (uint b = 0; b < B; ++b) {
                    for (uint k = 0; k < TOP_K; ++k) {
                        uint idx = top_i[b * TOP_K + k];
                        uint u = 0u;
                        for (; u < nu; ++u) {
                            if (s_exp_id[u] == idx) break;
                        }
                        if (u == nu) {
                            s_exp_id[u] = idx;
                            s_exp_mask[u] = (1u << b);
                            s_exp_slots[u] = (k << (b * 4u));
                            nu += 1u;
                        } else {
                            s_exp_mask[u] |= (1u << b);
                            s_exp_slots[u] |= (k << (b * 4u));
                        }
                    }
                }
                // Optional MoE-Spec verification expert budget (compiled out via if constexpr when lossless!)
                if constexpr (USE_BUDGET) {
                if (args.moe_budget != 0u && nu > args.moe_budget) {
                    const uint keep_n = max(args.moe_budget, TOP_K);
                    if (nu > keep_n) {
                        threadgroup float* exp_score = s_probs + (12u * TOP_K);
                        for (uint u = 0u; u < nu; ++u) {
                            float sc_u = (s_exp_mask[u] & 1u) ? 100.0f : 0.0f;
                            for (uint b = 1u; b < B; ++b) {
                                if (s_exp_mask[u] & (1u << b)) {
                                    uint ks = (s_exp_slots[u] >> (b * 4u)) & 0xFu;
                                    sc_u += sc.top_weights[b * NUM_SLOTS + ks];
                                }
                            }
                            exp_score[u] = sc_u;
                        }
                        for (uint i = 0u; i < keep_n; ++i) {
                            uint best = i;
                            float bv = exp_score[i];
                            for (uint j = i + 1u; j < nu; ++j) {
                                if (exp_score[j] > bv) { bv = exp_score[j]; best = j; }
                            }
                            if (best != i) {
                                uint ti = s_exp_id[i];    s_exp_id[i]    = s_exp_id[best];    s_exp_id[best]    = ti;
                                uint tm = s_exp_mask[i];  s_exp_mask[i]  = s_exp_mask[best];  s_exp_mask[best]  = tm;
                                uint ts = s_exp_slots[i]; s_exp_slots[i] = s_exp_slots[best]; s_exp_slots[best] = ts;
                                float tv = exp_score[i];  exp_score[i]   = exp_score[best];   exp_score[best]   = tv;
                            }
                        }
                        for (uint u = keep_n; u < nu; ++u) {
                            uint m = s_exp_mask[u];
                            uint sl = s_exp_slots[u];
                            for (uint b = 1u; b < B; ++b) {
                                if (m & (1u << b)) {
                                    uint ks = (sl >> (b * 4u)) & 0xFu;
                                    sc.top_weights[b * NUM_SLOTS + ks] = 0.0f;
                                }
                            }
                        }
                        for (uint b = 1u; b < B; ++b) {
                            float wsum = 0.0f;
                            for (uint k = 0u; k < TOP_K; ++k) wsum += sc.top_weights[b * NUM_SLOTS + k];
                            if (wsum > 1e-7f) {
                                float inv = 1.0f / wsum;
                                for (uint k = 0u; k < TOP_K; ++k) sc.top_weights[b * NUM_SLOTS + k] *= inv;
                            }
                        }
                        nu = keep_n;
                    }
                }
                }
                sc.exp_meta[255u] += nu;
                s_exp_id[nu] = NUM_EXPERTS;
                s_exp_mask[nu] = (1u << B) - 1u;
                s_exp_slots[nu] = SHARED_SLOTS_PACKED;
                nu += 1u;
                s_num_u = nu;
                sc.exp_meta[254u] = nu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < s_num_u) {
                sc.exp_meta[tid]                  = s_exp_id[tid];
                sc.exp_meta[MAX_U_B6 + tid]       = s_exp_mask[tid];
                sc.exp_meta[2u * MAX_U_B6 + tid]  = s_exp_slots[tid];
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        if (args.stage_mask & 16u) {
            if (tid == 0u) s_num_u = sc.exp_meta[254u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nu = s_num_u;
            if (tid < nu) {
                s_exp_id[tid]    = sc.exp_meta[tid];
                s_exp_mask[tid]  = sc.exp_meta[MAX_U_B6 + tid];
                s_exp_slots[tid] = sc.exp_meta[2u * MAX_U_B6 + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // --------------------------------------------------------------------
        // STAGE F: TG-Coherent Deduplicated Packed Interleaved MoE Gate+Up+SwiGLU!
        //          All 8 SGs in a TG share the same expert u (zero SG mask divergence!)
        // --------------------------------------------------------------------
        if (args.stage_mask & 32u) {
            const uint g = lane;
            const uint w_off = 128u + g * 32u;
            const uint num_u = s_num_u;
            const uint total_grps = num_u * 64u; // 64 groups of 8 rows = 512 rows/expert

            for (uint grp = tgid; grp < total_grps; grp += num_tgs) {
                const uint u = grp >> 6;
                const uint row = (grp & 63u) * 8u + sg;
                const uint eid = s_exp_id[u];
                const uint mask = s_exp_mask[u];
                const uint slots = s_exp_slots[u];
                const bool is_sh = (eid == NUM_EXPERTS);

                const ulong erow = is_sh ? (ulong)row : ((ulong)eid * 512ul + (ulong)row);
                float gd[4], ud[4];
                float gsc, gbi, usc, ubi;
                if (is_sh) {
                    device const uchar* pg = L.sh_gate_up_p + erow * (64ul * Q36_NE_GB);
                    device const uchar* pu = pg + (32ul * Q36_NE_GB);
                    bfloat2 gsb = ((device const bfloat2*)pg)[g];
                    gsc = float(gsb.x); gbi = float(gsb.y);
                    bfloat2 usb = ((device const bfloat2*)pu)[g];
                    usc = float(usb.x); ubi = float(usb.y);
#if Q36_NE_BITS == 8u
                    acc_q8_2rows_b4_h4_tg(pg + 128u + g * 64u, pu + 128u + g * 64u, s_xh, g * 64u, B, mask, gd, ud);
#else
                    uint4 gwa = *(device const uint4*)(pg + w_off);
                    uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                    uint4 uwa = *(device const uint4*)(pu + w_off);
                    uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
                    acc_8words_2rows_b4_h4_tg(gwa, gwb, uwa, uwb, s_xh, g * 64u, B, mask, gd, ud);
#endif
                } else {
#if USE_MOE_Q3
                    device const uchar* pg = L.sw_gate_up_p + erow * 1792u;
                    device const uchar* pu = pg + 896u;
                    uint4 glo = *(device const uint4*)(pg + 128u + g * 16u);
                    uint2 ghi = *(device const uint2*)(pg + 640u + g * 8u);
                    bfloat2 gsb = ((device const bfloat2*)pg)[g];
                    gsc = float(gsb.x); gbi = float(gsb.y);
                    uint4 ulo = *(device const uint4*)(pu + 128u + g * 16u);
                    uint2 uhi = *(device const uint2*)(pu + 640u + g * 8u);
                    bfloat2 usb = ((device const bfloat2*)pu)[g];
                    usc = float(usb.x); ubi = float(usb.y);
                    acc_q3_2rows_b4_h4_tg(glo, ghi, ulo, uhi, s_xh, g * 64u, B, mask, gd, ud);
#else
                    device const uchar* pg = L.sw_gate_up_p + erow * (64ul * Q36_EXP_GB);
                    device const uchar* pu = pg + (32ul * Q36_EXP_GB);
                    bfloat2 gsb = ((device const bfloat2*)pg)[g];
                    gsc = float(gsb.x); gbi = float(gsb.y);
                    bfloat2 usb = ((device const bfloat2*)pu)[g];
                    usc = float(usb.x); ubi = float(usb.y);
#if Q36_EXP_BITS == 8u
                    acc_q8_2rows_b4_h4_tg(pg + 128u + g * 64u, pu + 128u + g * 64u, s_xh, g * 64u, B, mask, gd, ud);
#else
                    uint4 gwa = *(device const uint4*)(pg + w_off);
                    uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                    uint4 uwa = *(device const uint4*)(pu + w_off);
                    uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
                    acc_8words_2rows_b4_h4_tg(gwa, gwb, uwa, uwb, s_xh, g * 64u, B, mask, gd, ud);
#endif
#endif
                }
                for (uint b = 0; b < B; ++b) {
                    if ((mask & (1u << b)) == 0u) continue;
                    const float sum_x = s_gsum[b * 32u + g];
                    float gv = simd_sum(fma(gsc, gd[b], gbi * sum_x));
                    float uv = simd_sum(fma(usc, ud[b], ubi * sum_x));
                    if (lane == 0u) {
                        const uint k_slot = (slots >> (b * 4u)) & 0xFu;
                        sc.inter_half[((ulong)(b * NUM_SLOTS + k_slot)) * 512u + row] = half(silu_f(gv) * uv);
                    }
                }
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE G: Expert-Cooperative TG-SRAM Packed 1-Buf MoE Down!
        // --------------------------------------------------------------------
        if (args.stage_mask & 64u) {
            threadgroup float* s_inter = (threadgroup float*)s_xh;       // [4, 512] = 8 KB!
            threadgroup float* s_igsum = s_inter + 4u * 512u;            // [4, 8] = 128 B!
            const uint num_u = s_num_u;
            const uint total_chunks = num_u * 16u;
            const uint g_down = lane & 7u;         // 0..7
            const uint row_sub = lane >> 3;        // 0..3 (4 rows/SG!)
            const uint w_off = 32u + g_down * 32u;

            for (uint chunk = tgid; chunk < total_chunks; chunk += num_tgs) {
                const uint u = chunk >> 4;
                const uint blk = chunk & 15u;
                const uint eid = s_exp_id[u];
                const uint mask = s_exp_mask[u];
                const uint slots = s_exp_slots[u];
                const bool is_sh = (eid == NUM_EXPERTS);

                for (uint b = 0; b < B; ++b) {
                    if ((mask & (1u << b)) == 0u) continue;
                    const uint k_slot = (slots >> (b * 4u)) & 0xFu;
                    if (tid < 128u) {
                        const uint g8 = tid >> 4;
                        const uint sub16 = tid & 15u;
                        device const coherent(device) half4* src =
                            (device const coherent(device) half4*)(sc.inter_half + ((ulong)(b * NUM_SLOTS + k_slot)) * 512u);
                        float4 v = float4(src[tid]);
#if (Q36_NE_BITS == 4u) && (Q36_EXP_BITS == 4u)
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
                for (uint it = 0; it < 4u; ++it) {
                    const uint row = row_chunk_base + (it * 8u + sg) * 4u + row_sub;
                    const ulong erow = is_sh ? (ulong)row : ((ulong)eid * 2048ul + (ulong)row);
#if USE_MOE_Q3
                    if (!is_sh) {
                        device const uchar* dp = dn_base + erow * 224u;
                        uint4 dlo = *(device const uint4*)(dp + 32u + g_down * 16u);
                        uint2 dhi = *(device const uint2*)(dp + 160u + g_down * 8u);
                        bfloat2 dsb = ((device const bfloat2*)dp)[g_down];
                        const float dsc = float(dsb.x), dbi = float(dsb.y);
                        for (uint b = 0; b < B; ++b) {
                            if ((mask & (1u << b)) == 0u) continue;
                            const uint k_slot = (slots >> (b * 4u)) & 0xFu;
                            threadgroup const float4* ip = (threadgroup const float4*)(s_inter + b * 512u + g_down * 64u);
                            float d = acc_q3_64_f4_tg(dlo, dhi, ip);
                            float val = fma(dsc, d, dbi * s_igsum[b * 8u + g_down]);
                            val += simd_shuffle_xor(val, 1);
                            val += simd_shuffle_xor(val, 2);
                            val += simd_shuffle_xor(val, 4);
                            if (g_down == 0u) {
                                sc.down_tmp[((ulong)(b * NUM_SLOTS + k_slot)) * 2048u + row] = val;
                            }
                        }
                        continue;
                    }
#endif
                    device const uchar* dp = dn_base + erow * (is_sh ? (8ul * Q36_NE_GB) : (8ul * Q36_EXP_GB));
                    bfloat2 dsb = ((device const bfloat2*)dp)[g_down];
                    const float dsc = float(dsb.x), dbi = float(dsb.y);
#if (Q36_NE_BITS == 4u) && (Q36_EXP_BITS == 4u)
                    uint4 dwa = *(device const uint4*)(dp + w_off);
                    uint4 dwb = *(device const uint4*)(dp + w_off + 16u);
#endif
                    for (uint b = 0; b < B; ++b) {
                        if ((mask & (1u << b)) == 0u) continue;
                        const uint k_slot = (slots >> (b * 4u)) & 0xFu;
                        threadgroup const float4* ip = (threadgroup const float4*)(s_inter + b * 512u + g_down * 64u);
                        float d;
#if (Q36_NE_BITS == 4u) && (Q36_EXP_BITS == 4u)
                        d = acc_8words_f4_tg(dwa, dwb, ip);
#else
                        if (is_sh) {
#if Q36_NE_BITS == 8u
                            d = acc_q8_group_f4_tg(dp + 32u + g_down * 64u, ip);
#else
                            d = acc_q4_group_unscaled_f4_tg(dp + 32u + g_down * 32u, ip);
#endif
                        } else {
#if Q36_EXP_BITS == 8u
                            d = acc_q8_group_f4_tg(dp + 32u + g_down * 64u, ip);
#else
                            d = acc_q4_group_unscaled_f4_tg(dp + 32u + g_down * 32u, ip);
#endif
                        }
#endif
                        float val = fma(dsc, d, dbi * s_igsum[b * 8u + g_down]);
                        val += simd_shuffle_xor(val, 1);
                        val += simd_shuffle_xor(val, 2);
                        val += simd_shuffle_xor(val, 4);
                        if (g_down == 0u) {
                            sc.down_tmp[((ulong)(b * 9u + k_slot)) * 2048u + row] = val;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE H: ONLY tgid < B reduces 9 MoE slots -> hidden AND computes NEXT layer's
        //          input_layernorm -> x_norm_half (or final_norm -> final_scaled on layer 39)!
        //          Reads down_tmp ONLY ONCE (eliminates 108x redundant traffic)!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 128u) && tgid < B) {
            const uint b = tgid;
            const uint g = tid >> 3;
            const uint sub = tid & 7u;
            const uint off = g * 64u + sub * 8u;

            device coherent(device) float4* hp = (device coherent(device) float4*)(sc.hidden + (ulong)b * 2048u + off);
            float4 v0 = hp[0], v1 = hp[1];
            for (uint k = 0; k < NUM_SLOTS; ++k) {
                const float wk = sc.top_weights[b * NUM_SLOTS + k];
                if constexpr (USE_BUDGET) {
                    if (wk == 0.0f) continue;
                }
                device const coherent(device) float4* dp = (device const coherent(device) float4*)(sc.down_tmp + ((ulong)(b * NUM_SLOTS + k) * 2048u) + off);
                v0 = fma(dp[0], float4(wk), v0);
                v1 = fma(dp[1], float4(wk), v1);
            }
            hp[0] = v0; hp[1] = v1;

            float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
            if (lane == 0u) s_aux[sg] = s_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(tot / 2048.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool is_last = (layer + 1u == args.num_layers);
            device const bfloat* norm_w = is_last ? sc.final_norm_w : layers[layer + 1u].input_layernorm;
            device const bfloat4* wp = (device const bfloat4*)(norm_w + off);
            float4 n0 = v0 * s_scalar * float4(wp[0]);
            float4 n1 = v1 * s_scalar * float4(wp[1]);

            if (is_last) {
                half4 h0 = half4(n0);
                half4 h1 = half4(n1);
                device coherent(device) half4* sp = (device coherent(device) half4*)((device coherent(device) half*)sc.final_scaled + (ulong)b * 2048u + off);
                sp[0] = h0;
                sp[1] = h1;
                float4 s4 = float4(h0) + float4(h1);
                float gpart = (s4.x + s4.y) + (s4.z + s4.w);
                gpart += simd_shuffle_xor(gpart, 1);
                gpart += simd_shuffle_xor(gpart, 2);
                gpart += simd_shuffle_xor(gpart, 4);
                if (sub == 0u) sc.final_gsum[b * 32u + g] = gpart;
            } else {
                half4 h0 = half4(n0);
                half4 h1 = half4(n1);
                device coherent(device) half4* np = (device coherent(device) half4*)(sc.x_norm_half + (ulong)b * 2048u + off);
                np[0] = h0; np[1] = h1;
                float4 s4 = float4(h0) + float4(h1);
                float gpart = (s4.x + s4.y) + (s4.z + s4.w);
                gpart += simd_shuffle_xor(gpart, 1);
                gpart += simd_shuffle_xor(gpart, 2);
                gpart += simd_shuffle_xor(gpart, 4);
                if (sub == 0u) sc.x_gsum[b * 32u + g] = gpart;
            }
        }
        if (layer + 1u < args.num_layers) {
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }
    }
}

template [[host_name("qwen36_persistent_verify_b")]]
kernel void qwen36_persistent_verify_tpl<false, false, false>(
    device const SpecLayerDesc*          layers     [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant SpecRunArgs&                args       [[buffer(3)]],
    device const Qwen36MultiSlotMeta*    slot_metas [[buffer(4)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

template [[host_name("qwen36_persistent_verify_tree_b")]]
kernel void qwen36_persistent_verify_tpl<true, false, false>(
    device const SpecLayerDesc*          layers     [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant SpecRunArgs&                args       [[buffer(3)]],
    device const Qwen36MultiSlotMeta*    slot_metas [[buffer(4)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

template [[host_name("qwen36_persistent_verify_b_budget")]]
kernel void qwen36_persistent_verify_tpl<false, true, false>(
    device const SpecLayerDesc*          layers     [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant SpecRunArgs&                args       [[buffer(3)]],
    device const Qwen36MultiSlotMeta*    slot_metas [[buffer(4)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

template [[host_name("qwen36_persistent_verify_tree_b_budget")]]
kernel void qwen36_persistent_verify_tpl<true, true, false>(
    device const SpecLayerDesc*          layers     [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant SpecRunArgs&                args       [[buffer(3)]],
    device const Qwen36MultiSlotMeta*    slot_metas [[buffer(4)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

template [[host_name("qwen36_persistent_multi_slot")]]
kernel void qwen36_persistent_verify_tpl<false, false, true>(
    device const SpecLayerDesc*          layers     [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr     [[buffer(1)]],
    device coherent(device) GridBarrier* bar        [[buffer(2)]],
    constant SpecRunArgs&                args       [[buffer(3)]],
    device const Qwen36MultiSlotMeta*    slot_metas [[buffer(4)]],
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint num_tgs                                    [[threadgroups_per_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint sg                                         [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]]
);

// ============================================================================
// 1B. Dedicated B = 5..6 Persistent 40-Layer Speculative Verifier (26.5 KB TG SRAM!)
//     Full K=2048 single-pass staging (2 TGs/core on Apple9's 64 KB SRAM -> 120 slots >= 112 TGs!)
// ============================================================================
template<bool USE_BUDGET>
kernel void qwen36_persistent_verify_b6_tpl(
    device const SpecLayerDesc*          layers [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr [[buffer(1)]],
    device coherent(device) GridBarrier* bar    [[buffer(2)]],
    constant SpecRunArgs&                args   [[buffer(3)]],
    uint tgid                                   [[threadgroup_position_in_grid]],
    uint num_tgs                                [[threadgroups_per_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint sg                                     [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]]
) {
    // 26.5 KB TG SRAM (2 * 26.5 = 53 KB <= 64 KB/core -> 2 TGs/core = 120 resident slots on M3 Ultra!)
    threadgroup half  s_xh[6 * 2048];   // 24 KB (reused as Stage B float scratch & Stage G s_inter!)
    threadgroup float s_probs[256];     // 1 KB  (Stage E top_i[48]+top_v[48]+exp_score[49], Stage G s_igsum[48])
    threadgroup float s_gsum[6 * 32];   // 768 B
    threadgroup float s_aux[32];        // 128 B
    threadgroup float s_scalar;
    threadgroup uint  s_exp_id[MAX_U_B6];
    threadgroup uint  s_exp_mask[MAX_U_B6];
    threadgroup uint  s_exp_slots[MAX_U_B6];
    threadgroup uint  s_num_u;

    const SpecScratchDesc sc = *sc_ptr;
    const uint B = args.B;
    const uint global_sg = tgid * 8u + sg;
    const uint total_sgs = num_tgs * 8u;
    const uint half_grid = num_tgs >> 1;
    uint expected_epoch = 1u;

    // 0. Batched Packed Embed + Layer 0 input_layernorm (ONLY tgid < B!) -> hidden & x_norm_half!
    if (tgid < B) {
        const uint b = tgid;
        const ulong tok = (ulong)sc.token_ids[b];
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64u + sub * 8u;
        device const uchar* ep = sc.embed_p + tok * (32ul * Q36_NE_GB);
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x);
        const float bv = float(sb.y);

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
        device coherent(device) float4* hp = (device coherent(device) float4*)(sc.hidden + (ulong)b * 2048u + off);
        hp[0] = v0; hp[1] = v1;

        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
            if (lane == 0u) s_scalar = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const bfloat4* wp = (device const bfloat4*)(layers[0].input_layernorm + off);
        half4 h0 = half4(v0 * s_scalar * float4(wp[0]));
        half4 h1 = half4(v1 * s_scalar * float4(wp[1]));
        device coherent(device) half4* np = (device coherent(device) half4*)(sc.x_norm_half + (ulong)b * 2048u + off);
        np[0] = h0; np[1] = h1;

        float4 s4 = float4(h0) + float4(h1);
        float gpart = (s4.x + s4.y) + (s4.z + s4.w);
        gpart += simd_shuffle_xor(gpart, 1);
        gpart += simd_shuffle_xor(gpart, 2);
        gpart += simd_shuffle_xor(gpart, 4);
        if (sub == 0u) sc.x_gsum[b * 32u + g] = gpart;
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    for (uint layer = 0; layer < args.num_layers; ++layer) {
        device const SpecLayerDesc& L = layers[layer];

        // --------------------------------------------------------------------
        // STAGE A: Single-pass K=2048 bulk copy -> s_xh (24 KB) + 2-row/SG in_proj!
        // --------------------------------------------------------------------
        if (args.stage_mask & 1u) {
            for (uint b = 0u; b < B; ++b) {
                device const coherent(device) half4* src = (device const coherent(device) half4*)(sc.x_norm_half + (ulong)b * 2048u);
                threadgroup half4* dst = (threadgroup half4*)(s_xh + b * 2048u);
                dst[tid]        = src[tid];
                dst[tid + 256u] = src[tid + 256u];
                if (tid < 32u) s_gsum[b * 32u + tid] = sc.x_gsum[b * 32u + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint g = lane;
            const uint w_off = 128u + g * 32u;
            const uint total_pairs = L.is_linear ? 6176u : 4608u;
            for (uint pair = global_sg; pair < total_pairs; pair += total_sgs) {
                const uint flat = pair * 2u;
                device const uchar* p_base;
                device coherent(device) float* y_ptr;
                uint row0;
                uint y_stride;

                if (L.is_linear) {
                    if (flat < 8192u) {
                        p_base = L.in0_p; y_ptr = sc.qkv; row0 = flat; y_stride = 8192u;
                    } else if (flat < 12288u) {
                        p_base = L.in1_p; y_ptr = sc.z; row0 = flat - 8192u; y_stride = 4096u;
                    } else if (flat < 12320u) {
                        p_base = L.in2_p; y_ptr = sc.a_in; row0 = flat - 12288u; y_stride = 32u;
                    } else {
                        p_base = L.in3_p; y_ptr = sc.b_in; row0 = flat - 12320u; y_stride = 32u;
                    }
                } else {
                    if (flat < 8192u) {
                        p_base = L.in0_p; y_ptr = sc.qkv; row0 = flat; y_stride = 8192u;
                    } else if (flat < 8704u) {
                        p_base = L.in1_p; y_ptr = sc.k_tmp; row0 = flat - 8192u; y_stride = 512u;
                    } else {
                        p_base = L.in2_p; y_ptr = sc.v_tmp; row0 = flat - 8704u; y_stride = 512u;
                    }
                }

                device const uchar* p0 = p_base + (ulong)row0 * (32ul * Q36_NE_GB);
                device const uchar* p1 = p0 + (32ul * Q36_NE_GB);
                bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                float d0[6], d1[6];
#if Q36_NE_BITS == 8u
                acc_q8_2rows_b6_h4_tg(p0 + 128u + g * 64u, p1 + 128u + g * 64u, s_xh, g * 64u, B, 0x3Fu, d0, d1);
#else
                uint4 w0a = *(device const uint4*)(p0 + w_off);
                uint4 w1a = *(device const uint4*)(p1 + w_off);
                uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                acc_8words_2rows_b6_h4_tg(w0a, w0b, w1a, w1b, s_xh, g * 64u, B, 0x3Fu, d0, d1);
#endif
                for (uint b = 0u; b < B; ++b) {
                    const float sum_x = s_gsum[b * 32u + g];
                    float o0 = simd_sum(fma(sc0, d0[b], bi0 * sum_x));
                    float o1 = simd_sum(fma(sc1, d1[b], bi1 * sum_x));
                    if (lane == 0u) {
                        const ulong yoff = (ulong)b * y_stride + row0;
                        y_ptr[yoff]      = o0;
                        y_ptr[yoff + 1u] = o1;
                    }
                }
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE B: Dual-Die DeltaNet (zero-copy rollback) OR Causal Full GQA Attention
        // --------------------------------------------------------------------
        if (L.is_linear) {
            if (args.stage_mask & 2u) {
            const uint hv_start = (num_tgs >= 32u)
                ? ((tgid < 16u) ? tgid : ((tgid >= half_grid && tgid < half_grid + 16u) ? (16u + (tgid - half_grid)) : 32u))
                : tgid;
            const uint hv_step = (num_tgs >= 32u) ? 32u : num_tgs;
            for (uint hv = hv_start; hv < 32u; hv += hv_step) {
                const uint hk = hv >> 1;

                threadgroup float* s_flt  = (threadgroup float*)s_xh; // 3072 floats = 12 KB exact!
                threadgroup float* q_s    = s_flt;          // [6, 128] = 768
                threadgroup float* k_s    = s_flt + 768;    // [6, 128] = 768
                threadgroup float* v_s    = s_flt + 1536;   // [6, 128] = 768
                threadgroup float* out_s  = s_flt + 2304;   // [6, 128] = 768
                threadgroup float* g_s    = s_aux + 16;     // [6]
                threadgroup float* beta_s = s_aux + 22;     // [6]

                if (tid < 128u) {
                    const uint q_idx = hk * 128u + tid;
                    const uint k_idx = 2048u + hk * 128u + tid;
                    const uint v_idx = 4096u + hv * 128u + tid;

                    device const float* q_hist = L.state0 + q_idx * 4u;
                    device const bfloat* qw = L.aux0 + q_idx * 4u;
                    float qh0 = q_hist[args.start_pos & 3u];
                    float qh1 = q_hist[(args.start_pos + 1u) & 3u];
                    float qh2 = q_hist[(args.start_pos + 2u) & 3u];
                    float q_ring[4] = { q_hist[0], q_hist[1], q_hist[2], q_hist[3] };

                    device const float* k_hist = L.state0 + k_idx * 4u;
                    device const bfloat* kw = L.aux0 + k_idx * 4u;
                    float kh0 = k_hist[args.start_pos & 3u];
                    float kh1 = k_hist[(args.start_pos + 1u) & 3u];
                    float kh2 = k_hist[(args.start_pos + 2u) & 3u];
                    float k_ring[4] = { k_hist[0], k_hist[1], k_hist[2], k_hist[3] };

                    device const float* v_hist = L.state0 + v_idx * 4u;
                    device const bfloat* vw = L.aux0 + v_idx * 4u;
                    float vh0 = v_hist[args.start_pos & 3u];
                    float vh1 = v_hist[(args.start_pos + 1u) & 3u];
                    float vh2 = v_hist[(args.start_pos + 2u) & 3u];
                    float v_ring[4] = { v_hist[0], v_hist[1], v_hist[2], v_hist[3] };

                    for (uint b = 0u; b < B; ++b) {
                        const uint sw = (args.start_pos + b + 3u) & 3u;
                        float q_new = sc.qkv[(ulong)b * 8192u + q_idx];
                        q_s[b * 128u + tid] = silu_f(fma(qh0, float(qw[0]), fma(qh1, float(qw[1]), fma(qh2, float(qw[2]), q_new * float(qw[3])))));
                        qh0 = qh1; qh1 = qh2; qh2 = q_new;
                        if (sw == 0u) q_ring[0] = q_new; else if (sw == 1u) q_ring[1] = q_new; else if (sw == 2u) q_ring[2] = q_new; else q_ring[3] = q_new;

                        float k_new = sc.qkv[(ulong)b * 8192u + k_idx];
                        k_s[b * 128u + tid] = silu_f(fma(kh0, float(kw[0]), fma(kh1, float(kw[1]), fma(kh2, float(kw[2]), k_new * float(kw[3])))));
                        kh0 = kh1; kh1 = kh2; kh2 = k_new;
                        if (sw == 0u) k_ring[0] = k_new; else if (sw == 1u) k_ring[1] = k_new; else if (sw == 2u) k_ring[2] = k_new; else k_ring[3] = k_new;

                        float v_new = sc.qkv[(ulong)b * 8192u + v_idx];
                        v_s[b * 128u + tid] = silu_f(fma(vh0, float(vw[0]), fma(vh1, float(vw[1]), fma(vh2, float(vw[2]), v_new * float(vw[3])))));
                        vh0 = vh1; vh1 = vh2; vh2 = v_new;
                        if (sw == 0u) v_ring[0] = v_new; else if (sw == 1u) v_ring[1] = v_new; else if (sw == 2u) v_ring[2] = v_new; else v_ring[3] = v_new;

                        if ((hv & 1u) == 0u) {
                            L.replay_qkv[(ulong)b * 8192u + q_idx] = q_new;
                            L.replay_qkv[(ulong)b * 8192u + k_idx] = k_new;
                        }
                        L.replay_qkv[(ulong)b * 8192u + v_idx] = v_new;
                    }
                    if ((hv & 1u) == 0u) {
                        device float* q_alt = L.state0_alt + q_idx * 4u;
                        device float* k_alt = L.state0_alt + k_idx * 4u;
                        q_alt[0] = q_ring[0]; q_alt[1] = q_ring[1]; q_alt[2] = q_ring[2]; q_alt[3] = q_ring[3];
                        k_alt[0] = k_ring[0]; k_alt[1] = k_ring[1]; k_alt[2] = k_ring[2]; k_alt[3] = k_ring[3];
                    }
                    device float* v_alt = L.state0_alt + v_idx * 4u;
                    v_alt[0] = v_ring[0]; v_alt[1] = v_ring[1]; v_alt[2] = v_ring[2]; v_alt[3] = v_ring[3];
                }
                if (tid < B) {
                    const float a_val = sc.a_in[tid * 32u + hv];
                    const float b_val = sc.b_in[tid * 32u + hv];
                    L.replay_ab[tid * 64u + hv]       = a_val;
                    L.replay_ab[tid * 64u + 32u + hv] = b_val;
                    g_s[tid]    = exp(-exp(float(L.aux1[hv])) * softplus_f(a_val + float(L.aux2[hv])));
                    beta_s[tid] = sigmoid_f(b_val);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint b = 0u; b < B; ++b) {
                    if (sg < 4u) {
                        float qv = q_s[b * 128u + tid];
                        float kv = k_s[b * 128u + tid];
                        float qsq = simd_sum(qv * qv);
                        float ksq = simd_sum(kv * kv);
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
                        q_s[b * 128u + tid] *= s_aux[0];
                        k_s[b * 128u + tid] *= s_aux[1];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                device const float4* S_src = (device const float4*)(L.state1     + (ulong)hv * (128u * 128u));
                device float4*       S_dst = (device float4*)      (L.state1_alt + (ulong)hv * (128u * 128u));

                for (uint blk = 0u; blk < 8u; ++blk) {
                    const uint dv0 = blk * 16u + sg;
                    const uint dv1 = blk * 16u + 8u + sg;
                    float4 sv0 = S_src[dv0 * 32u + lane];
                    float4 sv1 = S_src[dv1 * 32u + lane];

                    for (uint b = 0u; b < B; ++b) {
                        const float g = g_s[b];
                        const float beta = beta_s[b];
                        const float4 q4 = ((threadgroup const float4*)(q_s + b * 128u))[lane];
                        const float4 k4 = ((threadgroup const float4*)(k_s + b * 128u))[lane];

                        sv0 *= g; sv0 = fma(k4, float4((v_s[b * 128u + dv0] - simd_sum(dot(sv0, k4))) * beta), sv0);
                        float o0 = simd_sum(dot(sv0, q4));
                        sv1 *= g; sv1 = fma(k4, float4((v_s[b * 128u + dv1] - simd_sum(dot(sv1, k4))) * beta), sv1);
                        float o1 = simd_sum(dot(sv1, q4));

                        if (lane == 0u) {
                            out_s[b * 128u + dv0] = o0;
                            out_s[b * 128u + dv1] = o1;
                        }
                    }
                    S_dst[dv0 * 32u + lane] = sv0;
                    S_dst[dv1 * 32u + lane] = sv1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float nw_tid = (tid < 128u) ? float(L.aux3[tid]) : 0.0f;
                for (uint b = 0u; b < B; ++b) {
                    if (sg < 4u) {
                        float ov = out_s[b * 128u + tid];
                        float sg_sq = simd_sum(ov * ov);
                        if (lane == 0u) s_aux[sg] = sg_sq;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        float tot = (s_aux[0] + s_aux[1]) + (s_aux[2] + s_aux[3]);
                        s_scalar = rsqrt(tot / 128.0f + args.eps);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 4u) {
                        const ulong idx = (ulong)b * 4096u + hv * 128u + tid;
                        half hv_out = half(out_s[b * 128u + tid] * s_scalar * nw_tid * silu_f(sc.z[idx]));
                        sc.attn_half[idx] = hv_out;
                        float s32 = simd_sum(float(hv_out));
                        if (lane == 0u) s_aux[4u + sg] = s32;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 2u) {
                        sc.attn_gsum[b * 64u + hv * 2u + tid] = s_aux[4u + tid * 2u] + s_aux[4u + tid * 2u + 1u];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        } else {
            device coherent(device) half* k_cache = (device coherent(device) half*)L.state0;
            device coherent(device) half* v_cache = (device coherent(device) half*)L.state1;
            threadgroup float* s_flt = (threadgroup float*)s_xh; // 8 KB <= 12 KB

            if (args.stage_mask & 2u) for (uint work = tgid; work < 18u * B; work += num_tgs) {
                const uint b = work / 18u;
                const uint head_id = work - b * 18u;
                const bool is_q = (head_id < 16u);
                const uint h = is_q ? head_id : (head_id - 16u);
                const uint rope_pos = args.start_pos + b;
                const uint cache_pos = args.start_pos + b;

                float v = is_q ? sc.qkv[(ulong)b * 8192u + h * 512u + tid] : sc.k_tmp[(ulong)b * 512u + h * 256u + tid];
                float s_sq = simd_sum(v * v);
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_scalar = rsqrt(tot / 256.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float nw = is_q ? float(L.aux0[tid]) : float(L.aux1[tid]);
                s_flt[tid] = v * s_scalar * nw;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float out_v = s_flt[tid];
                if (tid < 32u) {
                    float ang = float(rope_pos) * ROPE_INV_FREQ[tid];
                    out_v = s_flt[tid] * cos(ang) - s_flt[tid + 32u] * sin(ang);
                } else if (tid < 64u) {
                    uint idx = tid - 32u;
                    float ang = float(rope_pos) * ROPE_INV_FREQ[idx];
                    out_v = s_flt[tid] * cos(ang) + s_flt[idx] * sin(ang);
                }
                if (is_q) {
                    sc.q_rope[(ulong)b * 4096u + h * 256u + tid] = out_v;
                } else {
                    const ulong coff = ((ulong)h * (ulong)args.max_seq + (ulong)cache_pos) * 256u + (ulong)tid;
#if Q36_KV_Q4
                    float vv = sc.v_tmp[(ulong)b * 512u + h * 256u + tid];
                    float k_min = clamp(simd_min(out_v), -65000.0f, 65000.0f);
                    float k_max = clamp(simd_max(out_v), -65000.0f, 65000.0f);
                    float v_min = clamp(simd_min(vv), -65000.0f, 65000.0f);
                    float v_max = clamp(simd_max(vv), -65000.0f, 65000.0f);
                    half k_sc_h = half((k_max - k_min > 1e-12f) ? ((k_max - k_min) * (1.0f / 15.0f)) : 0.0f);
                    half k_mn_h = half(k_min);
                    half v_sc_h = half((v_max - v_min > 1e-12f) ? ((v_max - v_min) * (1.0f / 15.0f)) : 0.0f);
                    half v_mn_h = half(v_min);
                    float k_inv = (float(k_sc_h) > 1e-12f) ? (1.0f / float(k_sc_h)) : 0.0f;
                    float v_inv = (float(v_sc_h) > 1e-12f) ? (1.0f / float(v_sc_h)) : 0.0f;
                    uint k_q = (uint)rint(clamp((out_v - float(k_mn_h)) * k_inv, 0.0f, 15.0f));
                    uint v_q = (uint)rint(clamp((vv - float(v_mn_h)) * v_inv, 0.0f, 15.0f));
                    uint k_q_hi = simd_shuffle_xor(k_q, 1u);
                    uint v_q_hi = simd_shuffle_xor(v_q, 1u);
                    if ((tid & 1u) == 0u) {
                        const ulong boff = ((ulong)h * (ulong)args.max_seq + (ulong)cache_pos) * 128ul + (ulong)(tid >> 1);
                        ((device coherent(device) uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                        ((device coherent(device) uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
                    }
                    if (lane == 0u) {
                        const ulong sc_base = 2ul * (ulong)args.max_seq * 128ul;
                        const ulong soff = ((ulong)h * (ulong)args.max_seq + (ulong)cache_pos) * 8ul + (ulong)sg;
                        ((device coherent(device) half2*)((device coherent(device) uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                        ((device coherent(device) half2*)((device coherent(device) uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
                    }
#elif Q36_KV_INT8
                    float vv = sc.v_tmp[(ulong)b * 512u + h * 256u + tid];
                    float k_am = simd_max(fabs(out_v));
                    if (lane == 0u) s_aux[sg] = k_am;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float km = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_scalar = km;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float k_max = s_scalar;
                    float v_am = simd_max(fabs(vv));
                    if (lane == 0u) s_aux[sg] = v_am;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        float vm = simd_max((lane < 8u) ? s_aux[lane] : 0.0f);
                        if (lane == 0u) s_scalar = vm;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float v_max = s_scalar;
                    float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                    float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                    ((device coherent(device) char*)k_cache)[coff] = (char)rint(clamp(out_v * k_inv, -127.0f, 127.0f));
                    ((device coherent(device) char*)v_cache)[coff] = (char)rint(clamp(vv * v_inv, -127.0f, 127.0f));
                    if (tid == 0u) {
                        const ulong sc_base = 2ul * (ulong)args.max_seq * 256ul;
                        const ulong soff = (ulong)h * (ulong)args.max_seq + (ulong)cache_pos;
                        ((device coherent(device) float*)((device coherent(device) uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
                        ((device coherent(device) float*)((device coherent(device) uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
                    }
#else
                    k_cache[coff] = half(out_v);
                    v_cache[coff] = half(sc.v_tmp[(ulong)b * 512u + h * 256u + tid]);
#endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            if (args.stage_mask & 2u) for (uint work = tgid; work < 16u * B; work += num_tgs) {
                const uint b = work >> 4;
                const uint hq = work & 15u;
                const uint hkv = hq >> 3;
                const float scale = 0.0625f;
                const uint seq_len = args.start_pos + b + 1u;

                device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.q_rope + (ulong)b * 4096u + hq * 256u + lane * 8u);
                const float4 q0 = qp[0], q1 = qp[1];

                float m_local = -INFINITY;
                float l_local = 0.0f;
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                const ulong kv_base = (ulong)hkv * (ulong)args.max_seq * 256u;
#if Q36_KV_Q4
                const ulong kv_sc_base = 2ul * (ulong)args.max_seq * 128ul;
                device const coherent(device) half2* k_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)k_cache + kv_sc_base);
                device const coherent(device) half2* v_scales = (device const coherent(device) half2*)((device const coherent(device) uchar*)v_cache + kv_sc_base);
#elif Q36_KV_INT8
                const ulong kv_sc_base = 2ul * (ulong)args.max_seq * 256ul;
                device const coherent(device) float* k_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)k_cache + kv_sc_base);
                device const coherent(device) float* v_scales = (device const coherent(device) float*)((device const coherent(device) uchar*)v_cache + kv_sc_base);
#endif

                for (uint t = sg; t < seq_len; t += 8u) {
                    const ulong toff = kv_base + (ulong)t * 256u + (ulong)(lane * 8u);
#if Q36_KV_Q4
                    const ulong voff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 32ul + (ulong)lane;
                    const ulong soff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 8ul + (ulong)(lane >> 2);
                    uchar4 kpk = ((device const coherent(device) uchar4*)k_cache)[voff];
                    uchar4 vpk = ((device const coherent(device) uchar4*)v_cache)[voff];
                    float4 k0, k1, v0, v1;
                    q36s_kv_unpack_pair(kpk, k_scales[soff], k0, k1);
                    q36s_kv_unpack_pair(vpk, v_scales[soff], v0, v1);
                    float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
                    float m_new = max(m_local, score);
                    float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                    float p = exp(score - m_new);
                    l_local = l_local * alpha + p;
                    a0 = a0 * alpha + v0 * p;
                    a1 = a1 * alpha + v1 * p;
                    m_local = m_new;
#elif Q36_KV_INT8
                    device const coherent(device) char4* kp = (device const coherent(device) char4*)((device const coherent(device) char*)k_cache + toff);
                    device const coherent(device) char4* vp = (device const coherent(device) char4*)((device const coherent(device) char*)v_cache + toff);
                    const ulong soff = (ulong)hkv * (ulong)args.max_seq + (ulong)t;
                    float score = simd_sum(dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]))) * (scale * k_scales[soff]);
                    float m_new = max(m_local, score);
                    float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
                    float p = exp(score - m_new);
                    l_local = l_local * alpha + p;
                    float pv = p * v_scales[soff];
                    a0 = a0 * alpha + float4(vp[0]) * pv;
                    a1 = a1 * alpha + float4(vp[1]) * pv;
                    m_local = m_new;
#else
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
#endif
                }
                if (lane == 0u) { s_aux[sg] = m_local; s_aux[8u + sg] = l_local; }
                ((threadgroup float4*)(s_flt + sg * 256u + lane * 8u))[0] = a0;
                ((threadgroup float4*)(s_flt + sg * 256u + lane * 8u))[1] = a1;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float m_global = -INFINITY;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) { if (s_aux[8u + s] > 0.0f) m_global = max(m_global, s_aux[s]); }
                float l_global = 0.0f, val_sum = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    if (s_aux[8u + s] > 0.0f) {
                        float w = exp(s_aux[s] - m_global);
                        l_global += s_aux[8u + s] * w;
                        val_sum += s_flt[s * 256u + tid] * w;
                    }
                }
                const ulong a_idx = (ulong)b * 4096u + hq * 256u + tid;
                half hv_out = half((val_sum / l_global) * sigmoid_f(sc.qkv[(ulong)b * 8192u + hq * 512u + 256u + tid]));
                sc.attn_half[a_idx] = hv_out;
                float s32 = simd_sum(float(hv_out));
                if (lane == 0u) s_aux[16u + sg] = s32;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 4u) sc.attn_gsum[b * 64u + hq * 4u + tid] = s_aux[16u + tid * 2u] + s_aux[16u + tid * 2u + 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        // --------------------------------------------------------------------
        // STAGE C: 2-pass K=2048 2-row/SG out_proj reading 100% from 24 KB s_xh!
        // --------------------------------------------------------------------
        if (args.stage_mask & 4u) for (uint half_k = 0u; half_k < 2u; ++half_k) {
            for (uint b = 0u; b < B; ++b) {
                device const coherent(device) half4* src = (device const coherent(device) half4*)(sc.attn_half + (ulong)b * 4096u + half_k * 2048u);
                threadgroup half4* dst = (threadgroup half4*)(s_xh + b * 2048u);
                dst[tid]        = src[tid];
                dst[tid + 256u] = src[tid + 256u];
                if (tid < 32u) s_gsum[b * 32u + tid] = sc.attn_gsum[b * 64u + half_k * 32u + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint g = half_k * 32u + lane;
            const uint w_off = 256u + g * 32u;
            for (uint row0 = global_sg * 2u; row0 < 2048u; row0 += total_sgs * 2u) {
                device const uchar* p0 = L.out_p + (ulong)row0 * (64ul * Q36_NE_GB);
                device const uchar* p1 = p0 + (64ul * Q36_NE_GB);
                bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                float d0[6], d1[6];
#if Q36_NE_BITS == 8u
                acc_q8_2rows_b6_h4_tg(p0 + 256u + g * 64u, p1 + 256u + g * 64u, s_xh, lane * 64u, B, 0x3Fu, d0, d1);
#else
                uint4 w0a = *(device const uint4*)(p0 + w_off);
                uint4 w1a = *(device const uint4*)(p1 + w_off);
                uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);
                acc_8words_2rows_b6_h4_tg(w0a, w0b, w1a, w1b, s_xh, lane * 64u, B, 0x3Fu, d0, d1);
#endif
                for (uint b = 0u; b < B; ++b) {
                    const float sum_x = s_gsum[b * 32u + lane];
                    float o0 = simd_sum(fma(sc0, d0[b], bi0 * sum_x));
                    float o1 = simd_sum(fma(sc1, d1[b], bi1 * sum_x));
                    if (lane == 0u) {
                        const ulong hoff = (ulong)b * 2048u + row0;
                        sc.hidden[hoff]      += o0;
                        sc.hidden[hoff + 1u] += o1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE D: post_attention_layernorm -> s_xh[B, 2048] + Single-Pass Q8 Router!
        // --------------------------------------------------------------------
        if (args.stage_mask & 8u) {
            const uint g_n = tid >> 3;
            const uint sub = tid & 7u;
            const uint off = g_n * 64u + sub * 8u;
            device const bfloat4* wp = (device const bfloat4*)(L.post_attention_layernorm + off);
            const float4 w0 = float4(wp[0]);
            const float4 w1 = float4(wp[1]);

            for (uint b = 0u; b < B; ++b) {
                device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden + (ulong)b * 2048u + off);
                float4 v0 = xp[0], v1 = xp[1];
                float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
                if (lane == 0u) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                    if (lane == 0u) s_scalar = rsqrt(tot / 2048.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                half4 h0 = half4(v0 * s_scalar * w0);
                half4 h1 = half4(v1 * s_scalar * w1);
                ((threadgroup half4*)(s_xh + b * 2048u + off))[0] = h0;
                ((threadgroup half4*)(s_xh + b * 2048u + off))[1] = h1;

                float4 s4 = float4(h0) + float4(h1);
                float gpart = (s4.x + s4.y) + (s4.z + s4.w);
                gpart += simd_shuffle_xor(gpart, 1);
                gpart += simd_shuffle_xor(gpart, 2);
                gpart += simd_shuffle_xor(gpart, 4);
                if (sub == 0u) s_gsum[b * 32u + g_n] = gpart;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint row = sg * num_tgs + tgid; row < ROUTER_ROWS; row += total_sgs) {
                const uint g = lane;
                device const uchar* rp = L.router_p + (ulong)row * 2176u;
                bfloat2 sb = ((device const bfloat2*)rp)[g];
                device const uint4* rwp = (device const uint4*)(rp + 128u + g * 64u);
                const uint4 qw0 = rwp[0], qw1 = rwp[1], qw2 = rwp[2], qw3 = rwp[3];
                const float sc_w = float(sb.x), bi_w = float(sb.y);

                float d_b[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                threadgroup const half4* xp0 = (threadgroup const half4*)(s_xh + 0u * 2048u + g * 64u);
                threadgroup const half4* xp1 = (threadgroup const half4*)(s_xh + 1u * 2048u + g * 64u);
                threadgroup const half4* xp2 = (threadgroup const half4*)(s_xh + 2u * 2048u + g * 64u);
                threadgroup const half4* xp3 = (threadgroup const half4*)(s_xh + 3u * 2048u + g * 64u);
                threadgroup const half4* xp4 = (threadgroup const half4*)(s_xh + 4u * 2048u + g * 64u);
                threadgroup const half4* xp5 = (threadgroup const half4*)(s_xh + 5u * 2048u + g * 64u);
                uint qwords[16] = {
                    qw0.x, qw0.y, qw0.z, qw0.w,
                    qw1.x, qw1.y, qw1.z, qw1.w,
                    qw2.x, qw2.y, qw2.z, qw2.w,
                    qw3.x, qw3.y, qw3.z, qw3.w
                };
                for (uint j = 0u; j < 16u; ++j) {
                    half4 qh = half4(as_type<uchar4>(qwords[j]));
                    d_b[0] += float(dot(qh, xp0[j]));
                    if (B > 1u) d_b[1] += float(dot(qh, xp1[j]));
                    if (B > 2u) d_b[2] += float(dot(qh, xp2[j]));
                    if (B > 3u) d_b[3] += float(dot(qh, xp3[j]));
                    if (B > 4u) d_b[4] += float(dot(qh, xp4[j]));
                    if (B > 5u) d_b[5] += float(dot(qh, xp5[j]));
                }
                for (uint b = 0u; b < B; ++b) {
                    float res = simd_sum(fma(sc_w, d_b[b], bi_w * s_gsum[b * 32u + g]));
                    if (lane == 0u) {
                        if (row == NUM_EXPERTS) sc.shared_logit[b] = res;
                        else                    sc.router_logits[b * NUM_EXPERTS + row] = res;
                    }
                }
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE E: Single-TG (tgid==0) PARALLEL-B Top-K + Dedup + Optional MoE-Spec!
        // --------------------------------------------------------------------
        if ((args.stage_mask & 16u) && tgid == 0u) {
            threadgroup uint*  top_i = (threadgroup uint*)s_probs;
            threadgroup float* top_v = s_probs + (6u * TOP_K);
            if (sg < B) {
                const uint b = sg;
                float vals[EXP_REGS_PER_LANE];
                #pragma unroll
                for (uint r = 0u; r < EXP_REGS_PER_LANE; ++r) {
                    vals[r] = sc.router_logits[b * NUM_EXPERTS + r * 32u + lane];
                }
                for (uint k = 0u; k < TOP_K; ++k) {
                    float bv = vals[0];
                    uint  bi = lane;
                    #pragma unroll
                    for (uint r = 1u; r < EXP_REGS_PER_LANE; ++r) {
                        float vr = vals[r];
                        uint  ir = r * 32u + lane;
                        if (vr > bv) { bv = vr; bi = ir; }
                    }
                    for (uint off = 16u; off > 0u; off >>= 1) {
                        float ov = simd_shuffle_xor(bv, off);
                        uint  oi = simd_shuffle_xor(bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) {
                        top_i[b * TOP_K + k] = bi;
                        top_v[b * TOP_K + k] = bv;
                    }
                    if ((bi & 31u) == lane) {
                        vals[bi >> 5] = -INFINITY;
                    }
                }
                if (lane == 0u) {
                    float m = top_v[b * TOP_K];
                    float wsum = 0.0f;
                    float ex[TOP_K];
                    #pragma unroll
                    for (uint k = 0u; k < TOP_K; ++k) { ex[k] = exp(top_v[b * TOP_K + k] - m); wsum += ex[k]; }
                    float inv_w = 1.0f / wsum;
                    #pragma unroll
                    for (uint k = 0u; k < TOP_K; ++k) sc.top_weights[b * NUM_SLOTS + k] = ex[k] * inv_w;
                    sc.top_weights[b * NUM_SLOTS + TOP_K] = sigmoid_f(sc.shared_logit[b]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint nu = 0u;
                for (uint b = 0u; b < B; ++b) {
                    for (uint k = 0u; k < TOP_K; ++k) {
                        uint idx = top_i[b * TOP_K + k];
                        uint u = 0u;
                        for (; u < nu; ++u) {
                            if (s_exp_id[u] == idx) break;
                        }
                        if (u == nu) {
                            s_exp_id[u] = idx;
                            s_exp_mask[u] = (1u << b);
                            s_exp_slots[u] = (k << (b * 4u));
                            nu += 1u;
                        } else {
                            s_exp_mask[u] |= (1u << b);
                            s_exp_slots[u] |= (k << (b * 4u));
                        }
                    }
                }
                if constexpr (USE_BUDGET) {
                if (args.moe_budget != 0u && nu > args.moe_budget) {
                    const uint keep_n = max(args.moe_budget, TOP_K);
                    if (nu > keep_n) {
                        threadgroup float* exp_score = s_probs + (12u * TOP_K);
                        for (uint u = 0u; u < nu; ++u) {
                            float sc_u = (s_exp_mask[u] & 1u) ? 100.0f : 0.0f;
                            for (uint b = 1u; b < B; ++b) {
                                if (s_exp_mask[u] & (1u << b)) {
                                    uint ks = (s_exp_slots[u] >> (b * 4u)) & 0xFu;
                                    sc_u += sc.top_weights[b * NUM_SLOTS + ks];
                                }
                            }
                            exp_score[u] = sc_u;
                        }
                        for (uint i = 0u; i < keep_n; ++i) {
                            uint best = i;
                            float bv = exp_score[i];
                            for (uint j = i + 1u; j < nu; ++j) {
                                if (exp_score[j] > bv) { bv = exp_score[j]; best = j; }
                            }
                            if (best != i) {
                                uint ti = s_exp_id[i];    s_exp_id[i]    = s_exp_id[best];    s_exp_id[best]    = ti;
                                uint tm = s_exp_mask[i];  s_exp_mask[i]  = s_exp_mask[best];  s_exp_mask[best]  = tm;
                                uint ts = s_exp_slots[i]; s_exp_slots[i] = s_exp_slots[best]; s_exp_slots[best] = ts;
                                float tv = exp_score[i];  exp_score[i]   = exp_score[best];   exp_score[best]   = tv;
                            }
                        }
                        for (uint u = keep_n; u < nu; ++u) {
                            uint m = s_exp_mask[u];
                            uint sl = s_exp_slots[u];
                            for (uint b = 1u; b < B; ++b) {
                                if (m & (1u << b)) {
                                    uint ks = (sl >> (b * 4u)) & 0xFu;
                                    sc.top_weights[b * NUM_SLOTS + ks] = 0.0f;
                                }
                            }
                        }
                        for (uint b = 1u; b < B; ++b) {
                            float wsum = 0.0f;
                            for (uint k = 0u; k < TOP_K; ++k) wsum += sc.top_weights[b * NUM_SLOTS + k];
                            if (wsum > 1e-7f) {
                                float inv = 1.0f / wsum;
                                for (uint k = 0u; k < TOP_K; ++k) sc.top_weights[b * NUM_SLOTS + k] *= inv;
                            }
                        }
                        nu = keep_n;
                    }
                }
                }
                sc.exp_meta[255u] += nu;
                s_exp_id[nu] = NUM_EXPERTS;
                s_exp_mask[nu] = (1u << B) - 1u;
                s_exp_slots[nu] = SHARED_SLOTS_PACKED;
                nu += 1u;
                s_num_u = nu;
                sc.exp_meta[254u] = nu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < s_num_u) {
                sc.exp_meta[tid]                 = s_exp_id[tid];
                sc.exp_meta[MAX_U_B6 + tid]      = s_exp_mask[tid];
                sc.exp_meta[2u * MAX_U_B6 + tid] = s_exp_slots[tid];
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
        if (args.stage_mask & 16u) {
            if (tid == 0u) s_num_u = sc.exp_meta[254u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nu = s_num_u;
            if (tid < nu) {
                s_exp_id[tid]    = sc.exp_meta[tid];
                s_exp_mask[tid]  = sc.exp_meta[MAX_U_B6 + tid];
                s_exp_slots[tid] = sc.exp_meta[2u * MAX_U_B6 + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // --------------------------------------------------------------------
        // STAGE F: Single-Pass K=2048 TG-Coherent Deduplicated MoE Gate+Up+SwiGLU!
        //          Reads 100% from s_xh[B, 2048] already populated by Stage D!
        // --------------------------------------------------------------------
        if (args.stage_mask & 32u) {
            const uint g = lane;
            const uint w_off = 128u + g * 32u;
            const uint num_u = s_num_u;
            const uint total_grps = num_u * 64u;

            for (uint grp = tgid; grp < total_grps; grp += num_tgs) {
                const uint u = grp >> 6;
                const uint row = (grp & 63u) * 8u + sg;
                const uint eid = s_exp_id[u];
                const uint mask = s_exp_mask[u];
                const uint slots = s_exp_slots[u];
                const bool is_sh = (eid == NUM_EXPERTS);
                const ulong erow = is_sh ? (ulong)row : ((ulong)eid * 512ul + (ulong)row);

                float gd[6], ud[6];
                float gsc, gbi, usc, ubi;
                if (is_sh) {
                    device const uchar* pg = L.sh_gate_up_p + erow * (64ul * Q36_NE_GB);
                    device const uchar* pu = pg + (32ul * Q36_NE_GB);
                    bfloat2 gsb = ((device const bfloat2*)pg)[g];
                    gsc = float(gsb.x); gbi = float(gsb.y);
                    bfloat2 usb = ((device const bfloat2*)pu)[g];
                    usc = float(usb.x); ubi = float(usb.y);
#if Q36_NE_BITS == 8u
                    acc_q8_2rows_b6_h4_tg(pg + 128u + g * 64u, pu + 128u + g * 64u, s_xh, g * 64u, B, mask, gd, ud);
#else
                    uint4 gwa = *(device const uint4*)(pg + w_off);
                    uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                    uint4 uwa = *(device const uint4*)(pu + w_off);
                    uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
                    acc_8words_2rows_b6_h4_tg(gwa, gwb, uwa, uwb, s_xh, g * 64u, B, mask, gd, ud);
#endif
                } else {
#if USE_MOE_Q3
                    device const uchar* pg = L.sw_gate_up_p + erow * 1792u;
                    device const uchar* pu = pg + 896u;
                    uint4 glo = *(device const uint4*)(pg + 128u + g * 16u);
                    uint2 ghi = *(device const uint2*)(pg + 640u + g * 8u);
                    bfloat2 gsb = ((device const bfloat2*)pg)[g];
                    gsc = float(gsb.x); gbi = float(gsb.y);
                    uint4 ulo = *(device const uint4*)(pu + 128u + g * 16u);
                    uint2 uhi = *(device const uint2*)(pu + 640u + g * 8u);
                    bfloat2 usb = ((device const bfloat2*)pu)[g];
                    usc = float(usb.x); ubi = float(usb.y);
                    acc_q3_2rows_b6_h4_tg(glo, ghi, ulo, uhi, s_xh, g * 64u, B, mask, gd, ud);
#else
                    device const uchar* pg = L.sw_gate_up_p + erow * (64ul * Q36_EXP_GB);
                    device const uchar* pu = pg + (32ul * Q36_EXP_GB);
                    bfloat2 gsb = ((device const bfloat2*)pg)[g];
                    gsc = float(gsb.x); gbi = float(gsb.y);
                    bfloat2 usb = ((device const bfloat2*)pu)[g];
                    usc = float(usb.x); ubi = float(usb.y);
#if Q36_EXP_BITS == 8u
                    acc_q8_2rows_b6_h4_tg(pg + 128u + g * 64u, pu + 128u + g * 64u, s_xh, g * 64u, B, mask, gd, ud);
#else
                    uint4 gwa = *(device const uint4*)(pg + w_off);
                    uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                    uint4 uwa = *(device const uint4*)(pu + w_off);
                    uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
                    acc_8words_2rows_b6_h4_tg(gwa, gwb, uwa, uwb, s_xh, g * 64u, B, mask, gd, ud);
#endif
#endif
                }
                for (uint b = 0u; b < B; ++b) {
                    if ((mask & (1u << b)) == 0u) continue;
                    const float sum_x = s_gsum[b * 32u + g];
                    float gv = simd_sum(fma(gsc, gd[b], gbi * sum_x));
                    float uv = simd_sum(fma(usc, ud[b], ubi * sum_x));
                    if (lane == 0u) {
                        const uint k_slot = (slots >> (b * 4u)) & 0xFu;
                        sc.inter_half[((ulong)(b * NUM_SLOTS + k_slot)) * 512u + row] = half(silu_f(gv) * uv);
                    }
                }
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE G: Expert-Cooperative TG-SRAM Packed 1-Buf MoE Down (12 KB exact!)
        // --------------------------------------------------------------------
        if (args.stage_mask & 64u) {
            threadgroup float* s_inter = (threadgroup float*)s_xh; // [6, 512] = 12 KB exact!
            threadgroup float* s_igsum = s_probs;                  // [6, 8] = 48 floats
            const uint num_u = s_num_u;
            const uint total_chunks = num_u * 16u;
            const uint g_down = lane & 7u;
            const uint row_sub = lane >> 3;
            const uint w_off = 32u + g_down * 32u;

            for (uint chunk = tgid; chunk < total_chunks; chunk += num_tgs) {
                const uint u = chunk >> 4;
                const uint blk = chunk & 15u;
                const uint eid = s_exp_id[u];
                const uint mask = s_exp_mask[u];
                const uint slots = s_exp_slots[u];
                const bool is_sh = (eid == NUM_EXPERTS);

                for (uint b = 0u; b < B; ++b) {
                    if ((mask & (1u << b)) == 0u) continue;
                    const uint k_slot = (slots >> (b * 4u)) & 0xFu;
                    if (tid < 128u) {
                        const uint g8 = tid >> 4;
                        const uint sub16 = tid & 15u;
                        device const coherent(device) half4* src =
                            (device const coherent(device) half4*)(sc.inter_half + ((ulong)(b * NUM_SLOTS + k_slot)) * 512u);
                        float4 v = float4(src[tid]);
#if (Q36_NE_BITS == 4u) && (Q36_EXP_BITS == 4u)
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
#if USE_MOE_Q3
                    if (!is_sh) {
                        device const uchar* dp = dn_base + erow * 224u;
                        uint4 dlo = *(device const uint4*)(dp + 32u + g_down * 16u);
                        uint2 dhi = *(device const uint2*)(dp + 160u + g_down * 8u);
                        bfloat2 dsb = ((device const bfloat2*)dp)[g_down];
                        const float dsc = float(dsb.x), dbi = float(dsb.y);
                        for (uint b = 0u; b < B; ++b) {
                            if ((mask & (1u << b)) == 0u) continue;
                            const uint k_slot = (slots >> (b * 4u)) & 0xFu;
                            threadgroup const float4* ip = (threadgroup const float4*)(s_inter + b * 512u + g_down * 64u);
                            float d = acc_q3_64_f4_tg(dlo, dhi, ip);
                            float val = fma(dsc, d, dbi * s_igsum[b * 8u + g_down]);
                            val += simd_shuffle_xor(val, 1);
                            val += simd_shuffle_xor(val, 2);
                            val += simd_shuffle_xor(val, 4);
                            if (g_down == 0u) {
                                sc.down_tmp[((ulong)(b * NUM_SLOTS + k_slot)) * 2048u + row] = val;
                            }
                        }
                        continue;
                    }
#endif
                    device const uchar* dp = dn_base + erow * (is_sh ? (8ul * Q36_NE_GB) : (8ul * Q36_EXP_GB));
                    bfloat2 dsb = ((device const bfloat2*)dp)[g_down];
                    const float dsc = float(dsb.x), dbi = float(dsb.y);
#if (Q36_NE_BITS == 4u) && (Q36_EXP_BITS == 4u)
                    uint4 dwa = *(device const uint4*)(dp + w_off);
                    uint4 dwb = *(device const uint4*)(dp + w_off + 16u);
#endif
                    for (uint b = 0u; b < B; ++b) {
                        if ((mask & (1u << b)) == 0u) continue;
                        const uint k_slot = (slots >> (b * 4u)) & 0xFu;
                        threadgroup const float4* ip = (threadgroup const float4*)(s_inter + b * 512u + g_down * 64u);
                        float d;
#if (Q36_NE_BITS == 4u) && (Q36_EXP_BITS == 4u)
                        d = acc_8words_f4_tg(dwa, dwb, ip);
#else
                        if (is_sh) {
#if Q36_NE_BITS == 8u
                            d = acc_q8_group_f4_tg(dp + 32u + g_down * 64u, ip);
#else
                            d = acc_q4_group_unscaled_f4_tg(dp + 32u + g_down * 32u, ip);
#endif
                        } else {
#if Q36_EXP_BITS == 8u
                            d = acc_q8_group_f4_tg(dp + 32u + g_down * 64u, ip);
#else
                            d = acc_q4_group_unscaled_f4_tg(dp + 32u + g_down * 32u, ip);
#endif
                        }
#endif
                        float val = fma(dsc, d, dbi * s_igsum[b * 8u + g_down]);
                        val += simd_shuffle_xor(val, 1);
                        val += simd_shuffle_xor(val, 2);
                        val += simd_shuffle_xor(val, 4);
                        if (g_down == 0u) {
                            sc.down_tmp[((ulong)(b * 9u + k_slot)) * 2048u + row] = val;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE H: ONLY tgid < B reduces 9 MoE slots -> hidden + next RMSNorm
        // --------------------------------------------------------------------
        if ((args.stage_mask & 128u) && tgid < B) {
            const uint b = tgid;
            const uint g = tid >> 3;
            const uint sub = tid & 7u;
            const uint off = g * 64u + sub * 8u;

            device coherent(device) float4* hp = (device coherent(device) float4*)(sc.hidden + (ulong)b * 2048u + off);
            float4 v0 = hp[0], v1 = hp[1];
            for (uint k = 0u; k < NUM_SLOTS; ++k) {
                const float wk = sc.top_weights[b * NUM_SLOTS + k];
                if constexpr (USE_BUDGET) {
                    if (wk == 0.0f) continue;
                }
                device const coherent(device) float4* dp = (device const coherent(device) float4*)(sc.down_tmp + ((ulong)(b * NUM_SLOTS + k) * 2048u) + off);
                v0 = fma(dp[0], float4(wk), v0);
                v1 = fma(dp[1], float4(wk), v1);
            }
            hp[0] = v0; hp[1] = v1;

            float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
            if (lane == 0u) s_aux[sg] = s_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 8u) ? s_aux[lane] : 0.0f);
                if (lane == 0u) s_scalar = rsqrt(tot / 2048.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool is_last = (layer + 1u == args.num_layers);
            device const bfloat* norm_w = is_last ? sc.final_norm_w : layers[layer + 1u].input_layernorm;
            device const bfloat4* wp = (device const bfloat4*)(norm_w + off);
            float4 n0 = v0 * s_scalar * float4(wp[0]);
            float4 n1 = v1 * s_scalar * float4(wp[1]);

            if (is_last) {
                half4 h0 = half4(n0);
                half4 h1 = half4(n1);
                device coherent(device) half4* sp = (device coherent(device) half4*)((device coherent(device) half*)sc.final_scaled + (ulong)b * 2048u + off);
                sp[0] = h0;
                sp[1] = h1;
                float4 s4 = float4(h0) + float4(h1);
                float gpart = (s4.x + s4.y) + (s4.z + s4.w);
                gpart += simd_shuffle_xor(gpart, 1);
                gpart += simd_shuffle_xor(gpart, 2);
                gpart += simd_shuffle_xor(gpart, 4);
                if (sub == 0u) sc.final_gsum[b * 32u + g] = gpart;
            } else {
                half4 h0 = half4(n0);
                half4 h1 = half4(n1);
                device coherent(device) half4* np = (device coherent(device) half4*)(sc.x_norm_half + (ulong)b * 2048u + off);
                np[0] = h0; np[1] = h1;
                float4 s4 = float4(h0) + float4(h1);
                float gpart = (s4.x + s4.y) + (s4.z + s4.w);
                gpart += simd_shuffle_xor(gpart, 1);
                gpart += simd_shuffle_xor(gpart, 2);
                gpart += simd_shuffle_xor(gpart, 4);
                if (sub == 0u) sc.x_gsum[b * 32u + g] = gpart;
            }
        }
        if (layer + 1u < args.num_layers) {
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }
    }
}

template [[host_name("qwen36_persistent_verify_b6")]]
kernel void qwen36_persistent_verify_b6_tpl<false>(
    device const SpecLayerDesc*          layers [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr [[buffer(1)]],
    device coherent(device) GridBarrier* bar    [[buffer(2)]],
    constant SpecRunArgs&                args   [[buffer(3)]],
    uint tgid                                   [[threadgroup_position_in_grid]],
    uint num_tgs                                [[threadgroups_per_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint sg                                     [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]]
);

template [[host_name("qwen36_persistent_verify_b6_budget")]]
kernel void qwen36_persistent_verify_b6_tpl<true>(
    device const SpecLayerDesc*          layers [[buffer(0)]],
    device const SpecScratchDesc*        sc_ptr [[buffer(1)]],
    device coherent(device) GridBarrier* bar    [[buffer(2)]],
    constant SpecRunArgs&                args   [[buffer(3)]],
    uint tgid                                   [[threadgroup_position_in_grid]],
    uint num_tgs                                [[threadgroups_per_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint sg                                     [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]]
);

// ============================================================================
// 2. Zero-Loop Packed 1-Buffer Multi-Token lm_head (full occupancy, 0 TG SRAM!)
//    Grid: (ceil(V / 8), 1, 1), TG: (256, 1, 1) -> 8 SGs x 1 row/SG!
// ============================================================================
struct SpecLmHeadArgs {
    uint vocab_size;
    uint B;
};

template<uint MAX_B>
kernel void q4_lm_head_prescaled_tpl(
    device const uchar*  packed   [[buffer(0)]],
    device const half*   x_half   [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        logits   [[buffer(3)]],
    constant SpecLmHeadArgs& args [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.vocab_size) return;

    const uint g = lane;
    device const uchar* p = packed + (ulong)row * (32ul * Q36_NE_GB);
    bfloat2 sb = ((device const bfloat2*)p)[g];
    const float sc_w = float(sb.x), bi_w = float(sb.y);

    const uint B = args.B;
    const ulong V = (ulong)args.vocab_size;
    device const half4* xb0 = (device const half4*)(x_half + g * 64u);

    float ds[MAX_B];
    #pragma unroll
    for (uint b = 0u; b < MAX_B; ++b) ds[b] = 0.0f;

#if Q36_NE_BITS == 8u
    device const uchar4* q = (device const uchar4*)(p + 128u + g * 64u);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        float4 qv = float4(q[i]);
        ds[0] += dot(qv, float4(xb0[i]));
        if (B > 1u) ds[1] += dot(qv, float4(xb0[512u + i]));
        if (B > 2u) ds[2] += dot(qv, float4(xb0[1024u + i]));
        if (B > 3u) ds[3] += dot(qv, float4(xb0[1536u + i]));
        if constexpr (MAX_B > 4u) {
            if (B > 4u) ds[4] += dot(qv, float4(xb0[2048u + i]));
            if (B > 5u) ds[5] += dot(qv, float4(xb0[2560u + i]));
        }
    }
#else
    uint4 wa = *(device const uint4*)(p + 128u + g * 32u);
    uint4 wb = *(device const uint4*)(p + 128u + g * 32u + 16u);
    uint ws[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        half4 qa, qb;
        unpack_q4_word_h4(ws[j], qa, qb);
        const uint k0 = j * 2u;
        const uint k1 = k0 + 1u;
        ds[0] += float(dot(qa, xb0[k0]) + dot(qb, xb0[k1]));
        if (B > 1u) ds[1] += float(dot(qa, xb0[512u + k0]) + dot(qb, xb0[512u + k1]));
        if (B > 2u) ds[2] += float(dot(qa, xb0[1024u + k0]) + dot(qb, xb0[1024u + k1]));
        if (B > 3u) ds[3] += float(dot(qa, xb0[1536u + k0]) + dot(qb, xb0[1536u + k1]));
        if constexpr (MAX_B > 4u) {
            if (B > 4u) ds[4] += float(dot(qa, xb0[2048u + k0]) + dot(qb, xb0[2048u + k1]));
            if (B > 5u) ds[5] += float(dot(qa, xb0[2560u + k0]) + dot(qb, xb0[2560u + k1]));
        }
    }
#endif

    for (uint b = 0; b < B; ++b) {
        float o = simd_sum(fma(sc_w, ds[b], bi_w * x_gsum[b * 32u + g]));
        if (lane == 0u) logits[(ulong)b * V + (ulong)row] = o;
    }
}

template [[host_name("q4_lm_head_prescaled_b")]]
kernel void q4_lm_head_prescaled_tpl<4u>(
    device const uchar*  packed   [[buffer(0)]],
    device const half*   x_half   [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        logits   [[buffer(3)]],
    constant SpecLmHeadArgs& args [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
);

template [[host_name("q4_lm_head_prescaled_b6")]]
kernel void q4_lm_head_prescaled_tpl<6u>(
    device const uchar*  packed   [[buffer(0)]],
    device const half*   x_half   [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        logits   [[buffer(3)]],
    constant SpecLmHeadArgs& args [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
);

kernel void argmax_vocab_part_b(
    device const float* logits    [[buffer(0)]],
    device float*       part_val  [[buffer(1)]],
    device uint*        part_idx  [[buffer(2)]],
    constant SpecLmHeadArgs& args [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    const uint b = tgid.y;
    const uint V = args.vocab_size;
    device const float* row = logits + (ulong)b * V;

    float best_v = -INFINITY;
    uint best_i = 0u;
    const uint start = tgid.x * 256u + tid;
    const uint stride = 64u * 256u;
    for (uint i = start; i < V; i += stride) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sg_v[0]; uint bi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > bv || (sg_v[s] == bv && sg_i[s] < bi)) { bv = sg_v[s]; bi = sg_i[s]; }
        }
        part_val[b * 64u + tgid.x] = bv;
        part_idx[b * 64u + tgid.x] = bi;
    }
}

kernel void argmax_vocab_final_b(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device uint*        out_id   [[buffer(2)]],
    device float*       out_val  [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup float vs[64];
    threadgroup uint  is[64];
    const uint b = tgid.y;
    vs[tid] = part_val[b * 64u + tid];
    is[tid] = part_idx[b * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = vs[0]; uint bi = is[0];
        for (uint i = 1u; i < 64u; ++i) {
            if (vs[i] > bv || (vs[i] == bv && is[i] < bi)) { bv = vs[i]; bi = is[i]; }
        }
        out_id[b] = bi;
        out_val[b] = bv;
    }
}

// ============================================================================
// 4. 1-Dispatch Exact Partial-Accept DeltaNet Commit Across ALL 30 Linear Layers!
// ============================================================================
struct CommitArgs {
    uint num_accept;
    uint start_pos;
    uint path_packed; // 4-bit slot indices: s0 | (s1<<4) | (s2<<8) | (s3<<12)
    uint _pad;
};

struct CommitLinearDesc {
    device const bfloat* conv_w;
    device const bfloat* a_log;
    device const bfloat* dt_bias;
    device const float*  conv_state_src;
    device float*        conv_state_dst;
    device float*        rec_state;
    device const float*  replay_qkv;
    device const float*  replay_ab;
};

kernel void deltanet_commit_all30(
    device const CommitLinearDesc* descs [[buffer(0)]],
    constant CommitArgs&           args  [[buffer(1)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float k_s[6 * 128];
    threadgroup float v_s[6 * 128];
    threadgroup float g_s[6];
    threadgroup float beta_s[6];
    threadgroup float s_aux[8];

    const uint hv = tgid.x;
    const uint dl = tgid.y;
    const uint hk = hv >> 1;
    const uint N = args.num_accept;
    if (N == 0u) return;

    device const CommitLinearDesc& D = descs[dl];

    if (tid < 128u) {
        const uint q_idx = hk * 128u + tid;
        const uint k_idx = 2048u + hk * 128u + tid;
        const uint v_idx = 4096u + hv * 128u + tid;

        device const float* q_src = D.conv_state_src + q_idx * 4u;
        float q_ring[4] = { q_src[0], q_src[1], q_src[2], q_src[3] };

        device const float* k_src = D.conv_state_src + k_idx * 4u;
        device const bfloat* kw = D.conv_w + k_idx * 4u;
        float kh0 = k_src[args.start_pos & 3u];
        float kh1 = k_src[(args.start_pos + 1u) & 3u];
        float kh2 = k_src[(args.start_pos + 2u) & 3u];
        float k_ring[4] = { k_src[0], k_src[1], k_src[2], k_src[3] };

        device const float* v_src = D.conv_state_src + v_idx * 4u;
        device const bfloat* vw = D.conv_w + v_idx * 4u;
        float vh0 = v_src[args.start_pos & 3u];
        float vh1 = v_src[(args.start_pos + 1u) & 3u];
        float vh2 = v_src[(args.start_pos + 2u) & 3u];
        float v_ring[4] = { v_src[0], v_src[1], v_src[2], v_src[3] };

        for (uint b = 0; b < N; ++b) {
            const uint slot = (args.path_packed >> (b * 4u)) & 0xFu;
            const uint sw = (args.start_pos + b + 3u) & 3u;
            if ((hv & 1u) == 0u) {
                float q_new = D.replay_qkv[(ulong)slot * 8192u + q_idx];
                if (sw == 0u) q_ring[0] = q_new; else if (sw == 1u) q_ring[1] = q_new;
                else if (sw == 2u) q_ring[2] = q_new; else q_ring[3] = q_new;
            }

            float k_new = D.replay_qkv[(ulong)slot * 8192u + k_idx];
            k_s[b * 128u + tid] = silu_f(fma(kh0, float(kw[0]), fma(kh1, float(kw[1]), fma(kh2, float(kw[2]), k_new * float(kw[3])))));
            kh0 = kh1; kh1 = kh2; kh2 = k_new;
            if (sw == 0u) k_ring[0] = k_new; else if (sw == 1u) k_ring[1] = k_new; else if (sw == 2u) k_ring[2] = k_new; else k_ring[3] = k_new;

            float v_new = D.replay_qkv[(ulong)slot * 8192u + v_idx];
            v_s[b * 128u + tid] = silu_f(fma(vh0, float(vw[0]), fma(vh1, float(vw[1]), fma(vh2, float(vw[2]), v_new * float(vw[3])))));
            vh0 = vh1; vh1 = vh2; vh2 = v_new;
            if (sw == 0u) v_ring[0] = v_new; else if (sw == 1u) v_ring[1] = v_new; else if (sw == 2u) v_ring[2] = v_new; else v_ring[3] = v_new;
        }

        if ((hv & 1u) == 0u) {
            device float* q_dst = D.conv_state_dst + q_idx * 4u;
            device float* k_dst = D.conv_state_dst + k_idx * 4u;
            q_dst[0] = q_ring[0]; q_dst[1] = q_ring[1]; q_dst[2] = q_ring[2]; q_dst[3] = q_ring[3];
            k_dst[0] = k_ring[0]; k_dst[1] = k_ring[1]; k_dst[2] = k_ring[2]; k_dst[3] = k_ring[3];
        }
        device float* v_dst = D.conv_state_dst + v_idx * 4u;
        v_dst[0] = v_ring[0]; v_dst[1] = v_ring[1]; v_dst[2] = v_ring[2]; v_dst[3] = v_ring[3];
    }
    if (tid < N) {
        const uint slot = (args.path_packed >> (tid * 4u)) & 0xFu;
        const float a_val = D.replay_ab[slot * 64u + hv];
        const float b_val = D.replay_ab[slot * 64u + 32u + hv];
        g_s[tid]    = exp(-exp(float(D.a_log[hv])) * softplus_f(a_val + float(D.dt_bias[hv])));
        beta_s[tid] = sigmoid_f(b_val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0; b < N; ++b) {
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

    device float4* S_head = (device float4*)(D.rec_state + (ulong)hv * (128u * 128u));
    for (uint blk = 0; blk < 4u; ++blk) {
        const uint dv0 = blk * 32u + sg;
        const uint dv1 = blk * 32u + 8u + sg;
        const uint dv2 = blk * 32u + 16u + sg;
        const uint dv3 = blk * 32u + 24u + sg;
        float4 sv0 = S_head[dv0 * 32u + lane];
        float4 sv1 = S_head[dv1 * 32u + lane];
        float4 sv2 = S_head[dv2 * 32u + lane];
        float4 sv3 = S_head[dv3 * 32u + lane];

        for (uint b = 0; b < N; ++b) {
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
