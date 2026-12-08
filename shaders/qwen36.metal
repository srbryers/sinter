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
#ifndef B1_SBUF_FLOATS
#define B1_SBUF_FLOATS 2304u
#endif
#ifndef Q36_NE_BITS
#define Q36_NE_BITS 4u
#endif
#ifndef Q36_EXP_BITS
#define Q36_EXP_BITS 4u
#endif
#ifndef Q36_KV_INT8
#define Q36_KV_INT8 0
#endif
#ifndef Q36_KV_Q4
#define Q36_KV_Q4 0
#endif

inline void q36_kv_unpack_pair(uchar4 pk, half2 sm, thread float4& v0, thread float4& v1) {
    const float sc = float(sm.x);
    const float mn = float(sm.y);
    v0 = float4(float(pk.x & 0xFu), float(pk.x >> 4), float(pk.y & 0xFu), float(pk.y >> 4)) * sc + mn;
    v1 = float4(float(pk.z & 0xFu), float(pk.z >> 4), float(pk.w & 0xFu), float(pk.w >> 4)) * sc + mn;
}
#define Q36_NE_GB   ((Q36_NE_BITS  == 8u) ? 68ul : 36ul)
#define Q36_NE_WS   ((Q36_NE_BITS  == 8u) ? 64u  : 32u)
#define Q36_EXP_GB  ((Q36_EXP_BITS == 8u) ? 68ul : 36ul)
#define Q36_EXP_WS  ((Q36_EXP_BITS == 8u) ? 64u  : 32u)

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

inline float q8_dot_group_f4_tg(device const uchar* gp, threadgroup const float4* xp) {
    device const uchar4* q = (device const uchar4*)gp;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) acc += dot(float4(q[i]), xp[i]);
    return acc;
}

inline float q8_dot_group_f4_dev(device const uchar* gp, device const float4* xp) {
    device const uchar4* q = (device const uchar4*)gp;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) acc += dot(float4(q[i]), xp[i]);
    return acc;
}

inline float q8_dot_group_h4_tg(device const uchar* gp, threadgroup const half4* xp) {
    device const uchar4* q = (device const uchar4*)gp;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) acc += dot(float4(q[i]), float4(xp[i]));
    return acc;
}

inline float q8_dot_32_f4(device const uchar* hp, float4 xa0, float4 xb0, float4 xa1, float4 xb1, float4 xa2, float4 xb2, float4 xa3, float4 xb3) {
    device const uchar4* q = (device const uchar4*)hp;
    return dot(float4(q[0]), xa0) + dot(float4(q[1]), xb0)
         + dot(float4(q[2]), xa1) + dot(float4(q[3]), xb1)
         + dot(float4(q[4]), xa2) + dot(float4(q[5]), xb2)
         + dot(float4(q[6]), xa3) + dot(float4(q[7]), xb3);
}
#if USE_MOE_Q3
constant float4 NIB_POW = float4(1.0f, 16.0f, 256.0f, 4096.0f);

inline float acc_q3_4_prescaled(uint lo8, uint hi4, float4 x_pre) {
    float4 q = float4(
        float((lo8 & 3u) | ((hi4 & 1u) << 2)),
        float(((lo8 >> 2) & 3u) | ((hi4 & 2u) << 1)),
        float(((lo8 >> 4) & 3u) | (hi4 & 4u)),
        float(((lo8 >> 6) & 3u) | ((hi4 & 8u) >> 1))
    );
    return dot(q * NIB_POW, x_pre);
}

inline float acc_q3_16_prescaled(uint lo, uint hi16, threadgroup const float4* xp) {
    return acc_q3_4_prescaled(lo,       hi16,       xp[0])
         + acc_q3_4_prescaled(lo >> 8,  hi16 >> 4,  xp[1])
         + acc_q3_4_prescaled(lo >> 16, hi16 >> 8,  xp[2])
         + acc_q3_4_prescaled(lo >> 24, hi16 >> 12, xp[3]);
}

inline float acc_q3_4_raw(uint lo8, uint hi4, float4 x) {
    float4 q = float4(
        float((lo8 & 3u) | ((hi4 & 1u) << 2)),
        float(((lo8 >> 2) & 3u) | ((hi4 & 2u) << 1)),
        float(((lo8 >> 4) & 3u) | (hi4 & 4u)),
        float(((lo8 >> 6) & 3u) | ((hi4 & 8u) >> 1))
    );
    return dot(q, x);
}

inline float acc_q3_16_raw(uint lo, uint hi16, float4 x0, float4 x1, float4 x2, float4 x3) {
    return acc_q3_4_raw(lo,       hi16,       x0)
         + acc_q3_4_raw(lo >> 8,  hi16 >> 4,  x1)
         + acc_q3_4_raw(lo >> 16, hi16 >> 8,  x2)
         + acc_q3_4_raw(lo >> 24, hi16 >> 12, x3);
}
#endif

// Exact f64-precomputed inverse frequencies for partial RoPE (overridden by ModelConfig::shader_header)
#ifndef SINTER_CUSTOM_ROPE
constant float ROPE_INV_FREQ[32] = {
    1.0000000000e+00f, 6.0429639024e-01f, 3.6517412725e-01f, 2.2067340691e-01f,
    1.3335214322e-01f, 8.0584218776e-02f, 4.8696752517e-02f, 2.9427271762e-02f,
    1.7782794100e-02f, 1.0746078283e-02f, 6.4938163158e-03f, 3.9241897585e-03f,
    2.3713737057e-03f, 1.4330125702e-03f, 8.6596432336e-04f, 5.2329911468e-04f,
    3.1622776602e-04f, 1.9109529750e-04f, 1.1547819847e-04f, 6.9783058486e-05f,
    4.2169650343e-05f, 2.5482967480e-05f, 1.5399265261e-05f, 9.3057204093e-06f,
    5.6234132519e-06f, 3.3982083290e-06f, 2.0535250265e-06f, 1.2409377608e-06f,
    7.4989420933e-07f, 4.5315836376e-07f, 2.7384196343e-07f, 1.6548170999e-07f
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

inline float acc_word_prescaled(uint w, float4 xa, float4 xb) {
    float4 q0 = float4(w & 0x000Fu, w & 0x00F0u, w & 0x0F00u, w & 0xF000u);
    uint wh = w >> 16;
    float4 q1 = float4(wh & 0x000Fu, wh & 0x00F0u, wh & 0x0F00u, wh & 0xF000u);
    return dot(q0, xa) + dot(q1, xb);
}

struct EmbedArgs {
    uint token_id;
    uint H;
};

struct RmsArgs {
    uint N;
    float eps;
};

struct MatvecArgs {
    uint M;
    uint K;
    uint add_residual;
};

struct DeltaNetArgs {
    uint ring_pos;
    float eps;
};

struct AttnArgs {
    uint pos;
    uint max_seq;
    float eps;
};

struct MoeArgs {
    uint H;
    uint I;
};

struct ArgmaxArgs {
    uint vocab_size;
};

// ============================================================================
// 1. Q4 Embedding Lookup — Packed 1-Buffer (1 TG x 256 threads = 2048 outputs)
// ============================================================================
kernel void embed_q4_lookup(
    device const uchar*  packed [[buffer(0)]],
    device float*        out    [[buffer(1)]],
    constant EmbedArgs&  args   [[buffer(2)]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    const uint words = args.H >> 3;
    const uint groups = args.H >> 6;
    if (tid >= words) return;

    const ulong tok = (ulong)args.token_id;
    const uint sb_bytes = groups * 4u;
    const uint row_bytes = groups * 36u;
    device const uchar* p = packed + tok * row_bytes;
    const uint word = ((device const uint*)(p + sb_bytes))[tid];
    const uint g = tid >> 3;
    const bfloat2 sb = ((device const bfloat2*)p)[g];
    const float sc = float(sb.x);
    const float bi = float(sb.y);

    device float* dst = out + tid * 8;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        float q = float((word >> (i * 4)) & 0xFu);
        dst[i] = fma(q, sc, bi);
    }
}

// ============================================================================
// 2. Final RMSNorm + Pre-Scale (used once before lm_head)
// ============================================================================
kernel void rmsnorm_prescale(
    device const float*  x        [[buffer(0)]],
    device const bfloat* w        [[buffer(1)]],
    device float*        x_norm   [[buffer(2)]],
    device float*        x_scaled [[buffer(3)]],
    device float*        x_gsum   [[buffer(4)]],
    constant RmsArgs&    args     [[buffer(5)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sq[8];

    const uint g = tid >> 3;
    const uint sub = tid & 7u;
    const uint off = g * 64 + sub * 8;

    device const float4* xp = (device const float4*)(x + off);
    float4 v0 = xp[0];
    float4 v1 = xp[1];
    float local_sq = dot(v0, v0) + dot(v1, v1);

    float s_sq = simd_sum(local_sq);
    if (lane == 0) sg_sq[sg] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float tot = simd_sum((lane < 8) ? sg_sq[lane] : 0.0f);
        if (lane == 0) sg_sq[0] = rsqrt(tot / float(args.N) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_sq[0];
    device const bfloat4* wp = (device const bfloat4*)(w + off);
    float4 n0 = v0 * inv_rms * float4(wp[0]);
    float4 n1 = v1 * inv_rms * float4(wp[1]);

    ((device float4*)(x_norm + off))[0] = n0;
    ((device float4*)(x_norm + off))[1] = n1;
#if Q36_NE_BITS == 8u
    ((device float4*)(x_scaled + off))[0] = n0;
    ((device float4*)(x_scaled + off))[1] = n1;
#else
    ((device float4*)(x_scaled + off))[0] = n0 * INV_NIB_POW;
    ((device float4*)(x_scaled + off))[1] = n1 * INV_NIB_POW;
#endif

    float4 s4 = n0 + n1;
    float gpart = (s4.x + s4.y) + (s4.z + s4.w);
    gpart += simd_shuffle_xor(gpart, 1);
    gpart += simd_shuffle_xor(gpart, 2);
    gpart += simd_shuffle_xor(gpart, 4);
    if (sub == 0) x_gsum[g] = gpart;
}

// ============================================================================
// 3A. Packed 1-Buffer Fused Linear-Attn Input Projections (qkv + z + a + b)
//     Grid: (772, 1, 1), TG: (128, 1, 1) -> 4 SGs x 4 rows = 16 rows/TG
// ============================================================================
kernel void fused_lin_in_proj(
    device const uchar*  qkv_p    [[buffer(0)]],
    device const uchar*  z_p      [[buffer(1)]],
    device const uchar*  a_p      [[buffer(2)]],
    device const uchar*  b_p      [[buffer(3)]],
    device const float*  x_scaled [[buffer(4)]],
    device const float*  x_gsum   [[buffer(5)]],
    device float*        out_qkv  [[buffer(6)]],
    device float*        out_z    [[buffer(7)]],
    device float*        out_a    [[buffer(8)]],
    device float*        out_b    [[buffer(9)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    device const uchar* p_base;
    device float*       y_ptr;
    uint row0;

    if (tgid < 512) {
        p_base = qkv_p; y_ptr = out_qkv;
        row0 = (tgid * 4 + sg) * 4;
    } else if (tgid < 768) {
        p_base = z_p; y_ptr = out_z;
        row0 = ((tgid - 512) * 4 + sg) * 4;
    } else if (tgid < 770) {
        p_base = a_p; y_ptr = out_a;
        row0 = ((tgid - 768) * 4 + sg) * 4;
    } else {
        p_base = b_p; y_ptr = out_b;
        row0 = ((tgid - 770) * 4 + sg) * 4;
    }

    const uint g = lane;
    device const uchar* p0 = p_base + (ulong)row0 * 1152u;
    device const uchar* p1 = p0 + 1152u;
    device const uchar* p2 = p0 + 2304u;
    device const uchar* p3 = p0 + 3456u;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (uint half_idx = 0; half_idx < 2; ++half_idx) {
        const uint w_off = 128u + g * 32u + half_idx * 16u;
        uint4 w0 = *(device const uint4*)(p0 + w_off);
        uint4 w1 = *(device const uint4*)(p1 + w_off);
        uint4 w2 = *(device const uint4*)(p2 + w_off);
        uint4 w3 = *(device const uint4*)(p3 + w_off);

        device const float4* xp = (device const float4*)(x_scaled + g * 64 + half_idx * 32);
        float4 xa = xp[0], xb = xp[1];
        d0 += acc_word_prescaled(w0.x, xa, xb); d1 += acc_word_prescaled(w1.x, xa, xb);
        d2 += acc_word_prescaled(w2.x, xa, xb); d3 += acc_word_prescaled(w3.x, xa, xb);

        xa = xp[2]; xb = xp[3];
        d0 += acc_word_prescaled(w0.y, xa, xb); d1 += acc_word_prescaled(w1.y, xa, xb);
        d2 += acc_word_prescaled(w2.y, xa, xb); d3 += acc_word_prescaled(w3.y, xa, xb);

        xa = xp[4]; xb = xp[5];
        d0 += acc_word_prescaled(w0.z, xa, xb); d1 += acc_word_prescaled(w1.z, xa, xb);
        d2 += acc_word_prescaled(w2.z, xa, xb); d3 += acc_word_prescaled(w3.z, xa, xb);

        xa = xp[6]; xb = xp[7];
        d0 += acc_word_prescaled(w0.w, xa, xb); d1 += acc_word_prescaled(w1.w, xa, xb);
        d2 += acc_word_prescaled(w2.w, xa, xb); d3 += acc_word_prescaled(w3.w, xa, xb);
    }

    const float sum_x = x_gsum[g];
    bfloat2 sb0 = ((device const bfloat2*)p0)[g];
    bfloat2 sb1 = ((device const bfloat2*)p1)[g];
    bfloat2 sb2 = ((device const bfloat2*)p2)[g];
    bfloat2 sb3 = ((device const bfloat2*)p3)[g];
    float o0 = simd_sum(fma(float(sb0.x), d0, float(sb0.y) * sum_x));
    float o1 = simd_sum(fma(float(sb1.x), d1, float(sb1.y) * sum_x));
    float o2 = simd_sum(fma(float(sb2.x), d2, float(sb2.y) * sum_x));
    float o3 = simd_sum(fma(float(sb3.x), d3, float(sb3.y) * sum_x));
    if (lane == 0) {
        y_ptr[row0] = o0; y_ptr[row0 + 1] = o1; y_ptr[row0 + 2] = o2; y_ptr[row0 + 3] = o3;
    }
}

// ============================================================================
// 3B. Packed 1-Buffer Fused Full-Attn Input Projections (q + k + v)
//     Grid: (576, 1, 1), TG: (128, 1, 1) -> 4 SGs x 4 rows = 16 rows/TG
// ============================================================================
kernel void fused_fa_qkv_proj(
    device const uchar*  q_p      [[buffer(0)]],
    device const uchar*  k_p      [[buffer(1)]],
    device const uchar*  v_p      [[buffer(2)]],
    device const float*  x_scaled [[buffer(3)]],
    device const float*  x_gsum   [[buffer(4)]],
    device float*        out_q    [[buffer(5)]],
    device float*        out_k    [[buffer(6)]],
    device float*        out_v    [[buffer(7)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    device const uchar* p_base;
    device float*       y_ptr;
    uint row0;

    if (tgid < 512) {
        p_base = q_p; y_ptr = out_q;
        row0 = (tgid * 4 + sg) * 4;
    } else if (tgid < 544) {
        p_base = k_p; y_ptr = out_k;
        row0 = ((tgid - 512) * 4 + sg) * 4;
    } else {
        p_base = v_p; y_ptr = out_v;
        row0 = ((tgid - 544) * 4 + sg) * 4;
    }

    const uint g = lane;
    device const uchar* p0 = p_base + (ulong)row0 * 1152u;
    device const uchar* p1 = p0 + 1152u;
    device const uchar* p2 = p0 + 2304u;
    device const uchar* p3 = p0 + 3456u;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (uint half_idx = 0; half_idx < 2; ++half_idx) {
        const uint w_off = 128u + g * 32u + half_idx * 16u;
        uint4 w0 = *(device const uint4*)(p0 + w_off);
        uint4 w1 = *(device const uint4*)(p1 + w_off);
        uint4 w2 = *(device const uint4*)(p2 + w_off);
        uint4 w3 = *(device const uint4*)(p3 + w_off);

        device const float4* xp = (device const float4*)(x_scaled + g * 64 + half_idx * 32);
        float4 xa = xp[0], xb = xp[1];
        d0 += acc_word_prescaled(w0.x, xa, xb); d1 += acc_word_prescaled(w1.x, xa, xb);
        d2 += acc_word_prescaled(w2.x, xa, xb); d3 += acc_word_prescaled(w3.x, xa, xb);

        xa = xp[2]; xb = xp[3];
        d0 += acc_word_prescaled(w0.y, xa, xb); d1 += acc_word_prescaled(w1.y, xa, xb);
        d2 += acc_word_prescaled(w2.y, xa, xb); d3 += acc_word_prescaled(w3.y, xa, xb);

        xa = xp[4]; xb = xp[5];
        d0 += acc_word_prescaled(w0.z, xa, xb); d1 += acc_word_prescaled(w1.z, xa, xb);
        d2 += acc_word_prescaled(w2.z, xa, xb); d3 += acc_word_prescaled(w3.z, xa, xb);

        xa = xp[6]; xb = xp[7];
        d0 += acc_word_prescaled(w0.w, xa, xb); d1 += acc_word_prescaled(w1.w, xa, xb);
        d2 += acc_word_prescaled(w2.w, xa, xb); d3 += acc_word_prescaled(w3.w, xa, xb);
    }

    const float sum_x = x_gsum[g];
    bfloat2 sb0 = ((device const bfloat2*)p0)[g];
    bfloat2 sb1 = ((device const bfloat2*)p1)[g];
    bfloat2 sb2 = ((device const bfloat2*)p2)[g];
    bfloat2 sb3 = ((device const bfloat2*)p3)[g];
    float o0 = simd_sum(fma(float(sb0.x), d0, float(sb0.y) * sum_x));
    float o1 = simd_sum(fma(float(sb1.x), d1, float(sb1.y) * sum_x));
    float o2 = simd_sum(fma(float(sb2.x), d2, float(sb2.y) * sum_x));
    float o3 = simd_sum(fma(float(sb3.x), d3, float(sb3.y) * sum_x));
    if (lane == 0) {
        y_ptr[row0] = o0; y_ptr[row0 + 1] = o1; y_ptr[row0 + 2] = o2; y_ptr[row0 + 3] = o3;
    }
}

// ============================================================================
// 3C. Packed 1-Buffer Q4 Affine Matvec (StorageModePrivate, 600+ GB/s peak!)
// ============================================================================
kernel void q4_matvec_prescaled(
    device const uchar*  packed   [[buffer(0)]],
    device const float*  x_scaled [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        y        [[buffer(3)]],
    constant MatvecArgs& args     [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid * 4 + sg) * 4;
    if (row0 >= args.M) return;

    const uint K = args.K;
    const uint num_groups = K >> 6;
    const uint sb_bytes = num_groups * 4u;
    const uint row_bytes = num_groups * 36u;

    const ulong r0 = (ulong)row0;
    const ulong r1 = (ulong)min(row0 + 1, args.M - 1);
    const ulong r2 = (ulong)min(row0 + 2, args.M - 1);
    const ulong r3 = (ulong)min(row0 + 3, args.M - 1);

    device const uchar* p0 = packed + r0 * row_bytes;
    device const uchar* p1 = packed + r1 * row_bytes;
    device const uchar* p2 = packed + r2 * row_bytes;
    device const uchar* p3 = packed + r3 * row_bytes;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = lane; g < num_groups; g += 32) {
        const uint base = g * 64;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll
        for (uint half_idx = 0; half_idx < 2; ++half_idx) {
            uint w_off = sb_bytes + g * 32u + half_idx * 16u;
            uint4 w0 = *(device const uint4*)(p0 + w_off);
            uint4 w1 = *(device const uint4*)(p1 + w_off);
            uint4 w2 = *(device const uint4*)(p2 + w_off);
            uint4 w3 = *(device const uint4*)(p3 + w_off);

            device const float4* xp = (device const float4*)(x_scaled + base + half_idx * 32);
            float4 xa = xp[0], xb = xp[1];
            d0 += acc_word_prescaled(w0.x, xa, xb);
            d1 += acc_word_prescaled(w1.x, xa, xb);
            d2 += acc_word_prescaled(w2.x, xa, xb);
            d3 += acc_word_prescaled(w3.x, xa, xb);

            xa = xp[2]; xb = xp[3];
            d0 += acc_word_prescaled(w0.y, xa, xb);
            d1 += acc_word_prescaled(w1.y, xa, xb);
            d2 += acc_word_prescaled(w2.y, xa, xb);
            d3 += acc_word_prescaled(w3.y, xa, xb);

            xa = xp[4]; xb = xp[5];
            d0 += acc_word_prescaled(w0.z, xa, xb);
            d1 += acc_word_prescaled(w1.z, xa, xb);
            d2 += acc_word_prescaled(w2.z, xa, xb);
            d3 += acc_word_prescaled(w3.z, xa, xb);

            xa = xp[6]; xb = xp[7];
            d0 += acc_word_prescaled(w0.w, xa, xb);
            d1 += acc_word_prescaled(w1.w, xa, xb);
            d2 += acc_word_prescaled(w2.w, xa, xb);
            d3 += acc_word_prescaled(w3.w, xa, xb);
        }

        float sum_x = x_gsum[g];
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
    if (lane == 0) {
        if (args.add_residual) {
            y[row0] += o0;
            if (row0 + 1 < args.M) y[row0 + 1] += o1;
            if (row0 + 2 < args.M) y[row0 + 2] += o2;
            if (row0 + 3 < args.M) y[row0 + 3] += o3;
        } else {
            y[row0] = o0;
            if (row0 + 1 < args.M) y[row0 + 1] = o1;
            if (row0 + 2 < args.M) y[row0 + 2] = o2;
            if (row0 + 3 < args.M) y[row0 + 3] = o3;
        }
    }
}

// ============================================================================
// 3C2. Zero-TG-SRAM Fused Packed 1-Buffer lm_head + Argmax (600+ GB/s peak!)
//      Grid: (1024, 1, 1), TG: (128, 1, 1) -> 0 KB matvec TG SRAM, full L1 broadcast!
// ============================================================================
kernel void q4_lm_head_packed_argmax(
    device const uchar*  packed   [[buffer(0)]],
    device const float*  x_scaled [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        logits   [[buffer(3)]],
    device float*        part_val [[buffer(4)]],
    device uint*         part_idx [[buffer(5)]],
    constant ArgmaxArgs& args     [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint num_tgs                  [[threadgroups_per_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];

    const uint g = lane;
    const float sum_x = x_gsum[g];
    device const float4* xp = (device const float4*)(x_scaled + g * 64u);
    const uint V = args.vocab_size;

    // Contiguous 256-row DRAM slice per TG (1024 TGs x 256 = 262,144 >= 248,320) -> sequential DRAM streaming!
    const uint slice_start = tgid * 256u;
    const uint slice_end = min(slice_start + 256u, V);

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = slice_start + sg * 4u; row0 < slice_end; row0 += 16u) {
        device const uchar* p0 = packed + (ulong)row0 * (32ul * Q36_NE_GB);
        device const uchar* p1 = p0 + (32ul * Q36_NE_GB);
        device const uchar* p2 = p1 + (32ul * Q36_NE_GB);
        device const uchar* p3 = p2 + (32ul * Q36_NE_GB);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if Q36_NE_BITS == 8u
        const uint w_off = 128u + g * 64u;
        d0 = q8_dot_group_f4_dev(p0 + w_off, xp);
        d1 = q8_dot_group_f4_dev(p1 + w_off, xp);
        d2 = q8_dot_group_f4_dev(p2 + w_off, xp);
        d3 = q8_dot_group_f4_dev(p3 + w_off, xp);
#else
        #pragma unroll
        for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
            const uint w_off = 128u + g * 32u + half_idx * 16u;
            uint4 w0 = *(device const uint4*)(p0 + w_off);
            uint4 w1 = *(device const uint4*)(p1 + w_off);
            uint4 w2 = *(device const uint4*)(p2 + w_off);
            uint4 w3 = *(device const uint4*)(p3 + w_off);

            const uint xo = half_idx * 8u;
            float4 xa = xp[xo + 0], xb = xp[xo + 1];
            d0 += acc_word_prescaled(w0.x, xa, xb); d1 += acc_word_prescaled(w1.x, xa, xb);
            d2 += acc_word_prescaled(w2.x, xa, xb); d3 += acc_word_prescaled(w3.x, xa, xb);

            xa = xp[xo + 2]; xb = xp[xo + 3];
            d0 += acc_word_prescaled(w0.y, xa, xb); d1 += acc_word_prescaled(w1.y, xa, xb);
            d2 += acc_word_prescaled(w2.y, xa, xb); d3 += acc_word_prescaled(w3.y, xa, xb);

            xa = xp[xo + 4]; xb = xp[xo + 5];
            d0 += acc_word_prescaled(w0.z, xa, xb); d1 += acc_word_prescaled(w1.z, xa, xb);
            d2 += acc_word_prescaled(w2.z, xa, xb); d3 += acc_word_prescaled(w3.z, xa, xb);

            xa = xp[xo + 6]; xb = xp[xo + 7];
            d0 += acc_word_prescaled(w0.w, xa, xb); d1 += acc_word_prescaled(w1.w, xa, xb);
            d2 += acc_word_prescaled(w2.w, xa, xb); d3 += acc_word_prescaled(w3.w, xa, xb);
        }
#endif

        bfloat2 sb0 = ((device const bfloat2*)p0)[g];
        bfloat2 sb1 = ((device const bfloat2*)p1)[g];
        bfloat2 sb2 = ((device const bfloat2*)p2)[g];
        bfloat2 sb3 = ((device const bfloat2*)p3)[g];
        float o0 = simd_sum(fma(float(sb0.x), d0, float(sb0.y) * sum_x));
        float o1 = simd_sum(fma(float(sb1.x), d1, float(sb1.y) * sum_x));
        float o2 = simd_sum(fma(float(sb2.x), d2, float(sb2.y) * sum_x));
        float o3 = simd_sum(fma(float(sb3.x), d3, float(sb3.y) * sum_x));

        if (lane == 0u) {
            logits[row0]      = o0;
            logits[row0 + 1u] = o1;
            logits[row0 + 2u] = o2;
            logits[row0 + 3u] = o3;
            if (o0 > best_v || (o0 == best_v && row0 < best_i))           { best_v = o0; best_i = row0; }
            if (o1 > best_v || (o1 == best_v && (row0 + 1u) < best_i))    { best_v = o1; best_i = row0 + 1u; }
            if (o2 > best_v || (o2 == best_v && (row0 + 2u) < best_i))    { best_v = o2; best_i = row0 + 2u; }
            if (o3 > best_v || (o3 == best_v && (row0 + 3u) < best_i))    { best_v = o3; best_i = row0 + 3u; }
        }
    }

    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = sg_v[0];
        uint gi = sg_i[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) { gv = sg_v[s]; gi = sg_i[s]; }
        }
        part_val[tgid] = gv;
        part_idx[tgid] = gi;
    }
}

kernel void argmax_vocab_final_256(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device uint*        out_id   [[buffer(2)]],
    device float*       out_v    [[buffer(3)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    float v = part_val[tid];
    uint idx = part_idx[tid];
    #pragma unroll
    for (uint k = 1u; k < 4u; ++k) {
        float cv = part_val[tid + k * 256u];
        uint ci = part_idx[tid + k * 256u];
        if (cv > v || (cv == v && ci < idx)) { v = cv; idx = ci; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(v, off);
        uint oi = simd_shuffle_xor(idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0u) { sg_v[sg] = v; sg_i[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = sg_v[0]; uint gi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) { gv = sg_v[s]; gi = sg_i[s]; }
        }
        out_id[0] = gi;
        out_v[0] = gv;
    }
}

// ============================================================================
// 3D. DeltaNet RMSNormGated + Pre-Scale (64 TGs x 64 threads = 1 thread/elem!)
//     Computes silu(z) ONLY ONCE per element (4,096 total instead of 8.4M!)
// ============================================================================
kernel void deltanet_norm_prescale(
    device const float*  head_out   [[buffer(0)]], // [4096]
    device const float*  head_sq4   [[buffer(1)]], // [128]
    device const bfloat* norm_w     [[buffer(2)]], // [128]
    device const float*  z          [[buffer(3)]], // [4096]
    device float*        out_scaled [[buffer(4)]], // [4096]
    device float*        out_gsum   [[buffer(5)]], // [64]
    uint g                          [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sum[2];
    const uint hv = g >> 1;
    const uint d = (g & 1u) * 64 + tid;
    const uint idx = hv * 128 + d;

    float sq_tot = head_sq4[hv * 4] + head_sq4[hv * 4 + 1] + head_sq4[hv * 4 + 2] + head_sq4[hv * 4 + 3];
    float inv_rms = rsqrt(sq_tot / 128.0f + 1e-6f);
    float val = head_out[idx] * inv_rms * float(norm_w[d]) * silu_f(z[idx]);

    const float inv_p = (tid & 3u) == 0u ? 1.0f : ((tid & 3u) == 1u ? (1.0f / 16.0f) : ((tid & 3u) == 2u ? (1.0f / 256.0f) : (1.0f / 4096.0f)));
    out_scaled[idx] = val * inv_p;

    float s = simd_sum(val);
    if (lane == 0) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) out_gsum[g] = sg_sum[0] + sg_sum[1];
}

// ============================================================================
// 3E. High-Occupancy Packed 1-Buffer Q4 Out-Proj (K=4096, M=2048): 2 rows/SG!
//     Grid: (256, 1, 1), TG: (128, 1, 1) -> 1,024 SGs = 17 SGs/core!
// ============================================================================
kernel void q4_out_proj_prescaled(
    device const uchar*  packed   [[buffer(0)]],
    device const float*  x_scaled [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        y        [[buffer(3)]],
    constant MatvecArgs& args     [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid * 4 + sg) * 2;
    if (row0 >= args.M) return;

    device const uchar* p0 = packed + (ulong)row0 * 2304u;
    device const uchar* p1 = p0 + 2304u;
    float acc0 = 0.0f, acc1 = 0.0f;

    #pragma unroll
    for (uint iter = 0; iter < 2; ++iter) {
        const uint g = iter * 32 + lane;
        const uint base = g * 64;
        const uint w_off = 256u + g * 32u;
        uint4 w0a = *(device const uint4*)(p0 + w_off);
        uint4 w1a = *(device const uint4*)(p1 + w_off);
        uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
        uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);

        device const float4* xp = (device const float4*)(x_scaled + base);
        float4 xa = xp[0], xb = xp[1];
        float d0 = acc_word_prescaled(w0a.x, xa, xb);
        float d1 = acc_word_prescaled(w1a.x, xa, xb);
        xa = xp[2]; xb = xp[3];
        d0 += acc_word_prescaled(w0a.y, xa, xb); d1 += acc_word_prescaled(w1a.y, xa, xb);
        xa = xp[4]; xb = xp[5];
        d0 += acc_word_prescaled(w0a.z, xa, xb); d1 += acc_word_prescaled(w1a.z, xa, xb);
        xa = xp[6]; xb = xp[7];
        d0 += acc_word_prescaled(w0a.w, xa, xb); d1 += acc_word_prescaled(w1a.w, xa, xb);
        xa = xp[8]; xb = xp[9];
        d0 += acc_word_prescaled(w0b.x, xa, xb); d1 += acc_word_prescaled(w1b.x, xa, xb);
        xa = xp[10]; xb = xp[11];
        d0 += acc_word_prescaled(w0b.y, xa, xb); d1 += acc_word_prescaled(w1b.y, xa, xb);
        xa = xp[12]; xb = xp[13];
        d0 += acc_word_prescaled(w0b.z, xa, xb); d1 += acc_word_prescaled(w1b.z, xa, xb);
        xa = xp[14]; xb = xp[15];
        d0 += acc_word_prescaled(w0b.w, xa, xb); d1 += acc_word_prescaled(w1b.w, xa, xb);

        float sum_x = x_gsum[g];
        bfloat2 sb0 = ((device const bfloat2*)p0)[g];
        bfloat2 sb1 = ((device const bfloat2*)p1)[g];
        acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
        acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
    }

    float o0 = simd_sum(acc0);
    float o1 = simd_sum(acc1);
    if (lane == 0) {
        if (args.add_residual) { y[row0] += o0; y[row0 + 1] += o1; }
        else { y[row0] = o0; y[row0 + 1] = o1; }
    }
}

// ============================================================================
// 4. Dual-Die 128-TG Gated DeltaNet Step (32 heads x 4 Dv-chunks = 128 TGs!)
//    Saturates ALL 60 cores on BOTH M3 Max dies! Writes head_out + head_sq4.
//    Grid: (32, 4, 1), TG: (256, 1, 1) -> 8 SGs/TG x 4 rows = 32 rows of Dv/TG
// ============================================================================
kernel void deltanet_step_128tg(
    device const float*  qkv        [[buffer(0)]],
    device const float*  a_in       [[buffer(1)]],
    device const float*  b_in       [[buffer(2)]],
    device const bfloat* conv_w     [[buffer(3)]], // [8192, 4, 1]
    device float*        conv_state [[buffer(4)]], // [8192, 4] 4-slot ring
    device const bfloat* a_log      [[buffer(5)]], // [32]
    device const bfloat* dt_bias    [[buffer(6)]], // [32]
    device float*        state      [[buffer(7)]], // [32, 128, 128] [Hv, Dv, Dk]
    device float*        head_out   [[buffer(8)]], // [4096]
    device float*        head_sq4   [[buffer(9)]], // [32 * 4]
    constant DeltaNetArgs& args     [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float q_s[128];
    threadgroup float k_s[128];
    threadgroup float v_s[32];
    threadgroup float out_s[32];
    threadgroup float norm_scratch[8];

    const uint hv = tgid.x;       // 0..31
    const uint dv_chunk = tgid.y; // 0..3
    const uint dv_base = dv_chunk * 32;
    const uint hk = hv >> 1;

    const uint s0 = args.ring_pos & 3u;
    const uint s1 = (args.ring_pos + 1u) & 3u;
    const uint s2 = (args.ring_pos + 2u) & 3u;
    const uint s_write = (args.ring_pos + 3u) & 3u;

    // 1. Causal Conv1d + SiLU + race-free ring buffer write
    if (tid < 128) {
        const uint q_idx = hk * 128 + tid;
        const uint k_idx = 2048 + hk * 128 + tid;

        device float* q_hist = conv_state + q_idx * 4;
        device const bfloat* qw = conv_w + q_idx * 4;
        float q_new = qkv[q_idx];
        q_s[tid] = silu_f(fma(q_hist[s0], float(qw[0]),
                          fma(q_hist[s1], float(qw[1]),
                          fma(q_hist[s2], float(qw[2]), q_new * float(qw[3])))));

        device float* k_hist = conv_state + k_idx * 4;
        device const bfloat* kw = conv_w + k_idx * 4;
        float k_new = qkv[k_idx];
        k_s[tid] = silu_f(fma(k_hist[s0], float(kw[0]),
                          fma(k_hist[s1], float(kw[1]),
                          fma(k_hist[s2], float(kw[2]), k_new * float(kw[3])))));

        if (dv_chunk == 0 && (hv & 1u) == 0u) {
            q_hist[s_write] = q_new;
            k_hist[s_write] = k_new;
        }
    }
    if (tid < 32) {
        const uint v_idx = 4096 + hv * 128 + dv_base + tid;
        device float* v_hist = conv_state + v_idx * 4;
        device const bfloat* vw = conv_w + v_idx * 4;
        float v_new = qkv[v_idx];
        v_s[tid] = silu_f(fma(v_hist[s0], float(vw[0]),
                          fma(v_hist[s1], float(vw[1]),
                          fma(v_hist[s2], float(vw[2]), v_new * float(vw[3])))));
        v_hist[s_write] = v_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact MLX q/k normalization
    if (sg < 4) {
        float qv = q_s[tid];
        float kv = k_s[tid];
        float qsq = simd_sum(qv * qv);
        float ksq = simd_sum(kv * kv);
        if (lane == 0) {
            norm_scratch[sg] = qsq;
            norm_scratch[sg + 4] = ksq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tq = norm_scratch[0] + norm_scratch[1] + norm_scratch[2] + norm_scratch[3];
        float tk = norm_scratch[4] + norm_scratch[5] + norm_scratch[6] + norm_scratch[7];
        norm_scratch[0] = rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
        norm_scratch[1] = rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        q_s[tid] *= norm_scratch[0];
        k_s[tid] *= norm_scratch[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Recurrence for our 32 Dv rows (8 SGs x 4 rows each, coalesced float4!)
    const float g = exp(-exp(float(a_log[hv])) * softplus_f(a_in[hv] + float(dt_bias[hv])));
    const float beta = sigmoid_f(b_in[hv]);

    const float4 q4 = ((threadgroup const float4*)q_s)[lane];
    const float4 k4 = ((threadgroup const float4*)k_s)[lane];

    device float4* S_head = (device float4*)(state + (ulong)hv * (128 * 128));
    #pragma unroll
    for (uint iter = 0; iter < 4; ++iter) {
        const uint dv_local = iter * 8 + sg;
        const uint dv = dv_base + dv_local;
        device float4* S_row = S_head + dv * 32;
        float4 sv = S_row[lane] * g;
        float kv_mem = simd_sum(dot(sv, k4));
        float delta = (v_s[dv_local] - kv_mem) * beta;
        sv = fma(k4, float4(delta), sv);
        S_row[lane] = sv;
        float o_val = simd_sum(dot(sv, q4));
        if (lane == 0) {
            out_s[dv_local] = o_val;
            head_out[hv * 128 + dv] = o_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Write 32-element partial sum of squares for fused RMSNormGated in out_proj
    if (sg == 0) {
        float ov = out_s[lane];
        float sq32 = simd_sum(ov * ov);
        if (lane == 0) {
            head_sq4[hv * 4 + dv_chunk] = sq32;
        }
    }
}

// ============================================================================
// 5A. Full Attention Q/K RMSNorm + Partial NeoX RoPE (dims=64) + KV Cache Write
// ============================================================================
kernel void attn_qk_norm_rope_kv(
    device const float*  q_proj_out [[buffer(0)]],
    device const float*  k_proj_out [[buffer(1)]],
    device const float*  v_proj_out [[buffer(2)]],
    device const bfloat* q_norm_w   [[buffer(3)]],
    device const bfloat* k_norm_w   [[buffer(4)]],
    device float*        q_rope     [[buffer(5)]],
    device half*         k_cache    [[buffer(6)]],
    device half*         v_cache    [[buffer(7)]],
    constant AttnArgs&   args       [[buffer(8)]],
    uint head_id                    [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float vals[256];
    threadgroup float sg_sq[8];

    const bool is_q = (head_id < 16);
    const uint h = is_q ? head_id : (head_id - 16);

    float v = is_q ? q_proj_out[h * 512 + tid] : k_proj_out[h * 256 + tid];
    float s_sq = simd_sum(v * v);
    if (lane == 0) sg_sq[sg] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float tot = simd_sum((lane < 8) ? sg_sq[lane] : 0.0f);
        if (lane == 0) sg_sq[0] = rsqrt(tot / 256.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float nw = is_q ? float(q_norm_w[tid]) : float(k_norm_w[tid]);
    vals[tid] = v * sg_sq[0] * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = vals[tid];
    if (tid < 32) {
        float angle = float(args.pos) * ROPE_INV_FREQ[tid];
        float c = cos(angle);
        float s = sin(angle);
        out_v = vals[tid] * c - vals[tid + 32] * s;
    } else if (tid < 64) {
        uint idx = tid - 32;
        float angle = float(args.pos) * ROPE_INV_FREQ[idx];
        float c = cos(angle);
        float s = sin(angle);
        out_v = vals[tid] * c + vals[idx] * s;
    }

    if (is_q) {
        q_rope[h * 256 + tid] = out_v;
    } else {
        const ulong cache_off = ((ulong)h * (ulong)args.max_seq + (ulong)args.pos) * 256 + (ulong)tid;
#if Q36_KV_Q4
        float vv = v_proj_out[h * 256 + tid];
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
            const ulong boff = ((ulong)h * (ulong)args.max_seq + (ulong)args.pos) * 128ul + (ulong)(tid >> 1);
            ((device uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
            ((device uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
        }
        if (lane == 0u) {
            const ulong sc_base = 2ul * (ulong)args.max_seq * 128ul;
            const ulong soff = ((ulong)h * (ulong)args.max_seq + (ulong)args.pos) * 8ul + (ulong)sg;
            ((device half2*)((device uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
            ((device half2*)((device uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
        }
#elif Q36_KV_INT8
        float vv = v_proj_out[h * 256 + tid];
        float k_am = simd_max(fabs(out_v));
        if (lane == 0) sg_sq[sg] = k_am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float km = simd_max((lane < 8) ? sg_sq[lane] : 0.0f);
            if (lane == 0) sg_sq[0] = km;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_max = sg_sq[0];
        float v_am = simd_max(fabs(vv));
        if (lane == 0) sg_sq[sg] = v_am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float vm = simd_max((lane < 8) ? sg_sq[lane] : 0.0f);
            if (lane == 0) sg_sq[0] = vm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v_max = sg_sq[0];
        float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
        float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
        ((device char*)k_cache)[cache_off] = (char)rint(clamp(out_v * k_inv, -127.0f, 127.0f));
        ((device char*)v_cache)[cache_off] = (char)rint(clamp(vv * v_inv, -127.0f, 127.0f));
        if (tid == 0) {
            const ulong sc_base = 2ul * (ulong)args.max_seq * 256ul;
            const ulong soff = (ulong)h * (ulong)args.max_seq + (ulong)args.pos;
            ((device float*)((device uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
            ((device float*)((device uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
        }
#else
        k_cache[cache_off] = half(out_v);
        v_cache[cache_off] = half(v_proj_out[h * 256 + tid]);
#endif
    }
}

// ============================================================================
// 5B. Full Attention GQA Decode (16 Q heads, 2 KV heads, head_dim=256) + Sigmoid Gate
// ============================================================================
kernel void attn_gqa_decode_gated(
    device const float* q_rope     [[buffer(0)]],
    device const float* q_proj_out [[buffer(1)]],
    device const half*  k_cache    [[buffer(2)]],
    device const half*  v_cache    [[buffer(3)]],
    device float*       attn_scaled [[buffer(4)]], // [16, 256] pre-scaled by INV_NIB_POW!
    device float*       attn_gsum   [[buffer(5)]], // [64] group sums
    constant AttnArgs&  args       [[buffer(6)]],
    uint hq                        [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float sg_acc[8][256];

    const uint hkv = hq >> 3;
    const float scale = 0.0625f;
    const uint seq_len = args.pos + 1;

    device const float4* qp = (device const float4*)(q_rope + hq * 256 + lane * 8);
    const float4 q0 = qp[0];
    const float4 q1 = qp[1];

    float m_local = -INFINITY;
    float l_local = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);

    const ulong kv_head_base = (ulong)hkv * (ulong)args.max_seq * 256;
#if Q36_KV_Q4
    const ulong kv_sc_base = 2ul * (ulong)args.max_seq * 128ul;
    device const half2* k_scales = (device const half2*)((device const uchar*)k_cache + kv_sc_base);
    device const half2* v_scales = (device const half2*)((device const uchar*)v_cache + kv_sc_base);
#elif Q36_KV_INT8
    const ulong kv_sc_base = 2ul * (ulong)args.max_seq * 256ul;
    device const float* k_scales = (device const float*)((device const uchar*)k_cache + kv_sc_base);
    device const float* v_scales = (device const float*)((device const uchar*)v_cache + kv_sc_base);
#endif

    for (uint t = sg; t < seq_len; t += 8) {
        const ulong t_off = kv_head_base + (ulong)t * 256 + (ulong)(lane * 8);
#if Q36_KV_Q4
        const ulong voff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 32ul + (ulong)lane;
        const ulong soff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 8ul + (ulong)(lane >> 2);
        uchar4 kpk = ((device const uchar4*)k_cache)[voff];
        uchar4 vpk = ((device const uchar4*)v_cache)[voff];
        float4 k0, k1, v0, v1;
        q36_kv_unpack_pair(kpk, k_scales[soff], k0, k1);
        q36_kv_unpack_pair(vpk, v_scales[soff], v0, v1);
        float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
        float m_new = max(m_local, score);
        float alpha = (l_local == 0.0f) ? 0.0f : exp(m_local - m_new);
        float p = exp(score - m_new);
        l_local = l_local * alpha + p;
        a0 = a0 * alpha + v0 * p;
        a1 = a1 * alpha + v1 * p;
        m_local = m_new;
#elif Q36_KV_INT8
        device const char4* kp = (device const char4*)((device const char*)k_cache + t_off);
        device const char4* vp = (device const char4*)((device const char*)v_cache + t_off);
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
        device const half4* kp = (device const half4*)(k_cache + t_off);
        device const half4* vp = (device const half4*)(v_cache + t_off);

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

    if (lane == 0) {
        sg_m[sg] = m_local;
        sg_l[sg] = l_local;
    }
    ((threadgroup float4*)(&sg_acc[sg][lane * 8]))[0] = a0;
    ((threadgroup float4*)(&sg_acc[sg][lane * 8]))[1] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_global = -INFINITY;
    #pragma unroll
    for (uint s = 0; s < 8; ++s) {
        if (sg_l[s] > 0.0f) m_global = max(m_global, sg_m[s]);
    }

    float l_global = 0.0f;
    float val_sum = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8; ++s) {
        if (sg_l[s] > 0.0f) {
            float w = exp(sg_m[s] - m_global);
            l_global += sg_l[s] * w;
            val_sum += sg_acc[s][tid] * w;
        }
    }

    const float gate = q_proj_out[hq * 512 + 256 + tid];
    const float val = (val_sum / l_global) * sigmoid_f(gate);
    const float inv_p = (tid & 3u) == 0u ? 1.0f : ((tid & 3u) == 1u ? (1.0f / 16.0f) : ((tid & 3u) == 2u ? (1.0f / 256.0f) : (1.0f / 4096.0f)));
    attn_scaled[hq * 256 + tid] = val * inv_p;

    // Must synchronize before reusing sg_l for group-sum reduction!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s32 = simd_sum(val);
    if (lane == 0) sg_l[sg] = s32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        attn_gsum[hq * 4 + tid] = sg_l[tid * 2] + sg_l[tid * 2 + 1];
    }
}

// ============================================================================
// 6A. Fused Post-Attn RMSNorm + Pre-Scale + Packed 257-Row Q8 Router
//     Grid: (64, 1, 1), TG: (128, 1, 1) -> 4 SGs/TG = 256 SGs (1 SG/expert row)
// ============================================================================
kernel void fused_norm_q8_router(
    device const float*  hidden        [[buffer(0)]],
    device const bfloat* norm_w        [[buffer(1)]],
    device const uchar*  router_p      [[buffer(2)]], // [257, 2176] packed Q8
    device float*        x_scaled      [[buffer(3)]], // [2048] written by tgid 0
    device float*        x_gsum        [[buffer(4)]], // [32]   written by tgid 0
    device float*        router_logits [[buffer(5)]], // [256]
    device float*        shared_logit  [[buffer(6)]], // [1]
    constant RmsArgs&    args          [[buffer(7)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    threadgroup float s_xnorm[2048];
    threadgroup float s_gsum[32];
    threadgroup float sg_sq[4];

    {
        const uint g = tid >> 2;
        const uint sub = tid & 3u;
        const uint off = g * 64 + sub * 16;

        device const float4* xp = (device const float4*)(hidden + off);
        float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
        float lsq = (dot(v0, v0) + dot(v1, v1)) + (dot(v2, v2) + dot(v3, v3));
        float s_sq = simd_sum(lsq);
        if (lane == 0) sg_sq[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum((lane < 4) ? sg_sq[lane] : 0.0f);
            if (lane == 0) sg_sq[0] = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = sg_sq[0];
        device const bfloat4* wp = (device const bfloat4*)(norm_w + off);
        float4 n0 = v0 * inv_rms * float4(wp[0]);
        float4 n1 = v1 * inv_rms * float4(wp[1]);
        float4 n2 = v2 * inv_rms * float4(wp[2]);
        float4 n3 = v3 * inv_rms * float4(wp[3]);

        threadgroup float4* dst = (threadgroup float4*)(s_xnorm + off);
        dst[0] = n0; dst[1] = n1; dst[2] = n2; dst[3] = n3;

        float4 s4 = (n0 + n1) + (n2 + n3);
        float gpart = (s4.x + s4.y) + (s4.z + s4.w);
        gpart += simd_shuffle_xor(gpart, 1);
        gpart += simd_shuffle_xor(gpart, 2);
        if (sub == 0) s_gsum[g] = gpart;

        if (tgid == 0) {
            device float4* xs = (device float4*)(x_scaled + off);
            xs[0] = n0 * INV_NIB_POW;
            xs[1] = n1 * INV_NIB_POW;
            xs[2] = n2 * INV_NIB_POW;
            xs[3] = n3 * INV_NIB_POW;
            if (sub == 0) x_gsum[g] = gpart;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid * 4 + sg;
    const uint g = lane;
    threadgroup const float4* xp = (threadgroup const float4*)(s_xnorm + g * 64);
    const float sum_x = s_gsum[g];

    device const uchar* rp = router_p + (ulong)row * 2176u;
    bfloat2 sb = ((device const bfloat2*)rp)[g];
    device const uchar4* wp = (device const uchar4*)(rp + 128u + g * 64u);
    float d = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        d += dot(float4(wp[j]), xp[j]);
    }
    float res = simd_sum(fma(float(sb.x), d, float(sb.y) * sum_x));
    if (lane == 0) router_logits[row] = res;

    if (row == 0) {
        device const uchar* srp = router_p + (ulong)NUM_EXPERTS * 2176ul;
        bfloat2 ssb = ((device const bfloat2*)srp)[g];
        device const uchar4* swp = (device const uchar4*)(srp + 128u + g * 64u);
        float sd = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            sd += dot(float4(swp[j]), xp[j]);
        }
        float sres = simd_sum(fma(float(ssb.x), sd, float(ssb.y) * sum_x));
        if (lane == 0) shared_logit[0] = sres;
    }
}

// ============================================================================
// 6B. MoE Router Softmax + Exact Top-K + Renormalize + Shared Expert Sigmoid Gate
// ============================================================================
kernel void moe_route_top8(
    device const float* router_logits [[buffer(0)]],
    device const float* shared_logit  [[buffer(1)]],
    device uint*        top_ids       [[buffer(2)]],
    device float*       top_weights   [[buffer(3)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (sg == 0u) {
        float vals[EXP_REGS_PER_LANE];
        #pragma unroll
        for (uint r = 0u; r < EXP_REGS_PER_LANE; ++r) {
            vals[r] = router_logits[r * 32u + lane];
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
                top_ids[k] = bi;
                top_weights[k] = bv;
            }
            if ((bi & 31u) == lane) {
                vals[bi >> 5] = -INFINITY;
            }
        }
        if (lane == 0u) {
            float m = top_weights[0];
            float wsum = 0.0f;
            for (uint k = 0u; k < TOP_K; ++k) {
                float e = exp(top_weights[k] - m);
                top_weights[k] = e;
                wsum += e;
            }
            float inv_w = 1.0f / wsum;
            for (uint k = 0u; k < TOP_K; ++k) top_weights[k] *= inv_w;
            top_weights[TOP_K] = sigmoid_f(shared_logit[0]);
        }
    }
    (void)tid;
}

// ============================================================================
// 7A. High-Occupancy Fused 9-Expert Packed Interleaved Gate+Up+SwiGLU
//     Grid: (I/4 = 128, 9, 1) = 1,152 TGs!
// ============================================================================
kernel void moe9_mlx_gate_up(
    device const uchar*  sw_gate_up_p [[buffer(0)]],
    device const uchar*  sh_gate_up_p [[buffer(1)]],
    device const float*  x_scaled     [[buffer(2)]],
    device const float*  x_gsum       [[buffer(3)]],
    device const uint*   top_ids      [[buffer(4)]],
    device float*        inter        [[buffer(5)]],
    constant MoeArgs&    args         [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 4 + sg;
    const uint k_slot = tgid.y;
    if (row >= args.I || k_slot >= NUM_SLOTS) return;

    const bool is_shared = (k_slot == TOP_K);
    const ulong erow = is_shared
        ? (ulong)row
        : ((ulong)top_ids[k_slot] * (ulong)args.I + (ulong)row);

    device const uchar* gu_base = is_shared ? sh_gate_up_p : sw_gate_up_p;
    device const uchar* pg = gu_base + erow * 2304u;
    device const uchar* pu = pg + 1152u;

    const uint g = lane;
    const uint base = g * 64;
    const uint w_off = 128u + g * 32u;

    uint4 gwa = *(device const uint4*)(pg + w_off);
    uint4 uwa = *(device const uint4*)(pu + w_off);
    uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
    uint4 uwb = *(device const uint4*)(pu + w_off + 16u);

    device const float4* xp = (device const float4*)(x_scaled + base);
    float4 xa = xp[0], xb = xp[1];
    float gd = acc_word_prescaled(gwa.x, xa, xb);
    float ud = acc_word_prescaled(uwa.x, xa, xb);

    xa = xp[2]; xb = xp[3];
    gd += acc_word_prescaled(gwa.y, xa, xb); ud += acc_word_prescaled(uwa.y, xa, xb);
    xa = xp[4]; xb = xp[5];
    gd += acc_word_prescaled(gwa.z, xa, xb); ud += acc_word_prescaled(uwa.z, xa, xb);
    xa = xp[6]; xb = xp[7];
    gd += acc_word_prescaled(gwa.w, xa, xb); ud += acc_word_prescaled(uwa.w, xa, xb);

    xa = xp[8]; xb = xp[9];
    gd += acc_word_prescaled(gwb.x, xa, xb); ud += acc_word_prescaled(uwb.x, xa, xb);
    xa = xp[10]; xb = xp[11];
    gd += acc_word_prescaled(gwb.y, xa, xb); ud += acc_word_prescaled(uwb.y, xa, xb);
    xa = xp[12]; xb = xp[13];
    gd += acc_word_prescaled(gwb.z, xa, xb); ud += acc_word_prescaled(uwb.z, xa, xb);
    xa = xp[14]; xb = xp[15];
    gd += acc_word_prescaled(gwb.w, xa, xb); ud += acc_word_prescaled(uwb.w, xa, xb);

    const float sum_x = x_gsum[g];
    bfloat2 gsb = ((device const bfloat2*)pg)[g];
    bfloat2 usb = ((device const bfloat2*)pu)[g];
    float g0 = simd_sum(fma(float(gsb.x), gd, float(gsb.y) * sum_x));
    float u0 = simd_sum(fma(float(usb.x), ud, float(usb.y) * sum_x));

    if (lane == 0) {
        inter[k_slot * args.I + row] = silu_f(g0) * u0;
    }
}

// ============================================================================
// 7B. High-Occupancy Fused 9-Expert Packed Down + Residual Add
//     Grid: (H / 8 = 256, 1, 1), TG: (128, 1, 1) -> 8 half-warps = 8 rows/TG!
// ============================================================================
kernel void moe9_mlx_down_add_residual(
    device const uchar*  sw_down_p   [[buffer(0)]],
    device const uchar*  sh_down_p   [[buffer(1)]],
    device const float*  inter       [[buffer(2)]],
    device const uint*   top_ids     [[buffer(3)]],
    device const float*  top_weights [[buffer(4)]],
    device float*        hidden      [[buffer(5)]],
    device float*        mlp_out_dbg [[buffer(6)]],
    constant MoeArgs&    args        [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint half_warp = lane >> 4;
    const uint hlane = lane & 15u;
    const uint g_dn = hlane >> 1;
    const uint half_g = hlane & 1u;
    const uint x_off = g_dn * 64 + half_g * 32;

    const uint row = (tgid * 4 + sg) * 2 + half_warp;
    if (row >= args.H) return;

    float acc = 0.0f;

    for (uint k = 0; k < NUM_SLOTS; ++k) {
        const bool is_shared = (k == TOP_K);
        const float kw = top_weights[k];
        const ulong erow = is_shared
            ? (ulong)row
            : ((ulong)top_ids[k] * (ulong)args.H + (ulong)row);

        device const uchar* p = (is_shared ? sh_down_p : sw_down_p) + erow * 288u;
        bfloat2 sb = ((device const bfloat2*)p)[g_dn];
        uint4 w = *(device const uint4*)(p + 32u + g_dn * 32u + half_g * 16u);
        device const float4* xp = (device const float4*)(inter + k * args.I + x_off);
        float4 xa0 = xp[0], xb0 = xp[1], xa1 = xp[2], xb1 = xp[3];
        float4 xa2 = xp[4], xb2 = xp[5], xa3 = xp[6], xb3 = xp[7];

        float4 s4 = ((xa0 + xb0) + (xa1 + xb1)) + ((xa2 + xb2) + (xa3 + xb3));
        float sum_x = (s4.x + s4.y) + (s4.z + s4.w);

        float d = acc_word_prescaled(w.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                + acc_word_prescaled(w.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                + acc_word_prescaled(w.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                + acc_word_prescaled(w.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);

        acc += kw * fma(float(sb.x), d, float(sb.y) * sum_x);
    }

    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (hlane == 0) {
        mlp_out_dbg[row] = acc;
        hidden[row] += acc;
    }
}

// ============================================================================
// 8. 2-Stage Parallel Vocab Argmax (64 TGs -> 1 TG, ~20 us instead of ~500 us!)
// ============================================================================
kernel void argmax_vocab_part(
    device const float* logits   [[buffer(0)]],
    device float*       part_val [[buffer(1)]],
    device uint*        part_idx [[buffer(2)]],
    constant ArgmaxArgs& args    [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];

    const uint gid = tgid * 256 + tid;
    const uint stride = 64 * 256;
    float best_v = -INFINITY;
    uint best_i = 0;
    for (uint i = gid; i < args.vocab_size; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    for (uint offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_xor(best_v, offset);
        uint oi = simd_shuffle_xor(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sg_val[sg] = best_v; sg_idx[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float gv = sg_val[0];
        uint gi = sg_idx[0];
        for (uint s = 1; s < 8; ++s) {
            if (sg_val[s] > gv || (sg_val[s] == gv && sg_idx[s] < gi)) { gv = sg_val[s]; gi = sg_idx[s]; }
        }
        part_val[tgid] = gv;
        part_idx[tgid] = gi;
    }
}

kernel void argmax_vocab_final(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device uint*        out_id   [[buffer(2)]],
    device float*       out_v    [[buffer(3)]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup float vals[64];
    threadgroup uint  idxs[64];
    vals[tid] = part_val[tid];
    idxs[tid] = part_idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float gv = vals[0];
        uint gi = idxs[0];
        for (uint i = 1; i < 64; ++i) {
            if (vals[i] > gv || (vals[i] == gv && idxs[i] < gi)) { gv = vals[i]; gi = idxs[i]; }
        }
        out_id[0] = gi;
        out_v[0] = gv;
    }
}

// ============================================================================
// 9. PERSISTENT 40-LAYER METAL 4 MEGAKERNEL (1 SINGLE GPU DISPATCH FOR ALL 40 LAYERS!)
//    Eliminates ~300 Metal 4 encoder barriers -> 7 us device-coherent grid barriers!
//    Fixed 128 TGs x 256 threads = 1,024 SGs = 2,048 half-warps (9.3 KB TG SRAM).
//    Exact divisors: 4 TGs/DeltaNet head, 1 row/half-warp MoE down, 2 rows/SG out_proj,
//    36 rows/TG MoE gate+up, 2 rows/TG router!
// ============================================================================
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

struct PersistentLayerDesc {
    uint is_linear;
    uint _pad;

    device const bfloat* input_layernorm;
    device const bfloat* post_attention_layernorm;

    // Packed 1-buffer Q4 weights (1152 B/row for K=2048, 2304 B/row for K=4096)
    device const uchar*  in0_p; // qkv (8192) or q (8192)
    device const uchar*  in1_p; // z (4096)   or k (512)
    device const uchar*  in2_p; // a (32)     or v (512)
    device const uchar*  in3_p; // b (32)     or null

    device const bfloat* aux0; // conv1d_w [8192,4] or q_norm [256]
    device const bfloat* aux1; // a_log [32]        or k_norm [256]
    device const bfloat* aux2; // dt_bias [32]
    device const bfloat* aux3; // linear norm_w [128]

    device float*        state0; // conv_state [8192,4] or k_cache
    device float*        state1; // rec_state [32,128,128] or v_cache

    device const uchar*  out_p; // out_proj / o_proj [2048, 4096] packed (2304 B/row)

    // Packed MoE (1 pointer per fused matrix!)
    device const uchar*  router_p;     // [257, 2176] Q8 packed (0..255 routed, 256 shared)
    device const uchar*  sw_gate_up_p; // [256, 512, 2304] interleaved [gate_row, up_row]
    device const uchar*  sw_down_p;    // [256, 2048, 288] packed down
    device const uchar*  sh_gate_up_p; // [512, 2304] interleaved [gate_row, up_row]
    device const uchar*  sh_down_p;    // [2048, 288] packed down
};

struct PersistentScratch {
    device coherent(device) float* hidden;        // [2048]
    device coherent(device) float* qkv;           // [8192]
    device coherent(device) float* z;             // [4096]
    device coherent(device) float* a_in;          // [32]
    device coherent(device) float* b_in;          // [32]
    device coherent(device) float* k_tmp;         // [512]
    device coherent(device) float* v_tmp;         // [512]
    device coherent(device) float* q_rope;        // [4096]
    device coherent(device) float* head_out;      // [4096]
    device coherent(device) float* head_sq4;      // [128]
    device coherent(device) half*  attn_half;     // [4096] half (8 KB -> fits in s_buf!)
    device coherent(device) float* attn_gsum;     // [64]
    device coherent(device) float* router_logits; // [256]
    device coherent(device) float* shared_logit;  // [1]
    device coherent(device) uint*  top_ids;       // [8]
    device coherent(device) float* top_weights;   // [9]
    device coherent(device) half*  inter;         // [4608] half (9 KB -> fits in s_buf!)
    device coherent(device) float* final_scaled;  // [2048] output for lm_head
    device coherent(device) float* final_gsum;    // [32]   output for lm_head
    device const uchar*            embed_p;
    device const bfloat*           final_norm_w;
};

struct PersistentRunArgs {
    uint token_id;
    uint pos;
    uint max_seq;
    uint num_layers;
    float eps;
    uint stage_mask; // bit 0=A, 1=B, 2=C, 3=D, 4=E, 5=F, 6=G (0x7F = all)
};

kernel void qwen36_persistent_40layers(
    device const PersistentLayerDesc*    layers [[buffer(0)]],
    device const PersistentScratch&      sc     [[buffer(1)]],
    device coherent(device) GridBarrier* bar    [[buffer(2)]],
    constant PersistentRunArgs&          args   [[buffer(3)]],
    uint tgid                                   [[threadgroup_position_in_grid]],
    uint num_tgs                                [[threadgroups_per_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint sg                                     [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]]
) {
    // 9.4 KB total TG SRAM -> 3 TGs/core on 32 KB Apple9 cores!
    threadgroup float s_buf[B1_SBUF_FLOATS]; // 9,216 B (or 11,264 B for top-10): x_scaled[2048] OR half attn_half[4096] OR half inter[NUM_SLOTS*512]
    threadgroup float s_gsum[64];            // 256 B: group sums (32 or 64)
    threadgroup float s_aux[8];              // 32 B: SIMD reductions
    threadgroup float s_scalar;              // 4 B: race-free broadcast scalar
    threadgroup uint  s_top_ids[TOP_K];      // local router top-K
    threadgroup float s_top_w[NUM_SLOTS];    // local router top-K weights + shared weight

    const uint global_sg = tgid * 8 + sg;
    const uint total_sgs = num_tgs * 8;
    const uint half_warp = lane >> 4;
    const uint hlane = lane & 15u;
    const uint global_hw = global_sg * 2 + half_warp;
    const uint total_hws = total_sgs * 2;

    uint expected_epoch = 1u;

    // 0. Packed Embedding Lookup (tgid == 0, 256 threads = 2048 outputs)
    if (tgid == 0) {
        const ulong tok = (ulong)args.token_id;
        device const uchar* ep = sc.embed_p + tok * (32ul * Q36_NE_GB);
        const uint g = tid >> 3;
        const bfloat2 sb = ((device const bfloat2*)ep)[g];
        const float sv = float(sb.x);
        const float bv = float(sb.y);
        device coherent(device) float* dst = sc.hidden + tid * 8;
#if Q36_NE_BITS == 8u
        device const uchar* qp = ep + 128u + tid * 8u;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            dst[i] = fma(float(qp[i]), sv, bv);
        }
#else
        const uint word = ((device const uint*)(ep + 128u))[tid];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            dst[i] = fma(float((word >> (i * 4)) & 0xFu), sv, bv);
        }
#endif
    }
    grid_barrier(bar, tid, num_tgs, expected_epoch);

    // 1. All 40 hybrid layers inside ONE persistent dispatch!
    for (uint layer = 0; layer < args.num_layers; ++layer) {
        device const PersistentLayerDesc& L = layers[layer];

        // --------------------------------------------------------------------
        // STAGE A: Cooperative input_layernorm -> s_buf + Packed 2-row/SG in_proj!
        // --------------------------------------------------------------------
        if (args.stage_mask & 1u) {
        {
            const uint g = tid >> 3;
            const uint sub = tid & 7u;
            const uint off = g * 64 + sub * 8;
            device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden + off);
            float4 v0 = xp[0], v1 = xp[1];
            float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
            if (lane == 0) s_aux[sg] = s_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float tot = simd_sum((lane < 8) ? s_aux[lane] : 0.0f);
                if (lane == 0) s_aux[0] = rsqrt(tot / 2048.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_rms = s_aux[0];
            device const bfloat4* wp = (device const bfloat4*)(L.input_layernorm + off);
            float4 n0 = v0 * inv_rms * float4(wp[0]);
            float4 n1 = v1 * inv_rms * float4(wp[1]);
#if Q36_NE_BITS == 8u
            ((threadgroup float4*)(s_buf + off))[0] = n0;
            ((threadgroup float4*)(s_buf + off))[1] = n1;
#else
            ((threadgroup float4*)(s_buf + off))[0] = n0 * INV_NIB_POW;
            ((threadgroup float4*)(s_buf + off))[1] = n1 * INV_NIB_POW;
#endif

            float4 s4 = n0 + n1;
            float gpart = (s4.x + s4.y) + (s4.z + s4.w);
            gpart += simd_shuffle_xor(gpart, 1);
            gpart += simd_shuffle_xor(gpart, 2);
            gpart += simd_shuffle_xor(gpart, 4);
            if (sub == 0) s_gsum[g] = gpart;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint g = lane;
            const float sum_x = s_gsum[g];
            threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64);

            const uint total_pairs = L.is_linear ? 6176u : 4608u;
            for (uint pair = global_sg; pair < total_pairs; pair += total_sgs) {
                const uint flat = pair * 2;
                device const uchar* p_base;
                device coherent(device) float* y_ptr;
                uint row0;

                if (L.is_linear) {
                    if (flat < 8192u) {
                        p_base = L.in0_p; y_ptr = sc.qkv; row0 = flat;
                    } else if (flat < 12288u) {
                        p_base = L.in1_p; y_ptr = sc.z; row0 = flat - 8192u;
                    } else if (flat < 12320u) {
                        p_base = L.in2_p; y_ptr = sc.a_in; row0 = flat - 12288u;
                    } else {
                        p_base = L.in3_p; y_ptr = sc.b_in; row0 = flat - 12320u;
                    }
                } else {
                    if (flat < 8192u) {
                        p_base = L.in0_p; y_ptr = sc.qkv; row0 = flat;
                    } else if (flat < 8704u) {
                        p_base = L.in1_p; y_ptr = sc.k_tmp; row0 = flat - 8192u;
                    } else {
                        p_base = L.in2_p; y_ptr = sc.v_tmp; row0 = flat - 8704u;
                    }
                }

                device const uchar* p0 = p_base + (ulong)row0 * (32ul * Q36_NE_GB);
                device const uchar* p1 = p0 + (32ul * Q36_NE_GB);
                const uint w_off = 128u + g * Q36_NE_WS;
#if Q36_NE_BITS == 8u
                float d0 = q8_dot_group_f4_tg(p0 + w_off, xp);
                float d1 = q8_dot_group_f4_tg(p1 + w_off, xp);
#else
                uint4 w0a = *(device const uint4*)(p0 + w_off);
                uint4 w1a = *(device const uint4*)(p1 + w_off);
                uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);

                float4 xa = xp[0], xb = xp[1];
                float d0 = acc_word_prescaled(w0a.x, xa, xb);
                float d1 = acc_word_prescaled(w1a.x, xa, xb);
                xa = xp[2]; xb = xp[3];
                d0 += acc_word_prescaled(w0a.y, xa, xb); d1 += acc_word_prescaled(w1a.y, xa, xb);
                xa = xp[4]; xb = xp[5];
                d0 += acc_word_prescaled(w0a.z, xa, xb); d1 += acc_word_prescaled(w1a.z, xa, xb);
                xa = xp[6]; xb = xp[7];
                d0 += acc_word_prescaled(w0a.w, xa, xb); d1 += acc_word_prescaled(w1a.w, xa, xb);
                xa = xp[8]; xb = xp[9];
                d0 += acc_word_prescaled(w0b.x, xa, xb); d1 += acc_word_prescaled(w1b.x, xa, xb);
                xa = xp[10]; xb = xp[11];
                d0 += acc_word_prescaled(w0b.y, xa, xb); d1 += acc_word_prescaled(w1b.y, xa, xb);
                xa = xp[12]; xb = xp[13];
                d0 += acc_word_prescaled(w0b.z, xa, xb); d1 += acc_word_prescaled(w1b.z, xa, xb);
                xa = xp[14]; xb = xp[15];
                d0 += acc_word_prescaled(w0b.w, xa, xb); d1 += acc_word_prescaled(w1b.w, xa, xb);
#endif

                bfloat2 sb0 = ((device const bfloat2*)p0)[g];
                bfloat2 sb1 = ((device const bfloat2*)p1)[g];
                float o0 = simd_sum(fma(float(sb0.x), d0, float(sb0.y) * sum_x));
                float o1 = simd_sum(fma(float(sb1.x), d1, float(sb1.y) * sum_x));
                if (lane == 0) {
                    y_ptr[row0]     = o0;
                    y_ptr[row0 + 1] = o1;
                }
            }
        }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE B: Dual-Die 64-TG Split-Head Gated DeltaNet (32 Die 0 + 32 Die 1 -> ALL 60 cores!)
        //          Pre-applies norm_w * silu(z) ONCE per element -> sc.head_out + sc.head_sq4[64]!
        //          OR Dual-Die Full GQA Attention (10 layers)
        // --------------------------------------------------------------------
        const uint half_grid = num_tgs >> 1;
        if (L.is_linear) {
            if (args.stage_mask & 2u) {
            const uint slot_start = (num_tgs >= 64u)
                ? ((tgid < 32u) ? tgid : ((tgid >= half_grid && tgid < half_grid + 32u) ? (32u + (tgid - half_grid)) : 64u))
                : tgid;
            const uint slot_step = (num_tgs >= 64u) ? 64u : num_tgs;
            for (uint slot = slot_start; slot < 64u; slot += slot_step) {
                const uint hv = slot >> 1;
                const uint dv_half = slot & 1u;
                const uint dv_base = dv_half * 64u;
                const uint hk = hv >> 1;

                threadgroup float* q_s = s_buf;
                threadgroup float* k_s = s_buf + 128;
                threadgroup float* v_s = s_buf + 256;
                threadgroup float* out_s = s_buf + 320;

                const uint s0 = args.pos & 3u;
                const uint s1 = (args.pos + 1u) & 3u;
                const uint s2 = (args.pos + 2u) & 3u;
                const uint s_write = (args.pos + 3u) & 3u;

                if (tid < 128u) {
                    const uint q_idx = hk * 128 + tid;
                    const uint k_idx = 2048 + hk * 128 + tid;

                    device float* q_hist = L.state0 + q_idx * 4;
                    device const bfloat* qw = L.aux0 + q_idx * 4;
                    float q_new = sc.qkv[q_idx];
                    q_s[tid] = silu_f(fma(q_hist[s0], float(qw[0]),
                                      fma(q_hist[s1], float(qw[1]),
                                      fma(q_hist[s2], float(qw[2]), q_new * float(qw[3])))));

                    device float* k_hist = L.state0 + k_idx * 4;
                    device const bfloat* kw = L.aux0 + k_idx * 4;
                    float k_new = sc.qkv[k_idx];
                    k_s[tid] = silu_f(fma(k_hist[s0], float(kw[0]),
                                      fma(k_hist[s1], float(kw[1]),
                                      fma(k_hist[s2], float(kw[2]), k_new * float(kw[3])))));

                    if (dv_half == 0u && (hv & 1u) == 0u) {
                        q_hist[s_write] = q_new;
                        k_hist[s_write] = k_new;
                    }
                }
                if (tid < 64u) {
                    const uint v_idx = 4096 + hv * 128 + dv_base + tid;
                    device float* v_hist = L.state0 + v_idx * 4;
                    device const bfloat* vw = L.aux0 + v_idx * 4;
                    float v_new = sc.qkv[v_idx];
                    v_s[tid] = silu_f(fma(v_hist[s0], float(vw[0]),
                                      fma(v_hist[s1], float(vw[1]),
                                      fma(v_hist[s2], float(vw[2]), v_new * float(vw[3])))));
                    v_hist[s_write] = v_new;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg < 4u) {
                    float qsq = simd_sum(q_s[tid] * q_s[tid]);
                    float ksq = simd_sum(k_s[tid] * k_s[tid]);
                    if (lane == 0) { s_aux[sg] = qsq; s_aux[sg + 4] = ksq; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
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

                const float g = exp(-exp(float(L.aux1[hv])) * softplus_f(sc.a_in[hv] + float(L.aux2[hv])));
                const float beta = sigmoid_f(sc.b_in[hv]);
                const float4 q4 = ((threadgroup const float4*)q_s)[lane];
                const float4 k4 = ((threadgroup const float4*)k_s)[lane];
                device float4* S_head = (device float4*)(L.state1 + (ulong)hv * (128 * 128));

                for (uint dl = sg; dl < 64u; dl += 8u) {
                    const uint dv = dv_base + dl;
                    device float4* S_row = S_head + dv * 32;
                    float4 sv = S_row[lane] * g;
                    float kv_mem = simd_sum(dot(sv, k4));
                    float delta = (v_s[dl] - kv_mem) * beta;
                    sv = fma(k4, float4(delta), sv);
                    S_row[lane] = sv;
                    float o_val = simd_sum(dot(sv, q4));
                    if (lane == 0) out_s[dl] = o_val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Pre-apply norm_w * silu(z) -> head_out, plus 64-elem partial sq -> head_sq4!
                if (sg < 2u) {
                    const uint d = dv_base + tid;
                    const uint idx = hv * 128u + d;
                    float ov = out_s[tid];
                    float sq32 = simd_sum(ov * ov);
                    if (lane == 0) s_aux[sg] = sq32;
                    sc.head_out[idx] = ov * float(L.aux3[d]) * silu_f(sc.z[idx]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    sc.head_sq4[hv * 2u + dv_half] = s_aux[0] + s_aux[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        } else {
            // Full Attention: Stage B1 Q/K norm + partial RoPE + coherent FP16 KV cache write (tgid 0..17)
            device coherent(device) half* k_cache = (device coherent(device) half*)L.state0;
            device coherent(device) half* v_cache = (device coherent(device) half*)L.state1;

            if (args.stage_mask & 2u) for (uint work = tgid; work < 18u; work += num_tgs) {
                const bool is_q = (work < 16u);
                const uint h = is_q ? work : (work - 16u);
                float v = is_q ? sc.qkv[h * 512 + tid] : sc.k_tmp[h * 256 + tid];
                float s_sq = simd_sum(v * v);
                if (lane == 0) s_aux[sg] = s_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float tot = simd_sum((lane < 8) ? s_aux[lane] : 0.0f);
                    if (lane == 0) s_aux[0] = rsqrt(tot / 256.0f + args.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float nw = is_q ? float(L.aux0[tid]) : float(L.aux1[tid]);
                s_buf[tid] = v * s_aux[0] * nw;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float out_v = s_buf[tid];
                if (tid < 32u) {
                    float ang = float(args.pos) * ROPE_INV_FREQ[tid];
                    out_v = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
                } else if (tid < 64u) {
                    uint idx = tid - 32u;
                    float ang = float(args.pos) * ROPE_INV_FREQ[idx];
                    out_v = s_buf[tid] * cos(ang) + s_buf[idx] * sin(ang);
                }
                if (is_q) {
                    sc.q_rope[h * 256 + tid] = out_v;
                } else {
                    const ulong coff = ((ulong)h * (ulong)args.max_seq + (ulong)args.pos) * 256 + (ulong)tid;
#if Q36_KV_Q4
                    float vv = sc.v_tmp[h * 256 + tid];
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
                        const ulong boff = ((ulong)h * (ulong)args.max_seq + (ulong)args.pos) * 128ul + (ulong)(tid >> 1);
                        ((device coherent(device) uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                        ((device coherent(device) uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
                    }
                    if (lane == 0u) {
                        const ulong sc_base = 2ul * (ulong)args.max_seq * 128ul;
                        const ulong soff = ((ulong)h * (ulong)args.max_seq + (ulong)args.pos) * 8ul + (ulong)sg;
                        ((device coherent(device) half2*)((device coherent(device) uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                        ((device coherent(device) half2*)((device coherent(device) uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
                    }
#elif Q36_KV_INT8
                    float vv = sc.v_tmp[h * 256 + tid];
                    float k_am = simd_max(fabs(out_v));
                    if (lane == 0) s_aux[sg] = k_am;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float km = simd_max((lane < 8) ? s_aux[lane] : 0.0f);
                        if (lane == 0) s_aux[0] = km;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float k_max = s_aux[0];
                    float v_am = simd_max(fabs(vv));
                    if (lane == 0) s_aux[sg] = v_am;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float vm = simd_max((lane < 8) ? s_aux[lane] : 0.0f);
                        if (lane == 0) s_aux[0] = vm;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float v_max = s_aux[0];
                    float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
                    float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
                    ((device coherent(device) char*)k_cache)[coff] = (char)rint(clamp(out_v * k_inv, -127.0f, 127.0f));
                    ((device coherent(device) char*)v_cache)[coff] = (char)rint(clamp(vv * v_inv, -127.0f, 127.0f));
                    if (tid == 0) {
                        const ulong sc_base = 2ul * (ulong)args.max_seq * 256ul;
                        const ulong soff = (ulong)h * (ulong)args.max_seq + (ulong)args.pos;
                        ((device coherent(device) float*)((device coherent(device) uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
                        ((device coherent(device) float*)((device coherent(device) uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
                    }
#else
                    k_cache[coff] = half(out_v);
                    v_cache[coff] = half(sc.v_tmp[h * 256 + tid]);
#endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);

            // Stage B2: Dual-Die GQA Decode + Sigmoid Gate -> attn_half[4096] + attn_gsum[64] (8 Die 0 + 8 Die 1)
            const bool fa_active = (args.stage_mask & 2u) && ((tgid < 8u) || (tgid >= half_grid && tgid < half_grid + 8u));
            if (fa_active) {
                const uint hq = (tgid < 8u) ? tgid : (8u + (tgid - half_grid));
                const uint hkv = hq >> 3;
                const float scale = 0.0625f;
                const uint seq_len = args.pos + 1u;

                device const coherent(device) float4* qp = (device const coherent(device) float4*)(sc.q_rope + hq * 256 + lane * 8);
                const float4 q0 = qp[0], q1 = qp[1];

                float m_local = -INFINITY;
                float l_local = 0.0f;
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                const ulong kv_base = (ulong)hkv * (ulong)args.max_seq * 256;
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
                    const ulong toff = kv_base + (ulong)t * 256 + (ulong)(lane * 8);
#if Q36_KV_Q4
                    const ulong voff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 32ul + (ulong)lane;
                    const ulong soff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 8ul + (ulong)(lane >> 2);
                    uchar4 kpk = ((device const coherent(device) uchar4*)k_cache)[voff];
                    uchar4 vpk = ((device const coherent(device) uchar4*)v_cache)[voff];
                    float4 k0, k1, v0, v1;
                    q36_kv_unpack_pair(kpk, k_scales[soff], k0, k1);
                    q36_kv_unpack_pair(vpk, v_scales[soff], v0, v1);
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
                if (lane == 0) { s_gsum[sg] = m_local; s_gsum[8 + sg] = l_local; }
                ((threadgroup float4*)(s_buf + sg * 256 + lane * 8))[0] = a0;
                ((threadgroup float4*)(s_buf + sg * 256 + lane * 8))[1] = a1;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float m_global = -INFINITY;
                #pragma unroll
                for (uint s = 0; s < 8u; ++s) { if (s_gsum[8 + s] > 0.0f) m_global = max(m_global, s_gsum[s]); }
                float l_global = 0.0f, val_sum = 0.0f;
                #pragma unroll
                for (uint s = 0; s < 8u; ++s) {
                    if (s_gsum[8 + s] > 0.0f) {
                        float w = exp(s_gsum[s] - m_global);
                        l_global += s_gsum[8 + s] * w;
                        val_sum += s_buf[s * 256 + tid] * w;
                    }
                }
                half hv_out = half((val_sum / l_global) * sigmoid_f(sc.qkv[hq * 512 + 256 + tid]));
                sc.attn_half[hq * 256 + tid] = hv_out;
                float s32 = simd_sum(float(hv_out));
                if (lane == 0) s_aux[sg] = s32;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 4u) sc.attn_gsum[hq * 4 + tid] = s_aux[tid * 2] + s_aux[tid * 2 + 1];
            }
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }

        // --------------------------------------------------------------------
        // STAGE C: Load attn_half (or head_out * inv_rms for DeltaNet) -> s_buf + 2-row/SG out_proj!
        // --------------------------------------------------------------------
        if (args.stage_mask & 4u) {
        if (L.is_linear) {
            threadgroup float* inv_r_s = s_buf + 2048; // 32 floats (free space above 8 KB half[4096]!)
            if (tid < 32u) {
                float sq = sc.head_sq4[tid * 2u] + sc.head_sq4[tid * 2u + 1u];
                inv_r_s[tid] = rsqrt(sq / 128.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint g64 = tid >> 2;
            const uint sub4 = tid & 3u;
            const uint hv = g64 >> 1;
            const float inv_r = inv_r_s[hv];
            const uint base4 = g64 * 16u + sub4 * 4u;
            device const coherent(device) float4* src = (device const coherent(device) float4*)sc.head_out;
            threadgroup half4* dst = (threadgroup half4*)s_buf;

            half4 h0 = half4(src[base4 + 0u] * inv_r);
            half4 h1 = half4(src[base4 + 1u] * inv_r);
            half4 h2 = half4(src[base4 + 2u] * inv_r);
            half4 h3 = half4(src[base4 + 3u] * inv_r);
            dst[base4 + 0u] = h0;
            dst[base4 + 1u] = h1;
            dst[base4 + 2u] = h2;
            dst[base4 + 3u] = h3;

            float4 s4 = (float4(h0) + float4(h1)) + (float4(h2) + float4(h3));
            float gp = (s4.x + s4.y) + (s4.z + s4.w);
            gp += simd_shuffle_xor(gp, 1);
            gp += simd_shuffle_xor(gp, 2);
            if (sub4 == 0u) s_gsum[g64] = gp;
        } else {
            threadgroup half4* dst = (threadgroup half4*)s_buf;
            device const coherent(device) half4* src = (device const coherent(device) half4*)sc.attn_half;
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                dst[tid + i * 256u] = src[tid + i * 256u];
            }
            if (tid < 64u) s_gsum[tid] = sc.attn_gsum[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            for (uint row0 = global_sg * 2; row0 < 2048u; row0 += total_sgs * 2) {
                device const uchar* p0 = L.out_p + (ulong)row0 * (64ul * Q36_NE_GB);
                device const uchar* p1 = p0 + (64ul * Q36_NE_GB);
                float acc0 = 0.0f, acc1 = 0.0f;

                #pragma unroll
                for (uint iter = 0; iter < 2u; ++iter) {
                    const uint g = iter * 32u + lane;
                    const uint w_off = 256u + g * Q36_NE_WS;
                    threadgroup const half4* xp = (threadgroup const half4*)(((threadgroup half*)s_buf) + g * 64);
#if Q36_NE_BITS == 8u
                    float d0 = q8_dot_group_h4_tg(p0 + w_off, xp);
                    float d1 = q8_dot_group_h4_tg(p1 + w_off, xp);
#else
                    uint4 w0a = *(device const uint4*)(p0 + w_off);
                    uint4 w1a = *(device const uint4*)(p1 + w_off);
                    uint4 w0b = *(device const uint4*)(p0 + w_off + 16u);
                    uint4 w1b = *(device const uint4*)(p1 + w_off + 16u);

                    float d0 = 0.0f, d1 = 0.0f;
                    uint ws0[8] = { w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w };
                    uint ws1[8] = { w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w };
                    #pragma unroll
                    for (uint j = 0; j < 8u; ++j) {
                        float4 xa = float4(xp[j * 2])     * INV_NIB_POW;
                        float4 xb = float4(xp[j * 2 + 1]) * INV_NIB_POW;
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
                if (lane == 0) {
                    sc.hidden[row0]     += o0;
                    sc.hidden[row0 + 1] += o1;
                }
            }
        }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE D: post_attention_layernorm -> s_buf + Packed 257-Row Q8 Router + pre-scale!
        // --------------------------------------------------------------------
        if (args.stage_mask & 8u) {
        {
            const uint g = tid >> 3;
            const uint sub = tid & 7u;
            const uint off = g * 64 + sub * 8;
            device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden + off);
            float4 v0 = xp[0], v1 = xp[1];
            float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
            if (lane == 0) s_aux[sg] = s_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float tot = simd_sum((lane < 8) ? s_aux[lane] : 0.0f);
                if (lane == 0) s_aux[0] = rsqrt(tot / 2048.0f + args.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_rms = s_aux[0];
            device const bfloat4* wp = (device const bfloat4*)(L.post_attention_layernorm + off);
            float4 n0 = v0 * inv_rms * float4(wp[0]);
            float4 n1 = v1 * inv_rms * float4(wp[1]);
            ((threadgroup float4*)(s_buf + off))[0] = n0;
            ((threadgroup float4*)(s_buf + off))[1] = n1;

            float4 s4 = n0 + n1;
            float gpart = (s4.x + s4.y) + (s4.z + s4.w);
            gpart += simd_shuffle_xor(gpart, 1);
            gpart += simd_shuffle_xor(gpart, 2);
            gpart += simd_shuffle_xor(gpart, 4);
            if (sub == 0) s_gsum[g] = gpart;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Dual-Die Packed Q8 Router (strided for both 256/512 experts and smaller Macs!)
        {
            for (uint row = sg * num_tgs + tgid; row < ROUTER_ROWS; row += total_sgs) {
                const uint g = lane;
                device const uchar* rp = L.router_p + (ulong)row * 2176u;
                bfloat2 sb = ((device const bfloat2*)rp)[g];
                device const uint4* wp = (device const uint4*)(rp + 128u + g * 64u);
                threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64);
                float d = 0.0f;
                for (uint j = 0; j < 4u; ++j) {
                    uint4 qw = wp[j];
                    d += dot(float4(as_type<uchar4>(qw.x)), xp[j * 4 + 0]);
                    d += dot(float4(as_type<uchar4>(qw.y)), xp[j * 4 + 1]);
                    d += dot(float4(as_type<uchar4>(qw.z)), xp[j * 4 + 2]);
                    d += dot(float4(as_type<uchar4>(qw.w)), xp[j * 4 + 3]);
                }
                float res = simd_sum(fma(float(sb.x), d, float(sb.y) * s_gsum[g]));
                if (lane == 0) {
                    if (row == NUM_EXPERTS) sc.shared_logit[0] = res;
                    else                    sc.router_logits[row] = res;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
#if (Q36_NE_BITS == 4u) && (Q36_EXP_BITS == 4u)
        {
            threadgroup float4* sp = (threadgroup float4*)s_buf;
            sp[tid]       *= INV_NIB_POW;
            sp[tid + 256] *= INV_NIB_POW;
        }
#endif
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE E: Local Exact Register Top-K (NO extra grid_barrier!)
        // --------------------------------------------------------------------
        if (args.stage_mask & 16u) {
#if NUM_EXPERTS == 256u && TOP_K == 8u
            threadgroup float* cand_v = s_buf + 2048;
            threadgroup uint*  cand_i = (threadgroup uint*)(s_buf + 2112);

            float val = sc.router_logits[tid];
            uint my_id = tid;
            for (uint k = 0; k < 8u; ++k) {
                float v = val;
                uint idx = my_id;
                for (uint off = 16u; off > 0u; off >>= 1) {
                    float ov = simd_shuffle_xor(v, off);
                    uint oi = simd_shuffle_xor(idx, off);
                    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                }
                if (lane == 0u) {
                    cand_v[sg * 8u + k] = v;
                    cand_i[sg * 8u + k] = idx;
                }
                if (my_id == idx) val = -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float v0 = cand_v[lane];
                uint  i0 = cand_i[lane];
                float v1 = cand_v[lane + 32u];
                uint  i1 = cand_i[lane + 32u];
                for (uint k = 0; k < 8u; ++k) {
                    bool pick1 = (v1 > v0 || (v1 == v0 && i1 < i0));
                    float v = pick1 ? v1 : v0;
                    uint idx = pick1 ? i1 : i0;
                    for (uint off = 16u; off > 0u; off >>= 1) {
                        float ov = simd_shuffle_xor(v, off);
                        uint oi = simd_shuffle_xor(idx, off);
                        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                    }
                    if (lane == 0u) {
                        s_top_ids[k] = idx;
                        s_top_w[k] = v;
                    }
                    if (i0 == idx) v0 = -INFINITY;
                    if (i1 == idx) v1 = -INFINITY;
                }
                if (lane == 0u) {
                    float m = s_top_w[0];
                    float wsum = 0.0f;
                    for (uint k = 0; k < 8u; ++k) {
                        float e = exp(s_top_w[k] - m);
                        s_top_w[k] = e;
                        wsum += e;
                    }
                    float inv_w = 1.0f / wsum;
                    for (uint k = 0; k < 8u; ++k) s_top_w[k] *= inv_w;
                    s_top_w[8] = sigmoid_f(sc.shared_logit[0]);
                }
            }
#else
            if (sg == 0u) {
                float vals[EXP_REGS_PER_LANE];
                #pragma unroll
                for (uint r = 0u; r < EXP_REGS_PER_LANE; ++r) {
                    vals[r] = sc.router_logits[r * 32u + lane];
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
                        s_top_ids[k] = bi;
                        s_top_w[k] = bv;
                    }
                    if ((bi & 31u) == lane) {
                        vals[bi >> 5] = -INFINITY;
                    }
                }
                if (lane == 0u) {
                    float m = s_top_w[0];
                    float wsum = 0.0f;
                    for (uint k = 0u; k < TOP_K; ++k) {
                        float e = exp(s_top_w[k] - m);
                        s_top_w[k] = e;
                        wsum += e;
                    }
                    float inv_w = 1.0f / wsum;
                    for (uint k = 0u; k < TOP_K; ++k) s_top_w[k] *= inv_w;
                    s_top_w[TOP_K] = sigmoid_f(sc.shared_logit[0]);
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (args.stage_mask & 32u) {
            const uint g = lane;
            const float sum_x = s_gsum[g];
            threadgroup const float4* xp = (threadgroup const float4*)(s_buf + g * 64);

            for (uint flat = global_sg; flat < (NUM_SLOTS * 512u); flat += total_sgs) {
                const uint k_slot = flat >> 9;
                const uint row = flat & 511u;
                const bool is_shared = (k_slot == TOP_K);
                const ulong erow = is_shared ? (ulong)row : ((ulong)s_top_ids[k_slot] * 512ul + (ulong)row);

                float gd, ud;
                bfloat2 gsb, usb;
                if (is_shared) {
                    const uint w_off = 128u + g * Q36_NE_WS;
                    device const uchar* pg = L.sh_gate_up_p + erow * (64ul * Q36_NE_GB);
                    device const uchar* pu = pg + (32ul * Q36_NE_GB);
                    gsb = ((device const bfloat2*)pg)[g];
                    usb = ((device const bfloat2*)pu)[g];
#if Q36_NE_BITS == 8u
                    gd = q8_dot_group_f4_tg(pg + w_off, xp);
                    ud = q8_dot_group_f4_tg(pu + w_off, xp);
#else
                    uint4 gwa = *(device const uint4*)(pg + w_off);
                    uint4 uwa = *(device const uint4*)(pu + w_off);
                    uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                    uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
#if Q36_EXP_BITS == 4u
                    float4 xa = xp[0], xb = xp[1];
                    gd = acc_word_prescaled(gwa.x, xa, xb); ud = acc_word_prescaled(uwa.x, xa, xb);
                    xa = xp[2]; xb = xp[3]; gd += acc_word_prescaled(gwa.y, xa, xb); ud += acc_word_prescaled(uwa.y, xa, xb);
                    xa = xp[4]; xb = xp[5]; gd += acc_word_prescaled(gwa.z, xa, xb); ud += acc_word_prescaled(uwa.z, xa, xb);
                    xa = xp[6]; xb = xp[7]; gd += acc_word_prescaled(gwa.w, xa, xb); ud += acc_word_prescaled(uwa.w, xa, xb);
                    xa = xp[8]; xb = xp[9]; gd += acc_word_prescaled(gwb.x, xa, xb); ud += acc_word_prescaled(uwb.x, xa, xb);
                    xa = xp[10]; xb = xp[11]; gd += acc_word_prescaled(gwb.y, xa, xb); ud += acc_word_prescaled(uwb.y, xa, xb);
                    xa = xp[12]; xb = xp[13]; gd += acc_word_prescaled(gwb.z, xa, xb); ud += acc_word_prescaled(uwb.z, xa, xb);
                    xa = xp[14]; xb = xp[15]; gd += acc_word_prescaled(gwb.w, xa, xb); ud += acc_word_prescaled(uwb.w, xa, xb);
#else
                    float4 xa = xp[0] * INV_NIB_POW, xb = xp[1] * INV_NIB_POW;
                    gd = acc_word_prescaled(gwa.x, xa, xb); ud = acc_word_prescaled(uwa.x, xa, xb);
                    xa = xp[2] * INV_NIB_POW; xb = xp[3] * INV_NIB_POW; gd += acc_word_prescaled(gwa.y, xa, xb); ud += acc_word_prescaled(uwa.y, xa, xb);
                    xa = xp[4] * INV_NIB_POW; xb = xp[5] * INV_NIB_POW; gd += acc_word_prescaled(gwa.z, xa, xb); ud += acc_word_prescaled(uwa.z, xa, xb);
                    xa = xp[6] * INV_NIB_POW; xb = xp[7] * INV_NIB_POW; gd += acc_word_prescaled(gwa.w, xa, xb); ud += acc_word_prescaled(uwa.w, xa, xb);
                    xa = xp[8] * INV_NIB_POW; xb = xp[9] * INV_NIB_POW; gd += acc_word_prescaled(gwb.x, xa, xb); ud += acc_word_prescaled(uwb.x, xa, xb);
                    xa = xp[10] * INV_NIB_POW; xb = xp[11] * INV_NIB_POW; gd += acc_word_prescaled(gwb.y, xa, xb); ud += acc_word_prescaled(uwb.y, xa, xb);
                    xa = xp[12] * INV_NIB_POW; xb = xp[13] * INV_NIB_POW; gd += acc_word_prescaled(gwb.z, xa, xb); ud += acc_word_prescaled(uwb.z, xa, xb);
                    xa = xp[14] * INV_NIB_POW; xb = xp[15] * INV_NIB_POW; gd += acc_word_prescaled(gwb.w, xa, xb); ud += acc_word_prescaled(uwb.w, xa, xb);
#endif
#endif
                } else {
#if USE_MOE_Q3
                    device const uchar* pg = L.sw_gate_up_p + erow * 1792u;
                    device const uchar* pu = pg + 896u;
                    uint4 glo = *(device const uint4*)(pg + 128u + g * 16u);
                    uint2 ghi = *(device const uint2*)(pg + 640u + g * 8u);
                    uint4 ulo = *(device const uint4*)(pu + 128u + g * 16u);
                    uint2 uhi = *(device const uint2*)(pu + 640u + g * 8u);
                    gd = acc_q3_16_prescaled(glo.x, ghi.x,       xp)
                       + acc_q3_16_prescaled(glo.y, ghi.x >> 16, xp + 4)
                       + acc_q3_16_prescaled(glo.z, ghi.y,       xp + 8)
                       + acc_q3_16_prescaled(glo.w, ghi.y >> 16, xp + 12);
                    ud = acc_q3_16_prescaled(ulo.x, uhi.x,       xp)
                       + acc_q3_16_prescaled(ulo.y, uhi.x >> 16, xp + 4)
                       + acc_q3_16_prescaled(ulo.z, uhi.y,       xp + 8)
                       + acc_q3_16_prescaled(ulo.w, uhi.y >> 16, xp + 12);
                    gsb = ((device const bfloat2*)pg)[g];
                    usb = ((device const bfloat2*)pu)[g];
#else
                    const uint w_off = 128u + g * Q36_EXP_WS;
                    device const uchar* pg = L.sw_gate_up_p + erow * (64ul * Q36_EXP_GB);
                    device const uchar* pu = pg + (32ul * Q36_EXP_GB);
                    gsb = ((device const bfloat2*)pg)[g];
                    usb = ((device const bfloat2*)pu)[g];
#if Q36_EXP_BITS == 8u
                    gd = q8_dot_group_f4_tg(pg + w_off, xp);
                    ud = q8_dot_group_f4_tg(pu + w_off, xp);
#else
                    uint4 gwa = *(device const uint4*)(pg + w_off);
                    uint4 uwa = *(device const uint4*)(pu + w_off);
                    uint4 gwb = *(device const uint4*)(pg + w_off + 16u);
                    uint4 uwb = *(device const uint4*)(pu + w_off + 16u);
#if Q36_NE_BITS == 4u
                    float4 xa = xp[0], xb = xp[1];
                    gd = acc_word_prescaled(gwa.x, xa, xb); ud = acc_word_prescaled(uwa.x, xa, xb);
                    xa = xp[2]; xb = xp[3]; gd += acc_word_prescaled(gwa.y, xa, xb); ud += acc_word_prescaled(uwa.y, xa, xb);
                    xa = xp[4]; xb = xp[5]; gd += acc_word_prescaled(gwa.z, xa, xb); ud += acc_word_prescaled(uwa.z, xa, xb);
                    xa = xp[6]; xb = xp[7]; gd += acc_word_prescaled(gwa.w, xa, xb); ud += acc_word_prescaled(uwa.w, xa, xb);
                    xa = xp[8]; xb = xp[9]; gd += acc_word_prescaled(gwb.x, xa, xb); ud += acc_word_prescaled(uwb.x, xa, xb);
                    xa = xp[10]; xb = xp[11]; gd += acc_word_prescaled(gwb.y, xa, xb); ud += acc_word_prescaled(uwb.y, xa, xb);
                    xa = xp[12]; xb = xp[13]; gd += acc_word_prescaled(gwb.z, xa, xb); ud += acc_word_prescaled(uwb.z, xa, xb);
                    xa = xp[14]; xb = xp[15]; gd += acc_word_prescaled(gwb.w, xa, xb); ud += acc_word_prescaled(uwb.w, xa, xb);
#else
                    float4 xa = xp[0] * INV_NIB_POW, xb = xp[1] * INV_NIB_POW;
                    gd = acc_word_prescaled(gwa.x, xa, xb); ud = acc_word_prescaled(uwa.x, xa, xb);
                    xa = xp[2] * INV_NIB_POW; xb = xp[3] * INV_NIB_POW; gd += acc_word_prescaled(gwa.y, xa, xb); ud += acc_word_prescaled(uwa.y, xa, xb);
                    xa = xp[4] * INV_NIB_POW; xb = xp[5] * INV_NIB_POW; gd += acc_word_prescaled(gwa.z, xa, xb); ud += acc_word_prescaled(uwa.z, xa, xb);
                    xa = xp[6] * INV_NIB_POW; xb = xp[7] * INV_NIB_POW; gd += acc_word_prescaled(gwa.w, xa, xb); ud += acc_word_prescaled(uwa.w, xa, xb);
                    xa = xp[8] * INV_NIB_POW; xb = xp[9] * INV_NIB_POW; gd += acc_word_prescaled(gwb.x, xa, xb); ud += acc_word_prescaled(uwb.x, xa, xb);
                    xa = xp[10] * INV_NIB_POW; xb = xp[11] * INV_NIB_POW; gd += acc_word_prescaled(gwb.y, xa, xb); ud += acc_word_prescaled(uwb.y, xa, xb);
                    xa = xp[12] * INV_NIB_POW; xb = xp[13] * INV_NIB_POW; gd += acc_word_prescaled(gwb.z, xa, xb); ud += acc_word_prescaled(uwb.z, xa, xb);
                    xa = xp[14] * INV_NIB_POW; xb = xp[15] * INV_NIB_POW; gd += acc_word_prescaled(gwb.w, xa, xb); ud += acc_word_prescaled(uwb.w, xa, xb);
#endif
#endif
#endif
                }
                float g0 = simd_sum(fma(float(gsb.x), gd, float(gsb.y) * sum_x));
                float u0 = simd_sum(fma(float(usb.x), ud, float(usb.y) * sum_x));
                if (lane == 0) sc.inter[flat] = half(silu_f(g0) * u0);
            }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);

        // --------------------------------------------------------------------
        // STAGE G: Load inter[4608] + Packed 1-buf MoE Down (9.4 KB TG SRAM -> 3 TGs/core!)
        // --------------------------------------------------------------------
        if (args.stage_mask & 64u) {
        threadgroup half* inter_s = (threadgroup half*)s_buf;
        {
            device const coherent(device) half4* src = (device const coherent(device) half4*)sc.inter;
            threadgroup half4* dst = (threadgroup half4*)inter_s;
            for (uint i = tid; i < (NUM_SLOTS * 128u); i += 256u) dst[i] = src[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint g_dn = hlane >> 1;
            const uint half_g = hlane & 1u;
            const uint x_off = hlane * 32u;
            const uint w_off = 32u + g_dn * 32u + half_g * 16u;

            for (uint row = global_hw; row < 2048u; row += total_hws) {
                float acc = 0.0f;
                for (uint k = 0; k < NUM_SLOTS; ++k) {
                    const bool is_shared = (k == TOP_K);
                    const float kw = s_top_w[k];
                    const ulong erow = is_shared ? (ulong)row : ((ulong)s_top_ids[k] * 2048ul + (ulong)row);

                    threadgroup const half4* xp = (threadgroup const half4*)(inter_s + k * 512u + x_off);
                    float4 xa0 = float4(xp[0]), xb0 = float4(xp[1]), xa1 = float4(xp[2]), xb1 = float4(xp[3]);
                    float4 xa2 = float4(xp[4]), xb2 = float4(xp[5]), xa3 = float4(xp[6]), xb3 = float4(xp[7]);
                    float4 s4 = ((xa0 + xb0) + (xa1 + xb1)) + ((xa2 + xb2) + (xa3 + xb3));
                    float sum_x32 = (s4.x + s4.y) + (s4.z + s4.w);

                    bfloat2 sb;
                    float d;
                    if (is_shared) {
                        device const uchar* p = L.sh_down_p + erow * (8ul * Q36_NE_GB);
                        sb = ((device const bfloat2*)p)[g_dn];
#if Q36_NE_BITS == 8u
                        d = q8_dot_32_f4(p + 32u + g_dn * 64u + half_g * 32u, xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3);
#else
                        uint4 w = *(device const uint4*)(p + 32u + g_dn * 32u + half_g * 16u);
                        d = acc_word_prescaled(w.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                          + acc_word_prescaled(w.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                          + acc_word_prescaled(w.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                          + acc_word_prescaled(w.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);
#endif
                    } else {
#if USE_MOE_Q3
                        device const uchar* p = L.sw_down_p + erow * 224u;
                        sb = ((device const bfloat2*)p)[g_dn];
                        uint2 lo2 = *(device const uint2*)(p + 32u + g_dn * 16u + half_g * 8u);
                        uint  hi1 = *(device const uint*)(p + 160u + g_dn * 8u + half_g * 4u);
                        d = acc_q3_16_raw(lo2.x, hi1,       xa0, xb0, xa1, xb1)
                          + acc_q3_16_raw(lo2.y, hi1 >> 16, xa2, xb2, xa3, xb3);
#elif Q36_EXP_BITS == 8u
                        device const uchar* p = L.sw_down_p + erow * (8ul * Q36_EXP_GB);
                        sb = ((device const bfloat2*)p)[g_dn];
                        d = q8_dot_32_f4(p + 32u + g_dn * 64u + half_g * 32u, xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3);
#else
                        device const uchar* p = L.sw_down_p + erow * (8ul * Q36_EXP_GB);
                        sb = ((device const bfloat2*)p)[g_dn];
                        uint4 w = *(device const uint4*)(p + 32u + g_dn * 32u + half_g * 16u);
                        d = acc_word_prescaled(w.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                          + acc_word_prescaled(w.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                          + acc_word_prescaled(w.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                          + acc_word_prescaled(w.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);
#endif
                    }

                    acc += kw * fma(float(sb.x), d, float(sb.y) * sum_x32);
                }

                acc += simd_shuffle_xor(acc, 8);
                acc += simd_shuffle_xor(acc, 4);
                acc += simd_shuffle_xor(acc, 2);
                acc += simd_shuffle_xor(acc, 1);
                if (hlane == 0) sc.hidden[row] += acc;
            }
        }
        }
        grid_barrier(bar, tid, num_tgs, expected_epoch);
    }

    // 2. Final RMSNorm + Pre-Scale (tgid == 0) ready directly for lm_head!
    if (tgid == 0) {
        const uint g = tid >> 3;
        const uint sub = tid & 7u;
        const uint off = g * 64 + sub * 8;
        device const coherent(device) float4* xp = (device const coherent(device) float4*)(sc.hidden + off);
        float4 v0 = xp[0], v1 = xp[1];
        float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0) s_aux[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum((lane < 8) ? s_aux[lane] : 0.0f);
            if (lane == 0) s_aux[0] = rsqrt(tot / 2048.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = s_aux[0];
        device const bfloat4* wp = (device const bfloat4*)(sc.final_norm_w + off);
        float4 n0 = v0 * inv_rms * float4(wp[0]);
        float4 n1 = v1 * inv_rms * float4(wp[1]);
#if Q36_NE_BITS == 8u
        ((device coherent(device) float4*)(sc.final_scaled + off))[0] = n0;
        ((device coherent(device) float4*)(sc.final_scaled + off))[1] = n1;
#else
        ((device coherent(device) float4*)(sc.final_scaled + off))[0] = n0 * INV_NIB_POW;
        ((device coherent(device) float4*)(sc.final_scaled + off))[1] = n1 * INV_NIB_POW;
#endif
        float4 s4 = n0 + n1;
        float gpart = (s4.x + s4.y) + (s4.z + s4.w);
        gpart += simd_shuffle_xor(gpart, 1);
        gpart += simd_shuffle_xor(gpart, 2);
        gpart += simd_shuffle_xor(gpart, 4);
        if (sub == 0) sc.final_gsum[g] = gpart;
    }
}
