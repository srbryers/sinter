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

inline void q36p_kv_unpack_pair(uchar4 pk, half2 sm, thread float4& v0, thread float4& v1) {
    const float sc = float(sm.x);
    const float mn = float(sm.y);
    v0 = float4(float(pk.x & 0xFu), float(pk.x >> 4), float(pk.y & 0xFu), float(pk.y >> 4)) * sc + mn;
    v1 = float4(float(pk.z & 0xFu), float(pk.z >> 4), float(pk.w & 0xFu), float(pk.w >> 4)) * sc + mn;
}
#define Q36_NE_GB  ((Q36_NE_BITS  == 8u) ? 68ul : 36ul)
#define Q36_EXP_GB ((Q36_EXP_BITS == 8u) ? 68ul : 36ul)

// ============================================================================
// sinter Phase 3 — Hardware-MMA Batched Metal 4 Prompt Prefill
// Uses Apple9 simdgroup_matrix<half, 8, 8> -> simdgroup_matrix<float, 8, 8>
// with BM=32, BN=32, BK=64 (exact Q4 group_size!) for dense + bucketed MoE!
// ============================================================================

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

inline void unpack_q4_u32_to_half(uint word, float sc, float bi, threadgroup half* dst) {
    dst[0] = half(fma(float( word        & 0xFu), sc, bi));
    dst[1] = half(fma(float((word >>  4) & 0xFu), sc, bi));
    dst[2] = half(fma(float((word >>  8) & 0xFu), sc, bi));
    dst[3] = half(fma(float((word >> 12) & 0xFu), sc, bi));
    dst[4] = half(fma(float((word >> 16) & 0xFu), sc, bi));
    dst[5] = half(fma(float((word >> 20) & 0xFu), sc, bi));
    dst[6] = half(fma(float((word >> 24) & 0xFu), sc, bi));
    dst[7] = half(fma(float((word >> 28) & 0xFu), sc, bi));
}

#if USE_MOE_Q3
inline void unpack_q3_16_to_half(uint lo, uint hi16, float sc, float bi, threadgroup half* dst) {
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) {
        uint q = ((lo >> (i * 2u)) & 3u) | (((hi16 >> i) & 1u) << 2);
        dst[i] = half(fma(float(q), sc, bi));
    }
}
#endif

struct BatchArgs {
    uint B;
    uint start_pos;
    uint max_seq;
    uint M;
    uint K;
    uint add_residual;
    float eps;
};

// ============================================================================
// 1. Batched Packed Q4 Embedding Lookup: Grid (B, 1, 1), TG (256, 1, 1)
// ============================================================================
kernel void embed_q4_batch(
    device const uchar*  packed    [[buffer(0)]],
    device const uint*   token_ids [[buffer(1)]],
    device float*        out       [[buffer(2)]], // [B, 2048]
    constant BatchArgs&  args      [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= args.B) return;
    const ulong tok = (ulong)token_ids[b];
    device const uchar* ep = packed + tok * (32ul * Q36_NE_GB);
    const uint g = tid >> 3;
    const bfloat2 sb = ((device const bfloat2*)ep)[g];
    const float sv = float(sb.x);
    const float bv = float(sb.y);
    device float* dst = out + (ulong)b * 2048 + tid * 8;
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

// ============================================================================
// 2. Batched RMSNorm -> x_norm [B, 2048] + x_gsum [B, 32]
//    Grid: (B, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void rmsnorm_prescale_batch(
    device const float*  x        [[buffer(0)]], // [B, 2048]
    device const bfloat* w        [[buffer(1)]], // [2048]
    device float*        x_scaled [[buffer(2)]], // unused alias
    device float*        x_gsum   [[buffer(3)]], // [B, 32]
    device float*        x_norm   [[buffer(4)]], // [B, 2048]
    constant BatchArgs&  args     [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= args.B) return;
    (void)x_scaled;

    threadgroup float sg_sq[8];
    threadgroup float g_inv;

    const uint g = tid >> 3;
    const uint sub = tid & 7u;
    const uint off = g * 64 + sub * 8;

    device const float4* xp = (device const float4*)(x + (ulong)b * 2048 + off);
    float4 v0 = xp[0], v1 = xp[1];
    float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0) sg_sq[sg] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum((lane < 8) ? sg_sq[lane] : 0.0f);
        if (lane == 0) g_inv = rsqrt(tot / 2048.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = g_inv;
    device const bfloat4* wp = (device const bfloat4*)(w + off);
    float4 n0 = v0 * inv_rms * float4(wp[0]);
    float4 n1 = v1 * inv_rms * float4(wp[1]);

    device float4* np = (device float4*)(x_norm + (ulong)b * 2048 + off);
    np[0] = n0;
    np[1] = n1;

    float4 s4 = n0 + n1;
    float gpart = (s4.x + s4.y) + (s4.z + s4.w);
    gpart += simd_shuffle_xor(gpart, 1);
    gpart += simd_shuffle_xor(gpart, 2);
    gpart += simd_shuffle_xor(gpart, 4);
    if (sub == 0) x_gsum[b * 32 + g] = gpart;
}

// ============================================================================
// 3. Hardware-MMA Batched Q4 GEMM (works for ANY K multiple of 64, ANY M, ANY B!)
//    Tile: BM=32 rows x BN=32 tokens x BK=64 (1 Q4 group!). 8 KB TG SRAM!
//    Grid: (ceil(M / 32), ceil(B / 32), 1), TG: (128, 1, 1) -> 4 SGs!
// ============================================================================
template<uint BITS, bool ALIAS = false>
kernel void q4_gemm_mma_batch_tpl(
    device const uchar*  packed [[buffer(0)]],
    device const float*  x      [[buffer(1)]], // [B, K] unscaled float32
    device float*        y      [[buffer(2)]], // [B, M] float32
    constant BatchArgs&  args   [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  s_w[32 * 64]; // 4 KB: [32_m, 64_k]
    threadgroup half  s_x[32 * 64]; // 4 KB: [32_n, 64_k]
    threadgroup float s_out[4 * 64]; // 1 KB: 4 SGs x [8_m, 8_n] staging

    const uint row_base = tgid.x * 32u;
    const uint tok_base = tgid.y * 32u;
    if (row_base >= args.M || tok_base >= args.B) return;

    const uint num_groups = args.K >> 6; // K / 64
    const uint sb_bytes = num_groups * 4u;
    const ulong row_bytes = (ulong)num_groups * ((BITS == 8u) ? 68ul : 36ul);
    const uint r_loc = tid >> 2;   // 0..31
    const uint k_qtr = tid & 3u;   // 0..3 -> 16 elements

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint global_r = row_base + r_loc;
    const uint global_t = tok_base + r_loc;
    const bool r_valid = (global_r < args.M);
    const bool t_valid = (global_t < args.B);
    device const uchar* r_ptr = r_valid ? (packed + (ulong)global_r * row_bytes) : packed;

    for (uint g = 0; g < num_groups; ++g) {
        // 1) Cooperatively dequantize W[row_base..+32, g*64..+64] -> s_w (128 threads x 16 elems)
        threadgroup half* wd = s_w + r_loc * 64 + k_qtr * 16;
        if (r_valid) {
            const bfloat2 sb = ((device const bfloat2*)r_ptr)[g];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            if constexpr (BITS == 8u) {
                device const uchar* qp = r_ptr + sb_bytes + g * 64u + k_qtr * 16u;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    wd[i] = half(fma(float(qp[i]), sc, bi));
                }
            } else {
                const uint2 w2 = *(device const uint2*)(r_ptr + sb_bytes + g * 32u + k_qtr * 8u);
                unpack_q4_u32_to_half(w2.x, sc, bi, wd);
                unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8);
            }
        } else {
            ((threadgroup half4*)wd)[0] = half4(0);
            ((threadgroup half4*)wd)[1] = half4(0);
            ((threadgroup half4*)wd)[2] = half4(0);
            ((threadgroup half4*)wd)[3] = half4(0);
        }

        // 2) Cooperatively load X[tok_base..+32, g*64..+64] -> s_x
        threadgroup half4* xd = (threadgroup half4*)(s_x + r_loc * 64 + k_qtr * 16);
        if (t_valid) {
            device const float4* xs = (device const float4*)(x + (ulong)global_t * args.K + g * 64 + k_qtr * 16);
            xd[0] = half4(xs[0]);
            xd[1] = half4(xs[1]);
            xd[2] = half4(xs[2]);
            xd[3] = half4(xs[3]);
        } else {
            xd[0] = half4(0); xd[1] = half4(0); xd[2] = half4(0); xd[3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Hardware 8x8x8 MMA: 4 SGs cover 32 rows (8 rows/SG), 4 cols of 8 tokens!
        const uint m_off = sg * 8u;
        #pragma unroll
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mw;
            simdgroup_load(mw, s_w + m_off * 64 + kk, 64);

            simdgroup_half8x8 mx0, mx1, mx2, mx3;
            simdgroup_load(mx0, s_x +  0 * 64 + kk, 64, ulong2(0, 0), true);
            simdgroup_load(mx1, s_x +  8 * 64 + kk, 64, ulong2(0, 0), true);
            simdgroup_load(mx2, s_x + 16 * 64 + kk, 64, ulong2(0, 0), true);
            simdgroup_load(mx3, s_x + 24 * 64 + kk, 64, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
            simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4) Store [8_m, 8_n] blocks per SG via s_out staging (handles arbitrary M and B!)
    const uint m_off = sg * 8u;
    threadgroup float* so = s_out + sg * 64;
    const uint lane = tid & 31u;

    for (uint c = 0; c < 4u; ++c) {
        if (c == 0u)      simdgroup_store(acc0, so, 8);
        else if (c == 1u) simdgroup_store(acc1, so, 8);
        else if (c == 2u) simdgroup_store(acc2, so, 8);
        else              simdgroup_store(acc3, so, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_off = c * 8u;
        // 32 lanes write 64 floats (2 floats/lane)
        #pragma unroll
        for (uint p = 0; p < 2u; ++p) {
            const uint idx = lane + p * 32u;
            const uint i = idx >> 3;   // 0..7 (row)
            const uint j = idx & 7u;   // 0..7 (token)
            const uint rr = row_base + m_off + i;
            const uint tt = tok_base + n_off + j;
            if (rr < args.M && tt < args.B) {
                const ulong dst_i = (ulong)tt * args.M + rr;
                if (args.add_residual != 0u) y[dst_i] += so[idx];
                else                         y[dst_i]  = so[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("q4_gemm_mma_batch")]]
kernel void q4_gemm_mma_batch_tpl<Q36_NE_BITS, false>(
    device const uchar*  packed [[buffer(0)]],
    device const float*  x      [[buffer(1)]],
    device float*        y      [[buffer(2)]],
    constant BatchArgs&  args   [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
);

template [[host_name("q4_gemm_mma_batch_q4")]]
kernel void q4_gemm_mma_batch_tpl<4u, true>(
    device const uchar*  packed [[buffer(0)]],
    device const float*  x      [[buffer(1)]],
    device float*        y      [[buffer(2)]],
    constant BatchArgs&  args   [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
);

// ============================================================================
// 5A. Batched Causal Conv1d + SiLU over B tokens (8,192 channels in parallel!)
//     Grid: (8192 / 256 = 32, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void deltanet_conv1d_batch(
    device const float*  qkv_in     [[buffer(0)]], // [B, 8192]
    device float*        conv_state [[buffer(1)]], // [8192, 4] ring buffer
    device const bfloat* conv_w     [[buffer(2)]], // [8192, 4]
    device float*        qkv_conv   [[buffer(3)]], // [B, 8192]
    constant BatchArgs&  args       [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;

    device float* hist = conv_state + gid * 4;
    device const bfloat* cw = conv_w + gid * 4;
    const float w0 = float(cw[0]);
    const float w1 = float(cw[1]);
    const float w2 = float(cw[2]);
    const float w3 = float(cw[3]);

    uint pos = args.start_pos;
    float h0 = hist[pos & 3u];
    float h1 = hist[(pos + 1u) & 3u];
    float h2 = hist[(pos + 2u) & 3u];

    const uint B = args.B;
    for (uint b = 0; b < B; ++b) {
        float x_new = qkv_in[(ulong)b * 8192 + gid];
        float conv = fma(h0, w0, fma(h1, w1, fma(h2, w2, x_new * w3)));
        qkv_conv[(ulong)b * 8192 + gid] = silu_f(conv);
        hist[(pos + 3u) & 3u] = x_new;
        h0 = h1;
        h1 = h2;
        h2 = x_new;
        pos += 1u;
    }
}

// ============================================================================
// 5B. High-Throughput 8-Token TG-SRAM Tiled Gated DeltaNet Recurrence (128 TGs: 32 heads x 4 chunks!)
//     Loads S[hv, dv, :] ONCE into registers, tiles 8 tokens in 10.3 KB TG-SRAM -> 20x fewer barriers!
//     Grid: (32, 4, 1), TG: (256, 1, 1)
// ============================================================================
kernel void deltanet_recur_batch(
    device const float*  qkv_conv [[buffer(0)]], // [B, 8192]
    device const float*  a_in     [[buffer(1)]], // [B, 32]
    device const float*  b_in     [[buffer(2)]], // [B, 32]
    device const bfloat* a_log    [[buffer(3)]], // [32]
    device const bfloat* dt_bias  [[buffer(4)]], // [32]
    device float*        state    [[buffer(5)]], // [32, 128, 128]
    device float*        head_out [[buffer(6)]], // [B, 4096]
    device float*        head_sq4 [[buffer(7)]], // [B, 128]
    constant BatchArgs&  args     [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float4 q_tile[8][32];
    threadgroup float4 k_tile[8][32];
    threadgroup float  v_tile[8][32];
    threadgroup float  out_tile[8][32];
    threadgroup float  g_tile[8];
    threadgroup float  beta_tile[8];

    const uint hv = tgid.x;
    const uint dv_chunk = tgid.y;
    const uint dv_base = dv_chunk * 32;
    const uint hk = hv >> 1;

    const float neg_exp_a = -exp(float(a_log[hv]));
    const float dtb = float(dt_bias[hv]);

    device float4* S_head = (device float4*)(state + (ulong)hv * (128 * 128));
    const uint dv0 = dv_base + sg;
    const uint dv1 = dv_base + 8 + sg;
    const uint dv2 = dv_base + 16 + sg;
    const uint dv3 = dv_base + 24 + sg;

    float4 sv0 = S_head[dv0 * 32 + lane];
    float4 sv1 = S_head[dv1 * 32 + lane];
    float4 sv2 = S_head[dv2 * 32 + lane];
    float4 sv3 = S_head[dv3 * 32 + lane];

    const uint B = args.B;
    for (uint b0 = 0; b0 < B; b0 += 8u) {
        const uint b_cnt = min(8u, B - b0);
        // Parallel 8-token load + SIMD L2-norm (1 barrier per 8 tokens!)
        if (sg < b_cnt) {
            const uint bt = b0 + sg;
            device const float* qkv_t = qkv_conv + (ulong)bt * 8192;
            float4 qv = ((device const float4*)(qkv_t + hk * 128))[lane];
            float4 kv = ((device const float4*)(qkv_t + 2048 + hk * 128))[lane];
            float tq = simd_sum(dot(qv, qv));
            float tk = simd_sum(dot(kv, kv));
            q_tile[sg][lane] = qv * (rsqrt(tq / 128.0f + 1e-6f) * (1.0f / 128.0f));
            k_tile[sg][lane] = kv * (rsqrt(tk / 128.0f + 1e-6f) * rsqrt(128.0f));
            v_tile[sg][lane] = qkv_t[4096 + hv * 128 + dv_base + lane];
            if (lane == 0u) {
                g_tile[sg]    = exp(neg_exp_a * softplus_f(a_in[bt * 32 + hv] + dtb));
                beta_tile[sg] = sigmoid_f(b_in[bt * 32 + hv]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < b_cnt; ++t) {
            const float g = g_tile[t];
            const float beta = beta_tile[t];
            const float4 q4 = q_tile[t][lane];
            const float4 k4 = k_tile[t][lane];

            sv0 *= g;
            float delta0 = (v_tile[t][sg] - simd_sum(dot(sv0, k4))) * beta;
            sv0 = fma(k4, float4(delta0), sv0);
            float o0 = simd_sum(dot(sv0, q4));

            sv1 *= g;
            float delta1 = (v_tile[t][8 + sg] - simd_sum(dot(sv1, k4))) * beta;
            sv1 = fma(k4, float4(delta1), sv1);
            float o1 = simd_sum(dot(sv1, q4));

            sv2 *= g;
            float delta2 = (v_tile[t][16 + sg] - simd_sum(dot(sv2, k4))) * beta;
            sv2 = fma(k4, float4(delta2), sv2);
            float o2 = simd_sum(dot(sv2, q4));

            sv3 *= g;
            float delta3 = (v_tile[t][24 + sg] - simd_sum(dot(sv3, k4))) * beta;
            sv3 = fma(k4, float4(delta3), sv3);
            float o3 = simd_sum(dot(sv3, q4));

            if (lane == 0) {
                out_tile[t][sg]      = o0;
                out_tile[t][8 + sg]  = o1;
                out_tile[t][16 + sg] = o2;
                out_tile[t][24 + sg] = o3;
                device float* ho = head_out + (ulong)(b0 + t) * 4096 + hv * 128;
                ho[dv0] = o0;
                ho[dv1] = o1;
                ho[dv2] = o2;
                ho[dv3] = o3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < b_cnt) {
            float ov = out_tile[sg][lane];
            float sq32 = simd_sum(ov * ov);
            if (lane == 0) head_sq4[(b0 + sg) * 128 + hv * 4 + dv_chunk] = sq32;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    S_head[dv0 * 32 + lane] = sv0;
    S_head[dv1 * 32 + lane] = sv1;
    S_head[dv2 * 32 + lane] = sv2;
    S_head[dv3 * 32 + lane] = sv3;
}

// ============================================================================
// 5C. Batched DeltaNet RMSNormGated (writes unscaled float32 attn_norm for MMA out_proj!)
//     Grid: (32, B, 1), TG: (128, 1, 1)
// ============================================================================
kernel void deltanet_norm_prescale_batch(
    device const float*  head_out  [[buffer(0)]], // [B, 4096]
    device const float*  head_sq4  [[buffer(1)]], // [B, 128]
    device const float*  z         [[buffer(2)]], // [B, 4096]
    device const bfloat* norm_w    [[buffer(3)]], // [128]
    device float*        attn_norm [[buffer(4)]], // [B, 4096] unscaled!
    device float*        attn_gsum [[buffer(5)]], // unused
    constant BatchArgs&  args      [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    (void)attn_gsum;
    const uint hv = tgid.x;
    const uint b  = tgid.y;
    if (b >= args.B) return;

    const float sq = (head_sq4[b * 128 + hv * 4 + 0] + head_sq4[b * 128 + hv * 4 + 1])
                   + (head_sq4[b * 128 + hv * 4 + 2] + head_sq4[b * 128 + hv * 4 + 3]);
    const float inv_rms = rsqrt(sq / 128.0f + args.eps);

    const ulong idx = (ulong)b * 4096 + hv * 128 + tid;
    attn_norm[idx] = head_out[idx] * inv_rms * float(norm_w[tid]) * silu_f(z[idx]);
}

// ============================================================================
// 6A. Batched Full Attention Q/K Norm + Partial RoPE + KV Cache Write
//     Grid: (18, B, 1), TG: (256, 1, 1)
// ============================================================================
kernel void attn_qk_norm_rope_kv_batch(
    device const float*  q_proj_out [[buffer(0)]], // [B, 8192]
    device const float*  k_proj_out [[buffer(1)]], // [B, 512]
    device const float*  v_proj_out [[buffer(2)]], // [B, 512]
    device const bfloat* q_norm_w   [[buffer(3)]], // [256]
    device const bfloat* k_norm_w   [[buffer(4)]], // [256]
    device float*        q_rope     [[buffer(5)]], // [B, 4096]
    device half*         k_cache    [[buffer(6)]], // [2, max_seq, 256]
    device half*         v_cache    [[buffer(7)]], // [2, max_seq, 256]
    constant BatchArgs&  args       [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float vals[256];
    threadgroup float sg_sq[8];
    threadgroup float g_inv;

    const uint head_id = tgid.x;
    const uint b = tgid.y;
    if (b >= args.B) return;

    const bool is_q = (head_id < 16u);
    const uint h = is_q ? head_id : (head_id - 16u);
    const uint pos = args.start_pos + b;

    float v = is_q ? q_proj_out[(ulong)b * 8192 + h * 512 + tid] : k_proj_out[(ulong)b * 512 + h * 256 + tid];
    float s_sq = simd_sum(v * v);
    if (lane == 0) sg_sq[sg] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum((lane < 8) ? sg_sq[lane] : 0.0f);
        if (lane == 0) g_inv = rsqrt(tot / 256.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float nw = is_q ? float(q_norm_w[tid]) : float(k_norm_w[tid]);
    vals[tid] = v * g_inv * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = vals[tid];
    if (tid < 32u) {
        float ang = float(pos) * ROPE_INV_FREQ[tid];
        out_v = vals[tid] * cos(ang) - vals[tid + 32] * sin(ang);
    } else if (tid < 64u) {
        uint idx = tid - 32u;
        float ang = float(pos) * ROPE_INV_FREQ[idx];
        out_v = vals[tid] * cos(ang) + vals[idx] * sin(ang);
    }

    if (is_q) {
        q_rope[(ulong)b * 4096 + h * 256 + tid] = out_v;
    } else {
        const ulong coff = ((ulong)h * (ulong)args.max_seq + (ulong)pos) * 256 + (ulong)tid;
#if Q36_KV_Q4
        if (args.add_residual != 2u) {
            float vv = v_proj_out[(ulong)b * 512 + h * 256 + tid];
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
                const ulong boff = ((ulong)h * (ulong)args.max_seq + (ulong)pos) * 128ul + (ulong)(tid >> 1);
                ((device uchar*)k_cache)[boff] = uchar((k_q & 0xFu) | ((k_q_hi & 0xFu) << 4));
                ((device uchar*)v_cache)[boff] = uchar((v_q & 0xFu) | ((v_q_hi & 0xFu) << 4));
            }
            if (lane == 0u) {
                const ulong sc_base = 2ul * (ulong)args.max_seq * 128ul;
                const ulong soff = ((ulong)h * (ulong)args.max_seq + (ulong)pos) * 8ul + (ulong)sg;
                ((device half2*)((device uchar*)k_cache + sc_base))[soff] = half2(k_sc_h, k_mn_h);
                ((device half2*)((device uchar*)v_cache + sc_base))[soff] = half2(v_sc_h, v_mn_h);
            }
        } else {
            k_cache[coff] = half(out_v);
            v_cache[coff] = half(v_proj_out[(ulong)b * 512 + h * 256 + tid]);
        }
#elif Q36_KV_INT8
        if (args.add_residual != 2u) {
            float vv = v_proj_out[(ulong)b * 512 + h * 256 + tid];
            float k_am = simd_max(fabs(out_v));
            if (lane == 0) sg_sq[sg] = k_am;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float km = simd_max((lane < 8) ? sg_sq[lane] : 0.0f);
                if (lane == 0) g_inv = km;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float k_max = g_inv;
            float v_am = simd_max(fabs(vv));
            if (lane == 0) sg_sq[sg] = v_am;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float vm = simd_max((lane < 8) ? sg_sq[lane] : 0.0f);
                if (lane == 0) g_inv = vm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float v_max = g_inv;
            float k_inv = (k_max > 1e-12f) ? (127.0f / k_max) : 0.0f;
            float v_inv = (v_max > 1e-12f) ? (127.0f / v_max) : 0.0f;
            ((device char*)k_cache)[coff] = (char)rint(clamp(out_v * k_inv, -127.0f, 127.0f));
            ((device char*)v_cache)[coff] = (char)rint(clamp(vv * v_inv, -127.0f, 127.0f));
            if (tid == 0) {
                const ulong sc_base = 2ul * (ulong)args.max_seq * 256ul;
                const ulong soff = (ulong)h * (ulong)args.max_seq + (ulong)pos;
                ((device float*)((device uchar*)k_cache + sc_base))[soff] = k_max * (1.0f / 127.0f);
                ((device float*)((device uchar*)v_cache + sc_base))[soff] = v_max * (1.0f / 127.0f);
            }
        } else {
            k_cache[coff] = half(out_v);
            v_cache[coff] = half(v_proj_out[(ulong)b * 512 + h * 256 + tid]);
        }
#else
        k_cache[coff] = half(out_v);
        v_cache[coff] = half(v_proj_out[(ulong)b * 512 + h * 256 + tid]);
#endif
    }
}

// ============================================================================
// 6B. Batched Causal Full Attention GQA + Sigmoid Gate (unscaled float32 for MMA!)
//     Grid: (16, B, 1), TG: (256, 1, 1)
// ============================================================================
kernel void attn_gqa_prefill_batch(
    device const float* q_rope     [[buffer(0)]], // [B, 4096]
    device const float* q_proj_out [[buffer(1)]], // [B, 8192]
    device const half*  k_cache    [[buffer(2)]], // [2, max_seq, 256]
    device const half*  v_cache    [[buffer(3)]], // [2, max_seq, 256]
    device float*       attn_norm  [[buffer(4)]], // [B, 4096] unscaled!
    device float*       attn_gsum  [[buffer(5)]], // unused
    constant BatchArgs& args       [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    (void)attn_gsum;
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float sg_acc[8][256];

    const uint hq = tgid.x;
    const uint b  = tgid.y;
    if (b >= args.B) return;

    const uint hkv = hq >> 3;
    const float scale = 0.0625f;
    const uint seq_len = args.start_pos + b + 1u;

    device const float4* qp = (device const float4*)(q_rope + (ulong)b * 4096 + hq * 256 + lane * 8);
    const float4 q0 = qp[0], q1 = qp[1];

    float m_local = -INFINITY;
    float l_local = 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);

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
    for (uint t = sg; t < seq_len; t += 8u) {
        const ulong t_off = kv_head_base + (ulong)t * 256 + (ulong)(lane * 8);
#if Q36_KV_Q4
        const ulong voff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 32ul + (ulong)lane;
        const ulong soff = ((ulong)hkv * (ulong)args.max_seq + (ulong)t) * 8ul + (ulong)(lane >> 2);
        uchar4 kpk = ((device const uchar4*)k_cache)[voff];
        uchar4 vpk = ((device const uchar4*)v_cache)[voff];
        float4 k0, k1, v0, v1;
        q36p_kv_unpack_pair(kpk, k_scales[soff], k0, k1);
        q36p_kv_unpack_pair(vpk, v_scales[soff], v0, v1);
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

    if (lane == 0) { sg_m[sg] = m_local; sg_l[sg] = l_local; }
    ((threadgroup float4*)(&sg_acc[sg][lane * 8]))[0] = a0;
    ((threadgroup float4*)(&sg_acc[sg][lane * 8]))[1] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_global = -INFINITY;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) { if (sg_l[s] > 0.0f) m_global = max(m_global, sg_m[s]); }
    float l_global = 0.0f, val_sum = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {
        if (sg_l[s] > 0.0f) {
            float w = exp(sg_m[s] - m_global);
            l_global += sg_l[s] * w;
            val_sum += sg_acc[s][tid] * w;
        }
    }

    const float gate = q_proj_out[(ulong)b * 8192 + hq * 512 + 256 + tid];
    attn_norm[(ulong)b * 4096 + hq * 256 + tid] = (val_sum / l_global) * sigmoid_f(gate);
}

// ============================================================================
// 7A. Batched Q8 Router + Shared Expert Gate (Grid (65, B, 1) -> full parallelism!)
// ============================================================================
kernel void q8_router_batch(
    device const uchar*  router_p      [[buffer(0)]], // [257, 2176] packed Q8
    device const float*  x_norm        [[buffer(1)]], // [B, 2048]
    device const float*  x_gsum        [[buffer(2)]], // [B, 32]
    device float*        router_logits [[buffer(3)]], // [B, 256]
    device float*        shared_logit  [[buffer(4)]], // [B]
    constant BatchArgs&  args          [[buffer(5)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 4 + sg;
    const uint b   = tgid.y;
    if (row >= ROUTER_ROWS || b >= args.B) return;

    const uint g = lane;
    device const uchar* rp = router_p + (ulong)row * 2176u;
    const bfloat2 sb = ((device const bfloat2*)rp)[g];
    device const uchar4* wp = (device const uchar4*)(rp + 128u + g * 64u);

    device const float4* xp = (device const float4*)(x_norm + (ulong)b * 2048 + g * 64);
    float d = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 16u; ++j) d += dot(float4(wp[j]), xp[j]);
    float res = simd_sum(fma(float(sb.x), d, float(sb.y) * x_gsum[b * 32 + g]));
    if (lane == 0) {
        if (row == NUM_EXPERTS) shared_logit[b] = res;
        else                    router_logits[b * NUM_EXPERTS + row] = res;
    }
}

// ============================================================================
// 7B. Batched Exact Top-K Softmax Router: Grid (B, 1, 1), TG (256, 1, 1)
// ============================================================================
kernel void moe_route_top8_batch(
    device const float* router_logits [[buffer(0)]], // [B, NUM_EXPERTS]
    device const float* shared_logit  [[buffer(1)]], // [B]
    device uint*        top_ids       [[buffer(2)]], // [B, TOP_K]
    device float*       top_weights   [[buffer(3)]], // [B, NUM_SLOTS]
    constant BatchArgs& args          [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= args.B) return;

    if (sg == 0u) {
        float vals[EXP_REGS_PER_LANE];
        #pragma unroll
        for (uint r = 0u; r < EXP_REGS_PER_LANE; ++r) {
            vals[r] = router_logits[b * NUM_EXPERTS + r * 32u + lane];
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
                top_ids[b * TOP_K + k] = bi;
                top_weights[b * NUM_SLOTS + k] = bv;
            }
            if ((bi & 31u) == lane) {
                vals[bi >> 5] = -INFINITY;
            }
        }
        if (lane == 0u) {
            float m = top_weights[b * NUM_SLOTS];
            float wsum = 0.0f;
            for (uint k = 0u; k < TOP_K; ++k) {
                float e = exp(top_weights[b * NUM_SLOTS + k] - m);
                top_weights[b * NUM_SLOTS + k] = e;
                wsum += e;
            }
            float inv_w = 1.0f / wsum;
            for (uint k = 0u; k < TOP_K; ++k) top_weights[b * NUM_SLOTS + k] *= inv_w;
            top_weights[b * NUM_SLOTS + TOP_K] = sigmoid_f(shared_logit[b]);
        }
    }
    (void)tid;
}

// ============================================================================
// 7C. GPU Expert Bucketer: groups [B * TOP_K] routes by expert 0..NUM_EXPERTS-1
//     Grid: (1, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void moe_bucket_build(
    device const uint*  top_ids     [[buffer(0)]], // [B * TOP_K]
    device uint*        exp_counts  [[buffer(1)]], // [NUM_EXPERTS]
    device uint*        exp_offsets [[buffer(2)]], // [NUM_EXPERTS]
    device uint*        bucket_tok  [[buffer(3)]], // [B * TOP_K]
    device uint*        bucket_slot [[buffer(4)]], // [B * TOP_K]
    constant BatchArgs& args        [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[NUM_EXPERTS];
    threadgroup atomic_uint cursors[NUM_EXPERTS];

    for (uint e = tid; e < NUM_EXPERTS; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = args.B * TOP_K;
    for (uint i = tid; i < total; i += 256u) {
        uint e = top_ids[i];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0u;
        for (uint e = 0; e < NUM_EXPERTS; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            exp_counts[e] = c;
            exp_offsets[e] = acc;
            acc += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        uint e = top_ids[i];
        uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        bucket_tok[dst]  = i / TOP_K;
        bucket_slot[dst] = i % TOP_K;
    }
}

// ============================================================================
// 7D. Hardware-MMA Expert-Bucketed MoE Gate+Up+SwiGLU!
// ============================================================================
kernel void moe_gate_up_bucket_mma(
    device const uchar*  sw_gate_up_p [[buffer(0)]],
    device const uchar*  sh_gate_up_p [[buffer(1)]],
    device const float*  x_norm       [[buffer(2)]], // [B, 2048] unscaled!
    device const uint*   exp_counts   [[buffer(3)]], // [NUM_EXPERTS]
    device const uint*   exp_offsets  [[buffer(4)]], // [NUM_EXPERTS]
    device const uint*   bucket_tok   [[buffer(5)]], // [B * TOP_K]
    device const uint*   bucket_slot  [[buffer(6)]], // [B * TOP_K]
    device float*        inter        [[buffer(7)]], // [B, NUM_SLOTS, 512]
    constant BatchArgs&  args         [[buffer(8)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]]
) {
    const uint e = tgid.y;
    const bool is_shared = (e == NUM_EXPERTS);
    const uint count = is_shared ? args.B : exp_counts[e];
    const uint t0 = tgid.z * 32u;
    if (t0 >= count) return;

    threadgroup half  s_x[32 * 64];  // 4 KB
    threadgroup half  s_w[32 * 64];  // 4 KB (reused for gate then up!)
    threadgroup float s_out_g[4 * 64]; // 1 KB
    threadgroup float s_out_u[4 * 64]; // 1 KB
    threadgroup uint  s_tok[32];
    threadgroup uint  s_slot[32];

    const uint row_base = tgid.x * 32u;
    const uint off = is_shared ? 0u : exp_offsets[e];
    const uint r_loc = tid >> 2;
    const uint k_qtr = tid & 3u;
    const ulong erow = is_shared ? (ulong)(row_base + r_loc) : ((ulong)e * 512ul + (ulong)(row_base + r_loc));

#if USE_MOE_Q3
    device const uchar* pg = is_shared ? (sh_gate_up_p + erow * (64ul * Q36_NE_GB)) : (sw_gate_up_p + erow * 1792ul);
    device const uchar* pu = pg + (is_shared ? (32ul * Q36_NE_GB) : 896ul);
#else
    device const uchar* pg = is_shared ? (sh_gate_up_p + erow * (64ul * Q36_NE_GB)) : (sw_gate_up_p + erow * (64ul * Q36_EXP_GB));
    device const uchar* pu = pg + (is_shared ? (32ul * Q36_NE_GB) : (32ul * Q36_EXP_GB));
#endif

    const uint m_off = sg * 8u;
    const uint lane = tid & 31u;

    {
        const uint tile_n = min(32u, count - t0);
        if (tid < tile_n) {
            s_tok[tid]  = is_shared ? (t0 + tid) : bucket_tok[off + t0 + tid];
            s_slot[tid] = is_shared ? TOP_K      : bucket_slot[off + t0 + tid];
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

        for (uint g = 0; g < 32u; ++g) {
            threadgroup half4* xd = (threadgroup half4*)(s_x + r_loc * 64 + k_qtr * 16);
            if (t_valid) {
                device const float4* xs = (device const float4*)(x_norm + (ulong)my_tok * 2048 + g * 64 + k_qtr * 16);
                xd[0] = half4(xs[0]); xd[1] = half4(xs[1]); xd[2] = half4(xs[2]); xd[3] = half4(xs[3]);
            } else {
                xd[0] = half4(0); xd[1] = half4(0); xd[2] = half4(0); xd[3] = half4(0);
            }

            threadgroup half* wd = s_w + r_loc * 64 + k_qtr * 16;
            {
                const bfloat2 sb = ((device const bfloat2*)pg)[g];
                const float sc = float(sb.x), bi = float(sb.y);
                if (is_shared) {
#if Q36_NE_BITS == 8u
                    device const uchar* qp = pg + 128u + g * 64u + k_qtr * 16u;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) wd[i] = half(fma(float(qp[i]), sc, bi));
#else
                    const uint2 w2 = *(device const uint2*)(pg + 128u + g * 32u + k_qtr * 8u);
                    unpack_q4_u32_to_half(w2.x, sc, bi, wd);
                    unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8);
#endif
                } else {
#if USE_MOE_Q3
                    const uint lo = *(device const uint*)(pg + 128u + g * 16u + k_qtr * 4u);
                    const uint hi = (uint)(*(device const ushort*)(pg + 640u + g * 8u + k_qtr * 2u));
                    unpack_q3_16_to_half(lo, hi, sc, bi, wd);
#elif Q36_EXP_BITS == 8u
                    device const uchar* qp = pg + 128u + g * 64u + k_qtr * 16u;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) wd[i] = half(fma(float(qp[i]), sc, bi));
#else
                    const uint2 w2 = *(device const uint2*)(pg + 128u + g * 32u + k_qtr * 8u);
                    unpack_q4_u32_to_half(w2.x, sc, bi, wd);
                    unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8);
#endif
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw;
                simdgroup_load(mw, s_w + m_off * 64 + kk, 64);
                simdgroup_half8x8 mx0, mx1, mx2, mx3;
                simdgroup_load(mx0, s_x +  0 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + 24 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g0, mw, mx0, g0);
                simdgroup_multiply_accumulate(g1, mw, mx1, g1);
                simdgroup_multiply_accumulate(g2, mw, mx2, g2);
                simdgroup_multiply_accumulate(g3, mw, mx3, g3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const bfloat2 sb = ((device const bfloat2*)pu)[g];
                const float sc = float(sb.x), bi = float(sb.y);
                if (is_shared) {
#if Q36_NE_BITS == 8u
                    device const uchar* qp = pu + 128u + g * 64u + k_qtr * 16u;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) wd[i] = half(fma(float(qp[i]), sc, bi));
#else
                    const uint2 w2 = *(device const uint2*)(pu + 128u + g * 32u + k_qtr * 8u);
                    unpack_q4_u32_to_half(w2.x, sc, bi, wd);
                    unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8);
#endif
                } else {
#if USE_MOE_Q3
                    const uint lo = *(device const uint*)(pu + 128u + g * 16u + k_qtr * 4u);
                    const uint hi = (uint)(*(device const ushort*)(pu + 640u + g * 8u + k_qtr * 2u));
                    unpack_q3_16_to_half(lo, hi, sc, bi, wd);
#elif Q36_EXP_BITS == 8u
                    device const uchar* qp = pu + 128u + g * 64u + k_qtr * 16u;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) wd[i] = half(fma(float(qp[i]), sc, bi));
#else
                    const uint2 w2 = *(device const uint2*)(pu + 128u + g * 32u + k_qtr * 8u);
                    unpack_q4_u32_to_half(w2.x, sc, bi, wd);
                    unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8);
#endif
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw;
                simdgroup_load(mw, s_w + m_off * 64 + kk, 64);
                simdgroup_half8x8 mx0, mx1, mx2, mx3;
                simdgroup_load(mx0, s_x +  0 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + 24 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(u0, mw, mx0, u0);
                simdgroup_multiply_accumulate(u1, mw, mx1, u1);
                simdgroup_multiply_accumulate(u2, mw, mx2, u2);
                simdgroup_multiply_accumulate(u3, mw, mx3, u3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // SwiGLU and store to inter[b, k_slot, row]
        threadgroup float* sog = s_out_g + sg * 64;
        threadgroup float* sou = s_out_u + sg * 64;
        for (uint c = 0; c < 4u; ++c) {
            if (c == 0u)      { simdgroup_store(g0, sog, 8); simdgroup_store(u0, sou, 8); }
            else if (c == 1u) { simdgroup_store(g1, sog, 8); simdgroup_store(u1, sou, 8); }
            else if (c == 2u) { simdgroup_store(g2, sog, 8); simdgroup_store(u2, sou, 8); }
            else              { simdgroup_store(g3, sog, 8); simdgroup_store(u3, sou, 8); }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint n_off = c * 8u;
            #pragma unroll
            for (uint p = 0; p < 2u; ++p) {
                const uint idx = lane + p * 32u;
                const uint i = idx >> 3;
                const uint j = idx & 7u;
                const uint loc_n = n_off + j;
                if (loc_n < tile_n) {
                    const uint b = s_tok[loc_n];
                    const uint ks = s_slot[loc_n];
                    inter[((ulong)b * NUM_SLOTS + ks) * 512 + row_base + m_off + i] = silu_f(sog[idx]) * sou[idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 7E. Hardware-MMA Expert-Bucketed MoE Down Projection (K = 512 -> 8 groups!)
//     Grid: (2048 / 32 = 64, 257, 1), TG: (128, 1, 1)
// ============================================================================
kernel void moe_down_bucket_mma(
    device const uchar*  sw_down_p   [[buffer(0)]],
    device const uchar*  sh_down_p   [[buffer(1)]],
    device const float*  inter       [[buffer(2)]], // [B, 9, 512]
    device const uint*   exp_counts  [[buffer(3)]], // [256]
    device const uint*   exp_offsets [[buffer(4)]], // [256]
    device const uint*   bucket_tok  [[buffer(5)]], // [B * 8]
    device const uint*   bucket_slot [[buffer(6)]], // [B * 8]
    device float*        down_tmp    [[buffer(7)]], // [B, 9, 2048]
    constant BatchArgs&  args        [[buffer(8)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    const uint e = tgid.y;
    const bool is_shared = (e == NUM_EXPERTS);
    const uint count = is_shared ? args.B : exp_counts[e];
    const uint t0 = tgid.z * 32u;
    if (t0 >= count) return;

    threadgroup half  s_x[32 * 64]; // 4 KB
    threadgroup half  s_w[32 * 64]; // 4 KB
    threadgroup float s_out[4 * 64]; // 1 KB
    threadgroup uint  s_tok[32];
    threadgroup uint  s_slot[32];

    const uint row_base = tgid.x * 32u;
    const uint off = is_shared ? 0u : exp_offsets[e];
    const uint r_loc = tid >> 2;
    const uint k_qtr = tid & 3u;
    const ulong erow = is_shared ? (ulong)(row_base + r_loc) : ((ulong)e * 2048ul + (ulong)(row_base + r_loc));

#if USE_MOE_Q3
    device const uchar* dp = is_shared ? (sh_down_p + erow * (8ul * Q36_NE_GB)) : (sw_down_p + erow * 224ul);
#else
    device const uchar* dp = is_shared ? (sh_down_p + erow * (8ul * Q36_NE_GB)) : (sw_down_p + erow * (8ul * Q36_EXP_GB));
#endif

    const uint m_off = sg * 8u;
    const uint lane = tid & 31u;

    {
        const uint tile_n = min(32u, count - t0);
        if (tid < tile_n) {
            s_tok[tid]  = is_shared ? (t0 + tid) : bucket_tok[off + t0 + tid];
            s_slot[tid] = is_shared ? TOP_K      : bucket_slot[off + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const bool t_valid = (r_loc < tile_n);
        const ulong my_inter_base = t_valid ? (((ulong)s_tok[r_loc] * NUM_SLOTS + s_slot[r_loc]) * 512) : 0ul;

        for (uint g = 0; g < 8u; ++g) {
            threadgroup half* wd = s_w + r_loc * 64 + k_qtr * 16;
            const bfloat2 sb = ((device const bfloat2*)dp)[g];
            const float sc = float(sb.x), bi = float(sb.y);
            if (is_shared) {
#if Q36_NE_BITS == 8u
                device const uchar* qp = dp + 32u + g * 64u + k_qtr * 16u;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) wd[i] = half(fma(float(qp[i]), sc, bi));
#else
                const uint2 w2 = *(device const uint2*)(dp + 32u + g * 32u + k_qtr * 8u);
                unpack_q4_u32_to_half(w2.x, sc, bi, wd);
                unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8);
#endif
            } else {
#if USE_MOE_Q3
                const uint lo = *(device const uint*)(dp + 32u + g * 16u + k_qtr * 4u);
                const uint hi = (uint)(*(device const ushort*)(dp + 160u + g * 8u + k_qtr * 2u));
                unpack_q3_16_to_half(lo, hi, sc, bi, wd);
#elif Q36_EXP_BITS == 8u
                device const uchar* qp = dp + 32u + g * 64u + k_qtr * 16u;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) wd[i] = half(fma(float(qp[i]), sc, bi));
#else
                const uint2 w2 = *(device const uint2*)(dp + 32u + g * 32u + k_qtr * 8u);
                unpack_q4_u32_to_half(w2.x, sc, bi, wd);
                unpack_q4_u32_to_half(w2.y, sc, bi, wd + 8);
#endif
            }

            threadgroup half4* xd = (threadgroup half4*)(s_x + r_loc * 64 + k_qtr * 16);
            if (t_valid) {
                device const float4* xs = (device const float4*)(inter + my_inter_base + g * 64 + k_qtr * 16);
                xd[0] = half4(xs[0]); xd[1] = half4(xs[1]); xd[2] = half4(xs[2]); xd[3] = half4(xs[3]);
            } else {
                xd[0] = half4(0); xd[1] = half4(0); xd[2] = half4(0); xd[3] = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw;
                simdgroup_load(mw, s_w + m_off * 64 + kk, 64);
                simdgroup_half8x8 mx0, mx1, mx2, mx3;
                simdgroup_load(mx0, s_x +  0 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + 24 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* so = s_out + sg * 64;
        for (uint c = 0; c < 4u; ++c) {
            if (c == 0u)      simdgroup_store(acc0, so, 8);
            else if (c == 1u) simdgroup_store(acc1, so, 8);
            else if (c == 2u) simdgroup_store(acc2, so, 8);
            else              simdgroup_store(acc3, so, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint n_off = c * 8u;
            #pragma unroll
            for (uint p = 0; p < 2u; ++p) {
                const uint idx = lane + p * 32u;
                const uint i = idx >> 3;
                const uint j = idx & 7u;
                const uint loc_n = n_off + j;
                if (loc_n < tile_n) {
                    const uint b = s_tok[loc_n];
                    const uint ks = s_slot[loc_n];
                    down_tmp[((ulong)b * NUM_SLOTS + ks) * 2048 + row_base + m_off + i] = so[idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 7F. Deterministic Weighted MoE Reduction + Residual Add
//     Grid: (2048 / 256 = 8, B, 1), TG: (256, 1, 1)
// ============================================================================
kernel void moe_reduce_add_batch(
    device const float* down_tmp    [[buffer(0)]], // [B, NUM_SLOTS, 2048]
    device const float* top_weights [[buffer(1)]], // [B, NUM_SLOTS]
    device float*       hidden      [[buffer(2)]], // [B, 2048]
    constant BatchArgs& args        [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint row = tgid.x * 256 + tid;
    const uint b = tgid.y;
    if (row >= 2048u || b >= args.B) return;

    float acc = 0.0f;
    const ulong base = (ulong)b * NUM_SLOTS * 2048 + row;
    #pragma unroll
    for (uint k = 0; k < NUM_SLOTS; ++k) {
        acc += top_weights[b * NUM_SLOTS + k] * down_tmp[base + (ulong)k * 2048];
    }
    hidden[(ulong)b * 2048 + row] += acc;
}
