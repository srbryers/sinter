#include <metal_stdlib>
using namespace metal;

// ============================================================================
// sinter Native Metal 4 DFlash2 Block-Diffusion Speculative Drafter
//   Target-compatible with RadixArk/Qwen4-35B-A3B-Dflash2:
//   - 5-layer causal sliding-window GQA (W=2048, HQ=16, HKV=2, HD=128)
//   - 2-tap grouped dynamic convolutions (attention_conv + mlp_conv, G=16)
//   - Q8 packed linear projections (68 B / 64 weights, ~284 MB total)
//   - Zero-copy reuse of target Qwen4 embed_tokens & lm_head (4b or 8b)
//   - Fused GPU Top-16 LM head + Rank-256 Bilinear Candidate Selector
// ============================================================================

#ifndef Q4_NE_BITS
#define Q4_NE_BITS 4u
#endif

#ifndef DF_SB2_TYPE
#define DF_SB2_TYPE bfloat2
#endif

#ifndef DF_HAS_EMBED_NORM
#define DF_HAS_EMBED_NORM 0u
#endif

#ifndef DF_EMBED_NORM_EPS
#define DF_EMBED_NORM_EPS 1e-5f
#endif

#define DF_NE_GB ((Q4_NE_BITS == 8u) ? 68ul : 36ul)
#define DF_NE_WS ((Q4_NE_BITS == 8u) ? 64u  : 32u)

#define DF_Q8_GB 68ul
#define DF_Q8_WS 64u
#define DF_Q4_GB 36ul
#define DF_Q4_WS 32u

inline float df_silu(float x) { return x / (1.0f + exp(-x)); }

inline void df_unpack_q4_word_h4(uint w, thread half4& qa, thread half4& qb) {
    qa = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu));
    uint hi = w >> 16;
    qb = half4(half(hi & 0xFu), half((hi >> 4) & 0xFu), half((hi >> 8) & 0xFu), half((hi >> 12) & 0xFu));
}

// ============================================================================
// 1. Gather block embeddings from target embed_tokens (B <= 16, arbitrary H % 64 == 0)
// ============================================================================
struct DfEmbedArgs {
    uint tokens[16];
    uint B;
    uint hidden_size;
};

// Grid: (B, 1, 1), TG: (256, 1, 1)
kernel void df2_embed_gather(
    device const uchar*    embed_p [[buffer(0)]],
    device float*          out_x   [[buffer(1)]], // [B, H]
    constant DfEmbedArgs&  args    [[buffer(2)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    if (tgid >= args.B) return;
    const uint b = tgid;
    const uint H = args.hidden_size;
    const uint n_groups = H >> 6;
    const ulong tok = (ulong)args.tokens[b];
    const ulong row_bytes = (ulong)n_groups * DF_NE_GB;
    const ulong sb_bytes = (ulong)n_groups * 4ul;
    device const uchar* ep = embed_p + tok * row_bytes;
    const ulong obase = (ulong)b * (ulong)H;
    const uint n_words = H >> 3;

    float sq = 0.0f;
    for (uint wi = tid; wi < n_words; wi += 256u) {
        const uint g = wi >> 3;
        const DF_SB2_TYPE sb = ((device const DF_SB2_TYPE*)ep)[g];
        const float sv = float(sb.x), bv = float(sb.y);
        const uint col = wi * 8u;
#if Q4_NE_BITS == 8u
        device const uchar* qptr = ep + sb_bytes + col;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float v = fma(float(qptr[i]), sv, bv);
            out_x[obase + col + i] = v;
            sq = fma(v, v, sq);
        }
#else
        const uint word = ((device const uint*)(ep + sb_bytes))[wi];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float v = fma(float((word >> (i * 4u)) & 0xFu), sv, bv);
            out_x[obase + col + i] = v;
            sq = fma(v, v, sq);
        }
#endif
    }
#if DF_HAS_EMBED_NORM
    float s32 = simd_sum(sq);
    if (lane == 0u) s_red[sg] = s32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(H) + DF_EMBED_NORM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_red[0];
    for (uint i = tid; i < H; i += 256u) {
        out_x[obase + i] *= inv_rms;
    }
#else
    (void)s_red; (void)sg; (void)lane; (void)sq;
#endif
}

// ============================================================================
// 2. RMSNorm (standard w, NO +1!) -> writes f32 y + half y_half + f32 y_gsum
//    Supports arbitrary hidden_size % 64 == 0 (e.g. 2048, 6656)
// ============================================================================
struct DfNormArgs {
    uint  B;
    uint  hidden_size; // e.g. 2048 or 6656
    uint  src_row_off; // 0 normally, 1 for draft rows 1..B
    float eps;
};

// Grid: (B, 1, 1), TG: (256, 1, 1)
kernel void df2_rmsnorm_batch(
    device const float*   x       [[buffer(0)]],
    device const float*   w       [[buffer(1)]],
    device float*         y_f32   [[buffer(2)]],
    device half*          y_half  [[buffer(3)]],
    device float*         y_gsum  [[buffer(4)]],
    constant DfNormArgs&  args    [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    if (tgid >= args.B) return;
    const uint b = tgid;
    const uint H = args.hidden_size;
    const uint n_groups = H >> 6;
    const ulong xrow = (ulong)(b + args.src_row_off) * (ulong)H;
    const ulong yrow = (ulong)b * (ulong)H;

    float sq = 0.0f;
    for (uint off = tid * 8u; off < H; off += 2048u) {
        device const float4* xp = (device const float4*)(x + xrow + off);
        float4 v0 = xp[0], v1 = xp[1];
        sq += dot(v0, v0) + dot(v1, v1);
    }
    float s32 = simd_sum(sq);
    if (lane == 0u) s_red[sg] = s32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(H) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_red[0];

    const uint sub = tid & 7u;
    for (uint g_base = 0u; g_base < n_groups; g_base += 32u) {
        const uint g = g_base + (tid >> 3);
        float gp = 0.0f;
        if (g < n_groups) {
            const uint off = g * 64u + sub * 8u;
            device const float4* xp = (device const float4*)(x + xrow + off);
            device const float4* wp = (device const float4*)(w + off);
            float4 n0 = xp[0] * inv_rms * wp[0];
            float4 n1 = xp[1] * inv_rms * wp[1];
            ((device float4*)(y_f32 + yrow + off))[0] = n0;
            ((device float4*)(y_f32 + yrow + off))[1] = n1;
            half4 h0 = half4(n0), h1 = half4(n1);
            ((device half4*)(y_half + yrow + off))[0] = h0;
            ((device half4*)(y_half + yrow + off))[1] = h1;
            float4 s4 = float4(h0) + float4(h1);
            gp = (s4.x + s4.y) + (s4.z + s4.w);
        }
        gp += simd_shuffle_xor(gp, 1);
        gp += simd_shuffle_xor(gp, 2);
        gp += simd_shuffle_xor(gp, 4);
        if (sub == 0u && g < n_groups) y_gsum[(ulong)b * (ulong)n_groups + g] = gp;
    }
}

// ============================================================================
// 3. Convert f32 [B, K] -> half [B, K] + gsum [B, K/64] (for arbitrary K%64==0)
// ============================================================================
struct DfQuantInArgs {
    uint B;
    uint K;
};

// Grid: (K/64, B, 1), TG: (32, 1, 1) — wait: 1 TG per (group, b) or 1 TG per (b, chunk)
// Simpler & faster: Grid: (K/256, B, 1) -> 1 TG of 256 threads handles 4 groups of 64!
// Even better: Grid: ((K/64 + 31)/32, B, 1), TG: (256, 1, 1) -> each TG handles up to 32 groups (2048 elems)!
kernel void df2_f32_to_half_gsum(
    device const float*     x      [[buffer(0)]],
    device half*            x_half [[buffer(1)]],
    device float*           x_gsum [[buffer(2)]],
    constant DfQuantInArgs& args   [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint b = tgid.y;
    if (b >= args.B) return;
    const uint n_groups = args.K >> 6;
    const uint g = tgid.x * 32u + (tid >> 3);
    if (g >= n_groups) return;
    const uint sub = tid & 7u;
    const uint off = g * 64u + sub * 8u;
    const ulong base = (ulong)b * (ulong)args.K + (ulong)off;
    device const float4* xp = (device const float4*)(x + base);
    half4 h0 = half4(xp[0]), h1 = half4(xp[1]);
    ((device half4*)(x_half + base))[0] = h0;
    ((device half4*)(x_half + base))[1] = h1;
    float4 s4 = float4(h0) + float4(h1);
    float gp = (s4.x + s4.y) + (s4.z + s4.w);
    gp += simd_shuffle_xor(gp, 1);
    gp += simd_shuffle_xor(gp, 2);
    gp += simd_shuffle_xor(gp, 4);
    if (sub == 0u) x_gsum[(ulong)b * (ulong)n_groups + g] = gp;
}

// Compute gsum from existing half [B, K] (after fused SwiGLU or GQA!)
kernel void df2_half_gsum(
    device const half*      x_half [[buffer(0)]],
    device float*           x_gsum [[buffer(1)]],
    constant DfQuantInArgs& args   [[buffer(2)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint b = tgid.y;
    if (b >= args.B) return;
    const uint n_groups = args.K >> 6;
    const uint g = tgid.x * 32u + (tid >> 3);
    if (g >= n_groups) return;
    const uint sub = tid & 7u;
    const uint off = g * 64u + sub * 8u;
    const ulong base = (ulong)b * (ulong)args.K + (ulong)off;
    device const half4* hp = (device const half4*)(x_half + base);
    float4 s4 = float4(hp[0]) + float4(hp[1]);
    float gp = (s4.x + s4.y) + (s4.z + s4.w);
    gp += simd_shuffle_xor(gp, 1);
    gp += simd_shuffle_xor(gp, 2);
    gp += simd_shuffle_xor(gp, 4);
    if (sub == 0u) x_gsum[(ulong)b * (ulong)n_groups + g] = gp;
}

// ============================================================================
// 4. Cache-Line-Coalesced Hardware MMA Q8 GEMM (8 rows/TG, K-step=256 = 256B/row!)
//    Grid: ((M + 7) / 8, (B + 7) / 8, 1), TG: (256, 1, 1)
//    1 SG per row -> 32 lanes read 256 contiguous Q8 bytes (2 full cache lines!)
// ============================================================================
struct DfGemmArgs {
    uint M;
    uint K;
    uint B;
    uint out_is_half; // 0 = f32 out, 1 = half out
};

kernel void df2_q8_gemm(
    device const uchar*  w_packed [[buffer(0)]],
    device const half*   x_half   [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]], // unused by MMA, kept for ABI
    device void*         out_buf  [[buffer(3)]],
    constant DfGemmArgs& args     [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    (void)x_gsum;
    const uint n_base = tgid.x * 8u;
    const uint b0 = tgid.y * 8u;
    if (n_base >= args.M || b0 >= args.B) return;
    const uint nb = min(8u, args.B - b0);
    const uint K = args.K;
    const uint n_groups = K >> 6;
    const ulong sb_bytes = (ulong)n_groups * 4ul;
    const ulong row_bytes = (ulong)n_groups * DF_Q8_GB;

    threadgroup half As[8 * 264];
    threadgroup half Bs[8 * 264];

    const uint gl = lane >> 3;
    const uint ks = sg * 32u;
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 256u) {
        {
            threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
            if (sg < nb) {
                device const half4* src4 = (device const half4*)(x_half + (ulong)(b0 + sg) * (ulong)K + (ulong)(k0 + lane * 8u));
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                dst4[0] = half4(0.0h);
                dst4[1] = half4(0.0h);
            }
        }
        {
            const uint gn = n_base + sg;
            threadgroup half4* dst4 = (threadgroup half4*)(Bs + sg * 264u + lane * 8u);
            if (gn < args.M) {
                device const uchar* p = w_packed + (ulong)gn * row_bytes;
                float sc = 0.0f, bi = 0.0f;
                if (lane < 4u) {
                    bfloat2 sb = ((device const bfloat2*)p)[(k0 >> 6) + lane];
                    sc = float(sb.x);
                    bi = float(sb.y);
                }
                sc = simd_shuffle(sc, gl);
                bi = simd_shuffle(bi, gl);
                device const uchar4* qp = (device const uchar4*)(p + sb_bytes + (ulong)k0 + (ulong)lane * 8ul);
                dst4[0] = half4(fma(float4(qp[0]), sc, bi));
                dst4[1] = half4(fma(float4(qp[1]), sc, bi));
            } else {
                dst4[0] = half4(0.0h);
                dst4[1] = half4(0.0h);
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
        if (r < nb && gn < args.M) {
            threadgroup const float* bp = (threadgroup const float*)Bs + tid;
            float val = (bp[0] + bp[64]) + (bp[128] + bp[192])
                      + (bp[256] + bp[320]) + (bp[384] + bp[448]);
            const ulong ob = (ulong)(b0 + r) * (ulong)args.M + gn;
            if (args.out_is_half != 0u) ((device half*)out_buf)[ob] = half(val);
            else                        ((device float*)out_buf)[ob] = val;
        }
    }
}

// ============================================================================
// 5. Cache-Line-Coalesced Hardware MMA Fused Gate + Up + SwiGLU (8 rows/TG, K=256!)
//    Grid: ((I + 7) / 8, (B + 7) / 8, 1), TG: (256, 1, 1)
// ============================================================================
kernel void df2_q8_swiglu(
    device const uchar*  gate_p    [[buffer(0)]],
    device const uchar*  up_p      [[buffer(1)]],
    device const half*   x_half    [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]], // unused by MMA
    device half*         inter_h   [[buffer(4)]], // [B, M]
    constant DfGemmArgs& args      [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    (void)x_gsum;
    const uint n_base = tgid.x * 8u;
    const uint b0 = tgid.y * 8u;
    if (n_base >= args.M || b0 >= args.B) return;
    const uint nb = min(8u, args.B - b0);
    const uint K = args.K;
    const uint n_groups = K >> 6;
    const ulong sb_bytes = (ulong)n_groups * 4ul;
    const ulong row_bytes = (ulong)n_groups * DF_Q8_GB;

    threadgroup half As[8 * 264];
    threadgroup half Bg[8 * 264];
    threadgroup half Bu[8 * 264];

    const uint gl = lane >> 3;
    const uint ks = sg * 32u;
    simdgroup_matrix<float, 8, 8> acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 256u) {
        {
            threadgroup half4* dst4 = (threadgroup half4*)(As + sg * 264u + lane * 8u);
            if (sg < nb) {
                device const half4* src4 = (device const half4*)(x_half + (ulong)(b0 + sg) * (ulong)K + (ulong)(k0 + lane * 8u));
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                dst4[0] = half4(0.0h);
                dst4[1] = half4(0.0h);
            }
        }
        {
            const uint gn = n_base + sg;
            threadgroup half4* dg4 = (threadgroup half4*)(Bg + sg * 264u + lane * 8u);
            threadgroup half4* du4 = (threadgroup half4*)(Bu + sg * 264u + lane * 8u);
            if (gn < args.M) {
                device const uchar* pg = gate_p + (ulong)gn * row_bytes;
                device const uchar* pu = up_p   + (ulong)gn * row_bytes;
                float gsc = 0.0f, gbi = 0.0f, usc = 0.0f, ubi = 0.0f;
                if (lane < 4u) {
                    bfloat2 gsb = ((device const bfloat2*)pg)[(k0 >> 6) + lane];
                    bfloat2 usb = ((device const bfloat2*)pu)[(k0 >> 6) + lane];
                    gsc = float(gsb.x); gbi = float(gsb.y);
                    usc = float(usb.x); ubi = float(usb.y);
                }
                gsc = simd_shuffle(gsc, gl); gbi = simd_shuffle(gbi, gl);
                usc = simd_shuffle(usc, gl); ubi = simd_shuffle(ubi, gl);
                device const uchar4* qg = (device const uchar4*)(pg + sb_bytes + (ulong)k0 + (ulong)lane * 8ul);
                device const uchar4* qu = (device const uchar4*)(pu + sb_bytes + (ulong)k0 + (ulong)lane * 8ul);
                dg4[0] = half4(fma(float4(qg[0]), gsc, gbi));
                dg4[1] = half4(fma(float4(qg[1]), gsc, gbi));
                du4[0] = half4(fma(float4(qu[0]), usc, ubi));
                du4[1] = half4(fma(float4(qu[1]), usc, ubi));
            } else {
                dg4[0] = half4(0.0h); dg4[1] = half4(0.0h);
                du4[0] = half4(0.0h); du4[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma, mg, mu;
            simdgroup_load(ma, As + ks + kk, 264u);
            simdgroup_load(mg, Bg + ks + kk, 264u, 0, true);
            simdgroup_load(mu, Bu + ks + kk, 264u, 0, true);
            simdgroup_multiply_accumulate(acc_g, ma, mg, acc_g);
            simdgroup_multiply_accumulate(acc_u, ma, mu, acc_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_g = ((threadgroup float*)Bg) + sg * 64u;
    threadgroup float* sg_u = ((threadgroup float*)Bu) + sg * 64u;
    simdgroup_store(acc_g, sg_g, 8u);
    simdgroup_store(acc_u, sg_u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint lc = tid & 7u;
        const uint gn = n_base + lc;
        if (r < nb && gn < args.M) {
            threadgroup const float* bg = (threadgroup const float*)Bg + tid;
            threadgroup const float* bu = (threadgroup const float*)Bu + tid;
            float gv = (bg[0] + bg[64]) + (bg[128] + bg[192]) + (bg[256] + bg[320]) + (bg[384] + bg[448]);
            float uv = (bu[0] + bu[64]) + (bu[128] + bu[192]) + (bu[256] + bu[320]) + (bu[384] + bu[448]);
            inter_h[(ulong)(b0 + r) * (ulong)args.M + gn] = half(df_silu(gv) * uv);
        }
    }
}

// ============================================================================
// 5b. High-Occupancy BM=16 x BN=16 x BK=128 Coalesced Q4 MMA GEMM & SwiGLU
//     - TG SRAM: 8.7 KB (GEMM -> 3 TGs/core!) / 13.0 KB (SwiGLU -> 2 TGs/core!)
//     - Only 2 / 4 MMA accumulators -> ZERO register spills!
//     Grid: ((M + 15) / 16, (B + 15) / 16, 1), TG: (256, 1, 1)
// ============================================================================
inline void df2_dequant_q4_k128_halfsg(
    device const uchar* p,
    ulong sb_bytes,
    uint k0,
    uint K,
    uint sub_lane,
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
    const bfloat2 sb = ((device const bfloat2*)p)[g];
    const half hsc = half(sb.x);
    const half hbi = half(sb.y);
    const uint word = ((device const uint*)(p + sb_bytes))[(k0 >> 3) + sub_lane];
    dst4[0] = fma(half4(ushort4(word & 0xFu, (word >> 4) & 0xFu, (word >> 8) & 0xFu, (word >> 12) & 0xFu)), hsc, hbi);
    const uint wh = word >> 16;
    dst4[1] = fma(half4(ushort4(wh & 0xFu, (wh >> 4) & 0xFu, (wh >> 8) & 0xFu, (wh >> 12) & 0xFu)), hsc, hbi);
}

kernel void df2_q4_gemm(
    device const uchar*  w_packed [[buffer(0)]],
    device const half*   x_half   [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device void*         out_buf  [[buffer(3)]],
    constant DfGemmArgs& args     [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    (void)x_gsum;
    (void)lane;
    const uint n_base = tgid.x * 16u;
    const uint b0 = tgid.y * 16u;
    if (n_base >= args.M || b0 >= args.B) return;
    const uint nb = min(16u, args.B - b0);
    const bool has_t1 = (nb > 8u);
    const uint K = args.K;
    const uint n_groups = K >> 6;
    const ulong sb_bytes = (ulong)n_groups * 4ul;
    const ulong row_bytes = (ulong)n_groups * DF_Q4_GB;

    constexpr uint ST = 136u;
    threadgroup half As[16 * ST];
    threadgroup half Bs[16 * ST];

    const uint half_row = tid >> 4;
    const uint sub_lane = tid & 15u;
    const uint gr = n_base + half_row;
    const bool r_valid = (gr < args.M);
    const bool t_valid = (half_row < nb);
    device const uchar* r_ptr = r_valid ? (w_packed + (ulong)gr * row_bytes) : w_packed;

    const uint sg_m = sg >> 2;
    const uint sg_k = sg & 3u;
    const uint m_off = sg_m * 8u;
    const uint k_off = sg_k * 32u;

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 128u) {
        const uint elem = k0 + sub_lane * 8u;
        const bool k_ok = (elem < K);
        threadgroup half4* xd = (threadgroup half4*)(As + half_row * ST + sub_lane * 8u);
        if (t_valid && k_ok) {
            device const half4* xp = (device const half4*)(x_half + (ulong)(b0 + half_row) * (ulong)K + (ulong)elem);
            xd[0] = xp[0]; xd[1] = xp[1];
        } else {
            xd[0] = half4(0.0h); xd[1] = half4(0.0h);
        }
        if (r_valid) {
            df2_dequant_q4_k128_halfsg(r_ptr, sb_bytes, k0, K, sub_lane, Bs + half_row * ST);
        } else {
            threadgroup half4* wd = (threadgroup half4*)(Bs + half_row * ST + sub_lane * 8u);
            wd[0] = half4(0.0h); wd[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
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

    threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
    simdgroup_store(acc0, sg_out, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const uint mh = tid >> 6;
        const uint idx = tid & 63u;
        const uint r = idx >> 3;
        const uint lc = idx & 7u;
        const uint rr = n_base + mh * 8u + lc;
        if (r < nb && rr < args.M) {
            threadgroup const float* bp = (threadgroup const float*)Bs + mh * 256u + idx;
            float val = (bp[0] + bp[64]) + (bp[128] + bp[192]);
            const ulong ob = (ulong)(b0 + r) * (ulong)args.M + rr;
            if (args.out_is_half != 0u) ((device half*)out_buf)[ob] = half(val); else ((device float*)out_buf)[ob] = val;
        }
    }
    if (has_t1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc1, sg_out, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            const uint mh = tid >> 6;
            const uint idx = tid & 63u;
            const uint r = 8u + (idx >> 3);
            const uint lc = idx & 7u;
            const uint rr = n_base + mh * 8u + lc;
            if (r < nb && rr < args.M) {
                threadgroup const float* bp = (threadgroup const float*)Bs + mh * 256u + idx;
                float val = (bp[0] + bp[64]) + (bp[128] + bp[192]);
                const ulong ob = (ulong)(b0 + r) * (ulong)args.M + rr;
                if (args.out_is_half != 0u) ((device half*)out_buf)[ob] = half(val); else ((device float*)out_buf)[ob] = val;
            }
        }
    }
}

kernel void df2_q4_swiglu(
    device const uchar*  gate_p    [[buffer(0)]],
    device const uchar*  up_p      [[buffer(1)]],
    device const half*   x_half    [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device half*         inter_h   [[buffer(4)]],
    constant DfGemmArgs& args      [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    (void)x_gsum;
    (void)lane;
    const uint n_base = tgid.x * 16u;
    const uint b0 = tgid.y * 16u;
    if (n_base >= args.M || b0 >= args.B) return;
    const uint nb = min(16u, args.B - b0);
    const bool has_t1 = (nb > 8u);
    const uint K = args.K;
    const uint n_groups = K >> 6;
    const ulong sb_bytes = (ulong)n_groups * 4ul;
    const ulong row_bytes = (ulong)n_groups * DF_Q4_GB;

    constexpr uint ST = 136u;
    threadgroup half As[16 * ST];
    threadgroup half Bg[16 * ST];
    threadgroup half Bu[16 * ST];

    const uint half_row = tid >> 4;
    const uint sub_lane = tid & 15u;
    const uint gr = n_base + half_row;
    const bool r_valid = (gr < args.M);
    const bool t_valid = (half_row < nb);
    device const uchar* pg_row = r_valid ? (gate_p + (ulong)gr * row_bytes) : gate_p;
    device const uchar* pu_row = r_valid ? (up_p   + (ulong)gr * row_bytes) : up_p;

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
            device const half4* xp = (device const half4*)(x_half + (ulong)(b0 + half_row) * (ulong)K + (ulong)elem);
            xd[0] = xp[0]; xd[1] = xp[1];
        } else {
            xd[0] = half4(0.0h); xd[1] = half4(0.0h);
        }
        if (r_valid) {
            df2_dequant_q4_k128_halfsg(pg_row, sb_bytes, k0, K, sub_lane, Bg + half_row * ST);
            df2_dequant_q4_k128_halfsg(pu_row, sb_bytes, k0, K, sub_lane, Bu + half_row * ST);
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
        if (r < nb && rr < args.M) {
            threadgroup const float* bg = (threadgroup const float*)Bg + mh * 256u + idx;
            threadgroup const float* bu = (threadgroup const float*)Bu + mh * 256u + idx;
            float gv = (bg[0] + bg[64]) + (bg[128] + bg[192]);
            float uv = (bu[0] + bu[64]) + (bu[128] + bu[192]);
            inter_h[(ulong)(b0 + r) * (ulong)args.M + rr] = half(df_silu(gv) * uv);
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
            if (r < nb && rr < args.M) {
                threadgroup const float* bg = (threadgroup const float*)Bg + mh * 256u + idx;
                threadgroup const float* bu = (threadgroup const float*)Bu + mh * 256u + idx;
                float gv = (bg[0] + bg[64]) + (bg[128] + bg[192]);
                float uv = (bu[0] + bu[64]) + (bu[128] + bu[192]);
                inter_h[(ulong)(b0 + r) * (ulong)args.M + rr] = half(df_silu(gv) * uv);
            }
        }
    }
}

// ============================================================================
// 6. 2-Tap Grouped Dynamic Convolution (Pre + Post with Residual!)
//    base_kernel [4, N]: [0]=pre_t0, [1]=pre_t1, [2]=post_t0, [3]=post_t1
//    dyn [B, 4*CG]: [0..CG)=pre_t0, [CG..2*CG)=pre_t1, [2*CG..3*CG)=post_t0, [3*CG..4*CG)=post_t1
// ============================================================================
struct DfConvArgs {
    uint B;
    uint hidden_size; // 2048
    uint group_size;  // 16
    uint num_groups;  // 128
};

// Pre-conv: bh = conv_pre(xn, base, dyn) -> writes bh_half[B, N] + bh_gsum[B, N/64]!
// Supports arbitrary N % 64 == 0 (e.g. 2048, 6656)
// Grid: (B, 1, 1), TG: (256, 1, 1)
kernel void df2_conv2_pre(
    device const float*  xn      [[buffer(0)]], // [B, N]
    device const float*  base_k  [[buffer(1)]], // [4, N]
    device const float*  dyn     [[buffer(2)]], // [B, 4*CG]
    device half*         bh_half [[buffer(3)]], // [B, N]
    device float*        bh_gsum [[buffer(4)]], // [B, N/64]
    constant DfConvArgs& args    [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    const uint t = tgid;
    if (t >= args.B) return;
    const uint N = args.hidden_size;
    const uint n_groups = N >> 6;
    const uint CG = args.num_groups;
    const uint sub = tid & 7u;
    const ulong dbase = (ulong)t * (ulong)(4u * CG);

    for (uint g_base = 0u; g_base < n_groups; g_base += 32u) {
        const uint g64 = g_base + (tid >> 3);
        float acc_g = 0.0f;
        if (g64 < n_groups) {
            const uint off = g64 * 64u + sub * 8u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint c = off + i;
                const uint grp = c / args.group_size;
                const float w0 = base_k[c] + dyn[dbase + grp];
                float v = w0 * xn[(ulong)t * N + c];
                if (t > 0u) {
                    const float w1 = base_k[(ulong)N + c] + dyn[dbase + CG + grp];
                    v = fma(w1, xn[(ulong)(t - 1u) * N + c], v);
                }
                half hv = half(v);
                bh_half[(ulong)t * N + c] = hv;
                acc_g += float(hv);
            }
        }
        acc_g += simd_shuffle_xor(acc_g, 1);
        acc_g += simd_shuffle_xor(acc_g, 2);
        acc_g += simd_shuffle_xor(acc_g, 4);
        if (sub == 0u && g64 < n_groups) bh_gsum[(ulong)t * (ulong)n_groups + g64] = acc_g;
    }
}

// Post-conv + residual: x[t, c] += conv_post(out, base, dyn)
// Grid: (N / 256, B, 1), TG: (256, 1, 1)
kernel void df2_conv2_post_add(
    device float*        x       [[buffer(0)]], // [B, N] (in-place residual add)
    device const float*  y_out   [[buffer(1)]], // [B, N]
    device const float*  base_k  [[buffer(2)]], // [4, N]
    device const float*  dyn     [[buffer(3)]], // [B, 4*CG]
    constant DfConvArgs& args    [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    const uint t = tgid.y;
    const uint c = tgid.x * 256u + tid;
    if (t >= args.B || c >= args.hidden_size) return;
    const uint N = args.hidden_size;
    const uint CG = args.num_groups;
    const uint grp = c / args.group_size;
    const ulong dbase = (ulong)t * (ulong)(4u * CG);

    const float w0 = base_k[2ul * N + c] + dyn[dbase + 2u * CG + grp];
    float v = w0 * y_out[(ulong)t * N + c];
    if (t > 0u) {
        const float w1 = base_k[3ul * N + c] + dyn[dbase + 3u * CG + grp];
        v = fma(w1, y_out[(ulong)(t - 1u) * N + c], v);
    }
    x[(ulong)t * N + c] += v;
}

// ============================================================================
// 7. Commit K/V Norm + NeoX RoPE(128, theta=1e7) -> Sliding-Window FP16 Ring
// ============================================================================
struct DfRopeArgs {
    uint  B;
    uint  pos0;
    uint  window;
    uint  hq;
    uint  hkv;
    uint  hd;         // 128
    float eps;
    float rope_theta; // 1e7
};

// Grid: (HKV, B, 1), TG: (128, 1, 1)
kernel void df2_commit_kv_rope(
    device const float*  k_in   [[buffer(0)]], // [B, HKV * HD]
    device const float*  v_in   [[buffer(1)]], // [B, HKV * HD]
    device const float*  k_norm [[buffer(2)]], // [HD]
    device half*         k_ring [[buffer(3)]], // [HKV, window, HD]
    device half*         v_ring [[buffer(4)]], // [HKV, window, HD]
    constant DfRopeArgs& args   [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[4];
    threadgroup float sf[128];
    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= args.hkv || b >= args.B || tid >= args.hd) return;

    const uint HD = args.hd;
    const uint half_d = HD >> 1;
    const ulong in_off = (ulong)b * (ulong)(args.hkv * HD) + (ulong)h * HD + tid;
    float kv = k_in[in_off];
    float sq = simd_sum(kv * kv);
    if (lane == 0u) s_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(HD) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sf[tid] = kv * s_red[0] * k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pos = args.pos0 + b;
    const uint slot = pos % args.window;
    float out_k;
    if (tid < half_d) {
        float inv_f = pow(args.rope_theta, -float(2u * tid) / float(HD));
        float ang = float(pos) * inv_f;
        out_k = sf[tid] * cos(ang) - sf[tid + half_d] * sin(ang);
    } else {
        uint idx = tid - half_d;
        float inv_f = pow(args.rope_theta, -float(2u * idx) / float(HD));
        float ang = float(pos) * inv_f;
        out_k = sf[tid] * cos(ang) + sf[idx] * sin(ang);
    }
    const ulong roff = ((ulong)h * (ulong)args.window + (ulong)slot) * (ulong)HD + tid;
    k_ring[roff] = half(out_k);
    v_ring[roff] = half(v_in[in_off]);
}

// ============================================================================
// 8. Draft Q/K Norm + NeoX RoPE(128) -> q_rope[B, HQ, HD] + k_blk/v_blk[B, HKV, HD]
// ============================================================================
// Grid: (HQ + HKV, B, 1), TG: (128, 1, 1)
kernel void df2_draft_qk_rope(
    device const float*  q_in   [[buffer(0)]], // [B, HQ * HD]
    device const float*  k_in   [[buffer(1)]], // [B, HKV * HD]
    device const float*  v_in   [[buffer(2)]], // [B, HKV * HD]
    device const float*  q_norm [[buffer(3)]], // [HD]
    device const float*  k_norm [[buffer(4)]], // [HD]
    device float*        q_out  [[buffer(5)]], // [B, HQ * HD]
    device half*         k_blk  [[buffer(6)]], // [HKV, B, HD]
    device half*         v_blk  [[buffer(7)]], // [HKV, B, HD]
    constant DfRopeArgs& args   [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[4];
    threadgroup float sf[128];
    const uint b = tgid.y;
    const uint HD = args.hd;
    if (b >= args.B || tid >= HD) return;

    const bool is_q = (tgid.x < args.hq);
    const uint h = is_q ? tgid.x : (tgid.x - args.hq);
    const ulong in_off = is_q
        ? ((ulong)b * (ulong)(args.hq * HD) + (ulong)h * HD + tid)
        : ((ulong)b * (ulong)(args.hkv * HD) + (ulong)h * HD + tid);
    float val = is_q ? q_in[in_off] : k_in[in_off];
    float sq = simd_sum(val * val);
    if (lane == 0u) s_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(HD) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sf[tid] = val * s_red[0] * (is_q ? q_norm[tid] : k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pos = args.pos0 + b;
    const uint half_d = HD >> 1;
    float ov;
    if (tid < half_d) {
        float inv_f = pow(args.rope_theta, -float(2u * tid) / float(HD));
        float ang = float(pos) * inv_f;
        ov = sf[tid] * cos(ang) - sf[tid + half_d] * sin(ang);
    } else {
        uint idx = tid - half_d;
        float inv_f = pow(args.rope_theta, -float(2u * idx) / float(HD));
        float ang = float(pos) * inv_f;
        ov = sf[tid] * cos(ang) + sf[idx] * sin(ang);
    }

    if (is_q) {
        q_out[in_off] = ov;
    } else {
        const ulong boff = ((ulong)h * (ulong)args.B + (ulong)b) * (ulong)HD + tid;
        k_blk[boff] = half(ov);
        v_blk[boff] = half(v_in[in_off]);
    }
}

// ============================================================================
// 9. Causal Sliding-Window GQA Attention (HQ=16, HKV=2, HD=128, W=2048)
//    Reads committed context from k_ring/v_ring (t < pos0) and block K/V from k_blk/v_blk (t >= pos0)!
//    Grid: (HQ, B, 1), TG: (256, 1, 1) (8 SGs x 32 lanes, each lane = float4 = 128 dims!)
// ============================================================================
kernel void df2_causal_sw_gqa(
    device const float*  q_rope   [[buffer(0)]], // [B, HQ * HD]
    device const half*   k_ring   [[buffer(1)]], // [HKV, window, HD]
    device const half*   v_ring   [[buffer(2)]], // [HKV, window, HD]
    device const half*   k_blk    [[buffer(3)]], // [HKV, B, HD]
    device const half*   v_blk    [[buffer(4)]], // [HKV, B, HD]
    device half*         attn_out [[buffer(5)]], // [B, HQ * HD]
    constant DfRopeArgs& args     [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_acc[8 * 128];

    const uint hq = tgid.x;
    const uint b = tgid.y;
    if (hq >= args.hq || b >= args.B) return;

    const uint HD = args.hd; // 128
    const uint hkv = hq / (args.hq / args.hkv);
    const float scale = rsqrt(float(HD));
    const uint t_end = args.pos0 + b;
    const uint t_start = (t_end + 1u > args.window) ? (t_end + 1u - args.window) : 0u;

    const float4 q4 = ((device const float4*)(q_rope + (ulong)b * (ulong)(args.hq * HD) + (ulong)hq * HD))[lane];

    float m_loc = -INFINITY;
    float l_loc = 0.0f;
    float4 a4 = float4(0.0f);

    const ulong ring_h = (ulong)hkv * (ulong)args.window * (ulong)HD;
    const ulong blk_h  = (ulong)hkv * (ulong)args.B * (ulong)HD;

    for (uint t = t_start + sg; t <= t_end; t += 8u) {
        device const half4* kp;
        device const half4* vp;
        if (t < args.pos0) {
            const uint slot = t % args.window;
            const ulong off = ring_h + (ulong)slot * (ulong)HD;
            kp = (device const half4*)(k_ring + off);
            vp = (device const half4*)(v_ring + off);
        } else {
            const uint bi = t - args.pos0;
            const ulong off = blk_h + (ulong)bi * (ulong)HD;
            kp = (device const half4*)(k_blk + off);
            vp = (device const half4*)(v_blk + off);
        }
        float score = simd_sum(dot(q4, float4(kp[lane]))) * scale;
        float m_new = max(m_loc, score);
        float alpha = (l_loc == 0.0f) ? 0.0f : exp(m_loc - m_new);
        float p = exp(score - m_new);
        l_loc = l_loc * alpha + p;
        a4 = a4 * alpha + float4(vp[lane]) * p;
        m_loc = m_new;
    }

    if (lane == 0u) { s_m[sg] = m_loc; s_l[sg] = l_loc; }
    ((threadgroup float4*)(s_acc + sg * 128u))[lane] = a4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float mg = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) mg = max(mg, s_m[s]);
        }
        float lg = 0.0f, vs = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) {
                float w = exp(s_m[s] - mg);
                lg += s_l[s] * w;
                vs += s_acc[s * 128u + tid] * w;
            }
        }
        attn_out[(ulong)b * (ulong)(args.hq * HD) + (ulong)hq * HD + tid] = half(vs / lg);
    }
}

// ============================================================================
// 10. Candidate Selector Hidden Projection: g[D1, 256] = hd[D1, 2048] @ W_fp16^T
//     Grid: (256 / 8, 1, 1) = (32, 1, 1), TG: (256, 1, 1)
// ============================================================================
struct DfProjArgs {
    uint D1; // 7
    uint R;  // 256
    uint K;  // 2048
};

kernel void df2_hidden_proj_fp16(
    device const half*   w_fp16  [[buffer(0)]], // [R, K]
    device const half*   hd_half [[buffer(1)]], // [D1, K]
    device float*        g_out   [[buffer(2)]], // [D1, R]
    constant DfProjArgs& args    [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.R) return;
    const uint D1 = args.D1;
    const uint k4 = args.K >> 2;
    device const half4* wp = (device const half4*)(w_fp16 + (ulong)row * (ulong)args.K);
    float acc[15];
    for (uint d = 0u; d < 15u; ++d) acc[d] = 0.0f;
    for (uint j = lane; j < k4; j += 32u) {
        half4 wv = wp[j];
        for (uint d = 0u; d < D1; ++d) {
            half4 xv = ((device const half4*)(hd_half + (ulong)d * (ulong)args.K))[j];
            acc[d] += float(dot(wv, xv));
        }
    }
    for (uint d = 0u; d < D1; ++d) {
        float res = simd_sum(acc[d]);
        if (lane == 0u) g_out[(ulong)d * (ulong)args.R + row] = res;
    }
}

// ============================================================================
// 11. Fused Target LM Head (4b or 8b) + Per-TG Exact Top-16 for D1 <= 15 Draft Rows!
//     Reads target lm_head ONCE across all D1 draft rows (1 or 2 MMA tiles); zero full-logit write!
//     Grid: (256, 1, 1), TG: (256, 1, 1)
// ============================================================================
struct DfLmArgs {
    uint vocab_size;  // base contiguous prefix [0..vocab_size)
    uint D1;          // <= 15
    uint top_k;       // 16
    uint supp_count;  // 0..=512 per-sequence supplement IDs >= vocab_size
    uint hidden_size; // e.g. 2048 or 6656 (must be % 256 == 0)
};

inline void df2_insert_top16(
    float val, uint id,
    threadgroup float* tv, threadgroup uint* ti,
    thread float& min_v, thread uint& min_p
) {
    if (val > min_v) {
        tv[min_p] = val;
        ti[min_p] = id;
        float nv = tv[0];
        uint  np = 0u;
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) {
            if (tv[k] < nv) { nv = tv[k]; np = k; }
        }
        min_v = nv;
        min_p = np;
    }
}

inline void df2_unpack_q4_h4(uint w, thread half4& qa, thread half4& qb) {
    qa = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu));
    uint hi = w >> 16;
    qb = half4(half(hi & 0xFu), half((hi >> 4) & 0xFu), half((hi >> 8) & 0xFu), half((hi >> 12) & 0xFu));
}

kernel void df2_lm_head_top16(
    device const uchar*  packed   [[buffer(0)]],
    device const half*   x_half   [[buffer(1)]], // [D1, K]
    device const uint*   supp_ids [[buffer(2)]], // [supp_count] per-sequence vocab supplement IDs
    device float*        part_val [[buffer(3)]], // [D1, 256, 16]
    device uint*         part_idx [[buffer(4)]], // [D1, 256, 16]
    constant DfLmArgs&   args     [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint num_tgs                  [[threadgroups_per_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup half  As0[8 * 264];
    threadgroup half  As1[8 * 264];
    threadgroup half  Bs[8 * 264];
    threadgroup float s_tv[15 * 16];
    threadgroup uint  s_ti[15 * 16];
    threadgroup uint  s_ids[8];

    const uint D1 = args.D1;
    const uint K = args.hidden_size;
    const uint n_groups = K >> 6;
    const uint base_v = args.vocab_size;
    const uint total_n = base_v + args.supp_count;
    const bool has_tile1 = (D1 > 8u);
    if (tid < 15u * 16u) {
        s_tv[tid] = -INFINITY;
        s_ti[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float min_v = -INFINITY;
    uint  min_p = 0u;

    const ulong row_bytes = (ulong)n_groups * DF_NE_GB;
    const uint sb_bytes = n_groups * 4u;
    const uint gl = lane >> 3;
    const uint ks = sg * 32u;

    for (uint n_base = tgid * 8u; n_base < total_n; n_base += num_tgs * 8u) {
        const uint gn = n_base + sg;
        uint real_id = 0u;
        if (gn < base_v) {
            real_id = gn;
        } else if (gn < total_n) {
            real_id = supp_ids[gn - base_v];
        }
        if (lane == 0u) {
            s_ids[sg] = real_id;
        }

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < K; k0 += 256u) {
            {
                threadgroup half4* dst4 = (threadgroup half4*)(As0 + sg * 264u + lane * 8u);
                if (sg < D1) {
                    device const half4* src4 = (device const half4*)(x_half + (ulong)sg * (ulong)K + (ulong)(k0 + lane * 8u));
                    dst4[0] = src4[0];
                    dst4[1] = src4[1];
                } else {
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
            }
            if (has_tile1) {
                threadgroup half4* dst4 = (threadgroup half4*)(As1 + sg * 264u + lane * 8u);
                if (8u + sg < D1) {
                    device const half4* src4 = (device const half4*)(x_half + (ulong)(8u + sg) * (ulong)K + (ulong)(k0 + lane * 8u));
                    dst4[0] = src4[0];
                    dst4[1] = src4[1];
                } else {
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
            }
            {
                threadgroup half4* dst4 = (threadgroup half4*)(Bs + sg * 264u + lane * 8u);
                if (gn < total_n) {
                    device const uchar* p = packed + (ulong)real_id * row_bytes;
                    float sc = 0.0f, bi = 0.0f;
                    if (lane < 4u) {
                        DF_SB2_TYPE sb = ((device const DF_SB2_TYPE*)p)[(k0 >> 6) + lane];
                        sc = float(sb.x);
                        bi = float(sb.y);
                    }
                    sc = simd_shuffle(sc, gl);
                    bi = simd_shuffle(bi, gl);
#if Q4_NE_BITS == 8u
                    device const uchar4* qp = (device const uchar4*)(p + sb_bytes + (ulong)k0 + (ulong)lane * 8ul);
                    dst4[0] = half4(fma(float4(qp[0]), sc, bi));
                    dst4[1] = half4(fma(float4(qp[1]), sc, bi));
#else
                    const uint word = ((device const uint*)(p + sb_bytes))[(k0 >> 3) + lane];
                    float4 q0 = float4(float(word & 0xFu), float((word >> 4) & 0xFu), float((word >> 8) & 0xFu), float((word >> 12) & 0xFu));
                    uint hi = word >> 16;
                    float4 q1 = float4(float(hi & 0xFu), float((hi >> 4) & 0xFu), float((hi >> 8) & 0xFu), float((hi >> 12) & 0xFu));
                    dst4[0] = half4(fma(q0, sc, bi));
                    dst4[1] = half4(fma(q1, sc, bi));
#endif
                } else {
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma0, mb;
                simdgroup_load(ma0, As0 + ks + kk, 264u);
                simdgroup_load(mb, Bs + ks + kk, 264u, 0, true);
                simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
                if (has_tile1) {
                    simdgroup_matrix<half, 8, 8> ma1;
                    simdgroup_load(ma1, As1 + ks + kk, 264u);
                    simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Reduce tile 0 (rows 0..min(8, D1))
        threadgroup float* sg_out = ((threadgroup float*)Bs) + sg * 64u;
        simdgroup_store(acc0, sg_out, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < min(8u, D1)) {
            const uint d = tid;
            const uint base = d * 16u;
            #pragma unroll
            for (uint lc = 0u; lc < 8u; ++lc) {
                const uint idx = n_base + lc;
                if (idx < total_n) {
                    threadgroup const float* bp = (threadgroup const float*)Bs + (d * 8u + lc);
                    float val = (bp[0] + bp[64]) + (bp[128] + bp[192])
                              + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                    df2_insert_top16(val, s_ids[lc], s_tv + base, s_ti + base, min_v, min_p);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reduce tile 1 (rows 8..D1)
        if (has_tile1) {
            simdgroup_store(acc1, sg_out, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= 8u && tid < D1) {
                const uint d = tid;
                const uint ld = d - 8u;
                const uint base = d * 16u;
                #pragma unroll
                for (uint lc = 0u; lc < 8u; ++lc) {
                    const uint idx = n_base + lc;
                    if (idx < total_n) {
                        threadgroup const float* bp = (threadgroup const float*)Bs + (ld * 8u + lc);
                        float val = (bp[0] + bp[64]) + (bp[128] + bp[192])
                                  + (bp[256] + bp[320]) + (bp[384] + bp[448]);
                        df2_insert_top16(val, s_ids[lc], s_tv + base, s_ti + base, min_v, min_p);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < D1 * 16u) {
        const uint d = tid >> 4;
        const uint k = tid & 15u;
        const ulong obase = ((ulong)d * (ulong)num_tgs + (ulong)tgid) * 16ul;
        part_val[obase + k] = s_tv[tid];
        part_idx[obase + k] = s_ti[tid];
    }
}

// ============================================================================
// 12. Merge 256 * 16 = 4096 candidates per draft row into global Top-16
//     Grid: (D1, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void df2_top16_final(
    device const float* part_val  [[buffer(0)]], // [D1, 256 * 16]
    device const uint*  part_idx  [[buffer(1)]], // [D1, 256 * 16]
    device float*       top16_val [[buffer(2)]], // [D1, 16]
    device uint*        top16_idx [[buffer(3)]], // [D1, 16]
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    const uint d = tgid;
    const ulong base = (ulong)d * 4096ul;

    // Each of 256 threads loads 16 consecutive candidates (one TG's Top-16!)
    float lv[16];
    uint  li[16];
    for (uint c = 0u; c < 16u; ++c) {
        lv[c] = part_val[base + tid * 16u + c];
        li[c] = part_idx[base + tid * 16u + c];
    }

    for (uint k = 0u; k < 16u; ++k) {
        float bv = lv[0]; uint bi = li[0]; uint bc = 0u;
        for (uint c = 1u; c < 16u; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bc = c; }
        }
        float wv = bv; uint wi = bi;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(wv, off); uint oi = simd_shuffle_xor(wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) { s_v[sg] = wv; s_i[sg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float rv = (lane < 8u) ? s_v[lane] : -INFINITY;
            uint  ri = (lane < 8u) ? s_i[lane] : 0u;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(rv, off); uint oi = simd_shuffle_xor(ri, off);
                if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0u) {
                s_v[0] = rv;
                s_i[0] = ri;
                top16_val[d * 16u + k] = rv;
                top16_idx[d * 16u + k] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bi == s_i[0] && bv == s_v[0]) lv[bc] = -INFINITY;
    }
}

// ============================================================================
// 13. Rank-256 Bilinear Candidate Selector (7 sequential steps in 1 TG ~15 us!)
//     score(c) = raw_logit(d, c) + dot(pred_cb[prev] * g[d], succ_cb[cand_id(d, c)])
//     Grid: (1, 1, 1), TG: (256, 1, 1)
// ============================================================================
struct DfSelectArgs {
    uint anchor_tok;
    uint D1;    // 7
    uint rank;  // 256
    uint top_k; // 16
};

kernel void df2_bilinear_select(
    device const bfloat* pred_cb   [[buffer(0)]], // [V, 256] BF16
    device const bfloat* succ_cb   [[buffer(1)]], // [V, 256] BF16
    device const float*  g_proj    [[buffer(2)]], // [D1, 256] f32
    device const float*  top16_val [[buffer(3)]], // [D1, 16] f32
    device const uint*   top16_idx [[buffer(4)]], // [D1, 16] u32
    device uint*         draft_out [[buffer(5)]], // [D1] u32
    device float*        draft_conf [[buffer(6)]], // [D1] f32 top-1 softmax prob over Top-16
    constant DfSelectArgs& args    [[buffer(7)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_sc[16];
    threadgroup uint  s_prev;
    if (tid == 0u) s_prev = args.anchor_tok;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = 0u; d < args.D1; ++d) {
        const uint prev = s_prev;
        float pg = float(pred_cb[(ulong)prev * (ulong)args.rank + tid]) * g_proj[(ulong)d * (ulong)args.rank + tid];

        float best_score = -INFINITY;
        uint  best_cid = 0u;

        for (uint c = 0u; c < args.top_k; ++c) {
            const uint cid = top16_idx[d * 16u + c];
            float prod = pg * float(succ_cb[(ulong)cid * (ulong)args.rank + tid]);
            float s32 = simd_sum(prod);
            if (lane == 0u) s_red[sg] = s32;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float dot_v = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
                if (lane == 0u) {
                    float score = top16_val[d * 16u + c] + dot_v;
                    s_sc[c] = score;
                    if (score > best_score || (score == best_score && cid < best_cid)) {
                        best_score = score;
                        best_cid = cid;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            float denom = 0.0f;
            for (uint c = 0u; c < args.top_k; ++c) {
                denom += exp(s_sc[c] - best_score);
            }
            draft_out[d] = best_cid;
            draft_conf[d] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            s_prev = best_cid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 14. Full Factor-Graph Bilinear Trellis Scoring (for Optimal Trellis-Tree Decoding!)
//     Computes exact pairwise scores for every (d, prev_idx, cand_idx):
//       - d == 0: prev_tok = anchor_tok (only p == 0 populated)
//       - d >  0: prev_tok = top16_idx[(d-1)*16 + p] for p in 0..16
//     Grid: (D1, 16, 1), TG: (256, 1, 1) -> ~25 us total for 15 x 16 x 16!
// ============================================================================
kernel void df2_bilinear_trellis(
    device const bfloat* pred_cb     [[buffer(0)]], // [V, 256] BF16
    device const bfloat* succ_cb     [[buffer(1)]], // [V, 256] BF16
    device const float*  g_proj      [[buffer(2)]], // [D1, 256] f32
    device const float*  top16_val   [[buffer(3)]], // [D1, 16] f32
    device const uint*   top16_idx   [[buffer(4)]], // [D1, 16] u32
    device float*        trellis_out [[buffer(5)]], // [D1, 16, 16] f32 (d, p, c)
    constant DfSelectArgs& args      [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    const uint d = tgid.x;
    const uint p = tgid.y;
    if (d >= args.D1 || p >= args.top_k) return;
    if (d == 0u && p > 0u) return;

    const uint prev_tok = (d == 0u) ? args.anchor_tok : top16_idx[(d - 1u) * 16u + p];
    const float pg = float(pred_cb[(ulong)prev_tok * (ulong)args.rank + tid])
                   * g_proj[(ulong)d * (ulong)args.rank + tid];

    const ulong out_base = ((ulong)d * 16ul + (ulong)p) * 16ul;
    for (uint c = 0u; c < args.top_k; ++c) {
        const uint cid = top16_idx[d * 16u + c];
        const float prod = pg * float(succ_cb[(ulong)cid * (ulong)args.rank + tid]);
        const float s32 = simd_sum(prod);
        if (lane == 0u) s_red[sg] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float dot_v = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
            if (lane == 0u) {
                trellis_out[out_base + c] = top16_val[d * 16u + c] + dot_v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
