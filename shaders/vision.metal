#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Native Metal 4 Vision Tower Kernels for Qwen4 / Qwen3.5 / Qwen3-VL
// 27-layer ViT (H=1152, 16 heads, hd=72, MLP=4304 gelu_pytorch_tanh,
// LayerNorm eps=1e-6, 2D RoPE theta=10000, 2x2 PatchMerger -> 2048)
// ============================================================================

struct VisLnArgs {
    uint N;
    uint D;
    float eps;
    uint _pad;
};

// 1. Exact FP32-accumulated LayerNorm: y = (x - mean) * rsqrt(var + eps) * w + b
//    Grid: (N, 1, 1), TG: (256, 1, 1)
kernel void vis_layernorm_f16(
    device const half*  x    [[buffer(0)]],
    device const half*  w    [[buffer(1)]],
    device const half*  b    [[buffer(2)]],
    device half*        y    [[buffer(3)]],
    constant VisLnArgs& args [[buffer(4)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    if (tgid >= args.N) return;
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];

    const uint D = args.D;
    device const half* xr = x + (ulong)tgid * (ulong)D;
    device half*       yr = y + (ulong)tgid * (ulong)D;

    float lsum = 0.0f;
    float lsq  = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = float(xr[i]);
        lsum += v;
        lsq  += v * v;
    }
    float wsum = simd_sum(lsum);
    float wsq  = simd_sum(lsq);
    if (lane == 0u) {
        s_sum[sg] = wsum;
        s_sq[sg]  = wsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tsum = simd_sum((lane < 8u) ? s_sum[lane] : 0.0f);
        float tsq  = simd_sum((lane < 8u) ? s_sq[lane]  : 0.0f);
        if (lane == 0u) {
            float mean = tsum / float(D);
            float var  = max(0.0f, tsq / float(D) - mean * mean);
            s_sum[0] = mean;
            s_sq[0]  = rsqrt(var + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = s_sum[0];
    const float inv  = s_sq[0];
    for (uint i = tid; i < D; i += 256u) {
        float nv = (float(xr[i]) - mean) * inv * float(w[i]) + float(b[i]);
        yr[i] = half(nv);
    }
}

// 2. Patch pos_embed add: x[N, D] += pos[N, D]
//    Grid: (ceil(N*D / 256), 1, 1), TG: (256, 1, 1)
kernel void vis_add_f16(
    device half*        x    [[buffer(0)]],
    device const half*  add  [[buffer(1)]],
    constant uint&      len  [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    x[gid] = half(float(x[gid]) + float(add[gid]));
}

// 3. Hardware MMA FP16 GEMM + Bias + Optional GELU(tanh) / Residual Add / FP32 Output
//    Y[N, M] = X[N, K] @ W[M, K]^T + bias[M]
//    Tile: BM=32 x BN=32 x BK=32 (stride=40 half, 5.1 KB TG-SRAM -> 3 TGs/core!)
//    8 SIMD groups arranged 2x4 (each SG computes 16x8 = 2x1 of 8x8 MMA tiles).
//    Grid: (ceil(M/32), ceil(N/32), 1), TG: (256, 1, 1)
//    flags:
//      bit 0 (1): apply gelu_pytorch_tanh
//      bit 1 (2): add residual (Y += result)
//      bit 2 (4): output buffer is float* instead of half*
//      bit 3 (8): apply exact gelu (0.5 * x * (1 + erf(x / sqrt(2))))
//      bit 4 (16): apply silu (x / (1 + exp(-x)))
struct VisGemmArgs {
    uint N;
    uint M;
    uint K;
    uint flags;
};

inline float gelu_pytorch_tanh(float x) {
    const float c0 = 0.7978845608f; // sqrt(2/pi)
    const float c1 = 0.044715f;
    float inner = clamp(c0 * (x + c1 * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * exp(-ax * ax));
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865475f));
}

inline float silu_act(float x) {
    return x / (1.0f + exp(-clamp(x, -20.0f, 20.0f)));
}

kernel void vis_gemm_bias_f16(
    device const half*    X     [[buffer(0)]], // [N, K]
    device const half*    W     [[buffer(1)]], // [M, K]
    device const half*    bias  [[buffer(2)]], // [M]
    device uchar*         Y_raw [[buffer(3)]], // [N, M] half or float
    constant VisGemmArgs& args  [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup half As[32 * 40]; // [32 rows of X, 32 cols of K], stride 40
    threadgroup half Bs[32 * 40]; // [32 rows of W, 32 cols of K], stride 40
    threadgroup float Cs[8 * 64]; // scratch for storing 8x8 tiles (2 KB)

    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 32u;
    const uint N = args.N;
    const uint M = args.M;
    const uint K = args.K;

    // 8 SGs: sg_r in 0..2 (each covers 16 rows of N), sg_c in 0..4 (each covers 8 cols of M)
    const uint sg_r = sg >> 2;
    const uint sg_c = sg & 3u;

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_row = tid >> 3;       // 0..31
    const uint load_col = (tid & 7u) * 4u; // 0,4,8,...,28

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gn = n0 + load_row;
        const uint gm = m0 + load_row;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint gk = k0 + load_col + c;
            As[load_row * 40u + load_col + c] =
                (gn < N && gk < K) ? X[(ulong)gn * (ulong)K + (ulong)gk] : half(0.0h);
            Bs[load_row * 40u + load_col + c] =
                (gm < M && gk < K) ? W[(ulong)gm * (ulong)K + (ulong)gk] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a_row0 = sg_r * 16u;
        const uint b_row  = sg_c * 8u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma0, ma1, mb;
            simdgroup_load(ma0, As + a_row0 * 40u + kk, 40u);
            simdgroup_load(ma1, As + (a_row0 + 8u) * 40u + kk, 40u);
            simdgroup_load(mb,  Bs + b_row * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool do_gelu_tanh = (args.flags & 1u) != 0u;
    const bool do_res       = (args.flags & 2u) != 0u;
    const bool out_f32      = (args.flags & 4u) != 0u;
    const bool do_gelu      = (args.flags & 8u) != 0u;
    const bool do_silu      = (args.flags & 16u) != 0u;

    threadgroup float* sg_c_buf = Cs + sg * 64u;
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if (half_i == 0u) {
            simdgroup_store(acc0, sg_c_buf, 8u);
        } else {
            simdgroup_store(acc1, sg_c_buf, 8u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64u; e += 32u) {
            const uint lr = e >> 3;
            const uint lc = e & 7u;
            const uint gn = n0 + sg_r * 16u + half_i * 8u + lr;
            const uint gm = m0 + sg_c * 8u + lc;
            if (gn < N && gm < M) {
                float val = sg_c_buf[e] + float(bias[gm]);
                if (do_gelu_tanh) val = gelu_pytorch_tanh(val);
                else if (do_gelu) val = gelu_exact(val);
                else if (do_silu) val = silu_act(val);
                const ulong idx = (ulong)gn * (ulong)M + (ulong)gm;
                if (out_f32) {
                    device float* yf = (device float*)Y_raw;
                    yf[idx] = do_res ? (yf[idx] + val) : val;
                } else {
                    device half* yh = (device half*)Y_raw;
                    yh[idx] = half(do_res ? (float(yh[idx]) + val) : val);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4. Split QKV [N, 3*H] -> Q, K, V [NH, N, HD] and apply 2D Vision RoPE to Q and K
//    cos_sin layout: cos[N, HD/2], sin[N, HD/2] (for HD=72: 36 floats per token = 18 H + 18 W!)
//    rotate_half(x): [-x[36..72], x[0..36]] -> out[i] = x[i]*cos[i] - x[i+36]*sin[i],
//                                             out[i+36] = x[i+36]*cos[i] + x[i]*sin[i].
//    Grid: (NH, N, 1), TG: (128, 1, 1) (uses tid < HD)
struct VisRopeArgs {
    uint N;
    uint NH;
    uint HD;
    uint _pad;
};

kernel void vis_qkv_rope_f16(
    device const half*    qkv     [[buffer(0)]], // [N, 3 * NH * HD]
    device const float*   cos_buf [[buffer(1)]], // [N, HD/2]
    device const float*   sin_buf [[buffer(2)]], // [N, HD/2]
    device half*          q_out   [[buffer(3)]], // [NH, N, HD]
    device half*          k_out   [[buffer(4)]], // [NH, N, HD]
    device half*          v_out   [[buffer(5)]], // [NH, N, HD]
    constant VisRopeArgs& args    [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint HD = args.HD;
    const uint half_d = HD >> 1;
    if (h >= args.NH || t >= args.N || tid >= HD) return;

    const ulong H = (ulong)args.NH * (ulong)HD;
    const ulong q_base = (ulong)t * (3ul * H) + (ulong)h * (ulong)HD;
    const ulong k_base = q_base + H;
    const ulong v_base = k_base + H;
    const ulong dst    = ((ulong)h * (ulong)args.N + (ulong)t) * (ulong)HD + (ulong)tid;

    v_out[dst] = qkv[v_base + tid];

    const uint fi = (tid < half_d) ? tid : (tid - half_d);
    const float c = cos_buf[(ulong)t * (ulong)half_d + (ulong)fi];
    const float s = sin_buf[(ulong)t * (ulong)half_d + (ulong)fi];

    if (tid < half_d) {
        float q0 = float(qkv[q_base + tid]);
        float q1 = float(qkv[q_base + tid + half_d]);
        float k0 = float(qkv[k_base + tid]);
        float k1 = float(qkv[k_base + tid + half_d]);
        q_out[dst] = half(q0 * c - q1 * s);
        k_out[dst] = half(k0 * c - k1 * s);
    } else {
        float q0 = float(qkv[q_base + fi]);
        float q1 = float(qkv[q_base + tid]);
        float k0 = float(qkv[k_base + fi]);
        float k1 = float(qkv[k_base + tid]);
        q_out[dst] = half(q1 * c + q0 * s);
        k_out[dst] = half(k1 * c + k0 * s);
    }
}

// 5. Bidirectional Online-Softmax Flash SDPA for Vision Tower
//    Q, K, V: [NH, N, HD] half -> Out: [N, NH * HD] half
//    1 SIMD group (32 lanes) per query token (t, h); 8 SGs/TG -> 8 query tokens per TG!
//    Grid: (ceil(N/8), NH, 1), TG: (256, 1, 1)
struct VisAttnArgs {
    uint N;
    uint NH;
    uint HD;
    float scale;
};

kernel void vis_sdpa_f16(
    device const half*    Q    [[buffer(0)]], // [NH, N, HD]
    device const half*    K    [[buffer(1)]], // [NH, N, HD]
    device const half*    V    [[buffer(2)]], // [NH, N, HD]
    device half*          Out  [[buffer(3)]], // [N, NH * HD]
    constant VisAttnArgs& args [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    const uint t = tgid.x * 8u + sg;
    const uint h = tgid.y;
    const uint N = args.N;
    const uint HD = args.HD; // 72 (<= 96 -> 3 elements per lane!)
    if (t >= N || h >= args.NH) return;

    const ulong head_base = (ulong)h * (ulong)N * (ulong)HD;
    device const half* q_ptr = Q + head_base + (ulong)t * (ulong)HD;

    float qv0 = (lane < HD)        ? float(q_ptr[lane])        : 0.0f;
    float qv1 = (lane + 32u < HD)  ? float(q_ptr[lane + 32u])  : 0.0f;
    float qv2 = (lane + 64u < HD)  ? float(q_ptr[lane + 64u])  : 0.0f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint s = 0u; s < N; ++s) {
        device const half* k_ptr = K + head_base + (ulong)s * (ulong)HD;
        float dot_l = 0.0f;
        if (lane < HD)       dot_l += qv0 * float(k_ptr[lane]);
        if (lane + 32u < HD) dot_l += qv1 * float(k_ptr[lane + 32u]);
        if (lane + 64u < HD) dot_l += qv2 * float(k_ptr[lane + 64u]);
        float score = simd_sum(dot_l) * args.scale;

        float new_max = (s == 0u) ? score : max(m_max, score);
        float alpha = (s == 0u) ? 0.0f : exp(m_max - new_max);
        float p = exp(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        device const half* v_ptr = V + head_base + (ulong)s * (ulong)HD;
        o0 *= alpha;
        o1 *= alpha;
        o2 *= alpha;
        if (lane < HD)       o0 += p * float(v_ptr[lane]);
        if (lane + 32u < HD) o1 += p * float(v_ptr[lane + 32u]);
        if (lane + 64u < HD) o2 += p * float(v_ptr[lane + 64u]);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half* dst = Out + (ulong)t * ((ulong)args.NH * (ulong)HD) + (ulong)h * (ulong)HD;
    if (lane < HD)       dst[lane]       = half(o0 * inv_l);
    if (lane + 32u < HD) dst[lane + 32u] = half(o1 * inv_l);
    if (lane + 64u < HD) dst[lane + 64u] = half(o2 * inv_l);
}

// 6. Windowed / Variable-Span Bidirectional Flash SDPA (supports HD <= 128)
//    win_bounds[t] = uint2(s_start, s_end) — set (0, N) for full attention or window span for window_attention.
kernel void vis_sdpa_window_f16(
    device const half*    Q          [[buffer(0)]],
    device const half*    K          [[buffer(1)]],
    device const half*    V          [[buffer(2)]],
    device half*          Out        [[buffer(3)]],
    constant VisAttnArgs& args       [[buffer(4)]],
    device const uint2*   win_bounds [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint t = tgid.x * 8u + sg;
    const uint h = tgid.y;
    const uint N = args.N;
    const uint HD = args.HD;
    if (t >= N || h >= args.NH) return;

    const uint2 wb = win_bounds[t];
    const uint s0 = wb.x;
    const uint s1 = min(wb.y, N);
    const ulong head_base = (ulong)h * (ulong)N * (ulong)HD;
    device const half* q_ptr = Q + head_base + (ulong)t * (ulong)HD;

    float qv0 = (lane < HD)        ? float(q_ptr[lane])        : 0.0f;
    float qv1 = (lane + 32u < HD)  ? float(q_ptr[lane + 32u])  : 0.0f;
    float qv2 = (lane + 64u < HD)  ? float(q_ptr[lane + 64u])  : 0.0f;
    float qv3 = (lane + 96u < HD)  ? float(q_ptr[lane + 96u])  : 0.0f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint s = s0; s < s1; ++s) {
        device const half* k_ptr = K + head_base + (ulong)s * (ulong)HD;
        float dot_l = 0.0f;
        if (lane < HD)       dot_l += qv0 * float(k_ptr[lane]);
        if (lane + 32u < HD) dot_l += qv1 * float(k_ptr[lane + 32u]);
        if (lane + 64u < HD) dot_l += qv2 * float(k_ptr[lane + 64u]);
        if (lane + 96u < HD) dot_l += qv3 * float(k_ptr[lane + 96u]);
        float score = simd_sum(dot_l) * args.scale;

        float new_max = (s == s0) ? score : max(m_max, score);
        float alpha = (s == s0) ? 0.0f : exp(m_max - new_max);
        float p = exp(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        device const half* v_ptr = V + head_base + (ulong)s * (ulong)HD;
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        if (lane < HD)       o0 += p * float(v_ptr[lane]);
        if (lane + 32u < HD) o1 += p * float(v_ptr[lane + 32u]);
        if (lane + 64u < HD) o2 += p * float(v_ptr[lane + 64u]);
        if (lane + 96u < HD) o3 += p * float(v_ptr[lane + 96u]);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half* dst = Out + (ulong)t * ((ulong)args.NH * (ulong)HD) + (ulong)h * (ulong)HD;
    if (lane < HD)       dst[lane]       = half(o0 * inv_l);
    if (lane + 32u < HD) dst[lane + 32u] = half(o1 * inv_l);
    if (lane + 64u < HD) dst[lane + 64u] = half(o2 * inv_l);
    if (lane + 96u < HD) dst[lane + 96u] = half(o3 * inv_l);
}

// 7. Row gather / permutation: out[row, :] = inp[idx[row], :]
//    Grid: (N, 1, 1), TG: (256, 1, 1)
struct VisGatherArgs {
    uint N;
    uint D;
    uint M2;
    uint _pad;
};

kernel void vis_gather_rows_f16(
    device const half*      inp  [[buffer(0)]],
    device const uint*      idx  [[buffer(1)]],
    device half*            out  [[buffer(2)]],
    constant VisGatherArgs& args [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (tgid >= args.N) return;
    const uint src_r = idx[tgid];
    device const half* sr = inp + (ulong)src_r * (ulong)args.D;
    device half*       dr = out + (ulong)tgid  * (ulong)args.D;
    for (uint i = tid; i < args.D; i += 256u) {
        dr[i] = sr[i];
    }
}

// 8. Channel-first pixel shuffle merge:
//    Groups M2 (= merge_size^2) rows via shuffle_idx[nm * M2 + k] and writes
//    [nm, D, M2] flattened as [nm, D * M2] (Muse Glimmer `view(-1, M2, D).permute(0, 2, 1)`).
//    Grid: (nm, 1, 1), TG: (256, 1, 1)
kernel void vis_pixel_shuffle_cf_f16(
    device const half*      inp  [[buffer(0)]],
    device const uint*      idx  [[buffer(1)]],
    device half*            out  [[buffer(2)]],
    constant VisGatherArgs& args [[buffer(3)]], // N = nm, D = hidden_size, M2 = merge_size^2
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (tgid >= args.N) return;
    const uint D = args.D;
    const uint M2 = args.M2;
    device half* dr = out + (ulong)tgid * (ulong)(D * M2);
    for (uint c = tid; c < D; c += 256u) {
        for (uint k = 0u; k < M2; ++k) {
            const uint sr = idx[(ulong)tgid * (ulong)M2 + (ulong)k];
            dr[(ulong)c * (ulong)M2 + (ulong)k] = inp[(ulong)sr * (ulong)D + (ulong)c];
        }
    }
}

// 9. Parameter-free FP32 RMSNorm in-place: x[r, :] *= rsqrt(mean(x[r, :]^2) + eps)
//    Used for Muse Glimmer `perception_emb_norm` after vision_projection.
//    Grid: (N, 1, 1), TG: (256, 1, 1)
kernel void vis_rmsnorm_f32_inplace(
    device float*       x    [[buffer(0)]],
    constant VisLnArgs& args [[buffer(1)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    if (tgid >= args.N) return;
    threadgroup float s_sq[8];
    const uint D = args.D;
    device float* row = x + (ulong)tgid * (ulong)D;
    float lsq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = row[i];
        lsq = fma(v, v, lsq);
    }
    float wsq = simd_sum(lsq);
    if (lane == 0u) s_sq[sg] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tsq = simd_sum((lane < 8u) ? s_sq[lane] : 0.0f);
        if (lane == 0u) {
            s_sq[0] = rsqrt(tsq / float(D) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = s_sq[0];
    for (uint i = tid; i < D; i += 256u) {
        row[i] *= inv;
    }
}
