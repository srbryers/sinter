#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Native Metal 4 Audio Encoder Kernels for Qwen3-ASR (0.6B & 1.7B)
// - 3-stage Conv2D stem (1->480->480->480, k=3, s=2, p=1, exact GELU)
// - Packed Q4 (group_size=64, BF16 scale+bias) hardware-MMA GEMM for all
//   audio transformer linears (conv_out, q/k/v/o, fc1/fc2, proj1/proj2)
// - FP32-accumulated LayerNorm (eps=1e-5)
// - Windowed bidirectional online-softmax Flash SDPA (cu_seqlens blocks)
// ============================================================================

inline float asr_erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * exp(-ax * ax));
}

inline float asr_gelu_exact(float x) {
    return 0.5f * x * (1.0f + asr_erf_approx(x * 0.7071067811865475f));
}

// 1. Direct Conv2D(1 -> Cout, k=3, s=2, p=1) + bias + exact GELU
//    Input:  X[B, 1, Fin, Tin] half
//    Weight: W[Cout, 9] half
//    Bias:   bias[Cout] half
//    Output: Y[B, Cout, Fout, Tout] half
//    Grid: (ceil(B * Cout * Fout * Tout / 256), 1, 1), TG: (256, 1, 1)
struct AsrConv1Args {
    uint B;
    uint Cout;
    uint Fin;
    uint Tin;
    uint Fout;
    uint Tout;
};

kernel void asr_conv2d1_gelu_f16(
    device const half*     X    [[buffer(0)]],
    device const half*     W    [[buffer(1)]],
    device const half*     bias [[buffer(2)]],
    device half*           Y    [[buffer(3)]],
    constant AsrConv1Args& args [[buffer(4)]],
    uint gid                    [[thread_position_in_grid]]
) {
    const uint total = args.B * args.Cout * args.Fout * args.Tout;
    if (gid >= total) return;

    const uint ft = args.Fout * args.Tout;
    const uint b = gid / (args.Cout * ft);
    const uint rem0 = gid - b * (args.Cout * ft);
    const uint co = rem0 / ft;
    const uint rem1 = rem0 - co * ft;
    const uint fo = rem1 / args.Tout;
    const uint to = rem1 - fo * args.Tout;

    const int f_base = int(fo) * 2 - 1;
    const int t_base = int(to) * 2 - 1;
    const ulong x_b = (ulong)b * (ulong)(args.Fin * args.Tin);
    device const half* w_row = W + (ulong)co * 9ul;

    float acc = float(bias[co]);
    for (int kf = 0; kf < 3; ++kf) {
        const int fi = f_base + kf;
        if (fi < 0 || fi >= int(args.Fin)) continue;
        const ulong row_off = x_b + (ulong)fi * (ulong)args.Tin;
        for (int kt = 0; kt < 3; ++kt) {
            const int ti = t_base + kt;
            if (ti < 0 || ti >= int(args.Tin)) continue;
            acc = fma(float(X[row_off + (ulong)ti]), float(w_row[kf * 3 + kt]), acc);
        }
    }
    Y[gid] = half(asr_gelu_exact(acc));
}

// 2. im2col for 3x3 stride-2 pad-1 Conv2D:
//    Input:  X[B, Cin, Fin, Tin] half
//    Output: Col[B * Fout * Tout, Cin * 9] half
//    Grid: (ceil(K / 256), B * Fout * Tout, 1), TG: (256, 1, 1) where K = Cin * 9
struct AsrIm2ColArgs {
    uint B;
    uint Cin;
    uint Fin;
    uint Tin;
    uint Fout;
    uint Tout;
};

kernel void asr_im2col_3x3_s2_p1_f16(
    device const half*      X    [[buffer(0)]],
    device half*            Col  [[buffer(1)]],
    constant AsrIm2ColArgs& args [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    const uint n = tgid.y;
    const uint N = args.B * args.Fout * args.Tout;
    const uint K = args.Cin * 9u;
    const uint k = tgid.x * 256u + tid;
    if (n >= N || k >= K) return;

    const uint ft = args.Fout * args.Tout;
    const uint b = n / ft;
    const uint rem = n - b * ft;
    const uint fo = rem / args.Tout;
    const uint to = rem - fo * args.Tout;

    const uint ci = k / 9u;
    const uint k_rem = k - ci * 9u;
    const int kf = int(k_rem / 3u);
    const int kt = int(k_rem - uint(kf) * 3u);

    const int fi = int(fo) * 2 - 1 + kf;
    const int ti = int(to) * 2 - 1 + kt;

    half v = half(0.0h);
    if (fi >= 0 && fi < int(args.Fin) && ti >= 0 && ti < int(args.Tin)) {
        const ulong idx = (((ulong)b * (ulong)args.Cin + (ulong)ci) * (ulong)args.Fin + (ulong)fi) * (ulong)args.Tin + (ulong)ti;
        v = X[idx];
    }
    Col[(ulong)n * (ulong)K + (ulong)k] = v;
}

// 3. Hardware MMA FP16 GEMM + Bias + Exact GELU -> NCHW output for conv2d2 / conv2d3
//    X: [B * Fout * Tout, K] half  (im2col rows)
//    W: [Cout, K] half
//    bias: [Cout] half
//    Y: [B, Cout, Fout, Tout] half
//    Grid: (ceil(Cout / 32), ceil((B * Fout * Tout) / 32), 1), TG: (256, 1, 1)
struct AsrConvGemmArgs {
    uint N;     // B * Fout * Tout
    uint M;     // Cout
    uint K;     // Cin * 9
    uint Fout;
    uint Tout;
    uint _pad;
};

kernel void asr_conv_gemm_gelu_nchw_f16(
    device const half*        X    [[buffer(0)]],
    device const half*        W    [[buffer(1)]],
    device const half*        bias [[buffer(2)]],
    device half*              Y    [[buffer(3)]],
    constant AsrConvGemmArgs& args [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup half As[32 * 40];
    threadgroup half Bs[32 * 40];
    threadgroup float Cs[8 * 64];

    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 32u;
    const uint N = args.N;
    const uint M = args.M;
    const uint K = args.K;
    const uint sg_r = sg >> 2;
    const uint sg_c = sg & 3u;

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_row = tid >> 3;
    const uint load_col = (tid & 7u) * 4u;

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

    const uint ft = args.Fout * args.Tout;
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
                float val = asr_gelu_exact(sg_c_buf[e] + float(bias[gm]));
                const uint b = gn / ft;
                const uint rem = gn - b * ft;
                const ulong dst = ((ulong)b * (ulong)M + (ulong)gm) * (ulong)ft + (ulong)rem;
                Y[dst] = half(val);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4. Flatten conv2d3 output [B, C=480, F=16, T3] -> [B * T3, C * F = 7680]
//    Matches PyTorch: x.permute(0, 3, 1, 2).contiguous().view(B, T3, C * F)
//    Grid: (ceil((B * T3 * C * F) / 256), 1, 1), TG: (256, 1, 1)
struct AsrFlattenArgs {
    uint B;
    uint C;
    uint F;
    uint T3;
};

kernel void asr_conv_flatten_f16(
    device const half*       X    [[buffer(0)]],
    device half*             Y    [[buffer(1)]],
    constant AsrFlattenArgs& args [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    const uint cf = args.C * args.F;
    const uint total = args.B * args.T3 * cf;
    if (gid >= total) return;

    const uint bt = gid / cf;
    const uint cf_idx = gid - bt * cf;
    const uint b = bt / args.T3;
    const uint t = bt - b * args.T3;
    const uint c = cf_idx / args.F;
    const uint f = cf_idx - c * args.F;

    const ulong src = (((ulong)b * (ulong)args.C + (ulong)c) * (ulong)args.F + (ulong)f) * (ulong)args.T3 + (ulong)t;
    Y[gid] = X[src];
}

// 5. Add per-chunk sinusoidal positional embedding [T3, D] and compact valid frames
//    according to `valid_map[out_row] = uint2(chunk_b, local_t)` -> [N_audio, D]
//    Grid: (N_audio, 1, 1), TG: (256, 1, 1)
struct AsrPosUnpadArgs {
    uint N_audio;
    uint T3;
    uint D;
    uint _pad;
};

kernel void asr_add_pos_unpad_f16(
    device const half*        X         [[buffer(0)]], // [B * T3, D]
    device const half*        pos_emb   [[buffer(1)]], // [max_pos, D]
    device const uint2*       valid_map [[buffer(2)]], // [N_audio] = (b, local_t)
    device half*              Y         [[buffer(3)]], // [N_audio, D]
    constant AsrPosUnpadArgs& args      [[buffer(4)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    if (tgid >= args.N_audio) return;
    const uint2 bt = valid_map[tgid];
    const ulong src_row = ((ulong)bt.x * (ulong)args.T3 + (ulong)bt.y) * (ulong)args.D;
    const ulong pos_row = (ulong)bt.y * (ulong)args.D;
    const ulong dst_row = (ulong)tgid * (ulong)args.D;
    for (uint i = tid; i < args.D; i += 256u) {
        Y[dst_row + i] = half(float(X[src_row + i]) + float(pos_emb[pos_row + i]));
    }
}

// 6. Hardware MMA Packed Q4 (group_size=64, BF16 scale+bias) x FP16 GEMM
//    Y[N, M] = X[N, K] @ dequant(W_q4[M, K])^T + optional bias[M]
//    flags:
//      bit 0 (1): add bias[M] (half)
//      bit 1 (2): apply exact GELU
//      bit 2 (4): add residual (Y += result)
//      bit 3 (8): output buffer is float* instead of half*
//    Tile: BM=32 (M), BN=32 (N), BK=64 (1 Q4 group!).
//    Grid: (ceil(M / 32), ceil(N / 32), 1), TG: (256, 1, 1)
struct AsrQ4GemmArgs {
    uint N;
    uint M;
    uint K;
    uint flags;
};

kernel void asr_q4_gemm_bias_f16(
    device const half*      X     [[buffer(0)]], // [N, K]
    device const uchar*     W_q4  [[buffer(1)]], // [M, (K/64)*36] packed Q4 BF16
    device const half*      bias  [[buffer(2)]], // [M] (or dummy if !(flags & 1))
    device uchar*           Y_raw [[buffer(3)]], // [N, M] half or float
    constant AsrQ4GemmArgs& args  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    // 32 rows x 64 cols with +8 padding -> stride 72 half (4.6 KB each, 9.2 KB total)
    constexpr uint ST = 72u;
    threadgroup half As[32 * ST];
    threadgroup half Bs[32 * ST];
    threadgroup float Cs[8 * 64];

    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 32u;
    const uint N = args.N;
    const uint M = args.M;
    const uint K = args.K;
    if (m0 >= M || n0 >= N) return;

    const uint num_groups = K >> 6;
    const ulong sb_bytes = (ulong)num_groups * 4ul;
    const ulong row_bytes = (ulong)num_groups * 36ul;

    // 256 threads = 32 rows x 8 lanes per row -> each thread loads 8 elements!
    const uint r_loc = tid >> 3;      // 0..31
    const uint g_word = tid & 7u;     // 0..7 -> 8 cols (k = g_word*8 .. g_word*8+7)
    const uint gn = n0 + r_loc;
    const uint gm = m0 + r_loc;
    const bool n_valid = (gn < N);
    const bool m_valid = (gm < M);
    device const uchar* w_row = m_valid ? (W_q4 + (ulong)gm * row_bytes) : W_q4;
    device const half*  x_row = n_valid ? (X + (ulong)gn * (ulong)K) : X;

    // 8 SGs: sg_r in 0..2 (16 rows of N), sg_c in 0..4 (8 cols of M)
    const uint sg_r = sg >> 2;
    const uint sg_c = sg & 3u;
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < num_groups; ++g) {
        const uint k_base = g * 64u + g_word * 8u;
        threadgroup half* a_dst = As + r_loc * ST + g_word * 8u;
        threadgroup half* b_dst = Bs + r_loc * ST + g_word * 8u;

        if (n_valid) {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                a_dst[c] = x_row[k_base + c];
            }
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                a_dst[c] = half(0.0h);
            }
        }

        if (m_valid) {
            const bfloat2 sb = ((device const bfloat2*)w_row)[g];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            const uint word = ((device const uint*)(w_row + sb_bytes + (ulong)g * 32ul))[g_word];
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                const float q = float((word >> (c * 4u)) & 0xFu);
                b_dst[c] = half(fma(q, sc, bi));
            }
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                b_dst[c] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a_row0 = sg_r * 16u;
        const uint b_row  = sg_c * 8u;
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma0, ma1, mb;
            simdgroup_load(ma0, As + a_row0 * ST + kk, ST);
            simdgroup_load(ma1, As + (a_row0 + 8u) * ST + kk, ST);
            simdgroup_load(mb,  Bs + b_row * ST + kk, ST, 0, true);
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_bias = (args.flags & 1u) != 0u;
    const bool do_gelu  = (args.flags & 2u) != 0u;
    const bool do_res   = (args.flags & 4u) != 0u;
    const bool out_f32  = (args.flags & 8u) != 0u;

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
            const uint out_n = n0 + sg_r * 16u + half_i * 8u + lr;
            const uint out_m = m0 + sg_c * 8u + lc;
            if (out_n < N && out_m < M) {
                float val = sg_c_buf[e] + (has_bias ? float(bias[out_m]) : 0.0f);
                if (do_gelu) val = asr_gelu_exact(val);
                const ulong idx = (ulong)out_n * (ulong)M + (ulong)out_m;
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

// 7. Exact FP32-accumulated LayerNorm (eps = 1e-5 for PyTorch nn.LayerNorm)
//    Grid: (N, 1, 1), TG: (256, 1, 1)
struct AsrLnArgs {
    uint N;
    uint D;
    float eps;
    uint _pad;
};

kernel void asr_layernorm_f16(
    device const half*  x    [[buffer(0)]],
    device const half*  w    [[buffer(1)]],
    device const half*  b    [[buffer(2)]],
    device half*        y    [[buffer(3)]],
    constant AsrLnArgs& args [[buffer(4)]],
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
        yr[i] = half((float(xr[i]) - mean) * inv * float(w[i]) + float(b[i]));
    }
}

// 8. Windowed Bidirectional Online-Softmax Flash SDPA operating directly on [N, NH * HD] Q/K/V!
//    Eliminates separate transpose kernel! Supports HD <= 128 (Qwen3-ASR 0.6B & 1.7B both use HD=64).
//    Q, K, V: [N, NH * HD] half -> Out: [N, NH * HD] half
//    win_bounds[t] = uint2(s_start, s_end) from cu_seqlens.
//    Grid: (ceil(N / 8), NH, 1), TG: (256, 1, 1)
struct AsrAttnArgs {
    uint N;
    uint NH;
    uint HD;
    float scale;
};

kernel void asr_sdpa_window_f16(
    device const half*    Q          [[buffer(0)]],
    device const half*    K          [[buffer(1)]],
    device const half*    V          [[buffer(2)]],
    device half*          Out        [[buffer(3)]],
    constant AsrAttnArgs& args       [[buffer(4)]],
    device const uint2*   win_bounds [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint t = tgid.x * 8u + sg;
    const uint h = tgid.y;
    const uint N = args.N;
    const uint HD = args.HD;
    const ulong D = (ulong)args.NH * (ulong)HD;
    if (t >= N || h >= args.NH) return;

    const uint2 wb = win_bounds[t];
    const uint s0 = wb.x;
    const uint s1 = min(wb.y, N);
    const ulong h_off = (ulong)h * (ulong)HD;
    device const half* q_ptr = Q + (ulong)t * D + h_off;

    float qv0 = (lane < HD)        ? float(q_ptr[lane])        : 0.0f;
    float qv1 = (lane + 32u < HD)  ? float(q_ptr[lane + 32u])  : 0.0f;
    float qv2 = (lane + 64u < HD)  ? float(q_ptr[lane + 64u])  : 0.0f;
    float qv3 = (lane + 96u < HD)  ? float(q_ptr[lane + 96u])  : 0.0f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint s = s0; s < s1; ++s) {
        device const half* k_ptr = K + (ulong)s * D + h_off;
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

        device const half* v_ptr = V + (ulong)s * D + h_off;
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        if (lane < HD)       o0 += p * float(v_ptr[lane]);
        if (lane + 32u < HD) o1 += p * float(v_ptr[lane + 32u]);
        if (lane + 64u < HD) o2 += p * float(v_ptr[lane + 64u]);
        if (lane + 96u < HD) o3 += p * float(v_ptr[lane + 96u]);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half* dst = Out + (ulong)t * D + h_off;
    if (lane < HD)       dst[lane]       = half(o0 * inv_l);
    if (lane + 32u < HD) dst[lane + 32u] = half(o1 * inv_l);
    if (lane + 64u < HD) dst[lane + 64u] = half(o2 * inv_l);
    if (lane + 96u < HD) dst[lane + 96u] = half(o3 * inv_l);
}
