// Sinter Native CUDA DFlash2 Block-Diffusion Speculative Drafter (NVRTC runtime-compiled)
// Target-compatible with RadixArk/Qwen4-35B-A3B-Dflash2:
//   - 5-layer causal sliding-window GQA (W=2048, HQ=16, HKV=2, HD=128)
//   - 2-tap grouped dynamic convolutions (attention_conv + mlp_conv, G=16)
//   - Q8 packed linear projections (68 B / 64 weights, ~284 MB total)
//   - Zero-copy reuse of target Qwen4 Q4 embed_tokens & lm_head
//   - Fused GPU Top-16 LM head + Rank-256 Bilinear Candidate Selector

#include <cuda_fp16.h>

__device__ __forceinline__ float df_bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float df_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float df_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffU, v, 16);
    v += __shfl_xor_sync(0xffffffffU, v, 8);
    v += __shfl_xor_sync(0xffffffffU, v, 4);
    v += __shfl_xor_sync(0xffffffffU, v, 2);
    v += __shfl_xor_sync(0xffffffffU, v, 1);
    return v;
}

struct DfDraftDynArgs {
    unsigned int anchor_tok;
    unsigned int mask_tok;
    unsigned int pos0;
    unsigned int base_vocab;
    unsigned int supp_count;
};

extern "C" {

// ============================================================================
// 1. Gather block embeddings from target Qwen4 Q4 embed_tokens (B <= 8, H = 2048)
//    Grid: (B, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_embed_gather(
    const unsigned int* __restrict__ w_u4,
    const unsigned int* __restrict__ sb_bf16,
    float* __restrict__ out_x, // [B, H]
    const DfDraftDynArgs* __restrict__ dyn,
    unsigned int b_count,
    unsigned int hidden_size
) {
    const unsigned int b = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    if (b >= b_count) return;

    const unsigned long long tok = (unsigned long long)((b == 0U) ? dyn->anchor_tok : dyn->mask_tok);
    const unsigned int words_per_row = hidden_size >> 3; // H / 8
    const unsigned int groups_per_row = hidden_size >> 6; // H / 64
    const unsigned long long obase = (unsigned long long)b * hidden_size;

    for (unsigned int widx = tid; widx < words_per_row; widx += blockDim.x) {
        const unsigned int g = widx >> 3;
        const unsigned int sb = sb_bf16[tok * groups_per_row + g];
        const float sv = df_bf16_to_f32((unsigned short)(sb & 0xffffU));
        const float bv = df_bf16_to_f32((unsigned short)(sb >> 16));
        const unsigned int word = w_u4[tok * words_per_row + widx];
        const unsigned int base_c = widx * 8U;
        #pragma unroll
        for (unsigned int i = 0; i < 8U; ++i) {
            out_x[obase + base_c + i] = fmaf((float)((word >> (i * 4U)) & 0xFU), sv, bv);
        }
    }
}

// ============================================================================
// 2. RMSNorm (standard w, NO +1!) -> writes f32 y_f32 + half y_half
//    Grid: (B, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_rmsnorm_batch(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y_f32,
    half* __restrict__ y_half,
    unsigned int b_count,
    unsigned int hidden_size,
    unsigned int src_row_off,
    float eps
) {
    __shared__ float s_red[8];
    const unsigned int b = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    if (b >= b_count) return;

    const float* xrow = x + (unsigned long long)(b + src_row_off) * hidden_size;
    float* yrow_f = y_f32 + (unsigned long long)b * hidden_size;
    half* yrow_h = y_half + (unsigned long long)b * hidden_size;

    float sq = 0.0f;
    for (unsigned int c = tid; c < hidden_size; c += 256U) {
        float v = xrow[c];
        sq = fmaf(v, v, sq);
    }
    sq = df_warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = df_warp_sum((lane < 8U) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    for (unsigned int c = tid; c < hidden_size; c += 256U) {
        float nv = xrow[c] * inv_rms * w[c];
        yrow_f[c] = nv;
        yrow_h[c] = __float2half(nv);
    }
}

// ============================================================================
// 3. Convert f32 [B, K] -> half [B, K]
//    Grid: (ceil(K / 256), B, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_f32_to_half(
    const float* __restrict__ x,
    half* __restrict__ x_half,
    unsigned int b_count,
    unsigned int k_dim
) {
    const unsigned int b = blockIdx.y;
    const unsigned int c = blockIdx.x * 256U + threadIdx.x;
    if (b >= b_count || c >= k_dim) return;
    unsigned long long idx = (unsigned long long)b * k_dim + c;
    x_half[idx] = __float2half(x[idx]);
}

// ============================================================================
// 4. Coalesced Q8 GEMM (8 rows/block, 1 warp/row, B-tiles of 8, K-step = 256)
//    Weight row layout: [n_groups * u32(scale_bf16 | bias_bf16<<16)][K * u8]
//    Grid: ((M + 7) / 8, (B + 7) / 8, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_q8_gemm(
    const unsigned char* __restrict__ w_packed,
    const half* __restrict__ x_half, // [B, K]
    void* __restrict__ out_buf,      // [B, M] (float or half)
    unsigned int m_dim,
    unsigned int k_dim,
    unsigned int b_count,
    unsigned int out_is_half
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int gn = blockIdx.x * 8U + warp;
    const unsigned int b0 = blockIdx.y * 8U;
    if (b0 >= b_count) return;
    const unsigned int nb = (b_count - b0 < 8U) ? (b_count - b0) : 8U;

    const unsigned int n_groups = k_dim >> 6;
    const unsigned long long sb_bytes = (unsigned long long)n_groups * 4ULL;
    const unsigned long long row_bytes = (unsigned long long)n_groups * 68ULL;

    __shared__ float s_x[8][8][32];

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const unsigned char* row_p = (gn < m_dim) ? (w_packed + (unsigned long long)gn * row_bytes) : nullptr;
    const unsigned int gl = lane >> 3; // 0..3 group within 256-K tile

    for (unsigned int k0 = 0; k0 < k_dim; k0 += 256U) {
        // Load X tile [nb, 256] into shared memory (128-bit uint4 coalesced + 0-way bank conflict!)
        if (warp < nb) {
            const uint4 hv = __ldg(reinterpret_cast<const uint4*>(
                x_half + (unsigned long long)(b0 + warp) * k_dim + k0 + lane * 8U
            ));
            float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
            float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
            float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&hv.z));
            float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&hv.w));
            s_x[warp][0][lane] = h0.x; s_x[warp][1][lane] = h0.y;
            s_x[warp][2][lane] = h1.x; s_x[warp][3][lane] = h1.y;
            s_x[warp][4][lane] = h2.x; s_x[warp][5][lane] = h2.y;
            s_x[warp][6][lane] = h3.x; s_x[warp][7][lane] = h3.y;
        }
        __syncthreads();

        if (row_p != nullptr) {
            float sc = 0.0f, bi = 0.0f;
            if (lane < 4U) {
                unsigned int sb = reinterpret_cast<const unsigned int*>(row_p)[(k0 >> 6) + lane];
                sc = df_bf16_to_f32((unsigned short)(sb & 0xffffU));
                bi = df_bf16_to_f32((unsigned short)(sb >> 16));
            }
            sc = __shfl_sync(0xffffffffU, sc, gl);
            bi = __shfl_sync(0xffffffffU, bi, gl);

            const unsigned int* qp32 = reinterpret_cast<const unsigned int*>(row_p + sb_bytes + k0 + lane * 8U);
            unsigned int q0 = qp32[0];
            unsigned int q1 = qp32[1];
            float w0 = fmaf((float)(q0 & 0xffU), sc, bi);
            float w1 = fmaf((float)((q0 >> 8) & 0xffU), sc, bi);
            float w2 = fmaf((float)((q0 >> 16) & 0xffU), sc, bi);
            float w3 = fmaf((float)((q0 >> 24) & 0xffU), sc, bi);
            float w4 = fmaf((float)(q1 & 0xffU), sc, bi);
            float w5 = fmaf((float)((q1 >> 8) & 0xffU), sc, bi);
            float w6 = fmaf((float)((q1 >> 16) & 0xffU), sc, bi);
            float w7 = fmaf((float)((q1 >> 24) & 0xffU), sc, bi);

            #pragma unroll
            for (unsigned int bi_idx = 0; bi_idx < 8U; ++bi_idx) {
                if (bi_idx < nb) {
                    float a = acc[bi_idx];
                    a = fmaf(w0, s_x[bi_idx][0][lane], a);
                    a = fmaf(w1, s_x[bi_idx][1][lane], a);
                    a = fmaf(w2, s_x[bi_idx][2][lane], a);
                    a = fmaf(w3, s_x[bi_idx][3][lane], a);
                    a = fmaf(w4, s_x[bi_idx][4][lane], a);
                    a = fmaf(w5, s_x[bi_idx][5][lane], a);
                    a = fmaf(w6, s_x[bi_idx][6][lane], a);
                    a = fmaf(w7, s_x[bi_idx][7][lane], a);
                    acc[bi_idx] = a;
                }
            }
        }
        __syncthreads();
    }

    if (gn < m_dim) {
        #pragma unroll
        for (unsigned int bi_idx = 0; bi_idx < 8U; ++bi_idx) {
            if (bi_idx < nb) {
                float val = df_warp_sum(acc[bi_idx]);
                if (lane == 0) {
                    unsigned long long ob = (unsigned long long)(b0 + bi_idx) * m_dim + gn;
                    if (out_is_half != 0U) {
                        reinterpret_cast<half*>(out_buf)[ob] = __float2half(val);
                    } else {
                        reinterpret_cast<float*>(out_buf)[ob] = val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5. Fused Q8 Gate + Up + SwiGLU (8 rows/block, B <= 8)
//    Grid: ((M + 7) / 8, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_q8_swiglu(
    const unsigned char* __restrict__ gate_p,
    const unsigned char* __restrict__ up_p,
    const half* __restrict__ x_half, // [B, K]
    half* __restrict__ inter_h,      // [B, M]
    unsigned int m_dim,
    unsigned int k_dim,
    unsigned int b_count
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int gn = blockIdx.x * 8U + warp;
    const unsigned int nb = (b_count < 8U) ? b_count : 8U;

    const unsigned int n_groups = k_dim >> 6;
    const unsigned long long sb_bytes = (unsigned long long)n_groups * 4ULL;
    const unsigned long long row_bytes = (unsigned long long)n_groups * 68ULL;

    __shared__ float s_x[8][8][32];

    float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const unsigned char* pg = (gn < m_dim) ? (gate_p + (unsigned long long)gn * row_bytes) : nullptr;
    const unsigned char* pu = (gn < m_dim) ? (up_p + (unsigned long long)gn * row_bytes) : nullptr;
    const unsigned int gl = lane >> 3;

    for (unsigned int k0 = 0; k0 < k_dim; k0 += 256U) {
        if (warp < nb) {
            const uint4 hv = __ldg(reinterpret_cast<const uint4*>(
                x_half + (unsigned long long)warp * k_dim + k0 + lane * 8U
            ));
            float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
            float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
            float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&hv.z));
            float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&hv.w));
            s_x[warp][0][lane] = h0.x; s_x[warp][1][lane] = h0.y;
            s_x[warp][2][lane] = h1.x; s_x[warp][3][lane] = h1.y;
            s_x[warp][4][lane] = h2.x; s_x[warp][5][lane] = h2.y;
            s_x[warp][6][lane] = h3.x; s_x[warp][7][lane] = h3.y;
        }
        __syncthreads();

        if (pg != nullptr) {
            float gsc = 0.0f, gbi = 0.0f, usc = 0.0f, ubi = 0.0f;
            if (lane < 4U) {
                unsigned int gsb = reinterpret_cast<const unsigned int*>(pg)[(k0 >> 6) + lane];
                unsigned int usb = reinterpret_cast<const unsigned int*>(pu)[(k0 >> 6) + lane];
                gsc = df_bf16_to_f32((unsigned short)(gsb & 0xffffU));
                gbi = df_bf16_to_f32((unsigned short)(gsb >> 16));
                usc = df_bf16_to_f32((unsigned short)(usb & 0xffffU));
                ubi = df_bf16_to_f32((unsigned short)(usb >> 16));
            }
            gsc = __shfl_sync(0xffffffffU, gsc, gl);
            gbi = __shfl_sync(0xffffffffU, gbi, gl);
            usc = __shfl_sync(0xffffffffU, usc, gl);
            ubi = __shfl_sync(0xffffffffU, ubi, gl);

            const unsigned int* qg32 = reinterpret_cast<const unsigned int*>(pg + sb_bytes + k0 + lane * 8U);
            const unsigned int* qu32 = reinterpret_cast<const unsigned int*>(pu + sb_bytes + k0 + lane * 8U);
            unsigned int g0 = qg32[0], g1 = qg32[1];
            unsigned int u0 = qu32[0], u1 = qu32[1];

            float wg0 = fmaf((float)(g0 & 0xffU), gsc, gbi);
            float wg1 = fmaf((float)((g0 >> 8) & 0xffU), gsc, gbi);
            float wg2 = fmaf((float)((g0 >> 16) & 0xffU), gsc, gbi);
            float wg3 = fmaf((float)((g0 >> 24) & 0xffU), gsc, gbi);
            float wg4 = fmaf((float)(g1 & 0xffU), gsc, gbi);
            float wg5 = fmaf((float)((g1 >> 8) & 0xffU), gsc, gbi);
            float wg6 = fmaf((float)((g1 >> 16) & 0xffU), gsc, gbi);
            float wg7 = fmaf((float)((g1 >> 24) & 0xffU), gsc, gbi);

            float wu0 = fmaf((float)(u0 & 0xffU), usc, ubi);
            float wu1 = fmaf((float)((u0 >> 8) & 0xffU), usc, ubi);
            float wu2 = fmaf((float)((u0 >> 16) & 0xffU), usc, ubi);
            float wu3 = fmaf((float)((u0 >> 24) & 0xffU), usc, ubi);
            float wu4 = fmaf((float)(u1 & 0xffU), usc, ubi);
            float wu5 = fmaf((float)((u1 >> 8) & 0xffU), usc, ubi);
            float wu6 = fmaf((float)((u1 >> 16) & 0xffU), usc, ubi);
            float wu7 = fmaf((float)((u1 >> 24) & 0xffU), usc, ubi);

            #pragma unroll
            for (unsigned int bi_idx = 0; bi_idx < 8U; ++bi_idx) {
                if (bi_idx < nb) {
                    float ag = acc_g[bi_idx], au = acc_u[bi_idx];
                    float x0 = s_x[bi_idx][0][lane], x1 = s_x[bi_idx][1][lane], x2 = s_x[bi_idx][2][lane], x3 = s_x[bi_idx][3][lane];
                    float x4 = s_x[bi_idx][4][lane], x5 = s_x[bi_idx][5][lane], x6 = s_x[bi_idx][6][lane], x7 = s_x[bi_idx][7][lane];
                    ag = fmaf(wg0, x0, ag); au = fmaf(wu0, x0, au);
                    ag = fmaf(wg1, x1, ag); au = fmaf(wu1, x1, au);
                    ag = fmaf(wg2, x2, ag); au = fmaf(wu2, x2, au);
                    ag = fmaf(wg3, x3, ag); au = fmaf(wu3, x3, au);
                    ag = fmaf(wg4, x4, ag); au = fmaf(wu4, x4, au);
                    ag = fmaf(wg5, x5, ag); au = fmaf(wu5, x5, au);
                    ag = fmaf(wg6, x6, ag); au = fmaf(wu6, x6, au);
                    ag = fmaf(wg7, x7, ag); au = fmaf(wu7, x7, au);
                    acc_g[bi_idx] = ag; acc_u[bi_idx] = au;
                }
            }
        }
        __syncthreads();
    }

    if (gn < m_dim) {
        #pragma unroll
        for (unsigned int bi_idx = 0; bi_idx < 8U; ++bi_idx) {
            if (bi_idx < nb) {
                float gv = df_warp_sum(acc_g[bi_idx]);
                float uv = df_warp_sum(acc_u[bi_idx]);
                if (lane == 0) {
                    inter_h[(unsigned long long)bi_idx * m_dim + gn] = __float2half(df_silu(gv) * uv);
                }
            }
        }
    }
}

// ============================================================================
// 6. 2-Tap Grouped Dynamic Convolution (Pre + Post with Residual)
//    Grid (pre):  (ceil(N / 256), B, 1), Block: (256, 1, 1)
//    Grid (post): (ceil(N / 256), B, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_conv2_pre(
    const float* __restrict__ xn,     // [B, N]
    const float* __restrict__ base_k, // [4, N]
    const float* __restrict__ dyn,    // [B, 4*CG]
    half* __restrict__ bh_half,       // [B, N]
    unsigned int b_count,
    unsigned int hidden_size,
    unsigned int group_size,
    unsigned int num_groups
) {
    const unsigned int t = blockIdx.y;
    const unsigned int c = blockIdx.x * 256U + threadIdx.x;
    if (t >= b_count || c >= hidden_size) return;

    const unsigned int grp = c / group_size;
    const unsigned long long dbase = (unsigned long long)t * (4U * num_groups);
    const float w0 = base_k[c] + dyn[dbase + grp];
    float v = w0 * xn[(unsigned long long)t * hidden_size + c];
    if (t > 0U) {
        const float w1 = base_k[(unsigned long long)hidden_size + c] + dyn[dbase + num_groups + grp];
        v = fmaf(w1, xn[(unsigned long long)(t - 1U) * hidden_size + c], v);
    }
    bh_half[(unsigned long long)t * hidden_size + c] = __float2half(v);
}

__global__ void df2_conv2_post_add(
    float* __restrict__ x,            // [B, N] in-place residual add
    const float* __restrict__ y_out,  // [B, N]
    const float* __restrict__ base_k, // [4, N]
    const float* __restrict__ dyn,    // [B, 4*CG]
    unsigned int b_count,
    unsigned int hidden_size,
    unsigned int group_size,
    unsigned int num_groups
) {
    const unsigned int t = blockIdx.y;
    const unsigned int c = blockIdx.x * 256U + threadIdx.x;
    if (t >= b_count || c >= hidden_size) return;

    const unsigned int grp = c / group_size;
    const unsigned long long dbase = (unsigned long long)t * (4U * num_groups);
    const float w0 = base_k[2ULL * hidden_size + c] + dyn[dbase + 2U * num_groups + grp];
    float v = w0 * y_out[(unsigned long long)t * hidden_size + c];
    if (t > 0U) {
        const float w1 = base_k[3ULL * hidden_size + c] + dyn[dbase + 3U * num_groups + grp];
        v = fmaf(w1, y_out[(unsigned long long)(t - 1U) * hidden_size + c], v);
    }
    x[(unsigned long long)t * hidden_size + c] += v;
}

// ============================================================================
// 7. Commit K/V Norm + NeoX RoPE(128, theta=1e7) -> Sliding-Window FP16 Ring
//    Grid: (HKV, B, 1), Block: (128, 1, 1)
// ============================================================================
__global__ void df2_commit_kv_rope(
    const float* __restrict__ k_in,   // [B, HKV * HD]
    const float* __restrict__ v_in,   // [B, HKV * HD]
    const float* __restrict__ k_norm, // [HD]
    half* __restrict__ k_ring,        // [HKV, window, HD]
    half* __restrict__ v_ring,        // [HKV, window, HD]
    unsigned int b_count,
    unsigned int pos0,
    unsigned int window,
    unsigned int hkv,
    unsigned int hd,
    float eps,
    float rope_theta
) {
    __shared__ float s_red[4];
    __shared__ float sf[128];
    const unsigned int h = blockIdx.x;
    const unsigned int b = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    if (h >= hkv || b >= b_count || tid >= hd) return;

    const unsigned int half_d = hd >> 1;
    const unsigned long long in_off = (unsigned long long)b * (hkv * hd) + (unsigned long long)h * hd + tid;
    float kv = k_in[in_off];
    float sq = df_warp_sum(kv * kv);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = df_warp_sum((lane < 4U) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)hd + eps);
    }
    __syncthreads();
    sf[tid] = kv * s_red[0] * k_norm[tid];
    __syncthreads();

    const unsigned int pos = pos0 + b;
    const unsigned int slot = pos % window;
    float out_k;
    if (tid < half_d) {
        float inv_f = powf(rope_theta, -(float)(2U * tid) / (float)hd);
        float ang = (float)pos * inv_f;
        out_k = sf[tid] * cosf(ang) - sf[tid + half_d] * sinf(ang);
    } else {
        unsigned int idx = tid - half_d;
        float inv_f = powf(rope_theta, -(float)(2U * idx) / (float)hd);
        float ang = (float)pos * inv_f;
        out_k = sf[tid] * cosf(ang) + sf[idx] * sinf(ang);
    }
    const unsigned long long roff = ((unsigned long long)h * window + slot) * hd + tid;
    k_ring[roff] = __float2half(out_k);
    v_ring[roff] = __float2half(v_in[in_off]);
}

// ============================================================================
// 8. Draft Q/K Norm + NeoX RoPE(128) -> q_rope[B, HQ*HD] + k_blk/v_blk[HKV, B, HD]
//    Grid: (HQ + HKV, B, 1), Block: (128, 1, 1)
// ============================================================================
__global__ void df2_draft_qk_rope(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    half* __restrict__ k_blk,
    half* __restrict__ v_blk,
    const DfDraftDynArgs* __restrict__ dyn,
    unsigned int b_count,
    unsigned int hq,
    unsigned int hkv,
    unsigned int hd,
    float eps,
    float rope_theta
) {
    __shared__ float s_red[4];
    __shared__ float sf[128];
    const unsigned int b = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    if (b >= b_count || tid >= hd) return;

    const bool is_q = (blockIdx.x < hq);
    const unsigned int h = is_q ? blockIdx.x : (blockIdx.x - hq);
    const unsigned long long in_off = is_q
        ? ((unsigned long long)b * (hq * hd) + (unsigned long long)h * hd + tid)
        : ((unsigned long long)b * (hkv * hd) + (unsigned long long)h * hd + tid);
    float val = is_q ? q_in[in_off] : k_in[in_off];
    float sq = df_warp_sum(val * val);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = df_warp_sum((lane < 4U) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)hd + eps);
    }
    __syncthreads();
    sf[tid] = val * s_red[0] * (is_q ? q_norm[tid] : k_norm[tid]);
    __syncthreads();

    const unsigned int pos = dyn->pos0 + b;
    const unsigned int half_d = hd >> 1;
    float ov;
    if (tid < half_d) {
        float inv_f = powf(rope_theta, -(float)(2U * tid) / (float)hd);
        float ang = (float)pos * inv_f;
        ov = sf[tid] * cosf(ang) - sf[tid + half_d] * sinf(ang);
    } else {
        unsigned int idx = tid - half_d;
        float inv_f = powf(rope_theta, -(float)(2U * idx) / (float)hd);
        float ang = (float)pos * inv_f;
        ov = sf[tid] * cosf(ang) + sf[idx] * sinf(ang);
    }
    if (is_q) {
        q_out[in_off] = ov;
    } else {
        const unsigned long long boff = ((unsigned long long)h * b_count + b) * hd + tid;
        k_blk[boff] = __float2half(ov);
        v_blk[boff] = __float2half(v_in[in_off]);
    }
}

// ============================================================================
// 9. Causal Sliding-Window GQA Attention (HQ=16, HKV=2, HD=128, W=2048)
//    Grid: (HQ, B, 1), Block: (256, 1, 1) (8 warps x 32 lanes, float4 = 128 dims!)
// ============================================================================
__global__ void df2_causal_sw_gqa(
    const float* __restrict__ q_rope, // [B, HQ * HD]
    const half* __restrict__ k_ring,  // [HKV, window, HD]
    const half* __restrict__ v_ring,  // [HKV, window, HD]
    const half* __restrict__ k_blk,   // [HKV, B, HD]
    const half* __restrict__ v_blk,   // [HKV, B, HD]
    half* __restrict__ attn_out,      // [B, HQ * HD]
    const DfDraftDynArgs* __restrict__ dyn,
    unsigned int b_count,
    unsigned int window,
    unsigned int hq_n,
    unsigned int hkv_n,
    unsigned int hd
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * 128];

    const unsigned int hq = blockIdx.x;
    const unsigned int b = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    if (hq >= hq_n || b >= b_count) return;

    const unsigned int pos0 = dyn->pos0;

    const unsigned int hkv = hq / (hq_n / hkv_n);
    const float scale = rsqrtf((float)hd);
    const unsigned int t_end = pos0 + b;
    const unsigned int t_start = (t_end + 1U > window) ? (t_end + 1U - window) : 0U;

    const float4 q4 = reinterpret_cast<const float4*>(q_rope + (unsigned long long)b * (hq_n * hd) + (unsigned long long)hq * hd)[lane];

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

    const unsigned long long ring_h = (unsigned long long)hkv * window * hd;
    const unsigned long long blk_h  = (unsigned long long)hkv * b_count * hd;

    for (unsigned int t = t_start + warp; t <= t_end; t += 8U) {
        const half* kp;
        const half* vp;
        if (t < pos0) {
            const unsigned int slot = t % window;
            const unsigned long long off = ring_h + (unsigned long long)slot * hd + lane * 4U;
            kp = k_ring + off;
            vp = v_ring + off;
        } else {
            const unsigned int bi = t - pos0;
            const unsigned long long off = blk_h + (unsigned long long)bi * hd + lane * 4U;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        uint2 kv = __ldg(reinterpret_cast<const uint2*>(kp));
        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
        float score = df_warp_sum(q4.x * k0.x + q4.y * k0.y + q4.z * k1.x + q4.w * k1.y) * scale;

        float m_new = fmaxf(m_loc, score);
        float alpha = (l_loc == 0.0f) ? 0.0f : expf(m_loc - m_new);
        float p = expf(score - m_new);
        l_loc = l_loc * alpha + p;

        uint2 vv = __ldg(reinterpret_cast<const uint2*>(vp));
        float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
        a0 = fmaf(p, v0.x, a0 * alpha);
        a1 = fmaf(p, v0.y, a1 * alpha);
        a2 = fmaf(p, v1.x, a2 * alpha);
        a3 = fmaf(p, v1.y, a3 * alpha);
        m_loc = m_new;
    }

    if (lane == 0) { s_m[warp] = m_loc; s_l[warp] = l_loc; }
    float* dst = s_acc + warp * 128U + lane * 4U;
    dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
    __syncthreads();

    if (tid < 128U) {
        float mg = -1e30f;
        #pragma unroll
        for (unsigned int s = 0; s < 8U; ++s) {
            if (s_l[s] > 0.0f) mg = fmaxf(mg, s_m[s]);
        }
        float lg = 0.0f, vs = 0.0f;
        #pragma unroll
        for (unsigned int s = 0; s < 8U; ++s) {
            if (s_l[s] > 0.0f) {
                float w = expf(s_m[s] - mg);
                lg += s_l[s] * w;
                vs += s_acc[s * 128U + tid] * w;
            }
        }
        attn_out[(unsigned long long)b * (hq_n * hd) + (unsigned long long)hq * hd + tid] =
            __float2half((lg > 0.0f) ? (vs / lg) : 0.0f);
    }
}

// ============================================================================
// 10. Candidate Selector Hidden Projection: g[D1, R] = hd[D1, K] @ W_fp16^T
//     Grid: ((R + 7) / 8, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_hidden_proj_fp16(
    const half* __restrict__ w_fp16,  // [R, K]
    const half* __restrict__ hd_half, // [D1, K]
    float* __restrict__ g_out,        // [D1, R]
    unsigned int d1,
    unsigned int r_dim,
    unsigned int k_dim
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int row = blockIdx.x * 8U + warp;
    if (row >= r_dim) return;

    const half* wp = w_fp16 + (unsigned long long)row * k_dim;
    float acc[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const unsigned int k4 = k_dim >> 2;
    for (unsigned int j = lane; j < k4; j += 32U) {
        uint2 wv = __ldg(reinterpret_cast<const uint2*>(wp + j * 4U));
        float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
        float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
        #pragma unroll
        for (unsigned int d = 0; d < 7U; ++d) {
            if (d < d1) {
                uint2 xv = __ldg(reinterpret_cast<const uint2*>(hd_half + (unsigned long long)d * k_dim + j * 4U));
                float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                acc[d] += (w0.x * x0.x + w0.y * x0.y) + (w1.x * x1.x + w1.y * x1.y);
            }
        }
    }
    #pragma unroll
    for (unsigned int d = 0; d < 7U; ++d) {
        if (d < d1) {
            float res = df_warp_sum(acc[d]);
            if (lane == 0) g_out[(unsigned long long)d * r_dim + row] = res;
        }
    }
}

// ============================================================================
// 11. Fused Target Q4 LM Head + Per-Block Exact Top-16 for D1 <= 7 Draft Rows!
//     Grid: (256, 1, 1), Block: (256, 1, 1)
// ============================================================================
__device__ __forceinline__ void df2_insert_top16(
    float val, unsigned int id,
    float* tv, unsigned int* ti,
    float& min_v, unsigned int& min_p
) {
    if (val > min_v) {
        tv[min_p] = val;
        ti[min_p] = id;
        float nv = tv[0];
        unsigned int np = 0U;
        #pragma unroll
        for (unsigned int k = 1U; k < 16U; ++k) {
            if (tv[k] < nv) { nv = tv[k]; np = k; }
        }
        min_v = nv;
        min_p = np;
    }
}

__global__ void df2_lm_head_top16(
    const unsigned int* __restrict__ w_u4,    // [V, K/8]
    const unsigned int* __restrict__ sb_bf16, // [V, K/64]
    const half* __restrict__ x_half,          // [D1, K]
    const unsigned int* __restrict__ supp_ids,// [supp_count]
    float* __restrict__ part_val,             // [D1, 256, 16]
    unsigned int* __restrict__ part_idx,      // [D1, 256, 16]
    const DfDraftDynArgs* __restrict__ dyn,
    unsigned int d1,
    unsigned int k_dim
) {
    __shared__ float s_x[7][8][32];
    __shared__ float s_sc[7][8];
    __shared__ unsigned int s_ids[8];
    __shared__ float s_tv[7 * 16];
    __shared__ unsigned int s_ti[7 * 16];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    const unsigned int base_vocab = dyn->base_vocab;
    const unsigned int supp_count = dyn->supp_count;
    const unsigned int total_n = base_vocab + supp_count;
    const unsigned int words_per_row = k_dim >> 3;
    const unsigned int groups_per_row = k_dim >> 6;
    const unsigned int gl = lane >> 3;

    if (tid < 7U * 16U) {
        s_tv[tid] = -1e30f;
        s_ti[tid] = 0U;
    }
    __syncthreads();

    float min_v = -1e30f;
    unsigned int min_p = 0U;
    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);

    for (unsigned int n_base = blockIdx.x * 8U; n_base < total_n; n_base += gridDim.x * 8U) {
        const unsigned int gn = n_base + warp;
        unsigned int real_id = 0U;
        if (gn < base_vocab) {
            real_id = gn;
        } else if (gn < total_n) {
            real_id = supp_ids[gn - base_vocab];
        }
        if (lane == 0) s_ids[warp] = real_id;

        float acc[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const unsigned int* w_row = (gn < total_n) ? (w_u4 + (unsigned long long)real_id * words_per_row) : nullptr;
        const unsigned int* sb_row = (gn < total_n) ? (sb_bf16 + (unsigned long long)real_id * groups_per_row) : nullptr;

        for (unsigned int k0 = 0; k0 < k_dim; k0 += 256U) {
            if (warp < d1) {
                const uint4 hv = __ldg(reinterpret_cast<const uint4*>(
                    x_half + (unsigned long long)warp * k_dim + k0 + lane * 8U
                ));
                float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
                float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
                float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&hv.z));
                float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&hv.w));
                s_x[warp][0][lane] = h0.x; s_x[warp][1][lane] = h0.y;
                s_x[warp][2][lane] = h1.x; s_x[warp][3][lane] = h1.y;
                s_x[warp][4][lane] = h2.x; s_x[warp][5][lane] = h2.y;
                s_x[warp][6][lane] = h3.x; s_x[warp][7][lane] = h3.y;
            }
            __syncthreads();

            if (w_row != nullptr) {
                float sc = 0.0f, bi = 0.0f;
                if (lane < 4U) {
                    unsigned int sb = __ldg(&sb_row[(k0 >> 6) + lane]);
                    sc = df_bf16_to_f32((unsigned short)(sb & 0xffffU));
                    bi = df_bf16_to_f32((unsigned short)(sb >> 16));
                }
                sc = __shfl_sync(0xffffffffU, sc, gl);
                bi = __shfl_sync(0xffffffffU, bi, gl);
                unsigned int word = __ldg(&w_row[(k0 >> 3) + lane]);
                unsigned int q0b = (word & 0x000F000FU) | 0x64006400U;
                unsigned int q1b = ((word >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2b = ((word >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3b = ((word >> 12) & 0x000F000FU) | 0x64006400U;
                float2 d0 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q0b), magic));
                float2 d1v = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q1b), magic));
                float2 d2 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q2b), magic));
                float2 d3 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q3b), magic));
                float w0 = fmaf(d0.x, sc, bi), w1 = fmaf(d1v.x, sc, bi), w2 = fmaf(d2.x, sc, bi), w3 = fmaf(d3.x, sc, bi);
                float w4 = fmaf(d0.y, sc, bi), w5 = fmaf(d1v.y, sc, bi), w6 = fmaf(d2.y, sc, bi), w7 = fmaf(d3.y, sc, bi);
                #pragma unroll
                for (unsigned int d = 0; d < 7U; ++d) {
                    if (d < d1) {
                        float a = acc[d];
                        a = fmaf(w0, s_x[d][0][lane], a); a = fmaf(w1, s_x[d][1][lane], a);
                        a = fmaf(w2, s_x[d][2][lane], a); a = fmaf(w3, s_x[d][3][lane], a);
                        a = fmaf(w4, s_x[d][4][lane], a); a = fmaf(w5, s_x[d][5][lane], a);
                        a = fmaf(w6, s_x[d][6][lane], a); a = fmaf(w7, s_x[d][7][lane], a);
                        acc[d] = a;
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (unsigned int d = 0; d < 7U; ++d) {
            if (d < d1) {
                float val = df_warp_sum(acc[d]);
                if (lane == 0) s_sc[d][warp] = val;
            }
        }
        __syncthreads();

        if (tid < d1) {
            const unsigned int d = tid;
            const unsigned int base = d * 16U;
            #pragma unroll
            for (unsigned int lc = 0; lc < 8U; ++lc) {
                if (n_base + lc < total_n) {
                    df2_insert_top16(s_sc[d][lc], s_ids[lc], s_tv + base, s_ti + base, min_v, min_p);
                }
            }
        }
        __syncthreads();
    }

    if (tid < d1 * 16U) {
        const unsigned int d = tid >> 4;
        const unsigned int k = tid & 15U;
        const unsigned long long obase = ((unsigned long long)d * gridDim.x + blockIdx.x) * 16ULL;
        part_val[obase + k] = s_tv[tid];
        part_idx[obase + k] = s_ti[tid];
    }
}

// ============================================================================
// 11b. Tensor Core m16n8k16 Coalesced-128B Target Q4 LM Head + Per-Block Top-16
//      Grid: (256, 1, 1), Block: (64, 1, 1) — 2 warps (32 vocab rows/iter), ~10.4 KB smem!
//      Eliminates scalar FP32 compute bottleneck on D1 <= 7 (L4: ~0.90ms -> ~0.35ms).
// ============================================================================
__device__ __forceinline__ unsigned int df2_nib2_to_h2(
    unsigned int w, unsigned int sh, half2 magic, half2 sc, half2 bi
) {
    unsigned int n0 = (w >> sh) & 0xFU;
    unsigned int n1 = (w >> (sh + 4U)) & 0xFU;
    unsigned int pk = (0x6400U | n0) | ((0x6400U | n1) << 16);
    half2 h = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&pk), magic), sc, bi);
    return *reinterpret_cast<const unsigned int*>(&h);
}

__global__ void df2_lm_head_top16_mma(
    const unsigned int* __restrict__ w_u4_in, // [V, K/8]
    const unsigned int* __restrict__ sb_bf16, // [V, K/64]
    const half* __restrict__ x_half,          // [D1, K]
    const unsigned int* __restrict__ supp_ids,// [supp_count]
    float* __restrict__ part_val,             // [D1, 256, 16]
    unsigned int* __restrict__ part_idx,      // [D1, 256, 16]
    const DfDraftDynArgs* __restrict__ dyn,
    unsigned int d1,
    unsigned int k_dim
) {
#if __CUDA_ARCH__ >= 800
    __shared__ unsigned int s_x2[8][128];   // 4,096 B (half2 pairs)
    __shared__ uint4 s_w[2][16][8];         // 4,096 B (128B coalesced rows)
    __shared__ unsigned int s_sb[2][16][4]; //   512 B
    __shared__ float s_sc[7][32];           //   896 B
    __shared__ unsigned int s_ids[32];      //   128 B
    __shared__ float s_tv[7 * 16];          //   448 B
    __shared__ unsigned int s_ti[7 * 16];   //   448 B

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;   // 0..1
    const unsigned int lane = tid & 31;
    const unsigned int gid = lane >> 2;   // 0..7
    const unsigned int tid4 = lane & 3;   // 0..3
    const unsigned int qw = lane >> 3;    // 0..3
    const unsigned int ql = lane & 7;     // 0..7

    const unsigned int base_vocab = dyn->base_vocab;
    const unsigned int supp_count = dyn->supp_count;
    const unsigned int total_n = base_vocab + supp_count;
    const unsigned int u4_per_row = k_dim >> 5;
    const unsigned int grp_per_row = k_dim >> 6;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_u4_in);

    for (unsigned int idx = tid; idx < 7U * 16U; idx += blockDim.x) {
        s_tv[idx] = -1e30f;
        s_ti[idx] = 0U;
    }
    __syncthreads();

    float min_v = -1e30f;
    unsigned int min_p = 0U;
    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);

    for (unsigned int n_base = blockIdx.x * 32U; n_base < total_n; n_base += gridDim.x * 32U) {
        if (tid < 32U) {
            const unsigned int gn = n_base + tid;
            unsigned int rid = 0U;
            if (gn < base_vocab) {
                rid = gn;
            } else if (gn < total_n) {
                rid = supp_ids[gn - base_vocab];
            }
            s_ids[tid] = rid;
        }
        __syncthreads();

        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;

        for (unsigned int k0 = 0; k0 < k_dim; k0 += 256U) {
            const unsigned int k_step = (k_dim - k0 < 256U) ? (k_dim - k0) : 256U;
            const unsigned int n_grp = k_step >> 6;

            for (unsigned int b = warp; b < 8U; b += 2U) {
                if (b < d1 && lane * 8U < k_step) {
                    const uint4 hv = __ldg(reinterpret_cast<const uint4*>(
                        x_half + (unsigned long long)b * k_dim + k0 + lane * 8U
                    ));
                    s_x2[b][lane * 4U + 0] = hv.x;
                    s_x2[b][lane * 4U + 1] = hv.y;
                    s_x2[b][lane * 4U + 2] = hv.z;
                    s_x2[b][lane * 4U + 3] = hv.w;
                } else if (lane * 8U < k_step) {
                    s_x2[b][lane * 4U + 0] = 0U;
                    s_x2[b][lane * 4U + 1] = 0U;
                    s_x2[b][lane * 4U + 2] = 0U;
                    s_x2[b][lane * 4U + 3] = 0U;
                }
            }

            #pragma unroll
            for (unsigned int rs = 0; rs < 16U; rs += 4U) {
                const unsigned int local_r = warp * 16U + rs + qw;
                const unsigned int gn = n_base + local_r;
                if (gn < total_n && ((k0 >> 5) + ql) < u4_per_row) {
                    const unsigned int rid = s_ids[local_r];
                    s_w[warp][rs + qw][ql] = __ldg(w_u4 + (unsigned long long)rid * u4_per_row + (k0 >> 5) + ql);
                    if (ql < n_grp) {
                        s_sb[warp][rs + qw][ql] = __ldg(sb_bf16 + (unsigned long long)rid * grp_per_row + (k0 >> 6) + ql);
                    }
                } else {
                    s_w[warp][rs + qw][ql] = make_uint4(0, 0, 0, 0);
                    if (ql < 4U) s_sb[warp][rs + qw][ql] = 0U;
                }
            }
            __syncthreads();

            const unsigned int sh = tid4 * 8U;
            const unsigned int* rw0 = reinterpret_cast<const unsigned int*>(&s_w[warp][gid][0]);
            const unsigned int* rw1 = reinterpret_cast<const unsigned int*>(&s_w[warp][gid + 8U][0]);

            for (unsigned int g = 0; g < n_grp; ++g) {
                const unsigned int sb0 = s_sb[warp][gid][g];
                const unsigned int sb1 = s_sb[warp][gid + 8U][g];
                const float sc0f = df_bf16_to_f32((unsigned short)(sb0 & 0xffffU));
                const float bi0f = df_bf16_to_f32((unsigned short)(sb0 >> 16));
                const float sc1f = df_bf16_to_f32((unsigned short)(sb1 & 0xffffU));
                const float bi1f = df_bf16_to_f32((unsigned short)(sb1 >> 16));
                const half2 sc0 = __floats2half2_rn(sc0f, sc0f), bi0 = __floats2half2_rn(bi0f, bi0f);
                const half2 sc1 = __floats2half2_rn(sc1f, sc1f), bi1 = __floats2half2_rn(bi1f, bi1f);

                #pragma unroll
                for (unsigned int s = 0; s < 4U; ++s) {
                    const unsigned int w0a = rw0[g * 8U + s * 2U];
                    const unsigned int w0b = rw0[g * 8U + s * 2U + 1U];
                    const unsigned int w1a = rw1[g * 8U + s * 2U];
                    const unsigned int w1b = rw1[g * 8U + s * 2U + 1U];

                    const unsigned int a0 = df2_nib2_to_h2(w0a, sh, magic, sc0, bi0);
                    const unsigned int a1 = df2_nib2_to_h2(w1a, sh, magic, sc1, bi1);
                    const unsigned int a2 = df2_nib2_to_h2(w0b, sh, magic, sc0, bi0);
                    const unsigned int a3 = df2_nib2_to_h2(w1b, sh, magic, sc1, bi1);

                    const unsigned int k2_off = g * 32U + s * 8U;
                    const unsigned int b0 = s_x2[gid][k2_off + tid4];
                    const unsigned int b1 = s_x2[gid][k2_off + 4U + tid4];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }

        const unsigned int r0 = warp * 16U + gid;
        const unsigned int r1 = r0 + 8U;
        const unsigned int t0 = tid4 * 2U;
        const unsigned int t1 = t0 + 1U;
        if (t0 < d1) {
            s_sc[t0][r0] = c0;
            s_sc[t0][r1] = c2;
        }
        if (t1 < d1) {
            s_sc[t1][r0] = c1;
            s_sc[t1][r1] = c3;
        }
        __syncthreads();

        if (tid < d1) {
            const unsigned int d = tid;
            const unsigned int base = d * 16U;
            #pragma unroll
            for (unsigned int lc = 0; lc < 32U; ++lc) {
                if (n_base + lc < total_n) {
                    df2_insert_top16(s_sc[d][lc], s_ids[lc], s_tv + base, s_ti + base, min_v, min_p);
                }
            }
        }
        __syncthreads();
    }

    for (unsigned int idx = tid; idx < d1 * 16U; idx += blockDim.x) {
        const unsigned int d = idx >> 4;
        const unsigned int k = idx & 15U;
        const unsigned long long obase = ((unsigned long long)d * gridDim.x + blockIdx.x) * 16ULL;
        part_val[obase + k] = s_tv[idx];
        part_idx[obase + k] = s_ti[idx];
    }
#endif
}

// ============================================================================
// 12. Merge 256 * 16 = 4096 candidates per draft row into global Top-16
//     Grid: (D1, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_top16_final(
    const float* __restrict__ part_val,  // [D1, 4096]
    const unsigned int* __restrict__ part_idx,
    float* __restrict__ top16_val,       // [D1, 16]
    unsigned int* __restrict__ top16_idx // [D1, 16]
) {
    __shared__ float s_v[8];
    __shared__ unsigned int s_i[8];
    const unsigned int d = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    const unsigned long long base = (unsigned long long)d * 4096ULL;

    float lv[16];
    unsigned int li[16];
    for (unsigned int c = 0; c < 16U; ++c) {
        lv[c] = part_val[base + tid * 16U + c];
        li[c] = part_idx[base + tid * 16U + c];
    }

    for (unsigned int k = 0; k < 16U; ++k) {
        float bv = lv[0];
        unsigned int bi = li[0], bc = 0U;
        for (unsigned int c = 1U; c < 16U; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bc = c; }
        }
        float wv = bv;
        unsigned int wi = bi;
        for (unsigned int off = 16U; off > 0U; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffU, wv, off);
            unsigned int oi = __shfl_xor_sync(0xffffffffU, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8U) ? s_v[lane] : -1e30f;
            unsigned int ri = (lane < 8U) ? s_i[lane] : 0U;
            for (unsigned int off = 4U; off > 0U; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffU, rv, off);
                unsigned int oi = __shfl_xor_sync(0xffffffffU, ri, off);
                if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) {
                s_v[0] = rv;
                s_i[0] = ri;
                top16_val[d * 16U + k] = rv;
                top16_idx[d * 16U + k] = ri;
            }
        }
        __syncthreads();
        if (bi == s_i[0] && bv == s_v[0]) lv[bc] = -1e30f;
    }
}

// ============================================================================
// 13. Rank-256 Bilinear Candidate Selector (7 sequential steps in 1 block!)
//     score(c) = raw_logit(d, c) + dot(pred_cb[prev] * g[d], succ_cb[cand_id(d, c)])
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void df2_bilinear_select(
    const unsigned short* __restrict__ pred_cb, // [V, 256] BF16
    const unsigned short* __restrict__ succ_cb, // [V, 256] BF16
    const float* __restrict__ g_proj,           // [D1, 256]
    const float* __restrict__ top16_val,        // [D1, 16]
    const unsigned int* __restrict__ top16_idx, // [D1, 16]
    unsigned int* __restrict__ draft_out,       // [D1]
    float* __restrict__ draft_conf,             // [D1]
    const DfDraftDynArgs* __restrict__ dyn,
    unsigned int d1,
    unsigned int rank,
    unsigned int top_k
) {
    __shared__ float s_red[8];
    __shared__ float s_sc[16];
    __shared__ unsigned int s_prev;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    if (tid == 0) s_prev = dyn->anchor_tok;
    __syncthreads();

    for (unsigned int d = 0; d < d1; ++d) {
        const unsigned int prev = s_prev;
        float pg = (tid < rank)
            ? (df_bf16_to_f32(pred_cb[(unsigned long long)prev * rank + tid]) * g_proj[(unsigned long long)d * rank + tid])
            : 0.0f;

        float best_score = -1e30f;
        unsigned int best_cid = 0U;

        for (unsigned int c = 0; c < top_k; ++c) {
            const unsigned int cid = top16_idx[d * 16U + c];
            float prod = (tid < rank)
                ? (pg * df_bf16_to_f32(succ_cb[(unsigned long long)cid * rank + tid]))
                : 0.0f;
            float s32 = df_warp_sum(prod);
            if (lane == 0) s_red[warp] = s32;
            __syncthreads();
            if (warp == 0) {
                float dot_v = df_warp_sum((lane < 8U) ? s_red[lane] : 0.0f);
                if (lane == 0) {
                    float score = top16_val[d * 16U + c] + dot_v;
                    s_sc[c] = score;
                    if (score > best_score || (score == best_score && cid < best_cid)) {
                        best_score = score;
                        best_cid = cid;
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            float denom = 0.0f;
            for (unsigned int c = 0; c < top_k; ++c) {
                denom += expf(s_sc[c] - best_score);
            }
            draft_out[d] = best_cid;
            draft_conf[d] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            s_prev = best_cid;
        }
        __syncthreads();
    }
}

} // extern "C"
