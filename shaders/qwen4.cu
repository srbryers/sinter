// Sinter CUDA Qwen4-35B-A3B Persistent Cooperative Megakernel (NVRTC runtime-compiled).
// Full Qwen4 architecture: Hyper-Connections (HCx4) + Per-Layer Embeddings (PLE) +
// 30 Gated DeltaNet Linear-Attention Layers + 10 Full GQA/QSA Sparse-Attention Layers +
// 256-Expert Top-8 + 1 Shared MoE + Fused LM Head & Argmax inside ONE GPU launch!
//
// Weight layout for every [M, K] Q4 matrix (group_size = 64):
//   - w_u4:    [M * (K / 32)] uint4   (2 uint4 = 8 u32 = 64 nibbles per group; 128-bit coalesced)
//   - sb_bf16: [M * (K / 64)] uint32  (low 16 = scale BF16, high 16 = bias BF16 -> 2-cycle lossless unpack!)

#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <mma.h>

namespace cg = cooperative_groups;
namespace wmma = nvcuda::wmma;

struct Q4Mat {
    const uint4* w_u4;
    const unsigned int* sb_bf16;
};

struct Qwen4LayerDesc {
    unsigned int is_linear;
    unsigned int has_ple;
    unsigned int _pad0;
    unsigned int _pad1;

    // Attn Hyper-Connection
    const float* attn_hc_norm;  // [HC_DIM]
    Q4Mat attn_hc_down;         // [HC_DOWN_OUT, HC_DIM]
    Q4Mat attn_hc_up;           // [HC_DIM, HC_LR]

    // MLP Hyper-Connection
    const float* mlp_hc_norm;   // [HC_DIM]
    Q4Mat mlp_hc_down;          // [HC_DOWN_OUT, HC_DIM]
    Q4Mat mlp_hc_up;            // [HC_DIM, HC_LR]

    // Attention weights:
    //   Linear: in0=qkv[DN_QKV_DIM, H], in1=z[DN_VDIM, H], in2_f16=a[DN_NV, H], in3_f16=b[DN_NV, H], out=out_proj[H, DN_VDIM]
    //   Full:   in0=q[FA_QRAW_DIM, H], in1=k[FA_KVDIM, H], in2=v[FA_KVDIM, H], in3=idx_qk[IDX_QK_DIM, H], out=o_proj[H, FA_Q_DIM]
    Q4Mat in0;
    Q4Mat in1;
    Q4Mat in2;
    Q4Mat in3;
    const half* in2_f16;
    const half* in3_f16;
    Q4Mat out_proj;

    // Aux float pointers:
    //   Linear: aux0=conv1d_w[DN_QKV_DIM * 4], aux1=A_log[DN_NV], aux2=dt_bias[DN_NV], aux3=norm_w[DN_DV]
    //   Full:   aux0=q_norm[HEAD_DIM], aux1=k_norm[HEAD_DIM], aux2=idx_q_norm[IDX_HD], aux3=idx_k_norm[IDX_HD]
    const float* aux0;
    const float* aux1;
    const float* aux2;
    const float* aux3;

    // Recurrent / KV states:
    //   Linear: state0=conv_ring[DN_QKV_DIM * 4] f32, state1=S[DN_NV * DN_DV * DN_DK] f32
    //   Full:   state0=k_cache[MAX_SEQ * FA_KVDIM] f16, state1=v_cache[MAX_SEQ * FA_KVDIM] f16,
    //           state2=idx_raw_k[MAX_SEQ * IDX_HD] f16, state3=idx_blk_k[(MAX_SEQ / IDX_COMPRESS) * IDX_HD] f16
    void* state0;
    void* state1;
    void* state2;
    void* state3;

    // MoE weights:
    const half* router_f16;     // [NUM_EXPERTS + 1, H] (0..E-1 gate, E shared_expert_gate)
    Q4Mat sw_gate;              // [NUM_EXPERTS * MOE_I, H]
    Q4Mat sw_up;                // [NUM_EXPERTS * MOE_I, H]
    Q4Mat sw_down;              // [NUM_EXPERTS * H, MOE_I]
    Q4Mat sh_gate;              // [MOE_I, H]
    Q4Mat sh_up;                // [MOE_I, H]
    Q4Mat sh_down;              // [H, MOE_I]

    // PLE weights (non-null only when has_ple != 0):
    Q4Mat ple_key;              // [HC_DIM, H]
    Q4Mat ple_val;              // [H, H]
    const float* ple_norm_key;  // [HC_DIM]
    const float* ple_norm_qry;  // [HC_DIM]
    const float* ple_norm_conv; // [HC_DIM]
    const float* ple_conv_w;    // [HC_DIM * 4]
    float* ple_conv_state;      // [HC_DIM * 9]
};

struct Qwen4ModelDesc {
    const Qwen4LayerDesc* layers;
    Q4Mat embed_q4;             // [VOCAB, H]
    const float* final_hc_norm; // [HC_DIM]
    Q4Mat final_hc_down;        // [HC_LR, HC_DIM]
    Q4Mat final_hc_up;          // [HC_DIM, HC_LR]
    Q4Mat lm_head_q4;           // [VOCAB, H]
    const float* rope_inv_freq; // [ROPE_HALF]
};

#define QWEN4_CUDA_MAX_SLOTS 32
struct Qwen4MultiSlotMeta {
    void* state0[QWEN4_CUDA_MAX_SLOTS];
    void* state1[QWEN4_CUDA_MAX_SLOTS];
    void* state2[QWEN4_CUDA_MAX_SLOTS];
    void* state3[QWEN4_CUDA_MAX_SLOTS];
    unsigned int slot_pos[QWEN4_CUDA_MAX_SLOTS];
};

struct Qwen4Scratch {
    float* hidden_hc;           // [HC_DIM]
    float* hc_normed;           // [HC_DIM]
    float* hc_down_part;        // [4 * HC_DOWN_OUT]
    float* hc_w;                // [HC_LR]
    float* hc_inject;           // [4]
    float* x_in;                // [H]

    float* ple_emb;             // [H] (host-populated via zero-copy mmap PleNgramReader)
    float* ple_key_raw;         // [HC_DIM]
    float* ple_val;             // [H]

    float* qkv;                 // [max(DN_QKV_DIM, FA_QRAW_DIM)]
    float* z;                   // [DN_VDIM]
    float* a_in;                // [DN_NV]
    float* b_in;                // [DN_NV]
    float* k_tmp;               // [FA_KVDIM]
    float* v_tmp;               // [FA_KVDIM]
    float* idx_qk;              // [IDX_QK_DIM]
    float* idx_q_rope;          // [IDX_NH * IDX_HD]
    unsigned int* qsa_blocks;   // [IDX_TOPK + 4]
    float* qsa_scores;          // [MAX_SEQ / IDX_COMPRESS + 4]
    float* q_rope;              // [FA_Q_DIM]
    float* head_out;            // [ATTN_DIM]
    float* head_sq4;            // [DN_NV * 2]
    float* attn_out;            // [ATTN_DIM]

    float* router_logits;       // [NUM_EXPERTS]
    float* shared_logit;        // [1]
    float* inter;               // [NUM_SLOTS * MOE_I]

    float* logits;              // [VOCAB]
    float* part_max_val;        // [MAX_BLOCKS]
    unsigned int* part_max_idx; // [MAX_BLOCKS]
    unsigned int* out_token;    // [1]

    // Optional DFlash2 5-layer hidden tap capture ([5 * H] f32 for B=1 decode)
    float* df_taps;
    unsigned int df_tap_layers[5];
    unsigned int _df_pad;
};

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffU, v, off);
    }
    return v;
}

__device__ __forceinline__ float2 unpack_bf16_sb(unsigned int raw) {
    return make_float2(__uint_as_float(raw << 16), __uint_as_float(raw & 0xFFFF0000U));
}

// Bank-conflict-free stride-33 FP32 shared-memory packing (identical to dense.cu).
__device__ __forceinline__ void pack_f32_to_smem_padded(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int k
) {
    unsigned int num_blocks8 = k >> 3;
    for (unsigned int b8 = threadIdx.x; b8 < num_blocks8; b8 += blockDim.x) {
        unsigned int half_grp = b8 >> 2;
        unsigned int wi = b8 & 3;
        const float* p = src + (b8 << 3);
        float4 a = *reinterpret_cast<const float4*>(p);
        float4 b = *reinterpret_cast<const float4*>(p + 4);
        float* out = dst + half_grp * 33 + wi * 8;
        out[0] = a.x; out[1] = b.x;
        out[2] = a.y; out[3] = b.y;
        out[4] = a.z; out[5] = b.z;
        out[6] = a.w; out[7] = b.w;
    }
}

// Full-warp (32-lane) Q4 dot over contiguous [0..k) slice of a row (k multiple of 64).
// `grp_offset` allows dotting a sub-slice of a wider matrix row (used by 4-stream hc_down!).
__device__ __forceinline__ float q4_row_dot_slice_w32(
    const uint4* __restrict__ w_u4,
    const unsigned int* __restrict__ sb_bf16,
    const float* __restrict__ sx,
    unsigned int row,
    unsigned int total_k,
    unsigned int grp_offset,
    unsigned int slice_k,
    unsigned int lane
) {
    unsigned int total_groups = total_k >> 6;
    unsigned int total_u4 = total_k >> 5;
    unsigned int slice_groups = slice_k >> 6;
    const uint4* row_w = w_u4 + (size_t)row * total_u4 + (grp_offset << 1);
    const unsigned int* row_sb = sb_bf16 + (size_t)row * total_groups + grp_offset;

    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
    float acc = 0.0f;
    unsigned int g_lane = lane >> 1;
    unsigned int half_g = lane & 1;

    for (unsigned int g = 0; g < slice_groups; g += 16) {
        unsigned int grp = g + g_lane;
        if (grp < slice_groups) {
            unsigned int hg_idx = grp * 2 + half_g;
            uint4 packed = __ldg(row_w + hg_idx);
            float2 sbf = unpack_bf16_sb(__ldg(row_sb + grp));
            const float* xp = sx + hg_idx * 33;

            float dot_q = 0.0f;
            float sum_x = 0.0f;
            unsigned int words[4] = { packed.x, packed.y, packed.z, packed.w };
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int w = words[wi];
                const float* wp = xp + wi * 8;
                float x0 = wp[0], x4 = wp[1];
                float x1 = wp[2], x5 = wp[3];
                float x2 = wp[4], x6 = wp[5];
                float x3 = wp[6], x7 = wp[7];

                unsigned int q0_bits = (w & 0x000F000FU) | 0x64006400U;
                unsigned int q1_bits = ((w >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2_bits = ((w >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3_bits = ((w >> 12) & 0x000F000FU) | 0x64006400U;

                float2 q0 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q0_bits), magic));
                float2 q1 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q1_bits), magic));
                float2 q2 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q2_bits), magic));
                float2 q3 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q3_bits), magic));

                dot_q = fmaf(q0.x, x0, fmaf(q0.y, x4, dot_q));
                dot_q = fmaf(q1.x, x1, fmaf(q1.y, x5, dot_q));
                dot_q = fmaf(q2.x, x2, fmaf(q2.y, x6, dot_q));
                dot_q = fmaf(q3.x, x3, fmaf(q3.y, x7, dot_q));
                sum_x += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
            }
            acc = fmaf(dot_q, sbf.x, fmaf(sum_x, sbf.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffU, acc, off);
    }
    return acc;
}

// Half-warp (16-lane) Q4 dot: ideal for K=512 (8 groups = 16 half-groups = 1 pass, 2 rows/warp!).
__device__ __forceinline__ float q4_row_dot_hw16(
    const uint4* __restrict__ w_u4,
    const unsigned int* __restrict__ sb_bf16,
    const float* __restrict__ sx,
    size_t row,
    unsigned int k,
    unsigned int hlane
) {
    unsigned int groups = k >> 6;
    unsigned int u4_per_row = k >> 5;
    const uint4* row_w = w_u4 + row * u4_per_row;
    const unsigned int* row_sb = sb_bf16 + row * groups;

    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
    float acc = 0.0f;
    unsigned int g_lane = hlane >> 1; // 0..7
    unsigned int half_g = hlane & 1;  // 0..1

    for (unsigned int g = 0; g < groups; g += 8) {
        unsigned int grp = g + g_lane;
        if (grp < groups) {
            unsigned int hg_idx = grp * 2 + half_g;
            uint4 packed = __ldg(row_w + hg_idx);
            float2 sbf = unpack_bf16_sb(__ldg(row_sb + grp));
            const float* xp = sx + hg_idx * 33;

            float dot_q = 0.0f;
            float sum_x = 0.0f;
            unsigned int words[4] = { packed.x, packed.y, packed.z, packed.w };
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int w = words[wi];
                const float* wp = xp + wi * 8;
                float x0 = wp[0], x4 = wp[1];
                float x1 = wp[2], x5 = wp[3];
                float x2 = wp[4], x6 = wp[5];
                float x3 = wp[6], x7 = wp[7];

                unsigned int q0_bits = (w & 0x000F000FU) | 0x64006400U;
                unsigned int q1_bits = ((w >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2_bits = ((w >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3_bits = ((w >> 12) & 0x000F000FU) | 0x64006400U;

                float2 q0 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q0_bits), magic));
                float2 q1 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q1_bits), magic));
                float2 q2 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q2_bits), magic));
                float2 q3 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q3_bits), magic));

                dot_q = fmaf(q0.x, x0, fmaf(q0.y, x4, dot_q));
                dot_q = fmaf(q1.x, x1, fmaf(q1.y, x5, dot_q));
                dot_q = fmaf(q2.x, x2, fmaf(q2.y, x6, dot_q));
                dot_q = fmaf(q3.x, x3, fmaf(q3.y, x7, dot_q));
                sum_x += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
            }
            acc = fmaf(dot_q, sbf.x, fmaf(sum_x, sbf.y, acc));
        }
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffU, acc, off);
    }
    return acc;
}

// Quarter-warp (8-lane) Q4 dot: ideal for K=256 (hc_up: 4 groups = 8 half-groups = 1 pass, 4 rows/warp!).
__device__ __forceinline__ float q4_row_dot_qw8(
    const uint4* __restrict__ w_u4,
    const unsigned int* __restrict__ sb_bf16,
    const float* __restrict__ sx,
    size_t row,
    unsigned int k,
    unsigned int qlane
) {
    unsigned int groups = k >> 6;
    unsigned int u4_per_row = k >> 5;
    const uint4* row_w = w_u4 + row * u4_per_row;
    const unsigned int* row_sb = sb_bf16 + row * groups;

    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
    float acc = 0.0f;
    unsigned int g_lane = qlane >> 1; // 0..3
    unsigned int half_g = qlane & 1;  // 0..1

    for (unsigned int g = 0; g < groups; g += 4) {
        unsigned int grp = g + g_lane;
        if (grp < groups) {
            unsigned int hg_idx = grp * 2 + half_g;
            uint4 packed = __ldg(row_w + hg_idx);
            float2 sbf = unpack_bf16_sb(__ldg(row_sb + grp));
            const float* xp = sx + hg_idx * 33;

            float dot_q = 0.0f;
            float sum_x = 0.0f;
            unsigned int words[4] = { packed.x, packed.y, packed.z, packed.w };
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int w = words[wi];
                const float* wp = xp + wi * 8;
                float x0 = wp[0], x4 = wp[1];
                float x1 = wp[2], x5 = wp[3];
                float x2 = wp[4], x6 = wp[5];
                float x3 = wp[6], x7 = wp[7];

                unsigned int q0_bits = (w & 0x000F000FU) | 0x64006400U;
                unsigned int q1_bits = ((w >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2_bits = ((w >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3_bits = ((w >> 12) & 0x000F000FU) | 0x64006400U;

                float2 q0 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q0_bits), magic));
                float2 q1 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q1_bits), magic));
                float2 q2 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q2_bits), magic));
                float2 q3 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q3_bits), magic));

                dot_q = fmaf(q0.x, x0, fmaf(q0.y, x4, dot_q));
                dot_q = fmaf(q1.x, x1, fmaf(q1.y, x5, dot_q));
                dot_q = fmaf(q2.x, x2, fmaf(q2.y, x6, dot_q));
                dot_q = fmaf(q3.x, x3, fmaf(q3.y, x7, dot_q));
                sum_x += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
            }
            acc = fmaf(dot_q, sbf.x, fmaf(sum_x, sbf.y, acc));
        }
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffU, acc, off);
    }
    return acc;
}

__device__ __forceinline__ float f16_row_dot_smem(
    const half* __restrict__ w_f16,
    const float* __restrict__ sx,
    size_t row,
    unsigned int k,
    unsigned int lane
) {
    const half* rw = w_f16 + row * k;
    float acc = 0.0f;
    for (unsigned int i = lane * 2; i < k; i += 64) {
        float2 wf = __half22float2(__ldg(reinterpret_cast<const half2*>(rw + i)));
        acc = fmaf(wf.x, sx[i], fmaf(wf.y, sx[i + 1], acc));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffU, acc, off);
    }
    return acc;
}

__device__ __forceinline__ void block_rmsnorm_to_buf(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dst,
    unsigned int n,
    float eps,
    float* __restrict__ red
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }
    sum_sq = warp_sum_f32(sum_sq);
    if (lane == 0) red[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
        v = warp_sum_f32(v);
        if (lane == 0) red[0] = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    float inv = red[0];
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        dst[i] = x[i] * inv * w[i];
    }
}

// Fast O(N) 4-pass 8-bit MSB radix top-K selector (for QSA top-512 block selection).
__device__ __forceinline__ void q4_radix_topk_block(
    const float* __restrict__ scores,
    unsigned int nb,
    unsigned int* __restrict__ blks,
    unsigned int* __restrict__ s_raw,
    unsigned int tid,
    unsigned int warp,
    unsigned int lane
) {
    unsigned int* s_hist = s_raw;         // [256]
    unsigned int* s_meta = s_raw + 256;   // [0]=prefix, [1]=need, [2..11]=warp prefix
    unsigned int* s_out_cnt = s_raw + 268;

    if (tid == 0) {
        s_meta[0] = 0;
        s_meta[1] = Q4_IDX_TOPK;
    }
    __syncthreads();

    for (unsigned int pass = 0; pass < 4; ++pass) {
        unsigned int shift = 24 - pass * 8;
        s_hist[tid] = 0;
        __syncthreads();

        unsigned int pref = s_meta[0];
        for (unsigned int x = tid; x < nb; x += 256) {
            unsigned int kv = __float_as_uint(fmaxf(scores[x], 0.0f));
            if (pass == 0 || ((kv >> (shift + 8)) == pref)) {
                atomicAdd(&s_hist[(kv >> shift) & 0xFFU], 1U);
            }
        }
        __syncthreads();

        if (tid == 0) {
            unsigned int rem = s_meta[1];
            unsigned int chosen = 0;
            for (int bin = 255; bin >= 0; --bin) {
                unsigned int c = s_hist[bin];
                if (c >= rem) { chosen = (unsigned int)bin; break; }
                rem -= c;
            }
            s_meta[0] = (pref << 8) | chosen;
            s_meta[1] = rem;
        }
        __syncthreads();
    }

    unsigned int thresh = s_meta[0];
    if (tid == 0) *s_out_cnt = 0;
    __syncthreads();

    for (unsigned int x = tid; x < nb; x += 256) {
        unsigned int kv = __float_as_uint(fmaxf(scores[x], 0.0f));
        if (kv > thresh) {
            unsigned int pos = atomicAdd(s_out_cnt, 1U);
            if (pos < Q4_IDX_TOPK) blks[pos] = x;
        }
    }
    __syncthreads();

    // Tie fill deterministically in ascending block order
    unsigned int cur = *s_out_cnt;
    if (cur < Q4_IDX_TOPK && tid == 0) {
        for (unsigned int x = 0; x < nb && cur < Q4_IDX_TOPK; ++x) {
            unsigned int kv = __float_as_uint(fmaxf(scores[x], 0.0f));
            if (kv == thresh) blks[cur++] = x;
        }
    }
    __syncthreads();
}

extern "C" {

// ============================================================================
// Persistent Cooperative Qwen4-35B-A3B Forward Step (1 GPU launch = ALL 40 layers + LM head!)
// ============================================================================
__global__ void __launch_bounds__(256, 2) qwen4_forward_persistent(
    Qwen4ModelDesc model,
    Qwen4Scratch sc,
    unsigned int token_id,
    unsigned int pos,
    unsigned int compute_logits
) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float smem[];
    // smem layout:
    //   [0..32)   red (warp reduction scratch)
    //   [32..48)  s_top_ids (uint[TOP_K])
    //   [48..64)  s_top_w   (float[NUM_SLOTS])
    //   [64..)    svec (packed FP32 vector / attention reduction / radix scratch)
    float* red = smem;
    unsigned int* s_top_ids = reinterpret_cast<unsigned int*>(smem + 32);
    float* s_top_w = smem + 48;
    float* svec = smem + 64;

    const unsigned int bid = blockIdx.x;
    const unsigned int num_blocks = gridDim.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31;
    const unsigned int warp = tid >> 5;
    const unsigned int warps_per_blk = blockDim.x >> 5; // 8
    const unsigned int global_warp = bid * warps_per_blk + warp;
    const unsigned int total_warps = num_blocks * warps_per_blk;

    const unsigned int half_warp = lane >> 4;
    const unsigned int hlane = lane & 15;
    const unsigned int global_hw = global_warp * 2 + half_warp;
    const unsigned int total_hws = total_warps * 2;

    const unsigned int q_warp = lane >> 3;
    const unsigned int qlane = lane & 7;
    const unsigned int global_qw = global_warp * 4 + q_warp;
    const unsigned int total_qws = total_warps * 4;

    // ------------------------------------------------------------------------
    // Step 0: Q4 Token Embedding -> replicate into all 4 HC streams sc.hidden_hc[4 * H]
    // ------------------------------------------------------------------------
    if (bid == 0) {
        unsigned int u4_per_row = Q4_H >> 5;
        unsigned int groups = Q4_H >> 6;
        const uint4* row_w = model.embed_q4.w_u4 + (size_t)token_id * u4_per_row;
        const unsigned int* row_sb = model.embed_q4.sb_bf16 + (size_t)token_id * groups;
        for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
            unsigned int g = i >> 6;
            unsigned int in_g = i & 63;
            unsigned int u4_idx = g * 2 + (in_g >> 5);
            unsigned int word_in_u4 = (in_g >> 3) & 3;
            unsigned int nib = in_g & 7;
            uint4 packed = row_w[u4_idx];
            unsigned int w = (word_in_u4 == 0) ? packed.x :
                             (word_in_u4 == 1) ? packed.y :
                             (word_in_u4 == 2) ? packed.z : packed.w;
            float2 sbf = unpack_bf16_sb(row_sb[g]);
            float val = fmaf((float)((w >> (nib * 4)) & 0xFU), sbf.x, sbf.y);
            sc.hidden_hc[0 * Q4_H + i] = val;
            sc.hidden_hc[1 * Q4_H + i] = val;
            sc.hidden_hc[2 * Q4_H + i] = val;
            sc.hidden_hc[3 * Q4_H + i] = val;
        }
    }
    grid.sync();

    // ------------------------------------------------------------------------
    // Unified Loop: step = 0 ..= 2 * Q4_NUM_LAYERS
    //   even step < 2L: [optional PLE] + attn_hc + Attention (Linear DeltaNet or Full QSA)
    //   odd  step < 2L: mlp_hc + 256E Top-8 + 1 Shared MoE
    //   step == 2L:     final_hc -> break to LM Head!
    // ------------------------------------------------------------------------
    const unsigned int total_steps = Q4_NUM_LAYERS * 2;
    for (unsigned int step = 0; step <= total_steps; ++step) {
        const bool is_final = (step == total_steps);
        const unsigned int layer = is_final ? 0U : (step >> 1);
        const bool is_mlp = (!is_final) && ((step & 1U) != 0U);
        const Qwen4LayerDesc ld = model.layers[layer];

        // --------------------------------------------------------------------
        // OPTIONAL PLE LAYER (layer == 1, before attn_hc)
        // --------------------------------------------------------------------
        if (!is_final && !is_mlp && ld.has_ple != 0U) {
            pack_f32_to_smem_padded(sc.ple_emb, svec, Q4_H);
            __syncthreads();

            // PLE-1: key_proj[HC_DIM, H] + val_proj[H, H]
            const unsigned int ple_total = Q4_HC_DIM + Q4_H;
            for (unsigned int r = global_warp; r < ple_total; r += total_warps) {
                if (r < Q4_HC_DIM) {
                    float v = q4_row_dot_slice_w32(ld.ple_key.w_u4, ld.ple_key.sb_bf16, svec, r, Q4_H, 0, Q4_H, lane);
                    if (lane == 0) sc.ple_key_raw[r] = v;
                } else {
                    unsigned int vr = r - Q4_HC_DIM;
                    float v = q4_row_dot_slice_w32(ld.ple_val.w_u4, ld.ple_val.sb_bf16, svec, vr, Q4_H, 0, Q4_H, lane);
                    if (lane == 0) sc.ple_val[vr] = v;
                }
            }
            grid.sync();

            // PLE-2: 4 blocks (one per HC stream) -> norm_key, norm_qry, gate, gated, norm_conv, dilated conv1d
            if (bid < 4U) {
                const unsigned int s = bid;
                const unsigned int sbase = s * Q4_H;

                float ksq_l = 0.0f, qsq_l = 0.0f;
                for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
                    float kv = sc.ple_key_raw[sbase + i];
                    float qv = sc.hidden_hc[sbase + i];
                    ksq_l += kv * kv;
                    qsq_l += qv * qv;
                }
                ksq_l = warp_sum_f32(ksq_l);
                qsq_l = warp_sum_f32(qsq_l);
                if (lane == 0) { red[warp] = ksq_l; red[8 + warp] = qsq_l; }
                __syncthreads();
                if (warp == 0) {
                    float tk = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
                    float tq = warp_sum_f32((lane < 8) ? red[8 + lane] : 0.0f);
                    if (lane == 0) {
                        red[16] = rsqrtf(tk / (float)Q4_H + Q4_RMS_EPS);
                        red[17] = rsqrtf(tq / (float)Q4_H + Q4_RMS_EPS);
                    }
                }
                __syncthreads();
                float inv_k = red[16], inv_q = red[17];

                float dp_l = 0.0f;
                for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
                    float kn = sc.ple_key_raw[sbase + i] * inv_k * ld.ple_norm_key[sbase + i];
                    float qn = sc.hidden_hc[sbase + i] * inv_q * ld.ple_norm_qry[sbase + i];
                    dp_l += kn * qn;
                }
                dp_l = warp_sum_f32(dp_l);
                if (lane == 0) red[warp] = dp_l;
                __syncthreads();
                if (warp == 0) {
                    float td = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
                    if (lane == 0) {
                        float g_raw = td * rsqrtf((float)Q4_H);
                        float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
                        float g_sq = sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * sgn;
                        red[18] = sigmoid_f32(g_sq);
                    }
                }
                __syncthreads();
                float gate_val = red[18];

                float gsq_l = 0.0f;
                for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
                    float gv = sc.ple_val[i] * gate_val;
                    svec[i] = gv;
                    gsq_l += gv * gv;
                }
                gsq_l = warp_sum_f32(gsq_l);
                if (lane == 0) red[warp] = gsq_l;
                __syncthreads();
                if (warp == 0) {
                    float tg = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
                    if (lane == 0) red[19] = rsqrtf(tg / (float)Q4_H + Q4_RMS_EPS);
                }
                __syncthreads();
                float inv_c = red[19];

                const unsigned int r0 = pos % 9U;
                const unsigned int r1 = (pos + 3U) % 9U;
                const unsigned int r2 = (pos + 6U) % 9U;
                for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
                    unsigned int ch = sbase + i;
                    float gv = svec[i];
                    float cin = gv * inv_c * ld.ple_norm_conv[ch];
                    float* hist = ld.ple_conv_state + (size_t)ch * 9;
                    const float* cw = ld.ple_conv_w + (size_t)ch * 4;
                    float cv = silu_f32(fmaf(hist[r0], cw[0], fmaf(hist[r1], cw[1], fmaf(hist[r2], cw[2], cin * cw[3]))));
                    hist[r0] = cin;
                    sc.hidden_hc[ch] += gv + cv;
                }
            }
            grid.sync();
        }

        // --------------------------------------------------------------------
        // HYPER-CONNECTION MIXER (attn_hc / mlp_hc / final_hc)
        // --------------------------------------------------------------------
        {
            const float* hc_norm = is_final ? model.final_hc_norm : (is_mlp ? ld.mlp_hc_norm : ld.attn_hc_norm);
            const Q4Mat hc_down  = is_final ? model.final_hc_down : (is_mlp ? ld.mlp_hc_down : ld.attn_hc_down);
            const Q4Mat hc_up    = is_final ? model.final_hc_up   : (is_mlp ? ld.mlp_hc_up   : ld.attn_hc_up);
            const unsigned int out_rows = is_final ? Q4_HC_LR : Q4_HC_DOWN_OUT;

            // Step HC-1: Each block owns one stream (bid & 3): RMSNorm -> sc.hc_normed + local svec, then partial hc_down!
            const unsigned int my_stream = bid & 3U;
            const unsigned int stream_blk = bid >> 2;
            const unsigned int stream_blks = num_blocks >> 2;
            if (stream_blk < stream_blks) {
                const unsigned int sbase = my_stream * Q4_H;
                // Compute RMSNorm of my_stream into svec[0..H) temporarily (and block 0..3 writes sc.hc_normed)
                block_rmsnorm_to_buf(sc.hidden_hc + sbase, hc_norm + sbase, svec, Q4_H, Q4_RMS_EPS, red);
                __syncthreads();
                if (stream_blk == 0) {
                    for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
                        sc.hc_normed[sbase + i] = svec[i];
                    }
                }
                // Repack svec in-place via sc.hc_normed? No — pack from svec into svec+Q4_H (or use red? H=2048 -> svec+2048!)
                // Wait: svec has >= 4752 floats; svec[0..Q4_H) holds unpadded norm, pack into svec[Q4_H .. Q4_H + (Q4_H/32)*33)!
                // Check: 2048 + 2112 = 4160 <= 4752! Fits with ZERO extra memory!
                float* svec_pad = svec + Q4_H;
                pack_f32_to_smem_padded(svec, svec_pad, Q4_H);
                __syncthreads();

                unsigned int my_warp = stream_blk * warps_per_blk + warp;
                unsigned int my_total_warps = stream_blks * warps_per_blk;
                unsigned int grp_off = my_stream * (Q4_H >> 6);
                for (unsigned int row = my_warp; row < out_rows; row += my_total_warps) {
                    float v = q4_row_dot_slice_w32(hc_down.w_u4, hc_down.sb_bf16, svec_pad, row, Q4_HC_DIM, grp_off, Q4_H, lane);
                    if (lane == 0) {
                        sc.hc_down_part[my_stream * Q4_HC_DOWN_OUT + row] = v;
                    }
                }
            }
            grid.sync();

            // Step HC-2: Reduce 4 streams -> hc_w[0..HC_LR) + hc_inject[0..3]
            if (bid == 0) {
                for (unsigned int c = tid; c < Q4_HC_LR; c += blockDim.x) {
                    float tot = sc.hc_down_part[0 * Q4_HC_DOWN_OUT + c]
                              + sc.hc_down_part[1 * Q4_HC_DOWN_OUT + c]
                              + sc.hc_down_part[2 * Q4_HC_DOWN_OUT + c]
                              + sc.hc_down_part[3 * Q4_HC_DOWN_OUT + c];
                    sc.hc_w[c] = silu_f32(tot * 0.25f);
                }
                if (!is_final && tid < 4U) {
                    unsigned int r = Q4_HC_LR + tid;
                    float tot = sc.hc_down_part[0 * Q4_HC_DOWN_OUT + r]
                              + sc.hc_down_part[1 * Q4_HC_DOWN_OUT + r]
                              + sc.hc_down_part[2 * Q4_HC_DOWN_OUT + r]
                              + sc.hc_down_part[3 * Q4_HC_DOWN_OUT + r];
                    sc.hc_inject[tid] = 2.0f * sigmoid_f32(tot * 0.25f);
                }
            }
            grid.sync();

            // Step HC-3: hc_up[4 * H, HC_LR] @ hc_w -> sc.x_in[H]
            pack_f32_to_smem_padded(sc.hc_w, svec, Q4_HC_LR);
            __syncthreads();

            for (unsigned int j = global_qw; j < Q4_H; j += total_qws) {
                float mixed = 0.0f;
                #pragma unroll
                for (unsigned int s = 0; s < 4; ++s) {
                    unsigned int row = s * Q4_H + j;
                    float v = q4_row_dot_qw8(hc_up.w_u4, hc_up.sb_bf16, svec, row, Q4_HC_LR, qlane);
                    if (qlane == 0) {
                        mixed += sigmoid_f32(v) * sc.hc_normed[row];
                    }
                }
                if (qlane == 0) {
                    sc.x_in[j] = mixed * 0.25f;
                }
            }
            // Capture DFlash2 5-layer hidden tap right after attn_hc_mix (when attached)
            if (!is_final && !is_mlp && sc.df_taps != nullptr) {
                #pragma unroll
                for (unsigned int ti = 0; ti < 5U; ++ti) {
                    if (sc.df_tap_layers[ti] == layer) {
                        for (unsigned int j = global_qw; j < Q4_H; j += total_qws) {
                            if (qlane == 0) {
                                sc.df_taps[(size_t)ti * Q4_H + j] = sc.x_in[j];
                            }
                        }
                    }
                }
            }
            grid.sync();
        }

        if (is_final) break;

        if (!is_mlp) {
            // ================================================================
            // ATTENTION SUBLAYER (Linear Gated DeltaNet OR Full GQA + QSA)
            // ================================================================
            // Stage A: Input projections
            pack_f32_to_smem_padded(sc.x_in, svec, Q4_H);
            __syncthreads();

            if (ld.is_linear != 0U) {
                const unsigned int total_rows = Q4_DN_QKV_DIM + Q4_DN_VDIM;
                for (unsigned int r = global_warp; r < total_rows; r += total_warps) {
                    if (r < Q4_DN_QKV_DIM) {
                        float v = q4_row_dot_slice_w32(ld.in0.w_u4, ld.in0.sb_bf16, svec, r, Q4_H, 0, Q4_H, lane);
                        if (lane == 0) sc.qkv[r] = v;
                    } else {
                        unsigned int zr = r - Q4_DN_QKV_DIM;
                        float v = q4_row_dot_slice_w32(ld.in1.w_u4, ld.in1.sb_bf16, svec, zr, Q4_H, 0, Q4_H, lane);
                        if (lane == 0) sc.z[zr] = v;
                    }
                }
                // F16 in_proj_a + in_proj_b (read x_in directly via unpadded svec? No, pack raw x_in at svec + 2112!)
                float* sraw = svec + ((Q4_H >> 5) * 33);
                for (unsigned int i = tid; i < Q4_H; i += blockDim.x) sraw[i] = sc.x_in[i];
                __syncthreads();
                for (unsigned int r = global_warp; r < Q4_DN_NV * 2; r += total_warps) {
                    bool is_b = (r >= Q4_DN_NV);
                    unsigned int rr = is_b ? (r - Q4_DN_NV) : r;
                    float v = f16_row_dot_smem(is_b ? ld.in3_f16 : ld.in2_f16, sraw, rr, Q4_H, lane);
                    if (lane == 0) {
                        if (is_b) sc.b_in[rr] = v;
                        else      sc.a_in[rr] = v;
                    }
                }
            } else {
                const unsigned int total_rows = Q4_FA_QRAW_DIM + Q4_FA_KVDIM * 2 + Q4_IDX_QK_DIM;
                for (unsigned int r = global_warp; r < total_rows; r += total_warps) {
                    if (r < Q4_FA_QRAW_DIM) {
                        float v = q4_row_dot_slice_w32(ld.in0.w_u4, ld.in0.sb_bf16, svec, r, Q4_H, 0, Q4_H, lane);
                        if (lane == 0) sc.qkv[r] = v;
                    } else if (r < Q4_FA_QRAW_DIM + Q4_FA_KVDIM) {
                        unsigned int kr = r - Q4_FA_QRAW_DIM;
                        float v = q4_row_dot_slice_w32(ld.in1.w_u4, ld.in1.sb_bf16, svec, kr, Q4_H, 0, Q4_H, lane);
                        if (lane == 0) sc.k_tmp[kr] = v;
                    } else if (r < Q4_FA_QRAW_DIM + Q4_FA_KVDIM * 2) {
                        unsigned int vr = r - (Q4_FA_QRAW_DIM + Q4_FA_KVDIM);
                        float v = q4_row_dot_slice_w32(ld.in2.w_u4, ld.in2.sb_bf16, svec, vr, Q4_H, 0, Q4_H, lane);
                        if (lane == 0) sc.v_tmp[vr] = v;
                    } else {
                        unsigned int ir = r - (Q4_FA_QRAW_DIM + Q4_FA_KVDIM * 2);
                        float v = q4_row_dot_slice_w32(ld.in3.w_u4, ld.in3.sb_bf16, svec, ir, Q4_H, 0, Q4_H, lane);
                        if (lane == 0) sc.idx_qk[ir] = v;
                    }
                }
            }
            grid.sync();

            // Stage B: DeltaNet Recurrence OR Full GQA + QSA Attention
            if (ld.is_linear != 0U) {
                float* conv_state = reinterpret_cast<float*>(ld.state0);
                float* s_state    = reinterpret_cast<float*>(ld.state1);
                const unsigned int dn_slots = Q4_DN_NV * 2;
                const unsigned int s0 = pos & 3U;
                const unsigned int s1 = (pos + 1U) & 3U;
                const unsigned int s2 = (pos + 2U) & 3U;
                const unsigned int s_write = (pos + 3U) & 3U;

                for (unsigned int slot = bid; slot < dn_slots; slot += num_blocks) {
                    const unsigned int hv = slot >> 1;
                    const unsigned int dv_half = slot & 1U;
                    const unsigned int dv_base = dv_half * 64U;
                    const unsigned int hk = hv / Q4_DN_K_RATIO;

                    float* q_s = svec;
                    float* k_s = svec + 128;
                    float* v_s = svec + 256;
                    float* out_s = svec + 320;

                    if (tid < 128U) {
                        unsigned int q_idx = hk * 128U + tid;
                        unsigned int k_idx = (Q4_DN_NK * 128U) + hk * 128U + tid;

                        float* q_hist = conv_state + (size_t)q_idx * 4;
                        const float* qw = ld.aux0 + (size_t)q_idx * 4;
                        float q_new = sc.qkv[q_idx];
                        q_s[tid] = silu_f32(fmaf(q_hist[s0], qw[0], fmaf(q_hist[s1], qw[1], fmaf(q_hist[s2], qw[2], q_new * qw[3]))));

                        float* k_hist = conv_state + (size_t)k_idx * 4;
                        const float* kw = ld.aux0 + (size_t)k_idx * 4;
                        float k_new = sc.qkv[k_idx];
                        k_s[tid] = silu_f32(fmaf(k_hist[s0], kw[0], fmaf(k_hist[s1], kw[1], fmaf(k_hist[s2], kw[2], k_new * kw[3]))));

                        if (dv_half == 0U && (hv % Q4_DN_K_RATIO) == 0U) {
                            q_hist[s_write] = q_new;
                            k_hist[s_write] = k_new;
                        }
                    }
                    if (tid < 64U) {
                        unsigned int v_idx = (Q4_DN_NK * 256U) + hv * 128U + dv_base + tid;
                        float* v_hist = conv_state + (size_t)v_idx * 4;
                        const float* vw = ld.aux0 + (size_t)v_idx * 4;
                        float v_new = sc.qkv[v_idx];
                        v_s[tid] = silu_f32(fmaf(v_hist[s0], vw[0], fmaf(v_hist[s1], vw[1], fmaf(v_hist[s2], vw[2], v_new * vw[3]))));
                        v_hist[s_write] = v_new;
                    }
                    __syncthreads();

                    if (warp < 4U) {
                        float qsq = warp_sum_f32(q_s[tid] * q_s[tid]);
                        float ksq = warp_sum_f32(k_s[tid] * k_s[tid]);
                        if (lane == 0) { red[warp] = qsq; red[4 + warp] = ksq; }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        float tq = (red[0] + red[1]) + (red[2] + red[3]);
                        float tk = (red[4] + red[5]) + (red[6] + red[7]);
                        red[0] = rsqrtf(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
                        red[1] = rsqrtf(tk / 128.0f + 1e-6f) * rsqrtf(128.0f);
                    }
                    __syncthreads();
                    if (tid < 128U) {
                        q_s[tid] *= red[0];
                        k_s[tid] *= red[1];
                    }
                    __syncthreads();

                    const float g = expf(-expf(ld.aux1[hv]) * softplus_f32(sc.a_in[hv] + ld.aux2[hv]));
                    const float beta = sigmoid_f32(sc.b_in[hv]);
                    const float4 q4 = reinterpret_cast<const float4*>(q_s)[lane];
                    const float4 k4 = reinterpret_cast<const float4*>(k_s)[lane];
                    float4* S_head = reinterpret_cast<float4*>(s_state + (size_t)hv * (128 * 128));

                    for (unsigned int dl = warp; dl < 64U; dl += 8U) {
                        unsigned int dv = dv_base + dl;
                        float4* S_row = S_head + dv * 32U;
                        float4 sv = S_row[lane];
                        sv.x *= g; sv.y *= g; sv.z *= g; sv.w *= g;
                        float kv_mem = warp_sum_f32(sv.x * k4.x + sv.y * k4.y + sv.z * k4.z + sv.w * k4.w);
                        float delta = (v_s[dl] - kv_mem) * beta;
                        sv.x = fmaf(k4.x, delta, sv.x);
                        sv.y = fmaf(k4.y, delta, sv.y);
                        sv.z = fmaf(k4.z, delta, sv.z);
                        sv.w = fmaf(k4.w, delta, sv.w);
                        S_row[lane] = sv;
                        float o_val = warp_sum_f32(sv.x * q4.x + sv.y * q4.y + sv.z * q4.z + sv.w * q4.w);
                        if (lane == 0) out_s[dl] = o_val;
                    }
                    __syncthreads();

                    if (warp < 2U) {
                        unsigned int d = dv_base + tid;
                        unsigned int idx = hv * 128U + d;
                        float ov = out_s[tid];
                        float sq32 = warp_sum_f32(ov * ov);
                        if (lane == 0) red[warp] = sq32;
                        float gate_act = (Q4_OUTPUT_GATE_SIGMOID != 0) ? sigmoid_f32(sc.z[idx]) : silu_f32(sc.z[idx]);
                        sc.head_out[idx] = ov * ld.aux3[d] * gate_act;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        sc.head_sq4[hv * 2U + dv_half] = red[0] + red[1];
                    }
                    __syncthreads();
                }
                grid.sync();

                // Normalize head_out by per-head RMS -> sc.attn_out[DN_VDIM]
                for (unsigned int idx = bid * blockDim.x + tid; idx < Q4_DN_VDIM; idx += num_blocks * blockDim.x) {
                    unsigned int hv = idx >> 7;
                    float sq = sc.head_sq4[hv * 2U] + sc.head_sq4[hv * 2U + 1U];
                    sc.attn_out[idx] = sc.head_out[idx] * rsqrtf(sq / 128.0f + Q4_RMS_EPS);
                }
                grid.sync();
            } else {
                // Full Attention (GQA + Output Sigmoid Gate + QSA Sparse Block Indexer)
                half* k_cache = reinterpret_cast<half*>(ld.state0);
                half* v_cache = reinterpret_cast<half*>(ld.state1);
                half* idx_raw_k = reinterpret_cast<half*>(ld.state2);
                half* idx_blk_k = reinterpret_cast<half*>(ld.state3);
                const unsigned int seq_len = pos + 1U;

                // Stage B1: Q/K norm + partial RoPE(64) + KV store + QSA indexer cache/Q
                for (unsigned int work = bid; work < Q4_FA_NH + Q4_FA_NKV + 2U; work += num_blocks) {
                    if (work < Q4_FA_NH + Q4_FA_NKV) {
                        const bool is_q = (work < Q4_FA_NH);
                        const unsigned int h = is_q ? work : (work - Q4_FA_NH);
                        float v = is_q ? sc.qkv[h * (Q4_FA_HD * 2) + tid] : sc.k_tmp[h * Q4_FA_HD + tid];
                        float sq = warp_sum_f32(v * v);
                        if (lane == 0) red[warp] = sq;
                        __syncthreads();
                        if (warp == 0) {
                            float tot = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
                            if (lane == 0) red[0] = rsqrtf(tot / (float)Q4_FA_HD + Q4_RMS_EPS);
                        }
                        __syncthreads();
                        float nw = is_q ? ld.aux0[tid] : ld.aux1[tid];
                        svec[tid] = v * red[0] * nw;
                        __syncthreads();

                        float out_v = svec[tid];
                        if (tid < Q4_ROPE_HALF) {
                            float ang = (float)pos * model.rope_inv_freq[tid];
                            out_v = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
                        } else if (tid < Q4_ROTARY_DIM) {
                            unsigned int idx = tid - Q4_ROPE_HALF;
                            float ang = (float)pos * model.rope_inv_freq[idx];
                            out_v = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
                        }
                        if (is_q) {
                            sc.q_rope[h * Q4_FA_HD + tid] = out_v;
                        } else {
                            size_t coff = (size_t)pos * Q4_FA_KVDIM + h * Q4_FA_HD + tid;
                            k_cache[coff] = __float2half(out_v);
                            v_cache[coff] = __float2half(sc.v_tmp[h * Q4_FA_HD + tid]);
                        }
                    } else if (work == Q4_FA_NH + Q4_FA_NKV) {
                        // QSA indexer raw_k store + pooled block_k every IDX_COMPRESS tokens
                        if (tid < Q4_IDX_HD) {
                            float rk = sc.idx_qk[Q4_IDX_NH * Q4_IDX_HD + tid];
                            idx_raw_k[(size_t)pos * Q4_IDX_HD + tid] = __float2half(rk);
                            if ((seq_len % Q4_IDX_COMPRESS) == 0U) {
                                size_t b0 = (size_t)(pos & ~(Q4_IDX_COMPRESS - 1U)) * Q4_IDX_HD + tid;
                                float pooled = 0.25f * (__half2float(idx_raw_k[b0])
                                                      + __half2float(idx_raw_k[b0 + Q4_IDX_HD])
                                                      + __half2float(idx_raw_k[b0 + 2 * Q4_IDX_HD])
                                                      + rk);
                                float psq = warp_sum_f32(pooled * pooled);
                                if (lane == 0) red[warp] = psq;
                                svec[tid] = pooled;
                            }
                        }
                        __syncthreads();
                        if ((seq_len % Q4_IDX_COMPRESS) == 0U) {
                            if (tid == 0) {
                                float tot = (red[0] + red[1]) + (red[2] + red[3]);
                                red[0] = rsqrtf(tot / (float)Q4_IDX_HD + Q4_RMS_EPS);
                            }
                            __syncthreads();
                            if (tid < Q4_IDX_HD) svec[tid] = svec[tid] * red[0] * ld.aux3[tid];
                            __syncthreads();
                            if (tid < Q4_IDX_HD) {
                                unsigned int blk = pos / Q4_IDX_COMPRESS;
                                float blk_pos = (float)(blk * Q4_IDX_COMPRESS);
                                float ov = svec[tid];
                                if (tid < Q4_ROPE_HALF) {
                                    float ang = blk_pos * model.rope_inv_freq[tid];
                                    ov = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
                                } else if (tid < Q4_ROTARY_DIM) {
                                    unsigned int idx = tid - Q4_ROPE_HALF;
                                    float ang = blk_pos * model.rope_inv_freq[idx];
                                    ov = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
                                }
                                idx_blk_k[(size_t)blk * Q4_IDX_HD + tid] = __float2half(ov);
                            }
                        }
                    } else if (work == Q4_FA_NH + Q4_FA_NKV + 1U && seq_len > Q4_IDX_BUDGET) {
                        for (unsigned int h = 0; h < Q4_IDX_NH; ++h) {
                            float qv = (tid < Q4_IDX_HD) ? sc.idx_qk[h * Q4_IDX_HD + tid] : 0.0f;
                            if (tid < Q4_IDX_HD) {
                                float qsq = warp_sum_f32(qv * qv);
                                if (lane == 0) red[warp] = qsq;
                            }
                            __syncthreads();
                            if (tid == 0) {
                                float tot = (red[0] + red[1]) + (red[2] + red[3]);
                                red[0] = rsqrtf(tot / (float)Q4_IDX_HD + Q4_RMS_EPS);
                            }
                            __syncthreads();
                            if (tid < Q4_IDX_HD) svec[tid] = qv * red[0] * ld.aux2[tid];
                            __syncthreads();
                            if (tid < Q4_IDX_HD) {
                                float ov = svec[tid];
                                if (tid < Q4_ROPE_HALF) {
                                    float ang = (float)pos * model.rope_inv_freq[tid];
                                    ov = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
                                } else if (tid < Q4_ROTARY_DIM) {
                                    unsigned int idx = tid - Q4_ROPE_HALF;
                                    float ang = (float)pos * model.rope_inv_freq[idx];
                                    ov = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
                                }
                                sc.idx_q_rope[h * Q4_IDX_HD + tid] = ov;
                            }
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                }
                grid.sync();

                const bool use_qsa = (seq_len > Q4_IDX_BUDGET);
                const unsigned int n_blocks = (seq_len - 1U) / Q4_IDX_COMPRESS; // candidates before the current token's (always-local) block
                if (use_qsa) {
                    const float inv_sq = rsqrtf((float)Q4_IDX_HD);
                    for (unsigned int b = global_warp; b < n_blocks; b += total_warps) {
                        uint2 kv = __ldg(reinterpret_cast<const uint2*>(idx_blk_k + (size_t)b * Q4_IDX_HD + lane * 4));
                        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
                        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
                        float sum_h = 0.0f;
                        #pragma unroll
                        for (unsigned int h = 0; h < Q4_IDX_NH; ++h) {
                            float4 q4 = reinterpret_cast<const float4*>(sc.idx_q_rope + h * Q4_IDX_HD)[lane];
                            float dp = warp_sum_f32(q4.x * k0.x + q4.y * k0.y + q4.z * k1.x + q4.w * k1.y);
                            sum_h += fmaxf(dp, 0.0f);
                        }
                        if (lane == 0) sc.qsa_scores[b] = sum_h * inv_sq;
                    }
                    grid.sync();
                    if (bid == 0) {
                        q4_radix_topk_block(sc.qsa_scores, n_blocks, sc.qsa_blocks, reinterpret_cast<unsigned int*>(svec), tid, warp, lane);
                    }
                    grid.sync();
                }

                // Stage B2: GQA Attention (1 block per Q head; 8 warps split KV positions; 128-bit coalesced uint4 loads!)
                const float attn_scale = rsqrtf((float)Q4_FA_HD);
                for (unsigned int hq = bid; hq < Q4_FA_NH; hq += num_blocks) {
                    const unsigned int hkv = hq / Q4_FA_GQA;
                    const float4* qp = reinterpret_cast<const float4*>(sc.q_rope + hq * Q4_FA_HD + lane * 8);
                    const float4 q0 = qp[0], q1 = qp[1];

                    float m_local = -1e30f;
                    float l_local = 0.0f;
                    float a[8] = {0,0,0,0,0,0,0,0};

                    unsigned int total_steps_kv = use_qsa ? ((Q4_IDX_TOPK + 1U) * Q4_IDX_COMPRESS) : seq_len;
                    for (unsigned int idx = warp; idx < total_steps_kv; idx += 8U) {
                        unsigned int t = idx;
                        if (use_qsa) {
                            unsigned int b_slot = idx / Q4_IDX_COMPRESS;
                            unsigned int b_off = idx % Q4_IDX_COMPRESS;
                            unsigned int blk_id = (b_slot < Q4_IDX_TOPK) ? sc.qsa_blocks[b_slot] : n_blocks;
                            t = blk_id * Q4_IDX_COMPRESS + b_off;
                            if (t >= seq_len) continue;
                        }
                        size_t off = (size_t)t * Q4_FA_KVDIM + hkv * Q4_FA_HD + lane * 8;
                        uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
                        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
                        float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&kv.z));
                        float2 k3 = __half22float2(*reinterpret_cast<const half2*>(&kv.w));
                        float dot_k = (q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y)
                                    + (q1.x * k2.x + q1.y * k2.y + q1.z * k3.x + q1.w * k3.y);
                        float score = warp_sum_f32(dot_k) * attn_scale;

                        float m_new = fmaxf(m_local, score);
                        float alpha = (l_local == 0.0f) ? 0.0f : expf(m_local - m_new);
                        float p = expf(score - m_new);
                        l_local = l_local * alpha + p;

                        uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
                        float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
                        float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
                        float2 v2 = __half22float2(*reinterpret_cast<const half2*>(&vv.z));
                        float2 v3 = __half22float2(*reinterpret_cast<const half2*>(&vv.w));
                        a[0] = fmaf(p, v0.x, a[0] * alpha); a[1] = fmaf(p, v0.y, a[1] * alpha);
                        a[2] = fmaf(p, v1.x, a[2] * alpha); a[3] = fmaf(p, v1.y, a[3] * alpha);
                        a[4] = fmaf(p, v2.x, a[4] * alpha); a[5] = fmaf(p, v2.y, a[5] * alpha);
                        a[6] = fmaf(p, v3.x, a[6] * alpha); a[7] = fmaf(p, v3.y, a[7] * alpha);
                        m_local = m_new;
                    }

                    if (lane == 0) { red[warp] = m_local; red[8 + warp] = l_local; }
                    float* dst_s = svec + warp * Q4_FA_HD + lane * 8;
                    #pragma unroll
                    for (int di = 0; di < 8; ++di) dst_s[di] = a[di];
                    __syncthreads();

                    float m_all = -1e30f;
                    #pragma unroll
                    for (unsigned int w = 0; w < 8; ++w) {
                        if (red[8 + w] > 0.0f) m_all = fmaxf(m_all, red[w]);
                    }
                    float l_all = 0.0f, val_sum = 0.0f;
                    #pragma unroll
                    for (unsigned int w = 0; w < 8; ++w) {
                        if (red[8 + w] > 0.0f) {
                            float sw = expf(red[w] - m_all);
                            l_all += red[8 + w] * sw;
                            val_sum += svec[w * Q4_FA_HD + tid] * sw;
                        }
                    }
                    float out_val = (l_all > 0.0f) ? (val_sum / l_all) : 0.0f;
                    float gate = sigmoid_f32(sc.qkv[hq * (Q4_FA_HD * 2) + Q4_FA_HD + tid]);
                    sc.attn_out[hq * Q4_FA_HD + tid] = out_val * gate;
                    __syncthreads();
                }
                grid.sync();
            }

            // Stage C: out_proj[H, attn_dim] + 4-stream hc_inject residual add!
            const unsigned int attn_k = (ld.is_linear != 0U) ? Q4_DN_VDIM : Q4_FA_Q_DIM;
            pack_f32_to_smem_padded(sc.attn_out, svec, attn_k);
            __syncthreads();
            const float inj0 = sc.hc_inject[0], inj1 = sc.hc_inject[1], inj2 = sc.hc_inject[2], inj3 = sc.hc_inject[3];
            for (unsigned int r = global_warp; r < Q4_H; r += total_warps) {
                float v = q4_row_dot_slice_w32(ld.out_proj.w_u4, ld.out_proj.sb_bf16, svec, r, attn_k, 0, attn_k, lane);
                if (lane == 0) {
                    sc.hidden_hc[0 * Q4_H + r] += v * inj0;
                    sc.hidden_hc[1 * Q4_H + r] += v * inj1;
                    sc.hidden_hc[2 * Q4_H + r] += v * inj2;
                    sc.hidden_hc[3 * Q4_H + r] += v * inj3;
                }
            }
            grid.sync();
        } else {
            // ================================================================
            // MoE SUBLAYER (256 Experts Top-8 + 1 Shared Expert)
            // ================================================================
            // Stage D: FP16 Router [NUM_EXPERTS + 1, H] @ sc.x_in[H]
            for (unsigned int i = tid; i < Q4_H; i += blockDim.x) svec[i] = sc.x_in[i];
            __syncthreads();
            for (unsigned int r = global_warp; r < Q4_NUM_EXPERTS + 1U; r += total_warps) {
                float v = f16_row_dot_smem(ld.router_f16, svec, r, Q4_H, lane);
                if (lane == 0) {
                    if (r == Q4_NUM_EXPERTS) sc.shared_logit[0] = v;
                    else                     sc.router_logits[r] = v;
                }
            }
            grid.sync();

            // Stage E: Exact Top-K softmax + shared sigmoid (computed identically on every block into s_top_ids / s_top_w!)
            if (warp == 0) {
                float best_v[Q4_TOP_K];
                unsigned int best_i[Q4_TOP_K];
                // Simple deterministic exact top-K scan in warp 0 (NUM_EXPERTS <= 512, takes < 1 us!)
                float my_vals[16];
                unsigned int my_ids[16];
                unsigned int cnt = 0;
                for (unsigned int e = lane; e < Q4_NUM_EXPERTS; e += 32U) {
                    my_vals[cnt] = sc.router_logits[e];
                    my_ids[cnt] = e;
                    cnt++;
                }
                for (unsigned int k = 0; k < Q4_TOP_K; ++k) {
                    float bv = -1e30f;
                    unsigned int bi = 0xFFFFFFFFU;
                    unsigned int bk = 0;
                    for (unsigned int c = 0; c < cnt; ++c) {
                        if (my_vals[c] > bv || (my_vals[c] == bv && my_ids[c] < bi)) {
                            bv = my_vals[c]; bi = my_ids[c]; bk = c;
                        }
                    }
                    float v = bv;
                    unsigned int idx = bi;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float ov = __shfl_xor_sync(0xffffffffU, v, off);
                        unsigned int oi = __shfl_xor_sync(0xffffffffU, idx, off);
                        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                    }
                    if (lane == 0) { best_v[k] = v; best_i[k] = idx; }
                    if (bi == idx && bv == v && cnt > 0) my_vals[bk] = -1e30f;
                }
                if (lane == 0) {
                    float m = best_v[0];
                    float wsum = 0.0f;
                    for (unsigned int k = 0; k < Q4_TOP_K; ++k) {
                        float e = expf(best_v[k] - m);
                        s_top_w[k] = e;
                        s_top_ids[k] = best_i[k];
                        wsum += e;
                    }
                    float inv_w = 1.0f / wsum;
                    for (unsigned int k = 0; k < Q4_TOP_K; ++k) s_top_w[k] *= inv_w;
                    s_top_w[Q4_TOP_K] = sigmoid_f32(sc.shared_logit[0]);
                }
            }
            // Simultaneously pack sc.x_in into stride-33 padded smem for Stage F!
            pack_f32_to_smem_padded(sc.x_in, svec, Q4_H);
            __syncthreads();

            // Stage F: Fused MoE Gate + Up + SwiGLU for all NUM_SLOTS (8 routed + 1 shared) -> sc.inter[NUM_SLOTS * MOE_I]
            const unsigned int total_moe = Q4_NUM_SLOTS * Q4_MOE_I;
            for (unsigned int flat = global_warp; flat < total_moe; flat += total_warps) {
                unsigned int k_slot = flat / Q4_MOE_I;
                unsigned int row = flat % Q4_MOE_I;
                bool is_shared = (k_slot == Q4_TOP_K);
                unsigned int erow = is_shared ? row : (s_top_ids[k_slot] * Q4_MOE_I + row);
                Q4Mat mg = is_shared ? ld.sh_gate : ld.sw_gate;
                Q4Mat mu = is_shared ? ld.sh_up   : ld.sw_up;

                float g = q4_row_dot_slice_w32(mg.w_u4, mg.sb_bf16, svec, erow, Q4_H, 0, Q4_H, lane);
                float u = q4_row_dot_slice_w32(mu.w_u4, mu.sb_bf16, svec, erow, Q4_H, 0, Q4_H, lane);
                if (lane == 0) {
                    sc.inter[flat] = silu_f32(g) * u;
                }
            }
            grid.sync();

            // Stage G: MoE Down [H, MOE_I] summed across all NUM_SLOTS + 4-stream hc_inject add!
            // Pack each slot's MOE_I vector into stride-33 padded smem: slot_stride = (MOE_I / 32) * 33 floats.
            const unsigned int slot_pad = (Q4_MOE_I >> 5) * 33;
            for (unsigned int k = 0; k < Q4_NUM_SLOTS; ++k) {
                pack_f32_to_smem_padded(sc.inter + k * Q4_MOE_I, svec + k * slot_pad, Q4_MOE_I);
            }
            __syncthreads();

            const float inj0 = sc.hc_inject[0], inj1 = sc.hc_inject[1], inj2 = sc.hc_inject[2], inj3 = sc.hc_inject[3];
            for (unsigned int row = global_hw; row < Q4_H; row += total_hws) {
                float acc = 0.0f;
                for (unsigned int k = 0; k < Q4_NUM_SLOTS; ++k) {
                    bool is_shared = (k == Q4_TOP_K);
                    size_t erow = is_shared ? (size_t)row : ((size_t)s_top_ids[k] * Q4_H + row);
                    Q4Mat md = is_shared ? ld.sh_down : ld.sw_down;
                    float v = q4_row_dot_hw16(md.w_u4, md.sb_bf16, svec + k * slot_pad, erow, Q4_MOE_I, hlane);
                    if (hlane == 0) acc = fmaf(s_top_w[k], v, acc);
                }
                if (hlane == 0) {
                    sc.hidden_hc[0 * Q4_H + row] += acc * inj0;
                    sc.hidden_hc[1 * Q4_H + row] += acc * inj1;
                    sc.hidden_hc[2 * Q4_H + row] += acc * inj2;
                    sc.hidden_hc[3 * Q4_H + row] += acc * inj3;
                }
            }
            grid.sync();
        }
    }

    // ------------------------------------------------------------------------
    // Final LM Head + Argmax from sc.x_in[0..H) (output of final_hc_mixer)
    // ------------------------------------------------------------------------
    if (compute_logits != 0U) {
        pack_f32_to_smem_padded(sc.x_in, svec, Q4_H);
        __syncthreads();

        float blk_max = -1e30f;
        unsigned int blk_idx = 0;
        for (unsigned int r = global_warp; r < Q4_VOCAB_SIZE; r += total_warps) {
            float v = q4_row_dot_slice_w32(model.lm_head_q4.w_u4, model.lm_head_q4.sb_bf16, svec, r, Q4_H, 0, Q4_H, lane);
            if (lane == 0) {
                sc.logits[r] = v;
                if (v > blk_max) { blk_max = v; blk_idx = r; }
            }
        }
        float* b_vals = red;
        unsigned int* b_idxs = reinterpret_cast<unsigned int*>(svec);
        if (lane == 0) { b_vals[warp] = blk_max; b_idxs[warp] = blk_idx; }
        __syncthreads();
        if (tid == 0) {
            float best_v = -1e30f;
            unsigned int best_i = 0;
            for (unsigned int w = 0; w < warps_per_blk; ++w) {
                if (b_vals[w] > best_v) { best_v = b_vals[w]; best_i = b_idxs[w]; }
            }
            sc.part_max_val[bid] = best_v;
            sc.part_max_idx[bid] = best_i;
        }
        grid.sync();

        if (bid == 0 && tid == 0) {
            float best_v = -1e30f;
            unsigned int best_i = 0;
            for (unsigned int b = 0; b < num_blocks; ++b) {
                if (sc.part_max_val[b] > best_v) { best_v = sc.part_max_val[b]; best_i = sc.part_max_idx[b]; }
            }
            sc.out_token[0] = best_i;
        }
        grid.sync();
    }
}

// ============================================================================
// PHASE 3: BATCHED TENSOR CORE WMMA PREFILL KERNELS FOR QWEN4-35B-A3B (T <= 128)
//   - Tensor Core 16x16x16 WMMA Q4 & FP16 GEMMs (64x64x64 + grouped MoE 16x64x64)
//   - Register-resident single-pass sequential DeltaNet recurrence (128x less state BW)
//   - Batched PLE dilated conv1d (register-resident 9-slot ring)
//   - Causal GQA + QSA block builder & top-512 sparse attention
//   - Zero-sync GPU MoE token-expert grouping (reads each active expert ONCE per tile)
// ============================================================================

// Grid: (T, 1, 1), Block: (256, 1, 1)
__global__ void q4_prefill_embed(
    Qwen4ModelDesc model,
    const unsigned int* __restrict__ tokens,
    float* __restrict__ hidden_hc,
    unsigned int num_tokens
) {
    const unsigned int t = blockIdx.x;
    if (t >= num_tokens) return;
    const unsigned int tok = tokens[t];
    const unsigned int tid = threadIdx.x;
    const unsigned int h_groups = Q4_H >> 6;
    const unsigned int h_u4 = Q4_H >> 5;
    const uint4* emb_w = model.embed_q4.w_u4 + (size_t)tok * h_u4;
    const unsigned int* emb_sb = model.embed_q4.sb_bf16 + (size_t)tok * h_groups;
    float* dst = hidden_hc + (size_t)t * Q4_HC_DIM;

    for (unsigned int j = tid; j < Q4_H; j += blockDim.x) {
        unsigned int grp = j >> 6;
        unsigned int in_g = j & 63;
        unsigned int hg = grp * 2 + (in_g >> 5);
        unsigned int in_hg = in_g & 31;
        unsigned int wi = in_hg >> 3;
        unsigned int lane8 = in_hg & 7;
        uint4 p = __ldg(emb_w + hg);
        unsigned int word = (wi == 0) ? p.x : ((wi == 1) ? p.y : ((wi == 2) ? p.z : p.w));
        unsigned int shift = ((lane8 & 3) * 4) + ((lane8 >= 4) ? 16 : 0);
        float q = (float)((word >> shift) & 0xFU);
        float2 sbf = unpack_bf16_sb(__ldg(emb_sb + grp));
        float val = fmaf(q, sbf.x, sbf.y);
        dst[0 * Q4_H + j] = val;
        dst[1 * Q4_H + j] = val;
        dst[2 * Q4_H + j] = val;
        dst[3 * Q4_H + j] = val;
    }
}

// Tensor Core WMMA Q4 GEMM (BF16 scale+bias): Y[T, M] = X[T, K] * W_q4[M, K]^T (+= if add_residual)
// Grid: (ceil(M / 64), ceil(T / 64), 1), Block: (256, 1, 1)
__global__ void q4_prefill_q4_gemm(
    const uint4* __restrict__ w_u4,
    const unsigned int* __restrict__ sb_bf16,
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    unsigned int num_tokens,
    unsigned int m,
    unsigned int k,
    unsigned int add_residual
) {
    union TileSmem {
        struct {
            half a[64][72];
            half b[64][72];
        } ab;
        float c[64][64];
    };
    __shared__ TileSmem sm;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int wy = warp_id >> 1; // 0..3 -> 16 rows of T
    const unsigned int wx = warp_id & 1;  // 0..1 -> 32 cols of M

    const unsigned int m_base = blockIdx.x * 64;
    const unsigned int t_base = blockIdx.y * 64;
    if (m_base >= m || t_base >= num_tokens) return;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const unsigned int r_load = tid >> 2; // 0..63
    const unsigned int c_blk = tid & 3;   // 0..3 (16 elements along K)
    const unsigned int k_off = c_blk * 16;

    const unsigned int u4_per_row = k >> 5;
    const unsigned int groups = k >> 6;
    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);

    const bool t_valid = (t_base + r_load) < num_tokens;
    const bool m_valid = (m_base + r_load) < m;
    const float* x_row_base = x_in + (size_t)(t_base + r_load) * k;
    const uint2* w_row_base = reinterpret_cast<const uint2*>(w_u4 + (size_t)(m_base + r_load) * u4_per_row);
    const unsigned int* sb_row_base = sb_bf16 + (size_t)(m_base + r_load) * groups;

    for (unsigned int bk = 0; bk < k; bk += 64) {
        half* a_dst = &sm.ab.a[r_load][k_off];
        if (t_valid) {
            const float* xp = x_row_base + bk + k_off;
            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                float4 fv = __ldg(reinterpret_cast<const float4*>(xp + vi * 4));
                fv.x = fmaxf(-65504.0f, fminf(65504.0f, fv.x));
                fv.y = fmaxf(-65504.0f, fminf(65504.0f, fv.y));
                fv.z = fmaxf(-65504.0f, fminf(65504.0f, fv.z));
                fv.w = fmaxf(-65504.0f, fminf(65504.0f, fv.w));
                *reinterpret_cast<half2*>(a_dst + vi * 4 + 0) = __floats2half2_rn(fv.x, fv.y);
                *reinterpret_cast<half2*>(a_dst + vi * 4 + 2) = __floats2half2_rn(fv.z, fv.w);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(a_dst + 0) = z;
            *reinterpret_cast<uint4*>(a_dst + 8) = z;
        }

        half* b_dst = &sm.ab.b[r_load][k_off];
        if (m_valid) {
            unsigned int grp = bk >> 6;
            uint2 pw = __ldg(w_row_base + grp * 4 + c_blk);
            float2 sbf = unpack_bf16_sb(__ldg(sb_row_base + grp));
            half2 scale2 = __floats2half2_rn(sbf.x, sbf.x);
            half2 bias2 = __floats2half2_rn(sbf.y, sbf.y);

            unsigned int ws[2] = { pw.x, pw.y };
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                unsigned int w = ws[wi];
                unsigned int q0b = (w & 0x000F000FU) | 0x64006400U;
                unsigned int q1b = ((w >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2b = ((w >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3b = ((w >> 12) & 0x000F000FU) | 0x64006400U;
                half2 d0 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q0b), magic), scale2, bias2);
                half2 d1 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q1b), magic), scale2, bias2);
                half2 d2 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q2b), magic), scale2, bias2);
                half2 d3 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q3b), magic), scale2, bias2);
                half* o = b_dst + wi * 8;
                o[0] = __low2half(d0);  o[1] = __low2half(d1);
                o[2] = __low2half(d2);  o[3] = __low2half(d3);
                o[4] = __high2half(d0); o[5] = __high2half(d1);
                o[6] = __high2half(d2); o[7] = __high2half(d3);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(b_dst + 0) = z;
            *reinterpret_cast<uint4*>(b_dst + 8) = z;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag1;
            wmma::load_matrix_sync(a_frag, &sm.ab.a[wy * 16][kk], 72);
            wmma::load_matrix_sync(b_frag0, &sm.ab.b[wx * 32 + 0][kk], 72);
            wmma::load_matrix_sync(b_frag1, &sm.ab.b[wx * 32 + 16][kk], 72);
            wmma::mma_sync(c_frag[0], a_frag, b_frag0, c_frag[0]);
            wmma::mma_sync(c_frag[1], a_frag, b_frag1, c_frag[1]);
        }

        __syncthreads();
    }

    wmma::store_matrix_sync(&sm.c[wy * 16][wx * 32 + 0], c_frag[0], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.c[wy * 16][wx * 32 + 16], c_frag[1], 64, wmma::mem_row_major);
    __syncthreads();

    if (t_valid) {
        size_t out_row = (size_t)(t_base + r_load) * m;
        #pragma unroll
        for (unsigned int j = 0; j < 16; ++j) {
            unsigned int col = m_base + k_off + j;
            if (col < m) {
                float val = sm.c[r_load][k_off + j];
                if (add_residual) y_out[out_row + col] += val;
                else              y_out[out_row + col] = val;
            }
        }
    }
}

// Tensor Core WMMA FP16 GEMM: Y[T, M] = X[T, K] * W_f16[M, K]^T (for router_f16 and DeltaNet a/b)
// Grid: (ceil(M / 64), ceil(T / 64), 1), Block: (256, 1, 1)
__global__ void q4_prefill_f16_gemm(
    const half* __restrict__ w_f16,
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    unsigned int num_tokens,
    unsigned int m,
    unsigned int k
) {
    union TileSmem {
        struct {
            half a[64][72];
            half b[64][72];
        } ab;
        float c[64][64];
    };
    __shared__ TileSmem sm;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int wy = warp_id >> 1;
    const unsigned int wx = warp_id & 1;

    const unsigned int m_base = blockIdx.x * 64;
    const unsigned int t_base = blockIdx.y * 64;
    if (m_base >= m || t_base >= num_tokens) return;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const unsigned int r_load = tid >> 2;
    const unsigned int c_blk = tid & 3;
    const unsigned int k_off = c_blk * 16;

    const bool t_valid = (t_base + r_load) < num_tokens;
    const bool m_valid = (m_base + r_load) < m;
    const float* x_row_base = x_in + (size_t)(t_base + r_load) * k;
    const half* w_row_base = w_f16 + (size_t)(m_base + r_load) * k;

    for (unsigned int bk = 0; bk < k; bk += 64) {
        half* a_dst = &sm.ab.a[r_load][k_off];
        if (t_valid) {
            const float* xp = x_row_base + bk + k_off;
            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                float4 fv = __ldg(reinterpret_cast<const float4*>(xp + vi * 4));
                fv.x = fmaxf(-65504.0f, fminf(65504.0f, fv.x));
                fv.y = fmaxf(-65504.0f, fminf(65504.0f, fv.y));
                fv.z = fmaxf(-65504.0f, fminf(65504.0f, fv.z));
                fv.w = fmaxf(-65504.0f, fminf(65504.0f, fv.w));
                *reinterpret_cast<half2*>(a_dst + vi * 4 + 0) = __floats2half2_rn(fv.x, fv.y);
                *reinterpret_cast<half2*>(a_dst + vi * 4 + 2) = __floats2half2_rn(fv.z, fv.w);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(a_dst + 0) = z;
            *reinterpret_cast<uint4*>(a_dst + 8) = z;
        }

        half* b_dst = &sm.ab.b[r_load][k_off];
        if (m_valid) {
            const half* wp = w_row_base + bk + k_off;
            *reinterpret_cast<uint4*>(b_dst + 0) = __ldg(reinterpret_cast<const uint4*>(wp + 0));
            *reinterpret_cast<uint4*>(b_dst + 8) = __ldg(reinterpret_cast<const uint4*>(wp + 8));
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(b_dst + 0) = z;
            *reinterpret_cast<uint4*>(b_dst + 8) = z;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag1;
            wmma::load_matrix_sync(a_frag, &sm.ab.a[wy * 16][kk], 72);
            wmma::load_matrix_sync(b_frag0, &sm.ab.b[wx * 32 + 0][kk], 72);
            wmma::load_matrix_sync(b_frag1, &sm.ab.b[wx * 32 + 16][kk], 72);
            wmma::mma_sync(c_frag[0], a_frag, b_frag0, c_frag[0]);
            wmma::mma_sync(c_frag[1], a_frag, b_frag1, c_frag[1]);
        }

        __syncthreads();
    }

    wmma::store_matrix_sync(&sm.c[wy * 16][wx * 32 + 0], c_frag[0], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.c[wy * 16][wx * 32 + 16], c_frag[1], 64, wmma::mem_row_major);
    __syncthreads();

    if (t_valid) {
        size_t out_row = (size_t)(t_base + r_load) * m;
        #pragma unroll
        for (unsigned int j = 0; j < 16; ++j) {
            unsigned int col = m_base + k_off + j;
            if (col < m) {
                y_out[out_row + col] = sm.c[r_load][k_off + j];
            }
        }
    }
}

// Batched PLE Gate + RMSNorm -> adds gated ple_val directly into hidden_hc and writes ple_conv_in!
// Grid: (4, T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_ple_gate(
    Qwen4LayerDesc ld,
    const float* __restrict__ ple_key_raw, // [T, HC_DIM]
    const float* __restrict__ ple_val,     // [T, H]
    float* __restrict__ hidden_hc,         // [T, HC_DIM]
    float* __restrict__ ple_conv_in,       // [T, HC_DIM]
    unsigned int num_tokens
) {
    const unsigned int s = blockIdx.x;
    const unsigned int t = blockIdx.y;
    if (s >= 4U || t >= num_tokens) return;

    __shared__ float red[24];
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    const unsigned int sbase = s * Q4_H;
    const float* pk = ple_key_raw + (size_t)t * Q4_HC_DIM + sbase;
    const float* pv = ple_val + (size_t)t * Q4_H;
    float* hc = hidden_hc + (size_t)t * Q4_HC_DIM + sbase;
    float* cin_dst = ple_conv_in + (size_t)t * Q4_HC_DIM + sbase;

    float ksq = 0.0f, qsq = 0.0f;
    for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
        float kv = pk[i];
        float qv = hc[i];
        ksq += kv * kv;
        qsq += qv * qv;
    }
    ksq = warp_sum_f32(ksq);
    qsq = warp_sum_f32(qsq);
    if (lane == 0) { red[warp] = ksq; red[8 + warp] = qsq; }
    __syncthreads();
    if (warp == 0) {
        float tk = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
        float tq = warp_sum_f32((lane < 8) ? red[8 + lane] : 0.0f);
        if (lane == 0) {
            red[16] = rsqrtf(tk / (float)Q4_H + Q4_RMS_EPS);
            red[17] = rsqrtf(tq / (float)Q4_H + Q4_RMS_EPS);
        }
    }
    __syncthreads();

    float inv_k = red[16], inv_q = red[17];
    float dp = 0.0f;
    for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
        float kn = pk[i] * inv_k * ld.ple_norm_key[sbase + i];
        float qn = hc[i] * inv_q * ld.ple_norm_qry[sbase + i];
        dp += kn * qn;
    }
    dp = warp_sum_f32(dp);
    if (lane == 0) red[warp] = dp;
    __syncthreads();
    if (warp == 0) {
        float td = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
        if (lane == 0) {
            float g_raw = td * rsqrtf((float)Q4_H);
            float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
            red[18] = sigmoid_f32(sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * sgn);
        }
    }
    __syncthreads();

    float gate_val = red[18];
    float gsq = 0.0f;
    for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
        float g = pv[i] * gate_val;
        gsq += g * g;
    }
    gsq = warp_sum_f32(gsq);
    if (lane == 0) red[warp] = gsq;
    __syncthreads();
    if (warp == 0) {
        float tg = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
        if (lane == 0) red[19] = rsqrtf(tg / (float)Q4_H + Q4_RMS_EPS);
    }
    __syncthreads();

    float inv_g = red[19];
    for (unsigned int i = tid; i < Q4_H; i += blockDim.x) {
        float g = pv[i] * gate_val;
        cin_dst[i] = g * inv_g * ld.ple_norm_conv[sbase + i];
        hc[i] += g;
    }
}

// Register-resident sequential PLE dilated conv1d across t = 0..T-1 (reads/writes 9-slot ring ONCE!)
// When `commit_state == 0`, does NOT mutate `ld.ple_conv_state` (for non-mutating speculative verify!).
// Grid: (Q4_HC_DIM / 256, 1, 1), Block: (256, 1, 1)
__global__ void q4_prefill_ple_conv_seq(
    Qwen4LayerDesc ld,
    const float* __restrict__ ple_conv_in, // [T, HC_DIM]
    float* __restrict__ hidden_hc,         // [T, HC_DIM]
    unsigned int num_tokens,
    unsigned int start_pos,
    unsigned int commit_state,
    const unsigned int* __restrict__ dyn_pos
) {
    const unsigned int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= Q4_HC_DIM) return;
    if (dyn_pos != nullptr) start_pos = dyn_pos[0];

    float* state = ld.ple_conv_state + (size_t)ch * 9;
    const float* cw_p = ld.ple_conv_w + (size_t)ch * 4;
    float hist[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) hist[i] = state[i];
    const float cw0 = cw_p[0], cw1 = cw_p[1], cw2 = cw_p[2], cw3 = cw_p[3];

    for (unsigned int t = 0; t < num_tokens; ++t) {
        unsigned int pos = start_pos + t;
        unsigned int r0 = pos % 9U;
        unsigned int r1 = (pos + 3U) % 9U;
        unsigned int r2 = (pos + 6U) % 9U;
        float cin = ple_conv_in[(size_t)t * Q4_HC_DIM + ch];
        float cv = silu_f32(fmaf(hist[r0], cw0, fmaf(hist[r1], cw1, fmaf(hist[r2], cw2, cin * cw3))));
        hist[r0] = cin;
        hidden_hc[(size_t)t * Q4_HC_DIM + ch] += cv;
    }

    if (commit_state != 0U) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) state[i] = hist[i];
    }
}

// Replay commit for PLE dilated conv ring (accepts n_acc tokens after speculative verify)
// Grid: (Q4_HC_DIM / 256, 1, 1), Block: (256, 1, 1)
__global__ void q4_spec_commit_ple(
    Qwen4LayerDesc ld,
    const float* __restrict__ ple_conv_in,
    unsigned int num_accept,
    unsigned int start_pos
) {
    const unsigned int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= Q4_HC_DIM) return;
    float* state = ld.ple_conv_state + (size_t)ch * 9;
    for (unsigned int t = 0; t < num_accept; ++t) {
        unsigned int r0 = (start_pos + t) % 9U;
        state[r0] = ple_conv_in[(size_t)t * Q4_HC_DIM + ch];
    }
}

// Batched Hyper-Connection RMSNorm: Grid: (4, T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_hc_norm(
    const float* __restrict__ hidden_hc,
    const float* __restrict__ norm_w,
    float* __restrict__ hc_normed,
    unsigned int num_tokens
) {
    const unsigned int s = blockIdx.x;
    const unsigned int t = blockIdx.y;
    if (s >= 4U || t >= num_tokens) return;
    __shared__ float red[8];
    const unsigned int sbase = s * Q4_H;
    block_rmsnorm_to_buf(
        hidden_hc + (size_t)t * Q4_HC_DIM + sbase,
        norm_w + sbase,
        hc_normed + (size_t)t * Q4_HC_DIM + sbase,
        Q4_H,
        Q4_RMS_EPS,
        red
    );
}

// Batched HC activation: hc_down_out[T, out_rows] -> hc_w[T, HC_LR] + hc_inject[T, 4]
// Grid: (T, 1, 1), Block: (256, 1, 1)
__global__ void q4_prefill_hc_act(
    const float* __restrict__ hc_down_out,
    float* __restrict__ hc_w,
    float* __restrict__ hc_inject,
    unsigned int num_tokens,
    unsigned int out_rows,
    unsigned int is_final
) {
    const unsigned int t = blockIdx.x;
    if (t >= num_tokens) return;
    const unsigned int tid = threadIdx.x;
    const float* src = hc_down_out + (size_t)t * out_rows;
    float* wd = hc_w + (size_t)t * Q4_HC_LR;
    for (unsigned int c = tid; c < Q4_HC_LR; c += blockDim.x) {
        wd[c] = silu_f32(src[c] * 0.25f);
    }
    if (is_final == 0U && tid < 4U) {
        hc_inject[(size_t)t * 4 + tid] = 2.0f * sigmoid_f32(src[Q4_HC_LR + tid] * 0.25f);
    }
}

// Batched HC stream mix: x_in[t, j] = 0.25 * sum_s sigmoid(hc_up_out[t, s*H+j]) * hc_normed[t, s*H+j]
// Grid: (ceil(H / 256), T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_hc_mix(
    const float* __restrict__ hc_up_out,
    const float* __restrict__ hc_normed,
    float* __restrict__ x_in,
    unsigned int num_tokens
) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int t = blockIdx.y;
    if (j >= Q4_H || t >= num_tokens) return;
    const float* u = hc_up_out + (size_t)t * Q4_HC_DIM;
    const float* n = hc_normed + (size_t)t * Q4_HC_DIM;
    float acc = sigmoid_f32(u[0 * Q4_H + j]) * n[0 * Q4_H + j]
              + sigmoid_f32(u[1 * Q4_H + j]) * n[1 * Q4_H + j]
              + sigmoid_f32(u[2 * Q4_H + j]) * n[2 * Q4_H + j]
              + sigmoid_f32(u[3 * Q4_H + j]) * n[3 * Q4_H + j];
    x_in[(size_t)t * Q4_H + j] = acc * 0.25f;
}

// Batched 4-stream HC residual inject: hidden_hc[t, s*H + j] += sub_out[t, j] * hc_inject[t, s]
// Grid: (ceil(H / 256), T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_hc_inject_add(
    const float* __restrict__ sub_out,
    const float* __restrict__ hc_inject,
    float* __restrict__ hidden_hc,
    unsigned int num_tokens
) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int t = blockIdx.y;
    if (j >= Q4_H || t >= num_tokens) return;
    float v = sub_out[(size_t)t * Q4_H + j];
    const float* inj = hc_inject + (size_t)t * 4;
    float* dst = hidden_hc + (size_t)t * Q4_HC_DIM;
    dst[0 * Q4_H + j] += v * inj[0];
    dst[1 * Q4_H + j] += v * inj[1];
    dst[2 * Q4_H + j] += v * inj[2];
    dst[3 * Q4_H + j] += v * inj[3];
}

// Register-resident sequential DeltaNet recurrence over t = 0..T-1!
// Reads S[128, 128] ONCE from VRAM, runs all T steps in registers, writes S ONCE back to VRAM!
// When `commit_state == 0`, leaves S and conv_state untouched (for speculative verify).
// Grid: (Q4_DN_NV * 2, 1, 1), Block: (256, 1, 1)
__global__ void q4_prefill_deltanet_seq(
    Qwen4LayerDesc ld,
    const float* __restrict__ qkv_batch, // [T, DN_QKV_DIM]
    const float* __restrict__ z_batch,   // [T, DN_VDIM]
    const float* __restrict__ a_batch,   // [T, DN_NV]
    const float* __restrict__ b_batch,   // [T, DN_NV]
    float* __restrict__ head_out_batch,  // [T, DN_VDIM] (nullable when commit-only!)
    float* __restrict__ head_sq4_batch,  // [T, DN_NV * 2] (nullable when commit-only!)
    unsigned int num_tokens,
    unsigned int start_pos,
    unsigned int commit_state,
    const unsigned int* __restrict__ dyn_pos
) {
    const unsigned int slot = blockIdx.x;
    if (slot >= Q4_DN_NV * 2U) return;
    if (dyn_pos != nullptr) start_pos = dyn_pos[0];
    const unsigned int hv = slot >> 1;
    const unsigned int dv_half = slot & 1U;
    const unsigned int dv_base = dv_half * 64U;
    const unsigned int hk = hv / Q4_DN_K_RATIO;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;

    __shared__ float q_s[128];
    __shared__ float k_s[128];
    __shared__ float v_s[64];
    __shared__ float out_s[64];
    __shared__ float red[8];

    float* conv_state = reinterpret_cast<float*>(ld.state0);
    float* s_state    = reinterpret_cast<float*>(ld.state1);

    const unsigned int s0 = start_pos & 3U;
    const unsigned int s1 = (start_pos + 1U) & 3U;
    const unsigned int s2 = (start_pos + 2U) & 3U;

    const unsigned int q_idx = hk * 128U + tid;
    const unsigned int k_idx = (Q4_DN_NK * 128U) + hk * 128U + tid;
    const unsigned int v_idx = (Q4_DN_NK * 256U) + hv * 128U + dv_base + tid;

    float qh0 = 0.0f, qh1 = 0.0f, qh2 = 0.0f, qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f, qw3 = 0.0f;
    float kh0 = 0.0f, kh1 = 0.0f, kh2 = 0.0f, kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
    float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f, vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    if (tid < 128U) {
        const float* q_hist = conv_state + (size_t)q_idx * 4;
        const float* qw = ld.aux0 + (size_t)q_idx * 4;
        qh0 = q_hist[s0]; qh1 = q_hist[s1]; qh2 = q_hist[s2];
        qw0 = qw[0]; qw1 = qw[1]; qw2 = qw[2]; qw3 = qw[3];

        const float* k_hist = conv_state + (size_t)k_idx * 4;
        const float* kw = ld.aux0 + (size_t)k_idx * 4;
        kh0 = k_hist[s0]; kh1 = k_hist[s1]; kh2 = k_hist[s2];
        kw0 = kw[0]; kw1 = kw[1]; kw2 = kw[2]; kw3 = kw[3];
    }
    if (tid < 64U) {
        const float* v_hist = conv_state + (size_t)v_idx * 4;
        const float* vw = ld.aux0 + (size_t)v_idx * 4;
        vh0 = v_hist[s0]; vh1 = v_hist[s1]; vh2 = v_hist[s2];
        vw0 = vw[0]; vw1 = vw[1]; vw2 = vw[2]; vw3 = vw[3];
    }

    float4* S_head = reinterpret_cast<float4*>(s_state + (size_t)hv * (128 * 128));
    float4 sv[8];
    #pragma unroll
    for (unsigned int r = 0; r < 8U; ++r) {
        unsigned int dv = dv_base + warp + r * 8U;
        sv[r] = S_head[dv * 32U + lane];
    }

    const float neg_exp_a = -expf(ld.aux1[hv]);
    const float dtb = ld.aux2[hv];
    const float norm_w_d = (tid < 64U) ? ld.aux3[dv_base + tid] : 0.0f;

    for (unsigned int t = 0; t < num_tokens; ++t) {
        const float* qkv = qkv_batch + (size_t)t * Q4_DN_QKV_DIM;
        if (tid < 128U) {
            float q_new = qkv[q_idx];
            q_s[tid] = silu_f32(fmaf(qh0, qw0, fmaf(qh1, qw1, fmaf(qh2, qw2, q_new * qw3))));
            qh0 = qh1; qh1 = qh2; qh2 = q_new;

            float k_new = qkv[k_idx];
            k_s[tid] = silu_f32(fmaf(kh0, kw0, fmaf(kh1, kw1, fmaf(kh2, kw2, k_new * kw3))));
            kh0 = kh1; kh1 = kh2; kh2 = k_new;
        }
        if (tid < 64U) {
            float v_new = qkv[v_idx];
            v_s[tid] = silu_f32(fmaf(vh0, vw0, fmaf(vh1, vw1, fmaf(vh2, vw2, v_new * vw3))));
            vh0 = vh1; vh1 = vh2; vh2 = v_new;
        }
        __syncthreads();

        if (warp < 4U) {
            float qsq = warp_sum_f32(q_s[tid] * q_s[tid]);
            float ksq = warp_sum_f32(k_s[tid] * k_s[tid]);
            if (lane == 0) { red[warp] = qsq; red[4 + warp] = ksq; }
        }
        __syncthreads();
        if (tid == 0) {
            float tq = (red[0] + red[1]) + (red[2] + red[3]);
            float tk = (red[4] + red[5]) + (red[6] + red[7]);
            red[0] = rsqrtf(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
            red[1] = rsqrtf(tk / 128.0f + 1e-6f) * rsqrtf(128.0f);
        }
        __syncthreads();
        if (tid < 128U) {
            q_s[tid] *= red[0];
            k_s[tid] *= red[1];
        }
        __syncthreads();

        const float g = expf(neg_exp_a * softplus_f32(a_batch[(size_t)t * Q4_DN_NV + hv] + dtb));
        const float beta = sigmoid_f32(b_batch[(size_t)t * Q4_DN_NV + hv]);
        const float4 q4 = reinterpret_cast<const float4*>(q_s)[lane];
        const float4 k4 = reinterpret_cast<const float4*>(k_s)[lane];

        #pragma unroll
        for (unsigned int r = 0; r < 8U; ++r) {
            unsigned int dl = warp + r * 8U;
            sv[r].x *= g; sv[r].y *= g; sv[r].z *= g; sv[r].w *= g;
            float kv_mem = warp_sum_f32(sv[r].x * k4.x + sv[r].y * k4.y + sv[r].z * k4.z + sv[r].w * k4.w);
            float delta = (v_s[dl] - kv_mem) * beta;
            sv[r].x = fmaf(k4.x, delta, sv[r].x);
            sv[r].y = fmaf(k4.y, delta, sv[r].y);
            sv[r].z = fmaf(k4.z, delta, sv[r].z);
            sv[r].w = fmaf(k4.w, delta, sv[r].w);
            float o_val = warp_sum_f32(sv[r].x * q4.x + sv[r].y * q4.y + sv[r].z * q4.z + sv[r].w * q4.w);
            if (lane == 0) out_s[dl] = o_val;
        }
        __syncthreads();

        if (head_out_batch != nullptr) {
            if (warp < 2U) {
                unsigned int d = dv_base + tid;
                unsigned int idx = hv * 128U + d;
                float ov = out_s[tid];
                float sq32 = warp_sum_f32(ov * ov);
                if (lane == 0) red[warp] = sq32;
                float zv = z_batch[(size_t)t * Q4_DN_VDIM + idx];
                float gate_act = (Q4_OUTPUT_GATE_SIGMOID != 0) ? sigmoid_f32(zv) : silu_f32(zv);
                head_out_batch[(size_t)t * Q4_DN_VDIM + idx] = ov * norm_w_d * gate_act;
            }
            __syncthreads();
            if (tid == 0) {
                head_sq4_batch[(size_t)t * (Q4_DN_NV * 2U) + hv * 2U + dv_half] = red[0] + red[1];
            }
            __syncthreads();
        }
    }

    // Write back final S_head and race-free v_hist ONCE when commit_state != 0!
    if (commit_state != 0U) {
        #pragma unroll
        for (unsigned int r = 0; r < 8U; ++r) {
            unsigned int dv = dv_base + warp + r * 8U;
            S_head[dv * 32U + lane] = sv[r];
        }
        if (tid < 64U) {
            unsigned int end_pos = start_pos + num_tokens;
            float* v_hist = conv_state + (size_t)v_idx * 4;
            v_hist[end_pos & 3U] = vh0;
            v_hist[(end_pos + 1U) & 3U] = vh1;
            v_hist[(end_pos + 2U) & 3U] = vh2;
        }
    }
}

// Race-free q/k conv ring update after q4_prefill_deltanet_seq!
// Grid: (Q4_DN_NK, 1, 1), Block: (128, 1, 1)
__global__ void q4_prefill_dn_conv_qk_commit(
    Qwen4LayerDesc ld,
    const float* __restrict__ qkv_batch,
    unsigned int num_tokens,
    unsigned int start_pos
) {
    const unsigned int hk = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    if (hk >= Q4_DN_NK || tid >= 128U) return;
    float* conv_state = reinterpret_cast<float*>(ld.state0);
    const unsigned int q_idx = hk * 128U + tid;
    const unsigned int k_idx = (Q4_DN_NK * 128U) + hk * 128U + tid;
    float* q_hist = conv_state + (size_t)q_idx * 4;
    float* k_hist = conv_state + (size_t)k_idx * 4;

    unsigned int t0 = (num_tokens > 4U) ? (num_tokens - 4U) : 0U;
    for (unsigned int t = t0; t < num_tokens; ++t) {
        unsigned int sw = (start_pos + t + 3U) & 3U;
        const float* qkv = qkv_batch + (size_t)t * Q4_DN_QKV_DIM;
        q_hist[sw] = qkv[q_idx];
        k_hist[sw] = qkv[k_idx];
    }
}

// Batched DeltaNet per-head RMSNorm finalize: Grid: (ceil(DN_VDIM / 256), T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_dn_norm_out(
    const float* __restrict__ head_out_batch,
    const float* __restrict__ head_sq4_batch,
    float* __restrict__ attn_out_batch,
    unsigned int num_tokens
) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int t = blockIdx.y;
    if (idx >= Q4_DN_VDIM || t >= num_tokens) return;
    const unsigned int hv = idx >> 7;
    const float* sqp = head_sq4_batch + (size_t)t * (Q4_DN_NV * 2U);
    float sq = sqp[hv * 2U] + sqp[hv * 2U + 1U];
    attn_out_batch[(size_t)t * Q4_DN_VDIM + idx] = head_out_batch[(size_t)t * Q4_DN_VDIM + idx] * rsqrtf(sq / 128.0f + Q4_RMS_EPS);
}

// Batched Full-Attention Q/K RMSNorm + partial RoPE + FP16 KV write + QSA raw_k & idx_q_rope!
// Grid: (Q4_FA_NH + Q4_FA_NKV + 1, T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_fa_prep(
    Qwen4LayerDesc ld,
    Qwen4ModelDesc model,
    const float* __restrict__ qkv_batch,   // [T, FA_QRAW_DIM]
    const float* __restrict__ k_tmp_batch, // [T, FA_KVDIM]
    const float* __restrict__ v_tmp_batch, // [T, FA_KVDIM]
    const float* __restrict__ idx_qk_batch,// [T, IDX_QK_DIM]
    float* __restrict__ q_rope_batch,      // [T, FA_Q_DIM]
    float* __restrict__ idx_q_rope_batch,  // [T, IDX_NH * IDX_HD]
    unsigned int num_tokens,
    unsigned int start_pos,
    const unsigned int* __restrict__ dyn_pos
) {
    const unsigned int work = blockIdx.x;
    const unsigned int t = blockIdx.y;
    if (t >= num_tokens) return;
    if (dyn_pos != nullptr) start_pos = dyn_pos[0];
    const unsigned int pos = start_pos + t;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;

    __shared__ float svec[256];
    __shared__ float red[8];

    if (work < Q4_FA_NH + Q4_FA_NKV) {
        const bool is_q = (work < Q4_FA_NH);
        const unsigned int h = is_q ? work : (work - Q4_FA_NH);
        float v = is_q
            ? qkv_batch[(size_t)t * Q4_FA_QRAW_DIM + h * (Q4_FA_HD * 2U) + tid]
            : k_tmp_batch[(size_t)t * Q4_FA_KVDIM + h * Q4_FA_HD + tid];
        float sq = warp_sum_f32(v * v);
        if (lane == 0) red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
            if (lane == 0) red[0] = rsqrtf(tot / (float)Q4_FA_HD + Q4_RMS_EPS);
        }
        __syncthreads();
        float nw = is_q ? ld.aux0[tid] : ld.aux1[tid];
        svec[tid] = v * red[0] * nw;
        __syncthreads();

        float out_v = svec[tid];
        if (tid < Q4_ROPE_HALF) {
            float ang = (float)pos * model.rope_inv_freq[tid];
            out_v = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
        } else if (tid < Q4_ROTARY_DIM) {
            unsigned int idx = tid - Q4_ROPE_HALF;
            float ang = (float)pos * model.rope_inv_freq[idx];
            out_v = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
        }
        if (is_q) {
            q_rope_batch[(size_t)t * Q4_FA_Q_DIM + h * Q4_FA_HD + tid] = out_v;
        } else {
            half* k_cache = reinterpret_cast<half*>(ld.state0);
            half* v_cache = reinterpret_cast<half*>(ld.state1);
            size_t coff = (size_t)pos * Q4_FA_KVDIM + h * Q4_FA_HD + tid;
            k_cache[coff] = __float2half(out_v);
            v_cache[coff] = __float2half(v_tmp_batch[(size_t)t * Q4_FA_KVDIM + h * Q4_FA_HD + tid]);
        }
    } else if (work == Q4_FA_NH + Q4_FA_NKV) {
        const float* iqk = idx_qk_batch + (size_t)t * Q4_IDX_QK_DIM;
        if (tid < Q4_IDX_HD) {
            half* idx_raw_k = reinterpret_cast<half*>(ld.state2);
            idx_raw_k[(size_t)pos * Q4_IDX_HD + tid] = __float2half(iqk[Q4_IDX_NH * Q4_IDX_HD + tid]);
        }
        if (pos + 1U > Q4_IDX_BUDGET) {
            float* iq_dst = idx_q_rope_batch + (size_t)t * (Q4_IDX_NH * Q4_IDX_HD);
            for (unsigned int h = 0; h < Q4_IDX_NH; ++h) {
                float qv = (tid < Q4_IDX_HD) ? iqk[h * Q4_IDX_HD + tid] : 0.0f;
                if (tid < Q4_IDX_HD) {
                    float qsq = warp_sum_f32(qv * qv);
                    if (lane == 0) red[warp] = qsq;
                }
                __syncthreads();
                if (tid == 0) {
                    float tot = (red[0] + red[1]) + (red[2] + red[3]);
                    red[0] = rsqrtf(tot / (float)Q4_IDX_HD + Q4_RMS_EPS);
                }
                __syncthreads();
                if (tid < Q4_IDX_HD) svec[tid] = qv * red[0] * ld.aux2[tid];
                __syncthreads();
                if (tid < Q4_IDX_HD) {
                    float ov = svec[tid];
                    if (tid < Q4_ROPE_HALF) {
                        float ang = (float)pos * model.rope_inv_freq[tid];
                        ov = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
                    } else if (tid < Q4_ROTARY_DIM) {
                        unsigned int idx = tid - Q4_ROPE_HALF;
                        float ang = (float)pos * model.rope_inv_freq[idx];
                        ov = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
                    }
                    iq_dst[h * Q4_IDX_HD + tid] = ov;
                }
                __syncthreads();
            }
        }
    }
}

// Finalize all completed 4-token QSA blocks [first_blk .. first_blk + num_blks) into idx_blk_k!
// Grid: (num_blks, 1, 1), Block: (128, 1, 1)
__global__ void q4_prefill_fa_idx_blocks(
    Qwen4LayerDesc ld,
    Qwen4ModelDesc model,
    unsigned int first_blk,
    unsigned int num_blks
) {
    if (blockIdx.x >= num_blks) return;
    const unsigned int blk = first_blk + blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    __shared__ float svec[128];
    __shared__ float red[4];

    const half* idx_raw_k = reinterpret_cast<const half*>(ld.state2);
    half* idx_blk_k = reinterpret_cast<half*>(ld.state3);
    size_t b0 = (size_t)(blk * Q4_IDX_COMPRESS) * Q4_IDX_HD + tid;
    float pooled = 0.25f * (__half2float(idx_raw_k[b0])
                          + __half2float(idx_raw_k[b0 + Q4_IDX_HD])
                          + __half2float(idx_raw_k[b0 + 2 * Q4_IDX_HD])
                          + __half2float(idx_raw_k[b0 + 3 * Q4_IDX_HD]));
    float psq = warp_sum_f32(pooled * pooled);
    if (lane == 0) red[warp] = psq;
    svec[tid] = pooled;
    __syncthreads();
    if (tid == 0) {
        float tot = (red[0] + red[1]) + (red[2] + red[3]);
        red[0] = rsqrtf(tot / (float)Q4_IDX_HD + Q4_RMS_EPS);
    }
    __syncthreads();
    svec[tid] = svec[tid] * red[0] * ld.aux3[tid];
    __syncthreads();

    float blk_pos = (float)(blk * Q4_IDX_COMPRESS);
    float ov = svec[tid];
    if (tid < Q4_ROPE_HALF) {
        float ang = blk_pos * model.rope_inv_freq[tid];
        ov = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
    } else if (tid < Q4_ROTARY_DIM) {
        unsigned int idx = tid - Q4_ROPE_HALF;
        float ang = blk_pos * model.rope_inv_freq[idx];
        ov = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
    }
    idx_blk_k[(size_t)blk * Q4_IDX_HD + tid] = __float2half(ov);
}

// Batched QSA scoring for tokens with seq_len > Q4_IDX_BUDGET.
// When `fb_limit != 0` (speculative verify), blocks >= `fb_limit` (= start_pos / 4) are unfinalized -> 1e30f!
// Grid: (ceil(max_nblk / 8), T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_fa_qsa_score(
    Qwen4LayerDesc ld,
    const float* __restrict__ idx_q_rope_batch,
    float* __restrict__ qsa_scores_batch, // [T, max_blocks]
    unsigned int num_tokens,
    unsigned int start_pos,
    unsigned int max_blocks,
    unsigned int fb_limit,
    const unsigned int* __restrict__ dyn_pos
) {
    const unsigned int t = blockIdx.y;
    if (t >= num_tokens) return;
    if (dyn_pos != nullptr) { start_pos = dyn_pos[0]; fb_limit = dyn_pos[1]; }
    const unsigned int seq_len = start_pos + t + 1U;
    if (seq_len <= Q4_IDX_BUDGET) return;
    const unsigned int n_blocks = (seq_len - 1U) / Q4_IDX_COMPRESS; // candidates before the current token's (always-local) block
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int blk = blockIdx.x * 8U + warp;
    if (blk >= n_blocks) return;

    float sc_val = 1e30f;
    if (fb_limit == 0U || blk < fb_limit) {
        const half* idx_blk_k = reinterpret_cast<const half*>(ld.state3);
        const float* iq = idx_q_rope_batch + (size_t)t * (Q4_IDX_NH * Q4_IDX_HD);
        uint2 kv = __ldg(reinterpret_cast<const uint2*>(idx_blk_k + (size_t)blk * Q4_IDX_HD + lane * 4));
        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
        float sum_h = 0.0f;
        #pragma unroll
        for (unsigned int h = 0; h < Q4_IDX_NH; ++h) {
            float4 q4 = reinterpret_cast<const float4*>(iq + h * Q4_IDX_HD)[lane];
            float dp = warp_sum_f32(q4.x * k0.x + q4.y * k0.y + q4.z * k1.x + q4.w * k1.y);
            sum_h += fmaxf(dp, 0.0f);
        }
        sc_val = sum_h * rsqrtf((float)Q4_IDX_HD);
    }
    if (lane == 0) {
        qsa_scores_batch[(size_t)t * max_blocks + blk] = sc_val;
    }
}

// Batched QSA top-K radix selection: Grid: (T, 1, 1), Block: (256, 1, 1)
__global__ void q4_prefill_fa_qsa_topk(
    const float* __restrict__ qsa_scores_batch,
    unsigned int* __restrict__ qsa_blocks_batch, // [T, Q4_IDX_TOPK]
    unsigned int num_tokens,
    unsigned int start_pos,
    unsigned int max_blocks,
    const unsigned int* __restrict__ dyn_pos
) {
    const unsigned int t = blockIdx.x;
    if (t >= num_tokens) return;
    if (dyn_pos != nullptr) start_pos = dyn_pos[0];
    const unsigned int seq_len = start_pos + t + 1U;
    if (seq_len <= Q4_IDX_BUDGET) return;
    const unsigned int n_blocks = (seq_len - 1U) / Q4_IDX_COMPRESS; // candidates before the current token's (always-local) block
    __shared__ unsigned int s_raw[272];
    const unsigned int tid = threadIdx.x;
    q4_radix_topk_block(
        qsa_scores_batch + (size_t)t * max_blocks,
        n_blocks,
        qsa_blocks_batch + (size_t)t * Q4_IDX_TOPK,
        s_raw,
        tid,
        tid >> 5,
        tid & 31
    );
}

// Batched Causal GQA + Output Sigmoid Gate (supports dense & QSA > 2048!)
// Grid: (Q4_FA_NH, T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_fa_attn(
    Qwen4LayerDesc ld,
    const float* __restrict__ q_rope_batch,
    const float* __restrict__ qkv_batch,
    const unsigned int* __restrict__ qsa_blocks_batch,
    float* __restrict__ attn_out_batch,
    unsigned int num_tokens,
    unsigned int start_pos,
    const unsigned int* __restrict__ dyn_pos
) {
    const unsigned int hq = blockIdx.x;
    const unsigned int t_tok = blockIdx.y;
    if (hq >= Q4_FA_NH || t_tok >= num_tokens) return;
    if (dyn_pos != nullptr) start_pos = dyn_pos[0];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    const unsigned int hkv = hq / Q4_FA_GQA;
    const unsigned int seq_len = start_pos + t_tok + 1U;
    const bool use_qsa = (seq_len > Q4_IDX_BUDGET);
    const unsigned int n_blocks = (seq_len - 1U) / Q4_IDX_COMPRESS; // candidates before the current token's (always-local) block
    const float attn_scale = rsqrtf((float)Q4_FA_HD);

    __shared__ float svec[8 * Q4_FA_HD];
    __shared__ float red[16];

    const half* k_cache = reinterpret_cast<const half*>(ld.state0);
    const half* v_cache = reinterpret_cast<const half*>(ld.state1);
    const unsigned int* qsa_blks = qsa_blocks_batch + (size_t)t_tok * Q4_IDX_TOPK;

    const float4* qp = reinterpret_cast<const float4*>(q_rope_batch + (size_t)t_tok * Q4_FA_Q_DIM + hq * Q4_FA_HD + lane * 8);
    const float4 q0 = qp[0], q1 = qp[1];

    float m_local = -1e30f;
    float l_local = 0.0f;
    float a[8] = {0,0,0,0,0,0,0,0};

    unsigned int total_steps_kv = use_qsa ? ((Q4_IDX_TOPK + 1U) * Q4_IDX_COMPRESS) : seq_len;
    for (unsigned int idx = warp; idx < total_steps_kv; idx += 8U) {
        unsigned int kv_t = idx;
        if (use_qsa) {
            unsigned int b_slot = idx / Q4_IDX_COMPRESS;
            unsigned int b_off = idx % Q4_IDX_COMPRESS;
            unsigned int blk_id = (b_slot < Q4_IDX_TOPK) ? qsa_blks[b_slot] : n_blocks;
            kv_t = blk_id * Q4_IDX_COMPRESS + b_off;
            if (kv_t >= seq_len) continue;
        }
        size_t off = (size_t)kv_t * Q4_FA_KVDIM + hkv * Q4_FA_HD + lane * 8;
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&kv.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2*>(&kv.w));
        float dot_k = (q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y)
                    + (q1.x * k2.x + q1.y * k2.y + q1.z * k3.x + q1.w * k3.y);
        float score = warp_sum_f32(dot_k) * attn_scale;

        float m_new = fmaxf(m_local, score);
        float alpha = (l_local == 0.0f) ? 0.0f : expf(m_local - m_new);
        float p = expf(score - m_new);
        l_local = l_local * alpha + p;

        uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
        float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2*>(&vv.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2*>(&vv.w));
        a[0] = fmaf(p, v0.x, a[0] * alpha); a[1] = fmaf(p, v0.y, a[1] * alpha);
        a[2] = fmaf(p, v1.x, a[2] * alpha); a[3] = fmaf(p, v1.y, a[3] * alpha);
        a[4] = fmaf(p, v2.x, a[4] * alpha); a[5] = fmaf(p, v2.y, a[5] * alpha);
        a[6] = fmaf(p, v3.x, a[6] * alpha); a[7] = fmaf(p, v3.y, a[7] * alpha);
        m_local = m_new;
    }

    if (lane == 0) { red[warp] = m_local; red[8 + warp] = l_local; }
    float* dst_s = svec + warp * Q4_FA_HD + lane * 8;
    #pragma unroll
    for (int di = 0; di < 8; ++di) dst_s[di] = a[di];
    __syncthreads();

    float m_all = -1e30f;
    #pragma unroll
    for (unsigned int w = 0; w < 8; ++w) {
        if (red[8 + w] > 0.0f) m_all = fmaxf(m_all, red[w]);
    }
    float l_all = 0.0f, val_sum = 0.0f;
    #pragma unroll
    for (unsigned int w = 0; w < 8; ++w) {
        if (red[8 + w] > 0.0f) {
            float sw = expf(red[w] - m_all);
            l_all += red[8 + w] * sw;
            val_sum += svec[w * Q4_FA_HD + tid] * sw;
        }
    }
    float out_val = (l_all > 0.0f) ? (val_sum / l_all) : 0.0f;
    float gate = sigmoid_f32(qkv_batch[(size_t)t_tok * Q4_FA_QRAW_DIM + hq * (Q4_FA_HD * 2U) + Q4_FA_HD + tid]);
    attn_out_batch[(size_t)t_tok * Q4_FA_Q_DIM + hq * Q4_FA_HD + tid] = out_val * gate;
}

// Batched Shared-Expert SwiGLU * shared_w[t]: Grid: (ceil(MOE_I / 256), T, 1), Block: (256, 1, 1)
__global__ void q4_prefill_swiglu_scaled(
    const float* __restrict__ gate_buf,
    const float* __restrict__ up_buf,
    const float* __restrict__ shared_w,
    float* __restrict__ inter_out,
    unsigned int num_tokens
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int t = blockIdx.y;
    if (i >= Q4_MOE_I || t >= num_tokens) return;
    size_t idx = (size_t)t * Q4_MOE_I + i;
    inter_out[idx] = silu_f32(gate_buf[idx]) * up_buf[idx] * shared_w[t];
}

// Zero-sync GPU MoE Top-K router + expert-grouped 16-token tile builder!
// Grid: (1, 1, 1), Block: (256, 1, 1)
__global__ void q4_prefill_moe_route_group(
    const float* __restrict__ router_all, // [T, NUM_EXPERTS + 1]
    unsigned int* __restrict__ top_ids,   // [T, TOP_K]
    float* __restrict__ top_w,            // [T, TOP_K]
    float* __restrict__ shared_w,         // [T]
    unsigned int* __restrict__ exp_counts,// [NUM_EXPERTS]
    unsigned int* __restrict__ exp_offsets,// [NUM_EXPERTS + 1]
    unsigned int* __restrict__ sorted_toks,// [T * TOP_K]
    float* __restrict__ sorted_w,         // [T * TOP_K]
    unsigned int* __restrict__ tile_exp,  // [max_tiles]
    unsigned int* __restrict__ tile_off,  // [max_tiles]
    unsigned int* __restrict__ tile_cnt,  // [max_tiles]
    unsigned int* __restrict__ num_tiles_out, // [1]
    unsigned int num_tokens
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;

    __shared__ unsigned int s_cnt[512];
    __shared__ unsigned int s_off[512];

    // 1. Zero expert counts in shared memory (0 global traffic!)
    for (unsigned int e = tid; e < Q4_NUM_EXPERTS; e += blockDim.x) {
        s_cnt[e] = 0U;
    }
    __syncthreads();

    // 2. Exact deterministic top-K per token (8 warps process tokens in parallel!)
    for (unsigned int t = warp; t < num_tokens; t += 8U) {
        const float* rl = router_all + (size_t)t * (Q4_NUM_EXPERTS + 1U);
        float my_vals[16];
        unsigned int my_ids[16];
        unsigned int cnt = 0;
        for (unsigned int e = lane; e < Q4_NUM_EXPERTS; e += 32U) {
            my_vals[cnt] = rl[e];
            my_ids[cnt] = e;
            cnt++;
        }
        float best_v[Q4_TOP_K];
        unsigned int best_i[Q4_TOP_K];
        for (unsigned int k = 0; k < Q4_TOP_K; ++k) {
            float bv = -1e30f;
            unsigned int bi = 0xFFFFFFFFU;
            unsigned int bk = 0;
            for (unsigned int c = 0; c < cnt; ++c) {
                if (my_vals[c] > bv || (my_vals[c] == bv && my_ids[c] < bi)) {
                    bv = my_vals[c]; bi = my_ids[c]; bk = c;
                }
            }
            float v = bv;
            unsigned int idx = bi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffU, v, off);
                unsigned int oi = __shfl_xor_sync(0xffffffffU, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) { best_v[k] = v; best_i[k] = idx; }
            if (bi == idx && bv == v && cnt > 0) my_vals[bk] = -1e30f;
        }
        if (lane == 0) {
            float m = best_v[0];
            float wsum = 0.0f;
            float exps[Q4_TOP_K];
            for (unsigned int k = 0; k < Q4_TOP_K; ++k) {
                exps[k] = expf(best_v[k] - m);
                wsum += exps[k];
            }
            float inv_w = 1.0f / wsum;
            for (unsigned int k = 0; k < Q4_TOP_K; ++k) {
                top_ids[(size_t)t * Q4_TOP_K + k] = best_i[k];
                top_w[(size_t)t * Q4_TOP_K + k] = exps[k] * inv_w;
                atomicAdd(&s_cnt[best_i[k]], 1U);
            }
            shared_w[t] = sigmoid_f32(rl[Q4_NUM_EXPERTS]);
        }
    }
    __syncthreads();

    // 3. Exclusive prefix sum in shared memory & emit 16-token tiles
    if (tid == 0) {
        unsigned int off = 0;
        unsigned int nt = 0;
        for (unsigned int e = 0; e < Q4_NUM_EXPERTS; ++e) {
            unsigned int c = s_cnt[e];
            s_off[e] = off;
            unsigned int pos = off;
            unsigned int rem = c;
            while (rem > 0U) {
                unsigned int chunk = (rem > 16U) ? 16U : rem;
                tile_exp[nt] = e;
                tile_off[nt] = pos;
                tile_cnt[nt] = chunk;
                nt++;
                pos += chunk;
                rem -= chunk;
            }
            off += c;
            s_cnt[e] = 0U; // reset to use as smem scatter cursor!
        }
        *num_tiles_out = nt;
    }
    __syncthreads();

    // 4. Scatter (tok, weight) pairs into expert-contiguous sorted arrays using smem atomics!
    const unsigned int total_pairs = num_tokens * Q4_TOP_K;
    for (unsigned int p = tid; p < total_pairs; p += blockDim.x) {
        unsigned int t = p / Q4_TOP_K;
        unsigned int eid = top_ids[p];
        float w = top_w[p];
        unsigned int local_slot = atomicAdd(&s_cnt[eid], 1U);
        unsigned int dst = s_off[eid] + local_slot;
        sorted_toks[dst] = t;
        sorted_w[dst] = w;
    }
}

// Grouped Routed MoE Gate + Up + SwiGLU using 16x16x16 Tensor Core WMMA (reads each expert weight ONCE per tile!)
// Grid: (ceil(MOE_I / 64), max_tiles, 1), Block: (128, 1, 1) (4 warps covering 16x64)
__global__ void q4_prefill_moe_grouped_gu(
    Q4Mat sw_gate,
    Q4Mat sw_up,
    const float* __restrict__ x_in,          // [T, H]
    const unsigned int* __restrict__ sorted_toks,
    const unsigned int* __restrict__ tile_exp,
    const unsigned int* __restrict__ tile_off,
    const unsigned int* __restrict__ tile_cnt,
    const unsigned int* __restrict__ num_tiles_ptr,
    float* __restrict__ inter_routed         // [T * TOP_K, MOE_I]
) {
    const unsigned int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_ptr) return;
    const unsigned int m_base = blockIdx.x * 64;
    if (m_base >= Q4_MOE_I) return;

    const unsigned int eid = tile_exp[tile_idx];
    const unsigned int t_off = tile_off[tile_idx];
    const unsigned int t_cnt = tile_cnt[tile_idx]; // 1..16

    union TileSmem16 {
        struct {
            half a[16][72];
            half b[64][72];
        } ab;
        struct {
            float g[16][64];
            float u[16][64];
        } cu;
    };
    __shared__ TileSmem16 sm;

    const unsigned int tid = threadIdx.x; // 0..127
    const unsigned int warp_id = tid >> 5; // 0..3 -> 16 cols of M each
    const unsigned int r_a = tid >> 3;     // 0..15 (token slot in tile)
    const unsigned int c_a = (tid & 7) * 8;// 0,8,..,56
    const unsigned int r_b = tid >> 1;     // 0..63 (row in 64-row block)
    const unsigned int half_b = tid & 1;   // 0..1 (32 elements per half-group)

    const bool a_valid = (r_a < t_cnt);
    const unsigned int tok_id = a_valid ? sorted_toks[t_off + r_a] : 0U;
    const float* x_row = x_in + (size_t)tok_id * Q4_H;

    const bool b_valid = (m_base + r_b) < Q4_MOE_I;
    const size_t erow = (size_t)eid * Q4_MOE_I + (m_base + r_b);
    const unsigned int u4_per_row = Q4_H >> 5;
    const unsigned int groups = Q4_H >> 6;
    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);

    const uint4* g_w_row = sw_gate.w_u4 + erow * u4_per_row;
    const unsigned int* g_sb_row = sw_gate.sb_bf16 + erow * groups;
    const uint4* u_w_row = sw_up.w_u4 + erow * u4_per_row;
    const unsigned int* u_sb_row = sw_up.sb_bf16 + erow * groups;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_gate;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_up;
    wmma::fill_fragment(c_gate, 0.0f);
    wmma::fill_fragment(c_up, 0.0f);

    for (unsigned int bk = 0; bk < Q4_H; bk += 64) {
        // Load A[16][64] ONCE (reused for BOTH gate and up!)
        half* a_dst = &sm.ab.a[r_a][c_a];
        if (a_valid) {
            const float* xp = x_row + bk + c_a;
            float4 f0 = __ldg(reinterpret_cast<const float4*>(xp + 0));
            float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            f0.x = fmaxf(-65504.0f, fminf(65504.0f, f0.x));
            f0.y = fmaxf(-65504.0f, fminf(65504.0f, f0.y));
            f0.z = fmaxf(-65504.0f, fminf(65504.0f, f0.z));
            f0.w = fmaxf(-65504.0f, fminf(65504.0f, f0.w));
            f1.x = fmaxf(-65504.0f, fminf(65504.0f, f1.x));
            f1.y = fmaxf(-65504.0f, fminf(65504.0f, f1.y));
            f1.z = fmaxf(-65504.0f, fminf(65504.0f, f1.z));
            f1.w = fmaxf(-65504.0f, fminf(65504.0f, f1.w));
            *reinterpret_cast<half2*>(a_dst + 0) = __floats2half2_rn(f0.x, f0.y);
            *reinterpret_cast<half2*>(a_dst + 2) = __floats2half2_rn(f0.z, f0.w);
            *reinterpret_cast<half2*>(a_dst + 4) = __floats2half2_rn(f1.x, f1.y);
            *reinterpret_cast<half2*>(a_dst + 6) = __floats2half2_rn(f1.z, f1.w);
        } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0, 0, 0, 0);
        }

        // Dequant sw_gate[64][64] -> sm.ab.b
        unsigned int grp = bk >> 6;
        half* b_dst = &sm.ab.b[r_b][half_b * 32];
        if (b_valid) {
            uint4 pw = __ldg(g_w_row + grp * 2 + half_b);
            float2 sbf = unpack_bf16_sb(__ldg(g_sb_row + grp));
            half2 scale2 = __floats2half2_rn(sbf.x, sbf.x);
            half2 bias2 = __floats2half2_rn(sbf.y, sbf.y);
            unsigned int ws[4] = { pw.x, pw.y, pw.z, pw.w };
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int w = ws[wi];
                unsigned int q0b = (w & 0x000F000FU) | 0x64006400U;
                unsigned int q1b = ((w >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2b = ((w >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3b = ((w >> 12) & 0x000F000FU) | 0x64006400U;
                half2 d0 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q0b), magic), scale2, bias2);
                half2 d1 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q1b), magic), scale2, bias2);
                half2 d2 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q2b), magic), scale2, bias2);
                half2 d3 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q3b), magic), scale2, bias2);
                half* o = b_dst + wi * 8;
                o[0] = __low2half(d0);  o[1] = __low2half(d1);
                o[2] = __low2half(d2);  o[3] = __low2half(d3);
                o[4] = __high2half(d0); o[5] = __high2half(d1);
                o[6] = __high2half(d2); o[7] = __high2half(d3);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(b_dst + 0) = z;
            *reinterpret_cast<uint4*>(b_dst + 8) = z;
            *reinterpret_cast<uint4*>(b_dst + 16) = z;
            *reinterpret_cast<uint4*>(b_dst + 24) = z;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &sm.ab.a[0][kk], 72);
            wmma::load_matrix_sync(b_frag, &sm.ab.b[warp_id * 16][kk], 72);
            wmma::mma_sync(c_gate, a_frag, b_frag, c_gate);
        }
        __syncthreads();

        // Dequant sw_up[64][64] -> sm.ab.b (reusing sm.ab.a!)
        if (b_valid) {
            uint4 pw = __ldg(u_w_row + grp * 2 + half_b);
            float2 sbf = unpack_bf16_sb(__ldg(u_sb_row + grp));
            half2 scale2 = __floats2half2_rn(sbf.x, sbf.x);
            half2 bias2 = __floats2half2_rn(sbf.y, sbf.y);
            unsigned int ws[4] = { pw.x, pw.y, pw.z, pw.w };
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int w = ws[wi];
                unsigned int q0b = (w & 0x000F000FU) | 0x64006400U;
                unsigned int q1b = ((w >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2b = ((w >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3b = ((w >> 12) & 0x000F000FU) | 0x64006400U;
                half2 d0 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q0b), magic), scale2, bias2);
                half2 d1 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q1b), magic), scale2, bias2);
                half2 d2 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q2b), magic), scale2, bias2);
                half2 d3 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q3b), magic), scale2, bias2);
                half* o = b_dst + wi * 8;
                o[0] = __low2half(d0);  o[1] = __low2half(d1);
                o[2] = __low2half(d2);  o[3] = __low2half(d3);
                o[4] = __high2half(d0); o[5] = __high2half(d1);
                o[6] = __high2half(d2); o[7] = __high2half(d3);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &sm.ab.a[0][kk], 72);
            wmma::load_matrix_sync(b_frag, &sm.ab.b[warp_id * 16][kk], 72);
            wmma::mma_sync(c_up, a_frag, b_frag, c_up);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&sm.cu.g[0][warp_id * 16], c_gate, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.cu.u[0][warp_id * 16], c_up, 64, wmma::mem_row_major);
    __syncthreads();

    if (a_valid) {
        size_t out_row = (size_t)(t_off + r_a) * Q4_MOE_I;
        #pragma unroll
        for (unsigned int j = 0; j < 8; ++j) {
            unsigned int col = m_base + c_a + j;
            if (col < Q4_MOE_I) {
                inter_routed[out_row + col] = silu_f32(sm.cu.g[r_a][c_a + j]) * sm.cu.u[r_a][c_a + j];
            }
        }
    }
}

// Grouped Routed MoE Down using 16x16x16 Tensor Core WMMA + weighted atomicAdd into sub_out[T, H]!
// Grid: (ceil(H / 64), max_tiles, 1), Block: (128, 1, 1)
__global__ void q4_prefill_moe_grouped_down(
    Q4Mat sw_down,
    const float* __restrict__ inter_routed,   // [T * TOP_K, MOE_I]
    const unsigned int* __restrict__ sorted_toks,
    const float* __restrict__ sorted_w,
    const unsigned int* __restrict__ tile_exp,
    const unsigned int* __restrict__ tile_off,
    const unsigned int* __restrict__ tile_cnt,
    const unsigned int* __restrict__ num_tiles_ptr,
    float* __restrict__ sub_out               // [T, H]
) {
    const unsigned int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_ptr) return;
    const unsigned int m_base = blockIdx.x * 64;
    if (m_base >= Q4_H) return;

    const unsigned int eid = tile_exp[tile_idx];
    const unsigned int t_off = tile_off[tile_idx];
    const unsigned int t_cnt = tile_cnt[tile_idx];

    union TileSmem16 {
        struct {
            half a[16][72];
            half b[64][72];
        } ab;
        float c[16][64];
    };
    __shared__ TileSmem16 sm;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int r_a = tid >> 3;
    const unsigned int c_a = (tid & 7) * 8;
    const unsigned int r_b = tid >> 1;
    const unsigned int half_b = tid & 1;

    const bool a_valid = (r_a < t_cnt);
    const float* in_row = inter_routed + (size_t)(t_off + r_a) * Q4_MOE_I;

    const bool b_valid = (m_base + r_b) < Q4_H;
    const size_t erow = (size_t)eid * Q4_H + (m_base + r_b);
    const unsigned int u4_per_row = Q4_MOE_I >> 5;
    const unsigned int groups = Q4_MOE_I >> 6;
    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);

    const uint4* d_w_row = sw_down.w_u4 + erow * u4_per_row;
    const unsigned int* d_sb_row = sw_down.sb_bf16 + erow * groups;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (unsigned int bk = 0; bk < Q4_MOE_I; bk += 64) {
        half* a_dst = &sm.ab.a[r_a][c_a];
        if (a_valid) {
            const float* xp = in_row + bk + c_a;
            float4 f0 = __ldg(reinterpret_cast<const float4*>(xp + 0));
            float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            f0.x = fmaxf(-65504.0f, fminf(65504.0f, f0.x));
            f0.y = fmaxf(-65504.0f, fminf(65504.0f, f0.y));
            f0.z = fmaxf(-65504.0f, fminf(65504.0f, f0.z));
            f0.w = fmaxf(-65504.0f, fminf(65504.0f, f0.w));
            f1.x = fmaxf(-65504.0f, fminf(65504.0f, f1.x));
            f1.y = fmaxf(-65504.0f, fminf(65504.0f, f1.y));
            f1.z = fmaxf(-65504.0f, fminf(65504.0f, f1.z));
            f1.w = fmaxf(-65504.0f, fminf(65504.0f, f1.w));
            *reinterpret_cast<half2*>(a_dst + 0) = __floats2half2_rn(f0.x, f0.y);
            *reinterpret_cast<half2*>(a_dst + 2) = __floats2half2_rn(f0.z, f0.w);
            *reinterpret_cast<half2*>(a_dst + 4) = __floats2half2_rn(f1.x, f1.y);
            *reinterpret_cast<half2*>(a_dst + 6) = __floats2half2_rn(f1.z, f1.w);
        } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0, 0, 0, 0);
        }

        unsigned int grp = bk >> 6;
        half* b_dst = &sm.ab.b[r_b][half_b * 32];
        if (b_valid) {
            uint4 pw = __ldg(d_w_row + grp * 2 + half_b);
            float2 sbf = unpack_bf16_sb(__ldg(d_sb_row + grp));
            half2 scale2 = __floats2half2_rn(sbf.x, sbf.x);
            half2 bias2 = __floats2half2_rn(sbf.y, sbf.y);
            unsigned int ws[4] = { pw.x, pw.y, pw.z, pw.w };
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int w = ws[wi];
                unsigned int q0b = (w & 0x000F000FU) | 0x64006400U;
                unsigned int q1b = ((w >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2b = ((w >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3b = ((w >> 12) & 0x000F000FU) | 0x64006400U;
                half2 d0 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q0b), magic), scale2, bias2);
                half2 d1 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q1b), magic), scale2, bias2);
                half2 d2 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q2b), magic), scale2, bias2);
                half2 d3 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&q3b), magic), scale2, bias2);
                half* o = b_dst + wi * 8;
                o[0] = __low2half(d0);  o[1] = __low2half(d1);
                o[2] = __low2half(d2);  o[3] = __low2half(d3);
                o[4] = __high2half(d0); o[5] = __high2half(d1);
                o[6] = __high2half(d2); o[7] = __high2half(d3);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(b_dst + 0) = z;
            *reinterpret_cast<uint4*>(b_dst + 8) = z;
            *reinterpret_cast<uint4*>(b_dst + 16) = z;
            *reinterpret_cast<uint4*>(b_dst + 24) = z;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &sm.ab.a[0][kk], 72);
            wmma::load_matrix_sync(b_frag, &sm.ab.b[warp_id * 16][kk], 72);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&sm.c[0][warp_id * 16], c_frag, 64, wmma::mem_row_major);
    __syncthreads();

    if (a_valid) {
        unsigned int tok_id = sorted_toks[t_off + r_a];
        float w = sorted_w[t_off + r_a];
        float* dst = sub_out + (size_t)tok_id * Q4_H;
        #pragma unroll
        for (unsigned int j = 0; j < 8; ++j) {
            unsigned int col = m_base + c_a + j;
            if (col < Q4_H) {
                atomicAdd(&dst[col], w * sm.c[r_a][c_a + j]);
            }
        }
    }
}

// Standalone cooperative LM head + argmax from final x_in[H] after batched prefill!
// Grid: (num_coop_blocks, 1, 1), Block: (256, 1, 1)
__global__ void __launch_bounds__(256, 2) q4_lm_head_cooperative(
    Qwen4ModelDesc model,
    Qwen4Scratch sc,
    const float* __restrict__ x_final
) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float smem[];
    float* red = smem;
    float* svec = smem + 64;

    const unsigned int bid = blockIdx.x;
    const unsigned int num_blocks = gridDim.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    const unsigned int warps_per_blk = blockDim.x >> 5;
    const unsigned int global_warp = bid * warps_per_blk + warp;
    const unsigned int total_warps = num_blocks * warps_per_blk;

    pack_f32_to_smem_padded(x_final, svec, Q4_H);
    __syncthreads();

    float blk_max = -1e30f;
    unsigned int blk_idx = 0;
    for (unsigned int r = global_warp; r < Q4_VOCAB_SIZE; r += total_warps) {
        float v = q4_row_dot_slice_w32(model.lm_head_q4.w_u4, model.lm_head_q4.sb_bf16, svec, r, Q4_H, 0, Q4_H, lane);
        if (lane == 0) {
            sc.logits[r] = v;
            if (v > blk_max) { blk_max = v; blk_idx = r; }
        }
    }
    float* b_vals = red;
    unsigned int* b_idxs = reinterpret_cast<unsigned int*>(svec);
    if (lane == 0) { b_vals[warp] = blk_max; b_idxs[warp] = blk_idx; }
    __syncthreads();
    if (tid == 0) {
        float best_v = -1e30f;
        unsigned int best_i = 0;
        for (unsigned int w = 0; w < warps_per_blk; ++w) {
            if (b_vals[w] > best_v) { best_v = b_vals[w]; best_i = b_idxs[w]; }
        }
        sc.part_max_val[bid] = best_v;
        sc.part_max_idx[bid] = best_i;
    }
    grid.sync();

    if (bid == 0 && tid == 0) {
        float best_v = -1e30f;
        unsigned int best_i = 0;
        for (unsigned int b = 0; b < num_blocks; ++b) {
            if (sc.part_max_val[b] > best_v) { best_v = sc.part_max_val[b]; best_i = sc.part_max_idx[b]; }
        }
        sc.out_token[0] = best_i;
    }
}

// ============================================================================
// PHASE 4: DFLASH2 TAP CAPTURE, BATCHED ARGMAX, AND MULTI-SLOT (S=1..4) KERNELS
// ============================================================================

// Copy batched `x_in[T, H]` into DFlash2 5-layer tap buffer `df_taps[T, 5 * H]` at `tap_idx`!
// Grid: (ceil(H / 256), T, 1), Block: (256, 1, 1)
__global__ void q4_copy_tap_rows(
    const float* __restrict__ x_in,
    float* __restrict__ df_taps,
    unsigned int num_tokens,
    unsigned int tap_idx
) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int t = blockIdx.y;
    if (j >= Q4_H || t >= num_tokens) return;
    df_taps[(size_t)t * (5U * Q4_H) + (size_t)tap_idx * Q4_H + j] = x_in[(size_t)t * Q4_H + j];
}

// Fast batched argmax over `logits[B, VOCAB]` -> `out_tokens[B]`!
// Grid: (B, 1, 1), Block: (256, 1, 1)
__global__ void q4_batch_argmax(
    const float* __restrict__ logits,
    unsigned int* __restrict__ out_tokens,
    unsigned int b_count
) {
    const unsigned int b = blockIdx.x;
    if (b >= b_count) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    const float* row = logits + (size_t)b * Q4_VOCAB_SIZE;

    float best_v = -1e30f;
    unsigned int best_i = 0;
    const unsigned int v4_n = Q4_VOCAB_SIZE >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (unsigned int r4 = tid; r4 < v4_n; r4 += blockDim.x) {
        float4 v = __ldg(&row4[r4]);
        unsigned int base = r4 << 2;
        if (v.x > best_v) { best_v = v.x; best_i = base; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1U; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2U; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3U; }
    }
    for (unsigned int r = (v4_n << 2) + tid; r < Q4_VOCAB_SIZE; r += blockDim.x) {
        float v = __ldg(&row[r]);
        if (v > best_v) { best_v = v; best_i = r; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffU, best_v, off);
        unsigned int oi = __shfl_xor_sync(0xffffffffU, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ unsigned int s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float fv = -1e30f;
        unsigned int fi = 0;
        for (unsigned int w = 0; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
        }
        out_tokens[b] = fi;
    }
}

// Multi-Slot PLE dilated conv1d (1 token per active slot b=0..B-1, independent per-slot conv states!)
// Grid: (Q4_HC_DIM / 256, B, 1), Block: (256, 1, 1)
__global__ void q4_ms_ple_conv(
    Qwen4LayerDesc ld,
    const Qwen4MultiSlotMeta* __restrict__ meta_ptr,
    const float* __restrict__ ple_conv_in, // [B, HC_DIM]
    float* __restrict__ hidden_hc,         // [B, HC_DIM]
    unsigned int b_count
) {
    const unsigned int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int b = blockIdx.y;
    if (ch >= Q4_HC_DIM || b >= b_count) return;
    const unsigned int pos = meta_ptr->slot_pos[b];
    const unsigned int r0 = pos % 9U, r1 = (pos + 3U) % 9U, r2 = (pos + 6U) % 9U;
    float* state = reinterpret_cast<float*>(meta_ptr->state2[b]) + (size_t)ch * 9;
    const float* cw = ld.ple_conv_w + (size_t)ch * 4;
    float cin = ple_conv_in[(size_t)b * Q4_HC_DIM + ch];
    float cv = silu_f32(fmaf(state[r0], cw[0], fmaf(state[r1], cw[1], fmaf(state[r2], cw[2], cin * cw[3]))));
    state[r0] = cin;
    hidden_hc[(size_t)b * Q4_HC_DIM + ch] += cv;
}

// Multi-Slot DeltaNet (1 token per active slot b=0..B-1, independent per-slot S & conv_ring!)
// Grid: (Q4_DN_NV * 2, B, 1), Block: (256, 1, 1)
__global__ void q4_ms_deltanet(
    Qwen4LayerDesc ld,
    const Qwen4MultiSlotMeta* __restrict__ meta_ptr,
    const float* __restrict__ qkv_batch,
    const float* __restrict__ z_batch,
    const float* __restrict__ a_batch,
    const float* __restrict__ b_batch,
    float* __restrict__ head_out_batch,
    float* __restrict__ head_sq4_batch,
    unsigned int b_count
) {
    const unsigned int slot = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (slot >= Q4_DN_NV * 2U || b >= b_count) return;
    const unsigned int hv = slot >> 1;
    const unsigned int dv_half = slot & 1U;
    const unsigned int dv_base = dv_half * 64U;
    const unsigned int hk = hv / Q4_DN_K_RATIO;
    const unsigned int pos = meta_ptr->slot_pos[b];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;

    __shared__ float q_s[128];
    __shared__ float k_s[128];
    __shared__ float v_s[64];
    __shared__ float out_s[64];
    __shared__ float red[8];

    float* conv_state = reinterpret_cast<float*>(meta_ptr->state0[b]);
    float* s_state    = reinterpret_cast<float*>(meta_ptr->state1[b]);
    const float* qkv = qkv_batch + (size_t)b * Q4_DN_QKV_DIM;
    const unsigned int s0 = pos & 3U, s1 = (pos + 1U) & 3U, s2 = (pos + 2U) & 3U, sw = (pos + 3U) & 3U;

    const unsigned int q_idx = hk * 128U + tid;
    const unsigned int k_idx = (Q4_DN_NK * 128U) + hk * 128U + tid;
    const unsigned int v_idx = (Q4_DN_NK * 256U) + hv * 128U + dv_base + tid;

    if (tid < 128U) {
        const float* q_hist = conv_state + (size_t)q_idx * 4;
        const float* qw = ld.aux0 + (size_t)q_idx * 4;
        q_s[tid] = silu_f32(fmaf(q_hist[s0], qw[0], fmaf(q_hist[s1], qw[1], fmaf(q_hist[s2], qw[2], qkv[q_idx] * qw[3]))));
        const float* k_hist = conv_state + (size_t)k_idx * 4;
        const float* kw = ld.aux0 + (size_t)k_idx * 4;
        k_s[tid] = silu_f32(fmaf(k_hist[s0], kw[0], fmaf(k_hist[s1], kw[1], fmaf(k_hist[s2], kw[2], qkv[k_idx] * kw[3]))));
    }
    if (tid < 64U) {
        float* v_hist = conv_state + (size_t)v_idx * 4;
        const float* vw = ld.aux0 + (size_t)v_idx * 4;
        float v_new = qkv[v_idx];
        v_s[tid] = silu_f32(fmaf(v_hist[s0], vw[0], fmaf(v_hist[s1], vw[1], fmaf(v_hist[s2], vw[2], v_new * vw[3]))));
        v_hist[sw] = v_new; // race-free per (hv, dv_half, tid)
    }
    __syncthreads();

    if (warp < 4U) {
        float qsq = warp_sum_f32(q_s[tid] * q_s[tid]);
        float ksq = warp_sum_f32(k_s[tid] * k_s[tid]);
        if (lane == 0) { red[warp] = qsq; red[4 + warp] = ksq; }
    }
    __syncthreads();
    if (tid == 0) {
        float tq = (red[0] + red[1]) + (red[2] + red[3]);
        float tk = (red[4] + red[5]) + (red[6] + red[7]);
        red[0] = rsqrtf(tq / 128.0f + 1e-6f) * (1.0f / 128.0f);
        red[1] = rsqrtf(tk / 128.0f + 1e-6f) * rsqrtf(128.0f);
    }
    __syncthreads();
    if (tid < 128U) { q_s[tid] *= red[0]; k_s[tid] *= red[1]; }
    __syncthreads();

    const float g = expf(-expf(ld.aux1[hv]) * softplus_f32(a_batch[(size_t)b * Q4_DN_NV + hv] + ld.aux2[hv]));
    const float beta = sigmoid_f32(b_batch[(size_t)b * Q4_DN_NV + hv]);
    const float4 q4 = reinterpret_cast<const float4*>(q_s)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(k_s)[lane];
    float4* S_head = reinterpret_cast<float4*>(s_state + (size_t)hv * (128 * 128));

    #pragma unroll
    for (unsigned int r = 0; r < 8U; ++r) {
        unsigned int dl = warp + r * 8U;
        unsigned int dv = dv_base + dl;
        float4 sv = S_head[dv * 32U + lane];
        sv.x *= g; sv.y *= g; sv.z *= g; sv.w *= g;
        float kv_mem = warp_sum_f32(sv.x * k4.x + sv.y * k4.y + sv.z * k4.z + sv.w * k4.w);
        float delta = (v_s[dl] - kv_mem) * beta;
        sv.x = fmaf(k4.x, delta, sv.x);
        sv.y = fmaf(k4.y, delta, sv.y);
        sv.z = fmaf(k4.z, delta, sv.z);
        sv.w = fmaf(k4.w, delta, sv.w);
        S_head[dv * 32U + lane] = sv;
        float o_val = warp_sum_f32(sv.x * q4.x + sv.y * q4.y + sv.z * q4.z + sv.w * q4.w);
        if (lane == 0) out_s[dl] = o_val;
    }
    __syncthreads();

    if (warp < 2U) {
        unsigned int d = dv_base + tid;
        unsigned int idx = hv * 128U + d;
        float ov = out_s[tid];
        float sq32 = warp_sum_f32(ov * ov);
        if (lane == 0) red[warp] = sq32;
        float zv = z_batch[(size_t)b * Q4_DN_VDIM + idx];
        float gate_act = (Q4_OUTPUT_GATE_SIGMOID != 0) ? sigmoid_f32(zv) : silu_f32(zv);
        head_out_batch[(size_t)b * Q4_DN_VDIM + idx] = ov * ld.aux3[d] * gate_act;
    }
    __syncthreads();
    if (tid == 0) {
        head_sq4_batch[(size_t)b * (Q4_DN_NV * 2U) + hv * 2U + dv_half] = red[0] + red[1];
    }
}

// Race-free multi-slot q/k conv ring update: Grid: (Q4_DN_NK, B, 1), Block: (128, 1, 1)
__global__ void q4_ms_dn_conv_qk(
    const Qwen4MultiSlotMeta* __restrict__ meta_ptr,
    const float* __restrict__ qkv_batch,
    unsigned int b_count
) {
    const unsigned int hk = blockIdx.x;
    const unsigned int b = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    if (hk >= Q4_DN_NK || b >= b_count || tid >= 128U) return;
    float* conv_state = reinterpret_cast<float*>(meta_ptr->state0[b]);
    const unsigned int sw = (meta_ptr->slot_pos[b] + 3U) & 3U;
    const float* qkv = qkv_batch + (size_t)b * Q4_DN_QKV_DIM;
    const unsigned int q_idx = hk * 128U + tid;
    const unsigned int k_idx = (Q4_DN_NK * 128U) + hk * 128U + tid;
    conv_state[(size_t)q_idx * 4 + sw] = qkv[q_idx];
    conv_state[(size_t)k_idx * 4 + sw] = qkv[k_idx];
}

// Multi-Slot Full-Attention prep (Q/K norm + RoPE + KV write + QSA raw_k & block finalize + idx_q_rope)
// Grid: (Q4_FA_NH + Q4_FA_NKV + 1, B, 1), Block: (256, 1, 1)
__global__ void q4_ms_fa_prep(
    Qwen4LayerDesc ld,
    Qwen4ModelDesc model,
    const Qwen4MultiSlotMeta* __restrict__ meta_ptr,
    const float* __restrict__ qkv_batch,
    const float* __restrict__ k_tmp_batch,
    const float* __restrict__ v_tmp_batch,
    const float* __restrict__ idx_qk_batch,
    float* __restrict__ q_rope_batch,
    float* __restrict__ idx_q_rope_batch,
    unsigned int b_count
) {
    const unsigned int work = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (b >= b_count) return;
    const unsigned int pos = meta_ptr->slot_pos[b];
    const unsigned int seq_len = pos + 1U;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    __shared__ float svec[256];
    __shared__ float red[8];

    if (work < Q4_FA_NH + Q4_FA_NKV) {
        const bool is_q = (work < Q4_FA_NH);
        const unsigned int h = is_q ? work : (work - Q4_FA_NH);
        float v = is_q
            ? qkv_batch[(size_t)b * Q4_FA_QRAW_DIM + h * (Q4_FA_HD * 2U) + tid]
            : k_tmp_batch[(size_t)b * Q4_FA_KVDIM + h * Q4_FA_HD + tid];
        float sq = warp_sum_f32(v * v);
        if (lane == 0) red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum_f32((lane < 8) ? red[lane] : 0.0f);
            if (lane == 0) red[0] = rsqrtf(tot / (float)Q4_FA_HD + Q4_RMS_EPS);
        }
        __syncthreads();
        float nw = is_q ? ld.aux0[tid] : ld.aux1[tid];
        svec[tid] = v * red[0] * nw;
        __syncthreads();

        float out_v = svec[tid];
        if (tid < Q4_ROPE_HALF) {
            float ang = (float)pos * model.rope_inv_freq[tid];
            out_v = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
        } else if (tid < Q4_ROTARY_DIM) {
            unsigned int idx = tid - Q4_ROPE_HALF;
            float ang = (float)pos * model.rope_inv_freq[idx];
            out_v = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
        }
        if (is_q) {
            q_rope_batch[(size_t)b * Q4_FA_Q_DIM + h * Q4_FA_HD + tid] = out_v;
        } else {
            half* k_cache = reinterpret_cast<half*>(meta_ptr->state0[b]);
            half* v_cache = reinterpret_cast<half*>(meta_ptr->state1[b]);
            size_t coff = (size_t)pos * Q4_FA_KVDIM + h * Q4_FA_HD + tid;
            k_cache[coff] = __float2half(out_v);
            v_cache[coff] = __float2half(v_tmp_batch[(size_t)b * Q4_FA_KVDIM + h * Q4_FA_HD + tid]);
        }
    } else if (work == Q4_FA_NH + Q4_FA_NKV) {
        const float* iqk = idx_qk_batch + (size_t)b * Q4_IDX_QK_DIM;
        half* idx_raw_k = reinterpret_cast<half*>(meta_ptr->state2[b]);
        half* idx_blk_k = reinterpret_cast<half*>(meta_ptr->state3[b]);
        if (tid < Q4_IDX_HD) {
            float rk = iqk[Q4_IDX_NH * Q4_IDX_HD + tid];
            idx_raw_k[(size_t)pos * Q4_IDX_HD + tid] = __float2half(rk);
            if ((seq_len % Q4_IDX_COMPRESS) == 0U) {
                size_t b0 = (size_t)(pos & ~(Q4_IDX_COMPRESS - 1U)) * Q4_IDX_HD + tid;
                float pooled = 0.25f * (__half2float(idx_raw_k[b0])
                                      + __half2float(idx_raw_k[b0 + Q4_IDX_HD])
                                      + __half2float(idx_raw_k[b0 + 2 * Q4_IDX_HD])
                                      + rk);
                float psq = warp_sum_f32(pooled * pooled);
                if (lane == 0) red[warp] = psq;
                svec[tid] = pooled;
            }
        }
        __syncthreads();
        if ((seq_len % Q4_IDX_COMPRESS) == 0U) {
            if (tid == 0) {
                float tot = (red[0] + red[1]) + (red[2] + red[3]);
                red[0] = rsqrtf(tot / (float)Q4_IDX_HD + Q4_RMS_EPS);
            }
            __syncthreads();
            if (tid < Q4_IDX_HD) svec[tid] = svec[tid] * red[0] * ld.aux3[tid];
            __syncthreads();
            if (tid < Q4_IDX_HD) {
                unsigned int blk = pos / Q4_IDX_COMPRESS;
                float blk_pos = (float)(blk * Q4_IDX_COMPRESS);
                float ov = svec[tid];
                if (tid < Q4_ROPE_HALF) {
                    float ang = blk_pos * model.rope_inv_freq[tid];
                    ov = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
                } else if (tid < Q4_ROTARY_DIM) {
                    unsigned int idx = tid - Q4_ROPE_HALF;
                    float ang = blk_pos * model.rope_inv_freq[idx];
                    ov = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
                }
                idx_blk_k[(size_t)blk * Q4_IDX_HD + tid] = __float2half(ov);
            }
            __syncthreads();
        }
        if (seq_len > Q4_IDX_BUDGET) {
            float* iq_dst = idx_q_rope_batch + (size_t)b * (Q4_IDX_NH * Q4_IDX_HD);
            for (unsigned int h = 0; h < Q4_IDX_NH; ++h) {
                float qv = (tid < Q4_IDX_HD) ? iqk[h * Q4_IDX_HD + tid] : 0.0f;
                if (tid < Q4_IDX_HD) {
                    float qsq = warp_sum_f32(qv * qv);
                    if (lane == 0) red[warp] = qsq;
                }
                __syncthreads();
                if (tid == 0) {
                    float tot = (red[0] + red[1]) + (red[2] + red[3]);
                    red[0] = rsqrtf(tot / (float)Q4_IDX_HD + Q4_RMS_EPS);
                }
                __syncthreads();
                if (tid < Q4_IDX_HD) svec[tid] = qv * red[0] * ld.aux2[tid];
                __syncthreads();
                if (tid < Q4_IDX_HD) {
                    float ov = svec[tid];
                    if (tid < Q4_ROPE_HALF) {
                        float ang = (float)pos * model.rope_inv_freq[tid];
                        ov = svec[tid] * cosf(ang) - svec[tid + Q4_ROPE_HALF] * sinf(ang);
                    } else if (tid < Q4_ROTARY_DIM) {
                        unsigned int idx = tid - Q4_ROPE_HALF;
                        float ang = (float)pos * model.rope_inv_freq[idx];
                        ov = svec[tid] * cosf(ang) + svec[idx] * sinf(ang);
                    }
                    iq_dst[h * Q4_IDX_HD + tid] = ov;
                }
                __syncthreads();
            }
        }
    }
}

// Multi-Slot QSA score: Grid: (ceil(max_nblk / 8), B, 1), Block: (256, 1, 1)
__global__ void q4_ms_fa_qsa_score(
    const Qwen4MultiSlotMeta* __restrict__ meta_ptr,
    const float* __restrict__ idx_q_rope_batch,
    float* __restrict__ qsa_scores_batch,
    unsigned int b_count,
    unsigned int max_blocks
) {
    const unsigned int b = blockIdx.y;
    if (b >= b_count) return;
    const unsigned int seq_len = meta_ptr->slot_pos[b] + 1U;
    if (seq_len <= Q4_IDX_BUDGET) return;
    const unsigned int n_blocks = (seq_len - 1U) / Q4_IDX_COMPRESS; // candidates before the current token's (always-local) block
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int blk = blockIdx.x * 8U + warp;
    if (blk >= n_blocks) return;

    const half* idx_blk_k = reinterpret_cast<const half*>(meta_ptr->state3[b]);
    const float* iq = idx_q_rope_batch + (size_t)b * (Q4_IDX_NH * Q4_IDX_HD);
    uint2 kv = __ldg(reinterpret_cast<const uint2*>(idx_blk_k + (size_t)blk * Q4_IDX_HD + lane * 4));
    float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
    float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
    float sum_h = 0.0f;
    #pragma unroll
    for (unsigned int h = 0; h < Q4_IDX_NH; ++h) {
        float4 q4 = reinterpret_cast<const float4*>(iq + h * Q4_IDX_HD)[lane];
        float dp = warp_sum_f32(q4.x * k0.x + q4.y * k0.y + q4.z * k1.x + q4.w * k1.y);
        sum_h += fmaxf(dp, 0.0f);
    }
    if (lane == 0) {
        qsa_scores_batch[(size_t)b * max_blocks + blk] = sum_h * rsqrtf((float)Q4_IDX_HD);
    }
}

// Multi-Slot QSA top-K: Grid: (B, 1, 1), Block: (256, 1, 1)
__global__ void q4_ms_fa_qsa_topk(
    const Qwen4MultiSlotMeta* __restrict__ meta_ptr,
    const float* __restrict__ qsa_scores_batch,
    unsigned int* __restrict__ qsa_blocks_batch,
    unsigned int b_count,
    unsigned int max_blocks
) {
    const unsigned int b = blockIdx.x;
    if (b >= b_count) return;
    const unsigned int seq_len = meta_ptr->slot_pos[b] + 1U;
    if (seq_len <= Q4_IDX_BUDGET) return;
    const unsigned int n_blocks = (seq_len - 1U) / Q4_IDX_COMPRESS; // candidates before the current token's (always-local) block
    __shared__ unsigned int s_raw[272];
    const unsigned int tid = threadIdx.x;
    q4_radix_topk_block(
        qsa_scores_batch + (size_t)b * max_blocks,
        n_blocks,
        qsa_blocks_batch + (size_t)b * Q4_IDX_TOPK,
        s_raw,
        tid,
        tid >> 5,
        tid & 31
    );
}

// Multi-Slot Full GQA + Output Sigmoid Gate: Grid: (Q4_FA_NH, B, 1), Block: (256, 1, 1)
__global__ void q4_ms_fa_attn(
    const Qwen4MultiSlotMeta* __restrict__ meta_ptr,
    const float* __restrict__ q_rope_batch,
    const float* __restrict__ qkv_batch,
    const unsigned int* __restrict__ qsa_blocks_batch,
    float* __restrict__ attn_out_batch,
    unsigned int b_count
) {
    const unsigned int hq = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (hq >= Q4_FA_NH || b >= b_count) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31;
    const unsigned int hkv = hq / Q4_FA_GQA;
    const unsigned int seq_len = meta_ptr->slot_pos[b] + 1U;
    const bool use_qsa = (seq_len > Q4_IDX_BUDGET);
    const unsigned int n_blocks = (seq_len - 1U) / Q4_IDX_COMPRESS; // candidates before the current token's (always-local) block
    const float attn_scale = rsqrtf((float)Q4_FA_HD);

    __shared__ float svec[8 * Q4_FA_HD];
    __shared__ float red[16];

    const half* k_cache = reinterpret_cast<const half*>(meta_ptr->state0[b]);
    const half* v_cache = reinterpret_cast<const half*>(meta_ptr->state1[b]);
    const unsigned int* qsa_blks = qsa_blocks_batch + (size_t)b * Q4_IDX_TOPK;

    const float4* qp = reinterpret_cast<const float4*>(q_rope_batch + (size_t)b * Q4_FA_Q_DIM + hq * Q4_FA_HD + lane * 8);
    const float4 q0 = qp[0], q1 = qp[1];

    float m_local = -1e30f;
    float l_local = 0.0f;
    float a[8] = {0,0,0,0,0,0,0,0};

    unsigned int total_steps_kv = use_qsa ? ((Q4_IDX_TOPK + 1U) * Q4_IDX_COMPRESS) : seq_len;
    for (unsigned int idx = warp; idx < total_steps_kv; idx += 8U) {
        unsigned int kv_t = idx;
        if (use_qsa) {
            unsigned int b_slot = idx / Q4_IDX_COMPRESS;
            unsigned int b_off = idx % Q4_IDX_COMPRESS;
            unsigned int blk_id = (b_slot < Q4_IDX_TOPK) ? qsa_blks[b_slot] : n_blocks;
            kv_t = blk_id * Q4_IDX_COMPRESS + b_off;
            if (kv_t >= seq_len) continue;
        }
        size_t off = (size_t)kv_t * Q4_FA_KVDIM + hkv * Q4_FA_HD + lane * 8;
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&kv.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2*>(&kv.w));
        float dot_k = (q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y)
                    + (q1.x * k2.x + q1.y * k2.y + q1.z * k3.x + q1.w * k3.y);
        float score = warp_sum_f32(dot_k) * attn_scale;

        float m_new = fmaxf(m_local, score);
        float alpha = (l_local == 0.0f) ? 0.0f : expf(m_local - m_new);
        float p = expf(score - m_new);
        l_local = l_local * alpha + p;

        uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
        float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2*>(&vv.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2*>(&vv.w));
        a[0] = fmaf(p, v0.x, a[0] * alpha); a[1] = fmaf(p, v0.y, a[1] * alpha);
        a[2] = fmaf(p, v1.x, a[2] * alpha); a[3] = fmaf(p, v1.y, a[3] * alpha);
        a[4] = fmaf(p, v2.x, a[4] * alpha); a[5] = fmaf(p, v2.y, a[5] * alpha);
        a[6] = fmaf(p, v3.x, a[6] * alpha); a[7] = fmaf(p, v3.y, a[7] * alpha);
        m_local = m_new;
    }

    if (lane == 0) { red[warp] = m_local; red[8 + warp] = l_local; }
    float* dst_s = svec + warp * Q4_FA_HD + lane * 8;
    #pragma unroll
    for (int di = 0; di < 8; ++di) dst_s[di] = a[di];
    __syncthreads();

    float m_all = -1e30f;
    #pragma unroll
    for (unsigned int w = 0; w < 8; ++w) {
        if (red[8 + w] > 0.0f) m_all = fmaxf(m_all, red[w]);
    }
    float l_all = 0.0f, val_sum = 0.0f;
    #pragma unroll
    for (unsigned int w = 0; w < 8; ++w) {
        if (red[8 + w] > 0.0f) {
            float sw = expf(red[w] - m_all);
            l_all += red[8 + w] * sw;
            val_sum += svec[w * Q4_FA_HD + tid] * sw;
        }
    }
    float out_val = (l_all > 0.0f) ? (val_sum / l_all) : 0.0f;
    float gate = sigmoid_f32(qkv_batch[(size_t)b * Q4_FA_QRAW_DIM + hq * (Q4_FA_HD * 2U) + Q4_FA_HD + tid]);
    attn_out_batch[(size_t)b * Q4_FA_Q_DIM + hq * Q4_FA_HD + tid] = out_val * gate;
}

// ============================================================================
// Phase 4d: Tensor Core m16n8k16 Coalesced-128B Small-Batch (T <= 8) Q4 GEMM & MoE
//   - 128-byte coalesced uint4 loads per row -> 211–222 GB/s on L4 across B=1..8!
//   - PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (121 TFLOPS, FP32 accum!)
//   - 4 warps (128 threads) = 64 output rows/block, 0 bytes stack/spill, 64 regs!
// ============================================================================

__device__ __forceinline__ void q4_mma_m16n8k16_f32_f16(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ unsigned int q4_nib2_to_h2(
    unsigned int w, unsigned int sh, half2 magic, half2 sc, half2 bi
) {
    unsigned int n0 = (w >> sh) & 0xFU;
    unsigned int n1 = (w >> (sh + 4U)) & 0xFU;
    unsigned int pk = (0x6400U | n0) | ((0x6400U | n1) << 16);
    half2 h = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&pk), magic), sc, bi);
    return *reinterpret_cast<const unsigned int*>(&h);
}

__device__ __forceinline__ float q4_clamp_f16(float v) {
    return fmaxf(-65504.0f, fminf(65504.0f, v));
}

// Grid: ((M + 31) / 32, 1, 1), Block: (64, 1, 1) — 2 warps (32 rows/block), 8.7 KB smem!
__global__ void q4_smallb_q4_gemm_mma(
    const unsigned int* __restrict__ w_u4_in, // [M, K/8]
    const unsigned int* __restrict__ sb_bf16, // [M, K/64]
    const float* __restrict__ x,              // [T, K]
    float* __restrict__ y,                    // [T, M]
    unsigned int num_tokens,                  // 1..=8
    unsigned int m_dim,
    unsigned int k_dim,
    unsigned int add_res
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;   // 0..1
    const unsigned int lane = tid & 31;
    const unsigned int gid = lane >> 2;   // 0..7
    const unsigned int tid4 = lane & 3;   // 0..3
    const unsigned int qw = lane >> 3;    // 0..3
    const unsigned int ql = lane & 7;     // 0..7
    const unsigned int nb = (num_tokens < 8U) ? num_tokens : 8U;

    const unsigned int m_base = blockIdx.x * 32U + warp * 16U;
    const unsigned int u4_per_row = k_dim >> 5;
    const unsigned int grp_per_row = k_dim >> 6;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_u4_in);

    __shared__ unsigned int s_x2[8][128];   // 4,096 B
    __shared__ uint4 s_w[2][16][8];         // 4,096 B
    __shared__ unsigned int s_sb[2][16][4]; //   512 B

    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;

    for (unsigned int k0 = 0; k0 < k_dim; k0 += 256U) {
        const unsigned int k_step = (k_dim - k0 < 256U) ? (k_dim - k0) : 256U;
        const unsigned int n_grp = k_step >> 6;

        for (unsigned int b = warp; b < 8U; b += 2U) {
            if (b < nb && lane * 8U < k_step) {
                const float* xp = x + (size_t)b * k_dim + k0 + lane * 8U;
                float4 f0 = __ldg(reinterpret_cast<const float4*>(xp));
                float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                half2 h0 = __floats2half2_rn(q4_clamp_f16(f0.x), q4_clamp_f16(f0.y));
                half2 h1 = __floats2half2_rn(q4_clamp_f16(f0.z), q4_clamp_f16(f0.w));
                half2 h2 = __floats2half2_rn(q4_clamp_f16(f1.x), q4_clamp_f16(f1.y));
                half2 h3 = __floats2half2_rn(q4_clamp_f16(f1.z), q4_clamp_f16(f1.w));
                s_x2[b][lane * 4U + 0] = *reinterpret_cast<const unsigned int*>(&h0);
                s_x2[b][lane * 4U + 1] = *reinterpret_cast<const unsigned int*>(&h1);
                s_x2[b][lane * 4U + 2] = *reinterpret_cast<const unsigned int*>(&h2);
                s_x2[b][lane * 4U + 3] = *reinterpret_cast<const unsigned int*>(&h3);
            } else if (lane * 8U < k_step) {
                s_x2[b][lane * 4U + 0] = 0U; s_x2[b][lane * 4U + 1] = 0U;
                s_x2[b][lane * 4U + 2] = 0U; s_x2[b][lane * 4U + 3] = 0U;
            }
        }
        #pragma unroll
        for (unsigned int rs = 0; rs < 16U; rs += 4U) {
            unsigned int row = m_base + rs + qw;
            if (row < m_dim && ((k0 >> 5) + ql) < u4_per_row) {
                s_w[warp][rs + qw][ql] = __ldg(w_u4 + (size_t)row * u4_per_row + (k0 >> 5) + ql);
                if (ql < n_grp) s_sb[warp][rs + qw][ql] = __ldg(sb_bf16 + (size_t)row * grp_per_row + (k0 >> 6) + ql);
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
            float2 s0 = unpack_bf16_sb(s_sb[warp][gid][g]);
            float2 s1 = unpack_bf16_sb(s_sb[warp][gid + 8U][g]);
            half2 sc0 = __floats2half2_rn(s0.x, s0.x), bi0 = __floats2half2_rn(s0.y, s0.y);
            half2 sc1 = __floats2half2_rn(s1.x, s1.x), bi1 = __floats2half2_rn(s1.y, s1.y);

            #pragma unroll
            for (unsigned int s = 0; s < 4U; ++s) {
                unsigned int w0a = rw0[g * 8U + s * 2U];
                unsigned int w0b = rw0[g * 8U + s * 2U + 1U];
                unsigned int w1a = rw1[g * 8U + s * 2U];
                unsigned int w1b = rw1[g * 8U + s * 2U + 1U];

                unsigned int a0 = q4_nib2_to_h2(w0a, sh, magic, sc0, bi0);
                unsigned int a1 = q4_nib2_to_h2(w1a, sh, magic, sc1, bi1);
                unsigned int a2 = q4_nib2_to_h2(w0b, sh, magic, sc0, bi0);
                unsigned int a3 = q4_nib2_to_h2(w1b, sh, magic, sc1, bi1);

                unsigned int k2_off = g * 32U + s * 8U;
                unsigned int b0 = s_x2[gid][k2_off + tid4];
                unsigned int b1 = s_x2[gid][k2_off + 4U + tid4];
                q4_mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const unsigned int r0 = m_base + gid;
    const unsigned int r1 = m_base + gid + 8U;
    const unsigned int t0 = tid4 * 2U;
    const unsigned int t1 = t0 + 1U;
    if (r0 < m_dim) {
        if (t0 < nb) {
            size_t idx = (size_t)t0 * m_dim + r0;
            if (add_res != 0U) y[idx] += c0; else y[idx] = c0;
        }
        if (t1 < nb) {
            size_t idx = (size_t)t1 * m_dim + r0;
            if (add_res != 0U) y[idx] += c1; else y[idx] = c1;
        }
    }
    if (r1 < m_dim) {
        if (t0 < nb) {
            size_t idx = (size_t)t0 * m_dim + r1;
            if (add_res != 0U) y[idx] += c2; else y[idx] = c2;
        }
        if (t1 < nb) {
            size_t idx = (size_t)t1 * m_dim + r1;
            if (add_res != 0U) y[idx] += c3; else y[idx] = c3;
        }
    }
}

// Grid: ((M + 7) / 8, 1, 1), Block: (256, 1, 1) — 0-bank-conflict FP32 warp-per-row for B <= 3 & small M!
__global__ void q4_smallb_q4_gemm(
    const unsigned int* __restrict__ w_u4,    // [M, K/8]
    const unsigned int* __restrict__ sb_bf16, // [M, K/64]
    const float* __restrict__ x,              // [T, K]
    float* __restrict__ y,                    // [T, M]
    unsigned int num_tokens,                  // 1..=8
    unsigned int m_dim,
    unsigned int k_dim,
    unsigned int add_res
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int gn = blockIdx.x * 8U + warp;
    const unsigned int nb = (num_tokens < 8U) ? num_tokens : 8U;
    const unsigned int words_per_row = k_dim >> 3;
    const unsigned int groups_per_row = k_dim >> 6;
    const unsigned int gl = lane >> 3;

    __shared__ float s_x[8][8][32];

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const unsigned int* w_row = (gn < m_dim) ? (w_u4 + (size_t)gn * words_per_row) : nullptr;
    const unsigned int* sb_row = (gn < m_dim) ? (sb_bf16 + (size_t)gn * groups_per_row) : nullptr;

    for (unsigned int k0 = 0; k0 < k_dim; k0 += 256U) {
        const unsigned int k_step = (k_dim - k0 < 256U) ? (k_dim - k0) : 256U;
        if (warp < nb && lane * 8U < k_step) {
            const float* xp = x + (size_t)warp * k_dim + k0 + lane * 8U;
            float4 f0 = __ldg(reinterpret_cast<const float4*>(xp));
            float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            s_x[warp][0][lane] = f0.x; s_x[warp][1][lane] = f0.y;
            s_x[warp][2][lane] = f0.z; s_x[warp][3][lane] = f0.w;
            s_x[warp][4][lane] = f1.x; s_x[warp][5][lane] = f1.y;
            s_x[warp][6][lane] = f1.z; s_x[warp][7][lane] = f1.w;
        }
        __syncthreads();

        if (w_row != nullptr) {
            float sc = 0.0f, bi = 0.0f;
            if (lane < (k_step >> 6)) {
                float2 sbf = unpack_bf16_sb(__ldg(sb_row + (k0 >> 6) + lane));
                sc = sbf.x;
                bi = sbf.y;
            }
            sc = __shfl_sync(0xffffffffU, sc, gl);
            bi = __shfl_sync(0xffffffffU, bi, gl);
            if (lane < (k_step >> 3)) {
                unsigned int word = __ldg(w_row + (k0 >> 3) + lane);
                const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
                unsigned int q0b = (word & 0x000F000FU) | 0x64006400U;
                unsigned int q1b = ((word >> 4) & 0x000F000FU) | 0x64006400U;
                unsigned int q2b = ((word >> 8) & 0x000F000FU) | 0x64006400U;
                unsigned int q3b = ((word >> 12) & 0x000F000FU) | 0x64006400U;
                float2 d0 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q0b), magic));
                float2 d1 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q1b), magic));
                float2 d2 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q2b), magic));
                float2 d3 = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&q3b), magic));
                float w0 = fmaf(d0.x, sc, bi), w1 = fmaf(d1.x, sc, bi), w2 = fmaf(d2.x, sc, bi), w3 = fmaf(d3.x, sc, bi);
                float w4 = fmaf(d0.y, sc, bi), w5 = fmaf(d1.y, sc, bi), w6 = fmaf(d2.y, sc, bi), w7 = fmaf(d3.y, sc, bi);
                #pragma unroll
                for (unsigned int b = 0; b < 8U; ++b) {
                    if (b < nb) {
                        float a = acc[b];
                        a = fmaf(w0, s_x[b][0][lane], a); a = fmaf(w1, s_x[b][1][lane], a);
                        a = fmaf(w2, s_x[b][2][lane], a); a = fmaf(w3, s_x[b][3][lane], a);
                        a = fmaf(w4, s_x[b][4][lane], a); a = fmaf(w5, s_x[b][5][lane], a);
                        a = fmaf(w6, s_x[b][6][lane], a); a = fmaf(w7, s_x[b][7][lane], a);
                        acc[b] = a;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (gn < m_dim) {
        #pragma unroll
        for (unsigned int b = 0; b < 8U; ++b) {
            if (b < nb) {
                float val = warp_sum_f32(acc[b]);
                if (lane == 0) {
                    size_t idx = (size_t)b * m_dim + gn;
                    if (add_res != 0U) y[idx] += val;
                    else               y[idx] = val;
                }
            }
        }
    }
}

// Grid: ((M + 7) / 8, 1, 1), Block: (256, 1, 1)
__global__ void q4_smallb_f16_gemm(
    const half* __restrict__ w_f16, // [M, K]
    const float* __restrict__ x,    // [T, K]
    float* __restrict__ y,          // [T, M]
    unsigned int num_tokens,        // 1..=8
    unsigned int m_dim,
    unsigned int k_dim
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int gn = blockIdx.x * 8U + warp;
    const unsigned int nb = (num_tokens < 8U) ? num_tokens : 8U;

    __shared__ float s_x[8][8][32];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const half* w_row = (gn < m_dim) ? (w_f16 + (size_t)gn * k_dim) : nullptr;

    for (unsigned int k0 = 0; k0 < k_dim; k0 += 256U) {
        const unsigned int k_step = (k_dim - k0 < 256U) ? (k_dim - k0) : 256U;
        if (warp < nb && lane * 8U < k_step) {
            const float* xp = x + (size_t)warp * k_dim + k0 + lane * 8U;
            float4 f0 = __ldg(reinterpret_cast<const float4*>(xp));
            float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            s_x[warp][0][lane] = f0.x; s_x[warp][1][lane] = f0.y;
            s_x[warp][2][lane] = f0.z; s_x[warp][3][lane] = f0.w;
            s_x[warp][4][lane] = f1.x; s_x[warp][5][lane] = f1.y;
            s_x[warp][6][lane] = f1.z; s_x[warp][7][lane] = f1.w;
        }
        __syncthreads();

        if (w_row != nullptr && lane * 8U < k_step) {
            uint4 hv = __ldg(reinterpret_cast<const uint4*>(w_row + k0 + lane * 8U));
            float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
            float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
            float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&hv.z));
            float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&hv.w));
            #pragma unroll
            for (unsigned int b = 0; b < 8U; ++b) {
                if (b < nb) {
                    float a = acc[b];
                    a = fmaf(w0.x, s_x[b][0][lane], a);
                    a = fmaf(w0.y, s_x[b][1][lane], a);
                    a = fmaf(w1.x, s_x[b][2][lane], a);
                    a = fmaf(w1.y, s_x[b][3][lane], a);
                    a = fmaf(w2.x, s_x[b][4][lane], a);
                    a = fmaf(w2.y, s_x[b][5][lane], a);
                    a = fmaf(w3.x, s_x[b][6][lane], a);
                    a = fmaf(w3.y, s_x[b][7][lane], a);
                    acc[b] = a;
                }
            }
        }
        __syncthreads();
    }

    if (gn < m_dim) {
        #pragma unroll
        for (unsigned int b = 0; b < 8U; ++b) {
            if (b < nb) {
                float val = warp_sum_f32(acc[b]);
                if (lane == 0) y[(size_t)b * m_dim + gn] = val;
            }
        }
    }
}

// Tensor Core m16n8k16 2-Warp (32 rows/block) Coalesced-128B Grouped MoE Gate + Up + SwiGLU!
// Grid: ((Q4_MOE_I + 31) / 32, max_tiles, 1), Block: (64, 1, 1) — 8.7 KB smem, 0 spills!
// Shares s_x2[8][128] across sw_gate and sw_up and reuses warp-private s_w/s_sb buffers.
__global__ void q4_smallb_moe_gu(
    Q4Mat sw_gate,
    Q4Mat sw_up,
    const float* __restrict__ x_in,          // [T, H]
    const unsigned int* __restrict__ sorted_toks,
    const unsigned int* __restrict__ tile_exp,
    const unsigned int* __restrict__ tile_off,
    const unsigned int* __restrict__ tile_cnt,
    const unsigned int* __restrict__ num_tiles_ptr,
    float* __restrict__ inter_routed         // [T * TOP_K, MOE_I]
) {
    const unsigned int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_ptr) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;   // 0..1
    const unsigned int lane = tid & 31;
    const unsigned int gid = lane >> 2;   // 0..7
    const unsigned int tid4 = lane & 3;   // 0..3
    const unsigned int qw = lane >> 3;    // 0..3
    const unsigned int ql = lane & 7;     // 0..7

    const unsigned int eid = tile_exp[tile_idx];
    const unsigned int t_off = tile_off[tile_idx];
    const unsigned int t_cnt = tile_cnt[tile_idx]; // 1..8 when T <= 8
    const unsigned int m_base = blockIdx.x * 32U + warp * 16U;
    const unsigned int u4_per_row = Q4_H >> 5;
    const unsigned int grp_per_row = Q4_H >> 6;

    __shared__ unsigned int s_x2[8][128];   // 4,096 B (shared by gate & up)
    __shared__ uint4 s_w[2][16][8];         // 4,096 B (warp-private, reused for up)
    __shared__ unsigned int s_sb[2][16][4]; //   512 B (warp-private, reused for up)

    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;

    for (unsigned int k0 = 0; k0 < Q4_H; k0 += 256U) {
        const unsigned int k_step = (Q4_H - k0 < 256U) ? (Q4_H - k0) : 256U;
        const unsigned int n_grp = k_step >> 6;

        for (unsigned int r = warp; r < 8U; r += 2U) {
            if (r < t_cnt && lane * 8U < k_step) {
                const unsigned int tok_id = sorted_toks[t_off + r];
                const float* xp = x_in + (size_t)tok_id * Q4_H + k0 + lane * 8U;
                float4 f0 = __ldg(reinterpret_cast<const float4*>(xp));
                float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                half2 h0 = __floats2half2_rn(q4_clamp_f16(f0.x), q4_clamp_f16(f0.y));
                half2 h1 = __floats2half2_rn(q4_clamp_f16(f0.z), q4_clamp_f16(f0.w));
                half2 h2 = __floats2half2_rn(q4_clamp_f16(f1.x), q4_clamp_f16(f1.y));
                half2 h3 = __floats2half2_rn(q4_clamp_f16(f1.z), q4_clamp_f16(f1.w));
                s_x2[r][lane * 4U + 0] = *reinterpret_cast<const unsigned int*>(&h0);
                s_x2[r][lane * 4U + 1] = *reinterpret_cast<const unsigned int*>(&h1);
                s_x2[r][lane * 4U + 2] = *reinterpret_cast<const unsigned int*>(&h2);
                s_x2[r][lane * 4U + 3] = *reinterpret_cast<const unsigned int*>(&h3);
            } else if (lane * 8U < k_step) {
                s_x2[r][lane * 4U + 0] = 0U; s_x2[r][lane * 4U + 1] = 0U;
                s_x2[r][lane * 4U + 2] = 0U; s_x2[r][lane * 4U + 3] = 0U;
            }
        }

        // 1. Load sw_gate weights (128B coalesced) and run MMA -> (g0..g3)
        #pragma unroll
        for (unsigned int rs = 0; rs < 16U; rs += 4U) {
            unsigned int row = m_base + rs + qw;
            if (row < Q4_MOE_I && ((k0 >> 5) + ql) < u4_per_row) {
                size_t erow = (size_t)eid * Q4_MOE_I + row;
                s_w[warp][rs + qw][ql] = __ldg(sw_gate.w_u4 + erow * u4_per_row + (k0 >> 5) + ql);
                if (ql < n_grp) s_sb[warp][rs + qw][ql] = __ldg(sw_gate.sb_bf16 + erow * grp_per_row + (k0 >> 6) + ql);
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
            float2 s0 = unpack_bf16_sb(s_sb[warp][gid][g]);
            float2 s1 = unpack_bf16_sb(s_sb[warp][gid + 8U][g]);
            half2 sc0 = __floats2half2_rn(s0.x, s0.x), bi0 = __floats2half2_rn(s0.y, s0.y);
            half2 sc1 = __floats2half2_rn(s1.x, s1.x), bi1 = __floats2half2_rn(s1.y, s1.y);
            #pragma unroll
            for (unsigned int s = 0; s < 4U; ++s) {
                unsigned int a0 = q4_nib2_to_h2(rw0[g * 8U + s * 2U], sh, magic, sc0, bi0);
                unsigned int a1 = q4_nib2_to_h2(rw1[g * 8U + s * 2U], sh, magic, sc1, bi1);
                unsigned int a2 = q4_nib2_to_h2(rw0[g * 8U + s * 2U + 1U], sh, magic, sc0, bi0);
                unsigned int a3 = q4_nib2_to_h2(rw1[g * 8U + s * 2U + 1U], sh, magic, sc1, bi1);
                unsigned int k2_off = g * 32U + s * 8U;
                unsigned int b0 = s_x2[gid][k2_off + tid4];
                unsigned int b1 = s_x2[gid][k2_off + 4U + tid4];
                q4_mma_m16n8k16_f32_f16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();

        // 2. Load sw_up weights into warp-private s_w/s_sb and run MMA -> (u0..u3)
        #pragma unroll
        for (unsigned int rs = 0; rs < 16U; rs += 4U) {
            unsigned int row = m_base + rs + qw;
            if (row < Q4_MOE_I && ((k0 >> 5) + ql) < u4_per_row) {
                size_t erow = (size_t)eid * Q4_MOE_I + row;
                s_w[warp][rs + qw][ql] = __ldg(sw_up.w_u4 + erow * u4_per_row + (k0 >> 5) + ql);
                if (ql < n_grp) s_sb[warp][rs + qw][ql] = __ldg(sw_up.sb_bf16 + erow * grp_per_row + (k0 >> 6) + ql);
            } else {
                s_w[warp][rs + qw][ql] = make_uint4(0, 0, 0, 0);
                if (ql < 4U) s_sb[warp][rs + qw][ql] = 0U;
            }
        }
        __syncwarp();

        for (unsigned int g = 0; g < n_grp; ++g) {
            float2 s0 = unpack_bf16_sb(s_sb[warp][gid][g]);
            float2 s1 = unpack_bf16_sb(s_sb[warp][gid + 8U][g]);
            half2 sc0 = __floats2half2_rn(s0.x, s0.x), bi0 = __floats2half2_rn(s0.y, s0.y);
            half2 sc1 = __floats2half2_rn(s1.x, s1.x), bi1 = __floats2half2_rn(s1.y, s1.y);
            #pragma unroll
            for (unsigned int s = 0; s < 4U; ++s) {
                unsigned int a0 = q4_nib2_to_h2(rw0[g * 8U + s * 2U], sh, magic, sc0, bi0);
                unsigned int a1 = q4_nib2_to_h2(rw1[g * 8U + s * 2U], sh, magic, sc1, bi1);
                unsigned int a2 = q4_nib2_to_h2(rw0[g * 8U + s * 2U + 1U], sh, magic, sc0, bi0);
                unsigned int a3 = q4_nib2_to_h2(rw1[g * 8U + s * 2U + 1U], sh, magic, sc1, bi1);
                unsigned int k2_off = g * 32U + s * 8U;
                unsigned int b0 = s_x2[gid][k2_off + tid4];
                unsigned int b1 = s_x2[gid][k2_off + 4U + tid4];
                q4_mma_m16n8k16_f32_f16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const unsigned int r0 = m_base + gid;
    const unsigned int r1 = m_base + gid + 8U;
    const unsigned int t0 = tid4 * 2U;
    const unsigned int t1 = t0 + 1U;
    if (r0 < Q4_MOE_I) {
        if (t0 < t_cnt) inter_routed[(size_t)(t_off + t0) * Q4_MOE_I + r0] = silu_f32(g0) * u0;
        if (t1 < t_cnt) inter_routed[(size_t)(t_off + t1) * Q4_MOE_I + r0] = silu_f32(g1) * u1;
    }
    if (r1 < Q4_MOE_I) {
        if (t0 < t_cnt) inter_routed[(size_t)(t_off + t0) * Q4_MOE_I + r1] = silu_f32(g2) * u2;
        if (t1 < t_cnt) inter_routed[(size_t)(t_off + t1) * Q4_MOE_I + r1] = silu_f32(g3) * u3;
    }
}

// Tensor Core m16n8k16 2-Warp (32 rows/block) Coalesced-128B Grouped MoE Down + Weighted Scatter-Add!
// Grid: ((Q4_H + 31) / 32, max_tiles, 1), Block: (64, 1, 1) — 1.75x faster than scalar down!
__global__ void q4_smallb_moe_down(
    Q4Mat sw_down,
    const float* __restrict__ inter_routed,
    const unsigned int* __restrict__ sorted_toks,
    const float* __restrict__ sorted_w,
    const unsigned int* __restrict__ tile_exp,
    const unsigned int* __restrict__ tile_off,
    const unsigned int* __restrict__ tile_cnt,
    const unsigned int* __restrict__ num_tiles_ptr,
    float* __restrict__ sub_out              // [T, H]
) {
    const unsigned int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_ptr) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;   // 0..1
    const unsigned int lane = tid & 31;
    const unsigned int gid = lane >> 2;   // 0..7
    const unsigned int tid4 = lane & 3;   // 0..3
    const unsigned int qw = lane >> 3;    // 0..3
    const unsigned int ql = lane & 7;     // 0..7

    const unsigned int eid = tile_exp[tile_idx];
    const unsigned int t_off = tile_off[tile_idx];
    const unsigned int t_cnt = tile_cnt[tile_idx];
    const unsigned int m_base = blockIdx.x * 32U + warp * 16U;
    const unsigned int u4_per_row = Q4_MOE_I >> 5;
    const unsigned int grp_per_row = Q4_MOE_I >> 6;

    __shared__ unsigned int s_x2[8][128];   // 4,096 B
    __shared__ uint4 s_w[2][16][8];         // 4,096 B
    __shared__ unsigned int s_sb[2][16][4]; //   512 B

    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;

    for (unsigned int k0 = 0; k0 < Q4_MOE_I; k0 += 256U) {
        const unsigned int k_step = (Q4_MOE_I - k0 < 256U) ? (Q4_MOE_I - k0) : 256U;
        const unsigned int n_grp = k_step >> 6;

        for (unsigned int r = warp; r < 8U; r += 2U) {
            if (r < t_cnt && lane * 8U < k_step) {
                const float* xp = inter_routed + (size_t)(t_off + r) * Q4_MOE_I + k0 + lane * 8U;
                float4 f0 = __ldg(reinterpret_cast<const float4*>(xp));
                float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                half2 h0 = __floats2half2_rn(q4_clamp_f16(f0.x), q4_clamp_f16(f0.y));
                half2 h1 = __floats2half2_rn(q4_clamp_f16(f0.z), q4_clamp_f16(f0.w));
                half2 h2 = __floats2half2_rn(q4_clamp_f16(f1.x), q4_clamp_f16(f1.y));
                half2 h3 = __floats2half2_rn(q4_clamp_f16(f1.z), q4_clamp_f16(f1.w));
                s_x2[r][lane * 4U + 0] = *reinterpret_cast<const unsigned int*>(&h0);
                s_x2[r][lane * 4U + 1] = *reinterpret_cast<const unsigned int*>(&h1);
                s_x2[r][lane * 4U + 2] = *reinterpret_cast<const unsigned int*>(&h2);
                s_x2[r][lane * 4U + 3] = *reinterpret_cast<const unsigned int*>(&h3);
            } else if (lane * 8U < k_step) {
                s_x2[r][lane * 4U + 0] = 0U; s_x2[r][lane * 4U + 1] = 0U;
                s_x2[r][lane * 4U + 2] = 0U; s_x2[r][lane * 4U + 3] = 0U;
            }
        }
        #pragma unroll
        for (unsigned int rs = 0; rs < 16U; rs += 4U) {
            unsigned int row = m_base + rs + qw;
            if (row < Q4_H && ((k0 >> 5) + ql) < u4_per_row) {
                size_t erow = (size_t)eid * Q4_H + row;
                s_w[warp][rs + qw][ql] = __ldg(sw_down.w_u4 + erow * u4_per_row + (k0 >> 5) + ql);
                if (ql < n_grp) s_sb[warp][rs + qw][ql] = __ldg(sw_down.sb_bf16 + erow * grp_per_row + (k0 >> 6) + ql);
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
            float2 s0 = unpack_bf16_sb(s_sb[warp][gid][g]);
            float2 s1 = unpack_bf16_sb(s_sb[warp][gid + 8U][g]);
            half2 sc0 = __floats2half2_rn(s0.x, s0.x), bi0 = __floats2half2_rn(s0.y, s0.y);
            half2 sc1 = __floats2half2_rn(s1.x, s1.x), bi1 = __floats2half2_rn(s1.y, s1.y);
            #pragma unroll
            for (unsigned int s = 0; s < 4U; ++s) {
                unsigned int a0 = q4_nib2_to_h2(rw0[g * 8U + s * 2U], sh, magic, sc0, bi0);
                unsigned int a1 = q4_nib2_to_h2(rw1[g * 8U + s * 2U], sh, magic, sc1, bi1);
                unsigned int a2 = q4_nib2_to_h2(rw0[g * 8U + s * 2U + 1U], sh, magic, sc0, bi0);
                unsigned int a3 = q4_nib2_to_h2(rw1[g * 8U + s * 2U + 1U], sh, magic, sc1, bi1);
                unsigned int k2_off = g * 32U + s * 8U;
                unsigned int b0 = s_x2[gid][k2_off + tid4];
                unsigned int b1 = s_x2[gid][k2_off + 4U + tid4];
                q4_mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const unsigned int r0 = m_base + gid;
    const unsigned int r1 = m_base + gid + 8U;
    const unsigned int t0 = tid4 * 2U;
    const unsigned int t1 = t0 + 1U;
    if (r0 < Q4_H) {
        if (t0 < t_cnt) atomicAdd(&sub_out[(size_t)sorted_toks[t_off + t0] * Q4_H + r0], c0 * sorted_w[t_off + t0]);
        if (t1 < t_cnt) atomicAdd(&sub_out[(size_t)sorted_toks[t_off + t1] * Q4_H + r0], c1 * sorted_w[t_off + t1]);
    }
    if (r1 < Q4_H) {
        if (t0 < t_cnt) atomicAdd(&sub_out[(size_t)sorted_toks[t_off + t0] * Q4_H + r1], c2 * sorted_w[t_off + t0]);
        if (t1 < t_cnt) atomicAdd(&sub_out[(size_t)sorted_toks[t_off + t1] * Q4_H + r1], c3 * sorted_w[t_off + t1]);
    }
}

__device__ __forceinline__ unsigned int q4_float_to_ordered(float f) {
    unsigned int u = __float_as_uint(f);
    return u ^ ((u & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U);
}

__device__ __forceinline__ float q4_apply_tok_penalty(
    float raw,
    unsigned int tok,
    unsigned int b_row,
    const unsigned int* __restrict__ pen_map,
    unsigned int n_pen,
    float rep_pen,
    float pres_pen,
    float freq_pen,
    const unsigned int* s_bloom,
    const unsigned int* s_extra,
    unsigned int n_extra
) {
    float v = isfinite(raw) ? raw : -1e30f;
    unsigned int cnt = 0U;
    if (n_pen > 0U && (s_bloom[(tok >> 5) & 1023U] & (1U << (tok & 31U))) != 0U) {
        cnt += pen_map[tok];
    }
    if (b_row > 0U && n_extra > 0U) {
        const unsigned int ex_lim = (b_row < n_extra) ? b_row : n_extra;
        for (unsigned int j = 0U; j < ex_lim; ++j) {
            if (s_extra[j] == tok) ++cnt;
        }
    }
    if (cnt > 0U) {
        if (fabsf(rep_pen - 1.0f) >= 1e-5f) {
            v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
        }
        v -= pres_pen;
        v -= freq_pen * (float)cnt;
    }
    return v;
}

// Scatter or zero active `(tok, count)` entries into `pen_map[VOCAB_SIZE]` in O(n_pen) time.
// Grid: (ceil(n_pen / 256), 1, 1), Block: (256, 1, 1)
__global__ void q4_pen_map_ops(
    unsigned int* __restrict__ pen_map,
    const unsigned int* __restrict__ pen_toks,
    const unsigned int* __restrict__ pen_cnts,
    unsigned int n_pen,
    unsigned int is_clear
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_pen) {
        unsigned int tok = pen_toks[i];
        if (tok < Q4_VOCAB_SIZE) {
            pen_map[tok] = is_clear ? 0U : pen_cnts[i];
        }
    }
}

// GPU penalty adjustment + exact Top-256 extraction per logits row (`2 KB/row` D2H instead of `993 KB/row`!).
// Grid: (b_count, 1, 1), Block: (256, 1, 1)
__global__ void q4_extract_penalized_topk256(
    const float* __restrict__ logits_base,
    unsigned int* __restrict__ out_ids,
    float* __restrict__ out_vals,
    const unsigned int* __restrict__ pen_map,
    const unsigned int* __restrict__ pen_toks,
    unsigned int n_pen,
    float rep_pen,
    float pres_pen,
    float freq_pen,
    const unsigned int* __restrict__ extra_toks,
    unsigned int n_extra,
    unsigned int b_count
) {
    const unsigned int b = blockIdx.x;
    if (b >= b_count) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31U;

    const float* row = logits_base + (size_t)b * Q4_VOCAB_SIZE;
    unsigned int* my_ids = out_ids + (size_t)b * 256U;
    float* my_vals = out_vals + (size_t)b * 256U;

    __shared__ unsigned int s_hist[256];
    __shared__ unsigned int s_meta[12];
    __shared__ unsigned int s_out_cnt;
    __shared__ unsigned int s_bloom[1024];
    __shared__ unsigned int s_extra[8];

    if (n_pen > 0U) {
        for (unsigned int i = tid; i < 1024U; i += 256U) s_bloom[i] = 0U;
        __syncthreads();
        for (unsigned int i = tid; i < n_pen; i += 256U) {
            unsigned int t = pen_toks[i];
            if (t < Q4_VOCAB_SIZE) {
                atomicOr(&s_bloom[(t >> 5) & 1023U], 1U << (t & 31U));
            }
        }
    }
    if (tid < 8U && tid < n_extra) {
        s_extra[tid] = extra_toks[tid];
    }
    const unsigned int top_n = (Q4_VOCAB_SIZE < 256U) ? Q4_VOCAB_SIZE : 256U;
    if (tid == 0U) {
        s_meta[0] = 0U;
        s_meta[1] = top_n;
    }
    __syncthreads();

    const unsigned int v4_n = Q4_VOCAB_SIZE >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (unsigned int pass = 0U; pass < 4U; ++pass) {
        const unsigned int shift = 24U - pass * 8U;
        const unsigned int filt_shift = shift + 8U;
        s_hist[tid] = 0U;
        __syncthreads();

        const unsigned int pref = s_meta[0];
        if (pass == 0U) {
            for (unsigned int r4 = tid; r4 < v4_n; r4 += 256U) {
                float4 v4 = __ldg(&row4[r4]);
                unsigned int base = r4 << 2;
                unsigned int o0 = q4_float_to_ordered(q4_apply_tok_penalty(v4.x, base + 0U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                unsigned int o1 = q4_float_to_ordered(q4_apply_tok_penalty(v4.y, base + 1U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                unsigned int o2 = q4_float_to_ordered(q4_apply_tok_penalty(v4.z, base + 2U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                unsigned int o3 = q4_float_to_ordered(q4_apply_tok_penalty(v4.w, base + 3U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                atomicAdd(&s_hist[(o0 >> 24) & 0xFFU], 1U);
                atomicAdd(&s_hist[(o1 >> 24) & 0xFFU], 1U);
                atomicAdd(&s_hist[(o2 >> 24) & 0xFFU], 1U);
                atomicAdd(&s_hist[(o3 >> 24) & 0xFFU], 1U);
            }
            for (unsigned int r = (v4_n << 2) + tid; r < Q4_VOCAB_SIZE; r += 256U) {
                unsigned int ov = q4_float_to_ordered(q4_apply_tok_penalty(__ldg(&row[r]), r, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                atomicAdd(&s_hist[(ov >> 24) & 0xFFU], 1U);
            }
        } else {
            for (unsigned int r4 = tid; r4 < v4_n; r4 += 256U) {
                float4 v4 = __ldg(&row4[r4]);
                unsigned int base = r4 << 2;
                unsigned int o0 = q4_float_to_ordered(q4_apply_tok_penalty(v4.x, base + 0U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                unsigned int o1 = q4_float_to_ordered(q4_apply_tok_penalty(v4.y, base + 1U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                unsigned int o2 = q4_float_to_ordered(q4_apply_tok_penalty(v4.z, base + 2U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                unsigned int o3 = q4_float_to_ordered(q4_apply_tok_penalty(v4.w, base + 3U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                if ((o0 >> filt_shift) == pref) atomicAdd(&s_hist[(o0 >> shift) & 0xFFU], 1U);
                if ((o1 >> filt_shift) == pref) atomicAdd(&s_hist[(o1 >> shift) & 0xFFU], 1U);
                if ((o2 >> filt_shift) == pref) atomicAdd(&s_hist[(o2 >> shift) & 0xFFU], 1U);
                if ((o3 >> filt_shift) == pref) atomicAdd(&s_hist[(o3 >> shift) & 0xFFU], 1U);
            }
            for (unsigned int r = (v4_n << 2) + tid; r < Q4_VOCAB_SIZE; r += 256U) {
                unsigned int ov = q4_float_to_ordered(q4_apply_tok_penalty(__ldg(&row[r]), r, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra));
                if ((ov >> filt_shift) == pref) atomicAdd(&s_hist[(ov >> shift) & 0xFFU], 1U);
            }
        }
        __syncthreads();

        if (tid == 0U) {
            unsigned int rem = s_meta[1];
            unsigned int chosen = 0U;
            for (int bin = 255; bin >= 0; --bin) {
                unsigned int c = s_hist[bin];
                if (c >= rem) {
                    chosen = (unsigned int)bin;
                    break;
                }
                rem -= c;
            }
            s_meta[0] = (pref << 8U) | chosen;
            s_meta[1] = rem;
        }
        __syncthreads();
    }

    const unsigned int thresh = s_meta[0];
    if (tid == 0U) s_out_cnt = 0U;
    __syncthreads();

    for (unsigned int r4 = tid; r4 < v4_n; r4 += 256U) {
        float4 v4 = __ldg(&row4[r4]);
        unsigned int base = r4 << 2;
        float f0 = q4_apply_tok_penalty(v4.x, base + 0U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra);
        float f1 = q4_apply_tok_penalty(v4.y, base + 1U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra);
        float f2 = q4_apply_tok_penalty(v4.z, base + 2U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra);
        float f3 = q4_apply_tok_penalty(v4.w, base + 3U, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra);
        unsigned int o0 = q4_float_to_ordered(f0);
        unsigned int o1 = q4_float_to_ordered(f1);
        unsigned int o2 = q4_float_to_ordered(f2);
        unsigned int o3 = q4_float_to_ordered(f3);
        if (o0 > thresh) { unsigned int p = atomicAdd(&s_out_cnt, 1U); if (p < top_n) { my_ids[p] = base + 0U; my_vals[p] = f0; } }
        if (o1 > thresh) { unsigned int p = atomicAdd(&s_out_cnt, 1U); if (p < top_n) { my_ids[p] = base + 1U; my_vals[p] = f1; } }
        if (o2 > thresh) { unsigned int p = atomicAdd(&s_out_cnt, 1U); if (p < top_n) { my_ids[p] = base + 2U; my_vals[p] = f2; } }
        if (o3 > thresh) { unsigned int p = atomicAdd(&s_out_cnt, 1U); if (p < top_n) { my_ids[p] = base + 3U; my_vals[p] = f3; } }
    }
    for (unsigned int r = (v4_n << 2) + tid; r < Q4_VOCAB_SIZE; r += 256U) {
        float fv = q4_apply_tok_penalty(__ldg(&row[r]), r, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra);
        if (q4_float_to_ordered(fv) > thresh) {
            unsigned int p = atomicAdd(&s_out_cnt, 1U);
            if (p < top_n) { my_ids[p] = r; my_vals[p] = fv; }
        }
    }
    __syncthreads();

    unsigned int cur = s_out_cnt;
    for (unsigned int base = 0U; base < Q4_VOCAB_SIZE && cur < top_n; base += 256U) {
        const unsigned int r = base + tid;
        float fv = 0.0f;
        unsigned int is_tie = 0U;
        if (r < Q4_VOCAB_SIZE) {
            fv = q4_apply_tok_penalty(__ldg(&row[r]), r, b, pen_map, n_pen, rep_pen, pres_pen, freq_pen, s_bloom, s_extra, n_extra);
            if (q4_float_to_ordered(fv) == thresh) is_tie = 1U;
        }
        unsigned int mask = __ballot_sync(0xffffffffU, is_tie != 0U);
        unsigned int w_off = __popc(mask & ((1U << lane) - 1U));
        unsigned int w_tot = __popc(mask);
        if (lane == 0U) s_meta[2U + warp] = w_tot;
        __syncthreads();
        if (tid == 0U) {
            unsigned int run = 0U;
            for (unsigned int w = 0U; w < 8U; ++w) {
                unsigned int c = s_meta[2U + w];
                s_meta[2U + w] = run;
                run += c;
            }
            s_meta[10] = run;
        }
        __syncthreads();
        if (is_tie != 0U) {
            unsigned int dst = cur + s_meta[2U + warp] + w_off;
            if (dst < top_n) {
                my_ids[dst] = r;
                my_vals[dst] = fv;
            }
        }
        cur += s_meta[10];
        __syncthreads();
    }
}

} // extern "C"
