// Sinter CUDA Dense Persistent Megakernel (NVRTC runtime-compiled with model-specific #defines).
// Supports Qwen3, Qwen2, Llama 3, and Mistral dense models (4-bit MLX & GGUF repacked to 4-bit G=64).
//
// Weight layout for every [M, K] Q4 matrix (group_size = 64):
//   - w_u4: [M * (K / 32)] uint4   (2 uint4 = 8 u32 = 64 nibbles per group; 100% 128-bit coalesced)
//   - sb:   [M * (K / 64)] half2   (scale = .x, bias = .y per 64-element group)

#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <mma.h>

namespace cg = cooperative_groups;
namespace wmma = nvcuda::wmma;

struct Q4Mat {
    const uint4* w_u4;
    const half2* sb;
};

struct DenseLayerDesc {
    const float* input_norm;
    const float* post_norm;
    Q4Mat q_proj;
    Q4Mat k_proj;
    Q4Mat v_proj;
    const float* q_bias;   // nullable
    const float* k_bias;   // nullable
    const float* v_bias;   // nullable
    const float* q_norm;   // nullable (Qwen3 per-head RMSNorm)
    const float* k_norm;   // nullable
    Q4Mat o_proj;
    Q4Mat gate_proj;
    Q4Mat up_proj;
    Q4Mat down_proj;
    half* k_cache;         // [MAX_SEQ, NUM_KV_HEADS * HEAD_DIM]
    half* v_cache;         // [MAX_SEQ, NUM_KV_HEADS * HEAD_DIM]
};

struct DenseModelDesc {
    const DenseLayerDesc* layers;
    Q4Mat embed_q4;        // [VOCAB, H] (used if embed_f16 == nullptr)
    const half* embed_f16; // optional unquantized F16 embeddings
    const float* final_norm;
    Q4Mat lm_head_q4;      // [VOCAB, H] (used if lm_head_f16 == nullptr)
    const half* lm_head_f16;
    const float* rope_cos; // [MAX_SEQ, ROTARY_HALF]
    const float* rope_sin; // [MAX_SEQ, ROTARY_HALF]
};

struct DenseScratch {
    float* x_cur;          // [H]
    float* x_norm;         // [H]
    float* q_buf;          // [NUM_Q_HEADS * HEAD_DIM]
    float* k_buf;          // [NUM_KV_HEADS * HEAD_DIM]
    float* v_buf;          // [NUM_KV_HEADS * HEAD_DIM]
    float* attn_out;       // [NUM_Q_HEADS * HEAD_DIM]
    float* ffn_act;        // [INTER]
    float* logits;         // [VOCAB]
    float* part_max_val;   // [MAX_BLOCKS]
    unsigned int* part_max_idx; // [MAX_BLOCKS]
    unsigned int* out_token;    // [1]
    float* split_m;        // [NUM_Q_HEADS * MAX_ATTN_SPLITS]
    float* split_l;        // [NUM_Q_HEADS * MAX_ATTN_SPLITS]
    float* split_o;        // [NUM_Q_HEADS * MAX_ATTN_SPLITS * HEAD_DIM]
};

// Zero-bank-conflict shared-memory packing of float vector x[0..K) in full FP32:
// Each 32-element half-group (4 uint32 words of 8 nibbles) is stored in 33 floats
// (stride 33 -> gcd(33, 32) = 1 => ZERO shared-memory bank conflicts, ZERO FP16 overflow!).
// Within each 8-element word, elements are stored interleaved as:
//   (x0,x4), (x1,x5), (x2,x6), (x3,x7)
// matching the `(w >> shift) & 0x000F000FU` FP16 magic-bias nibble unpack (zero I2F!).
__device__ __forceinline__ void pack_f32_to_smem_padded(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int k
) {
    unsigned int num_blocks8 = k >> 3;
    for (unsigned int b8 = threadIdx.x; b8 < num_blocks8; b8 += blockDim.x) {
        unsigned int half_grp = b8 >> 2;       // which 32-element half-group
        unsigned int wi = b8 & 3;              // 0..3 inside half-group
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

// Fast warp-level vectorized Q4 dot product: row of [M, K] dot sx (bank-conflict-free FP32 smem).
// 32 lanes read 16 groups (1024 weights = 512 bytes) per iteration with 100% 128-bit coalescing,
// FP16 magic-bias nibble unpack (zero I2F), full FP32 accumulation (zero overflow), and zero bank conflicts.
__device__ __forceinline__ float q4_row_dot_smem_fp32(
    const uint4* __restrict__ w_u4,
    const half2* __restrict__ sb,
    const float* __restrict__ sx,
    unsigned int row,
    unsigned int k,
    unsigned int lane
) {
    unsigned int groups = k >> 6;          // k / 64
    unsigned int u4_per_row = k >> 5;      // k / 32
    const uint4* row_w = w_u4 + (size_t)row * u4_per_row;
    const half2* row_sb = sb + (size_t)row * groups;

    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
    float acc = 0.0f;
    unsigned int g_lane = lane >> 1;       // 0..15
    unsigned int half_g = lane & 1;        // 0..1

    for (unsigned int g = 0; g < groups; g += 16) {
        unsigned int grp = g + g_lane;
        if (grp < groups) {
            unsigned int hg_idx = grp * 2 + half_g;
            uint4 packed = __ldg(row_w + hg_idx);
            float2 sbf = __half22float2(__ldg(row_sb + grp));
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

// Same vectorized Q4 dot product reading x directly from global memory (for K > shared memory budget)
__device__ __forceinline__ float q4_row_dot_gmem(
    const uint4* __restrict__ w_u4,
    const half2* __restrict__ sb,
    const float* __restrict__ x,
    unsigned int row,
    unsigned int k,
    unsigned int lane
) {
    unsigned int groups = k >> 6;
    unsigned int u4_per_row = k >> 5;
    const uint4* row_w = w_u4 + (size_t)row * u4_per_row;
    const half2* row_sb = sb + (size_t)row * groups;

    float acc = 0.0f;
    unsigned int g_lane = lane >> 1;
    unsigned int half_g = lane & 1;

    for (unsigned int g = 0; g < groups; g += 16) {
        unsigned int grp = g + g_lane;
        if (grp < groups) {
            uint4 packed = row_w[grp * 2 + half_g];
            float2 sbf = __half22float2(row_sb[grp]);
            float s = sbf.x;
            float b = sbf.y;
            const float* xp = x + (grp << 6) + (half_g << 5);

            float dot_q = 0.0f;
            float sum_x = 0.0f;
            unsigned int words[4] = { packed.x, packed.y, packed.z, packed.w };
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int w = words[wi];
                float4 x0 = __ldg(reinterpret_cast<const float4*>(xp + wi * 8));
                float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + wi * 8 + 4));
                dot_q = fmaf((float)(w & 0xFU), x0.x, dot_q);
                dot_q = fmaf((float)((w >> 4) & 0xFU), x0.y, dot_q);
                dot_q = fmaf((float)((w >> 8) & 0xFU), x0.z, dot_q);
                dot_q = fmaf((float)((w >> 12) & 0xFU), x0.w, dot_q);
                dot_q = fmaf((float)((w >> 16) & 0xFU), x1.x, dot_q);
                dot_q = fmaf((float)((w >> 20) & 0xFU), x1.y, dot_q);
                dot_q = fmaf((float)((w >> 24) & 0xFU), x1.z, dot_q);
                dot_q = fmaf((float)((w >> 28) & 0xFU), x1.w, dot_q);
                sum_x += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            }
            acc = fmaf(dot_q, s, fmaf(sum_x, b, acc));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffU, acc, off);
    }
    return acc;
}

__device__ __forceinline__ float f16_row_dot_smem(
    const half* __restrict__ w_f16,
    const float* __restrict__ sx,
    unsigned int row,
    unsigned int k,
    unsigned int lane
) {
    const half* rw = w_f16 + (size_t)row * k;
    float acc = 0.0f;
    for (unsigned int i = lane * 2; i < k; i += 64) {
        float2 wf = __half22float2(*reinterpret_cast<const half2*>(rw + i));
        acc = fmaf(wf.x, sx[i], fmaf(wf.y, sx[i + 1], acc));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffU, acc, off);
    }
    return acc;
}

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

__device__ __forceinline__ float norm_w_f32(float w) {
#if DENSE_RMS_UNIT_OFFSET
    return 1.0f + w;
#else
    return w;
#endif
}

__device__ __forceinline__ float apply_attn_softcap_f32(float s) {
#if DENSE_HAS_ATTN_SOFTCAP
    return DENSE_ATTN_SOFTCAP * tanhf(s / DENSE_ATTN_SOFTCAP);
#else
    return s;
#endif
}

__device__ __forceinline__ float apply_final_softcap_f32(float v) {
#if DENSE_HAS_FINAL_SOFTCAP
    return DENSE_FINAL_SOFTCAP * tanhf(v / DENSE_FINAL_SOFTCAP);
#else
    return v;
#endif
}

__device__ __forceinline__ void block_rmsnorm_to_buf(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dst,
    unsigned int n,
    float eps,
    float* __restrict__ reduce_smem
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffU, sum_sq, off);
    }
    if (lane == 0) reduce_smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? reduce_smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, off);
        }
        if (lane == 0) reduce_smem[0] = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    float inv = reduce_smem[0];
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        dst[i] = x[i] * inv * norm_w_f32(w[i]);
    }
}

#ifndef DENSE_FFN_ACT
#define DENSE_FFN_ACT 0
#endif

__device__ __forceinline__ float silu_f32(float x) {
#if DENSE_FFN_ACT == 1
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
#elif DENSE_FFN_ACT == 2
    float r = fmaxf(x, 0.0f);
    return r * r;
#else
    return x / (1.0f + expf(-x));
#endif
}

extern "C" {

// Benchmark kernel for our bank-conflict-free uint4 + FP16 magic-bias + FP32 accum Q4 matvec
__global__ void bench_q4_vec_smem(
    const uint4* __restrict__ w_u4,
    const half2* __restrict__ sb,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int m,
    unsigned int k
) {
    extern __shared__ float sx[];
    pack_f32_to_smem_padded(x, sx, k);
    __syncthreads();

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned int row = blockIdx.x * warps_per_block + warp_id;
    if (row < m) {
        float v = q4_row_dot_smem_fp32(w_u4, sb, sx, row, k, lane);
        if (lane == 0) y[row] = v;
    }
}

// ============================================================================
// Persistent Cooperative Dense Decode / Prefill Megakernel
// Processes 1..num_tokens sequentially inside ONE cooperative GPU launch!
// If compute_logits != 0, computes full vocab logits + argmax on the FINAL token.
// ============================================================================
__global__ void dense_forward_persistent(
    DenseModelDesc model,
    DenseScratch sc,
    const unsigned int* __restrict__ token_ids,
    unsigned int num_tokens,
    unsigned int start_pos,
    unsigned int compute_logits
) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float smem[];
    // smem layout: [0..32) warp reduction scratch, [32..32 + SMEM_VEC_CAP) cached input vector
    float* red = smem;
    float* svec = smem + 32;

    unsigned int bid = blockIdx.x;
    unsigned int num_blocks = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp_in_blk = tid >> 5;
    unsigned int warps_per_blk = blockDim.x >> 5;
    unsigned int global_warp = bid * warps_per_blk + warp_in_blk;
    unsigned int total_warps = num_blocks * warps_per_blk;

    const unsigned int q_dim = NUM_Q_HEADS * HEAD_DIM;
    const unsigned int kv_dim = NUM_KV_HEADS * HEAD_DIM;
    const unsigned int qkv_total = q_dim + 2 * kv_dim;
    const float attn_scale = rsqrtf((float)HEAD_DIM);

    for (unsigned int tok_i = 0; tok_i < num_tokens; ++tok_i) {
        unsigned int tok_id = token_ids[tok_i];
        unsigned int pos = start_pos + tok_i;

        // Step 0: Token embedding lookup -> sc.x_cur[0..H)
        if (bid == 0) {
            if (model.embed_f16 != nullptr) {
                const half* row = model.embed_f16 + (size_t)tok_id * HIDDEN_SIZE;
                for (unsigned int i = tid; i < HIDDEN_SIZE; i += blockDim.x) {
                    sc.x_cur[i] = __half2float(row[i]);
                }
            } else {
                unsigned int u4_per_row = HIDDEN_SIZE >> 5;
                unsigned int groups = HIDDEN_SIZE >> 6;
                const uint4* row_w = model.embed_q4.w_u4 + (size_t)tok_id * u4_per_row;
                const half2* row_sb = model.embed_q4.sb + (size_t)tok_id * groups;
                for (unsigned int i = tid; i < HIDDEN_SIZE; i += blockDim.x) {
                    unsigned int g = i >> 6;
                    unsigned int in_g = i & 63;
                    unsigned int u4_idx = g * 2 + (in_g >> 5);
                    unsigned int word_in_u4 = (in_g >> 3) & 3;
                    unsigned int nib = in_g & 7;
                    uint4 packed = row_w[u4_idx];
                    unsigned int w = (word_in_u4 == 0) ? packed.x :
                                     (word_in_u4 == 1) ? packed.y :
                                     (word_in_u4 == 2) ? packed.z : packed.w;
                    float2 sbf = __half22float2(row_sb[g]);
                    float q = (float)((w >> (nib * 4)) & 0xFU);
                    sc.x_cur[i] = fmaf(q, sbf.x, sbf.y);
                }
            }
        }
        grid.sync();

        // Transformer layers
        for (unsigned int layer = 0; layer < NUM_LAYERS; ++layer) {
            const DenseLayerDesc ld = model.layers[layer];

            // 1. Input RMSNorm -> sc.x_norm (computed in block 0, then cached into svec on every block)
            if (bid == 0) {
                block_rmsnorm_to_buf(sc.x_cur, ld.input_norm, sc.x_norm, HIDDEN_SIZE, RMS_EPS, red);
            }
            grid.sync();

            // Load x_norm into bank-conflict-free FP32 shared memory on every block
            pack_f32_to_smem_padded(sc.x_norm, svec, HIDDEN_SIZE);
            __syncthreads();

            // 2. Fused Q, K, V projections (all warps across all blocks split qkv_total rows)
            for (unsigned int r = global_warp; r < qkv_total; r += total_warps) {
                if (r < q_dim) {
                    float v = q4_row_dot_smem_fp32(ld.q_proj.w_u4, ld.q_proj.sb, svec, r, HIDDEN_SIZE, lane);
                    if (lane == 0) {
                        if (ld.q_bias != nullptr) v += ld.q_bias[r];
                        sc.q_buf[r] = v;
                    }
                } else if (r < q_dim + kv_dim) {
                    unsigned int kr = r - q_dim;
                    float v = q4_row_dot_smem_fp32(ld.k_proj.w_u4, ld.k_proj.sb, svec, kr, HIDDEN_SIZE, lane);
                    if (lane == 0) {
                        if (ld.k_bias != nullptr) v += ld.k_bias[kr];
                        sc.k_buf[kr] = v;
                    }
                } else {
                    unsigned int vr = r - q_dim - kv_dim;
                    float v = q4_row_dot_smem_fp32(ld.v_proj.w_u4, ld.v_proj.sb, svec, vr, HIDDEN_SIZE, lane);
                    if (lane == 0) {
                        if (ld.v_bias != nullptr) v += ld.v_bias[vr];
                        sc.v_buf[vr] = v;
                        ld.v_cache[(size_t)pos * kv_dim + vr] = __float2half(v);
                    }
                }
            }
            grid.sync();

            // 3. Per-head Q/K RMSNorm (Qwen3) + NeoX RoPE + write K cache
            const float* cos_row = model.rope_cos + (size_t)pos * ROTARY_HALF;
            const float* sin_row = model.rope_sin + (size_t)pos * ROTARY_HALF;
            for (unsigned int h = global_warp; h < NUM_Q_HEADS + NUM_KV_HEADS; h += total_warps) {
                bool is_q = (h < NUM_Q_HEADS);
                unsigned int h_idx = is_q ? h : (h - NUM_Q_HEADS);
                float* vec = is_q ? (sc.q_buf + h_idx * HEAD_DIM) : (sc.k_buf + h_idx * HEAD_DIM);
                const float* norm_w = is_q ? ld.q_norm : ld.k_norm;

                if (norm_w != nullptr) {
                    float sq = 0.0f;
                    for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
                        float val = vec[d];
                        sq += val * val;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        sq += __shfl_down_sync(0xffffffffU, sq, off);
                    }
                    float inv = rsqrtf(__shfl_sync(0xffffffffU, sq, 0) / (float)HEAD_DIM + RMS_EPS);
                    for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
                        vec[d] = vec[d] * inv * norm_w_f32(norm_w[d]);
                    }
                }
                // Apply NeoX half-split RoPE to [0..ROTARY_DIM)
                for (unsigned int d = lane; d < ROTARY_HALF; d += 32) {
                    float c = cos_row[d];
                    float s = sin_row[d];
                    float v0 = vec[d];
                    float v1 = vec[d + ROTARY_HALF];
                    vec[d] = v0 * c - v1 * s;
                    vec[d + ROTARY_HALF] = v1 * c + v0 * s;
                }
                if (!is_q) {
                    half* k_dst = ld.k_cache + (size_t)pos * kv_dim + h_idx * HEAD_DIM;
                    for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
                        k_dst[d] = __float2half(vec[d]);
                    }
                }
            }
            grid.sync();

            // 4. Parallel GQA Attention with Split-K FlashDecoding for long contexts!
            // When seq_len >= 128 and we have >= 2x blocks per Q head, split KV scan across up to MAX_ATTN_SPLITS blocks/head
            // so ~90% of A100 SMs stay busy instead of only NUM_Q_HEADS blocks!
            {
                unsigned int seq_len = pos + 1;
                unsigned int splits = 1;
                if (seq_len >= 128 && num_blocks >= NUM_Q_HEADS * 2) {
                    splits = num_blocks / NUM_Q_HEADS;
                    if (splits > MAX_ATTN_SPLITS) splits = MAX_ATTN_SPLITS;
                }
                const unsigned int elems_per_lane = HEAD_DIM / 32;
                const unsigned int lane_base = lane * elems_per_lane;

                if (splits == 1) {
                    for (unsigned int qh = bid; qh < NUM_Q_HEADS; qh += num_blocks) {
                        unsigned int kvh = qh / GQA_RATIO;
                        const float* q_ptr = sc.q_buf + qh * HEAD_DIM;
                        for (unsigned int d = tid; d < HEAD_DIM; d += blockDim.x) {
                            svec[d] = q_ptr[d] * attn_scale;
                        }
                        __syncthreads();

                        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (unsigned int di = 0; di < elems_per_lane; ++di) {
                            q_reg[di] = svec[lane_base + di];
                        }
                        float m_local = -1e30f;
                        float l_local = 0.0f;
                        float o_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                        for (unsigned int t = warp_in_blk; t < seq_len; t += warps_per_blk) {
                            const half* kt = ld.k_cache + (size_t)t * kv_dim + kvh * HEAD_DIM + lane_base;
                            const half* vt = ld.v_cache + (size_t)t * kv_dim + kvh * HEAD_DIM + lane_base;
                            float score = 0.0f;
                            if (elems_per_lane == 4) {
                                uint2 kv = __ldg(reinterpret_cast<const uint2*>(kt));
                                float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
                                float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
                                score = fmaf(q_reg[0], k0.x, fmaf(q_reg[1], k0.y, fmaf(q_reg[2], k1.x, q_reg[3] * k1.y)));
                            } else {
                                #pragma unroll
                                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                    score = fmaf(q_reg[di], __half2float(__ldg(kt + di)), score);
                                }
                            }
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                score += __shfl_down_sync(0xffffffffU, score, off);
                            }
                            score = apply_attn_softcap_f32(__shfl_sync(0xffffffffU, score, 0));

                            float m_new = fmaxf(m_local, score);
                            float alpha = expf(m_local - m_new);
                            float p = expf(score - m_new);
                            l_local = l_local * alpha + p;
                            if (elems_per_lane == 4) {
                                uint2 vv = __ldg(reinterpret_cast<const uint2*>(vt));
                                float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
                                float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
                                o_local[0] = fmaf(p, v0.x, o_local[0] * alpha);
                                o_local[1] = fmaf(p, v0.y, o_local[1] * alpha);
                                o_local[2] = fmaf(p, v1.x, o_local[2] * alpha);
                                o_local[3] = fmaf(p, v1.y, o_local[3] * alpha);
                            } else {
                                #pragma unroll
                                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                    o_local[di] = fmaf(p, __half2float(__ldg(vt + di)), o_local[di] * alpha);
                                }
                            }
                            m_local = m_new;
                        }

                        float* wm = svec + HEAD_DIM;
                        float* wl = wm + warps_per_blk;
                        float* wo = wl + warps_per_blk;
                        if (lane == 0) { wm[warp_in_blk] = m_local; wl[warp_in_blk] = l_local; }
                        #pragma unroll
                        for (unsigned int di = 0; di < elems_per_lane; ++di) {
                            wo[warp_in_blk * HEAD_DIM + lane_base + di] = o_local[di];
                        }
                        __syncthreads();

                        if (warp_in_blk == 0) {
                            float m_all = -1e30f;
                            for (unsigned int w = 0; w < warps_per_blk; ++w) m_all = fmaxf(m_all, wm[w]);
                            float l_all = 0.0f;
                            float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            for (unsigned int w = 0; w < warps_per_blk; ++w) {
                                float scale_w = (wl[w] > 0.0f) ? expf(wm[w] - m_all) : 0.0f;
                                l_all += wl[w] * scale_w;
                                #pragma unroll
                                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                    out_v[di] = fmaf(wo[w * HEAD_DIM + lane_base + di], scale_w, out_v[di]);
                                }
                            }
                            float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
                            float* dst = sc.attn_out + qh * HEAD_DIM;
                            #pragma unroll
                            for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                dst[lane_base + di] = out_v[di] * inv_l;
                            }
                        }
                        __syncthreads();
                    }
                    grid.sync();
                } else {
                    // Split-K Pass 1: blocks 0..(NUM_Q_HEADS * splits) scan disjoint KV slices in parallel
                    if (bid < NUM_Q_HEADS * splits) {
                        unsigned int qh = bid / splits;
                        unsigned int sp = bid % splits;
                        unsigned int kvh = qh / GQA_RATIO;
                        unsigned int chunk = (seq_len + splits - 1) / splits;
                        unsigned int t_start = sp * chunk;
                        unsigned int t_end = t_start + chunk;
                        if (t_end > seq_len) t_end = seq_len;

                        const float* q_ptr = sc.q_buf + qh * HEAD_DIM;
                        for (unsigned int d = tid; d < HEAD_DIM; d += blockDim.x) {
                            svec[d] = q_ptr[d] * attn_scale;
                        }
                        __syncthreads();

                        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (unsigned int di = 0; di < elems_per_lane; ++di) {
                            q_reg[di] = svec[lane_base + di];
                        }
                        float m_local = -1e30f;
                        float l_local = 0.0f;
                        float o_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                        for (unsigned int t = t_start + warp_in_blk; t < t_end; t += warps_per_blk) {
                            const half* kt = ld.k_cache + (size_t)t * kv_dim + kvh * HEAD_DIM + lane_base;
                            const half* vt = ld.v_cache + (size_t)t * kv_dim + kvh * HEAD_DIM + lane_base;
                            float score = 0.0f;
                            if (elems_per_lane == 4) {
                                uint2 kv = __ldg(reinterpret_cast<const uint2*>(kt));
                                float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
                                float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
                                score = fmaf(q_reg[0], k0.x, fmaf(q_reg[1], k0.y, fmaf(q_reg[2], k1.x, q_reg[3] * k1.y)));
                            } else {
                                #pragma unroll
                                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                    score = fmaf(q_reg[di], __half2float(__ldg(kt + di)), score);
                                }
                            }
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                score += __shfl_down_sync(0xffffffffU, score, off);
                            }
                            score = apply_attn_softcap_f32(__shfl_sync(0xffffffffU, score, 0));

                            float m_new = fmaxf(m_local, score);
                            float alpha = expf(m_local - m_new);
                            float p = expf(score - m_new);
                            l_local = l_local * alpha + p;
                            if (elems_per_lane == 4) {
                                uint2 vv = __ldg(reinterpret_cast<const uint2*>(vt));
                                float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
                                float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
                                o_local[0] = fmaf(p, v0.x, o_local[0] * alpha);
                                o_local[1] = fmaf(p, v0.y, o_local[1] * alpha);
                                o_local[2] = fmaf(p, v1.x, o_local[2] * alpha);
                                o_local[3] = fmaf(p, v1.y, o_local[3] * alpha);
                            } else {
                                #pragma unroll
                                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                    o_local[di] = fmaf(p, __half2float(__ldg(vt + di)), o_local[di] * alpha);
                                }
                            }
                            m_local = m_new;
                        }

                        float* wm = svec + HEAD_DIM;
                        float* wl = wm + warps_per_blk;
                        float* wo = wl + warps_per_blk;
                        if (lane == 0) { wm[warp_in_blk] = m_local; wl[warp_in_blk] = l_local; }
                        #pragma unroll
                        for (unsigned int di = 0; di < elems_per_lane; ++di) {
                            wo[warp_in_blk * HEAD_DIM + lane_base + di] = o_local[di];
                        }
                        __syncthreads();

                        if (warp_in_blk == 0) {
                            float m_sp = -1e30f;
                            for (unsigned int w = 0; w < warps_per_blk; ++w) m_sp = fmaxf(m_sp, wm[w]);
                            float l_sp = 0.0f;
                            float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            for (unsigned int w = 0; w < warps_per_blk; ++w) {
                                float scale_w = (wl[w] > 0.0f) ? expf(wm[w] - m_sp) : 0.0f;
                                l_sp += wl[w] * scale_w;
                                #pragma unroll
                                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                    out_v[di] = fmaf(wo[w * HEAD_DIM + lane_base + di], scale_w, out_v[di]);
                                }
                            }
                            unsigned int slot = qh * MAX_ATTN_SPLITS + sp;
                            if (lane == 0) {
                                sc.split_m[slot] = m_sp;
                                sc.split_l[slot] = l_sp;
                            }
                            float* dst_o = sc.split_o + (size_t)slot * HEAD_DIM;
                            #pragma unroll
                            for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                dst_o[lane_base + di] = out_v[di];
                            }
                        }
                    }
                    grid.sync();

                    // Split-K Pass 2: warp 0 of blocks 0..NUM_Q_HEADS merges all splits into sc.attn_out
                    if (bid < NUM_Q_HEADS && warp_in_blk == 0) {
                        unsigned int qh = bid;
                        float m_all = -1e30f;
                        for (unsigned int sp = 0; sp < splits; ++sp) {
                            m_all = fmaxf(m_all, sc.split_m[qh * MAX_ATTN_SPLITS + sp]);
                        }
                        float l_all = 0.0f;
                        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (unsigned int sp = 0; sp < splits; ++sp) {
                            unsigned int slot = qh * MAX_ATTN_SPLITS + sp;
                            float lsp = sc.split_l[slot];
                            float scale_sp = (lsp > 0.0f) ? expf(sc.split_m[slot] - m_all) : 0.0f;
                            l_all += lsp * scale_sp;
                            const float* src_o = sc.split_o + (size_t)slot * HEAD_DIM;
                            #pragma unroll
                            for (unsigned int di = 0; di < elems_per_lane; ++di) {
                                out_v[di] = fmaf(src_o[lane_base + di], scale_sp, out_v[di]);
                            }
                        }
                        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
                        float* dst = sc.attn_out + qh * HEAD_DIM;
                        #pragma unroll
                        for (unsigned int di = 0; di < elems_per_lane; ++di) {
                            dst[lane_base + di] = out_v[di] * inv_l;
                        }
                    }
                    grid.sync();
                }
            }

            // 5. O-projection + residual add -> sc.x_cur
            pack_f32_to_smem_padded(sc.attn_out, svec, q_dim);
            __syncthreads();
            for (unsigned int r = global_warp; r < HIDDEN_SIZE; r += total_warps) {
                float v = q4_row_dot_smem_fp32(ld.o_proj.w_u4, ld.o_proj.sb, svec, r, q_dim, lane);
                if (lane == 0) sc.x_cur[r] += v;
            }
            grid.sync();

            // 6. Post-attention RMSNorm -> sc.x_norm
            if (bid == 0) {
                block_rmsnorm_to_buf(sc.x_cur, ld.post_norm, sc.x_norm, HIDDEN_SIZE, RMS_EPS, red);
            }
            grid.sync();

            pack_f32_to_smem_padded(sc.x_norm, svec, HIDDEN_SIZE);
            __syncthreads();

            // 7. Fused SwiGLU: gate_proj + up_proj -> sc.ffn_act[0..INTER)
            for (unsigned int r = global_warp; r < INTER_SIZE; r += total_warps) {
                float g = q4_row_dot_smem_fp32(ld.gate_proj.w_u4, ld.gate_proj.sb, svec, r, HIDDEN_SIZE, lane);
                float u = q4_row_dot_smem_fp32(ld.up_proj.w_u4, ld.up_proj.sb, svec, r, HIDDEN_SIZE, lane);
                if (lane == 0) {
                    sc.ffn_act[r] = silu_f32(g) * u;
                }
            }
            grid.sync();

            // 8. Down-projection + residual add -> sc.x_cur
            // Stride-33 FP32 padded smem takes (INTER_SIZE/32)*33 floats (fits up to INTER_SIZE=10240 in 42KB)
            if (((INTER_SIZE >> 5) * 33) <= SMEM_VEC_CAP) {
                pack_f32_to_smem_padded(sc.ffn_act, svec, INTER_SIZE);
                __syncthreads();
                for (unsigned int r = global_warp; r < HIDDEN_SIZE; r += total_warps) {
                    float v = q4_row_dot_smem_fp32(ld.down_proj.w_u4, ld.down_proj.sb, svec, r, INTER_SIZE, lane);
                    if (lane == 0) sc.x_cur[r] += v;
                }
            } else {
                for (unsigned int r = global_warp; r < HIDDEN_SIZE; r += total_warps) {
                    float v = q4_row_dot_gmem(ld.down_proj.w_u4, ld.down_proj.sb, sc.ffn_act, r, INTER_SIZE, lane);
                    if (lane == 0) sc.x_cur[r] += v;
                }
            }
            grid.sync();
        }

        // Only compute final norm + LM head + argmax on the last token when requested
        if (compute_logits != 0 && tok_i + 1 == num_tokens) {
            if (bid == 0) {
                block_rmsnorm_to_buf(sc.x_cur, model.final_norm, sc.x_norm, HIDDEN_SIZE, RMS_EPS, red);
            }
            grid.sync();

            if (model.lm_head_f16 != nullptr) {
                for (unsigned int i = tid; i < HIDDEN_SIZE; i += blockDim.x) {
                    svec[i] = sc.x_norm[i];
                }
            } else {
                pack_f32_to_smem_padded(sc.x_norm, svec, HIDDEN_SIZE);
            }
            __syncthreads();

            float blk_max = -1e30f;
            unsigned int blk_idx = 0;
            for (unsigned int r = global_warp; r < VOCAB_SIZE; r += total_warps) {
                float v = (model.lm_head_f16 != nullptr)
                    ? f16_row_dot_smem(model.lm_head_f16, svec, r, HIDDEN_SIZE, lane)
                    : q4_row_dot_smem_fp32(model.lm_head_q4.w_u4, model.lm_head_q4.sb, svec, r, HIDDEN_SIZE, lane);
                if (lane == 0) {
                    v = apply_final_softcap_f32(v);
                    sc.logits[r] = v;
                    if (v > blk_max) {
                        blk_max = v;
                        blk_idx = r;
                    }
                }
            }
            // Reduce argmax within block (across warps)
            float* b_vals = red;
            unsigned int* b_idxs = reinterpret_cast<unsigned int*>(svec);
            if (lane == 0) {
                b_vals[warp_in_blk] = blk_max;
                b_idxs[warp_in_blk] = blk_idx;
            }
            __syncthreads();
            if (tid == 0) {
                float best_v = -1e30f;
                unsigned int best_i = 0;
                for (unsigned int w = 0; w < warps_per_blk; ++w) {
                    if (b_vals[w] > best_v) {
                        best_v = b_vals[w];
                        best_i = b_idxs[w];
                    }
                }
                sc.part_max_val[bid] = best_v;
                sc.part_max_idx[bid] = best_i;
            }
            grid.sync();

            if (bid == 0 && tid == 0) {
                float best_v = -1e30f;
                unsigned int best_i = 0;
                for (unsigned int b = 0; b < num_blocks; ++b) {
                    if (sc.part_max_val[b] > best_v) {
                        best_v = sc.part_max_val[b];
                        best_i = sc.part_max_idx[b];
                    }
                }
                sc.out_token[0] = best_i;
            }
            grid.sync();
        }
    }
}

// ============================================================================
// Batched Multi-Token Prefill Kernels (T <= 64 tokens per chunk, 8x weight reuse)
// ============================================================================

__global__ void prefill_embed_batch(
    DenseModelDesc model,
    const unsigned int* __restrict__ token_ids,
    float* __restrict__ x_cur,
    unsigned int num_tokens
) {
    unsigned int t = blockIdx.x;
    if (t >= num_tokens) return;
    unsigned int tok_id = token_ids[t];
    float* dst = x_cur + (size_t)t * HIDDEN_SIZE;
    if (model.embed_f16 != nullptr) {
        const half* row = model.embed_f16 + (size_t)tok_id * HIDDEN_SIZE;
        for (unsigned int i = threadIdx.x; i < HIDDEN_SIZE; i += blockDim.x) {
            dst[i] = __half2float(row[i]);
        }
    } else {
        unsigned int u4_per_row = HIDDEN_SIZE >> 5;
        unsigned int groups = HIDDEN_SIZE >> 6;
        const uint4* row_w = model.embed_q4.w_u4 + (size_t)tok_id * u4_per_row;
        const half2* row_sb = model.embed_q4.sb + (size_t)tok_id * groups;
        for (unsigned int i = threadIdx.x; i < HIDDEN_SIZE; i += blockDim.x) {
            unsigned int g = i >> 6;
            unsigned int in_g = i & 63;
            unsigned int u4_idx = g * 2 + (in_g >> 5);
            unsigned int word_in_u4 = (in_g >> 3) & 3;
            unsigned int nib = in_g & 7;
            uint4 packed = row_w[u4_idx];
            unsigned int w = (word_in_u4 == 0) ? packed.x :
                             (word_in_u4 == 1) ? packed.y :
                             (word_in_u4 == 2) ? packed.z : packed.w;
            float2 sbf = __half22float2(row_sb[g]);
            float q = (float)((w >> (nib * 4)) & 0xFU);
            dst[i] = fmaf(q, sbf.x, sbf.y);
        }
    }
}

__global__ void prefill_rmsnorm_batch(
    const float* __restrict__ x_in,
    const float* __restrict__ norm_w,
    float* __restrict__ x_out,
    unsigned int num_tokens
) {
    __shared__ float red[32];
    unsigned int t = blockIdx.x;
    if (t >= num_tokens) return;
    block_rmsnorm_to_buf(
        x_in + (size_t)t * HIDDEN_SIZE,
        norm_w,
        x_out + (size_t)t * HIDDEN_SIZE,
        HIDDEN_SIZE,
        RMS_EPS,
        red
    );
}

// Tensor Core WMMA Q4 GEMM: Y[T, M] = X[T, K] * W_q4[M, K]^T (+ bias, or += residual).
// Tile: BM=64 (tokens), BN=64 (output rows), BK=64 (matches Q4 group_size=64 -> 64x weight reuse!).
// Uses 16x16x16 FP16xFP16 -> FP32 Tensor Core MMA (zero FP16 accumulation overflow).
// Grid: (ceil(M / 64), ceil(T / 64), 1), Block: (256, 1, 1) (8 warps in 4x2 grid).
__global__ void prefill_q4_gemm_batch(
    const uint4* __restrict__ w_u4,
    const half2* __restrict__ sb,
    const float* __restrict__ x_in,
    const float* __restrict__ bias,
    float* __restrict__ y_out,
    unsigned int num_tokens,
    unsigned int m,
    unsigned int k,
    unsigned int add_residual
) {
    union TileSmem {
        struct {
            half a[64][72]; // [BM=64][BK=64 + 8 pad] row-major
            half b[64][72]; // [BN=64][BK=64 + 8 pad] row-major (= col-major B^T[BK, BN])
        } ab;
        float c[64][64];    // [BM=64][BN=64] FP32 output staging
    };
    __shared__ TileSmem sm;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int wy = warp_id >> 1; // 0..3 -> 16 rows of T
    const unsigned int wx = warp_id & 1;  // 0..1 -> 32 cols of M (two 16x16 tiles)

    const unsigned int m_base = blockIdx.x * 64;
    const unsigned int t_base = blockIdx.y * 64;
    if (m_base >= m || t_base >= num_tokens) return;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const unsigned int r_load = tid >> 2;        // 0..63
    const unsigned int c_blk = tid & 3;          // 0..3 (each loads 16 elements along K)
    const unsigned int k_off = c_blk * 16;

    const unsigned int u4_per_row = k >> 5;
    const unsigned int groups = k >> 6;
    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);

    const bool t_valid = (t_base + r_load) < num_tokens;
    const bool m_valid = (m_base + r_load) < m;
    const float* x_row_base = x_in + (size_t)(t_base + r_load) * k;
    const uint2* w_row_base = reinterpret_cast<const uint2*>(w_u4 + (size_t)(m_base + r_load) * u4_per_row);
    const half2* sb_row_base = sb + (size_t)(m_base + r_load) * groups;

    for (unsigned int bk = 0; bk < k; bk += 64) {
        // 1. Load X[t_base..+64, bk..+64] -> sm.ab.a[64][72] (clamped to FP16 range)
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

        // 2. Dequantize W_q4[m_base..+64, bk..+64] (exactly 1 Q4 group!) -> sm.ab.b[64][72]
        half* b_dst = &sm.ab.b[r_load][k_off];
        if (m_valid) {
            unsigned int grp = bk >> 6;
            uint2 pw = __ldg(w_row_base + grp * 4 + c_blk);
            half2 sbv = __ldg(sb_row_base + grp);
            half2 scale2 = __low2half2(sbv);
            half2 bias2 = __high2half2(sbv);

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

        // 3. Tensor Core WMMA accumulation across K_tile = 64 (4 x 16 steps)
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

    // 4. Stage FP32 accumulators to sm.c[64][64] and write out with bias/residual + bounds checks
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
                if (bias != nullptr) val += __ldg(bias + col);
                if (add_residual) {
                    y_out[out_row + col] += val;
                } else {
                    y_out[out_row + col] = val;
                }
            }
        }
    }
}

__global__ void prefill_qk_norm_rope_kv_batch(
    DenseLayerDesc ld,
    DenseModelDesc model,
    float* __restrict__ q_buf,
    float* __restrict__ k_buf,
    const float* __restrict__ v_buf,
    unsigned int num_tokens,
    unsigned int start_pos
) {
    unsigned int t = blockIdx.y;
    unsigned int h = blockIdx.x;
    unsigned int lane = threadIdx.x;
    if (t >= num_tokens || h >= NUM_Q_HEADS + NUM_KV_HEADS) return;

    unsigned int pos = start_pos + t;
    unsigned int q_dim = NUM_Q_HEADS * HEAD_DIM;
    unsigned int kv_dim = NUM_KV_HEADS * HEAD_DIM;
    const float* cos_row = model.rope_cos + (size_t)pos * ROTARY_HALF;
    const float* sin_row = model.rope_sin + (size_t)pos * ROTARY_HALF;

    bool is_q = (h < NUM_Q_HEADS);
    unsigned int h_idx = is_q ? h : (h - NUM_Q_HEADS);
    float* vec = is_q ? (q_buf + (size_t)t * q_dim + h_idx * HEAD_DIM)
                      : (k_buf + (size_t)t * kv_dim + h_idx * HEAD_DIM);
    const float* norm_w = is_q ? ld.q_norm : ld.k_norm;

    if (norm_w != nullptr) {
        float sq = 0.0f;
        for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
            float val = vec[d];
            sq += val * val;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0xffffffffU, sq, off);
        }
        float inv = rsqrtf(__shfl_sync(0xffffffffU, sq, 0) / (float)HEAD_DIM + RMS_EPS);
        for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
            vec[d] = vec[d] * inv * norm_w_f32(norm_w[d]);
        }
    }
    for (unsigned int d = lane; d < ROTARY_HALF; d += 32) {
        float c = cos_row[d];
        float s = sin_row[d];
        float v0 = vec[d];
        float v1 = vec[d + ROTARY_HALF];
        vec[d] = v0 * c - v1 * s;
        vec[d + ROTARY_HALF] = v1 * c + v0 * s;
    }
    if (!is_q) {
        half* k_dst = ld.k_cache + (size_t)pos * kv_dim + h_idx * HEAD_DIM;
        half* v_dst = ld.v_cache + (size_t)pos * kv_dim + h_idx * HEAD_DIM;
        const float* v_src = v_buf + (size_t)t * kv_dim + h_idx * HEAD_DIM;
        for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
            k_dst[d] = __float2half(vec[d]);
            v_dst[d] = __float2half(v_src[d]);
        }
    }
}

// FlashAttention-style tiled Causal GQA attention for batched prefill (16x KV reuse!).
// Each block handles 1 KV head and up to 16 (tok_i, gqa_head) queries (2 per warp across 8 warps),
// loading tiles of 32 KV positions into shared memory once for all 16 queries.
// Grid: (NUM_KV_HEADS, ceil((T * GQA_RATIO) / 16), 1), Block: (256, 1, 1)
__global__ void prefill_gqa_causal_attn_batch(
    DenseLayerDesc ld,
    const float* __restrict__ q_buf,
    float* __restrict__ attn_out,
    unsigned int num_tokens,
    unsigned int start_pos
) {
    extern __shared__ half kv_smem[];
    half* sK = kv_smem;
    half* sV = kv_smem + 32 * HEAD_DIM;

    const unsigned int kvh = blockIdx.x;
    const unsigned int q_tile_base = blockIdx.y * 16;
    const unsigned int total_q = num_tokens * GQA_RATIO;
    if (kvh >= NUM_KV_HEADS || q_tile_base >= total_q) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31;
    const unsigned int warp_in_blk = tid >> 5;
    const unsigned int q_dim = NUM_Q_HEADS * HEAD_DIM;
    const unsigned int kv_dim = NUM_KV_HEADS * HEAD_DIM;
    const float attn_scale = rsqrtf((float)HEAD_DIM);
    const unsigned int elems_per_lane = HEAD_DIM / 32;
    const unsigned int lane_base = lane * elems_per_lane;

    // Each warp owns 2 query vectors (q0, q1) sharing the same KV head
    const unsigned int q0_idx = q_tile_base + warp_in_blk * 2 + 0;
    const unsigned int q1_idx = q_tile_base + warp_in_blk * 2 + 1;
    const bool q0_valid = q0_idx < total_q;
    const bool q1_valid = q1_idx < total_q;

    const unsigned int tok0 = q0_valid ? (q0_idx / GQA_RATIO) : 0;
    const unsigned int qh0  = q0_valid ? (kvh * GQA_RATIO + (q0_idx % GQA_RATIO)) : 0;
    const unsigned int tok1 = q1_valid ? (q1_idx / GQA_RATIO) : 0;
    const unsigned int qh1  = q1_valid ? (kvh * GQA_RATIO + (q1_idx % GQA_RATIO)) : 0;
    const unsigned int pos0 = start_pos + tok0;
    const unsigned int pos1 = start_pos + tok1;

    float q_reg0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q_reg1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q0_valid) {
        const float* qp = q_buf + (size_t)tok0 * q_dim + qh0 * HEAD_DIM + lane_base;
        #pragma unroll
        for (unsigned int di = 0; di < elems_per_lane; ++di) q_reg0[di] = qp[di] * attn_scale;
    }
    if (q1_valid) {
        const float* qp = q_buf + (size_t)tok1 * q_dim + qh1 * HEAD_DIM + lane_base;
        #pragma unroll
        for (unsigned int di = 0; di < elems_per_lane; ++di) q_reg1[di] = qp[di] * attn_scale;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m1 = -1e30f, l1 = 0.0f;
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    unsigned int max_q_idx = q_tile_base + 15;
    if (max_q_idx >= total_q) max_q_idx = total_q - 1;
    unsigned int max_seq_in_blk = start_pos + (max_q_idx / GQA_RATIO) + 1;

    const unsigned int u2_per_head = HEAD_DIM >> 2;
    uint2* sK_u2 = reinterpret_cast<uint2*>(sK);
    uint2* sV_u2 = reinterpret_cast<uint2*>(sV);

    for (unsigned int kv_base = 0; kv_base < max_seq_in_blk; kv_base += 32) {
        unsigned int tile_len = max_seq_in_blk - kv_base;
        if (tile_len > 32) tile_len = 32;

        // Cooperative load of 32 K and V vectors into shared memory
        unsigned int total_u2 = tile_len * u2_per_head;
        for (unsigned int idx = tid; idx < total_u2; idx += blockDim.x) {
            unsigned int ki = idx / u2_per_head;
            unsigned int di = idx % u2_per_head;
            size_t off = (size_t)(kv_base + ki) * kv_dim + kvh * HEAD_DIM + di * 4;
            sK_u2[idx] = __ldg(reinterpret_cast<const uint2*>(ld.k_cache + off));
            sV_u2[idx] = __ldg(reinterpret_cast<const uint2*>(ld.v_cache + off));
        }
        __syncthreads();

        for (unsigned int ki = 0; ki < tile_len; ++ki) {
            unsigned int kv_pos = kv_base + ki;
            bool do0 = q0_valid && (kv_pos <= pos0);
            bool do1 = q1_valid && (kv_pos <= pos1);
            if (!do0 && !do1) continue;

            float k_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (elems_per_lane == 4) {
                uint2 kv = sK_u2[ki * u2_per_head + lane];
                float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
                float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
                k_val[0] = k0.x; k_val[1] = k0.y; k_val[2] = k1.x; k_val[3] = k1.y;
                uint2 vv = sV_u2[ki * u2_per_head + lane];
                float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
                float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
                v_val[0] = v0.x; v_val[1] = v0.y; v_val[2] = v1.x; v_val[3] = v1.y;
            } else {
                const half* kp = sK + ki * HEAD_DIM + lane_base;
                const half* vp = sV + ki * HEAD_DIM + lane_base;
                #pragma unroll
                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                    k_val[di] = __half2float(kp[di]);
                    v_val[di] = __half2float(vp[di]);
                }
            }

            if (do0) {
                float sc0 = 0.0f;
                #pragma unroll
                for (unsigned int di = 0; di < elems_per_lane; ++di) sc0 = fmaf(q_reg0[di], k_val[di], sc0);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sc0 += __shfl_down_sync(0xffffffffU, sc0, off);
                sc0 = apply_attn_softcap_f32(__shfl_sync(0xffffffffU, sc0, 0));
                float m_new = fmaxf(m0, sc0);
                float alpha = expf(m0 - m_new);
                float p = expf(sc0 - m_new);
                l0 = l0 * alpha + p;
                #pragma unroll
                for (unsigned int di = 0; di < elems_per_lane; ++di) o0[di] = fmaf(p, v_val[di], o0[di] * alpha);
                m0 = m_new;
            }
            if (do1) {
                float sc1 = 0.0f;
                #pragma unroll
                for (unsigned int di = 0; di < elems_per_lane; ++di) sc1 = fmaf(q_reg1[di], k_val[di], sc1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sc1 += __shfl_down_sync(0xffffffffU, sc1, off);
                sc1 = apply_attn_softcap_f32(__shfl_sync(0xffffffffU, sc1, 0));
                float m_new = fmaxf(m1, sc1);
                float alpha = expf(m1 - m_new);
                float p = expf(sc1 - m_new);
                l1 = l1 * alpha + p;
                #pragma unroll
                for (unsigned int di = 0; di < elems_per_lane; ++di) o1[di] = fmaf(p, v_val[di], o1[di] * alpha);
                m1 = m_new;
            }
        }
        __syncthreads();
    }

    if (q0_valid) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float* dst = attn_out + (size_t)tok0 * q_dim + qh0 * HEAD_DIM + lane_base;
        #pragma unroll
        for (unsigned int di = 0; di < elems_per_lane; ++di) dst[di] = o0[di] * inv0;
    }
    if (q1_valid) {
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* dst = attn_out + (size_t)tok1 * q_dim + qh1 * HEAD_DIM + lane_base;
        #pragma unroll
        for (unsigned int di = 0; di < elems_per_lane; ++di) dst[di] = o1[di] * inv1;
    }
}

__global__ void prefill_swiglu_batch(
    float* __restrict__ gate,
    const float* __restrict__ up,
    unsigned int total_elems
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) {
        gate[i] = silu_f32(gate[i]) * up[i];
    }
}

// Compute final norm + LM head logits + argmax from a single hidden vector x_in[H]
__global__ void dense_lm_head_cooperative(
    DenseModelDesc model,
    DenseScratch sc,
    const float* __restrict__ x_in
) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float smem[];
    float* red = smem;
    float* svec = smem + 32;

    unsigned int bid = blockIdx.x;
    unsigned int num_blocks = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp_in_blk = tid >> 5;
    unsigned int warps_per_blk = blockDim.x >> 5;
    unsigned int global_warp = bid * warps_per_blk + warp_in_blk;
    unsigned int total_warps = num_blocks * warps_per_blk;

    if (bid == 0) {
        block_rmsnorm_to_buf(x_in, model.final_norm, sc.x_norm, HIDDEN_SIZE, RMS_EPS, red);
    }
    grid.sync();

    if (model.lm_head_f16 != nullptr) {
        for (unsigned int i = tid; i < HIDDEN_SIZE; i += blockDim.x) svec[i] = sc.x_norm[i];
    } else {
        pack_f32_to_smem_padded(sc.x_norm, svec, HIDDEN_SIZE);
    }
    __syncthreads();

    float blk_max = -1e30f;
    unsigned int blk_idx = 0;
    for (unsigned int r = global_warp; r < VOCAB_SIZE; r += total_warps) {
        float v = (model.lm_head_f16 != nullptr)
            ? f16_row_dot_smem(model.lm_head_f16, svec, r, HIDDEN_SIZE, lane)
            : q4_row_dot_smem_fp32(model.lm_head_q4.w_u4, model.lm_head_q4.sb, svec, r, HIDDEN_SIZE, lane);
        if (lane == 0) {
            v = apply_final_softcap_f32(v);
            sc.logits[r] = v;
            if (v > blk_max) { blk_max = v; blk_idx = r; }
        }
    }
    float* b_vals = red;
    unsigned int* b_idxs = reinterpret_cast<unsigned int*>(svec);
    if (lane == 0) { b_vals[warp_in_blk] = blk_max; b_idxs[warp_in_blk] = blk_idx; }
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

// ============================================================================
// Packed Tree-Masked Scoring Kernels (Subset LM Head + Prefix-Shared Tree Attn)
// ============================================================================
__global__ void prefill_qk_norm_rope_kv_tree(
    DenseLayerDesc ld,
    DenseModelDesc model,
    float* __restrict__ q_buf,
    float* __restrict__ k_buf,
    const float* __restrict__ v_buf,
    unsigned int num_tokens,
    const unsigned int* __restrict__ tree_rope_pos,
    const unsigned int* __restrict__ tree_kv_pos
) {
    unsigned int t = blockIdx.y;
    unsigned int h = blockIdx.x;
    unsigned int lane = threadIdx.x;
    if (t >= num_tokens || h >= NUM_Q_HEADS + NUM_KV_HEADS) return;

    unsigned int pos_rope = tree_rope_pos[t];
    unsigned int pos_kv   = tree_kv_pos[t];
    unsigned int q_dim = NUM_Q_HEADS * HEAD_DIM;
    unsigned int kv_dim = NUM_KV_HEADS * HEAD_DIM;
    const float* cos_row = model.rope_cos + (size_t)pos_rope * ROTARY_HALF;
    const float* sin_row = model.rope_sin + (size_t)pos_rope * ROTARY_HALF;

    bool is_q = (h < NUM_Q_HEADS);
    unsigned int h_idx = is_q ? h : (h - NUM_Q_HEADS);
    float* vec = is_q ? (q_buf + (size_t)t * q_dim + h_idx * HEAD_DIM)
                      : (k_buf + (size_t)t * kv_dim + h_idx * HEAD_DIM);
    const float* norm_w = is_q ? ld.q_norm : ld.k_norm;

    if (norm_w != nullptr) {
        float sq = 0.0f;
        for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
            float val = vec[d];
            sq += val * val;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0xffffffffU, sq, off);
        }
        float inv = rsqrtf(__shfl_sync(0xffffffffU, sq, 0) / (float)HEAD_DIM + RMS_EPS);
        for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
            vec[d] = vec[d] * inv * norm_w_f32(norm_w[d]);
        }
    }
    for (unsigned int d = lane; d < ROTARY_HALF; d += 32) {
        float c = cos_row[d];
        float s = sin_row[d];
        float v0 = vec[d];
        float v1 = vec[d + ROTARY_HALF];
        vec[d] = v0 * c - v1 * s;
        vec[d + ROTARY_HALF] = v1 * c + v0 * s;
    }
    if (!is_q) {
        half* k_dst = ld.k_cache + (size_t)pos_kv * kv_dim + h_idx * HEAD_DIM;
        half* v_dst = ld.v_cache + (size_t)pos_kv * kv_dim + h_idx * HEAD_DIM;
        const float* v_src = v_buf + (size_t)t * kv_dim + h_idx * HEAD_DIM;
        for (unsigned int d = lane; d < HEAD_DIM; d += 32) {
            k_dst[d] = __float2half(vec[d]);
            v_dst[d] = __float2half(v_src[d]);
        }
    }
}

__global__ void prefill_gqa_causal_attn_tree(
    DenseLayerDesc ld,
    const float* __restrict__ q_buf,
    float* __restrict__ attn_out,
    unsigned int num_tokens,
    unsigned int prefix_len,
    const unsigned int* __restrict__ tree_kv_pos,
    const unsigned int* __restrict__ tree_branch_start
) {
    extern __shared__ half kv_smem[];
    half* sK = kv_smem;
    half* sV = kv_smem + 32 * HEAD_DIM;

    const unsigned int kvh = blockIdx.x;
    const unsigned int q_tile_base = blockIdx.y * 16;
    const unsigned int total_q = num_tokens * GQA_RATIO;
    if (kvh >= NUM_KV_HEADS || q_tile_base >= total_q) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31;
    const unsigned int warp_in_blk = tid >> 5;
    const unsigned int q_dim = NUM_Q_HEADS * HEAD_DIM;
    const unsigned int kv_dim = NUM_KV_HEADS * HEAD_DIM;
    const float attn_scale = rsqrtf((float)HEAD_DIM);
    const unsigned int elems_per_lane = HEAD_DIM / 32;
    const unsigned int lane_base = lane * elems_per_lane;

    const unsigned int q0_idx = q_tile_base + warp_in_blk * 2 + 0;
    const unsigned int q1_idx = q_tile_base + warp_in_blk * 2 + 1;
    const bool q0_valid = q0_idx < total_q;
    const bool q1_valid = q1_idx < total_q;

    const unsigned int tok0 = q0_valid ? (q0_idx / GQA_RATIO) : 0;
    const unsigned int qh0  = q0_valid ? (kvh * GQA_RATIO + (q0_idx % GQA_RATIO)) : 0;
    const unsigned int tok1 = q1_valid ? (q1_idx / GQA_RATIO) : 0;
    const unsigned int qh1  = q1_valid ? (kvh * GQA_RATIO + (q1_idx % GQA_RATIO)) : 0;

    const unsigned int bstart0 = q0_valid ? tree_branch_start[tok0] : 0;
    const unsigned int kvpos0  = q0_valid ? tree_kv_pos[tok0] : 0;
    const unsigned int bstart1 = q1_valid ? tree_branch_start[tok1] : 0;
    const unsigned int kvpos1  = q1_valid ? tree_kv_pos[tok1] : 0;

    float q_reg0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q_reg1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q0_valid) {
        const float* qp = q_buf + (size_t)tok0 * q_dim + qh0 * HEAD_DIM + lane_base;
        #pragma unroll
        for (unsigned int di = 0; di < elems_per_lane; ++di) q_reg0[di] = qp[di] * attn_scale;
    }
    if (q1_valid) {
        const float* qp = q_buf + (size_t)tok1 * q_dim + qh1 * HEAD_DIM + lane_base;
        #pragma unroll
        for (unsigned int di = 0; di < elems_per_lane; ++di) q_reg1[di] = qp[di] * attn_scale;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m1 = -1e30f, l1 = 0.0f;
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    unsigned int max_q_idx = q_tile_base + 15;
    if (max_q_idx >= total_q) max_q_idx = total_q - 1;
    unsigned int tok_first = q_tile_base / GQA_RATIO;
    unsigned int tok_last  = max_q_idx / GQA_RATIO;
    unsigned int min_branch = tree_branch_start[tok_first];
    unsigned int max_kv_end = tree_kv_pos[tok_first] + 1;
    for (unsigned int t = tok_first + 1; t <= tok_last; ++t) {
        unsigned int bs = tree_branch_start[t];
        unsigned int ke = tree_kv_pos[t] + 1;
        if (bs < min_branch) min_branch = bs;
        if (ke > max_kv_end) max_kv_end = ke;
    }

    const unsigned int u2_per_head = HEAD_DIM >> 2;
    uint2* sK_u2 = reinterpret_cast<uint2*>(sK);
    uint2* sV_u2 = reinterpret_cast<uint2*>(sV);

    for (int pass = 0; pass < 2; ++pass) {
        unsigned int range_lo = (pass == 0) ? 0U : min_branch;
        unsigned int range_hi = (pass == 0) ? prefix_len : max_kv_end;
        for (unsigned int kv_base = range_lo; kv_base < range_hi; kv_base += 32) {
            unsigned int tile_len = range_hi - kv_base;
            if (tile_len > 32) tile_len = 32;

            unsigned int total_u2 = tile_len * u2_per_head;
            for (unsigned int idx = tid; idx < total_u2; idx += blockDim.x) {
                unsigned int ki = idx / u2_per_head;
                unsigned int di = idx % u2_per_head;
                size_t off = (size_t)(kv_base + ki) * kv_dim + kvh * HEAD_DIM + di * 4;
                sK_u2[idx] = __ldg(reinterpret_cast<const uint2*>(ld.k_cache + off));
                sV_u2[idx] = __ldg(reinterpret_cast<const uint2*>(ld.v_cache + off));
            }
            __syncthreads();

            for (unsigned int ki = 0; ki < tile_len; ++ki) {
                unsigned int kv_pos = kv_base + ki;
                bool do0 = q0_valid && ((pass == 0) || (kv_pos >= bstart0 && kv_pos <= kvpos0));
                bool do1 = q1_valid && ((pass == 0) || (kv_pos >= bstart1 && kv_pos <= kvpos1));
                if (!do0 && !do1) continue;

                float k_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float v_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (elems_per_lane == 4) {
                    uint2 kv = sK_u2[ki * u2_per_head + lane];
                    float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
                    float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
                    k_val[0] = k0.x; k_val[1] = k0.y; k_val[2] = k1.x; k_val[3] = k1.y;
                    uint2 vv = sV_u2[ki * u2_per_head + lane];
                    float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
                    float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
                    v_val[0] = v0.x; v_val[1] = v0.y; v_val[2] = v1.x; v_val[3] = v1.y;
                } else {
                    const half* kp = sK + ki * HEAD_DIM + lane_base;
                    const half* vp = sV + ki * HEAD_DIM + lane_base;
                    #pragma unroll
                    for (unsigned int di = 0; di < elems_per_lane; ++di) {
                        k_val[di] = __half2float(kp[di]);
                        v_val[di] = __half2float(vp[di]);
                    }
                }

                if (do0) {
                    float sc0 = 0.0f;
                    #pragma unroll
                    for (unsigned int di = 0; di < elems_per_lane; ++di) sc0 = fmaf(q_reg0[di], k_val[di], sc0);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sc0 += __shfl_down_sync(0xffffffffU, sc0, off);
                    sc0 = apply_attn_softcap_f32(__shfl_sync(0xffffffffU, sc0, 0));
                    float m_new = fmaxf(m0, sc0);
                    float alpha = expf(m0 - m_new);
                    float p = expf(sc0 - m_new);
                    l0 = l0 * alpha + p;
                    #pragma unroll
                    for (unsigned int di = 0; di < elems_per_lane; ++di) o0[di] = fmaf(p, v_val[di], o0[di] * alpha);
                    m0 = m_new;
                }
                if (do1) {
                    float sc1 = 0.0f;
                    #pragma unroll
                    for (unsigned int di = 0; di < elems_per_lane; ++di) sc1 = fmaf(q_reg1[di], k_val[di], sc1);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sc1 += __shfl_down_sync(0xffffffffU, sc1, off);
                    sc1 = apply_attn_softcap_f32(__shfl_sync(0xffffffffU, sc1, 0));
                    float m_new = fmaxf(m1, sc1);
                    float alpha = expf(m1 - m_new);
                    float p = expf(sc1 - m_new);
                    l1 = l1 * alpha + p;
                    #pragma unroll
                    for (unsigned int di = 0; di < elems_per_lane; ++di) o1[di] = fmaf(p, v_val[di], o1[di] * alpha);
                    m1 = m_new;
                }
            }
            __syncthreads();
        }
    }

    if (q0_valid) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float* dst = attn_out + (size_t)tok0 * q_dim + qh0 * HEAD_DIM + lane_base;
        #pragma unroll
        for (unsigned int di = 0; di < elems_per_lane; ++di) dst[di] = o0[di] * inv0;
    }
    if (q1_valid) {
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* dst = attn_out + (size_t)tok1 * q_dim + qh1 * HEAD_DIM + lane_base;
        #pragma unroll
        for (unsigned int di = 0; di < elems_per_lane; ++di) dst[di] = o1[di] * inv1;
    }
}

// Compute final norm on candidate endpoint tokens and dot ONLY `K_vocab` requested rows (yes/no).
// Grid: (M_cands, 1, 1), Block: (256, 1, 1)
__global__ void dense_lm_subset_batch(
    DenseModelDesc model,
    const float* __restrict__ x_in_all,
    const unsigned int* __restrict__ tok_indices,
    const unsigned int* __restrict__ vocab_ids,
    float* __restrict__ out_logits,
    unsigned int m_cands,
    unsigned int k_vocab
) {
    extern __shared__ float smem[];
    float* red = smem;
    float* x_norm_smem = smem + 32;
    // Reuse padded vector buffer cleanly; H_pad slots in x_norm_smem.
    unsigned int c = blockIdx.x;
    if (c >= m_cands) return;
    unsigned int b = tok_indices[c];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp_in_blk = tid >> 5;
    unsigned int warps_per_blk = blockDim.x >> 5;
    const float* x_row = x_in_all + (size_t)b * HIDDEN_SIZE;

    // Step 1: RMSNorm x_row directly into shared memory (`out_norm_tmp` isn't needed if model is f16,
    // or compute into `red[0..]`? Wait: `pack_f32_to_smem_padded` reads from global/smem.
    // Even simpler: compute RMSNorm inv factor into red[0], write normalized values into `svec`,
    // then in-place pack if Q4? No, `out_logits` caller can pre-run `prefill_rmsnorm_batch` into
    // `pf_x_norm` so `x_in_all` IS already final-normed `pf_x_norm`!)
    if (model.lm_head_f16 != nullptr) {
        for (unsigned int i = tid; i < HIDDEN_SIZE; i += blockDim.x) x_norm_smem[i] = x_row[i];
    } else {
        pack_f32_to_smem_padded(x_row, x_norm_smem, HIDDEN_SIZE);
    }
    __syncthreads();

    for (unsigned int k = warp_in_blk; k < k_vocab; k += warps_per_blk) {
        unsigned int r = vocab_ids[k];
        float v = (model.lm_head_f16 != nullptr)
            ? f16_row_dot_smem(model.lm_head_f16, x_norm_smem, r, HIDDEN_SIZE, lane)
            : q4_row_dot_smem_fp32(model.lm_head_q4.w_u4, model.lm_head_q4.sb, x_norm_smem, r, HIDDEN_SIZE, lane);
        if (lane == 0) {
            out_logits[(size_t)c * k_vocab + k] = apply_final_softcap_f32(v);
        }
    }
    (void)red;
}

} // extern "C"
