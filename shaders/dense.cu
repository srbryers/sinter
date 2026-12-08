// Sinter CUDA Dense Persistent Megakernel (NVRTC runtime-compiled with model-specific #defines).
// Supports Qwen3, Qwen2, Llama 3, and Mistral dense models (4-bit MLX & GGUF repacked to 4-bit G=64).
//
// Weight layout for every [M, K] Q4 matrix (group_size = 64):
//   - w_u4: [M * (K / 32)] uint4   (2 uint4 = 8 u32 = 64 nibbles per group; 100% 128-bit coalesced)
//   - sb:   [M * (K / 64)] half2   (scale = .x, bias = .y per 64-element group)

#include <cuda_fp16.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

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
        dst[i] = x[i] * inv * w[i];
    }
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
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
                        vec[d] = vec[d] * inv * norm_w[d];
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

            // 4. Parallel GQA Attention (one block per Q head for fast KV scan + online softmax)
            for (unsigned int qh = bid; qh < NUM_Q_HEADS; qh += num_blocks) {
                unsigned int kvh = qh / GQA_RATIO;
                const float* q_ptr = sc.q_buf + qh * HEAD_DIM;
                // Cache Q head into svec[0..HEAD_DIM)
                for (unsigned int d = tid; d < HEAD_DIM; d += blockDim.x) {
                    svec[d] = q_ptr[d] * attn_scale;
                }
                __syncthreads();

                // Each warp handles a strided subset of KV positions [0..=pos], maintaining online softmax!
                // Vectorized contiguous loads: each lane owns HEAD_DIM/32 contiguous elements (4 halves = uint2 for D=128)
                // so 32 lanes read 128 contiguous halves (256 bytes) in ONE 100%-coalesced transaction!
                const unsigned int elems_per_lane = HEAD_DIM / 32;
                const unsigned int lane_base = lane * elems_per_lane;
                float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                    q_reg[di] = svec[lane_base + di];
                }

                float m_local = -1e30f;
                float l_local = 0.0f;
                float o_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                unsigned int seq_len = pos + 1;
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
                    score = __shfl_sync(0xffffffffU, score, 0);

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

                // Merge across warps_per_blk in shared memory
                float* wm = svec + HEAD_DIM;
                float* wl = wm + warps_per_blk;
                float* wo = wl + warps_per_blk;
                if (lane == 0) {
                    wm[warp_in_blk] = m_local;
                    wl[warp_in_blk] = l_local;
                }
                #pragma unroll
                for (unsigned int di = 0; di < elems_per_lane; ++di) {
                    wo[warp_in_blk * HEAD_DIM + lane_base + di] = o_local[di];
                }
                __syncthreads();

                // Warp 0 reduces all warps_per_blk into sc.attn_out[qh * HEAD_DIM ..]
                if (warp_in_blk == 0) {
                    float m_all = -1e30f;
                    for (unsigned int w = 0; w < warps_per_blk; ++w) {
                        m_all = fmaxf(m_all, wm[w]);
                    }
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

} // extern "C"
