#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Sinter Native Metal 4 Engine for NVIDIA Nemotron-H / Cascade 3
// Hybrid Mamba-2 SSM ('M') + ReLU2 Sparse/Shared MoE ('E') + NoPE GQA ('*')
// Supports 4-bit MLX affine quantization (group_size=64, BF16 or F16 scales/biases)
// ============================================================================

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    // Numerically stable softplus matching torch.nn.functional.softplus (beta=1, threshold=20)
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float load_bf16_or_f16(device const ushort* ptr, uint idx, uint is_bf16) {
    ushort raw = ptr[idx];
    if (is_bf16 != 0u) {
        uint bits = uint(raw) << 16u;
        return as_type<float>(bits);
    } else {
        return float(as_type<half>(raw));
    }
}

struct EmbedQ4Args {
    uint token_id;
    uint hidden_size;
    uint group_size;
    uint is_bf16;
};

kernel void nh_embed_q4(
    device const uint* w [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant EmbedQ4Args& args [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= args.hidden_size) return;
    uint words_per_row = args.hidden_size >> 3u;
    uint groups_per_row = args.hidden_size / args.group_size;
    uint word = w[args.token_id * words_per_row + (tid >> 3u)];
    uint nib = (word >> ((tid & 7u) * 4u)) & 0xFu;
    uint g_idx = args.token_id * groups_per_row + (tid / args.group_size);
    float s = load_bf16_or_f16(scales, g_idx, args.is_bf16);
    float b = load_bf16_or_f16(biases, g_idx, args.is_bf16);
    out[tid] = fma(float(nib), s, b);
}

struct EmbedDenseArgs {
    uint token_id;
    uint hidden_size;
    uint is_bf16;
    uint _pad;
};

kernel void nh_embed_dense(
    device const ushort* w [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant EmbedDenseArgs& args [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= args.hidden_size) return;
    out[tid] = load_bf16_or_f16(w, args.token_id * args.hidden_size + tid, args.is_bf16);
}

struct RmsNormArgs {
    uint dim;
    float eps;
    uint _pad0;
    uint _pad1;
};

kernel void nh_rms_norm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormArgs& args [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[8];
    float sum_sq = 0.0f;
    for (uint i = tid; i < args.dim; i += tg_size) {
        float v = x[i];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0u) partial[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_simds = (tg_size + 31u) >> 5u;
    float total = 0.0f;
    if (simd_id == 0u) {
        float v = (simd_lane < num_simds) ? partial[simd_lane] : 0.0f;
        total = simd_sum(v);
        if (simd_lane == 0u) partial[0] = rsqrt(total / float(args.dim) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[0];
    for (uint i = tid; i < args.dim; i += tg_size) {
        out[i] = x[i] * inv * w[i];
    }
}

// Fast 4-bit affine GEMV (group_size = 64):
// 1 SIMD group (32 threads) per output row, 4 SIMD groups (128 threads) per threadgroup.
// Within each 32-lane SIMD group: 4 lanes collaborate per 64-element group (2 uint32 words = 16 elements/lane),
// so 8 groups (512 elements) are processed in lockstep per loop iteration!
inline float q4_g64_row_dot(
    device const uint* w_row,
    device const ushort* s_row,
    device const ushort* b_row,
    device const float* x,
    uint k,
    uint is_bf16,
    uint simd_lane
) {
    uint num_groups = k >> 6u; // k / 64
    uint sub = simd_lane & 3u; // 0..3 -> 2 uint32 words (16 elements) within the 64-elem group
    uint g_start = simd_lane >> 2u; // 0..7
    float acc = 0.0f;
    for (uint g = g_start; g < num_groups; g += 8u) {
        float sc = load_bf16_or_f16(s_row, g, is_bf16);
        float bi = load_bf16_or_f16(b_row, g, is_bf16);
        uint base_word = (g << 3u) + (sub << 1u);
        uint base_x = (g << 6u) + (sub << 4u);
        uint w0 = w_row[base_word];
        uint w1 = w_row[base_word + 1u];

        float4 x0 = *(device const float4*)(x + base_x);
        float4 x1 = *(device const float4*)(x + base_x + 4u);
        float4 x2 = *(device const float4*)(x + base_x + 8u);
        float4 x3 = *(device const float4*)(x + base_x + 12u);

        float dot_q = 0.0f;
        dot_q = fma(float((w0 >>  0u) & 0xFu), x0.x, dot_q);
        dot_q = fma(float((w0 >>  4u) & 0xFu), x0.y, dot_q);
        dot_q = fma(float((w0 >>  8u) & 0xFu), x0.z, dot_q);
        dot_q = fma(float((w0 >> 12u) & 0xFu), x0.w, dot_q);
        dot_q = fma(float((w0 >> 16u) & 0xFu), x1.x, dot_q);
        dot_q = fma(float((w0 >> 20u) & 0xFu), x1.y, dot_q);
        dot_q = fma(float((w0 >> 24u) & 0xFu), x1.z, dot_q);
        dot_q = fma(float((w0 >> 28u) & 0xFu), x1.w, dot_q);

        dot_q = fma(float((w1 >>  0u) & 0xFu), x2.x, dot_q);
        dot_q = fma(float((w1 >>  4u) & 0xFu), x2.y, dot_q);
        dot_q = fma(float((w1 >>  8u) & 0xFu), x2.z, dot_q);
        dot_q = fma(float((w1 >> 12u) & 0xFu), x2.w, dot_q);
        dot_q = fma(float((w1 >> 16u) & 0xFu), x3.x, dot_q);
        dot_q = fma(float((w1 >> 20u) & 0xFu), x3.y, dot_q);
        dot_q = fma(float((w1 >> 24u) & 0xFu), x3.z, dot_q);
        dot_q = fma(float((w1 >> 28u) & 0xFu), x3.w, dot_q);

        float sum_x = (x0.x + x0.y + x0.z + x0.w)
                    + (x1.x + x1.y + x1.z + x1.w)
                    + (x2.x + x2.y + x2.z + x2.w)
                    + (x3.x + x3.y + x3.z + x3.w);
        acc = fma(dot_q, sc, fma(sum_x, bi, acc));
    }
    return simd_sum(acc);
}

struct Q4GemvArgs {
    uint m;
    uint k;
    uint act_mode; // 0 = write, 1 = relu2 write, 2 = add residual
    uint is_bf16;
};

kernel void nh_q4_gemv(
    device const uint* w [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant Q4GemvArgs& args [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= args.m) return;
    uint words_per_row = args.k >> 3u;
    uint groups_per_row = args.k >> 6u;
    float val = q4_g64_row_dot(
        w + ulong(row) * ulong(words_per_row),
        scales + ulong(row) * ulong(groups_per_row),
        biases + ulong(row) * ulong(groups_per_row),
        x,
        args.k,
        args.is_bf16,
        simd_lane
    );
    if (simd_lane == 0u) {
        if (args.act_mode == 1u) {
            float r = max(val, 0.0f);
            y[row] = r * r;
        } else if (args.act_mode == 2u) {
            y[row] += val;
        } else {
            y[row] = val;
        }
    }
}

// ============================================================================
// Mamba-2 SSM Kernels: Conv1D + Selective Scan + Gated Group RMSNorm
// ============================================================================

struct MambaConvArgs {
    uint d_inner;
    uint conv_dim;
    uint conv_kernel;
    uint use_bias;
};

kernel void nh_mamba2_conv1d_silu(
    device const float* in_proj_out [[buffer(0)]],
    device float* conv_state [[buffer(1)]],
    device const float* conv_w [[buffer(2)]],
    device const float* conv_b [[buffer(3)]],
    device float* conv_out [[buffer(4)]],
    constant MambaConvArgs& args [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= args.conv_dim) return;
    uint k = args.conv_kernel;
    uint base = c * k;
    float newest = in_proj_out[args.d_inner + c];
    for (uint i = 0u; i + 1u < k; ++i) {
        conv_state[base + i] = conv_state[base + i + 1u];
    }
    conv_state[base + k - 1u] = newest;
    float acc = (args.use_bias != 0u) ? conv_b[c] : 0.0f;
    for (uint i = 0u; i < k; ++i) {
        acc = fma(conv_state[base + i], conv_w[base + i], acc);
    }
    conv_out[c] = silu_f(acc);
}

struct MambaSsmArgs {
    uint num_heads;
    uint head_dim;
    uint ssm_state_size;
    uint n_groups;
    uint d_inner;
    uint conv_dim;
    float dt_min;
    float dt_max;
};

// One threadgroup per (head h, head_dim p) pair -> grid = num_heads * head_dim.
// Threads cooperate over n in 0..ssm_state_size (128).
kernel void nh_mamba2_ssm_step(
    device const float* in_proj_out [[buffer(0)]],
    device const float* conv_out [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* d_skip [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* ssm_y [[buffer(6)]],
    constant MambaSsmArgs& args [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint total_hp = args.num_heads * args.head_dim;
    if (tg_id >= total_hp) return;
    uint h = tg_id / args.head_dim;
    uint p = tg_id % args.head_dim;
    uint heads_per_group = args.num_heads / args.n_groups;
    uint g = h / heads_per_group;

    float dt_raw = in_proj_out[args.d_inner + args.conv_dim + h];
    float dt = softplus_f(dt_raw + dt_bias[h]);
    dt = clamp(dt, args.dt_min, args.dt_max);
    float a_neg = -exp(a_log[h]);
    float dA = exp(dt * a_neg);
    float x_val = conv_out[tg_id];

    uint b_base = args.d_inner + g * args.ssm_state_size;
    uint c_base = args.d_inner + args.n_groups * args.ssm_state_size + g * args.ssm_state_size;
    ulong state_base = ulong(tg_id) * ulong(args.ssm_state_size);

    float acc = 0.0f;
    for (uint n = tid; n < args.ssm_state_size; n += tg_size) {
        float b_n = conv_out[b_base + n];
        float c_n = conv_out[c_base + n];
        float s_prev = ssm_state[state_base + n];
        float s_next = fma(dA, s_prev, dt * x_val * b_n);
        ssm_state[state_base + n] = s_next;
        acc = fma(s_next, c_n, acc);
    }

    threadgroup float partial[8];
    acc = simd_sum(acc);
    if (simd_lane == 0u) partial[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_simds = (tg_size + 31u) >> 5u;
    if (simd_id == 0u) {
        float v = (simd_lane < num_simds) ? partial[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0u) {
            ssm_y[tg_id] = fma(d_skip[h], x_val, total);
        }
    }
}

struct MambaGatedNormArgs {
    uint num_groups;
    uint group_size;
    float eps;
    uint _pad;
};

// Exact MambaRMSNormGated with norm_before_gate = False:
// 1. Multiply y_gated = y * silu(z), where z = in_proj_out[0..d_inner].
// 2. Apply per-group RMSNorm across group_size = d_inner / n_groups and multiply by norm_w.
kernel void nh_mamba2_gated_rms_norm(
    device const float* ssm_y [[buffer(0)]],
    device const float* in_proj_out [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MambaGatedNormArgs& args [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (g >= args.num_groups) return;
    uint base = g * args.group_size;
    threadgroup float partial[8];
    float sum_sq = 0.0f;
    for (uint i = tid; i < args.group_size; i += tg_size) {
        uint idx = base + i;
        float v = ssm_y[idx] * silu_f(in_proj_out[idx]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0u) partial[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_simds = (tg_size + 31u) >> 5u;
    if (simd_id == 0u) {
        float v = (simd_lane < num_simds) ? partial[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0u) partial[0] = rsqrt(total / float(args.group_size) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[0];
    for (uint i = tid; i < args.group_size; i += tg_size) {
        uint idx = base + i;
        float v = ssm_y[idx] * silu_f(in_proj_out[idx]);
        out[idx] = v * inv * norm_w[idx];
    }
}

// ============================================================================
// MoE Router (Sigmoid + e_score_correction_bias + group top-2 + top-K) & ReLU2 Experts
// ============================================================================

struct MoeRouterArgs {
    uint hidden_size;
    uint n_experts;
    uint top_k;
    uint n_group;
    uint topk_group;
    uint norm_topk_prob;
    float routed_scaling_factor;
    uint _pad;
};

kernel void nh_moe_router(
    device const float* x_norm [[buffer(0)]],
    device const float* gate_w [[buffer(1)]],
    device const float* e_score_bias [[buffer(2)]],
    device uint* topk_ids [[buffer(3)]],
    device float* topk_weights [[buffer(4)]],
    constant MoeRouterArgs& args [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    // Supports up to 256 routed experts cleanly in threadgroup memory
    threadgroup float scores[256];
    threadgroup float choice[256];

    for (uint e = tid; e < args.n_experts; e += tg_size) {
        device const float* row = gate_w + ulong(e) * ulong(args.hidden_size);
        float acc = 0.0f;
        for (uint j = 0u; j < args.hidden_size; ++j) {
            acc = fma(x_norm[j], row[j], acc);
        }
        float sc = sigmoid_f(acc);
        scores[e] = sc;
        choice[e] = sc + e_score_bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        // Group top-2 sum masking when n_group > 1 and topk_group < n_group
        if (args.n_group > 1u && args.topk_group < args.n_group) {
            uint per_group = args.n_experts / args.n_group;
            float g_scores[32];
            for (uint g = 0u; g < args.n_group; ++g) {
                float best1 = -1e30f;
                float best2 = -1e30f;
                uint start = g * per_group;
                for (uint j = 0u; j < per_group; ++j) {
                    float v = choice[start + j];
                    if (v > best1) {
                        best2 = best1;
                        best1 = v;
                    } else if (v > best2) {
                        best2 = v;
                    }
                }
                g_scores[g] = best1 + best2;
            }
            bool g_keep[32];
            for (uint g = 0u; g < args.n_group; ++g) g_keep[g] = false;
            for (uint kg = 0u; kg < args.topk_group; ++kg) {
                uint best_g = 0u;
                float best_v = -1e30f;
                for (uint g = 0u; g < args.n_group; ++g) {
                    if (!g_keep[g] && g_scores[g] > best_v) {
                        best_v = g_scores[g];
                        best_g = g;
                    }
                }
                g_keep[best_g] = true;
            }
            for (uint g = 0u; g < args.n_group; ++g) {
                if (!g_keep[g]) {
                    uint start = g * per_group;
                    for (uint j = 0u; j < per_group; ++j) {
                        choice[start + j] = 0.0f;
                    }
                }
            }
        }

        // Select top_k experts by choice score
        float w_sum = 0.0f;
        for (uint k = 0u; k < args.top_k; ++k) {
            uint best_e = 0u;
            float best_c = -1e30f;
            for (uint e = 0u; e < args.n_experts; ++e) {
                float c = choice[e];
                if (c > best_c) {
                    best_c = c;
                    best_e = e;
                }
            }
            topk_ids[k] = best_e;
            float w = scores[best_e];
            topk_weights[k] = w;
            w_sum += w;
            choice[best_e] = -1e30f;
        }
        float scale = args.routed_scaling_factor;
        if (args.norm_topk_prob != 0u) {
            scale = args.routed_scaling_factor / (w_sum + 1e-20f);
        }
        for (uint k = 0u; k < args.top_k; ++k) {
            topk_weights[k] *= scale;
        }
    }
}

struct MoeExpertArgs {
    uint m;
    uint k;
    uint top_k;
    uint is_bf16;
};

// Grid: (ceil(moe_inter / 4), top_k, 1), threads per TG: 128 (4 SIMD groups)
kernel void nh_moe_fc1_relu2_q4(
    device const uint* fc1_w [[buffer(0)]],
    device const ushort* fc1_s [[buffer(1)]],
    device const ushort* fc1_b [[buffer(2)]],
    device const float* x_norm [[buffer(3)]],
    device const uint* topk_ids [[buffer(4)]],
    device float* moe_inter [[buffer(5)]],
    constant MoeExpertArgs& args [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint slot = tg_id.y;
    if (row >= args.m || slot >= args.top_k) return;
    uint expert = topk_ids[slot];
    ulong words_per_row = ulong(args.k >> 3u);
    ulong groups_per_row = ulong(args.k >> 6u);
    ulong expert_w_off = ulong(expert) * ulong(args.m) * words_per_row;
    ulong expert_g_off = ulong(expert) * ulong(args.m) * groups_per_row;
    float val = q4_g64_row_dot(
        fc1_w + expert_w_off + ulong(row) * words_per_row,
        fc1_s + expert_g_off + ulong(row) * groups_per_row,
        fc1_b + expert_g_off + ulong(row) * groups_per_row,
        x_norm,
        args.k,
        args.is_bf16,
        simd_lane
    );
    if (simd_lane == 0u) {
        float r = max(val, 0.0f);
        moe_inter[slot * args.m + row] = r * r;
    }
}

// Grid: (ceil(hidden_size / 4), 1, 1), threads per TG: 128 (4 SIMD groups)
// Accumulates weighted sum across all top_k experts directly into residual x[row].
kernel void nh_moe_fc2_acc_q4(
    device const uint* fc2_w [[buffer(0)]],
    device const ushort* fc2_s [[buffer(1)]],
    device const ushort* fc2_b [[buffer(2)]],
    device const float* moe_inter [[buffer(3)]],
    device const uint* topk_ids [[buffer(4)]],
    device const float* topk_weights [[buffer(5)]],
    device float* residual_x [[buffer(6)]],
    constant MoeExpertArgs& args [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= args.m) return;
    ulong words_per_row = ulong(args.k >> 3u);
    ulong groups_per_row = ulong(args.k >> 6u);
    float total = 0.0f;
    for (uint slot = 0u; slot < args.top_k; ++slot) {
        uint expert = topk_ids[slot];
        ulong expert_w_off = ulong(expert) * ulong(args.m) * words_per_row;
        ulong expert_g_off = ulong(expert) * ulong(args.m) * groups_per_row;
        float val = q4_g64_row_dot(
            fc2_w + expert_w_off + ulong(row) * words_per_row,
            fc2_s + expert_g_off + ulong(row) * groups_per_row,
            fc2_b + expert_g_off + ulong(row) * groups_per_row,
            moe_inter + ulong(slot) * ulong(args.k),
            args.k,
            args.is_bf16,
            simd_lane
        );
        if (simd_lane == 0u) {
            total = fma(topk_weights[slot], val, total);
        }
    }
    if (simd_lane == 0u) {
        residual_x[row] += total;
    }
}

// ============================================================================
// Pure NoPE Causal GQA Attention (Zero RoPE, FP16 KV Cache)
// ============================================================================

struct NopeKvStoreArgs {
    uint num_kv_heads;
    uint head_dim;
    uint max_seq;
    uint pos;
};

kernel void nh_nope_gqa_store_kv(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device half* kv_k [[buffer(2)]],
    device half* kv_v [[buffer(3)]],
    constant NopeKvStoreArgs& args [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = args.num_kv_heads * args.head_dim;
    if (tid >= total) return;
    uint kv_h = tid / args.head_dim;
    uint d = tid % args.head_dim;
    ulong dst = (ulong(kv_h) * ulong(args.max_seq) + ulong(args.pos)) * ulong(args.head_dim) + ulong(d);
    kv_k[dst] = half(k_in[tid]);
    kv_v[dst] = half(v_in[tid]);
}

struct NopeAttnArgs {
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint max_seq;
    uint seq_len; // pos + 1
    float scale;
    uint _pad0;
    uint _pad1;
};

// One threadgroup per Q head, tg_size = head_dim (e.g. 128).
kernel void nh_nope_gqa_attn(
    device const float* q_in [[buffer(0)]],
    device const half* kv_k [[buffer(1)]],
    device const half* kv_v [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant NopeAttnArgs& args [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (h >= args.num_heads || tid >= args.head_dim) return;
    uint gqa_ratio = args.num_heads / args.num_kv_heads;
    uint kv_h = h / gqa_ratio;
    float q_d = q_in[h * args.head_dim + tid];
    ulong kv_head_base = ulong(kv_h) * ulong(args.max_seq) * ulong(args.head_dim);

    threadgroup float partial[8];
    uint num_simds = (tg_size + 31u) >> 5u;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (uint t = 0u; t < args.seq_len; ++t) {
        ulong kv_off = kv_head_base + ulong(t) * ulong(args.head_dim) + ulong(tid);
        float k_d = float(kv_k[kv_off]);
        float prod = q_d * k_d;
        float s_part = simd_sum(prod);
        if (simd_lane == 0u) partial[simd_id] = s_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float v = (simd_lane < num_simds) ? partial[simd_lane] : 0.0f;
            float dot = simd_sum(v);
            if (simd_lane == 0u) partial[0] = dot * args.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = partial[0];
        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float beta = exp(score - m_new);
        float v_d = float(kv_v[kv_off]);
        o_acc = fma(o_acc, alpha, beta * v_d);
        l_sum = fma(l_sum, alpha, beta);
        m_max = m_new;
    }

    attn_out[h * args.head_dim + tid] = o_acc / max(l_sum, 1e-20f);
}
