#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Mistral 5 (NemoChonk) Native Metal 4 Compute Kernels
// - 3-stream Wide Residual (write + retention discount + read + RMSNorm)
// - Gated Delta Product (GDP, num_householder = 3, 24 heads, K=128, V=64, Mamba2 o_norm)
// - DSA Sparse MQA (16Q/1KV, head_dim=256, NoPE, topk=2048 lightning indexer)
// - Clamped Squared-ReLU (relu(16 * tanh(x / 16))^2)
// - Latent Shortcut MoE with native OCP MXFP4 (E2M1 + UE8M0) routed experts
// =============================================================================

constant float FP4_E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float clamped_relu2(float x, float clamp_scale) {
    float c = clamp_scale * tanh(x / clamp_scale);
    float r = max(0.0f, c);
    return r * r;
}

inline float e8m0_to_float(uchar e8m0) {
    return (e8m0 == 0) ? 0.0f : as_type<float>(uint(e8m0) << 23);
}

// -----------------------------------------------------------------------------
// 1. Embedding lookup -> initialize all S wide residual streams identically
// -----------------------------------------------------------------------------
struct EmbedInitArgs {
    uint token_id;
    uint hidden_size;
    uint num_streams;
    uint _pad;
};

kernel void nemochonk_embed_init(
    device const bfloat* tok_embeddings [[buffer(0)]],
    device float* streams [[buffer(1)]],
    constant EmbedInitArgs& args [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= args.hidden_size) return;
    ulong row_off = ulong(args.token_id) * ulong(args.hidden_size);
    float val = float(tok_embeddings[row_off + tid]);
    for (uint s = 0; s < args.num_streams; ++s) {
        streams[s * args.hidden_size + tid] = val;
    }
}

// -----------------------------------------------------------------------------
// 2. Wide Residual Read + RMSNorm (streams [S, H] -> normed [H])
// -----------------------------------------------------------------------------
struct WideReadNormArgs {
    uint hidden_size;
    uint num_streams;
    float eps;
    uint _pad;
};

kernel void nemochonk_wide_read_rmsnorm(
    device const float* streams [[buffer(0)]],
    device const bfloat* read_logit [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device float* out_normed [[buffer(3)]],
    constant WideReadNormArgs& args [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_sum[8];
    float rw[4];
    for (uint s = 0; s < args.num_streams; ++s) {
        rw[s] = fast_sigmoid(float(read_logit[s]));
    }

    float local_sq = 0.0f;
    for (uint i = tid; i < args.hidden_size; i += tg_size) {
        float mix = 0.0f;
        for (uint s = 0; s < args.num_streams; ++s) {
            mix += rw[s] * streams[s * args.hidden_size + i];
        }
        out_normed[i] = mix;
        local_sq += mix * mix;
    }

    float ssum = simd_sum(local_sq);
    if (simd_lane == 0) tg_sum[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    uint num_sg = (tg_size + 31) / 32;
    if (tid == 0) {
        for (uint g = 0; g < num_sg; ++g) total_sq += tg_sum[g];
        tg_sum[0] = rsqrt(total_sq / float(args.hidden_size) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sum[0];

    for (uint i = tid; i < args.hidden_size; i += tg_size) {
        out_normed[i] = out_normed[i] * inv_rms * float(norm_w[i]);
    }
}

// -----------------------------------------------------------------------------
// 3. Wide Residual Write (in-place update of S streams with retention discount)
// -----------------------------------------------------------------------------
struct WideWriteArgs {
    uint hidden_size;
    uint num_streams;
    float max_forget;
    uint has_extra;
};

kernel void nemochonk_wide_write(
    device float* streams [[buffer(0)]],
    device const float* update [[buffer(1)]],
    device const float* extra_update [[buffer(2)]],
    device const bfloat* write_logit [[buffer(3)]],
    device const bfloat* retention_logit [[buffer(4)]],
    constant WideWriteArgs& args [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= args.hidden_size) return;
    float u = update[tid];
    if (args.has_extra != 0) {
        u += extra_update[tid];
    }
    for (uint s = 0; s < args.num_streams; ++s) {
        float w = 2.0f * fast_sigmoid(float(write_logit[s]));
        float ret = 1.0f - args.max_forget * fast_sigmoid(-float(retention_logit[s]));
        uint idx = s * args.hidden_size + tid;
        streams[idx] = streams[idx] * ret + u * w;
    }
}

// -----------------------------------------------------------------------------
// 4. High-Bandwidth BF16 GEMV (4 SIMD groups / TG, 4 rows/SG = 16 rows/TG)
//    Loads x4 ONCE in registers and multiplies 4 weight rows in parallel ->
//    4x reuse of x, 4x fewer TGs, peak 800 GB/s M3 Ultra memory bandwidth!
//    Optional fused clamped_relu2 activation (act_mode == 1)
// -----------------------------------------------------------------------------
struct Bf16GemvArgs {
    uint m;
    uint k;
    uint act_mode; // 0 = none, 1 = clamped_relu2
    float clamp_scale;
};

kernel void nemochonk_bf16_gemv(
    device const bfloat* weight [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Bf16GemvArgs& args [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = (tg_id * 4 + simd_id) * 4;
    if (row0 >= args.m) return;

    uint k4 = args.k / 4;
    device const float4* x4 = (device const float4*)x;

    if (row0 + 3 < args.m) {
        device const bfloat4* w0 = (device const bfloat4*)(weight + ulong(row0 + 0) * ulong(args.k));
        device const bfloat4* w1 = (device const bfloat4*)(weight + ulong(row0 + 1) * ulong(args.k));
        device const bfloat4* w2 = (device const bfloat4*)(weight + ulong(row0 + 2) * ulong(args.k));
        device const bfloat4* w3 = (device const bfloat4*)(weight + ulong(row0 + 3) * ulong(args.k));

        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        float4 a2 = float4(0.0f);
        float4 a3 = float4(0.0f);
        for (uint i = simd_lane; i < k4; i += 32) {
            float4 xv = x4[i];
            a0 = fma(float4(w0[i]), xv, a0);
            a1 = fma(float4(w1[i]), xv, a1);
            a2 = fma(float4(w2[i]), xv, a2);
            a3 = fma(float4(w3[i]), xv, a3);
        }
        float s0 = simd_sum(a0.x + a0.y + a0.z + a0.w);
        float s1 = simd_sum(a1.x + a1.y + a1.z + a1.w);
        float s2 = simd_sum(a2.x + a2.y + a2.z + a2.w);
        float s3 = simd_sum(a3.x + a3.y + a3.z + a3.w);
        if (simd_lane == 0) {
            if (args.act_mode == 1) {
                s0 = clamped_relu2(s0, args.clamp_scale);
                s1 = clamped_relu2(s1, args.clamp_scale);
                s2 = clamped_relu2(s2, args.clamp_scale);
                s3 = clamped_relu2(s3, args.clamp_scale);
            }
            y[row0 + 0] = s0;
            y[row0 + 1] = s1;
            y[row0 + 2] = s2;
            y[row0 + 3] = s3;
        }
    } else {
        for (uint r = row0; r < args.m && r < row0 + 4; ++r) {
            ulong base = ulong(r) * ulong(args.k);
            device const bfloat4* w = (device const bfloat4*)(weight + base);
            float4 a = float4(0.0f);
            for (uint i = simd_lane; i < k4; i += 32) {
                a = fma(float4(w[i]), x4[i], a);
            }
            float s = a.x + a.y + a.z + a.w;
            uint tail_start = k4 * 4;
            for (uint i = tail_start + simd_lane; i < args.k; i += 32) {
                s += float(weight[base + i]) * x[i];
            }
            s = simd_sum(s);
            if (simd_lane == 0) {
                if (args.act_mode == 1) {
                    s = clamped_relu2(s, args.clamp_scale);
                }
                y[r] = s;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Simple RMSNorm on FP32 vector (e.g. routed_expert_norm [768])
// -----------------------------------------------------------------------------
struct RmsNormArgs {
    uint dim;
    float eps;
    uint _pad0;
    uint _pad1;
};

kernel void nemochonk_rmsnorm_f32(
    device float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    constant RmsNormArgs& args [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_sum[8];
    float local_sq = 0.0f;
    for (uint i = tid; i < args.dim; i += tg_size) {
        float v = x[i];
        local_sq += v * v;
    }
    float ssum = simd_sum(local_sq);
    if (simd_lane == 0) tg_sum[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        uint num_sg = (tg_size + 31) / 32;
        for (uint g = 0; g < num_sg; ++g) total += tg_sum[g];
        tg_sum[0] = rsqrt(total / float(args.dim) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sum[0];

    for (uint i = tid; i < args.dim; i += tg_size) {
        x[i] = x[i] * inv_rms * float(weight[i]);
    }
}

// -----------------------------------------------------------------------------
// 6. GDP (Gated Delta Product): Causal Conv1D (k=4) + SiLU
//    Runs over separate q [3072], k [9216], v [4608] buffers or one contiguous
//    qkv buffer with matching conv_state [dim, 3] and conv_w [dim, 4].
// -----------------------------------------------------------------------------
struct Conv1dArgs {
    uint dim;
    uint kernel_size; // 4
    uint _pad0;
    uint _pad1;
};

kernel void nemochonk_gdp_conv1d_silu(
    device float* x [[buffer(0)]],
    device float* conv_state [[buffer(1)]], // [dim, 3]
    device const bfloat* conv_w [[buffer(2)]], // [dim, 4]
    constant Conv1dArgs& args [[buffer(3)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= args.dim) return;
    uint st_base = ch * 3;
    uint w_base = ch * 4;
    float s0 = conv_state[st_base + 0];
    float s1 = conv_state[st_base + 1];
    float s2 = conv_state[st_base + 2];
    float s3 = x[ch];

    float acc = s0 * float(conv_w[w_base + 0])
              + s1 * float(conv_w[w_base + 1])
              + s2 * float(conv_w[w_base + 2])
              + s3 * float(conv_w[w_base + 3]);

    conv_state[st_base + 0] = s1;
    conv_state[st_base + 1] = s2;
    conv_state[st_base + 2] = s3;

    x[ch] = fast_silu(acc);
}

// -----------------------------------------------------------------------------
// 7. Zero-Barrier SIMD-Group GDP (Gated Delta Product) Householder-3 Recurrence
//    24 heads, K=128, V=64, H_steps=3.
//    Grid: (24 * 4 = 96) TGs, 128 threads/TG (4 SIMD groups/TG).
//    Each SIMD group (32 lanes) owns 4 V-rows of one head, with 1 float4 (4 K elems)
//    per lane -> 32 * 4 = 128 = FULL K INSIDE ONE SIMD GROUP -> ZERO TG BARRIERS!
//    16 FP32 state regs/lane (4 float4), 100% coalesced 16-byte float4 state I/O!
// -----------------------------------------------------------------------------
struct GdpRecurArgs {
    uint num_heads;       // 24
    uint k_dim;           // 128
    uint v_dim;           // 64
    uint num_householder; // 3
};

kernel void nemochonk_gdp_recur(
    device const float* q_buf [[buffer(0)]],       // [24, 128]
    device const float* k_buf [[buffer(1)]],       // [24, 3, 128]
    device const float* v_buf [[buffer(2)]],       // [24, 3, 64]
    device const float* decay_buf [[buffer(3)]],   // [24]
    device const float* beta_buf [[buffer(4)]],    // [24, 3]
    device const bfloat* a_log [[buffer(5)]],      // [24]
    device const bfloat* dt_bias [[buffer(6)]],    // [24]
    device float* ssm_state [[buffer(7)]],         // [24, 64, 128]
    device float* out_y [[buffer(8)]],             // [24, 64]
    constant GdpRecurArgs& args [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],  // 0..31 = float4 index across K=128
    uint simd_id [[simdgroup_index_in_threadgroup]] // 0..3 = 4 V-rows per SIMD group
) {
    uint h = tg_id / 4;
    uint v_tile = tg_id % 4;
    uint v_base = v_tile * 16 + simd_id * 4;
    if (h >= args.num_heads) return;

    ulong head_state_base = ulong(h) * 64ul * 128ul;
    float4 s0 = ((device const float4*)(ssm_state + head_state_base + ulong(v_base + 0) * 128ul))[simd_lane];
    float4 s1 = ((device const float4*)(ssm_state + head_state_base + ulong(v_base + 1) * 128ul))[simd_lane];
    float4 s2 = ((device const float4*)(ssm_state + head_state_base + ulong(v_base + 2) * 128ul))[simd_lane];
    float4 s3 = ((device const float4*)(ssm_state + head_state_base + ulong(v_base + 3) * 128ul))[simd_lane];

    float d_in = decay_buf[h] + float(dt_bias[h]);
    float sp = (d_in <= 20.0f) ? log(1.0f + exp(d_in)) : d_in;
    float decay_factor = exp(-exp(float(a_log[h])) * sp);

    for (uint j = 0; j < args.num_householder; ++j) {
        if (j == 0) {
            s0 *= decay_factor;
            s1 *= decay_factor;
            s2 *= decay_factor;
            s3 *= decay_factor;
        }
        device const float4* k4 = (device const float4*)(k_buf + (h * args.num_householder + j) * 128);
        float4 kv = k4[simd_lane];
        float k_sq = simd_sum(dot(kv, kv));
        float4 k_n = kv * rsqrt(k_sq + 1e-6f);

        float beta = fast_sigmoid(beta_buf[h * args.num_householder + j]);
        uint v_off = (h * args.num_householder + j) * 64 + v_base;

        float pred0 = simd_sum(dot(s0, k_n));
        float pred1 = simd_sum(dot(s1, k_n));
        float pred2 = simd_sum(dot(s2, k_n));
        float pred3 = simd_sum(dot(s3, k_n));

        s0 = fma(float4((v_buf[v_off + 0] - pred0) * beta), k_n, s0);
        s1 = fma(float4((v_buf[v_off + 1] - pred1) * beta), k_n, s1);
        s2 = fma(float4((v_buf[v_off + 2] - pred2) * beta), k_n, s2);
        s3 = fma(float4((v_buf[v_off + 3] - pred3) * beta), k_n, s3);
    }

    device const float4* q4 = (device const float4*)(q_buf + h * 128);
    float4 qv = q4[simd_lane];
    float q_sq = simd_sum(dot(qv, qv));
    float4 q_n = qv * (rsqrt(q_sq + 1e-6f) * rsqrt(128.0f));

    float y0 = simd_sum(dot(s0, q_n));
    float y1 = simd_sum(dot(s1, q_n));
    float y2 = simd_sum(dot(s2, q_n));
    float y3 = simd_sum(dot(s3, q_n));

    if (simd_lane == 0) {
        out_y[h * 64 + v_base + 0] = y0;
        out_y[h * 64 + v_base + 1] = y1;
        out_y[h * 64 + v_base + 2] = y2;
        out_y[h * 64 + v_base + 3] = y3;
    }

    ((device float4*)(ssm_state + head_state_base + ulong(v_base + 0) * 128ul))[simd_lane] = s0;
    ((device float4*)(ssm_state + head_state_base + ulong(v_base + 1) * 128ul))[simd_lane] = s1;
    ((device float4*)(ssm_state + head_state_base + ulong(v_base + 2) * 128ul))[simd_lane] = s2;
    ((device float4*)(ssm_state + head_state_base + ulong(v_base + 3) * 128ul))[simd_lane] = s3;
}

// -----------------------------------------------------------------------------
// 8. Mamba-2 Gated RMSNorm (norm_before_gate = False):
//    z = y * silu(gate); out = RMSNorm_per_group(z) * weight
//    24 threadgroups (1 per V head), 64 threads/TG (group_size = 64)
// -----------------------------------------------------------------------------
struct GatedNormArgs {
    uint num_groups; // 24
    uint group_size; // 64
    float eps;
    uint _pad;
};

kernel void nemochonk_rmsnorm_gated_mamba2(
    device float* y [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    constant GatedNormArgs& args [[buffer(3)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (g >= args.num_groups || tid >= args.group_size) return;
    threadgroup float tg_red[2];
    uint idx = g * args.group_size + tid;
    float z = y[idx] * fast_silu(gate[idx]);
    float ssum = simd_sum(z * z);
    if (simd_lane == 0) tg_red[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((tg_red[0] + tg_red[1]) / float(args.group_size) + args.eps);
    y[idx] = z * inv_rms * float(norm_w[idx]);
}

// -----------------------------------------------------------------------------
// 9. Sparse MQA (16Q / 1KV, head_dim = 256, NoPE) + DSA Indexer
// -----------------------------------------------------------------------------
struct MqaStoreArgs {
    uint pos;
    uint head_dim;     // 256
    uint idx_head_dim; // 128
    uint has_indexer;
    float idx_eps;
    uint _pad0;
};

kernel void nemochonk_mqa_store_kv_and_idx_k(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],          // [max_seq, 256]
    device bfloat* v_cache [[buffer(3)]],          // [max_seq, 256]
    device const float* idx_k_in [[buffer(4)]],    // [128]
    device const bfloat* idx_kn_w [[buffer(5)]],   // [128]
    device const bfloat* idx_kn_b [[buffer(6)]],   // [128]
    device bfloat* idx_k_cache [[buffer(7)]],      // [max_seq, 128]
    constant MqaStoreArgs& args [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]],   // 256 threads
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (tid < args.head_dim) {
        ulong off = ulong(args.pos) * ulong(args.head_dim) + tid;
        k_cache[off] = bfloat(k_in[tid]);
        v_cache[off] = bfloat(v_in[tid]);
    }
    if (args.has_indexer != 0) {
        // LayerNorm over idx_k_in[0..128]
        threadgroup float tg_sum[4];
        threadgroup float tg_sq[4];
        float val = (tid < 128) ? idx_k_in[tid] : 0.0f;
        float s1 = simd_sum(val);
        if (simd_lane == 0 && simd_id < 4) tg_sum[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]) / 128.0f;
        float diff = (tid < 128) ? (val - mean) : 0.0f;
        float s2 = simd_sum(diff * diff);
        if (simd_lane == 0 && simd_id < 4) tg_sq[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float var = (tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) / 128.0f;
        if (tid < 128) {
            float normed = diff * rsqrt(var + args.idx_eps) * float(idx_kn_w[tid]) + float(idx_kn_b[tid]);
            idx_k_cache[ulong(args.pos) * 128ul + tid] = bfloat(normed);
        }
    }
}

struct LayerNormArgs {
    uint dim;
    float eps;
    uint _pad0;
    uint _pad1;
};

kernel void nemochonk_layernorm_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LayerNormArgs& args [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_m[8];
    threadgroup float tg_v[8];
    uint num_sg = (tg_size + 31) / 32;

    float local_sum = 0.0f;
    for (uint i = tid; i < args.dim; i += tg_size) local_sum += x[i];
    float s1 = simd_sum(local_sum);
    if (simd_lane == 0) tg_m[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint g = 0; g < num_sg; ++g) total += tg_m[g];
    float mean = total / float(args.dim);

    float local_sq = 0.0f;
    for (uint i = tid; i < args.dim; i += tg_size) {
        float d = x[i] - mean;
        local_sq += d * d;
    }
    float s2 = simd_sum(local_sq);
    if (simd_lane == 0) tg_v[simd_id] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var_sum = 0.0f;
    for (uint g = 0; g < num_sg; ++g) var_sum += tg_v[g];
    float inv_std = rsqrt(var_sum / float(args.dim) + args.eps);

    for (uint i = tid; i < args.dim; i += tg_size) {
        out[i] = (x[i] - mean) * inv_std * float(w[i]) + float(b[i]);
    }
}

struct DsaScoreArgs {
    uint seq_len;
    uint n_heads; // 4
    float weights_scale; // rsqrt(128 * 4)
    uint _pad;
};

// Computes DSA lightning indexer score for every token t in [0, seq_len):
// score[t] = sum_{h=0..3} (w[h] * weights_scale) * max(0, dot(q[h], k_cache[t]))
kernel void nemochonk_dsa_score_tokens(
    device const float* idx_q [[buffer(0)]],       // [4, 128]
    device const float* idx_w [[buffer(1)]],       // [4]
    device const bfloat* idx_k_cache [[buffer(2)]],// [max_seq, 128]
    device float* scores_out [[buffer(3)]],        // [seq_len]
    constant DsaScoreArgs& args [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint t = tg_id * 4 + simd_id;
    if (t >= args.seq_len) return;
    device const bfloat4* k4 = (device const bfloat4*)(idx_k_cache + ulong(t) * 128ul);
    float4 kv = float4(k4[simd_lane]);
    float total = 0.0f;
    for (uint h = 0; h < args.n_heads; ++h) {
        device const float4* q4 = (device const float4*)(idx_q + h * 128);
        float4 qv = q4[simd_lane];
        float d = simd_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
        total += (idx_w[h] * args.weights_scale) * max(0.0f, d);
    }
    if (simd_lane == 0) {
        scores_out[t] = total;
    }
}

// MQA decode attention (16 Q heads, 1 KV head, head_dim = 256, NoPE).
// Grid: (16) threadgroups, 256 threads/TG (1 thread per head_dim element).
// If use_topk == 0: attends over all t in [0, count).
// If use_topk == 1: attends over t = topk_indices[i] for i in [0, count).
struct MqaAttnArgs {
    uint count;
    uint use_topk;
    float scale; // 1.0 / 16.0
    uint _pad;
};

kernel void nemochonk_mqa_attn_decode(
    device const float* q_buf [[buffer(0)]],       // [16, 256]
    device const bfloat* k_cache [[buffer(1)]],    // [max_seq, 256]
    device const bfloat* v_cache [[buffer(2)]],    // [max_seq, 256]
    device const int* topk_indices [[buffer(3)]],  // [topk]
    device float* out_buf [[buffer(4)]],           // [16, 256]
    constant MqaAttnArgs& args [[buffer(5)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],   // 0..255
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_red[8];
    float qv = q_buf[head * 256 + tid] * args.scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_v = 0.0f;
    bool first = true;

    for (uint i = 0; i < args.count; ++i) {
        int raw_t = (args.use_topk != 0) ? topk_indices[i] : int(i);
        if (raw_t < 0) continue;
        ulong off = ulong(raw_t) * 256ul + tid;
        float kv = float(k_cache[off]);
        float prod = qv * kv;
        float ssum = simd_sum(prod);
        if (simd_lane == 0) tg_red[simd_id] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                    + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float new_max = first ? score : max(m_max, score);
        float alpha = first ? 0.0f : exp(m_max - new_max);
        float p = exp(score - new_max);
        l_sum = l_sum * alpha + p;
        acc_v = acc_v * alpha + p * float(v_cache[off]);
        m_max = new_max;
        first = false;
    }

    out_buf[head * 256 + tid] = (l_sum > 0.0f) ? (acc_v / l_sum) : 0.0f;
}

// -----------------------------------------------------------------------------
// 10. MoE Router: Sigmoid + Score-Space Load-Balancing Bias + Top-10 Renorm
//     1 threadgroup, 512 threads (1 thread per expert)
// -----------------------------------------------------------------------------
struct RouterTopkArgs {
    uint num_experts; // 512
    uint top_k;       // 10
    float routed_scale; // 3.16
    uint _pad;
};

kernel void nemochonk_router_topk_sigmoid(
    device const float* logits [[buffer(0)]],        // [512]
    device const float* router_biases [[buffer(1)]], // [512]
    device uint* topk_ids [[buffer(2)]],             // [10]
    device float* topk_weights [[buffer(3)]],        // [10]
    constant RouterTopkArgs& args [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]      // 0..511
) {
    threadgroup float tg_keys[512];
    threadgroup float tg_scores[512];
    threadgroup float tg_best_val[16];
    threadgroup uint  tg_best_idx[16];

    float score = (tid < args.num_experts) ? fast_sigmoid(logits[tid]) : 0.0f;
    float key   = (tid < args.num_experts) ? (score + router_biases[tid]) : -1e30f;
    tg_scores[tid] = score;
    tg_keys[tid] = key;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_sum = 0.0f;
    for (uint k = 0; k < args.top_k; ++k) {
        // 16 SIMD groups of 32 lanes find local max
        uint sg = tid / 32;
        uint lane = tid % 32;
        float v = tg_keys[tid];
        uint idx = tid;
        for (uint offset = 16; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            tg_best_val[sg] = v;
            tg_best_idx[sg] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = tg_best_val[0];
            uint bi = tg_best_idx[0];
            for (uint s = 1; s < 16; ++s) {
                float cv = tg_best_val[s];
                uint ci = tg_best_idx[s];
                if (cv > bv || (cv == bv && ci < bi)) {
                    bv = cv;
                    bi = ci;
                }
            }
            topk_ids[k] = bi;
            float sc = tg_scores[bi];
            topk_weights[k] = sc;
            w_sum += sc;
            tg_keys[bi] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0 && w_sum > 0.0f) {
        float factor = args.routed_scale / w_sum;
        for (uint k = 0; k < args.top_k; ++k) {
            topk_weights[k] *= factor;
        }
    }
}

// -----------------------------------------------------------------------------
// 11. Native OCP MXFP4 (E2M1 + UE8M0) MoE W1 + Fused Clamped Squared-ReLU
//     w1_weight: [E, N=4096, K/2=384] uint8 (low nibble = even col, high = odd)
//     w1_scale:  [E, N=4096, K/32=24] uint8 (UE8M0 exponent per 32 cols)
//     Grid: (ceil(N / 4), top_k), 128 threads/TG (4 SIMD groups = 4 rows/TG)
//     Fast path (K % 256 == 0): 128-byte coalesced uint loads per SIMD group
//     (4 lanes = 1 MXFP4 block = 32 elems; 32 lanes = 256 elems/iter -> 3 iters for K=768!)
// -----------------------------------------------------------------------------
struct Mxfp4W1Args {
    uint n;           // 4096
    uint k;           // 768
    float clamp_scale;// 16.0
    uint _pad;
};

inline float mxfp4_dot8(uint packed, float4 x0, float4 x1, float sc) {
    float d = FP4_E2M1_LUT[ packed        & 0xFu] * x0.x
            + FP4_E2M1_LUT[(packed >>  4) & 0xFu] * x0.y
            + FP4_E2M1_LUT[(packed >>  8) & 0xFu] * x0.z
            + FP4_E2M1_LUT[(packed >> 12) & 0xFu] * x0.w
            + FP4_E2M1_LUT[(packed >> 16) & 0xFu] * x1.x
            + FP4_E2M1_LUT[(packed >> 20) & 0xFu] * x1.y
            + FP4_E2M1_LUT[(packed >> 24) & 0xFu] * x1.z
            + FP4_E2M1_LUT[(packed >> 28) & 0xFu] * x1.w;
    return d * sc;
}

kernel void nemochonk_mxfp4_moe_w1_act(
    device const uchar* w1_weight [[buffer(0)]],
    device const uchar* w1_scale [[buffer(1)]],
    device const float* x_latent [[buffer(2)]],   // [768]
    device const uint* topk_ids [[buffer(3)]],    // [10]
    device float* moe_inter [[buffer(4)]],        // [10, 4096]
    constant Mxfp4W1Args& args [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id.x * 4 + simd_id;
    uint slot = tg_id.y;
    if (row >= args.n) return;

    uint eid = topk_ids[slot];
    uint k_half = args.k / 2;
    uint k_blocks = args.k / 32;

    ulong w_row_off = (ulong(eid) * ulong(args.n) + ulong(row)) * ulong(k_half);
    ulong s_row_off = (ulong(eid) * ulong(args.n) + ulong(row)) * ulong(k_blocks);

    float acc = 0.0f;
    if ((args.k & 255u) == 0u) {
        device const uint* w_u32 = (device const uint*)(w1_weight + w_row_off);
        device const float4* x4 = (device const float4*)x_latent;
        uint chunks = args.k >> 8;
        uint blk_off = simd_lane >> 2;
        uint x4_base = simd_lane << 1;
        for (uint c = 0; c < chunks; ++c) {
            uint packed = w_u32[c * 32 + simd_lane];
            float sc = e8m0_to_float(w1_scale[s_row_off + c * 8 + blk_off]);
            float4 x0 = x4[c * 64 + x4_base];
            float4 x1 = x4[c * 64 + x4_base + 1];
            acc += mxfp4_dot8(packed, x0, x1, sc);
        }
    } else {
        uint byte_in_blk = simd_lane >> 1;
        uint shift = (simd_lane & 1) * 4;
        for (uint b = 0; b < k_blocks; ++b) {
            uchar packed = w1_weight[w_row_off + b * 16 + byte_in_blk];
            uchar sc_byte = w1_scale[s_row_off + b];
            float w = FP4_E2M1_LUT[(packed >> shift) & 0x0F] * e8m0_to_float(sc_byte);
            acc += w * x_latent[b * 32 + simd_lane];
        }
    }

    float sum = simd_sum(acc);
    if (simd_lane == 0) {
        moe_inter[slot * args.n + row] = clamped_relu2(sum, args.clamp_scale);
    }
}

// -----------------------------------------------------------------------------
// 12. Native OCP MXFP4 (E2M1 + UE8M0) MoE W2 + Weighted Top-K Reduction
//     w2_weight: [E, N=768, K/2=2048] uint8
//     w2_scale:  [E, N=768, K/32=128] uint8
//     Grid: (ceil(N / 2), 1), 64 threads/TG (2 SIMD groups = 2 rows/TG -> 384 TGs on 60-core GPU!)
// -----------------------------------------------------------------------------
struct Mxfp4W2Args {
    uint n;     // 768
    uint k;     // 4096
    uint top_k; // 10
    uint _pad;
};

kernel void nemochonk_mxfp4_moe_w2_accum(
    device const uchar* w2_weight [[buffer(0)]],
    device const uchar* w2_scale [[buffer(1)]],
    device const float* moe_inter [[buffer(2)]],    // [10, 4096]
    device const uint* topk_ids [[buffer(3)]],      // [10]
    device const float* topk_weights [[buffer(4)]], // [10]
    device float* latent_out [[buffer(5)]],         // [768]
    constant Mxfp4W2Args& args [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id * 2 + simd_id;
    if (row >= args.n) return;

    uint k_half = args.k / 2;
    uint k_blocks = args.k / 32;

    float total = 0.0f;
    if ((args.k & 255u) == 0u) {
        uint chunks = args.k >> 8;
        uint blk_off = simd_lane >> 2;
        uint x4_base = simd_lane << 1;
        for (uint slot = 0; slot < args.top_k; ++slot) {
            uint eid = topk_ids[slot];
            float rw = topk_weights[slot];
            ulong w_row_off = (ulong(eid) * ulong(args.n) + ulong(row)) * ulong(k_half);
            ulong s_row_off = (ulong(eid) * ulong(args.n) + ulong(row)) * ulong(k_blocks);
            device const uint* w_u32 = (device const uint*)(w2_weight + w_row_off);
            device const float4* x4 = (device const float4*)(moe_inter + slot * args.k);

            float acc = 0.0f;
            for (uint c = 0; c < chunks; ++c) {
                uint packed = w_u32[c * 32 + simd_lane];
                float sc = e8m0_to_float(w2_scale[s_row_off + c * 8 + blk_off]);
                float4 x0 = x4[c * 64 + x4_base];
                float4 x1 = x4[c * 64 + x4_base + 1];
                acc += mxfp4_dot8(packed, x0, x1, sc);
            }
            total += rw * simd_sum(acc);
        }
    } else {
        uint byte_in_blk = simd_lane >> 1;
        uint shift = (simd_lane & 1) * 4;
        for (uint slot = 0; slot < args.top_k; ++slot) {
            uint eid = topk_ids[slot];
            float rw = topk_weights[slot];
            ulong w_row_off = (ulong(eid) * ulong(args.n) + ulong(row)) * ulong(k_half);
            ulong s_row_off = (ulong(eid) * ulong(args.n) + ulong(row)) * ulong(k_blocks);
            device const float* inter_row = moe_inter + slot * args.k;

            float acc = 0.0f;
            for (uint b = 0; b < k_blocks; ++b) {
                uchar packed = w2_weight[w_row_off + b * 16 + byte_in_blk];
                uchar sc_byte = w2_scale[s_row_off + b];
                float w = FP4_E2M1_LUT[(packed >> shift) & 0x0F] * e8m0_to_float(sc_byte);
                acc += w * inter_row[b * 32 + simd_lane];
            }
            total += rw * simd_sum(acc);
        }
    }

    if (simd_lane == 0) {
        latent_out[row] = total;
    }
}


// =============================================================================
// Batched Prefill Kernels (Chunked Prefill B = 1..NEMOCHONK_PREFILL_CHUNK)
// Preserves mathematical and greedy-token parity with B=1 decode kernels while
// achieving full hardware MMA + expert-bucketed MXFP4 MoE throughput.
// =============================================================================

// -----------------------------------------------------------------------------
// P1. Batched Embedding Init -> streams [B, S, H]
// -----------------------------------------------------------------------------
struct EmbedInitBatchArgs {
    uint batch;
    uint hidden_size;
    uint num_streams;
    uint _pad;
};

kernel void nemochonk_embed_init_batch(
    device const bfloat* tok_embeddings [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* streams [[buffer(2)]],
    constant EmbedInitBatchArgs& args [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= args.hidden_size || t >= args.batch) return;
    uint tok = token_ids[t];
    float val = float(tok_embeddings[ulong(tok) * ulong(args.hidden_size) + ulong(d)]);
    ulong base = ulong(t) * ulong(args.num_streams) * ulong(args.hidden_size) + ulong(d);
    for (uint s = 0u; s < args.num_streams; ++s) {
        streams[base + ulong(s) * ulong(args.hidden_size)] = val;
    }
}

// -----------------------------------------------------------------------------
// P2. Batched Wide Residual Read + RMSNorm (streams [B, S, H] -> out [B, H])
//     Grid: (B, 1, 1), TG: (256, 1, 1)
// -----------------------------------------------------------------------------
struct WideReadNormBatchArgs {
    uint batch;
    uint hidden_size;
    uint num_streams;
    float eps;
};

kernel void nemochonk_wide_read_rmsnorm_batch(
    device const float* streams [[buffer(0)]],
    device const bfloat* read_logit [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device float* out_normed [[buffer(3)]],
    constant WideReadNormBatchArgs& args [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (t >= args.batch) return;
    threadgroup float tg_sum[8];
    float rw[4];
    for (uint s = 0u; s < args.num_streams; ++s) {
        rw[s] = fast_sigmoid(float(read_logit[s]));
    }

    device const float* s_tok = streams + ulong(t) * ulong(args.num_streams) * ulong(args.hidden_size);
    device float* o_tok = out_normed + ulong(t) * ulong(args.hidden_size);

    float local_sq = 0.0f;
    for (uint i = tid; i < args.hidden_size; i += tg_size) {
        float mix = 0.0f;
        for (uint s = 0u; s < args.num_streams; ++s) {
            mix += rw[s] * s_tok[ulong(s) * ulong(args.hidden_size) + ulong(i)];
        }
        o_tok[i] = mix;
        local_sq += mix * mix;
    }

    float ssum = simd_sum(local_sq);
    if (simd_lane == 0u) tg_sum[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) / 32u;
    if (tid == 0u) {
        float total_sq = 0.0f;
        for (uint g = 0u; g < num_sg; ++g) total_sq += tg_sum[g];
        tg_sum[0] = rsqrt(total_sq / float(args.hidden_size) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sum[0];

    for (uint i = tid; i < args.hidden_size; i += tg_size) {
        o_tok[i] = o_tok[i] * inv_rms * float(norm_w[i]);
    }
}

// -----------------------------------------------------------------------------
// P3. Batched Wide Residual Write (in-place update of streams [B, S, H])
//     Grid: (ceil(H / 256), B, 1), TG: (256, 1, 1)
// -----------------------------------------------------------------------------
struct WideWriteBatchArgs {
    uint batch;
    uint hidden_size;
    uint num_streams;
    float max_forget;
    uint has_extra;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void nemochonk_wide_write_batch(
    device float* streams [[buffer(0)]],
    device const float* update [[buffer(1)]],
    device const float* extra_update [[buffer(2)]],
    device const bfloat* write_logit [[buffer(3)]],
    device const bfloat* retention_logit [[buffer(4)]],
    constant WideWriteBatchArgs& args [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= args.hidden_size || t >= args.batch) return;
    ulong u_off = ulong(t) * ulong(args.hidden_size) + ulong(d);
    float u = update[u_off];
    if (args.has_extra != 0u) {
        u += extra_update[u_off];
    }
    ulong s_base = ulong(t) * ulong(args.num_streams) * ulong(args.hidden_size) + ulong(d);
    for (uint s = 0u; s < args.num_streams; ++s) {
        float w = 2.0f * fast_sigmoid(float(write_logit[s]));
        float ret = 1.0f - args.max_forget * fast_sigmoid(-float(retention_logit[s]));
        ulong idx = s_base + ulong(s) * ulong(args.hidden_size);
        streams[idx] = streams[idx] * ret + u * w;
    }
}

// -----------------------------------------------------------------------------
// P4. Hardware-MMA Batched BF16 GEMM (BM=64 tokens x BN=64 rows x BK=32)
//     Computes Y[B, M] = act(X[B, K] @ W[M, K]^T)
//     Software-pipelined K=64 fast path + arbitrary-K fallback.
//     Grid: (ceil(M / 64), ceil(B / 64), 1), TG: (256, 1, 1) -> 8 SIMD groups!
// -----------------------------------------------------------------------------
struct Bf16GemmArgs {
    uint b;
    uint m;
    uint k;
    uint act_mode; // 0 = none, 1 = clamped_relu2
    float clamp_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void nemochonk_bf16_gemm_mma(
    device const bfloat* weight [[buffer(0)]], // [M, K]
    device const float* x [[buffer(1)]],       // [B, K]
    device float* y [[buffer(2)]],             // [B, M]
    constant Bf16GemmArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_base = tgid.x * 64u;
    const uint m_base = tgid.y * 64u;
    if (n_base >= args.m || m_base >= args.b) return;

    // 10.2 KB TG SRAM total (stride 40 half = 80 B = 16-byte aligned) -> 3 TGs/core
    threadgroup half As[64 * 40];
    threadgroup half Bs[64 * 40];

    const uint sg_row = (sg >> 2) * 32u; // 0 or 32 (along B)
    const uint sg_col = (sg & 3u) * 16u; // 0, 16, 32, 48 (along M)

    simdgroup_matrix<float, 8, 8> acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint r = tid >> 2;         // 0..63
    const uint c = (tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gm = m_base + r;
    const uint gn = n_base + r;
    const bool a_valid = (gm < args.b);
    const bool b_valid = (gn < args.m);
    const uint K = args.k;

    threadgroup half4* a_dst4 = (threadgroup half4*)(As + r * 40u + c);
    threadgroup half4* b_dst4 = (threadgroup half4*)(Bs + r * 40u + c);

    if ((K & 63u) == 0u) {
        for (uint k0 = 0u; k0 < K; k0 += 64u) {
            half4 a1_0 = half4(0.0h), a1_1 = half4(0.0h);
            half4 b1_0 = half4(0.0h), b1_1 = half4(0.0h);

            if (a_valid) {
                device const float4* src0 = (device const float4*)(x + ulong(gm) * ulong(K) + ulong(k0 + c));
                a_dst4[0] = half4(src0[0]);
                a_dst4[1] = half4(src0[1]);
                device const float4* src1 = src0 + 8;
                a1_0 = half4(src1[0]);
                a1_1 = half4(src1[1]);
            } else {
                a_dst4[0] = half4(0.0h);
                a_dst4[1] = half4(0.0h);
            }

            if (b_valid) {
                device const bfloat4* wsrc0 = (device const bfloat4*)(weight + ulong(gn) * ulong(K) + ulong(k0 + c));
                b_dst4[0] = half4(float4(wsrc0[0]));
                b_dst4[1] = half4(float4(wsrc0[1]));
                device const bfloat4* wsrc1 = wsrc0 + 8;
                b1_0 = half4(float4(wsrc1[0]));
                b1_1 = half4(float4(wsrc1[1]));
            } else {
                b_dst4[0] = half4(0.0h);
                b_dst4[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma[4];
                simdgroup_matrix<half, 8, 8> mb[2];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_load(ma[i], As + (sg_row + i * 8u) * 40u + kk, 40u);
                }
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_load(mb[j], Bs + (sg_col + j * 8u) * 40u + kk, 40u, 0, true);
                }
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            a_dst4[0] = a1_0;
            a_dst4[1] = a1_1;
            b_dst4[0] = b1_0;
            b_dst4[1] = b1_1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma[4];
                simdgroup_matrix<half, 8, 8> mb[2];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_load(ma[i], As + (sg_row + i * 8u) * 40u + kk, 40u);
                }
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_load(mb[j], Bs + (sg_col + j * 8u) * 40u + kk, 40u, 0, true);
                }
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            threadgroup half* ad = As + r * 40u + c;
            threadgroup half* bd = Bs + r * 40u + c;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                uint gk = k0 + c + u;
                ad[u] = (a_valid && gk < K) ? half(x[ulong(gm) * ulong(K) + ulong(gk)]) : half(0.0h);
                bd[u] = (b_valid && gk < K) ? half(float(weight[ulong(gn) * ulong(K) + ulong(gk)])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma[4];
                simdgroup_matrix<half, 8, 8> mb[2];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_load(ma[i], As + (sg_row + i * 8u) * 40u + kk, 40u);
                }
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_load(mb[j], Bs + (sg_col + j * 8u) * 40u + kk, 40u, 0, true);
                }
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (args.act_mode == 0u && m_base + 64u <= args.b && n_base + 64u <= args.m) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_store(
                    acc[i][j],
                    y + ulong(m_base + sg_row + i * 8u) * ulong(args.m) + ulong(n_base + sg_col + j * 8u),
                    args.m
                );
            }
        }
        return;
    }

    threadgroup float* sg_out = ((threadgroup float*)As) + sg * 64u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], sg_out, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3;
                uint lc = e & 7u;
                uint gr = m_base + sg_row + i * 8u + lr;
                uint gc = n_base + sg_col + j * 8u + lc;
                if (gr < args.b && gc < args.m) {
                    float val = sg_out[e];
                    if (args.act_mode == 1u) {
                        val = clamped_relu2(val, args.clamp_scale);
                    }
                    y[ulong(gr) * ulong(args.m) + ulong(gc)] = val;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// -----------------------------------------------------------------------------
// P5. Batched GDP Causal Conv1D (k=4) + SiLU (exact sequential equivalence)
//     Grid: (ceil(dim / 256), 1, 1), TG: (256, 1, 1)
// -----------------------------------------------------------------------------
struct Conv1dBatchArgs {
    uint batch;
    uint dim;
    uint kernel_size;
    uint _pad;
};

kernel void nemochonk_gdp_conv1d_silu_batch(
    device float* x [[buffer(0)]],             // [B, dim]
    device float* conv_state [[buffer(1)]],    // [dim, 3]
    device const bfloat* conv_w [[buffer(2)]], // [dim, 4]
    constant Conv1dBatchArgs& args [[buffer(3)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= args.dim) return;
    uint st_base = ch * 3u;
    uint w_base = ch * 4u;
    float s0 = conv_state[st_base + 0u];
    float s1 = conv_state[st_base + 1u];
    float s2 = conv_state[st_base + 2u];
    float w0 = float(conv_w[w_base + 0u]);
    float w1 = float(conv_w[w_base + 1u]);
    float w2 = float(conv_w[w_base + 2u]);
    float w3 = float(conv_w[w_base + 3u]);

    for (uint t = 0u; t < args.batch; ++t) {
        ulong off = ulong(t) * ulong(args.dim) + ulong(ch);
        float s3 = x[off];
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        s0 = s1;
        s1 = s2;
        s2 = s3;
        x[off] = fast_silu(acc);
    }

    conv_state[st_base + 0u] = s0;
    conv_state[st_base + 1u] = s1;
    conv_state[st_base + 2u] = s2;
}

// -----------------------------------------------------------------------------
// P6. Batched Register-Resident GDP Householder-3 Recurrence
//     Loads ssm_state ONCE into registers, steps all B tokens bit-exact with B=1,
//     and stores ssm_state ONCE back to DRAM.
//     Grid: (num_heads * (v_dim / 16), 1, 1), TG: (128, 1, 1)
// -----------------------------------------------------------------------------
struct GdpRecurBatchArgs {
    uint batch;
    uint num_heads;       // 24
    uint k_dim;           // 128
    uint v_dim;           // 64
    uint num_householder; // 3
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void nemochonk_gdp_recur_batch(
    device const float* q_buf [[buffer(0)]],       // [B, num_heads * 128]
    device const float* k_buf [[buffer(1)]],       // [B, num_heads * Hh * 128]
    device const float* v_buf [[buffer(2)]],       // [B, num_heads * Hh * v_dim]
    device const float* decay_buf [[buffer(3)]],   // [B, num_heads]
    device const float* beta_buf [[buffer(4)]],    // [B, num_heads * Hh]
    device const bfloat* a_log [[buffer(5)]],      // [num_heads]
    device const bfloat* dt_bias [[buffer(6)]],    // [num_heads]
    device float* ssm_state [[buffer(7)]],         // [num_heads, v_dim, 128]
    device float* out_y [[buffer(8)]],             // [B, num_heads * v_dim]
    constant GdpRecurBatchArgs& args [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint v_tiles = args.v_dim / 16u;
    uint h = tg_id / v_tiles;
    uint v_tile = tg_id % v_tiles;
    uint v_base = v_tile * 16u + simd_id * 4u;
    if (h >= args.num_heads || v_base >= args.v_dim) return;

    ulong head_state_base = ulong(h) * ulong(args.v_dim) * 128ul;
    float4 s0 = ((device const float4*)(ssm_state + head_state_base + ulong(v_base + 0u) * 128ul))[simd_lane];
    float4 s1 = ((device const float4*)(ssm_state + head_state_base + ulong(v_base + 1u) * 128ul))[simd_lane];
    float4 s2 = ((device const float4*)(ssm_state + head_state_base + ulong(v_base + 2u) * 128ul))[simd_lane];
    float4 s3 = ((device const float4*)(ssm_state + head_state_base + ulong(v_base + 3u) * 128ul))[simd_lane];

    float neg_exp_a = -exp(float(a_log[h]));
    float dt_b = float(dt_bias[h]);

    ulong q_stride = ulong(args.num_heads) * 128ul;
    ulong k_stride = ulong(args.num_heads) * ulong(args.num_householder) * 128ul;
    ulong v_stride = ulong(args.num_heads) * ulong(args.num_householder) * ulong(args.v_dim);
    ulong d_stride = ulong(args.num_heads);
    ulong b_stride = ulong(args.num_heads) * ulong(args.num_householder);
    ulong y_stride = ulong(args.num_heads) * ulong(args.v_dim);

    for (uint t = 0u; t < args.batch; ++t) {
        float d_in = decay_buf[ulong(t) * d_stride + ulong(h)] + dt_b;
        float sp = (d_in <= 20.0f) ? log(1.0f + exp(d_in)) : d_in;
        float decay_factor = exp(neg_exp_a * sp);

        ulong k_tok = ulong(t) * k_stride;
        ulong v_tok = ulong(t) * v_stride;
        ulong b_tok = ulong(t) * b_stride;

        for (uint j = 0u; j < args.num_householder; ++j) {
            if (j == 0u) {
                s0 *= decay_factor;
                s1 *= decay_factor;
                s2 *= decay_factor;
                s3 *= decay_factor;
            }
            device const float4* k4 = (device const float4*)(k_buf + k_tok + ulong(h * args.num_householder + j) * 128ul);
            float4 kv = k4[simd_lane];
            float k_sq = simd_sum(dot(kv, kv));
            float4 k_n = kv * rsqrt(k_sq + 1e-6f);

            float beta = fast_sigmoid(beta_buf[b_tok + ulong(h * args.num_householder + j)]);
            ulong v_off = v_tok + ulong(h * args.num_householder + j) * ulong(args.v_dim) + ulong(v_base);

            float pred0 = simd_sum(dot(s0, k_n));
            float pred1 = simd_sum(dot(s1, k_n));
            float pred2 = simd_sum(dot(s2, k_n));
            float pred3 = simd_sum(dot(s3, k_n));

            s0 = fma(float4((v_buf[v_off + 0u] - pred0) * beta), k_n, s0);
            s1 = fma(float4((v_buf[v_off + 1u] - pred1) * beta), k_n, s1);
            s2 = fma(float4((v_buf[v_off + 2u] - pred2) * beta), k_n, s2);
            s3 = fma(float4((v_buf[v_off + 3u] - pred3) * beta), k_n, s3);
        }

        device const float4* q4 = (device const float4*)(q_buf + ulong(t) * q_stride + ulong(h) * 128ul);
        float4 qv = q4[simd_lane];
        float q_sq = simd_sum(dot(qv, qv));
        float4 q_n = qv * (rsqrt(q_sq + 1e-6f) * rsqrt(128.0f));

        float y0 = simd_sum(dot(s0, q_n));
        float y1 = simd_sum(dot(s1, q_n));
        float y2 = simd_sum(dot(s2, q_n));
        float y3 = simd_sum(dot(s3, q_n));

        if (simd_lane == 0u) {
            ulong y_off = ulong(t) * y_stride + ulong(h) * ulong(args.v_dim) + ulong(v_base);
            out_y[y_off + 0u] = y0;
            out_y[y_off + 1u] = y1;
            out_y[y_off + 2u] = y2;
            out_y[y_off + 3u] = y3;
        }
    }

    ((device float4*)(ssm_state + head_state_base + ulong(v_base + 0u) * 128ul))[simd_lane] = s0;
    ((device float4*)(ssm_state + head_state_base + ulong(v_base + 1u) * 128ul))[simd_lane] = s1;
    ((device float4*)(ssm_state + head_state_base + ulong(v_base + 2u) * 128ul))[simd_lane] = s2;
    ((device float4*)(ssm_state + head_state_base + ulong(v_base + 3u) * 128ul))[simd_lane] = s3;
}

// -----------------------------------------------------------------------------
// P7. Batched Mamba-2 Gated RMSNorm
//     Grid: (num_groups, B, 1), TG: (group_size, 1, 1)
// -----------------------------------------------------------------------------
kernel void nemochonk_rmsnorm_gated_mamba2_batch(
    device float* y [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    constant GatedNormArgs& args [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint g = tg_id.x;
    uint t = tg_id.y;
    if (g >= args.num_groups || tid >= args.group_size) return;
    threadgroup float tg_red[2];
    uint w_idx = g * args.group_size + tid;
    ulong idx = ulong(t) * ulong(args.num_groups * args.group_size) + ulong(w_idx);
    float z = y[idx] * fast_silu(gate[idx]);
    float ssum = simd_sum(z * z);
    if (simd_lane == 0u) tg_red[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_sg = (args.group_size + 31u) / 32u;
    float sum_sq = tg_red[0] + ((num_sg > 1u) ? tg_red[1] : 0.0f);
    float inv_rms = rsqrt(sum_sq / float(args.group_size) + args.eps);
    y[idx] = z * inv_rms * float(norm_w[w_idx]);
}

// -----------------------------------------------------------------------------
// P8. Batched MQA KV + Indexer K Store
//     Grid: (B, 1, 1), TG: (256, 1, 1)
// -----------------------------------------------------------------------------
struct MqaStoreBatchArgs {
    uint batch;
    uint pos0;
    uint head_dim;     // 256
    uint idx_head_dim; // 128
    uint has_indexer;
    float idx_eps;
    uint _pad0;
    uint _pad1;
};

kernel void nemochonk_mqa_store_kv_and_idx_k_batch(
    device const float* k_in [[buffer(0)]],        // [B, 256]
    device const float* v_in [[buffer(1)]],        // [B, 256]
    device bfloat* k_cache [[buffer(2)]],          // [max_seq, 256]
    device bfloat* v_cache [[buffer(3)]],          // [max_seq, 256]
    device const float* idx_k_in [[buffer(4)]],    // [B, 128]
    device const bfloat* idx_kn_w [[buffer(5)]],   // [128]
    device const bfloat* idx_kn_b [[buffer(6)]],   // [128]
    device bfloat* idx_k_cache [[buffer(7)]],      // [max_seq, 128]
    constant MqaStoreBatchArgs& args [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (t >= args.batch) return;
    uint pos = args.pos0 + t;
    if (tid < args.head_dim) {
        ulong in_off = ulong(t) * ulong(args.head_dim) + ulong(tid);
        ulong out_off = ulong(pos) * ulong(args.head_dim) + ulong(tid);
        k_cache[out_off] = bfloat(k_in[in_off]);
        v_cache[out_off] = bfloat(v_in[in_off]);
    }
    if (args.has_indexer != 0u) {
        threadgroup float tg_sum[4];
        threadgroup float tg_sq[4];
        float val = (tid < 128u) ? idx_k_in[ulong(t) * 128ul + ulong(tid)] : 0.0f;
        float s1 = simd_sum(val);
        if (simd_lane == 0u && simd_id < 4u) tg_sum[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]) / 128.0f;
        float diff = (tid < 128u) ? (val - mean) : 0.0f;
        float s2 = simd_sum(diff * diff);
        if (simd_lane == 0u && simd_id < 4u) tg_sq[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float var = (tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) / 128.0f;
        if (tid < 128u) {
            float normed = diff * rsqrt(var + args.idx_eps) * float(idx_kn_w[tid]) + float(idx_kn_b[tid]);
            idx_k_cache[ulong(pos) * 128ul + ulong(tid)] = bfloat(normed);
        }
    }
}

// -----------------------------------------------------------------------------
// P9. Batched LayerNorm FP32
//     Grid: (B, 1, 1), TG: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void nemochonk_layernorm_f32_batch(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LayerNormArgs& args [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_m[8];
    threadgroup float tg_v[8];
    uint num_sg = (tg_size + 31u) / 32u;

    device const float* xt = x + ulong(t) * ulong(args.dim);
    device float* ot = out + ulong(t) * ulong(args.dim);

    float local_sum = 0.0f;
    for (uint i = tid; i < args.dim; i += tg_size) local_sum += xt[i];
    float s1 = simd_sum(local_sum);
    if (simd_lane == 0u) tg_m[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint g = 0u; g < num_sg; ++g) total += tg_m[g];
    float mean = total / float(args.dim);

    float local_sq = 0.0f;
    for (uint i = tid; i < args.dim; i += tg_size) {
        float d = xt[i] - mean;
        local_sq += d * d;
    }
    float s2 = simd_sum(local_sq);
    if (simd_lane == 0u) tg_v[simd_id] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var_sum = 0.0f;
    for (uint g = 0u; g < num_sg; ++g) var_sum += tg_v[g];
    float inv_std = rsqrt(var_sum / float(args.dim) + args.eps);

    for (uint i = tid; i < args.dim; i += tg_size) {
        ot[i] = (xt[i] - mean) * inv_std * float(w[i]) + float(b[i]);
    }
}

// -----------------------------------------------------------------------------
// P10. Batched DSA Lightning Indexer Scoring (8x key reuse in registers!)
//      Grid: (ceil(seq_stride / 4), ceil(q_count / 8), 1), TG: (128, 1, 1)
// -----------------------------------------------------------------------------
struct DsaScoreBatchArgs {
    uint q_start;
    uint q_count;
    uint pos0;
    uint seq_stride;
    uint n_heads;
    uint dsa_topk;
    float weights_scale;
    uint _pad;
};

kernel void nemochonk_dsa_score_tokens_batch(
    device const float* idx_q [[buffer(0)]],        // [B, n_heads * 128]
    device const float* idx_w [[buffer(1)]],        // [B, n_heads]
    device const bfloat* idx_k_cache [[buffer(2)]], // [max_seq, 128]
    device float* scores_out [[buffer(3)]],         // [q_count, seq_stride]
    constant DsaScoreBatchArgs& args [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint k_pos = tgid.x * 4u + simd_id;
    if (k_pos >= args.seq_stride) return;

    device const bfloat4* k4 = (device const bfloat4*)(idx_k_cache + ulong(k_pos) * 128ul);
    float4 kv = float4(k4[simd_lane]);

    uint q_base = tgid.y * 8u;
    uint q_end = min(q_base + 8u, args.q_count);
    ulong q_tok_stride = ulong(args.n_heads) * 128ul;

    for (uint ql = q_base; ql < q_end; ++ql) {
        uint t = args.q_start + ql;
        uint p = args.pos0 + t;
        if (p + 1u <= args.dsa_topk || k_pos > p) continue;

        device const float* qt = idx_q + ulong(t) * q_tok_stride;
        device const float* wt = idx_w + ulong(t) * ulong(args.n_heads);
        float total = 0.0f;
        for (uint h = 0u; h < args.n_heads; ++h) {
            device const float4* q4 = (device const float4*)(qt + ulong(h) * 128ul);
            float4 qv = q4[simd_lane];
            float d = simd_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
            total += (wt[h] * args.weights_scale) * max(0.0f, d);
        }
        if (simd_lane == 0u) {
            scores_out[ulong(ql) * ulong(args.seq_stride) + ulong(k_pos)] = total;
        }
    }
}

// -----------------------------------------------------------------------------
// P11. Zero-Barrier SIMD-Group Batched Causal / Sparse MQA Attention
//      Each SIMD group (32 lanes x 8 elems = 256 head_dim) handles 1 (head, tok).
//      4 SIMD groups/TG -> Grid: (ceil(num_heads / 4), B, 1), TG: (128, 1, 1)
//      Seamlessly handles mixed chunks crossing the dsa_topk (2048) boundary!
// -----------------------------------------------------------------------------
struct MqaAttnBatchArgs {
    uint batch;
    uint pos0;
    uint num_heads;
    uint dsa_topk;
    uint has_indexer;
    float scale;
    uint _pad0;
    uint _pad1;
};

kernel void nemochonk_mqa_attn_prefill_batch(
    device const float* q_buf [[buffer(0)]],       // [B, num_heads, 256]
    device const bfloat* k_cache [[buffer(1)]],    // [max_seq, 256]
    device const bfloat* v_cache [[buffer(2)]],    // [max_seq, 256]
    device const int* topk_indices [[buffer(3)]],  // [B, dsa_topk]
    device float* out_buf [[buffer(4)]],           // [B, num_heads, 256]
    constant MqaAttnBatchArgs& args [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint head = tgid.x * 4u + simd_id;
    uint t = tgid.y;
    if (head >= args.num_heads || t >= args.batch) return;

    ulong q_off = (ulong(t) * ulong(args.num_heads) + ulong(head)) * 256ul;
    device const float4* q4 = (device const float4*)(q_buf + q_off);
    float4 qv0 = q4[simd_lane * 2u] * args.scale;
    float4 qv1 = q4[simd_lane * 2u + 1u] * args.scale;

    uint my_seq_len = args.pos0 + t + 1u;
    bool use_topk = (args.has_indexer != 0u) && (my_seq_len > args.dsa_topk);
    uint count = use_topk ? args.dsa_topk : my_seq_len;
    device const int* my_topk = topk_indices + ulong(t) * ulong(args.dsa_topk);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    bool first = true;

    for (uint i = 0u; i < count; ++i) {
        int raw_t = use_topk ? my_topk[i] : int(i);
        if (raw_t < 0) continue;
        device const bfloat4* k4 = (device const bfloat4*)(k_cache + ulong(raw_t) * 256ul);
        device const bfloat4* v4 = (device const bfloat4*)(v_cache + ulong(raw_t) * 256ul);
        float4 kv0 = float4(k4[simd_lane * 2u]);
        float4 kv1 = float4(k4[simd_lane * 2u + 1u]);
        float score = simd_sum(dot(qv0, kv0) + dot(qv1, kv1));

        float new_max = first ? score : max(m_max, score);
        float alpha = first ? 0.0f : exp(m_max - new_max);
        float p = exp(score - new_max);
        l_sum = l_sum * alpha + p;
        acc0 = fma(float4(p), float4(v4[simd_lane * 2u]), acc0 * alpha);
        acc1 = fma(float4(p), float4(v4[simd_lane * 2u + 1u]), acc1 * alpha);
        m_max = new_max;
        first = false;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float4* out4 = (device float4*)(out_buf + q_off);
    out4[simd_lane * 2u] = acc0 * inv_l;
    out4[simd_lane * 2u + 1u] = acc1 * inv_l;
}

// -----------------------------------------------------------------------------
// P12. Batched MoE Router Top-K Sigmoid
//      Grid: (B, 1, 1), TG: (512, 1, 1)
// -----------------------------------------------------------------------------
kernel void nemochonk_router_topk_sigmoid_batch(
    device const float* logits [[buffer(0)]],        // [B, num_experts]
    device const float* router_biases [[buffer(1)]], // [num_experts]
    device uint* topk_ids [[buffer(2)]],             // [B, top_k]
    device float* topk_weights [[buffer(3)]],        // [B, top_k]
    constant RouterTopkArgs& args [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float tg_keys[512];
    threadgroup float tg_scores[512];
    threadgroup float tg_best_val[16];
    threadgroup uint  tg_best_idx[16];

    device const float* lt = logits + ulong(t) * ulong(args.num_experts);
    device uint* out_ids = topk_ids + ulong(t) * ulong(args.top_k);
    device float* out_w = topk_weights + ulong(t) * ulong(args.top_k);

    float score = (tid < args.num_experts) ? fast_sigmoid(lt[tid]) : 0.0f;
    float key   = (tid < args.num_experts) ? (score + router_biases[tid]) : -1e30f;
    tg_scores[tid] = score;
    tg_keys[tid] = key;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_sum = 0.0f;
    for (uint k = 0u; k < args.top_k; ++k) {
        uint sg = tid / 32u;
        uint lane = tid % 32u;
        float v = tg_keys[tid];
        uint idx = tid;
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            tg_best_val[sg] = v;
            tg_best_idx[sg] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = tg_best_val[0];
            uint bi = tg_best_idx[0];
            for (uint s = 1u; s < 16u; ++s) {
                float cv = tg_best_val[s];
                uint ci = tg_best_idx[s];
                if (cv > bv || (cv == bv && ci < bi)) {
                    bv = cv;
                    bi = ci;
                }
            }
            out_ids[k] = bi;
            float sc = tg_scores[bi];
            out_w[k] = sc;
            w_sum += sc;
            tg_keys[bi] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u && w_sum > 0.0f) {
        float factor = args.routed_scale / w_sum;
        for (uint k = 0u; k < args.top_k; ++k) {
            out_w[k] *= factor;
        }
    }
}

// -----------------------------------------------------------------------------
// P13. GPU Expert Bucket + Compact Tile Worklist Builder (up to 512 experts)
//      Grid: (1, 1, 1), TG: (256, 1, 1)
// -----------------------------------------------------------------------------
struct MoeBucketArgs {
    uint batch;
    uint num_experts;
    uint top_k;
    uint tile_t;
};

kernel void nemochonk_moe_bucket_build(
    device const uint* top_ids [[buffer(0)]],   // [B * top_k]
    device uint* exp_counts [[buffer(1)]],      // [num_experts]
    device uint* exp_offsets [[buffer(2)]],     // [num_experts]
    device uint* bucket_tok [[buffer(3)]],      // [B * top_k]
    device uint* bucket_slot [[buffer(4)]],     // [B * top_k]
    device uint* tile_expert [[buffer(5)]],     // [max_tiles]
    device uint* tile_t0 [[buffer(6)]],         // [max_tiles]
    device uint* num_tiles [[buffer(7)]],       // [1]
    constant MoeBucketArgs& args [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < args.num_experts; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = args.batch * args.top_k;
    for (uint i = tid; i < total; i += 256u) {
        uint e = top_ids[i];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint nt = 0u;
        for (uint e = 0u; e < args.num_experts; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            exp_counts[e] = c;
            exp_offsets[e] = acc;
            acc += c;
            for (uint t0 = 0u; t0 < c; t0 += args.tile_t) {
                tile_expert[nt] = e;
                tile_t0[nt] = t0;
                nt++;
            }
        }
        num_tiles[0] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        uint e = top_ids[i];
        uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        bucket_tok[dst] = i / args.top_k;
        bucket_slot[dst] = i % args.top_k;
    }
}

// -----------------------------------------------------------------------------
// P14. Hardware-MMA Native OCP MXFP4 Expert-Bucketed MoE W1 + Clamped ReLU^2
//      Tile: BM=32 rows x BN=32 tokens x BK=64 (2 MXFP4 blocks of 32 cols!).
//      Software-pipelined prefetch + adaptive MMA for tile_n <= 8/16/24/32.
//      Writes FP16 moe_inter_bucket (clamped_relu2 is strictly in [0, 256]).
//      Grid: (ceil(N / 32), max_tiles, 1), TG: (128, 1, 1) -> 4 SIMD groups!
// -----------------------------------------------------------------------------
struct Mxfp4W1BucketArgs {
    uint n;
    uint k;
    float clamp_scale;
    uint tile_t; // 32
};

inline void unpack_mxfp4_u32_to_half4(uint packed, float sc, threadgroup half4* dst4) {
    dst4[0] = half4(
        FP4_E2M1_LUT[ packed        & 0xFu] * sc,
        FP4_E2M1_LUT[(packed >>  4) & 0xFu] * sc,
        FP4_E2M1_LUT[(packed >>  8) & 0xFu] * sc,
        FP4_E2M1_LUT[(packed >> 12) & 0xFu] * sc
    );
    dst4[1] = half4(
        FP4_E2M1_LUT[(packed >> 16) & 0xFu] * sc,
        FP4_E2M1_LUT[(packed >> 20) & 0xFu] * sc,
        FP4_E2M1_LUT[(packed >> 24) & 0xFu] * sc,
        FP4_E2M1_LUT[(packed >> 28) & 0xFu] * sc
    );
}

kernel void nemochonk_mxfp4_moe_w1_bucket(
    device const uchar* w1_weight [[buffer(0)]],
    device const uchar* w1_scale [[buffer(1)]],
    device const float* latent_in [[buffer(2)]],    // [B, K]
    device const uint* exp_counts [[buffer(3)]],
    device const uint* exp_offsets [[buffer(4)]],
    device const uint* bucket_tok [[buffer(5)]],
    device const uint* tile_expert [[buffer(6)]],
    device const uint* tile_t0 [[buffer(7)]],
    device const uint* num_tiles [[buffer(8)]],
    device half* moe_inter_bucket [[buffer(9)]],    // [B * top_k, N] FP16
    constant Mxfp4W1BucketArgs& args [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;

    uint row_base = tgid.x * 32u;
    if (row_base >= args.n) return;

    uint eid = tile_expert[tile_idx];
    uint t0 = tile_t0[tile_idx];
    uint off = exp_offsets[eid];
    uint count = exp_counts[eid];
    if (t0 >= count) return;
    uint tile_n = min(32u, count - t0);

    threadgroup half  s_w[32 * 64];  // 4 KB
    threadgroup half  s_x[32 * 64];  // 4 KB
    threadgroup float s_out[4 * 64]; // 1 KB
    threadgroup uint  s_tok[32];

    if (tid < tile_n) {
        s_tok[tid] = bucket_tok[off + t0 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r_loc = tid >> 2;   // 0..31
    uint k_qtr = tid & 3u;   // 0..3 (16 elems = 8 bytes = uint2, inside 1 MXFP4 block!)
    uint global_r = row_base + r_loc;
    bool r_valid = (global_r < args.n);
    bool t_valid = (r_loc < tile_n);
    uint my_tok = t_valid ? s_tok[r_loc] : 0u;

    uint k_half = args.k >> 1;
    uint k_blocks = args.k >> 5;
    uint num_groups = args.k >> 6; // K / 64 (each group = 2 MXFP4 blocks of 32)
    ulong w_row_off = (ulong(eid) * ulong(args.n) + ulong(global_r)) * ulong(k_half);
    ulong s_row_off = (ulong(eid) * ulong(args.n) + ulong(global_r)) * ulong(k_blocks);
    device const uchar* wp = r_valid ? (w1_weight + w_row_off) : w1_weight;
    device const uchar* sp = r_valid ? (w1_scale + s_row_off) : w1_scale;

    threadgroup half4* wd4 = (threadgroup half4*)(s_w + r_loc * 64u + k_qtr * 16u);
    threadgroup half4* xd4 = (threadgroup half4*)(s_x + r_loc * 64u + k_qtr * 16u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint blk_sub = k_qtr >> 1; // 0 or 1
    uint2 w2_cur = uint2(0u);
    uchar sc_cur = 0u;
    if (r_valid && num_groups > 0u) {
        w2_cur = *(device const uint2*)(wp + k_qtr * 8u);
        sc_cur = sp[blk_sub];
    }

    uint m_off = simd_id * 8u;
    for (uint g = 0u; g < num_groups; ++g) {
        if (r_valid) {
            float sc = e8m0_to_float(sc_cur);
            unpack_mxfp4_u32_to_half4(w2_cur.x, sc, wd4);
            unpack_mxfp4_u32_to_half4(w2_cur.y, sc, wd4 + 2);
        } else {
            wd4[0] = half4(0.0h); wd4[1] = half4(0.0h);
            wd4[2] = half4(0.0h); wd4[3] = half4(0.0h);
        }

        if (t_valid) {
            device const float4* xs = (device const float4*)(latent_in + ulong(my_tok) * ulong(args.k) + ulong(g * 64u + k_qtr * 16u));
            xd4[0] = half4(xs[0]); xd4[1] = half4(xs[1]);
            xd4[2] = half4(xs[2]); xd4[3] = half4(xs[3]);
        } else {
            xd4[0] = half4(0.0h); xd4[1] = half4(0.0h);
            xd4[2] = half4(0.0h); xd4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_valid && g + 1u < num_groups) {
            uint gn = g + 1u;
            w2_cur = *(device const uint2*)(wp + gn * 32u + k_qtr * 8u);
            sc_cur = sp[gn * 2u + blk_sub];
        }

        if (tile_n <= 8u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x + 0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            }
        } else if (tile_n <= 16u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0, mx1;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x + 0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x + 8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
        } else if (tile_n <= 24u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0, mx1, mx2;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x +  0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
            }
        } else {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0, mx1, mx2, mx3;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x +  0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + 24u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* so = s_out + simd_id * 64u;
    uint n_cols = (tile_n + 7u) >> 3;
    for (uint c = 0u; c < n_cols; ++c) {
        if (c == 0u)      simdgroup_store(acc0, so, 8u);
        else if (c == 1u) simdgroup_store(acc1, so, 8u);
        else if (c == 2u) simdgroup_store(acc2, so, 8u);
        else              simdgroup_store(acc3, so, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint n_off = c * 8u;
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            uint idx = simd_lane + p * 32u;
            uint i = idx >> 3;
            uint j = idx & 7u;
            uint rr = row_base + m_off + i;
            uint loc_n = n_off + j;
            if (rr < args.n && loc_n < tile_n) {
                moe_inter_bucket[ulong(off + t0 + loc_n) * ulong(args.n) + ulong(rr)] =
                    half(clamped_relu2(so[idx], args.clamp_scale));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// P15. Hardware-MMA Native OCP MXFP4 Expert-Bucketed MoE W2 -> Per-Slot Latent
//      Reads contiguous FP16 moe_inter_bucket, writes deterministic weighted
//      output to latent_slot_out[(tok * top_k + slot), N] (zero atomics!).
//      Grid: (ceil(N / 32), max_tiles, 1), TG: (128, 1, 1) -> 4 SIMD groups!
// -----------------------------------------------------------------------------
struct Mxfp4W2BucketArgs {
    uint n;
    uint k;
    uint top_k;
    uint tile_t; // 32
};

kernel void nemochonk_mxfp4_moe_w2_bucket(
    device const uchar* w2_weight [[buffer(0)]],
    device const uchar* w2_scale [[buffer(1)]],
    device const half* moe_inter_bucket [[buffer(2)]],  // [B * top_k, K] FP16
    device const uint* exp_counts [[buffer(3)]],
    device const uint* exp_offsets [[buffer(4)]],
    device const uint* bucket_tok [[buffer(5)]],
    device const uint* bucket_slot [[buffer(6)]],
    device const float* topk_weights [[buffer(7)]],     // [B, top_k]
    device const uint* tile_expert [[buffer(8)]],
    device const uint* tile_t0 [[buffer(9)]],
    device const uint* num_tiles [[buffer(10)]],
    device float* latent_slot_out [[buffer(11)]],       // [B * top_k, N]
    constant Mxfp4W2BucketArgs& args [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;

    uint row_base = tgid.x * 32u;
    if (row_base >= args.n) return;

    uint eid = tile_expert[tile_idx];
    uint t0 = tile_t0[tile_idx];
    uint off = exp_offsets[eid];
    uint count = exp_counts[eid];
    if (t0 >= count) return;
    uint tile_n = min(32u, count - t0);

    threadgroup half  s_w[32 * 64];  // 4 KB
    threadgroup half  s_x[32 * 64];  // 4 KB
    threadgroup float s_out[4 * 64]; // 1 KB
    threadgroup uint  s_dst_slot[32];
    threadgroup float s_rw[32];

    if (tid < tile_n) {
        uint tok = bucket_tok[off + t0 + tid];
        uint slot = bucket_slot[off + t0 + tid];
        uint flat_slot = tok * args.top_k + slot;
        s_dst_slot[tid] = flat_slot;
        s_rw[tid] = topk_weights[flat_slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r_loc = tid >> 2;   // 0..31
    uint k_qtr = tid & 3u;   // 0..3
    uint global_r = row_base + r_loc;
    bool r_valid = (global_r < args.n);
    bool t_valid = (r_loc < tile_n);

    uint k_half = args.k >> 1;
    uint k_blocks = args.k >> 5;
    uint num_groups = args.k >> 6;
    ulong w_row_off = (ulong(eid) * ulong(args.n) + ulong(global_r)) * ulong(k_half);
    ulong s_row_off = (ulong(eid) * ulong(args.n) + ulong(global_r)) * ulong(k_blocks);
    device const uchar* wp = r_valid ? (w2_weight + w_row_off) : w2_weight;
    device const uchar* sp = r_valid ? (w2_scale + s_row_off) : w2_scale;
    ulong my_inter_base = t_valid ? (ulong(off + t0 + r_loc) * ulong(args.k)) : 0ul;

    threadgroup half4* wd4 = (threadgroup half4*)(s_w + r_loc * 64u + k_qtr * 16u);
    threadgroup half4* xd4 = (threadgroup half4*)(s_x + r_loc * 64u + k_qtr * 16u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint blk_sub = k_qtr >> 1;
    uint2 w2_cur = uint2(0u);
    uchar sc_cur = 0u;
    if (r_valid && num_groups > 0u) {
        w2_cur = *(device const uint2*)(wp + k_qtr * 8u);
        sc_cur = sp[blk_sub];
    }

    uint m_off = simd_id * 8u;
    for (uint g = 0u; g < num_groups; ++g) {
        if (r_valid) {
            float sc = e8m0_to_float(sc_cur);
            unpack_mxfp4_u32_to_half4(w2_cur.x, sc, wd4);
            unpack_mxfp4_u32_to_half4(w2_cur.y, sc, wd4 + 2);
        } else {
            wd4[0] = half4(0.0h); wd4[1] = half4(0.0h);
            wd4[2] = half4(0.0h); wd4[3] = half4(0.0h);
        }

        if (t_valid) {
            device const half4* xs = (device const half4*)(moe_inter_bucket + my_inter_base + ulong(g * 64u + k_qtr * 16u));
            xd4[0] = xs[0]; xd4[1] = xs[1];
            xd4[2] = xs[2]; xd4[3] = xs[3];
        } else {
            xd4[0] = half4(0.0h); xd4[1] = half4(0.0h);
            xd4[2] = half4(0.0h); xd4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_valid && g + 1u < num_groups) {
            uint gn = g + 1u;
            w2_cur = *(device const uint2*)(wp + gn * 32u + k_qtr * 8u);
            sc_cur = sp[gn * 2u + blk_sub];
        }

        if (tile_n <= 8u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x + 0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            }
        } else if (tile_n <= 16u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0, mx1;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x + 0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x + 8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
        } else if (tile_n <= 24u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0, mx1, mx2;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x +  0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
            }
        } else {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mw, mx0, mx1, mx2, mx3;
                simdgroup_load(mw, s_w + m_off * 64u + kk, 64u);
                simdgroup_load(mx0, s_x +  0u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx1, s_x +  8u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx2, s_x + 16u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_load(mx3, s_x + 24u * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* so = s_out + simd_id * 64u;
    uint n_cols = (tile_n + 7u) >> 3;
    for (uint c = 0u; c < n_cols; ++c) {
        if (c == 0u)      simdgroup_store(acc0, so, 8u);
        else if (c == 1u) simdgroup_store(acc1, so, 8u);
        else if (c == 2u) simdgroup_store(acc2, so, 8u);
        else              simdgroup_store(acc3, so, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint n_off = c * 8u;
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            uint idx = simd_lane + p * 32u;
            uint i = idx >> 3;
            uint j = idx & 7u;
            uint rr = row_base + m_off + i;
            uint loc_n = n_off + j;
            if (rr < args.n && loc_n < tile_n) {
                latent_slot_out[ulong(s_dst_slot[loc_n]) * ulong(args.n) + ulong(rr)] =
                    s_rw[loc_n] * so[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// P16. Deterministic Top-K Slot Reduction + Fused Routed Latent RMSNorm
//      Sums slots 0..top_k-1 in exact order matching B=1 and applies routed_norm.
//      Grid: (B, 1, 1), TG: (256, 1, 1)
// -----------------------------------------------------------------------------
struct MoeReduceNormArgs {
    uint batch;
    uint dim;
    uint top_k;
    float eps;
};

kernel void nemochonk_moe_reduce_rmsnorm_batch(
    device const float* latent_slot_out [[buffer(0)]], // [B, top_k, dim]
    device const bfloat* norm_w [[buffer(1)]],         // [dim]
    device float* latent_out [[buffer(2)]],            // [B, dim]
    constant MoeReduceNormArgs& args [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (t >= args.batch) return;
    threadgroup float tg_sum[8];

    ulong tok_slot_base = ulong(t) * ulong(args.top_k) * ulong(args.dim);
    device float* out_t = latent_out + ulong(t) * ulong(args.dim);

    float local_sq = 0.0f;
    for (uint i = tid; i < args.dim; i += tg_size) {
        float acc = 0.0f;
        for (uint k = 0u; k < args.top_k; ++k) {
            acc += latent_slot_out[tok_slot_base + ulong(k) * ulong(args.dim) + ulong(i)];
        }
        out_t[i] = acc;
        local_sq += acc * acc;
    }

    float ssum = simd_sum(local_sq);
    if (simd_lane == 0u) tg_sum[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        uint num_sg = (tg_size + 31u) / 32u;
        for (uint g = 0u; g < num_sg; ++g) total += tg_sum[g];
        tg_sum[0] = rsqrt(total / float(args.dim) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sum[0];

    for (uint i = tid; i < args.dim; i += tg_size) {
        out_t[i] = out_t[i] * inv_rms * float(norm_w[i]);
    }
}
