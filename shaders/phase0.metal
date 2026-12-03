#include <metal_stdlib>
using namespace metal;

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

struct MatvecArgs {
    uint M;
    uint K;
};

struct RmsArgs {
    uint N;
    uint steps;
    float eps;
};

struct MoeArgs {
    uint H;
    uint I;
    uint num_experts; // 9 (8 routed + 1 shared)
    uint num_layers;  // 40
};

struct DeltaNetArgs {
    uint num_k_heads;
    uint num_v_heads;
    uint head_dim;
    uint ring_pos;
    float eps;
};

struct GridBarrier {
    atomic_uint count;
    atomic_uint epoch;
};

struct MoeLayerDesc {
    device const uint*   gate_w;
    device const bfloat* gate_s;
    device const bfloat* gate_b;
    device const uint*   up_w;
    device const bfloat* up_s;
    device const bfloat* up_b;
    device const uint*   down_w;
    device const bfloat* down_s;
    device const bfloat* down_b;
    device const uint*   top_ids;
    device const float*  top_weights;
    device const uchar*  gate_packed;
    device const uchar*  up_packed;
    device const uchar*  down_packed;
};

constant float4 INV_NIB_POW = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

// ============================================================================
// Device-Coherent Atomic Grid Barrier (Metal 4 Persistent Kernel)
// ============================================================================
inline void grid_barrier(
    device coherent(device) GridBarrier* bar,
    uint tid,
    uint num_tgs,
    thread uint& expected_epoch
) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint arrived = atomic_fetch_add_explicit(&bar->count, 1u, memory_order_relaxed) + 1u;
        if (arrived == num_tgs) {
            atomic_store_explicit(&bar->count, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&bar->epoch, expected_epoch, memory_order_relaxed);
        } else {
            while (atomic_load_explicit(&bar->epoch, memory_order_relaxed) < expected_epoch) {
            }
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    expected_epoch += 1u;
}

// ============================================================================
// 0. Unrolled Contiguous-Slice Raw Read Bandwidth Probe (True DRAM Ceiling)
// ============================================================================
kernel void raw_bw_probe(
    device const uint4* data [[buffer(0)]],
    device uint*        out  [[buffer(1)]],
    constant uint&      n4   [[buffer(2)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint num_tgs             [[threadgroups_per_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    const uint slice = (n4 + num_tgs - 1) / num_tgs;
    const uint start = tgid * slice;
    const uint end = min(start + slice, n4);

    uint4 a0 = uint4(0), a1 = uint4(0), a2 = uint4(0), a3 = uint4(0);
    uint i = start + tid;
    const uint stride = 256;
    const uint end4 = (end > stride * 3) ? (end - stride * 3) : 0;
    for (; i < end4; i += stride * 4) {
        a0 ^= data[i];
        a1 ^= data[i + stride];
        a2 ^= data[i + stride * 2];
        a3 ^= data[i + stride * 3];
    }
    for (; i < end; i += stride) {
        a0 ^= data[i];
    }
    uint4 acc = (a0 ^ a1) ^ (a2 ^ a3);
    uint s = simd_sum(acc.x ^ acc.y ^ acc.z ^ acc.w);
    if (lane == 0 && tgid < 64 && tid < 32) {
        out[tgid] = s;
    }
}

// Shiftless Q4 unpack: 1 shift + 8 masks per 8 weights; xs0/xs1 pre-scaled by INV_NIB_POW!
inline float acc_word_prescaled(uint word, float4 xs0, float4 xs1) {
    ushort lo = ushort(word);
    ushort hi = ushort(word >> 16);
    float4 q0 = float4(lo & 0x000Fu, lo & 0x00F0u, lo & 0x0F00u, lo & 0xF000u);
    float4 q1 = float4(hi & 0x000Fu, hi & 0x00F0u, hi & 0x0F00u, hi & 0xF000u);
    return dot(q0, xs0) + dot(q1, xs1);
}

// ============================================================================
// 1A. Q4 Affine Matvec — MLX 3-Buffer Layout, Pre-Scaled x + Group Sums
//     x_scaled: [K] float (x[i] * INV_NIB_POW[i & 3]), x_gsum: [K/64] float
//     Grid: (M / 16, 1, 1), TG: (128, 1, 1) -> zero TG memory, ~28 regs!
// ============================================================================
kernel void q4_matvec_mlx_fast(
    device const uint*   w        [[buffer(0)]],
    device const bfloat* scales   [[buffer(1)]],
    device const bfloat* biases   [[buffer(2)]],
    device const float*  x_scaled [[buffer(3)]],
    device const float*  x_gsum   [[buffer(4)]],
    device float*        y        [[buffer(5)]],
    constant MatvecArgs& args     [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid * 4 + sg) * 4;
    if (row0 >= args.M) return;

    const uint K = args.K;
    const uint num_groups = K >> 6;
    const uint words_per_row = K >> 3;

    device const uint* rw0 = w + (ulong)row0 * words_per_row;
    device const uint* rw1 = rw0 + words_per_row;
    device const uint* rw2 = rw0 + 2 * words_per_row;
    device const uint* rw3 = rw0 + 3 * words_per_row;

    device const bfloat* rs0 = scales + (ulong)row0 * num_groups;
    device const bfloat* rb0 = biases + (ulong)row0 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = lane; g < num_groups; g += 32) {
        const uint base = g * 64;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll
        for (uint half_idx = 0; half_idx < 2; ++half_idx) {
            uint off = g * 8 + half_idx * 4;
            uint4 w0 = *(device const uint4*)(rw0 + off);
            uint4 w1 = *(device const uint4*)(rw1 + off);
            uint4 w2 = *(device const uint4*)(rw2 + off);
            uint4 w3 = *(device const uint4*)(rw3 + off);

            device const float4* xp = (device const float4*)(x_scaled + base + half_idx * 32);

            float4 xa = xp[0], xb = xp[1];
            d0 += acc_word_prescaled(w0.x, xa, xb); d1 += acc_word_prescaled(w1.x, xa, xb);
            d2 += acc_word_prescaled(w2.x, xa, xb); d3 += acc_word_prescaled(w3.x, xa, xb);

            xa = xp[2]; xb = xp[3];
            d0 += acc_word_prescaled(w0.y, xa, xb); d1 += acc_word_prescaled(w1.y, xa, xb);
            d2 += acc_word_prescaled(w2.y, xa, xb); d3 += acc_word_prescaled(w3.y, xa, xb);

            xa = xp[4]; xb = xp[5];
            d0 += acc_word_prescaled(w0.z, xa, xb); d1 += acc_word_prescaled(w1.z, xa, xb);
            d2 += acc_word_prescaled(w2.z, xa, xb); d3 += acc_word_prescaled(w3.z, xa, xb);

            xa = xp[6]; xb = xp[7];
            d0 += acc_word_prescaled(w0.w, xa, xb); d1 += acc_word_prescaled(w1.w, xa, xb);
            d2 += acc_word_prescaled(w2.w, xa, xb); d3 += acc_word_prescaled(w3.w, xa, xb);
        }

        float sum_x = x_gsum[g];
        acc0 += fma(float(rs0[g]), d0, float(rb0[g]) * sum_x);
        acc1 += fma(float(rs0[num_groups + g]), d1, float(rb0[num_groups + g]) * sum_x);
        acc2 += fma(float(rs0[2 * num_groups + g]), d2, float(rb0[2 * num_groups + g]) * sum_x);
        acc3 += fma(float(rs0[3 * num_groups + g]), d3, float(rb0[3 * num_groups + g]) * sum_x);
    }

    float r0 = simd_sum(acc0);
    float r1 = simd_sum(acc1);
    float r2 = simd_sum(acc2);
    float r3 = simd_sum(acc3);
    if (lane == 0) {
        y[row0] = r0;
        y[row0 + 1] = r1;
        y[row0 + 2] = r2;
        y[row0 + 3] = r3;
    }
}

// ============================================================================
// 1B. Q4 Affine Matvec — Packed 1-Buffer 128B Row, Pre-Scaled x + Group Sums
// ============================================================================
kernel void q4_matvec_packed_fast(
    device const uchar*  packed   [[buffer(0)]],
    device const float*  x_scaled [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        y        [[buffer(3)]],
    constant MatvecArgs& args     [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid * 4 + sg) * 4;
    if (row0 >= args.M) return;

    const uint K = args.K;
    const uint num_groups = K >> 6;
    const uint sb_bytes = num_groups * 4;
    const uint row_bytes = sb_bytes + (K >> 1);

    device const uchar* p0 = packed + (ulong)row0 * row_bytes;
    device const uchar* p1 = p0 + row_bytes;
    device const uchar* p2 = p0 + 2 * row_bytes;
    device const uchar* p3 = p0 + 3 * row_bytes;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = lane; g < num_groups; g += 32) {
        const uint base = g * 64;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll
        for (uint half_idx = 0; half_idx < 2; ++half_idx) {
            uint off = sb_bytes + g * 32 + half_idx * 16;
            uint4 w0 = *(device const uint4*)(p0 + off);
            uint4 w1 = *(device const uint4*)(p1 + off);
            uint4 w2 = *(device const uint4*)(p2 + off);
            uint4 w3 = *(device const uint4*)(p3 + off);

            device const float4* xp = (device const float4*)(x_scaled + base + half_idx * 32);

            float4 xa = xp[0], xb = xp[1];
            d0 += acc_word_prescaled(w0.x, xa, xb); d1 += acc_word_prescaled(w1.x, xa, xb);
            d2 += acc_word_prescaled(w2.x, xa, xb); d3 += acc_word_prescaled(w3.x, xa, xb);

            xa = xp[2]; xb = xp[3];
            d0 += acc_word_prescaled(w0.y, xa, xb); d1 += acc_word_prescaled(w1.y, xa, xb);
            d2 += acc_word_prescaled(w2.y, xa, xb); d3 += acc_word_prescaled(w3.y, xa, xb);

            xa = xp[4]; xb = xp[5];
            d0 += acc_word_prescaled(w0.z, xa, xb); d1 += acc_word_prescaled(w1.z, xa, xb);
            d2 += acc_word_prescaled(w2.z, xa, xb); d3 += acc_word_prescaled(w3.z, xa, xb);

            xa = xp[6]; xb = xp[7];
            d0 += acc_word_prescaled(w0.w, xa, xb); d1 += acc_word_prescaled(w1.w, xa, xb);
            d2 += acc_word_prescaled(w2.w, xa, xb); d3 += acc_word_prescaled(w3.w, xa, xb);
        }

        float sum_x = x_gsum[g];
        bfloat2 sb0 = ((device const bfloat2*)p0)[g];
        bfloat2 sb1 = ((device const bfloat2*)p1)[g];
        bfloat2 sb2 = ((device const bfloat2*)p2)[g];
        bfloat2 sb3 = ((device const bfloat2*)p3)[g];
        acc0 += fma(float(sb0.x), d0, float(sb0.y) * sum_x);
        acc1 += fma(float(sb1.x), d1, float(sb1.y) * sum_x);
        acc2 += fma(float(sb2.x), d2, float(sb2.y) * sum_x);
        acc3 += fma(float(sb3.x), d3, float(sb3.y) * sum_x);
    }

    float r0 = simd_sum(acc0);
    float r1 = simd_sum(acc1);
    float r2 = simd_sum(acc2);
    float r3 = simd_sum(acc3);
    if (lane == 0) {
        y[row0] = r0;
        y[row0 + 1] = r1;
        y[row0 + 2] = r2;
        y[row0 + 3] = r3;
    }
}

// ============================================================================
// 1C. Speculative Batch=4 Q4 Matrix-Matrix (4 rows x 4 tokens per SIMD, 0 TG SRAM)
//     Best Apple9 configuration: reuses x across 4 rows (4x less L1 traffic),
//     loads 1 token at a time (low register pressure, full occupancy).
//     Grid: (M / 16, 1, 1), TG: (128, 1, 1) -> 4 SGs x 4 rows = 16 rows/TG.
// ============================================================================
kernel void q4_mat4_packed_fast(
    device const uchar*  packed   [[buffer(0)]],
    device const float*  x_scaled [[buffer(1)]],
    device const float*  x_gsum   [[buffer(2)]],
    device float*        y        [[buffer(3)]],
    constant MatvecArgs& args     [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid * 4 + sg) * 4;
    if (row0 >= args.M) return;

    const uint K = args.K;
    const uint num_groups = K >> 6;
    const uint sb_bytes = num_groups * 4;
    const uint row_bytes = sb_bytes + (K >> 1);

    device const uchar* p0 = packed + (ulong)row0 * row_bytes;
    device const uchar* p1 = p0 + row_bytes;
    device const uchar* p2 = p0 + 2 * row_bytes;
    device const uchar* p3 = p0 + 3 * row_bytes;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    for (uint g = lane; g < num_groups; g += 32) {
        const uint base = g * 64;
        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
        float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;

        #pragma unroll
        for (uint half_idx = 0; half_idx < 2; ++half_idx) {
            uint off = sb_bytes + g * 32 + half_idx * 16;
            uint4 w0 = *(device const uint4*)(p0 + off);
            uint4 w1 = *(device const uint4*)(p1 + off);
            uint4 w2 = *(device const uint4*)(p2 + off);
            uint4 w3 = *(device const uint4*)(p3 + off);

            uint ws0[4] = { w0.x, w0.y, w0.z, w0.w };
            uint ws1[4] = { w1.x, w1.y, w1.z, w1.w };
            uint ws2[4] = { w2.x, w2.y, w2.z, w2.w };
            uint ws3[4] = { w3.x, w3.y, w3.z, w3.w };

            device const float4* xp0 = (device const float4*)(x_scaled + 0 * K + base + half_idx * 32);
            device const float4* xp1 = (device const float4*)(x_scaled + 1 * K + base + half_idx * 32);
            device const float4* xp2 = (device const float4*)(x_scaled + 2 * K + base + half_idx * 32);
            device const float4* xp3 = (device const float4*)(x_scaled + 3 * K + base + half_idx * 32);

            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                float4 xa = xp0[j * 2], xb = xp0[j * 2 + 1];
                d00 += acc_word_prescaled(ws0[j], xa, xb);
                d10 += acc_word_prescaled(ws1[j], xa, xb);
                d20 += acc_word_prescaled(ws2[j], xa, xb);
                d30 += acc_word_prescaled(ws3[j], xa, xb);

                xa = xp1[j * 2]; xb = xp1[j * 2 + 1];
                d01 += acc_word_prescaled(ws0[j], xa, xb);
                d11 += acc_word_prescaled(ws1[j], xa, xb);
                d21 += acc_word_prescaled(ws2[j], xa, xb);
                d31 += acc_word_prescaled(ws3[j], xa, xb);

                xa = xp2[j * 2]; xb = xp2[j * 2 + 1];
                d02 += acc_word_prescaled(ws0[j], xa, xb);
                d12 += acc_word_prescaled(ws1[j], xa, xb);
                d22 += acc_word_prescaled(ws2[j], xa, xb);
                d32 += acc_word_prescaled(ws3[j], xa, xb);

                xa = xp3[j * 2]; xb = xp3[j * 2 + 1];
                d03 += acc_word_prescaled(ws0[j], xa, xb);
                d13 += acc_word_prescaled(ws1[j], xa, xb);
                d23 += acc_word_prescaled(ws2[j], xa, xb);
                d33 += acc_word_prescaled(ws3[j], xa, xb);
            }
        }

        float gs0 = x_gsum[0 * num_groups + g], gs1 = x_gsum[1 * num_groups + g];
        float gs2 = x_gsum[2 * num_groups + g], gs3 = x_gsum[3 * num_groups + g];

        bfloat2 sb0 = ((device const bfloat2*)p0)[g];
        float sc0 = float(sb0.x), bi0 = float(sb0.y);
        a00 += fma(sc0, d00, bi0 * gs0); a01 += fma(sc0, d01, bi0 * gs1);
        a02 += fma(sc0, d02, bi0 * gs2); a03 += fma(sc0, d03, bi0 * gs3);

        bfloat2 sb1 = ((device const bfloat2*)p1)[g];
        float sc1 = float(sb1.x), bi1 = float(sb1.y);
        a10 += fma(sc1, d10, bi1 * gs0); a11 += fma(sc1, d11, bi1 * gs1);
        a12 += fma(sc1, d12, bi1 * gs2); a13 += fma(sc1, d13, bi1 * gs3);

        bfloat2 sb2 = ((device const bfloat2*)p2)[g];
        float sc2 = float(sb2.x), bi2 = float(sb2.y);
        a20 += fma(sc2, d20, bi2 * gs0); a21 += fma(sc2, d21, bi2 * gs1);
        a22 += fma(sc2, d22, bi2 * gs2); a23 += fma(sc2, d23, bi2 * gs3);

        bfloat2 sb3 = ((device const bfloat2*)p3)[g];
        float sc3 = float(sb3.x), bi3 = float(sb3.y);
        a30 += fma(sc3, d30, bi3 * gs0); a31 += fma(sc3, d31, bi3 * gs1);
        a32 += fma(sc3, d32, bi3 * gs2); a33 += fma(sc3, d33, bi3 * gs3);
    }

    float r00 = simd_sum(a00), r01 = simd_sum(a01), r02 = simd_sum(a02), r03 = simd_sum(a03);
    float r10 = simd_sum(a10), r11 = simd_sum(a11), r12 = simd_sum(a12), r13 = simd_sum(a13);
    float r20 = simd_sum(a20), r21 = simd_sum(a21), r22 = simd_sum(a22), r23 = simd_sum(a23);
    float r30 = simd_sum(a30), r31 = simd_sum(a31), r32 = simd_sum(a32), r33 = simd_sum(a33);

    if (lane == 0) {
        y[0 * args.M + row0] = r00; y[0 * args.M + row0 + 1] = r10; y[0 * args.M + row0 + 2] = r20; y[0 * args.M + row0 + 3] = r30;
        y[1 * args.M + row0] = r01; y[1 * args.M + row0 + 1] = r11; y[1 * args.M + row0 + 2] = r21; y[1 * args.M + row0 + 3] = r31;
        y[2 * args.M + row0] = r02; y[2 * args.M + row0 + 1] = r12; y[2 * args.M + row0 + 2] = r22; y[2 * args.M + row0 + 3] = r32;
        y[3 * args.M + row0] = r03; y[3 * args.M + row0 + 1] = r13; y[3 * args.M + row0 + 2] = r23; y[3 * args.M + row0 + 3] = r33;
    }
}

// ============================================================================
// 3C. Non-Persistent High-Occupancy Packed MoE (9 Experts, Zero TG Memory!)
//     Compare against Persistent MoE to isolate occupancy vs barrier tradeoff!
//     Stage A: 4 rows/SIMD -> Grid (9*512 / 16 = 288 TGs, 128 threads/TG)
//     Stage B: 4 rows/SIMD, uint4 (16B/lane!) -> Grid (2048 / 16 = 128 TGs, 128 threads/TG)
// ============================================================================
kernel void moe9_packed_gate_up(
    device const uchar*  gate_packed [[buffer(0)]],
    device const uchar*  up_packed   [[buffer(1)]],
    device const float*  x_scaled    [[buffer(2)]],
    device const float*  x_gsum      [[buffer(3)]],
    device const uint*   top_ids     [[buffer(4)]],
    device float*        inter_s     [[buffer(5)]], // pre-scaled inter [9 * 512]
    constant MoeArgs&    args        [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid.x * 4 + sg) * 2;
    const uint k_slot = tgid.y;
    if (row0 >= args.I || k_slot >= args.num_experts) return;

    const uint H = args.H;
    const uint eid = top_ids[k_slot];
    const uint h_sb_bytes = (H >> 6) * 4;
    const uint h_row_bytes = h_sb_bytes + (H >> 1);
    const ulong erow0 = (ulong)eid * (ulong)args.I + (ulong)row0;

    device const uchar* gp0 = gate_packed + erow0 * h_row_bytes;
    device const uchar* gp1 = gp0 + h_row_bytes;
    device const uchar* up0 = up_packed + erow0 * h_row_bytes;
    device const uchar* up1 = up0 + h_row_bytes;

    const uint g = lane;
    const uint base = g * 64;
    float gd0 = 0.0f, gd1 = 0.0f, ud0 = 0.0f, ud1 = 0.0f;

    #pragma unroll
    for (uint half_idx = 0; half_idx < 2; ++half_idx) {
        uint off = h_sb_bytes + g * 32 + half_idx * 16;
        uint4 gw0 = *(device const uint4*)(gp0 + off);
        uint4 uw0 = *(device const uint4*)(up0 + off);
        uint4 gw1 = *(device const uint4*)(gp1 + off);
        uint4 uw1 = *(device const uint4*)(up1 + off);

        device const float4* xp = (device const float4*)(x_scaled + base + half_idx * 32);
        float4 xa = xp[0], xb = xp[1];
        gd0 += acc_word_prescaled(gw0.x, xa, xb); ud0 += acc_word_prescaled(uw0.x, xa, xb);
        gd1 += acc_word_prescaled(gw1.x, xa, xb); ud1 += acc_word_prescaled(uw1.x, xa, xb);

        xa = xp[2]; xb = xp[3];
        gd0 += acc_word_prescaled(gw0.y, xa, xb); ud0 += acc_word_prescaled(uw0.y, xa, xb);
        gd1 += acc_word_prescaled(gw1.y, xa, xb); ud1 += acc_word_prescaled(uw1.y, xa, xb);

        xa = xp[4]; xb = xp[5];
        gd0 += acc_word_prescaled(gw0.z, xa, xb); ud0 += acc_word_prescaled(uw0.z, xa, xb);
        gd1 += acc_word_prescaled(gw1.z, xa, xb); ud1 += acc_word_prescaled(uw1.z, xa, xb);

        xa = xp[6]; xb = xp[7];
        gd0 += acc_word_prescaled(gw0.w, xa, xb); ud0 += acc_word_prescaled(uw0.w, xa, xb);
        gd1 += acc_word_prescaled(gw1.w, xa, xb); ud1 += acc_word_prescaled(uw1.w, xa, xb);
    }

    float sum_x = x_gsum[g];
    bfloat2 gsb0 = ((device const bfloat2*)gp0)[g];
    bfloat2 usb0 = ((device const bfloat2*)up0)[g];
    bfloat2 gsb1 = ((device const bfloat2*)gp1)[g];
    bfloat2 usb1 = ((device const bfloat2*)up1)[g];

    float g0 = simd_sum(fma(float(gsb0.x), gd0, float(gsb0.y) * sum_x));
    float u0 = simd_sum(fma(float(usb0.x), ud0, float(usb0.y) * sum_x));
    float g1 = simd_sum(fma(float(gsb1.x), gd1, float(gsb1.y) * sum_x));
    float u1 = simd_sum(fma(float(usb1.x), ud1, float(usb1.y) * sum_x));
    if (lane == 0) {
        const uint out_idx = k_slot * args.I + row0;
        inter_s[out_idx]     = silu_f(g0) * u0;
        inter_s[out_idx + 1] = silu_f(g1) * u1;
    }
}

kernel void moe9_packed_down_accum(
    device const uchar*  down_packed [[buffer(0)]],
    device const float*  inter       [[buffer(1)]],
    device const uint*   top_ids     [[buffer(2)]],
    device const float*  top_weights [[buffer(3)]],
    device float*        out         [[buffer(4)]],
    constant MoeArgs&    args        [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    // 2 half-warps of 16 lanes each! Each half-warp reads full uint4 (16B/lane!) for 2 rows -> 4 rows/SIMD!
    // For I=512: 8 groups x 2 lanes/group = 16 lanes! Each lane owns 32 weights = 4 uint32s = 1 uint4!
    const uint half_warp = lane >> 4;        // 0 or 1
    const uint hlane = lane & 15u;           // 0..15
    const uint g_dn = hlane >> 1;            // 0..7
    const uint half_g = hlane & 1u;          // 0 or 1 (32 weights = 1 uint4!)
    const uint x_off = g_dn * 64 + half_g * 32;

    const uint row0 = (tgid * 4 + sg) * 4 + half_warp * 2;
    if (row0 >= args.H) return;

    const uint i_sb_bytes = (args.I >> 6) * 4;
    const uint i_row_bytes = i_sb_bytes + (args.I >> 1);

    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint k = 0; k < args.num_experts; ++k) {
        const uint eid = top_ids[k];
        const float kw = top_weights[k];
        const ulong erow0 = (ulong)eid * (ulong)args.H + (ulong)row0;
        device const uchar* dp0 = down_packed + erow0 * i_row_bytes;
        device const uchar* dp1 = dp0 + i_row_bytes;

        uint off = i_sb_bytes + g_dn * 32 + half_g * 16;
        uint4 w0 = *(device const uint4*)(dp0 + off);
        uint4 w1 = *(device const uint4*)(dp1 + off);

        device const float4* xp = (device const float4*)(inter + k * args.I + x_off);
        float4 xa0 = xp[0], xb0 = xp[1], xa1 = xp[2], xb1 = xp[3];
        float4 xa2 = xp[4], xb2 = xp[5], xa3 = xp[6], xb3 = xp[7];

        float4 s4 = ((xa0 + xb0) + (xa1 + xb1)) + ((xa2 + xb2) + (xa3 + xb3));
        float sum_x = (s4.x + s4.y) + (s4.z + s4.w);

        float d0 = acc_word_prescaled(w0.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                 + acc_word_prescaled(w0.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                 + acc_word_prescaled(w0.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                 + acc_word_prescaled(w0.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);
        float d1 = acc_word_prescaled(w1.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                 + acc_word_prescaled(w1.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                 + acc_word_prescaled(w1.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                 + acc_word_prescaled(w1.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);

        bfloat2 sb0 = ((device const bfloat2*)dp0)[g_dn];
        bfloat2 sb1 = ((device const bfloat2*)dp1)[g_dn];
        acc0 += kw * fma(float(sb0.x), d0, float(sb0.y) * sum_x);
        acc1 += kw * fma(float(sb1.x), d1, float(sb1.y) * sum_x);
    }

    // 16-lane half-warp butterfly reduction via simd_shuffle_xor (8, 4, 2, 1)
    acc0 += simd_shuffle_xor(acc0, 8); acc1 += simd_shuffle_xor(acc1, 8);
    acc0 += simd_shuffle_xor(acc0, 4); acc1 += simd_shuffle_xor(acc1, 4);
    acc0 += simd_shuffle_xor(acc0, 2); acc1 += simd_shuffle_xor(acc1, 2);
    acc0 += simd_shuffle_xor(acc0, 1); acc1 += simd_shuffle_xor(acc1, 1);

    if (hlane == 0) {
        out[row0]     = acc0;
        out[row0 + 1] = acc1;
    }
}

// ============================================================================
// 2A. Dispatch Tax Baseline (Single-step tiny RMSNorm)
// ============================================================================
kernel void tiny_rmsnorm(
    device const float*  x    [[buffer(0)]],
    device const bfloat* w    [[buffer(1)]],
    device float*        out  [[buffer(2)]],
    constant RmsArgs&    args [[buffer(3)]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    float local_sq = 0.0f;
    for (uint i = tid; i < args.N; i += 256) {
        float v = x[i];
        local_sq = fma(v, v, local_sq);
    }
    float sg_sum = simd_sum(local_sq);
    if (lane == 0) sg_sums[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (tid < 8) ? sg_sums[tid] : 0.0f;
    if (sg == 0) {
        total_sq = simd_sum(total_sq);
        if (lane == 0) sg_sums[0] = rsqrt(total_sq / float(args.N) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint i = tid; i < args.N; i += 256) {
        out[i] = x[i] * inv_rms * float(w[i]);
    }
}

// ============================================================================
// 2B. Persistent Metal 4 Grid-Barrier Benchmark (60 resident TGs x N steps)
// ============================================================================
kernel void persistent_rmsnorm_chain(
    device coherent(device) float*       buf_a [[buffer(0)]],
    device coherent(device) float*       buf_b [[buffer(1)]],
    device const bfloat*                 w     [[buffer(2)]],
    device coherent(device) GridBarrier* bar   [[buffer(3)]],
    constant RmsArgs&                    args  [[buffer(4)]],
    uint tgid                                  [[threadgroup_position_in_grid]],
    uint num_tgs                               [[threadgroups_per_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint sg                                    [[simdgroup_index_in_threadgroup]],
    uint lane                                  [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    uint expected_epoch = 1u;

    for (uint step = 0; step < args.steps; ++step) {
        device coherent(device) float* src = (step & 1u) == 0u ? buf_a : buf_b;
        device coherent(device) float* dst = (step & 1u) == 0u ? buf_b : buf_a;

        float local_sq = 0.0f;
        for (uint i = tid; i < args.N; i += 256) {
            float v = src[i];
            local_sq = fma(v, v, local_sq);
        }
        float sg_sum = simd_sum(local_sq);
        if (lane == 0) sg_sums[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
            if (lane == 0) sg_sums[0] = rsqrt(tot / float(args.N) + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sums[0];

        const uint global_tid = tgid * 256 + tid;
        const uint total_threads = num_tgs * 256;
        for (uint i = global_tid; i < args.N; i += total_threads) {
            dst[i] = src[i] * inv_rms * float(w[i]);
        }

        grid_barrier(bar, tid, num_tgs, expected_epoch);
    }
}

// ============================================================================
// 3A. Persistent 40-Layer MoE (9 Experts) — MLX 3-Buffer, 120 TGs x 384 threads
//     Exact 2.000 TGs/core on 60-core M3 Ultra = 24 SGs/core!
//     Per-TG balanced slicing: Stage A = 38..39 rows/TG (1.5% max imbalance),
//     Stage B = 17..18 rows/TG <= 24 half-warps/TG (1.0 row max/half-warp!).
// ============================================================================
kernel void persistent_moe_40layers_mlx(
    device const MoeLayerDesc*           layers [[buffer(0)]],
    device coherent(device) float*       x_a    [[buffer(1)]],
    device coherent(device) float*       x_b    [[buffer(2)]],
    device coherent(device) half*        inter  [[buffer(3)]], // [9 * 512] half (9 KB)
    device coherent(device) GridBarrier* bar    [[buffer(4)]],
    constant MoeArgs&                    args   [[buffer(5)]],
    uint tgid                                   [[threadgroup_position_in_grid]],
    uint num_tgs                                [[threadgroups_per_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint sg                                     [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]]
) {
    threadgroup float s_buf[2304];   // Stage A: x_scaled[2048] (8 KB). Stage B: half inter_s[4608] (9 KB)!
    threadgroup float s_gsum[32];    // Stage A: 32 group sums.

    const uint H = args.H;           // 2048
    const uint I = args.I;           // 512
    const uint E_ACT = args.num_experts; // 9
    const uint SGS_PER_TG = 8;       // 256 threads/TG -> 100% resident at 2.0 TGs/core!
    const uint HWS_PER_TG = 16;

    const uint half_warp = lane >> 4;
    const uint hlane = lane & 15u;
    const uint local_hw = sg * 2 + half_warp; // 0..23

    const uint h_groups = H >> 6;    // 32
    const uint h_words = H >> 3;     // 256
    const uint i_groups = I >> 6;    // 8
    const uint i_words = I >> 3;     // 64

    const uint total_gu_rows = E_ACT * I; // 4608
    const uint gu_start = (tgid * total_gu_rows) / num_tgs;
    const uint gu_end   = ((tgid + 1) * total_gu_rows) / num_tgs;
    const uint dn_start = (tgid * H) / num_tgs;
    const uint dn_end   = ((tgid + 1) * H) / num_tgs;

    uint expected_epoch = 1u;

    for (uint layer = 0; layer < args.num_layers; ++layer) {
        device const MoeLayerDesc& L = layers[layer];
        device coherent(device) float* x_in  = (layer & 1u) == 0u ? x_a : x_b;
        device coherent(device) float* x_out = (layer & 1u) == 0u ? x_b : x_a;

        // First 256 threads cooperatively load x_in[2048] (32 groups x 8 threads/group)
        if (tid < 256) {
            const uint g = tid >> 3;          // 0..31
            const uint sub = tid & 7u;        // 0..7
            const uint off = g * 64 + sub * 8;
            device const coherent(device) float4* xp = (device const coherent(device) float4*)(x_in + off);
            float4 v0 = xp[0], v1 = xp[1];
            float4 s4 = v0 + v1;
            float part = (s4.x + s4.y) + (s4.z + s4.w);
            part += simd_shuffle_xor(part, 1);
            part += simd_shuffle_xor(part, 2);
            part += simd_shuffle_xor(part, 4);
            if (sub == 0) s_gsum[g] = part;

            threadgroup float4* dst = (threadgroup float4*)(s_buf + off);
            dst[0] = v0 * INV_NIB_POW;
            dst[1] = v1 * INV_NIB_POW;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g = lane;
        const uint base = g * 64;
        const float sum_x = s_gsum[g];
        threadgroup const float4* xp_a = (threadgroup const float4*)(s_buf + base);
        threadgroup const float4* xp_b = (threadgroup const float4*)(s_buf + base + 32);

        for (uint row_flat = gu_start + sg; row_flat < gu_end; row_flat += SGS_PER_TG) {
            const uint k_slot = row_flat / I;
            const uint row = row_flat - k_slot * I;
            const uint eid = L.top_ids[k_slot];
            const ulong erow = (ulong)eid * (ulong)I + (ulong)row;

            uint4 gw0 = *(device const uint4*)(L.gate_w + erow * h_words + g * 8);
            uint4 uw0 = *(device const uint4*)(L.up_w   + erow * h_words + g * 8);
            uint4 gw1 = *(device const uint4*)(L.gate_w + erow * h_words + g * 8 + 4);
            uint4 uw1 = *(device const uint4*)(L.up_w   + erow * h_words + g * 8 + 4);

            float gd = acc_word_prescaled(gw0.x, xp_a[0], xp_a[1])
                     + acc_word_prescaled(gw0.y, xp_a[2], xp_a[3])
                     + acc_word_prescaled(gw0.z, xp_a[4], xp_a[5])
                     + acc_word_prescaled(gw0.w, xp_a[6], xp_a[7])
                     + acc_word_prescaled(gw1.x, xp_b[0], xp_b[1])
                     + acc_word_prescaled(gw1.y, xp_b[2], xp_b[3])
                     + acc_word_prescaled(gw1.z, xp_b[4], xp_b[5])
                     + acc_word_prescaled(gw1.w, xp_b[6], xp_b[7]);

            float ud = acc_word_prescaled(uw0.x, xp_a[0], xp_a[1])
                     + acc_word_prescaled(uw0.y, xp_a[2], xp_a[3])
                     + acc_word_prescaled(uw0.z, xp_a[4], xp_a[5])
                     + acc_word_prescaled(uw0.w, xp_a[6], xp_a[7])
                     + acc_word_prescaled(uw1.x, xp_b[0], xp_b[1])
                     + acc_word_prescaled(uw1.y, xp_b[2], xp_b[3])
                     + acc_word_prescaled(uw1.z, xp_b[4], xp_b[5])
                     + acc_word_prescaled(uw1.w, xp_b[6], xp_b[7]);

            float g0 = simd_sum(fma(float(L.gate_s[erow * h_groups + g]), gd, float(L.gate_b[erow * h_groups + g]) * sum_x));
            float u0 = simd_sum(fma(float(L.up_s[erow * h_groups + g]),   ud, float(L.up_b[erow * h_groups + g])   * sum_x));
            if (lane == 0) {
                inter[row_flat] = half(silu_f(g0) * u0);
            }
        }

        grid_barrier(bar, tid, num_tgs, expected_epoch);

        threadgroup half* inter_s = (threadgroup half*)s_buf;
        {
            // 1152 half4s / 384 threads = 3.000 exact loads/thread!
            const uint total_h4 = (E_ACT * I) >> 2;
            device const coherent(device) half4* src = (device const coherent(device) half4*)inter;
            threadgroup half4* dst = (threadgroup half4*)inter_s;
            for (uint i = tid; i < total_h4; i += 256) {
                dst[i] = src[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g_dn = hlane >> 1;      // 0..7
        const uint half_g = hlane & 1u;    // 0 or 1 (32 weights = 1 uint4!)
        const uint x_off = g_dn * 64 + half_g * 32;

        for (uint row = dn_start + local_hw; row < dn_end; row += HWS_PER_TG) {
            float acc = 0.0f;
            for (uint k = 0; k < E_ACT; ++k) {
                const uint eid = L.top_ids[k];
                const float kw = L.top_weights[k];
                const ulong erow = (ulong)eid * (ulong)H + (ulong)row;

                uint4 w = *(device const uint4*)(L.down_w + erow * i_words + g_dn * 8 + half_g * 4);
                threadgroup const half4* xp = (threadgroup const half4*)(inter_s + k * I + x_off);
                float4 xa0 = float4(xp[0]), xb0 = float4(xp[1]), xa1 = float4(xp[2]), xb1 = float4(xp[3]);
                float4 xa2 = float4(xp[4]), xb2 = float4(xp[5]), xa3 = float4(xp[6]), xb3 = float4(xp[7]);
                float4 s4 = ((xa0 + xb0) + (xa1 + xb1)) + ((xa2 + xb2) + (xa3 + xb3));
                float sum_x32 = (s4.x + s4.y) + (s4.z + s4.w);

                float d = acc_word_prescaled(w.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                        + acc_word_prescaled(w.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                        + acc_word_prescaled(w.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                        + acc_word_prescaled(w.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);

                acc += kw * fma(float(L.down_s[erow * i_groups + g_dn]), d, float(L.down_b[erow * i_groups + g_dn]) * sum_x32);
            }
            acc += simd_shuffle_xor(acc, 8);
            acc += simd_shuffle_xor(acc, 4);
            acc += simd_shuffle_xor(acc, 2);
            acc += simd_shuffle_xor(acc, 1);
            if (hlane == 0) {
                x_out[row] = acc;
            }
        }

        if (layer + 1 < args.num_layers) {
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }
    }
}

// ============================================================================
// 3B. Persistent 40-Layer MoE (9 Experts) — Packed 1-Buffer, 120 TGs x 384 threads
// ============================================================================
kernel void persistent_moe_40layers_packed(
    device const MoeLayerDesc*           layers [[buffer(0)]],
    device coherent(device) float*       x_a    [[buffer(1)]],
    device coherent(device) float*       x_b    [[buffer(2)]],
    device coherent(device) half*        inter  [[buffer(3)]],
    device coherent(device) GridBarrier* bar    [[buffer(4)]],
    constant MoeArgs&                    args   [[buffer(5)]],
    uint tgid                                   [[threadgroup_position_in_grid]],
    uint num_tgs                                [[threadgroups_per_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint sg                                     [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]]
) {
    threadgroup float s_buf[2304];
    threadgroup float s_gsum[32];

    const uint H = args.H;
    const uint I = args.I;
    const uint E_ACT = args.num_experts;
    const uint SGS_PER_TG = 8;
    const uint HWS_PER_TG = 16;

    const uint half_warp = lane >> 4;
    const uint hlane = lane & 15u;
    const uint local_hw = sg * 2 + half_warp;

    const uint h_sb_bytes = (H >> 6) * 4;
    const uint h_row_bytes = h_sb_bytes + (H >> 1);
    const uint i_sb_bytes = (I >> 6) * 4;
    const uint i_row_bytes = i_sb_bytes + (I >> 1);

    const uint total_gu_rows = E_ACT * I;
    const uint gu_start = (tgid * total_gu_rows) / num_tgs;
    const uint gu_end   = ((tgid + 1) * total_gu_rows) / num_tgs;
    const uint dn_start = (tgid * H) / num_tgs;
    const uint dn_end   = ((tgid + 1) * H) / num_tgs;

    uint expected_epoch = 1u;

    for (uint layer = 0; layer < args.num_layers; ++layer) {
        device const MoeLayerDesc& L = layers[layer];
        device coherent(device) float* x_in  = (layer & 1u) == 0u ? x_a : x_b;
        device coherent(device) float* x_out = (layer & 1u) == 0u ? x_b : x_a;

        if (tid < 256) {
            const uint g = tid >> 3;
            const uint sub = tid & 7u;
            const uint off = g * 64 + sub * 8;
            device const coherent(device) float4* xp = (device const coherent(device) float4*)(x_in + off);
            float4 v0 = xp[0], v1 = xp[1];
            float4 s4 = v0 + v1;
            float part = (s4.x + s4.y) + (s4.z + s4.w);
            part += simd_shuffle_xor(part, 1);
            part += simd_shuffle_xor(part, 2);
            part += simd_shuffle_xor(part, 4);
            if (sub == 0) s_gsum[g] = part;

            threadgroup float4* dst = (threadgroup float4*)(s_buf + off);
            dst[0] = v0 * INV_NIB_POW;
            dst[1] = v1 * INV_NIB_POW;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g = lane;
        const uint base = g * 64;
        const float sum_x = s_gsum[g];
        threadgroup const float4* xp_a = (threadgroup const float4*)(s_buf + base);
        threadgroup const float4* xp_b = (threadgroup const float4*)(s_buf + base + 32);

        for (uint row_flat = gu_start + sg; row_flat < gu_end; row_flat += SGS_PER_TG) {
            const uint k_slot = row_flat / I;
            const uint row = row_flat - k_slot * I;
            const uint eid = L.top_ids[k_slot];
            const ulong erow = (ulong)eid * (ulong)I + (ulong)row;

            device const uchar* gp = L.gate_packed + erow * h_row_bytes;
            device const uchar* up = L.up_packed   + erow * h_row_bytes;

            uint4 gw0 = *(device const uint4*)(gp + h_sb_bytes + g * 32);
            uint4 uw0 = *(device const uint4*)(up + h_sb_bytes + g * 32);
            uint4 gw1 = *(device const uint4*)(gp + h_sb_bytes + g * 32 + 16);
            uint4 uw1 = *(device const uint4*)(up + h_sb_bytes + g * 32 + 16);

            float gd = acc_word_prescaled(gw0.x, xp_a[0], xp_a[1])
                     + acc_word_prescaled(gw0.y, xp_a[2], xp_a[3])
                     + acc_word_prescaled(gw0.z, xp_a[4], xp_a[5])
                     + acc_word_prescaled(gw0.w, xp_a[6], xp_a[7])
                     + acc_word_prescaled(gw1.x, xp_b[0], xp_b[1])
                     + acc_word_prescaled(gw1.y, xp_b[2], xp_b[3])
                     + acc_word_prescaled(gw1.z, xp_b[4], xp_b[5])
                     + acc_word_prescaled(gw1.w, xp_b[6], xp_b[7]);

            float ud = acc_word_prescaled(uw0.x, xp_a[0], xp_a[1])
                     + acc_word_prescaled(uw0.y, xp_a[2], xp_a[3])
                     + acc_word_prescaled(uw0.z, xp_a[4], xp_a[5])
                     + acc_word_prescaled(uw0.w, xp_a[6], xp_a[7])
                     + acc_word_prescaled(uw1.x, xp_b[0], xp_b[1])
                     + acc_word_prescaled(uw1.y, xp_b[2], xp_b[3])
                     + acc_word_prescaled(uw1.z, xp_b[4], xp_b[5])
                     + acc_word_prescaled(uw1.w, xp_b[6], xp_b[7]);

            bfloat2 gsb = ((device const bfloat2*)gp)[g];
            bfloat2 usb = ((device const bfloat2*)up)[g];
            float g0 = simd_sum(fma(float(gsb.x), gd, float(gsb.y) * sum_x));
            float u0 = simd_sum(fma(float(usb.x), ud, float(usb.y) * sum_x));
            if (lane == 0) {
                inter[row_flat] = half(silu_f(g0) * u0);
            }
        }

        grid_barrier(bar, tid, num_tgs, expected_epoch);

        threadgroup half* inter_s = (threadgroup half*)s_buf;
        {
            const uint total_h4 = (E_ACT * I) >> 2;
            device const coherent(device) half4* src = (device const coherent(device) half4*)inter;
            threadgroup half4* dst = (threadgroup half4*)inter_s;
            for (uint i = tid; i < total_h4; i += 256) {
                dst[i] = src[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g_dn = hlane >> 1;
        const uint half_g = hlane & 1u;
        const uint x_off = g_dn * 64 + half_g * 32;

        for (uint row = dn_start + local_hw; row < dn_end; row += HWS_PER_TG) {
            float acc = 0.0f;
            for (uint k = 0; k < E_ACT; ++k) {
                const uint eid = L.top_ids[k];
                const float kw = L.top_weights[k];
                const ulong erow = (ulong)eid * (ulong)H + (ulong)row;
                device const uchar* dp = L.down_packed + erow * i_row_bytes;

                uint4 w = *(device const uint4*)(dp + i_sb_bytes + g_dn * 32 + half_g * 16);
                threadgroup const half4* xp = (threadgroup const half4*)(inter_s + k * I + x_off);
                float4 xa0 = float4(xp[0]), xb0 = float4(xp[1]), xa1 = float4(xp[2]), xb1 = float4(xp[3]);
                float4 xa2 = float4(xp[4]), xb2 = float4(xp[5]), xa3 = float4(xp[6]), xb3 = float4(xp[7]);
                float4 s4 = ((xa0 + xb0) + (xa1 + xb1)) + ((xa2 + xb2) + (xa3 + xb3));
                float sum_x32 = (s4.x + s4.y) + (s4.z + s4.w);

                float d = acc_word_prescaled(w.x, xa0 * INV_NIB_POW, xb0 * INV_NIB_POW)
                        + acc_word_prescaled(w.y, xa1 * INV_NIB_POW, xb1 * INV_NIB_POW)
                        + acc_word_prescaled(w.z, xa2 * INV_NIB_POW, xb2 * INV_NIB_POW)
                        + acc_word_prescaled(w.w, xa3 * INV_NIB_POW, xb3 * INV_NIB_POW);

                bfloat2 sb = ((device const bfloat2*)dp)[g_dn];
                acc += kw * fma(float(sb.x), d, float(sb.y) * sum_x32);
            }
            acc += simd_shuffle_xor(acc, 8);
            acc += simd_shuffle_xor(acc, 4);
            acc += simd_shuffle_xor(acc, 2);
            acc += simd_shuffle_xor(acc, 1);
            if (hlane == 0) {
                x_out[row] = acc;
            }
        }

        if (layer + 1 < args.num_layers) {
            grid_barrier(bar, tid, num_tgs, expected_epoch);
        }
    }
}

// ============================================================================
// 4. Fused Gated DeltaNet Single-Token Recurrence + Gated Output Norm
// ============================================================================
kernel void fused_deltanet_step(
    device const float*  qkv        [[buffer(0)]],
    device const float*  z          [[buffer(1)]],
    device const float*  a_in       [[buffer(2)]],
    device const float*  b_in       [[buffer(3)]],
    device const bfloat* conv_w     [[buffer(4)]],
    device float*        conv_state [[buffer(5)]],
    device const bfloat* a_log      [[buffer(6)]],
    device const bfloat* dt_bias    [[buffer(7)]],
    device float*        state      [[buffer(8)]],
    device const bfloat* norm_w     [[buffer(9)]],
    device float*        out        [[buffer(10)]],
    constant DeltaNetArgs& args     [[buffer(11)]],
    uint hv                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float q_s[128];
    threadgroup float k_s[128];
    threadgroup float norm_scratch[8];
    threadgroup float red_buf[8][32];
    threadgroup float head_out[128];

    const uint hk = hv >> 1;
    const uint D = 128;

    const uint s0 = args.ring_pos & 3u;
    const uint s1 = (args.ring_pos + 1u) & 3u;
    const uint s2 = (args.ring_pos + 2u) & 3u;
    const uint s_write = (args.ring_pos + 3u) & 3u;

    if (tid < 128) {
        const uint q_idx = hk * D + tid;
        const uint k_idx = 2048 + hk * D + tid;
        const uint v_idx = 4096 + hv * D + tid;

        device float* q_hist = conv_state + q_idx * 4;
        device const bfloat* qw = conv_w + q_idx * 4;
        float q_new = qkv[q_idx];
        float q_act = silu_f(fma(q_hist[s0], float(qw[0]),
                             fma(q_hist[s1], float(qw[1]),
                             fma(q_hist[s2], float(qw[2]), q_new * float(qw[3])))));

        device float* k_hist = conv_state + k_idx * 4;
        device const bfloat* kw = conv_w + k_idx * 4;
        float k_new = qkv[k_idx];
        float k_act = silu_f(fma(k_hist[s0], float(kw[0]),
                             fma(k_hist[s1], float(kw[1]),
                             fma(k_hist[s2], float(kw[2]), k_new * float(kw[3])))));

        device float* v_hist = conv_state + v_idx * 4;
        device const bfloat* vw = conv_w + v_idx * 4;
        float v_new = qkv[v_idx];
        float v_act = silu_f(fma(v_hist[s0], float(vw[0]),
                             fma(v_hist[s1], float(vw[1]),
                             fma(v_hist[s2], float(vw[2]), v_new * float(vw[3])))));

        if ((hv & 1u) == 0u) {
            q_hist[s_write] = q_new;
            k_hist[s_write] = k_new;
        }
        v_hist[s_write] = v_new;

        q_s[tid] = q_act;
        k_s[tid] = k_act;
        head_out[tid] = v_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4) {
        float qv = q_s[tid];
        float kv = k_s[tid];
        float qsq = simd_sum(qv * qv);
        float ksq = simd_sum(kv * kv);
        if (lane == 0) {
            norm_scratch[sg] = qsq;
            norm_scratch[sg + 4] = ksq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tq = norm_scratch[0] + norm_scratch[1] + norm_scratch[2] + norm_scratch[3];
        float tk = norm_scratch[4] + norm_scratch[5] + norm_scratch[6] + norm_scratch[7];
        norm_scratch[0] = rsqrt(tq + 1e-6f) * rsqrt(float(D));
        norm_scratch[1] = rsqrt(tk + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        q_s[tid] *= norm_scratch[0];
        k_s[tid] *= norm_scratch[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = exp(-exp(float(a_log[hv])) * softplus_f(a_in[hv] + float(dt_bias[hv])));
    float beta = 1.0f / (1.0f + exp(-b_in[hv]));

    const uint rb = sg;
    const uint c_local = lane;
    const uint r_base = rb * 16;

    for (uint pass = 0; pass < 4; ++pass) {
        const uint c = pass * 32 + c_local;
        device float* S_base = state + (ulong)hv * (128 * 128) + (ulong)r_base * 128 + (ulong)c;

        float s_reg[16];
        float kv_part = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            float sv = S_base[i * 128] * g;
            s_reg[i] = sv;
            kv_part = fma(sv, k_s[r_base + i], kv_part);
        }
        red_buf[rb][c_local] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = (red_buf[0][c_local] + red_buf[1][c_local])
                     + (red_buf[2][c_local] + red_buf[3][c_local])
                     + (red_buf[4][c_local] + red_buf[5][c_local])
                     + (red_buf[6][c_local] + red_buf[7][c_local]);
        float v_val = head_out[c];
        float delta = (v_val - kv_mem) * beta;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float o_part = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            float s_new = fma(k_s[r_base + i], delta, s_reg[i]);
            S_base[i * 128] = s_new;
            o_part = fma(s_new, q_s[r_base + i], o_part);
        }
        red_buf[rb][c_local] = o_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            head_out[c] = (red_buf[0][c_local] + red_buf[1][c_local])
                        + (red_buf[2][c_local] + red_buf[3][c_local])
                        + (red_buf[4][c_local] + red_buf[5][c_local])
                        + (red_buf[6][c_local] + red_buf[7][c_local]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < 4) {
        float ov = head_out[tid];
        float sg_sq = simd_sum(ov * ov);
        if (lane == 0) norm_scratch[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = norm_scratch[0] + norm_scratch[1] + norm_scratch[2] + norm_scratch[3];
        norm_scratch[0] = rsqrt(tot / 128.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128) {
        const uint idx = hv * D + tid;
        out[idx] = head_out[tid] * norm_scratch[0] * float(norm_w[tid]) * silu_f(z[idx]);
    }
}
