#include <metal_stdlib>
using namespace metal;

// ============================================================================
// GPU Load-Time Weight Packing Shaders (Shared Safetensors -> StorageModePrivate)
//   - Zero size overhead (36 B/group Q4, 68 B/group Q8)
//   - Contiguous 1-buffer per tensor: [bfloat2(scale, bias) * G][uint4 weight words]
//   - Interleaved [gate_row, up_row] for MoE (1 pointer, 1 page per (eid, row)!)
//   - Fused 257-row Q8 router (rows 0..255 routed + row 256 shared_expert_gate)
// ============================================================================

struct PackQ4Args {
    uint total_rows;
    uint k;
};

kernel void pack_q4_rows(
    device const uint*   w    [[buffer(0)]],
    device const bfloat* s    [[buffer(1)]],
    device const bfloat* b    [[buffer(2)]],
    device uchar*        dst  [[buffer(3)]],
    constant PackQ4Args& args [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint num_groups = args.k >> 6;
    const uint words_per_row = args.k >> 3;
    const uint vec4_per_row = words_per_row >> 2;
    const uint sb_bytes = num_groups * 4u;
    const uint row_bytes = num_groups * 36u;

    device uchar* dst_row = dst + (ulong)row * row_bytes;
    device bfloat2* dst_sb = (device bfloat2*)dst_row;
    const ulong sb_base = (ulong)row * num_groups;
    for (uint g = lane; g < num_groups; g += 32u) {
        dst_sb[g] = bfloat2(s[sb_base + g], b[sb_base + g]);
    }

    device const uint4* src_w = (device const uint4*)(w + (ulong)row * words_per_row);
    device uint4* dst_w = (device uint4*)(dst_row + sb_bytes);
    for (uint j = lane; j < vec4_per_row; j += 32u) {
        dst_w[j] = src_w[j];
    }
}

kernel void pack_q4_gate_up_rows(
    device const uint*   gw   [[buffer(0)]],
    device const bfloat* gs   [[buffer(1)]],
    device const bfloat* gb   [[buffer(2)]],
    device const uint*   uw   [[buffer(3)]],
    device const bfloat* us   [[buffer(4)]],
    device const bfloat* ub   [[buffer(5)]],
    device uchar*        dst  [[buffer(6)]],
    constant PackQ4Args& args [[buffer(7)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint num_groups = args.k >> 6;
    const uint words_per_row = args.k >> 3;
    const uint vec4_per_row = words_per_row >> 2;
    const uint sb_bytes = num_groups * 4u;
    const uint half_row_bytes = num_groups * 36u;

    device uchar* dst_g = dst + (ulong)row * (half_row_bytes * 2u);
    device uchar* dst_u = dst_g + half_row_bytes;

    device bfloat2* dg_sb = (device bfloat2*)dst_g;
    device bfloat2* du_sb = (device bfloat2*)dst_u;
    const ulong sb_base = (ulong)row * num_groups;
    for (uint g = lane; g < num_groups; g += 32u) {
        dg_sb[g] = bfloat2(gs[sb_base + g], gb[sb_base + g]);
        du_sb[g] = bfloat2(us[sb_base + g], ub[sb_base + g]);
    }

    device const uint4* src_gw = (device const uint4*)(gw + (ulong)row * words_per_row);
    device const uint4* src_uw = (device const uint4*)(uw + (ulong)row * words_per_row);
    device uint4* dg_w = (device uint4*)(dst_g + sb_bytes);
    device uint4* du_w = (device uint4*)(dst_u + sb_bytes);
    for (uint j = lane; j < vec4_per_row; j += 32u) {
        dg_w[j] = src_gw[j];
        du_w[j] = src_uw[j];
    }
}

kernel void pack_q8_router_rows(
    device const uchar*  gw   [[buffer(0)]],
    device const bfloat* gs   [[buffer(1)]],
    device const bfloat* gb   [[buffer(2)]],
    device const uchar*  shw  [[buffer(3)]],
    device const bfloat* shs  [[buffer(4)]],
    device const bfloat* shb  [[buffer(5)]],
    device uchar*        dst  [[buffer(6)]],
    constant PackQ4Args& args [[buffer(7)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint num_groups = args.k >> 6;
    const uint sb_bytes = num_groups * 4u;
    const uint row_bytes = sb_bytes + args.k;
    const uint vec4_per_row = args.k >> 4;
    const bool is_sh = (row == args.total_rows - 1u);

    device uchar* dst_row = dst + (ulong)row * row_bytes;
    device bfloat2* dst_sb = (device bfloat2*)dst_row;
    for (uint g = lane; g < num_groups; g += 32u) {
        if (is_sh) {
            dst_sb[g] = bfloat2(shs[g], shb[g]);
        } else {
            dst_sb[g] = bfloat2(gs[(ulong)row * num_groups + g], gb[(ulong)row * num_groups + g]);
        }
    }

    device const uint4* src_w = is_sh
        ? (device const uint4*)shw
        : (device const uint4*)(gw + (ulong)row * args.k);
    device uint4* dst_w = (device uint4*)(dst_row + sb_bytes);
    for (uint j = lane; j < vec4_per_row; j += 32u) {
        dst_w[j] = src_w[j];
    }
}

kernel void pack_q4_router_rows(
    device const uint*   gw   [[buffer(0)]],
    device const bfloat* gs   [[buffer(1)]],
    device const bfloat* gb   [[buffer(2)]],
    device const uint*   shw  [[buffer(3)]],
    device const bfloat* shs  [[buffer(4)]],
    device const bfloat* shb  [[buffer(5)]],
    device uchar*        dst  [[buffer(6)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= 257u) return;

    const bool is_sh = (row == 256u);
    device uchar* dst_row = dst + (ulong)row * 1152u; // 128 B sb + 1024 B q4 weights (K=2048)
    device bfloat2* dst_sb = (device bfloat2*)dst_row;
    if (is_sh) {
        dst_sb[lane] = bfloat2(shs[lane], shb[lane]);
    } else {
        dst_sb[lane] = bfloat2(gs[row * 32u + lane], gb[row * 32u + lane]);
    }

    device const uint4* src_w = is_sh
        ? (device const uint4*)shw
        : (device const uint4*)(gw + (ulong)row * 256u);
    device uint4* dst_w = (device uint4*)(dst_row + 128u);
    dst_w[lane] = src_w[lane];
    dst_w[32u + lane] = src_w[32u + lane];
}

kernel void copy_raw_u32(
    device const uint* src   [[buffer(0)]],
    device uint*       dst   [[buffer(1)]],
    constant uint&     count [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = src[gid];
    }
}

// ============================================================================
// Opt-in Load-Time Q4 -> Q3 Re-Quantization for MoE Switch Weights (group_size=64)
//   Layout per row (28 B/group = 22.2% smaller than 36 B/group Q4!):
//     [bfloat2(scale, bias) * G]         (4*G bytes)
//     [uint4 w_lo2 * G]                  (16*G bytes: 16 x 2-bit values per uint)
//     [uint2 w_hi1 * G]                  (8*G bytes:  32 x 1-bit values per uint)
// ============================================================================
inline void requant_group_q4_to_q3(
    uint4 wa, uint4 wb, float s4, float b4,
    thread bfloat2& out_sb, thread uint4& out_lo2, thread uint2& out_hi1
) {
    uint ws[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
    float vmin = INFINITY;
    float vmax = -INFINITY;
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        uint w = ws[j];
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {
            float v = fma(float((w >> (n * 4u)) & 0xFu), s4, b4);
            vmin = min(vmin, v);
            vmax = max(vmax, v);
        }
    }
    float s3_raw = (vmax - vmin) / 7.0f;
    out_sb = bfloat2(bfloat(s3_raw), bfloat(vmin));
    float s3 = float(out_sb.x);
    float b3 = float(out_sb.y);
    float inv_s3 = (s3 > 1e-12f) ? (1.0f / s3) : 0.0f;

    uint lo[4] = { 0u, 0u, 0u, 0u };
    uint hi[2] = { 0u, 0u };
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        uint w = ws[j];
        uint qtr = j >> 1;
        uint half_idx = j >> 2;
        uint lo_base = (j & 1u) * 16u;
        uint hi_base = (j & 3u) * 8u;
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {
            float v = fma(float((w >> (n * 4u)) & 0xFu), s4, b4);
            uint q = (uint)clamp(rint((v - b3) * inv_s3), 0.0f, 7.0f);
            lo[qtr] |= (q & 3u) << (lo_base + n * 2u);
            hi[half_idx] |= ((q >> 2) & 1u) << (hi_base + n);
        }
    }
    out_lo2 = uint4(lo[0], lo[1], lo[2], lo[3]);
    out_hi1 = uint2(hi[0], hi[1]);
}

kernel void pack_q4_to_q3_rows(
    device const uint*   w    [[buffer(0)]],
    device const bfloat* s    [[buffer(1)]],
    device const bfloat* b    [[buffer(2)]],
    device uchar*        dst  [[buffer(3)]],
    constant PackQ4Args& args [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint G = args.k >> 6;
    const uint words_per_row = args.k >> 3;
    const uint row_bytes = G * 28u;

    device uchar* dst_row = dst + (ulong)row * row_bytes;
    device bfloat2* dst_sb = (device bfloat2*)dst_row;
    device uint4* dst_lo = (device uint4*)(dst_row + G * 4u);
    device uint2* dst_hi = (device uint2*)(dst_row + G * 20u);

    const ulong sb_base = (ulong)row * G;
    const ulong w_base = (ulong)row * words_per_row;
    for (uint g = lane; g < G; g += 32u) {
        uint4 wa = *(device const uint4*)(w + w_base + g * 8u);
        uint4 wb = *(device const uint4*)(w + w_base + g * 8u + 4u);
        bfloat2 sb3; uint4 lo2; uint2 hi1;
        requant_group_q4_to_q3(wa, wb, float(s[sb_base + g]), float(b[sb_base + g]), sb3, lo2, hi1);
        dst_sb[g] = sb3;
        dst_lo[g] = lo2;
        dst_hi[g] = hi1;
    }
}

kernel void pack_q4_to_q3_gate_up_rows(
    device const uint*   gw   [[buffer(0)]],
    device const bfloat* gs   [[buffer(1)]],
    device const bfloat* gb   [[buffer(2)]],
    device const uint*   uw   [[buffer(3)]],
    device const bfloat* us   [[buffer(4)]],
    device const bfloat* ub   [[buffer(5)]],
    device uchar*        dst  [[buffer(6)]],
    constant PackQ4Args& args [[buffer(7)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint G = args.k >> 6;
    const uint words_per_row = args.k >> 3;
    const uint half_row_bytes = G * 28u;

    device uchar* dst_g = dst + (ulong)row * (half_row_bytes * 2u);
    device uchar* dst_u = dst_g + half_row_bytes;

    device bfloat2* dg_sb = (device bfloat2*)dst_g;
    device uint4* dg_lo = (device uint4*)(dst_g + G * 4u);
    device uint2* dg_hi = (device uint2*)(dst_g + G * 20u);

    device bfloat2* du_sb = (device bfloat2*)dst_u;
    device uint4* du_lo = (device uint4*)(dst_u + G * 4u);
    device uint2* du_hi = (device uint2*)(dst_u + G * 20u);

    const ulong sb_base = (ulong)row * G;
    const ulong w_base = (ulong)row * words_per_row;
    for (uint g = lane; g < G; g += 32u) {
        uint4 gwa = *(device const uint4*)(gw + w_base + g * 8u);
        uint4 gwb = *(device const uint4*)(gw + w_base + g * 8u + 4u);
        bfloat2 gsb; uint4 glo; uint2 ghi;
        requant_group_q4_to_q3(gwa, gwb, float(gs[sb_base + g]), float(gb[sb_base + g]), gsb, glo, ghi);
        dg_sb[g] = gsb; dg_lo[g] = glo; dg_hi[g] = ghi;

        uint4 uwa = *(device const uint4*)(uw + w_base + g * 8u);
        uint4 uwb = *(device const uint4*)(uw + w_base + g * 8u + 4u);
        bfloat2 usb; uint4 ulo; uint2 uhi;
        requant_group_q4_to_q3(uwa, uwb, float(us[sb_base + g]), float(ub[sb_base + g]), usb, ulo, uhi);
        du_sb[g] = usb; du_lo[g] = ulo; du_hi[g] = uhi;
    }
}

// ============================================================================
// Native 8-Bit (Q8: 68 B/group) and 5-Bit (Q5: 44 B/group) GPU Weight Packers
// ============================================================================
kernel void pack_q8_rows(
    device const uint*   w    [[buffer(0)]],
    device const bfloat* s    [[buffer(1)]],
    device const bfloat* b    [[buffer(2)]],
    device uchar*        dst  [[buffer(3)]],
    constant PackQ4Args& args [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint num_groups = args.k >> 6;
    const uint words_per_row = args.k >> 2;
    const uint vec4_per_row = words_per_row >> 2;
    const uint sb_bytes = num_groups * 4u;
    const uint row_bytes = num_groups * 68u;

    device uchar* dst_row = dst + (ulong)row * row_bytes;
    device bfloat2* dst_sb = (device bfloat2*)dst_row;
    const ulong sb_base = (ulong)row * num_groups;
    for (uint g = lane; g < num_groups; g += 32u) {
        dst_sb[g] = bfloat2(s[sb_base + g], b[sb_base + g]);
    }

    device const uint4* src_w = (device const uint4*)(w + (ulong)row * words_per_row);
    device uint4* dst_w = (device uint4*)(dst_row + sb_bytes);
    for (uint j = lane; j < vec4_per_row; j += 32u) {
        dst_w[j] = src_w[j];
    }
}

kernel void pack_q8_gate_up_rows(
    device const uint*   gw   [[buffer(0)]],
    device const bfloat* gs   [[buffer(1)]],
    device const bfloat* gb   [[buffer(2)]],
    device const uint*   uw   [[buffer(3)]],
    device const bfloat* us   [[buffer(4)]],
    device const bfloat* ub   [[buffer(5)]],
    device uchar*        dst  [[buffer(6)]],
    constant PackQ4Args& args [[buffer(7)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint num_groups = args.k >> 6;
    const uint words_per_row = args.k >> 2;
    const uint vec4_per_row = words_per_row >> 2;
    const uint sb_bytes = num_groups * 4u;
    const uint half_row_bytes = num_groups * 68u;

    device uchar* dst_g = dst + (ulong)row * (half_row_bytes * 2u);
    device uchar* dst_u = dst_g + half_row_bytes;

    device bfloat2* dg_sb = (device bfloat2*)dst_g;
    device bfloat2* du_sb = (device bfloat2*)dst_u;
    const ulong sb_base = (ulong)row * num_groups;
    for (uint g = lane; g < num_groups; g += 32u) {
        dg_sb[g] = bfloat2(gs[sb_base + g], gb[sb_base + g]);
        du_sb[g] = bfloat2(us[sb_base + g], ub[sb_base + g]);
    }

    device const uint4* src_gw = (device const uint4*)(gw + (ulong)row * words_per_row);
    device const uint4* src_uw = (device const uint4*)(uw + (ulong)row * words_per_row);
    device uint4* dg_w = (device uint4*)(dst_g + sb_bytes);
    device uint4* du_w = (device uint4*)(dst_u + sb_bytes);
    for (uint j = lane; j < vec4_per_row; j += 32u) {
        dg_w[j] = src_gw[j];
        du_w[j] = src_uw[j];
    }
}

// Native 5-bit affine packer (MLX 5-bit group_size=64 -> 10 uint32s = 40 B + 4 B bfloat2 = 44 B/group!)
kernel void pack_q5_rows(
    device const uint*   w    [[buffer(0)]],
    device const bfloat* s    [[buffer(1)]],
    device const bfloat* b    [[buffer(2)]],
    device uchar*        dst  [[buffer(3)]],
    constant PackQ4Args& args [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint num_groups = args.k >> 6;
    const uint words_per_row = num_groups * 10u; // 64 * 5 / 32 = 10 uint32 per group
    const uint sb_bytes = num_groups * 4u;
    const uint row_bytes = num_groups * 44u;

    device uchar* dst_row = dst + (ulong)row * row_bytes;
    device bfloat2* dst_sb = (device bfloat2*)dst_row;
    const ulong sb_base = (ulong)row * num_groups;
    for (uint g = lane; g < num_groups; g += 32u) {
        dst_sb[g] = bfloat2(s[sb_base + g], b[sb_base + g]);
    }

    device const uint* src_w = w + (ulong)row * words_per_row;
    device uint* dst_w = (device uint*)(dst_row + sb_bytes);
    for (uint j = lane; j < words_per_row; j += 32u) {
        dst_w[j] = src_w[j];
    }
}

// Lossless 6-bit MLX -> Q8 (68 B/group) repacker (stores exact 0..63 integers into uchar bytes!)
kernel void pack_q6_to_q8_rows(
    device const uint*   w    [[buffer(0)]],
    device const bfloat* s    [[buffer(1)]],
    device const bfloat* b    [[buffer(2)]],
    device uchar*        dst  [[buffer(3)]],
    constant PackQ4Args& args [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 8u + sg;
    if (row >= args.total_rows) return;

    const uint num_groups = args.k >> 6;
    const uint words_per_row = num_groups * 12u; // 64 * 6 / 32 = 12 uint32 per group
    const uint sb_bytes = num_groups * 4u;
    const uint row_bytes = num_groups * 68u;

    device uchar* dst_row = dst + (ulong)row * row_bytes;
    device bfloat2* dst_sb = (device bfloat2*)dst_row;
    const ulong sb_base = (ulong)row * num_groups;
    for (uint g = lane; g < num_groups; g += 32u) {
        dst_sb[g] = bfloat2(s[sb_base + g], b[sb_base + g]);
    }

    device const uint* src_w = w + (ulong)row * words_per_row;
    device uchar* dst_w = dst_row + sb_bytes;
    for (uint g = lane; g < num_groups; g += 32u) {
        device const uint* gw = src_w + g * 12u;
        device uchar* gd = dst_w + g * 64u;
        for (uint i = 0u; i < 64u; ++i) {
            uint bit = i * 6u;
            uint wi = bit >> 5;
            uint sh = bit & 31u;
            uint v = gw[wi] >> sh;
            if (sh > 26u) v |= gw[wi + 1u] << (32u - sh);
            gd[i] = (uchar)(v & 0x3Fu);
        }
    }
}
