// Sinter CUDA Phase-0 microbenchmark & verification kernels (NVRTC runtime-compiled).
// Mirrors shaders/phase0.metal to establish exact FP32 parity, HBM bandwidth ceiling,
// 4-bit packed matvec throughput, cooperative grid-barrier dispatch tax, and DeltaNet recurrence.

#include <cuda_fp16.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

extern "C" {

// 1. Raw HBM streaming read bandwidth (uint4 = 16 bytes/thread)
__global__ void bench_hbm_read_u4(
    const uint4* __restrict__ data,
    unsigned int n_u4,
    unsigned int* __restrict__ out
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    unsigned int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (unsigned int i = tid; i < n_u4; i += stride) {
        uint4 v = data[i];
        acc0 ^= v.x;
        acc1 ^= v.y;
        acc2 ^= v.z;
        acc3 ^= v.w;
    }
    unsigned int sum = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (sum == 0xdeadbeefU) {
        atomicXor(out, sum);
    }
}

// 2. RMSNorm verification kernel (exact match against CPU FP32 reference)
__global__ void verify_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned int n,
    float eps
) {
    __shared__ float smem[32];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;

    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffU, sum_sq, off);
    }
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffU, val, off);
        }
        if (lane == 0) smem[0] = rsqrtf(val / (float)n + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (unsigned int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

// 3. MLX 4-bit affine-quantized matvec (group_size = 64, 8 nibbles per uint32)
// y[row] = sum_{g} sum_{j=0..63} (q4[row, g, j] * scale[row, g] + bias[row, g]) * x[g*64 + j]
// One warp (32 threads) per output row, 4 rows per 128-thread block.
__global__ void matvec_q4_mlx_f32(
    const unsigned int* __restrict__ w_q4,
    const half* __restrict__ scales,
    const half* __restrict__ biases,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int m,
    unsigned int k
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= m) return;

    unsigned int groups = k >> 6; // k / 64
    unsigned int words_per_row = k >> 3; // k / 8
    const unsigned int* row_w = w_q4 + (size_t)row * words_per_row;
    const half* row_s = scales + (size_t)row * groups;
    const half* row_b = biases + (size_t)row * groups;

    float acc = 0.0f;
    // Each lane handles 2 elements per 64-element group (lane*2 and lane*2 + 1) -> wait:
    // 8 words per 64-element group: lanes 0..7 read words 0..7? Better: 4 groups at a time or
    // 32 lanes read 4 consecutive groups (32 words = 4 groups * 8 words/group)!
    unsigned int g = 0;
    for (; g + 3 < groups; g += 4) {
        unsigned int sub_g = lane >> 3;      // 0..3
        unsigned int w_in_g = lane & 7;      // 0..7
        unsigned int grp = g + sub_g;
        unsigned int packed = row_w[grp * 8 + w_in_g];
        float s = __half2float(row_s[grp]);
        float b = __half2float(row_b[grp]);
        unsigned int base_x = grp * 64 + w_in_g * 8;
        float dot_q = 0.0f;
        float sum_x = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            float xv = x[base_x + n];
            float qv = (float)((packed >> (n * 4)) & 0xFU);
            dot_q = fmaf(qv, xv, dot_q);
            sum_x += xv;
        }
        acc = fmaf(dot_q, s, fmaf(sum_x, b, acc));
    }
    for (; g < groups; ++g) {
        if (lane < 8) {
            unsigned int packed = row_w[g * 8 + lane];
            float s = __half2float(row_s[g]);
            float b = __half2float(row_b[g]);
            unsigned int base_x = g * 64 + lane * 8;
            float dot_q = 0.0f;
            float sum_x = 0.0f;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                float xv = x[base_x + n];
                float qv = (float)((packed >> (n * 4)) & 0xFU);
                dot_q = fmaf(qv, xv, dot_q);
                sum_x += xv;
            }
            acc = fmaf(dot_q, s, fmaf(sum_x, b, acc));
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffU, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// 4. Non-persistent single barrier-step kernel (for measuring launch tax across N launches)
__global__ void dispatch_step_nop(
    float* __restrict__ buf,
    unsigned int n
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        buf[tid] = buf[tid] + 1.0f;
    }
}

// 5. Cooperative Groups persistent megakernel grid-barrier tax benchmark
// Executes `num_barriers` full-GPU barriers inside ONE cooperative launch.
__global__ void persistent_grid_barrier_bench(
    float* __restrict__ buf,
    unsigned int n,
    unsigned int num_barriers
) {
    cg::grid_group grid = cg::this_grid();
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned int step = 0; step < num_barriers; ++step) {
        if (tid < n) {
            buf[tid] = buf[tid] + 1.0f;
        }
        grid.sync();
    }
}

// 6. DeltaNet recurrent state update verification & bandwidth kernel
// S[h, d_k, d_v] = decay * S + k^T * (v - S^T * k) * beta; y[h, d_v] = S^T * q
// One block per value head (32 heads), head_dim = 128.
__global__ void deltanet_step_f32(
    float* __restrict__ state,      // [num_heads, D, D]
    const float* __restrict__ q,    // [num_heads, D]
    const float* __restrict__ k,    // [num_heads, D]
    const float* __restrict__ v,    // [num_heads, D]
    const float* __restrict__ decay,// [num_heads]
    const float* __restrict__ beta, // [num_heads]
    float* __restrict__ out,        // [num_heads, D]
    unsigned int num_heads,
    unsigned int head_dim
) {
    unsigned int h = blockIdx.x;
    unsigned int dv = threadIdx.x;
    if (h >= num_heads || dv >= head_dim) return;

    float g = decay[h];
    float b = beta[h];
    const float* qh = q + h * head_dim;
    const float* kh = k + h * head_dim;
    float vh = v[h * head_dim + dv];
    float* sh = state + (size_t)h * head_dim * head_dim;

    // Pass 1: decay state and compute sk = sum_dk S[dk, dv] * k[dk]
    float sk = 0.0f;
    for (unsigned int dk = 0; dk < head_dim; ++dk) {
        float s_val = sh[dk * head_dim + dv] * g;
        sh[dk * head_dim + dv] = s_val;
        sk = fmaf(s_val, kh[dk], sk);
    }
    float delta = (vh - sk) * b;

    // Pass 2: rank-1 update + query readout
    float yv = 0.0f;
    for (unsigned int dk = 0; dk < head_dim; ++dk) {
        float s_new = fmaf(kh[dk], delta, sh[dk * head_dim + dv]);
        sh[dk * head_dim + dv] = s_new;
        yv = fmaf(s_new, qh[dk], yv);
    }
    out[h * head_dim + dv] = yv;
}

} // extern "C"
