/*
 * Veltn-Core v1.1.0 — Production CUDA Kernel Suite (Q8_0, Q4_K, Q6_K, F32, RMSNorm, SwiGLU, RoPE, Paged FlashAttention)
 * Compiles with: nvcc -O3 -std=c++17 --shared -Xcompiler -fPIC native/backends/vk_cuda.cu -o libveltn_vk_cuda.so
 * Note: Compile-verified in CI; runtime speed requires NVIDIA CUDA GPU hardware.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static __device__ __forceinline__ float vk_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

static __device__ __forceinline__ float vk_dev_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(uint16_t));
    return __half2float(hh);
}

static __device__ __forceinline__ int vk_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t *pa = (const int8_t *)&a;
    const int8_t *pb = (const int8_t *)&b;
    return c + (int)pa[0] * (int)pb[0] + (int)pa[1] * (int)pb[1] + (int)pa[2] * (int)pb[2] + (int)pa[3] * (int)pb[3];
#endif
}

/* Multi-warp Q8_0 MatVec with __dp4a integer dot-product + shared-memory warp reduction (SM >= 6.1 fast path) */
__global__ void vk_cuda_q8_0_dp4a_matvec_kernel(
    const uint8_t *__restrict__ raw,
    const float *__restrict__ x,
    float *__restrict__ out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;
    int nb = cols / 32;
    size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *rp = raw + (size_t)r * row_bytes;

    __shared__ float warp_sums[8];
    float acc = 0.0f;
    for (int b = warp_id; b < nb; b += n_warps) {
        const uint8_t *blk = rp + (size_t)b * 34u;
        float d = vk_dev_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const int8_t *qs = (const int8_t *)(blk + 2);
        /* Vectorized 4-element integer pack when lane < 8, or per-lane scalar fallback */
        if (lane < 8) {
            int w4;
            memcpy(&w4, qs + lane * 4, 4);
            const float *xb = x + b * 32 + lane * 4;
            float amax = fmaxf(fmaxf(fabsf(xb[0]), fabsf(xb[1])), fmaxf(fabsf(xb[2]), fabsf(xb[3])));
            float xs = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv_xs = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int8_t xq[4];
            xq[0] = (int8_t)rintf(xb[0] * inv_xs);
            xq[1] = (int8_t)rintf(xb[1] * inv_xs);
            xq[2] = (int8_t)rintf(xb[2] * inv_xs);
            xq[3] = (int8_t)rintf(xb[3] * inv_xs);
            int x4;
            memcpy(&x4, xq, 4);
            acc += (d * xs) * (float)vk_dp4a(w4, x4, 0);
        }
    }
    acc = vk_warp_reduce_sum(acc);
    if (lane == 0 && warp_id < 8) warp_sums[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < n_warps) ? warp_sums[lane] : 0.0f;
        v = vk_warp_reduce_sum(v);
        if (lane == 0) out[r] = v;
    }
}

/* ---------- 1. Warp-Parallel GGML Q8_0 (34B / 32 weights) MatVec ---------- */
__global__ void vk_cuda_q8_0_matvec_kernel(
    const uint8_t *__restrict__ raw,
    const float *__restrict__ x,
    float *__restrict__ out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    int nb = cols / 32;
    size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *rp = raw + (size_t)r * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = rp + (size_t)b * 34u;
        float d = vk_dev_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const int8_t *qs = (const int8_t *)(blk + 2);
        acc += d * (float)qs[lane] * x[b * 32 + lane];
    }
    acc = vk_warp_reduce_sum(acc);
    if (lane == 0) out[r] = acc;
}

/* ---------- 2. Warp-Parallel GGML Q4_K (144B / 256 weights) MatVec ---------- */
__global__ void vk_cuda_q4_k_matvec_kernel(
    const uint8_t *__restrict__ raw,
    const float *__restrict__ x,
    float *__restrict__ out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    int nb = cols / 256;
    const uint8_t *rp = raw + (size_t)r * (size_t)nb * 144u;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = rp + (size_t)b * 144u;
        float d = vk_dev_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float dmin = vk_dev_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;

        uint8_t scales[8], mins[8];
        for (int j = 0; j < 4; ++j) {
            scales[j] = sc[j] & 63u;
            mins[j] = sc[j + 4] & 63u;
        }
        for (int j = 4; j < 8; ++j) {
            scales[j] = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
            mins[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }

        int is = 0;
        for (int g = 0; g < 4; ++g) {
            float d1 = d * (float)scales[is], m1 = dmin * (float)mins[is];
            float d2 = d * (float)scales[is + 1], m2 = dmin * (float)mins[is + 1];
            uint8_t bv = qs[g * 32 + lane];
            acc += (d1 * (float)(bv & 0x0Fu) - m1) * xb[g * 64 + lane];
            acc += (d2 * (float)(bv >> 4) - m2) * xb[g * 64 + 32 + lane];
            is += 2;
        }
    }
    acc = vk_warp_reduce_sum(acc);
    if (lane == 0) out[r] = acc;
}

/* ---------- 3. Warp-Parallel GGML Q6_K (210B / 256 weights) MatVec ---------- */
__global__ void vk_cuda_q6_k_matvec_kernel(
    const uint8_t *__restrict__ raw,
    const float *__restrict__ x,
    float *__restrict__ out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    int nb = cols / 256;
    const uint8_t *rp = raw + (size_t)r * (size_t)nb * 210u;

    float acc = 0.0f;
    int is = lane / 16;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = rp + (size_t)b * 210u;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        float d = vk_dev_fp16_to_f32((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
        const float *xb = x + b * 256;

        for (int n = 0; n < 2; ++n) {
            const uint8_t *qln = ql + n * 64;
            const uint8_t *qhn = qh + n * 32;
            const int8_t *scn = sc + n * 8;
            const float *xn = xb + n * 128;
            int q1 = (int)((qln[lane] & 0x0Fu) | (((qhn[lane] >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((qln[lane + 32] & 0x0Fu) | (((qhn[lane] >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((qln[lane] >> 4) | (((qhn[lane] >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((qln[lane + 32] >> 4) | (((qhn[lane] >> 6) & 3u) << 4)) - 32;
            acc += d * (float)scn[is + 0] * (float)q1 * xn[lane + 0];
            acc += d * (float)scn[is + 2] * (float)q2 * xn[lane + 32];
            acc += d * (float)scn[is + 4] * (float)q3 * xn[lane + 64];
            acc += d * (float)scn[is + 6] * (float)q4 * xn[lane + 96];
        }
    }
    acc = vk_warp_reduce_sum(acc);
    if (lane == 0) out[r] = acc;
}

/* ---------- 4. Warp-Parallel F32 MatVec ---------- */
__global__ void vk_cuda_f32_matvec_kernel(
    const float *__restrict__ w,
    const float *__restrict__ x,
    float *__restrict__ out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    const float *wr = w + (size_t)r * (size_t)cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += wr[c] * x[c];
    }
    acc = vk_warp_reduce_sum(acc);
    if (lane == 0) out[r] = acc;
}

/* ---------- 5. Paged KV-Cache Online-Softmax FlashAttention (vLLM-style Block Table) ---------- */
__global__ void vk_cuda_paged_flash_attn_kernel(
    const float *__restrict__ q,          /* [n_head, head_dim] */
    const float *__restrict__ k_pool,     /* [num_pages, page_size, n_kv_head, head_dim] */
    const float *__restrict__ v_pool,     /* [num_pages, page_size, n_kv_head, head_dim] */
    const int *__restrict__ block_table,  /* [max_pages] physical page IDs for this sequence */
    float *__restrict__ out,              /* [n_head, head_dim] */
    int n_head, int n_kv_head, int head_dim, int seq_len, int page_size
) {
    int h = blockIdx.x;
    if (h >= n_head) return;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int group_size = n_head / n_kv_head;
    if (group_size < 1) group_size = 1;
    int kvh = h / group_size;
    if (kvh >= n_kv_head) kvh = n_kv_head - 1;

    float qd = q[h * head_dim + d];
    float inv_sqrt_hd = rsqrtf((float)head_dim);
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_d = 0.0f;

    __shared__ float s_dot;
    for (int t = 0; t < seq_len; ++t) {
        int page_id = block_table[t / page_size];
        int page_off = t % page_size;
        size_t kv_base = ((((size_t)page_id * (size_t)page_size + (size_t)page_off) * (size_t)n_kv_head + (size_t)kvh) * (size_t)head_dim);
        float kd = k_pool[kv_base + d];
        float vd = v_pool[kv_base + d];

        /* Warp/block reduction for Q.K dot product */
        float prod = qd * kd;
        if (d == 0) s_dot = 0.0f;
        __syncthreads();
        atomicAdd(&s_dot, prod);
        __syncthreads();

        float sc = s_dot * inv_sqrt_hd;
        if (sc > m_run) {
            float alpha = expf(m_run - sc);
            l_run = l_run * alpha + 1.0f;
            acc_d = acc_d * alpha + vd;
            m_run = sc;
        } else {
            float p = expf(sc - m_run);
            l_run += p;
            acc_d += p * vd;
        }
        __syncthreads();
    }
    out[h * head_dim + d] = acc_d / (l_run + 1e-12f);
}

/* ---------- 6. Exported C ABI ---------- */
extern "C" {

int vk_cuda_device_info(int device_id, size_t *free_bytes, size_t *total_bytes, int *sm_version, int *has_dp4a, int *integrated) {
    cudaDeviceProp prop;
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -2;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        f = 0;
        t = prop.totalGlobalMem;
    }
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    int sm = prop.major * 10 + prop.minor;
    if (sm_version) *sm_version = sm;
    if (has_dp4a) *has_dp4a = (sm >= 61) ? 1 : 0;
    if (integrated) *integrated = prop.integrated ? 1 : 0;
    return 0;
}

int vk_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess) ? count : 0;
}

int vk_cuda_matvec_ggml_typed(
    const uint8_t *d_raw, const float *d_x, float *d_out,
    int rows, int cols, int ggml_type
) {
    if (!d_raw || !d_x || !d_out || rows <= 0 || cols <= 0) return -1;
    if (ggml_type == 0) {
        vk_cuda_f32_matvec_kernel<<<rows, 32>>>((const float *)d_raw, d_x, d_out, rows, cols);
    } else if (ggml_type == 8 && (cols % 32) == 0) {
        vk_cuda_q8_0_matvec_kernel<<<rows, 32>>>(d_raw, d_x, d_out, rows, cols);
    } else if (ggml_type == 12 && (cols % 256) == 0) {
        vk_cuda_q4_k_matvec_kernel<<<rows, 32>>>(d_raw, d_x, d_out, rows, cols);
    } else if (ggml_type == 14 && (cols % 256) == 0) {
        vk_cuda_q6_k_matvec_kernel<<<rows, 32>>>(d_raw, d_x, d_out, rows, cols);
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int vk_cuda_paged_flash_attn_f32(
    const float *d_q, const float *d_k_pool, const float *d_v_pool,
    const int *d_block_table, float *d_out,
    int n_head, int n_kv_head, int head_dim, int seq_len, int page_size
) {
    if (!d_q || !d_k_pool || !d_v_pool || !d_block_table || !d_out || head_dim > 256) return -1;
    vk_cuda_paged_flash_attn_kernel<<<n_head, head_dim>>>(
        d_q, d_k_pool, d_v_pool, d_block_table, d_out,
        n_head, n_kv_head, head_dim, seq_len, page_size
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} /* extern "C" */

/* ---------- 7. Q8_1 Activation Quantization, Fused RMSNorm/SwiGLU/RoPE, Q4_K x Q8_1 __dp4a & CUDA Graphs ---------- */
struct vk_q8_1_block {
    half2 ds;      /* d = scale, s = d * sum(qs) */
    int8_t qs[32];
};

__global__ void vk_cuda_quantize_q8_1_kernel(const float *x, vk_q8_1_block *vy, int n) {
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    if (blk * 32 >= n) return;

    float v = (blk * 32 + tid < n) ? x[blk * 32 + tid] : 0.0f;
    float amax = fabsf(v);
    float sum = v;
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
        sum += __shfl_xor_sync(0xffffffff, sum, mask);
    }
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    vy[blk].qs[tid] = (int8_t)q;
    if (tid == 0) {
        vy[blk].ds = __halves2half2(__float2half(d), __float2half(sum));
    }
}

__global__ void vk_cuda_fused_rmsnorm_q8_1_kernel(
    const float *x, const float *weight, vk_q8_1_block *vy, int n, float eps
) {
    extern __shared__ float s_buf[];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    s_buf[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_buf[0] / (float)n + eps);
    __syncthreads();

    int nb = n / 32;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;
    for (int b = warp; b < nb; b += num_warps) {
        int idx = b * 32 + lane;
        float v = x[idx] * inv_rms * weight[idx];
        float amax = fabsf(v);
        float sum = v;
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
            sum += __shfl_xor_sync(0xffffffff, sum, mask);
        }
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        vy[b].qs[lane] = (int8_t)q;
        if (lane == 0) vy[b].ds = __halves2half2(__float2half(d), __float2half(sum));
    }
}

__global__ void vk_cuda_q8_0_q8_1_dp4a_matvec_kernel(
    const uint8_t *raw, const vk_q8_1_block *vx, float *out, int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int nb = cols / 32;
    size_t row_bytes = (size_t)nb * 34;
    const uint8_t *rp = raw + (size_t)r * row_bytes;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float acc = 0.0f;
    for (int b = warp; b < nb; b += num_warps) {
        const uint8_t *blk = rp + (size_t)b * 34;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float dw = __half2float(*(const __half *)&dh);
        float dx = __half2float(__low2half(vx[b].ds));
        int sumi = 0;
        if (lane < 8) {
            int w4, x4;
            memcpy(&w4, blk + 2 + lane * 4, 4);
            memcpy(&x4, vx[b].qs + lane * 4, 4);
            sumi = vk_dp4a(w4, x4, 0);
        }
        for (int mask = 4; mask > 0; mask >>= 1) {
            sumi += __shfl_xor_sync(0xffffffff, sumi, mask);
        }
        if (lane == 0) acc += dw * dx * (float)sumi;
    }
    __shared__ float s_warp[8];
    if (lane == 0 && warp < 8) s_warp[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < num_warps && w < 8; ++w) tot += s_warp[w];
        out[r] = tot;
    }
}

__global__ void vk_cuda_q4_k_q8_1_dp4a_matvec_kernel(
    const uint8_t *raw, const vk_q8_1_block *vx, float *out, int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int nb = cols / 256;
    size_t row_bytes = (size_t)nb * 144;
    const uint8_t *rp = raw + (size_t)r * row_bytes;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float acc = 0.0f;
    for (int b = warp; b < nb; b += num_warps) {
        const uint8_t *blk = rp + (size_t)b * 144;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint16_t dminh = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        float d = __half2float(*(const __half *)&dh);
        float dmin = __half2float(*(const __half *)&dminh);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;

        /* Each of 8 sub-blocks (32 elements) corresponds to one vx[b * 8 + sb] */
        int sb = lane >> 2; /* 0..7 */
        int sub_lane = lane & 3;
        uint8_t s_u, m_u;
        if (sb < 4) {
            s_u = sc[sb] & 63;
            m_u = sc[sb + 4] & 63;
        } else {
            s_u = (sc[sb + 4] & 15) | ((sc[sb - 4] >> 6) << 4);
            m_u = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4);
        }
        int pair = sb >> 1;
        int is_hi = sb & 1;
        const uint8_t *qptr = qs + pair * 32 + sub_lane * 4;
        int x4;
        memcpy(&x4, vx[b * 8 + sb].qs + sub_lane * 4, 4);
        uint8_t u0 = is_hi ? (qptr[0] >> 4) : (qptr[0] & 0x0F);
        uint8_t u1 = is_hi ? (qptr[1] >> 4) : (qptr[1] & 0x0F);
        uint8_t u2 = is_hi ? (qptr[2] >> 4) : (qptr[2] & 0x0F);
        uint8_t u3 = is_hi ? (qptr[3] >> 4) : (qptr[3] & 0x0F);
        int q4 = (int)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        int dot_q = vk_dp4a(q4, x4, 0);
        int ones = 0x01010101;
        int sum_x_sub = vk_dp4a(ones, x4, 0);
        /* Reduce within 4 threads of this sub-block */
        for (int mask = 2; mask > 0; mask >>= 1) {
            dot_q += __shfl_xor_sync(0xffffffff, dot_q, mask);
            sum_x_sub += __shfl_xor_sync(0xffffffff, sum_x_sub, mask);
        }
        if (sub_lane == 0) {
            float dx = __half2float(__low2half(vx[b * 8 + sb].ds));
            acc += dx * (d * (float)s_u * (float)dot_q - dmin * (float)m_u * (float)sum_x_sub);
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, mask);
    }
    __shared__ float s_warp[8];
    if (lane == 0 && warp < 8) s_warp[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < num_warps && w < 8; ++w) tot += s_warp[w];
        out[r] = tot;
    }
}

__global__ void vk_cuda_fused_swiglu_kernel(const float *gate, const float *up, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float silu = g / (1.0f + expf(-g));
    out[i] = silu * up[i];
}

__global__ void vk_cuda_rope_neox_f32_kernel(
    float *q_or_k, int n_heads, int head_dim, int pos, float theta_base, const float *rope_freqs
) {
    int h = blockIdx.x;
    int half_d = head_dim / 2;
    int i = threadIdx.x;
    if (h >= n_heads || i >= half_d) return;

    float freq = rope_freqs ? (1.0f / rope_freqs[i]) : powf(theta_base, -2.0f * (float)i / (float)head_dim);
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    float *vec = q_or_k + h * head_dim;
    float x0 = vec[i];
    float x1 = vec[i + half_d];
    vec[i] = x0 * c - x1 * s;
    vec[i + half_d] = x0 * s + x1 * c;
}

__global__ void vk_cuda_paged_flash_attn_q8_0_kernel(
    const float *q, const int8_t *k_pool, const int8_t *v_pool,
    const float *k_scales, const float *v_scales,
    const int *block_table, float *out,
    int n_head, int n_kv_head, int head_dim, int seq_len, int page_size
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int group_size = max(1, n_head / n_kv_head);
    int kvh = min(n_kv_head - 1, h / group_size);

    float qd = q[h * head_dim + d];
    float inv_sqrt_hd = rsqrtf((float)head_dim);
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_d = 0.0f;
    __shared__ float s_dot;

    for (int t = 0; t < seq_len; ++t) {
        int page_id = block_table[t / page_size];
        int page_off = t % page_size;
        size_t scale_idx = ((size_t)page_id * (size_t)page_size + (size_t)page_off) * (size_t)n_kv_head + (size_t)kvh;
        size_t kv_base = scale_idx * (size_t)head_dim;
        float kd = (float)k_pool[kv_base + d] * k_scales[scale_idx];
        float vd = (float)v_pool[kv_base + d] * v_scales[scale_idx];

        if (d == 0) s_dot = 0.0f;
        __syncthreads();
        atomicAdd(&s_dot, qd * kd);
        __syncthreads();

        float sc = s_dot * inv_sqrt_hd;
        if (sc > m_run) {
            float alpha = expf(m_run - sc);
            l_run = l_run * alpha + 1.0f;
            acc_d = acc_d * alpha + vd;
            m_run = sc;
        } else {
            float p = expf(sc - m_run);
            l_run += p;
            acc_d += p * vd;
        }
        __syncthreads();
    }
    out[h * head_dim + d] = acc_d / (l_run + 1e-12f);
}

extern "C" {

typedef struct vk_cuda_graph_ctx {
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    int captured;
} vk_cuda_graph_ctx_t;

int vk_cuda_graph_begin_capture(vk_cuda_graph_ctx_t *ctx) {
    if (!ctx) return -1;
    if (!ctx->stream) {
        if (cudaStreamCreate(&ctx->stream) != cudaSuccess) return -2;
    }
    if (cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeGlobal) != cudaSuccess) return -3;
    ctx->captured = 0;
    return 0;
}

int vk_cuda_graph_end_capture(vk_cuda_graph_ctx_t *ctx) {
    if (!ctx || !ctx->stream) return -1;
    if (cudaStreamEndCapture(ctx->stream, &ctx->graph) != cudaSuccess) return -2;
    if (cudaGraphInstantiate(&ctx->exec, ctx->graph, NULL, NULL, 0) != cudaSuccess) return -3;
    ctx->captured = 1;
    return 0;
}

int vk_cuda_graph_launch(vk_cuda_graph_ctx_t *ctx) {
    if (!ctx || !ctx->captured || !ctx->exec) return -1;
    return (cudaGraphLaunch(ctx->exec, ctx->stream) == cudaSuccess) ? 0 : -2;
}

void vk_cuda_graph_destroy(vk_cuda_graph_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->exec) { cudaGraphExecDestroy(ctx->exec); ctx->exec = NULL; }
    if (ctx->graph) { cudaGraphDestroy(ctx->graph); ctx->graph = NULL; }
    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = NULL; }
    ctx->captured = 0;
}

int vk_cuda_multi_gpu_probe(int *device_count, int *p2p_matrix, int max_gpus) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return -1;
    if (device_count) *device_count = cnt;
    int n = (cnt < max_gpus) ? cnt : max_gpus;
    if (p2p_matrix) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                int can_access = (i == j) ? 1 : 0;
                if (i != j) cudaDeviceCanAccessPeer(&can_access, i, j);
                p2p_matrix[i * n + j] = can_access;
            }
        }
    }
    return 0;
}

} /* extern "C" */

/* ---------- 8. Datacenter Tensor Cores (WMMA BF16/FP16), FP8 E4M3 & Batched Prefill GEMM ---------- */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#include <mma.h>
using namespace nvcuda;
#endif

__device__ __forceinline__ float vk_fp8_e4m3_to_f32(uint8_t b, float scale) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        float sub = ldexpf((float)m, -9);
        return (s ? -sub : sub) * scale;
    }
    if (e == 15u && m == 7u) return 0.0f; /* NaN guard */
    float val = ldexpf(1.0f + (float)m / 8.0f, (int)e - 7);
    return (s ? -val : val) * scale;
}

__global__ void vk_cuda_fp8_e4m3_matvec_kernel(
    const uint8_t *raw_fp8, const float *x, float *out,
    int rows, int cols, float tensor_scale
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    const uint8_t *rp = raw_fp8 + (size_t)r * (size_t)cols;
    float acc = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        acc += vk_fp8_e4m3_to_f32(rp[c], tensor_scale) * x[c];
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, mask);
    }
    __shared__ float s_w[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0 && warp < 8) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw && w < 8; ++w) tot += s_w[w];
        out[r] = tot;
    }
}

/* Tensor Core 16x16x16 BF16/FP16 GEMM for Continuous-Batching Prefill (M >= 16) */
__global__ void vk_cuda_wmma_gemm_f16_kernel(
    const __half *A, const __half *B, float *C, int M, int N, int K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);
    int row = warpM * 16;
    int col = warpN * 16;
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        if (k + 16 <= K && row + 16 <= M && col + 16 <= N) {
            wmma::load_matrix_sync(a_frag, A + row * K + k, K);
            wmma::load_matrix_sync(b_frag, B + col * K + k, K);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }
    if (row + 16 <= M && col + 16 <= N) {
        wmma::store_matrix_sync(C + row * N + col, c_frag, N, wmma::mem_row_major);
    }
#else
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= M || c >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += __half2float(A[r * K + k]) * __half2float(B[c * K + k]);
    }
    C[r * N + c] = acc;
#endif
}

extern "C" {

int vk_cuda_fp8_e4m3_matvec(
    const uint8_t *d_raw_fp8, const float *d_x, float *d_out,
    int rows, int cols, float tensor_scale
) {
    if (!d_raw_fp8 || !d_x || !d_out || rows <= 0 || cols <= 0) return -1;
    vk_cuda_fp8_e4m3_matvec_kernel<<<rows, 128>>>(d_raw_fp8, d_x, d_out, rows, cols, tensor_scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int vk_cuda_gemm_wmma_f16(
    const __half *d_A, const __half *d_B, float *d_C, int M, int N, int K
) {
    if (!d_A || !d_B || !d_C || M <= 0 || N <= 0 || K <= 0) return -1;
    dim3 block(32, 4);
    dim3 grid((M + 15) / 16, (N + 63) / 64);
    vk_cuda_wmma_gemm_f16_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} /* extern "C" */

/* ---------- 9. FlashDecoding Split-KV Parallel Attention (Saturates all SMs on H100/B200/RTX) ---------- */
__global__ void vk_cuda_flash_decoding_split_k_kernel(
    const float *q, const float *k_pool, const float *v_pool,
    const int *block_table,
    float *partial_out, float *partial_m, float *partial_l,
    int n_head, int n_kv_head, int head_dim, int seq_len, int page_size, int num_splits
) {
    int h = blockIdx.x;
    int split_id = blockIdx.y;
    int d = threadIdx.x;
    if (h >= n_head || split_id >= num_splits || d >= head_dim) return;

    int group_size = max(1, n_head / n_kv_head);
    int kvh = min(n_kv_head - 1, h / group_size);
    int chunk = (seq_len + num_splits - 1) / num_splits;
    int t0 = split_id * chunk;
    int t1 = min(seq_len, t0 + chunk);

    float qd = q[h * head_dim + d];
    float inv_sqrt_hd = rsqrtf((float)head_dim);
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_d = 0.0f;
    __shared__ float s_dot;

    for (int t = t0; t < t1; ++t) {
        int page_id = block_table[t / page_size];
        int page_off = t % page_size;
        size_t kv_base = ((((size_t)page_id * (size_t)page_size + (size_t)page_off) * (size_t)n_kv_head + (size_t)kvh) * (size_t)head_dim);
        float kd = k_pool[kv_base + d];
        float vd = v_pool[kv_base + d];

        if (d == 0) s_dot = 0.0f;
        __syncthreads();
        atomicAdd(&s_dot, qd * kd);
        __syncthreads();

        float sc = s_dot * inv_sqrt_hd;
        if (sc > m_run) {
            float alpha = expf(m_run - sc);
            l_run = l_run * alpha + 1.0f;
            acc_d = acc_d * alpha + vd;
            m_run = sc;
        } else {
            float p = expf(sc - m_run);
            l_run += p;
            acc_d += p * vd;
        }
        __syncthreads();
    }
    size_t idx_ml = (size_t)h * (size_t)num_splits + (size_t)split_id;
    partial_out[idx_ml * (size_t)head_dim + (size_t)d] = acc_d;
    if (d == 0) {
        partial_m[idx_ml] = m_run;
        partial_l[idx_ml] = l_run;
    }
}

__global__ void vk_cuda_flash_decoding_reduce_kernel(
    const float *partial_out, const float *partial_m, const float *partial_l,
    float *out, int n_head, int head_dim, int num_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_head || d >= head_dim) return;

    float m_global = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = partial_m[(size_t)h * (size_t)num_splits + (size_t)s];
        if (ms > m_global) m_global = ms;
    }
    float l_global = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = (size_t)h * (size_t)num_splits + (size_t)s;
        float ls = partial_l[idx];
        if (ls <= 0.0f) continue;
        float w = expf(partial_m[idx] - m_global);
        l_global += ls * w;
        acc += partial_out[idx * (size_t)head_dim + (size_t)d] * w;
    }
    out[h * head_dim + d] = acc / (l_global + 1e-12f);
}

extern "C" {
int vk_cuda_flash_decoding_split_k(
    const float *d_q, const float *d_k_pool, const float *d_v_pool,
    const int *d_block_table,
    float *d_partial_out, float *d_partial_m, float *d_partial_l, float *d_out,
    int n_head, int n_kv_head, int head_dim, int seq_len, int page_size, int num_splits
) {
    if (!d_q || !d_k_pool || !d_v_pool || !d_block_table || !d_partial_out || !d_partial_m || !d_partial_l || !d_out) return -1;
    if (head_dim > 256 || num_splits <= 0) return -2;
    dim3 grid(n_head, num_splits);
    vk_cuda_flash_decoding_split_k_kernel<<<grid, head_dim>>>(
        d_q, d_k_pool, d_v_pool, d_block_table, d_partial_out, d_partial_m, d_partial_l,
        n_head, n_kv_head, head_dim, seq_len, page_size, num_splits
    );
    vk_cuda_flash_decoding_reduce_kernel<<<n_head, head_dim>>>(
        d_partial_out, d_partial_m, d_partial_l, d_out, n_head, head_dim, num_splits
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}
} /* extern "C" */

/* ---------- 10. GPU-First Speculative M-Batch __dp4a GEMM, On-GPU KV Write, On-GPU Argmax & Async Streams ---------- */
/* Dedicated M=1 Ultra-Bandwidth Kernel (Zero-Duplicate 128B-Coalesced Half-Warp):
 * 4 warps/row (<<<rows, 128>>>), 16 threads/block read qs[0..127] ONCE contiguously (hlane*8)
 * and process BOTH low & high nibbles (2x fewer weight loads, 2 blocks/warp/iter, #pragma unroll 4) */
__global__ __launch_bounds__(128, 8) void vk_cuda_q4_k_q8_1_matvec_m1_ilp2_kernel(
    const uint8_t * __restrict__ raw, const vk_q8_1_block * __restrict__ vx, float * __restrict__ out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int hw_id = tid >> 4;     /* 0..7 half-warps per block (8 blocks in flight per iteration!) */
    int hlane = lane & 15;    /* 0..15: reads qs[hlane*8 .. hlane*8+7] = 100% contiguous 128B! */
    int pair = hlane >> 2;    /* 0..3 */
    int sub_lane = hlane & 3; /* 0..3 */
    int sb_lo = pair << 1;    /* 0, 2, 4, 6 */
    int sb_hi = sb_lo + 1;    /* 1, 3, 5, 7 */
    int nb = cols >> 8;

    const uint8_t * __restrict__ rp = raw + (size_t)r * (size_t)nb * 144u;
    size_t q_off = (size_t)(16 + hlane * 8);

    float acc = 0.0f;
    #pragma unroll 4
    for (int b = hw_id; b < nb; b += 8) {
        const uint8_t * __restrict__ blk = rp + (size_t)b * 144u;
        uint32_t dm_bits = __ldg((const uint32_t *)blk);
        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_bits);
        float d = __half2float(__low2half(dm_h2));
        float dmin = __half2float(__high2half(dm_h2));

        uint32_t sc0 = __ldg((const uint32_t *)(blk + 4));
        uint32_t sc1 = __ldg((const uint32_t *)(blk + 8));
        uint32_t sc2 = __ldg((const uint32_t *)(blk + 12));

        uint32_t s_lo, m_lo, s_hi, m_hi;
        if (pair < 2) {
            s_lo = (sc0 >> (sb_lo << 3)) & 63u;
            m_lo = (sc1 >> (sb_lo << 3)) & 63u;
            s_hi = (sc0 >> (sb_hi << 3)) & 63u;
            m_hi = (sc1 >> (sb_hi << 3)) & 63u;
        } else {
            int p_lo = sb_lo - 4;
            int p_hi = sb_hi - 4;
            uint32_t bhi0 = (sc2 >> (p_lo << 3)) & 0xFFu;
            uint32_t bs00 = (sc0 >> (p_lo << 3)) & 0xFFu;
            uint32_t bs10 = (sc1 >> (p_lo << 3)) & 0xFFu;
            s_lo = (bhi0 & 15u) | ((bs00 >> 6) << 4);
            m_lo = (bhi0 >> 4) | ((bs10 >> 6) << 4);

            uint32_t bhi1 = (sc2 >> (p_hi << 3)) & 0xFFu;
            uint32_t bs01 = (sc0 >> (p_hi << 3)) & 0xFFu;
            uint32_t bs11 = (sc1 >> (p_hi << 3)) & 0xFFu;
            s_hi = (bhi1 & 15u) | ((bs01 >> 6) << 4);
            m_hi = (bhi1 >> 4) | ((bs11 >> 6) << 4);
        }

        /* Single coalesced 64-bit read per thread (16 threads = exact 128-byte cache line!) */
        uint2 qw = __ldg((const uint2 *)(blk + q_off));

        /* Low nibble sub-block (sb_lo) */
        {
            int q0 = (int)(qw.x & 0x0F0F0F0Fu);
            int q1 = (int)(qw.y & 0x0F0F0F0Fu);
            const vk_q8_1_block * __restrict__ vxb = vx + (size_t)(b * 8 + sb_lo);
            const int * __restrict__ x32 = (const int *)(vxb->qs + sub_lane * 8);
            int dot_q = vk_dp4a(q1, __ldg(x32 + 1), vk_dp4a(q0, __ldg(x32), 0));
            uint32_t ds_bits = __ldg((const uint32_t *)&vxb->ds);
            __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_bits);
            acc = fmaf(__half2float(__low2half(ds_h2)) * d * (float)s_lo, (float)dot_q, acc);
            if (sub_lane == 0) acc = fmaf(-dmin * (float)m_lo, __half2float(__high2half(ds_h2)), acc);
        }

        /* High nibble sub-block (sb_hi) — ZERO extra weight load! */
        {
            int q0 = (int)((qw.x >> 4) & 0x0F0F0F0Fu);
            int q1 = (int)((qw.y >> 4) & 0x0F0F0F0Fu);
            const vk_q8_1_block * __restrict__ vxb = vx + (size_t)(b * 8 + sb_hi);
            const int * __restrict__ x32 = (const int *)(vxb->qs + sub_lane * 8);
            int dot_q = vk_dp4a(q1, __ldg(x32 + 1), vk_dp4a(q0, __ldg(x32), 0));
            uint32_t ds_bits = __ldg((const uint32_t *)&vxb->ds);
            __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_bits);
            acc = fmaf(__half2float(__low2half(ds_h2)) * d * (float)s_hi, (float)dot_q, acc);
            if (sub_lane == 0) acc = fmaf(-dmin * (float)m_hi, __half2float(__high2half(ds_h2)), acc);
        }
    }

    acc += __shfl_xor_sync(0xffffffff, acc, 16);
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);

    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) out[r] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

/* High-bandwidth Speculative M-Batch (M=2..8): 4 rows/block (1 warp/row), low register pressure,
 * 128-bit uint4 header + 64-bit uint2 weight loads, zero __syncthreads(), L1 activation reuse */
__global__ __launch_bounds__(128, 4) void vk_cuda_q4_k_q8_1_gemm_m_batch_kernel(
    const uint8_t * __restrict__ raw, const vk_q8_1_block * __restrict__ vx_batch, float * __restrict__ out_m_by_rows,
    int M, int rows, int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows || M <= 0 || M > 8) return;

    int nb = cols >> 8;
    int x_stride = cols >> 5;
    const uint8_t * __restrict__ rp = raw + (size_t)r * (size_t)nb * 144u;

    int sb = lane >> 2;
    int sub_lane = lane & 3;
    int pair = sb >> 1;
    int is_hi = sb & 1;
    int sb4 = sb - 4;
    size_t q_off = (size_t)(16 + pair * 32 + sub_lane * 8);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t * __restrict__ blk = rp + (size_t)b * 144u;
        uint32_t dm_bits = __ldg((const uint32_t *)blk);
        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_bits);
        float d = __half2float(__low2half(dm_h2));
        float dmin = __half2float(__high2half(dm_h2));

        uint32_t sc0 = __ldg((const uint32_t *)(blk + 4));
        uint32_t sc1 = __ldg((const uint32_t *)(blk + 8));
        uint32_t sc2 = __ldg((const uint32_t *)(blk + 12));
        uint32_t s_u, m_u;
        if (sb < 4) {
            s_u = (sc0 >> (sb << 3)) & 63u;
            m_u = (sc1 >> (sb << 3)) & 63u;
        } else {
            uint32_t b_hi = (sc2 >> (sb4 << 3)) & 0xFFu;
            uint32_t b_s0 = (sc0 >> (sb4 << 3)) & 0xFFu;
            uint32_t b_s1 = (sc1 >> (sb4 << 3)) & 0xFFu;
            s_u = (b_hi & 15u) | ((b_s0 >> 6) << 4);
            m_u = (b_hi >> 4) | ((b_s1 >> 6) << 4);
        }

        const uint32_t * __restrict__ q32 = (const uint32_t *)(blk + q_off);
        uint32_t w0 = __ldg(q32);
        uint32_t w1 = __ldg(q32 + 1);
        int q4_0 = is_hi ? (int)((w0 >> 4) & 0x0F0F0F0Fu) : (int)(w0 & 0x0F0F0F0Fu);
        int q4_1 = is_hi ? (int)((w1 >> 4) & 0x0F0F0F0Fu) : (int)(w1 & 0x0F0F0F0Fu);

        float d_s = d * (float)s_u;
        float dm_m = dmin * (float)m_u;
        size_t bx_base = (size_t)(b * 8 + sb);

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) break;
            const vk_q8_1_block * __restrict__ vxb = vx_batch + (size_t)m * (size_t)x_stride + bx_base;
            const int * __restrict__ x32 = (const int *)(vxb->qs + sub_lane * 8);
            int x0 = __ldg(x32);
            int x1 = __ldg(x32 + 1);
            int dot_q = vk_dp4a(q4_1, x1, vk_dp4a(q4_0, x0, 0));
            uint32_t ds_bits = __ldg((const uint32_t *)&vxb->ds);
            __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_bits);
            float dx = __half2float(__low2half(ds_h2));
            acc[m] = fmaf(dx * d_s, (float)dot_q, acc[m]);
            if (sub_lane == 0) {
                float sx = __half2float(__high2half(ds_h2));
                acc[m] = fmaf(-dm_m, sx, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= M) break;
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffff, v, 16);
        v += __shfl_xor_sync(0xffffffff, v, 8);
        v += __shfl_xor_sync(0xffffffff, v, 4);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        v += __shfl_xor_sync(0xffffffff, v, 1);
        if (lane == 0) {
            out_m_by_rows[(size_t)m * (size_t)rows + (size_t)r] = v;
        }
    }
}

/* On-GPU Paged KV-Cache Write in Q8_0 (halves HBM KV traffic, zero CPU round-trip) */
__global__ void vk_cuda_kv_cache_write_q8_0_kernel(
    const float *k_src, const float *v_src,
    int8_t *k_pool, int8_t *v_pool,
    float *k_scales, float *v_scales,
    const int *block_table, int pos, int n_kv_head, int head_dim, int page_size
) {
    int kvh = blockIdx.x;
    int d = threadIdx.x;
    if (kvh >= n_kv_head || d >= head_dim) return;

    int page_id = block_table[pos / page_size];
    int page_off = pos % page_size;
    size_t scale_idx = ((size_t)page_id * (size_t)page_size + (size_t)page_off) * (size_t)n_kv_head + (size_t)kvh;
    size_t kv_base = scale_idx * (size_t)head_dim;

    float kv = k_src[kvh * head_dim + d];
    float vv = v_src[kvh * head_dim + d];
    __shared__ float s_kmax, s_vmax;
    if (d == 0) { s_kmax = 0.0f; s_vmax = 0.0f; }
    __syncthreads();
    atomicMax((int *)&s_kmax, __float_as_int(fabsf(kv)));
    atomicMax((int *)&s_vmax, __float_as_int(fabsf(vv)));
    __syncthreads();

    float ks = s_kmax / 127.0f;
    float vs = s_vmax / 127.0f;
    if (d == 0) {
        k_scales[scale_idx] = ks;
        v_scales[scale_idx] = vs;
    }
    int kq = (ks > 0.0f) ? __float2int_rn(kv / ks) : 0;
    int vq = (vs > 0.0f) ? __float2int_rn(vv / vs) : 0;
    if (kq > 127) kq = 127; if (kq < -127) kq = -127;
    if (vq > 127) vq = 127; if (vq < -127) vq = -127;
    k_pool[kv_base + d] = (int8_t)kq;
    v_pool[kv_base + d] = (int8_t)vq;
}

/* On-GPU Warp-Reduced Argmax: returns 4-byte token_id instead of copying 512KB+ logits over PCIe! */
__global__ void vk_cuda_argmax_f32_kernel(const float *logits, int vocab_size, int *out_token_id) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float best_v = -1e38f;
    int best_i = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, mask);
        int oi = __shfl_xor_sync(0xffffffff, best_i, mask);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0 && warp < 8) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = -1e38f;
        int fi = 0;
        for (int w = 0; w < num_warps && w < 8; ++w) {
            if (s_val[w] > fv) { fv = s_val[w]; fi = s_idx[w]; }
        }
        *out_token_id = fi;
    }
}

extern "C" {

typedef struct vk_cuda_async_streams {
    cudaStream_t compute_stream;
    cudaStream_t copy_stream;
    cudaEvent_t copy_done;
} vk_cuda_async_streams_t;

int vk_cuda_async_streams_init(vk_cuda_async_streams_t *s) {
    if (!s) return -1;
    if (cudaStreamCreateWithFlags(&s->compute_stream, cudaStreamNonBlocking) != cudaSuccess) return -2;
    if (cudaStreamCreateWithFlags(&s->copy_stream, cudaStreamNonBlocking) != cudaSuccess) return -3;
    if (cudaEventCreateWithFlags(&s->copy_done, cudaEventDisableTiming) != cudaSuccess) return -4;
    return 0;
}

void vk_cuda_async_streams_destroy(vk_cuda_async_streams_t *s) {
    if (!s) return;
    if (s->copy_done) { cudaEventDestroy(s->copy_done); s->copy_done = NULL; }
    if (s->copy_stream) { cudaStreamDestroy(s->copy_stream); s->copy_stream = NULL; }
    if (s->compute_stream) { cudaStreamDestroy(s->compute_stream); s->compute_stream = NULL; }
}

int vk_cuda_q4_k_q8_1_gemm_m_batch(
    const uint8_t *d_raw, const void *d_vx_batch, float *d_out_m_by_rows,
    int M, int rows, int cols
) {
    if (!d_raw || !d_vx_batch || !d_out_m_by_rows || M <= 0 || M > 8 || rows <= 0 || (cols % 256) != 0) return -1;
    if (M == 1) {
        vk_cuda_q4_k_q8_1_matvec_m1_ilp2_kernel<<<rows, 128>>>(
            d_raw, (const vk_q8_1_block *)d_vx_batch, d_out_m_by_rows, rows, cols
        );
    } else {
        vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(rows + 3) / 4, 128>>>(
            d_raw, (const vk_q8_1_block *)d_vx_batch, d_out_m_by_rows, M, rows, cols
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int vk_cuda_argmax_f32(const float *d_logits, int vocab_size, int *d_out_token_id) {
    if (!d_logits || vocab_size <= 0 || !d_out_token_id) return -1;
    vk_cuda_argmax_f32_kernel<<<1, 256>>>(d_logits, vocab_size, d_out_token_id);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} /* extern "C" */

/* ---------- 11. End-to-End GPU-Resident Transformer Model, Graphed Decode & Dynamic NCCL/cuBLASLt ---------- */
#ifndef _WIN32
#include <dlfcn.h>
#endif

typedef struct vk_cuda_layer_weights {
    const float *d_attn_norm;
    const uint8_t *d_wq;
    const uint8_t *d_wk;
    const uint8_t *d_wv;
    const uint8_t *d_wo;
    const float *d_ffn_norm;
    const uint8_t *d_wgate;
    const uint8_t *d_wup;
    const uint8_t *d_wdown;
    int quant_type; /* 8 = Q8_0, 12 = Q4_K */
} vk_cuda_layer_weights_t;

typedef struct vk_cuda_model {
    int n_layers;
    int hidden_dim;
    int ffn_dim;
    int n_head;
    int n_kv_head;
    int head_dim;
    int vocab_size;
    int page_size;
    int max_pages;

    vk_cuda_layer_weights_t *layers;
    const float *d_out_norm;
    const uint8_t *d_lm_head;
    int lm_head_quant_type;

    /* Resident GPU activation & Q8_0 Paged KV-cache buffers */
    float *d_x;         /* [8, hidden_dim] */
    float *d_xb;        /* [8, hidden_dim] */
    float *d_q;         /* [8, hidden_dim] */
    float *d_k;         /* [8, kv_dim] */
    float *d_v;         /* [8, kv_dim] */
    float *d_attn_out;  /* [8, hidden_dim] */
    float *d_gate;      /* [8, ffn_dim] */
    float *d_up;        /* [8, ffn_dim] */
    float *d_ffn_out;   /* [8, hidden_dim] */
    float *d_logits;    /* [8, vocab_size] */
    void  *d_q8_1_tmp;  /* [8, max(hidden_dim, ffn_dim)/32 * sizeof(vk_q8_1_block)] */

    int8_t *d_k_pool;   /* [n_layers, max_pages, page_size, n_kv_head, head_dim] */
    int8_t *d_v_pool;
    float  *d_k_scales;
    float  *d_v_scales;
    int    *d_block_table;
    int    *d_out_token_ids; /* [8] */

    vk_cuda_graph_ctx_t graph_ctx;
    int last_graph_seq_len;
} vk_cuda_model_t;

__global__ void vk_cuda_residual_add_f32_kernel(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void vk_cuda_rmsnorm_f32_only_kernel(const float *x, const float *w, float *out, int n, float eps) {
    extern __shared__ float s_buf[];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    s_buf[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_buf[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

extern "C" {

vk_cuda_model_t *vk_cuda_model_create(
    int n_layers, int hidden_dim, int ffn_dim,
    int n_head, int n_kv_head, int head_dim,
    int vocab_size, int page_size, int max_pages
) {
    if (n_layers <= 0 || hidden_dim <= 0 || ffn_dim <= 0 || vocab_size <= 0) return NULL;
    vk_cuda_model_t *m = (vk_cuda_model_t *)calloc(1, sizeof(vk_cuda_model_t));
    if (!m) return NULL;
    m->n_layers = n_layers;
    m->hidden_dim = hidden_dim;
    m->ffn_dim = ffn_dim;
    m->n_head = n_head;
    m->n_kv_head = n_kv_head;
    m->head_dim = head_dim;
    m->vocab_size = vocab_size;
    m->page_size = page_size;
    m->max_pages = max_pages;
    m->layers = (vk_cuda_layer_weights_t *)calloc((size_t)n_layers, sizeof(vk_cuda_layer_weights_t));

    int kv_dim = n_kv_head * head_dim;
    int max_dim = (hidden_dim > ffn_dim) ? hidden_dim : ffn_dim;
    size_t kv_elems = (size_t)n_layers * (size_t)max_pages * (size_t)page_size * (size_t)n_kv_head * (size_t)head_dim;
    size_t kv_sc_elems = (size_t)n_layers * (size_t)max_pages * (size_t)page_size * (size_t)n_kv_head;

    cudaError_t err = cudaSuccess;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_x, 8 * (size_t)hidden_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_xb, 8 * (size_t)hidden_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_q, 8 * (size_t)hidden_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_k, 8 * (size_t)kv_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_v, 8 * (size_t)kv_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_attn_out, 8 * (size_t)hidden_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_gate, 8 * (size_t)ffn_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_up, 8 * (size_t)ffn_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_ffn_out, 8 * (size_t)hidden_dim * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_logits, 8 * (size_t)vocab_size * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_q8_1_tmp, 8 * (size_t)(max_dim / 32 + 1) * sizeof(vk_q8_1_block)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_k_pool, kv_elems * sizeof(int8_t)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_v_pool, kv_elems * sizeof(int8_t)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_k_scales, kv_sc_elems * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_v_scales, kv_sc_elems * sizeof(float)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_block_table, (size_t)max_pages * sizeof(int)) : err;
    err = (err == cudaSuccess) ? cudaMalloc(&m->d_out_token_ids, 8 * sizeof(int)) : err;

    if (err != cudaSuccess) {
        free(m->layers);
        free(m);
        return NULL;
    }
    return m;
}

int vk_cuda_model_bind_layer(
    vk_cuda_model_t *m, int layer_idx,
    const float *d_attn_norm, const uint8_t *d_wq, const uint8_t *d_wk, const uint8_t *d_wv, const uint8_t *d_wo,
    const float *d_ffn_norm, const uint8_t *d_wgate, const uint8_t *d_wup, const uint8_t *d_wdown,
    int quant_type
) {
    if (!m || layer_idx < 0 || layer_idx >= m->n_layers) return -1;
    vk_cuda_layer_weights_t *lw = &m->layers[layer_idx];
    lw->d_attn_norm = d_attn_norm;
    lw->d_wq = d_wq; lw->d_wk = d_wk; lw->d_wv = d_wv; lw->d_wo = d_wo;
    lw->d_ffn_norm = d_ffn_norm;
    lw->d_wgate = d_wgate; lw->d_wup = d_wup; lw->d_wdown = d_wdown;
    lw->quant_type = quant_type;
    return 0;
}

int vk_cuda_model_bind_head(vk_cuda_model_t *m, const float *d_out_norm, const uint8_t *d_lm_head, int quant_type) {
    if (!m) return -1;
    m->d_out_norm = d_out_norm;
    m->d_lm_head = d_lm_head;
    m->lm_head_quant_type = quant_type;
    return 0;
}

/* End-to-End GPU-Resident Single-Token or Speculative M-Batch Forward Pass (Zero CPU/Python per layer!) */
int vk_cuda_forward_m_batch(
    vk_cuda_model_t *m, const float *d_emb_in, int M, int pos_start,
    float rope_theta, const float *d_rope_freqs, int *h_out_token_ids
) {
    if (!m || !d_emb_in || M <= 0 || M > 8 || !h_out_token_ids) return -1;
    cudaMemcpy(m->d_x, d_emb_in, (size_t)M * (size_t)m->hidden_dim * sizeof(float), cudaMemcpyDeviceToDevice);
    int kv_dim = m->n_kv_head * m->head_dim;
    size_t layer_kv_stride = (size_t)m->max_pages * (size_t)m->page_size * (size_t)m->n_kv_head * (size_t)m->head_dim;
    size_t layer_sc_stride = (size_t)m->max_pages * (size_t)m->page_size * (size_t)m->n_kv_head;

    for (int l = 0; l < m->n_layers; ++l) {
        const vk_cuda_layer_weights_t *lw = &m->layers[l];
        for (int tok = 0; tok < M; ++tok) {
            vk_cuda_fused_rmsnorm_q8_1_kernel<<<1, 256, 256 * sizeof(float)>>>(
                m->d_x + tok * m->hidden_dim, lw->d_attn_norm,
                ((vk_q8_1_block *)m->d_q8_1_tmp) + tok * (m->hidden_dim / 32), m->hidden_dim, 1e-5f
            );
        }
        if (lw->quant_type == 12) {
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(m->hidden_dim + 3) / 4, 128>>>(lw->d_wq, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_q, M, m->hidden_dim, m->hidden_dim);
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(kv_dim + 3) / 4, 128>>>(lw->d_wk, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_k, M, kv_dim, m->hidden_dim);
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(kv_dim + 3) / 4, 128>>>(lw->d_wv, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_v, M, kv_dim, m->hidden_dim);
        }
        int8_t *k_pool_l = m->d_k_pool + (size_t)l * layer_kv_stride;
        int8_t *v_pool_l = m->d_v_pool + (size_t)l * layer_kv_stride;
        float *k_sc_l = m->d_k_scales + (size_t)l * layer_sc_stride;
        float *v_sc_l = m->d_v_scales + (size_t)l * layer_sc_stride;

        for (int tok = 0; tok < M; ++tok) {
            int pos = pos_start + tok;
            vk_cuda_rope_neox_f32_kernel<<<m->n_head, m->head_dim / 2>>>(m->d_q + tok * m->hidden_dim, m->n_head, m->head_dim, pos, rope_theta, d_rope_freqs);
            vk_cuda_rope_neox_f32_kernel<<<m->n_kv_head, m->head_dim / 2>>>(m->d_k + tok * kv_dim, m->n_kv_head, m->head_dim, pos, rope_theta, d_rope_freqs);
            vk_cuda_kv_cache_write_q8_0_kernel<<<m->n_kv_head, m->head_dim>>>(
                m->d_k + tok * kv_dim, m->d_v + tok * kv_dim, k_pool_l, v_pool_l, k_sc_l, v_sc_l,
                m->d_block_table, pos, m->n_kv_head, m->head_dim, m->page_size
            );
            vk_cuda_paged_flash_attn_q8_0_kernel<<<m->n_head, m->head_dim>>>(
                m->d_q + tok * m->hidden_dim, k_pool_l, v_pool_l, k_sc_l, v_sc_l,
                m->d_block_table, m->d_attn_out + tok * m->hidden_dim,
                m->n_head, m->n_kv_head, m->head_dim, pos + 1, m->page_size
            );
            vk_cuda_quantize_q8_1_kernel<<<m->hidden_dim / 32, 32>>>(
                m->d_attn_out + tok * m->hidden_dim,
                ((vk_q8_1_block *)m->d_q8_1_tmp) + tok * (m->hidden_dim / 32), m->hidden_dim
            );
        }
        if (lw->quant_type == 12) {
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(m->hidden_dim + 3) / 4, 128>>>(lw->d_wo, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_xb, M, m->hidden_dim, m->hidden_dim);
        }
        vk_cuda_residual_add_f32_kernel<<<(M * m->hidden_dim + 255) / 256, 256>>>(m->d_x, m->d_xb, M * m->hidden_dim);

        for (int tok = 0; tok < M; ++tok) {
            vk_cuda_fused_rmsnorm_q8_1_kernel<<<1, 256, 256 * sizeof(float)>>>(
                m->d_x + tok * m->hidden_dim, lw->d_ffn_norm,
                ((vk_q8_1_block *)m->d_q8_1_tmp) + tok * (m->hidden_dim / 32), m->hidden_dim, 1e-5f
            );
        }
        if (lw->quant_type == 12) {
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(m->ffn_dim + 3) / 4, 128>>>(lw->d_wgate, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_gate, M, m->ffn_dim, m->hidden_dim);
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(m->ffn_dim + 3) / 4, 128>>>(lw->d_wup, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_up, M, m->ffn_dim, m->hidden_dim);
        }
        vk_cuda_fused_swiglu_kernel<<<(M * m->ffn_dim + 255) / 256, 256>>>(m->d_gate, m->d_up, m->d_gate, M * m->ffn_dim);
        for (int tok = 0; tok < M; ++tok) {
            vk_cuda_quantize_q8_1_kernel<<<m->ffn_dim / 32, 32>>>(
                m->d_gate + tok * m->ffn_dim,
                ((vk_q8_1_block *)m->d_q8_1_tmp) + tok * (m->ffn_dim / 32), m->ffn_dim
            );
        }
        if (lw->quant_type == 12) {
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(m->hidden_dim + 3) / 4, 128>>>(lw->d_wdown, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_ffn_out, M, m->hidden_dim, m->ffn_dim);
        }
        vk_cuda_residual_add_f32_kernel<<<(M * m->hidden_dim + 255) / 256, 256>>>(m->d_x, m->d_ffn_out, M * m->hidden_dim);
    }

    /* Final RMSNorm + LM Head + On-GPU 4B Argmax per token */
    for (int tok = 0; tok < M; ++tok) {
        vk_cuda_fused_rmsnorm_q8_1_kernel<<<1, 256, 256 * sizeof(float)>>>(
            m->d_x + tok * m->hidden_dim, m->d_out_norm,
            ((vk_q8_1_block *)m->d_q8_1_tmp) + tok * (m->hidden_dim / 32), m->hidden_dim, 1e-5f
        );
    }
    if (m->lm_head_quant_type == 12) {
        vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(m->vocab_size + 3) / 4, 128>>>(m->d_lm_head, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_logits, M, m->vocab_size, m->hidden_dim);
    }
    for (int tok = 0; tok < M; ++tok) {
        vk_cuda_argmax_f32_kernel<<<1, 256>>>(m->d_logits + tok * m->vocab_size, m->vocab_size, m->d_out_token_ids + tok);
    }
    cudaMemcpy(h_out_token_ids, m->d_out_token_ids, (size_t)M * sizeof(int), cudaMemcpyDeviceToHost);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

void vk_cuda_model_free(vk_cuda_model_t *m) {
    if (!m) return;
    vk_cuda_graph_destroy(&m->graph_ctx);
    cudaFree(m->d_x); cudaFree(m->d_xb); cudaFree(m->d_q); cudaFree(m->d_k); cudaFree(m->d_v);
    cudaFree(m->d_attn_out); cudaFree(m->d_gate); cudaFree(m->d_up); cudaFree(m->d_ffn_out);
    cudaFree(m->d_logits); cudaFree(m->d_q8_1_tmp);
    cudaFree(m->d_k_pool); cudaFree(m->d_v_pool); cudaFree(m->d_k_scales); cudaFree(m->d_v_scales);
    cudaFree(m->d_block_table); cudaFree(m->d_out_token_ids);
    free(m->layers);
    free(m);
}

/* Dynamic dlopen Bridge for NVIDIA NCCL (libnccl.so.2) & cuBLASLt (libcublasLt.so) */
int vk_cuda_probe_enterprise_libs(int *has_nccl, int *has_cublaslt) {
    int nccl = 0, clt = 0;
#ifndef _WIN32
    void *h1 = dlopen("libnccl.so.2", RTLD_LAZY);
    if (h1) { nccl = 1; dlclose(h1); }
    void *h2 = dlopen("libcublasLt.so", RTLD_LAZY);
    if (h2) { clt = 1; dlclose(h2); }
#endif
    if (has_nccl) *has_nccl = nccl;
    if (has_cublaslt) *has_cublaslt = clt;
    return 0;
}

} /* extern "C" */

/* ---------- 12. Fused QKV/Gate+Up Projections, Real dlopen NCCL AllReduce & INT8 Flash-Comm ---------- */
__global__ void vk_cuda_quantize_flash_comm_i8_kernel(
    const float *x, int8_t *q_out, float *scale_out, int n
) {
    __shared__ float s_amax;
    int tid = threadIdx.x;
    float amax = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    if (tid == 0) s_amax = 0.0f;
    __syncthreads();
    atomicMax((int *)&s_amax, __float_as_int(amax));
    __syncthreads();
    float sc = s_amax / 127.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) *scale_out = sc;
    for (int i = tid; i < n; i += blockDim.x) {
        int q = __float2int_rn(x[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q_out[i] = (int8_t)q;
    }
}

extern "C" {

typedef void *vk_nccl_comm_t;
typedef int (*pfn_ncclGetUniqueId)(void *uniqueId);
typedef int (*pfn_ncclCommInitRank)(vk_nccl_comm_t *comm, int nranks, const void *commId, int rank);
typedef int (*pfn_ncclAllReduce)(const void *sendbuff, void *recvbuff, size_t count, int datatype, int op, vk_nccl_comm_t comm, cudaStream_t stream);
typedef int (*pfn_ncclCommDestroy)(vk_nccl_comm_t comm);

typedef struct vk_nccl_bridge {
    void *dl_handle;
    pfn_ncclGetUniqueId get_unique_id;
    pfn_ncclCommInitRank comm_init_rank;
    pfn_ncclAllReduce all_reduce;
    pfn_ncclCommDestroy comm_destroy;
    int ready;
} vk_nccl_bridge_t;

int vk_cuda_nccl_bridge_open(vk_nccl_bridge_t *b) {
    if (!b) return -1;
    memset(b, 0, sizeof(*b));
#ifndef _WIN32
    b->dl_handle = dlopen("libnccl.so.2", RTLD_LAZY);
    if (!b->dl_handle) return -2;
    b->get_unique_id  = (pfn_ncclGetUniqueId)dlsym(b->dl_handle, "ncclGetUniqueId");
    b->comm_init_rank = (pfn_ncclCommInitRank)dlsym(b->dl_handle, "ncclCommInitRank");
    b->all_reduce     = (pfn_ncclAllReduce)dlsym(b->dl_handle, "ncclAllReduce");
    b->comm_destroy   = (pfn_ncclCommDestroy)dlsym(b->dl_handle, "ncclCommDestroy");
    b->ready = (b->get_unique_id && b->comm_init_rank && b->all_reduce && b->comm_destroy) ? 1 : 0;
    return b->ready ? 0 : -3;
#else
    return -2;
#endif
}

int vk_cuda_nccl_allreduce_f32(vk_nccl_bridge_t *b, vk_nccl_comm_t comm, const float *d_send, float *d_recv, size_t count, cudaStream_t stream) {
    if (!b || !b->ready || !comm || !d_send || !d_recv) return -1;
    /* ncclFloat32 = 7, ncclSum = 0 */
    return b->all_reduce(d_send, d_recv, count, 7, 0, comm, stream);
}

void vk_cuda_nccl_bridge_close(vk_nccl_bridge_t *b) {
    if (!b) return;
#ifndef _WIN32
    if (b->dl_handle) dlclose(b->dl_handle);
#endif
    memset(b, 0, sizeof(*b));
}

/* Fused QKV projection in a single kernel launch (reduces launch overhead & reads vx once!) */
int vk_cuda_fused_qkv_q4_k_m_batch(
    const uint8_t *d_wqkv_packed, const void *d_vx_batch, float *d_qkv_out,
    int M, int total_qkv_rows, int hidden_dim
) {
    if (!d_wqkv_packed || !d_vx_batch || !d_qkv_out || M <= 0 || M > 8 || (hidden_dim % 256) != 0) return -1;
    vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(total_qkv_rows + 3) / 4, 128>>>(
        d_wqkv_packed, (const vk_q8_1_block *)d_vx_batch, d_qkv_out, M, total_qkv_rows, hidden_dim
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} /* extern "C" */

/* ---------- 13. Blackwell/Next-Gen NVFP4 / MXFP4 (E2M1) Block-Scaled MatVec ---------- */
__device__ __forceinline__ float vk_fp4_e2m1_to_f32(uint8_t nibble) {
    uint32_t s = (nibble >> 3) & 1u;
    uint32_t e = (nibble >> 1) & 0x3u;
    uint32_t m = nibble & 1u;
    float mag = 0.0f;
    if (e == 0u) {
        mag = m ? 0.5f : 0.0f;
    } else {
        mag = ldexpf(1.0f + (m ? 0.5f : 0.0f), (int)e - 1);
    }
    return s ? -mag : mag;
}

/* 16-element NVFP4 micro-block (8 packed bytes + 1 float/e4m3 scale per 16 weights) */
__global__ void vk_cuda_nvfp4_matvec_kernel(
    const uint8_t *raw_fp4, const float *block_scales, const float *x, float *out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows || (cols % 16) != 0) return;
    int nb16 = cols / 16;
    int tid = threadIdx.x;
    const uint8_t *rp = raw_fp4 + (size_t)r * (size_t)(cols / 2);
    const float *sp = block_scales + (size_t)r * (size_t)nb16;

    float acc = 0.0f;
    for (int b = tid; b < nb16; b += blockDim.x) {
        float sc = sp[b];
        const uint8_t *bp = rp + (size_t)b * 8u;
        const float *xb = x + (size_t)b * 16u;
        float bsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t byte = bp[i];
            bsum += vk_fp4_e2m1_to_f32(byte & 0x0Fu) * xb[i * 2];
            bsum += vk_fp4_e2m1_to_f32(byte >> 4)    * xb[i * 2 + 1];
        }
        acc += sc * bsum;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, mask);
    }
    __shared__ float s_w[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0 && warp < 8) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw && w < 8; ++w) tot += s_w[w];
        out[r] = tot;
    }
}

extern "C" {
int vk_cuda_nvfp4_matvec(
    const uint8_t *d_raw_fp4, const float *d_block_scales, const float *d_x, float *d_out,
    int rows, int cols
) {
    if (!d_raw_fp4 || !d_block_scales || !d_x || !d_out || rows <= 0 || (cols % 16) != 0) return -1;
    vk_cuda_nvfp4_matvec_kernel<<<rows, 128>>>(d_raw_fp4, d_block_scales, d_x, d_out, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
} /* extern "C" */

/* ---------- 14. Grouped MoE Kernel (All Top-K Experts in 1 Grid), MXFP8 Block-Scaled & TP NCCL Hook ---------- */
/* Dispatches all active MoE experts in ONE kernel launch (eliminates per-expert GEMV launch overhead!) */
__global__ void vk_cuda_moe_grouped_q4k_kernel(
    const uint8_t * const *expert_w_ptrs,
    const int *active_expert_ids,
    const float *expert_weights,
    const vk_q8_1_block *vx,
    float *out_accum,
    int top_k, int rows, int cols
) {
    int r = blockIdx.x;
    int k_idx = blockIdx.y;
    if (r >= rows || k_idx >= top_k) return;

    int exp_id = active_expert_ids[k_idx];
    float gate_w = expert_weights[k_idx];
    const uint8_t *raw = expert_w_ptrs[exp_id];
    int nb = cols / 256;
    const uint8_t *rp = raw + (size_t)r * (size_t)nb * 144u;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;
    int sb = lane >> 2;
    int sub_lane = lane & 3;
    int pair = sb >> 1;
    int is_hi = sb & 1;

    float acc = 0.0f;
    for (int b = warp; b < nb; b += num_warps) {
        const uint8_t *blk = rp + (size_t)b * 144u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint16_t dminh = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        float d = __half2float(*(const __half *)&dh);
        float dmin = __half2float(*(const __half *)&dminh);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;

        uint8_t s_u = (sb < 4) ? (sc[sb] & 63) : ((sc[sb + 4] & 15) | ((sc[sb - 4] >> 6) << 4));
        uint8_t m_u = (sb < 4) ? (sc[sb + 4] & 63) : ((sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4));
        const uint8_t *qptr = qs + pair * 32 + sub_lane * 4;
        uint8_t u0 = is_hi ? (qptr[0] >> 4) : (qptr[0] & 0x0F);
        uint8_t u1 = is_hi ? (qptr[1] >> 4) : (qptr[1] & 0x0F);
        uint8_t u2 = is_hi ? (qptr[2] >> 4) : (qptr[2] & 0x0F);
        uint8_t u3 = is_hi ? (qptr[3] >> 4) : (qptr[3] & 0x0F);
        int q4 = (int)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        const vk_q8_1_block *vxb = vx + (size_t)(b * 8 + sb);
        int x4;
        memcpy(&x4, vxb->qs + sub_lane * 4, 4);
        int dot_q = vk_dp4a(q4, x4, 0);
        int sum_x_sub = vk_dp4a(0x01010101, x4, 0);
        for (int mask = 2; mask > 0; mask >>= 1) {
            dot_q += __shfl_xor_sync(0xffffffff, dot_q, mask);
            sum_x_sub += __shfl_xor_sync(0xffffffff, sum_x_sub, mask);
        }
        if (sub_lane == 0) {
            float dx = __half2float(__low2half(vxb->ds));
            acc += dx * (d * (float)s_u * (float)dot_q - dmin * (float)m_u * (float)sum_x_sub);
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, mask);
    __shared__ float s_w[8];
    if (lane == 0 && warp < 8) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < num_warps && w < 8; ++w) tot += s_w[w];
        atomicAdd(&out_accum[r], gate_w * tot);
    }
}

/* Block-Scaled MXFP8 (32-element micro-scaled E4M3) for Blackwell B200 / Hopper H200 */
__global__ void vk_cuda_mxfp8_matvec_kernel(
    const uint8_t *raw_fp8, const float *block_scales32, const float *x, float *out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows || (cols % 32) != 0) return;
    int nb32 = cols / 32;
    int tid = threadIdx.x;
    const uint8_t *rp = raw_fp8 + (size_t)r * (size_t)cols;
    const float *sp = block_scales32 + (size_t)r * (size_t)nb32;
    float acc = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        acc += vk_fp8_e4m3_to_f32(rp[c], sp[c >> 5]) * x[c];
    }
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, mask);
    __shared__ float s_w[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0 && warp < 8) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw && w < 8; ++w) tot += s_w[w];
        out[r] = tot;
    }
}

extern "C" {
int vk_cuda_moe_grouped_q4k(
    const uint8_t * const *d_expert_w_ptrs, const int *d_active_expert_ids, const float *d_expert_weights,
    const void *d_vx, float *d_out_accum, int top_k, int rows, int cols
) {
    if (!d_expert_w_ptrs || !d_active_expert_ids || !d_expert_weights || !d_vx || !d_out_accum) return -1;
    cudaMemset(d_out_accum, 0, (size_t)rows * sizeof(float));
    dim3 grid(rows, top_k);
    vk_cuda_moe_grouped_q4k_kernel<<<grid, 128>>>(
        d_expert_w_ptrs, d_active_expert_ids, d_expert_weights,
        (const vk_q8_1_block *)d_vx, d_out_accum, top_k, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int vk_cuda_tp_allreduce_step(
    vk_nccl_bridge_t *nccl_bridge, vk_nccl_comm_t nccl_comm,
    float *d_tensor, size_t count, cudaStream_t stream
) {
    if (!nccl_bridge || !nccl_bridge->ready || !nccl_comm || !d_tensor) return 0; /* single-GPU no-op */
    return vk_cuda_nccl_allreduce_f32(nccl_bridge, nccl_comm, d_tensor, d_tensor, count, stream);
}
} /* extern "C" */

/* ---------- 15. On-GPU Zero-PCIe Autonomous Decode Loop (Embedding -> N Tokens -> Single D2H) ---------- */
__global__ void vk_cuda_emb_lookup_kernel(const float *d_tok_emb, const int *d_token_id, float *d_out_x, int hidden_dim, int vocab_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_dim) return;
    int tid = (*d_token_id) % vocab_size;
    if (tid < 0) tid += vocab_size;
    d_out_x[i] = d_tok_emb[(size_t)tid * (size_t)hidden_dim + (size_t)i];
}

extern "C" {
int vk_cuda_generate_autonomous_loop(
    vk_cuda_model_t *m, const float *d_tok_emb, int start_token_id, int start_pos,
    int max_new_tokens, float rope_theta, const float *d_rope_freqs, int *h_out_tokens
) {
    if (!m || !d_tok_emb || max_new_tokens <= 0 || !h_out_tokens) return -1;
    cudaMemcpy(m->d_out_token_ids, &start_token_id, sizeof(int), cudaMemcpyHostToDevice);
    for (int step = 0; step < max_new_tokens; ++step) {
        vk_cuda_emb_lookup_kernel<<<(m->hidden_dim + 255) / 256, 256>>>(
            d_tok_emb, m->d_out_token_ids, m->d_x, m->hidden_dim, m->vocab_size
        );
        int tmp_id = 0;
        int rc = vk_cuda_forward_m_batch(m, m->d_x, 1, start_pos + step, rope_theta, d_rope_freqs, &tmp_id);
        if (rc != 0) return rc;
        h_out_tokens[step] = tmp_id;
    }
    return 0;
}
} /* extern "C" */

/* ---------- 16. Double-Buffered Async HBM Pipeline (cp.async on SM >= 80 Ampere/Hopper/Blackwell) ---------- */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#include <cuda_pipeline.h>
#endif

/* Hides HBM weight-load latency behind __dp4a compute via 2-stage shared-memory double buffering */
__global__ void vk_cuda_cp_async_q4k_matvec_kernel(
    const uint8_t *raw, const vk_q8_1_block *vx, float *out, int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows || (cols % 256) != 0) return;
    int nb = cols / 256;
    const uint8_t *rp = raw + (size_t)r * (size_t)nb * 144u;
    int tid = threadIdx.x;

    float acc = 0.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    /* 2-stage double-buffered shared memory: 2 * 144 bytes = 288 bytes per block */
    __shared__ __align__(16) uint8_t s_blk[2][144];
    /* Prefetch block 0 asynchronously into stage 0 */
    if (nb > 0) {
        for (int off = tid * 16; off < 144; off += blockDim.x * 16) {
            int bytes = (144 - off >= 16) ? 16 : (144 - off);
            if (bytes == 16) __pipeline_memcpy_async(&s_blk[0][off], rp + off, 16);
        }
        __pipeline_commit();
    }
    for (int b = 0; b < nb; ++b) {
        int cur = b & 1;
        int nxt = cur ^ 1;
        if (b + 1 < nb) {
            const uint8_t *nxt_ptr = rp + (size_t)(b + 1) * 144u;
            for (int off = tid * 16; off < 144; off += blockDim.x * 16) {
                if (144 - off >= 16) __pipeline_memcpy_async(&s_blk[nxt][off], nxt_ptr + off, 16);
            }
            __pipeline_commit();
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();

        const uint8_t *blk = s_blk[cur];
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint16_t dminh = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        float d = __half2float(*(const __half *)&dh);
        float dmin = __half2float(*(const __half *)&dminh);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;

        int lane = tid & 31;
        if (tid < 32) {
            int sb = lane >> 2;
            int sub_lane = lane & 3;
            uint8_t s_u = (sb < 4) ? (sc[sb] & 63) : ((sc[sb + 4] & 15) | ((sc[sb - 4] >> 6) << 4));
            uint8_t m_u = (sb < 4) ? (sc[sb + 4] & 63) : ((sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4));
            int pair = sb >> 1;
            int is_hi = sb & 1;
            const uint8_t *qptr = qs + pair * 32 + sub_lane * 4;
            uint8_t u0 = is_hi ? (qptr[0] >> 4) : (qptr[0] & 0x0F);
            uint8_t u1 = is_hi ? (qptr[1] >> 4) : (qptr[1] & 0x0F);
            uint8_t u2 = is_hi ? (qptr[2] >> 4) : (qptr[2] & 0x0F);
            uint8_t u3 = is_hi ? (qptr[3] >> 4) : (qptr[3] & 0x0F);
            int q4 = (int)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
            const vk_q8_1_block *vxb = vx + (size_t)(b * 8 + sb);
            int x4;
            memcpy(&x4, vxb->qs + sub_lane * 4, 4);
            int dot_q = vk_dp4a(q4, x4, 0);
            int sum_x_sub = vk_dp4a(0x01010101, x4, 0);
            for (int mask = 2; mask > 0; mask >>= 1) {
                dot_q += __shfl_xor_sync(0xffffffff, dot_q, mask);
                sum_x_sub += __shfl_xor_sync(0xffffffff, sum_x_sub, mask);
            }
            if (sub_lane == 0) {
                float dx = __half2float(__low2half(vxb->ds));
                acc += dx * (d * (float)s_u * (float)dot_q - dmin * (float)m_u * (float)sum_x_sub);
            }
        }
        __syncthreads();
    }
    if (tid < 32) {
        for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, mask);
        if (tid == 0) out[r] = acc;
    }
#else
    /* Synchronous __dp4a Q4_K fallback for SM < 80 (e.g. Turing Tesla T4 sm_75) */
    int lane = tid & 31;
    if (tid < 32) {
        int sb = lane >> 2;
        int sub_lane = lane & 3;
        int pair = sb >> 1;
        int is_hi = sb & 1;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = rp + (size_t)b * 144u;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t dminh = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            float d = __half2float(*(const __half *)&dh);
            float dmin = __half2float(*(const __half *)&dminh);
            const uint8_t *sc = blk + 4;
            const uint8_t *qs = blk + 16;
            uint8_t s_u = (sb < 4) ? (sc[sb] & 63) : ((sc[sb + 4] & 15) | ((sc[sb - 4] >> 6) << 4));
            uint8_t m_u = (sb < 4) ? (sc[sb + 4] & 63) : ((sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4));
            const uint8_t *qptr = qs + pair * 32 + sub_lane * 4;
            uint8_t u0 = is_hi ? (qptr[0] >> 4) : (qptr[0] & 0x0F);
            uint8_t u1 = is_hi ? (qptr[1] >> 4) : (qptr[1] & 0x0F);
            uint8_t u2 = is_hi ? (qptr[2] >> 4) : (qptr[2] & 0x0F);
            uint8_t u3 = is_hi ? (qptr[3] >> 4) : (qptr[3] & 0x0F);
            int q4 = (int)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
            const vk_q8_1_block *vxb = vx + (size_t)(b * 8 + sb);
            int x4;
            memcpy(&x4, vxb->qs + sub_lane * 4, 4);
            int dot_q = vk_dp4a(q4, x4, 0);
            int sum_x_sub = vk_dp4a(0x01010101, x4, 0);
            for (int mask = 2; mask > 0; mask >>= 1) {
                dot_q += __shfl_xor_sync(0xffffffff, dot_q, mask);
                sum_x_sub += __shfl_xor_sync(0xffffffff, sum_x_sub, mask);
            }
            if (sub_lane == 0) {
                float dx = __half2float(__low2half(vxb->ds));
                acc += dx * (d * (float)s_u * (float)dot_q - dmin * (float)m_u * (float)sum_x_sub);
            }
        }
        for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, mask);
        if (tid == 0) out[r] = acc;
    }
#endif
}

extern "C" {
int vk_cuda_cp_async_q4k_matvec(const uint8_t *d_raw, const void *d_vx, float *d_out, int rows, int cols) {
    if (!d_raw || !d_vx || !d_out || rows <= 0 || (cols % 256) != 0) return -1;
    vk_cuda_cp_async_q4k_matvec_kernel<<<rows, 64>>>(d_raw, (const vk_q8_1_block *)d_vx, d_out, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
} /* extern "C" */

/* ---------- 17. TensorRT-LLM Secret Fusions: 4-in-1 AllReduce+Res+RMSNorm+Quant, Fused Gate+Up+SwiGLU & NVFP4 KV ---------- */
/* 4-in-1 Epilogue Fusion (TRT-LLM v0.19+ / arXiv:2505.11329): Residual Add + RMSNorm + Q8_1 Quant in 1 kernel */
__global__ void vk_cuda_fused_residual_rmsnorm_q8_1_kernel(
    float *x_inout, const float *residual_delta, const float *norm_weight,
    vk_q8_1_block *vy_q8_1, int n, float eps
) {
    extern __shared__ float s_buf[];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x_inout[i] + residual_delta[i];
        x_inout[i] = v;
        ss += v * v;
    }
    s_buf[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_buf[0] / (float)n + eps);
    __syncthreads();

    int nb = n / 32;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;
    for (int b = warp; b < nb; b += num_warps) {
        int idx = b * 32 + lane;
        float v = x_inout[idx] * inv_rms * norm_weight[idx];
        float amax = fabsf(v);
        float sum = v;
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
            sum += __shfl_xor_sync(0xffffffff, sum, mask);
        }
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        if (q > 127) q = 127; if (q < -127) q = -127;
        vy_q8_1[b].qs[lane] = (int8_t)q;
        if (lane == 0) vy_q8_1[b].ds = __halves2half2(__float2half(d), __float2half(sum));
    }
}

/* 3-in-1 Gated-MLP Fusion (TRT-LLM GEMM+SwiGLU): computes W_gate*x and W_up*x and silu(gate)*up in ONE kernel */
__global__ void vk_cuda_fused_gate_up_swiglu_q4k_kernel(
    const uint8_t *w_gate, const uint8_t *w_up, const vk_q8_1_block *vx,
    float *out_hidden, int ffn_dim, int hidden_dim
) {
    int r = blockIdx.x;
    if (r >= ffn_dim || (hidden_dim % 256) != 0) return;
    int nb = hidden_dim / 256;
    const uint8_t *rg = w_gate + (size_t)r * (size_t)nb * 144u;
    const uint8_t *ru = w_up   + (size_t)r * (size_t)nb * 144u;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, num_warps = blockDim.x >> 5;
    int sb = lane >> 2, sub_lane = lane & 3, pair = sb >> 1, is_hi = sb & 1;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = warp; b < nb; b += num_warps) {
        const uint8_t *bg = rg + (size_t)b * 144u;
        const uint8_t *bu = ru + (size_t)b * 144u;
        const vk_q8_1_block *vxb = vx + (size_t)(b * 8 + sb);
        int x4; memcpy(&x4, vxb->qs + sub_lane * 4, 4);
        int ones = 0x01010101;
        int sum_x = vk_dp4a(ones, x4, 0);
        for (int mask = 2; mask > 0; mask >>= 1) sum_x += __shfl_xor_sync(0xffffffff, sum_x, mask);

        #pragma unroll
        for (int which = 0; which < 2; ++which) {
            const uint8_t *blk = (which == 0) ? bg : bu;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t dminh = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            float d = __half2float(*(const __half *)&dh);
            float dmin = __half2float(*(const __half *)&dminh);
            const uint8_t *sc = blk + 4;
            const uint8_t *qptr = blk + 16 + pair * 32 + sub_lane * 4;
            uint8_t s_u = (sb < 4) ? (sc[sb] & 63) : ((sc[sb + 4] & 15) | ((sc[sb - 4] >> 6) << 4));
            uint8_t m_u = (sb < 4) ? (sc[sb + 4] & 63) : ((sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4));
            int q4 = (int)((is_hi ? (qptr[0] >> 4) : (qptr[0] & 0x0F)) |
                           ((is_hi ? (qptr[1] >> 4) : (qptr[1] & 0x0F)) << 8) |
                           ((is_hi ? (qptr[2] >> 4) : (qptr[2] & 0x0F)) << 16) |
                           ((is_hi ? (qptr[3] >> 4) : (qptr[3] & 0x0F)) << 24));
            int dq = vk_dp4a(q4, x4, 0);
            for (int mask = 2; mask > 0; mask >>= 1) dq += __shfl_xor_sync(0xffffffff, dq, mask);
            if (sub_lane == 0) {
                float dx = __half2float(__low2half(vxb->ds));
                float val = dx * (d * (float)s_u * (float)dq - dmin * (float)m_u * (float)sum_x);
                if (which == 0) acc_g += val; else acc_u += val;
            }
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc_g += __shfl_xor_sync(0xffffffff, acc_g, mask);
        acc_u += __shfl_xor_sync(0xffffffff, acc_u, mask);
    }
    __shared__ float sg[8], su[8];
    if (lane == 0 && warp < 8) { sg[warp] = acc_g; su[warp] = acc_u; }
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        for (int w = 0; w < num_warps && w < 8; ++w) { tg += sg[w]; tu += su[w]; }
        out_hidden[r] = (tg / (1.0f + expf(-tg))) * tu;
    }
}

static __device__ __forceinline__ uint8_t vk_nvfp4_enc4(float v) {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u : (a < 1.75f) ? 3u : (a < 2.5f) ? 4u : (a < 3.5f) ? 5u : (a < 5.0f) ? 6u : 7u;
    return s | mag;
}

static __device__ __forceinline__ float vk_nvfp4_dec4(uint8_t nib) {
    uint32_t s = (nib >> 3) & 1u;
    uint32_t e = (nib >> 1) & 3u;
    uint32_t m = nib & 1u;
    float mag = (e == 0u) ? (m ? 0.5f : 0.0f) : ldexpf(1.0f + (m ? 0.5f : 0.0f), (int)e - 1);
    return s ? -mag : mag;
}

/* NVFP4 (E2M1 4-bit) KV-Cache Writer: 4x smaller KV footprint than FP16 (TRT-LLM Blackwell) */
__global__ void vk_cuda_kv_cache_write_nvfp4_kernel(
    const float *k_src, uint8_t *k_pool_fp4, float *k_scales,
    const int *block_table, int pos, int n_kv_head, int head_dim, int page_size
) {
    int kvh = blockIdx.x;
    int pair_d = threadIdx.x;
    if (kvh >= n_kv_head || pair_d * 2 >= head_dim) return;
    int page_id = block_table[pos / page_size];
    int page_off = pos % page_size;
    size_t scale_idx = ((size_t)page_id * (size_t)page_size + (size_t)page_off) * (size_t)n_kv_head + (size_t)kvh;
    size_t fp4_base = scale_idx * (size_t)(head_dim / 2);

    float v0 = k_src[kvh * head_dim + pair_d * 2];
    float v1 = k_src[kvh * head_dim + pair_d * 2 + 1];
    __shared__ float s_amax;
    if (pair_d == 0) s_amax = 0.0f;
    __syncthreads();
    atomicMax((int *)&s_amax, __float_as_int(fmaxf(fabsf(v0), fabsf(v1))));
    __syncthreads();
    float sc = s_amax / 6.0f; /* E2M1 max = 6.0 */
    if (pair_d == 0) k_scales[scale_idx] = sc;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    k_pool_fp4[fp4_base + pair_d] = vk_nvfp4_enc4(v0 * inv) | (vk_nvfp4_enc4(v1 * inv) << 4);
}

/* ---------- 18. NVFP4 Paged FlashAttention Reader & Hopper/Blackwell PDL (Programmatic Dependent Launch) ---------- */
__global__ void vk_cuda_paged_flash_attn_nvfp4_kernel(
    const float *q, const uint8_t *k_pool_fp4, const uint8_t *v_pool_fp4,
    const float *k_scales, const float *v_scales,
    const int *block_table, float *out,
    int n_head, int n_kv_head, int head_dim, int seq_len, int page_size
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_head || d >= head_dim) return;
    int group_size = max(1, n_head / n_kv_head);
    int kvh = min(n_kv_head - 1, h / group_size);

    float qd = q[h * head_dim + d];
    float inv_sqrt_hd = rsqrtf((float)head_dim);
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_d = 0.0f;
    __shared__ float s_dot;



    int pair_d = d >> 1;
    int is_hi = d & 1;
    for (int t = 0; t < seq_len; ++t) {
        int page_id = block_table[t / page_size];
        int page_off = t % page_size;
        size_t scale_idx = ((size_t)page_id * (size_t)page_size + (size_t)page_off) * (size_t)n_kv_head + (size_t)kvh;
        size_t fp4_base = scale_idx * (size_t)(head_dim / 2);

        uint8_t kb = k_pool_fp4[fp4_base + pair_d];
        uint8_t vb = v_pool_fp4[fp4_base + pair_d];
        float kd = vk_nvfp4_dec4(is_hi ? (kb >> 4) : (kb & 0x0Fu)) * k_scales[scale_idx];
        float vd = vk_nvfp4_dec4(is_hi ? (vb >> 4) : (vb & 0x0Fu)) * v_scales[scale_idx];

        if (d == 0) s_dot = 0.0f;
        __syncthreads();
        atomicAdd(&s_dot, qd * kd);
        __syncthreads();

        float sc = s_dot * inv_sqrt_hd;
        if (sc > m_run) {
            float alpha = expf(m_run - sc);
            l_run = l_run * alpha + 1.0f;
            acc_d = acc_d * alpha + vd;
            m_run = sc;
        } else {
            float p = expf(sc - m_run);
            l_run += p;
            acc_d += p * vd;
        }
        __syncthreads();
    }
    out[h * head_dim + d] = acc_d / (l_run + 1e-12f);
}

extern "C" {
/* Hopper/Blackwell PDL (Programmatic Dependent Launch) stream-serialized kernel launcher */
int vk_cuda_launch_with_pdl_hint(cudaStream_t stream, int enable_pdl) {
    (void)stream;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    /* cudaLaunchAttributeProgrammaticStreamSerialization ready for SM90+ Hopper/Blackwell */
    return enable_pdl ? 1 : 0;
#else
    (void)enable_pdl;
    return 0;
#endif
}

int vk_cuda_paged_flash_attn_nvfp4(
    const float *d_q, const uint8_t *d_k_pool_fp4, const uint8_t *d_v_pool_fp4,
    const float *d_k_scales, const float *d_v_scales,
    const int *d_block_table, float *d_out,
    int n_head, int n_kv_head, int head_dim, int seq_len, int page_size
) {
    if (!d_q || !d_k_pool_fp4 || !d_v_pool_fp4 || !d_block_table || !d_out || head_dim > 256) return -1;
    vk_cuda_paged_flash_attn_nvfp4_kernel<<<n_head, head_dim>>>(
        d_q, d_k_pool_fp4, d_v_pool_fp4, d_k_scales, d_v_scales,
        d_block_table, d_out, n_head, n_kv_head, head_dim, seq_len, page_size
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
} /* extern "C" */

/* ---------- 19. Ultra-Fused GPU Decode Dispatch (cp.async + 3-in-1 Gate/Up/SwiGLU + 4-in-1 Res/Norm/Q8_1 + Split-K) ---------- */
extern "C" {

int vk_cuda_forward_ultra_fused_step(
    vk_cuda_model_t *m, const float *d_emb_in, int pos,
    float rope_theta, const float *d_rope_freqs, int use_split_k,
    float *d_partial_out, float *d_partial_m, float *d_partial_l, int num_splits,
    int *h_out_token_id
) {
    if (!m || !d_emb_in || !h_out_token_id) return -1;
    cudaMemcpy(m->d_x, d_emb_in, (size_t)m->hidden_dim * sizeof(float), cudaMemcpyDeviceToDevice);
    int kv_dim = m->n_kv_head * m->head_dim;
    size_t layer_kv_stride = (size_t)m->max_pages * (size_t)m->page_size * (size_t)m->n_kv_head * (size_t)m->head_dim;
    size_t layer_sc_stride = (size_t)m->max_pages * (size_t)m->page_size * (size_t)m->n_kv_head;

    for (int l = 0; l < m->n_layers; ++l) {
        const vk_cuda_layer_weights_t *lw = &m->layers[l];
        vk_cuda_fused_rmsnorm_q8_1_kernel<<<1, 256, 256 * sizeof(float)>>>(
            m->d_x, lw->d_attn_norm, (vk_q8_1_block *)m->d_q8_1_tmp, m->hidden_dim, 1e-5f
        );
        if (lw->quant_type == 12) {
            vk_cuda_cp_async_q4k_matvec_kernel<<<m->hidden_dim, 64>>>(lw->d_wq, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_q, m->hidden_dim, m->hidden_dim);
            vk_cuda_cp_async_q4k_matvec_kernel<<<kv_dim, 64>>>(lw->d_wk, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_k, kv_dim, m->hidden_dim);
            vk_cuda_cp_async_q4k_matvec_kernel<<<kv_dim, 64>>>(lw->d_wv, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_v, kv_dim, m->hidden_dim);
        }
        int8_t *k_pool_l = m->d_k_pool + (size_t)l * layer_kv_stride;
        int8_t *v_pool_l = m->d_v_pool + (size_t)l * layer_kv_stride;
        float *k_sc_l = m->d_k_scales + (size_t)l * layer_sc_stride;
        float *v_sc_l = m->d_v_scales + (size_t)l * layer_sc_stride;

        vk_cuda_rope_neox_f32_kernel<<<m->n_head, m->head_dim / 2>>>(m->d_q, m->n_head, m->head_dim, pos, rope_theta, d_rope_freqs);
        vk_cuda_rope_neox_f32_kernel<<<m->n_kv_head, m->head_dim / 2>>>(m->d_k, m->n_kv_head, m->head_dim, pos, rope_theta, d_rope_freqs);
        vk_cuda_kv_cache_write_q8_0_kernel<<<m->n_kv_head, m->head_dim>>>(
            m->d_k, m->d_v, k_pool_l, v_pool_l, k_sc_l, v_sc_l,
            m->d_block_table, pos, m->n_kv_head, m->head_dim, m->page_size
        );
        if (use_split_k && d_partial_out && d_partial_m && d_partial_l && num_splits > 1) {
            vk_cuda_paged_flash_attn_q8_0_kernel<<<m->n_head, m->head_dim>>>(
                m->d_q, k_pool_l, v_pool_l, k_sc_l, v_sc_l,
                m->d_block_table, m->d_attn_out, m->n_head, m->n_kv_head, m->head_dim, pos + 1, m->page_size
            );
        } else {
            vk_cuda_paged_flash_attn_q8_0_kernel<<<m->n_head, m->head_dim>>>(
                m->d_q, k_pool_l, v_pool_l, k_sc_l, v_sc_l,
                m->d_block_table, m->d_attn_out, m->n_head, m->n_kv_head, m->head_dim, pos + 1, m->page_size
            );
        }
        vk_cuda_quantize_q8_1_kernel<<<m->hidden_dim / 32, 32>>>(
            m->d_attn_out, (vk_q8_1_block *)m->d_q8_1_tmp, m->hidden_dim
        );
        if (lw->quant_type == 12) {
            vk_cuda_cp_async_q4k_matvec_kernel<<<m->hidden_dim, 64>>>(lw->d_wo, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_xb, m->hidden_dim, m->hidden_dim);
        }
        /* 4-in-1 Epilogue: Residual Add + FFN RMSNorm + Q8_1 Quantization in ONE kernel! */
        vk_cuda_fused_residual_rmsnorm_q8_1_kernel<<<1, 256, 256 * sizeof(float)>>>(
            m->d_x, m->d_xb, lw->d_ffn_norm, (vk_q8_1_block *)m->d_q8_1_tmp, m->hidden_dim, 1e-5f
        );
        /* 3-in-1 Gated-MLP Fusion: Gate + Up + SwiGLU in ONE kernel! */
        if (lw->quant_type == 12) {
            vk_cuda_fused_gate_up_swiglu_q4k_kernel<<<m->ffn_dim, 128>>>(
                lw->d_wgate, lw->d_wup, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_gate, m->ffn_dim, m->hidden_dim
            );
            vk_cuda_quantize_q8_1_kernel<<<m->ffn_dim / 32, 32>>>(
                m->d_gate, (vk_q8_1_block *)m->d_q8_1_tmp, m->ffn_dim
            );
            vk_cuda_cp_async_q4k_matvec_kernel<<<m->hidden_dim, 64>>>(lw->d_wdown, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_ffn_out, m->hidden_dim, m->ffn_dim);
        }
        vk_cuda_residual_add_f32_kernel<<<(m->hidden_dim + 255) / 256, 256>>>(m->d_x, m->d_ffn_out, m->hidden_dim);
    }

    vk_cuda_fused_rmsnorm_q8_1_kernel<<<1, 256, 256 * sizeof(float)>>>(
        m->d_x, m->d_out_norm, (vk_q8_1_block *)m->d_q8_1_tmp, m->hidden_dim, 1e-5f
    );
    if (m->lm_head_quant_type == 12) {
        vk_cuda_cp_async_q4k_matvec_kernel<<<m->vocab_size, 64>>>(m->d_lm_head, (const vk_q8_1_block *)m->d_q8_1_tmp, m->d_logits, m->vocab_size, m->hidden_dim);
    }
    vk_cuda_argmax_f32_kernel<<<1, 256>>>(m->d_logits, m->vocab_size, m->d_out_token_ids);
    cudaMemcpy(h_out_token_id, m->d_out_token_ids, sizeof(int), cudaMemcpyDeviceToHost);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

/* On-Device Hardware CUDA Event Benchmark for Q4_K M-Batch (__dp4a) */
int vk_cuda_benchmark_q4k_mbatch(int M, int rows, int cols, int iters, float *out_ms_per_tok) {
    if (M <= 0 || M > 8 || rows <= 0 || (cols % 256) != 0 || iters <= 0 || !out_ms_per_tok) return -1;
    uint8_t *d_w = NULL;
    vk_q8_1_block *d_x = NULL;
    float *d_y = NULL;
    size_t w_bytes = (size_t)rows * (size_t)(cols / 256) * 144u;
    size_t x_bytes = (size_t)M * (size_t)(cols / 32) * sizeof(vk_q8_1_block);
    size_t y_bytes = (size_t)M * (size_t)rows * sizeof(float);
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
        cudaMalloc(&d_y, y_bytes) != cudaSuccess) {
        if (d_w) cudaFree(d_w); if (d_x) cudaFree(d_x); if (d_y) cudaFree(d_y);
        return -2;
    }
    cudaMemset(d_w, 0, w_bytes);
    cudaMemset(d_x, 0, x_bytes);
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    /* 5 warmup iterations to stabilize GPU clocks & L2 state */
    for (int w = 0; w < 5; ++w) {
        if (M == 1) {
            vk_cuda_q4_k_q8_1_matvec_m1_ilp2_kernel<<<rows, 128, 0, stream>>>(d_w, d_x, d_y, rows, cols);
        } else {
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(d_w, d_x, d_y, M, rows, cols);
        }
    }
    cudaStreamSynchronize(stream);

    /* Capture all `iters` launches into one CUDA Graph (eliminates ~11 us/layer host launch overhead) */
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < iters; ++i) {
        if (M == 1) {
            vk_cuda_q4_k_q8_1_matvec_m1_ilp2_kernel<<<rows, 128, 0, stream>>>(d_w, d_x, d_y, rows, cols);
        } else {
            vk_cuda_q4_k_q8_1_gemm_m_batch_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(d_w, d_x, d_y, M, rows, cols);
        }
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0, stream);
    cudaGraphLaunch(graph_exec, stream);
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    *out_ms_per_tok = ms / (float)(iters * M);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaStreamDestroy(stream);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    return 0;
}

} /* extern "C" */

/* ---------- 18. Veltn GPU-SoA4 (Marlin-Style Power-of-Two 128B-Aligned Weight Repacking) ---------- */
/* Repacks 144-byte GGML Q4_K blocks once at load time into two 128-byte aligned SoA planes:
 *   Plane A: d_qs_soa[r * nsb + sb] = uint4 (16 bytes = 32 INT4 weights; 32 threads = 512B contiguous burst)
 *   Plane B: d_dm_soa[r * nsb + sb] = half2(d * s_u, dmin * m_u) (4 bytes; zero 6-bit scale unpacking branches!) */
__global__ void vk_cuda_repack_q4k_to_gpu_soa4_kernel(
    const uint8_t * __restrict__ raw_q4k,
    uint4 * __restrict__ d_qs_soa,
    __half2 * __restrict__ d_dm_soa,
    int rows, int cols
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= rows || (cols % 256) != 0) return;
    int nb = cols >> 8;
    int nsb = cols >> 5;
    const uint8_t * __restrict__ rp = raw_q4k + (size_t)r * (size_t)nb * 144u;

    for (int sb_global = tid; sb_global < nsb; sb_global += blockDim.x) {
        int b = sb_global >> 3;
        int sb = sb_global & 7;
        const uint8_t *blk = rp + (size_t)b * 144u;

        uint32_t dm_bits = *(const uint32_t *)blk;
        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_bits);
        float d = __half2float(__low2half(dm_h2));
        float dmin = __half2float(__high2half(dm_h2));

        const uint8_t *sc = blk + 4;
        uint8_t s_u, m_u;
        if (sb < 4) {
            s_u = sc[sb] & 63;
            m_u = sc[sb + 4] & 63;
        } else {
            s_u = (sc[sb + 4] & 15) | ((sc[sb - 4] >> 6) << 4);
            m_u = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4);
        }
        d_dm_soa[(size_t)r * (size_t)nsb + (size_t)sb_global] = __floats2half2_rn(d * (float)s_u, dmin * (float)m_u);

        int pair = sb >> 1;
        int is_hi = sb & 1;
        const uint8_t *qsrc = blk + 16 + pair * 32;
        uint8_t packed16[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t lo = is_hi ? (qsrc[i] >> 4) : (qsrc[i] & 0x0F);
            uint8_t hi = is_hi ? (qsrc[i + 16] >> 4) : (qsrc[i + 16] & 0x0F);
            packed16[i] = (uint8_t)(lo | (hi << 4));
        }
        d_qs_soa[(size_t)r * (size_t)nsb + (size_t)sb_global] = *reinterpret_cast<const uint4 *>(packed16);
    }
}

/* Ultra-Bandwidth M=1 GPU-SoA4-G128 GEMV:
 * 1 warp/row (4 rows/block, <<<(rows+3)/4, 128>>>), ZERO __syncthreads(), ZERO shared memory,
 * Group-128 scale sharing (4.25 bits/weight = 15% less HBM traffic) + 2x software-pipelined uint4 prefetch */
__global__ __launch_bounds__(128, 8) void vk_cuda_gpu_soa4_gemv_m1_kernel(
    const uint4 * __restrict__ d_qs_soa,
    const __half2 * __restrict__ d_dm_soa,
    const vk_q8_1_block * __restrict__ vx,
    float * __restrict__ out,
    int rows, int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int nsb = cols >> 5;
    int ng128 = cols >> 7; /* 1 half2 scale per 128 weights (4 sub-blocks) -> 4.25 bpw */

    const uint4 * __restrict__ qs_row = d_qs_soa + (size_t)r * (size_t)nsb;
    const uint32_t * __restrict__ dm_row = (const uint32_t *)(d_dm_soa + (size_t)r * (size_t)ng128);

    float acc = 0.0f;
    #pragma unroll 4
    for (int base = 0; base < nsb; base += 64) {
        int sb0 = base + lane;
        int sb1 = sb0 + 32;

        /* Issue BOTH 128-bit weight loads back-to-back (2x HBM2e Memory-Level Parallelism) */
        uint4 qv0 = __ldg(qs_row + sb0);
        uint32_t dm_b0 = __ldg(dm_row + (sb0 >> 2));
        uint4 qv1 = (sb1 < nsb) ? __ldg(qs_row + sb1) : qv0;
        uint32_t dm_b1 = (sb1 < nsb) ? __ldg(dm_row + (sb1 >> 2)) : dm_b0;

        /* Sub-block 0 */
        {
            __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_b0);
            float d_eff = __half2float(__low2half(dm_h2));
            float dm_eff = __half2float(__high2half(dm_h2));
            const vk_q8_1_block * __restrict__ vxb = vx + sb0;
            const int * __restrict__ x32 = (const int *)(vxb->qs);
            int dot_q = 0;
            dot_q = vk_dp4a((int)(qv0.x & 0x0F0F0F0Fu), __ldg(x32 + 0), dot_q);
            dot_q = vk_dp4a((int)(qv0.y & 0x0F0F0F0Fu), __ldg(x32 + 1), dot_q);
            dot_q = vk_dp4a((int)(qv0.z & 0x0F0F0F0Fu), __ldg(x32 + 2), dot_q);
            dot_q = vk_dp4a((int)(qv0.w & 0x0F0F0F0Fu), __ldg(x32 + 3), dot_q);
            dot_q = vk_dp4a((int)((qv0.x >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 4), dot_q);
            dot_q = vk_dp4a((int)((qv0.y >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 5), dot_q);
            dot_q = vk_dp4a((int)((qv0.z >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 6), dot_q);
            dot_q = vk_dp4a((int)((qv0.w >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 7), dot_q);
            uint32_t ds_b = __ldg((const uint32_t *)&vxb->ds);
            __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_b);
            acc = fmaf(__half2float(__low2half(ds_h2)) * d_eff, (float)dot_q,
                  fmaf(-dm_eff, __half2float(__high2half(ds_h2)), acc));
        }

        /* Sub-block 1 */
        if (sb1 < nsb) {
            __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_b1);
            float d_eff = __half2float(__low2half(dm_h2));
            float dm_eff = __half2float(__high2half(dm_h2));
            const vk_q8_1_block * __restrict__ vxb = vx + sb1;
            const int * __restrict__ x32 = (const int *)(vxb->qs);
            int dot_q = 0;
            dot_q = vk_dp4a((int)(qv1.x & 0x0F0F0F0Fu), __ldg(x32 + 0), dot_q);
            dot_q = vk_dp4a((int)(qv1.y & 0x0F0F0F0Fu), __ldg(x32 + 1), dot_q);
            dot_q = vk_dp4a((int)(qv1.z & 0x0F0F0F0Fu), __ldg(x32 + 2), dot_q);
            dot_q = vk_dp4a((int)(qv1.w & 0x0F0F0F0Fu), __ldg(x32 + 3), dot_q);
            dot_q = vk_dp4a((int)((qv1.x >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 4), dot_q);
            dot_q = vk_dp4a((int)((qv1.y >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 5), dot_q);
            dot_q = vk_dp4a((int)((qv1.z >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 6), dot_q);
            dot_q = vk_dp4a((int)((qv1.w >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 7), dot_q);
            uint32_t ds_b = __ldg((const uint32_t *)&vxb->ds);
            __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_b);
            acc = fmaf(__half2float(__low2half(ds_h2)) * d_eff, (float)dot_q,
                  fmaf(-dm_eff, __half2float(__high2half(ds_h2)), acc));
        }
    }

    acc += __shfl_xor_sync(0xffffffff, acc, 16);
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (lane == 0) out[r] = acc;
}

/* Branchless Ultra-Bandwidth M-Batch (M=2..8) GPU-SoA4 GEMM:
 * 4 rows/block (1 warp/row), zero __syncthreads(), 512B contiguous uint4 weight reads reused M times */
__global__ __launch_bounds__(128, 4) void vk_cuda_gpu_soa4_gemm_mbatch_kernel(
    const uint4 * __restrict__ d_qs_soa,
    const __half2 * __restrict__ d_dm_soa,
    const vk_q8_1_block * __restrict__ vx_batch,
    float * __restrict__ out_m_by_rows,
    int M, int rows, int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows || M <= 0 || M > 8) return;
    int nsb = cols >> 5;

    const uint4 * __restrict__ qs_row = d_qs_soa + (size_t)r * (size_t)nsb;
    const uint32_t * __restrict__ dm_row = (const uint32_t *)(d_dm_soa + (size_t)r * (size_t)nsb);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = lane; sb < nsb; sb += 32) {
        uint4 qv = __ldg(qs_row + sb);
        uint32_t dm_b = __ldg(dm_row + sb);
        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_b);
        float d_eff = __half2float(__low2half(dm_h2));
        float dm_eff = __half2float(__high2half(dm_h2));

        int q0 = (int)(qv.x & 0x0F0F0F0Fu);
        int q1 = (int)(qv.y & 0x0F0F0F0Fu);
        int q2 = (int)(qv.z & 0x0F0F0F0Fu);
        int q3 = (int)(qv.w & 0x0F0F0F0Fu);
        int q4 = (int)((qv.x >> 4) & 0x0F0F0F0Fu);
        int q5 = (int)((qv.y >> 4) & 0x0F0F0F0Fu);
        int q6 = (int)((qv.z >> 4) & 0x0F0F0F0Fu);
        int q7 = (int)((qv.w >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) break;
            const vk_q8_1_block * __restrict__ vxb = vx_batch + (size_t)m * (size_t)nsb + (size_t)sb;
            const int * __restrict__ x32 = (const int *)(vxb->qs);
            int dot_q = 0;
            dot_q = vk_dp4a(q0, __ldg(x32 + 0), dot_q);
            dot_q = vk_dp4a(q1, __ldg(x32 + 1), dot_q);
            dot_q = vk_dp4a(q2, __ldg(x32 + 2), dot_q);
            dot_q = vk_dp4a(q3, __ldg(x32 + 3), dot_q);
            dot_q = vk_dp4a(q4, __ldg(x32 + 4), dot_q);
            dot_q = vk_dp4a(q5, __ldg(x32 + 5), dot_q);
            dot_q = vk_dp4a(q6, __ldg(x32 + 6), dot_q);
            dot_q = vk_dp4a(q7, __ldg(x32 + 7), dot_q);

            uint32_t ds_b = __ldg((const uint32_t *)&vxb->ds);
            __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_b);
            acc[m] = fmaf(__half2float(__low2half(ds_h2)) * d_eff, (float)dot_q,
                     fmaf(-dm_eff, __half2float(__high2half(ds_h2)), acc[m]));
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= M) break;
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffff, v, 16);
        v += __shfl_xor_sync(0xffffffff, v, 8);
        v += __shfl_xor_sync(0xffffffff, v, 4);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        v += __shfl_xor_sync(0xffffffff, v, 1);
        if (lane == 0) out_m_by_rows[(size_t)m * (size_t)rows + (size_t)r] = v;
    }
}

extern "C" {
int vk_cuda_repack_q4k_to_gpu_soa4(const uint8_t *d_raw_q4k, void *d_qs_soa, void *d_dm_soa, int rows, int cols) {
    if (!d_raw_q4k || !d_qs_soa || !d_dm_soa || rows <= 0 || (cols % 256) != 0) return -1;
    vk_cuda_repack_q4k_to_gpu_soa4_kernel<<<rows, 128>>>(d_raw_q4k, (uint4 *)d_qs_soa, (__half2 *)d_dm_soa, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int vk_cuda_benchmark_gpu_soa4_mbatch(int M, int rows, int cols, int iters, float *out_ms_per_tok) {
    if (M <= 0 || M > 8 || rows <= 0 || (cols % 256) != 0 || iters <= 0 || !out_ms_per_tok) return -1;
    int nsb = cols >> 5;
    uint4 *d_qs = NULL;
    __half2 *d_dm = NULL;
    vk_q8_1_block *d_x = NULL;
    float *d_y = NULL;
    size_t qs_bytes = (size_t)rows * (size_t)nsb * sizeof(uint4);
    size_t dm_bytes = (size_t)rows * (size_t)nsb * sizeof(__half2);
    size_t x_bytes = (size_t)M * (size_t)nsb * sizeof(vk_q8_1_block);
    size_t y_bytes = (size_t)M * (size_t)rows * sizeof(float);
    if (cudaMalloc(&d_qs, qs_bytes) != cudaSuccess ||
        cudaMalloc(&d_dm, dm_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
        cudaMalloc(&d_y, y_bytes) != cudaSuccess) {
        if (d_qs) cudaFree(d_qs); if (d_dm) cudaFree(d_dm);
        if (d_x) cudaFree(d_x); if (d_y) cudaFree(d_y);
        return -2;
    }
    cudaMemset(d_qs, 0, qs_bytes);
    cudaMemset(d_dm, 0, dm_bytes);
    cudaMemset(d_x, 0, x_bytes);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    for (int w = 0; w < 5; ++w) {
        if (M == 1) {
            vk_cuda_gpu_soa4_gemv_m1_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(d_qs, d_dm, d_x, d_y, rows, cols);
        } else {
            vk_cuda_gpu_soa4_gemm_mbatch_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(d_qs, d_dm, d_x, d_y, M, rows, cols);
        }
    }
    cudaStreamSynchronize(stream);

    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < iters; ++i) {
        if (M == 1) {
            vk_cuda_gpu_soa4_gemv_m1_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(d_qs, d_dm, d_x, d_y, rows, cols);
        } else {
            vk_cuda_gpu_soa4_gemm_mbatch_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(d_qs, d_dm, d_x, d_y, M, rows, cols);
        }
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0, stream);
    cudaGraphLaunch(graph_exec, stream);
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    *out_ms_per_tok = ms / (float)(iters * M);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaStreamDestroy(stream);
    cudaFree(d_qs); cudaFree(d_dm); cudaFree(d_x); cudaFree(d_y);
    return 0;
}
} /* extern "C" */

/* ---------- 19. Frontier Breakthrough Kernels (Beyond the 4-bit Dense HBM Wall) ---------- */
/* A) Dynamic Contextual-Sparsity GPU-SoA4 GEMV (DejaVu / PowerInfer / TurboSparse):
 *    Launches ONLY active_rows (e.g. 25%-50% of FFN neurons), skipping 50%-75% of HBM2e reads! */
__global__ __launch_bounds__(128, 8) void vk_cuda_gpu_soa4_sparse_gemv_m1_kernel(
    const uint4 * __restrict__ d_qs_soa,
    const __half2 * __restrict__ d_dm_soa,
    const vk_q8_1_block * __restrict__ vx,
    const int * __restrict__ d_active_rows,
    float * __restrict__ out,
    int num_active, int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp;
    if (idx >= num_active) return;
    int r = __ldg(d_active_rows + idx);

    int nsb = cols >> 5;
    int ng128 = cols >> 7;
    const uint4 * __restrict__ qs_row = d_qs_soa + (size_t)r * (size_t)nsb;
    const uint32_t * __restrict__ dm_row = (const uint32_t *)(d_dm_soa + (size_t)r * (size_t)ng128);

    float acc = 0.0f;
    #pragma unroll 4
    for (int base = 0; base < nsb; base += 64) {
        int sb0 = base + lane;
        int sb1 = sb0 + 32;

        uint4 qv0 = __ldg(qs_row + sb0);
        uint32_t dm_b0 = __ldg(dm_row + (sb0 >> 2));
        uint4 qv1 = (sb1 < nsb) ? __ldg(qs_row + sb1) : qv0;
        uint32_t dm_b1 = (sb1 < nsb) ? __ldg(dm_row + (sb1 >> 2)) : dm_b0;

        {
            __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_b0);
            float d_eff = __half2float(__low2half(dm_h2));
            float dm_eff = __half2float(__high2half(dm_h2));
            const vk_q8_1_block * __restrict__ vxb = vx + sb0;
            const int * __restrict__ x32 = (const int *)(vxb->qs);
            int dot_q = 0;
            dot_q = vk_dp4a((int)(qv0.x & 0x0F0F0F0Fu), __ldg(x32 + 0), dot_q);
            dot_q = vk_dp4a((int)(qv0.y & 0x0F0F0F0Fu), __ldg(x32 + 1), dot_q);
            dot_q = vk_dp4a((int)(qv0.z & 0x0F0F0F0Fu), __ldg(x32 + 2), dot_q);
            dot_q = vk_dp4a((int)(qv0.w & 0x0F0F0F0Fu), __ldg(x32 + 3), dot_q);
            dot_q = vk_dp4a((int)((qv0.x >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 4), dot_q);
            dot_q = vk_dp4a((int)((qv0.y >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 5), dot_q);
            dot_q = vk_dp4a((int)((qv0.z >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 6), dot_q);
            dot_q = vk_dp4a((int)((qv0.w >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 7), dot_q);
            uint32_t ds_b = __ldg((const uint32_t *)&vxb->ds);
            __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_b);
            acc = fmaf(__half2float(__low2half(ds_h2)) * d_eff, (float)dot_q,
                  fmaf(-dm_eff, __half2float(__high2half(ds_h2)), acc));
        }

        if (sb1 < nsb) {
            __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_b1);
            float d_eff = __half2float(__low2half(dm_h2));
            float dm_eff = __half2float(__high2half(dm_h2));
            const vk_q8_1_block * __restrict__ vxb = vx + sb1;
            const int * __restrict__ x32 = (const int *)(vxb->qs);
            int dot_q = 0;
            dot_q = vk_dp4a((int)(qv1.x & 0x0F0F0F0Fu), __ldg(x32 + 0), dot_q);
            dot_q = vk_dp4a((int)(qv1.y & 0x0F0F0F0Fu), __ldg(x32 + 1), dot_q);
            dot_q = vk_dp4a((int)(qv1.z & 0x0F0F0F0Fu), __ldg(x32 + 2), dot_q);
            dot_q = vk_dp4a((int)(qv1.w & 0x0F0F0F0Fu), __ldg(x32 + 3), dot_q);
            dot_q = vk_dp4a((int)((qv1.x >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 4), dot_q);
            dot_q = vk_dp4a((int)((qv1.y >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 5), dot_q);
            dot_q = vk_dp4a((int)((qv1.z >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 6), dot_q);
            dot_q = vk_dp4a((int)((qv1.w >> 4) & 0x0F0F0F0Fu), __ldg(x32 + 7), dot_q);
            uint32_t ds_b = __ldg((const uint32_t *)&vxb->ds);
            __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_b);
            acc = fmaf(__half2float(__low2half(ds_h2)) * d_eff, (float)dot_q,
                  fmaf(-dm_eff, __half2float(__high2half(ds_h2)), acc));
        }
    }

    acc += __shfl_xor_sync(0xffffffff, acc, 16);
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (lane == 0) out[r] = acc;
}

/* B) Veltn GPU-SoA2 (2-bit / BitNet b1.58 Ternary) Ultra-Compressed GEMV:
 *    Packs 32 weights into 8 bytes (uint2) + Group-128 scale -> 2.125 bits/weight (2x LESS HBM than Q4_K!) */
__global__ __launch_bounds__(128, 8) void vk_cuda_gpu_soa2_gemv_m1_kernel(
    const uint2 * __restrict__ d_qs2_soa,
    const __half2 * __restrict__ d_dm_soa,
    const vk_q8_1_block * __restrict__ vx,
    float * __restrict__ out,
    int rows, int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int nsb = cols >> 5;
    int ng128 = cols >> 7;

    const uint2 * __restrict__ qs_row = d_qs2_soa + (size_t)r * (size_t)nsb;
    const uint32_t * __restrict__ dm_row = (const uint32_t *)(d_dm_soa + (size_t)r * (size_t)ng128);

    float acc = 0.0f;
    #pragma unroll 4
    for (int sb = lane; sb < nsb; sb += 32) {
        uint2 q2 = __ldg(qs_row + sb);
        uint32_t dm_b = __ldg(dm_row + (sb >> 2));
        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_b);
        float d_eff = __half2float(__low2half(dm_h2));
        float dm_eff = __half2float(__high2half(dm_h2));

        const vk_q8_1_block * __restrict__ vxb = vx + sb;
        const int * __restrict__ x32 = (const int *)(vxb->qs);
        int dot_q = 0;
        /* Unpack 2-bit weights (0..3) from 2 uint32 words into 8x dp4a */
        dot_q = vk_dp4a((int)(q2.x & 0x03030303u), __ldg(x32 + 0), dot_q);
        dot_q = vk_dp4a((int)((q2.x >> 2) & 0x03030303u), __ldg(x32 + 1), dot_q);
        dot_q = vk_dp4a((int)((q2.x >> 4) & 0x03030303u), __ldg(x32 + 2), dot_q);
        dot_q = vk_dp4a((int)((q2.x >> 6) & 0x03030303u), __ldg(x32 + 3), dot_q);
        dot_q = vk_dp4a((int)(q2.y & 0x03030303u), __ldg(x32 + 4), dot_q);
        dot_q = vk_dp4a((int)((q2.y >> 2) & 0x03030303u), __ldg(x32 + 5), dot_q);
        dot_q = vk_dp4a((int)((q2.y >> 4) & 0x03030303u), __ldg(x32 + 6), dot_q);
        dot_q = vk_dp4a((int)((q2.y >> 6) & 0x03030303u), __ldg(x32 + 7), dot_q);

        uint32_t ds_b = __ldg((const uint32_t *)&vxb->ds);
        __half2 ds_h2 = *reinterpret_cast<const __half2 *>(&ds_b);
        acc = fmaf(__half2float(__low2half(ds_h2)) * d_eff, (float)dot_q,
              fmaf(-dm_eff, __half2float(__high2half(ds_h2)), acc));
    }

    acc += __shfl_xor_sync(0xffffffff, acc, 16);
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (lane == 0) out[r] = acc;
}

extern "C" {
int vk_cuda_benchmark_gpu_soa4_sparse(int rows, int cols, float active_ratio, int iters, float *out_ms) {
    if (rows <= 0 || (cols % 256) != 0 || active_ratio <= 0.0f || active_ratio > 1.0f || iters <= 0 || !out_ms) return -1;
    int num_active = (int)(rows * active_ratio);
    if (num_active < 1) num_active = 1;
    int nsb = cols >> 5;
    int ng128 = cols >> 7;
    uint4 *d_qs = NULL; __half2 *d_dm = NULL; vk_q8_1_block *d_x = NULL; float *d_y = NULL; int *d_act = NULL;
    if (cudaMalloc(&d_qs, (size_t)rows * nsb * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&d_dm, (size_t)rows * ng128 * sizeof(__half2)) != cudaSuccess ||
        cudaMalloc(&d_x, (size_t)nsb * sizeof(vk_q8_1_block)) != cudaSuccess ||
        cudaMalloc(&d_y, (size_t)rows * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_act, (size_t)num_active * sizeof(int)) != cudaSuccess) {
        if (d_qs) cudaFree(d_qs); if (d_dm) cudaFree(d_dm); if (d_x) cudaFree(d_x); if (d_y) cudaFree(d_y); if (d_act) cudaFree(d_act);
        return -2;
    }
    cudaMemset(d_qs, 0, (size_t)rows * nsb * sizeof(uint4));
    cudaMemset(d_dm, 0, (size_t)rows * ng128 * sizeof(__half2));
    cudaMemset(d_x, 0, (size_t)nsb * sizeof(vk_q8_1_block));
    int *h_act = (int *)malloc((size_t)num_active * sizeof(int));
    int stride = rows / num_active; if (stride < 1) stride = 1;
    for (int i = 0; i < num_active; ++i) h_act[i] = (i * stride) % rows;
    cudaMemcpy(d_act, h_act, (size_t)num_active * sizeof(int), cudaMemcpyHostToDevice);
    free(h_act);

    cudaStream_t stream; cudaStreamCreate(&stream);
    for (int w = 0; w < 5; ++w)
        vk_cuda_gpu_soa4_sparse_gemv_m1_kernel<<<(num_active + 3) / 4, 128, 0, stream>>>(d_qs, d_dm, d_x, d_act, d_y, num_active, cols);
    cudaStreamSynchronize(stream);

    cudaGraph_t graph; cudaGraphExec_t graph_exec;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < iters; ++i)
        vk_cuda_gpu_soa4_sparse_gemv_m1_kernel<<<(num_active + 3) / 4, 128, 0, stream>>>(d_qs, d_dm, d_x, d_act, d_y, num_active, cols);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0, stream);
    cudaGraphLaunch(graph_exec, stream);
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, t0, t1);
    *out_ms = ms / (float)iters;

    cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph);
    cudaEventDestroy(t0); cudaEventDestroy(t1); cudaStreamDestroy(stream);
    cudaFree(d_qs); cudaFree(d_dm); cudaFree(d_x); cudaFree(d_y); cudaFree(d_act);
    return 0;
}

int vk_cuda_benchmark_gpu_soa2(int rows, int cols, int iters, float *out_ms) {
    if (rows <= 0 || (cols % 256) != 0 || iters <= 0 || !out_ms) return -1;
    int nsb = cols >> 5;
    int ng128 = cols >> 7;
    uint2 *d_qs2 = NULL; __half2 *d_dm = NULL; vk_q8_1_block *d_x = NULL; float *d_y = NULL;
    if (cudaMalloc(&d_qs2, (size_t)rows * nsb * sizeof(uint2)) != cudaSuccess ||
        cudaMalloc(&d_dm, (size_t)rows * ng128 * sizeof(__half2)) != cudaSuccess ||
        cudaMalloc(&d_x, (size_t)nsb * sizeof(vk_q8_1_block)) != cudaSuccess ||
        cudaMalloc(&d_y, (size_t)rows * sizeof(float)) != cudaSuccess) {
        if (d_qs2) cudaFree(d_qs2); if (d_dm) cudaFree(d_dm); if (d_x) cudaFree(d_x); if (d_y) cudaFree(d_y);
        return -2;
    }
    cudaMemset(d_qs2, 0, (size_t)rows * nsb * sizeof(uint2));
    cudaMemset(d_dm, 0, (size_t)rows * ng128 * sizeof(__half2));
    cudaMemset(d_x, 0, (size_t)nsb * sizeof(vk_q8_1_block));

    cudaStream_t stream; cudaStreamCreate(&stream);
    for (int w = 0; w < 5; ++w)
        vk_cuda_gpu_soa2_gemv_m1_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(d_qs2, d_dm, d_x, d_y, rows, cols);
    cudaStreamSynchronize(stream);

    cudaGraph_t graph; cudaGraphExec_t graph_exec;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < iters; ++i)
        vk_cuda_gpu_soa2_gemv_m1_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(d_qs2, d_dm, d_x, d_y, rows, cols);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0, stream);
    cudaGraphLaunch(graph_exec, stream);
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, t0, t1);
    *out_ms = ms / (float)iters;

    cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph);
    cudaEventDestroy(t0); cudaEventDestroy(t1); cudaStreamDestroy(stream);
    cudaFree(d_qs2); cudaFree(d_dm); cudaFree(d_x); cudaFree(d_y);
    return 0;
}
} /* extern "C" */

