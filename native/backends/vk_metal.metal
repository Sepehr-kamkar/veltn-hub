/*
 * Veltn-Core v1.1.0 — Production Apple Metal Compute Shaders (Q8_0, Q4_K, Q6_K, F32, Paged FlashAttention)
 * Compiles with: xcrun -sdk macosx metal -c native/backends/vk_metal.metal -o vk_metal.air
 *                xcrun -sdk macosx metallib vk_metal.air -o vk_metal.metallib
 * Note: Compile-verified on macOS CI; runtime speed requires Apple Silicon / Metal GPU hardware.
 */

#include <metal_stdlib>
using namespace metal;

inline float vk_metal_fp16_to_f32(ushort h) {
    return float(as_type<half>(h));
}

/* ---------- 1. Simdgroup-Parallel GGML Q8_0 (34B / 32 weights) MatVec ---------- */
kernel void vk_metal_q8_0_matvec(
    device const uchar *raw [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant int &rows [[buffer(3)]],
    constant int &cols [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r = int(gid);
    if (r >= rows) return;
    int nb = cols / 32;
    ulong row_bytes = ulong(nb) * 34ul;
    device const uchar *rp = raw + ulong(r) * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        device const uchar *blk = rp + ulong(b) * 34ul;
        ushort dh = ushort(blk[0]) | (ushort(blk[1]) << 8);
        float d = vk_metal_fp16_to_f32(dh);
        char q = as_type<char>(blk[2 + lane]);
        acc += d * float(q) * x[b * 32 + int(lane)];
    }
    acc = simd_sum(acc);
    if (lane == 0) out[r] = acc;
}

/* ---------- 2. Simdgroup-Parallel GGML Q4_K (144B / 256 weights) MatVec ---------- */
kernel void vk_metal_q4_k_matvec(
    device const uchar *raw [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant int &rows [[buffer(3)]],
    constant int &cols [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r = int(gid);
    if (r >= rows) return;
    int nb = cols / 256;
    device const uchar *rp = raw + ulong(r) * ulong(nb) * 144ul;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        device const uchar *blk = rp + ulong(b) * 144ul;
        float d = vk_metal_fp16_to_f32(ushort(blk[0]) | (ushort(blk[1]) << 8));
        float dmin = vk_metal_fp16_to_f32(ushort(blk[2]) | (ushort(blk[3]) << 8));
        device const uchar *sc = blk + 4;
        device const uchar *qs = blk + 16;
        device const float *xb = x + b * 256;

        uchar scales[8], mins[8];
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
            float d1 = d * float(scales[is]), m1 = dmin * float(mins[is]);
            float d2 = d * float(scales[is + 1]), m2 = dmin * float(mins[is + 1]);
            uchar bv = qs[g * 32 + int(lane)];
            acc += (d1 * float(bv & 0x0Fu) - m1) * xb[g * 64 + int(lane)];
            acc += (d2 * float(bv >> 4) - m2) * xb[g * 64 + 32 + int(lane)];
            is += 2;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[r] = acc;
}

/* ---------- 3. Simdgroup-Parallel GGML Q6_K (210B / 256 weights) MatVec ---------- */
kernel void vk_metal_q6_k_matvec(
    device const uchar *raw [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant int &rows [[buffer(3)]],
    constant int &cols [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r = int(gid);
    if (r >= rows) return;
    int nb = cols / 256;
    device const uchar *rp = raw + ulong(r) * ulong(nb) * 210ul;

    float acc = 0.0f;
    int is = int(lane) / 16;
    for (int b = 0; b < nb; ++b) {
        device const uchar *blk = rp + ulong(b) * 210ul;
        device const uchar *ql = blk;
        device const uchar *qh = blk + 128;
        device const char *sc = (device const char *)(blk + 192);
        float d = vk_metal_fp16_to_f32(ushort(blk[208]) | (ushort(blk[209]) << 8));
        device const float *xb = x + b * 256;

        for (int n = 0; n < 2; ++n) {
            device const uchar *qln = ql + n * 64;
            device const uchar *qhn = qh + n * 32;
            device const char *scn = sc + n * 8;
            device const float *xn = xb + n * 128;
            int l = int(lane);
            int q1 = int((qln[l] & 0x0Fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
            int q2 = int((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
            int q3 = int((qln[l] >> 4) | (((qhn[l] >> 4) & 3u) << 4)) - 32;
            int q4 = int((qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3u) << 4)) - 32;
            acc += d * float(scn[is + 0]) * float(q1) * xn[l + 0];
            acc += d * float(scn[is + 2]) * float(q2) * xn[l + 32];
            acc += d * float(scn[is + 4]) * float(q3) * xn[l + 64];
            acc += d * float(scn[is + 6]) * float(q4) * xn[l + 96];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[r] = acc;
}

/* ---------- 4. Paged KV-Cache Online-Softmax FlashAttention (Metal) ---------- */
kernel void vk_metal_paged_flash_attn_f32(
    device const float *q [[buffer(0)]],
    device const float *k_pool [[buffer(1)]],
    device const float *v_pool [[buffer(2)]],
    device const int *block_table [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant int &n_head [[buffer(5)]],
    constant int &n_kv_head [[buffer(6)]],
    constant int &head_dim [[buffer(7)]],
    constant int &seq_len [[buffer(8)]],
    constant int &page_size [[buffer(9)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]]
) {
    if (int(h) >= n_head || int(d) >= head_dim) return;
    int group_size = max(1, n_head / n_kv_head);
    int kvh = min(n_kv_head - 1, int(h) / group_size);
    float qd = q[int(h) * head_dim + int(d)];
    float inv_sqrt_hd = rsqrt(float(head_dim));

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_d = 0.0f;
    threadgroup float s_partial[256];

    for (int t = 0; t < seq_len; ++t) {
        int page_id = block_table[t / page_size];
        int page_off = t % page_size;
        ulong kv_base = ((((ulong(page_id) * ulong(page_size) + ulong(page_off)) * ulong(n_kv_head) + ulong(kvh)) * ulong(head_dim)));
        float kd = k_pool[kv_base + ulong(d)];
        float vd = v_pool[kv_base + ulong(d)];
        s_partial[d] = qd * kd;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i) dot += s_partial[i];
        float sc = dot * inv_sqrt_hd;

        if (sc > m_run) {
            float alpha = exp(m_run - sc);
            l_run = l_run * alpha + 1.0f;
            acc_d = acc_d * alpha + vd;
            m_run = sc;
        } else {
            float p = exp(sc - m_run);
            l_run += p;
            acc_d += p * vd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[int(h) * head_dim + int(d)] = acc_d / (l_run + 1e-12f);
}
