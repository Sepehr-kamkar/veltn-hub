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

/* ---------- 6. Multi-Simdgroup Threadgroup Q8_0 MatVec (High-Occupancy Apple Silicon) ---------- */
kernel void vk_metal_q8_0_matvec_tg(
    device const uchar *raw [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant int &rows [[buffer(3)]],
    constant int &cols [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]]
) {
    int r = int(gid);
    if (r >= rows) return;
    int nb = cols / 32;
    ulong row_bytes = ulong(nb) * 34ul;
    device const uchar *rp = raw + ulong(r) * row_bytes;

    threadgroup float sg_sums[8];
    float acc = 0.0f;
    for (int b = int(sg_id); b < nb; b += int(sgs_per_tg)) {
        device const uchar *blk = rp + ulong(b) * 34ul;
        ushort dh = ushort(blk[0]) | (ushort(blk[1]) << 8);
        float d = vk_metal_fp16_to_f32(dh);
        char q = as_type<char>(blk[2 + lane]);
        acc += d * float(q) * x[b * 32 + int(lane)];
    }
    acc = simd_sum(acc);
    if (lane == 0 && sg_id < 8) sg_sums[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float v = (lane < sgs_per_tg) ? sg_sums[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) out[r] = v;
    }
}

/* ---------- 7. Fused Residual + RMSNorm, SwiGLU, RoPE & Q8_0 KV-Cache FlashAttention ---------- */
kernel void vk_metal_fused_add_rmsnorm(
    device float *x [[buffer(0)]],
    device const float *residual [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant int &n [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    threadgroup float s_sum[256];
    float ss = 0.0f;
    for (int i = int(tid); i < n; i += int(tpg)) {
        float v = x[i] + residual[i];
        x[i] = v;
        ss += v * v;
    }
    s_sum[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(s_sum[0] / float(n) + eps);
    for (int i = int(tid); i < n; i += int(tpg)) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

kernel void vk_metal_swiglu(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant int &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int i = int(gid);
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + exp(-g))) * up[i];
}

kernel void vk_metal_quantize_kv_q8_0(
    device const float *src [[buffer(0)]],
    device char *dst_q [[buffer(1)]],
    device float *dst_scale [[buffer(2)]],
    constant int &head_dim [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    threadgroup float s_amax[256];
    ulong base = ulong(row) * ulong(head_dim);
    float amax = 0.0f;
    for (int d = int(tid); d < head_dim; d += int(tpg)) {
        amax = max(amax, abs(src[base + ulong(d)]));
    }
    s_amax[tid] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s) s_amax[tid] = max(s_amax[tid], s_amax[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = s_amax[0] / 127.0f;
    float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    if (tid == 0) dst_scale[row] = scale;
    for (int d = int(tid); d < head_dim; d += int(tpg)) {
        int q = int(rint(src[base + ulong(d)] * inv_s));
        dst_q[base + ulong(d)] = char(clamp(q, -127, 127));
    }
}

/* ---------- 8. Apple Silicon GPU Speculative M-Batch Q8_0 GEMM & On-GPU Argmax ---------- */
kernel void vk_metal_q8_0_gemm_m_batch(
    device const uchar *raw [[buffer(0)]],
    device const float *x_batch [[buffer(1)]],
    device float *out_m_by_rows [[buffer(2)]],
    constant int &M [[buffer(3)]],
    constant int &rows [[buffer(4)]],
    constant int &cols [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]]
) {
    int r = int(gid);
    if (r >= rows || M <= 0 || M > 8) return;
    int nb = cols / 32;
    ulong row_bytes = ulong(nb) * 34ul;
    device const uchar *rp = raw + ulong(r) * row_bytes;

    threadgroup float sg_sums[8][8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(sg_id); b < nb; b += int(sgs_per_tg)) {
        device const uchar *blk = rp + ulong(b) * 34ul;
        ushort dh = ushort(blk[0]) | (ushort(blk[1]) << 8);
        float d = vk_metal_fp16_to_f32(dh);
        char q = as_type<char>(blk[2 + lane]);
        float w = d * float(q);
        for (int m = 0; m < M; ++m) {
            acc[m] += w * x_batch[m * cols + b * 32 + int(lane)];
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0 && sg_id < 8) sg_sums[m][sg_id] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lane == 0) {
        for (int m = 0; m < M; ++m) {
            float tot = 0.0f;
            for (uint sg = 0; sg < sgs_per_tg && sg < 8; ++sg) tot += sg_sums[m][sg];
            out_m_by_rows[m * rows + r] = tot;
        }
    }
}

kernel void vk_metal_argmax_f32(
    device const float *logits [[buffer(0)]],
    device int *out_token_id [[buffer(1)]],
    constant int &vocab_size [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    threadgroup float s_v[256];
    threadgroup int s_i[256];
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = int(tid); i < vocab_size; i += int(tpg)) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s];
            s_i[tid] = s_i[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_token_id[0] = s_i[0];
}
