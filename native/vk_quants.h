/* Veltn Kernel (VK) GGML All-Type Dequantizer & Typed MatVec Header */
#ifndef VELTN_VK_QUANTS_H
#define VELTN_VK_QUANTS_H

/* ---------- 10. All 13 GGML Tensor Types: Fast C Bulk Dequantizer + Direct Typed MatVec + Mixed-Quant Full-Model C Decode ---------- */
static inline float vk_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static size_t vk_ggml_row_bytes(int cols, int ttype) {
    switch (ttype) {
        case 0:  return (size_t)cols * 4u;                   /* F32 */
        case 1:  return (size_t)cols * 2u;                   /* F16 */
        case 30: return (size_t)cols * 2u;                   /* BF16 */
        case 2:  return (size_t)(cols / 32) * 18u;           /* Q4_0 */
        case 3:  return (size_t)(cols / 32) * 20u;           /* Q4_1 */
        case 6:  return (size_t)(cols / 32) * 22u;           /* Q5_0 */
        case 7:  return (size_t)(cols / 32) * 24u;           /* Q5_1 */
        case 8:  return (size_t)(cols / 32) * 34u;           /* Q8_0 (GGML block_q8_0) */
        case 10: return (size_t)(cols / 256) * 84u;          /* Q2_K */
        case 11: return (size_t)(cols / 256) * 110u;         /* Q3_K */
        case 12: return (size_t)(cols / 256) * 144u;         /* Q4_K */
        case 13: return (size_t)(cols / 256) * 176u;         /* Q5_K */
        case 14: return (size_t)(cols / 256) * 210u;         /* Q6_K */
        default: return 0u;
    }
}

static int vk_dequant_row_ggml(const uint8_t *raw, float *out, int cols, int ttype) {
    if (ttype == 0) {
        memcpy(out, raw, (size_t)cols * sizeof(float));
        return 0;
    }
    if (ttype == 1) {
        for (int i = 0; i < cols; ++i) {
            uint16_t h = (uint16_t)raw[2 * i] | ((uint16_t)raw[2 * i + 1] << 8);
            out[i] = vk_fp16_to_f32(h);
        }
        return 0;
    }
    if (ttype == 30) {
        for (int i = 0; i < cols; ++i) {
            uint16_t h = (uint16_t)raw[2 * i] | ((uint16_t)raw[2 * i + 1] << 8);
            out[i] = vk_bf16_to_f32(h);
        }
        return 0;
    }
    if (ttype == 2) { /* Q4_0 */
        if (cols % 32 != 0) return -1;
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 18u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            const uint8_t *qs = blk + 2;
            float *ob = out + b * 32;
            for (int j = 0; j < 16; ++j) {
                ob[j] = d * (float)((int)(qs[j] & 0x0Fu) - 8);
                ob[j + 16] = d * (float)((int)(qs[j] >> 4) - 8);
            }
        }
        return 0;
    }
    if (ttype == 3) { /* Q4_1 */
        if (cols % 32 != 0) return -1;
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 20u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float m = vk_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
            const uint8_t *qs = blk + 4;
            float *ob = out + b * 32;
            for (int j = 0; j < 16; ++j) {
                ob[j] = d * (float)(qs[j] & 0x0Fu) + m;
                ob[j + 16] = d * (float)(qs[j] >> 4) + m;
            }
        }
        return 0;
    }
    if (ttype == 6) { /* Q5_0 */
        if (cols % 32 != 0) return -1;
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 22u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
            const uint8_t *qs = blk + 6;
            float *ob = out + b * 32;
            for (int j = 0; j < 16; ++j) {
                int h0 = (int)((qh >> j) & 1u) << 4;
                int h1 = (int)((qh >> (j + 16)) & 1u) << 4;
                ob[j] = d * (float)(((int)(qs[j] & 0x0Fu) | h0) - 16);
                ob[j + 16] = d * (float)(((int)(qs[j] >> 4) | h1) - 16);
            }
        }
        return 0;
    }
    if (ttype == 7) { /* Q5_1 */
        if (cols % 32 != 0) return -1;
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 24u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float m = vk_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
            uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8) | ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
            const uint8_t *qs = blk + 8;
            float *ob = out + b * 32;
            for (int j = 0; j < 16; ++j) {
                int h0 = (int)((qh >> j) & 1u) << 4;
                int h1 = (int)((qh >> (j + 16)) & 1u) << 4;
                ob[j] = d * (float)((int)(qs[j] & 0x0Fu) | h0) + m;
                ob[j + 16] = d * (float)((int)(qs[j] >> 4) | h1) + m;
            }
        }
        return 0;
    }
    if (ttype == 8) { /* Q8_0 (GGML block_q8_0: 2B f16 d + 32B int8) */
        if (cols % 32 != 0) return -1;
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 34u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            const int8_t *qs = (const int8_t *)(blk + 2);
            float *ob = out + b * 32;
            for (int j = 0; j < 32; ++j) ob[j] = d * (float)qs[j];
        }
        return 0;
    }
    if (ttype == 10) { /* Q2_K (84B / 256) */
        if (cols % 256 != 0) return -1;
        int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 84u;
            const uint8_t *sc = blk;
            const uint8_t *qs = blk + 16;
            float d = vk_fp16_to_f32((uint16_t)blk[80] | ((uint16_t)blk[81] << 8));
            float dmin = vk_fp16_to_f32((uint16_t)blk[82] | ((uint16_t)blk[83] << 8));
            float *y = out + b * 256;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t *q = qs + (n / 128) * 32;
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d * (float)(sc[is] & 0x0Fu);
                    float ml = dmin * (float)(sc[is] >> 4);
                    is++;
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                    dl = d * (float)(sc[is] & 0x0Fu);
                    ml = dmin * (float)(sc[is] >> 4);
                    is++;
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                    shift += 2;
                }
            }
        }
        return 0;
    }
    if (ttype == 11) { /* Q3_K (110B / 256) */
        if (cols % 256 != 0) return -1;
        int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 110u;
            const uint8_t *hm = blk;
            const uint8_t *qs = blk + 32;
            const uint8_t *sc_raw = blk + 96;
            float d_all = vk_fp16_to_f32((uint16_t)blk[108] | ((uint16_t)blk[109] << 8));
            uint32_t aux[4];
            memcpy(aux, sc_raw, 12);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const int8_t *scales = (const int8_t *)aux;
            float *y = out + b * 256;
            uint8_t m = 1u;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t *q = qs + (n / 128) * 32;
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * (float)((int)scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        int v = (int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                        *y++ = dl * (float)v;
                    }
                    dl = d_all * (float)((int)scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        int v = (int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                        *y++ = dl * (float)v;
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        return 0;
    }
    if (ttype == 12) { /* Q4_K */
        if (cols % 256 != 0) return -1;
        int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 144u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float dmin = vk_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
            const uint8_t *sc = blk + 4;
            const uint8_t *qs = blk + 16;
            uint8_t scales[8], mins[8];
            for (int j = 0; j < 4; ++j) { scales[j] = sc[j] & 63u; mins[j] = sc[j + 4] & 63u; }
            for (int j = 4; j < 8; ++j) {
                scales[j] = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
                mins[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            float *y = out + b * 256;
            int is = 0;
            for (int g = 0; g < 4; ++g) {
                float d1 = d * (float)scales[is], m1 = dmin * (float)mins[is];
                float d2 = d * (float)scales[is + 1], m2 = dmin * (float)mins[is + 1];
                const uint8_t *qg = qs + g * 32;
                for (int l = 0; l < 32; ++l) y[g * 64 + l] = d1 * (float)(qg[l] & 0x0Fu) - m1;
                for (int l = 0; l < 32; ++l) y[g * 64 + 32 + l] = d2 * (float)(qg[l] >> 4) - m2;
                is += 2;
            }
        }
        return 0;
    }
    if (ttype == 13) { /* Q5_K */
        if (cols % 256 != 0) return -1;
        int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 176u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float dmin = vk_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
            const uint8_t *sc = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
            uint8_t scales[8], mins[8];
            for (int j = 0; j < 4; ++j) { scales[j] = sc[j] & 63u; mins[j] = sc[j + 4] & 63u; }
            for (int j = 4; j < 8; ++j) {
                scales[j] = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
                mins[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            float *y = out + b * 256;
            uint8_t u1 = 1u, u2 = 2u;
            int is = 0;
            for (int g = 0; g < 4; ++g) {
                float d1 = d * (float)scales[is], m1 = dmin * (float)mins[is];
                float d2 = d * (float)scales[is + 1], m2 = dmin * (float)mins[is + 1];
                const uint8_t *qg = qs + g * 32;
                for (int l = 0; l < 32; ++l) {
                    y[g * 64 + l] = d1 * (float)((int)(qg[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    y[g * 64 + 32 + l] = d2 * (float)((int)(qg[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                }
                u1 <<= 2; u2 <<= 2; is += 2;
            }
        }
        return 0;
    }
    if (ttype == 14) { /* Q6_K */
        if (cols % 256 != 0) return -1;
        int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = raw + (size_t)b * 210u;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = vk_fp16_to_f32((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
            float *y = out + b * 256;
            for (int n = 0; n < 2; ++n) {
                const uint8_t *qln = ql + n * 64;
                const uint8_t *qhn = qh + n * 32;
                const int8_t *scn = sc + n * 8;
                float *yn = y + n * 128;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((qln[l] & 0x0Fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((qln[l] >> 4) | (((qhn[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3u) << 4)) - 32;
                    yn[l + 0] = d * (float)scn[is + 0] * (float)q1;
                    yn[l + 32] = d * (float)scn[is + 2] * (float)q2;
                    yn[l + 64] = d * (float)scn[is + 4] * (float)q3;
                    yn[l + 96] = d * (float)scn[is + 6] * (float)q4;
                }
            }
        }
        return 0;
    }
    return -1;
}

VK_EXPORT int vk_dequantize_ggml_typed(const uint8_t *raw, float *out, int64_t n_elems, int ggml_type) {
    if (!raw || !out || n_elems <= 0) return -1;
    int chunk = (ggml_type >= 10 && ggml_type <= 14) ? 256 : ((ggml_type == 0 || ggml_type == 1 || ggml_type == 30) ? 256 : 32);
    if (n_elems <= 2147483647LL && (n_elems % chunk) == 0) {
        return vk_dequant_row_ggml(raw, out, (int)n_elems, ggml_type);
    }
    if (ggml_type == 0 || ggml_type == 1 || ggml_type == 30) {
        return vk_dequant_row_ggml(raw, out, (int)n_elems, ggml_type);
    }
    return -1;
}

VK_EXPORT int vk_matvec_ggml_typed(const uint8_t *raw, const float *x, float *out, int rows, int cols, int ggml_type) {
    if (!raw || !x || !out || rows <= 0 || cols <= 0) return -1;
    /* Fast direct fused paths for popular quant types (zero FP32 weight matrix copy!) */
    if (ggml_type == 2)  { vk_matvec_ggml_q4_0_raw(raw, x, out, rows, cols); return 0; }
    if (ggml_type == 6)  { vk_matvec_ggml_q5_0_raw(raw, x, out, rows, cols); return 0; }
    if (ggml_type == 12) { vk_matvec_ggml_q4_k_raw(raw, x, out, rows, cols); return 0; }
    if (ggml_type == 13) { vk_matvec_ggml_q5_k_raw(raw, x, out, rows, cols); return 0; }
    if (ggml_type == 14) { vk_matvec_ggml_q6_k_raw(raw, x, out, rows, cols); return 0; }

    size_t rbytes = vk_ggml_row_bytes(cols, ggml_type);
    if (rbytes == 0u) return -1;

    if (ggml_type == 0) {
        const float *wf = (const float *)raw;
        for (int r = 0; r < rows; ++r) {
            const float *wr = wf + (size_t)r * (size_t)cols;
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) acc += wr[c] * x[c];
            out[r] = acc;
        }
        return 0;
    }
    if (ggml_type == 8) { /* SIMD AVX-512 / AVX2 Direct GGML block_q8_0 (34B/32) matvec */
        if (cols % 32 != 0) return -1;
        int nb = cols / 32;
        for (int r = 0; r < rows; ++r) {
            const uint8_t *rp = raw + (size_t)r * rbytes;
            float acc = 0.0f;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            __m512 vacc = _mm512_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = rp + (size_t)b * 34u;
                float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                const int8_t *qs = (const int8_t *)(blk + 2);
                const float *xb = x + b * 32;
                __m512 vd = _mm512_set1_ps(d);
                __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qs + 0))));
                __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qs + 16))));
                __m512 p0 = _mm512_mul_ps(q0, _mm512_loadu_ps(xb + 0));
                __m512 p1 = _mm512_mul_ps(q1, _mm512_loadu_ps(xb + 16));
                vacc = _mm512_fmadd_ps(vd, _mm512_add_ps(p0, p1), vacc);
            }
            acc = _mm512_reduce_add_ps(vacc);
#elif defined(__AVX2__)
            __m256 vacc = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = rp + (size_t)b * 34u;
                float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                const int8_t *qs = (const int8_t *)(blk + 2);
                const float *xb = x + b * 32;
                __m256 vd = _mm256_set1_ps(d);
                __m256 s = _mm256_setzero_ps();
                for (int j = 0; j < 32; j += 8) {
                    __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + j))));
                    s = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xb + j), s);
                }
                vacc = _mm256_fmadd_ps(vd, s, vacc);
            }
            acc = vk_hsum256_ps(vacc);
#else
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = rp + (size_t)b * 34u;
                float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                const int8_t *qs = (const int8_t *)(blk + 2);
                const float *xb = x + b * 32;
                float bsum = 0.0f;
                for (int j = 0; j < 32; ++j) bsum += (float)qs[j] * xb[j];
                acc += d * bsum;
            }
#endif
            out[r] = acc;
        }
        return 0;
    }
    /* Streaming single-row stack buffer for F16, BF16, Q4_1, Q5_1, Q2_K, Q3_K (zero full-matrix FP32 copy!) */
    float *row_tmp = (float *)malloc(sizeof(float) * (size_t)cols);
    if (!row_tmp) return -1;
    for (int r = 0; r < rows; ++r) {
        if (vk_dequant_row_ggml(raw + (size_t)r * rbytes, row_tmp, cols, ggml_type) != 0) {
            free(row_tmp);
            return -1;
        }
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += row_tmp[c] * x[c];
        out[r] = acc;
    }
    free(row_tmp);
    return 0;
}

/* Single-call full-model C decode for NATIVE mixed-quant weights (e.g. real Q4_K_M mixing Q4_K, Q5_K, Q6_K, F32) */
VK_EXPORT int vk_model_decode_token_typed(
    float *x,
    int n_layer,
    const float *const *norm1_w,
    const uint8_t *const *wq_raw, const int *wq_type,
    const uint8_t *const *wk_raw, const int *wk_type,
    const uint8_t *const *wv_raw, const int *wv_type,
    const uint8_t *const *wo_raw, const int *wo_type,
    const float *const *norm2_w,
    const uint8_t *const *wg_raw, const int *wg_type,
    const uint8_t *const *wu_raw, const int *wu_type,
    const uint8_t *const *wd_raw, const int *wd_type,
    float *const *k_caches,
    float *const *v_caches,
    const float *final_norm_w,
    const uint8_t *lm_head_raw, int lm_head_type,
    float *logits_out,
    int vocab_size, int n_embd, int n_head, int n_kv_head, int ffn_dim,
    int pos, int max_ctx, float rms_eps, float rope_theta, int sliding_window, int rms_plus_one
) {
    if (!x || !final_norm_w || !lm_head_raw || !logits_out || n_layer <= 0 || vocab_size <= 0 || pos < 0 || pos >= max_ctx) return -1;
    int head_dim = n_embd / n_head;
    int kv_dim = n_kv_head * head_dim;
    int group_size = n_head / n_kv_head;
    if (group_size < 1) group_size = 1;

    float *xn = (float *)malloc(sizeof(float) * (size_t)n_embd);
    float *q = (float *)malloc(sizeof(float) * (size_t)n_embd);
    float *k = (float *)malloc(sizeof(float) * (size_t)kv_dim);
    float *v = (float *)malloc(sizeof(float) * (size_t)kv_dim);
    float *attn_out = (float *)malloc(sizeof(float) * (size_t)n_embd);
    float *o_out = (float *)malloc(sizeof(float) * (size_t)n_embd);
    float *gate = (float *)malloc(sizeof(float) * (size_t)ffn_dim);
    float *up = (float *)malloc(sizeof(float) * (size_t)ffn_dim);
    float *scores = (float *)malloc(sizeof(float) * (size_t)(pos + 1));
    if (!xn || !q || !k || !v || !attn_out || !o_out || !gate || !up || !scores) {
        free(xn); free(q); free(k); free(v); free(attn_out); free(o_out); free(gate); free(up); free(scores);
        return -1;
    }

    int half = head_dim / 2;
    int start_t = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);

    for (int l = 0; l < n_layer; ++l) {
        float ss = 0.0f;
        for (int i = 0; i < n_embd; ++i) ss += x[i] * x[i];
        float inv = 1.0f / sqrtf(ss / (float)n_embd + rms_eps);
        for (int i = 0; i < n_embd; ++i) xn[i] = x[i] * inv * (rms_plus_one ? (1.0f + norm1_w[l][i]) : norm1_w[l][i]);

        if (vk_matvec_ggml_typed(wq_raw[l], xn, q, n_embd, n_embd, wq_type[l]) != 0 ||
            vk_matvec_ggml_typed(wk_raw[l], xn, k, kv_dim, n_embd, wk_type[l]) != 0 ||
            vk_matvec_ggml_typed(wv_raw[l], xn, v, kv_dim, n_embd, wv_type[l]) != 0) {
            free(xn); free(q); free(k); free(v); free(attn_out); free(o_out); free(gate); free(up); free(scores);
            return -2;
        }

        for (int h = 0; h < n_head; ++h) {
            float *qh = q + (size_t)h * (size_t)head_dim;
            for (int i = 0; i < half; ++i) {
                float ang = (float)pos / powf(rope_theta, (float)(2 * i) / (float)head_dim);
                float ca = cosf(ang), sa = sinf(ang);
                float q0 = qh[i], q1 = qh[i + half];
                qh[i] = q0 * ca - q1 * sa;
                qh[i + half] = q0 * sa + q1 * ca;
            }
        }
        float *k_slot = k_caches[l] + (size_t)pos * (size_t)kv_dim;
        float *v_slot = v_caches[l] + (size_t)pos * (size_t)kv_dim;
        vk_fused_rope_kv_write(k, v, k_slot, v_slot, n_kv_head, head_dim, pos, rope_theta);

        for (int h = 0; h < n_head; ++h) {
            int kvh = h / group_size;
            if (kvh >= n_kv_head) kvh = n_kv_head - 1;
            const float *qh = q + (size_t)h * (size_t)head_dim;
            float max_s = -1e30f;
            for (int t = start_t; t <= pos; ++t) {
                const float *kt = k_caches[l] + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                float sc = dot * inv_sqrt_hd;
                scores[t - start_t] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            int len = pos - start_t + 1;
            for (int i = 0; i < len; ++i) { float e = expf(scores[i] - max_s); scores[i] = e; sum_e += e; }
            float inv_e = 1.0f / (sum_e + 1e-12f);
            float *ah = attn_out + (size_t)h * (size_t)head_dim;
            memset(ah, 0, sizeof(float) * (size_t)head_dim);
            for (int i = 0; i < len; ++i) {
                float w = scores[i] * inv_e;
                const float *vt = v_caches[l] + (size_t)(start_t + i) * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
                for (int d = 0; d < head_dim; ++d) ah[d] += w * vt[d];
            }
        }

        if (vk_matvec_ggml_typed(wo_raw[l], attn_out, o_out, n_embd, n_embd, wo_type[l]) != 0) {
            free(xn); free(q); free(k); free(v); free(attn_out); free(o_out); free(gate); free(up); free(scores);
            return -3;
        }
        for (int i = 0; i < n_embd; ++i) x[i] += o_out[i];

        ss = 0.0f;
        for (int i = 0; i < n_embd; ++i) ss += x[i] * x[i];
        inv = 1.0f / sqrtf(ss / (float)n_embd + rms_eps);
        for (int i = 0; i < n_embd; ++i) xn[i] = x[i] * inv * (rms_plus_one ? (1.0f + norm2_w[l][i]) : norm2_w[l][i]);

        if (vk_matvec_ggml_typed(wg_raw[l], xn, gate, ffn_dim, n_embd, wg_type[l]) != 0 ||
            vk_matvec_ggml_typed(wu_raw[l], xn, up, ffn_dim, n_embd, wu_type[l]) != 0) {
            free(xn); free(q); free(k); free(v); free(attn_out); free(o_out); free(gate); free(up); free(scores);
            return -4;
        }
        vk_fused_swiglu_f32(gate, up, gate, ffn_dim);
        if (vk_matvec_ggml_typed(wd_raw[l], gate, o_out, n_embd, ffn_dim, wd_type[l]) != 0) {
            free(xn); free(q); free(k); free(v); free(attn_out); free(o_out); free(gate); free(up); free(scores);
            return -5;
        }
        for (int i = 0; i < n_embd; ++i) x[i] += o_out[i];
    }

    float ss = 0.0f;
    for (int i = 0; i < n_embd; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n_embd + rms_eps);
    for (int i = 0; i < n_embd; ++i) xn[i] = x[i] * inv * (rms_plus_one ? (1.0f + final_norm_w[i]) : final_norm_w[i]);

    if (vk_matvec_ggml_typed(lm_head_raw, xn, logits_out, vocab_size, n_embd, lm_head_type) != 0) {
        free(xn); free(q); free(k); free(v); free(attn_out); free(o_out); free(gate); free(up); free(scores);
        return -6;
    }

    int best_id = 0;
    float best_val = logits_out[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits_out[i] > best_val) { best_val = logits_out[i]; best_id = i; }
    }
    free(xn); free(q); free(k); free(v); free(attn_out); free(o_out); free(gate); free(up); free(scores);
    return best_id;
}


#endif /* VELTN_VK_QUANTS_H */
