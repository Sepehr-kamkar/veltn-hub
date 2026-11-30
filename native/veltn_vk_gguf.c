#define _CRT_SECURE_NO_WARNINGS 1
/* Veltn Kernel (VK) — Bounds-Checked GGUF v2/v3 Parser, Runtime CPUID Dispatch,
 * Thread Pool, K-Quant (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0) Dequant-Fused MatVec,
 * Tiled Prefill GEMM, & Fused Ops (RMSNorm+MatMul, RoPE+KV-Write, SwiGLU)
 * (/native/veltn_vk_gguf.c)
 */

#include <stdint.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#define VK_EXPORT __declspec(dllexport)
#else
#include <unistd.h>
#define VK_EXPORT __attribute__((visibility("default")))
#endif

#include <stdlib.h>

#ifndef VK_POOL_MAX_WORKERS
#ifndef VK_POOL_MAX_WORKERS
#define VK_POOL_MAX_WORKERS 8
#endif
#endif

static int vk_auto_threads(void) {
    static int cached = 0;
    if (cached > 0) return cached;
    const char *env = getenv("VELTN_VK_THREADS");
    if (env && env[0]) {
        int v = atoi(env);
        if (v >= 1 && v <= 16) { cached = v; return cached; }
    }
    int n = 1;
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    n = (int)si.dwNumberOfProcessors;
#else
    long sc = sysconf(_SC_NPROCESSORS_ONLN);
    n = (sc > 0) ? (int)sc : 1;
#endif
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    cached = n;
    return cached;
}

static const float *g_vk_rope_freqs = NULL;
static int g_vk_rope_freqs_len = 0;

VK_EXPORT void vk_set_active_rope_freqs(const float *freqs, int n_freqs) {
    g_vk_rope_freqs = (freqs && n_freqs > 0) ? freqs : NULL;
    g_vk_rope_freqs_len = (freqs && n_freqs > 0) ? n_freqs : 0;
}

VK_EXPORT int vk_matvec_ggml_typed_mt(const uint8_t *raw, const float *x, float *out, int rows, int cols, int ggml_type, int n_threads);
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__linux__) || defined(__APPLE__)
#include <pthread.h>
#define VK_HAS_PTHREAD 1
#else
#define VK_HAS_PTHREAD 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

#define VK_GGUF_MAGIC 0x46554747u /* "GGUF" little-endian */
#define VK_MAX_TENSORS 65536u
#define VK_MAX_KV 65536u
#define VK_MAX_STR_LEN (1u << 20)
#define VK_MAX_ARRAY_LEN (1u << 20)
#define VK_MAX_DEPTH 8

/* Runtime CPUID capability bitmask */
#define VK_CAP_AVX2    (1u << 0)
#define VK_CAP_FMA     (1u << 1)
#define VK_CAP_AVX512F (1u << 2)
#define VK_CAP_VNNI    (1u << 3)
#define VK_CAP_AMX     (1u << 4)
#define VK_CAP_NEON    (1u << 5)

VK_EXPORT uint32_t vk_cpuid_caps(void) {
    uint32_t caps = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 1);
    if ((unsigned int)regs[2] & (1u << 12)) caps |= VK_CAP_FMA;
    __cpuidex(regs, 7, 0);
    if ((unsigned int)regs[1] & (1u << 5))  caps |= VK_CAP_AVX2;
    if ((unsigned int)regs[1] & (1u << 16)) caps |= VK_CAP_AVX512F;
    if ((unsigned int)regs[2] & (1u << 11)) caps |= VK_CAP_VNNI;
    if ((unsigned int)regs[3] & (1u << 24)) caps |= VK_CAP_AMX;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        if (ecx & (1u << 12)) caps |= VK_CAP_FMA;
    }
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        if (ebx & (1u << 5))  caps |= VK_CAP_AVX2;
        if (ebx & (1u << 16)) caps |= VK_CAP_AVX512F;
        if (ecx & (1u << 11)) caps |= VK_CAP_VNNI;
        if (edx & (1u << 24)) caps |= VK_CAP_AMX;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    caps |= VK_CAP_NEON;
#endif
    return caps;
}

typedef struct {
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
    char arch[64];
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t n_embd;
    uint32_t context_length;
    uint32_t vocab_size;
    int32_t error_code;
} VkGgufHeader;

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
} VkReader;

static int rd_bytes(VkReader *r, void *dst, size_t n) {
    if (n > r->len || r->pos > r->len - n) return -1;
    if (dst && n > 0) memcpy(dst, r->buf + r->pos, n);
    r->pos += n;
    return 0;
}

static int rd_u32(VkReader *r, uint32_t *out) {
    uint8_t b[4];
    if (rd_bytes(r, b, 4) != 0) return -1;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 0;
}

static int rd_u64(VkReader *r, uint64_t *out) {
    uint8_t b[8];
    if (rd_bytes(r, b, 8) != 0) return -1;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= ((uint64_t)b[i]) << (8 * i);
    *out = v;
    return 0;
}

static int rd_string_copy(VkReader *r, char *out, size_t out_cap) {
    uint64_t slen = 0;
    if (rd_u64(r, &slen) != 0) return -1;
    if (slen > VK_MAX_STR_LEN || slen > (uint64_t)(r->len - r->pos)) return -2;
    if (out && out_cap > 0) {
        size_t copy_n = (size_t)slen < (out_cap - 1) ? (size_t)slen : (out_cap - 1);
        memcpy(out, r->buf + r->pos, copy_n);
        out[copy_n] = '\0';
    }
    r->pos += (size_t)slen;
    return 0;
}

static int skip_gguf_value(VkReader *r, uint32_t vtype, int depth, uint64_t *out_u64, char *out_str, size_t out_str_cap) {
    if (depth > VK_MAX_DEPTH) return -3;
    switch (vtype) {
        case 0: case 1: case 7: {
            uint8_t v = 0;
            if (rd_bytes(r, &v, 1) != 0) return -1;
            if (out_u64) *out_u64 = v;
            return 0;
        }
        case 2: case 3: {
            uint8_t b[2];
            if (rd_bytes(r, b, 2) != 0) return -1;
            if (out_u64) *out_u64 = (uint64_t)b[0] | ((uint64_t)b[1] << 8);
            return 0;
        }
        case 4: case 5: case 6: {
            uint32_t v = 0;
            if (rd_u32(r, &v) != 0) return -1;
            if (out_u64) *out_u64 = v;
            return 0;
        }
        case 10: case 11: case 12: {
            uint64_t v = 0;
            if (rd_u64(r, &v) != 0) return -1;
            if (out_u64) *out_u64 = v;
            return 0;
        }
        case 8:
            return rd_string_copy(r, out_str, out_str_cap);
        case 9: {
            uint32_t elem_type = 0;
            uint64_t arr_len = 0;
            if (rd_u32(r, &elem_type) != 0 || rd_u64(r, &arr_len) != 0) return -1;
            if (arr_len > VK_MAX_ARRAY_LEN) return -4;
            if (out_u64) *out_u64 = arr_len;
            for (uint64_t i = 0; i < arr_len; ++i) {
                if (skip_gguf_value(r, elem_type, depth + 1, NULL, NULL, 0) != 0) return -1;
            }
            return 0;
        }
        default:
            return -5;
    }
}

VK_EXPORT int vk_gguf_parse_buffer(const uint8_t *buf, size_t len, VkGgufHeader *out) {
    if (!buf || !out || len < 24) {
        if (out) { memset(out, 0, sizeof(*out)); out->error_code = -10; }
        return -10;
    }
    memset(out, 0, sizeof(*out));
    VkReader r = { buf, len, 0 };

    uint32_t magic = 0;
    if (rd_u32(&r, &magic) != 0 || magic != VK_GGUF_MAGIC) { out->error_code = -11; return -11; }
    if (rd_u32(&r, &out->version) != 0 || (out->version != 2 && out->version != 3)) { out->error_code = -12; return -12; }
    if (rd_u64(&r, &out->tensor_count) != 0 || rd_u64(&r, &out->kv_count) != 0) { out->error_code = -13; return -13; }
    if (out->tensor_count > VK_MAX_TENSORS || out->kv_count > VK_MAX_KV) { out->error_code = -14; return -14; }

    char key[128];
    char sval[64];
    for (uint64_t i = 0; i < out->kv_count; ++i) {
        uint32_t vtype = 0;
        uint64_t uval = 0;
        key[0] = '\0';
        sval[0] = '\0';
        if (rd_string_copy(&r, key, sizeof(key)) != 0) { out->error_code = -15; return -15; }
        if (rd_u32(&r, &vtype) != 0) { out->error_code = -16; return -16; }
        if (skip_gguf_value(&r, vtype, 0, &uval, sval, sizeof(sval)) != 0) { out->error_code = -17; return -17; }
        if (strcmp(key, "general.architecture") == 0) {
            strncpy(out->arch, sval, sizeof(out->arch) - 1);
        } else if (strstr(key, ".block_count") != NULL) {
            out->n_layer = (uint32_t)uval;
        } else if (strstr(key, ".attention.head_count_kv") != NULL) {
            out->n_kv_head = (uint32_t)uval;
        } else if (strstr(key, ".attention.head_count") != NULL) {
            out->n_head = (uint32_t)uval;
        } else if (strstr(key, ".embedding_length") != NULL) {
            out->n_embd = (uint32_t)uval;
        } else if (strstr(key, ".context_length") != NULL) {
            out->context_length = (uint32_t)uval;
        } else if (strcmp(key, "tokenizer.ggml.tokens") == 0) {
            out->vocab_size = (uint32_t)uval;
        }
    }

    for (uint64_t t = 0; t < out->tensor_count; ++t) {
        uint32_t n_dims = 0, ttype = 0;
        uint64_t offset = 0;
        if (rd_string_copy(&r, NULL, 0) != 0) { out->error_code = -18; return -18; }
        if (rd_u32(&r, &n_dims) != 0 || n_dims > 8) { out->error_code = -19; return -19; }
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (rd_u64(&r, &dim) != 0) { out->error_code = -20; return -20; }
        }
        if (rd_u32(&r, &ttype) != 0 || rd_u64(&r, &offset) != 0) { out->error_code = -21; return -21; }
    }
    out->error_code = 0;
    return 0;
}

/* ---------- 1. Q8_0 Dequant-Fused MatVec (AVX2 + pthread parallel option) ---------- */
#if defined(__AVX2__)
static inline float vk_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    shuf = _mm_movehl_ps(shuf, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, shuf));
}
#endif

static void vk_matvec_q8_0_slice(
    const int8_t * restrict q, const float * restrict scales, const float * restrict x, float * restrict out,
    int r_start, int r_end, int cols
) {
    int r = r_start;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    if (cols >= 256 && (cols % 64) == 0 && cols <= 16384) {
        /* Quantize x once to unsigned u8 = (int8)round(x / x_scale) + 128, then use 64-wide VNNI vpdpbusd! */
        float xmax = 1e-12f;
        for (int c = 0; c < cols; ++c) {
            float ax = fabsf(x[c]);
            if (ax > xmax) xmax = ax;
        }
        float x_scale = xmax / 127.0f;
        float inv_xs = 127.0f / xmax;
        uint8_t x_u8[16384] __attribute__((aligned(64)));
        for (int c = 0; c < cols; ++c) {
            int v = (int)lrintf(x[c] * inv_xs);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            x_u8[c] = (uint8_t)(v + 128);
        }
        const __m512i v128 = _mm512_set1_epi8((char)128);
        for (; r + 4 <= r_end; r += 4) {
            const int8_t *q0 = q + (size_t)(r + 0) * (size_t)cols;
            const int8_t *q1 = q + (size_t)(r + 1) * (size_t)cols;
            const int8_t *q2 = q + (size_t)(r + 2) * (size_t)cols;
            const int8_t *q3 = q + (size_t)(r + 3) * (size_t)cols;
            __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
            __m512i sum0 = _mm512_setzero_si512(), sum1 = _mm512_setzero_si512();
            __m512i sum2 = _mm512_setzero_si512(), sum3 = _mm512_setzero_si512();
            for (int c = 0; c < cols; c += 64) {
                __m512i xv = _mm512_load_si512((const void *)(x_u8 + c));
                __m512i vq0 = _mm512_loadu_si512((const void *)(q0 + c));
                __m512i vq1 = _mm512_loadu_si512((const void *)(q1 + c));
                __m512i vq2 = _mm512_loadu_si512((const void *)(q2 + c));
                __m512i vq3 = _mm512_loadu_si512((const void *)(q3 + c));
                acc0 = _mm512_dpbusd_epi32(acc0, xv, vq0);
                acc1 = _mm512_dpbusd_epi32(acc1, xv, vq1);
                acc2 = _mm512_dpbusd_epi32(acc2, xv, vq2);
                acc3 = _mm512_dpbusd_epi32(acc3, xv, vq3);
                sum0 = _mm512_dpbusd_epi32(sum0, v128, vq0);
                sum1 = _mm512_dpbusd_epi32(sum1, v128, vq1);
                sum2 = _mm512_dpbusd_epi32(sum2, v128, vq2);
                sum3 = _mm512_dpbusd_epi32(sum3, v128, vq3);
            }
            int32_t d0 = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc0, sum0));
            int32_t d1 = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc1, sum1));
            int32_t d2 = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc2, sum2));
            int32_t d3 = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc3, sum3));
            out[r + 0] = (float)d0 * (scales[r + 0] * x_scale);
            out[r + 1] = (float)d1 * (scales[r + 1] * x_scale);
            out[r + 2] = (float)d2 * (scales[r + 2] * x_scale);
            out[r + 3] = (float)d3 * (scales[r + 3] * x_scale);
        }
        for (; r < r_end; ++r) {
            const int8_t *qr = q + (size_t)r * (size_t)cols;
            __m512i acc = _mm512_setzero_si512(), sum = _mm512_setzero_si512();
            for (int c = 0; c < cols; c += 64) {
                __m512i xv = _mm512_load_si512((const void *)(x_u8 + c));
                __m512i vq = _mm512_loadu_si512((const void *)(qr + c));
                acc = _mm512_dpbusd_epi32(acc, xv, vq);
                sum = _mm512_dpbusd_epi32(sum, v128, vq);
            }
            int32_t d = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, sum));
            out[r] = (float)d * (scales[r] * x_scale);
        }
        return;
    }
#endif
#if defined(__AVX2__)
    for (; r + 4 <= r_end; r += 4) {
        const int8_t *q0 = q + (size_t)(r + 0) * (size_t)cols;
        const int8_t *q1 = q + (size_t)(r + 1) * (size_t)cols;
        const int8_t *q2 = q + (size_t)(r + 2) * (size_t)cols;
        const int8_t *q3 = q + (size_t)(r + 3) * (size_t)cols;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x + c);
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q0 + c)))), xv, s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q1 + c)))), xv, s1);
            s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q2 + c)))), xv, s2);
            s3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q3 + c)))), xv, s3);
        }
        float a0 = vk_hsum256_ps(s0), a1 = vk_hsum256_ps(s1), a2 = vk_hsum256_ps(s2), a3 = vk_hsum256_ps(s3);
        for (; c < cols; ++c) {
            float xc = x[c];
            a0 += (float)q0[c] * xc; a1 += (float)q1[c] * xc; a2 += (float)q2[c] * xc; a3 += (float)q3[c] * xc;
        }
        out[r + 0] = a0 * scales[r + 0]; out[r + 1] = a1 * scales[r + 1]; out[r + 2] = a2 * scales[r + 2]; out[r + 3] = a3 * scales[r + 3];
    }
#endif
    for (; r < r_end; ++r) {
        const int8_t *qr = q + (size_t)r * (size_t)cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += (float)qr[c] * x[c];
        out[r] = acc * scales[r];
    }
}

VK_EXPORT void vk_matvec_q8_0_raw(const int8_t *q, const float *scales, const float *x, float *out, int rows, int cols) {
    if (!q || !scales || !x || !out || rows <= 0 || cols <= 0) return;
    vk_matvec_q8_0_slice(q, scales, x, out, 0, rows, cols);
}

#if VK_HAS_PTHREAD
typedef struct {
    const int8_t *q;
    const float *scales;
    const float *x;
    float *out;
    int r_start;
    int r_end;
    int cols;
} VkMtArgs;

static void *vk_mt_worker(void *arg) {
    VkMtArgs *a = (VkMtArgs *)arg;
    vk_matvec_q8_0_slice(a->q, a->scales, a->x, a->out, a->r_start, a->r_end, a->cols);
    return NULL;
}
#endif

VK_EXPORT void vk_matvec_q8_0_mt(const int8_t *q, const float *scales, const float *x, float *out, int rows, int cols, int n_threads) {
    if (!q || !scales || !x || !out || rows <= 0 || cols <= 0) return;
#if VK_HAS_PTHREAD
    if (n_threads > 1 && rows >= 64) {
        if (n_threads > 16) n_threads = 16;
        pthread_t th[16];
        VkMtArgs args[16];
        int chunk = (rows + n_threads - 1) / n_threads;
        int launched = 0;
        for (int t = 0; t < n_threads; ++t) {
            int rs = t * chunk;
            int re = rs + chunk;
            if (rs >= rows) break;
            if (re > rows) re = rows;
            args[t] = (VkMtArgs){ q, scales, x, out, rs, re, cols };
            if (pthread_create(&th[t], NULL, vk_mt_worker, &args[t]) == 0) {
                launched++;
            } else {
                vk_matvec_q8_0_slice(q, scales, x, out, rs, re, cols);
            }
        }
        for (int t = 0; t < launched; ++t) pthread_join(th[t], NULL);
        return;
    }
#endif
    vk_matvec_q8_0_slice(q, scales, x, out, 0, rows, cols);
}

/* ---------- 2. Generalized K-Quant (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) Bit-Packed Dequant-Fused MatVec ----------
 * Each row is bit-packed with `bits` in {2, 3, 4, 5, 6} per weight, group scale + zero-point (min_val):
 * w = q_unsigned * scale + min_val
 */
VK_EXPORT void vk_matvec_kquant_raw(
    const uint8_t *packed,
    const float *scales,
    const float *mins,
    const float *x,
    float *out,
    int rows,
    int cols,
    int bits
) {
    if (!packed || !scales || !mins || !x || !out || rows <= 0 || cols <= 0) return;
    if (bits < 2 || bits > 6) return;
    const uint32_t mask = (1u << bits) - 1u;
    const size_t row_bits = (size_t)cols * (size_t)bits;
    const size_t row_bytes = (row_bits + 7u) / 8u;

    for (int r = 0; r < rows; ++r) {
        const uint8_t *rp = packed + (size_t)r * row_bytes;
        const float sc = scales[r];
        const float mn = mins[r];
        float acc = 0.0f;
        size_t bit_pos = 0;
        for (int c = 0; c < cols; ++c) {
            size_t byte_idx = bit_pos >> 3;
            uint32_t bit_off = (uint32_t)(bit_pos & 7u);
            uint32_t word = (uint32_t)rp[byte_idx];
            if (byte_idx + 1 < row_bytes) word |= ((uint32_t)rp[byte_idx + 1]) << 8;
            uint32_t qv = (word >> bit_off) & mask;
            acc += ((float)qv * sc + mn) * x[c];
            bit_pos += (size_t)bits;
        }
        out[r] = acc;
    }
}

/* ---------- 3. Tiled Prefill GEMM: C[M x N] = A[M x K] * B^T[N x K] ---------- */
VK_EXPORT void vk_gemm_tiled_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return;
    const int TILE = 32;
    memset(C, 0, sizeof(float) * (size_t)M * (size_t)N);
    for (int m0 = 0; m0 < M; m0 += TILE) {
        int m_end = (m0 + TILE < M) ? (m0 + TILE) : M;
        for (int n0 = 0; n0 < N; n0 += TILE) {
            int n_end = (n0 + TILE < N) ? (n0 + TILE) : N;
            for (int k0 = 0; k0 < K; k0 += TILE) {
                int k_end = (k0 + TILE < K) ? (k0 + TILE) : K;
                for (int m = m0; m < m_end; ++m) {
                    const float *am = A + (size_t)m * (size_t)K;
                    float *cm = C + (size_t)m * (size_t)N;
                    for (int n = n0; n < n_end; ++n) {
                        const float *bn = B + (size_t)n * (size_t)K;
                        float sum = cm[n];
                        for (int k = k0; k < k_end; ++k) sum += am[k] * bn[k];
                        cm[n] = sum;
                    }
                }
            }
        }
    }
}

/* ---------- 4. Fused Ops: RMSNorm, Fused RMSNorm+Q8_0 MatMul, Fused SwiGLU, Fused RoPE+KV-Write ---------- */
VK_EXPORT void vk_rmsnorm_f32(const float *x, const float *weight, float *out, int n, float eps) {
    if (!x || !weight || !out || n <= 0) return;
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * weight[i];
}

VK_EXPORT void vk_fused_rmsnorm_matvec_q8(
    const float *x, const float *norm_w, float eps,
    const int8_t *q, const float *scales, float *out, int rows, int cols
) {
    if (!x || !norm_w || !q || !scales || !out || rows <= 0 || cols <= 0) return;
    float *normed = (float *)malloc(sizeof(float) * (size_t)cols);
    if (!normed) return;
    vk_rmsnorm_f32(x, norm_w, normed, cols, eps);
    vk_matvec_q8_0_slice(q, scales, normed, out, 0, rows, cols);
    free(normed);
}

VK_EXPORT void vk_fused_swiglu_f32(const float *gate, const float *up, float *out, int n) {
    if (!gate || !up || !out || n <= 0) return;
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        if (g > 20.0f) g = 20.0f;
        if (g < -20.0f) g = -20.0f;
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

VK_EXPORT void vk_fused_rope_kv_write(
    const float *k_in, const float *v_in,
    float *k_cache_slot, float *v_cache_slot,
    int n_kv_head, int head_dim, int pos, float rope_theta
) {
    if (!k_in || !v_in || !k_cache_slot || !v_cache_slot || n_kv_head <= 0 || head_dim <= 0) return;
    int half = head_dim / 2;
    for (int h = 0; h < n_kv_head; ++h) {
        const float *kh = k_in + (size_t)h * (size_t)head_dim;
        const float *vh = v_in + (size_t)h * (size_t)head_dim;
        float *kc = k_cache_slot + (size_t)h * (size_t)head_dim;
        float *vc = v_cache_slot + (size_t)h * (size_t)head_dim;
        for (int i = 0; i < half; ++i) {
            float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
            float ang = (float)pos * freq;
            float ca = cosf(ang), sa = sinf(ang);
            float x0 = kh[i], x1 = kh[i + half];
            kc[i] = x0 * ca - x1 * sa;
            kc[i + half] = x0 * sa + x1 * ca;
        }
        memcpy(vc, vh, sizeof(float) * (size_t)head_dim);
    }
}

/* ---------- 5. Persistent Thread Pool (Zero per-op pthread_create overhead) ---------- */
#if VK_HAS_PTHREAD
#ifndef VK_POOL_MAX_WORKERS
#define VK_POOL_MAX_WORKERS 16
#endif
typedef struct {
    int initialized;
    int n_workers;
    int shutdown;
    uint64_t generation;
    int active_jobs;
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    pthread_t workers[VK_POOL_MAX_WORKERS];
    /* current matvec job payload */
    const int8_t *q;
    const float *scales;
    const float *x;
    float *out;
    int rows;
    int cols;
    int n_active_threads;
} VkThreadPool;

static VkThreadPool g_vk_pool = {0};

static void *vk_pool_worker_main(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t last_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_vk_pool.mu);
        while (!g_vk_pool.shutdown && g_vk_pool.generation == last_gen) {
            pthread_cond_wait(&g_vk_pool.cv_start, &g_vk_pool.mu);
        }
        if (g_vk_pool.shutdown) {
            pthread_mutex_unlock(&g_vk_pool.mu);
            break;
        }
        last_gen = g_vk_pool.generation;
        int nt = g_vk_pool.n_active_threads;
        int rows = g_vk_pool.rows;
        int cols = g_vk_pool.cols;
        const int8_t *q = g_vk_pool.q;
        const float *scales = g_vk_pool.scales;
        const float *x = g_vk_pool.x;
        float *out = g_vk_pool.out;
        pthread_mutex_unlock(&g_vk_pool.mu);

        if (tid < nt) {
            int chunk = (rows + nt - 1) / nt;
            int rs = tid * chunk;
            int re = rs + chunk;
            if (rs < rows) {
                if (re > rows) re = rows;
                vk_matvec_q8_0_slice(q, scales, x, out, rs, re, cols);
            }
        }

        pthread_mutex_lock(&g_vk_pool.mu);
        g_vk_pool.active_jobs--;
        if (g_vk_pool.active_jobs == 0) {
            pthread_cond_signal(&g_vk_pool.cv_done);
        }
        pthread_mutex_unlock(&g_vk_pool.mu);
    }
    return NULL;
}

static void vk_pool_ensure(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > VK_POOL_MAX_WORKERS) n_threads = VK_POOL_MAX_WORKERS;
    if (g_vk_pool.initialized) return;
    pthread_mutex_init(&g_vk_pool.mu, NULL);
    pthread_cond_init(&g_vk_pool.cv_start, NULL);
    pthread_cond_init(&g_vk_pool.cv_done, NULL);
    g_vk_pool.n_workers = n_threads;
    g_vk_pool.shutdown = 0;
    g_vk_pool.generation = 0;
    for (int i = 0; i < n_threads; ++i) {
        pthread_create(&g_vk_pool.workers[i], NULL, vk_pool_worker_main, (void *)(intptr_t)i);
    }
    g_vk_pool.initialized = 1;
}
#endif

VK_EXPORT void vk_matvec_q8_0_pooled(const int8_t *q, const float *scales, const float *x, float *out, int rows, int cols, int n_threads) {
    if (!q || !scales || !x || !out || rows <= 0 || cols <= 0) return;
#if VK_HAS_PTHREAD
    if (n_threads > 1 && rows >= 128) {
        if (n_threads > VK_POOL_MAX_WORKERS) n_threads = VK_POOL_MAX_WORKERS;
        vk_pool_ensure(n_threads);
        int nt = n_threads < g_vk_pool.n_workers ? n_threads : g_vk_pool.n_workers;
        pthread_mutex_lock(&g_vk_pool.mu);
        g_vk_pool.q = q;
        g_vk_pool.scales = scales;
        g_vk_pool.x = x;
        g_vk_pool.out = out;
        g_vk_pool.rows = rows;
        g_vk_pool.cols = cols;
        g_vk_pool.n_active_threads = nt;
        g_vk_pool.active_jobs = g_vk_pool.n_workers;
        g_vk_pool.generation++;
        pthread_cond_broadcast(&g_vk_pool.cv_start);
        while (g_vk_pool.active_jobs > 0) {
            pthread_cond_wait(&g_vk_pool.cv_done, &g_vk_pool.mu);
        }
        pthread_mutex_unlock(&g_vk_pool.mu);
        return;
    }
#endif
    vk_matvec_q8_0_slice(q, scales, x, out, 0, rows, cols);
}

/* ---------- 6. Direct GGML Q4_K (144-byte / 256-weight super-block) Dequant-Fused MatVec ---------- */
static inline float vk_fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(float));
    return f;
}

VK_EXPORT void vk_matvec_ggml_q4_k_raw(const uint8_t *blocks, const float *x, float *out, int rows, int cols) {
    if (!blocks || !x || !out || rows <= 0 || cols <= 0 || (cols % 256) != 0) return;
    int nb_per_row = cols / 256;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + (size_t)r * (size_t)nb_per_row * 144u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        __m512 vacc = _mm512_setzero_ps();
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (int b = 0; b < nb_per_row; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 144u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float dmin = vk_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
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
                __m512 vd1 = _mm512_set1_ps(d * (float)scales[is]);
                __m512 vm1 = _mm512_set1_ps(dmin * (float)mins[is]);
                __m512 vd2 = _mm512_set1_ps(d * (float)scales[is + 1]);
                __m512 vm2 = _mm512_set1_ps(dmin * (float)mins[is + 1]);
                const uint8_t *qg = qs + g * 32;
                const float *xlo = xb + g * 64;
                const float *xhi = xlo + 32;

                __m128i b0 = _mm_loadu_si128((const __m128i *)(qg + 0));
                __m128i b1 = _mm_loadu_si128((const __m128i *)(qg + 16));
                __m128i lo0 = _mm_and_si128(b0, mask0f);
                __m128i lo1 = _mm_and_si128(b1, mask0f);
                __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), mask0f);
                __m128i hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), mask0f);

                __m512 xlo0 = _mm512_loadu_ps(xlo + 0);
                __m512 xlo1 = _mm512_loadu_ps(xlo + 16);
                __m512 xhi0 = _mm512_loadu_ps(xhi + 0);
                __m512 xhi1 = _mm512_loadu_ps(xhi + 16);

                __m512 qlo0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo0));
                __m512 qlo1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo1));
                __m512 qhi0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi0));
                __m512 qhi1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi1));

                __m512 lo_dot = _mm512_fmadd_ps(qlo0, xlo0, _mm512_mul_ps(qlo1, xlo1));
                __m512 hi_dot = _mm512_fmadd_ps(qhi0, xhi0, _mm512_mul_ps(qhi1, xhi1));
                vacc = _mm512_fmadd_ps(vd1, lo_dot, vacc);
                vacc = _mm512_fnmadd_ps(vm1, _mm512_add_ps(xlo0, xlo1), vacc);
                vacc = _mm512_fmadd_ps(vd2, hi_dot, vacc);
                vacc = _mm512_fnmadd_ps(vm2, _mm512_add_ps(xhi0, xhi1), vacc);
                is += 2;
            }
        }
        out[r] = _mm512_reduce_add_ps(vacc);
#elif defined(__AVX2__)
        __m256 vacc = _mm256_setzero_ps();
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (int b = 0; b < nb_per_row; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 144u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float dmin = vk_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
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
                __m256 vd1 = _mm256_set1_ps(d * (float)scales[is]);
                __m256 vm1 = _mm256_set1_ps(dmin * (float)mins[is]);
                __m256 vd2 = _mm256_set1_ps(d * (float)scales[is + 1]);
                __m256 vm2 = _mm256_set1_ps(dmin * (float)mins[is + 1]);
                const uint8_t *qg = qs + g * 32;
                const float *xlo = xb + g * 64;
                const float *xhi = xlo + 32;
                for (int l = 0; l < 32; l += 8) {
                    __m128i bv = _mm_loadl_epi64((const __m128i *)(qg + l));
                    __m128i lo = _mm_and_si128(bv, mask0f);
                    __m128i hi = _mm_and_si128(_mm_srli_epi16(bv, 4), mask0f);
                    __m256 qlo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
                    __m256 qhi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
                    __m256 xv_lo = _mm256_loadu_ps(xlo + l);
                    __m256 xv_hi = _mm256_loadu_ps(xhi + l);
                    vacc = _mm256_fmadd_ps(_mm256_fmsub_ps(vd1, qlo, vm1), xv_lo, vacc);
                    vacc = _mm256_fmadd_ps(_mm256_fmsub_ps(vd2, qhi, vm2), xv_hi, vacc);
                }
                is += 2;
            }
        }
        out[r] = vk_hsum256_ps(vacc);
#else
        float acc = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 144u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float dmin = vk_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
            const uint8_t *sc = blk + 4;
            const uint8_t *qs = blk + 16;
            const float *xb = x + b * 256;
            uint8_t scales[8], mins[8];
            for (int j = 0; j < 4; ++j) { scales[j] = sc[j] & 63u; mins[j] = sc[j + 4] & 63u; }
            for (int j = 4; j < 8; ++j) {
                scales[j] = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
                mins[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            int is = 0;
            for (int g = 0; g < 4; ++g) {
                float d1 = d * (float)scales[is], m1 = dmin * (float)mins[is];
                float d2 = d * (float)scales[is + 1], m2 = dmin * (float)mins[is + 1];
                const uint8_t *qg = qs + g * 32;
                const float *xlo = xb + g * 64, *xhi = xlo + 32;
                for (int l = 0; l < 32; ++l) {
                    uint8_t byte_v = qg[l];
                    acc += (d1 * (float)(byte_v & 0x0Fu) - m1) * xlo[l];
                    acc += (d2 * (float)(byte_v >> 4) - m2) * xhi[l];
                }
                is += 2;
            }
        }
        out[r] = acc;
#endif
    }
}

/* ---------- 7. Full C Transformer Layer Forward Pass (Zero Python/NumPy round-trips) ---------- */
VK_EXPORT void vk_transformer_layer_q8_f32(
    float *x,               /* [n_embd] in-place hidden state */
    const float *norm1_w,   /* [n_embd] */
    const int8_t *wq_q, const float *wq_s, /* [n_embd, n_embd] */
    const int8_t *wk_q, const float *wk_s, /* [kv_dim, n_embd] */
    const int8_t *wv_q, const float *wv_s, /* [kv_dim, n_embd] */
    const int8_t *wo_q, const float *wo_s, /* [n_embd, n_embd] */
    const float *norm2_w,   /* [n_embd] */
    const int8_t *wg_q, const float *wg_s, /* [ffn_dim, n_embd] */
    const int8_t *wu_q, const float *wu_s, /* [ffn_dim, n_embd] */
    const int8_t *wd_q, const float *wd_s, /* [n_embd, ffn_dim] */
    float *k_cache,         /* [max_ctx, kv_dim] */
    float *v_cache,         /* [max_ctx, kv_dim] */
    int n_embd, int n_head, int n_kv_head, int ffn_dim,
    int pos, int max_ctx, float rms_eps, float rope_theta, int sliding_window,
    int rms_plus_one
) {
    if (!x || pos < 0 || pos >= max_ctx || n_head <= 0 || n_kv_head <= 0) return;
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
        return;
    }

    /* 1. Input RMSNorm */
    float ss = 0.0f;
    for (int i = 0; i < n_embd; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n_embd + rms_eps);
    for (int i = 0; i < n_embd; ++i) {
        float w = rms_plus_one ? (1.0f + norm1_w[i]) : norm1_w[i];
        xn[i] = x[i] * inv * w;
    }

    /* 2. Q, K, V projections */
    vk_matvec_q8_0_slice(wq_q, wq_s, xn, q, 0, n_embd, n_embd);
    vk_matvec_q8_0_slice(wk_q, wk_s, xn, k, 0, kv_dim, n_embd);
    vk_matvec_q8_0_slice(wv_q, wv_s, xn, v, 0, kv_dim, n_embd);

    /* 3. RoPE on Q and K + write KV cache */
    int half = head_dim / 2;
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
    float *k_slot = k_cache + (size_t)pos * (size_t)kv_dim;
    float *v_slot = v_cache + (size_t)pos * (size_t)kv_dim;
    vk_fused_rope_kv_write(k, v, k_slot, v_slot, n_kv_head, head_dim, pos, rope_theta);

    /* 4. GQA Attention over [start_t .. pos] */
    int start_t = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);
    for (int h = 0; h < n_head; ++h) {
        int kvh = h / group_size;
        if (kvh >= n_kv_head) kvh = n_kv_head - 1;
        const float *qh = q + (size_t)h * (size_t)head_dim;
        float max_s = -1e30f;
        for (int t = start_t; t <= pos; ++t) {
            const float *kt = k_cache + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
            float sc = dot * inv_sqrt_hd;
            scores[t - start_t] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        int len = pos - start_t + 1;
        for (int i = 0; i < len; ++i) {
            float e = expf(scores[i] - max_s);
            scores[i] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / (sum_e + 1e-12f);
        float *ah = attn_out + (size_t)h * (size_t)head_dim;
        memset(ah, 0, sizeof(float) * (size_t)head_dim);
        for (int i = 0; i < len; ++i) {
            float w = scores[i] * inv_e;
            const float *vt = v_cache + (size_t)(start_t + i) * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
            for (int d = 0; d < head_dim; ++d) ah[d] += w * vt[d];
        }
    }

    /* 5. O-proj + residual */
    vk_matvec_q8_0_slice(wo_q, wo_s, attn_out, o_out, 0, n_embd, n_embd);
    for (int i = 0; i < n_embd; ++i) x[i] += o_out[i];

    /* 6. FFN RMSNorm */
    ss = 0.0f;
    for (int i = 0; i < n_embd; ++i) ss += x[i] * x[i];
    inv = 1.0f / sqrtf(ss / (float)n_embd + rms_eps);
    for (int i = 0; i < n_embd; ++i) {
        float w = rms_plus_one ? (1.0f + norm2_w[i]) : norm2_w[i];
        xn[i] = x[i] * inv * w;
    }

    /* 7. SwiGLU FFN + residual */
    vk_matvec_q8_0_slice(wg_q, wg_s, xn, gate, 0, ffn_dim, n_embd);
    vk_matvec_q8_0_slice(wu_q, wu_s, xn, up, 0, ffn_dim, n_embd);
    vk_fused_swiglu_f32(gate, up, gate, ffn_dim);
    vk_matvec_q8_0_slice(wd_q, wd_s, gate, o_out, 0, n_embd, ffn_dim);
    for (int i = 0; i < n_embd; ++i) x[i] += o_out[i];

    free(xn); free(q); free(k); free(v); free(attn_out); free(o_out); free(gate); free(up); free(scores);
}

/* ---------- 8. Direct GGML Q4_0 (18B/32), Q5_0 (22B/32), Q5_K (176B/256), Q6_K (210B/256) MatVec ---------- */
VK_EXPORT void vk_matvec_ggml_q4_0_raw(const uint8_t *blocks, const float *x, float *out, int rows, int cols) {
    if (!blocks || !x || !out || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    int nb = cols / 32;
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        const uint8_t *row_ptr = blocks + (size_t)r * (size_t)nb * 18u;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 18u;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = vk_fp16_to_f32(dh);
            const uint8_t *qs = blk + 2;
            const float *xb = x + b * 32;
            float bsum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int q0 = (int)(qs[j] & 0x0Fu) - 8;
                int q1 = (int)(qs[j] >> 4) - 8;
                bsum += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
            }
            acc += d * bsum;
        }
        out[r] = acc;
    }
}

VK_EXPORT void vk_matvec_ggml_q5_0_raw(const uint8_t *blocks, const float *x, float *out, int rows, int cols) {
    if (!blocks || !x || !out || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    int nb = cols / 32;
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        const uint8_t *row_ptr = blocks + (size_t)r * (size_t)nb * 22u;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 22u;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = vk_fp16_to_f32(dh);
            uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
            const uint8_t *qs = blk + 6;
            const float *xb = x + b * 32;
            float bsum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int h0 = (int)((qh >> j) & 1u) << 4;
                int h1 = (int)((qh >> (j + 16)) & 1u) << 4;
                int q0 = ((int)(qs[j] & 0x0Fu) | h0) - 16;
                int q1 = ((int)(qs[j] >> 4) | h1) - 16;
                bsum += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
            }
            acc += d * bsum;
        }
        out[r] = acc;
    }
}

VK_EXPORT void vk_matvec_ggml_q5_k_raw(const uint8_t *blocks, const float *x, float *out, int rows, int cols) {
    if (!blocks || !x || !out || rows <= 0 || cols <= 0 || (cols % 256) != 0) return;
    int nb = cols / 256;
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        const uint8_t *row_ptr = blocks + (size_t)r * (size_t)nb * 176u;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 176u;
            float d = vk_fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float dmin = vk_fp16_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
            const uint8_t *sc = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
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

            uint8_t u1 = 1u, u2 = 2u;
            int is = 0;
            for (int g = 0; g < 4; ++g) {
                float d1 = d * (float)scales[is], m1 = dmin * (float)mins[is];
                float d2 = d * (float)scales[is + 1], m2 = dmin * (float)mins[is + 1];
                const uint8_t *qg = qs + g * 32;
                const float *xlo = xb + g * 64;
                const float *xhi = xlo + 32;
                for (int l = 0; l < 32; ++l) {
                    int v0 = (int)(qg[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                    int v1 = (int)(qg[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                    acc += (d1 * (float)v0 - m1) * xlo[l];
                    acc += (d2 * (float)v1 - m2) * xhi[l];
                }
                u1 <<= 2;
                u2 <<= 2;
                is += 2;
            }
        }
        out[r] = acc;
    }
}

VK_EXPORT void vk_matvec_ggml_q6_k_raw(const uint8_t *blocks, const float *x, float *out, int rows, int cols) {
    if (!blocks || !x || !out || rows <= 0 || cols <= 0 || (cols % 256) != 0) return;
    int nb = cols / 256;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + (size_t)r * (size_t)nb * 210u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        __m512 vacc = _mm512_setzero_ps();
        const __m512i vmask0f = _mm512_set1_epi32(0x0F);
        const __m512i vmask03 = _mm512_set1_epi32(0x03);
        const __m512i v32 = _mm512_set1_epi32(32);
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 210u;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = vk_fp16_to_f32((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
            const float *xb = x + b * 256;

            for (int n = 0; n < 2; ++n) {
                const uint8_t *qln = ql + n * 64;
                const uint8_t *qhn = qh + n * 32;
                const int8_t *scn = sc + n * 8;
                const float *xn = xb + n * 128;
                for (int is = 0; is < 2; ++is) {
                    int off = is * 16;
                    __m512i ql0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(qln + off)));
                    __m512i ql1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(qln + off + 32)));
                    __m512i qhv = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(qhn + off)));

                    __m512i q1 = _mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(ql0, vmask0f), _mm512_slli_epi32(_mm512_and_si512(qhv, vmask03), 4)), v32);
                    __m512i q2 = _mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(ql1, vmask0f), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qhv, 2), vmask03), 4)), v32);
                    __m512i q3 = _mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(ql0, 4), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qhv, 4), vmask03), 4)), v32);
                    __m512i q4 = _mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(ql1, 4), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qhv, 6), vmask03), 4)), v32);

                    vacc = _mm512_fmadd_ps(_mm512_set1_ps(d * (float)scn[is + 0]), _mm512_mul_ps(_mm512_cvtepi32_ps(q1), _mm512_loadu_ps(xn + off + 0)), vacc);
                    vacc = _mm512_fmadd_ps(_mm512_set1_ps(d * (float)scn[is + 2]), _mm512_mul_ps(_mm512_cvtepi32_ps(q2), _mm512_loadu_ps(xn + off + 32)), vacc);
                    vacc = _mm512_fmadd_ps(_mm512_set1_ps(d * (float)scn[is + 4]), _mm512_mul_ps(_mm512_cvtepi32_ps(q3), _mm512_loadu_ps(xn + off + 64)), vacc);
                    vacc = _mm512_fmadd_ps(_mm512_set1_ps(d * (float)scn[is + 6]), _mm512_mul_ps(_mm512_cvtepi32_ps(q4), _mm512_loadu_ps(xn + off + 96)), vacc);
                }
            }
        }
        out[r] = _mm512_reduce_add_ps(vacc);
#else
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 210u;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = vk_fp16_to_f32((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
            const float *xb = x + b * 256;
            for (int n = 0; n < 2; ++n) {
                const uint8_t *qln = ql + n * 64;
                const uint8_t *qhn = qh + n * 32;
                const int8_t *scn = sc + n * 8;
                const float *xn = xb + n * 128;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((qln[l] & 0x0Fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((qln[l] >> 4) | (((qhn[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3u) << 4)) - 32;
                    acc += d * (float)scn[is + 0] * (float)q1 * xn[l + 0];
                    acc += d * (float)scn[is + 2] * (float)q2 * xn[l + 32];
                    acc += d * (float)scn[is + 4] * (float)q3 * xn[l + 64];
                    acc += d * (float)scn[is + 6] * (float)q4 * xn[l + 96];
                }
            }
        }
        out[r] = acc;
#endif
    }
}

/* ---------- 9. Single-Call Full-Model C Decode Step (All Layers + Final Norm + Logits + Greedy Argmax) ---------- */
VK_EXPORT int vk_model_decode_token_q8_f32(
    float *x,                     /* [n_embd] initial token embedding; updated in-place */
    int n_layer,
    const float *const *norm1_w,
    const int8_t *const *wq_q, const float *const *wq_s,
    const int8_t *const *wk_q, const float *const *wk_s,
    const int8_t *const *wv_q, const float *const *wv_s,
    const int8_t *const *wo_q, const float *const *wo_s,
    const float *const *norm2_w,
    const int8_t *const *wg_q, const float *const *wg_s,
    const int8_t *const *wu_q, const float *const *wu_s,
    const int8_t *const *wd_q, const float *const *wd_s,
    float *const *k_caches,
    float *const *v_caches,
    const float *final_norm_w,    /* [n_embd] */
    const int8_t *lm_head_q,      /* [vocab_size, n_embd] */
    const float *lm_head_s,       /* [vocab_size] */
    float *logits_out,            /* [vocab_size] */
    int vocab_size, int n_embd, int n_head, int n_kv_head, int ffn_dim,
    int pos, int max_ctx, float rms_eps, float rope_theta, int sliding_window, int rms_plus_one
) {
    if (!x || !final_norm_w || !lm_head_q || !lm_head_s || !logits_out || n_layer <= 0 || vocab_size <= 0) return -1;
    for (int l = 0; l < n_layer; ++l) {
        vk_transformer_layer_q8_f32(
            x, norm1_w[l],
            wq_q[l], wq_s[l], wk_q[l], wk_s[l], wv_q[l], wv_s[l], wo_q[l], wo_s[l],
            norm2_w[l],
            wg_q[l], wg_s[l], wu_q[l], wu_s[l], wd_q[l], wd_s[l],
            k_caches[l], v_caches[l],
            n_embd, n_head, n_kv_head, ffn_dim,
            pos, max_ctx, rms_eps, rope_theta, sliding_window, rms_plus_one
        );
    }
    /* Final RMSNorm */
    float *xn = (float *)malloc(sizeof(float) * (size_t)n_embd);
    if (!xn) return -1;
    float ss = 0.0f;
    for (int i = 0; i < n_embd; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n_embd + rms_eps);
    for (int i = 0; i < n_embd; ++i) {
        float w = rms_plus_one ? (1.0f + final_norm_w[i]) : final_norm_w[i];
        xn[i] = x[i] * inv * w;
    }
    /* LM Head logits */
    vk_matvec_q8_0_slice(lm_head_q, lm_head_s, xn, logits_out, 0, vocab_size, n_embd);
    free(xn);
    /* Greedy argmax */
    int best_id = 0;
    float best_val = logits_out[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits_out[i] > best_val) {
            best_val = logits_out[i];
            best_id = i;
        }
    }
    return best_id;
}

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

/* ---------- 11. Full-Feature Single-Call Proprietary C Forward Engine (v1.0.7) ----------
 * Supports all 13 GGML tensor types natively, Qwen2 Q/K/V/O biases, Qwen3 QK-norm,
 * NeoX & normal RoPE with scaling & partial rope_dim, SwiGLU & GeGLU, Gemma rms_plus_one,
 * sliding window, and zero-malloc preallocated contiguous KV cache + scratch buffer!
 */
static inline void vk_apply_rope_vec(
    float *vec, int n_heads, int head_dim, int rope_dim, int pos, float rope_theta, float rope_scale, int rope_neox
) {
    int rd = (rope_dim > 0 && rope_dim <= head_dim) ? rope_dim : head_dim;
    int half = rd / 2;
    float eff_pos = (float)pos / (rope_scale > 1e-6f ? rope_scale : 1.0f);
    for (int i = 0; i < half; ++i) {
        float f_scale = (g_vk_rope_freqs && i < g_vk_rope_freqs_len && g_vk_rope_freqs[i] > 1e-12f) ? g_vk_rope_freqs[i] : 1.0f;
        float ang = eff_pos / (powf(rope_theta, (float)(2 * i) / (float)rd) * f_scale);
        float ca = cosf(ang), sa = sinf(ang);
        if (rope_neox) {
            for (int h = 0; h < n_heads; ++h) {
                float *vh = vec + (size_t)h * (size_t)head_dim;
                float x0 = vh[i], x1 = vh[i + half];
                vh[i] = x0 * ca - x1 * sa;
                vh[i + half] = x0 * sa + x1 * ca;
            }
        } else {
            int i0 = 2 * i, i1 = 2 * i + 1;
            for (int h = 0; h < n_heads; ++h) {
                float *vh = vec + (size_t)h * (size_t)head_dim;
                float x0 = vh[i0], x1 = vh[i1];
                vh[i0] = x0 * ca - x1 * sa;
                vh[i1] = x0 * sa + x1 * ca;
            }
        }
    }
}

static inline void vk_rmsnorm_opt(const float *x, const float *w, float *out, int n, float eps, int plus_one) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        if (plus_one) {
            for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
        } else {
            for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
        }
    } else {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
    }
}

VK_EXPORT int vk_real_model_forward_token(
    float *x,                           /* [n_embd] input embedding (updated in-place) */
    int n_layer,
    const float *const *norm1_w,
    const uint8_t *const *wq_raw, const int *wq_type, const float *const *bq,
    const uint8_t *const *wk_raw, const int *wk_type, const float *const *bk,
    const uint8_t *const *wv_raw, const int *wv_type, const float *const *bv,
    const uint8_t *const *wo_raw, const int *wo_type, const float *const *bo,
    const float *const *q_norm_w, const float *const *k_norm_w,
    const float *const *norm2_w,
    const uint8_t *const *wg_raw, const int *wg_type,
    const uint8_t *const *wu_raw, const int *wu_type,
    const uint8_t *const *wd_raw, const int *wd_type,
    float *k_cache_all,                 /* [n_layer * max_ctx * kv_dim] contiguous */
    float *v_cache_all,                 /* [n_layer * max_ctx * kv_dim] contiguous */
    const float *final_norm_w,
    const uint8_t *lm_head_raw, int lm_head_type,
    float *logits_out,                  /* [vocab_size] */
    float *scratch,                     /* caller-preallocated scratch: >= 4*n_embd + 2*kv_dim + 2*ffn_dim + max_ctx */
    int vocab_size, int n_embd, int n_head, int n_kv_head, int ffn_dim,
    int pos, int max_ctx, float rms_eps, float rope_theta, float rope_scale, int rope_dim,
    int rope_neox, int sliding_window, int rms_plus_one, int use_geglu
) {
    if (!x || !lm_head_raw || !logits_out || !scratch || n_layer <= 0 || vocab_size <= 0 || pos < 0 || pos >= max_ctx) return -1;
    int head_dim = n_embd / n_head;
    int kv_dim = n_kv_head * head_dim;
    int group_size = n_head / n_kv_head;
    if (group_size < 1) group_size = 1;

    /* Zero-malloc slice pointers into caller-owned scratch buffer */
    float *xn = scratch;
    float *q = xn + n_embd;
    float *attn_out = q + n_embd;
    float *o_out = attn_out + n_embd;
    float *k = o_out + n_embd;
    float *v = k + kv_dim;
    float *gate = v + kv_dim;
    float *up = gate + ffn_dim;
    float *scores = up + ffn_dim;

    int start_t = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    int attn_len = pos - start_t + 1;
    float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);
    size_t layer_kv_stride = (size_t)max_ctx * (size_t)kv_dim;

    const int n_thr = vk_auto_threads();
    for (int l = 0; l < n_layer; ++l) {
        vk_rmsnorm_opt(x, norm1_w[l], xn, n_embd, rms_eps, rms_plus_one);

        if (vk_matvec_ggml_typed_mt(wq_raw[l], xn, q, n_embd, n_embd, wq_type[l], n_thr) != 0 ||
            vk_matvec_ggml_typed_mt(wk_raw[l], xn, k, kv_dim, n_embd, wk_type[l], n_thr) != 0 ||
            vk_matvec_ggml_typed_mt(wv_raw[l], xn, v, kv_dim, n_embd, wv_type[l], n_thr) != 0) {
            return -2;
        }
        if (bq[l]) { for (int i = 0; i < n_embd; ++i) q[i] += bq[l][i]; }
        if (bk[l]) { for (int i = 0; i < kv_dim; ++i) k[i] += bk[l][i]; }
        if (bv[l]) { for (int i = 0; i < kv_dim; ++i) v[i] += bv[l][i]; }

        if (q_norm_w[l]) {
            for (int h = 0; h < n_head; ++h) {
                float *qh = q + (size_t)h * (size_t)head_dim;
                vk_rmsnorm_opt(qh, q_norm_w[l], qh, head_dim, rms_eps, rms_plus_one);
            }
        }
        if (k_norm_w[l]) {
            for (int h = 0; h < n_kv_head; ++h) {
                float *kh = k + (size_t)h * (size_t)head_dim;
                vk_rmsnorm_opt(kh, k_norm_w[l], kh, head_dim, rms_eps, rms_plus_one);
            }
        }

        vk_apply_rope_vec(q, n_head, head_dim, rope_dim, pos, rope_theta, rope_scale, rope_neox);
        vk_apply_rope_vec(k, n_kv_head, head_dim, rope_dim, pos, rope_theta, rope_scale, rope_neox);

        float *kc_layer = k_cache_all + (size_t)l * layer_kv_stride;
        float *vc_layer = v_cache_all + (size_t)l * layer_kv_stride;
        memcpy(kc_layer + (size_t)pos * (size_t)kv_dim, k, sizeof(float) * (size_t)kv_dim);
        memcpy(vc_layer + (size_t)pos * (size_t)kv_dim, v, sizeof(float) * (size_t)kv_dim);

        /* Single-pass Tiled Online-Softmax FlashAttention (O(1) scratch + AVX-512/AVX2 FMA) */
        (void)scores;
        (void)attn_len;
        for (int h = 0; h < n_head; ++h) {
            int kvh = h / group_size;
            if (kvh >= n_kv_head) kvh = n_kv_head - 1;
            const float *qh = q + (size_t)h * (size_t)head_dim;
            float *ah = attn_out + (size_t)h * (size_t)head_dim;
            memset(ah, 0, sizeof(float) * (size_t)head_dim);
            float m_run = -1e30f;
            float l_run = 0.0f;
            for (int t = start_t; t <= pos; ++t) {
                const float *kt = kc_layer + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
                const float *vt = vc_layer + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
                float dot = 0.0f;
                int d = 0;
#if defined(__AVX512F__)
                __m512 vdot = _mm512_setzero_ps();
                for (; d + 16 <= head_dim; d += 16) {
                    vdot = _mm512_fmadd_ps(_mm512_loadu_ps(qh + d), _mm512_loadu_ps(kt + d), vdot);
                }
                dot = _mm512_reduce_add_ps(vdot);
#elif defined(__AVX2__)
                __m256 vdot = _mm256_setzero_ps();
                for (; d + 8 <= head_dim; d += 8) {
                    vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kt + d), vdot);
                }
                dot = vk_hsum256_ps(vdot);
#endif
                for (; d < head_dim; ++d) dot += qh[d] * kt[d];
                float sc = dot * inv_sqrt_hd;

                if (sc > m_run) {
                    float alpha = expf(m_run - sc);
                    l_run = l_run * alpha + 1.0f;
                    m_run = sc;
                    int j = 0;
#if defined(__AVX512F__)
                    __m512 valpha = _mm512_set1_ps(alpha);
                    for (; j + 16 <= head_dim; j += 16) {
                        _mm512_storeu_ps(ah + j, _mm512_fmadd_ps(_mm512_loadu_ps(ah + j), valpha, _mm512_loadu_ps(vt + j)));
                    }
#elif defined(__AVX2__)
                    __m256 valpha = _mm256_set1_ps(alpha);
                    for (; j + 8 <= head_dim; j += 8) {
                        _mm256_storeu_ps(ah + j, _mm256_fmadd_ps(_mm256_loadu_ps(ah + j), valpha, _mm256_loadu_ps(vt + j)));
                    }
#endif
                    for (; j < head_dim; ++j) ah[j] = ah[j] * alpha + vt[j];
                } else {
                    float p = expf(sc - m_run);
                    l_run += p;
                    int j = 0;
#if defined(__AVX512F__)
                    __m512 vp = _mm512_set1_ps(p);
                    for (; j + 16 <= head_dim; j += 16) {
                        _mm512_storeu_ps(ah + j, _mm512_fmadd_ps(vp, _mm512_loadu_ps(vt + j), _mm512_loadu_ps(ah + j)));
                    }
#elif defined(__AVX2__)
                    __m256 vp = _mm256_set1_ps(p);
                    for (; j + 8 <= head_dim; j += 8) {
                        _mm256_storeu_ps(ah + j, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vt + j), _mm256_loadu_ps(ah + j)));
                    }
#endif
                    for (; j < head_dim; ++j) ah[j] += p * vt[j];
                }
            }
            float inv_l = 1.0f / (l_run + 1e-12f);
            for (int d = 0; d < head_dim; ++d) ah[d] *= inv_l;
        }

        if (vk_matvec_ggml_typed_mt(wo_raw[l], attn_out, o_out, n_embd, n_embd, wo_type[l], n_thr) != 0) return -3;
        if (bo[l]) { for (int i = 0; i < n_embd; ++i) o_out[i] += bo[l][i]; }
        for (int i = 0; i < n_embd; ++i) x[i] += o_out[i];

        vk_rmsnorm_opt(x, norm2_w[l], xn, n_embd, rms_eps, rms_plus_one);
        if (vk_matvec_ggml_typed_mt(wg_raw[l], xn, gate, ffn_dim, n_embd, wg_type[l], n_thr) != 0 ||
            vk_matvec_ggml_typed_mt(wu_raw[l], xn, up, ffn_dim, n_embd, wu_type[l], n_thr) != 0) {
            return -4;
        }
        if (use_geglu) {
            const float k_c = 0.7978845608f; /* sqrt(2/pi) */
            for (int i = 0; i < ffn_dim; ++i) {
                float g = gate[i];
                float gelu = 0.5f * g * (1.0f + tanhf(k_c * (g + 0.044715f * g * g * g)));
                gate[i] = gelu * up[i];
            }
        } else {
            vk_fused_swiglu_f32(gate, up, gate, ffn_dim);
        }
        if (vk_matvec_ggml_typed_mt(wd_raw[l], gate, o_out, n_embd, ffn_dim, wd_type[l], n_thr) != 0) return -5;
        for (int i = 0; i < n_embd; ++i) x[i] += o_out[i];
    }

    vk_rmsnorm_opt(x, final_norm_w, xn, n_embd, rms_eps, rms_plus_one);
    if (vk_matvec_ggml_typed_mt(lm_head_raw, xn, logits_out, vocab_size, n_embd, lm_head_type, n_thr) != 0) return -6;
    return 0;
}


/* ============================================================================
 * Veltn-Core v1.0.8: SIMD F32 Dot, Persistent Typed MatVec Thread Pool,
 * Batched C Prefill & Optional Q8 KV Cache Forward
 * ============================================================================ */

static inline float vk_dot_f32_simd(const float *a, const float *b, int n) {
    int i = 0;
#if defined(__AVX512F__)
    __m512 vacc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        vacc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), vacc);
    }
    float acc = _mm512_reduce_add_ps(vacc);
#elif defined(__AVX2__)
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        vacc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), vacc);
    }
    float acc = vk_hsum256_ps(vacc);
#else
    float acc = 0.0f;
#endif
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

static int vk_matvec_ggml_typed_slice(const uint8_t *raw, const float *x, float *out, int r_start, int r_end, int cols, int ggml_type) {
    int rows = r_end - r_start;
    if (rows <= 0) return 0;
    size_t rbytes = vk_ggml_row_bytes(cols, ggml_type);
    if (rbytes == 0u) return -1;
    const uint8_t *raw_sub = raw + (size_t)r_start * rbytes;
    float *out_sub = out + r_start;

    if (ggml_type == 0) {
        const float *wf = (const float *)raw_sub;
        for (int r = 0; r < rows; ++r) {
            out_sub[r] = vk_dot_f32_simd(wf + (size_t)r * (size_t)cols, x, cols);
        }
        return 0;
    }
    if (ggml_type == 2)  { vk_matvec_ggml_q4_0_raw(raw_sub, x, out_sub, rows, cols); return 0; }
    if (ggml_type == 6)  { vk_matvec_ggml_q5_0_raw(raw_sub, x, out_sub, rows, cols); return 0; }
    if (ggml_type == 12) { vk_matvec_ggml_q4_k_raw(raw_sub, x, out_sub, rows, cols); return 0; }
    if (ggml_type == 13) { vk_matvec_ggml_q5_k_raw(raw_sub, x, out_sub, rows, cols); return 0; }
    if (ggml_type == 14) { vk_matvec_ggml_q6_k_raw(raw_sub, x, out_sub, rows, cols); return 0; }
    if (ggml_type == 8) {
        if (cols % 32 != 0) return -1;
        int nb = cols / 32;
        for (int r = 0; r < rows; ++r) {
            const uint8_t *rp = raw_sub + (size_t)r * rbytes;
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
            out_sub[r] = acc;
        }
        return 0;
    }

    float *row_tmp = (float *)malloc(sizeof(float) * (size_t)cols);
    if (!row_tmp) return -1;
    for (int r = 0; r < rows; ++r) {
        if (vk_dequant_row_ggml(raw_sub + (size_t)r * rbytes, row_tmp, cols, ggml_type) != 0) {
            free(row_tmp);
            return -1;
        }
        out_sub[r] = vk_dot_f32_simd(row_tmp, x, cols);
    }
    free(row_tmp);
    return 0;
}

#if VK_HAS_PTHREAD
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    pthread_t workers[VK_POOL_MAX_WORKERS];
    int n_workers;
    int initialized;
    int shutdown;
    int generation;
    int active_jobs;
    int n_active_threads;
    const uint8_t *raw;
    const float *x;
    float *out;
    int rows;
    int cols;
    int ggml_type;
    int err;
} vk_typed_pool_t;

static vk_typed_pool_t g_vk_typed_pool;

static void *vk_typed_pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    int my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_vk_typed_pool.mu);
        while (!g_vk_typed_pool.shutdown && g_vk_typed_pool.generation == my_gen) {
            pthread_cond_wait(&g_vk_typed_pool.cv_start, &g_vk_typed_pool.mu);
        }
        if (g_vk_typed_pool.shutdown) {
            pthread_mutex_unlock(&g_vk_typed_pool.mu);
            return NULL;
        }
        my_gen = g_vk_typed_pool.generation;
        int nt = g_vk_typed_pool.n_active_threads;
        const uint8_t *raw = g_vk_typed_pool.raw;
        const float *x = g_vk_typed_pool.x;
        float *out = g_vk_typed_pool.out;
        int rows = g_vk_typed_pool.rows;
        int cols = g_vk_typed_pool.cols;
        int gtype = g_vk_typed_pool.ggml_type;
        pthread_mutex_unlock(&g_vk_typed_pool.mu);

        int rc = 0;
        if (tid < nt) {
            int chunk = (rows + nt - 1) / nt;
            int r0 = tid * chunk;
            int r1 = r0 + chunk;
            if (r1 > rows) r1 = rows;
            if (r0 < r1) {
                rc = vk_matvec_ggml_typed_slice(raw, x, out, r0, r1, cols, gtype);
            }
        }

        pthread_mutex_lock(&g_vk_typed_pool.mu);
        if (rc != 0) g_vk_typed_pool.err = rc;
        g_vk_typed_pool.active_jobs--;
        if (g_vk_typed_pool.active_jobs == 0) {
            pthread_cond_signal(&g_vk_typed_pool.cv_done);
        }
        pthread_mutex_unlock(&g_vk_typed_pool.mu);
    }
}

static void vk_typed_pool_ensure(int n_threads) {
    if (g_vk_typed_pool.initialized) return;
    if (n_threads > VK_POOL_MAX_WORKERS) n_threads = VK_POOL_MAX_WORKERS;
    if (n_threads < 1) n_threads = 1;
    pthread_mutex_init(&g_vk_typed_pool.mu, NULL);
    pthread_cond_init(&g_vk_typed_pool.cv_start, NULL);
    pthread_cond_init(&g_vk_typed_pool.cv_done, NULL);
    g_vk_typed_pool.n_workers = n_threads;
    g_vk_typed_pool.shutdown = 0;
    g_vk_typed_pool.generation = 0;
    for (int i = 0; i < n_threads; ++i) {
        pthread_create(&g_vk_typed_pool.workers[i], NULL, vk_typed_pool_worker, (void *)(intptr_t)i);
    }
    g_vk_typed_pool.initialized = 1;
}
#elif defined(_WIN32)
typedef struct {
    SRWLOCK mu;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    HANDLE workers[VK_POOL_MAX_WORKERS];
    int n_workers;
    int initialized;
    int shutdown;
    int generation;
    int active_jobs;
    int n_active_threads;
    const uint8_t *raw;
    const float *x;
    float *out;
    int rows;
    int cols;
    int ggml_type;
    int err;
} vk_typed_win_pool_t;

static vk_typed_win_pool_t g_vk_typed_win_pool;

static unsigned __stdcall vk_typed_win_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    int my_gen = 0;
    for (;;) {
        AcquireSRWLockExclusive(&g_vk_typed_win_pool.mu);
        while (!g_vk_typed_win_pool.shutdown && g_vk_typed_win_pool.generation == my_gen) {
            SleepConditionVariableSRW(&g_vk_typed_win_pool.cv_start, &g_vk_typed_win_pool.mu, INFINITE, 0);
        }
        if (g_vk_typed_win_pool.shutdown) {
            ReleaseSRWLockExclusive(&g_vk_typed_win_pool.mu);
            return 0;
        }
        my_gen = g_vk_typed_win_pool.generation;
        int nt = g_vk_typed_win_pool.n_active_threads;
        const uint8_t *raw = g_vk_typed_win_pool.raw;
        const float *x = g_vk_typed_win_pool.x;
        float *out = g_vk_typed_win_pool.out;
        int rows = g_vk_typed_win_pool.rows;
        int cols = g_vk_typed_win_pool.cols;
        int gtype = g_vk_typed_win_pool.ggml_type;
        ReleaseSRWLockExclusive(&g_vk_typed_win_pool.mu);

        int rc = 0;
        if (tid < nt) {
            int chunk = (rows + nt - 1) / nt;
            int r0 = tid * chunk;
            int r1 = r0 + chunk;
            if (r1 > rows) r1 = rows;
            if (r0 < r1) {
                rc = vk_matvec_ggml_typed_slice(raw, x, out, r0, r1, cols, gtype);
            }
        }

        AcquireSRWLockExclusive(&g_vk_typed_win_pool.mu);
        if (rc != 0) g_vk_typed_win_pool.err = rc;
        g_vk_typed_win_pool.active_jobs--;
        if (g_vk_typed_win_pool.active_jobs == 0) {
            WakeConditionVariable(&g_vk_typed_win_pool.cv_done);
        }
        ReleaseSRWLockExclusive(&g_vk_typed_win_pool.mu);
    }
}

static void vk_typed_win_pool_ensure(int n_threads) {
    if (g_vk_typed_win_pool.initialized) return;
    if (n_threads > VK_POOL_MAX_WORKERS) n_threads = VK_POOL_MAX_WORKERS;
    if (n_threads < 1) n_threads = 1;
    InitializeSRWLock(&g_vk_typed_win_pool.mu);
    InitializeConditionVariable(&g_vk_typed_win_pool.cv_start);
    InitializeConditionVariable(&g_vk_typed_win_pool.cv_done);
    g_vk_typed_win_pool.n_workers = n_threads;
    g_vk_typed_win_pool.shutdown = 0;
    g_vk_typed_win_pool.generation = 0;
    for (int i = 0; i < n_threads; ++i) {
        g_vk_typed_win_pool.workers[i] = (HANDLE)_beginthreadex(NULL, 0, vk_typed_win_worker, (void *)(intptr_t)i, 0, NULL);
    }
    g_vk_typed_win_pool.initialized = 1;
}
#endif

VK_EXPORT int vk_matvec_ggml_typed_mt(const uint8_t *raw, const float *x, float *out, int rows, int cols, int ggml_type, int n_threads) {
    if (!raw || !x || !out || rows <= 0 || cols <= 0) return -1;
#if VK_HAS_PTHREAD
    if (n_threads > 1 && rows >= 256 && (size_t)rows * (size_t)cols >= 65536u) {
        if (n_threads > VK_POOL_MAX_WORKERS) n_threads = VK_POOL_MAX_WORKERS;
        vk_typed_pool_ensure(n_threads);
        int nt = n_threads < g_vk_typed_pool.n_workers ? n_threads : g_vk_typed_pool.n_workers;
        pthread_mutex_lock(&g_vk_typed_pool.mu);
        g_vk_typed_pool.raw = raw;
        g_vk_typed_pool.x = x;
        g_vk_typed_pool.out = out;
        g_vk_typed_pool.rows = rows;
        g_vk_typed_pool.cols = cols;
        g_vk_typed_pool.ggml_type = ggml_type;
        g_vk_typed_pool.err = 0;
        g_vk_typed_pool.n_active_threads = nt;
        g_vk_typed_pool.active_jobs = g_vk_typed_pool.n_workers;
        g_vk_typed_pool.generation++;
        pthread_cond_broadcast(&g_vk_typed_pool.cv_start);
        while (g_vk_typed_pool.active_jobs > 0) {
            pthread_cond_wait(&g_vk_typed_pool.cv_done, &g_vk_typed_pool.mu);
        }
        int err = g_vk_typed_pool.err;
        pthread_mutex_unlock(&g_vk_typed_pool.mu);
        return err;
    }
#elif defined(_WIN32)
    if (n_threads > 1 && rows >= 256 && (size_t)rows * (size_t)cols >= 65536u) {
        if (n_threads > VK_POOL_MAX_WORKERS) n_threads = VK_POOL_MAX_WORKERS;
        vk_typed_win_pool_ensure(n_threads);
        int nt = n_threads < g_vk_typed_win_pool.n_workers ? n_threads : g_vk_typed_win_pool.n_workers;
        AcquireSRWLockExclusive(&g_vk_typed_win_pool.mu);
        g_vk_typed_win_pool.raw = raw;
        g_vk_typed_win_pool.x = x;
        g_vk_typed_win_pool.out = out;
        g_vk_typed_win_pool.rows = rows;
        g_vk_typed_win_pool.cols = cols;
        g_vk_typed_win_pool.ggml_type = ggml_type;
        g_vk_typed_win_pool.err = 0;
        g_vk_typed_win_pool.n_active_threads = nt;
        g_vk_typed_win_pool.active_jobs = g_vk_typed_win_pool.n_workers;
        g_vk_typed_win_pool.generation++;
        WakeAllConditionVariable(&g_vk_typed_win_pool.cv_start);
        while (g_vk_typed_win_pool.active_jobs > 0) {
            SleepConditionVariableSRW(&g_vk_typed_win_pool.cv_done, &g_vk_typed_win_pool.mu, INFINITE, 0);
        }
        int err = g_vk_typed_win_pool.err;
        ReleaseSRWLockExclusive(&g_vk_typed_win_pool.mu);
        return err;
    }
#endif
    return vk_matvec_ggml_typed_slice(raw, x, out, 0, rows, cols, ggml_type);
}

/* Single-call C batched prefill: processes n_tokens embeddings [n_tokens * n_embd] in one C call */
VK_EXPORT int vk_real_model_prefill_tokens(
    float *xs,                          /* [n_tokens * n_embd] input embeddings */
    int n_tokens,
    int start_pos,
    int return_all_logits,
    int n_layer,
    const float *const *norm1_w,
    const uint8_t *const *wq_raw, const int *wq_type, const float *const *bq,
    const uint8_t *const *wk_raw, const int *wk_type, const float *const *bk,
    const uint8_t *const *wv_raw, const int *wv_type, const float *const *bv,
    const uint8_t *const *wo_raw, const int *wo_type, const float *const *bo,
    const float *const *q_norm_w, const float *const *k_norm_w,
    const float *const *norm2_w,
    const uint8_t *const *wg_raw, const int *wg_type,
    const uint8_t *const *wu_raw, const int *wu_type,
    const uint8_t *const *wd_raw, const int *wd_type,
    float *k_cache_all,
    float *v_cache_all,
    const float *final_norm_w,
    const uint8_t *lm_head_raw, int lm_head_type,
    float *logits_out,                  /* [vocab_size] if !return_all_logits else [n_tokens * vocab_size] */
    float *scratch,
    int vocab_size, int n_embd, int n_head, int n_kv_head, int ffn_dim,
    int max_ctx, float rms_eps, float rope_theta, float rope_scale, int rope_dim,
    int rope_neox, int sliding_window, int rms_plus_one, int use_geglu
) {
    if (!xs || !logits_out || n_tokens <= 0 || start_pos < 0 || start_pos + n_tokens > max_ctx) return -1;
    for (int t = 0; t < n_tokens; ++t) {
        float *x_cur = xs + (size_t)t * (size_t)n_embd;
        float *out_cur = return_all_logits ? (logits_out + (size_t)t * (size_t)vocab_size) : logits_out;
        int rc = vk_real_model_forward_token(
            x_cur, n_layer,
            norm1_w,
            wq_raw, wq_type, bq,
            wk_raw, wk_type, bk,
            wv_raw, wv_type, bv,
            wo_raw, wo_type, bo,
            q_norm_w, k_norm_w,
            norm2_w,
            wg_raw, wg_type,
            wu_raw, wu_type,
            wd_raw, wd_type,
            k_cache_all, v_cache_all,
            final_norm_w, lm_head_raw, lm_head_type,
            out_cur, scratch,
            vocab_size, n_embd, n_head, n_kv_head, ffn_dim,
            start_pos + t, max_ctx, rms_eps, rope_theta, rope_scale, rope_dim,
            rope_neox, sliding_window, rms_plus_one, use_geglu
        );
        if (rc != 0) return rc;
    }
    return 0;
}

/* Optional Q8-quantized KV cache single-token forward (cuts KV cache RAM by ~3.5x) */
VK_EXPORT int vk_real_model_forward_token_q8kv(
    float *x,
    int n_layer,
    const float *const *norm1_w,
    const uint8_t *const *wq_raw, const int *wq_type, const float *const *bq,
    const uint8_t *const *wk_raw, const int *wk_type, const float *const *bk,
    const uint8_t *const *wv_raw, const int *wv_type, const float *const *bv,
    const uint8_t *const *wo_raw, const int *wo_type, const float *const *bo,
    const float *const *q_norm_w, const float *const *k_norm_w,
    const float *const *norm2_w,
    const uint8_t *const *wg_raw, const int *wg_type,
    const uint8_t *const *wu_raw, const int *wu_type,
    const uint8_t *const *wd_raw, const int *wd_type,
    int8_t *k_cache_q8, float *k_scales,
    int8_t *v_cache_q8, float *v_scales,
    const float *final_norm_w,
    const uint8_t *lm_head_raw, int lm_head_type,
    float *logits_out,
    float *scratch,
    int vocab_size, int n_embd, int n_head, int n_kv_head, int ffn_dim,
    int pos, int max_ctx, float rms_eps, float rope_theta, float rope_scale, int rope_dim,
    int rope_neox, int sliding_window, int rms_plus_one, int use_geglu
) {
    if (!x || !lm_head_raw || !logits_out || !scratch || !k_cache_q8 || !v_cache_q8 || n_layer <= 0 || vocab_size <= 0 || pos < 0 || pos >= max_ctx) return -1;
    int head_dim = n_embd / n_head;
    int kv_dim = n_kv_head * head_dim;
    int group_size = n_head / n_kv_head;
    if (group_size < 1) group_size = 1;

    float *xn = scratch;
    float *q = xn + n_embd;
    float *attn_out = q + n_embd;
    float *o_out = attn_out + n_embd;
    float *k = o_out + n_embd;
    float *v = k + kv_dim;
    float *gate = v + kv_dim;
    float *up = gate + ffn_dim;
    float *scores = up + ffn_dim;

    int start_t = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    int attn_len = pos - start_t + 1;
    float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);
    size_t layer_kv_stride = (size_t)max_ctx * (size_t)kv_dim;
    size_t layer_sc_stride = (size_t)max_ctx * (size_t)n_kv_head;

    for (int l = 0; l < n_layer; ++l) {
        vk_rmsnorm_opt(x, norm1_w[l], xn, n_embd, rms_eps, rms_plus_one);
        if (vk_matvec_ggml_typed(wq_raw[l], xn, q, n_embd, n_embd, wq_type[l]) != 0 ||
            vk_matvec_ggml_typed(wk_raw[l], xn, k, kv_dim, n_embd, wk_type[l]) != 0 ||
            vk_matvec_ggml_typed(wv_raw[l], xn, v, kv_dim, n_embd, wv_type[l]) != 0) return -2;
        if (bq[l]) { for (int i = 0; i < n_embd; ++i) q[i] += bq[l][i]; }
        if (bk[l]) { for (int i = 0; i < kv_dim; ++i) k[i] += bk[l][i]; }
        if (bv[l]) { for (int i = 0; i < kv_dim; ++i) v[i] += bv[l][i]; }

        if (q_norm_w[l]) {
            for (int h = 0; h < n_head; ++h) {
                float *qh = q + (size_t)h * (size_t)head_dim;
                vk_rmsnorm_opt(qh, q_norm_w[l], qh, head_dim, rms_eps, rms_plus_one);
            }
        }
        if (k_norm_w[l]) {
            for (int h = 0; h < n_kv_head; ++h) {
                float *kh = k + (size_t)h * (size_t)head_dim;
                vk_rmsnorm_opt(kh, k_norm_w[l], kh, head_dim, rms_eps, rms_plus_one);
            }
        }
        vk_apply_rope_vec(q, n_head, head_dim, rope_dim, pos, rope_theta, rope_scale, rope_neox);
        vk_apply_rope_vec(k, n_kv_head, head_dim, rope_dim, pos, rope_theta, rope_scale, rope_neox);

        /* Quantize K and V per kv_head to int8 + scale */
        int8_t *kc_layer = k_cache_q8 + (size_t)l * layer_kv_stride;
        int8_t *vc_layer = v_cache_q8 + (size_t)l * layer_kv_stride;
        float *ks_layer = k_scales + (size_t)l * layer_sc_stride;
        float *vs_layer = v_scales + (size_t)l * layer_sc_stride;
        for (int kh_i = 0; kh_i < n_kv_head; ++kh_i) {
            const float *kh = k + (size_t)kh_i * (size_t)head_dim;
            const float *vh = v + (size_t)kh_i * (size_t)head_dim;
            float kmax = 1e-8f, vmax = 1e-8f;
            for (int d = 0; d < head_dim; ++d) {
                float ak = fabsf(kh[d]); if (ak > kmax) kmax = ak;
                float av = fabsf(vh[d]); if (av > vmax) vmax = av;
            }
            float ks = kmax / 127.0f, vs = vmax / 127.0f;
            ks_layer[(size_t)pos * (size_t)n_kv_head + (size_t)kh_i] = ks;
            vs_layer[(size_t)pos * (size_t)n_kv_head + (size_t)kh_i] = vs;
            float iks = 127.0f / kmax, ivs = 127.0f / vmax;
            int8_t *kd = kc_layer + (size_t)pos * (size_t)kv_dim + (size_t)kh_i * (size_t)head_dim;
            int8_t *vd = vc_layer + (size_t)pos * (size_t)kv_dim + (size_t)kh_i * (size_t)head_dim;
            for (int d = 0; d < head_dim; ++d) {
                int qk = (int)lrintf(kh[d] * iks); if (qk > 127) qk = 127; if (qk < -127) qk = -127;
                int qv = (int)lrintf(vh[d] * ivs); if (qv > 127) qv = 127; if (qv < -127) qv = -127;
                kd[d] = (int8_t)qk;
                vd[d] = (int8_t)qv;
            }
        }

        for (int h = 0; h < n_head; ++h) {
            int kvh = h / group_size;
            if (kvh >= n_kv_head) kvh = n_kv_head - 1;
            const float *qh = q + (size_t)h * (size_t)head_dim;
            float max_s = -1e30f;
            for (int t = start_t; t <= pos; ++t) {
                const int8_t *kt = kc_layer + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
                float ks = ks_layer[(size_t)t * (size_t)n_kv_head + (size_t)kvh];
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qh[d] * (float)kt[d];
                float sc = dot * ks * inv_sqrt_hd;
                scores[t - start_t] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            for (int i = 0; i < attn_len; ++i) { float e = expf(scores[i] - max_s); scores[i] = e; sum_e += e; }
            float inv_e = 1.0f / (sum_e + 1e-12f);
            float *ah = attn_out + (size_t)h * (size_t)head_dim;
            memset(ah, 0, sizeof(float) * (size_t)head_dim);
            for (int i = 0; i < attn_len; ++i) {
                int t = start_t + i;
                float w = scores[i] * inv_e * vs_layer[(size_t)t * (size_t)n_kv_head + (size_t)kvh];
                const int8_t *vt = vc_layer + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
                for (int d = 0; d < head_dim; ++d) ah[d] += w * (float)vt[d];
            }
        }

        if (vk_matvec_ggml_typed(wo_raw[l], attn_out, o_out, n_embd, n_embd, wo_type[l]) != 0) return -3;
        if (bo[l]) { for (int i = 0; i < n_embd; ++i) o_out[i] += bo[l][i]; }
        for (int i = 0; i < n_embd; ++i) x[i] += o_out[i];

        vk_rmsnorm_opt(x, norm2_w[l], xn, n_embd, rms_eps, rms_plus_one);
        if (vk_matvec_ggml_typed(wg_raw[l], xn, gate, ffn_dim, n_embd, wg_type[l]) != 0 ||
            vk_matvec_ggml_typed(wu_raw[l], xn, up, ffn_dim, n_embd, wu_type[l]) != 0) return -4;
        if (use_geglu) {
            const float k_c = 0.7978845608f;
            for (int i = 0; i < ffn_dim; ++i) {
                float g = gate[i];
                float gelu = 0.5f * g * (1.0f + tanhf(k_c * (g + 0.044715f * g * g * g)));
                gate[i] = gelu * up[i];
            }
        } else {
            vk_fused_swiglu_f32(gate, up, gate, ffn_dim);
        }
        if (vk_matvec_ggml_typed(wd_raw[l], gate, o_out, n_embd, ffn_dim, wd_type[l]) != 0) return -5;
        for (int i = 0; i < n_embd; ++i) x[i] += o_out[i];
    }
    vk_rmsnorm_opt(x, final_norm_w, xn, n_embd, rms_eps, rms_plus_one);
    if (vk_matvec_ggml_typed(lm_head_raw, xn, logits_out, vocab_size, n_embd, lm_head_type) != 0) return -6;
    return 0;
}
