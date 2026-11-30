/* ASan/UBSan Fuzz Harness for Veltn Kernel Bounds-Checked GGUF Parser (/native/fuzz_gguf_tokenizer.c) */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "veltn_vk_gguf.c"

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

int main(void) {
    VkGgufHeader hdr;
    /* 1. Empty & tiny truncated buffers */
    uint8_t tiny[8] = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
    if (vk_gguf_parse_buffer(tiny, 8, &hdr) == 0) return 1;
    if (vk_gguf_parse_buffer(tiny, 0, &hdr) == 0) return 2;

    /* 2. Malicious overflow tensor_count & kv_count */
    uint8_t bad_counts[24] = {
        'G','G','U','F', 3,0,0,0,
        0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
        0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF
    };
    if (vk_gguf_parse_buffer(bad_counts, sizeof(bad_counts), &hdr) == 0) return 3;

    /* 3. Valid minimal GGUF v3 header with 1 KV ("general.architecture" = "llama") and 0 tensors */
    uint8_t valid[128];
    memset(valid, 0, sizeof(valid));
    size_t p = 0;
    memcpy(valid + p, "GGUF", 4); p += 4;
    valid[p] = 3; p += 4; /* version = 3 */
    p += 8; /* tensor_count = 0 */
    valid[p] = 1; p += 8; /* kv_count = 1 */
    const char *k = "general.architecture";
    valid[p] = (uint8_t)strlen(k); p += 8;
    memcpy(valid + p, k, strlen(k)); p += strlen(k);
    valid[p] = 8; p += 4; /* STRING */
    const char *v = "llama";
    valid[p] = (uint8_t)strlen(v); p += 8;
    memcpy(valid + p, v, strlen(v)); p += strlen(v);

    if (vk_gguf_parse_buffer(valid, p, &hdr) != 0) return 4;
    if (strcmp(hdr.arch, "llama") != 0) return 5;

    /* 4. 1000 randomized + mutated GGUF fuzz iterations under ASan/UBSan */
    uint64_t rng = 0xDEADBEEFCAFEBABEull;
    uint8_t buf[512];
    for (int iter = 0; iter < 1000; ++iter) {
        size_t sz = (size_t)(xorshift64(&rng) % sizeof(buf));
        for (size_t i = 0; i < sz; ++i) buf[i] = (uint8_t)(xorshift64(&rng) & 0xFF);
        if (sz >= 4 && (iter % 2 == 0)) memcpy(buf, "GGUF", 4);
        if (sz >= 8 && (iter % 4 == 0)) { buf[4] = 3; buf[5] = buf[6] = buf[7] = 0; }
        (void)vk_gguf_parse_buffer(buf, sz, &hdr);
    }

    printf("FUZZ_OK: 1000 iterations + edge cases passed with 0 crashes/UB.\n");
    return 0;
}
