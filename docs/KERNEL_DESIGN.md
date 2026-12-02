# Veltn Kernel (VK) Design

- **Untrusted Input Safety**: `native/veltn_vk_gguf.c` enforces bounds checks, recursion depth caps (`<= 8`), and overflow-safe `size_t` arithmetic on all GGUF v2/v3 buffers, verified with ASan/UBSan fuzzing (`native/fuzz_gguf_tokenizer.c`).
- **Supported Families**: `llama`, `qwen2`, `gemma`, `mistral`, `phi3` with GQA/MQA, RoPE, SwiGLU/GeGLU, sliding window, and paged Q8 KV cache.
- **Parity & Auto-Selection Gate**: `core/vk_parity.py` verifies logit parity (`docs/VK_PARITY_REPORT.md`). `core/vk_selector.py` selects VK only when parity is verified AND throughput is at least 5% faster than `llama.cpp`.
