# Veltn Kernel (VK) Real-Model Parity & Feature Report (v1.1.0)

- **Generated:** 2026-11-30 04:39:17 UTC
- **Host:** `Linux-6.12.105+-x86_64-with-glibc2.36 (x86_64)`
- **Commit / Source Hash:** `src-sha256:8061df137b1b`
- **llama.cpp Runtime Detected:** `llama-server=not installed`, `llama-cpp-python=False`
- **VK Status:** **Experimental** — a `(model, quant)` pair is marked `VK-verified: true` **only** when a real-GGUF comparison against `llama.cpp` runs and passes on real weights. Synthetic micro-model tests do **not** grant `VK-verified`.

## 1. Real GGUF Model Parity & Speed vs `llama.cpp`

| Model | Quant | Max Abs Logit Diff | Top-1 | Top-5 | PPL (VK / llama.cpp) | Decode tok/s (VK / llama.cpp) | VK-Verified | Status |
|---|---|---:|---:|---:|---:|---:|---|---|
| `Qwen2.5-0.5B-Instruct` | `Q8_0` | not measured | not measured | not measured | not measured / not measured | not measured / not measured | NO (unverified) | could not run: offline / no real GGUF & llama.cpp not installed on host |
| `Qwen2.5-0.5B-Instruct` | `Q4_K_M` | not measured | not measured | not measured | not measured / not measured | not measured / not measured | NO (unverified) | could not run: offline / no real GGUF & llama.cpp not installed on host |
| `Llama-3.2-1B-Instruct` | `Q4_K_M` | not measured | not measured | not measured | not measured / not measured | not measured / not measured | NO (unverified) | could not run: offline / no real GGUF & llama.cpp not installed on host |

## 2. Multilingual Tokenizer Roundtrip (BPE, Unigram & Byte Fallback)

- **Languages / Scripts Tested:** 12 (`en`, `fa`, `ar`, `zh`, `ja`, `ko`, `hi`, `th`, `ru`, `he`, `ur`, Emoji/UTF-8 bytes)
- **BPE Lossless Roundtrip:** `12/12`
- **Unigram/SentencePiece Lossless Roundtrip:** `12/12`

## 3. Measured VK Feature Benchmarks (Host CPU)

| Feature | Measured Value |
|---|---:|
| Full C Transformer Layer (128d, 1 call, zero Python round-trips) | `0.0278 ms / token` |
| Radix Prefix Cache (48-token shared agent prompt: cold -> warm) | `27.011 ms -> 5.394 ms` (`5.01x` faster, `48` cached tokens) |
| Prompt-Lookup Speculative Decode (8 tokens) | `8.653 ms` |
| JSON / Grammar-Constrained Sampling (6 tokens) | `3.398 ms` (`100% valid=True`) |
| 1-Token Cancellation Latency | `0.02 ms` (`cancelled=True`) |

## 4. How to Run Real-GGUF Parity on a Connected Host
```bash
python3 scripts/vk_real_model_bench.py --download
# or with local GGUF files:
python3 scripts/vk_real_model_bench.py --gguf /path/to/qwen2.5-0.5b-instruct-q8_0.gguf
```
