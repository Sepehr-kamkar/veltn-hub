# Veltn Kernel (VK) Real-Model Parity & Feature Report (v1.1.3)

- **Generated:** 2026-12-07 14:58:56 UTC
- **Host:** `Linux-7.0.0-1018-aws-x86_64-with-glibc2.43 (x86_64)`
- **Commit / Source Hash:** `git:2b7d907`
- **llama.cpp Runtime Detected:** `llama-server=not installed`, `llama-cpp-python=True`
- **VK Status:** **Experimental** — a `(model, quant)` pair is marked `VK-verified: true` **only** when a real-GGUF comparison against `llama.cpp` runs and passes on real weights. Synthetic micro-model tests do **not** grant `VK-verified`.

## 1. Real GGUF Model Parity & Speed vs `llama.cpp`

| Model | Quant | Max Abs Logit Diff | Top-1 | Top-5 | PPL (VK / llama.cpp) | Decode tok/s (VK / llama.cpp) | VK-Verified | Status |
|---|---|---:|---:|---:|---:|---:|---|---|
| `qwen2.5-0.5b-instruct-q8_0` | `qwen2` | 17.21181 | 0.8824 | 0.9412 | 35.2763 / 23.2326 | 19.84 / 48.89 | NO (unverified) | measured |
| `qwen2.5-0.5b-instruct-q4_k_m` | `qwen2` | 16.06541 | 0.8824 | 0.9412 | 40.7802 / 25.846 | 10.82 / 35.61 | NO (unverified) | measured |
| `Llama-3.2-1B-Instruct-Q4_K_M` | `llama` | 1.68224 | 0.9286 | 1.0 | 34.8191 / 37.8264 | 8.35 / 21.39 | NO (unverified) | measured |

## 2. Multilingual Tokenizer Roundtrip (BPE, Unigram & Byte Fallback)

- **Languages / Scripts Tested:** 12 (`en`, `fa`, `ar`, `zh`, `ja`, `ko`, `hi`, `th`, `ru`, `he`, `ur`, Emoji/UTF-8 bytes)
- **BPE Lossless Roundtrip:** `12/12`
- **Unigram/SentencePiece Lossless Roundtrip:** `12/12`

## 3. Measured VK Feature Benchmarks (Host CPU)

| Feature | Measured Value |
|---|---:|
| Full C Transformer Layer (128d, 1 call, zero Python round-trips) | `0.0288 ms / token` |
| Radix Prefix Cache (48-token shared agent prompt: cold -> warm) | `0.689 ms -> 2.451 ms` (`0.28x` faster, `48` cached tokens) |
| Prompt-Lookup Speculative Decode (8 tokens) | `0.224 ms` |
| JSON / Grammar-Constrained Sampling (6 tokens) | `0.278 ms` (`100% valid=True`) |
| 1-Token Cancellation Latency | `0.018 ms` (`cancelled=True`) |

## 4. How to Run Real-GGUF Parity on a Connected Host
```bash
python3 scripts/vk_real_model_bench.py --download
# or with local GGUF files:
python3 scripts/vk_real_model_bench.py --gguf /path/to/qwen2.5-0.5b-instruct-q8_0.gguf
```
