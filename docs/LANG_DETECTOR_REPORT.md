# Veltn-Core Language Identification Report (v1.1.0)

- **Generated:** 2026-11-29 23:25:08 UTC
- **Host:** `Linux-6.12.105+-x86_64-with-glibc2.36 (x86_64)`
- **Commit / Source Hash:** `src-sha256:3bd8fd1e7298`
- **Status:** `not evaluated: no real corpus`

## Evaluation Status

**not evaluated: no real corpus** — No downloaded Tatoeba or FLORES-200 corpus was found under `benchmarks/multilingual/real_corpus/` on this offline host.
Per v1.0.4 integrity policy, synthetic sentence variations or tag-prefixed seed duplicates are strictly forbidden and are never substituted for a real held-out corpus.

### How to Run Real-Corpus Evaluation on a Connected Host
```bash
# Place Tatoeba / FLORES-200 held-out JSONL at benchmarks/multilingual/real_corpus/heldout_test.jsonl
# (format per line: {"id": "...", "lang": "fa", "text": "...", "split": "test"})
python3 benchmarks/multilingual/eval_lid_100plus.py --corpus-jsonl benchmarks/multilingual/real_corpus/heldout_test.jsonl
```

