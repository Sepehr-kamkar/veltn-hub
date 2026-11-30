# Veltn-Core Language Identification Report (v1.1.0)

- **Generated:** 2026-11-30 16:32:44 UTC
- **Host:** `Linux-7.0.0-1020-azure-x86_64-with-glibc2.43 (x86_64)`
- **Commit / Source Hash:** `git:73eff0d`
- **Status:** `evaluated`

- **Languages Evaluated:** `109`
- **Held-Out Real Sentences:** `21800` (Unique: `21798`, `100.0%`)
- **Overall Accuracy:** `21273/21800` (**97.58%** — threshold `>= 95%`)
- **Short-Text Accuracy (5–20 chars):** `100.00%` (16 samples)

## 1. Accuracy by Script Family (Threshold `>= 90%`)

| Script Family | Correct / Total | Accuracy | Pass (`>=90%`) |
|---|---:|---:|---|
| CJK | 598 / 600 | 99.67% | PASS |
| Cyrillic | 2190 / 2200 | 99.55% | PASS |
| Indic | 2799 / 2800 | 99.96% | PASS |
| Latin | 11887 / 12400 | 95.86% | PASS |
| Other Scripts | 1999 / 2000 | 99.95% | PASS |
| RTL (Arab/Hebr/Thaa/Syrc) | 1800 / 1800 | 100.00% | PASS |

## 2. Confusion Matrix

| Expected | Predicted | Count |
|---|---|---:|
| `bs` | `hr` | 116 |
| `ms` | `id` | 100 |
| `zu` | `xh` | 60 |
| `hr` | `bs` | 60 |
| `id` | `ms` | 34 |
| `da` | `no` | 26 |
| `xh` | `zu` | 15 |
| `gl` | `pt` | 9 |
| `no` | `da` | 8 |
| `sk` | `cs` | 8 |
| `az` | `tr` | 5 |
| `tl` | `ceb` | 4 |
| `nl` | `af` | 3 |
| `jv` | `su` | 3 |
| `es` | `gl` | 3 |
| `mk` | `bg` | 3 |
| `de` | `af` | 3 |
| `sv` | `no` | 2 |
| `sl` | `hr` | 2 |
| `bg` | `ru` | 2 |
| `no` | `sv` | 2 |
| `mi` | `en` | 2 |
| `pt` | `gl` | 2 |
| `ny` | `sw` | 2 |
| `gl` | `es` | 1 |
| `gl` | `en` | 1 |
| `sv` | `da` | 1 |
| `ko` | `cs` | 1 |
| `da` | `sv` | 1 |
| `et` | `jv` | 1 |
| `rw` | `ha` | 1 |
| `ms` | `jv` | 1 |
| `ms` | `su` | 1 |
| `id` | `jv` | 1 |
| `id` | `su` | 1 |
| `st` | `en` | 1 |
| `gn` | `pt` | 1 |
| `gn` | `gl` | 1 |
| `qu` | `pt` | 1 |
| `sl` | `bs` | 1 |
