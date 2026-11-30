# Veltn-Core v1.0.1 Agent & RAG Evaluation Report

- **Tasks**: `24/24` passed (`100.0%`)
- **CI Regression Gate**: fails if pass rate `< 95%`

| Task ID | Category | Result | Detail |
|---|---|---|---|
| `math_arith` | `agent_math` | **PASS** | `MathSolution(ok=True, problem_type='algebra', result_text='E` |
| `math_linear` | `agent_math` | **PASS** | `MathSolution(ok=True, problem_type='algebra', result_text='E` |
| `math_deriv` | `agent_math` | **PASS** | `MathSolution(ok=True, problem_type='differentiation', result` |
| `math_integral` | `agent_math` | **PASS** | `MathSolution(ok=True, problem_type='definite_integration', r` |
| `math_sqrt` | `agent_math` | **PASS** | `MathSolution(ok=True, problem_type='algebra', result_text='E` |
| `math_pow` | `agent_math` | **PASS** | `MathSolution(ok=True, problem_type='algebra', result_text='E` |
| `rag_en` | `multilingual_rag` | **PASS** | `[en_guide.md › Kernel]` |
| `rag_fa` | `multilingual_rag` | **PASS** | `[fa_guide.md › کرنل]` |
| `rag_ar` | `multilingual_rag` | **PASS** | `[ar_guide.md › المحرك]` |
| `rag_he` | `multilingual_rag` | **PASS** | `[he_guide.md › מנוע]` |
| `rag_zh` | `multilingual_rag` | **PASS** | `[zh_guide.md › 推理引擎]` |
| `rag_ja` | `multilingual_rag` | **PASS** | `[ja_guide.md › 推論エンジン]` |
| `rag_th` | `multilingual_rag` | **PASS** | `[th_guide.md › ระบบค้นหา]` |
| `rag_ru` | `multilingual_rag` | **PASS** | `[ru_guide.md › Движок]` |
| `locale_fallback_fr_ca` | `i18n` | **PASS** | `fr-CA->fr->en` |
| `locale_rtl_he` | `i18n` | **PASS** | `he=rtl` |
| `locale_rtl_dv` | `i18n` | **PASS** | `dv=rtl` |
| `lid_turkish` | `lid` | **PASS** | `tr` |
| `lid_korean` | `lid` | **PASS** | `ko` |
| `norm_hindi_digits` | `normalizer` | **PASS** | `123.` |
| `vk_tokenizer_rt` | `vk_kernel` | **PASS** | `lossless` |
| `vk_qwen2_gen` | `vk_kernel` | **PASS** | `2255.4 tok/s` |
| `hw_autotune` | `runtime` | **PASS** | `threads=2,ctx=4096` |
| `vk_selector_safety` | `vk_kernel` | **PASS** | `blocks_unverified` |
