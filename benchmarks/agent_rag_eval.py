"""Veltn-Core 24-Task Agent & Multilingual RAG Evaluation Suite (/benchmarks/agent_rag_eval.py).

Designed to run in CI (including nightly) and fail on regression (< 95% pass rate).
Writes reproducible results to docs/AGENT_RAG_EVAL.md.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.model_fit import auto_tune_runtime_params  # noqa: E402
from core.multilingual import detect_language  # noqa: E402
from core.rag_multilingual import MultilingualHybridRAG  # noqa: E402
from core.text_normalizers import normalize_text  # noqa: E402
from core.veltn_i18n import get_i18n_bundle  # noqa: E402
from core.veltn_vk_engine import VKModelConfig, VKTransformerEngine  # noqa: E402
from core.vk_selector import VKBackendSelector  # noqa: E402
from core.vk_tokenizer import VKTokenizer  # noqa: E402
from core.version import VERSION  # noqa: E402
from engine.math_engine import MathEngine  # noqa: E402


def run_eval() -> dict[str, Any]:
    tasks: list[tuple[str, str, bool, str]] = []

    # 1-6: Agent Math & Symbolic Reasoning
    me = MathEngine()
    math_cases = [
        ("math_arith", "Solve x - 125*8 - 42 = 0", "1042"),
        ("math_linear", "Solve 2*x + 6 = 14", "4"),
        ("math_deriv", "Differentiate x**3", "3*x**2"),
        ("math_integral", "Integrate x**2 from 0 to 2", "8/3"),
        ("math_sqrt", "Solve x**2 - 144 = 0", "12"),
        ("math_pow", "Solve x - 2**10 = 0", "1024"),
    ]
    for tid, prompt, expect in math_cases:
        try:
            res = me.solve(prompt)
            txt = str(getattr(res, "answer", "") or getattr(res, "summary", "") or res)
            ok = expect in txt
            tasks.append((tid, "agent_math", ok, txt[:60]))
        except Exception as exc:
            tasks.append((tid, "agent_math", False, str(exc)[:60]))

    # 7-14: Multilingual Hybrid RAG + Citations (8 languages incl. spaceless zh, ja, th & RTL fa, ar, he)
    rag = MultilingualHybridRAG()
    corpus = [
        ("en", "en_guide.md", "# Kernel\nVeltn Kernel uses AVX2 Q8_0 quantization and paged KV cache."),
        ("fa", "fa_guide.md", "# کرنل\nموتور ولتن از کش صفحه‌بندی‌شده و کوانتیزاسیون هشت‌بیتی استفاده می‌کند."),
        ("ar", "ar_guide.md", "# المحرك\nيدعم المحرك المحلي التخزين المؤقت والبحث الهجين بسرعة عالية."),
        ("he", "he_guide.md", "# מנוע\nהמנוע המקומי תומך בחיפוש היברידי וזיכרון מהיר."),
        ("zh", "zh_guide.md", "# 推理引擎\n本地推理引擎支持量化加速和前缀缓存技术。"),
        ("ja", "ja_guide.md", "# 推論エンジン\nローカル推論エンジンはページ化キャッシュで高速化します。"),
        ("th", "th_guide.md", "# ระบบค้นหา\nระบบประมวลผลภาษาไทยรองรับการค้นหาแบบออฟไลน์"),
        ("ru", "ru_guide.md", "# Движок\nЛокальный движок поддерживает гибридный поиск и квантизацию."),
    ]
    for _, src, doc in corpus:
        rag.add_document(doc, source=src)

    rag_queries = [
        ("rag_en", "AVX2 Q8_0 paged KV cache", "en_guide.md"),
        ("rag_fa", "کوانتیزاسیون هشت‌بیتی کش", "fa_guide.md"),
        ("rag_ar", "التخزين المؤقت البحث الهجين", "ar_guide.md"),
        ("rag_he", "חיפוש היברידי וזיכרון", "he_guide.md"),
        ("rag_zh", "量化加速前缀缓存", "zh_guide.md"),
        ("rag_ja", "ページ化キャッシュ", "ja_guide.md"),
        ("rag_th", "ประมวลผลภาษาไทยออฟไลน์", "th_guide.md"),
        ("rag_ru", "гибридный поиск квантизацию", "ru_guide.md"),
    ]
    for tid, q, expected_src in rag_queries:
        hits = rag.search(q, top_k=1)
        ok = bool(hits and hits[0]["source"] == expected_src and hits[0].get("citation"))
        tasks.append((tid, "multilingual_rag", ok, hits[0]["citation"] if hits else "no_hit"))

    # 15-24: Platform & Kernel Agent Capabilities (10 tasks)
    tasks.append(("locale_fallback_fr_ca", "i18n", get_i18n_bundle("fr-CA")["fallback_chain"] == ["fr-CA", "fr", "en"], "fr-CA->fr->en"))
    tasks.append(("locale_rtl_he", "i18n", get_i18n_bundle("he")["dir"] == "rtl", "he=rtl"))
    tasks.append(("locale_rtl_dv", "i18n", get_i18n_bundle("dv")["dir"] == "rtl", "dv=rtl"))
    tasks.append(("lid_turkish", "lid", detect_language("Merhaba, bu sistem çok hızlı çalışıyor.").code == "tr", "tr"))
    tasks.append(("lid_korean", "lid", detect_language("안녕하세요, 로컬 모델 추론 테스트입니다.").code == "ko", "ko"))
    tasks.append(("norm_hindi_digits", "normalizer", normalize_text("१२३।", "hi") == "123.", "123."))
    tok = VKTokenizer.train_bpe(["Veltn سلام 你好"], num_merges=8)
    tasks.append(("vk_tokenizer_rt", "vk_kernel", tok.decode(tok.encode("Veltn سلام 你好")) == "Veltn سلام 你好", "lossless"))
    eng = VKTransformerEngine(VKModelConfig(arch="qwen2", quant="q8_0"))
    gen = eng.generate([1, 2, 3], max_new_tokens=4, return_logprobs=True)
    tasks.append(("vk_qwen2_gen", "vk_kernel", len(gen["tokens"]) == 4 and len(gen["logprobs"]) == 4, f"{gen['decode_tok_s']} tok/s"))
    tuned = auto_tune_runtime_params(model_size_gb=4.5)
    tasks.append(("hw_autotune", "runtime", tuned["threads"] >= 1 and tuned["ctx_len"] >= 2048, f"threads={tuned['threads']},ctx={tuned['ctx_len']}"))
    with tempfile.TemporaryDirectory() as td:
        sel = VKBackendSelector(Path(td))
        r = sel.select_backend("m", vk_verified=False, vk_tok_s=999.0, llamacpp_tok_s=10.0)
        tasks.append(("vk_selector_safety", "vk_kernel", r["chosen_backend"] == "llama.cpp", "blocks_unverified"))

    passed = sum(1 for _, _, ok, _ in tasks if ok)
    rate = round(100.0 * passed / len(tasks), 2)
    return {
        "version": VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total": len(tasks),
        "passed": passed,
        "pass_rate_pct": rate,
        "tasks": [{"id": t[0], "category": t[1], "ok": t[2], "detail": t[3]} for t in tasks],
    }


def write_report(res: dict[str, Any]) -> None:
    lines = [
        f"# Veltn-Core v{res['version']} Agent & RAG Evaluation Report",
        "",
        f"- **Tasks**: `{res['passed']}/{res['total']}` passed (`{res['pass_rate_pct']}%`)",
        f"- **CI Regression Gate**: fails if pass rate `< 95%`",
        "",
        "| Task ID | Category | Result | Detail |",
        "|---|---|---|---|",
    ]
    for t in res["tasks"]:
        lines.append(f"| `{t['id']}` | `{t['category']}` | **{'PASS' if t['ok'] else 'FAIL'}** | `{t['detail']}` |")
    lines.append("")
    (ROOT / "docs" / "AGENT_RAG_EVAL.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    res = run_eval()
    write_report(res)
    print(f"Agent & RAG Eval: {res['passed']}/{res['total']} ({res['pass_rate_pct']}%)")
    return 0 if res["pass_rate_pct"] >= 95.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
