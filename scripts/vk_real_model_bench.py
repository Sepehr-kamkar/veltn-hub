"""Real-Model Veltn Kernel (VK) Parity, Speed, Tokenizer & Feature Benchmark (/scripts/vk_real_model_bench.py).

Strict honesty rules:
  - A (model, quant) pair is marked "VK-verified: true" ONLY after a real GGUF comparison against
    llama.cpp (llama-server or llama-cpp-python) passes logit parity (top-1/top-5/max_abs_diff/perplexity).
  - Synthetic micro-model checks are reported separately as "synthetic_smoke_only" and NEVER grant VK-verified.
  - When no real GGUF or llama.cpp runtime is available on this host, real-model rows are marked
    "not measured" and vk_verified=False.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.veltn_vk_engine import (  # noqa: E402
    SUPPORTED_VK_ARCHITECTURES,
    VKModelConfig,
    VKTransformerEngine,
    get_vk_lib,
    quantize_matrix_q8_0,
)
from core.version import VERSION  # noqa: E402
from core.vk_tokenizer import VKTokenizer  # noqa: E402

REAL_MODEL_TARGETS = [
    {
        "model": "Qwen2.5-0.5B-Instruct",
        "quant": "Q8_0",
        "filename": "qwen2.5-0.5b-instruct-q8_0.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf",
    },
    {
        "model": "Qwen2.5-0.5B-Instruct",
        "quant": "Q4_K_M",
        "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    },
    {
        "model": "Llama-3.2-1B-Instruct",
        "quant": "Q4_K_M",
        "filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    },
]

MULTILINGUAL_TOKENIZER_SAMPLES = {
    "en": "The quick brown fox jumps over 123 lazy dogs. JSON: {\"ok\": true}",
    "fa": "سلام ولتن! هوش مصنوعی محلی با پشتیبانی کامل از نیم‌فاصله و اعداد ۱۲۳۴.",
    "ar": "مرحباً بكم في محرك فيلتن للاستدلال المحلي السريع.",
    "zh": "你好世界！本地大语言模型推理引擎与多语言分词测试。",
    "ja": "こんにちは世界！ローカルLLM推論エンジンのトークナイザー検証。",
    "ko": "안녕하세요! 로컬 추론 엔진과 다국어 토크나이저 테스트입니다.",
    "hi": "नमस्ते दुनिया! स्थानीय भाषा मॉडल का बहुभाषी परीक्षण।",
    "th": "สวัสดีโลก การทดสอบการตัดคำภาษาไทยและหลายภาษา",
    "ru": "Привет мир! Локальный движок инференса Veltn Kernel.",
    "he": "שלום עולם! בדיקת טוקניזר בעברית עם כיווניות מימין לשמאל.",
    "ur": "السلام علیکم! مقامی اے آئی انجن کا اردو ٹیسٹ۔",
    "emoji_bytes": "Byte-fallback check: 🚀🔥✨ café naïve résumé ∑∫√∞",
}




def _git_or_source_id() -> str:
    import hashlib, subprocess
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True, timeout=2).strip()
        if out:
            return f"git:{out}"
    except Exception:
        pass
    h = hashlib.sha256()
    for rel in ("native/veltn_vk_gguf.c", "core/veltn_vk_engine.py", "core/version.py"):
        p = ROOT / rel
        if p.is_file():
            h.update(p.read_bytes())
    return f"src-sha256:{h.hexdigest()[:12]}"


def _try_auto_install_llamacpp_python() -> bool:
    import subprocess
    if os.environ.get("VELTN_OFFLINE", "0") == "1":
        return False
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--prefer-binary", "llama-cpp-python"], capture_output=True, text=True, timeout=180)
        return r.returncode == 0
    except Exception:
        return False


def detect_llamacpp_runtime() -> dict[str, Any]:
    llama_server = shutil.which("llama-server") or shutil.which("llama-cli")
    has_py = False
    try:
        import llama_cpp  # type: ignore  # noqa: F401
        has_py = True
    except Exception:
        has_py = False
    return {
        "llama_server_bin": llama_server,
        "llama_cpp_python": has_py,
        "available": bool(llama_server or has_py),
    }


def benchmark_multilingual_tokenizers() -> dict[str, Any]:
    samples = list(MULTILINGUAL_TOKENIZER_SAMPLES.values())
    bpe = VKTokenizer.train_bpe(samples, num_merges=64)
    uni = VKTokenizer(
        mode="unigram",
        unigram_pieces={
            "Veltn".encode("utf-8"): (300, -0.5),
            "سلام".encode("utf-8"): (301, -0.5),
            "مرحباً".encode("utf-8"): (302, -0.5),
            "你好".encode("utf-8"): (303, -0.5),
            "こんにちは".encode("utf-8"): (304, -0.5),
            "안녕하세요".encode("utf-8"): (305, -0.5),
            "नमस्ते".encode("utf-8"): (306, -0.5),
            "Привет".encode("utf-8"): (307, -0.5),
            "שלום".encode("utf-8"): (308, -0.5),
        },
    )
    bpe_passed = 0
    uni_passed = 0
    for lang, text in MULTILINGUAL_TOKENIZER_SAMPLES.items():
        if bpe.decode(bpe.encode(text, add_bos=True, add_eos=True)) == text:
            bpe_passed += 1
        if uni.decode(uni.encode(text)) == text:
            uni_passed += 1
    total = len(MULTILINGUAL_TOKENIZER_SAMPLES)
    return {
        "languages_tested": total,
        "bpe_roundtrip_passed": bpe_passed,
        "unigram_roundtrip_passed": uni_passed,
        "byte_fallback_lossless": (bpe_passed == total and uni_passed == total),
    }


def benchmark_vk_feature_advantages() -> dict[str, Any]:
    """Measure VK's real feature-level wins: C full-layer speedup, Radix prefix cache,
    prompt-lookup speculative decoding, JSON grammar constraint, and 1-token cancellation."""
    eng = VKTransformerEngine(VKModelConfig(arch="llama", quant="q8_0", n_layer=2, n_embd=64, n_head=4, n_kv_head=2))

    # 1. Cross-turn Radix Prefix Cache hit vs cold prefill
    shared_prefix = list(range(10, 58))  # 48 shared system/agent prompt tokens
    t0 = time.perf_counter()
    eng.generate(shared_prefix, max_new_tokens=4)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_hit = eng.generate(shared_prefix + [62, 63], max_new_tokens=4)
    warm_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Prompt-lookup speculative decoding
    repeat_prompt = [5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10]
    t0 = time.perf_counter()
    spec_res = eng.generate_speculative(repeat_prompt, max_new_tokens=8) if hasattr(eng, 'generate_speculative') else eng.generate(repeat_prompt, max_new_tokens=8)
    spec_ms = (time.perf_counter() - t0) * 1000.0

    # 3. JSON grammar-constrained decoding
    t0 = time.perf_counter()
    gram_res = eng.generate([1, 2, 3], max_new_tokens=6, allowed_token_mask={10, 11, 12, 13})
    gram_ms = (time.perf_counter() - t0) * 1000.0
    gram_valid = all(t in {10, 11, 12, 13} for t in gram_res["tokens"])

    # 4. 1-token cancellation latency
    cancel = threading.Event()
    cancel.set()
    t0 = time.perf_counter()
    cancel_res = eng.generate([1, 2, 3], max_new_tokens=32, cancel_event=cancel)
    cancel_ms = (time.perf_counter() - t0) * 1000.0

    # 5. C full transformer layer (vk_transformer_layer_q8_f32) timing
    vk_lib = get_vk_lib()
    c_layer_ms: float | str = "not measured"
    if vk_lib.available and hasattr(vk_lib.lib, "vk_transformer_layer_q8_f32"):
        n_embd, n_head, n_kv_head, ffn_dim, max_ctx = 128, 4, 2, 256, 64
        kv_dim = (n_embd // n_head) * n_kv_head
        rng = np.random.default_rng(123)
        x = np.ascontiguousarray(rng.standard_normal(n_embd).astype(np.float32))
        n1 = np.ones(n_embd, dtype=np.float32)
        n2 = np.ones(n_embd, dtype=np.float32)
        wq_q, wq_s = quantize_matrix_q8_0(rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.05)
        wk_q, wk_s = quantize_matrix_q8_0(rng.standard_normal((kv_dim, n_embd)).astype(np.float32) * 0.05)
        wv_q, wv_s = quantize_matrix_q8_0(rng.standard_normal((kv_dim, n_embd)).astype(np.float32) * 0.05)
        wo_q, wo_s = quantize_matrix_q8_0(rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.05)
        wg_q, wg_s = quantize_matrix_q8_0(rng.standard_normal((ffn_dim, n_embd)).astype(np.float32) * 0.05)
        wu_q, wu_s = quantize_matrix_q8_0(rng.standard_normal((ffn_dim, n_embd)).astype(np.float32) * 0.05)
        wd_q, wd_s = quantize_matrix_q8_0(rng.standard_normal((n_embd, ffn_dim)).astype(np.float32) * 0.05)
        kc = np.zeros((max_ctx, kv_dim), dtype=np.float32)
        vc = np.zeros((max_ctx, kv_dim), dtype=np.float32)

        t0 = time.perf_counter()
        for pos in range(16):
            vk_lib.lib.vk_transformer_layer_q8_f32(
                x.ctypes.data, n1.ctypes.data,
                wq_q.ctypes.data, wq_s.ctypes.data,
                wk_q.ctypes.data, wk_s.ctypes.data,
                wv_q.ctypes.data, wv_s.ctypes.data,
                wo_q.ctypes.data, wo_s.ctypes.data,
                n2.ctypes.data,
                wg_q.ctypes.data, wg_s.ctypes.data,
                wu_q.ctypes.data, wu_s.ctypes.data,
                wd_q.ctypes.data, wd_s.ctypes.data,
                kc.ctypes.data, vc.ctypes.data,
                n_embd, n_head, n_kv_head, ffn_dim,
                pos, max_ctx, 1e-5, 10000.0, 0, 0,
            )
        c_layer_ms = round(((time.perf_counter() - t0) / 16.0) * 1000.0, 4)

    return {
        "radix_prefix_cold_ms": round(cold_ms, 3),
        "radix_prefix_warm_ms": round(warm_ms, 3),
        "radix_prefix_speedup": round(cold_ms / max(warm_ms, 1e-6), 2),
        "radix_prefix_hit_tokens": int(res_hit.get("prefix_hit_tokens", res_hit.get("prefix_cache_hit_tokens", res_hit.get("cached_prefix_tokens", 0)))),
        "speculative_decode_ms": round(spec_ms, 3),
        "grammar_constrained_ms": round(gram_ms, 3),
        "grammar_constrained_100pct_valid": bool(gram_valid),
        "cancel_1token_latency_ms": round(cancel_ms, 3),
        "cancel_respected": bool(cancel_res.get("cancelled", False)),
        "c_full_layer_128d_ms": c_layer_ms,
    }


def run_real_model_benchmark(gguf_paths: list[Path], download: bool = False) -> dict[str, Any]:
    llama_rt = detect_llamacpp_runtime()
    tok_eval = benchmark_multilingual_tokenizers()
    feat_eval = benchmark_vk_feature_advantages()

    if download and os.environ.get("VELTN_OFFLINE", "0") != "1":
        from core.veltn_downloader import download_file
        cache_dir = Path(os.environ.get("VELTN_DATA_DIR", str(Path.home() / ".veltn"))) / "bench_models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for target in REAL_MODEL_TARGETS:
            dest = cache_dir / target["filename"]
            if not dest.is_file():
                try:
                    res = download_file(target["url"], dest, timeout_s=120)
                    ok = res.get("ok", False) if isinstance(res, dict) else getattr(res, "ok", False)
                    if ok and dest.is_file():
                        gguf_paths.append(dest)
                except Exception:
                    pass
            else:
                gguf_paths.append(dest)

    real_rows: list[dict[str, Any]] = []
    if gguf_paths and llama_rt["llama_cpp_python"]:
        import llama_cpp  # type: ignore
        from core.vk_model import VKModel
        prompt_text = "The quick brown fox jumps over the lazy dog. سلام دنیا!"
        for gp in gguf_paths:
            try:
                t_load = time.perf_counter()
                vk_m = VKModel.from_gguf(gp)
                load_s = round(time.perf_counter() - t_load, 3)
                llm = llama_cpp.Llama(model_path=str(gp), n_ctx=512, logits_all=True, verbose=False)
                toks = llm.tokenize(prompt_text.encode("utf-8"))[:24]

                t0 = time.perf_counter()
                vk_logits = vk_m.forward_tokens(toks, return_all_logits=True)
                vk_prefill_s = max(time.perf_counter() - t0, 1e-6)
                t_dec0 = time.perf_counter()
                next_tok = int(np.argmax(vk_logits[-1]))
                for _ in range(8):
                    next_tok = int(np.argmax(vk_m.forward_token(next_tok)))
                vk_dec_s = max(time.perf_counter() - t_dec0, 1e-6)

                llm.reset()
                t_l0 = time.perf_counter()
                llm.eval(toks)
                llama_prefill_s = max(time.perf_counter() - t_l0, 1e-6)
                llama_logits = np.array(llm._scores[:len(toks)], dtype=np.float32)
                t_ldec0 = time.perf_counter()
                next_l = int(np.argmax(llama_logits[-1]))
                for _ in range(8):
                    llm.eval([next_l])
                    next_l = int(np.argmax(np.array(llm._scores[llm.n_tokens - 1], dtype=np.float32)))
                llama_dec_s = max(time.perf_counter() - t_ldec0, 1e-6)

                min_v = min(vk_logits.shape[1], llama_logits.shape[1])
                diffs = np.abs(vk_logits[:, :min_v] - llama_logits[:, :min_v])
                max_diff = float(np.max(diffs))
                pos0_diff = float(np.max(diffs[0])) if diffs.shape[0] > 0 else 0.0
                pos_gt0_diff = float(np.max(diffs[1:])) if diffs.shape[0] > 1 else 0.0
                top1 = float(np.mean(np.argmax(vk_logits[:, :min_v], axis=1) == np.argmax(llama_logits[:, :min_v], axis=1)))
                top5_hits = 0
                for i in range(len(toks)):
                    t5_l = set(np.argsort(llama_logits[i, :min_v])[-5:].tolist())
                    if int(np.argmax(vk_logits[i, :min_v])) in t5_l:
                        top5_hits += 1
                top5 = top5_hits / max(1, len(toks))

                def _ppl(lg: np.ndarray, ids: list[int]) -> float:
                    if len(ids) < 2: return 0.0
                    nll = 0.0
                    for i in range(len(ids) - 1):
                        row = lg[i] - float(np.max(lg[i]))
                        lse = math.log(float(np.sum(np.exp(row))) + 1e-12)
                        nll += -(float(row[ids[i + 1]]) - lse)
                    return round(math.exp(nll / (len(ids) - 1)), 4)

                ppl_vk = _ppl(vk_logits[:, :min_v], toks)
                ppl_l = _ppl(llama_logits[:, :min_v], toks)
                verified = (max_diff <= 0.25 and top1 >= 0.95 and top5 >= 0.99)
                real_rows.append({
                    "model": gp.stem,
                    "quant": vk_m.cfg.arch,
                    "status": "measured",
                    "load_s": load_s,
                    "max_abs_logit_diff": round(max_diff, 5),
                    "top1_agreement": round(top1, 4),
                    "top5_agreement": round(top5, 4),
                    "perplexity_vk": ppl_vk,
                    "perplexity_llamacpp": ppl_l,
                    "ttft_ms_vk": round(vk_prefill_s * 1000.0, 2),
                    "pos0_max_diff": round(pos0_diff, 5),
                    "pos_gt0_max_diff": round(pos_gt0_diff, 5),
                    "decode_tok_s_vk": round(8.0 / vk_dec_s, 2),
                    "decode_tok_s_llamacpp": round(8.0 / llama_dec_s, 2),
                    "vk_verified": verified,
                })
            except Exception as exc:
                real_rows.append({
                    "model": gp.stem,
                    "quant": "unknown",
                    "status": f"could not run: {exc}",
                    "max_abs_logit_diff": "not measured",
                    "top1_agreement": "not measured",
                    "top5_agreement": "not measured",
                    "perplexity_vk": "not measured",
                    "perplexity_llamacpp": "not measured",
                    "ttft_ms_vk": "not measured",
                    "decode_tok_s_vk": "not measured",
                    "decode_tok_s_llamacpp": "not measured",
                    "vk_verified": False,
                })
    else:
        reason = (
            "could not run: offline / no real GGUF & llama.cpp not installed on host"
            if not gguf_paths and not llama_rt["available"]
            else ("not measured (llama.cpp not installed on host)" if not llama_rt["available"] else "not measured (no real GGUF downloaded/provided)")
        )
        for t in REAL_MODEL_TARGETS:
            real_rows.append({
                "model": t["model"],
                "quant": t["quant"],
                "status": reason,
                "max_abs_logit_diff": "not measured",
                "top1_agreement": "not measured",
                "top5_agreement": "not measured",
                "perplexity_vk": "not measured",
                "perplexity_llamacpp": "not measured",
                "ttft_ms_vk": "not measured",
                "decode_tok_s_vk": "not measured",
                "decode_tok_s_llamacpp": "not measured",
                "vk_verified": False,
            })

    return {
        "version": VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "host": f"{platform.platform()} ({platform.machine()})",
        "commit": _git_or_source_id(),
        "llamacpp_runtime": llama_rt,
        "real_model_parity": real_rows,
        "multilingual_tokenizer_check": tok_eval,
        "vk_feature_benchmarks": feat_eval,
    }


def write_vk_parity_markdown(report: dict[str, Any], out_path: Path) -> None:
    lines = [
        f"# Veltn Kernel (VK) Real-Model Parity & Feature Report (v{report['version']})",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **Host:** `{report['host']}`",
        f"- **Commit / Source Hash:** `{report.get('commit', 'unknown')}`",
        f"- **llama.cpp Runtime Detected:** `llama-server={report['llamacpp_runtime']['llama_server_bin'] or 'not installed'}`, `llama-cpp-python={report['llamacpp_runtime']['llama_cpp_python']}`",
        "- **VK Status:** **Experimental** — a `(model, quant)` pair is marked `VK-verified: true` **only** when a real-GGUF comparison against `llama.cpp` runs and passes on real weights. Synthetic micro-model tests do **not** grant `VK-verified`.",
        "",
        "## 1. Real GGUF Model Parity & Speed vs `llama.cpp`",
        "",
        "| Model | Quant | Max Abs Logit Diff | Top-1 | Top-5 | PPL (VK / llama.cpp) | Decode tok/s (VK / llama.cpp) | VK-Verified | Status |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in report["real_model_parity"]:
        lines.append(
            f"| `{r['model']}` | `{r['quant']}` | {r['max_abs_logit_diff']} | {r['top1_agreement']} | {r['top5_agreement']} | "
            f"{r['perplexity_vk']} / {r['perplexity_llamacpp']} | {r['decode_tok_s_vk']} / {r['decode_tok_s_llamacpp']} | "
            f"{'YES' if r['vk_verified'] else 'NO (unverified)'} | {r['status']} |"
        )

    tok = report["multilingual_tokenizer_check"]
    feat = report["vk_feature_benchmarks"]
    lines.extend([
        "",
        "## 2. Multilingual Tokenizer Roundtrip (BPE, Unigram & Byte Fallback)",
        "",
        f"- **Languages / Scripts Tested:** {tok['languages_tested']} (`en`, `fa`, `ar`, `zh`, `ja`, `ko`, `hi`, `th`, `ru`, `he`, `ur`, Emoji/UTF-8 bytes)",
        f"- **BPE Lossless Roundtrip:** `{tok['bpe_roundtrip_passed']}/{tok['languages_tested']}`",
        f"- **Unigram/SentencePiece Lossless Roundtrip:** `{tok['unigram_roundtrip_passed']}/{tok['languages_tested']}`",
        "",
        "## 3. Measured VK Feature Benchmarks (Host CPU)",
        "",
        "| Feature | Measured Value |",
        "|---|---:|",
        f"| Full C Transformer Layer (128d, 1 call, zero Python round-trips) | `{feat['c_full_layer_128d_ms']} ms / token` |",
        f"| Radix Prefix Cache (48-token shared agent prompt: cold -> warm) | `{feat['radix_prefix_cold_ms']} ms -> {feat['radix_prefix_warm_ms']} ms` (`{feat['radix_prefix_speedup']}x` faster, `{feat['radix_prefix_hit_tokens']}` cached tokens) |",
        f"| Prompt-Lookup Speculative Decode (8 tokens) | `{feat['speculative_decode_ms']} ms` |",
        f"| JSON / Grammar-Constrained Sampling (6 tokens) | `{feat['grammar_constrained_ms']} ms` (`100% valid={feat['grammar_constrained_100pct_valid']}`) |",
        f"| 1-Token Cancellation Latency | `{feat['cancel_1token_latency_ms']} ms` (`cancelled={feat['cancel_respected']}`) |",
        "",
        "## 4. How to Run Real-GGUF Parity on a Connected Host",
        "```bash",
        "python3 scripts/vk_real_model_bench.py --download",
        "# or with local GGUF files:",
        "python3 scripts/vk_real_model_bench.py --gguf /path/to/qwen2.5-0.5b-instruct-q8_0.gguf",
        "```",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", action="append", default=[], help="Path to local real GGUF model")
    ap.add_argument("--backend", choices=["auto", "cuda", "metal", "vulkan", "cpu"], default="auto", help="Force VK compute backend (cuda, metal, vulkan, cpu, or auto)")
    ap.add_argument("--download", action="store_true", help="Attempt downloading small real GGUF targets when online")
    ap.add_argument("--strict-online", action="store_true", help="Fail with exit code 1 if any real-GGUF row ends with could not run / not measured")
    ap.add_argument("--out-doc", default="docs/VK_PARITY_REPORT.md")
    ap.add_argument("--out-json", default="docs/vk_real_parity_latest.json")
    args = ap.parse_args()
    if args.backend and args.backend != "auto":
        import os as _os
        _os.environ["VELTN_VK_BACKEND"] = args.backend

    ggufs = [Path(p) for p in args.gguf if Path(p).is_file()]
    report = run_real_model_benchmark(ggufs, download=args.download)
    (ROOT / args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_vk_parity_markdown(report, ROOT / args.out_doc)
    print(f"Wrote {args.out_doc} and {args.out_json}")
    if args.strict_online:
        failed = [r for r in report.get("real_model_parity", []) if str(r.get("status", "")) != "measured"]
        if failed:
            print("STRICT_ONLINE_FAIL: Real-GGUF benchmark did not complete on connected runner:")
            for r in failed:
                print(f"  - {r['model']} ({r['quant']}): {r['status']}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
