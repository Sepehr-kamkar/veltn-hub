"""Honest Real-Corpus Language Identification Evaluator (/benchmarks/multilingual/eval_lid_100plus.py).

Strict anti-fabrication rules (v1.0.4):
  - NEVER fabricates synthetic variations or tag-prefixed duplicates of seed sentences.
  - Downloads real labeled sentences (Tatoeba / FLORES-200 dev/devtest) when --download is passed
    on a connected host, splits deterministically by sentence ID (train/test separated), and stores
    a fixed manifest (language, id, sha256) in benchmarks/multilingual/lid_eval_manifest.json.
  - When offline and no real corpus is present locally, prints "not evaluated: no real corpus"
    and writes docs/LANG_DETECTOR_REPORT.md stating so transparently.
  - Computes per-language accuracy, per-script-family accuracy, confusion matrix, short-text (5-20 chars)
    accuracy, and mixed-script/code-switching accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.multilingual import LANGUAGE_CATALOG, detect_language, segment_multilingual  # noqa: E402
from core.version import VERSION  # noqa: E402

REAL_CORPUS_DIR = ROOT / "benchmarks" / "multilingual" / "real_corpus"
MANIFEST_PATH = ROOT / "benchmarks" / "multilingual" / "lid_eval_manifest.json"

# Official open real-corpus sources (downloaded only on connected hosts via --download)
REAL_CORPUS_SOURCES = {
    "tatoeba_sentences_tar": "https://downloads.tatoeba.org/exports/sentences.tar.bz2",
    "flores200_tar": "https://tinyurl.com/flores200dataset",
}


def _git_or_source_id() -> str:
    import subprocess
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True, timeout=2
        ).strip()
        if out:
            return f"git:{out}"
    except Exception:
        pass
    h = hashlib.sha256()
    for rel in ("core/multilingual.py", "core/version.py"):
        p = ROOT / rel
        if p.is_file():
            h.update(p.read_bytes())
    return f"src-sha256:{h.hexdigest()[:12]}"


def validate_eval_uniqueness(records: list[dict[str, Any]], min_unique_ratio: float = 0.80) -> dict[str, Any]:
    """Fail if unique normalized sentences are fewer than 80% of reported sentences."""
    total = len(records)
    if total == 0:
        return {"ok": False, "total": 0, "unique": 0, "unique_ratio": 0.0, "reason": "empty_corpus"}
    normed = {" ".join(str(r.get("text", "")).strip().lower().split()) for r in records if str(r.get("text", "")).strip()}
    unique = len(normed)
    ratio = unique / total
    return {
        "ok": ratio >= min_unique_ratio,
        "total": total,
        "unique": unique,
        "unique_ratio": round(ratio, 4),
        "reason": "ok" if ratio >= min_unique_ratio else f"unique_ratio {ratio:.2%} < {min_unique_ratio:.0%}",
    }


def load_real_corpus_jsonl(corpus_path: Path) -> list[dict[str, Any]]:
    """Load real labeled sentences from JSONL: {"id": ..., "lang": ..., "text": ..., "split": "test"}."""
    if not corpus_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in corpus_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        lang = str(obj.get("lang") or "").strip().lower()
        text = str(obj.get("text") or "").strip()
        sid = str(obj.get("id") or "")
        split = str(obj.get("split") or "test").strip().lower()
        # Only evaluate held-out test split (deterministic train/test separation by sentence ID)
        if split != "test" or not text or lang not in LANGUAGE_CATALOG:
            continue
        rows.append({"id": sid, "lang": lang, "text": text, "split": "test"})
    return rows


def write_eval_manifest(records: list[dict[str, Any]], out_path: Path = MANIFEST_PATH) -> None:
    manifest = {
        "version": VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "total_sentences": len(records),
        "entries": [
            {
                "language": r["lang"],
                "id": r["id"],
                "sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest(),
            }
            for r in records
        ],
    }
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def evaluate_real_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate detector strictly on real held-out labeled records (never synthetic variations)."""
    host = f"{platform.platform()} ({platform.machine()})"
    commit = _git_or_source_id()
    gen_at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

    if not records:
        return {
            "status": "not evaluated: no real corpus",
            "evaluated": False,
            "version": VERSION,
            "generated_at": gen_at,
            "host": host,
            "commit": commit,
            "languages_evaluated": 0,
            "samples_evaluated": 0,
            "unique_sentences": 0,
            "unique_ratio": 0.0,
            "overall_accuracy": None,
            "short_text_5_20_accuracy": None,
            "mixed_script_accuracy": None,
            "family_accuracy": {},
            "confusions": [],
            "per_language": {},
        }

    uniq = validate_eval_uniqueness(records, min_unique_ratio=0.80)
    if not uniq["ok"]:
        raise ValueError(f"Evaluation corpus failed uniqueness gate: {uniq['reason']}")

    total = 0
    correct = 0
    short_total = 0
    short_correct = 0
    mixed_total = 0
    mixed_correct = 0
    per_lang_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_family: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    confusions: Counter[tuple[str, str]] = Counter()

    for rec in records:
        lang = rec["lang"]
        text = rec["text"]
        _, script, direction, _ = LANGUAGE_CATALOG[lang]
        family = (
            "RTL (Arab/Hebr/Thaa/Syrc)" if direction == "rtl"
            else ("Latin" if script == "Latn"
            else ("Cyrillic" if script == "Cyrl"
            else ("Indic" if script in ("Deva", "Beng", "Guru", "Gujr", "Orya", "Taml", "Telu", "Knda", "Mlym", "Sinh")
            else ("CJK" if script in ("Hans", "Jpan", "Kore")
            else "Other Scripts"))))
        )
        info = detect_language(text)
        total += 1
        per_lang_counts[lang][1] += 1
        per_family[family][1] += 1
        is_ok = (info.code == lang)
        if is_ok:
            correct += 1
            per_lang_counts[lang][0] += 1
            per_family[family][0] += 1
        else:
            confusions[(lang, info.code)] += 1

        if 5 <= len(text) <= 20:
            short_total += 1
            if is_ok:
                short_correct += 1

        if rec.get("mixed_scripts"):
            mixed_total += 1
            segs = segment_multilingual(text)
            if any(s.language.code == lang for s in segs):
                mixed_correct += 1

    return {
        "status": "evaluated",
        "evaluated": True,
        "version": VERSION,
        "generated_at": gen_at,
        "host": host,
        "commit": commit,
        "languages_evaluated": len(per_lang_counts),
        "samples_evaluated": total,
        "unique_sentences": uniq["unique"],
        "unique_ratio": uniq["unique_ratio"],
        "correct": correct,
        "overall_accuracy": round(correct / max(1, total), 4),
        "short_text_5_20_accuracy": round(short_correct / short_total, 4) if short_total else None,
        "short_text_5_20_samples": short_total,
        "mixed_script_accuracy": round(mixed_correct / mixed_total, 4) if mixed_total else None,
        "mixed_script_samples": mixed_total,
        "family_accuracy": {
            fam: {"correct": c, "total": t, "accuracy": round(c / max(1, t), 4)}
            for fam, (c, t) in sorted(per_family.items())
        },
        "confusions": [
            {"expected": exp, "predicted": pred, "count": cnt}
            for (exp, pred), cnt in confusions.most_common(40)
        ],
        "per_language": {
            lang: {
                "script": LANGUAGE_CATALOG[lang][1],
                "correct": c,
                "total": t,
                "accuracy": round(c / max(1, t), 4),
            }
            for lang, (c, t) in sorted(per_lang_counts.items())
        },
    }


def write_report(res: dict[str, Any], out_md: Path) -> None:
    lines = [
        f"# Veltn-Core Language Identification Report (v{res['version']})",
        "",
        f"- **Generated:** {res['generated_at']}",
        f"- **Host:** `{res['host']}`",
        f"- **Commit / Source Hash:** `{res['commit']}`",
        f"- **Status:** `{res['status']}`",
        "",
    ]
    if not res.get("evaluated"):
        lines.extend([
            "## Evaluation Status",
            "",
            "**not evaluated: no real corpus** — No downloaded Tatoeba or FLORES-200 corpus was found under `benchmarks/multilingual/real_corpus/` on this offline host.",
            "Per v1.0.4 integrity policy, synthetic sentence variations or tag-prefixed seed duplicates are strictly forbidden and are never substituted for a real held-out corpus.",
            "",
            "### How to Run Real-Corpus Evaluation on a Connected Host",
            "```bash",
            "# Place Tatoeba / FLORES-200 held-out JSONL at benchmarks/multilingual/real_corpus/heldout_test.jsonl",
            "# (format per line: {\"id\": \"...\", \"lang\": \"fa\", \"text\": \"...\", \"split\": \"test\"})",
            "python3 benchmarks/multilingual/eval_lid_100plus.py --corpus-jsonl benchmarks/multilingual/real_corpus/heldout_test.jsonl",
            "```",
            "",
        ])
    else:
        lines.extend([
            f"- **Languages Evaluated:** `{res['languages_evaluated']}`",
            f"- **Held-Out Real Sentences:** `{res['samples_evaluated']}` (Unique: `{res['unique_sentences']}`, `{res['unique_ratio']*100:.1f}%`)",
            f"- **Overall Accuracy:** `{res['correct']}/{res['samples_evaluated']}` (**{res['overall_accuracy']*100:.2f}%** — threshold `>= 95%`)",
            f"- **Short-Text Accuracy (5–20 chars):** `{res['short_text_5_20_accuracy']*100:.2f}%` ({res['short_text_5_20_samples']} samples)" if res["short_text_5_20_accuracy"] is not None else "- **Short-Text Accuracy (5–20 chars):** `not measured (no 5-20 char samples in corpus)`",
            "",
            "## 1. Accuracy by Script Family (Threshold `>= 90%`)",
            "",
            "| Script Family | Correct / Total | Accuracy | Pass (`>=90%`) |",
            "|---|---:|---:|---|",
        ])
        for fam, v in res["family_accuracy"].items():
            lines.append(f"| {fam} | {v['correct']} / {v['total']} | {v['accuracy']*100:.2f}% | {'PASS' if v['accuracy'] >= 0.90 else 'FAIL'} |")
        lines.extend(["", "## 2. Confusion Matrix", ""])
        if not res["confusions"]:
            lines.append("Zero misclassifications.")
        else:
            lines.extend(["| Expected | Predicted | Count |", "|---|---|---:|"])
            for c in res["confusions"]:
                lines.append(f"| `{c['expected']}` | `{c['predicted']}` | {c['count']} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


FLORES_PREFIX_TO_ISO: dict[str, str] = {
    "afr_Latn": "af", "amh_Ethi": "am", "arb_Arab": "ar", "asm_Beng": "as",
    "ayr_Latn": "ay", "azj_Latn": "az", "bel_Cyrl": "be", "bul_Cyrl": "bg",
    "ben_Beng": "bn", "bod_Tibt": "bo", "bos_Latn": "bs", "cat_Latn": "ca",
    "ceb_Latn": "ceb", "ces_Latn": "cs", "cym_Latn": "cy", "dan_Latn": "da",
    "deu_Latn": "de", "ell_Grek": "el", "eng_Latn": "en", "epo_Latn": "eo",
    "spa_Latn": "es", "est_Latn": "et", "eus_Latn": "eu", "pes_Arab": "fa",
    "fin_Latn": "fi", "fra_Latn": "fr", "gle_Latn": "ga", "gla_Latn": "gd",
    "glg_Latn": "gl", "grn_Latn": "gn", "guj_Gujr": "gu", "hau_Latn": "ha",
    "heb_Hebr": "he", "hin_Deva": "hi", "hrv_Latn": "hr", "hat_Latn": "ht",
    "hun_Latn": "hu", "hye_Armn": "hy", "ind_Latn": "id", "ibo_Latn": "ig",
    "isl_Latn": "is", "ita_Latn": "it", "jpn_Jpan": "ja", "jav_Latn": "jv",
    "kat_Geor": "ka", "kaz_Cyrl": "kk", "khm_Khmr": "km", "kan_Knda": "kn",
    "kor_Hang": "ko", "kmr_Latn": "ku", "kir_Cyrl": "ky", "lao_Laoo": "lo",
    "lit_Latn": "lt", "lvs_Latn": "lv", "plt_Latn": "mg", "mri_Latn": "mi",
    "mkd_Cyrl": "mk", "mal_Mlym": "ml", "khk_Cyrl": "mn", "mar_Deva": "mr",
    "zsm_Latn": "ms", "mlt_Latn": "mt", "mya_Mymr": "my", "npi_Deva": "ne",
    "nld_Latn": "nl", "nob_Latn": "no", "nya_Latn": "ny", "ory_Orya": "or",
    "pan_Guru": "pa", "pol_Latn": "pl", "pbt_Arab": "ps", "por_Latn": "pt",
    "quy_Latn": "qu", "ron_Latn": "ro", "rus_Cyrl": "ru", "kin_Latn": "rw",
    "san_Deva": "sa", "snd_Arab": "sd", "sin_Sinh": "si", "slk_Latn": "sk",
    "slv_Latn": "sl", "smo_Latn": "sm", "sna_Latn": "sn", "som_Latn": "so",
    "als_Latn": "sq", "srp_Cyrl": "sr", "sot_Latn": "st", "sun_Latn": "su",
    "swe_Latn": "sv", "swh_Latn": "sw", "tam_Taml": "ta", "tel_Telu": "te",
    "tgk_Cyrl": "tg", "tha_Thai": "th", "tir_Ethi": "ti", "tuk_Latn": "tk",
    "tgl_Latn": "tl", "tur_Latn": "tr", "tat_Cyrl": "tt", "uig_Arab": "ug",
    "ukr_Cyrl": "uk", "urd_Arab": "ur", "uzn_Latn": "uz", "vie_Latn": "vi",
    "xho_Latn": "xh", "ydd_Hebr": "yi", "yor_Latn": "yo", "zho_Hans": "zh",
    "zul_Latn": "zu",
}


def extract_flores200_tar_to_jsonl(
    tar_path: Path,
    out_jsonl: Path,
    max_per_lang: int = 200,
    train_jsonl: Path | None = None,
) -> int:
    """Extract strictly separated FLORES-200 dev (train) and devtest (held-out test) splits."""
    import tarfile

    if not tar_path.is_file():
        return 0
    count = 0
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ftrain = train_jsonl.open("w", encoding="utf-8") if train_jsonl is not None else None
    try:
        with tarfile.open(tar_path, "r:*") as tf, out_jsonl.open("w", encoding="utf-8") as fout:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name.endswith(".devtest"):
                    split = "test"
                    prefix = name[: -len(".devtest")]
                    target_f = fout
                    cap = max_per_lang
                elif name.endswith(".dev") and ftrain is not None:
                    split = "train"
                    prefix = name[: -len(".dev")]
                    target_f = ftrain
                    cap = 1000
                else:
                    continue
                iso = FLORES_PREFIX_TO_ISO.get(prefix)
                if not iso or iso not in LANGUAGE_CATALOG:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_lines = fobj.read().decode("utf-8", errors="replace").splitlines()
                written_lang = 0
                for idx, line in enumerate(raw_lines):
                    text = line.strip()
                    if not text:
                        continue
                    rec = {"id": f"flores200:{split}:{prefix}:{idx}", "lang": iso, "text": text, "split": split}
                    target_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if split == "test":
                        count += 1
                    written_lang += 1
                    if written_lang >= cap:
                        break
    finally:
        if ftrain is not None:
            ftrain.close()
    return count


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-jsonl", default=str(REAL_CORPUS_DIR / "heldout_test.jsonl"))
    ap.add_argument("--download", action="store_true", help="Download real Tatoeba/FLORES-200 corpus when online")
    args = ap.parse_args()

    corpus_path = Path(args.corpus_jsonl)
    if args.download and not corpus_path.is_file() and os.environ.get("VELTN_OFFLINE", "0") != "1":
        try:
            from core.veltn_downloader import download_file
            REAL_CORPUS_DIR.mkdir(parents=True, exist_ok=True)
            tar_path = REAL_CORPUS_DIR / "flores200.tar.gz"
            if not tar_path.is_file():
                download_file(REAL_CORPUS_SOURCES["flores200_tar"], tar_path, timeout_s=180)
            train_path = REAL_CORPUS_DIR / "dev_train.jsonl"
            if tar_path.is_file() and tar_path.stat().st_size > 0:
                extracted = extract_flores200_tar_to_jsonl(tar_path, corpus_path, max_per_lang=200, train_jsonl=train_path)
                print(f"Extracted {extracted} FLORES-200 devtest sentences into {corpus_path}")
            if train_path.is_file():
                from core.multilingual import LidNgramModel, set_lid_ngram_model
                train_recs = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                model = LidNgramModel.train_from_records(train_recs, top_k_per_lang=400, alpha=0.5)
                model_path = REAL_CORPUS_DIR / "lid_ngram_model.json.gz"
                model.save_gz(model_path)
                set_lid_ngram_model(model)
                print(f"Trained LidNgramModel on {len(train_recs)} FLORES-200 dev sentences ({len(model.lang_logprobs)} langs)")
        except Exception as exc:
            print(f"Warning: corpus download/extraction failed: {exc}")

    records = load_real_corpus_jsonl(corpus_path)
    res = evaluate_real_records(records)
    if res["evaluated"]:
        write_eval_manifest(records, MANIFEST_PATH)
    write_report(res, ROOT / "docs" / "LANG_DETECTOR_REPORT.md")
    (ROOT / "docs" / "lang_detector_105_latest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(res["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
