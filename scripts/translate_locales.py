"""Fill missing keys in locales/<bcp47>.json via a local or configured model and mark them machine-translated.

Usage:
  python3 scripts/translate_locales.py --check
  python3 scripts/translate_locales.py --locale ko --endpoint http://127.0.0.1:8787/v1/chat/completions
  python3 scripts/translate_locales.py --all --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.veltn_downloader import http_request  # noqa: E402


def _translate_batch_via_model(
    endpoint: str,
    model: str,
    target_name: str,
    target_code: str,
    missing_items: dict[str, str],
    api_key: str = "",
) -> dict[str, str]:
    prompt = (
        f"Translate the following UI strings from English into {target_name} ({target_code}). "
        "Return ONLY a valid JSON object mapping the exact same keys to translated strings. "
        "Preserve placeholders and punctuation.\n\n"
        + json.dumps(missing_items, ensure_ascii=False, indent=2)
    )
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise UI localization translator. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    code, body, _, err = http_request(endpoint, method="POST", headers=headers, data=payload, timeout=60.0)
    if code != 200 or not body:
        raise RuntimeError(f"Translation model request failed ({code}): {err}")
    parsed = json.loads(body.decode("utf-8", errors="replace"))
    content = parsed["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    out = json.loads(content)
    return {k: str(v) for k, v in out.items() if k in missing_items and str(v).strip()}


def process_locales(
    locales_dir: Path,
    target_locale: str = "",
    endpoint: str = "",
    model: str = "default",
    api_key: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    en_path = locales_dir / "en.json"
    en_data = json.loads(en_path.read_text(encoding="utf-8"))
    en_strings: dict[str, str] = dict(en_data.get("strings") or {})

    report: dict[str, Any] = {"total_en_keys": len(en_strings), "locales": {}}
    files = [locales_dir / f"{target_locale}.json"] if target_locale else sorted(locales_dir.glob("*.json"))

    for p in files:
        if not p.is_file() or p.stem == "en":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        meta = data.get("meta") or {}
        strings: dict[str, str] = dict(data.get("strings") or {})
        mt_keys: set[str] = set(data.get("machine_translated") or [])
        missing = {k: v for k, v in en_strings.items() if k not in strings}

        filled = 0
        if missing and endpoint and not dry_run:
            translated = _translate_batch_via_model(
                endpoint=endpoint,
                model=model,
                target_name=str(meta.get("name", p.stem)),
                target_code=str(meta.get("code", p.stem)),
                missing_items=missing,
                api_key=api_key,
            )
            for k, v in translated.items():
                strings[k] = v
                mt_keys.add(k)
                filled += 1
            data["strings"] = strings
            data["machine_translated"] = sorted(mt_keys)
            p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        report["locales"][p.stem] = {
            "present": len(strings),
            "missing": len(missing) - filled,
            "filled_now": filled,
            "machine_translated_count": len(mt_keys),
        }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Fill missing locale keys via local/configured model")
    ap.add_argument("--locales-dir", default="locales", help="Path to locales directory")
    ap.add_argument("--locale", default="", help="Single BCP-47 locale code to process")
    ap.add_argument("--endpoint", default="", help="OpenAI-compatible /v1/chat/completions endpoint")
    ap.add_argument("--model", default="default", help="Model ID to use for translation")
    ap.add_argument("--api-key", default="", help="Optional API key")
    ap.add_argument("--check", action="store_true", help="Report missing key counts without modifying files")
    ap.add_argument("--dry-run", action="store_true", help="Do not write changes")
    args = ap.parse_args()

    rep = process_locales(
        locales_dir=ROOT / args.locales_dir,
        target_locale=args.locale,
        endpoint="" if args.check else args.endpoint,
        model=args.model,
        api_key=args.api_key,
        dry_run=args.dry_run or args.check,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
