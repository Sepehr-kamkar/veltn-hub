"""Veltn Core v1.1.0 — Data-Driven Multilingual i18n Engine (/core/veltn_i18n.py).

Loads all locales dynamically from `locales/<bcp47>.json` with CLDR metadata
(name, native_name, script, dir, plural_rule, number_format, date_format, calendar),
BCP-47 fallback chains (e.g. fr-CA -> fr -> en), browser Accept-Language auto-detection,
and runtime locale reload. Adding a new language requires only adding one JSON file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"

_LOCALE_CACHE: dict[str, dict[str, Any]] = {}
SUPPORTED_LANGUAGES: list[dict[str, Any]] = []
SUPPORTED_LANG_CODES: set[str] = set()

# Generic RTL scripts per Unicode / CLDR (no per-language hardcoding needed)
RTL_SCRIPTS: frozenset[str] = frozenset({"Arab", "Hebr", "Syrc", "Thaa", "Nkoo", "Adlm", "Mand", "Samr"})


def _normalize_bcp47(code: str) -> str:
    raw = (code or "").strip().replace("_", "-")
    if not raw:
        return "en"
    parts = [p for p in raw.split("-") if p]
    if not parts:
        return "en"
    out = [parts[0].lower()]
    for p in parts[1:]:
        if len(p) == 2 and p.isalpha():
            out.append(p.upper())
        elif len(p) == 4 and p.isalpha():
            out.append(p.title())
        else:
            out.append(p.lower())
    return "-".join(out)


def reload_locales(locales_dir: Path | None = None) -> list[dict[str, Any]]:
    """Scan `locales/*.json` and rebuild the in-memory locale registry."""
    directory = Path(locales_dir) if locales_dir is not None else LOCALES_DIR
    loaded: dict[str, dict[str, Any]] = {}
    if directory.is_dir():
        for p in sorted(directory.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                meta = dict(data.get("meta") or {})
                code = _normalize_bcp47(str(meta.get("code") or p.stem))
                script = str(meta.get("script") or "Latn")
                direction = str(meta.get("dir") or ("rtl" if script in RTL_SCRIPTS else "ltr")).lower()
                meta.update({
                    "code": code,
                    "name": str(meta.get("name") or code),
                    "native_name": str(meta.get("native_name") or meta.get("name") or code),
                    "script": script,
                    "dir": "rtl" if direction == "rtl" else "ltr",
                    "plural_rule": str(meta.get("plural_rule") or "one_other"),
                    "number_format": str(meta.get("number_format") or "1,234.56"),
                    "date_format": str(meta.get("date_format") or "YYYY-MM-DD"),
                    "calendar": str(meta.get("calendar") or "gregorian"),
                    "fallbacks": [_normalize_bcp47(fb) for fb in (meta.get("fallbacks") or []) if fb],
                })
                strings = {str(k): str(v) for k, v in (data.get("strings") or {}).items()}
                loaded[code] = {
                    "meta": meta,
                    "strings": strings,
                    "machine_translated": list(data.get("machine_translated") or []),
                    "path": str(p),
                }
            except Exception:
                continue

    if "en" not in loaded:
        loaded["en"] = {
            "meta": {
                "code": "en",
                "name": "English",
                "native_name": "English",
                "script": "Latn",
                "dir": "ltr",
                "plural_rule": "one_other",
                "number_format": "1,234.56",
                "date_format": "YYYY-MM-DD",
                "calendar": "gregorian",
                "fallbacks": [],
            },
            "strings": {"new_chat": "+ New chat", "btn_send": "Send", "settings_title": "Settings"},
            "machine_translated": [],
            "path": "",
        }

    _LOCALE_CACHE.clear()
    _LOCALE_CACHE.update(loaded)

    SUPPORTED_LANGUAGES.clear()
    for code in sorted(_LOCALE_CACHE.keys(), key=lambda c: (0 if c == "en" else 1, c)):
        m = _LOCALE_CACHE[code]["meta"]
        display_name = m["native_name"] if m["native_name"] == m["name"] else f"{m['native_name']} ({m['name']})"
        SUPPORTED_LANGUAGES.append({
            "code": m["code"],
            "name": display_name,
            "english_name": m["name"],
            "native_name": m["native_name"],
            "script": m["script"],
            "dir": m["dir"],
            "plural_rule": m["plural_rule"],
            "number_format": m["number_format"],
            "date_format": m["date_format"],
            "calendar": m["calendar"],
            "fallbacks": m["fallbacks"],
        })

    SUPPORTED_LANG_CODES.clear()
    SUPPORTED_LANG_CODES.update(_LOCALE_CACHE.keys())
    return list(SUPPORTED_LANGUAGES)


def resolve_language(code: str | None) -> str:
    """Resolve a BCP-47 tag (e.g. 'fr-CA', 'pt_BR', 'fa-IR') to the best installed locale."""
    if not _LOCALE_CACHE:
        reload_locales()
    norm = _normalize_bcp47(code or "en")
    if norm in _LOCALE_CACHE:
        return norm
    # Try case-insensitive exact match
    lower_map = {k.lower(): k for k in _LOCALE_CACHE}
    if norm.lower() in lower_map:
        return lower_map[norm.lower()]
    # Fallback to base subtag (e.g. fr-BE -> fr, fa-IR -> fa)
    base = norm.split("-", 1)[0].lower()
    if base in lower_map:
        return lower_map[base]
    return "en"


def detect_browser_language(accept_language: str | None) -> str:
    """Parse HTTP Accept-Language header (with q-weights) and return the best supported locale."""
    if not accept_language:
        return "en"
    candidates: list[tuple[float, str]] = []
    for part in accept_language.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^([A-Za-z0-9_-]+)(?:;\s*q=([0-9.]+))?", part)
        if not m:
            continue
        tag = m.group(1)
        try:
            q = float(m.group(2)) if m.group(2) else 1.0
        except ValueError:
            q = 0.0
        candidates.append((q, tag))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, tag in candidates:
        norm = _normalize_bcp47(tag)
        if norm in _LOCALE_CACHE:
            return norm
        base = norm.split("-", 1)[0].lower()
        if base in _LOCALE_CACHE:
            return base
    return "en"


def get_locale_metadata(code: str | None) -> dict[str, Any]:
    if not _LOCALE_CACHE:
        reload_locales()
    resolved = resolve_language(code)
    return dict(_LOCALE_CACHE[resolved]["meta"])


def _fallback_chain(code: str) -> list[str]:
    """Compute ordered fallback chain ending in 'en' (e.g. ['fr-CA', 'fr', 'en'])."""
    resolved = resolve_language(code)
    chain: list[str] = []
    seen: set[str] = set()

    def _visit(tag: str) -> None:
        if tag in seen or tag not in _LOCALE_CACHE:
            return
        seen.add(tag)
        chain.append(tag)
        for fb in _LOCALE_CACHE[tag]["meta"].get("fallbacks", []):
            _visit(fb)
        if "-" in tag:
            base = tag.split("-", 1)[0]
            if base in _LOCALE_CACHE:
                _visit(base)

    _visit(resolved)
    if "en" not in seen and "en" in _LOCALE_CACHE:
        chain.append("en")
    return chain


def get_translations(code: str | None) -> dict[str, str]:
    """Return complete UI translation dict with fallback chain so no key is ever missing."""
    if not _LOCALE_CACHE:
        reload_locales()
    chain = _fallback_chain(code or "en")
    merged: dict[str, str] = {}
    # Apply from lowest priority (en) to highest priority (target locale)
    for tag in reversed(chain):
        merged.update(_LOCALE_CACHE[tag]["strings"])
    return merged


def get_text(code: str | None, key: str, default: str = "") -> str:
    """Safe single-key lookup that never raises or breaks UI."""
    strings = get_translations(code)
    if key in strings:
        return strings[key]
    return default or key


def get_i18n_bundle(code: str | None = "en") -> dict[str, Any]:
    """Return full payload for /api/veltn/i18n and UI language switchers."""
    if not _LOCALE_CACHE:
        reload_locales()
    resolved = resolve_language(code)
    meta = get_locale_metadata(resolved)
    tr = get_translations(resolved)
    return {
        "ok": True,
        "lang": resolved,
        "language": resolved,
        "languages": list(SUPPORTED_LANGUAGES),
        "dir": meta["dir"],
        "meta": meta,
        "fallback_chain": _fallback_chain(resolved),
        "strings": tr,
        "translations": tr,
        "supported_languages": list(SUPPORTED_LANGUAGES),
        "locale_count": len(SUPPORTED_LANGUAGES),
    }


# Initialize registry on import
reload_locales()
