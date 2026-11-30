"""Veltn Core v1.1.0 — Pluggable Per-Language Text Normalizer Registry (/core/text_normalizers.py).

Used by TTS, STT post-processing, and search/RAG indexing. Each language is a clean
registered plugin handling digits, punctuation, ZWNJ/ZWJ, diacritics, units, and currencies.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

NormalizerFn = Callable[[str], str]
_REGISTRY: dict[str, NormalizerFn] = {}

_DIGIT_TABLES: dict[str, dict[int, str]] = {
    "fa": str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"),
    "ar": str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"),
    "ur": str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"),
    "hi": str.maketrans("०१२३४५६७८९", "0123456789"),
    "bn": str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"),
    "th": str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"),
}

_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
_HEBREW_NIQQUD = re.compile(r"[\u0591-\u05C7]")
_MULTI_SPACE = re.compile(r"\s+")


def register_normalizer(lang: str) -> Callable[[NormalizerFn], NormalizerFn]:
    code = lang.lower().split("-", 1)[0]

    def _dec(fn: NormalizerFn) -> NormalizerFn:
        _REGISTRY[code] = fn
        return fn

    return _dec


def list_registered_normalizers() -> list[str]:
    return sorted(_REGISTRY.keys())


def _base_clean(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("en")
def _norm_en(text: str) -> str:
    s = _base_clean(text)
    s = re.sub(r"\$(\d+(?:\.\d+)?)", r"\1 dollars", s)
    s = re.sub(r"(\d+)\s*%", r"\1 percent", s)
    return s


@register_normalizer("fa")
def _norm_fa(text: str) -> str:
    s = (text or "").replace("ي", "ی").replace("ك", "ک").replace("ة", "ه")
    s = s.translate(_DIGIT_TABLES["fa"])
    s = _ARABIC_DIACRITICS.sub("", s)
    s = re.sub(r"\s*\u200c\s*", "\u200c", s)
    s = s.replace("?", "؟").replace(",", "،")
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("ar")
def _norm_ar(text: str) -> str:
    s = (text or "").translate(_DIGIT_TABLES["ar"])
    s = _ARABIC_DIACRITICS.sub("", s)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("ur")
def _norm_ur(text: str) -> str:
    s = (text or "").translate(_DIGIT_TABLES["ur"])
    s = _ARABIC_DIACRITICS.sub("", s)
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("he")
def _norm_he(text: str) -> str:
    s = _HEBREW_NIQQUD.sub("", text or "")
    s = s.replace("״", '"').replace("׳", "'")
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("es")
def _norm_es(text: str) -> str:
    s = _base_clean(text)
    s = re.sub(r"€(\d+(?:[.,]\d+)?)", r"\1 euros", s)
    return s


@register_normalizer("fr")
def _norm_fr(text: str) -> str:
    s = _base_clean(text).replace("\u00a0", " ").replace("\u202f", " ")
    s = re.sub(r"€(\d+(?:[.,]\d+)?)", r"\1 euros", s)
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("de")
def _norm_de(text: str) -> str:
    s = _base_clean(text)
    s = re.sub(r"€(\d+(?:[.,]\d+)?)", r"\1 Euro", s)
    return s


@register_normalizer("zh")
def _norm_zh(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    s = s.replace("，", ",").replace("。", ".").replace("？", "?").replace("！", "!")
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("ja")
def _norm_ja(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    s = s.replace("。", ".").replace("、", ",")
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("ko")
def _norm_ko(text: str) -> str:
    return _base_clean(text)


@register_normalizer("hi")
def _norm_hi(text: str) -> str:
    s = (text or "").translate(_DIGIT_TABLES["hi"]).replace("।", ".")
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("ru")
def _norm_ru(text: str) -> str:
    s = _base_clean(text).replace("«", '"').replace("»", '"')
    return s


@register_normalizer("tr")
def _norm_tr(text: str) -> str:
    return _base_clean(text)


@register_normalizer("th")
def _norm_th(text: str) -> str:
    s = (text or "").translate(_DIGIT_TABLES["th"])
    return _MULTI_SPACE.sub(" ", s).strip()


@register_normalizer("id")
def _norm_id(text: str) -> str:
    s = _base_clean(text)
    s = re.sub(r"\bRp\.?\s*(\d+)", r"\1 rupiah", s)
    return s


def normalize_text(text: str, lang: str = "en") -> str:
    """Normalize text using the registered plugin for `lang`, falling back to generic NFKC cleanup."""
    base = (lang or "en").lower().split("-", 1)[0]
    fn = _REGISTRY.get(base, _base_clean)
    return fn(text)
