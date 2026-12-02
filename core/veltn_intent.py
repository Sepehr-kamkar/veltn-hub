"""Veltn Core v1.1.3 — Strict Smart Intent Router (/core/veltn_intent.py).

Decides accurately whether the user wants:
  - image_gen: generate an image/artwork/logo
  - video_gen: generate a video/clip/animation
  - coding: write, debug, explain, or refactor code (ONLY when explicitly requested!)
  - web_search: product recommendation, comparison, prices, news, or live web lookup
  - general_qa: natural conversation or knowledge Q&A (NO unsolicited code!)
"""

from __future__ import annotations

import re


class VeltnIntentRouter:
    """High-precision bilingual (Persian + English) intent classifier to prevent unsolicited code output."""

    _IMAGE_PAT = re.compile(
        r"(?:عکس(?:ی)?\s+(?:بساز|بکش|تولید کن|درست کن|طراحی کن)|تصویر(?:ی)?\s+(?:بساز|بکش|تولید کن|طراحی کن)|"
        r"نقاشی\s+بکش|لوگو\s+(?:بساز|طراحی کن)|پوستر\s+(?:بساز|طراحی کن)|"
        r"\b(?:generate|create|make|draw|design)\s+(?:an?\s+)?(?:image|picture|photo|illustration|logo|poster|artwork)\b)",
        re.IGNORECASE,
    )

    _VIDEO_PAT = re.compile(
        r"(?:وید[یئ]و(?:ی)?\s+(?:بساز|تولید کن|درست کن)|کلیپ\s+(?:بساز|تولید کن)|انیمیشن\s+(?:بساز|تولید کن)|"
        r"\b(?:generate|create|make)\s+(?:an?\s+)?(?:video|clip|animation|mp4)\b)",
        re.IGNORECASE,
    )

    _CODING_PAT = re.compile(
        r"(?:```|کد(?:ی)?(?:\s+\S+){0,2}\s+(?:بنویس|بساز|بده|تولید کن|اصلاح کن|دیباگ کن|توضیح بده)|"
        r"برنامه(?:‌| )?(?:ای|ی)?\s+(?:بنویس|بساز)|اسکریپت\s+(?:بنویس|بساز)|تابع\s+(?:بنویس|بساز)|"
        r"الگوریتم\s+(?:بنویس|پیاده)|کوئری\s+sql|دیباگ کن|"
        r"\b(?:write|create|build|generate|fix|debug|refactor|implement|explain)\s+(?:a\s+|an\s+|the\s+|this\s+|some\s+)?(?:python|javascript|typescript|java|c\+\+|rust|go|php|sql|html|css|bash|code|script|function|class|api|program|algorithm|regex)\b|"
        r"\b(?:def\s+\w+\(|class\s+\w+[:(]|import\s+\w+|traceback\s*\(most recent call last\)|syntaxerror|typeerror)\b)",
        re.IGNORECASE,
    )

    _WEB_SEARCH_PAT = re.compile(
        r"(?:https?://|site:|سرچ کن|جستجو کن|در اینترنت|در نت|بهترین\s+\S+|قیمت\s+\S+|مقایسه\s+\S+|خرید\s+\S+|جدیدترین\s+\S+|اخبار\s+|"
        r"\b(?:search|google|look up|latest|news|price|buy|compare|best\s+\w+|top\s+\d+|review|reviews)\b)",
        re.IGNORECASE,
    )

    @classmethod
    def classify(cls, prompt: str) -> str:
        text = (prompt or "").strip().replace("ي", "ی").replace("ك", "ک")
        if not text:
            return "general_qa"
        if cls._VIDEO_PAT.search(text):
            return "video_gen"
        if cls._IMAGE_PAT.search(text):
            return "image_gen"
        if cls._CODING_PAT.search(text):
            return "coding"
        if cls._WEB_SEARCH_PAT.search(text):
            return "web_search"
        return "general_qa"
