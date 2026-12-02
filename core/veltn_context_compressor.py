"""Veltn Prefix-Cache-Safe Automatic Context, RAG & Web Compression Pipeline (v1.1.3).

Combines SGLang RadixAttention prefix-cache safety with native C LLMLingua pruning
and RTK line deduplication:
  - Keeps the pinned system/persona prefix byte-identical so KV-cache & Radix prefix
    matching never invalidate on every turn.
  - Compresses bulky dynamic sections (RAG chunks, web research pages, long transcripts)
    in microseconds via native C `veltn_rtk_dedup_utf8` + `veltn_llmlingua_prune_utf8`.
  - Records exact token savings in Veltn's SQLite RTK analytics (`strategy="context_llmlingua"`).
"""
from __future__ import annotations

import time
from typing import Any, Optional


class VeltnPrefixSafeContextCompressor:
    """Automatic prefix-cache-preserving context compressor powered by Veltn C Kernel."""

    DEFAULT_PREFIX_BYTES = 600
    DEFAULT_TRIGGER_CHARS = 1800

    def __init__(self, native_core: Any = None, rtk_compressor: Any = None) -> None:
        self.native = native_core
        self.rtk = rtk_compressor

    def _split_pinned_prefix(self, text: str, pinned_prefix_chars: int = DEFAULT_PREFIX_BYTES) -> tuple[str, str]:
        """Split text into a byte-identical pinned prefix and a compressible dynamic body."""
        if len(text) <= pinned_prefix_chars:
            return text, ""
        # Prefer splitting at a clean double-newline section boundary near pinned_prefix_chars
        cut = text.find("\n\n", pinned_prefix_chars // 2, min(len(text), pinned_prefix_chars + 400))
        if cut == -1:
            cut = text.find("\n", pinned_prefix_chars // 2, min(len(text), pinned_prefix_chars + 200))
        if cut == -1:
            cut = pinned_prefix_chars
        else:
            cut += 2 if text[cut:cut + 2] == "\n\n" else 1
        return text[:cut], text[cut:]

    def compress_context(
        self,
        context_text: str,
        target_ratio: float = 0.55,
        min_chars: int = DEFAULT_TRIGGER_CHARS,
        pinned_prefix_chars: int = DEFAULT_PREFIX_BYTES,
        source_label: str = "chat_context",
    ) -> dict[str, Any]:
        """Compress dynamic RAG/web/history context while keeping pinned prefix byte-identical."""
        raw = context_text or ""
        t0 = time.perf_counter()

        if self.rtk is not None and not self.rtk.is_enabled():
            return {"compressed": raw, "applied": False, "saved_tokens": 0, "savings_pct": 0.0, "prefix_preserved": True}

        if len(raw) < max(400, int(min_chars)):
            return {"compressed": raw, "applied": False, "saved_tokens": 0, "savings_pct": 0.0, "prefix_preserved": True}

        prefix, dynamic = self._split_pinned_prefix(raw, pinned_prefix_chars=pinned_prefix_chars)
        if len(dynamic) < 400:
            return {"compressed": raw, "applied": False, "saved_tokens": 0, "savings_pct": 0.0, "prefix_preserved": True}

        in_tok = (
            int(self.native.estimate_tokens_utf8(raw))
            if self.native is not None
            else max(1, (len(raw) + 3) // 4)
        )

        # Stage 1: Native C FNV-1a64 deduplication of repeated lines inside dynamic body
        work = dynamic
        if self.native is not None and hasattr(self.native, "rtk_dedup_lines"):
            try:
                deduped = self.native.rtk_dedup_lines(work, max_unique_lines=256)
                if deduped and len(deduped) < len(work):
                    work = deduped
            except Exception:
                pass

        # Stage 2: Native C LLMLingua pruning ONLY if dynamic body still exceeds original target budget
        target_budget = max(400, int(len(dynamic) * max(0.15, min(1.0, float(target_ratio)))))
        if len(work) > target_budget and self.native is not None and hasattr(self.native, "llmlingua_prune"):
            try:
                rem_ratio = max(0.2, min(0.95, target_budget / float(len(work))))
                pruned = self.native.llmlingua_prune(work, target_ratio=rem_ratio)
                if pruned and len(pruned) < len(work):
                    work = pruned
            except Exception:
                pass

        compressed = prefix + work
        if len(compressed) >= len(raw):
            return {"compressed": raw, "applied": False, "saved_tokens": 0, "savings_pct": 0.0, "prefix_preserved": True}

        out_tok = (
            int(self.native.estimate_tokens_utf8(compressed))
            if self.native is not None
            else max(1, (len(compressed) + 3) // 4)
        )
        saved_tok = max(0, in_tok - out_tok)
        savings_pct = round((saved_tok / in_tok) * 100.0, 2) if in_tok > 0 else 0.0
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        # Track savings in Veltn's unified SQLite RTK analytics
        if self.rtk is not None and saved_tok > 0:
            try:
                self.rtk._record_tracking(
                    command=f"context:{source_label}",
                    strategy="context_llmlingua",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    exec_time_ms=elapsed_ms,
                    exit_code=0,
                    recall_hash="",
                )
            except Exception:
                pass

        return {
            "compressed": compressed,
            "applied": True,
            "prefix_preserved": compressed.startswith(prefix),
            "prefix_bytes": len(prefix.encode("utf-8")),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "saved_tokens": saved_tok,
            "savings_pct": savings_pct,
            "elapsed_ms": elapsed_ms,
        }
