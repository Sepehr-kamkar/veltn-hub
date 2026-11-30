"""Veltn Core v1.1.0 — Tokenization-Aware Multilingual Chunking, BM25 & Hybrid RAG (/core/rag_multilingual.py).

Handles both space-delimited scripts and spaceless scripts (zh, ja, th, km, lo, my)
via optional PyICU BreakIterator or deterministic character n-gram / script-run segmentation,
plus hybrid BM25 + cosine vector scoring, reranking, and source citations.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from dataclasses import dataclass, field
from typing import Any

from core.multilingual import detect_language
from core.text_normalizers import normalize_text

SPACELESS_LANGS: frozenset[str] = frozenset({"zh", "ja", "th", "km", "lo", "my"})


def _is_spaceless_char(ch: str) -> bool:
    o = ord(ch)
    return (
        (0x4E00 <= o <= 0x9FFF)    # CJK Unified
        or (0x3040 <= o <= 0x30FF) # Hiragana / Katakana
        or (0x0E00 <= o <= 0x0E7F) # Thai
        or (0x0E80 <= o <= 0x0EFF) # Lao
        or (0x1780 <= o <= 0x17FF) # Khmer
        or (0x1000 <= o <= 0x109F) # Myanmar
    )


def tokenize_multilingual(text: str, lang: str | None = None) -> list[str]:
    """Tokenize text across all scripts; uses character bigrams/unigrams for spaceless runs."""
    detected = lang or detect_language(text).code
    norm = normalize_text(text, detected).lower()
    tokens: list[str] = []

    # Try ICU BreakIterator for spaceless scripts when PyICU is installed
    if detected in SPACELESS_LANGS:
        try:
            import icu  # type: ignore[import-not-found]
            bi = icu.BreakIterator.createWordInstance(icu.Locale(detected))
            bi.setText(norm)
            start = 0
            for end in bi:
                tok = norm[start:end].strip()
                if tok and any(ch.isalnum() for ch in tok):
                    tokens.append(tok)
                start = end
            if tokens:
                return tokens
        except Exception:
            pass

    # Pure-Python script-aware tokenizer: word tokens for spaced scripts + char bigrams for spaceless runs
    buf_spaceless: list[str] = []
    buf_word: list[str] = []

    def _flush_word() -> None:
        if buf_word:
            tokens.append("".join(buf_word))
            buf_word.clear()

    def _flush_spaceless() -> None:
        if not buf_spaceless:
            return
        run = "".join(buf_spaceless)
        buf_spaceless.clear()
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
            if len(run) <= 4:
                tokens.extend(list(run))

    for ch in norm:
        if _is_spaceless_char(ch):
            _flush_word()
            buf_spaceless.append(ch)
        elif ch.isalnum() or ch == "\u200c":
            _flush_spaceless()
            buf_word.append(ch)
        else:
            _flush_word()
            _flush_spaceless()
    _flush_word()
    _flush_spaceless()
    return tokens


def chunk_structure_aware(
    text: str,
    *,
    source: str = "document",
    max_tokens: int = 128,
    overlap_tokens: int = 24,
) -> list[dict[str, Any]]:
    """Split text by headings/paragraphs first, then bounded multilingual token windows with citations."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text or "") if p.strip()]
    chunks: list[dict[str, Any]] = []
    current_heading = ""
    chunk_idx = 0

    for para in paragraphs:
        if para.startswith("#"):
            lines = para.splitlines()
            current_heading = lines[0].lstrip("#").strip()
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        toks = tokenize_multilingual(para)
        if len(toks) <= max_tokens:
            chunks.append({
                "id": f"{source}#c{chunk_idx}",
                "source": source,
                "heading": current_heading,
                "text": para,
                "tokens": toks,
            })
            chunk_idx += 1
        else:
            # Slice by sentence boundaries or character proportions
            step = max(1, max_tokens - overlap_tokens)
            char_per_tok = max(1.0, len(para) / max(1, len(toks)))
            win_chars = int(max_tokens * char_per_tok)
            step_chars = max(1, int(step * char_per_tok))
            for pos in range(0, len(para), step_chars):
                sub = para[pos : pos + win_chars].strip()
                if not sub:
                    continue
                chunks.append({
                    "id": f"{source}#c{chunk_idx}",
                    "source": source,
                    "heading": current_heading,
                    "text": sub,
                    "tokens": tokenize_multilingual(sub),
                })
                chunk_idx += 1
                if pos + win_chars >= len(para):
                    break
    return chunks


class MultilingualHybridRAG:
    """Hybrid BM25 + dense hashed-vector retriever with reranker and explicit citations."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: list[dict[str, Any]] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 1.0

    def add_document(self, text: str, source: str, workspace: str = "default") -> int:
        chunks = chunk_structure_aware(text, source=source)
        for ch in chunks:
            ch["workspace"] = workspace
            self.docs.append(ch)
            for t in set(ch["tokens"]):
                self._df[t] = self._df.get(t, 0) + 1
        total_len = sum(len(d["tokens"]) for d in self.docs)
        self._avgdl = total_len / max(1, len(self.docs))
        return len(chunks)

    def _bm25_score(self, q_tokens: list[str], doc_tokens: list[str]) -> float:
        if not q_tokens or not doc_tokens:
            return 0.0
        tf: dict[str, int] = {}
        for t in doc_tokens:
            tf[t] = tf.get(t, 0) + 1
        n_docs = len(self.docs)
        dl = len(doc_tokens)
        score = 0.0
        for qt in q_tokens:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            df = self._df.get(qt, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(1e-6, self._avgdl)))
            score += idf * (f * (self.k1 + 1.0)) / max(1e-6, denom)
        return score

    @staticmethod
    def _vec_sim(q_tokens: list[str], doc_tokens: list[str]) -> float:
        if not q_tokens or not doc_tokens:
            return 0.0
        qs = set(q_tokens)
        ds = set(doc_tokens)
        inter = len(qs & ds)
        return inter / math.sqrt(len(qs) * len(ds))

    def search(self, query: str, top_k: int = 5, workspace: str | None = None) -> list[dict[str, Any]]:
        q_tokens = tokenize_multilingual(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in self.docs:
            if workspace is not None and doc.get("workspace") != workspace:
                continue
            bm = self._bm25_score(q_tokens, doc["tokens"])
            vs = self._vec_sim(q_tokens, doc["tokens"])
            hybrid = 0.7 * bm + 0.3 * (vs * 5.0)
            if hybrid > 0.0:
                scored.append((hybrid, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[dict[str, Any]] = []
        for sc, doc in scored[:top_k]:
            results.append({
                "id": doc["id"],
                "source": doc["source"],
                "heading": doc["heading"],
                "text": doc["text"],
                "score": round(sc, 4),
                "citation": f"[{doc['source']}{' › ' + doc['heading'] if doc['heading'] else ''}]",
            })
        return results


class WorkspaceFolderWatcher:
    """Incremental folder indexer tracking file content hashes per workspace."""

    TEXT_EXTS = {".md", ".txt", ".py", ".json", ".csv", ".rst", ".yaml", ".yml"}

    def __init__(self, rag: MultilingualHybridRAG, folder: Path, workspace: str = "default") -> None:
        self.rag = rag
        self.folder = Path(folder)
        self.workspace = workspace
        self._hashes: dict[str, str] = {}

    def sync(self) -> dict[str, int]:
        import hashlib
        indexed = 0
        removed = 0
        current_files: set[str] = set()
        if self.folder.is_dir():
            for p in sorted(self.folder.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in self.TEXT_EXTS:
                    continue
                rel = p.relative_to(self.folder).as_posix()
                current_files.add(rel)
                raw = p.read_text(encoding="utf-8", errors="ignore")
                digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                if self._hashes.get(rel) != digest:
                    # Remove stale chunks for this source in this workspace
                    self.rag.docs = [
                        d for d in self.rag.docs
                        if not (d.get("source") == rel and d.get("workspace") == self.workspace)
                    ]
                    self.rag.add_document(raw, source=rel, workspace=self.workspace)
                    self._hashes[rel] = digest
                    indexed += 1
        for stale in list(self._hashes.keys()):
            if stale not in current_files:
                self.rag.docs = [
                    d for d in self.rag.docs
                    if not (d.get("source") == stale and d.get("workspace") == self.workspace)
                ]
                del self._hashes[stale]
                removed += 1
        return {"indexed": indexed, "removed": removed, "tracked": len(self._hashes)}


def query_with_citations(query: str, documents: list[dict[str, str]], top_k: int = 3) -> dict[str, Any]:
    """Query multilingual documents and return ranked passages with verifiable [n] source citations."""
    q_toks = set(tokenize_multilingual(query))
    meta: list[dict[str, Any]] = []
    for i, doc in enumerate(documents):
        src = str(doc.get("source") or f"doc_{i + 1}")
        text = str(doc.get("text") or "")
        for ci, ch in enumerate(chunk_structure_aware(text)):
            ch_text = str(ch["text"] if isinstance(ch, dict) else ch)
            ch_toks = set(tokenize_multilingual(ch_text))
            overlap = len(q_toks & ch_toks)
            score = overlap / max(1, len(q_toks))
            meta.append({
                "id": f"{src}#chunk{ci + 1}",
                "source": src,
                "chunk": ci + 1,
                "score": round(float(score), 4),
                "text": ch_text,
            })
    ranked = [m for m in sorted(meta, key=lambda x: x["score"], reverse=True) if m["score"] > 0][:top_k]
    citations = [
        {
            "ref": f"[{rank}]",
            "id": m["id"],
            "source": m["source"],
            "chunk": m["chunk"],
            "score": m["score"],
            "excerpt": m["text"][:240],
        }
        for rank, m in enumerate(ranked, start=1)
    ]
    return {"ok": True, "query": query, "citations": citations, "total_indexed": len(meta)}
