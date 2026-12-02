"""Hybrid semantic vector index: local Ollama neural embeddings with deterministic CRC32 n-gram fallback."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
import zlib
from collections import Counter
from urllib.parse import urlparse

TOKEN_RE = re.compile(r"[a-zA-Z0-9_\u0600-\u06FF]+")


def _stable_bucket(token: str, dims: int) -> int:
    return zlib.crc32(token.encode("utf-8")) % dims


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        return [round(v / norm, 6) for v in vec]
    return vec


def embed_text_local_hash(text: str, dims: int = 256) -> list[float]:
    """Deterministic hashed character/word n-gram embedding (zero external dependencies)."""
    vec = [0.0] * dims
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    counts = Counter(tokens)
    for tok, freq in counts.items():
        vec[_stable_bucket(tok, dims)] += 1.0 + math.log1p(freq)
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                tri = tok[i : i + 3]
                vec[_stable_bucket(tri, dims)] += 0.35
    return _normalize(vec)


def embed_text(text: str, dims: int = 256, embed_url: str | None = None) -> list[float]:
    """Use local Ollama neural embeddings when OMNIEDGE_EMBED_URL is set on localhost; else deterministic fallback."""
    url = embed_url or os.environ.get("OMNIEDGE_EMBED_URL", "").strip()
    if url:
        parsed = urlparse(url)
        if parsed.hostname in ("127.0.0.1", "localhost", "::1"):
            model = os.environ.get("OMNIEDGE_EMBED_MODEL", "nomic-embed-text")
            req = urllib.request.Request(
                url,
                data=json.dumps({"model": model, "prompt": text}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                emb = data.get("embedding")
                if isinstance(emb, list) and emb:
                    return _normalize([float(x) for x in emb])
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError):
                pass
    return embed_text_local_hash(text, dims=dims)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))
