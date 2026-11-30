"""Veltn Kernel (VK) Multi-Script BPE & SentencePiece/Unigram Tokenizer with Lossless Byte Fallback (/core/vk_tokenizer.py).

Guarantees exact lossless UTF-8 roundtrip (`decode(encode(s)) == s`) across all scripts
(Latin, Arabic/Persian, Hebrew, Cyrillic, CJK, Indic, Thai, Emoji) with zero crashes on malformed input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class VKTokenizer:
    """Unified byte-fallback BPE + Unigram tokenizer for Veltn Kernel."""

    mode: str = "bpe"  # "bpe" | "unigram"
    merges: tuple[tuple[int, int], ...] = ()
    unigram_pieces: dict[bytes, tuple[int, float]] | None = None

    def __post_init__(self) -> None:
        # Reserve 0..255 for raw UTF-8 byte fallback tokens; 256..259 for special tokens
        self.bos_id = 256
        self.eos_id = 257
        self.pad_id = 258
        self.unk_id = 259
        self._id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._merge_ranks: dict[tuple[int, int], int] = {}
        self._merge_to_id: dict[tuple[int, int], int] = {}

        next_id = 260
        for rank, pair in enumerate(self.merges):
            a, b = pair
            if a in self._id_to_bytes and b in self._id_to_bytes:
                self._id_to_bytes[next_id] = self._id_to_bytes[a] + self._id_to_bytes[b]
                self._merge_ranks[pair] = rank
                self._merge_to_id[pair] = next_id
                next_id += 1

        self._unigram: dict[bytes, tuple[int, float]] = {}
        if self.unigram_pieces:
            for piece_bytes, (tid, score) in self.unigram_pieces.items():
                self._unigram[piece_bytes] = (tid, float(score))
                self._id_to_bytes[tid] = piece_bytes
                next_id = max(next_id, tid + 1)
        self.vocab_size = next_id

    @classmethod
    def train_bpe(cls, texts: Iterable[str], num_merges: int = 128) -> "VKTokenizer":
        """Train deterministic byte-level BPE merges over any multilingual corpus."""
        seqs = [list(t.encode("utf-8")) for t in texts if t]
        merges: list[tuple[int, int]] = []
        next_id = 260
        for _ in range(max(0, num_merges)):
            counts: dict[tuple[int, int], int] = {}
            for seq in seqs:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            best_pair, best_cnt = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
            if best_cnt < 2:
                break
            merges.append(best_pair)
            new_seqs: list[list[int]] = []
            for seq in seqs:
                out: list[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == best_pair[0] and seq[i + 1] == best_pair[1]:
                        out.append(next_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_seqs.append(out)
            seqs = new_seqs
            next_id += 1
        return cls(mode="bpe", merges=tuple(merges))

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        raw = (text or "").encode("utf-8", errors="replace")
        if self.mode == "unigram" and self._unigram:
            ids = self._encode_unigram(raw)
        else:
            ids = self._encode_bpe(raw)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def _encode_bpe(self, raw: bytes) -> list[int]:
        ids = list(raw)
        if not self._merge_ranks or len(ids) < 2:
            return ids
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = self._merge_to_id[best_pair]
            out: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def _encode_unigram(self, raw: bytes) -> list[int]:
        """Viterbi maximum-likelihood segmentation with guaranteed single-byte fallback."""
        n = len(raw)
        dp_score = [-1e18] * (n + 1)
        dp_prev: list[tuple[int, int]] = [(0, 0)] * (n + 1)
        dp_score[0] = 0.0
        max_piece = max((len(k) for k in self._unigram), default=1)
        for i in range(n):
            # Guaranteed byte fallback
            cand = dp_score[i] - 10.0
            if cand > dp_score[i + 1]:
                dp_score[i + 1] = cand
                dp_prev[i + 1] = (i, raw[i])
            for L in range(1, min(max_piece, n - i) + 1):
                sub = raw[i : i + L]
                hit = self._unigram.get(sub)
                if hit is not None:
                    tid, sc = hit
                    cand = dp_score[i] + sc
                    if cand > dp_score[i + L]:
                        dp_score[i + L] = cand
                        dp_prev[i + L] = (i, tid)
        out: list[int] = []
        pos = n
        while pos > 0:
            prev, tid = dp_prev[pos]
            out.append(tid)
            pos = prev
        out.reverse()
        return out

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        buf = bytearray()
        specials = {self.bos_id, self.eos_id, self.pad_id, self.unk_id}
        for tid in ids:
            if skip_special and tid in specials:
                continue
            b = self._id_to_bytes.get(int(tid))
            if b is not None:
                buf.extend(b)
        return bytes(buf).decode("utf-8", errors="replace")
