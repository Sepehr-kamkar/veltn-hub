"""Veltn-Core v1.1.0 — vLLM-Style Paged KV-Cache Allocator with Copy-on-Write Prefix Sharing.

Eliminates KV-cache fragmentation by managing a pool of fixed-size physical pages
(`page_size=16` tokens) mapped via per-sequence block tables with reference-counted
Copy-on-Write (CoW) prefix sharing across concurrent requests.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np


class VKPagedKVCache:
    """Block-table Paged KV-Cache pool with Copy-on-Write prefix sharing."""

    def __init__(
        self,
        *,
        n_layer: int,
        n_kv_head: int,
        head_dim: int,
        num_pages: int = 256,
        page_size: int = 16,
    ) -> None:
        self.n_layer = int(n_layer)
        self.n_kv_head = int(n_kv_head)
        self.head_dim = int(head_dim)
        self.kv_dim = self.n_kv_head * self.head_dim
        self.num_pages = int(num_pages)
        self.page_size = int(page_size)

        # Physical pools: [num_pages, n_layer, page_size, n_kv_head, head_dim]
        self.k_pool = np.zeros(
            (self.num_pages, self.n_layer, self.page_size, self.n_kv_head, self.head_dim),
            dtype=np.float32,
        )
        self.v_pool = np.zeros(
            (self.num_pages, self.n_layer, self.page_size, self.n_kv_head, self.head_dim),
            dtype=np.float32,
        )
        self._lock = threading.RLock()
        self._free_pages: list[int] = list(range(self.num_pages - 1, -1, -1))
        self._refcounts: list[int] = [0] * self.num_pages
        self._block_tables: dict[str, list[int]] = {}
        self._seq_lens: dict[str, int] = {}

    def _alloc_page_locked(self) -> int:
        if not self._free_pages:
            raise MemoryError(f"VKPagedKVCache out of physical KV pages (pool={self.num_pages})")
        pid = self._free_pages.pop()
        self._refcounts[pid] = 1
        return pid

    def _release_page_locked(self, pid: int) -> None:
        self._refcounts[pid] -= 1
        if self._refcounts[pid] <= 0:
            self._refcounts[pid] = 0
            self._free_pages.append(pid)

    def create_sequence(self, seq_id: str) -> None:
        with self._lock:
            if seq_id in self._block_tables:
                self.free_sequence(seq_id)
            self._block_tables[seq_id] = []
            self._seq_lens[seq_id] = 0

    def free_sequence(self, seq_id: str) -> None:
        with self._lock:
            pages = self._block_tables.pop(seq_id, [])
            self._seq_lens.pop(seq_id, None)
            for pid in pages:
                self._release_page_locked(pid)

    def fork_prefix(self, src_seq_id: str, dst_seq_id: str) -> int:
        """Zero-copy Copy-on-Write fork of `src_seq_id`'s KV pages into `dst_seq_id`."""
        with self._lock:
            if src_seq_id not in self._block_tables:
                raise KeyError(f"Unknown source sequence: {src_seq_id}")
            if dst_seq_id in self._block_tables:
                self.free_sequence(dst_seq_id)
            src_pages = list(self._block_tables[src_seq_id])
            for pid in src_pages:
                self._refcounts[pid] += 1
            self._block_tables[dst_seq_id] = src_pages
            self._seq_lens[dst_seq_id] = self._seq_lens[src_seq_id]
            return len(src_pages)

    def write_kv(self, seq_id: str, layer: int, pos: int, k_vec: np.ndarray, v_vec: np.ndarray) -> None:
        """Write one token's K/V vector into `seq_id`'s paged table (with automatic CoW on shared pages)."""
        with self._lock:
            if seq_id not in self._block_tables:
                self.create_sequence(seq_id)
            table = self._block_tables[seq_id]
            logical_page = pos // self.page_size
            page_off = pos % self.page_size
            while len(table) <= logical_page:
                table.append(self._alloc_page_locked())

            pid = table[logical_page]
            # Copy-on-Write if this physical page is shared with another sequence
            if self._refcounts[pid] > 1:
                new_pid = self._alloc_page_locked()
                self.k_pool[new_pid] = self.k_pool[pid]
                self.v_pool[new_pid] = self.v_pool[pid]
                self._release_page_locked(pid)
                table[logical_page] = new_pid
                pid = new_pid

            self.k_pool[pid, layer, page_off] = k_vec.reshape(self.n_kv_head, self.head_dim)
            self.v_pool[pid, layer, page_off] = v_vec.reshape(self.n_kv_head, self.head_dim)
            if pos + 1 > self._seq_lens[seq_id]:
                self._seq_lens[seq_id] = pos + 1

    def attend_paged(self, seq_id: str, layer: int, q_vec: np.ndarray, *, n_head: int) -> np.ndarray:
        """Exact online-softmax PagedAttention over `seq_id`'s block table."""
        with self._lock:
            table = list(self._block_tables.get(seq_id, []))
            seq_len = int(self._seq_lens.get(seq_id, 0))
        if seq_len <= 0:
            return np.zeros((n_head, self.head_dim), dtype=np.float32)

        q = q_vec.reshape(n_head, self.head_dim).astype(np.float32, copy=False)
        out = np.zeros((n_head, self.head_dim), dtype=np.float32)
        group_size = max(1, n_head // self.n_kv_head)
        inv_sqrt_hd = 1.0 / math.sqrt(float(self.head_dim))

        for h in range(n_head):
            kvh = min(self.n_kv_head - 1, h // group_size)
            qh = q[h]
            m_run = -1e30
            l_run = 0.0
            acc = np.zeros(self.head_dim, dtype=np.float32)
            for t in range(seq_len):
                pid = table[t // self.page_size]
                poff = t % self.page_size
                kt = self.k_pool[pid, layer, poff, kvh]
                vt = self.v_pool[pid, layer, poff, kvh]
                sc = float(np.dot(qh, kt)) * inv_sqrt_hd
                if sc > m_run:
                    alpha = math.exp(m_run - sc)
                    l_run = l_run * alpha + 1.0
                    acc = acc * alpha + vt
                    m_run = sc
                else:
                    p = math.exp(sc - m_run)
                    l_run += p
                    acc += p * vt
            out[h] = acc / (l_run + 1e-12)
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock:
            used_physical = self.num_pages - len(self._free_pages)
            logical_refs = sum(len(t) for t in self._block_tables.values())
            shared_saved = max(0, logical_refs - used_physical)
            return {
                "num_pages": self.num_pages,
                "page_size": self.page_size,
                "used_physical_pages": used_physical,
                "free_pages": len(self._free_pages),
                "logical_page_refs": logical_refs,
                "cow_pages_saved": shared_saved,
                "active_sequences": len(self._block_tables),
                "pool_bytes": int(self.k_pool.nbytes + self.v_pool.nbytes),
            }
