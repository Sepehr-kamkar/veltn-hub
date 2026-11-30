"""Veltn-Core v1.1.0 tests: Paged KV-Cache (CoW Prefix Sharing + PagedAttention) & CUDA/Metal GPU Backend."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from core.vk_gpu_backend import CUDA_SRC, METAL_HOST_SRC, METAL_SRC, get_vk_gpu_manager
from core.vk_paged_kv import VKPagedKVCache


class TestV110GPUAndPagedKV(unittest.TestCase):
    def test_paged_kv_cache_cow_prefix_sharing_and_exact_attention_parity(self) -> None:
        rng = np.random.default_rng(110)
        n_layer, n_head, n_kv_head, head_dim = 2, 4, 2, 16
        cache = VKPagedKVCache(n_layer=n_layer, n_kv_head=n_kv_head, head_dim=head_dim, num_pages=64, page_size=16)

        # Write a 40-token shared system prompt into seq_base (occupies 3 physical pages: 16 + 16 + 8)
        prefix_len = 40
        k_ref = rng.normal(0.0, 0.5, size=(prefix_len + 10, n_kv_head, head_dim)).astype(np.float32)
        v_ref = rng.normal(0.0, 0.5, size=(prefix_len + 10, n_kv_head, head_dim)).astype(np.float32)

        cache.create_sequence("seq_base")
        for pos in range(prefix_len):
            cache.write_kv("seq_base", 0, pos, k_ref[pos], v_ref[pos])

        st0 = cache.stats()
        self.assertEqual(st0["used_physical_pages"], 3)
        self.assertEqual(st0["cow_pages_saved"], 0)

        # Fork 7 concurrent child sequences sharing the 40-token prefix (ZERO new physical pages!)
        for i in range(7):
            shared = cache.fork_prefix("seq_base", f"child_{i}")
            self.assertEqual(shared, 3)

        st_fork = cache.stats()
        self.assertEqual(st_fork["used_physical_pages"], 3)
        self.assertEqual(st_fork["cow_pages_saved"], 21)  # 7 children * 3 pages saved!

        # Child 0 diverges on token 40..49 -> triggers CoW ONLY on page 2 + allocates page 3 (leaves pages 0 & 1 shared!)
        k_div = rng.normal(0.0, 0.5, size=(10, n_kv_head, head_dim)).astype(np.float32)
        v_div = rng.normal(0.0, 0.5, size=(10, n_kv_head, head_dim)).astype(np.float32)
        for j in range(10):
            cache.write_kv("child_0", 0, prefix_len + j, k_div[j], v_div[j])

        # Verify exact PagedAttention parity vs dense NumPy softmax attention on child_0 (50 tokens) and child_1 (40 tokens)
        q = rng.normal(0.0, 0.5, size=(n_head, head_dim)).astype(np.float32)
        out_c0 = cache.attend_paged("child_0", 0, q, n_head=n_head)
        k_c0 = np.concatenate([k_ref[:prefix_len], k_div], axis=0)
        v_c0 = np.concatenate([v_ref[:prefix_len], v_div], axis=0)

        expected_c0 = np.zeros_like(out_c0)
        for h in range(n_head):
            kvh = h // (n_head // n_kv_head)
            scores = (k_c0[:, kvh, :] @ q[h]) / math.sqrt(head_dim)
            scores = scores - np.max(scores)
            probs = np.exp(scores) / np.sum(np.exp(scores))
            expected_c0[h] = probs @ v_c0[:, kvh, :]
        self.assertLess(float(np.max(np.abs(out_c0 - expected_c0))), 1e-5)

        # Verify child_1 was completely untouched by child_0's CoW divergence!
        out_c1 = cache.attend_paged("child_1", 0, q, n_head=n_head)
        expected_c1 = np.zeros_like(out_c1)
        for h in range(n_head):
            kvh = h // (n_head // n_kv_head)
            scores = (k_ref[:prefix_len, kvh, :] @ q[h]) / math.sqrt(head_dim)
            scores = scores - np.max(scores)
            probs = np.exp(scores) / np.sum(np.exp(scores))
            expected_c1[h] = probs @ v_ref[:prefix_len, kvh, :]
        self.assertLess(float(np.max(np.abs(out_c1 - expected_c1))), 1e-5)

        # Free all sequences -> 100% of physical pages returned to free pool (zero leaks!)
        cache.free_sequence("seq_base")
        for i in range(7):
            cache.free_sequence(f"child_{i}")
        st_end = cache.stats()
        self.assertEqual(st_end["used_physical_pages"], 0)
        self.assertEqual(st_end["free_pages"], 64)

    def test_gpu_kernel_sources_and_honest_cpu_fallback_status(self) -> None:
        self.assertTrue(CUDA_SRC.is_file())
        self.assertTrue(METAL_SRC.is_file())
        self.assertTrue(METAL_HOST_SRC.is_file())

        cuda_txt = CUDA_SRC.read_text(encoding="utf-8")
        for sym in (
            "vk_cuda_q8_0_matvec_kernel",
            "vk_cuda_q4_k_matvec_kernel",
            "vk_cuda_q6_k_matvec_kernel",
            "vk_cuda_paged_flash_attn_kernel",
            "vk_cuda_device_count",
            "vk_cuda_matvec_ggml_typed",
        ):
            self.assertIn(sym, cuda_txt)

        metal_txt = METAL_SRC.read_text(encoding="utf-8")
        for sym in (
            "vk_metal_q8_0_matvec",
            "vk_metal_q4_k_matvec",
            "vk_metal_q6_k_matvec",
            "vk_metal_paged_flash_attn_f32",
        ):
            self.assertIn(sym, metal_txt)

        st = get_vk_gpu_manager().status()
        self.assertIn(st["active_backend"], ("cpu", "cuda", "metal"))
        self.assertTrue(st["toolchains"]["cuda_source_present"])
        self.assertTrue(st["toolchains"]["metal_source_present"])
        if st["active_backend"] == "cpu":
            self.assertFalse(st["gpu_runtime_verified"])


if __name__ == "__main__":
    unittest.main()
