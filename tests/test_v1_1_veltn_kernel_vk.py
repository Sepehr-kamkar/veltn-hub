"""Tests for Track B: Veltn Kernel (VK) GGUF Parser, Multi-Script Tokenizer, Forward Pass, Parity, & Auto-Selector."""

from __future__ import annotations

import struct
import tempfile
import threading
import unittest
from pathlib import Path

from core.veltn_vk_engine import (
    SUPPORTED_VK_ARCHITECTURES,
    VKModelConfig,
    VKTransformerEngine,
    benchmark_vk_synthetic_decode,
    get_vk_lib,
)
from core.vk_parity import run_all_parity_checks
from core.vk_selector import VKBackendSelector
from core.vk_tokenizer import VKTokenizer


def _build_minimal_gguf_v3(arch: str = "llama") -> bytes:
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version 3
    buf.extend(struct.pack("<Q", 0))  # tensor_count = 0
    buf.extend(struct.pack("<Q", 1))  # kv_count = 1
    k = b"general.architecture"
    v = arch.encode("utf-8")
    buf.extend(struct.pack("<Q", len(k)))
    buf.extend(k)
    buf.extend(struct.pack("<I", 8))  # STRING
    buf.extend(struct.pack("<Q", len(v)))
    buf.extend(v)
    return bytes(buf)


class TestTrackBVeltnKernelVK(unittest.TestCase):
    def test_bounds_checked_c_gguf_parser_valid_and_malicious(self) -> None:
        lib = get_vk_lib()
        if not lib.available:
            self.skipTest(f"No C compiler available for on-demand VK build: {lib.build_info.get('error')}")

        ok = lib.parse_gguf_bytes(_build_minimal_gguf_v3("qwen2"))
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["version"], 3)
        self.assertEqual(ok["arch"], "qwen2")

        # Malformed / truncated / overflow GGUF buffers must be rejected cleanly
        self.assertFalse(lib.parse_gguf_bytes(b"GGUF\x03\x00\x00\x00")["ok"])
        self.assertFalse(lib.parse_gguf_bytes(b"BAD!" + b"\x00" * 32)["ok"])
        overflow = b"GGUF" + struct.pack("<IQQ", 3, 2**63, 2**63)
        self.assertFalse(lib.parse_gguf_bytes(overflow)["ok"])

    def test_multiscript_bpe_and_unigram_lossless_roundtrip(self) -> None:
        samples = [
            "Hello Veltn Kernel v1.1!",
            "سلام ولتن کرنل فارسی!",
            "مرحبا بالعالم العربي",
            "你好世界，本地推理引擎",
            "こんにちは世界・日本語",
            "안녕하세요 한국어 테스트",
            "नमस्ते दुनिया हिन्दी",
            "สวัสดีภาษาไทย",
            "Привет мир на русском",
            "שלום עולם",
            "Emoji test 🚀🔥✨",
        ]
        bpe = VKTokenizer.train_bpe(samples, num_merges=40)
        for s in samples:
            ids = bpe.encode(s, add_bos=True, add_eos=True)
            self.assertEqual(bpe.decode(ids), s, f"BPE roundtrip failed for: {s}")

        uni = VKTokenizer(
            mode="unigram",
            unigram_pieces={
                "Hello".encode("utf-8"): (300, -1.0),
                "سلام".encode("utf-8"): (301, -1.0),
                "世界".encode("utf-8"): (302, -1.0),
            },
        )
        for s in samples:
            self.assertEqual(uni.decode(uni.encode(s)), s, f"Unigram roundtrip failed for: {s}")

    def test_vk_forward_pass_parity_and_features(self) -> None:
        results = run_all_parity_checks(write_doc=False)
        self.assertEqual(len(results), len(SUPPORTED_VK_ARCHITECTURES))
        for r in results:
            self.assertTrue(r["vk_verified"], f"Parity failed for {r['arch']}: {r}")

        # Test logprobs, grammar/mask constraint, continuous batching, and 1-token cancel
        eng = VKTransformerEngine(VKModelConfig(arch="llama", quant="q8_0"))
        out = eng.generate([1, 2, 3], max_new_tokens=6, return_logprobs=True, allowed_token_mask={10, 20, 30})
        self.assertEqual(len(out["tokens"]), 6)
        self.assertTrue(all(t in {10, 20, 30} for t in out["tokens"]))
        self.assertEqual(len(out["logprobs"]), 6)

        cancel = threading.Event()
        cancel.set()
        out_c = eng.generate([1, 2, 3], max_new_tokens=10, cancel_event=cancel)
        self.assertTrue(out_c["cancelled"])
        self.assertEqual(len(out_c["tokens"]), 0)

        batch = eng.generate_batch([[1, 2], [3, 4, 5]], max_new_tokens=4)
        self.assertEqual(len(batch), 2)
        self.assertEqual(len(batch[0]["tokens"]), 4)
        self.assertEqual(len(batch[1]["tokens"]), 4)

        bench = benchmark_vk_synthetic_decode()
        self.assertGreater(bench["decode_tok_s"], 0.0)

    def test_measurement_driven_backend_auto_selector(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sel = VKBackendSelector(Path(td))
            # Unverified VK -> MUST NOT pick VK even if faster
            r1 = sel.select_backend("llama3-8b", vk_verified=False, vk_tok_s=100.0, llamacpp_tok_s=50.0)
            self.assertEqual(r1["chosen_backend"], "llama.cpp")
            # Verified VK but <5% faster -> MUST keep llama.cpp
            r2 = sel.select_backend("llama3-8b", vk_verified=True, vk_tok_s=51.5, llamacpp_tok_s=50.0)
            self.assertEqual(r2["chosen_backend"], "llama.cpp")
            # Verified VK and >=5% faster -> picks VK and caches it
            r3 = sel.select_backend("llama3-8b", vk_verified=True, vk_tok_s=55.0, llamacpp_tok_s=50.0)
            self.assertEqual(r3["chosen_backend"], "vk")
            cached = sel.get_cached_selection("llama3-8b")
            self.assertIsNotNone(cached)
            self.assertEqual(cached["chosen_backend"], "vk")


if __name__ == "__main__":
    unittest.main()
