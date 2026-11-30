"""Tests for Veltn-Core v1.0.1 Drop-In OpenAI Proxy, Public Benchmarks & GitHub Release Readiness."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from benchmarks.run_all import run_all as run_benchmarks
from core.veltn_context_compressor import VeltnPrefixSafeContextCompressor
from core.veltn_native import VeltnNativeCore
from core.veltn_openai_proxy import VeltnOpenAIProxy
from core.veltn_rtk_compressor import VeltnRTKCompressor
from core.veltn_settings import VeltnGlobalSettings


class _StubCache:
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def get(self, k: str):
        return self._store.get(k)

    def put(self, k: str, v: str) -> None:
        self._store[k] = v


class _StubRelay:
    def __init__(self) -> None:
        self.calls = 0

    def relay_and_merge(self, prompt: str, system_context: str = "", is_offline: bool = False, include_local: bool = True):
        self.calls += 1
        return {"ok": True, "text": f"Echo: {prompt[:40]} (ctx_len={len(system_context)})"}


class TestVeltnOpenAIProxyAndBenchmarks(unittest.TestCase):
    def test_openai_proxy_list_models_compress_and_o1_cache(self) -> None:
        native = VeltnNativeCore()
        with tempfile.TemporaryDirectory() as td:
            settings = VeltnGlobalSettings(data_dir=Path(td))
            rtk = VeltnRTKCompressor(data_dir=Path(td), settings=settings)
            comp = VeltnPrefixSafeContextCompressor(native_core=native, rtk_compressor=rtk)
            relay = _StubRelay()
            cache = _StubCache()
            orch = SimpleNamespace(
                veltn=SimpleNamespace(native=native, rtk=rtk, context_compressor=comp, relay=relay, semantic_cache=cache),
                agent_ecosystem=None,
            )
            proxy = VeltnOpenAIProxy(orch)

            models = proxy.list_models()
            self.assertEqual(models["object"], "list")
            ids = [m["id"] for m in models["data"]]
            self.assertIn("veltn-auto", ids)
            self.assertIn("veltn-local", ids)

            bulky_hist = ("Repeated verbose CI log line without signal.\n" * 50) + "KEY_ERR: line 99 failed\n"
            req = {
                "model": "veltn-auto",
                "messages": [
                    {"role": "system", "content": "You are Veltn Senior Engineer."},
                    {"role": "assistant", "content": bulky_hist},
                    {"role": "user", "content": "What failed?"},
                ],
            }
            r1 = proxy.chat_completions(req)
            self.assertEqual(r1["object"], "chat.completion")
            self.assertTrue(r1["x_veltn"]["applied"])
            self.assertTrue(r1["x_veltn"]["prefix_preserved"])
            self.assertGreater(r1["x_veltn"]["tokens_saved"], 50)
            self.assertFalse(r1["x_veltn"]["cache_hit"])
            self.assertEqual(relay.calls, 1)

            # Second identical call hits O(1) cache ($0 cost, relay not called again!)
            r2 = proxy.chat_completions(req)
            self.assertTrue(r2["x_veltn"]["cache_hit"])
            self.assertEqual(relay.calls, 1)

    def test_public_benchmark_suite_and_github_release_files(self) -> None:
        rep = run_benchmarks()
        self.assertEqual(rep["version"], "1.1.0")
        self.assertEqual(rep["kernel"]["kernels_exported"], 39)
        self.assertGreater(rep["rtk_pytest_savings_pct"], 80.0)
        self.assertTrue(rep["prefix_cache_preserved"])

        for rel in (".github/workflows/ci.yml", ".gitignore", "LICENSE", "README.md", "ui/routes_v1_proxy.py"):
            self.assertTrue(Path(rel).is_file(), f"Missing release file: {rel}")


if __name__ == "__main__":
    unittest.main()
