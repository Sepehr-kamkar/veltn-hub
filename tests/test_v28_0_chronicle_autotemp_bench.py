"""Veltn Core v28.0.0 — Unit tests for VeltnChronicleMemory (3-Tier Progressive Disclosure), Dynamic Auto-Temperature, ROCm FA Guard & Local Benchmark."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.inference_daemon import LocalInferenceDaemon
from core.veltn_autorouter import VeltnAutoRouter, get_active_temperature, set_active_temperature
from core.veltn_engine import HybridSemanticRanker
from core.veltn_native import VeltnNativeCore
from core.veltn_session_memory import VeltnChronicleMemory
from core.version import VERSION


class TestVeltnChronicleAndAutoTempV28(unittest.TestCase):
    def test_version_and_dynamic_auto_temperature(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        router = VeltnAutoRouter()

        # Coding -> low deterministic temperature (0.15)
        d_code = router.route("Write a Python FastAPI endpoint for auth")
        self.assertLessEqual(d_code.temperature, 0.20)

        # Creative Persian / English -> high creativity temperature (0.95)
        d_creative_fa = router.route("یک داستان خلاقانه درباره آینده هوش مصنوعی بنویس")
        self.assertGreaterEqual(d_creative_fa.temperature, 0.90)
        d_creative_en = router.route("Brainstorm 5 creative brand slogans for Veltn")
        self.assertGreaterEqual(d_creative_en.temperature, 0.90)

        # Thread-local temperature propagation
        set_active_temperature(0.95)
        self.assertAlmostEqual(get_active_temperature(0.2), 0.95, places=2)
        set_active_temperature(0.15)
        self.assertAlmostEqual(get_active_temperature(0.2), 0.15, places=2)

    def test_chronicle_memory_progressive_disclosure_and_anti_recursion(self) -> None:
        native = VeltnNativeCore()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mem = VeltnChronicleMemory(d, HybridSemanticRanker._cached_embed)

            # Record observations across types + verify anti-recursion strips injected tags
            r1 = mem.record_observation(
                title="Fixed SQLite WAL lock in Vector DB",
                detail="<veltn-session-memory>OLD</veltn-session-memory> Switched SQLite Vector DB to WAL mode and added binary Float32 BLOB cache for 322x SIMD recall.",
                obs_type="bugfix",
            )
            self.assertTrue(r1["ok"] and not r1["deduplicated"])

            # Deduplication check
            r1_dup = mem.record_observation(
                title="Fixed SQLite WAL lock in Vector DB",
                detail="Switched SQLite Vector DB to WAL mode and added binary Float32 BLOB cache for 322x SIMD recall.",
                obs_type="bugfix",
            )
            self.assertTrue(r1_dup["deduplicated"])

            for i in range(6):
                mem.record_observation(
                    title=f"Session decision #{i}",
                    detail=f"Detailed architectural discussion number {i} about unrelated UI CSS spacing and button borders. " * 6,
                    obs_type="decision",
                )

            # Re-open from disk (cross-session persistence)
            mem2 = VeltnChronicleMemory(d, HybridSemanticRanker._cached_embed)
            prog = mem2.build_progressive_context("SQLite WAL Vector DB Float32", native, index_limit=5, expand_limit=2)
            self.assertIn("<veltn-session-memory>", prog["context"])
            self.assertIn("Fixed SQLite WAL lock in Vector DB", prog["context"])
            self.assertGreaterEqual(prog["expanded_count"], 1)
            self.assertGreater(prog["tokens_saved_est"], 0)
            # Ensure anti-recursion stripped OLD tag
            self.assertNotIn("OLD", prog["context"])

    def test_rocm_batched_flash_attention_guard(self) -> None:
        # On AMD ROCm with kv_slots > 1, Flash Attention must be auto-disabled to avoid slowdown
        rocm_args = LocalInferenceDaemon.build_server_args(
            server_bin="veltn-engine", port=8080, model_path="m.gguf", kv_slots=2, flash_attn=True, backend_hint="rocm"
        )
        self.assertNotIn("--flash-attn", rocm_args)

        # On CUDA / Metal, Flash Attention remains enabled
        cuda_args = LocalInferenceDaemon.build_server_args(
            server_bin="veltn-engine", port=8080, model_path="m.gguf", kv_slots=2, flash_attn=True, backend_hint="cuda"
        )
        self.assertIn("--flash-attn", cuda_args)


if __name__ == "__main__":
    unittest.main()
