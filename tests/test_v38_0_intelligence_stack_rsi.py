"""Tests for Veltn Core v1.0.1 — 6-Tier Intelligence Stack (AI -> AGI -> ASI -> Agents -> Self-Evolving -> Bounded RSI)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from core.veltn_engine import VeltnUnifiedEngine
from core.veltn_rsi import VeltnRSIEngine
from core.veltn_self_healer import VeltnSerialSelfHealer
from core.version import VERSION


class TestVeltnV38IntelligenceStackRSI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        dummy_orch = SimpleNamespace(
            setup_engine=SimpleNamespace(data_dir=root, load_state=lambda: {"model_ready": False}),
            hardware=SimpleNamespace(cpu_cores=8, total_ram_gb=16.0, total_ram_mb=16384, available_ram_mb=12000, cpu_arch="x86_64", accelerators=[], unified_memory=False),
            policy=SimpleNamespace(allow_network=False),
            registry=SimpleNamespace(list_models=lambda: []),
            ai_connections=None,
            storage=None,
        )
        self.engine = VeltnUnifiedEngine(dummy_orch)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_version_and_six_tier_intelligence_stack(self) -> None:
        self.assertEqual(VERSION, "1.1.0")
        st = self.engine.rsi.status()
        codes = [t["code"] for t in st["intelligence_stack"]]
        self.assertEqual(codes, ["AI", "AGI", "ASI", "AGENTS", "SELF_EVOLVING", "RSI"])
        self.assertIn("firewall/auth.py", st["protected_security_files"])

    def test_fitness_benchmark_and_bounded_rsi_generation_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            (tr / "pyproject.toml").write_text("[project]\nname='rsi-test'\n", encoding="utf-8")
            (tr / "core").mkdir()
            target_py = tr / "core" / "calc.py"
            target_py.write_text("def double(x):\n    return (x * 2\n", encoding="utf-8")  # intentional syntax gap

            self.engine.self_healer = VeltnSerialSelfHealer(self.engine, repo_root=tr)
            rsi = VeltnRSIEngine(self.engine, data_dir=tr / "data", repo_root=tr)

            before = rsi.measure_fitness()
            self.assertEqual(before["code_gaps"], 1)

            def _mock_complete(prompt: str, system_context: str = "", is_offline: bool = False):
                return True, json.dumps({"file": "core/calc.py", "old": "return (x * 2", "new": "return (x * 2)"}), "Veltn"

            self.engine.fusion.complete_text = _mock_complete  # type: ignore[method-assign]
            cycle = rsi.run_rsi_cycle(objective="Fix syntax gap", max_generations=1, is_offline=True, background=False)
            self.assertTrue(cycle["ok"])
            self.assertGreater(cycle["final_fitness"], cycle["baseline_fitness"])
            self.assertTrue(cycle["generations"][0]["promoted"])
            self.assertEqual(rsi.status()["current_generation"], 1)

    def test_ui_renders_six_tier_rsi_controls(self) -> None:
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn('id="veltnRsiCard"', html)
        self.assertIn("runVeltnRSI()", html)
        self.assertIn("measureVeltnFitness()", html)
        self.assertIn(">Veltn v1.0<", html)


    def test_neural_persian_voice_engine_and_mute_controls(self) -> None:
        from core.veltn_voice_tts import clean_speech_text, detect_language_code, pick_neural_voice
        self.assertEqual(detect_language_code("سلام، امروز چطور می‌تونم کمکت کنم؟"), "fa")
        self.assertEqual(detect_language_code("Hello, how can I help you today?"), "en")
        self.assertEqual(detect_language_code("Bonjour, merci beaucoup pour votre aide"), "fr")
        self.assertEqual(detect_language_code("Guten Tag, ich bin Veltn und helfe dir"), "de")
        self.assertEqual(detect_language_code("Hola, gracias por tu ayuda"), "es")
        self.assertEqual(detect_language_code("Merhaba, bugün nasılsın?"), "tr")
        self.assertEqual(detect_language_code("Привет, как дела?"), "ru")
        self.assertEqual(detect_language_code("こんにちは、元気ですか？"), "ja")
        v_fa, l_fa = pick_neural_voice("سلام دوست من")
        self.assertEqual(v_fa, "fa-IR-DilaraNeural")
        self.assertEqual(l_fa, "fa")
        v_male, _ = pick_neural_voice("سلام", voice_preset="fa-male")
        self.assertEqual(v_male, "fa-IR-FaridNeural")
        self.assertEqual(clean_speech_text("**سلام** `کد` [لینک](https://veltn.com)"), "سلام کد لینک")
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("/api/veltn/voice/speak", html)
        self.assertNotIn("voiceLangSelect", html)
        self.assertNotIn("voicePersonaSelect", html)
        self.assertIn("Mic Muted", html)
        self.assertIn("voice_fast: Boolean(liveVoice)", html)


    def test_global_settings_persistence_and_local_executor(self) -> None:
        from engine.source_repair import build_repo_manifest, select_sources
        # Manifest must prioritize core/veltn_voice_tts.py so Veltn NEVER claims voice modules are missing
        repo_root = Path(__file__).resolve().parents[1]
        man = build_repo_manifest(repo_root, max_entries=80)
        self.assertIn("core/veltn_voice_tts.py", man)
        sel = select_sources(repo_root, "مشکل صدا و تشخیص زبان فارسی را برطرف کن")
        self.assertIn("core/veltn_voice_tts.py", sel)
        # Persistent settings round-trip
        saved = self.engine.settings.update({"allow_shell_execution": True, "allow_auto_release_build": True})
        self.assertTrue(saved["allow_shell_execution"])
        self.assertTrue((self.engine.settings.path).is_file())
        # UI has Save Settings button & Execution Permissions card
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("saveVeltnGlobalSettings()", html)
        self.assertIn('id="veltnGlobalSettingsCard"', html)
        self.assertIn("/api/veltn/execute-action", html)


    def test_cross_platform_shell_docker_and_safety_guard(self) -> None:
        env = self.engine.executor.detect_environment()
        self.assertIn(env["os"], ("Linux", "Windows", "Darwin"))
        res = self.engine.executor.run_shell_command("python3 --version")
        self.assertTrue(res["ok"])
        self.assertIn("Python", res["stdout"] + res["stderr"])
        # Destructive command must be blocked
        bad = self.engine.executor.run_shell_command("rm -rf /")
        self.assertFalse(bad["ok"])
        # Docker & Linux launcher files exist
        repo_root = Path(__file__).resolve().parents[1]
        self.assertTrue((repo_root / "Dockerfile").is_file())
        self.assertTrue((repo_root / "docker-compose.yml").is_file())
        self.assertTrue((repo_root / "start_veltn.sh").is_file())


if __name__ == "__main__":
    unittest.main()
