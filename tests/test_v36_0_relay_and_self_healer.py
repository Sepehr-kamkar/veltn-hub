"""Tests for Veltn Core v1.0.1 — Smart Multi-Model Relay, Best-Path Routing & Serial Background Self-Healer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from core.veltn_engine import VeltnUnifiedEngine
from core.veltn_self_healer import VeltnSerialSelfHealer
from core.version import VERSION


class TestVeltnV36RelayAndSelfHealer(unittest.TestCase):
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

    def test_version_and_relay_path_classification(self) -> None:
        self.assertEqual(VERSION, "1.1.0")
        self.assertEqual(self.engine.relay.classify_best_path("خودت را ارتقا بده"), "self_upgrade")
        self.assertEqual(self.engine.relay.classify_best_path("Write a Python function def fib(n)"), "coding")
        self.assertEqual(self.engine.relay.classify_best_path("سرچ کن قیمت جدید"), "research")
        self.assertEqual(self.engine.relay.classify_best_path("solve integral of x^2"), "math")

    def test_smart_relay_parallel_compare_and_select_best(self) -> None:
        weak = "no idea"
        medium = "Use def sq(x): return x*x"
        strong = (
            "1. Define the function clearly.\n"
            "2. Verify with an assertion:\n"
            "```python\ndef sq(x):\n    return x * x\nassert sq(4) == 16\n```\n"
            "3. Therefore, sq(4) returns 16."
        )
        res = self.engine.relay.relay_and_merge(
            "Write a Python function sq(x) and verify sq(4)==16",
            extra_generators=[
                ("online_a", lambda: weak),
                ("pool_b", lambda: medium),
                ("local_c", lambda: strong),
            ],
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["task_path"], "coding")
        self.assertEqual(res["merged_count"], 3)
        self.assertEqual(res["winner"], "local_c")
        self.assertIn("assert sq(4) == 16", res["text"])

    def test_serial_self_healer_scans_real_repo_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        healer = VeltnSerialSelfHealer(self.engine, repo_root=repo_root)
        scan = healer.scan_system_gaps()
        self.assertTrue(scan["ok"])
        self.assertGreater(scan["total_files_scanned"], 100)
        code_gaps = [g for g in scan["gaps"] if g["category"] in ("python_syntax", "json_config", "ui_handler")]
        self.assertEqual(code_gaps, [], f"Unexpected code/UI gaps found: {code_gaps}")

    def test_serial_self_healer_detects_and_fixes_gaps_serially(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            (tr / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
            (tr / "core").mkdir()
            broken_py = tr / "core" / "broken.py"
            broken_py.write_text("def ok():\n    return (1 + 2\n", encoding="utf-8")
            broken_json = tr / "core" / "cfg.json"
            broken_json.write_text('{"valid": tru}', encoding="utf-8")

            # Mock fusion.complete_text to return exact valid JSON patches for each broken file
            def _mock_complete(prompt: str, system_context: str = "", is_offline: bool = False):
                if "core/broken.py" in prompt:
                    return True, json.dumps({"file": "core/broken.py", "old": "return (1 + 2", "new": "return (1 + 2)"}), "Veltn"
                if "core/cfg.json" in prompt:
                    return True, json.dumps({"file": "core/cfg.json", "old": "tru", "new": "true"}), "Veltn"
                return False, "", "Veltn"

            self.engine.fusion.complete_text = _mock_complete  # type: ignore[method-assign]
            healer = VeltnSerialSelfHealer(self.engine, repo_root=tr)
            res = healer.run_serial_heal(max_fixes=5, is_offline=True, background=False)
            self.assertTrue(res["ok"])
            st = res["state"]
            self.assertEqual(st["status"], "completed")
            self.assertIn("core/broken.py", st["fixed"])
            self.assertIn("core/cfg.json", st["fixed"])
            # Confirm both files are now valid and backups exist
            self.assertIn("return (1 + 2)", broken_py.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(broken_json.read_text(encoding="utf-8")), {"valid": True})
            self.assertTrue((tr / "core" / "broken.py.bak").is_file())

    def test_ui_has_hybrid_download_and_self_healer_controls(self) -> None:
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("⬇️ Download Local GGUF Model", html)
        self.assertIn('id="veltnSelfHealerCard"', html)
        self.assertIn("scanVeltnGaps()", html)
        self.assertIn("runVeltnSerialHealer()", html)
        self.assertIn(">Veltn v1.0<", html)


    def test_natural_language_auto_model_switch_and_clean_file_input(self) -> None:
        sw = self.engine.relay.maybe_auto_switch_model("سوییچ کن به DeepSeek")
        self.assertTrue(sw["switched"])
        self.assertIn("deepseek", sw["model_id"].lower())
        html = Path("ui/index.html").read_text(encoding="utf-8")
        # Fixed duplicate type="text" type="file" on chatAttachment
        self.assertIn('<input type="file" id="chatAttachment"', html)
        self.assertNotIn('id="chatAttachment" type="file"', html)
        # Auto self-repair & self-programming active without manual workflow dropdown
        self.assertIn("autoSelfRepair", html)
        self.assertIn("Manual Override (Auto-Managed)", html)


    def test_strict_intent_router_no_code_on_hard_drive_and_live_voice(self) -> None:
        from core.veltn_intent import VeltnIntentRouter
        # "بهترین هارد چیست" must be web_search — NEVER coding!
        self.assertEqual(VeltnIntentRouter.classify("بهترین هارد چیست؟"), "web_search")
        self.assertEqual(VeltnIntentRouter.classify("یک عکس بساز از یک کوه برفی"), "image_gen")
        self.assertEqual(VeltnIntentRouter.classify("یک ویدیو بساز از طلوع خورشید"), "video_gen")
        self.assertEqual(VeltnIntentRouter.classify("یک کد پایتون بنویس برای مرتب سازی"), "coding")
        self.assertEqual(VeltnIntentRouter.classify("سلام حالت چطوره؟"), "general_qa")
        # Non-coding intent must NOT inject coding skills or coding sandbox prompt
        fused = self.engine.fusion.build_unified_context("بهترین هارد چیست؟", intent="web_search")
        self.assertIn("Do NOT output Python or any programming code", fused["system_context"])
        # Live Voice uses Web SpeechRecognition and preserves clean icon buttons
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("startBrowserSpeechRecognition", html)
        self.assertIn("window.SpeechRecognition || window.webkitSpeechRecognition", html)
        self.assertIn("payload.generated_media", html)


    def test_smart_chat_titles_pin_rename_and_delete(self) -> None:
        from memory.sqlite_memory import SQLiteMemoryEngine
        with tempfile.TemporaryDirectory() as td:
            mem = SQLiteMemoryEngine(Path(td) / "mem.db")
            self.assertEqual(mem.smart_generate_title("سلام لطفا بهترین هارد اکسترنال را معرفی کن"), "بهترین هارد اکسترنال را معرفی کن")
            self.assertEqual(mem.smart_generate_title("Hi please compare NVMe SSD drives"), "compare NVMe SSD drives")
            mem.append_history("admin", "user", "سلام بهترین هارد چیست؟", workspace_id="ws:admin", conversation_id="chat-1")
            mem.append_history("admin", "user", "کد پایتون بنویس", workspace_id="ws:admin", conversation_id="chat-2")
            mem.set_conversation_meta("admin", "ws:admin", "chat-1", title="مقایسه هاردها", is_pinned=True)
            convs = mem.list_conversations("admin", "ws:admin")
            self.assertEqual(convs[0]["conversation_id"], "chat-1")
            self.assertTrue(convs[0]["is_pinned"])
            self.assertEqual(convs[0]["title"], "مقایسه هاردها")
            mem.delete_conversation("admin", "ws:admin", "chat-1")
            convs2 = mem.list_conversations("admin", "ws:admin")
            self.assertEqual(len(convs2), 1)
            self.assertEqual(convs2[0]["conversation_id"], "chat-2")
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("togglePinChat", html)
        self.assertIn("renameChatItem", html)
        self.assertIn("deleteChatItem", html)
        self.assertIn('id="chatSearchInput"', html)


if __name__ == "__main__":
    unittest.main()
