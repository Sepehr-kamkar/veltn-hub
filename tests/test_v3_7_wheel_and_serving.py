from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.backends import _llama_answer, final_answer_text
from core.orchestrator import OmniEdgeOrchestrator
from model_lab.exporter import ExportArtifact
from model_lab.profiles import DEFAULT_PROFILES


class TestV37WheelAndServing(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_root = Path(__file__).resolve().parents[1]
        self.policy_path = self.repo_root / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_answer_only_filters_cli_banner_and_marked_drafts(self) -> None:
        banner = "LOGO\nbuild : b11870\nmodel : sample.gguf\n\navailable commands:\n /exit quit\n /glob files\n\n"
        self.assertEqual(_llama_answer(banner), "")
        self.assertEqual(_llama_answer(banner + "سلام\nExiting..."), "سلام")
        self.assertEqual(final_answer_text("<think>draft</think>\nسلام\n```python\nprint(1)\n```"), "سلام")

    def test_work_reads_managed_model_from_its_custom_data_directory(self) -> None:
        binary = self.root / "runtimes" / "llama-cli.exe"
        binary.parent.mkdir()
        binary.touch()
        model = self.root / "Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        model.touch()
        with patch.dict(os.environ, {
            "OMNIEDGE_LOCAL_URL": "",
            "OMNIEDGE_LOCAL_BIN": "",
            "OMNIEDGE_LOCAL_MODEL": "",
            "OMNIEDGE_LOCAL_MODEL_NAME": "",
        }):
            orch = OmniEdgeOrchestrator(
                self.root, self.policy_path, self.root / "memory.db", self.root / "audit.log"
            )
            # Publish setup state after startup, as Install & Run does.
            orch.setup_engine.save_state({
                "model_ready": True,
                "actual_runtime": str(binary),
                "model_path": str(model),
            })
            backend = orch.router._local
            completed = subprocess.CompletedProcess([], 0, stdout="سلام", stderr="")
            with patch("core.backends.subprocess.run", return_value=completed) as run:
                response = backend.generate("سلام")
                self.assertEqual(response.model_id, model.name)
                self.assertEqual(list(backend.stream_generate("سلام")), ["سلام"])
                self.assertEqual(run.call_args.args[0][:3], [str(binary), "-m", str(model)])

    def test_pyproject_includes_model_lab_and_wheel_installs_outside_source(self) -> None:
        pp = self.repo_root / "pyproject.toml"
        if not pp.exists():
            import model_lab, model_lab.lab
            self.assertTrue(hasattr(model_lab.lab, "ModelLab"))
            return
        pyproject = pp.read_text(encoding="utf-8")
        self.assertIn('"model_lab*"', pyproject)
        whl_candidates = sorted((self.repo_root / "dist").glob("omniedge_nexus-*.whl"))
        if not whl_candidates:
            subprocess.run(
                [sys.executable, "-m", "pip", "wheel", str(self.repo_root), "--no-build-isolation", "--no-deps", "-w", str(self.root / "dist")],
                check=True,
                capture_output=True,
            )
            whl_candidates = sorted((self.root / "dist").glob("omniedge_nexus-*.whl"))
        whl = whl_candidates[-1]
        target_dir = self.root / "site_pkg"
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(target_dir), str(whl)],
            check=True,
            capture_output=True,
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(target_dir)
        res = subprocess.run(
            [sys.executable, "-s", "-c", "import model_lab, model_lab.lab; print(model_lab.__file__)"],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn(str(target_dir), res.stdout)

    def test_pilot_classifier_rejected_from_production_serving_slot(self) -> None:
        orch = OmniEdgeOrchestrator(self.root / "ws", self.policy_path, self.root / "m.db", self.root / "a.jsonl")
        try:
            res = orch.model_lab.run_pilot_pipeline("exp_pilot_guard")
            self.assertTrue(res["ok"])
            # Pilot artifact must NOT be returned as a production LLM serving model
            self.assertIsNone(orch.model_lab.get_serving_model("default"))
            self.assertEqual(orch.router._local.model_id, "gemma3:4b")

            # Explicit rejection flag on activate_artifact
            rej = orch.model_lab.activate_artifact(
                res["efficient_artifact"],
                evaluated_digest=res["efficient_artifact"].sha256,
                slot="default",
                reject_pilot_in_default_serving=True,
            )
            self.assertFalse(rej["activated"])
            self.assertIn("PILOT_ARTIFACT_REJECTED", rej["reason"])

            # Production GGUF artifact (is_pilot=False) IS accepted in serving slot & supports rollback
            gguf1 = self.root / "model_v1.gguf"
            gguf1.write_bytes(b"GGUF_V1_DATA")
            man1 = self.root / "man_v1.json"
            man1.write_text(json.dumps({"base_model_id": "Qwen/Qwen2.5-32B-Instruct", "base_revision": "rev1"}), encoding="utf-8")
            art1 = ExportArtifact(
                artifact_id="omniedge_32b_q4_v1",
                profile_id="efficient_local",
                quantization="Q4_K_M",
                artifact_path=gguf1,
                manifest_path=man1,
                sha256=hashlib.sha256(gguf1.read_bytes()).hexdigest(),
                size_bytes=gguf1.stat().st_size,
                tokenizer_verified=True,
                chat_template_verified=True,
                tool_schema_verified=True,
                is_pilot=False,
            )
            a1 = orch.model_lab.activate_artifact(art1, evaluated_digest=art1.sha256, slot="default")
            self.assertTrue(a1["activated"])
            self.assertEqual(orch.model_lab.get_serving_model("default")["artifact_id"], "omniedge_32b_q4_v1")
            self.assertEqual(orch.router._local.model_id, "omniedge_32b_q4_v1")

            gguf2 = self.root / "model_v2.gguf"
            gguf2.write_bytes(b"GGUF_V2_DATA")
            art2 = ExportArtifact(
                artifact_id="omniedge_32b_q4_v2",
                profile_id="efficient_local",
                quantization="Q4_K_M",
                artifact_path=gguf2,
                manifest_path=man1,
                sha256=hashlib.sha256(gguf2.read_bytes()).hexdigest(),
                size_bytes=gguf2.stat().st_size,
                tokenizer_verified=True,
                chat_template_verified=True,
                tool_schema_verified=True,
                is_pilot=False,
            )
            a2 = orch.model_lab.activate_artifact(art2, evaluated_digest=art2.sha256, slot="default")
            self.assertTrue(a2["activated"])
            self.assertEqual(orch.router._local.model_id, "omniedge_32b_q4_v2")

            rb = orch.model_lab.rollback_model("default")
            self.assertTrue(rb["rolled_back"])
            self.assertEqual(orch.router._local.model_id, "omniedge_32b_q4_v1")
        finally:
            orch.close()

    def test_production_32b_training_and_gguf_export_blockers_and_cancel(self) -> None:
        orch = OmniEdgeOrchestrator(self.root / "ws2", self.policy_path, self.root / "m2.db", self.root / "a2.jsonl")
        try:
            # 1. Production 32B training in CPU sandbox reports exact blocker & never fakes completion
            trn = orch.model_lab.run_production_training("exp_32b_blk", profile_id="quality")
            self.assertFalse(trn["ok"])
            self.assertFalse(trn["is_pilot"])
            self.assertEqual(trn["status"], "blocked")
            self.assertTrue(Path(trn["recipe_path"]).exists())

            # 2. GGUF export without llama-quantize reports exact blocker
            exp_blk = orch.model_lab.exporter.export_gguf_model(DEFAULT_PROFILES["efficient_local"], self.root / "merged", self.root / "gguf_out")
            self.assertFalse(exp_blk["ok"])
            self.assertEqual(exp_blk["status"], "blocked")

            # 3. Cancelled experiment stays stopped
            orch.model_lab.acquisition.cancel_experiment("exp_cancel_1", reason="User cancelled")
            res_c = orch.model_lab.acquisition.ensure_experiment_ready("exp_cancel_1", "quality", [])
            self.assertFalse(res_c["ok"])
            self.assertEqual(res_c["state"], "cancelled")
        finally:
            orch.close()
