from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from core.dependency_manager import CapabilityRequirement, DependencyManager, TrustedArtifactCandidate
from core.orchestrator import OmniEdgeOrchestrator
from engine.multifile_coding import FileEditOp
from ui.server import create_server


class TestV35Acceptance(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_exact_tested_artifact_no_second_generator_call_and_digest_match(self) -> None:
        proj = self.root / "sys_proj"
        (proj / "skills").mkdir(parents=True)
        (proj / "skills" / "sample_skill.py").write_text("def add_one(x):\n    return x\n", encoding="utf-8")
        (proj / "test_skill.py").write_text(
            "import unittest\nfrom skills.sample_skill import add_one\n"
            "class T(unittest.TestCase):\n    def test_add(self): self.assertEqual(add_one(5), 6)\n",
            encoding="utf-8",
        )
        orch = OmniEdgeOrchestrator(proj, self.policy_path, self.root / "m.db", self.root / "a.jsonl")
        try:
            calls = {"n": 0}

            def _gen(attempt: int, diag: str):
                calls["n"] += 1
                # If called a second time after attempt 1 passed, return DIFFERENT code to catch any double-call bug!
                if calls["n"] > 1:
                    return [FileEditOp("modify", "skills/sample_skill.py", "def add_one(x):\n    return x + 999\n")]
                return [FileEditOp("modify", "skills/sample_skill.py", "def add_one(x):\n    return x + 1\n")]

            res = orch.system_work.plan_and_improve_skill(
                actor_username="admin",
                affected_skill="skills/sample_skill.py",
                issue_signature="add_one off by 1",
                project_dir=proj,
                heldout_test_cmd=["python3", "-m", "unittest", "test_skill.py"],
                edit_generator=_gen,
                multifile_runner=orch.multifile_coding,
                model_id="test-model",
            )
            self.assertEqual(calls["n"], 1)
            self.assertTrue(res["promoted"])
            self.assertTrue(res["digests_match"])
            self.assertEqual(res["tested_digest"], res["activated_digest"])
            self.assertIn("return x + 1", (proj / "skills" / "sample_skill.py").read_text(encoding="utf-8"))
        finally:
            orch.close()

    def test_functional_readiness_probe_rejects_corrupt_staged_file(self) -> None:
        dm = DependencyManager(self.root / "dm_probe")
        req = CapabilityRequirement("ocr_lang_fas", probe_kind="ocr_lang", language="fas")
        bad_file = self.root / "empty.traineddata"
        bad_file.write_bytes(b"NOT_A_VALID_TRAINEDDATA")
        cand = TrustedArtifactCandidate(
            "ocr_lang_fas", "tesseract-ocr", "4.1.0", req.platform_os, req.arch,
            "http://127.0.0.1:1/empty.traineddata", hashlib.sha256(b"NOT_A_VALID_TRAINEDDATA").hexdigest(),
            23, "fas.traineddata",
        )
        # Default functional probe runs tesseract --tessdata-dir ... --list-langs and MUST reject invalid data!
        res = dm._stage_probe_activate(cand, bad_file, req, lambda *a, **k: None, [], "dep_bad", probe_fn=None)
        self.assertFalse(res["ok"])
        self.assertIn("READINESS_FAILED", res["error"])
        self.assertIsNone(dm.get_active("ocr_lang_fas"))
        dm.close()

    def test_document_engine_refuses_english_fallback_when_persian_required_and_missing(self) -> None:
        from PIL import Image, ImageDraw
        orch = OmniEdgeOrchestrator(self.root, self.policy_path, self.root / "d_m.db", self.root / "d_a.jsonl")
        try:
            img = Image.new("RGB", (400, 120), color="white")
            ImageDraw.Draw(img).text((20, 40), "Sample Scanned Page", fill="black")
            pdf_p = self.root / "scanned_fa.pdf"
            img.save(pdf_p, "PDF", resolution=150.0)
            doc = orch.doc_engine.ingest(pdf_p, ocr_lang="fas")
            self.assertIn("missing_fas_pack", doc.chunks[0].quality_note)
        finally:
            orch.close()

    def test_production_admin_system_work_run_endpoint_and_rbac(self) -> None:
        orch = OmniEdgeOrchestrator(self.root, self.policy_path, self.root / "ui_m.db", self.root / "ui_a.jsonl")
        admin_tok, _ = orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        orch.auth.create_user("std", "StdPass!2026", role="user")
        std_tok = orch.auth.login("std", "StdPass!2026")[0]
        srv = create_server(orch, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # Standard user blocked (403)
            r1 = urllib.request.Request(
                f"{base}/api/admin/system-work/run",
                data=json.dumps({"affected_skill": "skills/sample_skill.py", "issue_signature": "x"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {std_tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(r1, timeout=4)
            self.assertEqual(ctx.exception.code, 403)

            # Admin triggers real router-backed System Work (fails cleanly when no live LLM runtime is present)
            r2 = urllib.request.Request(
                f"{base}/api/admin/system-work/run",
                data=json.dumps({"affected_skill": "skills/sample_skill.py", "issue_signature": "x", "test_profile": "unittest"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {admin_tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r2, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertIn(data["status"], ("failed", "blocked", "completed"))
        finally:
            srv.shutdown()
            srv.server_close()
            orch.close()
