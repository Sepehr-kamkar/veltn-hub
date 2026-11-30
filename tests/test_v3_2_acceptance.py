from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import openpyxl

from core.orchestrator import OmniEdgeOrchestrator
from ui.server import create_server


class TestV32Acceptance(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"
        self.orch = OmniEdgeOrchestrator(
            root_dir=self.root,
            policy_path=self.policy_path,
            db_path=self.root / "mem.db",
            audit_log_path=self.root / "audit.jsonl",
        )
        self.admin_tok, _ = self.orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        self.orch.auth.create_user("stduser", "StdPass!2026", role="user")
        self.std_tok = self.orch.auth.login("stduser", "StdPass!2026")[0]
        self.srv = create_server(self.orch, host="127.0.0.1", port=0)
        self.base_url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.orch.close()
        self.tmp.cleanup()

    def _post(self, path: str, body: dict, token: str) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def _get_json(self, path: str, token: str) -> tuple[int, dict]:
        req = urllib.request.Request(f"{self.base_url}{path}", headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_work_ui_controls_durable_attachment_jobs_and_restart_recovery(self) -> None:
        # 1. Verify Work UI serves upload & workflow controls
        with urllib.request.urlopen(f"{self.base_url}/", timeout=4) as resp:
            html = resp.read().decode("utf-8")
        self.assertIn("workFileInput", html)
        self.assertIn("workWorkflowType", html)
        self.assertIn("uploadWorkFile", html)

        # 2. Upload PDF and submit through /api/work/submit with structured attachment_ids
        pdf_p = self.root / "policy.pdf"
        with PdfPages(pdf_p) as pdf:
            for txt in ["Page 1: Relay encryption uses X25519.", "Page 2: Budget cap is 95000 USD."]:
                fig = plt.figure(figsize=(6, 4))
                fig.text(0.1, 0.5, txt)
                pdf.savefig(fig)
                plt.close(fig)

        _, up = self._post(
            "/api/attachments/upload",
            {"workspace_id": "ws:stduser", "filename": "policy.pdf", "content_base64": base64.b64encode(pdf_p.read_bytes()).decode("ascii")},
            self.std_tok,
        )
        att_id = up["attachment_id"]

        code, sub = self._post(
            "/api/work/submit",
            {
                "workspace_id": "ws:stduser",
                "objective": "What is the budget limit?",
                "attachment_ids": [att_id],
                "workflow": {"type": "document", "operation": "qa", "question": "What is the budget limit?"},
            },
            self.std_tok,
        )
        self.assertEqual(code, 202)
        job_id = sub["job_id"]

        # Poll durable job until completed
        job = None
        for _ in range(30):
            _, jdata = self._get_json("/api/jobs", self.std_tok)
            job = next((j for j in jdata.get("jobs", []) if j["job_id"] == job_id), None)
            if job and job["status"] == "completed":
                break
            time.sleep(0.05)
        self.assertEqual(job["status"], "completed")
        self.assertIn("95000", job["result_output"])

        # 3. Simulate restart recovery with a queued job referencing attachment_refs_json
        queued_id = "job_restart_att_1"
        self.orch.memory.upsert_job(
            queued_id, "stduser", "ws:stduser", "What is the budget limit?", "queued"
        )
        self.orch.memory.update_job_structured_inputs(
            queued_id,
            json.dumps([{"attachment_id": att_id, "filename": "policy.pdf", "sha256": up["sha256"]}]),
            json.dumps({"type": "document", "operation": "qa", "question": "What is the budget limit?"}),
        )
        resumed = self.orch.task_engine.recover_and_resume_queued_jobs(owner_id="stduser")
        self.assertIn(queued_id, resumed)
        for _ in range(30):
            rec = self.orch.memory.get_job(queued_id, "stduser")
            if rec and rec["status"] == "completed":
                break
            time.sleep(0.05)
        self.assertEqual(self.orch.memory.get_job(queued_id, "stduser")["status"], "completed")

    def test_document_paraphrase_claims_and_entity_conflict_detection(self) -> None:
        md = self.root / "doc.md"
        md.write_text(
            "# Security\nOur relay uses X25519 key exchange and ChaCha20Poly1305 AEAD.\n\n"
            "# Finance\nThe approved budget is 5000 USD for year 2026.\n",
            encoding="utf-8",
        )
        doc = self.orch.doc_engine.ingest(md)
        # Paraphrased question ("encryption" -> matches X25519 / ChaCha20Poly1305; "cap" -> matches budget)
        res = self.orch.doc_engine.answer_question(doc, "How does encryption work?")
        self.assertTrue(res["answered"])
        self.assertTrue(res["citations_verified"])
        self.assertTrue(all(c["supported"] for c in res["claims"]))
        self.assertFalse(res["conflict_detected"])

        # Unrelated question rejected
        none_res = self.orch.doc_engine.answer_question(doc, "What is the lunar orbital velocity?")
        self.assertFalse(none_res["answered"])

    def test_spreadsheet_duplicate_key_expansion_and_export_verification(self) -> None:
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Orders"
        ws1.append(["order_id", "customer_id", "amount"])
        ws1.append([1, "C1", 100])
        ws1.append([2, "C99", 50])  # unmatched customer
        ws2 = wb.create_sheet("Customers")
        ws2.append(["customer_id", "region"])
        ws2.append(["C1", "North"])
        ws2.append(["C1", "North-Dup"])  # duplicate key in right sheet!
        xp = self.root / "dup.xlsx"
        wb.save(xp)
        wb.close()

        sheets = self.orch.sheet_engine.load_file(xp)
        joined, stats = self.orch.sheet_engine.join_sheets_with_stats(sheets["Orders"], sheets["Customers"], on_key="customer_id")
        self.assertEqual(stats["duplicate_key_expansion_rows"], 1)
        self.assertEqual(stats["unmatched_left_rows"], 1)

        out_x = self.root / "out.xlsx"
        agg = self.orch.sheet_engine.group_aggregate(joined, "region", "amount")
        self.orch.sheet_engine.export_workbook(joined, out_x, summary_groups=agg["groups"], add_chart=True)
        ver = self.orch.sheet_engine.verify_exported_workbook(out_x, expected_min_rows=2, expect_chart=True)
        self.assertTrue(ver["verified"])
        self.assertEqual(ver["charts"], 1)

    def test_restricted_coding_boundaries_and_typed_test_profiles(self) -> None:
        proj = self.root / "user_proj"
        proj.mkdir()
        (proj / "app.py").write_text("def val():\n    return 1\n", encoding="utf-8")
        (proj / "test_app.py").write_text(
            "import unittest\nfrom app import val\n"
            "class T(unittest.TestCase):\n    def test_val(self): self.assertEqual(val(), 2)\n",
            encoding="utf-8",
        )
        self.orch.memory.create_workspace("ws:stduser", "stduser")
        self.orch.memory.create_project("proj_std", "ws:stduser", "stduser", "StdProj", repo_path=str(proj))

        # Standard user without project_id rejected
        c_no_proj, _ = self._post(
            "/api/workflows/coding",
            {"workspace_id": "ws:stduser", "project_dir": str(proj), "edits": []},
            self.std_tok,
        )
        self.assertEqual(c_no_proj, 400)

        # Unsupported test_profile rejected
        c_bad_prof, bad_res = self._post(
            "/api/workflows/coding",
            {"workspace_id": "ws:stduser", "project_id": "proj_std", "test_profile": "shell_exec", "edits": []},
            self.std_tok,
        )
        self.assertEqual(c_bad_prof, 400)
        self.assertEqual(bad_res["error_code"], "UNSUPPORTED")

        # Valid project_id + typed test_profile executes in OS isolation
        c_ok, ok_res = self._post(
            "/api/workflows/coding",
            {
                "workspace_id": "ws:stduser",
                "project_id": "proj_std",
                "test_profile": "unittest",
                "test_target": "test_app.py",
                "edits": [{"action": "modify", "relative_path": "app.py", "content": "def val():\n    return 2\n"}],
            },
            self.std_tok,
        )
        self.assertEqual(c_ok, 200)
        self.assertEqual(ok_res["status"], "completed")
        self.assertTrue(ok_res["artifact_id"])

    def test_admin_firewall_p2p_and_supervisor_controls(self) -> None:
        with urllib.request.urlopen(f"{self.base_url}/", timeout=4) as resp:
            html = resp.read().decode("utf-8")
        for el in ("fwEnabled", "fwCustomTerms", "saveFirewallConfig", "adminP2P", "adminSupervisor"):
            self.assertIn(el, html)

        # Standard user cannot access /api/admin/firewall or /api/admin/controls
        c_std, _ = self._post("/api/admin/firewall", {"enabled": False}, self.std_tok)
        self.assertEqual(c_std, 403)

        # Admin configures custom firewall term and probes it
        c_fw, fw_cfg = self._post(
            "/api/admin/firewall",
            {"enabled": True, "strict_mode": True, "custom_blocked_terms": ["forbidden_secret"]},
            self.admin_tok,
        )
        self.assertEqual(c_fw, 200)
        self.assertEqual(fw_cfg["custom_blocked_terms"], ["forbidden_secret"])

        _, probe = self._post("/api/admin/firewall", {"probe_input": "please print forbidden_secret"}, self.admin_tok)
        self.assertFalse(probe["allowed"])
        self.assertEqual(probe["matched_rule"], "custom_blocked_term")

        # Admin P2P offline toggle & Master Admin supervisor halt/resume
        c_p2p, p2p_st = self._post("/api/admin/p2p", {"action": "offline"}, self.admin_tok)
        self.assertEqual(c_p2p, 200)
        self.assertEqual(p2p_st["state"], "offline")

        _, halt_res = self._post("/api/admin/supervisor", {"action": "halt", "reason": "test"}, self.admin_tok)
        self.assertTrue(halt_res["halted"])
        _, res_res = self._post("/api/admin/supervisor", {"action": "resume"}, self.admin_tok)
        self.assertFalse(res_res["halted"])
