from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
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


class TestV31RepairGates(unittest.TestCase):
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
        self.orch.auth.create_user("userb", "UserBPass!2026", role="user")
        res_b = self.orch.auth.login("userb", "UserBPass!2026")
        self.userb_tok = res_b[0]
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

    def _get_bytes(self, path: str, token: str) -> tuple[int, bytes]:
        req = urllib.request.Request(f"{self.base_url}{path}", headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def test_upload_workspace_isolation_and_chat_promote(self) -> None:
        pdf_p = self.root / "multi.pdf"
        with PdfPages(pdf_p) as pdf:
            for pnum, txt in [
                (1, "Page 1: Relay encryption uses X25519 key exchange."),
                (2, "Page 2: Relay encryption uses ChaCha20Poly1305 AEAD."),
            ]:
                fig = plt.figure(figsize=(6, 4))
                fig.text(0.1, 0.5, txt)
                pdf.savefig(fig)
                plt.close(fig)

        code, up = self._post(
            "/api/attachments/upload",
            {"workspace_id": "ws:admin", "filename": "multi.pdf", "content_base64": base64.b64encode(pdf_p.read_bytes()).decode("ascii")},
            self.admin_tok,
        )
        self.assertEqual(code, 201)
        att_id = up["attachment_id"]

        # Workspace B cannot read or process admin's attachment
        code_b, _ = self._get_bytes(f"/api/attachments/get?attachment_id={att_id}&workspace_id=ws:userb", self.userb_tok)
        self.assertEqual(code_b, 403)

        # Multi-passage synthesis across pages 1 & 2
        code_qa, qa = self._post(
            "/api/workflows/document",
            {"workspace_id": "ws:admin", "attachment_id": att_id, "operation": "qa", "question": "How does relay encryption work?"},
            self.admin_tok,
        )
        self.assertEqual(code_qa, 200)
        self.assertTrue(qa["answered"])
        self.assertTrue(qa["citations_verified"])
        cited_pages = {c["page_number"] for c in qa["citations"]}
        self.assertEqual(cited_pages, {1, 2})

        # Unsupported question
        _, qa_none = self._post(
            "/api/workflows/document",
            {"workspace_id": "ws:admin", "attachment_id": att_id, "operation": "qa", "question": "What is the moon gravity?"},
            self.admin_tok,
        )
        self.assertFalse(qa_none["answered"])

        # OCR capability probe
        _, ocr = self._post("/api/workflows/document", {"workspace_id": "ws:admin", "operation": "ocr_probe"}, self.admin_tok)
        self.assertIn("persian_ready", ocr)
        self.assertIn("missing", ocr)

        # Chat promote with opaque attachment_id
        code_prom, prom = self._post(
            "/api/chat/promote",
            {"workspace_id": "ws:admin", "objective": "Summarize multi.pdf", "attachment_ids": [att_id]},
            self.admin_tok,
        )
        self.assertEqual(code_prom, 202)
        self.assertEqual(prom["attachment_ids"], [att_id])

    def test_spreadsheet_pipeline_download_and_unsupported_op_rejection(self) -> None:
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Orders"
        ws1.append(["order_id", "customer_id", "sales"])
        ws1.append([1, "C1", 100])
        ws1.append([1, "C1", 100])
        ws1.append([2, "C2", 250])
        ws1.append([3, "C1", None])
        ws2 = wb.create_sheet("Customers")
        ws2.append(["customer_id", "region"])
        ws2.append(["C1", "North"])
        ws2.append(["C2", "South"])
        buf = io.BytesIO()
        wb.save(buf)
        wb.close()

        _, up = self._post(
            "/api/attachments/upload",
            {"workspace_id": "ws:admin", "filename": "sales.xlsx", "content_base64": base64.b64encode(buf.getvalue()).decode("ascii")},
            self.admin_tok,
        )
        att_id = up["attachment_id"]

        # Unsupported op must return 400 UNSUPPORTED
        bad_code, bad_res = self._post(
            "/api/workflows/spreadsheet",
            {"workspace_id": "ws:admin", "attachment_id": att_id, "operation": "magic_pivot"},
            self.admin_tok,
        )
        self.assertEqual(bad_code, 400)
        self.assertEqual(bad_res["error_code"], "UNSUPPORTED")

        # Full pipeline: join + dedup + group_aggregate + chart export
        ok_code, res = self._post(
            "/api/workflows/spreadsheet",
            {
                "workspace_id": "ws:admin",
                "attachment_id": att_id,
                "operation": "pipeline",
                "left_sheet": "Orders",
                "right_sheet": "Customers",
                "on_key": "customer_id",
                "dedup_cols": ["order_id"],
                "group_col": "region",
                "value_col": "sales",
                "add_chart": True,
            },
            self.admin_tok,
        )
        self.assertEqual(ok_code, 200)
        self.assertEqual(res["dedup_removed"], 1)
        self.assertEqual(res["null_or_invalid_excluded"], 1)
        art_id = res["artifact_id"]

        # Cross-workspace download blocked (403)
        c_b, _ = self._get_bytes(f"/api/artifacts/download?artifact_id={art_id}&workspace_id=ws:userb", self.userb_tok)
        self.assertEqual(c_b, 403)

        # Authorized download opens cleanly as XLSX with Summary & BarChart
        c_a, xlsx_bytes = self._get_bytes(f"/api/artifacts/download?artifact_id={art_id}&workspace_id=ws:admin", self.admin_tok)
        self.assertEqual(c_a, 200)
        out_wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
        try:
            self.assertIn("ProcessedData", out_wb.sheetnames)
            self.assertIn("Summary", out_wb.sheetnames)
            self.assertEqual(len(out_wb["Summary"]._charts), 1)
        finally:
            out_wb.close()

    def test_public_coding_and_math_http_routes(self) -> None:
        proj = self.root / "demo_proj"
        proj.mkdir()
        (proj / "calc.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
        (proj / "test_calc.py").write_text(
            "import unittest\nfrom calc import mul\n"
            "class T(unittest.TestCase):\n"
            "    def test_mul(self):\n        self.assertEqual(mul(3, 4), 12)\n",
            encoding="utf-8",
        )
        c_code, c_res = self._post(
            "/api/workflows/coding",
            {
                "workspace_id": "ws:admin",
                "project_dir": str(proj),
                "test_command": ["python3", "-m", "unittest", "test_calc.py"],
                "edits": [{"action": "modify", "relative_path": "calc.py", "content": "def mul(a, b):\n    return a * b\n"}],
            },
            self.admin_tok,
        )
        self.assertEqual(c_code, 200)
        self.assertEqual(c_res["status"], "completed")
        self.assertTrue(c_res["artifact_id"])
        dl_code, diff_bytes = self._get_bytes(f"/api/artifacts/download?artifact_id={c_res['artifact_id']}&workspace_id=ws:admin", self.admin_tok)
        self.assertEqual(dl_code, 200)
        self.assertIn(b"return a * b", diff_bytes)

        m_code, m_res = self._post(
            "/api/workflows/math",
            {"mode": "matrix_solve", "A": [[2, 1], [1, 3]], "b": [5, 10]},
            self.admin_tok,
        )
        self.assertEqual(m_code, 200)
        self.assertTrue(m_res["verified"])
        self.assertAlmostEqual(m_res["x"][0], 1.0, places=5)
        self.assertAlmostEqual(m_res["x"][1], 3.0, places=5)
