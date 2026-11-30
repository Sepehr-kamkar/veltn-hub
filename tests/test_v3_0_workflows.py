from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import docx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl
from PIL import Image, ImageDraw

from core.contracts import ErrorCode, TaskStatus
from core.orchestrator import OmniEdgeOrchestrator
from engine.multifile_coding import FileEditOp
from ui.server import create_server


class TestV30Workflows(unittest.TestCase):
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

    def tearDown(self) -> None:
        self.orch.close()
        self.tmp.cleanup()

    def test_document_pdf_page2_citation_ocr_uncertainty_compare_and_docx_export(self) -> None:
        # 1. Create a 2-page born-digital PDF using matplotlib PdfPages
        from matplotlib.backends.backend_pdf import PdfPages

        pdf_path = self.root / "spec_v1.pdf"
        with PdfPages(pdf_path) as pdf:
            fig1 = plt.figure(figsize=(6, 4))
            fig1.text(0.1, 0.5, "Page 1: Introduction\nOverview of OmniEdge architecture.")
            pdf.savefig(fig1)
            plt.close(fig1)

            fig2 = plt.figure(figsize=(6, 4))
            fig2.text(0.1, 0.5, "Page 2: Release Policy\nThe maximum relay payload limit is 262144 bytes.")
            pdf.savefig(fig2)
            plt.close(fig2)

        doc = self.orch.doc_engine.ingest(pdf_path, workspace_id="ws:default")
        self.assertEqual(doc.page_count, 2)
        qa = self.orch.doc_engine.answer_question(doc, "What is the maximum relay payload limit?")
        self.assertTrue(qa["answered"])
        self.assertEqual(qa["citations"][0]["page_number"], 2)
        self.assertIn("262144", qa["answer"])

        # 2. Create a scanned image-only PDF to verify OCR path & uncertainty reporting
        img = Image.new("RGB", (600, 150), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((20, 50), "Scanned Notice: Approved Budget 5000 USD", fill="black")
        scanned_pdf = self.root / "scanned.pdf"
        img.save(scanned_pdf, "PDF", resolution=150.0)
        sdoc = self.orch.doc_engine.ingest(scanned_pdf, workspace_id="ws:default")
        self.assertTrue(sdoc.ocr_used)
        self.assertEqual(sdoc.page_count, 1)

        # 3. Compare two documents & export DOCX report
        md1 = self.root / "v1.md"
        md2 = self.root / "v2.md"
        md1.write_text("# Policy\nTimeout is 30 seconds.\n", encoding="utf-8")
        md2.write_text("# Policy\nTimeout is 60 seconds.\nAdded Ed25519 signing.\n", encoding="utf-8")
        d1 = self.orch.doc_engine.ingest(md1)
        d2 = self.orch.doc_engine.ingest(md2)
        cmp_res = self.orch.doc_engine.compare(d1, d2)
        self.assertTrue(cmp_res["changed"])

        out_docx = self.root / "comparison_report.docx"
        self.orch.doc_engine.export_report("Comparison Report", [("Diff", "\n".join(cmp_res["diff_lines"]))], out_docx)
        self.assertTrue(out_docx.exists())
        opened = docx.Document(str(out_docx))
        self.assertGreater(len(opened.paragraphs), 1)

    def test_spreadsheet_two_sheet_join_dedup_group_and_chart_export(self) -> None:
        in_xlsx = self.root / "sales.xlsx"
        wb = openpyxl.Workbook()
        ws_orders = wb.active
        ws_orders.title = "Orders"
        ws_orders.append(["order_id", "customer_id", "amount"])
        ws_orders.append([1, "C1", 100])
        ws_orders.append([1, "C1", 100])  # duplicate order_id
        ws_orders.append([2, "C2", 250])
        ws_orders.append([3, "C1", None])  # missing amount

        ws_cust = wb.create_sheet("Customers")
        ws_cust.append(["customer_id", "region"])
        ws_cust.append(["C1", "North"])
        ws_cust.append(["C2", "South"])
        wb.save(in_xlsx)
        wb.close()

        sheets = self.orch.sheet_engine.load_file(in_xlsx)
        joined = self.orch.sheet_engine.join_sheets(sheets["Orders"], sheets["Customers"], on_key="customer_id")
        deduped, removed = self.orch.sheet_engine.deduplicate(joined, subset_cols=["order_id"])
        self.assertEqual(removed, 1)
        self.assertEqual(len(deduped), 3)

        agg = self.orch.sheet_engine.group_aggregate(deduped, group_col="region", value_col="amount")
        self.assertEqual(agg["null_or_invalid_excluded"], 1)
        by_region = {g["group"]: g["sum"] for g in agg["groups"]}
        self.assertEqual(by_region["North"], 100.0)
        self.assertEqual(by_region["South"], 250.0)

        out_xlsx = self.root / "sales_processed.xlsx"
        self.orch.sheet_engine.export_workbook(deduped, out_xlsx, summary_groups=agg["groups"], add_chart=True)
        self.assertTrue(out_xlsx.exists())
        verify_wb = openpyxl.load_workbook(out_xlsx)
        try:
            self.assertIn("ProcessedData", verify_wb.sheetnames)
            self.assertIn("Summary", verify_wb.sheetnames)
            self.assertEqual(len(verify_wb["Summary"]._charts), 1)
        finally:
            verify_wb.close()

    def test_multifile_coding_repair_diff_and_stale_detection(self) -> None:
        proj = self.root / "proj"
        proj.mkdir()
        (proj / "math_ops.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (proj / "formatter.py").write_text("def fmt(val):\n    return f'RES:{val}'\n", encoding="utf-8")
        (proj / "test_app.py").write_text(
            "import unittest\nfrom math_ops import add\nfrom formatter import fmt\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(fmt(add(2, 3)), 'RESULT:5')\n"
            "if __name__ == '__main__': unittest.main()\n",
            encoding="utf-8",
        )

        def _gen(attempt: int, diag: str):
            if attempt == 1:
                # Attempt 1 fixes math_ops.py but leaves formatter.py broken -> triggers repair!
                return [FileEditOp("modify", "math_ops.py", "def add(a, b):\n    return a + b\n")]
            # Attempt 2 sees diagnostic ('RES:5' != 'RESULT:5') and repairs both + creates NOTES.md
            return [
                FileEditOp("modify", "math_ops.py", "def add(a, b):\n    return a + b\n"),
                FileEditOp("modify", "formatter.py", "def fmt(val):\n    return f'RESULT:{val}'\n"),
                FileEditOp("create", "NOTES.md", "Fixed add() and fmt().\n"),
            ]

        res = self.orch.multifile_coding.run_multi_file_repair(
            project_dir=proj,
            test_command=["python3", "-m", "unittest", "test_app.py"],
            edit_generator=_gen,
            max_attempts=3,
            apply_if_passed=True,
        )
        self.assertEqual(res.status, TaskStatus.COMPLETED)
        self.assertEqual(res.attempts, 2)
        self.assertIn("math_ops.py", res.unified_diff)
        self.assertIn("formatter.py", res.unified_diff)
        self.assertTrue((proj / "NOTES.md").exists())

        # Verify stale source revision detection
        def _stale_gen(attempt: int, diag: str):
            (proj / "extra.txt").write_text("concurrent edit", encoding="utf-8")
            return [FileEditOp("modify", "math_ops.py", "def add(a, b):\n    return a + b\n")]

        stale_res = self.orch.multifile_coding.run_multi_file_repair(
            project_dir=proj,
            test_command=["python3", "-m", "unittest", "test_app.py"],
            edit_generator=_stale_gen,
            max_attempts=1,
            apply_if_passed=True,
        )
        self.assertEqual(stale_res.error_code, ErrorCode.STALE_CANDIDATE)

    def test_advanced_math_and_preserved_baseline(self) -> None:
        # Preserved v2 baseline
        sol = self.orch.math_engine.solve("Integrate x**2 from 0 to 2")
        self.assertTrue(sol.ok)
        self.assertIn("8/3", sol.result_text)

        # Nonlinear system: x^2 + y^2 = 5, x - y = 1 -> (2, 1)
        nl = self.orch.advanced_math.solve_nonlinear_system(lambda v: [v[0] ** 2 + v[1] ** 2 - 5.0, v[0] - v[1] - 1.0], [1.5, 0.5])
        self.assertTrue(nl["verified"])
        self.assertAlmostEqual(nl["solution"][0], 2.0, places=5)
        self.assertAlmostEqual(nl["solution"][1], 1.0, places=5)

        # Constrained optimization: min (x-1)^2 + (y-2)^2 s.t. x>=0, y>=0, x+y<=2
        opt = self.orch.advanced_math.solve_constrained_optimization(
            lambda v: (v[0] - 1.0) ** 2 + (v[1] - 2.0) ** 2,
            x0=[0.5, 0.5],
            bounds=[(0.0, None), (0.0, None)],
            constraints=[{"type": "ineq", "fun": lambda v: 2.0 - (v[0] + v[1])}],
        )
        self.assertTrue(opt["verified"])
        self.assertAlmostEqual(opt["optimal_x"][0] + opt["optimal_x"][1], 2.0, places=4)

        # Regression & matrix
        reg = self.orch.advanced_math.linear_regression_and_stats([1, 2, 3, 4], [2, 4, 6, 8])
        self.assertAlmostEqual(reg["slope"], 2.0, places=6)
        self.assertAlmostEqual(reg["r_squared"], 1.0, places=6)

        mat = self.orch.advanced_math.matrix_solve_and_eigen([[3, 1], [1, 2]], [9, 8])
        self.assertTrue(mat["verified"])
        self.assertAlmostEqual(mat["x"][0], 2.0, places=6)
        self.assertAlmostEqual(mat["x"][1], 3.0, places=6)

    def test_chat_promote_and_workflow_http_endpoints(self) -> None:
        token, _ = self.orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        srv = create_server(self.orch, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            md = self.root / "note.md"
            md.write_text("# Summary\nRelease target is 3.0.0.\n", encoding="utf-8")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/workflows/document",
                data=json.dumps({"file_path": str(md), "operation": "qa", "question": "What is the release target?"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=4) as resp:
                doc_res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(doc_res["answered"])
            self.assertIn("3.0.0", doc_res["answer"])

            req_prom = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat/promote",
                data=json.dumps({"objective": "Calculate sum of 1..100", "attached_files": [str(md)]}).encode("utf-8"),
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_prom, timeout=4) as resp:
                prom_res = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(prom_res["status"], "queued")
            self.assertTrue(prom_res["job_id"])
        finally:
            srv.shutdown()
            srv.server_close()
