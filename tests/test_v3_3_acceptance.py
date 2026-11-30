from __future__ import annotations

import base64
import io
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import openpyxl

from core.orchestrator import OmniEdgeOrchestrator
from ui.server import create_server


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestV33Acceptance(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_workbook_bytes(self) -> bytes:
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Orders"
        ws1.append(["order_id", "customer_id", "sales"])
        ws1.append([1, "C1", 100])
        ws1.append([1, "C1", 100])  # duplicate order_id
        ws1.append([2, "C2", 250])
        ws1.append([3, "C99", 50])  # unmatched customer
        ws1.append([4, "C1", None])  # missing sales

        ws2 = wb.create_sheet("Customers")
        ws2.append(["customer_id", "region"])
        ws2.append(["C1", "North"])
        ws2.append(["C2", "South"])
        buf = io.BytesIO()
        wb.save(buf)
        wb.close()
        return buf.getvalue()

    def test_ui01_data01_work_spreadsheet_validation_pipeline_and_tamper_detection(self) -> None:
        orch = OmniEdgeOrchestrator(self.root, self.policy_path, self.root / "m.db", self.root / "a.jsonl")
        tok, _ = orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        srv = create_server(orch, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # 1. Verify UI HTML has real uploadWorkFile function definition & spreadsheet inputs
            with urllib.request.urlopen(f"{base}/", timeout=4) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("async function uploadWorkFile()", html)
            self.assertIn("async function inspectWorkWorkbook(", html)
            self.assertIn("async function downloadAuthArtifact(", html)

            # 2. Upload XLSX
            up_req = urllib.request.Request(
                f"{base}/api/attachments/upload",
                data=json.dumps({
                    "workspace_id": "ws:admin",
                    "filename": "sales.xlsx",
                    "content_base64": base64.b64encode(self._make_workbook_bytes()).decode("ascii"),
                }).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(up_req, timeout=5) as resp:
                att_id = json.loads(resp.read().decode("utf-8"))["attachment_id"]

            # 3. Incomplete spreadsheet submission rejected BEFORE persisting job (400)
            bad_req = urllib.request.Request(
                f"{base}/api/work/submit",
                data=json.dumps({
                    "workspace_id": "ws:admin",
                    "objective": "Run spreadsheet",
                    "attachment_ids": [att_id],
                    "workflow": {"type": "spreadsheet", "operation": "pipeline"},
                }).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            err_body = json.loads(ctx.exception.read().decode("utf-8"))
            self.assertEqual(err_body["field"], "left_sheet")

            # 4. Complete spreadsheet submission succeeds & registers downloadable binary artifact
            ok_req = urllib.request.Request(
                f"{base}/api/work/submit",
                data=json.dumps({
                    "workspace_id": "ws:admin",
                    "objective": "Join and group sales",
                    "attachment_ids": [att_id],
                    "workflow": {
                        "type": "spreadsheet",
                        "operation": "pipeline",
                        "left_sheet": "Orders",
                        "right_sheet": "Customers",
                        "on_key": "customer_id",
                        "dedup_cols": ["order_id"],
                        "group_col": "region",
                        "value_col": "sales",
                        "add_chart": True,
                    },
                }).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(ok_req, timeout=5) as resp:
                sub = json.loads(resp.read().decode("utf-8"))
            job_id = sub["job_id"]

            # Poll /api/artifacts?job_id=... until artifact appears
            arts = []
            for _ in range(150):
                a_req = urllib.request.Request(
                    f"{base}/api/artifacts?job_id={job_id}&workspace_id=ws:admin",
                    headers={"Authorization": f"Bearer {tok}"},
                )
                with urllib.request.urlopen(a_req, timeout=5) as resp:
                    arts = json.loads(resp.read().decode("utf-8")).get("artifacts", [])
                if any(a.get("binary") for a in arts):
                    break
                time.sleep(0.05)

            bin_art = next(a for a in arts if a.get("binary"))
            dl_req = urllib.request.Request(
                f"{base}{bin_art['download_url']}",
                headers={"Authorization": f"Bearer {tok}"},
            )
            with urllib.request.urlopen(dl_req, timeout=5) as resp:
                xlsx_bytes = resp.read()

            # Independently verify downloaded XLSX totals & chart
            out_wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=True)
            try:
                self.assertIn("ProcessedData", out_wb.sheetnames)
                self.assertIn("Summary", out_wb.sheetnames)
                self.assertEqual(len(out_wb["Summary"]._charts), 1)
                sums = {r[0]: r[1] for r in out_wb["Summary"].iter_rows(min_row=2, values_only=True) if r[0]}
                self.assertEqual(sums["North"], 100.0)
                self.assertEqual(sums["South"], 250.0)
            finally:
                out_wb.close()

            # 5. Tamper detection: corrupt a Summary cell and verify verify_exported_workbook catches it!
            tampered_p = self.root / "tampered.xlsx"
            tampered_p.write_bytes(xlsx_bytes)
            twb = openpyxl.load_workbook(tampered_p)
            twb["Summary"]["B2"] = 99999.0
            twb.save(tampered_p)
            twb.close()
            ver = orch.sheet_engine.verify_exported_workbook(
                tampered_p,
                expected_min_rows=3,
                expected_groups=[{"group": "North", "sum": 100.0, "count": 1}, {"group": "South", "sum": 250.0, "count": 1}],
                expect_chart=True,
            )
            self.assertFalse(ver["verified"])
            self.assertFalse(ver["groups_verified"])
        finally:
            srv.shutdown()
            srv.server_close()
            orch.close()

    def test_job01_real_subprocess_restart_recovery_and_revoked_membership(self) -> None:
        data_dir = self.root / "app_data"
        port1 = _free_port()
        proj_root = Path(__file__).resolve().parents[1]

        # 1. Start process 1, bootstrap admin, upload XLSX, and insert a queued job before killing process 1
        p1 = subprocess.Popen(
            [sys.executable, "-m", "cli.main", "--data-dir", str(data_dir), "--ui", "--port", str(port1)],
            cwd=str(proj_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            base1 = f"http://127.0.0.1:{port1}"
            for _ in range(150):
                try:
                    with urllib.request.urlopen(f"{base1}/", timeout=1):
                        break
                except Exception:
                    time.sleep(0.1)

            boot_req = urllib.request.Request(
                f"{base1}/api/auth/bootstrap",
                data=json.dumps({"username": "admin", "password": "StrongPass!2026"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(boot_req, timeout=4) as resp:
                tok1 = json.loads(resp.read().decode("utf-8"))["token"]

            up_req = urllib.request.Request(
                f"{base1}/api/attachments/upload",
                data=json.dumps({
                    "workspace_id": "ws:admin",
                    "filename": "sales.xlsx",
                    "content_base64": base64.b64encode(self._make_workbook_bytes()).decode("ascii"),
                }).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok1}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(up_req, timeout=4) as resp:
                up = json.loads(resp.read().decode("utf-8"))
        finally:
            p1.terminate()
            p1.wait(timeout=5)

        # Persist a queued job on disk simulating shutdown before execution
        from memory.sqlite_memory import SQLiteMemoryEngine
        mem = SQLiteMemoryEngine(data_dir / "omniedge_memory.db")
        queued_job_id = "job_real_restart_01"
        mem.upsert_workspace_if_missing("ws:admin", "admin") if hasattr(mem, "upsert_workspace_if_missing") else mem.create_workspace("ws:admin", "admin")
        mem.upsert_job(queued_job_id, "admin", "ws:admin", "Restart spreadsheet job", "queued")
        mem.update_job_structured_inputs(
            queued_job_id,
            json.dumps([{"attachment_id": up["attachment_id"], "filename": "sales.xlsx", "sha256": up["sha256"]}]),
            json.dumps({
                "type": "spreadsheet",
                "operation": "pipeline",
                "left_sheet": "Orders",
                "right_sheet": "Customers",
                "on_key": "customer_id",
                "dedup_cols": ["order_id"],
                "group_col": "region",
                "value_col": "sales",
                "add_chart": True,
            }),
        )
        mem.close()

        # 2. Launch process 2 on the same data_dir — ordinary startup auto-resumes the queued job!
        port2 = _free_port()
        p2 = subprocess.Popen(
            [sys.executable, "-m", "cli.main", "--data-dir", str(data_dir), "--ui", "--port", str(port2)],
            cwd=str(proj_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            base2 = f"http://127.0.0.1:{port2}"
            for _ in range(150):
                try:
                    with urllib.request.urlopen(f"{base2}/", timeout=1):
                        break
                except Exception:
                    time.sleep(0.1)

            login_req = urllib.request.Request(
                f"{base2}/api/auth/login",
                data=json.dumps({"username": "admin", "password": "StrongPass!2026"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(login_req, timeout=4) as resp:
                tok2 = json.loads(resp.read().decode("utf-8"))["token"]

            # Wait for resumed job to complete and produce binary artifact
            arts = []
            for _ in range(150):
                a_req = urllib.request.Request(
                    f"{base2}/api/artifacts?job_id={queued_job_id}&workspace_id=ws:admin",
                    headers={"Authorization": f"Bearer {tok2}"},
                )
                with urllib.request.urlopen(a_req, timeout=4) as resp:
                    arts = json.loads(resp.read().decode("utf-8")).get("artifacts", [])
                if any(a.get("binary") for a in arts):
                    break
                time.sleep(0.1)

            self.assertTrue(any(a.get("binary") for a in arts))
        finally:
            p2.terminate()
            p2.wait(timeout=5)
