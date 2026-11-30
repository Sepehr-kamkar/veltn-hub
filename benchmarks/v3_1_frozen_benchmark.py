"""Frozen 8-task evaluation comparing v3.0.0 vs v3.1.0 across public HTTP & core workflows."""

from __future__ import annotations

import base64
import io
import json
import resource
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import openpyxl


def _post(base: str, path: str, body: dict, tok: str) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8"))
        except Exception:
            return exc.code, {}


def run_eval(tree_dir: Path, label: str) -> dict[str, object]:
    sys.path.insert(0, str(tree_dir))
    try:
        from core.orchestrator import OmniEdgeOrchestrator
        from ui.server import create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orch = OmniEdgeOrchestrator(root, tree_dir / "deployment_policy.json", root / "m.db", root / "a.jsonl")
            tok, _ = orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
            srv = create_server(orch, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            t0 = time.perf_counter()
            passed = 0
            details = {}

            try:
                # 1. Chained math 102010000
                p1 = orch.run_autonomous_goal("Calculate the sum of the first 100 positive integers, multiply by 2, then square it", owner_id="bench")
                ok1 = p1.completed and "102010000" in p1.result_output
                passed += int(ok1)
                details["chained_math"] = ok1

                # 2. Authorized upload
                pdf_p = root / "d.pdf"
                with PdfPages(pdf_p) as pdf:
                    for txt in ["Page 1: X25519 key exchange.", "Page 2: ChaCha20Poly1305 AEAD."]:
                        fig = plt.figure(figsize=(5, 3))
                        fig.text(0.1, 0.5, txt)
                        pdf.savefig(fig)
                        plt.close(fig)
                c_up, up = _post(base, "/api/attachments/upload", {"workspace_id": "ws:admin", "filename": "d.pdf", "content_base64": base64.b64encode(pdf_p.read_bytes()).decode("ascii")}, tok)
                ok2 = c_up == 201 and "attachment_id" in up
                passed += int(ok2)
                details["authorized_upload"] = ok2

                # 3. Multi-passage PDF Q&A (2 pages)
                if ok2:
                    c_qa, qa = _post(base, "/api/workflows/document", {"workspace_id": "ws:admin", "attachment_id": up["attachment_id"], "operation": "qa", "question": "How does encryption work?"}, tok)
                    ok3 = c_qa == 200 and len({c["page_number"] for c in qa.get("citations", [])}) >= 2
                else:
                    ok3 = False
                passed += int(ok3)
                details["multi_passage_pdf_qa"] = ok3

                # 4. OCR probe
                c_ocr, ocr = _post(base, "/api/workflows/document", {"workspace_id": "ws:admin", "operation": "ocr_probe"}, tok)
                ok4 = c_ocr == 200 and "persian_ready" in ocr
                passed += int(ok4)
                details["ocr_probe"] = ok4

                # 5. Spreadsheet pipeline + artifact_id
                wb = openpyxl.Workbook()
                ws1 = wb.active
                ws1.title = "Orders"
                ws1.append(["id", "cid", "amt"])
                ws1.append([1, "C1", 100])
                ws1.append([1, "C1", 100])
                ws2 = wb.create_sheet("Cust")
                ws2.append(["cid", "reg"])
                ws2.append(["C1", "North"])
                buf = io.BytesIO()
                wb.save(buf)
                wb.close()
                c_xup, xup = _post(base, "/api/attachments/upload", {"workspace_id": "ws:admin", "filename": "s.xlsx", "content_base64": base64.b64encode(buf.getvalue()).decode("ascii")}, tok)
                if c_xup == 201:
                    c_sp, sp = _post(base, "/api/workflows/spreadsheet", {"workspace_id": "ws:admin", "attachment_id": xup["attachment_id"], "operation": "pipeline", "left_sheet": "Orders", "right_sheet": "Cust", "on_key": "cid", "dedup_cols": ["id"], "group_col": "reg", "value_col": "amt"}, tok)
                    ok5 = c_sp == 200 and "artifact_id" in sp
                else:
                    ok5 = False
                passed += int(ok5)
                details["spreadsheet_pipeline"] = ok5

                # 6. Unsupported spreadsheet op rejected (400)
                if c_xup == 201:
                    c_bad, _ = _post(base, "/api/workflows/spreadsheet", {"workspace_id": "ws:admin", "attachment_id": xup["attachment_id"], "operation": "unsupported_op"}, tok)
                    ok6 = c_bad == 400
                else:
                    ok6 = False
                passed += int(ok6)
                details["unsupported_op_rejected"] = ok6

                # 7. Public coding HTTP route + diff artifact
                pj = root / "pj"
                pj.mkdir()
                (pj / "a.py").write_text("X = 1\n", encoding="utf-8")
                (pj / "t.py").write_text("import a\nassert a.X == 2\n", encoding="utf-8")
                c_cd, cd = _post(base, "/api/workflows/coding", {"workspace_id": "ws:admin", "project_dir": str(pj), "test_command": ["python3", "t.py"], "edits": [{"action": "modify", "relative_path": "a.py", "content": "X = 2\n"}]}, tok)
                ok7 = c_cd == 200 and cd.get("status") == "completed" and bool(cd.get("artifact_id"))
                passed += int(ok7)
                details["public_coding_route"] = ok7

                # 8. Public math HTTP route
                c_mt, mt = _post(base, "/api/workflows/math", {"mode": "matrix_solve", "A": [[2, 0], [0, 3]], "b": [4, 9]}, tok)
                ok8 = c_mt == 200 and bool(mt.get("verified"))
                passed += int(ok8)
                details["public_math_route"] = ok8

                elapsed = max(1e-6, time.perf_counter() - t0)
                rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
                return {
                    "version": label,
                    "passed": passed,
                    "total": 8,
                    "completion_rate_pct": round(100.0 * passed / 8, 1),
                    "elapsed_sec": round(elapsed, 4),
                    "verified_deliverables_per_hour": round((passed / elapsed) * 3600.0, 1),
                    "peak_rss_mb": rss_mb,
                    "details": details,
                }
            finally:
                srv.shutdown()
                srv.server_close()
                orch.close()
    finally:
        sys.path.remove(str(tree_dir))
        for k in list(sys.modules.keys()):
            if k.split(".")[0] in {"core", "engine", "compute", "p2p", "workflows", "ui", "cli"}:
                sys.modules.pop(k, None)


if __name__ == "__main__":
    base_out = Path(__file__).resolve().parents[2]
    v30 = run_eval(base_out / "omniedge_nexus_v3_0", "v3.0.0")
    v31 = run_eval(base_out / "omniedge_nexus_v3_1", "v3.1.0")
    print(json.dumps({"v3_0": v30, "v3_1": v31}, indent=2))
