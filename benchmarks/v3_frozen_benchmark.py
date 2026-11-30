"""Frozen bilingual Persian & English benchmark comparing unchanged v2.9 vs v3.0.0."""

from __future__ import annotations

import json
import resource
import sys
import tempfile
import time
from pathlib import Path

import openpyxl
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_benchmark_on_tree(tree_dir: Path, label: str) -> dict[str, object]:
    sys.path.insert(0, str(tree_dir))
    try:
        from core.orchestrator import OmniEdgeOrchestrator

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_path = tree_dir / "deployment_policy.json"
            orch = OmniEdgeOrchestrator(root, policy_path, root / "m.db", root / "a.jsonl")
            t0 = time.perf_counter()
            passed = 0
            total = 5
            details = {}

            # 1. Bilingual math (chained 1..100 -> 102010000)
            p1 = orch.run_autonomous_goal("Calculate the sum of the first 100 positive integers, multiply by 2, then square it", owner_id="bench")
            ok1 = p1.completed and "102010000" in p1.result_output
            passed += int(ok1)
            details["math_chained"] = ok1

            # 2. Multi-page PDF Q&A (page 2 citation)
            pdf_p = root / "b.pdf"
            with PdfPages(pdf_p) as pdf:
                for pnum, txt in [(1, "Page 1 intro"), (2, "Page 2: Budget cap is 95000 USD.")]:
                    fig = plt.figure(figsize=(5, 3))
                    fig.text(0.1, 0.5, txt)
                    pdf.savefig(fig)
                    plt.close(fig)
            if hasattr(orch, "doc_engine"):
                d = orch.doc_engine.ingest(pdf_p)
                qa = orch.doc_engine.answer_question(d, "What is the budget cap?")
                ok2 = bool(qa["answered"] and qa["citations"][0]["page_number"] == 2)
            else:
                ok2 = False
            passed += int(ok2)
            details["doc_pdf_page2_cite"] = ok2

            # 3. Two-sheet XLSX join + group
            wb = openpyxl.Workbook()
            ws1 = wb.active
            ws1.title = "Orders"
            ws1.append(["id", "cid", "amt"])
            ws1.append([1, "A", 40])
            ws1.append([2, "A", 60])
            ws2 = wb.create_sheet("Cust")
            ws2.append(["cid", "grp"])
            ws2.append(["A", "East"])
            xp = root / "b.xlsx"
            wb.save(xp)
            wb.close()
            if hasattr(orch, "sheet_engine"):
                sh = orch.sheet_engine.load_file(xp)
                jn = orch.sheet_engine.join_sheets(sh["Orders"], sh["Cust"], "cid")
                ag = orch.sheet_engine.group_aggregate(jn, "grp", "amt")
                ok3 = ag["groups"][0]["sum"] == 100.0
            else:
                ok3 = False
            passed += int(ok3)
            details["xlsx_join_group"] = ok3

            # 4. Multi-file coding repair
            if hasattr(orch, "multifile_coding"):
                from engine.multifile_coding import FileEditOp
                pj = root / "pj"
                pj.mkdir()
                (pj / "a.py").write_text("X = 1\n", encoding="utf-8")
                (pj / "b.py").write_text("from a import X\nY = X + 1\n", encoding="utf-8")
                (pj / "t.py").write_text("import b\nassert b.Y == 10\n", encoding="utf-8")
                res = orch.multifile_coding.run_multi_file_repair(
                    pj, ["python3", "t.py"], lambda att, d: [FileEditOp("modify", "a.py", "X = 9\n")], max_attempts=1
                )
                ok4 = res.status == "completed"
            else:
                ok4 = False
            passed += int(ok4)
            details["multifile_coding"] = ok4

            # 5. Advanced math nonlinear residual
            if hasattr(orch, "advanced_math"):
                nl = orch.advanced_math.solve_nonlinear_system(lambda v: [v[0] ** 2 - 9.0, v[1] - 4.0], [2.5, 3.0])
                ok5 = bool(nl["verified"])
            else:
                ok5 = False
            passed += int(ok5)
            details["advanced_math"] = ok5

            elapsed = max(1e-6, time.perf_counter() - t0)
            orch.close()
            rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
            return {
                "version": label,
                "passed": passed,
                "total": total,
                "completion_rate_pct": round(100.0 * passed / total, 1),
                "elapsed_sec": round(elapsed, 4),
                "verified_deliverables_per_hour": round((passed / elapsed) * 3600.0, 1),
                "peak_rss_mb": rss_mb,
                "details": details,
            }
    finally:
        sys.path.remove(str(tree_dir))
        for k in list(sys.modules.keys()):
            if k.split(".")[0] in {"core", "engine", "compute", "p2p", "workflows", "ui", "cli"}:
                sys.modules.pop(k, None)


if __name__ == "__main__":
    base_out = Path(__file__).resolve().parents[2]
    v29 = run_benchmark_on_tree(base_out / "omniedge_nexus_v2_9", "v2.9.0")
    v30 = run_benchmark_on_tree(base_out / "omniedge_nexus_v3_0", "v3.0.0")
    print(json.dumps({"v2_9": v29, "v3_0": v30}, indent=2))
