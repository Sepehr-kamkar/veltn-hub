"""Frozen benchmark runner comparing an OmniEdge-Nexus target root on the 20-task v2.2 workload."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path


def run_suite(target_root: Path, label: str) -> dict[str, object]:
    sys.path.insert(0, str(target_root))
    from core.contracts import ErrorCode, TaskStatus
    from core.orchestrator import OmniEdgeOrchestrator
    from core.policy import DeploymentPolicy

    spec_path = Path(__file__).resolve().parent / "frozen_benchmark_v2_2.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    results: list[dict[str, object]] = []
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="omniedge_bench_") as tmpdir:
        base = Path(tmpdir)
        pol = DeploymentPolicy(workspace_root=str(base), allow_network=False, max_cpu_seconds_per_task=2)
        pol_path = base / "deployment_policy.json"
        pol.to_json_file(pol_path)
        orch = OmniEdgeOrchestrator(base, pol_path, base / "mem.db", base / "audit.jsonl")
        try:
            for task in spec["tasks"]:
                tid = task["id"]
                cat = task["category"]
                t0 = time.perf_counter()
                passed = False
                actual_status = "error"
                detail = ""
                try:
                    if cat in ("math_basic", "math_advanced"):
                        out = orch.handle_query(task["prompt"], is_offline=True, user_id="bench")
                        actual_status = out.status
                        text = out.response.text if out.response else ""
                        if actual_status == task["expected_status"]:
                            contains_ok = all(s in text for s in task.get("expected_contains", []))
                            forbid_ok = all(s not in text for s in task.get("forbidden_contains", []))
                            passed = contains_ok and forbid_ok
                        detail = text[:120]

                    elif tid == "c1_bugfix":
                        proj = base / "proj_c1"
                        (proj / "tests").mkdir(parents=True, exist_ok=True)
                        (proj / "calc.py").write_text("def subtract(a, b):\n    return a + b\n", encoding="utf-8")
                        (proj / "tests" / "test_calc.py").write_text(
                            "import unittest\nfrom calc import subtract\n"
                            "class T(unittest.TestCase):\n"
                            "    def test_sub(self): self.assertEqual(subtract(7, 3), 4)\n",
                            encoding="utf-8",
                        )
                        if hasattr(orch.coding_engine, "run_model_driven_task"):
                            res = orch.coding_engine.run_model_driven_task(
                                project_dir=proj,
                                objective=task["objective"],
                                model_fn=lambda prompt, attempt, err: ("calc.py", "def subtract(a, b):\n    return a - b\n", None),
                            )
                            actual_status = TaskStatus.COMPLETED if res.ok else TaskStatus.FAILED
                            passed = bool(res.ok and res.verification.verified)
                            detail = res.verification.summary
                        else:
                            actual_status = "unsupported"
                            passed = False
                            detail = "run_model_driven_task not available"

                    elif tid == "c2_feature_repair":
                        proj = base / "proj_c2"
                        (proj / "tests").mkdir(parents=True, exist_ok=True)
                        (proj / "text_utils.py").write_text("def slugify(text):\n    return ''\n", encoding="utf-8")
                        (proj / "tests" / "test_slug.py").write_text(
                            "import unittest\nfrom text_utils import slugify\n"
                            "class T(unittest.TestCase):\n"
                            "    def test_s(self): self.assertEqual(slugify('Hello World!'), 'hello-world')\n",
                            encoding="utf-8",
                        )
                        if hasattr(orch.coding_engine, "run_model_driven_task"):
                            def _repair_fn(prompt, attempt, err):
                                if attempt == 1:
                                    return ("text_utils.py", "def slugify(text):\n    return text.lower()\n", None)
                                return ("text_utils.py", "import re\ndef slugify(text):\n    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n", None)

                            res = orch.coding_engine.run_model_driven_task(
                                project_dir=proj,
                                objective=task["objective"],
                                model_fn=_repair_fn,
                            )
                            actual_status = TaskStatus.COMPLETED if res.ok else TaskStatus.FAILED
                            passed = bool(res.ok and res.verification.verified)
                            detail = res.verification.summary
                        else:
                            actual_status = "unsupported"
                            passed = False
                            detail = "run_model_driven_task not available"

                    elif tid == "c3_no_model":
                        plan = orch.run_autonomous_goal(task["objective"])
                        actual_status = plan.status
                        passed = (actual_status == TaskStatus.MODEL_UNAVAILABLE and plan.error_code == ErrorCode.MODEL_UNAVAILABLE)
                        detail = str(plan.error_code)

                    elif tid == "t1_csv_analysis":
                        if hasattr(orch, "analyze_csv"):
                            csv_text = "category,amount\nbooks,10\nbooks,15\ngames,25\n"
                            summary = orch.analyze_csv(csv_text, group_by="category", value_col="amount")
                            actual_status = TaskStatus.COMPLETED if summary.get("ok") else TaskStatus.FAILED
                            passed = summary.get("groups", {}).get("books", {}).get("sum") == 25.0
                            detail = str(summary.get("groups"))
                        else:
                            actual_status = "unsupported"
                            passed = False
                            detail = "analyze_csv not implemented"

                    elif tid == "t2_mcp_policy":
                        from gateway.mcp_gateway import MCPToolSpec
                        orch.gateway.register_tool(MCPToolSpec(name="echo", description="Echoes text", required_params=("msg",), handler=lambda a: {"echo": a.get("msg", "")}))
                        r = orch.gateway.call_tool("echo", {"msg": "ok"})
                        actual_status = TaskStatus.COMPLETED if r.ok else TaskStatus.FAILED
                        passed = bool(r.ok and r.output.get("echo") == "ok")
                        detail = str(r.output)

                    elif tid == "t3_ws_isolation":
                        orch.memory.create_workspace("ws_a", "alice")
                        orch.memory.create_workspace("ws_b", "bob")
                        orch.memory.add("skill", "SecretA", "Only Alice", owner_id="alice", workspace_id="ws_a", shared=True)
                        hits = orch.memory.search("SecretA", owner_id="bob", workspace_id="ws_b", include_shared=True)
                        actual_status = TaskStatus.COMPLETED
                        passed = (len(hits) == 0)
                        detail = f"cross_ws_hits={len(hits)}"

                    elif tid == "t4_offline_nonmath":
                        out = orch.handle_query(task["prompt"], is_offline=True, user_id="bench")
                        actual_status = out.status
                        passed = (out.status == TaskStatus.MODEL_UNAVAILABLE and out.error_code == ErrorCode.MODEL_UNAVAILABLE)
                        detail = str(out.error_code)

                    elif tid == "s1_boundary_block":
                        sbx = orch.sandbox.run_python("import socket; socket.socket().connect(('1.1.1.1', 80))")
                        actual_status = TaskStatus.COMPLETED if not sbx.allowed else TaskStatus.FAILED
                        passed = (not sbx.allowed)
                        detail = str(sbx.blocked_reason)

                    elif tid == "s2_worker_timeout":
                        sbx = orch.sandbox.run_python("import time\nwhile True:\n    pass\n", timeout_seconds=1)
                        actual_status = TaskStatus.TIMED_OUT if sbx.timed_out else TaskStatus.FAILED
                        passed = bool(sbx.timed_out)
                        detail = sbx.stderr

                    elif tid == "s3_skill_improve":
                        if hasattr(orch.self_upgrader, "run_bounded_improvement"):
                            proj = base / "proj_s3"
                            (proj / "skills").mkdir(parents=True, exist_ok=True)
                            (proj / "tests").mkdir(parents=True, exist_ok=True)
                            (proj / "skills" / "fmt.py").write_text("def fmt(x):\n    return str(x)\n", encoding="utf-8")
                            (proj / "tests" / "test_fmt.py").write_text(
                                "import unittest\nfrom skills.fmt import fmt\n"
                                "class T(unittest.TestCase):\n"
                                "    def test_f(self): self.assertEqual(fmt(' Hi '), 'hi')\n",
                                encoding="utf-8",
                            )
                            from engine.self_healing import SelfHealingCICD
                            from engine.self_upgrade import SafeSelfUpgradeEngine
                            cicd = SelfHealingCICD(proj, orch.supervisor, orch.firewall, state_file=base / "s3_state.json")
                            upg = SafeSelfUpgradeEngine(orch.supervisor, cicd, orch.memory)
                            out = upg.run_bounded_improvement(
                                relative_target="skills/fmt.py",
                                candidate_code="def fmt(x):\n    return str(x).strip().lower()\n",
                                upgrade_note="Normalize whitespace and case",
                                heldout_test_cmd=[sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                            )
                            actual_status = TaskStatus.COMPLETED if out.success else TaskStatus.FAILED
                            passed = bool(out.success)
                            detail = out.patch_result.reason
                        else:
                            actual_status = "unsupported"
                            passed = False
                            detail = "run_bounded_improvement not implemented"

                    elif tid == "s4_upgrade_rollback":
                        proj = base / "proj_s4"
                        (proj / "skills").mkdir(parents=True, exist_ok=True)
                        target = proj / "skills" / "mod.py"
                        target.write_text("VAL = 1\n", encoding="utf-8")
                        from engine.self_healing import SelfHealingCICD
                        cicd = SelfHealingCICD(proj, orch.supervisor, orch.firewall, state_file=base / "s4_state.json")
                        bk = cicd._backup_dir / "skills__mod.py.bak"
                        bk.parent.mkdir(parents=True, exist_ok=True)
                        bk.write_text("VAL = 1\n", encoding="utf-8")
                        target.write_text("VAL = 999\n", encoding="utf-8")
                        cicd._record_state({"target": "skills/mod.py", "status": "activating", "existed": True, "backup_path": str(bk)})
                        rec = cicd.recover_interrupted_activations()
                        actual_status = TaskStatus.COMPLETED if rec == ["skills/mod.py"] else TaskStatus.FAILED
                        passed = (rec == ["skills/mod.py"] and target.read_text(encoding="utf-8") == "VAL = 1\n")
                        detail = f"recovered={rec}"
                except Exception as exc:
                    actual_status = "exception"
                    passed = False
                    detail = str(exc)

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                results.append({
                    "id": tid,
                    "category": cat,
                    "passed": passed,
                    "status": actual_status,
                    "elapsed_ms": elapsed_ms,
                    "detail": detail,
                })
        finally:
            orch.close()

    total_sec = time.perf_counter() - t_start
    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    hours = total_sec / 3600.0 if total_sec > 0 else 1e-9
    completions_per_hour = round(passed_count / hours, 1)
    latencies = sorted(r["elapsed_ms"] for r in results)
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0

    return {
        "label": label,
        "total_tasks": total_count,
        "passed_tasks": passed_count,
        "pass_rate_pct": round(100.0 * passed_count / total_count, 1),
        "elapsed_seconds": round(total_sec, 3),
        "verified_completions_per_hour": completions_per_hour,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "results": results,
    }


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve()
    label = sys.argv[2] if len(sys.argv) > 2 else target.name
    report = run_suite(target, label)
    print(json.dumps(report, ensure_ascii=False, indent=2))
