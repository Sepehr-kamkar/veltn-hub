"""CLI entrypoint for OmniEdge-Nexus."""

from __future__ import annotations

import argparse
import json
import os
import sys
from core.win_silent_subprocess import enable_silent_windows_subprocesses
enable_silent_windows_subprocesses()
import time
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.contracts import TaskStatus
from core.orchestrator import OmniEdgeOrchestrator
from core.runtime_paths import initialize_runtime
from ui.server import create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OmniEdge-Nexus CLI")
    parser.add_argument("--data-dir", type=str, default=None, help="Writable application data directory.")
    parser.add_argument("--models-dir", help="Directory for locally downloaded models.")
    parser.add_argument("--policy", type=str, default=None, help="Explicit deployment_policy.json path.")
    parser.add_argument("--query", type=str, help="Run a prompt through firewall, memory, router, and shield.")
    parser.add_argument("--council", type=str, help="Ask all configured AI APIs in parallel and pick the best answer.")
    parser.add_argument("--plan", type=str, help="Decompose and execute an autonomous goal via /engine.")
    parser.add_argument("--project", type=str, default=None, help="Authorized project directory for --plan.")
    parser.add_argument("--agents", action="store_true", help="List executable agent profiles.")
    parser.add_argument("--jobs", action="store_true", help="List persisted tasks/jobs.")
    parser.add_argument("--mcp-list", action="store_true", help="List registered MCP tools in /gateway.")
    parser.add_argument("--hal", action="store_true", help="Show discovered hardware profile (HAL).")
    parser.add_argument("--models", action="store_true", help="List verified models & compatible local models.")
    parser.add_argument("--setup-preflight", action="store_true", help="Run first-launch hardware & runtime preflight.")
    parser.add_argument("--model-lab-status", action="store_true", help="Show Model Lab environment probe, profiles, & active slot.")
    parser.add_argument("--model-lab-pilot", type=str, default=None, help="Run Model Lab pilot pipeline under an experiment ID.")
    parser.add_argument("--offline", action="store_true", help="Force offline local quantized routing.")
    parser.add_argument("--backend", choices=["auto", "cuda", "metal", "vulkan", "cpu"], default="auto", help="Force VK compute backend (default: auto).")
    parser.add_argument("--consolidate", action="store_true", help="Run sleep-inspired episodic->skill consolidation.")
    parser.add_argument("--prune", action="store_true", help="Archive and prune low-value unpinned memories.")
    parser.add_argument("--status", action="store_true", help="Show memory counts and supervisor status.")
    parser.add_argument("--p2p-status", action="store_true", help="Show P2P device identity, DHT, and network status.")
    parser.add_argument("--ui", action="store_true", help="Launch local Persian RTL / English web control panel.")
    parser.add_argument("--desktop", action="store_true", help="Single-instance desktop launch with port-conflict recovery.")
    parser.add_argument("--port", type=int, default=8787, help="Localhost port for --ui (default: 8787).")
    parser.add_argument("--reset-identity", action="store_true", help="Regenerate device_identity.json keys and reset admin auth DB on first run.")
    return parser


def _ensure_runtime_prerequisites() -> None:
    """Auto-download and install missing core Python prerequisites when launching UI/Desktop."""
    if os.environ.get("VELTN_SKIP_AUTO_INSTALL") == "1" or "unittest" in sys.modules or "pytest" in sys.modules:
        return
    try:
        import cryptography, numpy, sympy  # noqa: F401
        return
    except ImportError:
        pass
    import subprocess
    req = Path(__file__).resolve().parent.parent / "requirements.txt"
    print("[Veltn Auto-Setup] Installing missing prerequisites (numpy/cryptography/sympy)...")
    cmds = (
        [sys.executable, "-m", "pip", "install", "--prefer-binary", "--no-warn-script-location", "-r", str(req)]
        if req.is_file()
        else [sys.executable, "-m", "pip", "install", "--prefer-binary", "--no-warn-script-location", "numpy", "cryptography", "sympy"]
    )
    r = subprocess.run(cmds, cwd=str(req.parent))
    if r.returncode != 0 and req.is_file():
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--user", "--prefer-binary", "--no-warn-script-location", "-r", str(req)],
            cwd=str(req.parent),
        )


def _open_browser_reliable(url: str) -> None:
    """Open the local Veltn UI in the user's default browser reliably across Windows/macOS/Linux."""
    try:
        if os.name == "nt" and hasattr(os, "startfile"):
            os.startfile(url)  # type: ignore[attr-defined]
            return
    except Exception:
        pass
    try:
        import webbrowser as _wb
        _wb.open(url, new=2)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "reset_identity", False):
        target_data = Path(args.data_dir or os.environ.get("VELTN_DATA_DIR") or (ROOT_DIR / "data")).resolve()
        for fname in ("device_identity.json", "omniedge_auth.db", "omniedge_auth.db-wal", "omniedge_auth.db-shm"):
            fp = target_data / fname
            if fp.is_file():
                fp.unlink()
        print(f"[Veltn] Identity keys and admin auth DB reset in {target_data}. New keys will be generated automatically.")
    if args.data_dir:
        os.environ["VELTN_DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())
    if args.models_dir:
        os.environ["OMNIEDGE_MODELS_DIR"] = args.models_dir
    if getattr(args, "backend", "auto") and args.backend != "auto":
        os.environ["VELTN_VK_BACKEND"] = args.backend
    try:
        paths = initialize_runtime(cli_data_dir=args.data_dir, cli_policy_path=args.policy)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(json.dumps({"status": TaskStatus.FAILED, "error_code": "CONFIG_ERROR", "error": str(exc)}, ensure_ascii=False))
        return 2

    orch = OmniEdgeOrchestrator(
        root_dir=paths.data_dir,
        policy_path=paths.policy_path,
        db_path=paths.db_path,
        audit_log_path=paths.audit_log_path,
    )
    exit_code = 0
    try:
        if args.ui or args.desktop:
            _ensure_runtime_prerequisites()
            from core.desktop_launcher import DesktopInstanceManager
            mgr = DesktopInstanceManager(paths.data_dir)
            inst = mgr.acquire_or_reconnect(preferred_port=args.port)
            if inst.reused_existing:
                reuse_url = f"http://127.0.0.1:{inst.port}/"
                print(json.dumps({"reused_existing": True, "url": reuse_url.rstrip("/"), "pid": inst.pid, "handoff_token": inst.handoff_token}))
                if (args.desktop or args.ui) and not os.environ.get("OMNIEDGE_NO_BROWSER"):
                    _open_browser_reliable(reuse_url)
                return 0
            orch.lifecycle.mark_active("ui_server", reason="Desktop/Web UI open", ownership="app_owned")
            _srv_box = []
            def _shutdown_veltn_server() -> None:
                time.sleep(0.25)
                try:
                    if _srv_box:
                        _srv_box[0].shutdown()
                except Exception:
                    pass
                try:
                    mgr.release()
                except Exception:
                    pass
                os._exit(0)
            server = create_server(orch, host="127.0.0.1", port=inst.port, shutdown_callback=_shutdown_veltn_server)
            _srv_box.append(server)
            url = f"http://127.0.0.1:{inst.port}/"
            print(f"Veltn local UI running at {url}")
            if (args.desktop or args.ui) and not os.environ.get("OMNIEDGE_NO_BROWSER"):
                import socket as _sock, threading as _th
                def _open_when_ready() -> None:
                    for _ in range(100):
                        try:
                            with _sock.create_connection(("127.0.0.1", int(inst.port)), timeout=0.2):
                                _open_browser_reliable(url)
                                return
                        except OSError:
                            time.sleep(0.1)
                    _open_browser_reliable(url)
                _th.Thread(target=_open_when_ready, daemon=True).start()
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                orch.lifecycle.quit_and_stop_all()
            finally:
                server.server_close()
                mgr.release()
            return 0
        if args.hal:
            print(json.dumps(asdict(orch.hardware), ensure_ascii=False, indent=2))
        if args.setup_preflight:
            print(json.dumps({"preflight": asdict(orch.setup_engine.run_preflight()), "state": orch.setup_engine.load_state()}, ensure_ascii=False, indent=2))
        if args.model_lab_status:
            from model_lab.profiles import DEFAULT_PROFILES, DEFAULT_SCRATCH_SPEC
            probe = orch.model_lab.acquisition.probe_environment()
            print(json.dumps({
                "environment": asdict(probe),
                "active_model": orch.model_lab.get_active_model(),
                "serving_model": orch.model_lab.get_serving_model(),
                "profiles": {k: asdict(v) for k, v in DEFAULT_PROFILES.items()},
            }, ensure_ascii=False, indent=2))
        if args.model_lab_pilot:
            res = orch.model_lab.run_pilot_pipeline(experiment_id=args.model_lab_pilot, is_offline=args.offline)
            print(json.dumps({
                "ok": res.get("ok", False),
                "experiment_id": args.model_lab_pilot,
                "is_pilot": res.get("is_pilot", True),
                "environment_blocker": res.get("environment_blocker"),
                "activation": res.get("activation"),
            }, ensure_ascii=False, indent=2))
        if args.models:
            compatible = [m.model_id for m in orch.model_registry.compatible_local_models(orch.hardware)]
            print(
                json.dumps(
                    {
                        "active_cloud": orch.model_registry.active_cloud_id,
                        "active_local": orch.model_registry.active_local_id,
                        "compatible_local_models": compatible,
                        "total_verified_models": len(orch.model_registry.list_all()),
                        "providers": orch.council.list_providers(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        if args.council:
            verdict = orch.ask_ai_council(args.council)
            print(
                json.dumps(
                    {
                        "best_provider": verdict.best_provider,
                        "best_response": verdict.best_response,
                        "opinions": [
                            {
                                "provider": o.provider_id,
                                "role": o.role,
                                "ok": o.ok,
                                "score": o.score,
                                "code_verified": o.code_verified,
                            }
                            for o in verdict.opinions
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        if args.query:
            outcome = orch.handle_query(args.query, is_offline=args.offline)
            print(
                json.dumps(
                    {
                        "accepted": outcome.accepted,
                        "status": outcome.status,
                        "error_code": outcome.error_code,
                        "reason": outcome.reason,
                        "backend": outcome.routing.target_backend if outcome.routing else None,
                        "requested_model": outcome.routing.requested_model if outcome.routing else None,
                        "actual_model": outcome.response.model_id if outcome.response else None,
                        "fallback_used": outcome.routing.fallback_used if outcome.routing else None,
                        "verification": asdict(outcome.verification),
                        "response": outcome.response.text if outcome.response else None,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            if outcome.status != TaskStatus.COMPLETED:
                exit_code = 1
        if args.plan:
            job_id, plan = orch.task_engine.submit_and_run(args.plan, project_dir=Path(args.project).resolve() if args.project else None)
            print(
                json.dumps(
                    {
                        "job_id": job_id,
                        "objective": plan.objective,
                        "completed": plan.completed,
                        "status": plan.status,
                        "error_code": plan.error_code,
                        "result_output": plan.result_output,
                        "verification_summary": plan.verification_summary,
                        "steps": [
                            {"id": s.step_id, "status": s.status, "attempts": s.attempts, "output": s.output}
                            for s in plan.steps
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            if not plan.completed:
                exit_code = 1
        if args.agents:
            print(json.dumps({"agents": [asdict(a) for a in orch.agent_registry.list_profiles()]}, ensure_ascii=False, indent=2))
        if args.jobs:
            print(json.dumps({"jobs": orch.task_engine.list_jobs("system")}, ensure_ascii=False, indent=2))
        if args.mcp_list:
            print(json.dumps({"mcp_tools": orch.gateway.list_tools()}, ensure_ascii=False))
        if args.consolidate:
            promoted = orch.memory.consolidate()
            print(json.dumps({"consolidated_skills": promoted}, ensure_ascii=False))
        if args.prune:
            pruned = orch.memory.prune_low_value()
            print(json.dumps({"pruned_records": pruned}, ensure_ascii=False))
        if args.p2p_status:
            print(json.dumps(orch.p2p_status(), ensure_ascii=False, indent=2))
        if args.status or not any(
            [args.setup_preflight, args.query, args.council, args.plan, args.agents, args.jobs, args.mcp_list, args.hal, args.models, args.model_lab_status, args.model_lab_pilot, args.consolidate, args.prune, args.p2p_status]
        ):
            print(
                json.dumps(
                    {
                        "data_dir": str(paths.data_dir),
                        "policy_source": paths.policy_source,
                        "halted": orch.supervisor.is_halted,
                        "allow_network": orch.policy.allow_network,
                        "memory_total": orch.memory.count(),
                        "memory_procedural": orch.memory.count("procedural"),
                        "memory_skills": orch.memory.count("skill"),
                        "mcp_tools": orch.gateway.list_tools(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return exit_code
    finally:
        orch.close()


if __name__ == "__main__":
    raise SystemExit(main())
