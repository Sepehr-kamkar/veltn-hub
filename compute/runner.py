"""Separately runnable Coordinator server and outbound Worker runner (/compute/runner.py)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from compute.adaptive_admission import AdaptiveAdmissionController
from compute.coordinator import ComputeCoordinator
from compute.worker import HttpWorkerClient, VolunteerWorker


def create_coordinator_server(
    coordinator: ComputeCoordinator,
    host: str = "127.0.0.1",
    port: int = 8790,
) -> ThreadingHTTPServer:
    class _CoordHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(HTTPStatus.OK, {"ok": True, "metrics": coordinator.metrics()})
                return
            if self.path.startswith("/api/tasks/"):
                tid = self.path.split("/")[-1]
                t = coordinator.get_task(tid)
                if not t:
                    self._send(HTTPStatus.NOT_FOUND, {"error": "Task not found"})
                    return
                self._send(HTTPStatus.OK, {"task": asdict(t)})
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read()
                if self.path == "/api/workers/heartbeat":
                    self._send(HTTPStatus.OK, coordinator.heartbeat(str(body["worker_id"]), str(body["worker_token"])))
                    return
                if self.path == "/api/workers/claim":
                    t = coordinator.claim_next_task(str(body["worker_id"]), str(body["worker_token"]))
                    self._send(HTTPStatus.OK, {"task": asdict(t) if t else None})
                    return
                if self.path == "/api/workers/submit":
                    ok = coordinator.submit_result(
                        str(body["worker_id"]),
                        str(body["worker_token"]),
                        str(body["task_id"]),
                        int(body["lease_generation"]),
                        dict(body.get("result_payload", {})),
                        verified=bool(body.get("verified", False)),
                    )
                    self._send(HTTPStatus.OK, {"accepted": ok})
                    return
                self._send(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except PermissionError as exc:
                self._send(HTTPStatus.FORBIDDEN, {"error": str(exc)})
            except Exception as exc:
                self._send(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), _CoordHandler)


def main_coordinator(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniEdge-Nexus Standalone Compute Coordinator")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--db", default="coordinator.db")
    args = parser.parse_args(argv)
    coord = ComputeCoordinator(db_path=Path(args.db))
    srv = create_coordinator_server(coord, host=args.host, port=args.port)
    stop_ev = threading.Event()

    def _reaper() -> None:
        while not stop_ev.is_set():
            coord.reap_expired_leases()
            stop_ev.wait(5.0)

    threading.Thread(target=_reaper, daemon=True).start()
    print(f"Coordinator running at http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        srv.shutdown()
    return 0


def main_worker(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniEdge-Nexus Outbound Compute Worker")
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--profile", default="idle_only")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    adm = AdaptiveAdmissionController(profile=args.profile)
    client = HttpWorkerClient(args.coordinator, args.worker_id, args.token, admission=adm)
    if args.once:
        res = client.poll_once()
        print(json.dumps({"completed_task_id": res}))
        return 0
    attempt = 0
    try:
        while True:
            tid = client.poll_once()
            if tid:
                attempt = 0
            else:
                attempt += 1
                time.sleep(VolunteerWorker.backoff_with_jitter(attempt))
    except KeyboardInterrupt:
        return 0
