"""Localhost-first HTTP server for OmniEdge-Nexus with RBAC, tenant isolation, real streaming, and bounded payloads."""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import tempfile
from pathlib import Path
from typing import Any
import urllib.parse
from urllib.parse import parse_qs, urlparse

from core.ai_connections import AIConnections, ConnectedProviderPool, PRESETS
from core.backends import BackendUnavailableError, LocalQuantizedBackend, final_answer_text
from core.contracts import ErrorCode, TaskStatus
from core.voice_setup import setup_voice
from core.orchestrator import OmniEdgeOrchestrator
from core.router import RoutingRequest
from model_lab.scratch_training import run_pretrain_job
from engine.source_repair import available_sources, build_repo_manifest, resolve_model_selection, select_sources, source_excerpt, stage_edit
from engine.multifile_coding import FileEditOp, resolve_test_command
from p2p.bootstrap import manifest_from_dict, verify_manifest
from core.policy import DeploymentPolicy
from firewall.auth import AuthUser, RateLimitError
from firewall.supervisor import SupervisorViolation

UI_HTML_PATH = Path(__file__).resolve().parent / "index.html"


def _load_ui_html() -> bytes:
    if UI_HTML_PATH.exists():
        return UI_HTML_PATH.read_bytes()
    from importlib import resources
    return resources.files("ui").joinpath("index.html").read_bytes()
MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MB request body limit


def _chat_id(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"(?:default|chat-[a-f0-9-]{36})", value):
        raise ValueError("Invalid conversation ID.")
    return value


def make_handler(orchestrator: OmniEdgeOrchestrator, shutdown_callback: Any = None) -> type[BaseHTTPRequestHandler]:
    pending_repairs: dict[str, tuple[str, str, str, str]] = {}
    repair_lock = threading.Lock()

    connections = AIConnections(orchestrator.setup_engine.data_dir)
    training_lock = threading.Lock()
    training_run: dict[str, Any] = {}

    class OmniEdgeUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _save_chat_action(self, actor: AuthUser, workspace: str, thread: str, request: str, result: str, backend: str) -> None:
            for role, text in (("user", request), ("assistant", result)):
                orchestrator.memory.append_history(
                    user_id=actor.username, workspace_id=workspace, conversation_id=thread,
                    role=role, message=text, language_code="auto", backend=backend,
                )

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            limit = 17 * 1024 * 1024 if self.path == "/api/multimodal/analyze" else MAX_BODY_BYTES
            if length > limit:
                raise ValueError(f"Request body exceeds limit of {limit} bytes.")
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def _extract_token(self) -> str:
            auth_hdr = self.headers.get("Authorization", "")
            if auth_hdr.lower().startswith("bearer "):
                return auth_hdr[7:].strip()
            return self.headers.get("X-Auth-Token", "").strip()

        def _authorize_workspace(self, user: AuthUser, ws_id: str) -> str | None:
            if not orchestrator.memory.is_workspace_member(user.username, ws_id):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": f"Workspace '{ws_id}' access denied.", "error_code": ErrorCode.FORBIDDEN},
                )
                return None
            return ws_id

        def _require_role(self, min_role: str) -> AuthUser | None:
            token = self._extract_token()
            user = orchestrator.auth.authenticate_token(token)
            if not user:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Authentication required.", "error_code": ErrorCode.AUTH_REQUIRED})
                return None
            if not orchestrator.auth.has_min_role(user, min_role):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": f"Insufficient permissions. Required role: {min_role}.", "error_code": ErrorCode.FORBIDDEN},
                )
                return None
            return user

        def do_OPTIONS(self) -> None:
            from ui.routes_v1_proxy import handle_v1_options
            if handle_v1_options(self, urlparse(self.path).path):
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            from ui.routers.get_router import handle_get
            handle_get(self, orchestrator, shutdown_callback, _load_ui_html, _chat_id)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/api/admin/users":
                user = self._require_role("master_admin")
                if not user:
                    return
                try:
                    body = self._read_json()
                    target = str(body.get("username", "")).strip()
                    deleted = orchestrator.auth.delete_user(target)
                    orchestrator.supervisor.record_audit("user_deleted", {"by": user.username, "target": target})
                    self._send_json(HTTPStatus.OK, {"deleted": deleted})
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                if self.path == "/api/voice/transcribe" and not orchestrator.veltn.settings.is_allowed("allow_microphone"):
                    orchestrator.veltn.settings.record_action("allow_microphone", "voice_transcribe", False, actor="server")
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "allow_microphone is disabled in Permissions."})
                    return
                if self.path in {"/api/multimodal/analyze", "/api/voice/transcribe"} and not self._require_role("user"):
                    return
                body = self._read_json()

                from ui.routers.post_ecosystem_router import handle_post_ecosystem
                if handle_post_ecosystem(self, body, orchestrator, _chat_id):
                    return
                from ui.routers.post_veltn_router import handle_post_veltn
                if handle_post_veltn(self, body, orchestrator, _chat_id):
                    return
                from ui.routers.post_core_router import handle_post_core
                if handle_post_core(self, body, orchestrator, _chat_id):
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except SupervisorViolation as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc), "halted": orchestrator.supervisor.is_halted})
            except (PermissionError, ValueError, KeyError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})

        def _send_sse_stream(self, meta: dict[str, Any], chunk_iter: Any, on_complete: Any = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(f"event: meta\ndata: {json.dumps(meta, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()
            chunks: list[str] = []
            try:
                for chunk in chunk_iter:
                    if chunk:
                        chunks.append(chunk)
                        self.wfile.write(
                            f"event: delta\ndata: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n".encode("utf-8")
                        )
                        self.wfile.flush()
                if on_complete is not None and chunks:
                    on_complete("".join(chunks))
            except BackendUnavailableError as exc:
                self.wfile.write(
                    f"event: error\ndata: {json.dumps({'error': str(exc), 'error_code': ErrorCode.MODEL_UNAVAILABLE})}\n\n".encode("utf-8")
                )
                self.wfile.flush()
                return
            except Exception as exc:
                self.wfile.write(
                    f"event: error\ndata: {json.dumps({'error': str(exc), 'error_code': ErrorCode.TOOL_ERROR})}\n\n".encode("utf-8")
                )
                self.wfile.flush()
                return
            done_payload = {"status": TaskStatus.COMPLETED, "chars": sum(len(c) for c in chunks)}
            self.wfile.write(f"event: done\ndata: {json.dumps(done_payload)}\n\n".encode("utf-8"))
            self.wfile.flush()

    return OmniEdgeUIHandler


def create_server(
    orchestrator: OmniEdgeOrchestrator,
    host: str = "127.0.0.1",
    port: int = 8787,
    shutdown_callback: Any = None,
) -> ThreadingHTTPServer:
    _allow_docker_bind = (os.environ.get("VELTN_ALLOW_REMOTE_BIND") == "1")
    if host not in ("127.0.0.1", "localhost", "::1") and not (_allow_docker_bind and host == "0.0.0.0"):
        raise ValueError("UI server defaults to localhost only; set VELTN_ALLOW_REMOTE_BIND=1 in Docker for 0.0.0.0.")
    holder: list[ThreadingHTTPServer] = []
    def _do_shutdown() -> None:
        if holder:
            holder[0].shutdown()
            holder[0].server_close()
        if shutdown_callback is not None:
            shutdown_callback()
    from core.runtime_paths import resolve_data_dir
    from core.veltn_observability import RequestTracer
    orchestrator._request_tracer = RequestTracer(resolve_data_dir())
    _VELTN_REQ_SEMAPHORE = threading.BoundedSemaphore(64)
    orchestrator._request_semaphore = _VELTN_REQ_SEMAPHORE

    class _VeltnConcurrentHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True
        allow_reuse_address = True

    srv = _VeltnConcurrentHTTPServer((host, port), make_handler(orchestrator, shutdown_callback=_do_shutdown))
    holder.append(srv)
    return srv


if __name__ == "__main__":
    import sys
    from cli.main import main as _cli_main
    sys.exit(_cli_main(["--desktop", *sys.argv[1:]]))
