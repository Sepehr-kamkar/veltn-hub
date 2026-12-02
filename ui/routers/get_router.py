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




def handle_get(self: Any, orchestrator: OmniEdgeOrchestrator, shutdown_callback: Any, _load_ui_html: Any, _chat_id: Any) -> None:
    parsed = urlparse(self.path)
    route = parsed.path

    if route in ("/", "/index.html"):
        html = _load_ui_html()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)
        return

    if route == "/api/auth/me":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        self._send_json(
            HTTPStatus.OK,
            {
                "has_master_admin": orchestrator.auth.has_master_admin(),
                "authenticated": user is not None,
                "username": user.username if user else None,
                "role": user.role if user else None,
            },
        )
        return

    if route in ("/health", "/api/health"):
        report = orchestrator.get_health_report() if hasattr(orchestrator, "get_health_report") else {"ok": True}
        self._send_json(HTTPStatus.OK if report.get("ok", True) else HTTPStatus.SERVICE_UNAVAILABLE, report)
        return

    from ui.routes_i18n_vk import handle_modular_get
    if handle_modular_get(self, self.path, orchestrator):
        return

    if route.startswith("/v1/"):
        from ui.routes_v1_proxy import handle_v1_get
        if handle_v1_get(self, route, orchestrator):
            return

    if route == "/api/system/telemetry":
        hw = getattr(orchestrator, "hardware", None)
        ram_total_mb = int(getattr(hw, "total_ram_mb", 0) or 0)
        ram_used_mb = 0
        cpu_load_pct = 0.0
        try:
            if Path("/proc/meminfo").is_file():
                mi = {}
                for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        mi[k.strip()] = int(v.strip().split()[0])
                if mi.get("MemTotal"):
                    ram_total_mb = mi["MemTotal"] // 1024
                    avail_kb = mi.get("MemAvailable", mi.get("MemFree", 0))
                    ram_used_mb = max(0, (mi["MemTotal"] - avail_kb) // 1024)
            if hasattr(os, "getloadavg"):
                cpu_cnt = max(1, os.cpu_count() or 1)
                cpu_load_pct = round(min(100.0, (os.getloadavg()[0] / cpu_cnt) * 100.0), 1)
        except Exception:
            pass
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "cpu_cores": int(os.cpu_count() or getattr(hw, "cpu_cores", 1) or 1),
            "cpu_load_pct": cpu_load_pct,
            "ram_total_mb": ram_total_mb,
            "ram_used_mb": ram_used_mb,
            "ram_used_pct": round((ram_used_mb / ram_total_mb) * 100.0, 1) if ram_total_mb > 0 else 0.0,
            "gpu_name": str(getattr(hw, "gpu_name", "") or "CPU"),
            "vram_mb": int(getattr(hw, "vram_mb", 0) or 0),
        })
        return

    if route == "/api/veltn/forge/status":
        actor = self._require_role("user")
        if not actor:
            return
        self._send_json(HTTPStatus.OK, orchestrator.veltn.forge.status())
        return

    if route == "/api/veltn/kernel/benchmark":
        actor = self._require_role("user")
        if not actor:
            return
        bench = orchestrator.veltn.native.benchmark_kernel_suite()
        bench["rtk_gain"] = orchestrator.veltn.rtk.get_gain_report(days=90)
        bench["paged_kv"] = orchestrator.veltn.paged_kv.stats()
        bench["radix_prefix_cache"] = orchestrator.veltn.radix_cache.stats()
        bench["speculative_decoding"] = orchestrator.veltn.speculative.stats()
        self._send_json(HTTPStatus.OK, bench)
        return

    if route == "/api/veltn/rtk/gain":
        actor = self._require_role("user")
        if not actor:
            return
        days_val = int(parse_qs(parsed.query).get("days", ["90"])[0] or "90")
        self._send_json(HTTPStatus.OK, orchestrator.veltn.rtk.get_gain_report(days=days_val))
        return

    if route == "/api/veltn/rtk/recall":
        actor = self._require_role("user")
        if not actor:
            return
        h_val = (parse_qs(parsed.query).get("hash", [""])[0] or "").strip()
        res = orchestrator.veltn.rtk.recall(h_val)
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.NOT_FOUND, res)
        return

    if route == "/api/veltn/runtime/tuning":
        cur = orchestrator.veltn.settings.get()
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "gguf_n_gpu_layers": int(cur.get("gguf_n_gpu_layers", -1)),
            "gguf_n_ctx": int(cur.get("gguf_n_ctx", 8192)),
            "gguf_n_threads": int(cur.get("gguf_n_threads", max(2, (os.cpu_count() or 4) // 2))),
            "speculative_lookahead": int(cur.get("speculative_lookahead", 4)),
        })
        return

    if route == "/api/ecosystem/overview":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        uid = user.username if user else "admin"
        self._send_json(HTTPStatus.OK, {"ok": True, **orchestrator.agent_ecosystem.get_overview(user_id=uid)})
        return

    if route == "/api/ecosystem/packages":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        uid = user.username if user else "admin"
        qs = urllib.parse.parse_qs(parsed.query)
        pkgs = orchestrator.agent_ecosystem.registry.list_packages(
            package_type=(qs.get("type", [""])[0] or ""),
            category=(qs.get("category", [""])[0] or ""),
            search=(qs.get("search", [""])[0] or ""),
            user_id=uid,
            workspace_id=(qs.get("workspace_id", ["default"])[0] or "default"),
            sort_by=(qs.get("sort", ["updated_at"])[0] or "updated_at"),
        )
        page = max(1, int(qs.get("page", ["1"])[0] or "1"))
        page_size = max(1, min(100, int(qs.get("page_size", ["12"])[0] or "12")))
        start_i = (page - 1) * page_size
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "total": len(pkgs),
            "page": page,
            "page_size": page_size,
            "packages": pkgs[start_i:start_i + page_size],
        })
        return

    if route == "/api/ecosystem/executions":
        qs = urllib.parse.parse_qs(parsed.query)
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "executions": orchestrator.agent_ecosystem.registry.list_executions(
                package_id=(qs.get("package_id", [""])[0] or ""),
                limit=min(200, int(qs.get("limit", ["50"])[0] or "50")),
            ),
        })
        return

    if route == "/api/ecosystem/audit":
        self._send_json(HTTPStatus.OK, {"ok": True, "audit": orchestrator.agent_ecosystem.registry.list_audit(limit=100)})
        return

    if route == "/api/ecosystem/categories":
        from core.agent_ecosystem.detector import ENTERPRISE_CATEGORIES
        self._send_json(HTTPStatus.OK, {"ok": True, "categories": list(ENTERPRISE_CATEGORIES)})
        return

    if route == "/api/status":
        try:
            import os as _os
            from core.identity_reset import ensure_fresh_device_identity
            _id_reset = ensure_fresh_device_identity(Path(_os.environ.get("VELTN_DATA_DIR", "data")))
        except Exception:
            _id_reset = {"reset_performed": False, "device_id": "", "ui_notice": ""}
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "device_id": _id_reset.get("device_id", ""),
                "identity_reset_notice": _id_reset.get("ui_notice", ""),
                "halted": orchestrator.supervisor.is_halted,
                "allow_network": orchestrator.supervisor.policy.allow_network,
                "active_cloud_model": orchestrator.model_registry.active_cloud_id,
                "active_local_model": orchestrator.model_registry.active_local_id,
                "memory_total": orchestrator.memory.count(),
                "mcp_tools": orchestrator.gateway.list_tools(),
            },
        )
        return

    if route == "/api/models":
        user = self._require_role("user")
        if not user:
            return
        self._send_json(
            HTTPStatus.OK,
            {
                "active_cloud": orchestrator.model_registry.active_cloud_id,
                "active_local": orchestrator.model_registry.active_local_id,
                "models": [asdict(m) for m in orchestrator.model_registry.list_all()],
            },
        )
        return

    if route == "/api/hal":
        self._send_json(HTTPStatus.OK, asdict(orchestrator.hardware))
        return

    if route == "/api/ai-connections":
        actor = self._require_role("admin")
        if not actor:
            return
        self._send_json(HTTPStatus.OK, {
            "connections": connections.list(actor.username),
            "presets": PRESETS,
        })
        return

    if route in {"/api/history", "/api/conversations"}:
        user = self._require_role("user")
        if not user:
            return
        ws_id = self._authorize_workspace(user, parse_qs(parsed.query).get("workspace_id", [f"ws:{user.username}"])[0])
        if not ws_id:
            return
        if route == "/api/conversations":
            self._send_json(HTTPStatus.OK, {"conversations": orchestrator.memory.list_conversations(user.username, ws_id)})
            return
        query = parse_qs(parsed.query)
        try:
            conversation = _chat_id(query["conversation_id"][0]) if "conversation_id" in query else None
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        entries = orchestrator.memory.get_history(user_id=user.username, workspace_id=ws_id,
                                                  conversation_id=conversation, limit=50)
        self._send_json(HTTPStatus.OK, {"history": [asdict(e) for e in entries]})
        return

    if route == "/api/policy":
        if not self._require_role("admin"):
            return
        pol = orchestrator.supervisor.policy
        self._send_json(
            HTTPStatus.OK,
            {
                "policy_hash": pol.canonical_hash(),
                "max_memory_mb": pol.max_memory_mb,
                "max_cpu_seconds_per_task": pol.max_cpu_seconds_per_task,
                "max_cloud_tokens_per_day": pol.max_cloud_tokens_per_day,
                "max_daily_spend_usd": pol.max_daily_spend_usd,
                "allow_network": pol.allow_network,
                "allowed_domains": list(pol.allowed_domains),
                "protected_paths": list(pol.protected_paths),
            },
        )
        return

    if route == "/api/admin/firewall":
        if not self._require_role("admin"):
            return
        self._send_json(HTTPStatus.OK, orchestrator.firewall.get_config())
        return

    if route == "/api/models/registered":
        if not self._require_role("user"):
            return
        from dataclasses import asdict as _asdict
        self._send_json(HTTPStatus.OK, {"models": [_asdict(m) for m in orchestrator.model_registry.list_registered()]})
        return
    if route == "/api/models/local":
        if not self._require_role("admin"):
            return
        models = orchestrator.setup_engine.models_dir
        state = orchestrator.setup_engine.load_state()
        active = Path(str(state.get("model_path") or "")).resolve() if state.get("model_ready") else None
        roots = {models, orchestrator.setup_engine.locations["models_dir"]}
        found = {
            p.resolve() for root in roots for p in root.rglob("*.gguf") if p.is_file()
        }
        found.update(
            path.resolve() for model in orchestrator.model_registry.list_registered()
            if model.artifact_path and (path := Path(model.artifact_path)).suffix.lower() == ".gguf" and path.is_file()
        )
        if active and active.suffix.lower() == ".gguf" and active.is_file():
            found.add(active)
        self._send_json(HTTPStatus.OK, {"models": [
            {"name": path.name, "path": str(path), "active": path == active}
            for path in sorted(found)
        ]})
        return
    if route == "/favicon.ico":
        ico_p = Path(__file__).with_name("omniedge.ico")
        if ico_p.is_file():
            data = ico_p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/x-icon")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(204)
            self.end_headers()
        return
    if route == "/api/veltn/autopilot/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.autopilot.status())
        return
    if route == "/api/veltn/knowledge":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.knowledge.list_documents())
        return
    if route == "/api/veltn/vectordb/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.knowledge.get_status())
        return
    if route == "/api/veltn/sentinel/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.sentinel.status())
        return
    if route == "/api/veltn/sentinel/approvals":
        self._send_json(HTTPStatus.OK, {"ok": True, "approvals": orchestrator.veltn.sentinel.list_approvals()})
        return
    if route == "/api/veltn/sentinel/report":
        tid = (qs.get("task_id", [""])[0] or "").strip()
        md = orchestrator.veltn.sentinel.export_markdown_report(tid)
        self._send_json(HTTPStatus.OK, {"ok": True, "task_id": tid, "markdown": md})
        return
    if route == "/api/veltn/sentinel/graph":
        tid = (qs.get("task_id", [""])[0] or "").strip() or None
        self._send_json(HTTPStatus.OK, {"ok": True, **orchestrator.veltn.sentinel.graph.snapshot(tid)})
        return
    if route == "/api/veltn/polyglot/status":
        caps = orchestrator.veltn.polyglot.list_capabilities()
        caps["agents"] = [
            {"role": p.role, "purpose": p.purpose, "polyglot_languages": p.polyglot_languages, "permissions": list(p.tool_permissions)}
            for p in orchestrator.agent_registry.list_profiles()
        ]
        self._send_json(HTTPStatus.OK, caps)
        return
    if route == "/.well-known/agent.json":
        host = self.headers.get("Host", "127.0.0.1:8787")
        self._send_json(HTTPStatus.OK, orchestrator.veltn.a2a.get_agent_card(host_url=f"http://{host}"))
        return
    if route == "/api/veltn/browser/preview":
        from core.veltn_browser import VeltnUserBrowser
        import html as _html_esc
        try:
            _q = parse_qs(parsed.query)
            target_u = (_q.get("url") or [""])[0].strip()
            _ok, html_doc = VeltnUserBrowser.render_safe_preview_html(target_u)
        except Exception as _bexc:
            html_doc = (
                "<!doctype html><html><body style='background:#0f1117;color:#f87171;font-family:system-ui,sans-serif;padding:24px;'>"
                f"<h3>Preview Notice</h3><p>{_html_esc.escape(str(_bexc))}</p></body></html>"
            )
        raw = html_doc.encode("utf-8", errors="replace")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.end_headers()
        self.wfile.write(raw)
        return
    if route == "/api/veltn/online-models/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.online_models.get_public_status())
        return
    if route == "/api/veltn/relay/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.relay.status())
        return
    if route == "/api/veltn/self-healer/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.self_healer.status())
        return
    if route == "/api/veltn/rsi/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.rsi.status())
        return
    if route == "/api/veltn/i18n":
        from core.veltn_i18n import get_i18n_bundle
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        req_lang = (qs.get("lang") or [orchestrator.veltn.settings.get().get("ui_language", "en")])[0]
        self._send_json(HTTPStatus.OK, get_i18n_bundle(req_lang))
        return
    if route == "/api/veltn/settings":
        client_ip = (self.client_address[0] if self.client_address else "127.0.0.1")
        is_loopback = client_ip in ("127.0.0.1", "::1", "localhost")
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "settings": orchestrator.veltn.settings.get(),
            "catalog": orchestrator.veltn.settings.catalog(),
            "client_ip": client_ip,
            "is_loopback_client": is_loopback,
        })
        return
    if route == "/api/veltn/permissions/audit":
        actor = self._require_role("admin")
        if not actor:
            return
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "items": orchestrator.veltn.settings.list_audit(limit=120),
        })
        return
    if route == "/api/veltn/voice/presets":
        from core.veltn_voice_tts import VOICE_PRESETS
        self._send_json(HTTPStatus.OK, {"ok": True, "presets": VOICE_PRESETS})
        return
    if route == "/api/veltn/memory/long-term":
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "facts": orchestrator.veltn.long_term_memory.list_facts(limit=100),
        })
        return
    if route == "/api/veltn/evolution/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.evolution_loop.status())
        return
    if route == "/api/veltn/confirm/pending":
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "auto_confirm_mode": orchestrator.veltn.settings.is_allowed("auto_confirm_mode"),
            "items": orchestrator.veltn.evolution_loop.list_pending_confirmations(),
        })
        return
    if route == "/ws/voice":
        if not orchestrator.veltn.settings.is_allowed("allow_microphone"):
            orchestrator.veltn.settings.record_action("allow_microphone", "voice_websocket", False, actor="server")
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "allow_microphone is disabled in Permissions."})
            return
        ws_key = self.headers.get("Sec-WebSocket-Key", "").strip()
        if not ws_key:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "WebSocket Upgrade header (Sec-WebSocket-Key) required."})
            return
        from core.veltn_voice_pipeline import RealtimeVoiceSession, handle_voice_websocket
        sid = (urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("session_id") or ["default"])[0]
        sess = orchestrator.veltn.voice_sessions.setdefault(sid, RealtimeVoiceSession(session_id=sid))

        def _ws_llm(text: str, lang: str, hist: list[dict[str, str]]):
            from core.veltn_voice_pipeline import extract_reply_text
            try:
                outcome = orchestrator.handle_query(text, workspace_id=sid, conversation_id=sid, is_voice=True)
                reply = extract_reply_text(outcome)
            except Exception:
                reply = ""
            if not reply:
                reply = "دریافت شد! چطور می‌توانم کمکتان کنم؟" if lang == "fa" else "Got it! How can I help you next?"
            for w in reply.split(" "):
                yield w + " "

        def _ws_tts(sentence: str, lang: str) -> bytes:
            import base64 as _b64
            try:
                from core.veltn_voice_tts import VeltnNeuralVoiceEngine
                r = VeltnNeuralVoiceEngine.synthesize_mp3(sentence, lang_hint=lang, is_offline=False)
                if r.get("ok") and r.get("audio_base64"):
                    return _b64.b64decode(r["audio_base64"])
            except Exception:
                pass
            return b""

        def _ws_stt(pcm16_bytes: bytes) -> tuple[str, str]:
            from core.veltn_voice_pipeline import pcm16_to_wav_bytes, detect_utterance_language
            wav_bytes = pcm16_to_wav_bytes(pcm16_bytes, sample_rate=16000, channels=1)
            binary, model = None, None
            try:
                binary, model = setup_voice(orchestrator.setup_engine.data_dir, orchestrator.policy.allow_network)
            except Exception:
                pass
            try:
                txt, lang = orchestrator.multimodal.transcribe_wav(wav_bytes, binary=binary, model=model, with_language=True)
                detected = detect_utterance_language(txt, stt_lang_hint=str(lang or ""))
                return str(txt or "").strip(), detected
            except Exception:
                return "", ""

        handle_voice_websocket(
            self.rfile,
            self.wfile,
            ws_key,
            session=sess,
            llm_token_stream=_ws_llm,
            tts_synth_sentence=_ws_tts,
            stt_transcribe_pcm16=_ws_stt,
        )
        self.close_connection = True
        return
    if route == "/api/veltn/https/status":
        from core.veltn_https import ensure_local_https_certs
        self._send_json(HTTPStatus.OK, ensure_local_https_certs(orchestrator.veltn.executor.data_dir))
        return
    if route == "/api/veltn/env":
        self._send_json(HTTPStatus.OK, {"ok": True, "env": orchestrator.veltn.executor.detect_environment()})
        return
    if route == "/api/veltn/diagnostics/downloads":
        from core.veltn_downloader import list_download_diagnostics
        self._send_json(HTTPStatus.OK, {"ok": True, "items": list_download_diagnostics(orchestrator.veltn.executor.data_dir)})
        return
    if route == "/api/veltn/engram/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.engram.stats())
        return
    if route == "/api/veltn/frontier/status":
        self._send_json(HTTPStatus.OK, {
            "hipporag_graph": orchestrator.veltn.knowledge.hippo_graph.stats(),
            "titans_memory": orchestrator.veltn.titans.stats(),
            "turboquant": {"bits_per_coord": 3, "approx_compression_vs_float32": "10.6x"},
            "mtp_speculative": "auto_single_user",
        })
        return
    if route == "/api/veltn/neuro-dna/benchmark":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.neuro_dna.benchmark())
        return
    if route == "/api/veltn/mcp/tools":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.mcp.list_tools())
        return
    if route == "/api/veltn/diagnostics/full":
        from core.veltn_diagnostics import run_full_diagnostics
        self._send_json(HTTPStatus.OK, run_full_diagnostics(orchestrator.veltn, orchestrator.agent_registry))
        return
    if route == "/api/veltn/chronicle/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.chronicle.stats())
        return
    if route == "/api/veltn/benchmark/run":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.run_local_benchmark())
        return
    if route == "/api/veltn/trainer/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.trainer.status())
        return
    if route == "/api/veltn/omnimodal/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.omnimodal.detect_toolchains())
        return
    if route == "/api/veltn/rag-llm/status":
        hw = orchestrator.veltn.accelerator.detect()
        vdb = orchestrator.veltn.knowledge.get_status()
        apis = orchestrator.ai_connections.list_connections(enabled_only=True) if getattr(orchestrator, "ai_connections", None) else []
        self._send_json(HTTPStatus.OK, {
            "rag": {
                "ready": True,
                "formats": ["pdf", "docx", "xlsx", "pptx", "html", "md", "txt", "csv", "json", "code"],
                "chunker": "sentence_paragraph_aware",
                "reranker": "hybrid_rrf_phrase_coverage",
                "vectordb": vdb,
            },
            "llm": {
                "ready": True,
                "autorouter": "zero_config_active",
                "hardware": hw,
                "connected_api_count": len(apis),
                "polyglot_languages": 24,
                "warroom_agents": len(orchestrator.agent_registry.list_profiles()),
            },
        })
        return
    if route == "/api/veltn/accelerator/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.accelerator.detect())
        return
    if route == "/api/veltn/updater/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.updater.status())
        return
    if route == "/api/veltn/marketplace":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.marketplace.list_catalog(orchestrator.veltn.skills))
        return
    if route == "/api/veltn/quantum/status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.quantum.detect_quantum_backends())
        return
    if route == "/api/veltn/warroom/history":
        self._send_json(HTTPStatus.OK, {
            "sessions": orchestrator.veltn.warroom.list_history(limit=15),
            "agents": [{"role": p.role, "purpose": p.purpose} for p in orchestrator.agent_registry.list_profiles()],
        })
        return
    if route == "/api/veltn/skills":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.skills.list_grouped())
        return
    if route == "/api/veltn/hub/config":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.hub.public_config(orchestrator.veltn.hub.load_config()))
        return
    if route == "/api/veltn/engine-status":
        self._send_json(HTTPStatus.OK, orchestrator.veltn.status())
        return
    if route == "/api/setup/fit-plan":
        from dataclasses import asdict as _asdict
        from core.model_fit import plan_model_placement, probe_bandwidth
        from core.inference_daemon import detect_running_local_server
        bw = probe_bandwidth(hardware=orchestrator.hardware, quick=True)
        plans = [
            _asdict(plan_model_placement("qwen2.5:14b-instruct-q4_K_M", 14.0, 14.0, 4.5, 8192, 48, bw=bw)),
            _asdict(plan_model_placement("qwen2.5:32b-instruct-q4_K_M", 32.0, 32.0, 4.5, 8192, 64, bw=bw)),
            _asdict(plan_model_placement("qwen3.6-35b-a3b-moe", 35.0, 3.0, 4.5, 8192, 40, bw=bw)),
            _asdict(plan_model_placement("glm-5.2-744b-moe", 744.0, 40.0, 4.0, 8192, 61, bw=bw)),
        ]
        running = detect_running_local_server()
        self._send_json(HTTPStatus.OK, {
            "bandwidth": _asdict(bw),
            "plans": plans,
            "running_server": _asdict(running) if running else None,
        })
        return
    if route == "/api/setup/status":
        from dataclasses import asdict as _asdict
        pre = orchestrator.setup_engine.run_preflight(hardware=orchestrator.hardware)
        st = orchestrator.setup_engine.load_state()
        self._send_json(HTTPStatus.OK, {"preflight": _asdict(pre), "state": st})
        return
    if route == "/api/model-lab/chat-training":
        actor = self._require_role("admin")
        if not actor:
            return
        requested = parse_qs(parsed.query).get("run", [""])[0]
        with training_lock:
            result = dict(training_run) if training_run.get("owner") == actor.username and training_run.get("run_id") == requested else {}
        if not result:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Training run not found."})
            return
        result.pop("owner", None)
        self._send_json(HTTPStatus.OK, result)
        return
    if route == "/api/model-lab/status":
        user = self._require_role("user")
        if not user:
            return
        from dataclasses import asdict as _asdict
        from model_lab.profiles import DEFAULT_PROFILES, DEFAULT_SCRATCH_SPEC
        probe = orchestrator.model_lab.acquisition.probe_environment()
        self._send_json(HTTPStatus.OK, {
            "environment": _asdict(probe),
            "active_model": orchestrator.model_lab.get_active_model(),
            "profiles": {k: _asdict(v) for k, v in DEFAULT_PROFILES.items()},
            "scratch_track": _asdict(DEFAULT_SCRATCH_SPEC),
        })
        return
    if route == "/api/admin/dependencies":
        if not self._require_role("admin"):
            return
        self._send_json(HTTPStatus.OK, orchestrator.dep_manager.list_status())
        return

    if route == "/api/admin/controls":
        if not self._require_role("admin"):
            return
        self._send_json(HTTPStatus.OK, {
            "firewall": orchestrator.firewall.get_config(),
            "supervisor_halted": orchestrator.supervisor.is_halted,
            "policy": {
                "max_memory_mb": orchestrator.policy.max_memory_mb,
                "max_cpu_seconds_per_task": orchestrator.policy.max_cpu_seconds_per_task,
                "max_cloud_tokens_per_day": orchestrator.policy.max_cloud_tokens_per_day,
                "max_daily_spend_usd": orchestrator.policy.max_daily_spend_usd,
                "allow_network": orchestrator.policy.allow_network,
                "allowed_domains": list(orchestrator.policy.allowed_domains),
            },
            "p2p": orchestrator.p2p_status(),
            "active_model_id": (getattr(orchestrator.model_registry, "active_local_id", None) or getattr(orchestrator.model_registry, "active_cloud_id", None)),
        })
        return

    if route == "/api/admin/users":
        if not self._require_role("admin"):
            return
        users = orchestrator.auth.list_users()
        self._send_json(
            HTTPStatus.OK,
            {"users": [{"username": u.username, "role": u.role, "created_at": u.created_at} for u in users]},
        )
        return

    if route == "/api/memory/list":
        user = self._require_role("user")
        if not user:
            return
        qs = parse_qs(parsed.query)
        query = qs.get("q", [""])[0]
        tier = qs.get("tier", [""])[0] or None
        ws_id = self._authorize_workspace(user, qs.get("workspace_id", [f"ws:{user.username}"])[0])
        if not ws_id:
            return
        # Strict owner predicate enforced on all memory queries
        records = orchestrator.memory.search(
            query, tier=tier, limit=30, owner_id=user.username, workspace_id=ws_id, include_shared=False
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "records": [
                    {
                        "id": r.id, "tier": r.tier, "title": r.title, "content": r.content,
                        "importance": r.importance, "is_pinned": r.is_pinned,
                        "owner_id": r.owner_id, "tags": list(r.tags),
                    }
                    for r in records
                ]
            },
        )
        return

    if route == "/api/projects":
        user = self._require_role("user")
        if not user:
            return
        ws_id = self._authorize_workspace(user, parse_qs(parsed.query).get("workspace_id", [f"ws:{user.username}"])[0])
        if not ws_id:
            return
        self._send_json(HTTPStatus.OK, {"projects": orchestrator.memory.list_projects(ws_id)})
        return

    if route == "/api/lifecycle":
        user = self._require_role("user")
        if not user:
            return
        self._send_json(HTTPStatus.OK, orchestrator.lifecycle.snapshot())
        return

    if route == "/api/models/readiness":
        user = self._require_role("user")
        if not user:
            return
        health = orchestrator.router._local.check_health() if hasattr(orchestrator.router._local, "check_health") else None
        healthy = bool(health and health.healthy)
        self._send_json(HTTPStatus.OK, orchestrator.model_manager.get_readiness(healthy, orchestrator.model_registry.active_local_id))
        return

    if route == "/api/admission":
        user = self._require_role("user")
        if not user:
            return
        self._send_json(HTTPStatus.OK, {"profile": orchestrator.admission.profile})
        return

    if route == "/api/p2p/status":
        user = self._require_role("user")
        if not user:
            return
        self._send_json(HTTPStatus.OK, orchestrator.p2p_status())
        return

    if route == "/api/p2p/peers":
        user = self._require_role("user")
        if not user:
            return
        self._send_json(HTTPStatus.OK, orchestrator.p2p_peers())
        return

    if route == "/api/devices":
        user = self._require_role("user")
        if not user:
            return
        self._send_json(
            HTTPStatus.OK,
            {
                "hardware": asdict(orchestrator.hardware),
                "workers": orchestrator.coordinator.list_workers(),
                "pool_metrics": orchestrator.coordinator.metrics(),
            },
        )
        return

    if route == "/api/agents":
        user = self._require_role("user")
        if not user:
            return
        self._send_json(HTTPStatus.OK, {"agents": [asdict(a) for a in orchestrator.agent_registry.list_profiles()]})
        return

    if route == "/api/attachments/get":
        user = self._require_role("user")
        if not user:
            return
        qs = parse_qs(parsed.query)
        ws_id = self._authorize_workspace(user, (qs.get("workspace_id") or [f"ws:{user.username}"])[0])
        if not ws_id:
            return
        att_id = (qs.get("attachment_id") or [""])[0]
        try:
            rec = orchestrator.attachments.get_authorized(att_id, workspace_id=ws_id)
        except PermissionError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc), "error_code": ErrorCode.FORBIDDEN})
            return
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, {
            "attachment_id": rec.file_id,
            "filename": rec.filename,
            "workspace_id": rec.workspace_id,
            "sha256": rec.sha256,
            "size_bytes": rec.size_bytes,
        })
        return

    if route == "/api/artifacts/download":
        user = self._require_role("user")
        if not user:
            return
        qs = parse_qs(parsed.query)
        ws_id = self._authorize_workspace(user, (qs.get("workspace_id") or [f"ws:{user.username}"])[0])
        if not ws_id:
            return
        art_id = (qs.get("artifact_id") or [""])[0]
        try:
            rec = orchestrator.attachments.get_authorized(art_id, workspace_id=ws_id, expected_kind="artifact")
        except PermissionError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc), "error_code": ErrorCode.FORBIDDEN})
            return
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return
        raw_bytes = rec.storage_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{rec.filename}"')
        self.send_header("Content-Length", str(len(raw_bytes)))
        self.end_headers()
        self.wfile.write(raw_bytes)
        return

    if route == "/api/artifacts":
        user = self._require_role("user")
        if not user:
            return
        qs = parse_qs(parsed.query)
        ws_id = self._authorize_workspace(user, qs.get("workspace_id", [f"ws:{user.username}"])[0])
        if not ws_id:
            return
        job_id = qs.get("job_id", [""])[0] or None
        arts = list(orchestrator.memory.list_artifacts(ws_id, job_id=job_id))
        rows = orchestrator.attachments._conn.execute(
            "SELECT file_id, filename, workspace_id, job_id, sha256, size_bytes, created_at FROM stored_files WHERE kind = 'artifact' AND workspace_id = ?"
            + (" AND job_id = ?" if job_id else ""),
            (ws_id, job_id) if job_id else (ws_id,),
        ).fetchall()
        for r in rows:
            arts.append({
                "artifact_id": r[0],
                "name": r[1],
                "workspace_id": r[2],
                "job_id": r[3],
                "sha256": r[4],
                "size_bytes": r[5],
                "binary": True,
                "download_url": f"/api/artifacts/download?artifact_id={r[0]}&workspace_id={r[2]}",
            })
        self._send_json(HTTPStatus.OK, {"artifacts": arts})
        return

    if route.startswith("/api/artifacts/") and route.endswith("/download"):
        user = self._require_role("user")
        if not user:
            return
        art_id = route.split("/")[3]
        art = orchestrator.memory.get_artifact(art_id)
        if not art or not orchestrator.memory.is_workspace_member(user.username, str(art["workspace_id"])):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Artifact access denied.", "error_code": ErrorCode.FORBIDDEN})
            return
        raw = str(art["content"]).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{art["name"]}"')
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        return

    if route.startswith("/api/jobs/") and route.endswith("/events"):
        user = self._require_role("user")
        if not user:
            return
        job_id = route.split("/")[3]
        job = orchestrator.task_engine.get_job(job_id, owner_id=user.username)
        if not job or not orchestrator.memory.is_workspace_member(user.username, str(job["workspace_id"])):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Job access denied.", "error_code": ErrorCode.FORBIDDEN})
            return
        after_seq = int(parse_qs(parsed.query).get("after_seq", ["0"])[0])
        events = orchestrator.task_engine.get_events(job_id, after_seq=after_seq)
        self._send_json(HTTPStatus.OK, {"job_id": job_id, "status": job["status"], "events": events})
        return

    if route.startswith("/api/jobs/") and route.endswith("/attempts"):
        user = self._require_role("user")
        if not user:
            return
        job_id = route.split("/")[3]
        job = orchestrator.task_engine.get_job(job_id, owner_id=user.username)
        if not job or not orchestrator.memory.is_workspace_member(user.username, str(job["workspace_id"])):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Job access denied.", "error_code": ErrorCode.FORBIDDEN})
            return
        self._send_json(HTTPStatus.OK, {"job_id": job_id, "attempts": orchestrator.memory.get_task_attempts(job_id)})
        return

    if route == "/api/admin/system-work":
        actor = self._require_role("admin")
        if not actor:
            return
        jobs = orchestrator.memory.list_jobs(owner_id=actor.username, workspace_id="ws:system_work")
        self._send_json(HTTPStatus.OK, {"workspace_id": "ws:system_work", "jobs": jobs})
        return

    if route == "/api/jobs":
        user = self._require_role("user")
        if not user:
            return
        ws_id = self._authorize_workspace(user, parse_qs(parsed.query).get("workspace_id", [f"ws:{user.username}"])[0])
        if not ws_id:
            return
        jobs = orchestrator.task_engine.list_jobs(owner_id=user.username, workspace_id=ws_id)
        self._send_json(HTTPStatus.OK, {"jobs": jobs})
        return

    if route == "/api/audit":
        if not self._require_role("admin"):
            return
        audit_path = orchestrator.supervisor._audit_log_path  # noqa: SLF001
        entries: list[dict[str, Any]] = []
        if audit_path.exists():
            lines = audit_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-50:]
            for line in reversed(lines):
                if line.strip():
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        self._send_json(HTTPStatus.OK, {"entries": entries})
        return

    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

