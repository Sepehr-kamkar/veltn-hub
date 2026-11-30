"""Modular HTTP routes for i18n, Veltn Kernel (VK) status, Model Hub, Job Timeline, Skills URL install, Diagnostics Export, & Static/PWA assets (/ui/routes_i18n_vk.py)."""

from __future__ import annotations

import json
import tempfile
import urllib.parse
from http import HTTPStatus
from pathlib import Path
from typing import Any

from core.model_fit import auto_tune_runtime_params
from core.runtime_paths import resolve_data_dir
from core.veltn_downloader import http_get_json
from core.veltn_i18n import detect_browser_language, get_i18n_bundle
from core.veltn_jobs_timeline import JobTimelineController, SkillPackageManager
from core.veltn_observability import export_diagnostics_bundle
try:
    from core.veltn_vk_engine import SUPPORTED_VK_ARCHITECTURES, get_vk_lib, vk_runtime_cpuid_features
except ImportError:
    SUPPORTED_VK_ARCHITECTURES = {k: {} for k in ("llama", "qwen2", "qwen3", "mistral", "gemma", "phi3")}
    def get_vk_lib():
        class _Missing:
            available = False
            lib = None
            reason = "numpy not installed (run: pip install numpy)"
        return _Missing()
    def vk_runtime_cpuid_features():
        return {"available": False, "reason": "numpy not installed"}
from core.version import VERSION
from core.vk_selector import VKBackendSelector

UI_DIR = Path(__file__).resolve().parent
STATIC_DIR = UI_DIR / "static"


def _send_json(handler: Any, status: HTTPStatus, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def _get_jobs(orchestrator: Any) -> JobTimelineController:
    ctl = getattr(orchestrator, "_job_timeline", None)
    if ctl is None:
        ctl = JobTimelineController(resolve_data_dir())
        orchestrator._job_timeline = ctl
    return ctl


def _get_model_state(orchestrator: Any) -> dict[str, Any]:
    st = getattr(orchestrator, "_model_hub_state", None)
    if st is None:
        st = {"loaded_model": None, "per_model_settings": {}}
        orchestrator._model_hub_state = st
    return st


def _safe_vk_runtime_status() -> dict:
    try:
        from core.vk_runtime_bridge import VKRuntimeBridge
        return VKRuntimeBridge.get_global().status()
    except Exception as exc:
        return {"available": False, "enabled": False, "reason": str(exc)}


def handle_modular_get(handler: Any, raw_path: str, orchestrator: Any) -> bool:
    """Handle modular GET endpoints (/api/veltn/vk/status, /api/veltn/i18n, /api/veltn/jobs/timeline,
    /api/veltn/models/search, /api/veltn/diagnostics/export, /static/*, /manifest.json, /sw.js)."""
    parsed = urllib.parse.urlparse(raw_path)
    route = parsed.path
    qs = urllib.parse.parse_qs(parsed.query)

    if route == "/api/veltn/automations":
        import os as _os
        auto_file = Path(_os.environ.get("VELTN_DATA_DIR", "data")) / "automations.json"
        items = json.loads(auto_file.read_text(encoding="utf-8")) if auto_file.is_file() else []
        handler._send_json(200, {"ok": True, "automations": items})
        return True

    if route == "/api/veltn/vk/gpu":
        from core.vk_gpu_backend import get_vk_gpu_manager
        _send_json(handler, HTTPStatus.OK, get_vk_gpu_manager().status())
        return True
    if route == "/api/veltn/vk/status":
        lib = get_vk_lib()
        sel = VKBackendSelector(resolve_data_dir())
        cache = sel._load_cache()
        active_sel = next(iter(cache.values()), None)
        _send_json(handler, HTTPStatus.OK, {
            "ok": True,
            "version": VERSION,
            "vk_status": "experimental",
            "vk_runtime": _safe_vk_runtime_status(),
            "gpu_untested": not bool(__import__("shutil").which("nvcc") or (__import__("platform").system().lower() == "darwin" and __import__("shutil").which("xcrun"))),
            "vk_native_loaded": bool(lib.available),
            "cpuid_features": vk_runtime_cpuid_features(),
            "supported_architectures": sorted(SUPPORTED_VK_ARCHITECTURES.keys()),
            "active_selection": active_sel,
            "cached_selections": cache,
        })
        return True

    if route == "/api/veltn/i18n":
        req_lang = (qs.get("lang") or [""])[0].strip()
        if not req_lang:
            req_lang = detect_browser_language(handler.headers.get("Accept-Language", ""))
        _send_json(handler, HTTPStatus.OK, get_i18n_bundle(req_lang))
        return True

    if route == "/api/veltn/jobs/timeline":
        _send_json(handler, HTTPStatus.OK, {"ok": True, "jobs": _get_jobs(orchestrator).list_jobs()})
        return True

    if route == "/api/veltn/models/search":
        q = (qs.get("q") or [""])[0].strip()
        tuned = auto_tune_runtime_params(model_size_gb=4.5)
        results: list[dict[str, Any]] = []
        source = "local_catalog"
        if q:
            hf_url = f"https://huggingface.co/api/models?search={urllib.parse.quote(q)}&filter=gguf&limit=10"
            code, data, _ = http_get_json(hf_url, timeout=4.0)
            if code == 200 and isinstance(data, list):
                source = "huggingface_api"
                for item in data[:10]:
                    if isinstance(item, dict):
                        results.append({
                            "id": item.get("id", ""),
                            "downloads": item.get("downloads", 0),
                            "likes": item.get("likes", 0),
                            "hardware_fit": tuned,
                        })
        if not results:
            # Offline fallback catalog annotated with live hardware fit
            for mid, sz in (
                ("Qwen/Qwen2.5-3B-Instruct-GGUF", 2.1),
                ("meta-llama/Llama-3.2-3B-Instruct-GGUF", 2.0),
                ("google/gemma-2-2b-it-GGUF", 1.7),
                ("mistralai/Mistral-7B-Instruct-v0.3-GGUF", 4.4),
            ):
                if not q or q.lower() in mid.lower():
                    results.append({
                        "id": mid,
                        "est_size_gb": sz,
                        "quant": "Q4_K_M",
                        "hardware_fit": auto_tune_runtime_params(model_size_gb=sz),
                    })
        _send_json(handler, HTTPStatus.OK, {
            "ok": True,
            "source": source,
            "query": q,
            "loaded_model": _get_model_state(orchestrator)["loaded_model"],
            "models": results,
        })
        return True

    if route == "/api/veltn/diagnostics/export":
        with tempfile.TemporaryDirectory() as td:
            zpath = export_diagnostics_bundle(resolve_data_dir(), Path(td) / "veltn_diagnostics.zip")
            raw = zpath.read_bytes()
        handler.send_response(HTTPStatus.OK)
        handler.send_header("Content-Type", "application/zip")
        handler.send_header("Content-Disposition", 'attachment; filename="veltn_diagnostics.zip"')
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)
        return True

    if route.startswith("/static/"):
        fname = Path(route[len("/static/") :]).name
        target = (STATIC_DIR / fname).resolve()
        if target.is_file() and target.parent == STATIC_DIR.resolve():
            raw = target.read_bytes()
            ctype = "text/css; charset=utf-8" if fname.endswith(".css") else "application/javascript; charset=utf-8"
            handler.send_response(HTTPStatus.OK)
            handler.send_header("Content-Type", ctype)
            handler.send_header("Content-Length", str(len(raw)))
            handler.end_headers()
            handler.wfile.write(raw)
            return True

    if route == "/manifest.json":
        p = UI_DIR / "manifest.json"
        if p.is_file():
            raw = p.read_bytes()
            handler.send_response(HTTPStatus.OK)
            handler.send_header("Content-Type", "application/manifest+json; charset=utf-8")
            handler.send_header("Content-Length", str(len(raw)))
            handler.end_headers()
            handler.wfile.write(raw)
            return True

    if route == "/sw.js":
        p = UI_DIR / "sw.js"
        if p.is_file():
            raw = p.read_bytes()
            handler.send_response(HTTPStatus.OK)
            handler.send_header("Content-Type", "application/javascript; charset=utf-8")
            handler.send_header("Content-Length", str(len(raw)))
            handler.end_headers()
            handler.wfile.write(raw)
            return True

    return False


def handle_modular_post(handler: Any, path: str, body: dict[str, Any], orchestrator: Any) -> bool:
    """Handle modular POST endpoints for jobs timeline, skills URL install, and model load/unload/settings."""
    if path == "/api/veltn/rag/query":
        from core.rag_multilingual import query_with_citations
        q = str(body.get("query") or "")
        docs = body.get("documents") if isinstance(body.get("documents"), list) else []
        top_k = max(1, min(10, int(body.get("top_k", 3) or 3)))
        handler._send_json(200, query_with_citations(q, docs, top_k=top_k))
        return True

    if path == "/api/veltn/automations":
        import os as _os, uuid as _uuid
        auto_file = Path(_os.environ.get("VELTN_DATA_DIR", "data")) / "automations.json"
        auto_file.parent.mkdir(parents=True, exist_ok=True)
        items = json.loads(auto_file.read_text(encoding="utf-8")) if auto_file.is_file() else []
        action = str(body.get("action") or "create").lower()
        if action == "create":
            item = {
                "id": str(body.get("id") or f"auto-{_uuid.uuid4().hex[:8]}"),
                "name": str(body.get("name") or "Untitled Automation"),
                "schedule": str(body.get("schedule") or "daily"),
                "prompt": str(body.get("prompt") or ""),
                "enabled": bool(body.get("enabled", True)),
            }
            items.append(item)
            auto_file.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            handler._send_json(200, {"ok": True, "automation": item, "total": len(items)})
            return True
        if action == "toggle":
            tid = str(body.get("id") or "")
            for it in items:
                if it.get("id") == tid:
                    it["enabled"] = not bool(it.get("enabled", True))
            auto_file.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            handler._send_json(200, {"ok": True, "automations": items})
            return True
        if action == "delete":
            tid = str(body.get("id") or "")
            items = [it for it in items if it.get("id") != tid]
            auto_file.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            handler._send_json(200, {"ok": True, "automations": items})
            return True
        handler._send_json(400, {"ok": False, "error": "Unsupported automation action"})
        return True

    if path == "/api/veltn/vk/override":
        from core.vk_runtime_bridge import VKRuntimeBridge
        bridge = VKRuntimeBridge.get_global()
        try:
            mode = str(body.get("mode") or "auto")
            st = bridge.set_override(mode)
            handler._send_json(200, {"ok": True, **st})
        except Exception as exc:
            handler._send_json(400, {"ok": False, "error": str(exc)})
        return True

    if path == "/mcp":
        mcp_hub = getattr(orchestrator, "mcp_hub", None)
        if mcp_hub is None:
            from core.veltn_mcp import VeltnMCPHub
            mcp_hub = VeltnMCPHub(resolve_data_dir())
            orchestrator.mcp_hub = mcp_hub
        _send_json(handler, HTTPStatus.OK, mcp_hub.handle_jsonrpc(body))
        return True

    if path == "/api/veltn/jobs/start":
        title = str(body.get("title") or "Agent Task").strip()
        job = _get_jobs(orchestrator).start_job(title)
        _send_json(handler, HTTPStatus.OK, {"ok": True, "job": job})
        return True

    if path in ("/api/veltn/jobs/pause", "/api/veltn/jobs/resume", "/api/veltn/jobs/cancel"):
        jid = str(body.get("job_id") or "").strip()
        ctl = _get_jobs(orchestrator)
        action = path.rsplit("/", 1)[-1]
        res = getattr(ctl, action)(jid, str(body.get("reason") or ""))
        _send_json(handler, HTTPStatus.OK if res.get("ok") else HTTPStatus.NOT_FOUND, res)
        return True

    if path == "/api/veltn/skills/install-url":
        spm = SkillPackageManager(resolve_data_dir() / "installed_skills")
        if isinstance(body.get("manifest"), dict):
            res = spm.install_from_manifest(body["manifest"], source_url=str(body.get("url") or ""))
        else:
            res = spm.install_from_url(str(body.get("url") or ""))
        _send_json(handler, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if path == "/api/veltn/models/load":
        mid = str(body.get("model_id") or "").strip()
        if not mid:
            _send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": "model_id required"})
            return True
        st = _get_model_state(orchestrator)
        st["loaded_model"] = mid
        _send_json(handler, HTTPStatus.OK, {"ok": True, "loaded_model": mid, "fit": auto_tune_runtime_params()})
        return True

    if path == "/api/veltn/models/unload":
        st = _get_model_state(orchestrator)
        prev = st["loaded_model"]
        st["loaded_model"] = None
        _send_json(handler, HTTPStatus.OK, {"ok": True, "unloaded_model": prev, "loaded_model": None})
        return True

    if path == "/api/veltn/models/settings":
        mid = str(body.get("model_id") or "").strip()
        cfg = body.get("settings") if isinstance(body.get("settings"), dict) else {}
        if not mid:
            _send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": "model_id required"})
            return True
        st = _get_model_state(orchestrator)
        st["per_model_settings"][mid] = cfg
        _send_json(handler, HTTPStatus.OK, {"ok": True, "model_id": mid, "settings": cfg})
        return True

    return False
