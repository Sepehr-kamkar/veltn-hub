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

    if route == "/api/veltn/vk/gpu/plan":
        from core.vk_gpu_backend import (
            detect_gpu_hardware_limitations,
            estimate_roofline_tok_s,
            evaluate_cuda_graph_eligibility,
            get_vk_gpu_manager,
            plan_gpu_offload,
            plan_multi_gpu,
        )
        def _qf(name: str, default: float) -> float:
            try:
                return float((qs.get(name, [str(default)])[0] or default))
            except Exception:
                return default
        def _qi(name: str, default: int) -> int:
            try:
                return int((qs.get(name, [str(default)])[0] or default))
            except Exception:
                return default
        vram_mb = _qf("vram_mb", 8192.0)
        params_b = _qf("params_b", 7.0)
        n_layers = _qi("n_layers", 32)
        quant = (qs.get("quant", ["q4_k_m"])[0] or "q4_k_m")
        ctx = _qi("ctx", 8192)
        kv_quant = (qs.get("kv_quant", ["f16"])[0] or "f16")
        uma = (qs.get("uma", ["0"])[0] == "1")
        num_gpus = _qi("num_gpus", 1)
        interconnect = (qs.get("interconnect", ["pcie"])[0] or "pcie")
        bw_gbps = _qf("bw_gbps", 448.0)
        backend = (qs.get("backend", ["cuda"])[0] or "cuda")

        res = plan_gpu_offload(
            available_vram_mb=vram_mb,
            params_b=params_b,
            n_layers=n_layers,
            quant=quant,
            context_len=ctx,
            kv_quant=kv_quant,
            is_unified_memory=uma,
        )
        mgpu = plan_multi_gpu(
            num_gpus=num_gpus,
            per_gpu_vram_mb=vram_mb,
            interconnect=interconnect,
            params_b=params_b,
            n_layers=n_layers,
            quant=quant,
            context_len=ctx,
            kv_quant=kv_quant,
        )
        roof = estimate_roofline_tok_s(
            memory_bandwidth_gbps=bw_gbps,
            params_b=params_b,
            quant=quant,
            n_layers=n_layers,
            context_len=ctx,
            kv_quant=kv_quant,
            full_offload=bool(res["full_offload"] or mgpu["fits_cluster_vram"]),
            comm_overhead_pct=mgpu["estimated_comm_overhead_pct"],
        )
        cgraph = evaluate_cuda_graph_eligibility(
            backend=backend,
            full_offload=bool(res["full_offload"]),
            unified_memory_spill=bool(uma and not res["full_offload"]),
        )
        mgr = get_vk_gpu_manager()
        _send_json(handler, HTTPStatus.OK, {
            "ok": True,
            **res,
            "multi_gpu": mgpu,
            "roofline": roof,
            "cuda_graph": cgraph,
            "limitations": detect_gpu_hardware_limitations(mgr.detect_toolchains()),
        })
        return True
    if route == "/api/veltn/vk/gpu/cluster":
        from core.vk_datacenter import DATACENTER_GPU_PROFILES, plan_datacenter_cluster
        def _qf_c(name: str, default: float) -> float:
            try:
                return float((qs.get(name, [str(default)])[0] or default))
            except Exception:
                return default
        def _qi_c(name: str, default: int) -> int:
            try:
                return int((qs.get(name, [str(default)])[0] or default))
            except Exception:
                return default
        res = plan_datacenter_cluster(
            gpu_profile=(qs.get("profile", ["h200_141gb"])[0] or "h200_141gb"),
            gpus_per_node=_qi_c("gpus_per_node", 8),
            num_nodes=_qi_c("nodes", 1),
            inter_node_fabric=(qs.get("fabric", ["infiniband_ndr"])[0] or "infiniband_ndr"),
            params_b=_qf_c("params_b", 405.0),
            n_layers=_qi_c("n_layers", 126),
            quant=(qs.get("quant", ["q4_k_m"])[0] or "q4_k_m"),
            context_len=_qi_c("ctx", 32768),
            kv_quant=(qs.get("kv_quant", ["q8_0"])[0] or "q8_0"),
            is_moe=(qs.get("moe", ["0"])[0] == "1"),
        )
        _send_json(handler, HTTPStatus.OK, {"ok": True, "profiles": list(DATACENTER_GPU_PROFILES.keys()), **res})
        return True

    if route == "/api/veltn/vk/serve/models":
        from core.vk_gpu_backend import get_vk_gpu_manager
        _send_json(handler, HTTPStatus.OK, {
            "object": "list",
            "data": [{"id": "veltn-core-v1.1.3", "object": "model", "owned_by": "veltn-core", "backend": get_vk_gpu_manager().status()["active_backend"]}],
        })
        return True

    if route == "/api/veltn/vk/serve/stats":
        from core.vk_serving_engine import get_unified_serving_engine
        _send_json(handler, HTTPStatus.OK, {"ok": True, **get_unified_serving_engine().status()})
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

    if path == "/api/veltn/vk/serve/chat":
        from core.vk_serving_engine import get_unified_serving_engine
        eng = get_unified_serving_engine()
        msgs = body.get("messages") or []
        prompt_text = " ".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
        toks = [abs(hash(w)) % 32000 for w in (prompt_text.split() or ["hello"])]
        req_id = f"oai_{eng.total_requests + 1}"
        route = eng.submit_request(req_id, toks, max_new_tokens=int(body.get("max_tokens") or 64))
        step = eng.step_iteration()
        _send_json(handler, HTTPStatus.OK, {
            "id": req_id,
            "object": "chat.completion",
            "model": str(body.get("model") or "veltn-core-v1.1.3"),
            "veltn_routing": route,
            "veltn_step": step,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
        })
        return True

    if path == "/api/veltn/vk/bench/run":
        from core.veltn_vk_engine import benchmark_vk_synthetic_decode
        from core.vk_gpu_backend import get_vk_gpu_manager
        from core.vk_hyper_router import benchmark_system_multiplier
        core_b = benchmark_vk_synthetic_decode()
        hyper_b = benchmark_system_multiplier()
        gpu_st = get_vk_gpu_manager().status()
        _send_json(handler, HTTPStatus.OK, {
            "ok": True,
            "core": core_b,
            "hyper": hyper_b,
            "gpu_backend": gpu_st["active_backend"],
            "gpu_devices": gpu_st["gpu_devices"],
        })
        return True

    if path == "/api/veltn/vk/serve/submit":
        from core.vk_serving_engine import get_unified_serving_engine
        req_id = str(body.get("req_id") or f"req_{get_unified_serving_engine().total_requests + 1}")
        toks = body.get("prompt_tokens") or [1, 2, 3, 4]
        max_new = int(body.get("max_new_tokens") or 64)
        res = get_unified_serving_engine().submit_request(req_id, toks, max_new_tokens=max_new)
        _send_json(handler, HTTPStatus.OK, {"ok": True, "req_id": req_id, **res})
        return True

    if path == "/api/veltn/vk/serve/step":
        from core.vk_serving_engine import get_unified_serving_engine
        res = get_unified_serving_engine().step_iteration()
        _send_json(handler, HTTPStatus.OK, {"ok": True, **res})
        return True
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
