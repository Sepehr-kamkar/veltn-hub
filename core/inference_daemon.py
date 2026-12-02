"""Persistent local inference server manager (llama-server + Colibrì coli serve + Ollama auto-reuse) (/core/inference_daemon.py)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class PersistentServerInfo:
    runtime: str  # "colibri" | "llama_server" | "ollama"
    base_url: str  # e.g. http://127.0.0.1:8000/v1 or http://127.0.0.1:11434/api/generate
    health_url: str
    model_id: str
    app_owned: bool
    pid: int = 0
    kv_slots: int = 1


def _pick_free_port(preferred: int = 8081) -> int:
    for offset in range(25):
        port = preferred + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, timeout: float = 1.2) -> Optional[dict]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if 200 <= resp.status < 300:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    return None


def detect_running_local_server() -> Optional[PersistentServerInfo]:
    """Auto-detect already-running Colibrì (coli serve :8000), llama-server (:8080), or Ollama (:11434)."""
    # 0. SGLang (:30000) or vLLM (:8001) high-throughput GPU servers if running locally
    for rt_name, default_port in (("sglang", 30000), ("vllm", 8001), ("mlx_lm", 8095)):
        models_resp = _http_json(f"http://127.0.0.1:{default_port}/v1/models", timeout=0.4)
        if isinstance(models_resp, dict) and isinstance(models_resp.get("data"), list) and models_resp["data"]:
            mid = str(models_resp["data"][0].get("id") or f"{rt_name}-local")
            return PersistentServerInfo(
                runtime=rt_name,
                base_url=f"http://127.0.0.1:{default_port}/v1/chat/completions",
                health_url=f"http://127.0.0.1:{default_port}/health",
                model_id=mid,
                app_owned=False,
                kv_slots=8,
            )

    # 1. Colibrì (coli serve) on 127.0.0.1:8000 (OpenAI-compatible + /v1/systemone)
    colibri_port = int(os.environ.get("COLI_PORT", "8000"))
    colibri_models = _http_json(f"http://127.0.0.1:{colibri_port}/v1/models", timeout=0.6)
    if isinstance(colibri_models, dict) and isinstance(colibri_models.get("data"), list) and colibri_models["data"]:
        mid = str(colibri_models["data"][0].get("id") or "colibri-local")
        return PersistentServerInfo(
            runtime="colibri",
            base_url=f"http://127.0.0.1:{colibri_port}/v1/chat/completions",
            health_url=f"http://127.0.0.1:{colibri_port}/health",
            model_id=mid,
            app_owned=False,
            kv_slots=4,
        )

    # 2. Ollama on 127.0.0.1:11434
    ollama_tags = _http_json("http://127.0.0.1:11434/api/tags", timeout=0.6)
    if isinstance(ollama_tags, dict) and isinstance(ollama_tags.get("models"), list) and ollama_tags["models"]:
        mid = str(ollama_tags["models"][0].get("name") or "qwen2.5:14b-instruct-q4_K_M")
        return PersistentServerInfo(
            runtime="ollama",
            base_url="http://127.0.0.1:11434/api/generate",
            health_url="http://127.0.0.1:11434/api/tags",
            model_id=mid,
            app_owned=False,
            kv_slots=2,
        )
    return None


class LocalInferenceDaemon:
    """Manages a persistent llama-server daemon with KV prefix caching so models stay hot in RAM/VRAM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._info: Optional[PersistentServerInfo] = None
        self._loaded_model: str = ""

    def active_info(self) -> Optional[PersistentServerInfo]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._info is not None:
                return self._info
            return None

    @staticmethod
    def build_server_args(
        server_bin: str,
        port: int,
        model_path: str,
        context_size: int = 8192,
        gpu_layers: int = -1,
        kv_slots: int = 2,
        draft_model_path: str = "",
        draft_max: int = 4,
        kv_cache_quant: str = "q8_0",
        flash_attn: bool = True,
        threads: int = 0,
        backend_hint: str = "",
        enable_mtp: bool = True,
    ) -> list[str]:
        args = [
            server_bin,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-m", model_path,
            "-c", str(context_size),
            "--parallel", str(max(1, kv_slots)),
            "--cache-reuse", "256",
        ]
        effective_fa = flash_attn and not (backend_hint == "rocm" and kv_slots > 1)
        if effective_fa:
            args += ["--flash-attn"]
        if kv_cache_quant in ("q8_0", "q4_0", "f16"):
            args += ["--cache-type-k", kv_cache_quant, "--cache-type-v", kv_cache_quant]
        if gpu_layers != 0:
            args += ["-ngl", "99" if gpu_layers < 0 else str(gpu_layers)]
        if threads > 0:
            args += ["-t", str(threads)]
        draft = draft_model_path or os.environ.get("VELTN_DRAFT_MODEL", "").strip()
        if draft and os.path.isfile(draft):
            args += ["--model-draft", draft, "--draft-max", str(max(2, min(16, int(draft_max or 4))))]
        elif enable_mtp and kv_slots == 1:
            mlow = str(model_path or "").lower()
            if any(tag in mlow for tag in ("qwen3", "gemma4", "gemma-4", "deepseek-v3", "mtp")):
                args += ["--spec-type", "draft-mtp"]
        return args

    def ensure_started(
        self,
        binary_hint: str,
        model_path: str,
        context_size: int = 8192,
        gpu_layers: int = -1,
        kv_slots: int = 2,
        startup_timeout: float = 65.0,
        draft_model_path: str = "",
        draft_max: int = 4,
    ) -> Optional[PersistentServerInfo]:
        """Start or reuse persistent llama-server for model_path; returns None if llama-server binary is missing."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._info is not None and self._loaded_model == model_path:
                return self._info
            # Auto-tune GPU layers, context window, and CPU threads from VeltnHardwareAccelerator
            auto_threads = 0
            auto_backend = ""
            try:
                from core.veltn_accelerator import VeltnHardwareAccelerator
                hw = VeltnHardwareAccelerator().detect()
                if gpu_layers == -1:
                    gpu_layers = int(hw.get("optimal_gpu_layers", -1))
                if context_size == 8192 and int(hw.get("optimal_ctx_size", 8192)) > 0:
                    context_size = int(hw.get("optimal_ctx_size", 8192))
                auto_threads = int(hw.get("optimal_threads", 0))
                auto_backend = str(hw.get("active_backend", ""))
            except Exception:
                auto_threads = 0

            bin_path = Path(binary_hint)
            exe_ext = ".exe" if os.name == "nt" else ""
            server_bin = bin_path.with_name("llama-server" + (bin_path.suffix or exe_ext))
            if not server_bin.is_file():
                # Search parent directory (e.g., if binary_hint pointed to llama-completion.exe or llama-cli.exe)
                for cand in (bin_path.parent / ("llama-server" + exe_ext), bin_path.parent.parent / ("llama-server" + exe_ext)):
                    if cand.is_file():
                        server_bin = cand
                        break
            if not server_bin.is_file():
                if bin_path.stem.lower() == "llama-server" and bin_path.is_file():
                    server_bin = bin_path
                else:
                    return None

            # Stop any previously loaded model daemon before switching
            self._stop_locked()

            # Launch under Veltn's own branded executable name (veltn-engine.exe / veltn-engine)
            veltn_bin = server_bin.with_name("veltn-engine" + (".exe" if os.name == "nt" else ""))
            try:
                if not veltn_bin.is_file() or veltn_bin.stat().st_size != server_bin.stat().st_size:
                    import shutil as _sh
                    _sh.copy2(server_bin, veltn_bin)
                if veltn_bin.is_file():
                    server_bin = veltn_bin
            except OSError:
                pass
            port = _pick_free_port(8081)
            args = self.build_server_args(
                server_bin=str(server_bin),
                port=port,
                model_path=model_path,
                context_size=context_size,
                gpu_layers=gpu_layers,
                kv_slots=kv_slots,
                draft_model_path=draft_model_path,
                draft_max=draft_max,
                threads=auto_threads,
                backend_hint=auto_backend,
            )

            try:
                self._proc = subprocess.Popen(
                    args,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except OSError:
                self._proc = None
                return None

            health_url = f"http://127.0.0.1:{port}/health"
            deadline = time.perf_counter() + startup_timeout
            ready = False
            while time.perf_counter() < deadline:
                if self._proc.poll() is not None:
                    break
                h = _http_json(health_url, timeout=0.8)
                if isinstance(h, dict) and str(h.get("status", "")).lower() in ("ok", "ready", "no slot available"):
                    ready = True
                    break
                time.sleep(0.25)

            if not ready:
                self._stop_locked()
                return None

            self._loaded_model = model_path
            self._info = PersistentServerInfo(
                runtime="veltn_engine",
                base_url=f"http://127.0.0.1:{port}/v1/chat/completions",
                health_url=health_url,
                model_id=os.path.basename(model_path),
                app_owned=True,
                pid=self._proc.pid,
                kv_slots=kv_slots,
            )
            return self._info

    def _stop_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._info = None
        self._loaded_model = ""

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()
