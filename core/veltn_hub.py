"""Veltn GitHub Central Hub — Dual-Edition (Hub Publisher & Edge Node Subscriber) Sync (/core/veltn_hub.py)."""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from core.version import VERSION


@dataclass
class VeltnHubConfig:
    repo: str = ""  # e.g. "username/veltn-hub"
    branch: str = "main"
    edition: str = "edge"  # "hub" (Central Publisher) | "edge" (Subscriber Node)
    token: str = ""
    manifest_path: str = "veltn_hub_manifest.json"
    auto_sync: bool = False


class VeltnGitHubHub:
    """Connects Veltn instances to a central GitHub repository in Dual Edition mode (Hub Publisher / Edge Node)."""

    API_BASE = "https://api.github.com"

    def __init__(self, data_dir: Path, http_fn: Optional[Callable[..., tuple[int, dict[str, Any]]]] = None) -> None:
        self.data_dir = Path(data_dir)
        self.config_path = self.data_dir / "veltn_hub_config.json"
        self.local_manifest_path = self.data_dir / "veltn_hub_manifest_local.json"
        self._http_fn = http_fn

    def load_config(self) -> VeltnHubConfig:
        if self.config_path.is_file():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                return VeltnHubConfig(
                    repo=str(raw.get("repo", "")).strip(),
                    branch=str(raw.get("branch", "main")).strip() or "main",
                    edition="hub" if str(raw.get("edition", "edge")).lower() == "hub" else "edge",
                    token=str(raw.get("token", "")).strip(),
                    manifest_path=str(raw.get("manifest_path", "veltn_hub_manifest.json")).strip() or "veltn_hub_manifest.json",
                    auto_sync=bool(raw.get("auto_sync", False)),
                )
            except Exception:
                pass
        return VeltnHubConfig()

    def save_config(self, cfg: VeltnHubConfig) -> dict[str, Any]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        os.replace(tmp, self.config_path)
        return self.public_config(cfg)

    @staticmethod
    def public_config(cfg: VeltnHubConfig) -> dict[str, Any]:
        return {
            "repo": cfg.repo,
            "branch": cfg.branch,
            "edition": cfg.edition,
            "manifest_path": cfg.manifest_path,
            "auto_sync": cfg.auto_sync,
            "token_configured": bool(cfg.token),
        }

    def _github_request(self, method: str, url: str, token: str = "", payload: Optional[dict[str, Any]] = None) -> tuple[int, dict[str, Any]]:
        if self._http_fn is not None:
            return self._http_fn(method, url, token, payload)
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Veltn-Core/{VERSION}",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        if data is not None:
            headers["Content-Type"] = "application/json"
        from core.veltn_downloader import http_request
        try:
            code, body_bytes, _, err = http_request(
                url,
                method=method,
                headers=headers,
                data=data,
                timeout=15.0,
            )
            body = body_bytes.decode("utf-8", errors="replace") if body_bytes else ""
            if code == 0:
                return 0, {"message": err or "HTTP request failed"}
            if not body.strip():
                return int(code), ({} if 200 <= code < 300 else {"message": err or f"HTTP {code}"})
            try:
                return int(code), json.loads(body)
            except Exception:
                return int(code), {"message": body or err}
        except Exception as exc:
            return 0, {"message": str(exc)}

    def pull_from_hub(self) -> dict[str, Any]:
        """Pull central Veltn Hub manifest, shared skills, and heat atlas from GitHub."""
        cfg = self.load_config()
        if not cfg.repo or "/" not in cfg.repo:
            return {"ok": False, "error": "Configure GitHub Hub repository (owner/repo) first."}
        url = f"{self.API_BASE}/repos/{cfg.repo}/contents/{cfg.manifest_path}?ref={cfg.branch}"
        status, data = self._github_request("GET", url, token=cfg.token)
        if status != 200 or "content" not in data:
            return {"ok": False, "status": status, "error": data.get("message", "Could not fetch Hub manifest from GitHub.")}
        try:
            decoded = base64.b64decode(str(data["content"])).decode("utf-8")
            manifest = json.loads(decoded)
        except Exception as exc:
            return {"ok": False, "error": f"Invalid Hub manifest JSON: {exc}"}
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.local_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "edition": cfg.edition,
            "repo": cfg.repo,
            "branch": cfg.branch,
            "hub_version": manifest.get("version", "unknown"),
            "updated_at": manifest.get("updated_at"),
            "skills_count": len(manifest.get("shared_skills", [])),
            "manifest": manifest,
        }

    def push_to_hub(self, engine_status: dict[str, Any], shared_skills: Optional[list[dict[str, Any]]] = None, notes: str = "") -> dict[str, Any]:
        """Publish Veltn Hub manifest, heat atlas, and shared knowledge to the central GitHub repo."""
        cfg = self.load_config()
        if not cfg.repo or "/" not in cfg.repo:
            return {"ok": False, "error": "Configure GitHub Hub repository (owner/repo) first."}
        if not cfg.token:
            return {"ok": False, "error": "GitHub Personal Access Token (contents:write) is required to push to Hub."}

        url = f"{self.API_BASE}/repos/{cfg.repo}/contents/{cfg.manifest_path}"
        get_status, existing = self._github_request("GET", f"{url}?ref={cfg.branch}", token=cfg.token)
        existing_sha = str(existing.get("sha", "")) if get_status == 200 else ""

        manifest = {
            "name": "Veltn Central Hub Manifest",
            "version": VERSION,
            "edition": cfg.edition,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "notes": notes or f"Veltn {cfg.edition.upper()} sync",
            "native_abi": (engine_status.get("native_core") or {}).get("abi_version", 0),
            "tiered_weight_atlas": engine_status.get("tiered_weight_atlas", {}),
            "shared_skills": shared_skills or [],
        }
        encoded = base64.b64encode(json.dumps(manifest, indent=2).encode("utf-8")).decode("ascii")
        body: dict[str, Any] = {
            "message": f"Veltn Hub sync v{VERSION} ({cfg.edition})",
            "content": encoded,
            "branch": cfg.branch,
        }
        if existing_sha:
            body["sha"] = existing_sha

        put_status, resp = self._github_request("PUT", url, token=cfg.token, payload=body)
        if put_status not in (200, 201):
            return {"ok": False, "status": put_status, "error": resp.get("message", "GitHub Hub push failed.")}

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.local_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "edition": cfg.edition,
            "repo": cfg.repo,
            "branch": cfg.branch,
            "commit_sha": ((resp.get("commit") or {}).get("sha") or "")[:12],
            "manifest": manifest,
        }
