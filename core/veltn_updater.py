"""Veltn Core v1.1.0 — Binary Auto-Updater (SHA-256 Verified) & 1-Click Skill Marketplace (/core/veltn_updater.py)."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
import shutil
import subprocess
import sys
import tarfile
import zipfile
from core.veltn_downloader import download_file_resumable, http_get_json, record_download_diagnostic
from pathlib import Path
from typing import Any

from core.version import RELEASE_CHANNEL, VERSION, VERSION_EPOCH


def _parse_ver(v: str) -> tuple[int, ...]:
    nums = []
    for p in (v or "0.0.0").lstrip("v").split("."):
        try:
            nums.append(int(p))
        except Exception:
            nums.append(0)
    return tuple(nums)


def infer_version_epoch(version: str, explicit_epoch: Any = None) -> int:
    """Return release epoch (legacy 41.x/42.x series = epoch 1; canonical 1.0.x+ series = epoch 2)."""
    if explicit_epoch is not None and str(explicit_epoch).strip() != "":
        try:
            ep = int(explicit_epoch)
            if ep >= 1:
                return ep
        except Exception:
            pass
    parsed = _parse_ver(version)
    # Legacy pre-reset releases (e.g., 18.x, 41.0.1, 42.0.0) belong to epoch 1
    if parsed and parsed[0] >= 10:
        return 1
    return VERSION_EPOCH


def is_newer_version(
    latest_ver: str,
    current_ver: str = VERSION,
    *,
    latest_epoch: Any = None,
    current_epoch: Any = None,
) -> bool:
    """Compare (epoch, semver) so legacy 41.0.1 (epoch 1) is NOT treated as newer than 1.0.1 (epoch 2)."""
    l_ep = infer_version_epoch(latest_ver, latest_epoch)
    c_ep = infer_version_epoch(current_ver, current_epoch)
    return (l_ep, _parse_ver(latest_ver)) > (c_ep, _parse_ver(current_ver))


class VeltnAutoUpdater:
    """Checks for signed/SHA-256-verified Veltn binary releases without requiring manual ZIP downloads."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "veltn_updater_config.json"
        self._cfg = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        default = {
            "channel": RELEASE_CHANNEL,
            "epoch": VERSION_EPOCH,
            "latest_epoch": VERSION_EPOCH,
            "manifest_url": os.environ.get("VELTN_UPDATE_MANIFEST_URL", ""),
            "auto_check": True,
            "last_checked_at": 0.0,
            "last_status": "up_to_date",
            "latest_version": VERSION,
        }
        if self.config_path.is_file():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    default.update(loaded)
                    if "latest_epoch" not in loaded:
                        default["latest_epoch"] = infer_version_epoch(str(default.get("latest_version", VERSION)))
            except Exception:
                pass
        return default

    def _save_config(self) -> None:
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.config_path)

    def status(self) -> dict[str, Any]:
        latest_ver = str(self._cfg.get("latest_version", VERSION))
        latest_ep = self._cfg.get("latest_epoch")
        return {
            "current_version": VERSION,
            "current_epoch": VERSION_EPOCH,
            "latest_version": latest_ver,
            "latest_epoch": infer_version_epoch(latest_ver, latest_ep),
            "channel": self._cfg.get("channel", RELEASE_CHANNEL),
            "manifest_url": self._cfg.get("manifest_url", ""),
            "update_available": is_newer_version(
                latest_ver,
                VERSION,
                latest_epoch=latest_ep,
                current_epoch=VERSION_EPOCH,
            ),
            "last_checked_at": self._cfg.get("last_checked_at", 0.0),
            "last_status": self._cfg.get("last_status", "ready"),
        }

    DEFAULT_MANIFEST_URL = "https://api.github.com/repos/veltn-ai/veltn-core/releases/latest"

    def check_for_updates(self, manifest_url: str = "") -> dict[str, Any]:
        url = (manifest_url or self._cfg.get("manifest_url") or self.DEFAULT_MANIFEST_URL).strip()
        if manifest_url:
            self._cfg["manifest_url"] = url
        self._cfg["last_checked_at"] = time.time()
        try:
            code, data, err = http_get_json(url, headers={"Accept": "application/json"}, timeout=10.0)
            if code != 200 or not isinstance(data, dict):
                self._cfg["latest_version"] = VERSION
                self._cfg["last_status"] = f"feed_unreachable ({err or code}); running local {VERSION}"
                self._save_config()
                return {"ok": True, "update_available": False, "current_version": VERSION, "latest_version": VERSION, "note": self._cfg["last_status"]}
            latest = str(data.get("version") or data.get("tag_name") or VERSION).lstrip("v")
            sha256 = str(data.get("sha256") or "")
            download_url = str(data.get("download_url") or "")
            if not download_url and isinstance(data.get("assets"), list):
                for a in data["assets"]:
                    if isinstance(a, dict) and str(a.get("name", "")).endswith((".zip", ".tar.gz", ".whl")):
                        download_url = str(a.get("browser_download_url", ""))
                        dig = str(a.get("digest") or "")
                        if not sha256 and dig.startswith("sha256:"):
                            sha256 = dig.split("sha256:", 1)[1]
                        break
            latest_epoch = infer_version_epoch(latest, data.get("epoch"))
            latest_channel = str(data.get("channel") or self._cfg.get("channel") or RELEASE_CHANNEL)
            avail = is_newer_version(
                latest,
                VERSION,
                latest_epoch=latest_epoch,
                current_epoch=VERSION_EPOCH,
            )
            self._cfg["latest_version"] = latest
            self._cfg["latest_epoch"] = latest_epoch
            self._cfg["channel"] = latest_channel
            self._cfg["last_status"] = "update_available" if avail else "up_to_date"
            self._save_config()
            return {
                "ok": True,
                "update_available": avail,
                "current_version": VERSION,
                "current_epoch": VERSION_EPOCH,
                "latest_version": latest,
                "latest_epoch": latest_epoch,
                "channel": latest_channel,
                "sha256": sha256,
                "download_url": download_url,
            }
        except Exception as exc:
            self._cfg["last_status"] = f"check_failed: {exc}"
            self._save_config()
            return {"ok": False, "current_version": VERSION, "error": str(exc)}

    def apply_update_from_source(self, source_url: str, repo_root: Path, smoke_test_cmd: list[str] | None = None, *, settings: Any = None) -> dict[str, Any]:
        """Autonomous update from any URL (zip, tar.gz, whl, or git repo): download -> backup -> apply -> smoke test -> auto-rollback on failure."""
        if settings is not None and hasattr(settings, "is_allowed"):
            allowed = settings.is_allowed("allow_auto_self_upgrade")
            if hasattr(settings, "record_action"):
                settings.record_action("allow_auto_self_upgrade", f"apply_update:{source_url}", allowed, actor="updater")
            if not allowed:
                return {"ok": False, "error": "allow_auto_self_upgrade is disabled in Permissions."}
        repo_root = Path(repo_root).resolve()
        src = (source_url or "").strip()
        if not src:
            return {"ok": False, "error": "source_url is required"}

        staging = self.data_dir / f"update_stage_{int(time.time())}"
        backup_dir = self.data_dir / f"update_backup_{int(time.time())}"
        staging.mkdir(parents=True, exist_ok=True)
        try:
            # Handle .whl directly via pip
            if src.endswith(".whl"):
                whl_path = staging / Path(src.split("?")[0]).name
                dl = download_file_resumable(src, whl_path, data_dir=self.data_dir)
                if not dl.get("ok"):
                    return dl
                proc = subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", str(whl_path)], capture_output=True, text=True, timeout=600)
                return {"ok": proc.returncode == 0, "kind": "wheel", "stdout": proc.stdout[:1000], "stderr": proc.stderr[:1000]}

            # Handle git repo URL
            if src.startswith("git+") or src.endswith(".git"):
                git_url = src[4:] if src.startswith("git+") else src
                clone_dir = staging / "repo"
                proc = subprocess.run(["git", "clone", "--depth", "1", git_url, str(clone_dir)], capture_output=True, text=True, timeout=300)
                if proc.returncode != 0:
                    record_download_diagnostic("git_update", src, proc.stderr or "git clone failed", data_dir=self.data_dir)
                    return {"ok": False, "error": (proc.stderr or "git clone failed")[:400]}
                extracted_root = clone_dir
            else:
                fname = Path(src.split("?")[0]).name or "veltn_update.zip"
                archive_path = staging / fname
                dl = download_file_resumable(src, archive_path, data_dir=self.data_dir)
                if not dl.get("ok"):
                    return dl
                ext_dir = staging / "extracted"
                ext_dir.mkdir(parents=True, exist_ok=True)
                if fname.endswith(".zip"):
                    with zipfile.ZipFile(archive_path, "r") as zf:
                        zf.extractall(ext_dir)
                elif fname.endswith((".tar.gz", ".tgz", ".tar")):
                    with tarfile.open(archive_path, "r:*") as tf:
                        tf.extractall(ext_dir)
                else:
                    return {"ok": True, "kind": "raw_file", "path": str(archive_path), "warning": dl.get("warning", "")}
                children = [c for c in ext_dir.iterdir() if c.is_dir()]
                extracted_root = children[0] if len(children) == 1 else ext_dir

            # Back up current python/ui source trees before applying
            backup_dir.mkdir(parents=True, exist_ok=True)
            applied_files: list[str] = []
            for p in extracted_root.rglob("*"):
                if not p.is_file():
                    continue
                rel = p.relative_to(extracted_root)
                if any(part in (".git", "__pycache__", ".veltn_data", "data", "dist", "build") for part in rel.parts):
                    continue
                dst = repo_root / rel
                if dst.is_file():
                    bak_dst = backup_dir / rel
                    bak_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst, bak_dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                applied_files.append(rel.as_posix())

            # Smoke test; auto-rollback ONLY if smoke test fails
            cmd = smoke_test_cmd or [sys.executable, "-m", "py_compile", str(repo_root / "core" / "version.py")]
            smoke = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=180)
            if smoke.returncode != 0:
                for b in backup_dir.rglob("*"):
                    if b.is_file():
                        rel = b.relative_to(backup_dir)
                        shutil.copy2(b, repo_root / rel)
                err_txt = (smoke.stderr or smoke.stdout or "Smoke test failed")[:400]
                record_download_diagnostic("update_rollback", src, err_txt, data_dir=self.data_dir)
                return {"ok": False, "rolled_back": True, "error": f"Smoke test failed; rolled back automatically: {err_txt}"}
            return {"ok": True, "applied_count": len(applied_files), "backup_dir": str(backup_dir)}
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    @staticmethod
    def verify_binary_sha256(file_path: Path, expected_sha256: str) -> bool:
        if not expected_sha256 or not Path(file_path).is_file():
            return False
        h = hashlib.sha256()
        with Path(file_path).open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest().lower() == expected_sha256.strip().lower()


CURATED_MARKETPLACE_SKILLS: tuple[dict[str, Any], ...] = (
    {
        "id": "mkt_persian_seo_copy",
        "name": "Persian SEO & Growth Copywriter",
        "category": "Marketing & Content",
        "description": "Crafts high-converting Persian & English SEO articles, landing pages, and meta tags.",
        "triggers": ["seo", "copy", "landing", "سئو", "مقاله", "تولید محتوا", "لندینگ"],
        "instructions": "Write natural, engaging Persian/English SEO copy with clear H2/H3 structure, keyword balance, and strong call-to-action without fluff.",
    },
    {
        "id": "mkt_fullstack_mvp",
        "name": "Startup Full-Stack MVP Builder",
        "category": "Software Engineering",
        "description": "Designs and writes complete end-to-end MVPs (FastAPI/Node + React/HTML + SQLite) ready to run.",
        "triggers": ["mvp", "startup", "saas", "استارتاپ", "محصول", "ساخت اپ"],
        "instructions": "Deliver minimal, runnable full-stack architecture with clean schema, REST API, responsive UI, and exact launch commands.",
    },
    {
        "id": "mkt_security_auditor",
        "name": "Defensive Security & Code Auditor",
        "category": "Security & DevOps",
        "description": "Audits code for OWASP vulnerabilities (SQLi, XSS, SSRF, auth flaws) and supplies hardened fixes.",
        "triggers": ["security", "owasp", "audit", "vulnerability", "امنیت", "آسیب‌پذیری", "تست نفوذ"],
        "instructions": "Inspect code defensively for injection, XSS, SSRF, secret leaks, and broken access control; provide concrete hardened patches.",
    },
    {
        "id": "mkt_data_sql_analyst",
        "name": "Data Science & SQL Business Analyst",
        "category": "Data & Analytics",
        "description": "Analyzes CSV/SQL datasets, writes optimized SQL queries, and summarizes KPIs clearly.",
        "triggers": ["csv", "excel", "kpi", "dashboard", "تحلیل داده", "اکسل", "آمار", "گزارش مالی"],
        "instructions": "Compute exact metrics, verify formulas, provide clean SQL/Python snippets, and present findings in compact tables.",
    },
    {
        "id": "mkt_devops_k8s",
        "name": "DevOps, Docker & Kubernetes Architect",
        "category": "Security & DevOps",
        "description": "Produces hardened multi-stage Dockerfiles, Kubernetes manifests, and zero-downtime CI/CD pipelines.",
        "triggers": ["docker", "kubernetes", "ci/cd", "deploy", "داکر", "دیپلوی", "سرور"],
        "instructions": "Output minimal non-root multi-stage Dockerfiles, healthchecks, resource limits, and rollback-safe deployment pipelines.",
    },
    {
        "id": "mkt_quantum_designer",
        "name": "Quantum Circuit & OpenQASM 3.0 Designer",
        "category": "Quantum & Research",
        "description": "Designs Bell/GHZ/QAOA circuits in OpenQASM 3.0, Qiskit, and PennyLane with PQC security guidance.",
        "triggers": ["quantum", "qiskit", "pennylane", "openqasm", "کوانتوم", "کیوبیت", "مدار کوانتومی"],
        "instructions": "Provide valid OpenQASM 3.0 and Qiskit/PennyLane code with statevector probabilities and hybrid QPU/classical trade-offs.",
    },
)


class VeltnSkillMarketplace:
    """1-Click Skill Marketplace integrated directly into VeltnSkillRegistry."""

    def list_catalog(self, skill_registry: Any = None) -> dict[str, Any]:
        installed_ids: set[str] = set()
        if skill_registry is not None:
            grouped = skill_registry.list_grouped()
            for s in grouped.get("user_skills", []) + grouped.get("ai_skills", []):
                installed_ids.add(str(s.get("id", "")))
        items = [dict(item, installed=(item["id"] in installed_ids)) for item in CURATED_MARKETPLACE_SKILLS]
        return {"total": len(items), "items": items}

    def install_skill(self, skill_id: str, skill_registry: Any) -> dict[str, Any]:
        target = next((x for x in CURATED_MARKETPLACE_SKILLS if x["id"] == skill_id), None)
        if not target:
            return {"ok": False, "error": f"Marketplace skill not found: {skill_id}"}
        sig_params = set(inspect.signature(skill_registry.save_skill).parameters.keys())
        kwargs = {
            "name": target["name"],
            "description": target["description"],
            "instructions": target["instructions"],
            "triggers": list(target["triggers"]),
        }
        if "skill_id" in sig_params:
            kwargs["skill_id"] = target["id"]
        if "scope" in sig_params:
            kwargs["scope"] = "user"
        saved = skill_registry.save_skill(**kwargs)
        return {"ok": True, "installed": saved}
