"""Typed capability requirements, policy-governed DependencyManager, & atomic staging (/core/dependency_manager.py)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sqlite3
import subprocess
import tarfile
import threading
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from core.capability_registry import CapabilityHandle, CapabilityRegistry
from core.download_policy import DownloadPolicyConfig
from core.model_manager import ModelReadinessManager
from core.model_registry import ModelRegistry


@dataclass(frozen=True)
class CapabilityRequirement:
    capability_id: str
    min_version: str = "0.0.0"
    platform_os: str = field(default_factory=lambda: platform.system().lower())
    arch: str = field(default_factory=lambda: platform.machine().lower())
    probe_kind: str = "binary"  # "binary" | "ocr_lang" | "python_pkg" | "compiler"
    language: Optional[str] = None


@dataclass(frozen=True)
class CapabilityProbeResult:
    available: bool
    status: str  # "ready" | "missing_binary" | "missing_language_data" | "incompatible_version" | "failed_probe" | "unsupported_platform"
    version: Optional[str] = None
    detail: str = ""
    missing_requirement: Optional[CapabilityRequirement] = None


@dataclass(frozen=True)
class TrustedArtifactCandidate:
    capability_id: str
    publisher: str
    version: str
    platform_os: str
    arch: str
    url: str
    expected_sha256: str
    size_bytes: int
    filename: str
    archive_type: str = "raw"  # "raw" | "zip" | "tar.gz"
    license_id: str = "Apache-2.0"
    source_url: str = ""
    reason: str = "Approved catalog or upstream release"


@dataclass
class DependencyPolicy:
    auto_research: bool = True
    auto_provision: bool = True
    approved_publishers: tuple[str, ...] = ("tesseract-ocr", "python-psf", "ffmpeg-org", "btbn-ffmpeg", "omniedge-official")
    max_download_bytes: int = 250 * 1024 * 1024
    max_disk_bytes: int = 1024 * 1024 * 1024
    offline_mode: bool = False
    allow_system_wide: bool = False


class DependencyManager:
    """Durable capability lifecycle: detected -> resolving -> downloading -> verified -> staged -> probed -> active."""

    def __init__(
        self,
        data_dir: Path,
        policy: Optional[DependencyPolicy] = None,
        catalog: Optional[list[TrustedArtifactCandidate]] = None,
        registry: Optional[CapabilityRegistry] = None,
    ) -> None:
        self.data_dir = data_dir
        self.deps_root = data_dir / "deps"
        self.cache_dir = data_dir / "dep_cache"
        self.deps_root.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.policy = policy or DependencyPolicy()
        self.catalog: list[TrustedArtifactCandidate] = list(catalog or [])
        self.registry = registry or CapabilityRegistry()
        self._model_manager = ModelReadinessManager(data_dir=data_dir, registry=ModelRegistry())
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Lock] = {}
        self._conn = sqlite3.connect(str(data_dir / "deps.db"), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dep_jobs (
                dep_job_id TEXT PRIMARY KEY,
                capability_id TEXT NOT NULL,
                originating_job_id TEXT,
                state TEXT NOT NULL,
                version TEXT,
                publisher TEXT,
                source_url TEXT,
                expected_sha256 TEXT,
                install_path TEXT,
                messages_json TEXT NOT NULL DEFAULT '[]',
                error TEXT,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS active_deps (
                capability_id TEXT PRIMARY KEY,
                version TEXT NOT NULL,
                publisher TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                install_path TEXT NOT NULL,
                previous_version TEXT,
                previous_path TEXT,
                activated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def _run_functional_probe(self, req: CapabilityRequirement, target_path: Path) -> tuple[bool, str]:
        spec = self.registry.get(req.capability_id)
        if spec is not None and spec.custom_probe is not None:
            return spec.custom_probe(target_path)
        return self._default_functional_probe(req, target_path)

    def probe_requirement(
        self,
        req: CapabilityRequirement,
        probe_fn: Optional[Callable[[Path], tuple[bool, str]]] = None,
    ) -> CapabilityProbeResult:
        # 1. Check already activated per-user managed dependency with REAL functional probe (never file presence alone!)
        active = self.get_active(req.capability_id)
        if active:
            ap = Path(active["install_path"])
            if ap.exists():
                ok_p, p_msg = probe_fn(ap) if probe_fn is not None else self._run_functional_probe(req, ap)
                if ok_p:
                    return CapabilityProbeResult(True, "ready", version=active["version"], detail=f"Managed {req.capability_id} {active['version']} ready ({p_msg})")
                return CapabilityProbeResult(False, "failed_probe", version=active["version"], detail=p_msg, missing_requirement=req)

        # 2. Probe host system binaries / language packs
        if req.capability_id.startswith("ocr_lang_") or (req.probe_kind == "ocr_lang" and req.language):
            lang = req.language or req.capability_id.replace("ocr_lang_", "") or "fas"
            tbin = shutil.which("tesseract")
            if not tbin:
                return CapabilityProbeResult(False, "missing_binary", detail="tesseract binary missing", missing_requirement=CapabilityRequirement("ocr_tesseract", probe_kind="binary"))
            try:
                import pytesseract
                langs = pytesseract.get_languages(config="")
                if lang in langs:
                    return CapabilityProbeResult(True, "ready", version="system", detail=f"System OCR language '{lang}' ready")
                return CapabilityProbeResult(False, "missing_language_data", detail=f"OCR requires language data '{lang}'.", missing_requirement=req)
            except Exception as exc:
                return CapabilityProbeResult(False, "failed_probe", detail=str(exc), missing_requirement=req)

        if req.probe_kind == "binary":
            found = shutil.which(req.capability_id) or (shutil.which("tesseract") if req.capability_id == "ocr_tesseract" else None)
            if found:
                ok_host, host_msg = self._run_functional_probe(req, Path(found))
                if ok_host:
                    return CapabilityProbeResult(True, "ready", version="system", detail=f"System binary {found} ready ({host_msg})")
            return CapabilityProbeResult(False, "missing_binary", detail=f"Missing or non-functional binary: {req.capability_id}", missing_requirement=req)

        if req.probe_kind == "python_pkg":
            try:
                __import__(req.capability_id.replace("python_pkg:", ""))
                return CapabilityProbeResult(True, "ready", version="installed", detail="Python package available")
            except ImportError:
                return CapabilityProbeResult(False, "missing_binary", detail=f"Missing package {req.capability_id}", missing_requirement=req)

        return CapabilityProbeResult(False, "unsupported_platform", detail=f"Unsupported probe {req.probe_kind}", missing_requirement=req)

    def validate_candidate(self, cand: TrustedArtifactCandidate, req: CapabilityRequirement) -> tuple[bool, str]:
        spec = self.registry.get(req.capability_id)
        allowed_pubs = spec.approved_publishers if (spec and spec.approved_publishers) else self.policy.approved_publishers
        if cand.publisher not in allowed_pubs and cand.publisher not in self.policy.approved_publishers:
            return False, f"Untrusted publisher: {cand.publisher}"
        if cand.platform_os.lower() not in (req.platform_os.lower(), "any"):
            return False, f"OS mismatch: {cand.platform_os} != {req.platform_os}"
        if cand.arch.lower() not in (req.arch.lower(), "any", "noarch"):
            return False, f"Architecture mismatch: {cand.arch} != {req.arch}"
        if not cand.expected_sha256 or len(cand.expected_sha256) != 64:
            return False, "Missing or invalid expected SHA-256 digest."
        if cand.size_bytes > self.policy.max_download_bytes:
            return False, f"Artifact size {cand.size_bytes} exceeds max_download_bytes."
        return True, "OK"

    def _safe_extract(self, archive_path: Path, stage_dir: Path, archive_type: str, capability_id: str = "") -> Path:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        if archive_type == "raw":
            dst = stage_dir / archive_path.name
            shutil.copy2(archive_path, dst)
            if capability_id in ("ffmpeg", "ocr_tesseract") or dst.suffix in ("", ".sh"):
                try:
                    os.chmod(dst, 0o755)
                except OSError:
                    pass
            return dst
        if archive_type == "zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    target = (stage_dir / info.filename).resolve()
                    if not str(target).startswith(str(stage_dir.resolve())):
                        raise ValueError(f"Unsafe zip path traversal: {info.filename}")
                zf.extractall(stage_dir)
            return self._locate_staged_entry(stage_dir, capability_id)
        if archive_type == "tar.gz":
            with tarfile.open(archive_path, "r:gz") as tf:
                for m in tf.getmembers():
                    target = (stage_dir / m.name).resolve()
                    if not str(target).startswith(str(stage_dir.resolve())):
                        raise ValueError(f"Unsafe tar path traversal: {m.name}")
                tf.extractall(stage_dir)
            return self._locate_staged_entry(stage_dir, capability_id)
        raise ValueError(f"Unsupported archive_type: {archive_type}")

    @staticmethod
    def _locate_staged_entry(stage_dir: Path, capability_id: str) -> Path:
        if capability_id:
            for p in stage_dir.rglob(capability_id):
                if p.is_file():
                    try:
                        os.chmod(p, 0o755)
                    except OSError:
                        pass
                    return p
        return stage_dir

    def provision(
        self,
        req: CapabilityRequirement,
        originating_job_id: str = "",
        resolver_fn: Optional[Callable[[CapabilityRequirement], Optional[TrustedArtifactCandidate]]] = None,
        probe_fn: Optional[Callable[[Path], tuple[bool, str]]] = None,
        is_offline: Optional[bool] = None,
        is_cancelled_fn: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        offline = self.policy.offline_mode if is_offline is None else is_offline
        with self._lock:
            dep_lock = self._inflight.setdefault(req.capability_id, threading.Lock())

        with dep_lock:
            messages: list[str] = []
            dep_job_id = f"dep_{req.capability_id}_{int(time.time() * 1000)}"

            def _record(state: str, msg: Optional[str] = None, **kw: Any) -> None:
                if msg:
                    messages.append(msg)
                self._conn.execute(
                    """
                    INSERT INTO dep_jobs (dep_job_id, capability_id, originating_job_id, state, version, publisher, source_url, expected_sha256, install_path, messages_json, error, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(dep_job_id) DO UPDATE SET
                        state=excluded.state, version=excluded.version, publisher=excluded.publisher,
                        source_url=excluded.source_url, expected_sha256=excluded.expected_sha256,
                        install_path=excluded.install_path, messages_json=excluded.messages_json,
                        error=excluded.error, updated_at=excluded.updated_at
                    """,
                    (
                        dep_job_id, req.capability_id, originating_job_id, state,
                        kw.get("version"), kw.get("publisher"), kw.get("source_url"),
                        kw.get("expected_sha256"), kw.get("install_path"),
                        json.dumps(messages, ensure_ascii=False), kw.get("error"), time.time(),
                    ),
                )
                self._conn.commit()

            # 1. Probe existing / cached first with functional readiness check
            pre = self.probe_requirement(req, probe_fn=probe_fn)
            if pre.available:
                _record("ready", f"{req.capability_id} already ready ({pre.version}).", version=pre.version)
                handle = self.get_handle(req.capability_id)
                if handle is None:
                    host_bin = shutil.which(req.capability_id) or (shutil.which("tesseract") if req.capability_id == "ocr_tesseract" else None)
                    handle = CapabilityHandle(
                        capability_id=req.capability_id,
                        version=str(pre.version or "system"),
                        publisher="host-system",
                        sha256="host",
                        executable_path=Path(host_bin) if host_bin else None,
                        managed=False,
                    )
                return {
                    "ok": True,
                    "state": "ready",
                    "dep_job_id": dep_job_id,
                    "messages": messages,
                    "active": self.get_active(req.capability_id),
                    "handle": handle,
                }

            _record("detected", f"[detected] Missing capability: {req.capability_id} ({pre.detail}).")

            # Check if we already have a verified cached artifact for this capability
            cached_cand = next((c for c in self.catalog if c.capability_id == req.capability_id), None)
            if cached_cand and (self.cache_dir / cached_cand.filename).exists():
                ok_d, _ = ModelReadinessManager.verify_downloaded_artifact(self.cache_dir / cached_cand.filename, cached_cand.expected_sha256)
                if ok_d:
                    return self._stage_probe_activate(cached_cand, self.cache_dir / cached_cand.filename, req, _record, messages, dep_job_id, probe_fn)

            if offline:
                _record("offline_blocked", f"Offline mode blocks external provisioning for {req.capability_id}.", error="OFFLINE_BLOCKED")
                return {"ok": False, "state": "offline_blocked", "dep_job_id": dep_job_id, "messages": messages, "error": "OFFLINE_BLOCKED"}

            if not self.policy.auto_provision:
                _record("blocked_untrusted", "Automatic provisioning disabled by admin policy.", error="POLICY_BLOCKED")
                return {"ok": False, "state": "blocked_untrusted", "dep_job_id": dep_job_id, "messages": messages, "error": "POLICY_BLOCKED"}

            # 2. Select from catalog or research via bounded resolver
            _record("resolving", f"[resolving] Searching compatible release for {req.capability_id}...")
            cand = cached_cand
            if cand is None and resolver_fn is not None and self.policy.auto_research:
                cand = resolver_fn(req)
            if cand is None:
                _record("failed", f"No verified candidate found for {req.capability_id}.", error="NOT_FOUND")
                return {"ok": False, "state": "failed", "dep_job_id": dep_job_id, "messages": messages, "error": "NOT_FOUND"}

            valid, v_reason = self.validate_candidate(cand, req)
            if not valid:
                _record("blocked_untrusted", f"Candidate rejected: {v_reason}", version=cand.version, publisher=cand.publisher, error=v_reason)
                return {"ok": False, "state": "blocked_untrusted", "dep_job_id": dep_job_id, "messages": messages, "error": v_reason}

            _record("selected", f"Selected {cand.publisher} v{cand.version} ({cand.reason}).", version=cand.version, publisher=cand.publisher, source_url=cand.source_url or cand.url, expected_sha256=cand.expected_sha256)

            if is_cancelled_fn and is_cancelled_fn():
                _record("cancelled", "Task cancelled during provisioning.")
                return {"ok": False, "state": "cancelled", "dep_job_id": dep_job_id, "messages": messages}

            # Deduplicate concurrent/identical version+digest if already active & functional
            cur_active = self.get_active(req.capability_id)
            if cur_active and cur_active.get("version") == cand.version and cur_active.get("sha256") == cand.expected_sha256:
                cur_path = Path(str(cur_active["install_path"]))
                ok_cur, _ = probe_fn(cur_path) if probe_fn is not None else self._run_functional_probe(req, cur_path)
                if ok_cur:
                    _record("ready", f"Deduplicated against active {cand.capability_id} v{cand.version}.", version=cand.version, install_path=str(cur_path))
                    return {"ok": True, "state": "ready", "dep_job_id": dep_job_id, "messages": messages, "active": cur_active, "handle": self.get_handle(req.capability_id)}

            # 3. Download & Verify via unified DownloadPolicy
            _record("downloading", f"[downloading] Downloading {cand.filename}...")
            dl_dest = self.cache_dir / cand.expected_sha256[:12] / cand.filename
            # Also support pre-seeded partial file at cache_dir / cand.filename
            legacy_part = self.cache_dir / cand.filename
            dl_dest.parent.mkdir(parents=True, exist_ok=True)
            if legacy_part.exists() and not dl_dest.exists():
                legacy_part.replace(dl_dest.with_name(dl_dest.name + ".partial"))
            dl_policy = DownloadPolicyConfig(max_download_bytes=self.policy.max_download_bytes)
            try:
                dl_prog = self._model_manager.download_model_from_url(
                    model_id=cand.capability_id,
                    url=cand.url,
                    dest_path=dl_dest,
                    expected_sha256=cand.expected_sha256,
                    resume=True,
                    policy_cfg=dl_policy,
                    is_cancelled_fn=is_cancelled_fn,
                )
            except InterruptedError:
                _record("cancelled", "Task cancelled during download.")
                return {"ok": False, "state": "cancelled", "dep_job_id": dep_job_id, "messages": messages}
            except Exception as exc:
                _record("failed", f"Download failed: {exc}", error=str(exc))
                return {"ok": False, "state": "failed", "dep_job_id": dep_job_id, "messages": messages, "error": str(exc)}

            _record("verified", f"[verified] SHA-256 verified for {cand.filename}.")
            if not dl_prog.verified:
                _record("failed", "Digest verification failed.", error="DIGEST_MISMATCH")
                return {"ok": False, "state": "failed", "dep_job_id": dep_job_id, "messages": messages, "error": "DIGEST_MISMATCH"}

            if is_cancelled_fn and is_cancelled_fn():
                _record("cancelled", "Task cancelled after download; not activating.")
                return {"ok": False, "state": "cancelled", "dep_job_id": dep_job_id, "messages": messages}

            return self._stage_probe_activate(cand, dl_dest, req, _record, messages, dep_job_id, probe_fn)

    def _default_functional_probe(self, req: CapabilityRequirement, staged_entry: Path) -> tuple[bool, str]:
        if not staged_entry.exists() or (staged_entry.is_file() and staged_entry.stat().st_size == 0):
            return False, "READINESS_FAILED: staged artifact is missing or empty"
        if req.probe_kind == "ocr_lang":
            tbin = shutil.which("tesseract")
            if not tbin:
                return False, "READINESS_FAILED: tesseract binary unavailable for OCR probe"
            tess_dir = staged_entry.parent if staged_entry.is_file() else staged_entry
            proc = subprocess.run([tbin, "--tessdata-dir", str(tess_dir), "--list-langs"], capture_output=True, text=True, timeout=5)
            lang = req.language or "fas"
            if proc.returncode != 0 or lang not in proc.stdout.splitlines():
                return False, f"READINESS_FAILED: tesseract failed to load language {lang}"
            return True, f"Functional OCR --list-langs probe passed for {lang}"
        if req.probe_kind == "binary" and staged_entry.is_file():
            flag = "-version" if req.capability_id == "ffmpeg" else "--version"
            try:
                proc = subprocess.run([str(staged_entry), flag], capture_output=True, text=True, timeout=5)
                if proc.returncode != 0:
                    return False, f"READINESS_FAILED: binary exited with {proc.returncode}"
                return True, f"Functional binary {flag} probe passed"
            except OSError as exc:
                return False, f"READINESS_FAILED: {exc}"
        if req.probe_kind == "python_pkg":
            import importlib
            try:
                importlib.import_module(req.capability_id.replace("python_pkg:", ""))
                return True, "Python package import probe passed"
            except ImportError as exc:
                return False, f"READINESS_FAILED: {exc}"
        return False, f"READINESS_FAILED: no functional probe for {req.probe_kind}"

    def _stage_probe_activate(
        self,
        cand: TrustedArtifactCandidate,
        artifact_path: Path,
        req: CapabilityRequirement,
        _record: Callable[..., None],
        messages: list[str],
        dep_job_id: str,
        probe_fn: Optional[Callable[[Path], tuple[bool, str]]],
    ) -> dict[str, Any]:
        stage_dir = self.deps_root / cand.capability_id / f"staging_{cand.version}"
        final_dir = self.deps_root / cand.capability_id / cand.version
        _record("staged", f"[staged] Staging {cand.capability_id} v{cand.version}...")
        try:
            staged_entry = self._safe_extract(artifact_path, stage_dir, cand.archive_type, capability_id=cand.capability_id)
        except Exception as exc:
            shutil.rmtree(stage_dir, ignore_errors=True)
            _record("failed", f"Staging failed: {exc}", error=str(exc))
            return {"ok": False, "state": "failed", "dep_job_id": dep_job_id, "messages": messages, "error": str(exc)}

        _record("probed", f"[probed] Running readiness probe for {cand.capability_id}...")
        if probe_fn is not None:
            ok_p, p_msg = probe_fn(staged_entry)
        else:
            ok_p, p_msg = self._run_functional_probe(req, staged_entry)
        if not ok_p:
            shutil.rmtree(stage_dir, ignore_errors=True)
            _record("failed", f"Readiness probe failed: {p_msg}", error=p_msg)
            return {"ok": False, "state": "failed", "dep_job_id": dep_job_id, "messages": messages, "error": p_msg}

        # Atomic swap preserving any previous healthy version
        backup_dir = self.deps_root / cand.capability_id / f"backup_{cand.version}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        if final_dir.exists():
            final_dir.replace(backup_dir)
        try:
            stage_dir.replace(final_dir)
        except Exception as exc:
            if backup_dir.exists() and not final_dir.exists():
                backup_dir.replace(final_dir)
            _record("failed", f"Atomic activation failed: {exc}", error=str(exc))
            return {"ok": False, "state": "failed", "dep_job_id": dep_job_id, "messages": messages, "error": str(exc)}
        shutil.rmtree(backup_dir, ignore_errors=True)

        if cand.archive_type == "raw":
            install_target = str(final_dir / artifact_path.name)
        elif staged_entry.is_file():
            rel_entry = staged_entry.relative_to(stage_dir) if stage_dir in staged_entry.parents else Path(staged_entry.name)
            install_target = str(final_dir / rel_entry)
        else:
            install_target = str(final_dir)

        prev = self.get_active(cand.capability_id)
        self._conn.execute(
            """
            INSERT INTO active_deps (capability_id, version, publisher, sha256, install_path, previous_version, previous_path, activated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(capability_id) DO UPDATE SET
                version=excluded.version, publisher=excluded.publisher, sha256=excluded.sha256,
                install_path=excluded.install_path, previous_version=excluded.previous_version,
                previous_path=excluded.previous_path, activated_at=excluded.activated_at
            """,
            (
                cand.capability_id, cand.version, cand.publisher, cand.expected_sha256, install_target,
                prev["version"] if prev else None, prev["install_path"] if prev else None, time.time(),
            ),
        )
        _record("ready", f"[active] Probe passed ({p_msg}). {cand.capability_id} v{cand.version} is active.", version=cand.version, publisher=cand.publisher, install_path=install_target)
        return {
            "ok": True,
            "state": "ready",
            "dep_job_id": dep_job_id,
            "messages": messages,
            "active": self.get_active(cand.capability_id),
            "handle": self.get_handle(cand.capability_id),
        }

    def rollback_dependency(self, capability_id: str) -> bool:
        cur = self.get_active(capability_id)
        if not cur or not cur.get("previous_version") or not cur.get("previous_path"):
            return False
        self._conn.execute(
            "UPDATE active_deps SET version = ?, install_path = ?, previous_version = NULL, previous_path = NULL, activated_at = ? WHERE capability_id = ?",
            (cur["previous_version"], cur["previous_path"], time.time(), capability_id),
        )
        self._conn.commit()
        return True

    def get_active(self, capability_id: str) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT capability_id, version, publisher, sha256, install_path, previous_version, previous_path, activated_at FROM active_deps WHERE capability_id = ?",
            (capability_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "capability_id": row[0], "version": row[1], "publisher": row[2], "sha256": row[3],
            "install_path": row[4], "previous_version": row[5], "previous_path": row[6], "activated_at": row[7],
        }

    def get_handle(self, capability_id: str) -> Optional[CapabilityHandle]:
        act = self.get_active(capability_id)
        if not act:
            return None
        ip = Path(str(act["install_path"]))
        data_paths: dict[str, Path] = {}
        exec_path: Optional[Path] = None
        if capability_id.startswith("ocr_lang_"):
            data_paths["tessdata_dir"] = ip.parent if ip.is_file() else ip
            data_paths["traineddata"] = ip
        elif ip.is_file():
            exec_path = ip
        else:
            data_paths["root"] = ip
        return CapabilityHandle(
            capability_id=capability_id,
            version=str(act["version"]),
            publisher=str(act["publisher"]),
            sha256=str(act["sha256"]),
            executable_path=exec_path,
            data_paths=data_paths,
            verified_at=float(act["activated_at"]),
            managed=True,
        )

    def list_status(self) -> dict[str, Any]:
        active = [
            {"capability_id": r[0], "version": r[1], "publisher": r[2], "sha256": r[3], "install_path": r[4]}
            for r in self._conn.execute("SELECT capability_id, version, publisher, sha256, install_path FROM active_deps").fetchall()
        ]
        jobs = [
            {"dep_job_id": r[0], "capability_id": r[1], "originating_job_id": r[2], "state": r[3], "version": r[4], "error": r[5]}
            for r in self._conn.execute("SELECT dep_job_id, capability_id, originating_job_id, state, version, error FROM dep_jobs ORDER BY updated_at DESC LIMIT 20").fetchall()
        ]
        return {"policy": asdict(self.policy), "active_dependencies": active, "recent_jobs": jobs}

    def close(self) -> None:
        self._conn.close()


VOICE_OPTIONAL_PACKAGES: tuple[str, ...] = (
    "faster-whisper>=1.0",
    "ctranslate2>=4.0",
    "silero-vad>=5.1",
    "webrtcvad>=2.0.10",
    "edge-tts>=6.1.12",
)


def ensure_voice_python_packages(
    progress_cb: Optional[Callable[[str], None]] = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Install optional STT/VAD/TTS packages (faster-whisper, ctranslate2, silero-vad, webrtcvad) on first voice use with visible progress."""
    import importlib.util
    import sys as _sys

    checks = [
        ("faster_whisper", "faster-whisper>=1.0"),
        ("ctranslate2", "ctranslate2>=4.0"),
        ("silero_vad", "silero-vad>=5.1"),
        ("webrtcvad", "webrtcvad>=2.0.10"),
        ("edge_tts", "edge-tts>=6.1.12"),
    ]
    missing = [spec for mod, spec in checks if importlib.util.find_spec(mod) is None]
    if not missing:
        return {"ok": True, "already_installed": True, "installed": [], "failed": []}
    if dry_run:
        return {"ok": True, "already_installed": False, "missing": missing, "installed": [], "failed": []}

    installed: list[str] = []
    failed: list[dict[str, str]] = []
    for spec in missing:
        if progress_cb:
            progress_cb(f"Installing voice dependency: {spec}...")
        cmd = [_sys.executable, "-m", "pip", "install", "--no-warn-script-location", spec]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            res = subprocess.run(
                [_sys.executable, "-m", "pip", "install", "--user", "--no-warn-script-location", spec],
                capture_output=True,
                text=True,
            )
        if res.returncode == 0:
            installed.append(spec)
            if progress_cb:
                progress_cb(f"Installed {spec}")
        else:
            err_tail = (res.stderr or res.stdout or "pip failed").strip()[-240:]
            failed.append({"package": spec, "error": err_tail})
            if progress_cb:
                progress_cb(f"Optional voice package {spec} skipped: {err_tail}")
    return {"ok": len(failed) == 0, "already_installed": False, "installed": installed, "failed": failed}
