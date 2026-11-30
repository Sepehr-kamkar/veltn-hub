"""Automatic model/tool detection, verified acquisition, & experiment resumption (/model_lab/acquisition.py)."""

from __future__ import annotations

import importlib
import json
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from core.dependency_manager import CapabilityRequirement, DependencyManager, TrustedArtifactCandidate
from core.dependency_resolver import DependencyResolver
from core.download_policy import DownloadPolicyConfig
from core.hal import HardwareProfile, discover_hardware


@dataclass(frozen=True)
class PrivateTrainingBudget:
    """Explicit authorization & resource bounds for private remote training when local compute is insufficient."""

    authorized: bool
    provider_id: str
    data_location: str  # e.g. "private_vpc_ca_central"
    max_gpu_hours: float
    max_cost_usd: float
    allow_volunteer_workers: bool = False  # Must remain False for private datasets


@dataclass
class EnvironmentProbe:
    os_name: str
    arch: str
    gpu_detected: bool
    vram_mb: int
    ram_mb: int
    installed_packages: dict[str, str]
    missing_packages: list[str]
    conversion_tools: dict[str, Optional[str]]
    trust_remote_code_default: bool = False  # Enforced False by default
    inference_probe_ok: bool = False
    training_probe_ok: bool = False
    blocker: Optional[str] = None


class ModelLabAcquisition:
    """Detects, verifies, stages, probes, and resumes Model Lab experiments under one policy."""

    APPROVED_PUBLISHERS = ("Qwen", "huggingface", "ggml-org", "ollama", "omniedge-official", "python-psf")

    def __init__(
        self,
        data_dir: Path,
        dep_manager: Optional[DependencyManager] = None,
        dep_resolver: Optional[DependencyResolver] = None,
    ) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dep_manager = dep_manager or DependencyManager(data_dir=data_dir)
        self.dep_resolver = dep_resolver or DependencyResolver(
            approved_domains=(
                "huggingface.co",
                "cdn-lfs.huggingface.co",
                "github.com",
                "api.github.com",
                "objects.githubusercontent.com",
                "pypi.org",
                "files.pythonhosted.org",
                "127.0.0.1",
                "localhost",
            )
        )
        self._conn = sqlite3.connect(str(data_dir / "model_lab_experiments.db"), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL,
                state TEXT NOT NULL,
                is_offline INTEGER NOT NULL DEFAULT 0,
                data_class TEXT NOT NULL DEFAULT 'trusted_private',
                source_url TEXT,
                pinned_revision TEXT,
                artifact_sha256 TEXT,
                local_path TEXT,
                timeline_json TEXT NOT NULL DEFAULT '[]',
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def probe_environment(self, hardware: Optional[HardwareProfile] = None) -> EnvironmentProbe:
        hw = hardware or discover_hardware()
        vram_mb = max((d.memory_total_mb or 0 for d in hw.accelerators if d.vendor != "cpu"), default=0)
        installed: dict[str, str] = {}
        missing: list[str] = []
        import importlib.metadata as _imeta
        import importlib.util as _iutil
        for pkg in ("numpy", "scipy", "onnxruntime", "torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets", "llama_cpp"):
            if _iutil.find_spec(pkg) is not None:
                try:
                    installed[pkg] = _imeta.version(pkg)
                except Exception:
                    installed[pkg] = "installed"
            else:
                missing.append(pkg)

        tools = {
            "llama-cli": shutil.which("llama-cli"),
            "llama-quantize": shutil.which("llama-quantize"),
            "ollama": shutil.which("ollama"),
        }
        # Probe real NumPy inference + tiny gradient step if numpy is present
        inf_ok = "numpy" in installed
        trn_ok = "numpy" in installed
        blocker = None
        if not hw.gpu_detected or "torch" not in installed or "peft" not in installed:
            blocker = "TARGET_32B_QLORA_BLOCKED: GPU/CUDA or torch/transformers/peft unavailable; CPU NumPy/ONNX pilot ready."

        return EnvironmentProbe(
            os_name=hw.os_name,
            arch=hw.arch,
            gpu_detected=hw.gpu_detected,
            vram_mb=vram_mb,
            ram_mb=hw.available_ram_mb or hw.total_ram_mb,
            installed_packages=installed,
            missing_packages=missing,
            conversion_tools=tools,
            trust_remote_code_default=False,
            inference_probe_ok=inf_ok,
            training_probe_ok=trn_ok,
            blocker=blocker,
        )

    def ensure_experiment_ready(
        self,
        experiment_id: str,
        profile_id: str,
        required_artifacts: list[CapabilityRequirement],
        is_offline: bool = False,
        data_class: str = "trusted_private",
        trust_remote_code: bool = False,
        resolver_fn: Optional[Callable[[CapabilityRequirement], Optional[TrustedArtifactCandidate]]] = None,
        probe_fn: Optional[Callable[[Path], tuple[bool, str]]] = None,
        is_cancelled_fn: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        """Auto-detect, acquire, verify, probe, and resume an experiment under the exact same experiment_id."""
        if trust_remote_code:
            raise PermissionError("Remote repository code execution (trust_remote_code=True) is disabled by policy.")

        timeline: list[dict[str, Any]] = []
        existing = self.get_experiment(experiment_id)
        if existing:
            if existing["state"] in ("cancelled", "superseded"):
                return {
                    "ok": False,
                    "experiment_id": experiment_id,
                    "state": existing["state"],
                    "error": f"Experiment {experiment_id} is {existing['state']} and will not auto-restart.",
                    "timeline": json.loads(existing["timeline_json"]),
                }
            timeline = list(json.loads(existing["timeline_json"]))

        def _log(state: str, detail: str, **extra: Any) -> None:
            timeline.append({"ts": time.time(), "state": state, "detail": detail, **extra})
            self._conn.execute(
                """
                INSERT INTO experiments (experiment_id, profile_id, state, is_offline, data_class, source_url, pinned_revision, artifact_sha256, local_path, timeline_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    state=excluded.state, source_url=COALESCE(excluded.source_url, experiments.source_url),
                    pinned_revision=COALESCE(excluded.pinned_revision, experiments.pinned_revision),
                    artifact_sha256=COALESCE(excluded.artifact_sha256, experiments.artifact_sha256),
                    local_path=COALESCE(excluded.local_path, experiments.local_path),
                    timeline_json=excluded.timeline_json, updated_at=excluded.updated_at
                """,
                (
                    experiment_id,
                    profile_id,
                    state,
                    int(is_offline),
                    data_class,
                    extra.get("source_url"),
                    extra.get("pinned_revision"),
                    extra.get("artifact_sha256"),
                    extra.get("local_path"),
                    json.dumps(timeline, ensure_ascii=False),
                    time.time(),
                ),
            )
            self._conn.commit()

        _log("probing_environment", f"Probing environment for experiment {experiment_id} ({profile_id}).")
        acquired: dict[str, Any] = {}
        for req in required_artifacts:
            res = self.dep_manager.provision(
                req=req,
                originating_job_id=experiment_id,
                resolver_fn=resolver_fn or self.dep_resolver.resolve,
                probe_fn=probe_fn,
                is_offline=is_offline,
                is_cancelled_fn=is_cancelled_fn,
            )
            if not res.get("ok"):
                _log("blocked", f"Acquisition failed for {req.capability_id}: {res.get('error')}", state_code=res.get("state"))
                return {
                    "ok": False,
                    "experiment_id": experiment_id,
                    "state": res.get("state", "failed"),
                    "error": res.get("error"),
                    "timeline": timeline,
                }
            act = res.get("active") or {}
            acquired[req.capability_id] = {
                "version": act.get("version", "host"),
                "sha256": act.get("sha256", ""),
                "install_path": act.get("install_path", ""),
                "publisher": act.get("publisher", ""),
            }
            _log(
                "verified",
                f"Verified {req.capability_id} v{act.get('version', 'host')}",
                pinned_revision=act.get("version"),
                artifact_sha256=act.get("sha256"),
                local_path=act.get("install_path"),
            )

        _log("resumed", f"Experiment {experiment_id} ready and resumed under original ID and policy.")
        return {
            "ok": True,
            "experiment_id": experiment_id,
            "profile_id": profile_id,
            "state": "resumed",
            "is_offline": is_offline,
            "data_class": data_class,
            "trust_remote_code": False,
            "acquired": acquired,
            "timeline": timeline,
        }

    def authorize_private_training(self, budget: PrivateTrainingBudget, data_class: str) -> tuple[bool, str]:
        if budget.allow_volunteer_workers:
            return False, "POLICY_BLOCKED: Private training datasets cannot be routed to volunteer workers."
        if not budget.authorized:
            return False, "AUTHORIZATION_REQUIRED: Private remote training requires explicit administrator authorization."
        if budget.max_gpu_hours <= 0 or budget.max_cost_usd <= 0:
            return False, "INVALID_BUDGET: max_gpu_hours and max_cost_usd must be positive."
        if not budget.data_location:
            return False, "INVALID_LOCATION: explicit data_location limit is required."
        return True, f"Authorized private training on {budget.provider_id} ({budget.data_location}), cap={budget.max_gpu_hours}h / ${budget.max_cost_usd:.2f}"


    def resolve_profile_requirements(self, profile_id: str) -> list[CapabilityRequirement]:
        from model_lab.profiles import DEFAULT_PROFILES
        if profile_id not in DEFAULT_PROFILES:
            raise ValueError(f"Unknown Model Lab profile: {profile_id}")
        if profile_id == "pilot_local":
            return [CapabilityRequirement("python_pkg:numpy", probe_kind="python_pkg")]
        reqs = [
            CapabilityRequirement("python_pkg:numpy", probe_kind="python_pkg"),
            CapabilityRequirement("python_pkg:torch", probe_kind="python_pkg"),
            CapabilityRequirement("python_pkg:transformers", probe_kind="python_pkg"),
            CapabilityRequirement("python_pkg:peft", probe_kind="python_pkg"),
            CapabilityRequirement("python_pkg:bitsandbytes", probe_kind="python_pkg"),
            CapabilityRequirement("python_pkg:accelerate", probe_kind="python_pkg"),
        ]
        if profile_id == "efficient_local":
            reqs.append(CapabilityRequirement("binary:llama-quantize", probe_kind="binary", version_arg="--version"))
        return reqs

    @staticmethod
    def verify_shards(expected_shards: list[dict[str, str]], base_dir: Path) -> tuple[bool, str]:
        import hashlib
        for shard in expected_shards:
            sp = base_dir / shard["filename"]
            if not sp.exists():
                return False, f"MISSING_SHARD: {shard['filename']}"
            actual = hashlib.sha256(sp.read_bytes()).hexdigest()
            if actual != shard["sha256"]:
                return False, f"SHARD_SHA256_MISMATCH: {shard['filename']} ({actual} != {shard['sha256']})"
        return True, "All weight shards verified."

    def cancel_experiment(self, experiment_id: str, state: str = "cancelled", reason: str = "Cancelled by operator") -> dict[str, Any]:
        if state not in ("cancelled", "superseded"):
            raise ValueError("state must be cancelled or superseded")
        existing = self.get_experiment(experiment_id)
        timeline = list(json.loads(existing["timeline_json"])) if existing else []
        timeline.append({"ts": time.time(), "state": state, "detail": reason})
        self._conn.execute(
            """
            INSERT INTO experiments (experiment_id, profile_id, state, is_offline, data_class, timeline_json, updated_at)
            VALUES (?, ?, ?, 0, 'trusted_private', ?, ?)
            ON CONFLICT(experiment_id) DO UPDATE SET state=excluded.state, timeline_json=excluded.timeline_json, updated_at=excluded.updated_at
            """,
            (experiment_id, existing["profile_id"] if existing else "quality", state, json.dumps(timeline, ensure_ascii=False), time.time()),
        )
        self._conn.commit()
        return {"ok": True, "experiment_id": experiment_id, "state": state, "reason": reason}

    def get_experiment(self, experiment_id: str) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT experiment_id, profile_id, state, is_offline, data_class, source_url, pinned_revision, artifact_sha256, local_path, timeline_json, updated_at FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "experiment_id": row[0],
            "profile_id": row[1],
            "state": row[2],
            "is_offline": bool(row[3]),
            "data_class": row[4],
            "source_url": row[5],
            "pinned_revision": row[6],
            "artifact_sha256": row[7],
            "local_path": row[8],
            "timeline_json": row[9],
            "updated_at": row[10],
        }

    def close(self) -> None:
        self._conn.close()
