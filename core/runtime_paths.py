"""Deterministic runtime paths, package-resource policy loading, and data-dir initialization (/core/runtime_paths.py)."""

from __future__ import annotations

import importlib.resources
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from core.policy import DeploymentPolicy


@dataclass(frozen=True)
class RuntimePaths:
    data_dir: Path
    policy_path: Path
    db_path: Path
    audit_log_path: Path
    policy: DeploymentPolicy
    policy_source: str


def resolve_data_dir(cli_data_dir: Optional[str] = None) -> Path:
    if cli_data_dir:
        return Path(cli_data_dir).expanduser().resolve()
    env_dir = (os.environ.get("VELTN_DATA_DIR", "").strip() or os.environ.get("OMNIEDGE_DATA_DIR", "").strip())
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    local_repo_policy = Path.cwd() / "deployment_policy.json"
    if local_repo_policy.exists():
        return (Path.cwd() / "data").resolve()
    return (Path.home() / ".omniedge_nexus").resolve()


def _read_packaged_default_policy_text() -> str:
    return importlib.resources.files("core").joinpath("default_policy.json").read_text(encoding="utf-8")


def initialize_runtime(
    cli_data_dir: Optional[str] = None,
    cli_policy_path: Optional[str] = None,
) -> RuntimePaths:
    """Resolve writable data dir and load deployment policy with strict precedence."""
    data_dir = resolve_data_dir(cli_data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    user_policy_path = data_dir / "deployment_policy.json"

    # Precedence: 1. CLI --policy -> 2. Env OMNIEDGE_POLICY_PATH -> 3. CWD deployment_policy.json -> 4. data_dir/deployment_policy.json -> 5. packaged default
    explicit_path = cli_policy_path or os.environ.get("OMNIEDGE_POLICY_PATH", "").strip()
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Explicit policy file not found: {p}")
        try:
            policy = DeploymentPolicy.from_json_file(p)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid policy configuration in {p}: {exc}") from exc
        return RuntimePaths(
            data_dir=data_dir,
            policy_path=p,
            db_path=data_dir / "omniedge_memory.db",
            audit_log_path=data_dir / "supervisor_audit.jsonl",
            policy=policy,
            policy_source=f"explicit:{p}",
        )

    cwd_policy = Path.cwd() / "deployment_policy.json"
    if cwd_policy.exists():
        policy = DeploymentPolicy.from_json_file(cwd_policy)
        return RuntimePaths(
            data_dir=data_dir,
            policy_path=cwd_policy,
            db_path=data_dir / "omniedge_memory.db",
            audit_log_path=data_dir / "supervisor_audit.jsonl",
            policy=policy,
            policy_source=f"cwd:{cwd_policy}",
        )

    if not user_policy_path.exists():
        # Idempotent atomic write of packaged default policy into writable user data_dir
        tmp_path = data_dir / f".deployment_policy.{os.getpid()}.tmp"
        tmp_path.write_text(_read_packaged_default_policy_text(), encoding="utf-8")
        os.replace(tmp_path, user_policy_path)
        # Update workspace_root to data_dir
        raw = json.loads(user_policy_path.read_text(encoding="utf-8"))
        raw["workspace_root"] = str(data_dir)
        tmp_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, user_policy_path)

    policy = DeploymentPolicy.from_json_file(user_policy_path)
    return RuntimePaths(
        data_dir=data_dir,
        policy_path=user_policy_path,
        db_path=data_dir / "omniedge_memory.db",
        audit_log_path=data_dir / "supervisor_audit.jsonl",
        policy=policy,
        policy_source=f"data_dir:{user_policy_path}",
    )


def resolve_per_user_locations(
    cli_data_dir: Optional[str] = None,
    platform_name: Optional[str] = None,
) -> dict[str, Path]:
    """Return per-user application, data, workspace, model, log, and setup-state locations (Windows & POSIX)."""
    plat = platform_name or os.name
    if cli_data_dir:
        base_data = Path(cli_data_dir).expanduser().resolve()
        return {
            "app_dir": base_data / "app",
            "data_dir": base_data,
            "workspaces_dir": base_data / "workspaces",
            "models_dir": base_data / "models",
            "logs_dir": base_data / "logs",
            "setup_state_path": base_data / "setup_state.json",
        }
    if plat == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "OmniEdge-Nexus"
        docs = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Documents" / "OmniEdge-Nexus" / "Workspaces"
        return {
            "app_dir": local_app / "App",
            "data_dir": local_app / "Data",
            "workspaces_dir": docs,
            "models_dir": local_app / "Models",
            "logs_dir": local_app / "Logs",
            "setup_state_path": local_app / "Data" / "setup_state.json",
        }
    base_data = resolve_data_dir(cli_data_dir)
    return {
        "app_dir": base_data / "app",
        "data_dir": base_data,
        "workspaces_dir": base_data / "workspaces",
        "models_dir": base_data / "models",
        "logs_dir": base_data / "logs",
        "setup_state_path": base_data / "setup_state.json",
    }
