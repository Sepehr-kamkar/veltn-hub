"""Veltn Core v1.0.1 — Persistent SQLite Registry & Package Storage for Enterprise Agent Ecosystem (/core/agent_ecosystem/registry.py)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional


class AgentEcosystemRegistry:
    """SQLite-backed source of truth for installed agents, skills, workflows, per-user states, versions, executions, and security audits."""

    STORAGE_SUBDIRS = (
        "registry",
        "agents",
        "skills",
        "workflows",
        "packages",
        "cache",
        "logs",
        "quarantine",
        "environments",
    )

    def __init__(self, data_dir: Path) -> None:
        self.root_dir = (Path(data_dir).expanduser().resolve() / "agent_ecosystem")
        for sub in self.STORAGE_SUBDIRS:
            (self.root_dir / sub).mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "registry" / "ecosystem.db"
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ecosystem_schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                INSERT OR IGNORE INTO ecosystem_schema_meta (key, value) VALUES ('schema_version', '1');

                CREATE TABLE IF NOT EXISTS ecosystem_packages (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    version TEXT NOT NULL DEFAULT '1.0.1',
                    author TEXT NOT NULL DEFAULT 'Unknown',
                    license TEXT NOT NULL DEFAULT 'Unspecified',
                    package_type TEXT NOT NULL,
                    standards_json TEXT NOT NULL DEFAULT '[]',
                    categories_json TEXT NOT NULL DEFAULT '["Custom"]',
                    source_type TEXT NOT NULL DEFAULT 'zip',
                    repo_url TEXT NOT NULL DEFAULT '',
                    branch TEXT NOT NULL DEFAULT '',
                    subdir TEXT NOT NULL DEFAULT '',
                    commit_hash TEXT NOT NULL DEFAULT '',
                    installed_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    dependencies_json TEXT NOT NULL DEFAULT '{}',
                    capabilities_json TEXT NOT NULL DEFAULT '[]',
                    supported_models_json TEXT NOT NULL DEFAULT '[]',
                    permissions_json TEXT NOT NULL DEFAULT '[]',
                    execution_config_json TEXT NOT NULL DEFAULT '{}',
                    global_enabled INTEGER NOT NULL DEFAULT 1,
                    health_status TEXT NOT NULL DEFAULT 'healthy',
                    integrity_sha256 TEXT NOT NULL DEFAULT '',
                    install_path TEXT NOT NULL DEFAULT '',
                    archive_path TEXT NOT NULL DEFAULT '',
                    security_report_json TEXT NOT NULL DEFAULT '{}',
                    changelog TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS ecosystem_user_states (
                    package_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL DEFAULT 'default',
                    project_id TEXT NOT NULL DEFAULT 'default',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    user_config_json TEXT NOT NULL DEFAULT '{}',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (package_id, user_id, workspace_id, project_id),
                    FOREIGN KEY (package_id) REFERENCES ecosystem_packages(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS ecosystem_agent_skills (
                    agent_id TEXT NOT NULL,
                    skill_id TEXT NOT NULL,
                    assigned_at REAL NOT NULL,
                    PRIMARY KEY (agent_id, skill_id),
                    FOREIGN KEY (agent_id) REFERENCES ecosystem_packages(id) ON DELETE CASCADE,
                    FOREIGN KEY (skill_id) REFERENCES ecosystem_packages(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS ecosystem_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    package_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    commit_hash TEXT NOT NULL DEFAULT '',
                    backup_path TEXT NOT NULL,
                    integrity_sha256 TEXT NOT NULL DEFAULT '',
                    changelog TEXT NOT NULL DEFAULT '',
                    recorded_at REAL NOT NULL,
                    FOREIGN KEY (package_id) REFERENCES ecosystem_packages(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS ecosystem_executions (
                    execution_id TEXT PRIMARY KEY,
                    package_id TEXT NOT NULL,
                    workflow_id TEXT NOT NULL DEFAULT '',
                    user_id TEXT NOT NULL DEFAULT 'admin',
                    workspace_id TEXT NOT NULL DEFAULT 'default',
                    model_policy TEXT NOT NULL DEFAULT 'auto',
                    model_used TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'completed',
                    started_at REAL NOT NULL,
                    finished_at REAL NOT NULL,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    result_summary TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    artifacts_json TEXT NOT NULL DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS ecosystem_security_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    package_id TEXT NOT NULL DEFAULT '',
                    severity TEXT NOT NULL DEFAULT 'info',
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )

    @staticmethod
    def _row_to_pkg(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "version": row["version"],
            "author": row["author"],
            "license": row["license"],
            "package_type": row["package_type"],
            "standards": json.loads(row["standards_json"] or "[]"),
            "categories": json.loads(row["categories_json"] or '["Custom"]'),
            "source_type": row["source_type"],
            "repo_url": row["repo_url"],
            "branch": row["branch"],
            "subdir": row["subdir"],
            "commit_hash": row["commit_hash"],
            "installed_at": row["installed_at"],
            "updated_at": row["updated_at"],
            "dependencies": json.loads(row["dependencies_json"] or "{}"),
            "capabilities": json.loads(row["capabilities_json"] or "[]"),
            "supported_models": json.loads(row["supported_models_json"] or "[]"),
            "permissions": json.loads(row["permissions_json"] or "[]"),
            "execution_config": json.loads(row["execution_config_json"] or "{}"),
            "global_enabled": bool(row["global_enabled"]),
            "health_status": row["health_status"],
            "integrity_sha256": row["integrity_sha256"],
            "install_path": row["install_path"],
            "archive_path": row["archive_path"],
            "security_report": json.loads(row["security_report_json"] or "{}"),
            "changelog": row["changelog"],
        }

    def upsert_package(self, pkg: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ecosystem_packages (
                    id, name, description, version, author, license, package_type,
                    standards_json, categories_json, source_type, repo_url, branch, subdir,
                    commit_hash, installed_at, updated_at, dependencies_json, capabilities_json,
                    supported_models_json, permissions_json, execution_config_json,
                    global_enabled, health_status, integrity_sha256, install_path, archive_path,
                    security_report_json, changelog
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    description=excluded.description,
                    version=excluded.version,
                    author=excluded.author,
                    license=excluded.license,
                    package_type=excluded.package_type,
                    standards_json=excluded.standards_json,
                    categories_json=excluded.categories_json,
                    repo_url=excluded.repo_url,
                    branch=excluded.branch,
                    subdir=excluded.subdir,
                    commit_hash=excluded.commit_hash,
                    updated_at=excluded.updated_at,
                    dependencies_json=excluded.dependencies_json,
                    capabilities_json=excluded.capabilities_json,
                    supported_models_json=excluded.supported_models_json,
                    permissions_json=excluded.permissions_json,
                    execution_config_json=excluded.execution_config_json,
                    health_status=excluded.health_status,
                    integrity_sha256=excluded.integrity_sha256,
                    install_path=excluded.install_path,
                    archive_path=excluded.archive_path,
                    security_report_json=excluded.security_report_json,
                    changelog=excluded.changelog
                """,
                (
                    pkg["id"],
                    pkg["name"],
                    pkg.get("description", ""),
                    pkg.get("version", "1.0.1"),
                    pkg.get("author", "Unknown"),
                    pkg.get("license", "Unspecified"),
                    pkg.get("package_type", "agent"),
                    json.dumps(pkg.get("standards", []), ensure_ascii=False),
                    json.dumps(pkg.get("categories", ["Custom"]), ensure_ascii=False),
                    pkg.get("source_type", "zip"),
                    pkg.get("repo_url", ""),
                    pkg.get("branch", ""),
                    pkg.get("subdir", ""),
                    pkg.get("commit_hash", ""),
                    float(pkg.get("installed_at") or now),
                    now,
                    json.dumps(pkg.get("dependencies", {}), ensure_ascii=False),
                    json.dumps(pkg.get("capabilities", []), ensure_ascii=False),
                    json.dumps(pkg.get("supported_models", []), ensure_ascii=False),
                    json.dumps(pkg.get("permissions", []), ensure_ascii=False),
                    json.dumps(pkg.get("execution_config", {}), ensure_ascii=False),
                    1 if pkg.get("global_enabled", True) else 0,
                    pkg.get("health_status", "healthy"),
                    pkg.get("integrity_sha256", ""),
                    pkg.get("install_path", ""),
                    pkg.get("archive_path", ""),
                    json.dumps(pkg.get("security_report", {}), ensure_ascii=False),
                    pkg.get("changelog", ""),
                ),
            )
        return self.get_package(pkg["id"]) or pkg

    def get_package(self, package_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM ecosystem_packages WHERE id = ?", (package_id,)).fetchone()
            return self._row_to_pkg(row) if row else None

    def find_duplicate(self, *, name: str = "", repo_url: str = "", integrity_sha256: str = "") -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if integrity_sha256:
                row = conn.execute("SELECT * FROM ecosystem_packages WHERE integrity_sha256 = ?", (integrity_sha256,)).fetchone()
                if row:
                    return self._row_to_pkg(row)
            if repo_url:
                row = conn.execute("SELECT * FROM ecosystem_packages WHERE lower(repo_url) = lower(?)", (repo_url,)).fetchone()
                if row:
                    return self._row_to_pkg(row)
            if name:
                row = conn.execute("SELECT * FROM ecosystem_packages WHERE lower(name) = lower(?)", (name,)).fetchone()
                if row:
                    return self._row_to_pkg(row)
        return None

    def list_packages(
        self,
        *,
        package_type: str = "",
        category: str = "",
        search: str = "",
        user_id: str = "",
        workspace_id: str = "default",
        project_id: str = "default",
        sort_by: str = "updated_at",
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM ecosystem_packages").fetchall()
            pkgs = [self._row_to_pkg(r) for r in rows]
            for p in pkgs:
                p["assigned_skills"] = self.list_agent_skills(p["id"])
                p["effective_enabled"] = self.is_enabled_for_user(
                    p["id"], user_id=user_id, workspace_id=workspace_id, project_id=project_id
                )
                last_ex = conn.execute(
                    "SELECT started_at, status, model_used FROM ecosystem_executions WHERE package_id = ? ORDER BY started_at DESC LIMIT 1",
                    (p["id"],),
                ).fetchone()
                p["last_execution"] = dict(last_ex) if last_ex else None

        if package_type:
            pkgs = [p for p in pkgs if p["package_type"] == package_type]
        if category:
            pkgs = [p for p in pkgs if category in p["categories"]]
        if search:
            q = search.strip().lower()
            pkgs = [
                p for p in pkgs
                if q in p["name"].lower() or q in p["description"].lower() or any(q in c.lower() for c in p["categories"])
            ]

        if sort_by == "name":
            pkgs.sort(key=lambda x: x["name"].lower())
        elif sort_by == "installed_at":
            pkgs.sort(key=lambda x: -float(x["installed_at"]))
        else:
            pkgs.sort(key=lambda x: -float(x["updated_at"]))
        return pkgs

    def set_global_enabled(self, package_id: str, enabled: bool) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE ecosystem_packages SET global_enabled = ?, updated_at = ? WHERE id = ?",
                (1 if enabled else 0, time.time(), package_id),
            )
            return cur.rowcount > 0

    def set_user_state(
        self,
        package_id: str,
        user_id: str,
        *,
        enabled: Optional[bool] = None,
        workspace_id: str = "default",
        project_id: str = "default",
        user_config: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT enabled, user_config_json FROM ecosystem_user_states WHERE package_id=? AND user_id=? AND workspace_id=? AND project_id=?",
                (package_id, user_id, workspace_id, project_id),
            ).fetchone()
            cur_enabled = bool(existing["enabled"]) if existing else self.is_enabled_for_user(package_id)
            cur_cfg = json.loads(existing["user_config_json"]) if existing else {}
            new_enabled = cur_enabled if enabled is None else bool(enabled)
            if user_config is not None:
                cur_cfg.update(user_config)
            conn.execute(
                """
                INSERT INTO ecosystem_user_states (package_id, user_id, workspace_id, project_id, enabled, user_config_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(package_id, user_id, workspace_id, project_id) DO UPDATE SET
                    enabled=excluded.enabled,
                    user_config_json=excluded.user_config_json,
                    updated_at=excluded.updated_at
                """,
                (package_id, user_id, workspace_id, project_id, 1 if new_enabled else 0, json.dumps(cur_cfg, ensure_ascii=False), now),
            )
        return {"package_id": package_id, "user_id": user_id, "workspace_id": workspace_id, "project_id": project_id, "enabled": new_enabled, "user_config": cur_cfg}

    def is_enabled_for_user(
        self,
        package_id: str,
        *,
        user_id: str = "",
        workspace_id: str = "default",
        project_id: str = "default",
    ) -> bool:
        with self._lock, self._connect() as conn:
            if user_id:
                row = conn.execute(
                    "SELECT enabled FROM ecosystem_user_states WHERE package_id=? AND user_id=? AND workspace_id=? AND project_id=?",
                    (package_id, user_id, workspace_id, project_id),
                ).fetchone()
                if row is not None:
                    return bool(row["enabled"])
            pkg_row = conn.execute("SELECT global_enabled FROM ecosystem_packages WHERE id=?", (package_id,)).fetchone()
            return bool(pkg_row["global_enabled"]) if pkg_row else False

    def assign_skill(self, agent_id: str, skill_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO ecosystem_agent_skills (agent_id, skill_id, assigned_at) VALUES (?, ?, ?)",
                (agent_id, skill_id, time.time()),
            )

    def unassign_skill(self, agent_id: str, skill_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM ecosystem_agent_skills WHERE agent_id=? AND skill_id=?", (agent_id, skill_id))

    def list_agent_skills(self, agent_id: str) -> list[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT skill_id FROM ecosystem_agent_skills WHERE agent_id=? ORDER BY assigned_at", (agent_id,)).fetchall()
            return [r["skill_id"] for r in rows]

    def record_version_backup(self, package_id: str, version: str, commit_hash: str, backup_path: str, integrity_sha256: str, changelog: str = "") -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO ecosystem_versions (package_id, version, commit_hash, backup_path, integrity_sha256, changelog, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (package_id, version, commit_hash, backup_path, integrity_sha256, changelog, time.time()),
            )

    def list_versions(self, package_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM ecosystem_versions WHERE package_id=? ORDER BY id DESC", (package_id,)).fetchall()
            return [dict(r) for r in rows]

    def record_execution(self, entry: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ecosystem_executions (
                    execution_id, package_id, workflow_id, user_id, workspace_id,
                    model_policy, model_used, status, started_at, finished_at,
                    duration_ms, result_summary, error, artifacts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry["execution_id"],
                    entry["package_id"],
                    entry.get("workflow_id", ""),
                    entry.get("user_id", "admin"),
                    entry.get("workspace_id", "default"),
                    entry.get("model_policy", "auto"),
                    entry.get("model_used", ""),
                    entry.get("status", "completed"),
                    float(entry.get("started_at", time.time())),
                    float(entry.get("finished_at", time.time())),
                    float(entry.get("duration_ms", 0.0)),
                    str(entry.get("result_summary", ""))[:2000],
                    str(entry.get("error", ""))[:1000],
                    json.dumps(entry.get("artifacts", []), ensure_ascii=False),
                ),
            )

    def list_executions(self, *, package_id: str = "", limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if package_id:
                rows = conn.execute(
                    "SELECT * FROM ecosystem_executions WHERE package_id=? ORDER BY started_at DESC LIMIT ?",
                    (package_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ecosystem_executions ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["artifacts"] = json.loads(d.pop("artifacts_json", "[]") or "[]")
                out.append(d)
            return out

    def record_audit(self, actor: str, action: str, *, package_id: str = "", severity: str = "info", details: Optional[dict[str, Any]] = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO ecosystem_security_audit (ts, actor, action, package_id, severity, details_json) VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), actor, action, package_id, severity, json.dumps(details or {}, ensure_ascii=False)),
            )

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM ecosystem_security_audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
                out.append(d)
            return out

    def delete_package(self, package_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM ecosystem_packages WHERE id=?", (package_id,))
            return cur.rowcount > 0
