"""Workspace-scoped authorized attachment and downloadable artifact store (/core/attachments.py)."""

from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class StoredFileRecord:
    file_id: str
    kind: str  # "attachment" | "artifact"
    workspace_id: str
    owner_id: str
    job_id: Optional[str]
    filename: str
    storage_path: Path
    sha256: str
    size_bytes: int
    created_at: float


class AttachmentStore:
    """SQLite-backed, workspace-isolated store for uploaded attachments and generated artifacts."""

    def __init__(self, db_path: Path, storage_root: Path, max_bytes: int = 25 * 1024 * 1024) -> None:
        self.db_path = db_path
        self.storage_root = storage_root
        self.max_bytes = max_bytes
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stored_files (
                file_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                workspace_id TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                job_id TEXT,
                filename TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def _safe_name(self, name: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
        return clean or "file.bin"

    def _ws_dir(self, workspace_id: str, sub: str) -> Path:
        safe_ws = re.sub(r"[^A-Za-z0-9._-]+", "_", workspace_id)
        d = self.storage_root / safe_ws / sub
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_upload(self, workspace_id: str, owner_id: str, filename: str, content: bytes) -> StoredFileRecord:
        if len(content) > self.max_bytes:
            raise ValueError(f"Upload exceeds max_bytes limit ({self.max_bytes}).")
        fid = f"att_{secrets.token_hex(12)}"
        safe = self._safe_name(filename)
        dst = self._ws_dir(workspace_id, "uploads") / f"{fid}_{safe}"
        dst.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        now = time.time()
        self._conn.execute(
            "INSERT INTO stored_files VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (fid, "attachment", workspace_id, owner_id, None, Path(filename).name, str(dst), digest, len(content), now),
        )
        self._conn.commit()
        return StoredFileRecord(fid, "attachment", workspace_id, owner_id, None, Path(filename).name, dst, digest, len(content), now)

    def register_artifact(
        self, workspace_id: str, owner_id: str, filename: str, content: bytes, job_id: Optional[str] = None
    ) -> StoredFileRecord:
        fid = f"art_{secrets.token_hex(12)}"
        safe = self._safe_name(filename)
        dst = self._ws_dir(workspace_id, "artifacts") / f"{fid}_{safe}"
        dst.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        now = time.time()
        self._conn.execute(
            "INSERT INTO stored_files VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (fid, "artifact", workspace_id, owner_id, job_id, Path(filename).name, str(dst), digest, len(content), now),
        )
        self._conn.commit()
        return StoredFileRecord(fid, "artifact", workspace_id, owner_id, job_id, Path(filename).name, dst, digest, len(content), now)

    def get_authorized(self, file_id: str, workspace_id: str, expected_kind: Optional[str] = None) -> StoredFileRecord:
        row = self._conn.execute(
            "SELECT file_id, kind, workspace_id, owner_id, job_id, filename, storage_path, sha256, size_bytes, created_at "
            "FROM stored_files WHERE file_id = ?",
            (file_id,),
        ).fetchone()
        if not row:
            raise FileNotFoundError(f"File not found: {file_id}")
        rec = StoredFileRecord(row[0], row[1], row[2], row[3], row[4], row[5], Path(row[6]), row[7], int(row[8]), float(row[9]))
        if rec.workspace_id != workspace_id:
            raise PermissionError("Access denied: file belongs to another workspace.")
        if expected_kind and rec.kind != expected_kind:
            raise ValueError(f"Expected {expected_kind}, got {rec.kind}.")
        return rec

    def delete_authorized(self, file_id: str, workspace_id: str) -> bool:
        rec = self.get_authorized(file_id, workspace_id)
        if rec.storage_path.exists():
            rec.storage_path.unlink()
        self._conn.execute("DELETE FROM stored_files WHERE file_id = ?", (file_id,))
        self._conn.commit()
        return True

    def close(self) -> None:
        self._conn.close()
