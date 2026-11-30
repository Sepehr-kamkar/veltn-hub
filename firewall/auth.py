"""Role-Based Access Control (RBAC), atomic first-admin bootstrap, and login throttling (/firewall/auth.py)."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

VALID_ROLES = ("user", "admin", "master_admin")
ROLE_RANK = {"user": 1, "admin": 2, "master_admin": 3}


class RateLimitError(PermissionError):
    """Raised when login attempts exceed the configured threshold."""


@dataclass(frozen=True)
class AuthUser:
    username: str
    role: str
    created_at: float


class AuthManager:
    """Manages users, PBKDF2-HMAC-SHA256 password hashes, roles, throttling, and session tokens."""

    ITERATIONS = 200_000

    def __init__(
        self,
        db_path: Path,
        session_ttl_seconds: int = 43_200,
        max_failed_attempts: int = 5,
        lockout_seconds: int = 60,
    ) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ttl = session_ttl_seconds
        self._max_attempts = max_failed_attempts
        self._lockout = lockout_seconds
        self._failed_logins: dict[str, list[float]] = {}
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=FULL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    role TEXT NOT NULL CHECK(role IN ('user', 'admin', 'master_admin')),
                    salt_hex TEXT NOT NULL,
                    pw_hash_hex TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    FOREIGN KEY(username) REFERENCES users(username) ON DELETE CASCADE
                );
                """
            )
            self._conn.commit()

    @classmethod
    def _hash_password(cls, password: str, salt: bytes) -> str:
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, cls.ITERATIONS)
        return dk.hex()

    def has_master_admin(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM users WHERE role = 'master_admin' LIMIT 1").fetchone()
            return row is not None

    def bootstrap_master_admin(self, username: str, password: str) -> tuple[str, AuthUser]:
        """Atomically create the initial master_admin; rejects concurrent duplicate first-run requests."""
        clean_user = username.strip()
        if not clean_user or len(clean_user) < 3:
            raise ValueError("Username must be at least 3 characters.")
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        salt = secrets.token_bytes(16)
        pw_hash = self._hash_password(password, salt)
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                existing = cur.execute("SELECT 1 FROM users WHERE role = 'master_admin' LIMIT 1").fetchone()
                if existing:
                    self._conn.rollback()
                    raise PermissionError("master_admin already initialized.")
                cur.execute(
                    "INSERT INTO users (username, role, salt_hex, pw_hash_hex, created_at) VALUES (?, 'master_admin', ?, ?, ?)",
                    (clean_user, salt.hex(), pw_hash, now),
                )
                token = secrets.token_urlsafe(32)
                cur.execute(
                    "INSERT INTO sessions (token, username, expires_at) VALUES (?, ?, ?)",
                    (token, clean_user, now + self._ttl),
                )
                self._conn.commit()
                return token, AuthUser(username=clean_user, role="master_admin", created_at=now)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

    def ensure_master_admin_from_env(self) -> None:
        user = os.environ.get("OMNIEDGE_MASTER_USER", "").strip()
        pw = os.environ.get("OMNIEDGE_MASTER_PASS", "")
        if user and pw and not self.has_master_admin():
            try:
                self.bootstrap_master_admin(user, pw)
            except PermissionError:
                pass

    def create_user(self, username: str, password: str, role: str = "user") -> AuthUser:
        clean_user = username.strip()
        if not clean_user or len(clean_user) < 3:
            raise ValueError("Username must be at least 3 characters.")
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {VALID_ROLES}.")

        salt = secrets.token_bytes(16)
        pw_hash = self._hash_password(password, salt)
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO users (username, role, salt_hex, pw_hash_hex, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(username) DO UPDATE SET
                    role = excluded.role,
                    salt_hex = excluded.salt_hex,
                    pw_hash_hex = excluded.pw_hash_hex
                """,
                (clean_user, role, salt.hex(), pw_hash, now),
            )
            self._conn.commit()
        return AuthUser(username=clean_user, role=role, created_at=now)

    def delete_user(self, username: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT role FROM users WHERE username = ?", (username,)).fetchone()
            if not row:
                return False
            if row["role"] == "master_admin":
                cnt = self._conn.execute("SELECT COUNT(*) AS c FROM users WHERE role = 'master_admin'").fetchone()["c"]
                if int(cnt) <= 1:
                    raise PermissionError("Cannot delete the last master_admin account.")
            self._conn.execute("DELETE FROM sessions WHERE username = ?", (username,))
            self._conn.execute("DELETE FROM users WHERE username = ?", (username,))
            self._conn.commit()
            return True

    def list_users(self) -> list[AuthUser]:
        with self._lock:
            rows = self._conn.execute("SELECT username, role, created_at FROM users ORDER BY created_at ASC").fetchall()
            return [AuthUser(str(r["username"]), str(r["role"]), float(r["created_at"])) for r in rows]

    def login(self, username: str, password: str) -> tuple[str, AuthUser] | None:
        clean = username.strip()
        now = time.time()
        with self._lock:
            recent = [ts for ts in self._failed_logins.get(clean, []) if now - ts < self._lockout]
            if len(recent) >= self._max_attempts:
                self._failed_logins[clean] = recent
                raise RateLimitError("Too many failed login attempts. Try again later.")

            row = self._conn.execute(
                "SELECT username, role, salt_hex, pw_hash_hex, created_at FROM users WHERE username = ?",
                (clean,),
            ).fetchone()
            if not row:
                recent.append(now)
                self._failed_logins[clean] = recent
                return None
            salt = bytes.fromhex(str(row["salt_hex"]))
            expected = str(row["pw_hash_hex"])
            candidate = self._hash_password(password, salt)
            if not hmac.compare_digest(expected, candidate):
                recent.append(now)
                self._failed_logins[clean] = recent
                return None

            self._failed_logins.pop(clean, None)
            token = secrets.token_urlsafe(32)
            expires = now + self._ttl
            self._conn.execute(
                "INSERT INTO sessions (token, username, expires_at) VALUES (?, ?, ?)",
                (token, str(row["username"]), expires),
            )
            self._conn.commit()
            return token, AuthUser(str(row["username"]), str(row["role"]), float(row["created_at"]))

    def authenticate_token(self, token: str) -> Optional[AuthUser]:
        if not token:
            return None
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT u.username, u.role, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.username = s.username
                WHERE s.token = ?
                """,
                (token.strip(),),
            ).fetchone()
            if not row:
                return None
            if float(row["expires_at"]) < now:
                self._conn.execute("DELETE FROM sessions WHERE token = ?", (token.strip(),))
                self._conn.commit()
                return None
            return AuthUser(str(row["username"]), str(row["role"]), float(row["created_at"]))

    def logout(self, token: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE token = ?", (token.strip(),))
            self._conn.commit()

    @staticmethod
    def has_min_role(user: AuthUser, min_role: str) -> bool:
        return ROLE_RANK.get(user.role, 0) >= ROLE_RANK.get(min_role, 99)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
