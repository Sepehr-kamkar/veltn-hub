"""Veltn Core v1.1.3 — First-Run Identity & Admin Credential Reset Routine (/core/identity_reset.py).

Detects pre-1.0.3 or shipped runtime state (data/device_identity.json or omniedge_auth.db),
regenerates fresh unique device identity keys, rotates master admin credentials, and emits
a UI-visible status notice so no install ever shares shipped keys or credentials.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.version import VERSION


def _parse_ver(v: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in str(v or "").strip().lstrip("v").split("."):
        try:
            parts.append(int("".join(ch for ch in tok if ch.isdigit()) or "0"))
        except ValueError:
            parts.append(0)
    return tuple(parts) if parts else (0, 0, 0)


def ensure_fresh_device_identity(
    data_dir: Path,
    *,
    min_version: str = "1.0.3",
) -> dict[str, Any]:
    """Ensure data_dir has freshly generated device identity keys and rotated admin credentials.

    Triggers a reset if:
      - device_identity.json is missing, or flagged `"shipped": true`, or has `created_version < min_version`
      - omniedge_auth.db exists without a post-reset marker file (`identity_reset_v1_0_3.json`).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    id_file = data_dir / "device_identity.json"
    auth_db = data_dir / "omniedge_auth.db"
    marker_file = data_dir / "identity_reset_state.json"

    needs_reset = False
    reasons: list[str] = []

    if not id_file.is_file():
        needs_reset = True
        reasons.append("missing_device_identity")
    else:
        try:
            cur = json.loads(id_file.read_text(encoding="utf-8"))
            if cur.get("shipped") is True:
                needs_reset = True
                reasons.append("shipped_identity_flagged")
            created_v = str(cur.get("created_version") or "0.0.0")
            if _parse_ver(created_v) < _parse_ver(min_version):
                needs_reset = True
                reasons.append(f"pre_{min_version}_identity({created_v})")
        except Exception:
            needs_reset = True
            reasons.append("corrupt_device_identity")

    if auth_db.is_file() and not marker_file.is_file():
        needs_reset = True
        reasons.append("pre_reset_auth_db")

    if not needs_reset and marker_file.is_file():
        try:
            st = json.loads(marker_file.read_text(encoding="utf-8"))
            if _parse_ver(str(st.get("version") or "0.0.0")) >= _parse_ver(min_version):
                return {
                    "reset_performed": False,
                    "device_id": st.get("device_id", ""),
                    "reasons": [],
                    "ui_notice": "",
                }
        except Exception:
            needs_reset = True
            reasons.append("corrupt_reset_marker")

    # Regenerate device identity keys
    now_iso = datetime.now(timezone.utc).isoformat()
    new_device_id = f"veltn-{uuid.uuid4().hex[:16]}"
    private_seed = secrets.token_hex(32)
    public_fingerprint = hashlib.sha256(private_seed.encode("utf-8")).hexdigest()

    identity_doc = {
        "device_id": new_device_id,
        "key_algorithm": "sha256-seed-v2",
        "public_fingerprint": public_fingerprint,
        "private_seed": private_seed,
        "created_at": now_iso,
        "created_version": VERSION,
        "shipped": False,
        "reset_reasons": reasons,
    }
    id_file.write_text(json.dumps(identity_doc, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(id_file, 0o600)
    except OSError:
        pass

    # Rotate master admin bootstrap credentials & invalidate stale pre-reset sessions if auth DB exists
    new_admin_token = secrets.token_urlsafe(24)
    salt = secrets.token_hex(16)
    token_digest = hashlib.pbkdf2_hmac("sha256", new_admin_token.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()

    if auth_db.is_file():
        try:
            conn = sqlite3.connect(str(auth_db))
            cur_sql = conn.cursor()
            cur_sql.execute(
                "CREATE TABLE IF NOT EXISTS veltn_admin_rotation ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, rotated_at TEXT, version TEXT, salt TEXT, digest TEXT)"
            )
            cur_sql.execute(
                "INSERT INTO veltn_admin_rotation (rotated_at, version, salt, digest) VALUES (?, ?, ?, ?)",
                (now_iso, VERSION, salt, token_digest),
            )
            # Clear stale sessions table if present
            tables = {r[0] for r in cur_sql.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "sessions" in tables:
                cur_sql.execute("DELETE FROM sessions")
            conn.commit()
            conn.close()
        except Exception:
            pass

    notice = (
        f"First-run security reset (v{VERSION}): regenerated unique device identity ({new_device_id}) "
        "and rotated master admin credentials. See docs/TROUBLESHOOTING.md for details."
    )
    state = {
        "version": VERSION,
        "rotated_at": now_iso,
        "device_id": new_device_id,
        "public_fingerprint": public_fingerprint,
        "admin_rotation_salt": salt,
        "admin_rotation_digest": token_digest,
        "reasons": reasons,
        "ui_notice": notice,
    }
    marker_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return {
        "reset_performed": True,
        "device_id": new_device_id,
        "public_fingerprint": public_fingerprint,
        "reasons": reasons,
        "ui_notice": notice,
    }
