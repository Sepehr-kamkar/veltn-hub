"""Veltn Sentinel — Native Dual-Graph, Egress/Argv Guard & Evidence-Backed Audit Engine (/core/veltn_sentinel.py).

Zero-Docker, zero-PostgreSQL modular defensive security & execution-graph engine for Veltn-Core v1.1.3:
  1. Modular Enable/Disable Switch (persisted in SQLite; zero overhead when disabled)
  2. SQLite Dual-Graph Engine:
     - AssetGraph (shared across tasks: host -> endpoint -> local_repo) + Asset Coverage metrics
     - ExplorationGraph (per-task: goal -> intent -> fact -> finding, linked via exploration_anchors)
  3. Veltn Egress, Argv, Rate/Noise Governor & Human-in-the-Loop Approval Queue:
     - Scope allowlist, SSRF / cloud-metadata / private-IP blocking (with explicit local opt-in)
     - Argv-prefix command allowlist & shell-injection rejection
     - Target noise governor (requests-per-minute cap) & lease heartbeat TTL
     - Human-in-the-loop approval requests before sensitive actions
  4. Multi-LLM Worker Rotation & Authorized Defensive Audit Runner:
     - Round-robin LLM profile rotation for worker tasks
     - Defensive HTTP/API security posture audit (headers, CORS, TLS) + local hygiene scan
     - C/ASM RTK log compression on bulky tool outputs + Markdown audit report export
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from core.version import VERSION


# ---------------------------------------------------------------------------
# 1. Veltn Egress, Argv, Rate/Noise Governor & Lease Guard
# ---------------------------------------------------------------------------

_DEFAULT_ALLOWED_ARGV_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("python", "-m", "unittest"),
    ("python3", "-m", "unittest"),
    ("pytest",),
    ("curl", "-I"),
    ("curl", "-sS", "-I"),
    ("git", "status"),
    ("git", "diff"),
)

_SHELL_META_RE = re.compile(r"[;&|`$<>]|\$\(|\r|\n")

_PRIVATE_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    reason: str
    normalized_target: str = ""


class VeltnEgressArgvGuard:
    """Enforces scope allowlists, SSRF/private-IP blocking, argv-prefix rules, rate governor, and lease TTLs."""

    def __init__(
        self,
        *,
        allowed_hosts: Optional[list[str]] = None,
        allow_loopback_for_local_tests: bool = False,
        allowed_argv_prefixes: tuple[tuple[str, ...], ...] = _DEFAULT_ALLOWED_ARGV_PREFIXES,
        noise_rpm_limit: int = 60,
    ) -> None:
        self._lock = threading.RLock()
        self.allowed_hosts: set[str] = {h.strip().lower() for h in (allowed_hosts or []) if h.strip()}
        self.allow_loopback_for_local_tests = bool(allow_loopback_for_local_tests)
        self.allowed_argv_prefixes = allowed_argv_prefixes
        self.noise_rpm_limit = max(1, int(noise_rpm_limit))
        self._leases: dict[str, dict[str, Any]] = {}
        self._host_hits: dict[str, list[float]] = {}

    def set_scope(
        self,
        hosts: list[str],
        *,
        allow_loopback: Optional[bool] = None,
        noise_rpm_limit: Optional[int] = None,
    ) -> list[str]:
        normed: set[str] = set()
        for raw_h in hosts:
            s = str(raw_h).strip().lower()
            if not s:
                continue
            if "://" in s:
                parsed_h = urllib.parse.urlparse(s).hostname
                if parsed_h:
                    s = parsed_h.strip().lower()
            else:
                s = s.split("/")[0].split(":")[0].strip()
            if s:
                normed.add(s)
        with self._lock:
            self.allowed_hosts = normed
            if allow_loopback is not None:
                self.allow_loopback_for_local_tests = bool(allow_loopback)
            if noise_rpm_limit is not None:
                self.noise_rpm_limit = max(1, int(noise_rpm_limit))
            return sorted(self.allowed_hosts)

    def check_noise_budget(self, host: str) -> GuardVerdict:
        now = time.time()
        with self._lock:
            hist = [t for t in self._host_hits.get(host, []) if now - t < 60.0]
            if len(hist) >= self.noise_rpm_limit:
                self._host_hits[host] = hist
                return GuardVerdict(False, f"Noise governor: exceeded {self.noise_rpm_limit} req/min for '{host}'.")
            hist.append(now)
            self._host_hits[host] = hist
        return GuardVerdict(True, "Within noise budget.")

    @staticmethod
    def _is_private_ip(ip_str: str) -> bool:
        try:
            addr = ipaddress.ip_address(ip_str)
            return any(addr in net for net in _PRIVATE_NETS) or addr.is_private or addr.is_link_local or addr.is_reserved
        except ValueError:
            return False

    def check_url(self, url: str) -> GuardVerdict:
        raw = (url or "").strip()
        if not raw:
            return GuardVerdict(False, "Empty URL.")
        try:
            parsed = urllib.parse.urlparse(raw)
        except Exception as exc:
            return GuardVerdict(False, f"Invalid URL: {exc}")
        if parsed.scheme.lower() not in ("http", "https"):
            return GuardVerdict(False, f"Blocked URL scheme '{parsed.scheme}' (only http/https allowed).")
        host = (parsed.hostname or "").strip().lower()
        if not host:
            return GuardVerdict(False, "URL missing hostname.")

        with self._lock:
            if not self.allowed_hosts:
                return GuardVerdict(False, "Scope lock: no authorized hosts configured in Sentinel scope.")
            in_scope = any(host == a or host.endswith("." + a) for a in self.allowed_hosts)
            if not in_scope:
                return GuardVerdict(False, f"Out of scope: '{host}' is not in authorized Sentinel scope.")
            allow_local = self.allow_loopback_for_local_tests

        is_loopback_name = host in ("localhost", "127.0.0.1", "::1")
        if self._is_private_ip(host) or is_loopback_name:
            if not (allow_local and is_loopback_name and host in self.allowed_hosts):
                return GuardVerdict(False, f"Blocked private/metadata IP or loopback target '{host}'.")

        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            for info in infos:
                ip_resolved = str(info[4][0])
                if self._is_private_ip(ip_resolved):
                    if not (allow_local and ipaddress.ip_address(ip_resolved).is_loopback and host in self.allowed_hosts):
                        return GuardVerdict(False, f"SSRF guard blocked resolved private IP {ip_resolved} for '{host}'.")
        except OSError:
            pass

        port_part = f":{parsed.port}" if parsed.port else ""
        norm = f"{parsed.scheme.lower()}://{host}{port_part}{parsed.path or '/'}"
        return GuardVerdict(True, "Authorized target in scope.", normalized_target=norm)

    def check_argv(self, argv: list[str]) -> GuardVerdict:
        if not argv:
            return GuardVerdict(False, "Empty argv.")
        for tok in argv:
            if _SHELL_META_RE.search(str(tok)):
                return GuardVerdict(False, f"Blocked shell metacharacters in argument: {tok!r}")
        head_name = Path(argv[0]).name.lower()
        norm_argv = [head_name] + [str(a) for a in argv[1:]]
        for prefix in self.allowed_argv_prefixes:
            if len(norm_argv) >= len(prefix) and tuple(norm_argv[: len(prefix)]) == prefix:
                return GuardVerdict(True, f"Argv matches allowlisted prefix {' '.join(prefix)}.", normalized_target=" ".join(norm_argv))
        return GuardVerdict(False, f"Argv prefix '{norm_argv[0]}' is not allowlisted by Sentinel Argv Guard.")

    def issue_lease(self, task_id: str, ttl_seconds: float = 120.0) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            rec = {"task_id": task_id, "issued_at": now, "expires_at": now + max(5.0, ttl_seconds), "revoked": False}
            self._leases[task_id] = rec
            return dict(rec)

    def heartbeat_lease(self, task_id: str, extend_seconds: float = 120.0) -> bool:
        with self._lock:
            rec = self._leases.get(task_id)
            if not rec or rec["revoked"] or time.time() > rec["expires_at"]:
                return False
            rec["expires_at"] = time.time() + max(5.0, extend_seconds)
            return True

    def is_lease_active(self, task_id: str) -> bool:
        with self._lock:
            rec = self._leases.get(task_id)
            return bool(rec and not rec["revoked"] and time.time() <= rec["expires_at"])

    def revoke_lease(self, task_id: str) -> None:
        with self._lock:
            if task_id in self._leases:
                self._leases[task_id]["revoked"] = True


# ---------------------------------------------------------------------------
# 2. SQLite Dual-Graph Engine (AssetGraph + ExplorationGraph + Anchors + Meta)
# ---------------------------------------------------------------------------

class VeltnDualGraph:
    """Persistent SQLite dual-graph linking shared assets to per-task exploration & evidence nodes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sentinel_meta (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS asset_nodes (
                    asset_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    key_norm TEXT UNIQUE NOT NULL,
                    label TEXT NOT NULL,
                    parent_id TEXT,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exploration_nodes (
                    node_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    severity TEXT NOT NULL DEFAULT 'info',
                    evidence_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exploration_edges (
                    edge_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    src_node_id TEXT NOT NULL,
                    dst_node_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exploration_anchors (
                    node_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    PRIMARY KEY (node_id, asset_id)
                );
                CREATE TABLE IF NOT EXISTS approval_requests (
                    req_id TEXT PRIMARY KEY,
                    action TEXT NOT NULL,
                    target TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at REAL NOT NULL,
                    decided_at REAL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def get_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute("SELECT v FROM sentinel_meta WHERE k = ?", (key,)).fetchone()
            return str(row["v"]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sentinel_meta (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                (key, value),
            )
            self._conn.commit()

    @staticmethod
    def _asset_id_for(kind: str, key_norm: str) -> str:
        return "ast_" + hashlib.sha256(f"{kind}:{key_norm}".encode("utf-8")).hexdigest()[:16]

    def upsert_asset(
        self,
        kind: str,
        key: str,
        label: str,
        *,
        parent_id: Optional[str] = None,
        meta: Optional[dict[str, Any]] = None,
    ) -> str:
        key_norm = key.strip().lower()
        aid = self._asset_id_for(kind, key_norm)
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO asset_nodes (asset_id, kind, key_norm, label, parent_id, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key_norm) DO UPDATE SET
                    label = excluded.label,
                    parent_id = COALESCE(excluded.parent_id, asset_nodes.parent_id),
                    meta_json = excluded.meta_json
                """,
                (aid, kind, key_norm, label, parent_id, json.dumps(meta or {}), now),
            )
            row = self._conn.execute("SELECT asset_id FROM asset_nodes WHERE key_norm = ?", (key_norm,)).fetchone()
            self._conn.commit()
            return str(row["asset_id"]) if row else aid

    def add_exploration_node(
        self,
        task_id: str,
        kind: str,
        title: str,
        *,
        status: str = "open",
        severity: str = "info",
        evidence: Optional[dict[str, Any]] = None,
        anchor_asset_ids: Optional[list[str]] = None,
    ) -> str:
        nid = "exp_" + hashlib.sha256(f"{task_id}:{kind}:{title}:{time.time_ns()}".encode("utf-8")).hexdigest()[:16]
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO exploration_nodes (node_id, task_id, kind, title, status, severity, evidence_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (nid, task_id, kind, title, status, severity, json.dumps(evidence or {}), now),
            )
            for aid in (anchor_asset_ids or []):
                self._conn.execute(
                    "INSERT OR IGNORE INTO exploration_anchors (node_id, asset_id) VALUES (?, ?)",
                    (nid, aid),
                )
            self._conn.commit()
        return nid

    def add_edge(self, task_id: str, src_node_id: str, dst_node_id: str, relation: str) -> str:
        eid = "edg_" + hashlib.sha256(f"{task_id}:{src_node_id}:{dst_node_id}:{relation}".encode("utf-8")).hexdigest()[:16]
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO exploration_edges (edge_id, task_id, src_node_id, dst_node_id, relation, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (eid, task_id, src_node_id, dst_node_id, relation, time.time()),
            )
            self._conn.commit()
        return eid

    def coverage_stats(self) -> dict[str, Any]:
        with self._lock:
            total_assets = int(self._conn.execute("SELECT COUNT(*) FROM asset_nodes").fetchone()[0])
            covered_assets = int(self._conn.execute("SELECT COUNT(DISTINCT asset_id) FROM exploration_anchors").fetchone()[0])
            sev_rows = self._conn.execute(
                "SELECT severity, COUNT(*) AS cnt FROM exploration_nodes WHERE kind = 'finding' GROUP BY severity"
            ).fetchall()
        sev_map = {str(r["severity"]): int(r["cnt"]) for r in sev_rows}
        pct = round((covered_assets / total_assets) * 100.0, 1) if total_assets > 0 else 0.0
        return {
            "total_assets": total_assets,
            "covered_assets": covered_assets,
            "coverage_pct": pct,
            "findings_by_severity": sev_map,
        }

    def snapshot(self, task_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            assets = [dict(r) for r in self._conn.execute("SELECT * FROM asset_nodes ORDER BY created_at DESC").fetchall()]
            if task_id:
                nodes = [
                    dict(r)
                    for r in self._conn.execute(
                        "SELECT * FROM exploration_nodes WHERE task_id = ? ORDER BY created_at ASC", (task_id,)
                    ).fetchall()
                ]
                edges = [
                    dict(r)
                    for r in self._conn.execute(
                        "SELECT * FROM exploration_edges WHERE task_id = ? ORDER BY created_at ASC", (task_id,)
                    ).fetchall()
                ]
            else:
                nodes = [dict(r) for r in self._conn.execute("SELECT * FROM exploration_nodes ORDER BY created_at DESC LIMIT 200").fetchall()]
                edges = [dict(r) for r in self._conn.execute("SELECT * FROM exploration_edges ORDER BY created_at DESC LIMIT 200").fetchall()]
            anchors = [dict(r) for r in self._conn.execute("SELECT * FROM exploration_anchors").fetchall()]
        return {
            "assets": assets,
            "exploration_nodes": nodes,
            "exploration_edges": edges,
            "anchors": anchors,
            "coverage": self.coverage_stats(),
        }


# ---------------------------------------------------------------------------
# 3. Veltn Sentinel Engine (Modular Toggle, Approvals, Multi-LLM Rotation & Audits)
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI/API Key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("GitHub Token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Private Key Header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

_UNSAFE_CODE_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("shell_injection_risk", "high", re.compile(r"subprocess\.[a-zA-Z_]+\([^)]*shell\s*=\s*True")),
    ("insecure_deserialization", "high", re.compile(r"\b(?:pickle\.loads|marshal\.loads)\s*\(")),
    ("unsafe_yaml_load", "high", re.compile(r"\byaml\.load\s*\([^)]*\)(?!.*SafeLoader)")),
    ("tls_verification_disabled", "high", re.compile(r"verify\s*=\s*False|ssl\._create_unverified_context")),
    ("sql_string_interpolation", "medium", re.compile(r"\.execute\s*\(\s*f[\"']")),
    ("dynamic_eval_risk", "medium", re.compile(r"\b(?:eval|exec)\s*\(")),
    ("insecure_http_url", "low", re.compile(r"http://(?!127\.0\.0\.1|localhost)[a-zA-Z0-9.-]+")),
)


class VeltnSentinelEngine:
    """Native Veltn Sentinel defensive audit, approval gate, multi-LLM rotation & dual-graph orchestrator."""

    def __init__(self, data_dir: Path, *, rtk_compressor: Any = None) -> None:
        self.data_dir = Path(data_dir)
        self.graph = VeltnDualGraph(self.data_dir / "sentinel_graph.db")
        self.guard = VeltnEgressArgvGuard()
        self.rtk = rtk_compressor
        self._lock = threading.RLock()
        self._llm_profiles: list[str] = []
        self._llm_rotate: bool = False
        self._llm_cursor: int = 0
        if self.graph.get_meta("enabled", "") == "":
            self.graph.set_meta("enabled", "1")

    def close(self) -> None:
        self.graph.close()

    @property
    def enabled(self) -> bool:
        return self.graph.get_meta("enabled", "1") == "1"

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        self.graph.set_meta("enabled", "1" if enabled else "0")
        return self.status()

    def configure_llm_rotation(self, profiles: list[str], *, rotate: bool = True) -> dict[str, Any]:
        with self._lock:
            self._llm_profiles = [str(p).strip() for p in profiles if str(p).strip()]
            self._llm_rotate = bool(rotate)
            self._llm_cursor = 0
            return {"ok": True, "profiles": list(self._llm_profiles), "rotate": self._llm_rotate}

    def next_worker_profile(self) -> Optional[str]:
        with self._lock:
            if not self._llm_profiles:
                return None
            if not self._llm_rotate:
                return self._llm_profiles[0]
            prof = self._llm_profiles[self._llm_cursor % len(self._llm_profiles)]
            self._llm_cursor = (self._llm_cursor + 1) % len(self._llm_profiles)
            return prof

    def request_approval(self, action: str, target: str, reason: str = "") -> dict[str, Any]:
        req_id = "apr_" + hashlib.sha256(f"{action}:{target}:{time.time_ns()}".encode("utf-8")).hexdigest()[:12]
        now = time.time()
        with self.graph._lock:
            self.graph._conn.execute(
                "INSERT INTO approval_requests (req_id, action, target, reason, status, created_at) VALUES (?, ?, ?, ?, 'pending', ?)",
                (req_id, action, target, reason, now),
            )
            self.graph._conn.commit()
        return {"req_id": req_id, "action": action, "target": target, "reason": reason, "status": "pending"}

    def decide_approval(self, req_id: str, approved: bool) -> dict[str, Any]:
        status = "approved" if approved else "rejected"
        with self.graph._lock:
            self.graph._conn.execute(
                "UPDATE approval_requests SET status = ?, decided_at = ? WHERE req_id = ?",
                (status, time.time(), req_id),
            )
            row = self.graph._conn.execute("SELECT * FROM approval_requests WHERE req_id = ?", (req_id,)).fetchone()
            self.graph._conn.commit()
        return dict(row) if row else {"ok": False, "error": "Approval request not found."}

    def list_approvals(self) -> list[dict[str, Any]]:
        with self.graph._lock:
            rows = self.graph._conn.execute("SELECT * FROM approval_requests ORDER BY created_at DESC LIMIT 50").fetchall()
        return [dict(r) for r in rows]

    def status(self) -> dict[str, Any]:
        snap = self.graph.snapshot()
        cov = snap["coverage"]
        return {
            "ok": True,
            "module": "Veltn Sentinel",
            "version": VERSION,
            "enabled": self.enabled,
            "scope_hosts": sorted(self.guard.allowed_hosts),
            "allow_loopback": self.guard.allow_loopback_for_local_tests,
            "noise_rpm_limit": self.guard.noise_rpm_limit,
            "llm_profiles": list(self._llm_profiles),
            "llm_rotate": self._llm_rotate,
            "asset_count": cov["total_assets"],
            "covered_assets": cov["covered_assets"],
            "coverage_pct": cov["coverage_pct"],
            "exploration_node_count": len(snap["exploration_nodes"]),
            "finding_count": sum(1 for n in snap["exploration_nodes"] if n.get("kind") == "finding"),
            "findings_by_severity": cov["findings_by_severity"],
            "pending_approvals": sum(1 for a in self.list_approvals() if a.get("status") == "pending"),
            "rtk_compression_enabled": self.rtk is not None,
        }

    def audit_http_target(self, url: str, *, timeout_sec: float = 8.0) -> dict[str, Any]:
        """Run an authorized, scope-locked HTTP security posture audit with captured request/response evidence."""
        if not self.enabled:
            return {"ok": False, "disabled": True, "error": "Veltn Sentinel module is disabled."}
        verdict = self.guard.check_url(url)
        if not verdict.allowed:
            return {"ok": False, "blocked": True, "error": verdict.reason}

        norm_url = verdict.normalized_target
        parsed = urllib.parse.urlparse(norm_url)
        host = parsed.hostname or ""
        noise_v = self.guard.check_noise_budget(host)
        if not noise_v.allowed:
            return {"ok": False, "rate_limited": True, "error": noise_v.reason}

        task_id = f"sentinel_http_{hashlib.sha256(f'{norm_url}:{time.time_ns()}'.encode('utf-8')).hexdigest()[:10]}"
        self.guard.issue_lease(task_id, ttl_seconds=60.0)
        worker_llm = self.next_worker_profile()

        root_aid = self.graph.upsert_asset("host", host, host)
        ep_aid = self.graph.upsert_asset("endpoint", norm_url, norm_url, parent_id=root_aid)
        goal_id = self.graph.add_exploration_node(task_id, "goal", f"Audit HTTP posture of {norm_url}", status="running", anchor_asset_ids=[root_aid])
        intent_id = self.graph.add_exploration_node(task_id, "intent", f"GET {norm_url} security headers & CORS", anchor_asset_ids=[ep_aid])
        self.graph.add_edge(task_id, goal_id, intent_id, "spawns")

        findings: list[dict[str, Any]] = []
        status_code = 0
        resp_headers: dict[str, str] = {}
        body_excerpt = ""
        try:
            req = urllib.request.Request(norm_url, headers={"User-Agent": f"Veltn-Sentinel/{VERSION}"}, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status_code = int(getattr(resp, "status", 200))
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                raw_body = resp.read(8192).decode("utf-8", errors="replace")
                if self.rtk is not None and hasattr(self.rtk, "filter_command_output"):
                    body_excerpt = self.rtk.filter_command_output("http_body", raw_body, exit_code=0)["rtk"][:800]
                else:
                    body_excerpt = raw_body[:800]
        except urllib.error.HTTPError as he:
            status_code = int(he.code)
            resp_headers = {k.lower(): v for k, v in he.headers.items()}
        except Exception as exc:
            self.guard.revoke_lease(task_id)
            return {"ok": False, "task_id": task_id, "error": f"HTTP request failed: {exc}"}

        evidence_base = {
            "request": f"GET {norm_url}",
            "status_code": status_code,
            "headers": resp_headers,
            "body_excerpt": body_excerpt[:400],
            "worker_llm": worker_llm,
        }
        fact_id = self.graph.add_exploration_node(
            task_id, "fact", f"HTTP {status_code} response captured ({len(resp_headers)} headers)",
            status="completed", evidence=evidence_base, anchor_asset_ids=[ep_aid],
        )
        self.graph.add_edge(task_id, intent_id, fact_id, "yields")

        checks = [
            ("content-security-policy", "Missing Content-Security-Policy (CSP) header", "medium"),
            ("x-content-type-options", "Missing X-Content-Type-Options: nosniff header", "low"),
            ("x-frame-options", "Missing X-Frame-Options clickjacking protection", "low"),
            ("referrer-policy", "Missing Referrer-Policy header", "info"),
        ]
        if parsed.scheme == "https":
            checks.append(("strict-transport-security", "Missing Strict-Transport-Security (HSTS) header", "medium"))
        else:
            findings.append({"title": "Unencrypted HTTP transport (non-TLS endpoint)", "severity": "medium", "evidence": evidence_base})

        for hdr, title, sev in checks:
            if hdr not in resp_headers:
                findings.append({"title": title, "severity": sev, "evidence": {"missing_header": hdr, **evidence_base}})

        if resp_headers.get("access-control-allow-origin") == "*":
            findings.append({
                "title": "Permissive wildcard CORS (Access-Control-Allow-Origin: *)",
                "severity": "medium",
                "evidence": {"acao": "*", **evidence_base},
            })

        for f in findings:
            fid = self.graph.add_exploration_node(
                task_id, "finding", f["title"], status="verified", severity=f["severity"],
                evidence=f["evidence"], anchor_asset_ids=[ep_aid],
            )
            self.graph.add_edge(task_id, fact_id, fid, "proves")

        self.guard.revoke_lease(task_id)
        return {
            "ok": True,
            "task_id": task_id,
            "target": norm_url,
            "worker_llm": worker_llm,
            "status_code": status_code,
            "findings_count": len(findings),
            "findings": findings,
            "graph": self.graph.snapshot(task_id),
        }

    def audit_local_directory(self, target_dir: Path, *, max_files: int = 200) -> dict[str, Any]:
        """Run a defensive static code & secret hygiene audit on a local directory using RTK log compression."""
        if not self.enabled:
            return {"ok": False, "disabled": True, "error": "Veltn Sentinel module is disabled."}
        root = Path(target_dir).resolve()
        if not root.is_dir():
            return {"ok": False, "error": f"Directory not found: {root}"}
        task_id = f"sentinel_code_{hashlib.sha256(f'{root}:{time.time_ns()}'.encode('utf-8')).hexdigest()[:10]}"
        repo_aid = self.graph.upsert_asset("local_repo", str(root), root.name)
        goal_id = self.graph.add_exploration_node(task_id, "goal", f"Static & secret hygiene audit of {root.name}", status="running", anchor_asset_ids=[repo_aid])

        findings: list[dict[str, Any]] = []
        scanned = 0
        for p in sorted(root.rglob("*")):
            if scanned >= max_files:
                break
            if not p.is_file() or any(part in (".git", "__pycache__", "node_modules", ".venv") for part in p.parts):
                continue
            if p.suffix.lower() not in (".py", ".js", ".ts", ".sh", ".env", ".json", ".yml", ".yaml"):
                continue
            scanned += 1
            txt = p.read_text(encoding="utf-8", errors="ignore")
            rel = p.relative_to(root).as_posix()
            for label, pat in _SECRET_PATTERNS:
                if pat.search(txt):
                    findings.append({"file": rel, "title": f"Potential {label} detected", "severity": "high"})
            if p.suffix.lower() == ".py":
                for rule_id, sev, pat in _UNSAFE_CODE_PATTERNS:
                    for m in pat.finditer(txt):
                        line_no = txt[: m.start()].count("\n") + 1
                        findings.append({"file": rel, "line": line_no, "title": f"{rule_id} at {rel}:{line_no}", "severity": sev})

        for f in findings:
            f_aid = self.graph.upsert_asset("endpoint", f"{root}:{f['file']}", f["file"], parent_id=repo_aid)
            fid = self.graph.add_exploration_node(
                task_id, "finding", f["title"], status="verified", severity=f["severity"],
                evidence=f, anchor_asset_ids=[f_aid],
            )
            self.graph.add_edge(task_id, goal_id, fid, "proves")

        return {
            "ok": True,
            "task_id": task_id,
            "scanned_files": scanned,
            "findings_count": len(findings),
            "findings": findings,
            "graph": self.graph.snapshot(task_id),
        }

    def audit_veltn_posture(self, config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Defensive configuration & hardening posture check for Veltn deployments."""
        if not self.enabled:
            return {"ok": False, "disabled": True, "error": "Veltn Sentinel module is disabled."}
        cfg = config or {}
        task_id = f"sentinel_posture_{hashlib.sha256(str(time.time_ns()).encode('utf-8')).hexdigest()[:10]}"
        aid = self.graph.upsert_asset("local_repo", "veltn:runtime_posture", "Veltn Runtime Posture")
        goal_id = self.graph.add_exploration_node(task_id, "goal", "Audit Veltn runtime hardening posture", status="running", anchor_asset_ids=[aid])

        findings: list[dict[str, Any]] = []
        policy_mode = str(cfg.get("policy_mode", "open")).lower()
        remote_bind = bool(cfg.get("allow_remote_bind", False))
        https_enabled = bool(cfg.get("https_enabled", False))
        if remote_bind and not https_enabled:
            findings.append({
                "title": "Remote bind enabled without HTTPS (enable VELTN_HTTPS=1)",
                "severity": "high",
                "remediation": "Set VELTN_HTTPS=1 or place Veltn behind a TLS reverse proxy.",
            })
        if remote_bind and policy_mode == "open":
            findings.append({
                "title": "Policy mode is 'open' while remote bind is enabled",
                "severity": "high",
                "remediation": "Switch Settings -> Permissions -> Policy Mode to 'Standard (Guarded)'.",
            })
        if not self.guard.allowed_hosts:
            findings.append({
                "title": "Sentinel scope allowlist is empty (default-deny active)",
                "severity": "info",
                "remediation": "Add explicit authorized domains before running HTTP posture audits.",
            })

        for f in findings:
            fid = self.graph.add_exploration_node(
                task_id, "finding", f["title"], status="verified", severity=f["severity"],
                evidence=f, anchor_asset_ids=[aid],
            )
            self.graph.add_edge(task_id, goal_id, fid, "proves")

        return {
            "ok": True,
            "task_id": task_id,
            "findings_count": len(findings),
            "findings": findings,
            "graph": self.graph.snapshot(task_id),
        }

    def export_markdown_report(self, task_id: str) -> str:
        snap = self.graph.snapshot(task_id)
        nodes = snap["exploration_nodes"]
        findings = [n for n in nodes if n["kind"] == "finding"]
        lines = [
            f"# Veltn Sentinel Audit Report (`{task_id}`)",
            "",
            f"- **Nodes Recorded:** {len(nodes)}",
            f"- **Verified Findings:** {len(findings)}",
            "",
            "## Findings",
            "",
        ]
        if not findings:
            lines.append("No security findings recorded for this task.")
        else:
            lines.extend(["| Severity | Finding | Evidence Summary |", "|---|---|---|"])
            for f in findings:
                ev = f.get("evidence_json", "{}")[:120].replace("\n", " ")
                lines.append(f"| `{f['severity']}` | {f['title']} | `{ev}` |")
        return "\n".join(lines) + "\n"
