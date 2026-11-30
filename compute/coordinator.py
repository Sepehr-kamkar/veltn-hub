"""Self-hostable Compute Coordinator with data-class isolation, lease fencing, quotas, & recovery (/compute/coordinator.py)."""

from __future__ import annotations

import hashlib
import heapq
import json
import secrets
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


DATA_CLASS_LOCAL_ONLY = "local_only"
DATA_CLASS_TRUSTED_PRIVATE = "trusted_private"
DATA_CLASS_PUBLIC_SHAREABLE = "public_shareable"

PUBLIC_ALLOWED_WORKLOADS = frozenset({"math_eval", "csv_summary", "embedding_batch"})
PRIVATE_ALLOWED_WORKLOADS = frozenset({"math_eval", "csv_summary", "embedding_batch", "coding_task", "inference"})


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class ParticipationControls:
    opted_in: bool = False
    idle_only: bool = True
    plugged_in_only: bool = True
    max_cpu_pct: int = 50
    max_ram_mb: int = 4096
    max_vram_mb: int = 8192
    max_concurrent_jobs: int = 1
    draining: bool = False


@dataclass
class WorkerRecord:
    worker_id: str
    owner_id: str
    pool_type: str  # "private" | "public"
    token_hash: str
    capabilities: tuple[str, ...]
    max_ram_mb: int
    participation: ParticipationControls = field(default_factory=ParticipationControls)
    active_jobs: int = 0
    revoked: bool = False
    last_heartbeat: float = field(default_factory=time.time)
    total_completed: int = 0
    total_expired: int = 0
    protocol_version: str = "2.4"


@dataclass
class DistributedTask:
    task_id: str
    owner_id: str
    data_class: str  # local_only | trusted_private | public_shareable
    workload_type: str
    payload: dict[str, Any]
    input_hash: str
    required_capabilities: tuple[str, ...] = ()
    status: str = "queued"  # queued | leased | completed | failed | cancelled
    assigned_worker: Optional[str] = None
    lease_generation: int = 0
    lease_expires_at: float = 0.0
    attempts: int = 0
    max_attempts: int = 3
    result: Optional[dict[str, Any]] = None
    output_hash: Optional[str] = None
    verified: bool = False
    created_at: float = field(default_factory=time.time)


class ComputeCoordinator:
    """NAT-friendly outbound-pull coordinator for private-pool and public-volunteer compute."""

    def __init__(self, lease_ttl_seconds: float = 30.0, db_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._lease_ttl = lease_ttl_seconds
        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._workers: dict[str, WorkerRecord] = {}
        self._tasks: dict[str, DistributedTask] = {}
        self._queue: list[tuple[float, str]] = []
        self._metrics = {
            "dispatched": 0,
            "completed": 0,
            "rejected_late_or_dup": 0,
            "rejected_unverified": 0,
            "reassigned_expired": 0,
            "blocked_policy": 0,
        }
        if self._db_path is not None:
            self._init_db()

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def enroll_worker(
        self,
        worker_id: str,
        owner_id: str,
        pool_type: str = "private",
        capabilities: tuple[str, ...] = ("math_eval",),
        max_ram_mb: int = 4096,
        opted_in: bool = False,
    ) -> str:
        if pool_type not in ("private", "public"):
            raise ValueError("pool_type must be 'private' or 'public'.")
        token = f"wk_{secrets.token_urlsafe(24)}"
        with self._lock:
            self._workers[worker_id] = WorkerRecord(
                worker_id=worker_id,
                owner_id=owner_id,
                pool_type=pool_type,
                token_hash=self._hash_token(token),
                capabilities=capabilities,
                max_ram_mb=max_ram_mb,
                participation=ParticipationControls(opted_in=opted_in),
            )
            self._save_worker(self._workers[worker_id])
        return token

    def rotate_worker_token(self, worker_id: str, owner_id: str) -> str:
        with self._lock:
            w = self._workers.get(worker_id)
            if not w or w.owner_id != owner_id:
                raise PermissionError("Worker not found or unauthorized.")
            new_tok = f"wk_{secrets.token_urlsafe(24)}"
            w.token_hash = self._hash_token(new_tok)
            return new_tok

    def revoke_worker(self, worker_id: str) -> bool:
        with self._lock:
            w = self._workers.get(worker_id)
            if not w:
                return False
            w.revoked = True
            w.participation.opted_in = False
            w.participation.draining = True
            self._save_worker(w)
            return True

    def set_participation(
        self,
        worker_id: str,
        owner_id: str,
        opted_in: Optional[bool] = None,
        draining: Optional[bool] = None,
        max_concurrent_jobs: Optional[int] = None,
        cancel_active_on_disable: bool = False,
    ) -> ParticipationControls:
        with self._lock:
            w = self._workers.get(worker_id)
            if not w or w.owner_id != owner_id:
                raise PermissionError("Worker not found or unauthorized.")
            if opted_in is not None:
                w.participation.opted_in = opted_in
                if not opted_in:
                    w.participation.draining = True
            if draining is not None:
                w.participation.draining = draining
            if max_concurrent_jobs is not None:
                w.participation.max_concurrent_jobs = max(1, max_concurrent_jobs)
            if opted_in is False and cancel_active_on_disable:
                for task in self._tasks.values():
                    if task.assigned_worker == worker_id and task.status == "leased":
                        task.status = "queued"
                        task.assigned_worker = None
                        task.lease_generation += 1
                        heapq.heappush(self._queue, (task.created_at, task.task_id))
                w.active_jobs = 0
            return w.participation

    def _auth_worker(self, worker_id: str, token: str) -> WorkerRecord:
        w = self._workers.get(worker_id)
        if not w or w.revoked or w.token_hash != self._hash_token(token):
            raise PermissionError("Worker authentication failed or revoked.")
        return w

    def heartbeat(self, worker_id: str, token: str) -> dict[str, Any]:
        with self._lock:
            w = self._auth_worker(worker_id, token)
            w.last_heartbeat = time.time()
            return {"worker_id": worker_id, "opted_in": w.participation.opted_in, "draining": w.participation.draining}

    def submit_task(
        self,
        task_id: str,
        owner_id: str,
        data_class: str,
        workload_type: str,
        payload: dict[str, Any],
        required_capabilities: tuple[str, ...] = (),
        max_attempts: int = 3,
    ) -> DistributedTask:
        if data_class == DATA_CLASS_PUBLIC_SHAREABLE and workload_type not in PUBLIC_ALLOWED_WORKLOADS:
            self._metrics["blocked_policy"] += 1
            raise PermissionError(f"Workload '{workload_type}' is forbidden on public_shareable pool.")
        task = DistributedTask(
            task_id=task_id,
            owner_id=owner_id,
            data_class=data_class,
            workload_type=workload_type,
            payload=payload,
            input_hash=_sha256_json(payload),
            required_capabilities=required_capabilities,
            max_attempts=max_attempts,
        )
        with self._lock:
            self._tasks[task_id] = task
            heapq.heappush(self._queue, (task.created_at, task_id))
            self._save_task(task)
        return task

    def claim_next_task(self, worker_id: str, token: str) -> Optional[DistributedTask]:
        with self._lock:
            w = self._auth_worker(worker_id, token)
            if not w.participation.opted_in or w.participation.draining:
                return None
            if w.active_jobs >= w.participation.max_concurrent_jobs:
                return None

            deferred: list[tuple[float, str]] = []
            claimed: Optional[DistributedTask] = None
            now = time.time()

            while self._queue:
                prio, tid = heapq.heappop(self._queue)
                task = self._tasks.get(tid)
                if not task or task.status != "queued":
                    continue
                if not self._is_eligible(w, task):
                    deferred.append((prio, tid))
                    continue
                task.status = "leased"
                task.assigned_worker = worker_id
                task.lease_generation += 1
                task.lease_expires_at = now + self._lease_ttl
                task.attempts += 1
                w.active_jobs += 1
                self._metrics["dispatched"] += 1
                self._save_task(task)
                self._save_worker(w)
                claimed = task
                break

            for item in deferred:
                heapq.heappush(self._queue, item)
            return claimed

    @staticmethod
    def _is_eligible(w: WorkerRecord, task: DistributedTask) -> bool:
        if task.data_class == DATA_CLASS_LOCAL_ONLY:
            return False
        if task.data_class == DATA_CLASS_TRUSTED_PRIVATE:
            if w.pool_type != "private" or w.owner_id != task.owner_id:
                return False
        if task.data_class == DATA_CLASS_PUBLIC_SHAREABLE:
            if task.workload_type not in PUBLIC_ALLOWED_WORKLOADS:
                return False
        if task.required_capabilities and not set(task.required_capabilities).issubset(set(w.capabilities)):
            return False
        if task.workload_type not in w.capabilities:
            return False
        return True

    def submit_result(
        self,
        worker_id: str,
        token: str,
        task_id: str,
        lease_generation: int,
        result_payload: dict[str, Any],
        verified: bool = True,
    ) -> bool:
        with self._lock:
            w = self._auth_worker(worker_id, token)
            task = self._tasks.get(task_id)
            if not task:
                return False
            # Lease generation fencing: reject late/duplicate results!
            if task.status != "leased" or task.assigned_worker != worker_id or task.lease_generation != lease_generation:
                self._metrics["rejected_late_or_dup"] += 1
                return False
            indep_ok = bool(verified) and self._verify_result_independently(task, result_payload)
            if not indep_ok:
                self._metrics["rejected_unverified"] += 1
            task.status = "completed" if indep_ok else "failed"
            task.result = result_payload
            task.output_hash = _sha256_json(result_payload)
            task.verified = indep_ok
            w.active_jobs = max(0, w.active_jobs - 1)
            if indep_ok:
                w.total_completed += 1
                self._metrics["completed"] += 1
            self._save_task(task)
            self._save_worker(w)
            return indep_ok

    def reap_expired_leases(self, now: Optional[float] = None) -> int:
        ts = now if now is not None else time.time()
        requeued = 0
        with self._lock:
            for task in self._tasks.values():
                if task.status == "leased" and task.lease_expires_at < ts:
                    old_w = self._workers.get(task.assigned_worker or "")
                    if old_w:
                        old_w.active_jobs = max(0, old_w.active_jobs - 1)
                        old_w.total_expired += 1
                    task.assigned_worker = None
                    task.lease_generation += 1
                    if task.attempts < task.max_attempts:
                        task.status = "queued"
                        heapq.heappush(self._queue, (task.created_at, task.task_id))
                        requeued += 1
                        self._metrics["reassigned_expired"] += 1
                    else:
                        task.status = "failed"
                    self._save_task(task)
                    if old_w:
                        self._save_worker(old_w)
        return requeued

    def list_workers(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "worker_id": w.worker_id,
                    "owner_id": w.owner_id,
                    "pool_type": w.pool_type,
                    "capabilities": list(w.capabilities),
                    "opted_in": w.participation.opted_in,
                    "draining": w.participation.draining,
                    "active_jobs": w.active_jobs,
                    "max_concurrent_jobs": w.participation.max_concurrent_jobs,
                    "revoked": w.revoked,
                    "total_completed": w.total_completed,
                    "total_expired": w.total_expired,
                }
                for w in self._workers.values()
            ]

    def get_task(self, task_id: str) -> Optional[DistributedTask]:
        with self._lock:
            return self._tasks.get(task_id)

    def metrics(self) -> dict[str, int]:
        with self._lock:
            return dict(self._metrics)

    def _init_db(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS coord_workers (
                worker_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                pool_type TEXT NOT NULL,
                token_hash TEXT NOT NULL,
                capabilities_json TEXT NOT NULL,
                max_ram_mb INTEGER NOT NULL,
                participation_json TEXT NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                total_completed INTEGER NOT NULL DEFAULT 0,
                total_expired INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS coord_tasks (
                task_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                data_class TEXT NOT NULL,
                workload_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                required_caps_json TEXT NOT NULL,
                status TEXT NOT NULL,
                assigned_worker TEXT,
                lease_generation INTEGER NOT NULL,
                lease_expires_at REAL NOT NULL,
                attempts INTEGER NOT NULL,
                max_attempts INTEGER NOT NULL,
                result_json TEXT,
                output_hash TEXT,
                verified INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()
        for r in self._conn.execute("SELECT * FROM coord_workers").fetchall():
            part = ParticipationControls(**json.loads(r["participation_json"]))
            self._workers[r["worker_id"]] = WorkerRecord(
                worker_id=r["worker_id"], owner_id=r["owner_id"], pool_type=r["pool_type"],
                token_hash=r["token_hash"], capabilities=tuple(json.loads(r["capabilities_json"])),
                max_ram_mb=int(r["max_ram_mb"]), participation=part,
                revoked=bool(r["revoked"]), total_completed=int(r["total_completed"]),
                total_expired=int(r["total_expired"]),
            )
        for r in self._conn.execute("SELECT * FROM coord_tasks").fetchall():
            t = DistributedTask(
                task_id=r["task_id"], owner_id=r["owner_id"], data_class=r["data_class"],
                workload_type=r["workload_type"], payload=json.loads(r["payload_json"]),
                input_hash=r["input_hash"], required_capabilities=tuple(json.loads(r["required_caps_json"])),
                status=r["status"], assigned_worker=r["assigned_worker"],
                lease_generation=int(r["lease_generation"]), lease_expires_at=float(r["lease_expires_at"]),
                attempts=int(r["attempts"]), max_attempts=int(r["max_attempts"]),
                result=json.loads(r["result_json"]) if r["result_json"] else None,
                output_hash=r["output_hash"], verified=bool(r["verified"]), created_at=float(r["created_at"]),
            )
            self._tasks[t.task_id] = t
            if t.status == "queued":
                heapq.heappush(self._queue, (t.created_at, t.task_id))

    def _save_worker(self, w: WorkerRecord) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            """
            INSERT OR REPLACE INTO coord_workers (
                worker_id, owner_id, pool_type, token_hash, capabilities_json,
                max_ram_mb, participation_json, revoked, total_completed, total_expired
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                w.worker_id, w.owner_id, w.pool_type, w.token_hash, json.dumps(list(w.capabilities)),
                w.max_ram_mb, json.dumps(asdict(w.participation)), int(w.revoked), w.total_completed, w.total_expired,
            ),
        )
        self._conn.commit()

    def _save_task(self, t: DistributedTask) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            """
            INSERT OR REPLACE INTO coord_tasks (
                task_id, owner_id, data_class, workload_type, payload_json, input_hash,
                required_caps_json, status, assigned_worker, lease_generation, lease_expires_at,
                attempts, max_attempts, result_json, output_hash, verified, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                t.task_id, t.owner_id, t.data_class, t.workload_type, json.dumps(t.payload), t.input_hash,
                json.dumps(list(t.required_capabilities)), t.status, t.assigned_worker, t.lease_generation,
                t.lease_expires_at, t.attempts, t.max_attempts,
                json.dumps(t.result) if t.result is not None else None,
                t.output_hash, int(t.verified), t.created_at,
            ),
        )
        self._conn.commit()

    def _verify_result_independently(self, task: DistributedTask, result_payload: dict[str, Any]) -> bool:
        """Never trust worker's verified flag blindly; validate schema & math results independently."""
        if task.workload_type == "math_eval":
            from engine.math_engine import MathEngine
            expected = MathEngine().solve(str(task.payload.get("prompt", "")))
            if not expected.ok:
                return False
            got_sols = tuple(str(x) for x in result_payload.get("solutions", []))
            return got_sols == expected.solutions
        if task.workload_type == "embedding_batch":
            texts = task.payload.get("texts", [])
            vecs = result_payload.get("vectors")
            dim = result_payload.get("dim")
            return (
                isinstance(vecs, list)
                and len(vecs) == len(texts)
                and isinstance(dim, int)
                and dim > 0
                and all(isinstance(v, list) and len(v) == dim for v in vecs)
            )
        if task.workload_type == "csv_summary":
            return isinstance(result_payload.get("sum"), (int, float)) and isinstance(result_payload.get("count"), int)
        return True
