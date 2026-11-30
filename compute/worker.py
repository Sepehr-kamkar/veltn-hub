"""Shared WorkloadExecutor and NAT-friendly in-process/HTTP workers (/compute/worker.py)."""

from __future__ import annotations

import json
import random
import urllib.request
from typing import Any, Optional

from compute.adaptive_admission import (
    AdaptiveAdmissionController,
    SystemSignals,
    collect_local_signals,
)
from compute.coordinator import ComputeCoordinator, DistributedTask
from engine.math_engine import MathEngine
from memory.vector_index import embed_text


class WorkloadExecutor:
    """Single shared execution path for both VolunteerWorker and HttpWorkerClient."""

    def __init__(self) -> None:
        self._math = MathEngine()

    def execute(self, workload_type: str, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if workload_type == "math_eval":
            prompt = str(payload.get("prompt", ""))
            sol = self._math.solve(prompt)
            return {
                "result_text": sol.result_text,
                "solutions": list(sol.solutions),
                "verification": sol.verification.summary,
            }, bool(sol.ok and sol.verification.verified)

        if workload_type == "embedding_batch":
            texts = [str(t) for t in payload.get("texts", [])][:32]
            vecs = [embed_text(t) for t in texts]
            return {
                "vectors": vecs,
                "embedding_model": "crc32-ngram-256",
                "count": len(vecs),
                "dim": len(vecs[0]) if vecs else 256,
            }, True

        if workload_type == "csv_summary":
            rows = list(payload.get("values", []))[:1000]
            nums = [float(x) for x in rows]
            return {"count": len(nums), "sum": round(sum(nums), 4)}, True

        return {"error": f"Unsupported worker workload: {workload_type}"}, False


class VolunteerWorker:
    """Executes approved bounded workloads via outbound pull against ComputeCoordinator."""

    def __init__(
        self,
        worker_id: str,
        token: str,
        coordinator: ComputeCoordinator,
        admission: Optional[AdaptiveAdmissionController] = None,
    ) -> None:
        self.worker_id = worker_id
        self._token = token
        self._coordinator = coordinator
        self._admission = admission
        self._executor = WorkloadExecutor()

    def poll_once(self, signals: Optional[SystemSignals] = None) -> Optional[str]:
        sig = signals if signals is not None else collect_local_signals()
        if self._admission is not None and not self._admission.evaluate(sig).admitted:
            return None

        self._coordinator.heartbeat(self.worker_id, self._token)
        task = self._coordinator.claim_next_task(self.worker_id, self._token)
        if task is None:
            return None
        result_payload, verified = self._executor.execute(task.workload_type, task.payload)
        ok = self._coordinator.submit_result(
            worker_id=self.worker_id,
            token=self._token,
            task_id=task.task_id,
            lease_generation=task.lease_generation,
            result_payload=result_payload,
            verified=verified,
        )
        return task.task_id if ok else None

    @staticmethod
    def backoff_with_jitter(attempt: int, base: float = 0.25, cap: float = 10.0) -> float:
        exp = min(cap, base * (2 ** max(0, attempt)))
        return round(exp * random.uniform(0.5, 1.0), 3)


class HttpWorkerClient:
    """Outbound HTTP worker sharing WorkloadExecutor and AdaptiveAdmissionController."""

    def __init__(
        self,
        base_url: str,
        worker_id: str,
        token: str,
        admission: Optional[AdaptiveAdmissionController] = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self.worker_id = worker_id
        self._token = token
        self._admission = admission
        self._executor = WorkloadExecutor()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self._base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def poll_once(self, signals: Optional[SystemSignals] = None) -> Optional[str]:
        sig = signals if signals is not None else collect_local_signals()
        if self._admission is not None and not self._admission.evaluate(sig).admitted:
            return None

        self._post("/api/workers/heartbeat", {"worker_id": self.worker_id, "worker_token": self._token})
        claim = self._post("/api/workers/claim", {"worker_id": self.worker_id, "worker_token": self._token})
        task = claim.get("task")
        if not task:
            return None
        res_payload, verified = self._executor.execute(task["workload_type"], task["payload"])
        sub = self._post(
            "/api/workers/submit",
            {
                "worker_id": self.worker_id,
                "worker_token": self._token,
                "task_id": task["task_id"],
                "lease_generation": task["lease_generation"],
                "result_payload": res_payload,
                "verified": verified,
            },
        )
        return task["task_id"] if sub.get("accepted") else None
