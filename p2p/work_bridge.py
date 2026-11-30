"""End-to-end authenticated & E2E-encrypted Work assignment & result bridge (/p2p/work_bridge.py)."""

from __future__ import annotations

import csv
import io
from typing import Any, Optional

from compute.adaptive_admission import AdaptiveAdmissionController, SystemSignals
from compute.coordinator import ComputeCoordinator
from core.contracts import TaskStatus
from engine.math_engine import MathEngine
from p2p.identity import DeviceIdentity
from p2p.relay import (
    PeerTransport,
    derive_x25519_keypair,
    open_peer_envelope,
    seal_peer_envelope,
)


def execute_typed_workload(workload_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute bounded, deterministic, typed workloads (never arbitrary code) on a worker."""
    if workload_type == "math_eval":
        expr = str(payload.get("prompt") or payload.get("expression") or "").strip()
        if not expr:
            raise ValueError("Missing math_eval expression")
        math_eng = MathEngine()
        res = math_eng.solve(expr)
        if not res.ok:
            raise ValueError(f"Math evaluation failed: {res.error}")
        return {"ok": True, "workload_type": "math_eval", "result": res.result_text, "solutions": list(res.solutions), "verified": res.verification.verified}

    if workload_type == "csv_summary":
        csv_text = str(payload.get("csv_text", ""))
        group_col = str(payload.get("group_column", ""))
        val_col = str(payload.get("value_column", ""))
        reader = csv.DictReader(io.StringIO(csv_text))
        totals: dict[str, float] = {}
        count = 0
        for row in reader:
            g = str(row.get(group_col, ""))
            v = float(row.get(val_col, 0.0))
            totals[g] = round(totals.get(g, 0.0) + v, 6)
            count += 1
        return {"ok": True, "workload_type": "csv_summary", "row_count": count, "totals": totals, "verified": True}

    raise ValueError(f"Unsupported public/relayed workload_type: {workload_type}")


def verify_workload_result(workload_type: str, request_payload: dict[str, Any], result_payload: dict[str, Any]) -> bool:
    """Independently verify worker output against original request payload."""
    try:
        expected = execute_typed_workload(workload_type, request_payload)
    except Exception:
        return False
    if workload_type == "math_eval":
        return str(result_payload.get("result", "")).strip() == str(expected.get("result", "")).strip()
    if workload_type == "csv_summary":
        return (
            result_payload.get("row_count") == expected.get("row_count")
            and result_payload.get("totals") == expected.get("totals")
        )
    return False


class RelayedWorkDispatcher:
    """Dispatches coordinator-approved assignments over E2E-encrypted direct/forced-relay transport."""

    def __init__(
        self,
        coordinator: ComputeCoordinator,
        identity: DeviceIdentity,
        transport: PeerTransport,
    ) -> None:
        self.coordinator = coordinator
        self.identity = identity
        self.transport = transport

    def dispatch_to_peer(
        self,
        task_id: str,
        worker_peer_id: str,
        worker_token: str,
        worker_x25519_pub_hex: str,
        direct_url: Optional[str] = None,
        relay_url: Optional[str] = None,
        force_relay: bool = False,
        is_offline: bool = False,
    ) -> dict[str, Any]:
        task = self.coordinator.claim_next_task(worker_peer_id, worker_token)
        if not task or task.task_id != task_id:
            return {"dispatched": False, "reason": "No matching eligible task claimed."}

        _, coordinator_x25519_pub = derive_x25519_keypair(self.identity)
        assignment_msg = {
            "msg_type": "work_assignment",
            "task_id": task.task_id,
            "lease_generation": task.lease_generation,
            "workload_type": task.workload_type,
            "payload": task.payload,
            "coordinator_peer_id": self.identity.peer_id,
            "coordinator_x25519_pub_hex": coordinator_x25519_pub,
        }
        envelope = seal_peer_envelope(
            sender_identity=self.identity,
            recipient_peer_id=worker_peer_id,
            recipient_x25519_pub_hex=worker_x25519_pub_hex,
            plaintext_payload=assignment_msg,
        )
        send_res = self.transport.send_frame(
            target_peer_id=worker_peer_id,
            frame=envelope,
            direct_url=direct_url,
            relay_url=relay_url,
            force_relay=force_relay,
            is_offline=is_offline,
        )
        return {
            "dispatched": bool(send_res.get("ok")),
            "transport": send_res.get("transport"),
            "task_id": task.task_id,
            "lease_generation": task.lease_generation,
        }

    def collect_and_verify_from_relay(
        self,
        relay_url: str,
        worker_token: str,
        expected_worker_peer_id: str,
        is_offline: bool = False,
    ) -> list[dict[str, Any]]:
        frames = self.transport.poll_relay(relay_url, is_offline=is_offline)
        outcomes: list[dict[str, Any]] = []
        for env in frames:
            msg = open_peer_envelope(self.identity, env, expected_sender_peer_id=expected_worker_peer_id)
            if msg.get("msg_type") != "work_result":
                continue
            task_id = str(msg["task_id"])
            lease_gen = int(msg["lease_generation"])
            res_payload = dict(msg["result_payload"])
            task = self.coordinator.get_task(task_id)
            if not task:
                outcomes.append({"task_id": task_id, "accepted": False, "reason": "Unknown task_id"})
                continue
            verified = verify_workload_result(task.workload_type, task.payload, res_payload)
            accepted = False
            if verified:
                accepted = self.coordinator.submit_result(
                    worker_id=expected_worker_peer_id,
                    token=worker_token,
                    task_id=task_id,
                    lease_generation=lease_gen,
                    result_payload={**res_payload, "executor": expected_worker_peer_id, "transport": msg.get("transport", "relayed")},
                    verified=True,
                )
            outcomes.append({"task_id": task_id, "accepted": accepted, "verified": verified, "lease_generation": lease_gen})
        return outcomes


class RelayedWorkerNode:
    """Opt-in remote worker that checks local admission, executes typed workloads, and returns E2E results."""

    def __init__(
        self,
        identity: DeviceIdentity,
        transport: PeerTransport,
        opted_in: bool = False,
        admission: Optional[AdaptiveAdmissionController] = None,
    ) -> None:
        self.identity = identity
        self.transport = transport
        self.opted_in = opted_in
        self.admission = admission or AdaptiveAdmissionController(profile="balanced" if opted_in else "off")
        _, self.x25519_pub_hex = derive_x25519_keypair(identity)

    def process_relay_once(
        self,
        relay_url: str,
        force_relay: bool = True,
        is_offline: bool = False,
        signals: Optional[SystemSignals] = None,
    ) -> list[dict[str, Any]]:
        if not self.opted_in:
            return []
        sig = signals or SystemSignals(user_idle_seconds=300.0, cpu_load_pct=15.0, available_ram_mb=4096, owner_local_task_active=False)
        decision = self.admission.evaluate(sig)
        if not decision.admitted:
            return [{"yielded": True, "reason": decision.reason}]
        frames = self.transport.poll_relay(relay_url, is_offline=is_offline)
        processed: list[dict[str, Any]] = []
        for env in frames:
            msg = open_peer_envelope(self.identity, env)
            if msg.get("msg_type") != "work_assignment":
                continue
            res_payload = execute_typed_workload(str(msg["workload_type"]), dict(msg["payload"]))
            reply_msg = {
                "msg_type": "work_result",
                "task_id": msg["task_id"],
                "lease_generation": msg["lease_generation"],
                "worker_peer_id": self.identity.peer_id,
                "transport": "relayed" if force_relay else "direct",
                "result_payload": res_payload,
            }
            reply_env = seal_peer_envelope(
                sender_identity=self.identity,
                recipient_peer_id=str(msg["coordinator_peer_id"]),
                recipient_x25519_pub_hex=str(msg["coordinator_x25519_pub_hex"]),
                plaintext_payload=reply_msg,
            )
            send_res = self.transport.send_frame(
                target_peer_id=str(msg["coordinator_peer_id"]),
                frame=reply_env,
                relay_url=relay_url,
                force_relay=force_relay,
                is_offline=is_offline,
            )
            processed.append({"task_id": msg["task_id"], "sent": send_res.get("ok"), "transport": send_res.get("transport")})
        return processed
