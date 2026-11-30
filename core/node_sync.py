"""Signed distributed node synchronization under Independent Supervisor policy (/core/node_sync.py)."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from firewall.supervisor import IndependentSupervisor
from memory.sqlite_memory import SQLiteMemoryEngine


@dataclass(frozen=True)
class PeerNode:
    node_id: str
    base_url: str
    shared_secret: str


@dataclass(frozen=True)
class SignedEnvelope:
    sender_id: str
    timestamp: float
    payload: dict[str, Any]
    signature: str


class DistributedNodeSync:
    """Handles explicitly enrolled peer nodes and HMAC-SHA256 verified skill/memory sync."""

    def __init__(
        self,
        local_node_id: str,
        supervisor: IndependentSupervisor,
        memory: SQLiteMemoryEngine,
        max_skew_seconds: int = 60,
    ) -> None:
        self._node_id = local_node_id
        self._supervisor = supervisor
        self._memory = memory
        self._max_skew = max_skew_seconds
        self._peers: dict[str, PeerNode] = {}

    def enroll_peer(self, peer: PeerNode) -> None:
        self._supervisor.verify_integrity()
        if not peer.shared_secret or len(peer.shared_secret) < 16:
            raise ValueError("Peer shared_secret must be at least 16 characters.")
        domain = urlparse(peer.base_url).hostname
        self._supervisor.check_network_access(domain)
        self._peers[peer.node_id] = peer
        self._supervisor.record_audit("peer_enrolled", {"peer_id": peer.node_id, "domain": domain})

    def list_peers(self) -> list[str]:
        return sorted(self._peers.keys())

    @staticmethod
    def _compute_hmac(secret: str, sender_id: str, timestamp: float, payload: dict[str, Any]) -> str:
        canonical = json.dumps(
            {"sender_id": sender_id, "timestamp": timestamp, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()

    def create_skill_sync_envelope(self, target_peer_id: str, limit: int = 10) -> SignedEnvelope:
        self._supervisor.verify_integrity()
        if target_peer_id not in self._peers:
            raise PermissionError(f"Peer '{target_peer_id}' is not enrolled.")
        peer = self._peers[target_peer_id]
        domain = urlparse(peer.base_url).hostname
        self._supervisor.check_network_access(domain)

        skills = self._memory.search("", tier="skill", limit=limit)
        payload = {
            "skills": [
                {"title": s.title, "content": s.content, "importance": s.importance, "tags": list(s.tags)}
                for s in skills
            ]
        }
        ts = round(time.time(), 3)
        sig = self._compute_hmac(peer.shared_secret, self._node_id, ts, payload)
        self._supervisor.record_audit("node_sync_exported", {"target_peer": target_peer_id, "count": len(skills)})
        return SignedEnvelope(sender_id=self._node_id, timestamp=ts, payload=payload, signature=sig)

    def ingest_signed_envelope(self, envelope: SignedEnvelope, now: float | None = None) -> int:
        self._supervisor.verify_integrity()
        if envelope.sender_id not in self._peers:
            self._supervisor.record_audit("node_sync_rejected_unknown_peer", {"sender_id": envelope.sender_id})
            raise PermissionError(f"Unenrolled sender node: {envelope.sender_id}")

        current_ts = now if now is not None else time.time()
        if abs(current_ts - envelope.timestamp) > self._max_skew:
            self._supervisor.record_audit("node_sync_rejected_replay_window", {"sender_id": envelope.sender_id})
            raise PermissionError("Envelope timestamp outside allowed replay window.")

        peer = self._peers[envelope.sender_id]
        expected_sig = self._compute_hmac(peer.shared_secret, envelope.sender_id, envelope.timestamp, envelope.payload)
        if not hmac.compare_digest(expected_sig, envelope.signature):
            self._supervisor.record_audit("node_sync_rejected_bad_sig", {"sender_id": envelope.sender_id})
            raise PermissionError("Invalid HMAC signature on distributed node envelope.")

        imported = 0
        for item in envelope.payload.get("skills", []):
            self._memory.add(
                tier="skill",
                title=str(item["title"]),
                content=str(item["content"]),
                importance=float(item.get("importance", 0.7)),
                tags=list(item.get("tags", [])) + [f"peer:{envelope.sender_id}"],
            )
            imported += 1
        self._supervisor.record_audit("node_sync_imported", {"sender_id": envelope.sender_id, "imported": imported})
        return imported
