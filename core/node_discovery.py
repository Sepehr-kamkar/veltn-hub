"""LAN (UDP beacon) & Internet (Bootstrap Registry) peer discovery with automatic cluster-key enrollment."""

from __future__ import annotations

import json
import socket
import time
import urllib.request
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from core.node_sync import DistributedNodeSync, PeerNode
from firewall.supervisor import IndependentSupervisor


@dataclass(frozen=True)
class DiscoveredPeer:
    node_id: str
    base_url: str
    cluster_id: str
    source: str  # "lan_udp" | "internet_registry"
    discovered_at: float


class NodeDiscoveryService:
    """Discovers OmniEdge-Nexus peers on LAN/Internet and auto-enrolls matching-cluster nodes when a cluster secret is set."""

    def __init__(
        self,
        local_node_id: str,
        local_base_url: str,
        cluster_id: str,
        supervisor: IndependentSupervisor,
        sync_engine: DistributedNodeSync,
        lan_port: int = 47878,
        auto_enroll_cluster_secret: Optional[str] = None,
    ) -> None:
        self._node_id = local_node_id
        self._base_url = local_base_url
        self._cluster_id = cluster_id
        self._supervisor = supervisor
        self._sync = sync_engine
        self._lan_port = lan_port
        self._cluster_secret = auto_enroll_cluster_secret
        self._pending: dict[str, DiscoveredPeer] = {}

    def _handle_discovered(self, peer: DiscoveredPeer) -> None:
        if (
            self._cluster_secret
            and peer.cluster_id == self._cluster_id
            and peer.base_url
        ):
            self._sync.enroll_peer(
                PeerNode(node_id=peer.node_id, base_url=peer.base_url, shared_secret=self._cluster_secret)
            )
            self._supervisor.record_audit("peer_auto_enrolled", {"peer_id": peer.node_id, "source": peer.source})
        else:
            self._pending[peer.node_id] = peer

    def build_beacon_payload(self) -> bytes:
        return json.dumps(
            {
                "node_id": self._node_id,
                "base_url": self._base_url,
                "cluster_id": self._cluster_id,
                "ts": round(time.time(), 3),
            }
        ).encode("utf-8")

    def broadcast_lan_presence(self, target_ip: str = "255.255.255.255") -> bool:
        """Broadcast a single UDP presence beacon on the local network."""
        self._supervisor.verify_integrity()
        payload = self.build_beacon_payload()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(1.0)
            sock.sendto(payload, (target_ip, self._lan_port))
            return True
        except OSError:
            return False
        finally:
            sock.close()

    def listen_lan_once(self, timeout_seconds: float = 0.3, bind_ip: str = "0.0.0.0") -> list[DiscoveredPeer]:
        """Listen briefly for LAN UDP beacons and auto-enroll matching-cluster peers if cluster secret is set."""
        self._supervisor.verify_integrity()
        found: list[DiscoveredPeer] = []
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.settimeout(timeout_seconds)
            sock.bind((bind_ip, self._lan_port))
            while True:
                try:
                    data, _addr = sock.recvfrom(4096)
                    info = json.loads(data.decode("utf-8"))
                    nid = str(info.get("node_id", ""))
                    if not nid or nid == self._node_id:
                        continue
                    peer = DiscoveredPeer(
                        node_id=nid,
                        base_url=str(info.get("base_url", "")),
                        cluster_id=str(info.get("cluster_id", "")),
                        source="lan_udp",
                        discovered_at=time.time(),
                    )
                    self._handle_discovered(peer)
                    found.append(peer)
                except (socket.timeout, json.JSONDecodeError):
                    break
        except OSError:
            pass
        finally:
            sock.close()
        return found

    def discover_via_internet_registry(self, registry_url: str) -> list[DiscoveredPeer]:
        """Query an approved Internet Bootstrap Registry and auto-enroll matching-cluster peers."""
        self._supervisor.verify_integrity()
        domain = urlparse(registry_url).hostname
        self._supervisor.check_network_access(domain)

        req = urllib.request.Request(
            f"{registry_url.rstrip('/')}/peers?cluster_id={self._cluster_id}",
            headers={"Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        discovered: list[DiscoveredPeer] = []
        for item in data.get("peers", []):
            nid = str(item.get("node_id", ""))
            if not nid or nid == self._node_id:
                continue
            peer = DiscoveredPeer(
                node_id=nid,
                base_url=str(item.get("base_url", "")),
                cluster_id=str(item.get("cluster_id", "")),
                source="internet_registry",
                discovered_at=time.time(),
            )
            self._handle_discovered(peer)
            discovered.append(peer)
        self._supervisor.record_audit("internet_discovery", {"registry": domain, "found": len(discovered)})
        return discovered

    def list_pending(self) -> list[DiscoveredPeer]:
        return list(self._pending.values())

    def approve_and_enroll(self, node_id: str, shared_secret: str, base_url: Optional[str] = None) -> PeerNode:
        """Manually enroll a peer when auto_enroll_cluster_secret was not used."""
        url = base_url or (self._pending[node_id].base_url if node_id in self._pending else "")
        if not url:
            raise ValueError(f"Base URL required to enroll peer '{node_id}'.")
        peer = PeerNode(node_id=node_id, base_url=url, shared_secret=shared_secret)
        self._sync.enroll_peer(peer)
        self._pending.pop(node_id, None)
        return peer
