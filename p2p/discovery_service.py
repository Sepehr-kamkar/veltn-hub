"""Lightweight background automatic peer discovery service (/p2p/discovery_service.py)."""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

from p2p.bootstrap import BootstrapClient, BootstrapManifest, OfflineBlockedError, SeedEndpoint
from p2p.identity import DeviceIdentity
from p2p.kademlia import DhtClient, KademliaRoutingTable, OMNIEDGE_KAD_PROTOCOL


class DiscoveryService:
    """Manages automatic startup bootstrap, DHT join, state machine, backoff, and clean shutdown."""

    def __init__(
        self,
        identity: DeviceIdentity,
        bootstrap_client: BootstrapClient,
        kademlia_table: KademliaRoutingTable,
        dht_client: DhtClient,
        mirror_urls: Optional[list[str]] = None,
        bundled_manifest: Optional[BootstrapManifest] = None,
        strict_dns_free: bool = True,
        local_host: str = "127.0.0.1",
        local_port: int = 0,
    ) -> None:
        self.identity = identity
        self.bootstrap_client = bootstrap_client
        self.kademlia_table = kademlia_table
        self.dht_client = dht_client
        self.mirror_urls = list(mirror_urls or [])
        self.bundled_manifest = bundled_manifest
        self.strict_dns_free = strict_dns_free
        self.local_host = local_host
        self.local_port = local_port

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state = "starting"
        self.last_successful_seed: Optional[str] = None
        self.manifest_version: Optional[int] = None
        self.last_error: Optional[str] = None
        self.is_offline = False
        self._backoff_seconds = 1.0

    def start(self, is_offline: bool = False) -> None:
        self.is_offline = is_offline
        if is_offline:
            self.state = "offline"
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.state = "starting"
        self._thread = threading.Thread(target=self._run_once_safe, daemon=True, name="omniedge-discovery")
        self._thread.start()

    def _run_once_safe(self) -> None:
        try:
            self.discover_once()
        except Exception as exc:
            with self._lock:
                self.state = "unavailable"
                self.last_error = str(exc)

    def discover_once(self) -> dict[str, Any]:
        if self.is_offline or self._stop_event.is_set():
            with self._lock:
                self.state = "offline"
            return {"joined": False, "state": "offline"}

        with self._lock:
            self.state = "joining"

        # 1. Fetch signed manifest from configured mirrors (if any)
        for url in self.mirror_urls:
            if self._stop_event.is_set() or self.is_offline:
                return {"joined": False, "state": "offline"}
            try:
                m = self.bootstrap_client.fetch_from_mirror(url, is_offline=self.is_offline)
                with self._lock:
                    self.manifest_version = m.version
                break
            except OfflineBlockedError:
                with self._lock:
                    self.state = "offline"
                return {"joined": False, "state": "offline"}
            except Exception as exc:
                with self._lock:
                    self.last_error = f"mirror {url}: {exc}"

        # 2. Gather eligible seeds from cache or bundled manifest
        seeds: list[SeedEndpoint] = []
        try:
            seeds = self.bootstrap_client.get_eligible_seeds(
                bundled_manifest=self.bundled_manifest,
                strict_dns_free=self.strict_dns_free,
                is_offline=self.is_offline,
            )
        except OfflineBlockedError:
            with self._lock:
                self.state = "offline"
            return {"joined": False, "state": "offline"}

        cached = self.bootstrap_client.load_cached_state()
        if isinstance(cached, dict) and cached.get("version"):
            with self._lock:
                self.manifest_version = int(cached["version"])

        if not seeds:
            with self._lock:
                self.state = "unavailable"
                self.last_error = "No eligible bootstrap seeds configured."
            return {"joined": False, "state": "unavailable"}

        # 3. Join DHT via reachable seed
        res = self.dht_client.join_via_seeds(
            seeds=seeds,
            local_host=self.local_host,
            local_port=self.local_port,
            is_offline=self.is_offline,
        )
        with self._lock:
            if res.get("joined"):
                self.state = "online"
                self.last_successful_seed = str(res.get("seed"))
                self.last_error = None
                self._backoff_seconds = 1.0
                if self.bundled_manifest or cached.get("manifest"):
                    pass
            else:
                self.state = "unavailable"
                self.last_error = "; ".join(res.get("errors", [])) or "All seeds unreachable"
                self._backoff_seconds = min(60.0, self._backoff_seconds * 2.0)
        return res

    def reconnect(self) -> dict[str, Any]:
        """Trigger reconnect after network interface or public IP change, preserving Peer ID."""
        if self.is_offline:
            self.state = "offline"
            return {"joined": False, "state": "offline"}
        with self._lock:
            self.state = "reconnecting"
        return self.discover_once()

    def set_offline(self, offline: bool) -> None:
        self.is_offline = offline
        if offline:
            self._stop_event.set()
            with self._lock:
                self.state = "offline"
        else:
            self._stop_event.clear()
            self.start(is_offline=False)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self.state = "offline" if self.is_offline else "unavailable"

    def status(self) -> dict[str, Any]:
        with self._lock:
            peers = self.kademlia_table.find_closest(self.identity.peer_id, k=256)
            hints = self.kademlia_table.get_active_hints()
            return {
                "state": self.state,
                "peer_id": self.identity.peer_id,
                "rotation_seq": self.identity.rotation_seq,
                "network_id": self.kademlia_table.network_id,
                "kad_protocol": OMNIEDGE_KAD_PROTOCOL,
                "last_successful_seed": self.last_successful_seed,
                "manifest_version": self.manifest_version,
                "reachable_peers": len(peers),
                "active_capability_hints": len(hints),
                "last_error": self.last_error,
                "public_contribution_default": False,
            }
