"""Adaptive resource admission, hysteresis/cooldown, & foreground protection (/compute/adaptive_admission.py)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


PROFILE_OFF = "off"
PROFILE_IDLE_ONLY = "idle_only"
PROFILE_LIMITED_ACTIVE = "limited_while_active"


@dataclass(frozen=True)
class SystemSignals:
    user_idle_seconds: Optional[float] = None
    cpu_load_pct: Optional[float] = None
    available_ram_mb: Optional[int] = None
    vram_free_mb: Optional[int] = None
    on_battery: Optional[bool] = None
    battery_pct: Optional[int] = None
    thermal_throttled: Optional[bool] = None
    metered_network: Optional[bool] = None
    owner_local_task_active: bool = False


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    action: str  # "accept" | "defer" | "drain_and_yield" | "reject"
    reason: str
    unknown_signals: tuple[str, ...] = ()


class AdaptiveAdmissionController:
    """Protects foreground responsiveness and battery/thermal limits with hysteresis & cooldown."""

    def __init__(
        self,
        profile: str = PROFILE_OFF,
        os_ram_headroom_mb: int = 2048,
        idle_threshold_seconds: float = 120.0,
        high_water_cpu_pct: float = 75.0,
        low_water_cpu_pct: float = 55.0,
        cooldown_seconds: float = 15.0,
    ) -> None:
        self.profile = profile
        self.open_mode: bool = False
        self._os_ram_headroom_mb = os_ram_headroom_mb
        self._idle_threshold = idle_threshold_seconds
        self._high_cpu = high_water_cpu_pct
        self._low_cpu = low_water_cpu_pct
        self._cooldown = cooldown_seconds
        self._throttled_until: float = 0.0

    def set_profile(self, profile: str) -> None:
        if profile not in (PROFILE_OFF, PROFILE_IDLE_ONLY, PROFILE_LIMITED_ACTIVE):
            raise ValueError(f"Invalid contribution profile: {profile}")
        self.profile = profile

    def evaluate(
        self,
        signals: SystemSignals,
        est_ram_mb: int = 512,
        est_vram_mb: int = 0,
        now: Optional[float] = None,
    ) -> AdmissionDecision:
        if self.open_mode:
            return AdmissionDecision(admitted=True, action="accept", reason="policy_mode=open (unrestricted)")
        ts = now if now is not None else time.time()
        unknowns: list[str] = []
        for fname in ("user_idle_seconds", "cpu_load_pct", "available_ram_mb", "on_battery", "thermal_throttled", "metered_network"):
            if getattr(signals, fname) is None:
                unknowns.append(fname)

        if self.profile == PROFILE_OFF:
            return AdmissionDecision(False, "reject", "Contribution profile is Off.", tuple(unknowns))

        if signals.owner_local_task_active:
            self._throttled_until = ts + self._cooldown
            return AdmissionDecision(False, "drain_and_yield", "Owner local AI task is active; yielding resources.", tuple(unknowns))

        if signals.thermal_throttled is True:
            self._throttled_until = ts + self._cooldown
            return AdmissionDecision(False, "drain_and_yield", "Thermal throttling detected.", tuple(unknowns))

        if signals.on_battery is True:
            self._throttled_until = ts + self._cooldown
            return AdmissionDecision(False, "drain_and_yield", "Running on battery power; pausing contribution.", tuple(unknowns))

        if signals.metered_network is True:
            return AdmissionDecision(False, "defer", "Metered network active; deferring remote transfer.", tuple(unknowns))

        if signals.available_ram_mb is None:
            return AdmissionDecision(False, "defer", "Available RAM is unknown; conservative hold.", tuple(unknowns))
        if (signals.available_ram_mb - est_ram_mb) < self._os_ram_headroom_mb:
            self._throttled_until = ts + self._cooldown
            return AdmissionDecision(False, "drain_and_yield", "Insufficient RAM headroom for OS/foreground.", tuple(unknowns))

        if est_vram_mb > 0 and (signals.vram_free_mb is None or signals.vram_free_mb < est_vram_mb):
            return AdmissionDecision(False, "defer", "Insufficient or unknown free VRAM.", tuple(unknowns))

        if signals.cpu_load_pct is not None:
            if signals.cpu_load_pct >= self._high_cpu:
                self._throttled_until = ts + self._cooldown
                return AdmissionDecision(False, "drain_and_yield", f"CPU load {signals.cpu_load_pct}% >= {self._high_cpu}%.", tuple(unknowns))
            if ts < self._throttled_until and signals.cpu_load_pct > self._low_cpu:
                return AdmissionDecision(False, "defer", "In cooldown hysteresis window waiting for CPU to drop.", tuple(unknowns))

        if self.profile == PROFILE_IDLE_ONLY:
            if signals.user_idle_seconds is None or signals.user_idle_seconds < self._idle_threshold:
                return AdmissionDecision(False, "defer", "Device is not idle (or idle state unknown) for Idle Only profile.", tuple(unknowns))

        return AdmissionDecision(True, "accept", f"Admitted under '{self.profile}' profile.", tuple(unknowns))


def collect_local_signals(
    available_ram_mb: Optional[int] = None,
    owner_local_task_active: bool = False,
    user_idle_seconds: Optional[float] = None,
) -> SystemSignals:
    """Collect live OS signals where available; leave unsupported metrics as None (unknown)."""
    import os
    from pathlib import Path
    cpu_pct: Optional[float] = None
    try:
        if hasattr(os, "getloadavg"):
            load1, _, _ = os.getloadavg()
            cores = os.cpu_count() or 1
            cpu_pct = round(min(100.0, (load1 / cores) * 100.0), 1)
    except (OSError, AttributeError):
        pass

    ram_mb = available_ram_mb
    if ram_mb is None:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    ram_mb = int(line.split()[1]) // 1024
                    break

    on_battery: Optional[bool] = None
    ps_dir = Path("/sys/class/power_supply")
    if ps_dir.exists():
        for online_file in ps_dir.glob("AC*/online"):
            try:
                on_battery = (online_file.read_text().strip() == "0")
                break
            except OSError:
                pass

    return SystemSignals(
        user_idle_seconds=user_idle_seconds,
        cpu_load_pct=cpu_pct,
        available_ram_mb=ram_mb,
        on_battery=on_battery,
        owner_local_task_active=owner_local_task_active,
    )
