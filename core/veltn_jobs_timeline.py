"""Veltn Core v1.1.3 — Skill Package Install-from-URL & Job Pause/Resume/Cancel Timeline (/core/veltn_jobs_timeline.py)."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.veltn_downloader import http_request


@dataclass
class TimelineEvent:
    ts: float
    state: str
    detail: str


@dataclass
class ManagedJob:
    job_id: str
    title: str
    state: str = "running"  # "running" | "paused" | "cancelled" | "completed"
    created_at: float = field(default_factory=time.time)
    timeline: list[TimelineEvent] = field(default_factory=list)


class JobTimelineController:
    """Manages long-running agent jobs with crash-safe JSON persistence, visible timeline, and pause/resume/cancel."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.data_dir / "veltn_jobs_timeline.json"
        self._jobs: dict[str, ManagedJob] = {}
        self._load()

    def _load(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            for jid, item in raw.items():
                evs = [TimelineEvent(**e) for e in item.get("timeline", [])]
                self._jobs[jid] = ManagedJob(
                    job_id=jid,
                    title=item["title"],
                    state=item["state"],
                    created_at=float(item.get("created_at", time.time())),
                    timeline=evs,
                )
        except Exception:
            pass

    def _save(self) -> None:
        payload = {jid: asdict(job) for jid, job in self._jobs.items()}
        self.state_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def start_job(self, title: str) -> dict[str, Any]:
        jid = f"job_{uuid.uuid4().hex[:8]}"
        job = ManagedJob(
            job_id=jid,
            title=title,
            state="running",
            timeline=[TimelineEvent(ts=time.time(), state="running", detail="Job started")],
        )
        self._jobs[jid] = job
        self._save()
        return asdict(job)

    def transition(self, job_id: str, new_state: str, detail: str = "") -> dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            return {"ok": False, "error": f"Unknown job_id: {job_id}"}
        if new_state not in ("running", "paused", "cancelled", "completed"):
            return {"ok": False, "error": f"Invalid state: {new_state}"}
        job.state = new_state
        job.timeline.append(TimelineEvent(ts=time.time(), state=new_state, detail=detail or f"Transitioned to {new_state}"))
        self._save()
        return {"ok": True, **asdict(job)}

    def pause(self, job_id: str, reason: str = "Paused by user") -> dict[str, Any]:
        return self.transition(job_id, "paused", reason)

    def resume(self, job_id: str, reason: str = "Resumed by user") -> dict[str, Any]:
        return self.transition(job_id, "running", reason)

    def cancel(self, job_id: str, reason: str = "Cancelled by user") -> dict[str, Any]:
        return self.transition(job_id, "cancelled", reason)

    def list_jobs(self) -> list[dict[str, Any]]:
        return [asdict(j) for j in self._jobs.values()]


class SkillPackageManager:
    """Validates and installs Veltn skill/plugin JSON packages from URL or local file."""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = Path(skills_dir)
        self.skills_dir.mkdir(parents=True, exist_ok=True)

    def install_from_manifest(self, manifest: dict[str, Any], source_url: str = "") -> dict[str, Any]:
        skill_id = str(manifest.get("id") or "").strip()
        name = str(manifest.get("name") or "").strip()
        instructions = str(manifest.get("instructions") or "").strip()
        if not skill_id or not name or not instructions:
            return {"ok": False, "error": "Skill manifest requires id, name, and instructions"}
        safe_id = "".join(ch for ch in skill_id if ch.isalnum() or ch in ("_", "-"))
        record = {
            "id": safe_id,
            "name": name,
            "version": str(manifest.get("version") or "1.0.0"),
            "description": str(manifest.get("description") or ""),
            "triggers": list(manifest.get("triggers") or []),
            "instructions": instructions,
            "source_url": source_url,
            "installed_at": time.time(),
        }
        out = self.skills_dir / f"{safe_id}.json"
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"ok": True, "skill": record, "path": str(out)}

    def install_from_url(self, url: str) -> dict[str, Any]:
        code, body, _, err = http_request(url, method="GET", timeout=20.0)
        if code != 200 or not body:
            return {"ok": False, "error": f"Failed to fetch skill package ({code}): {err}"}
        try:
            manifest = json.loads(body.decode("utf-8", errors="replace"))
        except Exception as exc:
            return {"ok": False, "error": f"Invalid skill JSON: {exc}"}
        if not isinstance(manifest, dict):
            return {"ok": False, "error": "Skill package must be a JSON object"}
        return self.install_from_manifest(manifest, source_url=url)
