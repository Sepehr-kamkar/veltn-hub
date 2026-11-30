"""Veltn Core v1.1.0 — Structured Request Tracing & Diagnostics Bundle Exporter (/core/veltn_observability.py)."""

from __future__ import annotations

import json
import platform
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.version import VERSION


@dataclass
class TraceSpan:
    trace_id: str
    route: str
    method: str
    status: int
    duration_ms: float
    ts: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)


class RequestTracer:
    """In-memory + JSONL structured request tracer with bounded ring buffer."""

    def __init__(self, data_dir: Path, max_spans: int = 500) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.data_dir / "veltn_traces.jsonl"
        self.max_spans = max_spans
        self._spans: list[TraceSpan] = []

    def record(self, route: str, method: str, status: int, duration_ms: float, **meta: Any) -> TraceSpan:
        span = TraceSpan(
            trace_id=uuid.uuid4().hex[:12],
            route=route,
            method=method,
            status=int(status),
            duration_ms=round(float(duration_ms), 3),
            meta=meta,
        )
        self._spans.append(span)
        if len(self._spans) > self.max_spans:
            self._spans = self._spans[-self.max_spans :]
        try:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(span), ensure_ascii=False) + "\n")
        except Exception:
            pass
        return span

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return [asdict(s) for s in self._spans[-limit:]]


def export_diagnostics_bundle(data_dir: Path, out_zip: Path) -> Path:
    """Package structured logs, traces, and environment metadata into a single shareable ZIP."""
    data_dir = Path(data_dir)
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "version": VERSION,
        "os": platform.platform(),
        "python": platform.python_version(),
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("environment.json", json.dumps(summary, indent=2))
        for name in ("veltn_traces.jsonl", "veltn_diagnostics_log.json", "veltn_settings.json", "vk_backend_cache.json"):
            p = data_dir / name
            if p.is_file():
                zf.write(p, name)
    return out_zip
