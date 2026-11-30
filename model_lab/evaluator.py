"""Frozen Held-Out Evaluation Suite, Quality Floors, & Cold/Warm Benchmarking (/model_lab/evaluator.py)."""

from __future__ import annotations

import json
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from model_lab.datasets import DatasetExample
from model_lab.trainer import CAPABILITY_LABELS


@dataclass(frozen=True)
class QualityFloors:
    min_overall_acc: float = 0.60
    min_persian_acc: float = 0.50
    min_coding_acc: float = 0.50
    min_tool_acc: float = 0.50
    max_regression_vs_quality: float = 0.10


@dataclass
class BenchmarkMetrics:
    variant_id: str
    is_pilot: bool
    overall_acc: float
    capability_scores: dict[str, float]
    disk_size_bytes: int
    peak_ram_mb: float
    vram_mb: float
    cold_first_token_ms: float
    warm_first_token_ms: float
    cold_total_ms: float
    warm_total_ms: float
    tokens_per_sec: float
    verified_tasks_per_hour: float
    meets_floors: bool
    floor_failures: list[str] = field(default_factory=list)
    failure_cases: list[dict[str, str]] = field(default_factory=list)


@dataclass
class EvaluationReport:
    dataset_version: str
    dataset_sha256: str
    held_out_count: int
    context_length: int
    temperature: float
    floors: QualityFloors
    variants: list[BenchmarkMetrics]
    selected_efficient_variant: Optional[str]
    selection_reason: str


class FrozenHeldOutEvaluator:
    """Evaluates base, quality, and compressed variants on the exact same frozen held-out tasks."""

    def evaluate_variant(
        self,
        variant_id: str,
        predict_fn: Callable[[str], str],
        held_out: list[DatasetExample],
        disk_size_bytes: int,
        floors: QualityFloors,
        quality_ref_acc: Optional[float] = None,
        vram_mb: float = 0.0,
        is_pilot: bool = True,
    ) -> BenchmarkMetrics:
        per_cap_total: dict[str, int] = {c: 0 for c in CAPABILITY_LABELS}
        per_cap_ok: dict[str, int] = {c: 0 for c in CAPABILITY_LABELS}
        failures: list[dict[str, str]] = []

        # Cold pass
        t0_cold = time.perf_counter()
        t_first_cold = 0.0
        for idx, ex in enumerate(held_out):
            t_s = time.perf_counter()
            pred = predict_fn(ex.prompt)
            if idx == 0:
                t_first_cold = (time.perf_counter() - t_s) * 1000.0
            per_cap_total[ex.capability] += 1
            if pred == ex.capability:
                per_cap_ok[ex.capability] += 1
            else:
                failures.append({"example_id": ex.example_id, "expected": ex.capability, "predicted": pred})
        cold_total_ms = max(0.01, (time.perf_counter() - t0_cold) * 1000.0)

        # Warm pass
        t0_warm = time.perf_counter()
        t_first_warm = 0.0
        for idx, ex in enumerate(held_out):
            t_s = time.perf_counter()
            _ = predict_fn(ex.prompt)
            if idx == 0:
                t_first_warm = (time.perf_counter() - t_s) * 1000.0
        warm_total_ms = max(0.01, (time.perf_counter() - t0_warm) * 1000.0)

        total_n = max(1, len(held_out))
        total_ok = sum(per_cap_ok.values())
        overall = total_ok / total_n
        cap_scores = {
            c: round(per_cap_ok[c] / per_cap_total[c], 4) if per_cap_total[c] > 0 else 1.0
            for c in CAPABILITY_LABELS
        }

        floor_failures: list[str] = []
        if overall < floors.min_overall_acc:
            floor_failures.append(f"overall_acc {overall:.2f} < {floors.min_overall_acc:.2f}")
        if cap_scores["persian_english"] < floors.min_persian_acc:
            floor_failures.append(f"persian_english {cap_scores['persian_english']:.2f} < {floors.min_persian_acc:.2f}")
        if cap_scores["software_engineering"] < floors.min_coding_acc:
            floor_failures.append(f"software_engineering {cap_scores['software_engineering']:.2f} < {floors.min_coding_acc:.2f}")
        if cap_scores["tool_use"] < floors.min_tool_acc:
            floor_failures.append(f"tool_use {cap_scores['tool_use']:.2f} < {floors.min_tool_acc:.2f}")
        if quality_ref_acc is not None and (quality_ref_acc - overall) > floors.max_regression_vs_quality:
            floor_failures.append(f"regression {quality_ref_acc - overall:.2f} > {floors.max_regression_vs_quality:.2f}")

        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2) if resource is not None else 0.0
        est_tokens = max(1, len(held_out) * 32)
        tps = round(est_tokens / (warm_total_ms / 1000.0), 1)
        tasks_per_hr = round((total_ok / (warm_total_ms / 1000.0)) * 3600.0, 1)

        return BenchmarkMetrics(
            variant_id=variant_id,
            is_pilot=is_pilot,
            overall_acc=round(overall, 4),
            capability_scores=cap_scores,
            disk_size_bytes=disk_size_bytes,
            peak_ram_mb=rss_mb,
            vram_mb=vram_mb,
            cold_first_token_ms=round(t_first_cold, 3),
            warm_first_token_ms=round(t_first_warm, 3),
            cold_total_ms=round(cold_total_ms, 3),
            warm_total_ms=round(warm_total_ms, 3),
            tokens_per_sec=tps,
            verified_tasks_per_hour=tasks_per_hr,
            meets_floors=(len(floor_failures) == 0),
            floor_failures=floor_failures,
            failure_cases=failures[:10],
        )

    def compare_and_select(
        self,
        dataset_version: str,
        dataset_sha256: str,
        held_out: list[DatasetExample],
        variants: list[BenchmarkMetrics],
        floors: QualityFloors,
        out_path: Optional[Path] = None,
    ) -> EvaluationReport:
        qualifying_efficient = [v for v in variants if "efficient" in v.variant_id and v.meets_floors]
        if qualifying_efficient:
            best = min(qualifying_efficient, key=lambda v: (v.disk_size_bytes, v.warm_total_ms))
            selected = best.variant_id
            reason = f"Selected '{selected}' (meets all frozen quality floors with smallest footprint {best.disk_size_bytes} bytes)."
        else:
            selected = "omniedge_quality"
            reason = "No compressed variant met frozen quality floors; retaining verified Quality model."

        report = EvaluationReport(
            dataset_version=dataset_version,
            dataset_sha256=dataset_sha256,
            held_out_count=len(held_out),
            context_length=8192,
            temperature=0.0,
            floors=floors,
            variants=variants,
            selected_efficient_variant=selected,
            selection_reason=reason,
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
        return report
