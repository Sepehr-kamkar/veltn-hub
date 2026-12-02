"""Versioned, leakage-free, secret-redacted Dataset Curator (/model_lab/datasets.py)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


_SECRET_PATTERNS = (
    re.compile(r"(sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{16,})"),
    re.compile(r"(?i)(api_key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{6,}['\"]?"),
    re.compile(r"(/home/[A-Za-z0-9_.-]+|C:\\Users\\[A-Za-z0-9_.-]+)"),
)


def redact_secrets_and_pii(text: str) -> tuple[str, int]:
    count = 0
    out = text
    for pat in _SECRET_PATTERNS:
        out, n = pat.subn("[REDACTED]", out)
        count += n
    return out, count


@dataclass(frozen=True)
class DatasetExample:
    example_id: str
    capability: str  # "persian_english" | "software_engineering" | "tool_use" | "math_data" | "grounded_docs"
    source_group: str  # Split key to prevent project/source leakage
    license_id: str
    prompt: str
    target: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetProvenance:
    dataset_version: str
    dataset_sha256: str
    train_count: int
    val_count: int
    held_out_count: int
    redactions_applied: int
    capabilities: tuple[str, ...]
    licenses: tuple[str, ...]
    system_work_admitted: int = 0
    system_work_rejected: int = 0


class DatasetCurator:
    """Builds versioned train/val/held-out splits with group isolation, secret redaction, & System Work gating."""

    CAPABILITIES = ("persian_english", "software_engineering", "tool_use", "math_data", "grounded_docs")

    def __init__(self) -> None:
        self._examples: list[DatasetExample] = []
        self._sys_admitted = 0
        self._sys_rejected = 0

    def add_example(self, ex: DatasetExample) -> None:
        if ex.capability not in self.CAPABILITIES:
            raise ValueError(f"Unsupported capability '{ex.capability}'")
        self._examples.append(ex)

    def admit_system_work_outcome(
        self,
        job_id: str,
        affected_skill: str,
        prompt: str,
        patch_diff: str,
        eligible_for_training: bool,
        independently_verified: bool,
        license_id: str = "Apache-2.0",
    ) -> bool:
        """Admit a System Work outcome only when explicitly eligible AND independently verified."""
        if not eligible_for_training or not independently_verified:
            self._sys_rejected += 1
            return False
        self._sys_admitted += 1
        self.add_example(
            DatasetExample(
                example_id=f"sys_{job_id}",
                capability="software_engineering",
                source_group=f"system_work:{affected_skill}",
                license_id=license_id,
                prompt=prompt,
                target=patch_diff,
                metadata={"job_id": job_id, "verified": True},
            )
        )
        return True

    def seed_curated_corpus(self) -> None:
        """Seed authorized, license-clean bilingual, SWE, tool-use, math, and grounded-doc examples."""
        seeds = [
            # 1. Persian & English (mixed RTL/LTR, structured JSON, multi-turn)
            ("pe_1", "persian_english", "grp_pe_1", "خلاصه وضعیت سرور را به فارسی و در قالب JSON برگردان: CPU=42%, RAM=12GB", '{"status": "سالم", "cpu_pct": 42, "ram_gb": 12}'),
            ("pe_2", "persian_english", "grp_pe_2", "تفاوت `async` و `threading` در پایتون چیست؟ پاسخ کوتاه و دقیق بده.", "در پایتون async برای I/O هم‌زمان تک‌نخی با event loop مناسب است و threading برای کارهای blocking."),
            ("pe_3", "persian_english", "grp_pe_3", "Translate to formal Persian: 'The verification check passed with matching SHA-256 digests.'", "بررسی راستی‌آزمایی با تطابق کامل خلاصهٔ رمزنگاری SHA-256 با موفقیت انجام شد."),
            ("pe_4", "persian_english", "grp_pe_4", "یک تابع پایتون `greet(name)` بنویس و توضیح فارسی بده.", "def greet(name: str) -> str:\n    return f'سلام {name}'\n# این تابع پیام خوش‌آمدگویی فارسی برمی‌گرداند."),
            ("pe_5", "persian_english", "grp_pe_5", "گزارش خطای `PermissionError` را به فارسی و انگلیسی توضیح بده.", "خطای PermissionError یعنی دسترسی مجاز نیست (unauthorized access)."),
            # 2. Software engineering (multi-file, preserving behavior, diagnostic repair)
            ("se_1", "software_engineering", "grp_se_1", "Fix off-by-one in skills/calc.py: def add_one(x): return x", "modify skills/calc.py: def add_one(x): return x + 1"),
            ("se_2", "software_engineering", "grp_se_2", "Diagnostic: AssertionError: expected sum([1,2,3]) == 6, got 0 in skills/agg.py", "modify skills/agg.py: def total(xs): return sum(xs)"),
            ("se_3", "software_engineering", "grp_se_3", "Repair multi-file import cycle between skills/a.py and skills/b.py without breaking public API.", "modify skills/a.py & skills/b.py: move shared constant to skills/types.py"),
            ("se_4", "software_engineering", "grp_se_4", "Test failed: KeyError 'sha256' in manifest loader; preserve backward compatibility.", "modify manifest.py: use entry.get('sha256', '') with validation"),
            ("se_5", "software_engineering", "grp_se_5", "Fix path traversal vulnerability in archive extractor.", "modify extractor.py: resolve target path and verify prefix within stage_dir"),
            # 3. Tool use (tool selection, typed args, error recovery)
            ("tu_1", "tool_use", "grp_tu_1", "User asks to OCR a scanned Persian PDF when fas pack is missing.", '{"tool": "dependency_manager.provision", "args": {"capability_id": "ocr_lang_fas", "language": "fas"}}'),
            ("tu_2", "tool_use", "grp_tu_2", "Tool returned OFFLINE_BLOCKED while resolving external model.", '{"action": "report_blocked", "reason": "Offline mode prevents external download; request local cache or online approval."}'),
            ("tu_3", "tool_use", "grp_tu_3", "Convert audio.wav to mp3 using managed ffmpeg handle.", '{"tool": "media_pipeline.run", "args": {"capability_id": "ffmpeg", "input": "audio.wav", "format": "mp3"}}'),
            ("tu_4", "tool_use", "grp_tu_4", "Verify linear system Ax=b with exact symbolic solver.", '{"tool": "math_engine.solve", "args": {"mode": "matrix_solve", "A": [[2, 0], [0, 3]], "b": [4, 9]}}'),
            ("tu_5", "tool_use", "grp_tu_5", "Run multi-file candidate tests inside isolated worker.", '{"tool": "multifile_coding.run_multi_file_repair", "args": {"test_profile": "unittest"}}'),
            # 4. Math & data reasoning (units, domains, assumptions, verification)
            ("md_1", "math_data", "grp_md_1", "Compute memory for 32B Q4_K_M weights (~0.55 GB/B) + 2 GB KV cache in GB.", "32 * 0.55 + 2 = 19.6 GB (exceeds 16 GB VRAM; requires ~3.6+ GB CPU/RAM offload)."),
            ("md_2", "math_data", "grp_md_2", "Solve 2x + 5 = 17 with domain x in Real.", "x = 6 (verified: 2*6 + 5 = 17)."),
            ("md_3", "math_data", "grp_md_3", "Convert 48 GB RAM to MiB (binary) vs MB (decimal).", "48 GiB = 49152 MiB; 48 GB = 48000 MB."),
            ("md_4", "math_data", "grp_md_4", "Calculate tokens/sec if 600 tokens take 12.5 seconds.", "600 / 12.5 = 48.0 tokens/sec."),
            ("md_5", "math_data", "grp_md_5", "Find derivative of f(x) = x^3 - 4x at x = 2.", "f'(x) = 3x^2 - 4; f'(2) = 8."),
            # 5. Grounded document analysis (multi-page citations, insufficient evidence abstention)
            ("gd_1", "grounded_docs", "grp_gd_1", "Page 1: AES-256-GCM used for data at rest. Page 2: Ed25519 signs manifests. Q: How is integrity ensured?", "Manifests are signed with Ed25519 [Page 2] and data at rest uses AES-256-GCM [Page 1]."),
            ("gd_2", "grounded_docs", "grp_gd_2", "Page 1: Server binds 127.0.0.1:8080. Q: What is the TLS certificate expiry date?", "Insufficient evidence: the provided pages state the bind address [Page 1] but do not mention TLS certificate expiry."),
            ("gd_3", "grounded_docs", "grp_gd_3", "Page 1: Max upload 25 MB. Page 3: Retention is 30 days. Q: Summarize limits.", "Maximum upload size is 25 MB [Page 1] and retention is 30 days [Page 3]."),
            ("gd_4", "grounded_docs", "grp_gd_4", "صفحه ۱: کلید خصوصی نباید در مخزن ذخیره شود. سوال: سیاست نگهداری کلید چیست؟", "طبق سند، کلید خصوصی نباید در مخزن ذخیره شود [صفحه ۱]."),
            ("gd_5", "grounded_docs", "grp_gd_5", "Page 1: Latency target < 200ms. Q: What is the GPU model?", "Insufficient evidence: Page 1 specifies latency (< 200ms) but does not name a GPU model."),
        ]
        for eid, cap, grp, pr, tgt in seeds:
            self.add_example(DatasetExample(eid, cap, grp, "Apache-2.0", pr, tgt))

    def build_splits(
        self,
        out_dir: Path,
        dataset_version: str = "omniedge-ds-v3.6",
    ) -> tuple[dict[str, list[DatasetExample]], DatasetProvenance]:
        """Group-aware split into train/val/held_out with secret redaction and SHA-256 provenance."""
        out_dir.mkdir(parents=True, exist_ok=True)
        total_redactions = 0
        cleaned: list[DatasetExample] = []
        for ex in self._examples:
            p_clean, n1 = redact_secrets_and_pii(ex.prompt)
            t_clean, n2 = redact_secrets_and_pii(ex.target)
            total_redactions += n1 + n2
            cleaned.append(
                DatasetExample(
                    example_id=ex.example_id,
                    capability=ex.capability,
                    source_group=ex.source_group,
                    license_id=ex.license_id,
                    prompt=p_clean,
                    target=t_clean,
                    metadata=ex.metadata,
                )
            )

        # Deterministic group-based split per capability so source_group never crosses splits
        splits: dict[str, list[DatasetExample]] = {"train": [], "validation": [], "held_out": []}
        group_to_split: dict[str, str] = {}
        per_cap_groups: dict[str, list[str]] = {c: [] for c in self.CAPABILITIES}
        for ex in cleaned:
            if ex.source_group not in group_to_split:
                per_cap_groups[ex.capability].append(ex.source_group)

        for cap, groups in per_cap_groups.items():
            for idx, grp in enumerate(sorted(set(groups))):
                if idx % 5 == 4:
                    group_to_split[grp] = "held_out"
                elif idx % 5 == 3:
                    group_to_split[grp] = "validation"
                else:
                    group_to_split[grp] = "train"

        for ex in cleaned:
            splits[group_to_split[ex.source_group]].append(ex)

        h = hashlib.sha256()
        for sname in ("train", "validation", "held_out"):
            p = out_dir / f"{sname}.jsonl"
            lines = [json.dumps(asdict(e), ensure_ascii=False, sort_keys=True) for e in splits[sname]]
            content = "\n".join(lines) + ("\n" if lines else "")
            p.write_text(content, encoding="utf-8")
            h.update(sname.encode("utf-8"))
            h.update(content.encode("utf-8"))

        prov = DatasetProvenance(
            dataset_version=dataset_version,
            dataset_sha256=h.hexdigest(),
            train_count=len(splits["train"]),
            val_count=len(splits["validation"]),
            held_out_count=len(splits["held_out"]),
            redactions_applied=total_redactions,
            capabilities=tuple(sorted({e.capability for e in cleaned})),
            licenses=tuple(sorted({e.license_id for e in cleaned})),
            system_work_admitted=self._sys_admitted,
            system_work_rejected=self._sys_rejected,
        )
        (out_dir / "provenance.json").write_text(json.dumps(asdict(prov), indent=2, ensure_ascii=False), encoding="utf-8")
        return splits, prov
