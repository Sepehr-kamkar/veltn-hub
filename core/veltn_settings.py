"""Veltn Core v1.1.3 — Persistent Global Settings, Permission Center & Audit Log (/core/veltn_settings.py)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


PERMISSION_CATALOG: list[dict[str, Any]] = [
    {
        "key": "allow_shell_execution",
        "title_en": "Shell Execution",
        "title_fa": "اجرای دستورات شل (Shell)",
        "desc_en": "Run OS terminal commands, build scripts, and diagnostics.",
        "desc_fa": "اجرای دستورات ترمینال سیستم‌عامل، اسکریپت‌های ساخت و عیب‌یابی.",
        "risk_en": "High risk: can modify files or run any local command.",
        "risk_fa": "ریسک بالا: امکان تغییر فایل‌ها یا اجرای هر دستور محلی.",
        "risk_level": "high",
        "safe_mode_value": False,
    },
    {
        "key": "allow_auto_pip_install",
        "title_en": "Auto Pip Install",
        "title_fa": "نصب خودکار بسته‌های پایتون (pip)",
        "desc_en": "Automatically install Python packages needed by tasks.",
        "desc_fa": "نصب خودکار کتابخانه‌های پایتون مورد نیاز برای اجرای تسک‌ها.",
        "risk_en": "Medium risk: downloads and runs third-party Python packages.",
        "risk_fa": "ریسک متوسط: دانلود و نصب بسته‌های شخص ثالث پایتون.",
        "risk_level": "medium",
        "safe_mode_value": False,
    },
    {
        "key": "allow_auto_git_clone",
        "title_en": "Auto Git Clone / Pull",
        "title_fa": "کلون و دریافت خودکار مخازن Git",
        "desc_en": "Clone or pull Git repositories for tools, skills, and updates.",
        "desc_fa": "کلون یا بروزرسانی مخازن گیت برای ابزارها، مهارت‌ها و آپدیت‌ها.",
        "risk_en": "Medium risk: fetches external source code into local workspace.",
        "risk_fa": "ریسک متوسط: دریافت کدهای خارجی به فضای کاری محلی.",
        "risk_level": "medium",
        "safe_mode_value": False,
    },
    {
        "key": "allow_auto_npm_install",
        "title_en": "Auto NPM / Node Install",
        "title_fa": "نصب خودکار بسته‌های NPM / Node",
        "desc_en": "Install Node.js / npx packages and JavaScript MCP servers.",
        "desc_fa": "نصب بسته‌های Node.js / npx و سرورهای MCP مبتنی بر جاوااسکریپت.",
        "risk_en": "Medium risk: executes package install scripts from npm registry.",
        "risk_fa": "ریسک متوسط: اجرای اسکریپت‌های نصب از مخزن npm.",
        "risk_level": "medium",
        "safe_mode_value": False,
    },
    {
        "key": "allow_auto_model_download",
        "title_en": "Auto Model Download",
        "title_fa": "دانلود خودکار مدل‌های هوش مصنوعی",
        "desc_en": "Download GGUF models, llama.cpp runtimes, and voice models.",
        "desc_fa": "دانلود مدل‌های GGUF، موتور llama.cpp و مدل‌های صوتی.",
        "risk_en": "Low-Medium risk: uses network bandwidth and disk space.",
        "risk_fa": "ریسک کم تا متوسط: مصرف پهنای باند اینترنت و فضای دیسک.",
        "risk_level": "medium",
        "safe_mode_value": False,
    },
    {
        "key": "allow_auto_system_tool_install",
        "title_en": "System Tool Install",
        "title_fa": "نصب خودکار ابزارهای سیستمی",
        "desc_en": "Install OS utilities (ffmpeg, cmake, git, winget/brew/apt).",
        "desc_fa": "نصب ابزارهای سیستمی مثل ffmpeg، cmake و git از طریق مدیر بسته.",
        "risk_en": "High risk: installs native binaries on the host OS.",
        "risk_fa": "ریسک بالا: نصب برنامه‌های بومی روی سیستم‌عامل میزبان.",
        "risk_level": "high",
        "safe_mode_value": False,
    },
    {
        "key": "allow_auto_self_upgrade",
        "title_en": "Self-Upgrade & Source Repair",
        "title_fa": "خودارتقایی و اصلاح خودکار کد",
        "desc_en": "Apply Veltn updates, self-healing patches, and evolution upgrades.",
        "desc_fa": "اعمال آپدیت‌های Veltn، پچ‌های خودترمیمی و ارتقای خودکار کد.",
        "risk_en": "High risk: modifies Veltn core code (protected by snapshots).",
        "risk_fa": "ریسک بالا: تغییر کدهای هسته Veltn (با پشتیبانی اسنپ‌شات و بازگشت).",
        "risk_level": "high",
        "safe_mode_value": False,
    },
    {
        "key": "allow_auto_release_build",
        "title_en": "Auto Release / Binary Build",
        "title_fa": "ساخت خودکار نسخه نهایی و باینری",
        "desc_en": "Compile native kernels, wheels, or standalone release packages.",
        "desc_fa": "کامپایل هسته‌های بومی، پکیج‌ها و خروجی‌های اجرایی.",
        "risk_en": "Medium risk: runs local compilers and packaging scripts.",
        "risk_fa": "ریسک متوسط: اجرای کامپایلرها و اسکریپت‌های بسته‌بندی.",
        "risk_level": "medium",
        "safe_mode_value": False,
    },
    {
        "key": "allow_auto_mcp_install",
        "title_en": "MCP & Skill Auto-Install",
        "title_fa": "نصب خودکار سرورهای MCP و مهارت‌ها",
        "desc_en": "Install and register external MCP servers and skill plugins.",
        "desc_fa": "نصب و ثبت خودکار سرورهای MCP و افزونه‌های مهارتی.",
        "risk_en": "High risk: registers new autonomous tool providers.",
        "risk_fa": "ریسک بالا: اضافه کردن ابزارهای خودمختار جدید به سیستم.",
        "risk_level": "high",
        "safe_mode_value": False,
    },
    {
        "key": "allow_outside_workspace_files",
        "title_en": "File Access Outside Workspace",
        "title_fa": "دسترسی به فایل‌های خارج از فضای کاری",
        "desc_en": "Read or write files outside the default Veltn workspace directory.",
        "desc_fa": "خواندن یا نوشتن فایل‌ها در مسیرهای خارج از پوشه کاری Veltn.",
        "risk_en": "High risk: grants access to user directories on the machine.",
        "risk_fa": "ریسک بالا: دسترسی به پوشه‌های دیگر روی سیستم شما.",
        "risk_level": "high",
        "safe_mode_value": False,
    },
    {
        "key": "allow_microphone",
        "title_en": "Microphone & Voice Input",
        "title_fa": "میکروفون و ورودی صوتی زنده",
        "desc_en": "Capture live audio for real-time voice chat and voice commands.",
        "desc_fa": "ضبط صدا برای مکالمه صوتی زنده و اجرای فرمان‌های صوتی.",
        "risk_en": "Low risk: processes audio locally or via configured STT.",
        "risk_fa": "ریسک پایین: پردازش صدا به صورت محلی یا از طریق موتور STT.",
        "risk_level": "low",
        "safe_mode_value": True,
    },
    {
        "key": "allow_web_browsing",
        "title_en": "Web Browsing & Research",
        "title_fa": "وب‌گردی و جستجوی اینترنتی",
        "desc_en": "Browse web pages, fetch docs, and run online research queries.",
        "desc_fa": "باز کردن صفحات وب، خواندن مستندات و جستجوی آنلاین.",
        "risk_en": "Low-Medium risk: sends outbound HTTP requests to public sites.",
        "risk_fa": "ریسک کم تا متوسط: ارسال درخواست‌های HTTP به سایت‌های عمومی.",
        "risk_level": "low",
        "safe_mode_value": True,
    },
    {
        "key": "auto_confirm_mode",
        "title_en": "Auto-Confirm Mode (No Prompts)",
        "title_fa": "تأیید خودکار (بدون پنجره پرسش)",
        "desc_en": "Skip confirmation popups for risky autonomous actions.",
        "desc_fa": "رد شدن از پنجره تأیید برای عملیات‌های حساس و اجرای مستقیم.",
        "risk_en": "High risk: risky actions execute immediately without asking.",
        "risk_fa": "ریسک بالا: عملیات‌های حساس بدون تأیید دستی بلافاصله اجرا می‌شوند.",
        "risk_level": "high",
        "safe_mode_value": False,
    },
]

PERMISSION_KEYS: set[str] = {item["key"] for item in PERMISSION_CATALOG}

DEFAULT_SETTINGS: dict[str, Any] = {
    "allow_shell_execution": True,
    "allow_auto_pip_install": True,
    "allow_auto_self_upgrade": True,
    "allow_auto_release_build": True,
    "allow_auto_git_clone": True,
    "allow_auto_npm_install": True,
    "allow_auto_model_download": True,
    "allow_auto_system_tool_install": True,
    "allow_auto_mcp_install": True,
    "allow_outside_workspace_files": True,
    "allow_microphone": True,
    "allow_web_browsing": True,
    "auto_confirm_mode": True,
    "voice_engine": "auto_neural",
    "voice_auto_mute_on_speak": True,
    "smart_relay_enabled": True,
    "evolution_pii_scrub": True,
    "ui_language": "en",
    "config_version": "1.1.3",
    "policy_mode": "open",
    "gguf_n_gpu_layers": -1,
    "gguf_n_ctx": 8192,
    "gguf_n_threads": 4,
    "speculative_lookahead": 4,
    "gguf_draft_model_path": "",
    "voice_preset": "veltn_warm",
    "rtk_compression_enabled": True,
    "rtk_code_filter_level": "minimal",
    "rtk_recall_mode": "sqlite",
}


class VeltnGlobalSettings:
    """Thread-safe persistent JSON settings store, Permission Center & Audit Log (all open by default)."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "veltn_settings.json"
        self.audit_path = self.data_dir / "veltn_permission_audit.jsonl"
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        merged = dict(DEFAULT_SETTINGS)
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if k in merged:
                            if isinstance(merged[k], bool):
                                merged[k] = bool(v)
                            else:
                                merged[k] = str(v)
            except Exception:
                pass
        return merged

    def _append_audit_locked(self, entry: dict[str, Any]) -> None:
        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "epoch": round(time.time(), 3),
            **entry,
        }
        try:
            with self.audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def get(self) -> dict[str, Any]:
        with self._lock:
            merged = dict(DEFAULT_SETTINGS)
            merged.update(self._data)
            return merged

    def is_allowed(self, key: str, *, default: bool | None = None) -> bool:
        """Check whether a permission key is allowed. Unknown or missing keys safely fall back to default."""
        fallback = DEFAULT_SETTINGS.get(key, True if default is None else bool(default))
        if not isinstance(fallback, bool):
            fallback = True
        with self._lock:
            val = self._data.get(key, fallback)
            return bool(val)

    def record_action(
        self,
        permission_key: str,
        action: str,
        allowed: bool,
        *,
        actor: str = "system",
        detail: str = "",
    ) -> None:
        with self._lock:
            self._append_audit_locked({
                "event_type": "permission_check",
                "actor": actor or "system",
                "permission": permission_key,
                "action": action,
                "allowed": bool(allowed),
                "detail": str(detail)[:300],
            })

    def update(
        self,
        patch: dict[str, Any],
        *,
        actor: str = "admin",
        reason: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            changes: dict[str, dict[str, Any]] = {}
            for k, v in (patch or {}).items():
                if k in DEFAULT_SETTINGS:
                    new_val = bool(v) if isinstance(DEFAULT_SETTINGS[k], bool) else str(v)
                    old_val = self._data.get(k, DEFAULT_SETTINGS[k])
                    if old_val != new_val:
                        changes[k] = {"old": old_val, "new": new_val}
                    self._data[k] = new_val
            self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
            if changes:
                self._append_audit_locked({
                    "event_type": "setting_change",
                    "actor": actor or "admin",
                    "changes": changes,
                    "reason": reason or "manual_update",
                })
            return dict(self._data)

    def apply_preset(self, preset: str, *, actor: str = "admin") -> dict[str, Any]:
        preset_key = str(preset or "").strip().lower()
        if preset_key not in ("full_freedom", "safe_mode"):
            raise ValueError(f"Unknown permission preset: {preset!r}")
        patch: dict[str, Any] = {}
        for item in PERMISSION_CATALOG:
            key = item["key"]
            patch[key] = True if preset_key == "full_freedom" else bool(item["safe_mode_value"])
        patch["policy_mode"] = "open" if preset_key == "full_freedom" else "standard"
        return self.update(patch, actor=actor, reason=f"preset:{preset_key}")

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self.audit_path.is_file():
            return []
        items: list[dict[str, Any]] = []
        try:
            lines = self.audit_path.read_text(encoding="utf-8").splitlines()
            for raw in reversed(lines[-max(1, min(limit, 500)):]):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    items.append(json.loads(raw))
                except Exception:
                    continue
        except Exception:
            return []
        return items

    @staticmethod
    def catalog() -> list[dict[str, Any]]:
        return [dict(item) for item in PERMISSION_CATALOG]


def apply_policy_mode_to_runtime(policy_mode: str, orchestrator: Any) -> dict[str, Any]:
    """Server-side enforcement of policy_mode ('open' | 'standard') across Supervisor, Firewall, Shield, Sandbox, and Admission."""
    from core.policy import DeploymentPolicy

    mode = "standard" if str(policy_mode or "open").strip().lower() == "standard" else "open"
    is_open = mode == "open"
    ws_root = getattr(getattr(getattr(orchestrator, "supervisor", None), "policy", None), "workspace_root", ".")
    new_policy = DeploymentPolicy.open_mode(ws_root) if is_open else DeploymentPolicy.standard_mode(ws_root)

    sup = getattr(orchestrator, "supervisor", None)
    if sup is not None and hasattr(sup, "update_policy_as_operator"):
        try:
            sup.update_policy_as_operator(new_policy, operator_token="veltn-policy-mode-switch", policy_path=None)
        except Exception:
            pass
    if hasattr(orchestrator, "policy"):
        try:
            orchestrator.policy = new_policy
        except Exception:
            pass
    fw = getattr(orchestrator, "firewall", None)
    if fw is not None:
        fw.warn_only = is_open
    sh = getattr(orchestrator, "shield", None)
    if sh is not None:
        sh.warn_only = is_open
    sb = getattr(orchestrator, "sandbox", None)
    if sb is not None:
        sb.open_mode = is_open
    adm = getattr(orchestrator, "admission", None)
    if adm is not None:
        adm.open_mode = is_open
    return {
        "policy_mode": mode,
        "unrestricted": is_open,
        "max_memory_mb": new_policy.max_memory_mb,
        "max_cpu_seconds_per_task": new_policy.max_cpu_seconds_per_task,
        "max_cloud_tokens_per_day": new_policy.max_cloud_tokens_per_day,
        "max_daily_spend_usd": new_policy.max_daily_spend_usd,
        "allowed_domains": list(new_policy.allowed_domains),
        "protected_paths": list(new_policy.protected_paths),
        "firewall_warn_only": is_open,
        "shield_warn_only": is_open,
        "sandbox_open_mode": is_open,
        "admission_open_mode": is_open,
    }
