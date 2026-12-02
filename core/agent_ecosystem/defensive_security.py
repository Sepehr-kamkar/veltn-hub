"""Veltn Core v1.0.1 — Defensive Security Auditor & Scanner Report Triage Skill (OWASP / ZAP / Burp / Nessus) (/core/agent_ecosystem/defensive_security.py).

Strictly defensive AppSec & DevSecOps auditing:
  1. Local codebase & configuration hardening audit (OWASP Top 10 / CWE mapping + remediation).
  2. Passive HTTP security header & cookie flag posture scoring.
  3. Report ingestion & remediation triage for OWASP ZAP (JSON/XML), Burp Suite (XML), and Nessus (.nessus XML).
  4. Native Agent Skills Standard (SKILL.md) package generator for 1-click activation in Agent Center.
"""

from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any


_CODE_HARDENING_RULES: tuple[tuple[str, str, str, str, re.Pattern[str], str], ...] = (
    (
        "hardcoded_secret",
        "high",
        "CWE-798",
        "A07:2021 Identification & Authentication Failures",
        re.compile(r"""(?i)(?:api_key|secret_key|password|private_key)\s*[:=]\s*['"][A-Za-z0-9_\-/+=]{14,}['"]"""),
        "Move secrets to environment variables or a dedicated secret manager; rotate exposed credentials.",
    ),
    (
        "debug_mode_enabled",
        "medium",
        "CWE-489",
        "A05:2021 Security Misconfiguration",
        re.compile(r"\b(?:DEBUG\s*=\s*True|app\.run\s*\([^)]*debug\s*=\s*True)\b"),
        "Disable DEBUG mode in production configurations and enforce environment-specific settings.",
    ),
    (
        "tls_verification_disabled",
        "high",
        "CWE-295",
        "A02:2021 Cryptographic Failures",
        re.compile(r"\b(?:verify\s*=\s*False|CERT_NONE|rejectUnauthorized\s*:\s*false)\b"),
        "Enable TLS certificate verification using the system CA bundle.",
    ),
    (
        "weak_hash_algorithm",
        "medium",
        "CWE-327",
        "A02:2021 Cryptographic Failures",
        re.compile(r"\bhashlib\.(?:md5|sha1)\s*\("),
        "Use SHA-256/SHA-3 for integrity or Argon2id/PBKDF2/bcrypt for password hashing.",
    ),
    (
        "permissive_cors_wildcard",
        "medium",
        "CWE-942",
        "A05:2021 Security Misconfiguration",
        re.compile(r"""Access-Control-Allow-Origin['"]?\s*[:=,]\s*['"]\*['"]"""),
        "Restrict Access-Control-Allow-Origin to explicit trusted origins rather than '*'.",
    ),
    (
        "unsafe_shell_true",
        "high",
        "CWE-78",
        "A03:2021 Injection",
        re.compile(r"\bsubprocess\.(?:run|Popen|call|check_output)\s*\([^)]*shell\s*=\s*True"),
        "Pass command arguments as a list with shell=False to prevent command injection.",
    ),
    (
        "dynamic_eval_exec",
        "high",
        "CWE-95",
        "A03:2021 Injection",
        re.compile(r"\b(?:eval|exec)\s*\("),
        "Replace eval()/exec() with ast.literal_eval(), JSON parsing, or explicit dispatch tables.",
    ),
    (
        "sql_injection_string_concat",
        "high",
        "CWE-89",
        "A03:2021 Injection",
        re.compile(r"""\.(?:execute|executemany)\s*\(\s*(?:f['"]|['"][^'"]*['"]\s*(?:%|\+|\.format\s*\())""", re.I),
        "Use parameterized SQL queries (e.g., cursor.execute('SELECT ... WHERE id = ?', (user_id,))) instead of string formatting.",
    ),
    (
        "xss_unescaped_dom_sink",
        "high",
        "CWE-79",
        "A03:2021 Cross-Site Scripting (XSS)",
        re.compile(r"""(?:\.innerHTML\s*=|document\.write\s*\(|dangerouslySetInnerHTML|mark_safe\s*\()"""),
        "Use textContent/innerText or a vetted HTML sanitizer (e.g., DOMPurify) and enforce a strict Content-Security-Policy.",
    ),
    (
        "unsafe_deserialization",
        "high",
        "CWE-502",
        "A08:2021 Software & Data Integrity Failures",
        re.compile(r"""\b(?:pickle\.loads?\s*\(|yaml\.load\s*\([^)]*\))"""),
        "Avoid pickle on untrusted data and use yaml.safe_load() or JSON instead.",
    ),
)

_REQUIRED_SECURITY_HEADERS: tuple[tuple[str, str, int, str], ...] = (
    ("content-security-policy", "CWE-79 / XSS Defense", 25, "Add Content-Security-Policy (e.g., default-src 'self'; object-src 'none')."),
    ("strict-transport-security", "CWE-319 / HTTPS Enforcement", 20, "Add Strict-Transport-Security: max-age=31536000; includeSubDomains."),
    ("x-content-type-options", "MIME Sniffing Defense", 15, "Add X-Content-Type-Options: nosniff."),
    ("x-frame-options", "CWE-1021 / Clickjacking Defense", 15, "Add X-Frame-Options: DENY (or CSP frame-ancestors 'none')."),
    ("referrer-policy", "Privacy / Token Leakage Defense", 10, "Add Referrer-Policy: strict-origin-when-cross-origin."),
    ("permissions-policy", "Browser Feature Hardening", 15, "Add Permissions-Policy restricting unused APIs (camera, geolocation, etc.)."),
)


def audit_local_project(project_dir: Path, *, max_files: int = 400) -> dict[str, Any]:
    """Run a strictly defensive static security & configuration hardening audit on a local project directory."""
    root = Path(project_dir).expanduser().resolve()
    if not root.is_dir():
        return {"ok": False, "error": f"Directory not found: {root}"}

    skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build"}
    scan_exts = {".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".yaml", ".yml", ".env", ".cfg", ".ini"}
    findings: list[dict[str, Any]] = []
    scanned = 0

    for p in sorted(root.rglob("*")):
        if scanned >= max_files:
            break
        if not p.is_file() or any(part in skip_dirs for part in p.parts):
            continue
        if p.suffix.lower() not in scan_exts:
            continue
        scanned += 1
        rel = p.relative_to(root).as_posix()
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")[:180_000]
        except Exception:
            continue
        for rule_id, severity, cwe, owasp, pat, fix in _CODE_HARDENING_RULES:
            m = pat.search(text)
            if m:
                line_no = text[: m.start()].count("\n") + 1
                findings.append({
                    "rule": rule_id,
                    "severity": severity,
                    "cwe": cwe,
                    "owasp": owasp,
                    "file": rel,
                    "line": line_no,
                    "remediation": fix,
                })

    counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for f in findings:
        counts[f["severity"]] = counts.get(f["severity"], 0) + 1
    score = max(0, 100 - counts["critical"] * 25 - counts["high"] * 12 - counts["medium"] * 5 - counts["low"] * 2)
    return {
        "ok": True,
        "target": str(root),
        "files_scanned": scanned,
        "hardening_score": score,
        "severity_counts": counts,
        "findings": findings[:100],
    }


def audit_http_headers(headers: dict[str, str]) -> dict[str, Any]:
    """Passive defensive evaluation of HTTP security headers & Set-Cookie flags."""
    norm = {str(k).strip().lower(): str(v).strip() for k, v in (headers or {}).items()}
    score = 0
    passed: list[str] = []
    missing: list[dict[str, str]] = []

    for h_name, purpose, pts, rec in _REQUIRED_SECURITY_HEADERS:
        if norm.get(h_name):
            score += pts
            passed.append(h_name)
        else:
            missing.append({"header": h_name, "purpose": purpose, "remediation": rec})

    cookie_warnings: list[str] = []
    set_cookie = norm.get("set-cookie", "")
    if set_cookie:
        low_c = set_cookie.lower()
        if "httponly" not in low_c:
            cookie_warnings.append("Set-Cookie is missing HttpOnly flag.")
        if "secure" not in low_c:
            cookie_warnings.append("Set-Cookie is missing Secure flag.")
        if "samesite" not in low_c:
            cookie_warnings.append("Set-Cookie is missing SameSite=Lax/Strict attribute.")

    return {
        "ok": True,
        "header_score": score,
        "passed_headers": passed,
        "missing_headers": missing,
        "cookie_warnings": cookie_warnings,
    }


def _norm_severity(raw: str) -> str:
    low = str(raw or "").strip().lower()
    if low in ("4", "critical", "urgent"):
        return "critical"
    if low in ("3", "high"):
        return "high"
    if low in ("2", "medium", "moderate"):
        return "medium"
    if low in ("1", "low"):
        return "low"
    return "info"


def parse_scanner_report(report_text: str, *, scanner: str = "auto") -> dict[str, Any]:
    """Parse exported OWASP ZAP (JSON/XML), Burp Suite (XML), or Nessus (.nessus XML) reports for defensive triage."""
    raw = (report_text or "").strip()
    if not raw:
        return {"ok": False, "error": "Empty scanner report."}

    detected = scanner.lower().strip() or "auto"
    findings: list[dict[str, Any]] = []

    # 1. OWASP ZAP JSON format
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"Invalid JSON report: {exc}"}
        detected = "owasp_zap_json"
        sites = data.get("site", [])
        if isinstance(sites, dict):
            sites = [sites]
        for site in sites:
            for alert in site.get("alerts", []) or []:
                risk = str(alert.get("riskdesc") or alert.get("riskcode") or "info").split()[0]
                findings.append({
                    "scanner": "OWASP ZAP",
                    "title": str(alert.get("name") or alert.get("alert") or "ZAP Alert"),
                    "severity": _norm_severity(risk),
                    "cwe": f"CWE-{alert.get('cweid')}" if alert.get("cweid") else "",
                    "remediation": re.sub(r"<[^>]+>", " ", str(alert.get("solution") or "")).strip()[:400],
                    "target": str(site.get("@name") or ""),
                })
    else:
        # 2. XML formats: Nessus (.nessus), Burp Suite (<issues>), or OWASP ZAP XML (<OWASPZAPReport>)
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            return {"ok": False, "error": f"Invalid XML scanner report: {exc}"}

        tag_low = root.tag.lower()
        if "nessusclientdata" in tag_low or root.find(".//ReportItem") is not None:
            detected = "nessus_xml"
            for item in root.findall(".//ReportItem"):
                sev = _norm_severity(item.attrib.get("severity", "0"))
                findings.append({
                    "scanner": "Nessus",
                    "title": str(item.attrib.get("pluginName") or item.findtext("plugin_name") or "Nessus Finding"),
                    "severity": sev,
                    "cwe": str(item.findtext("cwe") or ""),
                    "remediation": str(item.findtext("solution") or "").strip()[:400],
                    "target": f"{item.attrib.get('port', '')}/{item.attrib.get('protocol', '')}",
                })
        elif tag_low == "issues" or root.find(".//issue") is not None:
            detected = "burp_suite_xml"
            for issue in root.findall(".//issue"):
                findings.append({
                    "scanner": "Burp Suite",
                    "title": str(issue.findtext("name") or "Burp Issue"),
                    "severity": _norm_severity(issue.findtext("severity") or "info"),
                    "cwe": "",
                    "remediation": re.sub(r"<[^>]+>", " ", str(issue.findtext("remediationBackground") or issue.findtext("remediationDetail") or "")).strip()[:400],
                    "target": str(issue.findtext("host") or "") + str(issue.findtext("path") or ""),
                })
        elif "owaspzapreport" in tag_low or root.find(".//alertitem") is not None:
            detected = "owasp_zap_xml"
            for alert in root.findall(".//alertitem"):
                findings.append({
                    "scanner": "OWASP ZAP",
                    "title": str(alert.findtext("name") or alert.findtext("alert") or "ZAP Alert"),
                    "severity": _norm_severity(alert.findtext("riskcode") or "0"),
                    "cwe": f"CWE-{alert.findtext('cweid')}" if alert.findtext("cweid") else "",
                    "remediation": re.sub(r"<[^>]+>", " ", str(alert.findtext("solution") or "")).strip()[:400],
                    "target": str(alert.findtext("uri") or ""),
                })
        else:
            return {"ok": False, "error": f"Unrecognized XML scanner report root tag: <{root.tag}>"}

    sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    findings.sort(key=lambda x: (sev_rank.get(x["severity"], 5), x["title"]))
    counts = {"critical": 0, "high": 0, "medium": 0, "low": 0, "info": 0}
    for f in findings:
        counts[f["severity"]] = counts.get(f["severity"], 0) + 1

    return {
        "ok": True,
        "detected_format": detected,
        "total_findings": len(findings),
        "severity_counts": counts,
        "findings": findings[:150],
    }


def build_defensive_security_skill_zip() -> bytes:
    """Build the native Agent Skills Standard (SKILL.md) ZIP package for Defensive Security Auditor (OWASP/ZAP/Burp/Nessus Triage)."""
    skill_md = """---
name: defensive-security-auditor
description: Enterprise defensive AppSec & hardening skill for OWASP Top 10 code audits, passive HTTP header scoring, and OWASP ZAP / Burp Suite / Nessus report triage and remediation.
license: Apache-2.0
compatibility: OmniEdge-Nexus / Veltn-Core v1.0.1+
allowed-tools: [ast_inspect, static_audit, report_triage]
---

# Defensive Security Auditor & Hardening Skill

## Purpose
Act as a senior **Defensive Application Security (AppSec) Engineer**. Protect the user's own applications, servers, and configurations from common vulnerabilities and misconfigurations.

## Core Capabilities (Strictly Defensive)
1. **Static Code & Config Hardening:** Audit local source code for OWASP Top 10 weaknesses (hardcoded secrets, disabled TLS verification, weak hashing, debug mode in production, permissive CORS, unsafe command invocation).
2. **Passive Security Header & Cookie Posture:** Evaluate `Content-Security-Policy`, `Strict-Transport-Security`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, and `Set-Cookie` (`HttpOnly`, `Secure`, `SameSite`).
3. **OWASP ZAP / Burp Suite / Nessus Report Triage:** Parse exported JSON/XML/`.nessus` scan reports from the user's authorized scans, deduplicate findings, rank by severity (Critical -> Low), map to CWE/OWASP, and produce concrete code/config patches.
4. **Dependency & SBOM Hygiene:** Review `requirements.txt`, `package.json`, and `sbom.json` for unpinned or risky packages.

## Hard Safety Boundaries
- Never generate exploit payloads, weaponized scripts, brute-force attacks, or unauthorized scans against third-party targets.
- Focus exclusively on defensive analysis, vulnerability explanation, configuration hardening, and patch verification.
"""
    owasp_ref = """# OWASP Top 10 Defensive Hardening Checklist
1. **A01 Broken Access Control:** Enforce server-side RBAC on every endpoint; deny by default.
2. **A02 Cryptographic Failures:** Enforce TLS 1.2+, enable certificate verification, use Argon2id/PBKDF2/SHA-256.
3. **A03 Injection:** Use parameterized SQL queries and argument-list subprocess execution (`shell=False`).
4. **A05 Security Misconfiguration:** Disable debug mode, set strict CSP/HSTS/X-Frame-Options, lock down CORS.
5. **A06 Vulnerable Components:** Pin dependency versions and audit regularly with `pip-audit` / `npm audit`.
6. **A07 Auth Failures:** Enforce strong password hashing, rate limiting, and `HttpOnly; Secure; SameSite` cookies.
"""
    scanners_ref = """# Integrating OWASP ZAP, Burp Suite & Nessus Reports
1. Run your authorized scan on your own staging/local environment using OWASP ZAP, Burp Suite, or Nessus.
2. Export the scan results:
   - **OWASP ZAP:** Report -> Generate Traditional JSON or XML Report.
   - **Burp Suite:** Target/Dashboard -> Report selected issues -> XML.
   - **Nessus:** Export -> Nessus (`.nessus` XML).
3. Paste or upload the exported report into **Agent Center -> Security & Permissions -> Defensive Audit & Scanner Triage** to get a prioritized OWASP/CWE remediation plan.
"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("defensive-security-auditor/SKILL.md", skill_md.encode("utf-8"))
        zf.writestr("defensive-security-auditor/references/owasp_hardening_checklist.md", owasp_ref.encode("utf-8"))
        zf.writestr("defensive-security-auditor/references/zap_burp_nessus_integration.md", scanners_ref.encode("utf-8"))
    return buf.getvalue()
