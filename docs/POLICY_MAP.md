# Veltn-Core v1.0.0 — Policy & Self-Imposed Limits Map (`docs/POLICY_MAP.md`)

This document inventories every self-imposed limit across Veltn-Core and specifies its exact behavior under `policy_mode = "open"` (default) vs. `policy_mode = "standard"`.

| # | File / Subsystem | Setting / Mechanism | `policy_mode = "standard"` | `policy_mode = "open"` (Default) |
|---|---|---|---|---|
| 1 | `deployment_policy.json` | `max_memory_mb`, `max_cpu_seconds_per_task`, `max_cloud_tokens_per_day`, `max_daily_spend_usd` | Enforced caps (`2048 MB`, `5–10s`, `100,000 tokens/day`, `$5.00/day`) | `0` / `null` = **Unlimited** (no artificial cap) |
| 2 | `core/default_policy.json` | `allowed_domains`, `protected_paths`, `allow_host_privilege_escalation` | Domain list + protected paths (`firewall/`, `core/policy.py`, `deployment_policy.json`) + `false` | `allowed_domains: ["*"]` (wildcard allows all hosts), `protected_paths: []`, `allow_host_privilege_escalation: true` |
| 3 | `core/policy.py` | `DeploymentPolicy` defaults & `open_mode()` / `standard_mode()` | Standard guarded defaults | `DeploymentPolicy.open_mode(workspace_root)` removes numeric, domain, and path limits |
| 4 | `firewall/supervisor.py` | `IndependentSupervisor.check_network_access`, `authorize_cloud_usage`, `check_write_access` | Blocks unlisted domains, blocks over-budget cloud calls, blocks protected paths | `"*"` in `allowed_domains` allows any host; `<= 0` limits are unlimited; empty `protected_paths` allows writes |
| 5 | `firewall/supervisor.py` | `PromptFirewall.inspect_input` & `inspect_code` | Hard-blocks matched injection / dangerous code patterns (`allowed=False`) | **Warn-only** (`warn_only=True`): logs + returns `allowed=True` with `[WARN-ONLY]` note, never blocks |
| 6 | `firewall/hallucination_shield.py` | `HallucinationShield.verify` | Fails (`passed=False`) on low confidence / syntax warnings | **Warn-only** (`warn_only=True`): records warnings for UI/audit, always returns `passed=True` |
| 7 | `core/veltn_guardrails.py` | `OutputHallucinationGuard.sanitize` | Strips stray tokens / fake links / false offline refusals | **Warn-only** option preserves content while recording diagnostic notes |
| 8 | `sandbox/executor.py` | `SandboxExecutor` (`RLIMIT_CPU`, `RLIMIT_AS`, `FORBIDDEN_NET_MODULES`, stripped env) | Enforces rlimits, blocks network modules, strips environment variables | Unlimited CPU/RAM when `<= 0`; runs with user privileges & full environment in open mode |
| 9 | `compute/adaptive_admission.py` | `AdaptiveAdmissionController` (`os_ram_headroom_mb`, `high_water_cpu_pct`, `cooldown_seconds`) | Defers/rejects background jobs on headroom/CPU thresholds | `open_mode=True` admits tasks immediately without throttling |

## External Provider Policy Respect
Veltn **never** spoofs, obfuscates, or evades the content policies of external providers (OpenAI, Anthropic, Google, etc.). Instead:
- Every response displays which provider/model answered (`actual_provider` / `actual_model`).
- If an external provider returns a refusal, Veltn displays the refusal **as-is** and offers a one-click **"🔄 Retry with Local Model"** button (running on `llama.cpp`, `Ollama`, `LM Studio`, `vLLM`, or a user-configured Custom OpenAI-Compatible endpoint) without rewording the user's prompt.
