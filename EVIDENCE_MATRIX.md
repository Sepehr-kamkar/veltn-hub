# OmniEdge-Nexus v2.3.0 Acceptance Evidence Matrix

| Gate | Requirement | Execution Type | Verification Evidence |
| --- | --- | --- | --- |
| Gate 1 | Build wheel, install clean, run CLI outside source tree | Live Wheel + CLI (`/tmp`) | `omniedge_nexus-2.3.0-py3-none-any.whl` installed read-only; `cli.main --status`, `--agents`, `--query` passed from `/tmp`. |
| Gate 2 | Create project & task via UI, reconnect & resume events by cursor | Live HTTP Integration (`test_v2_3_acceptance.py`) | `POST /api/projects`, `POST /api/plan`, `GET /api/jobs/<id>/events?after_seq=...` passed. |
| Gate 3 | Multi-agent task (Coordinator, Coding, Test, Review) + artifact | Live Engine + Worker (`test_v2_3_acceptance.py`) | Distinct attempts recorded; `diff` artifact persisted & downloadable. |
| Gate 4 | Dependency DAG & parallel/delegation budget limits | Deterministic Unit + Integration (`test_v2_3_acceptance.py`) | Circular DAG raises `ValueError`; over-budget delegation raises `BUDGET_EXCEEDED`. |
| Gate 5 | User steering invalidates stale output & records revision | Live HTTP Integration (`test_v2_3_acceptance.py`) | `POST /api/jobs/steer` incremented revision to `2`, reset verification, emitted `user_steering` event. |
| Gate 6 | Parent cancellation cascades to child; idempotency prevents dupes | Integration (`test_v2_3_acceptance.py`) | `cancel_job` cancelled `parent_p` and `child_c`; `idempotency_key` reused completed job. |
| Gate 7 | Cross-user isolation & revoked workspace membership | Live HTTP Integration (`test_v2_3_acceptance.py`) | Grant -> `200 OK`; Revoke -> immediate `403 FORBIDDEN`. |
| Gate 8 | Model-driven coding with failed attempt, repair, & diff | Simulated Model Callback + Real `unittest` Worker (`test_v2_2_challenge.py`) | Attempt 1 failed test; attempt 2 repaired & passed; `MODEL_UNAVAILABLE` when `model_fn=None`. Live LLM run pending RTX 5070 Ti host. |
| Gate 9 | System Work skill improvement, dedup, scope guard, & rollback | Real Worker + File Backup (`test_v2_3_acceptance.py`) | Out-of-scope blocked; approved `skills/clean.py` promoted; duplicate skipped; failed health check rolled back. |
| Gate 10 | Expanded math (`102010000`, `8/3`, domains, exclusions, partial) | Live SymPy + Worker (`test_v2_2_challenge.py`) | `10100` rejected for square-chain; `8/3` verified; partial clause -> `PARTIALLY_COMPLETED`. |
| Gate 11 | Streaming terminal states, no-model `MODEL_UNAVAILABLE`, offline | Live HTTP SSE + CLI (`test_v2_1_release.py`) | `event: done` & `event: error` handled; offline non-math exits `1` with `MODEL_UNAVAILABLE`. |
| Gate 12 | Docker bind, host reachability, RTX 5070 Ti GPU inference | **Pending Target Host** | `docker` and `ollama`/GPU not present in offline Linux sandbox. |
