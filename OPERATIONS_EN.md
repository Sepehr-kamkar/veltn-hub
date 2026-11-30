# OmniEdge-Nexus v2.3.0 Operations Guide

## 1. Installation & Startup
```bash
pip install omniedge_nexus-2.3.0-py3-none-any.whl
omniedge --status --data-dir ~/.omniedge_nexus
omniedge --ui --port 8787
```

## 2. Work Hierarchy & User Workflows
- **Workspaces**: Strict server-side authorization boundary (`ws:<username>` private; shared workspaces managed via `/api/admin/workspaces/members` grant/revoke).
- **Projects**: Group chats, authorized local repositories, tasks, and artifacts (`/api/projects`).
- **Durable Tasks & Cursor Events**: Launch via `/api/plan` or `--plan`, reconnect via `GET /api/jobs/<id>/events?after_seq=<cursor>`, steer mid-flight via `POST /api/jobs/steer`, pause/resume/cancel via `/api/jobs/{pause,resume,cancel}`, and download verified diff artifacts via `/api/artifacts/<id>/download`.

## 3. Specialized Agents & System Work
- **Agents**: `coordinator`, `coding`, `test`, `review`, `math_data`, `documentation` (`--agents` or `GET /api/agents`).
- **System Work**: Isolated `ws:system_work` workspace for administrators (`GET /api/admin/system-work`), deduplicating findings, running baseline vs. candidate on held-out checks in an isolated worker, and activating only preauthorized `skills/` targets with durable `.bak` backup and automatic rollback.

## 4. Target Host Validation (Windows 11 Pro / RTX 5070 Ti / Docker)
```powershell
ollama run qwen2.5:14b-instruct-q4_K_M
$env:OMNIEDGE_LOCAL_URL="http://127.0.0.1:11434/api/generate"
omniedge --ui --port 8787
```
```bash
docker build -t omniedge-nexus:2.3.0 .
```
