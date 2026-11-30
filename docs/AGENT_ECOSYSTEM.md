# Universal Agent & Skills Manager (`docs/AGENT_ECOSYSTEM.md`)

**OmniEdge-Nexus – Enterprise Agent Ecosystem** natively integrates universal AI agent, skill, workflow, and tool package management inside Veltn-Core v1.0.0 without duplicating the Agent Runtime, Task Engine, Model Registry, or Workspace architecture.

## 1. Architecture & Storage Layout

All ecosystem state is stored under `<VELTN_DATA_DIR>/agent_ecosystem/` (cross-platform on Windows, Linux, and macOS):

```
agent_ecosystem/
  registry/ecosystem.db    # Persistent SQLite registry (packages, user states, skills, versions, executions, security audit)
  agents/                  # Extracted agent packages
  skills/                  # Shared Agent Skills (attached to multiple agents without duplicating files)
  workflows/               # Workflow packages
  packages/                # Original uploaded/downloaded ZIP archives + mixed/tool packages
  cache/                   # Preview staging & version rollback backups
  logs/                    # Execution & diagnostic logs
  quarantine/              # Temporary sandbox extraction before explicit user confirmation
  environments/            # Isolated dependency staging
```

## 2. Supported Package Standards

- **Agent Skills Standard (`SKILL.md`)** with YAML frontmatter validation (`name`, `description` required; `license`, `compatibility`, `metadata`, `allowed-tools` supported) and **3-Stage Progressive Disclosure**:
  1. Stage 1: `name` + `description` indexed in SQLite registry.
  2. Stage 2: `SKILL.md` instructions loaded only when a task activates the skill.
  3. Stage 3: `references/`, `assets/`, and `scripts/` loaded lazily on demand.
- **`AGENTS.md`, `CLAUDE.md`, `SOUL.md`, `SYSTEM.md`, `MEMORY.md`, `TOOLS.md`** instruction packages.
- **`agent.yaml` / `agent.json` / `manifest.json`** custom OmniEdge agent packages.
- **`workflow.yaml` / `workflow.json`** multi-agent workflow packages.
- **`mcp.json` / `mcp_servers.json`** MCP tool server manifests.
- Unrecognized archives are classified as `unknown` and rejected rather than silently installed.

## 3. Security Architecture

Every imported package is treated as untrusted:
- **Archive Security (`core/agent_ecosystem/security.py`):** Blocks ZIP path traversal (`..`, absolute paths), Unix symlinks, zip bombs (uncompressed size, compression ratio, file count, nested archive limits), and flags suspicious executables.
- **GitHub & URL Security:** Enforces HTTPS-only, blocks localhost/private/link-local/reserved IPs (SSRF protection), pins imported versions to GitHub commit SHAs, and supports private repo Bearer tokens without writing tokens to package directories.
- **Static Package Scan:** Detects hardcoded API keys/secrets, dangerous commands (`rm -rf /`, `curl | sh`, reverse shells, privilege escalation), required permissions, and computes a deterministic SHA-256 directory integrity hash. Imported scripts are **never** executed during installation.

## 4. REST API Endpoints (`/api/ecosystem/*`)

- `GET /api/ecosystem/overview` — Dashboard summary, counts by type/category, recent executions & audits.
- `GET /api/ecosystem/packages` — Paginated, filterable, sortable package list with per-user resolved activation state.
- `GET /api/ecosystem/executions` — Structured agent & workflow execution history.
- `GET /api/ecosystem/audit` — Security audit trail.
- `GET /api/ecosystem/categories` — All 18 enterprise categories.
- `POST /api/ecosystem/import/preview-zip` — Quarantine, scan, detect duplicates, and return Import Preview.
- `POST /api/ecosystem/import/preview-github` — Fetch public/private repo (branch/tag/commit/subdir), pin commit SHA, and return Import Preview.
- `POST /api/ecosystem/import/confirm` — Explicitly confirm and install a previewed package.
- `POST /api/ecosystem/packages/action` — `enable`, `disable`, `restart`, `configure`, `assign_skill`, `unassign_skill`, `update_categories`, `rollback`, `uninstall`.
- `POST /api/ecosystem/execute` — Execute an enabled agent with model policy (`default` | `user` | `agent` | `auto`) and progressive skill loading.
- `POST /api/ecosystem/workflows/execute` — Execute sequential, parallel, conditional, and human-approval multi-agent workflows.
