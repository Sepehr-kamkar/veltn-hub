# Veltn-Core Troubleshooting

- **Voice dependencies missing**: Run `pip install -r requirements-voice.txt` or trigger first-use auto-install via Voice settings.
- **Docker updates not appearing**: Ensure `docker-compose.yml` does not mount a volume over `/app` and keeps state only under `VELTN_DATA_DIR=/app/data`.
- **Diagnostics Bundle**: Export structured traces and logs using `core.veltn_observability.export_diagnostics_bundle`.
- **Policy Mode**: Default is `"open"`. Switch to `"standard"` via UI Settings or `POST /api/veltn/settings` with `{"policy_mode": "standard"}`.

## First-Run Device Identity & Admin Credential Reset (`v1.0.3+`)
- On first startup of `v1.0.3+`, `core/identity_reset.py` inspects `VELTN_DATA_DIR` (default `data/`).
- If `device_identity.json` or `omniedge_auth.db` was created before `1.0.3` (or is flagged `"shipped": true`), Veltn automatically regenerates a unique cryptographic `device_id` + private seed, clears stale sessions, rotates master admin bootstrap credentials, and surfaces a notice via `/api/status` (`identity_reset_notice`).
- **Manual reset**: Stop Veltn, delete `data/device_identity.json` and `data/identity_reset_state.json` (and optionally `data/omniedge_auth.db`), then restart Veltn to generate fresh keys.
