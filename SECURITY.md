# Security Policy

## Deployment Modes

- **Local Workstation (Default):** `policy_mode = "open"` enables local shell execution, auto-installers, and self-upgrade for single-user desktop convenience on `127.0.0.1`.
- **LAN / Shared / Docker Deployment:** Switch **Settings -> Permissions -> Policy Mode** to **`Standard (Guarded)`**, enable HTTPS (`VELTN_HTTPS=1`), and never expose port `8787` directly to the public internet without a reverse proxy and strong admin credentials.

## Reporting a Vulnerability

Please report security issues privately to the repository maintainer via GitHub Security Advisories rather than opening a public issue with exploit details.
