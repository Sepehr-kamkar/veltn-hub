# OmniEdge-Nexus Release Signing Procedure

This sandbox does not hold authorized production code-signing or release-signing keys, so all release artifacts (`RELEASE_MANIFEST_v3_7.json`, `omniedge_nexus-3.7.0-py3-none-any.whl`, `omniedge_nexus_v3_7_release.zip`, and `OmniEdge-Nexus-Setup.exe` when compiled on Windows 11) are **unsigned** until signed with authorized credentials.

## 1. Windows Installer (`OmniEdge-Nexus-Setup.exe`) Authenticode Signing
On an authorized Windows build host with your EV/OV code-signing certificate:
```powershell
signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a OmniEdge-Nexus-Setup.exe
signtool verify /pa /v OmniEdge-Nexus-Setup.exe
```

## 2. Release Manifest Ed25519 Signing
Sign `RELEASE_MANIFEST_v3_7.json` using your authorized offline release key and update `SHA256SUMS.txt` after signing `OmniEdge-Nexus-Setup.exe`:
```bash
openssl pkeyutl -sign -inkey release_signing_private.pem -rawin -in RELEASE_MANIFEST_v3_7.json -out RELEASE_MANIFEST_v3_7.sig
sha256sum OmniEdge-Nexus-Setup.exe omniedge_nexus-3.7.0-py3-none-any.whl omniedge_nexus_v3_7_release.zip RELEASE_MANIFEST_v3_7.json > SHA256SUMS.txt
```
