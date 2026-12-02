# Profile A: Static Bootstrap Mirror (`/.well-known/omniedge/bootstrap.json`)

This profile lets any ordinary website (cPanel, WordPress, Apache, Nginx, Cloudflare Pages, GitHub Pages, or S3) act as a read-only OmniEdge bootstrap mirror without running Python, Docker, or a relay process.

## Setup Steps

1. Generate an operator Ed25519 keypair (keep `private_key_hex` offline/secret; ship ONLY `public_key_hex` to clients):
   ```bash
   omniedge-manifest keygen --signer-id omniedge-root-v1 --out operator_keypair.json
   ```
2. Generate and sign `bootstrap.json` with your real VPS seed IP(s) and HTTPS relay URL:
   ```bash
   omniedge-manifest generate \
     --network-id omniedge-prod-v1 \
     --version 1 \
     --ttl-seconds 86400 \
     --signer-id omniedge-root-v1 \
     --seed 198.51.100.10:41001 \
     --seed "[2001:db8::10]:41001" \
     --relay https://relay.example.com/omniedge/relay \
     --signing-private-key "<OPERATOR_ED25519_PRIVATE_KEY_HEX>" \
     --out .well-known/omniedge/bootstrap.json
   ```
3. Upload `.well-known/omniedge/bootstrap.json` to your website document root so it is reachable at:
   `https://<your-domain>/.well-known/omniedge/bootstrap.json`
4. Rotate before `ttl_seconds` expires (keeping overlapping old & new endpoints during migration):
   ```bash
   omniedge-manifest rotate .well-known/omniedge/bootstrap.json --signing-private-key "<OPERATOR_ED25519_PRIVATE_KEY_HEX>"
   ```

## Security Notes
- Never upload `operator_keypair.json` or `--signing-private-key` to the web server.
- Clients reject manifests with invalid Ed25519 signatures, revoked `signer_id`, expired TTLs, downgraded `version`, or DNS hostnames inside `seeds` when strict DNS-free mode is enabled.
