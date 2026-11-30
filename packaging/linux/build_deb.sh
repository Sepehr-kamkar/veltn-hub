#!/usr/bin/env bash
set -euo pipefail
PKG="dist/veltn-core_1.0.1_amd64"
mkdir -p "$PKG/DEBIAN" "$PKG/opt/veltn-core"
cat > "$PKG/DEBIAN/control" << 'CTL'
Package: veltn-core
Version: 1.0.1
Architecture: amd64
Maintainer: Veltn Maintainers
Description: Veltn Core local-first multilingual AI runtime
CTL
cp -r core ui cli native locales requirements.txt "$PKG/opt/veltn-core/"
echo "Debian staging tree prepared at $PKG (run dpkg-deb --build $PKG)"
