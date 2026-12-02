#!/usr/bin/env bash
set -euo pipefail
APPDIR="dist/VeltnCore.AppDir"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/veltn"
cp -r core ui cli native locales requirements.txt "$APPDIR/usr/share/veltn/"
cat > "$APPDIR/AppRun" << 'APP'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "$0")")"
exec python3 -m cli.main --host 127.0.0.1 --port 8787 "$@"
APP
chmod +x "$APPDIR/AppRun"
echo "AppDir prepared at $APPDIR (run appimagetool $APPDIR to emit .AppImage)"
