# Installing & Uninstalling Veltn-Core (`v1.0.6`)

## Windows (NSIS Installer / Portable)
- **Install:** Download `veltn-installer-windows-latest` from GitHub Releases, run the NSIS installer (`packaging/windows/veltn.nsi`) or unzip `Veltn-Core-v1.0.6.zip` and double-click `Start_Veltn.cmd`.
- **Uninstall:** Open **Settings → Apps → Veltn** and click **Uninstall** (or run `Uninstall.exe` in the install folder). To remove local state, optionally delete `%USERPROFILE%\.veltn` and the `data\` folder.

## macOS (`.app` / `.dmg` / Portable)
- **Install:** Download `veltn-installer-macos-latest` from GitHub Releases, drag `Veltn.app` to `/Applications`, or unzip `Veltn-Core-v1.0.6.zip` and double-click `Start_Veltn.command`.
- **Uninstall:** Drag `Veltn.app` from `/Applications` to the Trash. To remove local state, optionally delete `~/.veltn` and `~/Library/Application Support/Veltn`.

## Linux (AppImage / `.deb` / Portable)
- **Install (`.deb`):** `sudo dpkg -i veltn-core_*.deb` (built via `packaging/linux/build_deb.sh`).
- **Install (AppImage):** `chmod +x Veltn-Core-*.AppImage && ./Veltn-Core-*.AppImage` (built via `packaging/linux/build_appimage.sh`).
- **Install (Portable):** Unzip `Veltn-Core-v1.0.6.zip` and run `./start_veltn.sh`.
- **Uninstall (`.deb`):** `sudo apt remove veltn-core` (or `sudo dpkg -r veltn-core`). To remove local state, optionally delete `~/.veltn` and your `VELTN_DATA_DIR`.
