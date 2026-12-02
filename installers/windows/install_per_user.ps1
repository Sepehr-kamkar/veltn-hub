# Per-user Windows 11 installer for OmniEdge-Nexus v2.7.0 (no administrator privileges required)
$ErrorActionPreference = "Stop"
$InstallRoot = Join-Path $env:LOCALAPPDATA "OmniEdgeNexus"
$DataRoot = Join-Path $env:USERPROFILE ".omniedge_nexus"
New-Item -ItemType Directory -Force -Path $InstallRoot | Out-Null
New-Item -ItemType Directory -Force -Path $DataRoot | Out-Null

# Copy launcher into installed directory so deleting the downloaded installer never breaks the shortcut
Copy-Item -Force (Join-Path $PSScriptRoot "OmniEdgeNexus.bat") (Join-Path $InstallRoot "OmniEdgeNexus.bat")
$EmbedDir = Join-Path $PSScriptRoot "python-embed"
if (Test-Path $EmbedDir) {
    Copy-Item -Recurse -Force $EmbedDir (Join-Path $InstallRoot "python-embed")
}

$Wheel = Get-ChildItem -Path $PSScriptRoot -Filter "omniedge_nexus-*.whl" | Select-Object -First 1
if (-not $Wheel) { $Wheel = Get-ChildItem -Filter "omniedge_nexus-*.whl" | Select-Object -First 1 }
$PyBin = Join-Path $InstallRoot "python-embed\python.exe"
if (-not (Test-Path $PyBin)) { $PyBin = "python" }
if ($Wheel) {
    & $PyBin -m pip install --upgrade --no-deps --target (Join-Path $InstallRoot "site") $Wheel.FullName
}

$StartMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\OmniEdge-Nexus.lnk"
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($StartMenu)
$Shortcut.TargetPath = (Join-Path $InstallRoot "OmniEdgeNexus.bat")
$Shortcut.WorkingDirectory = $InstallRoot
$Shortcut.Description = "OmniEdge-Nexus Local AI Workspace"
$Shortcut.Save()
Write-Host "Installed OmniEdge-Nexus per-user to $InstallRoot (data preserved in $DataRoot)."
