$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $Root "..\..")

# 1. Read single version source from core/version.py
$VersionLine = Select-String -Path (Join-Path $RepoRoot "core\version.py") -Pattern 'VERSION\s*=\s*"([^"]+)"'
if (-not $VersionLine) { throw "Failed to read VERSION from core/version.py" }
$AppVersion = $VersionLine.Matches[0].Groups[1].Value

# 2. Build explicit wheel (clean dist first; fail fast)
$DistDir = Join-Path $RepoRoot "dist"
if (Test-Path $DistDir) { Remove-Item -Recurse -Force $DistDir }
python -m pip wheel $RepoRoot --no-build-isolation --no-deps -w $DistDir
if ($LASTEXITCODE -ne 0) { throw "Wheel build failed." }

$WhlName = "omniedge_nexus-$AppVersion-py3-none-any.whl"
$WhlPath = Join-Path $DistDir $WhlName
if (-not (Test-Path $WhlPath)) { throw "Expected wheel not found: $WhlPath" }
$WhlHash = (Get-FileHash $WhlPath -Algorithm SHA256).Hash.ToLower()
Write-Host "Verified wheel: $WhlName ($WhlHash)"

# 3. Verify embedded Python 3.11.9 x64 archive SHA-256 before extraction
$Staging = Join-Path $Root "staging_app"
if (Test-Path $Staging) { Remove-Item -Recurse -Force $Staging }
$PyDir = Join-Path $Staging "python"
New-Item -ItemType Directory -Force -Path $PyDir | Out-Null

$PyZip = Join-Path $Root "python-3.11.9-embed-amd64.zip"
$PyUrl = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip"
$ExpectedPySha256 = "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"
if (-not (Test-Path $PyZip)) {
    Invoke-WebRequest -Uri $PyUrl -OutFile $PyZip
}
$ActualPyHash = (Get-FileHash $PyZip -Algorithm SHA256).Hash.ToLower()
if ($ActualPyHash -ne $ExpectedPySha256) {
    throw "Embedded Python SHA-256 mismatch: got $ActualPyHash, expected $ExpectedPySha256"
}
Expand-Archive -Path $PyZip -DestinationPath $PyDir -Force

# 4. Install exact verified wheel + pinned core dependencies into staging_app\site-packages
$SitePkg = Join-Path $Staging "site-packages"
python -m pip install --no-deps --target $SitePkg $WhlPath
if ($LASTEXITCODE -ne 0) { throw "Failed to stage wheel." }
python -m pip install --target $SitePkg --python-version 3.11 --only-binary=:all: --platform win_amd64 "sympy>=1.12" "cryptography>=38.0"
if ($LASTEXITCODE -ne 0) { throw "Failed to stage core dependencies." }

# Configure python311._pth so embedded Python imports ..\site-packages from any CWD
$PthFile = Join-Path $PyDir "python311._pth"
Set-Content -Path $PthFile -Value @("python311.zip", ".", "..\site-packages", "import site") -Encoding ASCII

# 5. Smoke-test embedded Python outside source tree with system Python removed from PATH
$SavedPath = $env:PATH
try {
    $env:PATH = "$PyDir;$env:SystemRoot\System32"
    & (Join-Path $PyDir "python.exe") -c "import core.orchestrator, model_lab.lab; print('EMBEDDED_OK')"
    if ($LASTEXITCODE -ne 0) { throw "Embedded Python import smoke test failed." }
} finally {
    $env:PATH = $SavedPath
}

# 6. Copy launcher and compile OmniEdge-Nexus-Setup.exe with single version source
makensis.exe "/DAPP_VERSION=$AppVersion" (Join-Path $Root "omniedge_setup.nsi")
if ($LASTEXITCODE -ne 0) { throw "NSIS compilation failed." }
Get-FileHash (Join-Path $Root "OmniEdge-Nexus-Setup.exe") -Algorithm SHA256 | Format-List
