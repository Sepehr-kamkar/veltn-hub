$ErrorActionPreference = "Stop"
$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DataDir = Join-Path $env:LOCALAPPDATA "OmniEdge-Nexus\Data"
$ModelsDir = Join-Path $env:LOCALAPPDATA "OmniEdge-Nexus\Models"
$LogsDir = Join-Path $env:LOCALAPPDATA "OmniEdge-Nexus\Logs"
New-Item -ItemType Directory -Force -Path $DataDir, $LogsDir | Out-Null

$PyExe = Join-Path $AppDir "python\pythonw.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = Join-Path $AppDir "python\python.exe"
}

$LogFile = Join-Path $LogsDir "launcher.log"
Start-Process -FilePath $PyExe -ArgumentList "-m cli.main --desktop --data-dir `"$DataDir`" --models-dir `"$ModelsDir`"" -WorkingDirectory $AppDir -WindowStyle Hidden -RedirectStandardError $LogFile
