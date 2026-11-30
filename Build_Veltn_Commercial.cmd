@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   Veltn Commercial Closed-Source Builder (Python -^> C -^> .exe)
echo ============================================================
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python 3.10+ is required on the build machine.
  pause
  exit /b 1
)
python -c "import nuitka" >nul 2>nul
if errorlevel 1 (
  echo Installing Nuitka compiler on build machine...
  python -m pip install --upgrade nuitka ordered-set zstandard
)
python scripts\build_closed_source_release.py
pause
