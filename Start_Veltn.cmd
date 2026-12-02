@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
title Veltn v1.1.3 Launcher

echo ============================================================
echo   Veltn v1.1.3 - Unified Sovereign AI Engine
echo ============================================================
echo.
echo [1/4] Checking for real Python 3.11+...
set "PY_EXE="

where py >nul 2>nul
if errorlevel 1 goto try_where_python
py -3 -c "import sys; print(sys.executable)" > "%TEMP%\veltn_py_cand.txt" 2>nul
if exist "%TEMP%\veltn_py_cand.txt" (
    set /p PY_CAND=<"%TEMP%\veltn_py_cand.txt"
    del /f /q "%TEMP%\veltn_py_cand.txt" >nul 2>nul
    call :check_py "%PY_CAND%"
)
if defined PY_EXE goto python_ready

:try_where_python
where python > "%TEMP%\veltn_where_py.txt" 2>nul
if not exist "%TEMP%\veltn_where_py.txt" goto try_standard_paths
for /f "usebackq delims=" %%P in ("%TEMP%\veltn_where_py.txt") do call :check_py "%%P"
del /f /q "%TEMP%\veltn_where_py.txt" >nul 2>nul
if defined PY_EXE goto python_ready

:try_standard_paths
call :check_py "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
call :check_py "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
call :check_py "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
call :check_py "C:\Python313\python.exe"
call :check_py "C:\Python312\python.exe"
call :check_py "C:\Python311\python.exe"
call :check_py "%ProgramFiles%\Python313\python.exe"
call :check_py "%ProgramFiles%\Python312\python.exe"
call :check_py "%ProgramFiles%\Python311\python.exe"
call :check_py "%USERPROFILE%\miniconda3\python.exe"
call :check_py "%USERPROFILE%\anaconda3\python.exe"
if defined PY_EXE goto python_ready

echo [Auto-Setup] Real Python 3.11+ not found. Trying automatic install...
where winget >nul 2>nul
if errorlevel 1 goto try_direct_download
winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
call :check_py "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
call :check_py "%ProgramFiles%\Python312\python.exe"
if defined PY_EXE goto python_ready

:try_direct_download
echo [Auto-Setup] Downloading Python 3.12 installer from python.org...
set "PY_INST=%TEMP%\veltn_python_312.exe"
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.7/python-3.12.7-amd64.exe' -OutFile '%PY_INST%'"
if not exist "%PY_INST%" goto python_missing
echo [Auto-Setup] Installing Python 3.12 silently, please wait ~30 seconds...
"%PY_INST%" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0
del /f /q "%PY_INST%" >nul 2>nul
call :check_py "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PY_EXE goto python_ready

:python_missing
echo.
echo [ERROR] Real Python 3.11+ could not be found or installed automatically.
echo Please download Python 3.12 from https://www.python.org/downloads/
echo Check "Add python.exe to PATH" during setup, then run Start_Veltn.cmd again.
echo.
pause
exit /b 1

:python_ready
echo Using Python: "%PY_EXE%"

echo [2/4] Checking Veltn Native C Kernel (ABI 1100)...
if exist "native\veltn_core.dll" goto skip_c_build
if not exist "native\veltn_core.c" goto skip_c_build
set "CC_EXE="
where gcc >nul 2>nul
if not errorlevel 1 set "CC_EXE=gcc"
if not defined CC_EXE if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\gcc.exe" set "CC_EXE=%LOCALAPPDATA%\Microsoft\WinGet\Links\gcc.exe"
if not defined CC_EXE if exist "C:\mingw64\bin\gcc.exe" set "CC_EXE=C:\mingw64\bin\gcc.exe"
if not defined CC_EXE if exist "%ProgramFiles%\LLVM\bin\clang.exe" set "CC_EXE=%ProgramFiles%\LLVM\bin\clang.exe"
if defined CC_EXE goto compile_c_kernel

where winget >nul 2>nul
if errorlevel 1 goto skip_c_build
echo [Auto-Setup] Installing WinLibs GCC via winget to enable 168x C-ABI1100 native kernel...
winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT --silent --accept-package-agreements --accept-source-agreements
if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\gcc.exe" set "CC_EXE=%LOCALAPPDATA%\Microsoft\WinGet\Links\gcc.exe"
if not defined CC_EXE for /d %%D in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\BrechtSanders.WinLibs*") do if exist "%%D\mingw64\bin\gcc.exe" set "CC_EXE=%%D\mingw64\bin\gcc.exe"
if not defined CC_EXE where gcc >nul 2>nul && set "CC_EXE=gcc"
if not defined CC_EXE goto skip_c_build

:compile_c_kernel
echo [Veltn Native] Compiling standalone native\veltn_core.dll using "%CC_EXE%"...
"%CC_EXE%" -O3 -march=native -ffast-math -funroll-loops -shared -static-libgcc native\veltn_core.c -lm -o native\veltn_core.dll
if errorlevel 1 "%CC_EXE%" -O3 -shared native\veltn_core.c -lm -o native\veltn_core.dll
if exist "native\veltn_core.dll" echo [Veltn Native] C-ABI1100 kernel compiled successfully!

:skip_c_build
echo [3/4] Checking Python dependencies from requirements.txt...
"%PY_EXE%" -c "import numpy, cryptography, sympy, edge_tts, docx, openpyxl, pypdf, PIL" >nul 2>nul
if not errorlevel 1 goto deps_ready

echo [Auto-Setup] Installing Python dependencies (plain -^> --user -^> .venv)...
"%PY_EXE%" -m pip --version >nul 2>nul
if errorlevel 1 "%PY_EXE%" -m ensurepip --upgrade

"%PY_EXE%" -m pip install --prefer-binary --no-warn-script-location -r requirements.txt
if not errorlevel 1 goto deps_ready

echo [Auto-Setup] Plain pip install returned an error. Retrying with --user...
"%PY_EXE%" -m pip install --user --prefer-binary --no-warn-script-location -r requirements.txt
if not errorlevel 1 goto deps_ready

echo [Auto-Setup] Installing core packages individually (handles pre-release Python versions)...
for %%P in (cryptography sympy pypdf pillow python-docx openpyxl edge-tts numpy scipy) do (
    "%PY_EXE%" -m pip install --prefer-binary --no-warn-script-location "%%P"
)
"%PY_EXE%" -c "import cryptography, sympy" >nul 2>nul
if not errorlevel 1 goto deps_ready

echo [Auto-Setup] Creating local .venv fallback...
if not exist "%REPO_DIR%\.venv\Scripts\python.exe" "%PY_EXE%" -m venv "%REPO_DIR%\.venv"
if exist "%REPO_DIR%\.venv\Scripts\python.exe" (
    set "PY_EXE=%REPO_DIR%\.venv\Scripts\python.exe"
    "%REPO_DIR%\.venv\Scripts\python.exe" -m pip install --prefer-binary --no-warn-script-location -r requirements.txt
)

:deps_ready
REM Only install a wheel whose version exactly matches core.version.VERSION; otherwise run from source
set "VELTN_VER="
"%PY_EXE%" -c "from core.version import VERSION; print(VERSION)" > "%TEMP%\veltn_ver.txt" 2>nul
if exist "%TEMP%\veltn_ver.txt" (
    set /p VELTN_VER=<"%TEMP%\veltn_ver.txt"
    del /f /q "%TEMP%\veltn_ver.txt" >nul 2>nul
)
if not defined VELTN_VER goto skip_wheel_install
if not exist "dist\omniedge_nexus-%VELTN_VER%-*.whl" goto skip_wheel_install
for %%f in (dist\omniedge_nexus-%VELTN_VER%-*.whl) do (
    echo [Auto-Setup] Installing matching release wheel: %%f
    "%PY_EXE%" -m pip install --no-warn-script-location --upgrade --force-reinstall --no-deps "%%f"
)
:skip_wheel_install
set "PYTHONPATH=%~dp0;%PYTHONPATH%"

echo [4/4] Starting Veltn Desktop Server...
set "PYW_EXE=%PY_EXE:python.exe=pythonw.exe%"
if not exist "%PYW_EXE%" set "PYW_EXE=%PY_EXE%"
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command "$w=New-Object -ComObject WScript.Shell; $s=$w.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'Veltn.lnk')); $s.TargetPath='%REPO_DIR%\Start_Veltn.cmd'; $s.Arguments=''; $s.WorkingDirectory='%REPO_DIR%'; $s.WindowStyle=1; $ico=Join-Path '%REPO_DIR%' 'ui\omniedge.ico'; if(Test-Path $ico){$s.IconLocation=$ico}; $s.Save()" >nul 2>nul

"%PY_EXE%" -m cli.main --desktop %*
echo.
if errorlevel 1 (
    echo [ERROR] Veltn exited with error code %ERRORLEVEL%.
    pause
)
exit /b 0

:check_py
if defined PY_EXE exit /b 0
set "CAND=%~1"
if "%CAND%"=="" exit /b 0
if not exist "%CAND%" exit /b 0
echo "%CAND%" | findstr /i "WindowsApps" >nul
if not errorlevel 1 exit /b 0
"%CAND%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 set "PY_EXE=%CAND%"
exit /b 0
