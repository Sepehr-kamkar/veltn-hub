@echo off
setlocal
set INSTALL_DIR=%~dp0
set DATA_DIR=%USERPROFILE%\.omniedge_nexus
if exist "%INSTALL_DIR%omniedge.exe" (
    "%INSTALL_DIR%omniedge.exe" --desktop --data-dir "%DATA_DIR%"
    exit /b %ERRORLEVEL%
)
if exist "%INSTALL_DIR%python-embed\python.exe" (
    set PYTHONPATH=%INSTALL_DIR%site
    "%INSTALL_DIR%python-embed\python.exe" -m cli.main --desktop --data-dir "%DATA_DIR%"
    exit /b %ERRORLEVEL%
)
set PYTHONPATH=%INSTALL_DIR%site
python -m cli.main --desktop --data-dir "%DATA_DIR%"
