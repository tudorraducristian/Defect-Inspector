@echo off
rem Starts the inspection station on this laptop and opens its page.
rem Python: .venv in this folder, else DEFECT_VENV, else %USERPROFILE%\.venvs\defect-run.
setlocal
cd /d "%~dp0"

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if defined DEFECT_VENV if exist "%DEFECT_VENV%\Scripts\python.exe" set "PY=%DEFECT_VENV%\Scripts\python.exe"
if not defined PY if exist "%USERPROFILE%\.venvs\defect-run\Scripts\python.exe" set "PY=%USERPROFILE%\.venvs\defect-run\Scripts\python.exe"
if not defined PY (
  echo Python environment not found. See README, Run it.
  pause
  exit /b 1
)

set "HAS_PROFILE="
if exist "profiles\" for /d %%D in ("profiles\*") do set "HAS_PROFILE=1"
if not defined HAS_PROFILE (
  echo No trained profile in profiles\. See README, Run it.
  pause
  exit /b 1
)

set "PYTHONPATH=%~dp0src;%~dp0tools"
start "" /b cmd /c "ping -n 6 127.0.0.1 >nul & start "" http://127.0.0.1:8000"
"%PY%" tools\run_server.py --profiles profiles --backend ort-cpu
pause
