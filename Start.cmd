@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "PYTHONDONTWRITEBYTECODE=1"
if exist "runtime\python.exe" (
    "runtime\python.exe" run_demo.py %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_demo.py %*
) else (
    python run_demo.py %*
)
if errorlevel 1 pause
