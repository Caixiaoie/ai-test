@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
if exist "runtime\python.exe" (
    "runtime\python.exe" scripts\verify.py
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\verify.py
) else (
    python scripts\verify.py
)
pause
