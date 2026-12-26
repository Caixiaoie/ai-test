@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist runtime\python.exe set "PY=runtime\python.exe"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
"%PY%" -m unittest discover -s tests -v && "%PY%" -m scripts.verify
pause
