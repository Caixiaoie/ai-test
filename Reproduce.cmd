@echo off
setlocal
cd /d "%~dp0"
set PY=python
if exist runtime\python.exe set PY=runtime\python.exe
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
set LLM_BACKEND=mock
set QWEN_ZERO_SHOT=
"%PY%" scripts\gen_data.py || goto failed
"%PY%" ml\train.py --all || goto failed
"%PY%" -m scripts.benchmark || goto failed
if not defined GGUF_MODEL if exist models\qwen2.5-0.5b-instruct-q4_k_m.gguf set "GGUF_MODEL=%CD%\models\qwen2.5-0.5b-instruct-q4_k_m.gguf"
if defined GGUF_MODEL (
    "%PY%" -m ml.audit_eval gguf || goto failed
)
"%PY%" -m scripts.verify || goto failed
echo Results saved in reports
pause
exit /b 0
:failed
echo Reproduction failed.
pause
exit /b 1
