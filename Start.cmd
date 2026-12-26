@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist runtime\python.exe set "PY=runtime\python.exe"
if /i "%~1"=="mock" set "LLM_BACKEND=mock"
if not defined GGUF_MODEL if exist models\qwen2.5-0.5b-instruct-q4_k_m.gguf set "GGUF_MODEL=%CD%\models\qwen2.5-0.5b-instruct-q4_k_m.gguf"
if not defined LLM_BACKEND if defined GGUF_MODEL set "LLM_BACKEND=gguf"
"%PY%" launch.py
if errorlevel 1 pause
