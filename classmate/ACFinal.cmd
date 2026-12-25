@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONIOENCODING=utf-8"
set "PY_EXE=.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=..\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo Create .venv and install requirements.txt first. See README.md.
    pause
    exit /b 1
)
"%PY_EXE%" -B -u python\field_session.py
if errorlevel 1 (
    pause
    exit /b 1
)
