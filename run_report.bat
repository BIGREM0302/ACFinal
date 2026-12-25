@echo off
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY_EXE=C:\Users\maxch\miniconda3\envs\bci_env\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
"%PY_EXE%" report_mode\lab.py
if errorlevel 1 pause
