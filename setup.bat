@echo off
rem Creates .venv in this folder and installs everything the programs need. Run it once.
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "BASE="
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 set "BASE=py -3.12"
if defined BASE goto make
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if not errorlevel 1 set "BASE=py -3"
if defined BASE goto make
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if not errorlevel 1 set "BASE=python"
if defined BASE goto make
echo Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH") and run setup.bat again.
pause
exit /b 1

:make
if not exist ".venv\Scripts\python.exe" %BASE% -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if not errorlevel 1 goto check
echo Second try with the certificates of Windows.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --use-feature=truststore -r requirements.txt
if errorlevel 1 goto failed

:check
".venv\Scripts\python.exe" python\check_setup.py
if errorlevel 1 goto failed
if not "%~1"=="nopause" pause
exit /b 0

:failed
echo Setup failed. Read the message above, check the Internet connection, and run setup.bat again.
if not "%~1"=="nopause" pause
exit /b 1
