@echo off
REM One-time setup of the THV pilot on Windows. Double-click or run from Command Prompt.
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
  echo Python not found. Install Python 3.11 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation, then run this again.
  pause
  exit /b 1
)

echo Creating virtual environment...
py -3 -m venv .venv || goto :fail
call .venv\Scripts\activate.bat || goto :fail

echo Installing THV and its dependencies (this downloads about 1 GB, please wait)...
python -m pip install --upgrade pip || goto :fail
pip install -e ".[models,dev]" || goto :fail

echo Running tests...
pytest -q || goto :fail

echo.
echo Setup complete. To use THV later, open Command Prompt in this folder and run:
echo     .venv\Scripts\activate
pause
exit /b 0

:fail
echo.
echo Setup failed. Copy the error message above and send it for help.
pause
exit /b 1
