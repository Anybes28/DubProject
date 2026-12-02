@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo First run: execute setup.bat
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "voice_lab\main.py"
