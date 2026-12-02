@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run: execute setup.bat and setup_voice_lab.bat
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 "scripts\auto_build_voices.py" %*
set "autoVoiceExit=%errorlevel%"
pause
exit /b %autoVoiceExit%
