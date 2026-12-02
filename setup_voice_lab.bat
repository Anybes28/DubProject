@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\setup_voice_lab.ps1" %*
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Setup failed. See the error above.
pause
exit /b 1
