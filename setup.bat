@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m dubstudio.models
if errorlevel 1 goto failed
echo Setup complete. Run start.bat
pause
exit /b 0
:failed
echo Setup failed. See the error above.
pause
exit /b 1
