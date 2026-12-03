@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-team\Scripts\python.exe" (
  py -3.12 -m venv .venv-team
  if errorlevel 1 goto failed
)
".venv-team\Scripts\python.exe" -m pip install -r research\truck_step61\requirements.txt
if errorlevel 1 goto failed
echo Open http://127.0.0.1:8062 in your browser.
".venv-team\Scripts\python.exe" research\truck_step61\serve.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or server startup failed. See the message above.
pause
exit /b 1
