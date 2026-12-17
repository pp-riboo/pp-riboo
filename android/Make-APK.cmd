@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Make-APK.ps1"
if errorlevel 1 (pause & exit /b 1)
echo Ready: RIBOO-v95.apk
pause
