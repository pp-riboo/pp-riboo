@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -Command "& { . .\Make-APK.ps1 }"
if errorlevel 1 (echo If scripts are blocked, use python make_apk.py instead. & pause & exit /b 1)
echo Ready: RIBOO-v98.apk
pause
