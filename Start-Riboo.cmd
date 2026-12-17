@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
set "RIBOO_ENV="
set "R=.riboo"
set "P=%R%\runtime\python\python.exe"
if not exist "Team\launcher.py" (
  echo [E01] Missing Team\launcher.py. Extract the full launcher ZIP or preview checkout.
  goto fail
)
if not exist "%R%" mkdir "%R%" || goto fail
if exist "%P%" (
  "%P%" -I -B -c "import sys, ssl, tkinter, pip;assert sys.version_info[:3]==(3,12,16)" >nul 2>&1
  if not errorlevel 1 goto ready
)
echo [1/3] Installing a private Python runtime for Riboo...
set "ARC=%R%\python.tar.gz"
curl.exe -q -fsSL --retry 2 --connect-timeout 20 --max-time 480 -o "%ARC%" "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%%2B20261215-x86_64-pc-windows-msvc-install_only.tar.gz"
if errorlevel 1 (
  echo [E02] Python download failed. Check curl.exe and access to GitHub releases.
  goto fail
)
certutil.exe -hashfile "%ARC%" SHA256 | findstr.exe /i /x "b5bd28026facbca690b9bd546d98e638a1fa9351298de0896f0d31073c4e7a81"
if errorlevel 1 (
  echo [E03] Python archive failed SHA-256 verification. Run again.
  goto fail
)
if not exist "%R%\runtime" mkdir "%R%\runtime"
tar.exe -xzf "%ARC%" -C "%R%\runtime" || goto runtimefail
"%P%" -I -B -c "import ssl,tkinter,pip" >nul 2>&1 || goto runtimefail
:ready
"%P%" -I -B -X utf8 -u Team\launcher.py %*
if errorlevel 1 goto fail
if "%~1"=="" pause
exit /b 0
:runtimefail
echo [E06] Python setup failed. Check tar.exe, write access and free space.
:fail
echo Setup failed. See Team\README.md for troubleshooting.
if "%~1"=="" pause
exit /b 1
