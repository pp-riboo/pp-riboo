@echo off
setlocal
cd /d "%~dp0"
set "CSC=%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" goto fail
if not exist "unity\Assets\Yaneodo\Resources\Phone86\Compare.bytes" goto fail
if not exist "unity\Assets\Plugins\x86_64\riboo84.dll" goto fail
if not exist ".runtime88" mkdir ".runtime88"
copy /b /y "unity\Assets\Plugins\x86_64\riboo84.dll" ".runtime88\riboo84.dll" >nul || goto fail
"%CSC%" /nologo /target:exe /platform:x64 /optimize+ /debug- /warn:0 /out:".runtime88\Riboo.exe" /reference:System.Web.Extensions.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll /reference:System.Core.dll desktop88\*.cs || goto fail
if /i "%~1"=="--check" goto check
if /i "%~1"=="--audit" goto audit
".runtime88\Riboo.exe"
if errorlevel 1 goto fail
exit /b 0
:check
".runtime88\Riboo.exe" --check
exit /b %errorlevel%
:audit
".runtime88\Riboo.exe" --audit
exit /b %errorlevel%
:fail
echo Extract the complete ZIP to a writable folder and use Windows x64 with .NET Framework 4.8.
if "%~1"=="" pause
exit /b 1
