@echo off
setlocal
cd /d "%~dp0"
if not defined UNITY_EDITOR set "UNITY_EDITOR=%ProgramFiles%\Unity\Hub\Editor\6000.3.18f1\Editor\Unity.exe"
if not exist "%UNITY_EDITOR%" (
 echo Set UNITY_EDITOR to Unity.exe from 6000.3.18f1 with Android Build Support.
 exit /b 2
)
set "YANEODO_BUILD_OUTPUT=%CD%\unity\Builds\guide-preview"
set "TEMP=%CD%\unity\.utmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
set "UNITY_DISABLE_TELEMETRY=1"
"%UNITY_EDITOR%" -batchmode -quit -nographics -projectPath "%CD%\unity" -buildTarget Android -executeMethod Yaneodo.Editor.LabChecks81.Run -logFile "%TEMP%\check.log"
if errorlevel 1 goto failed
"%UNITY_EDITOR%" -batchmode -quit -nographics -projectPath "%CD%\unity" -buildTarget Android -executeMethod Yaneodo.Editor.BuildTools.BuildAndroid -logFile "%TEMP%\build.log"
if errorlevel 1 goto failed
if not exist "%YANEODO_BUILD_OUTPUT%\yaneodo-dev.apk" goto failed
echo Ready: unity\Builds\guide-preview\yaneodo-dev.apk
exit /b 0
:failed
echo Check local Unity logs in unity\.utmp. Do not publish logs or signing keys.
exit /b 1
