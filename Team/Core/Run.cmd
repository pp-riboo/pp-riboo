@echo off
if not exist "%~dp0..\..\Start-Riboo.cmd" goto legacy
if /i "%~1"=="check" goto forward
if /i "%~1"=="usb" goto forward
if /i "%~1"=="desk" goto deskentry
"%~dp0..\..\Start-Riboo.cmd"
:deskentry
"%~dp0..\..\Start-Riboo.cmd" core
:forward
"%~dp0..\..\Start-Riboo.cmd" %1
:legacy
@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_NO_INPUT=1"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "DO_NOT_TRACK=1"
set "WANDB_MODE=disabled"
set "TEMP=%CD%\cache"
set "TMP=%TEMP%"
if not exist cache mkdir cache
set "CSC=%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" goto fail
"%CSC%" /nologo /optimize+ /debug- /out:DepthRaster.exe DepthRaster.cs || goto fail
"%CSC%" /nologo /optimize+ /debug- /out:Peel35.exe Peel35.cs || goto fail
set "P=.venv\Scripts\python.exe"
if defined RIBOO_ENV set "P=%RIBOO_ENV%\Scripts\python.exe"
if defined RIBOO_ENV goto run
if exist ".venv\ready-v1" if exist "%P%" goto run
echo First run downloads several GB of CUDA dependencies from PyTorch and PyPI.
if exist "%P%" goto install
python -c "import sys,tkinter;sys.exit(0 if sys.version_info[:2]==(3,12) and sys.maxsize>2**32 else 1)" >nul 2>&1
if errorlevel 1 goto pylauncher
python -m venv .venv || goto fail
goto install
:pylauncher
py -3.12 -m venv .venv || goto fail
:install
"%P%" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124 torchvision==0.21.0+cu124 || goto fail
"%P%" -m pip install --no-cache-dir --index-url https://pypi.org/simple -r requirements.txt || goto fail
"%P%" -m pip check || goto fail
echo ready>.venv\ready-v1
:run
"%P%" -B -X utf8 -c "import torch,tkinter,cv2,rfdetr;assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()" || goto fail
if /i "%~1"=="check" goto check
if /i "%~1"=="usb" goto usb
if /i "%~1"=="desk" goto desk
goto fail
:desk
"%P%" -B -u -X utf8 desk.py
exit /b %errorlevel%
:usb
"%P%" -B -u -X utf8 usb.py usb
exit /b %errorlevel%
:check
"%P%" -B -u -X utf8 check.py
exit /b %errorlevel%
:fail
echo Close other Core windows. Check your Python 3.12 x64, .NET Framework, NVIDIA driver and CUDA BF16 GPU.
exit /b 1
