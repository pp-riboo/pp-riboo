@echo off
setlocal
cd /d "%~dp0"
if not defined API_PYTHON set "API_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%API_PYTHON%" if exist "..\yaneodo\.venv\Scripts\python.exe" set "API_PYTHON=%CD%\..\yaneodo\.venv\Scripts\python.exe"
if not defined PHOTO_PYTHON set "PHOTO_PYTHON=%CD%\.venv-gpu\Scripts\python.exe"
if not exist "%PHOTO_PYTHON%" if exist "..\yaneodo\.venv-gpu\Scripts\python.exe" set "PHOTO_PYTHON=%CD%\..\yaneodo\.venv-gpu\Scripts\python.exe"
if not defined RIBOO_31146_RANKER_DIR set "RIBOO_31146_RANKER_DIR=%CD%\tmp\loose-ranker"
if not exist "%API_PYTHON%" goto missing
if not exist "%PHOTO_PYTHON%" goto missing
if not exist "%RIBOO_31146_RANKER_DIR%\catalog.json" goto missing
set "ENABLE_GUIDE_ASSIST=true"
set "STORAGE_BACKEND=local"
set "ALLOW_CAPTURE_RETENTION=false"
set "DATA_DIR=%CD%\tmp\parts-preview-data"
set "DATABASE_URL=sqlite://"
set "PYTHONPATH=%CD%\server"
"%API_PYTHON%" -m uvicorn app.main:app --host 127.0.0.1 --port 8063 --no-access-log
exit /b %ERRORLEVEL%
:missing
echo Set API_PYTHON and PHOTO_PYTHON and install the local loose-part model bundle.
exit /b 1
