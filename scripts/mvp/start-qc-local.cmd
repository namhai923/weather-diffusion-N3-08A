@echo off
setlocal
cd /d "%~dp0..\..\frontend"
set "VITE_API_URL=/local-only"
if not exist node_modules\vite\bin\vite.js (
    call npm ci --no-audit --no-fund
    if errorlevel 1 goto error
)
call npm run build
if errorlevel 1 goto error
cd /d "%~dp0"
python -B offline_review.py %*
if errorlevel 1 goto error
exit /b
:error
pause
exit /b 1
