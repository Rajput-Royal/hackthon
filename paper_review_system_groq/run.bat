@echo off
setlocal

set SCRIPT_DIR=%~dp0
set BACKEND_DIR=%SCRIPT_DIR%backend

echo ╔══════════════════════════════════════════╗
echo ║   PaperReview (Groq) — Startup Script    ║
echo ║   Model: LLaMA-3.3-70b  ^|  FREE TIER     ║
echo ╚══════════════════════════════════════════╝
echo.

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌  Python is required but not found.
    echo     Install from: https://www.python.org/downloads/
    pause & exit /b 1
)
echo ✅  Python found

if not exist "%BACKEND_DIR%\.env" (
    copy "%BACKEND_DIR%\.env.example" "%BACKEND_DIR%\.env" >nul
    echo.
    echo ⚠️   Created backend\.env from .env.example
    echo     Add your GROQ_API_KEY and re-run.
    echo     Get a FREE key at: https://console.groq.com
    echo.
    pause & exit /b 1
)

findstr /C:"your_groq_api_key_here" "%BACKEND_DIR%\.env" >nul 2>&1
if %errorlevel% equ 0 (
    echo.
    echo ⚠️   GROQ_API_KEY is still the placeholder. Please edit backend\.env.
    echo.
    pause & exit /b 1
)

echo ✅  .env found
echo.
echo 📦  Installing Python dependencies...
pip install -r "%BACKEND_DIR%\requirements.txt" --quiet
echo ✅  Dependencies installed
echo.

set PORT=8000
echo 🚀  Starting PaperReview (Groq) server...
echo     → http://localhost:%PORT%
echo.
echo     Press Ctrl+C to stop.
echo.

cd /d "%BACKEND_DIR%"
python main.py
