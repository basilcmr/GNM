@echo off
title GNM Head Studio
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Please create it first with: py -3.13 -m venv .venv
    pause
    exit /b 1
)

echo Starting GNM Head Studio at http://127.0.0.1:8080/ ...
echo Press Ctrl+C to stop the server.
echo.
".venv\Scripts\python.exe" gnm_gui.py --port 8080

if errorlevel 1 (
    echo.
    echo [ERROR] GNM Head Studio exited with an error.
    pause
)
