@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found.
    echo Run setup first to create .venv and install dependencies.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
echo Starting Local Auto-LRC Studio...
python app.py
pause
