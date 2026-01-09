@echo off
echo ================================================
echo   Image to Hindi Translator - SIMPLE LAUNCHER
echo ================================================
echo.

cd /d "%~dp0"

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo.
echo Launching application...
echo.

python vision_gui_enhanced.py

if errorlevel 1 (
    echo.
    echo ================================================
    echo   ERROR OCCURRED
    echo ================================================
    echo.
    echo If you see "ModuleNotFoundError", run this first:
    echo   install_all.bat
    echo.
    pause
)
