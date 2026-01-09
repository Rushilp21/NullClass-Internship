@echo off
echo ================================================
echo   Image to Hindi Translator - Quick Start
echo ================================================
echo.

REM Check if virtual environment exists
if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
    echo.
)

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat
echo.

REM Check if dependencies are installed
echo Checking dependencies...
pip show easyocr >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    pip install -r requirements.txt
    echo.
    echo Fixing numpy version for TensorFlow compatibility...
    pip install "numpy<2.0.0,>=1.23.5"
    echo.
) else (
    echo Dependencies already installed.
    echo.
)

REM Check if model files exist
if not exist "ocr_trans_model.keras" (
    echo ================================================
    echo   WARNING: Model files not found!
    echo ================================================
    echo.
    echo You need to train the model first.
    echo.
    echo Please run one of these commands:
    echo   1. python train_ocr_translator_enhanced.py  [RECOMMENDED]
    echo   2. python train_ocr_translator.py
    echo.
    echo Make sure you have downloaded eng_hindi.csv first!
    echo Download from: https://www.manythings.org/anki/hin-eng.zip
    echo.
    pause
    exit /b 1
)

REM Launch the application
echo ================================================
echo   Launching Enhanced GUI Application...
echo ================================================
echo.
echo The application window will open shortly.
echo Please wait for models to load (10-30 seconds).
echo.

python vision_gui_enhanced.py

echo.
echo Application closed.
pause
