@echo off
echo ================================================
echo   Fixing Dependencies for Image to Hindi App
echo ================================================
echo.

REM Activate virtual environment
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo Creating virtual environment...
    python -m venv .venv
    call .venv\Scripts\activate.bat
)

echo.
echo Installing/Fixing all dependencies...
echo.

REM Install all dependencies
pip install tensorflow==2.15.0
pip install pandas
pip install pillow
pip install opencv-python

REM Install easyocr (this will upgrade numpy)
pip install easyocr

REM Fix numpy version for TensorFlow compatibility
echo.
echo Fixing numpy version for TensorFlow compatibility...
pip install "numpy==1.26.4" --force-reinstall

echo.
echo ================================================
echo   Dependency Fix Complete!
echo ================================================
echo.
echo You can now run the application:
echo   python vision_gui_enhanced.py
echo.
echo Or just double-click: start_app.bat
echo.
pause
