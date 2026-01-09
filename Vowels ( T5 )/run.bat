@echo off
echo ============================================
echo English to Hindi Translator - Quick Start
echo ============================================
echo.

echo Step 1: Installing dependencies...
pip install -r requirements.txt
echo.

echo Step 2: Training the model (this may take a few minutes)...
python train_model.py
echo.

echo Step 3: Launching the translator application...
python translator_gui.py

pause
