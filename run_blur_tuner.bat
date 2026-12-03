@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" goto :USE_VENV
python blur_tuner.py
goto :EOF
:USE_VENV
"venv\Scripts\python.exe" blur_tuner.py
