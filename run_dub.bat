@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" goto :USE_VENV
python update.py
python dub_all.py
goto :DONE
:USE_VENV
"venv\Scripts\python.exe" update.py
"venv\Scripts\python.exe" dub_all.py
:DONE
echo.
pause
