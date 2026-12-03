@echo off
chcp 65001 >nul
title Auto-Dub - Start Both
cd /d "%~dp0"

netstat -an | findstr /C:":8000" | findstr /C:"LISTENING" >nul
if %errorlevel%==0 goto SERVER_OK
echo [1/2] GPU Server start...
start "GPU Server" "C:\Users\James\Downloads\no\auto_dub_single_pc\start_server_only.bat"
timeout /t 5 /nobreak >nul
goto WEB
:SERVER_OK
echo [1/2] GPU Server already running - skip
:WEB
echo [2/2] Web Studio start...
start "Web Studio" "%~dp0run_web_app.bat"
echo.
echo Both running. Close this window anytime.
pause
