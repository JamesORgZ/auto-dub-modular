@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================================
echo   Myanmar AI Auto-Dubbing (Modular Standalone) - Universal Auto Installer
echo ========================================================================
echo.
echo [Info] Folder: %CD%
echo [Info] Isolated virtual environment will be created inside this folder.
echo.

call :FIND_PYTHON
if defined PY_EXE goto :PYTHON_READY

echo [Warn] Compatible Python 3.10 to 3.12 not found on this PC.
echo [Step 0] Installing Python 3.11 automatically...
echo.

where winget >nul 2>&1
if errorlevel 1 goto :INSTALL_PY_POWERSHELL

echo   - Trying winget install Python 3.11...
winget install --id Python.Python.3.11 -e --accept-source-agreements --accept-package-agreements
call :FIND_PYTHON
if defined PY_EXE goto :PYTHON_READY

:INSTALL_PY_POWERSHELL
echo   - Trying direct download of official Python 3.11.9 installer...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; $u='https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe'; $f=Join-Path $env:TEMP 'py311_setup.exe'; Invoke-WebRequest -Uri $u -OutFile $f; Start-Process -FilePath $f -ArgumentList '/passive InstallAllUsers=0 PrependPath=1 Include_test=0' -Wait; Remove-Item $f -ErrorAction SilentlyContinue"
call :FIND_PYTHON
if defined PY_EXE goto :PYTHON_READY

echo.
echo [Error] Could not auto-install Python on this PC.
echo         Please install Python 3.11 from https://www.python.org/downloads/
echo         Make sure to check "Add python.exe to PATH" during setup, then run this file again.
echo.
pause
exit /b 1

:PYTHON_READY
echo [OK] Found Python: "%PY_EXE%" %PY_ARGS%
"%PY_EXE%" %PY_ARGS% --version
echo.

if not exist "venv\Scripts\python.exe" goto :CREATE_VENV
"venv\Scripts\python.exe" -c "import sys" >nul 2>&1
if not errorlevel 1 goto :CHECK_VENV_PIP
echo [Warn] Existing venv is broken or copied from another PC. Rebuilding clean venv...
rmdir /s /q "venv" >nul 2>&1

:CREATE_VENV
echo [Step 1] Creating isolated virtual environment in "%CD%\venv"...
"%PY_EXE%" %PY_ARGS% -m venv "venv"
if exist "venv\Scripts\python.exe" goto :CHECK_VENV_PIP

echo [Retry] Standard venv failed, trying --without-pip and ensurepip...
rmdir /s /q "venv" >nul 2>&1
"%PY_EXE%" %PY_ARGS% -m venv --without-pip "venv"
if exist "venv\Scripts\python.exe" "venv\Scripts\python.exe" -m ensurepip --upgrade

:CHECK_VENV_PIP
if not exist "venv\Scripts\python.exe" goto :FALLBACK_SYS_PY
"venv\Scripts\python.exe" -m pip --version >nul 2>&1
if not errorlevel 1 goto :VENV_OK
echo [Info] Bootstrapping pip inside venv...
"venv\Scripts\python.exe" -m ensurepip --upgrade >nul 2>&1

:VENV_OK
echo [OK] Isolated venv ready: "%CD%\venv\Scripts\python.exe"
set "VENV_PY=%CD%\venv\Scripts\python.exe"
set "VENV_ARGS="
goto :RUN_INSTALLER

:FALLBACK_SYS_PY
echo [Warn] Could not create venv. Falling back to system Python...
set "VENV_PY=%PY_EXE%"
set "VENV_ARGS=%PY_ARGS%"

:RUN_INSTALLER
echo.
echo [Step 2] Running smart dependency installer and verifier...
echo.
"%VENV_PY%" %VENV_ARGS% "dub_modules\installer.py"
set "INST_RC=%errorlevel%"

echo.
if "%INST_RC%"=="0" goto :ALL_DONE
echo [NOTICE] Some required items failed - check the list above or install_report.txt.
echo.
pause
exit /b %INST_RC%

:ALL_DONE
echo [READY] Everything is installed and verified!
echo         Put videos in input_short\ or input_long\ and double-click run_dub.bat
echo.
pause
exit /b 0

REM ========================================================================
REM  Subroutine: Auto-detect working Python (3.11 -> 3.10 -> 3.12 -> any >=3.9)
REM ========================================================================
:FIND_PYTHON
set "PY_EXE="
set "PY_ARGS="

call :CHECK_PY_PATH "C:\Program Files\Python311\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_PATH "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_PATH "C:\Python311\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_CMD "py" "-3.11"
if defined PY_EXE goto :EOF

call :CHECK_PY_PATH "C:\Program Files\Python310\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_PATH "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_PATH "C:\Python310\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_CMD "py" "-3.10"
if defined PY_EXE goto :EOF

call :CHECK_PY_PATH "C:\Program Files\Python312\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_PATH "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_PATH "C:\Python312\python.exe"
if defined PY_EXE goto :EOF
call :CHECK_PY_CMD "py" "-3.12"
if defined PY_EXE goto :EOF

call :CHECK_PY_CMD "python" ""
if defined PY_EXE goto :EOF

call :CHECK_PY_ANY "py" "-3"
if defined PY_EXE goto :EOF
call :CHECK_PY_ANY "python" ""
goto :EOF

:CHECK_PY_PATH
if defined PY_EXE goto :EOF
if not exist "%~1" goto :EOF
"%~1" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1
if errorlevel 1 goto :EOF
set "PY_EXE=%~1"
set "PY_ARGS="
goto :EOF

:CHECK_PY_CMD
if defined PY_EXE goto :EOF
"%~1" %~2 -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1
if errorlevel 1 goto :EOF
set "PY_EXE=%~1"
set "PY_ARGS=%~2"
goto :EOF

:CHECK_PY_ANY
if defined PY_EXE goto :EOF
"%~1" %~2 -c "import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,9) else 1)" >nul 2>&1
if errorlevel 1 goto :EOF
set "PY_EXE=%~1"
set "PY_ARGS=%~2"
goto :EOF
