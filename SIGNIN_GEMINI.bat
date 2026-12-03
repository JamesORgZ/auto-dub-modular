@echo off
chcp 65001 >nul
title Gemini Sign-in (tool profile)
cd /d "%~dp0"
set "PROFILE=%~dp0playwright_gemini_profile"
set "CHROME=C:\Program Files\Google\Chrome\Application\chrome.exe"
if exist "%CHROME%" goto RUN
set "CHROME=C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"
if exist "%CHROME%" goto RUN
set "CHROME=chrome"
:RUN
echo Opening Chrome with the TOOL profile folder...
echo Sign in to Gemini with your account, then CLOSE Chrome completely.
start "" "%CHROME%" --user-data-dir="%PROFILE%" "https://gemini.google.com/app"
pause
