@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Not installed yet - run install.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python anime_app\desktop.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
