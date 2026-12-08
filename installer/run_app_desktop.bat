@echo off
cd /d "%~dp0"
rem Prefer the install.bat venv; fall back to the bundled embedded
rem interpreter staged beside us (python\python.exe, Tauri builds) so
rem the app runs with no system Python and no install.bat step.
set "PY="
if exist .venv\Scripts\python.exe set "PY=.venv\Scripts\python.exe"
if not defined PY if exist python\python.exe set "PY=python\python.exe"
if not defined PY (
  echo Not installed yet - run install.bat first, or launch AnimeCreator.exe if present.
  pause
  exit /b 1
)
"%PY%" anime_app\desktop.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
