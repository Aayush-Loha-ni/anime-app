@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Not installed yet - run install.bat first.
  pause
  exit /b 1
)
start "" /min cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8010/"
.venv\Scripts\python -m uvicorn server:app --host 127.0.0.1 --port 8010 --app-dir anime_app
pause
