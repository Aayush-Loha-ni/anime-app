@echo off
rem Anime App -- novel chapter to YouTube episode creator (local only).
rem The app supervises its own services (llama :8080, ComfyUI :8188,
rem Qwen3-TTS :5003, dashboard :8000) -- watchdog.bat at the repo root is
rem the dev-tree equivalent and is not needed.
cd /d "%~dp0"
set "PY=python"
where python >nul 2>&1 || set "PY=py"
rem Server in its own window (stays open on error so failures are readable);
rem give it a moment to bind before opening the page, else the browser
rem just shows a connection-refused tab.
start "Anime App server (8010)" cmd /k "%PY% -m uvicorn server:app --host 127.0.0.1 --port 8010"
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:8010/
