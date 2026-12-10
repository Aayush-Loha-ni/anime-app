@echo off
setlocal
cd /d "%~dp0"
rem Anime Creator installer step: Python venv + dependencies + desktop shortcut.
rem   install.bat            app + pipeline deps (voice deps optional)
rem   install.bat --tts      also the Qwen3-TTS stack (torch etc., several GB)
rem   install.bat --no-pause for the Inno Setup post-install step
set "NOPAUSE="
for %%a in (%*) do if "%%a"=="--no-pause" set "NOPAUSE=1"
for %%a in (%*) do if "%%a"=="--tts" set "WITHTTS=1"

set "PY="
py -3.12 -c "pass" >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3 -c "pass" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "pass" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo [error] Python 3.11 or newer was not found.
  echo Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) and re-run.
  goto :fail
)
%PY% -c "import sys; exit(0 if sys.version_info[0:2] >= (3,11) else 1)" || (echo [error] Python 3.11+ required, found: & %PY% --version & goto :fail)

if not exist .venv (
  echo Creating virtual environment in .venv ...
  %PY% -m venv .venv || goto :fail
)
.venv\Scripts\python -m pip install -U pip || goto :fail
echo Installing app + pipeline dependencies ...
.venv\Scripts\python -m pip install -r requirements.txt || goto :fail
if defined WITHTTS (
  echo Installing TTS dependencies ^(torch CUDA build first, then the rest^) ...
  rem Plain PyPI torch on Windows is the CPU wheel (verified: 2.15.0+cpu) -
  rem voice on CPU is minutes per line. The cu128 index serves the CUDA
  rem build the existing installs use; requirements-tts then sees it met.
  rem If that index is unreachable, warn and fall through: requirements-tts
  rem still installs torch (possibly the slow CPU build) instead of the
  rem whole install failing on one index outage.
  .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || echo [warn] CUDA torch install failed - falling back to the default torch ^(may be slow CPU^); re-run with --tts to retry the CUDA build
  .venv\Scripts\python -m pip install -r requirements-tts.txt || goto :fail
  rem The fall-through above can land the CPU wheel: verify CUDA actually
  rem landed, or the install "succeeds" with voice minutes-per-line.
  .venv\Scripts\python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" || (echo [error] TTS torch installed WITHOUT CUDA - voice generation will be extremely slow. & echo Re-run install.bat --tts when the cu128 index is reachable, or install manually: & echo   .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128 & goto :fail)
)

where ffmpeg >nul 2>&1 || echo [warn] ffmpeg is not on PATH - video assembly needs it. Install with: winget install Gyan.FFmpeg.Shared

rem Pass the install dir via the environment, not inline single quotes:
rem an apostrophe in %~dp0 would terminate the PowerShell string early.
set "APPDIR=%~dp0"
powershell -NoProfile -NonInteractive -Command "try { $s=(New-Object -ComObject WScript.Shell).CreateShortcut([IO.Path]::Combine([Environment]::GetFolderPath('Desktop'),'Anime Creator.lnk')); $s.TargetPath=Join-Path $env:APPDIR 'run_app_desktop.bat'; $s.WorkingDirectory=$env:APPDIR; $s.Save() } catch { exit 1 }" >nul 2>&1 || echo [warn] desktop shortcut skipped

echo.
echo Done. Now run run_app_desktop.bat (desktop window) or run_app.bat (browser), then use "Connect models".
if not defined NOPAUSE pause
exit /b 0

:fail
echo.
echo Installation did not finish - see the errors above.
if not defined NOPAUSE pause
exit /b 1
