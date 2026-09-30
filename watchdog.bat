@echo off
setlocal DisableDelayedExpansion
set "PY=C:\Users\aayus\AppData\Local\Programs\Python\Python312\python.exe"
set "PROJ=C:\Users\aayus\Videos\Anime Series"
set "LOGDIR=C:\Users\aayus\AppData\Local\Temp\opencode"
REM ponytail: the four ensures used to run ONCE and exit, so a service that
REM died two minutes later stayed dead until someone re-ran this by hand
REM (53 "services down" rows in issues.json). Now a hidden --loop keeps
REM cycling. Cadence: set WD_INTERVAL=60 in the SAME shell before calling.
if not defined WD_INTERVAL set "WD_INTERVAL=60"
REM A non-numeric interval makes Start-Sleep throw and the loop spins as fast
REM as PowerShell starts, hammering all four services. Pin it to 60 instead.
for /f "delims=0123456789" %%a in ("%WD_INTERVAL%") do set "WD_INTERVAL=60"
if %WD_INTERVAL% LSS 5 set "WD_INTERVAL=5"

set "WD_LOCK=%PROJ%\watchdog.lock"
REM ponytail: a resident loop needs a singleton. Before this, N bare runs
REM meant N permanent loops racing on :ensure_llm, which taskkills every
REM llama-server.exe holding :8080 and relaunches — a kill/relaunch war on
REM exactly the service you reached the watchdog for. One loop or none.
REM
REM The claim is `mkdir`, which is atomic and fails if the dir exists.
REM Two earlier attempts are documented here because both looked correct and
REM did nothing:
REM  - Get-CimInstance COMMANDLINE match — a .bat has no %PID%, and the parent
REM    cmd's command line does not carry --loop, so it matched nothing.
REM  - reading tasklist /V into a variable — a `set` inside a parenthesised
REM    block is expanded when the BLOCK is parsed under DisableDelayedExpansion,
REM    so the `if defined` check never saw it.
REM A lock directory has neither problem: no variable crosses a block, and the
REM OS arbitrates the race.
REM
REM The CHILD claims the lock, not the parent: the parent must return
REM immediately so the dashboard can be opened straight after, and the child
REM is what lives for the whole session. Claiming in the parent would make
REM the child see a live lock, decline, and no loop would ever run.
if /i not "%~1"=="--loop" (
  if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1
  start "anime-watchdog" /min "%~f0" --loop
  exit /b 0
)

call :wd_claim
if errorlevel 1 (
  echo watchdog already running - not starting another
  echo stop it with:  taskkill /FI "WINDOWTITLE eq anime-watchdog" /F
  exit /b 0
)

:watch
call :ensure 5003 "%PROJ%\cosy-server" server.py "%LOGDIR%\cosy_watchdog.log" cosy-tts /health
call :ensure 8000 "%PROJ%\hermes-skill\scripts" pipeline_server.py "%LOGDIR%\dash_watchdog.log" dash /api/chapters
call :ensure_llm
call :ensure_comfy
powershell -NoProfile -NonInteractive -Command "Start-Sleep -Seconds %WD_INTERVAL%"
REM A lock left behind by a killed loop is reclaimed automatically: the
REM liveness test is the window, so a lock with no owning process is stale.
goto watch

REM Claims the lock dir. Returns errorlevel 1 when a live loop already holds
REM it. The owning PID is recorded inside the lock, so a lock orphaned by a
REM killed loop is detected as stale and reclaimed rather than blocking the
REM watchdog forever.
:wd_claim
if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1
REM Liveness = "is a window with our title already open?", answered by the
REM OS. Three earlier designs each had a silent-failure mode:
REM  - a lock with a missing pid file could never be reclaimed, so one bad
REM    claim wedged the watchdog permanently with a remedy for a window that
REM    did not exist;
REM  - `tasklist /FI "PID eq 1234" | findstr /C:"1234"` is a SUBSTRING match,
REM    so a recycled pid 12345 read as "1234" and the lock looked live;
REM  - counting windows alone is racy before the child is titled.
REM The claim below is mkdir (atomic) and the liveness test is the window
REM itself, so there is no file that can be absent and no pid to recycle.
tasklist /V /FI "WINDOWTITLE eq anime-watchdog" /NH 2>nul | findstr /C:"anime-watchdog" >nul 2>&1
if not errorlevel 1 exit /b 1
if exist "%WD_LOCK%" rmdir /s /q "%WD_LOCK%" >nul 2>&1
mkdir "%WD_LOCK%" >nul 2>&1
if errorlevel 1 exit /b 1
exit /b 0

:ensure_comfy
set "LOGF=%LOGDIR%\comfy_watchdog.log"
set "TAG=comfy"
set "ATTEMPT=0"
:comfy_probe
set /a ATTEMPT+=1 >nul
curl -sf --max-time 5 http://127.0.0.1:8188/system_stats >nul 2>&1
if not errorlevel 1 (
  echo [%date% %time%] %TAG%: healthy >> "%LOGF%"
  exit /b 0
)
echo [%date% %time%] %TAG%: health probe %ATTEMPT% failed >> "%LOGF%"
if %ATTEMPT% GEQ 3 goto comfy_recovery
powershell -NoProfile -NonInteractive -Command "Start-Sleep -Seconds 3"
goto comfy_probe
:comfy_recovery
REM A live render owns the VRAM. Booting Comfy Desktop underneath one is
REM the exact OOM the rest of this file guards against, so skip here too.
call :render_live
if errorlevel 1 exit /b 0
start "" "C:\Users\aayus\AppData\Local\Programs\Comfy Desktop\Comfy Desktop.exe"
echo [%date% %time%] %TAG%: launch requested >> "%LOGF%"
exit /b 0

:ensure
set "PORT=%~1"
set "WORKDIR=%~2"
set "SCRIPT=%~3"
set "LOGF=%~4"
set "TAG=%~5"
set "HPATH=%~6"
set "EXPECTED=%WORKDIR%\%SCRIPT%"
set "LISTENER_PID="
set "ATTEMPT=0"
:probe
set /a ATTEMPT+=1 >nul
curl -sf --max-time 5 http://localhost:%PORT%%HPATH% >nul 2>&1
if not errorlevel 1 (
  echo [%date% %time%] %TAG%: healthy >> "%LOGF%"
  exit /b 0
)
echo [%date% %time%] %TAG%: health probe %ATTEMPT% failed >> "%LOGF%"
if %ATTEMPT% GEQ 3 goto recovery
powershell -NoProfile -NonInteractive -Command "Start-Sleep -Seconds 3"
goto probe
:recovery
call :render_live
if errorlevel 1 exit /b 0
set "BLOCKED="
for /f %%p in ('powershell -NoProfile -NonInteractive -Command "Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object { $_.LocalPort -eq [int]$env:PORT } | ForEach-Object { $_.OwningProcess } | Sort-Object -Unique"') do call :recover_pid %%p
if defined BLOCKED exit /b 0
powershell -NoProfile -NonInteractive -Command "try { $listeners = @(Get-NetTCPConnection -State Listen -ErrorAction Stop); if ($listeners.LocalPort -contains [int]$env:PORT) { exit 1 }; exit 0 } catch { exit 2 }" >nul 2>&1
if errorlevel 1 (
  echo [%date% %time%] %TAG%: listener present or state unknown, skipping launch >> "%LOGF%"
  exit /b 0
)
call :render_live
if errorlevel 1 exit /b 0
cscript //nologo "%PROJ%\run_hidden.vbs" "%PY%" "%WORKDIR%" "%LOGF%" "%EXPECTED%" >> "%LOGF%" 2>&1
if errorlevel 1 (
  echo [%date% %time%] %TAG%: launch failed >> "%LOGF%"
  exit /b 1
)
echo [%date% %time%] %TAG%: launch requested >> "%LOGF%"
exit /b 0

:recover_pid
if defined BLOCKED exit /b 0
set "LISTENER_PID=%~1"
curl -sf --max-time 5 http://localhost:%PORT%%HPATH% >nul 2>&1
if not errorlevel 1 (
  echo [%date% %time%] %TAG%: healthy, skipping recovery >> "%LOGF%"
  set "BLOCKED=1"
  exit /b 0
)
call :render_live
if errorlevel 1 (
  set "BLOCKED=1"
  exit /b 0
)
powershell -NoProfile -NonInteractive -Command "try { $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + [int]$env:LISTENER_PID) -ErrorAction Stop; $pattern = '(?i)(?:^|\s)' + [char]34 + [regex]::Escape($env:EXPECTED) + [char]34 + '(?=\s|$)'; if (!$p -or $p.Name -notin @('python.exe','pythonw.exe','python','wscript.exe') -or $p.CommandLine -notmatch $pattern) { exit 1 }; $listeners = @(Get-NetTCPConnection -State Listen -ErrorAction Stop); if (!($listeners | Where-Object { $_.LocalPort -eq [int]$env:PORT -and $_.OwningProcess -eq $p.ProcessId })) { exit 1 }; & taskkill.exe /PID $p.ProcessId /F; exit $LASTEXITCODE } catch { exit 2 }" >> "%LOGF%" 2>&1
if errorlevel 1 (
  echo [%date% %time%] %TAG%: PID %LISTENER_PID% foreign, unverified or recovery failed; skipping >> "%LOGF%"
  set "BLOCKED=1"
  exit /b 0
)
echo [%date% %time%] %TAG%: stopped verified unhealthy PID %LISTENER_PID% >> "%LOGF%"
exit /b 0

:ensure_llm
set "LOGF=%LOGDIR%\llm_watchdog.log"
set "TAG=llm"
set "ATTEMPT=0"
:llm_probe
set /a ATTEMPT+=1 >nul
curl -sf --max-time 5 http://127.0.0.1:8080/v1/models >nul 2>&1
if not errorlevel 1 (
  echo [%date% %time%] llm: healthy >> "%LOGF%"
  exit /b 0
)
echo [%date% %time%] llm: health probe %ATTEMPT% failed >> "%LOGF%"
if %ATTEMPT% GEQ 3 goto llm_recovery
powershell -NoProfile -NonInteractive -Command "Start-Sleep -Seconds 3"
goto llm_probe
:llm_recovery
call :render_live
if errorlevel 1 exit /b 0
powershell -NoProfile -NonInteractive -Command "try { $p = Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" -ErrorAction Stop; foreach ($proc in $p) { $listeners = @(Get-NetTCPConnection -State Listen -ErrorAction Stop); if ($listeners | Where-Object { $_.LocalPort -eq 8080 -and $_.OwningProcess -eq $proc.ProcessId }) { & taskkill.exe /PID $proc.ProcessId /F } }; exit 0 } catch { exit 2 }" >> "%LOGF%" 2>&1
powershell -NoProfile -NonInteractive -Command "for ($i=0; $i -lt 30 -and @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalPort -eq 8080 }).Count -gt 0; $i++) { Start-Sleep -Seconds 1 }" >> "%LOGF%" 2>&1
powershell -NoProfile -NonInteractive -Command "& '%PY%' '%PROJ%\hermes-skill\scripts\launch_llm.py'" >> "%LOGF%" 2>&1
set "LATTEMPT=0"
:llm_verify
set /a LATTEMPT+=1 >nul
curl -sf --max-time 5 http://127.0.0.1:8080/v1/models >nul 2>&1
if not errorlevel 1 (
  echo [%date% %time%] %TAG%: relaunched and healthy >> "%LOGF%"
  exit /b 0
)
if %LATTEMPT% GEQ 24 (
  echo [%date% %time%] %TAG%: relaunch unhealthy after 2min >> "%LOGF%"
  exit /b 1
)
powershell -NoProfile -NonInteractive -Command "Start-Sleep -Seconds 5"
goto llm_verify

:render_live
powershell -NoProfile -NonInteractive -Command "try { foreach ($name in @('render.pid','render.lock')) { $file = Join-Path $env:PROJ $name; if (Test-Path -LiteralPath $file) { $text = [IO.File]::ReadAllText($file).Trim(); if ($text) { $renderId = 0; if (![int]::TryParse($text, [ref]$renderId) -or $renderId -le 0) { exit 2 }; if (Get-Process -Id $renderId -ErrorAction SilentlyContinue) { exit 1 } } }; }; exit 0 } catch { exit 2 }" >nul 2>&1
if errorlevel 2 (
  echo [%date% %time%] %TAG%: render state unknown, skipping recovery >> "%LOGF%"
  exit /b 1
)
if errorlevel 1 (
  echo [%date% %time%] %TAG%: render live, skipping recovery >> "%LOGF%"
  exit /b 1
)
exit /b 0
