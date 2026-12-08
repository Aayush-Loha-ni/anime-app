@echo off
setlocal DisableDelayedExpansion
REM ponytail: every path derives from this file's own folder / standard
REM locations. The old literal C:\Users\<name>\ pins made a fresh clone
REM unusable (and leaked the dev machine's layout into the repo).
set "PROJ=%~dp0"
set "PROJ=%PROJ:~0,-1%"
if exist "%PROJ%\.venv\Scripts\python.exe" set "PY=%PROJ%\.venv\Scripts\python.exe"
REM Probe each candidate (install.bat's pattern): `where` alone happily
REM returns a Microsoft Store stub or a bare py launcher with no Python
REM behind it, which would fail every launch into the log.
if defined PY "%PY%" -c "import sys;exit(0 if sys.version_info[0:2]>=(3,11) else 1)" >nul 2>&1 || set "PY="
if not defined PY for /f "delims=" %%i in ('where py 2^>nul') do if not defined PY set "PY=%%i"
if defined PY "%PY%" -c "import sys;exit(0 if sys.version_info[0:2]>=(3,11) else 1)" >nul 2>&1 || set "PY="
if not defined PY for /f "delims=" %%i in ('where python 2^>nul') do if not defined PY set "PY=%%i"
if defined PY "%PY%" -c "import sys;exit(0 if sys.version_info[0:2]>=(3,11) else 1)" >nul 2>&1 || set "PY="
if not defined PY (
  echo [error] no Python found - install 3.11+ or run installer\install.bat first.
  exit /b 1
)
set "LOGDIR=%TEMP%\anime-watchdog"
REM ponytail: the four ensures used to run ONCE and exit, so a service that
REM died two minutes later stayed dead until someone re-ran this by hand
REM (53 "services down" rows in issues.json). Now a hidden --loop keeps
REM cycling. Cadence: set WD_INTERVAL=60 in the SAME shell before calling.
if not defined WD_INTERVAL set "WD_INTERVAL=60"
REM A non-numeric interval makes Start-Sleep throw and the loop spins as fast
REM as PowerShell starts, hammering all four services. Pin it to 60 instead.
for /f "delims=0123456789" %%a in ("%WD_INTERVAL%") do set "WD_INTERVAL=60"
if %WD_INTERVAL% LSS 5 set "WD_INTERVAL=5"
REM How old the lock heartbeat may get before the lock counts as abandoned.
REM Must exceed one full cycle by a wide margin: :ensure_llm alone can block
REM for 2 minutes waiting for health, and a lock that expired mid-cycle would
REM let a second loop start and fight over the :8080 relaunch.
if not defined WD_STALE_S set /a WD_STALE_S=%WD_INTERVAL% * 4 + 60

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
REM The PARENT claims the lock, before it spawns anything. The child must
REM NOT claim: `start` gives the child the "anime-watchdog" title, so any
REM liveness test the child runs can match ITSELF and decline — that is why
REM 4 bare invocations produced 4 competing loops. The parent has no such
REM title, so it can judge the lock unambiguously. The child only beats.
if /i not "%~1"=="--loop" (
  if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1
  call :wd_claim
  if errorlevel 1 (
    echo watchdog already running - not starting another
    echo stop it with:  taskkill /FI "WINDOWTITLE eq anime-watchdog" /F
    exit /b 0
  )
  start "anime-watchdog" /min "%~f0" --loop
  exit /b 0
)

:watch
call :ensure 5003 "%PROJ%\cosy-server" server.py "%LOGDIR%\cosy_watchdog.log" cosy-tts /health
call :ensure 8000 "%PROJ%\hermes-skill\scripts" pipeline_server.py "%LOGDIR%\dash_watchdog.log" dash /api/chapters
call :ensure_llm
call :ensure_comfy
REM Refresh the lock's heartbeat so a second invocation can tell a live loop
REM from a dead one by age. Skipped when a service is down, so a struggling
REM cycle never makes the lock look abandoned.
powershell -NoProfile -NonInteractive -Command "Start-Sleep -Seconds %WD_INTERVAL%"
call :wd_beat
REM A lock left by a killed loop goes stale on its own: :wd_claim treats a
REM heartbeat older than WD_STALE_S as abandoned and reclaims it.
goto watch

REM Claims the lock dir. Returns errorlevel 1 when a fresh lock already
REM exists (a live loop), 0 when claimed or reclaimed after going stale.
:wd_claim
REM Liveness = a HEARTBEAT the loop refreshes every cycle, judged by file age.
REM
REM Three earlier designs each looked right and silently failed, all found by
REM running the real script rather than reading it:
REM  1. Get-CimInstance COMMANDLINE match - a .bat has no %PID% and the parent
REM     cmd's command line does not carry --loop, so it matched nothing.
REM  2. tasklist /V WINDOWTITLE - `start` gives the CHILD that title, so the
REM     child matched itself and declined every time; and a /min window
REM     spawned from a detached parent is not reported by tasklist /V at all,
REM     so the loop's own pid could never be recorded. A lock whose liveness
REM     depends on identifying the holder cannot work when the holder cannot
REM     be identified.
REM  3. reading tasklist into a variable - under DisableDelayedExpansion a
REM     `set` inside a parenthesised block is expanded when the BLOCK is
REM     parsed, so the `if defined` check never saw it.
REM
REM A heartbeat has none of those dependencies: the loop touches a file it
REM already owns, and staleness is arithmetic on a timestamp. The claim itself
REM is New-Item -Force, which is atomic, so two racing starts cannot both win.
if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1
set "WD_CLAIM_FAILED="
powershell -NoProfile -NonInteractive -Command ^
  "$d='%WD_LOCK%'; $stale=[double]'%WD_STALE_S%'; if(Test-Path -LiteralPath $d){ $age=((Get-Date)-(Get-Item -LiteralPath $d).LastWriteTime).TotalSeconds; if($age -lt $stale){ exit 1 }; Remove-Item -LiteralPath $d -Recurse -Force -ErrorAction SilentlyContinue }; New-Item -ItemType Directory -Path $d -Force | Out-Null; (Get-Item -LiteralPath $d).LastWriteTime=Get-Date; exit 0"
REM Stash the verdict BEFORE any rd: rd clobbers ERRORLEVEL (2 on an
REM already-deleted dir), so reading it afterwards crowns a CAS winner a
REM loser. The decision below reads WD_CLAIM_FAILED, never ERRORLEVEL.
if errorlevel 1 set "WD_CLAIM_FAILED=1"
for /d %%D in ("%WD_LOCK%.reclaim*") do rd /s /q "%%D" >nul 2>&1
if defined WD_CLAIM_FAILED exit /b 1
exit /b 0

:wd_beat
powershell -NoProfile -NonInteractive -Command "try{ (Get-Item -LiteralPath '%WD_LOCK%').LastWriteTime=Get-Date }catch{}" >nul 2>&1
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
if exist "%LOCALAPPDATA%\Programs\Comfy Desktop\Comfy Desktop.exe" start "" "%LOCALAPPDATA%\Programs\Comfy Desktop\Comfy Desktop.exe"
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
