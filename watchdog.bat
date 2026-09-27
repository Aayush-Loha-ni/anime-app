@echo off
setlocal DisableDelayedExpansion
set "PY=C:\Users\aayus\AppData\Local\Programs\Python\Python312\python.exe"
set "PROJ=C:\Users\aayus\Videos\Anime Series"
set "LOGDIR=C:\Users\aayus\AppData\Local\Temp\opencode"

call :ensure 5003 "%PROJ%\cosy-server" server.py "%LOGDIR%\cosy_watchdog.log" cosy-tts /health
call :ensure 8000 "%PROJ%\hermes-skill\scripts" pipeline_server.py "%LOGDIR%\dash_watchdog.log" dash /api/chapters
call :ensure_llm
call :ensure_comfy
endlocal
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
powershell -NoProfile -NonInteractive -Command "Start-Process -FilePath 'C:\Users\aayus\llama-server\llama-cpp\llama-server.exe' -ArgumentList '--model','C:\Users\aayus\llama-server\models\Qwen3-14B-abliterated-Q4_K_M.gguf','--port','8080','--host','127.0.0.1','-ngl','99','--ctx-size','8192','-ctk','q8_0','-ctv','q8_0' -WindowStyle Hidden" >> "%LOGF%" 2>&1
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
