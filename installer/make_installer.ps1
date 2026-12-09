<#
.SYNOPSIS
  Builds the Anime Creator portable package (and Setup.exe if Inno Setup exists).

.DESCRIPTION
  Stages code only -- anime_app (with the pipeline staged inside it at
  anime_app/hermes-skill/scripts by hermes-skill/stage_pipeline.py) + rules +
  cosy-server/server.py + the curated voice-tooling scripts (prep/install/
  hybrid/score family, scripts only) + launchers -- into
  build\staging\AnimeApp, generates
  hermes-skill/scripts/config.template.json from the live config.json with
  __HOME__/__ROOT__ tokens (the first-run wizard substitutes them), then
  zips it to dist\AnimeApp-Portable.zip. With -SetupExe, also compiles
  installer\AnimeApp.iss when iscc is found (PATH or the standard Inno 6
  locations); without Inno it warns and still produces the portable ZIP.

  Models are deliberately NOT bundled: they are tens of GB and per-machine.
  The installed app detects and connects the machine's existing llama.cpp /
  ComfyUI / GGUFs in its "Connect models" panel.
#>
param(
    [string]$OutDir = "",
    [string]$Version = "",
    [switch]$SetupExe
)
$ErrorActionPreference = 'Stop'
if (-not $Version) {
    # Default from the app's own stamp so a local build can never
    # silently ship a stale version (release CI verifies all stamps).
    $Version = (Select-String -Path (Join-Path $PSScriptRoot '..\anime_app\server.py') -Pattern 'APP_VERSION = "([^"]+)"').Matches[0].Groups[1].Value
}
# $Version flows into the iscc /DAppVersion define and (in CI) an artifact
# name, so it must be a plain dotted version: reject spaces/quotes/path
# separators instead of letting them break Inno's command-line parsing.
if ($Version -notmatch '^\d+(\.\d+)*([-\+][0-9A-Za-z.\-]+)?$') {
    throw "invalid -Version '$Version' (expected e.g. 1.0.0 or 1.1.0-beta.1, no leading v)"
}
$Here = $PSScriptRoot
$Root = Split-Path -Parent $Here
if (-not $OutDir) { $OutDir = Join-Path $Root 'dist' }
$Staging = Join-Path $Here 'build\staging\AnimeApp'

function Copy-Tree($src, $dst, $xd = @(), $xf = @()) {
    $args = @($src, $dst, '/E', '/NFL', '/NDL', '/NJH', '/NJS')
    if ($xd.Count) { $args += '/XD'; $args += $xd }
    if ($xf.Count) { $args += '/XF'; $args += $xf }
    & robocopy @args | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($src -> $dst, rc=$LASTEXITCODE)" }
}
function Write-Utf8NoBom($path, $text) {
    # PS 5.1 Set-Content -Encoding UTF8 writes a BOM, which breaks Python's
    # json.loads on the file. Write BOM-free explicitly.
    [IO.File]::WriteAllText($path, $text, [Text.UTF8Encoding]::new($false))
}
# Tokenize THIS build machine's profile prefix ($env:USERPROFILE) -- plus,
# generically, ANY C:\Users\<name>\ prefix (the committed config.json was
# written on the dev machine; CI builds as a different user) -- so the
# shipped template/config.yaml never embed a build machine's username.
# The first-run wizard (anime_app/setup.py _substitute) reverses __HOME__
# for every string value, so tokenizing any path-bearing value is safe.
$HomePrefix = $env:USERPROFILE
function HomeToken($s) {
    if (-not $s) { return $s }
    $out = [string]$s
    if ($HomePrefix) {
        $out = $out -replace [regex]::Escape($HomePrefix + '\'), '__HOME__\'
        $out = $out -replace [regex]::Escape(($HomePrefix -replace '\\', '/') + '/'), '__HOME__/'
    }
    $out = $out -replace '(?i)[A-Z]:\\Users\\[^\\]+\\', '__HOME__\'
    $out = $out -replace '(?i)[A-Z]:/Users/[^/]+/', '__HOME__/'
    return $out
}

# Python (3.11+) is required BEFORE wiping staging: stage_pipeline.py runs
# on it, and a late/missing check would destroy the previous staging tree
# before failing. Get-Command alone passes the Microsoft Store stub.
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "python not found on PATH -- required to stage hermes-skill/scripts (hermes-skill/stage_pipeline.py)"
}
python -c "import sys; exit(0 if sys.version_info[0:2] >= (3,11) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.11+ required to stage hermes-skill/scripts (found: $(python --version 2>&1))" }

Write-Host "Staging -> $Staging"
if (Test-Path $Staging) { Remove-Item $Staging -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Staging | Out-Null

Copy-Tree (Join-Path $Root 'anime_app') (Join-Path $Staging 'anime_app') `
    @('__pycache__', 'logs', 'kits', '.pytest_cache') @('jobs.db', 'jobs.db-wal', 'jobs.db-shm', 'jobs.db.singleton', 'jobs.db.corrupt-*', '*.pyc', 'test_*.py', 'config.json', '*.bak-animeapp', '.env', 'local.config', 'dev.config', 'local.yaml', 'dev.yaml', 'app.config')
# A husk anime_app/hermes-skill/ copied in from a dirty dev tree (leftover
# staged copy or wizard output) must not survive into the shipment:
# stage_pipeline.py writes fresh files but never deletes extras.
$husk = Join-Path $Staging 'anime_app\hermes-skill'
if (Test-Path $husk) { Remove-Item $husk -Recurse -Force }
# The pipeline (hermes-skill/scripts + pipeline_server + modules) is STAGED
# into anime_app/hermes-skill/scripts from the root tree at build time by
# hermes-skill/stage_pipeline.py (depth transforms applied; no test_*.py,
# no config.json) -- fail loudly if python is missing/fails rather than
# shipping an app with no pipeline. (Python presence/version checked
# before the staging wipe above.)
& python (Join-Path $Root 'hermes-skill\stage_pipeline.py') (Join-Path $Staging 'anime_app\hermes-skill\scripts')
if ($LASTEXITCODE -ne 0) { throw "stage_pipeline.py failed (rc=$LASTEXITCODE)" }
# pipeline/config.yaml ships verbatim and carries the dev machine's
# absolute ComfyUI paths (gap-filler defaults; config.json wins on any
# disagreement, and the wizard rewrites config.json from the tokenized
# template) -- tokenize the staged copy like the template.
$yamlPath = Join-Path $Staging 'anime_app\hermes-skill\scripts\pipeline\config.yaml'
if (Test-Path $yamlPath) {
    Write-Utf8NoBom $yamlPath (HomeToken (Get-Content $yamlPath -Raw))
}
# Desktop shell (Tauri): when built (cargo release + build_sidecar.py), stage
# AnimeCreator.exe + embedded CPython runtime beside anime_app; shortcuts then
# launch the native window. Absent build -> shortcuts fall back to the
# pywebview bat launcher. CI always builds it; local runs may skip.
$tauriExe = Join-Path $Root 'desktop-tauri\target\release\anime-creator.exe'
$sidecarPython = Join-Path $Root 'desktop-tauri\dist-sidecar\python'
$HasTauri = (Test-Path $tauriExe) -and (Test-Path $sidecarPython)
if ($HasTauri) {
    Copy-Item $tauriExe (Join-Path $Staging 'AnimeCreator.exe')
    Copy-Tree $sidecarPython (Join-Path $Staging 'python') @('__pycache__') @('*.pyc')
    $sidecarExe = Join-Path $Root 'desktop-tauri\src-tauri\binaries\anime-server-x86_64-pc-windows-msvc.exe'
    if (Test-Path $sidecarExe) { Copy-Item $sidecarExe (Join-Path $Staging 'anime-server-x86_64-pc-windows-msvc.exe') }
    # The staged sidecar copy sits outside python/, so it needs the runtime
    # DLLs beside it to load at all (fallback spawn path in lib.rs).
    foreach ($dll in (Get-ChildItem $sidecarPython -Filter '*.dll' -File)) {
        Copy-Item $dll.FullName (Join-Path $Staging $dll.Name)
    }
    Write-Host "Staged Tauri desktop shell (AnimeCreator.exe + embedded python)"
} else {
    Write-Warning "Tauri build not found -- shortcuts will use run_app_desktop.bat. Build with: python desktop-tauri/scripts/build_sidecar.py; cargo build --release --manifest-path desktop-tauri/src-tauri/Cargo.toml"
}
Copy-Tree (Join-Path $Root 'rules') (Join-Path $Staging 'rules')

New-Item -ItemType Directory -Force -Path (Join-Path $Staging 'cosy-server') | Out-Null
Copy-Item (Join-Path $Root 'cosy-server\server.py') (Join-Path $Staging 'cosy-server\server.py')
# Curated voice tooling (B1, anime_app/voice.py runs these as subprocesses):
# scripts only -- still NO ref.json, ref wavs, or other cosy-server state.
# Only prep/install are executed by shipped code; score_voice/verify_voice are
# manual QA tools with correct-by-default flags. The experiment scripts
# (rerank/pick_ref/hybrid builders/compare/voice_diag) stay repo-tracked for
# dev use but are NOT staged: their defaults point at dev-only artifacts.
# rescore_wer.py likewise not staged: it imports the dev-only ab_refs.py.
foreach ($f in 'prep_ref.py', 'install_ref.py', 'score_voice.py', 'verify_voice.py') {
    $src = Join-Path $Root "cosy-server\$f"
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $Staging "cosy-server\$f")
    } else {
        Write-Warning "voice script missing, not staged: $f"
    }
}
$refExample = @'
{
  "text": "REPLACE_WITH_EXACT_TRANSCRIPT_OF_YOUR_REFERENCE_CLIP",
  "wav": "cosy-server/ref.wav",
  "x_vector_only": false,
  "language": "English",
  "narrator": { "enabled": false }
}
'@
Write-Utf8NoBom (Join-Path $Staging 'cosy-server\ref.json.example') $refExample

Copy-Item (Join-Path $Root 'comfy_launch.ps1') (Join-Path $Staging 'comfy_launch.ps1')

# LoRA dataset staging + training wrappers (plan #10 decision: scripts ship,
# training EXECUTION stays a manual dev-machine step -- ai-toolkit and its
# venv are not bundled; see README-INSTALL).
New-Item -ItemType Directory -Force -Path (Join-Path $Staging '_jobs') | Out-Null
foreach ($f in 'stage_style_dataset.py', 'stage_character_dataset.py',
               'stage_dataset_from_stills.py', 'train_style_lora.py',
               'train_lora.py') {
    $src = Join-Path $Root "_jobs\$f"
    if (Test-Path $src) { Copy-Item $src (Join-Path $Staging "_jobs\$f") }
    else { Write-Warning "missing _jobs\$f -- skipped" }
}
Copy-Item (Join-Path $Root 'app.config') (Join-Path $Staging 'app.config') -ErrorAction SilentlyContinue
if (Test-Path (Join-Path $Root 'LICENSE')) {
    Copy-Item (Join-Path $Root 'LICENSE') (Join-Path $Staging 'LICENSE')
} else {
    Write-Warning "LICENSE missing at repo root -- not staged"
}
foreach ($f in 'install.bat', 'run_app.bat', 'run_app_desktop.bat', 'requirements.txt', 'requirements-tts.txt', 'README-INSTALL.md') {
    Copy-Item (Join-Path $Here $f) (Join-Path $Staging $f)
}

# --- config.template.json from the live config, machine paths tokenized ---
# Generated by the shared python implementation (stage_pipeline.py
# --template; tokenization/secret-stripping verified dict-equal to the
# old PowerShell block). Python presence is already enforced by the
# staging step above.
$cfgSrc = Join-Path $Root 'hermes-skill\scripts\config.json'
if (-not (Test-Path $cfgSrc)) { $cfgSrc = Join-Path $Root 'hermes-skill\scripts\config.example.json' }
& python (Join-Path $Root 'hermes-skill\stage_pipeline.py') --template `
    $cfgSrc `
    (Join-Path $Staging 'anime_app\hermes-skill\scripts\config.template.json')
if ($LASTEXITCODE -ne 0) { throw "stage_pipeline.py --template failed (rc=$LASTEXITCODE)" }

# --- empty working layout (legacy novel at root + novels registry) ---
foreach ($d in 'chapters', 'videos', 'scenes', 'images', 'voice',
               'characters', 'music', 'sfx', 'novels') {
    New-Item -ItemType Directory -Force -Path (Join-Path $Staging $d) | Out-Null
    # Compress-Archive drops empty directories from the ZIP; a .keep
    # placeholder preserves the layout (apply() would recreate them too).
    # Safe extensions: chapter listing globs only *.txt/*.md.
    Write-Utf8NoBom (Join-Path $Staging "$d\.keep") ""
}
# No novels\index.json is shipped: pipeline load_index() tolerates a
# missing file ([]), and omitting it stops a Setup.exe upgrade from
# overwriting the user's live novels registry with an empty one
# ([Files] ignoreversion replaces every shipped file).

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$zip = Join-Path $OutDir 'AnimeApp-Portable.zip'
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path (Join-Path $Staging '*') -DestinationPath $zip
$mb = [math]::Round((Get-Item $zip).Length / 1MB, 1)
Write-Host "Portable package: $zip ($mb MB)"

if ($SetupExe) {
    $iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source
    if (-not $iscc) {
        foreach ($cand in 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
                          'C:\Program Files\Inno Setup 6\ISCC.exe',
                          'C:\ProgramData\chocolatey\bin\ISCC.exe') {
            if (Test-Path $cand) { $iscc = $cand; break }
        }
    }
    if ($iscc) {
        $isccArgs = @((Join-Path $Here 'AnimeApp.iss'), "/DSourceDir=$Staging", "/DOutDir=$OutDir", "/DAppVersion=$Version")
        if ($HasTauri) { $isccArgs += "/DHasTauriExe=1" }
        & $iscc @isccArgs
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed (rc=$LASTEXITCODE)" }
        Write-Host "Setup.exe built in $OutDir"
    } else {
        Write-Warning "iscc (Inno Setup 6) not found -- skipped Setup.exe. Install Inno Setup, then re-run with -SetupExe. The portable ZIP above is complete."
    }
}
Write-Host "Done. Staging left at $Staging for inspection."
