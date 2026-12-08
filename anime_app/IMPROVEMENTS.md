# Prioritized improvements plan — anime_app

Written from the two completed audits (no re-audit):

> **Note (2026-12-08 repo cleanup):** `PLAN.md` and `COMPARISON.md`, cited
> throughout below, were removed from the repo as stale planning docs.
> Citations into them are historical pointers for context, not live files.
> (`run.bat` mentions likewise predate its removal; the app runs via
> `python -m uvicorn server:app` or the desktop shortcut.)

- **Audit 1 — replacement audit:** verdict **CONDITIONAL NO** — not a full
  pipeline replacement today. The core loop (launch → supervised services →
  render/resume/batch/cancel → storyboard/redo → kits) works on a provisioned
  machine. Blockers B1–B5 plus degrades below.
- **Audit 2 — competitive benchmark** (`COMPARISON.md`, stars verified
  2026-12-06): verdict **NOT best overall / not best in every aspect**.
  Genuinely ahead on: reliability/supervision of a multi-service local GPU
  pipeline (best-in-set evidence) and installer lightness (0.4 MB code-only,
  `PLAN.md:113-124`). Behind on first-run, storyboard editing, breadth,
  extensibility, platforms, and public presence (see §1).

This plan's job is sequencing, not new findings. Every item cites the audit
and a concrete pointer. Effort: **S** ≤ 1 day, **M** 2–5 focused days,
**L** > 1 week / multi-PR. Effort excludes long GPU validation runs, which
are noted under "verify" where they matter.

## 1. Honest position (don't marketing-upgrade this)

| | Evidence |
|---|---|
| **Ahead: reliability/supervision** | In-app supervisor replacing `watchdog.bat` with render-aware recovery, zombie-llama kill, cooldowns, fail-closed-on-unknown-render-state (`supervisor.py:1-27,136-199`; `PLAN.md:140-146`). This is the **one evidenced lead — protect it** (§2). |
| **Ahead, with a tradeoff: installer lightness** | 0.4 MB code-only ZIP (`PLAN.md:113-116`). The tradeoff is the manual ~100 GB model provisioning in Audit 2's "behind" list — lightness is bought by pushing work onto the user. |
| **Behind: first-run/cold start** | Competitors bundle runtimes/models or need no GPU/key; ours needs user-provisioned models (Audit 2). Wizard is detect-only (`setup.py:129-232`). |
| **Behind: storyboard editing** | Ours is read-only + proxied redo (`COMPARISON.md:38-43`); ArcReel/Toonflow edit per shot (Audit 2). |
| **Behind: breadth** | No template gallery, cost tracking, direct publishing, or subtitle/music/voice controls in the creator UI; manual-upload kits only (Audit 2; deliberate in `PLAN.md:148-152`). |
| **Behind: extensibility / platforms / presence** | No MCP server, no CLI, single local provider (vs AutoClip MCP+plugins, MPT dozens of providers); Windows-only, localhost, manual updates; private repo, no LICENSE/screenshots/docs-site (Audit 2; repo state in `PLAN.md:125-134`). |

Do not claim "best in niche" anywhere. The audits support exactly: *strongest
supervision of a local multi-service GPU pipeline in the compared set*, and
nothing broader.

## 2. Non-negotiable invariant (protect the lead)

Nothing below may break the supervisor contract in `supervisor.py:6-22`:

1. While a render is active, the producer owns llama/TTS lifecycle — never
   resurrect them mid-GPU-phase (VRAM eviction is deliberate). Exceptions,
   already coded: dead ComfyUI port, dashboard (`supervisor.py:182-187`).
2. Listening-but-unhealthy ⇒ never pile a second spawn onto the port.
3. Kills only of *verified* pids (name + command line), never by port alone.
4. Per-service spawn cooldowns (`supervisor.py:41`).
5. Unknown render state fails **closed** (`supervisor.py:146-150`).

Sequencing consequence: supervisor-touching items ship **tick tests first**
(`test_anime_app.py` supervisor cases), and feature work that needs a
render-state answer (§4, items 5–7) must reuse the fixed notion of "active"
from item 1, not invent a second one.

## 3. Dependency spine (read before scheduling anything)

```
B5 singleton lock ──before──> boot recovery        [§4 #2 before any test of #1 state]
B3 foreign-render detection ──before/with──> B4 wedged-listener recovery
        (both widen "active"/kill decisions in supervisor.tick — same PR series)
B3 ──before──> token-bucket parity, redo 409, issues fallback   [shared has_active]
setup.py ref validation (exists: setup.py:73-122)
        ──before──> ship cosy prep/install/hybrid/score scripts
        ──before──> voice-change UI                    [§5]
LoRA ship-or-descope decision ──before──> LoRA UI/docs claims   [§4 #10]
per-render overrides plumbing (jobs table + applier)
        ──before──> creator-UI subtitle/music/voice controls   [§5]
        ──before──> MCP tool schemas                       [§6]
native chapter import + rights approval ──before──> direct publishing (gated) [§6]
editable storyboard persistence ──before──> MCP storyboard tools [§6]
job API stable (v1.2 + v1.3) ──before──> MCP server + CLI parity [§6]
headless/portable setup fixes ──before──> cross-platform + updater + honest docs screenshots [§6]
streaming proxy ──before──> embedded dashboard media/websocket parity claims [§4 #8]
```

## 4. v1.2.0 — Correctness / parity blockers

Goal: close Audit 1's B1–B5 (or explicitly descope them) so "replace the
pipeline" can be stated honestly for the core loop (§7). **Cheap wins (S) are
marked ⚡ and can land on any day, in any order relative to the phases below.**

### #1 ⚡ Supervisor is blind to foreign renders — B3
- **Source:** Audit 1, B3 (the ch018 VRAM bug class).
- **Evidence:** `jobs.py:349-360` `has_active()` sees only this instance's
  store + own subprocesses; `supervisor.py:145` trusts it. A same-root
  dashboard/CLI render is invisible, so the supervisor can resurrect
  TTS/llama mid-GPU-phase.
- **Fix sketch:** also treat a live `render.pid` / `render.lock` holder as
  active. The producer already defines the check — `episode_producer.py:1447`
  (`RENDER_PID`), `:1545-1548` (pid + lock holder + fresh heartbeat). Mirror
  that (~15 lines) in `jobs.has_active()` or a small helper the supervisor
  calls; verify pid liveness, don't trust file existence (stale pid files).
  Keep fail-closed semantics on read errors (`supervisor.py:146-150`).
- **Effort:** S. **Risk:** Medium — a false-positive "active" only delays
  recovery (safe direction); a false-negative is the bug. Bias to over-detect.
- **Verify:** tick test with a fake foreign pid file (dead pid ⇒ not active;
  live pid ⇒ no llama/TTS spawn); live: start a CLI/dashboard render, kill
  TTS, confirm supervisor leaves it down until the render ends.

### #2 ⚡ Singleton lock before boot recovery — B5
- **Source:** Audit 1, B5.
- **Evidence:** boot recovery marks `running → interrupted` in store init
  (`jobs.py:221-224`), reached from `lifespan` (`server.py:302-305`) —
  before any port-bind failure can stop a second instance. Two instances on
  one root corrupt each other's job state.
- **Fix sketch:** acquire an exclusive lock (pid/heartbeat file at root,
  mirroring watchdog's heartbeat lock) at app-construction/`__main__` entry,
  **before** `get_store().start()` / store init; second instance exits with a
  clear message naming the holder. Release on shutdown. Windows: open with
  deny-write sharing or `msvcrt.locking` — pick what `json_util`/existing
  code already uses, don't invent a third locking style.
- **Effort:** S. **Risk:** Medium — a leaked lock after a crash bricks launch;
  mitigate with pid-liveness check on contention (stale lock ⇒ steal + log).
- **Verify:** launch two instances on one root; second refuses, first's
  `running` job untouched; kill -9 first, relaunch succeeds.

### #3 Wedged-but-listening TTS/dashboard — B4
- **Source:** Audit 1, B4. Depends on #1 (same tick).
- **Evidence:** only llama gets the listening-but-unhealthy >180 s kill
  (`supervisor.py:42,163-179`, gated `svc == "llama"` at `:172`);
  `kill_verified_service` is llama-only in its current callers. A wedged TTS/dashboard
  holds its port forever and is never recovered.
- **Fix sketch:** generalize the verified-kill: per-service
  (exe name + `--port` match) for TTS (`:5003`) and dashboard (`:8000`),
  same 180 s listening-unhealthy clock, same "never while active except
  dashboard" rules as `supervisor.py:172,182-187`. Dashboard is cheap/no-VRAM,
  so its existing mid-render recovery exception extends naturally; TTS does
  not get the exception.
- **Effort:** M. **Risk:** High if sloppy — killing a merely-slow cold load.
  The clock starts when the port *opens* (`:167-170`), keep that; never kill
  on first tick.
- **Verify:** tick tests per service (listening-unhealthy 179 s ⇒ alive,
  181 s ⇒ verified pids only killed); live: hang a fake listener on :5003,
  confirm recovery within ~2 ticks after 180 s.

### #4 ComfyUI cold-scan double-spawn window
- **Source:** Audit 1, degrade.
- **Evidence:** ComfyUI cooldown is 300 s (`supervisor.py:41`) but a cold
  model scan can exceed it with nothing listening yet; `setup.start_services`
  (`setup.py:384-469`) spawns on "not healthy" with no process-exists check.
- **Fix sketch:** before spawning ComfyUI, check whether a ComfyUI process
  already exists (verified name + `main.py`/port args, same pattern as
  `kill_verified_service`); if yes, stand down and reset the cooldown clock
  instead of spawning. Apply in both `supervisor.tick` and
  `setup._start_services_locked` — one helper, two callers.
- **Effort:** S–M. **Risk:** Medium — process match must not false-positive
  on an unrelated `python.exe`; require the ComfyUI path/port in cmdline.
- **Verify:** tick test with a live fake ComfyUI process + closed :8188 past
  cooldown ⇒ no spawn; live cold-start ComfyUI once, watch for exactly one
  process.

### #5 issues.json ledger freeze when :8000 is down
- **Source:** Audit 1, degrade.
- **Evidence:** resolve button proxies to the dashboard
  (`static/index.html:512` → `/api/pipeline/...`, `server.py:770-806` ⇒ 502
  when :8000 down); meanwhile an unresolved CRITICAL blocks renders
  (`episode_producer.py:2007-2008`, `pipeline/preflight.py:229-251`) with no
  native clear, and the ledger itself lives in `supervisor.py:37`
  (`hermes-skill/scripts/render_supervisor.py`).
- **Fix sketch:** native fallback in anime_app: when the dashboard is down,
  allow resolve/clear against `issues.json` directly using the same
  cross-process lock the ledger already defines
  (`hermes-skill/scripts/render_supervisor.py:44-48`), or queue the resolve and
  apply it on dashboard recovery. Minimum viable: read-only native view +
  "start dashboard / queue resolve" affordance, so a stale CRITICAL never
  hard-blocks with no in-app recourse.
- **Effort:** M. **Risk:** Medium — two writers to one ledger is the classic
  drift bug (see §8). Use the ledger's own lock function; never write the
  JSON unlocked.
- **Verify:** kill :8000, leave an open CRITICAL, resolve natively, render
  unblocks; concurrent resolve from dashboard + app ⇒ file still valid JSON.

### #6 Token bucket bypassed by app jobs
- **Source:** Audit 1, degrade.
- **Evidence:** dashboard spend/grant paths gate on
  `pipeline/tokens.py` (`pipeline_server.py:797,832,868,900,932,961`), but
  app jobs run the producer subprocess directly (`jobs.py:527-554`) without
  touching the bucket — enabling the bucket stops gating app renders.
- **Fix sketch:** at job launch (same point as `quality_applier`,
  `jobs.py:549-554`), spend the render cost when enabled; grant/refund on
  the same failure paths the dashboard uses (`pipeline_server.py:832,900`
  pattern). Import the one bucket implementation; do not reimplement.
- **Effort:** S–M. **Risk:** Low–Medium — double-spend if a job is retried;
  spend once per launch, refund only on pre-render failure, mirror dashboard.
- **Verify:** bucket enabled + insufficient balance ⇒ job fails before GPU
  work with a clear error; balance unchanged after a cancelled pre-render job.

### #7 Per-render overrides ignored (voice_speed, animation_style, …)
- **Source:** Audit 1, degrade.
- **Evidence:** `CreateJobReq` carries only `quality` + `platform`
  (`server.py:43-48`), while the dashboard schema exposes `voice_speed`
  (`pipeline_server.py:1436-1438`), `animation_style` (`:1463-1465`), fps,
  subtitles, music, etc. The dashboard UI sends them; app jobs silently drop
  them.
- **Fix sketch:** add override fields to `CreateJobReq` + jobs table columns
  (migration pattern already at `jobs.py:255-261`), validate against the
  same bounds as `SETTINGS_SCHEMA`, and apply at launch via the existing
  applier hook (`jobs.py:211-214,549-554`) — snapshot per job, restore after,
  never mutate global config at queue time (the comment at `jobs.py:212-213`
  is the rule). This is also the plumbing §5's creator controls and §6's MCP
  schemas stand on.
- **Effort:** M. **Risk:** Medium — global-config races between queued jobs;
  launch-time apply + one worker thread (serial GPU) is what makes it safe.
- **Verify:** queue two jobs with different `voice_speed`; each renders with
  its own value (check producer log/config snapshot); invalid override ⇒ 422.
  Depends on #1 only insofar as redo/409 logic reads `has_active` — already true.

### #8 Streaming proxy (media kinds + websockets unreachable)
- **Source:** Audit 1, degrade.
- **Evidence:** `pipeline_proxy` buffers the whole body both ways
  (`server.py:781,793,804`) and registers no websocket route — dashboard
  media streams and the NiceGUI websocket cannot traverse :8010.
- **Fix sketch:** switch the proxy to `httpx` streaming +
  `StreamingResponse` (and `request.stream()` upstream), exclude
  length-framed media kinds explicitly, add a websocket passthrough route if
  the embedded dashboard still needs it after streaming works. Keep the
  path-traversal guard (`server.py:778-779`) and cookie stripping
  (`:798-803`) untouched.
- **Effort:** M. **Risk:** Medium — streaming changes backpressure/error
  surfaces; a 600 s timeout that was fine buffered (`:787`) needs care.
- **Verify:** proxy a large media response (first byte fast, no full buffer);
  embedded dashboard fully interactive in a real browser (the `PLAN.md:144`
  check, repeated); path-traversal tests still green.

### #9 Batch cap, cross-install renders, native import/rights — alignment items
- **Source:** Audit 1, degrades (grouped; different sizes).
- **Evidence:** app batch cap is a 25-chapter span (`server.py:484-490`) vs
  dashboard queue 200; `render.lock` is per-root (`episode_producer.py:8780`),
  so two installs can render concurrently against one GPU; chapter import
  and rights approval exist only via iframe/proxy (`PLAN.md:136-137`).
- **Fix sketch:**
  - *Batch:* keep 25 until #6 lands, then raise toward 200 **with** an
    admission check (estimated tokens/time, ArcReel-style —
    `COMPARISON.md:18,32-33`). Raising the cap without the bucket is worse.
  - *Cross-install:* derive the render lock location from the shared config
    root (the parent of `chapters_dir` in `config.json`) instead of the
    install root where possible; at minimum, detect a foreign holder via the
    #1 mechanism and refuse with a clear message. True cross-machine is out
    of scope (localhost, single GPU by design).
  - *Import/rights:* native endpoints are §5 work; in v1.2.0 just stop
    claiming parity for them (§4 #11).
- **Effort:** M (batch+lock detection), L (full lock relocation). **Risk:**
  Medium — lock relocation touches the producer; detection-only is safer.
- **Verify:** 26-chapter batch ⇒ 422 stating count (existing behavior);
  two roots, same config ⇒ second render refused/warned, never concurrent.

### #10 Ship the voice tooling; decide LoRA — B1, B2
- **Source:** Audit 1, B1 + B2. **Sequence:** `setup.py` ref work first
  (already exists: `_ref_check`, `setup.py:73-122`),
  then script shipping, then UI in §5.
- **Evidence (B1):** `cosy-server/` contains `prep_ref.py`, `install_ref.py`,
  `build_hybrid.py`, `score_voice.py` (plus `render_hybrid.py`,
  `compare_refs.py`, …), but the installer stages only `server.py` +
  `ref.json.example` (`installer/make_installer.ps1:88-99`). Changing narrator
  voice on an installed copy = hand-editing `ref.json`
  (`installer/README-INSTALL.md:18-19`).
- **Evidence (B2):** `_jobs/stage_*.py` / `train_*.py` exist in the dev tree
  but the installer stages neither `_jobs` nor ai-toolkit/a venv
  (`installer/make_installer.ps1:74-86` — only `anime_app`, `hermes-skill/scripts`,
  `rules`); the template disables LoRA (`:118-127`); README-INSTALL claims
  "The :8000 dashboard can re-enable it" (`installer/README-INSTALL.md:73`),
  which is **false** — `lora_training` is not in `SETTINGS_SCHEMA`
  (`pipeline_server.py:1380-1494`).
- **Fix sketch:**
  - *B1:* stage the curated subset (prep/install/hybrid/score + their
    documented deps) in `make_installer.ps1`; add backend endpoints that run
    them as supervised subprocesses (same pattern as scene redo,
    `server.py:571` area), gated on `_ref_check` reasons so failures are
    specific, not 500s. Ship scripts + backend in v1.2.0; UI in §5.
  - *B2:* **decision gate, pick one and write it down:** (a) ship
    staging scripts + ai-toolkit provisioning (optional, off by default,
    explicit `--lora` install flag) + a `SETTINGS_SCHEMA` entry so the
    dashboard claim becomes true; or (b) descope LoRA training from installed
    copies, fix every doc claim, and scope the "replace the pipeline"
    statement accordingly (§7). Do not ship a half-state where the claim
    exists but the machinery doesn't.
- **Effort:** B1 M; B2(a) L, B2(b) S. **Risk:** B1 Medium (subprocess arg
  hygiene, paths with apostrophes — already a tested hazard, `PLAN.md:90`);
  B2(a) High (training env is the least portable part of the tree).
- **Verify:** clean-extract install ⇒ a voice change completes with no
  hand-editing of `ref.json`; B2(a): train one character's LoRA from an
  installed copy end-to-end. B2(b): grep the shipped docs — no re-enable claim.

### #11 ⚡ Stale docs sweep
- **Source:** Audit 1, degrade; Audit 2 (public presence).
- **Evidence:** README parity claims vs B1–B5 reality; `run.bat` credits the
  watchdog the app replaced (`PLAN.md:141`); README-INSTALL's novel-creation
  pointer and LoRA re-enable claim (`installer/README-INSTALL.md:73`, see #10).
- **Fix sketch:** one docs-only pass aligning every claim with §§4–7 status;
  parity language becomes "core loop + listed exceptions" until §7 closes.
- **Effort:** S. **Risk:** Low (docs), except claiming fixes that haven't
  shipped — write docs in the same PR as each fix.
- **Verify:** fresh-eyes read-through against §7 checklist; no claim without
  a closing checklist line.

**v1.2.0 exit criteria:** §7 Audit-1 column fully checked (or B2 descoped in
writing), 89-test suite green plus new tick/singleton/override
tests, clean-extract install smoke passes.

## 5. v1.3.0 — Authoring completeness

Goal: close Audit 2's editing/breadth gaps that don't need new infrastructure.
Everything here stands on §4 plumbing; nothing here re-litigates §2.

### #12 Editable storyboard (edit per shot, not just view + redo)
- **Source:** Audit 2 (behind: storyboard editing); `COMPARISON.md:19-20,34-43`.
- **Evidence:** storyboard view mirrors dashboard scene status and redo
  proxies to the dashboard (`COMPARISON.md:38-43`); ArcReel/Toonflow edit
  per-shot (Audit 2 benchmark fact).
- **Fix sketch:** per-scene edit (line text, shot/mood, prompt fields the
  producer owns) writing through the producer's own scene files — the
  dashboard remains the authority on scene format; :8010 adds an edit
  endpoint that validates + invalidates the same caches the producer keys on
  (fingerprints, `PLAN.md:27-30`). Redo stays proxied until the producer
  exposes a callable redo; editing without redo is the gap, not redo itself.
- **Effort:** L. **Risk:** High — cache invalidation is where silent wrong
  renders come from; reuse producer fingerprint logic, never fork it.
- **Verify:** edit a scene's line ⇒ still/clip/voice regenerate, unchanged
  scenes untouched (fingerprint proof); concurrent dashboard edit ⇒ conflict
  surfaced, not overwritten.

### #13 Voice-change UI
- **Source:** Audit 1 B1 (backend in §4 #10); Audit 2 (voice controls).
- **Fix sketch:** upload wav + transcript ⇒ prep ⇒ score candidates ⇒
  preview (existing TTS preview path, `clients.py` per `PLAN.md:78-80`) ⇒
  install to `ref.json` atomically, with `_ref_check` reasons shown verbatim
  (`setup.py:73-122`). Audio never held in memory whole; stream to disk.
- **Effort:** M (after #10). **Risk:** Medium — a bad install can kill the TTS
  server at startup (`setup.py:80-82`: missing hybrid file ⇒ lifespan death);
  validate before swapping, keep last-good `ref.json` backup.
- **Verify:** installed-copy voice change happens entirely in-browser;
  broken candidate ⇒specific reason, previous voice still serving.

### #14 Creator-form controls: subtitles / music / voice
- **Source:** Audit 2 (behind: subtitle/music/voice controls); Audit 1 (#7).
- **Fix sketch:** surface the already-schema'd settings (`subtitles`,
  `music_track`, `music_volume`, `voice_speed` — `pipeline_server.py:1416-1462`)
  in the creator form, submitting as per-render overrides via #7. No new
  settings writer: values ride the job, the dashboard stays config authority
  (`COMPARISON.md:59-60`).
- **Effort:** S–M after #7. **Risk:** Low.
- **Verify:** form toggle `subtitles=off` ⇒ .srt-only output; two jobs, two
  music pins, correct beds.

### #15 Native chapter import + rights approval
- **Source:** Audit 1 degrade (iframe/proxy only today).
- **Fix sketch:** native import endpoint (file/text ⇒ chapter files under the
  registry rules the dashboard uses) and a rights-approval surface that
  writes the same rights state the producer gates on. Keep the rights
  *manifest gate* itself producer-owned (`COMPARISON.md:63-64`) — native here
  means no iframe trip, not a second rights system.
- **Effort:** M–L. **Risk:** Medium — rights state is a publishing gate;
  a permissive-by-default bug publishes what shouldn't ship. Default deny.
- **Verify:** import a chapter natively ⇒ renders; unapproved-rights novel ⇒
  publish path still blocked (kit + future §6 publishing).

### #16 Template gallery (lite) + cost/duration visibility
- **Source:** Audit 2 (behind: template gallery, cost tracking);
  `COMPARISON.md:23,48-51` (duration + localStorage presets already landed).
- **Fix sketch:** gallery of style templates with thumbnails from existing
  stills (ArcReel pattern, `COMPARISON.md:11`) backed by the novel
  `art_direction.style` already surfaced (`COMPARISON.md:50-51`); cost =
  token-bucket spend (#6) + wall-clock per job, shown in history. No new
  template *engine* — presets over existing config.
- **Effort:** M. **Risk:** Low.
- **Verify:** pick a template ⇒ job carries its style; history shows
  cost + duration per finished job.

### #17 ⚡ First-run downloader for models/deps (Audit 2 leverage #1)
- **Source:** Audit 2 top-5 #1; Audit 1 degrade (detect-only wizard, exact
  filenames only at preflight). **Do this before #18's shell questions.**
- **Evidence:** wizard detects only (`setup.py:129-232`); models deliberately
  not bundled (`PLAN.md:123-124`, `make_installer.ps1:14-16`).
- **Fix sketch:** pinned manifest (exact filenames/URLs/checksums sourced
  from preflight, not invented) ⇒ resumable, checksum-verified downloads
  into the dirs `detect()` already probes, with progress in the existing
  job/poll UI shape. ⚡ Cheap precursor (S, do in v1.2.0): preflight/wizard
  already *names* every required file — surface those exact names + sizes +
  target paths in the wizard so manual provisioning is guided, not blind.
- **Effort:** L (downloader), S (precursor). **Risk:** High — URLs rot,
  licenses vary per model, partial downloads must never look complete.
  Checksum-or-refuse. **Not** bundling models into release assets (§8).
- **Verify:** clean machine/VM ⇒ wizard downloads to green health with zero
  manual file placement; corrupted download ⇒ detected, re-fetched.

**v1.3.0 exit criteria:** a creator can edit a storyboard, change the voice,
import a chapter, and set subtitle/music/voice per render without leaving
:8010 or touching the dashboard directly; fresh-machine install reaches
green health via the wizard.

## 6. v2.0.0 — Competitive gaps

Goal: Audit 2's structural items, in dependency order. None of this may
unsettle §4–§5; the supervisor lead is the moat, features are not.

### #18 MCP server over the job API (Audit 2 leverage #2)
- **Source:** Audit 2 (behind: extensibility); `COMPARISON.md:26,61-62`
  (deliberately deferred until agents need it — they now do).
- **Fix sketch:** thin MCP wrapper over the *stabilized* REST job API
  (start/poll/cancel/kit + storyboard reads), `poll_after_sec` semantics
  preserved (`PLAN.md:10,40`). No business logic in the wrapper — same rule
  as the producer adapters (`PLAN.md:32-46`). **Gate:** only after #7
  (overrides) and #12 (edit persistence) freeze the schemas MCP would expose;
  an MCP surface over a moving API is a second maintenance burden forever.
- **Effort:** M. **Risk:** Medium — auth is localhost-only by design
  (`PLAN.md:21`); MCP must not widen that implicitly.
- **Verify:** an agent drives novel→episode→kit through MCP tools only;
  tool schemas match REST schemas (generated/shared, not hand-copied).

### #19 CLI parity
- **Source:** Audit 2 (no CLI; MPT has API/CLI/WebUI parity, `PLAN.md:9-10`).
- **Fix sketch:** thin CLI over the same REST API (or same store) — create/
  poll/cancel/kit/health. No duplicate job logic.
- **Effort:** S–M after #18's API freeze. **Risk:** Low.
- **Verify:** scripted chapter render via CLI only; identical kit to web path.

### #20 Direct publishing (gated) + platform breadth (Audit 2 leverage #4)
- **Source:** Audit 2 (behind: direct publishing; kits manual-upload today).
- **Evidence:** deliberate manual-upload stance (`PLAN.md:22-23`,
  `COMPARISON.md:63-64` — rights manifest gates publishing).
- **Fix sketch:** publishing adapters (YouTube first — the only v1 output,
  `PLAN.md:18`) **behind** #15's native rights approval; kit remains the
  fallback and the audit trail. OAuth/credentials stay local-only, stored
  like other local config, never in the repo. Platform expansion beyond
  YouTube-long happens only when a platform is actually demanded — the
  producer already names other platform suffixes (`jobs.py:114-128`), so
  adapters ride that, not a rewrite.
- **Effort:** L per platform. **Risk:** High — credential handling + an
  ungated publish path would break the rights model that justifies manual
  kits. No rights approval ⇒ no publish button, full stop.
- **Verify:** unapproved novel cannot publish via any path; approved novel
  publishes with kit-identical assets; credential never leaves the machine
  except to the platform API.

### #21 Cross-platform + updater (Audit 2 leverage #5, partial)
- **Source:** Audit 2 (behind: Windows-only, manual updates).
- **Fix sketch:** sequence matters: (1) make supervisor/setup path- and
  pid-verification portable (the verified-kill is PowerShell/Win32_CIM,
  `supervisor.py:60-66` — needs a non-Windows equivalent behind the same
  interface); (2) headless Linux/macOS smoke (services are the hard part,
  not the page); (3) release-check updater against existing GitHub releases
  (`PLAN.md:127-130`). **Not** a shell rewrite (§8).
- **Effort:** L. **Risk:** High — pid verification differs per OS; a sloppy
  port kills the wrong thing, which is exactly what §2 forbids.
- **Verify:** supervisor tick suite passes on each OS; updater offers (never
  forces) the latest release; Windows behavior byte-identical.

### #22 ⚡ Public presence (Audit 2 leverage #5, partial)
- **Source:** Audit 2 (behind: private repo, no LICENSE/screenshots/docs);
  `PLAN.md:125-134` (repo exists, private; v1.0.0/v1.0.1 published).
- **Fix sketch:** maintainer decision to flip public + LICENSE + honest
  README (limitations from §1, not competitor-bashing) + screenshots of the
  *actual* current UI. The ⚡ parts (LICENSE, visibility flip, screenshot
  script) are S and can happen any time; the *claims* in the README must
  track §7, so docs-site/community polish waits for v2.0 content.
- **Effort:** S (flip/LICENSE/shots), M (docs site). **Risk:** Low, except
  overselling — a public README claiming parity §7 hasn't closed is worse
  than a private repo.
- **Verify:** a stranger can install from the README alone to green health
  (with #17's guidance); every README claim traces to a §7 line.

### #23 Visual design refresh (incremental)
- **Source:** Audit 2 (behind vs Toonflow/AutoClip native apps; ahead of the
  Streamlit set — keep that honest framing).
- **Fix sketch:** CSS/layout evolution of the existing vanilla page
  (`PLAN.md:83-86` — no build, no CDN), informed by the compared apps'
  creator layouts. No framework migration (§8).
- **Effort:** M, ongoing. **Risk:** Low.
- **Verify:** creator flow unchanged functionally; screenshot diff reviewed.

## 7. "Replace the pipeline?" — declaration checklist

The maintainer may declare **full replacement** only when every line below
is checked with evidence (name the test/smoke run). Until then, the honest
statement is Audit 1's: *core loop works on a provisioned machine;
CONDITIONAL NO for full replacement.*

### Audit 1 blockers — all must close
- [ ] **B1 voice tooling:** §4 #10 shipped; on a clean-extract installed copy,
      a narrator change completes via shipped tooling — zero hand-editing of
      `ref.json`. OR declared out of scope in shipped docs.
- [ ] **B2 LoRA:** §4 #10 decision executed — either train-from-install works
      end-to-end on a new character, or LoRA training is explicitly descoped
      for installed copies in installer + README (no re-enable claim).
- [ ] **B3 foreign renders:** §4 #1 — supervisor never resurrects TTS/llama
      during a dashboard/CLI render (tick test + live check named).
- [ ] **B4 wedged listeners:** §4 #3 — wedged TTS/dashboard recovered by
      verified-pid kill after 180 s; merely-slow cold loads never killed.
- [ ] **B5 singleton:** §4 #2 — second instance refuses before boot recovery;
      first instance's running job never marked `interrupted` by an impostor.

### Audit 1 degrades — must close or be documented limitations
- [ ] issues.json: native clear/fallback when :8000 down (§4 #5), or the
      limitation + workaround is in shipped docs.
- [ ] ComfyUI cold-scan: no double-spawn on a slow first boot (§4 #4).
- [ ] Per-render overrides honored (voice_speed/animation_style at minimum)
      (§4 #7).
- [ ] Chapter import + rights approval reachable without iframe (§5 #15),
      or explicitly listed as dashboard-only in the parity statement.
- [ ] Batch cap aligned with bucket/admission before raising past 25 (§4 #9).
- [ ] Token bucket gates app jobs when enabled (§4 #6).
- [ ] Cross-install concurrent renders prevented or detected+refused (§4 #9).
- [ ] Proxy streams; embedded dashboard media/websocket work via :8010 (§4 #8).
- [ ] Fresh-machine provisioning guided (exact filenames/sizes/paths at
      preflight minimum; downloader §5 #17 for the full close).
- [ ] Docs contain no stale parity/watchdog/re-enable claims (§4 #11).

### Audit 2 — NOT a replacement gate, but the honesty boundary
Full replacement (Audit 1) does **not** imply best-in-niche (Audit 2).
Even with every box above checked, the defensible claim is only:
*"matches the replaced local pipeline, with best-in-set evidenced
supervision."* Best-overall claims additionally require §6 items #
17–#23 evidenced against the same competitor set — and the audits as
written support no such claim today.

## 8. Explicitly NOT doing (and why)

| Tempting work | Verdict | Reason |
|---|---|---|
| Reimplement the dashboard (workbench, pins, settings, review) natively in :8010 | **No** | One authoritative writer per surface (`COMPARISON.md:57-60`); a second settings/scene writer drifts and forks cache semantics. Keep proxy/embed for the long tail; native only where :8010 owns lifecycle (#5 fallback, #7 overrides, #12 edits through producer files). |
| Bundle models (~100 GB) into release assets | **No** | Size, licensing, per-machine variance (`PLAN.md:123-124`). First-run downloader with pinned checksums (#17) gets the same cold-start win without a 100 GB ZIP. |
| Tauri/Electron shell rewrite | **Not now** | The shell is not the bottleneck — pid verification and service recipes are (#21). Revisit only after headless cross-platform works; a shell over a Windows-only supervisor changes nothing users feel (`COMPARISON.md:55-56`). |
| Infinite canvas / 3D previs (Toonflow) | **No** | Duplicates the dashboard workbench; drift guaranteed (`COMPARISON.md:57-58`). |
| Dozens of providers / provider-abstraction layer (MPT-style) | **No (yet)** | Single local provider, one config authority. Revisit only if a second provider is actually adopted; abstraction-first here is pure cost. |
| Ungated auto-publish | **No, ever** | Rights manifest gates publishing by design (`COMPARISON.md:63-64`). §6 #20 publishes only behind native rights approval. |
| New ComfyUI workflow JSON in the app | **No** | Producer owns workflows (`PLAN.md:40-42`); app code inventing JSON loses cache/identity guarantees. |
| React/build step, SSE, auth/LAN binding | **No (v1.x)** | Polling at `poll_after_sec` suffices (`PLAN.md:151`); localhost-only is a locked decision (`PLAN.md:21`). Reopen only for a named user need. |
| Bundling tests/dev scripts/`_jobs` experiments into the installer | **No** | Installer stages curated subsets only (test files already excluded, `make_installer.ps1:75-77`); #10 stages named voice scripts, not the whole `cosy-server/` lab. |

## 9. First five actions, in order

1. **§4 #2 singleton lock** (S, ⚡) — data-corruption class; land before any
   other boot-path change. Tick/boot test from day one.
2. **§4 #1 foreign-render detection** (S, ⚡, ~15 lines) — closes the ch018
   VRAM-bug class; unblocks #3, #5, #6 from sharing a wrong "active".
3. **§4 #11 + #10 docs/decision sweep** (S, ⚡) — delete the false LoRA
   re-enable claim (`README-INSTALL.md:73`), fix watchdog/parity stale
   claims, and record the B2 ship-or-descope decision in writing.
4. **§4 #3 generalized wedged-listener recovery** (M) — immediately after #1,
   same tick-test harness; verified-pid only.
5. **§4 #10 B1 shipping slice** (M) — stage curated cosy scripts in
   `make_installer.ps1`, backend endpoints on `setup.py`'s `_ref_check`,
   clean-extract verification. (UI is §5 #13, after backend proves out.)

Cheap-win bundle (⚡, any order, <1 day each): #1, #2, #11, the §5 #17
preflight-naming precursor, §6 #22 LICENSE/visibility/screenshots when the
maintainer is ready. Everything else is structural and sequenced by §3.

---
*Skipped: re-auditing — all findings above trace to Audit 1/Audit 2 pointers;
no code was changed. Risk: effort sizes are planning estimates, and B2(a) /
lock relocation (#9) may grow once scoped against the live tree.*
