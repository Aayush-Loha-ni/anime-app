"""Service supervisor loop -- the watchdog replacement inside the app.

watchdog.bat ran a 60s recovery loop with hard-won guards. This is the
same contract, sized for the app:

  * probe all services each tick (clients.health)
  * a down service is restarted via setup.start_services -- but ONLY
    when safe:
      - while a render job is active, the producer owns service
        lifecycle (it evicts TTS/LLM for VRAM on purpose): resurrecting
        them would steal the board mid-clip. The exceptions are a DEAD
        ComfyUI port (nothing listening -- a render blocked on it
        deadlocks, so recovery is always right there) and the dashboard
        (a cheap API process holding no VRAM; watchdog recovered it
        mid-render too).
      - a port that accepts TCP but fails health is booting or wedged:
        never pile a second spawn onto it (the llama bind-race zombie).
        Llama/TTS/dashboard listening-but-unhealthy for >180s straight
        have their verified owners killed (name + script/port command
        line, never by port alone) so the next tick relaunches clean;
        ComfyUI is exempt (cold scan). Mid-render only the dashboard
        kill applies -- TTS/llama belong to the producer then.
      - per-service spawn cooldowns stop relaunch-per-tick wars while
        cold model loads (ComfyUI 2-4 min) are in flight; a ComfyUI
        process found already starting (port still closed) resets the
        comfy cooldown instead of a second spawn.
  * healthy ticks clear the unhealthy clock.

On dev machines also running watchdog.bat, a fresh watchdog.lock
heartbeat makes this supervisor stand down and let the bat loop own
recovery (the shipped installer stages no watchdog.bat).

Disable with ANIME_APP_SUPERVISOR=0; interval via
ANIME_APP_SUPERVISOR_INTERVAL (seconds, default 60, min 5).
"""
import json
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import clients
import setup as setup_mod

PORTS = {"llama": 8080, "tts": 5003, "comfyui": 8188, "dashboard": 8000}
# start_services want-keys vs clients.health keys (llama -> llm).
HEALTH_KEY = {"llama": "llm", "tts": "tts", "comfyui": "comfyui",
              "dashboard": "dashboard"}
COOLDOWNS = {"llama": 300, "comfyui": 300, "tts": 180, "dashboard": 120}
ZOMBIE_AFTER_S = 180
# watchdog.bat's WD_STALE_S default (WD_INTERVAL=60 -> 60*4+60): a
# watchdog.lock heartbeat younger than this means the bat loop is alive.
WATCHDOG_STALE_S = 300


def port_open(port, host="127.0.0.1", timeout=1.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _process_rows(name_filter):
    """CIM rows matching a WQL name filter, via setup's canonical fetch.
    [] on any failure -- kill decisions on unknown rows must be 'kill
    nothing', never 'kill by port alone'."""
    return setup_mod._python_process_rows(name_filter)


def _posix_process_rows():
    """(pid, name, cmdline) rows in the CIM dict shape, off-Windows:
    /proc on Linux, psutil or `ps` elsewhere. [] on any failure --
    same kill-nothing-on-unknown contract as the CIM path."""
    rows = []
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for p in proc_root.iterdir():
            if not p.name.isdigit():
                continue
            try:
                cmd = _proc_cmdline((p / "cmdline").read_bytes())
                if not cmd:
                    continue
                try:
                    name = os.path.basename(os.readlink(p / "exe"))
                except OSError:
                    name = cmd.split()[0].rsplit("/", 1)[-1]
                rows.append({"ProcessId": int(p.name), "Name": name,
                             "CommandLine": cmd})
            except (OSError, ValueError):
                continue
        return rows
    try:
        import psutil
        for pr in psutil.process_iter(["pid", "name", "cmdline"]):
            rows.append({"ProcessId": pr.info["pid"],
                         "Name": pr.info.get("name") or "",
                         "CommandLine": " ".join(pr.info.get("cmdline") or [])})
        return rows
    except Exception:
        pass
    try:
        r = subprocess.run(["ps", "-axo", "pid=,comm=,args="],
                           capture_output=True, text=True, timeout=20)
        return _parse_ps_output(r.stdout or "")
    except Exception:
        return []


def _proc_cmdline(raw):
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


def _parse_ps_output(text):
    rows = []
    for line in (text or "").splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit():
            rows.append({"ProcessId": int(parts[0]),
                         "Name": os.path.basename(parts[1]),
                         "CommandLine": parts[2]})
    return rows


_PORT_ARG = re.compile(r"--port(?:=+|\s+)[\"']?(\d+)", re.I)


def _matching_pids(rows, svc, port):
    """Pure verified-owner filter over CIM rows. llama: named
    llama-server.exe AND carrying --port <port> (its historical rule).
    tts/dashboard: named python* AND command line carrying the expected
    script tail (cosy-server/server.py, pipeline_server.py); a --port
    arg, when present, must match -- it is usually absent, since both
    servers take their port from config, not argv."""
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        try:
            pid = int(row.get("ProcessId"))
        except (TypeError, ValueError):
            continue
        name = str(row.get("Name") or "").lower()
        cmd = str(row.get("CommandLine") or "")
        if svc == "llama":
            m = _PORT_ARG.search(cmd)
            if name not in ("llama-server.exe", "llama-server") or not m \
                    or int(m.group(1)) != port:
                continue
        else:
            if not name.startswith("python"):
                continue
            script = "cosy-server/server.py" if svc == "tts" \
                else "pipeline_server.py"
            # The script must be the launched program (first non-flag
            # argv token), not merely mentioned in another tool's args
            # ("python watcher.py pipeline_server.py" owns nothing).
            import shlex
            try:
                tokens = [t.strip("\"'").replace("\\", "/")
                          for t in shlex.split(cmd, posix=False)]
            except ValueError:
                tokens = re.findall(r'[^\s"\']+', cmd.replace("\\", "/"))
            pos = 2 if len(tokens) > 1 and tokens[1].startswith("-") else 1
            if len(tokens) <= pos:
                continue
            target = tokens[pos]
            if target != script and not target.endswith("/" + script):
                continue
            m = _PORT_ARG.search(cmd)
            if m and int(m.group(1)) != port:
                continue
        out.append(pid)
    return out


def _taskkill(pids):
    killed = []
    for pid in pids:
        try:
            if os.name == "nt":
                r = subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                                   capture_output=True, timeout=20)
                if r.returncode == 0:
                    killed.append(pid)
            else:
                import signal
                os.kill(pid, signal.SIGTERM)
                time.sleep(0.3)
                try:
                    os.kill(pid, 0)
                except OSError:
                    killed.append(pid)
                    continue
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
        except Exception:
            pass
    return killed


def kill_verified_service(svc, port=None):
    """Kill only verified owners of `svc`'s port (watchdog's zombie step,
    generalized): name + script-tail/port command-line match.
    Returns killed pids; never touches anything unverified."""
    port = PORTS[svc] if port is None else port
    if os.name == "nt":
        name_filter = "Name='llama-server.exe'" if svc == "llama" \
            else "Name LIKE 'python%'"
        rows = _process_rows(name_filter)
    else:
        rows = _posix_process_rows()
    return _taskkill(_matching_pids(rows, svc, port))


class Supervisor:
    def __init__(self, store=None, root=None, interval=None,
                 health_fn=None, starter_fn=None, port_open_fn=None,
                 killer_fn=None, now_fn=time.time, comfy_exists_fn=None):
        self.store = store
        self.root = root
        env_iv = os.environ.get("ANIME_APP_SUPERVISOR_INTERVAL")
        try:
            iv = int(env_iv) if env_iv else 60
        except (TypeError, ValueError):
            iv = 60
        try:
            self.interval = max(5, int(interval)) if interval else max(5, iv)
        except (TypeError, ValueError):
            self.interval = max(5, iv)
        self.health_fn = health_fn or clients.health
        self.starter_fn = starter_fn or (
            lambda want: setup_mod.start_services(root=self.root, want=want))
        self.port_open_fn = port_open_fn or port_open
        # killer_fn(svc, port) -> killed pids; verified owners only.
        self.killer_fn = killer_fn or kill_verified_service
        self.now_fn = now_fn
        self.comfy_exists_fn = comfy_exists_fn or \
            setup_mod.comfy_process_exists
        self._stop = threading.Event()
        self._thread = None
        self._last_spawn = {}
        self._spawn_fails = {}
        # When each service's port was first seen LISTENING while unhealthy
        # (the zombie clock). A closed port resets it: time spent down does
        # not count toward "listening but never serving".
        self._listening_since = {}

    # -- lifecycle --------------------------------------------------------
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            self._stop.clear()  # revive a thread caught mid-exit after stop()
            return self._thread
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="anime-supervisor")
        self._thread.start()
        return self._thread

    def stop(self):
        self._stop.set()
        # Join (bounded): without it a stop()+start() pair (lifespan
        # re-entry) can see the old thread still alive, skip spawning a
        # new one, and the old one then exits on the set event -- leaving
        # a supervisor that looks started but supervises nothing.
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=30)

    def enabled(self):
        return os.environ.get("ANIME_APP_SUPERVISOR", "1") != "0"

    def _watchdog_owns(self):
        """True while watchdog.bat's lock heartbeat is fresh: the bat
        loop then owns recovery and this supervisor must not double-
        respawn. Fail-open (any doubt = normal supervision): stand
        down only on positive evidence of a live heartbeat. Wall
        clock, not now_fn: the lock mtime is wall-clock epoch, like
        watchdog.bat's own Get-Date age check."""
        root = Path(self.root) if self.root else setup_mod.ROOT
        lock = root / "watchdog.lock"
        try:
            age = time.time() - lock.stat().st_mtime
            # Lower bound: a future-dated mtime (clock set back after the
            # watchdog died) is a large negative age, which a plain
            # `< stale` check would treat as fresh forever. WATCHDOG_STALE_S
            # assumes watchdog.bat's default WD_INTERVAL=60; a custom
            # interval changes the bat's stale window to interval*4+60
            # and this constant no longer matches -- documented coupling.
            return lock.is_dir() and -60 <= age < WATCHDOG_STALE_S
        except OSError:
            return False

    # -- one tick (also the unit-test entry point) ------------------------
    def tick(self):
        if self._watchdog_owns():
            return {}  # watchdog.bat owns recovery this tick
        now = self.now_fn()
        try:
            health = self.health_fn()
        except Exception:
            return {}  # blind supervisor spawns nothing (loop also guards)
        active = False
        if self.store is not None:
            try:
                active = bool(self.store.has_active())
            except Exception:
                # Unknown render state fails CLOSED, like watchdog's
                # :render_active exit-2 ("leaving :8080 alone"): spawning
                # llama/TTS over a possibly-live render steals its VRAM.
                active = True
        want = {}
        for svc, port in PORTS.items():
            entry = health.get(HEALTH_KEY[svc]) if isinstance(health, dict) else None
            ok = bool(entry.get("ok")) if isinstance(entry, dict) else False
            if ok:
                self._listening_since.pop(svc, None)
                continue
            listening = False
            try:
                listening = bool(self.port_open_fn(port))
            except Exception:
                listening = False
            if listening:
                # Booting or wedged: never pile on. Zombie case:
                # listening-but-unhealthy for ZOMBIE_AFTER_S means the
                # process holds the port but never serves -- kill the
                # verified owners so a later tick relaunches clean. The
                # clock starts when the port is first seen listening (and
                # resets whenever it closes or health returns), so a port
                # that only just opened is never killed on sight, and a
                # merely-slow cold load inside the window is safe.
                # Applies to llama/tts/dashboard -- never ComfyUI, whose
                # cold scan legitimately listens-but-unhealthy for
                # minutes. While a render is ACTIVE (own job or foreign,
                # via has_active) only the dashboard may be killed: TTS
                # is the producer's to take down for VRAM, and llama
                # likewise; dashboard is cheap/no-VRAM and keeps its
                # long-standing mid-render recovery exception.
                since = self._listening_since.setdefault(svc, now)
                if svc != "comfyui" and now - since > ZOMBIE_AFTER_S \
                        and (svc == "dashboard" or not active):
                    try:
                        self.killer_fn(svc, port)
                    except Exception:
                        pass
                    self._listening_since.pop(svc, None)
                continue
            self._listening_since.pop(svc, None)
            # Port closed: genuinely down.
            if active and svc not in ("comfyui", "dashboard"):
                # Producer owns llama/TTS mid-render (VRAM eviction). A
                # dead ComfyUI port blocks the render itself, and the
                # dashboard is a cheap API process (watchdog recovered it
                # mid-render too) -- both always recover.
                continue
            if now - self._last_spawn.get(svc, float("-inf")) < COOLDOWNS[svc] * min(self._spawn_fails.get(svc, 0) + 1, 8):
                continue
            if svc == "comfyui":
                # Cold scan past cooldown with nothing listening yet: a
                # ComfyUI process may already be starting. Stand down
                # and reset the cooldown clock instead of double-spawn.
                try:
                    exists = bool(self.comfy_exists_fn())
                except Exception:
                    exists = False
                if exists:
                    self._last_spawn[svc] = now
                    continue
            want[svc] = True
        if want:
            for svc in want:
                self._last_spawn[svc] = now
            try:
                res = self.starter_fn(want) or {}
            except Exception:
                res = {}
            errs = {e.get("service") for e in (res.get("errors") or [])
                    if isinstance(e, dict)}
            for svc in want:
                if svc in errs:
                    self._spawn_fails[svc] = self._spawn_fails.get(svc, 0) + 1
                else:
                    self._spawn_fails.pop(svc, None)
        return want

    def _loop(self):
        while not self._stop.is_set():
            try:
                if self.enabled():
                    self.tick()
            except Exception:
                pass  # a supervisor that dies on one bad tick supervises nothing
            self._stop.wait(self.interval)
