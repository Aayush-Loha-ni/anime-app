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
        For llama specifically, a port listening-but-unhealthy for
        >180s straight is killed (verified llama-server pids only)
        so the next tick relaunches clean.
      - per-service spawn cooldowns stop relaunch-per-tick wars while
        cold model loads (ComfyUI 2-4 min) are in flight.
  * healthy ticks clear the unhealthy clock.

Disable with ANIME_APP_SUPERVISOR=0; interval via
ANIME_APP_SUPERVISOR_INTERVAL (seconds, default 60, min 5).
"""
import os
import socket
import subprocess
import threading
import time

import clients
import setup as setup_mod

PORTS = {"llama": 8080, "tts": 5003, "comfyui": 8188, "dashboard": 8000}
# start_services want-keys vs clients.health keys (llama -> llm).
HEALTH_KEY = {"llama": "llm", "tts": "tts", "comfyui": "comfyui",
              "dashboard": "dashboard"}
COOLDOWNS = {"llama": 300, "comfyui": 300, "tts": 180, "dashboard": 120}
ZOMBIE_AFTER_S = 180


def port_open(port, host="127.0.0.1", timeout=1.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def kill_verified_llama(port=8080):
    """Kill llama-server processes bound to `port` (watchdog's zombie
    step, narrowed): only processes NAMED llama-server.exe whose command
    line carries --port <port>. Returns killed pids. Never touches
    anything else."""
    if os.name != "nt":
        return []
    ps = ("(Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\")"
          " | Where-Object { $_.CommandLine -match '--port(?:=+|\\s+)%d(?:\\s|$)' }"
          " | ForEach-Object { $_.ProcessId }") % port
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive",
                            "-Command", ps],
                           capture_output=True, text=True, timeout=30)
        pids = [int(x) for x in (r.stdout or "").split() if x.strip().isdigit()]
    except Exception:
        return []
    killed = []
    for pid in pids:
        try:
            r = subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                               capture_output=True, timeout=20)
            if r.returncode == 0:
                killed.append(pid)
        except Exception:
            pass
    return killed


class Supervisor:
    def __init__(self, store=None, root=None, interval=None,
                 health_fn=None, starter_fn=None, port_open_fn=None,
                 killer_fn=None, now_fn=time.time):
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
        self.killer_fn = killer_fn or kill_verified_llama
        self.now_fn = now_fn
        self._stop = threading.Event()
        self._thread = None
        self._last_spawn = {}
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

    # -- one tick (also the unit-test entry point) ------------------------
    def tick(self):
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
                # Booting or wedged: never pile on. Llama zombie special
                # case: listening-but-unhealthy for ZOMBIE_AFTER_S means
                # the process holds the port but never serves -- kill the
                # verified owners so a later tick relaunches clean. The
                # clock starts when the port is first seen listening (and
                # resets whenever it closes), so a port that only just
                # opened after a long outage is never killed on sight.
                since = self._listening_since.setdefault(svc, now)
                if svc == "llama" and not active \
                        and now - since > ZOMBIE_AFTER_S:
                    try:
                        self.killer_fn(port)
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
            if now - self._last_spawn.get(svc, float("-inf")) < COOLDOWNS[svc]:
                continue
            want[svc] = True
        if want:
            for svc in want:
                self._last_spawn[svc] = now
            try:
                self.starter_fn(want)
            except Exception:
                pass
        return want

    def _loop(self):
        while not self._stop.is_set():
            try:
                if self.enabled():
                    self.tick()
            except Exception:
                pass  # a supervisor that dies on one bad tick supervises nothing
            self._stop.wait(self.interval)
