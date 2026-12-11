"""Job store + single worker for the anime app.

One GPU renders one episode at a time, so the queue is a SQLite table and a
single worker thread -- no Celery/Redis. The worker runs the existing
producer as a subprocess (it owns ComfyUI/llama/TTS calls, cache keys and QA
gates); this module only tracks the job, mirrors the producer's own
progress file, and finds the output afterwards.

Producer contracts reused here (episode_producer.py):
  * progress: <root>/progress_live.json {phase, percent, detail, eta, log[]}
  * cancel:   write <root>/stop.requested (producer polls should_stop())
  * output:   novels/<novel>/videos/chNNN_youtube.mp4 (+ .v1/.v2 rotations)
"""
import configparser
import importlib.util
import inspect
import json
import logging
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import autoshutdown
import keepawake

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def pipeline_scripts_dir(root=None):
    """Pipeline scripts dir under a layout root: shipped staged copy
    first, dev tree second; shipped path when neither exists (the
    shipped write target). <root> defaults to this install's root.
    Candidate sentinel is episode_producer.py ONLY: a template-only husk
    (wizard output without code) must not shadow a complete dev tree,
    and a bare exists() is fooled by leftover husks (config.json +
    __pycache__). Setup fixtures that stage a template-only dir still
    resolve correctly via the shipped-path fallback below."""
    root = Path(root) if root and str(root) != "." else ROOT
    for cand in (root / "anime_app" / "hermes-skill" / "scripts",
                 root / "hermes-skill" / "scripts"):
        if (cand / "episode_producer.py").is_file():
            return cand
    return root / "anime_app" / "hermes-skill" / "scripts"


SCRIPTS = pipeline_scripts_dir()
DB_PATH = HERE / "jobs.db"
LOG_DIR = HERE / "logs"
PROGRESS_FILE = ROOT / "progress_live.json"
STOP_FILE = ROOT / "stop.requested"
CANCEL_GRACE_S = 60  # stop.requested first; kill the tree only after this

logger = logging.getLogger(__name__)

_novels_mod = None


def novels_module():
    """Load pipeline/novels.py by path -- the registry's source of truth.

    Importing the `pipeline` package would run its __init__; novels.py has no
    top-level pipeline imports, so loading the file directly is side-effect
    free. A missing/broken staged pipeline fails loud (no local shim):
    wrong novel lists from a stand-in look like data bugs.
    """
    global _novels_mod
    if _novels_mod is not None:
        return _novels_mod
    path = SCRIPTS / "pipeline" / "novels.py"
    try:
        spec = importlib.util.spec_from_file_location("anime_novels", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses look the module up here
        spec.loader.exec_module(mod)
    except Exception as e:
        sys.modules.pop("anime_novels", None)
        raise RuntimeError(
            f"pipeline novels module failed to load from {path} "
            f"({type(e).__name__}: {e}); reinstall or repair the bundled "
            f"pipeline scripts") from e
    _novels_mod = mod
    return _novels_mod


def chapter_numbers(novel):
    """Chapter numbers for a Novel (first integer in the filename, as core)."""
    out = []
    for p in novel.chapter_files():
        m = re.search(r"(\d+)", p.stem)
        if m:
            out.append(int(m.group(1)))
    return sorted(set(out))


def _pid_alive(pid):
    """PID liveness via the canonical json_util.pid_alive (identical
    alive-biased semantics: false 'alive' only delays recovery, false
    'dead' is the ch018 VRAM bug). Fallback only for a broken install
    where json_util cannot load: alive-biased for any parseable pid."""
    mod = _load_json_util(SCRIPTS)
    if mod is None:
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return False
        return pid > 0
    return mod.pid_alive(pid)


def _producer_cmdline(pid):
    """argv of `pid` via psutil; [] when it cannot be read. PIDs get
    reused by the OS, so a bare liveness check is not identity proof."""
    import psutil
    return psutil.Process(pid).cmdline()


def foreign_render_alive(root=None, pid_alive_fn=None, cmdline_fn=None):
    """True if a render outside this store looks live under `root`:
    render.pid then render.lock naming a live pid whose command line
    actually is the producer. Identity-unverifiable pids (recycled,
    unreadable) do NOT count: they would otherwise block every job
    until the unrelated process exits. (The producer's own lock is
    still the ultimate guard if a foreign render is missed here.)"""
    base = Path(root) if root else ROOT
    alive = pid_alive_fn or _pid_alive
    cmdline = cmdline_fn or _producer_cmdline
    for name in ("render.pid", "render.lock"):
        try:
            txt = (base / name).read_text(encoding="utf-8",
                                          errors="ignore").strip()
            pid = int(txt)
            if not txt or not alive(pid):
                continue
            try:
                tokens = cmdline(pid) or []
            except Exception:
                continue
            if any("episode_producer" in t for t in tokens):
                return True
        except Exception:
            continue
    return False


# The singleton lock's byte range. NOT offset 0: a Windows byte-range
# lock denies reads of the locked range from other handles, and the
# holder pid at offset 0 must stay readable by a refused second
# instance (it names that pid in its error). The lock at 4096 is past
# any pid text, so pid reads/writes never touch the locked range.
_SINGLETON_LOCK_OFFSET = 4096


def _try_file_lock(fh, offset=0):
    """Non-blocking exclusive byte lock (msvcrt on Windows, flock else) --
    the same primitive json_util.FileLock and the render lock use."""
    try:
        fh.seek(offset)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _read_lock_pid(fh):
    try:
        fh.seek(0)
        return int(fh.read().strip())
    except Exception:
        return None


def _load_json_util(scripts):
    """Load hermes-skill/scripts/json_util.py by path as 'json_util'
    (tokens.py imports it top-level). Reuses an already-loaded module
    only when it came from the requested path -- a module cached from
    the other layout (dev vs shipped in one process) must not win."""
    path = Path(scripts) / "json_util.py"
    existing = sys.modules.get("json_util")
    if existing is not None:
        have = getattr(existing, "__file__", None)
        if have and Path(have).resolve() == path.resolve():
            return existing
        if not path.is_file():
            return existing
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("json_util", path)
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get("json_util")
    sys.modules["json_util"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        # Never cache a half-initialized module under "json_util":
        # restore the previous entry (or none) so later callers retry
        # or fall back instead of hitting a broken module.
        if prev is not None:
            sys.modules["json_util"] = prev
        else:
            sys.modules.pop("json_util", None)
        raise
    return mod


_tokens_mod_cache = {}


def _load_token_bucket(root):
    """Load pipeline/tokens.py by path from <root>'s hermes tree -- the
    one bucket implementation (spend/grant/status), never reimplemented.
    Raises if missing/unloadable; the caller decides fail-open/closed."""
    root = Path(root) if root else ROOT
    path = pipeline_scripts_dir(root) / "pipeline" / "tokens.py"
    if not path.is_file():
        raise FileNotFoundError(f"token bucket module not found: {path}")
    key = str(path.resolve())
    if key in _tokens_mod_cache:
        return _tokens_mod_cache[key]
    scripts = path.parent.parent
    # tokens.py needs json_util importable now and the `pipeline` package
    # (for pipeline.config) when spend() runs; append (never prepend, so
    # anime_app's own modules keep winning name collisions).
    if str(scripts) not in sys.path:
        sys.path.append(str(scripts))
    _load_json_util(scripts)
    spec = importlib.util.spec_from_file_location("anime_pipeline_tokens",
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _tokens_mod_cache[key] = mod
    return mod


def _token_enabled_in_config(root):
    """[Token] enabled from app.config et al. under root -- the same
    cascade pipeline/config.py reads (root files, then scripts/, later
    overrides). Only consulted when the bucket module cannot be loaded,
    to decide whether failing closed is required."""
    root = Path(root) if root else ROOT
    files = [str(p) for base in (root, pipeline_scripts_dir(root))
             for p in (base / "app.config", base / "local.config",
                       base / "dev.config")]
    try:
        cfg = configparser.ConfigParser()
        cfg.read(files)
        return cfg.getboolean("Token", "enabled", fallback=False)
    except Exception:
        return False


def _platform_file_suffix(platform):
    """Producer naming: assembly writes chNNN_{platform}.mp4 using CONFIG's
    platform verbatim, and the vertical aliases (vertical/reels/shorts) are
    identical 1080x1920 presets -- so the app normalizes all of them to
    'tiktok' before they reach the producer or the output lookup, keeping
    the two in agreement. Case is normalized here too (the producer CLI's
    --platform choices are lowercase)."""
    p = str(platform or "youtube").lower()
    return "tiktok" if p in ("vertical", "reels", "shorts") else p


def default_command(novel, chapter, platform="youtube"):
    return [sys.executable, str(SCRIPTS / "episode_producer.py"),
            str(chapter), "--novel", novel, "--platform",
            _platform_file_suffix(platform)]


def _call_with_platform(fn, novel, chapter, platform):
    """Call an injected command/output callable with the platform arg when
    it accepts one, else with the historical (novel, chapter) pair -- fakes
    written against the pre-platform signatures must keep working."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return fn(novel, chapter, platform)
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        return fn(novel, chapter, platform)
    n = sum(1 for p in params if p.kind in
            (inspect.Parameter.POSITIONAL_ONLY,
             inspect.Parameter.POSITIONAL_OR_KEYWORD))
    return fn(novel, chapter, platform) if n != 2 else fn(novel, chapter)


def snippet_command(novel, chapter, platform="youtube", preserve=False,
                    overrides=None, quality=None):
    """Tracked subprocess calling produce_episode() directly -- used when a
    job carries overrides (the CLI has no override flag; produce_episode's
    own overrides snapshot/restore is the dashboard /api/start path) and
    for continue (preserve=True). Platform rides CONFIG like the CLI.
    quality (fast/final only) rides CONFIG too -- the fallback when the
    dashboard quality applier is unreachable (pipeline server down)."""
    kw = [f"novel={str(novel)!r}"]
    if preserve:
        kw.append("preserve=True")
    if overrides:
        kw.append(f"overrides={overrides!r}")
    q = f"ep.CONFIG['quality'] = {quality!r}; " if quality in ("fast", "final") else ""
    fmt = (
        "import sys; sys.path.insert(0, %r); "
        "import episode_producer as ep; "
        "ep.CONFIG['platform'] = %r; "
        + q +
        "ep.produce_episode(%d, %s)")
    code = fmt % (str(SCRIPTS), _platform_file_suffix(platform),
                  int(chapter), ", ".join(kw))
    return [sys.executable, "-c", code]


def continue_command(novel, chapter, platform="youtube"):
    """Resume an interrupted episode. The producer CLI has no --continue
    flag; the dashboard calls produce_episode(preserve=True) in-process
    (pipeline_server /api/continue). Same call, as a tracked subprocess:
    platform rides CONFIG exactly like the CLI's --platform handling."""
    return snippet_command(novel, chapter, platform, preserve=True)


def find_output(novel_id, chapter, root=None, platform="youtube"):
    """Fresh episode for a chapter: the exact chNNN_{platform}.mp4 if present
    (the producer publishes there via rotate+replace, so exact is newest),
    else the newest .vN rotation. None if the novel/dir/file is absent."""
    novel = novels_module().get_novel(novel_id, root=root)
    if novel is None:
        return None
    chapter = int(chapter)
    suffix = _platform_file_suffix(platform)
    vdir = novel.videos_dir()
    # Anchored pattern: ch0*1 must not match ch12 (the old unpadded fallback
    # glob "ch1_youtube*" did exactly that for chapter 1).
    pat = re.compile(rf"^ch0*{chapter}_{re.escape(suffix)}(?:\.v\d+)?\.mp4$")
    try:
        entries = list(vdir.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return None
    cands = []
    for p in entries:
        if not pat.match(p.name):
            continue
        try:
            if p.is_file() and p.stat().st_size > 0:
                cands.append(p)
        except OSError:
            continue  # vanished between listing and stat; not fatal
    if not cands:
        return None
    exact = vdir / f"ch{chapter:03d}_{suffix}.mp4"
    if exact in cands:
        return exact
    return max(cands, key=lambda p: p.stat().st_mtime)


class JobStore:
    def __init__(self, db_path=DB_PATH, command_fn=default_command,
                 output_finder=None, progress_file=PROGRESS_FILE,
                 stop_file=STOP_FILE, root=ROOT, quality_applier=None,
                 log_dir=None, continue_command_fn=continue_command,
                 token_bucket_loader=None, snippet_command_fn=None):
        self.db_path = Path(db_path)
        self.command_fn = command_fn
        self.snippet_command_fn = snippet_command_fn or snippet_command
        # Explicit None means "use the real continue command", not "crash
        # on the first continue job".
        self.continue_command_fn = continue_command_fn or continue_command
        self.output_finder = output_finder or (
            lambda n, c, p="youtube": find_output(n, c, root=root, platform=p))
        self.progress_file = Path(progress_file)
        self.stop_file = Path(stop_file)
        self.root = Path(root) if root else ROOT
        # Callable quality -> bool, invoked by the worker just before launch
        # (config.json is global; applying at queue time would let a later
        # job's click silently change an earlier queued job's quality).
        self.quality_applier = quality_applier
        self.log_dir = Path(log_dir) if log_dir else LOG_DIR
        # Callable root -> token bucket module (spend/grant/status);
        # None = load pipeline/tokens.py by path from this root.
        self.token_bucket_loader = token_bucket_loader
        self._lock = threading.Lock()
        self._procs = {}
        self._keepawake_held = False  # worker-thread only; released in _loop
        self._stop = threading.Event()
        self._singleton_fh = None
        self._singleton_path = self.db_path.with_name(
            self.db_path.name + ".singleton")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Singleton BEFORE _init_db/boot recovery: a second instance must
        # refuse before it can mark the first instance's running job
        # 'interrupted' (the boot sweep below).
        self._acquire_singleton()
        try:
            self._init_db()
            # A job still 'running' at boot died with the old process.
            with self._conn() as c:
                c.execute("UPDATE jobs SET status='interrupted', "
                          "updated_at=? WHERE status='running'",
                          (time.time(),))
        except Exception:
            self._release_singleton()
            raise

    @contextmanager
    def _conn(self):
        # Closing matters: the old "with conn" pattern committed but never
        # closed, leaking a handle per query (fatal-ish on Windows, where
        # open handles block db replacement/deletion).
        c = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA busy_timeout=30000")
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    def _init_db(self):
        def create():
            with self._conn() as c:
                c.execute("PRAGMA journal_mode=WAL")
                c.execute(
                    "CREATE TABLE IF NOT EXISTS jobs ("
                    " id TEXT PRIMARY KEY, novel TEXT NOT NULL, chapter INTEGER NOT NULL,"
                    " quality TEXT DEFAULT 'fast', quality_applied INTEGER DEFAULT 0,"
                    " status TEXT NOT NULL, stage TEXT, detail TEXT, progress INTEGER,"
                    " eta TEXT, error TEXT, output TEXT, log_tail TEXT,"
                    " created_at REAL NOT NULL, updated_at REAL NOT NULL,"
                    " started_at REAL, finished_at REAL)")
                # Parity additions (platform + continue kind), appended to
                # pre-existing tables (inserts name their columns, so the
                # append order is not load-bearing).
                cols = {r[1] for r in c.execute("PRAGMA table_info(jobs)")}
                if "platform" not in cols:
                    c.execute("ALTER TABLE jobs ADD COLUMN "
                              "platform TEXT DEFAULT 'youtube'")
                if "kind" not in cols:
                    c.execute("ALTER TABLE jobs ADD COLUMN "
                              "kind TEXT DEFAULT 'render'")
                if "overrides" not in cols:
                    c.execute("ALTER TABLE jobs ADD COLUMN "
                              "overrides TEXT")
        try:
            create()
        except sqlite3.DatabaseError as e:
            # Locked is transient (busy_timeout already waited); only a
            # genuinely unreadable file gets set aside and recreated.
            if "not a database" not in str(e) and "malformed" not in str(e):
                raise
            stamp = int(time.time())
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(self.db_path) + suffix)
                if p.exists():
                    p.replace(p.with_name(p.name + f".corrupt-{stamp}"))
            create()

    # -- Singleton lock (one JobStore per db file, process-wide) ----------
    def _acquire_singleton(self):
        """Exclusive msvcrt/flock byte lock on <db>.singleton with our pid
        written inside. A live holder -> RuntimeError naming its pid. A
        dead holder's lock is free at OS level (or frees on retry) ->
        steal, log, rewrite pid."""
        if getattr(self, "_singleton_fh", None) is not None:
            return
        path = self._singleton_path
        holder = None
        for _ in range(2):
            fh = open(path, "a+")
            if _try_file_lock(fh, _SINGLETON_LOCK_OFFSET):
                old_pid = _read_lock_pid(fh)
                if old_pid and old_pid != os.getpid() \
                        and not _pid_alive(old_pid):
                    logger.warning(
                        "JobStore singleton: stealing stale lock %s from "
                        "dead pid %s", path, old_pid)
                fh.seek(0)
                fh.truncate()
                fh.write(str(os.getpid()))
                fh.flush()
                self._singleton_fh = fh
                return
            holder = _read_lock_pid(fh)
            fh.close()
            if holder is not None and not _pid_alive(holder):
                continue  # holder just died; retry the OS lock (steal)
            break
        raise RuntimeError(
            f"another anime_app JobStore already holds {path} "
            f"(pid {holder if holder is not None else 'unknown'}); "
            f"refusing to start a second instance on {self.db_path}")

    def _release_singleton(self):
        fh = getattr(self, "_singleton_fh", None)
        if fh is None:
            return
        self._singleton_fh = None
        try:
            fh.seek(_SINGLETON_LOCK_OFFSET)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass  # close() below releases the OS lock regardless
        try:
            fh.close()
        except Exception:
            pass

    # -- CRUD -------------------------------------------------------------
    @staticmethod
    def _job_row(novel, chapter, quality, quality_applied=False,
                 platform="youtube", kind="render", overrides=None):
        now = time.time()
        if isinstance(overrides, (dict, list)):
            overrides = json.dumps(overrides)
        return (uuid.uuid4().hex[:12], novel, int(chapter), quality,
                1 if quality_applied else 0, "queued", None, None, None,
                None, None, None, "", now, now, None, None,
                _platform_file_suffix(platform), str(kind or "render"),
                overrides)

    # Explicit column lists, never positional VALUES: migration appends
    # platform/kind to old tables, and a positional INSERT would silently
    # break (or misalign) if the column order ever differs.
    _COLS = ("id, novel, chapter, quality, quality_applied, status, stage,"
             " detail, progress, eta, error, output, log_tail, created_at,"
             " updated_at, started_at, finished_at, platform, kind, overrides")
    _MARKS = ", ".join("?" * 20)
    _INSERT = f"INSERT INTO jobs ({_COLS}) VALUES ({_MARKS})"
    _INSERT_IF_ABSENT = (
        f"INSERT INTO jobs ({_COLS}) SELECT {_MARKS} "
        "WHERE NOT EXISTS (SELECT 1 FROM jobs WHERE novel=? AND chapter=? "
        "AND platform=? AND kind=? "
        "AND status IN ('queued','running'))")

    def _cancel_autoshutdown(self):
        # New work always wins over a pending shutdown: without this the
        # machine would force-shut mid-render during the grace window.
        try:
            autoshutdown.cancel_pending()
        except Exception:
            pass

    def create(self, novel, chapter, quality="fast", quality_applied=False,
               platform="youtube", kind="render", overrides=None):
        row = self._job_row(novel, chapter, quality, quality_applied,
                            platform, kind, overrides)
        with self._lock, self._conn() as c:
            c.execute(self._INSERT, row)
        self._cancel_autoshutdown()
        return self.get(row[0])

    def create_many(self, items):
        """One transaction for a batch. A chapter that already has an active
        (queued/running) job is deduped -- the existing job is returned and
        its chapter reported -- instead of queueing a second hours-long
        render of the same episode (double-clicks, overlapping batches,
        client retries). Returns (jobs in input order, deduped chapters)."""
        jobs, deduped, rows = [], [], []
        _inserted = False
        with self._lock, self._conn() as c:
            for item in items:
                novel, chapter, quality = item[0], item[1], item[2]
                platform = item[3] if len(item) > 3 else "youtube"
                kind = item[4] if len(item) > 4 else "render"
                overrides = item[5] if len(item) > 5 else None
                row = self._job_row(novel, chapter, quality,
                                    platform=platform, kind=kind,
                                    overrides=overrides)
                rows.append(row)
                cur = c.execute(self._INSERT_IF_ABSENT,
                                (*row, novel, int(chapter), row[17], row[18]))
                if cur.rowcount == 1:
                    jobs.append(row[0])
                    _inserted = True
                else:
                    deduped.append(int(chapter))
                    jobs.append(None)
            for i, job_id in enumerate(jobs):
                if job_id is None:
                    jobs[i] = c.execute(
                        "SELECT id FROM jobs WHERE novel=? AND chapter=? "
                        "AND platform=? AND kind=? "
                        "AND status IN ('queued','running') "
                        "ORDER BY created_at, rowid LIMIT 1",
                        (items[i][0], int(items[i][1]),
                         rows[i][17], rows[i][18])).fetchone()["id"]
        if _inserted:
            self._cancel_autoshutdown()
        return [self.get(j) for j in jobs], deduped

    def find_active(self, novel, chapter):
        with self._lock, self._conn() as c:
            row = c.execute(
                "SELECT * FROM jobs WHERE novel=? AND chapter=? "
                "AND status IN ('queued','running') "
                "ORDER BY created_at, rowid LIMIT 1",
                (novel, int(chapter))).fetchone()
        return dict(row) if row else None

    def has_active(self):
        """True while any job is queued/running (SQL-side, so a long queue
        ahead of the running job cannot push it out of a list() window), or
        while a producer subprocess is still alive -- a just-cancelled job's
        producer can linger through the kill grace with status 'cancelled',
        and a dashboard redo must not unlink its stop.requested meanwhile.
        Also True while a FOREIGN render (dashboard/CLI, same root) looks
        live via render.pid/render.lock -- the supervisor must not
        resurrect llama/TTS mid-GPU-phase for a render it did not start.
        DB errors propagate: the supervisor fails closed on them."""
        if self._procs:
            return True
        with self._lock, self._conn() as c:
            own = c.execute(
                "SELECT 1 FROM jobs WHERE status IN ('queued','running') "
                "LIMIT 1").fetchone() is not None
        return own or foreign_render_alive(self.root)

    def has_active_for_novel(self, novel_id):
        """True if this store has a queued/running job for `novel_id`
        (SQL-side LIMIT 1, so a long queue cannot push it out of a list()
        window the way the old list(limit=5000) scan in delete_novel could)."""
        with self._lock, self._conn() as c:
            return c.execute(
                "SELECT 1 FROM jobs WHERE novel=? "
                "AND status IN ('queued','running') LIMIT 1",
                (novel_id,)).fetchone() is not None

    def get(self, job_id):
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list(self, limit=50):
        # Running first, then queued oldest-first, then terminal
        # newest-first filling the rest of the window -- a long queue of
        # fresh jobs must not push the running job out of the page.
        # Actives may exceed `limit` (all of them are returned).
        with self._lock, self._conn() as c:
            rows = []
            for status in ("running", "queued"):
                rows += c.execute(
                    "SELECT * FROM jobs WHERE status=? "
                    "ORDER BY created_at ASC, rowid ASC", (status,)).fetchall()
            remaining = None if limit is None else max(0, limit - len(rows))
            if remaining != 0:
                sql = ("SELECT * FROM jobs "
                       "WHERE status NOT IN ('queued','running') "
                       "ORDER BY created_at DESC, rowid DESC")
                if remaining is not None:
                    rows += c.execute(sql + " LIMIT ?", (remaining,)).fetchall()
                else:
                    rows += c.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def _update(self, job_id, only_status=None, **kw):
        """UPDATE one job; returns rows changed. only_status guards terminal
        transitions so a late progress/log write (or the worker's error
        handler) can never overwrite a job the user already cancelled."""
        if not kw:
            return 0
        cols = ", ".join(f"{k}=?" for k in kw)
        sql = f"UPDATE jobs SET {cols}, updated_at=? WHERE id=?"
        params = (*kw.values(), time.time(), job_id)
        if only_status:
            marks = ", ".join("?" * len(only_status))
            sql += f" AND status IN ({marks})"
            params += tuple(only_status)
        with self._lock, self._conn() as c:
            return c.execute(sql, params).rowcount

    # -- Cancel: stop.requested first (the producer's own contract) -------
    def cancel(self, job_id):
        job = self.get(job_id)
        if not job:
            return None
        if job["status"] == "queued":
            if self._update(job_id, status="cancelled", finished_at=time.time(),
                            only_status=("queued",)):
                return self.get(job_id)
            job = self.get(job_id)  # worker claimed it first; treat as running
            if not job or job["status"] != "running":
                return job
        if job["status"] == "running":
            if not self._update(job_id, status="cancelled",
                                only_status=("running",)):
                return self.get(job_id)  # finished on its own in the meantime
            try:
                self.stop_file.write_text("anime_app cancel\n", encoding="utf-8")
            except Exception:
                pass
            proc = self._procs.get(job_id)
            if proc is not None:
                threading.Thread(target=self._kill_after_grace,
                                 args=(job_id, proc), daemon=True).start()
        return self.get(job_id)

    def cancel_all(self):
        """Cancel every queued/running job (dashboard cancel-all parity).
        Selects active rows directly (no list() window to fall out of) and
        reports only jobs that actually ended up cancelled -- one that
        completed on its own mid-sweep is not claimed as cancelled."""
        with self._lock, self._conn() as c:
            ids = [r["id"] for r in c.execute(
                "SELECT id FROM jobs WHERE status IN ('queued','running') "
                "ORDER BY created_at, rowid")]
        done = []
        for job_id in ids:
            r = self.cancel(job_id)
            if r and r["status"] == "cancelled":
                done.append(r)
        return done

    def _kill_after_grace(self, job_id, proc):
        deadline = time.time() + CANCEL_GRACE_S
        while time.time() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(2)
        if proc.poll() is None:
            self._kill_tree(proc)

    @staticmethod
    def _kill_tree(proc):
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                               capture_output=True, timeout=20)
            except Exception:
                pass
        else:
            # Producer runs in its own session (start_new_session at Popen),
            # so the group kill takes its children (ffmpeg etc.) with it.
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            for _ in range(10):
                if proc.poll() is not None:
                    break
                time.sleep(0.2)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    # -- Worker -----------------------------------------------------------
    def start(self):
        if getattr(self, "_thread", None) is not None and self._thread.is_alive():
            return self._thread
        # Re-acquire after a stop() released the singleton (lifespan
        # re-entry reuses one store); raises if another store took it.
        self._acquire_singleton()
        self._stop.clear()  # a stop()ed store must be restartable (lifespan reuse)
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="anime-worker")
        self._thread.start()
        return self._thread

    def stop(self):
        # Idempotent; also releases the singleton so a fresh JobStore on
        # the same db can take over (the live-restart path). Join the
        # worker BEFORE releasing: an idle worker wakes instantly on the
        # event, and releasing the lock while it can still claim/boot-
        # sweep would let a successor mark its running job interrupted.
        # A worker mid-render is not waited out (that takes hours) -- the
        # join is bounded and the lock releases regardless.
        self._stop.set()
        # Signal, then kill synchronously: a daemon grace-thread (the
        # cancel path) would die with this process on shutdown and
        # orphan the producer, still holding render.lock against the
        # next launch. _kill_tree is bounded (taskkill /T on Windows).
        try:
            self.stop_file.write_text("anime_app shutdown\n", encoding="utf-8")
        except Exception:
            pass
        t = getattr(self, "_thread", None)
        if t is not None and t.is_alive() \
                and t is not threading.current_thread():
            t.join(timeout=5)
        for proc in list(self._procs.values()):
            try:
                if proc.poll() is None:
                    self._kill_tree(proc)
            except Exception:
                pass
        self._release_singleton()

    def close(self):
        self.stop()

    def _loop(self):
        while not self._stop.is_set():
            try:
                job = self._claim_next()
            except Exception:
                self._stop.wait(2)  # db locked/corrupt: retry, never die
                continue
            if job is None:
                self._stop.wait(2)
                continue
            try:
                self._run(job)
            except Exception as e:  # never let the worker thread die
                if job:
                    self._update(job["id"], status="failed", stage=None,
                                 error=f"worker error: {e}",
                                 finished_at=time.time(),
                                 only_status=("running",))
            finally:
                # Every _run exit path after a successful Popen (completion,
                # failure, cancel returns, propagated exceptions) lands here.
                if getattr(self, "_keepawake_held", False):
                    self._keepawake_held = False
                    try:
                        keepawake.release()
                    except Exception:
                        pass  # keepalive must never affect the job

    def _queue_empty(self):
        with self._lock, self._conn() as c:
            row = c.execute("SELECT COUNT(*) FROM jobs WHERE status='queued'").fetchone()
            return not row or row[0] == 0

    def _claim_next(self):
        with self._lock, self._conn() as c:
            row = c.execute("SELECT id FROM jobs WHERE status='queued' "
                            "ORDER BY created_at, rowid LIMIT 1").fetchone()
            if not row:
                return None
            # Guarded update: another store/process may have claimed it
            # between SELECT and UPDATE (the in-process lock cannot help).
            cur = c.execute("UPDATE jobs SET status='running', started_at=? "
                            "WHERE id=? AND status='queued'",
                            (time.time(), row["id"]))
            if cur.rowcount != 1:
                return None
        return self.get(row["id"])

    def _sync_progress(self, job_id, halt, not_before=0.0):
        """Mirror progress_live.json into the job row. The producer only
        beats on set_progress calls (long silent phases age the heartbeat),
        so accept updates by monotonic advance past this run's start
        instead of a short age window. Stale files from earlier runs and
        post-terminal writes are rejected."""
        last_hb = 0.0
        warned = False
        while not halt.is_set():
            try:
                data = json.loads(self.progress_file.read_text(encoding="utf-8"))
                hb = float(data.get("heartbeat", 0) or 0)
                if hb > last_hb and hb >= not_before - 2 and time.time() - hb < 1200:
                    last_hb = hb
                    warned = False
                    pct = max(0, min(100, int(float(data.get("percent") or 0))))
                    self._update(job_id, stage=data.get("phase"),
                                 detail=data.get("detail"), progress=pct,
                                 eta=data.get("eta") or None,
                                 only_status=("running",))
            except Exception as e:
                # Log once per failure streak: a corrupt progress file
                # otherwise freezes DB progress/detail silently for hours
                # while log_tail keeps flowing.
                if not warned:
                    logger.warning("progress sync for job %s failing: %s: %s",
                                   job_id, type(e).__name__, e)
                    warned = True
            halt.wait(2)

    def _token_gate(self):
        """Token-bucket gate at launch. Returns (error, bucket, cost);
        bucket is non-None only after a successful spend (so _run knows
        a Popen failure owes a refund grant, mirroring the dashboard).
        Disabled bucket -> (None, None, 0). Enabled but unloadable /
        unreadable / spend-fails -> fail closed with a clear error: an
        enabled bucket must never be bypassed by app jobs."""
        loader = self.token_bucket_loader or _load_token_bucket
        try:
            bucket = loader(self.root)
        except Exception as e:
            if _token_enabled_in_config(self.root):
                return (f"token bucket: enabled in app.config but the "
                        f"tokens module could not be loaded ({e}); "
                        f"failing closed", None, 0)
            return (None, None, 0)
        enabled, cost = None, 1
        try:
            st = bucket.status()
            if isinstance(st, dict):
                enabled = bool(st.get("enabled", False))
                cost = int(st.get("render_cost", 1))
        except Exception:
            pass
        if enabled is None:
            try:
                enabled = bool(bucket.enabled())
            except Exception:
                enabled = None
        if enabled is None:
            if _token_enabled_in_config(self.root):
                return ("token bucket: enabled but its status is "
                        "unreadable; failing closed", None, 0)
            return (None, None, 0)
        if not enabled:
            return (None, None, 0)
        cost = max(0, cost)
        try:
            res = bucket.spend(cost)
        except Exception as e:
            return (f"token bucket: spend failed ({e}); failing closed",
                    None, 0)
        if isinstance(res, bool):
            ok = res
            bal = bucket.balance() if hasattr(bucket, "balance") else 0
        else:
            try:
                ok, bal = res[0], res[1]
            except Exception:
                ok, bal = bool(res), 0
        if not ok:
            return (f"token bucket: insufficient balance ({bal} left, "
                    f"render costs {cost})", None, 0)
        return (None, bucket, cost)

    def _run(self, job):
        job_id = job["id"]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{job_id}.log"
        platform = job.get("platform") or "youtube"
        overrides = None
        if job.get("overrides"):
            try:
                overrides = json.loads(job["overrides"])
            except Exception:
                overrides = None
        if overrides:
            cmd = self.snippet_command_fn(
                job["novel"], job["chapter"], platform,
                job.get("kind") == "continue", overrides)
        elif job.get("kind") == "continue":
            cmd = _call_with_platform(self.continue_command_fn,
                                      job["novel"], job["chapter"], platform)
        else:
            cmd = _call_with_platform(self.command_fn,
                                      job["novel"], job["chapter"], platform)
        tail = deque(maxlen=120)
        try:
            self.stop_file.unlink()  # stale stop request must not kill this run
        except Exception:
            pass
        # Cancel racing the launch: cancel() flips status BEFORE writing
        # stop.requested, so re-checking after the unlink honours a cancel
        # that landed in between instead of deleting its stop request.
        cur = self.get(job_id)
        if cur is None:
            return
        if cur["status"] == "cancelled":
            self._update(job_id, stage="cancelled", finished_at=time.time(),
                         only_status=("cancelled",))
            return
        # Foreign render (dashboard/CLI) holds render.lock: our producer
        # would be refused at launch, after the token spend below, and
        # the spend has no refund path for a lock refusal. Fail here —
        # before the quality apply (a global config write) and any
        # charge — with the reason named. The post-spend re-check below
        # covers a foreign render starting after this point.
        if foreign_render_alive(self.root):
            self._update(job_id, status="failed",
                         error="another render (dashboard/CLI) is running "
                               "on this machine - job not started, no "
                               "token spent",
                         finished_at=time.time(),
                         only_status=("running",))
            return
        if self.quality_applier is not None:
            try:
                applied = bool(self.quality_applier(cur["quality"]))
            except Exception:
                applied = False
            if not applied and cur.get("quality") in ("fast", "final") \
                    and self.command_fn is default_command \
                    and self.snippet_command_fn is snippet_command:
                # Pipeline server unreachable: inject quality into the
                # producer subprocess CONFIG instead of silently rendering
                # at stale config.json quality.
                try:
                    cmd = self.snippet_command_fn(
                        job["novel"], job["chapter"], platform,
                        job.get("kind") == "continue", overrides,
                        quality=cur["quality"])
                    applied = True
                except Exception:
                    pass
            self._update(job_id, quality_applied=applied,
                         only_status=("running",))
        # Token bucket (dashboard parity): spend BEFORE Popen; a failed
        # gate fails the job here, never mid-render, never by crashing
        # the worker. Cancelled-pre-launch jobs returned above, so a
        # cancel before this point is never charged.
        token_error, bucket, token_cost = self._token_gate()
        if token_error:
            self._update(job_id, status="failed", error=token_error,
                         finished_at=time.time(),
                         only_status=("running",))
            return

        def _refund_once():
            # Spend is already persisted; every pre-launch exit from here
            # must grant it back exactly once, and a failed grant is
            # logged (never silently swallowed while claiming success).
            nonlocal bucket
            if bucket is None:
                return True
            b, bucket = bucket, None
            try:
                b.grant(token_cost)
                return True
            except Exception as e:
                logger.warning("token refund failed for job %s: %s", job_id, e)
                return False
        # Cancel/stop landing during quality-apply or the spend: status
        # may already be 'cancelled' (stop.requested written), but no
        # producer exists yet to honour
        # it. Refund like a Popen failure and never launch. (A cancel in
        # the tiny window after this check still launches, but the
        # producer then sees stop.requested at its own first poll.)
        cur = self.get(job_id)
        _foreign_now = foreign_render_alive(self.root)
        if cur is None or cur["status"] == "cancelled" \
                or self._stop.is_set() or _foreign_now:
            refunded = _refund_once()
            if _foreign_now and cur is not None \
                    and cur["status"] != "cancelled":
                self._update(job_id, status="failed",
                             error="another render (dashboard/CLI) started "
                                   "on this machine - job not launched, "
                                   f"token {'refunded' if refunded else 'REFUND FAILED (see log)'}",
                             finished_at=time.time(),
                             only_status=("running",))
            elif cur is not None:
                self._update(job_id, stage="cancelled",
                             finished_at=time.time(),
                             only_status=("cancelled",))
            return
        _pre_out = None
        _pre_mtime = None
        try:
            _pre_out = _call_with_platform(self.output_finder,
                                           job["novel"], job["chapter"], platform)
            if _pre_out:
                _pre_mtime = Path(_pre_out).stat().st_mtime
        except Exception:
            _pre_out, _pre_mtime = None, None
        _launched_at = time.time()
        try:
            self._update(job_id, stage="starting", progress=0,
                         only_status=("running",))
            halt = threading.Event()
            sync = threading.Thread(target=self._sync_progress,
                                    args=(job_id, halt, time.time()), daemon=True)
            lf = open(log_path, "w", encoding="utf-8")
            lf.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        except Exception:
            # Anything failing between the spend and Popen (DB locked,
            # disk full on the log) must refund: the render never started.
            _refund_once()
            raise
        with lf:
            try:
                pop_kw = {}
                if os.name == "nt":
                    pop_kw["creationflags"] = getattr(
                        subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                else:
                    pop_kw["start_new_session"] = True
                proc = subprocess.Popen(
                    cmd, cwd=str(SCRIPTS.parent), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1, **pop_kw)
            except Exception:
                # Refund only on Popen-start failure (dashboard parity):
                # the charge bought a render that never started. The
                # exception still propagates to the worker's handler,
                # which marks the job failed as before.
                _refund_once()
                raise
            bucket = None  # launched: the spend now stands
            self._procs[job_id] = proc
            try:
                self._keepawake_held = bool(keepawake.acquire())
            except Exception:
                pass  # keepalive must never affect the job
            sync.start()
            last_tail_write = [0.0]

            def drain():
                # Reader thread: if a grandchild (ffmpeg etc.) inherits the
                # stdout pipe and outlives the producer, blocking on the
                # pipe in the main thread would hang the job (and the whole
                # queue) forever. wait() must not depend on pipe EOF.
                try:
                    for line in proc.stdout:
                        line = line.rstrip("\n")
                        lf.write(line + "\n")
                        lf.flush()
                        tail.append(line)
                        now = time.time()
                        if now - last_tail_write[0] >= 0.5:  # throttle DB writes
                            last_tail_write[0] = now
                            self._update(
                                job_id, log_tail="\n".join(list(tail)[-60:]),
                                only_status=("running", "cancelled"))
                except Exception:
                    pass  # stdout closed under us at shutdown

            reader = threading.Thread(target=drain, daemon=True)
            reader.start()
            try:
                rc = proc.wait()
            except Exception:
                self._kill_tree(proc)  # never orphan a live producer
                raise
            finally:
                halt.set()
                self._procs.pop(job_id, None)
                reader.join(timeout=2)
                if not reader.is_alive():
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                # else: a grandchild still holds the pipe and the reader is
                # blocked in read(); closing here would wait for its EOF.
                # The daemon reader ends at EOF and the file object is
                # collected then -- one handle, bounded by the grandchild.
                self._update(job_id, log_tail="\n".join(list(tail)[-60:]),
                             only_status=("running", "cancelled"))
        cur = self.get(job_id)
        if cur and cur["status"] == "cancelled":
            self._update(job_id, stage="cancelled", finished_at=time.time(),
                         only_status=("cancelled",))
            return
        out = _call_with_platform(self.output_finder,
                                  job["novel"], job["chapter"], platform)
        fresh = False
        if out:
            try:
                _mt = Path(out).stat().st_mtime
                fresh = _mt >= _launched_at - 2 and (_pre_mtime is None or _mt > _pre_mtime)
            except OSError:
                fresh = False
        if rc == 0 and ((out and fresh) or job.get("kind") == "continue"):
            # Continue/resume legitimately finishes without rewriting the
            # episode file (preserve mode); fresh renders must write a new one.
            self._update(job_id, status="completed", stage="done", progress=100,
                         detail="", output=str(out) if out else None,
                         finished_at=time.time(),
                         only_status=("running",))
            try:
                autoshutdown.record_completed(can_trigger=self._queue_empty())
            except Exception:
                pass  # shutdown scheduling must never affect the job
        elif rc == 0:
            self._update(job_id, status="failed",
                         error="producer exited without writing a new episode "
                               "(another render may hold the render lock, or "
                               "production produced no output)",
                         finished_at=time.time(), only_status=("running",))
        else:
            self._update(job_id, status="failed", error=f"producer exit code {rc}",
                         finished_at=time.time(), only_status=("running",))
