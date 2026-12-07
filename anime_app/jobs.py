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
import importlib.util
import inspect
import json
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "hermes-skill" / "scripts"
DB_PATH = HERE / "jobs.db"
LOG_DIR = HERE / "logs"
PROGRESS_FILE = ROOT / "progress_live.json"
STOP_FILE = ROOT / "stop.requested"
CANCEL_GRACE_S = 60  # stop.requested first; kill the tree only after this

_novels_mod = None


def novels_module():
    """Load pipeline/novels.py by path -- the registry's source of truth.

    Importing the `pipeline` package would run its __init__; novels.py has no
    top-level pipeline imports, so loading the file directly is side-effect
    free. Falls back to a tiny local shim if the file ever moves.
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
        _novels_mod = mod
    except Exception:
        class _Shim:  # minimal stand-in, same call shapes
            @staticmethod
            def list_novels(root=None):
                base = Path(root) if root else ROOT
                out = []
                sw = base / "novels" / "Sinner's World"
                if sw.is_dir():
                    out.append(_Novel("sinners_world", "Sinner's World", sw))
                return out

            @staticmethod
            def get_novel(novel_id=None, root=None):
                for n in _Shim.list_novels(root):
                    if n.id == (novel_id or "sinners_world"):
                        return n
                return None
        _novels_mod = _Shim()
    return _novels_mod


class _Novel:
    """Fallback novel shape (only used if pipeline/novels.py is missing)."""
    def __init__(self, id, title, root):
        self.id, self.title, self.root = id, title, root
        self.legacy = True  # server.py reads .legacy on every novel

    def chapter_files(self):
        return sorted((self.root / "chapters").glob("*.[tm]*")) if (self.root / "chapters").is_dir() else []

    def scenes_dir(self):
        return self.root / "scenes"

    def chapter_file(self, number):
        for c in self.chapter_files():
            m = re.search(r"(\d+)", c.stem)
            if m and int(m.group(1)) == int(number):
                return c
        return None

    def videos_dir(self):
        return self.root / "videos"


def chapter_numbers(novel):
    """Chapter numbers for a Novel (first integer in the filename, as core)."""
    out = []
    for p in novel.chapter_files():
        m = re.search(r"(\d+)", p.stem)
        if m:
            out.append(int(m.group(1)))
    return sorted(set(out))


PLATFORMS = ("youtube", "landscape", "tiktok", "vertical", "reels", "shorts")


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


def continue_command(novel, chapter, platform="youtube"):
    """Resume an interrupted episode. The producer CLI has no --continue
    flag; the dashboard calls produce_episode(preserve=True) in-process
    (pipeline_server /api/continue). Same call, as a tracked subprocess:
    platform rides CONFIG exactly like the CLI's --platform handling."""
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import episode_producer as ep; "
        "ep.CONFIG['platform'] = %r; "
        "ep.produce_episode(%d, preserve=True, novel=%r)"
        % (str(SCRIPTS), _platform_file_suffix(platform),
           int(chapter), str(novel)))
    return [sys.executable, "-c", code]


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
                 log_dir=None, continue_command_fn=continue_command):
        self.db_path = Path(db_path)
        self.command_fn = command_fn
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
        self._lock = threading.Lock()
        self._procs = {}
        self._stop = threading.Event()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        # A job still 'running' at boot died with the old process.
        with self._conn() as c:
            c.execute("UPDATE jobs SET status='interrupted', updated_at=? "
                      "WHERE status='running'", (time.time(),))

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

    # -- CRUD -------------------------------------------------------------
    @staticmethod
    def _job_row(novel, chapter, quality, quality_applied=False,
                 platform="youtube", kind="render"):
        now = time.time()
        return (uuid.uuid4().hex[:12], novel, int(chapter), quality,
                1 if quality_applied else 0, "queued", None, None, None,
                None, None, None, "", now, now, None, None,
                str(platform or "youtube").lower(), str(kind or "render"))

    # Explicit column lists, never positional VALUES: migration appends
    # platform/kind to old tables, and a positional INSERT would silently
    # break (or misalign) if the column order ever differs.
    _COLS = ("id, novel, chapter, quality, quality_applied, status, stage,"
             " detail, progress, eta, error, output, log_tail, created_at,"
             " updated_at, started_at, finished_at, platform, kind")
    _MARKS = ", ".join("?" * 19)
    _INSERT = f"INSERT INTO jobs ({_COLS}) VALUES ({_MARKS})"
    _INSERT_IF_ABSENT = (
        f"INSERT INTO jobs ({_COLS}) SELECT {_MARKS} "
        "WHERE NOT EXISTS (SELECT 1 FROM jobs WHERE novel=? AND chapter=? "
        "AND status IN ('queued','running'))")

    def create(self, novel, chapter, quality="fast", quality_applied=False,
               platform="youtube", kind="render"):
        row = self._job_row(novel, chapter, quality, quality_applied,
                            platform, kind)
        with self._lock, self._conn() as c:
            c.execute(self._INSERT, row)
        return self.get(row[0])

    def create_many(self, items):
        """One transaction for a batch. A chapter that already has an active
        (queued/running) job is deduped -- the existing job is returned and
        its chapter reported -- instead of queueing a second hours-long
        render of the same episode (double-clicks, overlapping batches,
        client retries). Returns (jobs in input order, deduped chapters)."""
        jobs, deduped = [], []
        with self._lock, self._conn() as c:
            for item in items:
                novel, chapter, quality = item[0], item[1], item[2]
                platform = item[3] if len(item) > 3 else "youtube"
                kind = item[4] if len(item) > 4 else "render"
                row = self._job_row(novel, chapter, quality,
                                    platform=platform, kind=kind)
                cur = c.execute(self._INSERT_IF_ABSENT,
                                (*row, novel, int(chapter)))
                if cur.rowcount == 1:
                    jobs.append(row[0])
                else:
                    deduped.append(int(chapter))
                    jobs.append(None)
            for i, job_id in enumerate(jobs):
                if job_id is None:
                    jobs[i] = c.execute(
                        "SELECT id FROM jobs WHERE novel=? AND chapter=? "
                        "AND status IN ('queued','running') "
                        "ORDER BY created_at, rowid LIMIT 1",
                        (items[i][0], int(items[i][1]))).fetchone()["id"]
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
        and a dashboard redo must not unlink its stop.requested meanwhile."""
        if self._procs:
            return True
        with self._lock, self._conn() as c:
            return c.execute(
                "SELECT 1 FROM jobs WHERE status IN ('queued','running') "
                "LIMIT 1").fetchone() is not None

    def get(self, job_id):
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list(self, limit=50):
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT * FROM jobs "
                             "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                             (limit,)).fetchall()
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
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True, timeout=20)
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
        self._stop.clear()  # a stop()ed store must be restartable (lifespan reuse)
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="anime-worker")
        self._thread.start()
        return self._thread

    def stop(self):
        self._stop.set()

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
        while not halt.is_set():
            try:
                data = json.loads(self.progress_file.read_text(encoding="utf-8"))
                hb = float(data.get("heartbeat", 0) or 0)
                if hb > last_hb and hb >= not_before - 2 and time.time() - hb < 1200:
                    last_hb = hb
                    pct = max(0, min(100, int(float(data.get("percent") or 0))))
                    self._update(job_id, stage=data.get("phase"),
                                 detail=data.get("detail"), progress=pct,
                                 eta=data.get("eta") or None,
                                 only_status=("running",))
            except Exception:
                pass
            halt.wait(2)

    def _run(self, job):
        job_id = job["id"]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{job_id}.log"
        platform = job.get("platform") or "youtube"
        if job.get("kind") == "continue":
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
        if self.quality_applier is not None:
            try:
                applied = bool(self.quality_applier(cur["quality"]))
            except Exception:
                applied = False
            self._update(job_id, quality_applied=applied,
                         only_status=("running",))
        self._update(job_id, stage="starting", progress=0,
                     only_status=("running",))
        halt = threading.Event()
        sync = threading.Thread(target=self._sync_progress,
                                args=(job_id, halt, time.time()), daemon=True)
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write("$ " + " ".join(str(c) for c in cmd) + "\n")
            proc = subprocess.Popen(
                cmd, cwd=str(SCRIPTS.parent), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            self._procs[job_id] = proc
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
        if rc == 0 and out:
            self._update(job_id, status="completed", stage="done", progress=100,
                         detail="", output=str(out), finished_at=time.time(),
                         only_status=("running",))
        elif rc == 0:
            self._update(job_id, status="completed", stage="done", progress=100,
                         detail="", output=None,
                         error="producer exited 0 but no episode file found",
                         finished_at=time.time(), only_status=("running",))
        else:
            self._update(job_id, status="failed", error=f"producer exit code {rc}",
                         finished_at=time.time(), only_status=("running",))
