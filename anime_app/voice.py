"""Voice-change backend (IMPROVEMENTS.md §4 #10 B1): prep/install subprocesses.

Mirrors the real cosy-server script interfaces (read, not invented):

  prep_ref.py <wav...> [--seconds N] [--out PATH] [--dry-run] [--icl]
      --dry-run writes the candidate wav to --out, transcribes it (whisper
      small.en, prints "  transcript: ...") and does NOT touch ref.json --
      that is what we use, so a prep can never rewrite the live voice.
      rc=1 when no speech is found; rc=0 with no transcript line when
      whisper fails (candidate wav still written).

  install_ref.py <clip> [--name ref.wav] [--speaker X]
      Copies clip -> cosy-server/<name>, re-transcribes it, rewrites ref.json
      wav+text together. Quirks: crashes if ref.json is missing (we seed a
      minimal one first), hard-codes device="cuda:0" for whisper, copies the
      clip onto ref.wav BEFORE transcribing (so we back up/restore ref.wav
      together with ref.json), and does NOT clear an existing
      hybrid_prompt/finetuned_model/narrator preset -- the TTS server loads
      those instead of wav+text, so we detect the shadow key after install
      and restore the previous reference rather than claim a swap that
      will not be served.

  score_voice.py --variants name=dir... --texts texts.json --reference ref.wav
      Scores GENERATED variant dirs (wavs named <key>_<n>.wav) against held-
      out texts -- it is not a one-shot scorer for a single uploaded wav, so
      there is deliberately no POST /api/voice/score. POST
      /api/voice/preview-candidates runs prep and returns the prep result
      (candidate wav + transcript) via the same status polling.

Jobs run on daemon threads (prep/install take minutes: whisper), tracked in
an in-process dict, logs streamed to anime_app/logs/voice/<id>.log -- audio
is only ever handled as files under cosy-server/voice_work/<jobid>/. The
subprocess runner is injectable (subprocess.run signature) so tests never
invoke real scripts/GPU. Host wiring: voice.register(app, root).
"""
import json
import re
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path

CANDIDATE_NAME = "ref_24k.wav"   # prep --out basename inside the work dir
LOG_TAIL_CHARS = 4000
_TRANSCRIPT_RE = re.compile(r"(?m)^\s*transcript:\s*(.+?)\s*$")
# install_ref.py mutates global cosy-server state (ref.wav + ref.json);
# serialize installs process-wide so two jobs can never interleave their
# backups/restores. Module-level (not per-instance) because the one-shot
# helpers build a fresh VoiceService per call.
_INSTALL_LOCK = threading.Lock()


class VoiceError(ValueError):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def _default_ref_check(root):
    import setup as setup_mod  # lazy: keeps this module importable sans deps
    return setup_mod._ref_check(Path(root))


def _log_tail(log_path, limit=LOG_TAIL_CHARS):
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def validate_wav_path(root, wav_path):
    """Resolve wav_path inside <root>/cosy-server, <root>/anime_app/logs or <root>/voice_user.

    Relative paths resolve against root. Traversal (incl. via symlinks,
    resolved first) and missing files are specific VoiceErrors."""
    if not wav_path or not str(wav_path).strip():
        raise VoiceError("wav_path is required")
    root = Path(root).resolve()
    p = Path(str(wav_path))
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    allowed = [root / "cosy-server", root / "anime_app" / "logs",
               root / "voice_user"]
    if not any(p == a or a in p.parents for a in allowed):
        raise VoiceError(
            "wav_path must be inside one of: "
            + ", ".join(str(a) for a in allowed) + f": {wav_path}")
    if not p.is_file():
        raise VoiceError(f"wav_path not found: {p}")
    return p


class VoiceService:
    def __init__(self, root, runner=None, ref_check=None):
        self.root = Path(root).resolve()
        self.runner = runner or subprocess.run
        self.ref_check = ref_check or _default_ref_check
        self.jobs = {}
        self._lock = threading.Lock()

    @property
    def cosy_dir(self):
        return self.root / "cosy-server"

    @property
    def work_root(self):
        return self.cosy_dir / "voice_work"

    @property
    def log_dir(self):
        return self.root / "anime_app" / "logs" / "voice"

    # -- paths -------------------------------------------------------------
    def _new_work_id(self):
        while True:
            wid = uuid.uuid4().hex[:12]
            if not (self.work_root / wid).exists():
                return wid

    def _candidate_wav(self, source_work_id):
        sid = str(source_work_id or "")
        # Path("..").name == "..", so the name check alone lets dot
        # segments through to climb out of voice_work/; reject them (and
        # any separator) explicitly.
        if not sid or sid in (".", "..") or "/" in sid or "\\" in sid \
                or Path(sid).name != sid:
            raise VoiceError(f"invalid work_id: {source_work_id!r}", 404)
        cand = self.work_root / str(source_work_id) / CANDIDATE_NAME
        with self._lock:
            job = self.jobs.get(str(source_work_id)) or {}
        ref_wav = (job.get("result") or {}).get("ref_wav")
        if ref_wav:
            cand = Path(ref_wav)
        cand = cand.resolve()
        if self.cosy_dir.resolve() not in cand.parents:
            raise VoiceError(f"candidate escapes cosy-server: {cand}", 404)
        if not cand.is_file():
            raise VoiceError(
                f"no prepared candidate for work_id {source_work_id} "
                f"(looked for {cand}) -- run /api/voice/prep first", 404)
        return cand

    # -- subprocess plumbing -------------------------------------------------
    def _invoke(self, cmd, cwd, log_path):
        """Run via the injectable runner, streaming output to the log file."""
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write("$ " + " ".join(str(c) for c in cmd) + "\n")
            lf.flush()
            res = self.runner(cmd, cwd=str(cwd), stdout=lf,
                              stderr=subprocess.STDOUT, text=True)
            out = getattr(res, "stdout", None)
            if isinstance(out, str) and out:
                lf.write(out)
        return res

    # -- prep (synchronous core; the thread wrapper is start_prep) ----------
    def prep_sync(self, wav_path, work_id=None):
        src = validate_wav_path(self.root, wav_path)
        script = self.cosy_dir / "prep_ref.py"
        if not script.is_file():
            raise VoiceError(f"prep_ref.py missing: {script} "
                             "(stage the cosy-server voice scripts)", 500)
        work_id = work_id or self._new_work_id()
        work_dir = self.work_root / work_id
        work_dir.mkdir(parents=True, exist_ok=True)
        out_wav = work_dir / CANDIDATE_NAME
        log_path = self.log_dir / f"{work_id}.log"
        cmd = [sys.executable, str(script), str(src),
               "--dry-run", "--out", str(out_wav)]
        res = self._invoke(cmd, self.cosy_dir, log_path)
        log = _log_tail(log_path, limit=200000)
        if getattr(res, "returncode", 1) != 0:
            lines = _log_tail(log_path).strip().splitlines()
            detail = ("no speech found" if "No speech found" in log
                      else lines[-1] if lines else "see log")
            raise VoiceError(f"prep_ref.py failed (rc={res.returncode}): {detail}",
                             500)
        if not out_wav.is_file():
            raise VoiceError(
                f"prep_ref.py exited 0 but wrote no candidate ({out_wav}); "
                f"log tail: {_log_tail(log_path)[-300:]}", 500)
        m = _TRANSCRIPT_RE.search(log)
        return {
            "work_id": work_id,
            "transcript": m.group(1).strip() if m else "",
            "ref_wav": str(out_wav),
            "source_wav": str(src),
            "log_tail": _log_tail(log_path),
        }

    # -- install (synchronous core) ------------------------------------------
    def install_sync(self, source_work_id, work_id=None):
        with _INSTALL_LOCK:
            return self._install_sync_locked(source_work_id, work_id)

    def _install_sync_locked(self, source_work_id, work_id=None):
        script = self.cosy_dir / "install_ref.py"
        if not script.is_file():
            raise VoiceError(f"install_ref.py missing: {script} "
                             "(stage the cosy-server voice scripts)", 500)
        candidate = self._candidate_wav(source_work_id)
        ref_json = self.cosy_dir / "ref.json"
        backup = self.cosy_dir / "ref.json.bak-animeapp"  # single rolling backup
        had_ref = ref_json.is_file()
        if had_ref:
            shutil.copy2(ref_json, backup)
        else:
            # install_ref.py crashes without ref.json and indexes
            # x_vector_only afterwards; seed the minimal shape it needs.
            ref_json.write_text(json.dumps(
                {"wav": "", "text": "", "x_vector_only": True,
                 "language": "English"}, indent=2) + "\n", encoding="utf-8")
        # install_ref.py copies the clip onto ref.wav BEFORE transcribing
        # it, so backing up ref.json alone is not a restore: a failed
        # install would leave the NEW audio paired with the OLD ref.json
        # text (the exact mismatch install_ref.py exists to prevent).
        # Back up (and restore/remove) the wav with the JSON, as a pair.
        ref_wav = self.cosy_dir / "ref.wav"
        wav_backup = self.cosy_dir / "ref.wav.bak-animeapp"
        had_wav = ref_wav.is_file()
        if had_wav:
            shutil.copy2(ref_wav, wav_backup)

        def restore():
            if had_ref and backup.is_file():
                shutil.copy2(backup, ref_json)
            elif not had_ref:
                ref_json.unlink(missing_ok=True)
            if had_wav and wav_backup.is_file():
                shutil.copy2(wav_backup, ref_wav)
            elif not had_wav:
                ref_wav.unlink(missing_ok=True)

        work_id = work_id or self._new_work_id()
        log_path = self.log_dir / f"{work_id}.log"
        cmd = [sys.executable, str(script), str(candidate), "--name", "ref.wav"]
        try:
            res = self._invoke(cmd, self.cosy_dir, log_path)
        except Exception:
            restore()
            raise
        if getattr(res, "returncode", 1) != 0:
            restore()
            raise VoiceError(
                f"install_ref.py failed (rc={res.returncode}); previous "
                f"ref.json restored. Log tail: {_log_tail(log_path)[-300:]}", 500)
        # cosy-server _get() loads finetuned > narrator > hybrid > wav+text,
        # and install_ref.py rewrites only wav+text. A surviving shadow key
        # means the server will NOT serve the clip just installed, so
        # _ref_check passing (it validates the shadow branch) must not be
        # reported as a successful voice swap. Restore and say why.
        shadow = None
        try:
            new_cfg = json.loads(ref_json.read_text(encoding="utf-8-sig"))
        except Exception:
            new_cfg = None
        if isinstance(new_cfg, dict):
            nar = new_cfg.get("narrator")
            if new_cfg.get("finetuned_model"):
                shadow = "finetuned_model"
            elif isinstance(nar, dict) and nar.get("enabled"):
                shadow = "narrator preset voice (narrator.enabled)"
            elif new_cfg.get("hybrid_prompt"):
                shadow = "hybrid_prompt"
        if shadow:
            restore()
            return {"work_id": work_id, "source_work_id": str(source_work_id),
                    "ready": False,
                    "reason": (f"ref.json sets {shadow} -- the TTS server "
                               f"loads that instead of the new wav+text; "
                               f"remove it and retry. Previous reference "
                               f"restored."),
                    "restored": True,
                    "backup": str(backup) if had_ref else None,
                    "wav_backup": str(wav_backup) if had_wav else None,
                    "ref_wav": str(candidate),
                    "log_tail": _log_tail(log_path)}
        ready, reason = self.ref_check(self.root)
        if not ready:
            restore()
            return {"work_id": work_id, "source_work_id": str(source_work_id),
                    "ready": False, "reason": reason, "restored": True,
                    "backup": str(backup) if had_ref else None,
                    "wav_backup": str(wav_backup) if had_wav else None,
                    "ref_wav": str(candidate),
                    "log_tail": _log_tail(log_path)}
        return {"work_id": work_id, "source_work_id": str(source_work_id),
                "ready": True, "reason": "", "restored": False,
                "backup": str(backup) if had_ref else None,
                "wav_backup": str(wav_backup) if had_wav else None,
                "ref_wav": str(self.cosy_dir / "ref.wav")}
        # ref.json.bak-animeapp is kept as the last-good backup (overwritten
        # on the next install) -- never a pile of timestamped copies.

    # -- threaded jobs ---------------------------------------------------------
    def _start_job(self, kind, target, source_work_id=None):
        work_id = self._new_work_id()
        job = {"work_id": work_id, "kind": kind, "state": "running",
               "result": None, "error": None,
               "source_work_id": source_work_id,
               "log_file": str(self.log_dir / f"{work_id}.log")}
        with self._lock:
            self.jobs[work_id] = job

        def run():
            try:
                result = target(work_id)
            except VoiceError as e:
                job.update(state="failed", error=str(e))
                return
            except Exception as e:  # runner blew up; log it, never die silent
                job.update(state="failed", error=f"{type(e).__name__}: {e}")
                return
            if isinstance(result, dict) and result.get("ready") is False:
                job.update(state="failed", error=result.get("reason") or "not ready",
                           result=result)
            else:
                job.update(state="done", result=result)

        threading.Thread(target=run, daemon=True,
                         name=f"voice-{kind}-{work_id}").start()
        return job

    def start_prep(self, wav_path, kind="prep"):
        src = validate_wav_path(self.root, wav_path)  # sync, specific errors
        script = self.cosy_dir / "prep_ref.py"
        if not script.is_file():
            raise VoiceError(f"prep_ref.py missing: {script} "
                             "(stage the cosy-server voice scripts)", 500)
        def target(work_id):  # job id == voice_work dir name
            return self.prep_sync(src, work_id=work_id)

        job = self._start_job(kind, target)
        return job

    def start_install(self, source_work_id):
        self._candidate_wav(source_work_id)  # sync 404 before threading
        script = self.cosy_dir / "install_ref.py"
        if not script.is_file():
            raise VoiceError(f"install_ref.py missing: {script} "
                             "(stage the cosy-server voice scripts)", 500)

        def target(job_id):
            return self.install_sync(source_work_id, work_id=job_id)

        return self._start_job("install", target,
                               source_work_id=str(source_work_id))

    def status(self, work_id):
        with self._lock:
            job = self.jobs.get(str(work_id))
        if job is None:
            return None
        out = dict(job)
        out["log_tail"] = _log_tail(job["log_file"])
        return out


# -- module-level one-shot helpers (host convenience) -------------------------

def prep_candidate(root, wav_path, runner=None):
    return VoiceService(root, runner=runner).prep_sync(wav_path)


def install_candidate(root, source_work_id, runner=None, ref_check=None):
    return VoiceService(root, runner=runner,
                        ref_check=ref_check).install_sync(source_work_id)


def register(app, root, runner=None, ref_check=None):
    """Add /api/voice/* routes to a FastAPI app; returns the VoiceService."""
    from fastapi import HTTPException
    from pydantic import BaseModel

    svc = VoiceService(root, runner=runner, ref_check=ref_check)

    class PrepReq(BaseModel):
        wav_path: str

    class InstallReq(BaseModel):
        work_id: str

    def _raise(e):
        raise HTTPException(e.status_code, str(e))

    @app.post("/api/voice/prep", status_code=202)
    def prep(req: PrepReq):
        try:
            job = svc.start_prep(req.wav_path, kind="prep")
        except VoiceError as e:
            _raise(e)
        # prep job id is the work dir id the thread pins (see start_prep)
        return {"work_id": job["work_id"], "state": job["state"],
                "kind": job["kind"], "log_tail": ""}

    @app.post("/api/voice/preview-candidates", status_code=202)
    def preview_candidates(req: PrepReq):
        """prep results only -- score_voice.py needs variant dirs + texts +
        a reference wav, not a single upload (see module docstring)."""
        try:
            job = svc.start_prep(req.wav_path, kind="preview")
        except VoiceError as e:
            _raise(e)
        return {"work_id": job["work_id"], "state": job["state"],
                "kind": job["kind"], "log_tail": ""}

    @app.post("/api/voice/install", status_code=202)
    def install(req: InstallReq):
        try:
            job = svc.start_install(req.work_id)
        except VoiceError as e:
            _raise(e)
        return {"work_id": job["work_id"], "state": job["state"],
                "kind": job["kind"], "source_work_id": job["source_work_id"],
                "log_tail": ""}

    @app.get("/api/voice/status/{work_id}")
    def voice_status(work_id: str):
        job = svc.status(work_id)
        if job is None:
            raise HTTPException(404, f"unknown voice work_id: {work_id}")
        return job

    return svc
