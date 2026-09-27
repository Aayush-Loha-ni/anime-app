"""Project Audit — "what should I do next?" plain-language status.

Imported from DramaClaw's Xia Director agent: reads project state
(progress, quality, crash logs, scripts, rendered episodes, open issues)
and returns human-readable findings + a suggested next action.
Nothing writes; it only observes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .asset_library import is_scene_script


@dataclass
class Finding:
    level: str  # "ok", "info", "warn", "error"
    message: str
    action: str = ""

    def to_dict(self) -> dict:
        return {"level": self.level, "message": self.message, "action": self.action}


@dataclass
class AuditReport:
    findings: list[Finding] = field(default_factory=list)
    next_chapter: int | None = None
    next_reason: str = ""
    generated_at: float = 0.0

    def to_dict(self) -> dict:
        import time
        return {
            "findings": [f.to_dict() for f in self.findings],
            "next_chapter": self.next_chapter,
            "next_reason": self.next_reason,
            "generated_at": self.generated_at or time.time(),
        }


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text("utf-8"))
    except Exception:
        return default


def _chapter_nums(root: Path) -> list[int]:
    nums = set()
    for f in (root / "chapters").glob("*.txt"):
        m = re.search(r"(\d+)", f.stem)
        if m:
            nums.add(int(m.group(1)))
    return sorted(nums)


def _rendered(root: Path) -> set[int]:
    out = set()
    for v in (root / "videos").glob("ch*.mp4"):
        m = re.search(r"ch(\d+)", v.stem)
        if m:
            out.add(int(m.group(1)))
    return out


def _scripted(root: Path) -> set[int]:
    out = set()
    for f in (root / "scenes").glob("ch*.json"):
        m = re.fullmatch(r"ch(\d{3})\.json", f.name)
        if m and is_scene_script(_read_json(f, None)):
            out.add(int(m.group(1)))
    return out


def audit_project(root: Path | None = None) -> AuditReport:
    root = root or Path(__file__).resolve().parent.parent.parent.parent
    rep = AuditReport()
    rep.generated_at = __import__("time").time()

    # 1. Open critical issues — these block renders by design.
    issues = _read_json(root / "issues.json", [])
    open_crit = [i for i in issues
                 if isinstance(i, dict) and i.get("severity") == "critical"
                 and not i.get("resolved")]
    if open_crit:
        rep.findings.append(Finding(
            "error",
            f"{len(open_crit)} open CRITICAL issue(s) block rendering",
            "Triage issues.json first — open the System tab / codex",
        ))
    else:
        rep.findings.append(Finding("ok", "No blocking critical issues", ""))

    # 2. Services health
    prog = _read_json(root / "progress_live.json", {})
    phase = prog.get("phase", "idle") if isinstance(prog, dict) else "idle"
    # service status is not in progress_live; rely on crash + features below

    # 3. Last run — crashed or stopped?
    try:
        crash = (root / "render_crash.log").read_text("utf-8", errors="ignore").strip()
    except Exception:
        crash = ""
    crash_lines = crash.splitlines()
    if crash_lines and phase != "done":
        rep.findings.append(Finding(
            "warn",
            "The last render ended in a crash",
            "Open System tab → Crash log to see the traceback",
        ))
        # Try to pull the chapter number out of the crash header
        headers = re.findall(r"^===\s+(?:redo\s+)?(\d+)(?:/\d+)?\s+[^\n]*===\s*$",
                             crash, flags=re.MULTILINE)
        if headers:
            rep.next_chapter = int(headers[-1])
            rep.next_reason = "crashed — review before retrying"

    # 4. State of last progress
    if phase == "error":
        rep.findings.append(Finding("error", "Last run ended in phase 'error'",
                                    "See Live Log for the failing step"))
    elif phase in ("done", "idle"):
        pass
    else:
        rep.findings.append(Finding(
            "info", f"Last run stopped mid-phase ('{phase}')",
            "Use 'Continue' to resume from checkpoint if interrupted"))

    # 5. Episodes: scripted vs rendered
    chapters = _chapter_nums(root)
    rendered = _rendered(root)
    scripted = _scripted(root)
    if not chapters:
        rep.findings.append(Finding("error", "No chapter text files found",
                                    "Drop .txt chapters into the chapters/ folder"))
    else:
        missing_script = [n for n in chapters if n not in scripted]
        missing_render = [n for n in chapters if n in scripted and n not in rendered]
        rep.findings.append(Finding(
            "info",
            f"{len(rendered)}/{len(chapters)} chapters rendered, "
            f"{len(scripted)} have scripts",
            "",))
        if missing_script:
            nxt = min(missing_script)
            if rep.next_chapter is None:
                rep.next_chapter = nxt
                rep.next_reason = "first chapter without a script"
            rep.findings.append(Finding(
                "info", f"{len(missing_script)} chapter(s) have no script yet",
                f"Render Ch {nxt} to write its script first",))
        elif missing_render:
            nxt = min(missing_render)
            if rep.next_chapter is None:
                rep.next_chapter = nxt
                rep.next_reason = "next scripted chapter that isn't rendered yet"
            rep.findings.append(Finding(
                "info", f"{len(missing_render)} scripted chapter(s) not rendered",
                f"Render Ch {nxt}",))

    # 6. Last quality signal
    quality = _read_json(root / "quality_log.json", [])
    if quality and isinstance(quality, list):
        last = quality[-1]
        score = last.get("score") if isinstance(last, dict) else None
        if score is not None:
            if score >= 70:
                rep.findings.append(Finding("ok", f"Last render scored {score}/100", ""))
            elif score >= 50:
                rep.findings.append(Finding(
                    "warn", f"Last render scored only {score}/100",
                    "Check quality_log.json for weak clips to redo"))
            else:
                rep.findings.append(Finding(
                    "warn", f"Last render scored {score}/100 — low",
                    "Redo weak scenes before shipping"))

    # 7. Work in progress gate
    if not rep.findings:
        rep.findings.append(Finding("ok", "All clear — pick a chapter and render", ""))

    return rep