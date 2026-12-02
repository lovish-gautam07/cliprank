"""Run the autopilot every day with macOS launchd, and tell you when a run goes wrong.

launchd starts the job at the chosen time; if the Mac was asleep then, it runs the job as
soon as the Mac wakes. Before each run it updates yt-dlp and its YouTube challenge solver (yt-dlp-ejs), the
parts that break when YouTube changes something.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
from pathlib import Path

LABEL = "com.cliprank.autopilot"


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def build_plist(project: Path, at: str, uv: str | None) -> bytes:
    hh, mm = map(int, at.split(":"))
    project = project.resolve()
    python = project / ".venv" / "bin" / "python"
    steps = []
    if uv:
        steps.append(f"'{uv}' pip install --quiet --python '{python}' --upgrade 'yt-dlp[default]'")
    steps.append(f"'{project / '.venv' / 'bin' / 'cliprank'}' autopilot run")
    log = project / "runs" / "autopilot.launchd.log"
    return plistlib.dumps({
        "Label": LABEL,
        "ProgramArguments": ["/bin/sh", "-c", "; ".join(steps)],
        "WorkingDirectory": str(project),
        "StartCalendarInterval": {"Hour": hh, "Minute": mm},
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
        "EnvironmentVariables": {"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"},
        "RunAtLoad": False,
    })


def install(project: Path, at: str) -> Path:
    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    (project / "runs").mkdir(exist_ok=True)
    uninstall(quiet=True)
    path.write_bytes(build_plist(project, at, shutil.which("uv")))
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(path)], check=True)
    return path


def uninstall(quiet: bool = False) -> bool:
    path = plist_path()
    if not path.exists():
        return False
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(path)],
                   capture_output=quiet, check=False)
    path.unlink()
    return True


def installed_time() -> str | None:
    path = plist_path()
    if not path.exists():
        return None
    cal = plistlib.loads(path.read_bytes()).get("StartCalendarInterval", {})
    return f"{cal.get('Hour', 0):02d}:{cal.get('Minute', 0):02d}"


def notify(title: str, message: str) -> None:
    """A macOS notification (local only, nothing is sent anywhere)."""
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
    subprocess.run(["osascript", "-e", f'display notification "{esc(message)}" with title "{esc(title)}"'],
                   capture_output=True, check=False)
