"""Helper agent for long, many-step jobs (research and write up, plan a trip, work through files).

Claude Code, run in its one-shot mode. It runs online, so Jarvis always asks first.
It is a separate program; Jarvis only starts it, one job at a time, and reads back its answer.
"""

import os
import shutil
import subprocess
from pathlib import Path

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_ANSWER = 4000  # characters of an agent's answer the AI sees


def find_program(name):
    """The program's full path, or None. A window opened before an install doesn't have the new
    folders on its PATH yet, so the usual npm folder is checked too."""
    found = shutil.which(name)
    if found:
        return found
    for folder in [Path(os.environ.get("APPDATA", "")) / "npm"]:
        for suffix in (".exe", ".cmd", ".bat", ""):
            path = folder / f"{name}{suffix}"
            if path.is_file():
                return str(path)
    return None


def _run(args, minutes):
    """(exit code, text). Exit code None means it ran out of time."""
    try:
        done = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=minutes * 60, creationflags=CREATE_NO_WINDOW, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, ""
    return done.returncode, (done.stdout or "").strip() or (done.stderr or "").strip()


def ask_claude(task, minutes=10):
    """(finished, answer) from Claude Code's one-shot mode. It can't change files or run commands
    here, because nobody is there to approve them."""
    exe = find_program("claude")
    if not exe:
        return False, "Claude Code isn't installed."
    code, text = _run([exe, "-p", task, "--output-format", "text"], minutes)
    if code is None:
        return False, f"Claude was still working after {minutes:g} minutes, so I stopped it."
    return code == 0 and bool(text), text


def short(text):
    text = (text or "").strip()
    return text if len(text) <= MAX_ANSWER else text[:MAX_ANSWER] + "\n...(cut short)"
