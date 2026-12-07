"""Git provenance helpers."""

import subprocess
from pathlib import Path


def git_commit(path: Path = Path.cwd()) -> str:
    """Return the current commit or ``unknown`` outside a Git checkout."""
    try:
        result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()

