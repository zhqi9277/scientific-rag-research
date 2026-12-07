"""Small, dependency-free loader for project-local ``.env`` settings."""

import os
import re
from pathlib import Path

_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def load_project_env(path: Path | None = None) -> dict[str, str]:
    """Load a project ``.env`` file without overriding process environment values."""
    env_path = path or Path.cwd() / ".env"
    values: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            match = _ASSIGNMENT.match(line)
            if not match:
                continue
            key, value = match.groups()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            values[key] = value
    values.update(os.environ)
    return values


def first_env(*names: str, env: dict[str, str] | None = None) -> str | None:
    """Return the first non-empty value among environment variable aliases."""
    values = env or load_project_env()
    for name in names:
        value = values.get(name)
        if value:
            return value
    return None
