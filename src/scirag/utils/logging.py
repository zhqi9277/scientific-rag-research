"""Project logging setup."""

import logging
from pathlib import Path


def configure_logging(log_path: Path | None = None, level: int = logging.INFO) -> None:
    """Configure console logging and an optional run log."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers, force=True)

