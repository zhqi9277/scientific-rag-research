"""Stable content hashing."""

import hashlib
import json
from typing import Any


def content_hash(value: Any) -> str:
    """Return a stable SHA-256 digest for JSON-compatible values."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

