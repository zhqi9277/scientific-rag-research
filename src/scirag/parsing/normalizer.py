"""Text normalization helpers."""

import re


def normalize_text(text: str) -> str:
    """Normalize Unicode whitespace without destroying scientific symbols."""
    return re.sub(r"\s+", " ", text).strip()

