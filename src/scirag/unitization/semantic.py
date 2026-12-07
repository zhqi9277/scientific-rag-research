"""Embedding-free semantic chunking with an injectable similarity function."""

import math
import re
from collections.abc import Callable

from scirag.schemas import Document, EvidenceUnit

from .base import Unitizer, make_unit, token_count


class SemanticUnitizer(Unitizer):
    """Break units at large adjacent lexical/embedding semantic shifts."""

    def __init__(self, threshold: float = 0.35, max_chunk_size: int = 512, min_chunk_size: int = 1, similarity: Callable[[str, str], float] | None = None) -> None:
        self.threshold = threshold
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.similarity = similarity or _lexical_similarity

    def build(self, document: Document, graph: object = None) -> list[EvidenceUnit]:
        """Create chunks using adjacent semantic similarity and a hard size cap."""
        elements = [e for e in sorted(document.elements, key=lambda x: x.order) if e.text.strip()]
        if not elements:
            return []
        result: list[EvidenceUnit] = []
        current = [elements[0]]
        for previous, element in zip(elements, elements[1:]):
            sim = self.similarity(previous.text, element.text)
            used = sum(token_count(e.text) for e in current)
            boundary = (sim < self.threshold and used >= self.min_chunk_size) or used + token_count(element.text) > self.max_chunk_size
            if boundary:
                result.append(make_unit(document, current, unit_id=f"{document.id}:semantic:{len(result)}", metadata={"method": "semantic", "threshold": self.threshold}))
                current = []
            current.append(element)
        if current:
            result.append(make_unit(document, current, unit_id=f"{document.id}:semantic:{len(result)}", metadata={"method": "semantic", "threshold": self.threshold}))
        return result


def _lexical_similarity(left: str, right: str) -> float:
    left_tokens = set(re.findall(r"\w+", left.lower()))
    right_tokens = set(re.findall(r"\w+", right.lower()))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / math.sqrt(len(left_tokens) * len(right_tokens))

