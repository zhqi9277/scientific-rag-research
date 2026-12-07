"""Recursive separator-based unitization."""

from scirag.schemas import Document, DocumentElement, EvidenceUnit

from .base import Unitizer, make_unit, token_count


class RecursiveUnitizer(Unitizer):
    """Split content along paragraph/element boundaries under a token limit."""

    def __init__(self, chunk_size: int = 512) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size

    def build(self, document: Document, graph: object = None) -> list[EvidenceUnit]:
        """Return recursively packed units."""
        units: list[EvidenceUnit] = []
        current: list[DocumentElement] = []
        used = 0
        for element in sorted(document.elements, key=lambda x: x.order):
            if not element.text.strip():
                continue
            cost = token_count(element.text)
            if current and used + cost > self.chunk_size:
                units.append(make_unit(document, current, unit_id=f"{document.id}:recursive:{len(units)}", metadata={"method": "recursive"}))
                current, used = [], 0
            current.append(element)
            used += cost
        if current:
            units.append(make_unit(document, current, unit_id=f"{document.id}:recursive:{len(units)}", metadata={"method": "recursive"}))
        return units
