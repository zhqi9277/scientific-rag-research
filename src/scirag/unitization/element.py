"""Atomic document-element unitization for high-recall retrieval."""

from scirag.schemas import Document, EvidenceUnit

from .base import Unitizer, make_unit


class ElementUnitizer(Unitizer):
    """Index every non-empty normalized document element independently.

    The unitizer is intentionally relation-free.  Its output is a compact
    retrieval key whose single source element can later be lifted into a
    relation-complete SciUnit payload.
    """

    def build(self, document: Document, graph: object = None) -> list[EvidenceUnit]:
        """Return one traceable unit for each non-empty source element."""
        return [
            make_unit(
                document,
                [element],
                unit_id=f"{document.id}:element:{index}",
                anchor_id=element.id,
                metadata={"method": "element"},
            )
            for index, element in enumerate(sorted(document.elements, key=lambda item: item.order))
            if element.text.strip()
        ]
