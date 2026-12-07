"""Unitizer interfaces and deterministic token utilities."""

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

from scirag.relations import EvidenceGraph
from scirag.schemas import Document, DocumentElement, EvidenceUnit


def token_count(text: str) -> int:
    """Count whitespace/punctuation-aware tokens without requiring a model tokenizer."""
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


class Unitizer(ABC):
    """Common interface implemented by every unitization strategy."""

    @abstractmethod
    def build(self, document: Document, graph: EvidenceGraph | None = None) -> list[EvidenceUnit]:
        """Convert one normalized document into evidence units."""


def make_unit(
    document: Document,
    elements: Sequence[DocumentElement],
    *,
    unit_id: str,
    anchor_id: str | None = None,
    relation_ids: Sequence[str] = (),
    anchor_first: bool = False,
    retrieval_text: str | None = None,
    metadata: dict[str, object] | None = None,
) -> EvidenceUnit:
    """Create a canonical unit from ordered document elements."""
    ordered = sorted(elements, key=lambda item: item.order)
    if anchor_first and anchor_id is not None:
        ordered = sorted(ordered, key=lambda item: (item.id != anchor_id, item.order, item.id))
    text = "\n\n".join(element.text.strip() for element in ordered if element.text.strip())
    ids = [element.id for element in ordered]
    return EvidenceUnit(
        id=unit_id,
        document_id=document.id,
        text=text,
        retrieval_text=retrieval_text,
        element_ids=ids,
        anchor_id=anchor_id,
        relation_ids=list(relation_ids),
        token_count=token_count(text),
        metadata=metadata or {},
    )
