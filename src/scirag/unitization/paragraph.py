"""Paragraph-level unitization baseline."""

from scirag.schemas import Document, ElementType, EvidenceUnit

from .base import Unitizer, make_unit


class ParagraphUnitizer(Unitizer):
    """Use one paragraph/table/caption as a unit."""

    def build(self, document: Document, graph: object = None) -> list[EvidenceUnit]:
        """Return one unit per content element."""
        allowed = {ElementType.PARAGRAPH, ElementType.TABLE, ElementType.TABLE_ROW, ElementType.CAPTION, ElementType.EQUATION, ElementType.FIGURE}
        return [make_unit(document, [element], unit_id=f"{document.id}:paragraph:{i}", metadata={"method": "paragraph"}) for i, element in enumerate(document.elements) if element.element_type in allowed and element.text.strip()]

