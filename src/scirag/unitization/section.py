"""Section-aware unitization."""

from collections import defaultdict

from scirag.schemas import Document, DocumentElement, EvidenceUnit

from .base import Unitizer, make_unit, token_count


class SectionUnitizer(Unitizer):
    """Pack elements within a major section and never cross section paths."""

    def __init__(self, chunk_size: int = 768) -> None:
        self.chunk_size = chunk_size

    def build(self, document: Document, graph: object = None) -> list[EvidenceUnit]:
        """Return section-contained windows."""
        groups: dict[tuple[str, ...], list[DocumentElement]] = defaultdict(list)
        for element in sorted(document.elements, key=lambda x: x.order):
            if element.text.strip():
                groups[tuple(element.section_path)].append(element)
        result: list[EvidenceUnit] = []
        for path, elements in groups.items():
            current: list[DocumentElement] = []
            used = 0
            for element in elements:
                cost = token_count(element.text)
                if current and used + cost > self.chunk_size:
                    result.append(make_unit(document, current, unit_id=f"{document.id}:section:{len(result)}", metadata={"method": "section", "section_path": list(path)}))
                    current, used = [], 0
                current.append(element)
                used += cost
            if current:
                result.append(make_unit(document, current, unit_id=f"{document.id}:section:{len(result)}", metadata={"method": "section", "section_path": list(path)}))
        return result
