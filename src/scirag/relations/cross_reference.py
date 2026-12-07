"""Rule-based cross-reference relation extraction."""

import re

from scirag.schemas import Document, ElementType, Relation, RelationType

_REFERENCE = re.compile(r"\b(table|figure|fig\.?|equation|eq\.?)\s*[- ]?(\d+[A-Za-z]?)", re.I)


def build_cross_reference_relations(document: Document) -> list[Relation]:
    """Resolve references such as ``Table 3`` to matching document elements."""
    elements = document.elements
    relations: list[Relation] = []
    for source in elements:
        for match in _REFERENCE.finditer(source.text):
            kind = match.group(1).lower().rstrip(".")
            number = match.group(2).lower()
            candidates = [e for e in elements if _label_matches(e, kind, number)]
            for target in candidates[:1]:
                relations.append(
                    Relation(
                        id=f"{document.id}:ref:{source.id}:{target.id}",
                        document_id=document.id,
                        source_id=source.id,
                        target_id=target.id,
                        relation_type=RelationType.REFERS_TO,
                        confidence=0.95,
                        metadata={"source": "rule", "surface": match.group(0)},
                    )
                )
    captions = [e for e in elements if e.element_type == ElementType.CAPTION]
    for caption in captions:
        for target in elements:
            if target.element_type not in {ElementType.TABLE, ElementType.FIGURE}:
                continue
            if _same_label(caption.text, target.text):
                relations.append(
                    Relation(
                        id=f"{document.id}:caption:{caption.id}:{target.id}",
                        document_id=document.id,
                        source_id=caption.id,
                        target_id=target.id,
                        relation_type=RelationType.CAPTION_OF,
                        confidence=0.98,
                        metadata={"source": "rule"},
                    )
                )
    return _deduplicate(relations)


def _label_matches(element: object, kind: str, number: str) -> bool:
    text = getattr(element, "text", "")
    element_type = getattr(element, "element_type", None)
    expected = {"table": ElementType.TABLE, "figure": ElementType.FIGURE, "fig": ElementType.FIGURE, "equation": ElementType.EQUATION, "eq": ElementType.EQUATION}.get(kind)
    if expected is not None and element_type != expected:
        return False
    return bool(re.search(rf"\b{re.escape(kind)}\s*[- ]?{re.escape(number)}\b", text, re.I))


def _same_label(caption: str, target_text: str) -> bool:
    caption_match = re.search(r"\d+", caption)
    target_match = re.search(r"\d+", target_text)
    return bool(re.search(r"\b(?:table|figure|fig\.?|equation|eq\.?)\s*[- ]?\d+", caption, re.I)) and bool(re.search(r"\b(?:table|figure|fig\.?|equation|eq\.?)\s*[- ]?\d+", target_text, re.I)) and caption_match is not None and target_match is not None and caption_match.group(0) == target_match.group(0)


def _deduplicate(relations: list[Relation]) -> list[Relation]:
    seen: set[tuple[str, str, str]] = set()
    result: list[Relation] = []
    for relation in relations:
        key = (relation.source_id, relation.target_id, relation.relation_type.value)
        if key not in seen:
            seen.add(key)
            result.append(relation)
    return result
