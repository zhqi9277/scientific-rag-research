"""Deterministic document-structure relation extraction."""

from scirag.schemas import Document, Relation, RelationType


def build_structural_relations(document: Document) -> list[Relation]:
    """Build contains relations from parent IDs and section membership."""
    elements = {element.id: element for element in document.elements}
    relations: list[Relation] = []
    for element in document.elements:
        if element.parent_id and element.parent_id in elements:
            relations.append(
                Relation(
                    id=f"{document.id}:contains:{element.parent_id}:{element.id}",
                    document_id=document.id,
                    source_id=element.parent_id,
                    target_id=element.id,
                    relation_type=RelationType.CONTAINS,
                    metadata={"source": "structural"},
                )
            )
    sections: dict[tuple[str, ...], str] = {}
    for element in document.elements:
        if element.element_type.value == "section":
            sections[tuple(element.section_path)] = element.id
    for element in document.elements:
        if element.element_type.value in {"paragraph", "sentence", "table", "figure", "equation", "caption", "table_row"}:
            path = tuple(element.section_path)
            parent = sections.get(path)
            if parent and parent != element.id and not any(
                r.source_id == parent and r.target_id == element.id for r in relations
            ):
                relations.append(
                    Relation(
                        id=f"{document.id}:section:{parent}:{element.id}",
                        document_id=document.id,
                        source_id=parent,
                        target_id=element.id,
                        relation_type=RelationType.CONTAINS,
                        metadata={"source": "section_membership"},
                    )
                )
    return relations

