"""Relation builder orchestration."""

from scirag.schemas import Document, Relation

from .cross_reference import build_cross_reference_relations
from .scientific import build_scientific_relations
from .structural import build_structural_relations


def build_relations(
    document: Document,
    *,
    structural: bool = True,
    cross_reference: bool = True,
    scientific_semantic: bool = True,
) -> list[Relation]:
    """Build the configured relation layers in deterministic order."""
    relations: list[Relation] = []
    if structural:
        relations.extend(build_structural_relations(document))
    if cross_reference:
        relations.extend(build_cross_reference_relations(document))
    if scientific_semantic:
        relations.extend(build_scientific_relations(document))
    seen: set[tuple[str, str, str]] = set()
    unique: list[Relation] = []
    for relation in relations:
        key = (relation.source_id, relation.target_id, relation.relation_type.value)
        if key not in seen:
            seen.add(key)
            unique.append(relation)
    return unique

