"""Relation-level metrics."""

from collections.abc import Iterable

from scirag.schemas import Relation, RetrievalResult


def relation_completeness(relations: Iterable[Relation], results: Iterable[RetrievalResult]) -> float:
    """Return fraction of relations whose two endpoints are retrieved."""
    relation_list = list(relations)
    if not relation_list:
        return 0.0
    nodes = {element_id for result in results for element_id in result.element_ids}
    return sum(relation.source_id in nodes and relation.target_id in nodes for relation in relation_list) / len(relation_list)


def complete_evidence_success(relations: Iterable[Relation], results: Iterable[RetrievalResult]) -> float:
    """Return one when all required relations are complete, otherwise zero."""
    relation_list = list(relations)
    return float(bool(relation_list) and relation_completeness(relation_list, results) == 1.0)

