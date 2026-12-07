"""Conservative rule-based scientific semantic relations."""

import re

from scirag.schemas import Document, Relation, RelationType

_METRICS = r"(?:accuracy|precision|recall|f1(?:-score)?|iou|auc|bleu|rouge|mae|rmse|map|mrr)"
_DATASETS = r"(?:dataset|benchmark|corpus|data(?:set)?)"
_RESULT = re.compile(r"\b(?:improv|achiev|obtain|outperform|score|result|accuracy|precision|recall)\w*\b", re.I)


def build_scientific_relations(document: Document) -> list[Relation]:
    """Extract explainable dataset/metric/comparison relations with provenance."""
    elements = document.elements
    results = [e for e in elements if _RESULT.search(e.text)]
    metrics = [e for e in elements if re.search(_METRICS, e.text, re.I)]
    datasets = [e for e in elements if re.search(_DATASETS, e.text, re.I)]
    relations: list[Relation] = []
    for source in results:
        for target in metrics:
            if source.id != target.id and _near(source, target):
                relations.append(_relation(document.id, source.id, target.id, RelationType.USES_METRIC, 0.78))
        for target in datasets:
            if source.id != target.id and _near(source, target):
                relations.append(_relation(document.id, source.id, target.id, RelationType.EVALUATES_ON, 0.72))
        for target in elements:
            if target.id != source.id and re.search(r"\b(?:baseline|compared|versus|vs\.?|against)\b", target.text, re.I) and _near(source, target):
                relations.append(_relation(document.id, source.id, target.id, RelationType.COMPARES_WITH, 0.70))
    return _dedup(relations)


def _near(left: object, right: object, distance: int = 3) -> bool:
    return abs(getattr(left, "order", 0) - getattr(right, "order", 0)) <= distance


def _relation(document_id: str, source_id: str, target_id: str, relation_type: RelationType, confidence: float) -> Relation:
    return Relation(
        id=f"{document_id}:{relation_type.value}:{source_id}:{target_id}",
        document_id=document_id,
        source_id=source_id,
        target_id=target_id,
        relation_type=relation_type,
        confidence=confidence,
        metadata={"source": "rule"},
    )


def _dedup(relations: list[Relation]) -> list[Relation]:
    seen: set[tuple[str, str, str]] = set()
    result: list[Relation] = []
    for relation in relations:
        key = (relation.source_id, relation.target_id, relation.relation_type.value)
        if key not in seen:
            seen.add(key)
            result.append(relation)
    return result

