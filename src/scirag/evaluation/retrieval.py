"""Evidence retrieval metrics under fixed budgets."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from scirag.retrieval import TokenBudgetPacker
from scirag.schemas import Query, RetrievalResult


def coverage(results: Sequence[RetrievalResult]) -> set[str]:
    """Return source element IDs covered by ranked results."""
    values: set[str] = set()
    for result in results:
        values.update(result.element_ids)
    return values


def evaluate_query(
    query: Query,
    ranked: Sequence[RetrievalResult],
    budget: int,
    packer: TokenBudgetPacker | None = None,
) -> dict[str, float | int | None]:
    """Compute candidate-stage and reader-context metrics for one query.

    ``candidate_*`` metrics are computed on the original retrieval ranking,
    before packing. ``packed_*`` metrics are computed on the ordered results
    actually materialized by the packer. The unprefixed ``evidence_recall``,
    ``mrr``, and ``ndcg`` keys remain as compatibility aliases for their
    packed/context counterparts; new analysis code should use the explicit
    names.
    """
    packed = (packer or TokenBudgetPacker(budget)).pack(list(ranked))
    gold = set(query.gold_element_ids)
    candidate_covered = coverage(ranked)
    covered = coverage(packed.results)
    hit_count = len(gold & covered)
    evidence_recall = hit_count / len(gold) if gold else 0.0
    evidence_precision = hit_count / len(covered) if covered else 0.0
    candidate_evidence_recall = len(gold & candidate_covered) / len(gold) if gold else 0.0
    candidate_mrr = _mrr(gold, ranked)
    packed_mrr = _mrr(gold, packed.results)
    candidate_ndcg = _candidate_ndcg(gold, ranked)
    packed_ndcg = _packed_ndcg(gold, ranked, packed.results)
    retention = evidence_recall / candidate_evidence_recall if candidate_evidence_recall else None
    rcr, ces = relation_metrics(query, packed.results)
    return {
        "candidate_evidence_recall": candidate_evidence_recall,
        "packed_evidence_recall": evidence_recall,
        "evidence_recall": evidence_recall,
        "evidence_precision": evidence_precision,
        "candidate_mrr": candidate_mrr,
        "packed_mrr": packed_mrr,
        "mrr": packed_mrr,
        "candidate_ndcg": candidate_ndcg,
        "packed_ndcg": packed_ndcg,
        "ndcg": packed_ndcg,
        "candidate_to_context_retention": retention,
        "rcr": rcr,
        "ces": ces,
        "actual_tokens": packed.actual_tokens,
        "selected_units": len(packed.results),
    }


def _mrr(gold: set[str], results: Sequence[RetrievalResult]) -> float:
    """Return reciprocal rank in the supplied ordered candidate/context list."""
    if not gold:
        return 0.0
    for position, result in enumerate(sorted(results, key=lambda item: item.rank), start=1):
        if gold & set(result.element_ids):
            return 1.0 / position
    return 0.0


def _relevance(gold: set[str], results: Sequence[RetrievalResult]) -> list[float]:
    if not gold:
        return []
    return [len(gold & set(result.element_ids)) / len(gold) for result in results]


def _dcg(values: Sequence[float], cutoff: int) -> float:
    return sum(gain / math.log2(index + 2) for index, gain in enumerate(values[:cutoff]))


def _idcg(values: Sequence[float], cutoff: int) -> float:
    return _dcg(sorted(values, reverse=True), cutoff)


def _candidate_ndcg(gold: set[str], ranked: Sequence[RetrievalResult]) -> float:
    """Conventional graded nDCG over the unmodified retrieval candidates."""
    if not gold:
        return 0.0
    ordered = sorted(ranked, key=lambda item: item.rank)
    gains = _relevance(gold, ordered)
    ideal = _idcg(gains, len(gains))
    return _dcg(gains, len(gains)) / ideal if ideal else 0.0


def _packed_ndcg(gold: set[str], ranked: Sequence[RetrievalResult], packed: Sequence[RetrievalResult]) -> float:
    """Score the order materialized in context against candidate/payload ideals.

    The denominator permits transformed payloads (e.g., a merged parent) to
    include more gold evidence than any individual retrieval candidate. This
    legacy normalization is retained but the result is explicitly named
    packed/context nDCG; it is not a first-stage ranking metric.
    """
    if not gold:
        return 0.0
    ordered_ranked = sorted(ranked, key=lambda item: item.rank)
    ordered_packed = sorted(packed, key=lambda item: item.rank)
    packed_gains = _relevance(gold, ordered_packed)
    dcg = _dcg(packed_gains, len(packed_gains))

    # Most packers only select/reorder the original candidates, so the first
    # term preserves the historical candidate-conditioned normalization.
    # Transforming packers (for example hierarchical auto-merge) can replace
    # several leaf candidates with a parent whose payload covers more gold
    # elements than any source leaf.  Its attainable ideal must therefore also
    # participate in the denominator; otherwise a valid packed ranking can
    # produce nDCG > 1.
    cutoff = len(ordered_packed)
    idcg = max(
        _idcg(_relevance(gold, ordered_ranked), cutoff),
        _idcg(packed_gains, cutoff),
    )
    if not idcg:
        return 0.0
    return dcg / idcg


def relation_metrics(query: Query, results: Sequence[RetrievalResult]) -> tuple[float | None, float | None]:
    """Compute RCR/CES only when the query has positive required-relation labels.

    ``None`` marks an unlabeled or non-relation-dependent query. It is distinct
    from a labeled query with zero retrieved endpoints, whose score is 0.0.
    """
    required = query.metadata.get("required_relations", [])
    if not required:
        return None, None
    covered = coverage(results)
    complete = 0
    for relation in required:
        source = relation.get("source_id") if isinstance(relation, dict) else None
        target = relation.get("target_id") if isinstance(relation, dict) else None
        if source in covered and target in covered:
            complete += 1
    rcr = complete / len(required)
    return rcr, float(rcr == 1.0)


def aggregate_query_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    """Average available numeric metrics, excluding explicitly missing labels.

    RCR and CES are averaged over relation-dependent queries only. Their
    denominators are included so an empty annotation set cannot look like a
    measured zero.
    """
    if not rows:
        return {}
    keys = {key for row in rows for key, value in row.items() if isinstance(value, (float, int)) and not isinstance(value, bool)}
    result: dict[str, float | int] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), (float, int)) and not isinstance(row.get(key), bool)]
        if values:
            result[key] = sum(values) / len(values)
    for key in ("rcr", "ces"):
        if any(key in row for row in rows):
            result[f"{key}_query_count"] = sum(
                isinstance(row.get(key), (float, int)) and not isinstance(row.get(key), bool)
                for row in rows
            )
    return result
