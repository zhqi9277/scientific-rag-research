"""Compute packing-independent reader-order diagnostics for the QASPER validation cells.

The manuscript's packed-context nDCG is intentionally retained as a diagnostic.  This
offline audit adds a simpler element-level first-hit reciprocal-rank statistic so that the
qualitative representation-by-packing result does not depend on the manuscript's nDCG
normalization.  It reads only archived candidate rankings and local QASPER annotations.
"""

from __future__ import annotations

import json
import random
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from typing import Any

from scirag.datasets import QASPERLoader
from scirag.retrieval import DiversityTokenBudgetPacker, TokenBudgetPacker
from scirag.schemas import Query, RetrievalResult
from scirag.utils import write_json


def _load(path: Path, query_ids: set[str]) -> dict[str, list[RetrievalResult]]:
    rows: dict[str, list[RetrievalResult]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if int(row["budget"]) != 2048 or str(row["query_id"]) not in query_ids:
                continue
            rows[str(row["query_id"])] = [RetrievalResult.model_validate(item) for item in row["results"]]
    return rows


def _order_metrics(query: Query, results: list[RetrievalResult]) -> dict[str, float]:
    gold = set(query.gold_element_ids)
    first_position: dict[str, int] = {}
    for position, result in enumerate(results, start=1):
        for element_id in set(result.element_ids) & gold:
            first_position.setdefault(element_id, position)
    element_mrr = sum(1.0 / first_position[element_id] for element_id in gold if element_id in first_position) / max(len(gold), 1)
    hit_rate = len(first_position) / max(len(gold), 1)
    mean_hit_position = sum(first_position.values()) / len(first_position) if first_position else 0.0
    return {
        "gold_element_first_hit_mrr": element_mrr,
        "gold_element_hit_rate": hit_rate,
        "mean_first_gold_position_hit_elements": mean_hit_position,
    }


def _mean(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0]
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def _cluster_bootstrap(
    differences: dict[str, float],
    queries: dict[str, Query],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, float | int]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for query_id, difference in differences.items():
        clusters[queries[query_id].document_id].append(difference)
    document_ids = sorted(clusters)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        sampled = [rng.choice(document_ids) for _ in document_ids]
        numerator = sum(sum(clusters[document_id]) for document_id in sampled)
        denominator = sum(len(clusters[document_id]) for document_id in sampled)
        samples.append(numerator / denominator)
    samples.sort()
    return {
        "mean_difference": sum(differences.values()) / len(differences),
        "ci95_lower": samples[int(0.025 * (n_resamples - 1))],
        "ci95_upper": samples[int(0.975 * (n_resamples - 1))],
        "documents": len(document_ids),
        "queries": len(differences),
    }


def audit(data_root: Path, baseline: Path, method: Path, *, n_resamples: int = 20_000, seed: int = 42) -> dict[str, Any]:
    bundle = QASPERLoader().load(data_root / "qasper", "validation")
    queries = {
        query.id: query
        for query in bundle.queries
        if query.answer not in (None, "", "unanswerable") and query.gold_element_ids
    }
    candidates = {"fixed": _load(baseline, set(queries)), "sciunit": _load(method, set(queries))}
    metrics: dict[str, dict[str, dict[str, dict[str, float]]]] = {"fixed": {}, "sciunit": {}}
    for representation, rows in candidates.items():
        for policy in ("ranked", "coverage"):
            metrics[representation][policy] = {}
            for query_id, query in queries.items():
                packed = (
                    TokenBudgetPacker(2048).pack(rows[query_id]).results
                    if policy == "ranked"
                    else DiversityTokenBudgetPacker(2048, relevance_weight=0.75, rank_constant=60).pack(rows[query_id]).results
                )
                metrics[representation][policy][query_id] = _order_metrics(query, packed)

    cells = {
        f"{representation}_{policy}": _mean(list(metrics[representation][policy].values()))
        for representation in ("fixed", "sciunit")
        for policy in ("ranked", "coverage")
    }
    interactions: dict[str, dict[str, float | int]] = {}
    for metric in cells["fixed_ranked"]:
        differences = {
            query_id: (
                metrics["sciunit"]["coverage"][query_id][metric]
                - metrics["sciunit"]["ranked"][query_id][metric]
                - metrics["fixed"]["coverage"][query_id][metric]
                + metrics["fixed"]["ranked"][query_id][metric]
            )
            for query_id in queries
        }
        interactions[metric] = _cluster_bootstrap(differences, queries, n_resamples=n_resamples, seed=seed)
    return {
        "protocol": {
            "dataset": "QASPER validation",
            "query_count": len(queries),
            "document_count": len({query.document_id for query in queries.values()}),
            "budget": 2048,
            "candidate_k": 50,
            "bootstrap": "paired source-paper cluster bootstrap",
            "bootstrap_resamples": n_resamples,
            "seed": seed,
            "diagnostic": "element-level first-hit reciprocal rank; missing gold elements contribute zero",
            "baseline_candidates": str(baseline),
            "method_candidates": str(method),
        },
        "cells": cells,
        "interaction": interactions,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(audit(args.data_root, args.baseline, args.method, n_resamples=args.bootstrap_resamples, seed=args.seed), args.output)


if __name__ == "__main__":
    main()
