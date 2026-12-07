"""Replay context packers on frozen predictions and record online cost.

This script never calls an embedding or generation provider. It measures only
the budget-packing stage from already-frozen prediction rankings, so it can be
used to complete the efficiency table without changing any test result.
"""

from __future__ import annotations

import json
import statistics
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from scirag.datasets import QASPERLoader
from scirag.retrieval import DiversityTokenBudgetPacker, HierarchicalAutoMergePacker
from scirag.schemas import DocumentElement, RetrievalResult
from scirag.utils import write_json


def _percentile(values: list[float], percentile: float) -> float:
    """Return a deterministic nearest-rank percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(percentile * (len(ordered) - 1)))
    return ordered[index]


def _read_prediction_rows(path: Path) -> dict[int, list[list[RetrievalResult]]]:
    """Read ranked results grouped by budget from frozen predictions."""
    grouped: dict[int, list[list[RetrievalResult]]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            budget = int(record["budget"])
            ranked = [RetrievalResult.model_validate(item) for item in record["results"]]
            grouped.setdefault(budget, []).append(ranked)
    return grouped


def _measure(
    rows: dict[int, list[list[RetrievalResult]]],
    *,
    elements: dict[str, DocumentElement] | None,
    method: str,
) -> dict[str, dict[str, float | int | str]]:
    """Measure pack-only latency for each budget."""
    output: dict[str, dict[str, float | int | str]] = {}
    for budget, rankings in sorted(rows.items()):
        latencies: list[float] = []
        if method == "hierarchical_auto_merge":
            if elements is None:
                raise ValueError("hierarchical_auto_merge requires document elements")
            packer = HierarchicalAutoMergePacker(budget, elements)
        else:
            packer = DiversityTokenBudgetPacker(
                budget,
                relevance_weight=0.75,
                rank_constant=60,
            )
        # One warm-up avoids counting one-time Python object initialization.
        if rankings:
            packer.pack(list(rankings[0]))
        for ranked in rankings:
            started = time.perf_counter()
            packer.pack(list(ranked))
            latencies.append((time.perf_counter() - started) * 1000)
        output[str(budget)] = {
            "method": method,
            "query_count": len(latencies),
            "p50_ms": statistics.median(latencies) if latencies else 0.0,
            "p95_ms": _percentile(latencies, 0.95),
            "mean_ms": statistics.fmean(latencies) if latencies else 0.0,
        }
    return output


def main() -> None:
    """Replay all requested frozen runs without provider calls."""
    parser = ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--run-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics/paper1_packing_latency_replay.json"))
    args = parser.parse_args()
    manifest = {
        "fixed_hybrid": ("paper1_final_test_hybrid_retrieval", "coverage_mmr"),
        "direct_sciunit": ("paper1_final_test_sciunit_hybrid_retrieval", "coverage_mmr"),
        "fixed_dense": ("paper1_final_test_fixed_dense_retrieval", "coverage_mmr"),
        "semantic_hybrid": ("paper1_final_test_semantic_hybrid_retrieval", "coverage_mmr"),
        "parent_child_hybrid": ("paper1_final_test_parent_child_hybrid_retrieval", "coverage_mmr"),
        "section_hybrid": ("paper1_final_test_section_hybrid_retrieval", "coverage_mmr"),
        "hierarchical_auto_merge": ("paper1_final_test_hierarchical_auto_merge_retrieval", "hierarchical_auto_merge"),
    }
    bundle = QASPERLoader().load(args.data_root / "qasper", "test")
    elements = {
        element.id: element
        for document in bundle.documents
        for element in document.elements
    }
    result: dict[str, Any] = {
        "protocol": {
            "source": "frozen prediction rankings",
            "provider_calls": 0,
            "packing_only": True,
            "budgets": [512, 1024, 2048, 4096],
        },
        "methods": {},
    }
    for label, (run_id, method) in manifest.items():
        prediction_path = args.run_root / run_id / "predictions.jsonl"
        if not prediction_path.exists():
            raise FileNotFoundError(prediction_path)
        rows = _read_prediction_rows(prediction_path)
        result["methods"][label] = {
            "run_id": run_id,
            "packing": _measure(
                rows,
                elements=elements if method == "hierarchical_auto_merge" else None,
                method=method,
            ),
        }
    write_json(result, args.output)


if __name__ == "__main__":
    main()
