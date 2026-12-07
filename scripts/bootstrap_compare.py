"""Paired bootstrap confidence intervals for two completed retrieval runs."""

import json
import random
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from typing import TypeGuard

import numpy as np

from scirag.datasets import QASPERLoader
from scirag.utils import write_json


def _prediction_metrics(path: Path, query_ids: set[str]) -> dict[tuple[str, int], dict[str, object]]:
    values: dict[tuple[str, int], dict[str, object]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            query_id = str(record.get("query_id", ""))
            budget = int(record.get("budget", 0))
            if query_id in query_ids:
                metrics = record.get("metrics")
                if isinstance(metrics, dict):
                    values[(query_id, budget)] = metrics
    return values


def paired_bootstrap(
    baseline_path: Path,
    method_path: Path,
    query_ids: set[str],
    *,
    metric: str = "evidence_recall",
    seed: int = 42,
    samples: int = 5000,
) -> list[dict[str, float | int | None]]:
    """Estimate paired mean differences and percentile 95% intervals."""
    baseline = _prediction_metrics(baseline_path, query_ids)
    method = _prediction_metrics(method_path, query_ids)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | None]] = []
    for budget in (512, 1024, 2048, 4096):
        paired_values = []
        for query_id in sorted(query_ids):
            key = (query_id, budget)
            if key not in method or key not in baseline:
                continue
            method_value = method[key].get(metric)
            baseline_value = baseline[key].get(metric)
            if not _is_numeric(method_value) or not _is_numeric(baseline_value):
                continue
            paired_values.append(float(method_value) - float(baseline_value))
        differences = np.asarray(paired_values, dtype=np.float64)
        if not len(differences):
            rows.append({"budget": budget, "query_count": 0, "mean_difference": None, "ci95_lower": None, "ci95_upper": None})
            continue
        indices = rng.integers(0, len(differences), size=(samples, len(differences)))
        bootstrap_means = differences[indices].mean(axis=1)
        lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
        rows.append({"budget": budget, "query_count": int(len(differences)), "mean_difference": float(differences.mean()), "ci95_lower": float(lower), "ci95_upper": float(upper)})
    return rows


def cluster_bootstrap_predictions(
    baseline_path: Path,
    method_path: Path,
    *,
    metrics: tuple[str, ...],
    budgets: tuple[int, ...] = (512, 1024, 2048, 4096),
    seed: int = 42,
    samples: int = 20_000,
) -> dict[str, object]:
    """Compare QA/retrieval metrics using paired query differences and paper clusters."""
    if samples <= 0:
        raise ValueError("samples must be positive")
    baseline = _read_all_prediction_metrics(baseline_path)
    method = _read_all_prediction_metrics(method_path)
    baseline_clusters = _read_prediction_clusters(baseline_path)
    method_clusters = _read_prediction_clusters(method_path)
    common = set(baseline) & set(method)
    results: dict[str, object] = {
        "protocol": {
            "baseline": str(baseline_path),
            "method": str(method_path),
            "pairing": "same query_id and token budget",
            "bootstrap": "paired source-document cluster bootstrap",
            "resamples": samples,
            "seed": seed,
        },
        "comparisons": {},
    }
    comparisons: dict[str, object] = {}
    for budget in budgets:
        keys = sorted((key for key in common if key[1] == budget), key=lambda key: key[0])
        for metric in metrics:
            differences_by_document: dict[str, list[float]] = defaultdict(list)
            baseline_values: list[float] = []
            method_values: list[float] = []
            for key in keys:
                baseline_value = baseline[key].get(metric)
                method_value = method[key].get(metric)
                if not _is_numeric(baseline_value) or not _is_numeric(method_value):
                    continue
                query_id = key[0]
                document_id = baseline_clusters.get(
                    (query_id, budget),
                    method_clusters.get((query_id, budget), query_id.rsplit(":q", 1)[0]),
                )
                baseline_float = float(baseline_value)
                method_float = float(method_value)
                differences_by_document[document_id].append(method_float - baseline_float)
                baseline_values.append(baseline_float)
                method_values.append(method_float)
            cluster_ids = sorted(differences_by_document)
            if not cluster_ids:
                continue
            rng = random.Random(seed + budget)
            bootstrapped: list[float] = []
            for _ in range(samples):
                sampled = [rng.choice(cluster_ids) for _ in cluster_ids]
                values = [difference for document_id in sampled for difference in differences_by_document[document_id]]
                bootstrapped.append(sum(values) / len(values))
            bootstrapped.sort()
            raw_differences = [value for values in differences_by_document.values() for value in values]
            comparison_key = f"{budget}:{metric}"
            comparisons[comparison_key] = {
                "budget": budget,
                "metric": metric,
                "queries": len(raw_differences),
                "documents": len(cluster_ids),
                "baseline_mean": sum(baseline_values) / len(baseline_values),
                "method_mean": sum(method_values) / len(method_values),
                "mean_difference": sum(raw_differences) / len(raw_differences),
                "ci95_lower": bootstrapped[int(0.025 * (samples - 1))],
                "ci95_upper": bootstrapped[int(0.975 * (samples - 1))],
            }
    results["comparisons"] = comparisons
    return results


def _read_all_prediction_metrics(path: Path) -> dict[tuple[str, int], dict[str, object]]:
    """Load every per-query metric row from a run's predictions file."""
    values: dict[tuple[str, int], dict[str, object]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            metrics = record.get("metrics")
            if isinstance(metrics, dict):
                values[(str(record.get("query_id", "")), int(record.get("budget", 0)))] = metrics
    return values


def _read_prediction_clusters(path: Path) -> dict[tuple[str, int], str]:
    """Read source-document clusters from prediction metadata when available.

    QASPER historically encodes the document in ``paper_id:q...`` query IDs,
    while LitQA2 stores the resolved source document in
    ``query_metadata.source_document_ids``.  Prefer the explicit metadata and
    retain the legacy query-ID fallback for older artifacts and unit tests.
    """
    values: dict[tuple[str, int], str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            query_id = str(record.get("query_id", ""))
            budget = int(record.get("budget", 0))
            metadata = record.get("query_metadata")
            cluster_id: str | None = None
            if isinstance(metadata, dict):
                source_ids = metadata.get("source_document_ids")
                if isinstance(source_ids, list) and source_ids:
                    cluster_id = str(source_ids[0])
                elif metadata.get("document_id"):
                    cluster_id = str(metadata["document_id"])
            values[(query_id, budget)] = cluster_id or query_id.rsplit(":q", 1)[0]
    return values


def _is_numeric(value: object) -> TypeGuard[int | float]:
    """Return whether a metric is measured rather than missing/null."""
    return isinstance(value, (float, int)) and not isinstance(value, bool)


def main() -> None:
    """Compare two runs on answerable QASPER queries with mapped evidence."""
    parser = ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--mode", choices=("retrieval", "qa"), default="retrieval")
    parser.add_argument("--metrics", nargs="+", default=["answer_f1", "citation_f1", "citation_recall", "evidence_recall", "ndcg"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[512, 1024, 2048, 4096])
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "qa":
        result = cluster_bootstrap_predictions(
            args.baseline,
            args.method,
            metrics=tuple(args.metrics),
            budgets=tuple(args.budgets),
            seed=args.seed,
            samples=args.samples,
        )
        write_json(result, args.output)
    else:
        bundle = QASPERLoader().load(args.data_root / "qasper", "validation")
        query_ids = {query.id for query in bundle.queries if query.answer not in (None, "", "unanswerable") and query.gold_element_ids}
        write_json(paired_bootstrap(args.baseline, args.method, query_ids, seed=args.seed, samples=args.samples), args.output)


if __name__ == "__main__":
    main()
