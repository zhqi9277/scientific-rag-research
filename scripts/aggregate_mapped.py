"""Aggregate completed retrieval runs on answerable queries with mapped gold evidence."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from typing import Any

from scirag.datasets import QASPERLoader
from scirag.evaluation import aggregate_query_metrics
from scirag.utils import write_json


def _mapped_answerable_ids(data_root: Path, dataset: str, split: str) -> set[str]:
    """Return answerable QASPER IDs whose evidence mapped to normalized elements."""
    if dataset != "qasper":
        return set()
    bundle = QASPERLoader().load(data_root / dataset, split)
    return {query.id for query in bundle.queries if query.answer not in (None, "", "unanswerable") and query.gold_element_ids}


def aggregate_mapped_runs(root: Path, data_root: Path) -> list[dict[str, Any]]:
    """Aggregate per-query metrics after excluding unanswerable/unmapped queries."""
    rows: list[dict[str, Any]] = []
    id_cache: dict[tuple[str, str], set[str]] = {}
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        metadata_path = run_dir / "metadata.json"
        predictions_path = run_dir / "predictions.jsonl"
        if not metadata_path.exists() or not predictions_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        dataset = str(metadata.get("dataset", ""))
        split = str(metadata.get("split", ""))
        cache_key = (dataset, split)
        if cache_key not in id_cache:
            id_cache[cache_key] = _mapped_answerable_ids(data_root, dataset, split)
        query_ids = id_cache[cache_key]
        per_budget: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with predictions_path.open(encoding="utf-8") as handle:
            for line in handle:
                prediction = json.loads(line)
                if prediction.get("query_id") not in query_ids:
                    continue
                metrics = prediction.get("metrics")
                if isinstance(metrics, dict):
                    per_budget[str(prediction["budget"])].append(metrics)
        for budget, metric_rows in sorted(per_budget.items(), key=lambda item: int(item[0])):
            rows.append(
                {
                    "run_id": run_dir.name,
                    "budget": int(budget),
                    "mapped_answerable_query_count": len(metric_rows),
                    **aggregate_query_metrics(metric_rows),
                    **{key: metadata[key] for key in ("dataset", "split", "unitizer", "embedding_model", "retriever") if key in metadata},
                }
            )
    return rows


def main() -> None:
    """Write mapped-answerable aggregate metrics."""
    parser = ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(aggregate_mapped_runs(args.root, args.data_root), args.output)


if __name__ == "__main__":
    main()
