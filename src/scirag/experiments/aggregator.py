"""Aggregate run metrics into publication tables."""

import json
from pathlib import Path


def aggregate_runs(root: Path) -> list[dict[str, object]]:
    """Read metrics from all completed runs into one row per run and budget."""
    rows: list[dict[str, object]] = []
    for metrics_path in sorted(root.glob("*/metrics.json")):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        aggregates = payload.get("aggregates", payload) if isinstance(payload, dict) else {}
        metadata_path = metrics_path.parent / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        for budget, metrics in aggregates.items():
            if not isinstance(metrics, dict):
                continue
            row: dict[str, object] = {"run_id": metrics_path.parent.name, "budget": int(budget), **metrics}
            for key in ("dataset", "split", "unitizer", "embedding_model", "retriever"):
                if key in metadata:
                    row[key] = metadata[key]
            rows.append(row)
    return rows
