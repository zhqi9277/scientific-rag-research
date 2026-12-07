"""Export frozen QASPER strong-baseline and efficiency tables."""

from __future__ import annotations

import csv
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from scirag.datasets import QASPERLoader

METHODS = (
    ("Fixed Hybrid", "paper1_final_test_hybrid_retrieval", "fixed_hybrid"),
    ("Fixed Dense", "paper1_final_test_fixed_dense_retrieval", "fixed_dense"),
    ("Lexical-Similarity Hybrid", "paper1_final_test_semantic_hybrid_retrieval", "semantic_hybrid"),
    ("Parent–Child Hybrid", "paper1_final_test_parent_child_hybrid_retrieval", "parent_child_hybrid"),
    ("Section Hybrid", "paper1_final_test_section_hybrid_retrieval", "section_hybrid"),
    ("Native-Hierarchy Auto-Merge", "paper1_final_test_hierarchical_auto_merge_retrieval", "hierarchical_auto_merge"),
    ("Direct SciUnit", "paper1_final_test_sciunit_hybrid_retrieval", "direct_sciunit"),
)
BUDGETS = (512, 1024, 2048, 4096)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_table(rows: list[dict[str, Any]], output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / f"{stem}.json"
    csv_path = output / f"{stem}.csv"
    md_path = output / f"{stem}.md"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = list(rows[0]) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    header = "| " + " | ".join(keys) + " |\n| " + " | ".join("---" for _ in keys) + " |\n"
    body = "".join("| " + " | ".join(str(row.get(key, "")) for key in keys) + " |\n" for row in rows)
    md_path.write_text(header + body, encoding="utf-8")


def _mapped_answerable_queries(data_root: Path) -> tuple[set[str], int]:
    bundle = QASPERLoader().load(data_root / "qasper", "test")
    queries = [
        query
        for query in bundle.queries
        if query.answer not in (None, "", "unanswerable") and query.gold_element_ids
    ]
    return {query.id for query in queries}, len({query.document_id for query in queries})


def _mapped_means(predictions_path: Path, query_ids: set[str]) -> dict[int, dict[str, float]]:
    values: dict[int, dict[str, list[float]]] = {
        budget: {"evidence_recall": [], "ndcg": []} for budget in BUDGETS
    }
    with predictions_path.open(encoding="utf-8") as handle:
        for line in handle:
            prediction = json.loads(line)
            if prediction.get("query_id") not in query_ids:
                continue
            budget = int(prediction.get("budget", 0))
            if budget not in values:
                continue
            metrics = prediction.get("metrics", {})
            for metric in ("evidence_recall", "ndcg"):
                value = metrics.get(metric)
                if isinstance(value, (int, float)):
                    values[budget][metric].append(float(value))
    result: dict[int, dict[str, float]] = {}
    for budget in BUDGETS:
        if len(values[budget]["evidence_recall"]) != len(query_ids):
            raise ValueError(
                f"{predictions_path} has {len(values[budget]['evidence_recall'])} of "
                f"{len(query_ids)} mapped test queries at budget {budget}"
            )
        result[budget] = {
            metric: sum(items) / len(items) for metric, items in values[budget].items()
        }
    return result


def main() -> None:
    """Export tables from existing frozen runs and bootstrap artifacts."""
    parser = ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--metric-root", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--table-root", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    mapped_query_ids, mapped_document_count = _mapped_answerable_queries(args.data_root)
    packing_path = args.metric_root / "paper1_packing_latency_replay.json"
    packing = _read_json(packing_path) if packing_path.exists() else {"methods": {}}
    main_rows: list[dict[str, Any]] = []
    efficiency_rows: list[dict[str, Any]] = []
    for label, run_id, packing_label in METHODS:
        run_path = args.run_root / run_id
        metrics = _mapped_means(run_path / "predictions.jsonl", mapped_query_ids)
        timing = _read_json(run_path / "timing.json")
        row: dict[str, Any] = {
            "method": label,
            "mapped_answerable_queries": len(mapped_query_ids),
            "mapped_source_papers": mapped_document_count,
        }
        for budget in BUDGETS:
            values = metrics[budget]
            row[f"er_{budget}"] = values.get("evidence_recall")
            row[f"ndcg_{budget}"] = values.get("ndcg")
        row["er_2048"] = metrics[2048].get("evidence_recall")
        row["ndcg_2048"] = metrics[2048].get("ndcg")
        main_rows.append(row)
        pack = packing.get("methods", {}).get(packing_label or "", {}).get("packing", {}).get("2048", {})
        efficiency_rows.append(
            {
                "method": label,
                "unit_count": timing.get("unit_count"),
                "unitization_ms": timing.get("unitization_ms"),
                "indexing_ms": timing.get("indexing_ms"),
                "index_size_bytes": sum(path.stat().st_size for path in (run_path / "index").rglob("*") if path.is_file()) if (run_path / "index").exists() else None,
                "retrieval_p50_ms": timing.get("retrieval_p50_ms"),
                "retrieval_p95_ms": timing.get("retrieval_p95_ms"),
                "packing_p50_ms_2048": pack.get("p50_ms"),
                "packing_p95_ms_2048": pack.get("p95_ms"),
            }
        )
    _write_table(main_rows, args.table_root, "paper1_qasper_test_strong_baselines")
    _write_table(efficiency_rows, args.table_root, "paper1_qasper_test_efficiency")


if __name__ == "__main__":
    main()
