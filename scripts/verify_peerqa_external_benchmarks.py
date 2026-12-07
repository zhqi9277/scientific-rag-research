"""Independently verify archived PeerQA external-benchmark artifacts."""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from scirag.datasets import PeerQALoader
from scirag.utils import write_json


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _close(left: float, right: float, tolerance: float = 1e-10) -> bool:
    return abs(left - right) <= tolerance


def verify(
    *,
    data_root: Path,
    metric_path: Path,
    query_path: Path,
    run_path: Path,
) -> dict[str, Any]:
    """Recompute aggregates and verify budgets, identities, hashes, and format."""
    result = json.loads(metric_path.read_text(encoding="utf-8"))
    rows = _read_jsonl(query_path)
    bundle = PeerQALoader().load(data_root / "peerqa", "test")
    expected_queries = {query.id: query for query in bundle.queries}
    violations: list[str] = []

    row_ids = [str(row.get("query_id")) for row in rows]
    if len(row_ids) != len(set(row_ids)):
        violations.append("duplicate query_id in query artifact")
    if set(row_ids) != set(expected_queries):
        violations.append("query artifact IDs do not match the staged PeerQA split")
    if len(rows) != int(result["protocol"]["query_count"]):
        violations.append("query artifact count does not match result protocol")
    if len({query.document_id for query in bundle.queries}) != int(
        result["protocol"]["document_count"]
    ):
        violations.append("source-paper cluster count does not match protocol")

    budgets = [str(value) for value in result["protocol"]["budgets"]]
    arms = list(result["protocol"]["arm_labels"])
    bounded_metrics = ("evidence_recall", "evidence_precision", "mrr", "ndcg")
    recomputed: dict[str, dict[str, dict[str, float]]] = {}
    for budget in budgets:
        recomputed[budget] = {}
        numeric_budget = int(budget)
        for arm in arms:
            arm_rows = [row["metrics"][arm][budget] for row in rows]
            for index, metric_row in enumerate(arm_rows):
                actual_tokens = float(metric_row["actual_tokens"])
                if actual_tokens < 0 or actual_tokens > numeric_budget + 1e-9:
                    violations.append(
                        f"budget violation: query={row_ids[index]} arm={arm} "
                        f"budget={budget} actual={actual_tokens}"
                    )
                for metric in bounded_metrics:
                    value = float(metric_row[metric])
                    if not 0.0 <= value <= 1.0:
                        violations.append(
                            f"metric out of range: query={row_ids[index]} "
                            f"arm={arm} budget={budget} metric={metric} value={value}"
                        )
            numeric_keys = {
                key
                for metric_row in arm_rows
                for key, value in metric_row.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            recomputed[budget][arm] = {
                key: sum(float(row[key]) for row in arm_rows) / len(arm_rows)
                for key in numeric_keys
            }
            archived = result["metrics_by_budget"][budget][arm]
            for key, value in recomputed[budget][arm].items():
                if key in archived and not _close(value, float(archived[key])):
                    violations.append(
                        f"aggregate mismatch: arm={arm} budget={budget} metric={key}"
                    )

    candidate_recomputed: dict[str, dict[str, float]] = {}
    for arm in arms:
        arm_rows = [row["candidate_metrics"][arm] for row in rows]
        numeric_keys = set(arm_rows[0])
        candidate_recomputed[arm] = {
            key: sum(float(row[key]) for row in arm_rows) / len(arm_rows)
            for key in numeric_keys
        }
        for key, value in candidate_recomputed[arm].items():
            archived = float(result["candidate_metrics"][arm][key])
            if not _close(value, archived):
                violations.append(f"candidate aggregate mismatch: arm={arm} metric={key}")

    treatment = str(result["config"]["evaluation"]["comparisons"]["treatment"])
    for budget, controls in result["paired_comparisons"].items():
        for control, metrics in controls.items():
            for metric, effect in metrics.items():
                differences = [
                    float(row["metrics"][treatment][budget][metric])
                    - float(row["metrics"][control][budget][metric])
                    for row in rows
                ]
                observed = sum(differences) / len(differences)
                if not _close(observed, float(effect["mean_difference"])):
                    violations.append(
                        f"paired effect mismatch: budget={budget} control={control} metric={metric}"
                    )
                wins = sum(value > 0 for value in differences)
                losses = sum(value < 0 for value in differences)
                ties = len(differences) - wins - losses
                if (wins, ties, losses) != (
                    int(effect["wins"]),
                    int(effect["ties"]),
                    int(effect["losses"]),
                ):
                    violations.append(
                        f"paired W/T/L mismatch: budget={budget} control={control} metric={metric}"
                    )

    provenance = bundle.metadata["provenance"]
    hash_checks: dict[str, bool] = {}
    for name, payload in provenance["raw_files"].items():
        local_path = Path(str(payload["local_path"]))
        hash_checks[name] = local_path.exists() and _sha256(local_path) == payload["sha256"]
        if not hash_checks[name]:
            violations.append(f"raw data hash mismatch: {name}")

    index_checks: dict[str, Any] = {}
    expected_counts = {
        "fixed": int(result["unit_counts"]["fixed"]),
        "element": int(result["unit_counts"]["element"]),
        "sciunit": int(result["unit_counts"]["sciunit"]),
    }
    arm_index = {
        "fixed_hybrid": "fixed",
        "element_hybrid_top50": "element",
        "element_hybrid_top200": "element",
        "hierarchical_auto_merge": "element",
        "kg2rag_style_k10": "element",
        "kg2rag_style_k50": "element",
        "direct_sciunit": "sciunit",
        "sciunit_atomic_coherence": "element",
    }
    unit_ids: dict[str, set[str]] = {}
    for name, expected_count in expected_counts.items():
        dense_payload = json.loads(
            (run_path / "indexes" / name / "dense" / "units.json").read_text(
                encoding="utf-8"
            )
        )
        sparse_payload = json.loads(
            (run_path / "indexes" / name / "bm25" / "bm25.json").read_text(
                encoding="utf-8"
            )
        )
        dense_ids = [str(unit["id"]) for unit in dense_payload]
        sparse_ids = [str(unit["id"]) for unit in sparse_payload["units"]]
        unit_ids[name] = set(dense_ids)
        check = {
            "expected_count": expected_count,
            "dense_count": len(dense_ids),
            "sparse_count": len(sparse_ids),
            "unique_dense_ids": len(set(dense_ids)) == len(dense_ids),
            "dense_sparse_identity": dense_ids == sparse_ids,
        }
        index_checks[name] = check
        if not (
            len(dense_ids) == expected_count
            and len(sparse_ids) == expected_count
            and check["unique_dense_ids"]
            and check["dense_sparse_identity"]
        ):
            violations.append(f"index identity/count mismatch: {name}")

    for row in rows:
        for arm, ranking in row["ranking_unit_ids"].items():
            source = arm_index[arm]
            missing = set(map(str, ranking)) - unit_ids[source]
            if missing:
                violations.append(
                    f"ranking references {len(missing)} unknown units: "
                    f"query={row['query_id']} arm={arm}"
                )

    return {
        "is_valid": not violations,
        "violation_count": len(violations),
        "first_violation": violations[0] if violations else None,
        "violations": violations,
        "checks": {
            "query_count": len(rows),
            "query_ids_match": set(row_ids) == set(expected_queries),
            "source_paper_clusters": len({query.document_id for query in bundle.queries}),
            "raw_hashes": hash_checks,
            "indexes": index_checks,
            "budgets_replayed": budgets,
            "arms_replayed": arms,
            "aggregates_recomputed": True,
            "paired_effects_recomputed": True,
        },
        "recomputed_metrics_by_budget": recomputed,
        "recomputed_candidate_metrics": candidate_recomputed,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--metric-path",
        type=Path,
        default=Path("outputs/metrics/paper1_peerqa_external_strong_baselines.json"),
    )
    parser.add_argument(
        "--query-path",
        type=Path,
        default=Path("outputs/metrics/paper1_peerqa_external_strong_baselines_queries.jsonl"),
    )
    parser.add_argument(
        "--run-path",
        type=Path,
        default=Path("outputs/runs/paper1_peerqa_external_strong_baselines"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/metrics/paper1_peerqa_external_strong_baselines_verification.json"),
    )
    args = parser.parse_args()
    result = verify(
        data_root=args.data_root,
        metric_path=args.metric_path,
        query_path=args.query_path,
        run_path=args.run_path,
    )
    write_json(result, args.output)
    print(json.dumps({key: result[key] for key in ("is_valid", "violation_count", "first_violation")}, indent=2))
    if not result["is_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
