"""Independently verify frozen LitQA2 end-to-end QA artifacts."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from scirag.datasets import LitQA2Loader
from scirag.evaluation.qa import make_multiple_choice_prompt, parse_multiple_choice_answer
from scirag.utils import write_json

_BUDGETS = (512, 1024, 2048, 4096)
_BOUNDED_METRICS = (
    "mc_accuracy",
    "answer_f1",
    "citation_f1",
    "citation_precision",
    "citation_recall",
    "evidence_recall",
    "evidence_precision",
    "evidence_f1",
    "ndcg",
    "mrr",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"prediction rows must be objects: {path}")
                rows.append(value)
    return rows


def _verify_arm(
    path: Path,
    *,
    queries: dict[str, Any],
    element_ids: set[str],
    seed: int,
) -> tuple[dict[str, Any], list[str]]:
    rows = _read_jsonl(path)
    violations: list[str] = []
    expected_keys = {(query_id, budget) for query_id in queries for budget in _BUDGETS}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        query_id = str(row.get("query_id", ""))
        budget = int(row.get("budget", 0))
        key = (query_id, budget)
        if key in seen:
            violations.append(f"{path}: duplicate row {key}")
        seen.add(key)
        query = queries.get(query_id)
        if query is None:
            violations.append(f"{path}: unexpected query {query_id}")
            continue
        if budget not in _BUDGETS:
            violations.append(f"{path}: unexpected budget {budget} for {query_id}")
        metadata = row.get("query_metadata")
        if not isinstance(metadata, dict):
            violations.append(f"{path}: missing query_metadata for {key}")
        elif metadata.get("source_document_ids") != query.metadata.get("source_document_ids"):
            violations.append(f"{path}: source-document metadata mismatch for {key}")
        results = row.get("results")
        if not isinstance(results, list):
            violations.append(f"{path}: missing results for {key}")
        else:
            result_element_ids = {
                str(element_id)
                for result in results
                if isinstance(result, dict)
                for element_id in result.get("element_ids", [])
            }
            unknown = result_element_ids - element_ids
            if unknown:
                violations.append(f"{path}: unknown result elements for {key}: {len(unknown)}")
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            violations.append(f"{path}: missing metrics for {key}")
            continue
        actual_tokens = metrics.get("actual_tokens")
        if isinstance(actual_tokens, (float, int)) and float(actual_tokens) > budget + 1e-6:
            violations.append(f"{path}: token budget exceeded for {key}")
        for metric in _BOUNDED_METRICS:
            value = metrics.get(metric)
            if isinstance(value, (float, int)) and not 0.0 <= float(value) <= 1.0:
                violations.append(f"{path}: {metric} outside [0,1] for {key}")
        if float(metrics.get("qa_request_failed", 0.0)) != 0.0:
            violations.append(f"{path}: failed QA request for {key}")
        choice_options = query.metadata.get("answer_options")
        if not isinstance(choice_options, list):
            violations.append(f"{path}: missing LitQA2 choices for {key}")
            continue
        prompt = make_multiple_choice_prompt(
            query.text,
            [str(option) for option in choice_options],
            query_id=query.id,
            seed=seed,
        )
        if row.get("choice_order") != list(prompt.source_indices):
            violations.append(f"{path}: non-reproducible choice order for {key}")
        if row.get("gold_choice_label") != prompt.gold_label:
            violations.append(f"{path}: gold choice label mismatch for {key}")
        predicted = parse_multiple_choice_answer(str(row.get("answer", "")), prompt)
        predicted_label = row.get("predicted_choice_label")
        expected_label = chr(ord("A") + predicted) if predicted is not None else None
        if predicted_label != expected_label:
            violations.append(f"{path}: predicted choice label mismatch for {key}")
        expected_accuracy = float(predicted == prompt.gold_index)
        if abs(float(metrics.get("mc_accuracy", -1.0)) - expected_accuracy) > 1e-12:
            violations.append(f"{path}: mc_accuracy mismatch for {key}")
        citation_map = row.get("citation_map", {})
        labels = row.get("citation_labels", [])
        if not isinstance(citation_map, dict) or not isinstance(labels, list):
            violations.append(f"{path}: malformed citation payload for {key}")
        else:
            invalid = [label for label in labels if str(label) not in citation_map]
            if invalid:
                violations.append(f"{path}: invalid citation label for {key}")
            cited = {str(value) for value in row.get("citation_element_ids", [])}
            if not cited <= element_ids:
                violations.append(f"{path}: citation references unknown element for {key}")
    missing = expected_keys - seen
    if missing:
        violations.append(f"{path}: missing {len(missing)} query-budget rows")
    return {
        "path": str(path),
        "row_count": len(rows),
        "query_count": len({str(row.get("query_id", "")) for row in rows}),
        "source_document_count": len(
            {
                str(query.document_id)
                for query_id, query in queries.items()
                if (query_id, 512) in seen
            }
        ),
        "qa_error_count": sum(
            float(row.get("metrics", {}).get("qa_request_failed", 0.0)) != 0.0
            for row in rows
            if isinstance(row.get("metrics"), dict)
        ),
    }, violations


def verify(
    *,
    data_root: Path,
    baseline_path: Path,
    method_path: Path,
    bootstrap_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Check split identity, evidence IDs, choices, budgets and QA failures."""
    bundle = LitQA2Loader().load(data_root / "litqa2", "validation")
    manifest = json.loads(
        (data_root / "litqa2" / "litqa2-eval-evaluable-manifest.json").read_text(
            encoding="utf-8"
        )
    )
    manifest_ids = {str(value) for value in manifest["split"]["holdout_query_ids"]}
    queries = {
        query.id: query
        for query in bundle.queries
        if query.id in manifest_ids and query.gold_element_ids
    }
    element_ids = {
        element.id for document in bundle.documents for element in document.elements
    }
    violations: list[str] = []
    if set(queries) != manifest_ids:
        violations.append("frozen manifest and mapped loader query IDs differ")
    arm_summaries: dict[str, Any] = {}
    for name, path in (("baseline", baseline_path), ("method", method_path)):
        summary, arm_violations = _verify_arm(
            path, queries=queries, element_ids=element_ids, seed=seed
        )
        arm_summaries[name] = summary
        violations.extend(arm_violations)
    if bootstrap_path is not None and not bootstrap_path.exists():
        violations.append(f"bootstrap artifact does not exist: {bootstrap_path}")
    return {
        "is_valid": not violations,
        "violation_count": len(violations),
        "first_violation": violations[0] if violations else None,
        "violations": violations,
        "protocol": {
            "dataset": "LitQA2",
            "official_split": "eval",
            "frozen_evaluable_query_count": len(queries),
            "staged_document_count": len(bundle.documents),
            "global_retrieval_corpus": True,
            "query_document_oracle": False,
            "bootstrap": str(bootstrap_path) if bootstrap_path else None,
        },
        "arms": arm_summaries,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--bootstrap", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = verify(
        data_root=args.data_root,
        baseline_path=args.baseline,
        method_path=args.method,
        bootstrap_path=args.bootstrap,
        seed=args.seed,
    )
    write_json(result, args.output)
    print(json.dumps({key: result[key] for key in ("is_valid", "violation_count", "first_violation")}, indent=2))
    if not result["is_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
