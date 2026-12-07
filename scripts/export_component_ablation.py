"""Export the frozen QASPER validation component-ablation ledger."""

from __future__ import annotations

import csv
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np

from scirag.datasets import QASPERLoader
from scirag.utils import write_json

BUDGETS = (512, 1024, 2048, 4096)
PRIMARY_BUDGET = 2048
DEFAULT_SAMPLES = 20_000


ARM_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "fixed_ranked",
        "label": "Fixed + ranked",
        "path": "outputs/runs/paper1_ablation_fixed_ranked_validation",
        "status": "formal_new_run",
        "unitization": "Fixed",
        "deduplication": "n/a",
        "packing": "ranked",
    },
    {
        "id": "fixed_coverage",
        "label": "Fixed + coverage",
        "path": "outputs/runs/paper1_hybrid_coverage_mmr",
        "status": "archived_matched_reference",
        "unitization": "Fixed",
        "deduplication": "n/a",
        "packing": "coverage-aware",
    },
    {
        "id": "sciunit_ranked",
        "label": "SciUnit + ranked (dedup)",
        "path": "outputs/runs/paper1_ablation_sciunit_ranked_validation",
        "status": "formal_new_run",
        "unitization": "SciUnit",
        "deduplication": "on",
        "packing": "ranked",
    },
    {
        "id": "sciunit_coverage",
        "label": "SciUnit + coverage (dedup)",
        "path": "outputs/runs/paper1_sciunit_hybrid_coverage_mmr",
        "status": "archived_matched_reference",
        "unitization": "SciUnit",
        "deduplication": "on",
        "packing": "coverage-aware",
    },
    {
        "id": "sciunit_nodedup_ranked",
        "label": "SciUnit + ranked (no dedup)",
        "path": "outputs/runs/paper1_ablation_sciunit_nodedup_ranked_validation",
        "status": "formal_new_run",
        "unitization": "SciUnit",
        "deduplication": "off",
        "packing": "ranked",
    },
    {
        "id": "sciunit_nodedup_coverage",
        "label": "SciUnit + coverage (no dedup)",
        "path": "outputs/runs/paper1_ablation_sciunit_nodedup_coverage_validation",
        "status": "formal_new_run",
        "unitization": "SciUnit",
        "deduplication": "off",
        "packing": "coverage-aware",
    },
)


COMPARISON_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "fixed_ranked_to_sciunit_ranked",
        "label": "Relation-aware unitization (ranked packing)",
        "baseline": "fixed_ranked",
        "method": "sciunit_ranked",
    },
    {
        "id": "fixed_ranked_to_fixed_coverage",
        "label": "Coverage packing within Fixed",
        "baseline": "fixed_ranked",
        "method": "fixed_coverage",
    },
    {
        "id": "sciunit_ranked_to_sciunit_coverage",
        "label": "Coverage packing within SciUnit (dedup)",
        "baseline": "sciunit_ranked",
        "method": "sciunit_coverage",
    },
    {
        "id": "sciunit_nodedup_ranked_to_sciunit_ranked",
        "label": "Unit-set deduplication (ranked packing)",
        "baseline": "sciunit_nodedup_ranked",
        "method": "sciunit_ranked",
    },
    {
        "id": "sciunit_nodedup_ranked_to_sciunit_nodedup_coverage",
        "label": "Coverage packing within SciUnit (no dedup)",
        "baseline": "sciunit_nodedup_ranked",
        "method": "sciunit_nodedup_coverage",
    },
    {
        "id": "fixed_coverage_to_sciunit_coverage",
        "label": "SciUnit conditional comparison under coverage packing",
        "baseline": "fixed_coverage",
        "method": "sciunit_coverage",
    },
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _read_prediction_metrics(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    values: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            metrics = record.get("metrics")
            if isinstance(metrics, dict):
                values[(str(record.get("query_id", "")), int(record.get("budget", 0)))] = metrics
    return values


def _bootstrap_difference(
    baseline: dict[tuple[str, int], dict[str, Any]],
    method: dict[tuple[str, int], dict[str, Any]],
    query_ids: list[str],
    cluster_by_query: dict[str, str],
    budget: int,
    metric: str,
    *,
    seed: int,
    samples: int,
) -> dict[str, float | int | None]:
    differences_by_cluster: dict[str, list[float]] = {}
    for query_id in query_ids:
        key = (query_id, budget)
        if (
            key not in baseline
            or key not in method
            or not _is_number(baseline[key].get(metric))
            or not _is_number(method[key].get(metric))
        ):
            continue
        cluster_id = cluster_by_query[query_id]
        differences_by_cluster.setdefault(cluster_id, []).append(
            float(method[key][metric]) - float(baseline[key][metric])
        )
    differences = np.asarray(
        [value for values in differences_by_cluster.values() for value in values],
        dtype=np.float64,
    )
    if not len(differences):
        return {
            "budget": budget,
            "metric": metric,
            "query_count": 0,
            "cluster_count": 0,
            "mean_difference": None,
            "ci95_lower": None,
            "ci95_upper": None,
        }
    cluster_ids = sorted(differences_by_cluster)
    cluster_sums = np.asarray(
        [sum(differences_by_cluster[cluster_id]) for cluster_id in cluster_ids],
        dtype=np.float64,
    )
    cluster_counts = np.asarray(
        [len(differences_by_cluster[cluster_id]) for cluster_id in cluster_ids],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed + budget + sum(ord(char) for char in metric))
    distribution = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, 1_000):
        count = min(1_000, samples - start)
        sampled_indices = rng.integers(
            0,
            len(cluster_ids),
            size=(count, len(cluster_ids)),
        )
        sampled_sums = cluster_sums[sampled_indices].sum(axis=1)
        sampled_counts = cluster_counts[sampled_indices].sum(axis=1)
        distribution[start : start + count] = sampled_sums / sampled_counts
    lower, upper = np.quantile(distribution, [0.025, 0.975])
    return {
        "budget": budget,
        "metric": metric,
        "query_count": int(len(differences)),
        "cluster_count": int(len(cluster_ids)),
        "mean_difference": float(differences.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
    }


def _format_percent(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.2f}%"


def _format_pp(value: float | None, lower: float | None = None, upper: float | None = None) -> str:
    if value is None:
        return "—"
    if lower is None or upper is None:
        return f"{100 * value:+.2f} pp"
    return f"{100 * value:+.2f} pp [{100 * lower:+.2f}, {100 * upper:+.2f}]"


def _load_arms(project_root: Path) -> dict[str, dict[str, Any]]:
    arms: dict[str, dict[str, Any]] = {}
    for spec in ARM_SPECS:
        run_path = project_root / spec["path"]
        metrics = _read_json(run_path / "metrics.json")
        timing = _read_json(run_path / "timing.json")
        arms[spec["id"]] = {
            **spec,
            "metrics": metrics,
            "timing": timing,
            "run_path": str(run_path),
            "predictions_path": str(run_path / "predictions.jsonl"),
        }
    return arms


def _absolute_rows(arms: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in arms.values():
        metrics = arm["metrics"]
        timing = arm["timing"]
        primary = metrics[str(PRIMARY_BUDGET)]
        packing = timing.get("packing_latency_ms_by_budget", {}).get(str(PRIMARY_BUDGET))
        rows.append(
            {
                "id": arm["id"],
                "label": arm["label"],
                "status": arm["status"],
                "unitization": arm["unitization"],
                "deduplication": arm["deduplication"],
                "packing": arm["packing"],
                "unit_count": int(timing["unit_count"]),
                "indexing_seconds": float(timing["indexing_ms"]) / 1000.0,
                "retrieval_p50_ms": float(timing["retrieval_p50_ms"]),
                "retrieval_p95_ms": float(timing["retrieval_p95_ms"]),
                "packing_p50_ms_2048": float(packing["p50"]) if isinstance(packing, dict) and "p50" in packing else None,
                "packing_p95_ms_2048": float(packing["p95"]) if isinstance(packing, dict) and "p95" in packing else None,
                "average_unit_tokens": float(timing["average_unit_tokens"]),
                "evidence_recall_512": float(metrics["512"]["evidence_recall"]),
                "evidence_recall_1024": float(metrics["1024"]["evidence_recall"]),
                "evidence_recall_2048": float(primary["evidence_recall"]),
                "evidence_recall_4096": float(metrics["4096"]["evidence_recall"]),
                "ndcg_2048": float(primary["ndcg"]),
                "actual_tokens_2048": float(primary["actual_tokens"]),
                "selected_units_2048": float(primary["selected_units"]),
                "query_count": int(timing["query_count"]),
            }
        )
    return rows


def _comparison_rows(
    arms: dict[str, dict[str, Any]],
    query_ids: list[str],
    cluster_by_query: dict[str, str],
    *,
    seed: int,
    samples: int,
) -> list[dict[str, Any]]:
    loaded = {
        arm_id: _read_prediction_metrics(Path(arm["predictions_path"]))
        for arm_id, arm in arms.items()
    }
    rows: list[dict[str, Any]] = []
    for spec in COMPARISON_SPECS:
        baseline_id = spec["baseline"]
        method_id = spec["method"]
        for budget in BUDGETS:
            er = _bootstrap_difference(
                loaded[baseline_id],
                loaded[method_id],
                query_ids,
                cluster_by_query,
                budget,
                "evidence_recall",
                seed=seed,
                samples=samples,
            )
            ndcg = _bootstrap_difference(
                loaded[baseline_id],
                loaded[method_id],
                query_ids,
                cluster_by_query,
                budget,
                "ndcg",
                seed=seed + 17,
                samples=samples,
            )
            rows.append(
                {
                    "id": spec["id"],
                    "label": spec["label"],
                    "baseline": baseline_id,
                    "method": method_id,
                    "budget": budget,
                    "evidence_recall": er,
                    "ndcg": ndcg,
                }
            )
    return rows


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _render_markdown(
    absolute: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    *,
    query_count: int,
    bootstrap_query_count: int,
    samples: int,
) -> str:
    primary_rows = [row for row in absolute]
    lines = [
        "# QASPER validation component ablation",
        "",
        "## Protocol",
        "",
        f"- Split: official QASPER validation; {query_count} answerable queries.",
        f"- Paired bootstrap subset: {bootstrap_query_count} answerable queries with mapped gold evidence.",
        "- Budgets: 512, 1,024, 2,048 and 4,096 tokens; top-50 Bailian dense+BM25 hybrid retrieval.",
        "- All rows use the same frozen validation data, seed, embedder, retriever and evaluator.",
        f"- Paired source-paper cluster bootstrap: {samples:,} resamples; intervals are 95% percentile CIs.",
        "- The two coverage rows without the `formal_new_run` label are archived matched references with identical protocol/configuration; they are retained to complete the 2×2 packing comparison.",
        "- No SciUnit-Rel annotations are attached to this validation run, so RCR/CES are not interpreted here.",
        "",
        "## Absolute results",
        "",
        "| Arm | Status | ER@512 | ER@1024 | ER@2048 | ER@4096 | nDCG@2048 | tokens@2048 | units/query@2048 | unit count | retrieval P50 (ms) | pack P50@2K (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary_rows:
        status = "new" if row["status"] == "formal_new_run" else "archived ref"
        packing_value = (
            "—"
            if row["packing_p50_ms_2048"] is None
            else f"{row['packing_p50_ms_2048']:.3f}"
        )
        lines.append(
            f"| {row['label']} | {status} | {_format_percent(row['evidence_recall_512'])} | {_format_percent(row['evidence_recall_1024'])} | {_format_percent(row['evidence_recall_2048'])} | {_format_percent(row['evidence_recall_4096'])} | {_format_percent(row['ndcg_2048'])} | {row['actual_tokens_2048']:.1f} | {row['selected_units_2048']:.2f} | {row['unit_count']:,} | {row['retrieval_p50_ms']:.2f} | {packing_value} |"
        )
    lines.extend(
        [
            "",
            "## Component contrasts",
            "",
            "Differences are method minus baseline; positive values favor the method.",
            "",
            "| Contrast | ΔER@2048 (95% CI) | ΔnDCG@2048 (95% CI) |",
            "|---|---:|---:|",
        ]
    )
    for row in comparisons:
        if row["budget"] != PRIMARY_BUDGET:
            continue
        er = row["evidence_recall"]
        ndcg = row["ndcg"]
        lines.append(
            f"| {row['label']} | {_format_pp(er['mean_difference'], er['ci95_lower'], er['ci95_upper'])} | {_format_pp(ndcg['mean_difference'], ndcg['ci95_lower'], ndcg['ci95_upper'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The ranked-only contrast does not show a positive SciUnit unitization effect: relation-aware units alone are below the Fixed control at 2K. The positive conditional SciUnit result appears when coverage-aware packing is added, and it comes with a lower nDCG. Within SciUnit, deduplication improves the ranked arm's evidence recall and ranking quality relative to the no-dedup arm, while no-dedup increases the index from 9,475 to 13,266 units and substantially increases indexing cost.",
            "",
            "Coverage-aware packing has different effects by representation: it slightly lowers Fixed ER at 2K but raises SciUnit ER, while reducing nDCG in both cases. The ablation therefore supports a budget-sensitive evidence-assembly interaction rather than a universal claim that SciUnit unitization or coverage packing is independently superior.",
            "",
            "These validation results are development evidence. They do not reopen or retune the frozen QASPER test, and they do not establish relation completeness because the validation rows carry no audited required-relations labels.",
            "",
            "## Artifacts",
            "",
            "- `outputs/tables/paper1_component_ablation.json`",
            "- `outputs/tables/paper1_component_ablation.csv`",
            "- `outputs/metrics/paper1_component_ablation_report.md`",
            "- `outputs/metrics/paper1_component_ablation_bootstrap.json`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-table-json", type=Path, default=Path("outputs/tables/paper1_component_ablation.json"))
    parser.add_argument("--output-table-csv", type=Path, default=Path("outputs/tables/paper1_component_ablation.csv"))
    parser.add_argument("--output-report", type=Path, default=Path("outputs/metrics/paper1_component_ablation_report.md"))
    parser.add_argument("--output-bootstrap", type=Path, default=Path("outputs/metrics/paper1_component_ablation_bootstrap.json"))
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples <= 0:
        raise ValueError("--samples must be positive")

    project_root = args.project_root.resolve()
    arms = _load_arms(project_root)
    bundle = QASPERLoader().load(args.data_root / "qasper", "validation")
    answerable = [query for query in bundle.queries if query.answer not in (None, "", "unanswerable")]
    paired_query_ids = sorted(query.id for query in answerable if query.gold_element_ids)
    cluster_by_query = {
        query_id: query_id.rsplit(":q", 1)[0]
        for query_id in paired_query_ids
    }
    absolute = _absolute_rows(arms)
    comparisons = _comparison_rows(
        arms,
        paired_query_ids,
        cluster_by_query,
        seed=args.seed,
        samples=args.samples,
    )
    payload = {
        "protocol": {
            "dataset": "qasper",
            "split": "validation",
            "answerable_query_count": len(answerable),
            "paired_bootstrap_query_count": len(paired_query_ids),
            "budgets": list(BUDGETS),
            "primary_budget": PRIMARY_BUDGET,
            "bootstrap": "paired source-paper cluster bootstrap",
            "bootstrap_samples": args.samples,
            "bootstrap_cluster_count": len(set(cluster_by_query.values())),
            "seed": args.seed,
            "relation_annotations": False,
        },
        "arms": absolute,
        "comparisons": comparisons,
    }
    write_json(payload, args.output_table_json)
    _write_csv(absolute, args.output_table_csv)
    write_json(
        {
            "protocol": payload["protocol"],
            "comparisons": comparisons,
        },
        args.output_bootstrap,
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(
        _render_markdown(
            absolute,
            comparisons,
            query_count=len(answerable),
            bootstrap_query_count=len(paired_query_ids),
            samples=args.samples,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
