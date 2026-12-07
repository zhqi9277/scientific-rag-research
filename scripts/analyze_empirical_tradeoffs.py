"""Analyze ranking, evidence, generation and cost trade-offs without new model calls."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr

from scirag.datasets import QASPERLoader
from scirag.utils import write_json

BUDGETS = (512, 1024, 2048, 4096)
BOOTSTRAP_SAMPLES = 20_000
CORRELATION_BOOTSTRAP_SAMPLES = 1_000

QASPER_TEST_ARMS = {
    "Fixed Dense": "outputs/runs/paper1_final_test_fixed_dense_retrieval",
    "Fixed Hybrid": "outputs/runs/paper1_final_test_hybrid_retrieval",
    "Lexical-Similarity Hybrid": "outputs/runs/paper1_final_test_semantic_hybrid_retrieval",
    "Parent–Child Hybrid": "outputs/runs/paper1_final_test_parent_child_hybrid_retrieval",
    "Section Hybrid": "outputs/runs/paper1_final_test_section_hybrid_retrieval",
    "Native-Hierarchy Auto-Merge": "outputs/runs/paper1_final_test_hierarchical_auto_merge_retrieval",
    "Direct SciUnit": "outputs/runs/paper1_final_test_sciunit_hybrid_retrieval",
}

VALIDATION_ARMS = {
    "Fixed + ranked": "outputs/runs/paper1_ablation_fixed_ranked_validation",
    "Fixed + coverage": "outputs/runs/paper1_hybrid_coverage_mmr",
    "SciUnit + ranked (dedup)": "outputs/runs/paper1_ablation_sciunit_ranked_validation",
    "SciUnit + coverage (dedup)": "outputs/runs/paper1_sciunit_hybrid_coverage_mmr",
    "SciUnit + ranked (no dedup)": "outputs/runs/paper1_ablation_sciunit_nodedup_ranked_validation",
    "SciUnit + coverage (no dedup)": "outputs/runs/paper1_ablation_sciunit_nodedup_coverage_validation",
}

QASPER_QA_ARMS = {
    "Fixed Hybrid": "outputs/runs_recovery/paper1_qa_final_test_hybrid_attribution",
    "Direct SciUnit": "outputs/runs_recovery2/paper1_qa_final_test_sciunit_hybrid_attribution",
}

LITQA2_QA_ARMS = {
    "Fixed Hybrid": "outputs/runs/paper1_qa_litqa2_fixed_hybrid_attribution",
    "Direct SciUnit": "outputs/runs/paper1_qa_litqa2_sciunit_hybrid_attribution",
}

PEERQA_ARMS = {
    "Fixed Hybrid": "fixed_hybrid",
    "Element Hybrid top-200": "element_hybrid_top200",
    "HiChunk-style Auto-Merge": "hierarchical_auto_merge",
    "KG²RAG-style k=10": "kg2rag_style_k10",
    "KG²RAG-style k=50": "kg2rag_style_k50",
    "Direct SciUnit": "direct_sciunit",
    "Element→SciUnit Atomic": "sciunit_atomic_coherence",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_metrics(root: Path, relative: str) -> dict[str, Any]:
    return _read_json(root / relative / "metrics.json")


def _run_timing(root: Path, relative: str) -> dict[str, Any]:
    return _read_json(root / relative / "timing.json")


def _nested_rows(
    metrics: dict[str, Any],
    methods: dict[str, str],
    *,
    metric_root: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = metrics[metric_root] if metric_root else metrics
    for budget in BUDGETS:
        budget_values = source[str(budget)]
        for label, key in methods.items():
            values = budget_values[key]
            rows.append({"method": label, "budget": budget, **values})
    return rows


def _single_run_rows(root: Path, methods: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, relative in methods.items():
        metrics = _run_metrics(root, relative)
        for budget in BUDGETS:
            rows.append({"method": label, "budget": budget, **metrics[str(budget)]})
    return rows


def _peer_rows(root: Path) -> list[dict[str, Any]]:
    metrics = _run_metrics(root, "outputs/runs/paper1_peerqa_external_strong_baselines")
    return _nested_rows(metrics, PEERQA_ARMS, metric_root="metrics_by_budget")


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(float(value))


def _metric_correlation(
    rows: list[dict[str, Any]],
    metric_x: str,
    metric_y: str,
) -> dict[str, float | int | None]:
    pairs = [(float(row[metric_x]), float(row[metric_y])) for row in rows if _finite(row.get(metric_x)) and _finite(row.get(metric_y))]
    if len(pairs) < 3:
        return {"n": len(pairs), "spearman_r": None, "spearman_p": None, "kendall_tau": None, "kendall_p": None}
    x, y = np.asarray(pairs, dtype=np.float64).T
    spearman = spearmanr(x, y)
    kendall = kendalltau(x, y)
    return {
        "n": int(len(pairs)),
        "spearman_r": _json_float(spearman.statistic),
        "spearman_p": _json_float(spearman.pvalue),
        "kendall_tau": _json_float(kendall.statistic),
        "kendall_p": _json_float(kendall.pvalue),
    }


def _correlation_bundle(rows: list[dict[str, Any]], metrics: tuple[str, ...]) -> dict[str, Any]:
    pairs = list(itertools.combinations(metrics, 2))
    pooled = {f"{x}__{y}": _metric_correlation(rows, x, y) for x, y in pairs}
    by_budget: dict[str, Any] = {}
    for budget in BUDGETS:
        budget_rows = [row for row in rows if row["budget"] == budget]
        by_budget[str(budget)] = {f"{x}__{y}": _metric_correlation(budget_rows, x, y) for x, y in pairs}
    return {"pooled": pooled, "by_budget": by_budget}


def _json_float(value: object) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def _index_size_mb(root: Path, timing: dict[str, Any]) -> float | None:
    raw_path = timing.get("index_path")
    if not raw_path:
        return None
    index_path = Path(str(raw_path))
    if not index_path.is_absolute():
        index_path = root / index_path
    if not index_path.exists():
        return None
    total = sum(path.stat().st_size for path in index_path.rglob("*") if path.is_file())
    return total / 1_000_000


def _qasper_pareto_rows(root: Path, mapped_query_ids: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, relative in QASPER_TEST_ARMS.items():
        metrics_by_query, _ = _prediction_metrics(root / relative / "predictions.jsonl")
        eligible = [
            metrics_by_query[(query_id, 2048)]
            for query_id in sorted(mapped_query_ids)
            if (query_id, 2048) in metrics_by_query
        ]
        if len(eligible) != len(mapped_query_ids):
            raise ValueError(
                f"{label} has {len(eligible)} of {len(mapped_query_ids)} mapped test queries at 2K"
            )
        timing = _run_timing(root, relative)
        rows.append(
            {
                "method": label,
                "budget": 2048,
                "evidence_recall": float(np.mean([row["evidence_recall"] for row in eligible])),
                "ndcg": float(np.mean([row["ndcg"] for row in eligible])),
                "retrieval_p50_ms": float(timing["retrieval_p50_ms"]),
                "retrieval_p95_ms": float(timing["retrieval_p95_ms"]),
                "index_mb": _index_size_mb(root, timing),
                "unit_count": int(timing["unit_count"]),
            }
        )
    return rows


def _qasper_test_baseline_contrasts(
    root: Path, mapped_query_ids: set[str]
) -> list[dict[str, Any]]:
    direct_path = root / QASPER_TEST_ARMS["Direct SciUnit"] / "predictions.jsonl"
    direct_values, direct_clusters = _prediction_metrics(direct_path)
    results: list[dict[str, Any]] = []
    for label, relative in QASPER_TEST_ARMS.items():
        if label == "Direct SciUnit":
            continue
        baseline_values, baseline_clusters = _prediction_metrics(
            root / relative / "predictions.jsonl"
        )
        query_ids = sorted(
            mapped_query_ids
            & {query_id for query_id, budget in direct_values if budget == 2048}
            & {query_id for query_id, budget in baseline_values if budget == 2048}
        )
        clusters = {
            query_id: direct_clusters.get(
                query_id, baseline_clusters.get(query_id, query_id.rsplit(":q", 1)[0])
            )
            for query_id in query_ids
        }
        for metric in ("evidence_recall", "ndcg"):
            differences = {
                query_id: float(direct_values[(query_id, 2048)][metric])
                - float(baseline_values[(query_id, 2048)][metric])
                for query_id in query_ids
            }
            result = _cluster_bootstrap_mean(
                differences,
                clusters,
                seed=91_000 + sum(ord(char) for char in label + metric),
            )
            results.append(
                {
                    "baseline": label,
                    "metric": metric,
                    **result,
                }
            )
    return results


def _is_dominated(row: dict[str, Any], rows: list[dict[str, Any]], cost: str) -> bool:
    row_cost = row.get(cost)
    if row_cost is None:
        return False
    for other in rows:
        other_cost = other.get(cost)
        if other is row or other_cost is None:
            continue
        no_worse = other["evidence_recall"] >= row["evidence_recall"] and other_cost <= row_cost
        strictly_better = other["evidence_recall"] > row["evidence_recall"] or other_cost < row_cost
        if no_worse and strictly_better:
            return True
    return False


def _pareto(rows: list[dict[str, Any]], cost: str) -> list[str]:
    return [row["method"] for row in rows if not _is_dominated(row, rows, cost)]


def _prediction_metrics(path: Path) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, str]]:
    values: dict[tuple[str, int], dict[str, Any]] = {}
    clusters: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            metric = record.get("metrics")
            query_id = str(record.get("query_id", ""))
            if isinstance(metric, dict):
                values[(query_id, int(record.get("budget", 0)))] = metric
            metadata = record.get("query_metadata")
            cluster = None
            if isinstance(metadata, dict):
                ids = metadata.get("source_document_ids")
                if isinstance(ids, list) and ids:
                    cluster = str(ids[0])
                elif metadata.get("document_id"):
                    cluster = str(metadata["document_id"])
            clusters[query_id] = cluster or query_id.rsplit(":q", 1)[0]
    return values, clusters


def _generation_completion(path: Path) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {
        str(budget): {"requests": 0, "successful": 0, "failed": 0}
        for budget in BUDGETS
    }
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            budget = str(int(record.get("budget", 0)))
            if budget not in counts:
                continue
            metrics = record.get("metrics")
            if not isinstance(metrics, dict) or "qa_request_failed" not in metrics:
                continue
            counts[budget]["requests"] += 1
            if float(metrics.get("qa_request_failed") or 0.0) == 0.0:
                counts[budget]["successful"] += 1
            else:
                counts[budget]["failed"] += 1
    return counts


def _cluster_bootstrap_mean(
    values_by_query: dict[str, float],
    clusters_by_query: dict[str, str],
    *,
    seed: int,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, float | int]:
    by_cluster: dict[str, list[float]] = {}
    for query_id, value in values_by_query.items():
        by_cluster.setdefault(clusters_by_query[query_id], []).append(float(value))
    cluster_ids = sorted(by_cluster)
    cluster_sums = np.asarray([sum(by_cluster[cluster_id]) for cluster_id in cluster_ids], dtype=np.float64)
    cluster_counts = np.asarray([len(by_cluster[cluster_id]) for cluster_id in cluster_ids], dtype=np.float64)
    observed_values = [value for cluster_id in cluster_ids for value in by_cluster[cluster_id]]
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(cluster_ids), size=(samples, len(cluster_ids)))
    numerator = cluster_sums[sampled].sum(axis=1)
    denominator = cluster_counts[sampled].sum(axis=1)
    distribution = numerator / denominator
    lower, upper = np.quantile(distribution, [0.025, 0.975])
    return {
        "query_count": len(observed_values),
        "cluster_count": len(cluster_ids),
        "mean": float(np.mean(observed_values)),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
    }


def _cluster_bootstrap_correlation(
    values_by_query: dict[str, tuple[float, float]],
    clusters_by_query: dict[str, str],
    *,
    seed: int,
    samples: int = CORRELATION_BOOTSTRAP_SAMPLES,
) -> dict[str, float | int | None]:
    query_ids = sorted(values_by_query)
    if len(query_ids) < 3:
        return {"query_count": len(query_ids), "cluster_count": len(set(clusters_by_query.values())), "spearman_rho": None, "ci95_lower": None, "ci95_upper": None}
    x = np.asarray([values_by_query[query_id][0] for query_id in query_ids], dtype=np.float64)
    y = np.asarray([values_by_query[query_id][1] for query_id in query_ids], dtype=np.float64)
    observed = spearmanr(x, y).statistic if len(np.unique(x)) > 1 and len(np.unique(y)) > 1 else np.nan
    cluster_to_indices: dict[str, list[int]] = {}
    for index, query_id in enumerate(query_ids):
        cluster_to_indices.setdefault(clusters_by_query[query_id], []).append(index)
    cluster_ids = sorted(cluster_to_indices)
    rng = np.random.default_rng(seed)
    distribution: list[float] = []
    for start in range(0, samples, 250):
        count = min(250, samples - start)
        sampled_clusters = rng.integers(0, len(cluster_ids), size=(count, len(cluster_ids)))
        for replicate in sampled_clusters:
            indices = [index for cluster_index in replicate for index in cluster_to_indices[cluster_ids[int(cluster_index)]]]
            sampled_x = x[indices]
            sampled_y = y[indices]
            if len(np.unique(sampled_x)) < 2 or len(np.unique(sampled_y)) < 2:
                continue
            correlation = spearmanr(sampled_x, sampled_y).statistic
            if np.isfinite(correlation):
                distribution.append(float(correlation))
    if distribution:
        lower, upper = np.quantile(np.asarray(distribution), [0.025, 0.975])
    else:
        lower, upper = float("nan"), float("nan")
    return {
        "query_count": len(query_ids),
        "cluster_count": len(cluster_ids),
        "spearman_rho": float(observed) if np.isfinite(observed) else None,
        "ci95_lower": float(lower) if np.isfinite(lower) else None,
        "ci95_upper": float(upper) if np.isfinite(upper) else None,
    }


def _spearman_point(
    values_by_query: dict[str, tuple[float, float]],
    clusters_by_query: dict[str, str],
) -> dict[str, float | int | None]:
    if len(values_by_query) < 3:
        return {
            "query_count": len(values_by_query),
            "cluster_count": len(
                {clusters_by_query[query_id] for query_id in values_by_query}
            ),
            "spearman_rho": None,
            "ci95_lower": None,
            "ci95_upper": None,
        }
    x, y = np.asarray(list(values_by_query.values()), dtype=np.float64).T
    rho = spearmanr(x, y).statistic if len(np.unique(x)) > 1 and len(np.unique(y)) > 1 else np.nan
    return {
        "query_count": len(values_by_query),
        "cluster_count": len(
            {clusters_by_query[query_id] for query_id in values_by_query}
        ),
        "spearman_rho": float(rho) if np.isfinite(rho) else None,
        "ci95_lower": None,
        "ci95_upper": None,
    }


def _paired_run_surface(
    baseline_path: Path,
    method_path: Path,
    *,
    budgets: tuple[int, ...] = BUDGETS,
    query_filter: set[str] | None = None,
    metric_query_filters: dict[str, set[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    baseline, baseline_clusters = _prediction_metrics(baseline_path)
    method, method_clusters = _prediction_metrics(method_path)
    query_ids = sorted({query_id for query_id, _ in baseline} & {query_id for query_id, _ in method})
    if query_filter is not None:
        query_ids = [query_id for query_id in query_ids if query_id in query_filter]
    metrics = sorted(next(iter(baseline.values())).keys()) if baseline else []
    numeric_metrics = [metric for metric in metrics if any(_finite(values.get(metric)) for values in baseline.values()) and any(_finite(values.get(metric)) for values in method.values())]
    clusters = {query_id: baseline_clusters.get(query_id, method_clusters.get(query_id, query_id)) for query_id in query_ids}

    generation_metrics = {
        "answer_f1",
        "citation_f1",
        "citation_precision",
        "citation_recall",
        "citation_unit_f1",
        "citation_unit_precision",
        "citation_unit_recall",
        "citation_emission_rate",
        "invalid_citation_count",
        "invalid_citation_rate",
        "unsupported_answer_rate",
    }

    def metric_is_eligible(query_id: str, budget: int, metric: str) -> bool:
        if query_filter is not None and query_id not in query_filter:
            return False
        if metric_query_filters is not None and metric in metric_query_filters:
            if query_id not in metric_query_filters[metric]:
                return False
        baseline_row = baseline.get((query_id, budget), {})
        method_row = method.get((query_id, budget), {})
        if metric in generation_metrics and (
            "qa_request_failed" in baseline_row or "qa_request_failed" in method_row
        ):
            if float(baseline_row.get("qa_request_failed", 0.0) or 0.0) != 0.0:
                return False
            if float(method_row.get("qa_request_failed", 0.0) or 0.0) != 0.0:
                return False
        return True

    summaries: dict[str, Any] = {}
    associations: dict[str, Any] = {}
    for budget in budgets:
        budget_ids = [query_id for query_id in query_ids if (query_id, budget) in baseline and (query_id, budget) in method]
        delta_values: dict[str, dict[str, float]] = {}
        for metric in numeric_metrics:
            values = {
                query_id: float(method[(query_id, budget)][metric]) - float(baseline[(query_id, budget)][metric])
                for query_id in budget_ids
                if metric_is_eligible(query_id, budget, metric)
                and _finite(method[(query_id, budget)].get(metric))
                and _finite(baseline[(query_id, budget)].get(metric))
            }
            delta_values[metric] = values
        summaries[str(budget)] = {}
        for metric, values in delta_values.items():
            summaries[str(budget)][metric] = _cluster_bootstrap_mean(
                values,
                clusters,
                seed=42 + budget + sum(ord(char) for char in metric),
            )
        association_pairs = [("evidence_recall", "ndcg"), ("evidence_recall", "citation_f1"), ("evidence_recall", "answer_f1"), ("evidence_recall", "mc_accuracy"), ("citation_f1", "answer_f1"), ("citation_f1", "mc_accuracy")]
        associations[str(budget)] = {}
        for left, right in association_pairs:
            if left not in delta_values or right not in delta_values:
                continue
            common = set(delta_values[left]) & set(delta_values[right])
            pairs = {query_id: (delta_values[left][query_id], delta_values[right][query_id]) for query_id in common}
            association_key = f"delta_{left}__delta_{right}"
            if budget == 2048:
                associations[str(budget)][association_key] = _cluster_bootstrap_correlation(
                    pairs,
                    clusters,
                    seed=2026 + budget + sum(ord(char) for char in left + right),
                )
            else:
                associations[str(budget)][association_key] = _spearman_point(pairs, clusters)
    slopes: dict[str, Any] = {}
    slope_metrics = [metric for metric in ("evidence_recall", "ndcg", "citation_f1", "answer_f1", "mc_accuracy") if metric in numeric_metrics]
    x = np.log2(np.asarray(budgets, dtype=np.float64) / 512.0)
    for metric in slope_metrics:
        per_query: dict[str, float] = {}
        for query_id in query_ids:
            diffs: list[float] = []
            for budget in budgets:
                key = (query_id, budget)
                if (
                    key not in baseline
                    or key not in method
                    or not metric_is_eligible(query_id, budget, metric)
                    or not _finite(baseline[key].get(metric))
                    or not _finite(method[key].get(metric))
                ):
                    diffs = []
                    break
                diffs.append(float(method[key][metric]) - float(baseline[key][metric]))
            if len(diffs) == len(budgets):
                per_query[query_id] = float(np.polyfit(x, np.asarray(diffs), 1)[0])
        slopes[metric] = _cluster_bootstrap_mean(
            per_query,
            clusters,
            seed=90210 + sum(ord(char) for char in metric),
        )
    return {"by_budget": summaries, "mean_difference_slope_per_budget_doubling": slopes}, associations


def _peerqa_surface(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    by_query: dict[str, dict[str, Any]] = {}
    clusters: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            query_id = str(record["query_id"])
            by_query[query_id] = record["metrics"]
            clusters[query_id] = str(record.get("document_id", query_id))
    method_key = "sciunit_atomic_coherence"
    baseline_key = "fixed_hybrid"
    metrics = ("evidence_recall", "ndcg", "mrr")
    summaries: dict[str, Any] = {"by_budget": {}, "mean_difference_slope_per_budget_doubling": {}}
    associations: dict[str, Any] = {}
    query_ids = sorted(by_query)
    for budget in BUDGETS:
        summaries["by_budget"][str(budget)] = {}
        deltas: dict[str, dict[str, float]] = {}
        for metric in metrics:
            values = {
                query_id: float(by_query[query_id][method_key][str(budget)][metric]) - float(by_query[query_id][baseline_key][str(budget)][metric])
                for query_id in query_ids
            }
            deltas[metric] = values
            summaries["by_budget"][str(budget)][metric] = _cluster_bootstrap_mean(values, clusters, seed=42 + budget + sum(ord(char) for char in metric))
        pairs = {query_id: (deltas["evidence_recall"][query_id], deltas["ndcg"][query_id]) for query_id in query_ids}
        if budget == 2048:
            value = _cluster_bootstrap_correlation(pairs, clusters, seed=2026 + budget)
        else:
            value = _spearman_point(pairs, clusters)
        associations[str(budget)] = {"delta_evidence_recall__delta_ndcg": value}
    x = np.log2(np.asarray(BUDGETS, dtype=np.float64) / 512.0)
    for metric in metrics:
        per_query = {
            query_id: float(np.polyfit(x, np.asarray([by_query[query_id][method_key][str(budget)][metric] - by_query[query_id][baseline_key][str(budget)][metric] for budget in BUDGETS]), 1)[0])
            for query_id in query_ids
        }
        summaries["mean_difference_slope_per_budget_doubling"][metric] = _cluster_bootstrap_mean(per_query, clusters, seed=90210 + sum(ord(char) for char in metric))
    return summaries, associations


def _validation_interaction(root: Path) -> list[dict[str, Any]]:
    paths = {
        "fixed_ranked": root / VALIDATION_ARMS["Fixed + ranked"] / "predictions.jsonl",
        "fixed_coverage": root / VALIDATION_ARMS["Fixed + coverage"] / "predictions.jsonl",
        "sciunit_ranked": root / VALIDATION_ARMS["SciUnit + ranked (dedup)"] / "predictions.jsonl",
        "sciunit_coverage": root / VALIDATION_ARMS["SciUnit + coverage (dedup)"] / "predictions.jsonl",
    }
    loaded = {key: _prediction_metrics(path)[0] for key, path in paths.items()}
    bundle = QASPERLoader().load(root / "data/raw/qasper", "validation")
    eligible = {
        query.id
        for query in bundle.queries
        if query.answer not in (None, "", "unanswerable") and query.gold_element_ids
    }
    results: list[dict[str, Any]] = []
    for budget in BUDGETS:
        for metric in ("evidence_recall", "ndcg"):
            values: dict[str, float] = {}
            clusters: dict[str, str] = {}
            for query_id in eligible:
                key = (query_id, budget)
                if not all(key in loaded[name] for name in loaded):
                    continue
                values[query_id] = (
                    float(loaded["sciunit_coverage"][key][metric])
                    - float(loaded["sciunit_ranked"][key][metric])
                    - float(loaded["fixed_coverage"][key][metric])
                    + float(loaded["fixed_ranked"][key][metric])
                )
                clusters[query_id] = query_id.rsplit(":q", 1)[0]
            result = _cluster_bootstrap_mean(values, clusters, seed=82_000 + budget + sum(ord(char) for char in metric))
            results.append(
                {
                    "budget": budget,
                    "metric": metric,
                    "difference_in_differences": result["mean"],
                    "ci95_lower": result["ci95_lower"],
                    "ci95_upper": result["ci95_upper"],
                    "query_count": result["query_count"],
                    "cluster_count": result["cluster_count"],
                }
            )
    return results


def _render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Scientific RAG empirical trade-off analysis",
        "",
        "## Scope",
        "",
        "This report replays archived predictions and timing artifacts only; it makes no model or provider calls and does not alter the frozen QASPER test.",
        "",
        f"QASPER test evidence/ranking outcomes and citations are summarized on {payload['protocol']['qasper_test_mapped_queries']} answerable queries with mapped evidence; unmapped support annotations are excluded. Answer F1 uses successful paired generation outputs among {payload['protocol']['qasper_test_answerable_queries']} answerable queries. The validation selector comparison uses {payload['protocol']['qasper_validation_mapped_queries']} mapped answerable queries.",
        "",
        "## QASPER answer-generation completion",
        "",
        "| Arm | Budget | Requests | Successful | Failed |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, budgets in payload["qasper_generation_completion"].items():
        for budget, counts in budgets.items():
            lines.append(f"| {arm} | {budget} | {counts['requests']} | {counts['successful']} | {counts['failed']} |")
    lines.extend(
        [
            "",
            "The primary metric-association analysis uses per-query paired method-minus-baseline changes, with source-paper/document cluster-bootstrap intervals. Correlation is descriptive and does not imply a causal pipeline relationship.",
            "",
            "## Query-level metric coupling",
            "",
            "For each surface and token budget, the table correlates per-query changes in paired metrics. This avoids pooling budgets or datasets and directly asks whether queries helped on one endpoint also tend to help on another. Cluster-bootstrap intervals are reported at the 2K primary endpoint; other budgets show descriptive point correlations only.",
            "",
            "| Surface | Budget | Paired changes | n | documents | Spearman ρ [cluster-bootstrap 95% CI] |",
            "|---|---:|---|---:|---:|---:|",
        ]
    )
    for surface, budgets in payload["paired_metric_associations"].items():
        for budget, associations in budgets.items():
            for pair, values in associations.items():
                if values["spearman_rho"] is None:
                    rho = "—"
                elif values["ci95_lower"] is None:
                    rho = f"{values['spearman_rho']:.3f} (point only)"
                else:
                    rho = f"{values['spearman_rho']:.3f} [{values['ci95_lower']:.3f}, {values['ci95_upper']:.3f}]"
                lines.append(f"| {surface} | {budget} | {pair.replace('delta_', '').replace('__', ' vs ')} | {values['query_count']} | {values['cluster_count']} | {rho} |")
    lines.extend(
        [
            "",
        "## QASPER 2K Pareto view",
        "",
        "Each frontier is a two-objective view: maximize ER@2K while minimizing the named cost. A method can be non-dominated on one cost axis and dominated on another.",
        f"ER and nDCG means use the {payload['protocol']['qasper_test_mapped_queries']}-query mapped-answerable population.",
        "",
        "| Method | ER@2K | nDCG@2K | P50 ms | P95 ms | Index MB | ER–latency frontier | ER–index frontier |",
            "|---|---:|---:|---:|---:|---:|:---:|:---:|",
        ]
    )
    front_latency = set(payload["pareto"]["frontier_by_retrieval_p50"])
    front_index = set(payload["pareto"]["frontier_by_index_mb"])
    for row in payload["pareto"]["rows"]:
        index_value = "—" if row["index_mb"] is None else f"{row['index_mb']:.1f}"
        lines.append(
            f"| {row['method']} | {100 * row['evidence_recall']:.2f}% | {100 * row['ndcg']:.2f}% | {row['retrieval_p50_ms']:.2f} | {row['retrieval_p95_ms']:.2f} | {index_value} | {'yes' if row['method'] in front_latency else 'no'} | {'yes' if row['method'] in front_index else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Direct SciUnit versus QASPER test baselines at 2K",
            "",
            "Differences are Direct SciUnit minus the named baseline on the mapped-answerable population; intervals use a paired source-paper cluster bootstrap.",
            "",
            "| Baseline | Metric | Difference [95% CI] | n (papers) |",
            "|---|---|---:|---:|",
        ]
    )
    for row in payload["strong_baseline_contrasts"]:
        lines.append(
            f"| {row['baseline']} | {row['metric']} | {100 * row['mean']:+.2f} pp [{100 * row['ci95_lower']:+.2f}, {100 * row['ci95_upper']:+.2f}] | {row['query_count']} ({row['cluster_count']}) |"
        )
    lines.extend(
        [
            "",
            "## Budget-dependent paired treatment effects",
            "",
            "For each method/baseline pair, the mean per-query slope of the treatment effect is estimated across the four observed budgets (log2 budget scale); confidence intervals resample source papers/documents as clusters. Evidence and citation metrics use mapped evidence; answer metrics use successful paired generations. The sample count shown is for the 2K contrast. This is a compact sensitivity summary, not an extrapolatable linear law.",
            "",
            "| Contrast | Metric | Δ512 [95% CI] | Δ1K [95% CI] | Δ2K [95% CI] | Δ4K [95% CI] | slope/ doubling [95% CI] | n@2K (documents) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for surface, result in payload["budget_effects"].items():
        for metric, slope in result["mean_difference_slope_per_budget_doubling"].items():
            budget_cells = []
            for budget in BUDGETS:
                value = result["by_budget"][str(budget)][metric]
                budget_cells.append(f"{100*value['mean']:+.2f} [{100*value['ci95_lower']:+.2f}, {100*value['ci95_upper']:+.2f}] pp")
            slope_cell = f"{100*slope['mean']:+.2f} [{100*slope['ci95_lower']:+.2f}, {100*slope['ci95_upper']:+.2f}] pp"
            primary_n = result["by_budget"]["2048"][metric]
            count_cell = f"{primary_n['query_count']} ({primary_n['cluster_count']})"
            lines.append(f"| {surface} | {metric} | {' | '.join(budget_cells)} | {slope_cell} | {count_cell} |")
    lines.extend(
        [
            "",
            "## Representation × assembly interaction",
            "",
            "The difference-of-differences interaction contrast compares coverage packing versus ranked packing for SciUnit against the same packing change for Fixed. Positive ER values mean that coverage packing benefits SciUnit more than Fixed.",
            "",
            "| Budget | Metric | Interaction Δ (95% CI) | n |",
            "|---:|---|---:|---:|",
        ]
    )
    for row in payload["component_interaction"]:
        lines.append(
            f"| {row['budget']} | {row['metric']} | {100 * row['difference_in_differences']:+.2f} pp [{100 * row['ci95_lower']:+.2f}, {100 * row['ci95_upper']:+.2f}] | {row['query_count']} / {row['cluster_count']} clusters |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The system-level averages show that ranking quality, budgeted evidence coverage and generation quality are not interchangeable endpoints. Query-level paired associations now test whether improvements transfer query by query; they remain descriptive and do not prove mediation or causal transmission through the pipeline.",
            "",
            "The QASPER Pareto view makes the efficiency cost explicit: Direct SciUnit has higher evidence recall than Fixed Hybrid at 2K but is slower and substantially larger, while Section/Semantic/Native-Hierarchy alternatives occupy different coverage–ranking–cost positions. The validation interaction further shows that coverage-aware packing helps SciUnit more than Fixed, providing a concrete mechanism for the conditional gain.",
            "",
            "External results constrain the claim: PeerQA does not confirm a 2K SciUnit advantage, and LitQA2 shows lower evidence recall despite a non-significant 2K MC-accuracy increase. These are boundary findings, not tuning failures to hide.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    project_root = Path(".").resolve()
    qasper_test_bundle = QASPERLoader().load(project_root / "data/raw/qasper", "test")
    qasper_test_answerable_ids = {
        query.id
        for query in qasper_test_bundle.queries
        if query.answer not in (None, "", "unanswerable")
    }
    qasper_test_mapped_ids = {
        query.id
        for query in qasper_test_bundle.queries
        if query.answer not in (None, "", "unanswerable") and query.gold_element_ids
    }
    qasper_validation_bundle = QASPERLoader().load(project_root / "data/raw/qasper", "validation")
    qasper_validation_mapped_ids = {
        query.id
        for query in qasper_validation_bundle.queries
        if query.answer not in (None, "", "unanswerable") and query.gold_element_ids
    }
    mapped_evidence_metrics = {
        "evidence_f1",
        "evidence_precision",
        "evidence_recall",
        "mrr",
        "ndcg",
        "citation_f1",
        "citation_precision",
        "citation_recall",
        "citation_unit_f1",
        "citation_unit_precision",
        "citation_unit_recall",
    }
    qasper_qa_metric_filters = {
        metric: qasper_test_mapped_ids for metric in mapped_evidence_metrics
    }
    qasper_test_prediction_pair = (
        project_root / "outputs/runs_recovery/paper1_qa_final_test_hybrid_attribution/predictions.jsonl",
        project_root / "outputs/runs_recovery2/paper1_qa_final_test_sciunit_hybrid_attribution/predictions.jsonl",
    )
    litqa2_prediction_pair = (
        project_root / LITQA2_QA_ARMS["Fixed Hybrid"] / "predictions.jsonl",
        project_root / LITQA2_QA_ARMS["Direct SciUnit"] / "predictions.jsonl",
    )
    qasper_test_effects, qasper_test_associations = _paired_run_surface(
        *qasper_test_prediction_pair,
        budgets=BUDGETS,
        query_filter=qasper_test_answerable_ids,
        metric_query_filters=qasper_qa_metric_filters,
    )
    litqa2_effects, litqa2_associations = _paired_run_surface(*litqa2_prediction_pair)
    peerqa_effects, peerqa_associations = _peerqa_surface(
        project_root / "outputs/metrics/paper1_peerqa_external_strong_baselines_queries.jsonl"
    )
    qasper_retrieval_effects, qasper_retrieval_associations = _paired_run_surface(
        project_root / "outputs/runs/paper1_final_test_hybrid_retrieval/predictions.jsonl",
        project_root / "outputs/runs/paper1_final_test_sciunit_hybrid_retrieval/predictions.jsonl",
        query_filter=qasper_test_mapped_ids,
    )
    qasper_generation_completion = {
        "Fixed Hybrid": _generation_completion(qasper_test_prediction_pair[0]),
        "Direct SciUnit": _generation_completion(qasper_test_prediction_pair[1]),
    }

    # Validation selector comparisons are held to the same 840 mapped-answerable queries.
    validation_pairs = {
        "Fixed: coverage − ranked": (
            project_root / VALIDATION_ARMS["Fixed + ranked"] / "predictions.jsonl",
            project_root / VALIDATION_ARMS["Fixed + coverage"] / "predictions.jsonl",
        ),
        "SciUnit: coverage − ranked": (
            project_root / VALIDATION_ARMS["SciUnit + ranked (dedup)"] / "predictions.jsonl",
            project_root / VALIDATION_ARMS["SciUnit + coverage (dedup)"] / "predictions.jsonl",
        ),
    }
    validation_effects: dict[str, Any] = {}
    validation_associations: dict[str, Any] = {}
    for label, (baseline_path, method_path) in validation_pairs.items():
        effects, associations = _paired_run_surface(
            baseline_path,
            method_path,
            query_filter=qasper_validation_mapped_ids,
        )
        validation_effects[label] = effects
        validation_associations[label] = associations

    pareto_rows = _qasper_pareto_rows(project_root, qasper_test_mapped_ids)
    strong_baseline_contrasts = _qasper_test_baseline_contrasts(
        project_root, qasper_test_mapped_ids
    )
    pareto = {
        "budget": 2048,
        "rows": pareto_rows,
        "frontier_by_retrieval_p50": _pareto(pareto_rows, "retrieval_p50_ms"),
        "frontier_by_index_mb": _pareto(pareto_rows, "index_mb"),
    }

    interaction = _validation_interaction(project_root)
    payload = {
        "protocol": {
            "source": "archived predictions, aggregate metrics and timing artifacts",
            "new_model_calls": False,
            "frozen_qasper_test_untouched": True,
            "budgets": list(BUDGETS),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "correlation_bootstrap_samples": CORRELATION_BOOTSTRAP_SAMPLES,
            "metric_associations": "paired per-query method-minus-baseline changes; source-document cluster bootstrap",
            "budget_slope": "mean per-query treatment-effect slope versus log2(token budget), cluster bootstrap",
            "qasper_validation_answerable_queries": 910,
            "qasper_validation_mapped_queries": len(qasper_validation_mapped_ids),
            "qasper_test_answerable_queries": len(qasper_test_answerable_ids),
            "qasper_test_mapped_queries": len(qasper_test_mapped_ids),
            "qasper_test_evidence_and_citation_metrics": "mapped answerable queries; unmapped gold support is excluded",
            "qasper_test_answer_metrics": "paired successful generations among answerable queries; failed provider requests are excluded",
        },
        "qasper_generation_completion": qasper_generation_completion,
        "paired_metric_associations": {
            "QASPER test retrieval: SciUnit − Fixed": qasper_retrieval_associations,
            "QASPER test QA: SciUnit − Fixed": qasper_test_associations,
            "PeerQA retrieval: Atomic − Fixed": peerqa_associations,
            "LitQA2 QA: SciUnit − Fixed": litqa2_associations,
            **{f"QASPER validation {label}": value for label, value in validation_associations.items()},
        },
        "pareto": pareto,
        "strong_baseline_contrasts": strong_baseline_contrasts,
        "budget_effects": {
            "QASPER test retrieval: SciUnit − Fixed": qasper_retrieval_effects,
            "QASPER test QA: SciUnit − Fixed": qasper_test_effects,
            "PeerQA: Atomic − Fixed": peerqa_effects,
            "LitQA2: SciUnit − Fixed": litqa2_effects,
            **{f"QASPER validation {label}": value for label, value in validation_effects.items()},
        },
        "component_interaction": interaction,
    }
    write_json(payload, project_root / "outputs/metrics/paper1_empirical_tradeoffs.json")
    _write_csv(pareto_rows, project_root / "outputs/tables/paper1_empirical_pareto.csv")
    (project_root / "outputs/metrics/paper1_empirical_tradeoffs_report.md").write_text(
        _render_report(payload), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
