"""Run frozen SciUnit and strong retrieval baselines on independent PeerQA.

This is a retrieval-only external confirmation.  It never tunes on PeerQA and
does not claim that the two architecture adaptations are official KG2RAG or
HiChunk end-to-end reproductions.
"""

from __future__ import annotations

import gc
import json
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np

from scirag.datasets import PeerQALoader
from scirag.evaluation import aggregate_query_metrics, evaluate_query
from scirag.experiments.registry import make_embedder, make_unitizer
from scirag.experiments.tracker import RunTracker
from scirag.indexing import BM25Index, DenseIndex
from scirag.relations import EvidenceGraph, build_relations
from scirag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    DiversityTokenBudgetPacker,
    HierarchicalAutoMergePacker,
    HybridRetriever,
    KG2RAGStyleExpander,
    SciUnitCoherencePacker,
    SciUnitElementExpander,
    TokenBudgetPacker,
)
from scirag.schemas import EvidenceUnit, Query, Relation, RelationType, RetrievalResult
from scirag.unitization import ElementUnitizer
from scirag.utils import load_config, write_json, write_jsonl

ARMS = (
    "fixed_hybrid",
    "element_hybrid_top50",
    "element_hybrid_top200",
    "hierarchical_auto_merge",
    "kg2rag_style_k10",
    "kg2rag_style_k50",
    "direct_sciunit",
    "sciunit_atomic_coherence",
)
TREATMENT = "sciunit_atomic_coherence"
STRONG_BASELINES = (
    "hierarchical_auto_merge",
    "kg2rag_style_k10",
    "kg2rag_style_k50",
)
METRICS = ("evidence_recall", "evidence_precision", "mrr", "ndcg")


def _build_units(
    documents: list[Any],
    unitizer: Any,
    relations_by_document: dict[str, list[Relation]],
) -> list[EvidenceUnit]:
    units: list[EvidenceUnit] = []
    for document in documents:
        units.extend(
            unitizer.build(
                document,
                EvidenceGraph(relations_by_document.get(document.id, [])),
            )
        )
    return units


def _build_relations(
    documents: list[Any],
    config: dict[str, Any],
) -> tuple[dict[str, list[Relation]], list[Relation]]:
    relation_config = config["unitization"]["sciunit"].get("relations", {})
    by_document: dict[str, list[Relation]] = {}
    all_relations: list[Relation] = []
    for document in documents:
        relations = build_relations(
            document,
            structural=bool(relation_config.get("structural", True)),
            cross_reference=bool(relation_config.get("cross_reference", True)),
            scientific_semantic=bool(relation_config.get("scientific_semantic", True)),
        )
        by_document[document.id] = relations
        all_relations.extend(relations)
    return by_document, all_relations


def _retrieve_all(
    units: list[EvidenceUnit],
    queries: list[Query],
    query_vectors: np.ndarray,
    embedder: Any,
    *,
    top_k: int,
    rrf_k: int,
    index_root: Path,
) -> tuple[dict[str, list[RetrievalResult]], dict[str, float]]:
    started = time.perf_counter()
    dense = DenseIndex(embedder, metadata={"external_confirmation": "peerqa"})
    sparse = BM25Index(metadata={"external_confirmation": "peerqa"})
    dense.build(units)
    sparse.build(units)
    indexing_seconds = time.perf_counter() - started
    index_root.mkdir(parents=True, exist_ok=True)
    dense.save(index_root / "dense")
    sparse.save(index_root / "bm25")
    retriever = HybridRetriever(
        DenseRetriever(dense),
        BM25Retriever(sparse),
        k=rrf_k,
    )
    retrieval_started = time.perf_counter()
    rankings = {
        query.id: retriever.retrieve_dense_vector(query, vector, top_k)
        for query, vector in zip(queries, query_vectors, strict=True)
    }
    retrieval_seconds = time.perf_counter() - retrieval_started
    return rankings, {
        "unit_count": float(len(units)),
        "indexing_seconds": indexing_seconds,
        "retrieval_seconds": retrieval_seconds,
    }


def _relation_types(values: list[str]) -> tuple[RelationType, ...]:
    return tuple(RelationType(value) for value in values)


def _candidate_metrics(
    query: Query,
    ranked: list[RetrievalResult],
) -> dict[str, float | int]:
    gold = set(query.gold_element_ids)
    covered = {
        element_id for result in ranked for element_id in result.element_ids
    }
    hits = len(gold & covered)
    return {
        "evidence_recall": hits / len(gold) if gold else 0.0,
        "evidence_precision": hits / len(covered) if covered else 0.0,
        "candidate_units": len(ranked),
        "covered_elements": len(covered),
    }


def _evaluate_query_arms(
    query: Query,
    *,
    fixed: list[RetrievalResult],
    element: list[RetrievalResult],
    direct_sciunit: list[RetrievalResult],
    kg10: list[RetrievalResult],
    kg50: list[RetrievalResult],
    atomic: list[RetrievalResult],
    elements: dict[str, Any],
    budgets: tuple[int, ...],
) -> dict[str, dict[str, dict[str, Any]]]:
    rows: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in ARMS}
    for budget in budgets:
        def coverage(current_budget: int = budget) -> DiversityTokenBudgetPacker:
            return DiversityTokenBudgetPacker(
                current_budget, relevance_weight=0.75, rank_constant=60
            )
        rows["fixed_hybrid"][str(budget)] = dict(
            evaluate_query(query, fixed, budget, coverage())
        )
        rows["element_hybrid_top50"][str(budget)] = dict(
            evaluate_query(query, element[:50], budget, coverage())
        )
        rows["element_hybrid_top200"][str(budget)] = dict(
            evaluate_query(query, element, budget, coverage())
        )
        rows["hierarchical_auto_merge"][str(budget)] = dict(
            evaluate_query(
                query,
                element,
                budget,
                HierarchicalAutoMergePacker(budget, elements),
            )
        )
        rows["kg2rag_style_k10"][str(budget)] = dict(
            evaluate_query(query, kg10, budget, TokenBudgetPacker(budget))
        )
        rows["kg2rag_style_k50"][str(budget)] = dict(
            evaluate_query(query, kg50, budget, TokenBudgetPacker(budget))
        )
        rows["direct_sciunit"][str(budget)] = dict(
            evaluate_query(query, direct_sciunit, budget, coverage())
        )
        rows["sciunit_atomic_coherence"][str(budget)] = dict(
            evaluate_query(
                query,
                atomic,
                budget,
                SciUnitCoherencePacker(budget, coherence_weight=0.05),
            )
        )
    return rows


def _aggregate(
    query_rows: dict[str, dict[str, dict[str, dict[str, Any]]]],
    budgets: tuple[int, ...],
) -> dict[str, Any]:
    return {
        str(budget): {
            arm: aggregate_query_metrics(
                [rows[arm][str(budget)] for rows in query_rows.values()]
            )
            for arm in ARMS
        }
        for budget in budgets
    }


def _cluster_bootstrap(
    query_rows: dict[str, dict[str, dict[str, dict[str, Any]]]],
    queries: dict[str, Query],
    *,
    treatment: str,
    control: str,
    budget: int,
    metric: str,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    by_cluster: dict[str, list[float]] = {}
    differences: list[float] = []
    for query_id in sorted(query_rows):
        difference = float(query_rows[query_id][treatment][str(budget)][metric]) - float(
            query_rows[query_id][control][str(budget)][metric]
        )
        differences.append(difference)
        by_cluster.setdefault(queries[query_id].document_id, []).append(difference)
    clusters = sorted(by_cluster)
    cluster_sums = np.asarray(
        [sum(by_cluster[cluster]) for cluster in clusters], dtype=np.float64
    )
    cluster_counts = np.asarray(
        [len(by_cluster[cluster]) for cluster in clusters], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(clusters), size=(samples, len(clusters)))
    means = cluster_sums[sampled].sum(axis=1) / cluster_counts[sampled].sum(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    p_value = min(
        1.0,
        2
        * min(
            float(np.mean(means <= 0.0)),
            float(np.mean(means >= 0.0)),
        ),
    )
    wins = sum(value > 0 for value in differences)
    losses = sum(value < 0 for value in differences)
    return {
        "mean_difference": float(np.mean(differences)),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "p_value": p_value,
        "wins": wins,
        "ties": len(differences) - wins - losses,
        "losses": losses,
        "queries": len(differences),
        "clusters": len(clusters),
        "resamples": samples,
        "seed": seed,
    }


def _all_comparisons(
    query_rows: dict[str, dict[str, dict[str, dict[str, Any]]]],
    queries: dict[str, Query],
    config: dict[str, Any],
    budgets: tuple[int, ...],
) -> dict[str, Any]:
    evaluation = config["evaluation"]
    samples = int(evaluation["bootstrap_resamples"])
    seed = int(config["experiment"]["seed"])
    controls = tuple(evaluation["comparisons"]["controls"])
    return {
        str(budget): {
            control: {
                metric: _cluster_bootstrap(
                    query_rows,
                    queries,
                    treatment=TREATMENT,
                    control=control,
                    budget=budget,
                    metric=metric,
                    samples=samples,
                    seed=seed + metric_index,
                )
                for metric_index, metric in enumerate(METRICS)
            }
            for control in controls
        }
        for budget in budgets
    }


def _format_percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def _format_effect(row: dict[str, Any]) -> str:
    return (
        f"{100 * float(row['mean_difference']):+.2f} pp "
        f"[{100 * float(row['ci95_lower']):+.2f}, "
        f"{100 * float(row['ci95_upper']):+.2f}]"
    )


def _render_report(result: dict[str, Any]) -> str:
    audit = result["dataset"]["audit"]
    budgets = result["protocol"]["budgets"]
    primary_budget = str(result["protocol"]["primary_budget"])
    lines = [
        "# PeerQA external generalization and strong-baseline comparison",
        "",
        "## Protocol",
        "",
        f"- Independent corpus: PeerQA/MTEB, {audit['documents']} papers, "
        f"{audit['queries']} reviewer questions, {audit['positive_qrels']} human evidence qrels.",
        "- Global retrieval over all 70 papers; no query-document oracle filtering.",
        "- Same Bailian embeddings, BM25, RRF, context token counter, and budgets across arms.",
        "- No parameter was selected on PeerQA; SciUnit parameters were frozen on QASPER.",
        "- This public projection is retrieval-only, so no Answer F1 or citation-generation claim is made.",
        "",
        "## Baseline identity",
        "",
        "- `hierarchical_auto_merge` applies the public HiChunk auto-merge rule to PeerQA's native section hierarchy. It does not use or claim the official 4B HiChunk segmenter.",
        "- `kg2rag_style_k10/k50` reproduce seed retrieval → one-hop graph expansion → ordered packing over the shared deterministic scientific graph. They do not use or claim KG²RAG's official OpenIE graph/reranker.",
        "- These rows are transparent architecture adaptations for a controlled same-corpus comparison.",
        "",
        "## Evidence recall under the same token budgets",
        "",
        "| Method | " + " | ".join(f"ER@{budget}" for budget in budgets) + " |",
        "|---|" + "---:|" * len(budgets),
    ]
    labels = result["protocol"]["arm_labels"]
    for arm in ARMS:
        values = [
            _format_percent(result["metrics_by_budget"][str(budget)][arm]["evidence_recall"])
            for budget in budgets
        ]
        lines.append(f"| {labels[arm]} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            f"## Primary budget: {primary_budget} tokens",
            "",
            "| Method | ER | Evidence precision | MRR | nDCG | Candidate ER |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        metrics = result["metrics_by_budget"][primary_budget][arm]
        candidate = result["candidate_metrics"][arm]
        lines.append(
            f"| {labels[arm]} | {_format_percent(metrics['evidence_recall'])} | "
            f"{_format_percent(metrics['evidence_precision'])} | "
            f"{_format_percent(metrics['mrr'])} | {_format_percent(metrics['ndcg'])} | "
            f"{_format_percent(candidate['evidence_recall'])} |"
        )
    lines.extend(
        [
            "",
            "## Paired source-paper cluster bootstrap at the primary budget",
            "",
            "Effects are SciUnit atomic coherence minus the named control.",
            "",
            "| Control | ΔER (95% CI) | ΔMRR (95% CI) | ΔnDCG (95% CI) |",
            "|---|---:|---:|---:|",
        ]
    )
    for control, metrics in result["paired_comparisons"][primary_budget].items():
        lines.append(
            f"| {labels[control]} | {_format_effect(metrics['evidence_recall'])} | "
            f"{_format_effect(metrics['mrr'])} | {_format_effect(metrics['ndcg'])} |"
        )
    decision = result["decision"]
    lines.extend(
        [
            "",
            "## Frozen decision",
            "",
            f"- External confirmation versus Fixed Hybrid: `{decision['external_confirmation_vs_fixed']}`.",
            f"- Superiority versus the strongest graph/hierarchy adaptation: `{decision['superiority_vs_best_strong_baseline']}`.",
            f"- Strongest adaptation by ER@{primary_budget}: `{decision['best_strong_baseline']}`.",
            f"- Interpretation: {decision['interpretation']}",
            "",
            "The architecture-adaptation caveat is material: these rows test matched architecture adaptations, not exact reproductions of the original KG²RAG or HiChunk systems. In this run neither external confirmation at the primary budget nor superiority over the strongest adaptation was established.",
            "",
        ]
    )
    return "\n".join(lines)


def run_experiment(
    config_path: Path,
    *,
    data_root: Path,
    output_root: Path,
    metric_output: Path,
    query_output: Path,
    report_output: Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    if config.get("dataset", {}).get("name") != "peerqa":
        raise ValueError("external benchmark config must use PeerQA")
    if config.get("experiment", {}).get("stage") != "external-confirmation":
        raise ValueError("external benchmark must be marked external-confirmation")
    tracker = RunTracker(
        output_root,
        str(config["experiment"]["name"]),
        config,
    )
    bundle = PeerQALoader().load(data_root / "peerqa", "test")
    audit = dict(bundle.metadata.get("provenance", {}).get("audit", {}))
    if not audit or audit.get("queries") != len(bundle.queries):
        raise ValueError("PeerQA provenance audit is missing or inconsistent")
    queries = sorted(bundle.queries, key=lambda query: query.id)
    query_map = {query.id: query for query in queries}
    budgets = tuple(int(value) for value in config["evaluation"]["token_budgets"])
    primary_budget = int(config["evaluation"]["primary_budget"])
    if primary_budget not in budgets:
        raise ValueError("primary budget is not listed in token_budgets")

    relation_started = time.perf_counter()
    relations_by_document, relations = _build_relations(bundle.documents, config)
    relation_seconds = time.perf_counter() - relation_started
    element_map = {
        element.id: element
        for document in bundle.documents
        for element in document.elements
    }
    element_units = _build_units(
        bundle.documents,
        ElementUnitizer(),
        relations_by_document,
    )
    fixed_started = time.perf_counter()
    fixed_units = _build_units(
        bundle.documents,
        make_unitizer(config["unitization"]["fixed"]),
        relations_by_document,
    )
    fixed_unitization_seconds = time.perf_counter() - fixed_started
    sciunit_started = time.perf_counter()
    sciunit_units = _build_units(
        bundle.documents,
        make_unitizer(config["unitization"]["sciunit"]),
        relations_by_document,
    )
    sciunit_unitization_seconds = time.perf_counter() - sciunit_started

    embedder = make_embedder(config["embedding"])
    query_started = time.perf_counter()
    query_vectors = np.asarray(embedder.encode_queries([query.text for query in queries]))
    query_embedding_seconds = time.perf_counter() - query_started
    retrieval_config = config["retrieval"]
    rrf_k = int(retrieval_config["rrf_k"])
    fixed_rankings, fixed_timing = _retrieve_all(
        fixed_units,
        queries,
        query_vectors,
        embedder,
        top_k=int(retrieval_config["fixed_top_k"]),
        rrf_k=rrf_k,
        index_root=tracker.path / "indexes" / "fixed",
    )
    del fixed_units
    gc.collect()
    element_rankings, element_timing = _retrieve_all(
        element_units,
        queries,
        query_vectors,
        embedder,
        top_k=int(retrieval_config["element_top_k"]),
        rrf_k=rrf_k,
        index_root=tracker.path / "indexes" / "element",
    )
    direct_rankings, direct_timing = _retrieve_all(
        sciunit_units,
        queries,
        query_vectors,
        embedder,
        top_k=int(retrieval_config["direct_sciunit_top_k"]),
        rrf_k=rrf_k,
        index_root=tracker.path / "indexes" / "sciunit",
    )

    kg10_config = config["methods"]["kg2rag_style_k10"]
    kg50_config = config["methods"]["kg2rag_style_k50"]
    kg10_expander = KG2RAGStyleExpander(
        element_units,
        relations,
        seed_top_k=int(kg10_config["seed_top_k"]),
        max_hops=int(kg10_config["max_hops"]),
        max_candidates=int(kg10_config["max_candidates"]),
        expansion_discount=float(kg10_config["expansion_discount"]),
        min_relation_confidence=float(kg10_config["min_relation_confidence"]),
        excluded_relation_types=_relation_types(kg10_config["excluded_relation_types"]),
    )
    kg50_expander = KG2RAGStyleExpander(
        element_units,
        relations,
        seed_top_k=int(kg50_config["seed_top_k"]),
        max_hops=int(kg50_config["max_hops"]),
        max_candidates=int(kg50_config["max_candidates"]),
        expansion_discount=float(kg50_config["expansion_discount"]),
        min_relation_confidence=float(kg50_config["min_relation_confidence"]),
        excluded_relation_types=_relation_types(kg50_config["excluded_relation_types"]),
    )
    atomic_config = config["methods"]["sciunit_atomic_coherence"]
    atomic_expander = SciUnitElementExpander(
        element_units,
        sciunit_units,
        expansion_discount=float(atomic_config["expansion_discount"]),
        rank_constant=int(atomic_config["rank_constant"]),
        containment_fallback=bool(atomic_config["containment_fallback"]),
    )

    query_rows: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    candidate_rows: dict[str, dict[str, dict[str, float | int]]] = {}
    ranking_audit: list[dict[str, Any]] = []
    evaluation_started = time.perf_counter()
    for query in queries:
        fixed = fixed_rankings[query.id]
        element = element_rankings[query.id]
        direct = direct_rankings[query.id]
        kg10 = kg10_expander.expand(element)
        kg50 = kg50_expander.expand(element)
        atomic = atomic_expander.expand(element)
        arm_rankings = {
            "fixed_hybrid": fixed,
            "element_hybrid_top50": element[:50],
            "element_hybrid_top200": element,
            "hierarchical_auto_merge": element,
            "kg2rag_style_k10": kg10,
            "kg2rag_style_k50": kg50,
            "direct_sciunit": direct,
            "sciunit_atomic_coherence": atomic,
        }
        candidate_rows[query.id] = {
            arm: _candidate_metrics(query, ranking)
            for arm, ranking in arm_rankings.items()
        }
        query_rows[query.id] = _evaluate_query_arms(
            query,
            fixed=fixed,
            element=element,
            direct_sciunit=direct,
            kg10=kg10,
            kg50=kg50,
            atomic=atomic,
            elements=element_map,
            budgets=budgets,
        )
        ranking_audit.append(
            {
                "query_id": query.id,
                "document_id": query.document_id,
                "gold_element_ids": query.gold_element_ids,
                "candidate_metrics": candidate_rows[query.id],
                "metrics": query_rows[query.id],
                "ranking_unit_ids": {
                    arm: [result.unit_id for result in ranking]
                    for arm, ranking in arm_rankings.items()
                },
            }
        )
    evaluation_seconds = time.perf_counter() - evaluation_started

    metrics_by_budget = _aggregate(query_rows, budgets)
    candidate_metrics = {
        arm: aggregate_query_metrics(
            [candidate_rows[query.id][arm] for query in queries]
        )
        for arm in ARMS
    }
    comparisons = _all_comparisons(
        query_rows,
        query_map,
        config,
        budgets,
    )
    primary = str(primary_budget)
    fixed_effect = comparisons[primary]["fixed_hybrid"]["evidence_recall"]
    best_strong = max(
        STRONG_BASELINES,
        key=lambda arm: float(metrics_by_budget[primary][arm]["evidence_recall"]),
    )
    strong_effect = comparisons[primary][best_strong]["evidence_recall"]
    fixed_confirmed = float(fixed_effect["ci95_lower"]) > 0.0
    strong_confirmed = float(strong_effect["ci95_lower"]) > 0.0
    if fixed_confirmed and strong_confirmed:
        interpretation = (
            "The frozen atomic SciUnit assembly generalizes beyond QASPER and "
            "outperforms both Fixed Hybrid and the strongest controlled graph/hierarchy adaptation."
        )
    elif fixed_confirmed:
        interpretation = (
            "External generalization versus Fixed Hybrid is confirmed, but "
            "superiority over the strongest graph/hierarchy adaptation is not confirmed."
        )
    else:
        interpretation = (
            "The pre-specified external confirmation versus Fixed Hybrid fails; "
            "PeerQA must be reported as a negative or inconclusive generalization result."
        )
    arm_labels = {
        "fixed_hybrid": "Fixed-512 Hybrid",
        "element_hybrid_top50": "Element Hybrid (top-50)",
        "element_hybrid_top200": "Element Hybrid (top-200)",
        "hierarchical_auto_merge": "Hierarchy + Auto-Merge adaptation",
        "kg2rag_style_k10": "KG²RAG-style (10 seeds)",
        "kg2rag_style_k50": "KG²RAG-style (50 seeds)",
        "direct_sciunit": "Direct SciUnit Hybrid",
        "sciunit_atomic_coherence": "Element→SciUnit atomic coherence",
    }
    result = {
        "protocol": {
            "status": "frozen_external_confirmation",
            "dataset": "PeerQA/MTEB",
            "split": "test",
            "query_count": len(queries),
            "document_count": len(bundle.documents),
            "budgets": list(budgets),
            "primary_budget": primary_budget,
            "primary_metric": config["evaluation"]["primary_metric"],
            "global_retrieval": True,
            "parameter_tuning_on_peerqa": False,
            "retrieval_only": True,
            "arm_labels": arm_labels,
            "adaptations_are_official_reproductions": False,
        },
        "dataset": {
            "metadata": bundle.metadata,
            "audit": audit,
        },
        "graph": {
            "relation_count": len(relations),
            "non_structural_relation_count": sum(
                relation.relation_type != RelationType.CONTAINS for relation in relations
            ),
            "relations_by_type": {
                relation_type.value: sum(
                    relation.relation_type == relation_type for relation in relations
                )
                for relation_type in RelationType
            },
        },
        "unit_counts": {
            "element": len(element_units),
            "sciunit": len(sciunit_units),
            "fixed": int(fixed_timing["unit_count"]),
        },
        "metrics_by_budget": metrics_by_budget,
        "candidate_metrics": candidate_metrics,
        "paired_comparisons": comparisons,
        "decision": {
            "external_confirmation_vs_fixed": "confirmed" if fixed_confirmed else "not_confirmed",
            "superiority_vs_best_strong_baseline": "confirmed" if strong_confirmed else "not_confirmed",
            "best_strong_baseline": best_strong,
            "fixed_effect": fixed_effect,
            "best_strong_effect": strong_effect,
            "interpretation": interpretation,
        },
        "timing": {
            "relation_seconds": relation_seconds,
            "fixed_unitization_seconds": fixed_unitization_seconds,
            "sciunit_unitization_seconds": sciunit_unitization_seconds,
            "query_embedding_seconds": query_embedding_seconds,
            "fixed": fixed_timing,
            "element": element_timing,
            "direct_sciunit": direct_timing,
            "evaluation_seconds": evaluation_seconds,
        },
        "config": config,
    }
    write_json(result, metric_output)
    write_jsonl(ranking_audit, query_output)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(_render_report(result), encoding="utf-8")
    tracker.save_metrics(
        {
            "metrics_by_budget": metrics_by_budget,
            "candidate_metrics": candidate_metrics,
            "decision": result["decision"],
        }
    )
    tracker.save_predictions(ranking_audit)
    tracker.save_timing(result["timing"])
    return result


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/paper1/external_peerqa_strong_baselines.yaml"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument(
        "--metric-output",
        type=Path,
        default=Path("outputs/metrics/paper1_peerqa_external_strong_baselines.json"),
    )
    parser.add_argument(
        "--query-output",
        type=Path,
        default=Path("outputs/metrics/paper1_peerqa_external_strong_baselines_queries.jsonl"),
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("outputs/metrics/paper1_peerqa_external_strong_baselines_report.md"),
    )
    args = parser.parse_args()
    result = run_experiment(
        args.config,
        data_root=args.data_root,
        output_root=args.output_root,
        metric_output=args.metric_output,
        query_output=args.query_output,
        report_output=args.report_output,
    )
    decision = result["decision"]
    print(
        json.dumps(
            {
                "decision": decision,
                "metrics": result["metrics_by_budget"][
                    str(result["protocol"]["primary_budget"])
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
