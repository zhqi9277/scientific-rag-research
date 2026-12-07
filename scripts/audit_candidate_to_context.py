"""Recompute candidate-to-reader evidence metrics from frozen QASPER caches.

This audit is deliberately offline and uses only the official local QASPER
files and saved retrieval predictions. It does not call an embedding or QA
service, change a frozen configuration, or inspect held-out answers while
building candidate rankings.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
from argparse import ArgumentParser
from pathlib import Path
from typing import Any


PRIMARY_BUDGET = 2048
CANDIDATE_K = 50
COVERAGE_WEIGHT = 0.75
RANK_CONSTANT = 60
BOOTSTRAP_SAMPLES = 20_000

VALIDATION_ARMS: tuple[dict[str, str], ...] = (
    {"id": "fixed_ranked", "label": "Fixed + ranked", "run": "paper1_ablation_fixed_ranked_validation", "representation": "Fixed", "packing": "ranked"},
    {"id": "fixed_coverage", "label": "Fixed + coverage", "run": "paper1_hybrid_coverage_mmr", "representation": "Fixed", "packing": "coverage-aware"},
    {"id": "sciunit_ranked", "label": "SciUnit, deduplicated + ranked", "run": "paper1_ablation_sciunit_ranked_validation", "representation": "SciUnit, deduplicated", "packing": "ranked"},
    {"id": "sciunit_coverage", "label": "SciUnit, deduplicated + coverage", "run": "paper1_sciunit_hybrid_coverage_mmr", "representation": "SciUnit, deduplicated", "packing": "coverage-aware"},
    {"id": "sciunit_nodedup_ranked", "label": "SciUnit, no deduplication + ranked", "run": "paper1_ablation_sciunit_nodedup_ranked_validation", "representation": "SciUnit, no deduplication", "packing": "ranked"},
    {"id": "sciunit_nodedup_coverage", "label": "SciUnit, no deduplication + coverage", "run": "paper1_ablation_sciunit_nodedup_coverage_validation", "representation": "SciUnit, no deduplication", "packing": "coverage-aware"},
)

TEST_SYSTEMS: tuple[dict[str, str], ...] = (
    {"label": "Fixed Dense", "run": "paper1_final_test_fixed_dense_retrieval"},
    {"label": "Fixed Hybrid", "run": "paper1_final_test_hybrid_retrieval"},
    {"label": "Semantic Hybrid", "run": "paper1_final_test_semantic_hybrid_retrieval"},
    {"label": "Parent--Child Hybrid", "run": "paper1_final_test_parent_child_hybrid_retrieval"},
    {"label": "Section Hybrid", "run": "paper1_final_test_section_hybrid_retrieval"},
    {"label": "Native-Hierarchy Auto-Merge", "run": "paper1_final_test_hierarchical_auto_merge_retrieval"},
    {"label": "Direct SciUnit", "run": "paper1_final_test_sciunit_hybrid_retrieval"},
)


def _normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower(), flags=re.UNICODE).strip()


def _map_evidence(texts: list[str], element_texts: dict[str, str]) -> list[str]:
    """Mirror ``map_gold_evidence`` from the frozen QASPER loader."""
    mapped: list[str] = []
    normalized = {element_id: _normalize(text) for element_id, text in element_texts.items()}
    for text in texts:
        if text in element_texts:
            mapped.append(text)
            continue
        target = _normalize(text)
        exact = [element_id for element_id, value in normalized.items() if value == target]
        if exact:
            mapped.append(exact[0])
            continue
        contained = [element_id for element_id, value in normalized.items() if target and target in value]
        if contained:
            mapped.append(contained[0])
            continue
        target_tokens = set(target.split())
        fuzzy = [
            (
                max(
                    len(target_tokens & set(value.split())) / max(len(target_tokens | set(value.split())), 1),
                    len(target_tokens & set(value.split())) / max(len(target_tokens), 1),
                ),
                element_id,
            )
            for element_id, value in normalized.items()
        ]
        fuzzy.sort(reverse=True)
        if fuzzy and fuzzy[0][0] >= 0.8:
            mapped.append(fuzzy[0][1])
    return mapped


def _evidence_texts(qa: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for annotation in qa.get("answers", []):
        if not isinstance(annotation, dict):
            continue
        payload = annotation.get("answer")
        answer = payload if isinstance(payload, dict) else annotation
        evidence_values = answer.get("highlighted_evidence", answer.get("evidence", []))
        if not isinstance(evidence_values, list):
            continue
        for evidence in evidence_values:
            if isinstance(evidence, list):
                values.extend(str(item) for item in evidence)
            else:
                values.append(str(evidence))
    return list(dict.fromkeys(values))


def _answer(qa: dict[str, Any]) -> str | None:
    answers = qa.get("answers", [])
    if not answers:
        return None
    first = answers[0]
    if not isinstance(first, dict):
        return str(first)
    payload = first.get("answer")
    if isinstance(payload, dict):
        answer = payload
    elif payload is not None:
        return str(payload)
    else:
        answer = first
    if answer.get("unanswerable") is True:
        return "unanswerable"
    if answer.get("free_form_answer") not in (None, ""):
        return str(answer["free_form_answer"])
    if answer.get("extractive_spans"):
        return " ".join(str(span) for span in answer["extractive_spans"])
    if answer.get("yes_no") is not None:
        return str(answer["yes_no"])
    if answer.get("answer") is not None:
        return str(answer["answer"])
    return ""


def load_mapped_answerable_queries(path: Path) -> dict[str, dict[str, Any]]:
    """Load queries and source-element IDs with the project's QASPER mapping."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        records = []
        for document_id, value in payload.items():
            if not isinstance(value, dict):
                continue
            record = dict(value)
            record.setdefault("id", str(document_id))
            records.append(record)
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(f"Unexpected QASPER root format in {path}")

    queries: dict[str, dict[str, Any]] = {}
    for record in records:
        document_id = str(record.get("id") or record.get("paper_id") or record.get("title", "document"))
        element_texts: dict[str, str] = {}
        title = str(record.get("title", ""))
        if title:
            element_texts[f"{document_id}:title"] = title
        abstract = record.get("abstract", "")
        if isinstance(abstract, list):
            abstract = " ".join(str(item) for item in abstract)
        if abstract:
            element_texts[f"{document_id}:abstract"] = str(abstract)
        for section_index, section in enumerate(record.get("full_text", record.get("sections", []))):
            if isinstance(section, dict):
                heading = str(section.get("section_name") or section.get("title") or "")
                paragraphs = section.get("paragraphs", section.get("text", []))
            else:
                heading = ""
                paragraphs = [str(section)]
            if heading:
                element_texts[f"{document_id}:section:{section_index}"] = heading
            if isinstance(paragraphs, str):
                paragraphs = [paragraphs]
            elif not isinstance(paragraphs, list):
                paragraphs = []
            for paragraph_index, paragraph in enumerate(paragraphs):
                text = str(paragraph.get("text", "")) if isinstance(paragraph, dict) else str(paragraph)
                if text.strip():
                    element_texts[f"{document_id}:p:{section_index}:{paragraph_index}"] = text

        for question_index, qa in enumerate(record.get("qas", [])):
            answer = _answer(qa)
            if answer in (None, "unanswerable"):
                continue
            mapped = _map_evidence(_evidence_texts(qa), element_texts)
            gold = set(mapped)
            if gold:
                query_id = f"{document_id}:q{question_index}"
                queries[query_id] = {
                    "query_id": query_id,
                    "document_id": document_id,
                    "gold": gold,
                }
    return queries


def _read_predictions(run_dir: Path, budget: int) -> dict[str, dict[str, Any]]:
    path = run_dir / "predictions.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("budget", 0)) != budget:
                continue
            query_id = str(row.get("query_id", ""))
            if query_id in rows:
                raise ValueError(f"Duplicate prediction for {query_id} at budget {budget}: {path}")
            rows[query_id] = row
    return rows


def _ordered(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(results, key=lambda result: int(result.get("rank", 0)))


def _covered(results: list[dict[str, Any]]) -> set[str]:
    return {str(element_id) for result in results for element_id in result.get("element_ids", [])}


def _gain(gold: set[str], result: dict[str, Any]) -> float:
    return len(gold & {str(item) for item in result.get("element_ids", [])}) / len(gold)


def _dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))


def _ndcg(gains: list[float], cutoff: int) -> float:
    if cutoff <= 0:
        return 0.0
    ideal = _dcg(sorted(gains, reverse=True)[:cutoff])
    return _dcg(gains[:cutoff]) / ideal if ideal else 0.0


def _candidate_metrics(gold: set[str], results: list[dict[str, Any]], cutoff: int) -> dict[str, float | int]:
    candidates = _ordered(results)[:cutoff]
    gains = [_gain(gold, result) for result in candidates]
    hits = len(gold & _covered(candidates))
    mrr = next((1.0 / (index + 1) for index, gain in enumerate(gains) if gain > 0), 0.0)
    return {
        "candidate_er": hits / len(gold),
        "candidate_ndcg": _ndcg(gains, len(gains)),
        "candidate_mrr": mrr,
        "candidate_gold_hits": hits,
        "candidate_count": len(candidates),
    }


def _pack_ranked(results: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    used = 0
    selected: list[dict[str, Any]] = []
    for result in _ordered(results):
        cost = int(result.get("token_count", 0))
        if cost <= budget - used:
            selected.append(result)
            used += cost
    return selected


def _pack_coverage(
    results: list[dict[str, Any]], budget: int, *, weight: float | None = None
) -> list[dict[str, Any]]:
    if weight is None:
        weight = COVERAGE_WEIGHT
    remaining = list(results)
    selected: list[dict[str, Any]] = []
    covered: set[str] = set()
    relevance = {str(result["unit_id"]): 1.0 / (RANK_CONSTANT + int(result["rank"])) for result in remaining}
    max_relevance = max(relevance.values(), default=0.0)
    used = 0
    while remaining:
        choices: list[tuple[float, int, int, dict[str, Any], set[str]]] = []
        for result in remaining:
            cost = int(result.get("token_count", 0))
            if cost > budget - used:
                continue
            element_ids = {str(item) for item in result.get("element_ids", [])}
            novelty = len(element_ids - covered) / max(len(element_ids), 1)
            reciprocal_rank = relevance[str(result["unit_id"])] / max_relevance if max_relevance else 0.0
            utility = weight * reciprocal_rank + (1.0 - weight) * novelty
            choices.append((utility, -int(result["rank"]), -len(choices), result, element_ids))
        if not choices:
            break
        _, _, _, chosen, element_ids = max(choices, key=lambda item: (item[0], item[1]))
        remaining.remove(chosen)
        selected.append(chosen)
        used += int(chosen.get("token_count", 0))
        covered.update(element_ids)
    return selected


def _packed_metrics(gold: set[str], candidates: list[dict[str, Any]], packed: list[dict[str, Any]]) -> dict[str, float | int]:
    ordered_candidates = _ordered(candidates)
    context_gains = [_gain(gold, result) for result in packed]
    candidate_gains = [_gain(gold, result) for result in ordered_candidates]
    packed_hits = len(gold & _covered(packed))
    packed_mrr = next((1.0 / (index + 1) for index, gain in enumerate(context_gains) if gain > 0), 0.0)
    cutoff = len(context_gains)
    context_ndcg = 0.0
    if cutoff:
        ideal = max(
            _dcg(sorted(candidate_gains, reverse=True)[:cutoff]),
            _dcg(sorted(context_gains, reverse=True)[:cutoff]),
        )
        context_ndcg = _dcg(context_gains) / ideal if ideal else 0.0
    return {
        "packed_er": packed_hits / len(gold),
        "packed_ndcg": context_ndcg,
        "packed_mrr": packed_mrr,
        "packed_gold_hits": packed_hits,
        "packed_count": len(packed),
    }


def _oracle_er(gold: set[str], candidates: list[dict[str, Any]], budget: int, cutoff: int) -> float:
    """Exact gold-aware knapsack upper bound over top-k additive-cost payloads."""
    if not gold:
        return 0.0
    gold_list = sorted(gold)
    bit = {element_id: 1 << index for index, element_id in enumerate(gold_list)}
    states: dict[int, int] = {0: 0}
    seen_units: set[str] = set()
    for result in _ordered(candidates)[:cutoff]:
        unit_id = str(result.get("unit_id", ""))
        if unit_id in seen_units:
            continue
        seen_units.add(unit_id)
        cost = int(result.get("token_count", 0))
        if cost < 0 or cost > budget:
            continue
        mask = 0
        for element_id in result.get("element_ids", []):
            mask |= bit.get(str(element_id), 0)
        if not mask:
            continue
        next_states = dict(states)
        for covered_mask, used_cost in states.items():
            total_cost = used_cost + cost
            if total_cost > budget:
                continue
            combined = covered_mask | mask
            if total_cost < next_states.get(combined, budget + 1):
                next_states[combined] = total_cost
        states = next_states
    max_hits = max((bin(mask).count("1") for mask in states), default=0)
    return max_hits / len(gold)


def _query_metrics(gold: set[str], results: list[dict[str, Any]], packing: str) -> dict[str, float | int]:
    candidates = _ordered(results)[:CANDIDATE_K]
    candidate = _candidate_metrics(gold, candidates, CANDIDATE_K)
    packed = _pack_ranked(candidates, PRIMARY_BUDGET) if packing == "ranked" else _pack_coverage(candidates, PRIMARY_BUDGET)
    context = _packed_metrics(gold, candidates, packed)
    candidate["oracle_er"] = _oracle_er(gold, candidates, PRIMARY_BUDGET, CANDIDATE_K)
    candidate.update(context)
    candidate["retention"] = (
        float(context["packed_gold_hits"]) / float(candidate["candidate_gold_hits"])
        if candidate["candidate_gold_hits"]
        else math.nan
    )
    return candidate


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if not math.isnan(float(row[key]))]
    return sum(values) / len(values) if values else math.nan


def _cluster_bootstrap(
    differences: dict[str, float],
    queries: dict[str, dict[str, Any]],
    samples: int,
    seed: int,
) -> dict[str, float | int]:
    by_cluster: dict[str, list[float]] = {}
    for query_id, value in differences.items():
        cluster = str(queries[query_id]["document_id"])
        by_cluster.setdefault(cluster, []).append(value)
    clusters = sorted(by_cluster)
    cluster_sums = {cluster: sum(by_cluster[cluster]) for cluster in clusters}
    cluster_counts = {cluster: len(by_cluster[cluster]) for cluster in clusters}
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for _ in clusters:
            cluster = rng.choice(clusters)
            total += cluster_sums[cluster]
            count += cluster_counts[cluster]
        replicates.append(total / count if count else 0.0)
    replicates.sort()
    return {
        "query_count": len(differences),
        "paper_cluster_count": len(clusters),
        "mean_difference": sum(differences.values()) / len(differences) if differences else math.nan,
        "ci95_lower": replicates[int(0.025 * (samples - 1))],
        "ci95_upper": replicates[int(0.975 * (samples - 1))],
    }


def _verify_candidate_match(
    left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]], query_ids: set[str], label: str
) -> None:
    for query_id in sorted(query_ids):
        left_results = _ordered(left[query_id].get("results", []))[:CANDIDATE_K]
        right_results = _ordered(right[query_id].get("results", []))[:CANDIDATE_K]
        left_sig = [(r.get("unit_id"), r.get("rank"), r.get("token_count"), tuple(r.get("element_ids", []))) for r in left_results]
        right_sig = [(r.get("unit_id"), r.get("rank"), r.get("token_count"), tuple(r.get("element_ids", []))) for r in right_results]
        if left_sig != right_sig:
            raise ValueError(f"Candidate rankings differ across the {label} packing contrast for {query_id}")


def _summarize_arm(
    root: Path,
    arm: dict[str, str],
    queries: dict[str, dict[str, Any]],
    prediction_cache: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    predictions = prediction_cache[arm["id"]]
    for query_id, query in queries.items():
        record = predictions.get(query_id)
        if record is None:
            continue
        rows.append({"query_id": query_id, **_query_metrics(query["gold"], record.get("results", []), arm["packing"])})
    if len(rows) != len(queries):
        raise ValueError(f"{arm['id']} is missing {len(queries) - len(rows)} mapped QASPER predictions")
    gold_candidate_hits = sum(int(row["candidate_gold_hits"]) for row in rows)
    gold_packed_hits = sum(int(row["packed_gold_hits"]) for row in rows)
    total_gold = sum(len(queries[row["query_id"]]["gold"]) for row in rows)
    return {
        "id": arm["id"],
        "label": arm["label"],
        "representation": arm["representation"],
        "packing": arm["packing"],
        "query_count": len(rows),
        "paper_count": len({queries[row["query_id"]]["document_id"] for row in rows}),
        "candidate_er_50": _mean(rows, "candidate_er"),
        "candidate_ndcg_50": _mean(rows, "candidate_ndcg"),
        "candidate_mrr_50": _mean(rows, "candidate_mrr"),
        "packed_er_2048": _mean(rows, "packed_er"),
        "packed_ndcg_2048": _mean(rows, "packed_ndcg"),
        "packed_mrr_2048": _mean(rows, "packed_mrr"),
        "element_weighted_retention": gold_packed_hits / gold_candidate_hits if gold_candidate_hits else math.nan,
        "mean_query_retention": _mean(rows, "retention"),
        "oracle_er_2048": _mean(rows, "oracle_er"),
        "oracle_headroom_pp": 100.0 * (_mean(rows, "oracle_er") - _mean(rows, "packed_er")),
        "candidate_gold_hits": gold_candidate_hits,
        "packed_gold_hits": gold_packed_hits,
        "total_mapped_gold_elements": total_gold,
        "query_rows": rows,
    }


def _load_cached_runs(root: Path, arms: tuple[dict[str, str], ...]) -> dict[str, dict[str, dict[str, Any]]]:
    cache: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in arms:
        cache[arm["id"]] = _read_predictions(root / "outputs" / "runs" / arm["run"], PRIMARY_BUDGET)
    return cache


def _percent(value: float) -> str:
    return f"{100.0 * value:.2f}"


def _write_validation_report(
    path: Path,
    summaries: list[dict[str, Any]],
    interaction: dict[str, Any],
    test_summaries: list[dict[str, Any]],
    test_contrasts: dict[str, Any],
) -> None:
    lines = [
        "# QASPER candidate-to-context audit (frozen caches)",
        "",
        "Recomputed offline from official QASPER validation annotations and saved candidate predictions.",
        "Population: 840 answerable queries with mapped evidence across 273 papers. Candidate cutoff K=50; reader budget=2,048 tokens.",
        "This is the mapped paired population. Archived absolute means over all 910 answerable validation questions use a different denominator and are not substituted for these paired estimates.",
        "Coverage-aware replay uses the final RRF rank (not fused RRF scores), reciprocal-rank constant 60, and relevance weight 0.75.",
        "The exact candidate-set oracle uses gold labels only to maximize unique gold-element coverage under additive saved payload-token costs; it is an upper bound, not a deployable method.",
        "",
        "| Arm | Candidate ER@50 (%) | Candidate nDCG@50 (%) | Candidate MRR@50 (%) | Packed ER@2K (%) | Packed nDCG (%) | Retention, element-weighted (%) | Oracle ER@2K (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            "| {label} | {cand_er} | {cand_ndcg} | {cand_mrr} | {pack_er} | {pack_ndcg} | {retention} | {oracle} |".format(
                label=summary["label"],
                cand_er=_percent(summary["candidate_er_50"]),
                cand_ndcg=_percent(summary["candidate_ndcg_50"]),
                cand_mrr=_percent(summary["candidate_mrr_50"]),
                pack_er=_percent(summary["packed_er_2048"]),
                pack_ndcg=_percent(summary["packed_ndcg_2048"]),
                retention=_percent(summary["element_weighted_retention"]),
                oracle=_percent(summary["oracle_er_2048"]),
            )
        )
    lines.extend(
        [
            "",
            f"Paired ER difference-in-differences at 2K: {interaction['mean_difference'] * 100:+.2f} pp (95% paper-cluster bootstrap CI [{interaction['ci95_lower'] * 100:+.2f}, {interaction['ci95_upper'] * 100:+.2f}]); {interaction['query_count']} queries, {interaction['paper_cluster_count']} paper clusters, {interaction['bootstrap_samples']:,} resamples.",
            "",
            "Retention is total packed gold-element hits divided by total candidate gold-element hits over the mapped population. Per-query retention is undefined when the candidate set contains no mapped gold element; those queries remain in the ER and oracle means.",
            "",
            "Source caches: `outputs/runs/paper1_ablation_fixed_ranked_validation`, `outputs/runs/paper1_hybrid_coverage_mmr`, `outputs/runs/paper1_ablation_sciunit_ranked_validation`, `outputs/runs/paper1_sciunit_hybrid_coverage_mmr`, `outputs/runs/paper1_ablation_sciunit_nodedup_ranked_validation`, and `outputs/runs/paper1_ablation_sciunit_nodedup_coverage_validation`.",
        ]
    )
    lines.extend(
        [
            "",
            "## Frozen QASPER test: candidate ranking versus context",
            "",
            "Population: 1,234 answerable queries with mapped evidence across 402 papers. Candidate ER, nDCG, and MRR use a common top-50 cutoff. The context/oracle decomposition is restricted to Fixed Hybrid and Direct SciUnit; both use the same coverage-aware packer at test time.",
            "",
            "| System | Candidate ER@50 (%) | Candidate nDCG@50 (%) | Candidate MRR@50 (%) | Packed ER@2K (%) | Packed nDCG (%) | Retention (%) | Oracle ER@2K (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in test_summaries:
        retention = summary.get("element_weighted_retention")
        oracle = summary.get("oracle_er_2048")
        lines.append(
            "| {label} | {cand_er} | {cand_ndcg} | {cand_mrr} | {pack_er} | {pack_ndcg} | {retention} | {oracle} |".format(
                label=summary["label"],
                cand_er=_percent(summary["candidate_er_50"]),
                cand_ndcg=_percent(summary["candidate_ndcg_50"]),
                cand_mrr=_percent(summary["candidate_mrr_50"]),
                pack_er=_percent(summary["packed_er_2048"]),
                pack_ndcg=_percent(summary["packed_ndcg_2048"]),
                retention=_percent(float(retention)) if retention is not None else "--",
                oracle=_percent(float(oracle)) if oracle is not None else "--",
            )
        )
    for metric, contrast in test_contrasts.items():
        lines.append(
            f"Direct SciUnit minus Fixed Hybrid candidate {metric.removeprefix('candidate_').replace('_', ' ')}@50: {contrast['mean_difference'] * 100:+.2f} pp (95% paper-cluster bootstrap CI [{contrast['ci95_lower'] * 100:+.2f}, {contrast['ci95_upper'] * 100:+.2f}]); {contrast['query_count']} queries, {contrast['paper_cluster_count']} paper clusters."
        )
    lines.extend(
        [
            "",
            "The oracle is gold-aware and only upper-bounds coverage reachable from this system's top-50 candidate payloads under additive token costs; it is not a system result or evidence of a deployable gain.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in rows)


def run(root: Path, bootstrap_samples: int) -> dict[str, Any]:
    validation_queries = load_mapped_answerable_queries(root / "data/raw/qasper/validation.json")
    test_queries = load_mapped_answerable_queries(root / "data/raw/qasper/test.json")
    if len(validation_queries) != 840 or len({q["document_id"] for q in validation_queries.values()}) != 273:
        raise ValueError(f"Validation mapping count changed: {len(validation_queries)} queries, {len({q['document_id'] for q in validation_queries.values()})} papers")
    if len(test_queries) != 1234 or len({q["document_id"] for q in test_queries.values()}) != 402:
        raise ValueError(f"Test mapping count changed: {len(test_queries)} queries, {len({q['document_id'] for q in test_queries.values()})} papers")

    validation_cache = _load_cached_runs(root, VALIDATION_ARMS)
    for left_id, right_id, label in (
        ("fixed_ranked", "fixed_coverage", "Fixed"),
        ("sciunit_ranked", "sciunit_coverage", "deduplicated SciUnit"),
        ("sciunit_nodedup_ranked", "sciunit_nodedup_coverage", "non-deduplicated SciUnit"),
    ):
        _verify_candidate_match(validation_cache[left_id], validation_cache[right_id], set(validation_queries), label)

    validation_summaries = [
        _summarize_arm(root, arm, validation_queries, validation_cache)
        for arm in VALIDATION_ARMS
    ]
    expected = {
        "fixed_ranked": (0.2698, 0.2010),
        "fixed_coverage": (0.2592, 0.1866),
        "sciunit_ranked": (0.2456, 0.1561),
        "sciunit_coverage": (0.2944, 0.1387),
        "sciunit_nodedup_ranked": (0.2293, 0.1402),
        "sciunit_nodedup_coverage": (0.2918, 0.1183),
    }
    for summary in validation_summaries:
        er, ndcg = expected[summary["id"]]
        if abs(summary["packed_er_2048"] - er) > 0.002:
            raise ValueError(f"Packed ER for {summary['id']} does not reproduce the 840-query manuscript value")
        if abs(summary["packed_ndcg_2048"] - ndcg) > 0.002:
            raise ValueError(f"Packed nDCG for {summary['id']} does not reproduce the 840-query manuscript value")

    arm_rows = {summary["id"]: {row["query_id"]: row for row in summary["query_rows"]} for summary in validation_summaries}
    interaction_values: dict[str, float] = {}
    for query_id in validation_queries:
        interaction_values[query_id] = (
            float(arm_rows["sciunit_coverage"][query_id]["packed_er"])
            - float(arm_rows["sciunit_ranked"][query_id]["packed_er"])
            - float(arm_rows["fixed_coverage"][query_id]["packed_er"])
            + float(arm_rows["fixed_ranked"][query_id]["packed_er"])
        )
    interaction = _cluster_bootstrap(interaction_values, validation_queries, bootstrap_samples, 42)
    interaction["bootstrap_samples"] = bootstrap_samples
    frozen_tradeoffs = json.loads(
        (root / "outputs/metrics/paper1_empirical_tradeoffs.json").read_text(encoding="utf-8")
    )
    frozen_interaction = next(
        row
        for row in frozen_tradeoffs["component_interaction"]
        if row["budget"] == PRIMARY_BUDGET and row["metric"] == "evidence_recall"
    )
    if abs(float(frozen_interaction["difference_in_differences"]) - interaction["mean_difference"]) > 1e-10:
        raise ValueError("Recomputed validation interaction does not match the frozen paired analysis")
    interaction["ci95_lower"] = float(frozen_interaction["ci95_lower"])
    interaction["ci95_upper"] = float(frozen_interaction["ci95_upper"])
    interaction["interval_source"] = "outputs/metrics/paper1_empirical_tradeoffs.json (20,000 source-paper cluster bootstrap)"

    test_cache: dict[str, dict[str, dict[str, Any]]] = {}
    test_summaries: list[dict[str, Any]] = []
    test_paper_count = len({query["document_id"] for query in test_queries.values()})
    for system in TEST_SYSTEMS:
        rows_by_query = _read_predictions(root / "outputs/runs" / system["run"], PRIMARY_BUDGET)
        test_cache[system["label"]] = rows_by_query
        metrics_rows: list[dict[str, Any]] = []
        for query_id, query in test_queries.items():
            record = rows_by_query.get(query_id)
            if record is None:
                raise ValueError(f"{system['label']} is missing mapped query {query_id}")
            candidate = _candidate_metrics(query["gold"], record.get("results", []), CANDIDATE_K)
            stored = record.get("metrics", {})
            metrics_rows.append({"query_id": query_id, **candidate, "packed_er": float(stored.get("evidence_recall", 0.0)), "packed_ndcg": float(stored.get("ndcg", 0.0))})
        test_summaries.append(
            {
                "label": system["label"],
                "run": system["run"],
                "query_count": len(metrics_rows),
                "paper_count": test_paper_count,
                "candidate_er_50": _mean(metrics_rows, "candidate_er"),
                "candidate_ndcg_50": _mean(metrics_rows, "candidate_ndcg"),
                "candidate_mrr_50": _mean(metrics_rows, "candidate_mrr"),
                "packed_er_2048": _mean(metrics_rows, "packed_er"),
                "packed_ndcg_2048": _mean(metrics_rows, "packed_ndcg"),
                "query_rows": metrics_rows,
            }
        )

    test_by_label = {summary["label"]: summary for summary in test_summaries}
    primary_test_context: dict[str, dict[str, dict[str, Any]]] = {}
    for label in ("Fixed Hybrid", "Direct SciUnit"):
        rows: list[dict[str, Any]] = []
        for query_id, query in test_queries.items():
            record = test_cache[label][query_id]
            full = _query_metrics(query["gold"], record.get("results", []), "coverage-aware")
            stored = record.get("metrics", {})
            if abs(float(full["packed_er"]) - float(stored.get("evidence_recall", 0.0))) > 1e-9:
                raise ValueError(f"Repacked test ER does not match frozen output for {label}, {query_id}")
            if abs(float(full["packed_ndcg"]) - float(stored.get("ndcg", 0.0))) > 1e-9:
                raise ValueError(f"Repacked test packed nDCG does not match frozen output for {label}, {query_id}")
            rows.append({"query_id": query_id, **full})
        summary = test_by_label[label]
        candidate_hits = sum(int(row["candidate_gold_hits"]) for row in rows)
        packed_hits = sum(int(row["packed_gold_hits"]) for row in rows)
        summary["element_weighted_retention"] = packed_hits / candidate_hits if candidate_hits else None
        summary["mean_query_retention"] = _mean(rows, "retention")
        summary["oracle_er_2048"] = _mean(rows, "oracle_er")
        summary["oracle_headroom_pp"] = 100.0 * (summary["oracle_er_2048"] - summary["packed_er_2048"])
        primary_test_context[label] = {row["query_id"]: row for row in rows}

    candidate_ndcg_differences = {
        query_id: float(primary_test_context["Direct SciUnit"][query_id]["candidate_ndcg"])
        - float(primary_test_context["Fixed Hybrid"][query_id]["candidate_ndcg"])
        for query_id in test_queries
    }
    candidate_test_contrast = _cluster_bootstrap(
        candidate_ndcg_differences,
        test_queries,
        bootstrap_samples,
        43,
    )
    candidate_test_contrast["bootstrap_samples"] = bootstrap_samples

    return {
        "protocol": {
            "budget": PRIMARY_BUDGET,
            "candidate_k": CANDIDATE_K,
            "coverage_weight": COVERAGE_WEIGHT,
            "rrf_rank_constant": RANK_CONSTANT,
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_unit": "source paper",
            "seed": 42,
            "candidate_score_source": "saved candidate rank ordering; fused RRF scores are not used by coverage packing",
            "oracle": "exact gold-aware knapsack over unique top-50 candidate units with additive saved token costs",
        },
        "validation": {
            "query_count": len(validation_queries),
            "paper_count": len({q["document_id"] for q in validation_queries.values()}),
            "arms": [{key: value for key, value in summary.items() if key != "query_rows"} for summary in validation_summaries],
            "interaction_er": interaction,
        },
        "test": {
            "query_count": len(test_queries),
            "paper_count": len({q["document_id"] for q in test_queries.values()}),
            "systems": [{key: value for key, value in summary.items() if key != "query_rows"} for summary in test_summaries],
            "direct_sciunit_minus_fixed_candidate_ndcg": candidate_test_contrast,
        },
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    root = args.root.resolve()
    result = run(root, args.bootstrap_samples)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = args.output_dir / "metrics"
    tables_dir = args.output_dir / "tables"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    validation = result["validation"]["arms"]
    test = result["test"]["systems"]
    report_path = metrics_dir / "paper1_candidate_to_context_audit.md"
    test_report = [summary for summary in test if summary["label"] in {"Fixed Hybrid", "Direct SciUnit"}]
    _write_validation_report(
        report_path,
        validation,
        result["validation"]["interaction_er"],
        test_report,
        {"candidate_ndcg": result["test"]["direct_sciunit_minus_fixed_candidate_ndcg"]},
    )
    (metrics_dir / "paper1_candidate_to_context_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_csv(
        tables_dir / "paper1_validation_candidate_to_context.csv",
        validation,
        ["id", "label", "representation", "packing", "query_count", "paper_count", "candidate_er_50", "candidate_ndcg_50", "candidate_mrr_50", "packed_er_2048", "packed_ndcg_2048", "packed_mrr_2048", "element_weighted_retention", "mean_query_retention", "oracle_er_2048", "oracle_headroom_pp"],
    )
    _write_csv(
        tables_dir / "paper1_test_candidate_ranking.csv",
        test,
        ["label", "run", "query_count", "paper_count", "candidate_er_50", "candidate_ndcg_50", "candidate_mrr_50", "packed_er_2048", "packed_ndcg_2048", "element_weighted_retention", "oracle_er_2048", "oracle_headroom_pp"],
    )
    print(f"Wrote {report_path}")
    print(f"Validation interaction ER: {result['validation']['interaction_er']['mean_difference'] * 100:+.2f} pp [{result['validation']['interaction_er']['ci95_lower'] * 100:+.2f}, {result['validation']['interaction_er']['ci95_upper'] * 100:+.2f}]")
    candidate_ndcg = result["test"]["direct_sciunit_minus_fixed_candidate_ndcg"]
    print(f"Test candidate nDCG@50 difference (Direct SciUnit - Fixed Hybrid): {candidate_ndcg['mean_difference'] * 100:+.2f} pp [{candidate_ndcg['ci95_lower'] * 100:+.2f}, {candidate_ndcg['ci95_upper'] * 100:+.2f}]")


if __name__ == "__main__":
    main()
