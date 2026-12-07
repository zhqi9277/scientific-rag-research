"""Offline post-hoc factorial replay and conservative gold-mapping sensitivity.

Run with the project interpreter. No retrieval, embedding, or reader API is used.
Frozen prediction files remain read-only. All outcomes and exclusions are saved.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import scripts.audit_candidate_to_context as candidate_audit
from scirag.datasets.qasper import _answer, _document_from_record, _evidence_texts, _read_records
from scirag.evaluation.evidence import map_gold_evidence, normalize_text
from scripts.audit_candidate_to_context import (
    _pack_coverage,
    _pack_ranked,
    _packed_metrics,
    load_mapped_answerable_queries,
)

BUDGETS = (512, 1024, 2048, 4096)
SAMPLES = 20_000
SEED = 20261003
RUNS = {
    "validation": {"fixed": "paper1_hybrid_coverage_mmr", "sciunit": "paper1_sciunit_hybrid_coverage_mmr"},
    "test": {"fixed": "paper1_final_test_hybrid_retrieval", "sciunit": "paper1_final_test_sciunit_hybrid_retrieval"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def map_span(text: str, elements: dict[str, str]) -> dict:
    """Audit the frozen first-match policy; uniqueness defines conservative mapping."""
    if text in elements:
        return {"stage": "direct_id", "mapped": text, "matches": [text]}
    target = normalize_text(text)
    normalized = {key: normalize_text(value) for key, value in elements.items()}
    for stage in ("exact", "contained"):
        matches = [key for key, value in normalized.items()
                   if value == target] if stage == "exact" else [
                       key for key, value in normalized.items() if target and target in value]
        if matches:
            return {"stage": stage, "mapped": matches[0], "matches": matches}
    mapped, _ = map_gold_evidence([text], elements)
    return {"stage": "fuzzy" if mapped else "unmapped", "mapped": mapped[0] if mapped else None, "matches": []}


def mapping_populations(path: Path) -> tuple[dict, dict, list]:
    populations = {key: {} for key in ("standard", "conservative_elements", "complete_queries")}
    counts: Counter = Counter()
    audit_rows = []
    for record in _read_records(path):
        document = _document_from_record(record)
        elements = {element.id: element.text for element in document.elements}
        for index, qa in enumerate(record.get("qas", [])):
            if _answer(qa) in (None, "unanswerable"):
                continue
            counts["answerable_queries"] += 1
            spans = _evidence_texts(qa)
            decisions = [map_span(span, elements) for span in spans]
            standard, _ = map_gold_evidence(spans, elements)
            if set(standard) != {d["mapped"] for d in decisions if d["mapped"] is not None}:
                raise ValueError("Mapping audit changed the frozen mapping")
            conservative = {d["mapped"] for d in decisions
                            if d["stage"] in ("exact", "contained") and len(d["matches"]) == 1}
            query_id = f"{document.id}:q{index}"
            for decision in decisions:
                counts[decision["stage"]] += 1
                if decision["stage"] in ("exact", "contained") and len(decision["matches"]) > 1:
                    counts["ambiguous_exact_or_contained"] += 1
            counts["raw_spans"] += len(spans)
            item = {"query_id": query_id, "document_id": document.id, "gold": set(standard)}
            if standard:
                populations["standard"][query_id] = item
            if conservative:
                populations["conservative_elements"][query_id] = {**item, "gold": conservative}
            complete = bool(spans) and len([d for d in decisions
                       if d["stage"] in ("exact", "contained") and len(d["matches"]) == 1]) == len(spans)
            if complete:
                populations["complete_queries"][query_id] = {**item, "gold": conservative}
            audit_rows.append({"query_id": query_id, "document_id": document.id,
                               "raw_span_count": len(spans), "standard_gold": sorted(set(standard)),
                               "conservative_gold": sorted(conservative), "complete_query": complete,
                               "decisions": decisions})
    original = load_mapped_answerable_queries(path)
    if populations["standard"] != original:
        raise ValueError("Standard population does not reproduce the frozen audit loader")
    return populations, dict(counts), audit_rows


def load_candidates(path: Path) -> dict:
    """Keep one candidate list per question and verify invariance across saved budgets."""
    cache = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            budget = int(row["budget"])
            if budget not in BUDGETS:
                continue
            query_id = row["query_id"]
            candidates = [{key: result[key] for key in ("unit_id", "rank", "token_count", "element_ids")}
                          for result in sorted(row["results"], key=lambda r: r["rank"])[:50]]
            if query_id not in cache:
                cache[query_id] = {"results": candidates, "stored": {}}
            if cache[query_id]["results"] != candidates:
                raise ValueError(f"Candidate list changes across budgets: {query_id}")
            if budget in cache[query_id]["stored"]:
                raise ValueError(f"Duplicate saved query/budget: {query_id}, {budget}")
            cache[query_id]["stored"][budget] = row["metrics"]
    for query_id, row in cache.items():
        if set(row["stored"]) != set(BUDGETS):
            raise ValueError(f"Missing budget: {query_id}")
    return cache


def bootstrap(values: np.ndarray, query_ids: list, queries: dict) -> list[dict]:
    """Paired paper bootstrap, query-weighted mean, pointwise percentile intervals."""
    clusters = sorted({queries[q]["document_id"] for q in query_ids})
    lookup = {cluster: index for index, cluster in enumerate(clusters)}
    sums = np.zeros((len(clusters), values.shape[1]))
    counts = np.zeros(len(clusters))
    for index, query_id in enumerate(query_ids):
        cluster = lookup[queries[query_id]["document_id"]]
        sums[cluster] += values[index]
        counts[cluster] += 1
    rng = np.random.default_rng(SEED)
    replicates = []
    for start in range(0, SAMPLES, 1000):
        weights = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)),
                                  size=min(1000, SAMPLES - start))
        replicates.append((weights @ sums) / (weights @ counts)[:, None])
    intervals = np.quantile(np.concatenate(replicates), [0.025, 0.975], axis=0)
    return [{"mean_difference": float(np.mean(values[:, column])),
             "ci95_lower": float(intervals[0, column]), "ci95_upper": float(intervals[1, column]),
             "query_count": len(query_ids), "paper_cluster_count": len(clusters)}
            for column in range(values.shape[1])]


def evaluate(split: str, population: str, queries: dict, caches: dict,
             packed_cache: dict, standard_queries: dict) -> tuple[list, list, list]:
    query_ids = sorted(queries)
    cells, contrasts, rows = [], [], []
    for budget in BUDGETS:
        arms = {}
        for representation in ("fixed", "sciunit"):
            candidates = caches[representation]
            for packing in ("ranked", "coverage"):
                key = f"{representation}_{packing}"
                scores = []
                for query_id in query_ids:
                    result = _packed_metrics(queries[query_id]["gold"], candidates[query_id]["results"],
                                             packed_cache[representation, packing, budget, query_id])
                    if population == "standard" and packing == "coverage":
                        saved = candidates[query_id]["stored"][budget]
                        for fresh, stored in (("packed_er", "evidence_recall"), ("packed_ndcg", "ndcg")):
                            if abs(result[fresh] - saved[stored]) > 1e-10:
                                raise ValueError(f"Frozen replay mismatch: {split}, {query_id}, {budget}, {fresh}")
                    scores.append([result["packed_er"], result["packed_ndcg"]])
                    rows.append({"split": split, "population": population, "query_id": query_id,
                                 "document_id": queries[query_id]["document_id"], "budget": budget,
                                 "arm": key, "gold_count": len(queries[query_id]["gold"]), **result})
                arms[key] = np.asarray(scores)
                mean = np.mean(arms[key], axis=0)
                cells.append({"split": split, "population": population, "budget": budget,
                              "arm": key, "packed_er": float(mean[0]), "packed_ndcg": float(mean[1]),
                              "query_count": len(query_ids),
                              "paper_count": len({queries[q]["document_id"] for q in query_ids})})
        interaction = arms["sciunit_coverage"] - arms["sciunit_ranked"] - arms["fixed_coverage"] + arms["fixed_ranked"]
        delta = arms["sciunit_coverage"] - arms["fixed_coverage"]
        estimates = bootstrap(np.column_stack([interaction, delta]), query_ids, queries)
        for index, name in enumerate(("interaction_er", "interaction_packed_ndcg", "coverage_delta_er", "coverage_delta_packed_ndcg")):
            contrasts.append({"split": split, "population": population, "budget": budget,
                              "contrast": name, **estimates[index]})
        # On restricted populations, also report the original gold on exactly the same queries.
        if population != "standard":
            original_arms = {}
            for representation in ("fixed", "sciunit"):
                for packing in ("ranked", "coverage"):
                    original_arms[f"{representation}_{packing}"] = np.asarray([
                        _packed_metrics(standard_queries[q]["gold"], caches[representation][q]["results"],
                                        packed_cache[representation, packing, budget, q])["packed_er"] for q in query_ids])
            original_interaction = (original_arms["sciunit_coverage"] - original_arms["sciunit_ranked"]
                                    - original_arms["fixed_coverage"] + original_arms["fixed_ranked"])
            original_delta = original_arms["sciunit_coverage"] - original_arms["fixed_coverage"]
            estimates = bootstrap(np.column_stack([original_interaction, original_delta]), query_ids, queries)
            for index, name in enumerate(("interaction_er_original_gold_same_queries", "coverage_delta_er_original_gold_same_queries")):
                contrasts.append({"split": split, "population": population, "budget": budget,
                                  "contrast": name, **estimates[index]})
    return cells, contrasts, rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selector_retention(queries: dict, caches: dict) -> list[dict]:
    """Verify the existing selector table using one aggregate gold-hit ratio throughout."""
    rows = []
    original_weight = candidate_audit.COVERAGE_WEIGHT
    try:
        for weight in (0.0, 0.75, 1.0):
            candidate_audit.COVERAGE_WEIGHT = weight
            for representation, cache in caches.items():
                candidate_hits = packed_hits = 0
                for query_id, query in queries.items():
                    candidates = cache[query_id]["results"]
                    context = candidate_audit._pack_coverage(candidates, 2048)
                    if weight == 1 and context != _pack_ranked(candidates, 2048):
                        raise ValueError("Relevance-only selection does not reproduce ranked packing")
                    candidate_hits += len(query["gold"] & candidate_audit._covered(candidates))
                    packed_hits += len(query["gold"] & candidate_audit._covered(context))
                rows.append({"representation": representation, "relevance_weight": weight,
                             "candidate_gold_hits": candidate_hits, "packed_gold_hits": packed_hits,
                             "aggregate_retention": packed_hits / candidate_hits})
    finally:
        candidate_audit.COVERAGE_WEIGHT = original_weight
    return rows


def plot_budget(root: Path, contrasts: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.9, 2.25), layout="constrained")
    x = np.arange(len(BUDGETS))
    frozen = json.loads((root / "outputs/metrics/paper1_empirical_tradeoffs.json").read_text())
    series = [("Validation (development split)", "#24618d", "o", [
        {"mean_difference": row["difference_in_differences"], **row}
        for row in frozen["component_interaction"] if row["metric"] == "evidence_recall"]),
        ("Test (post-hoc replay)", "#b96027", "s", [row for row in contrasts
         if row["split"] == "test" and row["population"] == "standard" and row["contrast"] == "interaction_er"])]
    for index, (label, color, marker, estimates) in enumerate(series):
        estimates = sorted(estimates, key=lambda item: item["budget"])
        means = np.array([100 * e["mean_difference"] for e in estimates])
        lo = np.array([100 * e["ci95_lower"] for e in estimates])
        hi = np.array([100 * e["ci95_upper"] for e in estimates])
        positions = x + (-0.055 if index == 0 else 0.055)
        ax.errorbar(positions, means, yerr=[means - lo, hi - means], color=color, marker=marker,
                    linewidth=1.4, capsize=3, markersize=4.5, label=label)
    ax.axhline(0, color="#666666", linewidth=0.7, linestyle="--")
    ax.set_xticks(x, [f"{b:,}" for b in BUDGETS])
    ax.set_xlabel("Reader context budget (tokens)")
    ax.set_ylabel("Packed-ER interaction (pp)")
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlim(-0.22, 3.22)
    figure_dir = root / "paper/sn-article-template/figures"
    fig.savefig(figure_dir / "budget_interaction_robustness.pdf")
    fig.savefig(figure_dir / "budget_interaction_robustness.png", dpi=240)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/metrics/paper1_qasper_robustness_extension.json"
    all_cells, all_contrasts, all_rows, mapping_audits, counts = [], [], [], [], {}
    retention_rows = []
    sources = [Path(__file__).resolve(), root / "scripts/audit_candidate_to_context.py",
               root / "src/scirag/evaluation/evidence.py", root / "src/scirag/datasets/qasper.py",
               root / "outputs/metrics/paper1_empirical_tradeoffs.json"]
    for split, runs in RUNS.items():
        path = root / f"data/raw/qasper/{split}.json"
        populations, counts[split], audits = mapping_populations(path)
        mapping_audits.extend({"split": split, **row} for row in audits)
        sources.append(path)
        caches = {}
        for representation, run in runs.items():
            path = root / f"outputs/runs/{run}/predictions.jsonl"
            caches[representation] = load_candidates(path)
            sources.extend([path, path.with_name("config.yaml")])
        packed = {}
        for representation, cache in caches.items():
            for query_id in populations["standard"]:
                for budget in BUDGETS:
                    for policy, function in (("ranked", _pack_ranked), ("coverage", _pack_coverage)):
                        packed[representation, policy, budget, query_id] = function(cache[query_id]["results"], budget)
        for population, queries in populations.items():
            cells, contrasts, rows = evaluate(split, population, queries, caches, packed, populations["standard"])
            all_cells.extend(cells)
            all_contrasts.extend(contrasts)
            all_rows.extend(rows)
        if split == "validation":
            retention_rows = selector_retention(populations["standard"], caches)
        print(f"{split}: verified all four archived coverage budgets; mapping counts {counts[split]}", flush=True)
    frozen = json.loads((root / "outputs/metrics/paper1_empirical_tradeoffs.json").read_text())
    for original in frozen["component_interaction"]:
        contrast = "interaction_er" if original["metric"] == "evidence_recall" else "interaction_packed_ndcg"
        replay = next(row for row in all_contrasts if row["split"] == "validation"
                      and row["population"] == "standard" and row["budget"] == original["budget"]
                      and row["contrast"] == contrast)
        if abs(replay["mean_difference"] - original["difference_in_differences"]) > 1e-10:
            raise ValueError("Original validation factorial point estimate changed")
    protocol = {"created_at_utc": datetime.now(UTC).isoformat(), "analysis_status": "post-hoc robustness extension after test outcomes were observed",
                "budgets": BUDGETS, "candidate_k": 50, "relevance_weight": 0.75,
                "rank_constant": 60, "bootstrap_samples": SAMPLES, "seed": SEED,
                "bootstrap_unit": "source paper, paired across all four cells; query-weighted means",
                "intervals": "pointwise percentile 95% intervals; no multiplicity adjustment",
                "numpy_version": np.__version__, "external_api_calls": 0,
                "conservative_elements": "only uniquely matched normalized exact or contained spans; fuzzy, ambiguous and unmapped spans excluded; at least one retained span",
                "complete_queries": "every raw span maps uniquely via normalized exact or containment; at least one span",
                "frozen_replay_verified": "coverage ER and packed nDCG agree per query at all four budgets in both splits",
                "sources": [{"path": p.relative_to(root).as_posix(), "sha256": sha256(p)} for p in sources]}
    output.write_text(json.dumps({"protocol": protocol, "mapping_counts": counts,
                                  "selector_aggregate_retention": retention_rows, "cells": all_cells,
                                  "contrasts": all_contrasts}, indent=2) + "\n")
    write_csv(root / "outputs/tables/paper1_qasper_robustness_cells.csv", all_cells)
    write_csv(root / "outputs/tables/paper1_qasper_robustness_contrasts.csv", all_contrasts)
    write_csv(root / "outputs/tables/paper1_selector_aggregate_retention.csv", retention_rows)
    with (root / "outputs/metrics/paper1_qasper_robustness_queries.jsonl").open("w") as handle:
        for row in all_rows:
            handle.write(json.dumps(row) + "\n")
    with (root / "outputs/metrics/paper1_qasper_mapping_decisions.jsonl").open("w") as handle:
        for row in mapping_audits:
            handle.write(json.dumps(row) + "\n")
    lines = ["# QASPER post-hoc robustness extension", "", "Frozen candidate replay; no new retrieval or reader calls.",
             "20,000 paired source-paper bootstrap resamples, pointwise 95% percentile CIs.", "",
             "| Split | Population | Budget | Contrast | Estimate pp | 95% CI pp | Queries | Papers |",
             "|---|---|---:|---|---:|---|---:|---:|"]
    for row in all_contrasts:
        if row["contrast"] == "interaction_er" or (row["budget"] == 2048 and "er" in row["contrast"]):
            lines.append(f"| {row['split']} | {row['population']} | {row['budget']} | {row['contrast']} | "
                         f"{100*row['mean_difference']:+.2f} | [{100*row['ci95_lower']:+.2f}, {100*row['ci95_upper']:+.2f}] | "
                         f"{row['query_count']} | {row['paper_cluster_count']} |")
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    plot_budget(root, all_contrasts)
    manifest_paths = sources + [output, output.with_suffix(".md"),
        root / "outputs/tables/paper1_qasper_robustness_cells.csv",
        root / "outputs/tables/paper1_qasper_robustness_contrasts.csv",
        root / "outputs/tables/paper1_selector_aggregate_retention.csv",
        root / "outputs/metrics/paper1_qasper_robustness_queries.jsonl",
        root / "outputs/metrics/paper1_qasper_mapping_decisions.jsonl",
        root / "paper/sn-article-template/figures/budget_interaction_robustness.pdf",
        root / "paper/sn-article-template/figures/budget_interaction_robustness.png",
        root / "paper/sn-article-template/main.tex",
        root / "paper/sn-article-template/supplementary.tex",
        root / "tests/test_qasper_robustness_extension.py",
        root / "docs/paper1_robustness_extension_20261003.md",
        root / "docs/jiis_language_revision_20261003.md"]
    entries = [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                "sha256": sha256(p)} for p in sorted(set(manifest_paths))]
    snapshot = hashlib.sha256("".join(f"{e['sha256']}  {e['path']}\n" for e in entries).encode()).hexdigest()
    manifest = {"created_at_utc": datetime.now(UTC).isoformat(), "analysis_status": protocol["analysis_status"],
                "hash_algorithm": "sha256", "snapshot_sha256": snapshot, "file_count": len(entries),
                "files": entries}
    (root / "outputs/protocol/paper1_robustness_extension_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
