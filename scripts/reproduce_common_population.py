"""Post-hoc QASPER population sensitivity from frozen paired scores; no API calls."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from scripts.analyze_empirical_tradeoffs import _cluster_bootstrap_mean

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("evidence_recall", "citation_f1", "answer_f1")
SEED = 20261204


def index_scores(rows):
    scores = defaultdict(dict)
    documents = {}
    for row in rows:
        if row["comparison"] != "QASPER test QA: SciUnit − Fixed":
            continue
        metric, query = row["metric"], row["query_id"]
        if metric not in METRICS:
            continue
        key = (int(row["budget"]), metric)
        if query in scores[key]:
            raise ValueError(f"Duplicate observation: {key}/{query}")
        previous = documents.setdefault(query, row["document_id"])
        if previous != row["document_id"]:
            raise ValueError(f"Document identity changes: {query}")
        scores[key][query] = (float(row["fixed"]), float(row["structured"]))
    budgets = sorted({key[0] for key in scores})
    if not budgets or any((b, m) not in scores for b in budgets for m in METRICS):
        raise ValueError("Missing metric/budget panel")
    return scores, documents, budgets


def analyze(rows, *, samples=20000):
    scores, documents, budgets = index_scores(rows)
    per_budget = {b: set.intersection(*(set(scores[b, m]) for m in METRICS)) for b in budgets}
    all_budgets = set.intersection(*per_budget.values())
    if not all_budgets:
        raise ValueError("Empty joint population")
    results, populations = [], {}
    for budget in budgets:
        for metric in METRICS:
            native = set(scores[budget, metric])
            for scope, selected in (("original_metric", native),
                                    ("common_within_budget", per_budget[budget]),
                                    ("common_all_budgets", all_budgets)):
                ids = sorted(selected)
                population_key = f"{scope}/{budget}/{metric}"
                populations[population_key] = ids
                differences = {q: scores[budget, metric][q][1] - scores[budget, metric][q][0] for q in ids}
                stats = _cluster_bootstrap_mean(differences, {q: documents[q] for q in ids},
                                                seed=SEED + budget + sum(map(ord, metric)), samples=samples)
                results.append({"population": scope, "budget": budget, "metric": metric,
                                "fixed_mean": sum(scores[budget, metric][q][0] for q in ids) / len(ids),
                                "structured_mean": sum(scores[budget, metric][q][1] for q in ids) / len(ids),
                                **stats, "excluded_from_metric_population": len(native - selected),
                                "population_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()})
    return results, populations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/replay/paired_outcomes.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    with args.input.open(newline="") as handle:
        results, populations = analyze(list(csv.DictReader(handle)))
    reference = json.loads((args.input.parent / "paired_reference.json").read_text())
    for row in results:
        if row["population"] == "original_metric":
            old = reference["QASPER test QA: SciUnit − Fixed"][str(row["budget"])][row["metric"]]
            if abs(row["mean"] - old["mean"]) > 1e-12 or row["query_count"] != old["query_count"]:
                raise ValueError("Frozen reference population or point estimate changed")
    args.output.mkdir(parents=True)
    with (args.output / "common_population.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    metadata = {"input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                "scope": "post-hoc population sensitivity; frozen scores; no tuning or new generation",
                "resampling": "paired source-paper cluster bootstrap; query-weighted mean; pointwise 95% CI",
                "seed": SEED, "bootstrap_samples": 20000,
                "population_definitions": {
                    "original_metric": "each archived metric's own eligible paired queries",
                    "common_within_budget": "intersection of ER, citation F1 and Answer F1 eligibility at each budget",
                    "common_all_budgets": "intersection of the three metrics at every recorded budget"},
                "query_ids": populations}
    (args.output / "common_population_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps([r for r in results if r["budget"] == 2048], indent=2))


if __name__ == "__main__":
    main()
