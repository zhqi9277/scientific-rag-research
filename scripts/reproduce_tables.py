"""Rebuild reported Paper 1 estimates from the included offline replay data."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from math import isclose
from pathlib import Path

from scripts.analyze_empirical_tradeoffs import _cluster_bootstrap_mean
from scripts.audit_candidate_to_context import _pack_coverage, _pack_ranked
from scripts.audit_qasper_robustness_extension import BUDGETS, evaluate, write_csv

ROOT = Path(__file__).resolve().parents[1]
POPS = ("standard", "conservative_elements", "complete_queries")


def load_split(data, split):
    populations = {population: {} for population in POPS}
    caches = {"fixed": {}, "sciunit": {}}
    with gzip.open(data / f"qasper_factorial_{split}.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            query = row["query_id"]
            if query in populations["standard"]:
                raise ValueError(f"Duplicate query in {split}: {query}")
            shared = {"query_id": query, "document_id": row["document_id"]}
            populations["standard"][query] = {**shared, "gold": set(map(str, row["standard_gold"]))}
            conservative = {**shared, "gold": set(map(str, row["conservative_gold"]))}
            if conservative["gold"]:
                populations["conservative_elements"][query] = conservative
            if row["complete_query"]:
                populations["complete_queries"][query] = conservative
            for arm, payload in row["arms"].items():
                caches[arm][query] = {
                    "results": [
                        {"unit_id": unit, "rank": rank, "token_count": cost, "element_ids": element_ids}
                        for unit, rank, cost, element_ids in payload["candidates"]
                    ],
                    "stored": {int(budget): metrics for budget, metrics in payload["archived_coverage"].items()},
                }
    return populations, caches


def check_rows(actual, expected, identity):
    def index(rows):
        indexed = {tuple(row[key] for key in identity): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"Duplicate keys for {identity}")
        return indexed

    actual_rows, expected_rows = index(actual), index(expected)
    if actual_rows.keys() != expected_rows.keys():
        raise ValueError(f"Reference keys disagree for {identity}")
    for key, expected_row in expected_rows.items():
        actual_row = actual_rows[key]
        for field, value in expected_row.items():
            observed = actual_row[field]
            if isinstance(value, float):
                if isclose(observed, value, rel_tol=0.0, abs_tol=1e-10):
                    continue
            elif observed == value:
                continue
            raise ValueError(f"{key}/{field}: expected {value}, obtained {observed}")


def factorial_tables(data):
    reference = json.loads((data / "factorial_reference.json").read_text(encoding="utf-8"))
    cells, contrasts = [], []
    for split in ("validation", "test"):
        populations, caches = load_split(data, split)
        standard = populations["standard"]
        packed = {}
        for arm, cache in caches.items():
            for query, values in cache.items():
                for budget in BUDGETS:
                    packed[arm, "ranked", budget, query] = _pack_ranked(values["results"], budget)
                    packed[arm, "coverage", budget, query] = _pack_coverage(values["results"], budget)
        for population, queries in populations.items():
            split_cells, split_contrasts, _ = evaluate(split, population, queries, caches, packed, standard)
            cells.extend(split_cells)
            contrasts.extend(split_contrasts)
    check_rows(cells, reference["cells"], ("split", "population", "budget", "arm"))
    check_rows(contrasts, reference["contrasts"], ("split", "population", "budget", "contrast"))
    return cells, contrasts


def paired_table(data):
    reference = json.loads((data / "paired_reference.json").read_text(encoding="utf-8"))
    expected = [
        {"comparison": comparison, "budget": int(budget), "metric": metric, **stats}
        for comparison, budgets in reference.items()
        for budget, metrics in budgets.items()
        for metric, stats in metrics.items()
    ]
    deltas, clusters = defaultdict(dict), defaultdict(dict)
    with (data / "paired_outcomes.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["comparison"], int(row["budget"]), row["metric"])
            query = row["query_id"]
            if query in deltas[key]:
                raise ValueError(f"Duplicate paired outcome: {key}/{query}")
            deltas[key][query] = float(row["structured"]) - float(row["fixed"])
            clusters[key][query] = row["document_id"]
    observed = []
    for comparison, budget, metric in sorted(deltas):
        key = (comparison, budget, metric)
        stats = _cluster_bootstrap_mean(
            deltas[key], clusters[key], seed=42 + budget + sum(map(ord, metric))
        )
        observed.append({"comparison": comparison, "budget": budget, "metric": metric, **stats})
    check_rows(observed, expected, ("comparison", "budget", "metric"))
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "replay")
    parser.add_argument("--output", type=Path, required=True, help="new directory for generated tables")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    cells, contrasts = factorial_tables(args.data)
    paired = paired_table(args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "factorial_cells.csv", cells)
    write_csv(args.output / "factorial_contrasts.csv", contrasts)
    write_csv(args.output / "paired_outcomes.csv", paired)
    print(f"Verified {len(cells)} factorial cells, {len(contrasts)} factorial contrasts, "
          f"and {len(paired)} paired contrasts against the archived reference.")


if __name__ == "__main__":
    main()
