"""Replay QASPER packing on archived candidate prefixes for the major revision."""

import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.audit_candidate_to_context import (
    _covered,
    _pack_coverage,
    _pack_ranked,
    _packed_metrics,
)
from scripts.audit_qasper_robustness_extension import bootstrap
from scripts.reproduce_tables import ROOT, load_split

BUDGET = 2048
SETTINGS = [(50, i / 20) for i in range(21)] + [(k, 0.75) for k in (5, 10, 20, 30, 40)]


def run(data: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for split in ("validation", "test"):
        populations, caches = load_split(data, split)
        queries = populations["standard"]
        ids = sorted(queries)
        for k, weight in SETTINGS:
            row = {"split": split, "k": k, "weight": weight, "budget": BUDGET}
            changes = {}
            for representation, cache in caches.items():
                scores = []
                for query_id in ids:
                    archived = cache[query_id]
                    candidates = archived["results"][:k]
                    gold = queries[query_id]["gold"]
                    ranked = _pack_ranked(candidates, BUDGET)
                    coverage = _pack_coverage(candidates, BUDGET, weight=weight)
                    if weight == 1 and coverage != ranked:
                        raise ValueError(f"Relevance-only replay disagrees with ranked: {query_id}")
                    ranked_metrics = _packed_metrics(gold, candidates, ranked)
                    coverage_metrics = _packed_metrics(gold, candidates, coverage)
                    if k == 50 and weight == 0.75:
                        saved = archived["stored"][BUDGET]
                        for metric, key in (("packed_er", "evidence_recall"), ("packed_ndcg", "ndcg")):
                            if abs(coverage_metrics[metric] - saved[key]) > 1e-10:
                                raise ValueError(f"Frozen replay mismatch: {split}/{representation}/{query_id}/{metric}")
                    scores.append([
                        len(gold & _covered(candidates)) / len(gold),
                        ranked_metrics["packed_er"],
                        coverage_metrics["packed_er"],
                        ranked_metrics["packed_ndcg"],
                        coverage_metrics["packed_ndcg"],
                        sum(unit["token_count"] for unit in coverage),
                    ])
                scores = np.asarray(scores)
                changes[representation] = scores[:, [2, 4]] - scores[:, [1, 3]]
                for metric, mean in zip(
                    ("candidate_er", "ranked_er", "coverage_er", "ranked_ndcg", "coverage_ndcg", "coverage_tokens"),
                    scores.mean(axis=0),
                    strict=True,
                ):
                    row[f"{representation}_{metric}"] = float(mean)
            interaction = changes["sciunit"] - changes["fixed"]
            contrasts = np.hstack((changes["fixed"], changes["sciunit"], interaction))
            labels = ("fixed_er", "fixed_ndcg", "sciunit_er", "sciunit_ndcg", "interaction_er", "interaction_ndcg")
            for label, stats in zip(labels, bootstrap(contrasts, ids, queries), strict=True):
                for key in ("mean_difference", "ci95_lower", "ci95_upper"):
                    row[f"{label}_{key}"] = stats[key]
                row["queries"] = stats["query_count"]
                row["papers"] = stats["paper_cluster_count"]
            rows.append(row)
        print(f"{split}: replayed {len(SETTINGS)} settings for {len(ids)} queries", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
