"""Independently check saved supplemental arrays, aggregates and source immutability."""
import csv
import json

from common import OUT, ROOT, BUDGETS, file_sha, read, write
import numpy as np
from scripts.audit_candidate_to_context import load_mapped_answerable_queries
from scripts.audit_qasper_robustness_extension import bootstrap


def main():
    checked = 0
    paths = [OUT / "offline_sensitivity/manifest.json", OUT / "true_depth/manifest.json", OUT / "peerqa_factorial/manifest.json"]
    for path in paths:
        manifest = read(path)
        hashes = manifest.get("source_sha256", manifest.get("frozen_sources_sha256", {}))
        for name, expected in hashes.items():
            assert file_sha(ROOT / name) == expected, name
            checked += 1
    depth = list(csv.DictReader((OUT / "true_depth/results.csv").open()))
    incremental, replay_checks = [], 0
    for split in ("validation", "test"):
        arrays = {rep: np.load(OUT / f"true_depth/{split}_{rep}_scores.npz") for rep in ("fixed", "sciunit")}
        query_ids = arrays["fixed"]["query_ids"].tolist()
        queries = load_mapped_answerable_queries(ROOT / f"data/raw/qasper/{split}.json")
        values, labels = [], []
        for rep, data in arrays.items():
            assert data["query_ids"].tolist() == query_ids
            assert np.isfinite(data["values"]).all()
            assert ((data["values"] >= 0) & (data["values"] <= 1)).all()
            for a, k in enumerate((5, 10, 20, 30, 40, 50, 100, 200)):
                for b, budget in enumerate(BUDGETS):
                    row = next(r for r in depth if r["split"] == split and int(r["k"]) == k and int(r["budget"]) == budget)
                    for i, metric in enumerate(("ranked_er", "coverage_er", "ranked_ndcg", "coverage_ndcg", "candidate_er")):
                        assert abs(data["values"][:, a, b, i].mean() - float(row[rep + "_" + metric])) < 1e-12
                        replay_checks += 1
            for a, k in ((6, 100), (7, 200)):
                for b, budget in enumerate(BUDGETS):
                    values.append(data["values"][:, a, b, 1] - data["values"][:, 5, b, 1])
                    labels.append({"split": split, "representation": rep, "k": k, "reference_k": 50, "budget": budget})
        estimates = bootstrap(np.column_stack(values), query_ids, queries)
        incremental.extend({**label, **estimate} for label, estimate in zip(labels, estimates))
    target = OUT / "true_depth/incremental_vs_k50.csv"
    with target.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(incremental[0])); writer.writeheader(); writer.writerows(incremental)
    sensitivity = list(csv.DictReader((OUT / "offline_sensitivity/sensitivity_surfaces.csv").open()))
    assert len(sensitivity) == 208 and len(depth) == 64
    for row in sensitivity:
        if float(row["lambda"]) == 1:
            assert abs(float(row["interaction_er_mean_difference"])) < 1e-12
        if row["lambda"] == "0.75" and row["k"] == "50":
            other = next(r for r in depth if all(r[k] == row[k] for k in ("split", "budget", "k")))
            for metric in ("fixed_coverage_er", "sciunit_coverage_er", "interaction_er_mean_difference"):
                assert abs(float(row[metric]) - float(other[metric])) < 1e-12
    report = {"frozen_file_hashes_checked": checked, "depth_aggregate_cells_recomputed": replay_checks,
              "lambda_budget_rows": len(sensitivity), "actual_depth_rows": len(depth),
              "k50_agrees_across_independent_replays": True, "lambda_one_interaction_zero": True,
              "new_provider_calls": 0, "paired_incremental_depth_contrasts": len(incremental)}
    write(OUT / "offline_verification.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
