"""Extend lambda and fixed-ranking K sensitivity to all four budgets, offline."""
import csv
import time
from common import OUT, ROOT, BUDGETS, file_sha, write

import numpy as np

from scripts.audit_candidate_to_context import _pack_ranked, _pack_coverage, _packed_metrics, load_mapped_answerable_queries
from scripts.audit_qasper_robustness_extension import RUNS, load_candidates, bootstrap



def main():
    output = OUT / "offline_sensitivity"
    output.mkdir(exist_ok=True)
    if (output / "sensitivity_surfaces.csv").exists():
        raise FileExistsError("Preserve completed results")
    settings = [(50, n / 20) for n in range(21)] + [(k, .75) for k in (5, 10, 20, 30, 40)]
    rows, checks, sources = [], 0, {}
    started = time.monotonic()
    for split, runs in RUNS.items():
        path = ROOT / f"data/raw/qasper/{split}.json"
        queries = load_mapped_answerable_queries(path)
        ids = sorted(queries)
        caches = {rep: load_candidates(ROOT / f"outputs/runs/{run}/predictions.jsonl") for rep, run in runs.items()}
        sources[str(path.relative_to(ROOT))] = file_sha(path)
        for run in runs.values():
            p = ROOT / f"outputs/runs/{run}/predictions.jsonl"
            sources[str(p.relative_to(ROOT))] = file_sha(p)
        for budget in BUDGETS:
            cells, all_contrasts = [], []
            for k, weight in settings:
                changes, means = {}, {}
                for representation, cache in caches.items():
                    scores = []
                    for qid in ids:
                        candidate = cache[qid]["results"][:k]
                        gold = queries[qid]["gold"]
                        ranked = _pack_ranked(candidate, budget)
                        coverage = _pack_coverage(candidate, budget, weight=weight)
                        if weight == 1:
                            assert coverage == ranked
                        a, b = [_packed_metrics(gold, candidate, selected) for selected in (ranked, coverage)]
                        if k == 50 and weight == .75:
                            for new, old in (("packed_er", "evidence_recall"), ("packed_ndcg", "ndcg")):
                                assert abs(b[new] - cache[qid]["stored"][budget][old]) < 1e-10
                                checks += 1
                        used = sum(c["token_count"] for c in coverage)
                        assert used <= budget
                        scores.append([a["packed_er"], b["packed_er"], a["packed_ndcg"], b["packed_ndcg"], used])
                    scores = np.asarray(scores)
                    changes[representation] = scores[:, [1, 3]] - scores[:, [0, 2]]
                    means[representation] = scores.mean(axis=0)
                contrast = np.hstack([changes["fixed"], changes["sciunit"], changes["sciunit"] - changes["fixed"]])
                all_contrasts.append(contrast)
                cell = {"split": split, "budget": budget, "k": k, "lambda": weight,
                        "queries": len(ids), "papers": len({queries[q]["document_id"] for q in ids})}
                for rep in caches:
                    for metric, value in zip(("ranked_er", "coverage_er", "ranked_ndcg", "coverage_ndcg", "payload_tokens"), means[rep]):
                        cell[rep + "_" + metric] = float(value)
                cells.append(cell)
            matrix = np.hstack(all_contrasts)
            estimates = bootstrap(matrix, ids, queries)
            for i, cell in enumerate(cells):
                for j, name in enumerate(("fixed_delta_er", "fixed_delta_ndcg", "sciunit_delta_er", "sciunit_delta_ndcg", "interaction_er", "interaction_ndcg")):
                    for key in ("mean_difference", "ci95_lower", "ci95_upper"):
                        cell[name + "_" + key] = estimates[i * 6 + j][key]
                rows.append(cell)
            np.savez_compressed(output / f"{split}_{budget}_paired_deltas.npz", values=matrix, query_ids=ids)
            print(f"{split}: budget {budget}, {len(settings)} settings complete", flush=True)
    with (output / "sensitivity_surfaces.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write(output / "manifest.json", {"rows": len(rows), "settings_per_budget_split": len(settings),
          "all_four_budgets": list(BUDGETS), "frozen_query_metric_checks": checks,
          "source_sha256": sources, "provider_calls": 0, "frozen_inputs_modified": False,
          "runtime_seconds": time.monotonic() - started, "kind": "post-hoc fixed-ranking assembly sensitivity; not new retrieval rankings"})
    print(f"Completed {len(rows)} rows; {checks} frozen metrics verified.", flush=True)


if __name__ == "__main__":
    main()
