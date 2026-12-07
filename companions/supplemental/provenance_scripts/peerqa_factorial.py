"""Offline same-Direct-SciUnit representation-by-packing replay on PeerQA."""
import csv
import json

from common import OUT, ROOT, BUDGETS, file_sha, jsonl, write
import numpy as np
from scripts.audit_candidate_to_context import _pack_ranked, _pack_coverage, _packed_metrics
from scripts.audit_qasper_robustness_extension import bootstrap


def main():
    output = OUT / "peerqa_factorial"
    output.mkdir(exist_ok=True)
    if (output / "contrasts.csv").exists():
        raise FileExistsError("Preserve completed replay")
    run = ROOT / "outputs/runs/paper1_peerqa_external_strong_baselines"
    saved = jsonl(run / "predictions.jsonl")
    queries = {r["query_id"]: {"document_id": r["document_id"]} for r in saved}
    ids = [r["query_id"] for r in saved]
    maps, sources = {}, {str((run / "predictions.jsonl").relative_to(ROOT)): file_sha(run / "predictions.jsonl")}
    for rep in ("fixed", "sciunit"):
        path = run / f"indexes/{rep}/dense/units.json"
        maps[rep] = {u["id"]: u for u in json.loads(path.read_text())}
        sources[str(path.relative_to(ROOT))] = file_sha(path)
    cells, contrasts, checks, detail = [], [], 0, []
    for budget in BUDGETS:
        scores = {}
        for rep, original_arm in (("fixed", "fixed_hybrid"), ("sciunit", "direct_sciunit")):
            for packing in ("ranked", "coverage"):
                values = []
                for row in saved:
                    candidate = [{"unit_id": uid, "rank": n + 1, "token_count": maps[rep][uid]["token_count"],
                                  "element_ids": maps[rep][uid]["element_ids"]}
                                 for n, uid in enumerate(row["ranking_unit_ids"][original_arm])]
                    selected = (_pack_ranked if packing == "ranked" else _pack_coverage)(candidate, budget)
                    result = _packed_metrics(set(row["gold_element_ids"]), candidate, selected)
                    if packing == "coverage":
                        for fresh, old in (("packed_er", "evidence_recall"), ("packed_ndcg", "ndcg")):
                            assert abs(result[fresh] - row["metrics"][original_arm][str(budget)][old]) < 1e-10, (rep, budget, fresh)
                            checks += 1
                    values.append([result["packed_er"], result["packed_ndcg"]])
                    detail.append({"query_id": row["query_id"], "document_id": row["document_id"],
                                   "arm": rep + "_" + packing, "budget": budget, **result})
                scores[rep + "_" + packing] = np.asarray(values)
                means = scores[rep + "_" + packing].mean(axis=0)
                cells.append({"arm": rep + "_" + packing, "budget": budget, "packed_er": means[0], "packed_ndcg": means[1], "queries": len(ids)})
        interaction = scores["sciunit_coverage"] - scores["sciunit_ranked"] - scores["fixed_coverage"] + scores["fixed_ranked"]
        delta = scores["sciunit_coverage"] - scores["fixed_coverage"]
        estimates = bootstrap(np.hstack([interaction, delta]), ids, queries)
        for name, estimate in zip(("interaction_er", "interaction_ndcg", "coverage_delta_er", "coverage_delta_ndcg"), estimates):
            contrasts.append({"budget": budget, "contrast": name, **estimate})
    for name, rows in (("cells", cells), ("contrasts", contrasts), ("query_scores", detail)):
        with (output / (name + ".csv")).open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write(output / "manifest.json", {"query_count": len(ids), "papers": len({q["document_id"] for q in queries.values()}),
          "frozen_metric_checks": checks, "new_provider_calls": 0, "frozen_sources_sha256": sources,
          "same_pipeline_identity": "Direct SciUnit vs Fixed, each ranked and coverage; no Atomic substitution",
          "scope": "Post-hoc retrieval-only external replay; no reference answers or new answer metrics inferred"})
    print(json.dumps(contrasts, indent=2))


if __name__ == "__main__":
    main()
