"""Project the recorded Paper 1 experiments onto text-free replay inputs."""

import argparse
import gzip
import json
from pathlib import Path

from scirag.datasets import QASPERLoader
from scripts.analyze_empirical_tradeoffs import (
    LITQA2_QA_ARMS,
    QASPER_QA_ARMS,
    _finite,
    _prediction_metrics,
)
from scripts.audit_qasper_robustness_extension import BUDGETS, RUNS, load_candidates

QASPER = "QASPER test QA: SciUnit − Fixed"
PEERQA = "PeerQA: Atomic − Fixed"
LITQA2 = "LitQA2: SciUnit − Fixed"


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def stage_factorial(root, destination, archived):
    mappings = list(read_jsonl(root / "outputs/metrics/paper1_qasper_mapping_decisions.jsonl"))
    for split, arms in RUNS.items():
        caches = {
            arm: load_candidates(root / f"outputs/runs/{run_id}/predictions.jsonl")
            for arm, run_id in arms.items()
        }
        path = destination / f"qasper_factorial_{split}.jsonl.gz"
        with path.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as handle:
            for row in mappings:
                if row["split"] != split or not row["standard_gold"]:
                    continue
                query_id = row["query_id"]
                element_codes = {}

                def encode_elements(ids):
                    return [element_codes.setdefault(element, len(element_codes)) for element in ids]

                record = {
                    "query_id": query_id,
                    "document_id": row["document_id"],
                    "standard_gold": encode_elements(row["standard_gold"]),
                    "conservative_gold": encode_elements(row["conservative_gold"]),
                    "complete_query": row["complete_query"],
                    "arms": {},
                }
                for arm, cache in caches.items():
                    source = cache[query_id]
                    unit_codes = {}
                    candidates = []
                    for candidate in source["results"]:
                        unit_id = candidate["unit_id"]
                        candidates.append([
                            unit_codes.setdefault(unit_id, len(unit_codes)),
                            candidate["rank"],
                            candidate["token_count"],
                            encode_elements(candidate["element_ids"]),
                        ])
                    record["arms"][arm] = {
                        "candidates": candidates,
                        "archived_coverage": {
                            budget: {
                                metric: source["stored"][budget][metric]
                                for metric in ("evidence_recall", "ndcg")
                            }
                            for budget in BUDGETS
                        },
                    }
                handle.write((json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8"))
        print(f"Staged {split} replay inputs", flush=True)
    write_json(destination / "factorial_reference.json",
               {key: archived[key] for key in ("cells", "contrasts")})


def qa_scores(root, arms, dataset, answerable=None, mapped=None):
    fixed, fixed_clusters = _prediction_metrics(root / arms["Fixed Hybrid"] / "predictions.jsonl")
    sciunit, _ = _prediction_metrics(root / arms["Direct SciUnit"] / "predictions.jsonl")
    metrics = ("answer_f1", "citation_f1", "evidence_recall") if dataset == QASPER else (
        "evidence_recall", "mc_accuracy"
    )
    for query_id, budget in sorted(fixed.keys() & sciunit.keys()):
        if answerable is not None and query_id not in answerable:
            continue
        base = fixed[query_id, budget]
        treatment = sciunit[query_id, budget]
        for metric in metrics:
            if mapped is not None and metric in {"citation_f1", "evidence_recall"} and query_id not in mapped:
                continue
            if metric in {"answer_f1", "citation_f1"} and any(
                float(values.get("qa_request_failed", 0) or 0) != 0 for values in (base, treatment)
            ):
                continue
            if _finite(base.get(metric)) and _finite(treatment.get(metric)):
                yield [dataset, budget, metric, query_id, fixed_clusters[query_id], base[metric], treatment[metric]]


def peerqa_scores(root):
    for row in read_jsonl(root / "outputs/metrics/paper1_peerqa_external_strong_baselines_queries.jsonl"):
        methods = row["metrics"]
        for budget in BUDGETS:
            base = methods["fixed_hybrid"][str(budget)]
            treatment = methods["sciunit_atomic_coherence"][str(budget)]
            yield [PEERQA, budget, "evidence_recall", row["query_id"], row["document_id"],
                   base["evidence_recall"], treatment["evidence_recall"]]


def stage_paired_scores(root, destination):
    import csv

    queries = QASPERLoader().load(root / "data/raw/qasper", "test").queries
    answerable = {query.id for query in queries if query.answer not in (None, "", "unanswerable")}
    mapped = {query.id for query in queries if query.id in answerable and query.gold_element_ids}
    with (destination / "paired_outcomes.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["comparison", "budget", "metric", "query_id", "document_id", "fixed", "structured"])
        writer.writerows(qa_scores(root, QASPER_QA_ARMS, QASPER, answerable, mapped))
        writer.writerows(peerqa_scores(root))
        writer.writerows(qa_scores(root, LITQA2_QA_ARMS, LITQA2))
    archived = json.loads((root / "outputs/metrics/paper1_empirical_tradeoffs.json").read_text())
    metrics = {
        QASPER: ("answer_f1", "citation_f1", "evidence_recall"),
        PEERQA: ("evidence_recall",),
        LITQA2: ("evidence_recall", "mc_accuracy"),
    }
    reference = {
        comparison: {
            str(budget): {metric: archived["budget_effects"][comparison]["by_budget"][str(budget)][metric]
                          for metric in selected_metrics}
            for budget in BUDGETS
        }
        for comparison, selected_metrics in metrics.items()
    }
    write_json(destination / "paired_reference.json", reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archived = json.loads(
        (args.archive_root / "outputs/metrics/paper1_qasper_robustness_extension.json").read_text()
    )
    stage_factorial(args.archive_root, args.output, archived)
    stage_paired_scores(args.archive_root, args.output)


if __name__ == "__main__":
    main()
