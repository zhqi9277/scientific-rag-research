"""Verify the main-text packing cases from the numeric replay records."""

import argparse
import json
from pathlib import Path

from scripts.audit_candidate_to_context import _covered, _pack_coverage, _pack_ranked
from scripts.reproduce_tables import ROOT, load_split


def reproduce(data: Path) -> dict:
    reference = json.loads((data / "case_reference.json").read_text(encoding="utf-8"))
    populations, caches = load_split(data, "test")
    scores = {}
    import csv

    with (data / "paired_outcomes.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["budget"]) == reference["budget"]:
                scores[row["query_id"], row["metric"]] = {
                    "fixed": float(row["fixed"]), "sciunit": float(row["structured"]),
                }
    verified = {}
    for query_id, expected in reference["cases"].items():
        gold = populations["standard"][query_id]["gold"]
        if gold != {str(element["code"]) for element in expected["gold_elements"]}:
            raise ValueError(f"Gold membership mismatch: {query_id}")
        candidates = caches["sciunit"][query_id]["results"]
        candidate_ranks = [unit["rank"] for unit in candidates if gold.intersection(map(str, unit["element_ids"]))]
        if candidate_ranks != expected["gold_unit_ranks"]:
            raise ValueError(f"Gold-bearing candidate mismatch: {query_id}")
        actual = {}
        for name, packer in (("ranked", _pack_ranked), ("coverage", _pack_coverage)):
            selected = packer(candidates, reference["budget"])
            result = {
                "ranks": [unit["rank"] for unit in selected],
                "tokens": sum(unit["token_count"] for unit in selected),
                "gold_hits": len(gold & _covered(selected)),
                "prefix_tokens": [
                    sum(unit["token_count"] for unit in selected[:count])
                    for count in range(1, len(selected) + 1)
                ],
            }
            if result != expected[name]:
                raise ValueError(f"Packing mismatch: {query_id}/{name}")
            actual[name] = result
        for metric, values in expected["archived_qa_scores"].items():
            if scores[query_id, metric] != values:
                raise ValueError(f"Archived score mismatch: {query_id}/{metric}")
        actual["archived_qa_scores"] = expected["archived_qa_scores"]
        verified[query_id] = actual
    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    verified = reproduce(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(verified, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(f"Verified {len(verified)} cases against the archived memberships, costs, and scores.")


if __name__ == "__main__":
    main()
