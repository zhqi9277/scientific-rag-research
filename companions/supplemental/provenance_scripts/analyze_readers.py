"""Evaluate new readers separately; never mix them with historical provider scores."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from common import OUT, ROOT, file_sha, jsonl, read, write
import numpy as np
from scirag.evaluation.qa import token_f1, parse_attribution_response, attribution_metrics
from scripts.audit_qasper_robustness_extension import bootstrap
from reader_run import request_for, path_for, protocol


def multireference_f1(answer, references):
    values = []
    for reference in references:
        target = reference.strip().casefold()
        if target in {"true", "false", "yes", "no"}:
            match = re.match(r"^\s*(yes|true|no|false)\b", answer, re.I)
            prediction = ("true" if match[1].lower() in {"yes", "true"} else "false") if match else answer
            reference = "true" if target in {"yes", "true"} else "false"
        else:
            prediction = answer
        values.append(token_f1(prediction, reference))
    return max(values, default=0.0)


def save_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def evaluate(item, model, p, reference, cache):
    request = request_for(item, model, p)
    path = path_for(request)
    if not path.exists():
        return None
    if path not in cache:
        cache[path] = read(path)
    response = cache[path]
    if response["returned_model"] != model:
        return None
    content = response["raw_response"]["choices"][0]["message"].get("content")
    if not isinstance(content, str):
        return None
    parsed = parse_attribution_response(content)
    valid = [label for label in parsed.citation_labels if label in item["citation_map"]]
    cited = {eid for label in valid for eid in item["citation_map"][label]["element_ids"]}
    row = {"query_id": item["query_id"], "document_id": item["document_id"], "arm": item["arm"],
           "model": model, "answer_f1": token_f1(parsed.answer, reference["first_reference"]),
           "multireference_boolean_f1": multireference_f1(parsed.answer, reference["all_references"]),
           "citation_f1": attribution_metrics(reference["gold_element_ids"], cited)["citation_f1"] if reference["gold_element_ids"] and item["arm"] not in {"gold_evidence", "no_context"} else None,
           "packed_er": item.get("replayed_metrics", {}).get("packed_er") if item.get("replayed_metrics") else None,
           "mapped_gold": bool(reference["gold_element_ids"]), "format_flagged": bool(response["format_flags"]),
           "raw_answer": content, "parsed_answer": parsed.answer,
           "cited_element_ids": sorted(cited), "response_path": str(path.relative_to(OUT)),
           "source_payload_tokens": item["source_payload_tokens"],
           "rendered_context_tokens": item.get("rendered_context_tokens"),
           "reader_seconds": response["elapsed_seconds"], "phase_first_called": response["phase_first_called"]}
    return row


def main(phase):
    output = OUT / ("reader_analysis" if phase == "core" else "diagnostic_analysis")
    output.mkdir(exist_ok=True)
    if (output / "summary.json").exists():
        raise FileExistsError("Preserve completed analysis")
    p = protocol()
    references = {r["query_id"]: r for r in jsonl(OUT / "reader_private_references.jsonl")}
    source = jsonl(OUT / ("reader_inputs.jsonl" if phase == "core" else "diagnostic_inputs.jsonl"))
    inputs = [i for i in source if "item_id" in i]
    cache, rows, missing = {}, [], []
    for item in inputs:
        for model in p["models"]:
            result = evaluate(item, model, p, references[item["query_id"]], cache)
            if result is None:
                missing.append({"item_id": item["item_id"], "model": model})
            else:
                rows.append(result)
    if missing:
        write(output / "missing_responses.json", missing)
        raise RuntimeError(f"{len(missing)} responses missing; resume before final aggregation")
    scores = {(r["query_id"], r["arm"], r["model"]): r for r in rows}
    arms = list(p["arms"]) if phase == "core" else ["no_context", "gold_evidence"]
    if phase == "core":
        query_ids = sorted(references)
    else:
        query_ids = sorted({i["query_id"] for i in inputs if i["arm"] == "gold_evidence"})
        # Compare the diagnostic controls on the same eligible questions.
        for item in jsonl(OUT / "reader_inputs.jsonl"):
            if item["query_id"] in query_ids:
                for model in p["models"]:
                    scores[item["query_id"], item["arm"], model] = evaluate(item, model, p, references[item["query_id"]], cache)
        arms += list(p["arms"])
    clusters = {qid: {"document_id": references[qid]["document_id"]} for qid in query_ids}
    cells, contrasts = [], []
    for model in p["models"]:
        for arm in arms:
            selected = [scores[qid, arm, model] for qid in query_ids]
            assert all(selected)
            mapped = [r for r in selected if r["mapped_gold"]]
            cells.append({"model": model, "arm": arm, "queries": len(selected),
                          "papers": len({r["document_id"] for r in selected}),
                          "answer_f1": float(np.mean([r["answer_f1"] for r in selected])),
                          "multireference_boolean_f1": float(np.mean([r["multireference_boolean_f1"] for r in selected])),
                          "citation_f1_mapped": float(np.mean([r["citation_f1"] for r in mapped])) if mapped and mapped[0]["citation_f1"] is not None else None,
                          "mapped_queries": len(mapped), "flagged_outputs": sum(r["format_flagged"] for r in selected)})
        definitions = [("sciunit_coverage-fixed_coverage", {"sciunit_coverage": 1, "fixed_coverage": -1}),
                       ("sciunit_coverage-lexical_hybrid", {"sciunit_coverage": 1, "lexical_hybrid": -1}),
                       ("sciunit_coverage-native_auto_merge", {"sciunit_coverage": 1, "native_auto_merge": -1}),
                       ("representation_packing_interaction", {"sciunit_coverage": 1, "sciunit_ranked": -1, "fixed_coverage": -1, "fixed_ranked": 1})]
        if phase == "diagnostics":
            definitions = [("gold_evidence-" + arm, {"gold_evidence": 1, arm: -1}) for arm in ("no_context", "fixed_coverage", "sciunit_coverage", "lexical_hybrid", "native_auto_merge")]
        for metric in ("answer_f1", "multireference_boolean_f1", "citation_f1"):
            eligible = query_ids if metric != "citation_f1" else [q for q in query_ids if references[q]["gold_element_ids"]]
            if phase == "diagnostics" and metric == "citation_f1":
                continue
            matrix = np.column_stack([[sum(sign * scores[qid, arm, model][metric] for arm, sign in definition.items())
                                       for qid in eligible] for _, definition in definitions])
            estimates = bootstrap(matrix, eligible, clusters)
            for (name, _), estimate in zip(definitions, estimates):
                contrasts.append({"model": model, "metric": metric, "contrast": name, **estimate})
    save_csv(output / "cells.csv", cells)
    save_csv(output / "contrasts.csv", contrasts)
    with (output / "query_scores.jsonl").open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    usage = Counter()
    by_model = {}
    for response in cache.values():
        model = response["requested_model"]
        c = by_model.setdefault(model, Counter())
        for field in ("prompt_tokens", "completion_tokens", "total_tokens", "credit"):
            value = response["raw_response"].get("usage", {}).get(field)
            if isinstance(value, (int, float)):
                c[field] += value
    write(output / "summary.json", {"phase": phase, "logical_outputs_scored": len(rows),
          "unique_response_records_read": len(cache), "paired_queries": len(query_ids),
          "cells": cells, "contrasts": contrasts, "usage_unique_records_as_returned": by_model,
          "credit_unit": "not specified by proxy; no currency inferred",
          "primary_reference_policy": "historical first-reference token F1",
          "secondary_reference_policy": "max over references; leading yes/true or no/false normalized only against boolean references; not claimed as official QASPER scorer",
          "intervals": "paired source-paper bootstrap, 20000, pointwise; no equivalence or multiplicity-adjusted superiority inference",
          "format_flags_scored_with_historical_parser_not_dropped": True,
          "gold_controls_are_diagnostic_not_answer_upper_bounds": phase == "diagnostics",
          "human_semantic_review_completed": 0})
    print(json.dumps({"phase": phase, "logical_outputs_scored": len(rows), "queries": len(query_ids), "cells": cells}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--phase", choices=("core", "diagnostics"), required=True)
    main(parser.parse_args().phase)
