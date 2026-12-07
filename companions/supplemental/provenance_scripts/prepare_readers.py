"""Freeze full QASPER reader inputs from archived rankings, without embedding calls."""
import json
import random
import re
from datetime import UTC, datetime
from common import OUT, ROOT, RUNS, SEED, file_sha, load_run, save_jsonl, sha, write

from scirag.datasets.qasper import QASPERLoader, _answer, _evidence_texts, _read_records
from scirag.experiments.runner import _make_context_packer
from scirag.schemas import RetrievalResult
from scirag.unitization import token_count
from scripts.audit_candidate_to_context import _packed_metrics


SYSTEM = ("Answer the question directly and concisely using only the supplied scientific evidence. "
          "Return exactly two fields: Answer: <answer> and Citations: [E1, E2]. "
          "Cite only evidence-block labels that support the answer; if the evidence is insufficient, "
          "say so briefly and use Citations: []. Do not include reasoning or meta-commentary.")
ARMS = {"fixed_ranked": ("fixed", "ranked"), "fixed_coverage": ("fixed", "coverage_mmr"),
        "sciunit_ranked": ("sciunit", "ranked"), "sciunit_coverage": ("sciunit", "coverage_mmr"),
        "lexical_hybrid": ("lexical", "coverage_mmr"), "native_auto_merge": ("hierarchy", "hierarchical_auto_merge")}


def render(selected, units, elements):
    blocks, citations, costs = [], {}, []
    for n, result in enumerate(selected, 1):
        if result.unit_id in units:
            text = units[result.unit_id]["text"]
        else:
            assert result.unit_id.startswith("hierarchy:"), result.unit_id
            text = "\n\n".join(elements[e].text for e in result.element_ids)
        assert text.strip(), result.unit_id
        assert token_count(text) == result.token_count, (result.unit_id, token_count(text), result.token_count)
        label = f"E{n}"
        citations[label] = {"unit_id": result.unit_id, "element_ids": result.element_ids}
        blocks.append(f"[Evidence {label} | source elements: {', '.join(result.element_ids)}]\n{text}")
        costs.append(result.token_count)
    return "\n\n".join(blocks), citations, sum(costs)


def main():
    if (OUT / "reader_protocol.json").exists():
        raise FileExistsError("Preserve the frozen input version")
    bundle = QASPERLoader().load(ROOT / "data/raw/qasper", "test")
    queries = {q.id: q for q in bundle.queries if q.answer not in (None, "", "unanswerable")}
    assert len(queries) == 1312
    elements = {e.id: e for d in bundle.documents for e in d.elements}
    references = {}
    diagnostics = {}
    for record in _read_records(ROOT / "data/raw/qasper/test.json"):
        for n, qa in enumerate(record.get("qas", [])):
            qid = f"{record['id']}:q{n}"
            if qid not in queries:
                continue
            values = [_answer({"answers": [answer]}) for answer in qa.get("answers", [])]
            references[qid] = list(dict.fromkeys(v for v in values if v not in (None, "", "unanswerable")))
            diagnostics[qid] = _evidence_texts(qa)
    rankings, unit_maps, source_hashes = {}, {}, {}
    for representation, run in RUNS.items():
        rankings[representation] = load_run(run)
        assert set(rankings[representation]) == set(queries)
        path = ROOT / "outputs/runs" / run / "index/dense/units.json"
        unit_maps[representation] = {u["id"]: u for u in json.loads(path.read_text())}
        for source in (path, path.parents[2] / "predictions.jsonl", path.parents[2] / "config.yaml"):
            source_hashes[str(source.relative_to(ROOT))] = file_sha(source)
    rows, private = [], []
    checks = {"source_payload_budget_violations": 0, "empty_selected_payloads": 0,
              "frozen_metric_replay_comparisons": 0, "native_merged_payloads_reconstructed": 0}
    rng = random.Random(SEED)
    ids = sorted(queries)
    pilot_ids = rng.sample(ids, 30)
    diagnostic_ids = rng.sample(ids, 200)
    packers = {arm: _make_context_packer({"method": packing, "relevance_weight": 0.75}, 2048, elements)
               for arm, (_, packing) in ARMS.items()}
    for count, qid in enumerate(ids, 1):
        q = queries[qid]
        private.append({"query_id": qid, "document_id": q.document_id, "first_reference": q.answer,
                        "all_references": references[qid], "gold_element_ids": q.gold_element_ids})
        for arm, (representation, packing) in ARMS.items():
            saved = rankings[representation][qid]
            ranked = [RetrievalResult.model_validate(v) for v in saved["results"]]
            packer = packers[arm]
            packed = packer.pack(ranked)
            context, citation_map, payload_cost = render(packed.results, unit_maps[representation], elements)
            assert payload_cost == packed.actual_tokens <= 2048
            checks["native_merged_payloads_reconstructed"] += sum(r.unit_id.startswith("hierarchy:") for r in packed.results)
            measured = None
            if q.gold_element_ids:
                measured = _packed_metrics(set(q.gold_element_ids), saved["results"],
                                           [r.model_dump(mode="json") for r in packed.results])
                if packing != "ranked":
                    for fresh, old in (("packed_er", "evidence_recall"), ("packed_ndcg", "ndcg")):
                        assert abs(measured[fresh] - saved["metrics"][old]) < 1e-10, (qid, arm, fresh)
                        checks["frozen_metric_replay_comparisons"] += 1
            rows.append({"item_id": f"{qid}/{arm}", "query_id": qid, "document_id": q.document_id,
                         "arm": arm, "question": q.text, "context": context, "citation_map": citation_map,
                         "source_payload_tokens": payload_cost, "rendered_context_tokens": token_count(context),
                         "selected_unit_ids": [r.unit_id for r in packed.results], "replayed_metrics": measured,
                         "pilot": qid in pilot_ids, "diagnostic_subsample": qid in diagnostic_ids,
                         "prompt_gold_visible": False})
        if count % 200 == 0:
            print(json.dumps({"prepared_queries": count, "total": len(ids)}), flush=True)
    # Gold-only/no-context are explicitly diagnostic controls, outside the core comparison.
    diagnostic_rows = []
    for qid in diagnostic_ids:
        q = queries[qid]
        spans = diagnostics[qid]
        text = "\n\n".join(spans)
        gold_cost = token_count(text)
        if not text.strip() or gold_cost > 2048:
            diagnostic_rows.append({"query_id": qid, "excluded_gold_control": True,
                                    "reason": "gold_missing" if not text.strip() else "gold_exceeds_budget",
                                    "gold_tokens": gold_cost})
        else:
            diagnostic_rows.append({"item_id": qid + "/gold_evidence", "query_id": qid,
                                    "document_id": q.document_id, "arm": "gold_evidence", "question": q.text,
                                    "context": "[Evidence E1 | official annotated passages]\n" + text,
                                    "citation_map": {"E1": {"unit_id": "diagnostic_gold", "element_ids": q.gold_element_ids}},
                                    "source_payload_tokens": gold_cost, "prompt_gold_visible": True,
                                    "diagnostic_not_deployable": True})
        diagnostic_rows.append({"item_id": qid + "/no_context", "query_id": qid,
                                "document_id": q.document_id, "arm": "no_context", "question": q.text,
                                "context": "", "citation_map": {}, "source_payload_tokens": 0,
                                "prompt_gold_visible": False, "diagnostic_not_deployable": True})
    save_jsonl(OUT / "reader_inputs.jsonl", rows)
    save_jsonl(OUT / "reader_private_references.jsonl", private)
    save_jsonl(OUT / "diagnostic_inputs.jsonl", diagnostic_rows)
    protocol = {"created_utc": datetime.now(UTC).isoformat(), "seed": SEED,
                "query_count": len(ids), "budget": 2048, "arms": ARMS,
                "models": ["deepseek-v4.1-flash", "glm-5.3-flash"],
                "endpoint": "http://localhost:5173/v1/chat/completions",
                "route_identity": "user-authorized local proxy; upstream identity unverified",
                "env_policy": "Project TAOTOKEN variables resolved; local route and model override configured by the authors; project .env unchanged",
                "system_prompt": SYSTEM, "temperature": 0, "max_tokens": 1024,
                "core_judgments": len(rows) * 2, "pilot_ids": pilot_ids,
                "pilot_judgments": len(pilot_ids) * len(ARMS) * 2,
                "diagnostic_sample_ids": diagnostic_ids,
                "diagnostic_valid_inputs": sum("item_id" in r for r in diagnostic_rows),
                "budget_accounting": "Historical deterministic source-payload token counter; citation wrappers and question excluded, rendered and API tokens recorded separately",
                "primary_metric": "historical first-reference token F1, paired within each new reader",
                "secondary_metrics": ["multi-reference boolean-normalized token F1", "element-ID citation F1 on mapped queries", "format and transport failures", "reader-only latency and token use"],
                "predeclared_contrasts": ["sciunit_coverage-fixed_coverage", "sciunit_coverage-lexical_hybrid", "sciunit_coverage-native_auto_merge", "(sciunit_coverage-sciunit_ranked)-(fixed_coverage-fixed_ranked)"],
                "uncertainty": "20000 paired source-paper cluster bootstrap; pointwise descriptive intervals; no equivalence or multiplicity-adjusted superiority claim",
                "historical_reader_scores_pooled": False, "new_reader_protocol_max_tokens_differs_from_historical": True,
                "sources_sha256": source_hashes,
                "inputs_sha256": {name: file_sha(OUT / name) for name in ("reader_inputs.jsonl", "reader_private_references.jsonl", "diagnostic_inputs.jsonl")},
                "source_checks": checks}
    write(OUT / "reader_protocol.json", protocol)
    print(json.dumps({k: protocol[k] for k in ("query_count", "core_judgments", "pilot_judgments", "diagnostic_valid_inputs", "source_checks")}))


if __name__ == "__main__":
    main()
