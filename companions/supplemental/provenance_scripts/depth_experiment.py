"""Actual hybrid-depth sensitivity with read-only indexes and cached query vectors."""
import csv
import json
import sqlite3
import time

from common import OUT, ROOT, BUDGETS, file_sha, read, write
import numpy as np
import yaml
from scirag.datasets.qasper import QASPERLoader
from scirag.embedding.bailian import BailianEmbedder
from scirag.indexing import DenseIndex, BM25Index
from scirag.retrieval.dense import DenseRetriever
from scirag.retrieval.bm25 import BM25Retriever
from scirag.retrieval.hybrid import HybridRetriever
from scripts.audit_candidate_to_context import _pack_ranked, _pack_coverage, _packed_metrics
from scripts.audit_qasper_robustness_extension import RUNS, bootstrap, load_candidates

KS = (5, 10, 20, 30, 40, 50, 100, 200)


class OfflineEmbedder(BailianEmbedder):
    def encode(self, *args, **kwargs):
        raise AssertionError("Embedding provider calls are disabled")
    encode_documents = encode_queries = encode_query = encode
    def _request(self, *args, **kwargs):
        raise AssertionError("Embedding provider calls are disabled")


def main():
    output = OUT / "true_depth"
    output.mkdir(exist_ok=True)
    if (output / "results.csv").exists():
        raise FileExistsError("Preserve completed depth results")
    cache_path = ROOT / "outputs/cache/bailian/embeddings.sqlite3"
    database = sqlite3.connect(cache_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    rows, reports, sources = [], [], {}
    for split, runs in RUNS.items():
        bundle = QASPERLoader().load(ROOT / "data/raw/qasper", split)
        queries = {q.id: q for q in bundle.queries if q.answer not in (None, "", "unanswerable") and q.gold_element_ids}
        ids = sorted(queries)
        score_arrays = {}
        for rep, run_name in runs.items():
            run = ROOT / "outputs/runs" / run_name
            cfg = yaml.safe_load((run / "config.yaml").read_text())
            emb_cfg = {k: v for k, v in cfg["embedding"].items() if k not in {"provider", "cache_dir"}}
            embedder = OfflineEmbedder(cache_dir=None, **emb_cfg)
            vectors, missing = {}, []
            for qid in ids:
                key = embedder._cache_key(queries[qid].text, embedder.query_text_type,
                                          endpoint=embedder.query_endpoint, api_style=embedder.query_api_style,
                                          instruct=embedder.query_instruct)
                row = database.execute("SELECT dimension,vector FROM embeddings WHERE key=?", (key,)).fetchone()
                if row is None:
                    missing.append(qid)
                else:
                    vector = np.frombuffer(row[1], dtype=np.float32).copy()
                    assert len(vector) == row[0]
                    vectors[qid] = vector
            report = {"split": split, "representation": rep, "queries": len(ids),
                      "cached_query_vectors": len(vectors), "missing_query_ids": missing,
                      "provider_calls": 0, "cache_read_only": True}
            reports.append(report)
            write(output / "cache_preflight.json", reports)
            if missing:
                raise RuntimeError(f"Offline cache incomplete for {split}/{rep}: {len(missing)}; no API fallback")
            dense, sparse = DenseIndex(embedder), BM25Index()
            dense.load(run / "index/dense"); sparse.load(run / "index/bm25")
            assert dense.metadata["embedding_model"] == embedder.model_name
            retriever = HybridRetriever(DenseRetriever(dense), BM25Retriever(sparse))
            units = {u.id: u for u in dense.units}
            frozen = load_candidates(run / "predictions.jsonl")
            for source in (run / "index/dense/units.json", run / "index/dense/vectors.npy", run / "index/bm25/bm25.json", run / "predictions.jsonl"):
                sources[str(source.relative_to(ROOT))] = file_sha(source)
            values = np.empty((len(ids), len(KS), len(BUDGETS), 5))
            rankings_path = output / f"{split}_{rep}_rankings.jsonl"
            old = {}
            if rankings_path.exists():
                old = {r["query_id"]: r for r in (json.loads(line) for line in rankings_path.read_text().splitlines())}
            handle = rankings_path.open("a")
            for i, qid in enumerate(ids):
                if qid in old:
                    rankings = old[qid]["rankings"]
                else:
                    sparse_top = retriever.sparse.retrieve(queries[qid], 200)
                    rankings = {}
                    for k in KS:
                        dense_top = retriever.dense.retrieve_vector(queries[qid], vectors[qid], k)
                        fused = retriever._fuse(dense_top, sparse_top[:k], k)
                        rankings[str(k)] = [[r.unit_id, r.score] for r in fused]
                    assert [v[0] for v in rankings["50"]] == [v["unit_id"] for v in frozen[qid]["results"]], (split, rep, qid, "K50 ranking mismatch")
                    handle.write(json.dumps({"query_id": qid, "rankings": rankings}) + "\n"); handle.flush()
                for a, k in enumerate(KS):
                    candidate = [{"unit_id": uid, "rank": n + 1, "score": score,
                                  "token_count": units[uid].token_count, "element_ids": units[uid].element_ids}
                                 for n, (uid, score) in enumerate(rankings[str(k)])]
                    for b, budget in enumerate(BUDGETS):
                        selected = [_pack_ranked(candidate, budget), _pack_coverage(candidate, budget)]
                        metrics = [_packed_metrics(set(queries[qid].gold_element_ids), candidate, selected[j]) for j in range(2)]
                        gold = set(queries[qid].gold_element_ids)
                        candidate_er = len(gold & {e for c in candidate for e in c["element_ids"]}) / len(gold)
                        values[i, a, b] = [metrics[0]["packed_er"], metrics[1]["packed_er"], metrics[0]["packed_ndcg"], metrics[1]["packed_ndcg"], candidate_er]
                        if k == 50:
                            assert abs(metrics[1]["packed_er"] - frozen[qid]["stored"][budget]["evidence_recall"]) < 1e-10
                if (i + 1) % 100 == 0:
                    print(f"{split}/{rep}: {i+1}/{len(ids)} queries, true K through 200", flush=True)
            handle.close()
            score_arrays[rep] = values
            np.savez_compressed(output / f"{split}_{rep}_scores.npz", values=values, query_ids=ids)
            report["all_k50_rankings_match_frozen"] = True
            write(output / "cache_preflight.json", reports)
        contrasts = []
        for a, k in enumerate(KS):
            for b, budget in enumerate(BUDGETS):
                f, s = [score_arrays[rep][:, a, b] for rep in ("fixed", "sciunit")]
                contrasts.append(np.column_stack([(s[:, 1] - s[:, 0]) - (f[:, 1] - f[:, 0]), s[:, 1] - f[:, 1]]))
        estimates = bootstrap(np.hstack(contrasts), ids, {q: {"document_id": queries[q].document_id} for q in ids})
        for a, k in enumerate(KS):
            for b, budget in enumerate(BUDGETS):
                row = {"split": split, "k": k, "budget": budget, "queries": len(ids)}
                for rep, values in score_arrays.items():
                    for name, value in zip(("ranked_er", "coverage_er", "ranked_ndcg", "coverage_ndcg", "candidate_er"), values[:, a, b].mean(axis=0)):
                        row[rep + "_" + name] = float(value)
                for j, label in enumerate(("interaction_er", "coverage_delta_er")):
                    for key in ("mean_difference", "ci95_lower", "ci95_upper"):
                        row[label + "_" + key] = estimates[(a * 4 + b) * 2 + j][key]
                rows.append(row)
    database.close()
    with (output / "results.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write(output / "manifest.json", {"rows": len(rows), "ks": KS, "budgets": BUDGETS,
          "cached_embeddings_only": True, "provider_calls": 0, "frozen_sources_sha256": sources,
          "ranking_protocol": "Each K changes dense and sparse candidate depths before RRF; shared sparse score computation is not a per-K runtime benchmark"})
    print(f"Actual-depth experiment completed: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
