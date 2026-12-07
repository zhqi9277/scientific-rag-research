"""Export only the already-cached query vectors used for new depth results."""
import sqlite3

from common import OUT, ROOT, file_sha, write
import numpy as np
import yaml
from scirag.datasets.qasper import QASPERLoader
from depth_experiment import OfflineEmbedder
from scripts.audit_qasper_robustness_extension import RUNS


def main():
    database = sqlite3.connect((ROOT / "outputs/cache/bailian/embeddings.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    manifests = []
    for split, runs in RUNS.items():
        queries = {q.id: q for q in QASPERLoader().load(ROOT / "data/raw/qasper", split).queries
                   if q.answer not in (None, "", "unanswerable") and q.gold_element_ids}
        ids = sorted(queries)
        previous = None
        for representation, run in runs.items():
            cfg = yaml.safe_load((ROOT / f"outputs/runs/{run}/config.yaml").read_text())
            embedding = OfflineEmbedder(cache_dir=None, **{k: v for k, v in cfg["embedding"].items() if k not in {"provider", "cache_dir"}})
            values = []
            for qid in ids:
                key = embedding._cache_key(queries[qid].text, embedding.query_text_type,
                                           endpoint=embedding.query_endpoint, api_style=embedding.query_api_style,
                                           instruct=embedding.query_instruct)
                row = database.execute("SELECT dimension,vector FROM embeddings WHERE key=?", (key,)).fetchone()
                assert row is not None
                values.append(np.frombuffer(row[1], dtype=np.float32).copy())
            values = np.stack(values)
            if previous is not None:
                assert np.array_equal(previous, values), "Representation-specific query vectors require separate snapshots"
            previous = values
        target = OUT / "true_depth" / f"{split}_cached_query_vectors.npz"
        if target.exists():
            raise FileExistsError("Preserve vector snapshot")
        np.savez_compressed(target, vectors=values, query_ids=ids)
        manifests.append({"split": split, "queries": len(ids), "dimension": values.shape[1],
                          "sha256": file_sha(target), "same_query_vectors_both_representations": True,
                          "new_provider_calls": 0, "source_sqlite_opened_readonly": True})
    database.close()
    write(OUT / "true_depth/query_vector_snapshot_manifest.json", manifests)
    print(manifests)


if __name__ == "__main__":
    main()
