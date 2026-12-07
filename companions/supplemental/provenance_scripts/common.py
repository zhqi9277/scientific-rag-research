"""Supplemental experiment utilities; all historical inputs are read-only."""
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
SEED = 20261205
BUDGETS = (512, 1024, 2048, 4096)
RUNS = {
    "fixed": "paper1_final_test_hybrid_retrieval",
    "sciunit": "paper1_final_test_sciunit_hybrid_retrieval",
    "lexical": "paper1_final_test_semantic_hybrid_retrieval",
    "hierarchy": "paper1_final_test_hierarchical_auto_merge_retrieval",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_run(name, budget=2048):
    path = ROOT / "outputs/runs" / name / "predictions.jsonl"
    rows = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if int(row["budget"]) == budget:
                assert row["query_id"] not in rows
                rows[row["query_id"]] = row
    return rows
