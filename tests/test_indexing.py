from pathlib import Path

from scirag.embedding import HashEmbedder
from scirag.indexing import BM25Index, DenseIndex
from scirag.schemas import EvidenceUnit


def units() -> list[EvidenceUnit]:
    return [EvidenceUnit(id="u1", document_id="d", text="accuracy dataset", element_ids=["e1"], token_count=2), EvidenceUnit(id="u2", document_id="d", text="method baseline", element_ids=["e2"], token_count=2)]


def test_dense_roundtrip(tmp_path: Path) -> None:
    index = DenseIndex(HashEmbedder(32), metadata={"config_hash": "abc"}); index.build(units()); index.save(tmp_path)
    loaded = DenseIndex(HashEmbedder(32)); loaded.load(tmp_path)
    assert loaded.search("accuracy", 1)[0][0].id == "u1"
    assert loaded.metadata["config_hash"] == "abc"


def test_bm25_roundtrip(tmp_path: Path) -> None:
    index = BM25Index(metadata={"config_hash": "abc"}); index.build(units()); index.save(tmp_path)
    loaded = BM25Index(); loaded.load(tmp_path)
    assert loaded.search("baseline", 1)[0][0].id == "u2"
    assert loaded.metadata["config_hash"] == "abc"


def test_indexes_use_compact_retrieval_text_when_present() -> None:
    compact = [
        EvidenceUnit(id="u1", document_id="d", text="payload unrelated", retrieval_text="accuracy dataset", element_ids=["e1"], token_count=2),
        EvidenceUnit(id="u2", document_id="d", text="other payload", retrieval_text="method baseline", element_ids=["e2"], token_count=2),
    ]
    dense = DenseIndex(HashEmbedder(32)); dense.build(compact)
    sparse = BM25Index(); sparse.build(compact)
    assert dense.search("accuracy", 1)[0][0].id == "u1"
    assert sparse.search("accuracy", 1)[0][0].id == "u1"
