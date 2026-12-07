import json

import pytest

from scirag.datasets import PeerQALoader


def _document() -> dict:
    return {
        "id": "paper",
        "title": "Paper",
        "abstract": "",
        "elements": [
            {
                "id": "paper_0",
                "document_id": "paper",
                "element_type": "title",
                "text": "Paper",
                "section_path": [],
                "page": None,
                "order": 0,
                "parent_id": None,
                "metadata": {},
            },
            {
                "id": "paper_1",
                "document_id": "paper",
                "element_type": "paragraph",
                "text": "Evidence.",
                "section_path": ["Results"],
                "page": None,
                "order": 1,
                "parent_id": None,
                "metadata": {},
            },
        ],
        "metadata": {},
    }


def _query(element_id: str = "paper_1") -> dict:
    return {
        "id": "q1",
        "document_id": "paper",
        "text": "What is the result?",
        "gold_element_ids": [element_id],
        "answer": None,
        "question_type": "peer_review_question",
        "metadata": {},
    }


def test_peerqa_loader_reads_normalized_retrieval_split(tmp_path):
    (tmp_path / "documents.jsonl").write_text(json.dumps(_document()) + "\n")
    (tmp_path / "queries.jsonl").write_text(json.dumps(_query()) + "\n")
    bundle = PeerQALoader().load(tmp_path, "test")
    assert len(bundle.documents) == 1
    assert bundle.queries[0].gold_element_ids == ["paper_1"]
    assert bundle.queries[0].answer is None


def test_peerqa_loader_rejects_missing_evidence(tmp_path):
    (tmp_path / "documents.jsonl").write_text(json.dumps(_document()) + "\n")
    (tmp_path / "queries.jsonl").write_text(json.dumps(_query("missing")) + "\n")
    with pytest.raises(ValueError, match="missing_evidence=1"):
        PeerQALoader().load(tmp_path, "test")
