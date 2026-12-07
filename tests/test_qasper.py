import json
from pathlib import Path

from scirag.datasets import QASPERLoader


def test_qasper_loader_maps_evidence(tmp_path: Path) -> None:
    root = tmp_path / "qasper"
    root.mkdir()
    payload = [{"id": "d", "title": "T", "full_text": [{"section_name": "Results", "paragraphs": ["A result."]}], "qas": [{"question": "What?", "required_relations": [{"source_id": "d:p:0:0", "target_id": "d:section:0"}], "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]}]}]
    (root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    bundle = QASPERLoader().load(root, "validation")
    assert bundle.queries[0].gold_element_ids and bundle.queries[0].metadata["mapping_coverage"] == 1.0
    assert bundle.queries[0].metadata["required_relations"][0]["source_id"] == "d:p:0:0"


def test_qasper_loader_reads_official_nested_answers_and_mapping_ids(tmp_path: Path) -> None:
    root = tmp_path / "qasper"
    root.mkdir()
    payload = {
        "paper-id": {
            "title": "T",
            "abstract": "Abstract.",
            "full_text": [{"section_name": "Results", "paragraphs": ["A result. More detail."]}],
            "qas": [
                {
                    "question": "What?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": ["result"],
                                "free_form_answer": "",
                                "yes_no": None,
                                "highlighted_evidence": ["A result."],
                            }
                        }
                    ],
                }
            ],
        }
    }
    (root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")

    bundle = QASPERLoader().load(root, "validation")

    assert bundle.documents[0].id == "paper-id"
    assert bundle.queries[0].id == "paper-id:q0"
    assert bundle.queries[0].gold_element_ids
    assert bundle.queries[0].metadata["mapping_coverage"] == 1.0
    assert bundle.queries[0].answer == "result"
