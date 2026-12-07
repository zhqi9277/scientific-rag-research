import copy
from types import SimpleNamespace

import pytest

from scripts.annotation_review import messages, summarize, validate


def item():
    return {"item_id": "relation:p:q1", "task": "relation", "question": "Which metric?",
            "elements": [{"id": "p:0", "text": "Accuracy is the fraction correct."},
                         {"id": "p:1", "text": "Our method reached 90% accuracy."}]}


def label():
    return {"item_id": "relation:p:q1", "answerability": "answerable", "evidence_pattern": "single",
            "minimal_evidence_ids": ["p:1"], "relation_dependent": False,
            "required_relations": [], "confidence": 4, "notes": ""}


def test_validation_keeps_raw_judgment_and_flags_unknown_ids():
    record = label()
    record["minimal_evidence_ids"] = ["nonexistent"]
    before = copy.deepcopy(record)
    assert "duplicate or unknown element ID" in validate(item(), record)
    assert record == before


def test_two_flows_receive_only_explicit_source_item():
    source = item()
    before = copy.deepcopy(source)
    a = messages(source, "A", "Fixed protocol")
    b = messages(source, "B", "Fixed protocol")
    assert a[1] == b[1]
    assert a[0] != b[0]
    assert "historical_decision" not in a[1]["content"]
    assert "other_ai_labels" not in b[1]["content"]
    assert source == before


def test_existing_human_records_are_never_overwritten(tmp_path):
    existing = tmp_path / "human_review_queue.csv"
    existing.write_text("human_decision\nchecked and changed\n")
    before = existing.read_bytes()
    with pytest.raises(FileExistsError, match="Preserve"):
        summarize(SimpleNamespace(output=tmp_path))
    assert existing.read_bytes() == before
