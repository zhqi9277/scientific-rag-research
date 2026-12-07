import json
from pathlib import Path

import pytest

from scirag.experiments.runner import run
from scirag.generation import QAGenerator
from scirag.utils import load_config


class EchoGenerator(QAGenerator):
    def answer(self, question: str, context: str) -> str:
        return "A"


class CitationGenerator(QAGenerator):
    def answer(self, question: str, context: str) -> str:
        return "Answer: A\nCitations: [E1]"


class FailingGenerator(QAGenerator):
    def answer(self, question: str, context: str) -> str:
        raise RuntimeError("synthetic provider failure")


def test_runner_smoke(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{"id": "d", "title": "T", "full_text": [{"section_name": "Results", "paragraphs": ["A result."]}], "qas": [{"question": "What?", "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]}]}]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    result = run(config, tmp_path / "data")
    assert result["query_count"] == 1 and result["unit_count"] > 0


def test_runner_loads_relation_annotations(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{"id": "d", "title": "T", "full_text": [{"section_name": "Results", "paragraphs": ["A result.", "The metric is F1."]}], "qas": [{"question": "What?", "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]}]}]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    annotation_dir = tmp_path / "data" / "annotations" / "sciunit_rel"
    annotation_dir.mkdir(parents=True)
    annotation = {"query_id": "d:q0", "required_relations": [{"source_id": "d:p:0:0", "target_id": "d:p:0:1"}]}
    (annotation_dir / "validation.jsonl").write_text(json.dumps(annotation) + "\n", encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["dataset"]["relation_annotations"] = "validation.jsonl"
    result = run(config, tmp_path / "data")
    assert result["dataset"]["relation_annotations"].endswith("data/annotations/sciunit_rel/validation.jsonl")
    assert result["aggregates"]["512"]["rcr"] == 1.0


def test_runner_optional_qa_metrics(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{"id": "d", "title": "T", "full_text": [{"section_name": "Results", "paragraphs": ["A result."]}], "qas": [{"question": "What?", "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]}]}]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["qa"] = {"enabled": True}
    result = run(config, tmp_path / "data", qa_generator=EchoGenerator())
    assert result["aggregates"]["512"]["answer_f1"] == 1.0


def test_runner_optional_attribution_metrics(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{"id": "d", "title": "T", "full_text": [{"section_name": "Results", "paragraphs": ["A result."]}], "qas": [{"question": "What?", "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]}]}]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["qa"] = {"enabled": True, "attribution": {"enabled": True}}
    result = run(config, tmp_path / "data", qa_generator=CitationGenerator())
    row = result["aggregates"]["512"]
    assert row["answer_f1"] == 1.0
    assert row["citation_recall"] == 1.0
    assert row["citation_emission_rate"] == 1.0
    assert row["invalid_citation_rate"] == 0.0


def test_runner_can_record_provider_failures_when_explicitly_enabled(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{"id": "d", "title": "T", "full_text": [{"section_name": "Results", "paragraphs": ["A result."]}], "qas": [{"question": "What?", "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]}]}]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["qa"] = {"enabled": True, "attribution": {"enabled": True}, "continue_on_error": True}
    result = run(config, tmp_path / "data", qa_generator=FailingGenerator())
    assert result["timing"]["qa_error_count"] == 4
    assert all("qa_error" in row for row in result["predictions"])


def test_runner_can_restrict_evaluation_to_answerable_queries(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{
        "id": "d",
        "title": "T",
        "full_text": [{"section_name": "Results", "paragraphs": ["A result."]}],
        "qas": [
            {"question": "Answerable?", "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]},
            {"question": "Unanswerable?", "answers": [{"answer": {"unanswerable": True, "highlighted_evidence": []}}]},
        ],
    }]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["evaluation"]["answerable_only"] = True

    result = run(config, tmp_path / "data")

    assert result["query_count"] == 1
    assert result["dataset"]["original_query_count"] == 2
    assert result["dataset"]["excluded_query_count"] == 1


def test_runner_random_query_sampling_is_seeded(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{
        "id": f"d{i}",
        "title": f"T{i}",
        "full_text": [{"section_name": "Results", "paragraphs": [f"Result {i}."]}],
        "qas": [{"question": f"What {i}?", "answers": [{"answer": f"A{i}", "highlighted_evidence": [f"Result {i}."]}]}],
    } for i in range(6)]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["evaluation"].update({"max_queries": 3, "query_sampling": "random", "query_sample_seed": 17})

    first = run(config, tmp_path / "data")
    second = run(config, tmp_path / "data")

    assert [row["query_id"] for row in first["predictions"][:3]] == [row["query_id"] for row in second["predictions"][:3]]
    assert first["dataset"]["query_sampling"] == "random"
    assert first["dataset"]["query_sample_seed"] == 17


def test_runner_can_use_frozen_query_manifest_partition(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [
        {
            "id": f"d{i}",
            "title": f"T{i}",
            "full_text": [
                {"section_name": "Results", "paragraphs": [f"Result {i}."]}
            ],
            "qas": [
                {
                    "question": f"What {i}?",
                    "answers": [
                        {"answer": f"A{i}", "highlighted_evidence": [f"Result {i}."]}
                    ],
                }
            ],
        }
        for i in range(3)
    ]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "split": {
                    "development_query_ids": ["d0:q0", "d1:q0"],
                    "holdout_query_ids": ["d2:q0"],
                }
            }
        ),
        encoding="utf-8",
    )
    config = load_config(Path("configs/base.yaml"))
    config["evaluation"].update(
        {
            "query_manifest": str(manifest_path),
            "query_manifest_partition": "holdout",
        }
    )

    result = run(config, tmp_path / "data")

    assert result["query_count"] == 1
    assert {row["query_id"] for row in result["predictions"]} == {"d2:q0"}
    assert result["dataset"]["query_manifest_partition"] == "holdout"


def test_runner_bm25_path(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{"id": "d", "title": "T", "full_text": [{"section_name": "Results", "paragraphs": ["A result."]}], "qas": [{"question": "result", "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]}]}]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["retrieval"]["type"] = "BM25"
    result = run(config, tmp_path / "data")
    assert result["aggregates"]["512"]["evidence_recall"] == 1.0


def test_runner_hybrid_path(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [{"id": "d", "title": "T", "full_text": [{"section_name": "Results", "paragraphs": ["A result."]}], "qas": [{"question": "result", "answers": [{"answer": "A", "highlighted_evidence": ["A result."]}]}]}]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["retrieval"]["type"] = "hybrid"
    result = run(config, tmp_path / "data")
    assert result["aggregates"]["512"]["evidence_recall"] == 1.0


def test_runner_document_scope_restricts_candidates(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "qasper"
    data_root.mkdir(parents=True)
    payload = [
        {"id": "d1", "title": "T1", "full_text": [{"section_name": "Results", "paragraphs": ["target evidence."]}], "qas": [{"question": "target", "answers": [{"answer": "target", "highlighted_evidence": ["target evidence."]}]}]},
        {"id": "d2", "title": "T2", "full_text": [{"section_name": "Results", "paragraphs": ["distractor evidence."]}], "qas": []},
    ]
    (data_root / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(Path("configs/base.yaml"))
    config["retrieval"]["type"] = "bm25"
    config["retrieval"]["document_scope"] = "query_document"
    result = run(config, tmp_path / "data")
    assert result["aggregates"]["512"]["evidence_recall"] == 1.0


def test_runner_protects_test_split_stage(tmp_path: Path) -> None:
    config = load_config(Path("configs/base.yaml"))
    config["dataset"]["split"] = "test"
    with pytest.raises(ValueError, match="final-test"):
        run(config, tmp_path / "data")


def test_runner_protects_final_test_stage(tmp_path: Path) -> None:
    config = load_config(Path("configs/base.yaml"))
    config["experiment"]["stage"] = "final-test"
    with pytest.raises(ValueError, match="requires dataset.split=test"):
        run(config, tmp_path / "data")
