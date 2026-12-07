import json

import pytest

from scirag.datasets import LitQA2Loader
from scirag.datasets.litqa2_corpus import jats_to_document, pmc_html_to_document


def _write_fixture(root):
    record = {
        "id": "00000000-0000-0000-0000-000000000001",
        "tag": "litqa",
        "version": "1.1-dev",
        "question": "Which method was used?",
        "ideal": "method A",
        "distractors": ["method B", "method C"],
        "sources": ["https://doi.org/10.1234/example"],
        "key-passage": "We used method A for the experiment.",
        "is_opensource": True,
    }
    (root / "litqa-v2-public.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (root / "litqa-v2-splits.json").write_text(json.dumps({"public": [record["id"]], "private": []}), encoding="utf-8")
    document = {
        "id": "paper-a",
        "title": "Example",
        "abstract": "",
        "elements": [
            {
                "id": "paper-a:p0",
                "document_id": "paper-a",
                "element_type": "paragraph",
                "text": "We used method A for the experiment.",
                "metadata": {"source": "10.1234/example"},
            }
        ],
        "metadata": {"source": "10.1234/example"},
    }
    (root / "documents.jsonl").write_text(json.dumps(document) + "\n", encoding="utf-8")


def test_litqa2_maps_sources_and_key_passage(tmp_path):
    _write_fixture(tmp_path)
    bundle = LitQA2Loader().load(tmp_path, "public")
    assert len(bundle.documents) == 1
    assert len(bundle.queries) == 1
    query = bundle.queries[0]
    assert query.document_id == "paper-a"
    assert query.gold_element_ids == ["paper-a:p0"]
    assert query.metadata["distractors"] == ["method B", "method C"]
    assert bundle.metadata["queries_with_mapped_key_passage"] == 1


def test_litqa2_does_not_accept_missing_corpus(tmp_path):
    _write_fixture(tmp_path)
    (tmp_path / "documents.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="source papers are not staged"):
        LitQA2Loader().load(tmp_path, "public")


def test_litqa2_paperqa_alias_uses_eval_manifest(tmp_path):
    _write_fixture(tmp_path)
    record_id = "00000000-0000-0000-0000-000000000001"
    (tmp_path / "paperqa-litqa2-splits.json").write_text(
        json.dumps({"train": [], "eval": [record_id], "test": []}), encoding="utf-8"
    )
    bundle = LitQA2Loader().load(tmp_path, "validation")
    assert len(bundle.queries) == 1


def test_litqa2_maps_key_passage_across_adjacent_elements(tmp_path):
    _write_fixture(tmp_path)
    record_path = tmp_path / "litqa-v2-public.jsonl"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["key-passage"] = (
        "We used method A for the experiment. It improved the measured outcome."
    )
    record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    document_path = tmp_path / "documents.jsonl"
    document = json.loads(document_path.read_text(encoding="utf-8"))
    document["elements"].append(
        {
            "id": "paper-a:p1",
            "document_id": "paper-a",
            "element_type": "paragraph",
            "text": "It improved the measured outcome.",
            "order": 1,
        }
    )
    document_path.write_text(json.dumps(document) + "\n", encoding="utf-8")

    query = LitQA2Loader().load(tmp_path, "public").queries[0]

    assert query.gold_element_ids == ["paper-a:p0", "paper-a:p1"]


def test_litqa2_maps_scientific_token_formatting_drift(tmp_path):
    _write_fixture(tmp_path)
    record_path = tmp_path / "litqa-v2-public.jsonl"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["key-passage"] = "The result is shown in Figure S5C."
    record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    document_path = tmp_path / "documents.jsonl"
    document = json.loads(document_path.read_text(encoding="utf-8"))
    document["elements"][0]["text"] = "The result is shown in Figure S5 C."
    document_path.write_text(json.dumps(document) + "\n", encoding="utf-8")

    query = LitQA2Loader().load(tmp_path, "public").queries[0]

    assert query.gold_element_ids == ["paper-a:p0"]


def test_litqa2_jats_parser_preserves_sections_and_paragraphs():
    payload = b"""<?xml version='1.0'?>
    <article><front><article-meta><title-group><article-title>Paper title</article-title>
    </title-group><abstract><p>Abstract text.</p></abstract></article-meta></front>
    <body><sec><title>Results</title><p>First result.</p>
    <sec><title>Validation</title><p>Second result.</p></sec></sec></body></article>"""

    document = jats_to_document(
        payload,
        document_id="paper",
        metadata={"title": "Paper title"},
    )

    assert document.title == "Paper title"
    assert [element.text for element in document.elements][-2:] == [
        "Validation",
        "Second result.",
    ]
    assert document.elements[-1].section_path == ["Results", "Validation"]


def test_litqa2_pmc_html_parser_excludes_references():
    payload = b"""<html><body><article><section class='body main-article-body'>
    <section><h2>Results</h2><p>The treatment improved survival.</p></section>
    <section id='ref-list1' class='ref-list'><h2>References</h2>
    <p>A cited paper that must not become evidence.</p></section>
    </section></article></body></html>"""

    document = pmc_html_to_document(
        payload,
        document_id="paper",
        metadata={"title": "Paper title"},
    )

    texts = [element.text for element in document.elements]
    assert "The treatment improved survival." in texts
    assert not any("cited paper" in text for text in texts)


def test_litqa2_jats_parser_excludes_reference_section_heading():
    payload = b"""<article><body>
    <sec><title>Results</title><p>Useful result.</p></sec>
    <sec id='ref-list1' sec-type='ref-list'><title>References</title>
      <ref-list><ref><mixed-citation>Cited paper.</mixed-citation></ref></ref-list>
    </sec></body></article>"""

    document = jats_to_document(payload, document_id="paper", metadata={})

    assert [element.text for element in document.elements] == ["Results", "Useful result."]
