"""QASPER JSON loader with conservative evidence mapping."""

import json
from pathlib import Path
from typing import Any

from scirag.evaluation.evidence import map_gold_evidence
from scirag.schemas import Document, DocumentElement, ElementType, Query

from .base import DatasetBundle, DatasetLoader


class QASPERLoader(DatasetLoader):
    """Load QASPER's official train/validation/test JSON files."""

    def load(self, root: Path, split: str) -> DatasetBundle:
        """Load a split from ``root/{split}.json`` or a JSONL equivalent."""
        path = root / f"{split}.json"
        if not path.exists():
            path = root / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"QASPER split not found: {path}")
        records = _read_records(path)
        documents: list[Document] = []
        queries: list[Query] = []
        for record in records:
            document = _document_from_record(record)
            documents.append(document)
            element_texts = {element.id: element.text for element in document.elements}
            for question_index, qa in enumerate(record.get("qas", [])):
                evidence_texts = _evidence_texts(qa)
                mapped, unmapped = map_gold_evidence(evidence_texts, element_texts)
                metadata: dict[str, Any] = {"split": split, "unmapped_evidence": unmapped, "mapping_coverage": len(mapped) / max(len(evidence_texts), 1), "relation_annotation_available": "required_relations" in qa}
                required_relations = qa.get("required_relations", [])
                if isinstance(required_relations, list):
                    metadata["required_relations"] = required_relations
                queries.append(Query(id=f"{document.id}:q{question_index}", document_id=document.id, text=str(qa.get("question", "")), gold_element_ids=mapped, answer=_answer(qa), question_type=qa.get("question_type"), metadata=metadata))
        return DatasetBundle(documents, queries, {"name": "qasper", "split": split, "source": str(path)})


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # Official QASPER JSON is keyed by paper ID and omits that key from
        # each value. Preserve it so document/query IDs remain stable.
        records: list[dict[str, Any]] = []
        for document_id, value in data.items():
            if not isinstance(value, dict):
                raise ValueError(f"QASPER records must be JSON objects: {path}")
            record = dict(value)
            record.setdefault("id", str(document_id))
            records.append(record)
        return records
    return []


def _document_from_record(record: dict[str, Any]) -> Document:
    document_id = str(record.get("id") or record.get("paper_id") or record.get("title", "document"))
    elements: list[DocumentElement] = []
    order = 0
    title = str(record.get("title", ""))
    if title:
        elements.append(DocumentElement(id=f"{document_id}:title", document_id=document_id, element_type=ElementType.TITLE, text=title, order=order)); order += 1
    abstract = record.get("abstract", "")
    if isinstance(abstract, list):
        abstract = " ".join(str(item) for item in abstract)
    if abstract:
        elements.append(DocumentElement(id=f"{document_id}:abstract", document_id=document_id, element_type=ElementType.ABSTRACT, text=str(abstract), order=order)); order += 1
    for section_index, section in enumerate(record.get("full_text", record.get("sections", []))):
        if isinstance(section, dict):
            heading = str(section.get("section_name") or section.get("title") or "")
            paragraphs = section.get("paragraphs", section.get("text", []))
        else:
            heading, paragraphs = "", [str(section)]
        path = [heading] if heading else []
        if heading:
            elements.append(DocumentElement(id=f"{document_id}:section:{section_index}", document_id=document_id, element_type=ElementType.SECTION, text=heading, section_path=path, order=order)); order += 1
        if isinstance(paragraphs, str):
            paragraphs = [paragraphs]
        elif not isinstance(paragraphs, list):
            paragraphs = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            if isinstance(paragraph, dict):
                text = str(paragraph.get("text", ""))
            else:
                text = str(paragraph)
            if text.strip():
                elements.append(DocumentElement(id=f"{document_id}:p:{section_index}:{paragraph_index}", document_id=document_id, element_type=ElementType.PARAGRAPH, text=text, section_path=path, order=order)); order += 1
    return Document(id=document_id, title=title, abstract=str(abstract), elements=elements, metadata={"source": "qasper"})


def _evidence_texts(qa: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for annotation in qa.get("answers", []):
        if not isinstance(annotation, dict):
            continue
        payload = annotation.get("answer")
        answer = payload if isinstance(payload, dict) else annotation
        evidence_values = answer.get("highlighted_evidence", answer.get("evidence", []))
        if not isinstance(evidence_values, list):
            continue
        for evidence in evidence_values:
            if isinstance(evidence, list):
                values.extend(str(item) for item in evidence)
            else:
                values.append(str(evidence))
    return list(dict.fromkeys(values))


def _answer(qa: dict[str, Any]) -> str | None:
    answers = qa.get("answers", [])
    if not answers:
        return None
    first = answers[0]
    if not isinstance(first, dict):
        return str(first)
    payload = first.get("answer")
    if isinstance(payload, dict):
        answer = payload
    elif payload is not None:
        # Backward-compatible support for the flattened fixture format.
        return str(payload)
    else:
        answer = first
    if answer.get("unanswerable") is True:
        return "unanswerable"
    if answer.get("free_form_answer") not in (None, ""):
        return str(answer["free_form_answer"])
    if answer.get("extractive_spans"):
        return " ".join(str(span) for span in answer["extractive_spans"])
    if answer.get("yes_no") is not None:
        return str(answer["yes_no"])
    if answer.get("answer") is not None:
        return str(answer["answer"])
    return ""
