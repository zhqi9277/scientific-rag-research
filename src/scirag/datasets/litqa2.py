"""Official LitQA2 public-split loader.

LitQA2 distributes questions and source identifiers, not a document corpus.
This adapter therefore requires a separately staged ``documents.jsonl`` (or
``documents.json``) containing normalized :class:`~scirag.schemas.Document`
records.  It never turns the benchmark's ``key-passage`` into a document;
that field is used only to map evaluation evidence after the source corpus has
been supplied.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from scirag.schemas import Document, Query

from .base import DatasetBundle, DatasetLoader


class LitQA2Loader(DatasetLoader):
    """Load the official LitQA2 public question split with local papers."""

    def load(self, root: Path, split: str) -> DatasetBundle:
        """Load questions and a separately normalized source-paper corpus.

        ``split`` is currently ``public`` because the official private IDs are
        not distributed in the public JSONL file.  ``train``/``validation``/
        ``test`` are accepted as aliases for ``public`` to make configuration
        files consistent with other datasets, but they do not create a new
        split or shuffle the official records.
        """
        question_path = root / "litqa-v2-public.jsonl"
        split_path = root / "litqa-v2-splits.json"
        if not question_path.exists() or not split_path.exists():
            raise FileNotFoundError(
                "LitQA2 official files are missing; run scripts/prepare_litqa2.py "
                f"under {root}"
            )
        split_name = str(split).lower()
        split_ids = _read_split_ids(root, split_path, split_name)
        records = _read_jsonl(question_path)
        records_by_id = {str(record.get("id", "")): record for record in records}
        missing_records = sorted(set(split_ids) - set(records_by_id))
        if missing_records:
            raise ValueError(
                f"LitQA2 split {split_name!r} references {len(missing_records)} "
                "question IDs that are absent from the public JSONL"
            )

        documents = _read_documents(root)
        aliases = _document_aliases(documents)
        queries: list[Query] = []
        unmatched_sources = 0
        mapped_evidence = 0
        for question_id in split_ids:
            record = records_by_id[question_id]
            source_values = _string_list(record.get("sources", []))
            document_ids = _resolve_sources(source_values, aliases)
            if not document_ids:
                unmatched_sources += 1
            document_id = document_ids[0] if document_ids else f"litqa2:{question_id}"
            gold_passages = _passages(record.get("key-passage"))
            gold_element_ids = _map_passages(gold_passages, document_ids, documents)
            if gold_element_ids:
                mapped_evidence += 1
            distractors = _string_list(record.get("distractors", []))
            metadata: dict[str, Any] = {
                "split": split_name,
                "official_id": question_id,
                "tag": record.get("tag"),
                "version": record.get("version"),
                "sources": source_values,
                "source_document_ids": document_ids,
                "distractors": distractors,
                "answer_options": [str(record.get("ideal", "")), *distractors],
                "key_passages": gold_passages,
                "is_opensource": record.get("is_opensource"),
                "evidence_mapping_available": bool(gold_element_ids),
                "source_corpus_available": bool(document_ids),
            }
            queries.append(
                Query(
                    id=f"litqa2:{question_id}",
                    document_id=document_id,
                    text=str(record.get("question", "")),
                    gold_element_ids=gold_element_ids,
                    answer=str(record.get("ideal", "")),
                    question_type="multiple_choice",
                    metadata=metadata,
                )
            )

        return DatasetBundle(
            documents,
            queries,
            {
                "name": "litqa2",
                "split": split_name,
                "source": str(question_path),
                "split_manifest": str(split_path),
                "official_question_count": len(queries),
                "source_document_count": len(documents),
                "queries_without_source_document": unmatched_sources,
                "queries_with_mapped_key_passage": mapped_evidence,
                "corpus_contract": "normalized Document records in documents.jsonl",
            },
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"LitQA2 records must be JSON objects: {path}")
            rows.append(value)
    return rows


def _read_split_ids(root: Path, path: Path, split: str) -> list[str]:
    paperqa_manifest = root / "paperqa-litqa2-splits.json"
    if paperqa_manifest.exists() and split in {"train", "validation", "dev", "eval", "test"}:
        payload = json.loads(paperqa_manifest.read_text(encoding="utf-8"))
        key = "eval" if split in {"validation", "dev"} else split
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = split
    values = payload.get(key) if isinstance(payload, dict) else None
    if not isinstance(values, list):
        available = sorted(payload) if isinstance(payload, dict) else []
        raise ValueError(f"unknown LitQA2 split {split!r}; available: {available}")
    return [str(value) for value in values]


def _read_documents(root: Path) -> list[Document]:
    candidates = (root / "documents.jsonl", root / "documents.json")
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "LitQA2 source papers are not staged. Add normalized Document records "
            f"as {root / 'documents.jsonl'}; key passages are not accepted as a corpus."
        )
    if path.suffix == ".jsonl":
        raw_records: Iterable[Any] = _read_jsonl(path)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_records = payload if isinstance(payload, list) else payload.get("documents", [])
    documents: list[Document] = []
    for raw in raw_records:
        if not isinstance(raw, dict):
            raise ValueError(f"LitQA2 source documents must be JSON objects: {path}")
        documents.append(Document.model_validate(raw))
    if not documents:
        raise ValueError(f"LitQA2 source corpus is empty: {path}")
    return documents


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _passages(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    return _string_list(value)


def _norm_source(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"^https?://(dx\.)?doi\.org/", "", value)
    value = re.sub(r"^doi:\s*", "", value)
    return value.rstrip("/ ")


def _document_aliases(documents: list[Document]) -> dict[str, list[str]]:
    aliases: dict[str, list[str]] = {}
    for document in documents:
        values: list[str] = [document.id]
        metadata = document.metadata
        values.extend(_string_list(metadata.get("source")))
        values.extend(_string_list(metadata.get("source_url")))
        values.extend(_string_list(metadata.get("doi")))
        values.extend(_string_list(metadata.get("sources")))
        for value in values:
            key = _norm_source(value)
            if key and document.id not in aliases.setdefault(key, []):
                aliases[key].append(document.id)
    return aliases


def _resolve_sources(sources: list[str], aliases: dict[str, list[str]]) -> list[str]:
    document_ids: list[str] = []
    for source in sources:
        for document_id in aliases.get(_norm_source(source), []):
            if document_id not in document_ids:
                document_ids.append(document_id)
    return document_ids


def _map_passages(passages: list[str], document_ids: list[str], documents: list[Document]) -> list[str]:
    if not passages or not document_ids:
        return []
    selected = {document_id for document_id in document_ids}
    mapped: list[str] = []
    for passage in passages:
        needle = _norm_text(passage)
        if not needle:
            continue
        compact_needle = _compact_norm_text(passage)
        candidates: list[tuple[float, int, list[Any]]] = []
        for document in documents:
            if document.id not in selected:
                continue
            elements = [element for element in document.elements if element.text.strip()]
            for start in range(len(elements)):
                for width in range(1, min(4, len(elements) - start) + 1):
                    window = elements[start : start + width]
                    haystack = _norm_text(" ".join(element.text for element in window))
                    compact_haystack = _compact_norm_text(
                        " ".join(element.text for element in window)
                    )
                    if needle in haystack or compact_needle in compact_haystack or (
                        len(haystack.split()) >= 8 and haystack in needle
                    ):
                        candidates.append((2.0, -width, window))
                        continue
                    score = _passage_overlap(needle, haystack)
                    if score >= 0.80:
                        candidates.append((score, -width, window))
        if candidates:
            _, _, best = max(candidates, key=lambda item: (item[0], item[1]))
            for element in best:
                if element.id not in mapped:
                    mapped.append(element.id)
    return mapped


def _norm_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = normalized.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE).strip()


def _compact_norm_text(value: str) -> str:
    """Normalize typography that inserts spaces inside scientific tokens.

    HTML/XML extraction commonly turns ``S5C`` into ``S5 C`` or ``α7`` into
    ``α 7``.  Only letter/digit boundaries are compacted; ordinary word
    boundaries remain untouched so this cannot turn unrelated words into a
    false substring match.
    """
    normalized = _norm_text(value)
    normalized = re.sub(r"(?<=[A-Za-z\u0370-\u03ff])\s+(?=\d)", "", normalized)
    normalized = re.sub(r"(?<=\d)\s+(?=[A-Za-z\u0370-\u03ff])", "", normalized)
    return normalized


def _passage_overlap(needle: str, haystack: str) -> float:
    """Return a conservative token-overlap score for formatting-only drift."""
    gold = re.findall(r"\w+", needle)
    candidate = re.findall(r"\w+", haystack)
    if not gold or not candidate:
        return 0.0
    common = sum((Counter(gold) & Counter(candidate)).values())
    if common < min(8, len(gold)):
        return 0.0
    recall = common / len(gold)
    precision = common / len(candidate)
    if precision < 0.20:
        return 0.0
    return recall


__all__ = ["LitQA2Loader"]
