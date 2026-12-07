"""PeerQA evidence-retrieval loader.

The preparation script stages the public MTEB PeerQA retrieval projection as
normalized JSONL.  The projection contains the complete 70-paper retrieval
corpus, real reviewer questions, and human evidence qrels.  It deliberately
does not invent free-form answers that are absent from the MTEB release.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scirag.schemas import Document, Query

from .base import DatasetBundle, DatasetLoader


class PeerQALoader(DatasetLoader):
    """Load the normalized public PeerQA retrieval split."""

    def load(self, root: Path, split: str) -> DatasetBundle:
        """Load PeerQA without creating a development split from its test set."""
        normalized_split = str(split).lower()
        if normalized_split not in {"test", "public", "all"}:
            raise ValueError("PeerQA exposes one public retrieval split: test/public/all")
        document_path = root / "documents.jsonl"
        query_path = root / "queries.jsonl"
        if not document_path.exists() or not query_path.exists():
            raise FileNotFoundError(
                "PeerQA normalized files are missing; run "
                f"scripts/prepare_peerqa.py --root {root}"
            )
        documents = [Document.model_validate(row) for row in _read_jsonl(document_path)]
        queries = [Query.model_validate(row) for row in _read_jsonl(query_path)]
        document_ids = {document.id for document in documents}
        element_ids = {
            element.id for document in documents for element in document.elements
        }
        missing_documents = sorted(
            {query.document_id for query in queries} - document_ids
        )
        missing_evidence = sorted(
            {
                element_id
                for query in queries
                for element_id in query.gold_element_ids
                if element_id not in element_ids
            }
        )
        if missing_documents or missing_evidence:
            raise ValueError(
                "PeerQA normalized corpus is inconsistent: "
                f"missing_documents={len(missing_documents)}, "
                f"missing_evidence={len(missing_evidence)}"
            )
        provenance_path = root / "PROVENANCE.json"
        provenance: dict[str, Any] = {}
        if provenance_path.exists():
            payload = json.loads(provenance_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                provenance = payload
        return DatasetBundle(
            documents,
            queries,
            {
                "name": "peerqa",
                "split": "test",
                "source": str(root),
                "document_count": len(documents),
                "query_count": len(queries),
                "qrel_count": sum(len(query.gold_element_ids) for query in queries),
                "answer_contract": "retrieval-only; MTEB projection has no free-form answers",
                "provenance": provenance,
            },
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"PeerQA records must be JSON objects: {path}")
        rows.append(value)
    return rows


__all__ = ["PeerQALoader"]
