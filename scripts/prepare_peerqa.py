"""Stage the public MTEB PeerQA retrieval projection.

The source is a transparent retrieval projection of PeerQA containing 70 full
paper corpora, 136 reviewer questions, and human evidence qrels.  Raw Parquet
files are retained and normalized JSONL is written for the project loader.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from typing import Any

from scirag.schemas import Document, DocumentElement, ElementType, Query
from scirag.utils import write_json, write_jsonl

REVISION = "main"
BASE_URL = f"https://huggingface.co/datasets/mteb/PeerQA/resolve/{REVISION}"
FILES = {
    "corpus": "PeerQA-corpus/test-00000-of-00001.parquet",
    "queries": "PeerQA-queries/test-00000-of-00001.parquet",
    "qrels": "PeerQA-qrels/test-00000-of-00001.parquet",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 0:
        return
    temporary = output.with_suffix(output.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "scientific-rag-research/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
        while block := response.read(1024 * 1024):
            handle.write(block)
    temporary.replace(output)


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - environment diagnostic
        raise RuntimeError(
            "prepare_peerqa.py requires pyarrow (installed by the project's hf extra)"
        ) from exc
    return parquet.read_table(path).to_pylist()


def _document_id(corpus_id: str) -> str:
    prefix, separator, suffix = corpus_id.rpartition("_")
    if not separator or not suffix.isdigit():
        raise ValueError(f"unexpected PeerQA corpus id: {corpus_id}")
    return prefix


def _corpus_order(corpus_id: str) -> int:
    return int(corpus_id.rsplit("_", 1)[1])


def _normalize_heading(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _element_type(
    text: str,
    *,
    order: int,
    heading_values: set[str],
) -> ElementType:
    stripped = text.strip()
    lowered = stripped.lower()
    if order == 0:
        return ElementType.TITLE
    if stripped in heading_values and len(stripped.split()) <= 30:
        return ElementType.SECTION
    if lowered.startswith(("figure ", "fig. ", "table ")):
        return ElementType.CAPTION
    if lowered.startswith(("equation ", "eq. ")):
        return ElementType.EQUATION
    return ElementType.PARAGRAPH


def normalize(
    corpus_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    qrel_rows: list[dict[str, Any]],
) -> tuple[list[Document], list[Query], dict[str, Any]]:
    """Normalize MTEB rows while preserving every corpus/qrel identifier."""
    corpus_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    corpus_ids: set[str] = set()
    for row in corpus_rows:
        corpus_id = str(row["id"])
        if corpus_id in corpus_ids:
            raise ValueError(f"duplicate PeerQA corpus id: {corpus_id}")
        corpus_ids.add(corpus_id)
        corpus_by_document[_document_id(corpus_id)].append(row)

    documents: list[Document] = []
    for document_id, rows in sorted(corpus_by_document.items()):
        rows.sort(key=lambda row: _corpus_order(str(row["id"])))
        heading_values = {
            _normalize_heading(row.get("title"))
            for row in rows
            if _normalize_heading(row.get("title"))
        }
        heading_ids: dict[str, str] = {}
        provisional_types = {
            str(row["id"]): _element_type(
                str(row.get("text", "")),
                order=_corpus_order(str(row["id"])),
                heading_values=heading_values,
            )
            for row in rows
        }
        for row in rows:
            corpus_id = str(row["id"])
            if provisional_types[corpus_id] == ElementType.SECTION:
                heading_ids.setdefault(_normalize_heading(row.get("text")), corpus_id)

        elements: list[DocumentElement] = []
        for row in rows:
            corpus_id = str(row["id"])
            text = str(row.get("text", "")).strip()
            if not text:
                raise ValueError(f"empty PeerQA corpus text: {corpus_id}")
            heading = _normalize_heading(row.get("title"))
            element_type = provisional_types[corpus_id]
            section_path = [heading] if heading and element_type != ElementType.SECTION else []
            parent_id = heading_ids.get(heading) if section_path else None
            elements.append(
                DocumentElement(
                    id=corpus_id,
                    document_id=document_id,
                    element_type=element_type,
                    text=text,
                    section_path=section_path,
                    order=_corpus_order(corpus_id),
                    parent_id=parent_id,
                    metadata={"mteb_title": heading},
                )
            )
        title = elements[0].text if elements else document_id
        documents.append(
            Document(
                id=document_id,
                title=title,
                elements=elements,
                metadata={"source": "mteb/PeerQA", "official_dataset": "PeerQA"},
            )
        )

    evidence_by_query: dict[str, list[str]] = defaultdict(list)
    for row in qrel_rows:
        if int(row.get("score", 0)) <= 0:
            continue
        query_id = str(row["query-id"])
        corpus_id = str(row["corpus-id"])
        if corpus_id not in corpus_ids:
            raise ValueError(f"PeerQA qrel references missing corpus id: {corpus_id}")
        if corpus_id not in evidence_by_query[query_id]:
            evidence_by_query[query_id].append(corpus_id)

    queries: list[Query] = []
    seen_queries: set[str] = set()
    for row in query_rows:
        query_id = str(row["id"])
        if query_id in seen_queries:
            raise ValueError(f"duplicate PeerQA query id: {query_id}")
        seen_queries.add(query_id)
        evidence = evidence_by_query.get(query_id, [])
        if not evidence:
            raise ValueError(f"PeerQA query has no positive qrel: {query_id}")
        evidence_documents = {_document_id(corpus_id) for corpus_id in evidence}
        if len(evidence_documents) != 1:
            raise ValueError(f"PeerQA query spans multiple source documents: {query_id}")
        document_id = next(iter(evidence_documents))
        queries.append(
            Query(
                id=query_id,
                document_id=document_id,
                text=str(row.get("text", "")),
                gold_element_ids=evidence,
                answer=None,
                question_type="peer_review_question",
                metadata={
                    "split": "test",
                    "answerable": True,
                    "evidence_source": "human PeerQA qrels via MTEB",
                    "global_retrieval": True,
                },
            )
        )

    unreferenced_qrels = sorted(set(evidence_by_query) - seen_queries)
    if unreferenced_qrels:
        raise ValueError(f"qrels contain {len(unreferenced_qrels)} unknown query ids")
    audit = {
        "documents": len(documents),
        "corpus_elements": len(corpus_rows),
        "queries": len(queries),
        "positive_qrels": sum(len(query.gold_element_ids) for query in queries),
        "queries_with_evidence": sum(bool(query.gold_element_ids) for query in queries),
        "source_documents_with_queries": len({query.document_id for query in queries}),
        "duplicate_corpus_ids": len(corpus_rows) - len(corpus_ids),
        "duplicate_query_ids": len(query_rows) - len(seen_queries),
        "unmatched_qrels": 0,
        "multi_document_queries": 0,
        "answer_available": False,
    }
    return documents, queries, audit


def prepare(root: Path) -> dict[str, Any]:
    """Download, normalize, audit, and record content hashes."""
    raw_root = root / "mteb_raw"
    raw_paths: dict[str, Path] = {}
    for name, relative_path in FILES.items():
        path = raw_root / f"{name}.parquet"
        _download(f"{BASE_URL}/{relative_path}", path)
        raw_paths[name] = path
    documents, queries, audit = normalize(
        _read_parquet(raw_paths["corpus"]),
        _read_parquet(raw_paths["queries"]),
        _read_parquet(raw_paths["qrels"]),
    )
    write_jsonl(
        [document.model_dump(mode="json") for document in documents],
        root / "documents.jsonl",
    )
    write_jsonl(
        [query.model_dump(mode="json") for query in queries],
        root / "queries.jsonl",
    )
    provenance = {
        "dataset": "PeerQA",
        "projection": "mteb/PeerQA retrieval projection",
        "revision": REVISION,
        "source_base_url": BASE_URL,
        "license": "CC BY-NC-SA 4.0 (PeerQA dataset card)",
        "raw_files": {
            name: {
                "upstream_path": FILES[name],
                "local_path": str(path),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in raw_paths.items()
        },
        "audit": audit,
        "limitations": [
            "This MTEB projection supports retrieval evaluation but omits free-form answers.",
            "The public projection contains 136 evidence-mapped questions over 70 papers, not all 579 PeerQA QA pairs.",
        ],
    }
    write_json(provenance, root / "PROVENANCE.json")
    write_json(audit, root / "data_audit.json")
    return provenance


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/raw/peerqa"))
    args = parser.parse_args()
    result = prepare(args.root)
    print(json.dumps(result["audit"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
