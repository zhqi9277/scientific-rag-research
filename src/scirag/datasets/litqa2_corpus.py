"""Reproducibly stage full-text source papers for the public LitQA2 eval split.

The benchmark distributes DOI identifiers and gold key passages, but not the
papers themselves.  This module retrieves full text only from public scholarly
interfaces, keeps the raw payload local, and converts it to the canonical
``Document`` schema.  Gold key passages are never inserted into the corpus.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from scirag.schemas import Document, DocumentElement, ElementType
from scirag.utils import write_json

from .litqa2 import LitQA2Loader

_EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
_BIORXIV = "https://api.biorxiv.org/details/biorxiv"
_ELIFE = "https://api.elifesciences.org/articles"
_USER_AGENT = "scientific-rag-research/0.1 (LitQA2 corpus staging)"
_EXCLUDED_XML_CONTAINERS = {
    "ack",
    "fn-group",
    "ref-list",
    "supplementary-material",
}


def prepare_litqa2_eval_corpus(
    root: Path,
    *,
    force: bool = False,
    timeout: float = 45.0,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Fetch and normalize source papers for the official public eval split."""
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    question_path = root / "litqa-v2-public.jsonl"
    split_path = root / "paperqa-litqa2-splits.json"
    if not question_path.exists() or not split_path.exists():
        raise FileNotFoundError(
            "LitQA2 questions/splits are missing; run scripts/prepare_litqa2.py first"
        )
    output_path = root / "documents.jsonl"
    provenance_path = root / "SOURCE_CORPUS_PROVENANCE.json"
    manifest_path = root / "litqa2-eval-evaluable-manifest.json"
    if output_path.exists() and provenance_path.exists() and manifest_path.exists() and not force:
        return json.loads(provenance_path.read_text(encoding="utf-8"))

    records = {
        str(record["id"]): record
        for record in _read_jsonl(question_path)
        if record.get("id")
    }
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    eval_ids = [str(value) for value in split_payload.get("eval", [])]
    if not eval_ids:
        raise ValueError("PaperQA LitQA2 manifest has no public eval IDs")
    missing_questions = sorted(set(eval_ids) - set(records))
    if missing_questions:
        raise ValueError(
            f"LitQA2 eval manifest references {len(missing_questions)} unavailable questions"
        )

    raw_root = root / "source_articles"
    raw_root.mkdir(parents=True, exist_ok=True)
    def fetch_one(question_id: str) -> tuple[Document | None, dict[str, Any]]:
        record = records[question_id]
        sources = _string_list(record.get("sources"))
        if len(sources) != 1:
            return None, {
                "question_id": question_id,
                "status": "unsupported_source_count",
                "sources": sources,
            }
        original_doi = _doi(sources[0])
        try:
            document, source_row = _fetch_document(
                original_doi,
                source_url=sources[0],
                raw_root=raw_root,
                timeout=timeout,
            )
        except Exception as exc:  # keep the corpus audit complete on per-paper failure
            return None, {
                "question_id": question_id,
                "source_doi": original_doi,
                "source_url": sources[0],
                "status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }
        return document, {"question_id": question_id, **source_row}

    fetched: dict[str, tuple[Document | None, dict[str, Any]]] = {}
    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="litqa2-corpus",
    ) as executor:
        futures = {executor.submit(fetch_one, question_id): question_id for question_id in eval_ids}
        for future in as_completed(futures):
            question_id = futures[future]
            fetched[question_id] = future.result()
    documents = [
        document
        for question_id in eval_ids
        for document in [fetched[question_id][0]]
        if document is not None
    ]
    source_rows = [fetched[question_id][1] for question_id in eval_ids]

    output_path.write_text(
        "".join(
            json.dumps(document.model_dump(mode="json"), ensure_ascii=False) + "\n"
            for document in documents
        ),
        encoding="utf-8",
    )

    bundle = LitQA2Loader().load(root, "validation")
    evaluable = [
        query.id
        for query in bundle.queries
        if query.answer
        and query.metadata.get("source_corpus_available")
        and query.metadata.get("evidence_mapping_available")
    ]
    mapping_by_official_id = {
        str(query.metadata["official_id"]): {
            "source_corpus_available": bool(query.metadata["source_corpus_available"]),
            "evidence_mapping_available": bool(query.metadata["evidence_mapping_available"]),
            "gold_element_count": len(query.gold_element_ids),
        }
        for query in bundle.queries
    }
    for row in source_rows:
        row.update(mapping_by_official_id.get(str(row["question_id"]), {}))

    manifest = {
        "dataset": "LitQA2",
        "official_split": "eval",
        "selection_rule": (
            "official eval question with a publicly retrievable full source paper "
            "and a key passage mapped to normalized source elements; model outputs "
            "are not consulted"
        ),
        "split": {"holdout_query_ids": evaluable},
    }
    write_json(manifest, manifest_path)
    status_counts = Counter(str(row.get("status")) for row in source_rows)
    access_counts = Counter(
        str(row.get("access_channel"))
        for row in source_rows
        if row.get("status") == "staged"
    )
    provenance = {
        "dataset": "LitQA2",
        "official_split": "eval",
        "official_eval_question_count": len(eval_ids),
        "staged_document_count": len(documents),
        "mapped_evidence_question_count": len(evaluable),
        "evaluable_query_count": len(evaluable),
        "global_retrieval_corpus": True,
        "query_document_oracle": False,
        "key_passage_used_as_corpus": False,
        "documents_path": str(output_path),
        "documents_sha256": _sha256(output_path),
        "evaluable_manifest_path": str(manifest_path),
        "evaluable_manifest_sha256": _sha256(manifest_path),
        "status_counts": dict(sorted(status_counts.items())),
        "access_channel_counts": dict(sorted(access_counts.items())),
        "source_records": source_rows,
        "notes": [
            "Raw source payloads remain under data/raw and are not repository artifacts.",
            "PMC HTML fallback may include author manuscripts that are readable but not redistributable; provenance is retained per paper.",
            "The evaluable denominator is frozen before retrieval or generation is run.",
        ],
    }
    write_json(provenance, provenance_path)
    return provenance


def jats_to_document(
    payload: bytes,
    *,
    document_id: str,
    metadata: dict[str, Any],
) -> Document:
    """Convert JATS XML into ordered canonical document elements."""
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ValueError("source did not return valid JATS XML") from exc
    title_node = _first_local(root, "article-title")
    title = _node_text(title_node)
    abstract_node = _first_local(root, "abstract")
    abstract = _node_text(abstract_node)
    elements: list[DocumentElement] = []
    if title:
        _append_element(elements, document_id, ElementType.TITLE, title, [])
    if abstract:
        _append_element(elements, document_id, ElementType.ABSTRACT, abstract, ["Abstract"])
    body = _first_local(root, "body")
    if body is None:
        raise ValueError("JATS source has no article body")
    _walk_jats(body, elements, document_id, [], None)
    if not any(
        element.element_type in {ElementType.PARAGRAPH, ElementType.TABLE, ElementType.CAPTION}
        for element in elements
    ):
        raise ValueError("JATS source has no usable body elements")
    return Document(
        id=document_id,
        title=title or str(metadata.get("title", document_id)),
        abstract=abstract,
        elements=elements,
        metadata=metadata,
    )


def pmc_html_to_document(
    payload: bytes,
    *,
    document_id: str,
    metadata: dict[str, Any],
) -> Document:
    """Convert a PMC full-article HTML page to canonical document elements."""
    parser = _PMCBodyParser(document_id, str(metadata.get("title", "")))
    parser.feed(payload.decode("utf-8", errors="replace"))
    parser.close()
    if not parser.body_found or not parser.elements:
        raise ValueError("PMC HTML source has no usable main article body")
    abstract = next(
        (
            element.text
            for element in parser.elements
            if element.section_path and element.section_path[-1].lower() in {"abstract", "summary"}
        ),
        "",
    )
    return Document(
        id=document_id,
        title=parser.title or str(metadata.get("title", document_id)),
        abstract=abstract,
        elements=parser.elements,
        metadata=metadata,
    )


def _fetch_document(
    original_doi: str,
    *,
    source_url: str,
    raw_root: Path,
    timeout: float,
) -> tuple[Document, dict[str, Any]]:
    aliases = [original_doi]
    biorxiv_metadata: dict[str, Any] = {}
    if original_doi.startswith("10.1101/"):
        biorxiv_metadata = _fetch_json(
            f"{_BIORXIV}/{original_doi}/na/json", timeout=timeout
        ).get("collection", [{}])[-1]
        published = str(biorxiv_metadata.get("published", "")).strip()
        if published and published.upper() != "NA":
            aliases.append(published.lower())

    epmc_record: dict[str, Any] | None = None
    resolved_doi = original_doi
    for candidate in aliases:
        record = _search_europe_pmc(candidate, timeout=timeout)
        if record is not None and record.get("pmcid"):
            epmc_record = record
            resolved_doi = candidate
            break

    digest = hashlib.sha1(original_doi.encode("utf-8")).hexdigest()[:16]
    document_id = f"litqa2-doc:{digest}"
    source_aliases = sorted(
        {
            source_url,
            original_doi,
            f"https://doi.org/{original_doi}",
            *aliases,
            *(f"https://doi.org/{value}" for value in aliases),
        }
    )
    base_metadata: dict[str, Any] = {
        "source": source_url,
        "source_url": source_url,
        "doi": aliases,
        "sources": source_aliases,
        "original_doi": original_doi,
        "resolved_doi": resolved_doi,
        "biorxiv_license": biorxiv_metadata.get("license"),
        "published_doi": biorxiv_metadata.get("published"),
    }

    payload: bytes
    extension: str
    access_channel: str
    access_url: str
    redistributable: bool
    if epmc_record is not None:
        pmcid = str(epmc_record["pmcid"])
        base_metadata.update(
            {
                "pmcid": pmcid,
                "title": epmc_record.get("title"),
                "europe_pmc_open_access": epmc_record.get("isOpenAccess") == "Y",
            }
        )
        jats_url = f"{_EUROPE_PMC}/{pmcid}/fullTextXML"
        try:
            payload = _fetch_bytes(jats_url, timeout=timeout, accept="application/xml")
            document = jats_to_document(
                payload,
                document_id=document_id,
                metadata={
                    **base_metadata,
                    "access_channel": "europe_pmc_jats",
                    "access_url": jats_url,
                    "redistributable": True,
                },
            )
            extension = "xml"
            access_channel = "europe_pmc_jats"
            access_url = jats_url
            redistributable = True
        except (OSError, RuntimeError, ValueError, urllib.error.URLError):
            access_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
            payload = _fetch_bytes(access_url, timeout=timeout, accept="text/html")
            document = pmc_html_to_document(
                payload,
                document_id=document_id,
                metadata={
                    **base_metadata,
                    "access_channel": "pmc_fulltext_html",
                    "access_url": access_url,
                    "redistributable": False,
                },
            )
            extension = "html"
            access_channel = "pmc_fulltext_html"
            redistributable = False
    elif original_doi.lower().startswith("10.7554/elife."):
        article_match = re.search(r"elife\.(\d+)", original_doi, flags=re.IGNORECASE)
        if article_match is None:
            raise ValueError(f"cannot parse eLife article ID from {original_doi}")
        # The eLife API rejects the generic ``application/json`` Accept value
        # with HTTP 406.  Its versioned vendor media type is stable and is
        # explicitly documented by the API; retain a wildcard fallback for
        # older deployments.
        article = _fetch_json(
            f"{_ELIFE}/{article_match.group(1)}",
            timeout=timeout,
            accept="application/vnd.elife.article-vor+json; version=8, */*",
        )
        access_url = str(article["xml"])
        payload = _fetch_bytes(access_url, timeout=timeout, accept="application/xml")
        document = jats_to_document(
            payload,
            document_id=document_id,
            metadata={
                **base_metadata,
                "title": article.get("title"),
                "license": article.get("copyright", {}).get("license"),
                "access_channel": "elife_jats",
                "access_url": access_url,
                "redistributable": True,
            },
        )
        extension = "xml"
        access_channel = "elife_jats"
        redistributable = True
    else:
        raise FileNotFoundError(
            f"no public full-text source resolved for DOI {original_doi}"
        )

    raw_path = raw_root / f"{digest}.{extension}"
    raw_path.write_bytes(payload)
    document = document.model_copy(
        update={
            "metadata": {
                **document.metadata,
                "raw_path": str(raw_path),
                "raw_sha256": _sha256(raw_path),
            }
        }
    )
    return document, {
        "source_doi": original_doi,
        "resolved_doi": resolved_doi,
        "source_url": source_url,
        "document_id": document_id,
        "status": "staged",
        "access_channel": access_channel,
        "access_url": access_url,
        "redistributable": redistributable,
        "raw_path": str(raw_path),
        "raw_sha256": _sha256(raw_path),
        "element_count": len(document.elements),
    }


def _search_europe_pmc(doi: str, *, timeout: float) -> dict[str, Any] | None:
    query = urllib.parse.urlencode(
        {"query": f'DOI:"{doi}"', "format": "json", "resultType": "core"}
    )
    payload = _fetch_json(f"{_EUROPE_PMC}/search?{query}", timeout=timeout)
    results = payload.get("resultList", {}).get("result", [])
    return results[0] if results else None


def _fetch_json(
    url: str,
    *,
    timeout: float,
    accept: str = "application/json",
) -> dict[str, Any]:
    payload = _fetch_bytes(url, timeout=timeout, accept=accept)
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON source is not an object: {url}")
    return value


def _fetch_bytes(url: str, *, timeout: float, accept: str) -> bytes:
    last_error: Exception | None = None
    for attempt in range(3):
        request = urllib.request.Request(
            url,
            headers={"User-Agent": _USER_AGENT, "Accept": accept},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
            if not payload:
                raise ValueError(f"empty response from {url}")
            return payload
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"failed to fetch {url}: {last_error}")


def _walk_jats(
    node: ET.Element,
    elements: list[DocumentElement],
    document_id: str,
    section_path: list[str],
    parent_id: str | None,
) -> None:
    tag = _local_name(node.tag)
    if tag in _EXCLUDED_XML_CONTAINERS:
        return
    if tag == "sec":
        # JATS wraps the bibliography in a ``sec`` whose title is often
        # "References" or "References and Notes".  Excluding only the nested
        # ``ref-list`` still leaks that heading into the retrieval corpus.
        sec_type = str(node.attrib.get("sec-type", "")).lower()
        node_id = str(node.attrib.get("id", "")).lower()
        title_node = next(
            (child for child in node if _local_name(child.tag) == "title"),
            None,
        )
        heading = _node_text(title_node)
        if (
            sec_type in {"ref-list", "references", "bibliography"}
            or node_id.startswith(("ref-list", "bib"))
            or heading.casefold() in {"references", "references and notes", "bibliography"}
        ):
            return
        current_path = [*section_path, heading] if heading else list(section_path)
        section_id = parent_id
        if heading:
            section_id = _append_element(
                elements,
                document_id,
                ElementType.SECTION,
                heading,
                current_path,
                parent_id,
            )
        for child in node:
            if child is not title_node:
                _walk_jats(
                    child,
                    elements,
                    document_id,
                    current_path,
                    section_id,
                )
        return
    if tag == "p":
        _append_element(
            elements,
            document_id,
            ElementType.PARAGRAPH,
            _node_text(node),
            section_path,
            parent_id,
        )
        return
    if tag == "table-wrap":
        _append_element(
            elements,
            document_id,
            ElementType.TABLE,
            _node_text(node),
            section_path,
            parent_id,
        )
        return
    if tag == "fig":
        caption = next(
            (child for child in node.iter() if _local_name(child.tag) == "caption"),
            None,
        )
        _append_element(
            elements,
            document_id,
            ElementType.CAPTION,
            _node_text(caption),
            section_path,
            parent_id,
        )
        return
    for child in node:
        _walk_jats(child, elements, document_id, section_path, parent_id)


def _append_element(
    elements: list[DocumentElement],
    document_id: str,
    element_type: ElementType,
    text: str,
    section_path: list[str],
    parent_id: str | None = None,
) -> str | None:
    normalized = _normalize_text(text)
    if not normalized:
        return None
    element_id = f"{document_id}:{element_type.value}:{len(elements)}"
    elements.append(
        DocumentElement(
            id=element_id,
            document_id=document_id,
            element_type=element_type,
            text=normalized,
            section_path=list(section_path),
            order=len(elements),
            parent_id=parent_id,
        )
    )
    return element_id


class _PMCBodyParser(HTMLParser):
    """Extract headings and paragraphs from PMC's main-article-body container."""

    def __init__(self, document_id: str, title: str) -> None:
        super().__init__(convert_charrefs=True)
        self.document_id = document_id
        self.title = _normalize_text(title)
        self.elements: list[DocumentElement] = []
        self.section_path: list[str] = []
        self.body_found = False
        self._body_depth = 0
        self._skip_depth = 0
        self._stack: list[tuple[bool, bool, bool]] = []
        self._capture_tag: str | None = None
        self._capture_parts: list[str] = []
        if self.title:
            _append_element(
                self.elements,
                self.document_id,
                ElementType.TITLE,
                self.title,
                [],
            )

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        attributes = {key: value or "" for key, value in attrs}
        classes = set(attributes.get("class", "").split())
        body_entered = "main-article-body" in classes
        if body_entered:
            self._body_depth += 1
            self.body_found = True
        identifier = attributes.get("id", "").lower()
        skip_entered = bool(
            self._body_depth
            and (
                "ref-list" in classes
                or identifier.startswith("ref-list")
                or "fn-group" in classes
                or "supplementary-material" in classes
            )
        )
        if skip_entered:
            self._skip_depth += 1
        capture_entered = False
        if (
            self._body_depth
            and not self._skip_depth
            and self._capture_tag is None
            and tag in {"h2", "h3", "h4", "p"}
        ):
            self._capture_tag = tag
            self._capture_parts = []
            capture_entered = True
        self._stack.append((body_entered, skip_entered, capture_entered))

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self._capture_tag is not None and not self._skip_depth:
            self._capture_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if not self._stack:
            return
        body_entered, skip_entered, capture_entered = self._stack.pop()
        if capture_entered and self._capture_tag is not None:
            text = _normalize_text(" ".join(self._capture_parts))
            capture_tag = self._capture_tag
            self._capture_tag = None
            self._capture_parts = []
            if text:
                if capture_tag.startswith("h"):
                    level = max(0, int(capture_tag[1]) - 2)
                    self.section_path = self.section_path[:level]
                    self.section_path.append(text)
                    _append_element(
                        self.elements,
                        self.document_id,
                        ElementType.SECTION,
                        text,
                        self.section_path,
                    )
                else:
                    _append_element(
                        self.elements,
                        self.document_id,
                        ElementType.PARAGRAPH,
                        text,
                        self.section_path,
                    )
        if skip_entered:
            self._skip_depth -= 1
        if body_entered:
            self._body_depth -= 1


def _first_local(root: ET.Element, name: str) -> ET.Element | None:
    return next(
        (node for node in root.iter() if _local_name(node.tag) == name),
        None,
    )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _node_text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return _normalize_text(" ".join(node.itertext()))


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def _doi(value: str) -> str:
    normalized = value.strip()
    normalized = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", normalized, flags=re.I)
    normalized = re.sub(r"^doi:\s*", "", normalized, flags=re.I)
    return normalized.rstrip("/ ").lower()


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return []


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        value
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for value in [json.loads(line)]
        if isinstance(value, dict)
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "jats_to_document",
    "pmc_html_to_document",
    "prepare_litqa2_eval_corpus",
]
