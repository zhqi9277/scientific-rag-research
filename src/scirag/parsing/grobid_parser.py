"""Optional GROBID HTTP/TEI parser boundary."""

import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

from scirag.schemas import Document, DocumentElement, ElementType

from .base import DocumentParser


class GrobidParser(DocumentParser):
    """Call GROBID's ``processFulltextDocument`` endpoint and parse TEI XML."""

    def __init__(self, endpoint: str = "http://localhost:8070", timeout: float = 120.0) -> None:
        self.endpoint = endpoint
        self.timeout = timeout

    def parse(self, path: Path) -> Document:
        """Submit one PDF to GROBID and convert the returned TEI document."""
        boundary = uuid.uuid4().hex
        body = _multipart_pdf(path, boundary)
        request = urllib.request.Request(
            f"{self.endpoint.rstrip('/')}/api/processFulltextDocument",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/xml"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                tei = response.read().decode("utf-8")
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"GROBID request failed for {self.endpoint}: {exc}") from exc
        return _tei_to_document(path.stem, tei, self.endpoint)


def _multipart_pdf(path: Path, boundary: str) -> bytes:
    """Build the multipart payload expected by GROBID."""
    content = path.read_bytes()
    prefix = f"--{boundary}\r\nContent-Disposition: form-data; name=\"input\"; filename=\"{path.name}\"\r\nContent-Type: application/pdf\r\n\r\n".encode()
    return prefix + content + f"\r\n--{boundary}--\r\n".encode()


def _tei_to_document(document_id: str, tei: str, endpoint: str) -> Document:
    """Convert a minimal GROBID TEI document into canonical elements."""
    try:
        root = ET.fromstring(tei)
    except ET.ParseError as exc:
        raise ValueError("GROBID returned invalid TEI XML") from exc
    namespace = "{http://www.tei-c.org/ns/1.0}"
    title_node = root.find(f".//{namespace}titleStmt/{namespace}title")
    title = _text(title_node)
    elements: list[DocumentElement] = []
    if title:
        elements.append(DocumentElement(id=f"{document_id}:title", document_id=document_id, element_type=ElementType.TITLE, text=title, order=len(elements)))
    abstract_node = root.find(f".//{namespace}abstract")
    abstract = _text(abstract_node)
    if abstract:
        elements.append(DocumentElement(id=f"{document_id}:abstract", document_id=document_id, element_type=ElementType.ABSTRACT, text=abstract, order=len(elements)))
    body = root.find(f".//{namespace}body")
    if body is not None:
        _append_divisions(elements, document_id, body, [], namespace)
    if not elements:
        elements.append(DocumentElement(id=f"{document_id}:body", document_id=document_id, element_type=ElementType.OTHER, text=_text(root), order=0))
    return Document(id=document_id, title=title or document_id, abstract=abstract, elements=elements, metadata={"source": "grobid", "endpoint": endpoint})


def _append_divisions(elements: list[DocumentElement], document_id: str, node: ET.Element, section_path: list[str], namespace: str) -> None:
    """Recursively append TEI divisions and their content."""
    for division in node.findall(f"./{namespace}div"):
        heading = _text(division.find(f"./{namespace}head"))
        current_path = section_path + [heading] if heading else list(section_path)
        section_id = f"{document_id}:section:{len(elements)}"
        if heading:
            elements.append(DocumentElement(id=section_id, document_id=document_id, element_type=ElementType.SECTION, text=heading, section_path=current_path, order=len(elements), parent_id=None))
        for child in division:
            local_name = child.tag.rsplit("}", 1)[-1]
            if local_name == "p":
                _append_tei_element(elements, document_id, ElementType.PARAGRAPH, _text(child), current_path, section_id if heading else None)
            elif local_name == "figure":
                _append_tei_element(elements, document_id, ElementType.FIGURE, _text(child), current_path, section_id if heading else None)
            elif local_name == "table":
                _append_tei_element(elements, document_id, ElementType.TABLE, _text(child), current_path, section_id if heading else None)
            elif local_name == "formula":
                _append_tei_element(elements, document_id, ElementType.EQUATION, _text(child), current_path, section_id if heading else None)
            elif local_name == "div":
                _append_division_node(elements, document_id, child, current_path, namespace)


def _append_division_node(elements: list[DocumentElement], document_id: str, division: ET.Element, section_path: list[str], namespace: str) -> None:
    """Append one nested division without constructing a synthetic XML root."""
    heading = _text(division.find(f"./{namespace}head"))
    current_path = section_path + [heading] if heading else list(section_path)
    section_id = f"{document_id}:section:{len(elements)}"
    if heading:
        elements.append(DocumentElement(id=section_id, document_id=document_id, element_type=ElementType.SECTION, text=heading, section_path=current_path, order=len(elements), parent_id=None))
    for child in division:
        local_name = child.tag.rsplit("}", 1)[-1]
        if local_name == "p":
            _append_tei_element(elements, document_id, ElementType.PARAGRAPH, _text(child), current_path, section_id if heading else None)
        elif local_name == "div":
            _append_division_node(elements, document_id, child, current_path, namespace)
        elif local_name in {"figure", "table", "formula"}:
            element_type = {"figure": ElementType.FIGURE, "table": ElementType.TABLE, "formula": ElementType.EQUATION}[local_name]
            _append_tei_element(elements, document_id, element_type, _text(child), current_path, section_id if heading else None)


def _append_tei_element(elements: list[DocumentElement], document_id: str, element_type: ElementType, text: str, section_path: list[str], parent_id: str | None) -> None:
    """Append one non-empty TEI content element."""
    if text.strip():
        elements.append(DocumentElement(id=f"{document_id}:{element_type.value}:{len(elements)}", document_id=document_id, element_type=element_type, text=text.strip(), section_path=list(section_path), order=len(elements), parent_id=parent_id))


def _text(node: ET.Element | None) -> str:
    """Return normalized text content for a TEI node."""
    return " ".join("".join(node.itertext()).split()) if node is not None else ""
