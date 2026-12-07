"""Optional Docling parser boundary."""

import re
from pathlib import Path

from scirag.schemas import Document, DocumentElement, ElementType

from .base import DocumentParser


class DoclingParser(DocumentParser):
    """Use Docling when installed; keep parsing dependency optional."""

    def parse(self, path: Path) -> Document:
        """Parse a PDF/Docling source or raise an actionable dependency error."""
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise RuntimeError("DoclingParser requires docling; install it only for PDF parsing") from exc
        result = DocumentConverter().convert(str(path))
        text = result.document.export_to_markdown()
        elements = _markdown_to_elements(path.stem, text)
        return Document(id=path.stem, title=path.stem, elements=elements, metadata={"source": "docling", "path": str(path)})


def _markdown_to_elements(document_id: str, markdown: str) -> list[DocumentElement]:
    """Convert Docling Markdown into traceable structural elements."""
    elements: list[DocumentElement] = []
    section_stack: list[str] = []
    section_ids: list[str] = []
    paragraph_lines: list[str] = []
    table_lines: list[str] = []
    equation_lines: list[str] = []
    in_equation = False

    def flush_paragraph() -> None:
        if paragraph_lines:
            _append_element(elements, document_id, ElementType.PARAGRAPH, " ".join(paragraph_lines), section_stack, section_ids)
            paragraph_lines.clear()

    def flush_table() -> None:
        if table_lines:
            _append_element(elements, document_id, ElementType.TABLE, "\n".join(table_lines), section_stack, section_ids)
            table_lines.clear()

    def flush_equation() -> None:
        if equation_lines:
            _append_element(elements, document_id, ElementType.EQUATION, "\n".join(equation_lines).strip("$"), section_stack, section_ids)
            equation_lines.clear()

    lines = markdown.splitlines()
    for line in lines:
        stripped = line.strip()
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", stripped)
        if heading:
            flush_paragraph(); flush_table(); flush_equation()
            level = len(heading.group(1))
            section_stack[:] = section_stack[: level - 1]
            section_ids[:] = section_ids[: level - 1]
            section_stack.append(heading.group(2))
            section_id = f"{document_id}:section:{len(elements)}"
            section_ids.append(section_id)
            elements.append(DocumentElement(id=section_id, document_id=document_id, element_type=ElementType.SECTION, text=heading.group(2), section_path=list(section_stack), order=len(elements), parent_id=section_ids[-2] if len(section_ids) > 1 else None))
            continue
        if stripped.startswith("$$") or (in_equation and stripped.endswith("$$")):
            flush_paragraph(); flush_table()
            equation_lines.append(stripped)
            if not in_equation and stripped.endswith("$$") and len(stripped) > 4:
                in_equation = False
                flush_equation()
            else:
                in_equation = not in_equation
            if not in_equation:
                flush_equation()
            continue
        if in_equation:
            equation_lines.append(stripped)
            continue
        if stripped.startswith("|"):
            flush_paragraph(); flush_equation()
            table_lines.append(stripped)
            continue
        if stripped.startswith("!["):
            flush_paragraph(); flush_table(); flush_equation()
            _append_element(elements, document_id, ElementType.FIGURE, stripped, section_stack, section_ids)
            continue
        if not stripped:
            flush_paragraph(); flush_table(); flush_equation()
            continue
        flush_table(); flush_equation()
        paragraph_lines.append(stripped)
    flush_paragraph(); flush_table(); flush_equation()
    if not elements and markdown.strip():
        _append_element(elements, document_id, ElementType.OTHER, markdown.strip(), section_stack, section_ids)
    return elements


def _append_element(elements: list[DocumentElement], document_id: str, element_type: ElementType, text: str, section_path: list[str], section_ids: list[str]) -> None:
    """Append one element with deterministic IDs and section provenance."""
    if not text.strip():
        return
    elements.append(DocumentElement(id=f"{document_id}:{element_type.value}:{len(elements)}", document_id=document_id, element_type=element_type, text=text.strip(), section_path=list(section_path), order=len(elements), parent_id=section_ids[-1] if section_ids else None))
