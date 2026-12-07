"""Canonical document-element schema definitions.

Keeping element types in their own module mirrors the project schema layout and
allows later parsers to depend on element records without importing the whole
document aggregate.
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ElementType(StrEnum):
    """Supported scientific document element types."""

    TITLE = "title"
    ABSTRACT = "abstract"
    SECTION = "section"
    PARAGRAPH = "paragraph"
    SENTENCE = "sentence"
    TABLE = "table"
    TABLE_ROW = "table_row"
    FIGURE = "figure"
    CAPTION = "caption"
    EQUATION = "equation"
    OTHER = "other"


class DocumentElement(BaseModel):
    """A traceable element in a scientific document."""

    model_config = ConfigDict(extra="forbid")

    id: str
    document_id: str
    element_type: ElementType
    text: str = ""
    section_path: list[str] = Field(default_factory=list)
    page: int | None = None
    order: int = 0
    parent_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
