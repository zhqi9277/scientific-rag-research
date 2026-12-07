"""Canonical document aggregate schema."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .element import DocumentElement, ElementType

__all__ = ["Document", "DocumentElement", "ElementType"]

class Document(BaseModel):
    """A normalized scientific document with ordered elements."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str = ""
    abstract: str = ""
    elements: list[DocumentElement] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
