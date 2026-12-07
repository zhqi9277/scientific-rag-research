"""Evidence-unit schema shared by every unitizer."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EvidenceUnit(BaseModel):
    """An indexable and traceable evidence unit."""

    model_config = ConfigDict(extra="forbid")

    id: str
    document_id: str
    text: str
    retrieval_text: str | None = None
    element_ids: list[str] = Field(default_factory=list)
    anchor_id: str | None = None
    relation_ids: list[str] = Field(default_factory=list)
    token_count: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
