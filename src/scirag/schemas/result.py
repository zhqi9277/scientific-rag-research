"""Retrieval result schema."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RetrievalResult(BaseModel):
    """A ranked unit returned for a query."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    unit_id: str
    score: float
    rank: int = Field(ge=1)
    token_count: int = Field(default=0, ge=0)
    element_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

