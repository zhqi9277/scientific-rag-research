"""Query schema for retrieval and downstream QA."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Query(BaseModel):
    """A question with document-local gold evidence annotations."""

    model_config = ConfigDict(extra="forbid")

    id: str
    document_id: str
    text: str
    gold_element_ids: list[str] = Field(default_factory=list)
    answer: str | None = None
    question_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

