"""Relation and dependency-graph schemas."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RelationType(StrEnum):
    """Relations used by SciUnit and future evidence-chain work."""

    CONTAINS = "contains"
    REFERS_TO = "refers_to"
    CAPTION_OF = "caption_of"
    REPORTS = "reports"
    EVALUATES_ON = "evaluates_on"
    USES_METRIC = "uses_metric"
    COMPARES_WITH = "compares_with"
    QUALIFIES = "qualifies"
    JOINTLY_REQUIRED = "jointly_required"


class Relation(BaseModel):
    """A directed, provenance-aware relation between document elements."""

    model_config = ConfigDict(extra="forbid")

    id: str
    document_id: str
    source_id: str
    target_id: str
    relation_type: RelationType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
