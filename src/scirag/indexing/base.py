"""Index interfaces."""

from abc import ABC, abstractmethod
from pathlib import Path

from scirag.schemas import EvidenceUnit


class BaseIndex(ABC):
    """Common index interface for dense and sparse stores."""

    @abstractmethod
    def build(self, units: list[EvidenceUnit]) -> None:
        """Build an index from units."""

    @abstractmethod
    def search(self, query: str, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[tuple[EvidenceUnit, float]]:
        """Return ranked units and scores."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist index data and metadata."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load index data and metadata."""
