"""Document parser interface."""

from abc import ABC, abstractmethod
from pathlib import Path

from scirag.schemas import Document


class DocumentParser(ABC):
    """Parse one source file into the canonical document schema."""

    @abstractmethod
    def parse(self, path: Path) -> Document:
        """Parse a document."""

