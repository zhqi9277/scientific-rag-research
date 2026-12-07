"""Dataset loader interfaces."""

from abc import ABC, abstractmethod
from pathlib import Path

from scirag.schemas import Document, Query


class DatasetBundle:
    """Documents and queries for one official split."""

    def __init__(self, documents: list[Document], queries: list[Query], metadata: dict[str, object] | None = None) -> None:
        self.documents = documents
        self.queries = queries
        self.metadata = metadata or {}


class DatasetLoader(ABC):
    """Common dataset loading contract."""

    @abstractmethod
    def load(self, root: Path, split: str) -> DatasetBundle:
        """Load one official split without re-splitting."""

