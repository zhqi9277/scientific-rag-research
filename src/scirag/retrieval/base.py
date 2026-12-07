"""Retriever interfaces."""

from abc import ABC, abstractmethod

from scirag.schemas import Query, RetrievalResult


class BaseRetriever(ABC):
    """Retrieve ranked units before token-budget packing."""

    @abstractmethod
    def retrieve(self, query: Query, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[RetrievalResult]:
        """Retrieve candidates for a query."""
