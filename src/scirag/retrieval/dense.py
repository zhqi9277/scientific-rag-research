"""Dense retriever."""

import numpy as np

from scirag.indexing import DenseIndex
from scirag.schemas import Query, RetrievalResult

from .base import BaseRetriever


class DenseRetriever(BaseRetriever):
    """Convert dense-index results to the canonical result schema."""

    def __init__(self, index: DenseIndex) -> None:
        self.index = index

    def retrieve(self, query: Query, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[RetrievalResult]:
        """Retrieve top-k candidates."""
        return self.retrieve_vector(query, self.index.embedder.encode_query(query.text), top_k, allowed_document_ids)

    def retrieve_vector(self, query: Query, vector: np.ndarray, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[RetrievalResult]:
        """Retrieve candidates from a pre-encoded query vector."""
        return [RetrievalResult(query_id=query.id, unit_id=unit.id, score=score, rank=rank, token_count=unit.token_count, element_ids=unit.element_ids, metadata=unit.metadata) for rank, (unit, score) in enumerate(self.index.search_vector(vector, top_k, allowed_document_ids), start=1)]
