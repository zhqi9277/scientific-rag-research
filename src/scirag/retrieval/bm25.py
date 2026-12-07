"""BM25 retriever."""

from scirag.indexing import BM25Index
from scirag.schemas import Query, RetrievalResult

from .base import BaseRetriever


class BM25Retriever(BaseRetriever):
    """Convert BM25-index results to the canonical result schema."""

    def __init__(self, index: BM25Index) -> None:
        self.index = index

    def retrieve(self, query: Query, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[RetrievalResult]:
        """Retrieve top-k candidates."""
        return [RetrievalResult(query_id=query.id, unit_id=unit.id, score=score, rank=rank, token_count=unit.token_count, element_ids=unit.element_ids, metadata=unit.metadata) for rank, (unit, score) in enumerate(self.index.search(query.text, top_k, allowed_document_ids), start=1)]
