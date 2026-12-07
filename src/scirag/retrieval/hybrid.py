"""Simple reciprocal-rank hybrid retriever."""

import numpy as np

from scirag.schemas import Query, RetrievalResult

from .base import BaseRetriever


class HybridRetriever(BaseRetriever):
    """Fuse two retrievers with reciprocal rank fusion."""

    def __init__(self, dense: BaseRetriever, sparse: BaseRetriever, k: int = 60) -> None:
        self.dense = dense
        self.sparse = sparse
        self.k = k

    def retrieve(self, query: Query, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[RetrievalResult]:
        """Return RRF-fused candidates."""
        return self._fuse(self.dense.retrieve(query, top_k, allowed_document_ids), self.sparse.retrieve(query, top_k, allowed_document_ids), top_k)

    def retrieve_dense_vector(self, query: Query, vector: np.ndarray, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[RetrievalResult]:
        """Return fused candidates using a pre-encoded dense query vector."""
        dense = self.dense.retrieve_vector(query, vector, top_k, allowed_document_ids) if hasattr(self.dense, "retrieve_vector") else self.dense.retrieve(query, top_k, allowed_document_ids)
        return self._fuse(dense, self.sparse.retrieve(query, top_k, allowed_document_ids), top_k)

    def _fuse(self, dense: list[RetrievalResult], sparse: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        merged: dict[str, RetrievalResult] = {}
        scores: dict[str, float] = {}
        for results in (dense, sparse):
            for result in results:
                merged[result.unit_id] = result
                scores[result.unit_id] = scores.get(result.unit_id, 0.0) + 1.0 / (self.k + result.rank)
        ordered = sorted(merged.values(), key=lambda result: -scores[result.unit_id])[:top_k]
        return [result.model_copy(update={"rank": rank, "score": scores[result.unit_id], "metadata": {**result.metadata, "fusion": "rrf"}}) for rank, result in enumerate(ordered, start=1)]
