"""Dense cosine-similarity index with a NumPy fallback."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from scirag.embedding import BaseEmbedder
from scirag.schemas import EvidenceUnit

from .base import BaseIndex


class DenseIndex(BaseIndex):
    """Dense index using FAISS when available, otherwise NumPy inner product."""

    def __init__(self, embedder: BaseEmbedder, metadata: dict[str, object] | None = None) -> None:
        self.embedder = embedder
        self.metadata = dict(metadata or {})
        self.units: list[EvidenceUnit] = []
        self.vectors: np.ndarray | None = None
        self._faiss_index: Any = None

    def build(self, units: list[EvidenceUnit]) -> None:
        """Encode units and build a normalized inner-product index."""
        self.units = list(units)
        self.vectors = _normalize(self.embedder.encode_documents([unit.retrieval_text or unit.text for unit in units])) if units else np.empty((0, 0), dtype=np.float32)
        try:
            import faiss

            if len(self.vectors):
                self._faiss_index = faiss.IndexFlatIP(self.vectors.shape[1])
                self._faiss_index.add(self.vectors)
        except (ImportError, OSError):
            self._faiss_index = None

    def search(self, query: str, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[tuple[EvidenceUnit, float]]:
        """Return top-k units by cosine similarity."""
        if self.vectors is None:
            raise RuntimeError("index has not been built")
        if not self.units:
            return []
        query_vector = _normalize(self.embedder.encode_query(query).reshape(1, -1))[0]
        return self.search_vector(query_vector, top_k, allowed_document_ids)

    def search_vector(self, query_vector: np.ndarray, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[tuple[EvidenceUnit, float]]:
        """Return top-k units for an already encoded query vector."""
        if self.vectors is None:
            raise RuntimeError("index has not been built")
        if not self.units:
            return []
        k = min(max(top_k, 0), len(self.units))
        query_vector = _normalize(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))[0]
        if allowed_document_ids is None and self._faiss_index is not None:
            scores, ids = self._faiss_index.search(query_vector[None, :], k)
            return [(self.units[int(i)], float(score)) for i, score in zip(ids[0], scores[0]) if i >= 0]
        scores = self.vectors @ query_vector
        order = np.argsort(-scores)
        results: list[tuple[EvidenceUnit, float]] = []
        for index in order:
            unit = self.units[int(index)]
            if allowed_document_ids is not None and unit.document_id not in allowed_document_ids:
                continue
            results.append((unit, float(scores[int(index)])))
            if len(results) >= k:
                break
        return results

    def save(self, path: Path) -> None:
        """Persist vectors and unit metadata to a directory."""
        path.mkdir(parents=True, exist_ok=True)
        if self.vectors is None:
            raise RuntimeError("index has not been built")
        np.save(path / "vectors.npy", self.vectors)
        (path / "units.json").write_text(json.dumps([unit.model_dump(mode="json") for unit in self.units], ensure_ascii=False, indent=2), encoding="utf-8")
        index_metadata = {"embedding_model": self.embedder.model_name, "dimension": int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0, **self.metadata}
        (path / "index_meta.json").write_text(json.dumps(index_metadata, indent=2), encoding="utf-8")
        if self._faiss_index is not None:
            try:
                import faiss

                faiss.write_index(self._faiss_index, str(path / "index.faiss"))
            except (ImportError, OSError):
                pass

    def load(self, path: Path) -> None:
        """Load vectors and unit metadata previously written by :meth:`save`."""
        self.vectors = np.load(path / "vectors.npy")
        payload = json.loads((path / "units.json").read_text(encoding="utf-8"))
        self.units = [EvidenceUnit.model_validate(item) for item in payload]
        meta_path = path / "index_meta.json"
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self._faiss_index = None
        faiss_path = path / "index.faiss"
        if faiss_path.exists():
            try:
                import faiss

                self._faiss_index = faiss.read_index(str(faiss_path))
            except (ImportError, OSError):
                self._faiss_index = None


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)
