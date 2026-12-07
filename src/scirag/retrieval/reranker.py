"""Optional Qwen3 reranker adapter."""

from collections.abc import Sequence
from typing import Any

from scirag.schemas import Query, RetrievalResult


class QwenReranker:
    """Lazy cross-encoder wrapper; retrieval remains valid without this extra."""

    def __init__(self, model_name: str = "Qwen/Qwen3-Reranker-0.6B", device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError("QwenReranker requires sentence-transformers; install the hf extra") from exc
            kwargs: dict[str, Any] = {"trust_remote_code": True}
            if self.device:
                kwargs["device"] = self.device
            self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def rerank(self, query: Query, results: Sequence[RetrievalResult], unit_texts: dict[str, str]) -> list[RetrievalResult]:
        """Rerank retrieved candidates with a cross encoder."""
        model = self._load()
        pairs = [(query.text, unit_texts[result.unit_id]) for result in results]
        scores = model.predict(pairs)
        ordered = sorted(zip(results, scores), key=lambda pair: -float(pair[1]))
        return [result.model_copy(update={"score": float(score), "rank": rank}) for rank, (result, score) in enumerate(ordered, start=1)]
