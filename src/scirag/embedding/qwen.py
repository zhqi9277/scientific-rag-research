"""Qwen3 embedding adapter using Sentence Transformers' current encode API."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from .base import BaseEmbedder


class QwenEmbedder(BaseEmbedder):
    """Lazy wrapper around ``SentenceTransformer`` for Qwen3 embeddings."""

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", *, batch_size: int = 32, max_length: int = 8192, device: str | None = None, normalize: bool = True) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.normalize = normalize
        self._model: object | None = None

    def _load(self) -> object:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("QwenEmbedder requires sentence-transformers; install the hf extra") from exc
            kwargs: dict[str, Any] = {"trust_remote_code": True}
            if self.device:
                kwargs["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kwargs)
            if hasattr(self._model, "max_seq_length"):
                self._model.max_seq_length = self.max_length
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode text batches with normalized numpy output."""
        model = self._load()
        values = model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=self.normalize, convert_to_numpy=True, show_progress_bar=False)  # type: ignore[attr-defined]
        return np.asarray(values, dtype=np.float32)
