"""Embedding interfaces."""

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class BaseEmbedder(ABC):
    """Common embedding interface used by dense retrieval."""

    model_name: str = "unknown"

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into a two-dimensional floating-point array."""

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode database-side texts; symmetric embedders use ``encode``."""
        return self.encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Encode query-side texts; symmetric embedders use ``encode``."""
        return self.encode(texts)

    def encode_query(self, text: str) -> np.ndarray:
        """Encode one query and return a one-dimensional vector."""
        return self.encode_queries([text])[0]


class HashEmbedder(BaseEmbedder):
    """Dependency-free deterministic hashing embedder for smoke tests."""

    model_name = "hash-embedder"

    def __init__(self, dimension: int = 256) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Map word features to a normalized signed hashing vector."""
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest, "big") % self.dimension
                sign_digest = hashlib.blake2b((token + "#sign").encode("utf-8"), digest_size=1).digest()
                result[row, index] += 1.0 if sign_digest[0] % 2 else -1.0
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        return result / np.maximum(norms, 1e-12)
