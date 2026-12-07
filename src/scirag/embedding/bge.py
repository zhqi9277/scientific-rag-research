"""BGE-M3 adapter sharing the Sentence Transformers interface."""

from typing import Any

from .qwen import QwenEmbedder


class BGEEmbedder(QwenEmbedder):
    """Sentence Transformers wrapper for BGE-family encoders."""

    def __init__(self, model_name: str = "BAAI/bge-m3", **kwargs: Any) -> None:
        super().__init__(model_name=model_name, **kwargs)
