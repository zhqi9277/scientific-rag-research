"""Adapter boundary for the official HiChunk implementation."""

from collections.abc import Callable

from scirag.schemas import Document, EvidenceUnit

from .base import Unitizer
from .recursive import RecursiveUnitizer


class HiChunkUnitizer(Unitizer):
    """Adapt an externally supplied HiChunk callable to the common schema.

    The default is a clearly-labelled conservative fallback. A production run
    must pass ``official_builder`` and record its repository/commit in metadata.
    """

    def __init__(self, official_builder: Callable[[Document], list[EvidenceUnit]] | None = None, chunk_size: int = 512) -> None:
        self.official_builder = official_builder
        self.chunk_size = chunk_size

    def build(self, document: Document, graph: object = None) -> list[EvidenceUnit]:
        """Build HiChunk units or a marked fallback when the dependency is absent."""
        if self.official_builder is not None:
            units = self.official_builder(document)
            return [unit.model_copy(update={"metadata": {**unit.metadata, "method": "hichunk"}}) for unit in units]
        units = RecursiveUnitizer(self.chunk_size).build(document)
        return [unit.model_copy(update={"metadata": {**unit.metadata, "method": "hichunk", "implementation": "fallback_requires_official_adapter"}}) for unit in units]

