"""Generic JSON document loader for HiChunk-style evaluation files."""

from pathlib import Path

from .base import DatasetBundle
from .qasper import QASPERLoader


class HiChunkLoader(QASPERLoader):
    """Reuse the normalized loader while preserving dataset metadata."""

    def load(self, root: Path, split: str) -> DatasetBundle:
        """Load a HiChunk-compatible JSON split."""
        bundle = super().load(root, split)
        bundle.metadata["name"] = "hichunk"
        return bundle

