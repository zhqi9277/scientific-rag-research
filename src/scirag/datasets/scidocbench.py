"""Generic SciDocBench/SciDocIR normalized loader."""

from pathlib import Path

from .base import DatasetBundle
from .qasper import QASPERLoader


class SciDocBenchLoader(QASPERLoader):
    """Load a locally normalized SciDocBench JSON split."""

    def load(self, root: Path, split: str) -> DatasetBundle:
        """Load a split while labelling its origin."""
        bundle = super().load(root, split)
        bundle.metadata["name"] = "scidocbench"
        return bundle

