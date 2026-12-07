"""Dependency-free BM25 index."""

import json
import math
import re
from collections import Counter
from pathlib import Path

from scirag.schemas import EvidenceUnit

from .base import BaseIndex


class BM25Index(BaseIndex):
    """Okapi BM25 with a small, inspectable implementation."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, metadata: dict[str, object] | None = None) -> None:
        self.k1 = k1
        self.b = b
        self.metadata = dict(metadata or {})
        self.units: list[EvidenceUnit] = []
        self.term_counts: list[Counter[str]] = []
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0

    def build(self, units: list[EvidenceUnit]) -> None:
        """Build document-frequency statistics."""
        self.units = list(units)
        self.term_counts = [Counter(_tokens(unit.retrieval_text or unit.text)) for unit in self.units]
        self.avgdl = sum(sum(counter.values()) for counter in self.term_counts) / max(len(self.units), 1)
        df: Counter[str] = Counter()
        for counter in self.term_counts:
            df.update(counter.keys())
        n = len(self.units)
        self.idf = {term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, query: str, top_k: int = 50, allowed_document_ids: set[str] | None = None) -> list[tuple[EvidenceUnit, float]]:
        """Return top-k units by BM25 score."""
        if not self.units:
            return []
        query_terms = _tokens(query)
        scored: list[tuple[EvidenceUnit, float]] = []
        for unit, counter in zip(self.units, self.term_counts):
            if allowed_document_ids is not None and unit.document_id not in allowed_document_ids:
                continue
            length = sum(counter.values())
            score = 0.0
            for term in query_terms:
                frequency = counter.get(term, 0)
                if not frequency:
                    continue
                score += self.idf.get(term, 0.0) * frequency * (self.k1 + 1) / (frequency + self.k1 * (1 - self.b + self.b * length / max(self.avgdl, 1e-12)))
            scored.append((unit, score))
        return sorted(scored, key=lambda item: -item[1])[: max(top_k, 0)]

    def save(self, path: Path) -> None:
        """Persist units and BM25 parameters."""
        path.mkdir(parents=True, exist_ok=True)
        payload = {"k1": self.k1, "b": self.b, "metadata": self.metadata, "units": [unit.model_dump(mode="json") for unit in self.units]}
        (path / "bm25.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self, path: Path) -> None:
        """Load a BM25 index and rebuild its statistics."""
        payload = json.loads((path / "bm25.json").read_text(encoding="utf-8"))
        self.k1 = float(payload["k1"])
        self.b = float(payload["b"])
        self.metadata = dict(payload.get("metadata", {}))
        self.build([EvidenceUnit.model_validate(item) for item in payload["units"]])


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)
