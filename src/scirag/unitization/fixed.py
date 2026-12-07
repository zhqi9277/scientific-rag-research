"""Fixed-token unitization baseline."""

import re

from scirag.schemas import Document, EvidenceUnit

from .base import Unitizer, token_count


class FixedUnitizer(Unitizer):
    """Pack consecutive elements into fixed approximate-token windows."""

    def __init__(self, chunk_size: int = 512, overlap_tokens: int = 0) -> None:
        if chunk_size <= 0 or overlap_tokens < 0 or overlap_tokens >= chunk_size:
            raise ValueError("chunk_size must be positive and overlap_tokens in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.overlap_tokens = overlap_tokens

    def build(self, document: Document, graph: object = None) -> list[EvidenceUnit]:
        """Return deterministic fixed windows while retaining source IDs."""
        elements = [e for e in sorted(document.elements, key=lambda x: x.order) if e.text.strip()]
        tokens: list[tuple[str, str]] = []
        for element in elements:
            tokens.extend((token, element.id) for token in re.findall(r"\w+|[^\w\s]", element.text, flags=re.UNICODE))
        units: list[EvidenceUnit] = []
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            window = tokens[start:end]
            text = " ".join(token for token, _ in window)
            element_ids = list(dict.fromkeys(element_id for _, element_id in window))
            units.append(EvidenceUnit(id=f"{document.id}:fixed:{len(units)}", document_id=document.id, text=text, element_ids=element_ids, token_count=token_count(text), metadata={"method": "fixed", "chunk_size": self.chunk_size}))
            if end >= len(tokens):
                break
            start = max(start + 1, end - self.overlap_tokens)
        return units
