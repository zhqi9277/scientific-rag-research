"""Parent-child unitization baseline."""

from scirag.schemas import Document, EvidenceUnit

from .base import Unitizer


class ParentChildUnitizer(Unitizer):
    """Index compact children while returning their larger parent context."""

    def __init__(self, child_size: int = 256, parent_size: int = 1024) -> None:
        self.child_size = child_size
        self.parent_size = parent_size

    def build(self, document: Document, graph: object = None) -> list[EvidenceUnit]:
        """Index each child payload while returning its matched parent payload.

        ``EvidenceUnit.retrieval_text`` is the compact child view consumed by
        both dense and BM25 indexes. ``text``, ``token_count`` and
        ``element_ids`` remain the larger parent payload evaluated and packed
        under the shared reader-context budget.
        """
        from .fixed import FixedUnitizer

        parents = FixedUnitizer(self.parent_size).build(document)
        children = FixedUnitizer(self.child_size).build(document)
        result: list[EvidenceUnit] = []
        for child in children:
            parent = next((p for p in parents if set(child.element_ids) & set(p.element_ids)), None)
            if parent is None:
                result.append(child.model_copy(update={"metadata": {**child.metadata, "method": "parent_child"}}))
                continue
            result.append(
                parent.model_copy(
                    update={
                        "id": f"{document.id}:parent_child:{len(result)}",
                        "retrieval_text": child.text,
                        "anchor_id": child.element_ids[0] if child.element_ids else None,
                        "metadata": {
                            **parent.metadata,
                            "method": "parent_child",
                            "child_unit_id": child.id,
                            "child_element_ids": list(child.element_ids),
                            "parent_unit_id": parent.id,
                        },
                    }
                )
            )
        return result
