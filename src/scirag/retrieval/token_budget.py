"""Fair token-budget packing."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scirag.schemas import DocumentElement, EvidenceUnit, Relation, RelationType, RetrievalResult
from scirag.unitization import token_count


@dataclass(frozen=True)
class PackedContext:
    """Packed ranked results and accounting metadata."""

    results: list[RetrievalResult]
    budget: int
    actual_tokens: int
    overflow: str
    context_text: str = ""


class TokenBudgetPacker:
    """Pack ranked units under a fixed context budget."""

    def __init__(self, budget: int, overflow: str = "skip") -> None:
        if budget <= 0:
            raise ValueError("budget must be positive")
        if overflow not in {"skip", "truncate", "allow_overflow"}:
            raise ValueError("overflow must be skip, truncate, or allow_overflow")
        self.budget = budget
        self.overflow = overflow

    def pack(self, results: list[RetrievalResult]) -> PackedContext:
        """Consume results in rank order and record actual token usage."""
        selected: list[RetrievalResult] = []
        used = 0
        for result in sorted(results, key=lambda item: item.rank):
            remaining = self.budget - used
            if result.token_count <= remaining:
                selected.append(result)
                used += result.token_count
                continue
            if self.overflow == "allow_overflow":
                selected.append(result)
                used += result.token_count
            elif self.overflow == "truncate" and remaining > 0:
                selected.append(result.model_copy(update={"token_count": remaining, "metadata": {**result.metadata, "truncated": True}}))
                used = self.budget
            if self.overflow != "allow_overflow":
                continue
        return PackedContext(results=selected, budget=self.budget, actual_tokens=used, overflow=self.overflow)


class DiversityTokenBudgetPacker(TokenBudgetPacker):
    """Greedily pack relevant, non-redundant evidence under a token budget.

    At each step, the selector combines normalized retrieval relevance with the
    fraction of a candidate's source elements not already represented in the
    context. The same packer can be applied to any unitization strategy; it
    does not inspect gold evidence.
    """

    def __init__(self, budget: int, relevance_weight: float = 0.75, rank_constant: int = 60) -> None:
        super().__init__(budget)
        if not 0.0 <= relevance_weight <= 1.0:
            raise ValueError("relevance_weight must be between 0 and 1")
        if rank_constant < 0:
            raise ValueError("rank_constant must be non-negative")
        self.relevance_weight = relevance_weight
        self.rank_constant = rank_constant

    def pack(self, results: list[RetrievalResult]) -> PackedContext:
        """Select fitting results by marginal relevance and element coverage."""
        remaining = list(results)
        selected: list[RetrievalResult] = []
        covered_element_ids: set[str] = set()
        used = 0
        relevance = {
            result.unit_id: 1.0 / (self.rank_constant + result.rank)
            for result in remaining
        }
        max_relevance = max(relevance.values(), default=0.0)

        while remaining:
            choices: list[tuple[float, int, RetrievalResult, set[str]]] = []
            for result in remaining:
                if result.token_count > self.budget - used:
                    continue
                element_ids = set(result.element_ids)
                novelty = len(element_ids - covered_element_ids) / max(len(element_ids), 1)
                normalized_relevance = relevance[result.unit_id] / max_relevance if max_relevance > 0.0 else 0.0
                utility = self.relevance_weight * normalized_relevance + (1.0 - self.relevance_weight) * novelty
                choices.append((utility, -result.rank, result, element_ids))
            if not choices:
                break

            _, _, chosen, chosen_element_ids = max(choices, key=lambda item: (item[0], item[1]))
            remaining.remove(chosen)
            selected.append(
                chosen.model_copy(
                    update={
                        "rank": len(selected) + 1,
                        "metadata": {
                            **chosen.metadata,
                            "context_selection": "coverage_mmr",
                            "original_rank": chosen.rank,
                        },
                    }
                )
            )
            used += chosen.token_count
            covered_element_ids.update(chosen_element_ids)

        return PackedContext(results=selected, budget=self.budget, actual_tokens=used, overflow="coverage_mmr")


class RelationExpansionPacker:
    """Pack an anchor first, then bounded relation neighbors under one budget.

    The retrieved units and their ranks are unchanged.  Expansion is performed
    only after retrieval, uses same-document edges, and excludes structural
    ``CONTAINS`` relations by default to avoid section-level fan-out.
    """

    def __init__(
        self,
        budget: int,
        elements: Mapping[str, DocumentElement],
        relations: Sequence[Relation],
        *,
        max_hops: int = 1,
        max_neighbors_per_anchor: int = 8,
        min_confidence: float = 0.5,
        excluded_relation_types: Sequence[RelationType] = (RelationType.CONTAINS,),
    ) -> None:
        if budget <= 0:
            raise ValueError("budget must be positive")
        if max_hops < 0 or max_neighbors_per_anchor < 0:
            raise ValueError("max_hops and max_neighbors_per_anchor must be non-negative")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        self.budget = budget
        self.elements = dict(elements)
        self.max_hops = max_hops
        self.max_neighbors_per_anchor = max_neighbors_per_anchor
        self.min_confidence = min_confidence
        excluded = set(excluded_relation_types)
        self._adjacency: dict[str, list[tuple[str, Relation]]] = defaultdict(list)
        for relation in relations:
            if relation.relation_type in excluded or relation.confidence < min_confidence:
                continue
            self._adjacency[relation.source_id].append((relation.target_id, relation))
            self._adjacency[relation.target_id].append((relation.source_id, relation))

    def candidate_element_ids(self, anchor_id: str, document_id: str) -> list[str]:
        """Return anchor plus a deterministically bounded relation neighborhood."""
        anchor = self.elements.get(anchor_id)
        if anchor is None or anchor.document_id != document_id:
            return []
        candidates: dict[str, tuple[int, float]] = {}
        frontier: list[tuple[str, float]] = [(anchor_id, 1.0)]
        visited = {anchor_id}
        for hop in range(1, self.max_hops + 1):
            next_level: dict[str, float] = {}
            for current_id, path_confidence in frontier:
                for neighbor_id, relation in self._adjacency.get(current_id, []):
                    neighbor = self.elements.get(neighbor_id)
                    if neighbor is None or neighbor.document_id != document_id or neighbor_id in visited:
                        continue
                    confidence = path_confidence * relation.confidence
                    next_level[neighbor_id] = max(next_level.get(neighbor_id, 0.0), confidence)
            for neighbor_id, confidence in next_level.items():
                candidates[neighbor_id] = (hop, confidence)
            visited.update(next_level)
            frontier = sorted(next_level.items())
            if not frontier:
                break
        ordered = sorted(
            candidates,
            key=lambda element_id: (
                candidates[element_id][0],
                -candidates[element_id][1],
                self.elements[element_id].order,
                element_id,
            ),
        )[: self.max_neighbors_per_anchor]
        return [anchor_id, *ordered]

    def pack(
        self,
        results: Sequence[RetrievalResult],
        units: Mapping[str, EvidenceUnit],
    ) -> PackedContext:
        """Pack ranked anchors and their bounded relation context incrementally."""
        selected: list[RetrievalResult] = []
        included_ids: set[str] = set()
        text_parts: list[str] = []
        current_tokens = 0
        for result in sorted(results, key=lambda item: item.rank):
            unit = units.get(result.unit_id)
            if unit is None or unit.anchor_id is None:
                continue
            added_ids: list[str] = []
            previous_tokens = current_tokens
            candidate_ids = self.candidate_element_ids(unit.anchor_id, unit.document_id)
            if not candidate_ids:
                continue
            anchor_id = candidate_ids[0]
            if anchor_id not in included_ids:
                anchor_text = self.elements[anchor_id].text.strip()
                if not anchor_text:
                    continue
                anchor_context = "\n\n".join([*text_parts, anchor_text])
                anchor_tokens = token_count(anchor_context)
                if anchor_tokens > self.budget:
                    continue
                text_parts.append(anchor_text)
                current_tokens = anchor_tokens
                included_ids.add(anchor_id)
                added_ids.append(anchor_id)
            for element_id in candidate_ids[1:]:
                element = self.elements[element_id]
                text = element.text.strip()
                if not text or element_id in included_ids:
                    continue
                candidate_text = "\n\n".join([*text_parts, text])
                candidate_tokens = token_count(candidate_text)
                if candidate_tokens > self.budget:
                    continue
                text_parts.append(text)
                current_tokens = candidate_tokens
                included_ids.add(element_id)
                added_ids.append(element_id)
            if added_ids:
                selected.append(
                    result.model_copy(
                        update={
                            "token_count": current_tokens - previous_tokens,
                            "element_ids": added_ids,
                            "metadata": {
                                **result.metadata,
                                "context_packing": "relation_expansion",
                                "packed_element_ids": added_ids,
                            },
                        }
                    )
                )
        return PackedContext(
            results=selected,
            budget=self.budget,
            actual_tokens=current_tokens,
            overflow="relation_expansion",
            context_text="\n\n".join(text_parts),
        )
