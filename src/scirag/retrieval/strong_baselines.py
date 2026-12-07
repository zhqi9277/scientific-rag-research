"""Transparent strong-baseline adaptations for scientific evidence retrieval.

These components reproduce published *retrieval structures* inside the shared
SciRAG evaluator.  They are intentionally named ``style``/``adaptation``:
KG2RAG's original OpenIE graph and HiChunk's learned 4B segmenter are not
silently replaced or claimed as official runs.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from scirag.schemas import (
    DocumentElement,
    EvidenceUnit,
    Relation,
    RelationType,
    RetrievalResult,
)
from scirag.unitization import token_count

from .token_budget import PackedContext, TokenBudgetPacker


class KG2RAGStyleExpander:
    """Seed retrieval followed by one-hop graph expansion.

    The official KG2RAG defaults to ten semantic seeds and one graph hop.  This
    adaptation keeps those controls, but traverses the project's deterministic
    scientific-document graph so every arm uses the same source corpus and no
    additional proprietary relation extractor.
    """

    def __init__(
        self,
        source_units: Sequence[EvidenceUnit],
        relations: Sequence[Relation],
        *,
        seed_top_k: int = 10,
        max_hops: int = 1,
        max_candidates: int = 50,
        expansion_discount: float = 0.75,
        min_relation_confidence: float = 0.5,
        excluded_relation_types: Sequence[RelationType] = (RelationType.CONTAINS,),
    ) -> None:
        if seed_top_k <= 0 or max_candidates <= 0:
            raise ValueError("seed_top_k and max_candidates must be positive")
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        if not 0.0 <= expansion_discount <= 1.0:
            raise ValueError("expansion_discount must be between zero and one")
        if not 0.0 <= min_relation_confidence <= 1.0:
            raise ValueError("min_relation_confidence must be between zero and one")
        self.seed_top_k = seed_top_k
        self.max_hops = max_hops
        self.max_candidates = max_candidates
        self.expansion_discount = expansion_discount
        self._source_by_element: dict[str, EvidenceUnit] = {}
        for unit in source_units:
            for element_id in unit.element_ids:
                current = self._source_by_element.get(element_id)
                if current is None or (unit.token_count, unit.id) < (
                    current.token_count,
                    current.id,
                ):
                    self._source_by_element[element_id] = unit
        excluded = set(excluded_relation_types)
        self._adjacency: dict[str, list[tuple[str, Relation]]] = defaultdict(list)
        for relation in relations:
            if (
                relation.confidence < min_relation_confidence
                or relation.relation_type in excluded
            ):
                continue
            self._adjacency[relation.source_id].append((relation.target_id, relation))
            self._adjacency[relation.target_id].append((relation.source_id, relation))

    def expand(self, ranked: Sequence[RetrievalResult]) -> list[RetrievalResult]:
        """Return direct seeds and graph neighbors ordered by inherited score."""
        seeds = sorted(ranked, key=lambda result: result.rank)[: self.seed_top_k]
        if not seeds:
            return []
        query_ids = {result.query_id for result in seeds}
        if len(query_ids) != 1:
            raise ValueError("all KG2RAG-style seeds must belong to one query")
        support: dict[str, dict[str, Any]] = {}
        for seed in seeds:
            seed_elements = list(dict.fromkeys(seed.element_ids))
            for element_id in seed_elements:
                self._record(
                    support,
                    element_id,
                    score=float(seed.score),
                    direct=True,
                    seed_rank=seed.rank,
                    seed_element_id=element_id,
                    relation_ids=(),
                    hop=0,
                )
                frontier: dict[str, float] = {element_id: 1.0}
                visited = {element_id}
                path_relations: dict[str, tuple[str, ...]] = {element_id: ()}
                for hop in range(1, self.max_hops + 1):
                    next_frontier: dict[str, float] = {}
                    next_paths: dict[str, tuple[str, ...]] = {}
                    for current_id, path_confidence in sorted(frontier.items()):
                        for neighbor_id, relation in self._adjacency.get(current_id, []):
                            if neighbor_id in visited:
                                continue
                            confidence = path_confidence * relation.confidence
                            if confidence > next_frontier.get(neighbor_id, -1.0):
                                next_frontier[neighbor_id] = confidence
                                next_paths[neighbor_id] = (
                                    *path_relations.get(current_id, ()),
                                    relation.id,
                                )
                    for neighbor_id, confidence in next_frontier.items():
                        inherited = (
                            float(seed.score)
                            * (self.expansion_discount**hop)
                            * confidence
                        )
                        self._record(
                            support,
                            neighbor_id,
                            score=inherited,
                            direct=False,
                            seed_rank=seed.rank,
                            seed_element_id=element_id,
                            relation_ids=next_paths[neighbor_id],
                            hop=hop,
                        )
                    visited.update(next_frontier)
                    frontier = next_frontier
                    path_relations.update(next_paths)
                    if not frontier:
                        break

        query_id = next(iter(query_ids))
        candidates: list[RetrievalResult] = []
        for element_id, values in support.items():
            source = self._source_by_element.get(element_id)
            if source is None:
                continue
            candidates.append(
                RetrievalResult(
                    query_id=query_id,
                    unit_id=source.id,
                    score=float(values["score"]),
                    rank=1,
                    token_count=source.token_count,
                    element_ids=[element_id],
                    metadata={
                        "method": "kg2rag_style_scientific_graph_adaptation",
                        "direct_seed": bool(values["direct"]),
                        "best_seed_rank": int(values["seed_rank"]),
                        "seed_element_ids": sorted(values["seed_element_ids"]),
                        "relation_ids": sorted(values["relation_ids"]),
                        "best_hop": int(values["hop"]),
                        "official_implementation": False,
                    },
                )
            )
        candidates.sort(
            key=lambda result: (
                -result.score,
                not bool(result.metadata["direct_seed"]),
                int(result.metadata["best_seed_rank"]),
                result.token_count,
                result.unit_id,
            )
        )
        return [
            result.model_copy(update={"rank": rank})
            for rank, result in enumerate(candidates[: self.max_candidates], start=1)
        ]

    @staticmethod
    def _record(
        support: dict[str, dict[str, Any]],
        element_id: str,
        *,
        score: float,
        direct: bool,
        seed_rank: int,
        seed_element_id: str,
        relation_ids: Sequence[str],
        hop: int,
    ) -> None:
        values = support.setdefault(
            element_id,
            {
                "score": float("-inf"),
                "direct": False,
                "seed_rank": seed_rank,
                "seed_element_ids": set(),
                "relation_ids": set(),
                "hop": hop,
            },
        )
        values["score"] = max(float(values["score"]), score)
        values["direct"] = bool(values["direct"] or direct)
        values["seed_rank"] = min(int(values["seed_rank"]), seed_rank)
        values["seed_element_ids"].add(seed_element_id)
        values["relation_ids"].update(relation_ids)
        values["hop"] = min(int(values["hop"]), hop)


class HierarchicalAutoMergePacker(TokenBudgetPacker):
    """HiChunk-style auto-merge over a document's native section hierarchy.

    Leaves are retrieved atomic elements.  When two or more retrieved siblings
    cover enough of their parent section and the parent fits the remaining
    budget, they are replaced by the complete parent.  The threshold follows
    the public HiChunk auto-merge implementation, using the shared project
    token counter rather than a model-specific tokenizer.
    """

    def __init__(
        self,
        budget: int,
        elements: Mapping[str, DocumentElement],
    ) -> None:
        super().__init__(budget)
        self.elements = dict(elements)
        self._group_by_element: dict[str, tuple[str, tuple[str, ...]]] = {}
        groups: dict[tuple[str, tuple[str, ...]], list[DocumentElement]] = defaultdict(list)
        for element in self.elements.values():
            if not element.text.strip():
                continue
            path = tuple(element.section_path)
            if not path:
                continue
            key = (element.document_id, path)
            self._group_by_element[element.id] = key
            groups[key].append(element)
        self._groups = {
            key: sorted(values, key=lambda element: (element.order, element.id))
            for key, values in groups.items()
        }
        self._parent_tokens = {
            key: token_count("\n\n".join(element.text for element in values))
            for key, values in self._groups.items()
        }

    def pack(self, results: list[RetrievalResult]) -> PackedContext:
        """Retrieve leaves in rank order and auto-merge qualifying siblings."""
        selected: list[RetrievalResult] = []
        covered_elements: set[str] = set()
        used = 0
        merge_count = 0
        for result in sorted(results, key=lambda item: item.rank):
            new_element_ids = [
                element_id
                for element_id in result.element_ids
                if element_id in self.elements and element_id not in covered_elements
            ]
            if not new_element_ids or result.token_count > self.budget - used:
                continue
            selected.append(
                result.model_copy(
                    update={
                        "element_ids": new_element_ids,
                        "metadata": {
                            **result.metadata,
                            "context_selection": "hierarchical_auto_merge",
                            "original_rank": result.rank,
                        },
                    }
                )
            )
            covered_elements.update(new_element_ids)
            used += result.token_count
            candidate_groups = {
                self._group_by_element[element_id]
                for element_id in new_element_ids
                if element_id in self._group_by_element
            }
            for group_key in sorted(candidate_groups):
                members = self._groups[group_key]
                member_ids = {element.id for element in members}
                sibling_indices = [
                    index
                    for index, selected_result in enumerate(selected)
                    if set(selected_result.element_ids)
                    and set(selected_result.element_ids) <= member_ids
                ]
                if len(sibling_indices) < 2:
                    continue
                child_tokens = sum(selected[index].token_count for index in sibling_indices)
                parent_tokens = self._parent_tokens[group_key]
                threshold = (used / self.budget) * parent_tokens / 3 + parent_tokens / 3
                if child_tokens < threshold:
                    continue
                if used - child_tokens + parent_tokens > self.budget:
                    continue
                first_index = min(sibling_indices)
                original_ranks = [
                    int(selected[index].metadata.get("original_rank", selected[index].rank))
                    for index in sibling_indices
                ]
                digest = hashlib.sha1(
                    "\0".join((group_key[0], *group_key[1])).encode("utf-8")
                ).hexdigest()[:12]
                parent = RetrievalResult(
                    query_id=result.query_id,
                    unit_id=f"hierarchy:{group_key[0]}:{digest}",
                    score=max(selected[index].score for index in sibling_indices),
                    rank=1,
                    token_count=parent_tokens,
                    element_ids=[element.id for element in members],
                    metadata={
                        "method": "hichunk_style_native_hierarchy_adaptation",
                        "context_selection": "hierarchical_auto_merge",
                        "section_path": list(group_key[1]),
                        "original_rank": min(original_ranks),
                        "merged_child_count": len(sibling_indices),
                        "official_hichunk_segmenter": False,
                    },
                )
                selected = [
                    selected_result
                    for index, selected_result in enumerate(selected)
                    if index not in sibling_indices
                ]
                selected.insert(first_index, parent)
                covered_elements.update(parent.element_ids)
                used = used - child_tokens + parent_tokens
                merge_count += 1
        selected = [
            result.model_copy(
                update={
                    "rank": rank,
                    "metadata": {
                        **result.metadata,
                        "total_auto_merges": merge_count,
                    },
                }
            )
            for rank, result in enumerate(selected, start=1)
        ]
        return PackedContext(
            results=selected,
            budget=self.budget,
            actual_tokens=used,
            overflow="hierarchical_auto_merge",
        )


__all__ = ["HierarchicalAutoMergePacker", "KG2RAGStyleExpander"]
