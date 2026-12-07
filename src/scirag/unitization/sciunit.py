"""Relation-complete SciUnit construction."""

import re
from collections.abc import Callable, Iterable

from scirag.relations import EvidenceGraph
from scirag.schemas import (
    Document,
    DocumentElement,
    ElementType,
    EvidenceUnit,
    Relation,
    RelationType,
)

from .base import Unitizer, make_unit, token_count


class SciUnitUnitizer(Unitizer):
    """Construct compact, relation-complete evidence units around anchors.

    Candidate expansion is bounded by graph hops and a hard token budget. The
    greedy objective is deterministic and intentionally transparent so that
    ablations can disable each relation layer without changing retrieval.
    """

    def __init__(
        self,
        max_unit_tokens: int = 768,
        max_graph_hops: int = 2,
        semantic_threshold: float = 0.0,
        lambda_token: float = 0.2,
        relation_weights: dict[str, float] | None = None,
        include_captions: bool = True,
        anchor_policy: str = "all",
        max_units_per_document: int | None = None,
        deduplicate: bool = True,
        require_structural_relations: bool = False,
        selection_relation_weight: float = 0.5,
        selection_element_weight: float = 2.0,
        preserve_anchor_coverage: bool = True,
        anchor_first: bool = True,
        retrieval_text_mode: str = "full",
        token_counter: Callable[[str], int] = token_count,
    ) -> None:
        if max_unit_tokens <= 0 or max_graph_hops < 0:
            raise ValueError("max_unit_tokens must be positive and max_graph_hops non-negative")
        self.max_unit_tokens = max_unit_tokens
        self.max_graph_hops = max_graph_hops
        self.semantic_threshold = semantic_threshold
        weights = dict(relation_weights or {})
        self.completeness_weight = float(weights.pop("completeness", 1.0))
        self.semantic_weight = float(weights.pop("semantic", 0.5))
        self.provenance_weight = float(weights.pop("provenance", 0.2))
        self.lambda_token = float(weights.pop("token_cost", lambda_token))
        self.relation_weights = {relation.value: float(weights.get(relation.value, 1.0)) for relation in RelationType}
        self.include_captions = include_captions
        if anchor_policy not in {"all", "non_structural"}:
            raise ValueError("anchor_policy must be all or non_structural")
        self.anchor_policy = anchor_policy
        if max_units_per_document is not None and max_units_per_document <= 0:
            raise ValueError("max_units_per_document must be positive or None")
        self.max_units_per_document = max_units_per_document
        self.deduplicate = deduplicate
        self.require_structural_relations = require_structural_relations
        if selection_relation_weight < 0 or selection_element_weight < 0:
            raise ValueError("selection weights must be non-negative")
        if selection_relation_weight == 0 and selection_element_weight == 0:
            raise ValueError("at least one selection weight must be positive")
        self.selection_relation_weight = selection_relation_weight
        self.selection_element_weight = selection_element_weight
        self.preserve_anchor_coverage = preserve_anchor_coverage
        self.anchor_first = anchor_first
        if retrieval_text_mode not in {"full", "anchor", "anchor_section", "anchor_metadata"}:
            raise ValueError("retrieval_text_mode must be full, anchor, anchor_section, or anchor_metadata")
        self.retrieval_text_mode = retrieval_text_mode
        self.token_counter = token_counter

    def build(self, document: Document, graph: EvidenceGraph | None = None) -> list[EvidenceUnit]:
        """Build one SciUnit for each eligible evidence anchor."""
        if graph is None:
            graph = EvidenceGraph()
        elements = {element.id: element for element in document.elements}
        anchors = [element for element in document.elements if self._is_anchor(element) and self._is_allowed_anchor(element, graph)]
        candidates: list[EvidenceUnit] = []
        for anchor in anchors:
            selected, relation_ids = self._select_context(anchor, elements, graph)
            candidates.append(make_unit(document, selected, unit_id=f"{document.id}:sciunit:candidate:{len(candidates)}", anchor_id=anchor.id, relation_ids=relation_ids, anchor_first=self.anchor_first, retrieval_text=self._retrieval_text(anchor), metadata={"method": "sciunit", "max_graph_hops": self.max_graph_hops, "max_unit_tokens": self.max_unit_tokens, "anchor_first": self.anchor_first, "retrieval_text_mode": self.retrieval_text_mode}))
        if self.deduplicate:
            candidates = self._deduplicate(candidates, graph)
        required_element_ids = {anchor.id for anchor in anchors}
        selected_units = self._select_units(candidates, graph, required_element_ids)
        return [unit.model_copy(update={"id": f"{document.id}:sciunit:{index}"}) for index, unit in enumerate(selected_units)]

    def _retrieval_text(self, anchor: DocumentElement) -> str | None:
        """Build a compact retrieval view while retaining the full payload in ``text``."""
        if self.retrieval_text_mode == "full":
            return None
        if self.retrieval_text_mode == "anchor":
            return anchor.text.strip()
        section = " / ".join(anchor.section_path)
        if self.retrieval_text_mode == "anchor_section":
            return "\n".join(part for part in (section, anchor.text.strip()) if part)
        element_type = anchor.element_type.value
        return "\n".join(part for part in (element_type, section, anchor.text.strip()) if part)

    def _select_context(self, anchor: DocumentElement, elements: dict[str, DocumentElement], graph: EvidenceGraph) -> tuple[list[DocumentElement], list[str]]:
        selected: list[DocumentElement] = [anchor]
        selected_ids = {anchor.id}
        used_tokens = self.token_counter(anchor.text)
        candidate_ids = graph.neighbors(anchor.id, self.max_graph_hops)
        candidates = [elements[node_id] for node_id in candidate_ids if node_id in elements and node_id != anchor.id]
        direct_relations = [relation for relation in graph.relations if anchor.id in {relation.source_id, relation.target_id}]
        direct_ids = {relation.source_id if relation.source_id != anchor.id else relation.target_id for relation in direct_relations}
        candidates.sort(
            key=lambda element: (
                element.id not in direct_ids,
                -self._element_relation_weight(element.id, direct_relations),
                abs(element.order - anchor.order),
                element.order,
                element.id,
            )
        )
        required = self._required_relations(anchor, graph)
        covered_required: list[Relation] = []
        while candidates:
            best: tuple[float, DocumentElement, list[Relation]] | None = None
            for candidate in candidates:
                cost = self.token_counter(candidate.text)
                if used_tokens + cost > self.max_unit_tokens:
                    continue
                trial_ids = selected_ids | {candidate.id}
                covered = self._covered_relations(required, trial_ids)
                gain = self._relation_gain(required, covered) - self._relation_gain(required, covered_required)
                semantic = _semantic_similarity(anchor.text, candidate.text)
                if semantic < self.semantic_threshold:
                    continue
                provenance = 1.0 if anchor.section_path and anchor.section_path == candidate.section_path else 0.0
                direct_bonus = 0.15 if candidate.id in direct_ids else 0.0
                score = self.completeness_weight * gain + self.semantic_weight * semantic + self.provenance_weight * provenance + direct_bonus - self.lambda_token * (cost / max(self.max_unit_tokens, 1))
                edge_relations = [relation for relation in graph.relations if (relation.source_id == candidate.id and relation.target_id in trial_ids) or (relation.target_id == candidate.id and relation.source_id in trial_ids)]
                if best is None or score > best[0]:
                    best = (score, candidate, edge_relations)
            if best is None or best[0] <= 0.0:
                break
            _, candidate, _ = best
            selected.append(candidate)
            selected_ids.add(candidate.id)
            used_tokens += self.token_counter(candidate.text)
            candidates = [element for element in candidates if element.id != candidate.id]
            covered_required = self._covered_relations(required, selected_ids)
            if required and len(self._covered_relations(required, selected_ids)) == len(required):
                break
        selected.sort(key=lambda element: element.order)
        relation_ids = [relation.id for relation in graph.relations if relation.source_id in selected_ids and relation.target_id in selected_ids]
        return selected, relation_ids

    def _required_relations(self, anchor: DocumentElement, graph: EvidenceGraph) -> list[Relation]:
        """Use semantic relation edges as requirements, with structural edges optional."""
        return [
            relation
            for relation in graph.relations
            if anchor.id in {relation.source_id, relation.target_id}
            and relation.confidence >= 0.5
            and (self.require_structural_relations or relation.relation_type != RelationType.CONTAINS)
        ]

    def _covered_relations(self, required: Iterable[Relation], selected_ids: set[str]) -> list[Relation]:
        return [relation for relation in required if relation.source_id in selected_ids and relation.target_id in selected_ids]

    def _relation_gain(self, required: list[Relation], covered: list[Relation]) -> float:
        if not required:
            return 0.0
        denominator = sum(self.relation_weights.get(relation.relation_type.value, 1.0) for relation in required)
        if denominator <= 0.0:
            return 0.0
        return sum(self.relation_weights.get(relation.relation_type.value, 1.0) for relation in covered) / denominator

    def _is_anchor(self, element: DocumentElement) -> bool:
        allowed = {ElementType.SENTENCE, ElementType.PARAGRAPH, ElementType.TABLE_ROW, ElementType.EQUATION, ElementType.CAPTION}
        if element.element_type not in allowed or not element.text.strip():
            return False
        if not self.include_captions and element.element_type == ElementType.CAPTION:
            return False
        return True

    def _is_allowed_anchor(self, element: DocumentElement, graph: EvidenceGraph) -> bool:
        """Apply the configured anchor policy without changing candidate expansion."""
        if self.anchor_policy == "all":
            return True
        return any(
            relation.relation_type != RelationType.CONTAINS and element.id in {relation.source_id, relation.target_id}
            for relation in graph.relations
        )

    def _element_relation_weight(self, element_id: str, relations: list[Relation]) -> float:
        """Score direct relation endpoints for deterministic context expansion."""
        return sum(self.relation_weights.get(relation.relation_type.value, 1.0) for relation in relations if element_id in {relation.source_id, relation.target_id} and relation.relation_type != RelationType.CONTAINS)

    def _deduplicate(self, units: list[EvidenceUnit], graph: EvidenceGraph) -> list[EvidenceUnit]:
        """Keep the strongest unit for each canonical element set."""
        best: dict[tuple[str, ...], EvidenceUnit] = {}
        relation_map = {relation.id: relation for relation in graph.relations}
        for unit in units:
            # ``element_ids`` follow the text order.  Anchor-first rendering
            # intentionally changes that order, but it must not turn the
            # same element set into multiple units.  Canonicalize by set
            # membership for deduplication while retaining the chosen unit's
            # presentation order and anchor metadata.
            key = tuple(sorted(unit.element_ids))
            current = best.get(key)
            if current is None or self._unit_priority(unit, relation_map) > self._unit_priority(current, relation_map):
                best[key] = unit
        return sorted(best.values(), key=lambda unit: (unit.anchor_id or "", unit.id))

    def _unit_priority(self, unit: EvidenceUnit, relation_map: dict[str, Relation]) -> tuple[float, int, int, str]:
        """Return a deterministic quality tuple for deduplication and tie-breaking."""
        relation_score = sum(
            self.relation_weights.get(relation_map[relation_id].relation_type.value, 1.0)
            for relation_id in unit.relation_ids
            if relation_id in relation_map and relation_map[relation_id].relation_type != RelationType.CONTAINS
        )
        return (relation_score, len(unit.relation_ids), -unit.token_count, unit.anchor_id or "")

    def _select_units(self, candidates: list[EvidenceUnit], graph: EvidenceGraph, required_element_ids: set[str]) -> list[EvidenceUnit]:
        """Select a bounded, diverse unit set by marginal element/relation coverage."""
        if self.max_units_per_document is None or len(candidates) <= self.max_units_per_document:
            return sorted(candidates, key=lambda unit: (unit.anchor_id or "", unit.id))
        relation_map = {relation.id: relation for relation in graph.relations}
        remaining = list(candidates)
        selected: list[EvidenceUnit] = []
        covered_elements: set[str] = set()
        covered_relations: set[str] = set()
        while remaining and len(selected) < self.max_units_per_document:
            uncovered_elements = required_element_ids - covered_elements
            best_index = 0
            best_score: tuple[float, float, int, int, str] | None = None
            for index, unit in enumerate(remaining):
                unit_elements = set(unit.element_ids)
                new_elements = len(unit_elements - covered_elements)
                new_required_elements = len(unit_elements & uncovered_elements)
                new_relations = [relation_map[relation_id] for relation_id in unit.relation_ids if relation_id not in covered_relations and relation_id in relation_map]
                relation_gain = sum(
                    self.relation_weights.get(relation.relation_type.value, 1.0)
                    for relation in new_relations
                    if self.require_structural_relations or relation.relation_type != RelationType.CONTAINS
                )
                static_score = self._unit_priority(unit, relation_map)[0]
                coverage_bonus = new_required_elements if self.preserve_anchor_coverage and uncovered_elements else 0
                score = (self.selection_element_weight * (new_elements + coverage_bonus) + self.selection_relation_weight * relation_gain, static_score, new_required_elements, len(new_relations), unit.anchor_id or "")
                if best_score is None or score > best_score:
                    best_score = score
                    best_index = index
            chosen = remaining.pop(best_index)
            selected.append(chosen)
            covered_elements.update(chosen.element_ids)
            covered_relations.update(chosen.relation_ids)
        return sorted(selected, key=lambda unit: (unit.anchor_id or "", unit.id))


def _semantic_similarity(left: str, right: str) -> float:
    """Cheap deterministic word-overlap proxy used when no embedder is supplied."""
    left_words = set(re.findall(r"\w+", left.lower()))
    right_words = set(re.findall(r"\w+", right.lower()))
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / len(left_words | right_words)
