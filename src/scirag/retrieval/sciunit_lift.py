"""Gold-independent lifting from element-retrieval hits to SciUnit candidates."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from scirag.schemas import EvidenceUnit, Relation, RelationType, RetrievalResult

from .token_budget import PackedContext, TokenBudgetPacker

_QUERY_INTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "comparison",
        re.compile(
            r"\b(?:compar(?:e|ed|ing|ison|ative)?|versus|vs\.?|baseline|better|worse|"
            r"outperform(?:s|ed|ing)?|difference(?:s)?|similar(?:ity)?)\b"
        ),
    ),
    (
        "metric",
        re.compile(
            r"\b(?:metric(?:s)?|accuracy|precision|recall|f1|bleu|rouge|score(?:s)?|"
            r"measure(?:s|d)?|auc|error rate|performance measure)\b"
        ),
    ),
    (
        "dataset",
        re.compile(
            r"\b(?:data ?set(?:s)?|corpus|corpora|benchmark(?:s)?|training data|"
            r"test set|validation set|sample(?:s)?|participant(?:s)?)\b"
        ),
    ),
    (
        "result",
        re.compile(
            r"\b(?:result(?:s)?|performance|achiev(?:e|ed|es|ing)|improv(?:e|ed|ement|es|ing)|"
            r"increase(?:d|s)?|decrease(?:d|s)?|finding(?:s)?|outcome(?:s)?|percent(?:age)?)\b|"
            r"\bhow (?:many|much|well)\b"
        ),
    ),
    (
        "method",
        re.compile(
            r"\b(?:method(?:s)?|model(?:s)?|approach(?:es)?|algorithm(?:s)?|architecture|"
            r"technique(?:s)?|implement(?:ation|ed|s|ing)?|train(?:ed|ing)?|"
            r"hyperparameter(?:s)?|procedure|framework)\b"
        ),
    ),
    (
        "reference",
        re.compile(r"\b(?:figure|fig\.?|table|equation|section|appendix|caption)\b"),
    ),
    (
        "definition",
        re.compile(
            r"\b(?:define(?:d|s)?|definition|describe(?:d|s)?|purpose|motivation|why)\b|"
            r"\bwhat (?:is|are|does|do|was|were)\b"
        ),
    ),
)


_INTENT_RELATION_COMPATIBILITY: dict[str, dict[RelationType, float]] = {
    "comparison": {
        RelationType.COMPARES_WITH: 1.0,
        RelationType.USES_METRIC: 0.75,
        RelationType.EVALUATES_ON: 0.50,
        RelationType.REPORTS: 0.50,
    },
    "metric": {
        RelationType.USES_METRIC: 1.0,
        RelationType.REPORTS: 0.80,
        RelationType.EVALUATES_ON: 0.60,
        RelationType.COMPARES_WITH: 0.50,
        RelationType.QUALIFIES: 0.40,
    },
    "dataset": {
        RelationType.EVALUATES_ON: 1.0,
        RelationType.USES_METRIC: 0.50,
        RelationType.COMPARES_WITH: 0.30,
    },
    "result": {
        RelationType.REPORTS: 1.0,
        RelationType.USES_METRIC: 0.80,
        RelationType.EVALUATES_ON: 0.70,
        RelationType.COMPARES_WITH: 0.50,
        RelationType.QUALIFIES: 0.50,
    },
    "method": {
        RelationType.QUALIFIES: 1.0,
        RelationType.COMPARES_WITH: 0.50,
        RelationType.EVALUATES_ON: 0.30,
        RelationType.REFERS_TO: 0.30,
    },
    "reference": {
        RelationType.REFERS_TO: 1.0,
        RelationType.CAPTION_OF: 1.0,
        RelationType.CONTAINS: 0.25,
    },
    "definition": {
        RelationType.QUALIFIES: 0.80,
        RelationType.REFERS_TO: 0.50,
        RelationType.CONTAINS: 0.20,
    },
}


def detect_query_intents(query_text: str) -> tuple[str, ...]:
    """Return deterministic scientific-QA intents in a stable order."""
    normalized = " ".join(query_text.lower().split())
    intents = tuple(
        name for name, pattern in _QUERY_INTENT_PATTERNS if pattern.search(normalized)
    )
    return intents or ("general",)


class ElementToSciUnitLifter:
    """Lift fixed/element retrieval hits into anchored SciUnit neighborhoods.

    A directly anchored SciUnit is preferred. Elements that are not valid
    anchors (for example section nodes) use one deterministic containment
    fallback: the smallest SciUnit containing that element. No query labels or
    gold evidence are accepted by this class.
    """

    def __init__(
        self,
        units: Sequence[EvidenceUnit],
        *,
        rank_constant: int = 60,
        containment_fallback: bool = True,
    ) -> None:
        if rank_constant < 0:
            raise ValueError("rank_constant must be non-negative")
        self.rank_constant = rank_constant
        self.containment_fallback = containment_fallback
        self.units = {unit.id: unit for unit in units}
        self._anchor_to_unit: dict[str, EvidenceUnit] = {}
        self._element_to_units: dict[str, list[EvidenceUnit]] = defaultdict(list)
        for unit in units:
            if unit.anchor_id is not None:
                current = self._anchor_to_unit.get(unit.anchor_id)
                if current is None or self._fallback_priority(unit) < self._fallback_priority(current):
                    self._anchor_to_unit[unit.anchor_id] = unit
            for element_id in set(unit.element_ids):
                self._element_to_units[element_id].append(unit)
        for element_id in self._element_to_units:
            self._element_to_units[element_id].sort(key=self._fallback_priority)

    @staticmethod
    def _fallback_priority(unit: EvidenceUnit) -> tuple[int, int, str]:
        return (unit.token_count, -len(unit.relation_ids), unit.id)

    def resolve_element(self, element_id: str) -> tuple[EvidenceUnit | None, str | None]:
        """Resolve an element to its direct-anchor or deterministic fallback SciUnit."""
        anchored = self._anchor_to_unit.get(element_id)
        if anchored is not None:
            return anchored, "anchor"
        if self.containment_fallback:
            containing = self._element_to_units.get(element_id, [])
            if containing:
                return containing[0], "containment_fallback"
        return None, None

    def lift(self, ranked: Sequence[RetrievalResult]) -> list[RetrievalResult]:
        """Return deterministic SciUnit candidates ranked by inherited evidence."""
        if not ranked:
            return []
        query_ids = {result.query_id for result in ranked}
        if len(query_ids) != 1:
            raise ValueError("all source results must belong to one query")

        source_by_unit = {result.unit_id: result for result in ranked}
        support: dict[str, dict[str, Any]] = {}
        for source in sorted(ranked, key=lambda item: item.rank):
            for element_id in dict.fromkeys(source.element_ids):
                unit, mode = self.resolve_element(element_id)
                if unit is None or mode is None:
                    continue
                value = support.setdefault(
                    unit.id,
                    {
                        "source_unit_ids": set(),
                        "matched_element_ids": set(),
                        "anchor_matches": set(),
                        "fallback_matches": set(),
                    },
                )
                value["source_unit_ids"].add(source.unit_id)
                value["matched_element_ids"].add(element_id)
                match_key = "anchor_matches" if mode == "anchor" else "fallback_matches"
                value[match_key].add(element_id)

        candidates: list[RetrievalResult] = []
        for unit_id, value in support.items():
            unit = self.units[unit_id]
            unit_elements = set(unit.element_ids)
            source_results = [source_by_unit[source_id] for source_id in value["source_unit_ids"]]
            inherited_score = 0.0
            for source in source_results:
                source_elements = set(source.element_ids)
                overlap = len(unit_elements & source_elements) / max(len(source_elements), 1)
                inherited_score += overlap / (self.rank_constant + source.rank)
            source_results.sort(key=lambda item: item.rank)
            candidates.append(
                RetrievalResult(
                    query_id=next(iter(query_ids)),
                    unit_id=unit.id,
                    score=inherited_score,
                    rank=1,
                    token_count=unit.token_count,
                    element_ids=list(unit.element_ids),
                    metadata={
                        "method": "element_to_sciunit_lift",
                        "anchor_id": unit.anchor_id,
                        "relation_ids": list(unit.relation_ids),
                        "source_unit_ids": [source.unit_id for source in source_results],
                        "source_ranks": [source.rank for source in source_results],
                        "best_source_rank": min(source.rank for source in source_results),
                        "matched_source_element_ids": sorted(value["matched_element_ids"]),
                        "direct_anchor_element_ids": sorted(value["anchor_matches"]),
                        "containment_fallback_element_ids": sorted(value["fallback_matches"]),
                    },
                )
            )

        # The production SciUnit index is already canonical, but keep the
        # boundary invariant here so alternative indexes cannot reintroduce
        # identical element sets under different anchors.
        best_by_elements: dict[tuple[str, ...], RetrievalResult] = {}
        for candidate in candidates:
            key = tuple(sorted(set(candidate.element_ids)))
            current = best_by_elements.get(key)
            if current is None or self._candidate_priority(candidate) < self._candidate_priority(current):
                best_by_elements[key] = candidate
        ordered = sorted(best_by_elements.values(), key=self._candidate_priority)
        return [candidate.model_copy(update={"rank": index}) for index, candidate in enumerate(ordered, start=1)]

    @staticmethod
    def _candidate_priority(result: RetrievalResult) -> tuple[float, int, int, str]:
        best_source_rank = int(result.metadata.get("best_source_rank", result.rank))
        return (-result.score, best_source_rank, result.token_count, result.unit_id)


class RelationAwareDiversityPacker(TokenBudgetPacker):
    """Pack lifted candidates using relevance, element, and relation novelty."""

    def __init__(
        self,
        budget: int,
        *,
        relevance_weight: float = 0.65,
        element_weight: float = 0.25,
        relation_weight: float = 0.10,
        rank_constant: int = 60,
        relation_ids_by_unit: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        super().__init__(budget)
        weights = (relevance_weight, element_weight, relation_weight)
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError("packing weights must be non-negative with a positive sum")
        if rank_constant < 0:
            raise ValueError("rank_constant must be non-negative")
        total = sum(weights)
        self.relevance_weight = relevance_weight / total
        self.element_weight = element_weight / total
        self.relation_weight = relation_weight / total
        self.rank_constant = rank_constant
        self.relation_ids_by_unit = {
            unit_id: tuple(dict.fromkeys(relation_ids))
            for unit_id, relation_ids in (relation_ids_by_unit or {}).items()
        }

    def _relation_ids(self, result: RetrievalResult) -> set[str]:
        configured = self.relation_ids_by_unit.get(result.unit_id)
        if configured is not None:
            return set(configured)
        raw = result.metadata.get("relation_ids", [])
        if not isinstance(raw, list):
            return set()
        return {str(relation_id) for relation_id in raw}

    def pack(self, results: list[RetrievalResult]) -> PackedContext:
        """Greedily maximize gold-independent marginal coverage under budget."""
        remaining = list(results)
        selected: list[RetrievalResult] = []
        covered_elements: set[str] = set()
        covered_relations: set[str] = set()
        used = 0
        relevance = {
            result.unit_id: 1.0 / (self.rank_constant + result.rank)
            for result in remaining
        }
        max_relevance = max(relevance.values(), default=0.0)

        while remaining:
            choices: list[tuple[float, int, int, RetrievalResult, set[str], set[str]]] = []
            for result in remaining:
                if result.token_count > self.budget - used:
                    continue
                element_ids = set(result.element_ids)
                relation_ids = self._relation_ids(result)
                element_novelty = len(element_ids - covered_elements) / max(len(element_ids), 1)
                relation_novelty = (
                    len(relation_ids - covered_relations) / len(relation_ids)
                    if relation_ids
                    else 0.0
                )
                normalized_relevance = (
                    relevance[result.unit_id] / max_relevance
                    if max_relevance > 0.0
                    else 0.0
                )
                utility = (
                    self.relevance_weight * normalized_relevance
                    + self.element_weight * element_novelty
                    + self.relation_weight * relation_novelty
                )
                choices.append(
                    (
                        utility,
                        -result.rank,
                        -result.token_count,
                        result,
                        element_ids,
                        relation_ids,
                    )
                )
            if not choices:
                break
            utility, _, _, chosen, chosen_elements, chosen_relations = max(
                choices,
                key=lambda item: (item[0], item[1], item[2]),
            )
            remaining.remove(chosen)
            selected.append(
                chosen.model_copy(
                    update={
                        "rank": len(selected) + 1,
                        "metadata": {
                            **chosen.metadata,
                            "context_selection": "relation_aware_mmr",
                            "original_rank": chosen.rank,
                            "selection_utility": utility,
                            "new_relation_count": len(chosen_relations - covered_relations),
                        },
                    }
                )
            )
            used += chosen.token_count
            covered_elements.update(chosen_elements)
            covered_relations.update(chosen_relations)

        return PackedContext(
            results=selected,
            budget=self.budget,
            actual_tokens=used,
            overflow="relation_aware_mmr",
        )


class SciUnitElementExpander:
    """Expand atomic retrieval hits through SciUnits, then deduplicate elements.

    Directly retrieved elements retain their own rank-derived relevance.  A
    relation-neighborhood element inherits a discounted score from the best
    source hit that exposed it.  The output remains atomic, so overlapping
    SciUnits cannot charge the same source element to the context more than
    once.
    """

    def __init__(
        self,
        source_units: Sequence[EvidenceUnit],
        sciunit_units: Sequence[EvidenceUnit],
        *,
        expansion_discount: float = 0.5,
        rank_constant: int = 60,
        containment_fallback: bool = True,
    ) -> None:
        if not 0.0 <= expansion_discount <= 1.0:
            raise ValueError("expansion_discount must be between zero and one")
        if rank_constant < 0:
            raise ValueError("rank_constant must be non-negative")
        self.expansion_discount = expansion_discount
        self.rank_constant = rank_constant
        self.lifter = ElementToSciUnitLifter(
            sciunit_units,
            rank_constant=rank_constant,
            containment_fallback=containment_fallback,
        )
        self._source_by_element: dict[str, EvidenceUnit] = {}
        for unit in source_units:
            for element_id in unit.element_ids:
                current = self._source_by_element.get(element_id)
                if current is None or (unit.token_count, unit.id) < (current.token_count, current.id):
                    self._source_by_element[element_id] = unit

    def expand(self, ranked: Sequence[RetrievalResult]) -> list[RetrievalResult]:
        """Return one candidate per unique source element without label access."""
        if not ranked:
            return []
        query_ids = {result.query_id for result in ranked}
        if len(query_ids) != 1:
            raise ValueError("all source results must belong to one query")

        support: dict[str, dict[str, Any]] = {}
        direct_ranks: dict[str, int] = {}
        direct_scores: dict[str, float] = {}
        for source in sorted(ranked, key=lambda item: item.rank):
            for source_element_id in dict.fromkeys(source.element_ids):
                direct_ranks[source_element_id] = min(
                    direct_ranks.get(source_element_id, source.rank), source.rank
                )
                direct_scores[source_element_id] = max(
                    direct_scores.get(source_element_id, float("-inf")), source.score
                )
                direct_value = support.setdefault(
                    source_element_id,
                    {
                        "parent_ranks": set(),
                        "parent_element_ids": set(),
                        "parent_scores": set(),
                        "sciunit_ids": set(),
                        "relation_ids": set(),
                    },
                )
                direct_value["parent_ranks"].add(source.rank)
                direct_value["parent_element_ids"].add(source_element_id)
                direct_value["parent_scores"].add(source.score)
                sciunit, _ = self.lifter.resolve_element(source_element_id)
                if sciunit is None:
                    continue
                for candidate_element_id in set(sciunit.element_ids):
                    value = support.setdefault(
                        candidate_element_id,
                        {
                            "parent_ranks": set(),
                            "parent_element_ids": set(),
                            "parent_scores": set(),
                            "sciunit_ids": set(),
                            "relation_ids": set(),
                        },
                    )
                    value["parent_ranks"].add(source.rank)
                    value["parent_element_ids"].add(source_element_id)
                    value["parent_scores"].add(source.score)
                    value["sciunit_ids"].add(sciunit.id)
                    value["relation_ids"].update(sciunit.relation_ids)

        candidates: list[RetrievalResult] = []
        query_id = next(iter(query_ids))
        for element_id, value in support.items():
            source_unit = self._source_by_element.get(element_id)
            if source_unit is None:
                continue
            best_parent_rank = min(value["parent_ranks"])
            expanded_score = self.expansion_discount / (
                self.rank_constant + best_parent_rank
            )
            direct_rank = direct_ranks.get(element_id)
            direct_score = (
                1.0 / (self.rank_constant + direct_rank)
                if direct_rank is not None
                else 0.0
            )
            candidates.append(
                RetrievalResult(
                    query_id=query_id,
                    unit_id=source_unit.id,
                    score=max(direct_score, expanded_score),
                    rank=1,
                    token_count=source_unit.token_count,
                    element_ids=[element_id],
                    metadata={
                        "method": "sciunit_element_expansion",
                        "direct_source_rank": direct_rank,
                        "direct_source_score": direct_scores.get(element_id),
                        "best_parent_rank": best_parent_rank,
                        "best_parent_score": max(value["parent_scores"]),
                        "parent_element_ids": sorted(value["parent_element_ids"]),
                        "expanded": direct_rank is None,
                        "supporting_sciunit_ids": sorted(value["sciunit_ids"]),
                        "relation_ids": sorted(value["relation_ids"]),
                        "expansion_discount": self.expansion_discount,
                    },
                )
            )
        candidates.sort(
            key=lambda result: (
                -result.score,
                bool(result.metadata["expanded"]),
                result.token_count,
                result.unit_id,
            )
        )
        return [
            candidate.model_copy(update={"rank": rank})
            for rank, candidate in enumerate(candidates, start=1)
        ]


class QueryConditionedRelationGate:
    """Filter SciUnit-expanded atomic candidates using the question.

    Direct retrieval seeds are always retained.  Only relation-expanded
    neighbors are gated.  The deterministic score combines the exposing
    anchor's retrieval rank, an independent BM25-style query/element score,
    compatibility between question intent and the relation type, redundant
    SciUnit support, and atomic token cost.  Gold evidence and answer text are
    deliberately absent from the interface.
    """

    def __init__(
        self,
        source_units: Sequence[EvidenceUnit],
        relations: Sequence[Relation],
        *,
        threshold: float = 0.25,
        anchor_weight: float = 0.35,
        query_weight: float = 0.30,
        intent_weight: float = 0.20,
        coherence_weight: float = 0.10,
        cost_weight: float = 0.05,
        rank_constant: int = 60,
        cost_reference_tokens: int = 256,
        min_relation_confidence: float = 0.5,
        excluded_relation_types: Sequence[RelationType] = (RelationType.CONTAINS,),
    ) -> None:
        weights = (
            anchor_weight,
            query_weight,
            intent_weight,
            coherence_weight,
            cost_weight,
        )
        if any(weight < 0.0 for weight in weights):
            raise ValueError("gate weights must be non-negative")
        if sum(weights[:-1]) <= 0.0:
            raise ValueError("at least one positive gate reward weight is required")
        if not 0.0 <= threshold <= sum(weights[:-1]):
            raise ValueError("threshold must fit within the positive gate score range")
        if rank_constant < 0:
            raise ValueError("rank_constant must be non-negative")
        if cost_reference_tokens <= 0:
            raise ValueError("cost_reference_tokens must be positive")
        if not 0.0 <= min_relation_confidence <= 1.0:
            raise ValueError("min_relation_confidence must be between zero and one")
        self.threshold = threshold
        self.anchor_weight = anchor_weight
        self.query_weight = query_weight
        self.intent_weight = intent_weight
        self.coherence_weight = coherence_weight
        self.cost_weight = cost_weight
        self.rank_constant = rank_constant
        self.cost_reference_tokens = cost_reference_tokens

        excluded = set(excluded_relation_types)
        self._relations = {
            relation.id: relation
            for relation in relations
            if relation.confidence >= min_relation_confidence
            and relation.relation_type not in excluded
        }
        self._adjacency: dict[str, list[Relation]] = defaultdict(list)
        for relation in self._relations.values():
            self._adjacency[relation.source_id].append(relation)
            self._adjacency[relation.target_id].append(relation)

        self._source_by_element: dict[str, EvidenceUnit] = {}
        for unit in source_units:
            for element_id in unit.element_ids:
                current = self._source_by_element.get(element_id)
                if current is None or (unit.token_count, unit.id) < (
                    current.token_count,
                    current.id,
                ):
                    self._source_by_element[element_id] = unit
        self._term_counts = {
            element_id: Counter(self._tokens(unit.retrieval_text or unit.text))
            for element_id, unit in self._source_by_element.items()
        }
        document_frequency: Counter[str] = Counter()
        for counts in self._term_counts.values():
            document_frequency.update(counts)
        unit_count = len(self._term_counts)
        self._idf = {
            term: math.log(1.0 + (unit_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self._average_length = sum(
            sum(counts.values()) for counts in self._term_counts.values()
        ) / max(unit_count, 1)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

    def _lexical_score(self, query_text: str, element_ids: Sequence[str]) -> float:
        query_terms = set(self._tokens(query_text))
        score = 0.0
        for element_id in element_ids:
            counts = self._term_counts.get(element_id)
            if counts is None:
                continue
            length = sum(counts.values())
            element_score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                element_score += (
                    self._idf.get(term, 0.0)
                    * frequency
                    * 2.5
                    / (
                        frequency
                        + 1.5
                        * (
                            0.25
                            + 0.75 * length / max(self._average_length, 1e-12)
                        )
                    )
                )
            score = max(score, element_score)
        return score

    @staticmethod
    def _metadata_strings(result: RetrievalResult, key: str) -> set[str]:
        raw = result.metadata.get(key, [])
        if not isinstance(raw, list):
            return set()
        return {str(value) for value in raw}

    def _relation_types(
        self,
        result: RetrievalResult,
    ) -> tuple[set[RelationType], str]:
        element_ids = set(result.element_ids)
        parent_ids = self._metadata_strings(result, "parent_element_ids")
        relation_ids = self._metadata_strings(result, "relation_ids")
        candidate_relations = [
            relation
            for element_id in element_ids
            for relation in self._adjacency.get(element_id, [])
            if not relation_ids or relation.id in relation_ids
        ]
        direct = {
            relation.relation_type
            for relation in candidate_relations
            if {relation.source_id, relation.target_id} & parent_ids
            and (
                relation.source_id in element_ids
                or relation.target_id in element_ids
            )
        }
        if direct:
            return direct, "anchor_edge"
        incident = {relation.relation_type for relation in candidate_relations}
        if incident:
            return incident, "sciunit_incident_edge"
        return set(), "sciunit_hyperedge_only"

    @staticmethod
    def _intent_compatibility(
        intents: Sequence[str],
        relation_types: set[RelationType],
    ) -> float:
        return max(
            (
                _INTENT_RELATION_COMPATIBILITY.get(intent, {}).get(relation_type, 0.0)
                for intent in intents
                for relation_type in relation_types
            ),
            default=0.0,
        )

    def score_candidates(
        self,
        query_text: str,
        candidates: Sequence[RetrievalResult],
        *,
        query_element_scores: Mapping[str, float] | None = None,
    ) -> list[RetrievalResult]:
        """Attach transparent gate components and decisions to every candidate."""
        if not candidates:
            return []
        query_ids = {candidate.query_id for candidate in candidates}
        if len(query_ids) != 1:
            raise ValueError("all gate candidates must belong to one query")
        intents = detect_query_intents(query_text)
        lexical_raw = {
            candidate.unit_id: self._lexical_score(query_text, candidate.element_ids)
            for candidate in candidates
        }
        lexical_max = max(lexical_raw.values(), default=0.0)
        external_raw: dict[str, float] = {}
        if query_element_scores is not None:
            external_raw = {
                candidate.unit_id: max(
                    (
                        float(query_element_scores.get(element_id, 0.0))
                        for element_id in candidate.element_ids
                    ),
                    default=0.0,
                )
                for candidate in candidates
            }
        external_max = max(external_raw.values(), default=0.0)

        scored: list[RetrievalResult] = []
        for candidate in candidates:
            metadata = candidate.metadata
            best_parent_rank = int(metadata.get("best_parent_rank", candidate.rank))
            anchor_relevance = (self.rank_constant + 1) / (
                self.rank_constant + max(best_parent_rank, 1)
            )
            lexical_relevance = (
                lexical_raw[candidate.unit_id] / lexical_max if lexical_max > 0.0 else 0.0
            )
            external_relevance = (
                external_raw.get(candidate.unit_id, 0.0) / external_max
                if external_max > 0.0
                else 0.0
            )
            query_relevance = max(lexical_relevance, external_relevance)
            relation_types, relation_scope = self._relation_types(candidate)
            intent_compatibility = self._intent_compatibility(intents, relation_types)
            sciunit_ids = self._metadata_strings(candidate, "supporting_sciunit_ids")
            parent_ids = self._metadata_strings(candidate, "parent_element_ids")
            coherence = min(1.0, 0.25 * (len(sciunit_ids) + len(parent_ids)))
            token_cost = min(
                candidate.token_count / self.cost_reference_tokens,
                1.0,
            )
            gate_score = (
                self.anchor_weight * anchor_relevance
                + self.query_weight * query_relevance
                + self.intent_weight * intent_compatibility
                + self.coherence_weight * coherence
                - self.cost_weight * token_cost
            )
            expanded = bool(metadata.get("expanded", False))
            accepted = not expanded or gate_score >= self.threshold
            reason = (
                "direct_seed"
                if not expanded
                else "threshold_pass"
                if accepted
                else "threshold_reject"
            )
            components = {
                "anchor_relevance": anchor_relevance,
                "query_element_relevance": query_relevance,
                "query_element_bm25": lexical_relevance,
                "query_element_external": external_relevance,
                "intent_relation_compatibility": intent_compatibility,
                "sciunit_coherence": coherence,
                "token_cost": token_cost,
            }
            scored.append(
                candidate.model_copy(
                    update={
                        "score": gate_score,
                        "metadata": {
                            **metadata,
                            "pre_gate_score": candidate.score,
                            "relation_gate": "query_conditioned_v1",
                            "query_intents": list(intents),
                            "supporting_relation_types": sorted(
                                relation_type.value for relation_type in relation_types
                            ),
                            "relation_support_scope": relation_scope,
                            "gate_components": components,
                            "gate_score": gate_score,
                            "gate_threshold": self.threshold,
                            "gate_accepted": accepted,
                            "gate_reason": reason,
                        },
                    }
                )
            )
        scored.sort(
            key=lambda result: (
                -result.score,
                bool(result.metadata.get("expanded", False)),
                result.token_count,
                result.unit_id,
            )
        )
        return [
            candidate.model_copy(update={"rank": rank})
            for rank, candidate in enumerate(scored, start=1)
        ]

    def gate(
        self,
        query_text: str,
        candidates: Sequence[RetrievalResult],
        *,
        query_element_scores: Mapping[str, float] | None = None,
    ) -> list[RetrievalResult]:
        """Return all direct seeds plus expanded neighbors that pass the gate."""
        scored = self.score_candidates(
            query_text,
            candidates,
            query_element_scores=query_element_scores,
        )
        accepted = [result for result in scored if result.metadata["gate_accepted"]]
        return [
            result.model_copy(update={"rank": rank})
            for rank, result in enumerate(accepted, start=1)
        ]


class RelationCompletionPacker(TokenBudgetPacker):
    """Pack atomic elements by relevance and completed relation gain."""

    def __init__(
        self,
        budget: int,
        relations: Sequence[Relation],
        *,
        relation_completion_weight: float = 0.1,
        min_confidence: float = 0.5,
        excluded_relation_types: Sequence[RelationType] = (RelationType.CONTAINS,),
    ) -> None:
        super().__init__(budget)
        if not 0.0 <= relation_completion_weight <= 1.0:
            raise ValueError("relation_completion_weight must be between zero and one")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between zero and one")
        self.relation_completion_weight = relation_completion_weight
        excluded = set(excluded_relation_types)
        self._adjacency: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for relation in relations:
            if relation.relation_type in excluded or relation.confidence < min_confidence:
                continue
            self._adjacency[relation.source_id].append(
                (relation.target_id, relation.id, relation.confidence)
            )
            self._adjacency[relation.target_id].append(
                (relation.source_id, relation.id, relation.confidence)
            )

    def pack(self, results: list[RetrievalResult]) -> PackedContext:
        """Greedily select unique elements and reward newly completed edges."""
        remaining = list(results)
        selected: list[RetrievalResult] = []
        covered_elements: set[str] = set()
        completed_relations: set[str] = set()
        used = 0
        max_score = max((result.score for result in remaining), default=0.0)

        while remaining:
            choices: list[
                tuple[float, float, int, int, RetrievalResult, set[str], set[str]]
            ] = []
            for result in remaining:
                if result.token_count > self.budget - used:
                    continue
                element_ids = set(result.element_ids)
                if not element_ids or element_ids <= covered_elements:
                    continue
                completed_now: set[str] = set()
                completion_gain = 0.0
                for element_id in element_ids:
                    for other_id, relation_id, confidence in self._adjacency.get(element_id, []):
                        if other_id in covered_elements and relation_id not in completed_relations:
                            completed_now.add(relation_id)
                            completion_gain += confidence
                normalized_completion = min(completion_gain, 1.0)
                normalized_relevance = result.score / max_score if max_score > 0.0 else 0.0
                utility = (
                    (1.0 - self.relation_completion_weight) * normalized_relevance
                    + self.relation_completion_weight * normalized_completion
                )
                choices.append(
                    (
                        utility,
                        normalized_relevance,
                        -result.rank,
                        -result.token_count,
                        result,
                        element_ids,
                        completed_now,
                    )
                )
            if not choices:
                break
            _, _, _, _, chosen, chosen_elements, completed_now = max(
                choices,
                key=lambda item: item[:4],
            )
            remaining.remove(chosen)
            selected.append(
                chosen.model_copy(
                    update={
                        "rank": len(selected) + 1,
                        "metadata": {
                            **chosen.metadata,
                            "context_selection": "relation_completion",
                            "original_rank": chosen.rank,
                            "new_relation_count": len(completed_now),
                        },
                    }
                )
            )
            used += chosen.token_count
            covered_elements.update(chosen_elements)
            completed_relations.update(completed_now)

        return PackedContext(
            results=selected,
            budget=self.budget,
            actual_tokens=used,
            overflow="relation_completion",
        )


class SciUnitCoherencePacker(TokenBudgetPacker):
    """Pack atomic elements while rewarding shared SciUnit provenance.

    A candidate receives a bounded coherence bonus when it belongs to a
    SciUnit already represented in the selected context.  This treats a
    relation-complete SciUnit as a hyperedge and remains useful when a
    query-required pair is not an explicit edge in the rule-built graph.
    """

    def __init__(self, budget: int, *, coherence_weight: float = 0.05) -> None:
        super().__init__(budget)
        if not 0.0 <= coherence_weight <= 1.0:
            raise ValueError("coherence_weight must be between zero and one")
        self.coherence_weight = coherence_weight

    def pack(self, results: list[RetrievalResult]) -> PackedContext:
        """Greedily combine query relevance with SciUnit hyperedge coherence."""
        remaining = list(results)
        selected: list[RetrievalResult] = []
        covered_sciunits: set[str] = set()
        used = 0
        max_score = max((result.score for result in remaining), default=0.0)

        while remaining:
            choices: list[
                tuple[float, float, int, int, RetrievalResult, set[str]]
            ] = []
            for result in remaining:
                if result.token_count > self.budget - used:
                    continue
                raw_groups = result.metadata.get("supporting_sciunit_ids", [])
                groups = {str(group) for group in raw_groups} if isinstance(raw_groups, list) else set()
                coherence = float(bool(groups & covered_sciunits))
                normalized_relevance = result.score / max_score if max_score > 0.0 else 0.0
                utility = (
                    (1.0 - self.coherence_weight) * normalized_relevance
                    + self.coherence_weight * coherence
                )
                choices.append(
                    (
                        utility,
                        normalized_relevance,
                        -result.rank,
                        -result.token_count,
                        result,
                        groups,
                    )
                )
            if not choices:
                break
            utility, _, _, _, chosen, groups = max(
                choices,
                key=lambda item: item[:4],
            )
            remaining.remove(chosen)
            selected.append(
                chosen.model_copy(
                    update={
                        "rank": len(selected) + 1,
                        "metadata": {
                            **chosen.metadata,
                            "context_selection": "sciunit_coherence",
                            "original_rank": chosen.rank,
                            "selection_utility": utility,
                            "shared_sciunit_count": len(groups & covered_sciunits),
                        },
                    }
                )
            )
            used += chosen.token_count
            covered_sciunits.update(groups)

        return PackedContext(
            results=selected,
            budget=self.budget,
            actual_tokens=used,
            overflow="sciunit_coherence",
        )
