from scirag.retrieval import DiversityTokenBudgetPacker, RelationExpansionPacker, TokenBudgetPacker
from scirag.schemas import (
    DocumentElement,
    ElementType,
    EvidenceUnit,
    Relation,
    RelationType,
    RetrievalResult,
)


def result(name: str, tokens: int, rank: int) -> RetrievalResult:
    return RetrievalResult(query_id="q", unit_id=name, score=1.0, rank=rank, token_count=tokens, element_ids=[name])


def test_skip_and_order() -> None:
    packed = TokenBudgetPacker(5).pack([result("a", 3, 2), result("b", 3, 1)])
    assert [item.unit_id for item in packed.results] == ["b"]
    assert packed.actual_tokens == 3


def test_truncate() -> None:
    packed = TokenBudgetPacker(5, overflow="truncate").pack([result("a", 8, 1)])
    assert packed.actual_tokens == 5 and packed.results[0].metadata["truncated"] is True


def test_coverage_mmr_preserves_rank_when_candidates_do_not_overlap() -> None:
    ranked = [
        RetrievalResult(query_id="q", unit_id="a", score=0.9, rank=1, token_count=3, element_ids=["a"]),
        RetrievalResult(query_id="q", unit_id="b", score=0.8, rank=2, token_count=3, element_ids=["b"]),
    ]

    packed = DiversityTokenBudgetPacker(6, relevance_weight=0.75).pack(ranked)

    assert [result.unit_id for result in packed.results] == ["a", "b"]
    assert [result.metadata["original_rank"] for result in packed.results] == [1, 2]
    assert packed.actual_tokens == 6


def test_coverage_mmr_prefers_novel_candidate_over_duplicate() -> None:
    ranked = [
        RetrievalResult(query_id="q", unit_id="a", score=1.0, rank=1, token_count=3, element_ids=["a", "b"]),
        RetrievalResult(query_id="q", unit_id="b", score=0.8, rank=2, token_count=3, element_ids=["a", "b"]),
        RetrievalResult(query_id="q", unit_id="c", score=0.7, rank=3, token_count=3, element_ids=["c", "d"]),
    ]

    packed = DiversityTokenBudgetPacker(6, relevance_weight=0.75).pack(ranked)

    assert [result.unit_id for result in packed.results] == ["a", "c"]
    assert packed.actual_tokens == 6


def test_coverage_mmr_lambda_one_matches_ranked_packing() -> None:
    ranked = [
        RetrievalResult(query_id="q", unit_id="large", score=1.0, rank=1, token_count=6, element_ids=["a"]),
        RetrievalResult(query_id="q", unit_id="small", score=0.8, rank=2, token_count=3, element_ids=["b"]),
        RetrievalResult(query_id="q", unit_id="next", score=0.7, rank=3, token_count=2, element_ids=["c"]),
    ]

    ranked_pack = TokenBudgetPacker(5).pack(ranked)
    diversity_pack = DiversityTokenBudgetPacker(5, relevance_weight=1.0).pack(ranked)

    assert [result.unit_id for result in diversity_pack.results] == [result.unit_id for result in ranked_pack.results]


def test_coverage_mmr_uses_rank_not_backend_score_scale() -> None:
    ranked = [
        RetrievalResult(query_id="q", unit_id="a", score=1000.0, rank=1, token_count=3, element_ids=["a"]),
        RetrievalResult(query_id="q", unit_id="b", score=-1000.0, rank=2, token_count=3, element_ids=["b"]),
    ]
    rescaled = [
        result.model_copy(update={"score": score})
        for result, score in zip(ranked, (0.01, 0.009))
    ]

    original = DiversityTokenBudgetPacker(6, relevance_weight=0.75).pack(ranked)
    transformed = DiversityTokenBudgetPacker(6, relevance_weight=0.75).pack(rescaled)

    assert [result.unit_id for result in original.results] == [result.unit_id for result in transformed.results]


def test_relation_expansion_is_bounded_and_skips_structural_edges() -> None:
    elements = {
        "d:a": DocumentElement(id="d:a", document_id="d", element_type=ElementType.PARAGRAPH, text="anchor evidence", order=1),
        "d:b": DocumentElement(id="d:b", document_id="d", element_type=ElementType.PARAGRAPH, text="related evidence", order=2),
        "d:c": DocumentElement(id="d:c", document_id="d", element_type=ElementType.PARAGRAPH, text="structural neighbor", order=3),
    }
    relations = [
        Relation(id="r1", document_id="d", source_id="d:a", target_id="d:b", relation_type=RelationType.REPORTS, confidence=0.9),
        Relation(id="r2", document_id="d", source_id="d:a", target_id="d:c", relation_type=RelationType.CONTAINS),
    ]
    unit = EvidenceUnit(id="u", document_id="d", text="anchor evidence", anchor_id="d:a", element_ids=["d:a"])
    retrieval = RetrievalResult(query_id="q", unit_id="u", score=1.0, rank=1, element_ids=["d:a"])
    packer = RelationExpansionPacker(20, elements, relations, max_hops=1, max_neighbors_per_anchor=1)

    assert packer.candidate_element_ids("d:a", "d") == ["d:a", "d:b"]
    packed = packer.pack([retrieval], {"u": unit})
    assert packed.results[0].element_ids == ["d:a", "d:b"]
    assert "structural neighbor" not in packed.context_text
    assert packed.actual_tokens <= packed.budget


def test_relation_expansion_skips_oversized_anchor_before_neighbor() -> None:
    elements = {
        "d:a": DocumentElement(id="d:a", document_id="d", element_type=ElementType.PARAGRAPH, text="one two three four", order=1),
        "d:b": DocumentElement(id="d:b", document_id="d", element_type=ElementType.PARAGRAPH, text="short neighbor", order=2),
    }
    relation = Relation(id="r", document_id="d", source_id="d:a", target_id="d:b", relation_type=RelationType.REPORTS)
    unit = EvidenceUnit(id="u", document_id="d", text="one two three four", anchor_id="d:a", element_ids=["d:a"])
    retrieval = RetrievalResult(query_id="q", unit_id="u", score=1.0, rank=1, element_ids=["d:a"])
    packer = RelationExpansionPacker(3, elements, [relation], max_hops=1)

    packed = packer.pack([retrieval], {"u": unit})
    assert packed.results == []
    assert packed.actual_tokens == 0
