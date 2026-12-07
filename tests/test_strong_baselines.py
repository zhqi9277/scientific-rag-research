from scirag.evaluation import evaluate_query
from scirag.retrieval import HierarchicalAutoMergePacker, KG2RAGStyleExpander
from scirag.schemas import (
    DocumentElement,
    ElementType,
    EvidenceUnit,
    Query,
    Relation,
    RelationType,
    RetrievalResult,
)


def _element(identifier: str, order: int, text: str = "one two") -> DocumentElement:
    return DocumentElement(
        id=identifier,
        document_id="d",
        element_type=ElementType.PARAGRAPH,
        text=text,
        section_path=["Results"],
        order=order,
    )


def _unit(element: DocumentElement) -> EvidenceUnit:
    return EvidenceUnit(
        id=f"u:{element.id}",
        document_id="d",
        text=element.text,
        element_ids=[element.id],
        anchor_id=element.id,
        token_count=2,
    )


def _result(element: DocumentElement, rank: int, score: float) -> RetrievalResult:
    return RetrievalResult(
        query_id="q",
        unit_id=f"u:{element.id}",
        score=score,
        rank=rank,
        token_count=2,
        element_ids=[element.id],
    )


def test_kg2rag_style_expands_one_hop_without_gold():
    left = _element("e1", 1)
    right = _element("e2", 2)
    relation = Relation(
        id="r",
        document_id="d",
        source_id="e1",
        target_id="e2",
        relation_type=RelationType.COMPARES_WITH,
        confidence=0.8,
    )
    expander = KG2RAGStyleExpander([_unit(left), _unit(right)], [relation])
    expanded = expander.expand([_result(left, 1, 1.0)])
    assert [row.element_ids for row in expanded] == [["e1"], ["e2"]]
    assert expanded[1].metadata["direct_seed"] is False
    assert expanded[1].metadata["relation_ids"] == ["r"]


def test_hierarchical_auto_merge_replaces_siblings_with_parent():
    elements = {
        element.id: element
        for element in (
            _element("e1", 1),
            _element("e2", 2),
            _element("e3", 3),
        )
    }
    packer = HierarchicalAutoMergePacker(20, elements)
    packed = packer.pack(
        [
            _result(elements["e1"], 1, 1.0),
            _result(elements["e2"], 2, 0.9),
            _result(elements["e3"], 3, 0.8),
        ]
    )
    assert len(packed.results) == 1
    assert packed.results[0].element_ids == ["e1", "e2", "e3"]
    assert packed.results[0].metadata["official_hichunk_segmenter"] is False
    assert packed.actual_tokens == 6


def test_hierarchical_auto_merge_ndcg_is_bounded_for_multi_gold_parent():
    elements = {
        element.id: element
        for element in (
            _element("e1", 1),
            _element("e2", 2),
            _element("e3", 3),
        )
    }
    ranked = [
        _result(elements["e1"], 1, 1.0),
        _result(elements["e2"], 2, 0.9),
        _result(elements["e3"], 3, 0.8),
    ]
    query = Query(
        id="q",
        document_id="d",
        text="question",
        gold_element_ids=["e1", "e2"],
    )

    metrics = evaluate_query(
        query,
        ranked,
        20,
        HierarchicalAutoMergePacker(20, elements),
    )

    assert metrics["evidence_recall"] == 1.0
    assert metrics["ndcg"] == 1.0
