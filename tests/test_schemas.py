from scirag.schemas import (
    DocumentElement,
    ElementType,
    EvidenceUnit,
    Query,
    Relation,
    RelationType,
    RetrievalResult,
)


def test_schema_roundtrip() -> None:
    element = DocumentElement(id="e", document_id="d", element_type=ElementType.PARAGRAPH, text="text")
    relation = Relation(id="r", document_id="d", source_id="e", target_id="e2", relation_type=RelationType.QUALIFIES)
    unit = EvidenceUnit(id="u", document_id="d", text="text", element_ids=["e"], token_count=1)
    query = Query(id="q", document_id="d", text="what?", gold_element_ids=["e"])
    result = RetrievalResult(query_id="q", unit_id="u", score=1.0, rank=1, element_ids=["e"])
    assert element.id == "e" and relation.relation_type == RelationType.QUALIFIES
    assert unit.token_count == 1 and query.gold_element_ids == ["e"] and result.rank == 1

