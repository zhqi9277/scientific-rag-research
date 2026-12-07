from scirag.relations import EvidenceGraph, build_relations
from scirag.schemas import Document, DocumentElement, ElementType
from scirag.unitization import (
    ElementUnitizer,
    FixedUnitizer,
    HiChunkUnitizer,
    ParagraphUnitizer,
    ParentChildUnitizer,
    RecursiveUnitizer,
    SciUnitUnitizer,
    SectionUnitizer,
    SemanticUnitizer,
    token_count,
)


def make_doc() -> Document:
    return Document(id="d", elements=[
        DocumentElement(id="p1", document_id="d", element_type=ElementType.PARAGRAPH, text="Our method improves accuracy on Dataset A.", order=0, section_path=["Results"]),
        DocumentElement(id="p2", document_id="d", element_type=ElementType.PARAGRAPH, text="Accuracy is measured by F1 metric.", order=1, section_path=["Results"], parent_id="p1"),
    ])


def test_fixed_preserves_elements_and_budget() -> None:
    units = FixedUnitizer(chunk_size=5).build(make_doc())
    assert units and all(unit.element_ids for unit in units)
    assert all(unit.token_count >= 1 for unit in units)


def test_element_unitizer_keeps_one_source_element_per_unit() -> None:
    units = ElementUnitizer().build(make_doc())

    assert [unit.element_ids for unit in units] == [["p1"], ["p2"]]
    assert [unit.anchor_id for unit in units] == ["p1", "p2"]
    assert all(unit.metadata["method"] == "element" for unit in units)


def test_sciunit_contains_relation_endpoints() -> None:
    document = make_doc()
    units = SciUnitUnitizer(max_unit_tokens=100).build(document, EvidenceGraph(build_relations(document)))
    assert units and {"p1", "p2"}.issubset(set(units[0].element_ids))


def test_sciunit_deduplicates_anchor_order_variants() -> None:
    document = make_doc()
    units = SciUnitUnitizer(max_unit_tokens=100, anchor_first=True).build(document, EvidenceGraph(build_relations(document)))
    assert len(units) == 1


def test_sciunit_zero_relation_weights_are_safe() -> None:
    document = make_doc()
    units = SciUnitUnitizer(max_unit_tokens=100, relation_weights={"contains": 0.0}).build(document, EvidenceGraph(build_relations(document)))
    assert units and all(unit.element_ids for unit in units)


def test_sciunit_non_structural_anchor_policy_is_supported() -> None:
    document = make_doc()
    graph = EvidenceGraph(build_relations(document))
    all_units = SciUnitUnitizer(max_unit_tokens=100).build(document, graph)
    focused_units = SciUnitUnitizer(max_unit_tokens=100, anchor_policy="non_structural").build(document, graph)
    assert focused_units
    assert len(focused_units) <= len(all_units)


def test_sciunit_bounded_selection_preserves_anchor_coverage() -> None:
    document = make_doc()
    graph = EvidenceGraph(build_relations(document))
    units = SciUnitUnitizer(max_unit_tokens=100, max_units_per_document=1, preserve_anchor_coverage=True).build(document, graph)
    covered = {element_id for unit in units for element_id in unit.element_ids}
    assert {"p1", "p2"}.issubset(covered)


def test_baseline_unitizers_share_evidence_unit_schema() -> None:
    document = make_doc()
    graph = EvidenceGraph(build_relations(document))
    unitizers = [
        RecursiveUnitizer(20),
        ParagraphUnitizer(),
        SectionUnitizer(20),
        ParentChildUnitizer(child_size=5, parent_size=20),
        HiChunkUnitizer(chunk_size=20),
    ]
    for unitizer in unitizers:
        units = unitizer.build(document, graph)
        assert units
        assert all(unit.document_id == document.id and unit.element_ids for unit in units)


def test_semantic_is_deterministic() -> None:
    document = make_doc()
    assert [u.model_dump() for u in SemanticUnitizer().build(document)] == [u.model_dump() for u in SemanticUnitizer().build(document)]
    assert token_count("a b!") == 3


def test_parent_child_indexes_child_and_returns_parent_payload() -> None:
    units = ParentChildUnitizer(child_size=5, parent_size=20).build(make_doc())

    assert units
    assert all(unit.retrieval_text for unit in units)
    assert all(unit.retrieval_text != unit.text for unit in units)
    assert all(unit.metadata["child_unit_id"] for unit in units)
    assert all(unit.metadata["parent_unit_id"] for unit in units)
