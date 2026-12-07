from scirag.relations import EvidenceGraph, build_relations, drop_relation_noise
from scirag.schemas import Document, DocumentElement, ElementType


def test_structural_and_graph_neighbors() -> None:
    document = Document(id="d", elements=[DocumentElement(id="s", document_id="d", element_type=ElementType.SECTION, text="Results", section_path=["Results"], order=0), DocumentElement(id="p", document_id="d", element_type=ElementType.PARAGRAPH, text="Table 1 reports accuracy", section_path=["Results"], order=1)])
    relations = build_relations(document)
    graph = EvidenceGraph(relations)
    assert "p" in graph.neighbors("s")
    assert all(relation.document_id == "d" for relation in relations)


def test_noise_is_seeded() -> None:
    document = Document(id="d", elements=[DocumentElement(id=f"p{i}", document_id="d", element_type=ElementType.PARAGRAPH, text=str(i), order=i) for i in range(4)])
    relations = build_relations(document)
    assert drop_relation_noise(relations, 0.5, seed=1) == drop_relation_noise(relations, 0.5, seed=1)


def test_cross_reference_and_caption_relations() -> None:
    document = Document(id="d", elements=[
        DocumentElement(id="p", document_id="d", element_type=ElementType.PARAGRAPH, text="As shown in Table 1, accuracy improves.", order=0),
        DocumentElement(id="t", document_id="d", element_type=ElementType.TABLE, text="Table 1 results", order=1),
        DocumentElement(id="c", document_id="d", element_type=ElementType.CAPTION, text="Table 1: Results", order=2),
    ])
    relations = build_relations(document)
    relation_pairs = {(relation.source_id, relation.target_id, relation.relation_type.value) for relation in relations}
    assert ("p", "t", "refers_to") in relation_pairs
    assert ("c", "t", "caption_of") in relation_pairs
