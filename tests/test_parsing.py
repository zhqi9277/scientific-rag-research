from scirag.parsing.docling_parser import _markdown_to_elements
from scirag.parsing.grobid_parser import _tei_to_document
from scirag.schemas import ElementType


def test_markdown_parser_preserves_structural_elements() -> None:
    elements = _markdown_to_elements("d", "# Results\n\nA result.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n$$x=1$$\n\n![Figure 1](figure.png)")
    kinds = [element.element_type for element in elements]
    assert kinds == [ElementType.SECTION, ElementType.PARAGRAPH, ElementType.TABLE, ElementType.EQUATION, ElementType.FIGURE]
    assert elements[1].section_path == ["Results"]
    assert elements[2].parent_id == elements[0].id


def test_tei_parser_preserves_title_sections_and_content() -> None:
    tei = """<TEI xmlns=\"http://www.tei-c.org/ns/1.0\"><teiHeader><fileDesc><titleStmt><title>Paper</title></titleStmt></fileDesc></teiHeader><text><body><div><head>Results</head><p>A result.</p><figure><figDesc>Figure 1</figDesc></figure></div></body></text></TEI>"""
    document = _tei_to_document("d", tei, "http://localhost:8070")
    assert document.title == "Paper"
    assert [element.element_type for element in document.elements] == [ElementType.TITLE, ElementType.SECTION, ElementType.PARAGRAPH, ElementType.FIGURE]
    assert document.elements[2].section_path == ["Results"]
