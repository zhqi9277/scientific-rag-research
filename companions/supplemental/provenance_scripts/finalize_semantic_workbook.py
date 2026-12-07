"""Native relative source links and blank-record checks for the semantic workbook."""
from zipfile import ZIP_DEFLATED, ZipFile
from lxml import etree as ET
from common import OUT, read, write, file_sha


def main():
    base = OUT / "semantic_review"
    path = base / "semantic_review.xlsx"
    records = read(base / "review_records.json")
    assert len(records) == 96
    with ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    relns = "http://schemas.openxmlformats.org/package/2006/relationships"
    ridns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    root = ET.fromstring(parts["xl/worksheets/sheet1.xml"])
    assert root.find("{" + ns + "}hyperlinks") is None
    links = ET.Element("{" + ns + "}hyperlinks")
    relpath = "xl/worksheets/_rels/sheet1.xml.rels"
    rels = ET.fromstring(parts[relpath]) if relpath in parts else ET.Element("{" + relns + "}Relationships", nsmap={None: relns})
    for n, row in enumerate(records, 8):
        assert (base / row["packet"]).exists()
        rid = "rIdSemantic" + str(n)
        ET.SubElement(links, "{" + ns + "}hyperlink", ref=f"J{n}", **{"{" + ridns + "}id": rid})
        ET.SubElement(rels, "{" + relns + "}Relationship", Id=rid, Type=ridns + "/hyperlink", Target=row["packet"], TargetMode="External")
    trailing = {"printOptions", "pageMargins", "pageSetup", "headerFooter", "rowBreaks", "colBreaks", "drawing", "legacyDrawing", "tableParts", "extLst"}
    root.insert(next((i for i, c in enumerate(root) if ET.QName(c).localname in trailing), len(root)), links)
    for row in root.findall("{" + ns + "}sheetData/{" + ns + "}row"):
        if int(row.get("r")) < 8: continue
        for cell in row:
            column = ''.join(c for c in cell.get("r", "") if c.isalpha())
            if column in {"F", "G", "H", "I"}:
                assert cell.find("{" + ns + "}v") is None and cell.find("{" + ns + "}is") is None, "Human fields must stay blank"
    parts["xl/worksheets/sheet1.xml"] = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
    parts[relpath] = ET.tostring(rels, encoding="UTF-8", xml_declaration=True)
    temporary = path.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in parts.items(): archive.writestr(name, data)
    temporary.replace(path)
    write(base / "workbook_checks.json", {"records": 96, "native_source_links": 96,
          "human_records_completed_at_packet_creation": 0, "sha256": file_sha(path)})
    print("96 native links checked; human fields blank.")


if __name__ == "__main__":
    main()
