"""Build and persist normalized document relations."""

import json
from argparse import ArgumentParser
from pathlib import Path

from scirag.relations import build_relations
from scirag.schemas import Document


def main() -> None:
    """Build relations for a JSON document."""
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = Document.model_validate_json(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps([relation.model_dump(mode="json") for relation in build_relations(document)], ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
