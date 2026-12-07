"""Build evidence units from a document and YAML config."""

import json
from argparse import ArgumentParser
from pathlib import Path

from scirag.experiments.registry import make_unitizer
from scirag.relations import EvidenceGraph, build_relations
from scirag.schemas import Document
from scirag.utils import load_config


def main() -> None:
    """Build units for one normalized document."""
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = Document.model_validate_json(args.input.read_text(encoding="utf-8"))
    config = load_config(args.config)
    relations = build_relations(document)
    units = make_unitizer(config.get("unitization", config)).build(document, EvidenceGraph(relations))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps([unit.model_dump(mode="json") for unit in units], ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
