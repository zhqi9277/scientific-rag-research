"""Build and persist an index from normalized evidence units."""

import json
from argparse import ArgumentParser
from pathlib import Path

from scirag.experiments.registry import make_embedder, make_index
from scirag.schemas import EvidenceUnit
from scirag.utils import content_hash, load_config


def main() -> None:
    """Build one dense or BM25 index without running evaluation."""
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="JSON list of EvidenceUnit records")
    parser.add_argument("--config", type=Path, required=True, help="full experiment YAML config")
    parser.add_argument("--output", type=Path, required=True, help="index output directory")
    args = parser.parse_args()
    config = load_config(args.config)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("units input must be a JSON list")
    units = [EvidenceUnit.model_validate(item) for item in payload]
    embedder_config = config.get("embedding", {})
    retrieval_config = dict(config.get("retrieval", {}))
    retrieval_config["metadata"] = {**retrieval_config.get("metadata", {}), "config_hash": content_hash(config)}
    index = make_index(retrieval_config, make_embedder(embedder_config))
    index.build(units)
    index.save(args.output)


if __name__ == "__main__":
    main()
