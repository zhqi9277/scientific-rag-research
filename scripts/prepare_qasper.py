"""Validate that QASPER official split files are present."""

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any


def validate_official_splits(root: Path) -> dict[str, int]:
    """Validate split presence, document IDs and cross-split disjointness."""
    split_ids: dict[str, set[str]] = {}
    for split in ("train", "validation", "test"):
        path = root / f"{split}.json"
        if not path.exists():
            path = root / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"missing official split: {split} under {root}")
        records = _read_records(path)
        ids = [_document_id(record, path) for record in records]
        if len(ids) != len(set(ids)):
            duplicates = sorted({document_id for document_id in ids if ids.count(document_id) > 1})
            raise ValueError(f"duplicate document IDs in {split}: {duplicates}")
        split_ids[split] = set(ids)
    overlaps: list[str] = []
    splits = list(split_ids)
    for index, left in enumerate(splits):
        for right in splits[index + 1 :]:
            shared = split_ids[left] & split_ids[right]
            if shared:
                overlaps.append(f"{left}/{right}: {sorted(shared)}")
    if overlaps:
        raise ValueError("document leakage across official splits: " + "; ".join(overlaps))
    return {split: len(ids) for split, ids in split_ids.items()}


def _read_records(path: Path) -> list[dict[str, Any]]:
    """Read JSON list/mapping or JSONL dataset records."""
    if path.suffix == ".jsonl":
        values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            values = payload
        elif isinstance(payload, dict):
            # Official QASPER files are mappings from paper ID to record.
            values = []
            for document_id, value in payload.items():
                if not isinstance(value, dict):
                    raise ValueError(f"split records must be JSON objects: {path}")
                record = dict(value)
                record.setdefault("id", str(document_id))
                values.append(record)
        else:
            values = []
    if not all(isinstance(value, dict) for value in values):
        raise ValueError(f"split records must be JSON objects: {path}")
    return values


def _document_id(record: dict[str, Any], path: Path) -> str:
    """Extract a stable official document ID."""
    document_id = record.get("id") or record.get("paper_id") or record.get("title")
    if not document_id:
        raise ValueError(f"record without id/paper_id/title in {path}")
    return str(document_id)


def main() -> None:
    """Check official split preservation without downloading data implicitly."""
    parser = ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    try:
        counts = validate_official_splits(args.root)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print("validated official splits: " + ", ".join(f"{split}={count}" for split, count in counts.items()))


if __name__ == "__main__":
    main()
