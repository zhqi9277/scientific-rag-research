"""Load adjudicated SciUnit-Rel query annotations."""

import json
from pathlib import Path
from typing import Any


def load_relation_annotations(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load query-level required relations from JSON or JSONL.

    Each record must contain ``query_id`` (or ``id``) and a list under
    ``required_relations`` (``relations`` is accepted as an alias). Every
    relation must identify both endpoints. The loader deliberately keeps
    annotation metadata intact so adjudication and provenance can be audited.
    """
    if not path.exists():
        raise FileNotFoundError(f"relation annotation file not found: {path}")
    records = _read_records(path)
    annotations: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        query_id = str(record.get("query_id") or record.get("id") or "")
        if not query_id:
            raise ValueError(f"relation annotation is missing query_id: {path}")
        if query_id in annotations:
            raise ValueError(f"duplicate relation annotation for query {query_id}: {path}")
        raw_relations = record.get("required_relations", record.get("relations", []))
        if not isinstance(raw_relations, list):
            raise ValueError(f"required_relations must be a list for query {query_id}")
        relations: list[dict[str, Any]] = []
        for index, relation in enumerate(raw_relations):
            if not isinstance(relation, dict):
                raise ValueError(f"relation {index} for query {query_id} must be an object")
            source_id = relation.get("source_id")
            target_id = relation.get("target_id")
            if not source_id or not target_id:
                raise ValueError(f"relation {index} for query {query_id} needs source_id and target_id")
            relations.append(dict(relation))
        annotations[query_id] = relations
    return annotations


def _read_records(path: Path) -> list[dict[str, Any]]:
    """Read either JSONL records or a JSON list/mapping."""
    if path.suffix.lower() == ".jsonl":
        values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            values = payload
        elif isinstance(payload, dict):
            if "query_id" in payload or "id" in payload:
                values = [payload]
            else:
                values = [{"query_id": query_id, "required_relations": relations} for query_id, relations in payload.items()]
        else:
            values = []
    if not all(isinstance(value, dict) for value in values):
        raise ValueError(f"relation annotations must contain objects: {path}")
    return values
