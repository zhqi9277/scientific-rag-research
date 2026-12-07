"""In-memory evidence dependency graph."""

from collections import defaultdict
from collections.abc import Iterable

from scirag.schemas import Relation, RelationType


class EvidenceGraph:
    """Small directed graph with relation-aware neighborhood operations."""

    def __init__(self, relations: Iterable[Relation] = ()) -> None:
        self.relations: list[Relation] = list(relations)
        self._outgoing: dict[str, list[Relation]] = defaultdict(list)
        self._incoming: dict[str, list[Relation]] = defaultdict(list)
        for relation in self.relations:
            self._outgoing[relation.source_id].append(relation)
            self._incoming[relation.target_id].append(relation)

    def add(self, relation: Relation) -> None:
        """Add a relation while preserving insertion order."""
        self.relations.append(relation)
        self._outgoing[relation.source_id].append(relation)
        self._incoming[relation.target_id].append(relation)

    def outgoing(self, node_id: str, relation_type: RelationType | None = None) -> list[Relation]:
        """Return outgoing edges, optionally filtered by type."""
        edges = self._outgoing.get(node_id, [])
        return [e for e in edges if relation_type is None or e.relation_type == relation_type]

    def incoming(self, node_id: str, relation_type: RelationType | None = None) -> list[Relation]:
        """Return incoming edges, optionally filtered by type."""
        edges = self._incoming.get(node_id, [])
        return [e for e in edges if relation_type is None or e.relation_type == relation_type]

    def neighbors(self, node_id: str, max_hops: int = 1) -> set[str]:
        """Return node IDs reachable in either direction within ``max_hops``."""
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        seen = {node_id}
        frontier = {node_id}
        for _ in range(max_hops):
            next_frontier: set[str] = set()
            for current in frontier:
                next_frontier.update(edge.target_id for edge in self.outgoing(current))
                next_frontier.update(edge.source_id for edge in self.incoming(current))
            next_frontier -= seen
            seen.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        seen.discard(node_id)
        return seen

    def relations_between(self, source_id: str, target_id: str) -> list[Relation]:
        """Return directed relations from ``source_id`` to ``target_id``."""
        return [e for e in self.outgoing(source_id) if e.target_id == target_id]

    def subgraph(self, node_ids: set[str]) -> "EvidenceGraph":
        """Return a graph containing only edges whose endpoints are included."""
        return EvidenceGraph(e for e in self.relations if e.source_id in node_ids and e.target_id in node_ids)

