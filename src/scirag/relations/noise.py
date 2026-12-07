"""Deterministic relation-noise controls for robustness experiments."""

import random

from scirag.schemas import Relation, RelationType


def drop_relation_noise(
    relations: list[Relation],
    fraction: float,
    *,
    seed: int = 42,
    relation_type: RelationType | None = None,
) -> list[Relation]:
    """Randomly remove a fraction of relations, preserving deterministic order."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    candidates = [i for i, relation in enumerate(relations) if relation_type is None or relation.relation_type == relation_type]
    count = int(round(len(candidates) * fraction))
    rng = random.Random(seed)
    removed = set(rng.sample(candidates, count)) if count else set()
    return [relation for index, relation in enumerate(relations) if index not in removed]

