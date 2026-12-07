"""Paired bootstrap significance testing."""

import random


def paired_bootstrap(a: list[float], b: list[float], *, n_resamples: int = 10_000, seed: int = 42) -> dict[str, float | list[float]]:
    """Estimate paired mean difference, 95% CI and a two-sided sign p-value."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and equal length")
    differences = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = [sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(n_resamples)]
    ordered = sorted(means)
    lower = ordered[int(0.025 * (len(ordered) - 1))]
    upper = ordered[int(0.975 * (len(ordered) - 1))]
    p_value = 2 * min(sum(value <= 0 for value in means) / len(means), sum(value >= 0 for value in means) / len(means))
    return {"mean_difference": sum(differences) / len(differences), "ci95_lower": lower, "ci95_upper": upper, "p_value": min(p_value, 1.0)}

