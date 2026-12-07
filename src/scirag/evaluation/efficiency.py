"""Offline/online efficiency aggregation."""

from statistics import median


def latency_summary(values: list[float]) -> dict[str, float]:
    """Return p50/p95 latency in milliseconds for a list of timings."""
    if not values:
        return {"p50": 0.0, "p95": 0.0}
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]
    return {"p50": float(median(ordered)), "p95": float(p95)}

