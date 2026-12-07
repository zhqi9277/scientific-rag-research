from scirag.evaluation import paired_bootstrap


def test_bootstrap_is_seeded() -> None:
    first = paired_bootstrap([1, 2, 3], [0, 1, 2], n_resamples=100, seed=7)
    second = paired_bootstrap([1, 2, 3], [0, 1, 2], n_resamples=100, seed=7)
    assert first == second and first["mean_difference"] == 1

