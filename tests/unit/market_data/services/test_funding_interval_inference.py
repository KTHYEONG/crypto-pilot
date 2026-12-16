"""Funding interval inference over ndarray and iterable inputs."""


def test_infer_ndarray_matches_iterable() -> None:
    import numpy as np

    from src.market_data.services.futures_collection import infer_funding_interval_ms

    h = 3600000
    rng = np.random.default_rng(20261216)
    cases: list[np.ndarray] = [
        np.array([], dtype=np.int64),
        np.array([5 * h], dtype=np.int64),
        np.array([3 * h, 3 * h, 3 * h], dtype=np.int64),
        np.array([24 * h, 0, 16 * h, 8 * h], dtype=np.int64),
        np.array([-13 * h, -5 * h, 0, 8 * h - 3], dtype=np.int64),
        np.array([0, 8 * h, 16 * h, 20 * h, 24 * h, 28 * h, 32 * h, 36 * h], dtype=np.int64),
        np.arange(0, 20 * h, h, dtype=np.int64),
        np.arange(0, 3 * h, h, dtype=np.int64),
        np.repeat(np.arange(0, 12 * h, 4 * h, dtype=np.int64), 3),
    ]
    steps_choices = np.array([h, 4 * h, 8 * h], dtype=np.int64)
    for _ in range(60):
        size = int(rng.integers(0, 40))
        steps = rng.choice(steps_choices, size=size) + rng.integers(-2, 3, size=size)
        ordered = np.cumsum(steps).astype(np.int64)
        cases.append(ordered)
        cases.append(rng.permutation(ordered))
        cases.append(rng.integers(-(10**12), 10**12, size=size, dtype=np.int64))
    for arr in cases:
        result = infer_funding_interval_ms(arr)
        assert type(result) is int
        assert result == infer_funding_interval_ms(arr.tolist())
    # the 1h gap sits outside the last-7 tail, so the 8h interval must win on both paths
    gapped = np.array([0, 1, 9, 17, 25, 33, 41, 49], dtype=np.int64) * h
    assert infer_funding_interval_ms(gapped) == 8 * h
    assert infer_funding_interval_ms(gapped.tolist()) == 8 * h
