"""Invariant scenarios for the research-only vol-aware name clip."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.common.errors import DataIntegrityError
from src.strategy.risk_overlays import VolAwareClipConfig, vol_aware_clip, vol_aware_clip_digest

SNAPSHOT_HOUR = 22
ENTRY_OFFSET = pd.Timedelta(days=1)
START = pd.Timestamp("2024-01-01", tz="UTC")
DAYS = 90
REF = 3.0
CONFIG = VolAwareClipConfig(sigma_ref_annual=REF)


def _alternating_closes(annual_sigma: float, *, days: int = DAYS) -> np.ndarray:
    """Closes whose trailing 30-return window has sample sigma exactly ``annual_sigma``."""
    amplitude = annual_sigma / math.sqrt(365) / math.sqrt(30 / 29)
    returns = amplitude * np.where(np.arange(days) % 2 == 0, 1.0, -1.0)
    return 100.0 * np.cumprod(1.0 + returns)


def _hourly(daily: dict[str, np.ndarray], *, noise_seed: int = 0) -> pd.DataFrame:
    columns = list(daily)
    index = pd.date_range(START, periods=DAYS * 24, freq="h")
    frame = pd.DataFrame(np.random.default_rng(noise_seed).uniform(1.0, 2.0, (len(index), len(columns))),
                         index=index, columns=columns)
    snapshot = np.asarray(index.hour == SNAPSHOT_HOUR, dtype=bool)
    for column, closes in daily.items():
        frame.loc[snapshot, column] = closes
    return frame


def _entry(day: int) -> pd.Timestamp:
    """Entry label whose decision day is ``START + day`` (entry hour 0)."""
    return START + pd.Timedelta(days=day) + ENTRY_OFFSET


def _weights(rows: list[list[float]], columns: list[str], day: int) -> pd.DataFrame:
    return pd.DataFrame(rows, index=pd.DatetimeIndex([_entry(day)] * len(rows)).sort_values(), columns=columns)


def _clip(weights: pd.DataFrame, hourly: pd.DataFrame, config: VolAwareClipConfig = CONFIG) -> pd.DataFrame:
    return vol_aware_clip(weights, hourly, entry_offset=ENTRY_OFFSET, snapshot_hour_utc=SNAPSHOT_HOUR, config=config)


def test_config_rejects_invalid() -> None:
    """Config accepts only finite positive sigma, bounded windows and non-bool numerics."""
    for bad in (
        {"sigma_ref_annual": 0.0},
        {"sigma_ref_annual": float("nan")},
        {"sigma_ref_annual": True},
        {"window_days": 1},
        {"min_periods": 31, "window_days": 30},
        {"min_periods": 1},
        {"days_per_year": 0},
    ):
        with pytest.raises(ValueError, match="must"):
            VolAwareClipConfig(**bad)


def test_low_vol_row_unchanged() -> None:
    """A dollar-neutral row whose names are all below the reference is returned exactly."""
    columns = ["A", "B", "C", "D"]
    hourly = _hourly({c: _alternating_closes(0.5) for c in columns})
    weights = _weights([[0.5, 0.5, -0.5, -0.5]], columns, day=60)
    pd.testing.assert_frame_equal(_clip(weights, hourly), weights)


def test_high_vol_name_scaled_and_balanced() -> None:
    """A long at 2x reference is halved, the short side is shrunk to match, and the row stays neutral."""
    columns = ["A", "B", "C"]
    hourly = _hourly({"A": _alternating_closes(2 * REF), "B": _alternating_closes(0.5), "C": _alternating_closes(0.5)})
    weights = _weights([[1.0, -0.5, -0.5]], columns, day=60)
    out = _clip(weights, hourly).to_numpy()[0]
    np.testing.assert_allclose(out, [0.5, -0.25, -0.25], rtol=1e-12, atol=1e-12)
    assert np.all(np.sign(out) == np.sign(weights.to_numpy()[0]))
    assert np.all(np.abs(out) <= np.abs(weights.to_numpy()[0]))
    assert abs(out.sum()) < 1e-12
    assert np.abs(out).sum() < np.abs(weights.to_numpy()[0]).sum()


def test_causal_perturbation_leaves_entry_row_identical() -> None:
    """Replacing every bar after the snapshot of entry e never changes row e."""
    columns = ["A", "B", "C", "D"]
    daily = {"A": _alternating_closes(2 * REF), "B": _alternating_closes(0.5),
             "C": _alternating_closes(1.5), "D": _alternating_closes(0.7)}
    weights = _weights([[0.5, -0.5, 0.0, 0.0]], columns, day=60)
    base = _clip(weights, _hourly(daily))
    perturbed = _hourly(daily)
    snapshot_e = pd.Timestamp(START + pd.Timedelta(days=60, hours=SNAPSHOT_HOUR))
    after = perturbed.index > snapshot_e
    perturbed.loc[after] = np.random.default_rng(7).uniform(0.1, 500.0, (int(after.sum()), len(columns)))
    pd.testing.assert_frame_equal(_clip(weights, perturbed), base)


def test_snapshot_hour_only() -> None:
    """Closes that differ only at non-snapshot hours do not move the output."""
    columns = ["A", "B", "C"]
    daily = {"A": _alternating_closes(2 * REF), "B": _alternating_closes(0.5), "C": _alternating_closes(0.5)}
    weights = _weights([[1.0, -0.5, -0.5]], columns, day=60)
    first = _hourly(daily, noise_seed=1)
    second = _hourly(daily, noise_seed=2)
    pd.testing.assert_frame_equal(_clip(weights, first), _clip(weights, second))


def test_unknown_sigma_takes_row_max() -> None:
    """A held name with too few finite returns takes the row's maximum finite sigma."""
    columns = ["A", "C", "D"]
    day = 60
    a_closes = _alternating_closes(0.5)
    a_closes[day - 25 : day + 1] = np.nan
    hourly = _hourly({"A": a_closes, "C": _alternating_closes(2 * REF), "D": _alternating_closes(0.5)})
    weights = _weights([[1.0, 1.0, -2.0]], columns, day=day)
    out = _clip(weights, hourly).to_numpy()[0]
    np.testing.assert_allclose(out, [0.5, 0.5, -1.0], rtol=1e-12, atol=1e-12)


def test_all_unknown_fails_closed() -> None:
    """A row whose held names all lack sigma raises instead of trading on a default."""
    columns = ["A", "C"]
    day = 60
    a_closes = _alternating_closes(0.5)
    c_closes = _alternating_closes(0.5)
    a_closes[day - 25 : day + 1] = np.nan
    c_closes[day - 25 : day + 1] = np.nan
    hourly = _hourly({"A": a_closes, "C": c_closes})
    weights = _weights([[1.0, -1.0]], columns, day=day)
    with pytest.raises(DataIntegrityError):
        _clip(weights, hourly)


def test_one_sided_row_zeroed() -> None:
    """A row with only longs has no short side to match and is zeroed."""
    columns = ["A", "B"]
    hourly = _hourly({"A": _alternating_closes(0.5), "B": _alternating_closes(0.5)})
    weights = _weights([[0.5, 0.5]], columns, day=60)
    np.testing.assert_array_equal(_clip(weights, hourly).to_numpy(), np.zeros((1, 2)))


def test_digest_changes_with_config() -> None:
    """Digest is stable for an identical config and differs when the reference differs."""
    assert vol_aware_clip_digest(CONFIG) == vol_aware_clip_digest(VolAwareClipConfig(sigma_ref_annual=REF))
    assert vol_aware_clip_digest(CONFIG) != vol_aware_clip_digest(VolAwareClipConfig(sigma_ref_annual=1.5))


def test_zero_row_and_non_finite_weights() -> None:
    """A row with no held names is zeros; non-finite weights fail closed before any clip."""
    columns = ["A", "B"]
    hourly = _hourly({"A": _alternating_closes(0.5), "B": _alternating_closes(0.5)})
    np.testing.assert_array_equal(_clip(_weights([[0.0, 0.0]], columns, day=60), hourly).to_numpy(), np.zeros((1, 2)))
    with pytest.raises(DataIntegrityError, match="finite"):
        _clip(_weights([[float("nan"), 0.0]], columns, day=60), hourly)


def test_missing_or_duplicate_snapshots_fail_closed() -> None:
    """No snapshot-hour bars, or two bars on one snapshot day, raise instead of guessing a sigma."""
    columns = ["A", "B"]
    weights = _weights([[0.5, -0.5]], columns, day=60)
    off_hour = _hourly({"A": _alternating_closes(0.5), "B": _alternating_closes(0.5)}).loc[
        lambda frame: frame.index.hour != SNAPSHOT_HOUR
    ]
    with pytest.raises(DataIntegrityError, match="no snapshot-hour"):
        _clip(weights, off_hour)
    hourly = _hourly({"A": _alternating_closes(0.5), "B": _alternating_closes(0.5)})
    duplicated = pd.concat([hourly, hourly.loc[hourly.index.hour == SNAPSHOT_HOUR].iloc[[0]]]).sort_index(kind="stable")
    with pytest.raises(DataIntegrityError, match="duplicate"):
        _clip(weights, duplicated)
