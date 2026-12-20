"""Invariant guards for the persisted per-day sizing context."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import SecretStr

from src.common.errors import DataIntegrityError
from src.live.errors import ArtifactSealError
from src.live.sizing_context import (
    SIZING_CONTEXT_LOOKBACK_DAYS,
    append_sizing_context,
    build_sizing_context_rows,
    load_sizing_context,
    sizing_context_path,
)
from src.strategy.sizing import UnitMoments

_DAY = pd.Timestamp("2026-08-25", tz="UTC")
_KEY = SecretStr(base64.b64encode(b"0" * 32).decode("ascii"))


def _days(end: pd.Timestamp, periods: int) -> pd.DatetimeIndex:
    return pd.date_range(end=end, periods=periods, freq="1D", tz="UTC")


def _frame(index: pd.DatetimeIndex, data: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(data, index=index, dtype="float64")


def _build(**overrides: object) -> pd.DataFrame:
    days = _days(_DAY, 8)
    kwargs: dict[str, object] = {
        "day": _DAY,
        "unit_weights": _frame(days, {"A": [0.0] * 8, "B": [0.0] * 8}),
        "adv": _frame(days, {"A": [1.0] * 8, "B": [2.0] * 8}),
        "daily_sigma": _frame(days, {"A": [0.1] * 8, "B": [0.2] * 8}),
        "snapshot_close": pd.Series({"A": 10.0, "B": 20.0}),
        "positions": {},
        "exposure": 1.5,
        "equity_usdt": 2000.0,
        "moments": None,
        "mean_haircut": 0.1,
        "impact_y": 0.5,
        "venue_snapshot": "venue_a.json",
    }
    kwargs.update(overrides)
    return build_sizing_context_rows(**kwargs)  # type: ignore[arg-type]


def _rows_for(day: pd.Timestamp, symbols: tuple[str, ...] = ("A", "B")) -> pd.DataFrame:
    days = _days(day, 1)
    return _build(
        day=day,
        unit_weights=_frame(days, {s: [0.5] for s in symbols}),
        adv=_frame(days, {s: [1.0] for s in symbols}),
        daily_sigma=_frame(days, {s: [0.1] for s in symbols}),
        snapshot_close=pd.Series(dict.fromkeys(symbols, 10.0)),
    )


def test_context_path_sibling(tmp_path: Path) -> None:
    weights = tmp_path / "run" / "target_weights.parquet.enc"
    assert sizing_context_path(weights) == tmp_path / "run" / "sizing_context.parquet.enc"


def test_rows_trailing_symbol_set() -> None:
    days = _days(_DAY, 8)
    unit = {"A": [0.0] * 8, "B": [0.0] * 8, "D": [0.0] * 8}
    unit["A"][-4] = 0.3  # day-3: inside the lookback window
    unit["B"][-1] = 0.2
    unit["D"][-(SIZING_CONTEXT_LOOKBACK_DAYS + 2)] = 0.4  # outside the window
    rows = _build(
        unit_weights=_frame(days, unit),
        adv=_frame(days, {"A": [1.0] * 8, "B": [1.0] * 8, "C": [1.0] * 8, "D": [1.0] * 8}),
        daily_sigma=_frame(days, {"A": [0.1] * 8, "B": [0.1] * 8, "C": [0.1] * 8, "D": [0.1] * 8}),
        snapshot_close=pd.Series({"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}),
        positions={"C": 3.0, "E": 0.0},
    )
    assert list(rows["symbol"]) == ["A", "B", "C"]
    assert rows.set_index("symbol").loc["A", "unit_weight"] == 0.0


def test_rows_point_in_time() -> None:
    days = _days(_DAY + pd.Timedelta(days=1), 3)
    unit = _frame(days, {"A": [0.5, 0.9, 0.1], "E": [0.0, 0.0, 0.7]})
    rows = _build(
        unit_weights=unit,
        adv=_frame(days, {"A": [1.0, 2.0, 99.0]}),
        daily_sigma=_frame(days, {"A": [0.1, 0.2, 9.0]}),
        snapshot_close=pd.Series({"A": 10.0}),
    )
    assert list(rows["symbol"]) == ["A"]
    row = rows.iloc[0]
    assert row["unit_weight"] == pytest.approx(0.9)
    assert row["adv_usdt"] == pytest.approx(2.0)
    assert row["daily_sigma"] == pytest.approx(0.2)


def test_rows_missing_inputs_are_nan_not_filled() -> None:
    days = _days(_DAY, 8)
    rows = _build(
        unit_weights=_frame(days, {"A": [0.0] * 7 + [0.5]}),
        adv=_frame(days[:-1], {"A": [1.0] * 7}),
        daily_sigma=_frame(days, {"A": [0.1] * 8}),
        snapshot_close=pd.Series({}, dtype="float64"),
    )
    row = rows.iloc[0]
    assert np.isnan(row["adv_usdt"])
    assert np.isnan(row["snapshot_close"])
    assert row["daily_sigma"] == pytest.approx(0.1)


def test_rows_moments_none_yield_nan_and_zero_observations() -> None:
    rows = _build(moments=None, positions={"A": 1.0})
    assert rows["posterior_mean"].isna().all()
    assert rows["posterior_sigma"].isna().all()
    assert (rows["unit_observations"] == 0).all()
    populated = _build(moments=UnitMoments(mean=0.001, sigma=0.02, observations=40), positions={"A": 1.0})
    assert populated["unit_observations"].eq(40).all()
    assert populated["posterior_mean"].eq(0.001).all()


def test_append_idempotent_per_day(tmp_path: Path) -> None:
    path = tmp_path / "sizing_context.parquet"
    assert append_sizing_context(path, _rows_for(_DAY), artifact_key=None) is True
    before = pd.read_parquet(path)
    changed = _rows_for(_DAY, ("Z",))
    assert append_sizing_context(path, changed, artifact_key=None) is False
    pd.testing.assert_frame_equal(pd.read_parquet(path), before)


def test_append_keeps_history_sorted(tmp_path: Path) -> None:
    path = tmp_path / "sizing_context.parquet"
    for offset in (2, 0, 1):
        assert append_sizing_context(path, _rows_for(_DAY - pd.Timedelta(days=offset)), artifact_key=None)
    stored = load_sizing_context(path, artifact_key=None)
    days = pd.DatetimeIndex(stored["decision_day"].unique())
    assert list(days) == sorted(days)
    assert len(days) == 3


def test_sealed_roundtrip_requires_key(tmp_path: Path) -> None:
    path = tmp_path / "sizing_context.parquet.enc"
    rows = _rows_for(_DAY)
    assert append_sizing_context(path, rows, artifact_key=_KEY) is True
    assert path.exists()
    loaded = load_sizing_context(path, artifact_key=_KEY)
    pd.testing.assert_frame_equal(loaded.reset_index(drop=True), rows.reset_index(drop=True))
    with pytest.raises(ArtifactSealError):
        load_sizing_context(path, artifact_key=None)


def test_missing_context_loads_as_empty_frame(tmp_path: Path) -> None:
    loaded = load_sizing_context(tmp_path / "sizing_context.parquet", artifact_key=None)
    assert loaded.empty
    assert "decision_day" in loaded.columns


def test_non_utc_stored_frame_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "sizing_context.parquet"
    frame = _rows_for(_DAY)
    frame["decision_day"] = frame["decision_day"].dt.tz_convert("Asia/Seoul")
    frame.to_parquet(path)
    with pytest.raises(DataIntegrityError):
        load_sizing_context(path, artifact_key=None)


def test_empty_rows_append_nothing(tmp_path: Path) -> None:
    path = tmp_path / "sizing_context.parquet"
    assert append_sizing_context(path, _rows_for(_DAY).iloc[0:0], artifact_key=None) is False
    assert not path.exists()


def test_multi_day_rows_rejected(tmp_path: Path) -> None:
    mixed = pd.concat([_rows_for(_DAY), _rows_for(_DAY - pd.Timedelta(days=1))], ignore_index=True)
    with pytest.raises(DataIntegrityError):
        append_sizing_context(tmp_path / "sizing_context.parquet", mixed, artifact_key=None)


def test_build_without_book_row_fails_closed() -> None:
    with pytest.raises(DataIntegrityError):
        _build(day=_DAY + pd.Timedelta(days=1))


def test_stored_frame_missing_columns_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "sizing_context.parquet"
    _rows_for(_DAY)[["decision_day", "symbol"]].to_parquet(path)
    with pytest.raises(DataIntegrityError, match="missing columns"):
        load_sizing_context(path, artifact_key=None)


def test_corrupt_stored_context_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "sizing_context.parquet"
    path.write_bytes(b"not a parquet file")
    with pytest.raises(DataIntegrityError, match="unreadable"):
        load_sizing_context(path, artifact_key=None)
