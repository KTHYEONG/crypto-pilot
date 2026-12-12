"""ML tilt history store: column pruning, closed-bar append, fail-closed gaps and capacity."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src.common.errors import DataIntegrityError
from src.market_data.ml_history import (
    ML_HISTORY,
    MlHistoryCapacityError,
    MlHistoryGapError,
    MlHistorySpec,
    sync_ml_history,
)

BASE = pd.Timestamp("2026-01-01", tz="UTC")
HOUR_MS = 3_600_000
OHLCV_DIR = Path("ohlcv") / "1h"


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.value // 1_000_000)


def _write_ohlcv(root: Path, symbol: str, start: pd.Timestamp, bars: int, close: float = 100.0) -> None:
    stamps = [_ms(start) + k * HOUR_MS for k in range(bars)]
    frame = pd.DataFrame(
        {
            "timestamp": pd.array(stamps, dtype="int64"),
            "open": 1.0,
            "close": [close + k for k in range(bars)],
            "quote_vol": 2.0,
            "taker_buy_quote": 3.0,
            "taker_buy_base": 4.0,
        }
    )
    path = root / OHLCV_DIR / f"{symbol}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _write_funding(root: Path, symbol: str, start: pd.Timestamp, count: int, rate: float = 0.0001) -> None:
    stamps = [_ms(start) + k * 8 * HOUR_MS for k in range(count)]
    frame = pd.DataFrame(
        {
            "timestamp": pd.array(stamps, dtype="int64"),
            "funding_rate": [rate] * count,
            "datetime": pd.to_datetime(stamps, unit="ms", utc=True),
        }
    )
    path = root / "funding" / f"{symbol}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _read(root: Path, rel: Path) -> pd.DataFrame:
    return pd.read_parquet(root / rel)


def _no_free_limit(spec: MlHistorySpec = ML_HISTORY) -> MlHistorySpec:
    return replace(spec, min_free_bytes=0)


def test_seed_copies_only_training_columns(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    now = BASE + pd.Timedelta(days=1)

    report = sync_ml_history(source, store, now=now, spec=_no_free_limit())

    stored = _read(store, OHLCV_DIR / "AAAUSDT.parquet")
    assert list(stored.columns) == list(ML_HISTORY.ohlcv_columns)
    source_frame = _read(source, OHLCV_DIR / "AAAUSDT.parquet")
    pd.testing.assert_series_equal(stored["close"], source_frame["close"], check_names=False)
    assert report.appended_rows == 10
    assert report.new_symbols == ("AAAUSDT",)


def test_append_is_idempotent(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    now = BASE + pd.Timedelta(days=1)
    sync_ml_history(source, store, now=now, spec=_no_free_limit())
    target = store / OHLCV_DIR / "AAAUSDT.parquet"
    mtime = target.stat().st_mtime_ns

    _write_ohlcv(source, "AAAUSDT", BASE, 14)
    first = sync_ml_history(source, store, now=now + pd.Timedelta(days=1), spec=_no_free_limit())
    assert first.appended_rows == 4
    mtime_after_append = target.stat().st_mtime_ns
    assert mtime_after_append != mtime

    second = sync_ml_history(source, store, now=now + pd.Timedelta(days=1), spec=_no_free_limit())
    assert second.appended_rows == 0
    assert target.stat().st_mtime_ns == mtime_after_append


def test_open_bar_excluded(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    now = BASE + pd.Timedelta(hours=9, minutes=30)

    sync_ml_history(source, store, now=now, spec=_no_free_limit())

    stored = _read(store, OHLCV_DIR / "AAAUSDT.parquet")
    assert int(stored["timestamp"].max()) == _ms(BASE + pd.Timedelta(hours=8))


def test_store_rows_immutable_on_overlap(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10, close=100.0)
    now = BASE + pd.Timedelta(days=1)
    sync_ml_history(source, store, now=now, spec=_no_free_limit())
    stored_before = _read(store, OHLCV_DIR / "AAAUSDT.parquet")

    _write_ohlcv(source, "AAAUSDT", BASE, 12, close=500.0)
    report = sync_ml_history(source, store, now=now, spec=_no_free_limit())

    stored = _read(store, OHLCV_DIR / "AAAUSDT.parquet")
    assert report.overlap_mismatches == 10
    pd.testing.assert_series_equal(stored["close"].iloc[:10], stored_before["close"], check_names=False)
    assert len(stored) == 12


def test_gap_fails_closed(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    now = BASE + pd.Timedelta(days=1)
    sync_ml_history(source, store, now=now, spec=_no_free_limit())
    target = store / OHLCV_DIR / "AAAUSDT.parquet"
    before = target.read_bytes()

    # Source was pruned past the store end: its first bar now lies after the stored last bar.
    _write_ohlcv(source, "AAAUSDT", BASE + pd.Timedelta(hours=20), 10)
    _write_ohlcv(source, "BBBUSDT", BASE + pd.Timedelta(days=5), 3)
    with pytest.raises(MlHistoryGapError, match="AAAUSDT"):
        sync_ml_history(source, store, now=now + pd.Timedelta(days=2), spec=_no_free_limit())
    assert target.read_bytes() == before
    assert not (store / OHLCV_DIR / "BBBUSDT.parquet").exists()


def test_pruned_new_symbol_fails_closed(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    _write_ohlcv(source, "OLDUSDT", BASE + pd.Timedelta(hours=2), 10)
    now = BASE + pd.Timedelta(days=1)
    sync_ml_history(source, store, now=now, spec=_no_free_limit())

    _write_ohlcv(source, "PRUNEDUSDT", BASE + pd.Timedelta(hours=2), 30)
    with pytest.raises(MlHistoryGapError, match="PRUNEDUSDT"):
        sync_ml_history(source, store, now=now, spec=_no_free_limit())
    assert not (store / OHLCV_DIR / "PRUNEDUSDT.parquet").exists()


def test_fresh_listing_accepted(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    now = BASE + pd.Timedelta(days=1)
    sync_ml_history(source, store, now=now, spec=_no_free_limit())

    _write_ohlcv(source, "NEWUSDT", BASE + pd.Timedelta(days=3), 5)
    report = sync_ml_history(source, store, now=now + pd.Timedelta(days=4), spec=_no_free_limit())
    assert report.new_symbols == ("NEWUSDT",)


def test_capacity_max_store_refuses(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    spec = replace(ML_HISTORY, max_store_bytes=1, min_free_bytes=0)

    with pytest.raises(MlHistoryCapacityError):
        sync_ml_history(source, store, now=BASE + pd.Timedelta(days=1), spec=spec)
    assert not store.exists()


def test_capacity_min_free_refuses(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)

    with pytest.raises(MlHistoryCapacityError):
        sync_ml_history(
            source,
            store,
            now=BASE + pd.Timedelta(days=1),
            spec=replace(ML_HISTORY, min_free_bytes=10),
            free_bytes=lambda _path: 5,
        )
    assert not store.exists()


def test_funding_synced_with_same_rules(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_funding(source, "AAAUSDT", BASE, 6)
    now = BASE + pd.Timedelta(days=3)
    sync_ml_history(source, store, now=now, spec=_no_free_limit())

    stored = _read(store, Path("funding") / "AAAUSDT.parquet")
    assert list(stored.columns) == ["timestamp", "funding_rate"]
    assert len(stored) == 6

    _write_funding(source, "AAAUSDT", BASE, 9)
    report = sync_ml_history(source, store, now=now + pd.Timedelta(days=1), spec=_no_free_limit())
    assert report.appended_rows == 3

    _write_funding(source, "AAAUSDT", BASE + pd.Timedelta(days=30), 2)
    with pytest.raises(MlHistoryGapError):
        sync_ml_history(source, store, now=now + pd.Timedelta(days=40), spec=_no_free_limit())


def test_store_errors_are_data_integrity_errors() -> None:
    assert issubclass(MlHistoryCapacityError, DataIntegrityError)
    assert issubclass(MlHistoryGapError, DataIntegrityError)


def test_empty_stored_file_fails_closed(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    now = BASE + pd.Timedelta(days=1)
    sync_ml_history(source, store, now=now, spec=_no_free_limit())
    empty = pd.DataFrame({column: pd.Series(dtype="float64") for column in ML_HISTORY.ohlcv_columns})
    empty["timestamp"] = empty["timestamp"].astype("int64")
    empty.to_parquet(store / OHLCV_DIR / "AAAUSDT.parquet", index=False)

    with pytest.raises(MlHistoryGapError, match="empty"):
        sync_ml_history(source, store, now=now, spec=_no_free_limit())


def test_source_file_without_closed_bars_is_skipped(tmp_path: Path) -> None:
    source, store = tmp_path / "src", tmp_path / "store"
    _write_ohlcv(source, "AAAUSDT", BASE, 10)
    _write_ohlcv(source, "OPENUSDT", BASE + pd.Timedelta(days=1), 1)
    now = BASE + pd.Timedelta(hours=1)

    report = sync_ml_history(source, store, now=now, spec=_no_free_limit())

    assert report.symbols == 1
    assert not (store / OHLCV_DIR / "OPENUSDT.parquet").exists()
