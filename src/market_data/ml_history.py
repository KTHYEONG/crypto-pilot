"""Never-pruned, column-pruned 1h and funding history store for ML tilt boundary training.

The live lake prunes to its retention window, but training reads history from the source start. This
store keeps only the columns training reads, mirrors the futures layout so it can be mounted as a futures
root, and only ever appends rows that are closed on the source and newer than the store's last row.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src.common.durable_io import durable_replace
from src.common.errors import DataIntegrityError

_logger = logging.getLogger(__name__)

_NS_PER_MS: Final = 1_000_000
_BYTES_PER_VALUE: Final = 8
_PARQUET_FOOTER_BYTES: Final = 64 * 1024
_OVERLAP_RTOL: Final = 1e-6
_NEW_SYMBOL_GRACE: Final = pd.Timedelta(days=1)
_OHLCV_FEED: Final = "ohlcv/1h"
_FUNDING_FEED: Final = "funding"
_FUNDING_COLUMNS: Final = ("timestamp", "funding_rate")


@dataclass(frozen=True, slots=True)
class MlHistorySpec:
    ohlcv_columns: tuple[str, ...]
    bar_interval: pd.Timedelta
    compression_level: int
    row_group_bars: int
    max_store_bytes: int
    min_free_bytes: int


ML_HISTORY: Final = MlHistorySpec(
    ohlcv_columns=("timestamp", "close", "quote_vol", "taker_buy_quote"),
    bar_interval=pd.Timedelta(hours=1),
    compression_level=3,
    row_group_bars=8760,
    max_store_bytes=3 * 2**30,
    min_free_bytes=20 * 2**30,
)


class MlHistoryCapacityError(DataIntegrityError):
    """The store would exceed its byte cap or leave less than the free-space floor."""


class MlHistoryGapError(DataIntegrityError):
    """Source history no longer connects to the store, so the store must be reseeded."""


@dataclass(frozen=True, slots=True)
class MlHistorySyncReport:
    symbols: int
    appended_rows: int
    new_symbols: tuple[str, ...]
    overlap_mismatches: int
    store_bytes: int


@dataclass(frozen=True, slots=True)
class _Feed:
    name: str
    columns: tuple[str, ...]
    compare: str
    bar: pd.Timedelta


@dataclass(frozen=True, slots=True)
class _FilePlan:
    feed: _Feed
    name: str
    source: Path
    target: Path
    store_last: int | None
    store_rows: int
    new_rows: int
    mismatches: int
    is_new_symbol: bool
    planned_bytes: int


def _free_bytes(path: Path) -> int:
    existing = path
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    return shutil.disk_usage(existing).free


def sync_ml_history(
    source_root: Path,
    store_root: Path,
    *,
    now: pd.Timestamp,
    spec: MlHistorySpec = ML_HISTORY,
    free_bytes: Callable[[Path], int] = _free_bytes,
) -> MlHistorySyncReport:
    """Append closed source rows to the store, failing closed before any write.

    Plans every feed file in memory, checks the store cap and free-space floor, then rewrites only the
    changed files atomically. Store rows are immutable: overlapping values that differ are counted, not
    replaced. The source tree is never modified and nothing is pruned.

    ``planned_bytes`` is a conservative upper bound: raw width times the rewritten row count plus a
    fixed footer, so the capacity check never admits a write that the real encoding would overflow.

    Raises:
        MlHistoryGapError: A store symbol's source history starts after its last stored bar, or a new
            symbol's first bar is not a fresh listing (its history was pruned before the store saw it).
        MlHistoryCapacityError: The planned write breaks ``max_store_bytes`` or ``min_free_bytes``.
    """
    cutoff_ms = _ms(pd.Timestamp(now))
    feeds = (
        _Feed(_OHLCV_FEED, spec.ohlcv_columns, "close", spec.bar_interval),
        _Feed(_FUNDING_FEED, _FUNDING_COLUMNS, "funding_rate", pd.Timedelta(0)),
    )
    plans: list[_FilePlan] = []
    for feed in feeds:
        plans.extend(_plan_feed(feed, source_root, store_root, cutoff_ms))
    symbols = sum(1 for p in plans if p.feed.name == _OHLCV_FEED)

    changed = [p for p in plans if p.new_rows > 0 or p.is_new_symbol]
    planned = sum(p.planned_bytes for p in changed)
    current = _store_bytes(store_root)
    if current + planned > spec.max_store_bytes:
        raise MlHistoryCapacityError(
            f"ml history store would reach {current + planned} bytes, above cap {spec.max_store_bytes}"
        )
    if free_bytes(store_root) - planned < spec.min_free_bytes:
        raise MlHistoryCapacityError(
            f"ml history write of {planned} bytes would leave less than {spec.min_free_bytes} bytes free"
        )

    for plan in changed:
        _write_plan(plan, spec, cutoff_ms)

    mismatches = sum(p.mismatches for p in plans)
    for plan in plans:
        if plan.mismatches:
            _logger.warning(
                "[DATA] stage=ml_history_sync overlap_mismatch feed=%s file=%s count=%d (store value kept)",
                plan.feed.name,
                plan.name,
                plan.mismatches,
            )
    report = MlHistorySyncReport(
        symbols=symbols,
        appended_rows=sum(p.new_rows for p in changed),
        new_symbols=tuple(
            sorted(p.name.removesuffix(".parquet") for p in changed if p.is_new_symbol and p.feed.name == _OHLCV_FEED)
        ),
        overlap_mismatches=mismatches,
        store_bytes=_store_bytes(store_root),
    )
    _logger.info(
        "[DATA] stage=ml_history_sync symbols=%d appended_rows=%d new_symbols=%d overlap_mismatches=%d store_bytes=%d",
        report.symbols,
        report.appended_rows,
        len(report.new_symbols),
        report.overlap_mismatches,
        report.store_bytes,
    )
    return report


def _plan_feed(
    feed: _Feed,
    source_root: Path,
    store_root: Path,
    cutoff_ms: int,
) -> list[_FilePlan]:
    source_dir = source_root / feed.name
    store_dir = store_root / feed.name
    closed_end = cutoff_ms - _ms_of(feed.bar)
    sources = _parquet_files(source_dir)
    stored = {p.name for p in _parquet_files(store_dir)}
    first_bars = _first_closed_bars(sources, closed_end)
    global_first = min(first_bars.values(), default=None)
    width = _BYTES_PER_VALUE * len(feed.columns)
    plans: list[_FilePlan] = []
    for path in sources:
        if path.name not in first_bars:
            continue
        source = _read_closed(path, feed.columns, closed_end)
        target = store_dir / path.name
        if path.name in stored:
            store = pd.read_parquet(target, columns=list(feed.columns))
            if store.empty:
                raise MlHistoryGapError(f"{feed.name} {path.name}: stored file is empty; reseed required")
            store_last = int(store["timestamp"].max())
            _assert_connects(feed, path.name, first_bars[path.name], store_last)
            mismatches = _overlap_mismatches(feed, store, source, store_last)
            new = source.loc[source["timestamp"] > store_last]
            store_rows = len(store)
            is_new = False
        else:
            if (
                stored
                and global_first is not None
                and first_bars[path.name] <= global_first + _ms_of(_NEW_SYMBOL_GRACE)
            ):
                raise MlHistoryGapError(
                    f"{feed.name} {path.name}: history starts at the pruned boundary before the store saw it"
                )
            new = source
            store_last = None
            mismatches = 0
            store_rows = 0
            is_new = True
        new_rows = len(new)
        planned = (store_rows + new_rows) * width + _PARQUET_FOOTER_BYTES if (new_rows or is_new) else 0
        plans.append(
            _FilePlan(
                feed=feed,
                name=path.name,
                source=path,
                target=target,
                store_last=store_last,
                store_rows=store_rows,
                new_rows=new_rows,
                mismatches=mismatches,
                is_new_symbol=is_new,
                planned_bytes=planned,
            )
        )
    return plans


def _assert_connects(feed: _Feed, name: str, source_first: int, store_last: int) -> None:
    if source_first > store_last:
        raise MlHistoryGapError(
            f"{feed.name} {name}: source starts at {source_first} after store end {store_last}; reseed required"
        )


def _overlap_mismatches(feed: _Feed, store: pd.DataFrame, source: pd.DataFrame, store_last: int) -> int:
    overlap = source.loc[source["timestamp"] <= store_last]
    merged = store.merge(overlap, on="timestamp", suffixes=("_store", "_source"))
    stored_values = merged[f"{feed.compare}_store"].to_numpy(dtype="float64")
    source_values = merged[f"{feed.compare}_source"].to_numpy(dtype="float64")
    return int((~np.isclose(stored_values, source_values, rtol=_OVERLAP_RTOL, atol=0.0)).sum())


def _write_plan(plan: _FilePlan, spec: MlHistorySpec, cutoff_ms: int) -> None:
    closed_end = cutoff_ms - _ms_of(plan.feed.bar)
    source = _read_closed(plan.source, plan.feed.columns, closed_end)
    if plan.store_last is None:
        merged = source
    else:
        stored = pd.read_parquet(plan.target, columns=list(plan.feed.columns))
        merged = pd.concat([stored, source.loc[source["timestamp"] > plan.store_last]], ignore_index=True)
    merged = merged.sort_values("timestamp", kind="stable").reset_index(drop=True)
    merged["timestamp"] = merged["timestamp"].astype("int64")
    for column in plan.feed.columns[1:]:
        merged[column] = merged[column].astype("float64")
    plan.target.parent.mkdir(parents=True, exist_ok=True)

    def _write(tmp: Path) -> None:
        merged.to_parquet(
            tmp,
            index=False,
            compression="zstd",
            compression_level=spec.compression_level,
            row_group_size=spec.row_group_bars,
        )

    durable_replace(plan.target, _write)


def _read_closed(path: Path, columns: tuple[str, ...], closed_end_ms: int) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=list(columns))
    frame = frame.loc[frame["timestamp"] <= closed_end_ms]
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def _first_closed_bars(paths: list[Path], closed_end_ms: int) -> dict[str, int]:
    firsts: dict[str, int] = {}
    for path in paths:
        stamps = pd.read_parquet(path, columns=["timestamp"])["timestamp"]
        stamps = stamps[stamps <= closed_end_ms]
        if not stamps.empty:
            firsts[path.name] = int(stamps.min())
    return firsts


def _parquet_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(directory.glob("*.parquet"))


def _store_bytes(store_root: Path) -> int:
    return sum(p.stat().st_size for feed in (_OHLCV_FEED, _FUNDING_FEED) for p in _parquet_files(store_root / feed))


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.tz_convert("UTC").value // _NS_PER_MS)


def _ms_of(delta: pd.Timedelta) -> int:
    return int(delta.value // _NS_PER_MS)
