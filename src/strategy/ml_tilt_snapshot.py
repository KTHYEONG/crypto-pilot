"""Snapshot-row ML tilt features built in census column blocks.

Returns the same frame as ``src.strategy.ml_tilt.member_rank_features`` while never materializing a full
hourly feature panel for column-local members, so training peak memory scales with the block size.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
import pandas as pd

from src.common.errors import DataIntegrityError
from src.strategy.features import FEATURE_REGISTRY, MARKET_CLOSE_PANEL, _finite
from src.strategy.horizons import vol_normalized_horizon_signal
from src.strategy.ml_tilt import _ML_REQUIRED_PANELS, MEMBER_RANK_PREFIX
from src.strategy.store import MlTiltValues
from src.strategy.targets import StrategySpec, compute_source_readiness
from src.strategy.universe import build_pit_roster

SNAPSHOT_COLUMN_BLOCK: Final[int] = 128
_COLUMN_LOCAL_MEMBERS: Final = frozenset({"flow_imb_168h", "flow_imb_720h", "xs_idio_mom_336h", "mom3_skew_168h"})
_ROW_DEMEANED_HORIZONS: Final[Mapping[str, int]] = {"xs_mom_336h": 336, "xs_mom_720h": 720}


def snapshot_member_rank_features(
    hourly_panels: Mapping[str, pd.DataFrame],
    hourly_available_at: pd.DataFrame,
    daily_close: pd.DataFrame,
    daily_quote_volume: pd.DataFrame,
    census: tuple[str, ...],
    *,
    market_close: pd.DataFrame,
    strategy: StrategySpec,
    values: MlTiltValues,
    blocked_decisions: pd.DataFrame | None = None,
    column_block: int = SNAPSHOT_COLUMN_BLOCK,
) -> pd.DataFrame:
    """Return per-member percentile-rank features indexed by (decision, symbol), bit-identical to member_rank_features.

    Raises:
        ValueError: The strategy references an unregistered feature, or ``column_block`` is below 1.
        DataIntegrityError: Source planes or market census are misaligned.
    """
    if column_block < 1:
        raise ValueError("column_block must be at least 1")
    registry = {spec.name: spec for spec in FEATURE_REGISTRY}
    if any(m.name not in registry for m in strategy.members):
        raise ValueError("strategy references an unregistered feature")
    _assert_aligned_inputs(hourly_panels, hourly_available_at, market_close, census)
    first = hourly_panels["close"]

    roster = build_pit_roster(
        daily_close,
        daily_quote_volume,
        census,
        breadth=values.feature_breadth,
        blocked_decisions=blocked_decisions,
    )
    decisions = roster.index[:-1]
    roster_dec = roster.loc[decisions].to_numpy(dtype=bool)
    panels = {**{p: hourly_panels[p] for p in _ML_REQUIRED_PANELS}, MARKET_CLOSE_PANEL: market_close}

    readiness = compute_source_readiness(hourly_available_at, decisions, strategy)
    bar_positions = np.asarray(readiness.bar_positions, dtype=np.int64)
    ready = np.asarray(readiness.ready, dtype=bool)
    census_hourly = first.columns.get_indexer(census)
    census_ready = np.zeros((len(decisions), len(census)), dtype=bool)
    valid_cols = census_hourly >= 0
    census_ready[:, valid_cols] = ready[:, census_hourly[valid_cols]]
    hit = np.flatnonzero(bar_positions >= 0)
    rows_i, rows_j = np.nonzero(roster_dec)

    columns: dict[str, np.ndarray] = {}
    for member in strategy.members:
        gathered = _gather_member(
            member.name, registry[member.name].builder, hourly_panels, panels, bar_positions[hit], column_block
        )
        snaps = np.full((len(decisions), len(census)), np.nan, dtype=np.float64)
        snaps[hit] = np.where(census_ready[hit], _to_census(gathered, census_hourly), np.nan)
        masked = np.where(roster_dec, snaps, np.nan)
        ranks = pd.DataFrame(masked).rank(axis=1, pct=True).to_numpy(dtype="float64") - 0.5
        columns[f"{MEMBER_RANK_PREFIX}{member.name}"] = ranks[rows_i, rows_j]

    index = pd.MultiIndex.from_arrays(
        [decisions[rows_i], pd.Index([census[j] for j in rows_j])],
        names=["decision", "symbol"],
    )
    return pd.DataFrame(columns, index=index, dtype="float64")


def _assert_aligned_inputs(
    hourly_panels: Mapping[str, pd.DataFrame],
    hourly_available_at: pd.DataFrame,
    market_close: pd.DataFrame,
    census: tuple[str, ...],
) -> None:
    if any(p not in hourly_panels for p in _ML_REQUIRED_PANELS):
        raise DataIntegrityError("hourly_panels must contain close, quote_vol, and taker_buy_quote")
    first = hourly_panels["close"]
    if any(
        not hourly_panels[p].index.equals(first.index) or list(hourly_panels[p].columns) != list(first.columns)
        for p in _ML_REQUIRED_PANELS
    ):
        raise DataIntegrityError("hourly panels must share an identical index and column order")
    if not hourly_available_at.index.equals(first.index) or list(hourly_available_at.columns) != list(first.columns):
        raise DataIntegrityError("hourly_available_at must align with the hourly panel")
    if not market_close.index.equals(first.index) or list(market_close.columns) != list(census):
        raise DataIntegrityError("market_close must share the hourly index and census columns")


def _column_blocks(n_columns: int, column_block: int) -> list[slice]:
    return [slice(start, min(start + column_block, n_columns)) for start in range(0, n_columns, column_block)]


def _gather_member(
    name: str,
    builder: Callable[[Mapping[str, pd.DataFrame]], pd.DataFrame],
    hourly_panels: Mapping[str, pd.DataFrame],
    panels: Mapping[str, pd.DataFrame],
    rows: np.ndarray,
    column_block: int,
) -> np.ndarray:
    """Snapshot matrix ``(len(rows), len(hourly columns))`` of one member in hourly column order."""
    first = hourly_panels["close"]
    n_columns = first.shape[1]
    if name in _COLUMN_LOCAL_MEMBERS:
        out = np.empty((len(rows), n_columns), dtype=np.float64)
        for block in _column_blocks(n_columns, column_block):
            block_panels = {p: hourly_panels[p].iloc[:, block] for p in _ML_REQUIRED_PANELS}
            block_panels[MARKET_CLOSE_PANEL] = panels[MARKET_CLOSE_PANEL]
            out[:, block] = builder(block_panels).to_numpy(dtype="float64")[rows]
        return out
    if name in _ROW_DEMEANED_HORIZONS:
        horizon = _ROW_DEMEANED_HORIZONS[name]
        out = np.empty((len(rows), n_columns), dtype=np.float64)
        for block in _column_blocks(n_columns, column_block):
            signal = vol_normalized_horizon_signal(np.log(first.iloc[:, block]), horizon)
            out[:, block] = signal.to_numpy(dtype="float64")[rows]
        frame = pd.DataFrame(out)
        return np.asarray(_finite(frame.sub(frame.mean(axis=1), axis=0)).to_numpy(dtype="float64"), dtype=np.float64)
    full = builder(panels).reindex(index=first.index, columns=first.columns)
    return np.asarray(full.to_numpy(dtype="float64")[rows], dtype=np.float64)


def _to_census(hourly_matrix: np.ndarray, census_hourly: np.ndarray) -> np.ndarray:
    census_matrix = np.full((hourly_matrix.shape[0], len(census_hourly)), np.nan, dtype=np.float64)
    valid = census_hourly >= 0
    census_matrix[:, valid] = hourly_matrix[:, census_hourly[valid]]
    return census_matrix
