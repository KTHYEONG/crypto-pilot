"""Fail-closed gates for ML tilt boundary training on the 1h source (no 3m lake required)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import pandas as pd

from src.common.errors import DataIntegrityError

if TYPE_CHECKING:
    from src.core.instrument_settlements import InstrumentSettlementRegistry
    from src.strategy.ml_tilt import MlTiltModel
    from src.strategy.store import MlTiltValues


@dataclass(frozen=True, slots=True)
class MlTrainingGateSpec:
    """Bounds for the unrecorded-end relevance gate.

    ``unrecorded_end_lookback`` is the longest announcement-to-last-trade span of any committed record;
    decisions older than it cannot observe a symbol's end through its announcement.
    """

    unrecorded_end_lookback: pd.Timedelta
    bar_interval: pd.Timedelta


ML_TRAINING_GATE: Final = MlTrainingGateSpec(
    unrecorded_end_lookback=pd.Timedelta(days=30),
    bar_interval=pd.Timedelta(hours=1),
)


def unrecorded_early_ends(
    hourly_close: pd.DataFrame,
    registry: InstrumentSettlementRegistry,
    *,
    audit_end: pd.Timestamp,
    spec: MlTrainingGateSpec = ML_TRAINING_GATE,
) -> dict[str, pd.Timestamp]:
    """Map each symbol that stopped before ``audit_end`` without a settlement or truncation record to its last bar."""
    if hourly_close.empty:
        return {}
    observed = hourly_close.loc[hourly_close.index < audit_end]
    early: dict[str, pd.Timestamp] = {}
    for symbol in observed.columns:
        bars = observed[symbol].dropna()
        if bars.empty:
            continue
        last = pd.Timestamp(bars.index.max())
        if last + spec.bar_interval >= audit_end:
            continue
        if registry.truncation_for(symbol) is not None:
            continue
        if any(record.last_trade_at <= audit_end for record in registry.settlements_for(symbol)):
            continue
        early[str(symbol)] = last
    return early


def assert_training_rows_unaffected(
    features: pd.DataFrame,
    early_ends: Mapping[str, pd.Timestamp],
    *,
    cutoff: pd.Timestamp,
    spec: MlTrainingGateSpec = ML_TRAINING_GATE,
) -> tuple[str, ...]:
    """Raise when a missing record could change training rows; otherwise return the sorted irrelevant symbols.

    Raises:
        DataIntegrityError: A symbol with an unrecorded end has feature rows inside its lookback before ``cutoff``.
    """
    decisions = pd.DatetimeIndex(features.index.get_level_values("decision"))
    symbols = features.index.get_level_values("symbol")
    relevant: list[str] = []
    for symbol, last in sorted(early_ends.items()):
        window = (symbols == symbol) & (decisions >= last - spec.unrecorded_end_lookback) & (decisions < cutoff)
        if bool(window.any()):
            relevant.append(f"{symbol} (last_bar={last.isoformat()})")
    if relevant:
        raise DataIntegrityError(
            "unrecorded early end affects training rows: "
            + ", ".join(relevant)
            + "; run `data build-settlement-registry` and review",
        )
    return tuple(sorted(early_ends))


def assert_boundary_extension(new: MlTiltModel, previous: MlTiltModel, *, values: MlTiltValues) -> None:
    """Accept a new boundary model only as an exact one-step extension of the previous one.

    Raises:
        DataIntegrityError: The boundary step, feature names, values digest, LightGBM version, or row
            growth differs from the expected extension (the message names the field).
    """
    expected_boundary = previous.boundary + pd.Timedelta(days=values.retrain_days)
    if new.boundary != expected_boundary:
        raise DataIntegrityError(f"boundary: expected {expected_boundary.isoformat()}, got {new.boundary.isoformat()}")
    if new.feature_names != previous.feature_names:
        raise DataIntegrityError(f"feature_names: expected {previous.feature_names}, got {new.feature_names}")
    if new.values_digest != previous.values_digest:
        raise DataIntegrityError(f"values_digest: expected {previous.values_digest}, got {new.values_digest}")
    if new.lightgbm_version != previous.lightgbm_version:
        raise DataIntegrityError(
            f"lightgbm_version: expected {previous.lightgbm_version}, got {new.lightgbm_version}",
        )
    expected_rows = previous.n_rows + values.retrain_days * values.feature_breadth
    if new.n_rows != expected_rows:
        raise DataIntegrityError(f"n_rows: expected {expected_rows}, got {new.n_rows}")
