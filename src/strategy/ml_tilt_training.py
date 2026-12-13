"""Gated ML tilt boundary training on the 1h source.

Lives outside ``ml_tilt`` because that module's source bytes are part of the release signal digest:
training-only changes must not alter the identity of a running ML book.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from src.core.instrument_settlements import InstrumentSettlementRegistry
from src.strategy.ml_tilt import (
    BoundaryTraining,
    MlTiltModel,
    boundary_schedule,
    forward_labels,
    label_data_end,
    load_model_set,
    save_model,
    train_boundary_model,
)
from src.strategy.ml_tilt_gates import (
    assert_boundary_extension,
    assert_training_rows_unaffected,
    unrecorded_early_ends,
)
from src.strategy.store import MlTiltValues
from src.strategy.targets import StrategySpec

_logger = logging.getLogger(__name__)


def train_gated_boundary_model(
    features: pd.DataFrame,
    *,
    entry_marks: pd.DataFrame,
    funding_by_symbol: Mapping[str, pd.Series],
    hourly_close: pd.DataFrame,
    boundary: pd.Timestamp,
    values: MlTiltValues,
    strategy: StrategySpec,
    settlement_registry: InstrumentSettlementRegistry,
) -> MlTiltModel:
    """Fit one boundary model after the unrecorded-end gate; the caller checks data sufficiency and extension.

    Raises:
        DataIntegrityError: A symbol with an unrecorded end could change training rows, or too few rows exist.
    """
    decisions = pd.DatetimeIndex(features.index.get_level_values("decision"))
    cutoff = boundary - pd.Timedelta(days=values.purge_days)
    early = unrecorded_early_ends(
        hourly_close,
        settlement_registry,
        audit_end=label_data_end(values, boundary, entry_hour_utc=strategy.entry_hour_utc),
    )
    irrelevant = assert_training_rows_unaffected(features, early, cutoff=cutoff)
    if irrelevant:
        _logger.info("[DATA] stage=ml_train boundary=%s unrecorded_irrelevant=%s", boundary.isoformat(), ",".join(irrelevant))
    past = features.loc[decisions < cutoff]
    labels = forward_labels(
        entry_marks,
        funding_by_symbol,
        hourly_close,
        past,
        values=values,
        entry_hour_utc=strategy.entry_hour_utc,
        snapshot_hour_utc=strategy.snapshot_hour_utc,
    )
    return train_boundary_model(past, labels, boundary, values=values)


def train_missing_boundaries(
    features: pd.DataFrame,
    *,
    entry_marks: pd.DataFrame,
    funding_by_symbol: Mapping[str, pd.Series],
    hourly_close: pd.DataFrame,
    until: pd.Timestamp,
    out_dir: Path,
    values: MlTiltValues,
    strategy: StrategySpec,
    settlement_registry: InstrumentSettlementRegistry,
) -> tuple[BoundaryTraining, ...]:
    """Train and save each scheduled boundary up to ``until`` that has no valid model in ``out_dir``.

    Labels are rebuilt per boundary from decisions before ``boundary - purge_days`` only, so the
    volatility floor never sees rows the boundary model could not have observed. Each new model must
    be an exact one-step extension of the latest earlier model before it is written.

    Raises:
        DataIntegrityError: An existing model file is invalid (left untouched), a boundary has too few rows,
            a symbol's unrecorded end could change training rows, or a new model is not a valid extension.
    """
    existing = {m.boundary: m for m in load_model_set(out_dir, values=values)}
    known = dict(existing)
    observed = hourly_close.dropna(how="all").index
    data_end = observed.max() + pd.Timedelta(hours=1) if len(observed) else None
    rows: list[BoundaryTraining] = []
    for boundary in boundary_schedule(values, until):
        if boundary in existing:
            kept = existing[boundary]
            rows.append(BoundaryTraining(boundary, kept.sha256, kept.n_rows, "exists"))
            continue
        if data_end is None or data_end < label_data_end(values, boundary, entry_hour_utc=strategy.entry_hour_utc):
            rows.append(BoundaryTraining(boundary, "", 0, "awaiting_data"))
            continue
        model = train_gated_boundary_model(
            features,
            entry_marks=entry_marks,
            funding_by_symbol=funding_by_symbol,
            hourly_close=hourly_close,
            boundary=boundary,
            values=values,
            strategy=strategy,
            settlement_registry=settlement_registry,
        )
        earlier = [b for b in known if b < boundary]
        if earlier:
            assert_boundary_extension(model, known[max(earlier)], values=values)
        save_model(model, out_dir)
        known[boundary] = model
        rows.append(BoundaryTraining(boundary, model.sha256, model.n_rows, "trained"))
    return tuple(rows)
