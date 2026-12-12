"""Invariant guards for the 1h-native ML tilt training gates."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from src.common.errors import DataIntegrityError
from src.core.instrument_settlements import (
    DataTruncationRecord,
    InstrumentSettlementRecord,
    InstrumentSettlementRegistry,
    load_instrument_settlement_registry,
)
from src.strategy.ml_tilt import MlTiltModel
from src.strategy.ml_tilt_gates import (
    ML_TRAINING_GATE,
    assert_boundary_extension,
    assert_training_rows_unaffected,
    unrecorded_early_ends,
)
from src.strategy.store import MlTiltValues

_AUDIT_END = pd.Timestamp("2026-06-01", tz="UTC")
_HOUR = pd.Timedelta(hours=1)


def _grid(end: pd.Timestamp, periods: int) -> pd.DatetimeIndex:
    return pd.date_range(end - _HOUR * (periods - 1), periods=periods, freq="1h", tz="UTC")


def _closes(last_bars: dict[str, pd.Timestamp], *, start: pd.Timestamp, stop: pd.Timestamp) -> pd.DataFrame:
    grid = pd.date_range(start, stop, freq="1h", tz="UTC")
    frame = pd.DataFrame(1.0, index=grid, columns=list(last_bars))
    for symbol, last in last_bars.items():
        frame.loc[frame.index > last, symbol] = float("nan")
    return frame


def _settlement(
    symbol: str, last_trade_at: pd.Timestamp, announced_at: pd.Timestamp | None = None
) -> InstrumentSettlementRecord:
    return InstrumentSettlementRecord(
        symbol=symbol,
        event_id=f"{symbol}:{int(last_trade_at.value // 1_000_000)}",
        announced_at=announced_at or last_trade_at - pd.Timedelta(days=7),
        announcement_source="proxy_lead",
        announcement_evidence="",
        last_trade_at=last_trade_at,
        delivery_at=last_trade_at + pd.Timedelta(hours=8),
        settlement_price=1.0,
        price_source="flat_1h_klines",
        price_evidence="",
        fee_bps=0.0,
        evidence_digest="",
        verified_at=last_trade_at,
    )


def _registry(
    settlements: tuple[InstrumentSettlementRecord, ...] = (),
    truncations: tuple[DataTruncationRecord, ...] = (),
) -> InstrumentSettlementRegistry:
    return InstrumentSettlementRegistry(settlements=settlements, truncations=truncations)


def _features(rows: dict[str, list[pd.Timestamp]]) -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(
        [(decision, symbol) for symbol, decisions in rows.items() for decision in decisions],
        names=["decision", "symbol"],
    )
    return pd.DataFrame({"x": 0.0}, index=index)


def test_early_end_explained_by_settlement_is_not_returned() -> None:
    last = _AUDIT_END - pd.Timedelta(days=3)
    closes = _closes({"AAAUSDT": last}, start=last - pd.Timedelta(days=2), stop=_AUDIT_END)
    registry = _registry((_settlement("AAAUSDT", last),))
    assert unrecorded_early_ends(closes, registry, audit_end=_AUDIT_END) == {}


def test_early_end_explained_by_truncation_is_not_returned() -> None:
    last = _AUDIT_END - pd.Timedelta(days=3)
    closes = _closes({"AAAUSDT": last}, start=last - pd.Timedelta(days=2), stop=_AUDIT_END)
    truncation = DataTruncationRecord(
        symbol="AAAUSDT",
        data_end=last + _HOUR,
        evidence="collection stopped",
        verified_at=_AUDIT_END,
    )
    assert unrecorded_early_ends(closes, _registry(truncations=(truncation,)), audit_end=_AUDIT_END) == {}


def test_early_end_unrecorded_is_returned_with_its_last_bar() -> None:
    last = _AUDIT_END - pd.Timedelta(days=3)
    closes = _closes(
        {"AAAUSDT": last, "BBBUSDT": _AUDIT_END - _HOUR}, start=last - pd.Timedelta(days=2), stop=_AUDIT_END
    )
    result = unrecorded_early_ends(closes, _registry(), audit_end=_AUDIT_END)
    assert result == {"AAAUSDT": last}


def test_rows_after_audit_end_do_not_rescue_an_early_end() -> None:
    last = _AUDIT_END - pd.Timedelta(days=3)
    closes = _closes({"AAAUSDT": last}, start=last - pd.Timedelta(days=2), stop=_AUDIT_END + pd.Timedelta(days=2))
    closes.loc[closes.index >= _AUDIT_END, "AAAUSDT"] = 2.0
    assert unrecorded_early_ends(closes, _registry(), audit_end=_AUDIT_END) == {"AAAUSDT": last}


def test_full_coverage_symbol_is_not_returned() -> None:
    last = _AUDIT_END - _HOUR
    closes = _closes({"AAAUSDT": last}, start=last - pd.Timedelta(days=2), stop=_AUDIT_END)
    assert unrecorded_early_ends(closes, _registry(), audit_end=_AUDIT_END) == {}


def test_empty_frame_and_barless_symbol_yield_no_ends() -> None:
    assert unrecorded_early_ends(pd.DataFrame(), _registry(), audit_end=_AUDIT_END) == {}
    frame = _closes({"AAAUSDT": _AUDIT_END - _HOUR}, start=_AUDIT_END - pd.Timedelta(days=2), stop=_AUDIT_END)
    frame["BBBUSDT"] = float("nan")
    assert "BBBUSDT" not in unrecorded_early_ends(frame, _registry(), audit_end=_AUDIT_END)


def test_relevant_unrecorded_end_fails_closed() -> None:
    last = _AUDIT_END - pd.Timedelta(days=3)
    features = _features({"AAAUSDT": [last - pd.Timedelta(days=5)]})
    with pytest.raises(DataIntegrityError, match=r"AAAUSDT.*build-settlement-registry"):
        assert_training_rows_unaffected(features, {"AAAUSDT": last}, cutoff=last + pd.Timedelta(days=1))


def test_irrelevant_unrecorded_end_passes() -> None:
    last = _AUDIT_END - pd.Timedelta(days=3)
    features = _features({"AAAUSDT": [last - ML_TRAINING_GATE.unrecorded_end_lookback - pd.Timedelta(days=1)]})
    result = assert_training_rows_unaffected(features, {"AAAUSDT": last}, cutoff=last + pd.Timedelta(days=1))
    assert result == ("AAAUSDT",)


def test_rows_at_or_after_cutoff_are_ignored() -> None:
    last = _AUDIT_END - pd.Timedelta(days=3)
    cutoff = last - pd.Timedelta(days=1)
    features = _features({"AAAUSDT": [cutoff, cutoff + pd.Timedelta(days=2)]})
    assert assert_training_rows_unaffected(features, {"AAAUSDT": last}, cutoff=cutoff) == ("AAAUSDT",)


def test_lookback_covers_every_committed_settlement_record() -> None:
    registry = load_instrument_settlement_registry()
    assert registry.settlements
    for record in registry.settlements:
        assert record.last_trade_at - record.announced_at <= ML_TRAINING_GATE.unrecorded_end_lookback, record.event_id


def _values() -> MlTiltValues:
    from src.strategy.store import EXAMPLE_STORE_ROOT, ml_tilt_values

    base = ml_tilt_values(EXAMPLE_STORE_ROOT)
    assert base is not None
    return dataclasses.replace(base, retrain_days=91, feature_breadth=40)


def _model(values: MlTiltValues, **overrides: object) -> MlTiltModel:
    boundary = pd.Timestamp("2026-03-01", tz="UTC")
    fields: dict[str, object] = {
        "boundary": boundary,
        "train_end": boundary,
        "n_rows": 10_000,
        "feature_names": ("a", "b"),
        "values_digest": "digest",
        "lightgbm_version": "4.0.0",
        "model_text": "",
        "sha256": "sha",
    }
    fields.update(overrides)
    return MlTiltModel(**fields)  # type: ignore[arg-type]


def _next(previous: MlTiltModel, values: MlTiltValues, **overrides: object) -> MlTiltModel:
    fields: dict[str, object] = {
        "boundary": previous.boundary + pd.Timedelta(days=values.retrain_days),
        "n_rows": previous.n_rows + values.retrain_days * values.feature_breadth,
    }
    fields.update(overrides)
    return dataclasses.replace(previous, **fields)  # type: ignore[arg-type]


def test_extension_accepts_exact_growth() -> None:
    values = _values()
    previous = _model(values)
    assert_boundary_extension(_next(previous, values), previous, values=values)


def test_extension_rejects_row_drift() -> None:
    values = _values()
    previous = _model(values)
    with pytest.raises(DataIntegrityError, match="n_rows"):
        assert_boundary_extension(_next(previous, values, n_rows=previous.n_rows + 1), previous, values=values)


def test_extension_rejects_feature_change() -> None:
    values = _values()
    previous = _model(values)
    with pytest.raises(DataIntegrityError, match="feature_names"):
        assert_boundary_extension(_next(previous, values, feature_names=("a", "c")), previous, values=values)


def test_extension_rejects_digest_change() -> None:
    values = _values()
    previous = _model(values)
    with pytest.raises(DataIntegrityError, match="values_digest"):
        assert_boundary_extension(_next(previous, values, values_digest="other"), previous, values=values)


def test_extension_rejects_version_change() -> None:
    values = _values()
    previous = _model(values)
    with pytest.raises(DataIntegrityError, match="lightgbm_version"):
        assert_boundary_extension(_next(previous, values, lightgbm_version="4.1.0"), previous, values=values)


def test_extension_rejects_wrong_boundary_step() -> None:
    values = _values()
    previous = _model(values)
    with pytest.raises(DataIntegrityError, match="boundary"):
        assert_boundary_extension(
            _next(previous, values, boundary=previous.boundary + pd.Timedelta(days=90)),
            previous,
            values=values,
        )
