"""Per-decision-day sizing context persisted beside the deployed target weights."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import SecretStr

from src.common.errors import DataIntegrityError
from src.live.deployed_weights import sibling_artifact_path, write_artifact_parquet
from src.live.errors import ArtifactSealError
from src.strategy.sizing import UnitMoments

SIZING_CONTEXT_TOKEN: str = "deployed_sizing_context"  # noqa: S105 - filename token, not a credential
SIZING_CONTEXT_LOOKBACK_DAYS: int = 5

_COLUMN_DTYPES: dict[str, str] = {
    "decision_day": "datetime64[ns, UTC]",
    "symbol": "string",
    "unit_weight": "float64",
    "adv_usdt": "float64",
    "daily_sigma": "float64",
    "snapshot_close": "float64",
    "exposure": "float64",
    "equity_usdt": "float64",
    "posterior_mean": "float64",
    "posterior_sigma": "float64",
    "unit_observations": "int64",
    "mean_haircut": "float64",
    "impact_y": "float64",
    "venue_snapshot": "string",
}
_SORT_KEYS: list[str] = ["decision_day", "symbol"]

_logger = logging.getLogger(__name__)


def sizing_context_path(weights_path: Path) -> Path:
    return sibling_artifact_path(weights_path, SIZING_CONTEXT_TOKEN)


def _empty_context() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in _COLUMN_DTYPES.items()})


def _validate_context(frame: pd.DataFrame, source: Path) -> None:
    missing = [name for name in _COLUMN_DTYPES if name not in frame.columns]
    if missing:
        raise DataIntegrityError(f"sizing context missing columns {missing}: {source}")
    dtype = frame["decision_day"].dtype
    if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC":
        raise DataIntegrityError(f"sizing context decision_day must be UTC: {source}")


def load_sizing_context(path: Path, *, artifact_key: SecretStr | None) -> pd.DataFrame:
    base = Path(path)
    stem = base.name.removesuffix(".enc")
    plain = base.with_name(stem)
    sealed = base.with_name(f"{stem}.enc")
    if plain.exists():
        candidate = plain
    elif sealed.exists():
        candidate = sealed
    else:
        return _empty_context()
    try:
        if candidate.name.endswith(".enc"):
            if artifact_key is None:
                raise ArtifactSealError(f"sealed artifact requires a key: {candidate}")
            from src.live.crypto import derive_key, read_sealed_parquet

            frame = read_sealed_parquet(candidate, derive_key(artifact_key))
        else:
            frame = pd.read_parquet(candidate)
    except ArtifactSealError:
        raise
    except Exception as exc:
        raise DataIntegrityError(f"sizing context unreadable: {candidate}: {exc}") from exc
    _validate_context(frame, candidate)
    return frame


def append_sizing_context(path: Path, rows: pd.DataFrame, *, artifact_key: SecretStr | None) -> bool:
    if rows.empty:
        return False
    days = pd.DatetimeIndex(rows["decision_day"].unique())
    if len(days) != 1:
        raise DataIntegrityError(f"sizing context rows must cover exactly one decision day: {len(days)}")
    day = days[0]
    existing = load_sizing_context(path, artifact_key=artifact_key)
    if not existing.empty and (pd.DatetimeIndex(existing["decision_day"]) == day).any():
        return False
    combined = pd.concat([existing, rows], ignore_index=True)
    combined = combined.sort_values(_SORT_KEYS, kind="stable").reset_index(drop=True)
    write_artifact_parquet(combined, Path(path), artifact_key)
    _logger.info("[PORTFOLIO] stage=sizing_context decision_day=%s rows=%d", day.date(), len(rows))
    return True


def build_sizing_context_rows(
    *,
    day: pd.Timestamp,
    unit_weights: pd.DataFrame,
    adv: pd.DataFrame,
    daily_sigma: pd.DataFrame,
    snapshot_close: pd.Series,
    positions: Mapping[str, float],
    exposure: float,
    equity_usdt: float,
    moments: UnitMoments | None,
    mean_haircut: float,
    impact_y: float,
    venue_snapshot: str,
) -> pd.DataFrame:
    decision_day = pd.Timestamp(day)
    decision_day = decision_day.tz_localize("UTC") if decision_day.tzinfo is None else decision_day.tz_convert("UTC")
    decision_day = decision_day.normalize()
    if decision_day not in pd.DatetimeIndex(unit_weights.index):
        raise DataIntegrityError(f"no book row for {decision_day.date()}")
    window = unit_weights[pd.DatetimeIndex(unit_weights.index) <= decision_day].tail(SIZING_CONTEXT_LOOKBACK_DAYS)
    window_values = window.to_numpy(dtype="float64")
    active = np.isfinite(window_values) & (window_values != 0.0)
    booked = {str(column) for column in window.columns[active.any(axis=0)]}
    held = {str(symbol) for symbol, quantity in positions.items() if quantity != 0.0}
    symbols = sorted(booked | held)

    day_weights = unit_weights.loc[decision_day]
    posterior_mean = float("nan") if moments is None else float(moments.mean)
    posterior_sigma = float("nan") if moments is None else float(moments.sigma)
    observations = 0 if moments is None else int(moments.observations)

    def _at(frame: pd.DataFrame, symbol: str) -> float:
        if symbol not in frame.columns or decision_day not in frame.index:
            return float("nan")
        return float(frame.loc[decision_day, symbol])

    records = {
        "decision_day": pd.DatetimeIndex([decision_day] * len(symbols), tz="UTC"),
        "symbol": symbols,
        "unit_weight": [float(day_weights[s]) if s in day_weights.index else 0.0 for s in symbols],
        "adv_usdt": [_at(adv, s) for s in symbols],
        "daily_sigma": [_at(daily_sigma, s) for s in symbols],
        "snapshot_close": [float(snapshot_close.get(s, float("nan"))) for s in symbols],
        "exposure": [float(exposure)] * len(symbols),
        "equity_usdt": [float(equity_usdt)] * len(symbols),
        "posterior_mean": [posterior_mean] * len(symbols),
        "posterior_sigma": [posterior_sigma] * len(symbols),
        "unit_observations": [observations] * len(symbols),
        "mean_haircut": [float(mean_haircut)] * len(symbols),
        "impact_y": [float(impact_y)] * len(symbols),
        "venue_snapshot": [venue_snapshot] * len(symbols),
    }
    frame = pd.DataFrame(records)
    return frame.astype(_COLUMN_DTYPES)
