"""Shared account-run helpers: equity to deployed returns and survival flags."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.common.errors import DataIntegrityError


def utc_series(values: pd.Series, label: str) -> pd.Series:
    if not isinstance(values, pd.Series) or values.empty:
        raise DataIntegrityError(f"{label} must be a non-empty Series")
    series = pd.Series(values.to_numpy(dtype="float64"), index=values.index, dtype="float64")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise DataIntegrityError(f"{label} must carry a DatetimeIndex")
    index = series.index
    if index.tz is None:
        index = index.tz_localize("UTC")
    series.index = index.tz_convert("UTC")
    return series


def deployed_returns_from_equity(frame: pd.DataFrame, capital: float, label: str) -> pd.Series:
    values = frame["equity"].to_numpy(dtype="float64")
    if not values.size or not math.isfinite(capital) or capital <= 0 or not np.isfinite(values).all() or (values < 0).any():
        raise DataIntegrityError("account equity and initial capital must be finite and non-negative with positive capital")
    previous = np.concatenate(([capital], values[:-1]))
    if bool(((previous == 0) & (values > 0)).any()):
        raise DataIntegrityError("account equity resurrects after liquidation")
    returns = np.divide(values, previous, out=np.ones_like(values), where=previous > 0) - 1.0
    return utc_series(pd.Series(returns, index=frame.index), label)


def account_survival_flags(payload: dict[str, Any]) -> tuple[bool, bool, int]:
    try:
        base_raw = payload["liquidated_at"]
        breaches_raw = payload["initial_margin_breaches"]
        stress_raw = payload["stress_execution"]["liquidated_at"]
    except (KeyError, TypeError, AttributeError) as exc:
        raise DataIntegrityError("account run predates survival accounting") from exc
    if base_raw is not None and not isinstance(base_raw, str):
        raise DataIntegrityError("account run predates survival accounting")
    if stress_raw is not None and not isinstance(stress_raw, str):
        raise DataIntegrityError("account run predates survival accounting")
    if type(breaches_raw) is not int or breaches_raw < 0:
        raise DataIntegrityError("account run predates survival accounting")
    return base_raw is not None, stress_raw is not None, breaches_raw
