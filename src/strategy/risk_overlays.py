"""Research-only per-name volatility clip applied to a finished dollar-neutral target book."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.errors import DataIntegrityError

_NEUTRAL_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class VolAwareClipConfig:
    """Annualized sigma reference and snapshot-return window for the per-name clip."""

    sigma_ref_annual: float = 3.0
    window_days: int = 30
    min_periods: int = 10
    days_per_year: int = 365

    def __post_init__(self) -> None:
        for name in ("sigma_ref_annual", "window_days", "min_periods", "days_per_year"):
            if isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must not be a bool")
        if not isinstance(self.sigma_ref_annual, (int, float)) or not math.isfinite(self.sigma_ref_annual):
            raise ValueError("sigma_ref_annual must be a finite number")
        if self.sigma_ref_annual <= 0:
            raise ValueError("sigma_ref_annual must be positive")
        object.__setattr__(self, "sigma_ref_annual", float(self.sigma_ref_annual))
        if not isinstance(self.window_days, int) or self.window_days < 2:
            raise ValueError("window_days must be an integer >= 2")
        if not isinstance(self.min_periods, int) or not 2 <= self.min_periods <= self.window_days:
            raise ValueError("min_periods must be an integer in [2, window_days]")
        if not isinstance(self.days_per_year, int) or self.days_per_year <= 0:
            raise ValueError("days_per_year must be a positive integer")


def vol_aware_clip_digest(config: VolAwareClipConfig) -> str:
    """Stable digest of the overlay config and this implementation's bytes."""
    payload = {
        "overlay": "vol_aware_clip",
        "config": asdict(config),
        "implementation": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def signal_digest_with_overlay(base: str, risk_overlay_digest: str | None) -> str:
    """Return ``base`` unchanged without an overlay, else a composite digest binding both."""
    if risk_overlay_digest is None:
        return base
    canonical = json.dumps({"base": base, "risk_overlay": risk_overlay_digest}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _snapshot_sigma(
    hourly_close: pd.DataFrame, *, snapshot_hour_utc: int, config: VolAwareClipConfig,
) -> pd.DataFrame:
    """Annualized trailing sigma per day, from the snapshot-hour closes only; row ``d`` uses closes up to ``d``."""
    snapshots = hourly_close.loc[np.asarray(hourly_close.index.hour == snapshot_hour_utc, dtype=bool)]
    if snapshots.empty:
        raise DataIntegrityError("vol-aware clip found no snapshot-hour closes")
    days = pd.DatetimeIndex(snapshots.index.normalize())
    if days.has_duplicates:
        raise DataIntegrityError("vol-aware clip found duplicate snapshot-hour closes for one day")
    daily = pd.DataFrame(snapshots.to_numpy(dtype=float), index=days, columns=hourly_close.columns)
    daily = daily.reindex(pd.date_range(days.min(), days.max(), freq="D"))
    returns = (daily / daily.shift(1) - 1.0).where(lambda frame: np.isfinite(frame))
    rolling = returns.rolling(config.window_days, min_periods=config.min_periods).std(ddof=1)
    return rolling * math.sqrt(config.days_per_year)


def _clip_row(weights: np.ndarray, sigma: np.ndarray, sigma_ref: float) -> np.ndarray:
    held = weights != 0.0
    if not bool(held.any()):
        return np.zeros_like(weights)
    known = held & np.isfinite(sigma)
    if not bool(known.any()):
        raise DataIntegrityError("vol-aware clip row has no finite sigma for any held name")
    sigma_eff = np.where(known, sigma, float(sigma[known].max()))
    scale = np.where(held, np.minimum(1.0, sigma_ref / sigma_eff), 1.0)
    out = weights * scale
    if not bool((scale < 1.0).any()) and abs(float(weights.sum())) <= _NEUTRAL_TOLERANCE * max(1.0, float(np.abs(weights).sum())):
        return weights.copy()
    positive = out > 0.0
    negative = out < 0.0
    long_side = float(out[positive].sum())
    short_side = float(-out[negative].sum())
    if long_side <= 0.0 or short_side <= 0.0:
        return np.zeros_like(weights)
    matched = min(long_side, short_side)
    out[positive] *= matched / long_side
    out[negative] *= matched / short_side
    return out


def vol_aware_clip(
    target_weights: pd.DataFrame,
    hourly_close: pd.DataFrame,
    *,
    entry_offset: pd.Timedelta,
    snapshot_hour_utc: int,
    config: VolAwareClipConfig,
) -> pd.DataFrame:
    """Scale each held name by ``min(1, sigma_ref / sigma)`` and shrink the larger side to neutrality.

    Entry label ``e`` is decided at ``e - entry_offset`` from the snapshot close of that day, so only
    closes at or before that snapshot are read. Raises DataIntegrityError when a non-finite weight
    appears or a row's held names all lack sigma.
    """
    weights = target_weights.to_numpy(dtype=float)
    if not bool(np.isfinite(weights).all()):
        raise DataIntegrityError("vol-aware clip requires finite target weights")
    sigma = _snapshot_sigma(hourly_close, snapshot_hour_utc=snapshot_hour_utc, config=config)
    decision_days = pd.DatetimeIndex(target_weights.index - entry_offset).normalize()
    sigma_rows = sigma.reindex(index=decision_days, columns=target_weights.columns).to_numpy(dtype=float)
    out = np.zeros_like(weights)
    for row in range(weights.shape[0]):
        out[row] = _clip_row(weights[row], sigma_rows[row], config.sigma_ref_annual)
    return pd.DataFrame(out, index=target_weights.index, columns=target_weights.columns)
