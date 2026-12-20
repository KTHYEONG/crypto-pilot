"""Volume-limited passive-then-taker fill model for capital-scaled shadow ledgers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.live.executor import PassiveExecutionPolicy

if TYPE_CHECKING:
    from src.live.settings import LiveSettings

_BPS: float = 1e4
_TAPE_NS_PER_MS: int = 1_000_000
_NS_PER_S: int = 1_000_000_000
DEPTH_LEVELS: int = 5
_DEFAULT_CAPITALS: tuple[float, ...] = (69_000.0, 207_000.0, 690_000.0)


@dataclass(frozen=True, slots=True)
class ScaledShadowConfig:
    maker_fee_bps: float
    taker_fee_bps: float
    taker_cap_bps: float
    max_cross_bps: float
    capitals_usdt: tuple[float, ...] = _DEFAULT_CAPITALS
    passive_s: float = 1800.0
    ack_delay_ms: int = 50
    anchor_max_lag_s: float = 300.0
    min_order_notional_usdt: float = 5.0
    readiness_grace_days: int = 3

    def __post_init__(self) -> None:
        if not self.capitals_usdt or any(not c > 0 for c in self.capitals_usdt):
            raise ValueError(f"capitals_usdt must be positive: {self.capitals_usdt}")
        if not self.passive_s > 0 or not self.anchor_max_lag_s > 0:
            raise ValueError("passive_s and anchor_max_lag_s must be positive")
        if self.ack_delay_ms < 0 or self.readiness_grace_days < 0:
            raise ValueError("ack_delay_ms and readiness_grace_days must be non-negative")
        if self.max_cross_bps <= self.taker_cap_bps:
            raise ValueError(f"max_cross_bps {self.max_cross_bps} must exceed taker_cap_bps {self.taker_cap_bps}")


def config_from_settings(settings: LiveSettings) -> ScaledShadowConfig:
    """Scaled-shadow fee and slippage contract taken from the live settings and passive policy."""
    return ScaledShadowConfig(
        maker_fee_bps=settings.maker_fee_bps,
        taker_fee_bps=settings.taker_fee_bps,
        taker_cap_bps=settings.taker_fee_bps + settings.taker_slippage_bps,
        max_cross_bps=PassiveExecutionPolicy().max_cross_bps,
    )


@dataclass(frozen=True, slots=True)
class OrderFill:
    symbol: str
    side: int
    qty: float
    anchor: float
    maker_qty: float
    taker_qty: float
    taker_vwap: float
    unfilled_qty: float
    reason: str


def _stamps_ns(book: pd.DataFrame) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(book["received_at"]).as_unit("ns").asi8, dtype="int64")


def _unfilled(symbol: str, side: int, qty: float, anchor: float, reason: str) -> OrderFill:
    return OrderFill(symbol, side, qty, anchor, 0.0, 0.0, float("nan"), qty, reason)


def _anchor(book: pd.DataFrame, stamps: np.ndarray, start: pd.Timestamp, cfg: ScaledShadowConfig) -> int | None:
    """Index of the first book row at or after ``start`` within the allowed lag, else None."""
    start_ns = pd.Timestamp(start).value
    index = int(np.searchsorted(stamps, start_ns, side="left"))
    if index >= stamps.shape[0] or stamps[index] - start_ns > int(cfg.anchor_max_lag_s * _NS_PER_S):
        return None
    row = book.iloc[index]
    mid = (float(row["bid_px_0"]) + float(row["ask_px_0"])) / 2.0
    return index if math.isfinite(mid) else None


def _through_volume(tape: pd.DataFrame, side: int, mid: float, anchor_ns: int, cfg: ScaledShadowConfig) -> float:
    times_ns = tape["transact_time_ms"].to_numpy(dtype="int64") * _TAPE_NS_PER_MS
    prices = tape["price"].to_numpy(dtype="float64")
    buyer_maker = tape["is_buyer_maker"].to_numpy(dtype="bool")
    lo = anchor_ns + cfg.ack_delay_ms * _TAPE_NS_PER_MS
    hi = anchor_ns + round(cfg.passive_s * _NS_PER_S)
    beyond_anchor = prices < mid if side > 0 else prices > mid
    through = (buyer_maker == (side > 0)) & beyond_anchor & (times_ns >= lo) & (times_ns <= hi)
    return float(tape["quantity"].to_numpy(dtype="float64")[through].sum())


def _taker_sweep(
    book: pd.DataFrame, row_index: int, side: int, residual: float, cfg: ScaledShadowConfig
) -> tuple[float, float]:
    row = book.iloc[row_index]
    bid0, ask0 = float(row["bid_px_0"]), float(row["ask_px_0"])
    mid = (bid0 + ask0) / 2.0
    if not (math.isfinite(bid0) and math.isfinite(ask0) and math.isfinite(mid)):
        return 0.0, float("nan")
    cap = cfg.taker_cap_bps / _BPS
    cross = cfg.max_cross_bps / _BPS
    if side > 0:
        limit = min(ask0 * (1.0 + cap), mid * (1.0 + cross))
        prefix = "ask"
    else:
        limit = max(bid0 * (1.0 - cap), mid * (1.0 - cross))
        prefix = "bid"
    remaining = residual
    paid = 0.0
    for level in range(DEPTH_LEVELS):
        price = float(row[f"{prefix}_px_{level}"])
        if remaining <= 0.0 or not math.isfinite(price):
            break
        if (price > limit) if side > 0 else (price < limit):
            break
        available = float(row[f"{prefix}_qty_{level}"])
        take = min(remaining, available) if math.isfinite(available) and available > 0.0 else 0.0
        paid += take * price
        remaining -= take
    taken = residual - remaining
    return taken, (paid / taken if taken > 0.0 else float("nan"))


def simulate_order(
    *,
    symbol: str,
    side: int,
    qty: float,
    book: pd.DataFrame | None,
    tape: pd.DataFrame | None,
    start: pd.Timestamp,
    cfg: ScaledShadowConfig,
) -> OrderFill:
    """Volume-limited fill of one order against the recorded book and the aggTrades tape.

    Passive fills need strictly-through prints inside ``[anchor + ack, anchor + passive_s]``;
    the residual crosses the book at the window end, capped by taker_cap and max_cross.
    """
    if side not in (1, -1) or not (math.isfinite(qty) and qty > 0.0):
        raise ValueError(f"invalid order side={side} qty={qty}")
    if book is None or book.empty:
        return _unfilled(symbol, side, qty, float("nan"), "no_book")
    stamps = _stamps_ns(book)
    index = _anchor(book, stamps, start, cfg)
    if index is None:
        return _unfilled(symbol, side, qty, float("nan"), "no_book")
    anchor_ns = int(stamps[index])
    row = book.iloc[index]
    mid = (float(row["bid_px_0"]) + float(row["ask_px_0"])) / 2.0
    if tape is None:
        maker_qty = 0.0
        taker_index = index
        reason = "taker_only_no_tape"
    else:
        maker_qty = min(qty, _through_volume(tape, side, mid, anchor_ns, cfg))
        horizon_ns = anchor_ns + round(cfg.passive_s * _NS_PER_S)
        taker_index = int(np.searchsorted(stamps, horizon_ns, side="right")) - 1
        reason = "maker"
    residual = qty - maker_qty
    taker_qty, taker_vwap = (0.0, float("nan"))
    if residual > 0.0:
        taker_qty, taker_vwap = _taker_sweep(book, taker_index, side, residual, cfg)
    unfilled = max(0.0, qty - maker_qty - taker_qty)
    if tape is not None and (taker_qty > 0.0 or unfilled > 0.0):
        reason = "maker_taker"
    return OrderFill(symbol, side, qty, mid, maker_qty, taker_qty, taker_vwap, unfilled, reason)
