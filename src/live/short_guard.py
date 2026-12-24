"""단기 숏 손실 가드: 사이클 종료 시 숏별 청산 트리거를 무장하고, 다음 사이클에서 1분봉으로 발동을 판정한다.

가드는 거래소에 놓이는 주문이 아니다(파트 1: PAPER 시뮬레이션). 트리거 가격은 기준가 대비
손실이 `loss_fraction * equity`에 도달하는 마크 가격이며, 발동 체결은 발동 분의 실제 체결 종가
이상으로 집행된다.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.durable_io import durable_write_text
from src.common.errors import DataIntegrityError
from src.common.paths import DATA_DIR
from src.live.filters import SymbolFilters
from src.live.planner import CLIENT_ORDER_NAMESPACE, symbol_tag

_ONE_MINUTE = pd.Timedelta(minutes=1)
#: A venue may publish the newest completed minute late; a longer missing tail is a gap.
_TAIL_TOLERANCE = pd.Timedelta(minutes=2)
_BAR_COLUMNS = ("open_time", "close_time", "high", "close")


@dataclass(frozen=True, slots=True)
class ShortGuard:
    guard_id: str
    symbol: str
    quantity: Decimal
    reference_price: Decimal
    trigger_price: Decimal
    armed_at: pd.Timestamp


@dataclass(frozen=True, slots=True)
class ShortGuardPlan:
    decision_time: pd.Timestamp
    equity: Decimal
    loss_fraction: Decimal
    guards: tuple[ShortGuard, ...]


@dataclass(frozen=True, slots=True)
class GuardHit:
    guard: ShortGuard
    triggered_at: pd.Timestamp
    fill_price: Decimal


def _utc(stamp: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(stamp)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _decimal_positive(value: Any, label: str, symbol: str) -> Decimal:
    if value is None:
        raise DataIntegrityError(f"short guard {label} missing for {symbol}")
    number = Decimal(str(value))
    if not number.is_finite() or number <= 0:
        raise DataIntegrityError(f"short guard {label} must be positive for {symbol}: {value!r}")
    return number


def default_short_guard_path() -> Path:
    return DATA_DIR / "state" / "live_short_guard_plan.json"


def plan_short_guards(
    positions: Mapping[str, Decimal],
    marks: Mapping[str, Decimal],
    equity: Decimal,
    filters: Mapping[str, SymbolFilters],
    *,
    loss_fraction: Decimal,
    decision_time: pd.Timestamp,
    armed_at: Mapping[str, pd.Timestamp],
) -> ShortGuardPlan:
    """Arm one guard per held short; longs are never guarded.

    ``armed_at`` gives, per short, the moment from which its current quantity is held.

    Raises:
        DataIntegrityError: non-positive equity, a held short without a positive mark, or missing filters.
    """
    equity_value = Decimal(str(equity))
    if not equity_value.is_finite() or equity_value <= 0:
        raise DataIntegrityError(f"short guard equity must be positive: {equity!r}")
    loss = Decimal(str(loss_fraction))
    stamp = _utc(decision_time)
    guards: list[ShortGuard] = []
    for symbol in sorted(positions):
        qty = Decimal(str(positions[symbol]))
        if qty >= 0:
            continue
        mark = _decimal_positive(marks.get(symbol), "mark", symbol)
        if symbol not in filters:
            raise DataIntegrityError(f"short guard filters missing for {symbol}")
        tick = filters[symbol].tick_size
        size = abs(qty)
        raw_trigger = mark + loss * equity_value / size
        trigger = (raw_trigger / tick).to_integral_value(rounding=ROUND_CEILING) * tick
        guards.append(
            ShortGuard(
                guard_id=f"{CLIENT_ORDER_NAMESPACE}g{stamp:%Y%m%d%H%M%S}-{symbol_tag(symbol)}",
                symbol=symbol,
                quantity=size,
                reference_price=mark,
                trigger_price=trigger,
                armed_at=_utc(armed_at[symbol]),
            )
        )
    return ShortGuardPlan(
        decision_time=stamp,
        equity=equity_value,
        loss_fraction=loss,
        guards=tuple(guards),
    )


def save_short_guard_plan(path: Path, plan: ShortGuardPlan) -> None:
    payload = {
        "decision_time": plan.decision_time.isoformat(),
        "equity": str(plan.equity),
        "loss_fraction": str(plan.loss_fraction),
        "guards": [
            {
                "guard_id": g.guard_id,
                "symbol": g.symbol,
                "quantity": str(g.quantity),
                "reference_price": str(g.reference_price),
                "trigger_price": str(g.trigger_price),
                "armed_at": g.armed_at.isoformat(),
            }
            for g in plan.guards
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    durable_write_text(path, json.dumps(payload, indent=2, sort_keys=True))


def load_short_guard_plan(path: Path) -> ShortGuardPlan | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        guards = tuple(
            ShortGuard(
                guard_id=str(g["guard_id"]),
                symbol=str(g["symbol"]),
                quantity=Decimal(g["quantity"]),
                reference_price=Decimal(g["reference_price"]),
                trigger_price=Decimal(g["trigger_price"]),
                armed_at=pd.Timestamp(g["armed_at"]),
            )
            for g in raw["guards"]
        )
        return ShortGuardPlan(
            decision_time=pd.Timestamp(raw["decision_time"]),
            equity=Decimal(raw["equity"]),
            loss_fraction=Decimal(raw["loss_fraction"]),
            guards=guards,
        )
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        raise DataIntegrityError(f"short guard plan corrupt: {path}") from exc


def klines_to_bars(rows: list[list[Any]]) -> pd.DataFrame:
    """Parse venue kline rows (traded or mark price) into a frame with Decimal high and close.

    Raises:
        DataIntegrityError: a row does not follow the kline schema or carries a non-positive or non-finite price.
    """
    try:
        records = [
            {
                "open_time": pd.Timestamp(int(row[0]), unit="ms", tz="UTC"),
                "close_time": pd.Timestamp(int(row[6]), unit="ms", tz="UTC"),
                "high": Decimal(str(row[2])),
                "close": Decimal(str(row[4])),
            }
            for row in rows
        ]
    except (IndexError, TypeError, ValueError, ArithmeticError) as exc:
        raise DataIntegrityError("kline schema mismatch") from exc
    if not all(price.is_finite() and price > 0 for record in records for price in (record["high"], record["close"])):
        raise DataIntegrityError("kline price must be finite and positive")
    return pd.DataFrame(records, columns=list(_BAR_COLUMNS))


def find_guard_hits(
    plan: ShortGuardPlan,
    mark_bars: Mapping[str, pd.DataFrame],
    trade_bars: Callable[[str, pd.Timestamp], pd.DataFrame],
    *,
    until: pd.Timestamp,
    slippage_bps: float,
) -> tuple[GuardHit, ...]:
    """Return the first mark-triggered hit per guard, using completed 1m bars opened at or after `armed_at` and closed by `until`.

    Raises:
        DataIntegrityError: a missing 1m bar inside the window or at
            either end of it, or the traded bar of a trigger minute is absent or is another minute.
    """
    slip = Decimal(str(slippage_bps)).scaleb(-4)
    until_ts = _utc(until)
    hits: list[GuardHit] = []
    for guard in plan.guards:
        bars = mark_bars[guard.symbol]
        window = bars[(bars["open_time"] >= guard.armed_at) & (bars["close_time"] <= until_ts)].sort_values("open_time")
        first_open = guard.armed_at.ceil("min")
        covered_until = first_open if window.empty else pd.Timestamp(window.iloc[-1]["close_time"])
        if until_ts - covered_until >= _TAIL_TOLERANCE:
            raise DataIntegrityError(f"short guard mark bars end early for {guard.symbol} at {covered_until}")
        if not window.empty and pd.Timestamp(window.iloc[0]["open_time"]) != first_open:
            raise DataIntegrityError(f"short guard mark bars do not start at arming for {guard.symbol}")
        previous: pd.Timestamp | None = None
        for row in window.itertuples(index=False):
            open_time = pd.Timestamp(row.open_time)
            if previous is not None and open_time - previous != _ONE_MINUTE:
                raise DataIntegrityError(f"short guard mark bar gap for {guard.symbol} between {previous} and {open_time}")
            previous = open_time
            if Decimal(row.high) < guard.trigger_price:
                continue
            triggered_at = pd.Timestamp(row.close_time)
            traded = trade_bars(guard.symbol, triggered_at)
            if traded.empty or pd.Timestamp(traded.iloc[0]["close_time"]) != triggered_at:
                raise DataIntegrityError(f"short guard traded bar missing for {guard.symbol} at {triggered_at}")
            traded_close = Decimal(str(traded.iloc[0]["close"]))
            base = max(guard.trigger_price, traded_close)
            hits.append(GuardHit(guard=guard, triggered_at=triggered_at, fill_price=base * (Decimal(1) + slip)))
            break
    return tuple(sorted(hits, key=lambda h: (h.triggered_at, h.guard.symbol)))
