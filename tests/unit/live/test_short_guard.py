from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pytest

from src.common.errors import DataIntegrityError
from src.common.paths import DATA_DIR
from src.live.filters import SymbolFilters
from src.live.short_guard import (
    ShortGuardPlan,
    default_short_guard_path,
    find_guard_hits,
    klines_to_bars,
    load_short_guard_plan,
    plan_short_guards,
    save_short_guard_plan,
)

DECISION = pd.Timestamp("2026-12-23T00:00:00Z")
ARMED = pd.Timestamp("2026-12-23T00:00:30Z")
UNTIL = pd.Timestamp("2026-12-24T00:00:00Z")
LOSS = Decimal("0.15")


def _filters(symbol: str, tick: str = "0.01") -> SymbolFilters:
    return SymbolFilters(
        symbol=symbol,
        tick_size=Decimal(tick),
        step_size=Decimal("0.001"),
        min_qty=Decimal("0.001"),
        min_notional=Decimal("5"),
        max_qty=Decimal("100000"),
        quantity_precision=3,
        price_precision=2,
    )


def _plan(positions: dict[str, Decimal], marks: dict[str, Decimal], equity: Decimal = Decimal("1000")) -> ShortGuardPlan:
    return plan_short_guards(
        positions,
        marks,
        equity,
        {s: _filters(s) for s in positions},
        loss_fraction=LOSS,
        decision_time=DECISION,
        armed_at=dict.fromkeys(positions, ARMED),
    )


def _rows(start: pd.Timestamp, highs: list[str], closes: list[str] | None = None) -> pd.DataFrame:
    closes = closes or ["1"] * len(highs)
    rows = []
    for i, (high, close) in enumerate(zip(highs, closes, strict=True)):
        open_ms = int((start + pd.Timedelta(minutes=i)).timestamp() * 1000)
        rows.append([open_ms, close, high, close, close, "1", open_ms + 59_999])
    return klines_to_bars(rows)


def _no_trade(symbol: str, ts: pd.Timestamp) -> pd.DataFrame:
    raise AssertionError(f"trade bar must not be fetched for {symbol} at {ts}")


def test_trigger_price_matches_loss_budget() -> None:
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    (guard,) = plan.guards
    budget = guard.quantity * (guard.trigger_price - guard.reference_price)
    assert budget >= LOSS * plan.equity
    assert budget - guard.quantity * Decimal("0.01") < LOSS * plan.equity


def test_longs_are_never_guarded() -> None:
    plan = _plan({"LONG": Decimal("5"), "SHORT": Decimal("-2")}, {"LONG": Decimal("10"), "SHORT": Decimal("20")})
    assert [g.symbol for g in plan.guards] == ["SHORT"]


def test_missing_mark_fails_closed() -> None:
    with pytest.raises(DataIntegrityError):
        _plan({"AAA": Decimal("-1")}, {})


def test_non_positive_equity_fails_closed() -> None:
    with pytest.raises(DataIntegrityError):
        _plan({"AAA": Decimal("-1")}, {"AAA": Decimal("1")}, equity=Decimal("0"))


def test_bars_before_arming_are_ignored() -> None:
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    before = _rows(ARMED.floor("min") - pd.Timedelta(minutes=1), ["999"])
    after = _rows(UNTIL, ["999"])
    in_window = _rows(ARMED.ceil("min"), ["50"] * 1439)
    bars = pd.concat([before, in_window, after], ignore_index=True)
    assert find_guard_hits(plan, {"AAA": bars}, _no_trade, until=UNTIL, slippage_bps=50.0) == ()


def test_first_touch_fill_is_never_better_than_trigger() -> None:
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    trigger = plan.guards[0].trigger_price
    bars = _rows(ARMED.ceil("min"), ["50", str(trigger + 5)])
    trade = _rows(ARMED.ceil("min") + pd.Timedelta(minutes=1), [str(trigger)], [str(trigger)])
    until = ARMED.ceil("min") + pd.Timedelta(minutes=2)
    (hit,) = find_guard_hits(plan, {"AAA": bars}, lambda s, ts: trade, until=until, slippage_bps=50.0)
    assert hit.triggered_at == ARMED.ceil("min") + pd.Timedelta(minutes=2) - pd.Timedelta(milliseconds=1)
    assert hit.fill_price >= trigger
    assert hit.fill_price == trigger * Decimal("1.005")


def test_bar_gap_raises() -> None:
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    start = ARMED.ceil("min")
    bars = pd.concat([_rows(start, ["50"]), _rows(start + pd.Timedelta(minutes=2), ["50"])], ignore_index=True)
    with pytest.raises(DataIntegrityError, match="gap"):
        find_guard_hits(plan, {"AAA": bars}, _no_trade, until=start + pd.Timedelta(minutes=3), slippage_bps=50.0)


@pytest.mark.parametrize("count", [0, 5])
def test_bars_ending_early_raise(count: int) -> None:
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    with pytest.raises(DataIntegrityError, match="end early"):
        find_guard_hits(plan, {"AAA": _rows(ARMED.ceil("min"), ["50"] * count)}, _no_trade, until=UNTIL, slippage_bps=50.0)


def test_retry_seconds_after_arming_has_nothing_to_judge() -> None:
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    assert find_guard_hits(plan, {"AAA": klines_to_bars([])}, _no_trade, until=ARMED + pd.Timedelta(seconds=80), slippage_bps=50.0) == ()


def test_plan_roundtrip_and_absent_file(tmp_path) -> None:
    path = tmp_path / "plan.json"
    assert load_short_guard_plan(path) is None
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    save_short_guard_plan(path, plan)
    assert load_short_guard_plan(path) == plan
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DataIntegrityError):
        load_short_guard_plan(path)


def test_missing_filters_fail_closed() -> None:
    with pytest.raises(DataIntegrityError, match="filters"):
        plan_short_guards({"AAA": Decimal("-1")}, {"AAA": Decimal("1")}, Decimal("10"), {}, loss_fraction=LOSS, decision_time=DECISION, armed_at={"AAA": ARMED})


def test_non_positive_mark_fails_closed() -> None:
    with pytest.raises(DataIntegrityError, match="positive"):
        _plan({"AAA": Decimal("-1")}, {"AAA": Decimal("0")})


def test_malformed_kline_row_fails_closed() -> None:
    with pytest.raises(DataIntegrityError, match="schema"):
        klines_to_bars([[1, "1"]])


@pytest.mark.parametrize("price", ["Infinity", "NaN", "0"])
def test_unusable_kline_price_fails_closed(price: str) -> None:
    with pytest.raises(DataIntegrityError, match="finite and positive"):
        _rows(ARMED, ["1"], [price])


def test_missing_first_minute_raises() -> None:
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    start = ARMED.ceil("min")
    with pytest.raises(DataIntegrityError, match="start at arming"):
        find_guard_hits(plan, {"AAA": _rows(start + pd.Timedelta(minutes=1), ["50"])}, _no_trade, until=start + pd.Timedelta(minutes=2), slippage_bps=50.0)


@pytest.mark.parametrize("offset", [None, 1])
def test_trigger_without_its_own_traded_bar_raises(offset: int | None) -> None:
    """An absent bar, or a later minute returned in its place, never prices the exit."""
    plan = _plan({"AAA": Decimal("-10")}, {"AAA": Decimal("50")})
    start = ARMED.ceil("min")
    traded = klines_to_bars([]) if offset is None else _rows(start + pd.Timedelta(minutes=offset), ["999"], ["999"])
    with pytest.raises(DataIntegrityError, match="traded bar missing"):
        find_guard_hits(plan, {"AAA": _rows(start, ["999"])}, lambda s, ts: traded, until=start + pd.Timedelta(minutes=1), slippage_bps=50.0)


def test_default_plan_path_lives_in_the_state_directory() -> None:
    assert default_short_guard_path() == DATA_DIR / "state" / "live_short_guard_plan.json"
