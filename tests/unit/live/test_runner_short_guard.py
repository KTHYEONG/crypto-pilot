"""Short loss guard wiring in the PAPER cycle: booking hits once, arming per cycle."""

from __future__ import annotations

import dataclasses
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import src.live.runner as runner_mod
from src.common.errors import DataIntegrityError
from src.live.executor import ExecutionOutcome
from src.live.filters import SymbolFilters
from src.live.ledger import LedgerState, PositionSnapshot, load_ledger, save_ledger, seed_funding_watermark
from src.live.order_journal import OrderJournal
from src.live.settings import LiveSettings
from src.live.short_guard import load_short_guard_plan, plan_short_guards, save_short_guard_plan
from src.live.short_guard_cycle import arm_short_guards, book_short_guard_hits, fetch_mark_bars
from src.live.tax_ledger import read_tax_ledger
from tests.unit.live._runner_stubs import DECISION_TIME, NOW, StubMarketClient, StubOrderClient
from tests.unit.live.test_runner_shadow_cycle import _seed_close_artifact

ARMED = pd.Timestamp("2026-12-23T00:00:30Z")
UNTIL = pd.Timestamp("2026-12-24T00:00:00Z")
SYMBOL = "AAAUSDT"


class _Audit:
    def __init__(self) -> None:
        self.events: list[str] = []

    def record(self, event: str, **_fields: Any) -> None:
        self.events.append(event)


class _MarketClient(StubMarketClient):
    """Flat 1m bars except the given minutes after arming, which trade at `highs` (mark) and `trade_close` (trade)."""

    def __init__(self, highs: dict[int, str], trade_close: str) -> None:
        first = ARMED.ceil("min")
        self.minute_prices = {(SYMBOL, first + pd.Timedelta(minutes=minute)): high for minute, high in highs.items()}
        self._trade_close = trade_close

    def request(self, method: str, path: str, params: Any = None, *, signed: bool = False) -> Any:
        rows = super().request(method, path, params, signed=signed)
        return [[r[0], *[self._trade_close] * 4, *r[5:]] for r in rows] if path.endswith("/v1/klines") else [[r[0], *["50" if r[2] == "100.50" else r[2]] * 4, *r[5:]] for r in rows]


def _settings(tmp_path: Path) -> LiveSettings:
    return LiveSettings(
        mode="paper",
        notional_equity_usdt=1000.0,
        ledger_path=str(tmp_path / "ledger.json"),
        order_journal_path=str(tmp_path / "journal.jsonl"),
        fills_dir=str(tmp_path / "fills"),
        tax_ledger_dir=str(tmp_path / "tax"),
        short_guard_path=str(tmp_path / "guard.json"),
    )


def _filters() -> dict[str, SymbolFilters]:
    return {
        SYMBOL: SymbolFilters(
            symbol=SYMBOL, tick_size=Decimal("0.01"), step_size=Decimal("0.001"), min_qty=Decimal("0.001"),
            min_notional=Decimal("1"), max_qty=Decimal("100000"), quantity_precision=3, price_precision=2,
        )
    }


def _capture_alerts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(
        runner_mod, "dispatch_alert",
        lambda settings, *, event, detail, decision_time, dedupe_key, now: events.append(event) or True,
    )
    return events


def _seed(tmp_path: Path, settings: LiveSettings) -> LedgerState:
    state = LedgerState(positions={SYMBOL: Decimal("-10")}, cash_usdt=Decimal("1000"))
    save_ledger(Path(settings.ledger_path), state)
    plan = plan_short_guards(
        {SYMBOL: Decimal("-10")}, {SYMBOL: Decimal("50")}, Decimal("1000"), _filters(),
        loss_fraction=Decimal("0.15"), decision_time=pd.Timestamp("2026-12-23T00:00:00Z"), armed_at={SYMBOL: ARMED},
    )
    save_short_guard_plan(Path(settings.short_guard_path), plan)
    return state


def _book(settings: LiveSettings, state: LedgerState, client: Any, journal: OrderJournal, *, delisted: tuple[str, ...] = ()) -> LedgerState:
    ledger_path = Path(settings.ledger_path)
    audit = _Audit()
    return book_short_guard_hits(
        settings, audit, journal=journal, ledger_state=state, ledger_path=ledger_path, market_client=client,
        delisted=delisted, run_id="20261223", now=UNTIL, notify=runner_mod._notify_event,
        commit=lambda current, attempt: runner_mod._commit_and_record(
            settings, ledger_path, current, journal, audit, fallback_attempt=attempt, equity=None, executed_decision_time=None,
        ),
    )


def _arm(settings: LiveSettings, final: LedgerState, marks: dict[str, Decimal], audit: _Audit | None = None) -> None:
    arm_short_guards(
        settings, audit or _Audit(), journal=OrderJournal(Path(settings.order_journal_path)), final_state=final, marks=marks,
        filters=_filters(), equity=Decimal("1000"), decision_time=pd.Timestamp("2026-12-24T00:00:00Z"), now=UNTIL,
    )


def test_no_trigger_cycle_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = _capture_alerts(monkeypatch)
    settings = _settings(tmp_path)
    state = _seed(tmp_path, settings)
    journal = OrderJournal(Path(settings.order_journal_path))
    result = _book(settings, state, _MarketClient({}, "66"), journal)
    assert result == state
    assert journal.fills_after(-1) == ()
    assert events == []


def test_trigger_books_once_across_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = _capture_alerts(monkeypatch)
    settings = _settings(tmp_path)
    state = _seed(tmp_path, settings)
    journal = OrderJournal(Path(settings.order_journal_path))
    client = _MarketClient({2: "70"}, "66")

    booked = _book(settings, state, client, journal)
    assert booked.positions.get(SYMBOL, Decimal(0)) == 0
    assert booked.cash_usdt is not None
    assert state.cash_usdt is not None
    assert booked.cash_usdt < state.cash_usdt
    short_fills = [f for f in journal.fills_after(-1) if f.kind == "short_guard"]
    assert len(short_fills) == 1
    assert short_fills[0].price == Decimal("66") * Decimal("1.005")
    assert events == ["short_guard_triggered"]

    retried = _book(settings, load_ledger(Path(settings.ledger_path)), client, OrderJournal(Path(settings.order_journal_path)))
    assert len([f for f in journal.fills_after(-1) if f.kind == "short_guard"]) == 1
    assert load_ledger(Path(settings.ledger_path)).positions.get(SYMBOL, Decimal(0)) == 0
    assert retried.positions.get(SYMBOL, Decimal(0)) == 0


def test_arming_covers_exactly_the_shorts(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    audit = _Audit()
    final = LedgerState(positions={SYMBOL: Decimal("-10"), "BBBUSDT": Decimal("4")}, cash_usdt=Decimal("1000"))
    _arm(settings, final, {SYMBOL: Decimal("50"), "BBBUSDT": Decimal("7")}, audit)
    plan = load_short_guard_plan(Path(settings.short_guard_path))
    assert plan is not None
    assert [(g.symbol, g.armed_at) for g in plan.guards] == [(SYMBOL, UNTIL)]
    assert audit.events == ["short_guard_armed"]


def test_arming_without_mark_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(DataIntegrityError, match="mark missing"):
        _arm(_settings(tmp_path), LedgerState(positions={SYMBOL: Decimal("-10")}, cash_usdt=Decimal("1000")), {})


def test_guard_is_armed_from_the_symbols_own_last_fill(tmp_path: Path) -> None:
    """A guard ignores minutes before its quantity was held, but another symbol's late fill never blinds it."""
    settings = _settings(tmp_path)
    journal = OrderJournal(Path(settings.order_journal_path))
    attempt = journal.begin_attempt(decision_time=UNTIL, run_id="r", mode="paper", pre_trade_equity=Decimal("1000"), sizing_anchor="t", decision_marks={}, started_at=UNTIL)
    for symbol, side, minute in ((SYMBOL, "SELL", 5), (SYMBOL, "SELL", 12), ("BBBUSDT", "BUY", 25)):
        journal.record_fill(
            kind="execution", attempt_seq=attempt.attempt_seq, symbol=symbol, side=side, quantity=Decimal("5"), price=Decimal("50"),
            fee_bps=2.0, liquidity="maker", reason="maker_fill", filled_at=UNTIL + pd.Timedelta(minutes=minute),
            client_order_id=f"{symbol}-{minute}", leg_index=0, cumulative_executed_qty=None, simulated=True,
        )
    _arm(settings, LedgerState(positions={SYMBOL: Decimal("-10"), "BBBUSDT": Decimal("5")}, cash_usdt=Decimal("1000")), {SYMBOL: Decimal("50")})
    plan = load_short_guard_plan(Path(settings.short_guard_path))
    assert plan is not None
    assert plan.guards[0].armed_at == UNTIL + pd.Timedelta(minutes=12)


def test_exit_is_never_stamped_before_the_position_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A trigger during another symbol's execution keeps the position history in time order."""
    _capture_alerts(monkeypatch)
    settings = _settings(tmp_path)
    last_change = ARMED + pd.Timedelta(minutes=30)
    seeded = _seed(tmp_path, settings)
    state = dataclasses.replace(seeded, position_history=(PositionSnapshot(effective_from=last_change, positions=dict(seeded.positions)),))
    result = _book(settings, state, _MarketClient({2: "70"}, "66"), OrderJournal(Path(settings.order_journal_path)))
    stamps = [snap.effective_from for snap in result.position_history]
    assert stamps == sorted(stamps)
    assert result.position_history[-1].positions == {}


def test_delisted_short_is_left_to_settlement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _capture_alerts(monkeypatch)
    settings = _settings(tmp_path)
    state = _seed(tmp_path, settings)
    assert _book(settings, state, _MarketClient({2: "70"}, "66"), OrderJournal(Path(settings.order_journal_path)), delisted=(SYMBOL,)) == state


def test_stale_plan_is_reported_not_applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan older than the last executed cycle describes another book: no exit is booked from it."""
    events = _capture_alerts(monkeypatch)
    settings = _settings(tmp_path)
    state = dataclasses.replace(_seed(tmp_path, settings), last_executed_decision_time=UNTIL)
    journal = OrderJournal(Path(settings.order_journal_path))
    assert _book(settings, state, _MarketClient({2: "70"}, "66"), journal) == state
    assert journal.fills_after(-1) == ()
    assert events == ["short_guard_plan_stale"]


SHORT = "BUSDT"


def _run_two_days(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike: pd.Timestamp | None, epochs: list[pd.Timestamp]) -> tuple[LiveSettings, list[str]]:
    """Two full PAPER cycles holding a BUSDT short; `spike` is the minute in which it squeezes."""
    alerts = _capture_alerts(monkeypatch)
    client = StubMarketClient()
    client.minute_prices = {} if spike is None else {(SHORT, spike): "900"}
    monkeypatch.setattr(runner_mod, "_market_client", lambda settings, decision_time: client)
    monkeypatch.setattr(runner_mod, "_order_client", lambda settings, decision_time: StubOrderClient())
    monkeypatch.setattr(runner_mod, "default_audit_log_path", lambda name, for_date=None: tmp_path / f"{name}.jsonl")

    def fill_all(_client: Any, intents: Any, *_args: Any, **_kwargs: Any) -> tuple[ExecutionOutcome, ...]:
        outcomes = tuple(
            ExecutionOutcome(symbol=i.symbol, filled_qty=i.quantity, unfilled_qty=Decimal(0), avg_fill_price=Decimal("100"), chases=0, status="FILLED")
            for i in intents
        )
        for intent in intents:
            _kwargs["journal"].record_fill(
                kind="execution", attempt_seq=_kwargs["attempt"].attempt_seq, symbol=intent.symbol, side=intent.side,
                quantity=intent.quantity, price=Decimal("100"), fee_bps=5.0, liquidity="taker", reason="timeout_taker",
                filled_at=cycle_now[0], client_order_id=f"t-{cycle_now[0]:%d}-{intent.symbol}", leg_index=intent.leg_index,
                cumulative_executed_qty=None, simulated=True,
            )
        return outcomes

    cycle_now = [NOW]
    monkeypatch.setattr(runner_mod, "execute_intents", fill_all)
    index = pd.DatetimeIndex(epochs)
    monkeypatch.setattr(runner_mod, "_load_paper_funding", lambda symbols: {s: pd.Series(0.01, index=index) for s in symbols})
    monkeypatch.setattr(runner_mod, "_load_paper_trade_closes", lambda symbols: {s: pd.Series(100.0, index=index) for s in symbols})
    days = [DECISION_TIME, DECISION_TIME + pd.Timedelta(days=1)]
    weights_path = tmp_path / "target_weights.parquet"
    pd.DataFrame({SHORT: [-0.02, -0.02]}, index=pd.DatetimeIndex(days)).to_parquet(weights_path, index=True)
    _seed_close_artifact(weights_path, close=100.5)
    settings = LiveSettings(
        mode="paper", notional_equity_usdt=2000.0, ledger_path=str(tmp_path / "ledger.json"),
        order_journal_path=str(tmp_path / "journal.jsonl"), fills_dir=str(tmp_path / "fills"), tax_ledger_dir=str(tmp_path / "tax"),
        execution_quality_dir=str(tmp_path / "eq"), portfolio_state_dir=str(tmp_path / "port"),
        microstructure_dir=str(tmp_path / "micro"), short_guard_path=str(tmp_path / "guard.json"),
    )
    for day in days:
        cycle_now[0] = day + pd.Timedelta(hours=2)
        report = runner_mod.run_shadow_cycle(settings, day, weights_path, now=cycle_now[0])
        assert report.status == "COMPLETE", report.reason
        assert load_short_guard_plan(Path(settings.short_guard_path)) is not None
    return settings, alerts


def _audit_rows(tmp_path: Path, event: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for path in tmp_path.glob("*.jsonl") if path.name != "journal.jsonl" for line in path.read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row.get("event") == event]


def test_cycle_books_exit_stops_funding_and_reconciles_cash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """First cycle runs without a plan; the squeeze is exited once, funding stops there, and cash still reconciles."""
    before, spike, after = (DECISION_TIME + pd.Timedelta(hours=h) for h in (8, 10, 16))
    settings, alerts = _run_two_days(tmp_path, monkeypatch, spike, [DECISION_TIME, before, after, DECISION_TIME + pd.Timedelta(hours=24)])

    fills = OrderJournal(Path(settings.order_journal_path)).fills_after(-1)
    exits = [f for f in fills if f.kind == "short_guard"]
    assert [(f.symbol, f.side) for f in exits] == [(SHORT, "BUY")]
    assert exits[0].price == Decimal("900") * Decimal("1.005")
    assert spike <= exits[0].filled_at < spike + pd.Timedelta(minutes=1)
    assert fills[-1].kind == "execution"  # the unchanged signal re-enters in the same cycle
    assert "short_guard_triggered" in alerts
    funding = [r for r in read_tax_ledger(tmp_path / "tax") if r.kind == "FUNDING_FEE"]
    assert [pd.Timestamp(r.event_time) for r in funding] == [before]
    reconciles = _audit_rows(tmp_path, "ledger_reconcile")
    assert reconciles
    assert all(row["ok"] for row in reconciles)


def test_cycle_without_squeeze_books_no_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings, alerts = _run_two_days(tmp_path, monkeypatch, None, [DECISION_TIME, DECISION_TIME + pd.Timedelta(hours=24)])
    assert {f.kind for f in OrderJournal(Path(settings.order_journal_path)).fills_after(-1)} == {"execution"}
    assert not [a for a in alerts if a.startswith("short_guard")]


def test_reentered_short_is_not_exited_by_a_booked_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cycle that crashed after exit and re-entry, before arming anew, must not exit the new short on retry."""
    _capture_alerts(monkeypatch)
    settings = _settings(tmp_path)
    journal = OrderJournal(Path(settings.order_journal_path))
    client = _MarketClient({2: "70"}, "66")
    exited = _book(settings, _seed(tmp_path, settings), client, journal)
    reentered = dataclasses.replace(exited, positions={SYMBOL: Decimal("-7")})
    assert _book(settings, reentered, client, journal).positions == {SYMBOL: Decimal("-7")}
    assert len(journal.fills_after(-1)) == 1


def test_mark_bars_are_paged_over_a_long_outage() -> None:
    client = StubMarketClient()
    start = pd.Timestamp("2026-08-24T00:00:00Z")
    bars = fetch_mark_bars(client, SHORT, start=start, end=start + pd.Timedelta(days=2))
    assert len(bars) == 2 * 1440 + 1
    assert bars["open_time"].is_monotonic_increasing
    assert bars["open_time"].is_unique


def test_non_advancing_page_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.live.short_guard_cycle.KLINE_PAGE_LIMIT", 1)
    client = StubMarketClient()
    start = pd.Timestamp("2026-08-24T00:00:00Z")
    first = client.request("GET", "/fapi/v1/klines", {"symbol": SHORT, "startTime": int(start.timestamp() * 1000), "endTime": int(start.timestamp() * 1000), "limit": 1})
    monkeypatch.setattr(client, "request", lambda *_args, **_kwargs: first)
    with pytest.raises(DataIntegrityError, match="does not advance"):
        fetch_mark_bars(client, SHORT, start=start, end=start + pd.Timedelta(hours=1))


def test_bar_endpoint_schema_error_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = StubMarketClient()
    monkeypatch.setattr(client, "request", lambda *_args, **_kwargs: {"code": -1})
    with pytest.raises(DataIntegrityError, match="schema"):
        fetch_mark_bars(client, SHORT, start=ARMED, end=UNTIL)


@pytest.mark.parametrize(("field", "value"), [("short_guard_loss_fraction", 0.0), ("short_guard_loss_fraction", 1.0), ("short_guard_slippage_bps", -1.0), ("short_guard_slippage_bps", float("nan"))])
def test_invalid_guard_settings_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        LiveSettings(mode="paper", **{field: value})


def test_seeded_watermark_starts_at_entry_and_is_kept() -> None:
    entry = pd.Timestamp("2026-12-23T23:10:00Z")
    held = {SYMBOL: Decimal("-1")}
    state = LedgerState(positions=held, position_history=(PositionSnapshot(effective_from=entry, positions=held),))
    seeded = seed_funding_watermark(state, SYMBOL)
    assert seeded.funding_watermarks == {SYMBOL: entry}
    assert seed_funding_watermark(seeded, SYMBOL) is seeded
    assert seed_funding_watermark(state, "FLATUSDT") is state
