"""Short guard steps of the PAPER cycle: book exits touched since arming, then arm the new book."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.errors import DataIntegrityError
from src.live.audit import AuditLog
from src.live.filters import SymbolFilters
from src.live.ledger import LedgerState, save_ledger, seed_funding_watermark
from src.live.order_journal import JournalAttempt, OrderJournal
from src.live.settings import LiveSettings
from src.live.short_guard import (
    default_short_guard_path,
    find_guard_hits,
    klines_to_bars,
    load_short_guard_plan,
    plan_short_guards,
    save_short_guard_plan,
)

KLINE_PAGE_LIMIT = 1500
_MARK_KLINES_PATH = "/fapi/v1/markPriceKlines"
_TRADE_KLINES_PATH = "/fapi/v1/klines"


def _kline_page(client: Any, path: str, symbol: str, start_ms: int, end_ms: int, limit: int) -> list[list[Any]]:
    payload = client.request(
        "GET", path, {"symbol": symbol, "interval": "1m", "startTime": start_ms, "endTime": end_ms, "limit": limit}
    )
    if not isinstance(payload, list):
        raise DataIntegrityError(f"{path} returned an unexpected schema")
    return payload


def fetch_mark_bars(client: Any, symbol: str, *, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """All 1m mark-price bars opened in ``[start, end]``, paged.

    Raises:
        DataIntegrityError: schema mismatch, or a full page that does not advance the cursor.
    """
    rows: list[list[Any]] = []
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    while cursor <= end_ms:
        page = _kline_page(client, _MARK_KLINES_PATH, symbol, cursor, end_ms, KLINE_PAGE_LIMIT)
        rows.extend(page)
        if len(page) < KLINE_PAGE_LIMIT:
            break
        following = int(page[-1][6]) + 1
        if following <= cursor:
            raise DataIntegrityError(f"mark bar paging does not advance for {symbol} at {cursor}")
        cursor = following
    return klines_to_bars(rows)


def _fetch_trade_bar(client: Any, symbol: str, triggered_at: pd.Timestamp) -> pd.DataFrame:
    open_ms = int(triggered_at.floor("min").timestamp() * 1000)
    return klines_to_bars(_kline_page(client, _TRADE_KLINES_PATH, symbol, open_ms, open_ms, 1))


def book_short_guard_hits(
    settings: LiveSettings,
    audit: AuditLog,
    *,
    journal: OrderJournal,
    ledger_state: LedgerState,
    ledger_path: Path,
    market_client: Any,
    delisted: Collection[str],
    run_id: str,
    now: pd.Timestamp,
    notify: Callable[..., None],
    commit: Callable[[LedgerState, JournalAttempt], LedgerState],
) -> LedgerState:
    """Book simulated exits for shorts whose guard was touched since arming.

    Runs before funding accrual so a closed short stops accruing at its exit, and commits one fill
    per batch because the position snapshot is stamped at the batch's latest fill. A plan older than
    the last executed cycle never describes the current book: it is reported, not applied. Delisted
    shorts are left to the delisting settlement, which books their whole loss.

    Raises:
        DataIntegrityError: corrupt plan or incomplete 1m bars for a held, listed short.
    """
    plan = load_short_guard_plan(settings.resolved_short_guard_path(default_short_guard_path))
    if plan is None:
        return ledger_state
    last_executed = ledger_state.last_executed_decision_time
    if last_executed is not None and plan.decision_time < last_executed:
        audit.record("short_guard_plan_stale", plan_decision_time=str(plan.decision_time), last_executed=str(last_executed))
        notify(
            settings, event="short_guard_plan_stale", detail=f"plan={plan.decision_time} last_executed={last_executed}",
            decision_time=plan.decision_time, now=now,
        )
        return ledger_state
    booked = {fill.client_order_id for fill in journal.fills_after(-1) if fill.kind == "short_guard"}
    guards = tuple(
        g for g in plan.guards
        if ledger_state.positions.get(g.symbol, Decimal(0)) < 0 and g.symbol not in delisted and g.guard_id not in booked
    )
    hits = find_guard_hits(
        replace(plan, guards=guards),
        {g.symbol: fetch_mark_bars(market_client, g.symbol, start=g.armed_at, end=now) for g in guards},
        lambda symbol, triggered_at: _fetch_trade_bar(market_client, symbol, triggered_at),
        until=now,
        slippage_bps=settings.short_guard_slippage_bps,
    )
    for hit in hits:
        guard = hit.guard
        quantity = min(guard.quantity, -ledger_state.positions[guard.symbol])
        seeded = seed_funding_watermark(ledger_state, guard.symbol)
        if seeded is not ledger_state:
            save_ledger(ledger_path, seeded)
            ledger_state = seeded
        # 다른 종목의 체결이 더 늦게 끝났을 수 있다: 포지션 이력은 시간순이어야 하므로 그 시각보다 앞서 기록하지 않는다.
        history = ledger_state.position_history
        filled_at = max(hit.triggered_at, history[-1].effective_from) if history else hit.triggered_at
        attempt = journal.begin_attempt(
            decision_time=plan.decision_time, run_id=run_id, mode=settings.mode.value, pre_trade_equity=plan.equity,
            sizing_anchor="short_guard", decision_marks={guard.symbol: guard.reference_price}, started_at=now,
        )
        journal.record_fill(
            kind="short_guard", attempt_seq=attempt.attempt_seq, symbol=guard.symbol, side="BUY", quantity=quantity,
            price=hit.fill_price, fee_bps=float(settings.taker_fee_bps), liquidity="taker", reason="short_guard",
            filled_at=filled_at, client_order_id=guard.guard_id, leg_index=0, cumulative_executed_qty=None, simulated=True,
        )
        ledger_state = commit(ledger_state, attempt)
        audit.record(
            "short_guard_triggered", guard_id=guard.guard_id, symbol=guard.symbol, quantity=str(quantity),
            trigger_price=str(guard.trigger_price), fill_price=str(hit.fill_price), triggered_at=hit.triggered_at.isoformat(),
        )
        notify(
            settings, event="short_guard_triggered",
            detail=f"symbol={guard.symbol} quantity={quantity} trigger={guard.trigger_price} fill={hit.fill_price} triggered_at={hit.triggered_at.isoformat()}",
            decision_time=plan.decision_time, now=now, discriminator=guard.guard_id,
        )
    return ledger_state


def arm_short_guards(
    settings: LiveSettings,
    audit: AuditLog,
    *,
    journal: OrderJournal,
    final_state: LedgerState,
    marks: Mapping[str, Decimal],
    filters: Mapping[str, SymbolFilters],
    equity: Decimal,
    decision_time: pd.Timestamp,
    now: pd.Timestamp,
) -> None:
    """Arm guards for the book held after this cycle (LIVE modes only report the shorts left unguarded).

    Each short is watched from its own last fill in this cycle, or from cycle start when it did not
    trade: passive fills arrive up to the end of the execution window, and a guard must neither fire
    on a quantity not held yet nor stay blind while other symbols are still filling.
    """
    shorts = {symbol: qty for symbol, qty in final_state.positions.items() if qty < 0}
    if not settings.mode.suppresses_mutations:
        audit.record("short_guard_unprotected", count=len(shorts))
        return
    armed_at = dict.fromkeys(shorts, now)
    for fill in journal.fills_after(-1):
        if fill.symbol in armed_at:
            armed_at[fill.symbol] = max(armed_at[fill.symbol], fill.filled_at)
    plan = plan_short_guards(
        shorts, marks, equity, filters,
        loss_fraction=Decimal(str(settings.short_guard_loss_fraction)), decision_time=decision_time, armed_at=armed_at,
    )
    save_short_guard_plan(settings.resolved_short_guard_path(default_short_guard_path), plan)
    audit.record("short_guard_armed", count=len(plan.guards))
