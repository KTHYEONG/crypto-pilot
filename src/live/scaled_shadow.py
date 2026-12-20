"""Offline capital-scaled paper ledgers replayed from the persisted sizing context."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import SecretStr

from src.common.durable_io import durable_replace
from src.common.errors import DataIntegrityError
from src.common.paths import DEPLOY_MHS_DIR, FUTURES_DATA_DIR, LIVE_CAPTURE_DIR, PUBLIC_ARCHIVE_DIR, VENUE_RULES_DIR
from src.live.deployed_weights import write_artifact_parquet
from src.live.errors import ArtifactSealError
from src.live.scaled_shadow_fill import (
    DEPTH_LEVELS,
    OrderFill,
    ScaledShadowConfig,
    config_from_settings,
    simulate_order,
)
from src.live.sizing_context import load_sizing_context, sizing_context_path
from src.market_data.binance.venue_rules import VenueRuleSnapshot, load_venue_rule_snapshot
from src.market_data.public_archive.store import iter_coverage_rows, partition_path
from src.market_data.storage.loaders import load_funding_rates
from src.strategy.sizing import UnitMoments, VenueLadder, account_growth_policy, build_venue_ladders, choose_exposure

if TYPE_CHECKING:
    from src.live.settings import LiveSettings

_logger = logging.getLogger(__name__)

_DECISION_START_HOUR: int = 23
_OUTPUT_DIR: str = "scaled_shadow"
_STATE_FILE: str = "state.json"
_DAILY_FILE: str = "daily.parquet"
_FILLS_FILE: str = "fills.parquet"
_TAPE_DATASET: str = "aggTrades"
_SCALED_FILL_COLUMNS: list[str] = [
    "decision_day",
    "symbol",
    "side",
    "qty",
    "anchor",
    "maker_qty",
    "taker_qty",
    "taker_vwap",
    "unfilled_qty",
    "reason",
]


@dataclass(frozen=True, slots=True)
class CapitalState:
    capital_usdt: float
    cash_usdt: float
    positions: Mapping[str, float] = field(default_factory=dict)
    last_day: pd.Timestamp | None = None
    halted: str | None = None


def _utc_day(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.normalize()


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _cash_part(qty: float, price: float) -> float:
    return 0.0 if qty == 0.0 else qty * price


def _close_map(frame: pd.DataFrame) -> dict[str, float]:
    return {str(s): float(c) for s, c in zip(frame["symbol"], frame["snapshot_close"], strict=True)}


def _funding_cash(
    positions: Mapping[str, float],
    funding: Mapping[str, pd.Series],
    prev_close: Mapping[str, float],
    *,
    prev_day: pd.Timestamp | None,
    day: pd.Timestamp,
) -> tuple[float, str | None]:
    if prev_day is None:
        return 0.0, None
    lo = prev_day + pd.Timedelta(hours=_DECISION_START_HOUR)
    hi = day + pd.Timedelta(hours=_DECISION_START_HOUR)
    flow = 0.0
    for symbol, quantity in positions.items():
        price = prev_close.get(symbol)
        if price is None or not math.isfinite(price):
            return 0.0, f"held symbol without previous close: {symbol}"
        series = funding.get(symbol)
        if series is None:
            continue
        rates = series[(series.index > lo) & (series.index <= hi)].to_numpy(dtype="float64")
        if not np.isfinite(rates).all():
            return 0.0, f"non-finite funding rate for held symbol: {symbol}"
        flow -= float(quantity * price * rates.sum())
    return flow, None


def _summary(
    *,
    day: pd.Timestamp,
    capital: float,
    halted: str | None,
    equity_pre: float = float("nan"),
    exposure: float = float("nan"),
    gross: float = 0.0,
    orders: int = 0,
    sent: float = 0.0,
    maker: float = 0.0,
    taker: float = 0.0,
    unfilled: float = 0.0,
    fee: float = 0.0,
    funding: float = 0.0,
    shortfall_bps: float = float("nan"),
    no_tape: int = 0,
    no_book: int = 0,
) -> dict[str, Any]:
    return {
        "decision_day": day,
        "capital_usdt": capital,
        "equity_pre": equity_pre,
        "exposure": exposure,
        "gross_target_notional": gross,
        "orders": orders,
        "sent_notional": sent,
        "maker_notional": maker,
        "taker_notional": taker,
        "unfilled_notional": unfilled,
        "fee_usdt": fee,
        "funding_usdt": funding,
        "shortfall_bps": shortfall_bps,
        "no_tape_orders": no_tape,
        "no_book_orders": no_book,
        "halted": halted,
    }


def _moments(ctx: pd.DataFrame) -> UnitMoments | None:
    mean = float(ctx["posterior_mean"].iloc[0])
    if not math.isfinite(mean):
        return None
    return UnitMoments(
        mean=mean, sigma=float(ctx["posterior_sigma"].iloc[0]), observations=int(ctx["unit_observations"].iloc[0])
    )


def step_capital(
    state: CapitalState,
    *,
    day: pd.Timestamp,
    ctx: pd.DataFrame,
    prev_ctx: pd.DataFrame | None,
    funding: Mapping[str, pd.Series],
    ladders: Sequence[VenueLadder],
    books: Mapping[str, pd.DataFrame],
    tapes: Mapping[str, pd.DataFrame | None],
    start: pd.Timestamp,
    cfg: ScaledShadowConfig,
) -> tuple[CapitalState, dict[str, Any], list[OrderFill]]:
    """Advance one capital by one decision day; returns the new state, daily summary and fills."""
    if state.halted is not None:
        return state, {}, []
    day = _utc_day(day)
    capital = state.capital_usdt
    prev_close = _close_map(prev_ctx) if prev_ctx is not None else {}
    flow, reason = _funding_cash(state.positions, funding, prev_close, prev_day=state.last_day, day=day)
    close = _close_map(ctx)
    if reason is None:
        missing = sorted(s for s in state.positions if not _finite(close.get(s)))
        if missing:
            reason = f"held symbol without snapshot close: {missing[0]}"
    if reason is not None:
        halted_state = replace(state, last_day=day, halted=reason)
        return halted_state, _summary(day=day, capital=capital, halted=reason), []

    cash = state.cash_usdt + flow
    positions = dict(state.positions)
    equity_pre = cash + sum(q * close[s] for s, q in positions.items())
    symbols = [str(s) for s in ctx["symbol"]]
    unit = ctx["unit_weight"].to_numpy(dtype="float64")
    adv = ctx["adv_usdt"].to_numpy(dtype="float64")
    sigma = ctx["daily_sigma"].to_numpy(dtype="float64")
    prices = ctx["snapshot_close"].to_numpy(dtype="float64")
    held_notional = np.array(
        [positions[s] * p if s in positions else 0.0 for s, p in zip(symbols, prices, strict=True)],
        dtype="float64",
    )
    policy = replace(
        account_growth_policy(impact_y=float(ctx["impact_y"].iloc[0])), mean_haircut=float(ctx["mean_haircut"].iloc[0])
    )
    exposure = choose_exposure(unit, equity_pre, held_notional, adv, sigma, ladders, policy, _moments(ctx))

    gross = 0.0
    orders: list[tuple[str, int, float, float]] = []
    for symbol, weight, price in zip(symbols, unit, prices, strict=True):
        if not _finite(price):
            continue
        target = exposure * equity_pre * weight / price if weight != 0.0 else 0.0
        gross += abs(target) * price
        held = positions.get(symbol, 0.0)
        if weight == 0.0 and held == 0.0:
            continue
        order = target - held
        if abs(order) * price < cfg.min_order_notional_usdt:
            continue
        orders.append((symbol, 1 if order > 0.0 else -1, abs(order), price))

    maker_fee = cfg.maker_fee_bps / 1e4
    taker_fee = cfg.taker_fee_bps / 1e4
    sent = maker = taker = unfilled = fee = shortfall_num = notional_den = 0.0
    fills: list[OrderFill] = []
    for symbol, side, qty, price in orders:
        fill = simulate_order(
            symbol=symbol,
            side=side,
            qty=qty,
            book=books.get(symbol),
            tape=tapes.get(symbol),
            start=start,
            cfg=cfg,
        )
        fills.append(fill)
        maker_cash = _cash_part(fill.maker_qty, fill.anchor)
        taker_cash = _cash_part(fill.taker_qty, fill.taker_vwap)
        fill_fee = maker_cash * maker_fee + taker_cash * taker_fee
        cash -= side * (maker_cash + taker_cash) + fill_fee
        filled = fill.maker_qty + fill.taker_qty
        if filled > 0.0:
            positions[symbol] = positions.get(symbol, 0.0) + side * filled
            if positions[symbol] == 0.0:
                del positions[symbol]
            shortfall_num += side * (maker_cash + taker_cash - filled * fill.anchor)
            notional_den += filled * fill.anchor
        sent += qty * price
        maker += maker_cash
        taker += taker_cash
        unfilled += fill.unfilled_qty * price
        fee += fill_fee

    shortfall_bps = shortfall_num / notional_den * 1e4 if notional_den > 0.0 else float("nan")
    summary = _summary(
        day=day,
        capital=capital,
        halted=None,
        equity_pre=equity_pre,
        exposure=float(exposure),
        gross=gross,
        orders=len(orders),
        sent=sent,
        maker=maker,
        taker=taker,
        unfilled=unfilled,
        fee=fee,
        funding=flow,
        shortfall_bps=shortfall_bps,
        no_tape=sum(1 for f in fills if f.reason == "taker_only_no_tape"),
        no_book=sum(1 for f in fills if f.reason == "no_book"),
    )
    new_state = CapitalState(capital, cash, positions, day, None)
    return new_state, summary, fills


def load_day_books(exec_depth_root: Path, day: pd.Timestamp, symbols: Collection[str]) -> dict[str, pd.DataFrame]:
    """Recorded depth rows of one decision day per symbol, sorted by ``received_at``."""
    wanted = sorted({str(s) for s in symbols})
    day_dir = Path(exec_depth_root) / _utc_day(day).strftime("%Y%m%d")
    parts = sorted(day_dir.glob("part_*.parquet")) if day_dir.is_dir() else []
    if not parts or not wanted:
        return {}
    levels = range(DEPTH_LEVELS)
    columns = ["received_at", "symbol"] + [
        f"{side}_{kind}_{k}" for side in ("bid", "ask") for kind in ("px", "qty") for k in levels
    ]
    frame = pd.concat(
        [pd.read_parquet(part, columns=columns, filters=[("symbol", "in", wanted)]) for part in parts],
        ignore_index=True,
    )
    frame = frame.sort_values("received_at", kind="stable")
    return {
        str(symbol): group.drop(columns="symbol").reset_index(drop=True)
        for symbol, group in frame.groupby("symbol", sort=False)
    }


def load_slice_tape(
    archive_root: Path,
    symbol: str,
    day: pd.Timestamp,
    cache: dict[tuple[str, str], pd.DataFrame | None] | None = None,
) -> pd.DataFrame | None:
    """Decision-window aggTrades of one symbol and day; None when the month slice is absent."""
    day = _utc_day(day)
    month = day.strftime("%Y%m")
    key = (symbol, month)
    if cache is not None and key in cache:
        month_frame = cache[key]
    else:
        path = partition_path(Path(archive_root), _TAPE_DATASET, symbol, month, kind="slice")
        month_frame = pd.read_parquet(path) if path.exists() else None
        if cache is not None:
            for stale in [k for k in cache if k[0] == symbol]:
                del cache[stale]
            cache[key] = month_frame
    if month_frame is None:
        return None
    lo = int((day + pd.Timedelta(hours=_DECISION_START_HOUR)).value // 1_000_000)
    hi = int((day + pd.Timedelta(days=1)).value // 1_000_000)
    times = month_frame["transact_time_ms"].to_numpy(dtype="int64")
    return month_frame.loc[(times >= lo) & (times < hi)].reset_index(drop=True)


def day_ready(
    day: pd.Timestamp,
    *,
    exec_depth_root: Path,
    archive_root: Path,
    today: pd.Timestamp,
    cfg: ScaledShadowConfig,
) -> bool:
    """Depth parts recorded for the day and either tape coverage logged or the grace period elapsed."""
    day = _utc_day(day)
    day_dir = Path(exec_depth_root) / day.strftime("%Y%m%d")
    if not (day_dir.is_dir() and any(day_dir.glob("part_*.parquet"))):
        return False
    if any(row.day == day.date() for row in iter_coverage_rows(Path(archive_root), _TAPE_DATASET)):
        return True
    return bool(_utc_day(today) - day >= pd.Timedelta(days=cfg.readiness_grace_days))


def _venue_rules(name: str, venue_rules_dir: Path, fallback_dir: Path) -> VenueRuleSnapshot:
    for root in (venue_rules_dir, fallback_dir):
        candidate = root / name
        if candidate.exists():
            return load_venue_rule_snapshot(candidate)
    raise DataIntegrityError(f"venue snapshot missing for scaled shadow: {name}")


def _load_funding(
    funding_root: Path,
    symbols: Collection[str],
    cache: dict[str, pd.Series | None],
) -> dict[str, pd.Series]:
    for symbol in symbols:
        if symbol not in cache:
            path = Path(funding_root) / f"{symbol}.parquet"
            cache[symbol] = load_funding_rates(path) if path.exists() else None
    return {symbol: series for symbol, series in cache.items() if series is not None and symbol in symbols}


def capital_output_root(run_root: Path, capital: float) -> Path:
    return Path(run_root) / _OUTPUT_DIR / f"cap_{int(capital)}"


def _state_payload(state: CapitalState) -> dict[str, Any]:
    return {
        "capital_usdt": state.capital_usdt,
        "cash_usdt": state.cash_usdt,
        "positions": dict(state.positions),
        "last_day": None if state.last_day is None else state.last_day.isoformat(),
        "halted": state.halted,
    }


def load_capital_state(root: Path, capital: float) -> CapitalState:
    path = Path(root) / _STATE_FILE
    if not path.exists():
        return CapitalState(capital_usdt=capital, cash_usdt=capital)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if float(raw["capital_usdt"]) != float(capital):
        raise DataIntegrityError(f"scaled shadow state capital mismatch: {path}")
    last = raw["last_day"]
    return CapitalState(
        capital_usdt=float(raw["capital_usdt"]),
        cash_usdt=float(raw["cash_usdt"]),
        positions={str(k): float(v) for k, v in raw["positions"].items()},
        last_day=None if last is None else pd.Timestamp(last),
        halted=raw["halted"],
    )


def _read_fills(root: Path, artifact_key: SecretStr | None) -> pd.DataFrame | None:
    from src.live.crypto import derive_key, read_sealed_parquet

    plain = Path(root) / _FILLS_FILE
    sealed = plain.with_name(f"{_FILLS_FILE}.enc")
    if sealed.exists():
        if artifact_key is None:
            raise ArtifactSealError(f"sealed scaled shadow fills require a key: {sealed}")
        return read_sealed_parquet(sealed, derive_key(artifact_key))
    return pd.read_parquet(plain) if plain.exists() else None


def _persist_day(
    root: Path,
    state: CapitalState,
    day: pd.Timestamp,
    summary: dict[str, Any],
    fills: Sequence[OrderFill],
    artifact_key: SecretStr | None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    daily_path = root / _DAILY_FILE
    prior_daily = pd.read_parquet(daily_path) if daily_path.exists() else pd.DataFrame()
    if not prior_daily.empty:
        prior_daily = prior_daily[pd.DatetimeIndex(prior_daily["decision_day"]) < day]
    daily = pd.concat([prior_daily, pd.DataFrame([summary])], ignore_index=True)

    def _write_daily(tmp: Path) -> None:
        daily.to_parquet(tmp, index=False)

    durable_replace(daily_path, _write_daily)

    new_fills = pd.DataFrame(
        [
            {
                "decision_day": day,
                "symbol": f.symbol,
                "side": f.side,
                "qty": f.qty,
                "anchor": f.anchor,
                "maker_qty": f.maker_qty,
                "taker_qty": f.taker_qty,
                "taker_vwap": f.taker_vwap,
                "unfilled_qty": f.unfilled_qty,
                "reason": f.reason,
            }
            for f in fills
        ],
        columns=_SCALED_FILL_COLUMNS,
    )
    prior_fills = _read_fills(root, artifact_key)
    if prior_fills is not None and not prior_fills.empty:
        prior_fills = prior_fills[pd.DatetimeIndex(prior_fills["decision_day"]) < day]
        combined = pd.concat([prior_fills, new_fills], ignore_index=True)
    else:
        combined = new_fills
    write_artifact_parquet(combined, root / _FILLS_FILE, artifact_key)
    payload = json.dumps(_state_payload(state), sort_keys=True)

    def _write_state(tmp: Path) -> None:
        tmp.write_text(payload, encoding="utf-8")

    durable_replace(root / _STATE_FILE, _write_state)


def run_scaled_shadow(
    *,
    run_root: Path,
    weights_path: Path,
    artifact_key: SecretStr | None,
    exec_depth_root: Path,
    archive_root: Path,
    cfg: ScaledShadowConfig,
    now: pd.Timestamp,
    max_days: int | None = None,
    funding_root: Path = FUTURES_DATA_DIR / "funding",
    venue_rules_dir: Path = VENUE_RULES_DIR,
    fallback_venue_dir: Path = DEPLOY_MHS_DIR,
) -> list[dict[str, Any]]:
    """Replay every ready context day for each configured capital; returns the summary rows written."""
    ctx = load_sizing_context(sizing_context_path(Path(weights_path)), artifact_key=artifact_key)
    if ctx.empty:
        return []
    ctx = ctx.assign(decision_day=ctx["decision_day"].dt.normalize())
    days = sorted(pd.DatetimeIndex(ctx["decision_day"]).unique())
    rules_cache: dict[str, VenueRuleSnapshot] = {}
    tape_cache: dict[tuple[str, str], pd.DataFrame | None] = {}
    funding_cache: dict[str, pd.Series | None] = {}
    written: list[dict[str, Any]] = []
    for capital in cfg.capitals_usdt:
        written.extend(
            _run_capital(
                capital=capital,
                root=capital_output_root(run_root, capital),
                ctx=ctx,
                days=days,
                artifact_key=artifact_key,
                exec_depth_root=exec_depth_root,
                archive_root=archive_root,
                cfg=cfg,
                now=now,
                max_days=max_days,
                funding_root=funding_root,
                venue_rules_dir=venue_rules_dir,
                fallback_venue_dir=fallback_venue_dir,
                rules_cache=rules_cache,
                tape_cache=tape_cache,
                funding_cache=funding_cache,
            )
        )
    return written


def _run_capital(
    *,
    capital: float,
    root: Path,
    ctx: pd.DataFrame,
    days: list[pd.Timestamp],
    artifact_key: SecretStr | None,
    exec_depth_root: Path,
    archive_root: Path,
    cfg: ScaledShadowConfig,
    now: pd.Timestamp,
    max_days: int | None,
    funding_root: Path,
    venue_rules_dir: Path,
    fallback_venue_dir: Path,
    rules_cache: dict[str, VenueRuleSnapshot],
    tape_cache: dict[tuple[str, str], pd.DataFrame | None],
    funding_cache: dict[str, pd.Series | None],
) -> list[dict[str, Any]]:
    state = load_capital_state(root, capital)
    rows: list[dict[str, Any]] = []
    pending = [d for d in days if state.last_day is None or d > state.last_day]
    for day in pending:
        if state.halted is not None or (max_days is not None and len(rows) >= max_days):
            break
        if not day_ready(day, exec_depth_root=exec_depth_root, archive_root=archive_root, today=now, cfg=cfg):
            break
        ctx_day = ctx.loc[pd.DatetimeIndex(ctx["decision_day"]) == day].reset_index(drop=True)
        prev_ctx = None
        if state.last_day is not None:
            prev_ctx = ctx.loc[pd.DatetimeIndex(ctx["decision_day"]) == state.last_day].reset_index(drop=True)
        symbols = [str(s) for s in ctx_day["symbol"]]
        venue = str(ctx_day["venue_snapshot"].iloc[0])
        if venue not in rules_cache:
            rules_cache[venue] = _venue_rules(venue, venue_rules_dir, fallback_venue_dir)
        ladders, _ = build_venue_ladders(symbols, rules_cache[venue])
        books = load_day_books(exec_depth_root, day, symbols)
        tapes = {s: load_slice_tape(archive_root, s, day, tape_cache) for s in symbols}
        funding = _load_funding(funding_root, set(symbols) | set(state.positions), funding_cache)
        state, summary, fills = step_capital(
            state,
            day=day,
            ctx=ctx_day,
            prev_ctx=prev_ctx,
            funding=funding,
            ladders=ladders,
            books=books,
            tapes=tapes,
            start=day + pd.Timedelta(hours=_DECISION_START_HOUR),
            cfg=cfg,
        )
        _persist_day(root, state, day, summary, fills, artifact_key)
        rows.append(summary)
    last = state.last_day.date().isoformat() if state.last_day is not None else "-"
    equity = rows[-1]["equity_pre"] if rows else float("nan")
    _logger.info(
        "[PORTFOLIO] scaled_shadow capital=%s days=%d last_day=%s equity=%s",
        int(capital),
        len(rows),
        last,
        f"{equity:.2f}" if math.isfinite(equity) else "-",
    )
    return rows


def run_configured_shadow(
    settings: LiveSettings,
    *,
    capitals: str | None,
    max_days: int | None,
) -> tuple[list[str], bool]:
    """Settings-driven entry for the CLI; returns one status line per capital and whether any is halted."""
    run_root = settings.run_root()
    if run_root is None or settings.weights_path is None:
        raise ValueError("scaled-shadow requires LIVE_RECORD_RUN_ID and LIVE_WEIGHTS_PATH")
    cfg = config_from_settings(settings)
    if capitals:
        cfg = replace(cfg, capitals_usdt=tuple(float(part) for part in capitals.split(",")))
    rows = run_scaled_shadow(
        run_root=run_root,
        weights_path=Path(settings.weights_path),
        artifact_key=settings.artifact_key,
        exec_depth_root=LIVE_CAPTURE_DIR / "exec_depth",
        archive_root=PUBLIC_ARCHIVE_DIR,
        cfg=cfg,
        now=pd.Timestamp.now(tz="UTC"),
        max_days=max_days,
    )
    lines: list[str] = []
    any_halted = False
    for capital in cfg.capitals_usdt:
        state = load_capital_state(capital_output_root(run_root, capital), capital)
        days = sum(1 for row in rows if float(row["capital_usdt"]) == capital)
        last = "-" if state.last_day is None else state.last_day.date().isoformat()
        any_halted = any_halted or state.halted is not None
        lines.append(f"scaled-shadow cap={int(capital)} days={days} last_day={last} halted={state.halted or '-'}")
    return lines, any_halted
