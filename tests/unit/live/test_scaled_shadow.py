"""Invariant guards for the offline capital-scaled paper ledgers."""

from __future__ import annotations

import argparse
import base64
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import SecretStr

from src.common.errors import DataIntegrityError
from src.live.scaled_shadow import (
    CapitalState,
    capital_output_root,
    load_capital_state,
    load_day_books,
    load_slice_tape,
    run_scaled_shadow,
    step_capital,
)
from src.live.scaled_shadow_fill import ScaledShadowConfig, simulate_order
from src.live.sizing_context import append_sizing_context, build_sizing_context_rows, sizing_context_path
from src.market_data.public_archive.store import CoverageRow, append_coverage
from src.strategy.sizing import UnitMoments, VenueLadder, account_growth_policy, choose_exposure

_DAY = pd.Timestamp("2026-08-25", tz="UTC")
_START = _DAY + pd.Timedelta(hours=23)
_KEY = SecretStr(base64.b64encode(b"0" * 32).decode("ascii"))
_NAN = float("nan")


def _cfg(**overrides: object) -> ScaledShadowConfig:
    kwargs: dict[str, object] = {
        "maker_fee_bps": 2.0,
        "taker_fee_bps": 4.0,
        "taker_cap_bps": 20.0,
        "max_cross_bps": 50.0,
    }
    kwargs.update(overrides)
    return ScaledShadowConfig(**kwargs)  # type: ignore[arg-type]


def _levels(levels: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return levels + [(_NAN, _NAN)] * (5 - len(levels))


def _book(rows: list[tuple[pd.Timestamp, list[tuple[float, float]], list[tuple[float, float]]]]) -> pd.DataFrame:
    records = []
    for stamp, bids, asks in rows:
        record: dict[str, object] = {"received_at": stamp}
        for k, (px, qty) in enumerate(_levels(bids)):
            record[f"bid_px_{k}"], record[f"bid_qty_{k}"] = px, qty
        for k, (px, qty) in enumerate(_levels(asks)):
            record[f"ask_px_{k}"], record[f"ask_qty_{k}"] = px, qty
        records.append(record)
    frame = pd.DataFrame(records)
    frame["received_at"] = pd.DatetimeIndex(frame["received_at"], tz="UTC")
    return frame


def _anchor_book(
    bid: float = 99.8,
    ask: float = 100.2,
    asks: list[tuple[float, float]] | None = None,
    bids: list[tuple[float, float]] | None = None,
) -> pd.DataFrame:
    return _book([(_START, bids or [(bid, 1.0)], asks or [(ask, 1.0)])])


def _tape(rows: list[tuple[float, float, float, bool]]) -> pd.DataFrame:
    """Rows of (offset_ms from anchor, price, quantity, is_buyer_maker)."""
    anchor_ms = int(_START.value // 1_000_000)
    return pd.DataFrame(
        {
            "transact_time_ms": np.array([anchor_ms + int(o) for o, *_ in rows], dtype="int64"),
            "price": [p for _, p, _, _ in rows],
            "quantity": [q for _, _, q, _ in rows],
            "is_buyer_maker": [m for *_, m in rows],
        }
    )


def _buy(qty: float, book: pd.DataFrame | None, tape: pd.DataFrame | None, cfg: ScaledShadowConfig | None = None):
    return simulate_order(symbol="A", side=1, qty=qty, book=book, tape=tape, start=_START, cfg=cfg or _cfg())


def test_fill_volume_limited() -> None:
    book = _anchor_book(asks=[(101.0, 4.0)])
    tape = _tape([(100.0, 99.5, 3.0, True)])
    fill = _buy(10.0, book, tape)
    assert fill.maker_qty == pytest.approx(3.0)
    assert fill.taker_qty == pytest.approx(0.0)
    assert fill.unfilled_qty == pytest.approx(7.0)
    assert fill.maker_qty + fill.taker_qty + fill.unfilled_qty == pytest.approx(10.0, rel=1e-9)


def test_fill_strict_through_only() -> None:
    book = _anchor_book()
    tape = _tape([(100.0, 100.0, 5.0, True), (100.0, 99.5, 5.0, False)])
    assert _buy(10.0, book, tape).maker_qty == 0.0


def test_fill_ignores_after_window() -> None:
    book = _anchor_book()
    tape = _tape([(_cfg().passive_s * 1000.0 + 1.0, 99.5, 100.0, True)])
    assert _buy(10.0, book, tape).maker_qty == 0.0


def test_fill_ack_delay() -> None:
    book = _anchor_book()
    tape = _tape([(10.0, 99.5, 100.0, True)])
    assert _buy(10.0, book, tape).maker_qty == 0.0


def test_taker_sweep_cap() -> None:
    book = _anchor_book(asks=[(100.2, 1.0), (100.4, 2.0), (101.0, 5.0)])
    fill = _buy(10.0, book, None)
    assert fill.reason == "taker_only_no_tape"
    assert fill.taker_qty == pytest.approx(3.0)
    assert fill.taker_vwap == pytest.approx((100.2 * 1.0 + 100.4 * 2.0) / 3.0, rel=1e-12)
    assert fill.unfilled_qty == pytest.approx(7.0)


def test_no_tape_immediate_taker() -> None:
    fill = _buy(0.5, _anchor_book(asks=[(100.2, 1.0)]), None)
    assert (fill.reason, fill.maker_qty, fill.taker_qty) == ("taker_only_no_tape", 0.0, pytest.approx(0.5))


def test_no_book() -> None:
    late = _book([(_START + pd.Timedelta(seconds=400), [(99.8, 1.0)], [(100.2, 1.0)])])
    fill = _buy(10.0, late, _tape([(100.0, 99.5, 3.0, True)]))
    assert fill.reason == "no_book"
    assert (fill.maker_qty, fill.taker_qty, fill.unfilled_qty) == (0.0, 0.0, 10.0)


def test_sell_mirror() -> None:
    buy = _buy(10.0, _anchor_book(asks=[(100.2, 1.0), (100.4, 2.0), (101.0, 5.0)]), _tape([(100.0, 99.5, 3.0, True)]))
    sell = simulate_order(
        symbol="A",
        side=-1,
        qty=10.0,
        book=_anchor_book(bids=[(99.8, 1.0), (99.61, 2.0), (99.0, 5.0)]),
        tape=_tape([(100.0, 100.5, 3.0, False)]),
        start=_START,
        cfg=_cfg(),
    )
    assert sell.maker_qty == pytest.approx(buy.maker_qty)
    assert sell.taker_qty == pytest.approx(buy.taker_qty)
    assert sell.unfilled_qty == pytest.approx(buy.unfilled_qty)
    assert sell.taker_vwap == pytest.approx((99.8 * 1.0 + 99.61 * 2.0) / 3.0, rel=1e-12)


def test_load_day_books_and_tape_window(tmp_path: Path) -> None:
    depth_dir = tmp_path / "exec_depth" / "20260825"
    depth_dir.mkdir(parents=True)
    frame = _anchor_book()
    frame["symbol"] = "A"
    frame.to_parquet(depth_dir / "part_0.parquet")
    books = load_day_books(tmp_path / "exec_depth", _DAY, ["A"])
    assert set(books) == {"A"}
    assert load_day_books(tmp_path / "exec_depth", _DAY, ["B"]) == {}

    month = tmp_path / "aggTrades_slice" / "A"
    month.mkdir(parents=True)
    tape = _tape([(0.0, 99.5, 1.0, True)])
    tape.assign(agg_trade_id=np.arange(1)).to_parquet(month / f"{_DAY.strftime('%Y%m')}.parquet")
    cache: dict = {}
    window = load_slice_tape(tmp_path, "A", _DAY, cache)
    assert window is not None
    assert len(window) == 1
    assert load_slice_tape(tmp_path, "B", _DAY, cache) is None


def _ladders(count: int) -> list[VenueLadder]:
    ladder = VenueLadder(np.array([0.0]), np.array([0.004]), np.array([0.0]), np.array([20.0]))
    return [ladder] * count


_MOMENTS = UnitMoments(0.01, 0.02, 30)


def _ctx(
    day: pd.Timestamp,
    symbols: list[str],
    *,
    unit: list[float],
    close: list[float],
    adv: float = 1e9,
    sigma: float = 0.02,
    moments: UnitMoments | None = _MOMENTS,
    haircut: float = 0.1,
    impact_y: float = 0.5,
) -> pd.DataFrame:
    count = len(symbols)
    return pd.DataFrame(
        {
            "decision_day": pd.DatetimeIndex([day] * count, tz="UTC"),
            "symbol": symbols,
            "unit_weight": unit,
            "adv_usdt": [adv] * count,
            "daily_sigma": [sigma] * count,
            "snapshot_close": close,
            "exposure": [1.0] * count,
            "equity_usdt": [1.0] * count,
            "posterior_mean": [moments.mean if moments else _NAN] * count,
            "posterior_sigma": [moments.sigma if moments else _NAN] * count,
            "unit_observations": [moments.observations if moments else 0] * count,
            "mean_haircut": [haircut] * count,
            "impact_y": [impact_y] * count,
            "venue_snapshot": ["v.json"] * count,
        }
    )


def _state(
    capital: float,
    cash: float | None = None,
    positions: dict[str, float] | None = None,
    last_day: pd.Timestamp | None = None,
) -> CapitalState:
    return CapitalState(
        capital_usdt=capital,
        cash_usdt=capital if cash is None else cash,
        positions=positions or {},
        last_day=last_day,
        halted=None,
    )


def _deep_books(price: float, symbols: list[str], day: pd.Timestamp) -> dict[str, pd.DataFrame]:
    start = day + pd.Timedelta(hours=23)
    row = [(start, [(price - 0.01, 1e9)], [(price + 0.01, 1e9)])]
    return {s: _book(row) for s in symbols}


def test_step_conservation() -> None:
    cfg = _cfg()
    symbols = ["A"]
    day1, day2 = _DAY, _DAY + pd.Timedelta(days=1)
    ctx1 = _ctx(day1, symbols, unit=[1.0], close=[10.0])
    ctx2 = _ctx(day2, symbols, unit=[1.0], close=[11.0])
    funding_time = day2 + pd.Timedelta(hours=12)
    funding = {"A": pd.Series([0.0002], index=pd.DatetimeIndex([funding_time]))}
    ladders = _ladders(1)
    state0 = _state(1e6)
    state1, sum1, fills1 = step_capital(
        state0,
        day=day1,
        ctx=ctx1,
        prev_ctx=None,
        funding={},
        ladders=ladders,
        books=_deep_books(10.0, symbols, day1),
        tapes={"A": None},
        start=day1 + pd.Timedelta(hours=23),
        cfg=cfg,
    )
    assert sum(f.maker_qty + f.taker_qty for f in fills1) > 0.0
    state2, sum2, _ = step_capital(
        state1,
        day=day2,
        ctx=ctx2,
        prev_ctx=ctx1,
        funding=funding,
        ladders=ladders,
        books=_deep_books(11.0, symbols, day2),
        tapes={"A": None},
        start=day2 + pd.Timedelta(hours=23),
        cfg=cfg,
    )
    held = state1.positions.get("A", 0.0)
    shortfall_cash = sum(
        f.anchor * 0.0
        + f.side * ((f.maker_qty + f.taker_qty) * 10.0 - (f.maker_qty * f.anchor + f.taker_qty * f.taker_vwap))
        for f in fills1
        if f.maker_qty + f.taker_qty > 0.0
    )
    expected_funding = -held * 10.0 * 0.0002
    assert sum2["funding_usdt"] == pytest.approx(expected_funding, abs=1e-6)
    equity_change = sum2["equity_pre"] - sum1["equity_pre"]
    expected = held * (11.0 - 10.0) + expected_funding - sum1["fee_usdt"] + shortfall_cash
    assert equity_change == pytest.approx(expected, abs=1e-6)
    assert state2.last_day == day2


def test_step_exposure_matches_live_policy() -> None:
    symbols = ["A", "B"]
    ctx = _ctx(_DAY, symbols, unit=[0.6, 0.4], close=[10.0, 20.0], haircut=0.15, impact_y=0.7)
    ladders = _ladders(2)
    state, summary, _ = step_capital(
        _state(1e6),
        day=_DAY,
        ctx=ctx,
        prev_ctx=None,
        funding={},
        ladders=ladders,
        books=_deep_books(10.0, ["A"], _DAY) | _deep_books(20.0, ["B"], _DAY),
        tapes={},
        start=_START,
        cfg=_cfg(),
    )
    policy = replace(account_growth_policy(impact_y=0.7), mean_haircut=0.15)
    expected = choose_exposure(
        np.array([0.6, 0.4]),
        1e6,
        np.zeros(2),
        np.array([1e9, 1e9]),
        np.array([0.02, 0.02]),
        ladders,
        policy,
        UnitMoments(0.01, 0.02, 30),
    )
    assert summary["exposure"] == pytest.approx(expected, rel=1e-12)


def test_step_larger_capital_lower_or_equal_exposure() -> None:
    symbols = ["A"]
    ctx = _ctx(_DAY, symbols, unit=[1.0], close=[10.0], adv=5e4)
    exposures = []
    for capital in (1e3, 1e6):
        _, summary, _ = step_capital(
            _state(capital),
            day=_DAY,
            ctx=ctx,
            prev_ctx=None,
            funding={},
            ladders=_ladders(1),
            books=_deep_books(10.0, symbols, _DAY),
            tapes={},
            start=_START,
            cfg=_cfg(),
        )
        exposures.append(summary["exposure"])
    assert exposures[1] <= exposures[0]


def test_step_halts_on_missing_close() -> None:
    ctx = _ctx(_DAY, ["A"], unit=[0.0], close=[_NAN])
    state = _state(1e6, cash=1e6 - 50.0, positions={"A": 5.0})
    halted, summary, fills = step_capital(
        state,
        day=_DAY,
        ctx=ctx,
        prev_ctx=None,
        funding={},
        ladders=_ladders(1),
        books={},
        tapes={},
        start=_START,
        cfg=_cfg(),
    )
    assert halted.halted == "held symbol without snapshot close: A"
    assert fills == []
    assert summary["halted"] == halted.halted
    again, empty, none = step_capital(
        halted,
        day=_DAY + pd.Timedelta(days=1),
        ctx=ctx,
        prev_ctx=None,
        funding={},
        ladders=_ladders(1),
        books={},
        tapes={},
        start=_START,
        cfg=_cfg(),
    )
    assert again is halted
    assert empty == {}
    assert none == []


def _ctx_frame(day: pd.Timestamp, symbols: list[str], key: SecretStr | None = None) -> pd.DataFrame:
    rows = build_sizing_context_rows(
        day=day,
        unit_weights=pd.DataFrame({s: [1.0] for s in symbols}, index=pd.DatetimeIndex([day], tz="UTC")),
        adv=pd.DataFrame({s: [1e9] for s in symbols}, index=pd.DatetimeIndex([day], tz="UTC")),
        daily_sigma=pd.DataFrame({s: [0.02] for s in symbols}, index=pd.DatetimeIndex([day], tz="UTC")),
        snapshot_close=pd.Series(dict.fromkeys(symbols, 10.0)),
        positions={},
        exposure=1.0,
        equity_usdt=1e6,
        moments=UnitMoments(0.01, 0.02, 30),
        mean_haircut=0.1,
        impact_y=0.5,
        venue_snapshot="v.json",
    )
    return rows


def _write_inputs(tmp_path: Path, days: list[pd.Timestamp], key: SecretStr | None = None) -> tuple[Path, Path, Path]:
    weights = tmp_path / "state" / "deployed_target_weights.parquet"
    weights.parent.mkdir(parents=True)
    for day in days:
        append_sizing_context(sizing_context_path(weights), _ctx_frame(day, ["A"]), artifact_key=key)
        depth = tmp_path / "exec_depth" / day.strftime("%Y%m%d")
        depth.mkdir(parents=True, exist_ok=True)
        frame = _book([(day + pd.Timedelta(hours=23), [(9.99, 1e9)], [(10.01, 1e9)])])
        frame["symbol"] = "A"
        frame.to_parquet(depth / "part_0.parquet")
    archive = tmp_path / "archive"
    archive.mkdir(exist_ok=True)
    return weights, tmp_path / "exec_depth", archive


def _stub_venue(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.live.scaled_shadow._venue_rules", lambda *a, **k: object())
    monkeypatch.setattr(
        "src.live.scaled_shadow.build_venue_ladders",
        lambda symbols, rules: (tuple(_ladders(len(symbols))), ()),
    )


def _run(
    tmp_path: Path,
    weights: Path,
    depth: Path,
    archive: Path,
    *,
    now: pd.Timestamp,
    key: SecretStr | None = None,
    max_days: int | None = None,
) -> list[dict]:
    cfg = _cfg(capitals_usdt=(1e6,))
    return run_scaled_shadow(
        run_root=tmp_path / "run",
        weights_path=weights,
        artifact_key=key,
        exec_depth_root=depth,
        archive_root=archive,
        cfg=cfg,
        now=now,
        max_days=max_days,
        funding_root=tmp_path / "funding",
        venue_rules_dir=tmp_path / "none",
        fallback_venue_dir=tmp_path / "none",
    )


def test_run_resume_no_duplicates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    days = [_DAY, _DAY + pd.Timedelta(days=1)]
    weights, depth, archive = _write_inputs(tmp_path, days)
    _stub_venue(monkeypatch)
    now = days[-1] + pd.Timedelta(days=4)
    _run(tmp_path, weights, depth, archive, now=now, max_days=1)
    root = capital_output_root(tmp_path / "run", 1e6)
    state_after_day1 = (root / "state.json").read_text(encoding="utf-8")
    _run(tmp_path, weights, depth, archive, now=now)
    (root / "state.json").write_text(state_after_day1, encoding="utf-8")
    _run(tmp_path, weights, depth, archive, now=now)
    daily = pd.read_parquet(root / "daily.parquet")
    assert sorted(pd.DatetimeIndex(daily["decision_day"]).date) == [d.date() for d in days]
    assert load_capital_state(root, 1e6).last_day == days[-1]


def test_run_stops_at_unready_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    days = [_DAY, _DAY + pd.Timedelta(days=1)]
    weights, depth, archive = _write_inputs(tmp_path, days)
    _stub_venue(monkeypatch)
    append_coverage(
        archive, CoverageRow("aggTrades", "A", _DAY.date(), "ok", None, 1, pd.Timestamp.now(tz="UTC"), None)
    )
    _run(tmp_path, weights, depth, archive, now=days[1] + pd.Timedelta(hours=1))
    root = capital_output_root(tmp_path / "run", 1e6)
    assert load_capital_state(root, 1e6).last_day == _DAY
    _run(tmp_path, weights, depth, archive, now=days[1] + pd.Timedelta(days=4))
    assert load_capital_state(root, 1e6).last_day == days[1]


def test_run_sealed_fills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    days = [_DAY, _DAY + pd.Timedelta(days=1)]
    weights, depth, archive = _write_inputs(tmp_path, days, key=_KEY)
    _stub_venue(monkeypatch)
    cfg = _cfg(capitals_usdt=(1e6,))
    for max_days in (1, None):
        run_scaled_shadow(
            run_root=tmp_path / "run",
            weights_path=weights,
            artifact_key=_KEY,
            exec_depth_root=depth,
            archive_root=archive,
            cfg=cfg,
            now=_DAY + pd.Timedelta(days=5),
            max_days=max_days,
            funding_root=tmp_path / "funding",
            venue_rules_dir=tmp_path / "none",
            fallback_venue_dir=tmp_path / "none",
        )
    root = capital_output_root(tmp_path / "run", 1e6)
    assert (root / "fills.parquet.enc").exists()
    assert not (root / "fills.parquet").exists()
    assert "symbol" not in pd.read_parquet(root / "daily.parquet").columns


def test_cli_requires_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.cli.commands.live import _run_scaled_shadow

    monkeypatch.delenv("LIVE_RECORD_RUN_ID", raising=False)
    with pytest.raises(SystemExit) as exc:
        _run_scaled_shadow(argparse.Namespace(capitals=None, max_days=None))
    assert exc.value.code == 2


def test_step_halts_on_funding_gaps() -> None:
    cfg = _cfg()
    ctx = _ctx(_DAY + pd.Timedelta(days=1), ["A"], unit=[0.0], close=[10.0])
    held = _state(1e6, cash=1e6, positions={"A": 5.0}, last_day=_DAY)
    no_prev, _, _ = step_capital(
        held,
        day=_DAY + pd.Timedelta(days=1),
        ctx=ctx,
        prev_ctx=None,
        funding={},
        ladders=_ladders(1),
        books={},
        tapes={},
        start=_START,
        cfg=cfg,
    )
    assert no_prev.halted == "held symbol without previous close: A"
    prev = _ctx(_DAY, ["A"], unit=[0.0], close=[10.0])
    stamp = _DAY + pd.Timedelta(days=1, hours=12)
    bad = {"A": pd.Series([float("nan")], index=pd.DatetimeIndex([stamp]))}
    gap, _, _ = step_capital(
        held,
        day=_DAY + pd.Timedelta(days=1),
        ctx=ctx,
        prev_ctx=prev,
        funding=bad,
        ladders=_ladders(1),
        books={},
        tapes={},
        start=_START,
        cfg=cfg,
    )
    assert gap.halted == "non-finite funding rate for held symbol: A"


def test_step_skips_untradable_and_flattens() -> None:
    cfg = _cfg()
    ctx = _ctx(_DAY, ["A", "B", "C"], unit=[0.3, 0.0, 1e-12], close=[_NAN, 10.0, 10.0], moments=None)
    _, summary, fills = step_capital(
        _state(1e6),
        day=_DAY,
        ctx=ctx,
        prev_ctx=None,
        funding={},
        ladders=_ladders(3),
        books={},
        tapes={},
        start=_START,
        cfg=cfg,
    )
    assert summary["orders"] == 0
    assert fills == []
    flat_ctx = _ctx(_DAY, ["A"], unit=[0.0], close=[10.0])
    flat, flat_summary, flat_fills = step_capital(
        _state(1e6, cash=1e6, positions={"A": 5.0}),
        day=_DAY,
        ctx=flat_ctx,
        prev_ctx=None,
        funding={},
        ladders=_ladders(1),
        books=_deep_books(10.0, ["A"], _DAY),
        tapes={"A": None},
        start=_START,
        cfg=cfg,
    )
    assert flat.positions == {}
    assert flat_summary["orders"] == 1
    assert flat_fills[0].taker_qty == pytest.approx(5.0)


def test_load_helpers_cover_empty_and_cached_paths(tmp_path: Path) -> None:
    from src.live.scaled_shadow import day_ready

    assert load_day_books(tmp_path, _DAY + pd.Timedelta(days=5), ["A"]) == {}
    month = tmp_path / "aggTrades_slice" / "A"
    month.mkdir(parents=True)
    _tape([(0.0, 99.5, 1.0, True)]).to_parquet(month / f"{_DAY.strftime('%Y%m')}.parquet")
    cache: dict = {}
    assert load_slice_tape(tmp_path, "A", _DAY, cache) is not None
    assert load_slice_tape(tmp_path, "A", _DAY, cache) is not None
    next_month = _DAY + pd.Timedelta(days=31)
    assert load_slice_tape(tmp_path, "A", next_month, cache) is None
    assert ("A", _DAY.strftime("%Y%m")) not in cache
    assert day_ready(_DAY, exec_depth_root=tmp_path, archive_root=tmp_path, today=_DAY, cfg=_cfg()) is False


def test_cli_run_reports_and_exits_on_halt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.cli.commands import live as live_cli
    from src.live.scaled_shadow import capital_output_root

    class _Settings:
        maker_fee_bps = 2.0
        taker_fee_bps = 4.0
        taker_slippage_bps = 1.0
        artifact_key = None
        weights_path = str(tmp_path / "w.parquet")

        def run_root(self) -> Path:
            return tmp_path / "run"

    monkeypatch.setattr("src.live.settings.LiveSettings", _Settings)
    monkeypatch.setattr("src.live.scaled_shadow.run_scaled_shadow", lambda **_: [])
    root = capital_output_root(tmp_path / "run", 1e6)
    root.mkdir(parents=True)
    (root / "state.json").write_text(
        '{"capital_usdt": 1000000.0, "cash_usdt": 1.0, "positions": {}, "last_day": "2026-08-25", "halted": "x"}',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        live_cli._run_scaled_shadow(argparse.Namespace(capitals="1000000", max_days=None))
    assert exc.value.code == 1


def test_driver_empty_context_and_missing_venue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.live.scaled_shadow import _venue_rules

    empty = _run(tmp_path, tmp_path / "deployed_target_weights.parquet", tmp_path, tmp_path, now=_DAY)
    assert empty == []
    with pytest.raises(DataIntegrityError):
        _venue_rules("absent.json", tmp_path, tmp_path)
    candidate = tmp_path / "present.json"
    candidate.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("src.live.scaled_shadow.load_venue_rule_snapshot", lambda path: ("loaded", path))
    assert _venue_rules("present.json", tmp_path, tmp_path) == ("loaded", candidate)


def test_state_capital_mismatch_and_sealed_fills_require_key(tmp_path: Path) -> None:
    from src.live.errors import ArtifactSealError
    from src.live.scaled_shadow import _read_fills

    root = capital_output_root(tmp_path, 5.0)
    root.mkdir(parents=True)
    (root / "state.json").write_text(
        '{"capital_usdt": 5.0, "cash_usdt": 5.0, "positions": {}, "last_day": null, "halted": null}',
        encoding="utf-8",
    )
    with pytest.raises(DataIntegrityError):
        load_capital_state(root, 7.0)
    pd.DataFrame({"x": [1]}).to_parquet(root / "fills.parquet.enc")
    with pytest.raises(ArtifactSealError):
        _read_fills(root, None)
