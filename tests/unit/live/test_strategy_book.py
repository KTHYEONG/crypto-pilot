"""Invariant guards for the live strategy book core."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.errors import DataIntegrityError
from src.core.instrument_settlements import EMPTY_SETTLEMENT_REGISTRY
from src.live.strategy_book import (
    LiveStrategyBook,
    build_live_strategy_book,
    crypto_census,
    extend_unit_history,
    live_ml_warmup_days,
    unit_proxy_returns,
)
from src.strategy.books import clip_names_preserving_gross
from src.strategy.targets import FLOW_MOM_TOP20, build_strategy_targets
from src.core.panel import load_base_panel
from src.core.params import LIVE_SIGNAL_WARMUP_DAYS
from src.strategy.store import strategy_values

_START = pd.Timestamp("2021-01-01", tz="UTC")
_SYMBOLS = tuple(f"SYM{i:02d}USDT" for i in range(10))


def _zero_funding(book) -> dict[str, pd.Series]:
    """모든 종목에 대해 관측된 0.0 펀딩(8h 격자)을 패널 전 구간에 걸쳐 만든다.

    proxy는 보유 종목의 펀딩이 관측되지 않은 창을 보류하므로, 가격 경로만 검증하는 테스트는
    '펀딩 없음'이 아니라 '관측된 0 펀딩'을 명시적으로 공급한다.
    """
    first = pd.Timestamp(book.snapshot_closes.index.min()).tz_convert("UTC").normalize() - pd.Timedelta(days=1)
    last = pd.Timestamp(book.panel_last_bar).tz_convert("UTC") + pd.Timedelta(days=3)
    idx = pd.date_range(first, last, freq="8h")
    return {str(sym): pd.Series(0.0, index=idx) for sym in book.unit_weights.columns}


def _write_panel(
    root: Path, symbols: tuple[str, ...], *, days: int = 130, seed: int = 7,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    n = days * 24
    grid = pd.date_range(_START, periods=n, freq="1h", tz="UTC")
    out = root / "ohlcv" / "1h"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ms = np.array([int(ts.value // 1_000_000) for ts in grid], dtype="int64")
    for j, sym in enumerate(symbols):
        rets = rng.normal(0, 0.005, size=n)
        close = 100.0 * (1.0 + 0.01 * j) * np.exp(np.cumsum(rets))
        qv = 100_000.0 + rng.uniform(0, 20_000.0, size=n)
        tbq = np.clip(qv * 0.5 * (1.0 + rng.normal(0, 0.02, size=n)), 0.0, None)
        pd.DataFrame(
            {"timestamp": ms, "close": close, "quote_vol": qv, "taker_buy_quote": tbq},
        ).to_parquet(out / f"{sym}.parquet")
    return _START, grid[-1] + pd.Timedelta(hours=1)


def _research_comparison(tmp_path: Path, symbols: tuple[str, ...]) -> None:
    start, end = _write_panel(tmp_path, symbols)
    book = build_live_strategy_book(tmp_path, symbols, panel_start=start, panel_end=end)
    end_inclusive = end - pd.Timedelta(hours=1)
    panel = load_base_panel(
        str(tmp_path / "ohlcv"), "1h", ("close", "quote_vol", "taker_buy_quote"),
        start, end_inclusive, partition="all", selection_mode="causal_history",
    )
    census = list(symbols)
    close_c = panel["close"][census]
    grid_1h = close_c.index
    completed = (grid_1h + pd.Timedelta(hours=1)).to_numpy(dtype="datetime64[ns]")
    avail = pd.DataFrame(
        np.tile(completed[:, None], (1, len(census))), index=grid_1h, columns=census,
    ).apply(lambda col: pd.to_datetime(col).dt.tz_localize("UTC"))
    daily_close = close_c.resample("1D").last().astype("float64")
    daily_qv = panel["quote_vol"][census].resample("1D").sum(min_count=1).astype("float64")
    candidate = build_strategy_targets(
        {"close": close_c, "quote_vol": panel["quote_vol"][census],
         "taker_buy_quote": panel["taker_buy_quote"][census]},
        avail, daily_close, daily_qv, tuple(census),
        market_close=close_c, strategy=FLOW_MOM_TOP20, blocked_decisions=None,
    )
    clipped = clip_names_preserving_gross(candidate.target_weights, strategy_values().name_clip)
    for day in book.unit_weights.index:
        entry = day + pd.Timedelta(days=1)
        pd.testing.assert_series_equal(
            book.unit_weights.loc[day], clipped.loc[entry], check_names=False,
        )


def _mini_book(panel_last_bar: pd.Timestamp | None = None) -> LiveStrategyBook:
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-03"], tz="UTC")
    cols = ["AAAUSDT", "BBBUSDT"]
    unit = pd.DataFrame(
        [[0.5, -0.5], [0.5, -0.5], [0.0, 0.0]], index=decisions, columns=cols, dtype="float64",
    )
    snap = pd.DataFrame(
        [[100.0, 100.0], [110.0, 100.0], [110.0, 100.0]],
        index=decisions, columns=cols, dtype="float64",
    )
    adv = pd.DataFrame(1e6, index=decisions, columns=cols, dtype="float64")
    sigma = pd.DataFrame(0.02, index=decisions, columns=cols, dtype="float64")
    return LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap,
        adv=adv, daily_sigma=sigma, valid_from=decisions[0],
        panel_last_bar=panel_last_bar or pd.Timestamp("2021-01-10", tz="UTC"),
    )


def test_census_excludes_non_crypto_underlyings() -> None:
    assert crypto_census(["BTCUSDT", "AAPLUSDT", "LUNAUSDT"], frozenset({"AAPLUSDT"})) == (
        "BTCUSDT", "LUNAUSDT",
    )


def test_book_matches_research_builder_on_same_window(tmp_path: Path) -> None:
    _research_comparison(tmp_path, _SYMBOLS)


def test_rows_before_warmup_are_dropped(tmp_path: Path) -> None:
    start, end = _write_panel(tmp_path, _SYMBOLS)
    book = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end)
    assert book.unit_weights.index.min() >= start.normalize() + pd.Timedelta(
        days=int(LIVE_SIGNAL_WARMUP_DAYS),
    )


def test_short_window_fails_closed(tmp_path: Path) -> None:
    start = _START
    end = start + pd.Timedelta(days=int(LIVE_SIGNAL_WARMUP_DAYS) - 1)
    with pytest.raises(DataIntegrityError):
        build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end)


def test_future_bars_after_snapshot_never_change_decision_row(tmp_path: Path) -> None:
    start, end = _write_panel(tmp_path, _SYMBOLS)
    book_a = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end)
    day = book_a.unit_weights.index[1]
    cutoff = day + pd.Timedelta(hours=23)
    for sym in _SYMBOLS:
        path = tmp_path / "ohlcv" / "1h" / f"{sym}.parquet"
        frame = pd.read_parquet(path)
        stamps = pd.to_datetime(pd.to_numeric(frame["timestamp"], errors="coerce"), unit="ms", utc=True)
        frame.loc[stamps > cutoff, "close"] = frame.loc[stamps > cutoff, "close"] * 2.0
        frame.to_parquet(path)
    book_b = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end)
    pd.testing.assert_series_equal(
        book_a.unit_weights.loc[day], book_b.unit_weights.loc[day], check_names=False,
    )


def test_panel_last_bar_stops_at_real_data_not_requested_end(tmp_path: Path) -> None:
    # 매일 결정 실행 시각(자정 전)에는 요청한 panel_end 가 항상 실제 수집분보다 앞서 있다
    # -- panel_last_bar 는 요청 경계가 아니라 실제 관측된 마지막 봉이어야 한다.
    start, real_end = _write_panel(tmp_path, _SYMBOLS)
    requested_end = real_end + pd.Timedelta(hours=2)
    book = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=requested_end)
    assert book.panel_last_bar == real_end - pd.Timedelta(hours=1)
    # 실제 수집분을 넘어서는 최신 결정일들은 예외 없이 조용히 건너뛴다.
    out = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)
    assert np.isfinite(out.to_numpy()).all()
    assert len(out) > 0
    assert out.index.max() <= book.panel_last_bar + pd.Timedelta(hours=1)


def test_census_column_restriction(tmp_path: Path) -> None:
    start, end = _write_panel(tmp_path, (*_SYMBOLS, "EXTRAUSDT"))
    book = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end)
    assert "EXTRAUSDT" not in book.unit_weights.columns


def test_unit_proxy_prices_entry_to_entry_with_lag_label() -> None:
    book = _mini_book()
    out = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)
    assert out.index[0] == pd.Timestamp("2021-01-03", tz="UTC")
    assert out.iloc[0] == pytest.approx(0.05)


def test_longs_pay_positive_funding() -> None:
    book = _mini_book()
    entry = pd.Timestamp("2021-01-02", tz="UTC")
    nxt = pd.Timestamp("2021-01-03", tz="UTC")
    # 0.0 정산행은 합계를 바꾸지 않으면서 윈도우 끝까지 관측됐음을 증거한다.
    cover_idx = pd.DatetimeIndex(
        [entry + pd.Timedelta(hours=h) for h in (1, 8, 16)], tz="UTC",
    )
    funding = {
        "AAAUSDT": pd.Series([0.001, 0.0, 0.0], index=cover_idx),
        "BBBUSDT": pd.Series([0.0, 0.0, 0.0], index=cover_idx),
    }
    base = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)
    paid = unit_proxy_returns(book, funding, cost_bps=0.0)
    assert (base.iloc[0] - paid.iloc[0]) == pytest.approx(0.0005)
    assert nxt in paid.index


def test_funding_settlement_cadence_is_summed_exactly() -> None:
    book = _mini_book()
    entry = pd.Timestamp("2021-01-02", tz="UTC")
    hourly_idx = pd.DatetimeIndex([entry + pd.Timedelta(hours=h) for h in range(1, 9)], tz="UTC")
    # 윈도우 끝(다음날 23:00)까지 관측됐음을 0.0 정산행으로 증거한다 -- 합계는 그대로다.
    eight_idx = hourly_idx.append(
        pd.DatetimeIndex([entry + pd.Timedelta(hours=h) for h in range(9, 23)], tz="UTC"),
    )
    one = pd.DatetimeIndex([entry + pd.Timedelta(hours=h) for h in (8, 16, 22)], tz="UTC")
    eight = {
        "AAAUSDT": pd.Series([0.0001] * 8 + [0.0] * 14, index=eight_idx),
        "BBBUSDT": pd.Series([0.0] * 22, index=eight_idx),
    }
    single = {
        "AAAUSDT": pd.Series([0.0008, 0.0, 0.0], index=one),
        "BBBUSDT": pd.Series([0.0, 0.0, 0.0], index=one),
    }
    assert unit_proxy_returns(book, eight, cost_bps=0.0).iloc[0] == pytest.approx(
        unit_proxy_returns(book, single, cost_bps=0.0).iloc[0],
    )


def test_turnover_cost_uses_weight_change() -> None:
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-03"], tz="UTC")
    cols = ["AAAUSDT", "BBBUSDT"]
    unit = pd.DataFrame(
        [[0.0, 0.0], [0.2, -0.2], [0.2, -0.2]], index=decisions, columns=cols, dtype="float64",
    )
    snap = pd.DataFrame(100.0, index=decisions, columns=cols, dtype="float64")
    book = LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap,
        adv=snap.copy(), daily_sigma=snap.copy(), valid_from=decisions[0],
        panel_last_bar=pd.Timestamp("2021-01-10", tz="UTC"),
    )
    out = unit_proxy_returns(book, _zero_funding(book), cost_bps=2.0)
    assert out.iloc[1] == pytest.approx(-0.00008)


def test_held_symbol_with_missing_snapshot_close_fails_closed() -> None:
    book = _mini_book()
    book.snapshot_closes.iloc[1, 0] = float("nan")
    with pytest.raises(DataIntegrityError):
        unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)


def test_forward_bar_past_panel_frontier_is_skipped_not_raised() -> None:
    # day=2021-01-02 는 closing snapshot bar(2021-01-03 22:00)가 아직 관측 안 된 미래이므로
    # 조용히 건너뛴다 -- 매일 자정 직전 실행되는 라이브 사이클의 정상 상황 회귀 가드.
    book = _mini_book(panel_last_bar=pd.Timestamp("2021-01-03 00:00", tz="UTC"))
    out = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)
    assert list(out.index) == [pd.Timestamp("2021-01-03", tz="UTC")]


def test_genuine_gap_within_observed_history_still_fails_closed() -> None:
    # panel_last_bar 는 넉넉한데도 특정 보유 심볼 값만 NaN이면 -- 미래가 아니라 진짜 결손
    # -- 여전히 fail-closed 해야 한다(수집 실패를 조용히 넘어가지 않는다).
    book = _mini_book()
    book.snapshot_closes.iloc[1, 0] = float("nan")
    with pytest.raises(DataIntegrityError):
        unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)


def test_history_extension_is_contiguous_and_append_only() -> None:
    boot_idx = pd.date_range("2021-06-01", "2021-06-30", freq="1D", tz="UTC")
    fwd_idx = pd.date_range("2021-07-01", "2021-07-10", freq="1D", tz="UTC")
    proxy_idx = pd.date_range("2021-07-05", "2021-07-12", freq="1D", tz="UTC")
    bootstrap = pd.Series(0.001, index=boot_idx, dtype="float64")
    forward = pd.Series(0.002, index=fwd_idx, dtype="float64")
    proxy = pd.Series(0.009, index=proxy_idx, dtype="float64")
    out = extend_unit_history(bootstrap, forward, proxy)
    assert (out.loc["2021-07-05":"2021-07-10"] == 0.002).all()
    assert out.loc["2021-07-11"] == pytest.approx(0.009)
    assert out.loc["2021-07-12"] == pytest.approx(0.009)
    assert (out.index[1:] - out.index[:-1] == pd.Timedelta(days=1)).all()


def test_history_gap_fails_closed() -> None:
    boot_idx = pd.date_range("2021-06-01", "2021-06-30", freq="1D", tz="UTC")
    proxy_idx = pd.date_range("2021-07-03", "2021-07-05", freq="1D", tz="UTC")
    bootstrap = pd.Series(0.001, index=boot_idx, dtype="float64")
    forward = pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
    proxy = pd.Series(0.001, index=proxy_idx, dtype="float64")
    with pytest.raises(DataIntegrityError):
        extend_unit_history(bootstrap, forward, proxy)


def test_build_rejects_empty_and_duplicate_census(tmp_path: Path) -> None:
    with pytest.raises(DataIntegrityError):
        build_live_strategy_book(tmp_path, (), panel_start=_START, panel_end=_START + pd.Timedelta(days=130))
    with pytest.raises(DataIntegrityError):
        build_live_strategy_book(
            tmp_path, ("AAAUSDT", "AAAUSDT"), panel_start=_START,
            panel_end=_START + pd.Timedelta(days=130),
        )
    with pytest.raises(DataIntegrityError):
        build_live_strategy_book(
            tmp_path, _SYMBOLS, panel_start=_START.tz_localize(None),
            panel_end=_START + pd.Timedelta(days=130),
        )
    with pytest.raises(DataIntegrityError):
        build_live_strategy_book(
            tmp_path, _SYMBOLS, panel_start=_START + pd.Timedelta(days=1),
            panel_end=_START,
        )


def test_census_symbol_without_bars_in_window_is_dropped(tmp_path: Path) -> None:
    # 창 이전에 상장폐지된 심볼은 창 안 봉이 없어 로스터·시장 대용치에 기여할 수 없다.
    start, end = _write_panel(tmp_path, _SYMBOLS)
    dead = tmp_path / "ohlcv" / "1h" / "DEADUSDT.parquet"
    pd.DataFrame({
        "timestamp": np.array([int((start - pd.Timedelta(days=400)).value // 1_000_000)], dtype="int64"),
        "close": [1.0], "quote_vol": [1.0], "taker_buy_quote": [0.5],
    }).to_parquet(dead)
    with_dead = build_live_strategy_book(tmp_path, (*_SYMBOLS, "DEADUSDT"), panel_start=start, panel_end=end)
    without = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end)
    assert "DEADUSDT" not in with_dead.unit_weights.columns
    pd.testing.assert_frame_equal(with_dead.unit_weights, without.unit_weights)


def test_census_with_no_bars_in_window_fails_closed(tmp_path: Path) -> None:
    start, end = _write_panel(tmp_path, _SYMBOLS)
    dead = tmp_path / "ohlcv" / "1h" / "DEADUSDT.parquet"
    pd.DataFrame({
        "timestamp": np.array([int((start - pd.Timedelta(days=400)).value // 1_000_000)], dtype="int64"),
        "close": [1.0], "quote_vol": [1.0], "taker_buy_quote": [0.5],
    }).to_parquet(dead)
    with pytest.raises(DataIntegrityError, match="no census symbol"):
        build_live_strategy_book(tmp_path, ("DEADUSDT",), panel_start=start, panel_end=end)


def test_build_fails_when_source_malformed(tmp_path: Path) -> None:
    start, end = _write_panel(tmp_path, _SYMBOLS)
    other = tmp_path / "other"
    _write_panel(other, _SYMBOLS)
    bad = other / "ohlcv" / "1h" / f"{_SYMBOLS[0]}.parquet"
    frame = pd.read_parquet(bad).drop(columns=["taker_buy_quote"])
    frame.to_parquet(bad)
    with pytest.raises(DataIntegrityError):
        build_live_strategy_book(other, _SYMBOLS, panel_start=start, panel_end=end)
    empty_root = tmp_path / "empty"
    (empty_root / "ohlcv" / "1h").mkdir(parents=True, exist_ok=True)
    with pytest.raises(DataIntegrityError):
        build_live_strategy_book(empty_root, _SYMBOLS, panel_start=start, panel_end=end)


def test_proxy_ignores_zero_weight_nans_and_empty_books() -> None:
    book = _mini_book()
    book.snapshot_closes.iloc[:, 1] = float("nan")
    book.unit_weights.iloc[:, 1] = 0.0
    book.unit_weights.iloc[1, 1] = 0.0
    out = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)
    assert np.isfinite(out.to_numpy()).all()
    empty_idx = pd.DatetimeIndex([], tz="UTC")
    empty = LiveStrategyBook(
        unit_weights=pd.DataFrame(columns=["AAAUSDT"], index=empty_idx, dtype="float64"),
        snapshot_closes=pd.DataFrame(columns=["AAAUSDT"], index=empty_idx, dtype="float64"),
        adv=pd.DataFrame(columns=["AAAUSDT"], index=empty_idx, dtype="float64"),
        daily_sigma=pd.DataFrame(columns=["AAAUSDT"], index=empty_idx, dtype="float64"),
        valid_from=_START, panel_last_bar=_START,
    )
    assert len(unit_proxy_returns(empty, {}, cost_bps=0.0)) == 0
    outside = {
        "AAAUSDT": pd.Series([0.01], index=pd.DatetimeIndex(["2021-02-01"], tz="UTC")),
    }
    assert np.isfinite(unit_proxy_returns(book, outside, cost_bps=0.0).to_numpy()).all()
    nan_funding = {
        "AAAUSDT": pd.Series(
            [float("nan")],
            index=pd.DatetimeIndex([pd.Timestamp("2021-01-02 01:00", tz="UTC")], tz="UTC"),
        ),
    }
    with pytest.raises(DataIntegrityError):
        unit_proxy_returns(book, nan_funding, cost_bps=0.0)


def test_assemble_account_inputs_shares_causal_adv_sigma(tmp_path: Path) -> None:
    from src.strategy.liquidity import causal_adv_sigma
    from src.engine.account_sources import assemble_account_inputs
    from src.strategy.targets import StrategyTargets
    from src.engine.strategy_backtest import StrategySourceContext
    from src.core.resources import resolve_mhs_memory_budget

    sym = "AAAUSDT"
    entries = pd.DatetimeIndex(["2021-02-01", "2021-02-02"], tz="UTC")
    weights = pd.DataFrame([[0.5], [-0.5]], index=entries, columns=[sym], dtype="float64")
    candidate = StrategyTargets(
        target_weights=weights, signal_available_at=entries, strategy=FLOW_MOM_TOP20,
    )
    daily_idx = pd.date_range("2021-01-01", "2021-02-02", freq="1D", tz="UTC")
    daily_close = pd.DataFrame(100.0, index=daily_idx, columns=[sym], dtype="float64")
    daily_qv = pd.DataFrame(2e6, index=daily_idx, columns=[sym], dtype="float64")
    grid = pd.date_range(entries[0], entries[-1] + pd.Timedelta(days=1), freq="3min", inclusive="left")
    marks_dir = tmp_path / "marks" / "3m"
    marks_dir.mkdir(parents=True, exist_ok=True)
    ms = np.array([int(ts.value // 1_000_000) for ts in grid], dtype="int64")
    pd.DataFrame(
        {"timestamp": ms, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
    ).to_parquet(marks_dir / f"{sym}.parquet")
    context = StrategySourceContext(
        census=(sym,), funding_by_symbol={}, funding_failures={},
        root=str(tmp_path / "marks"), budget=resolve_mhs_memory_budget(None),
        daily_close=daily_close, daily_quote_volume=daily_qv,
    )
    _, _, _, adv, sigma, anchors = assemble_account_inputs(candidate, context)
    expected_adv, expected_sigma = causal_adv_sigma(daily_qv, daily_close)
    decisions = entries - pd.Timedelta(days=1)
    expected_adv = expected_adv.reindex(decisions)
    expected_adv.index = entries
    expected_sigma = expected_sigma.reindex(decisions)
    expected_sigma.index = entries
    pd.testing.assert_frame_equal(adv, expected_adv)
    pd.testing.assert_frame_equal(sigma, expected_sigma)
    pd.testing.assert_index_equal(anchors, pd.DatetimeIndex(entries - pd.Timedelta(minutes=3)))


def test_history_validation_rejects_bad_inputs() -> None:
    good_idx = pd.date_range("2021-06-01", "2021-06-05", freq="1D", tz="UTC")
    good = pd.Series(0.001, index=good_idx, dtype="float64")
    with pytest.raises(DataIntegrityError):
        extend_unit_history(
            pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC")), good, good,
        )
    with pytest.raises(DataIntegrityError):
        extend_unit_history(
            pd.Series([0.1], index=pd.Index([0])), good, good,
        )
    with pytest.raises(DataIntegrityError):
        extend_unit_history(
            pd.Series([0.1], index=pd.DatetimeIndex(["2021-06-01"])), good, good,
        )
    with pytest.raises(DataIntegrityError):
        extend_unit_history(
            good,
            pd.Series([0.1, 0.2], index=pd.DatetimeIndex(
                ["2021-07-02", "2021-07-01"], tz="UTC",
            )),
            good,
        )
    bad_vals = good.copy()
    bad_vals.iloc[0] = float("nan")
    with pytest.raises(DataIntegrityError):
        extend_unit_history(bad_vals, good, good)


def _assemble_context(tmp_path: Path, sym: str, entries: pd.DatetimeIndex, releases: pd.DatetimeIndex, grid: pd.DatetimeIndex, funding_by_symbol: dict | None = None):
    from src.engine.account_sources import assemble_account_inputs
    from src.strategy.targets import StrategyTargets
    from src.engine.strategy_backtest import StrategySourceContext
    from src.core.resources import resolve_mhs_memory_budget
    import numpy as np

    weights = pd.DataFrame([[0.5]] * len(entries), index=entries, columns=[sym], dtype="float64")
    candidate = StrategyTargets(
        target_weights=weights, signal_available_at=releases, strategy=FLOW_MOM_TOP20,
    )
    marks_dir = tmp_path / "marks2" / "3m"
    marks_dir.mkdir(parents=True, exist_ok=True)
    ms = np.array([int(ts.value // 1_000_000) for ts in grid], dtype="int64")
    pd.DataFrame(
        {"timestamp": ms, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
    ).to_parquet(marks_dir / f"{sym}.parquet")
    daily_idx = pd.date_range(pd.Timestamp("2021-01-01", tz="UTC"), entries[-1] + pd.Timedelta(days=1), freq="1D", tz="UTC")
    daily_close = pd.DataFrame(100.0, index=daily_idx, columns=[sym], dtype="float64")
    daily_qv = pd.DataFrame(2e6, index=daily_idx, columns=[sym], dtype="float64")
    context = StrategySourceContext(
        census=(sym,), funding_by_symbol=dict(funding_by_symbol or {}), funding_failures={},
        root=str(tmp_path / "marks2"), budget=resolve_mhs_memory_budget(None),
        daily_close=daily_close, daily_quote_volume=daily_qv,
    )
    return assemble_account_inputs(candidate, context)


def test_assembled_anchors_follow_release_time(tmp_path: Path) -> None:
    sym = "AAAUSDT"
    entries = pd.DatetimeIndex(["2021-02-01", "2021-02-02"], tz="UTC")
    releases = pd.DatetimeIndex(entries - pd.Timedelta(hours=1))
    anchor_start = releases[0] - pd.Timedelta(minutes=3)
    grid = pd.date_range(anchor_start, entries[-1] + pd.Timedelta(days=1), freq="3min", inclusive="left")
    unit, marks, _, adv, _, anchors = _assemble_context(tmp_path, sym, entries, releases, grid)
    pd.testing.assert_index_equal(anchors, releases - pd.Timedelta(minutes=3))
    assert marks.close.index[0] == anchor_start
    assert len(anchors) == len(unit)


def test_assembled_funding_sampled_at_anchors(tmp_path: Path) -> None:
    sym = "AAAUSDT"
    entries = pd.DatetimeIndex(["2021-02-01", "2021-02-02"], tz="UTC")
    releases = pd.DatetimeIndex(entries - pd.Timedelta(hours=1))
    anchor_start = releases[0] - pd.Timedelta(minutes=3)
    grid = pd.date_range(anchor_start, entries[-1] + pd.Timedelta(days=1), freq="3min", inclusive="left")
    funding = pd.Series([0.001], index=pd.DatetimeIndex([entries[0]], tz="UTC"), dtype="float64")
    _, _, funding_cum, _, _, anchors = _assemble_context(
        tmp_path, sym, entries, releases, grid, funding_by_symbol={sym: funding},
    )
    assert anchors[0] == anchor_start
    assert funding_cum.loc[entries[0], sym] == 0.0
    assert funding_cum.loc[entries[1], sym] == 0.001


def test_assembled_shared_anchor_fails_closed(tmp_path: Path) -> None:
    import numpy as np

    from src.engine.account_sources import assemble_account_inputs
    from src.strategy.targets import StrategyTargets
    from src.engine.strategy_backtest import StrategySourceContext
    from src.core.resources import resolve_mhs_memory_budget

    sym = "AAAUSDT"
    entries = pd.DatetimeIndex(["2021-02-01", "2021-02-02"], tz="UTC")
    releases = pd.DatetimeIndex([entries[0] - pd.Timedelta(hours=1), entries[0] - pd.Timedelta(minutes=59)])
    weights = pd.DataFrame([[0.5], [0.5]], index=entries, columns=[sym], dtype="float64")
    candidate = StrategyTargets(
        target_weights=weights, signal_available_at=releases, strategy=FLOW_MOM_TOP20,
    )
    grid = pd.date_range(releases[0], entries[-1] + pd.Timedelta(days=1), freq="3min", inclusive="left")
    marks_dir = tmp_path / "marks3" / "3m"
    marks_dir.mkdir(parents=True, exist_ok=True)
    ms = np.array([int(ts.value // 1_000_000) for ts in grid], dtype="int64")
    pd.DataFrame(
        {"timestamp": ms, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
    ).to_parquet(marks_dir / f"{sym}.parquet")
    daily_idx = pd.date_range(pd.Timestamp("2021-01-01", tz="UTC"), entries[-1] + pd.Timedelta(days=1), freq="1D", tz="UTC")
    context = StrategySourceContext(
        census=(sym,), funding_by_symbol={}, funding_failures={},
        root=str(tmp_path / "marks3"), budget=resolve_mhs_memory_budget(None),
        daily_close=pd.DataFrame(100.0, index=daily_idx, columns=[sym], dtype="float64"),
        daily_quote_volume=pd.DataFrame(2e6, index=daily_idx, columns=[sym], dtype="float64"),
    )
    with pytest.raises(DataIntegrityError):
        assemble_account_inputs(candidate, context)


def test_assembled_release_before_first_grid_bar_fails_closed(tmp_path: Path) -> None:
    import numpy as np

    from src.engine.account_sources import assemble_account_inputs
    from src.strategy.targets import StrategyTargets
    from src.engine.strategy_backtest import StrategySourceContext
    from src.core.resources import resolve_mhs_memory_budget

    sym = "AAAUSDT"
    entries = pd.DatetimeIndex(["2021-02-01", "2021-02-02"], tz="UTC")
    releases = pd.DatetimeIndex(
        [pd.Timestamp("2021-02-01", tz="UTC"), pd.Timestamp("2021-01-15", tz="UTC")]
    )
    weights = pd.DataFrame([[0.5], [0.5]], index=entries, columns=[sym], dtype="float64")
    candidate = StrategyTargets(
        target_weights=weights, signal_available_at=releases, strategy=FLOW_MOM_TOP20,
    )
    grid = pd.date_range(releases[0].floor("3min"), entries[-1] + pd.Timedelta(days=1), freq="3min", inclusive="left")
    marks_dir = tmp_path / "marks4" / "3m"
    marks_dir.mkdir(parents=True, exist_ok=True)
    ms = np.array([int(ts.value // 1_000_000) for ts in grid], dtype="int64")
    pd.DataFrame(
        {"timestamp": ms, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
    ).to_parquet(marks_dir / f"{sym}.parquet")
    daily_idx = pd.date_range(pd.Timestamp("2021-01-01", tz="UTC"), entries[-1] + pd.Timedelta(days=1), freq="1D", tz="UTC")
    context = StrategySourceContext(
        census=(sym,), funding_by_symbol={}, funding_failures={},
        root=str(tmp_path / "marks4"), budget=resolve_mhs_memory_budget(None),
        daily_close=pd.DataFrame(100.0, index=daily_idx, columns=[sym], dtype="float64"),
        daily_quote_volume=pd.DataFrame(2e6, index=daily_idx, columns=[sym], dtype="float64"),
    )
    with pytest.raises(DataIntegrityError):
        assemble_account_inputs(candidate, context)


def _assemble_with_daily(
    tmp_path: Path, name: str, daily_close: pd.DataFrame, daily_qv: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.engine.account_sources import assemble_account_inputs
    from src.strategy.targets import StrategyTargets
    from src.engine.strategy_backtest import StrategySourceContext
    from src.core.resources import resolve_mhs_memory_budget

    sym = str(daily_close.columns[0])
    entries = pd.DatetimeIndex(["2021-02-01", "2021-02-02"], tz="UTC")
    weights = pd.DataFrame([[0.5], [-0.5]], index=entries, columns=[sym], dtype="float64")
    candidate = StrategyTargets(
        target_weights=weights, signal_available_at=entries, strategy=FLOW_MOM_TOP20,
    )
    grid = pd.date_range(entries[0], entries[-1] + pd.Timedelta(days=1), freq="3min", inclusive="left")
    marks_dir = tmp_path / name / "3m"
    marks_dir.mkdir(parents=True, exist_ok=True)
    ms = np.array([int(ts.value // 1_000_000) for ts in grid], dtype="int64")
    pd.DataFrame(
        {"timestamp": ms, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
    ).to_parquet(marks_dir / f"{sym}.parquet")
    context = StrategySourceContext(
        census=(sym,), funding_by_symbol={}, funding_failures={},
        root=str(tmp_path / name), budget=resolve_mhs_memory_budget(None),
        daily_close=daily_close, daily_quote_volume=daily_qv,
    )
    _, _, _, adv, sigma, _ = assemble_account_inputs(candidate, context)
    return adv, sigma


def test_replay_adv_uses_decision_day(tmp_path: Path) -> None:
    sym = "AAAUSDT"
    entry = pd.Timestamp("2021-02-02", tz="UTC")
    daily_idx = pd.date_range("2021-01-01", "2021-02-02", freq="1D", tz="UTC")
    base_qv = pd.DataFrame(2e6, index=daily_idx, columns=[sym], dtype="float64")
    jumped_qv = base_qv.copy()
    jumped_qv.loc[entry, sym] = 2e8
    daily_close = pd.DataFrame(100.0, index=daily_idx, columns=[sym], dtype="float64")
    adv_base, _ = _assemble_with_daily(tmp_path, "adv_base", daily_close, base_qv)
    adv_jump, _ = _assemble_with_daily(tmp_path, "adv_jump", daily_close, jumped_qv)
    assert adv_base.loc[entry, sym] == pytest.approx(adv_jump.loc[entry, sym])


def test_future_daily_bar_never_moves_replay_adv(tmp_path: Path) -> None:
    sym = "AAAUSDT"
    entry = pd.Timestamp("2021-02-02", tz="UTC")
    daily_idx = pd.date_range("2021-01-01", "2021-02-02", freq="1D", tz="UTC")
    close_a = pd.DataFrame(100.0, index=daily_idx, columns=[sym], dtype="float64")
    close_b = close_a.copy()
    close_b.loc[entry, sym] = 150.0
    daily_qv = pd.DataFrame(2e6, index=daily_idx, columns=[sym], dtype="float64")
    adv_a, sigma_a = _assemble_with_daily(tmp_path, "fut_a", close_a, daily_qv)
    adv_b, sigma_b = _assemble_with_daily(tmp_path, "fut_b", close_b, daily_qv)
    pd.testing.assert_series_equal(adv_a.loc[entry], adv_b.loc[entry], check_names=False)
    pd.testing.assert_series_equal(sigma_a.loc[entry], sigma_b.loc[entry], check_names=False)


def test_proxy_prices_snapshot_to_snapshot() -> None:
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-03"], tz="UTC")
    cols = ["AAAUSDT"]
    unit = pd.DataFrame([[1.0], [1.0], [1.0]], index=decisions, columns=cols, dtype="float64")
    snap = pd.DataFrame(
        [[100.0], [110.0], [110.0]], index=decisions, columns=cols, dtype="float64",
    )
    book = LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap,
        adv=pd.DataFrame(1e6, index=decisions, columns=cols, dtype="float64"),
        daily_sigma=pd.DataFrame(0.02, index=decisions, columns=cols, dtype="float64"),
        valid_from=decisions[0], panel_last_bar=pd.Timestamp("2021-01-10", tz="UTC"),
    )
    out = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)
    assert out.loc[pd.Timestamp("2021-01-03", tz="UTC")] == pytest.approx(0.10)


def test_proxy_funding_window_is_snapshot_to_snapshot() -> None:
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-03"], tz="UTC")
    cols = ["AAAUSDT"]
    unit = pd.DataFrame([[1.0], [1.0], [1.0]], index=decisions, columns=cols, dtype="float64")
    snap = pd.DataFrame(100.0, index=decisions, columns=cols, dtype="float64")
    adv = pd.DataFrame(1e6, index=decisions, columns=cols, dtype="float64")
    sigma = pd.DataFrame(0.02, index=decisions, columns=cols, dtype="float64")
    book = LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap, adv=adv, daily_sigma=sigma,
        valid_from=decisions[0], panel_last_bar=pd.Timestamp("2021-01-10", tz="UTC"),
    )
    day = decisions[0]
    nxt = decisions[1]
    funding = {
        "AAAUSDT": pd.Series(
            [0.01, 0.02, 0.03, 0.04],
            index=pd.DatetimeIndex(
                [day + pd.Timedelta(hours=23), nxt + pd.Timedelta(hours=8),
                 nxt + pd.Timedelta(hours=23), nxt + pd.Timedelta(days=1)],
                tz="UTC",
            ),
            dtype="float64",
        ),
    }
    out = unit_proxy_returns(book, funding, cost_bps=0.0)
    assert out.loc[day + pd.Timedelta(days=2)] == pytest.approx(-(0.02 + 0.03))


def test_unobserved_closing_snapshot_is_skipped() -> None:
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02"], tz="UTC")
    cols = ["AAAUSDT"]
    unit = pd.DataFrame([[1.0], [1.0]], index=decisions, columns=cols, dtype="float64")
    snap = pd.DataFrame([[100.0], [110.0]], index=decisions, columns=cols, dtype="float64")
    adv = pd.DataFrame(1e6, index=decisions, columns=cols, dtype="float64")
    sigma = pd.DataFrame(0.02, index=decisions, columns=cols, dtype="float64")
    book = LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap, adv=adv, daily_sigma=sigma,
        valid_from=decisions[0],
        panel_last_bar=pd.Timestamp("2021-01-02 12:00", tz="UTC"),
    )
    out = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)
    assert len(out) == 0


def test_proxy_matches_replay_anchor_to_anchor() -> None:
    from src.market_data.binance.venue_rules import VenueBracket, VenueRuleSnapshot, VenueSymbolRules

    from src.engine.account_ledger import AccountMarkPanels, replay_account
    from src.strategy.sizing import ExposurePolicy

    sym = "AAAUSDT"
    entries = pd.DatetimeIndex(["2021-01-03", "2021-01-04"], tz="UTC")
    releases = entries - pd.Timedelta(hours=1)
    grid = pd.date_range(releases[0], entries[-1] + pd.Timedelta(days=1), freq="3min", inclusive="left")
    closes = np.where(grid >= releases[1], 110.0, 100.0)
    marks = AccountMarkPanels(
        close=pd.DataFrame({sym: closes}, index=grid, dtype="float64"),
        high=pd.DataFrame({sym: closes}, index=grid, dtype="float64"),
        low=pd.DataFrame({sym: closes}, index=grid, dtype="float64"),
    )
    unit_weights = pd.DataFrame([[1.0], [1.0]], index=entries, columns=[sym], dtype="float64")
    funding_cum = pd.DataFrame(0.0, index=entries, columns=[sym], dtype="float64")
    adv = pd.DataFrame(1e12, index=entries, columns=[sym], dtype="float64")
    sigma = pd.DataFrame(0.02, index=entries, columns=[sym], dtype="float64")
    rules = VenueRuleSnapshot(
        captured_at=pd.Timestamp("2021-01-01", tz="UTC"),
        symbols={sym: VenueSymbolRules(
            symbol=sym, brackets=(VenueBracket(0.0, 1e12, 0.0, 0.0, 1000),),
            step_size=1e-9, min_notional=0.0,
        )},
    )
    policy = ExposurePolicy(
        kind="fixed", exposure_max=1.0, exposure_step=0.01, mean_haircut=0.0,
        prior_days=730.0, min_moment_days=30, shock_per_unit=0.0,
        margin_reserve=0.0, initial_margin_cap=10.0, impact_y=0.0,
    )
    result = replay_account(
        unit_weights, marks, funding_cum, adv, sigma, rules, policy,
        anchor_times=releases, capital=1e6, taker_fee_bps=0.0,
        apply_order_filters=False, execution="taker",
    )
    replay_ret = float(result.daily_equity.loc[entries[1]] / result.daily_equity.loc[entries[0]] - 1.0)
    decisions = pd.DatetimeIndex(["2021-01-02", "2021-01-03"], tz="UTC")
    book = LiveStrategyBook(
        unit_weights=pd.DataFrame([[1.0], [1.0]], index=decisions, columns=[sym], dtype="float64"),
        snapshot_closes=pd.DataFrame(
            [[100.0], [110.0]], index=decisions, columns=[sym], dtype="float64",
        ),
        adv=pd.DataFrame(1e6, index=decisions, columns=[sym], dtype="float64"),
        daily_sigma=pd.DataFrame(0.02, index=decisions, columns=[sym], dtype="float64"),
        valid_from=decisions[0], panel_last_bar=pd.Timestamp("2021-01-10", tz="UTC"),
    )
    proxy = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)
    assert proxy.loc[entries[1]] == pytest.approx(replay_ret, rel=1e-9)


def _block_census() -> tuple[str, ...]:
    """Two more symbols than the book breadth, so a withdrawn seat can be refilled."""
    from src.strategy.targets import FLOW_MOM_TOP20

    return tuple(f"BK{i:02d}USDT" for i in range(FLOW_MOM_TOP20.breadth + 2))


def _write_block_panel(root: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    return _write_panel(root, _block_census(), days=126, seed=21)


def test_blocked_build_withdraws_seat_and_reranks(tmp_path: Path) -> None:
    start, end = _write_block_panel(tmp_path)
    census = _block_census()
    plain = build_live_strategy_book(tmp_path, census, panel_start=start, panel_end=end)
    day = plain.unit_weights.index[2]
    weights_d = plain.unit_weights.loc[day]
    symbol_a = str(weights_d.abs().idxmax())
    assert float(weights_d[symbol_a]) != 0.0

    def _blocked(index: pd.DatetimeIndex, order: tuple[str, ...]) -> pd.DataFrame:
        frame = pd.DataFrame(False, index=index, columns=list(order), dtype="bool")
        frame.loc[day, symbol_a] = True
        return frame

    blocked = build_live_strategy_book(
        tmp_path, census, panel_start=start, panel_end=end, blocked_decisions=_blocked,
    )
    assert float(blocked.unit_weights.loc[day, symbol_a]) == 0.0
    plain_seats = {str(s) for s in weights_d.index if float(weights_d[s]) != 0.0}
    blocked_seats = {
        str(s) for s in blocked.unit_weights.columns if float(blocked.unit_weights.loc[day, s]) != 0.0
    }
    assert len(blocked_seats) == len(plain_seats)
    assert blocked_seats - plain_seats, "the next-ranked symbol must gain the withdrawn seat"
    earlier = plain.unit_weights.index[plain.unit_weights.index < day]
    pd.testing.assert_frame_equal(blocked.unit_weights.loc[earlier], plain.unit_weights.loc[earlier])
    later = plain.unit_weights.index[plain.unit_weights.index > day]
    pd.testing.assert_frame_equal(blocked.unit_weights.loc[later], plain.unit_weights.loc[later])


def test_all_false_blocked_build_matches_unblocked(tmp_path: Path) -> None:
    start, end = _write_block_panel(tmp_path)
    census = _block_census()
    plain = build_live_strategy_book(tmp_path, census, panel_start=start, panel_end=end)

    def _none_blocked(index: pd.DatetimeIndex, order: tuple[str, ...]) -> pd.DataFrame:
        return pd.DataFrame(False, index=index, columns=list(order), dtype="bool")

    same = build_live_strategy_book(
        tmp_path, census, panel_start=start, panel_end=end, blocked_decisions=_none_blocked,
    )
    pd.testing.assert_frame_equal(same.unit_weights, plain.unit_weights)
    pd.testing.assert_frame_equal(same.snapshot_closes, plain.snapshot_closes)


def _settlement_proxy_book() -> LiveStrategyBook:
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-03"], tz="UTC")
    cols = ["SSUSDT"]
    unit = pd.DataFrame([[1.0], [1.0], [0.0]], index=decisions, columns=cols, dtype="float64")
    snap = pd.DataFrame(
        [[100.0], [float("nan")], [float("nan")]], index=decisions, columns=cols, dtype="float64",
    )
    adv = pd.DataFrame(1e6, index=decisions, columns=cols, dtype="float64")
    sigma = pd.DataFrame(0.02, index=decisions, columns=cols, dtype="float64")
    return LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap, adv=adv, daily_sigma=sigma,
        valid_from=decisions[0], panel_last_bar=pd.Timestamp("2021-01-10", tz="UTC"),
    )


def test_proxy_prices_settlement_only_after_delivery() -> None:
    from decimal import Decimal

    from src.live.venue_listing import SettlementEvidence

    book = _settlement_proxy_book()
    delivery = pd.Timestamp("2021-01-02 12:00", tz="UTC")
    evidence = {
        "SSUSDT": SettlementEvidence(
            symbol="SSUSDT", delivery_time=delivery, price=Decimal("110"),
            flat_bars=5, source="flat_1h_klines",
        ),
    }
    funding = {
        "SSUSDT": pd.Series(
            [0.001, 0.05],
            index=pd.DatetimeIndex(
                [pd.Timestamp("2021-01-02 08:00", tz="UTC"), pd.Timestamp("2021-01-02 16:00", tz="UTC")],
                tz="UTC",
            ),
            dtype="float64",
        ),
    }
    out = unit_proxy_returns(book, funding, cost_bps=0.0, settlements=evidence)
    # settle/close_d - 1, minus only the pre-delivery funding leg.
    assert out.loc[pd.Timestamp("2021-01-03", tz="UTC")] == pytest.approx(0.10 - 0.001)
    with pytest.raises(DataIntegrityError):
        unit_proxy_returns(book, funding, cost_bps=0.0)


def test_proxy_finite_close_wins_over_settlement() -> None:
    from decimal import Decimal

    from src.live.venue_listing import SettlementEvidence

    book = _settlement_proxy_book()
    book.snapshot_closes.iloc[1, 0] = 105.0
    evidence = {
        "SSUSDT": SettlementEvidence(
            symbol="SSUSDT", delivery_time=pd.Timestamp("2021-01-02 12:00", tz="UTC"),
            price=Decimal("110"), flat_bars=5, source="flat_1h_klines",
        ),
    }
    out = unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0, settlements=evidence)
    assert out.loc[pd.Timestamp("2021-01-03", tz="UTC")] == pytest.approx(0.05)


def test_venue_gap_snapshot_close_is_never_substituted(tmp_path: Path) -> None:
    from src.live.strategy_book import classify_snapshot_gaps, snapshot_gap_blocked_decisions

    start, end = _write_panel(tmp_path, _SYMBOLS)
    victim = _SYMBOLS[0]
    path = tmp_path / "ohlcv" / "1h" / f"{victim}.parquet"
    frame = pd.read_parquet(path)
    stamps = pd.to_datetime(pd.to_numeric(frame["timestamp"], errors="coerce"), unit="ms", utc=True)
    gap_bar = pd.Timestamp("2021-05-05 22:00", tz="UTC")
    assert (stamps == gap_bar).sum() == 1
    frame = frame[stamps != gap_bar]
    frame.to_parquet(path)
    book = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end)
    gap_day = pd.Timestamp("2021-05-05", tz="UTC")
    assert gap_day in book.unit_weights.index
    # venue gap(뒤 봉이 있으니 영구 결손)이지 refresh 문제가 아니어야 한다.
    report = classify_snapshot_gaps(tmp_path, _SYMBOLS, snapshot_bar=gap_bar)
    assert report.refresh_incomplete == ()
    assert report.venue_gap == (victim,)
    blocked = snapshot_gap_blocked_decisions(
        tmp_path, book.unit_weights.index, tuple(book.unit_weights.columns), snapshot_hour=22,
    )
    assert bool(blocked.loc[gap_day, victim]) is True
    # 결손 봉의 스냅샷 종가는 NaN 그대로 -- LOCF/보간/다음 봉 대입이 전혀 없다.
    assert not np.isfinite(float(book.snapshot_closes.loc[gap_day, victim]))
    raw = pd.read_parquet(path)
    raw_stamps = pd.to_datetime(pd.to_numeric(raw["timestamp"], errors="coerce"), unit="ms", utc=True)
    assert (raw_stamps == gap_bar).sum() == 0
    for symbol in _SYMBOLS[1:]:
        assert np.isfinite(float(book.snapshot_closes.loc[gap_day, symbol]))


def test_unobserved_funding_defers_scoring() -> None:
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-03"], tz="UTC")
    cols = ["FUSDT"]
    unit = pd.DataFrame([[1.0], [1.0], [1.0]], index=decisions, columns=cols, dtype="float64")
    snap = pd.DataFrame(100.0, index=decisions, columns=cols, dtype="float64")
    book = LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap,
        adv=pd.DataFrame(1e6, index=decisions, columns=cols, dtype="float64"),
        daily_sigma=pd.DataFrame(0.02, index=decisions, columns=cols, dtype="float64"),
        valid_from=decisions[0], panel_last_bar=pd.Timestamp("2021-01-10", tz="UTC"),
    )
    # d+1 윈도우 끝(2021-01-02 23:00)보다 먼저 끝나는 낡은 펀딩 꼬리 -- 스냅샷은 전부 관측됐다.
    stale = {
        "FUSDT": pd.Series(
            [0.001, 0.001, 0.001],
            index=pd.DatetimeIndex(
                [pd.Timestamp("2021-01-01", tz="UTC") + pd.Timedelta(hours=h) for h in (0, 8, 16)],
                tz="UTC",
            ),
            dtype="float64",
        ),
    }
    out = unit_proxy_returns(book, stale, cost_bps=0.0)
    assert pd.Timestamp("2021-01-03", tz="UTC") not in out.index
    assert len(out) == 0


def test_held_symbol_without_any_funding_defers_scoring() -> None:
    """보유 종목의 펀딩 행이 전혀 없으면 펀딩 0으로 채점하지 않고 proxy를 보류한다."""
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-03"], tz="UTC")
    cols = ["AAAUSDT", "BBBUSDT"]
    unit = pd.DataFrame([[0.5, -0.5]] * 3, index=decisions, columns=cols, dtype="float64")
    snap = pd.DataFrame(100.0, index=decisions, columns=cols, dtype="float64")
    book = LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap,
        adv=pd.DataFrame(1e6, index=decisions, columns=cols, dtype="float64"),
        daily_sigma=pd.DataFrame(0.02, index=decisions, columns=cols, dtype="float64"),
        valid_from=decisions[0], panel_last_bar=pd.Timestamp("2021-01-10", tz="UTC"),
    )
    only_a = {"AAAUSDT": _zero_funding(book)["AAAUSDT"]}
    assert len(unit_proxy_returns(book, only_a, cost_bps=0.0)) == 0
    assert len(unit_proxy_returns(book, _zero_funding(book), cost_bps=0.0)) > 0


def test_observed_funding_scores_identically_to_legacy() -> None:
    decisions = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-03"], tz="UTC")
    cols = ["AAAUSDT", "BBBUSDT"]
    unit = pd.DataFrame(
        [[0.5, -0.5], [0.5, -0.5], [0.5, -0.5]], index=decisions, columns=cols, dtype="float64",
    )
    snap = pd.DataFrame(
        [[100.0, 100.0], [110.0, 100.0], [110.0, 100.0]],
        index=decisions, columns=cols, dtype="float64",
    )
    book = LiveStrategyBook(
        unit_weights=unit, snapshot_closes=snap,
        adv=pd.DataFrame(1e6, index=decisions, columns=cols, dtype="float64"),
        daily_sigma=pd.DataFrame(0.02, index=decisions, columns=cols, dtype="float64"),
        valid_from=decisions[0], panel_last_bar=pd.Timestamp("2021-01-10", tz="UTC"),
    )
    day0 = decisions[0]
    day1 = decisions[1]
    legs = pd.DatetimeIndex(
        [day0 + pd.Timedelta(days=1, hours=h) for h in (0, 8, 16)]
        + [day1 + pd.Timedelta(days=1, hours=h) for h in (0, 8, 16)],
        tz="UTC",
    )
    funding = {
        "AAAUSDT": pd.Series([0.001, 0.002, 0.0, 0.0, 0.0, 0.0], index=legs, dtype="float64"),
        "BBBUSDT": pd.Series([0.0] * 6, index=legs, dtype="float64"),
    }
    out = unit_proxy_returns(book, funding, cost_bps=0.0)
    # 레거시 의미 그대로 손계산한 핀값: 가격수익 - 펀딩지급 - turnover(0).
    assert out.loc[pd.Timestamp("2021-01-03", tz="UTC")] == pytest.approx(0.05 - 0.5 * 0.003)
    assert out.loc[pd.Timestamp("2021-01-04", tz="UTC")] == pytest.approx(0.0)


def test_classify_snapshot_gaps_unreadable_file_fails_closed(tmp_path: Path) -> None:
    import pandas as pd

    from src.live.strategy_book import classify_snapshot_gaps

    (tmp_path / "ohlcv" / "1h").mkdir(parents=True)
    (tmp_path / "ohlcv" / "1h" / "BROKENUSDT.parquet").write_bytes(b"not a parquet")
    with pytest.raises(DataIntegrityError):
        classify_snapshot_gaps(tmp_path, ["BROKENUSDT"], snapshot_bar=pd.Timestamp("2021-05-25 22:00", tz="UTC"))
    with pytest.raises(DataIntegrityError):
        classify_snapshot_gaps(tmp_path, ["MISSINGUSDT"], snapshot_bar=pd.Timestamp("2021-05-25 22:00", tz="UTC"))


def test_funding_coverage_empty_series_has_no_last_settlement() -> None:
    import pandas as pd

    from src.live.strategy_book import _funding_coverage_ms

    assert _funding_coverage_ms(None) == (None, 28800000)
    assert _funding_coverage_ms(pd.Series([], dtype="float64")) == (None, 28800000)
    bad = pd.Series([0.0001], index=["not-a-date"])
    assert _funding_coverage_ms(bad) == (None, 28800000)


def test_coverage_matches_per_stamp_reference() -> None:
    import pandas as pd

    from src.live.strategy_book import _funding_coverage_ms
    from src.market_data.services.futures_collection import infer_funding_interval_ms

    h = 3600000
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    stamps = [0, 8 * h, 16 * h, 4 * h, 16 * h, 24 * h, 28 * h, 36 * h, 40 * h]
    utc_index = pd.DatetimeIndex(pd.to_datetime(stamps, unit="ms", utc=True))
    series_inputs = [
        pd.Series(0.001, index=utc_index[::-1]),
        pd.Series(0.001, index=utc_index.tz_convert("Asia/Seoul")),
        pd.Series(0.001, index=utc_index.tz_localize(None)),
        pd.Series(0.001, index=utc_index.strftime("%Y-%m-%dT%H:%M:%S").tolist()),
        pd.Series(0.001, index=[*utc_index.strftime("%Y-%m-%d %H:%M:%S")[:4], "not-a-date", "2021-13-45"]),
        pd.Series(0.001, index=utc_index.as_unit("s")),
        pd.Series(0.001, index=utc_index.as_unit("ms")),
    ]
    for series in series_inputs:
        valid = pd.DatetimeIndex(pd.to_datetime(series.index, utc=True, errors="coerce"))
        valid = valid[~valid.isna()]
        millis = [int((stamp - epoch) // pd.Timedelta("1ms")) for stamp in valid]
        expected = (max(millis), infer_funding_interval_ms(millis))
        result = _funding_coverage_ms(series)
        assert result == expected
        assert type(result[0]) is int
        assert type(result[1]) is int


def test_coverage_literal_intervals_and_millisecond_last_settlement() -> None:
    import pandas as pd

    from src.live.strategy_book import _funding_coverage_ms

    h = 3600000
    four_h = pd.Series(0.001, index=pd.DatetimeIndex(pd.to_datetime([0, 4 * h, 8 * h, 16 * h], unit="ms", utc=True)))
    assert _funding_coverage_ms(four_h) == (16 * h, 4 * h)
    eight_h = pd.Series(0.001, index=pd.DatetimeIndex(pd.to_datetime([k * 8 * h for k in range(8)], unit="ms", utc=True)))
    assert _funding_coverage_ms(eight_h) == (56 * h, 8 * h)
    millis = pd.Series(0.001, index=pd.DatetimeIndex(pd.to_datetime([-16 * h, -8 * h, 0, 28_800_123], unit="ms", utc=True)))
    result = _funding_coverage_ms(millis)
    assert result == (28_800_123, 8 * h)
    assert type(result[0]) is int



_ML_SYMBOLS = tuple(f"SYM{i:02d}USDT" for i in range(30))
_ML_CENSUS = list(_ML_SYMBOLS)
_ML_DAYS = 200
_ML_ANCHOR = _START + pd.Timedelta(days=120)


def _tiny_ml_values(anchor: pd.Timestamp, halflife_days: float = 2.0):
    import dataclasses

    from src.strategy.store import EXAMPLE_STORE_ROOT, ml_tilt_values

    base = ml_tilt_values(EXAMPLE_STORE_ROOT)
    assert base is not None
    return dataclasses.replace(
        base, tilt=0.25, horizon_days=1, label_clip=3.0, vol_floor_quantile=0.1,
        smooth_halflife_days=halflife_days, retrain_days=1000, purge_days=1, schedule_anchor=anchor,
        num_leaves=3, min_child_samples=5, learning_rate=0.1, n_trees=5, subsample=1.0, colsample_bytree=1.0,
        reg_lambda=0.0, seed=3, min_train_rows=20,
    )


def _research_inputs(root: Path, end: pd.Timestamp):
    from src.core.panel import load_base_panel

    panel = load_base_panel(
        str(root / "ohlcv"), "1h", ("close", "quote_vol", "taker_buy_quote"), _START,
        end - pd.Timedelta(hours=1), partition="all", selection_mode="causal_history",
    )
    close = panel["close"][_ML_CENSUS].astype("float64")
    quote = panel["quote_vol"][_ML_CENSUS].astype("float64")
    taker = panel["taker_buy_quote"][_ML_CENSUS].astype("float64")
    completed = (close.index + pd.Timedelta(hours=1)).to_numpy(dtype="datetime64[ns]")
    available = pd.DataFrame(
        np.tile(completed[:, None], (1, len(_ML_CENSUS))), index=close.index, columns=_ML_CENSUS,
    ).apply(lambda col: pd.to_datetime(col).dt.tz_localize("UTC"))
    panels = {"close": close, "quote_vol": quote, "taker_buy_quote": taker}
    return panels, available, close, close.resample("1D").last().astype("float64"), \
        quote.resample("1D").sum(min_count=1).astype("float64")


def _train_tiny_models(root: Path, model_dir: Path, values, end: pd.Timestamp) -> None:
    from src.strategy.ml_tilt import member_rank_features
    from src.strategy.ml_tilt_training import train_missing_boundaries
    from src.strategy.targets import FLOW_MOM_TOP20

    panels, available, close, daily_close, daily_qv = _research_inputs(root, end)
    features = member_rank_features(
        panels, available, daily_close, daily_qv, tuple(_ML_CENSUS),
        market_close=close, strategy=FLOW_MOM_TOP20, values=values, blocked_decisions=None,
    )
    funding_idx = pd.date_range(_START, end + pd.Timedelta(days=30), freq="8h", tz="UTC")
    funding = {sym: pd.Series(0.0, index=funding_idx, dtype="float64") for sym in _ML_CENSUS}
    rows = train_missing_boundaries(
        features, entry_marks=close.shift(freq=pd.Timedelta(hours=1)), funding_by_symbol=funding,
        hourly_close=close, until=end, out_dir=model_dir, values=values, strategy=FLOW_MOM_TOP20,
        settlement_registry=EMPTY_SETTLEMENT_REGISTRY,
    )
    assert [r.status for r in rows] == ["trained"]


def _research_tilt(root: Path, end: pd.Timestamp, values, model_dir: Path, first_scored: pd.Timestamp) -> pd.DataFrame:
    """Long-history research tilt: C0 from full history, EMA warmed from ``first_scored``; indexed by decision."""
    from src.strategy.ml_tilt import apply_ml_tilt, ema_warmup_start, member_rank_features
    from src.strategy.store import strategy_values
    from src.strategy.targets import FLOW_MOM_TOP20
    from src.strategy.universe import build_pit_roster

    full = build_live_strategy_book(root, _ML_SYMBOLS, panel_start=_START, panel_end=end)
    warmup = ema_warmup_start(values, first_scored)
    base_rows = full.unit_weights.loc[full.unit_weights.index >= warmup]
    base = pd.DataFrame(
        base_rows.to_numpy(dtype="float64"), index=base_rows.index + pd.Timedelta(days=1), columns=base_rows.columns,
    )
    panels, available, close, daily_close, daily_qv = _research_inputs(root, end)
    features = member_rank_features(
        panels, available, daily_close, daily_qv, tuple(_ML_CENSUS),
        market_close=close, strategy=FLOW_MOM_TOP20, values=values, blocked_decisions=None,
    )
    features = features.loc[pd.DatetimeIndex(features.index.get_level_values("decision")) >= warmup]
    scores = ml_scores_for(features, model_dir, values)
    roster = build_pit_roster(
        daily_close, daily_qv, tuple(_ML_CENSUS), breadth=FLOW_MOM_TOP20.breadth, blocked_decisions=None,
    )
    expected = apply_ml_tilt(
        base, scores, roster, values=values, name_clip=float(strategy_values().name_clip),
        min_rank_symbols=FLOW_MOM_TOP20.min_rank_symbols,
    )
    return expected.set_axis(expected.index - pd.Timedelta(days=1), axis=0)


def ml_scores_for(features: pd.DataFrame, model_dir: Path, values) -> pd.DataFrame:
    from src.strategy.ml_tilt import load_model_set, ml_scores

    return ml_scores(features, load_model_set(model_dir, values=values), values=values)


def _live_ml_book(root: Path, window_start: pd.Timestamp, end: pd.Timestamp, model_dir: Path):
    """Live book as the signal step builds it: panel_start extended by the EMA warm-up pad."""
    pad = pd.Timedelta(days=live_ml_warmup_days())
    return build_live_strategy_book(
        root, _ML_SYMBOLS, panel_start=window_start - pad, panel_end=end, ml_tilt_model_dir=model_dir,
    )


def test_book_default_unchanged_without_model_dir(tmp_path: Path) -> None:
    start, end = _write_panel(tmp_path, _ML_SYMBOLS, days=_ML_DAYS)
    book = build_live_strategy_book(tmp_path, _ML_SYMBOLS, panel_start=start, panel_end=end)
    assert book.ml_tilt_digest is None


def test_book_ml_tilt_applied_and_matches_research(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.strategy_book as strategy_book

    start, end = _write_panel(tmp_path, _ML_SYMBOLS, days=_ML_DAYS)
    values = _tiny_ml_values(_ML_ANCHOR)
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda: values)
    model_dir = tmp_path / "ml_tilt"
    _train_tiny_models(tmp_path, model_dir, values, end)

    window_start = start + pd.Timedelta(days=70)
    baseline = build_live_strategy_book(tmp_path, _ML_SYMBOLS, panel_start=window_start, panel_end=end)
    tilted = _live_ml_book(tmp_path, window_start, end, model_dir)
    assert tilted.ml_tilt_digest == strategy_book.live_ml_tilt_digest(model_dir)
    assert tilted.unit_weights.index.equals(baseline.unit_weights.index)
    gross_base = np.abs(baseline.unit_weights.to_numpy()).sum(axis=1)
    gross_tilt = np.abs(tilted.unit_weights.to_numpy()).sum(axis=1)
    np.testing.assert_allclose(gross_tilt, gross_base, rtol=0.0, atol=1e-12)
    assert not np.allclose(tilted.unit_weights.to_numpy(), baseline.unit_weights.to_numpy(), atol=1e-6)

    expected = _research_tilt(tmp_path, end, values, model_dir, first_scored=baseline.unit_weights.index.min())
    np.testing.assert_allclose(
        tilted.unit_weights.to_numpy(dtype="float64"),
        expected.loc[tilted.unit_weights.index].to_numpy(dtype="float64"),
        rtol=0.0, atol=1e-12,
    )


def test_live_ema_warm_independent_of_window_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.strategy_book as strategy_book

    start, end = _write_panel(tmp_path, _ML_SYMBOLS, days=_ML_DAYS)
    values = _tiny_ml_values(_ML_ANCHOR)
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda: values)
    model_dir = tmp_path / "ml_tilt"
    _train_tiny_models(tmp_path, model_dir, values, end)

    early = _live_ml_book(tmp_path, start + pd.Timedelta(days=70), end, model_dir).unit_weights
    late = _live_ml_book(tmp_path, start + pd.Timedelta(days=75), end, model_dir).unit_weights
    common = early.index.intersection(late.index)
    assert len(common) > 0
    assert len(common) < len(early)
    np.testing.assert_allclose(
        early.loc[common].to_numpy(dtype="float64"), late.loc[common].to_numpy(dtype="float64"),
        rtol=0.0, atol=1e-9,
    )


def test_research_live_parity_steady_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.strategy_book as strategy_book

    start, end = _write_panel(tmp_path, _ML_SYMBOLS, days=_ML_DAYS)
    values = _tiny_ml_values(_ML_ANCHOR)
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda: values)
    model_dir = tmp_path / "ml_tilt"
    _train_tiny_models(tmp_path, model_dir, values, end)

    decision = start + pd.Timedelta(days=190)
    valid_from = decision - pd.Timedelta(days=2)
    window_start = valid_from - pd.Timedelta(days=LIVE_SIGNAL_WARMUP_DAYS)
    live = _live_ml_book(tmp_path, window_start, end, model_dir).unit_weights
    expected = _research_tilt(
        tmp_path, end, values, model_dir, first_scored=start + pd.Timedelta(days=LIVE_SIGNAL_WARMUP_DAYS),
    )
    np.testing.assert_allclose(
        live.loc[decision].to_numpy(dtype="float64"), expected.loc[decision].to_numpy(dtype="float64"),
        rtol=0.0, atol=1e-9,
    )


def test_ema_warmup_start_clamps_anchor() -> None:
    import pandas as pd_

    from src.strategy.ml_tilt import ema_warmup_days, ema_warmup_start

    anchor = pd_.Timestamp("2021-03-01", tz="UTC")
    values = _tiny_ml_values(anchor, halflife_days=2.0)
    assert ema_warmup_days(values) == 20
    late = pd_.Timestamp("2021-05-01", tz="UTC")
    assert ema_warmup_start(values, late) == late - pd_.Timedelta(days=20)
    assert ema_warmup_start(values, anchor + pd_.Timedelta(days=5)) == anchor


def test_book_missing_model_halts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.strategy_book as strategy_book

    start, end = _write_panel(tmp_path, _ML_SYMBOLS, days=_ML_DAYS)
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda: _tiny_ml_values(_ML_ANCHOR))
    empty = tmp_path / "ml_tilt_empty"
    empty.mkdir()
    with pytest.raises(DataIntegrityError):
        _live_ml_book(tmp_path, start + pd.Timedelta(days=70), end, empty)


def test_ml_tilt_refuses_without_store_section_or_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.strategy_book as strategy_book

    start, end = _write_panel(tmp_path, _ML_SYMBOLS, days=_ML_DAYS)
    empty = tmp_path / "ml_tilt_empty"
    empty.mkdir()
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda: None)
    with pytest.raises(DataIntegrityError, match=r"\[ml_tilt\]"):
        strategy_book.live_ml_tilt_digest(empty)
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda: _tiny_ml_values(_ML_ANCHOR))
    with pytest.raises(DataIntegrityError, match="model set is empty"):
        strategy_book.live_ml_tilt_digest(empty)
    with pytest.raises(DataIntegrityError, match="no ml tilt decision"):
        _live_ml_book(tmp_path, start, start + pd.Timedelta(days=120), empty)


def test_ml_tilt_next_boundary_status_reports_stored_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import src.live.strategy_book as strategy_book
    from src.strategy.ml_tilt import next_boundary
    from src.strategy.store import EXAMPLE_STORE_ROOT, ml_tilt_values

    values = ml_tilt_values(EXAMPLE_STORE_ROOT)
    assert values is not None
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda *a, **k: values)
    day = values.schedule_anchor + pd.Timedelta(days=3)
    expected = next_boundary(values, day)
    boundary, ready = strategy_book.ml_tilt_next_boundary_status(tmp_path / "none", day)
    assert (boundary, ready) == (expected, False)
    monkeypatch.setattr(strategy_book, "load_model_set", lambda directory, *, values: (types.SimpleNamespace(boundary=expected),))
    assert strategy_book.ml_tilt_next_boundary_status(tmp_path, day) == (expected, True)


def test_live_ml_tilt_manifest_definition_survives_appended_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    import src.live.strategy_book as strategy_book

    import dataclasses

    from src.strategy.ml_tilt import member_rank_features
    from src.strategy.ml_tilt_training import train_missing_boundaries
    from src.strategy.targets import FLOW_MOM_TOP20

    _, end = _write_panel(tmp_path, _ML_SYMBOLS, days=_ML_DAYS)
    base_values = _tiny_ml_values(_ML_ANCHOR)
    span_days = int((end - base_values.schedule_anchor).days)
    values = dataclasses.replace(base_values, retrain_days=max(1, (span_days - 3) // 2), feature_breadth=len(_ML_CENSUS))
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda: values)
    full = tmp_path / "ml_tilt"
    panels, available, close, daily_close, daily_qv = _research_inputs(tmp_path, end)
    features = member_rank_features(
        panels, available, daily_close, daily_qv, tuple(_ML_CENSUS),
        market_close=close, strategy=FLOW_MOM_TOP20, values=values, blocked_decisions=None,
    )
    funding_idx = pd.date_range(_START, end + pd.Timedelta(days=30), freq="8h", tz="UTC")
    funding = {sym: pd.Series(0.0, index=funding_idx, dtype="float64") for sym in _ML_CENSUS}
    train_missing_boundaries(
        features, entry_marks=close.shift(freq=pd.Timedelta(hours=1)), funding_by_symbol=funding,
        hourly_close=close, until=end, out_dir=full, values=values, strategy=FLOW_MOM_TOP20,
        settlement_registry=EMPTY_SETTLEMENT_REGISTRY,
    )
    files = sorted(full.glob("*.json"))
    assert len(files) >= 2
    partial = tmp_path / "ml_tilt_partial"
    partial.mkdir()
    for path in files[:-1]:
        shutil.copy(path, partial / path.name)
    grown = strategy_book.live_ml_tilt_manifest(full)
    before = strategy_book.live_ml_tilt_manifest(partial)
    assert grown["ml_tilt_digest"] == strategy_book.live_ml_tilt_digest(full)
    assert grown["ml_tilt_definition"] == before["ml_tilt_definition"]
    assert grown["ml_tilt_digest"] != before["ml_tilt_digest"]
    assert grown["ml_tilt_models"][: len(before["ml_tilt_models"])] == before["ml_tilt_models"]
    empty = tmp_path / "ml_tilt_empty"
    empty.mkdir()
    with pytest.raises(DataIntegrityError, match="model set is empty"):
        strategy_book.live_ml_tilt_manifest(empty)
