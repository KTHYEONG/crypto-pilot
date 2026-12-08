# ruff: noqa
def _qusdt_cadence_change_root(tmp_path, *, last_settlement="2026-11-03T20:00:00Z", symbol="QUSDT"):
    import pandas as pd

    now = pd.Timestamp("2026-11-03T23:00:30Z")
    ohlcv_dir = tmp_path / "ohlcv" / "1h"
    ohlcv_dir.mkdir(parents=True)
    funding_dir = tmp_path / "funding"
    funding_dir.mkdir(parents=True)
    tail = pd.Timestamp("2026-11-03T22:00:00Z")
    stamps = [int((tail - pd.Timedelta(hours=h)).value // 10**6) for h in range(48)]
    pd.DataFrame({"timestamp": stamps, "close": [1.0] * 48}).to_parquet(ohlcv_dir / f"{symbol}.parquet", index=False)
    hourly = [pd.Timestamp(f"2026-11-03T{hour:02d}:00:00Z") for hour in range(10, 17)]
    series = [*hourly, pd.Timestamp(last_settlement)]
    pd.DataFrame({"timestamp": [int(t.value // 10**6) for t in series], "funding_rate": [0.0001] * len(series)}).to_parquet(
        funding_dir / f"{symbol}.parquet", index=False)
    return now


def _snapshot(captured_at, **hours):
    import pandas as pd
    from src.market_data.binance.funding_info import FundingIntervalSnapshot

    return FundingIntervalSnapshot(
        captured_at=pd.Timestamp(captured_at), interval_ms={sym: h * 3_600_000 for sym, h in hours.items()})


class _RecordingCollector:
    def __init__(self):
        self.funding_calls: list[tuple] = []

    def ensure_ohlcv_data(self, *a, **k):
        return None

    def ensure_funding_data(self, symbol, start, end, **kwargs):
        self.funding_calls.append((symbol, kwargs))


def _refresh_qusdt(tmp_path, now, collector, snapshot):
    from src.live import data_refresh

    return data_refresh.refresh_live_market_data(
        tmp_path, symbols=["QUSDT"], now=now, lookback_days=40, max_workers=1, deadline_s=30.0,
        min_symbols=1, max_fail_fraction=0.15, collector=collector,
        required_symbols=frozenset({"QUSDT"}), funding_intervals=snapshot,
    )


def test_interval_change_not_flagged_when_attested(tmp_path) -> None:
    now = _qusdt_cadence_change_root(tmp_path)
    collector = _RecordingCollector()

    report = _refresh_qusdt(tmp_path, now, collector, _snapshot(now, QUSDT=4))

    assert report.required_incomplete == ()
    assert report.ok is True
    assert report.fresh == 0
    assert report.refreshed == 1
    assert collector.funding_calls == [("QUSDT", {"interval_ms": 14_400_000})]


def test_without_snapshot_behaviour_is_stale_and_fetches(tmp_path) -> None:
    now = _qusdt_cadence_change_root(tmp_path)
    collector = _RecordingCollector()

    report = _refresh_qusdt(tmp_path, now, collector, None)

    assert report.required_incomplete == ("QUSDT",)
    assert report.ok is False
    assert collector.funding_calls == [("QUSDT", {})]


def test_unlisted_symbol_falls_back_to_inference_not_8h(tmp_path) -> None:
    now = _qusdt_cadence_change_root(tmp_path)
    collector = _RecordingCollector()

    report = _refresh_qusdt(tmp_path, now, collector, _snapshot(now, BTCUSDT=8))

    assert report.required_incomplete == ("QUSDT",)
    assert collector.funding_calls == [("QUSDT", {})]


def test_attested_interval_still_catches_real_gap(tmp_path) -> None:
    now = _qusdt_cadence_change_root(tmp_path)
    collector = _RecordingCollector()

    report = _refresh_qusdt(tmp_path, now, collector, _snapshot(now, QUSDT=1))

    assert report.required_incomplete == ("QUSDT",)
    assert collector.funding_calls == [("QUSDT", {"interval_ms": 3_600_000})]


def test_prefetch_uses_attested_interval(tmp_path) -> None:
    from src.live import data_refresh

    now = _qusdt_cadence_change_root(tmp_path)
    collector = _RecordingCollector()

    report = data_refresh.refresh_funding_tails(
        tmp_path, now=now, lookback_days=40, symbols=["QUSDT"], deadline_s=30.0, max_workers=1,
        collector=collector, funding_intervals=_snapshot(now, QUSDT=4),
    )

    assert report.fetched == 1
    assert report.fresh == 0
    assert collector.funding_calls == [("QUSDT", {"interval_ms": 14_400_000})]


def _transition_root(tmp_path, funding_stamps_ms_hours):
    import pandas as pd

    now = pd.Timestamp("2026-11-03T23:01:30Z")
    ohlcv_dir = tmp_path / "ohlcv" / "1h"
    ohlcv_dir.mkdir(parents=True)
    funding_dir = tmp_path / "funding"
    funding_dir.mkdir(parents=True)
    tail = pd.Timestamp("2026-11-03T22:00:00Z")
    kline_stamps = [int((tail - pd.Timedelta(hours=h)).value // 10**6) for h in range(48)]
    pd.DataFrame({"timestamp": kline_stamps, "close": [1.0] * 48}).to_parquet(ohlcv_dir / "TRNUSDT.parquet", index=False)
    stamps = [int(pd.Timestamp(f"2026-11-03T{hour:02d}:00:00Z").value // 10**6) for hour in funding_stamps_ms_hours]
    pd.DataFrame({"timestamp": stamps, "funding_rate": [0.0001] * len(stamps)}).to_parquet(
        funding_dir / "TRNUSDT.parquet", index=False)
    return now


class _TransitionCollector:
    def __init__(self, funding_error: Exception | None = None):
        self.funding_calls: list[tuple] = []
        self._funding_error = funding_error

    def ensure_ohlcv_data(self, *a, **k):
        return None

    def ensure_funding_data(self, symbol, start, end, **kwargs):
        self.funding_calls.append((symbol, kwargs))
        if self._funding_error is not None:
            raise self._funding_error


def _refresh_trn(tmp_path, now, collector, hours_attested):
    import pandas as pd
    from src.market_data.binance.funding_info import FundingIntervalSnapshot
    from src.live import data_refresh

    snapshot = FundingIntervalSnapshot(
        captured_at=pd.Timestamp(now), interval_ms={"TRNUSDT": hours_attested * 3_600_000})
    return data_refresh.refresh_live_market_data(
        tmp_path, symbols=["TRNUSDT"], now=now, lookback_days=40, max_workers=1, deadline_s=30.0,
        min_symbols=1, max_fail_fraction=0.15, collector=collector,
        required_symbols=frozenset({"TRNUSDT"}), funding_intervals=snapshot,
    )


def test_refresh_fetches_transition_suspect_funding(tmp_path) -> None:
    now = _transition_root(tmp_path, range(9, 21))
    collector = _TransitionCollector()

    report = _refresh_trn(tmp_path, now, collector, 4)

    assert collector.funding_calls == [("TRNUSDT", {"interval_ms": 14_400_000})]
    assert report.ok is True
    assert report.fresh == 0
    assert report.refreshed == 1


def test_refresh_transition_fetch_failure_keeps_symbol_current(tmp_path) -> None:
    now = _transition_root(tmp_path, range(9, 21))
    collector = _TransitionCollector(funding_error=RuntimeError("venue unavailable"))

    report = _refresh_trn(tmp_path, now, collector, 4)

    assert len(collector.funding_calls) == 1
    assert report.ok is True
    assert report.failed == 0
    assert report.refreshed == 1
    assert "TRNUSDT" not in report.required_incomplete


def test_refresh_steady_symbol_stays_fresh(tmp_path) -> None:
    now = _transition_root(tmp_path, range(0, 21, 4))
    collector = _TransitionCollector()

    report = _refresh_trn(tmp_path, now, collector, 4)

    assert collector.funding_calls == []
    assert report.fresh == 1


def test_prefetch_fetches_transition_suspect(tmp_path) -> None:
    from src.live import data_refresh

    now = _transition_root(tmp_path, range(9, 21))
    collector = _TransitionCollector()

    report = data_refresh.refresh_funding_tails(
        tmp_path, now=now, lookback_days=40, symbols=["TRNUSDT"], deadline_s=30.0, max_workers=1,
        collector=collector, funding_intervals=_attested_snapshot(now, 4),
    )

    assert report.fetched == 1
    assert report.fresh == 0
    assert collector.funding_calls == [("TRNUSDT", {"interval_ms": 14_400_000})]


def _attested_snapshot(now, hours):
    import pandas as pd
    from src.market_data.binance.funding_info import FundingIntervalSnapshot

    return FundingIntervalSnapshot(captured_at=pd.Timestamp(now), interval_ms={"TRNUSDT": hours * 3_600_000})


def test_funding_tail_state_treats_missing_or_unreadable_file_as_stale(tmp_path, monkeypatch) -> None:
    import pandas as pd
    from src.live import data_refresh

    now = pd.Timestamp("2026-09-01T00:00:00Z")
    ohlcv_dir = tmp_path / "ohlcv" / "1h"
    ohlcv_dir.mkdir(parents=True)
    funding_dir = tmp_path / "funding"
    funding_dir.mkdir(parents=True)

    def _ms(ts: pd.Timestamp) -> int:
        return int(ts.value // 10**6)

    def _write_ohlcv(symbol: str, tail: pd.Timestamp) -> None:
        stamps = [_ms(tail - pd.Timedelta(hours=h)) for h in range(48)]
        pd.DataFrame({"timestamp": stamps, "close": [1.0] * 48}).to_parquet(ohlcv_dir / f"{symbol}.parquet", index=False)

    def _write_funding(symbol: str, last: pd.Timestamp) -> None:
        stamps = [_ms(last - pd.Timedelta(hours=8 * k)) for k in (2, 1, 0)]
        pd.DataFrame({"timestamp": stamps, "funding_rate": [0.0001] * 3}).to_parquet(funding_dir / f"{symbol}.parquet", index=False)
    assert data_refresh._funding_tail_state(tmp_path, "MISSINGUSDT", now) == data_refresh._FundingTailState(current=False, needs_fetch=True)
    (funding_dir / "BROKENUSDT.parquet").write_bytes(b"not a parquet")
    assert data_refresh._funding_tail_state(tmp_path, "BROKENUSDT", now) == data_refresh._FundingTailState(current=False, needs_fetch=True)
    pd.DataFrame({"funding_rate": [0.0001]}).to_parquet(funding_dir / "NOTSUSDT.parquet", index=False)
    assert data_refresh._funding_tail_state(tmp_path, "NOTSUSDT", now) == data_refresh._FundingTailState(current=False, needs_fetch=True)
    _write_funding("OKUSDT", now)
    assert data_refresh._funding_tail_state(tmp_path, "OKUSDT", now) == data_refresh._FundingTailState(current=True, needs_fetch=False)


def test_funding_tail_state_treats_internal_gap_as_stale_when_window_given(tmp_path) -> None:
    import pandas as pd
    from src.live import data_refresh

    now = pd.Timestamp("2026-09-01T00:00:00Z")
    funding_dir = tmp_path / "funding"
    funding_dir.mkdir(parents=True)
    # Given: 꼬리는 최신(now)이지만 now-64h ~ now-16h 사이가 비어 있는 8h 간격 펀딩
    offsets_h = [72, 64, 16, 8, 0]
    stamps = [int((now - pd.Timedelta(hours=o)).value // 10**6) for o in offsets_h]
    pd.DataFrame({"timestamp": stamps, "funding_rate": [0.0001] * len(stamps)}).to_parquet(funding_dir / "GAPUSDT.parquet", index=False)

    # When/Then: 창을 주지 않으면 기존 꼬리 판정 유지, 창을 주면 내부 공백 때문에 stale
    assert data_refresh._funding_tail_state(tmp_path, "GAPUSDT", now) == data_refresh._FundingTailState(current=True, needs_fetch=False)
    assert data_refresh._funding_tail_state(tmp_path, "GAPUSDT", now, window_start=now - pd.Timedelta(days=40)) == data_refresh._FundingTailState(current=False, needs_fetch=True)
    assert data_refresh._funding_tail_state(tmp_path, "GAPUSDT", now, window_start=now - pd.Timedelta(hours=16)) == data_refresh._FundingTailState(current=True, needs_fetch=False)
