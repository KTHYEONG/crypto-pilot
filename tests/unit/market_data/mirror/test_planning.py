from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from src.market_data.mirror.config import MirrorConfig
from src.market_data.mirror.datasets import MIRROR_DATASET_SPECS
from src.market_data.mirror.planning import (
    SourceRef,
    list_dataset,
    plan_dataset,
    read_listing_cache,
    write_listing_cache,
)
from tests.unit.market_data.mirror.conftest import FakeVision

DAILY = MIRROR_DATASET_SPECS["bookDepth"]
MONTHLY = MIRROR_DATASET_SPECS["fundingRate"]
LISTED_AT = "2024-03-02T00:00:00+00:00"
BATCH_END_DAYS = (7, 14, 21)
KLINES = MIRROR_DATASET_SPECS["klines"]


def _ref(symbol: str, period: str, etag: str = "e1", cadence_daily: bool = True) -> SourceRef:
    if cadence_daily:
        key = f"data/futures/um/daily/bookDepth/{symbol}/{symbol}-bookDepth-{period}.zip"
    else:
        key = f"data/futures/um/monthly/fundingRate/{symbol}-fundingRate-{period}.zip"
    return SourceRef(key=key, etag=etag, size=10, symbol=symbol, period=period)


def _plan(dataset, refs, mirrored=None, today=date(2024, 3, 2), grace=0, listing_ok=True):  # type: ignore[no-untyped-def]
    return plan_dataset(
        dataset,
        refs,
        listing_ok=listing_ok,
        mirrored=mirrored or {},
        today=today,
        close_grace_days=grace,
        batch_end_days=BATCH_END_DAYS,
        listed_at=LISTED_AT,
    )


def _pending_keys(plan) -> list[str]:  # type: ignore[no-untyped-def]
    return [s.key for p in plan.partitions for s in p.sources]


def test_pending_is_listing_minus_index() -> None:
    a = _ref("BTCUSDT", "2024-01-01")
    b = _ref("BTCUSDT", "2024-01-02")
    revised = _ref("BTCUSDT", "2024-01-03", etag="new")
    mirrored = {a.key: frozenset({a.etag}), revised.key: frozenset({"old"})}

    plan = _plan(DAILY, [a, b, revised], mirrored=mirrored)

    pending = [s.key for p in plan.partitions for s in p.sources]
    assert pending == [b.key, revised.key]


def test_outbox_pairs_are_excluded_by_caller_mapping() -> None:
    a = _ref("BTCUSDT", "2024-01-01")
    plan = _plan(DAILY, [a], mirrored={a.key: frozenset({a.etag})})
    assert plan.partitions == ()


@pytest.mark.parametrize(
    ("period", "batch_end"),
    [
        ("2024-02-07", "2024-02-07"),
        ("2024-02-08", "2024-02-14"),
        ("2024-02-21", "2024-02-21"),
        ("2024-02-22", "2024-02-29"),
        ("2024-12-22", "2024-12-31"),
    ],
)
def test_weekly_batch_eligibility(period: str, batch_end: str) -> None:
    eligible_on = date.fromisoformat(batch_end) + timedelta(days=3)
    ref = _ref("BTCUSDT", period)

    assert _pending_keys(_plan(DAILY, [ref], today=eligible_on - timedelta(days=1), grace=2)) == []
    assert _pending_keys(_plan(DAILY, [ref], today=eligible_on, grace=2)) == [ref.key]


def test_month_precision_refs_skip_batch_gate() -> None:
    monthly = _ref("BTCUSDT", "2024-02", cadence_daily=False)
    assert _pending_keys(_plan(MONTHLY, [monthly], today=date(2024, 2, 2), grace=2)) == [monthly.key]


def test_listing_failure_yields_nothing() -> None:
    a = _ref("BTCUSDT", "2024-01-01")
    plan = _plan(DAILY, [a], mirrored={"gone.zip": frozenset({"x"})}, listing_ok=False)
    assert plan.listing_ok is False
    assert plan.partitions == ()
    assert plan.vanished_keys == ()


def test_removed_symbol_reported_vanished() -> None:
    kept = _ref("BTCUSDT", "2024-01-01")
    plan = _plan(DAILY, [kept], mirrored={kept.key: frozenset({kept.etag}), "removed.zip": frozenset({"x"})})
    assert plan.vanished_keys == ("removed.zip",)


def test_oldest_first_and_pack_grouping() -> None:
    refs = [_ref("ETHUSDT", "2024-01-02"), _ref("BTCUSDT", "2024-01-01"), _ref("BTCUSDT", "2024-02-01")]
    plan = _plan(DAILY, refs)
    assert [(p.month, p.partition) for p in plan.partitions] == [
        ("2024-01", "BTCUSDT"),
        ("2024-01", "ETHUSDT"),
        ("2024-02", "BTCUSDT"),
    ]
    metrics = MIRROR_DATASET_SPECS["metrics"]
    grouped = _plan(metrics, [_ref("BTCUSDT", "2024-01-01"), _ref("ETHUSDT", "2024-01-01")])
    assert [(p.month, p.partition) for p in grouped.partitions] == [("2024-01", "ALL")]
    assert plan.latest_period == "2024-02-01"


def test_list_dataset_ignores_unparseable_and_uses_known_symbols(fake_vision: FakeVision) -> None:
    base = "data/futures/um/daily/bookDepth/"
    fake_vision.put(f"{base}BTCUSDT/BTCUSDT-bookDepth-2024-01-01.zip", b"z")
    fake_vision.put(f"{base}BTCUSDT/README.txt", b"x")
    fake_vision.put(f"{base}BTCUSDT/BTCUSDT-bookDepth-notadate.zip", b"y")
    fake_vision.put(f"{base}DEADUSDT/DEADUSDT-bookDepth-2023-12-31.zip", b"w")
    fake_vision.put(f"{base}BTC_PERP/BTC_PERP-bookDepth-2024-01-01.zip", b"q")

    ok, refs = list_dataset(fake_vision, DAILY, known_symbols={"DEADUSDT"}, workers=2)

    assert ok is True
    assert sorted((r.symbol, r.period) for r in refs) == [("BTCUSDT", "2024-01-01"), ("DEADUSDT", "2023-12-31")]


def test_list_dataset_empty_symbols_fails_closed(fake_vision: FakeVision) -> None:
    assert list_dataset(fake_vision, DAILY, known_symbols=set(), workers=2) == (False, ())


def _kline_key(period: str, symbol: str = "BTCUSDT") -> str:
    if len(period) == 10:
        return f"data/futures/um/daily/klines/{symbol}/1m/{symbol}-1m-{period}.zip"
    return f"data/futures/um/monthly/klines/{symbol}/1m/{symbol}-1m-{period}.zip"


def test_cutover_splits_sources_without_overlap(fake_vision: FakeVision) -> None:
    for key in (_kline_key("2026-11"), _kline_key("2026-12")):
        fake_vision.put(key, b"m")
    for key in (_kline_key("2026-11-30"), _kline_key("2026-12-01")):
        fake_vision.put(key, b"d")

    ok, refs = list_dataset(fake_vision, KLINES, known_symbols=set(), workers=2)

    assert ok is True
    assert [(r.key, r.period) for r in refs] == [
        (_kline_key("2026-11"), "2026-11"),
        (_kline_key("2026-12-01"), "2026-12-01"),
    ]


def test_daily_gaps_only_for_cutover_datasets() -> None:
    def _day(period: str, symbol: str = "BTCUSDT") -> SourceRef:
        return SourceRef(key=_kline_key(period, symbol), etag="e", size=1, symbol=symbol, period=period)

    refs = [_day("2026-12-01"), _day("2026-12-04"), _day("2026-12-03", "NEWUSDT")]
    holed = [_ref("BTCUSDT", "2024-01-01"), _ref("BTCUSDT", "2024-01-03")]

    assert _plan(KLINES, refs, today=date(2026, 12, 20)).daily_gaps == ("BTCUSDT:2026-12-02", "BTCUSDT:2026-12-03")
    assert _plan(DAILY, holed).daily_gaps == ()


def test_daily_listing_starts_at_cutover_marker(fake_vision: FakeVision, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vision.put(_kline_key("2026-11"), b"m")
    fake_vision.put(_kline_key("2026-12-01"), b"d")
    calls: list[tuple[str, str | None]] = []
    original = fake_vision.list_objects

    def _record(*, prefix: str, marker: str | None = None, timeout: int | None = None):  # type: ignore[no-untyped-def]
        calls.append((prefix, marker))
        return original(prefix=prefix, marker=marker)

    monkeypatch.setattr(fake_vision, "list_objects", _record)
    list_dataset(fake_vision, KLINES, known_symbols=set(), workers=1)

    daily_prefix = "data/futures/um/daily/klines/BTCUSDT/1m/"
    assert (daily_prefix, f"{daily_prefix}BTCUSDT-1m-2026-12") in calls
    assert ("data/futures/um/monthly/klines/BTCUSDT/1m/", None) in calls


def test_new_symbol_only_in_daily_tree_is_listed(fake_vision: FakeVision) -> None:
    fake_vision.put(_kline_key("2026-11"), b"m")
    fake_vision.put(_kline_key("2026-12-01", symbol="NEWUSDT"), b"d")

    ok, refs = list_dataset(fake_vision, KLINES, known_symbols=set(), workers=2)

    assert ok is True
    assert sorted((r.symbol, r.period) for r in refs) == [("BTCUSDT", "2026-11"), ("NEWUSDT", "2026-12-01")]


@pytest.mark.parametrize("populated", ["monthly", "daily"])
def test_either_discovery_empty_fails_closed(fake_vision: FakeVision, populated: str) -> None:
    key = _kline_key("2026-11") if populated == "monthly" else _kline_key("2026-12-01")
    fake_vision.put(key, b"x")

    assert list_dataset(fake_vision, KLINES, known_symbols=set(), workers=2) == (False, ())


def test_listing_cache_respects_max_age(tmp_path: Path) -> None:
    path = tmp_path / "plan" / "bookDepth.json"
    now = datetime(2024, 3, 2, 12, tzinfo=UTC)
    refs = (_ref("BTCUSDT", "2024-01-01"),)
    write_listing_cache(path, now.isoformat(), refs)

    fresh = read_listing_cache(path, now=now, max_age_hours=12)
    stale = read_listing_cache(path, now=datetime(2024, 3, 3, 12, tzinfo=UTC), max_age_hours=12)

    assert fresh is not None
    assert fresh[1] == refs
    assert stale is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"datasets": ("nope",)}, "unknown"),
        ({"datasets": ("bookDepth", "bookDepth")}, "duplicate"),
        ({"download_workers": 9}, "download_workers"),
        ({"verbatim_max_fraction": 1.5}, "verbatim_max_fraction"),
        ({"outbox_cap_gib": 0}, "outbox_cap_gib"),
        ({"close_grace_days": -1}, "close_grace_days"),
        ({"daily_batch_end_days": ()}, "daily_batch_end_days"),
        ({"daily_batch_end_days": (14, 7)}, "daily_batch_end_days"),
        ({"daily_batch_end_days": (7, 28)}, "daily_batch_end_days"),
    ],
)
def test_config_rejects_invalid_values(tmp_path: Path, overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MirrorConfig(root=tmp_path, **overrides)  # type: ignore[arg-type]


def test_config_orders_datasets_canonically(tmp_path: Path) -> None:
    config = MirrorConfig(root=tmp_path, datasets=("bookDepth", "metrics"))
    assert config.datasets == ("metrics", "bookDepth")
