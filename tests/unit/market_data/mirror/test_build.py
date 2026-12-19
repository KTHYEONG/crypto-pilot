from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.cli.commands.archive_mirror import _build_exit_code

from src.market_data.mirror import build as build_mod
from src.market_data.mirror import packing
from src.market_data.mirror.config import MirrorConfig
from src.market_data.mirror.datasets import MIRROR_DATASET_SPECS
from src.market_data.mirror.index import load_index
from src.market_data.binance.vision import BucketObject
from src.market_data.mirror.integrity import INTEGRITY_FILE, IntegrityFailure
from src.market_data.mirror.planning import DatasetPlan, SourceRef
from tests.unit.market_data.mirror.conftest import FakeVision, md5_hex, zip_of

NOW = datetime(2024, 3, 2, 12, 0, tzinfo=UTC)
ROOT_PREFIX = "data/futures/um/daily/bookDepth/"
HEADER = b"timestamp,percentage,depth,notional\n"


def _csv(day: str, rows: int = 2) -> bytes:
    body = b"".join(f"{day} 00:00:0{i},-5.00,1234.5,5678.9\n".encode() for i in range(rows))
    return HEADER + body.rstrip(b"\n")


def _key(symbol: str, day: str) -> str:
    return f"{ROOT_PREFIX}{symbol}/{symbol}-bookDepth-{day}.zip"


def _config(tmp_path: Path, **overrides: object) -> MirrorConfig:
    params: dict[str, object] = {
        "root": tmp_path / "mirror",
        "datasets": ("bookDepth",),
        "close_grace_days": 0,
        "download_workers": 2,
        "drive_free_floor_gib": 1,
        "local_free_floor_gib": 1,
    }
    params.update(overrides)
    return MirrorConfig(**params)  # type: ignore[arg-type]


def _run(fake: FakeVision, config: MirrorConfig, *, deadline: datetime | None = None):  # type: ignore[no-untyped-def]
    return build_mod.build_chunk(
        fake,
        config,
        remote_bytes=0,
        drive_free_bytes=10**15,
        now=NOW,
        deadline=deadline,
    )


def _drop_listing_cache(config: MirrorConfig) -> None:
    for cache in (config.status_dir / "plan").glob("*.json"):
        cache.unlink()


def _outbox_sidecars(config: MirrorConfig) -> list[Path]:
    return sorted(config.outbox_index_dir.rglob("*.json.zst"))


def test_publishes_object_then_sidecar(fake_vision: FakeVision, tmp_path: Path) -> None:
    fake_vision.put(_key("BTCUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    fake_vision.put(_key("BTCUSDT", "2024-01-02"), zip_of(_csv("2024-01-02")))
    fake_vision.put(_key("ETHUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    config = _config(tmp_path)

    report = _run(fake_vision, config)

    assert report.built_sources == 3
    assert report.failed_sources == 0
    assert report.pending_sources == 0
    assert len(_outbox_sidecars(config)) == 2
    assert not list((config.work_dir / "downloads").rglob("*.zip"))
    sources = [r for sc in load_index(config.outbox_index_dir, "bookDepth") for r in sc.sources]
    assert sorted(r.key for r in sources) == sorted(fake_vision.objects)


def test_etag_md5_mismatch_not_published(fake_vision: FakeVision, tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    fake_vision.put(key, zip_of(_csv("2024-01-01")), etag="0" * 32)
    config = _config(tmp_path)

    report = _run(fake_vision, config)

    assert report.failed_sources == 1
    assert report.built_sources == 0
    assert _outbox_sidecars(config) == []


def test_multipart_etag_uses_checksum(fake_vision: FakeVision, tmp_path: Path) -> None:
    import hashlib

    key = _key("BTCUSDT", "2024-01-01")
    data = zip_of(_csv("2024-01-01"))
    fake_vision.put(key, data, etag="abc123-2")
    fake_vision.put(f"{key}.CHECKSUM", f"{hashlib.sha256(data).hexdigest()}  x.zip\n".encode())

    report = _run(fake_vision, _config(tmp_path))

    assert report.built_sources == 1
    assert report.failed_sources == 0


def test_multipart_checksum_naming_non_ascii_symbol_verifies(fake_vision: FakeVision, tmp_path: Path) -> None:
    import hashlib

    key = _key("币安人生USDT", "2024-01-01")
    data = zip_of(_csv("2024-01-01"))
    fake_vision.put(key, data, etag="abc123-2")
    checksum = f"{hashlib.sha256(data).hexdigest()}  {key.rsplit('/', 1)[-1]}\n"
    fake_vision.put(f"{key}.CHECKSUM", checksum.encode("utf-8"))
    config = _config(tmp_path)

    report = _run(fake_vision, config)

    assert report.built_sources == 1
    assert report.failed_sources == 0
    assert [r.key for sc in load_index(config.outbox_index_dir, "bookDepth") for r in sc.sources] == [key]


def test_unencodable_goes_verbatim_unaltered(fake_vision: FakeVision, tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    crlf = zip_of(HEADER.replace(b"\n", b"\r\n") + b"2024-01-01 00:00:00,-5.00,1.0,2.0\r\n")
    fake_vision.put(key, crlf)
    config = _config(tmp_path)

    report = _run(fake_vision, config)

    assert report.verbatim_sources == 1
    assert report.built_sources == 0
    objects = list((config.outbox_objects_dir / "verbatim").rglob("*.zip"))
    assert len(objects) == 1
    assert objects[0].read_bytes() == crlf


def test_budget_blocks_publish(fake_vision: FakeVision, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vision.put(_key("BTCUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    monkeypatch.setattr(packing, "GIB_BYTES", 10)
    config = _config(tmp_path, drive_budget_gib=1)

    report = _run(fake_vision, config)

    assert report.capacity_blocked == "BUDGET"
    assert report.built_sources == 0
    assert report.pending_sources == 1
    assert _outbox_sidecars(config) == []


def test_outbox_cap_sets_more(fake_vision: FakeVision, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vision.put(_key("BTCUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    fake_vision.put(_key("ETHUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    monkeypatch.setattr(packing, "GIB_BYTES", 1)
    config = _config(tmp_path, outbox_cap_gib=1, drive_budget_gib=10**6)

    report = _run(fake_vision, config)

    assert report.more is True
    assert report.built_objects == 1


def test_orphan_object_recovered(fake_vision: FakeVision, tmp_path: Path) -> None:
    config = _config(tmp_path)
    orphan = config.outbox_objects_dir / "bookDepth" / "2024-01" / "BTCUSDT-deadbeef0000.parquet"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"partial")

    _run(fake_vision, config)

    assert not orphan.exists()


def test_format_drift_holds_verbatim_and_stops_dataset(fake_vision: FakeVision, tmp_path: Path) -> None:
    crlf = HEADER.replace(b"\n", b"\r\n") + b"2024-01-01 00:00:00,-5.00,1.0,2.0\r\n"
    for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        fake_vision.put(_key(symbol, "2024-01-01"), zip_of(crlf))
    config = _config(tmp_path, verbatim_min_sources=2, verbatim_max_fraction=0.5)

    report = _run(fake_vision, config)

    assert "format_drift:bookDepth" in report.anomalies
    assert report.verbatim_sources == 1
    assert len(_outbox_sidecars(config)) == 1
    assert report.pending_sources == 2


def test_vanished_reported_once_and_nothing_deleted(fake_vision: FakeVision, tmp_path: Path) -> None:
    btc = _key("BTCUSDT", "2024-01-01")
    fake_vision.put(btc, zip_of(_csv("2024-01-01")))
    fake_vision.put(_key("ETHUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    config = _config(tmp_path)
    _run(fake_vision, config)
    fake_vision.objects.pop(btc)
    _drop_listing_cache(config)

    first = _run(fake_vision, config)
    _drop_listing_cache(config)
    second = _run(fake_vision, config)

    assert "vanished_upstream:bookDepth:1" in first.anomalies
    assert not any(a.startswith("vanished_upstream") for a in second.anomalies)
    assert len(_outbox_sidecars(config)) == 2


def test_listing_failure_reported(fake_vision: FakeVision, tmp_path: Path) -> None:
    fake_vision.listing_fail = True
    report = _run(fake_vision, _config(tmp_path))

    assert report.listing_failed == ("bookDepth",)
    assert report.built_sources == 0


def test_deadline_stops_before_download(fake_vision: FakeVision, tmp_path: Path) -> None:
    fake_vision.put(_key("BTCUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    past = datetime(2020, 1, 1, tzinfo=UTC)

    report = _run(fake_vision, _config(tmp_path), deadline=past)

    assert fake_vision.downloads == []
    assert report.more is True


def test_rejects_negative_inputs(fake_vision: FakeVision, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        build_mod.build_chunk(
            fake_vision, _config(tmp_path), remote_bytes=-1, drive_free_bytes=0, now=NOW, deadline=None
        )


def test_format_drift_publishes_nothing_for_a_changed_partition(fake_vision: FakeVision, tmp_path: Path) -> None:
    changed = b"timestamp,percentage,depth,notional,new_column\n2024-01-01 00:00:00,-5.00,1.0,2.0,3\n"
    for day in ("2024-01-01", "2024-01-02", "2024-01-03"):
        fake_vision.put(_key("BTCUSDT", day), zip_of(changed))
    config = _config(tmp_path, verbatim_min_sources=2)

    report = _run(fake_vision, config)
    again = _run(fake_vision, config)

    assert "format_drift:bookDepth" in report.anomalies
    assert "format_drift:bookDepth" in again.anomalies
    assert (report.built_objects, again.built_objects) == (0, 0)
    assert _outbox_sidecars(config) == []
    assert len(fake_vision.downloads) == 3, "held downloads are reused, not fetched again"


def test_isolated_unencodable_source_is_not_drift(fake_vision: FakeVision, tmp_path: Path) -> None:
    fake_vision.put(_key("BTCUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    fake_vision.put(_key("BTCUSDT", "2024-01-02"), zip_of(b"broken,header\n1,2\n"))
    config = _config(tmp_path)

    report = _run(fake_vision, config)

    assert not any(a.startswith("format_drift") for a in report.anomalies)
    assert (report.built_sources, report.verbatim_sources) == (1, 1)


def test_deadline_stops_new_downloads_inside_a_large_partition(
    fake_vision: FakeVision, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for number in range(1, 21):
        day = f"2024-01-{number:02d}"
        fake_vision.put(_key("BTCUSDT", day), zip_of(_csv(day)))
    deadline = datetime(2024, 3, 2, 12, 30, tzinfo=UTC)

    def _clock() -> datetime:
        late = len(fake_vision.downloads) >= 4
        return datetime(2024, 3, 2, 13 if late else 12, tzinfo=UTC)

    monkeypatch.setattr(packing, "utc_now", _clock)
    monkeypatch.setattr(build_mod, "utc_now", lambda: datetime(2024, 3, 2, 12, tzinfo=UTC))
    config = _config(tmp_path)

    report = _run(fake_vision, config, deadline=deadline)

    assert report.more is True
    assert report.built_objects == 0
    assert 4 <= len(fake_vision.downloads) <= 4 + config.download_workers


def test_local_floor_blocks_before_downloading(
    fake_vision: FakeVision, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_vision.put(_key("BTCUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")))
    monkeypatch.setattr(packing, "local_free_bytes", lambda _: (1 << 30) + 10)

    report = _run(fake_vision, _config(tmp_path))

    assert report.capacity_blocked == "LOCAL_FREE_FLOOR"
    assert fake_vision.downloads == []


def test_rezipped_identical_csv_gets_a_distinct_sidecar_path(fake_vision: FakeVision, tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    fake_vision.put(key, zip_of(_csv("2024-01-01"), name="a.csv"))
    config = _config(tmp_path)
    _run(fake_vision, config)
    first = load_index(config.outbox_index_dir, "bookDepth")[0]
    committed = config.index_dir / "bookDepth" / "2024-01"
    committed.mkdir(parents=True)
    for sidecar_file in _outbox_sidecars(config):
        sidecar_file.rename(committed / sidecar_file.name)
    for obj in config.outbox_objects_dir.rglob("*.parquet"):
        obj.unlink()

    fake_vision.put(key, zip_of(_csv("2024-01-01"), name="renamed.csv"))
    _drop_listing_cache(config)
    report = _run(fake_vision, config)

    second = load_index(config.outbox_index_dir, "bookDepth")[0]
    assert report.built_sources == 1
    assert second.object_sha256 == first.object_sha256, "same CSV encodes to the same bytes"
    assert second.object_path != first.object_path


def test_late_batch_adds_object_without_rebuilding(fake_vision: FakeVision, tmp_path: Path) -> None:
    first, second = _key("BTCUSDT", "2024-01-07"), _key("BTCUSDT", "2024-01-08")
    fake_vision.put(first, zip_of(_csv("2024-01-07")))
    fake_vision.put(second, zip_of(_csv("2024-01-08")))
    config = _config(tmp_path)

    build_mod.build_chunk(
        fake_vision,
        config,
        remote_bytes=0,
        drive_free_bytes=10**15,
        now=datetime(2024, 1, 8, 12, tzinfo=UTC),
        deadline=None,
    )
    committed = {path: path.read_bytes() for path in _outbox_sidecars(config)}
    report = build_mod.build_chunk(
        fake_vision,
        config,
        remote_bytes=0,
        drive_free_bytes=10**15,
        now=datetime(2024, 1, 16, 12, tzinfo=UTC),
        deadline=None,
    )

    assert report.built_sources == 1
    assert fake_vision.downloads == [first, second]
    sidecars = _outbox_sidecars(config)
    assert len(sidecars) == 2
    assert all(path.read_bytes() == data for path, data in committed.items())
    sources = [r.key for sc in load_index(config.outbox_index_dir, "bookDepth") for r in sc.sources]
    assert sorted(sources) == sorted([first, second])


@pytest.mark.parametrize(
    ("dataset", "latest", "now", "stalled"),
    [
        ("klines", "2024-01-20", datetime(2024, 3, 2, tzinfo=UTC), True),
        ("klines", "2024-01", datetime(2024, 3, 2, tzinfo=UTC), False),
        ("klines", "2024-01", datetime(2024, 4, 1, tzinfo=UTC), True),
        ("bookDepth", "2024-02-25", datetime(2024, 3, 2, tzinfo=UTC), False),
        ("bookDepth", "2024-02-20", datetime(2024, 3, 2, tzinfo=UTC), True),
    ],
)
def test_stall_threshold_follows_latest_period_precision(
    tmp_path: Path, dataset: str, latest: str, now: datetime, stalled: bool
) -> None:
    plan = DatasetPlan(dataset, True, now.isoformat(), (), (), latest)

    anomalies = build_mod._report_anomalies(
        _config(tmp_path), plan, MIRROR_DATASET_SPECS[dataset], now, set(), set()
    )

    assert any(a.startswith(f"upstream_stalled:{dataset}:") for a in anomalies) is stalled


@pytest.mark.parametrize(
    ("latest", "today", "stalled"),
    [
        ("2026-11", datetime(2026, 12, 7, tzinfo=UTC), False),
        ("2026-11", datetime(2026, 12, 8, tzinfo=UTC), True),
        ("2026-10", datetime(2026, 12, 1, tzinfo=UTC), False),
        ("2026-12-06", datetime(2026, 12, 8, tzinfo=UTC), False),
    ],
)
def test_missing_daily_publication_after_cutover_stalls_early(
    tmp_path: Path, latest: str, today: datetime, stalled: bool
) -> None:
    plan = DatasetPlan("klines", True, today.isoformat(), (), (), latest)

    anomalies = build_mod._report_anomalies(
        _config(tmp_path), plan, MIRROR_DATASET_SPECS["klines"], today, set(), set()
    )

    assert any(a.startswith("upstream_stalled:") for a in anomalies) is stalled


def test_daily_gap_is_reported_once(tmp_path: Path) -> None:
    now = datetime(2026, 12, 10, tzinfo=UTC)
    plan = DatasetPlan("klines", True, now.isoformat(), (), (), "2026-12-09", ("BTCUSDT:2026-12-03",))
    config = _config(tmp_path)
    klines = MIRROR_DATASET_SPECS["klines"]
    seen: set[tuple[str, str]] = set()

    first = build_mod._report_anomalies(config, plan, klines, now, set(), seen)
    reloaded = build_mod._seen_keys(config, build_mod._DAILY_GAP_LOG)
    second = build_mod._report_anomalies(config, plan, klines, now, set(), reloaded)

    assert first == ["daily_gap:klines:1"]
    assert second == []


def _run_at(fake: FakeVision, config: MirrorConfig, now: datetime):  # type: ignore[no-untyped-def]
    _drop_listing_cache(config)
    return build_mod.build_chunk(fake, config, remote_bytes=0, drive_free_bytes=10**15, now=now, deadline=None)


BAD_DAY = datetime(2024, 3, 2, tzinfo=UTC)
REPLACED_NOW = datetime(2024, 1, 8, 12, 0, tzinfo=UTC)


def test_quarantined_failure_does_not_fail_build(fake_vision: FakeVision, tmp_path: Path) -> None:
    keys = [_key(f"SYM{number}USDT", "2024-01-01") for number in range(8)]
    for key in keys:
        fake_vision.put(key, zip_of(_csv("2024-01-01")), etag="0" * 32)
    config = _config(tmp_path)

    reports = [_run_at(fake_vision, config, BAD_DAY + timedelta(hours=hours)) for hours in (0, 12, 24)]

    assert [r.failed_sources for r in reports] == [8, 8, 0]
    assert [r.quarantined_sources for r in reports] == [0, 0, 8]
    assert reports[-1].built_sources == 0
    status = json.loads((config.status_dir / "mirror_status.json").read_text(encoding="utf-8"))
    assert sorted(status["quarantined_sources"]) == sorted(keys)
    assert status["quarantined_sources"][keys[0]] == {"first_seen": BAD_DAY.isoformat(), "runs": 3}


def test_unquarantined_integrity_failure_still_fails(fake_vision: FakeVision, tmp_path: Path) -> None:
    fake_vision.put(_key("BTCUSDT", "2024-01-01"), zip_of(_csv("2024-01-01")), etag="0" * 32)

    report = _run_at(fake_vision, _config(tmp_path), BAD_DAY)

    assert report.failed_sources == 1
    assert report.quarantined_sources == 0


def test_verified_quarantined_key_publishes_and_clears(fake_vision: FakeVision, tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    fake_vision.put(key, zip_of(_csv("2024-01-01")), etag="0" * 32)
    config = _config(tmp_path)
    for hours in (0, 12, 24):
        _run_at(fake_vision, config, BAD_DAY + timedelta(hours=hours))
    good = zip_of(_csv("2024-01-01"))
    fake_vision.put(key, good, etag=md5_hex(good))

    report = _run_at(fake_vision, config, BAD_DAY + timedelta(hours=36))

    assert report.built_sources == 1
    assert report.quarantined_sources == 0
    assert report.failed_sources == 0
    assert json.loads((config.status_dir / "mirror_status.json").read_text(encoding="utf-8"))["quarantined_sources"] == {}


def test_integrity_mismatch_reported_separately_from_not_found(fake_vision: FakeVision, tmp_path: Path) -> None:
    import hashlib

    from src.market_data.mirror.planning import SourceRef

    mismatched = _key("BTCUSDT", "2024-01-01")
    data = zip_of(_csv("2024-01-01"))
    fake_vision.put(mismatched, data, etag="0" * 32)
    ref = SourceRef(key=mismatched, etag="0" * 32, size=len(data), symbol="BTCUSDT", period="2024-01-01")
    missing = SourceRef(key=_key("ETHUSDT", "2024-01-01"), etag="0" * 32, size=1, symbol="ETHUSDT", period="2024-01-01")

    failure = packing._fetch_one(fake_vision, ref, tmp_path / "a.zip")
    absent = packing._fetch_one(fake_vision, missing, tmp_path / "b.zip")

    assert failure == IntegrityFailure(
        key=mismatched, etag="0" * 32, observed_sha256=hashlib.sha256(data).hexdigest()
    )
    assert absent is None
    assert not (tmp_path / "a.zip").exists()


class _UpstreamChurn(FakeVision):
    """Swaps a key's object when it is first downloaded; ``relist`` sets what the re-list of that key returns."""

    def __init__(self, replace: dict[str, bytes], relist: str = "current") -> None:
        super().__init__()
        self.replace = replace
        self.relist = relist
        self.key_listings: list[str] = []

    def download_object(self, *, key: str, dest: Path, timeout: int | None = None) -> bool:
        if key in self.replace:
            data = self.replace.pop(key)
            self.put(key, data, etag=md5_hex(data))
        return super().download_object(key=key, dest=dest, timeout=timeout)

    def list_objects(
        self, *, prefix: str, marker: str | None = None, timeout: int | None = None
    ) -> list[BucketObject] | None:
        if prefix in self.objects:
            self.key_listings.append(prefix)
            if self.relist == "fail":
                return None
            if self.relist == "vanish":
                return []
        return super().list_objects(prefix=prefix, marker=marker, timeout=timeout)


def _ledger_keys(config: MirrorConfig) -> set[str]:
    path = config.status_dir / INTEGRITY_FILE
    return set(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else set()


def test_replaced_during_build_is_not_failed(tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    old_etag = md5_hex(zip_of(_csv("2024-01-01")))
    fake = _UpstreamChurn({key: zip_of(_csv("2024-01-01", rows=3))})
    fake.put(key, zip_of(_csv("2024-01-01")), etag=old_etag)
    config = _config(tmp_path)

    report = _run_at(fake, config, REPLACED_NOW)

    assert report.failed_sources == 0
    assert report.upstream_replaced_sources == 1
    assert report.pending_sources >= 1
    assert report.built_sources == 0
    assert key not in _ledger_keys(config)
    assert report.anomalies == ()
    assert _build_exit_code(report) == 0


def test_replaced_source_published_next_run(tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    replacement = zip_of(_csv("2024-01-01", rows=3))
    fake = _UpstreamChurn({key: replacement})
    fake.put(key, zip_of(_csv("2024-01-01")), etag="0" * 32)
    config = _config(tmp_path)
    _run_at(fake, config, REPLACED_NOW)

    report = _run_at(fake, config, REPLACED_NOW + timedelta(hours=1))

    assert report.upstream_replaced_sources == 0
    assert report.failed_sources == 0
    assert report.built_sources == 1
    published = [r for sc in load_index(config.outbox_index_dir, "bookDepth") for r in sc.sources]
    assert [(r.key, r.etag) for r in published] == [(key, md5_hex(replacement))]


def test_corrupt_with_unchanged_etag_still_fails(fake_vision: FakeVision, tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    fake_vision.put(key, zip_of(_csv("2024-01-01")), etag="0" * 32)
    config = _config(tmp_path)

    report = _run_at(fake_vision, config, NOW)

    assert report.failed_sources == 1
    assert report.upstream_replaced_sources == 0
    assert key in _ledger_keys(config)


def test_relist_failure_keeps_integrity_failure(tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    fake = _UpstreamChurn({key: zip_of(_csv("2024-01-01", rows=3))}, relist="fail")
    fake.put(key, zip_of(_csv("2024-01-01")), etag="0" * 32)
    config = _config(tmp_path)

    report = _run_at(fake, config, NOW)

    assert report.failed_sources == 1
    assert report.upstream_replaced_sources == 0
    assert key in _ledger_keys(config)


def test_vanished_on_relist_keeps_integrity_failure(tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    fake = _UpstreamChurn({key: zip_of(_csv("2024-01-01", rows=3))}, relist="vanish")
    fake.put(key, zip_of(_csv("2024-01-01")), etag="0" * 32)
    config = _config(tmp_path)

    report = _run_at(fake, config, NOW)

    assert report.failed_sources == 1
    assert report.upstream_replaced_sources == 0
    assert key in _ledger_keys(config)


def test_cached_download_not_relisted(tmp_path: Path) -> None:
    key = _key("BTCUSDT", "2024-01-01")
    data = zip_of(_csv("2024-01-01"))
    fake = _UpstreamChurn({})
    fake.put(key, data, etag=md5_hex(data))
    config = _config(tmp_path)
    ref = SourceRef(key=key, etag=md5_hex(data), size=len(data), symbol="BTCUSDT", period="2024-01-01")
    cached = packing._download_path(config, MIRROR_DATASET_SPECS["bookDepth"], ref)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"corrupt partial bytes")

    report = _run_at(fake, config, NOW)

    assert report.built_sources == 1
    assert report.failed_sources == 0
    assert key not in fake.key_listings
