from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import pytest

from src.market_data.public_archive.retention import ArchivePruneReport, prune_backed_up_archive
from src.market_data.streams.retention import BackupStatus

_NOW = pd.Timestamp("2024-06-15T12:00:00Z")
_STARTED = pd.Timestamp("2024-06-01T00:00:00Z")
_FINISHED = pd.Timestamp("2024-06-14T12:00:00Z")


def _status(started: pd.Timestamp = _STARTED, finished: pd.Timestamp = _FINISHED) -> BackupStatus:
    return BackupStatus(started_at=started, finished_at=finished)


def _partition(root: Path, dataset: str, symbol: str, month: str, *, mtime: float | None = None) -> Path:
    path = root / dataset / symbol / f"{month}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"parquet-stub")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _old_mtime() -> float:
    return time.mktime(pd.Timestamp("2024-01-10T00:00:00Z").to_pydatetime().timetuple())


def test_blocked_without_backup_status(tmp_path: Path) -> None:
    target = _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    report = prune_backed_up_archive(tmp_path, status=None, now=_NOW)
    assert report == ArchivePruneReport(prune_blocked=True, blocked_reason="status_missing", pruned_files=0, kept_files=0)
    assert target.exists()


def test_stale_backup_blocks(tmp_path: Path) -> None:
    target = _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    stale = _status(finished=_NOW - pd.Timedelta(hours=80), started=_NOW - pd.Timedelta(hours=81))
    report = prune_backed_up_archive(tmp_path, status=stale, now=_NOW)
    assert report.prune_blocked
    assert report.blocked_reason == "status_stale"
    assert target.exists()


def test_only_backed_up_old_months_pruned(tmp_path: Path) -> None:
    for month in ("202403", "202404", "202405", "202406"):
        _partition(tmp_path, "metrics", "BTCUSDT", month, mtime=_old_mtime())
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW, keep_days=45)
    assert not report.prune_blocked
    assert report.pruned_files == 2
    assert report.kept_files == 2
    assert not (tmp_path / "metrics" / "BTCUSDT" / "202403.parquet").exists()
    assert not (tmp_path / "metrics" / "BTCUSDT" / "202404.parquet").exists()
    assert (tmp_path / "metrics" / "BTCUSDT" / "202405.parquet").exists()
    assert (tmp_path / "metrics" / "BTCUSDT" / "202406.parquet").exists()


def test_modified_after_backup_is_kept(tmp_path: Path) -> None:
    fresh_mtime = time.mktime(pd.Timestamp("2024-06-10T00:00:00Z").to_pydatetime().timetuple())
    target = _partition(tmp_path, "bookDepth", "ETHUSDT", "202403", mtime=fresh_mtime)
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert report.pruned_files == 0
    assert target.exists()


def test_ledger_and_status_never_pruned(tmp_path: Path) -> None:
    coverage = tmp_path / "_coverage" / "metrics.jsonl"
    coverage.parent.mkdir(parents=True, exist_ok=True)
    coverage.write_text("", encoding="utf-8")
    os.utime(coverage, (_old_mtime(), _old_mtime()))
    status_dir = tmp_path / "_status"
    status_dir.mkdir(parents=True, exist_ok=True)
    beat = status_dir / "collect_heartbeat.json"
    beat.write_text("{}\n", encoding="utf-8")
    victim = _partition(tmp_path, "aggTrades", "BTCUSDT", "202403", mtime=_old_mtime())
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert not victim.exists()
    assert report.pruned_files == 1
    assert coverage.exists()
    assert beat.exists()


def test_empty_symbol_dir_removed_but_root_kept(tmp_path: Path) -> None:
    _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert not (tmp_path / "metrics" / "BTCUSDT").exists()
    assert (tmp_path / "metrics").is_dir()


def test_keep_days_floor(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="keep_days"):
        prune_backed_up_archive(tmp_path, status=_status(), now=_NOW, keep_days=10)


@pytest.mark.parametrize("stamp", ["2024-03-31T23:59:59Z", "2024-01-31T23:59:59Z"])
def test_previous_calendar_month_always_kept(tmp_path: Path, stamp: str) -> None:
    now = pd.Timestamp(stamp)
    previous = now.replace(day=1) - pd.Timedelta(days=1)
    target = _partition(tmp_path, "metrics", "BTCUSDT", previous.strftime("%Y%m"), mtime=1.0)
    report = prune_backed_up_archive(
        tmp_path, status=_status(started=now - pd.Timedelta(hours=2), finished=now - pd.Timedelta(hours=1)),
        now=now, keep_days=31,
    )
    assert report.pruned_files == 0
    assert target.exists()


def test_exact_retention_boundary_kept(tmp_path: Path) -> None:
    target = _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    now = pd.Timestamp("2024-05-16T00:00:00Z")
    status = _status(started=now - pd.Timedelta(hours=2), finished=now - pd.Timedelta(hours=1))
    report = prune_backed_up_archive(tmp_path, status=status, now=now, keep_days=45)
    assert report.pruned_files == 0
    assert target.exists()


def test_slice_dataset_pruned(tmp_path: Path) -> None:
    target = _partition(tmp_path, "aggTrades_slice", "BTCUSDT", "202403", mtime=_old_mtime())
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW, keep_days=45)
    assert report.pruned_files == 1
    assert not target.exists()


def test_malformed_filename_kept(tmp_path: Path) -> None:
    target = _partition(tmp_path, "metrics", "BTCUSDT", "notes", mtime=_old_mtime())
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert report.pruned_files == 0
    assert target.exists()


def test_december_rollover_pruned(tmp_path: Path) -> None:
    target = _partition(tmp_path, "metrics", "BTCUSDT", "202312", mtime=_old_mtime())
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW, keep_days=45)
    assert report.pruned_files == 1
    assert not target.exists()


def test_nested_file_kept(tmp_path: Path) -> None:
    target = tmp_path / "metrics" / "BTCUSDT" / "extra" / "202403.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"parquet-stub")
    os.utime(target, (_old_mtime(), _old_mtime()))
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert report.pruned_files == 0
    assert target.exists()


def test_stat_failure_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Any

    target = _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    real_stat = Path.stat

    def _fail(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.suffix == ".parquet":
            raise OSError("injected")
        return real_stat(self, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "stat", _fail)
        with pytest.raises(OSError, match="injected"):
            prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert target.exists()


def test_unlink_failure_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Any

    target = _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())

    def _fail(self: Path, *args: Any, **kwargs: Any) -> Any:
        raise OSError("injected")

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", _fail)
        with pytest.raises(OSError, match="injected"):
            prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert target.exists()


def test_top_level_file_kept(tmp_path: Path) -> None:
    stray = tmp_path / "metrics" / "202403.parquet"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"parquet-stub")
    os.utime(stray, (_old_mtime(), _old_mtime()))
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert report.pruned_files == 0
    assert stray.exists()


def test_rmdir_failure_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Any

    _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    real_rmdir = Path.rmdir

    def _fail(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "BTCUSDT":
            raise OSError("injected")
        return real_rmdir(self, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "rmdir", _fail)
        with pytest.raises(OSError, match="injected"):
            prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert (tmp_path / "metrics" / "BTCUSDT").is_dir()


def _old_partition_cov(root, dataset: str, symbol: str, month: str, *, mtime: float):
    import os as _os

    path = root / dataset / symbol / f"{month}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"parquet-stub")
    _os.utime(path, (mtime, mtime))
    return path


def test_prune_keeps_months_with_retryable_days(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd

    from src.market_data.public_archive import store as store_mod
    from src.market_data.public_archive import catalog

    now = pd.Timestamp("2024-06-15T12:00:00Z")
    monkeypatch.setattr(catalog, "ARCHIVE_RETRY_HORIZON_DAYS", 120)
    recent = pd.Timestamp("2024-03-15").date()
    target = _old_partition_cov(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    store_mod.append_coverage(
        tmp_path,
        store_mod.CoverageRow(
            dataset="metrics",
            symbol="ETHUSDT",
            day=recent,
            status="failed",
            raw_sha256=None,
            rows=0,
            recorded_at=now - pd.Timedelta(hours=1),
            detail="other",
        ),
    )
    store_mod.append_coverage(
        tmp_path,
        store_mod.CoverageRow(
            dataset="metrics",
            symbol="BTCUSDT",
            day=recent,
            status="failed",
            raw_sha256=None,
            rows=0,
            recorded_at=now - pd.Timedelta(hours=1),
            detail="boom",
        ),
    )
    status = _status(
        started=now - pd.Timedelta(hours=2),
        finished=now - pd.Timedelta(hours=1),
    )
    report = prune_backed_up_archive(tmp_path, status=status, now=now, keep_days=31)
    assert target.exists()
    assert report.pruned_files == 0


def test_corrupt_coverage_prevents_all_pruning(tmp_path: Path) -> None:
    from src.common.errors import DataIntegrityError

    target = _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    ledger = tmp_path / "_coverage" / "aggTrades.jsonl"
    ledger.parent.mkdir()
    ledger.write_text("{}\n", encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="malformed coverage"):
        prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert target.exists()


def test_retryable_day_does_not_protect_other_month(tmp_path: Path) -> None:
    from src.market_data.public_archive import store

    target = _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    store.append_coverage(tmp_path, store.CoverageRow(
        dataset="metrics", symbol="BTCUSDT", day=_NOW.date(), status="failed",
        raw_sha256=None, rows=0, recorded_at=_NOW, detail="retry",
    ))
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert report.pruned_files == 1
    assert not target.exists()


def test_prune_reports_newly_sealed_months(tmp_path: Path) -> None:
    import pandas as pd

    from src.market_data.public_archive import store as store_mod
    from src.market_data.public_archive.store import sealed_months

    now = pd.Timestamp("2024-06-15T12:00:00Z")
    for month in ("202403", "202404"):
        _old_partition_cov(tmp_path, "metrics", "BTCUSDT", month, mtime=_old_mtime())
        for day_num in (5, 6):
            day = pd.Timestamp(f"{month[:4]}-{month[4:]}-{day_num:02d}").date()
            store_mod.append_coverage(
                tmp_path,
                store_mod.CoverageRow(
                    dataset="metrics",
                    symbol="BTCUSDT",
                    day=day,
                    status="ok",
                    raw_sha256="0" * 64,
                    rows=1,
                    recorded_at=now - pd.Timedelta(days=30),
                    detail=None,
                ),
            )
    before = sealed_months(tmp_path, "metrics", store_mod.load_coverage(tmp_path, "metrics"))
    assert before == frozenset()
    report = prune_backed_up_archive(tmp_path, status=_status(), now=now, keep_days=45)
    assert report.pruned_files == 2
    assert report.sealed_after == 2
    after = sealed_months(tmp_path, "metrics", store_mod.load_coverage(tmp_path, "metrics"))
    assert len(after) == 2


def test_failed_day_of_any_age_keeps_its_month(tmp_path: Path) -> None:
    from src.market_data.public_archive import store

    target = _partition(tmp_path, "aggTrades", "BTCUSDT", "202403", mtime=_old_mtime())
    slice_target = _partition(tmp_path, "aggTrades_slice", "BTCUSDT", "202403", mtime=_old_mtime())
    other = _partition(tmp_path, "aggTrades", "BTCUSDT", "202402", mtime=_old_mtime())
    store.append_coverage(tmp_path, store.CoverageRow(
        dataset="aggTrades", symbol="BTCUSDT", day=pd.Timestamp("2024-03-05").date(), status="failed",
        raw_sha256=None, rows=0, recorded_at=_NOW, detail="checksum",
    ))
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert target.exists()
    assert slice_target.exists()
    assert not other.exists()
    assert report.pruned_files == 1


def test_pending_backfill_job_range_is_never_pruned(tmp_path: Path) -> None:
    from datetime import date

    from src.market_data.public_archive import jobs

    inside = _partition(tmp_path, "metrics", "ETHUSDT", "202402", mtime=_old_mtime())
    edge = _partition(tmp_path, "metrics", "ETHUSDT", "202403", mtime=_old_mtime())
    outside = _partition(tmp_path, "metrics", "ETHUSDT", "202401", mtime=_old_mtime())
    other_dataset = _partition(tmp_path, "bookDepth", "ETHUSDT", "202402", mtime=_old_mtime())
    jobs.enqueue_backfill(tmp_path, jobs.BackfillJob(
        "metrics-2024-02-10-2024-03-01-20240601T000000Z", "metrics", date(2024, 2, 10), date(2024, 3, 1),
        "/c", None, None, _NOW,
    ))
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert inside.exists()
    assert edge.exists()
    assert not outside.exists()
    assert not other_dataset.exists()
    assert report.pruned_files == 2


def test_finished_backfill_job_no_longer_protects(tmp_path: Path) -> None:
    from datetime import date

    from src.market_data.public_archive import jobs

    target = _partition(tmp_path, "metrics", "ETHUSDT", "202402", mtime=_old_mtime())
    job = jobs.BackfillJob(
        "metrics-2024-02-01-2024-02-29-20240601T000000Z", "metrics", date(2024, 2, 1), date(2024, 2, 29),
        "/c", None, None, _NOW,
    )
    jobs.enqueue_backfill(tmp_path, job)
    jobs.finish_job(tmp_path, job.job_id, summary={"ok": 1})
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert not target.exists()
    assert report.pruned_files == 1


def test_malformed_pending_job_blocks_pruning(tmp_path: Path) -> None:
    from src.common.errors import DataIntegrityError

    target = _partition(tmp_path, "metrics", "BTCUSDT", "202403", mtime=_old_mtime())
    pending = tmp_path / "_jobs" / "pending"
    pending.mkdir(parents=True)
    (pending / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(DataIntegrityError):
        prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)
    assert target.exists()


def _raw_file(root: Path, dataset: str, symbol: str, name: str, *, mtime: float | None = None) -> Path:
    path = root / "raw" / dataset / symbol / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"raw-stub")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_raw_partitions_pruned_only_after_backup(tmp_path: Path, dormant_raw_tier) -> None:
    monthly = _raw_file(tmp_path, "aggTrades", "BTCUSDT", "202403.parquet", mtime=_old_mtime())
    daily = _raw_file(tmp_path, "metrics", "BTCUSDT", "2024-03-05.csv.zst", mtime=_old_mtime())
    recent = _raw_file(tmp_path, "metrics", "BTCUSDT", "2024-06-10.csv.zst", mtime=_old_mtime())
    fresh = _raw_file(tmp_path, "bookDepth", "BTCUSDT", "2024-03-05.csv.zst", mtime=time.mktime(
        pd.Timestamp("2024-06-10T00:00:00Z").to_pydatetime().timetuple()
    ))
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW, keep_days=45)
    assert not report.prune_blocked
    assert not monthly.exists()
    assert not daily.exists()
    assert recent.exists()
    assert fresh.exists()
    assert report.pruned_files == 2


def test_leftover_raw_untouched(tmp_path: Path) -> None:
    from src.market_data.public_archive import store

    old_monthly = _raw_file(tmp_path, "aggTrades", "BTCUSDT", "202403.parquet", mtime=_old_mtime())
    old_daily = _raw_file(tmp_path, "metrics", "BTCUSDT", "2024-03-05.csv.zst", mtime=_old_mtime())
    _ok_day(tmp_path, "aggTrades", "2024-03-05", raw_tier=True)

    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)

    assert old_monthly.exists()
    assert old_daily.exists()
    assert report.pruned_files == 0
    coverage = store.load_coverage(tmp_path, "aggTrades")
    assert ("raw", "BTCUSDT", "202403") not in store.sealed_months(tmp_path, "aggTrades", coverage)


def test_raw_partition_kept_when_modified_after_backup(tmp_path: Path, dormant_raw_tier) -> None:
    target = _raw_file(tmp_path, "aggTrades", "BTCUSDT", "202403.parquet")
    report = prune_backed_up_archive(tmp_path, status=_status(finished=_NOW - pd.Timedelta(hours=1)), now=_NOW)
    assert target.exists()
    assert report.pruned_files == 0


def _raw_only_job(root: Path, dataset: str) -> None:
    from datetime import date

    from src.market_data.public_archive import jobs

    jobs.enqueue_backfill(root, jobs.BackfillJob(
        f"{dataset}-2024-01-01-2024-04-30-20240601T000000Z", dataset, date(2024, 1, 1), date(2024, 4, 30),
        "/c", None, None, _NOW, raw_only=True,
    ))


def _ok_day(root: Path, dataset: str, day: str, *, raw_tier: bool) -> None:
    from src.market_data.public_archive import store

    store.append_coverage(root, store.CoverageRow(
        dataset=dataset, symbol="BTCUSDT", day=pd.Timestamp(day).date(), status="ok", raw_sha256="0" * 64,
        rows=1, recorded_at=_NOW - pd.Timedelta(days=30), detail=None, raw_tier=raw_tier,
    ))


def test_raw_only_job_does_not_hold_derived_months(tmp_path: Path, dormant_raw_tier) -> None:
    # Given: a pending raw-only aggTrades job spanning 2024-01..04 and an old backed-up derived partition
    derived = _partition(tmp_path, "aggTrades", "BTCUSDT", "202402", mtime=_old_mtime())
    _raw_only_job(tmp_path, "aggTrades")

    # When
    report = prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)

    # Then: raw-only jobs never write derived files, so the derived month is pruned
    assert not derived.exists()
    assert report.pruned_files == 1


def test_raw_only_job_holds_only_months_still_missing_raw(tmp_path: Path, dormant_raw_tier) -> None:
    # Given: Feb raw is complete, Mar still has an ok day without a raw tier
    _raw_only_job(tmp_path, "aggTrades")
    _ok_day(tmp_path, "aggTrades", "2024-02-05", raw_tier=True)
    _ok_day(tmp_path, "aggTrades", "2024-03-05", raw_tier=True)
    _ok_day(tmp_path, "aggTrades", "2024-03-06", raw_tier=False)
    done = _raw_file(tmp_path, "aggTrades", "BTCUSDT", "202402.parquet", mtime=_old_mtime())
    owing = _raw_file(tmp_path, "aggTrades", "BTCUSDT", "202403.parquet", mtime=_old_mtime())

    # When
    prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)

    # Then: the finished month is freed; the month that will still receive raw days stays local
    assert not done.exists()
    assert owing.exists()


def test_raw_only_job_holds_per_symbol_not_whole_month(tmp_path: Path, dormant_raw_tier) -> None:
    # Given: in March, BTCUSDT raw is complete while ETHUSDT still owes a raw day
    from src.market_data.public_archive import store

    _raw_only_job(tmp_path, "aggTrades")
    _ok_day(tmp_path, "aggTrades", "2024-03-05", raw_tier=True)
    store.append_coverage(tmp_path, store.CoverageRow(
        dataset="aggTrades", symbol="ETHUSDT", day=pd.Timestamp("2024-03-05").date(), status="ok",
        raw_sha256="0" * 64, rows=1, recorded_at=_NOW - pd.Timedelta(days=30), detail=None, raw_tier=False,
    ))
    btc = _raw_file(tmp_path, "aggTrades", "BTCUSDT", "202403.parquet", mtime=_old_mtime())
    eth = _raw_file(tmp_path, "aggTrades", "ETHUSDT", "202403.parquet", mtime=_old_mtime())

    # When
    prune_backed_up_archive(tmp_path, status=_status(), now=_NOW)

    # Then: raw files are per symbol-month, so only the symbol still being written is kept
    assert not btc.exists()
    assert eth.exists()
