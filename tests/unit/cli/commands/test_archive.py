from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.cli.commands.archive import add_archive_commands
from src.cli.main import build_root_parser
from src.market_data.public_archive.catalog import TAPE_SLICE_HOURS, daily_key
from src.market_data.public_archive.store import load_coverage

_METRICS_HEADER = (
    "create_time,symbol,sum_open_interest,sum_open_interest_value,"
    "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
    "count_long_short_ratio,sum_taker_long_short_vol_ratio"
)


def _zip_csv(body: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("data.csv", body)
    return buffer.getvalue()


class FakeDownloader:
    def __init__(self, symbols: list[str], days: list[date], *, corrupt: set[date] | None = None) -> None:
        self.keys: list[str] = []
        self.blobs: dict[str, bytes] = {}
        self.fetch_calls: list[str] = []
        for symbol in symbols:
            for day in days:
                stamp = pd.Timestamp(day, tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
                payload = _zip_csv(f"{_METRICS_HEADER}\n{stamp},{symbol},1,2,3,4,5,6\n")
                key = daily_key("metrics", symbol, day)
                stripped = key.removeprefix("data/futures/um/")
                digest = hashlib.sha256(payload).hexdigest()
                if corrupt and day in corrupt:
                    digest = "0" * 64
                self.keys.extend([key, key + ".CHECKSUM"])
                self.blobs[stripped] = payload
                self.blobs[stripped + ".CHECKSUM"] = f"{digest}  {key}\n".encode()
                agg_key = daily_key("aggTrades", symbol, day)
                self.keys.extend([agg_key, agg_key + ".CHECKSUM"])

    def list_object_keys(self, *, prefix: str, timeout: int | None = None) -> list[str] | None:
        del timeout
        return [k for k in self.keys if k.startswith(prefix)]

    def list_symbols_from_s3_xml_listing(self, **kwargs: object) -> list[str]:
        del kwargs
        return ["BTCUSDT"]
    def fetch_archive_bytes(self, *parts: str) -> bytes | None:
        key = "/".join(parts)
        self.fetch_calls.append(key)
        return self.blobs.get(key)

    def list_all_symbols(self, **kwargs: object) -> list[str]:
        del kwargs
        return ["BTCUSDT"]


def _collect_ns(tmp_path: Path, argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_archive_commands(parser)
    ns = parser.parse_args([*argv, "--root", str(tmp_path)])
    return ns


def test_slice_hours_default_follows_catalog_constant() -> None:
    parser = argparse.ArgumentParser()
    add_archive_commands(parser)
    assert parser.parse_args(["collect"]).slice_hours == list(TAPE_SLICE_HOURS)


def test_dry_run_default_writes_nothing(tmp_path: Path) -> None:
    days = [date(2024, 1, 15), date(2024, 1, 16)]
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "BTCUSDT",
        "--start", "2024-01-15", "--end", "2024-01-16",
    ])
    ns.downloader = FakeDownloader(["BTCUSDT"], days)
    ns.handler(ns)
    assert list(tmp_path.iterdir()) == []
    assert ns.downloader.fetch_calls == []


def test_exit_code_reflects_failures(tmp_path: Path) -> None:
    days = [date(2024, 1, 15), date(2024, 1, 16)]
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "BTCUSDT",
        "--start", "2024-01-15", "--end", "2024-01-16", "--execute",
    ])
    ns.downloader = FakeDownloader(["BTCUSDT"], days, corrupt={date(2024, 1, 16)})
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 3
    coverage = load_coverage(tmp_path, "metrics")
    assert coverage[("BTCUSDT", days[0])].status == "ok"
    assert coverage[("BTCUSDT", days[1])].status == "failed"


def test_execute_success_exits_zero(tmp_path: Path) -> None:
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "BTCUSDT",
        "--start", "2024-01-15", "--end", "2024-01-15", "--execute",
    ])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    ns.handler(ns)
    assert (tmp_path / "metrics" / "BTCUSDT" / "202401.parquet").exists()


def test_execute_removes_staging_left_by_killed_run(tmp_path: Path) -> None:
    stale = tmp_path / ".archive-killed"
    (stale / "derived.backup").mkdir(parents=True)
    keep = tmp_path / ".archive-note"
    keep.write_text("not a staging dir", encoding="utf-8")
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "BTCUSDT",
        "--start", "2024-01-15", "--end", "2024-01-15", "--execute",
    ])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    ns.handler(ns)
    assert not stale.exists()
    assert keep.exists()
    assert (tmp_path / "metrics" / "BTCUSDT" / "202401.parquet").exists()


def test_aggtrades_uses_bucket_universe(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    days = [date(2024, 1, 15), date(2024, 1, 16)]

    class _Universe(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            del kwargs
            return ["BTCUSDT", "ETHUSDT", "AAVUSDT", "BTCUSDT_250627"]

    downloader = _Universe(["BTCUSDT", "ETHUSDT", "AAVUSDT"], days)
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "aggTrades", "--symbols", "all", "--no-mask",
        "--start", "2024-01-15", "--end", "2024-01-16",
    ])
    ns.downloader = downloader
    ns.handler(ns)
    out = capsys.readouterr().out
    assert "plan dataset=aggTrades symbols=3 days=6" in out
    assert "roster" not in out
    assert not (tmp_path / "_roster").exists()


def test_roster_command_removed(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    add_archive_commands(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["roster", "--root", str(tmp_path)])


def test_explicit_symbols_pass_through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.market_data.public_archive import service

    captured: dict[str, list[str]] = {}

    def capture(*args: object, **kwargs: object) -> list:
        symbols = kwargs["symbols"]  # type: ignore[index]
        captured.update(symbols)  # type: ignore[arg-type]
        return []

    monkeypatch.setattr(service, "plan_collection", capture)
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "all", "--symbols", "BTCUSDT,ETHUSDT"])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    ns.handler(ns)
    assert captured == {
        "metrics": ["BTCUSDT", "ETHUSDT"],
        "bookDepth": ["BTCUSDT", "ETHUSDT"],
        "aggTrades": ["BTCUSDT", "ETHUSDT"],
    }


def test_aggtrades_listing_failure_exits_two(tmp_path: Path) -> None:
    class _Empty(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            del kwargs
            return []

    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "aggTrades", "--symbols", "all", "--no-mask",
        "--start", "2024-01-15", "--end", "2024-01-16",
    ])
    ns.downloader = _Empty(["BTCUSDT"], [date(2024, 1, 15)])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2


@pytest.mark.parametrize("failure", ["none", "exception"])
def test_universe_listing_errors_fail_closed(tmp_path: Path, failure: str) -> None:
    class _Broken(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str] | None:
            if failure == "exception":
                raise OSError("listing unavailable")
            return None

    ns = _collect_ns(tmp_path, ["collect", "--dataset", "all", "--no-mask", "--execute"])
    ns.downloader = _Broken([], [])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2
    assert ns.downloader.fetch_calls == []
    assert set(tmp_path.iterdir()) == {tmp_path / "_status"}
    assert set((tmp_path / "_status").iterdir()) == {tmp_path / "_status" / "archive.lock"}


def test_archive_registered_in_main(tmp_path: Path) -> None:
    parser = build_root_parser([])
    ns = parser.parse_args(["archive", "status", "--root", str(tmp_path)])
    assert callable(ns.handler)
    ns.handler(ns)


def test_root_and_downloader_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.cli.commands import archive as archive_mod

    monkeypatch.setattr("src.common.paths.PUBLIC_ARCHIVE_DIR", tmp_path / "default_root")

    class _StubDownloader:
        pass

    monkeypatch.setattr(
        "src.market_data.binance.vision.BinanceVisionDownloader", _StubDownloader
    )
    ns = argparse.Namespace(root=None, downloader=None)
    assert archive_mod._root(ns) == tmp_path / "default_root"
    assert isinstance(archive_mod._downloader(ns), _StubDownloader)
    assert archive_mod._downloader(argparse.Namespace(downloader="fake")) == "fake"


def test_collect_planning_failure_exits_two(tmp_path: Path) -> None:
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "BTCUSDT",
        "--start", "2024-01-15", "--end", "2024-01-16",
    ])

    class _Failing(FakeDownloader):
        def list_object_keys(self, *, prefix: str, timeout: int | None = None) -> list[str] | None:
            del prefix, timeout
            return None

    ns.downloader = _Failing(["BTCUSDT"], [date(2024, 1, 15)])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2


def test_collect_symbols_all_and_status(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "all", "--no-mask",
        "--start", "2024-01-15", "--end", "2024-01-15", "--execute",
    ])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    ns.handler(ns)
    status_ns = _collect_ns(tmp_path, ["status"])
    status_ns.handler(status_ns)
    out = capsys.readouterr().out
    assert "status dataset=metrics symbols=1" in out
    assert "heartbeat ts=" in out


def test_collect_uses_listing_fallback(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    inner = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])

    class _Fallback:
        def list_object_keys(self, *, prefix: str, timeout: int | None = None) -> list[str] | None:
            return inner.list_object_keys(prefix=prefix, timeout=timeout)

        def fetch_archive_bytes(self, *parts: str) -> bytes | None:
            return inner.fetch_archive_bytes(*parts)

        def list_symbols_from_s3_xml_listing(self, **kwargs: object) -> list[str]:
            del kwargs
            return ["BTCUSDT"]

    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "all", "--no-mask",
        "--start", "2024-01-15", "--end", "2024-01-15",
    ])
    ns.downloader = _Fallback()
    ns.handler(ns)
    assert "plan dataset=metrics symbols=1 days=1" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_collect_empty_universe_exits_two(tmp_path: Path) -> None:
    class _Empty(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            del kwargs
            return []

    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "all", "--no-mask",
        "--start", "2024-01-15", "--end", "2024-01-15",
    ])
    ns.downloader = _Empty(["BTCUSDT"], [date(2024, 1, 15)])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2


def test_each_dataset_uses_its_bucket_universe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.market_data.public_archive import service

    captured = {}

    class _Listed(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            prefix = str(kwargs["dataset_prefix"])
            return ["DELISTEDUSDT"] if "metrics" in prefix else ["DEPTHUSDT"]

    def capture(*args, **kwargs):
        captured.update(kwargs["symbols"])
        return []

    monkeypatch.setattr(service, "plan_collection", capture)
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "all", "--no-mask"])
    ns.downloader = _Listed([], [])
    ns.handler(ns)
    assert captured == {
        "metrics": ["DELISTEDUSDT"],
        "bookDepth": ["DEPTHUSDT"],
        "aggTrades": ["DEPTHUSDT"],
    }


def _prune_ns(tmp_path: Path, argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_archive_commands(parser)
    return parser.parse_args([*argv, "--root", str(tmp_path)])


def _write_status(path: Path) -> None:
    import json

    finished = pd.Timestamp.now(tz="UTC")
    started = finished - pd.Timedelta(hours=1)
    path.write_text(
        json.dumps({"started_at": started.isoformat(), "finished_at": finished.isoformat(), "rc": 0}),
        encoding="utf-8",
    )


def _old_partition(root: Path) -> Path:
    import os
    import time

    target = root / "metrics" / "BTCUSDT" / "202401.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"parquet-stub")
    old = time.mktime(pd.Timestamp("2024-01-10T00:00:00Z").to_pydatetime().timetuple())
    os.utime(target, (old, old))
    return target


def test_prune_prunes_and_prints_json(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import json

    target = _old_partition(tmp_path)
    status_file = tmp_path / "last_success.json"
    _write_status(status_file)
    ns = _prune_ns(tmp_path, ["prune", "--backup-status", str(status_file)])
    ns.handler(ns)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["prune_blocked"] is False
    assert payload["pruned_files"] == 1
    assert not target.exists()


def test_prune_blocked_without_status_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import json

    target = _old_partition(tmp_path)
    ns = _prune_ns(tmp_path, ["prune", "--backup-status", str(tmp_path / "missing.json")])
    ns.handler(ns)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["prune_blocked"] is True
    assert payload["blocked_reason"] == "status_missing"
    assert target.exists()


def test_prune_io_error_exits_four(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(self: Path, *args: object, **kwargs: object) -> None:
        raise OSError("injected")

    target = _old_partition(tmp_path)
    monkeypatch.setattr(Path, "unlink", _boom)
    status_file = tmp_path / "last_success.json"
    _write_status(status_file)
    ns = _prune_ns(tmp_path, ["prune", "--backup-status", str(status_file)])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 4
    assert target.exists()


def test_prune_default_mount_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.cli.commands import archive as archive_mod

    assert Path("/app/backup_status/last_archive_success.json") == archive_mod.ARCHIVE_BACKUP_MOUNT
    status_file = tmp_path / "last_archive_success.json"
    _write_status(status_file)
    monkeypatch.setattr(archive_mod, "ARCHIVE_BACKUP_MOUNT", status_file)
    target = _old_partition(tmp_path)
    ns = _prune_ns(tmp_path, ["prune"])
    ns.handler(ns)
    assert not target.exists()


def test_prune_default_repo_status_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    import json

    from src.cli.commands import archive as archive_mod

    monkeypatch.setattr(archive_mod, "ARCHIVE_BACKUP_MOUNT", tmp_path / "absent.json")
    monkeypatch.setattr("src.common.paths.BASE_DIR", tmp_path / "empty_base")
    target = _old_partition(tmp_path)
    ns = _prune_ns(tmp_path, ["prune"])
    ns.handler(ns)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["prune_blocked"] is True
    assert target.exists()


def test_prune_reads_archive_marker_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import json

    from src.cli.commands import archive as archive_mod

    monkeypatch.setattr(archive_mod, "ARCHIVE_BACKUP_MOUNT", tmp_path / "absent.json")
    base = tmp_path / "repo_base"
    status_file = base / "deploy" / "backup" / "status" / "last_archive_success.json"
    status_file.parent.mkdir(parents=True)
    _write_status(status_file)
    monkeypatch.setattr("src.common.paths.BASE_DIR", base)
    target = _old_partition(tmp_path)
    ns = _prune_ns(tmp_path, ["prune"])
    ns.handler(ns)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["prune_blocked"] is False
    assert not target.exists()


def test_prune_ignores_live_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import json

    from src.cli.commands import archive as archive_mod

    monkeypatch.setattr(archive_mod, "ARCHIVE_BACKUP_MOUNT", tmp_path / "absent.json")
    base = tmp_path / "repo_base"
    live_marker = base / "deploy" / "backup" / "status" / "last_success.json"
    live_marker.parent.mkdir(parents=True)
    _write_status(live_marker)
    monkeypatch.setattr("src.common.paths.BASE_DIR", base)
    target = _old_partition(tmp_path)
    ns = _prune_ns(tmp_path, ["prune"])
    ns.handler(ns)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["prune_blocked"] is True
    assert payload["blocked_reason"] == "status_missing"
    assert target.exists()


@pytest.mark.parametrize(("flag", "start", "days"), [("1", None, 1), ("0", None, 2), ("1", "2024-01-01", 2)])
def test_collect_incremental_env_and_explicit_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    flag: str, start: str | None, days: int,
) -> None:
    monkeypatch.setenv("ARCHIVE_INCREMENTAL", flag)
    argv = ["collect", "--dataset", "metrics", "--symbols", "BTCUSDT", "--end", "2024-01-31"]
    if start is not None:
        argv.extend(["--start", start])
    ns = _collect_ns(tmp_path, argv)
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 1), date(2024, 1, 20)])
    ns.handler(ns)
    assert f"days={days} files={days}" in capsys.readouterr().out
    assert ns.downloader.fetch_calls == []


def _mask_census(symbols: list[str], periods: int = 1500) -> tuple:
    index = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=periods, freq="D", tz="UTC"), tz="UTC")
    close = pd.DataFrame(dict.fromkeys(symbols, 100.0), index=index, dtype="float64")
    qv = pd.DataFrame(dict.fromkeys(symbols, 10_000_000.0), index=index, dtype="float64")
    return close, qv


def _patch_census(monkeypatch: pytest.MonkeyPatch, symbols: list[str]) -> None:
    close, qv = _mask_census(symbols)

    def fake_census(path):
        del path
        return close, qv

    import src.market_data.public_archive.mask as mask_mod

    monkeypatch.setattr(mask_mod, "load_daily_census", fake_census)


def test_all_means_default_datasets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    _patch_census(monkeypatch, ["BTCUSDT"])
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "all", "--end", "2024-01-16"])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15), date(2024, 1, 16)])
    ns.handler(ns)
    out = capsys.readouterr().out
    assert "plan dataset=metrics" in out
    assert "plan dataset=bookDepth" in out
    assert "plan dataset=aggTrades" in out


def test_collect_all_schedules_aggtrades_with_tape_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.cli.commands import archive as archive_mod
    from src.market_data.public_archive.service import CollectionPlan

    symbols = ["BTCUSDT", "ETHUSDT"]
    days = [date(2024, 1, 15), date(2024, 1, 16)]
    _patch_census(monkeypatch, symbols)
    monkeypatch.delenv("ARCHIVE_INCREMENTAL", raising=False)
    captured: list[CollectionPlan] = []

    class _Universe(FakeDownloader):
        def __init__(self) -> None:
            super().__init__(symbols, days)
            self.keys.extend(daily_key("bookDepth", symbol, day) for symbol in symbols for day in days)

        def list_all_symbols(self, **kwargs: object) -> list[str]:
            del kwargs
            return list(symbols)

    def capture(
        root: Path, datasets: list[str], plans: list[CollectionPlan],
        allowed: dict[str, dict[str, frozenset[date]]] | None,
        census_span: object = None,
    ) -> None:
        captured.extend(plans)

    monkeypatch.setattr(archive_mod, "_print_plan", capture)
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "all", "--end", "2024-01-16"])
    ns.downloader = _Universe()
    ns.handler(ns)

    assert [(plan.dataset, plan.symbol) for plan in captured] == [
        (dataset, symbol) for dataset in ("metrics", "bookDepth", "aggTrades") for symbol in symbols
    ]
    for plan in captured:
        assert plan.days == tuple(days)
        if plan.dataset == "aggTrades":
            assert plan.slice_hours == TAPE_SLICE_HOURS
        else:
            assert plan.slice_hours is None
    assert ns.downloader.fetch_calls == []
    assert list(tmp_path.iterdir()) == []


def test_aggtrades_explicit_uses_breadth_thirty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.market_data.public_archive import service

    symbols = [f"S{i:02d}USDT" for i in range(35)]
    _patch_census(monkeypatch, symbols)
    captured: dict[str, object] = {}

    def capture(*args: object, **kwargs: object) -> list:
        captured.update(kwargs)  # type: ignore[arg-type]
        return []

    monkeypatch.setattr(service, "plan_collection", capture)
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "aggTrades", "--end", "2024-01-16"])
    class _Universe(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            return symbols

    ns.downloader = _Universe([], [])
    ns.handler(ns)
    allowed = captured["allowed"]
    assert set(allowed.keys()) == {"aggTrades"}
    assert captured["symbols"] == {"aggTrades": symbols[:30]}
    assert set(allowed["aggTrades"]) == set(symbols[:30])
    for days in allowed["aggTrades"].values():
        assert min(days) == date(2023, 1, 1)


def test_no_mask_reproduces_bucket_universe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.market_data.public_archive import service

    captured: dict[str, list[str]] = {}

    def capture(*args: object, **kwargs: object) -> list:
        captured.update(kwargs["symbols"])  # type: ignore[arg-type]
        return []

    monkeypatch.setattr(service, "plan_collection", capture)

    class _Universe(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            del kwargs
            return ["BTCUSDT", "ETHUSDT"]

    ns = _collect_ns(tmp_path, ["collect", "--dataset", "metrics", "--symbols", "all", "--no-mask"])
    ns.downloader = _Universe(["BTCUSDT"], [date(2024, 1, 15)])
    ns.handler(ns)
    assert captured == {"metrics": ["BTCUSDT", "ETHUSDT"]}


def test_missing_lake_exits_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.common.paths.FUTURES_DATA_DIR", tmp_path / "nolake")
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "metrics", "--end", "2024-01-16"])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_explicit_symbols_bypass_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    index = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC"), tz="UTC")
    close = pd.DataFrame({"BTCUSDT": 100.0}, index=index, dtype="float64")
    qv = pd.DataFrame({"BTCUSDT": 0.0}, index=index, dtype="float64")
    import src.market_data.public_archive.mask as mask_mod

    def fake_census(path):
        del path
        return close, qv

    monkeypatch.setattr(mask_mod, "load_daily_census", fake_census)
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--symbols", "BTCUSDT",
        "--start", "2024-01-15", "--end", "2024-01-16",
    ])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15), date(2024, 1, 16)])
    ns.handler(ns)
    assert "plan dataset=metrics symbols=1 days=2" in capsys.readouterr().out


def test_breadth_override_applies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.market_data.public_archive import service

    symbols = [f"S{i:02d}USDT" for i in range(15)]

    class _Universe(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            del kwargs
            return list(symbols)

    _patch_census(monkeypatch, symbols)
    seen: dict[str, set[str]] = {}

    def capture(*args: object, **kwargs: object) -> list:
        syms = kwargs["symbols"]  # type: ignore[index]
        seen.update({k: set(v) for k, v in syms.items()})
        return []

    monkeypatch.setattr(service, "plan_collection", capture)
    downloader = _Universe([], [])
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "metrics", "--end", "2024-01-16"])
    ns.downloader = downloader
    ns.handler(ns)
    default_set = set(seen.get("metrics", set()))
    ns2 = _collect_ns(tmp_path, ["collect", "--dataset", "metrics", "--end", "2024-01-16", "--breadth", "10"])
    ns2.downloader = downloader
    ns2.handler(ns2)
    assert seen.get("metrics", set()) <= default_set
    assert default_set == set(symbols)
    assert seen["metrics"] == set(symbols[:10])


def test_mask_empty_allowed_plans_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    import src.market_data.public_archive.mask as mask_mod

    close, qv = _mask_census(["BTCUSDT"])
    monkeypatch.setattr(mask_mod, "load_daily_census", lambda path: (close, qv * 0.0))
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "metrics", "--end", "2024-01-16"])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    ns.handler(ns)
    out = capsys.readouterr().out
    assert "plan dataset=metrics symbols=0 days=0 files=0" in out
    assert "mask_symbols=0 allowed_days=0 missing_days=0" in out


def test_mask_summary_excludes_symbols_missing_from_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    _patch_census(monkeypatch, ["BTCUSDT", "ETHUSDT"])
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--start", "2024-01-15", "--end", "2024-01-16",
    ])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15), date(2024, 1, 16)])
    ns.handler(ns)
    assert "mask_symbols=1 allowed_days=2 missing_days=2" in capsys.readouterr().out


def test_masked_bucket_failure_exits_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    _patch_census(monkeypatch, ["BTCUSDT"])

    class _Broken(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str] | None:
            return None

    ns = _collect_ns(tmp_path, ["collect", "--dataset", "all", "--execute", "--end", "2024-01-16"])
    ns.downloader = _Broken([], [])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2
    assert "status=LISTING_FAILED" in capsys.readouterr().out
    assert ns.downloader.fetch_calls == []
    assert set(tmp_path.iterdir()) == {tmp_path / "_status"}
    assert set((tmp_path / "_status").iterdir()) == {tmp_path / "_status" / "archive.lock"}


def test_collect_exits_75_when_busy(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from src.market_data.public_archive import store as store_mod

    days = [date(2024, 1, 15)]
    ns = _collect_ns(
        tmp_path,
        [
            "collect", "--dataset", "metrics", "--symbols", "BTCUSDT",
            "--start", "2024-01-15", "--end", "2024-01-15", "--execute",
            "--lock-wait-s", "0",
        ],
    )
    ns.downloader = FakeDownloader(["BTCUSDT"], days)
    with store_mod.archive_lock(tmp_path, wait_s=0, holder="other"), pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 75
    assert "status=BUSY" in capsys.readouterr().out
    assert list((tmp_path / "_coverage").glob("*")) == [] if (tmp_path / "_coverage").exists() else True


def test_dry_run_ignores_lock(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from src.market_data.public_archive import store as store_mod

    ns = _collect_ns(
        tmp_path,
        ["collect", "--dataset", "metrics", "--symbols", "BTCUSDT",
         "--start", "2024-01-15", "--end", "2024-01-15"],
    )
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    with store_mod.archive_lock(tmp_path, wait_s=0, holder="other"):
        ns.handler(ns)
    assert "plan dataset=metrics" in capsys.readouterr().out


def test_prune_reports_busy_without_failing(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import json

    from src.market_data.public_archive import store as store_mod

    target = _old_partition(tmp_path)
    with store_mod.archive_lock(tmp_path, wait_s=0, holder="other"):
        ns = _prune_ns(tmp_path, ["prune", "--backup-status", str(tmp_path / "missing.json"), "--lock-wait-s", "0"])
        ns.handler(ns)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["prune_blocked"] is True
    assert payload["blocked_reason"] == "busy"
    assert target.exists()


def _short_census() -> tuple:
    index = pd.DatetimeIndex(pd.date_range("2025-08-22", "2026-10-25", freq="D", tz="UTC"), tz="UTC")
    close = pd.DataFrame({"BTCUSDT": 100.0}, index=index, dtype="float64")
    qv = pd.DataFrame({"BTCUSDT": 10_000_000.0}, index=index, dtype="float64")
    return close, qv


@pytest.mark.parametrize("incremental", ["0", "1"])
def test_collect_rejects_short_census(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    incremental: str,
) -> None:
    import src.market_data.public_archive.mask as mask_mod

    close, qv = _short_census()
    monkeypatch.setenv("ARCHIVE_INCREMENTAL", incremental)
    calls: list[str] = []

    def fake_census(path):
        del path
        return close, qv

    monkeypatch.setattr(mask_mod, "load_daily_census", fake_census)

    class _Tracking(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            calls.append("listing")
            return ["BTCUSDT"]

    from src.market_data.public_archive import service

    def no_plan(*args: object, **kwargs: object) -> list:
        calls.append("plan")
        return []

    monkeypatch.setattr(service, "plan_collection", no_plan)
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "aggTrades", "--start", "2023-01-01", "--end", "2024-01-15",
    ])
    ns.downloader = _Tracking(["BTCUSDT"], [date(2024, 1, 15)])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2
    out = capsys.readouterr().out
    assert "status=CENSUS_SHORT" in out
    assert "census_first=2025-08-22" in out
    assert "required_first=2022-10-03" in out
    assert calls == []


def test_census_root_override_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    import src.market_data.public_archive.mask as mask_mod

    short_close, short_qv = _short_census()
    long_close, long_qv = _mask_census(["BTCUSDT"])

    def fake_census(path):
        if str(path).endswith("long"):
            return long_close, long_qv
        return short_close, short_qv

    monkeypatch.setattr(mask_mod, "load_daily_census", fake_census)
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "aggTrades", "--start", "2023-01-05", "--end", "2023-01-07",
        "--census-root", str(tmp_path / "long"),
    ])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2023, 1, 5), date(2023, 1, 6), date(2023, 1, 7)])
    ns.handler(ns)
    out = capsys.readouterr().out
    assert "allowed_days=3" in out
    assert "plan dataset=aggTrades symbols=1 days=3" in out
    assert "census_first=2020-01-01" in out


def test_incremental_mode_checks_only_retry_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    import src.market_data.public_archive.mask as mask_mod

    close, qv = _short_census()
    monkeypatch.setattr(mask_mod, "load_daily_census", lambda path: (close, qv))
    monkeypatch.setenv("ARCHIVE_INCREMENTAL", "1")
    ns = _collect_ns(tmp_path, ["collect", "--dataset", "metrics", "--end", "2026-10-25"])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2026, 10, 25)])
    ns.handler(ns)
    out = capsys.readouterr().out
    assert "plan dataset=metrics" in out
    assert "allowed_days=15" in out


def test_collect_rejects_stale_census_before_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    import src.market_data.public_archive.mask as mask_mod

    close, qv = _short_census()
    monkeypatch.setattr(mask_mod, "load_daily_census", lambda path: (close.iloc[:-25], qv.iloc[:-25]))
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "aggTrades", "--start", "2026-01-01", "--end", "2026-10-25",
    ])

    class _NoListing(FakeDownloader):
        def list_all_symbols(self, **kwargs: object) -> list[str]:
            pytest.fail("stale census must be rejected before listing")

    ns.downloader = _NoListing([], [])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2
    out = capsys.readouterr().out
    assert "status=CENSUS_SHORT" in out
    assert "required_last=2026-10-23" in out
    assert "plan dataset=" not in out


def test_collect_rejects_inverted_mask_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_census(monkeypatch, ["BTCUSDT"])
    ns = _collect_ns(tmp_path, [
        "collect", "--dataset", "metrics", "--start", "2024-01-16", "--end", "2024-01-15",
    ])
    ns.downloader = FakeDownloader([], [])
    with pytest.raises(ValueError, match=r"first .* is after last"):
        ns.handler(ns)


def _raw_backfill_ns(tmp_path: Path, extra: list[str]) -> argparse.Namespace:
    census = tmp_path / "census"
    return _collect_ns(tmp_path, ["backfill", "add", "--dataset", "aggTrades", "--census-root", str(census), *extra])


def test_backfill_add_raw_only_defaults_to_mask_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from src.market_data.public_archive import jobs

    _patch_census(monkeypatch, ["BTCUSDT"])
    ns = _raw_backfill_ns(tmp_path, ["--raw-only"])
    ns.handler(ns)
    pending = jobs.pending_jobs(tmp_path)
    assert len(pending) == 1
    assert pending[0].raw_only is True
    assert pending[0].start == date(2023, 1, 1)
    assert pending[0].job_id in capsys.readouterr().out


def test_backfill_add_without_start_or_raw_only_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _patch_census(monkeypatch, ["BTCUSDT"])
    ns = _raw_backfill_ns(tmp_path, [])
    with pytest.raises(SystemExit) as exc:
        ns.handler(ns)
    assert exc.value.code == 2
    assert "--start is required" in capsys.readouterr().out


def test_drain_raw_only_job_fetches_raw_without_derived_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import src.cli.commands.archive as archive_mod
    from src.market_data.public_archive import catalog

    monkeypatch.setattr(catalog, "RAW_TIER_DATASETS", ("aggTrades", "metrics", "bookDepth"))
    from src.market_data.public_archive import jobs
    from src.market_data.public_archive import store as store_mod

    day = date(2024, 1, 15)
    job = jobs.BackfillJob(
        "metrics-2024-01-15-2024-01-15-20240115T000000Z", "metrics", day, day, "/census", None, None,
        pd.Timestamp("2024-01-15", tz="UTC"), raw_only=True,
    )
    jobs.enqueue_backfill(tmp_path, job)
    store_mod.append_coverage(tmp_path, store_mod.CoverageRow(
        dataset="metrics", symbol="BTCUSDT", day=day, status="ok", raw_sha256=None, rows=1,
        recorded_at=pd.Timestamp("2024-01-16", tz="UTC"), detail=None,
    ))
    monkeypatch.setattr(archive_mod, "_bucket_symbols", lambda downloader, dataset: ["BTCUSDT"])
    monkeypatch.setattr(archive_mod, "_job_allowed", lambda job: {"BTCUSDT": frozenset({day})})
    downloader = FakeDownloader(["BTCUSDT"], [day])
    archive_mod._drain_job(tmp_path, downloader, job, pd.Timestamp("2099-01-01", tz="UTC"), 1)
    assert "status=DONE" in capsys.readouterr().out
    assert (tmp_path / "raw" / "metrics" / "BTCUSDT" / f"{day.isoformat()}.csv.zst").exists()
    assert not (tmp_path / "metrics").exists()
    assert load_coverage(tmp_path, "metrics")[("BTCUSDT", day)].raw_tier is True


def test_drain_jobs_passes_raw_budget_override_to_execute_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a pending raw-only job and a collect run with --raw-budget-gib 50
    import src.cli.commands.archive as archive_mod
    from src.market_data.public_archive import jobs, service

    day = date(2024, 1, 15)
    job = jobs.BackfillJob(
        "metrics-2024-01-15-2024-01-15-20240115T000000Z", "metrics", day, day, "/census", None, None,
        pd.Timestamp("2024-01-15", tz="UTC"), raw_only=True,
    )
    jobs.enqueue_backfill(tmp_path, job)
    monkeypatch.setattr(archive_mod, "_bucket_symbols", lambda downloader, dataset: ["BTCUSDT"])
    monkeypatch.setattr(archive_mod, "_job_allowed", lambda job: {"BTCUSDT": frozenset({day})})
    monkeypatch.setattr(service, "plan_raw_backfill", lambda **kwargs: [])
    seen: list[int | None] = []
    real = service.execute_plan

    def spy(*args: object, **kwargs: object) -> object:
        seen.append(kwargs.get("raw_budget_gib"))  # type: ignore[arg-type]
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(service, "execute_plan", spy)
    args = argparse.Namespace(raw_budget_gib=50)

    # When
    archive_mod._drain_jobs(args, tmp_path, FakeDownloader(["BTCUSDT"], [day]), pd.Timestamp("2099-01-01", tz="UTC"), 1)

    # Then: the job drain honours the override instead of the catalog default
    assert seen == [50]


def test_backfill_add_explicit_start_overrides_mask_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.market_data.public_archive import jobs

    _patch_census(monkeypatch, ["BTCUSDT"])
    ns = _raw_backfill_ns(tmp_path, ["--raw-only", "--start", "2023-06-01"])
    ns.handler(ns)
    assert [job.start for job in jobs.pending_jobs(tmp_path)] == [date(2023, 6, 1)]


def test_drain_derived_job_uses_plan_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import src.cli.commands.archive as archive_mod
    from src.market_data.public_archive import catalog

    monkeypatch.setattr(catalog, "RAW_TIER_DATASETS", ("aggTrades", "metrics", "bookDepth"))
    from src.market_data.public_archive import jobs

    day = date(2024, 1, 15)
    job = jobs.BackfillJob(
        "metrics-2024-01-15-2024-01-15-20240115T000000Z", "metrics", day, day, "/census", None, None,
        pd.Timestamp("2024-01-15", tz="UTC"),
    )
    jobs.enqueue_backfill(tmp_path, job)
    monkeypatch.setattr(archive_mod, "_bucket_symbols", lambda downloader, dataset: ["BTCUSDT"])
    monkeypatch.setattr(archive_mod, "_job_allowed", lambda job: {"BTCUSDT": frozenset({day})})
    downloader = FakeDownloader(["BTCUSDT"], [day])
    archive_mod._drain_job(tmp_path, downloader, job, pd.Timestamp("2099-01-01", tz="UTC"), 1)
    assert "status=DONE" in capsys.readouterr().out
    assert (tmp_path / "metrics" / "BTCUSDT" / "202401.parquet").exists()
    assert (tmp_path / "raw" / "metrics" / "BTCUSDT" / f"{day.isoformat()}.csv.zst").exists()


def test_raw_budget_gib_defaults_to_none() -> None:
    parser = argparse.ArgumentParser()
    add_archive_commands(parser)
    assert parser.parse_args(["collect"]).raw_budget_gib is None


def test_raw_budget_gib_parsed_as_int() -> None:
    parser = argparse.ArgumentParser()
    add_archive_commands(parser)
    assert parser.parse_args(["collect", "--raw-budget-gib", "3"]).raw_budget_gib == 3


@pytest.mark.parametrize("raw", ["0", "-2", "abc", "1.5"])
def test_raw_budget_gib_rejects_invalid(raw: str, capsys: pytest.CaptureFixture) -> None:
    parser = argparse.ArgumentParser()
    add_archive_commands(parser)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["collect", "--raw-budget-gib", raw])
    assert exc.value.code == 2
    assert "--raw-budget-gib" in capsys.readouterr().err


def test_raw_budget_gib_passed_through_to_execute_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from src.market_data.public_archive import service

    captured: dict[str, object] = {}

    def capture(*args: object, **kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(planned_days=0, ok=0, failed=0, absent=0, pending=0, sealed=0, defective=0)

    monkeypatch.setattr(service, "execute_plan", capture)
    base = ["collect", "--dataset", "metrics", "--symbols", "BTCUSDT", "--start", "2024-01-15", "--end", "2024-01-15",
            "--execute"]
    ns = _collect_ns(tmp_path, [*base, "--raw-budget-gib", "4"])
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    ns.handler(ns)
    assert captured["raw_budget_gib"] == 4

    captured.clear()
    ns = _collect_ns(tmp_path, base)
    ns.downloader = FakeDownloader(["BTCUSDT"], [date(2024, 1, 15)])
    ns.handler(ns)
    assert captured["raw_budget_gib"] is None
