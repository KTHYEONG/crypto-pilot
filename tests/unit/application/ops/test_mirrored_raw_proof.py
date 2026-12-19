from __future__ import annotations

import dataclasses
import hashlib
import io
import subprocess
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.application.ops import mirrored_raw_proof as proof_mod
from src.application.ops.mirrored_raw_proof import (
    prove_trade_file,
    read_trade_ledger,
    run_trade_proofs,
)
from src.common.errors import DataIntegrityError
from src.market_data.mirror.codec import MirrorObjectWriter, encode_source, inspect_csv
from src.market_data.mirror.confirm import RemoteEntry
from src.market_data.mirror.datasets import MIRROR_DATASET_SPECS
from src.market_data.mirror.index import Sidecar, SourceRecord, iter_index, read_sidecar, sidecar_path, write_sidecar
from src.market_data.mirror.packing import file_digests
from src.market_data.public_archive.fetch import iter_agg_trade_csv_batches
from src.market_data.public_archive.store import write_raw_agg_trades

DATASET = MIRROR_DATASET_SPECS["aggTrades"]
HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"
DAY_MS = 86_400_000
START_MS = 1_704_067_200_000  # 2024-01-01T00:00:00Z


def _trade_id(transact_time: int) -> int:
    return (transact_time - START_MS) // 3_600_000 + 1


def _csv(times: list[int], *, price: str = "100.5", header: bool = True) -> bytes:
    rows = "".join(
        f"{_trade_id(t)},{price},2.25,{_trade_id(t)},{_trade_id(t)},{t},{'true' if _trade_id(t) % 2 else 'false'}\n"
        for t in times
    )
    return (f"{HEADER}\n{rows}" if header else rows).encode("ascii")


def _mirror_object(
    root: Path,
    *,
    month: str,
    sources: list[tuple[str, str, str, str, bytes]],
    created_at: str = "2024-02-01T00:00:00+00:00",
) -> Sidecar:
    """Columnar mirror object built with the real codec; sources are (key, etag, period, symbol, csv)."""
    object_path = f"objects/aggTrades/{month}/{month}-{len(sources)}-{created_at[:4]}{hashlib.sha256(created_at.encode()).hexdigest()[:8]}.parquet"
    target = root / object_path
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = MirrorObjectWriter(target, DATASET)
    records: list[SourceRecord] = []
    blocks = 0
    for index, (key, etag, period, symbol, csv) in enumerate(sources):
        layout = inspect_csv(lambda csv=csv: io.BytesIO(csv), DATASET)
        for table in encode_source(
            lambda csv=csv: io.BytesIO(csv), DATASET, layout, symbol=symbol, source_index=index, first_block=blocks
        ):
            writer.append(table)
            blocks += 1
        records.append(
            SourceRecord(
                key=key,
                etag=etag,
                zip_sha256=hashlib.sha256(csv).hexdigest(),
                symbol=symbol,
                period=period,
                source_index=index,
                storage="columnar",
                layout=layout,
            )
        )
    writer.close()
    md5, sha = file_digests(target)
    sidecar = Sidecar(
        format_version=1,
        dataset="aggTrades",
        month=month,
        object_path=object_path,
        object_bytes=target.stat().st_size,
        object_md5=md5,
        object_sha256=sha,
        created_at=created_at,
        sources=tuple(records),
    )
    write_sidecar(sidecar_path(root / "index", object_path), sidecar)
    return sidecar


def _old_file(tmp_path: Path, csv: bytes, name: str = "old.parquet") -> Path:
    csv_path = tmp_path / f"{name}.csv"
    csv_path.write_bytes(csv)
    target = tmp_path / name
    write_raw_agg_trades(target, iter_agg_trade_csv_batches(csv_path), source_zip_sha256="0" * 64)
    return target


def _sidecars(root: Path) -> list[Sidecar]:
    return list(iter_index(root / "index", "aggTrades"))


def _fetch(root: Path):
    return lambda sidecar: root / sidecar.object_path


def _month_times() -> list[int]:
    return [START_MS + hour * 3_600_000 for hour in range(48)]


def test_monthly_source_proves_masked_day_subset(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    times = _month_times()
    full = _csv(times)
    _mirror_object(mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "BTCUSDT", full)])
    day_two = _csv([t for t in times if t // DAY_MS == START_MS // DAY_MS + 1])
    old = _old_file(tmp_path, day_two)

    proof = prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")

    assert proof.equal is True
    assert proof.reason is None
    assert proof.rows == 24
    assert proof.mirror_objects
    assert proof.old_md5 == file_digests(old)[0]


def test_daily_sources_prove_across_objects(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    times = _month_times()
    day_one = [t for t in times if t // DAY_MS == START_MS // DAY_MS]
    day_two = [t for t in times if t // DAY_MS == START_MS // DAY_MS + 1]
    _mirror_object(mirror, month="2024-01", sources=[("kd1", "e1", "2024-01-01", "BTCUSDT", _csv(day_one))])
    _mirror_object(
        mirror, month="2024-01", sources=[("kd2", "e2", "2024-01-02", "BTCUSDT", _csv(day_two))], created_at="2024-02-02T00:00:00+00:00"
    )
    old = _old_file(tmp_path, _csv(times))

    proof = prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")

    assert proof.equal is True
    assert len(proof.mirror_objects) == 2


def test_one_changed_value_is_content_differs(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    times = _month_times()
    _mirror_object(mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "BTCUSDT", _csv(times))])
    changed = _csv(times).replace(b"100.5", b"100.6", 1)
    old = _old_file(tmp_path, changed)

    proof = prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")

    assert proof.equal is False
    assert proof.reason == "content_differs"


def test_extra_or_missing_old_row_is_content_differs(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    times = _month_times()
    _mirror_object(mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "BTCUSDT", _csv(times))])
    missing = _old_file(tmp_path, _csv(times[:-1]), name="missing.parquet")
    extra_times = sorted([*times, START_MS + 1_800_000])
    extra_mirror = tmp_path / "extra_mirror"
    _mirror_object(extra_mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "BTCUSDT", _csv(extra_times))])
    short = _old_file(tmp_path, _csv(times), name="short.parquet")

    missing_proof = prove_trade_file(missing, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w1")
    extra_proof = prove_trade_file(short, "aggTrades/BTCUSDT/202401.parquet", _sidecars(extra_mirror), _fetch(extra_mirror), tmp_path / "w2")

    assert missing_proof.reason == "content_differs"
    assert extra_proof.reason == "content_differs"


def test_missing_mirror_record_is_not_mirrored(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    _mirror_object(mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "ETHUSDT", _csv(_month_times()))])
    old = _old_file(tmp_path, _csv(_month_times()))

    proof = prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")

    assert proof.equal is False
    assert proof.reason == "not_mirrored"
    assert proof.mirror_objects == ()


def test_corrupt_object_raises_not_verdict(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    sidecar = _mirror_object(mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "BTCUSDT", _csv(_month_times()))])
    (mirror / sidecar.object_path).write_bytes(b"not a parquet file at all")
    old = _old_file(tmp_path, _csv(_month_times()))

    with pytest.raises(DataIntegrityError, match="object sha256 differs"):
        prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")


class _FakeRclone:
    """Serves ``copyto`` from a local map of remote paths; records every argv for verb checks."""

    def __init__(self, files: dict[str, Path]) -> None:
        self.files = files
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        if argv[1] != "copyto":
            raise AssertionError(f"unexpected rclone verb {argv[1]}")
        source = self.files[argv[2]]
        Path(argv[3]).parent.mkdir(parents=True, exist_ok=True)
        Path(argv[3]).write_bytes(source.read_bytes())
        return subprocess.CompletedProcess(argv, 0, "", "")


def _remote_setup(tmp_path: Path, csv: bytes):
    mirror = tmp_path / "mirror"
    sidecar = _mirror_object(mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "BTCUSDT", csv)])
    old_local = _old_file(tmp_path, csv)
    old_remote = "fake:old/aggTrades/BTCUSDT/202401.parquet"
    files = {
        old_remote: old_local,
        f"fake:mirror/{sidecar.object_path}": mirror / sidecar.object_path,
    }
    entry = RemoteEntry(
        path="aggTrades/BTCUSDT/202401.parquet",
        size=old_local.stat().st_size,
        md5=file_digests(old_local)[0],
    )
    return mirror, files, entry


def test_ledger_resume_skips_same_md5_and_redoes_changed(tmp_path: Path) -> None:
    csv = _csv(_month_times())
    mirror, files, entry = _remote_setup(tmp_path, csv)
    fake = _FakeRclone(files)
    ledger = tmp_path / "ledger.jsonl"
    kwargs = {
        "work_dir": tmp_path / "work",
        "ledger": ledger,
        "remote_root": "fake:old",
        "mirror_remote_root": "fake:mirror",
        "rclone": "rclone",
        "runner": fake,
    }

    first = run_trade_proofs((entry,), mirror / "index", **kwargs)
    calls_after_first = len(fake.calls)
    second = run_trade_proofs((entry,), mirror / "index", **kwargs)

    assert first[0].equal is True
    assert second[0].equal is True
    assert len(fake.calls) == calls_after_first
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1

    changed_entry = RemoteEntry(path=entry.path, size=entry.size + 1, md5="f" * 32)
    with pytest.raises(DataIntegrityError):
        run_trade_proofs((changed_entry,), mirror / "index", **kwargs)
    assert read_trade_ledger(ledger)[entry.path].old_md5 == entry.md5


def test_no_remote_write_verbs(tmp_path: Path) -> None:
    csv = _csv(_month_times())
    mirror, files, entry = _remote_setup(tmp_path, csv)
    fake = _FakeRclone(files)

    run_trade_proofs(
        (entry,),
        mirror / "index",
        work_dir=tmp_path / "work",
        ledger=tmp_path / "ledger.jsonl",
        remote_root="fake:old",
        mirror_remote_root="fake:mirror",
        rclone="rclone",
        runner=fake,
    )

    assert fake.calls
    assert all(call[1] == "copyto" for call in fake.calls)
    forbidden = {"delete", "deletefile", "purge", "cleanup", "sync", "move", "rmdirs"}
    assert not any(part in forbidden for call in fake.calls for part in call)


def test_both_monthly_and_daily_uses_monthly_only(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    times = _month_times()
    day_one = [t for t in times if t // DAY_MS == START_MS // DAY_MS]
    day_two = [t for t in times if t // DAY_MS == START_MS // DAY_MS + 1]
    _mirror_object(mirror, month="2024-01", sources=[("kmonth", "e0", "2024-01", "BTCUSDT", _csv(times))])
    _mirror_object(
        mirror, month="2024-01", sources=[("kd1", "e1", "2024-01-01", "BTCUSDT", _csv(day_one))],
        created_at="2024-02-02T00:00:00+00:00",
    )
    _mirror_object(
        mirror, month="2024-01", sources=[("kd2", "e2", "2024-01-02", "BTCUSDT", _csv(day_two))],
        created_at="2024-02-03T00:00:00+00:00",
    )
    old = _old_file(tmp_path, _csv(times))

    result = prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")

    assert result.equal is True
    assert result.reason is None
    assert len(result.mirror_objects) == 1


def _tamper_csv_checksum(mirror: Path, object_path: str) -> None:
    index_file = sidecar_path(mirror / "index", object_path)
    sidecar = read_sidecar(index_file)
    record = sidecar.sources[0]
    layout = dataclasses.replace(record.layout, csv_sha256="0" * 64)  # type: ignore[type-var]
    write_sidecar(index_file, dataclasses.replace(sidecar, sources=(dataclasses.replace(record, layout=layout),)))


def test_proof_writes_no_restored_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv = _csv(_month_times())
    mirror = tmp_path / "mirror"
    _mirror_object(mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "BTCUSDT", csv)])
    old = _old_file(tmp_path, csv)

    def no_restore(*_: object, **__: object) -> None:
        raise AssertionError("columnar source must stream, not restore to a file")

    monkeypatch.setattr(proof_mod, "restore_source", no_restore)
    proof = prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")

    assert proof.equal is True
    assert not list((tmp_path / "w").rglob("*.csv"))


def test_content_differs_still_verifies_checksum(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    sidecar = _mirror_object(mirror, month="2024-01", sources=[("k1", "e1", "2024-01", "BTCUSDT", _csv(_month_times()))])
    _tamper_csv_checksum(mirror, sidecar.object_path)
    old = _old_file(tmp_path, _csv(_month_times(), price="200.0"))

    with pytest.raises(DataIntegrityError, match="rebuilt csv differs"):
        prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")


class _SymbolRclone:
    """Module-level so worker processes can unpickle it; serves copyto from a map and fails chosen remote paths."""

    def __init__(self, files: dict[str, Path], fail: frozenset[str] = frozenset(), work_dir: Path | None = None, limit: int = 0) -> None:
        self.files = files
        self.fail = fail
        self.work_dir = work_dir
        self.limit = limit

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if self.work_dir is not None and self.limit and len(list(self.work_dir.glob("file_*"))) > self.limit:
            raise AssertionError("more scratch dirs in flight than workers")
        if argv[2] in self.fail:
            return subprocess.CompletedProcess(argv, 1, "", "injected download failure")
        Path(argv[3]).parent.mkdir(parents=True, exist_ok=True)
        Path(argv[3]).write_bytes(self.files[argv[2]].read_bytes())
        return subprocess.CompletedProcess(argv, 0, "", "")


SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT")


def _multi_symbol_setup(tmp_path: Path):  # type: ignore[no-untyped-def]
    mirror = tmp_path / "mirror"
    csv = _csv(_month_times())
    sidecar = _mirror_object(
        mirror, month="2024-01", sources=[(f"k-{symbol}", f"e-{symbol}", "2024-01", symbol, csv) for symbol in SYMBOLS]
    )
    files: dict[str, Path] = {f"fake:mirror/{sidecar.object_path}": mirror / sidecar.object_path}
    entries: list[RemoteEntry] = []
    for symbol in SYMBOLS:
        old_local = _old_file(tmp_path, csv, name=f"old_{symbol}.parquet")
        files[f"fake:old/aggTrades/{symbol}/202401.parquet"] = old_local
        entries.append(
            RemoteEntry(path=f"aggTrades/{symbol}/202401.parquet", size=old_local.stat().st_size, md5=file_digests(old_local)[0])
        )
    return mirror, files, tuple(entries)


def _run(entries, mirror, files, tmp_path: Path, *, ledger: Path, workers: int, runner=None):  # type: ignore[no-untyped-def]
    return run_trade_proofs(
        entries,
        mirror / "index",
        work_dir=tmp_path / f"work_{ledger.stem}",
        ledger=ledger,
        remote_root="fake:old",
        mirror_remote_root="fake:mirror",
        rclone="rclone",
        runner=runner or _SymbolRclone(files),
        workers=workers,
    )


def test_parallel_matches_sequential(tmp_path: Path) -> None:
    mirror, files, entries = _multi_symbol_setup(tmp_path)
    sequential = _run(entries, mirror, files, tmp_path, ledger=tmp_path / "seq.jsonl", workers=1)
    parallel = _run(entries, mirror, files, tmp_path, ledger=tmp_path / "par.jsonl", workers=3)

    assert parallel == sequential
    assert all(proof.equal for proof in parallel)
    assert read_trade_ledger(tmp_path / "par.jsonl") == read_trade_ledger(tmp_path / "seq.jsonl")


def test_parallel_failure_keeps_finished_and_raises(tmp_path: Path) -> None:
    mirror, files, entries = _multi_symbol_setup(tmp_path)
    ledger = tmp_path / "ledger.jsonl"
    failing = _SymbolRclone(files, fail=frozenset({"fake:old/aggTrades/BTCUSDT/202401.parquet"}))

    with pytest.raises(RuntimeError, match="injected download failure"):
        _run(entries[:2], mirror, files, tmp_path, ledger=ledger, workers=2, runner=failing)
    recorded = read_trade_ledger(ledger)
    assert "aggTrades/ETHUSDT/202401.parquet" in recorded
    assert "aggTrades/BTCUSDT/202401.parquet" not in recorded

    rerun = _run(entries[:2], mirror, files, tmp_path, ledger=ledger, workers=2)
    assert all(proof.equal for proof in rerun)
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 2


def test_parallel_bounds_in_flight(tmp_path: Path) -> None:
    mirror, files, entries = _multi_symbol_setup(tmp_path)
    work = tmp_path / "work_bounded"
    bounded = _SymbolRclone(files, work_dir=work, limit=2)

    proofs = run_trade_proofs(
        entries,
        mirror / "index",
        work_dir=work,
        ledger=tmp_path / "bounded.jsonl",
        remote_root="fake:old",
        mirror_remote_root="fake:mirror",
        rclone="rclone",
        runner=bounded,
        workers=2,
    )
    assert len(proofs) == len(SYMBOLS)
    assert all(proof.equal for proof in proofs)


def _verbatim_mirror_object(root: Path, *, csv: bytes, symbol: str) -> Sidecar:
    """Verbatim mirror object: the original zip stored as-is, with its zip sha256 in the record."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"{symbol}-aggTrades-2024-01.csv", csv)
    zip_bytes = buffer.getvalue()
    object_path = f"objects/aggTrades/2024-01/2024-01-1-verbatim{hashlib.sha256(zip_bytes).hexdigest()[:8]}.zip"
    target = root / object_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(zip_bytes)
    md5, sha = file_digests(target)
    record = SourceRecord(
        key=f"k-{symbol}",
        etag="e1",
        zip_sha256=hashlib.sha256(zip_bytes).hexdigest(),
        symbol=symbol,
        period="2024-01",
        source_index=0,
        storage="verbatim",
        layout=None,
    )
    sidecar = Sidecar(
        format_version=1,
        dataset="aggTrades",
        month="2024-01",
        object_path=object_path,
        object_bytes=target.stat().st_size,
        object_md5=md5,
        object_sha256=sha,
        created_at="2024-02-01T00:00:00+00:00",
        sources=(record,),
    )
    write_sidecar(sidecar_path(root / "index", object_path), sidecar)
    return sidecar


def test_verbatim_source_proves_through_zip(tmp_path: Path) -> None:
    csv = _csv(_month_times())
    mirror = tmp_path / "mirror"
    _verbatim_mirror_object(mirror, csv=csv, symbol="BTCUSDT")
    old = _old_file(tmp_path, csv)

    proof = prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", _sidecars(mirror), _fetch(mirror), tmp_path / "w")

    assert proof.equal is True
    assert not list((tmp_path / "w").iterdir())


def test_drain_reads_rest_of_stream() -> None:
    consumed: list[bytes] = []

    def chunks() -> Iterator[bytes]:
        for chunk in (b"a" * 10, b"b" * 10):
            consumed.append(chunk)
            yield chunk

    stream = io.BufferedReader(proof_mod._ChunkStream(chunks()))
    proof_mod._drain([stream])

    assert consumed == [b"a" * 10, b"b" * 10]
    assert stream.read() == b""


def test_drain_surfaces_checksum_error_at_end() -> None:
    def chunks() -> Iterator[bytes]:
        yield b"a" * 10
        raise DataIntegrityError("rebuilt csv differs from sidecar: k")

    stream = io.BufferedReader(proof_mod._ChunkStream(chunks()))
    with pytest.raises(DataIntegrityError, match="rebuilt csv differs"):
        proof_mod._drain([stream])


def test_stale_scratch_dir_is_replaced(tmp_path: Path) -> None:
    csv = _csv(_month_times())
    mirror, files, entry = _remote_setup(tmp_path, csv)
    work = tmp_path / "work"
    (work / "file_1").mkdir(parents=True)
    (work / "file_1" / "stale.parquet").write_bytes(b"x")

    proofs = run_trade_proofs(
        (entry,),
        mirror / "index",
        work_dir=work,
        ledger=tmp_path / "ledger.jsonl",
        remote_root="fake:old",
        mirror_remote_root="fake:mirror",
        rclone="rclone",
        runner=_SymbolRclone(files),
    )
    assert proofs[0].equal is True


def test_zero_workers_is_rejected(tmp_path: Path) -> None:
    csv = _csv(_month_times())
    mirror, files, entry = _remote_setup(tmp_path, csv)
    with pytest.raises(ValueError, match="workers must be at least 1"):
        _run((entry,), mirror, files, tmp_path, ledger=tmp_path / "l.jsonl", workers=0)
