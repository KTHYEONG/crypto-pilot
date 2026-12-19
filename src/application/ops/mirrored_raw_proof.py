"""Row-level proof that old aggTrades raw parquet files are held by the research mirror.

The old raw tier stores typed float64 parquet whose coverage rows carry no content hash, so equality
is only provable by comparing rows. Every verdict is recorded as one JSON line in an append-only ledger.
"""

from __future__ import annotations

import io
import json
import logging
import multiprocessing
import re
import shutil
import subprocess
import zipfile
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.errors import DataIntegrityError
from src.market_data.mirror.confirm import RemoteEntry, iter_restored_csv, restore_source
from src.market_data.mirror.index import Sidecar, SourceRecord, iter_index, write_sidecar
from src.market_data.mirror.packing import file_digests
from src.market_data.public_archive.fetch import iter_agg_trade_csv_batches, iter_agg_trade_stream_batches
from src.market_data.public_archive.store import verify_raw_agg_trades

logger = logging.getLogger("MirroredRawProof")

TRADE_DATASET: str = "aggTrades"
TRADE_PATH_PATTERN: re.Pattern[str] = re.compile(r"^aggTrades/([^/]+)/(\d{4})(\d{2})\.parquet$")
_MS_PER_DAY: int = 86_400_000
_ZIP_COPY_BYTES: int = 1 << 20


@dataclass(frozen=True, slots=True)
class TradeProof:
    path: str
    old_size: int
    old_md5: str
    equal: bool
    reason: str | None
    rows: int
    mirror_objects: tuple[tuple[str, str], ...]


def trade_path_parts(relative_path: str) -> tuple[str, str]:
    """(symbol, ``YYYY-MM``) of an ``aggTrades/<symbol>/<YYYYMM>.parquet`` path; other paths fail closed."""
    match = TRADE_PATH_PATTERN.fullmatch(relative_path)
    if match is None:
        raise DataIntegrityError(f"not an aggTrades raw path: {relative_path}")
    return match.group(1), f"{match.group(2)}-{match.group(3)}"


def _utc_days(old_file: Path) -> frozenset[int]:
    days: set[int] = set()
    for batch in pq.ParquetFile(old_file).iter_batches(columns=["transact_time"], batch_size=1 << 16):
        column = batch.column(0)
        if column.null_count:
            raise DataIntegrityError(f"null transact_time in {old_file}")
        days.update(np.unique(column.to_numpy() // _MS_PER_DAY).tolist())
    return frozenset(days)


def _select_sources(
    sidecars: Iterable[Sidecar], symbol: str, month: str
) -> list[tuple[Sidecar, SourceRecord]]:
    """Latest record per key for one symbol-month; a monthly record supersedes daily ones to avoid duplicate rows."""
    chosen: dict[str, tuple[Sidecar, SourceRecord]] = {}
    for sidecar in sidecars:
        if sidecar.dataset != TRADE_DATASET:
            continue
        for record in sidecar.sources:
            if record.symbol != symbol or record.period[:7] != month:
                continue
            current = chosen.get(record.key)
            if current is None or sidecar.created_at > current[0].created_at:
                chosen[record.key] = (sidecar, record)
    selected = list(chosen.values())
    monthly = [pair for pair in selected if len(pair[1].period) == len(month)]
    if monthly:
        selected = monthly
    return sorted(selected, key=lambda pair: (pair[1].period, pair[1].key))


def _extract_single_csv(zip_path: Path, csv_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        members = [name for name in zf.namelist() if name.endswith(".csv")]
        if len(members) != 1:
            raise DataIntegrityError(f"expected one csv member, found {len(members)}")
        with zf.open(members[0]) as source, csv_path.open("wb") as target:
            shutil.copyfileobj(source, target, _ZIP_COPY_BYTES)


class _ChunkStream(io.RawIOBase):
    """Read-only byte view over restored CSV chunks; reads fill the buffer unless the stream ends."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        super().__init__()
        self._chunks = chunks
        self._pending = memoryview(b"")

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        filled = 0
        while filled < len(view):
            if not self._pending:
                chunk = next(self._chunks, None)
                if not chunk:
                    break
                self._pending = memoryview(chunk)
            take = min(len(view) - filled, len(self._pending))
            view[filled : filled + take] = self._pending[:take]
            self._pending = self._pending[take:]
            filled += take
        return filled

    def close(self) -> None:
        if isinstance(self._chunks, Generator):
            self._chunks.close()
        super().close()


def _drain(streams: Sequence[IO[bytes]]) -> None:
    """Read every open restored stream to its end so each one's checksum verdict is reached."""
    for stream in streams:
        if stream.closed:
            continue
        while stream.read(_ZIP_COPY_BYTES):
            pass


def _mirror_batches(
    selected: Sequence[tuple[Sidecar, SourceRecord]],
    days: frozenset[int],
    seen_days: set[int],
    fetch_object: Callable[[Sidecar], Path],
    work_dir: Path,
    errors: list[BaseException],
    opened: list[IO[bytes]],
) -> Generator[pa.RecordBatch, None, None]:
    """Restored mirror rows of the wanted days, in source order; checksum and restore errors are recorded."""
    day_set = np.array(sorted(days), dtype=np.int64)
    try:
        for index, (sidecar, record) in enumerate(selected):
            sidecar_file = work_dir / "sidecar.json.zst"
            write_sidecar(sidecar_file, sidecar)
            object_file = fetch_object(sidecar)
            restored = work_dir / f"restored_{index}.zip"
            csv_file = work_dir / f"restored_{index}.csv"
            try:
                if record.storage == "verbatim":
                    restore_source(sidecar_file, object_file, record.key, restored, etag=record.etag)
                    _extract_single_csv(restored, csv_file)
                    source_batches = iter_agg_trade_csv_batches(csv_file)
                else:
                    source_batches = iter_agg_trade_stream_batches(
                        _restored_opener(sidecar_file, object_file, record.key, record.etag, opened)
                    )
                for batch in source_batches:
                    column = batch.column("transact_time")
                    if column.null_count:
                        raise DataIntegrityError(f"null transact_time in mirror source {record.key}")
                    batch_days = column.to_numpy() // _MS_PER_DAY
                    mask = np.isin(batch_days, day_set)
                    if not mask.any():
                        continue
                    seen_days.update(np.unique(batch_days[mask]).tolist())
                    kept = batch.filter(pa.array(mask))
                    if kept.num_rows:
                        yield kept
            finally:
                restored.unlink(missing_ok=True)
                csv_file.unlink(missing_ok=True)
                sidecar_file.unlink(missing_ok=True)
    except BaseException as exc:
        errors.append(exc)
        raise


def _restored_opener(
    sidecar_file: Path,
    object_file: Path,
    key: str,
    etag: str | None,
    opened: list[IO[bytes]],
) -> Callable[[], IO[bytes]]:
    def open_stream() -> IO[bytes]:
        raw = _ChunkStream(iter_restored_csv(sidecar_file, object_file, key, etag=etag))
        stream = cast(IO[bytes], io.BufferedReader(raw))
        opened.append(stream)
        return stream

    return open_stream


def prove_trade_file(
    old_file: Path,
    relative_path: str,
    sidecars: Sequence[Sidecar],
    fetch_object: Callable[[Sidecar], Path],
    work_dir: Path,
) -> TradeProof:
    """Compare one old aggTrades parquet with the mirror rows of its UTC days; checksum errors raise, never a verdict."""
    symbol, month = trade_path_parts(relative_path)
    md5, _ = file_digests(old_file)
    old_size = old_file.stat().st_size
    rows = pq.ParquetFile(old_file).metadata.num_rows
    selected = _select_sources(sidecars, symbol, month)
    mirror_objects = tuple(dict.fromkeys((sidecar.object_path, sidecar.object_md5) for sidecar, _ in selected))
    base = {
        "path": relative_path,
        "old_size": old_size,
        "old_md5": md5,
        "rows": rows,
        "mirror_objects": mirror_objects,
    }
    if not selected:
        return TradeProof(equal=False, reason="not_mirrored", **base)

    days = _utc_days(old_file)
    seen_days: set[int] = set()
    errors: list[BaseException] = []
    opened: list[IO[bytes]] = []
    work_dir.mkdir(parents=True, exist_ok=True)
    batches = _mirror_batches(selected, days, seen_days, fetch_object, work_dir, errors, opened)
    try:
        try:
            verify_raw_agg_trades(old_file, batches)
        except DataIntegrityError as exc:
            if errors:
                raise errors[0] from exc
            _drain(opened)
            return TradeProof(equal=False, reason="content_differs", **base)
        _drain(opened)
    finally:
        batches.close()
    if not days <= seen_days:  # pragma: no cover - verify_raw_agg_trades already rejects an unmatched old day
        return TradeProof(equal=False, reason="content_differs", **base)
    return TradeProof(equal=True, reason=None, **base)


def read_trade_ledger(ledger: Path) -> dict[str, TradeProof]:
    """Latest proof per path; an absent ledger is empty and a malformed line fails closed."""
    if not ledger.exists():
        return {}
    proofs: dict[str, TradeProof] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(line)
            proof = TradeProof(
                path=str(obj["path"]),
                old_size=int(obj["old_size"]),
                old_md5=str(obj["old_md5"]),
                equal=bool(obj["equal"]),
                reason=None if obj["reason"] is None else str(obj["reason"]),
                rows=int(obj["rows"]),
                mirror_objects=tuple((str(p), str(m)) for p, m in obj["mirror_objects"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataIntegrityError(f"malformed trade ledger line in {ledger}: {line!r}") from exc
        proofs[proof.path] = proof
    return proofs


def _append_ledger(ledger: Path, proof: TradeProof) -> None:
    payload = {
        "path": proof.path,
        "old_size": proof.old_size,
        "old_md5": proof.old_md5,
        "equal": proof.equal,
        "reason": proof.reason,
        "rows": proof.rows,
        "mirror_objects": [list(item) for item in proof.mirror_objects],
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


def _rclone_copyto(rclone: str, source: str, target: Path, runner: Callable[..., subprocess.CompletedProcess[str]]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    completed = runner([rclone, "copyto", source, str(target)], capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"rclone copyto failed rc={completed.returncode} for {source}: {completed.stderr.strip()}")


def _md5_of(path: Path) -> str:
    return file_digests(path)[0]


def _object_fetcher(
    target_dir: Path,
    mirror_remote_root: str,
    rclone: str,
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> Callable[[Sidecar], Path]:
    """Download each mirror object once into ``target_dir``, verifying size and md5 against its sidecar."""
    fetched: dict[str, Path] = {}

    def fetch(sidecar: Sidecar) -> Path:
        if sidecar.object_path not in fetched:
            target = target_dir / Path(sidecar.object_path).name
            _rclone_copyto(rclone, f"{mirror_remote_root}/{sidecar.object_path}", target, runner)
            if target.stat().st_size != sidecar.object_bytes or _md5_of(target) != sidecar.object_md5:
                raise DataIntegrityError(f"mirror object differs from sidecar: {sidecar.object_path}")
            fetched[sidecar.object_path] = target
        return fetched[sidecar.object_path]

    return fetch


def _prove_listed_file(
    entry: RemoteEntry,
    number: int,
    sidecars: Sequence[Sidecar],
    *,
    work_dir: Path,
    remote_root: str,
    mirror_remote_root: str,
    rclone: str,
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> TradeProof:
    scratch = work_dir / f"file_{number}"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    try:
        old_local = scratch / "old.parquet"
        _rclone_copyto(rclone, f"{remote_root}/{entry.path}", old_local, runner)
        if old_local.stat().st_size != entry.size or _md5_of(old_local) != entry.md5:
            raise DataIntegrityError(f"downloaded aggTrades file differs from listing: {entry.path}")
        return prove_trade_file(
            old_local,
            entry.path,
            sidecars,
            _object_fetcher(scratch / "objects", mirror_remote_root, rclone, runner),
            scratch / "proof",
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run_trade_proofs(
    old_files: Sequence[RemoteEntry],
    mirror_index: Path,
    *,
    work_dir: Path,
    ledger: Path,
    remote_root: str,
    mirror_remote_root: str,
    rclone: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    workers: int = 1,
) -> tuple[TradeProof, ...]:
    """Prove every listed aggTrades file (``workers`` files in flight) and append verdicts to ``ledger``.

    Only downloads run remotely (``rclone copyto``). Ledger entries with the same ``old_md5`` are reused.
    Returns the proof of every listed aggTrades file, reused or new, sorted by path.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1: {workers}")
    recorded = read_trade_ledger(ledger)
    sidecars = tuple(iter_index(mirror_index, TRADE_DATASET))
    by_symbol: dict[str, list[Sidecar]] = {}
    for sidecar in sidecars:
        for symbol in {record.symbol for record in sidecar.sources}:
            by_symbol.setdefault(symbol, []).append(sidecar)

    targets = sorted(
        (entry for entry in old_files if TRADE_PATH_PATTERN.fullmatch(entry.path)),
        key=lambda entry: entry.path,
    )
    results: dict[str, TradeProof] = {}
    jobs: list[tuple[int, RemoteEntry, list[Sidecar]]] = []
    for number, entry in enumerate(targets, start=1):
        if entry.md5 is None:
            raise DataIntegrityError(f"aggTrades file without md5: {entry.path}")
        previous = recorded.get(entry.path)
        if previous is not None and previous.old_md5 == entry.md5:
            results[entry.path] = previous
            continue
        symbol, _ = trade_path_parts(entry.path)
        jobs.append((number, entry, by_symbol.get(symbol, [])))

    def prove(number: int, entry: RemoteEntry, file_sidecars: Sequence[Sidecar]) -> TradeProof:
        return _prove_listed_file(
            entry,
            number,
            file_sidecars,
            work_dir=work_dir,
            remote_root=remote_root,
            mirror_remote_root=mirror_remote_root,
            rclone=rclone,
            runner=runner,
        )

    def record(number: int, proof: TradeProof) -> None:
        _append_ledger(ledger, proof)
        results[proof.path] = proof
        logger.info(
            "[DATA] prove-trades %d/%d path=%s equal=%s reason=%s rows=%d",
            number,
            len(targets),
            proof.path,
            proof.equal,
            proof.reason,
            proof.rows,
        )

    if workers == 1:
        for number, entry, file_sidecars in jobs:
            record(number, prove(number, entry, file_sidecars))
    else:
        _prove_in_pool(jobs, workers, work_dir, remote_root, mirror_remote_root, rclone, runner, record)
    return tuple(sorted(results.values(), key=lambda proof: proof.path))


def _prove_in_pool(
    jobs: Sequence[tuple[int, RemoteEntry, list[Sidecar]]],
    workers: int,
    work_dir: Path,
    remote_root: str,
    mirror_remote_root: str,
    rclone: str,
    runner: Callable[..., subprocess.CompletedProcess[str]],
    record: Callable[[int, TradeProof], None],
) -> None:
    """Run proofs in child processes; only the parent records. The first failure stops new submissions."""
    queue = iter(jobs)
    in_flight: dict[Future[TradeProof], int] = {}
    first_error: BaseException | None = None
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:

        def submit_next() -> None:
            job = next(queue, None)
            if job is None:
                return
            number, entry, file_sidecars = job
            future = pool.submit(
                _prove_listed_file,
                entry,
                number,
                file_sidecars,
                work_dir=work_dir,
                remote_root=remote_root,
                mirror_remote_root=mirror_remote_root,
                rclone=rclone,
                runner=runner,
            )
            in_flight[future] = number

        for _ in range(workers):
            submit_next()
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                number = in_flight.pop(future)
                try:
                    proof = future.result()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                    continue
                record(number, proof)
                if first_error is None:
                    submit_next()
    if first_error is not None:
        raise first_error
