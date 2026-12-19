from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import math
import os
import shutil
import socket
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal, cast

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.errors import DataIntegrityError
from src.common.parquet_io import write_parquet_atomic
from src.market_data.public_archive import catalog

logger = logging.getLogger(__name__)

STAGING_PREFIX = ".archive-"

# "defective": the published file matched its checksum but failed content validation, so a retry downloads the same
# bytes; such days are settled for planning and job completion but never readable as data.
SETTLED_STATUSES: frozenset[str] = frozenset({"ok", "defective"})


class ArchiveBusyError(Exception):
    """Another process holds the archive root lock."""

    def __init__(self, holder: str = "") -> None:
        self.holder = holder
        super().__init__(f"Another process holds the archive root lock: {holder}")


_held_roots: set[str] = set()
_held_guard = threading.Lock()


def _lock_path(root: Path) -> Path:
    return Path(root) / "_status" / "archive.lock"


def _busy_error(path: Path) -> ArchiveBusyError:
    try:
        holder = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        holder = ""
    return ArchiveBusyError(holder)


@contextlib.contextmanager
def archive_lock(root: Path, *, wait_s: float, holder: str = "") -> Iterator[None]:
    """Hold the exclusive cross-process lock of an archive root; raises ArchiveBusyError after wait_s."""
    if not math.isfinite(wait_s) or wait_s < 0:
        raise ValueError("wait_s must be a finite non-negative number")
    lock_path = _lock_path(root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    key = str(lock_path.resolve())
    with _held_guard:
        if key in _held_roots:
            raise _busy_error(lock_path)
        _held_roots.add(key)
    fd = -1
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                now = time.monotonic()
                if now >= deadline:
                    raise _busy_error(lock_path) from None
                time.sleep(min(0.05, max(0.001, deadline - now)))
        payload = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "acquired_at": datetime.now(UTC).isoformat(),
            "command": holder,
        }
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, json.dumps(payload, sort_keys=True).encode("utf-8"))
        os.fsync(fd)
        try:
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
                fd = -1
    finally:
        with _held_guard:
            _held_roots.discard(key)
        if fd != -1:
            with contextlib.suppress(OSError):
                os.close(fd)


def remove_stale_staging(root: Path) -> int:
    """Delete month staging dirs a killed collect left behind; caller holds the archive lock."""
    removed = 0
    for path in Path(root).glob(f"{STAGING_PREFIX}*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    if removed:
        logger.info("[DATA] stage=public_archive stale_staging_removed count=%d", removed)
    return removed


def sealed_months(
    root: Path, dataset: str, coverage: Mapping[tuple[str, date], CoverageRow]
) -> frozenset[tuple[str, str, str]]:
    """(kind, symbol, YYYYMM) months that coverage proves were written but whose local partition is absent."""
    have: dict[tuple[str, str], bool] = {}
    for (symbol, day), row in coverage.items():
        if row.status != "ok" or row.rows <= 0:
            continue
        have[(symbol, day.strftime("%Y%m"))] = True
    sealed: set[tuple[str, str, str]] = set()
    for symbol, month in have:
        if not partition_path(root, dataset, symbol, month, kind="derived").exists():
            sealed.add(("derived", symbol, month))
        if dataset == "aggTrades" and not partition_path(
            root, dataset, symbol, month, kind="slice"
        ).exists():
            sealed.add(("slice", symbol, month))
    if dataset in catalog.RAW_TIER_DATASETS:
        for (symbol, day), row in coverage.items():
            if row.status != "ok" or row.rows <= 0 or not row.raw_tier:
                continue
            if not raw_partition_path(root, dataset, symbol, raw_period(dataset, day)).exists():
                sealed.add(("raw", symbol, day.strftime("%Y%m")))
    return frozenset(sealed)


@dataclass(frozen=True, slots=True)
class CoverageRow:
    dataset: str
    symbol: str
    day: date
    status: Literal["ok", "absent", "failed", "defective"]
    raw_sha256: str | None
    rows: int
    recorded_at: pd.Timestamp
    detail: str | None
    raw_sha256_content: str | None = None
    raw_tier: bool = False


def partition_path(
    root: Path,
    dataset: str,
    symbol: str,
    month: str,
    *,
    kind: Literal["derived", "slice"] = "derived",
) -> Path:
    base = dataset if kind == "derived" else f"{dataset}_slice"
    return Path(root) / base / symbol / f"{month}.parquet"


def _sort_key(kind: str) -> str:
    return "transact_time_ms" if kind == "slice" else "timestamp"


def _as_utc(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _row_month(value: object, kind: str) -> str:
    stamp = pd.Timestamp(cast(int, value), unit="ms", tz="UTC") if kind == "slice" else _as_utc(value)
    result: str = stamp.strftime("%Y%m")
    return result


def _row_day(value: object, kind: str) -> date:
    if kind == "slice":
        day: date = pd.Timestamp(cast(int, value), unit="ms", tz="UTC").date()
        return day
    result: date = _as_utc(value).date()
    return result


def merge_partition(
    root: Path,
    dataset: str,
    symbol: str,
    day: date,
    frame: pd.DataFrame,
    *,
    kind: Literal["derived", "slice"] = "derived",
) -> int:
    """Merge one day into its month partition."""
    month = day.strftime("%Y%m")
    path = partition_path(root, dataset, symbol, month, kind=kind)
    key = _sort_key(kind)
    if len(frame):
        if key not in frame.columns:
            raise DataIntegrityError(f"missing sort column: {key}")
        for value in frame[key].tolist():
            if _row_month(value, kind) != month:
                raise DataIntegrityError("frame row outside partition month")
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_parquet(path) if path.exists() else None
    if existing is not None and len(existing) and key not in existing.columns:
        raise DataIntegrityError(f"partition missing sort column: {key}")
    if len(frame) == 0 and existing is None:
        return 0
    if existing is not None and len(existing):
        keep = [_row_day(v, kind) != day for v in existing[key].tolist()]
        kept = existing.loc[keep]
    else:
        kept = None
    if frame.empty and existing is not None:
        frame = existing.iloc[:0]
    merged = frame if kept is None or len(kept) == 0 else pd.concat([kept, frame], ignore_index=True)
    if len(merged) and any(_row_month(v, kind) != month for v in merged[key].tolist()):
        raise DataIntegrityError("partition row outside partition month")
    merged = merged.sort_values(key, kind="mergesort").reset_index(drop=True)
    write_parquet_atomic(merged, path, compression="zstd")
    return len(merged)


def merge_day_batch(
    root: Path,
    dataset: str,
    symbol: str,
    batch: list[tuple[date, pd.DataFrame]],
    *,
    kind: str = "derived",
) -> None:
    """Replace the batch's days in their month partition; raises DataIntegrityError on schema or month mismatch."""
    month = batch[0][0].strftime("%Y%m")
    path = partition_path(root, dataset, symbol, month, kind=kind)  # type: ignore[arg-type]
    key = "transact_time_ms" if kind == "slice" else "timestamp"
    for _day, frame in batch:
        if len(frame) and key not in frame.columns:
            raise DataIntegrityError(f"missing sort column: {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_parquet(path) if path.exists() else None
    if existing is not None and len(existing) and key not in existing.columns:
        raise DataIntegrityError(f"partition missing sort column: {key}")
    drop = {day for day, _ in batch}
    if existing is not None and len(existing):
        keep = [_row_day(v, kind) not in drop for v in existing[key].tolist()]
        kept = existing.loc[keep]
    else:
        kept = None
    parts = [frame for _, frame in batch if len(frame)]
    if kept is None or len(kept) == 0:
        merged = (
            pd.concat(parts, ignore_index=True)
            if parts
            else (existing.iloc[:0] if existing is not None else batch[0][1].iloc[:0])
        )
    else:
        merged = pd.concat([kept, *parts], ignore_index=True) if parts else kept
    if len(merged) and any(_row_month(v, kind) != month for v in merged[key].tolist()):
        raise DataIntegrityError("partition row outside partition month")
    merged = merged.sort_values(key, kind="mergesort").reset_index(drop=True)
    if existing is None and not len(merged):
        return
    write_parquet_atomic(merged, path, compression="zstd")


def _coverage_path(root: Path, dataset: str) -> Path:
    return Path(root) / "_coverage" / f"{dataset}.jsonl"


def _row_to_json(row: CoverageRow) -> str:
    payload = {
        "dataset": row.dataset,
        "day": row.day.isoformat(),
        "detail": row.detail,
        "raw_sha256": row.raw_sha256,
        "recorded_at": _as_utc(row.recorded_at).isoformat(),
        "raw_sha256_content": row.raw_sha256_content,
        "raw_tier": row.raw_tier,
        "rows": row.rows,
        "status": row.status,
        "symbol": row.symbol,
    }
    return json.dumps(payload, sort_keys=True)


def append_coverage(root: Path, row: CoverageRow) -> None:
    """Append one coverage record with an exclusive lock."""
    path = _coverage_path(root, row.dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (_row_to_json(row) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, line)
        os.fsync(fd)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _parse_coverage_line(line: str) -> CoverageRow:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise DataIntegrityError(f"malformed coverage line: {line!r}") from exc
    if not isinstance(obj, dict):
        raise DataIntegrityError(f"malformed coverage line: {line!r}")
    try:
        required = {"dataset", "symbol", "day", "status", "raw_sha256", "rows", "recorded_at", "detail"}
        optional = {"raw_sha256_content", "raw_tier"}
        if not required <= set(obj) <= required | optional:
            raise ValueError("invalid coverage schema")
        if (
            not isinstance(obj.get("raw_tier", False), bool)
            or not (obj.get("raw_sha256_content") is None or isinstance(obj.get("raw_sha256_content"), str))
            or obj["status"] not in ("ok", "absent", "failed", "defective")
            or type(obj["rows"]) is not int
            or obj["rows"] < 0
            or not isinstance(obj["dataset"], str)
            or not isinstance(obj["symbol"], str)
        ):
            raise ValueError("invalid coverage schema")
        return CoverageRow(
            dataset=str(obj["dataset"]),
            symbol=str(obj["symbol"]),
            day=date.fromisoformat(str(obj["day"])),
            status=obj["status"],
            raw_sha256=None if obj.get("raw_sha256") is None else str(obj["raw_sha256"]),
            rows=int(obj["rows"]),
            recorded_at=_as_utc(obj["recorded_at"]),
            detail=None if obj.get("detail") is None else str(obj.get("detail")),
            raw_sha256_content=obj.get("raw_sha256_content"),
            raw_tier=bool(obj.get("raw_tier", False)),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise DataIntegrityError(f"malformed coverage line: {line!r}") from exc


def iter_coverage_rows(root: Path, dataset: str) -> tuple[CoverageRow, ...]:
    """Every coverage record of one dataset in file order; an absent ledger is empty."""
    try:
        text = _coverage_path(root, dataset).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ()
    return tuple(_parse_coverage_line(line) for line in text.splitlines() if line.strip())


def load_coverage(root: Path, dataset: str) -> dict[tuple[str, date], CoverageRow]:
    """Load the last record per (symbol, day)."""
    path = _coverage_path(root, dataset)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    result: dict[tuple[str, date], CoverageRow] = {}
    for raw_line in text.splitlines():
        row = _parse_coverage_line(raw_line)
        if row.dataset != dataset or pd.isna(row.recorded_at):
            raise DataIntegrityError("coverage dataset or timestamp mismatch")
        result[(row.symbol, row.day)] = row
    return result


_RAW_AGG_INT_COLUMNS: tuple[str, ...] = ("agg_trade_id", "first_trade_id", "last_trade_id", "transact_time")
_RAW_CSV_HEADER_PREFIX = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True, slots=True)
class RawWriteReport:
    rows: int
    source_zip_sha256: str
    content_sha256: str | None
    bytes_written: int


def raw_period(dataset: str, day: date) -> str:
    return day.strftime("%Y%m") if dataset == "aggTrades" else day.isoformat()


def raw_partition_path(root: Path, dataset: str, symbol: str, period: str) -> Path:
    """Raw tier file: aggTrades monthly parquet, metrics/bookDepth daily zstd CSV."""
    if dataset not in catalog.RAW_TIER_DATASETS:
        raise ValueError(f"dataset has no raw tier: {dataset!r}")
    suffix = "parquet" if dataset == "aggTrades" else "csv.zst"
    return Path(root) / "raw" / dataset / symbol / f"{period}.{suffix}"


def raw_agg_writer_options(schema: pa.Schema) -> dict[str, object]:
    encoding = {name: "DELTA_BINARY_PACKED" for name in _RAW_AGG_INT_COLUMNS if name in schema.names}
    return {
        "compression": "zstd",
        "compression_level": catalog.RAW_AGG_TRADES_ZSTD_LEVEL,
        "use_dictionary": False,
        "column_encoding": encoding,
    }


def _publish(tmp: Path, path: Path) -> None:
    with open(tmp, "rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_raw_agg_trades(
    path: Path, batches: Iterable[pa.RecordBatch], *, source_zip_sha256: str
) -> RawWriteReport:
    """Stream typed trade batches into one zstd parquet, atomically; no file is written when there are no rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    writer: pq.ParquetWriter | None = None
    rows = 0
    try:
        for batch in batches:
            if batch.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(tmp, batch.schema, **raw_agg_writer_options(batch.schema))
            writer.write_batch(batch)
            rows += batch.num_rows
        if writer is None:
            return RawWriteReport(rows=0, source_zip_sha256=source_zip_sha256, content_sha256=None, bytes_written=0)
        writer.close()
        writer = None
        _publish(tmp, path)
    except BaseException:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)
        raise
    return RawWriteReport(
        rows=rows,
        source_zip_sha256=source_zip_sha256,
        content_sha256=None,
        bytes_written=path.stat().st_size,
    )


def verify_raw_agg_trades(path: Path, batches: Iterable[pa.RecordBatch]) -> None:
    """Compare the written parquet with the source batches, streaming; DataIntegrityError on any difference."""
    chunks = pq.ParquetFile(path).iter_batches(batch_size=1 << 16)
    buffer: pa.Table | None = None
    for source in batches:
        need = source.num_rows
        taken: list[pa.Table] = []
        got = 0
        while got < need:
            if buffer is None or buffer.num_rows == 0:
                chunk = next(chunks, None)
                if chunk is None:
                    raise DataIntegrityError("raw parquet shorter than source")
                buffer = pa.Table.from_batches([chunk])
            take = min(need - got, buffer.num_rows)
            taken.append(buffer.slice(0, take))
            buffer = buffer.slice(take)
            got += take
        expected = pa.Table.from_batches([source])
        actual = pa.concat_tables(taken) if taken else expected.slice(0, 0)
        if not actual.cast(expected.schema).equals(expected):
            raise DataIntegrityError("raw parquet differs from source batch")
    if (buffer is not None and buffer.num_rows) or next(chunks, None) is not None:
        raise DataIntegrityError("raw parquet longer than source")


def _csv_data_rows(csv_bytes: bytes) -> int:
    lines = [line for line in csv_bytes.splitlines() if line.strip()]
    has_header = bool(lines) and lines[0][:1] in {bytes([c]) for c in _RAW_CSV_HEADER_PREFIX}
    return len(lines) - 1 if has_header else len(lines)


def write_raw_csv(path: Path, csv_bytes: bytes, *, source_zip_sha256: str) -> RawWriteReport:
    """Store the exact CSV bytes as one zstd-19 frame, atomically."""
    payload = pa.Codec("zstd", compression_level=catalog.RAW_CSV_ZSTD_LEVEL).compress(csv_bytes, asbytes=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(payload)
        _publish(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return RawWriteReport(
        rows=_csv_data_rows(csv_bytes),
        source_zip_sha256=source_zip_sha256,
        content_sha256=hashlib.sha256(csv_bytes).hexdigest(),
        bytes_written=len(payload),
    )


def verify_raw_csv(path: Path, csv_bytes: bytes) -> None:
    """Decompress the stored file and require it to equal the source CSV bytes."""
    with pa.input_stream(str(path), compression="zstd") as stream:
        stored = stream.read()
    if stored != csv_bytes:
        raise DataIntegrityError("raw csv differs from source bytes")
