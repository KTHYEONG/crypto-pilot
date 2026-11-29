from __future__ import annotations

import json
import logging
import re
import sys
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from src.market_data.binance.vision import BinanceVisionDownloader
from src.market_data.mirror.datasets import MirrorDataset
from src.market_data.public_archive.catalog import is_perpetual_usdt

logger = logging.getLogger("MirrorPlanning")
_DAILY_SUFFIX = re.compile(r"(\d{4}-\d{2}-\d{2})\.zip$")
_MONTHLY_SUFFIX = re.compile(r"(\d{4}-\d{2})\.zip$")
ALL_PARTITION = "ALL"


@dataclass(frozen=True, slots=True)
class SourceRef:
    key: str
    etag: str
    size: int
    symbol: str
    period: str


@dataclass(frozen=True, slots=True)
class PartitionPlan:
    month: str
    partition: str
    sources: tuple[SourceRef, ...]


@dataclass(frozen=True, slots=True)
class DatasetPlan:
    dataset: str
    listing_ok: bool
    listed_at: str
    partitions: tuple[PartitionPlan, ...]
    vanished_keys: tuple[str, ...]
    latest_period: str | None
    daily_gaps: tuple[str, ...] = ()


_DAY_PERIOD_LEN = len("YYYY-MM-DD")


def _tree(dataset: MirrorDataset, key: str) -> tuple[str, bool]:
    """Bucket root holding ``key`` and whether its periods are days."""
    if dataset.daily_root is not None and key.startswith(dataset.daily_root):
        return dataset.daily_root, True
    return dataset.bucket_root, dataset.cadence == "daily"


def _parse_period(name: str, *, daily: bool) -> str | None:
    if daily:
        match = _DAILY_SUFFIX.search(name)
        if match is None:
            return None
        try:
            return date.fromisoformat(match.group(1)).isoformat()
        except ValueError:
            return None
    match = _MONTHLY_SUFFIX.search(name)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m").strftime("%Y-%m")
    except ValueError:
        return None


def _parse_ref(dataset: MirrorDataset, key: str, size: int, etag: str) -> SourceRef | None:
    root, daily = _tree(dataset, key)
    relative = key[len(root) :]
    symbol = relative.split("/", 1)[0]
    period = _parse_period(key.rsplit("/", 1)[-1], daily=daily)
    if not symbol or period is None:
        return None
    return SourceRef(key=key, etag=etag, size=size, symbol=sys.intern(symbol), period=sys.intern(period))


def _symbol_listings(dataset: MirrorDataset, symbol: str) -> list[tuple[str, str | None]]:
    """``(prefix, marker)`` pairs listing one symbol; the daily tree starts after the cutover month."""
    monthly = (f"{dataset.bucket_root}{symbol}/{dataset.key_infix}", None)
    if dataset.daily_root is None or dataset.daily_from is None:
        return [monthly]
    stem = dataset.key_infix.rstrip("/") or dataset.name
    daily_prefix = f"{dataset.daily_root}{symbol}/{dataset.key_infix}"
    return [monthly, (daily_prefix, f"{daily_prefix}{symbol}-{stem}-{dataset.daily_from}")]


def _in_scope(dataset: MirrorDataset, ref: SourceRef) -> bool:
    """Monthly-tree refs before the cutover and daily-tree refs from it, so no period is mirrored twice."""
    if dataset.daily_from is None:
        return True
    if len(ref.period) == _DAY_PERIOD_LEN:
        return ref.period[:7] >= dataset.daily_from
    return ref.period < dataset.daily_from


def list_dataset(
    downloader: BinanceVisionDownloader,
    dataset: MirrorDataset,
    *,
    known_symbols: Collection[str],
    workers: int,
) -> tuple[bool, tuple[SourceRef, ...]]:
    """Bucket listing of one dataset; ``(False, ())`` when symbol discovery or any symbol listing fails."""
    roots = [dataset.bucket_root] if dataset.daily_root is None else [dataset.bucket_root, dataset.daily_root]
    discovered: set[str] = set()
    for root in roots:
        found = [s for s in downloader.list_symbols_from_s3_xml_listing(dataset_prefix=root) if is_perpetual_usdt(s)]
        if not found:
            return False, ()
        discovered.update(found)
    symbols = sorted(discovered | set(known_symbols))

    def _list_one(symbol: str) -> list[SourceRef] | None:
        refs: list[SourceRef] = []
        for prefix, marker in _symbol_listings(dataset, symbol):
            listing = downloader.list_objects(prefix=prefix, marker=marker)
            if listing is None:
                return None
            for obj in listing:
                if not obj.key.endswith(".zip"):
                    continue
                ref = _parse_ref(dataset, obj.key, obj.size, obj.etag)
                if ref is None:
                    logger.info("[DATA] ignored unparseable key %s", obj.key)
                    continue
                if _in_scope(dataset, ref):
                    refs.append(ref)
        return refs

    with ThreadPoolExecutor(max_workers=workers) as pool:
        listings = list(pool.map(_list_one, symbols))
    if any(listing is None for listing in listings):
        return False, ()
    refs = [ref for listing in listings if listing is not None for ref in listing]
    return True, tuple(sorted(refs, key=lambda ref: (ref.period, ref.key)))


def _first_day_after_month(period: str) -> date:
    year, month = (int(part) for part in period[:7].split("-"))
    return date(year + (month // 12), month % 12 + 1, 1)


def _month_of(period: str) -> str:
    return period[:7]


def _batch_end(period: str, batch_end_days: Sequence[int]) -> date:
    """Last day of the batch holding a day-precision period: the first configured day on or after it, else month end."""
    day = int(period[8:10])
    year, month = (int(part) for part in period[:7].split("-"))
    month_last = _first_day_after_month(period[:7]) - timedelta(days=1)
    batch_day = next((end for end in batch_end_days if end >= day), month_last.day)
    return date(year, month, batch_day)


def _daily_gaps(dataset: MirrorDataset, listed: Sequence[SourceRef]) -> tuple[str, ...]:
    """``symbol:day`` holes between a symbol's first and last daily-tree days of a cut-over dataset.

    From the cutover the monthly zip is not mirrored, so a day Vision skipped would otherwise vanish silently.
    """
    if dataset.daily_from is None:
        return ()
    days: dict[str, set[date]] = defaultdict(set)
    for ref in listed:
        if len(ref.period) == _DAY_PERIOD_LEN:
            days[ref.symbol].add(date.fromisoformat(ref.period))
    gaps: list[str] = []
    for symbol, held in sorted(days.items()):
        first, last = min(held), max(held)
        for offset in range((last - first).days + 1):
            day = first + timedelta(days=offset)
            if day not in held:
                gaps.append(f"{symbol}:{day.isoformat()}")
    return tuple(gaps)


def plan_dataset(
    dataset: MirrorDataset,
    listed: Sequence[SourceRef],
    *,
    listing_ok: bool,
    mirrored: Mapping[str, frozenset[str]],
    today: date,
    close_grace_days: int,
    batch_end_days: Sequence[int],
    listed_at: str,
) -> DatasetPlan:
    """Pending partitions of a listing minus committed and outbox ``(key, etag)`` pairs.

    ``mirrored`` must include outbox sidecars as well as committed ones, so outbox items are not rebuilt.
    A day-precision ref waits until its batch has closed plus ``close_grace_days``.
    """
    if not listing_ok:
        return DatasetPlan(dataset.name, False, listed_at, (), (), None)
    listed_keys = {ref.key for ref in listed}
    vanished = tuple(sorted(key for key in mirrored if key not in listed_keys))
    latest = max((ref.period for ref in listed), default=None)
    pending_by_partition: dict[tuple[str, str], list[SourceRef]] = defaultdict(list)
    for ref in listed:
        if ref.etag in mirrored.get(ref.key, frozenset()):
            continue
        if len(ref.period) == _DAY_PERIOD_LEN:
            eligible_on = _batch_end(ref.period, batch_end_days) + timedelta(days=1 + close_grace_days)
            if today < eligible_on:
                continue
        month = _month_of(ref.period)
        partition = ref.symbol if dataset.pack_by == "symbol" else ALL_PARTITION
        pending_by_partition[(month, partition)].append(ref)
    partitions = tuple(
        PartitionPlan(month=month, partition=partition, sources=tuple(refs))
        for (month, partition), refs in sorted(pending_by_partition.items())
    )
    return DatasetPlan(dataset.name, True, listed_at, partitions, vanished, latest, _daily_gaps(dataset, listed))


def write_listing_cache(path: Path, listed_at: str, listed: Sequence[SourceRef]) -> None:
    payload = {
        "listed_at": listed_at,
        "refs": [
            {"key": r.key, "etag": r.etag, "size": r.size, "symbol": r.symbol, "period": r.period} for r in listed
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def read_listing_cache(path: Path, *, now: datetime, max_age_hours: int) -> tuple[str, tuple[SourceRef, ...]] | None:
    """Cached successful listing younger than ``max_age_hours``; None (list again) when absent, stale or unreadable."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        listed_at = str(payload["listed_at"])
        listed_time = datetime.fromisoformat(listed_at)
        refs = tuple(
            SourceRef(
                key=str(r["key"]),
                etag=str(r["etag"]),
                size=int(r["size"]),
                symbol=sys.intern(str(r["symbol"])),
                period=sys.intern(str(r["period"])),
            )
            for r in payload["refs"]
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("[DATA] discarded unreadable listing cache %s: %s", path, exc)
        return None
    if now - listed_time > timedelta(hours=max_age_hours):
        return None
    return listed_at, refs
